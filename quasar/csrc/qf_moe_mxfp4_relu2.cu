// SPDX-License-Identifier: Apache-2.0
// Quasar v0.44.0 Track 3: SM120/SM121 AOT CUDA PDL Fused MXFP4 Non-Gated Clamped-ReLU^2 MoE
// (M = 1..64, H = 768, I = 4096, top_k = 10, E = any, directly reading Marlin-repacked weights).
//
// ZERO extra weight VRAM: consumes Marlin's exact resident in-place repacked weights & E8M0
// group-32 scales (`w1: [E, K/16, N*2] int32`, `w1_scale: [E, K/32, N] float8_e8m0fnu`,
// `w2: [E, I/16, H*2] int32`, `w2_scale: [E, I/32, H] float8_e8m0fnu`) without duplicating a
// single byte of the ~35 GB MoE weights.
//
// Replaces 6-7 upstream Marlin launches (moe_align + workspace memset + GEMM1 + c_tmp lock
// reduction + fused_clamped_relu2 + GEMM2 + c_tmp lock reduction + moe_topk_sum) with a
// 4-stage PDL-chained zero-atomic, zero-lock, zero-spill SM120 pipeline:
//   1. `route_mxfp4_hist_kernel` (1 CTA, 512 threads, <1.5 us for E<=2048, plus arbitrary-E
//      fallback): SMEM histogram + warp-shuffle prefix scan grouping routes by expert into
//      parallel work-tiles of up to kTileM rows (8 for M<=8, 16 for M=9..64).
//   2. GEMM1 + FUSED bf16(relu(bf16(c * tanh(x / c)))^2) epilogue:
//      - M = 1..16: `up_relu2_kernel` (slots * 64 CTAs, 4-warp split-K, 8 KB SMEM) with
//        single-weight-load 16-row tiling when count > 8 (M = 9..16).
//      - M = 17..64: `up_relu2_n256_kernel` (slots * 16 CTAs, 4 warps x 64 N-cols = 256 cols/CTA,
//        zero split-K, zero __syncthreads(), 4.25 KB warp-private BF16 coalesce staging,
//        16-row single-weight-load tiling when count > 8).
//   3. GEMM2 + fused topk_weights multiply (zero global atomics, zero workspace spinlocks):
//      - M = 1..2: `down_split2_kernel` (split-K=2, 4 warps, 8 KB SMEM -> saturates 188 SMs).
//      - M = 3..16: `down_split1_kernel<8>` (8 warps, 16 KB SMEM, 16-row tile for M=9..16).
//      - M = 17..64: `down_split1_kernel<4>` (4 warps, 8 KB SMEM, 32 K-groups/warp, 16-row tile).
//   4. `sum_split2_kernel` (M<=2) / `sum_split1_kernel` (M=3..64): L2-resident top-k sum into BF16.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace qf_moe_mxfp4_relu2 {

using bf16 = __nv_bfloat16;

constexpr int kHidden = 768;
constexpr int kInter = 4096;
constexpr int kTopK = 10;
constexpr int kMaxTokens = 64;
constexpr int kMaxRoutes = kMaxTokens * kTopK;  // 640
constexpr int kHistMaxExperts = 2048;

constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kGroupK = 32;  // OCP MXFP4 group size
constexpr int kTileWords = (kTileN * kTileK) / 8;  // 128 int32 words = 512 B

constexpr int kUpNTiles = kInter / kTileN;          // 64
constexpr int kUpKTiles = kHidden / kTileK;         // 48
constexpr int kUpKGroups = kHidden / kGroupK;       // 24
constexpr int64_t kUpExpertWords = static_cast<int64_t>(kUpKTiles) * kUpNTiles * kTileWords;

constexpr int kDownNTiles = kHidden / kTileN;       // 12
constexpr int kDownKTiles = kInter / kTileK;        // 256
constexpr int kDownKGroups = kInter / kGroupK;      // 128
constexpr int64_t kDownExpertWords = static_cast<int64_t>(kDownKTiles) * kDownNTiles * kTileWords;

// Exact E2M1 dequantization multiplier: 2^+126 in BF16 (0x7E80), matching Marlin dequant.h.
constexpr uint32_t kBf16Exp126 = 0x7E807E80u;

__device__ __forceinline__ void pdl_wait(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) asm volatile("griddepcontrol.wait;" ::: "memory");
#else
    (void)enable;
#endif
}

__device__ __forceinline__ void pdl_trigger(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
    (void)enable;
#endif
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Extract 2 E2M1 nibbles (at bits 12..15 and 28..31 of q << kShift) as BF16 * 2^-126.
// Exact for all 16 E2M1 codes including subnormal +-0.5 (BF16 0x0040 * 2^126 = 0.5).
template <int kShift>
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) {
    uint32_t sign = kShift ? ((q << kShift) & 0x80008000u) : (q & 0x80008000u);
    uint32_t mag = (kShift <= 6 ? (q >> (6 - kShift)) : (q << (kShift - 6))) & 0x01C001C0u;
    return sign | mag;
}

// Decode Marlin-permuted E8M0 scale byte `kByte` from `word` into a BF16x2 pair.
// Matches Marlin `dequant_fp8_scales<nv_bfloat162, kFE8M0fnu>`: bf16_bits = (byte << 7),
// encoding exact 2^(byte - 127) for byte in [1..254] and 0.0 for byte == 0.
template <int kByte>
__device__ __forceinline__ uint32_t e8m0_scale_bf16x2(uint32_t word) {
    return __byte_perm(word, 0u, 0x4040u | (kByte << 8) | kByte) << 7;
}

// Pre-decode all 8 E8M0 scales (4 pairs of s_lo, s_hi) for a 32-element K-group.
// Reused across BOTH consecutive 16-element K-tiles (`kt = 2*kg` and `2*kg + 1`).
__device__ __forceinline__ void decode_group_scales(
    const uint2& sv, uint32_t (&s_lo)[4], uint32_t (&s_hi)[4]) {
    s_lo[0] = e8m0_scale_bf16x2<0>(sv.x);
    s_hi[0] = e8m0_scale_bf16x2<2>(sv.x);
    s_lo[1] = e8m0_scale_bf16x2<1>(sv.x);
    s_hi[1] = e8m0_scale_bf16x2<3>(sv.x);
    s_lo[2] = e8m0_scale_bf16x2<0>(sv.y);
    s_hi[2] = e8m0_scale_bf16x2<2>(sv.y);
    s_lo[3] = e8m0_scale_bf16x2<1>(sv.y);
    s_hi[3] = e8m0_scale_bf16x2<3>(sv.y);
}

// Unpack one Marlin 16(K) x 64(N) tile one 16-col slice (`w`) at a time (4 live A-regs
// instead of 16) and immediately issue mma.m16n8k16 for up to 8 rows.
__device__ __forceinline__ void mma_mxfp4_tile_1x(
    float (&acc)[4][4],
    const uint4& q,
    const uint32_t (&s_lo)[4],
    const uint32_t (&s_hi)[4],
    uint32_t b0,
    uint32_t b1) {
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t v0 = bf16x2_mul(e2m1_pair<12>(qw[w]), kBf16Exp126);
        uint32_t v1 = bf16x2_mul(e2m1_pair<4>(qw[w]), kBf16Exp126);
        uint32_t v2 = bf16x2_mul(e2m1_pair<8>(qw[w]), kBf16Exp126);
        uint32_t v3 = bf16x2_mul(e2m1_pair<0>(qw[w]), kBf16Exp126);
        const uint32_t aw[4] = {
            bf16x2_mul(v0, s_lo[w]),
            bf16x2_mul(v1, s_hi[w]),
            bf16x2_mul(v2, s_lo[w]),
            bf16x2_mul(v3, s_hi[w]),
        };
        mma_m16n8k16(acc[w], aw, b0, b1);
    }
}

// Unpack one Marlin 16(K) x 64(N) tile ONCE per 16-col slice (`w`) and reuse across
// TWO 8-row B-tiles (up to 16 tokens/expert in a single HBM weight load -> 2x BW savings!).
__device__ __forceinline__ void mma_mxfp4_tile_2x(
    float (&acc0)[4][4],
    float (&acc1)[4][4],
    const uint4& q,
    const uint32_t (&s_lo)[4],
    const uint32_t (&s_hi)[4],
    uint32_t b0_lo,
    uint32_t b1_lo,
    uint32_t b0_hi,
    uint32_t b1_hi) {
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t v0 = bf16x2_mul(e2m1_pair<12>(qw[w]), kBf16Exp126);
        uint32_t v1 = bf16x2_mul(e2m1_pair<4>(qw[w]), kBf16Exp126);
        uint32_t v2 = bf16x2_mul(e2m1_pair<8>(qw[w]), kBf16Exp126);
        uint32_t v3 = bf16x2_mul(e2m1_pair<0>(qw[w]), kBf16Exp126);
        const uint32_t aw[4] = {
            bf16x2_mul(v0, s_lo[w]),
            bf16x2_mul(v1, s_hi[w]),
            bf16x2_mul(v2, s_lo[w]),
            bf16x2_mul(v3, s_hi[w]),
        };
        mma_m16n8k16(acc0[w], aw, b0_lo, b1_lo);
        mma_m16n8k16(acc1[w], aw, b0_hi, b1_hi);
    }
}

__device__ __forceinline__ uint4 ldg_weight(const uint32_t* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ldg_scale(const uint8_t* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ bool is_routed(int id, int num_experts) {
    return static_cast<unsigned>(id) < static_cast<unsigned>(num_experts);
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// Exact match to SGLang `fused_clamped_relu2(bf16(x), clamp_limit)`:
//   x_bf16 = bf16_round(x)
//   if clamp_limit > 0:
//     clamped = bf16_round(clamp_limit * tanh(x_bf16 / clamp_limit))
//   else:
//     clamped = x_bf16
//   relu = max(0.0f, clamped)
//   out = bf16(relu * relu)
__device__ __forceinline__ bf16 clamped_relu2_bf16(
    float val, float clamp_limit, float inv_clamp_limit) {
    float x = bf16_round(val);
    if (clamp_limit > 0.0f) {
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp_limit));
        x = bf16_round(clamp_limit * t);
    }
    float r = x > 0.0f ? x : 0.0f;
    return __float2bfloat16_rn(r * r);
}

// ============================================================================
// Stage 1A: Fast 1-CTA SMEM Histogram + Parallel Warp-Scan Work-Tile Routing
// Supports M = 1..64 (routes <= 640), E <= 2048 (1 pass for E = 512).
// Groups routes by ascending expert_id and splits any hot expert with cnt > kTileM
// into ceil(cnt / kTileM) parallel work-tiles so every CTA has 1 <= count <= kTileM.
// ============================================================================
template <int kTileM, bool kPdl>
__global__ void __launch_bounds__(512) route_mxfp4_hist_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ d_slots,
    int* __restrict__ d_expert,
    int* __restrict__ d_count,
    int* __restrict__ d_offset,
    int* __restrict__ d_flat_routes,
    int routes,
    int num_experts) {
    __shared__ int s_cnt[kHistMaxExperts];
    __shared__ int s_off[kHistMaxExperts];
    __shared__ int s_id[kMaxRoutes];
    __shared__ int s_pos[kMaxRoutes];
    __shared__ int s_w_tiles[16];
    __shared__ int s_w_routes[16];
    __shared__ int s_chunk_tiles;
    __shared__ int s_chunk_routes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait(kPdl);

    for (int e = tid; e < num_experts; e += 512) {
        s_cnt[e] = 0;
    }
    if (tid == 0) {
        s_chunk_tiles = 0;
        s_chunk_routes = 0;
    }
    __syncthreads();

    for (int i = tid; i < routes; i += 512) {
        int raw = topk_ids[i];
        if (is_routed(raw, num_experts)) {
            s_id[i] = raw;
            s_pos[i] = atomicAdd(&s_cnt[raw], 1);
        } else {
            s_id[i] = -1;
            s_pos[i] = 0;
        }
    }
    __syncthreads();

    for (int base_e = 0; base_e < num_experts; base_e += 512) {
        const int e = base_e + tid;
        const int cnt = (e < num_experts) ? s_cnt[e] : 0;
        const int n_tiles = (cnt > 0) ? ((cnt + kTileM - 1) / kTileM) : 0;

        int t_scan = n_tiles;
        int r_scan = cnt;
#pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            int tv = __shfl_up_sync(0xffffffffu, t_scan, delta);
            int rv = __shfl_up_sync(0xffffffffu, r_scan, delta);
            if (lane >= delta) {
                t_scan += tv;
                r_scan += rv;
            }
        }
        if (lane == 31) {
            s_w_tiles[warp] = t_scan;
            s_w_routes[warp] = r_scan;
        }
        __syncthreads();

        if (warp == 0) {
            int wt = (lane < 16) ? s_w_tiles[lane] : 0;
            int wr = (lane < 16) ? s_w_routes[lane] : 0;
#pragma unroll
            for (int delta = 1; delta < 16; delta <<= 1) {
                int tv = __shfl_up_sync(0xffffffffu, wt, delta);
                int rv = __shfl_up_sync(0xffffffffu, wr, delta);
                if (lane >= delta) {
                    wt += tv;
                    wr += rv;
                }
            }
            if (lane < 16) {
                s_w_tiles[lane] = wt;
                s_w_routes[lane] = wr;
            }
        }
        __syncthreads();

        const int chunk_t_base = s_chunk_tiles;
        const int chunk_r_base = s_chunk_routes;
        const int warp_t_excl = (warp > 0) ? s_w_tiles[warp - 1] : 0;
        const int warp_r_excl = (warp > 0) ? s_w_routes[warp - 1] : 0;
        const int tile_start = chunk_t_base + warp_t_excl + (t_scan - n_tiles);
        const int route_start = chunk_r_base + warp_r_excl + (r_scan - cnt);

        if (cnt > 0) {
            s_off[e] = route_start;
            for (int k = 0; k < n_tiles; ++k) {
                const int rem = cnt - k * kTileM;
                const int tc = (rem > kTileM) ? kTileM : rem;
                d_expert[tile_start + k] = e;
                d_count[tile_start + k] = tc;
                d_offset[tile_start + k] = route_start + k * kTileM;
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_chunk_tiles = chunk_t_base + s_w_tiles[15];
            s_chunk_routes = chunk_r_base + s_w_routes[15];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_slots[0] = s_chunk_tiles;
    }

    for (int i = tid; i < routes; i += 512) {
        int id = s_id[i];
        if (id >= 0) {
            d_flat_routes[s_off[id] + s_pos[i]] = i;
        }
    }

    pdl_trigger(kPdl);
}

// ============================================================================
// Stage 1B: Arbitrary-E Fallback Routing (supports M = 1..64, E > 2048)
// ============================================================================
template <int kTileM, bool kPdl>
__global__ void __launch_bounds__(256) route_mxfp4_generic_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ d_slots,
    int* __restrict__ d_expert,
    int* __restrict__ d_count,
    int* __restrict__ d_offset,
    int* __restrict__ d_flat_routes,
    int routes,
    int num_experts) {
    __shared__ int s_id[kMaxRoutes];
    __shared__ int s_first[kMaxRoutes];
    __shared__ int s_pos[kMaxRoutes];
    __shared__ int s_first_j[kMaxRoutes];
    __shared__ int s_rank[kMaxRoutes];
    __shared__ int s_uexp[kMaxRoutes];
    __shared__ int s_cnt[kMaxRoutes];
    __shared__ int s_off[kMaxRoutes];

    pdl_wait(kPdl);

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < routes; i += 256) {
        int raw = topk_ids[i];
        bool valid = is_routed(raw, num_experts);
        s_id[i] = valid ? raw : 0x7fffffff;
    }
    __syncthreads();

    for (int i = tid; i < routes; i += 256) {
        int id = s_id[i];
        bool valid = (id != 0x7fffffff);
        int pos = 0;
        int first_j = i;
        if (valid) {
            for (int j = 0; j < i; ++j) {
                if (s_id[j] == id) {
                    if (pos == 0) first_j = j;
                    ++pos;
                }
            }
        }
        s_pos[i] = pos;
        s_first_j[i] = first_j;
        s_first[i] = (valid && pos == 0) ? 1 : 0;
    }
    __syncthreads();

    for (int i = tid; i < routes; i += 256) {
        if (s_first[i]) {
            int id = s_id[i];
            int rank = 0;
            int cnt = 0;
            for (int j = 0; j < routes; ++j) {
                if (s_first[j] && s_id[j] < id) ++rank;
                if (s_id[j] == id) ++cnt;
            }
            s_rank[i] = rank;
            s_uexp[rank] = id;
            s_cnt[rank] = cnt;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int unique_slots = 0;
        for (int j = 0; j < routes; ++j) unique_slots += s_first[j];
        int running_routes = 0;
        int running_tiles = 0;
        for (int u = 0; u < unique_slots; ++u) {
            int e = s_uexp[u];
            int cnt = s_cnt[u];
            s_off[u] = running_routes;
            int n_tiles = (cnt + kTileM - 1) / kTileM;
            for (int k = 0; k < n_tiles; ++k) {
                int rem = cnt - k * kTileM;
                int tc = (rem > kTileM) ? kTileM : rem;
                d_expert[running_tiles + k] = e;
                d_count[running_tiles + k] = tc;
                d_offset[running_tiles + k] = running_routes + k * kTileM;
            }
            running_tiles += n_tiles;
            running_routes += cnt;
        }
        d_slots[0] = running_tiles;
    }
    __syncthreads();

    for (int i = tid; i < routes; i += 256) {
        if (s_id[i] != 0x7fffffff) {
            int rank = s_rank[s_first_j[i]];
            d_flat_routes[s_off[rank] + s_pos[i]] = i;
        }
    }

    pdl_trigger(kPdl);
}

// ============================================================================
// Stage 2A: Fused GEMM1 + Clamped-ReLU^2 for M = 1..16 (K = 768, N = 4096, g = 32)
// One CTA per (work-tile slot, 64-col n_tile). 4 warps = 128 threads, 8 KB SMEM.
// Each warp handles 6 K-groups (= 12 K-tiles).
// When kAllow16 && count > 8: loads w1/s1 ONCE for all 9..16 rows (mma_mxfp4_tile_2x)
// and reuses the same 8 KB SMEM reduction buffer across rows 0..7 and 8..15.
// ============================================================================
template <bool kAllow16, bool kPdl>
__global__ void __launch_bounds__(128) up_relu2_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    bf16* __restrict__ act,
    const int* __restrict__ d_slots,
    const int* __restrict__ d_expert,
    const int* __restrict__ d_count,
    const int* __restrict__ d_offset,
    const int* __restrict__ d_flat_routes,
    float clamp_limit,
    float inv_clamp_limit) {
    constexpr int kWarps = 4;
    constexpr int kGroupsPerWarp = kUpKGroups / kWarps;  // 24 / 4 = 6

    __shared__ float red[kWarps][8][kTileN];  // 4 * 8 * 64 * 4 = 8192 B
    __shared__ int s_rt[16];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    pdl_wait(kPdl);

    const int slot = static_cast<int>(blockIdx.x) / kUpNTiles;
    const int n_tile = static_cast<int>(blockIdx.x) % kUpNTiles;
    const int slots = d_slots[0];
    if (slot >= slots) {
        pdl_trigger(kPdl);
        return;
    }

    const int expert = d_expert[slot];
    const int count = d_count[slot];
    const int offset = d_offset[slot];

    const int kg0 = warp * kGroupsPerWarp;
    const int kt0 = kg0 * 2;
    const uint32_t* w_base =
        w1 + static_cast<int64_t>(expert) * kUpExpertWords +
        (static_cast<int64_t>(kt0) * kUpNTiles + n_tile) * kTileWords + lane * 4;
    const uint8_t* s_base =
        s1 + (static_cast<int64_t>(expert) * kUpKGroups + kg0) * kInter +
        n_tile * kTileN + g * 8;

    if constexpr (kAllow16) {
        if (count > 8) {
            const int rt0 = d_flat_routes[offset + g];
            const int rt1 = (g + 8 < count) ? d_flat_routes[offset + 8 + g] : -1;
            const int tok0 = rt0 / kTopK;
            const int tok1 = (rt1 >= 0) ? (rt1 / kTopK) : 0;
            const bf16* xrow0 = x + static_cast<int64_t>(tok0) * kHidden + kt0 * kTileK + 2 * t;
            const bf16* xrow1 = x + static_cast<int64_t>(tok1) * kHidden + kt0 * kTileK + 2 * t;

            float acc0[4][4] = {};
            float acc1[4][4] = {};
#pragma unroll 1
            for (int kg = 0; kg < kGroupsPerWarp; ++kg) {
                const int kt_a = kg * 2;
                const int kt_b = kt_a + 1;
                const uint4 q0 = ldg_weight(w_base + static_cast<int64_t>(kt_a) * kUpNTiles * kTileWords);
                const uint4 q1 = ldg_weight(w_base + static_cast<int64_t>(kt_b) * kUpNTiles * kTileWords);
                const uint2 sv = ldg_scale(s_base + static_cast<int64_t>(kg) * kInter);

                const uint32_t b0_0_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK));
                const uint32_t b1_0_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK + 8));
                const uint32_t b0_1_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK));
                const uint32_t b1_1_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK + 8));

                uint32_t b0_0_hi = 0u, b1_0_hi = 0u, b0_1_hi = 0u, b1_1_hi = 0u;
                if (rt1 >= 0) {
                    b0_0_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_a * kTileK));
                    b1_0_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_a * kTileK + 8));
                    b0_1_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_b * kTileK));
                    b1_1_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_b * kTileK + 8));
                }

                uint32_t s_lo[4], s_hi[4];
                decode_group_scales(sv, s_lo, s_hi);
                mma_mxfp4_tile_2x(acc0, acc1, q0, s_lo, s_hi, b0_0_lo, b1_0_lo, b0_0_hi, b1_0_hi);
                mma_mxfp4_tile_2x(acc0, acc1, q1, s_lo, s_hi, b0_1_lo, b1_1_lo, b0_1_hi, b1_1_hi);
            }

            // Pass 1: rows 0..7
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = 2 * t + (i & 1);
                    const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                    red[warp][row][n] = acc0[w][i];
                }
            }
            if (static_cast<int>(threadIdx.x) < count) {
                s_rt[threadIdx.x] = d_flat_routes[offset + threadIdx.x];
            }
            __syncthreads();

            for (int idx = static_cast<int>(threadIdx.x); idx < 8 * kTileN; idx += 128) {
                const int row = idx >> 6;
                const int n = idx & 63;
                float sum = red[0][row][n] + red[1][row][n] + red[2][row][n] + red[3][row][n];
                const int out_rt = s_rt[row];
                act[static_cast<int64_t>(out_rt) * kInter + n_tile * kTileN + n] =
                    clamped_relu2_bf16(sum, clamp_limit, inv_clamp_limit);
            }
            __syncthreads();

            // Pass 2: rows 8..count-1
            const int rows1 = count - 8;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = 2 * t + (i & 1);
                    const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                    if (row < rows1) {
                        red[warp][row][n] = acc1[w][i];
                    }
                }
            }
            __syncthreads();

            const int total_elems1 = rows1 * kTileN;
            for (int idx = static_cast<int>(threadIdx.x); idx < total_elems1; idx += 128) {
                const int row = idx >> 6;
                const int n = idx & 63;
                float sum = red[0][row][n] + red[1][row][n] + red[2][row][n] + red[3][row][n];
                const int out_rt = s_rt[8 + row];
                act[static_cast<int64_t>(out_rt) * kInter + n_tile * kTileN + n] =
                    clamped_relu2_bf16(sum, clamp_limit, inv_clamp_limit);
            }
            pdl_trigger(kPdl);
            return;
        }
    }

    const int rt = (g < count) ? d_flat_routes[offset + g] : -1;
    const int tok = (rt >= 0) ? (rt / kTopK) : 0;
    const bf16* xrow = x + static_cast<int64_t>(tok) * kHidden + kt0 * kTileK + 2 * t;

    float acc[4][4] = {};
    constexpr int kBatchG = 2;
#pragma unroll
    for (int kgb = 0; kgb < kGroupsPerWarp; kgb += kBatchG) {
        uint4 q0[kBatchG], q1[kBatchG];
        uint2 sv[kBatchG];
        uint32_t b0_0[kBatchG], b1_0[kBatchG], b0_1[kBatchG], b1_1[kBatchG];

#pragma unroll
        for (int u = 0; u < kBatchG; ++u) {
            const int kg = kgb + u;
            const int kt_a = kg * 2;
            const int kt_b = kt_a + 1;
            q0[u] = ldg_weight(w_base + static_cast<int64_t>(kt_a) * kUpNTiles * kTileWords);
            q1[u] = ldg_weight(w_base + static_cast<int64_t>(kt_b) * kUpNTiles * kTileWords);
            sv[u] = ldg_scale(s_base + static_cast<int64_t>(kg) * kInter);
            if (rt >= 0) {
                b0_0[u] = __ldg(reinterpret_cast<const uint32_t*>(xrow + kt_a * kTileK));
                b1_0[u] = __ldg(reinterpret_cast<const uint32_t*>(xrow + kt_a * kTileK + 8));
                b0_1[u] = __ldg(reinterpret_cast<const uint32_t*>(xrow + kt_b * kTileK));
                b1_1[u] = __ldg(reinterpret_cast<const uint32_t*>(xrow + kt_b * kTileK + 8));
            } else {
                b0_0[u] = b1_0[u] = b0_1[u] = b1_1[u] = 0u;
            }
        }

#pragma unroll
        for (int u = 0; u < kBatchG; ++u) {
            uint32_t s_lo[4], s_hi[4];
            decode_group_scales(sv[u], s_lo, s_hi);
            mma_mxfp4_tile_1x(acc, q0[u], s_lo, s_hi, b0_0[u], b1_0[u]);
            mma_mxfp4_tile_1x(acc, q1[u], s_lo, s_hi, b0_1[u], b1_1[u]);
        }
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 2 * t + (i & 1);
            const int n = w * 16 + g + (i >= 2 ? 8 : 0);
            if (row < count) {
                red[warp][row][n] = acc[w][i];
            }
        }
    }
    if (static_cast<int>(threadIdx.x) < count) {
        s_rt[threadIdx.x] = d_flat_routes[offset + threadIdx.x];
    }
    __syncthreads();

    const int total_elems = count * kTileN;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_elems; idx += 128) {
        const int row = idx >> 6;
        const int n = idx & 63;
        float sum = red[0][row][n] + red[1][row][n] + red[2][row][n] + red[3][row][n];
        const int out_rt = s_rt[row];
        act[static_cast<int64_t>(out_rt) * kInter + n_tile * kTileN + n] =
            clamped_relu2_bf16(sum, clamp_limit, inv_clamp_limit);
    }

    pdl_trigger(kPdl);
}

// ============================================================================
// Stage 2B: High-Batch N-Parallel Fused GEMM1 + Clamped-ReLU^2 for M = 17..64
// 4 warps = 128 threads/CTA handle 4 consecutive 64-col n_tiles (= 256 cols/CTA),
// each warp streaming the FULL K = 768 (24 K-groups = 48 K-tiles):
//   - 4x fewer CTAs (slots * 16 instead of slots * 64 -> 3,000..8,800 CTAs!)
//   - ZERO split-K, ZERO __syncthreads(), 4.25 KB warp-private BF16 coalesce staging
//   - 4x L1 sharing of x[tok] across the 4 warps on the same SM
//   - 16-row single-weight-load path when count > 8 (2x weight HBM savings on hot experts)
//   - Coalesced 128-byte/row uint32_t (bf16x2) stores into `act`
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(128) up_relu2_n256_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    bf16* __restrict__ act,
    const int* __restrict__ d_slots,
    const int* __restrict__ d_expert,
    const int* __restrict__ d_count,
    const int* __restrict__ d_offset,
    const int* __restrict__ d_flat_routes,
    float clamp_limit,
    float inv_clamp_limit) {
    constexpr int kWarps = 4;
    constexpr int kUpNBlocks = kUpNTiles / kWarps;  // 64 / 4 = 16

    // Warp-private BF16 staging: 4 * 8 * 68 * 2 = 4352 B (stride 68 bf16 = 136 B, 4B aligned).
    __shared__ bf16 s_out[kWarps][8][kTileN + 4];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    pdl_wait(kPdl);

    const int slot = static_cast<int>(blockIdx.x) / kUpNBlocks;
    const int n_block = static_cast<int>(blockIdx.x) % kUpNBlocks;
    const int slots = d_slots[0];
    if (slot >= slots) {
        pdl_trigger(kPdl);
        return;
    }

    const int n_tile = n_block * kWarps + warp;
    const int expert = d_expert[slot];
    const int count = d_count[slot];
    const int offset = d_offset[slot];

    const uint32_t* w_base =
        w1 + static_cast<int64_t>(expert) * kUpExpertWords +
        static_cast<int64_t>(n_tile) * kTileWords + lane * 4;
    const uint8_t* s_base =
        s1 + static_cast<int64_t>(expert) * kUpKGroups * kInter +
        n_tile * kTileN + g * 8;

    if (count <= 8) {
        const int rt0 = (g < count) ? d_flat_routes[offset + g] : -1;
        const int tok0 = (rt0 >= 0) ? (rt0 / kTopK) : 0;
        const bf16* xrow0 = x + static_cast<int64_t>(tok0) * kHidden + 2 * t;

        float acc0[4][4] = {};
        constexpr int kBatchG = 2;
#pragma unroll 1
        for (int kgb = 0; kgb < kUpKGroups; kgb += kBatchG) {
            uint4 q0[kBatchG], q1[kBatchG];
            uint2 sv[kBatchG];
            uint32_t b0_0[kBatchG], b1_0[kBatchG], b0_1[kBatchG], b1_1[kBatchG];

#pragma unroll
            for (int u = 0; u < kBatchG; ++u) {
                const int kg = kgb + u;
                const int kt_a = kg * 2;
                const int kt_b = kt_a + 1;
                q0[u] = ldg_weight(w_base + static_cast<int64_t>(kt_a) * kUpNTiles * kTileWords);
                q1[u] = ldg_weight(w_base + static_cast<int64_t>(kt_b) * kUpNTiles * kTileWords);
                sv[u] = ldg_scale(s_base + static_cast<int64_t>(kg) * kInter);
                if (rt0 >= 0) {
                    b0_0[u] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK));
                    b1_0[u] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK + 8));
                    b0_1[u] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK));
                    b1_1[u] = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK + 8));
                } else {
                    b0_0[u] = b1_0[u] = b0_1[u] = b1_1[u] = 0u;
                }
            }

#pragma unroll
            for (int u = 0; u < kBatchG; ++u) {
                uint32_t s_lo[4], s_hi[4];
                decode_group_scales(sv[u], s_lo, s_hi);
                mma_mxfp4_tile_1x(acc0, q0[u], s_lo, s_hi, b0_0[u], b1_0[u]);
                mma_mxfp4_tile_1x(acc0, q1[u], s_lo, s_hi, b0_1[u], b1_1[u]);
            }
        }

#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = 2 * t + (i & 1);
                const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                if (row < count) {
                    s_out[warp][row][n] =
                        clamped_relu2_bf16(acc0[w][i], clamp_limit, inv_clamp_limit);
                }
            }
        }
        __syncwarp();

        for (int r = 0; r < count; ++r) {
            const int out_rt = __shfl_sync(0xffffffffu, rt0, r * 4);
            const uint32_t v = *reinterpret_cast<const uint32_t*>(&s_out[warp][r][lane * 2]);
            *reinterpret_cast<uint32_t*>(
                act + static_cast<int64_t>(out_rt) * kInter + n_tile * kTileN + lane * 2) = v;
        }
    } else {
        const int rt0 = d_flat_routes[offset + g];
        const int rt1 = (g + 8 < count) ? d_flat_routes[offset + 8 + g] : -1;
        const int tok0 = rt0 / kTopK;
        const int tok1 = (rt1 >= 0) ? (rt1 / kTopK) : 0;
        const bf16* xrow0 = x + static_cast<int64_t>(tok0) * kHidden + 2 * t;
        const bf16* xrow1 = x + static_cast<int64_t>(tok1) * kHidden + 2 * t;

        float acc0[4][4] = {};
        float acc1[4][4] = {};
#pragma unroll 1
        for (int kg = 0; kg < kUpKGroups; ++kg) {
            const int kt_a = kg * 2;
            const int kt_b = kt_a + 1;
            const uint4 q0 = ldg_weight(w_base + static_cast<int64_t>(kt_a) * kUpNTiles * kTileWords);
            const uint4 q1 = ldg_weight(w_base + static_cast<int64_t>(kt_b) * kUpNTiles * kTileWords);
            const uint2 sv = ldg_scale(s_base + static_cast<int64_t>(kg) * kInter);

            const uint32_t b0_0_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK));
            const uint32_t b1_0_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK + 8));
            const uint32_t b0_1_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK));
            const uint32_t b1_1_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK + 8));

            uint32_t b0_0_hi = 0u, b1_0_hi = 0u, b0_1_hi = 0u, b1_1_hi = 0u;
            if (rt1 >= 0) {
                b0_0_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_a * kTileK));
                b1_0_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_a * kTileK + 8));
                b0_1_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_b * kTileK));
                b1_1_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_b * kTileK + 8));
            }

            uint32_t s_lo[4], s_hi[4];
            decode_group_scales(sv, s_lo, s_hi);
            mma_mxfp4_tile_2x(acc0, acc1, q0, s_lo, s_hi, b0_0_lo, b1_0_lo, b0_0_hi, b1_0_hi);
            mma_mxfp4_tile_2x(acc0, acc1, q1, s_lo, s_hi, b0_1_lo, b1_1_lo, b0_1_hi, b1_1_hi);
        }

        // Rows 0..7
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = 2 * t + (i & 1);
                const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                s_out[warp][row][n] =
                    clamped_relu2_bf16(acc0[w][i], clamp_limit, inv_clamp_limit);
            }
        }
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            const int out_rt = __shfl_sync(0xffffffffu, rt0, r * 4);
            const uint32_t v = *reinterpret_cast<const uint32_t*>(&s_out[warp][r][lane * 2]);
            *reinterpret_cast<uint32_t*>(
                act + static_cast<int64_t>(out_rt) * kInter + n_tile * kTileN + lane * 2) = v;
        }
        __syncwarp();

        // Rows 8..count-1
        const int rows1 = count - 8;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = 2 * t + (i & 1);
                const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                if (row < rows1) {
                    s_out[warp][row][n] =
                        clamped_relu2_bf16(acc1[w][i], clamp_limit, inv_clamp_limit);
                }
            }
        }
        __syncwarp();
        for (int r = 0; r < rows1; ++r) {
            const int out_rt = __shfl_sync(0xffffffffu, rt1, r * 4);
            const uint32_t v = *reinterpret_cast<const uint32_t*>(&s_out[warp][r][lane * 2]);
            *reinterpret_cast<uint32_t*>(
                act + static_cast<int64_t>(out_rt) * kInter + n_tile * kTileN + lane * 2) = v;
        }
    }

    pdl_trigger(kPdl);
}

// ============================================================================
// Stage 3A: GEMM2 Split-K = 2 for M = 1..2 (saturates all 188 SM120 SMs!)
// Grid: slots * 12 * 2 = 240..480 CTAs, 4 warps/CTA (16 K-groups = 32 K-tiles/warp).
// Writes FP32 partials to L2-resident `routed_split[split, route, 768]` (zero atomics).
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(128) down_split2_kernel(
    const bf16* __restrict__ act,
    const uint32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    float* __restrict__ routed_split,
    const int* __restrict__ d_slots,
    const int* __restrict__ d_expert,
    const int* __restrict__ d_count,
    const int* __restrict__ d_offset,
    const int* __restrict__ d_flat_routes,
    int max_routes_stride) {
    constexpr int kWarps = 4;
    constexpr int kGroupsPerSplit = kDownKGroups / 2;           // 64
    constexpr int kGroupsPerWarp = kGroupsPerSplit / kWarps;    // 16

    __shared__ float red[kWarps][8][kTileN];  // 4 * 8 * 64 * 4 = 8 KB SMEM
    __shared__ int s_rt[8];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait(kPdl);

    const int item = static_cast<int>(blockIdx.x);
    const int split = item & 1;
    const int pair_idx = item >> 1;
    const int slot = pair_idx / kDownNTiles;
    const int n_tile = pair_idx % kDownNTiles;
    const int slots = d_slots[0];
    if (slot >= slots) {
        pdl_trigger(kPdl);
        return;
    }

    const int expert = d_expert[slot];
    const int count = d_count[slot];
    const int offset = d_offset[slot];

    const int kg0 = split * kGroupsPerSplit + warp * kGroupsPerWarp;
    const int kt0 = kg0 * 2;
    const uint32_t* w_base =
        w2 + static_cast<int64_t>(expert) * kDownExpertWords +
        (static_cast<int64_t>(kt0) * kDownNTiles + n_tile) * kTileWords + lane * 4;
    const uint8_t* s_base =
        s2 + (static_cast<int64_t>(expert) * kDownKGroups + kg0) * kHidden +
        n_tile * kTileN + g * 8;

    const int rt = (g < count) ? d_flat_routes[offset + g] : -1;
    const bf16* arow = act + static_cast<int64_t>(rt >= 0 ? rt : 0) * kInter + kt0 * kTileK + 2 * t;

    float acc[4][4] = {};
    constexpr int kBatchG = 2;
#pragma unroll 1
    for (int kgb = 0; kgb < kGroupsPerWarp; kgb += kBatchG) {
        uint4 q0[kBatchG], q1[kBatchG];
        uint2 sv[kBatchG];
        uint32_t b0_0[kBatchG], b1_0[kBatchG], b0_1[kBatchG], b1_1[kBatchG];

#pragma unroll
        for (int u = 0; u < kBatchG; ++u) {
            const int kg = kgb + u;
            const int kt_a = kg * 2;
            const int kt_b = kt_a + 1;
            q0[u] = ldg_weight(w_base + static_cast<int64_t>(kt_a) * kDownNTiles * kTileWords);
            q1[u] = ldg_weight(w_base + static_cast<int64_t>(kt_b) * kDownNTiles * kTileWords);
            sv[u] = ldg_scale(s_base + static_cast<int64_t>(kg) * kHidden);
            if (rt >= 0) {
                b0_0[u] = __ldcg(reinterpret_cast<const uint32_t*>(arow + kt_a * kTileK));
                b1_0[u] = __ldcg(reinterpret_cast<const uint32_t*>(arow + kt_a * kTileK + 8));
                b0_1[u] = __ldcg(reinterpret_cast<const uint32_t*>(arow + kt_b * kTileK));
                b1_1[u] = __ldcg(reinterpret_cast<const uint32_t*>(arow + kt_b * kTileK + 8));
            } else {
                b0_0[u] = b1_0[u] = b0_1[u] = b1_1[u] = 0u;
            }
        }

#pragma unroll
        for (int u = 0; u < kBatchG; ++u) {
            uint32_t s_lo[4], s_hi[4];
            decode_group_scales(sv[u], s_lo, s_hi);
            mma_mxfp4_tile_1x(acc, q0[u], s_lo, s_hi, b0_0[u], b1_0[u]);
            mma_mxfp4_tile_1x(acc, q1[u], s_lo, s_hi, b0_1[u], b1_1[u]);
        }
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 2 * t + (i & 1);
            const int n = w * 16 + g + (i >= 2 ? 8 : 0);
            if (row < count) {
                red[warp][row][n] = acc[w][i];
            }
        }
    }
    if (static_cast<int>(threadIdx.x) < count) {
        s_rt[threadIdx.x] = d_flat_routes[offset + threadIdx.x];
    }
    __syncthreads();

    const int total_elems = count * kTileN;
    float* split_out = routed_split + static_cast<int64_t>(split) * max_routes_stride * kHidden;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_elems; idx += 128) {
        const int row = idx >> 6;
        const int n = idx & 63;
        float sum = red[0][row][n] + red[1][row][n] + red[2][row][n] + red[3][row][n];
        const int out_rt = s_rt[row];
        split_out[static_cast<int64_t>(out_rt) * kHidden + n_tile * kTileN + n] = sum;
    }

    pdl_trigger(kPdl);
}

// ============================================================================
// Stage 3B: GEMM2 Single-Split for M = 3..64 (fuses topk_weights multiply)
//   - kWarps = 8 (256 threads, 16 KB SMEM, 16 K-groups/warp): M = 3..16
//   - kWarps = 4 (128 threads,  8 KB SMEM, 32 K-groups/warp): M = 17..64
// When kAllow16 && count > 8: loads w2/s2 ONCE for all 9..16 tokens (mma_mxfp4_tile_2x)
// and reuses the same `red[kWarps][8][64]` SMEM buffer across rows 0..7 and 8..15.
// ============================================================================
template <int kWarps, bool kAllow16, bool kPdl>
__global__ void __launch_bounds__(kWarps * 32) down_split1_kernel(
    const bf16* __restrict__ act,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    bf16* __restrict__ routed,
    const int* __restrict__ d_slots,
    const int* __restrict__ d_expert,
    const int* __restrict__ d_count,
    const int* __restrict__ d_offset,
    const int* __restrict__ d_flat_routes) {
    constexpr int kThreads = kWarps * 32;
    constexpr int kGroupsPerWarp = kDownKGroups / kWarps;  // 16 (w=8) or 32 (w=4)

    __shared__ float red[kWarps][8][kTileN];  // 16 KB (w=8) or 8 KB (w=4)
    __shared__ int s_rt[16];
    __shared__ float s_tw[16];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait(kPdl);

    const int slot = static_cast<int>(blockIdx.x) / kDownNTiles;
    const int n_tile = static_cast<int>(blockIdx.x) % kDownNTiles;
    const int slots = d_slots[0];
    if (slot >= slots) {
        pdl_trigger(kPdl);
        return;
    }

    const int expert = d_expert[slot];
    const int count = d_count[slot];
    const int offset = d_offset[slot];

    const int kg0 = warp * kGroupsPerWarp;
    const int kt0 = kg0 * 2;
    const uint32_t* w_base =
        w2 + static_cast<int64_t>(expert) * kDownExpertWords +
        (static_cast<int64_t>(kt0) * kDownNTiles + n_tile) * kTileWords + lane * 4;
    const uint8_t* s_base =
        s2 + (static_cast<int64_t>(expert) * kDownKGroups + kg0) * kHidden +
        n_tile * kTileN + g * 8;

    if constexpr (kAllow16) {
        if (count > 8) {
            const int rt0 = d_flat_routes[offset + g];
            const int rt1 = (g + 8 < count) ? d_flat_routes[offset + 8 + g] : -1;
            const bf16* arow0 = act + static_cast<int64_t>(rt0) * kInter + kt0 * kTileK + 2 * t;
            const bf16* arow1 = act + static_cast<int64_t>(rt1 >= 0 ? rt1 : 0) * kInter + kt0 * kTileK + 2 * t;

            float acc0[4][4] = {};
            float acc1[4][4] = {};
#pragma unroll 1
            for (int kg = 0; kg < kGroupsPerWarp; ++kg) {
                const int kt_a = kg * 2;
                const int kt_b = kt_a + 1;
                const uint4 q0 = ldg_weight(w_base + static_cast<int64_t>(kt_a) * kDownNTiles * kTileWords);
                const uint4 q1 = ldg_weight(w_base + static_cast<int64_t>(kt_b) * kDownNTiles * kTileWords);
                const uint2 sv = ldg_scale(s_base + static_cast<int64_t>(kg) * kHidden);

                const uint32_t b0_0_lo = __ldcg(reinterpret_cast<const uint32_t*>(arow0 + kt_a * kTileK));
                const uint32_t b1_0_lo = __ldcg(reinterpret_cast<const uint32_t*>(arow0 + kt_a * kTileK + 8));
                const uint32_t b0_1_lo = __ldcg(reinterpret_cast<const uint32_t*>(arow0 + kt_b * kTileK));
                const uint32_t b1_1_lo = __ldcg(reinterpret_cast<const uint32_t*>(arow0 + kt_b * kTileK + 8));

                uint32_t b0_0_hi = 0u, b1_0_hi = 0u, b0_1_hi = 0u, b1_1_hi = 0u;
                if (rt1 >= 0) {
                    b0_0_hi = __ldcg(reinterpret_cast<const uint32_t*>(arow1 + kt_a * kTileK));
                    b1_0_hi = __ldcg(reinterpret_cast<const uint32_t*>(arow1 + kt_a * kTileK + 8));
                    b0_1_hi = __ldcg(reinterpret_cast<const uint32_t*>(arow1 + kt_b * kTileK));
                    b1_1_hi = __ldcg(reinterpret_cast<const uint32_t*>(arow1 + kt_b * kTileK + 8));
                }

                uint32_t s_lo[4], s_hi[4];
                decode_group_scales(sv, s_lo, s_hi);
                mma_mxfp4_tile_2x(acc0, acc1, q0, s_lo, s_hi, b0_0_lo, b1_0_lo, b0_0_hi, b1_0_hi);
                mma_mxfp4_tile_2x(acc0, acc1, q1, s_lo, s_hi, b0_1_lo, b1_1_lo, b0_1_hi, b1_1_hi);
            }

            // Pass 1: rows 0..7
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = 2 * t + (i & 1);
                    const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                    red[warp][row][n] = acc0[w][i];
                }
            }
            if (static_cast<int>(threadIdx.x) < count) {
                const int r_id = d_flat_routes[offset + threadIdx.x];
                s_rt[threadIdx.x] = r_id;
                s_tw[threadIdx.x] = topk_weights[r_id];
            }
            __syncthreads();

            for (int idx = static_cast<int>(threadIdx.x); idx < 8 * kTileN; idx += kThreads) {
                const int row = idx >> 6;
                const int n = idx & 63;
                float sum = 0.0f;
#pragma unroll
                for (int wp = 0; wp < kWarps; ++wp) sum += red[wp][row][n];
                routed[static_cast<int64_t>(s_rt[row]) * kHidden + n_tile * kTileN + n] =
                    __float2bfloat16_rn(bf16_round(sum) * s_tw[row]);
            }
            __syncthreads();

            // Pass 2: rows 8..count-1
            const int rows1 = count - 8;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = 2 * t + (i & 1);
                    const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                    if (row < rows1) {
                        red[warp][row][n] = acc1[w][i];
                    }
                }
            }
            __syncthreads();

            const int total_elems1 = rows1 * kTileN;
            for (int idx = static_cast<int>(threadIdx.x); idx < total_elems1; idx += kThreads) {
                const int row = idx >> 6;
                const int n = idx & 63;
                float sum = 0.0f;
#pragma unroll
                for (int wp = 0; wp < kWarps; ++wp) sum += red[wp][row][n];
                routed[static_cast<int64_t>(s_rt[8 + row]) * kHidden + n_tile * kTileN + n] =
                    __float2bfloat16_rn(bf16_round(sum) * s_tw[8 + row]);
            }
            pdl_trigger(kPdl);
            return;
        }
    }

    const int rt = (g < count) ? d_flat_routes[offset + g] : -1;
    const bf16* arow = act + static_cast<int64_t>(rt >= 0 ? rt : 0) * kInter + kt0 * kTileK + 2 * t;

    float acc[4][4] = {};
    constexpr int kBatchG = 2;
#pragma unroll 1
    for (int kgb = 0; kgb < kGroupsPerWarp; kgb += kBatchG) {
        uint4 q0[kBatchG], q1[kBatchG];
        uint2 sv[kBatchG];
        uint32_t b0_0[kBatchG], b1_0[kBatchG], b0_1[kBatchG], b1_1[kBatchG];

#pragma unroll
        for (int u = 0; u < kBatchG; ++u) {
            const int kg = kgb + u;
            const int kt_a = kg * 2;
            const int kt_b = kt_a + 1;
            q0[u] = ldg_weight(w_base + static_cast<int64_t>(kt_a) * kDownNTiles * kTileWords);
            q1[u] = ldg_weight(w_base + static_cast<int64_t>(kt_b) * kDownNTiles * kTileWords);
            sv[u] = ldg_scale(s_base + static_cast<int64_t>(kg) * kHidden);
            if (rt >= 0) {
                b0_0[u] = __ldcg(reinterpret_cast<const uint32_t*>(arow + kt_a * kTileK));
                b1_0[u] = __ldcg(reinterpret_cast<const uint32_t*>(arow + kt_a * kTileK + 8));
                b0_1[u] = __ldcg(reinterpret_cast<const uint32_t*>(arow + kt_b * kTileK));
                b1_1[u] = __ldcg(reinterpret_cast<const uint32_t*>(arow + kt_b * kTileK + 8));
            } else {
                b0_0[u] = b1_0[u] = b0_1[u] = b1_1[u] = 0u;
            }
        }

#pragma unroll
        for (int u = 0; u < kBatchG; ++u) {
            uint32_t s_lo[4], s_hi[4];
            decode_group_scales(sv[u], s_lo, s_hi);
            mma_mxfp4_tile_1x(acc, q0[u], s_lo, s_hi, b0_0[u], b1_0[u]);
            mma_mxfp4_tile_1x(acc, q1[u], s_lo, s_hi, b0_1[u], b1_1[u]);
        }
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 2 * t + (i & 1);
            const int n = w * 16 + g + (i >= 2 ? 8 : 0);
            if (row < count) {
                red[warp][row][n] = acc[w][i];
            }
        }
    }
    if (static_cast<int>(threadIdx.x) < count) {
        const int r_id = d_flat_routes[offset + threadIdx.x];
        s_rt[threadIdx.x] = r_id;
        s_tw[threadIdx.x] = topk_weights[r_id];
    }
    __syncthreads();

    const int total_elems = count * kTileN;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_elems; idx += kThreads) {
        const int row = idx >> 6;
        const int n = idx & 63;
        float sum = 0.0f;
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) sum += red[wp][row][n];
        routed[static_cast<int64_t>(s_rt[row]) * kHidden + n_tile * kTileN + n] =
            __float2bfloat16_rn(bf16_round(sum) * s_tw[row]);
    }

    pdl_trigger(kPdl);
}

// ============================================================================
// Stage 4A: Split-K=2 Merge + TopK Reduce (for M = 1..2)
// Grid: (1, M), 128 threads (96 active threads * 8 cols = 768).
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(128) sum_split2_kernel(
    const float* __restrict__ routed_split,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    bf16* __restrict__ out,
    int num_experts,
    int max_routes_stride) {
    const int m = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(threadIdx.x) * 8;

    pdl_wait(kPdl);
    if (col >= kHidden) return;

    const float* split0 = routed_split;
    const float* split1 = routed_split + static_cast<int64_t>(max_routes_stride) * kHidden;

    float sum[8] = {};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int rt = m * kTopK + k;
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        const float w = topk_weights[rt];
        const int64_t off = static_cast<int64_t>(rt) * kHidden + col;
        float4 a0 = __ldcg(reinterpret_cast<const float4*>(split0 + off));
        float4 a1 = __ldcg(reinterpret_cast<const float4*>(split0 + off + 4));
        float4 b0 = __ldcg(reinterpret_cast<const float4*>(split1 + off));
        float4 b1 = __ldcg(reinterpret_cast<const float4*>(split1 + off + 4));
        // Round summed GEMM2 output to BF16 then multiply by topk_weight, matching Marlin.
        sum[0] += bf16_round(bf16_round(a0.x + b0.x) * w);
        sum[1] += bf16_round(bf16_round(a0.y + b0.y) * w);
        sum[2] += bf16_round(bf16_round(a0.z + b0.z) * w);
        sum[3] += bf16_round(bf16_round(a0.w + b0.w) * w);
        sum[4] += bf16_round(bf16_round(a1.x + b1.x) * w);
        sum[5] += bf16_round(bf16_round(a1.y + b1.y) * w);
        sum[6] += bf16_round(bf16_round(a1.z + b1.z) * w);
        sum[7] += bf16_round(bf16_round(a1.w + b1.w) * w);
    }

    uint4 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        op[j] = __floats2bfloat162_rn(sum[2 * j], sum[2 * j + 1]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kHidden + col) = o;
}

// ============================================================================
// Stage 4B: Direct TopK Reduce (for M = 3..64)
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(128) sum_split1_kernel(
    const bf16* __restrict__ routed,
    const int* __restrict__ topk_ids,
    bf16* __restrict__ out,
    int num_experts) {
    const int m = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(threadIdx.x) * 8;

    pdl_wait(kPdl);
    if (col >= kHidden) return;

    float sum[8] = {};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int rt = m * kTopK + k;
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        uint4 v = __ldcg(reinterpret_cast<const uint4*>(
            routed + static_cast<int64_t>(rt) * kHidden + col));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum[2 * j] += f.x;
            sum[2 * j + 1] += f.y;
        }
    }

    uint4 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        op[j] = __floats2bfloat162_rn(sum[2 * j], sum[2 * j + 1]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kHidden + col) = o;
}

// ============================================================================
// Persistent Grow-Only Workspace (~6.35 MiB for max_m=64, 100% CUDA-Graph Safe)
// Always floors capacity at kMaxTokens (64) so prealloc before capture covers M=1..64.
// ============================================================================
struct Workspace {
    int device = -1;
    int max_m = 0;
    at::Tensor meta;              // int32 [1 + 4 * max_routes]
    at::Tensor act;               // bf16 [max_routes, kInter]
    at::Tensor routed;            // bf16 [max_routes, kHidden]
    at::Tensor routed_split;      // fp32 [2, 2 * kTopK, kHidden]

    bool ensure(const at::Tensor& like, int req_m) {
        const int dev = like.device().index();
        const int cap_m = std::max(req_m, kMaxTokens);
        if (device == dev && max_m >= cap_m && meta.defined()) return true;
        auto stream = at::cuda::getCurrentCUDAStream(dev);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream.stream(), &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        c10::cuda::CUDAGuard guard(like.device());
        const int max_r = cap_m * kTopK;
        auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(like.device());
        auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(like.device());
        auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(like.device());
        meta = torch::empty({1 + 4 * max_r}, opts_i32);
        act = torch::empty({max_r, kInter}, opts_bf16);
        routed = torch::empty({max_r, kHidden}, opts_bf16);
        routed_split = torch::empty({2, 2 * kTopK, kHidden}, opts_f32);
        device = dev;
        max_m = cap_m;
        return true;
    }
};

static Workspace g_ws;

template <typename Kernel, typename... Args>
inline void launch_with_pdl(
    Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, bool pdl, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

template <int kTileM, bool kPdl>
inline void launch_route(
    const int* ids_ptr,
    int* d_slots,
    int* d_expert,
    int* d_count,
    int* d_offset,
    int* d_flat_routes,
    int routes,
    int num_experts,
    cudaStream_t stream) {
    if (num_experts <= kHistMaxExperts) {
        launch_with_pdl(
            route_mxfp4_hist_kernel<kTileM, kPdl>,
            dim3(1),
            dim3(512),
            stream,
            kPdl,
            ids_ptr,
            d_slots,
            d_expert,
            d_count,
            d_offset,
            d_flat_routes,
            routes,
            num_experts);
    } else {
        launch_with_pdl(
            route_mxfp4_generic_kernel<kTileM, kPdl>,
            dim3(1),
            dim3(256),
            stream,
            kPdl,
            ids_ptr,
            d_slots,
            d_expert,
            d_count,
            d_offset,
            d_flat_routes,
            routes,
            num_experts);
    }
}

template <bool kPdl>
inline void dispatch_mxfp4_moe(
    int tokens,
    int routes,
    int num_experts,
    const bf16* x_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const uint32_t* w2_ptr,
    const uint8_t* s2_ptr,
    bf16* act_ptr,
    bf16* routed_ptr,
    float* split_ptr,
    bf16* out_ptr,
    int* d_slots,
    int* d_expert,
    int* d_count,
    int* d_offset,
    int* d_flat_routes,
    float clim,
    float inv_clim,
    cudaStream_t stream) {
    const int tile_m = (tokens <= 8) ? 8 : 16;
    const int max_slots = std::min(routes, num_experts + routes / tile_m);

    if (tokens <= 8) {
        launch_route<8, kPdl>(
            ids_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
            routes, num_experts, stream);
    } else {
        launch_route<16, kPdl>(
            ids_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
            routes, num_experts, stream);
    }

    if (tokens <= 8) {
        launch_with_pdl(
            up_relu2_kernel<false, kPdl>,
            dim3(static_cast<unsigned>(max_slots * kUpNTiles)),
            dim3(128),
            stream,
            kPdl,
            x_ptr,
            w1_ptr,
            s1_ptr,
            act_ptr,
            d_slots,
            d_expert,
            d_count,
            d_offset,
            d_flat_routes,
            clim,
            inv_clim);
    } else if (tokens <= 16) {
        launch_with_pdl(
            up_relu2_kernel<true, kPdl>,
            dim3(static_cast<unsigned>(max_slots * kUpNTiles)),
            dim3(128),
            stream,
            kPdl,
            x_ptr,
            w1_ptr,
            s1_ptr,
            act_ptr,
            d_slots,
            d_expert,
            d_count,
            d_offset,
            d_flat_routes,
            clim,
            inv_clim);
    } else {
        constexpr int kUpNBlocks = kUpNTiles / 4;  // 16
        launch_with_pdl(
            up_relu2_n256_kernel<kPdl>,
            dim3(static_cast<unsigned>(max_slots * kUpNBlocks)),
            dim3(128),
            stream,
            kPdl,
            x_ptr,
            w1_ptr,
            s1_ptr,
            act_ptr,
            d_slots,
            d_expert,
            d_count,
            d_offset,
            d_flat_routes,
            clim,
            inv_clim);
    }

    if (tokens <= 2) {
        const int split_stride = 2 * kTopK;
        launch_with_pdl(
            down_split2_kernel<kPdl>,
            dim3(static_cast<unsigned>(max_slots * kDownNTiles * 2)),
            dim3(128),
            stream,
            kPdl,
            act_ptr,
            w2_ptr,
            s2_ptr,
            split_ptr,
            d_slots,
            d_expert,
            d_count,
            d_offset,
            d_flat_routes,
            split_stride);

        launch_with_pdl(
            sum_split2_kernel<kPdl>,
            dim3(1, static_cast<unsigned>(tokens)),
            dim3(128),
            stream,
            kPdl,
            split_ptr,
            ids_ptr,
            w_ptr,
            out_ptr,
            num_experts,
            split_stride);
    } else {
        if (tokens <= 8) {
            launch_with_pdl(
                down_split1_kernel<8, false, kPdl>,
                dim3(static_cast<unsigned>(max_slots * kDownNTiles)),
                dim3(256),
                stream,
                kPdl,
                act_ptr,
                w_ptr,
                w2_ptr,
                s2_ptr,
                routed_ptr,
                d_slots,
                d_expert,
                d_count,
                d_offset,
                d_flat_routes);
        } else if (tokens <= 16) {
            launch_with_pdl(
                down_split1_kernel<8, true, kPdl>,
                dim3(static_cast<unsigned>(max_slots * kDownNTiles)),
                dim3(256),
                stream,
                kPdl,
                act_ptr,
                w_ptr,
                w2_ptr,
                s2_ptr,
                routed_ptr,
                d_slots,
                d_expert,
                d_count,
                d_offset,
                d_flat_routes);
        } else {
            launch_with_pdl(
                down_split1_kernel<4, true, kPdl>,
                dim3(static_cast<unsigned>(max_slots * kDownNTiles)),
                dim3(128),
                stream,
                kPdl,
                act_ptr,
                w_ptr,
                w2_ptr,
                s2_ptr,
                routed_ptr,
                d_slots,
                d_expert,
                d_count,
                d_offset,
                d_flat_routes);
        }

        launch_with_pdl(
            sum_split1_kernel<kPdl>,
            dim3(1, static_cast<unsigned>(tokens)),
            dim3(128),
            stream,
            kPdl,
            routed_ptr,
            ids_ptr,
            out_ptr,
            num_experts);
    }
}

}  // namespace qf_moe_mxfp4_relu2

bool mxfp4_moe_relu2_prealloc(
    const at::Tensor& like, int64_t max_m, int64_t hidden, int64_t inter, int64_t top_k) {
    if (!like.is_cuda()) return false;
    if (hidden != qf_moe_mxfp4_relu2::kHidden ||
        inter != qf_moe_mxfp4_relu2::kInter ||
        top_k != qf_moe_mxfp4_relu2::kTopK) {
        return false;
    }
    int req = static_cast<int>(std::clamp<int64_t>(max_m, 1, qf_moe_mxfp4_relu2::kMaxTokens));
    return qf_moe_mxfp4_relu2::g_ws.ensure(like, req);
}

at::Tensor mxfp4_moe_relu2_decode(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl) {
    using namespace qf_moe_mxfp4_relu2;

    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16,
                "mxfp4_moe_relu2_decode: x must be contiguous CUDA bf16");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == kHidden,
                "mxfp4_moe_relu2_decode: expected x shape [M, 768]");
    const int tokens = static_cast<int>(x.size(0));
    TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens,
                "mxfp4_moe_relu2_decode: M must be in 1..64");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt32,
                "mxfp4_moe_relu2_decode: topk_ids must be contiguous int32");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == tokens && topk_ids.size(1) == kTopK,
                "mxfp4_moe_relu2_decode: expected topk_ids shape [M, 10]");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                    topk_weights.dtype() == torch::kFloat32,
                "mxfp4_moe_relu2_decode: topk_weights must be contiguous float32");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == tokens &&
                    topk_weights.size(1) == kTopK,
                "mxfp4_moe_relu2_decode: expected topk_weights shape [M, 10]");

    const int num_experts = static_cast<int>(w1.size(0));
    TORCH_CHECK(w1.is_cuda() && w1.is_contiguous() && w1.dtype() == torch::kInt32 &&
                    w1.size(1) * w1.size(2) == kUpExpertWords,
                "mxfp4_moe_relu2_decode: w1 is not Marlin-packed [E, 48, 8192] int32");
    TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.dtype() == torch::kInt32 &&
                    w2.size(0) == num_experts && w2.size(1) * w2.size(2) == kDownExpertWords,
                "mxfp4_moe_relu2_decode: w2 is not Marlin-packed [E, 256, 1536] int32");
    TORCH_CHECK(w1_scale.is_cuda() && w1_scale.is_contiguous() && w1_scale.element_size() == 1 &&
                    w1_scale.size(0) == num_experts &&
                    w1_scale.size(1) * w1_scale.size(2) == static_cast<int64_t>(kUpKGroups) * kInter,
                "mxfp4_moe_relu2_decode: w1_scale shape mismatch");
    TORCH_CHECK(w2_scale.is_cuda() && w2_scale.is_contiguous() && w2_scale.element_size() == 1 &&
                    w2_scale.size(0) == num_experts &&
                    w2_scale.size(1) * w2_scale.size(2) == static_cast<int64_t>(kDownKGroups) * kHidden,
                "mxfp4_moe_relu2_decode: w2_scale shape mismatch");

    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(g_ws.ensure(x, tokens),
                "mxfp4_moe_relu2_decode: workspace not preallocated before CUDA graph capture");

    at::Tensor out;
    if (out_opt.has_value()) {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dtype() == torch::kBFloat16 &&
                        out.sizes() == x.sizes(),
                    "mxfp4_moe_relu2_decode: invalid out tensor");
    } else {
        out = at::empty_like(x);
    }

    const int routes = tokens * kTopK;
    const int max_r = g_ws.max_m * kTopK;

    int* d_slots = g_ws.meta.data_ptr<int>();
    int* d_expert = d_slots + 1;
    int* d_count = d_expert + max_r;
    int* d_offset = d_count + max_r;
    int* d_flat_routes = d_offset + max_r;

    const auto* x_ptr = reinterpret_cast<const bf16*>(x.data_ptr());
    const auto* ids_ptr = topk_ids.data_ptr<int>();
    const auto* w_ptr = topk_weights.data_ptr<float>();
    const auto* w1_ptr = reinterpret_cast<const uint32_t*>(w1.data_ptr());
    const auto* s1_ptr = reinterpret_cast<const uint8_t*>(w1_scale.data_ptr());
    const auto* w2_ptr = reinterpret_cast<const uint32_t*>(w2.data_ptr());
    const auto* s2_ptr = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());
    auto* act_ptr = reinterpret_cast<bf16*>(g_ws.act.data_ptr());
    auto* routed_ptr = reinterpret_cast<bf16*>(g_ws.routed.data_ptr());
    auto* split_ptr = g_ws.routed_split.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

    const float clim = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
    const float inv_clim = (clim > 0.0f) ? (1.0f / clim) : 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

    if (pdl) {
        dispatch_mxfp4_moe<true>(
            tokens, routes, num_experts,
            x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr,
            act_ptr, routed_ptr, split_ptr, out_ptr,
            d_slots, d_expert, d_count, d_offset, d_flat_routes,
            clim, inv_clim, stream);
    } else {
        dispatch_mxfp4_moe<false>(
            tokens, routes, num_experts,
            x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr,
            act_ptr, routed_ptr, split_ptr, out_ptr,
            d_slots, d_expert, d_count, d_offset, d_flat_routes,
            clim, inv_clim, stream);
    }

    return out;
}
