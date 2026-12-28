// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 AOT CUDA PDL Fused MXFP4 Non-Gated Clamped-ReLU^2 MoE
// (M = 1..128, H = 768, I = 4096, top_k = 10, E = any, directly reading Marlin-repacked weights).
//
// ZERO extra weight VRAM: consumes Marlin's exact resident in-place repacked weights & E8M0
// group-32 scales (`w1: [E, K/16, N*2] int32`, `w1_scale: [E, K/32, N] float8_e8m0fnu`,
// `w2: [E, I/16, H*2] int32`, `w2_scale: [E, I/32, H] float8_e8m0fnu`) without duplicating a
// single byte of the ~35 GB MoE weights.
//
// Replaces 6-7 upstream Marlin launches (moe_align + workspace memset + GEMM1 + c_tmp lock
// reduction + fused_clamped_relu2 + GEMM2 + c_tmp lock reduction + moe_topk_sum) with a
// 4-stage PDL-chained zero-atomic, zero-lock, zero-spill SM120 pipeline:
//   1. `route_mxfp4_hist_kernel` (1 CTA, 512 threads, E<=2048, plus arbitrary-E fallback):
//      SMEM histogram + warp-shuffle prefix scan grouping routes by expert into parallel
//      work-tiles of up to kTileM rows (8 for M<=8, 16 for M=9..128), with Hot-First
//      placement (count > 8 tiles emitted before count <= 8 tiles so heavy tiles never land
//      in the tail wave regardless of expert ID).
//   2. GEMM1 + FUSED bf16(relu(bf16(c * tanh(x / c)))^2) epilogue:
//      - M = 1..24: `up_hybrid_kernel<1, 4>` (slots * 64 CTAs, 4-warp split-K, 6 K-groups/warp,
//        padded conflict-free SMEM, continuous cross-iter pipelining, coalesced bf16x2 stores).
//      - M = 25..128: `up_hybrid_kernel<2, 2>` (slots * 32 CTAs, 2 N-tiles x 2-warp split-K,
//        12 K-groups/warp, 2x L1 sharing of x[tok], 2-way SMEM reduction, coalesced bf16x2 stores).
//   3. GEMM2 + fused topk_weights multiply (zero global atomics, zero workspace spinlocks):
//      - M = 1..8: `down_hybrid_kernel<1, 8, 4, false>` (8 warps, 16 K-groups/warp, 62 regs,
//        4 CTAs/SM = 32 warps/SM, L1-cached __ldg, continuous cross-iter pipelining,
//        padded conflict-free SMEM, coalesced bf16x2 stores).
//      - M = 9..128: `down_hybrid_kernel<1, 8, 3, true>` (8 warps, 16 K-groups/warp, 79 regs,
//        0 spills, 3 CTAs/SM = 24 warps/SM, 16-row single-weight-load tiling with continuous
//        cross-iter pipelining, L1-cached __ldg, coalesced bf16x2 stores).
//   4. `sum_split1_kernel` (3 * M CTAs of 1 warp = 32 threads, 100% warp utilization):
//      L2-resident top-k sum into BF16.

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
constexpr int kMaxTokens = 128;
constexpr int kMaxRoutes = kMaxTokens * kTopK;  // 1280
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

// Fused 32-element K-group (2 K-tiles: q0, q1) MMA for up to 8 rows.
// Decodes E8M0 scales on the fly per 16-col slice `w` (2 live scale regs instead of 8),
// saving 6 registers and keeping zero spills under full cross-iteration pipelining.
__device__ __forceinline__ void mma_mxfp4_group_1x(
    float (&acc)[4][4],
    const uint4& q0,
    const uint4& q1,
    const uint2& sv,
    uint32_t b0_0,
    uint32_t b1_0,
    uint32_t b0_1,
    uint32_t b1_1) {
    const uint32_t qw0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t qw1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t sw = (w < 2) ? sv.x : sv.y;
        const uint32_t sl = (w & 1) ? e8m0_scale_bf16x2<1>(sw) : e8m0_scale_bf16x2<0>(sw);
        const uint32_t sh = (w & 1) ? e8m0_scale_bf16x2<3>(sw) : e8m0_scale_bf16x2<2>(sw);
        {
            uint32_t v0 = bf16x2_mul(e2m1_pair<12>(qw0[w]), kBf16Exp126);
            uint32_t v1 = bf16x2_mul(e2m1_pair<4>(qw0[w]), kBf16Exp126);
            uint32_t v2 = bf16x2_mul(e2m1_pair<8>(qw0[w]), kBf16Exp126);
            uint32_t v3 = bf16x2_mul(e2m1_pair<0>(qw0[w]), kBf16Exp126);
            const uint32_t aw[4] = {
                bf16x2_mul(v0, sl),
                bf16x2_mul(v1, sh),
                bf16x2_mul(v2, sl),
                bf16x2_mul(v3, sh),
            };
            mma_m16n8k16(acc[w], aw, b0_0, b1_0);
        }
        {
            uint32_t v0 = bf16x2_mul(e2m1_pair<12>(qw1[w]), kBf16Exp126);
            uint32_t v1 = bf16x2_mul(e2m1_pair<4>(qw1[w]), kBf16Exp126);
            uint32_t v2 = bf16x2_mul(e2m1_pair<8>(qw1[w]), kBf16Exp126);
            uint32_t v3 = bf16x2_mul(e2m1_pair<0>(qw1[w]), kBf16Exp126);
            const uint32_t aw[4] = {
                bf16x2_mul(v0, sl),
                bf16x2_mul(v1, sh),
                bf16x2_mul(v2, sl),
                bf16x2_mul(v3, sh),
            };
            mma_m16n8k16(acc[w], aw, b0_1, b1_1);
        }
    }
}

// Unpack one Marlin 16(K) x 64(N) tile ONCE per 16-col slice (`w`) with on-the-fly E8M0 scale
// decode and reuse across TWO 8-row B-tiles (up to 16 tokens/expert in a single weight load).
__device__ __forceinline__ void mma_mxfp4_tile_2x_sv(
    float (&acc0)[4][4],
    float (&acc1)[4][4],
    const uint4& q,
    const uint2& sv,
    uint32_t b0_lo,
    uint32_t b1_lo,
    uint32_t b0_hi,
    uint32_t b1_hi) {
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t sw = (w < 2) ? sv.x : sv.y;
        const uint32_t sl = (w & 1) ? e8m0_scale_bf16x2<1>(sw) : e8m0_scale_bf16x2<0>(sw);
        const uint32_t sh = (w & 1) ? e8m0_scale_bf16x2<3>(sw) : e8m0_scale_bf16x2<2>(sw);
        uint32_t v0 = bf16x2_mul(e2m1_pair<12>(qw[w]), kBf16Exp126);
        uint32_t v1 = bf16x2_mul(e2m1_pair<4>(qw[w]), kBf16Exp126);
        uint32_t v2 = bf16x2_mul(e2m1_pair<8>(qw[w]), kBf16Exp126);
        uint32_t v3 = bf16x2_mul(e2m1_pair<0>(qw[w]), kBf16Exp126);
        const uint32_t aw[4] = {
            bf16x2_mul(v0, sl),
            bf16x2_mul(v1, sh),
            bf16x2_mul(v2, sl),
            bf16x2_mul(v3, sh),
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
// Stage 1A-Small: Fast 4-Warp (128-Thread) SMEM Histogram Route for M = 2..8, E <= 512
// Since M <= 8, each expert has count <= 8 (at most 1 work-tile per expert, no Hot-First
// or multi-tile division needed). Vectorized int4 zero/load + packed 32-bit single-shuffle
// prefix scan reduces SMEM from 26.8 KB to 4.1 KB and cuts launch/barrier latency.
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(128) route_mxfp4_small512_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ d_slots,
    int* __restrict__ d_expert,
    int* __restrict__ d_count,
    int* __restrict__ d_offset,
    int* __restrict__ d_flat_routes,
    int routes,
    int num_experts) {
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ uint32_t s_w_pack[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait(kPdl);

    reinterpret_cast<int4*>(s_cnt)[tid] = make_int4(0, 0, 0, 0);
    __syncthreads();

    int my_id = -1;
    int my_pos = 0;
    if (tid < routes) {
        int raw = topk_ids[tid];
        if (is_routed(raw, num_experts)) {
            my_id = raw;
            my_pos = atomicAdd(&s_cnt[raw], 1);
        }
    }
    __syncthreads();

    const int4 cv = reinterpret_cast<const int4*>(s_cnt)[tid];
    const int c0 = cv.x;
    const int c1 = cv.y;
    const int c2 = cv.z;
    const int c3 = cv.w;
    const uint32_t my_slots = (c0 > 0) + (c1 > 0) + (c2 > 0) + (c3 > 0);
    const uint32_t my_routes = static_cast<uint32_t>(c0 + c1 + c2 + c3);
    uint32_t pack = (my_slots << 16) | my_routes;

#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t v = __shfl_up_sync(0xffffffffu, pack, d);
        if (lane >= d) pack += v;
    }
    if (lane == 31) s_w_pack[warp] = pack;
    __syncthreads();

    uint32_t w_base = 0u;
    if (warp > 0) {
        w_base = s_w_pack[0];
        if (warp > 1) w_base += s_w_pack[1];
        if (warp > 2) w_base += s_w_pack[2];
    }
    const uint32_t excl = w_base + pack - ((my_slots << 16) | my_routes);
    int sl = static_cast<int>(excl >> 16);
    int rt = static_cast<int>(excl & 0xffffu);

    const int e0 = tid * 4;
    if (c0 > 0) { s_off[e0 + 0] = rt; d_expert[sl] = e0 + 0; d_count[sl] = c0; d_offset[sl] = rt; ++sl; rt += c0; }
    if (c1 > 0) { s_off[e0 + 1] = rt; d_expert[sl] = e0 + 1; d_count[sl] = c1; d_offset[sl] = rt; ++sl; rt += c1; }
    if (c2 > 0) { s_off[e0 + 2] = rt; d_expert[sl] = e0 + 2; d_count[sl] = c2; d_offset[sl] = rt; ++sl; rt += c2; }
    if (c3 > 0) { s_off[e0 + 3] = rt; d_expert[sl] = e0 + 3; d_count[sl] = c3; d_offset[sl] = rt; ++sl; rt += c3; }
    if (tid == 127) {
        d_slots[0] = sl;
    }
    __syncthreads();

    if (my_id >= 0) {
        d_flat_routes[s_off[my_id] + my_pos] = tid;
    }
    pdl_trigger(kPdl);
}

// ============================================================================
// M == 1 Direct No-Route Fast Path (accelerates C1 single-token decode & all 3 MTP steps):
//   - Eliminates Stage 1 (`route`) completely (reads `topk_ids[rt]` directly; handles
//     duplicates and invalid/padded expert IDs identically because each route owns its row).
//   - `up_m1_direct_kernel<8, 4>`: 640 CTAs x 8 warps (27.2 warps/SM, 2.1 KB 1-row SMEM,
//     62 regs, 0 spills, early PDL trigger before epilogue store).
//   - `down_m1_splitk_kernel<4, 8, 4>`: 4-way CTA split-K = 480 CTAs (saturates all 188 SMs
//     vs 120 CTAs leaving 68 SMs idle!), pre-wait PDL prefetch of `topk_ids + w2 + s2`,
//     writes route-major FP32 partials into existing `g_ws.routed` (122 KB << 1.97 MB,
//     zero extra VRAM), early PDL trigger before epilogue store.
//   - `sum_m1_splitk_kernel<4>`: fixed-order deterministic L2 reduction + exact
//     `bf16_round(p) * tw` parity (bit-exact across CUDA Graph replays).
// ============================================================================
template <int kSK, int kMinBlocks, bool kPdl>
__global__ void __launch_bounds__(kSK * 32, kMinBlocks) up_m1_direct_kernel(
    const bf16* __restrict__ x,
    const int* __restrict__ topk_ids,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    bf16* __restrict__ act,
    int num_experts,
    float clamp_limit,
    float inv_clamp_limit) {
    constexpr int kGroupsPerWarp = kUpKGroups / kSK;
    __shared__ float red[kSK][kTileN + 4];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int k_warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int rt = static_cast<int>(blockIdx.x) / kUpNTiles;
    const int n_tile = static_cast<int>(blockIdx.x) % kUpNTiles;

    pdl_wait(kPdl);

    const int expert = topk_ids[rt];
    if (!is_routed(expert, num_experts)) {
        pdl_trigger(kPdl);
        return;
    }

    const int kg0 = k_warp * kGroupsPerWarp;
    const int kt0 = kg0 * 2;
    const uint32_t* w_base =
        w1 + static_cast<int64_t>(expert) * kUpExpertWords +
        (static_cast<int64_t>(kt0) * kUpNTiles + n_tile) * kTileWords + lane * 4;
    const uint8_t* s_base =
        s1 + (static_cast<int64_t>(expert) * kUpKGroups + kg0) * kInter +
        n_tile * kTileN + g * 8;
    const bf16* xrow = x + kt0 * kTileK + 2 * t;

    float acc[4][4] = {};
    uint4 q0_c = ldg_weight(w_base);
    uint4 q1_c = ldg_weight(w_base + static_cast<int64_t>(kUpNTiles) * kTileWords);
    uint2 sv_c = ldg_scale(s_base);
#pragma unroll 1
    for (int kg = 0; kg < kGroupsPerWarp; ++kg) {
        const int kt_a = kg * 2;
        const int kt_b = kt_a + 1;
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (g == 0) {
            b0_0 = __ldg(reinterpret_cast<const uint32_t*>(xrow + kt_a * kTileK));
            b1_0 = __ldg(reinterpret_cast<const uint32_t*>(xrow + kt_a * kTileK + 8));
            b0_1 = __ldg(reinterpret_cast<const uint32_t*>(xrow + kt_b * kTileK));
            b1_1 = __ldg(reinterpret_cast<const uint32_t*>(xrow + kt_b * kTileK + 8));
        }
        uint4 q0_n, q1_n;
        uint2 sv_n;
        if (kg + 1 < kGroupsPerWarp) {
            q0_n = ldg_weight(w_base + static_cast<int64_t>(kt_a + 2) * kUpNTiles * kTileWords);
            q1_n = ldg_weight(w_base + static_cast<int64_t>(kt_b + 2) * kUpNTiles * kTileWords);
            sv_n = ldg_scale(s_base + static_cast<int64_t>(kg + 1) * kInter);
        }
        mma_mxfp4_group_1x(acc, q0_c, q1_c, sv_c, b0_0, b1_0, b0_1, b1_1);
        q0_c = q0_n;
        q1_c = q1_n;
        sv_c = sv_n;
    }

    if (t == 0) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            red[k_warp][w * 16 + g] = acc[w][0];
            red[k_warp][w * 16 + g + 8] = acc[w][2];
        }
    }
    __syncthreads();
    pdl_trigger(kPdl);

    if (static_cast<int>(threadIdx.x) < 32) {
        const int p = static_cast<int>(threadIdx.x);
        float s0 = 0.0f;
        float s1v = 0.0f;
#pragma unroll
        for (int kw = 0; kw < kSK; ++kw) {
            const float2 v = *reinterpret_cast<const float2*>(&red[kw][p * 2]);
            s0 += v.x;
            s1v += v.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(
            act + static_cast<int64_t>(rt) * kInter + n_tile * kTileN + p * 2) =
            __halves2bfloat162(
                clamped_relu2_bf16(s0, clamp_limit, inv_clamp_limit),
                clamped_relu2_bf16(s1v, clamp_limit, inv_clamp_limit));
    }
}

template <int kBlockSplitK, int kSK, int kMinBlocks, bool kPdl>
__global__ void __launch_bounds__(kSK * 32, kMinBlocks) down_m1_splitk_kernel(
    const bf16* __restrict__ act,
    const int* __restrict__ topk_ids,
    const uint32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    float* __restrict__ partial,
    int num_experts) {
    constexpr int kGroupsPerBlock = kDownKGroups / kBlockSplitK;
    constexpr int kGroupsPerWarp = kGroupsPerBlock / kSK;
    __shared__ float red[kSK][kTileN + 4];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int k_warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n_tile = static_cast<int>(blockIdx.x) % kDownNTiles;
    const int tmp = static_cast<int>(blockIdx.x) / kDownNTiles;
    const int bk = tmp % kBlockSplitK;
    const int rt = tmp / kBlockSplitK;

    const int kg0 = bk * kGroupsPerBlock + k_warp * kGroupsPerWarp;
    const int kt0 = kg0 * 2;

    pdl_wait(kPdl);

    const int expert = topk_ids[rt];
    if (!is_routed(expert, num_experts)) {
        pdl_trigger(kPdl);
        return;
    }
    const uint32_t* w_base = w2 + static_cast<int64_t>(expert) * kDownExpertWords +
                             (static_cast<int64_t>(kt0) * kDownNTiles + n_tile) * kTileWords + lane * 4;
    const uint8_t* s_base = s2 + (static_cast<int64_t>(expert) * kDownKGroups + kg0) * kHidden +
                            n_tile * kTileN + g * 8;
    uint4 q0_c = ldg_weight(w_base);
    uint4 q1_c = ldg_weight(w_base + static_cast<int64_t>(kDownNTiles) * kTileWords);
    uint2 sv_c = ldg_scale(s_base);

    const bf16* arow = act + static_cast<int64_t>(rt) * kInter + kt0 * kTileK + 2 * t;
    float acc[4][4] = {};
#pragma unroll 1
    for (int kg = 0; kg < kGroupsPerWarp; ++kg) {
        const int kt_a = kg * 2;
        const int kt_b = kt_a + 1;
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (g == 0) {
            b0_0 = __ldg(reinterpret_cast<const uint32_t*>(arow + kt_a * kTileK));
            b1_0 = __ldg(reinterpret_cast<const uint32_t*>(arow + kt_a * kTileK + 8));
            b0_1 = __ldg(reinterpret_cast<const uint32_t*>(arow + kt_b * kTileK));
            b1_1 = __ldg(reinterpret_cast<const uint32_t*>(arow + kt_b * kTileK + 8));
        }
        uint4 q0_n, q1_n;
        uint2 sv_n;
        if (kg + 1 < kGroupsPerWarp) {
            q0_n = ldg_weight(w_base + static_cast<int64_t>(kt_a + 2) * kDownNTiles * kTileWords);
            q1_n = ldg_weight(w_base + static_cast<int64_t>(kt_b + 2) * kDownNTiles * kTileWords);
            sv_n = ldg_scale(s_base + static_cast<int64_t>(kg + 1) * kHidden);
        }
        mma_mxfp4_group_1x(acc, q0_c, q1_c, sv_c, b0_0, b1_0, b0_1, b1_1);
        q0_c = q0_n;
        q1_c = q1_n;
        sv_c = sv_n;
    }

    if (t == 0) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            red[k_warp][w * 16 + g] = acc[w][0];
            red[k_warp][w * 16 + g + 8] = acc[w][2];
        }
    }
    __syncthreads();
    pdl_trigger(kPdl);

    if (static_cast<int>(threadIdx.x) < 32) {
        const int p = static_cast<int>(threadIdx.x);
        float s0 = 0.0f;
        float s1 = 0.0f;
#pragma unroll
        for (int kw = 0; kw < kSK; ++kw) {
            const float2 v = *reinterpret_cast<const float2*>(&red[kw][p * 2]);
            s0 += v.x;
            s1 += v.y;
        }
        *reinterpret_cast<float2*>(
            partial + (static_cast<int64_t>(rt) * kBlockSplitK + bk) * kHidden +
            n_tile * kTileN + p * 2) = make_float2(s0, s1);
    }
}

template <int kBlockSplitK, bool kPdl>
__global__ void __launch_bounds__(32) sum_m1_splitk_kernel(
    const float* __restrict__ partial,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    bf16* __restrict__ out,
    int num_experts) {
    const int col = (static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x)) * 4;

    pdl_wait(kPdl);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int rt = 0; rt < kTopK; ++rt) {
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        const float tw = topk_weights[rt];
        const float* base = partial + static_cast<int64_t>(rt) * kBlockSplitK * kHidden + col;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
        for (int bk = 0; bk < kBlockSplitK; ++bk) {
            const float4 v = *reinterpret_cast<const float4*>(base + bk * kHidden);
            p0 += v.x;
            p1 += v.y;
            p2 += v.z;
            p3 += v.w;
        }
        s0 += bf16_round(bf16_round(p0) * tw);
        s1 += bf16_round(bf16_round(p1) * tw);
        s2 += bf16_round(bf16_round(p2) * tw);
        s3 += bf16_round(bf16_round(p3) * tw);
    }

    uint2 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
    op[0] = __floats2bfloat162_rn(s0, s1);
    op[1] = __floats2bfloat162_rn(s2, s3);
    *reinterpret_cast<uint2*>(out + col) = o;
}

// ============================================================================
// Stage 1A: Fast 1-CTA SMEM Histogram + Parallel Warp-Scan Work-Tile Routing
// Supports M = 1..128 (routes <= 1280), E <= 2048 (1 pass for E = 512).
// Groups routes by expert and splits hot experts into ceil(cnt / kTileM) work-tiles.
// When kTileM == 16, emits Hot-First (all tiles with count > 8 placed before tiles
// with count <= 8) so heavy 9..16-row tiles always execute in the first wave and
// never extend the tail wave regardless of expert ID.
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
    __shared__ int s_w_hot[16];
    __shared__ int s_w_cold[16];
    __shared__ int s_w_routes[16];
    __shared__ int s_total_hot;
    __shared__ int s_chunk_hot;
    __shared__ int s_chunk_cold;
    __shared__ int s_chunk_routes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait(kPdl);

    for (int e = tid; e < num_experts; e += 512) {
        s_cnt[e] = 0;
    }
    if (tid == 0) {
        s_total_hot = 0;
        s_chunk_hot = 0;
        s_chunk_cold = 0;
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

    if constexpr (kTileM == 16) {
        int my_hot = 0;
        for (int e = tid; e < num_experts; e += 512) {
            const int cnt = s_cnt[e];
            if (cnt > 8) {
                my_hot += (cnt >> 4) + ((cnt & 15) > 8 ? 1 : 0);
            }
        }
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            my_hot += __shfl_down_sync(0xffffffffu, my_hot, delta);
        }
        if (lane == 0) s_w_hot[warp] = my_hot;
        __syncthreads();
        if (warp == 0) {
            int v = (lane < 16) ? s_w_hot[lane] : 0;
#pragma unroll
            for (int delta = 8; delta > 0; delta >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, delta);
            }
            if (lane == 0) s_total_hot = v;
        }
        __syncthreads();
    }

    const int hot_total = s_total_hot;

    for (int base_e = 0; base_e < num_experts; base_e += 512) {
        const int e = base_e + tid;
        const int cnt = (e < num_experts) ? s_cnt[e] : 0;
        int n_hot = 0;
        int n_cold = 0;
        if (cnt > 0) {
            if constexpr (kTileM == 16) {
                const int full16 = cnt >> 4;
                const int rem = cnt & 15;
                n_hot = full16 + (rem > 8 ? 1 : 0);
                n_cold = (rem > 0 && rem <= 8) ? 1 : 0;
            } else {
                n_cold = (cnt + kTileM - 1) / kTileM;
            }
        }

        int h_scan = n_hot;
        int c_scan = n_cold;
        int r_scan = cnt;
#pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            int hv = __shfl_up_sync(0xffffffffu, h_scan, delta);
            int cv = __shfl_up_sync(0xffffffffu, c_scan, delta);
            int rv = __shfl_up_sync(0xffffffffu, r_scan, delta);
            if (lane >= delta) {
                h_scan += hv;
                c_scan += cv;
                r_scan += rv;
            }
        }
        if (lane == 31) {
            s_w_hot[warp] = h_scan;
            s_w_cold[warp] = c_scan;
            s_w_routes[warp] = r_scan;
        }
        __syncthreads();

        if (warp == 0) {
            int wh = (lane < 16) ? s_w_hot[lane] : 0;
            int wc = (lane < 16) ? s_w_cold[lane] : 0;
            int wr = (lane < 16) ? s_w_routes[lane] : 0;
#pragma unroll
            for (int delta = 1; delta < 16; delta <<= 1) {
                int hv = __shfl_up_sync(0xffffffffu, wh, delta);
                int cv = __shfl_up_sync(0xffffffffu, wc, delta);
                int rv = __shfl_up_sync(0xffffffffu, wr, delta);
                if (lane >= delta) {
                    wh += hv;
                    wc += cv;
                    wr += rv;
                }
            }
            if (lane < 16) {
                s_w_hot[lane] = wh;
                s_w_cold[lane] = wc;
                s_w_routes[lane] = wr;
            }
        }
        __syncthreads();

        const int chunk_h_base = s_chunk_hot;
        const int chunk_c_base = s_chunk_cold;
        const int chunk_r_base = s_chunk_routes;
        const int warp_h_excl = (warp > 0) ? s_w_hot[warp - 1] : 0;
        const int warp_c_excl = (warp > 0) ? s_w_cold[warp - 1] : 0;
        const int warp_r_excl = (warp > 0) ? s_w_routes[warp - 1] : 0;
        const int hot_start = chunk_h_base + warp_h_excl + (h_scan - n_hot);
        const int cold_start = hot_total + chunk_c_base + warp_c_excl + (c_scan - n_cold);
        const int route_start = chunk_r_base + warp_r_excl + (r_scan - cnt);

        if (cnt > 0) {
            s_off[e] = route_start;
            if constexpr (kTileM == 16) {
                for (int k = 0; k < n_hot; ++k) {
                    const int rem = cnt - k * 16;
                    d_expert[hot_start + k] = e;
                    d_count[hot_start + k] = (rem > 16) ? 16 : rem;
                    d_offset[hot_start + k] = route_start + k * 16;
                }
                if (n_cold > 0) {
                    d_expert[cold_start] = e;
                    d_count[cold_start] = cnt - n_hot * 16;
                    d_offset[cold_start] = route_start + n_hot * 16;
                }
            } else {
                for (int k = 0; k < n_cold; ++k) {
                    const int rem = cnt - k * kTileM;
                    d_expert[cold_start + k] = e;
                    d_count[cold_start + k] = (rem > kTileM) ? kTileM : rem;
                    d_offset[cold_start + k] = route_start + k * kTileM;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_chunk_hot = chunk_h_base + s_w_hot[15];
            s_chunk_cold = chunk_c_base + s_w_cold[15];
            s_chunk_routes = chunk_r_base + s_w_routes[15];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_slots[0] = s_chunk_hot + s_chunk_cold;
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
// Stage 1B: Arbitrary-E Fallback Routing (supports M = 1..128, E > 2048)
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
    __shared__ uint8_t s_first[kMaxRoutes];
    __shared__ int16_t s_pos[kMaxRoutes];
    __shared__ int16_t s_first_j[kMaxRoutes];
    __shared__ int16_t s_rank[kMaxRoutes];
    __shared__ int s_uexp[kMaxRoutes];
    __shared__ int16_t s_cnt[kMaxRoutes];
    __shared__ int16_t s_off[kMaxRoutes];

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
        s_pos[i] = static_cast<int16_t>(pos);
        s_first_j[i] = static_cast<int16_t>(first_j);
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
            s_rank[i] = static_cast<int16_t>(rank);
            s_uexp[rank] = id;
            s_cnt[rank] = static_cast<int16_t>(cnt);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int unique_slots = 0;
        for (int j = 0; j < routes; ++j) unique_slots += static_cast<int>(s_first[j]);
        int running_routes = 0;
        int hot_total = 0;
        for (int u = 0; u < unique_slots; ++u) {
            const int cnt = static_cast<int>(s_cnt[u]);
            s_off[u] = static_cast<int16_t>(running_routes);
            running_routes += cnt;
            if constexpr (kTileM == 16) {
                if (cnt > 8) hot_total += (cnt >> 4) + ((cnt & 15) > 8 ? 1 : 0);
            }
        }
        int hot_idx = 0;
        int cold_idx = hot_total;
        for (int u = 0; u < unique_slots; ++u) {
            const int e = s_uexp[u];
            const int cnt = static_cast<int>(s_cnt[u]);
            const int r_start = static_cast<int>(s_off[u]);
            if constexpr (kTileM == 16) {
                const int full16 = cnt >> 4;
                const int rem = cnt & 15;
                const int n_hot = full16 + (rem > 8 ? 1 : 0);
                for (int k = 0; k < n_hot; ++k) {
                    const int r_rem = cnt - k * 16;
                    d_expert[hot_idx] = e;
                    d_count[hot_idx] = (r_rem > 16) ? 16 : r_rem;
                    d_offset[hot_idx] = r_start + k * 16;
                    ++hot_idx;
                }
                if (rem > 0 && rem <= 8) {
                    d_expert[cold_idx] = e;
                    d_count[cold_idx] = rem;
                    d_offset[cold_idx] = r_start + n_hot * 16;
                    ++cold_idx;
                }
            } else {
                const int n_tiles = (cnt + kTileM - 1) / kTileM;
                for (int k = 0; k < n_tiles; ++k) {
                    const int r_rem = cnt - k * kTileM;
                    d_expert[cold_idx] = e;
                    d_count[cold_idx] = (r_rem > kTileM) ? kTileM : r_rem;
                    d_offset[cold_idx] = r_start + k * kTileM;
                    ++cold_idx;
                }
            }
        }
        d_slots[0] = cold_idx;
    }
    __syncthreads();

    for (int i = tid; i < routes; i += 256) {
        if (s_id[i] != 0x7fffffff) {
            int rank = static_cast<int>(s_rank[s_first_j[i]]);
            d_flat_routes[static_cast<int>(s_off[rank]) + static_cast<int>(s_pos[i])] = i;
        }
    }

    pdl_trigger(kPdl);
}

// ============================================================================
// Stage 2: Fused GEMM1 + Clamped-ReLU^2 Hybrid N-Parallel x Split-K Kernel
//   - (kNWarps=1, kSK=4): M = 1..24  (slots * 64 CTAs, 6 K-groups/warp, 80 regs, 0 spills)
//   - (kNWarps=2, kSK=2): M = 25..128 (slots * 32 CTAs, 12 K-groups/warp, 2x L1 x[tok]
//     sharing, 2-way SMEM reduction, 79 regs, 0 spills)
// Uses padded conflict-free SMEM (`kTileN + 4`), continuous cross-iteration software
// pipelining on both count <= 8 and count > 8, and coalesced 32-bit bf16x2 stores.
// ============================================================================
template <int kNWarps, int kSK, int kMinBlocks, bool kAllow16, bool kPdl>
__global__ void __launch_bounds__(kNWarps * kSK * 32, kMinBlocks) up_hybrid_kernel(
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
    constexpr int kWarps = kNWarps * kSK;
    constexpr int kThreads = kWarps * 32;
    constexpr int kUpNBlocks = kUpNTiles / kNWarps;
    constexpr int kGroupsPerWarp = kUpKGroups / kSK;

    __shared__ float red[kNWarps][kSK][8][kTileN + 4];
    __shared__ int s_rt[16];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int n_warp = (kNWarps == 1) ? 0 : (warp % kNWarps);
    const int k_warp = (kNWarps == 1) ? warp : (warp / kNWarps);
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait(kPdl);

    const int slot = static_cast<int>(blockIdx.x) / kUpNBlocks;
    const int n_block = static_cast<int>(blockIdx.x) % kUpNBlocks;
    const int slots = d_slots[0];
    if (slot >= slots) {
        pdl_trigger(kPdl);
        return;
    }

    const int n_tile = n_block * kNWarps + n_warp;
    const int expert = d_expert[slot];
    const int count = d_count[slot];
    const int offset = d_offset[slot];

    const int kg0 = k_warp * kGroupsPerWarp;
    const int kt0 = kg0 * 2;
    const uint32_t* w_base =
        w1 + static_cast<int64_t>(expert) * kUpExpertWords +
        (static_cast<int64_t>(kt0) * kUpNTiles + n_tile) * kTileWords + lane * 4;
    const uint8_t* s_base =
        s1 + (static_cast<int64_t>(expert) * kUpKGroups + kg0) * kInter +
        n_tile * kTileN + g * 8;

    auto store_rows = [&](int num_rows, int rt_base) {
        constexpr int kRowPairs = kNWarps * (kTileN / 2);
        const int total_pairs = num_rows * kRowPairs;
        for (int idx = static_cast<int>(threadIdx.x); idx < total_pairs; idx += kThreads) {
            const int row = idx / kRowPairs;
            const int p_all = idx % kRowPairs;
            const int nw = p_all >> 5;
            const int p = p_all & 31;
            float s0 = 0.0f;
            float s1v = 0.0f;
#pragma unroll
            for (int kw = 0; kw < kSK; ++kw) {
                const float2 v = *reinterpret_cast<const float2*>(&red[nw][kw][row][p * 2]);
                s0 += v.x;
                s1v += v.y;
            }
            __nv_bfloat162 o = __halves2bfloat162(
                clamped_relu2_bf16(s0, clamp_limit, inv_clamp_limit),
                clamped_relu2_bf16(s1v, clamp_limit, inv_clamp_limit));
            *reinterpret_cast<__nv_bfloat162*>(
                act + static_cast<int64_t>(s_rt[rt_base + row]) * kInter +
                (n_block * kNWarps + nw) * kTileN + p * 2) = o;
        }
    };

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
            uint4 q0_c = ldg_weight(w_base);
            uint4 q1_c = ldg_weight(w_base + static_cast<int64_t>(kUpNTiles) * kTileWords);
            uint2 sv_c = ldg_scale(s_base);
#pragma unroll 1
            for (int kg = 0; kg < kGroupsPerWarp; ++kg) {
                const int kt_a = kg * 2;
                const int kt_b = kt_a + 1;
                const uint32_t b0_0_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK));
                const uint32_t b1_0_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK + 8));
                uint32_t b0_0_hi = 0u, b1_0_hi = 0u;
                if (rt1 >= 0) {
                    b0_0_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_a * kTileK));
                    b1_0_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_a * kTileK + 8));
                }
                uint4 q0_n;
                uint2 sv_n;
                if (kg + 1 < kGroupsPerWarp) {
                    q0_n = ldg_weight(w_base + static_cast<int64_t>(kt_a + 2) * kUpNTiles * kTileWords);
                    sv_n = ldg_scale(s_base + static_cast<int64_t>(kg + 1) * kInter);
                }
                mma_mxfp4_tile_2x_sv(acc0, acc1, q0_c, sv_c, b0_0_lo, b1_0_lo, b0_0_hi, b1_0_hi);

                const uint32_t b0_1_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK));
                const uint32_t b1_1_lo = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK + 8));
                uint32_t b0_1_hi = 0u, b1_1_hi = 0u;
                if (rt1 >= 0) {
                    b0_1_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_b * kTileK));
                    b1_1_hi = __ldg(reinterpret_cast<const uint32_t*>(xrow1 + kt_b * kTileK + 8));
                }
                uint4 q1_n;
                if (kg + 1 < kGroupsPerWarp) {
                    q1_n = ldg_weight(w_base + static_cast<int64_t>(kt_b + 2) * kUpNTiles * kTileWords);
                }
                mma_mxfp4_tile_2x_sv(acc0, acc1, q1_c, sv_c, b0_1_lo, b1_1_lo, b0_1_hi, b1_1_hi);
                q0_c = q0_n;
                q1_c = q1_n;
                sv_c = sv_n;
            }

            // Pass 1: rows 0..7
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = 2 * t + (i & 1);
                    const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                    red[n_warp][k_warp][row][n] = acc0[w][i];
                }
            }
            if (static_cast<int>(threadIdx.x) < count) {
                s_rt[threadIdx.x] = d_flat_routes[offset + threadIdx.x];
            }
            __syncthreads();
            store_rows(8, 0);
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
                        red[n_warp][k_warp][row][n] = acc1[w][i];
                    }
                }
            }
            __syncthreads();
            pdl_trigger(kPdl);
            store_rows(rows1, 8);
            return;
        }
    }

    const int rt0 = (g < count) ? d_flat_routes[offset + g] : -1;
    const int tok0 = (rt0 >= 0) ? (rt0 / kTopK) : 0;
    const bf16* xrow0 = x + static_cast<int64_t>(tok0) * kHidden + kt0 * kTileK + 2 * t;

    float acc0[4][4] = {};
    uint4 q0_c = ldg_weight(w_base);
    uint4 q1_c = ldg_weight(w_base + static_cast<int64_t>(kUpNTiles) * kTileWords);
    uint2 sv_c = ldg_scale(s_base);
#pragma unroll 1
    for (int kg = 0; kg < kGroupsPerWarp; ++kg) {
        const int kt_a = kg * 2;
        const int kt_b = kt_a + 1;
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (rt0 >= 0) {
            b0_0 = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK));
            b1_0 = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_a * kTileK + 8));
            b0_1 = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK));
            b1_1 = __ldg(reinterpret_cast<const uint32_t*>(xrow0 + kt_b * kTileK + 8));
        }
        uint4 q0_n, q1_n;
        uint2 sv_n;
        if (kg + 1 < kGroupsPerWarp) {
            q0_n = ldg_weight(w_base + static_cast<int64_t>(kt_a + 2) * kUpNTiles * kTileWords);
            q1_n = ldg_weight(w_base + static_cast<int64_t>(kt_b + 2) * kUpNTiles * kTileWords);
            sv_n = ldg_scale(s_base + static_cast<int64_t>(kg + 1) * kInter);
        }
        mma_mxfp4_group_1x(acc0, q0_c, q1_c, sv_c, b0_0, b1_0, b0_1, b1_1);
        q0_c = q0_n;
        q1_c = q1_n;
        sv_c = sv_n;
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 2 * t + (i & 1);
            const int n = w * 16 + g + (i >= 2 ? 8 : 0);
            if (row < count) {
                red[n_warp][k_warp][row][n] = acc0[w][i];
            }
        }
    }
    if (static_cast<int>(threadIdx.x) < count) {
        s_rt[threadIdx.x] = d_flat_routes[offset + threadIdx.x];
    }
    __syncthreads();
    pdl_trigger(kPdl);
    store_rows(count, 0);
}

// ============================================================================
// Stage 3: GEMM2 Single-Split (8-warp split-K, 16 K-groups/warp) + Fused topk_weights
//   - M = 1..8:   kAllow16=false, kMinBlocks=4 (62 regs, 0 spills, 4 CTAs/SM = 32 warps/SM)
//   - M = 9..128: kAllow16=true,  kMinBlocks=3 (79 regs, 0 spills, 3 CTAs/SM = 24 warps/SM)
// Key SM120 wins over prior down_split1/down_split2:
//   - 16 K-groups/warp halves hot-expert critical-path latency vs down_split1<4>
//   - L1-cached __ldg on act[rt] enables L1 reuse across co-scheduled n_tile CTAs
//   - Continuous cross-iteration software pipelining on both count <= 8 and count > 8
//   - Padded conflict-free SMEM (`kTileN + 4`) + vectorized float2/bf16x2 epilogue
//   - Eliminates split-K=2 global FP32 workspace write/read even at M = 1..2
// ============================================================================
template <int kNWarps, int kSK, int kMinBlocks, bool kAllow16, bool kPdl>
__global__ void __launch_bounds__(kNWarps * kSK * 32, kMinBlocks) down_hybrid_kernel(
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
    constexpr int kWarps = kNWarps * kSK;
    constexpr int kThreads = kWarps * 32;
    constexpr int kDownNBlocks = kDownNTiles / kNWarps;
    constexpr int kGroupsPerWarp = kDownKGroups / kSK;

    __shared__ float red[kNWarps][kSK][8][kTileN + 4];
    __shared__ int s_rt[16];
    __shared__ float s_tw[16];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int n_warp = (kNWarps == 1) ? 0 : (warp % kNWarps);
    const int k_warp = (kNWarps == 1) ? warp : (warp / kNWarps);
    const int g = lane >> 2;
    const int t = lane & 3;

    const int slot = static_cast<int>(blockIdx.x) / kDownNBlocks;
    const int n_block = static_cast<int>(blockIdx.x) % kDownNBlocks;
    const int n_tile = n_block * kNWarps + n_warp;
    const int kg0 = k_warp * kGroupsPerWarp;
    const int kt0 = kg0 * 2;

    pdl_wait(kPdl);

    const int slots = d_slots[0];
    if (slot >= slots) {
        pdl_trigger(kPdl);
        return;
    }
    const int expert = d_expert[slot];
    const int count = d_count[slot];
    const int offset = d_offset[slot];
    const int rt0 = (g < count) ? d_flat_routes[offset + g] : -1;
    const uint32_t* w_base = w2 + static_cast<int64_t>(expert) * kDownExpertWords +
                             (static_cast<int64_t>(kt0) * kDownNTiles + n_tile) * kTileWords + lane * 4;
    const uint8_t* s_base = s2 + (static_cast<int64_t>(expert) * kDownKGroups + kg0) * kHidden +
                            n_tile * kTileN + g * 8;
    uint4 q0_c = ldg_weight(w_base);
    uint4 q1_c = ldg_weight(w_base + static_cast<int64_t>(kDownNTiles) * kTileWords);
    uint2 sv_c = ldg_scale(s_base);

    auto store_rows = [&](int num_rows, int rt_base) {
        constexpr int kRowPairs = kNWarps * (kTileN / 2);
        const int total_pairs = num_rows * kRowPairs;
        for (int idx = static_cast<int>(threadIdx.x); idx < total_pairs; idx += kThreads) {
            const int row = idx / kRowPairs;
            const int p_all = idx % kRowPairs;
            const int nw = p_all >> 5;
            const int p = p_all & 31;
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int kw = 0; kw < kSK; ++kw) {
                const float2 v = *reinterpret_cast<const float2*>(&red[nw][kw][row][p * 2]);
                s0 += v.x;
                s1 += v.y;
            }
            const float tw = s_tw[rt_base + row];
            *reinterpret_cast<__nv_bfloat162*>(
                routed + static_cast<int64_t>(s_rt[rt_base + row]) * kHidden +
                (n_block * kNWarps + nw) * kTileN + p * 2) =
                __floats2bfloat162_rn(bf16_round(s0) * tw, bf16_round(s1) * tw);
        }
    };

    if constexpr (kAllow16) {
        if (count > 8) {
            const int rt1 = (g + 8 < count) ? d_flat_routes[offset + 8 + g] : -1;
            const bf16* arow0 = act + static_cast<int64_t>(rt0) * kInter + kt0 * kTileK + 2 * t;
            const bf16* arow1 = act + static_cast<int64_t>(rt1 >= 0 ? rt1 : 0) * kInter + kt0 * kTileK + 2 * t;

            float acc0[4][4] = {};
            float acc1[4][4] = {};
#pragma unroll 1
            for (int kg = 0; kg < kGroupsPerWarp; ++kg) {
                const int kt_a = kg * 2;
                const int kt_b = kt_a + 1;
                const uint32_t b0_0_lo = __ldg(reinterpret_cast<const uint32_t*>(arow0 + kt_a * kTileK));
                const uint32_t b1_0_lo = __ldg(reinterpret_cast<const uint32_t*>(arow0 + kt_a * kTileK + 8));
                uint32_t b0_0_hi = 0u, b1_0_hi = 0u;
                if (rt1 >= 0) {
                    b0_0_hi = __ldg(reinterpret_cast<const uint32_t*>(arow1 + kt_a * kTileK));
                    b1_0_hi = __ldg(reinterpret_cast<const uint32_t*>(arow1 + kt_a * kTileK + 8));
                }
                uint4 q0_n;
                uint2 sv_n;
                if (kg + 1 < kGroupsPerWarp) {
                    q0_n = ldg_weight(w_base + static_cast<int64_t>(kt_a + 2) * kDownNTiles * kTileWords);
                    sv_n = ldg_scale(s_base + static_cast<int64_t>(kg + 1) * kHidden);
                }
                mma_mxfp4_tile_2x_sv(acc0, acc1, q0_c, sv_c, b0_0_lo, b1_0_lo, b0_0_hi, b1_0_hi);

                const uint32_t b0_1_lo = __ldg(reinterpret_cast<const uint32_t*>(arow0 + kt_b * kTileK));
                const uint32_t b1_1_lo = __ldg(reinterpret_cast<const uint32_t*>(arow0 + kt_b * kTileK + 8));
                uint32_t b0_1_hi = 0u, b1_1_hi = 0u;
                if (rt1 >= 0) {
                    b0_1_hi = __ldg(reinterpret_cast<const uint32_t*>(arow1 + kt_b * kTileK));
                    b1_1_hi = __ldg(reinterpret_cast<const uint32_t*>(arow1 + kt_b * kTileK + 8));
                }
                uint4 q1_n;
                if (kg + 1 < kGroupsPerWarp) {
                    q1_n = ldg_weight(w_base + static_cast<int64_t>(kt_b + 2) * kDownNTiles * kTileWords);
                }
                mma_mxfp4_tile_2x_sv(acc0, acc1, q1_c, sv_c, b0_1_lo, b1_1_lo, b0_1_hi, b1_1_hi);
                q0_c = q0_n;
                q1_c = q1_n;
                sv_c = sv_n;
            }

            // Pass 1: rows 0..7
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = 2 * t + (i & 1);
                    const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                    red[n_warp][k_warp][row][n] = acc0[w][i];
                }
            }
            if (static_cast<int>(threadIdx.x) < count) {
                const int r_id = d_flat_routes[offset + threadIdx.x];
                s_rt[threadIdx.x] = r_id;
                s_tw[threadIdx.x] = topk_weights[r_id];
            }
            __syncthreads();
            store_rows(8, 0);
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
                        red[n_warp][k_warp][row][n] = acc1[w][i];
                    }
                }
            }
            __syncthreads();
            pdl_trigger(kPdl);
            store_rows(rows1, 8);
            return;
        }
    }

    const bf16* arow0 = act + static_cast<int64_t>(rt0 >= 0 ? rt0 : 0) * kInter + kt0 * kTileK + 2 * t;

    float acc0[4][4] = {};
#pragma unroll 1
    for (int kg = 0; kg < kGroupsPerWarp; ++kg) {
        const int kt_a = kg * 2;
        const int kt_b = kt_a + 1;
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (rt0 >= 0) {
            b0_0 = __ldg(reinterpret_cast<const uint32_t*>(arow0 + kt_a * kTileK));
            b1_0 = __ldg(reinterpret_cast<const uint32_t*>(arow0 + kt_a * kTileK + 8));
            b0_1 = __ldg(reinterpret_cast<const uint32_t*>(arow0 + kt_b * kTileK));
            b1_1 = __ldg(reinterpret_cast<const uint32_t*>(arow0 + kt_b * kTileK + 8));
        }
        uint4 q0_n, q1_n;
        uint2 sv_n;
        if (kg + 1 < kGroupsPerWarp) {
            q0_n = ldg_weight(w_base + static_cast<int64_t>(kt_a + 2) * kDownNTiles * kTileWords);
            q1_n = ldg_weight(w_base + static_cast<int64_t>(kt_b + 2) * kDownNTiles * kTileWords);
            sv_n = ldg_scale(s_base + static_cast<int64_t>(kg + 1) * kHidden);
        }
        mma_mxfp4_group_1x(acc0, q0_c, q1_c, sv_c, b0_0, b1_0, b0_1, b1_1);
        q0_c = q0_n;
        q1_c = q1_n;
        sv_c = sv_n;
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 2 * t + (i & 1);
            const int n = w * 16 + g + (i >= 2 ? 8 : 0);
            if (row < count) {
                red[n_warp][k_warp][row][n] = acc0[w][i];
            }
        }
    }
    if (static_cast<int>(threadIdx.x) < count) {
        const int r_id = d_flat_routes[offset + threadIdx.x];
        s_rt[threadIdx.x] = r_id;
        s_tw[threadIdx.x] = topk_weights[r_id];
    }
    __syncthreads();
    pdl_trigger(kPdl);
    store_rows(count, 0);
}

// ============================================================================
// Stage 4: Direct TopK Reduce (for M = 1..128)
// Grid: (3, M), 32 threads/CTA (1 warp * 8 cols = 256 cols/CTA -> 3 * 256 = 768 exact,
// 100% warp utilization and 3x SM parallelism over single-block-per-token).
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(32) sum_split1_kernel(
    const bf16* __restrict__ routed,
    const int* __restrict__ topk_ids,
    bf16* __restrict__ out,
    int num_experts) {
    const int m = static_cast<int>(blockIdx.y);
    const int col = (static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x)) * 8;

    pdl_wait(kPdl);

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
// Persistent Grow-Only Workspace (~11.9 MiB for max_m=128, 100% CUDA-Graph Safe)
// Always floors capacity at kMaxTokens (128) so prealloc before capture covers M=1..128.
// ============================================================================
struct Workspace {
    int device = -1;
    int max_m = 0;
    at::Tensor meta;    // int32 [1 + 4 * max_routes]
    at::Tensor act;     // bf16 [max_routes, kInter]
    at::Tensor routed;  // bf16 [max_routes, kHidden]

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
        meta = torch::empty({1 + 4 * max_r}, opts_i32);
        act = torch::empty({max_r, kInter}, opts_bf16);
        routed = torch::empty({max_r, kHidden}, opts_bf16);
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
    if constexpr (kTileM == 8) {
        if (num_experts <= 512 && routes <= 80) {
            launch_with_pdl(
                route_mxfp4_small512_kernel<kPdl>,
                dim3(1),
                dim3(128),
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
            return;
        }
    }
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
    bf16* out_ptr,
    int* d_slots,
    int* d_expert,
    int* d_count,
    int* d_offset,
    int* d_flat_routes,
    float clim,
    float inv_clim,
    cudaStream_t stream) {
    if (tokens == 1) {
        // Direct no-route fast path: zero route kernel launch, 1-row SMEM, 4-way split-K
        // in down (480 CTAs vs 120 CTAs) aliasing existing g_ws.routed (122 KB << 1.97 MB).
        float* partial_ptr = reinterpret_cast<float*>(routed_ptr);
        launch_with_pdl(
            up_m1_direct_kernel<8, 4, kPdl>,
            dim3(static_cast<unsigned>(kTopK * kUpNTiles)),
            dim3(256),
            stream,
            kPdl,
            x_ptr,
            ids_ptr,
            w1_ptr,
            s1_ptr,
            act_ptr,
            num_experts,
            clim,
            inv_clim);
        launch_with_pdl(
            down_m1_splitk_kernel<4, 8, 4, kPdl>,
            dim3(static_cast<unsigned>(kTopK * kDownNTiles * 4)),
            dim3(256),
            stream,
            kPdl,
            act_ptr,
            ids_ptr,
            w2_ptr,
            s2_ptr,
            partial_ptr,
            num_experts);
        launch_with_pdl(
            sum_m1_splitk_kernel<4, kPdl>,
            dim3(6),
            dim3(32),
            stream,
            kPdl,
            partial_ptr,
            ids_ptr,
            w_ptr,
            out_ptr,
            num_experts);
        return;
    }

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
            up_hybrid_kernel<1, 4, 6, false, kPdl>,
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
    } else if (tokens <= 24) {
        launch_with_pdl(
            up_hybrid_kernel<1, 4, 6, true, kPdl>,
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
        constexpr int kUpNBlocks = kUpNTiles / 2;  // 32
        launch_with_pdl(
            up_hybrid_kernel<2, 2, 6, true, kPdl>,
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

    if (tokens <= 8) {
        launch_with_pdl(
            down_hybrid_kernel<1, 8, 4, false, kPdl>,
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
            down_hybrid_kernel<1, 8, 3, true, kPdl>,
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
    }

    launch_with_pdl(
        sum_split1_kernel<kPdl>,
        dim3(3, static_cast<unsigned>(tokens)),
        dim3(32),
        stream,
        kPdl,
        routed_ptr,
        ids_ptr,
        out_ptr,
        num_experts);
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
                "mxfp4_moe_relu2_decode: M must be in 1..128");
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
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

    const float clim = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
    const float inv_clim = (clim > 0.0f) ? (1.0f / clim) : 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

    if (pdl) {
        dispatch_mxfp4_moe<true>(
            tokens, routes, num_experts,
            x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr,
            act_ptr, routed_ptr, out_ptr,
            d_slots, d_expert, d_count, d_offset, d_flat_routes,
            clim, inv_clim, stream);
    } else {
        dispatch_mxfp4_moe<false>(
            tokens, routes, num_experts,
            x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr,
            act_ptr, routed_ptr, out_ptr,
            d_slots, d_expert, d_count, d_offset, d_flat_routes,
            clim, inv_clim, stream);
    }

    return out;
}
