// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 AOT CUDA PDL Compact-Sparse C2 Dynamic Clamped-ReLU^2 MoE
// (H = 768, I = 4096, top_k = 10, E = any; NemoChonk-Nano-95B MoE, inspired by Hyperflare b12x #786).
//
// ZERO EXTRA WEIGHT VRAM:
//   - Marlin `w2` is `[E, 256, 1536]` int32 (`1,572,864 B/expert`).
//   - K-major MXFP4 `w2_km` is `[E, 4096, 384]` uint8 (`1,572,864 B/expert`, exact same byte size!).
//     Moreover, each Marlin K-tile `kt in [0..255]` (1536 int32 = 6,144 B) occupies the EXACT same
//     6,144-byte offset range as K-major rows `k = 16*kt .. 16*kt+15` (16 * 384 B = 6,144 B),
//     enabling 100% race-free, single-launch IN-PLACE repacking with 0 B extra VRAM!
//   - Marlin `w2_scale` is `[E, 128, 768]` uint8/float8_e8m0fnu (`98,304 B/expert`).
//     Canonical row-major `w2_sf_km` is `[E, 128, 768]` uint8 (exact same byte size & per-kg offset,
//     also 100% in-place with 0 B extra VRAM!).
//   - For any active channel `k in [0..4095]`:
//       * `w2_km[e, k, 0..383]` is 384 contiguous bytes = 3 EXACT 128B cache lines!
//       * `w2_sf_km[e, k >> 5, 0..767]` is its exact canonical UE8M0 scale row (6 exact 128B cache lines)!
//
// Pipeline (100% CUDA-Graph safe, grow-only per-device workspace, PDL-chained, 0 spills):
//   - Stage A (`c2_compact_bf16_kernel`):
//       Compacts post-`clamped_relu2` BF16 activations `[R, 4096]` (80-90% exact zeros) into
//       strictly ascending `(k_idx, bf16_val)` packed `uint32_t` pairs (`lo16 = k_idx`,
//       `hi16 = bf16_bits`, so `__uint_as_float(kv & 0xFFFF0000u)` is zero-cost FP32!) using
//       vectorized `uint4` loads, `__ballot_sync` + `__popc` + warp-shuffle prefix scan + SMEM
//       coalescing (`< 10 us` for M = 1..128).
//   - Stage B (Dynamic Sparse FC2 — Decode M = 1..128 AND Prefill M = 129..4096+):
//       * M = 1..6: `c2_sparse_down_decode_splitk_kernel` (3 col-blocks x 256 cols x split-K {6,3,2}
//         = 180..360 CTAs saturating all 188 SMs, 4 warps/CTA, software-pipelined 128B weight loads,
//         K-group (`kg = k >> 5`) scale factoring cutting scale loads 3-6x, bank-conflict-free SMEM
//         reduction -> `sum_sparse_splitk[_norm]_kernel`).
//       * M = 7..24: Direct `kBlockSplitK = 1` (zero routing overhead -> `sum_sparse_topk[_norm]_kernel`).
//       * M = 25..128 & Prefill M = 129..4096+: Expert-Grouped `c2_sparse_down_expert_batched_kernel`
//         (1 warp/route, 0 SMEM, 0 `__syncthreads()`, consecutive CTAs per expert keeping `W2[e]`
//         [1.57 MB] hot in SM120's 128 MiB L2 while skipping 100% of zero activation channels ->
//         deterministic zero-atomic `sum_sparse_topk[_norm]_kernel`).
//       * Optional pre-grouped `(expert_offsets, sorted_route_ids)` fast path for Prefill.
//   - End-to-End Helper (`qf_moe_mxfp4_c2_sparse_fused`):
//       GEMM1 (`w1, w1_scale` Marlin) + exact `clamped_relu2_bf16` -> Stage A Compaction ->
//       Stage B Sparse FC2 (`w2_km, w2_sf_km`) -> Deterministic Top-K Sum (+ optional fused RMSNorm).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <type_traits>

namespace qf_moe_mxfp4_c2_sparse {

using bf16 = __nv_bfloat16;

constexpr int kHidden = 768;
constexpr int kInter = 4096;
constexpr int kTopK = 10;
constexpr int kMaxDecodeTokens = 128;
constexpr int kMaxDecodeRoutes = kMaxDecodeTokens * kTopK;  // 1280
constexpr int kHistMaxExperts = 2048;
constexpr int kRouteChunks = 32;

constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kGroupK = 32;
constexpr int kTileWords = (kTileN * kTileK) / 8;  // 128 int32 words = 512 B

constexpr int kUpNTiles = kInter / kTileN;          // 64
constexpr int kUpKTiles = kHidden / kTileK;         // 48
constexpr int kUpKGroups = kHidden / kGroupK;       // 24
constexpr int64_t kUpExpertWords = static_cast<int64_t>(kUpKTiles) * kUpNTiles * kTileWords;

constexpr int kDownNTiles = kHidden / kTileN;       // 12
constexpr int kDownKTiles = kInter / kTileK;        // 256
constexpr int kDownKGroups = kInter / kGroupK;      // 128
constexpr int kDownRowBytes = kHidden / 2;          // 384 B = 3 exact 128B cache lines
constexpr int kDownKTileBytes = kTileK * kDownRowBytes;  // 6,144 B = exact Marlin kt slice size
constexpr int64_t kDownExpertWords = static_cast<int64_t>(kDownKTiles) * kDownNTiles * kTileWords;
constexpr int64_t kDownExpertBytes = static_cast<int64_t>(kInter) * kDownRowBytes;  // 1,572,864 B
constexpr int64_t kDownSfExpertBytes = static_cast<int64_t>(kDownKGroups) * kHidden;  // 98,304 B

constexpr int kColBlock = 256;
constexpr int kColBlocks = kHidden / kColBlock;     // 3 (exact)

// Exact E2M1 dequantization multiplier: 2^+126 in BF16 (0x7E80), matching Marlin dequant.h.
constexpr uint32_t kBf16Exp126 = 0x7E807E80u;

// Bank-conflict-free SMEM activation stride for BF16 prefill GEMM1 (40 BF16 = 80 B = 20 banks).
constexpr int kXStride = 40;

// ============================================================================
// SM120 PTX & Arithmetic Primitives
// ============================================================================

template <bool kPdl>
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (kPdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
}

template <bool kPdl>
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (kPdl) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

__device__ __forceinline__ bool is_routed(int id, int num_experts) {
    return static_cast<unsigned>(id) < static_cast<unsigned>(num_experts);
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// Extract 2 E2M1 nibbles (at bits 12..15 and 28..31 of q << kShift) as BF16 * 2^-126.
// Exact for all 16 OCP MXFP4 E2M1 codes including subnormal +-0.5 (0x0040 * 2^126 = 0.5).
template <int kShift>
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) {
    uint32_t sign = kShift ? ((q << kShift) & 0x80008000u) : (q & 0x80008000u);
    uint32_t mag = (kShift <= 6 ? (q >> (6 - kShift)) : (q << (kShift - 6))) & 0x01C001C0u;
    return sign | mag;
}

template <int kByte>
__device__ __forceinline__ uint32_t e8m0_scale_bf16x2(uint32_t word) {
    return __byte_perm(word, 0u, 0x4040u | (kByte << 8) | kByte) << 7;
}

__device__ __forceinline__ bool scales_in_1_127(uint32_t sx, uint32_t sy) {
    const uint32_t hi = (sx | sy) & 0x80808080u;
    const uint32_t z = (((sx - 0x01010101u) & ~sx) | ((sy - 0x01010101u) & ~sy)) & 0x80808080u;
    return (hi | z) == 0u;
}

__device__ __forceinline__ int div10_u32(int x) {
    return static_cast<int>(__umulhi(static_cast<uint32_t>(x), 0xCCCCCCCDu) >> 3);
}

// Exact match to SGLang `fused_clamped_relu2(bf16(x), clamp_limit)`.
__device__ __forceinline__ bf16 clamped_relu2_bf16(
    float val, float clamp_limit, float inv_clamp_limit) {
    float x = bf16_round(val);
    if (x <= 0.0f) {
        return __float2bfloat16_rn(0.0f);
    }
    if (clamp_limit > 0.0f) {
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp_limit));
        x = bf16_round(clamp_limit * t);
    }
    return __float2bfloat16_rn(x * x);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_l2_256(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async16_pred_l2_256(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ uint4 dequant_kmajor_8_bf16(uint32_t q, uint2 sf) {
    const uint32_t s04 = ((sf.x & 0x000000FFu) << 7)  | ((sf.y & 0x000000FFu) << 23);
    const uint32_t s15 = ((sf.x & 0x0000FF00u) >> 1)  | ((sf.y & 0x0000FF00u) << 15);
    const uint32_t s26 = ((sf.x & 0x00FF0000u) >> 9)  | ((sf.y & 0x00FF0000u) << 7);
    const uint32_t s37 = ((sf.x & 0xFF000000u) >> 17) | ((sf.y & 0xFF000000u) >> 1);
    const uint32_t p04 = bf16x2_mul(e2m1_pair<12>(q), kBf16Exp126);
    const uint32_t p15 = bf16x2_mul(e2m1_pair<8>(q),  kBf16Exp126);
    const uint32_t p26 = bf16x2_mul(e2m1_pair<4>(q),  kBf16Exp126);
    const uint32_t p37 = bf16x2_mul(e2m1_pair<0>(q),  kBf16Exp126);
    const uint32_t w04 = bf16x2_mul(p04, s04);
    const uint32_t w15 = bf16x2_mul(p15, s15);
    const uint32_t w26 = bf16x2_mul(p26, s26);
    const uint32_t w37 = bf16x2_mul(p37, s37);
    uint4 out;
    out.x = __byte_perm(w04, w15, 0x5410u);  // {col0, col1}
    out.y = __byte_perm(w26, w37, 0x5410u);  // {col2, col3}
    out.z = __byte_perm(w04, w15, 0x7632u);  // {col4, col5}
    out.w = __byte_perm(w26, w37, 0x7632u);  // {col6, col7}
    return out;
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Cache-tuned global loads for K-major sparse FC2 weights (32-bit/lane = 128B/warp exact)
// and scales (64-bit/lane = 256B/warp exact).
template <bool kCacheL2>
__device__ __forceinline__ uint32_t load_w_u32(const uint8_t* p) {
    uint32_t r;
    if constexpr (kCacheL2) {
        asm volatile("ld.global.nc.L2::128B.u32 %0, [%1];"
                     : "=r"(r) : "l"(p));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::128B.u32 %0, [%1];"
                     : "=r"(r) : "l"(p));
    }
    return r;
}

template <bool kCacheL2>
__device__ __forceinline__ uint2 load_sf_u2(const uint8_t* p) {
    uint2 r;
    if constexpr (kCacheL2) {
        asm volatile("ld.global.nc.L2::128B.v2.u32 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y) : "l"(p));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v2.u32 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y) : "l"(p));
    }
    return r;
}

__device__ __forceinline__ uint4 ldg_marlin_w(const uint32_t* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

// Sector-exact (32B) resident-Marlin sparse weight load: omits L2::128B/256B prefetch so
// skipped Marlin quads do not pull unused neighboring sectors across HBM/L2.
__device__ __forceinline__ uint4 ldg_marlin_w_sparse(const uint32_t* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ldg_marlin_sf(const uint8_t* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

// L1-cached Marlin scale load (adjacent active quads in the same kg=kt>>1 hit L1 in 4 cyc).
__device__ __forceinline__ uint2 ldg_marlin_sf_l1(const uint8_t* p) {
    uint2 r;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

// L1-bypassing activation loads: keep sparse act scan & act_compact from evicting hot
// w2_scale / union_quad_idx lines out of L1 while preserving L2 reuse across N-blocks.
__device__ __forceinline__ uint4 ldg_act_na_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ldg_act_na_u2(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 load_u4_nc_now(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}

// ============================================================================
// 1. Zero-Extra-VRAM Marlin W2 & W2_scale -> K-Major Repack Kernels
//    Safe BOTH in-place (`dst == src`, 0 B extra VRAM!) and out-of-place.
// ============================================================================

// Repack Marlin w2 `[E, 256, 1536]` int32 -> K-major `[E, 4096, 384]` uint8.
// Exact Marlin nibble mapping for (kt, n_tile, lane = 4*g + t, w in 0..3):
//   n_lo = n_tile*64 + w*16 + g,  n_hi = n_tile*64 + w*16 + g + 8,  k0 = 2*t
//   nib0: (k0+0, n_lo), nib1: (k0+8, n_lo), nib2: (k0+0, n_hi), nib3: (k0+8, n_hi),
//   nib4: (k0+1, n_lo), nib5: (k0+9, n_lo), nib6: (k0+1, n_hi), nib7: (k0+9, n_hi).
// Canonical K-major byte packing: lo nibble = even col 2*j, hi nibble = odd col 2*j+1.
__global__ void __launch_bounds__(384) repack_w2_marlin_to_kmajor_kernel(
    const uint32_t* __restrict__ w2_src,
    uint8_t* __restrict__ w2_dst) {
    __shared__ __align__(16) uint8_t s_out[kTileK][kDownRowBytes];  // 6,144 B

    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t e = blk / kDownKTiles;
    const int kt = static_cast<int>(blk % kDownKTiles);

    const int tid = static_cast<int>(threadIdx.x);
    const int n_tile = tid >> 5;  // 0..11
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    // Load entire 6,144-byte Marlin kt slice into registers before any writes (in-place safe!).
    const uint4 q = *reinterpret_cast<const uint4*>(
        w2_src + e * kDownExpertWords +
        (static_cast<int64_t>(kt) * kDownNTiles + n_tile) * kTileWords + lane * 4);
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};

    const int k0 = 2 * t;
    const bool is_even_g = ((g & 1) == 0);
    const int g_pair = g >> 1;  // 0..3

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t q_even = qw[w];
        // Partner lane (lane ^ 4) has the same (n_tile, w, t) and g' = g ^ 1 = g + 1 for even g.
        const uint32_t q_odd = __shfl_xor_sync(0xffffffffu, q_even, 4);
        if (is_even_g) {
            const int b_lo = n_tile * 32 + w * 8 + g_pair;      // n_lo >> 1
            const int b_hi = b_lo + 4;                          // n_hi >> 1
            s_out[k0 + 0][b_lo] = static_cast<uint8_t>(((q_even >>  0) & 0xFu) | (((q_odd >>  0) & 0xFu) << 4));
            s_out[k0 + 8][b_lo] = static_cast<uint8_t>(((q_even >>  4) & 0xFu) | (((q_odd >>  4) & 0xFu) << 4));
            s_out[k0 + 0][b_hi] = static_cast<uint8_t>(((q_even >>  8) & 0xFu) | (((q_odd >>  8) & 0xFu) << 4));
            s_out[k0 + 8][b_hi] = static_cast<uint8_t>(((q_even >> 12) & 0xFu) | (((q_odd >> 12) & 0xFu) << 4));
            s_out[k0 + 1][b_lo] = static_cast<uint8_t>(((q_even >> 16) & 0xFu) | (((q_odd >> 16) & 0xFu) << 4));
            s_out[k0 + 9][b_lo] = static_cast<uint8_t>(((q_even >> 20) & 0xFu) | (((q_odd >> 20) & 0xFu) << 4));
            s_out[k0 + 1][b_hi] = static_cast<uint8_t>(((q_even >> 24) & 0xFu) | (((q_odd >> 24) & 0xFu) << 4));
            s_out[k0 + 9][b_hi] = static_cast<uint8_t>(((q_even >> 28) & 0xFu) | (((q_odd >> 28) & 0xFu) << 4));
        }
    }
    // Barrier guarantees all threads finished reading w2_src AND writing s_out before global stores.
    __syncthreads();

    uint4* dst = reinterpret_cast<uint4*>(
        w2_dst + e * kDownExpertBytes + static_cast<int64_t>(kt) * kDownKTileBytes);
    const uint4* src = reinterpret_cast<const uint4*>(s_out);
    dst[tid] = src[tid];
}

// Repack Marlin w2_scale `[E, 128, 768]` uint8 -> canonical row-major `[E, 128, 768]` uint8.
// Exact Marlin scale byte mapping for (n_tile, g in 0..7):
//   b0 -> 0+g, b1 -> 16+g, b2 -> 8+g, b3 -> 24+g,
//   b4 -> 32+g, b5 -> 48+g, b6 -> 40+g, b7 -> 56+g.
__global__ void __launch_bounds__(96) repack_w2_scale_marlin_to_kmajor_kernel(
    const uint8_t* __restrict__ s2_src,
    uint8_t* __restrict__ s2_dst) {
    __shared__ __align__(16) uint8_t s_sf[kHidden];  // 768 B

    const int64_t row = static_cast<int64_t>(blockIdx.x);  // e * 128 + kg
    const int tid = static_cast<int>(threadIdx.x);         // 0..95
    const int n_tile = tid >> 3;                           // 0..11
    const int g = tid & 7;                                 // 0..7

    const uint2 sv = *reinterpret_cast<const uint2*>(
        s2_src + row * kHidden + n_tile * kTileN + g * 8);

    const int base = n_tile * kTileN + g;
    s_sf[base +  0] = static_cast<uint8_t>((sv.x >>  0) & 0xFFu);
    s_sf[base + 16] = static_cast<uint8_t>((sv.x >>  8) & 0xFFu);
    s_sf[base +  8] = static_cast<uint8_t>((sv.x >> 16) & 0xFFu);
    s_sf[base + 24] = static_cast<uint8_t>((sv.x >> 24) & 0xFFu);
    s_sf[base + 32] = static_cast<uint8_t>((sv.y >>  0) & 0xFFu);
    s_sf[base + 48] = static_cast<uint8_t>((sv.y >>  8) & 0xFFu);
    s_sf[base + 40] = static_cast<uint8_t>((sv.y >> 16) & 0xFFu);
    s_sf[base + 56] = static_cast<uint8_t>((sv.y >> 24) & 0xFFu);
    __syncthreads();

    uint2* dst = reinterpret_cast<uint2*>(s2_dst + row * kHidden);
    const uint2* src = reinterpret_cast<const uint2*>(s_sf);
    dst[tid] = src[tid];
}

// ============================================================================
// 2. Stage A: Compact-Sparse C2 Activation Compaction Kernel
//    Compacts non-zero BF16 activations `[R, 4096]` -> packed `uint32_t`
//    `active_kv[r, j] = k_idx | (bf16_bits << 16)` in strictly ascending `k_idx`
//    order + `active_cnt[r]`.
// ============================================================================
template <bool kPdl, bool kCheckIds>
__global__ void __launch_bounds__(256) c2_compact_bf16_kernel(
    const bf16* __restrict__ act,
    const int* __restrict__ topk_ids,
    uint32_t* __restrict__ active_kv,
    int* __restrict__ active_cnt,
    int num_experts) {
    __shared__ __align__(16) uint32_t s_kv[kInter + 4];  // 16,400 B
    __shared__ int s_warp_cnt[8];

    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait<kPdl>();

    if constexpr (kCheckIds) {
        if (!is_routed(topk_ids[r], num_experts)) {
            if (tid == 0) active_cnt[r] = 0;
            pdl_trigger<kPdl>();
            return;
        }
    }

    const bf16* row = act + static_cast<int64_t>(r) * kInter + warp * 512 + lane * 8;
    const uint4 raw0 = *reinterpret_cast<const uint4*>(row);
    const uint4 raw1 = *reinterpret_cast<const uint4*>(row + 256);

    const uint16_t* u0 = reinterpret_cast<const uint16_t*>(&raw0);
    const uint16_t* u1 = reinterpret_cast<const uint16_t*>(&raw1);

    uint32_t m0 = 0u;
    uint32_t m1 = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if ((u0[i] & 0x7FFFu) != 0u) m0 |= (1u << i);
        if ((u1[i] & 0x7FFFu) != 0u) m1 |= (1u << i);
    }

    const int c0 = __popc(m0);
    const int c1 = __popc(m1);

    const uint32_t any0 = __ballot_sync(0xffffffffu, m0 != 0u);
    const uint32_t any1 = __ballot_sync(0xffffffffu, m1 != 0u);

    int excl0 = 0;
    int warp_c0 = 0;
    if (any0 != 0u) {
        int s = c0;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, s, d);
            if (lane >= d) s += v;
        }
        excl0 = s - c0;
        warp_c0 = __shfl_sync(0xffffffffu, s, 31);
    }

    int excl1 = 0;
    int warp_c1 = 0;
    if (any1 != 0u) {
        int s = c1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, s, d);
            if (lane >= d) s += v;
        }
        excl1 = s - c1;
        warp_c1 = __shfl_sync(0xffffffffu, s, 31);
    }

    if (lane == 31) {
        s_warp_cnt[warp] = warp_c0 + warp_c1;
    }
    __syncthreads();

    int warp_base = 0;
    int total_cnt = 0;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int wc = s_warp_cnt[u];
        if (u < warp) warp_base += wc;
        total_cnt += wc;
    }

    if (tid == 0) {
        active_cnt[r] = total_cnt;
    }
    if (total_cnt == 0) {
        pdl_trigger<kPdl>();
        return;
    }

    if (m0 != 0u) {
        int pos = warp_base + excl0;
        const int k_base = warp * 512 + lane * 8;
        uint32_t mm = m0;
        while (mm != 0u) {
            const int bit = __ffs(static_cast<int>(mm)) - 1;
            mm &= (mm - 1u);
            s_kv[pos++] = static_cast<uint32_t>(k_base + bit) |
                          (static_cast<uint32_t>(u0[bit]) << 16);
        }
    }
    if (m1 != 0u) {
        int pos = warp_base + warp_c0 + excl1;
        const int k_base = warp * 512 + 256 + lane * 8;
        uint32_t mm = m1;
        while (mm != 0u) {
            const int bit = __ffs(static_cast<int>(mm)) - 1;
            mm &= (mm - 1u);
            s_kv[pos++] = static_cast<uint32_t>(k_base + bit) |
                          (static_cast<uint32_t>(u1[bit]) << 16);
        }
    }
    if (tid < 4) {
        s_kv[total_cnt + tid] = 0u;
    }
    __syncthreads();
    pdl_trigger<kPdl>();

    const int n_vecs = (total_cnt + 3) >> 2;
    uint4* dst = reinterpret_cast<uint4*>(active_kv + static_cast<int64_t>(r) * kInter);
    const uint4* src = reinterpret_cast<const uint4*>(s_kv);
    for (int i = tid; i < n_vecs; i += 256) {
        dst[i] = src[i];
    }
}

// ============================================================================
// 3. Stage B Core Inner Loop: K-Group Factored Software-Pipelined Sparse FC2
//    Each warp covers 256 output columns (8 cols/lane = 1 exact 128B cache line
//    of `w2_km` per active `k`, 2 exact 128B cache lines of `w2_sf_km` per `kg`).
//    Because `active_kv` is sorted in strictly ascending `k_idx`, consecutive
//    active channels in the same 32-element `kg = k >> 5` share a single scale
//    load and single scale multiply (3-6x fewer scale loads at 80-90% sparsity!).
// ============================================================================
template <bool kCacheL2>
__device__ __forceinline__ void sparse_accumulate_range(
    float (&acc)[8],
    const uint32_t* __restrict__ kv_row,
    const uint8_t* __restrict__ w_exp_col,
    const uint8_t* __restrict__ sf_exp_col,
    int j_beg,
    int j_end,
    int lane) {
    if (j_beg >= j_end) return;

    float grp_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int prev_kg = -1;

    auto flush_group = [&](int kg) {
        const uint2 sf_raw = load_sf_u2<kCacheL2>(
            sf_exp_col + static_cast<int64_t>(kg) * kHidden);
        const float sf0 = __uint_as_float((sf_raw.x & 0x000000FFu) << 23);
        const float sf1 = __uint_as_float((sf_raw.x & 0x0000FF00u) << 15);
        const float sf2 = __uint_as_float((sf_raw.x & 0x00FF0000u) <<  7);
        const float sf3 = __uint_as_float((sf_raw.x & 0xFF000000u) >>  1);
        const float sf4 = __uint_as_float((sf_raw.y & 0x000000FFu) << 23);
        const float sf5 = __uint_as_float((sf_raw.y & 0x0000FF00u) << 15);
        const float sf6 = __uint_as_float((sf_raw.y & 0x00FF0000u) <<  7);
        const float sf7 = __uint_as_float((sf_raw.y & 0xFF000000u) >>  1);
        acc[0] = fmaf(grp_acc[0], sf0, acc[0]);
        acc[1] = fmaf(grp_acc[1], sf1, acc[1]);
        acc[2] = fmaf(grp_acc[2], sf2, acc[2]);
        acc[3] = fmaf(grp_acc[3], sf3, acc[3]);
        acc[4] = fmaf(grp_acc[4], sf4, acc[4]);
        acc[5] = fmaf(grp_acc[5], sf5, acc[5]);
        acc[6] = fmaf(grp_acc[6], sf6, acc[6]);
        acc[7] = fmaf(grp_acc[7], sf7, acc[7]);
        grp_acc[0] = 0.f; grp_acc[1] = 0.f; grp_acc[2] = 0.f; grp_acc[3] = 0.f;
        grp_acc[4] = 0.f; grp_acc[5] = 0.f; grp_acc[6] = 0.f; grp_acc[7] = 0.f;
    };

    for (int j_tile = j_beg; j_tile < j_end; j_tile += 32) {
        const int n_step = min(32, j_end - j_tile);
        const uint32_t kv_lane = (lane < n_step) ? __ldg(kv_row + j_tile + lane) : 0u;

        uint32_t kv_cur = __shfl_sync(0xffffffffu, kv_lane, 0);
        int k_cur = static_cast<int>(kv_cur & 0xFFFFu);
        uint32_t q_cur = load_w_u32<kCacheL2>(
            w_exp_col + static_cast<int64_t>(k_cur) * kDownRowBytes);

#pragma unroll 1
        for (int s = 0; s < n_step; ++s) {
            uint32_t kv_next = 0u;
            int k_next = 0;
            uint32_t q_next = 0u;
            if (s + 1 < n_step) {
                kv_next = __shfl_sync(0xffffffffu, kv_lane, s + 1);
                k_next = static_cast<int>(kv_next & 0xFFFFu);
                q_next = load_w_u32<kCacheL2>(
                    w_exp_col + static_cast<int64_t>(k_next) * kDownRowBytes);
            }

            const int kg = k_cur >> 5;
            if (kg != prev_kg) {
                if (prev_kg >= 0) {
                    flush_group(prev_kg);
                }
                prev_kg = kg;
            }

            const float a_val = __uint_as_float(kv_cur & 0xFFFF0000u);
            const uint32_t p04 = bf16x2_mul(e2m1_pair<12>(q_cur), kBf16Exp126);
            const uint32_t p15 = bf16x2_mul(e2m1_pair<8>(q_cur),  kBf16Exp126);
            const uint32_t p26 = bf16x2_mul(e2m1_pair<4>(q_cur),  kBf16Exp126);
            const uint32_t p37 = bf16x2_mul(e2m1_pair<0>(q_cur),  kBf16Exp126);

            grp_acc[0] = fmaf(a_val, __uint_as_float(p04 << 16),          grp_acc[0]);
            grp_acc[4] = fmaf(a_val, __uint_as_float(p04 & 0xFFFF0000u),  grp_acc[4]);
            grp_acc[1] = fmaf(a_val, __uint_as_float(p15 << 16),          grp_acc[1]);
            grp_acc[5] = fmaf(a_val, __uint_as_float(p15 & 0xFFFF0000u),  grp_acc[5]);
            grp_acc[2] = fmaf(a_val, __uint_as_float(p26 << 16),          grp_acc[2]);
            grp_acc[6] = fmaf(a_val, __uint_as_float(p26 & 0xFFFF0000u),  grp_acc[6]);
            grp_acc[3] = fmaf(a_val, __uint_as_float(p37 << 16),          grp_acc[3]);
            grp_acc[7] = fmaf(a_val, __uint_as_float(p37 & 0xFFFF0000u),  grp_acc[7]);

            kv_cur = kv_next;
            k_cur = k_next;
            q_cur = q_next;
        }
    }

    if (prev_kg >= 0) {
        flush_group(prev_kg);
    }
}

// ============================================================================
// 4. Stage B1: Direct / Split-K Sparse FC2 Decode Kernel (M = 1..24)
//    - kBlockSplitK > 1: writes FP32 partials `[routes, kBlockSplitK, 768]`.
//    - kBlockSplitK == 1: writes BF16 `routed[routes, 768]` with fused topk_weight.
// ============================================================================
template <int kBlockSplitK, int kWarps, bool kPdl>
__global__ void __launch_bounds__(kWarps * 32) c2_sparse_down_decode_splitk_kernel(
    const uint32_t* __restrict__ active_kv,
    const int* __restrict__ active_cnt,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_km,
    const uint8_t* __restrict__ w2_sf_km,
    void* __restrict__ out_buf,
    int num_experts) {
    // Bank-conflict-free warp reduction buffer: [kWarps][8 cols/lane][32 lanes] = 4 KB for 4 warps.
    __shared__ float s_red[kWarps][8][32];

    const int blk = static_cast<int>(blockIdx.x);
    const int col_blk = blk % kColBlocks;
    const int tmp = blk / kColBlocks;
    const int bk = (kBlockSplitK > 1) ? (tmp % kBlockSplitK) : 0;
    const int r = (kBlockSplitK > 1) ? (tmp / kBlockSplitK) : tmp;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = col_blk * kColBlock + lane * 8;

    pdl_wait<kPdl>();

    const int expert = topk_ids[r];
    const int cnt = is_routed(expert, num_experts) ? active_cnt[r] : 0;

    if (cnt <= 0) {
        pdl_trigger<kPdl>();
        if (warp == 0) {
            if constexpr (kBlockSplitK > 1) {
                float* p_dst = reinterpret_cast<float*>(out_buf) +
                               (static_cast<int64_t>(r) * kBlockSplitK + bk) * kHidden + col;
                *reinterpret_cast<float4*>(p_dst) = make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4*>(p_dst + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                *reinterpret_cast<uint4*>(
                    reinterpret_cast<bf16*>(out_buf) + static_cast<int64_t>(r) * kHidden + col) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }

    constexpr int kTotalSlices = kBlockSplitK * kWarps;
    const int slice_id = bk * kWarps + warp;
    const int chunk = (cnt + kTotalSlices - 1) / kTotalSlices;
    const int j_beg = min(cnt, slice_id * chunk);
    const int j_end = min(cnt, j_beg + chunk);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (j_beg < j_end) {
        const uint8_t* w_exp_col =
            w2_km + static_cast<int64_t>(expert) * kDownExpertBytes + (col >> 1);
        const uint8_t* sf_exp_col =
            w2_sf_km + static_cast<int64_t>(expert) * kDownSfExpertBytes + col;
        sparse_accumulate_range<false>(
            acc,
            active_kv + static_cast<int64_t>(r) * kInter,
            w_exp_col,
            sf_exp_col,
            j_beg,
            j_end,
            lane);
    }

#pragma unroll
    for (int c = 0; c < 8; ++c) {
        s_red[warp][c][lane] = acc[c];
    }
    __syncthreads();
    pdl_trigger<kPdl>();

    if (warp == 0) {
        float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                sum[c] += s_red[w][c][lane];
            }
        }
        if constexpr (kBlockSplitK > 1) {
            float* p_dst = reinterpret_cast<float*>(out_buf) +
                           (static_cast<int64_t>(r) * kBlockSplitK + bk) * kHidden + col;
            *reinterpret_cast<float4*>(p_dst) = make_float4(sum[0], sum[1], sum[2], sum[3]);
            *reinterpret_cast<float4*>(p_dst + 4) = make_float4(sum[4], sum[5], sum[6], sum[7]);
        } else {
            const float tw = topk_weights[r];
            uint4 out_v;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                op[j] = __floats2bfloat162_rn(
                    bf16_round(sum[2 * j]) * tw,
                    bf16_round(sum[2 * j + 1]) * tw);
            }
            *reinterpret_cast<uint4*>(
                reinterpret_cast<bf16*>(out_buf) + static_cast<int64_t>(r) * kHidden + col) = out_v;
        }
    }
}

// ============================================================================
// 5. Stage B2: Expert-Batched L2-Resident Sparse FC2 Kernel
//    Used for Decode M = 25..128 AND Prefill M = 129..4096+ (and pre-grouped routing).
//    - Grid: (max_tiles, 3) -> consecutive CTAs share the same expert's 512 KB slice in L2!
//    - 1 warp per route, 0 SMEM, 0 `__syncthreads()`, 0 spills.
// ============================================================================
template <int kWarps, bool kSortedAct, bool kPdl>
__global__ void __launch_bounds__(kWarps * 32) c2_sparse_down_expert_batched_kernel(
    const uint32_t* __restrict__ active_kv,
    const int* __restrict__ active_cnt,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_km,
    const uint8_t* __restrict__ w2_sf_km,
    bf16* __restrict__ routed,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_route,
    const float* __restrict__ d_slot_weight) {
    const int tile = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * kColBlock;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = col_base + lane * 8;

    pdl_wait<kPdl>();

    const int num_tiles = d_num_tiles[0];
    if (tile >= num_tiles) {
        pdl_trigger<kPdl>();
        return;
    }

    const int expert = d_tile_expert[tile] & 0xFFFF;
    const int offset = d_tile_offset[tile];
    const int count = d_tile_count[tile];

    const uint8_t* w_exp_col =
        w2_km + static_cast<int64_t>(expert) * kDownExpertBytes + (col >> 1);
    const uint8_t* sf_exp_col =
        w2_sf_km + static_cast<int64_t>(expert) * kDownSfExpertBytes + col;

    for (int lr = warp; lr < count; lr += kWarps) {
        const int slot = offset + lr;
        const int r = d_slot_route[slot];
        const int act_idx = kSortedAct ? slot : r;
        const int cnt = active_cnt[act_idx];

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (cnt > 0) {
            sparse_accumulate_range<true>(
                acc,
                active_kv + static_cast<int64_t>(act_idx) * kInter,
                w_exp_col,
                sf_exp_col,
                0,
                cnt,
                lane);
        }

        const float tw = (d_slot_weight != nullptr) ? d_slot_weight[slot] : topk_weights[r];
        uint4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            op[j] = __floats2bfloat162_rn(
                bf16_round(acc[2 * j]) * tw,
                bf16_round(acc[2 * j + 1]) * tw);
        }
        *reinterpret_cast<uint4*>(
            routed + static_cast<int64_t>(r) * kHidden + col) = out_v;
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// 6. Stage C: Deterministic Zero-Atomic Top-K Reduction (+ optional RMSNorm)
// ============================================================================
template <int kBlockSplitK, bool kPdl>
__global__ void __launch_bounds__(32) sum_sparse_splitk_kernel(
    const float* __restrict__ partial,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    bf16* __restrict__ out,
    int num_experts) {
    const int m = static_cast<int>(blockIdx.y);
    const int col = (static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x)) * 8;

    pdl_wait<kPdl>();
    pdl_trigger<kPdl>();

    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int rt = m * kTopK + k;
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        const float tw = topk_weights[rt];
        float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int bk = 0; bk < kBlockSplitK; ++bk) {
            const float* src = partial + (static_cast<int64_t>(rt) * kBlockSplitK + bk) * kHidden + col;
            const float4 v0 = *reinterpret_cast<const float4*>(src);
            const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
            p[0] += v0.x; p[1] += v0.y; p[2] += v0.z; p[3] += v0.w;
            p[4] += v1.x; p[5] += v1.y; p[6] += v1.z; p[7] += v1.w;
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            sum[c] += bf16_round(bf16_round(p[c]) * tw);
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

template <int kBlockSplitK, bool kPdl>
__global__ void __launch_bounds__(96) sum_sparse_splitk_norm_kernel(
    const float* __restrict__ partial,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const bf16* __restrict__ fc2_norm_weight,
    bf16* __restrict__ out,
    int num_experts,
    float eps) {
    __shared__ float s_warp[3];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid * 8;

    const uint4 nw_raw = load_u4_nc_now(fc2_norm_weight + col);

    pdl_wait<kPdl>();
    pdl_trigger<kPdl>();

    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int rt = m * kTopK + k;
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        const float tw = topk_weights[rt];
        float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int bk = 0; bk < kBlockSplitK; ++bk) {
            const float* src = partial + (static_cast<int64_t>(rt) * kBlockSplitK + bk) * kHidden + col;
            const float4 v0 = *reinterpret_cast<const float4*>(src);
            const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
            p[0] += v0.x; p[1] += v0.y; p[2] += v0.z; p[3] += v0.w;
            p[4] += v1.x; p[5] += v1.y; p[6] += v1.z; p[7] += v1.w;
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            sum[c] += bf16_round(bf16_round(p[c]) * tw);
        }
    }

    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        sum[c] = bf16_round(sum[c]);
        ss = fmaf(sum[c], sum[c], ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();

    const float total_ss = s_warp[0] + s_warp[1] + s_warp[2];
    const float inv_rms = rsqrtf(__fdiv_rn(total_ss, static_cast<float>(kHidden)) + eps);

    const __nv_bfloat162* nw_p = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
    uint4 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 nw = __bfloat1622float2(nw_p[j]);
        op[j] = __floats2bfloat162_rn(
            (sum[2 * j] * inv_rms) * nw.x,
            (sum[2 * j + 1] * inv_rms) * nw.y);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kHidden + col) = o;
}

template <bool kPdl>
__global__ void __launch_bounds__(32) sum_sparse_topk_kernel(
    const bf16* __restrict__ routed,
    const int* __restrict__ topk_ids,
    bf16* __restrict__ out,
    int num_experts) {
    const int m = static_cast<int>(blockIdx.y);
    const int col = (static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x)) * 8;

    pdl_wait<kPdl>();
    pdl_trigger<kPdl>();

    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int rt = m * kTopK + k;
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(
            routed + static_cast<int64_t>(rt) * kHidden + col));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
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

template <bool kPdl>
__global__ void __launch_bounds__(96) sum_sparse_topk_norm_kernel(
    const bf16* __restrict__ routed,
    const int* __restrict__ topk_ids,
    const bf16* __restrict__ fc2_norm_weight,
    bf16* __restrict__ out,
    int num_experts,
    float eps) {
    __shared__ float s_warp[3];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid * 8;

    const uint4 nw_raw = load_u4_nc_now(fc2_norm_weight + col);

    pdl_wait<kPdl>();
    pdl_trigger<kPdl>();

    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int rt = m * kTopK + k;
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(
            routed + static_cast<int64_t>(rt) * kHidden + col));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            sum[2 * j] += f.x;
            sum[2 * j + 1] += f.y;
        }
    }

    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        sum[c] = bf16_round(sum[c]);
        ss = fmaf(sum[c], sum[c], ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();

    const float total_ss = s_warp[0] + s_warp[1] + s_warp[2];
    const float inv_rms = rsqrtf(__fdiv_rn(total_ss, static_cast<float>(kHidden)) + eps);

    const __nv_bfloat162* nw_p = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
    uint4 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 nw = __bfloat1622float2(nw_p[j]);
        op[j] = __floats2bfloat162_rn(
            (sum[2 * j] * inv_rms) * nw.x,
            (sum[2 * j + 1] * inv_rms) * nw.y);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kHidden + col) = o;
}

// ============================================================================
// 7. Fast Expert-Grouping Routers (1-CTA Decode, 32-CTA Prefill, Pre-Grouped CSR)
// ============================================================================
template <int kTileM, bool kPdl>
__global__ void __launch_bounds__(512) c2_route_decode_hist_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ d_num_tiles,
    int* __restrict__ d_tile_expert,
    int* __restrict__ d_tile_count,
    int* __restrict__ d_tile_offset,
    int* __restrict__ d_slot_route,
    int routes,
    int num_experts) {
    __shared__ int s_cnt[kHistMaxExperts];
    __shared__ int s_off[kHistMaxExperts];
    __shared__ int s_id[kMaxDecodeRoutes];
    __shared__ int s_pos[kMaxDecodeRoutes];
    __shared__ int s_w_tok[16];
    __shared__ int s_w_tile[16];
    __shared__ int s_base_tok;
    __shared__ int s_base_tile;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait<kPdl>();

    for (int e = tid; e < num_experts; e += 512) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    for (int i = tid; i < routes; i += 512) {
        const int raw = topk_ids[i];
        if (is_routed(raw, num_experts)) {
            s_id[i] = raw;
            s_pos[i] = atomicAdd(&s_cnt[raw], 1);
        } else {
            s_id[i] = -1;
            s_pos[i] = 0;
        }
    }
    if (tid == 0) {
        s_base_tok = 0;
        s_base_tile = 0;
    }
    __syncthreads();

    for (int base_e = 0; base_e < num_experts; base_e += 512) {
        const int e = base_e + tid;
        const int cnt = (e < num_experts) ? s_cnt[e] : 0;
        const int n_tiles = (cnt > 0) ? ((cnt + kTileM - 1) / kTileM) : 0;

        int t_scan = cnt;
        int tile_scan = n_tiles;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int vt = __shfl_up_sync(0xffffffffu, t_scan, d);
            const int vn = __shfl_up_sync(0xffffffffu, tile_scan, d);
            if (lane >= d) {
                t_scan += vt;
                tile_scan += vn;
            }
        }
        if (lane == 31) {
            s_w_tok[warp] = t_scan;
            s_w_tile[warp] = tile_scan;
        }
        __syncthreads();

        int w_tok = 0;
        int w_tile = 0;
        int tot_tok = 0;
        int tot_tile = 0;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int wt = s_w_tok[u];
            const int wn = s_w_tile[u];
            if (u < warp) {
                w_tok += wt;
                w_tile += wn;
            }
            tot_tok += wt;
            tot_tile += wn;
        }

        const int r_off = s_base_tok + w_tok + t_scan - cnt;
        const int t_off = s_base_tile + w_tile + tile_scan - n_tiles;
        if (e < num_experts && cnt > 0) {
            s_off[e] = r_off;
            for (int k = 0; k < n_tiles; ++k) {
                const int rem = cnt - k * kTileM;
                d_tile_expert[t_off + k] = e;
                d_tile_count[t_off + k] = (rem > kTileM) ? kTileM : rem;
                d_tile_offset[t_off + k] = r_off + k * kTileM;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_base_tok += tot_tok;
            s_base_tile += tot_tile;
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_num_tiles[0] = s_base_tile;
    }

    for (int i = tid; i < routes; i += 512) {
        const int id = s_id[i];
        if (id >= 0) {
            d_slot_route[s_off[id] + s_pos[i]] = i;
        }
    }
    pdl_trigger<kPdl>();
}

template <bool kPdl>
__global__ void __launch_bounds__(256) c2_route_prefill_hist_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ part_cnt,
    int routes,
    int num_experts) {
    extern __shared__ int s_cnt[];
    const int tid = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x);

    for (int e = tid; e < num_experts; e += 256) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    pdl_wait<kPdl>();

    const int chunk_sz = (routes + kRouteChunks - 1) / kRouteChunks;
    const int beg = chunk * chunk_sz;
    const int end = min(routes, beg + chunk_sz);

    for (int i = beg + tid; i < end; i += 256) {
        const int e = topk_ids[i];
        if (is_routed(e, num_experts)) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    int* dst = part_cnt + chunk * num_experts;
    for (int e = tid; e < num_experts; e += 256) {
        dst[e] = s_cnt[e];
    }
    pdl_trigger<kPdl>();
}

template <int kBM, bool kPdl>
__global__ void __launch_bounds__(256) c2_route_prefill_scan_scatter_kernel(
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int* __restrict__ part_cnt,
    int* __restrict__ d_num_tiles,
    int* __restrict__ d_tile_expert,
    int* __restrict__ d_tile_offset,
    int* __restrict__ d_tile_count,
    int* __restrict__ d_slot_tok,
    int* __restrict__ d_slot_route,
    float* __restrict__ d_slot_weight,
    int routes,
    int num_experts) {
    extern __shared__ int smem_i[];
    int* s_tot = smem_i;
    int* s_off = s_tot + num_experts;
    int* s_cur = s_off + num_experts;

    __shared__ int s_w_tok[8];
    __shared__ int s_w_tile[8];
    __shared__ int s_base_tok;
    __shared__ int s_base_tile;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    pdl_wait<kPdl>();

    for (int e = tid; e < num_experts; e += 256) {
        int mp = 0;
        int t = 0;
#pragma unroll
        for (int c = 0; c < kRouteChunks; ++c) {
            const int v = part_cnt[c * num_experts + e];
            if (c < chunk) mp += v;
            t += v;
        }
        s_tot[e] = t;
        s_cur[e] = mp;
    }
    if (tid == 0) {
        s_base_tok = 0;
        s_base_tile = 0;
    }
    __syncthreads();

    for (int base_e = 0; base_e < num_experts; base_e += 256) {
        const int e = base_e + tid;
        const int cnt = (e < num_experts) ? s_tot[e] : 0;
        const int n_tiles = (cnt > 0) ? ((cnt + kBM - 1) / kBM) : 0;

        int t_scan = cnt;
        int tile_scan = n_tiles;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int vt = __shfl_up_sync(0xffffffffu, t_scan, d);
            const int vn = __shfl_up_sync(0xffffffffu, tile_scan, d);
            if (lane >= d) {
                t_scan += vt;
                tile_scan += vn;
            }
        }
        if (lane == 31) {
            s_w_tok[warp] = t_scan;
            s_w_tile[warp] = tile_scan;
        }
        __syncthreads();

        int w_tok = 0;
        int w_tile = 0;
        int tot_tok = 0;
        int tot_tile = 0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int wt = s_w_tok[u];
            const int wn = s_w_tile[u];
            if (u < warp) {
                w_tok += wt;
                w_tile += wn;
            }
            tot_tok += wt;
            tot_tile += wn;
        }

        const int r_off = s_base_tok + w_tok + t_scan - cnt;
        const int t_off = s_base_tile + w_tile + tile_scan - n_tiles;
        if (e < num_experts) {
            s_off[e] = r_off;
            if (chunk == 0 && cnt > 0) {
                for (int k = 0; k < n_tiles; ++k) {
                    const int rem = cnt - k * kBM;
                    d_tile_expert[t_off + k] = e;
                    d_tile_offset[t_off + k] = r_off + k * kBM;
                    d_tile_count[t_off + k] = (rem > kBM) ? kBM : rem;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_base_tok += tot_tok;
            s_base_tile += tot_tile;
        }
        __syncthreads();
    }

    if (chunk == 0 && tid == 0) {
        d_num_tiles[0] = s_base_tile;
    }

    const int chunk_sz = (routes + kRouteChunks - 1) / kRouteChunks;
    const int beg = chunk * chunk_sz;
    const int end = min(routes, beg + chunk_sz);

    for (int i = beg + tid; i < end; i += 256) {
        const int e = topk_ids[i];
        if (is_routed(e, num_experts)) {
            const int pos = atomicAdd(&s_cur[e], 1);
            const int slot = s_off[e] + pos;
            d_slot_route[slot] = i;
            if (d_slot_tok != nullptr) {
                d_slot_tok[slot] = div10_u32(i);
            }
            if (d_slot_weight != nullptr) {
                d_slot_weight[slot] = topk_weights[i];
            }
        }
    }
    pdl_trigger<kPdl>();
}

// Build tile descriptors directly from pre-grouped CSR `expert_offsets [E+1]`.
template <int kBM, bool kPdl>
__global__ void __launch_bounds__(256) c2_build_tiles_from_offsets_kernel(
    const int* __restrict__ expert_offsets,
    int* __restrict__ d_num_tiles,
    int* __restrict__ d_tile_expert,
    int* __restrict__ d_tile_offset,
    int* __restrict__ d_tile_count,
    int num_experts) {
    __shared__ int s_w_tile[8];
    __shared__ int s_base_tile;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait<kPdl>();

    if (tid == 0) s_base_tile = 0;
    __syncthreads();

    for (int base_e = 0; base_e < num_experts; base_e += 256) {
        const int e = base_e + tid;
        int beg = 0;
        int cnt = 0;
        if (e < num_experts) {
            beg = expert_offsets[e];
            cnt = max(0, expert_offsets[e + 1] - beg);
        }
        const int n_tiles = (cnt > 0) ? ((cnt + kBM - 1) / kBM) : 0;

        int tile_scan = n_tiles;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int vn = __shfl_up_sync(0xffffffffu, tile_scan, d);
            if (lane >= d) tile_scan += vn;
        }
        if (lane == 31) s_w_tile[warp] = tile_scan;
        __syncthreads();

        int w_tile = 0;
        int tot_tile = 0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int wn = s_w_tile[u];
            if (u < warp) w_tile += wn;
            tot_tile += wn;
        }

        const int t_off = s_base_tile + w_tile + tile_scan - n_tiles;
        if (e < num_experts && cnt > 0) {
            for (int k = 0; k < n_tiles; ++k) {
                const int rem = cnt - k * kBM;
                d_tile_expert[t_off + k] = e;
                d_tile_offset[t_off + k] = beg + k * kBM;
                d_tile_count[t_off + k] = (rem > kBM) ? kBM : rem;
            }
        }
        __syncthreads();
        if (tid == 0) s_base_tile += tot_tile;
        __syncthreads();
    }

    if (tid == 0) {
        d_num_tiles[0] = s_base_tile;
    }
    pdl_trigger<kPdl>();
}

// ============================================================================
// 8. Stage 1 GEMM1 + Clamped-ReLU^2 Kernels for `qf_moe_mxfp4_c2_sparse_fused`
//    Consumes resident Marlin `w1 [E, 48, 8192]` int32 & `w1_scale [E, 24, 4096]`
//    uint8 directly (0 extra VRAM) and emits exact `clamped_relu2_bf16` BF16 `act`.
// ============================================================================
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
            const uint32_t v0 = bf16x2_mul(e2m1_pair<12>(qw0[w]), kBf16Exp126);
            const uint32_t v1 = bf16x2_mul(e2m1_pair<4>(qw0[w]),  kBf16Exp126);
            const uint32_t v2 = bf16x2_mul(e2m1_pair<8>(qw0[w]),  kBf16Exp126);
            const uint32_t v3 = bf16x2_mul(e2m1_pair<0>(qw0[w]),  kBf16Exp126);
            const uint32_t aw[4] = {
                bf16x2_mul(v0, sl), bf16x2_mul(v1, sh), bf16x2_mul(v2, sl), bf16x2_mul(v3, sh)};
            mma_m16n8k16(acc[w], aw, b0_0, b1_0);
        }
        {
            const uint32_t v0 = bf16x2_mul(e2m1_pair<12>(qw1[w]), kBf16Exp126);
            const uint32_t v1 = bf16x2_mul(e2m1_pair<4>(qw1[w]),  kBf16Exp126);
            const uint32_t v2 = bf16x2_mul(e2m1_pair<8>(qw1[w]),  kBf16Exp126);
            const uint32_t v3 = bf16x2_mul(e2m1_pair<0>(qw1[w]),  kBf16Exp126);
            const uint32_t aw[4] = {
                bf16x2_mul(v0, sl), bf16x2_mul(v1, sh), bf16x2_mul(v2, sl), bf16x2_mul(v3, sh)};
            mma_m16n8k16(acc[w], aw, b0_1, b1_1);
        }
    }
}

__device__ __forceinline__ void mma_mxfp4_tile_1x_sv_fast(
    float (&acc0)[4][4],
    const uint4& q,
    const uint2& sv,
    uint32_t b0_lo,
    uint32_t b1_lo) {
    const bool fs = scales_in_1_127(sv.x, sv.y);
    const uint32_t sx_eff = fs ? (sv.x + 0x7E7E7E7Eu) : sv.x;
    const uint32_t sy_eff = fs ? (sv.y + 0x7E7E7E7Eu) : sv.y;
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t sw = (w < 2) ? sx_eff : sy_eff;
        const uint32_t sl = (w & 1) ? e8m0_scale_bf16x2<1>(sw) : e8m0_scale_bf16x2<0>(sw);
        const uint32_t sh = (w & 1) ? e8m0_scale_bf16x2<3>(sw) : e8m0_scale_bf16x2<2>(sw);
        uint32_t v0 = e2m1_pair<12>(qw[w]);
        uint32_t v1 = e2m1_pair<4>(qw[w]);
        uint32_t v2 = e2m1_pair<8>(qw[w]);
        uint32_t v3 = e2m1_pair<0>(qw[w]);
        if (!fs) {
            v0 = bf16x2_mul(v0, kBf16Exp126);
            v1 = bf16x2_mul(v1, kBf16Exp126);
            v2 = bf16x2_mul(v2, kBf16Exp126);
            v3 = bf16x2_mul(v3, kBf16Exp126);
        }
        const uint32_t aw[4] = {
            bf16x2_mul(v0, sl), bf16x2_mul(v1, sh), bf16x2_mul(v2, sl), bf16x2_mul(v3, sh)};
        mma_m16n8k16(acc0[w], aw, b0_lo, b1_lo);
    }
}

__device__ __forceinline__ void mma_mxfp4_tile_2x_sv_fast(
    float (&acc0)[4][4],
    float (&acc1)[4][4],
    const uint4& q,
    const uint2& sv,
    uint32_t b0_lo,
    uint32_t b1_lo,
    uint32_t b0_hi,
    uint32_t b1_hi) {
    const bool fs = scales_in_1_127(sv.x, sv.y);
    const uint32_t sx_eff = fs ? (sv.x + 0x7E7E7E7Eu) : sv.x;
    const uint32_t sy_eff = fs ? (sv.y + 0x7E7E7E7Eu) : sv.y;
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t sw = (w < 2) ? sx_eff : sy_eff;
        const uint32_t sl = (w & 1) ? e8m0_scale_bf16x2<1>(sw) : e8m0_scale_bf16x2<0>(sw);
        const uint32_t sh = (w & 1) ? e8m0_scale_bf16x2<3>(sw) : e8m0_scale_bf16x2<2>(sw);
        uint32_t v0 = e2m1_pair<12>(qw[w]);
        uint32_t v1 = e2m1_pair<4>(qw[w]);
        uint32_t v2 = e2m1_pair<8>(qw[w]);
        uint32_t v3 = e2m1_pair<0>(qw[w]);
        if (!fs) {
            v0 = bf16x2_mul(v0, kBf16Exp126);
            v1 = bf16x2_mul(v1, kBf16Exp126);
            v2 = bf16x2_mul(v2, kBf16Exp126);
            v3 = bf16x2_mul(v3, kBf16Exp126);
        }
        const uint32_t aw[4] = {
            bf16x2_mul(v0, sl), bf16x2_mul(v1, sh), bf16x2_mul(v2, sl), bf16x2_mul(v3, sh)};
        mma_m16n8k16(acc0[w], aw, b0_lo, b1_lo);
        mma_m16n8k16(acc1[w], aw, b0_hi, b1_hi);
    }
}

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
        const uint32_t v0 = bf16x2_mul(e2m1_pair<12>(qw[w]), kBf16Exp126);
        const uint32_t v1 = bf16x2_mul(e2m1_pair<4>(qw[w]),  kBf16Exp126);
        const uint32_t v2 = bf16x2_mul(e2m1_pair<8>(qw[w]),  kBf16Exp126);
        const uint32_t v3 = bf16x2_mul(e2m1_pair<0>(qw[w]),  kBf16Exp126);
        const uint32_t aw[4] = {
            bf16x2_mul(v0, sl), bf16x2_mul(v1, sh), bf16x2_mul(v2, sl), bf16x2_mul(v3, sh)};
        mma_m16n8k16(acc0[w], aw, b0_lo, b1_lo);
        mma_m16n8k16(acc1[w], aw, b0_hi, b1_hi);
    }
}

template <int kMGroups, bool kFullM>
__device__ __forceinline__ void load_b_tile_bf16(
    uint32_t (&b0)[kMGroups],
    uint32_t (&b1)[kMGroups],
    const bf16* sx,
    int ld_row,
    int col_off,
    int active_mg) {
    ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], smem_u32(sx + ld_row * kXStride + col_off));
    if constexpr (kMGroups >= 4) {
        if (kFullM || active_mg > 2) {
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], smem_u32(sx + (ld_row + 16) * kXStride + col_off));
        }
    }
}

template <int kMGroups, bool kFullM>
__device__ __forceinline__ void mma_mxfp4_tile_nx(
    float (&acc)[kMGroups][4][4],
    const uint4& q,
    uint32_t sx_eff,
    uint32_t sy_eff,
    bool fast_scale,
    const uint32_t (&b0)[kMGroups],
    const uint32_t (&b1)[kMGroups],
    int active_mg) {
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t sw = (w < 2) ? sx_eff : sy_eff;
        const uint32_t sl = (w & 1) ? e8m0_scale_bf16x2<1>(sw) : e8m0_scale_bf16x2<0>(sw);
        const uint32_t sh = (w & 1) ? e8m0_scale_bf16x2<3>(sw) : e8m0_scale_bf16x2<2>(sw);
        uint32_t v0 = e2m1_pair<12>(qw[w]);
        uint32_t v1 = e2m1_pair<4>(qw[w]);
        uint32_t v2 = e2m1_pair<8>(qw[w]);
        uint32_t v3 = e2m1_pair<0>(qw[w]);
        if (!fast_scale) {
            v0 = bf16x2_mul(v0, kBf16Exp126);
            v1 = bf16x2_mul(v1, kBf16Exp126);
            v2 = bf16x2_mul(v2, kBf16Exp126);
            v3 = bf16x2_mul(v3, kBf16Exp126);
        }
        const uint32_t aw[4] = {
            bf16x2_mul(v0, sl), bf16x2_mul(v1, sh), bf16x2_mul(v2, sl), bf16x2_mul(v3, sh)};
        if constexpr (kFullM) {
#pragma unroll
            for (int mg = 0; mg < kMGroups; ++mg) {
                mma_m16n8k16(acc[mg][w], aw, b0[mg], b1[mg]);
            }
        } else {
#pragma unroll
            for (int mg = 0; mg < kMGroups; ++mg) {
                if (mg < active_mg) {
                    mma_m16n8k16(acc[mg][w], aw, b0[mg], b1[mg]);
                }
            }
        }
    }
}

// M == 1 direct GEMM1 + clamped_relu2 -> act [10, 4096] BF16 (640 CTAs x 8 warps).
template <bool kPdl>
__global__ void __launch_bounds__(256, 4) c2_up_m1_direct_kernel(
    const bf16* __restrict__ x,
    const int* __restrict__ topk_ids,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    bf16* __restrict__ act,
    int num_experts,
    float clamp_limit,
    float inv_clamp_limit) {
    constexpr int kSK = 8;
    constexpr int kGroupsPerWarp = kUpKGroups / kSK;  // 3
    __shared__ float red[kSK][kTileN + 4];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int k_warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int rt = static_cast<int>(blockIdx.x) / kUpNTiles;
    const int n_tile = static_cast<int>(blockIdx.x) % kUpNTiles;

    pdl_wait<kPdl>();

    const int expert = topk_ids[rt];
    if (!is_routed(expert, num_experts)) {
        pdl_trigger<kPdl>();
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
    uint4 q0_c = ldg_marlin_w(w_base);
    uint4 q1_c = ldg_marlin_w(w_base + static_cast<int64_t>(kUpNTiles) * kTileWords);
    uint2 sv_c = ldg_marlin_sf(s_base);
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
        uint2 sv_n = make_uint2(0u, 0u);
        if (kg + 1 < kGroupsPerWarp) {
            q0_n = ldg_marlin_w(w_base + static_cast<int64_t>(kt_a + 2) * kUpNTiles * kTileWords);
            q1_n = ldg_marlin_w(w_base + static_cast<int64_t>(kt_b + 2) * kUpNTiles * kTileWords);
            sv_n = ldg_marlin_sf(s_base + static_cast<int64_t>(kg + 1) * kInter);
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
    pdl_trigger<kPdl>();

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

// M = 2..128 decode GEMM1 + clamped_relu2 -> act [routes, 4096] BF16 (route-ordered).
template <int kNWarps, int kSK, int kMinBlocks, bool kAllow16, bool kPdl>
__global__ void __launch_bounds__(kNWarps * kSK * 32, kMinBlocks) c2_up_decode_hybrid_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    bf16* __restrict__ act,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_slot_route,
    float clamp_limit,
    float inv_clamp_limit) {
    constexpr int kWarps = kNWarps * kSK;
    constexpr int kThreads = kWarps * 32;
    constexpr int kUpNBlocks = kUpNTiles / kNWarps;
    constexpr int kGroupsPerWarp = kUpKGroups / kSK;

    __shared__ float red[kNWarps][kSK][8][kTileN + 4];
    __shared__ int s_rt[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warp = (kNWarps == 1) ? 0 : (warp % kNWarps);
    const int k_warp = (kNWarps == 1) ? warp : (warp / kNWarps);
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait<kPdl>();

    const int slot = static_cast<int>(blockIdx.x) / kUpNBlocks;
    const int n_block = static_cast<int>(blockIdx.x) % kUpNBlocks;
    if (slot >= d_num_tiles[0]) {
        pdl_trigger<kPdl>();
        return;
    }

    const int n_tile = n_block * kNWarps + n_warp;
    const int expert = d_tile_expert[slot];
    const int count = d_tile_count[slot];
    const int offset = d_tile_offset[slot];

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
        for (int idx = tid; idx < total_pairs; idx += kThreads) {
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
            *reinterpret_cast<__nv_bfloat162*>(
                act + static_cast<int64_t>(s_rt[rt_base + row]) * kInter +
                (n_block * kNWarps + nw) * kTileN + p * 2) =
                __halves2bfloat162(
                    clamped_relu2_bf16(s0, clamp_limit, inv_clamp_limit),
                    clamped_relu2_bf16(s1v, clamp_limit, inv_clamp_limit));
        }
    };

    if constexpr (kAllow16) {
        if (count > 8) {
            const int rt0 = d_slot_route[offset + g];
            const int rt1 = (g + 8 < count) ? d_slot_route[offset + 8 + g] : -1;
            const int tok0 = div10_u32(rt0);
            const int tok1 = (rt1 >= 0) ? div10_u32(rt1) : 0;
            const bf16* xrow0 = x + static_cast<int64_t>(tok0) * kHidden + kt0 * kTileK + 2 * t;
            const bf16* xrow1 = x + static_cast<int64_t>(tok1) * kHidden + kt0 * kTileK + 2 * t;

            float acc0[4][4] = {};
            float acc1[4][4] = {};
            uint4 q0_c = ldg_marlin_w(w_base);
            uint4 q1_c = ldg_marlin_w(w_base + static_cast<int64_t>(kUpNTiles) * kTileWords);
            uint2 sv_c = ldg_marlin_sf(s_base);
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
                uint2 sv_n = make_uint2(0u, 0u);
                if (kg + 1 < kGroupsPerWarp) {
                    q0_n = ldg_marlin_w(w_base + static_cast<int64_t>(kt_a + 2) * kUpNTiles * kTileWords);
                    sv_n = ldg_marlin_sf(s_base + static_cast<int64_t>(kg + 1) * kInter);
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
                    q1_n = ldg_marlin_w(w_base + static_cast<int64_t>(kt_b + 2) * kUpNTiles * kTileWords);
                }
                mma_mxfp4_tile_2x_sv(acc0, acc1, q1_c, sv_c, b0_1_lo, b1_1_lo, b0_1_hi, b1_1_hi);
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
                    red[n_warp][k_warp][row][n] = acc0[w][i];
                }
            }
            if (tid < count) s_rt[tid] = d_slot_route[offset + tid];
            __syncthreads();
            store_rows(8, 0);
            __syncthreads();

            const int rows1 = count - 8;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = 2 * t + (i & 1);
                    const int n = w * 16 + g + (i >= 2 ? 8 : 0);
                    if (row < rows1) red[n_warp][k_warp][row][n] = acc1[w][i];
                }
            }
            __syncthreads();
            pdl_trigger<kPdl>();
            store_rows(rows1, 8);
            return;
        }
    }

    const int rt0 = (g < count) ? d_slot_route[offset + g] : -1;
    const int tok0 = (rt0 >= 0) ? div10_u32(rt0) : 0;
    const bf16* xrow0 = x + static_cast<int64_t>(tok0) * kHidden + kt0 * kTileK + 2 * t;

    float acc0[4][4] = {};
    uint4 q0_c = ldg_marlin_w(w_base);
    uint4 q1_c = ldg_marlin_w(w_base + static_cast<int64_t>(kUpNTiles) * kTileWords);
    uint2 sv_c = ldg_marlin_sf(s_base);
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
        uint2 sv_n = make_uint2(0u, 0u);
        if (kg + 1 < kGroupsPerWarp) {
            q0_n = ldg_marlin_w(w_base + static_cast<int64_t>(kt_a + 2) * kUpNTiles * kTileWords);
            q1_n = ldg_marlin_w(w_base + static_cast<int64_t>(kt_b + 2) * kUpNTiles * kTileWords);
            sv_n = ldg_marlin_sf(s_base + static_cast<int64_t>(kg + 1) * kInter);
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
            if (row < count) red[n_warp][k_warp][row][n] = acc0[w][i];
        }
    }
    if (tid < count) s_rt[tid] = d_slot_route[offset + tid];
    __syncthreads();
    pdl_trigger<kPdl>();
    store_rows(count, 0);
}

// Prefill GEMM1 + exact clamped_relu2_bf16 -> expert-sorted BF16 `act [routes, 4096]`.
template <int kBM, int kNWarps, int kStages, bool kPdl>
__global__ void __launch_bounds__(kNWarps * 32, 2) c2_up_prefill_bf16_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    bf16* __restrict__ act_sorted,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_tok,
    float clamp_limit,
    float inv_clamp_limit) {
    static_assert(kBM == 16 || kBM == 32, "kBM must be 16 or 32");
    static_assert(kStages == 3 || kStages == 4, "kStages must be 3 or 4");
    constexpr int kThreads = kNWarps * 32;
    constexpr int kMGroups = kBM / 8;
    constexpr int kBN = kNWarps * kTileN;
    constexpr int kStageBytes = kBM * kXStride * static_cast<int>(sizeof(bf16));
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kOutStride = kBN + 8;
    constexpr int kOutPassRows = 16;
    constexpr int kOutBytes = kOutPassRows * kOutStride * static_cast<int>(sizeof(bf16));
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int n_warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait<kPdl>();

    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= d_num_tiles[0]) {
        pdl_trigger<kPdl>();
        return;
    }

    const int expert = d_tile_expert[tile] & 0xFFFF;
    const int offset = d_tile_offset[tile];
    const int count = d_tile_count[tile];
    const int n_block = static_cast<int>(blockIdx.x);
    const int n_tile_base = n_block * kNWarps;
    const int n_tile = n_tile_base + n_warp;

    int* s_tok = reinterpret_cast<int*>(smem + kBodyBytes);
    if (tid < kBM) {
        s_tok[tid] = (tid < count) ? d_slot_tok[offset + tid] : 0;
    }
    __syncthreads();

    const uint32_t* w_warp_base =
        w1 + static_cast<int64_t>(expert) * kUpExpertWords +
        static_cast<int64_t>(n_tile) * kTileWords + lane * 4;
    const uint8_t* s_warp_base =
        s1 + static_cast<int64_t>(expert) * kUpKGroups * kInter + n_tile * kTileN + g * 8;
    constexpr int64_t kWStep1 = static_cast<int64_t>(kUpNTiles) * kTileWords;
    constexpr int64_t kWStep2 = 2 * kWStep1;

    const int ld_row = ((lane & 16) >> 1) + (lane & 7);
    const int ld_col = (lane & 8);
    float acc[kMGroups][4][4] = {};

    auto run_mainloop = [&](auto full_tag) {
        constexpr bool kFullM = decltype(full_tag)::value;
        const int active_mg = kFullM ? kMGroups : min(kMGroups, (count + 7) >> 3);
        const int load_chunks = kFullM ? (kBM * 4) : (min(kBM, (count + 15) & ~15) * 4);

        auto issue_x = [&](int kg, int st) {
            bf16* sx = reinterpret_cast<bf16*>(smem + st * kStageBytes);
            constexpr int kXChunks = kBM * 4;
#pragma unroll
            for (int idx = tid; idx < kXChunks; idx += kThreads) {
                if (kFullM || idx < load_chunks) {
                    const int row = idx >> 2;
                    const int c = idx & 3;
                    const int tok = s_tok[row];
                    const bf16* src = x + static_cast<int64_t>(tok) * kHidden + kg * kGroupK + c * 8;
                    if constexpr (kFullM) {
                        cp_async16_l2_256(sx + row * kXStride + c * 8, src);
                    } else {
                        cp_async16_pred_l2_256(sx + row * kXStride + c * 8, src, (row < count) ? 16 : 0);
                    }
                }
            }
            cp_commit();
        };

#pragma unroll
        for (int st = 0; st < kStages - 1; ++st) {
            issue_x(st, st);
        }

        uint4 q0_c = ldg_marlin_w(w_warp_base);
        uint4 q1_c = ldg_marlin_w(w_warp_base + kWStep1);
        uint2 sv_c = ldg_marlin_sf(s_warp_base);

#pragma unroll 1
        for (int kg = 0; kg < kUpKGroups; ++kg) {
            if (kg + (kStages - 2) < kUpKGroups) {
                cp_wait<kStages - 2>();
            } else {
                const int rem = kUpKGroups - 1 - kg;
                if (rem == 0) cp_wait<0>();
                else if (rem == 1) cp_wait<1>();
                else cp_wait<2>();
            }
            __syncthreads();

            const int next_kg = kg + (kStages - 1);
            if (next_kg < kUpKGroups) {
                issue_x(next_kg, next_kg % kStages);
            }

            const bf16* sx = reinterpret_cast<const bf16*>(smem + (kg % kStages) * kStageBytes);
            const bool fs = scales_in_1_127(sv_c.x, sv_c.y);
            const uint32_t sx_eff = fs ? (sv_c.x + 0x7E7E7E7Eu) : sv_c.x;
            const uint32_t sy_eff = fs ? (sv_c.y + 0x7E7E7E7Eu) : sv_c.y;

            uint4 q0_n, q1_n;
            uint2 sv_n = make_uint2(0u, 0u);
            if (kg + 1 < kUpKGroups) {
                q0_n = ldg_marlin_w(w_warp_base + static_cast<int64_t>(kg + 1) * kWStep2);
                sv_n = ldg_marlin_sf(s_warp_base + static_cast<int64_t>(kg + 1) * kInter);
            }
            {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile_bf16<kMGroups, kFullM>(b0, b1, sx, ld_row, ld_col, active_mg);
                mma_mxfp4_tile_nx<kMGroups, kFullM>(acc, q0_c, sx_eff, sy_eff, fs, b0, b1, active_mg);
            }
            if (kg + 1 < kUpKGroups) {
                q1_n = ldg_marlin_w(w_warp_base + static_cast<int64_t>(kg + 1) * kWStep2 + kWStep1);
            }
            {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile_bf16<kMGroups, kFullM>(b0, b1, sx, ld_row, 16 + ld_col, active_mg);
                mma_mxfp4_tile_nx<kMGroups, kFullM>(acc, q1_c, sx_eff, sy_eff, fs, b0, b1, active_mg);
            }
            q0_c = q0_n;
            q1_c = q1_n;
            sv_c = sv_n;
        }
    };

    if (count == kBM) {
        run_mainloop(std::true_type{});
    } else {
        run_mainloop(std::false_type{});
    }

    __syncthreads();

    bf16* s_out = reinterpret_cast<bf16*>(smem);
    constexpr int kRowVecs = kBN / 8;
    const int col_base = n_tile_base * kTileN;
    constexpr int kPasses = kBM / kOutPassRows;
    const int active_mg = min(kMGroups, (count + 7) >> 3);

#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int p_row0 = pass * kOutPassRows;
        const int p_rows = min(kOutPassRows, max(0, count - p_row0));
        if (p_rows <= 0) break;
#pragma unroll
        for (int mg = 0; mg < kMGroups; ++mg) {
            const int g_row0 = mg * 8;
            if (mg < active_mg && g_row0 >= p_row0 && g_row0 < p_row0 + kOutPassRows) {
                const int lr_base = g_row0 - p_row0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int lrow = lr_base + 2 * t + (i & 1);
                        const int col = n_warp * kTileN + w * 16 + g + (i >= 2 ? 8 : 0);
                        if (lrow < p_rows) {
                            s_out[lrow * kOutStride + col] =
                                clamped_relu2_bf16(acc[mg][w][i], clamp_limit, inv_clamp_limit);
                        }
                    }
                }
            }
        }
        __syncthreads();
        const int total_vecs = p_rows * kRowVecs;
        for (int idx = tid; idx < total_vecs; idx += kThreads) {
            const int lrow = idx / kRowVecs;
            const int v = idx % kRowVecs;
            const uint4 val = *reinterpret_cast<const uint4*>(s_out + lrow * kOutStride + v * 8);
            *reinterpret_cast<uint4*>(
                act_sorted + static_cast<int64_t>(offset + p_row0 + lrow) * kInter + col_base + v * 8) = val;
        }
        if (pass + 1 < kPasses) __syncthreads();
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// 8B. Regime 1 (v0.51.0): Union-K Compacted BF16 Tensor-Core FC2 (M = 16..128)
//     Exploits union k-channel sparsity across each expert's <=16 grouped rows:
//       - `c2_unionk_compact_kernel`: 1 CTA/slot ORs active bits across <=16 rows
//         into 512B SMEM bitmask `k_mask[128]`, runs warp __popc + prefix scan ->
//         `union_k_idx[slot, 0..n_act_pad-1]` (uint16, padded to mult of 16),
//         `union_k_count[slot]`, and compact `act_compact[(offset+m), 0..n_act_pad-1]`.
//       - `c2_unionk_down_bf16tc_kernel`: Grid (6 [* kSplitK], max_slots), 256 thr
//         (8 warps, 1x8 over BN=128), BM=16, BN=128, BK=16, 3-stage SMEM pipeline
//         (15.1 KiB SMEM -> >=4 CTAs/SM, 0 spills), reusing dequantized w2_km x w2_sf_km
//         rows across all cnt tokens via native mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// ============================================================================

constexpr int kUnionBM = 16;
constexpr int kUnionBN = 128;
constexpr int kUnionBK = 16;
constexpr int kUnionNBlocks = kHidden / kUnionBN;  // 6 (exact)
constexpr int kUnionAStride = 24;   // 48 B = 12 banks -> 0 bank conflicts for ldmatrix.x4
constexpr int kUnionBStride = 136;  // 272 B = 68 banks (4 mod 32) -> 0 bank conflicts for ldmatrix.x4.trans
constexpr int kUnionStages = 3;

template <bool kPdl, bool kSortedAct>
__global__ void __launch_bounds__(256, 4) c2_unionk_compact_kernel(
    const bf16* __restrict__ act,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_route,
    uint16_t* __restrict__ union_k_idx,
    int* __restrict__ union_k_count,
    bf16* __restrict__ act_compact) {
    __shared__ int s_route[kUnionBM];
    __shared__ uint32_t s_k_mask[128];          // 512 B = 4096 bits
    __shared__ int s_warp_pop[4];
    __shared__ __align__(16) uint16_t s_union_k[kInter];  // 8,192 B

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait<kPdl>();

    if (slot >= d_num_tiles[0]) {
        pdl_trigger<kPdl>();
        return;
    }

    const int offset = d_tile_offset[slot];
    const int cnt = d_tile_count[slot];
    if (cnt <= 0) {
        if (tid == 0) union_k_count[slot] = 0;
        pdl_trigger<kPdl>();
        return;
    }

    if (tid < cnt) {
        s_route[tid] = kSortedAct ? (offset + tid) : d_slot_route[offset + tid];
    }
    __syncthreads();

    // Build 4096-bit union activity mask across all cnt tokens (2 passes x 2048 k-channels).
    // Branchless magnitude OR across cnt rows in 4 uint32s -> 4-lane warp shuffle -> s_k_mask[128].
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int k_chunk = pass * 2048 + tid * 8;
        uint32_t or0 = 0u, or1 = 0u, or2 = 0u, or3 = 0u;
#pragma unroll 1
        for (int m = 0; m < cnt; ++m) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                act + static_cast<int64_t>(s_route[m]) * kInter + k_chunk);
            or0 |= (raw.x & 0x7FFF7FFFu);
            or1 |= (raw.y & 0x7FFF7FFFu);
            or2 |= (raw.z & 0x7FFF7FFFu);
            or3 |= (raw.w & 0x7FFF7FFFu);
        }
        uint32_t b8 = 0u;
        if (or0 & 0x0000FFFFu) b8 |= (1u << 0);
        if (or0 & 0xFFFF0000u) b8 |= (1u << 1);
        if (or1 & 0x0000FFFFu) b8 |= (1u << 2);
        if (or1 & 0xFFFF0000u) b8 |= (1u << 3);
        if (or2 & 0x0000FFFFu) b8 |= (1u << 4);
        if (or2 & 0xFFFF0000u) b8 |= (1u << 5);
        if (or3 & 0x0000FFFFu) b8 |= (1u << 6);
        if (or3 & 0xFFFF0000u) b8 |= (1u << 7);

        uint32_t w32 = b8 << ((lane & 3) * 8);
        w32 |= __shfl_xor_sync(0xffffffffu, w32, 1);
        w32 |= __shfl_xor_sync(0xffffffffu, w32, 2);
        if ((lane & 3) == 0) {
            s_k_mask[k_chunk >> 5] = w32;
        }
    }
    __syncthreads();

    // Warp-level __popc + prefix scan over the 128 mask words (warps 0..3).
    uint32_t my_mask = 0u;
    int my_cnt = 0;
    int excl_in_warp = 0;
    if (tid < 128) {
        my_mask = s_k_mask[tid];
        my_cnt = __popc(my_mask);
        int scan = my_cnt;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, scan, d);
            if (lane >= d) scan += v;
        }
        excl_in_warp = scan - my_cnt;
        if (lane == 31) {
            s_warp_pop[warp] = scan;
        }
    }
    __syncthreads();

    const int n_act = s_warp_pop[0] + s_warp_pop[1] + s_warp_pop[2] + s_warp_pop[3];
    if (tid == 0) {
        union_k_count[slot] = n_act;
    }
    if (n_act == 0) {
        pdl_trigger<kPdl>();
        return;
    }

    const int n_act_pad = (n_act + 15) & ~15;

    if (tid < 128 && my_mask != 0u) {
        int warp_base = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u < warp) warp_base += s_warp_pop[u];
        }
        int pos = warp_base + excl_in_warp;
        const int k_base = tid * 32;
        uint32_t mm = my_mask;
        while (mm != 0u) {
            const int bit = __ffs(static_cast<int>(mm)) - 1;
            mm &= (mm - 1u);
            s_union_k[pos++] = static_cast<uint16_t>(k_base + bit);
        }
    }
    if (tid < 16) {
        const int pad_pos = n_act + tid;
        if (pad_pos < n_act_pad) {
            s_union_k[pad_pos] = 0u;
        }
    }
    __syncthreads();

    // Vectorized store of padded union_k_idx[slot, 0..n_act_pad-1].
    const int idx_vecs = n_act_pad >> 3;  // 8 uint16 per uint4
    uint4* idx_dst = reinterpret_cast<uint4*>(union_k_idx + static_cast<int64_t>(slot) * kInter);
    const uint4* idx_src = reinterpret_cast<const uint4*>(s_union_k);
    for (int i = tid; i < idx_vecs; i += 256) {
        idx_dst[i] = idx_src[i];
    }

    // Gather cnt x n_act_pad BF16 submatrix into compact act_compact[(offset+m), 0..n_act_pad-1].
    // Each thread writes 2 consecutive BF16s (4B -> 128B exact cache line per warp, zero extra sync).
    const bf16 zero_bf16 = __float2bfloat16_rn(0.0f);
    for (int m = 0; m < cnt; ++m) {
        const bf16* src_row = act + static_cast<int64_t>(s_route[m]) * kInter;
        bf16* dst_row = act_compact + static_cast<int64_t>(offset + m) * kInter;
        for (int j0 = tid * 2; j0 < n_act_pad; j0 += 512) {
            const int j1 = j0 + 1;
            const bf16 v0 = (j0 < n_act) ? __ldg(src_row + s_union_k[j0]) : zero_bf16;
            const bf16 v1 = (j1 < n_act) ? __ldg(src_row + s_union_k[j1]) : zero_bf16;
            *reinterpret_cast<__nv_bfloat162*>(dst_row + j0) = __halves2bfloat162(v0, v1);
        }
    }

    pdl_trigger<kPdl>();
}

template <int kSplitK, bool kPdl>
__global__ void __launch_bounds__(256, 4) c2_unionk_down_bf16tc_kernel(
    const bf16* __restrict__ act_compact,
    const uint16_t* __restrict__ union_k_idx,
    const int* __restrict__ union_k_count,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_km,
    const uint8_t* __restrict__ w2_sf_km,
    void* __restrict__ out_buf,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_route,
    const float* __restrict__ d_slot_weight) {
    // 3-stage SMEM pipeline: s_A (2,304 B) + s_B (13,056 B, reused for epilogue) + meta (128 B) = 15.1 KiB.
    __shared__ __align__(16) uint16_t s_A_raw[kUnionStages][kUnionBM][kUnionAStride];
    __shared__ __align__(16) uint8_t s_B_raw[kUnionStages * kUnionBK * kUnionBStride * sizeof(uint16_t)];
    __shared__ int s_rt[kUnionBM];
    __shared__ float s_tw[kUnionBM];

    const int slot = static_cast<int>(blockIdx.y);
    const int bx = static_cast<int>(blockIdx.x);
    const int n_blk_idx = (kSplitK > 1) ? (bx % kUnionNBlocks) : bx;
    const int bk = (kSplitK > 1) ? (bx / kUnionNBlocks) : 0;
    const int n_blk = n_blk_idx * kUnionBN;  // 0, 128, 256, 384, 512, 640

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> 1x8 warp layout over BN=128 (16 cols/warp)
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    pdl_wait<kPdl>();

    if (slot >= d_num_tiles[0]) {
        pdl_trigger<kPdl>();
        return;
    }

    const int expert = d_tile_expert[slot] & 0xFFFF;
    const int offset = d_tile_offset[slot];
    const int cnt = d_tile_count[slot];
    const int n_act = union_k_count[slot];

    if (tid < cnt) {
        const int r = d_slot_route[offset + tid];
        s_rt[tid] = r;
        s_tw[tid] = (d_slot_weight != nullptr) ? d_slot_weight[offset + tid] : topk_weights[r];
    }
    __syncthreads();

    const int num_k_tiles = (n_act + kUnionBK - 1) >> 4;
    int t_beg = 0;
    int t_end = num_k_tiles;
    if constexpr (kSplitK > 1) {
        const int chunk = (num_k_tiles + kSplitK - 1) / kSplitK;
        t_beg = min(num_k_tiles, bk * chunk);
        t_end = min(num_k_tiles, t_beg + chunk);
    }
    const int t_cnt = t_end - t_beg;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (t_cnt > 0) {
        const uint16_t* k_idx_row = union_k_idx + static_cast<int64_t>(slot) * kInter;
        const int rk = tid >> 4;       // 0..15 (k row inside BK=16)
        const int col_grp = tid & 15;  // 0..15 (8 contiguous N cols inside BN=128)
        const int col_n = n_blk + col_grp * 8;
        const uint8_t* w_exp_col =
            w2_km + static_cast<int64_t>(expert) * kDownExpertBytes + (col_n >> 1);
        const uint8_t* sf_exp_col =
            w2_sf_km + static_cast<int64_t>(expert) * kDownSfExpertBytes + col_n;

        uint16_t* s_B = reinterpret_cast<uint16_t*>(s_B_raw);
        constexpr int kBStageElems = kUnionBK * kUnionBStride;

        const int a_ld_row = lane & 15;
        const int a_ld_col = (lane >> 4) * 8;
        const int b_ld_rk = lane & 15;
        const int b_ld_col = warp * 16 + ((lane >> 4) * 8);

        auto issue_a = [&](int tile_idx, int st) {
            if (tid < 32) {
                const int row = tid >> 1;   // 0..15
                const int half = tid & 1;   // 0..1 (8 BF16s = 16 B)
                const bf16* src = act_compact +
                                  static_cast<int64_t>(offset + (row < cnt ? row : 0)) * kInter +
                                  tile_idx * kUnionBK + half * 8;
                cp_async16_pred_l2_256(&s_A_raw[st][row][half * 8], src, (row < cnt) ? 16 : 0);
            }
            cp_commit();
        };

        auto load_w = [&](int tile_idx, uint32_t& q_out, uint2& sf_out) {
            const int j = tile_idx * kUnionBK + rk;
            if (j < n_act) {
                const int k_orig = static_cast<int>(__ldg(k_idx_row + j));
                q_out = load_w_u32<true>(w_exp_col + static_cast<int64_t>(k_orig) * kDownRowBytes);
                sf_out = load_sf_u2<true>(sf_exp_col + static_cast<int64_t>(k_orig >> 5) * kHidden);
            } else {
                q_out = 0u;
                sf_out = make_uint2(0u, 0u);
            }
        };

        // Prologue: issue up to 2 stages of A via cp.async + prefetch stage 0 weights/scales.
        issue_a(t_beg, 0);
        if (t_cnt > 1) {
            issue_a(t_beg + 1, 1);
        }
        uint32_t q_cur = 0u;
        uint2 sf_cur = make_uint2(0u, 0u);
        load_w(t_beg, q_cur, sf_cur);

#pragma unroll 1
        for (int it = 0; it < t_cnt; ++it) {
            const int st = it % kUnionStages;

            // Wait for s_A[st] cp.async while unpacking q_cur x sf_cur -> s_B[st].
            if (it + 1 < t_cnt) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            uint16_t* s_B_st = s_B + st * kBStageElems;
            *reinterpret_cast<uint4*>(s_B_st + rk * kUnionBStride + col_grp * 8) =
                dequant_kmajor_8_bf16(q_cur, sf_cur);
            __syncthreads();

            // Safe to issue cp.async into (it + 2) % 3 = (it - 1) % 3 right after __syncthreads().
            if (it + 2 < t_cnt) {
                issue_a(t_beg + it + 2, (it + 2) % kUnionStages);
            }

            // Prefetch next K-tile weights/scales to overlap HBM latency with ldmatrix + MMA.
            uint32_t q_next = 0u;
            uint2 sf_next = make_uint2(0u, 0u);
            if (it + 1 < t_cnt) {
                load_w(t_beg + it + 1, q_next, sf_next);
            }

            uint32_t a_frag[4];
            ldmatrix_x4(
                a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                smem_u32(&s_A_raw[st][a_ld_row][a_ld_col]));

            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4_trans(
                b0_0, b1_0, b0_1, b1_1,
                smem_u32(s_B_st + b_ld_rk * kUnionBStride + b_ld_col));

            mma_m16n8k16(acc0, a_frag, b0_0, b1_0);
            mma_m16n8k16(acc1, a_frag, b0_1, b1_1);

            q_cur = q_next;
            sf_cur = sf_next;
        }
        __syncthreads();
    }

    // Epilogue: reuse s_B_raw for coalesced 16B stores (handles zeroed acc cleanly when t_cnt == 0).
    const int n0 = warp * 16 + 2 * t;
    const int n1 = warp * 16 + 8 + 2 * t;

    if constexpr (kSplitK > 1) {
        float* s_out_f32 = reinterpret_cast<float*>(s_B_raw);
        if (g < cnt) {
            s_out_f32[g * kUnionBN + n0]     = acc0[0];
            s_out_f32[g * kUnionBN + n0 + 1] = acc0[1];
            s_out_f32[g * kUnionBN + n1]     = acc1[0];
            s_out_f32[g * kUnionBN + n1 + 1] = acc1[1];
        }
        if (g + 8 < cnt) {
            s_out_f32[(g + 8) * kUnionBN + n0]     = acc0[2];
            s_out_f32[(g + 8) * kUnionBN + n0 + 1] = acc0[3];
            s_out_f32[(g + 8) * kUnionBN + n1]     = acc1[2];
            s_out_f32[(g + 8) * kUnionBN + n1 + 1] = acc1[3];
        }
        __syncthreads();
        pdl_trigger<kPdl>();

        // 128 FP32 = 32 float4 vectors per row.
        const int total_vecs = cnt * 32;
        float* partial_out = reinterpret_cast<float*>(out_buf);
        for (int idx = tid; idx < total_vecs; idx += 256) {
            const int row = idx >> 5;
            const int v = idx & 31;
            const float4 val = *reinterpret_cast<const float4*>(s_out_f32 + row * kUnionBN + v * 4);
            *reinterpret_cast<float4*>(
                partial_out + (static_cast<int64_t>(s_rt[row]) * kSplitK + bk) * kHidden +
                n_blk + v * 4) = val;
        }
    } else {
        bf16* s_out_bf16 = reinterpret_cast<bf16*>(s_B_raw);
        if (g < cnt) {
            const float tw0 = s_tw[g];
            *reinterpret_cast<__nv_bfloat162*>(s_out_bf16 + g * kUnionBN + n0) =
                __floats2bfloat162_rn(bf16_round(acc0[0]) * tw0, bf16_round(acc0[1]) * tw0);
            *reinterpret_cast<__nv_bfloat162*>(s_out_bf16 + g * kUnionBN + n1) =
                __floats2bfloat162_rn(bf16_round(acc1[0]) * tw0, bf16_round(acc1[1]) * tw0);
        }
        if (g + 8 < cnt) {
            const float tw1 = s_tw[g + 8];
            *reinterpret_cast<__nv_bfloat162*>(s_out_bf16 + (g + 8) * kUnionBN + n0) =
                __floats2bfloat162_rn(bf16_round(acc0[2]) * tw1, bf16_round(acc0[3]) * tw1);
            *reinterpret_cast<__nv_bfloat162*>(s_out_bf16 + (g + 8) * kUnionBN + n1) =
                __floats2bfloat162_rn(bf16_round(acc1[2]) * tw1, bf16_round(acc1[3]) * tw1);
        }
        __syncthreads();
        pdl_trigger<kPdl>();

        // 128 BF16 = 16 uint4 vectors per row.
        const int total_vecs = cnt * 16;
        bf16* routed_out = reinterpret_cast<bf16*>(out_buf);
        for (int idx = tid; idx < total_vecs; idx += 256) {
            const int row = idx >> 4;
            const int v = idx & 15;
            const uint4 val = *reinterpret_cast<const uint4*>(s_out_bf16 + row * kUnionBN + v * 8);
            *reinterpret_cast<uint4*>(
                routed_out + static_cast<int64_t>(s_rt[row]) * kHidden + n_blk + v * 8) = val;
        }
    }
}

// ============================================================================
// 8C. v0.51.0 Round 2: Resident-Marlin Direct-Read Union-K BF16-TC FC2 (0 B Extra VRAM!)
//     Directly reads resident Marlin `w2 [E, 256, 1536]` int32 & `w2_scale [E, 128, 768]`
//     without duplicating or mutating `w2` (100% shared with prefill!).
//
//     Key SM120 Marlin-Quad insight:
//       In Marlin `w2`, each 16B `uint4` word at `(e, kt, n_tile, lane = 4*g + tm)` holds the
//       EXACT 4-K-row fragment `{16*kt + 2*tm, +1, +8, +9}` for MMA lane `(g, t)` of
//       `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` across all 4 `w` slices (8 N-cols).
//       Because `mma.m16n8k16` pairs lane `(g, t)`'s 4 A-elements exclusively with lane `(g, t)`'s
//       4 B-elements across `t = 0..3`, ANY 4 arbitrary active Marlin quads `(qid_0..qid_3)` pack
//       directly into one `BK=16` MMA step with:
//         - ZERO SMEM in the mainloop (no `s_A`, no `s_B`, no `ldmatrix.trans`!)
//         - ZERO `__syncthreads()` in the K-loop
//         - Sector-exact 32B `ldg_marlin_w_sparse` loads (never pulls skipped sectors)
//         - Single-mul fast E8M0 scale fusion + L1-cached `w2_scale`
//         - Warp-split-K inside CTA (zero global FP32 partials, direct coalesced `routed` write)
// ============================================================================

constexpr int kDownQuads = kInter / 4;  // 1024 Marlin quads (256 kt x 4 tm)

template <bool kPdl, bool kSortedAct>
__global__ void __launch_bounds__(256, 4) c2_unionk_marlin_quad_compact_kernel(
    const bf16* __restrict__ act,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_route,
    uint16_t* __restrict__ union_quad_idx,
    int* __restrict__ union_quad_count,
    bf16* __restrict__ act_compact) {
    __shared__ int s_route[kUnionBM];
    __shared__ int s_warp_cnt[8];
    __shared__ __align__(16) uint16_t s_union_q[kDownQuads];  // 2,048 B

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255 == kt
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait<kPdl>();

    if (slot >= d_num_tiles[0]) {
        pdl_trigger<kPdl>();
        return;
    }

    const int offset = d_tile_offset[slot];
    const int cnt = d_tile_count[slot];
    if (cnt <= 0) {
        if (tid == 0) union_quad_count[slot] = 0;
        pdl_trigger<kPdl>();
        return;
    }

    if (tid < cnt) {
        s_route[tid] = kSortedAct ? (offset + tid) : d_slot_route[offset + tid];
    }
    __syncthreads();

    // Thread `tid` owns `kt = tid` (16 contiguous BF16s = 4 Marlin quads):
    //   tm=0: {k0,k1,k8,k9}   -> (r0.x, r1.x)
    //   tm=1: {k2,k3,k10,k11} -> (r0.y, r1.y)
    //   tm=2: {k4,k5,k12,k13} -> (r0.z, r1.z)
    //   tm=3: {k6,k7,k14,k15} -> (r0.w, r1.w)
    // Single-pass register buffering for cnt <= 4 (>90% of decode slots at M=16..128) cuts
    // global `act` memory traffic in half and eliminates all uncoalesced gather loads!
    uint4 reg_r0[4];
    uint4 reg_r1[4];
    uint32_t or0 = 0u, or1 = 0u, or2 = 0u, or3 = 0u;
    if (cnt <= 4) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                const bf16* p = act + static_cast<int64_t>(s_route[m]) * kInter + tid * 16;
                const uint4 r0 = ldg_act_na_u4(p);
                const uint4 r1 = ldg_act_na_u4(p + 8);
                reg_r0[m] = r0;
                reg_r1[m] = r1;
                or0 |= ((r0.x | r1.x) & 0x7FFF7FFFu);
                or1 |= ((r0.y | r1.y) & 0x7FFF7FFFu);
                or2 |= ((r0.z | r1.z) & 0x7FFF7FFFu);
                or3 |= ((r0.w | r1.w) & 0x7FFF7FFFu);
            }
        }
    } else {
#pragma unroll 1
        for (int m = 0; m < cnt; ++m) {
            const bf16* p = act + static_cast<int64_t>(s_route[m]) * kInter + tid * 16;
            const uint4 r0 = ldg_act_na_u4(p);
            const uint4 r1 = ldg_act_na_u4(p + 8);
            or0 |= ((r0.x | r1.x) & 0x7FFF7FFFu);
            or1 |= ((r0.y | r1.y) & 0x7FFF7FFFu);
            or2 |= ((r0.z | r1.z) & 0x7FFF7FFFu);
            or3 |= ((r0.w | r1.w) & 0x7FFF7FFFu);
        }
    }

    const uint32_t q4 = (or0 != 0u ? 1u : 0u) | (or1 != 0u ? 2u : 0u) |
                        (or2 != 0u ? 4u : 0u) | (or3 != 0u ? 8u : 0u);
    const int my_cnt = __popc(q4);

    int scan = my_cnt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += v;
    }
    const int excl_in_warp = scan - my_cnt;
    if (lane == 31) {
        s_warp_cnt[warp] = scan;
    }
    __syncthreads();

    int warp_base = 0;
    int n_quads = 0;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int wc = s_warp_cnt[u];
        if (u < warp) warp_base += wc;
        n_quads += wc;
    }

    if (tid == 0) {
        union_quad_count[slot] = n_quads;
    }
    if (n_quads == 0) {
        pdl_trigger<kPdl>();
        return;
    }

    const int n_quads_pad = (n_quads + 3) & ~3;
    const int my_pos_base = warp_base + excl_in_warp;
    if (q4 != 0u) {
        int pos = my_pos_base;
        const int q_base = tid * 4;
        if (q4 & 1u) s_union_q[pos++] = static_cast<uint16_t>(q_base + 0);
        if (q4 & 2u) s_union_q[pos++] = static_cast<uint16_t>(q_base + 1);
        if (q4 & 4u) s_union_q[pos++] = static_cast<uint16_t>(q_base + 2);
        if (q4 & 8u) s_union_q[pos++] = static_cast<uint16_t>(q_base + 3);
    }
    if (tid < 4) {
        const int pad_pos = n_quads + tid;
        if (pad_pos < n_quads_pad) {
            s_union_q[pad_pos] = 0u;
        }
    }
    __syncthreads();

    // Coalesced 8B (4 uint16) vectorized store of union_quad_idx[slot, 0..n_quads_pad-1].
    const int idx_vecs = n_quads_pad >> 2;
    uint2* idx_dst = reinterpret_cast<uint2*>(
        union_quad_idx + static_cast<int64_t>(slot) * kDownQuads);
    const uint2* idx_src = reinterpret_cast<const uint2*>(s_union_q);
    for (int i = tid; i < idx_vecs; i += 256) {
        idx_dst[i] = idx_src[i];
    }

    if (cnt <= 4) {
        // Zero-reread register scatter directly into act_compact[(offset+m), 4*p .. 4*p+3].
        if (q4 != 0u) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) {
                    uint2* dst_row = reinterpret_cast<uint2*>(
                        act_compact + static_cast<int64_t>(offset + m) * kInter);
                    int p = my_pos_base;
                    if (q4 & 1u) dst_row[p++] = make_uint2(reg_r0[m].x, reg_r1[m].x);
                    if (q4 & 2u) dst_row[p++] = make_uint2(reg_r0[m].y, reg_r1[m].y);
                    if (q4 & 4u) dst_row[p++] = make_uint2(reg_r0[m].z, reg_r1[m].z);
                    if (q4 & 8u) dst_row[p++] = make_uint2(reg_r0[m].w, reg_r1[m].w);
                }
            }
        }
        if (tid < 4 && (n_quads + tid) < n_quads_pad) {
            const int pad_q = n_quads + tid;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) {
                    uint2* dst_row = reinterpret_cast<uint2*>(
                        act_compact + static_cast<int64_t>(offset + m) * kInter);
                    dst_row[pad_q] = make_uint2(0u, 0u);
                }
            }
        }
    } else {
        // Gather cnt x n_quads_pad quads into act_compact[(offset+m), 4*q .. 4*q+3] as exact
        // `{bf16(k0), bf16(k0+1), bf16(k0+8), bf16(k0+9)}` uint2 (256B coalesced warp stores).
        for (int m = 0; m < cnt; ++m) {
            const bf16* src_row = act + static_cast<int64_t>(s_route[m]) * kInter;
            uint2* dst_row = reinterpret_cast<uint2*>(
                act_compact + static_cast<int64_t>(offset + m) * kInter);
            for (int q = tid; q < n_quads_pad; q += 256) {
                uint2 v = make_uint2(0u, 0u);
                if (q < n_quads) {
                    const int qid = static_cast<int>(s_union_q[q]);
                    const int k0 = ((qid >> 2) << 4) + ((qid & 3) << 1);
                    v.x = __ldg(reinterpret_cast<const uint32_t*>(src_row + k0));
                    v.y = __ldg(reinterpret_cast<const uint32_t*>(src_row + k0 + 8));
                }
                dst_row[q] = v;
            }
        }
    }

    pdl_trigger<kPdl>();
}

template <int kNWarps, int kSK, int kMinBlocks, bool kPdl>
__global__ void __launch_bounds__(kNWarps * kSK * 32, kMinBlocks) c2_unionk_down_marlin_tc_kernel(
    const bf16* __restrict__ act_compact,
    const uint16_t* __restrict__ union_quad_idx,
    const int* __restrict__ union_quad_count,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ w2_marlin,
    const uint8_t* __restrict__ s2_marlin,
    bf16* __restrict__ routed,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_route,
    const float* __restrict__ d_slot_weight) {
    constexpr int kWarps = kNWarps * kSK;
    constexpr int kThreads = kWarps * 32;
    constexpr int kDownNBlocks = kDownNTiles / kNWarps;
    constexpr int64_t kWStepKt = static_cast<int64_t>(kDownNTiles) * kTileWords;  // 1536

    __shared__ float red[kNWarps][kSK][8][kTileN + 4];
    __shared__ int s_rt[kUnionBM];
    __shared__ float s_tw[kUnionBM];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warp = (kNWarps == 1) ? 0 : (warp % kNWarps);
    const int k_warp = (kNWarps == 1) ? warp : (warp / kNWarps);
    const int g = lane >> 2;
    const int t = lane & 3;

    const int slot = static_cast<int>(blockIdx.x) / kDownNBlocks;
    const int n_block = static_cast<int>(blockIdx.x) % kDownNBlocks;
    const int n_tile = n_block * kNWarps + n_warp;

    pdl_wait<kPdl>();

    if (slot >= d_num_tiles[0]) {
        pdl_trigger<kPdl>();
        return;
    }

    const int expert = d_tile_expert[slot] & 0xFFFF;
    const int offset = d_tile_offset[slot];
    const int cnt = d_tile_count[slot];
    if (cnt <= 0) {
        pdl_trigger<kPdl>();
        return;
    }
    const int n_quads = union_quad_count[slot];
    const int n_steps = (n_quads + 3) >> 2;

    const int chunk = (n_steps + kSK - 1) / kSK;
    const int step_beg = min(n_steps, k_warp * chunk);
    const int step_end = min(n_steps, step_beg + chunk);

    const uint16_t* q_idx_row = union_quad_idx + static_cast<int64_t>(slot) * kDownQuads;
    const uint32_t* w_exp_nt =
        w2_marlin + static_cast<int64_t>(expert) * kDownExpertWords +
        static_cast<int64_t>(n_tile) * kTileWords + g * 16;
    const uint8_t* s_exp_nt =
        s2_marlin + static_cast<int64_t>(expert) * kDownKGroups * kHidden +
        n_tile * kTileN + g * 8;

    int prev_kg = -1;
    uint2 cached_sv = make_uint2(0u, 0u);
    auto load_quad = [&](int q, uint4& q_out, uint2& sv_out) {
        if (q < n_quads) {
            const int qid = static_cast<int>(__ldg(q_idx_row + q));
            const int kt = qid >> 2;
            const int tm = qid & 3;
            const int kg = qid >> 3;
            q_out = ldg_marlin_w_sparse(w_exp_nt + static_cast<int64_t>(kt) * kWStepKt + tm * 4);
            if (kg != prev_kg) {
                cached_sv = ldg_marlin_sf_l1(s_exp_nt + static_cast<int64_t>(kg) * kHidden);
                prev_kg = kg;
            }
            sv_out = cached_sv;
        } else {
            q_out = make_uint4(0u, 0u, 0u, 0u);
            sv_out = make_uint2(0u, 0u);
        }
    };

    auto store_rows = [&](int num_rows, int rt_base) {
        constexpr int kRowPairs = kNWarps * (kTileN / 2);
        const int total_pairs = num_rows * kRowPairs;
        for (int idx = tid; idx < total_pairs; idx += kThreads) {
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

    if (cnt > 8) {
        const uint2* ac0 = reinterpret_cast<const uint2*>(
            act_compact + static_cast<int64_t>(offset + g) * kInter);
        const uint2* ac1 = reinterpret_cast<const uint2*>(
            act_compact + static_cast<int64_t>(offset + (g + 8 < cnt ? g + 8 : 0)) * kInter);

        float acc0[4][4] = {};
        float acc1[4][4] = {};

        if (step_beg < step_end) {
            const bool g1_valid = (g + 8 < cnt);
            uint4 qw0, qw1 = make_uint4(0u, 0u, 0u, 0u);
            uint2 sv0, sv1 = make_uint2(0u, 0u);
            uint2 ab0_0, ab1_0;
            uint2 ab0_1 = make_uint2(0u, 0u), ab1_1 = make_uint2(0u, 0u);

            const int q0 = step_beg * 4 + t;
            load_quad(q0, qw0, sv0);
            ab0_0 = (q0 < n_quads) ? ldg_act_na_u2(ac0 + q0) : make_uint2(0u, 0u);
            ab1_0 = (g1_valid && q0 < n_quads) ? ldg_act_na_u2(ac1 + q0) : make_uint2(0u, 0u);

            if (step_beg + 1 < step_end) {
                const int q1 = (step_beg + 1) * 4 + t;
                load_quad(q1, qw1, sv1);
                ab0_1 = (q1 < n_quads) ? ldg_act_na_u2(ac0 + q1) : make_uint2(0u, 0u);
                ab1_1 = (g1_valid && q1 < n_quads) ? ldg_act_na_u2(ac1 + q1) : make_uint2(0u, 0u);
            }

#pragma unroll 1
            for (int step = step_beg; step < step_end; ++step) {
                uint4 qw2 = make_uint4(0u, 0u, 0u, 0u);
                uint2 sv2 = make_uint2(0u, 0u);
                uint2 ab0_2 = make_uint2(0u, 0u);
                uint2 ab1_2 = make_uint2(0u, 0u);
                if (step + 2 < step_end) {
                    const int q2 = (step + 2) * 4 + t;
                    load_quad(q2, qw2, sv2);
                    ab0_2 = (q2 < n_quads) ? ldg_act_na_u2(ac0 + q2) : make_uint2(0u, 0u);
                    ab1_2 = (g1_valid && q2 < n_quads) ? ldg_act_na_u2(ac1 + q2) : make_uint2(0u, 0u);
                }

                mma_mxfp4_tile_2x_sv_fast(acc0, acc1, qw0, sv0, ab0_0.x, ab0_0.y, ab1_0.x, ab1_0.y);
                qw0 = qw1; sv0 = sv1; ab0_0 = ab0_1; ab1_0 = ab1_1;
                qw1 = qw2; sv1 = sv2; ab0_1 = ab0_2; ab1_1 = ab1_2;
            }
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
        if (tid < cnt) {
            const int r_id = d_slot_route[offset + tid];
            s_rt[tid] = r_id;
            s_tw[tid] = (d_slot_weight != nullptr) ? d_slot_weight[offset + tid] : topk_weights[r_id];
        }
        __syncthreads();
        store_rows(8, 0);
        __syncthreads();

        // Pass 2: rows 8..cnt-1
        const int rows1 = cnt - 8;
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
        pdl_trigger<kPdl>();
        store_rows(rows1, 8);
        return;
    }

    const uint2* ac0 = reinterpret_cast<const uint2*>(
        act_compact + static_cast<int64_t>(offset + (g < cnt ? g : 0)) * kInter);

    float acc0[4][4] = {};
    if (step_beg < step_end) {
        const bool g0_valid = (g < cnt);
        uint4 qw0, qw1 = make_uint4(0u, 0u, 0u, 0u);
        uint2 sv0, sv1 = make_uint2(0u, 0u);
        uint2 ab0_0;
        uint2 ab0_1 = make_uint2(0u, 0u);

        const int q0 = step_beg * 4 + t;
        load_quad(q0, qw0, sv0);
        ab0_0 = (g0_valid && q0 < n_quads) ? ldg_act_na_u2(ac0 + q0) : make_uint2(0u, 0u);

        if (step_beg + 1 < step_end) {
            const int q1 = (step_beg + 1) * 4 + t;
            load_quad(q1, qw1, sv1);
            ab0_1 = (g0_valid && q1 < n_quads) ? ldg_act_na_u2(ac0 + q1) : make_uint2(0u, 0u);
        }

#pragma unroll 1
        for (int step = step_beg; step < step_end; ++step) {
            uint4 qw2 = make_uint4(0u, 0u, 0u, 0u);
            uint2 sv2 = make_uint2(0u, 0u);
            uint2 ab0_2 = make_uint2(0u, 0u);
            if (step + 2 < step_end) {
                const int q2 = (step + 2) * 4 + t;
                load_quad(q2, qw2, sv2);
                ab0_2 = (g0_valid && q2 < n_quads) ? ldg_act_na_u2(ac0 + q2) : make_uint2(0u, 0u);
            }

            mma_mxfp4_tile_1x_sv_fast(acc0, qw0, sv0, ab0_0.x, ab0_0.y);
            qw0 = qw1; sv0 = sv1; ab0_0 = ab0_1;
            qw1 = qw2; sv1 = sv2; ab0_1 = ab0_2;
        }
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 2 * t + (i & 1);
            const int n = w * 16 + g + (i >= 2 ? 8 : 0);
            if (row < cnt) {
                red[n_warp][k_warp][row][n] = acc0[w][i];
            }
        }
    }
    if (tid < cnt) {
        const int r_id = d_slot_route[offset + tid];
        s_rt[tid] = r_id;
        s_tw[tid] = (d_slot_weight != nullptr) ? d_slot_weight[offset + tid] : topk_weights[r_id];
    }
    __syncthreads();
    pdl_trigger<kPdl>();
    store_rows(cnt, 0);
}

// ============================================================================
// 9. PDL Launch Helper + CUDA-Graph-Safe Grow-Only Per-Device Workspaces
// ============================================================================
template <typename Kernel, typename... Args>
inline void launch_with_pdl(
    Kernel kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool pdl,
    Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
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

inline int64_t align256(int64_t n) {
    return (n + 255) & ~int64_t(255);
}

constexpr int kMaxDevs = 16;

// Decode workspace (per-device, grow-only, floors at M=128 -> ~32 MiB, 100% CUDA-Graph safe).
struct C2DecodeWorkspace {
    int max_m = 0;
    at::Tensor active_kv;   // uint32 [max_r, 4096] (stored as int32)
    at::Tensor active_cnt;  // int32  [max_r]
    at::Tensor act;         // bf16   [max_r, 4096]
    at::Tensor routed;      // bf16   [max_r, 768] (also aliases FP32 partials for M <= 6)
    at::Tensor meta;        // int32  [1 + 4 * max_r]
};

inline C2DecodeWorkspace& decode_ws_for_dev(int dev) {
    static C2DecodeWorkspace* arr = new C2DecodeWorkspace[kMaxDevs]();
    return arr[dev];
}

inline std::mutex& decode_ws_mutex() {
    static std::mutex* mu = new std::mutex();
    return *mu;
}

inline bool ensure_decode_ws(const at::Tensor& like, int req_m) {
    const int dev = like.device().index();
    if (dev < 0 || dev >= kMaxDevs) return false;
    const int cap_m = std::max(req_m, kMaxDecodeTokens);
    std::lock_guard<std::mutex> lock(decode_ws_mutex());
    C2DecodeWorkspace& ws = decode_ws_for_dev(dev);
    if (ws.max_m >= cap_m && ws.active_kv.defined()) return true;

    auto stream = at::cuda::getCurrentCUDAStream(dev);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream.stream(), &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }

    c10::cuda::CUDAGuard guard(like.device());
    const int max_r = cap_m * kTopK;
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(like.device());
    auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(like.device());
    ws.active_kv = at::empty({max_r, kInter}, opts_i32);
    ws.active_cnt = at::empty({max_r}, opts_i32);
    ws.act = at::empty({max_r, kInter}, opts_bf16);
    ws.routed = at::empty({std::max(max_r, 12 * kTopK), kHidden}, opts_bf16);
    ws.meta = at::empty({1 + 4 * max_r}, opts_i32);
    ws.max_m = cap_m;
    return true;
}

// Prefill transient/cached scratch (same capture-safe pattern as qf_moe_mxfp4_prefill.cu).
struct C2PrefillScratch {
    at::Tensor buf;
    int64_t bytes = 0;
    cudaStream_t last_stream = nullptr;
};

constexpr int64_t kMaxCachedPrefillBytes = 1024LL << 20;  // 1 GiB cap covers M <= 4096

inline at::Tensor acquire_c2_prefill_scratch(
    const c10::Device& device, int64_t need_bytes, cudaStream_t stream) {
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(device);
    const int dev = device.index();
    if (dev < 0 || dev >= kMaxDevs || need_bytes > kMaxCachedPrefillBytes) {
        return at::empty({need_bytes}, opts_u8);
    }

    static std::mutex* mu = new std::mutex();
    static C2PrefillScratch* caches = new C2PrefillScratch[kMaxDevs]();

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);

    std::lock_guard<std::mutex> lock(*mu);
    C2PrefillScratch& cache = caches[dev];
    if (cache.buf.defined() && cache.bytes >= need_bytes) {
        cache.last_stream = stream;
        return cache.buf;
    }
    if (capturing) {
        return at::empty({need_bytes}, opts_u8);
    }
    if (cache.buf.defined() && cache.last_stream != nullptr && cache.last_stream != stream) {
        cudaStreamSynchronize(cache.last_stream);
    }
    constexpr int64_t kGran = 16LL << 20;
    const int64_t alloc_bytes =
        std::min(kMaxCachedPrefillBytes, ((need_bytes + kGran - 1) / kGran) * kGran);
    cache.buf = at::empty({alloc_bytes}, opts_u8);
    cache.bytes = alloc_bytes;
    cache.last_stream = stream;
    return cache.buf;
}

// ============================================================================
// 10. Internal Dispatchers (Templated on kPdl)
// ============================================================================
template <bool kPdl>
inline void launch_sum_splitk(
    int split_k,
    int tokens,
    int num_experts,
    const float* partial_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    const bf16* fc2_norm_ptr,
    float fc2_norm_eps,
    bf16* out_ptr,
    cudaStream_t stream) {
    auto dispatch_sk = [&](auto sk_tag) {
        constexpr int kSK = decltype(sk_tag)::value;
        if (fc2_norm_ptr != nullptr) {
            launch_with_pdl(
                sum_sparse_splitk_norm_kernel<kSK, kPdl>,
                dim3(static_cast<unsigned>(tokens)),
                dim3(96),
                0,
                stream,
                kPdl,
                partial_ptr, ids_ptr, w_ptr, fc2_norm_ptr, out_ptr, num_experts, fc2_norm_eps);
        } else {
            launch_with_pdl(
                sum_sparse_splitk_kernel<kSK, kPdl>,
                dim3(kColBlocks, static_cast<unsigned>(tokens)),
                dim3(32),
                0,
                stream,
                kPdl,
                partial_ptr, ids_ptr, w_ptr, out_ptr, num_experts);
        }
    };
    if (split_k == 6) dispatch_sk(std::integral_constant<int, 6>{});
    else if (split_k == 3) dispatch_sk(std::integral_constant<int, 3>{});
    else dispatch_sk(std::integral_constant<int, 2>{});
}

template <bool kPdl>
inline void launch_sum_topk(
    int tokens,
    int num_experts,
    const bf16* routed_ptr,
    const int* ids_ptr,
    const bf16* fc2_norm_ptr,
    float fc2_norm_eps,
    bf16* out_ptr,
    cudaStream_t stream) {
    if (fc2_norm_ptr != nullptr) {
        launch_with_pdl(
            sum_sparse_topk_norm_kernel<kPdl>,
            dim3(static_cast<unsigned>(tokens)),
            dim3(96),
            0,
            stream,
            kPdl,
            routed_ptr, ids_ptr, fc2_norm_ptr, out_ptr, num_experts, fc2_norm_eps);
    } else {
        launch_with_pdl(
            sum_sparse_topk_kernel<kPdl>,
            dim3(kColBlocks, static_cast<unsigned>(tokens)),
            dim3(32),
            0,
            stream,
            kPdl,
            routed_ptr, ids_ptr, out_ptr, num_experts);
    }
}

template <bool kPdl>
inline void dispatch_c2_sparse_down_core(
    int tokens,
    int num_experts,
    const bf16* act_ptr,
    const uint8_t* w2_km_ptr,
    const uint8_t* w2_sf_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    bf16* out_ptr,
    const bf16* fc2_norm_ptr,
    float fc2_norm_eps,
    const int* pre_expert_offsets,
    const int* pre_sorted_routes,
    const c10::Device& device,
    const at::Tensor& like,
    cudaStream_t stream) {
    const int routes = tokens * kTopK;

    // ------------------------------------------------------------------------
    // Path 1: Pre-grouped expert routing supplied by caller (Prefill/Custom)
    // ------------------------------------------------------------------------
    if (pre_expert_offsets != nullptr && pre_sorted_routes != nullptr) {
        constexpr int kBM = 16;
        const int max_tiles = std::min(routes, num_experts + routes / kBM);
        const int64_t off_kv = 0;
        const int64_t off_cnt = off_kv + align256(static_cast<int64_t>(routes) * kInter * sizeof(uint32_t));
        const int64_t off_routed = off_cnt + align256(static_cast<int64_t>(routes) * sizeof(int));
        const int64_t off_meta = off_routed + align256(static_cast<int64_t>(routes) * kHidden * sizeof(bf16));
        const int64_t total_bytes = off_meta + align256(static_cast<int64_t>(1 + 3 * max_tiles) * sizeof(int));

        at::Tensor scratch = acquire_c2_prefill_scratch(device, total_bytes, stream);
        uint8_t* base = scratch.data_ptr<uint8_t>();
        auto* kv_ptr = reinterpret_cast<uint32_t*>(base + off_kv);
        auto* cnt_ptr = reinterpret_cast<int*>(base + off_cnt);
        auto* routed_ptr = reinterpret_cast<bf16*>(base + off_routed);
        auto* d_num_tiles = reinterpret_cast<int*>(base + off_meta);
        auto* d_tile_expert = d_num_tiles + 1;
        auto* d_tile_offset = d_tile_expert + max_tiles;
        auto* d_tile_count = d_tile_offset + max_tiles;

        launch_with_pdl(
            c2_compact_bf16_kernel<kPdl, true>,
            dim3(static_cast<unsigned>(routes)),
            dim3(256),
            0,
            stream,
            kPdl,
            act_ptr, ids_ptr, kv_ptr, cnt_ptr, num_experts);

        launch_with_pdl(
            c2_build_tiles_from_offsets_kernel<kBM, kPdl>,
            dim3(1),
            dim3(256),
            0,
            stream,
            kPdl,
            pre_expert_offsets, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, num_experts);

        launch_with_pdl(
            c2_sparse_down_expert_batched_kernel<8, false, kPdl>,
            dim3(static_cast<unsigned>(max_tiles), kColBlocks),
            dim3(256),
            0,
            stream,
            kPdl,
            kv_ptr, cnt_ptr, w_ptr, w2_km_ptr, w2_sf_ptr, routed_ptr,
            d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            pre_sorted_routes, static_cast<const float*>(nullptr));

        launch_sum_topk<kPdl>(
            tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
        return;
    }

    // ------------------------------------------------------------------------
    // Path 2: Decode (M = 1..128) using persistent grow-only CUDA-Graph workspace
    // ------------------------------------------------------------------------
    if (tokens <= kMaxDecodeTokens) {
        const bool use_ws = ensure_decode_ws(like, tokens);
        at::Tensor tmp_kv, tmp_cnt, tmp_routed, tmp_meta;
        uint32_t* kv_ptr = nullptr;
        int* cnt_ptr = nullptr;
        bf16* routed_ptr = nullptr;
        int* meta_ptr = nullptr;
        int max_r_eff = routes;

        if (use_ws) {
            C2DecodeWorkspace& ws = decode_ws_for_dev(device.index());
            max_r_eff = ws.max_m * kTopK;
            kv_ptr = reinterpret_cast<uint32_t*>(ws.active_kv.data_ptr<int>());
            cnt_ptr = ws.active_cnt.data_ptr<int>();
            routed_ptr = reinterpret_cast<bf16*>(ws.routed.data_ptr());
            meta_ptr = ws.meta.data_ptr<int>();
        } else {
            auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
            auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
            tmp_kv = at::empty({routes, kInter}, opts_i32);
            tmp_cnt = at::empty({routes}, opts_i32);
            tmp_routed = at::empty({std::max(routes, 24 * kTopK), kHidden}, opts_bf16);
            tmp_meta = at::empty({1 + 4 * routes}, opts_i32);
            kv_ptr = reinterpret_cast<uint32_t*>(tmp_kv.data_ptr<int>());
            cnt_ptr = tmp_cnt.data_ptr<int>();
            routed_ptr = reinterpret_cast<bf16*>(tmp_routed.data_ptr());
            meta_ptr = tmp_meta.data_ptr<int>();
        }

        // Stage A: Compact non-zero BF16 activations -> packed ascending (k_idx, val)
        launch_with_pdl(
            c2_compact_bf16_kernel<kPdl, true>,
            dim3(static_cast<unsigned>(routes)),
            dim3(256),
            0,
            stream,
            kPdl,
            act_ptr, ids_ptr, kv_ptr, cnt_ptr, num_experts);

        // Stage B: Dynamic Sparse FC2
        if (tokens <= 6) {
            const int split_k = (tokens == 1) ? 6 : ((tokens <= 3) ? 3 : 2);
            float* partial_ptr = reinterpret_cast<float*>(routed_ptr);
            if (split_k == 6) {
                launch_with_pdl(
                    c2_sparse_down_decode_splitk_kernel<6, 4, kPdl>,
                    dim3(static_cast<unsigned>(routes * 6 * kColBlocks)),
                    dim3(128),
                    0,
                    stream,
                    kPdl,
                    kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
                    static_cast<void*>(partial_ptr), num_experts);
            } else if (split_k == 3) {
                launch_with_pdl(
                    c2_sparse_down_decode_splitk_kernel<3, 4, kPdl>,
                    dim3(static_cast<unsigned>(routes * 3 * kColBlocks)),
                    dim3(128),
                    0,
                    stream,
                    kPdl,
                    kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
                    static_cast<void*>(partial_ptr), num_experts);
            } else {
                launch_with_pdl(
                    c2_sparse_down_decode_splitk_kernel<2, 4, kPdl>,
                    dim3(static_cast<unsigned>(routes * 2 * kColBlocks)),
                    dim3(128),
                    0,
                    stream,
                    kPdl,
                    kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
                    static_cast<void*>(partial_ptr), num_experts);
            }
            launch_sum_splitk<kPdl>(
                split_k, tokens, num_experts, partial_ptr, ids_ptr, w_ptr,
                fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
        } else if (tokens <= 24 || num_experts > kHistMaxExperts) {
            launch_with_pdl(
                c2_sparse_down_decode_splitk_kernel<1, 4, kPdl>,
                dim3(static_cast<unsigned>(routes * kColBlocks)),
                dim3(128),
                0,
                stream,
                kPdl,
                kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
                static_cast<void*>(routed_ptr), num_experts);
            launch_sum_topk<kPdl>(
                tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
        } else {
            // M = 25..128: Expert-grouped L2-resident sparse FC2
            constexpr int kTileR = 8;
            const int max_tiles = std::min(routes, num_experts + routes / kTileR);
            int* d_num_tiles = meta_ptr;
            int* d_tile_expert = d_num_tiles + 1;
            int* d_tile_count = d_tile_expert + max_r_eff;
            int* d_tile_offset = d_tile_count + max_r_eff;
            int* d_slot_route = d_tile_offset + max_r_eff;

            launch_with_pdl(
                c2_route_decode_hist_kernel<kTileR, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                routes, num_experts);

            launch_with_pdl(
                c2_sparse_down_expert_batched_kernel<4, false, kPdl>,
                dim3(static_cast<unsigned>(max_tiles), kColBlocks),
                dim3(128),
                0,
                stream,
                kPdl,
                kv_ptr, cnt_ptr, w_ptr, w2_km_ptr, w2_sf_ptr, routed_ptr,
                d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                d_slot_route, static_cast<const float*>(nullptr));

            launch_sum_topk<kPdl>(
                tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Path 3: Prefill (M >= 129) — 32-CTA Parallel Expert-Grouped Sparse FC2
    // ------------------------------------------------------------------------
    const bool use_grouped = (num_experts <= kHistMaxExperts);
    const int bm = (tokens <= 512) ? 16 : 32;
    const int max_tiles = use_grouped ? std::min(routes, num_experts + routes / bm) : 0;

    const int64_t off_kv = 0;
    const int64_t off_cnt = off_kv + align256(static_cast<int64_t>(routes) * kInter * sizeof(uint32_t));
    const int64_t off_routed = off_cnt + align256(static_cast<int64_t>(routes) * sizeof(int));
    int64_t total_bytes = off_routed + align256(static_cast<int64_t>(routes) * kHidden * sizeof(bf16));

    int64_t off_meta = total_bytes;
    int64_t off_slot_w = total_bytes;
    if (use_grouped) {
        const int64_t meta_elems =
            static_cast<int64_t>(kRouteChunks) * num_experts + 1 + 3 * max_tiles + routes;
        off_slot_w = off_meta + align256(meta_elems * sizeof(int));
        total_bytes = off_slot_w + align256(static_cast<int64_t>(routes) * sizeof(float));
    }

    at::Tensor scratch = acquire_c2_prefill_scratch(device, total_bytes, stream);
    uint8_t* base = scratch.data_ptr<uint8_t>();
    auto* kv_ptr = reinterpret_cast<uint32_t*>(base + off_kv);
    auto* cnt_ptr = reinterpret_cast<int*>(base + off_cnt);
    auto* routed_ptr = reinterpret_cast<bf16*>(base + off_routed);

    launch_with_pdl(
        c2_compact_bf16_kernel<kPdl, true>,
        dim3(static_cast<unsigned>(routes)),
        dim3(256),
        0,
        stream,
        kPdl,
        act_ptr, ids_ptr, kv_ptr, cnt_ptr, num_experts);

    if (!use_grouped) {
        launch_with_pdl(
            c2_sparse_down_decode_splitk_kernel<1, 4, kPdl>,
            dim3(static_cast<unsigned>(routes * kColBlocks)),
            dim3(128),
            0,
            stream,
            kPdl,
            kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
            static_cast<void*>(routed_ptr), num_experts);
    } else {
        auto* part_cnt = reinterpret_cast<int*>(base + off_meta);
        auto* d_num_tiles = part_cnt + kRouteChunks * num_experts;
        auto* d_tile_expert = d_num_tiles + 1;
        auto* d_tile_offset = d_tile_expert + max_tiles;
        auto* d_tile_count = d_tile_offset + max_tiles;
        auto* d_slot_route = d_tile_count + max_tiles;
        auto* d_slot_weight = reinterpret_cast<float*>(base + off_slot_w);

        launch_with_pdl(
            c2_route_prefill_hist_kernel<kPdl>,
            dim3(kRouteChunks),
            dim3(256),
            static_cast<size_t>(num_experts) * sizeof(int),
            stream,
            kPdl,
            ids_ptr, part_cnt, routes, num_experts);

        const size_t scan_smem = static_cast<size_t>(3 * num_experts) * sizeof(int);
        if (bm == 16) {
            launch_with_pdl(
                c2_route_prefill_scan_scatter_kernel<16, kPdl>,
                dim3(kRouteChunks),
                dim3(256),
                scan_smem,
                stream,
                kPdl,
                ids_ptr, w_ptr, part_cnt,
                d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                static_cast<int*>(nullptr), d_slot_route, d_slot_weight,
                routes, num_experts);
        } else {
            launch_with_pdl(
                c2_route_prefill_scan_scatter_kernel<32, kPdl>,
                dim3(kRouteChunks),
                dim3(256),
                scan_smem,
                stream,
                kPdl,
                ids_ptr, w_ptr, part_cnt,
                d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                static_cast<int*>(nullptr), d_slot_route, d_slot_weight,
                routes, num_experts);
        }

        launch_with_pdl(
            c2_sparse_down_expert_batched_kernel<8, false, kPdl>,
            dim3(static_cast<unsigned>(max_tiles), kColBlocks),
            dim3(256),
            0,
            stream,
            kPdl,
            kv_ptr, cnt_ptr, w_ptr, w2_km_ptr, w2_sf_ptr, routed_ptr,
            d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            d_slot_route, d_slot_weight);
    }

    launch_sum_topk<kPdl>(
        tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
}

template <bool kPdl>
inline void dispatch_c2_sparse_fused_core(
    int tokens,
    int num_experts,
    const bf16* x_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const uint8_t* w2_km_ptr,
    const uint8_t* w2_sf_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    bf16* out_ptr,
    const bf16* fc2_norm_ptr,
    float fc2_norm_eps,
    float clim,
    float inv_clim,
    const c10::Device& device,
    const at::Tensor& like,
    cudaStream_t stream) {
    const int routes = tokens * kTopK;

    // ------------------------------------------------------------------------
    // Decode Fused Path (M = 1..128)
    // ------------------------------------------------------------------------
    if (tokens <= kMaxDecodeTokens) {
        const bool use_ws = ensure_decode_ws(like, tokens);
        at::Tensor tmp_kv, tmp_cnt, tmp_act, tmp_routed, tmp_meta;
        uint32_t* kv_ptr = nullptr;
        int* cnt_ptr = nullptr;
        bf16* act_ptr = nullptr;
        bf16* routed_ptr = nullptr;
        int* meta_ptr = nullptr;
        int max_r_eff = routes;

        if (use_ws) {
            C2DecodeWorkspace& ws = decode_ws_for_dev(device.index());
            max_r_eff = ws.max_m * kTopK;
            kv_ptr = reinterpret_cast<uint32_t*>(ws.active_kv.data_ptr<int>());
            cnt_ptr = ws.active_cnt.data_ptr<int>();
            act_ptr = reinterpret_cast<bf16*>(ws.act.data_ptr());
            routed_ptr = reinterpret_cast<bf16*>(ws.routed.data_ptr());
            meta_ptr = ws.meta.data_ptr<int>();
        } else {
            auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
            auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
            tmp_kv = at::empty({routes, kInter}, opts_i32);
            tmp_cnt = at::empty({routes}, opts_i32);
            tmp_act = at::empty({routes, kInter}, opts_bf16);
            tmp_routed = at::empty({std::max(routes, 24 * kTopK), kHidden}, opts_bf16);
            tmp_meta = at::empty({1 + 4 * routes}, opts_i32);
            kv_ptr = reinterpret_cast<uint32_t*>(tmp_kv.data_ptr<int>());
            cnt_ptr = tmp_cnt.data_ptr<int>();
            act_ptr = reinterpret_cast<bf16*>(tmp_act.data_ptr());
            routed_ptr = reinterpret_cast<bf16*>(tmp_routed.data_ptr());
            meta_ptr = tmp_meta.data_ptr<int>();
        }

        if (tokens == 1) {
            float* partial_ptr = reinterpret_cast<float*>(routed_ptr);
            launch_with_pdl(
                c2_up_m1_direct_kernel<kPdl>,
                dim3(static_cast<unsigned>(kTopK * kUpNTiles)),
                dim3(256),
                0,
                stream,
                kPdl,
                x_ptr, ids_ptr, w1_ptr, s1_ptr, act_ptr, num_experts, clim, inv_clim);

            launch_with_pdl(
                c2_compact_bf16_kernel<kPdl, true>,
                dim3(static_cast<unsigned>(kTopK)),
                dim3(256),
                0,
                stream,
                kPdl,
                act_ptr, ids_ptr, kv_ptr, cnt_ptr, num_experts);

            launch_with_pdl(
                c2_sparse_down_decode_splitk_kernel<6, 4, kPdl>,
                dim3(static_cast<unsigned>(kTopK * 6 * kColBlocks)),
                dim3(128),
                0,
                stream,
                kPdl,
                kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
                static_cast<void*>(partial_ptr), num_experts);

            launch_sum_splitk<kPdl>(
                6, 1, num_experts, partial_ptr, ids_ptr, w_ptr,
                fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
            return;
        }

        TORCH_CHECK(num_experts <= kHistMaxExperts,
                    "qf_moe_mxfp4_c2_sparse_fused: decode requires num_experts <= 2048");

        const int tile_m = (tokens <= 8) ? 8 : 16;
        const int max_slots = std::min(routes, num_experts + routes / tile_m);
        int* d_num_tiles = meta_ptr;
        int* d_tile_expert = d_num_tiles + 1;
        int* d_tile_count = d_tile_expert + max_r_eff;
        int* d_tile_offset = d_tile_count + max_r_eff;
        int* d_slot_route = d_tile_offset + max_r_eff;

        if (tokens <= 8) {
            launch_with_pdl(
                c2_route_decode_hist_kernel<8, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                routes, num_experts);

            launch_with_pdl(
                c2_up_decode_hybrid_kernel<1, 4, 6, false, kPdl>,
                dim3(static_cast<unsigned>(max_slots * kUpNTiles)),
                dim3(128),
                0,
                stream,
                kPdl,
                x_ptr, w1_ptr, s1_ptr, act_ptr,
                d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                clim, inv_clim);
        } else if (tokens <= 24) {
            launch_with_pdl(
                c2_route_decode_hist_kernel<16, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                routes, num_experts);

            launch_with_pdl(
                c2_up_decode_hybrid_kernel<1, 4, 6, true, kPdl>,
                dim3(static_cast<unsigned>(max_slots * kUpNTiles)),
                dim3(128),
                0,
                stream,
                kPdl,
                x_ptr, w1_ptr, s1_ptr, act_ptr,
                d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                clim, inv_clim);
        } else {
            launch_with_pdl(
                c2_route_decode_hist_kernel<16, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                routes, num_experts);

            launch_with_pdl(
                c2_up_decode_hybrid_kernel<2, 2, 6, true, kPdl>,
                dim3(static_cast<unsigned>(max_slots * (kUpNTiles / 2))),
                dim3(128),
                0,
                stream,
                kPdl,
                x_ptr, w1_ptr, s1_ptr, act_ptr,
                d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                clim, inv_clim);
        }

        // Stage A: Compact non-zero BF16 `act`
        launch_with_pdl(
            c2_compact_bf16_kernel<kPdl, true>,
            dim3(static_cast<unsigned>(routes)),
            dim3(256),
            0,
            stream,
            kPdl,
            act_ptr, ids_ptr, kv_ptr, cnt_ptr, num_experts);

        // Stage B: Sparse FC2 (reusing the EXACT same expert tiles for M >= 25!)
        if (tokens <= 6) {
            const int split_k = (tokens <= 3) ? 3 : 2;
            float* partial_ptr = reinterpret_cast<float*>(routed_ptr);
            if (split_k == 3) {
                launch_with_pdl(
                    c2_sparse_down_decode_splitk_kernel<3, 4, kPdl>,
                    dim3(static_cast<unsigned>(routes * 3 * kColBlocks)),
                    dim3(128),
                    0,
                    stream,
                    kPdl,
                    kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
                    static_cast<void*>(partial_ptr), num_experts);
            } else {
                launch_with_pdl(
                    c2_sparse_down_decode_splitk_kernel<2, 4, kPdl>,
                    dim3(static_cast<unsigned>(routes * 2 * kColBlocks)),
                    dim3(128),
                    0,
                    stream,
                    kPdl,
                    kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
                    static_cast<void*>(partial_ptr), num_experts);
            }
            launch_sum_splitk<kPdl>(
                split_k, tokens, num_experts, partial_ptr, ids_ptr, w_ptr,
                fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
        } else if (tokens <= 24) {
            launch_with_pdl(
                c2_sparse_down_decode_splitk_kernel<1, 4, kPdl>,
                dim3(static_cast<unsigned>(routes * kColBlocks)),
                dim3(128),
                0,
                stream,
                kPdl,
                kv_ptr, cnt_ptr, ids_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
                static_cast<void*>(routed_ptr), num_experts);
            launch_sum_topk<kPdl>(
                tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
        } else {
            launch_with_pdl(
                c2_sparse_down_expert_batched_kernel<4, false, kPdl>,
                dim3(static_cast<unsigned>(max_slots), kColBlocks),
                dim3(128),
                0,
                stream,
                kPdl,
                kv_ptr, cnt_ptr, w_ptr, w2_km_ptr, w2_sf_ptr, routed_ptr,
                d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                d_slot_route, static_cast<const float*>(nullptr));
            launch_sum_topk<kPdl>(
                tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Prefill Fused Path (M >= 129): Single Routing -> BF16 Up -> Compact ->
    // Expert-Batched Sparse Down (kSortedAct = true) -> Deterministic TopK Sum
    // ------------------------------------------------------------------------
    TORCH_CHECK(num_experts <= kHistMaxExperts,
                "qf_moe_mxfp4_c2_sparse_fused: prefill requires num_experts <= 2048");

    const int bm = (tokens <= 512) ? 16 : 32;
    const int max_tiles = std::min(routes, num_experts + routes / bm);

    const int64_t meta_elems =
        static_cast<int64_t>(kRouteChunks) * num_experts + 1 + 3 * max_tiles + 2 * routes;
    const int64_t off_meta = 0;
    const int64_t off_slot_w = off_meta + align256(meta_elems * sizeof(int));
    const int64_t off_cnt = off_slot_w + align256(static_cast<int64_t>(routes) * sizeof(float));
    const int64_t off_routed = off_cnt + align256(static_cast<int64_t>(routes) * sizeof(int));
    const int64_t off_act = off_routed + align256(static_cast<int64_t>(routes) * kHidden * sizeof(bf16));
    const int64_t off_kv = off_act + align256(static_cast<int64_t>(routes) * kInter * sizeof(bf16));
    const int64_t total_bytes = off_kv + align256(static_cast<int64_t>(routes) * kInter * sizeof(uint32_t));

    at::Tensor scratch = acquire_c2_prefill_scratch(device, total_bytes, stream);
    uint8_t* base = scratch.data_ptr<uint8_t>();

    auto* part_cnt = reinterpret_cast<int*>(base + off_meta);
    auto* d_num_tiles = part_cnt + kRouteChunks * num_experts;
    auto* d_tile_expert = d_num_tiles + 1;
    auto* d_tile_offset = d_tile_expert + max_tiles;
    auto* d_tile_count = d_tile_offset + max_tiles;
    auto* d_slot_tok = d_tile_count + max_tiles;
    auto* d_slot_route = d_slot_tok + routes;
    auto* d_slot_weight = reinterpret_cast<float*>(base + off_slot_w);
    auto* cnt_ptr = reinterpret_cast<int*>(base + off_cnt);
    auto* routed_ptr = reinterpret_cast<bf16*>(base + off_routed);
    auto* act_sorted_ptr = reinterpret_cast<bf16*>(base + off_act);
    auto* kv_ptr = reinterpret_cast<uint32_t*>(base + off_kv);

    launch_with_pdl(
        c2_route_prefill_hist_kernel<kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, part_cnt, routes, num_experts);

    const size_t scan_smem = static_cast<size_t>(3 * num_experts) * sizeof(int);
    constexpr int kUpNWarps = 8;
    constexpr int kUpStages = 4;
    if (bm == 16) {
        launch_with_pdl(
            c2_route_prefill_scan_scatter_kernel<16, kPdl>,
            dim3(kRouteChunks),
            dim3(256),
            scan_smem,
            stream,
            kPdl,
            ids_ptr, w_ptr, part_cnt,
            d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            d_slot_tok, d_slot_route, d_slot_weight,
            routes, num_experts);

        constexpr size_t kMainB = static_cast<size_t>(kUpStages) * 16 * kXStride * sizeof(bf16);
        constexpr size_t kOutB = static_cast<size_t>(16) * (kUpNWarps * kTileN + 8) * sizeof(bf16);
        constexpr size_t kUpSmem = (kMainB > kOutB ? kMainB : kOutB) + 16 * sizeof(int);
        launch_with_pdl(
            c2_up_prefill_bf16_kernel<16, kUpNWarps, kUpStages, kPdl>,
            dim3(static_cast<unsigned>(kUpNTiles / kUpNWarps), static_cast<unsigned>(max_tiles)),
            dim3(static_cast<unsigned>(kUpNWarps * 32)),
            kUpSmem,
            stream,
            kPdl,
            x_ptr, w1_ptr, s1_ptr, act_sorted_ptr,
            d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok,
            clim, inv_clim);
    } else {
        launch_with_pdl(
            c2_route_prefill_scan_scatter_kernel<32, kPdl>,
            dim3(kRouteChunks),
            dim3(256),
            scan_smem,
            stream,
            kPdl,
            ids_ptr, w_ptr, part_cnt,
            d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            d_slot_tok, d_slot_route, d_slot_weight,
            routes, num_experts);

        constexpr size_t kMainB = static_cast<size_t>(kUpStages) * 32 * kXStride * sizeof(bf16);
        constexpr size_t kOutB = static_cast<size_t>(16) * (kUpNWarps * kTileN + 8) * sizeof(bf16);
        constexpr size_t kUpSmem = (kMainB > kOutB ? kMainB : kOutB) + 32 * sizeof(int);
        launch_with_pdl(
            c2_up_prefill_bf16_kernel<32, kUpNWarps, kUpStages, kPdl>,
            dim3(static_cast<unsigned>(kUpNTiles / kUpNWarps), static_cast<unsigned>(max_tiles)),
            dim3(static_cast<unsigned>(kUpNWarps * 32)),
            kUpSmem,
            stream,
            kPdl,
            x_ptr, w1_ptr, s1_ptr, act_sorted_ptr,
            d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok,
            clim, inv_clim);
    }

    // Compact expert-sorted BF16 activations (all slots in 0..routes-1 are valid routed slots
    // when all topk_ids are valid; if any invalid IDs exist, c2_sparse_down only visits valid slots!).
    launch_with_pdl(
        c2_compact_bf16_kernel<kPdl, false>,
        dim3(static_cast<unsigned>(routes)),
        dim3(256),
        0,
        stream,
        kPdl,
        act_sorted_ptr, static_cast<const int*>(nullptr), kv_ptr, cnt_ptr, num_experts);

    launch_with_pdl(
        c2_sparse_down_expert_batched_kernel<8, true, kPdl>,
        dim3(static_cast<unsigned>(max_tiles), kColBlocks),
        dim3(256),
        0,
        stream,
        kPdl,
        kv_ptr, cnt_ptr, w_ptr, w2_km_ptr, w2_sf_ptr, routed_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
        d_slot_route, d_slot_weight);

    launch_sum_topk<kPdl>(
        tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
}

template <bool kPdl>
inline void dispatch_c2_unionk_down_tc_core(
    int tokens,
    int num_experts,
    const bf16* act_ptr,
    const uint8_t* w2_km_ptr,
    const uint8_t* w2_sf_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    bf16* out_ptr,
    const bf16* fc2_norm_ptr,
    float fc2_norm_eps,
    const int* pre_expert_offsets,
    const int* pre_sorted_routes,
    const c10::Device& device,
    const at::Tensor& like,
    cudaStream_t stream) {
    const int routes = tokens * kTopK;
    const int max_slots = std::min(routes, num_experts + routes / kUnionBM);

    // Split-K when max_slots < 94 to keep all 188 SM120 SMs saturated (6 * max_slots * split_k).
    int split_k = 1;
    if (max_slots < 32) {
        split_k = 3;
    } else if (max_slots < 94) {
        split_k = 2;
    }

    const bool use_pre_grouped = (pre_expert_offsets != nullptr && pre_sorted_routes != nullptr);
    const bool use_decode_path = (!use_pre_grouped && tokens <= kMaxDecodeTokens && num_experts <= kHistMaxExperts);

    at::Tensor scratch_holder;
    at::Tensor tmp_kv, tmp_cnt, tmp_act, tmp_routed, tmp_meta;

    bf16* act_compact_ptr = nullptr;
    uint16_t* union_k_idx_ptr = nullptr;
    int* union_k_cnt_ptr = nullptr;
    void* down_out_ptr = nullptr;
    int* d_num_tiles = nullptr;
    int* d_tile_expert = nullptr;
    int* d_tile_offset = nullptr;
    int* d_tile_count = nullptr;
    const int* d_slot_route = nullptr;
    const float* d_slot_weight = nullptr;

    if (use_decode_path) {
        const bool use_ws = ensure_decode_ws(like, tokens);
        int max_r_eff = routes;
        uint8_t* kv_bytes = nullptr;
        int64_t partial_cap_bytes = 0;
        bf16* routed_buf = nullptr;
        float* partial_buf = nullptr;
        int* meta_ptr = nullptr;

        if (use_ws) {
            C2DecodeWorkspace& ws = decode_ws_for_dev(device.index());
            max_r_eff = ws.max_m * kTopK;
            kv_bytes = reinterpret_cast<uint8_t*>(ws.active_kv.data_ptr<int>());
            union_k_cnt_ptr = ws.active_cnt.data_ptr<int>();
            routed_buf = reinterpret_cast<bf16*>(ws.routed.data_ptr());
            partial_buf = reinterpret_cast<float*>(ws.act.data_ptr());
            partial_cap_bytes = static_cast<int64_t>(max_r_eff) * kInter * sizeof(bf16);
            meta_ptr = ws.meta.data_ptr<int>();
        } else {
            auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
            auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
            tmp_kv = at::empty({routes, kInter}, opts_i32);
            tmp_cnt = at::empty({routes}, opts_i32);
            tmp_act = at::empty({routes, kInter}, opts_bf16);
            tmp_routed = at::empty({routes, kHidden}, opts_bf16);
            tmp_meta = at::empty({1 + 4 * routes}, opts_i32);
            kv_bytes = reinterpret_cast<uint8_t*>(tmp_kv.data_ptr<int>());
            union_k_cnt_ptr = tmp_cnt.data_ptr<int>();
            routed_buf = reinterpret_cast<bf16*>(tmp_routed.data_ptr());
            partial_buf = reinterpret_cast<float*>(tmp_act.data_ptr());
            partial_cap_bytes = static_cast<int64_t>(routes) * kInter * sizeof(bf16);
            meta_ptr = tmp_meta.data_ptr<int>();
        }

        // Partition ws.active_kv (max_r_eff * 4096 * 4 B) into:
        //   [0] act_compact: bf16[max_r_eff, 4096]
        //   [1] union_k_idx: uint16[max_r_eff, 4096]
        const int64_t half_bytes = static_cast<int64_t>(max_r_eff) * kInter * sizeof(bf16);
        act_compact_ptr = reinterpret_cast<bf16*>(kv_bytes);
        union_k_idx_ptr = reinterpret_cast<uint16_t*>(kv_bytes + half_bytes);

        if (split_k == 3 && static_cast<int64_t>(routes) * 3 * kHidden * sizeof(float) > partial_cap_bytes) {
            split_k = 2;
        }
        if (split_k == 2 && static_cast<int64_t>(routes) * 2 * kHidden * sizeof(float) > partial_cap_bytes) {
            split_k = 1;
        }
        down_out_ptr = (split_k > 1) ? static_cast<void*>(partial_buf) : static_cast<void*>(routed_buf);

        d_num_tiles = meta_ptr;
        d_tile_expert = d_num_tiles + 1;
        d_tile_count = d_tile_expert + max_r_eff;
        d_tile_offset = d_tile_count + max_r_eff;
        int* d_slot_route_mut = d_tile_offset + max_r_eff;
        d_slot_route = d_slot_route_mut;

        launch_with_pdl(
            c2_route_decode_hist_kernel<kUnionBM, kPdl>,
            dim3(1),
            dim3(512),
            0,
            stream,
            kPdl,
            ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route_mut,
            routes, num_experts);
    } else {
        const int64_t off_act_c = 0;
        const int64_t off_k_idx = off_act_c + align256(static_cast<int64_t>(routes) * kInter * sizeof(bf16));
        const int64_t off_k_cnt = off_k_idx + align256(static_cast<int64_t>(max_slots) * kInter * sizeof(uint16_t));
        const int64_t down_bytes = (split_k > 1)
            ? (static_cast<int64_t>(routes) * split_k * kHidden * sizeof(float))
            : (static_cast<int64_t>(routes) * kHidden * sizeof(bf16));
        const int64_t off_down = off_k_cnt + align256(static_cast<int64_t>(max_slots) * sizeof(int));
        const int64_t off_meta = off_down + align256(down_bytes);

        int64_t meta_elems = 1 + 3 * static_cast<int64_t>(max_slots);
        int64_t total_bytes = 0;
        int64_t off_slot_w = 0;
        if (use_pre_grouped) {
            total_bytes = off_meta + align256(meta_elems * sizeof(int));
        } else {
            TORCH_CHECK(num_experts <= kHistMaxExperts,
                        "qf_moe_mxfp4_c2_unionk_down_tc: requires num_experts <= 2048");
            meta_elems += static_cast<int64_t>(kRouteChunks) * num_experts + routes;
            off_slot_w = off_meta + align256(meta_elems * sizeof(int));
            total_bytes = off_slot_w + align256(static_cast<int64_t>(routes) * sizeof(float));
        }

        scratch_holder = acquire_c2_prefill_scratch(device, total_bytes, stream);
        uint8_t* base = scratch_holder.data_ptr<uint8_t>();
        act_compact_ptr = reinterpret_cast<bf16*>(base + off_act_c);
        union_k_idx_ptr = reinterpret_cast<uint16_t*>(base + off_k_idx);
        union_k_cnt_ptr = reinterpret_cast<int*>(base + off_k_cnt);
        down_out_ptr = static_cast<void*>(base + off_down);

        if (use_pre_grouped) {
            d_num_tiles = reinterpret_cast<int*>(base + off_meta);
            d_tile_expert = d_num_tiles + 1;
            d_tile_offset = d_tile_expert + max_slots;
            d_tile_count = d_tile_offset + max_slots;
            d_slot_route = pre_sorted_routes;

            launch_with_pdl(
                c2_build_tiles_from_offsets_kernel<kUnionBM, kPdl>,
                dim3(1),
                dim3(256),
                0,
                stream,
                kPdl,
                pre_expert_offsets, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, num_experts);
        } else {
            int* part_cnt = reinterpret_cast<int*>(base + off_meta);
            d_num_tiles = part_cnt + kRouteChunks * num_experts;
            d_tile_expert = d_num_tiles + 1;
            d_tile_offset = d_tile_expert + max_slots;
            d_tile_count = d_tile_offset + max_slots;
            int* d_slot_route_mut = d_tile_count + max_slots;
            float* d_slot_weight_mut = reinterpret_cast<float*>(base + off_slot_w);
            d_slot_route = d_slot_route_mut;
            d_slot_weight = d_slot_weight_mut;

            launch_with_pdl(
                c2_route_prefill_hist_kernel<kPdl>,
                dim3(kRouteChunks),
                dim3(256),
                static_cast<size_t>(num_experts) * sizeof(int),
                stream,
                kPdl,
                ids_ptr, part_cnt, routes, num_experts);

            launch_with_pdl(
                c2_route_prefill_scan_scatter_kernel<kUnionBM, kPdl>,
                dim3(kRouteChunks),
                dim3(256),
                static_cast<size_t>(3 * num_experts) * sizeof(int),
                stream,
                kPdl,
                ids_ptr, w_ptr, part_cnt,
                d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                static_cast<int*>(nullptr), d_slot_route_mut, d_slot_weight_mut,
                routes, num_experts);
        }
    }

    // Stage A: Union-K bitmask compaction + gather into act_compact.
    launch_with_pdl(
        c2_unionk_compact_kernel<kPdl, false>,
        dim3(static_cast<unsigned>(max_slots)),
        dim3(256),
        0,
        stream,
        kPdl,
        act_ptr, d_num_tiles, d_tile_offset, d_tile_count, d_slot_route,
        union_k_idx_ptr, union_k_cnt_ptr, act_compact_ptr);

    // Stage B: BF16 Tensor-Core Union-K FC2 (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32).
    if (split_k == 3) {
        launch_with_pdl(
            c2_unionk_down_bf16tc_kernel<3, kPdl>,
            dim3(static_cast<unsigned>(kUnionNBlocks * 3), static_cast<unsigned>(max_slots)),
            dim3(256),
            0,
            stream,
            kPdl,
            act_compact_ptr, union_k_idx_ptr, union_k_cnt_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
            down_out_ptr, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            d_slot_route, d_slot_weight);
        launch_sum_splitk<kPdl>(
            3, tokens, num_experts, reinterpret_cast<const float*>(down_out_ptr),
            ids_ptr, w_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
    } else if (split_k == 2) {
        launch_with_pdl(
            c2_unionk_down_bf16tc_kernel<2, kPdl>,
            dim3(static_cast<unsigned>(kUnionNBlocks * 2), static_cast<unsigned>(max_slots)),
            dim3(256),
            0,
            stream,
            kPdl,
            act_compact_ptr, union_k_idx_ptr, union_k_cnt_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
            down_out_ptr, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            d_slot_route, d_slot_weight);
        launch_sum_splitk<kPdl>(
            2, tokens, num_experts, reinterpret_cast<const float*>(down_out_ptr),
            ids_ptr, w_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
    } else {
        launch_with_pdl(
            c2_unionk_down_bf16tc_kernel<1, kPdl>,
            dim3(static_cast<unsigned>(kUnionNBlocks), static_cast<unsigned>(max_slots)),
            dim3(256),
            0,
            stream,
            kPdl,
            act_compact_ptr, union_k_idx_ptr, union_k_cnt_ptr, w_ptr, w2_km_ptr, w2_sf_ptr,
            down_out_ptr, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            d_slot_route, d_slot_weight);
        launch_sum_topk<kPdl>(
            tokens, num_experts, reinterpret_cast<const bf16*>(down_out_ptr),
            ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
    }
}

template <bool kPdl>
inline void dispatch_c2_unionk_down_marlin_tc_core(
    int tokens,
    int num_experts,
    const bf16* act_ptr,
    const uint32_t* w2_marlin_ptr,
    const uint8_t* s2_marlin_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    bf16* out_ptr,
    const bf16* fc2_norm_ptr,
    float fc2_norm_eps,
    const int* pre_expert_offsets,
    const int* pre_sorted_routes,
    const c10::Device& device,
    const at::Tensor& like,
    cudaStream_t stream) {
    const int routes = tokens * kTopK;
    const bool use_pre_grouped = (pre_expert_offsets != nullptr && pre_sorted_routes != nullptr);
    const bool use_decode_path =
        (!use_pre_grouped && tokens <= kMaxDecodeTokens && num_experts <= kHistMaxExperts);
    const int tile_m = (use_decode_path && tokens <= 8) ? 8 : kUnionBM;
    const int max_slots = std::min(routes, num_experts + routes / tile_m);

    at::Tensor scratch_holder;
    at::Tensor tmp_kv, tmp_cnt, tmp_routed, tmp_meta;

    bf16* act_compact_ptr = nullptr;
    uint16_t* union_quad_idx_ptr = nullptr;
    int* union_quad_cnt_ptr = nullptr;
    bf16* routed_ptr = nullptr;
    int* d_num_tiles = nullptr;
    int* d_tile_expert = nullptr;
    int* d_tile_offset = nullptr;
    int* d_tile_count = nullptr;
    const int* d_slot_route = nullptr;
    const float* d_slot_weight = nullptr;

    if (use_decode_path) {
        const bool use_ws = ensure_decode_ws(like, tokens);
        int max_r_eff = routes;
        uint8_t* kv_bytes = nullptr;
        int* meta_ptr = nullptr;

        if (use_ws) {
            C2DecodeWorkspace& ws = decode_ws_for_dev(device.index());
            max_r_eff = ws.max_m * kTopK;
            kv_bytes = reinterpret_cast<uint8_t*>(ws.active_kv.data_ptr<int>());
            union_quad_cnt_ptr = ws.active_cnt.data_ptr<int>();
            routed_ptr = reinterpret_cast<bf16*>(ws.routed.data_ptr());
            meta_ptr = ws.meta.data_ptr<int>();
        } else {
            auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
            auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
            tmp_kv = at::empty({routes, kInter}, opts_i32);
            tmp_cnt = at::empty({routes}, opts_i32);
            tmp_routed = at::empty({routes, kHidden}, opts_bf16);
            tmp_meta = at::empty({1 + 4 * routes}, opts_i32);
            kv_bytes = reinterpret_cast<uint8_t*>(tmp_kv.data_ptr<int>());
            union_quad_cnt_ptr = tmp_cnt.data_ptr<int>();
            routed_ptr = reinterpret_cast<bf16*>(tmp_routed.data_ptr());
            meta_ptr = tmp_meta.data_ptr<int>();
        }

        // Partition active_kv (max_r_eff * 4096 * 4 B) into:
        //   [0] act_compact:    bf16[max_r_eff, 4096]
        //   [1] union_quad_idx: uint16[max_r_eff, 1024]
        const int64_t half_bytes = static_cast<int64_t>(max_r_eff) * kInter * sizeof(bf16);
        act_compact_ptr = reinterpret_cast<bf16*>(kv_bytes);
        union_quad_idx_ptr = reinterpret_cast<uint16_t*>(kv_bytes + half_bytes);

        d_num_tiles = meta_ptr;
        d_tile_expert = d_num_tiles + 1;
        d_tile_count = d_tile_expert + max_r_eff;
        d_tile_offset = d_tile_count + max_r_eff;
        int* d_slot_route_mut = d_tile_offset + max_r_eff;
        d_slot_route = d_slot_route_mut;

        if (tile_m == 8) {
            launch_with_pdl(
                c2_route_decode_hist_kernel<8, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route_mut,
                routes, num_experts);
        } else {
            launch_with_pdl(
                c2_route_decode_hist_kernel<kUnionBM, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route_mut,
                routes, num_experts);
        }
    } else {
        const int64_t off_act_c = 0;
        const int64_t off_q_idx = off_act_c + align256(static_cast<int64_t>(routes) * kInter * sizeof(bf16));
        const int64_t off_q_cnt = off_q_idx + align256(static_cast<int64_t>(max_slots) * kDownQuads * sizeof(uint16_t));
        const int64_t off_routed = off_q_cnt + align256(static_cast<int64_t>(max_slots) * sizeof(int));
        const int64_t off_meta = off_routed + align256(static_cast<int64_t>(routes) * kHidden * sizeof(bf16));

        int64_t meta_elems = 1 + 3 * static_cast<int64_t>(max_slots);
        int64_t total_bytes = 0;
        int64_t off_slot_w = 0;
        if (use_pre_grouped) {
            total_bytes = off_meta + align256(meta_elems * sizeof(int));
        } else {
            TORCH_CHECK(num_experts <= kHistMaxExperts,
                        "qf_moe_mxfp4_c2_unionk_down_marlin_tc: requires num_experts <= 2048");
            meta_elems += static_cast<int64_t>(kRouteChunks) * num_experts + routes;
            off_slot_w = off_meta + align256(meta_elems * sizeof(int));
            total_bytes = off_slot_w + align256(static_cast<int64_t>(routes) * sizeof(float));
        }

        scratch_holder = acquire_c2_prefill_scratch(device, total_bytes, stream);
        uint8_t* base = scratch_holder.data_ptr<uint8_t>();
        act_compact_ptr = reinterpret_cast<bf16*>(base + off_act_c);
        union_quad_idx_ptr = reinterpret_cast<uint16_t*>(base + off_q_idx);
        union_quad_cnt_ptr = reinterpret_cast<int*>(base + off_q_cnt);
        routed_ptr = reinterpret_cast<bf16*>(base + off_routed);

        if (use_pre_grouped) {
            d_num_tiles = reinterpret_cast<int*>(base + off_meta);
            d_tile_expert = d_num_tiles + 1;
            d_tile_offset = d_tile_expert + max_slots;
            d_tile_count = d_tile_offset + max_slots;
            d_slot_route = pre_sorted_routes;

            launch_with_pdl(
                c2_build_tiles_from_offsets_kernel<kUnionBM, kPdl>,
                dim3(1),
                dim3(256),
                0,
                stream,
                kPdl,
                pre_expert_offsets, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, num_experts);
        } else {
            int* part_cnt = reinterpret_cast<int*>(base + off_meta);
            d_num_tiles = part_cnt + kRouteChunks * num_experts;
            d_tile_expert = d_num_tiles + 1;
            d_tile_offset = d_tile_expert + max_slots;
            d_tile_count = d_tile_offset + max_slots;
            int* d_slot_route_mut = d_tile_count + max_slots;
            float* d_slot_weight_mut = reinterpret_cast<float*>(base + off_slot_w);
            d_slot_route = d_slot_route_mut;
            d_slot_weight = d_slot_weight_mut;

            launch_with_pdl(
                c2_route_prefill_hist_kernel<kPdl>,
                dim3(kRouteChunks),
                dim3(256),
                static_cast<size_t>(num_experts) * sizeof(int),
                stream,
                kPdl,
                ids_ptr, part_cnt, routes, num_experts);

            launch_with_pdl(
                c2_route_prefill_scan_scatter_kernel<kUnionBM, kPdl>,
                dim3(kRouteChunks),
                dim3(256),
                static_cast<size_t>(3 * num_experts) * sizeof(int),
                stream,
                kPdl,
                ids_ptr, w_ptr, part_cnt,
                d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                static_cast<int*>(nullptr), d_slot_route_mut, d_slot_weight_mut,
                routes, num_experts);
        }
    }

    // Stage A: Marlin-Quad Union-K compaction + exact {k0,k1,k8,k9} gather.
    launch_with_pdl(
        c2_unionk_marlin_quad_compact_kernel<kPdl, false>,
        dim3(static_cast<unsigned>(max_slots)),
        dim3(256),
        0,
        stream,
        kPdl,
        act_ptr, d_num_tiles, d_tile_offset, d_tile_count, d_slot_route,
        union_quad_idx_ptr, union_quad_cnt_ptr, act_compact_ptr);

    // Stage B: Resident-Marlin Direct-Read Union-K BF16-TC FC2 (0 SMEM mainloop).
    if (tokens <= 24) {
        launch_with_pdl(
            c2_unionk_down_marlin_tc_kernel<1, 8, 3, kPdl>,
            dim3(static_cast<unsigned>(max_slots * kDownNTiles)),
            dim3(256),
            0,
            stream,
            kPdl,
            act_compact_ptr, union_quad_idx_ptr, union_quad_cnt_ptr, w_ptr,
            w2_marlin_ptr, s2_marlin_ptr, routed_ptr,
            d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            d_slot_route, d_slot_weight);
    } else {
        launch_with_pdl(
            c2_unionk_down_marlin_tc_kernel<2, 4, 3, kPdl>,
            dim3(static_cast<unsigned>(max_slots * (kDownNTiles / 2))),
            dim3(256),
            0,
            stream,
            kPdl,
            act_compact_ptr, union_quad_idx_ptr, union_quad_cnt_ptr, w_ptr,
            w2_marlin_ptr, s2_marlin_ptr, routed_ptr,
            d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
            d_slot_route, d_slot_weight);
    }

    launch_sum_topk<kPdl>(
        tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
}

template <bool kPdl>
inline void dispatch_c2_unionk_fused_marlin_core(
    int tokens,
    int num_experts,
    const bf16* x_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const uint32_t* w2_marlin_ptr,
    const uint8_t* s2_marlin_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    bf16* out_ptr,
    const bf16* fc2_norm_ptr,
    float fc2_norm_eps,
    float clim,
    float inv_clim,
    const c10::Device& device,
    const at::Tensor& like,
    cudaStream_t stream) {
    TORCH_CHECK(num_experts <= kHistMaxExperts,
                "qf_moe_mxfp4_c2_unionk_fused_marlin: requires num_experts <= 2048");
    const int routes = tokens * kTopK;

    if (tokens <= kMaxDecodeTokens) {
        const bool use_ws = ensure_decode_ws(like, tokens);
        at::Tensor tmp_kv, tmp_cnt, tmp_act, tmp_routed, tmp_meta;
        uint8_t* kv_bytes = nullptr;
        int* union_quad_cnt_ptr = nullptr;
        bf16* act_ptr = nullptr;
        bf16* routed_ptr = nullptr;
        int* meta_ptr = nullptr;
        int max_r_eff = routes;

        if (use_ws) {
            C2DecodeWorkspace& ws = decode_ws_for_dev(device.index());
            max_r_eff = ws.max_m * kTopK;
            kv_bytes = reinterpret_cast<uint8_t*>(ws.active_kv.data_ptr<int>());
            union_quad_cnt_ptr = ws.active_cnt.data_ptr<int>();
            act_ptr = reinterpret_cast<bf16*>(ws.act.data_ptr());
            routed_ptr = reinterpret_cast<bf16*>(ws.routed.data_ptr());
            meta_ptr = ws.meta.data_ptr<int>();
        } else {
            auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
            auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
            tmp_kv = at::empty({routes, kInter}, opts_i32);
            tmp_cnt = at::empty({routes}, opts_i32);
            tmp_act = at::empty({routes, kInter}, opts_bf16);
            tmp_routed = at::empty({routes, kHidden}, opts_bf16);
            tmp_meta = at::empty({1 + 4 * routes}, opts_i32);
            kv_bytes = reinterpret_cast<uint8_t*>(tmp_kv.data_ptr<int>());
            union_quad_cnt_ptr = tmp_cnt.data_ptr<int>();
            act_ptr = reinterpret_cast<bf16*>(tmp_act.data_ptr());
            routed_ptr = reinterpret_cast<bf16*>(tmp_routed.data_ptr());
            meta_ptr = tmp_meta.data_ptr<int>();
        }

        const int64_t half_bytes = static_cast<int64_t>(max_r_eff) * kInter * sizeof(bf16);
        bf16* act_compact_ptr = reinterpret_cast<bf16*>(kv_bytes);
        uint16_t* union_quad_idx_ptr = reinterpret_cast<uint16_t*>(kv_bytes + half_bytes);

        const int tile_m = (tokens <= 8) ? 8 : kUnionBM;
        const int max_slots = std::min(routes, num_experts + routes / tile_m);
        int* d_num_tiles = meta_ptr;
        int* d_tile_expert = d_num_tiles + 1;
        int* d_tile_count = d_tile_expert + max_r_eff;
        int* d_tile_offset = d_tile_count + max_r_eff;
        int* d_slot_route = d_tile_offset + max_r_eff;

        // Stage 1 + 2: Route + Marlin GEMM1 + clamped_relu2_bf16 -> act [routes, 4096]
        if (tokens <= 8) {
            launch_with_pdl(
                c2_route_decode_hist_kernel<8, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                routes, num_experts);

            launch_with_pdl(
                c2_up_decode_hybrid_kernel<1, 4, 6, false, kPdl>,
                dim3(static_cast<unsigned>(max_slots * kUpNTiles)),
                dim3(128),
                0,
                stream,
                kPdl,
                x_ptr, w1_ptr, s1_ptr, act_ptr,
                d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                clim, inv_clim);
        } else if (tokens <= 24) {
            launch_with_pdl(
                c2_route_decode_hist_kernel<kUnionBM, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                routes, num_experts);

            launch_with_pdl(
                c2_up_decode_hybrid_kernel<1, 4, 6, true, kPdl>,
                dim3(static_cast<unsigned>(max_slots * kUpNTiles)),
                dim3(128),
                0,
                stream,
                kPdl,
                x_ptr, w1_ptr, s1_ptr, act_ptr,
                d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                clim, inv_clim);
        } else {
            launch_with_pdl(
                c2_route_decode_hist_kernel<kUnionBM, kPdl>,
                dim3(1),
                dim3(512),
                0,
                stream,
                kPdl,
                ids_ptr, d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                routes, num_experts);

            launch_with_pdl(
                c2_up_decode_hybrid_kernel<2, 2, 6, true, kPdl>,
                dim3(static_cast<unsigned>(max_slots * (kUpNTiles / 2))),
                dim3(128),
                0,
                stream,
                kPdl,
                x_ptr, w1_ptr, s1_ptr, act_ptr,
                d_num_tiles, d_tile_expert, d_tile_count, d_tile_offset, d_slot_route,
                clim, inv_clim);
        }

        // Stage 3: Marlin-Quad Union-K Compaction (reusing exact same expert slots!)
        launch_with_pdl(
            c2_unionk_marlin_quad_compact_kernel<kPdl, false>,
            dim3(static_cast<unsigned>(max_slots)),
            dim3(256),
            0,
            stream,
            kPdl,
            act_ptr, d_num_tiles, d_tile_offset, d_tile_count, d_slot_route,
            union_quad_idx_ptr, union_quad_cnt_ptr, act_compact_ptr);

        // Stage 4: Resident-Marlin Direct-Read Union-K BF16-TC FC2
        if (tokens <= 24) {
            launch_with_pdl(
                c2_unionk_down_marlin_tc_kernel<1, 8, 3, kPdl>,
                dim3(static_cast<unsigned>(max_slots * kDownNTiles)),
                dim3(256),
                0,
                stream,
                kPdl,
                act_compact_ptr, union_quad_idx_ptr, union_quad_cnt_ptr, w_ptr,
                w2_marlin_ptr, s2_marlin_ptr, routed_ptr,
                d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                d_slot_route, static_cast<const float*>(nullptr));
        } else {
            launch_with_pdl(
                c2_unionk_down_marlin_tc_kernel<2, 4, 3, kPdl>,
                dim3(static_cast<unsigned>(max_slots * (kDownNTiles / 2))),
                dim3(256),
                0,
                stream,
                kPdl,
                act_compact_ptr, union_quad_idx_ptr, union_quad_cnt_ptr, w_ptr,
                w2_marlin_ptr, s2_marlin_ptr, routed_ptr,
                d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                d_slot_route, static_cast<const float*>(nullptr));
        }

        // Stage 5: Deterministic Top-K Sum (+ optional fused RMSNorm)
        launch_sum_topk<kPdl>(
            tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
        return;
    }

    // Large-M fallback (M >= 129): 32-CTA Routing -> BF16 Up -> Quad Compact -> Marlin Union-K TC Down
    const int max_tiles = std::min(routes, num_experts + routes / kUnionBM);
    const int64_t meta_elems =
        static_cast<int64_t>(kRouteChunks) * num_experts + 1 + 3 * max_tiles + 2 * routes;
    const int64_t off_meta = 0;
    const int64_t off_slot_w = off_meta + align256(meta_elems * sizeof(int));
    const int64_t off_q_cnt = off_slot_w + align256(static_cast<int64_t>(routes) * sizeof(float));
    const int64_t off_q_idx = off_q_cnt + align256(static_cast<int64_t>(max_tiles) * sizeof(int));
    const int64_t off_routed = off_q_idx + align256(static_cast<int64_t>(max_tiles) * kDownQuads * sizeof(uint16_t));
    const int64_t off_act = off_routed + align256(static_cast<int64_t>(routes) * kHidden * sizeof(bf16));
    const int64_t off_act_c = off_act + align256(static_cast<int64_t>(routes) * kInter * sizeof(bf16));
    const int64_t total_bytes = off_act_c + align256(static_cast<int64_t>(routes) * kInter * sizeof(bf16));

    at::Tensor scratch = acquire_c2_prefill_scratch(device, total_bytes, stream);
    uint8_t* base = scratch.data_ptr<uint8_t>();

    auto* part_cnt = reinterpret_cast<int*>(base + off_meta);
    auto* d_num_tiles = part_cnt + kRouteChunks * num_experts;
    auto* d_tile_expert = d_num_tiles + 1;
    auto* d_tile_offset = d_tile_expert + max_tiles;
    auto* d_tile_count = d_tile_offset + max_tiles;
    auto* d_slot_tok = d_tile_count + max_tiles;
    auto* d_slot_route = d_slot_tok + routes;
    auto* d_slot_weight = reinterpret_cast<float*>(base + off_slot_w);
    auto* union_quad_cnt_ptr = reinterpret_cast<int*>(base + off_q_cnt);
    auto* union_quad_idx_ptr = reinterpret_cast<uint16_t*>(base + off_q_idx);
    auto* routed_ptr = reinterpret_cast<bf16*>(base + off_routed);
    auto* act_sorted_ptr = reinterpret_cast<bf16*>(base + off_act);
    auto* act_compact_ptr = reinterpret_cast<bf16*>(base + off_act_c);

    launch_with_pdl(
        c2_route_prefill_hist_kernel<kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, part_cnt, routes, num_experts);

    const size_t scan_smem = static_cast<size_t>(3 * num_experts) * sizeof(int);
    launch_with_pdl(
        c2_route_prefill_scan_scatter_kernel<kUnionBM, kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        scan_smem,
        stream,
        kPdl,
        ids_ptr, w_ptr, part_cnt,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
        d_slot_tok, d_slot_route, d_slot_weight,
        routes, num_experts);

    constexpr int kUpNWarps = 8;
    constexpr int kUpStages = 4;
    constexpr size_t kMainB = static_cast<size_t>(kUpStages) * kUnionBM * kXStride * sizeof(bf16);
    constexpr size_t kOutB = static_cast<size_t>(16) * (kUpNWarps * kTileN + 8) * sizeof(bf16);
    constexpr size_t kUpSmem = (kMainB > kOutB ? kMainB : kOutB) + kUnionBM * sizeof(int);
    launch_with_pdl(
        c2_up_prefill_bf16_kernel<kUnionBM, kUpNWarps, kUpStages, kPdl>,
        dim3(static_cast<unsigned>(kUpNTiles / kUpNWarps), static_cast<unsigned>(max_tiles)),
        dim3(static_cast<unsigned>(kUpNWarps * 32)),
        kUpSmem,
        stream,
        kPdl,
        x_ptr, w1_ptr, s1_ptr, act_sorted_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok,
        clim, inv_clim);

    launch_with_pdl(
        c2_unionk_marlin_quad_compact_kernel<kPdl, true>,
        dim3(static_cast<unsigned>(max_tiles)),
        dim3(256),
        0,
        stream,
        kPdl,
        act_sorted_ptr, d_num_tiles, d_tile_offset, d_tile_count, d_slot_route,
        union_quad_idx_ptr, union_quad_cnt_ptr, act_compact_ptr);

    launch_with_pdl(
        c2_unionk_down_marlin_tc_kernel<2, 4, 3, kPdl>,
        dim3(static_cast<unsigned>(max_tiles * (kDownNTiles / 2))),
        dim3(256),
        0,
        stream,
        kPdl,
        act_compact_ptr, union_quad_idx_ptr, union_quad_cnt_ptr, w_ptr,
        w2_marlin_ptr, s2_marlin_ptr, routed_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
        d_slot_route, d_slot_weight);

    launch_sum_topk<kPdl>(
        tokens, num_experts, routed_ptr, ids_ptr, fc2_norm_ptr, fc2_norm_eps, out_ptr, stream);
}

}  // namespace qf_moe_mxfp4_c2_sparse

// ============================================================================
// Exported C++ Entry Points (for bind.cpp)
// ============================================================================

bool qf_moe_mxfp4_c2_sparse_prealloc(const at::Tensor& like, int64_t max_m) {
    if (!like.is_cuda()) return false;
    const int req = static_cast<int>(
        std::clamp<int64_t>(max_m, 1, qf_moe_mxfp4_c2_sparse::kMaxDecodeTokens));
    return qf_moe_mxfp4_c2_sparse::ensure_decode_ws(like, req);
}

std::tuple<at::Tensor, at::Tensor> qf_repack_marlin_w2_to_kmajor(
    const at::Tensor& w2_marlin,
    const at::Tensor& w2_scale_marlin,
    bool in_place) {
    using namespace qf_moe_mxfp4_c2_sparse;

    TORCH_CHECK(w2_marlin.is_cuda() && w2_marlin.is_contiguous() &&
                    w2_marlin.dtype() == torch::kInt32 && w2_marlin.dim() == 3,
                "qf_repack_marlin_w2_to_kmajor: w2_marlin must be contiguous CUDA int32 [E, 256, 1536]");
    const int64_t num_experts = w2_marlin.size(0);
    TORCH_CHECK(num_experts >= 1 && w2_marlin.size(1) * w2_marlin.size(2) == kDownExpertWords,
                "qf_repack_marlin_w2_to_kmajor: w2_marlin shape mismatch (expected [E, 256, 1536])");

    TORCH_CHECK(w2_scale_marlin.is_cuda() && w2_scale_marlin.device() == w2_marlin.device() &&
                    w2_scale_marlin.is_contiguous() && w2_scale_marlin.element_size() == 1 &&
                    w2_scale_marlin.dim() == 3 && w2_scale_marlin.size(0) == num_experts &&
                    w2_scale_marlin.size(1) * w2_scale_marlin.size(2) == kDownSfExpertBytes,
                "qf_repack_marlin_w2_to_kmajor: w2_scale_marlin must be contiguous [E, 128, 768] uint8/e8m0");

    c10::cuda::CUDAGuard guard(w2_marlin.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(w2_marlin.device().index()).stream();

    at::Tensor w2_km;
    at::Tensor w2_sf_km;
    if (in_place) {
        // Zero-copy uint8 views aliasing the EXACT same storage (0 B extra VRAM!).
        w2_km = w2_marlin.view(torch::kUInt8).view({num_experts, kInter, kDownRowBytes});
        w2_sf_km = w2_scale_marlin.view(torch::kUInt8).view({num_experts, kDownKGroups, kHidden});
    } else {
        auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(w2_marlin.device());
        w2_km = at::empty({num_experts, kInter, kDownRowBytes}, opts_u8);
        w2_sf_km = at::empty({num_experts, kDownKGroups, kHidden}, opts_u8);
    }

    const auto* w2_src = reinterpret_cast<const uint32_t*>(w2_marlin.data_ptr());
    auto* w2_dst = w2_km.data_ptr<uint8_t>();
    const auto* sf_src = reinterpret_cast<const uint8_t*>(w2_scale_marlin.data_ptr());
    auto* sf_dst = w2_sf_km.data_ptr<uint8_t>();

    repack_w2_marlin_to_kmajor_kernel<<<
        dim3(static_cast<unsigned>(num_experts * kDownKTiles)), dim3(384), 0, stream>>>(
        w2_src, w2_dst);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    repack_w2_scale_marlin_to_kmajor_kernel<<<
        dim3(static_cast<unsigned>(num_experts * kDownKGroups)), dim3(96), 0, stream>>>(
        sf_src, sf_dst);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return std::make_tuple(w2_km, w2_sf_km);
}

at::Tensor qf_moe_mxfp4_c2_sparse_down(
    const at::Tensor& act_bf16,
    const at::Tensor& w2_km,
    const at::Tensor& w2_sf_km,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& expert_offsets,
    const c10::optional<at::Tensor>& sorted_route_ids) {
    using namespace qf_moe_mxfp4_c2_sparse;

    TORCH_CHECK(act_bf16.is_cuda() && act_bf16.is_contiguous() &&
                    act_bf16.dtype() == torch::kBFloat16,
                "qf_moe_mxfp4_c2_sparse_down: act_bf16 must be contiguous CUDA bf16");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.device() == act_bf16.device() &&
                    topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt32 &&
                    topk_ids.dim() == 2 && topk_ids.size(1) == kTopK,
                "qf_moe_mxfp4_c2_sparse_down: topk_ids must be contiguous CUDA int32 [M, 10]");
    const int64_t tokens64 = topk_ids.size(0);
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == act_bf16.device() &&
                    topk_weights.is_contiguous() && topk_weights.dtype() == torch::kFloat32 &&
                    topk_weights.dim() == 2 && topk_weights.size(0) == tokens64 &&
                    topk_weights.size(1) == kTopK,
                "qf_moe_mxfp4_c2_sparse_down: topk_weights must be contiguous CUDA float32 [M, 10]");

    const int64_t routes64 = tokens64 * kTopK;
    const bool valid_act_2d = (act_bf16.dim() == 2 && act_bf16.size(0) == routes64 && act_bf16.size(1) == kInter);
    const bool valid_act_3d = (act_bf16.dim() == 3 && act_bf16.size(0) == tokens64 &&
                               act_bf16.size(1) == kTopK && act_bf16.size(2) == kInter);
    TORCH_CHECK(valid_act_2d || valid_act_3d,
                "qf_moe_mxfp4_c2_sparse_down: act_bf16 must be [M*10, 4096] or [M, 10, 4096]");

    TORCH_CHECK(w2_km.is_cuda() && w2_km.device() == act_bf16.device() &&
                    w2_km.is_contiguous() && w2_km.element_size() == 1 &&
                    w2_km.dim() == 3 && w2_km.size(1) == kInter && w2_km.size(2) == kDownRowBytes,
                "qf_moe_mxfp4_c2_sparse_down: w2_km must be contiguous CUDA uint8 [E, 4096, 384]");
    const int num_experts = static_cast<int>(w2_km.size(0));
    TORCH_CHECK(num_experts >= 1, "qf_moe_mxfp4_c2_sparse_down: E must be >= 1");
    TORCH_CHECK(w2_sf_km.is_cuda() && w2_sf_km.device() == act_bf16.device() &&
                    w2_sf_km.is_contiguous() && w2_sf_km.element_size() == 1 &&
                    w2_sf_km.dim() == 3 && w2_sf_km.size(0) == num_experts &&
                    w2_sf_km.size(1) == kDownKGroups && w2_sf_km.size(2) == kHidden,
                "qf_moe_mxfp4_c2_sparse_down: w2_sf_km must be contiguous CUDA uint8 [E, 128, 768]");

    c10::cuda::CUDAGuard guard(act_bf16.device());

    at::Tensor out;
    if (out_bf16.has_value() && out_bf16.value().defined()) {
        out = out_bf16.value();
        TORCH_CHECK(out.is_cuda() && out.device() == act_bf16.device() &&
                        out.is_contiguous() && out.dtype() == torch::kBFloat16 &&
                        out.dim() == 2 && out.size(0) == tokens64 && out.size(1) == kHidden,
                    "qf_moe_mxfp4_c2_sparse_down: out_bf16 must be contiguous CUDA bf16 [M, 768]");
    } else {
        auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(act_bf16.device());
        out = at::empty({tokens64, kHidden}, opts_bf16);
    }

    if (tokens64 == 0) {
        return out;
    }

    const int* pre_off_ptr = nullptr;
    const int* pre_rt_ptr = nullptr;
    if (expert_offsets.has_value() && expert_offsets.value().defined()) {
        TORCH_CHECK(sorted_route_ids.has_value() && sorted_route_ids.value().defined(),
                    "qf_moe_mxfp4_c2_sparse_down: sorted_route_ids is required when expert_offsets is set");
        const auto& eo = expert_offsets.value();
        const auto& sr = sorted_route_ids.value();
        TORCH_CHECK(eo.is_cuda() && eo.device() == act_bf16.device() && eo.is_contiguous() &&
                        eo.dtype() == torch::kInt32 && eo.dim() == 1 && eo.size(0) == num_experts + 1,
                    "qf_moe_mxfp4_c2_sparse_down: expert_offsets must be contiguous CUDA int32 [E+1]");
        TORCH_CHECK(sr.is_cuda() && sr.device() == act_bf16.device() && sr.is_contiguous() &&
                        sr.dtype() == torch::kInt32 && sr.dim() == 1 && sr.size(0) == routes64,
                    "qf_moe_mxfp4_c2_sparse_down: sorted_route_ids must be contiguous CUDA int32 [M*10]");
        pre_off_ptr = eo.data_ptr<int>();
        pre_rt_ptr = sr.data_ptr<int>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(act_bf16.device().index()).stream();
    const auto* act_ptr = reinterpret_cast<const bf16*>(act_bf16.data_ptr());
    const auto* w2_km_ptr = reinterpret_cast<const uint8_t*>(w2_km.data_ptr());
    const auto* w2_sf_ptr = reinterpret_cast<const uint8_t*>(w2_sf_km.data_ptr());
    const auto* ids_ptr = topk_ids.data_ptr<int>();
    const auto* w_ptr = topk_weights.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

    if (pdl) {
        dispatch_c2_sparse_down_core<true>(
            static_cast<int>(tokens64), num_experts,
            act_ptr, w2_km_ptr, w2_sf_ptr, ids_ptr, w_ptr, out_ptr,
            nullptr, 0.0f, pre_off_ptr, pre_rt_ptr,
            act_bf16.device(), act_bf16, stream);
    } else {
        dispatch_c2_sparse_down_core<false>(
            static_cast<int>(tokens64), num_experts,
            act_ptr, w2_km_ptr, w2_sf_ptr, ids_ptr, w_ptr, out_ptr,
            nullptr, 0.0f, pre_off_ptr, pre_rt_ptr,
            act_bf16.device(), act_bf16, stream);
    }

    return out;
}

at::Tensor qf_moe_mxfp4_c2_sparse_fused(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2_km,
    const at::Tensor& w2_sf_km,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& fc2_norm_weight,
    double fc2_norm_eps) {
    using namespace qf_moe_mxfp4_c2_sparse;

    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 &&
                    x.dim() == 2 && x.size(1) == kHidden,
                "qf_moe_mxfp4_c2_sparse_fused: x must be contiguous CUDA bf16 [M, 768]");
    const int64_t tokens64 = x.size(0);
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.device() == x.device() &&
                    topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt32 &&
                    topk_ids.dim() == 2 && topk_ids.size(0) == tokens64 &&
                    topk_ids.size(1) == kTopK,
                "qf_moe_mxfp4_c2_sparse_fused: topk_ids must be contiguous CUDA int32 [M, 10]");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == x.device() &&
                    topk_weights.is_contiguous() && topk_weights.dtype() == torch::kFloat32 &&
                    topk_weights.dim() == 2 && topk_weights.size(0) == tokens64 &&
                    topk_weights.size(1) == kTopK,
                "qf_moe_mxfp4_c2_sparse_fused: topk_weights must be contiguous CUDA float32 [M, 10]");

    const int num_experts = static_cast<int>(w1.size(0));
    TORCH_CHECK(w1.is_cuda() && w1.device() == x.device() && w1.is_contiguous() &&
                    w1.dtype() == torch::kInt32 && w1.dim() == 3 &&
                    w1.size(1) * w1.size(2) == kUpExpertWords,
                "qf_moe_mxfp4_c2_sparse_fused: w1 must be Marlin-packed [E, 48, 8192] int32");
    TORCH_CHECK(w1_scale.is_cuda() && w1_scale.device() == x.device() &&
                    w1_scale.is_contiguous() && w1_scale.element_size() == 1 &&
                    w1_scale.dim() == 3 && w1_scale.size(0) == num_experts &&
                    w1_scale.size(1) * w1_scale.size(2) == static_cast<int64_t>(kUpKGroups) * kInter,
                "qf_moe_mxfp4_c2_sparse_fused: w1_scale must be contiguous [E, 24, 4096] uint8/e8m0");
    TORCH_CHECK(w2_km.is_cuda() && w2_km.device() == x.device() && w2_km.is_contiguous() &&
                    w2_km.element_size() == 1 && w2_km.dim() == 3 &&
                    w2_km.size(0) == num_experts && w2_km.size(1) == kInter &&
                    w2_km.size(2) == kDownRowBytes,
                "qf_moe_mxfp4_c2_sparse_fused: w2_km must be contiguous [E, 4096, 384] uint8");
    TORCH_CHECK(w2_sf_km.is_cuda() && w2_sf_km.device() == x.device() &&
                    w2_sf_km.is_contiguous() && w2_sf_km.element_size() == 1 &&
                    w2_sf_km.dim() == 3 && w2_sf_km.size(0) == num_experts &&
                    w2_sf_km.size(1) == kDownKGroups && w2_sf_km.size(2) == kHidden,
                "qf_moe_mxfp4_c2_sparse_fused: w2_sf_km must be contiguous [E, 128, 768] uint8/e8m0");

    const bf16* fc2_norm_ptr = nullptr;
    float fc2_norm_eps_f = 0.0f;
    if (fc2_norm_weight.has_value() && fc2_norm_weight.value().defined()) {
        const auto& nw = fc2_norm_weight.value();
        TORCH_CHECK(nw.is_cuda() && nw.device() == x.device() && nw.is_contiguous() &&
                        nw.dtype() == torch::kBFloat16 && nw.numel() == kHidden &&
                        ((reinterpret_cast<uintptr_t>(nw.data_ptr()) & 15u) == 0u),
                    "qf_moe_mxfp4_c2_sparse_fused: fc2_norm_weight must be 16B-aligned [768] bf16");
        TORCH_CHECK(std::isfinite(fc2_norm_eps) && fc2_norm_eps >= 0.0,
                    "qf_moe_mxfp4_c2_sparse_fused: fc2_norm_eps must be finite and >= 0");
        fc2_norm_ptr = reinterpret_cast<const bf16*>(nw.data_ptr());
        fc2_norm_eps_f = static_cast<float>(fc2_norm_eps);
    }

    c10::cuda::CUDAGuard guard(x.device());

    at::Tensor out;
    if (out_bf16.has_value() && out_bf16.value().defined()) {
        out = out_bf16.value();
        TORCH_CHECK(out.is_cuda() && out.device() == x.device() && out.is_contiguous() &&
                        out.dtype() == torch::kBFloat16 && out.sizes() == x.sizes(),
                    "qf_moe_mxfp4_c2_sparse_fused: out_bf16 must match x shape/dtype");
    } else {
        out = at::empty_like(x);
    }

    if (tokens64 == 0) {
        return out;
    }

    const float clim = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
    const float inv_clim = (clim > 0.0f) ? (1.0f / clim) : 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

    const auto* x_ptr = reinterpret_cast<const bf16*>(x.data_ptr());
    const auto* w1_ptr = reinterpret_cast<const uint32_t*>(w1.data_ptr());
    const auto* s1_ptr = reinterpret_cast<const uint8_t*>(w1_scale.data_ptr());
    const auto* w2_km_ptr = reinterpret_cast<const uint8_t*>(w2_km.data_ptr());
    const auto* w2_sf_ptr = reinterpret_cast<const uint8_t*>(w2_sf_km.data_ptr());
    const auto* ids_ptr = topk_ids.data_ptr<int>();
    const auto* w_ptr = topk_weights.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

    if (pdl) {
        dispatch_c2_sparse_fused_core<true>(
            static_cast<int>(tokens64), num_experts,
            x_ptr, w1_ptr, s1_ptr, w2_km_ptr, w2_sf_ptr, ids_ptr, w_ptr, out_ptr,
            fc2_norm_ptr, fc2_norm_eps_f, clim, inv_clim,
            x.device(), x, stream);
    } else {
        dispatch_c2_sparse_fused_core<false>(
            static_cast<int>(tokens64), num_experts,
            x_ptr, w1_ptr, s1_ptr, w2_km_ptr, w2_sf_ptr, ids_ptr, w_ptr, out_ptr,
            fc2_norm_ptr, fc2_norm_eps_f, clim, inv_clim,
            x.device(), x, stream);
    }

    return out;
}

at::Tensor qf_moe_mxfp4_c2_unionk_down_tc(
    const at::Tensor& act_bf16,
    const at::Tensor& w2_km,
    const at::Tensor& w2_sf_km,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& expert_offsets,
    const c10::optional<at::Tensor>& sorted_route_ids) {
    using namespace qf_moe_mxfp4_c2_sparse;

    TORCH_CHECK(act_bf16.is_cuda() && act_bf16.is_contiguous() &&
                    act_bf16.dtype() == torch::kBFloat16,
                "qf_moe_mxfp4_c2_unionk_down_tc: act_bf16 must be contiguous CUDA bf16");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.device() == act_bf16.device() &&
                    topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt32 &&
                    topk_ids.dim() == 2 && topk_ids.size(1) == kTopK,
                "qf_moe_mxfp4_c2_unionk_down_tc: topk_ids must be contiguous CUDA int32 [M, 10]");
    const int64_t tokens64 = topk_ids.size(0);
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == act_bf16.device() &&
                    topk_weights.is_contiguous() && topk_weights.dtype() == torch::kFloat32 &&
                    topk_weights.dim() == 2 && topk_weights.size(0) == tokens64 &&
                    topk_weights.size(1) == kTopK,
                "qf_moe_mxfp4_c2_unionk_down_tc: topk_weights must be contiguous CUDA float32 [M, 10]");

    const int64_t routes64 = tokens64 * kTopK;
    const bool valid_act_2d = (act_bf16.dim() == 2 && act_bf16.size(0) == routes64 && act_bf16.size(1) == kInter);
    const bool valid_act_3d = (act_bf16.dim() == 3 && act_bf16.size(0) == tokens64 &&
                               act_bf16.size(1) == kTopK && act_bf16.size(2) == kInter);
    TORCH_CHECK(valid_act_2d || valid_act_3d,
                "qf_moe_mxfp4_c2_unionk_down_tc: act_bf16 must be [M*10, 4096] or [M, 10, 4096]");

    TORCH_CHECK(w2_km.is_cuda() && w2_km.device() == act_bf16.device() &&
                    w2_km.is_contiguous() && w2_km.element_size() == 1 &&
                    w2_km.dim() == 3 && w2_km.size(1) == kInter && w2_km.size(2) == kDownRowBytes,
                "qf_moe_mxfp4_c2_unionk_down_tc: w2_km must be contiguous CUDA uint8 [E, 4096, 384]");
    const int num_experts = static_cast<int>(w2_km.size(0));
    TORCH_CHECK(num_experts >= 1, "qf_moe_mxfp4_c2_unionk_down_tc: E must be >= 1");
    TORCH_CHECK(w2_sf_km.is_cuda() && w2_sf_km.device() == act_bf16.device() &&
                    w2_sf_km.is_contiguous() && w2_sf_km.element_size() == 1 &&
                    w2_sf_km.dim() == 3 && w2_sf_km.size(0) == num_experts &&
                    w2_sf_km.size(1) == kDownKGroups && w2_sf_km.size(2) == kHidden,
                "qf_moe_mxfp4_c2_unionk_down_tc: w2_sf_km must be contiguous CUDA uint8 [E, 128, 768]");

    c10::cuda::CUDAGuard guard(act_bf16.device());

    at::Tensor out;
    if (out_bf16.has_value() && out_bf16.value().defined()) {
        out = out_bf16.value();
        TORCH_CHECK(out.is_cuda() && out.device() == act_bf16.device() &&
                        out.is_contiguous() && out.dtype() == torch::kBFloat16 &&
                        out.dim() == 2 && out.size(0) == tokens64 && out.size(1) == kHidden,
                    "qf_moe_mxfp4_c2_unionk_down_tc: out_bf16 must be contiguous CUDA bf16 [M, 768]");
    } else {
        auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(act_bf16.device());
        out = at::empty({tokens64, kHidden}, opts_bf16);
    }

    if (tokens64 == 0) {
        return out;
    }

    const int* pre_off_ptr = nullptr;
    const int* pre_rt_ptr = nullptr;
    if (expert_offsets.has_value() && expert_offsets.value().defined()) {
        TORCH_CHECK(sorted_route_ids.has_value() && sorted_route_ids.value().defined(),
                    "qf_moe_mxfp4_c2_unionk_down_tc: sorted_route_ids is required when expert_offsets is set");
        const auto& eo = expert_offsets.value();
        const auto& sr = sorted_route_ids.value();
        TORCH_CHECK(eo.is_cuda() && eo.device() == act_bf16.device() && eo.is_contiguous() &&
                        eo.dtype() == torch::kInt32 && eo.dim() == 1 && eo.size(0) == num_experts + 1,
                    "qf_moe_mxfp4_c2_unionk_down_tc: expert_offsets must be contiguous CUDA int32 [E+1]");
        TORCH_CHECK(sr.is_cuda() && sr.device() == act_bf16.device() && sr.is_contiguous() &&
                        sr.dtype() == torch::kInt32 && sr.dim() == 1 && sr.size(0) == routes64,
                    "qf_moe_mxfp4_c2_unionk_down_tc: sorted_route_ids must be contiguous CUDA int32 [M*10]");
        pre_off_ptr = eo.data_ptr<int>();
        pre_rt_ptr = sr.data_ptr<int>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(act_bf16.device().index()).stream();
    const auto* act_ptr = reinterpret_cast<const bf16*>(act_bf16.data_ptr());
    const auto* w2_km_ptr = reinterpret_cast<const uint8_t*>(w2_km.data_ptr());
    const auto* w2_sf_ptr = reinterpret_cast<const uint8_t*>(w2_sf_km.data_ptr());
    const auto* ids_ptr = topk_ids.data_ptr<int>();
    const auto* w_ptr = topk_weights.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

    if (pdl) {
        dispatch_c2_unionk_down_tc_core<true>(
            static_cast<int>(tokens64), num_experts,
            act_ptr, w2_km_ptr, w2_sf_ptr, ids_ptr, w_ptr, out_ptr,
            nullptr, 0.0f, pre_off_ptr, pre_rt_ptr,
            act_bf16.device(), act_bf16, stream);
    } else {
        dispatch_c2_unionk_down_tc_core<false>(
            static_cast<int>(tokens64), num_experts,
            act_ptr, w2_km_ptr, w2_sf_ptr, ids_ptr, w_ptr, out_ptr,
            nullptr, 0.0f, pre_off_ptr, pre_rt_ptr,
            act_bf16.device(), act_bf16, stream);
    }

    return out;
}

at::Tensor qf_moe_mxfp4_c2_unionk_down_marlin_tc(
    const at::Tensor& act_bf16,
    const at::Tensor& w2_marlin,
    const at::Tensor& w2_scale_marlin,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& expert_offsets,
    const c10::optional<at::Tensor>& sorted_route_ids) {
    using namespace qf_moe_mxfp4_c2_sparse;

    TORCH_CHECK(act_bf16.is_cuda() && act_bf16.is_contiguous() &&
                    act_bf16.dtype() == torch::kBFloat16,
                "qf_moe_mxfp4_c2_unionk_down_marlin_tc: act_bf16 must be contiguous CUDA bf16");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.device() == act_bf16.device() &&
                    topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt32 &&
                    topk_ids.dim() == 2 && topk_ids.size(1) == kTopK,
                "qf_moe_mxfp4_c2_unionk_down_marlin_tc: topk_ids must be contiguous CUDA int32 [M, 10]");
    const int64_t tokens64 = topk_ids.size(0);
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == act_bf16.device() &&
                    topk_weights.is_contiguous() && topk_weights.dtype() == torch::kFloat32 &&
                    topk_weights.dim() == 2 && topk_weights.size(0) == tokens64 &&
                    topk_weights.size(1) == kTopK,
                "qf_moe_mxfp4_c2_unionk_down_marlin_tc: topk_weights must be contiguous CUDA float32 [M, 10]");

    const int64_t routes64 = tokens64 * kTopK;
    const bool valid_act_2d = (act_bf16.dim() == 2 && act_bf16.size(0) == routes64 && act_bf16.size(1) == kInter);
    const bool valid_act_3d = (act_bf16.dim() == 3 && act_bf16.size(0) == tokens64 &&
                               act_bf16.size(1) == kTopK && act_bf16.size(2) == kInter);
    TORCH_CHECK(valid_act_2d || valid_act_3d,
                "qf_moe_mxfp4_c2_unionk_down_marlin_tc: act_bf16 must be [M*10, 4096] or [M, 10, 4096]");

    TORCH_CHECK(w2_marlin.is_cuda() && w2_marlin.device() == act_bf16.device() &&
                    w2_marlin.is_contiguous() && w2_marlin.dtype() == torch::kInt32 &&
                    w2_marlin.dim() == 3 &&
                    w2_marlin.size(1) * w2_marlin.size(2) == kDownExpertWords,
                "qf_moe_mxfp4_c2_unionk_down_marlin_tc: w2_marlin must be contiguous CUDA int32 [E, 256, 1536]");
    const int num_experts = static_cast<int>(w2_marlin.size(0));
    TORCH_CHECK(num_experts >= 1, "qf_moe_mxfp4_c2_unionk_down_marlin_tc: E must be >= 1");
    TORCH_CHECK(w2_scale_marlin.is_cuda() && w2_scale_marlin.device() == act_bf16.device() &&
                    w2_scale_marlin.is_contiguous() && w2_scale_marlin.element_size() == 1 &&
                    w2_scale_marlin.dim() == 3 && w2_scale_marlin.size(0) == num_experts &&
                    w2_scale_marlin.size(1) * w2_scale_marlin.size(2) == kDownSfExpertBytes,
                "qf_moe_mxfp4_c2_unionk_down_marlin_tc: w2_scale_marlin must be contiguous [E, 128, 768] uint8/e8m0");

    c10::cuda::CUDAGuard guard(act_bf16.device());

    at::Tensor out;
    if (out_bf16.has_value() && out_bf16.value().defined()) {
        out = out_bf16.value();
        TORCH_CHECK(out.is_cuda() && out.device() == act_bf16.device() &&
                        out.is_contiguous() && out.dtype() == torch::kBFloat16 &&
                        out.dim() == 2 && out.size(0) == tokens64 && out.size(1) == kHidden,
                    "qf_moe_mxfp4_c2_unionk_down_marlin_tc: out_bf16 must be contiguous CUDA bf16 [M, 768]");
    } else {
        auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(act_bf16.device());
        out = at::empty({tokens64, kHidden}, opts_bf16);
    }

    if (tokens64 == 0) {
        return out;
    }

    const int* pre_off_ptr = nullptr;
    const int* pre_rt_ptr = nullptr;
    if (expert_offsets.has_value() && expert_offsets.value().defined()) {
        TORCH_CHECK(sorted_route_ids.has_value() && sorted_route_ids.value().defined(),
                    "qf_moe_mxfp4_c2_unionk_down_marlin_tc: sorted_route_ids is required when expert_offsets is set");
        const auto& eo = expert_offsets.value();
        const auto& sr = sorted_route_ids.value();
        TORCH_CHECK(eo.is_cuda() && eo.device() == act_bf16.device() && eo.is_contiguous() &&
                        eo.dtype() == torch::kInt32 && eo.dim() == 1 && eo.size(0) == num_experts + 1,
                    "qf_moe_mxfp4_c2_unionk_down_marlin_tc: expert_offsets must be contiguous CUDA int32 [E+1]");
        TORCH_CHECK(sr.is_cuda() && sr.device() == act_bf16.device() && sr.is_contiguous() &&
                        sr.dtype() == torch::kInt32 && sr.dim() == 1 && sr.size(0) == routes64,
                    "qf_moe_mxfp4_c2_unionk_down_marlin_tc: sorted_route_ids must be contiguous CUDA int32 [M*10]");
        pre_off_ptr = eo.data_ptr<int>();
        pre_rt_ptr = sr.data_ptr<int>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(act_bf16.device().index()).stream();
    const auto* act_ptr = reinterpret_cast<const bf16*>(act_bf16.data_ptr());
    const auto* w2_ptr = reinterpret_cast<const uint32_t*>(w2_marlin.data_ptr());
    const auto* s2_ptr = reinterpret_cast<const uint8_t*>(w2_scale_marlin.data_ptr());
    const auto* ids_ptr = topk_ids.data_ptr<int>();
    const auto* w_ptr = topk_weights.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

    if (pdl) {
        dispatch_c2_unionk_down_marlin_tc_core<true>(
            static_cast<int>(tokens64), num_experts,
            act_ptr, w2_ptr, s2_ptr, ids_ptr, w_ptr, out_ptr,
            nullptr, 0.0f, pre_off_ptr, pre_rt_ptr,
            act_bf16.device(), act_bf16, stream);
    } else {
        dispatch_c2_unionk_down_marlin_tc_core<false>(
            static_cast<int>(tokens64), num_experts,
            act_ptr, w2_ptr, s2_ptr, ids_ptr, w_ptr, out_ptr,
            nullptr, 0.0f, pre_off_ptr, pre_rt_ptr,
            act_bf16.device(), act_bf16, stream);
    }

    return out;
}

at::Tensor qf_moe_mxfp4_c2_unionk_fused_marlin(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2_marlin,
    const at::Tensor& w2_scale_marlin,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& fc2_norm_weight,
    double fc2_norm_eps) {
    using namespace qf_moe_mxfp4_c2_sparse;

    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 &&
                    x.dim() == 2 && x.size(1) == kHidden,
                "qf_moe_mxfp4_c2_unionk_fused_marlin: x must be contiguous CUDA bf16 [M, 768]");
    const int64_t tokens64 = x.size(0);
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.device() == x.device() &&
                    topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt32 &&
                    topk_ids.dim() == 2 && topk_ids.size(0) == tokens64 &&
                    topk_ids.size(1) == kTopK,
                "qf_moe_mxfp4_c2_unionk_fused_marlin: topk_ids must be contiguous CUDA int32 [M, 10]");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == x.device() &&
                    topk_weights.is_contiguous() && topk_weights.dtype() == torch::kFloat32 &&
                    topk_weights.dim() == 2 && topk_weights.size(0) == tokens64 &&
                    topk_weights.size(1) == kTopK,
                "qf_moe_mxfp4_c2_unionk_fused_marlin: topk_weights must be contiguous CUDA float32 [M, 10]");

    const int num_experts = static_cast<int>(w1.size(0));
    TORCH_CHECK(w1.is_cuda() && w1.device() == x.device() && w1.is_contiguous() &&
                    w1.dtype() == torch::kInt32 && w1.dim() == 3 &&
                    w1.size(1) * w1.size(2) == kUpExpertWords,
                "qf_moe_mxfp4_c2_unionk_fused_marlin: w1 must be Marlin-packed [E, 48, 8192] int32");
    TORCH_CHECK(w1_scale.is_cuda() && w1_scale.device() == x.device() &&
                    w1_scale.is_contiguous() && w1_scale.element_size() == 1 &&
                    w1_scale.dim() == 3 && w1_scale.size(0) == num_experts &&
                    w1_scale.size(1) * w1_scale.size(2) == static_cast<int64_t>(kUpKGroups) * kInter,
                "qf_moe_mxfp4_c2_unionk_fused_marlin: w1_scale must be contiguous [E, 24, 4096] uint8/e8m0");
    TORCH_CHECK(w2_marlin.is_cuda() && w2_marlin.device() == x.device() &&
                    w2_marlin.is_contiguous() && w2_marlin.dtype() == torch::kInt32 &&
                    w2_marlin.dim() == 3 && w2_marlin.size(0) == num_experts &&
                    w2_marlin.size(1) * w2_marlin.size(2) == kDownExpertWords,
                "qf_moe_mxfp4_c2_unionk_fused_marlin: w2_marlin must be Marlin-packed [E, 256, 1536] int32");
    TORCH_CHECK(w2_scale_marlin.is_cuda() && w2_scale_marlin.device() == x.device() &&
                    w2_scale_marlin.is_contiguous() && w2_scale_marlin.element_size() == 1 &&
                    w2_scale_marlin.dim() == 3 && w2_scale_marlin.size(0) == num_experts &&
                    w2_scale_marlin.size(1) * w2_scale_marlin.size(2) == kDownSfExpertBytes,
                "qf_moe_mxfp4_c2_unionk_fused_marlin: w2_scale_marlin must be contiguous [E, 128, 768] uint8/e8m0");

    const bf16* fc2_norm_ptr = nullptr;
    float fc2_norm_eps_f = 0.0f;
    if (fc2_norm_weight.has_value() && fc2_norm_weight.value().defined()) {
        const auto& nw = fc2_norm_weight.value();
        TORCH_CHECK(nw.is_cuda() && nw.device() == x.device() && nw.is_contiguous() &&
                        nw.dtype() == torch::kBFloat16 && nw.numel() == kHidden &&
                        ((reinterpret_cast<uintptr_t>(nw.data_ptr()) & 15u) == 0u),
                    "qf_moe_mxfp4_c2_unionk_fused_marlin: fc2_norm_weight must be 16B-aligned [768] bf16");
        TORCH_CHECK(std::isfinite(fc2_norm_eps) && fc2_norm_eps >= 0.0,
                    "qf_moe_mxfp4_c2_unionk_fused_marlin: fc2_norm_eps must be finite and >= 0");
        fc2_norm_ptr = reinterpret_cast<const bf16*>(nw.data_ptr());
        fc2_norm_eps_f = static_cast<float>(fc2_norm_eps);
    }

    c10::cuda::CUDAGuard guard(x.device());

    at::Tensor out;
    if (out_bf16.has_value() && out_bf16.value().defined()) {
        out = out_bf16.value();
        TORCH_CHECK(out.is_cuda() && out.device() == x.device() && out.is_contiguous() &&
                        out.dtype() == torch::kBFloat16 && out.sizes() == x.sizes(),
                    "qf_moe_mxfp4_c2_unionk_fused_marlin: out_bf16 must match x shape/dtype");
    } else {
        out = at::empty_like(x);
    }

    if (tokens64 == 0) {
        return out;
    }

    const float clim = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
    const float inv_clim = (clim > 0.0f) ? (1.0f / clim) : 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

    const auto* x_ptr = reinterpret_cast<const bf16*>(x.data_ptr());
    const auto* w1_ptr = reinterpret_cast<const uint32_t*>(w1.data_ptr());
    const auto* s1_ptr = reinterpret_cast<const uint8_t*>(w1_scale.data_ptr());
    const auto* w2_ptr = reinterpret_cast<const uint32_t*>(w2_marlin.data_ptr());
    const auto* s2_ptr = reinterpret_cast<const uint8_t*>(w2_scale_marlin.data_ptr());
    const auto* ids_ptr = topk_ids.data_ptr<int>();
    const auto* w_ptr = topk_weights.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

    if (pdl) {
        dispatch_c2_unionk_fused_marlin_core<true>(
            static_cast<int>(tokens64), num_experts,
            x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, ids_ptr, w_ptr, out_ptr,
            fc2_norm_ptr, fc2_norm_eps_f, clim, inv_clim,
            x.device(), x, stream);
    } else {
        dispatch_c2_unionk_fused_marlin_core<false>(
            static_cast<int>(tokens64), num_experts,
            x_ptr, w1_ptr, s1_ptr, w2_ptr, s2_ptr, ids_ptr, w_ptr, out_ptr,
            fc2_norm_ptr, fc2_norm_eps_f, clim, inv_clim,
            x.device(), x, stream);
    }

    return out;
}
