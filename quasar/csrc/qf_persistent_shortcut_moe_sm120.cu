// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 (GB202) Single-Launch Persistent Post-Attention Shortcut MoE Megakernel
// Target: NemoChonk-Nano-95B (`M = 1..16`, `H_model = 3072`, `H_latent = 768`, `I = 4096`,
//         `E = 512`, `K = 10`, `clamp_limit = 16.0`)
//
// Execution Contract:
//   - `__launch_bounds__(128, 3)`: 3 CTAs/SM x 128 threads = 564 persistent CTAs on GB202 (188 SMs)
//   - Static + dynamic SMEM <= 32,768 B (verified via static_assert; actual union peak ~8.8 KiB)
//   - Runtime occupancy guard via query_persistent_ctas() (deadlock-free under Green Contexts)
//   - ZERO extra weight VRAM: reads resident Marlin-repacked MXFP4 `w1/w1_scale/w2/w2_scale`,
//     BF16 `gate_w`/`fc2_norm_w`, BF16 or canonical MXFP8 `fc1_latent_w`/`fc2_latent_w`,
//     and optional BF16 or MXFP8 dense `shared_up_w`/`shared_down_w` in-place
//   - 100% CUDA-Graph & SM120 PDL safe across unlimited replays (zero host memset between replays)
//
// Key Optimizations:
//   1. Exact BF16 router-logit parity (`bf16_round(sum)`) fixing the M=16 rank-10/11 flip bug
//      (`cos: 0.993 -> >=0.99999` across all M=1..16).
//   2. M <= 4 (`kSmallM`) fast path:
//        - Zero-split-K 256-CTA Router (L2::evict_first v8, 0 router_partials, 0 splitk barrier)
//          running concurrently with 288-CTA `fc1_latent_proj` (544/564 CTAs = 96.5% Wave-0!)
//        - Zero-SMEM half-warp FMA for BF16 `fc1_latent_proj` & `fc2_latent_proj`
//        - Hoisted FP16->FP32 weight conversion in MXFP8 latent projections
//   3. Static Wave-0 + dynamic tail in Phase 1 & Phase 2 (eliminates Wave-0 dag_cursor contention).
//   4. ZERO Barrier 2 & ZERO Barrier 3: per-`n_tile` (`0..11`) tile-fused TopK-Sum + `fc2_norm`
//      overlapped with FC2 tail (eliminates 2 global barriers and the 1-CTA Phase-3A bottleneck!).
//   5. Optional Fused Dense Shared Expert (`qf_persistent_shortcut_moe_with_shared`):
//        - `shared_up + clamped_relu2` runs concurrently in Phase 1 dynamic pool
//        - `shared_down` fuses directly into Phase 3B `fc2_latent_proj` output registers!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "qf_persistent_sync_sm120.cuh"

namespace qf_persistent_shortcut {

using bf16 = __nv_bfloat16;
using namespace qf_persistent;

constexpr int32_t kModelH = 3072;
constexpr int32_t kLatentH = 768;
constexpr int32_t kInter = 4096;
constexpr int32_t kExperts = 512;
constexpr int32_t kTopK = 10;
constexpr int32_t kSmallMThreshold = 4;

// Marlin MXFP4 geometry (exact match to qf_moe_mxfp4_relu2.cu)
constexpr int32_t kTileN = 64;
constexpr int32_t kTileK = 16;
constexpr int32_t kGroupK = 32;
constexpr int32_t kTileWords = (kTileN * kTileK) / 8;  // 128 int32 words = 512 B
constexpr int32_t kUpNTiles = kInter / kTileN;         // 64
constexpr int32_t kUpKTiles = kLatentH / kTileK;       // 48
constexpr int32_t kUpKGroups = kLatentH / kGroupK;     // 24
constexpr int64_t kUpExpertWords =
    static_cast<int64_t>(kUpKTiles) * kUpNTiles * kTileWords;  // 393,216
constexpr int32_t kDownNTiles = kLatentH / kTileN;     // 12
constexpr int32_t kDownKTiles = kInter / kTileK;       // 256
constexpr int32_t kDownKGroups = kInter / kGroupK;     // 128
constexpr int64_t kDownExpertWords =
    static_cast<int64_t>(kDownKTiles) * kDownNTiles * kTileWords;  // 393,216

// Phase 0 decomposition:
//   - v1 (3 CTAs/SM = 564 CTAs): 256 Router + 288 fc1_latent = 544 CTAs; shared_up in Phase 1
//   - v2 (4 CTAs/SM = 752 CTAs): 256 Router + 192 fc1_latent (zero split-K!) + 192 shared_up
//     = 640 <= 752 CTAs concurrently in Wave 0; 640 FC1 tasks in 1 single wave; in-register
//     fc2_norm + 384 fc2_latent + 192 shared_down = 576 <= 752 CTAs concurrently in Phase 3B!
constexpr int32_t kV2CtasPerSm = 4;
constexpr size_t kV2SmemCapBytes = 16384;                // 16 KiB hard cap for 4 CTAs/SM on GB202
constexpr int32_t kRouterNBlocks = kExperts / 16;        // 32
constexpr int32_t kRouterKSplits = 4;
constexpr int32_t kRouterTasksMid = kRouterNBlocks * kRouterKSplits;  // 128
constexpr int32_t kRouterTasksSmall = 256;               // 2 experts/CTA, zero split-K!
constexpr int32_t kFc1N32Blocks = kLatentH / 32;         // 24
constexpr int32_t kFc1KSplits = 12;
constexpr int32_t kFc1Tasks = kFc1N32Blocks * kFc1KSplits;  // 288 (v1)
constexpr int32_t kFc1TasksV2 = 192;                     // 192 zero-split-K (4 rows/CTA) or 48 N16 x 4 splits (v2)
constexpr int32_t kFc2N8Blocks = kModelH / 8;            // 384
constexpr int32_t kShUpTasks = kModelH / 16;             // 192 (16 rows/CTA for fused shared_up)
constexpr int32_t kShDownTasks = kModelH / 16;           // 192 (16 rows/CTA for concurrent Phase 3B shared_down)
constexpr int32_t kPhase3bSlotBase = 128;                // splitk_cnt[128..319], disjoint from Phase 0 [0..55]

inline bool shortcut_v2_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("QUASAR_PERSISTENT_SHORTCUT_V2");
        if (!env || env[0] == '\0') {
            cached = 0;
        } else {
            cached = (env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N') ? 1 : 0;
        }
    }
    return cached != 0;
}

template <typename KernelFn>
inline int32_t query_persistent_ctas_v2(
        KernelFn kernel_fn, int32_t threads, size_t smem_bytes, int32_t dev) {
    int32_t bpsm = 0;
    int32_t sms = 0;
    cudaError_t const e1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bpsm, kernel_fn, threads, smem_bytes);
    cudaError_t const e2 = cudaDeviceGetAttribute(
        &sms, cudaDevAttrMultiProcessorCount, dev);
    if (e1 != cudaSuccess || e2 != cudaSuccess || bpsm < 1 || sms < 1) {
        (void)cudaGetLastError();
        return 0;
    }
    int32_t const eff_bpsm = std::min<int32_t>(kV2CtasPerSm, bpsm);
    return sms * eff_bpsm;
}

// ============================================================================
// L2-Pinned Contiguous Work Scratch (~3.79 MiB << 32 MiB L2 persist window)
// ============================================================================
struct alignas(256) ShortcutWorkScratch {
    RouteTable route_tbl;
    float router_partials[kRouterNBlocks * kRouterKSplits * kMaxM * 16];
    float router_logits[kMaxM * kExperts];
    int32_t topk_ids[kMaxM * kTopK];
    float topk_weights[kMaxM * kTopK];
    float fc1_lat_partials[kFc1N32Blocks * kFc1KSplits * kMaxM * 32];
    alignas(256) float fc1_lat_vals[kMaxM * kLatentH];
    uint8_t x_q[kMaxM * kLatentH];
    uint8_t x_sf[kMaxM * kUpKGroups];
    alignas(256) uint8_t act_q[kMaxRoutes * kInter];
    alignas(256) uint8_t act_sf[kMaxRoutes * kDownKGroups];
    alignas(256) float fc2_partials[kMaxRoutes * 4 * kLatentH];
    alignas(256) float y_pre[kMaxM * kLatentH];
    alignas(128) float tile_ss[kMaxM * kDownNTiles];
    alignas(128) float inv_rms[kMaxM];
    alignas(256) bf16 y_normed[kMaxM * kLatentH];
    alignas(256) bf16 shared_mid[kMaxM * kModelH];
    alignas(256) bf16 routed_out_buf[kMaxM * kModelH];
    alignas(256) bf16 shared_out_buf[kMaxM * kModelH];
};

// ============================================================================
// Unioned Per-CTA Shared Memory (Strictly <= 16,384 B for 4 CTAs/SM on GB202)
// ============================================================================
struct alignas(16) ShortcutSmem {
    struct {
        int32_t epoch_tag;
        int32_t task_idx;
        int32_t flag;
        int32_t num_groups;
        int32_t rt[kChunkCap];
    } ctrl;

    union {
        float router_red[kPersistentWarps][kMaxM][16];    // 4,096 B
        float fc1_lat_red[kPersistentWarps][kMaxM][32];   // 8,192 B
        RouteGroupSmem route;                             // 5,408 B
        float moe_red[kPersistentWarps][kChunkCap][kTileN + 4];  // 8,704 B
        struct {
            float fc2_lat_red[kPersistentWarps][kMaxM][8];       // 2,048 B
            float routed_out[kMaxM][8];                          //   512 B (for v1 fused shared_down)
            float inv_rms[kMaxM];                                //    64 B
            float tile_ss_w[kPersistentWarps];                   //    16 B
        } epilogue;
    } stage;
};
static_assert(sizeof(ShortcutSmem) <= kV2SmemCapBytes,
              "ShortcutSmem exceeds GB202 4-CTA/SM 16 KiB SMEM limit");
static_assert(sizeof(ShortcutSmem) <= kPersistentSmemCapBytes,
              "ShortcutSmem exceeds GB202 3-CTA/SM 32 KiB SMEM limit");

// ============================================================================
// SM120 Native Hardware W4A8 (`mxf8f6f4`) & MXFP8 Math Helpers
// ============================================================================
template <int kBidA, int kBidB>
__device__ __forceinline__ void mma_mxf8f6f4_e2m1_e4m3(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint16_t bidA = static_cast<uint16_t>(kBidA);
    constexpr uint16_t bidB = static_cast<uint16_t>(kBidB);
    constexpr uint16_t tid0 = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tid0),
          "r"(sfb), "h"(bidB), "h"(tid0));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

template <int kW>
__device__ __forceinline__ void mma_w_slice_fp8_1x(
        float (&acc)[4][4],
        uint32_t q0w,
        uint32_t q1w,
        uint32_t sfa,
        uint32_t b0,
        uint32_t b1,
        uint32_t sfb) {
    uint32_t const a0 = ((q0w << 2) & 0x003C003Cu) | ((q0w << 6) & 0x3C003C00u);
    uint32_t const a1 = ((q0w >> 6) & 0x003C003Cu) | ((q0w >> 2) & 0x3C003C00u);
    uint32_t const a2 = ((q1w << 2) & 0x003C003Cu) | ((q1w << 6) & 0x3C003C00u);
    uint32_t const a3 = ((q1w >> 6) & 0x003C003Cu) | ((q1w >> 2) & 0x3C003C00u);
    constexpr int kBidA = kW & 1;
    mma_mxf8f6f4_e2m1_e4m3<kBidA, 0>(acc[kW], a0, a1, a2, a3, b0, b1, sfa, sfb);
}

__device__ __forceinline__ void mma_mxfp4_fp8_group_1x(
        float (&acc)[4][4],
        uint4 const& q0,
        uint4 const& q1,
        uint2 const& sv,
        int t,
        uint32_t b0,
        uint32_t b1,
        uint32_t sfb) {
    uint32_t const sfa_01 = (t & 1) ? (sv.x >> 16) : sv.x;
    uint32_t const sfa_23 = (t & 1) ? (sv.y >> 16) : sv.y;
    mma_w_slice_fp8_1x<0>(acc, q0.x, q1.x, sfa_01, b0, b1, sfb);
    mma_w_slice_fp8_1x<1>(acc, q0.y, q1.y, sfa_01, b0, b1, sfb);
    mma_w_slice_fp8_1x<2>(acc, q0.z, q1.z, sfa_23, b0, b1, sfb);
    mma_w_slice_fp8_1x<3>(acc, q0.w, q1.w, sfa_23, b0, b1, sfb);
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ void compute_ue8m0_e4m3_scale(
        float amax, uint8_t& sf_u8, float& inv_scale) {
    bool const nonzero = (amax > 1e-30f);
    float const ratio = (nonzero ? amax : 1.0f) * (1.0f / 448.0f);
    uint32_t const bits = __float_as_uint(ratio);
    uint32_t exp_u = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
    exp_u = (exp_u < 1u) ? 1u : ((exp_u > 253u) ? 253u : exp_u);
    sf_u8 = static_cast<uint8_t>(nonzero ? exp_u : 127u);
    inv_scale = nonzero ? __uint_as_float((254u - exp_u) << 23) : 0.0f;
}

__device__ __forceinline__ float clamped_relu2_f32(
        float val, float clamp_limit, float inv_clamp_limit) {
    float const pos = fmaxf(val, 0.0f);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(pos * inv_clamp_limit));
    float const x = (clamp_limit > 0.0f) ? (clamp_limit * t) : pos;
    return x * x;
}

__device__ __forceinline__ uint32_t key_to_ordered_u32(float key) {
    uint32_t u = __float_as_uint(key);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        u = 0x7f800000u;  // NaN -> +inf (exact route_mistral5 parity)
    }
    int32_t const bits = static_cast<int32_t>(u);
    int32_t const ordered = (bits < 0) ? (bits ^ 0x7fffffff) : bits;
    return static_cast<uint32_t>(ordered) ^ 0x80000000u;
}

__device__ __forceinline__ float decode_ue8m0_safe(uint8_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    if (__builtin_expect(u == 0u, 0)) {
        bits = 0x00800000u;
    } else if (__builtin_expect(u == 255u, 0)) {
        bits = 0x7fc00000u;
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue8m0_fma(float dot, uint8_t u, float acc) {
    float const sc = decode_ue8m0_safe(u);
    if (__builtin_expect(u == 0u, 0)) dot *= 0.5f;
    return fmaf(dot, sc, acc);
}

// Hoisted FP8->FP32 unpack for 32 elements (1 MXFP8 K32 block): unpacks ONCE and reuses across M tokens!
__device__ __forceinline__ void unpack_e4m3x32_to_f32(
        u32x8 const& wb, float (&wf_lo)[16], float (&wf_hi)[16]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t h0, h1;
        e4m3x4_to_f16x4(wb.v[j], h0, h1);
        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
        wf_lo[2 * j] = f0.x;     wf_hi[2 * j] = f0.y;
        wf_lo[2 * j + 1] = f1.x; wf_hi[2 * j + 1] = f1.y;
    }
}

template <bool kCoherentX>
__device__ __forceinline__ float dot32_f32w_bf16x(
        float const (&wf_lo)[16], float const (&wf_hi)[16], bf16 const* __restrict__ xp) {
    u32x8 const xlo = kCoherentX ? ld_global_coherent_v8(xp) : ld_global_nc_v8(xp);
    u32x8 const xhi = kCoherentX ? ld_global_coherent_v8(xp + 16) : ld_global_nc_v8(xp + 16);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dot = fmaf(wf_lo[j], low_bf16(xlo.v[j]), dot);
        dot = fmaf(wf_hi[j], high_bf16(xlo.v[j]), dot);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dot = fmaf(wf_lo[8 + j], low_bf16(xhi.v[j]), dot);
        dot = fmaf(wf_hi[8 + j], high_bf16(xhi.v[j]), dot);
    }
    return dot;
}

__device__ __forceinline__ void bf16_mma_chunk64_2mt(
        float (&acc)[2][4],
        u32x8 const& wa,
        u32x8 const& wb,
        uint8_t const* x_base,
        int64_t x_row_bytes,
        int64_t k_off_bytes,
        int32_t group,
        int32_t M) {
#pragma unroll
    for (int32_t mt = 0; mt < 2; ++mt) {
        if (mt * 8 < M) {
            int32_t const tok = min(mt * 8 + group, M - 1);
            u32x8 const xs = ld_global_coherent_v8(
                x_base + static_cast<int64_t>(tok) * x_row_bytes + k_off_bytes);
            float a0 = acc[mt][0], a1 = acc[mt][1], a2 = acc[mt][2], a3 = acc[mt][3];
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                bf16_mma_m16n8k16(a0, a1, a2, a3,
                                  wa.v[2 * s], wb.v[2 * s], wa.v[2 * s + 1], wb.v[2 * s + 1],
                                  xs.v[2 * s], xs.v[2 * s + 1]);
            }
            acc[mt][0] = a0; acc[mt][1] = a1; acc[mt][2] = a2; acc[mt][3] = a3;
        }
    }
}

__device__ __forceinline__ void bf16_mma_chunk64_half_2mt(
        float (&acc)[2][4],
        u32x8 const& wa,
        uint8_t const* x_base,
        int64_t x_row_bytes,
        int64_t k_off_bytes,
        int32_t group,
        int32_t M) {
#pragma unroll
    for (int32_t mt = 0; mt < 2; ++mt) {
        if (mt * 8 < M) {
            int32_t const tok = min(mt * 8 + group, M - 1);
            u32x8 const xs = ld_global_coherent_v8(
                x_base + static_cast<int64_t>(tok) * x_row_bytes + k_off_bytes);
            float a0 = acc[mt][0], a1 = acc[mt][1], a2 = acc[mt][2], a3 = acc[mt][3];
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                bf16_mma_m16n8k16_half(a0, a1, a2, a3,
                                       wa.v[2 * s], wa.v[2 * s + 1],
                                       xs.v[2 * s], xs.v[2 * s + 1]);
            }
            acc[mt][0] = a0; acc[mt][1] = a1; acc[mt][2] = a2; acc[mt][3] = a3;
        }
    }
}

// Parallel 4-warp Top-10 over finalized L2 router_logits[M, 512] (exact route_mistral5 parity).
__device__ __forceinline__ void shortcut_topk10_parallel(
        float const* __restrict__ router_logits,
        void const* __restrict__ correction_bias,
        bool has_bias,
        bool bias_is_bf16,
        bool bias_on_logits,
        bool renormalize,
        float routed_scale,
        int32_t* __restrict__ topk_ids,
        float* __restrict__ topk_weights,
        int32_t M) {
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;

    float b_reg[16];
    if (has_bias) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int32_t const col = c * 128 + lane * 4;
            if (bias_is_bf16) {
                uint2 const raw = *reinterpret_cast<uint2 const*>(
                    reinterpret_cast<bf16 const*>(correction_bias) + col);
                __nv_bfloat162 const* p = reinterpret_cast<__nv_bfloat162 const*>(&raw);
                float2 const f0 = __bfloat1622float2(p[0]);
                float2 const f1 = __bfloat1622float2(p[1]);
                b_reg[c * 4 + 0] = f0.x;
                b_reg[c * 4 + 1] = f0.y;
                b_reg[c * 4 + 2] = f1.x;
                b_reg[c * 4 + 3] = f1.y;
            } else {
                float4 const v = ld_nc_v4_f32(reinterpret_cast<float const*>(correction_bias) + col);
                b_reg[c * 4 + 0] = v.x;
                b_reg[c * 4 + 1] = v.y;
                b_reg[c * 4 + 2] = v.z;
                b_reg[c * 4 + 3] = v.w;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) b_reg[i] = 0.0f;
    }

    for (int32_t row = warp; row < M; row += kPersistentWarps) {
        float const* row_lg = router_logits + static_cast<int64_t>(row) * kExperts;
        uint32_t key_u[16];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int32_t const col = c * 128 + lane * 4;
            float4 const v = ld_cg_v4_f32(row_lg + col);
            float const lg[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float const base = bias_on_logits ? lg[j] : exact_sigmoid(lg[j]);
                key_u[c * 4 + j] = key_to_ordered_u32(base + b_reg[c * 4 + j]);
            }
        }

        uint32_t best_u = key_u[0];
        int32_t best_i = 0;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (key_u[i] > best_u) {
                best_u = key_u[i];
                best_i = i;
            }
        }

        int32_t my_id = 0;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            int32_t const best_col = (best_i >> 2) * 128 + lane * 4 + (best_i & 3);
            uint32_t hi = best_u;
            uint32_t lo = (best_u != 0u) ? static_cast<uint32_t>(511 - best_col) : 0u;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t const o_hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
                uint32_t const o_lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
                if (o_hi > hi || (o_hi == hi && o_lo > lo)) {
                    hi = o_hi;
                    lo = o_lo;
                }
            }
            int32_t const win_id = 511 - static_cast<int32_t>(lo);
            if (lane == k) my_id = win_id;

            if (k + 1 < kTopK && best_u == hi && best_col == win_id) {
                key_u[best_i] = 0u;
                uint32_t nb_u = key_u[0];
                int32_t nb_i = 0;
#pragma unroll
                for (int i = 1; i < 16; ++i) {
                    if (key_u[i] > nb_u) {
                        nb_u = key_u[i];
                        nb_i = i;
                    }
                }
                best_u = nb_u;
                best_i = nb_i;
            }
        }

        float w = 0.0f;
        if (lane < kTopK) {
            w = exact_sigmoid(ld_cg_f32(row_lg + my_id));
        }
        if (renormalize) {
            float sum_w = w;
            sum_w += __shfl_xor_sync(0xFFFFFFFFu, sum_w, 8);
            sum_w += __shfl_xor_sync(0xFFFFFFFFu, sum_w, 4);
            sum_w += __shfl_xor_sync(0xFFFFFFFFu, sum_w, 2);
            sum_w += __shfl_xor_sync(0xFFFFFFFFu, sum_w, 1);
            if (lane < kTopK) {
                w = div_rn_f32(w, sum_w + 1e-20f);
            }
        }
        if (lane < kTopK) {
            topk_ids[row * kTopK + lane] = my_id;
            topk_weights[row * kTopK + lane] = w * routed_scale;
        }
    }
    __syncthreads();
}

// ============================================================================
// Fused Dense Shared Expert Helpers (NemoChonk-Nano: 3072 -> 3072 ClampedReLU^2 -> 3072)
// ============================================================================
// Computes 16 rows of shared_up (`shared_x [M, 3072] @ sh_up_w [3072, 3072]^T`) + clamped_relu2.
// 4 warps/CTA = 4 rows/warp (2 low-register passes of 2 rows, supports both BF16 & MXFP8!).
template <bool kSmallM>
__device__ __forceinline__ void shortcut_shared_up_task(
        bf16 const* __restrict__ shared_x,
        void const* __restrict__ sh_up_w,
        uint8_t const* __restrict__ sh_up_s,
        bf16* __restrict__ shared_mid,
        int32_t sh_t,
        int32_t M,
        float shared_clamp_limit,
        float inv_shared_clamp_limit) {
    constexpr int32_t kMCap = kSmallM ? kSmallMThreshold : kMaxM;
    int32_t const warp = static_cast<int32_t>(threadIdx.x) >> 5;
    int32_t const lane = static_cast<int32_t>(threadIdx.x) & 31;
    int32_t const row_base = sh_t * 16 + warp * 4;
    bool const is_mxfp8 = (sh_up_s != nullptr);

#pragma unroll
    for (int32_t r_pass = 0; r_pass < 2; ++r_pass) {
        int32_t const r0 = row_base + r_pass * 2;
        int32_t const r1 = r0 + 1;
        float acc0[kMCap];
        float acc1[kMCap];
#pragma unroll
        for (int32_t m = 0; m < kMCap; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        if (!is_mxfp8) {
            bf16 const* w_bf = reinterpret_cast<bf16 const*>(sh_up_w);
            for (int32_t col = lane * 16; col < kModelH; col += 512) {
                u32x8 const wv0 = ld_global_evict_v8(w_bf + static_cast<int64_t>(r0) * kModelH + col);
                u32x8 const wv1 = ld_global_evict_v8(w_bf + static_cast<int64_t>(r1) * kModelH + col);
                float w0_lo[8], w0_hi[8], w1_lo[8], w1_hi[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w0_lo[i] = low_bf16(wv0.v[i]); w0_hi[i] = high_bf16(wv0.v[i]);
                    w1_lo[i] = low_bf16(wv1.v[i]); w1_hi[i] = high_bf16(wv1.v[i]);
                }
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    u32x8 const xv = ld_global_nc_v8(shared_x + static_cast<int64_t>(m) * kModelH + col);
                    float s0 = acc0[m], s1 = acc1[m];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float const x0 = low_bf16(xv.v[i]);
                        float const x1 = high_bf16(xv.v[i]);
                        s0 = fmaf(w0_lo[i], x0, s0);
                        s0 = fmaf(w0_hi[i], x1, s0);
                        s1 = fmaf(w1_lo[i], x0, s1);
                        s1 = fmaf(w1_hi[i], x1, s1);
                    }
                    acc0[m] = s0;
                    acc1[m] = s1;
                }
            }
        } else {
            uint8_t const* w_u8 = reinterpret_cast<uint8_t const*>(sh_up_w);
            constexpr int32_t kModelBlocks = kModelH / 32;  // 96 = 3 * 32
            for (int32_t blk_base = 0; blk_base < kModelBlocks; blk_base += 32) {
                int32_t const blk = blk_base + lane;
                u32x8 const wb0 = ld_global_evict_v8(
                    w_u8 + static_cast<int64_t>(r0) * kModelH + static_cast<int64_t>(blk) * 32);
                uint8_t const sc0 = ld_u8_nc(sh_up_s + static_cast<int64_t>(r0) * kModelBlocks + blk);
                float w0_lo[16], w0_hi[16];
                unpack_e4m3x32_to_f32(wb0, w0_lo, w0_hi);
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const d0 = dot32_f32w_bf16x<false>(
                        w0_lo, w0_hi, shared_x + static_cast<int64_t>(m) * kModelH + blk * 32);
                    acc0[m] = ue8m0_fma(d0, sc0, acc0[m]);
                }

                u32x8 const wb1 = ld_global_evict_v8(
                    w_u8 + static_cast<int64_t>(r1) * kModelH + static_cast<int64_t>(blk) * 32);
                uint8_t const sc1 = ld_u8_nc(sh_up_s + static_cast<int64_t>(r1) * kModelBlocks + blk);
                float w1_lo[16], w1_hi[16];
                unpack_e4m3x32_to_f32(wb1, w1_lo, w1_hi);
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const d1 = dot32_f32w_bf16x<false>(
                        w1_lo, w1_hi, shared_x + static_cast<int64_t>(m) * kModelH + blk * 32);
                    acc1[m] = ue8m0_fma(d1, sc1, acc1[m]);
                }
            }
        }

#pragma unroll
        for (int32_t m = 0; m < kMCap; ++m) {
            if (m >= M) break;
            float const sum0 = warp_reduce_sum_f32(acc0[m]);
            float const sum1 = warp_reduce_sum_f32(acc1[m]);
            if (lane == 0) {
                float const c0 = clamped_relu2_f32(bf16_round(sum0), shared_clamp_limit, inv_shared_clamp_limit);
                float const c1 = clamped_relu2_f32(bf16_round(sum1), shared_clamp_limit, inv_shared_clamp_limit);
                shared_mid[static_cast<int64_t>(m) * kModelH + r0] = __float2bfloat16_rn(c0);
                shared_mid[static_cast<int64_t>(m) * kModelH + r1] = __float2bfloat16_rn(c1);
            }
        }
    }
}

// Computes 8 rows of shared_down (`shared_mid [M, 3072] @ sh_dn_w [3072, 3072]^T`) and fuses
// directly with routed_out[m][0..7] (+ optional residual) into out[m, row_base..+7]!
template <bool kSmallM>
__device__ __forceinline__ void shortcut_shared_down_and_store(
        bf16 const* __restrict__ shared_mid,
        void const* __restrict__ sh_dn_w,
        uint8_t const* __restrict__ sh_dn_s,
        float const (&routed_smem)[kMaxM][8],
        bf16 const* __restrict__ residual,
        bf16* __restrict__ out,
        int32_t row_base,
        int32_t M) {
    constexpr int32_t kMCap = kSmallM ? kSmallMThreshold : kMaxM;
    int32_t const warp = static_cast<int32_t>(threadIdx.x) >> 5;
    int32_t const lane = static_cast<int32_t>(threadIdx.x) & 31;
    bool const is_mxfp8 = (sh_dn_s != nullptr);

#pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
        int32_t const local_r = warp * 2 + pass;  // 0..7
        int32_t const row = row_base + local_r;
        float acc[kMCap];
#pragma unroll
        for (int32_t m = 0; m < kMCap; ++m) acc[m] = 0.0f;

        if (!is_mxfp8) {
            bf16 const* w_bf = reinterpret_cast<bf16 const*>(sh_dn_w) + static_cast<int64_t>(row) * kModelH;
            for (int32_t col = lane * 16; col < kModelH; col += 512) {
                u32x8 const wv = ld_global_evict_v8(w_bf + col);
                float wf_lo[8], wf_hi[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    wf_lo[i] = low_bf16(wv.v[i]);
                    wf_hi[i] = high_bf16(wv.v[i]);
                }
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    u32x8 const xv = ld_global_coherent_v8(shared_mid + static_cast<int64_t>(m) * kModelH + col);
                    float s = acc[m];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s = fmaf(wf_lo[i], low_bf16(xv.v[i]), s);
                        s = fmaf(wf_hi[i], high_bf16(xv.v[i]), s);
                    }
                    acc[m] = s;
                }
            }
        } else {
            uint8_t const* w_u8 = reinterpret_cast<uint8_t const*>(sh_dn_w) + static_cast<int64_t>(row) * kModelH;
            constexpr int32_t kModelBlocks = kModelH / 32;  // 96
            for (int32_t blk_base = 0; blk_base < kModelBlocks; blk_base += 32) {
                int32_t const blk = blk_base + lane;
                u32x8 const wb = ld_global_evict_v8(w_u8 + static_cast<int64_t>(blk) * 32);
                uint8_t const sc = ld_u8_nc(sh_dn_s + static_cast<int64_t>(row) * kModelBlocks + blk);
                float wf_lo[16], wf_hi[16];
                unpack_e4m3x32_to_f32(wb, wf_lo, wf_hi);
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const d = dot32_f32w_bf16x<true>(
                        wf_lo, wf_hi, shared_mid + static_cast<int64_t>(m) * kModelH + blk * 32);
                    acc[m] = ue8m0_fma(d, sc, acc[m]);
                }
            }
        }

#pragma unroll
        for (int32_t m = 0; m < kMCap; ++m) {
            if (m >= M) break;
            float const sh_val = warp_reduce_sum_f32(acc[m]);
            if (lane == 0) {
                int64_t const out_idx = static_cast<int64_t>(m) * kModelH + row;
                float val = bf16_round(routed_smem[m][local_r]) + bf16_round(sh_val);
                if (residual != nullptr) {
                    val = bf16_round(val) + __bfloat162float(residual[out_idx]);
                }
                out[out_idx] = __float2bfloat16_rn(val);
            }
        }
    }
}

// ============================================================================
// Single-Launch GB202 Persistent Shortcut MoE Megakernel (`3 CTAs/SM x 128 thr`)
// ============================================================================
template <bool kFc1Mxfp8, bool kFc2Mxfp8, bool kSmallM, bool kFuseShared>
__global__ void __launch_bounds__(kPersistentThreads, kPersistentCtasPerSm)
qf_persistent_shortcut_moe_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ gate_w,
        void const* __restrict__ correction_bias,
        void const* __restrict__ fc1_lat_w,
        uint8_t const* __restrict__ fc1_lat_s,
        uint32_t const* __restrict__ w1,
        uint8_t const* __restrict__ w1_s,
        uint32_t const* __restrict__ w2,
        uint8_t const* __restrict__ w2_s,
        bf16 const* __restrict__ fc2_norm_w,
        void const* __restrict__ fc2_lat_w,
        uint8_t const* __restrict__ fc2_lat_s,
        bf16 const* __restrict__ shared_x,
        void const* __restrict__ sh_up_w,
        uint8_t const* __restrict__ sh_up_s,
        void const* __restrict__ sh_dn_w,
        uint8_t const* __restrict__ sh_dn_s,
        bf16 const* __restrict__ residual,
        bf16* __restrict__ out,
        PersistentSyncHeader* __restrict__ hdr,
        ShortcutWorkScratch* __restrict__ ws,
        int32_t M,
        float clamp_limit,
        float inv_clamp_limit,
        float shared_clamp_limit,
        float inv_shared_clamp_limit,
        float fc2_norm_eps,
        float routed_scale,
        bool has_bias,
        bool bias_is_bf16,
        bool bias_on_logits,
        bool renormalize,
        bool use_pdl) {
    __shared__ ShortcutSmem smem;

    int32_t const cta = static_cast<int32_t>(blockIdx.x);
    int32_t const num_ctas = static_cast<int32_t>(gridDim.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const group = lane >> 2;
    int32_t const quad = lane & 3;

    // Entry: PDL wait + monotonic self-resetting epoch latch
    pdl_wait(use_pdl);
    int32_t const s_tag = entry_latch_epoch(hdr, num_ctas, smem.ctrl.epoch_tag);

    // ========================================================================
    // PHASE 0: Cooperative Parallel Router GEMV || fc1_latent_proj (+ inline MXFP8 quant)
    //   - kSmallM (M=1..4): 256 zero-split-K Router + 288 fc1_latent = 544 <= 564 CTAs (Wave 0!)
    //   - !kSmallM (M=5..16): 128 MMA Router + 288 fc1_latent = 416 <= 564 CTAs (Wave 0!)
    // ========================================================================
    constexpr int32_t kRouterTasks = kSmallM ? kRouterTasksSmall : kRouterTasksMid;
    constexpr int32_t kPhase0Tasks = kRouterTasks + kFc1Tasks;

    uint8_t const* const x_bytes = reinterpret_cast<uint8_t const*>(x);
    constexpr int64_t kModelRowBytes = static_cast<int64_t>(kModelH) * 2;

    for (int32_t task = cta; task < kPhase0Tasks; task += num_ctas) {
        if (task < kRouterTasks) {
            if constexpr (kSmallM) {
                // Zero-split-K 256-CTA Router (2 experts/CTA, K=3072 = 2048 + 1024 v8 loads)
                int32_t const e_base = task * 2;
                float acc[2][kSmallMThreshold];
#pragma unroll
                for (int er = 0; er < 2; ++er) {
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) acc[er][m] = 0.0f;
                }

                // Chunk 0: cols 0..2047 (all 128 threads x 16 BF16 = 2048 exact)
                {
                    int32_t const col0 = tid * 16;
                    u32x8 x0[kSmallMThreshold];
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        x0[m] = (m < M) ? ld_global_nc_v8(x + static_cast<int64_t>(m) * kModelH + col0)
                                        : zero_u32x8();
                    }
#pragma unroll
                    for (int er = 0; er < 2; ++er) {
                        u32x8 const w0 = ld_global_evict_v8(
                            gate_w + static_cast<int64_t>(e_base + er) * kModelH + col0);
                        float wf_lo[8], wf_hi[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            wf_lo[i] = low_bf16(w0.v[i]);
                            wf_hi[i] = high_bf16(w0.v[i]);
                        }
#pragma unroll
                        for (int m = 0; m < kSmallMThreshold; ++m) {
                            if (m >= M) break;
                            float s = acc[er][m];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                s = fmaf(wf_lo[i], low_bf16(x0[m].v[i]), s);
                                s = fmaf(wf_hi[i], high_bf16(x0[m].v[i]), s);
                            }
                            acc[er][m] = s;
                        }
                    }
                }

                // Chunk 1: cols 2048..3071 (warps 0..1: 64 threads x 16 BF16 = 1024 exact)
                if (tid < 64) {
                    int32_t const col1 = 2048 + tid * 16;
                    u32x8 x1[kSmallMThreshold];
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        x1[m] = (m < M) ? ld_global_nc_v8(x + static_cast<int64_t>(m) * kModelH + col1)
                                        : zero_u32x8();
                    }
#pragma unroll
                    for (int er = 0; er < 2; ++er) {
                        u32x8 const w1v = ld_global_evict_v8(
                            gate_w + static_cast<int64_t>(e_base + er) * kModelH + col1);
                        float wf_lo[8], wf_hi[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            wf_lo[i] = low_bf16(w1v.v[i]);
                            wf_hi[i] = high_bf16(w1v.v[i]);
                        }
#pragma unroll
                        for (int m = 0; m < kSmallMThreshold; ++m) {
                            if (m >= M) break;
                            float s = acc[er][m];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                s = fmaf(wf_lo[i], low_bf16(x1[m].v[i]), s);
                                s = fmaf(wf_hi[i], high_bf16(x1[m].v[i]), s);
                            }
                            acc[er][m] = s;
                        }
                    }
                }

#pragma unroll
                for (int er = 0; er < 2; ++er) {
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        if (m >= M) break;
                        float const v = warp_reduce_sum_f32(acc[er][m]);
                        if (lane == 0) smem.stage.router_red[warp][m][er] = v;
                    }
                }
                __syncthreads();

                if (tid < M * 2) {
                    int32_t const m = tid >> 1;
                    int32_t const er = tid & 1;
                    float const sum =
                        smem.stage.router_red[0][m][er] + smem.stage.router_red[1][m][er] +
                        smem.stage.router_red[2][m][er] + smem.stage.router_red[3][m][er];
                    // Exact BF16 router-logit parity with qf_pdl_bf16_gemv + route_mistral5_sm120!
                    ws->router_logits[m * kExperts + e_base + er] = bf16_round(sum);
                }

                bool const last_n = producer_barrier_arrive(
                    &hdr->phase_cnt[0].val, nullptr, kRouterTasksSmall, s_tag);
                if (tid == 0) smem.ctrl.flag = last_n ? 1 : 0;
                __syncthreads();

                if (smem.ctrl.flag) {
                    shortcut_topk10_parallel(
                        ws->router_logits, correction_bias, has_bias, bias_is_bf16,
                        bias_on_logits, renormalize, routed_scale,
                        ws->topk_ids, ws->topk_weights, M);

                    build_route_table(
                        ws->topk_ids, ws->topk_weights, &ws->route_tbl, smem.stage.route,
                        M, kTopK, kExperts);

                    fence_acq_rel_gpu();
                    __syncthreads();
                    if (tid == 0) {
                        st_relaxed_gpu_s32(&hdr->dag_cursor[0].val, 0);
                        st_relaxed_gpu_s32(&hdr->dag_cursor[1].val, 0);
                        st_release_gpu_s32(&hdr->phase_sense[0].val, s_tag);
                    }
                    __syncthreads();
                }
            } else {
                // M = 5..16: BF16 m16n8k16 TC Router
                int32_t const n_blk = task >> 2;
                int32_t const k_sp = task & 3;
                int32_t const first_e = n_blk * 16;
                int32_t const row_a = first_e + group;
                int32_t const row_b = row_a + 8;

                uint8_t const* const gw_bytes = reinterpret_cast<uint8_t const*>(gate_w);
                int32_t const chunk_base = k_sp * 12 + warp * 3;  // 3 chunks of 64 BF16/warp

                float acc[2][4] = {};
#pragma unroll
                for (int32_t step = 0; step < 3; ++step) {
                    int64_t const off = static_cast<int64_t>(chunk_base + step) * 128 + quad * 32;
                    u32x8 const wa = ld_global_evict_v8(gw_bytes + static_cast<int64_t>(row_a) * kModelRowBytes + off);
                    u32x8 const wb = ld_global_evict_v8(gw_bytes + static_cast<int64_t>(row_b) * kModelRowBytes + off);
                    bf16_mma_chunk64_2mt(acc, wa, wb, x_bytes, kModelRowBytes, off, group, M);
                }

#pragma unroll
                for (int32_t mt = 0; mt < 2; ++mt) {
                    if (mt * 8 < M) {
                        int32_t const r0 = mt * 8 + quad * 2;
                        int32_t const r1 = r0 + 1;
                        if (r0 < M) {
                            smem.stage.router_red[warp][r0][group] = acc[mt][0];
                            smem.stage.router_red[warp][r0][group + 8] = acc[mt][2];
                        }
                        if (r1 < M) {
                            smem.stage.router_red[warp][r1][group] = acc[mt][1];
                            smem.stage.router_red[warp][r1][group + 8] = acc[mt][3];
                        }
                    }
                }
                __syncthreads();

                float* p_dst = ws->router_partials +
                               static_cast<int64_t>(n_blk * kRouterKSplits + k_sp) * (kMaxM * 16);
                int32_t const total_elems = M * 16;
                for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                    int32_t const m = elem >> 4;
                    int32_t const c = elem & 15;
                    float const sum =
                        smem.stage.router_red[0][m][c] + smem.stage.router_red[1][m][c] +
                        smem.stage.router_red[2][m][c] + smem.stage.router_red[3][m][c];
                    p_dst[m * 16 + c] = sum;
                }

                bool const last_k = producer_barrier_arrive(
                    &hdr->splitk_cnt[n_blk].val, nullptr, kRouterKSplits, s_tag);
                if (tid == 0) smem.ctrl.flag = last_k ? 1 : 0;
                __syncthreads();

                if (smem.ctrl.flag) {
                    float const* p_base = ws->router_partials +
                                          static_cast<int64_t>(n_blk * kRouterKSplits) * (kMaxM * 16);
                    for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                        int32_t const m = elem >> 4;
                        int32_t const c = elem & 15;
                        float sum = 0.0f;
#pragma unroll
                        for (int32_t s = 0; s < kRouterKSplits; ++s) {
                            sum += ld_cg_f32(p_base + s * (kMaxM * 16) + m * 16 + c);
                        }
                        // Exact BF16 router-logit parity fixing M=16 rank-10/11 tie flip (cos 0.993 -> 0.99999+)!
                        ws->router_logits[m * kExperts + first_e + c] = bf16_round(sum);
                    }

                    bool const last_n = producer_barrier_arrive(
                        &hdr->phase_cnt[0].val, nullptr, kRouterNBlocks, s_tag);
                    if (tid == 0) smem.ctrl.flag = last_n ? 1 : 0;
                    __syncthreads();

                    if (smem.ctrl.flag) {
                        shortcut_topk10_parallel(
                            ws->router_logits, correction_bias, has_bias, bias_is_bf16,
                            bias_on_logits, renormalize, routed_scale,
                            ws->topk_ids, ws->topk_weights, M);

                        build_route_table(
                            ws->topk_ids, ws->topk_weights, &ws->route_tbl, smem.stage.route,
                            M, kTopK, kExperts);

                        fence_acq_rel_gpu();
                        __syncthreads();
                        if (tid == 0) {
                            st_relaxed_gpu_s32(&hdr->dag_cursor[0].val, 0);
                            st_relaxed_gpu_s32(&hdr->dag_cursor[1].val, 0);
                            st_release_gpu_s32(&hdr->phase_sense[0].val, s_tag);
                        }
                        __syncthreads();
                    }
                }
            }
        } else {
            // fc1_latent_proj: [M, 3072] @ [768, 3072]^T -> [M, 768] + inline Marlin MXFP8 quant
            int32_t const fc1_task = task - kRouterTasks;
            int32_t const n32_blk = fc1_task / kFc1KSplits;
            int32_t const k_sp = fc1_task % kFc1KSplits;
            int32_t const first_col = n32_blk * 32;
            float* p_dst = ws->fc1_lat_partials +
                           static_cast<int64_t>(n32_blk * kFc1KSplits + k_sp) * (kMaxM * 32);

            if constexpr (!kFc1Mxfp8) {
                if constexpr (kSmallM) {
                    // Zero-SMEM Half-Warp FMA: 8 half-warps x 4 rows = 32 rows, 16 lanes x 16 BF16 = 256 cols!
                    bf16 const* const fw_bf = reinterpret_cast<bf16 const*>(fc1_lat_w);
                    int32_t const hw = tid >> 4;  // 0..7
                    int32_t const l = tid & 15;   // 0..15
                    int32_t const k_col = k_sp * 256 + l * 16;
                    uint32_t const half_mask = 0x0000FFFFu << (lane & 16);

                    u32x8 xv[kSmallMThreshold];
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        xv[m] = (m < M) ? ld_global_nc_v8(x + static_cast<int64_t>(m) * kModelH + k_col)
                                        : zero_u32x8();
                    }

#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int32_t const local_c = hw * 4 + r;
                        int32_t const row = first_col + local_c;
                        u32x8 const wv = ld_global_evict_v8(
                            fw_bf + static_cast<int64_t>(row) * kModelH + k_col);
                        float wf_lo[8], wf_hi[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            wf_lo[i] = low_bf16(wv.v[i]);
                            wf_hi[i] = high_bf16(wv.v[i]);
                        }
#pragma unroll
                        for (int m = 0; m < kSmallMThreshold; ++m) {
                            if (m >= M) break;
                            float s = 0.0f;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                s = fmaf(wf_lo[i], low_bf16(xv[m].v[i]), s);
                                s = fmaf(wf_hi[i], high_bf16(xv[m].v[i]), s);
                            }
                            s += __shfl_xor_sync(half_mask, s, 8);
                            s += __shfl_xor_sync(half_mask, s, 4);
                            s += __shfl_xor_sync(half_mask, s, 2);
                            s += __shfl_xor_sync(half_mask, s, 1);
                            if (l == 0) {
                                p_dst[m * 32 + local_c] = s;
                            }
                        }
                    }
                } else {
                    uint8_t const* const fw_bytes = reinterpret_cast<uint8_t const*>(fc1_lat_w);
                    int32_t const chunk = k_sp * 4 + warp;  // 1 chunk of 64 BF16/warp
                    int64_t const off = static_cast<int64_t>(chunk) * 128 + quad * 32;

#pragma unroll
                    for (int32_t half = 0; half < 2; ++half) {
                        int32_t const row_a = first_col + half * 16 + group;
                        int32_t const row_b = row_a + 8;
                        u32x8 const wa = ld_global_evict_v8(
                            fw_bytes + static_cast<int64_t>(row_a) * kModelRowBytes + off);
                        u32x8 const wb = ld_global_evict_v8(
                            fw_bytes + static_cast<int64_t>(row_b) * kModelRowBytes + off);
                        float acc[2][4] = {};
                        bf16_mma_chunk64_2mt(acc, wa, wb, x_bytes, kModelRowBytes, off, group, M);

#pragma unroll
                        for (int32_t mt = 0; mt < 2; ++mt) {
                            if (mt * 8 < M) {
                                int32_t const r0 = mt * 8 + quad * 2;
                                int32_t const r1 = r0 + 1;
                                if (r0 < M) {
                                    smem.stage.fc1_lat_red[warp][r0][half * 16 + group] = acc[mt][0];
                                    smem.stage.fc1_lat_red[warp][r0][half * 16 + group + 8] = acc[mt][2];
                                }
                                if (r1 < M) {
                                    smem.stage.fc1_lat_red[warp][r1][half * 16 + group] = acc[mt][1];
                                    smem.stage.fc1_lat_red[warp][r1][half * 16 + group + 8] = acc[mt][3];
                                }
                            }
                        }
                    }
                    __syncthreads();

                    int32_t const total_elems = M * 32;
                    for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                        int32_t const m = elem >> 5;
                        int32_t const c = elem & 31;
                        p_dst[m * 32 + c] =
                            smem.stage.fc1_lat_red[0][m][c] + smem.stage.fc1_lat_red[1][m][c] +
                            smem.stage.fc1_lat_red[2][m][c] + smem.stage.fc1_lat_red[3][m][c];
                    }
                }
            } else {
                // Canonical row-major MXFP8 fc1_latent_w [768, 3072] + UE8M0 scale [768, 96]
                // Hoists FP8->FP32 conversion ONCE per weight block across all M tokens!
                uint8_t const* const fw_u8 = reinterpret_cast<uint8_t const*>(fc1_lat_w);
                int32_t const blk_base = k_sp * 8;  // 8 K32-blocks = 256 elements per split
                int32_t const sub_r = lane >> 3;    // 0..3
                int32_t const sub_b = lane & 7;     // 0..7
                int32_t const blk = blk_base + sub_b;

#pragma unroll
                for (int32_t pass = 0; pass < 2; ++pass) {
                    int32_t const local_c = warp * 8 + pass * 4 + sub_r;
                    int32_t const row = first_col + local_c;
                    u32x8 const wb = ld_global_evict_v8(
                        fw_u8 + static_cast<int64_t>(row) * kModelH + static_cast<int64_t>(blk) * 32);
                    uint8_t const sc = ld_u8_nc(
                        fc1_lat_s + static_cast<int64_t>(row) * (kModelH / 32) + blk);

                    float wf_lo[16], wf_hi[16];
                    unpack_e4m3x32_to_f32(wb, wf_lo, wf_hi);
                    for (int32_t m = 0; m < M; ++m) {
                        float const dot = dot32_f32w_bf16x<false>(
                            wf_lo, wf_hi, x + static_cast<int64_t>(m) * kModelH + blk * 32);
                        float v = ue8m0_fma(dot, sc, 0.0f);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                        if (sub_b == 0) {
                            p_dst[m * 32 + local_c] = v;
                        }
                    }
                }
            }

            bool const last_k = producer_barrier_arrive(
                &hdr->splitk_cnt[kRouterNBlocks + n32_blk].val, nullptr, kFc1KSplits, s_tag);
            if (tid == 0) smem.ctrl.flag = last_k ? 1 : 0;
            __syncthreads();

            if (smem.ctrl.flag) {
                float const* p_base = ws->fc1_lat_partials +
                                      static_cast<int64_t>(n32_blk * kFc1KSplits) * (kMaxM * 32);
                int32_t const m_tok = tid >> 2;
                int32_t const lane4 = tid & 3;
                bool const active_tok = (m_tok < M);
                float v[8] = {};
                float amax = 0.0f;
                if (active_tok) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float s_val = 0.0f;
                        int32_t const c = lane4 * 8 + j;
#pragma unroll
                        for (int32_t sp = 0; sp < kFc1KSplits; ++sp) {
                            s_val += ld_cg_f32(p_base + sp * (kMaxM * 32) + m_tok * 32 + c);
                        }
                        float const r_val = bf16_round(s_val);
                        v[j] = r_val;
                        amax = fmaxf(amax, fabsf(r_val));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

                uint8_t sf_u8;
                float inv_scale;
                compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);

                uint16_t const q01 = cvt_f32x2_to_e4m3x2(v[0] * inv_scale, v[1] * inv_scale);
                uint16_t const q23 = cvt_f32x2_to_e4m3x2(v[2] * inv_scale, v[3] * inv_scale);
                uint16_t const q45 = cvt_f32x2_to_e4m3x2(v[4] * inv_scale, v[5] * inv_scale);
                uint16_t const q67 = cvt_f32x2_to_e4m3x2(v[6] * inv_scale, v[7] * inv_scale);

                uint32_t const lo = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
                uint32_t const hi = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);
                uint32_t const peer = __shfl_xor_sync(0xFFFFFFFFu, (lane4 & 1) ? lo : hi, 1);
                uint32_t const src_a = (lane4 & 1) ? peer : lo;
                uint32_t const src_b = (lane4 & 1) ? hi : peer;
                uint32_t const out0 = __byte_perm(src_a, src_b, 0x5140u);
                uint32_t const out1 = __byte_perm(src_a, src_b, 0x7362u);

                if (active_tok) {
                    *reinterpret_cast<uint2*>(
                        ws->x_q + static_cast<int64_t>(m_tok) * kLatentH + n32_blk * 32 + lane4 * 8) =
                        make_uint2(out0, out1);
                    if (lane4 == 0) {
                        ws->x_sf[static_cast<int64_t>(m_tok) * kUpKGroups + n32_blk] = sf_u8;
                    }
                }
                (void)producer_barrier_arrive(
                    &hdr->phase_cnt[1].val, &hdr->phase_sense[1].val, kFc1N32Blocks, s_tag);
            }
        }
        __syncthreads();
    }

    // ========================================================================
    // BARRIER 1 (Producer-Only Monotonic Epoch Wait):
    //   Wait until RouteTable (phase_sense[0]) and x_q/x_sf (phase_sense[1]) are ready!
    // ========================================================================
    consumer_barrier_wait(&hdr->phase_sense[0].val, s_tag);
    consumer_barrier_wait(&hdr->phase_sense[1].val, s_tag);

    if (tid == 0) {
        smem.ctrl.num_groups = ws->route_tbl.num_groups;
    }
    __syncthreads();
    int32_t const num_groups = smem.ctrl.num_groups;

    // ========================================================================
    // PHASE 1: Static Wave-0 + Dynamic Tail Marlin MXFP4 W4A8 FC1 + ClampedReLU^2
    //          + Inline MXFP8 Quant || Optional Fused Shared Expert up_proj + ClampedReLU^2
    // ========================================================================
    int32_t const total_fc1_tasks = num_groups * kUpNTiles;
    int32_t const total_phase1_tasks = total_fc1_tasks + (kFuseShared ? kShUpTasks : 0);

    for (int32_t iter = 0; ; ++iter) {
        int32_t task;
        if (iter == 0) {
            task = cta;  // Static Wave 0: ZERO dag_cursor[0] contention!
        } else {
            if (total_phase1_tasks <= num_ctas) break;
            if (tid == 0) {
                smem.ctrl.task_idx = num_ctas + atom_add_relaxed_gpu_s32(&hdr->dag_cursor[0].val, 1);
            }
            __syncthreads();
            task = smem.ctrl.task_idx;
        }
        if (task >= total_phase1_tasks) break;

        if constexpr (kFuseShared) {
            if (task >= total_fc1_tasks) {
                int32_t const sh_t = task - total_fc1_tasks;
                shortcut_shared_up_task<kSmallM>(
                    shared_x, sh_up_w, sh_up_s, ws->shared_mid, sh_t, M,
                    shared_clamp_limit, inv_shared_clamp_limit);
                (void)producer_barrier_arrive(
                    &hdr->phase_cnt[4].val, &hdr->phase_sense[4].val, kShUpTasks, s_tag);
                continue;
            }
        }

        int32_t const g_idx = task / kUpNTiles;
        int32_t const n_tile = task % kUpNTiles;
        int32_t const expert = ws->route_tbl.g_expert[g_idx];
        int32_t const cnt = ws->route_tbl.g_count[g_idx];
        int32_t const base_slot = g_idx * kChunkCap;

        int32_t const rt0 = (group < cnt) ? ws->route_tbl.g_routes[base_slot + group] : -1;
        int32_t const tok0 = (group < cnt) ? ws->route_tbl.g_toks[base_slot + group] : 0;

        constexpr int32_t kGroupsPerWarp = kUpKGroups / kPersistentWarps;  // 6
        int32_t const kg0 = warp * kGroupsPerWarp;
        int32_t const kt0 = kg0 * 2;

        uint32_t const* w_base =
            w1 + static_cast<int64_t>(expert) * kUpExpertWords +
            (static_cast<int64_t>(kt0) * kUpNTiles + n_tile) * kTileWords + lane * 4;
        uint8_t const* s_base =
            w1_s + (static_cast<int64_t>(expert) * kUpKGroups + kg0) * kInter +
            n_tile * kTileN + group * 8;
        uint8_t const* xq0 = ws->x_q + static_cast<int64_t>(tok0) * kLatentH + kg0 * kGroupK + 4 * quad;
        uint8_t const* xsf0 = ws->x_sf + static_cast<int64_t>(tok0) * kUpKGroups + kg0;

        float acc[4][4] = {};
        uint4 q0_c = ld_global_evict_v4(w_base);
        uint4 q1_c = ld_global_evict_v4(w_base + static_cast<int64_t>(kUpNTiles) * kTileWords);
        uint2 sv_c = ld_global_evict_v2(s_base);
#pragma unroll 1
        for (int32_t kg = 0; kg < kGroupsPerWarp; ++kg) {
            int32_t const kt_a = kg * 2;
            int32_t const kt_b = kt_a + 1;
            uint32_t b0 = 0u, b1 = 0u, sfb = 0x7Fu;
            if (rt0 >= 0) {
                b0 = ld_u32_coherent(xq0 + kg * kGroupK);
                b1 = ld_u32_coherent(xq0 + kg * kGroupK + 16);
                sfb = static_cast<uint32_t>(ld_u8_coherent(xsf0 + kg));
            }
            uint4 q0_n, q1_n;
            uint2 sv_n;
            if (kg + 1 < kGroupsPerWarp) {
                q0_n = ld_global_evict_v4(w_base + static_cast<int64_t>(kt_a + 2) * kUpNTiles * kTileWords);
                q1_n = ld_global_evict_v4(w_base + static_cast<int64_t>(kt_b + 2) * kUpNTiles * kTileWords);
                sv_n = ld_global_evict_v2(s_base + static_cast<int64_t>(kg + 1) * kInter);
            }
            mma_mxfp4_fp8_group_1x(acc, q0_c, q1_c, sv_c, quad, b0, b1, sfb);
            q0_c = q0_n;
            q1_c = q1_n;
            sv_c = sv_n;
        }

#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t const row = 2 * quad + (i & 1);
                int32_t const n = w * 16 + group + (i >= 2 ? 8 : 0);
                if (row < cnt) {
                    smem.stage.moe_red[warp][row][n] = acc[w][i];
                }
            }
        }
        if (tid < cnt) {
            smem.ctrl.rt[tid] = ws->route_tbl.g_routes[base_slot + tid];
        }
        __syncthreads();

        int32_t const hw = tid >> 4;
        int32_t const l = tid & 15;
        int32_t const total_grps = cnt * 2;
        for (int32_t gi = hw; gi < total_grps; gi += 8) {
            int32_t const row = gi >> 1;
            int32_t const grp = gi & 1;
            int32_t const col_a = grp * 32 + ((l & 8) << 1) + (l & 7);
            int32_t const col_b = col_a + 8;
            float const sa = smem.stage.moe_red[0][row][col_a] + smem.stage.moe_red[1][row][col_a] +
                             smem.stage.moe_red[2][row][col_a] + smem.stage.moe_red[3][row][col_a];
            float const sb = smem.stage.moe_red[0][row][col_b] + smem.stage.moe_red[1][row][col_b] +
                             smem.stage.moe_red[2][row][col_b] + smem.stage.moe_red[3][row][col_b];
            float const va = clamped_relu2_f32(sa, clamp_limit, inv_clamp_limit);
            float const vb = clamped_relu2_f32(sb, clamp_limit, inv_clamp_limit);

            float amax = fmaxf(va, vb);
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));

            uint8_t sf_u8;
            float inv_scale;
            compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);
            uint16_t const q16 = cvt_f32x2_to_e4m3x2(va * inv_scale, vb * inv_scale);
            int32_t const rt = smem.ctrl.rt[row];
            *reinterpret_cast<uint16_t*>(
                ws->act_q + static_cast<int64_t>(rt) * kInter + n_tile * kTileN + grp * 32 + l * 2) = q16;
            if (l == 0) {
                ws->act_sf[static_cast<int64_t>(rt) * kDownKGroups + n_tile * 2 + grp] = sf_u8;
            }
        }

        signal_expert_fc1_done(hdr->exp_cnt, hdr->exp_sense, g_idx, kUpNTiles, s_tag);
    }

    // ========================================================================
    // PHASE 2 (ZERO Global Barrier from Phase 1 AND ZERO Barrier 2/3 to Phase 3B!):
    //   - Marlin MXFP4 W4A8 FC2 with Adaptive Split-K (Static Wave-0 + dynamic tail!)
    //   - Per-`n_tile` (0..11) arrival on hdr->tile_cnt[n_tile]:
    //     Last CTA of `n_tile` immediately executes deterministic TopK-Sum for its 64 cols
    //     (12x parallelized, overlapped with FC2 tail!) + partial sum-of-squares tile_ss.
    //     12th arriving `n_tile` finishes RMSNorm `y_pre -> y_normed` and publishes phase_sense[2]!
    // ========================================================================
    int32_t eff_sk = 1;
    if (num_groups > 0) {
        if (num_groups * kDownNTiles * 4 <= num_ctas) {
            eff_sk = 4;
        } else if (num_groups * kDownNTiles * 2 <= num_ctas) {
            eff_sk = 2;
        }
    }
    int32_t const total_fc2_tasks = num_groups * kDownNTiles * eff_sk;
    int32_t const groups_per_cta = kDownKGroups / eff_sk;
    int32_t const groups_per_warp = groups_per_cta / kPersistentWarps;
    int32_t const expected_tile_arrivals = num_groups * eff_sk;

    for (int32_t iter = 0; ; ++iter) {
        int32_t task;
        if (iter == 0) {
            task = cta;  // Static Wave 0: ZERO dag_cursor[1] contention!
        } else {
            if (total_fc2_tasks <= num_ctas) break;
            if (tid == 0) {
                smem.ctrl.task_idx = num_ctas + atom_add_relaxed_gpu_s32(&hdr->dag_cursor[1].val, 1);
            }
            __syncthreads();
            task = smem.ctrl.task_idx;
        }
        if (task >= total_fc2_tasks) break;

        int32_t const per_g = kDownNTiles * eff_sk;
        int32_t const g_idx = task / per_g;
        int32_t const rem = task % per_g;
        int32_t const n_tile = rem / eff_sk;
        int32_t const k_sp = rem % eff_sk;

        wait_expert_fc1_done(hdr->exp_sense, g_idx, s_tag);

        int32_t const expert = ws->route_tbl.g_expert[g_idx];
        int32_t const cnt = ws->route_tbl.g_count[g_idx];
        int32_t const base_slot = g_idx * kChunkCap;
        int32_t const rt0 = (group < cnt) ? ws->route_tbl.g_routes[base_slot + group] : -1;

        int32_t const kg0 = k_sp * groups_per_cta + warp * groups_per_warp;
        int32_t const kt0 = kg0 * 2;

        uint32_t const* w_base =
            w2 + static_cast<int64_t>(expert) * kDownExpertWords +
            (static_cast<int64_t>(kt0) * kDownNTiles + n_tile) * kTileWords + lane * 4;
        uint8_t const* s_base =
            w2_s + (static_cast<int64_t>(expert) * kDownKGroups + kg0) * kLatentH +
            n_tile * kTileN + group * 8;
        uint8_t const* aq0 = ws->act_q + static_cast<int64_t>(rt0 >= 0 ? rt0 : 0) * kInter +
                             kg0 * kGroupK + 4 * quad;

        float acc[4][4] = {};
        uint4 q0_c = ld_global_evict_v4(w_base);
        uint4 q1_c = ld_global_evict_v4(w_base + static_cast<int64_t>(kDownNTiles) * kTileWords);
        uint2 sv_c = ld_global_evict_v2(s_base);
#pragma unroll 1
        for (int32_t kg = 0; kg < groups_per_warp; ++kg) {
            int32_t const kt_a = kg * 2;
            int32_t const kt_b = kt_a + 1;
            uint32_t b0 = 0u, b1 = 0u, sfb = 0x7Fu;
            if (rt0 >= 0) {
                b0 = ld_u32_coherent(aq0 + kg * kGroupK);
                b1 = ld_u32_coherent(aq0 + kg * kGroupK + 16);
                sfb = static_cast<uint32_t>(
                    ld_u8_coherent(ws->act_sf + static_cast<int64_t>(rt0) * kDownKGroups + kg0 + kg));
            }
            uint4 q0_n, q1_n;
            uint2 sv_n;
            if (kg + 1 < groups_per_warp) {
                q0_n = ld_global_evict_v4(w_base + static_cast<int64_t>(kt_a + 2) * kDownNTiles * kTileWords);
                q1_n = ld_global_evict_v4(w_base + static_cast<int64_t>(kt_b + 2) * kDownNTiles * kTileWords);
                sv_n = ld_global_evict_v2(s_base + static_cast<int64_t>(kg + 1) * kLatentH);
            }
            mma_mxfp4_fp8_group_1x(acc, q0_c, q1_c, sv_c, quad, b0, b1, sfb);
            q0_c = q0_n;
            q1_c = q1_n;
            sv_c = sv_n;
        }

#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t const row = 2 * quad + (i & 1);
                int32_t const n = w * 16 + group + (i >= 2 ? 8 : 0);
                if (row < cnt) {
                    smem.stage.moe_red[warp][row][n] = acc[w][i];
                }
            }
        }
        if (tid < cnt) {
            smem.ctrl.rt[tid] = ws->route_tbl.g_routes[base_slot + tid];
        }
        __syncthreads();

        int32_t const total_pairs = cnt * (kTileN / 2);
        for (int32_t idx = tid; idx < total_pairs; idx += kPersistentThreads) {
            int32_t const row = idx >> 5;
            int32_t const p = idx & 31;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int kw = 0; kw < kPersistentWarps; ++kw) {
                float2 const v = *reinterpret_cast<float2 const*>(&smem.stage.moe_red[kw][row][p * 2]);
                s0 += v.x;
                s1 += v.y;
            }
            int32_t const rt = smem.ctrl.rt[row];
            *reinterpret_cast<float2*>(
                ws->fc2_partials + (static_cast<int64_t>(rt) * eff_sk + k_sp) * kLatentH +
                n_tile * kTileN + p * 2) = make_float2(s0, s1);
        }

        // Per-`n_tile` arrival: eliminates 564-CTA Barrier 2 AND 1-CTA Phase 3A!
        bool const is_last_for_tile = producer_barrier_arrive(
            &hdr->tile_cnt[n_tile].val, nullptr, expected_tile_arrivals, s_tag);
        if (tid == 0) smem.ctrl.flag = is_last_for_tile ? 1 : 0;
        __syncthreads();

        if (smem.ctrl.flag) {
            // Distributed TopK-Sum over this n_tile's 64 columns for all M tokens!
            int32_t const col_base = n_tile * kTileN;
            for (int32_t m = 0; m < M; ++m) {
                float ss_local = 0.0f;
                if (tid < kTileN) {
                    int32_t const col = col_base + tid;
                    float y_val = 0.0f;
#pragma unroll
                    for (int32_t k = 0; k < kTopK; ++k) {
                        int32_t const rt = m * kTopK + k;
                        int32_t const eid = ws->topk_ids[rt];
                        float const tw = ws->topk_weights[rt];
                        if (static_cast<uint32_t>(eid) >= static_cast<uint32_t>(kExperts) || tw == 0.0f) continue;
                        float p_sum = 0.0f;
                        for (int32_t sp = 0; sp < eff_sk; ++sp) {
                            p_sum += ld_cg_f32(
                                ws->fc2_partials +
                                (static_cast<int64_t>(rt) * eff_sk + sp) * kLatentH + col);
                        }
                        y_val += bf16_round(bf16_round(p_sum) * tw);
                    }
                    y_val = bf16_round(y_val);
                    if (fc2_norm_w != nullptr) {
                        ws->y_pre[static_cast<int64_t>(m) * kLatentH + col] = y_val;
                        ss_local = y_val * y_val;
                    } else {
                        ws->y_normed[static_cast<int64_t>(m) * kLatentH + col] = __float2bfloat16_rn(y_val);
                    }
                }
                if (fc2_norm_w != nullptr) {
                    ss_local = warp_reduce_sum_f32(ss_local);
                    if (lane == 0) smem.stage.epilogue.tile_ss_w[warp] = ss_local;
                    __syncthreads();
                    if (tid == 0) {
                        ws->tile_ss[m * kDownNTiles + n_tile] =
                            smem.stage.epilogue.tile_ss_w[0] + smem.stage.epilogue.tile_ss_w[1];
                    }
                    __syncthreads();
                }
            }

            if (fc2_norm_w == nullptr) {
                (void)producer_barrier_arrive(
                    &hdr->phase_cnt[2].val, &hdr->phase_sense[2].val, kDownNTiles, s_tag);
            } else {
                bool const is_last_tile = producer_barrier_arrive(
                    &hdr->phase_cnt[2].val, nullptr, kDownNTiles, s_tag);
                if (tid == 0) smem.ctrl.flag = is_last_tile ? 1 : 0;
                __syncthreads();

                if (smem.ctrl.flag) {
                    // 12th n_tile CTA: compute inv_rms[0..M-1] across 12 tiles + finalize y_normed!
                    for (int32_t m = warp; m < M; m += kPersistentWarps) {
                        float ss = (lane < kDownNTiles) ? ld_cg_f32(&ws->tile_ss[m * kDownNTiles + lane]) : 0.0f;
                        ss = warp_reduce_sum_f32(ss);
                        if (lane == 0) {
                            smem.stage.epilogue.inv_rms[m] =
                                rsqrtf(div_rn_f32(ss, static_cast<float>(kLatentH)) + fc2_norm_eps);
                        }
                    }
                    __syncthreads();

                    // Vectorized 8-elem (uint4) RMSNorm store: M * 96 vecs across 128 threads
                    int32_t const total_vecs = M * (kLatentH / 8);
                    for (int32_t v = tid; v < total_vecs; v += kPersistentThreads) {
                        int32_t const m = v / (kLatentH / 8);
                        int32_t const col = (v % (kLatentH / 8)) * 8;
                        float const ir = smem.stage.epilogue.inv_rms[m];
                        float4 const y0 = ld_cg_v4_f32(ws->y_pre + static_cast<int64_t>(m) * kLatentH + col);
                        float4 const y1 = ld_cg_v4_f32(ws->y_pre + static_cast<int64_t>(m) * kLatentH + col + 4);
                        uint4 const nw_raw = *reinterpret_cast<uint4 const*>(fc2_norm_w + col);
                        __nv_bfloat162 const* nw_p = reinterpret_cast<__nv_bfloat162 const*>(&nw_raw);
                        float2 const n0 = __bfloat1622float2(nw_p[0]);
                        float2 const n1 = __bfloat1622float2(nw_p[1]);
                        float2 const n2 = __bfloat1622float2(nw_p[2]);
                        float2 const n3 = __bfloat1622float2(nw_p[3]);
                        uint4 packed;
                        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&packed);
                        op[0] = __floats2bfloat162_rn((y0.x * ir) * n0.x, (y0.y * ir) * n0.y);
                        op[1] = __floats2bfloat162_rn((y0.z * ir) * n1.x, (y0.w * ir) * n1.y);
                        op[2] = __floats2bfloat162_rn((y1.x * ir) * n2.x, (y1.y * ir) * n2.y);
                        op[3] = __floats2bfloat162_rn((y1.z * ir) * n3.x, (y1.w * ir) * n3.y);
                        *reinterpret_cast<uint4*>(ws->y_normed + static_cast<int64_t>(m) * kLatentH + col) = packed;
                    }
                    fence_acq_rel_gpu();
                    __syncthreads();
                    if (tid == 0) {
                        st_release_gpu_s32(&hdr->phase_sense[2].val, s_tag);
                    }
                    __syncthreads();
                }
            }
        }
    }

    if (num_groups == 0) {
        // Degenerate empty-route guard: zero y_normed cleanly
        int32_t const total_vecs = M * (kLatentH / 8);
        int64_t const grid_stride = static_cast<int64_t>(num_ctas) * kPersistentThreads;
        for (int64_t v = static_cast<int64_t>(cta) * kPersistentThreads + tid;
             v < total_vecs;
             v += grid_stride) {
            int32_t const m = static_cast<int32_t>(v / (kLatentH / 8));
            int32_t const col = static_cast<int32_t>(v % (kLatentH / 8)) * 8;
            *reinterpret_cast<uint4*>(ws->y_normed + static_cast<int64_t>(m) * kLatentH + col) =
                make_uint4(0u, 0u, 0u, 0u);
        }
        arrive_and_wait_epoch(&hdr->phase_cnt[3].val, &hdr->phase_sense[3].val, num_ctas, s_tag);
    } else {
        consumer_barrier_wait(&hdr->phase_sense[2].val, s_tag);
    }

    if constexpr (kFuseShared) {
        consumer_barrier_wait(&hdr->phase_sense[4].val, s_tag);
    }

    // ========================================================================
    // PHASE 3B: fc2_latent_proj (`y_normed [M, 768] -> out [M, 3072]`)
    //           + Optional Fused Shared Expert `shared_down` + Optional Residual Add
    //   384 N8-blocks x 1 K-split (ZERO split-K reduction, 1 single wave!)
    // ========================================================================
    uint8_t const* const yn_bytes = reinterpret_cast<uint8_t const*>(ws->y_normed);
    constexpr int64_t kLatRowBytes = static_cast<int64_t>(kLatentH) * 2;

    for (int32_t nb = cta; nb < kFc2N8Blocks; nb += num_ctas) {
        int32_t const row_base = nb * 8;
        if constexpr (!kFc2Mxfp8) {
            if constexpr (kSmallM) {
                // Zero-SMEM Half-Warp FMA: 8 half-warps = 8 output rows, 16 lanes x 3 v8 = 768 cols exact!
                bf16 const* const w2l_bf = reinterpret_cast<bf16 const*>(fc2_lat_w);
                int32_t const hw = tid >> 4;  // 0..7 -> exact output row!
                int32_t const l = tid & 15;   // 0..15
                int32_t const row = row_base + hw;
                uint32_t const half_mask = 0x0000FFFFu << (lane & 16);

                float acc[kSmallMThreshold];
#pragma unroll
                for (int m = 0; m < kSmallMThreshold; ++m) acc[m] = 0.0f;

#pragma unroll
                for (int32_t chunk = 0; chunk < 3; ++chunk) {
                    int32_t const k_col = chunk * 256 + l * 16;
                    u32x8 const wv = ld_global_evict_v8(
                        w2l_bf + static_cast<int64_t>(row) * kLatentH + k_col);
                    float wf_lo[8], wf_hi[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        wf_lo[i] = low_bf16(wv.v[i]);
                        wf_hi[i] = high_bf16(wv.v[i]);
                    }
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        if (m >= M) break;
                        u32x8 const xv = ld_global_coherent_v8(
                            ws->y_normed + static_cast<int64_t>(m) * kLatentH + k_col);
                        float s = acc[m];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            s = fmaf(wf_lo[i], low_bf16(xv.v[i]), s);
                            s = fmaf(wf_hi[i], high_bf16(xv.v[i]), s);
                        }
                        acc[m] = s;
                    }
                }

#pragma unroll
                for (int m = 0; m < kSmallMThreshold; ++m) {
                    if (m >= M) break;
                    float val = acc[m];
                    val += __shfl_xor_sync(half_mask, val, 8);
                    val += __shfl_xor_sync(half_mask, val, 4);
                    val += __shfl_xor_sync(half_mask, val, 2);
                    val += __shfl_xor_sync(half_mask, val, 1);
                    if (l == 0) {
                        if constexpr (kFuseShared) {
                            smem.stage.epilogue.routed_out[m][hw] = val;
                        } else {
                            int64_t const out_idx = static_cast<int64_t>(m) * kModelH + row;
                            if (residual != nullptr) {
                                val = bf16_round(val) + __bfloat162float(residual[out_idx]);
                            }
                            out[out_idx] = __float2bfloat16_rn(val);
                        }
                    }
                }
            } else {
                uint8_t const* const w2l_bytes = reinterpret_cast<uint8_t const*>(fc2_lat_w);
                int32_t const row_a = row_base + group;
                int32_t const chunk_base = warp * 3;
                float acc[2][4] = {};
#pragma unroll
                for (int32_t step = 0; step < 3; ++step) {
                    int64_t const off = static_cast<int64_t>(chunk_base + step) * 128 + quad * 32;
                    u32x8 const wa = ld_global_evict_v8(
                        w2l_bytes + static_cast<int64_t>(row_a) * kLatRowBytes + off);
                    bf16_mma_chunk64_half_2mt(acc, wa, yn_bytes, kLatRowBytes, off, group, M);
                }

#pragma unroll
                for (int32_t mt = 0; mt < 2; ++mt) {
                    if (mt * 8 < M) {
                        int32_t const r0 = mt * 8 + quad * 2;
                        int32_t const r1 = r0 + 1;
                        if (r0 < M) smem.stage.epilogue.fc2_lat_red[warp][r0][group] = acc[mt][0];
                        if (r1 < M) smem.stage.epilogue.fc2_lat_red[warp][r1][group] = acc[mt][1];
                    }
                }
                __syncthreads();

                int32_t const total_elems = M * 8;
                for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                    int32_t const m = elem >> 3;
                    int32_t const c = elem & 7;
                    float val = smem.stage.epilogue.fc2_lat_red[0][m][c] +
                                smem.stage.epilogue.fc2_lat_red[1][m][c] +
                                smem.stage.epilogue.fc2_lat_red[2][m][c] +
                                smem.stage.epilogue.fc2_lat_red[3][m][c];
                    if constexpr (kFuseShared) {
                        smem.stage.epilogue.routed_out[m][c] = val;
                    } else {
                        int64_t const out_idx = static_cast<int64_t>(m) * kModelH + row_base + c;
                        if (residual != nullptr) {
                            val = bf16_round(val) + __bfloat162float(residual[out_idx]);
                        }
                        out[out_idx] = __float2bfloat16_rn(val);
                    }
                }
                __syncthreads();
            }
        } else {
            // Canonical row-major MXFP8 fc2_latent_w [3072, 768] + UE8M0 scale [3072, 24]
            // Hoists FP8->FP32 conversion ONCE per weight row across all M tokens!
            uint8_t const* const w2l_u8 = reinterpret_cast<uint8_t const*>(fc2_lat_w);
#pragma unroll
            for (int32_t pass = 0; pass < 2; ++pass) {
                int32_t const local_r = warp * 2 + pass;
                int32_t const row = row_base + local_r;
                float wf_lo[16], wf_hi[16];
                uint8_t sc = 127u;
                if (lane < kUpKGroups) {
                    u32x8 const wb = ld_global_evict_v8(
                        w2l_u8 + static_cast<int64_t>(row) * kLatentH + static_cast<int64_t>(lane) * 32);
                    sc = ld_u8_nc(fc2_lat_s + static_cast<int64_t>(row) * kUpKGroups + lane);
                    unpack_e4m3x32_to_f32(wb, wf_lo, wf_hi);
                }
                for (int32_t m = 0; m < M; ++m) {
                    float v = 0.0f;
                    if (lane < kUpKGroups) {
                        float const dot = dot32_f32w_bf16x<true>(
                            wf_lo, wf_hi, ws->y_normed + static_cast<int64_t>(m) * kLatentH + lane * 32);
                        v = ue8m0_fma(dot, sc, 0.0f);
                    }
                    v = warp_reduce_sum_f32(v);
                    if (lane == 0) {
                        if constexpr (kFuseShared) {
                            smem.stage.epilogue.routed_out[m][local_r] = v;
                        } else {
                            int64_t const out_idx = static_cast<int64_t>(m) * kModelH + row;
                            if (residual != nullptr) {
                                v = bf16_round(v) + __bfloat162float(residual[out_idx]);
                            }
                            out[out_idx] = __float2bfloat16_rn(v);
                        }
                    }
                }
            }
        }

        if constexpr (kFuseShared) {
            __syncthreads();
            shortcut_shared_down_and_store<kSmallM>(
                ws->shared_mid, sh_dn_w, sh_dn_s, smem.stage.epilogue.routed_out,
                residual, out, row_base, M);
            __syncthreads();
        }
    }

    // Epilogue: monotonic epoch advance + PDL release (zero host memset between replays!)
    epilogue_bump_epoch_and_trigger(hdr, num_ctas, s_tag, use_pdl);
}

// ============================================================================
// V2 Helpers: In-Register Fused fc2_norm + Concurrent 192-CTA shared_down
// ============================================================================
// Packs 16 elements of y_pre[m, col..+15] * inv_rms[m] * fc2_norm_w[col..+15]
// directly into BF16x2 register tuple u32x8 (ZERO y_normed global buffer!).
__device__ __forceinline__ u32x8 load_normed_y_pre_v8(
        float const* __restrict__ y_pre_row,
        bf16 const* __restrict__ fc2_norm_w,
        float ir,
        int32_t col) {
    u32x8 out;
    u32x8 const nw = ld_global_nc_v8(fc2_norm_w + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 const yv = ld_cg_v4_f32(y_pre_row + col + i * 4);
        float const w0 = low_bf16(nw.v[2 * i]);
        float const w1 = high_bf16(nw.v[2 * i]);
        float const w2 = low_bf16(nw.v[2 * i + 1]);
        float const w3 = high_bf16(nw.v[2 * i + 1]);
        __nv_bfloat162 const b0 = __floats2bfloat162_rn((yv.x * ir) * w0, (yv.y * ir) * w1);
        __nv_bfloat162 const b1 = __floats2bfloat162_rn((yv.z * ir) * w2, (yv.w * ir) * w3);
        out.v[2 * i] = *reinterpret_cast<uint32_t const*>(&b0);
        out.v[2 * i + 1] = *reinterpret_cast<uint32_t const*>(&b1);
    }
    return out;
}

__device__ __forceinline__ float dot32_f32w_normed_y_pre(
        float const (&wf_lo)[16],
        float const (&wf_hi)[16],
        float const* __restrict__ y_pre_row,
        bf16 const* __restrict__ fc2_norm_w,
        float ir,
        int32_t col) {
    u32x8 const nw0 = ld_global_nc_v8(fc2_norm_w + col);
    u32x8 const nw1 = ld_global_nc_v8(fc2_norm_w + col + 16);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 const yv = ld_cg_v4_f32(y_pre_row + col + i * 4);
        float const a0 = bf16_round((yv.x * ir) * low_bf16(nw0.v[2 * i]));
        float const a1 = bf16_round((yv.y * ir) * high_bf16(nw0.v[2 * i]));
        float const a2 = bf16_round((yv.z * ir) * low_bf16(nw0.v[2 * i + 1]));
        float const a3 = bf16_round((yv.w * ir) * high_bf16(nw0.v[2 * i + 1]));
        dot = fmaf(wf_lo[2 * i], a0, dot);
        dot = fmaf(wf_hi[2 * i], a1, dot);
        dot = fmaf(wf_lo[2 * i + 1], a2, dot);
        dot = fmaf(wf_hi[2 * i + 1], a3, dot);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 const yv = ld_cg_v4_f32(y_pre_row + col + 16 + i * 4);
        float const a0 = bf16_round((yv.x * ir) * low_bf16(nw1.v[2 * i]));
        float const a1 = bf16_round((yv.y * ir) * high_bf16(nw1.v[2 * i]));
        float const a2 = bf16_round((yv.z * ir) * low_bf16(nw1.v[2 * i + 1]));
        float const a3 = bf16_round((yv.w * ir) * high_bf16(nw1.v[2 * i + 1]));
        dot = fmaf(wf_lo[8 + 2 * i], a0, dot);
        dot = fmaf(wf_hi[8 + 2 * i], a1, dot);
        dot = fmaf(wf_lo[8 + 2 * i + 1], a2, dot);
        dot = fmaf(wf_hi[8 + 2 * i + 1], a3, dot);
    }
    return dot;
}

// 16-row concurrent shared_down task for Phase 3B (192 CTAs running in parallel with 384 fc2_latent CTAs).
template <bool kSmallM>
__device__ __forceinline__ void shortcut_shared_down_16rows_v2(
        bf16 const* __restrict__ shared_mid,
        void const* __restrict__ sh_dn_w,
        uint8_t const* __restrict__ sh_dn_s,
        bf16* __restrict__ shared_out_buf,
        int32_t sd_idx,
        int32_t M) {
    constexpr int32_t kMCap = kSmallM ? kSmallMThreshold : kMaxM;
    int32_t const warp = static_cast<int32_t>(threadIdx.x) >> 5;
    int32_t const lane = static_cast<int32_t>(threadIdx.x) & 31;
    int32_t const row_base = sd_idx * 16 + warp * 4;
    bool const is_mxfp8 = (sh_dn_s != nullptr);

#pragma unroll
    for (int32_t r_pass = 0; r_pass < 2; ++r_pass) {
        int32_t const r0 = row_base + r_pass * 2;
        int32_t const r1 = r0 + 1;
        float acc0[kMCap];
        float acc1[kMCap];
#pragma unroll
        for (int32_t m = 0; m < kMCap; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        if (!is_mxfp8) {
            bf16 const* w_bf = reinterpret_cast<bf16 const*>(sh_dn_w);
            for (int32_t col = lane * 16; col < kModelH; col += 512) {
                u32x8 const wv0 = ld_global_evict_v8(w_bf + static_cast<int64_t>(r0) * kModelH + col);
                u32x8 const wv1 = ld_global_evict_v8(w_bf + static_cast<int64_t>(r1) * kModelH + col);
                float w0_lo[8], w0_hi[8], w1_lo[8], w1_hi[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w0_lo[i] = low_bf16(wv0.v[i]); w0_hi[i] = high_bf16(wv0.v[i]);
                    w1_lo[i] = low_bf16(wv1.v[i]); w1_hi[i] = high_bf16(wv1.v[i]);
                }
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    u32x8 const xv = ld_global_coherent_v8(shared_mid + static_cast<int64_t>(m) * kModelH + col);
                    float s0 = acc0[m], s1 = acc1[m];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float const x0 = low_bf16(xv.v[i]);
                        float const x1 = high_bf16(xv.v[i]);
                        s0 = fmaf(w0_lo[i], x0, s0);
                        s0 = fmaf(w0_hi[i], x1, s0);
                        s1 = fmaf(w1_lo[i], x0, s1);
                        s1 = fmaf(w1_hi[i], x1, s1);
                    }
                    acc0[m] = s0;
                    acc1[m] = s1;
                }
            }
        } else {
            uint8_t const* w_u8 = reinterpret_cast<uint8_t const*>(sh_dn_w);
            constexpr int32_t kModelBlocks = kModelH / 32;  // 96
            for (int32_t blk_base = 0; blk_base < kModelBlocks; blk_base += 32) {
                int32_t const blk = blk_base + lane;
                u32x8 const wb0 = ld_global_evict_v8(
                    w_u8 + static_cast<int64_t>(r0) * kModelH + static_cast<int64_t>(blk) * 32);
                uint8_t const sc0 = ld_u8_nc(sh_dn_s + static_cast<int64_t>(r0) * kModelBlocks + blk);
                float w0_lo[16], w0_hi[16];
                unpack_e4m3x32_to_f32(wb0, w0_lo, w0_hi);
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const d0 = dot32_f32w_bf16x<true>(
                        w0_lo, w0_hi, shared_mid + static_cast<int64_t>(m) * kModelH + blk * 32);
                    acc0[m] = ue8m0_fma(d0, sc0, acc0[m]);
                }

                u32x8 const wb1 = ld_global_evict_v8(
                    w_u8 + static_cast<int64_t>(r1) * kModelH + static_cast<int64_t>(blk) * 32);
                uint8_t const sc1 = ld_u8_nc(sh_dn_s + static_cast<int64_t>(r1) * kModelBlocks + blk);
                float w1_lo[16], w1_hi[16];
                unpack_e4m3x32_to_f32(wb1, w1_lo, w1_hi);
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const d1 = dot32_f32w_bf16x<true>(
                        w1_lo, w1_hi, shared_mid + static_cast<int64_t>(m) * kModelH + blk * 32);
                    acc1[m] = ue8m0_fma(d1, sc1, acc1[m]);
                }
            }
        }

#pragma unroll
        for (int32_t m = 0; m < kMCap; ++m) {
            if (m >= M) break;
            float const sum0 = warp_reduce_sum_f32(acc0[m]);
            float const sum1 = warp_reduce_sum_f32(acc1[m]);
            if (lane == 0) {
                shared_out_buf[static_cast<int64_t>(m) * kModelH + r0] = __float2bfloat16_rn(sum0);
                shared_out_buf[static_cast<int64_t>(m) * kModelH + r1] = __float2bfloat16_rn(sum1);
            }
        }
    }
}

__device__ __forceinline__ void shortcut_combine_16rows_store_v2(
        bf16 const* __restrict__ routed_out_buf,
        bf16 const* __restrict__ shared_out_buf,
        bf16 const* __restrict__ residual,
        bf16* __restrict__ out,
        int32_t sd_idx,
        int32_t M) {
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const col_base = sd_idx * 16;
    int32_t const total = M * 16;
    for (int32_t idx = tid; idx < total; idx += kPersistentThreads) {
        int32_t const m = idx >> 4;
        int32_t const c = idx & 15;
        int64_t const off = static_cast<int64_t>(m) * kModelH + col_base + c;
        uint16_t r_u16, s_u16;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(r_u16) : "l"(routed_out_buf + off) : "memory");
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(s_u16) : "l"(shared_out_buf + off) : "memory");
        float val = __uint_as_float(static_cast<uint32_t>(r_u16) << 16) +
                    __uint_as_float(static_cast<uint32_t>(s_u16) << 16);
        if (residual != nullptr) {
            val = bf16_round(val) + __bfloat162float(residual[off]);
        }
        out[off] = __float2bfloat16_rn(val);
    }
}

// ============================================================================
// Single-Launch GB202 Persistent Shortcut MoE v2 Megakernel (`4 CTAs/SM x 128 thr = 752 CTAs`)
//   - Wave-0 zero-split-K concurrency: 256 router + 192 fc1_latent + 192 shared_up = 640 <= 752!
//   - Phase 1: all 640 FC1 tasks fit in 1 single wave (640 <= 752)!
//   - Phase 2: distributed TopK-Sum + 12-float inv_rms ONLY (zero serial y_normed pass)!
//   - Phase 3B: in-register fused fc2_norm + 384 fc2_latent + 192 shared_down = 576 <= 752 in 1 wave!
// ============================================================================
template <bool kFc1Mxfp8, bool kFc2Mxfp8, bool kSmallM, bool kFuseShared>
__global__ void __launch_bounds__(kPersistentThreads, kV2CtasPerSm)
qf_persistent_shortcut_moe_v2_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ gate_w,
        void const* __restrict__ correction_bias,
        void const* __restrict__ fc1_lat_w,
        uint8_t const* __restrict__ fc1_lat_s,
        uint32_t const* __restrict__ w1,
        uint8_t const* __restrict__ w1_s,
        uint32_t const* __restrict__ w2,
        uint8_t const* __restrict__ w2_s,
        bf16 const* __restrict__ fc2_norm_w,
        void const* __restrict__ fc2_lat_w,
        uint8_t const* __restrict__ fc2_lat_s,
        bf16 const* __restrict__ shared_x,
        void const* __restrict__ sh_up_w,
        uint8_t const* __restrict__ sh_up_s,
        void const* __restrict__ sh_dn_w,
        uint8_t const* __restrict__ sh_dn_s,
        bf16 const* __restrict__ residual,
        bf16* __restrict__ out,
        PersistentSyncHeader* __restrict__ hdr,
        ShortcutWorkScratch* __restrict__ ws,
        int32_t M,
        float clamp_limit,
        float inv_clamp_limit,
        float shared_clamp_limit,
        float inv_shared_clamp_limit,
        float fc2_norm_eps,
        float routed_scale,
        bool has_bias,
        bool bias_is_bf16,
        bool bias_on_logits,
        bool renormalize,
        bool use_pdl) {
    __shared__ ShortcutSmem smem;

    int32_t const cta = static_cast<int32_t>(blockIdx.x);
    int32_t const num_ctas = static_cast<int32_t>(gridDim.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const group = lane >> 2;
    int32_t const quad = lane & 3;

    pdl_wait(use_pdl);
    int32_t const s_tag = entry_latch_epoch(hdr, num_ctas, smem.ctrl.epoch_tag);

    // ========================================================================
    // PHASE 0 (Wave-0 Zero-Split-K Concurrency):
    //   256 router + 192 fc1_latent + 192 shared_up = 640 <= 752 CTAs!
    //   When num_ctas >= 640 and kFuseShared, pin shared_up to the TOP 192 CTAs
    //   [num_ctas - 192, num_ctas) so CTAs [0, num_ctas - 192) enter Phase 1
    //   immediately upon Router + fc1_latent completion with ZERO waiting on shared_up!
    // ========================================================================
    constexpr int32_t kRouterTasks = kSmallM ? kRouterTasksSmall : kRouterTasksMid;
    constexpr int32_t kFastPhase0Tasks = kRouterTasks + kFc1TasksV2;  // 448 (kSmallM) or 320 (!kSmallM)
    constexpr int32_t kTotalPhase0Tasks = kFastPhase0Tasks + (kFuseShared ? kShUpTasks : 0);  // 640 or 512

    uint8_t const* const x_bytes = reinterpret_cast<uint8_t const*>(x);
    constexpr int64_t kModelRowBytes = static_cast<int64_t>(kModelH) * 2;
    bool const pinned_wave0 = kFuseShared && (num_ctas >= kTotalPhase0Tasks);
    int32_t const sh_cta_base = num_ctas - kShUpTasks;
    int32_t const fast_phase1_static = pinned_wave0 ? sh_cta_base : (kFuseShared ? 0 : num_ctas);

    int32_t const p0_iters = pinned_wave0 ? 1 : ((kTotalPhase0Tasks - cta + num_ctas - 1) / num_ctas);
    for (int32_t p0_i = 0; p0_i < p0_iters; ++p0_i) {
        int32_t task;
        if (pinned_wave0) {
            if (cta < kFastPhase0Tasks) {
                task = cta;
            } else if (cta >= sh_cta_base) {
                task = kFastPhase0Tasks + (cta - sh_cta_base);
            } else {
                break;  // Free CTAs [448..559] jump straight to Phase 1 wait!
            }
        } else {
            task = cta + p0_i * num_ctas;
            if (task >= kTotalPhase0Tasks) break;
        }

        if (task < kRouterTasks) {
            if constexpr (kSmallM) {
                int32_t const e_base = task * 2;
                float acc[2][kSmallMThreshold];
#pragma unroll
                for (int er = 0; er < 2; ++er) {
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) acc[er][m] = 0.0f;
                }
                {
                    int32_t const col0 = tid * 16;
                    u32x8 x0[kSmallMThreshold];
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        x0[m] = (m < M) ? ld_global_nc_v8(x + static_cast<int64_t>(m) * kModelH + col0)
                                        : zero_u32x8();
                    }
#pragma unroll
                    for (int er = 0; er < 2; ++er) {
                        u32x8 const w0 = ld_global_evict_v8(
                            gate_w + static_cast<int64_t>(e_base + er) * kModelH + col0);
                        float wf_lo[8], wf_hi[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            wf_lo[i] = low_bf16(w0.v[i]);
                            wf_hi[i] = high_bf16(w0.v[i]);
                        }
#pragma unroll
                        for (int m = 0; m < kSmallMThreshold; ++m) {
                            if (m >= M) break;
                            float s = acc[er][m];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                s = fmaf(wf_lo[i], low_bf16(x0[m].v[i]), s);
                                s = fmaf(wf_hi[i], high_bf16(x0[m].v[i]), s);
                            }
                            acc[er][m] = s;
                        }
                    }
                }
                if (tid < 64) {
                    int32_t const col1 = 2048 + tid * 16;
                    u32x8 x1[kSmallMThreshold];
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        x1[m] = (m < M) ? ld_global_nc_v8(x + static_cast<int64_t>(m) * kModelH + col1)
                                        : zero_u32x8();
                    }
#pragma unroll
                    for (int er = 0; er < 2; ++er) {
                        u32x8 const w1v = ld_global_evict_v8(
                            gate_w + static_cast<int64_t>(e_base + er) * kModelH + col1);
                        float wf_lo[8], wf_hi[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            wf_lo[i] = low_bf16(w1v.v[i]);
                            wf_hi[i] = high_bf16(w1v.v[i]);
                        }
#pragma unroll
                        for (int m = 0; m < kSmallMThreshold; ++m) {
                            if (m >= M) break;
                            float s = acc[er][m];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                s = fmaf(wf_lo[i], low_bf16(x1[m].v[i]), s);
                                s = fmaf(wf_hi[i], high_bf16(x1[m].v[i]), s);
                            }
                            acc[er][m] = s;
                        }
                    }
                }
#pragma unroll
                for (int er = 0; er < 2; ++er) {
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        if (m >= M) break;
                        float const v = warp_reduce_sum_f32(acc[er][m]);
                        if (lane == 0) smem.stage.router_red[warp][m][er] = v;
                    }
                }
                __syncthreads();
                if (tid < M * 2) {
                    int32_t const m = tid >> 1;
                    int32_t const er = tid & 1;
                    float const sum =
                        smem.stage.router_red[0][m][er] + smem.stage.router_red[1][m][er] +
                        smem.stage.router_red[2][m][er] + smem.stage.router_red[3][m][er];
                    ws->router_logits[m * kExperts + e_base + er] = bf16_round(sum);
                }
                bool const last_n = producer_barrier_arrive(
                    &hdr->phase_cnt[0].val, nullptr, kRouterTasksSmall, s_tag);
                if (tid == 0) smem.ctrl.flag = last_n ? 1 : 0;
                __syncthreads();
                if (smem.ctrl.flag) {
                    shortcut_topk10_parallel(
                        ws->router_logits, correction_bias, has_bias, bias_is_bf16,
                        bias_on_logits, renormalize, routed_scale,
                        ws->topk_ids, ws->topk_weights, M);
                    build_route_table(
                        ws->topk_ids, ws->topk_weights, &ws->route_tbl, smem.stage.route,
                        M, kTopK, kExperts);
                    fence_acq_rel_gpu();
                    __syncthreads();
                    if (tid == 0) {
                        st_relaxed_gpu_s32(&hdr->dag_cursor[0].val, 0);
                        st_relaxed_gpu_s32(&hdr->dag_cursor[1].val, 0);
                        st_release_gpu_s32(&hdr->phase_sense[0].val, s_tag);
                    }
                    __syncthreads();
                }
            } else {
                // M = 5..16: BF16 m16n8k16 TC Router (128 CTAs)
                int32_t const n_blk = task >> 2;
                int32_t const k_sp = task & 3;
                int32_t const first_e = n_blk * 16;
                int32_t const row_a = first_e + group;
                int32_t const row_b = row_a + 8;
                uint8_t const* const gw_bytes = reinterpret_cast<uint8_t const*>(gate_w);
                int32_t const chunk_base = k_sp * 12 + warp * 3;
                float acc[2][4] = {};
#pragma unroll
                for (int32_t step = 0; step < 3; ++step) {
                    int64_t const off = static_cast<int64_t>(chunk_base + step) * 128 + quad * 32;
                    u32x8 const wa = ld_global_evict_v8(gw_bytes + static_cast<int64_t>(row_a) * kModelRowBytes + off);
                    u32x8 const wb = ld_global_evict_v8(gw_bytes + static_cast<int64_t>(row_b) * kModelRowBytes + off);
                    bf16_mma_chunk64_2mt(acc, wa, wb, x_bytes, kModelRowBytes, off, group, M);
                }
#pragma unroll
                for (int32_t mt = 0; mt < 2; ++mt) {
                    if (mt * 8 < M) {
                        int32_t const r0 = mt * 8 + quad * 2;
                        int32_t const r1 = r0 + 1;
                        if (r0 < M) {
                            smem.stage.router_red[warp][r0][group] = acc[mt][0];
                            smem.stage.router_red[warp][r0][group + 8] = acc[mt][2];
                        }
                        if (r1 < M) {
                            smem.stage.router_red[warp][r1][group] = acc[mt][1];
                            smem.stage.router_red[warp][r1][group + 8] = acc[mt][3];
                        }
                    }
                }
                __syncthreads();
                float* p_dst = ws->router_partials +
                               static_cast<int64_t>(n_blk * kRouterKSplits + k_sp) * (kMaxM * 16);
                int32_t const total_elems = M * 16;
                for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                    int32_t const m = elem >> 4;
                    int32_t const c = elem & 15;
                    p_dst[m * 16 + c] =
                        smem.stage.router_red[0][m][c] + smem.stage.router_red[1][m][c] +
                        smem.stage.router_red[2][m][c] + smem.stage.router_red[3][m][c];
                }
                bool const last_k = producer_barrier_arrive(
                    &hdr->splitk_cnt[n_blk].val, nullptr, kRouterKSplits, s_tag);
                if (tid == 0) smem.ctrl.flag = last_k ? 1 : 0;
                __syncthreads();
                if (smem.ctrl.flag) {
                    float const* p_base = ws->router_partials +
                                          static_cast<int64_t>(n_blk * kRouterKSplits) * (kMaxM * 16);
                    for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                        int32_t const m = elem >> 4;
                        int32_t const c = elem & 15;
                        float sum = 0.0f;
#pragma unroll
                        for (int32_t s = 0; s < kRouterKSplits; ++s) {
                            sum += ld_cg_f32(p_base + s * (kMaxM * 16) + m * 16 + c);
                        }
                        ws->router_logits[m * kExperts + first_e + c] = bf16_round(sum);
                    }
                    bool const last_n = producer_barrier_arrive(
                        &hdr->phase_cnt[0].val, nullptr, kRouterNBlocks, s_tag);
                    if (tid == 0) smem.ctrl.flag = last_n ? 1 : 0;
                    __syncthreads();
                    if (smem.ctrl.flag) {
                        shortcut_topk10_parallel(
                            ws->router_logits, correction_bias, has_bias, bias_is_bf16,
                            bias_on_logits, renormalize, routed_scale,
                            ws->topk_ids, ws->topk_weights, M);
                        build_route_table(
                            ws->topk_ids, ws->topk_weights, &ws->route_tbl, smem.stage.route,
                            M, kTopK, kExperts);
                        fence_acq_rel_gpu();
                        __syncthreads();
                        if (tid == 0) {
                            st_relaxed_gpu_s32(&hdr->dag_cursor[0].val, 0);
                            st_relaxed_gpu_s32(&hdr->dag_cursor[1].val, 0);
                            st_release_gpu_s32(&hdr->phase_sense[0].val, s_tag);
                        }
                        __syncthreads();
                    }
                }
            }
        } else if (task < kFastPhase0Tasks) {
            // 192-CTA fc1_latent_proj:
            //   - kSmallM (BF16 or MXFP8) & !kSmallM MXFP8: ZERO-SPLIT-K (4 rows/CTA, 1 row/warp)!
            //   - !kSmallM BF16: 48 N16-blocks x 4 K-splits = 192 TC MMA CTAs!
            int32_t const fc1_task = task - kRouterTasks;  // 0..191
            int32_t const n32_blk = fc1_task >> 3;         // 0..23 (8 CTAs per 32-col group)
            constexpr bool kZeroSplitFc1 = kSmallM || kFc1Mxfp8;

            if constexpr (kZeroSplitFc1) {
                constexpr int32_t kMCap = kSmallM ? kSmallMThreshold : kMaxM;
                int32_t const row = fc1_task * 4 + warp;
                float acc[kMCap];
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) acc[m] = 0.0f;

                if constexpr (!kFc1Mxfp8) {
                    bf16 const* const fw_bf = reinterpret_cast<bf16 const*>(fc1_lat_w) +
                                              static_cast<int64_t>(row) * kModelH;
                    for (int32_t col = lane * 16; col < kModelH; col += 512) {
                        u32x8 const wv = ld_global_evict_v8(fw_bf + col);
                        float wf_lo[8], wf_hi[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            wf_lo[i] = low_bf16(wv.v[i]);
                            wf_hi[i] = high_bf16(wv.v[i]);
                        }
#pragma unroll
                        for (int32_t m = 0; m < kMCap; ++m) {
                            if (m >= M) break;
                            u32x8 const xv = ld_global_nc_v8(x + static_cast<int64_t>(m) * kModelH + col);
                            float s = acc[m];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                s = fmaf(wf_lo[i], low_bf16(xv.v[i]), s);
                                s = fmaf(wf_hi[i], high_bf16(xv.v[i]), s);
                            }
                            acc[m] = s;
                        }
                    }
                } else {
                    uint8_t const* const fw_u8 = reinterpret_cast<uint8_t const*>(fc1_lat_w) +
                                                 static_cast<int64_t>(row) * kModelH;
                    constexpr int32_t kModelBlocks = kModelH / 32;  // 96 = 3 * 32
                    for (int32_t blk_base = 0; blk_base < kModelBlocks; blk_base += 32) {
                        int32_t const blk = blk_base + lane;
                        u32x8 const wb = ld_global_evict_v8(fw_u8 + static_cast<int64_t>(blk) * 32);
                        uint8_t const sc = ld_u8_nc(fc1_lat_s + static_cast<int64_t>(row) * kModelBlocks + blk);
                        float wf_lo[16], wf_hi[16];
                        unpack_e4m3x32_to_f32(wb, wf_lo, wf_hi);
#pragma unroll
                        for (int32_t m = 0; m < kMCap; ++m) {
                            if (m >= M) break;
                            float const dot = dot32_f32w_bf16x<false>(
                                wf_lo, wf_hi, x + static_cast<int64_t>(m) * kModelH + blk * 32);
                            acc[m] = ue8m0_fma(dot, sc, acc[m]);
                        }
                    }
                }

#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const sum = warp_reduce_sum_f32(acc[m]);
                    if (lane == 0) {
                        ws->fc1_lat_vals[static_cast<int64_t>(m) * kLatentH + row] = bf16_round(sum);
                    }
                }
            } else {
                // !kSmallM BF16 TC MMA: 48 N16-blocks x 4 K-splits = 192 CTAs (8 CTAs per N32 group)
                int32_t const n16_blk = fc1_task >> 2;  // 0..47
                int32_t const k_sp = fc1_task & 3;      // 0..3
                int32_t const first_row = n16_blk * 16;
                int32_t const row_a = first_row + group;
                int32_t const row_b = row_a + 8;
                uint8_t const* const fw_bytes = reinterpret_cast<uint8_t const*>(fc1_lat_w);
                int32_t const chunk_base = k_sp * 12 + warp * 3;
                float acc[2][4] = {};
#pragma unroll
                for (int32_t step = 0; step < 3; ++step) {
                    int64_t const off = static_cast<int64_t>(chunk_base + step) * 128 + quad * 32;
                    u32x8 const wa = ld_global_evict_v8(fw_bytes + static_cast<int64_t>(row_a) * kModelRowBytes + off);
                    u32x8 const wb = ld_global_evict_v8(fw_bytes + static_cast<int64_t>(row_b) * kModelRowBytes + off);
                    bf16_mma_chunk64_2mt(acc, wa, wb, x_bytes, kModelRowBytes, off, group, M);
                }
#pragma unroll
                for (int32_t mt = 0; mt < 2; ++mt) {
                    if (mt * 8 < M) {
                        int32_t const r0 = mt * 8 + quad * 2;
                        int32_t const r1 = r0 + 1;
                        if (r0 < M) {
                            smem.stage.router_red[warp][r0][group] = acc[mt][0];
                            smem.stage.router_red[warp][r0][group + 8] = acc[mt][2];
                        }
                        if (r1 < M) {
                            smem.stage.router_red[warp][r1][group] = acc[mt][1];
                            smem.stage.router_red[warp][r1][group + 8] = acc[mt][3];
                        }
                    }
                }
                __syncthreads();
                float* p_dst = ws->fc1_lat_partials +
                               static_cast<int64_t>(n16_blk * 4 + k_sp) * (kMaxM * 16);
                int32_t const total_elems = M * 16;
                for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                    int32_t const m = elem >> 4;
                    int32_t const c = elem & 15;
                    p_dst[m * 16 + c] =
                        smem.stage.router_red[0][m][c] + smem.stage.router_red[1][m][c] +
                        smem.stage.router_red[2][m][c] + smem.stage.router_red[3][m][c];
                }
            }

            bool const last_grp = producer_barrier_arrive(
                &hdr->splitk_cnt[kRouterNBlocks + n32_blk].val, nullptr, 8, s_tag);
            if (tid == 0) smem.ctrl.flag = last_grp ? 1 : 0;
            __syncthreads();

            if (smem.ctrl.flag) {
                int32_t const m_tok = tid >> 2;
                int32_t const lane4 = tid & 3;
                bool const active_tok = (m_tok < M);
                float v[8] = {};
                float amax = 0.0f;
                if (active_tok) {
                    if constexpr (kZeroSplitFc1) {
                        float const* src = ws->fc1_lat_vals + static_cast<int64_t>(m_tok) * kLatentH +
                                           n32_blk * 32 + lane4 * 8;
                        float4 const f0 = ld_cg_v4_f32(src);
                        float4 const f1 = ld_cg_v4_f32(src + 4);
                        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
                        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
#pragma unroll
                        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
                    } else {
                        int32_t const half = lane4 >> 1;  // 0 for cols 0..15, 1 for cols 16..31
                        int32_t const sub8 = (lane4 & 1) * 8;
                        float const* p_base = ws->fc1_lat_partials +
                                              static_cast<int64_t>((n32_blk * 2 + half) * 4) * (kMaxM * 16);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float s_val = 0.0f;
                            int32_t const c = sub8 + j;
#pragma unroll
                            for (int32_t sp = 0; sp < 4; ++sp) {
                                s_val += ld_cg_f32(p_base + sp * (kMaxM * 16) + m_tok * 16 + c);
                            }
                            float const r_val = bf16_round(s_val);
                            v[j] = r_val;
                            amax = fmaxf(amax, fabsf(r_val));
                        }
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

                uint8_t sf_u8;
                float inv_scale;
                compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);

                uint16_t const q01 = cvt_f32x2_to_e4m3x2(v[0] * inv_scale, v[1] * inv_scale);
                uint16_t const q23 = cvt_f32x2_to_e4m3x2(v[2] * inv_scale, v[3] * inv_scale);
                uint16_t const q45 = cvt_f32x2_to_e4m3x2(v[4] * inv_scale, v[5] * inv_scale);
                uint16_t const q67 = cvt_f32x2_to_e4m3x2(v[6] * inv_scale, v[7] * inv_scale);

                uint32_t const lo = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
                uint32_t const hi = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);
                uint32_t const peer = __shfl_xor_sync(0xFFFFFFFFu, (lane4 & 1) ? lo : hi, 1);
                uint32_t const src_a = (lane4 & 1) ? peer : lo;
                uint32_t const src_b = (lane4 & 1) ? hi : peer;
                uint32_t const out0 = __byte_perm(src_a, src_b, 0x5140u);
                uint32_t const out1 = __byte_perm(src_a, src_b, 0x7362u);

                if (active_tok) {
                    *reinterpret_cast<uint2*>(
                        ws->x_q + static_cast<int64_t>(m_tok) * kLatentH + n32_blk * 32 + lane4 * 8) =
                        make_uint2(out0, out1);
                    if (lane4 == 0) {
                        ws->x_sf[static_cast<int64_t>(m_tok) * kUpKGroups + n32_blk] = sf_u8;
                    }
                }
                (void)producer_barrier_arrive(
                    &hdr->phase_cnt[1].val, &hdr->phase_sense[1].val, kFc1N32Blocks, s_tag);
            }
        } else if constexpr (kFuseShared) {
            // Wave-0 Concurrent 192-CTA shared_up + clamped_relu2!
            int32_t const sh_t = task - kFastPhase0Tasks;
            shortcut_shared_up_task<kSmallM>(
                shared_x, sh_up_w, sh_up_s, ws->shared_mid, sh_t, M,
                shared_clamp_limit, inv_shared_clamp_limit);
            (void)producer_barrier_arrive(
                &hdr->phase_cnt[4].val, &hdr->phase_sense[4].val, kShUpTasks, s_tag);
        }
        __syncthreads();
    }

    // ========================================================================
    // BARRIER 1: Wait for RouteTable (phase_sense[0]) & x_q/x_sf (phase_sense[1])
    //   (Notice: does NOT wait on shared_up phase_sense[4]!)
    // ========================================================================
    consumer_barrier_wait(&hdr->phase_sense[0].val, s_tag);
    consumer_barrier_wait(&hdr->phase_sense[1].val, s_tag);

    if (tid == 0) {
        smem.ctrl.num_groups = ws->route_tbl.num_groups;
    }
    __syncthreads();
    int32_t const num_groups = smem.ctrl.num_groups;

    // ========================================================================
    // PHASE 1: Single-Wave 640-CTA Marlin MXFP4 W4A8 FC1 + ClampedReLU^2 + Quant
    //   On 752 CTAs: M=1 has 640 <= 752 FC1 tasks -> 1 SINGLE WAVE!
    // ========================================================================
    int32_t const total_fc1_tasks = num_groups * kUpNTiles;

    for (int32_t iter = 0; ; ++iter) {
        int32_t task;
        if (iter == 0 && cta < fast_phase1_static) {
            task = cta;
        } else {
            if (total_fc1_tasks <= fast_phase1_static) break;
            if (tid == 0) {
                smem.ctrl.task_idx = fast_phase1_static + atom_add_relaxed_gpu_s32(&hdr->dag_cursor[0].val, 1);
            }
            __syncthreads();
            task = smem.ctrl.task_idx;
        }
        if (task >= total_fc1_tasks) break;

        int32_t const g_idx = task / kUpNTiles;
        int32_t const n_tile = task % kUpNTiles;
        int32_t const expert = ws->route_tbl.g_expert[g_idx];
        int32_t const cnt = ws->route_tbl.g_count[g_idx];
        int32_t const base_slot = g_idx * kChunkCap;

        int32_t const rt0 = (group < cnt) ? ws->route_tbl.g_routes[base_slot + group] : -1;
        int32_t const tok0 = (group < cnt) ? ws->route_tbl.g_toks[base_slot + group] : 0;

        constexpr int32_t kGroupsPerWarp = kUpKGroups / kPersistentWarps;  // 6
        int32_t const kg0 = warp * kGroupsPerWarp;
        int32_t const kt0 = kg0 * 2;

        uint32_t const* w_base =
            w1 + static_cast<int64_t>(expert) * kUpExpertWords +
            (static_cast<int64_t>(kt0) * kUpNTiles + n_tile) * kTileWords + lane * 4;
        uint8_t const* s_base =
            w1_s + (static_cast<int64_t>(expert) * kUpKGroups + kg0) * kInter +
            n_tile * kTileN + group * 8;
        uint8_t const* xq0 = ws->x_q + static_cast<int64_t>(tok0) * kLatentH + kg0 * kGroupK + 4 * quad;
        uint8_t const* xsf0 = ws->x_sf + static_cast<int64_t>(tok0) * kUpKGroups + kg0;

        float acc[4][4] = {};
        uint4 q0_c = ld_global_evict_v4(w_base);
        uint4 q1_c = ld_global_evict_v4(w_base + static_cast<int64_t>(kUpNTiles) * kTileWords);
        uint2 sv_c = ld_global_evict_v2(s_base);
#pragma unroll 1
        for (int32_t kg = 0; kg < kGroupsPerWarp; ++kg) {
            int32_t const kt_a = kg * 2;
            int32_t const kt_b = kt_a + 1;
            uint32_t b0 = 0u, b1 = 0u, sfb = 0x7Fu;
            if (rt0 >= 0) {
                b0 = ld_u32_coherent(xq0 + kg * kGroupK);
                b1 = ld_u32_coherent(xq0 + kg * kGroupK + 16);
                sfb = static_cast<uint32_t>(ld_u8_coherent(xsf0 + kg));
            }
            uint4 q0_n, q1_n;
            uint2 sv_n;
            if (kg + 1 < kGroupsPerWarp) {
                q0_n = ld_global_evict_v4(w_base + static_cast<int64_t>(kt_a + 2) * kUpNTiles * kTileWords);
                q1_n = ld_global_evict_v4(w_base + static_cast<int64_t>(kt_b + 2) * kUpNTiles * kTileWords);
                sv_n = ld_global_evict_v2(s_base + static_cast<int64_t>(kg + 1) * kInter);
            }
            mma_mxfp4_fp8_group_1x(acc, q0_c, q1_c, sv_c, quad, b0, b1, sfb);
            q0_c = q0_n;
            q1_c = q1_n;
            sv_c = sv_n;
        }

#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t const row = 2 * quad + (i & 1);
                int32_t const n = w * 16 + group + (i >= 2 ? 8 : 0);
                if (row < cnt) {
                    smem.stage.moe_red[warp][row][n] = acc[w][i];
                }
            }
        }
        if (tid < cnt) {
            smem.ctrl.rt[tid] = ws->route_tbl.g_routes[base_slot + tid];
        }
        __syncthreads();

        int32_t const hw = tid >> 4;
        int32_t const l = tid & 15;
        int32_t const total_grps = cnt * 2;
        for (int32_t gi = hw; gi < total_grps; gi += 8) {
            int32_t const row = gi >> 1;
            int32_t const grp = gi & 1;
            int32_t const col_a = grp * 32 + ((l & 8) << 1) + (l & 7);
            int32_t const col_b = col_a + 8;
            float const sa = smem.stage.moe_red[0][row][col_a] + smem.stage.moe_red[1][row][col_a] +
                             smem.stage.moe_red[2][row][col_a] + smem.stage.moe_red[3][row][col_a];
            float const sb = smem.stage.moe_red[0][row][col_b] + smem.stage.moe_red[1][row][col_b] +
                             smem.stage.moe_red[2][row][col_b] + smem.stage.moe_red[3][row][col_b];
            float const va = clamped_relu2_f32(sa, clamp_limit, inv_clamp_limit);
            float const vb = clamped_relu2_f32(sb, clamp_limit, inv_clamp_limit);

            float amax = fmaxf(va, vb);
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));

            uint8_t sf_u8;
            float inv_scale;
            compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);
            uint16_t const q16 = cvt_f32x2_to_e4m3x2(va * inv_scale, vb * inv_scale);
            int32_t const rt = smem.ctrl.rt[row];
            *reinterpret_cast<uint16_t*>(
                ws->act_q + static_cast<int64_t>(rt) * kInter + n_tile * kTileN + grp * 32 + l * 2) = q16;
            if (l == 0) {
                ws->act_sf[static_cast<int64_t>(rt) * kDownKGroups + n_tile * 2 + grp] = sf_u8;
            }
        }

        signal_expert_fc1_done(hdr->exp_cnt, hdr->exp_sense, g_idx, kUpNTiles, s_tag);
    }

    // ========================================================================
    // PHASE 2: Marlin MXFP4 W4A8 FC2 + Distributed TopK-Sum + inv_rms ONLY
    //   Eliminates the 1-CTA serial RMSNorm pass (fc2_norm is fused in-register in Phase 3B!)
    // ========================================================================
    int32_t eff_sk = 1;
    if (num_groups > 0) {
        if (num_groups * kDownNTiles * 4 <= num_ctas) {
            eff_sk = 4;
        } else if (num_groups * kDownNTiles * 2 <= num_ctas) {
            eff_sk = 2;
        }
    }
    int32_t const total_fc2_tasks = num_groups * kDownNTiles * eff_sk;
    int32_t const groups_per_cta = kDownKGroups / eff_sk;
    int32_t const groups_per_warp = groups_per_cta / kPersistentWarps;
    int32_t const expected_tile_arrivals = num_groups * eff_sk;

    for (int32_t iter = 0; ; ++iter) {
        int32_t task;
        if (iter == 0) {
            task = cta;
        } else {
            if (total_fc2_tasks <= num_ctas) break;
            if (tid == 0) {
                smem.ctrl.task_idx = num_ctas + atom_add_relaxed_gpu_s32(&hdr->dag_cursor[1].val, 1);
            }
            __syncthreads();
            task = smem.ctrl.task_idx;
        }
        if (task >= total_fc2_tasks) break;

        int32_t const per_g = kDownNTiles * eff_sk;
        int32_t const g_idx = task / per_g;
        int32_t const rem = task % per_g;
        int32_t const n_tile = rem / eff_sk;
        int32_t const k_sp = rem % eff_sk;

        wait_expert_fc1_done(hdr->exp_sense, g_idx, s_tag);

        int32_t const expert = ws->route_tbl.g_expert[g_idx];
        int32_t const cnt = ws->route_tbl.g_count[g_idx];
        int32_t const base_slot = g_idx * kChunkCap;
        int32_t const rt0 = (group < cnt) ? ws->route_tbl.g_routes[base_slot + group] : -1;

        int32_t const kg0 = k_sp * groups_per_cta + warp * groups_per_warp;
        int32_t const kt0 = kg0 * 2;

        uint32_t const* w_base =
            w2 + static_cast<int64_t>(expert) * kDownExpertWords +
            (static_cast<int64_t>(kt0) * kDownNTiles + n_tile) * kTileWords + lane * 4;
        uint8_t const* s_base =
            w2_s + (static_cast<int64_t>(expert) * kDownKGroups + kg0) * kLatentH +
            n_tile * kTileN + group * 8;
        uint8_t const* aq0 = ws->act_q + static_cast<int64_t>(rt0 >= 0 ? rt0 : 0) * kInter +
                             kg0 * kGroupK + 4 * quad;

        float acc[4][4] = {};
        uint4 q0_c = ld_global_evict_v4(w_base);
        uint4 q1_c = ld_global_evict_v4(w_base + static_cast<int64_t>(kDownNTiles) * kTileWords);
        uint2 sv_c = ld_global_evict_v2(s_base);
#pragma unroll 1
        for (int32_t kg = 0; kg < groups_per_warp; ++kg) {
            int32_t const kt_a = kg * 2;
            int32_t const kt_b = kt_a + 1;
            uint32_t b0 = 0u, b1 = 0u, sfb = 0x7Fu;
            if (rt0 >= 0) {
                b0 = ld_u32_coherent(aq0 + kg * kGroupK);
                b1 = ld_u32_coherent(aq0 + kg * kGroupK + 16);
                sfb = static_cast<uint32_t>(
                    ld_u8_coherent(ws->act_sf + static_cast<int64_t>(rt0) * kDownKGroups + kg0 + kg));
            }
            uint4 q0_n, q1_n;
            uint2 sv_n;
            if (kg + 1 < groups_per_warp) {
                q0_n = ld_global_evict_v4(w_base + static_cast<int64_t>(kt_a + 2) * kDownNTiles * kTileWords);
                q1_n = ld_global_evict_v4(w_base + static_cast<int64_t>(kt_b + 2) * kDownNTiles * kTileWords);
                sv_n = ld_global_evict_v2(s_base + static_cast<int64_t>(kg + 1) * kLatentH);
            }
            mma_mxfp4_fp8_group_1x(acc, q0_c, q1_c, sv_c, quad, b0, b1, sfb);
            q0_c = q0_n;
            q1_c = q1_n;
            sv_c = sv_n;
        }

#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t const row = 2 * quad + (i & 1);
                int32_t const n = w * 16 + group + (i >= 2 ? 8 : 0);
                if (row < cnt) {
                    smem.stage.moe_red[warp][row][n] = acc[w][i];
                }
            }
        }
        if (tid < cnt) {
            smem.ctrl.rt[tid] = ws->route_tbl.g_routes[base_slot + tid];
        }
        __syncthreads();

        int32_t const total_pairs = cnt * (kTileN / 2);
        for (int32_t idx = tid; idx < total_pairs; idx += kPersistentThreads) {
            int32_t const row = idx >> 5;
            int32_t const p = idx & 31;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int kw = 0; kw < kPersistentWarps; ++kw) {
                float2 const v = *reinterpret_cast<float2 const*>(&smem.stage.moe_red[kw][row][p * 2]);
                s0 += v.x;
                s1 += v.y;
            }
            int32_t const rt = smem.ctrl.rt[row];
            *reinterpret_cast<float2*>(
                ws->fc2_partials + (static_cast<int64_t>(rt) * eff_sk + k_sp) * kLatentH +
                n_tile * kTileN + p * 2) = make_float2(s0, s1);
        }

        bool const is_last_for_tile = producer_barrier_arrive(
            &hdr->tile_cnt[n_tile].val, nullptr, expected_tile_arrivals, s_tag);
        if (tid == 0) smem.ctrl.flag = is_last_for_tile ? 1 : 0;
        __syncthreads();

        if (smem.ctrl.flag) {
            int32_t const col_base = n_tile * kTileN;
            for (int32_t m = 0; m < M; ++m) {
                float ss_local = 0.0f;
                if (tid < kTileN) {
                    int32_t const col = col_base + tid;
                    float y_val = 0.0f;
#pragma unroll
                    for (int32_t k = 0; k < kTopK; ++k) {
                        int32_t const rt = m * kTopK + k;
                        int32_t const eid = ws->topk_ids[rt];
                        float const tw = ws->topk_weights[rt];
                        if (static_cast<uint32_t>(eid) >= static_cast<uint32_t>(kExperts) || tw == 0.0f) continue;
                        float p_sum = 0.0f;
                        for (int32_t sp = 0; sp < eff_sk; ++sp) {
                            p_sum += ld_cg_f32(
                                ws->fc2_partials +
                                (static_cast<int64_t>(rt) * eff_sk + sp) * kLatentH + col);
                        }
                        y_val += bf16_round(bf16_round(p_sum) * tw);
                    }
                    y_val = bf16_round(y_val);
                    if (fc2_norm_w != nullptr) {
                        ws->y_pre[static_cast<int64_t>(m) * kLatentH + col] = y_val;
                        ss_local = y_val * y_val;
                    } else {
                        ws->y_normed[static_cast<int64_t>(m) * kLatentH + col] = __float2bfloat16_rn(y_val);
                    }
                }
                if (fc2_norm_w != nullptr) {
                    ss_local = warp_reduce_sum_f32(ss_local);
                    if (lane == 0) smem.stage.epilogue.tile_ss_w[warp] = ss_local;
                    __syncthreads();
                    if (tid == 0) {
                        ws->tile_ss[m * kDownNTiles + n_tile] =
                            smem.stage.epilogue.tile_ss_w[0] + smem.stage.epilogue.tile_ss_w[1];
                    }
                    __syncthreads();
                }
            }

            if (fc2_norm_w == nullptr) {
                (void)producer_barrier_arrive(
                    &hdr->phase_cnt[2].val, &hdr->phase_sense[2].val, kDownNTiles, s_tag);
            } else {
                bool const is_last_tile = producer_barrier_arrive(
                    &hdr->phase_cnt[2].val, nullptr, kDownNTiles, s_tag);
                if (tid == 0) smem.ctrl.flag = is_last_tile ? 1 : 0;
                __syncthreads();

                if (smem.ctrl.flag) {
                    // 12th n_tile CTA: compute ONLY inv_rms[0..M-1] (<0.2 us) and immediately release!
                    // fc2_norm is fused IN-REGISTER inside Phase 3B fc2_latent_proj!
                    for (int32_t m = warp; m < M; m += kPersistentWarps) {
                        float ss = (lane < kDownNTiles) ? ld_cg_f32(&ws->tile_ss[m * kDownNTiles + lane]) : 0.0f;
                        ss = warp_reduce_sum_f32(ss);
                        if (lane == 0) {
                            ws->inv_rms[m] =
                                rsqrtf(div_rn_f32(ss, static_cast<float>(kLatentH)) + fc2_norm_eps);
                        }
                    }
                    fence_acq_rel_gpu();
                    __syncthreads();
                    if (tid == 0) {
                        st_release_gpu_s32(&hdr->phase_sense[2].val, s_tag);
                    }
                    __syncthreads();
                }
            }
        }
    }

    if (num_groups == 0) {
        int32_t const total_vecs = M * (kLatentH / 8);
        int64_t const grid_stride = static_cast<int64_t>(num_ctas) * kPersistentThreads;
        for (int64_t v = static_cast<int64_t>(cta) * kPersistentThreads + tid;
             v < total_vecs;
             v += grid_stride) {
            int32_t const m = static_cast<int32_t>(v / (kLatentH / 8));
            int32_t const col = static_cast<int32_t>(v % (kLatentH / 8)) * 8;
            *reinterpret_cast<uint4*>(ws->y_normed + static_cast<int64_t>(m) * kLatentH + col) =
                make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<float4*>(ws->y_pre + static_cast<int64_t>(m) * kLatentH + col) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(ws->y_pre + static_cast<int64_t>(m) * kLatentH + col + 4) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (cta == 0 && tid < M) ws->inv_rms[tid] = 0.0f;
        arrive_and_wait_epoch(&hdr->phase_cnt[3].val, &hdr->phase_sense[3].val, num_ctas, s_tag);
    } else {
        consumer_barrier_wait(&hdr->phase_sense[2].val, s_tag);
    }

    // Load inv_rms[0..M-1] into SMEM once per CTA for in-register fc2_norm!
    if (fc2_norm_w != nullptr && tid < M) {
        smem.stage.epilogue.inv_rms[tid] = ld_cg_f32(&ws->inv_rms[tid]);
    }
    __syncthreads();

    // ========================================================================
    // PHASE 3B: Concurrent 384 fc2_latent (in-register fused fc2_norm!) +
    //           192 shared_down = 576 <= 752 CTAs in 1 SINGLE WAVE!
    // ========================================================================
    constexpr int32_t kPhase3bTasks = kFc2N8Blocks + (kFuseShared ? kShDownTasks : 0);
    uint8_t const* const yn_bytes = reinterpret_cast<uint8_t const*>(ws->y_normed);
    constexpr int64_t kLatRowBytes = static_cast<int64_t>(kLatentH) * 2;
    bool const fuse_norm = (fc2_norm_w != nullptr);

    for (int32_t task = cta; task < kPhase3bTasks; task += num_ctas) {
        if (task < kFc2N8Blocks) {
            int32_t const nb = task;
            int32_t const row_base = nb * 8;
            if constexpr (!kFc2Mxfp8) {
                if constexpr (kSmallM) {
                    bf16 const* const w2l_bf = reinterpret_cast<bf16 const*>(fc2_lat_w);
                    int32_t const hw = tid >> 4;  // 0..7
                    int32_t const l = tid & 15;   // 0..15
                    int32_t const row = row_base + hw;
                    uint32_t const half_mask = 0x0000FFFFu << (lane & 16);

                    float acc[kSmallMThreshold];
#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) acc[m] = 0.0f;

#pragma unroll
                    for (int32_t chunk = 0; chunk < 3; ++chunk) {
                        int32_t const k_col = chunk * 256 + l * 16;
                        u32x8 const wv = ld_global_evict_v8(
                            w2l_bf + static_cast<int64_t>(row) * kLatentH + k_col);
                        float wf_lo[8], wf_hi[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            wf_lo[i] = low_bf16(wv.v[i]);
                            wf_hi[i] = high_bf16(wv.v[i]);
                        }
#pragma unroll
                        for (int m = 0; m < kSmallMThreshold; ++m) {
                            if (m >= M) break;
                            u32x8 const xv = fuse_norm
                                ? load_normed_y_pre_v8(
                                      ws->y_pre + static_cast<int64_t>(m) * kLatentH,
                                      fc2_norm_w, smem.stage.epilogue.inv_rms[m], k_col)
                                : ld_global_coherent_v8(
                                      ws->y_normed + static_cast<int64_t>(m) * kLatentH + k_col);
                            float s = acc[m];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                s = fmaf(wf_lo[i], low_bf16(xv.v[i]), s);
                                s = fmaf(wf_hi[i], high_bf16(xv.v[i]), s);
                            }
                            acc[m] = s;
                        }
                    }

#pragma unroll
                    for (int m = 0; m < kSmallMThreshold; ++m) {
                        if (m >= M) break;
                        float val = acc[m];
                        val += __shfl_xor_sync(half_mask, val, 8);
                        val += __shfl_xor_sync(half_mask, val, 4);
                        val += __shfl_xor_sync(half_mask, val, 2);
                        val += __shfl_xor_sync(half_mask, val, 1);
                        if (l == 0) {
                            int64_t const out_idx = static_cast<int64_t>(m) * kModelH + row;
                            if constexpr (kFuseShared) {
                                ws->routed_out_buf[out_idx] = __float2bfloat16_rn(val);
                            } else {
                                if (residual != nullptr) {
                                    val = bf16_round(val) + __bfloat162float(residual[out_idx]);
                                }
                                out[out_idx] = __float2bfloat16_rn(val);
                            }
                        }
                    }
                } else {
                    // !kSmallM BF16 TC MMA with in-register fused fc2_norm!
                    uint8_t const* const w2l_bytes = reinterpret_cast<uint8_t const*>(fc2_lat_w);
                    int32_t const row_a = row_base + group;
                    int32_t const chunk_base = warp * 3;
                    float acc[2][4] = {};
#pragma unroll
                    for (int32_t step = 0; step < 3; ++step) {
                        int32_t const k_col = (chunk_base + step) * 64 + quad * 16;
                        int64_t const off = static_cast<int64_t>(k_col) * 2;
                        u32x8 const wa = ld_global_evict_v8(
                            w2l_bytes + static_cast<int64_t>(row_a) * kLatRowBytes + off);
                        if (fuse_norm) {
#pragma unroll
                            for (int32_t mt = 0; mt < 2; ++mt) {
                                if (mt * 8 < M) {
                                    int32_t const tok = min(mt * 8 + group, M - 1);
                                    u32x8 const xs = load_normed_y_pre_v8(
                                        ws->y_pre + static_cast<int64_t>(tok) * kLatentH,
                                        fc2_norm_w, smem.stage.epilogue.inv_rms[tok], k_col);
                                    float a0 = acc[mt][0], a1 = acc[mt][1], a2 = acc[mt][2], a3 = acc[mt][3];
#pragma unroll
                                    for (int32_t s = 0; s < 4; ++s) {
                                        bf16_mma_m16n8k16_half(a0, a1, a2, a3,
                                                               wa.v[2 * s], wa.v[2 * s + 1],
                                                               xs.v[2 * s], xs.v[2 * s + 1]);
                                    }
                                    acc[mt][0] = a0; acc[mt][1] = a1; acc[mt][2] = a2; acc[mt][3] = a3;
                                }
                            }
                        } else {
                            bf16_mma_chunk64_half_2mt(acc, wa, yn_bytes, kLatRowBytes, off, group, M);
                        }
                    }
#pragma unroll
                    for (int32_t mt = 0; mt < 2; ++mt) {
                        if (mt * 8 < M) {
                            int32_t const r0 = mt * 8 + quad * 2;
                            int32_t const r1 = r0 + 1;
                            if (r0 < M) smem.stage.epilogue.fc2_lat_red[warp][r0][group] = acc[mt][0];
                            if (r1 < M) smem.stage.epilogue.fc2_lat_red[warp][r1][group] = acc[mt][1];
                        }
                    }
                    __syncthreads();
                    int32_t const total_elems = M * 8;
                    for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                        int32_t const m = elem >> 3;
                        int32_t const c = elem & 7;
                        float val = smem.stage.epilogue.fc2_lat_red[0][m][c] +
                                    smem.stage.epilogue.fc2_lat_red[1][m][c] +
                                    smem.stage.epilogue.fc2_lat_red[2][m][c] +
                                    smem.stage.epilogue.fc2_lat_red[3][m][c];
                        int64_t const out_idx = static_cast<int64_t>(m) * kModelH + row_base + c;
                        if constexpr (kFuseShared) {
                            ws->routed_out_buf[out_idx] = __float2bfloat16_rn(val);
                        } else {
                            if (residual != nullptr) {
                                val = bf16_round(val) + __bfloat162float(residual[out_idx]);
                            }
                            out[out_idx] = __float2bfloat16_rn(val);
                        }
                    }
                    __syncthreads();
                }
            } else {
                // MXFP8 fc2_latent_proj with in-register fused fc2_norm!
                uint8_t const* const w2l_u8 = reinterpret_cast<uint8_t const*>(fc2_lat_w);
#pragma unroll
                for (int32_t pass = 0; pass < 2; ++pass) {
                    int32_t const local_r = warp * 2 + pass;
                    int32_t const row = row_base + local_r;
                    float wf_lo[16], wf_hi[16];
                    uint8_t sc = 127u;
                    if (lane < kUpKGroups) {
                        u32x8 const wb = ld_global_evict_v8(
                            w2l_u8 + static_cast<int64_t>(row) * kLatentH + static_cast<int64_t>(lane) * 32);
                        sc = ld_u8_nc(fc2_lat_s + static_cast<int64_t>(row) * kUpKGroups + lane);
                        unpack_e4m3x32_to_f32(wb, wf_lo, wf_hi);
                    }
                    for (int32_t m = 0; m < M; ++m) {
                        float v = 0.0f;
                        if (lane < kUpKGroups) {
                            float const dot = fuse_norm
                                ? dot32_f32w_normed_y_pre(
                                      wf_lo, wf_hi,
                                      ws->y_pre + static_cast<int64_t>(m) * kLatentH,
                                      fc2_norm_w, smem.stage.epilogue.inv_rms[m], lane * 32)
                                : dot32_f32w_bf16x<true>(
                                      wf_lo, wf_hi,
                                      ws->y_normed + static_cast<int64_t>(m) * kLatentH + lane * 32);
                            v = ue8m0_fma(dot, sc, 0.0f);
                        }
                        v = warp_reduce_sum_f32(v);
                        if (lane == 0) {
                            int64_t const out_idx = static_cast<int64_t>(m) * kModelH + row;
                            if constexpr (kFuseShared) {
                                ws->routed_out_buf[out_idx] = __float2bfloat16_rn(v);
                            } else {
                                if (residual != nullptr) {
                                    v = bf16_round(v) + __bfloat162float(residual[out_idx]);
                                }
                                out[out_idx] = __float2bfloat16_rn(v);
                            }
                        }
                    }
                }
            }

            if constexpr (kFuseShared) {
                int32_t const sd_idx = nb >> 1;
                bool const is_last3 = producer_barrier_arrive(
                    &hdr->splitk_cnt[kPhase3bSlotBase + sd_idx].val, nullptr, 3, s_tag);
                if (tid == 0) smem.ctrl.flag = is_last3 ? 1 : 0;
                __syncthreads();
                if (smem.ctrl.flag) {
                    shortcut_combine_16rows_store_v2(
                        ws->routed_out_buf, ws->shared_out_buf, residual, out, sd_idx, M);
                    __syncthreads();
                }
            }
        } else if constexpr (kFuseShared) {
            // Concurrent 192-CTA shared_down! Waits ONLY on shared_up (phase_sense[4]).
            int32_t const sd_idx = task - kFc2N8Blocks;
            consumer_barrier_wait(&hdr->phase_sense[4].val, s_tag);
            shortcut_shared_down_16rows_v2<kSmallM>(
                ws->shared_mid, sh_dn_w, sh_dn_s, ws->shared_out_buf, sd_idx, M);
            bool const is_last3 = producer_barrier_arrive(
                &hdr->splitk_cnt[kPhase3bSlotBase + sd_idx].val, nullptr, 3, s_tag);
            if (tid == 0) smem.ctrl.flag = is_last3 ? 1 : 0;
            __syncthreads();
            if (smem.ctrl.flag) {
                shortcut_combine_16rows_store_v2(
                    ws->routed_out_buf, ws->shared_out_buf, residual, out, sd_idx, M);
                __syncthreads();
            }
        }
    }

    epilogue_bump_epoch_and_trigger(hdr, num_ctas, s_tag, use_pdl);
}

// ============================================================================
// Persistent Per-Device State (Isolated Sync Header + L2-Pinned Work Scratch)
// ============================================================================
struct ShortcutPersistentState {
    int32_t device = -1;
    at::Tensor sync_buf;  // Pre-zeroed ONCE, NEVER aliased
    at::Tensor work_buf;  // Single contiguous L2-pinned arena
    // Indexed by [mode_idx (fc1_fp8<<1 | fc2_fp8)][smallM (0/1)][fuseShared (0/1)]
    int32_t grid_ctas[4][2][2] = {};
    int32_t grid_ctas_v2[4][2][2] = {};

    bool ensure(at::Tensor const& like) {
        int32_t const dev = like.device().index();
        if (device == dev && sync_buf.defined() && work_buf.defined()) {
            return true;
        }
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        c10::cuda::CUDAGuard guard(like.device());
        auto opts = torch::TensorOptions().dtype(torch::kByte).device(like.device());
        sync_buf = at::zeros({static_cast<int64_t>(sizeof(PersistentSyncHeader))}, opts);
        work_buf = at::empty({static_cast<int64_t>(sizeof(ShortcutWorkScratch))}, opts);
        device = dev;

#define QUERY_SC(IDX_, F1_, F2_)                                                                             \
    grid_ctas[IDX_][0][0] = query_persistent_ctas(                                                           \
        qf_persistent_shortcut_moe_kernel<F1_, F2_, false, false>, kPersistentThreads, 0, dev);              \
    grid_ctas[IDX_][1][0] = query_persistent_ctas(                                                           \
        qf_persistent_shortcut_moe_kernel<F1_, F2_, true, false>, kPersistentThreads, 0, dev);               \
    grid_ctas[IDX_][0][1] = query_persistent_ctas(                                                           \
        qf_persistent_shortcut_moe_kernel<F1_, F2_, false, true>, kPersistentThreads, 0, dev);               \
    grid_ctas[IDX_][1][1] = query_persistent_ctas(                                                           \
        qf_persistent_shortcut_moe_kernel<F1_, F2_, true, true>, kPersistentThreads, 0, dev);                \
    grid_ctas_v2[IDX_][0][0] = query_persistent_ctas_v2(                                                     \
        qf_persistent_shortcut_moe_v2_kernel<F1_, F2_, false, false>, kPersistentThreads, 0, dev);           \
    grid_ctas_v2[IDX_][1][0] = query_persistent_ctas_v2(                                                     \
        qf_persistent_shortcut_moe_v2_kernel<F1_, F2_, true, false>, kPersistentThreads, 0, dev);            \
    grid_ctas_v2[IDX_][0][1] = query_persistent_ctas_v2(                                                     \
        qf_persistent_shortcut_moe_v2_kernel<F1_, F2_, false, true>, kPersistentThreads, 0, dev);            \
    grid_ctas_v2[IDX_][1][1] = query_persistent_ctas_v2(                                                     \
        qf_persistent_shortcut_moe_v2_kernel<F1_, F2_, true, true>, kPersistentThreads, 0, dev)

        QUERY_SC(0, false, false);
        QUERY_SC(1, false, true);
        QUERY_SC(2, true, false);
        QUERY_SC(3, true, true);
#undef QUERY_SC

        (void)configure_persistent_l2_window(
            stream, dev, work_buf.data_ptr(), sizeof(ShortcutWorkScratch));
        return true;
    }
};

static ShortcutPersistentState g_sc_state;

template <bool kFc1Mxfp8, bool kFc2Mxfp8, bool kSmallM, bool kFuseShared>
inline void launch_shortcut_persistent(
        int32_t num_ctas,
        bool use_v2,
        cudaStream_t stream,
        bool pdl,
        bf16 const* x_ptr,
        bf16 const* gate_w_ptr,
        void const* bias_ptr,
        void const* fc1_w_ptr,
        uint8_t const* fc1_s_ptr,
        uint32_t const* w1_ptr,
        uint8_t const* w1_s_ptr,
        uint32_t const* w2_ptr,
        uint8_t const* w2_s_ptr,
        bf16 const* fc2_norm_ptr,
        void const* fc2_w_ptr,
        uint8_t const* fc2_s_ptr,
        bf16 const* sh_x_ptr,
        void const* sh_up_w_ptr,
        uint8_t const* sh_up_s_ptr,
        void const* sh_dn_w_ptr,
        uint8_t const* sh_dn_s_ptr,
        bf16 const* res_ptr,
        bf16* out_ptr,
        PersistentSyncHeader* hdr_ptr,
        ShortcutWorkScratch* ws_ptr,
        int32_t M,
        float clamp_limit,
        float inv_clamp_limit,
        float shared_clamp_limit,
        float inv_shared_clamp_limit,
        float fc2_norm_eps,
        float routed_scale,
        bool has_bias,
        bool bias_is_bf16,
        bool bias_on_logits,
        bool renormalize) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(num_ctas));
    cfg.blockDim = dim3(static_cast<unsigned>(kPersistentThreads));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    if (use_v2) {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg,
            qf_persistent_shortcut_moe_v2_kernel<kFc1Mxfp8, kFc2Mxfp8, kSmallM, kFuseShared>,
            x_ptr, gate_w_ptr, bias_ptr, fc1_w_ptr, fc1_s_ptr,
            w1_ptr, w1_s_ptr, w2_ptr, w2_s_ptr,
            fc2_norm_ptr, fc2_w_ptr, fc2_s_ptr,
            sh_x_ptr, sh_up_w_ptr, sh_up_s_ptr, sh_dn_w_ptr, sh_dn_s_ptr,
            res_ptr, out_ptr, hdr_ptr, ws_ptr, M,
            clamp_limit, inv_clamp_limit, shared_clamp_limit, inv_shared_clamp_limit,
            fc2_norm_eps, routed_scale, has_bias, bias_is_bf16,
            bias_on_logits, renormalize, pdl));
    } else {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg,
            qf_persistent_shortcut_moe_kernel<kFc1Mxfp8, kFc2Mxfp8, kSmallM, kFuseShared>,
            x_ptr, gate_w_ptr, bias_ptr, fc1_w_ptr, fc1_s_ptr,
            w1_ptr, w1_s_ptr, w2_ptr, w2_s_ptr,
            fc2_norm_ptr, fc2_w_ptr, fc2_s_ptr,
            sh_x_ptr, sh_up_w_ptr, sh_up_s_ptr, sh_dn_w_ptr, sh_dn_s_ptr,
            res_ptr, out_ptr, hdr_ptr, ws_ptr, M,
            clamp_limit, inv_clamp_limit, shared_clamp_limit, inv_shared_clamp_limit,
            fc2_norm_eps, routed_scale, has_bias, bias_is_bf16,
            bias_on_logits, renormalize, pdl));
    }
}

inline at::Tensor dispatch_shortcut_moe_impl(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& fc1_latent_w,
        const c10::optional<at::Tensor>& fc1_latent_scale,
        const at::Tensor& w1,
        const at::Tensor& w1_scale,
        const at::Tensor& w2,
        const at::Tensor& w2_scale,
        const c10::optional<at::Tensor>& fc2_norm_w,
        const at::Tensor& fc2_latent_w,
        const c10::optional<at::Tensor>& fc2_latent_scale,
        const c10::optional<at::Tensor>& shared_x,
        const c10::optional<at::Tensor>& shared_up_w,
        const c10::optional<at::Tensor>& shared_up_scale,
        const c10::optional<at::Tensor>& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& residual,
        const c10::optional<at::Tensor>& out_opt,
        double clamp_limit,
        double shared_clamp_limit,
        double fc2_norm_eps,
        bool renormalize,
        bool bias_on_logits,
        double routed_scale,
        bool pdl) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 &&
                    x.dim() == 2 && x.size(1) == kModelH,
                "qf_persistent_shortcut_moe: x must be contiguous CUDA BF16 [M, 3072]");
    int32_t const M = static_cast<int32_t>(x.size(0));
    TORCH_CHECK(M >= 1 && M <= kMaxM,
                "qf_persistent_shortcut_moe: M must be in 1..16");
    TORCH_CHECK(gate_w.is_cuda() && gate_w.device() == x.device() && gate_w.is_contiguous() &&
                    gate_w.dtype() == torch::kBFloat16 && gate_w.dim() == 2 &&
                    gate_w.size(0) == kExperts && gate_w.size(1) == kModelH,
                "qf_persistent_shortcut_moe: gate_w must be contiguous BF16 [512, 3072]");

    bool const fc1_is_mxfp8 = fc1_latent_scale.has_value() && fc1_latent_scale.value().defined();
    if (fc1_is_mxfp8) {
        const auto& s1l = fc1_latent_scale.value();
        TORCH_CHECK(fc1_latent_w.is_cuda() && fc1_latent_w.device() == x.device() &&
                        fc1_latent_w.is_contiguous() && fc1_latent_w.element_size() == 1 &&
                        fc1_latent_w.dim() == 2 && fc1_latent_w.size(0) == kLatentH &&
                        fc1_latent_w.size(1) == kModelH,
                    "qf_persistent_shortcut_moe: MXFP8 fc1_latent_w must be [768, 3072] fp8");
        TORCH_CHECK(s1l.is_cuda() && s1l.device() == x.device() && s1l.is_contiguous() &&
                        s1l.element_size() == 1 && s1l.dim() == 2 &&
                        s1l.size(0) == kLatentH && s1l.size(1) == kModelH / 32,
                    "qf_persistent_shortcut_moe: fc1_latent_scale must be [768, 96] ue8m0/uint8");
    } else {
        TORCH_CHECK(fc1_latent_w.is_cuda() && fc1_latent_w.device() == x.device() &&
                        fc1_latent_w.is_contiguous() && fc1_latent_w.dtype() == torch::kBFloat16 &&
                        fc1_latent_w.dim() == 2 && fc1_latent_w.size(0) == kLatentH &&
                        fc1_latent_w.size(1) == kModelH,
                    "qf_persistent_shortcut_moe: BF16 fc1_latent_w must be [768, 3072] bf16");
    }

    bool const fc2_is_mxfp8 = fc2_latent_scale.has_value() && fc2_latent_scale.value().defined();
    if (fc2_is_mxfp8) {
        const auto& s2l = fc2_latent_scale.value();
        TORCH_CHECK(fc2_latent_w.is_cuda() && fc2_latent_w.device() == x.device() &&
                        fc2_latent_w.is_contiguous() && fc2_latent_w.element_size() == 1 &&
                        fc2_latent_w.dim() == 2 && fc2_latent_w.size(0) == kModelH &&
                        fc2_latent_w.size(1) == kLatentH,
                    "qf_persistent_shortcut_moe: MXFP8 fc2_latent_w must be [3072, 768] fp8");
        TORCH_CHECK(s2l.is_cuda() && s2l.device() == x.device() && s2l.is_contiguous() &&
                        s2l.element_size() == 1 && s2l.dim() == 2 &&
                        s2l.size(0) == kModelH && s2l.size(1) == kLatentH / 32,
                    "qf_persistent_shortcut_moe: fc2_latent_scale must be [3072, 24] ue8m0/uint8");
    } else {
        TORCH_CHECK(fc2_latent_w.is_cuda() && fc2_latent_w.device() == x.device() &&
                        fc2_latent_w.is_contiguous() && fc2_latent_w.dtype() == torch::kBFloat16 &&
                        fc2_latent_w.dim() == 2 && fc2_latent_w.size(0) == kModelH &&
                        fc2_latent_w.size(1) == kLatentH,
                    "qf_persistent_shortcut_moe: BF16 fc2_latent_w must be [3072, 768] bf16");
    }

    TORCH_CHECK(w1.is_cuda() && w1.device() == x.device() && w1.is_contiguous() &&
                    w1.dtype() == torch::kInt32 && w1.size(0) == kExperts &&
                    w1.size(1) * w1.size(2) == kUpExpertWords,
                "qf_persistent_shortcut_moe: w1 must be Marlin-packed [512, 48, 8192] int32");
    TORCH_CHECK(w2.is_cuda() && w2.device() == x.device() && w2.is_contiguous() &&
                    w2.dtype() == torch::kInt32 && w2.size(0) == kExperts &&
                    w2.size(1) * w2.size(2) == kDownExpertWords,
                "qf_persistent_shortcut_moe: w2 must be Marlin-packed [512, 256, 1536] int32");
    TORCH_CHECK(w1_scale.is_cuda() && w1_scale.device() == x.device() && w1_scale.is_contiguous() &&
                    w1_scale.element_size() == 1 && w1_scale.size(0) == kExperts &&
                    w1_scale.size(1) * w1_scale.size(2) == static_cast<int64_t>(kUpKGroups) * kInter,
                "qf_persistent_shortcut_moe: w1_scale shape mismatch");
    TORCH_CHECK(w2_scale.is_cuda() && w2_scale.device() == x.device() && w2_scale.is_contiguous() &&
                    w2_scale.element_size() == 1 && w2_scale.size(0) == kExperts &&
                    w2_scale.size(1) * w2_scale.size(2) == static_cast<int64_t>(kDownKGroups) * kLatentH,
                "qf_persistent_shortcut_moe: w2_scale shape mismatch");

    void const* bias_ptr = nullptr;
    bool has_bias = false;
    bool bias_is_bf16 = false;
    if (correction_bias.has_value() && correction_bias.value().defined()) {
        const auto& b = correction_bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == x.device() && b.is_contiguous() &&
                        b.numel() == kExperts &&
                        (b.dtype() == torch::kFloat32 || b.dtype() == torch::kBFloat16),
                    "qf_persistent_shortcut_moe: correction_bias must be [512] fp32 or bf16");
        bias_ptr = b.data_ptr();
        has_bias = true;
        bias_is_bf16 = (b.dtype() == torch::kBFloat16);
    }

    bf16 const* fc2_norm_ptr = nullptr;
    if (fc2_norm_w.has_value() && fc2_norm_w.value().defined()) {
        const auto& nw = fc2_norm_w.value();
        TORCH_CHECK(nw.is_cuda() && nw.device() == x.device() && nw.is_contiguous() &&
                        nw.dtype() == torch::kBFloat16 && nw.numel() == kLatentH,
                    "qf_persistent_shortcut_moe: fc2_norm_w must be contiguous BF16 [768]");
        fc2_norm_ptr = reinterpret_cast<bf16 const*>(nw.data_ptr());
    }

    bool const fuse_shared = shared_up_w.has_value() && shared_up_w.value().defined() &&
                             shared_down_w.has_value() && shared_down_w.value().defined();
    bf16 const* sh_x_ptr = nullptr;
    void const* sh_up_w_ptr = nullptr;
    uint8_t const* sh_up_s_ptr = nullptr;
    void const* sh_dn_w_ptr = nullptr;
    uint8_t const* sh_dn_s_ptr = nullptr;
    if (fuse_shared) {
        const auto& sx = (shared_x.has_value() && shared_x.value().defined()) ? shared_x.value() : x;
        const auto& suw = shared_up_w.value();
        const auto& sdw = shared_down_w.value();
        TORCH_CHECK(sx.is_cuda() && sx.device() == x.device() && sx.is_contiguous() &&
                        sx.dtype() == torch::kBFloat16 && sx.sizes() == x.sizes(),
                    "qf_persistent_shortcut_moe_with_shared: shared_x must be contiguous BF16 [M, 3072]");
        bool const su_fp8 = shared_up_scale.has_value() && shared_up_scale.value().defined();
        bool const sd_fp8 = shared_down_scale.has_value() && shared_down_scale.value().defined();
        TORCH_CHECK(suw.is_cuda() && suw.device() == x.device() && suw.is_contiguous() &&
                        suw.dim() == 2 && suw.size(0) == kModelH && suw.size(1) == kModelH &&
                        (su_fp8 ? (suw.element_size() == 1) : (suw.dtype() == torch::kBFloat16)),
                    "qf_persistent_shortcut_moe_with_shared: invalid shared_up_w");
        TORCH_CHECK(sdw.is_cuda() && sdw.device() == x.device() && sdw.is_contiguous() &&
                        sdw.dim() == 2 && sdw.size(0) == kModelH && sdw.size(1) == kModelH &&
                        (sd_fp8 ? (sdw.element_size() == 1) : (sdw.dtype() == torch::kBFloat16)),
                    "qf_persistent_shortcut_moe_with_shared: invalid shared_down_w");
        sh_x_ptr = reinterpret_cast<bf16 const*>(sx.data_ptr());
        sh_up_w_ptr = suw.data_ptr();
        sh_dn_w_ptr = sdw.data_ptr();
        if (su_fp8) {
            const auto& sus = shared_up_scale.value();
            TORCH_CHECK(sus.is_cuda() && sus.device() == x.device() && sus.is_contiguous() &&
                            sus.element_size() == 1 && sus.dim() == 2 &&
                            sus.size(0) == kModelH && sus.size(1) == kModelH / 32,
                        "qf_persistent_shortcut_moe_with_shared: shared_up_scale must be [3072, 96] ue8m0/uint8");
            sh_up_s_ptr = reinterpret_cast<uint8_t const*>(sus.data_ptr());
        }
        if (sd_fp8) {
            const auto& sds = shared_down_scale.value();
            TORCH_CHECK(sds.is_cuda() && sds.device() == x.device() && sds.is_contiguous() &&
                            sds.element_size() == 1 && sds.dim() == 2 &&
                            sds.size(0) == kModelH && sds.size(1) == kModelH / 32,
                        "qf_persistent_shortcut_moe_with_shared: shared_down_scale must be [3072, 96] ue8m0/uint8");
            sh_dn_s_ptr = reinterpret_cast<uint8_t const*>(sds.data_ptr());
        }
    }

    bf16 const* res_ptr = nullptr;
    if (residual.has_value() && residual.value().defined()) {
        const auto& r = residual.value();
        TORCH_CHECK(r.is_cuda() && r.device() == x.device() && r.is_contiguous() &&
                        r.dtype() == torch::kBFloat16 && r.sizes() == x.sizes(),
                    "qf_persistent_shortcut_moe: residual must be contiguous BF16 [M, 3072]");
        res_ptr = reinterpret_cast<bf16 const*>(r.data_ptr());
    }

    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(g_sc_state.ensure(x),
                "qf_persistent_shortcut_moe: prealloc() must be called before CUDA graph capture");

    bool const small_m = (M <= kSmallMThreshold);
    int32_t const mode_idx = (fc1_is_mxfp8 ? 2 : 0) | (fc2_is_mxfp8 ? 1 : 0);
    bool const use_v2 = shortcut_v2_enabled() &&
                        (g_sc_state.grid_ctas_v2[mode_idx][small_m ? 1 : 0][fuse_shared ? 1 : 0] >= 1);
    int32_t const num_ctas = use_v2
        ? g_sc_state.grid_ctas_v2[mode_idx][small_m ? 1 : 0][fuse_shared ? 1 : 0]
        : g_sc_state.grid_ctas[mode_idx][small_m ? 1 : 0][fuse_shared ? 1 : 0];
    TORCH_CHECK(num_ctas >= 1,
                "qf_persistent_shortcut_moe: persistent occupancy residency guard failed (0 CTAs)");

    at::Tensor out;
    if (out_opt.has_value() && out_opt.value().defined()) {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.device() == x.device() && out.is_contiguous() &&
                        out.dtype() == torch::kBFloat16 && out.sizes() == x.sizes(),
                    "qf_persistent_shortcut_moe: invalid out tensor");
    } else {
        out = at::empty_like(x);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    auto* hdr_ptr = reinterpret_cast<PersistentSyncHeader*>(g_sc_state.sync_buf.data_ptr());
    auto* ws_ptr = reinterpret_cast<ShortcutWorkScratch*>(g_sc_state.work_buf.data_ptr());

    float const clim = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
    float const inv_clim = (clim > 0.0f) ? (1.0f / clim) : 0.0f;
    float const sclim = (shared_clamp_limit > 0.0) ? static_cast<float>(shared_clamp_limit) : 0.0f;
    float const inv_sclim = (sclim > 0.0f) ? (1.0f / sclim) : 0.0f;
    float const eps_f = static_cast<float>(fc2_norm_eps);
    float const rscale_f = static_cast<float>(routed_scale);

    auto const* x_ptr = reinterpret_cast<bf16 const*>(x.data_ptr());
    auto const* gw_ptr = reinterpret_cast<bf16 const*>(gate_w.data_ptr());
    void const* fc1_w_ptr = fc1_latent_w.data_ptr();
    uint8_t const* fc1_s_ptr = fc1_is_mxfp8 ? reinterpret_cast<uint8_t const*>(fc1_latent_scale.value().data_ptr()) : nullptr;
    auto const* w1_ptr = reinterpret_cast<uint32_t const*>(w1.data_ptr());
    auto const* w1_s_ptr = reinterpret_cast<uint8_t const*>(w1_scale.data_ptr());
    auto const* w2_ptr = reinterpret_cast<uint32_t const*>(w2.data_ptr());
    auto const* w2_s_ptr = reinterpret_cast<uint8_t const*>(w2_scale.data_ptr());
    void const* fc2_w_ptr = fc2_latent_w.data_ptr();
    uint8_t const* fc2_s_ptr = fc2_is_mxfp8 ? reinterpret_cast<uint8_t const*>(fc2_latent_scale.value().data_ptr()) : nullptr;
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

#define LAUNCH_SC_VARIANT(F1_, F2_, SM_, FS_)                                           \
    launch_shortcut_persistent<F1_, F2_, SM_, FS_>(                                     \
        num_ctas, use_v2, stream, pdl, x_ptr, gw_ptr, bias_ptr, fc1_w_ptr, fc1_s_ptr,   \
        w1_ptr, w1_s_ptr, w2_ptr, w2_s_ptr, fc2_norm_ptr, fc2_w_ptr, fc2_s_ptr,         \
        sh_x_ptr, sh_up_w_ptr, sh_up_s_ptr, sh_dn_w_ptr, sh_dn_s_ptr,                   \
        res_ptr, out_ptr, hdr_ptr, ws_ptr, M, clim, inv_clim, sclim, inv_sclim,         \
        eps_f, rscale_f, has_bias, bias_is_bf16, bias_on_logits, renormalize)

#define DISPATCH_SC_FLAGS(F1_, F2_)                                                     \
    if (!fuse_shared) {                                                                 \
        if (small_m) { LAUNCH_SC_VARIANT(F1_, F2_, true, false); }                      \
        else         { LAUNCH_SC_VARIANT(F1_, F2_, false, false); }                     \
    } else {                                                                            \
        if (small_m) { LAUNCH_SC_VARIANT(F1_, F2_, true, true); }                       \
        else         { LAUNCH_SC_VARIANT(F1_, F2_, false, true); }                      \
    }

    if (!fc1_is_mxfp8 && !fc2_is_mxfp8) {
        DISPATCH_SC_FLAGS(false, false);
    } else if (!fc1_is_mxfp8 && fc2_is_mxfp8) {
        DISPATCH_SC_FLAGS(false, true);
    } else if (fc1_is_mxfp8 && !fc2_is_mxfp8) {
        DISPATCH_SC_FLAGS(true, false);
    } else {
        DISPATCH_SC_FLAGS(true, true);
    }

#undef DISPATCH_SC_FLAGS
#undef LAUNCH_SC_VARIANT

    return out;
}

}  // namespace qf_persistent_shortcut

// ============================================================================
// Exported C++ Entrypoints (for bind.cpp)
// ============================================================================
bool qf_persistent_shortcut_moe_prealloc(
        const at::Tensor& like,
        int64_t max_m) {
    if (!like.is_cuda()) return false;
    (void)max_m;
    return qf_persistent_shortcut::g_sc_state.ensure(like);
}

// Existing 100% backward-compatible entrypoint.
at::Tensor qf_persistent_shortcut_moe(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& fc1_latent_w,
        const c10::optional<at::Tensor>& fc1_latent_scale,
        const at::Tensor& w1,
        const at::Tensor& w1_scale,
        const at::Tensor& w2,
        const at::Tensor& w2_scale,
        const c10::optional<at::Tensor>& fc2_norm_w,
        const at::Tensor& fc2_latent_w,
        const c10::optional<at::Tensor>& fc2_latent_scale,
        const c10::optional<at::Tensor>& residual,
        const c10::optional<at::Tensor>& out_opt,
        double clamp_limit,
        double fc2_norm_eps,
        bool renormalize,
        bool bias_on_logits,
        double routed_scale,
        bool pdl) {
    return qf_persistent_shortcut::dispatch_shortcut_moe_impl(
        x, gate_w, correction_bias,
        fc1_latent_w, fc1_latent_scale,
        w1, w1_scale, w2, w2_scale,
        fc2_norm_w, fc2_latent_w, fc2_latent_scale,
        c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
        residual, out_opt,
        clamp_limit, clamp_limit, fc2_norm_eps,
        renormalize, bias_on_logits, routed_scale, pdl);
}

// New fused Dense Shared Expert entrypoint (NemoChonk-Nano):
// Runs BF16 or MXFP8 shared_up + clamped_relu2 concurrently in Phase 1 and fuses
// shared_down directly into Phase 3B fc2_latent_proj registers!
at::Tensor qf_persistent_shortcut_moe_with_shared(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& fc1_latent_w,
        const c10::optional<at::Tensor>& fc1_latent_scale,
        const at::Tensor& w1,
        const at::Tensor& w1_scale,
        const at::Tensor& w2,
        const at::Tensor& w2_scale,
        const c10::optional<at::Tensor>& fc2_norm_w,
        const at::Tensor& fc2_latent_w,
        const c10::optional<at::Tensor>& fc2_latent_scale,
        const c10::optional<at::Tensor>& shared_x,
        const at::Tensor& shared_up_w,
        const c10::optional<at::Tensor>& shared_up_scale,
        const at::Tensor& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& residual,
        const c10::optional<at::Tensor>& out_opt,
        double clamp_limit,
        double shared_clamp_limit,
        double fc2_norm_eps,
        bool renormalize,
        bool bias_on_logits,
        double routed_scale,
        bool pdl) {
    return qf_persistent_shortcut::dispatch_shortcut_moe_impl(
        x, gate_w, correction_bias,
        fc1_latent_w, fc1_latent_scale,
        w1, w1_scale, w2, w2_scale,
        fc2_norm_w, fc2_latent_w, fc2_latent_scale,
        shared_x, shared_up_w, shared_up_scale, shared_down_w, shared_down_scale,
        residual, out_opt,
        clamp_limit, shared_clamp_limit, fc2_norm_eps,
        renormalize, bias_on_logits, routed_scale, pdl);
}
