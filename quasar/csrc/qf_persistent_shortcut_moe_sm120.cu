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
constexpr int32_t kMaxSharedInter = 4096;  // Supports shared_inter in {3072, 4096} (NemoChonk-Nano uses 4096)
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
//   - v2 (4 CTAs/SM = 752 CTAs): 256 Router + 192 fc1_latent (zero split-K!) + 192/256 shared_up
//     = 640 (S=3072) or 704 (S=4096) <= 752 CTAs concurrently in Wave 0; 640 FC1 tasks in 1 single
//     wave; in-register fc2_norm + 384 fc2_latent + 192 shared_down = 576 <= 752 CTAs in Phase 3B!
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
constexpr int32_t kFc1KSplitsV3Mxfp8 = 3;                // 24 K128 chunks / 3 splits = 8 chunks/CTA = 2/warp exact
constexpr int32_t kFc1TasksV3Mxfp8 = (kLatentH / 16) * kFc1KSplitsV3Mxfp8;  // 48 * 3 = 144 CTAs
constexpr int32_t kFc2N8Blocks = kModelH / 8;            // 384
constexpr int32_t kFc2N16Blocks = kModelH / 16;          // 192 (v3 zero-buffer register-fused Phase 3B)
constexpr int32_t kMaxShUpTasks = kMaxSharedInter / 16;  // up to 256 (16 rows/CTA: 192 for 3072, 256 for 4096)
constexpr int32_t kShDownTasks = kModelH / 16;           // 192 (16 rows/CTA for concurrent Phase 3B shared_down)
constexpr int32_t kPhase3bV3ShTasks = kFc2N16Blocks * 2; // 384 (M>=2: 192 N16 x 2 K-halves; M==1: 384 N8 blocks)
constexpr int32_t kPhase3bSlotBase = 128;                // splitk_cnt[128..319], disjoint from Phase 0 [0..55]

inline bool shortcut_v2_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("QUASAR_PERSISTENT_SHORTCUT_V2");
        if (!env || env[0] == '\0') {
            cached = 1;
        } else {
            cached = (env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N') ? 1 : 0;
        }
    }
    return cached != 0;
}

inline bool shortcut_v3_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("QUASAR_PERSISTENT_SHORTCUT_V3");
        if (!env || env[0] == '\0') {
            cached = 1;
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
// L2-Pinned Contiguous Work Scratch (~3.82 MiB << 32 MiB L2 persist window)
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
    alignas(256) bf16 shared_mid[kMaxM * kMaxSharedInter];
    alignas(256) bf16 routed_out_buf[kMaxM * kModelH];
    alignas(256) bf16 shared_out_buf[kMaxM * kModelH];
    // v3 L2-pinned MMA-ready K128 MXFP8 activation buffers (~177 KiB total):
    alignas(256) uint8_t x_model_q[kMaxM * kModelH];
    alignas(256) uint8_t x_model_sf[kMaxM * (kModelH / 32)];
    alignas(256) uint8_t sh_x_q[kMaxM * kModelH];
    alignas(256) uint8_t sh_x_sf[kMaxM * (kModelH / 32)];
    alignas(256) uint8_t y_norm_q[kMaxM * kLatentH];
    alignas(256) uint8_t y_norm_sf[kMaxM * (kLatentH / 32)];
    alignas(256) uint8_t shared_mid_q[kMaxM * kMaxSharedInter];
    alignas(256) uint8_t shared_mid_sf[kMaxM * (kMaxSharedInter / 32)];
    // v3 L2-pinned Phase 3B parallel combine buffers (~576 KiB total, atomic-free 3-way arrival):
    //   - phase3b_fc2_f32: [M, 3072] FP32 partial from fc2_latent CTAs (0..191)
    //   - phase3b_sh_f32[0..1]: [2, M, 3072] FP32 partials from concurrent shared_down CTAs (192..575)
    alignas(256) float phase3b_fc2_f32[kMaxM * kModelH];
    alignas(256) float phase3b_sh_f32[2][kMaxM * kModelH];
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
        struct {
            float red[kPersistentWarps][kMaxM][16];              // 4,096 B (v3 register-fused N16 Phase 3B)
            float inv_rms[kMaxM];                                //    64 B
            float tile_ss_w[kPersistentWarps];                   //    16 B
        } epilogue_v3;
    } stage;
};
static_assert(sizeof(ShortcutSmem) <= 8752,
              "ShortcutSmem exceeds 8,752 B peak cap for GB202 4-CTA/SM (752 CTAs)");
static_assert(sizeof(ShortcutSmem) <= kV2SmemCapBytes,
              "ShortcutSmem exceeds GB202 4-CTA/SM 16 KiB SMEM limit");
static_assert(sizeof(ShortcutSmem) <= kPersistentSmemCapBytes,
              "ShortcutSmem exceeds GB202 3-CTA/SM 32 KiB SMEM limit");

// 128-bit streaming load hint (ld.global.cs) for read-once BF16 inputs (e.g. residual,
// distinct shared_x during K128 quant) so they do not pollute L1/L2 scratch residency.
__device__ __forceinline__ uint4 ld_global_cs_u4(void const* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#else
    v = *reinterpret_cast<uint4 const*>(ptr);
#endif
    return v;
}

// ============================================================================
// SM120 Native Hardware W4A8 (`mxf8f6f4`) & MXFP8 Math Helpers
// ============================================================================
template <int kBidA, int kBidB>
__device__ __forceinline__ void mma_mxf8f6f4_e4m3_e4m3(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint16_t bidA = static_cast<uint16_t>(kBidA);
    constexpr uint16_t bidB = static_cast<uint16_t>(kBidB);
    constexpr uint16_t tid0 = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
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

// 4-lane quad in-register 4x4 transpose: turns 4 lanes each holding words [0..3] of block `t`
// into 4 lanes each holding word `t` of blocks [0..3] (zero SMEM needed for MXFP8 TC weights!).
__device__ __forceinline__ void transpose_quad_4x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, int32_t t) {
    uint32_t const p0 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? r0 : r1, 1);
    uint32_t const p1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? r2 : r3, 1);
    if (t & 1) { r0 = p0; r2 = p1; } else { r1 = p0; r3 = p1; }
    uint32_t const p2 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? r0 : r2, 2);
    uint32_t const p3 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? r1 : r3, 2);
    if (t & 2) { r0 = p2; r1 = p3; } else { r2 = p2; r3 = p3; }
}

template <bool kSmallM>
__device__ __forceinline__ void mxfp8_mma_k128(
        float (&acc)[kSmallM ? 1 : 2][4],
        uint8_t const* __restrict__ w_u8,
        uint8_t const* __restrict__ w_s,
        uint8_t const* __restrict__ x_q,
        uint8_t const* __restrict__ x_sf,
        int32_t row_a,
        int32_t row_b,
        int32_t K,
        int32_t q_idx,
        int32_t group,
        int32_t quad,
        int32_t M) {
    constexpr int32_t kMT = kSmallM ? 1 : 2;
    int32_t const k_blocks = K >> 5;
    int64_t const w_off = static_cast<int64_t>(q_idx) * 128 + quad * 32;
    u32x8 w_lo = ld_global_evict_v8(w_u8 + static_cast<int64_t>(row_a) * K + w_off);
    u32x8 w_hi = ld_global_evict_v8(w_u8 + static_cast<int64_t>(row_b) * K + w_off);
    int32_t const s_row = (quad & 1) ? row_b : row_a;
    uint32_t const sfa = ld_u32_nc(w_s + static_cast<int64_t>(s_row) * k_blocks + q_idx * 4);

    transpose_quad_4x4(w_lo.v[0], w_lo.v[1], w_lo.v[2], w_lo.v[3], quad);
    transpose_quad_4x4(w_lo.v[4], w_lo.v[5], w_lo.v[6], w_lo.v[7], quad);
    transpose_quad_4x4(w_hi.v[0], w_hi.v[1], w_hi.v[2], w_hi.v[3], quad);
    transpose_quad_4x4(w_hi.v[4], w_hi.v[5], w_hi.v[6], w_hi.v[7], quad);

#pragma unroll
    for (int32_t mt = 0; mt < kMT; ++mt) {
        if (mt * 8 < M) {
            int32_t const tok = min(mt * 8 + group, M - 1);
            u32x8 const xv = ld_global_coherent_v8(
                x_q + static_cast<int64_t>(tok) * K + w_off);
            uint32_t const sfb = ld_u32_coherent(
                x_sf + static_cast<int64_t>(tok) * k_blocks + q_idx * 4);
            mma_mxf8f6f4_e4m3_e4m3<0, 0>(acc[mt], w_lo.v[0], w_hi.v[0], w_lo.v[4], w_hi.v[4], xv.v[0], xv.v[4], sfa, sfb);
            mma_mxf8f6f4_e4m3_e4m3<1, 1>(acc[mt], w_lo.v[1], w_hi.v[1], w_lo.v[5], w_hi.v[5], xv.v[1], xv.v[5], sfa, sfb);
            mma_mxf8f6f4_e4m3_e4m3<2, 2>(acc[mt], w_lo.v[2], w_hi.v[2], w_lo.v[6], w_hi.v[6], xv.v[2], xv.v[6], sfa, sfb);
            mma_mxf8f6f4_e4m3_e4m3<3, 3>(acc[mt], w_lo.v[3], w_hi.v[3], w_lo.v[7], w_hi.v[7], xv.v[3], xv.v[7], sfa, sfb);
        }
    }
}

template <bool kSmallM>
__device__ __forceinline__ void bf16_mma_chunk64_mt(
        float (&acc)[kSmallM ? 1 : 2][4],
        u32x8 const& wa,
        u32x8 const& wb,
        uint8_t const* x_base,
        int64_t x_row_bytes,
        int64_t k_off_bytes,
        int32_t group,
        int32_t M) {
    constexpr int32_t kMT = kSmallM ? 1 : 2;
#pragma unroll
    for (int32_t mt = 0; mt < kMT; ++mt) {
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

// Cooperative 4-lane quad quantization of 32 FP32 values (8/lane) into one K32 sub-block
// (`q_idx`, `sub` in 0..3) of an MMA-ready K128 row. Must be called convergently across warp.
__device__ __forceinline__ void quant_f32x8_to_mxfp8_mma_slot(
        float const (&v)[8],
        uint8_t* __restrict__ dst_q_row,
        uint8_t* __restrict__ dst_sf_row,
        int32_t q_idx,
        int32_t sub,
        int32_t lane,
        int32_t lane4,
        bool active) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        amax = fmaxf(amax, fabsf(v[j]));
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
    uint32_t const q_lo = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
    uint32_t const q_hi = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);

    int32_t const quad_base = lane & ~3;
    uint32_t const b0_even = __shfl_sync(0xFFFFFFFFu, q_lo, quad_base + (lane4 >> 1));
    uint32_t const b0_odd  = __shfl_sync(0xFFFFFFFFu, q_hi, quad_base + (lane4 >> 1));
    uint32_t const b0 = (lane4 & 1) ? b0_odd : b0_even;
    uint32_t const b1_even = __shfl_sync(0xFFFFFFFFu, q_lo, quad_base + 2 + (lane4 >> 1));
    uint32_t const b1_odd  = __shfl_sync(0xFFFFFFFFu, q_hi, quad_base + 2 + (lane4 >> 1));
    uint32_t const b1 = (lane4 & 1) ? b1_odd : b1_even;

    if (active) {
        int64_t const base = static_cast<int64_t>(q_idx) * 128 + lane4 * 32 + sub * 4;
        *reinterpret_cast<uint32_t*>(dst_q_row + base) = b0;
        *reinterpret_cast<uint32_t*>(dst_q_row + base + 16) = b1;
        if (lane4 == 0) {
            dst_sf_row[q_idx * 4 + sub] = sf_u8;
        }
    }
}

// Cooperative 4-lane quad quantization of 128 contiguous BF16 elements (4 K32 blocks) into
// MMA-ready K128 layout (`dst_q_row` + `dst_sf_row`) with coalesced uint4 + uint32 stores.
__device__ __forceinline__ void quant_bf16_k128_to_mxfp8_mma(
        bf16 const* __restrict__ src_row,
        uint8_t* __restrict__ dst_q_row,
        uint8_t* __restrict__ dst_sf_row,
        int32_t q_idx,
        int32_t lane,
        int32_t lane4,
        bool active,
        bool streaming_src = false) {
    int32_t const quad_base = lane & ~3;
    uint32_t b0[4];
    uint32_t b1[4];
    uint32_t sf_packed = 0u;
#pragma unroll
    for (int32_t sub = 0; sub < 4; ++sub) {
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            bf16 const* const src_ptr =
                src_row + static_cast<int64_t>(q_idx) * 128 + sub * 32 + lane4 * 8;
            raw = streaming_src ? ld_global_cs_u4(src_ptr)
                                : *reinterpret_cast<uint4 const*>(src_ptr);
        }
        float const f0 = low_bf16(raw.x), f1 = high_bf16(raw.x);
        float const f2 = low_bf16(raw.y), f3 = high_bf16(raw.y);
        float const f4 = low_bf16(raw.z), f5 = high_bf16(raw.z);
        float const f6 = low_bf16(raw.w), f7 = high_bf16(raw.w);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                           fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t sf_u8;
        float inv_scale;
        compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);
        sf_packed |= (static_cast<uint32_t>(sf_u8) << (sub * 8));

        uint16_t const q01 = cvt_f32x2_to_e4m3x2(f0 * inv_scale, f1 * inv_scale);
        uint16_t const q23 = cvt_f32x2_to_e4m3x2(f2 * inv_scale, f3 * inv_scale);
        uint16_t const q45 = cvt_f32x2_to_e4m3x2(f4 * inv_scale, f5 * inv_scale);
        uint16_t const q67 = cvt_f32x2_to_e4m3x2(f6 * inv_scale, f7 * inv_scale);
        uint32_t const q_lo = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
        uint32_t const q_hi = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);

        uint32_t const b0_even = __shfl_sync(0xFFFFFFFFu, q_lo, quad_base + (lane4 >> 1));
        uint32_t const b0_odd  = __shfl_sync(0xFFFFFFFFu, q_hi, quad_base + (lane4 >> 1));
        b0[sub] = (lane4 & 1) ? b0_odd : b0_even;
        uint32_t const b1_even = __shfl_sync(0xFFFFFFFFu, q_lo, quad_base + 2 + (lane4 >> 1));
        uint32_t const b1_odd  = __shfl_sync(0xFFFFFFFFu, q_hi, quad_base + 2 + (lane4 >> 1));
        b1[sub] = (lane4 & 1) ? b1_odd : b1_even;
    }
    if (active) {
        int64_t const base = static_cast<int64_t>(q_idx) * 128 + lane4 * 32;
        *reinterpret_cast<uint4*>(dst_q_row + base) = make_uint4(b0[0], b0[1], b0[2], b0[3]);
        *reinterpret_cast<uint4*>(dst_q_row + base + 16) = make_uint4(b1[0], b1[1], b1[2], b1[3]);
        if (lane4 == 0) {
            *reinterpret_cast<uint32_t*>(dst_sf_row + q_idx * 4) = sf_packed;
        }
    }
}

__device__ __forceinline__ float dot32_e4m3w_f32x(
        u32x8 const& wb, float const (&xf_lo)[16], float const (&xf_hi)[16]) {
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t h0, h1;
        e4m3x4_to_f16x4(wb.v[j], h0, h1);
        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
        dot = fmaf(f0.x, xf_lo[2 * j], dot);
        dot = fmaf(f0.y, xf_hi[2 * j], dot);
        dot = fmaf(f1.x, xf_lo[2 * j + 1], dot);
        dot = fmaf(f1.y, xf_hi[2 * j + 1], dot);
    }
    return dot;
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
// Fused Dense Shared Expert Helpers (NemoChonk-Nano: 3072 -> S in {3072, 4096} ClampedReLU^2 -> 3072)
// ============================================================================
// Computes 16 rows of shared_up (`shared_x [M, 3072] @ sh_up_w [shared_inter, 3072]^T`) + clamped_relu2.
// 4 warps/CTA = 4 rows/warp (2 low-register passes of 2 rows, supports both BF16 & MXFP8!).
template <bool kSmallM>
__device__ __forceinline__ void shortcut_shared_up_task(
        bf16 const* __restrict__ shared_x,
        void const* __restrict__ sh_up_w,
        uint8_t const* __restrict__ sh_up_s,
        bf16* __restrict__ shared_mid,
        int32_t sh_t,
        int32_t M,
        int32_t shared_inter,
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
                shared_mid[static_cast<int64_t>(m) * shared_inter + r0] = __float2bfloat16_rn(c0);
                shared_mid[static_cast<int64_t>(m) * shared_inter + r1] = __float2bfloat16_rn(c1);
            }
        }
    }
}

// Computes 8 rows of shared_down (`shared_mid [M, shared_inter] @ sh_dn_w [3072, shared_inter]^T`)
// and fuses directly with routed_out[m][0..7] (+ optional residual) into out[m, row_base..+7]!
template <bool kSmallM>
__device__ __forceinline__ void shortcut_shared_down_and_store(
        bf16 const* __restrict__ shared_mid,
        void const* __restrict__ sh_dn_w,
        uint8_t const* __restrict__ sh_dn_s,
        float const (&routed_smem)[kMaxM][8],
        bf16 const* __restrict__ residual,
        bf16* __restrict__ out,
        int32_t row_base,
        int32_t M,
        int32_t shared_inter) {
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
            bf16 const* w_bf = reinterpret_cast<bf16 const*>(sh_dn_w) + static_cast<int64_t>(row) * shared_inter;
            for (int32_t col = lane * 16; col < shared_inter; col += 512) {
                u32x8 const wv = ld_global_evict_v8(w_bf + col);
                float wf_lo[8], wf_hi[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    wf_lo[i] = low_bf16(wv.v[i]);
                    wf_hi[i] = high_bf16(wv.v[i]);
                }
                bf16 const* sm_ptr = shared_mid + col;
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    u32x8 const xv = ld_global_coherent_v8(sm_ptr);
                    sm_ptr += shared_inter;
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
            int32_t const sh_blocks = shared_inter >> 5;  // 96 (S=3072) or 128 (S=4096)
            uint8_t const* w_u8 = reinterpret_cast<uint8_t const*>(sh_dn_w) + static_cast<int64_t>(row) * shared_inter;
            uint8_t const* s_row = sh_dn_s + static_cast<int64_t>(row) * sh_blocks;
            for (int32_t blk_base = 0; blk_base < sh_blocks; blk_base += 32) {
                int32_t const blk = blk_base + lane;
                u32x8 const wb = ld_global_evict_v8(w_u8 + static_cast<int64_t>(blk) * 32);
                uint8_t const sc = ld_u8_nc(s_row + blk);
                float wf_lo[16], wf_hi[16];
                unpack_e4m3x32_to_f32(wb, wf_lo, wf_hi);
                bf16 const* sm_ptr = shared_mid + blk * 32;
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const d = dot32_f32w_bf16x<true>(wf_lo, wf_hi, sm_ptr);
                    sm_ptr += shared_inter;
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
        int32_t shared_inter,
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
    int32_t const sh_up_tasks = kFuseShared ? (shared_inter >> 4) : 0;
    int32_t const total_phase1_tasks = total_fc1_tasks + sh_up_tasks;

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
                    shared_x, sh_up_w, sh_up_s, ws->shared_mid, sh_t, M, shared_inter,
                    shared_clamp_limit, inv_shared_clamp_limit);
                (void)producer_barrier_arrive(
                    &hdr->phase_cnt[4].val, &hdr->phase_sense[4].val, sh_up_tasks, s_tag);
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
                residual, out, row_base, M, shared_inter);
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
        int32_t M,
        int32_t shared_inter) {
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
            bf16 const* w_bf0 = reinterpret_cast<bf16 const*>(sh_dn_w) + static_cast<int64_t>(r0) * shared_inter;
            bf16 const* w_bf1 = w_bf0 + shared_inter;
            for (int32_t col = lane * 16; col < shared_inter; col += 512) {
                u32x8 const wv0 = ld_global_evict_v8(w_bf0 + col);
                u32x8 const wv1 = ld_global_evict_v8(w_bf1 + col);
                float w0_lo[8], w0_hi[8], w1_lo[8], w1_hi[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w0_lo[i] = low_bf16(wv0.v[i]); w0_hi[i] = high_bf16(wv0.v[i]);
                    w1_lo[i] = low_bf16(wv1.v[i]); w1_hi[i] = high_bf16(wv1.v[i]);
                }
                bf16 const* sm_ptr = shared_mid + col;
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    u32x8 const xv = ld_global_coherent_v8(sm_ptr);
                    sm_ptr += shared_inter;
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
            int32_t const sh_blocks = shared_inter >> 5;  // 96 (S=3072) or 128 (S=4096)
            uint8_t const* w_u8_0 = reinterpret_cast<uint8_t const*>(sh_dn_w) + static_cast<int64_t>(r0) * shared_inter;
            uint8_t const* w_u8_1 = w_u8_0 + shared_inter;
            uint8_t const* s_u8_0 = sh_dn_s + static_cast<int64_t>(r0) * sh_blocks;
            uint8_t const* s_u8_1 = s_u8_0 + sh_blocks;
            for (int32_t blk_base = 0; blk_base < sh_blocks; blk_base += 32) {
                int32_t const blk = blk_base + lane;
                u32x8 const wb0 = ld_global_evict_v8(w_u8_0 + static_cast<int64_t>(blk) * 32);
                uint8_t const sc0 = ld_u8_nc(s_u8_0 + blk);
                float w0_lo[16], w0_hi[16];
                unpack_e4m3x32_to_f32(wb0, w0_lo, w0_hi);
                bf16 const* sm_ptr = shared_mid + blk * 32;
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const d0 = dot32_f32w_bf16x<true>(w0_lo, w0_hi, sm_ptr);
                    sm_ptr += shared_inter;
                    acc0[m] = ue8m0_fma(d0, sc0, acc0[m]);
                }

                u32x8 const wb1 = ld_global_evict_v8(w_u8_1 + static_cast<int64_t>(blk) * 32);
                uint8_t const sc1 = ld_u8_nc(s_u8_1 + blk);
                float w1_lo[16], w1_hi[16];
                unpack_e4m3x32_to_f32(wb1, w1_lo, w1_hi);
                sm_ptr = shared_mid + blk * 32;
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    float const d1 = dot32_f32w_bf16x<true>(w1_lo, w1_hi, sm_ptr);
                    sm_ptr += shared_inter;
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
        asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(r_u16) : "l"(routed_out_buf + off) : "memory");
        asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(s_u16) : "l"(shared_out_buf + off) : "memory");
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
//   - Wave-0 zero-split-K concurrency: 256 router + 192 fc1_latent + 192/256 shared_up = 640/704 <= 752!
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
        int32_t shared_inter,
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
    //   256 router + 192 fc1_latent + 192/256 shared_up = 640 (S=3072) or 704 (S=4096) <= 752 CTAs!
    //   When num_ctas >= total_phase0_tasks and kFuseShared, pin shared_up to the TOP sh_up_tasks CTAs
    //   [num_ctas - sh_up_tasks, num_ctas) so CTAs [0, num_ctas - sh_up_tasks) enter Phase 1
    //   immediately upon Router + fc1_latent completion with ZERO waiting on shared_up!
    // ========================================================================
    constexpr int32_t kRouterTasks = kSmallM ? kRouterTasksSmall : kRouterTasksMid;
    constexpr int32_t kFastPhase0Tasks = kRouterTasks + kFc1TasksV2;    // 448 (kSmallM) or 320 (!kSmallM)
    int32_t const sh_up_tasks = kFuseShared ? (shared_inter >> 4) : 0;  // 192 (S=3072) or 256 (S=4096)
    int32_t const total_phase0_tasks = kFastPhase0Tasks + sh_up_tasks;  // up to 704 (kSmallM) or 576 (!kSmallM)

    uint8_t const* const x_bytes = reinterpret_cast<uint8_t const*>(x);
    constexpr int64_t kModelRowBytes = static_cast<int64_t>(kModelH) * 2;
    bool const pinned_wave0 = kFuseShared && (num_ctas >= total_phase0_tasks);
    int32_t const sh_cta_base = num_ctas - sh_up_tasks;
    int32_t const fast_phase1_static = pinned_wave0 ? sh_cta_base : (kFuseShared ? 0 : num_ctas);

    int32_t const p0_iters = pinned_wave0
        ? 1
        : ((cta < total_phase0_tasks) ? ((total_phase0_tasks - 1 - cta) / num_ctas + 1) : 0);
    for (int32_t p0_i = 0; p0_i < p0_iters; ++p0_i) {
        int32_t task;
        if (pinned_wave0) {
            if (cta < kFastPhase0Tasks) {
                task = cta;
            } else if (cta >= sh_cta_base) {
                task = kFastPhase0Tasks + (cta - sh_cta_base);
            } else {
                break;  // Free CTAs [448..sh_cta_base-1] jump straight to Phase 1 wait!
            }
        } else {
            task = cta + p0_i * num_ctas;
            if (task >= total_phase0_tasks) break;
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
            // Wave-0 Concurrent 192/256-CTA shared_up + clamped_relu2!
            int32_t const sh_t = task - kFastPhase0Tasks;
            shortcut_shared_up_task<kSmallM>(
                shared_x, sh_up_w, sh_up_s, ws->shared_mid, sh_t, M, shared_inter,
                shared_clamp_limit, inv_shared_clamp_limit);
            (void)producer_barrier_arrive(
                &hdr->phase_cnt[4].val, &hdr->phase_sense[4].val, sh_up_tasks, s_tag);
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
                ws->shared_mid, sh_dn_w, sh_dn_s, ws->shared_out_buf, sd_idx, M, shared_inter);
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

// Atomic-free 3-way arrival Phase 3B combine helper (exact FP32 sum + streaming `.cs`
// residual load + coalesced `uint4` BF16 stores; zero extra SMEM).
__device__ __forceinline__ void shortcut_v3_combine_16cols(
        float const* __restrict__ fc2_buf,
        float const* __restrict__ sh_buf0,
        float const* __restrict__ sh_buf1,
        bf16 const* __restrict__ residual,
        bf16* __restrict__ out,
        int32_t nb,
        int32_t M,
        bool use_tc_dense) {
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const row_base = nb * 16;
    if (use_tc_dense) {
        int32_t const total_u4 = M * 2;
        for (int32_t v = tid; v < total_u4; v += kPersistentThreads) {
            int32_t const m = v >> 1;
            int32_t const c0 = (v & 1) * 8;
            int64_t const out_off = static_cast<int64_t>(m) * kModelH + row_base + c0;
            float4 const r0 = ld_cg_v4_f32(fc2_buf + out_off);
            float4 const r1 = ld_cg_v4_f32(fc2_buf + out_off + 4);
            float4 const s0a = ld_cg_v4_f32(sh_buf0 + out_off);
            float4 const s0b = ld_cg_v4_f32(sh_buf0 + out_off + 4);
            float4 const s1a = ld_cg_v4_f32(sh_buf1 + out_off);
            float4 const s1b = ld_cg_v4_f32(sh_buf1 + out_off + 4);
            float sum[8] = {
                r0.x + s0a.x + s1a.x, r0.y + s0a.y + s1a.y,
                r0.z + s0a.z + s1a.z, r0.w + s0a.w + s1a.w,
                r1.x + s0b.x + s1b.x, r1.y + s0b.y + s1b.y,
                r1.z + s0b.z + s1b.z, r1.w + s0b.w + s1b.w
            };
            if (residual != nullptr) {
                uint4 const res_raw = ld_global_cs_u4(residual + out_off);
                __nv_bfloat162 const* rp = reinterpret_cast<__nv_bfloat162 const*>(&res_raw);
                float2 const rv0 = __bfloat1622float2(rp[0]);
                float2 const rv1 = __bfloat1622float2(rp[1]);
                float2 const rv2 = __bfloat1622float2(rp[2]);
                float2 const rv3 = __bfloat1622float2(rp[3]);
                sum[0] = bf16_round(sum[0]) + rv0.x; sum[1] = bf16_round(sum[1]) + rv0.y;
                sum[2] = bf16_round(sum[2]) + rv1.x; sum[3] = bf16_round(sum[3]) + rv1.y;
                sum[4] = bf16_round(sum[4]) + rv2.x; sum[5] = bf16_round(sum[5]) + rv2.y;
                sum[6] = bf16_round(sum[6]) + rv3.x; sum[7] = bf16_round(sum[7]) + rv3.y;
            }
            uint4 packed;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&packed);
            op[0] = __floats2bfloat162_rn(sum[0], sum[1]);
            op[1] = __floats2bfloat162_rn(sum[2], sum[3]);
            op[2] = __floats2bfloat162_rn(sum[4], sum[5]);
            op[3] = __floats2bfloat162_rn(sum[6], sum[7]);
            *reinterpret_cast<uint4*>(out + out_off) = packed;
        }
    } else if (tid < 2) {
        int64_t const out_off = static_cast<int64_t>(row_base) + tid * 8;
        float4 const r0 = ld_cg_v4_f32(fc2_buf + out_off);
        float4 const r1 = ld_cg_v4_f32(fc2_buf + out_off + 4);
        float4 const s0 = ld_cg_v4_f32(sh_buf0 + out_off);
        float4 const s1 = ld_cg_v4_f32(sh_buf0 + out_off + 4);
        float sum[8] = {
            r0.x + s0.x, r0.y + s0.y, r0.z + s0.z, r0.w + s0.w,
            r1.x + s1.x, r1.y + s1.y, r1.z + s1.z, r1.w + s1.w
        };
        if (residual != nullptr) {
            uint4 const res_raw = ld_global_cs_u4(residual + out_off);
            __nv_bfloat162 const* rp = reinterpret_cast<__nv_bfloat162 const*>(&res_raw);
            float2 const rv0 = __bfloat1622float2(rp[0]);
            float2 const rv1 = __bfloat1622float2(rp[1]);
            float2 const rv2 = __bfloat1622float2(rp[2]);
            float2 const rv3 = __bfloat1622float2(rp[3]);
            sum[0] = bf16_round(sum[0]) + rv0.x; sum[1] = bf16_round(sum[1]) + rv0.y;
            sum[2] = bf16_round(sum[2]) + rv1.x; sum[3] = bf16_round(sum[3]) + rv1.y;
            sum[4] = bf16_round(sum[4]) + rv2.x; sum[5] = bf16_round(sum[5]) + rv2.y;
            sum[6] = bf16_round(sum[6]) + rv3.x; sum[7] = bf16_round(sum[7]) + rv3.y;
        }
        uint4 packed;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&packed);
        op[0] = __floats2bfloat162_rn(sum[0], sum[1]);
        op[1] = __floats2bfloat162_rn(sum[2], sum[3]);
        op[2] = __floats2bfloat162_rn(sum[4], sum[5]);
        op[3] = __floats2bfloat162_rn(sum[6], sum[7]);
        *reinterpret_cast<uint4*>(out + out_off) = packed;
    }
    __syncthreads();
}

// ============================================================================
// Single-Launch GB202 Persistent Shortcut MoE v3 Megakernel (`4 CTAs/SM x 128 thr = 752 CTAs`)
//   - Native SM120 `mxf8f6f4` (`e4m3 x e4m3`) Tensor-Core dense MXFP8 projections for M >= 2:
//     * Phase 0 Prologue quantizes `x [M, 3072]` ONCE into L2-pinned MMA-ready K128 `x_model_q/sf`
//       (~50 KB), shared by BOTH `fc1_latent` (3072->768) and `shared_up` (3072->3072|4096)!
//     * `shared_up` fuses clamped_relu2 + direct MMA-ready K128 MXFP8 quant into `shared_mid_q/sf`!
//     * Phase 2 fuses `fc2_norm` + direct MMA-ready K128 MXFP8 quant into `y_norm_q/sf`!
//   - Zero-Buffer Phase 3B Register-Fused Combine (ALL M = 1..16):
//     * Each CTA owns N=16 cols (M>=2: 192 CTAs TC MMA) or N=8 cols (M==1: 384 CTAs warp-reduce)
//       and accumulates `fc2_latent` + `shared_down` + `residual` directly in registers before a
//       single coalesced `uint4` BF16 store (ZERO routed_out_buf/shared_out_buf round-trips!).
//   - Static + dynamic SMEM <= 16,384 B (4 CTAs/SM = 752 persistent CTAs on GB202).
// ============================================================================
template <bool kFc1Mxfp8, bool kFc2Mxfp8, bool kSmallM, bool kFuseShared>
__global__ void __launch_bounds__(kPersistentThreads, kV2CtasPerSm)
qf_persistent_shortcut_moe_v3_kernel(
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
        int32_t shared_inter,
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
    constexpr int32_t kMT = kSmallM ? 1 : 2;

    int32_t const cta = static_cast<int32_t>(blockIdx.x);
    int32_t const num_ctas = static_cast<int32_t>(gridDim.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const group = lane >> 2;
    int32_t const quad = lane & 3;

    pdl_wait(use_pdl);
    int32_t const s_tag = entry_latch_epoch(hdr, num_ctas, smem.ctrl.epoch_tag);

    bool const use_tc_dense = (!kSmallM) || (M >= 2);
    bool const sh_up_is_mxfp8 = kFuseShared && (sh_up_s != nullptr);
    bool const sh_dn_is_mxfp8 = kFuseShared && (sh_dn_s != nullptr);
    bool const need_x_q = use_tc_dense && (kFc1Mxfp8 || sh_up_is_mxfp8);
    bool const need_sh_x_q = use_tc_dense && sh_up_is_mxfp8 && (shared_x != x);

    // ========================================================================
    // PHASE 0 PROLOGUE (M >= 2 & MXFP8 dense projections):
    //   Quantize `x [M, 3072]` ONCE into L2-pinned MMA-ready K128 `x_model_q/sf`
    //   (~50 KB) using at most 12 CTAs while Router CTAs run concurrently!
    // ========================================================================
    if (need_x_q) {
        constexpr int32_t kModelQChunks = kModelH / 128;  // 24
        int32_t const q_chunks_x = M * kModelQChunks;
        int32_t const total_q_chunks = q_chunks_x + (need_sh_x_q ? q_chunks_x : 0);
        int32_t const q_ctas = min(num_ctas, (total_q_chunks + 31) >> 5);
        if (cta < q_ctas) {
            int32_t const qid = tid >> 2;
            int32_t const stride_q = q_ctas * 32;
            int32_t const loop_end = ((total_q_chunks + stride_q - 1) / stride_q) * stride_q;
            for (int32_t c_base = 0; c_base < loop_end; c_base += stride_q) {
                int32_t const c = c_base + cta * 32 + qid;
                bool const active = (c < total_q_chunks);
                bool const is_sh = active && (c >= q_chunks_x);
                int32_t const lc = active ? (is_sh ? (c - q_chunks_x) : c) : 0;
                int32_t const m_tok = lc / kModelQChunks;
                int32_t const q_idx = lc % kModelQChunks;
                bf16 const* src_row = (is_sh ? shared_x : x) + static_cast<int64_t>(m_tok) * kModelH;
                uint8_t* dst_q_row = (is_sh ? ws->sh_x_q : ws->x_model_q) + static_cast<int64_t>(m_tok) * kModelH;
                uint8_t* dst_sf_row = (is_sh ? ws->sh_x_sf : ws->x_model_sf) +
                                      static_cast<int64_t>(m_tok) * (kModelH / 32);
                quant_bf16_k128_to_mxfp8_mma(
                    src_row, dst_q_row, dst_sf_row, q_idx, lane, quad, active, is_sh);
            }
            (void)producer_barrier_arrive(
                &hdr->phase_cnt[5].val, &hdr->phase_sense[5].val, q_ctas, s_tag);
        }
    }

    // ========================================================================
    // PHASE 0: Concurrent Router || Tensor-Core fc1_latent || Tensor-Core shared_up
    // ========================================================================
    constexpr int32_t kRouterTasks = kSmallM ? kRouterTasksSmall : kRouterTasksMid;
    int32_t const fc1_tasks = (kFc1Mxfp8 && use_tc_dense) ? kFc1TasksV3Mxfp8 : kFc1TasksV2;
    int32_t const fast_phase0_tasks = kRouterTasks + fc1_tasks;
    int32_t const sh_up_tasks = kFuseShared
        ? (use_tc_dense ? (shared_inter >> 5) : (shared_inter >> 4))
        : 0;
    int32_t const total_phase0_tasks = fast_phase0_tasks + sh_up_tasks;

    uint8_t const* const x_bytes = reinterpret_cast<uint8_t const*>(x);
    constexpr int64_t kModelRowBytes = static_cast<int64_t>(kModelH) * 2;
    bool const pinned_wave0 = kFuseShared && (num_ctas >= total_phase0_tasks);
    int32_t const sh_cta_base = num_ctas - sh_up_tasks;
    int32_t const fast_phase1_static = pinned_wave0 ? sh_cta_base : (kFuseShared ? 0 : num_ctas);

    int32_t const p0_iters = pinned_wave0
        ? 1
        : ((cta < total_phase0_tasks) ? ((total_phase0_tasks - 1 - cta) / num_ctas + 1) : 0);
    for (int32_t p0_i = 0; p0_i < p0_iters; ++p0_i) {
        int32_t task;
        if (pinned_wave0) {
            if (cta < fast_phase0_tasks) {
                task = cta;
            } else if (cta >= sh_cta_base) {
                task = fast_phase0_tasks + (cta - sh_cta_base);
            } else {
                break;
            }
        } else {
            task = cta + p0_i * num_ctas;
            if (task >= total_phase0_tasks) break;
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
        } else if (task < fast_phase0_tasks) {
            int32_t const fc1_task = task - kRouterTasks;
            int32_t n32_blk = 0;
            int32_t expected_grp = 8;
            int32_t k_splits_used = 4;

            if (use_tc_dense) {
                if constexpr (kFc1Mxfp8) {
                    // Native SM120 mxf8f6f4 Tensor-Core fc1_latent: 48 N16 x 3 K-splits = 144 CTAs!
                    consumer_barrier_wait(&hdr->phase_sense[5].val, s_tag);
                    int32_t const n16_blk = fc1_task / kFc1KSplitsV3Mxfp8;
                    int32_t const k_sp = fc1_task % kFc1KSplitsV3Mxfp8;
                    n32_blk = n16_blk >> 1;
                    expected_grp = 2 * kFc1KSplitsV3Mxfp8;  // 6
                    k_splits_used = kFc1KSplitsV3Mxfp8;     // 3

                    int32_t const row_a = n16_blk * 16 + group;
                    int32_t const row_b = row_a + 8;
                    uint8_t const* const fw_u8 = reinterpret_cast<uint8_t const*>(fc1_lat_w);
                    int32_t const q_start = k_sp * 8;  // 24 K128 chunks / 3 = 8 chunks = 2/warp
                    float acc[kMT][4] = {};
                    mxfp8_mma_k128<kSmallM>(
                        acc, fw_u8, fc1_lat_s, ws->x_model_q, ws->x_model_sf,
                        row_a, row_b, kModelH, q_start + warp, group, quad, M);
                    mxfp8_mma_k128<kSmallM>(
                        acc, fw_u8, fc1_lat_s, ws->x_model_q, ws->x_model_sf,
                        row_a, row_b, kModelH, q_start + warp + 4, group, quad, M);

#pragma unroll
                    for (int32_t mt = 0; mt < kMT; ++mt) {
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
                                   static_cast<int64_t>(n16_blk * kFc1KSplitsV3Mxfp8 + k_sp) * (kMaxM * 16);
                    int32_t const total_elems = M * 16;
                    for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                        int32_t const m = elem >> 4;
                        int32_t const c = elem & 15;
                        p_dst[m * 16 + c] =
                            smem.stage.router_red[0][m][c] + smem.stage.router_red[1][m][c] +
                            smem.stage.router_red[2][m][c] + smem.stage.router_red[3][m][c];
                    }
                } else {
                    // BF16 TC MMA fc1_latent for ALL M >= 2: 48 N16 x 4 K-splits = 192 CTAs!
                    int32_t const n16_blk = fc1_task >> 2;
                    int32_t const k_sp = fc1_task & 3;
                    n32_blk = n16_blk >> 1;
                    expected_grp = 8;
                    k_splits_used = 4;

                    int32_t const row_a = n16_blk * 16 + group;
                    int32_t const row_b = row_a + 8;
                    uint8_t const* const fw_bytes = reinterpret_cast<uint8_t const*>(fc1_lat_w);
                    int32_t const chunk_base = k_sp * 12 + warp * 3;
                    float acc[kMT][4] = {};
#pragma unroll
                    for (int32_t step = 0; step < 3; ++step) {
                        int64_t const off = static_cast<int64_t>(chunk_base + step) * 128 + quad * 32;
                        u32x8 const wa = ld_global_evict_v8(fw_bytes + static_cast<int64_t>(row_a) * kModelRowBytes + off);
                        u32x8 const wb = ld_global_evict_v8(fw_bytes + static_cast<int64_t>(row_b) * kModelRowBytes + off);
                        bf16_mma_chunk64_mt<kSmallM>(acc, wa, wb, x_bytes, kModelRowBytes, off, group, M);
                    }
#pragma unroll
                    for (int32_t mt = 0; mt < kMT; ++mt) {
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
            } else {
                // M == 1 optimized zero-split-K vectorized warp-reduce (192 CTAs, 4 rows/CTA)
                n32_blk = fc1_task >> 3;
                expected_grp = 8;
                int32_t const row = fc1_task * 4 + warp;
                float acc0 = 0.0f;
                if constexpr (!kFc1Mxfp8) {
                    bf16 const* const fw_bf = reinterpret_cast<bf16 const*>(fc1_lat_w) +
                                              static_cast<int64_t>(row) * kModelH;
                    for (int32_t col = lane * 16; col < kModelH; col += 512) {
                        u32x8 const wv = ld_global_evict_v8(fw_bf + col);
                        u32x8 const xv = ld_global_nc_v8(x + col);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc0 = fmaf(low_bf16(wv.v[i]), low_bf16(xv.v[i]), acc0);
                            acc0 = fmaf(high_bf16(wv.v[i]), high_bf16(xv.v[i]), acc0);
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
                        float const dot = dot32_f32w_bf16x<false>(wf_lo, wf_hi, x + blk * 32);
                        acc0 = ue8m0_fma(dot, sc, acc0);
                    }
                }
                float const sum = warp_reduce_sum_f32(acc0);
                if (lane == 0) {
                    ws->fc1_lat_vals[row] = bf16_round(sum);
                }
            }

            bool const last_grp = producer_barrier_arrive(
                &hdr->splitk_cnt[kRouterNBlocks + n32_blk].val, nullptr, expected_grp, s_tag);
            if (tid == 0) smem.ctrl.flag = last_grp ? 1 : 0;
            __syncthreads();

            if (smem.ctrl.flag) {
                int32_t const m_tok = tid >> 2;
                int32_t const lane4 = tid & 3;
                bool const active_tok = (m_tok < M);
                float v[8] = {};
                float amax = 0.0f;
                if (active_tok) {
                    if (!use_tc_dense) {
                        float const* src = ws->fc1_lat_vals + n32_blk * 32 + lane4 * 8;
                        float4 const f0 = ld_cg_v4_f32(src);
                        float4 const f1 = ld_cg_v4_f32(src + 4);
                        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
                        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
#pragma unroll
                        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
                    } else {
                        int32_t const half = lane4 >> 1;
                        int32_t const sub8 = (lane4 & 1) * 8;
                        float const* p_base = ws->fc1_lat_partials +
                                              static_cast<int64_t>((n32_blk * 2 + half) * k_splits_used) * (kMaxM * 16);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float s_val = 0.0f;
                            int32_t const c = sub8 + j;
                            for (int32_t sp = 0; sp < k_splits_used; ++sp) {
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
            int32_t const sh_t = task - fast_phase0_tasks;
            if (use_tc_dense) {
                // Native SM120 TC shared_up (32 rows/CTA = 1 K32 block: 96 CTAs for 3072, 128 CTAs for 4096)
                // Fuses clamped_relu2 + direct MMA-ready K128 MXFP8 quant when sh_dn is MXFP8!
                int32_t const n32_blk = sh_t;
                if (sh_up_is_mxfp8) {
                    consumer_barrier_wait(&hdr->phase_sense[5].val, s_tag);
                }
                uint8_t const* const sh_xq = need_sh_x_q ? ws->sh_x_q : ws->x_model_q;
                uint8_t const* const sh_xsf = need_sh_x_q ? ws->sh_x_sf : ws->x_model_sf;
                uint8_t const* const sh_x_bytes = reinterpret_cast<uint8_t const*>(shared_x);

#pragma unroll
                for (int32_t half = 0; half < 2; ++half) {
                    int32_t const row_a = n32_blk * 32 + half * 16 + group;
                    int32_t const row_b = row_a + 8;
                    float acc[kMT][4] = {};
                    if (sh_up_is_mxfp8) {
                        uint8_t const* const su_u8 = reinterpret_cast<uint8_t const*>(sh_up_w);
                        constexpr int32_t kModelQChunks = kModelH / 128;  // 24 = 6 per warp
                        for (int32_t q = warp; q < kModelQChunks; q += kPersistentWarps) {
                            mxfp8_mma_k128<kSmallM>(
                                acc, su_u8, sh_up_s, sh_xq, sh_xsf,
                                row_a, row_b, kModelH, q, group, quad, M);
                        }
                    } else {
                        uint8_t const* const su_bytes = reinterpret_cast<uint8_t const*>(sh_up_w);
                        constexpr int32_t kModelC64 = kModelH / 64;  // 48 = 12 per warp
                        for (int32_t c = warp; c < kModelC64; c += kPersistentWarps) {
                            int64_t const off = static_cast<int64_t>(c) * 128 + quad * 32;
                            u32x8 const wa = ld_global_evict_v8(
                                su_bytes + static_cast<int64_t>(row_a) * kModelRowBytes + off);
                            u32x8 const wb = ld_global_evict_v8(
                                su_bytes + static_cast<int64_t>(row_b) * kModelRowBytes + off);
                            bf16_mma_chunk64_mt<kSmallM>(acc, wa, wb, sh_x_bytes, kModelRowBytes, off, group, M);
                        }
                    }
#pragma unroll
                    for (int32_t mt = 0; mt < kMT; ++mt) {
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

                // Warps 0..1 cover all M <= 16 tokens in 1 convergent pass (8 quads/warp = 16 quads)!
                if (warp < 2) {
                    int32_t const m_tok = tid >> 2;  // 0..15
                    int32_t const lane4 = tid & 3;   // 0..3
                    bool const active = (m_tok < M);
                    float v[8] = {};
                    if (active) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            int32_t const c = lane4 * 8 + j;
                            float const s_val =
                                smem.stage.fc1_lat_red[0][m_tok][c] +
                                smem.stage.fc1_lat_red[1][m_tok][c] +
                                smem.stage.fc1_lat_red[2][m_tok][c] +
                                smem.stage.fc1_lat_red[3][m_tok][c];
                            v[j] = bf16_round(clamped_relu2_f32(
                                bf16_round(s_val), shared_clamp_limit, inv_shared_clamp_limit));
                        }
                    }
                    if (sh_dn_is_mxfp8) {
                        quant_f32x8_to_mxfp8_mma_slot(
                            v,
                            ws->shared_mid_q + static_cast<int64_t>(active ? m_tok : 0) * shared_inter,
                            ws->shared_mid_sf + static_cast<int64_t>(active ? m_tok : 0) * (shared_inter >> 5),
                            n32_blk >> 2, n32_blk & 3, lane, lane4, active);
                    } else if (active) {
                        uint4 packed;
                        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&packed);
                        op[0] = __floats2bfloat162_rn(v[0], v[1]);
                        op[1] = __floats2bfloat162_rn(v[2], v[3]);
                        op[2] = __floats2bfloat162_rn(v[4], v[5]);
                        op[3] = __floats2bfloat162_rn(v[6], v[7]);
                        *reinterpret_cast<uint4*>(
                            ws->shared_mid + static_cast<int64_t>(m_tok) * shared_inter +
                            n32_blk * 32 + lane4 * 8) = packed;
                    }
                }
            } else {
                shortcut_shared_up_task<kSmallM>(
                    shared_x, sh_up_w, sh_up_s, ws->shared_mid, sh_t, M, shared_inter,
                    shared_clamp_limit, inv_shared_clamp_limit);
            }
            (void)producer_barrier_arrive(
                &hdr->phase_cnt[4].val, &hdr->phase_sense[4].val, sh_up_tasks, s_tag);
        }
        __syncthreads();
    }

    // ========================================================================
    // BARRIER 1: Wait for RouteTable (phase_sense[0]) & x_q/x_sf (phase_sense[1])
    // ========================================================================
    consumer_barrier_wait(&hdr->phase_sense[0].val, s_tag);
    consumer_barrier_wait(&hdr->phase_sense[1].val, s_tag);

    if (tid == 0) {
        smem.ctrl.num_groups = ws->route_tbl.num_groups;
    }
    __syncthreads();
    int32_t const num_groups = smem.ctrl.num_groups;

    // ========================================================================
    // PHASE 1: Single-Wave Marlin MXFP4 W4A8 FC1 + ClampedReLU^2 + Quant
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
    // PHASE 2: Marlin MXFP4 W4A8 FC2 + Distributed TopK-Sum + inv_rms
    //          + Inline MMA-ready K128 MXFP8 `y_norm_q/sf` Quant (when kFc2Mxfp8 && M >= 2)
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
                    if (lane == 0) smem.stage.epilogue_v3.tile_ss_w[warp] = ss_local;
                    __syncthreads();
                    if (tid == 0) {
                        ws->tile_ss[m * kDownNTiles + n_tile] =
                            smem.stage.epilogue_v3.tile_ss_w[0] + smem.stage.epilogue_v3.tile_ss_w[1];
                    }
                    __syncthreads();
                }
            }

            if (fc2_norm_w == nullptr) {
                if constexpr (kFc2Mxfp8) {
                    if (use_tc_dense) {
                        __syncthreads();
                        int32_t const total_blks = M * 2;  // 2 K32 blocks per 64-col n_tile (<= 32)
                        int32_t const qid = tid >> 2;
                        int32_t const lane4 = tid & 3;
                        bool const active = (qid < total_blks);
                        int32_t const m_tok = active ? (qid >> 1) : 0;
                        int32_t const blk = n_tile * 2 + (qid & 1);
                        float v[8] = {};
                        if (active) {
                            int4 const raw_i4 = ld_cg_i4(
                                ws->y_normed + static_cast<int64_t>(m_tok) * kLatentH + blk * 32 + lane4 * 8);
                            uint32_t const rx = static_cast<uint32_t>(raw_i4.x);
                            uint32_t const ry = static_cast<uint32_t>(raw_i4.y);
                            uint32_t const rz = static_cast<uint32_t>(raw_i4.z);
                            uint32_t const rw = static_cast<uint32_t>(raw_i4.w);
                            v[0] = low_bf16(rx); v[1] = high_bf16(rx);
                            v[2] = low_bf16(ry); v[3] = high_bf16(ry);
                            v[4] = low_bf16(rz); v[5] = high_bf16(rz);
                            v[6] = low_bf16(rw); v[7] = high_bf16(rw);
                        }
                        quant_f32x8_to_mxfp8_mma_slot(
                            v,
                            ws->y_norm_q + static_cast<int64_t>(m_tok) * kLatentH,
                            ws->y_norm_sf + static_cast<int64_t>(m_tok) * kUpKGroups,
                            blk >> 2, blk & 3, lane, lane4, active);
                    }
                }
                (void)producer_barrier_arrive(
                    &hdr->phase_cnt[2].val, &hdr->phase_sense[2].val, kDownNTiles, s_tag);
            } else {
                bool const is_last_tile = producer_barrier_arrive(
                    &hdr->phase_cnt[2].val, nullptr, kDownNTiles, s_tag);
                if (tid == 0) smem.ctrl.flag = is_last_tile ? 1 : 0;
                __syncthreads();

                if (smem.ctrl.flag) {
                    for (int32_t m = warp; m < M; m += kPersistentWarps) {
                        float ss = (lane < kDownNTiles) ? ld_cg_f32(&ws->tile_ss[m * kDownNTiles + lane]) : 0.0f;
                        ss = warp_reduce_sum_f32(ss);
                        if (lane == 0) {
                            float const ir = rsqrtf(div_rn_f32(ss, static_cast<float>(kLatentH)) + fc2_norm_eps);
                            ws->inv_rms[m] = ir;
                            smem.stage.epilogue_v3.inv_rms[m] = ir;
                        }
                    }
                    __syncthreads();

                    if constexpr (kFc2Mxfp8) {
                        if (use_tc_dense) {
                            // Fused fc2_norm + MMA-ready K128 MXFP8 quant into L2-pinned y_norm_q/sf (~12 KB)
                            int32_t const total_blks = M * kUpKGroups;  // M * 24
                            int32_t const loop_blks = (total_blks + 31) & ~31;
                            int32_t const qid = tid >> 2;
                            int32_t const lane4 = tid & 3;
                            for (int32_t bi = qid; bi < loop_blks; bi += 32) {
                                bool const active = (bi < total_blks);
                                int32_t const m_tok = active ? (bi / kUpKGroups) : 0;
                                int32_t const blk = active ? (bi % kUpKGroups) : 0;
                                float v[8] = {};
                                if (active) {
                                    int32_t const col0 = blk * 32 + lane4 * 8;
                                    float const ir = smem.stage.epilogue_v3.inv_rms[m_tok];
                                    float4 const y0 = ld_cg_v4_f32(
                                        ws->y_pre + static_cast<int64_t>(m_tok) * kLatentH + col0);
                                    float4 const y1 = ld_cg_v4_f32(
                                        ws->y_pre + static_cast<int64_t>(m_tok) * kLatentH + col0 + 4);
                                    uint4 const nw_raw = *reinterpret_cast<uint4 const*>(fc2_norm_w + col0);
                                    __nv_bfloat162 const* nw_p = reinterpret_cast<__nv_bfloat162 const*>(&nw_raw);
                                    float2 const n0 = __bfloat1622float2(nw_p[0]);
                                    float2 const n1 = __bfloat1622float2(nw_p[1]);
                                    float2 const n2 = __bfloat1622float2(nw_p[2]);
                                    float2 const n3 = __bfloat1622float2(nw_p[3]);
                                    v[0] = bf16_round((y0.x * ir) * n0.x);
                                    v[1] = bf16_round((y0.y * ir) * n0.y);
                                    v[2] = bf16_round((y0.z * ir) * n1.x);
                                    v[3] = bf16_round((y0.w * ir) * n1.y);
                                    v[4] = bf16_round((y1.x * ir) * n2.x);
                                    v[5] = bf16_round((y1.y * ir) * n2.y);
                                    v[6] = bf16_round((y1.z * ir) * n3.x);
                                    v[7] = bf16_round((y1.w * ir) * n3.y);
                                }
                                quant_f32x8_to_mxfp8_mma_slot(
                                    v,
                                    ws->y_norm_q + static_cast<int64_t>(m_tok) * kLatentH,
                                    ws->y_norm_sf + static_cast<int64_t>(m_tok) * kUpKGroups,
                                    blk >> 2, blk & 3, lane, lane4, active);
                            }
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
            if constexpr (kFc2Mxfp8) {
                *reinterpret_cast<uint2*>(ws->y_norm_q + static_cast<int64_t>(m) * kLatentH + col) =
                    make_uint2(0u, 0u);
            }
        }
        if (cta == 0) {
            if (tid < M) ws->inv_rms[tid] = 0.0f;
            if constexpr (kFc2Mxfp8) {
                int32_t const sf_words = M * (kUpKGroups / 4);
                for (int32_t i = tid; i < sf_words; i += kPersistentThreads) {
                    reinterpret_cast<uint32_t*>(ws->y_norm_sf)[i] = 0x7F7F7F7Fu;
                }
            }
        }
        arrive_and_wait_epoch(&hdr->phase_cnt[3].val, &hdr->phase_sense[3].val, num_ctas, s_tag);
    }

    bool const fuse_norm = (fc2_norm_w != nullptr);

    // ========================================================================
    // PHASE 3B: PARALLEL 576-CTA PHASE-3B (`fc2_latent` || `shared_down` + `residual`)
    //   - When kFuseShared == true (576 <= 752 resident CTAs in 1 SINGLE WAVE!):
    //       * CTAs 0..191 (192 CTAs): wait ONLY on phase_sense[2] (MoE FC2), compute
    //         `fc2_latent` (16 cols/CTA; TC MMA for M>=2, 4 rows/warp for M==1) ->
    //         L2-pinned `ws->phase3b_fc2_f32`.
    //       * CTAs 192..575 (384 CTAs): wait ONLY on phase_sense[4] (`shared_up`, ready
    //         before MoE FC2 finishes!), compute `shared_down` concurrently:
    //           - M >= 2: 192 N16 blocks x 2 K-halves -> `ws->phase3b_sh_f32[0..1]`
    //           - M == 1: 384 N8 blocks (2 rows/warp) -> `ws->phase3b_sh_f32[0]`
    //       * Atomic-free 3-way arrival on `splitk_cnt[kPhase3bSlotBase + nb]`: last CTA
    //         per 16-col tile performs exact FP32 combine + streaming `.cs` residual add
    //         + coalesced `uint4` BF16 store (ZERO extra SMEM, <= 8,752 B preserved!).
    //   - When kFuseShared == false: zero-buffer direct-to-`out` fast path (192 CTAs M>=2,
    //     384 CTAs M==1).
    // ========================================================================
    uint8_t const* const yn_bytes = reinterpret_cast<uint8_t const*>(ws->y_normed);
    constexpr int64_t kLatRowBytes = static_cast<int64_t>(kLatentH) * 2;

    if constexpr (!kFuseShared) {
        if (num_groups > 0) {
            consumer_barrier_wait(&hdr->phase_sense[2].val, s_tag);
        }
        if (fuse_norm && (!kFc2Mxfp8 || !use_tc_dense)) {
            if (tid < M) {
                smem.stage.epilogue_v3.inv_rms[tid] = ld_cg_f32(&ws->inv_rms[tid]);
            }
            __syncthreads();
        }

        if (use_tc_dense) {
            for (int32_t nb = cta; nb < kFc2N16Blocks; nb += num_ctas) {
                int32_t const row_base = nb * 16;
                int32_t const row_a = row_base + group;
                int32_t const row_b = row_a + 8;
                float acc[kMT][4] = {};

                if constexpr (kFc2Mxfp8) {
                    uint8_t const* const w2l_u8 = reinterpret_cast<uint8_t const*>(fc2_lat_w);
                    constexpr int32_t kLatQChunks = kLatentH / 128;  // 6
                    for (int32_t q = warp; q < kLatQChunks; q += kPersistentWarps) {
                        mxfp8_mma_k128<kSmallM>(
                            acc, w2l_u8, fc2_lat_s, ws->y_norm_q, ws->y_norm_sf,
                            row_a, row_b, kLatentH, q, group, quad, M);
                    }
                } else {
                    uint8_t const* const w2l_bytes = reinterpret_cast<uint8_t const*>(fc2_lat_w);
                    int32_t const chunk_base = warp * 3;  // 12 K64 chunks = 3/warp exact
#pragma unroll
                    for (int32_t step = 0; step < 3; ++step) {
                        int32_t const k_col = (chunk_base + step) * 64 + quad * 16;
                        int64_t const off = static_cast<int64_t>(k_col) * 2;
                        u32x8 const wa = ld_global_evict_v8(
                            w2l_bytes + static_cast<int64_t>(row_a) * kLatRowBytes + off);
                        u32x8 const wb = ld_global_evict_v8(
                            w2l_bytes + static_cast<int64_t>(row_b) * kLatRowBytes + off);
                        if (fuse_norm) {
#pragma unroll
                            for (int32_t mt = 0; mt < kMT; ++mt) {
                                if (mt * 8 < M) {
                                    int32_t const tok = min(mt * 8 + group, M - 1);
                                    u32x8 const xs = load_normed_y_pre_v8(
                                        ws->y_pre + static_cast<int64_t>(tok) * kLatentH,
                                        fc2_norm_w, smem.stage.epilogue_v3.inv_rms[tok], k_col);
                                    float a0 = acc[mt][0], a1 = acc[mt][1], a2 = acc[mt][2], a3 = acc[mt][3];
#pragma unroll
                                    for (int32_t s = 0; s < 4; ++s) {
                                        bf16_mma_m16n8k16(a0, a1, a2, a3,
                                                          wa.v[2 * s], wb.v[2 * s],
                                                          wa.v[2 * s + 1], wb.v[2 * s + 1],
                                                          xs.v[2 * s], xs.v[2 * s + 1]);
                                    }
                                    acc[mt][0] = a0; acc[mt][1] = a1; acc[mt][2] = a2; acc[mt][3] = a3;
                                }
                            }
                        } else {
                            bf16_mma_chunk64_mt<kSmallM>(acc, wa, wb, yn_bytes, kLatRowBytes, off, group, M);
                        }
                    }
                }

#pragma unroll
                for (int32_t mt = 0; mt < kMT; ++mt) {
                    if (mt * 8 < M) {
                        int32_t const r0 = mt * 8 + quad * 2;
                        int32_t const r1 = r0 + 1;
                        if (r0 < M) {
                            smem.stage.epilogue_v3.red[warp][r0][group] = acc[mt][0];
                            smem.stage.epilogue_v3.red[warp][r0][group + 8] = acc[mt][2];
                        }
                        if (r1 < M) {
                            smem.stage.epilogue_v3.red[warp][r1][group] = acc[mt][1];
                            smem.stage.epilogue_v3.red[warp][r1][group + 8] = acc[mt][3];
                        }
                    }
                }
                __syncthreads();

                int32_t const total_u4 = M * 2;
                for (int32_t v = tid; v < total_u4; v += kPersistentThreads) {
                    int32_t const m = v >> 1;
                    int32_t const c0 = (v & 1) * 8;
                    int64_t const out_off = static_cast<int64_t>(m) * kModelH + row_base + c0;
                    float sum[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sum[j] = smem.stage.epilogue_v3.red[0][m][c0 + j] +
                                 smem.stage.epilogue_v3.red[1][m][c0 + j] +
                                 smem.stage.epilogue_v3.red[2][m][c0 + j] +
                                 smem.stage.epilogue_v3.red[3][m][c0 + j];
                    }
                    if (residual != nullptr) {
                        uint4 const res_raw = ld_global_cs_u4(residual + out_off);
                        __nv_bfloat162 const* rp = reinterpret_cast<__nv_bfloat162 const*>(&res_raw);
                        float2 const r0 = __bfloat1622float2(rp[0]);
                        float2 const r1 = __bfloat1622float2(rp[1]);
                        float2 const r2 = __bfloat1622float2(rp[2]);
                        float2 const r3 = __bfloat1622float2(rp[3]);
                        sum[0] = bf16_round(sum[0]) + r0.x; sum[1] = bf16_round(sum[1]) + r0.y;
                        sum[2] = bf16_round(sum[2]) + r1.x; sum[3] = bf16_round(sum[3]) + r1.y;
                        sum[4] = bf16_round(sum[4]) + r2.x; sum[5] = bf16_round(sum[5]) + r2.y;
                        sum[6] = bf16_round(sum[6]) + r3.x; sum[7] = bf16_round(sum[7]) + r3.y;
                    }
                    uint4 packed;
                    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&packed);
                    op[0] = __floats2bfloat162_rn(sum[0], sum[1]);
                    op[1] = __floats2bfloat162_rn(sum[2], sum[3]);
                    op[2] = __floats2bfloat162_rn(sum[4], sum[5]);
                    op[3] = __floats2bfloat162_rn(sum[6], sum[7]);
                    *reinterpret_cast<uint4*>(out + out_off) = packed;
                }
                __syncthreads();
            }
        } else {
            float const ir0 = fuse_norm ? smem.stage.epilogue_v3.inv_rms[0] : 1.0f;
            for (int32_t nb = cta; nb < kFc2N8Blocks; nb += num_ctas) {
                int32_t const row_base = nb * 8;
                int32_t const r0 = row_base + warp * 2;
                int32_t const r1 = r0 + 1;
                float acc0 = 0.0f;
                float acc1 = 0.0f;

                if constexpr (!kFc2Mxfp8) {
                    bf16 const* const w0_bf = reinterpret_cast<bf16 const*>(fc2_lat_w) +
                                              static_cast<int64_t>(r0) * kLatentH;
                    bf16 const* const w1_bf = w0_bf + kLatentH;
                    for (int32_t col = lane * 16; col < kLatentH; col += 512) {
                        u32x8 const xv = fuse_norm
                            ? load_normed_y_pre_v8(ws->y_pre, fc2_norm_w, ir0, col)
                            : ld_global_coherent_v8(ws->y_normed + col);
                        u32x8 const wv0 = ld_global_evict_v8(w0_bf + col);
                        u32x8 const wv1 = ld_global_evict_v8(w1_bf + col);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float const x0 = low_bf16(xv.v[i]);
                            float const x1 = high_bf16(xv.v[i]);
                            acc0 = fmaf(low_bf16(wv0.v[i]), x0, acc0);
                            acc0 = fmaf(high_bf16(wv0.v[i]), x1, acc0);
                            acc1 = fmaf(low_bf16(wv1.v[i]), x0, acc1);
                            acc1 = fmaf(high_bf16(wv1.v[i]), x1, acc1);
                        }
                    }
                } else {
                    if (lane < kUpKGroups) {
                        int32_t const col = lane * 32;
                        float xf_lo[16], xf_hi[16];
                        if (fuse_norm) {
                            u32x8 const nw0 = ld_global_nc_v8(fc2_norm_w + col);
                            u32x8 const nw1 = ld_global_nc_v8(fc2_norm_w + col + 16);
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float4 const yv = ld_cg_v4_f32(ws->y_pre + col + i * 4);
                                xf_lo[2 * i]     = bf16_round((yv.x * ir0) * low_bf16(nw0.v[2 * i]));
                                xf_hi[2 * i]     = bf16_round((yv.y * ir0) * high_bf16(nw0.v[2 * i]));
                                xf_lo[2 * i + 1] = bf16_round((yv.z * ir0) * low_bf16(nw0.v[2 * i + 1]));
                                xf_hi[2 * i + 1] = bf16_round((yv.w * ir0) * high_bf16(nw0.v[2 * i + 1]));
                            }
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float4 const yv = ld_cg_v4_f32(ws->y_pre + col + 16 + i * 4);
                                xf_lo[8 + 2 * i]     = bf16_round((yv.x * ir0) * low_bf16(nw1.v[2 * i]));
                                xf_hi[8 + 2 * i]     = bf16_round((yv.y * ir0) * high_bf16(nw1.v[2 * i]));
                                xf_lo[8 + 2 * i + 1] = bf16_round((yv.z * ir0) * low_bf16(nw1.v[2 * i + 1]));
                                xf_hi[8 + 2 * i + 1] = bf16_round((yv.w * ir0) * high_bf16(nw1.v[2 * i + 1]));
                            }
                        } else {
                            u32x8 const xlo = ld_global_coherent_v8(ws->y_normed + col);
                            u32x8 const xhi = ld_global_coherent_v8(ws->y_normed + col + 16);
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                xf_lo[j] = low_bf16(xlo.v[j]);     xf_hi[j] = high_bf16(xlo.v[j]);
                                xf_lo[8 + j] = low_bf16(xhi.v[j]); xf_hi[8 + j] = high_bf16(xhi.v[j]);
                            }
                        }
                        uint8_t const* const w2l_u8 = reinterpret_cast<uint8_t const*>(fc2_lat_w);
                        u32x8 const wb0 = ld_global_evict_v8(w2l_u8 + static_cast<int64_t>(r0) * kLatentH + col);
                        uint8_t const sc0 = ld_u8_nc(fc2_lat_s + static_cast<int64_t>(r0) * kUpKGroups + lane);
                        acc0 = ue8m0_fma(dot32_e4m3w_f32x(wb0, xf_lo, xf_hi), sc0, acc0);
                        u32x8 const wb1 = ld_global_evict_v8(w2l_u8 + static_cast<int64_t>(r1) * kLatentH + col);
                        uint8_t const sc1 = ld_u8_nc(fc2_lat_s + static_cast<int64_t>(r1) * kUpKGroups + lane);
                        acc1 = ue8m0_fma(dot32_e4m3w_f32x(wb1, xf_lo, xf_hi), sc1, acc1);
                    }
                }

                float const s0 = warp_reduce_sum_f32(acc0);
                float const s1 = warp_reduce_sum_f32(acc1);
                if (lane == 0) {
                    smem.stage.epilogue_v3.red[0][0][warp * 2] = s0;
                    smem.stage.epilogue_v3.red[0][0][warp * 2 + 1] = s1;
                }
                __syncthreads();

                if (tid == 0) {
                    float sum[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) sum[j] = smem.stage.epilogue_v3.red[0][0][j];
                    if (residual != nullptr) {
                        uint4 const res_raw = ld_global_cs_u4(residual + row_base);
                        __nv_bfloat162 const* rp = reinterpret_cast<__nv_bfloat162 const*>(&res_raw);
                        float2 const rv0 = __bfloat1622float2(rp[0]);
                        float2 const rv1 = __bfloat1622float2(rp[1]);
                        float2 const rv2 = __bfloat1622float2(rp[2]);
                        float2 const rv3 = __bfloat1622float2(rp[3]);
                        sum[0] = bf16_round(sum[0]) + rv0.x; sum[1] = bf16_round(sum[1]) + rv0.y;
                        sum[2] = bf16_round(sum[2]) + rv1.x; sum[3] = bf16_round(sum[3]) + rv1.y;
                        sum[4] = bf16_round(sum[4]) + rv2.x; sum[5] = bf16_round(sum[5]) + rv2.y;
                        sum[6] = bf16_round(sum[6]) + rv3.x; sum[7] = bf16_round(sum[7]) + rv3.y;
                    }
                    uint4 packed;
                    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&packed);
                    op[0] = __floats2bfloat162_rn(sum[0], sum[1]);
                    op[1] = __floats2bfloat162_rn(sum[2], sum[3]);
                    op[2] = __floats2bfloat162_rn(sum[4], sum[5]);
                    op[3] = __floats2bfloat162_rn(sum[6], sum[7]);
                    *reinterpret_cast<uint4*>(out + row_base) = packed;
                }
                __syncthreads();
            }
        }
    } else {
        // kFuseShared == true: 192 fc2_latent CTAs + 384 shared_down CTAs = 576 CTAs in 1 wave!
        constexpr int32_t kTotalPhase3bTasks = kFc2N16Blocks + kPhase3bV3ShTasks;  // 192 + 384 = 576
        bool waited_fc2 = (num_groups == 0);
        bool loaded_inv_rms = false;
        bool waited_sh = false;

        for (int32_t task = cta; task < kTotalPhase3bTasks; task += num_ctas) {
            if (task < kFc2N16Blocks) {
                int32_t const nb = task;
                int32_t const row_base = nb * 16;
                if (!waited_fc2) {
                    consumer_barrier_wait(&hdr->phase_sense[2].val, s_tag);
                    waited_fc2 = true;
                }
                if (!loaded_inv_rms && fuse_norm && (!kFc2Mxfp8 || !use_tc_dense)) {
                    if (tid < M) {
                        smem.stage.epilogue_v3.inv_rms[tid] = ld_cg_f32(&ws->inv_rms[tid]);
                    }
                    __syncthreads();
                    loaded_inv_rms = true;
                }

                if (use_tc_dense) {
                    int32_t const row_a = row_base + group;
                    int32_t const row_b = row_a + 8;
                    float acc[kMT][4] = {};

                    if constexpr (kFc2Mxfp8) {
                        uint8_t const* const w2l_u8 = reinterpret_cast<uint8_t const*>(fc2_lat_w);
                        constexpr int32_t kLatQChunks = kLatentH / 128;  // 6
                        for (int32_t q = warp; q < kLatQChunks; q += kPersistentWarps) {
                            mxfp8_mma_k128<kSmallM>(
                                acc, w2l_u8, fc2_lat_s, ws->y_norm_q, ws->y_norm_sf,
                                row_a, row_b, kLatentH, q, group, quad, M);
                        }
                    } else {
                        uint8_t const* const w2l_bytes = reinterpret_cast<uint8_t const*>(fc2_lat_w);
                        int32_t const chunk_base = warp * 3;  // 12 K64 chunks = 3/warp exact
#pragma unroll
                        for (int32_t step = 0; step < 3; ++step) {
                            int32_t const k_col = (chunk_base + step) * 64 + quad * 16;
                            int64_t const off = static_cast<int64_t>(k_col) * 2;
                            u32x8 const wa = ld_global_evict_v8(
                                w2l_bytes + static_cast<int64_t>(row_a) * kLatRowBytes + off);
                            u32x8 const wb = ld_global_evict_v8(
                                w2l_bytes + static_cast<int64_t>(row_b) * kLatRowBytes + off);
                            if (fuse_norm) {
#pragma unroll
                                for (int32_t mt = 0; mt < kMT; ++mt) {
                                    if (mt * 8 < M) {
                                        int32_t const tok = min(mt * 8 + group, M - 1);
                                        u32x8 const xs = load_normed_y_pre_v8(
                                            ws->y_pre + static_cast<int64_t>(tok) * kLatentH,
                                            fc2_norm_w, smem.stage.epilogue_v3.inv_rms[tok], k_col);
                                        float a0 = acc[mt][0], a1 = acc[mt][1], a2 = acc[mt][2], a3 = acc[mt][3];
#pragma unroll
                                        for (int32_t s = 0; s < 4; ++s) {
                                            bf16_mma_m16n8k16(a0, a1, a2, a3,
                                                              wa.v[2 * s], wb.v[2 * s],
                                                              wa.v[2 * s + 1], wb.v[2 * s + 1],
                                                              xs.v[2 * s], xs.v[2 * s + 1]);
                                        }
                                        acc[mt][0] = a0; acc[mt][1] = a1; acc[mt][2] = a2; acc[mt][3] = a3;
                                    }
                                }
                            } else {
                                bf16_mma_chunk64_mt<kSmallM>(acc, wa, wb, yn_bytes, kLatRowBytes, off, group, M);
                            }
                        }
                    }

#pragma unroll
                    for (int32_t mt = 0; mt < kMT; ++mt) {
                        if (mt * 8 < M) {
                            int32_t const r0 = mt * 8 + quad * 2;
                            int32_t const r1 = r0 + 1;
                            if (r0 < M) {
                                smem.stage.epilogue_v3.red[warp][r0][group] = acc[mt][0];
                                smem.stage.epilogue_v3.red[warp][r0][group + 8] = acc[mt][2];
                            }
                            if (r1 < M) {
                                smem.stage.epilogue_v3.red[warp][r1][group] = acc[mt][1];
                                smem.stage.epilogue_v3.red[warp][r1][group + 8] = acc[mt][3];
                            }
                        }
                    }
                    __syncthreads();

                    int32_t const total_f4 = M * 4;
                    for (int32_t v = tid; v < total_f4; v += kPersistentThreads) {
                        int32_t const m = v >> 2;
                        int32_t const c0 = (v & 3) * 4;
                        float s[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            s[j] = smem.stage.epilogue_v3.red[0][m][c0 + j] +
                                   smem.stage.epilogue_v3.red[1][m][c0 + j] +
                                   smem.stage.epilogue_v3.red[2][m][c0 + j] +
                                   smem.stage.epilogue_v3.red[3][m][c0 + j];
                        }
                        *reinterpret_cast<float4*>(
                            ws->phase3b_fc2_f32 + static_cast<int64_t>(m) * kModelH + row_base + c0) =
                            make_float4(s[0], s[1], s[2], s[3]);
                    }
                } else {
                    // M == 1 fc2_latent: 192 CTAs (16 rows/CTA = 4 rows/warp, 4x y activation reuse!)
                    float const ir0 = fuse_norm ? smem.stage.epilogue_v3.inv_rms[0] : 1.0f;
                    int32_t const r0 = row_base + warp * 4;
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

                    if constexpr (!kFc2Mxfp8) {
                        bf16 const* const w0_bf = reinterpret_cast<bf16 const*>(fc2_lat_w) +
                                                  static_cast<int64_t>(r0) * kLatentH;
                        bf16 const* const w1_bf = w0_bf + kLatentH;
                        bf16 const* const w2_bf = w1_bf + kLatentH;
                        bf16 const* const w3_bf = w2_bf + kLatentH;
                        for (int32_t col = lane * 16; col < kLatentH; col += 512) {
                            u32x8 const xv = fuse_norm
                                ? load_normed_y_pre_v8(ws->y_pre, fc2_norm_w, ir0, col)
                                : ld_global_coherent_v8(ws->y_normed + col);
                            u32x8 const wv0 = ld_global_evict_v8(w0_bf + col);
                            u32x8 const wv1 = ld_global_evict_v8(w1_bf + col);
                            u32x8 const wv2 = ld_global_evict_v8(w2_bf + col);
                            u32x8 const wv3 = ld_global_evict_v8(w3_bf + col);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                float const x0 = low_bf16(xv.v[i]);
                                float const x1 = high_bf16(xv.v[i]);
                                acc0 = fmaf(low_bf16(wv0.v[i]), x0, acc0);
                                acc0 = fmaf(high_bf16(wv0.v[i]), x1, acc0);
                                acc1 = fmaf(low_bf16(wv1.v[i]), x0, acc1);
                                acc1 = fmaf(high_bf16(wv1.v[i]), x1, acc1);
                                acc2 = fmaf(low_bf16(wv2.v[i]), x0, acc2);
                                acc2 = fmaf(high_bf16(wv2.v[i]), x1, acc2);
                                acc3 = fmaf(low_bf16(wv3.v[i]), x0, acc3);
                                acc3 = fmaf(high_bf16(wv3.v[i]), x1, acc3);
                            }
                        }
                    } else {
                        if (lane < kUpKGroups) {
                            int32_t const col = lane * 32;
                            float xf_lo[16], xf_hi[16];
                            if (fuse_norm) {
                                u32x8 const nw0 = ld_global_nc_v8(fc2_norm_w + col);
                                u32x8 const nw1 = ld_global_nc_v8(fc2_norm_w + col + 16);
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    float4 const yv = ld_cg_v4_f32(ws->y_pre + col + i * 4);
                                    xf_lo[2 * i]     = bf16_round((yv.x * ir0) * low_bf16(nw0.v[2 * i]));
                                    xf_hi[2 * i]     = bf16_round((yv.y * ir0) * high_bf16(nw0.v[2 * i]));
                                    xf_lo[2 * i + 1] = bf16_round((yv.z * ir0) * low_bf16(nw0.v[2 * i + 1]));
                                    xf_hi[2 * i + 1] = bf16_round((yv.w * ir0) * high_bf16(nw0.v[2 * i + 1]));
                                }
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    float4 const yv = ld_cg_v4_f32(ws->y_pre + col + 16 + i * 4);
                                    xf_lo[8 + 2 * i]     = bf16_round((yv.x * ir0) * low_bf16(nw1.v[2 * i]));
                                    xf_hi[8 + 2 * i]     = bf16_round((yv.y * ir0) * high_bf16(nw1.v[2 * i]));
                                    xf_lo[8 + 2 * i + 1] = bf16_round((yv.z * ir0) * low_bf16(nw1.v[2 * i + 1]));
                                    xf_hi[8 + 2 * i + 1] = bf16_round((yv.w * ir0) * high_bf16(nw1.v[2 * i + 1]));
                                }
                            } else {
                                u32x8 const xlo = ld_global_coherent_v8(ws->y_normed + col);
                                u32x8 const xhi = ld_global_coherent_v8(ws->y_normed + col + 16);
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    xf_lo[j] = low_bf16(xlo.v[j]);     xf_hi[j] = high_bf16(xlo.v[j]);
                                    xf_lo[8 + j] = low_bf16(xhi.v[j]); xf_hi[8 + j] = high_bf16(xhi.v[j]);
                                }
                            }
                            uint8_t const* const w2l_u8 = reinterpret_cast<uint8_t const*>(fc2_lat_w);
                            u32x8 const wb0 = ld_global_evict_v8(w2l_u8 + static_cast<int64_t>(r0) * kLatentH + col);
                            uint8_t const sc0 = ld_u8_nc(fc2_lat_s + static_cast<int64_t>(r0) * kUpKGroups + lane);
                            acc0 = ue8m0_fma(dot32_e4m3w_f32x(wb0, xf_lo, xf_hi), sc0, acc0);
                            u32x8 const wb1 = ld_global_evict_v8(w2l_u8 + static_cast<int64_t>(r0 + 1) * kLatentH + col);
                            uint8_t const sc1 = ld_u8_nc(fc2_lat_s + static_cast<int64_t>(r0 + 1) * kUpKGroups + lane);
                            acc1 = ue8m0_fma(dot32_e4m3w_f32x(wb1, xf_lo, xf_hi), sc1, acc1);
                            u32x8 const wb2 = ld_global_evict_v8(w2l_u8 + static_cast<int64_t>(r0 + 2) * kLatentH + col);
                            uint8_t const sc2 = ld_u8_nc(fc2_lat_s + static_cast<int64_t>(r0 + 2) * kUpKGroups + lane);
                            acc2 = ue8m0_fma(dot32_e4m3w_f32x(wb2, xf_lo, xf_hi), sc2, acc2);
                            u32x8 const wb3 = ld_global_evict_v8(w2l_u8 + static_cast<int64_t>(r0 + 3) * kLatentH + col);
                            uint8_t const sc3 = ld_u8_nc(fc2_lat_s + static_cast<int64_t>(r0 + 3) * kUpKGroups + lane);
                            acc3 = ue8m0_fma(dot32_e4m3w_f32x(wb3, xf_lo, xf_hi), sc3, acc3);
                        }
                    }

                    float const s0 = warp_reduce_sum_f32(acc0);
                    float const s1 = warp_reduce_sum_f32(acc1);
                    float const s2 = warp_reduce_sum_f32(acc2);
                    float const s3 = warp_reduce_sum_f32(acc3);
                    if (lane == 0) {
                        smem.stage.epilogue_v3.red[0][0][warp * 4] = s0;
                        smem.stage.epilogue_v3.red[0][0][warp * 4 + 1] = s1;
                        smem.stage.epilogue_v3.red[0][0][warp * 4 + 2] = s2;
                        smem.stage.epilogue_v3.red[0][0][warp * 4 + 3] = s3;
                    }
                    __syncthreads();
                    if (tid < 4) {
                        int32_t const c0 = tid * 4;
                        *reinterpret_cast<float4*>(ws->phase3b_fc2_f32 + row_base + c0) = make_float4(
                            smem.stage.epilogue_v3.red[0][0][c0],
                            smem.stage.epilogue_v3.red[0][0][c0 + 1],
                            smem.stage.epilogue_v3.red[0][0][c0 + 2],
                            smem.stage.epilogue_v3.red[0][0][c0 + 3]);
                    }
                }

                bool const is_last3 = producer_barrier_arrive(
                    &hdr->splitk_cnt[kPhase3bSlotBase + nb].val, nullptr, 3, s_tag);
                if (tid == 0) smem.ctrl.flag = is_last3 ? 1 : 0;
                __syncthreads();
                if (smem.ctrl.flag) {
                    shortcut_v3_combine_16cols(
                        ws->phase3b_fc2_f32, ws->phase3b_sh_f32[0], ws->phase3b_sh_f32[1],
                        residual, out, nb, M, use_tc_dense);
                }
            } else {
                // Concurrent 384-CTA shared_down! Waits ONLY on shared_up (phase_sense[4]).
                int32_t const sd_task = task - kFc2N16Blocks;
                int32_t const nb = sd_task >> 1;
                int32_t const sub = sd_task & 1;
                if (!waited_sh) {
                    consumer_barrier_wait(&hdr->phase_sense[4].val, s_tag);
                    waited_sh = true;
                }

                if (use_tc_dense) {
                    // M >= 2: 192 N16 blocks x 2 K-halves = 384 concurrent TC MMA CTAs!
                    int32_t const row_base = nb * 16;
                    int32_t const row_a = row_base + group;
                    int32_t const row_b = row_a + 8;
                    float acc[kMT][4] = {};

                    if (sh_dn_is_mxfp8) {
                        uint8_t const* const sdw_u8 = reinterpret_cast<uint8_t const*>(sh_dn_w);
                        int32_t const half_q = shared_inter >> 8;  // 12 (3072) or 16 (4096)
                        int32_t const q_begin = sub * half_q;
                        int32_t const q_end = q_begin + half_q;
                        for (int32_t q = q_begin + warp; q < q_end; q += kPersistentWarps) {
                            mxfp8_mma_k128<kSmallM>(
                                acc, sdw_u8, sh_dn_s, ws->shared_mid_q, ws->shared_mid_sf,
                                row_a, row_b, shared_inter, q, group, quad, M);
                        }
                    } else {
                        uint8_t const* const sdw_bytes = reinterpret_cast<uint8_t const*>(sh_dn_w);
                        uint8_t const* const sm_bytes = reinterpret_cast<uint8_t const*>(ws->shared_mid);
                        int64_t const sh_row_bytes = static_cast<int64_t>(shared_inter) * 2;
                        int32_t const half_c = shared_inter >> 7;  // 24 (3072) or 32 (4096)
                        int32_t const c_begin = sub * half_c;
                        int32_t const c_end = c_begin + half_c;
                        for (int32_t c = c_begin + warp; c < c_end; c += kPersistentWarps) {
                            int64_t const off = static_cast<int64_t>(c) * 128 + quad * 32;
                            u32x8 const wa = ld_global_evict_v8(
                                sdw_bytes + static_cast<int64_t>(row_a) * sh_row_bytes + off);
                            u32x8 const wb = ld_global_evict_v8(
                                sdw_bytes + static_cast<int64_t>(row_b) * sh_row_bytes + off);
                            bf16_mma_chunk64_mt<kSmallM>(acc, wa, wb, sm_bytes, sh_row_bytes, off, group, M);
                        }
                    }

#pragma unroll
                    for (int32_t mt = 0; mt < kMT; ++mt) {
                        if (mt * 8 < M) {
                            int32_t const r0 = mt * 8 + quad * 2;
                            int32_t const r1 = r0 + 1;
                            if (r0 < M) {
                                smem.stage.epilogue_v3.red[warp][r0][group] = acc[mt][0];
                                smem.stage.epilogue_v3.red[warp][r0][group + 8] = acc[mt][2];
                            }
                            if (r1 < M) {
                                smem.stage.epilogue_v3.red[warp][r1][group] = acc[mt][1];
                                smem.stage.epilogue_v3.red[warp][r1][group + 8] = acc[mt][3];
                            }
                        }
                    }
                    __syncthreads();

                    int32_t const total_f4 = M * 4;
                    for (int32_t v = tid; v < total_f4; v += kPersistentThreads) {
                        int32_t const m = v >> 2;
                        int32_t const c0 = (v & 3) * 4;
                        float s[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            s[j] = smem.stage.epilogue_v3.red[0][m][c0 + j] +
                                   smem.stage.epilogue_v3.red[1][m][c0 + j] +
                                   smem.stage.epilogue_v3.red[2][m][c0 + j] +
                                   smem.stage.epilogue_v3.red[3][m][c0 + j];
                        }
                        *reinterpret_cast<float4*>(
                            ws->phase3b_sh_f32[sub] + static_cast<int64_t>(m) * kModelH + row_base + c0) =
                            make_float4(s[0], s[1], s[2], s[3]);
                    }
                } else {
                    // M == 1: 384 N8 CTAs (8 rows/CTA = 2 rows/warp) -> phase3b_sh_f32[0]
                    int32_t const sd_row_base = nb * 16 + sub * 8;
                    int32_t const r0 = sd_row_base + warp * 2;
                    int32_t const r1 = r0 + 1;
                    float acc0 = 0.0f;
                    float acc1 = 0.0f;

                    if (!sh_dn_is_mxfp8) {
                        bf16 const* const s0_bf = reinterpret_cast<bf16 const*>(sh_dn_w) +
                                                  static_cast<int64_t>(r0) * shared_inter;
                        bf16 const* const s1_bf = s0_bf + shared_inter;
                        for (int32_t col = lane * 16; col < shared_inter; col += 512) {
                            u32x8 const xv = ld_global_coherent_v8(ws->shared_mid + col);
                            u32x8 const wv0 = ld_global_evict_v8(s0_bf + col);
                            u32x8 const wv1 = ld_global_evict_v8(s1_bf + col);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                float const x0 = low_bf16(xv.v[i]);
                                float const x1 = high_bf16(xv.v[i]);
                                acc0 = fmaf(low_bf16(wv0.v[i]), x0, acc0);
                                acc0 = fmaf(high_bf16(wv0.v[i]), x1, acc0);
                                acc1 = fmaf(low_bf16(wv1.v[i]), x0, acc1);
                                acc1 = fmaf(high_bf16(wv1.v[i]), x1, acc1);
                            }
                        }
                    } else {
                        int32_t const sh_blocks = shared_inter >> 5;
                        uint8_t const* const s0_u8 = reinterpret_cast<uint8_t const*>(sh_dn_w) +
                                                     static_cast<int64_t>(r0) * shared_inter;
                        uint8_t const* const s1_u8 = s0_u8 + shared_inter;
                        uint8_t const* const sc0_p = sh_dn_s + static_cast<int64_t>(r0) * sh_blocks;
                        uint8_t const* const sc1_p = sc0_p + sh_blocks;
                        for (int32_t blk_base = 0; blk_base < sh_blocks; blk_base += 32) {
                            int32_t const blk = blk_base + lane;
                            int32_t const col = blk * 32;
                            u32x8 const xlo = ld_global_coherent_v8(ws->shared_mid + col);
                            u32x8 const xhi = ld_global_coherent_v8(ws->shared_mid + col + 16);
                            float xf_lo[16], xf_hi[16];
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                xf_lo[j] = low_bf16(xlo.v[j]);     xf_hi[j] = high_bf16(xlo.v[j]);
                                xf_lo[8 + j] = low_bf16(xhi.v[j]); xf_hi[8 + j] = high_bf16(xhi.v[j]);
                            }
                            u32x8 const wb0 = ld_global_evict_v8(s0_u8 + col);
                            uint8_t const sc0 = ld_u8_nc(sc0_p + blk);
                            acc0 = ue8m0_fma(dot32_e4m3w_f32x(wb0, xf_lo, xf_hi), sc0, acc0);
                            u32x8 const wb1 = ld_global_evict_v8(s1_u8 + col);
                            uint8_t const sc1 = ld_u8_nc(sc1_p + blk);
                            acc1 = ue8m0_fma(dot32_e4m3w_f32x(wb1, xf_lo, xf_hi), sc1, acc1);
                        }
                    }

                    float const s0 = warp_reduce_sum_f32(acc0);
                    float const s1 = warp_reduce_sum_f32(acc1);
                    if (lane == 0) {
                        smem.stage.epilogue_v3.red[0][0][warp * 2] = s0;
                        smem.stage.epilogue_v3.red[0][0][warp * 2 + 1] = s1;
                    }
                    __syncthreads();
                    if (tid < 2) {
                        int32_t const c0 = tid * 4;
                        *reinterpret_cast<float4*>(ws->phase3b_sh_f32[0] + sd_row_base + c0) = make_float4(
                            smem.stage.epilogue_v3.red[0][0][c0],
                            smem.stage.epilogue_v3.red[0][0][c0 + 1],
                            smem.stage.epilogue_v3.red[0][0][c0 + 2],
                            smem.stage.epilogue_v3.red[0][0][c0 + 3]);
                    }
                }

                bool const is_last3 = producer_barrier_arrive(
                    &hdr->splitk_cnt[kPhase3bSlotBase + nb].val, nullptr, 3, s_tag);
                if (tid == 0) smem.ctrl.flag = is_last3 ? 1 : 0;
                __syncthreads();
                if (smem.ctrl.flag) {
                    shortcut_v3_combine_16cols(
                        ws->phase3b_fc2_f32, ws->phase3b_sh_f32[0], ws->phase3b_sh_f32[1],
                        residual, out, nb, M, use_tc_dense);
                }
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
    int32_t grid_ctas_v3[4][2][2] = {};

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
        qf_persistent_shortcut_moe_v2_kernel<F1_, F2_, true, true>, kPersistentThreads, 0, dev);             \
    grid_ctas_v3[IDX_][0][0] = query_persistent_ctas_v2(                                                     \
        qf_persistent_shortcut_moe_v3_kernel<F1_, F2_, false, false>, kPersistentThreads, 0, dev);           \
    grid_ctas_v3[IDX_][1][0] = query_persistent_ctas_v2(                                                     \
        qf_persistent_shortcut_moe_v3_kernel<F1_, F2_, true, false>, kPersistentThreads, 0, dev);            \
    grid_ctas_v3[IDX_][0][1] = query_persistent_ctas_v2(                                                     \
        qf_persistent_shortcut_moe_v3_kernel<F1_, F2_, false, true>, kPersistentThreads, 0, dev);            \
    grid_ctas_v3[IDX_][1][1] = query_persistent_ctas_v2(                                                     \
        qf_persistent_shortcut_moe_v3_kernel<F1_, F2_, true, true>, kPersistentThreads, 0, dev)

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
        int32_t kernel_ver,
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
        int32_t shared_inter,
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
    if (kernel_ver >= 3) {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg,
            qf_persistent_shortcut_moe_v3_kernel<kFc1Mxfp8, kFc2Mxfp8, kSmallM, kFuseShared>,
            x_ptr, gate_w_ptr, bias_ptr, fc1_w_ptr, fc1_s_ptr,
            w1_ptr, w1_s_ptr, w2_ptr, w2_s_ptr,
            fc2_norm_ptr, fc2_w_ptr, fc2_s_ptr,
            sh_x_ptr, sh_up_w_ptr, sh_up_s_ptr, sh_dn_w_ptr, sh_dn_s_ptr,
            res_ptr, out_ptr, hdr_ptr, ws_ptr, M, shared_inter,
            clamp_limit, inv_clamp_limit, shared_clamp_limit, inv_shared_clamp_limit,
            fc2_norm_eps, routed_scale, has_bias, bias_is_bf16,
            bias_on_logits, renormalize, pdl));
    } else if (kernel_ver == 2) {
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg,
            qf_persistent_shortcut_moe_v2_kernel<kFc1Mxfp8, kFc2Mxfp8, kSmallM, kFuseShared>,
            x_ptr, gate_w_ptr, bias_ptr, fc1_w_ptr, fc1_s_ptr,
            w1_ptr, w1_s_ptr, w2_ptr, w2_s_ptr,
            fc2_norm_ptr, fc2_w_ptr, fc2_s_ptr,
            sh_x_ptr, sh_up_w_ptr, sh_up_s_ptr, sh_dn_w_ptr, sh_dn_s_ptr,
            res_ptr, out_ptr, hdr_ptr, ws_ptr, M, shared_inter,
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
            res_ptr, out_ptr, hdr_ptr, ws_ptr, M, shared_inter,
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
    int32_t shared_inter = 0;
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
                        suw.dim() == 2 && suw.size(1) == kModelH &&
                        (suw.size(0) == kModelH || suw.size(0) == kMaxSharedInter) &&
                        (su_fp8 ? (suw.element_size() == 1) : (suw.dtype() == torch::kBFloat16)),
                    "qf_persistent_shortcut_moe_with_shared: invalid shared_up_w (expected [3072|4096, 3072])");
        shared_inter = static_cast<int32_t>(suw.size(0));
        TORCH_CHECK(sdw.is_cuda() && sdw.device() == x.device() && sdw.is_contiguous() &&
                        sdw.dim() == 2 && sdw.size(0) == kModelH && sdw.size(1) == shared_inter &&
                        (sd_fp8 ? (sdw.element_size() == 1) : (sdw.dtype() == torch::kBFloat16)),
                    "qf_persistent_shortcut_moe_with_shared: invalid shared_down_w (expected [3072, shared_inter])");
        sh_x_ptr = reinterpret_cast<bf16 const*>(sx.data_ptr());
        sh_up_w_ptr = suw.data_ptr();
        sh_dn_w_ptr = sdw.data_ptr();
        if (su_fp8) {
            const auto& sus = shared_up_scale.value();
            TORCH_CHECK(sus.is_cuda() && sus.device() == x.device() && sus.is_contiguous() &&
                            sus.element_size() == 1 && sus.dim() == 2 &&
                            sus.size(0) == shared_inter && sus.size(1) == kModelH / 32,
                        "qf_persistent_shortcut_moe_with_shared: shared_up_scale must be [shared_inter, 96] ue8m0/uint8");
            sh_up_s_ptr = reinterpret_cast<uint8_t const*>(sus.data_ptr());
        }
        if (sd_fp8) {
            const auto& sds = shared_down_scale.value();
            TORCH_CHECK(sds.is_cuda() && sds.device() == x.device() && sds.is_contiguous() &&
                            sds.element_size() == 1 && sds.dim() == 2 &&
                            sds.size(0) == kModelH && sds.size(1) == shared_inter / 32,
                        "qf_persistent_shortcut_moe_with_shared: shared_down_scale must be [3072, shared_inter/32] ue8m0/uint8");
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

    int32_t const mode_idx = (fc1_is_mxfp8 ? 2 : 0) | (fc2_is_mxfp8 ? 1 : 0);
    int32_t const fs_i = fuse_shared ? 1 : 0;
    // v3 uses kSmallM=true exclusively for M==1 (96.3 us zero-buffer warp-reduce, 1.26x vs v2)
    // and !kSmallM (true SM120 mxf8f6f4 TC + 128-CTA MMA Router) for ALL M=2..16 (1.6x-2.01x vs v2).
    int32_t const sm_i_v3 = (M == 1) ? 1 : 0;
    bool const use_v3 = shortcut_v3_enabled() &&
                        (g_sc_state.grid_ctas_v3[mode_idx][sm_i_v3][fs_i] >= 1);
    bool const small_m = use_v3 ? (M == 1) : (M <= kSmallMThreshold);
    int32_t const sm_i = small_m ? 1 : 0;
    bool const use_v2 = !use_v3 && shortcut_v2_enabled() &&
                        (g_sc_state.grid_ctas_v2[mode_idx][sm_i][fs_i] >= 1);
    int32_t const kernel_ver = use_v3 ? 3 : (use_v2 ? 2 : 1);
    int32_t const num_ctas = use_v3
        ? g_sc_state.grid_ctas_v3[mode_idx][sm_i][fs_i]
        : (use_v2 ? g_sc_state.grid_ctas_v2[mode_idx][sm_i][fs_i]
                  : g_sc_state.grid_ctas[mode_idx][sm_i][fs_i]);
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

#define LAUNCH_SC_VARIANT(F1_, F2_, SM_, FS_)                                             \
    launch_shortcut_persistent<F1_, F2_, SM_, FS_>(                                       \
        num_ctas, kernel_ver, stream, pdl, x_ptr, gw_ptr, bias_ptr, fc1_w_ptr, fc1_s_ptr, \
        w1_ptr, w1_s_ptr, w2_ptr, w2_s_ptr, fc2_norm_ptr, fc2_w_ptr, fc2_s_ptr,           \
        sh_x_ptr, sh_up_w_ptr, sh_up_s_ptr, sh_dn_w_ptr, sh_dn_s_ptr,                     \
        res_ptr, out_ptr, hdr_ptr, ws_ptr, M, shared_inter,                               \
        clim, inv_clim, sclim, inv_sclim,                                                 \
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
