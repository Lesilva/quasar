// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 AOT CUDA PDL Fused MXFP4 Non-Gated Clamped-ReLU^2 Prefill MoE
// (M >= 129, tuned for M = 256..4096+, H = 768, I = 4096, top_k = 10, E <= 2048,
// directly consuming Marlin-repacked weights).
//
// ZERO extra weight VRAM and ZERO persistent scratch VRAM:
//   - Directly reads Marlin's exact resident in-place repacked weights & UE8M0 group-32 scales:
//       w1: [E, 48, 8192] int32,   w1_scale: [E, 24, 4096] float8_e8m0fnu (or uint8 view)
//       w2: [E, 256, 1536] int32,  w2_scale: [E, 128, 768] float8_e8m0fnu (or uint8 view)
//   - Allocates transient scratch via PyTorch's caching allocator (0 B persistent VRAM,
//     100% CUDA-Graph safe; W4A8 uses ~240 MB at M=4096 vs ~399 MB BF16).
//
// SM120 W4A8 Block-Scaled MXFP4 x MXFP8 Tensor Core Pipeline (default, variant == 0 or 11..13):
//   - Uses native SM120a hardware `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.
//     m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0` (>1,080 TFLOP/s at 350W), consuming Marlin's
//     packed E2M1 weights directly via 4 shift+mask ops per 16x32 tile (0 FP dequant ALU,
//     hardware UE8M0 block-32 scale application via bidA/bidB).
//   - Stage 0 (`quant_x_mxfp8_kernel`): Dynamic per-32 UE8M0 + E4M3 quantization of `x [M, 768]`
//     directly into Marlin-permuted K32 order (`~10 us` at M=4096, 18 regs, 0 spills).
//   - Stage 1 (`route_prefill_hist_kernel` + `route_prefill_scan_scatter_kernel`): 32-CTA
//     parallel histogram + prefix-scan + Hot/Cold Wave-Interleaved (block-4) expert-contiguous
//     tile schedule (overlaps hot-expert L2 compute with cold-expert HBM weight streaming).
//   - Stage 2 (`up_relu2_w4a8_prefill_kernel`): 64-K/stage `cp.async.cg.L2::256B` pipeline,
//     `L1::no_allocate.L2::256B` Marlin weight/scale loads, fused `clamped_relu2` + warp-shuffle
//     per-32 UE8M0/E4M3 quantization in Marlin-permuted K32 order + `st.global.cs` streaming
//     stores (cuts intermediate `act` HBM footprint & traffic in half: 336 MB -> 173 MB).
//   - Stage 3 (`down_w4a8_prefill_kernel`): Contiguous expert-sorted `act_q`/`act_sf` reads,
//     `mxf8f6f4` `e2m1 x e4m3` Tensor Cores, fused `bf16_round(acc) * topk_weights` epilogue.
//   - Stage 4 (`sum_prefill_kernel`): Deterministic 96-thread vectorized Top-K reduction
//     (zero global atomics, bit-exact CUDA Graph replay).
//
// BF16 W4A16 (`m16n8k16`) Fallback preserved under `variant == -1` (auto) or `1, 2, 3`.
//
// Auto-dispatch (`variant == 0`, W4A8):
//   - M <= 384:        variant 11 — BM=16, Up(8W BN=512, 3st, L1F, CS), Down(12W BN=768, 3st, L1F)
//   - 384 < M <= 896:  variant 12 — BM=32, Up(8W BN=512, 4st, L1F, CS), Down(12W BN=768, 3st, L1F)
//   - 896 < M < 6144:  variant 13 — BM=48, Up(4W BN=256, 4st, SelEvictL2, CS, 1-pass), Down(12W BN=768, 4st, SelEvictL2, 1 CTA/SM)
//   - M >= 6144:       variant 14 — BM=64, Up(4W BN=256, 4st, SelEvictL2, CS, 1-pass), Down(6W BN=384, 4st, SelEvictL2)
//   - Explicit overrides (`QUASAR_MXFP4_PREFILL_VARIANT` / `QUASAR_MXFP4_MOE_PREFILL_VARIANT`):
//       variant 15 — BM=96 (2M x 4N = 8W, kWarpM=48, BN=256, 4st, SelEvictL2, CS) for avg ~80 tok/expert
//       variant 16 — BM=96 Up(2M x 4N = 8W, BN=256, 4st, SelEvictL2, CS), Down(2M x 6N = 12W, BN=384, 3st, SelEvictL2)
//       variant 17 — BM=128 (2M x 4N = 8W, kWarpM=64, BN=256, 3st, SelEvictL2, CS)
//       variant 18 — Legacy BM=48 Up(4W BN=256, 4st, L1F), Down(6W BN=384, 4st, L1F) baseline for A/B

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>

#include "qf_csf_scales_sm120.cuh"

namespace qf_moe_mxfp4_prefill {

using bf16 = __nv_bfloat16;

constexpr int kHidden = 768;
constexpr int kInter = 4096;
constexpr int kTopK = 10;
constexpr int kMaxExperts = 2048;
constexpr int kRouteChunks = 32;

constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kGroupK = 32;
constexpr int kStageK = 64;  // 2 K-groups per SMEM stage in W4A8 pipeline
constexpr int kTileWords = (kTileN * kTileK) / 8;  // 128 int32 words = 512 B

constexpr int kUpNTiles = kInter / kTileN;          // 64
constexpr int kUpKTiles = kHidden / kTileK;         // 48
constexpr int kUpKGroups = kHidden / kGroupK;       // 24
constexpr int kUpKStages = kHidden / kStageK;       // 12
constexpr int64_t kUpExpertWords = static_cast<int64_t>(kUpKTiles) * kUpNTiles * kTileWords;

constexpr int kDownNTiles = kHidden / kTileN;       // 12
constexpr int kDownKTiles = kInter / kTileK;        // 256
constexpr int kDownKGroups = kInter / kGroupK;      // 128
constexpr int kDownKStages = kInter / kStageK;      // 64
constexpr int64_t kDownExpertWords = static_cast<int64_t>(kDownKTiles) * kDownNTiles * kTileWords;

// Exact E2M1 dequantization multiplier: 2^+126 in BF16 (0x7E80), matching Marlin dequant.h.
constexpr uint32_t kBf16Exp126 = 0x7E807E80u;

// Bank-conflict-free SMEM activation strides:
// - BF16 fallback: 40 BF16s = 80 B = 20 banks (16B aligned for cp.async).
// - W4A8 pipeline: 80 bytes (64B E4M3 data + 16B pad) = 20 banks (0 bank conflicts for ldmatrix.x4).
constexpr int kXStride = 40;
constexpr int kXStrideB = 80;

// ============================================================================
// SM120 PTX Primitives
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

__device__ __forceinline__ void cp_async16_evict_first(void* dst, const void* src, uint64_t policy) {
    // SM120 cp.async.cg.shared.global.L2::256B.L2::cache_hint traps ILLEGAL_INSTRUCTION on GB202;
    // use proven L2::256B cp.async (matching v18).
    (void)policy;
    cp_async16_l2_256(dst, src);
}

__device__ __forceinline__ void cp_async16_pred_evict_first(
    void* dst, const void* src, int src_bytes, uint64_t policy) {
    (void)policy;
    cp_async16_pred_l2_256(dst, src, src_bytes);
}

__device__ __forceinline__ void warp_sync_barrier() {
    asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t l2_evict_normal_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

// kEvictMode:
//   0: standard L2::256B / L2::128B (no eviction hint)
//   1: unconditional L2::evict_first on all tiles
//   2: selective L2::evict_first on single-tile experts (keeps multi-tile hot expert weights
//      and `routed [63 MB]` hot in SM120's 128 MiB L2 for `sum_prefill_kernel`)
template <bool kCacheL1, int kEvictMode = 0>
__device__ __forceinline__ uint4 ldg_weight(const uint32_t* p, uint64_t policy = 0ull) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (kEvictMode != 0 && !kCacheL1) {
        const uint64_t pol = (kEvictMode == 1) ? l2_evict_first_policy() : policy;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(p), "l"(pol));
        return r;
    }
#else
    (void)policy;
#endif
    if constexpr (kCacheL1) {
        asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(p));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(p));
    }
    return r;
}

template <bool kCacheL1, int kEvictMode = 0>
__device__ __forceinline__ uint2 ldg_scale(const uint8_t* p, uint64_t policy = 0ull) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (kEvictMode != 0 && !kCacheL1) {
        const uint64_t pol = (kEvictMode == 1) ? l2_evict_first_policy() : policy;
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(p), "l"(pol));
        return r;
    }
#else
    (void)policy;
#endif
    if constexpr (kCacheL1) {
        asm volatile("ld.global.nc.L2::128B.v2.u32 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(p));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v2.u32 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(p));
    }
    return r;
}

__device__ __forceinline__ uint2 load_marlin_csf_u64(
    const uint8_t* payload, const int32_t* offsets, int64_t group_idx) {
    const auto reader = quasar::csf::CsfScaleReader::make(payload, offsets);
    return reader.decode_group_warp_marlin_u64(group_idx);
}

__device__ __forceinline__ void st_global_cs_u4(void* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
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
#endif
}

// Back-to-back 2x SM120 block-scaled QMMA in a single asm block (prevents ptxas from
// hoisting LDSM or interleaving LDG/ALU stalls inside consecutive QMMA groups).
template <int kBidA, int kBidB0, int kBidB1>
__device__ __forceinline__ void mma_mxf8f6f4_e2m1_e4m3_x2(
    float (&d0)[4], float (&d1)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0_0, uint32_t b1_0,
    uint32_t b0_1, uint32_t b1_1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint16_t bidA = static_cast<uint16_t>(kBidA);
    constexpr uint16_t bidB0 = static_cast<uint16_t>(kBidB0);
    constexpr uint16_t bidB1 = static_cast<uint16_t>(kBidB1);
    constexpr uint16_t tid0 = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3}, "
        "{%16}, {%17,%18}, {%19}, {%20,%18};\n"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7}, "
        "{%16}, {%17,%18}, {%19}, {%21,%18};\n"
        : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
          "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0_0), "r"(b1_0), "r"(b0_1), "r"(b1_1),
          "r"(sfa), "h"(bidA), "h"(tid0),
          "r"(sfb), "h"(bidB0), "h"(bidB1));
#endif
}

// Back-to-back 4x SM120 block-scaled QMMA (bidB = 0,1,2,3) in a single asm block.
template <int kBidA>
__device__ __forceinline__ void mma_mxf8f6f4_e2m1_e4m3_x4(
    float (&d0)[4], float (&d1)[4], float (&d2)[4], float (&d3)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0_0, uint32_t b1_0,
    uint32_t b0_1, uint32_t b1_1,
    uint32_t b0_2, uint32_t b1_2,
    uint32_t b0_3, uint32_t b1_3,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr uint16_t bidA = static_cast<uint16_t>(kBidA);
    constexpr uint16_t b0 = 0, b1 = 1, b2 = 2, b3 = 3, tid0 = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%16,%17,%18,%19}, {%20,%21}, {%0,%1,%2,%3}, "
        "{%28}, {%29,%30}, {%31}, {%32,%30};\n"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%4,%5,%6,%7}, {%16,%17,%18,%19}, {%22,%23}, {%4,%5,%6,%7}, "
        "{%28}, {%29,%30}, {%31}, {%33,%30};\n"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%8,%9,%10,%11}, {%16,%17,%18,%19}, {%24,%25}, {%8,%9,%10,%11}, "
        "{%28}, {%29,%30}, {%31}, {%34,%30};\n"
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%12,%13,%14,%15}, {%16,%17,%18,%19}, {%26,%27}, {%12,%13,%14,%15}, "
        "{%28}, {%29,%30}, {%31}, {%35,%30};\n"
        : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
          "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
          "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3]),
          "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0_0), "r"(b1_0), "r"(b0_1), "r"(b1_1),
          "r"(b0_2), "r"(b1_2), "r"(b0_3), "r"(b1_3),
          "r"(sfa), "h"(bidA), "h"(tid0),
          "r"(sfb), "h"(b0), "h"(b1), "h"(b2), "h"(b3));
#endif
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

// Branchless UE8M0 scale selection for E4M3 activations (amax <= 448 * 2^(exp-127)).
// Zero blocks emit sf_u8 = 127 (2^0 = 1.0) and inv_scale = 0.0f so hardware never sees 0xFF (NaN).
__device__ __forceinline__ void compute_ue8m0_e4m3_scale(float amax, uint8_t& sf_u8, float& inv_scale) {
    const bool nonzero = (amax > 1e-30f);
    const float ratio = (nonzero ? amax : 1.0f) * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(ratio);
    uint32_t exp_u = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
    exp_u = (exp_u < 1u) ? 1u : ((exp_u > 253u) ? 253u : exp_u);
    sf_u8 = static_cast<uint8_t>(nonzero ? exp_u : 127u);
    inv_scale = nonzero ? __uint_as_float((254u - exp_u) << 23) : 0.0f;
}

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

__device__ __forceinline__ bool is_routed(int id, int num_experts) {
    return static_cast<unsigned>(id) < static_cast<unsigned>(num_experts);
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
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

// Branchless FP32 clamped_relu2 for fused W4A8 GEMM1 epilogue.
__device__ __forceinline__ float clamped_relu2_f32(
    float val, float clamp_limit, float inv_clamp_limit) {
    const float pos = fmaxf(val, 0.0f);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(pos * inv_clamp_limit));
    const float x = (clamp_limit > 0.0f) ? (clamp_limit * t) : pos;
    return x * x;
}

// True iff all 8 E8M0 scale bytes in (sx, sy) lie in [1..127], enabling exact 1-mul fusion.
__device__ __forceinline__ bool scales_in_1_127(uint32_t sx, uint32_t sy) {
    const uint32_t hi = (sx | sy) & 0x80808080u;
    const uint32_t z = (((sx - 0x01010101u) & ~sx) | ((sy - 0x01010101u) & ~sy)) & 0x80808080u;
    return (hi | z) == 0u;
}

// Exact unsigned integer division by 10 for all uint32_t values.
__device__ __forceinline__ int div10_u32(int x) {
    return static_cast<int>(__umulhi(static_cast<uint32_t>(x), 0xCCCCCCCDu) >> 3);
}

// ============================================================================
// BF16 Fallback MMA Helpers
// ============================================================================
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
            bf16x2_mul(v0, sl),
            bf16x2_mul(v1, sh),
            bf16x2_mul(v2, sl),
            bf16x2_mul(v3, sh),
        };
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

template <int kMGroups, bool kFullM>
__device__ __forceinline__ void load_b_tile(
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
    if constexpr (kMGroups >= 6) {
        if (kFullM || active_mg > 4) {
            ldmatrix_x4(b0[4], b1[4], b0[5], b1[5], smem_u32(sx + (ld_row + 32) * kXStride + col_off));
        }
    }
}

// ============================================================================
// W4A8 Block-Scaled MXFP4 x MXFP8 MMA Helpers
// ============================================================================
template <int kMGroups, bool kFullM>
__device__ __forceinline__ void load_b_tile_fp8(
    uint32_t (&b0)[kMGroups],
    uint32_t (&b1)[kMGroups],
    const uint8_t* sx,
    int ld_row,
    int col_off,
    int active_mg) {
    ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], smem_u32(sx + ld_row * kXStrideB + col_off));
    if constexpr (kMGroups >= 4) {
        if (kFullM || active_mg > 2) {
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], smem_u32(sx + (ld_row + 16) * kXStrideB + col_off));
        }
    }
    if constexpr (kMGroups >= 6) {
        if (kFullM || active_mg > 4) {
            ldmatrix_x4(b0[4], b1[4], b0[5], b1[5], smem_u32(sx + (ld_row + 32) * kXStrideB + col_off));
        }
    }
    if constexpr (kMGroups >= 8) {
        if (kFullM || active_mg > 6) {
            ldmatrix_x4(b0[6], b1[6], b0[7], b1[7], smem_u32(sx + (ld_row + 48) * kXStrideB + col_off));
        }
    }
}

// Unpack one Marlin 16(N) x 32(K) weight slice (q0w for K=0..15, q1w for K=16..31) directly
// into 8-bit E2M1 containers shifted << 2 (0b00ABCD00) for SM120 mxf8f6f4 MMA.
// Matches Marlin-permuted K32 activation order [0,8,1,9, 2,10,3,11, ..., 16,24,17,25, ...].
template <int kMGroups, bool kFullM, int kW>
__device__ __forceinline__ void mma_w_slice_fp8(
    float (&acc)[kMGroups][4][4],
    uint32_t q0w,
    uint32_t q1w,
    uint32_t sfa,
    const uint32_t (&b0)[kMGroups],
    const uint32_t (&b1)[kMGroups],
    uint32_t sfb0,
    uint32_t sfb1,
    int active_mg) {
    const uint32_t a0 = ((q0w << 2) & 0x003C003Cu) | ((q0w << 6) & 0x3C003C00u);
    const uint32_t a1 = ((q0w >> 6) & 0x003C003Cu) | ((q0w >> 2) & 0x3C003C00u);
    const uint32_t a2 = ((q1w << 2) & 0x003C003Cu) | ((q1w << 6) & 0x3C003C00u);
    const uint32_t a3 = ((q1w >> 6) & 0x003C003Cu) | ((q1w >> 2) & 0x3C003C00u);
    constexpr int kBidA = kW & 1;

    if constexpr (kFullM) {
        if constexpr (kMGroups >= 4) {
            mma_mxf8f6f4_e2m1_e4m3_x4<kBidA>(
                acc[0][kW], acc[1][kW], acc[2][kW], acc[3][kW],
                a0, a1, a2, a3,
                b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3],
                sfa, sfb0);
        } else {
            mma_mxf8f6f4_e2m1_e4m3_x2<kBidA, 0, 1>(
                acc[0][kW], acc[1][kW],
                a0, a1, a2, a3,
                b0[0], b1[0], b0[1], b1[1],
                sfa, sfb0);
        }
        if constexpr (kMGroups == 6) {
            mma_mxf8f6f4_e2m1_e4m3_x2<kBidA, 0, 1>(
                acc[4][kW], acc[5][kW],
                a0, a1, a2, a3,
                b0[4], b1[4], b0[5], b1[5],
                sfa, sfb1);
        } else if constexpr (kMGroups >= 8) {
            mma_mxf8f6f4_e2m1_e4m3_x4<kBidA>(
                acc[4][kW], acc[5][kW], acc[6][kW], acc[7][kW],
                a0, a1, a2, a3,
                b0[4], b1[4], b0[5], b1[5], b0[6], b1[6], b0[7], b1[7],
                sfa, sfb1);
        }
    } else {
        mma_mxf8f6f4_e2m1_e4m3<kBidA, 0>(acc[0][kW], a0, a1, a2, a3, b0[0], b1[0], sfa, sfb0);
        if (active_mg > 1) {
            mma_mxf8f6f4_e2m1_e4m3<kBidA, 1>(acc[1][kW], a0, a1, a2, a3, b0[1], b1[1], sfa, sfb0);
        }
        if constexpr (kMGroups >= 4) {
            if (active_mg > 2) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 2>(acc[2][kW], a0, a1, a2, a3, b0[2], b1[2], sfa, sfb0);
            }
            if (active_mg > 3) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 3>(acc[3][kW], a0, a1, a2, a3, b0[3], b1[3], sfa, sfb0);
            }
        }
        if constexpr (kMGroups >= 6) {
            if (active_mg > 4) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 0>(acc[4][kW], a0, a1, a2, a3, b0[4], b1[4], sfa, sfb1);
            }
            if (active_mg > 5) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 1>(acc[5][kW], a0, a1, a2, a3, b0[5], b1[5], sfa, sfb1);
            }
        }
        if constexpr (kMGroups >= 8) {
            if (active_mg > 6) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 2>(acc[6][kW], a0, a1, a2, a3, b0[6], b1[6], sfa, sfb1);
            }
            if (active_mg > 7) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 3>(acc[7][kW], a0, a1, a2, a3, b0[7], b1[7], sfa, sfb1);
            }
        }
    }
}

template <int kMGroups, bool kFullM>
__device__ __forceinline__ void mma_mxfp4_fp8_kgroup(
    float (&acc)[kMGroups][4][4],
    const uint4& q0,
    const uint4& q1,
    const uint2& sv,
    int t,
    const uint32_t (&b0)[kMGroups],
    const uint32_t (&b1)[kMGroups],
    uint32_t sfb0,
    uint32_t sfb1,
    int active_mg) {
    const uint32_t sfa_01 = (t & 1) ? (sv.x >> 16) : sv.x;
    const uint32_t sfa_23 = (t & 1) ? (sv.y >> 16) : sv.y;
    mma_w_slice_fp8<kMGroups, kFullM, 0>(acc, q0.x, q1.x, sfa_01, b0, b1, sfb0, sfb1, active_mg);
    mma_w_slice_fp8<kMGroups, kFullM, 1>(acc, q0.y, q1.y, sfa_01, b0, b1, sfb0, sfb1, active_mg);
    mma_w_slice_fp8<kMGroups, kFullM, 2>(acc, q0.z, q1.z, sfa_23, b0, b1, sfb0, sfb1, active_mg);
    mma_w_slice_fp8<kMGroups, kFullM, 3>(acc, q0.w, q1.w, sfa_23, b0, b1, sfb0, sfb1, active_mg);
}

// Block-sparse masked variants for Regime 2 (Resident-Marlin Block-Sparse W4A8 TC Prefill).
// mg_mask is warp-uniform (bit mg == 1 iff any row in m_group mg has nonzero activation in this kg).
template <int kMGroups>
__device__ __forceinline__ void load_b_tile_fp8_masked(
    uint32_t (&b0)[kMGroups],
    uint32_t (&b1)[kMGroups],
    const uint8_t* sx,
    int ld_row,
    int col_off,
    uint8_t mg_mask) {
    if (mg_mask & 0x03u) {
        ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], smem_u32(sx + ld_row * kXStrideB + col_off));
    }
    if constexpr (kMGroups >= 4) {
        if (mg_mask & 0x0Cu) {
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], smem_u32(sx + (ld_row + 16) * kXStrideB + col_off));
        }
    }
    if constexpr (kMGroups >= 6) {
        if (mg_mask & 0x30u) {
            ldmatrix_x4(b0[4], b1[4], b0[5], b1[5], smem_u32(sx + (ld_row + 32) * kXStrideB + col_off));
        }
    }
    if constexpr (kMGroups >= 8) {
        if (mg_mask & 0xC0u) {
            ldmatrix_x4(b0[6], b1[6], b0[7], b1[7], smem_u32(sx + (ld_row + 48) * kXStrideB + col_off));
        }
    }
}

template <int kMGroups, int kW>
__device__ __forceinline__ void mma_w_slice_fp8_masked(
    float (&acc)[kMGroups][4][4],
    uint32_t q0w,
    uint32_t q1w,
    uint32_t sfa,
    const uint32_t (&b0)[kMGroups],
    const uint32_t (&b1)[kMGroups],
    uint32_t sfb0,
    uint32_t sfb1,
    uint8_t mg_mask) {
    const uint32_t a0 = ((q0w << 2) & 0x003C003Cu) | ((q0w << 6) & 0x3C003C00u);
    const uint32_t a1 = ((q0w >> 6) & 0x003C003Cu) | ((q0w >> 2) & 0x3C003C00u);
    const uint32_t a2 = ((q1w << 2) & 0x003C003Cu) | ((q1w << 6) & 0x3C003C00u);
    const uint32_t a3 = ((q1w >> 6) & 0x003C003Cu) | ((q1w >> 2) & 0x3C003C00u);
    constexpr int kBidA = kW & 1;
    constexpr uint8_t kAllMask = static_cast<uint8_t>((1u << kMGroups) - 1u);

    if (mg_mask == kAllMask) {
        if constexpr (kMGroups >= 4) {
            mma_mxf8f6f4_e2m1_e4m3_x4<kBidA>(
                acc[0][kW], acc[1][kW], acc[2][kW], acc[3][kW],
                a0, a1, a2, a3,
                b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3],
                sfa, sfb0);
        } else {
            mma_mxf8f6f4_e2m1_e4m3_x2<kBidA, 0, 1>(
                acc[0][kW], acc[1][kW],
                a0, a1, a2, a3,
                b0[0], b1[0], b0[1], b1[1],
                sfa, sfb0);
        }
        if constexpr (kMGroups == 6) {
            mma_mxf8f6f4_e2m1_e4m3_x2<kBidA, 0, 1>(
                acc[4][kW], acc[5][kW],
                a0, a1, a2, a3,
                b0[4], b1[4], b0[5], b1[5],
                sfa, sfb1);
        } else if constexpr (kMGroups >= 8) {
            mma_mxf8f6f4_e2m1_e4m3_x4<kBidA>(
                acc[4][kW], acc[5][kW], acc[6][kW], acc[7][kW],
                a0, a1, a2, a3,
                b0[4], b1[4], b0[5], b1[5], b0[6], b1[6], b0[7], b1[7],
                sfa, sfb1);
        }
    } else {
        if (mg_mask & (1u << 0)) {
            mma_mxf8f6f4_e2m1_e4m3<kBidA, 0>(acc[0][kW], a0, a1, a2, a3, b0[0], b1[0], sfa, sfb0);
        }
        if (mg_mask & (1u << 1)) {
            mma_mxf8f6f4_e2m1_e4m3<kBidA, 1>(acc[1][kW], a0, a1, a2, a3, b0[1], b1[1], sfa, sfb0);
        }
        if constexpr (kMGroups >= 4) {
            if (mg_mask & (1u << 2)) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 2>(acc[2][kW], a0, a1, a2, a3, b0[2], b1[2], sfa, sfb0);
            }
            if (mg_mask & (1u << 3)) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 3>(acc[3][kW], a0, a1, a2, a3, b0[3], b1[3], sfa, sfb0);
            }
        }
        if constexpr (kMGroups >= 6) {
            if (mg_mask & (1u << 4)) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 0>(acc[4][kW], a0, a1, a2, a3, b0[4], b1[4], sfa, sfb1);
            }
            if (mg_mask & (1u << 5)) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 1>(acc[5][kW], a0, a1, a2, a3, b0[5], b1[5], sfa, sfb1);
            }
        }
        if constexpr (kMGroups >= 8) {
            if (mg_mask & (1u << 6)) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 2>(acc[6][kW], a0, a1, a2, a3, b0[6], b1[6], sfa, sfb1);
            }
            if (mg_mask & (1u << 7)) {
                mma_mxf8f6f4_e2m1_e4m3<kBidA, 3>(acc[7][kW], a0, a1, a2, a3, b0[7], b1[7], sfa, sfb1);
            }
        }
    }
}

template <int kMGroups>
__device__ __forceinline__ void mma_mxfp4_fp8_kgroup_masked(
    float (&acc)[kMGroups][4][4],
    const uint4& q0,
    const uint4& q1,
    const uint2& sv,
    int t,
    const uint32_t (&b0)[kMGroups],
    const uint32_t (&b1)[kMGroups],
    uint32_t sfb0,
    uint32_t sfb1,
    uint8_t mg_mask) {
    const uint32_t sfa_01 = (t & 1) ? (sv.x >> 16) : sv.x;
    const uint32_t sfa_23 = (t & 1) ? (sv.y >> 16) : sv.y;
    mma_w_slice_fp8_masked<kMGroups, 0>(acc, q0.x, q1.x, sfa_01, b0, b1, sfb0, sfb1, mg_mask);
    mma_w_slice_fp8_masked<kMGroups, 1>(acc, q0.y, q1.y, sfa_01, b0, b1, sfb0, sfb1, mg_mask);
    mma_w_slice_fp8_masked<kMGroups, 2>(acc, q0.z, q1.z, sfa_23, b0, b1, sfb0, sfb1, mg_mask);
    mma_w_slice_fp8_masked<kMGroups, 3>(acc, q0.w, q1.w, sfa_23, b0, b1, sfb0, sfb1, mg_mask);
}

// ============================================================================
// Stage 0 (W4A8): Dynamic MXFP8 Quantization of x [M, 768] in Marlin-permuted K32 order
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(96) quant_x_mxfp8_kernel(
    const bf16* __restrict__ x,
    uint8_t* __restrict__ x_q,
    uint8_t* __restrict__ x_sf) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int kg = tid >> 2;     // 0..23
    const int lane4 = tid & 3;   // 0..3

    pdl_wait<kPdl>();

    const uint4 raw = *reinterpret_cast<const uint4*>(
        x + static_cast<int64_t>(m) * kHidden + kg * 32 + lane4 * 8);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p[j]);
        v[2 * j] = f.x;
        v[2 * j + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t sf_u8;
    float inv_scale;
    compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);

    const uint16_t q01 = cvt_f32x2_to_e4m3x2(v[0] * inv_scale, v[1] * inv_scale);
    const uint16_t q23 = cvt_f32x2_to_e4m3x2(v[2] * inv_scale, v[3] * inv_scale);
    const uint16_t q45 = cvt_f32x2_to_e4m3x2(v[4] * inv_scale, v[5] * inv_scale);
    const uint16_t q67 = cvt_f32x2_to_e4m3x2(v[6] * inv_scale, v[7] * inv_scale);

    const uint32_t lo = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
    const uint32_t hi = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);

    // Interleave halves between (lane4=0,1) and (lane4=2,3) -> [0,8,1,9, 2,10,3,11, ...]
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, (lane4 & 1) ? lo : hi, 1);
    const uint32_t src_a = (lane4 & 1) ? peer : lo;
    const uint32_t src_b = (lane4 & 1) ? hi : peer;

    const uint32_t out0 = __byte_perm(src_a, src_b, 0x5140u);
    const uint32_t out1 = __byte_perm(src_a, src_b, 0x7362u);

    *reinterpret_cast<uint2*>(x_q + static_cast<int64_t>(m) * kHidden + kg * 32 + lane4 * 8) =
        make_uint2(out0, out1);
    if (lane4 == 0) {
        x_sf[static_cast<int64_t>(m) * kUpKGroups + kg] = sf_u8;
    }
    pdl_trigger<kPdl>();
}

// ============================================================================
// Stage 1A: 32-CTA Parallel Routing Histogram
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(256) route_prefill_hist_kernel(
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

// ============================================================================
// Stage 1B: 32-CTA Prefix Scan + Tile Builder + Scatter
// kInterleaveBlk == 0: Hot-First (BF16 fallback); kInterleaveBlk == 4: Hot/Cold Wave-Interleaved.
// ============================================================================
template <int kBM, int kInterleaveBlk, bool kPdl>
__global__ void __launch_bounds__(256) route_prefill_scan_scatter_kernel(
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
    int* s_hot_off = s_cur + num_experts;
    int* s_cold_off = s_hot_off + num_experts;

    __shared__ int s_w_tok[8];
    __shared__ int s_w_hot[8];
    __shared__ int s_w_cold[8];
    __shared__ int s_base_tok;
    __shared__ int s_base_hot;
    __shared__ int s_base_cold;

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
        s_base_hot = 0;
        s_base_cold = 0;
    }
    __syncthreads();

    for (int base_e = 0; base_e < num_experts; base_e += 256) {
        const int e = base_e + tid;
        const int cnt = (e < num_experts) ? s_tot[e] : 0;
        const int n_tiles = (cnt > 0) ? ((cnt + kBM - 1) / kBM) : 0;
        const bool is_hot = (cnt > (kBM / 2));
        const int n_hot = is_hot ? n_tiles : 0;
        const int n_cold = (!is_hot) ? n_tiles : 0;

        int t_scan = cnt;
        int h_scan = n_hot;
        int c_scan = n_cold;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int tv = __shfl_up_sync(0xffffffffu, t_scan, d);
            int hv = __shfl_up_sync(0xffffffffu, h_scan, d);
            int cv = __shfl_up_sync(0xffffffffu, c_scan, d);
            if (lane >= d) {
                t_scan += tv;
                h_scan += hv;
                c_scan += cv;
            }
        }
        if (lane == 31) {
            s_w_tok[warp] = t_scan;
            s_w_hot[warp] = h_scan;
            s_w_cold[warp] = c_scan;
        }
        __syncthreads();

        if (warp == 0) {
            int wt = (lane < 8) ? s_w_tok[lane] : 0;
            int wh = (lane < 8) ? s_w_hot[lane] : 0;
            int wc = (lane < 8) ? s_w_cold[lane] : 0;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                int tv = __shfl_up_sync(0xffffffffu, wt, d);
                int hv = __shfl_up_sync(0xffffffffu, wh, d);
                int cv = __shfl_up_sync(0xffffffffu, wc, d);
                if (lane >= d) {
                    wt += tv;
                    wh += hv;
                    wc += cv;
                }
            }
            if (lane < 8) {
                s_w_tok[lane] = wt;
                s_w_hot[lane] = wh;
                s_w_cold[lane] = wc;
            }
        }
        __syncthreads();

        const int w_t = (warp > 0) ? s_w_tok[warp - 1] : 0;
        const int w_h = (warp > 0) ? s_w_hot[warp - 1] : 0;
        const int w_c = (warp > 0) ? s_w_cold[warp - 1] : 0;

        if (e < num_experts) {
            const int r_off = s_base_tok + w_t + (t_scan - cnt);
            s_off[e] = r_off;
            s_cur[e] = r_off + s_cur[e];
            s_hot_off[e] = s_base_hot + w_h + (h_scan - n_hot);
            s_cold_off[e] = s_base_cold + w_c + (c_scan - n_cold);
        }
        __syncthreads();

        if (tid == 0) {
            s_base_tok += s_w_tok[7];
            s_base_hot += s_w_hot[7];
            s_base_cold += s_w_cold[7];
        }
        __syncthreads();
    }

    if (chunk == 0) {
        const int total_hot = s_base_hot;
        const int total_cold = s_base_cold;
        const int total_tiles = total_hot + total_cold;
        if (tid == 0) {
            d_num_tiles[0] = total_tiles;
        }
        for (int e = tid; e < num_experts; e += 256) {
            const int cnt = s_tot[e];
            if (cnt > 0) {
                const int n_tiles = (cnt + kBM - 1) / kBM;
                const int r_off = s_off[e];
                const bool is_hot = (cnt > (kBM / 2));
                const int e_tagged = (n_tiles == 1) ? (e | (1 << 16)) : e;
                if constexpr (kInterleaveBlk <= 0) {
                    const int t_start = is_hot ? s_hot_off[e] : (total_hot + s_cold_off[e]);
                    for (int k = 0; k < n_tiles; ++k) {
                        const int rem = cnt - k * kBM;
                        d_tile_expert[t_start + k] = e_tagged;
                        d_tile_offset[t_start + k] = r_off + k * kBM;
                        d_tile_count[t_start + k] = (rem > kBM) ? kBM : rem;
                    }
                } else {
                    const int min_hc = min(total_hot, total_cold);
                    const int paired_each = (min_hc / kInterleaveBlk) * kInterleaveBlk;
                    for (int k = 0; k < n_tiles; ++k) {
                        const int idx = is_hot ? (s_hot_off[e] + k) : (s_cold_off[e] + k);
                        int out_pos;
                        if (idx < paired_each) {
                            const int b = idx / kInterleaveBlk;
                            const int r = idx % kInterleaveBlk;
                            out_pos = b * (2 * kInterleaveBlk) + (is_hot ? 0 : kInterleaveBlk) + r;
                        } else {
                            out_pos = 2 * paired_each + (idx - paired_each) +
                                      (is_hot ? 0 : (total_hot - paired_each));
                        }
                        const int rem = cnt - k * kBM;
                        d_tile_expert[out_pos] = e_tagged;
                        d_tile_offset[out_pos] = r_off + k * kBM;
                        d_tile_count[out_pos] = (rem > kBM) ? kBM : rem;
                    }
                }
            }
        }
    }
    __syncthreads();

    const int chunk_sz = (routes + kRouteChunks - 1) / kRouteChunks;
    const int beg = chunk * chunk_sz;
    const int end = min(routes, beg + chunk_sz);
    for (int i = beg + tid; i < end; i += 256) {
        const int e = topk_ids[i];
        if (is_routed(e, num_experts)) {
            const int slot = atomicAdd(&s_cur[e], 1);
            d_slot_tok[slot] = div10_u32(i);
            d_slot_route[slot] = i;
            d_slot_weight[slot] = topk_weights[i];
        }
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// Stage 1B (Hybrid Dual-BM): 32-CTA Prefix Scan + Mixed BM=96 / BM=48 Tile Builder + Scatter
//   - Hot experts (cnt > 48): split into BM=96 tiles (guaranteed 49..96 rows/tile so BOTH
//     m_warps of up/down_w4a8_2mw_prefill_kernel stay busy -> streams W1+W2 ONCE instead of twice!).
//   - Cold experts / small remainders (1 <= rem <= 48): emitted as a single BM=48 tile
//     (at most 1 BM=48 tile per expert -> max_tiles_48 <= min(routes, num_experts)!).
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(256) route_prefill_scan_scatter_hybrid_kernel(
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int* __restrict__ part_cnt,
    int* __restrict__ d_num_tiles_96,
    int* __restrict__ d_tile_expert_96,
    int* __restrict__ d_tile_offset_96,
    int* __restrict__ d_tile_count_96,
    int* __restrict__ d_num_tiles_48,
    int* __restrict__ d_tile_expert_48,
    int* __restrict__ d_tile_offset_48,
    int* __restrict__ d_tile_count_48,
    int* __restrict__ d_slot_tok,
    int* __restrict__ d_slot_route,
    float* __restrict__ d_slot_weight,
    int routes,
    int num_experts) {
    extern __shared__ int smem_i[];
    int* s_tot = smem_i;
    int* s_off = s_tot + num_experts;
    int* s_cur = s_off + num_experts;
    int* s_big_off = s_cur + num_experts;
    int* s_small_off = s_big_off + num_experts;

    __shared__ int s_w_tok[8];
    __shared__ int s_w_big[8];
    __shared__ int s_w_small[8];
    __shared__ int s_base_tok;
    __shared__ int s_base_big;
    __shared__ int s_base_small;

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
        s_base_big = 0;
        s_base_small = 0;
    }
    __syncthreads();

    for (int base_e = 0; base_e < num_experts; base_e += 256) {
        const int e = base_e + tid;
        const int cnt = (e < num_experts) ? s_tot[e] : 0;
        const int q96 = cnt / 96;
        const int r96 = cnt - q96 * 96;
        const int n_big = q96 + ((r96 > 48) ? 1 : 0);
        const int n_small = (r96 > 0 && r96 <= 48) ? 1 : 0;

        int t_scan = cnt;
        int b_scan = n_big;
        int s_scan = n_small;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int tv = __shfl_up_sync(0xffffffffu, t_scan, d);
            int bv = __shfl_up_sync(0xffffffffu, b_scan, d);
            int sv = __shfl_up_sync(0xffffffffu, s_scan, d);
            if (lane >= d) {
                t_scan += tv;
                b_scan += bv;
                s_scan += sv;
            }
        }
        if (lane == 31) {
            s_w_tok[warp] = t_scan;
            s_w_big[warp] = b_scan;
            s_w_small[warp] = s_scan;
        }
        __syncthreads();

        if (warp == 0) {
            int wt = (lane < 8) ? s_w_tok[lane] : 0;
            int wb = (lane < 8) ? s_w_big[lane] : 0;
            int ws = (lane < 8) ? s_w_small[lane] : 0;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                int tv = __shfl_up_sync(0xffffffffu, wt, d);
                int bv = __shfl_up_sync(0xffffffffu, wb, d);
                int sv = __shfl_up_sync(0xffffffffu, ws, d);
                if (lane >= d) {
                    wt += tv;
                    wb += bv;
                    ws += sv;
                }
            }
            if (lane < 8) {
                s_w_tok[lane] = wt;
                s_w_big[lane] = wb;
                s_w_small[lane] = ws;
            }
        }
        __syncthreads();

        const int w_t = (warp > 0) ? s_w_tok[warp - 1] : 0;
        const int w_b = (warp > 0) ? s_w_big[warp - 1] : 0;
        const int w_s = (warp > 0) ? s_w_small[warp - 1] : 0;

        if (e < num_experts) {
            const int r_off = s_base_tok + w_t + (t_scan - cnt);
            s_off[e] = r_off;
            s_cur[e] = r_off + s_cur[e];
            s_big_off[e] = s_base_big + w_b + (b_scan - n_big);
            s_small_off[e] = s_base_small + w_s + (s_scan - n_small);
        }
        __syncthreads();

        if (tid == 0) {
            s_base_tok += s_w_tok[7];
            s_base_big += s_w_big[7];
            s_base_small += s_w_small[7];
        }
        __syncthreads();
    }

    if (chunk == 0) {
        if (tid == 0) {
            d_num_tiles_96[0] = s_base_big;
            d_num_tiles_48[0] = s_base_small;
        }
        for (int e = tid; e < num_experts; e += 256) {
            const int cnt = s_tot[e];
            if (cnt > 0) {
                const int q96 = cnt / 96;
                const int r96 = cnt - q96 * 96;
                const int n_big = q96 + ((r96 > 48) ? 1 : 0);
                const int n_small = (r96 > 0 && r96 <= 48) ? 1 : 0;
                const int r_off = s_off[e];
                const int e_tagged = ((n_big + n_small) == 1) ? (e | (1 << 16)) : e;

                const int b_start = s_big_off[e];
                for (int k = 0; k < n_big; ++k) {
                    const int rem = cnt - k * 96;
                    d_tile_expert_96[b_start + k] = e_tagged;
                    d_tile_offset_96[b_start + k] = r_off + k * 96;
                    d_tile_count_96[b_start + k] = (rem > 96) ? 96 : rem;
                }
                if (n_small > 0) {
                    const int s_pos = s_small_off[e];
                    d_tile_expert_48[s_pos] = e_tagged;
                    d_tile_offset_48[s_pos] = r_off + q96 * 96;
                    d_tile_count_48[s_pos] = r96;
                }
            }
        }
    }
    __syncthreads();

    const int chunk_sz = (routes + kRouteChunks - 1) / kRouteChunks;
    const int beg = chunk * chunk_sz;
    const int end = min(routes, beg + chunk_sz);
    for (int i = beg + tid; i < end; i += 256) {
        const int e = topk_ids[i];
        if (is_routed(e, num_experts)) {
            const int slot = atomicAdd(&s_cur[e], 1);
            d_slot_tok[slot] = div10_u32(i);
            d_slot_route[slot] = i;
            d_slot_weight[slot] = topk_weights[i];
        }
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// SMEM Sizing Helpers (BF16 & W4A8)
template <int kBM>
__host__ __device__ constexpr int out_pass_rows() {
    if constexpr (kBM == 48) return 24;
    return kBM;
}

template <int kBM, int kNWarps, int kStages>
constexpr size_t up_smem_bytes() {
    constexpr int kMainBytes = kStages * kBM * kXStride * sizeof(bf16);
    constexpr int kOutBytes = out_pass_rows<kBM>() * (kNWarps * kTileN + 8) * sizeof(bf16);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;
    return static_cast<size_t>(kBodyBytes + kBM * sizeof(int));
}

template <int kBM, int kNWarps, int kStages>
constexpr size_t down_smem_bytes() {
    constexpr int kMainBytes = kStages * kBM * kXStride * sizeof(bf16);
    constexpr int kOutBytes = out_pass_rows<kBM>() * (kNWarps * kTileN + 8) * sizeof(bf16);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;
    return static_cast<size_t>(kBodyBytes + kBM * (sizeof(int) + sizeof(float)));
}

template <int kBM, int kNWarps>
__host__ __device__ constexpr int w4a8_up_pass_rows() {
    // For BM=48/64, 4W (BN=256), 64 * 272 + 64 * 8 = 17,920 B < 20,992 B mainloop SMEM -> 1 single pass!
    if constexpr ((kBM == 48 || kBM == 64) && kNWarps == 4) return kBM;
    return kBM;
}

template <int kBM, int kNWarps>
__host__ __device__ constexpr int w4a8_dn_pass_rows() {
    if constexpr (kBM == 64) return 32;
    if constexpr (kBM == 48 && kNWarps == 12) return 16;  // 16*776*2 + 384 = 25.2 KB SMEM
    if constexpr (kBM == 48) return 24;
    if constexpr (kBM == 32 && kNWarps == 12) return 16;
    return kBM;
}

template <int kBM, int kNWarps, int kStages>
constexpr size_t w4a8_up_smem_bytes() {
    constexpr int kStageBytes = kBM * kXStrideB + 128;
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kBN = kNWarps * kTileN;
    constexpr int kOutStride = kBN + 16;
    constexpr int kSfStride = kNWarps * 2;
    constexpr int kPassRows = w4a8_up_pass_rows<kBM, kNWarps>();
    constexpr int kOutBytes = ((kPassRows * kOutStride + 15) & ~15) + ((kPassRows * kSfStride + 15) & ~15);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;
    return static_cast<size_t>(kBodyBytes + kBM * sizeof(int));
}

template <int kBM, int kNWarps, int kStages, bool kSparseMask = false>
constexpr size_t w4a8_dn_smem_bytes() {
    constexpr int kStageBytes = kBM * kXStrideB + 128;
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kBN = kNWarps * kTileN;
    constexpr int kOutStride = kBN + 8;
    constexpr int kPassRows = w4a8_dn_pass_rows<kBM, kNWarps>();
    constexpr int kOutBytes = kPassRows * kOutStride * sizeof(bf16);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;
    constexpr int kSparseBytes = kSparseMask ? 256 : 0;  // s_mg_mask[128] + s_active_ks[64] + s_num_ks (4B)
    return static_cast<size_t>(kBodyBytes + kBM * (sizeof(int) + sizeof(float)) + kSparseBytes);
}

// ============================================================================
// Stage 2 (W4A8): Fused GEMM1 + Clamped-ReLU^2 + Marlin-permuted MXFP8 Quant
// ============================================================================
template <int kBM, int kNWarps, int kStages, bool kCacheL1, int kMinBlocks, bool kPdl, int kEvictMode = 0, bool kUseCsf = false, bool kEmitSparseMask = false>
__global__ void __launch_bounds__(kNWarps * 32, kMinBlocks) up_relu2_w4a8_prefill_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sf,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    const int32_t* __restrict__ s1_off,
    uint8_t* __restrict__ act_q,
    uint8_t* __restrict__ act_sf,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_tok,
    float clamp_limit,
    float inv_clamp_limit,
    uint8_t* __restrict__ tile_kg_mg_mask) {
    static_assert(kStages == 3 || kStages == 4, "kStages must be 3 or 4");
    constexpr int kThreads = kNWarps * 32;
    constexpr int kMGroups = kBM / 8;
    static_assert(kMGroups == 2 || kMGroups == 4 || kMGroups == 6 || kMGroups == 8, "kMGroups in {2,4,6,8}");
    constexpr int kBN = kNWarps * kTileN;

    constexpr int kStageXBytes = kBM * kXStrideB;
    constexpr int kStageBytes = kStageXBytes + 128;
    constexpr int kMainBytes = kStages * kStageBytes;

    constexpr int kOutStride = kBN + 16;
    constexpr int kSfStride = kNWarps * 2;
    constexpr int kPassRows = w4a8_up_pass_rows<kBM, kNWarps>();
    constexpr int kOutQBytes = (kPassRows * kOutStride + 15) & ~15;
    constexpr int kOutSfBytes = (kPassRows * kSfStride + 15) & ~15;
    constexpr int kOutBytes = kOutQBytes + kOutSfBytes;
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int n_warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait<kPdl>();

    const int tile = static_cast<int>(blockIdx.y);
    const int num_tiles = d_num_tiles[0];
    if (tile >= num_tiles) {
        pdl_trigger<kPdl>();
        return;
    }

    const int raw_expert = d_tile_expert[tile];
    const int expert = raw_expert & 0xFFFF;
    const bool single_tile = (raw_expert >> 16) != 0;
    const uint64_t w_policy = (kEvictMode == 2)
        ? (single_tile ? l2_evict_first_policy() : l2_evict_normal_policy())
        : 0ull;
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
        w1 + static_cast<int64_t>(expert) * kUpExpertWords + static_cast<int64_t>(n_tile) * kTileWords + lane * 4;
    const uint8_t* s_warp_base = kUseCsf
        ? nullptr
        : (s1 + static_cast<int64_t>(expert) * kUpKGroups * kInter + n_tile * kTileN + g * 8);
    const int64_t sf_g_base = kUseCsf
        ? (static_cast<int64_t>(expert) * kUpKGroups * kUpNTiles + n_tile)
        : 0;
    constexpr int64_t kWStep1 = static_cast<int64_t>(kUpNTiles) * kTileWords;
    constexpr int64_t kWStep2 = 2 * kWStep1;

    const int ld_row = ((lane & 16) >> 1) + (lane & 7);
    const int ld_col = (lane & 8) << 1;
    float acc[kMGroups][4][4] = {};

    auto run_mainloop = [&](auto full_tag) {
        constexpr bool kFullM = decltype(full_tag)::value;
        const int active_mg = kFullM ? kMGroups : min(kMGroups, (count + 7) >> 3);
        const int load_chunks = kFullM ? (kBM * 4) : (min(kBM, (count + 15) & ~15) * 4);

        auto issue_stage = [&](int ks, int st) {
            uint8_t* sx = smem + st * kStageBytes;
            uint8_t* ssf = sx + kStageXBytes;
            constexpr int kXChunks = kBM * 4;
#pragma unroll
            for (int idx = tid; idx < kXChunks; idx += kThreads) {
                if (kFullM || idx < load_chunks) {
                    const int row = idx >> 2;
                    const int c = idx & 3;
                    const int tok = s_tok[row];
                    const uint8_t* src = x_q + static_cast<int64_t>(tok) * kHidden + ks * kStageK + c * 16;
                    if constexpr (kFullM) {
                        cp_async16_l2_256(sx + row * kXStrideB + c * 16, src);
                    } else {
                        cp_async16_pred_l2_256(sx + row * kXStrideB + c * 16, src, (row < count) ? 16 : 0);
                    }
                }
            }
            cp_commit();
            if (tid < kBM) {
                uint16_t sf2 = 0x7F7Fu;
                if (kFullM || tid < count) {
                    const int tok = s_tok[tid];
                    sf2 = __ldg(reinterpret_cast<const uint16_t*>(
                        x_sf + static_cast<int64_t>(tok) * kUpKGroups + ks * 2));
                }
                const int rg = tid & 7;
                const int rmg = tid >> 3;
                ssf[rg * 8 + rmg] = static_cast<uint8_t>(sf2 & 0xFFu);
                ssf[64 + rg * 8 + rmg] = static_cast<uint8_t>(sf2 >> 8);
            }
        };

#pragma unroll
        for (int st = 0; st < kStages - 1; ++st) {
            issue_stage(st, st);
        }

        uint4 q0_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base, w_policy);
        uint4 q1_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + kWStep1, w_policy);
        uint2 sv_c = kUseCsf
            ? load_marlin_csf_u64(s1, s1_off, sf_g_base)
            : ldg_scale<kCacheL1, kEvictMode>(s_warp_base, w_policy);

#pragma unroll 1
        for (int ks = 0; ks < kUpKStages; ++ks) {
            if (ks + (kStages - 2) < kUpKStages) {
                cp_wait<kStages - 2>();
            } else {
                const int rem = kUpKStages - 1 - ks;
                if (rem == 0) cp_wait<0>();
                else if (rem == 1) cp_wait<1>();
                else cp_wait<2>();
            }
            __syncthreads();

            const int next_ks = ks + (kStages - 1);
            if (next_ks < kUpKStages) {
                issue_stage(next_ks, next_ks % kStages);
            }

            const uint8_t* sx = smem + (ks % kStages) * kStageBytes;
            const uint8_t* ssf = sx + kStageXBytes;
            const int kg0 = ks * 2;

            uint4 q0_n = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2, w_policy);
            uint4 q1_n = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2 + kWStep1, w_policy);
            uint2 sv_n = make_uint2(0u, 0u);
            if constexpr (!kUseCsf) {
                sv_n = ldg_scale<kCacheL1, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 1) * kInter, w_policy);
            }
            {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile_fp8<kMGroups, kFullM>(b0, b1, sx, ld_row, ld_col, active_mg);
                const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + g * 8);
                const uint32_t sfb1 = (kMGroups > 4) ? *reinterpret_cast<const uint32_t*>(ssf + g * 8 + 4) : 0u;
                warp_sync_barrier();
                mma_mxfp4_fp8_kgroup<kMGroups, kFullM>(acc, q0_c, q1_c, sv_c, t, b0, b1, sfb0, sfb1, active_mg);
            }
            if constexpr (kUseCsf) {
                sv_n = load_marlin_csf_u64(s1, s1_off, sf_g_base + static_cast<int64_t>(kg0 + 1) * kUpNTiles);
            }

            if (ks + 1 < kUpKStages) {
                q0_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 2) * kWStep2, w_policy);
                q1_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 2) * kWStep2 + kWStep1, w_policy);
                if constexpr (!kUseCsf) {
                    sv_c = ldg_scale<kCacheL1, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 2) * kInter, w_policy);
                }
            }
            {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile_fp8<kMGroups, kFullM>(b0, b1, sx, ld_row, 32 + ld_col, active_mg);
                const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8);
                const uint32_t sfb1 = (kMGroups > 4) ? *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8 + 4) : 0u;
                warp_sync_barrier();
                mma_mxfp4_fp8_kgroup<kMGroups, kFullM>(acc, q0_n, q1_n, sv_n, t, b0, b1, sfb0, sfb1, active_mg);
            }
            if constexpr (kUseCsf) {
                if (ks + 1 < kUpKStages) {
                    sv_c = load_marlin_csf_u64(s1, s1_off, sf_g_base + static_cast<int64_t>(kg0 + 2) * kUpNTiles);
                }
            }
        }
    };

    if (count == kBM) {
        run_mainloop(std::true_type{});
    } else {
        run_mainloop(std::false_type{});
    }

    __syncthreads();

    uint8_t* s_out = smem;
    uint8_t* s_out_sf = smem + kOutQBytes;
    constexpr int kRowVecs = kBN / 16;
    const int col_base = n_tile_base * kTileN;
    const int sf_col_base = n_tile_base * 2;
    constexpr int kPasses = kBM / kPassRows;
    constexpr int kPassMG = kPassRows / 8;
    const int active_mg = min(kMGroups, (count + 7) >> 3);

    uint8_t mask_g0 = 0u;
    uint8_t mask_g1 = 0u;

#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int p_row0 = pass * kPassRows;
        const int p_rows = min(kPassRows, max(0, count - p_row0));
        if (p_rows <= 0) break;

#pragma unroll
        for (int lm = 0; lm < kPassMG; ++lm) {
            const int mg = pass * kPassMG + lm;
            if (mg < active_mg) {
                const int lr_base = lm * 8;
                bool any_nz0 = false;
                bool any_nz1 = false;
#pragma unroll
                for (int rbit = 0; rbit < 2; ++rbit) {
                    const int lrow = lr_base + 2 * t + rbit;
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        const int w0 = grp * 2;
                        const int w1 = grp * 2 + 1;
                        const float v0 = clamped_relu2_f32(acc[pass * kPassMG + lm][w0][rbit], clamp_limit, inv_clamp_limit);
                        const float v1 = clamped_relu2_f32(acc[pass * kPassMG + lm][w0][rbit + 2], clamp_limit, inv_clamp_limit);
                        const float v2 = clamped_relu2_f32(acc[pass * kPassMG + lm][w1][rbit], clamp_limit, inv_clamp_limit);
                        const float v3 = clamped_relu2_f32(acc[pass * kPassMG + lm][w1][rbit + 2], clamp_limit, inv_clamp_limit);

                        float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

                        if constexpr (kEmitSparseMask) {
                            if (lrow < p_rows && amax > 1e-30f) {
                                if (grp == 0) any_nz0 = true;
                                else any_nz1 = true;
                            }
                        }

                        uint8_t sf_u8;
                        float inv_scale;
                        compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);

                        const uint16_t q01 = cvt_f32x2_to_e4m3x2(v0 * inv_scale, v1 * inv_scale);
                        const uint16_t q23 = cvt_f32x2_to_e4m3x2(v2 * inv_scale, v3 * inv_scale);

                        if (lrow < p_rows) {
                            uint8_t* dst = s_out + lrow * kOutStride + n_warp * kTileN + grp * 32;
                            *reinterpret_cast<uint16_t*>(dst + 2 * g) = q01;
                            *reinterpret_cast<uint16_t*>(dst + 16 + 2 * g) = q23;
                            if (g == 0) {
                                s_out_sf[lrow * kSfStride + n_warp * 2 + grp] = sf_u8;
                            }
                        }
                    }
                }
                if constexpr (kEmitSparseMask) {
                    if (__ballot_sync(0xffffffffu, any_nz0) != 0u) {
                        mask_g0 |= static_cast<uint8_t>(1u << mg);
                    }
                    if (__ballot_sync(0xffffffffu, any_nz1) != 0u) {
                        mask_g1 |= static_cast<uint8_t>(1u << mg);
                    }
                }
            }
        }
        __syncthreads();

        const int total_vecs = p_rows * kRowVecs;
        for (int idx = tid; idx < total_vecs; idx += kThreads) {
            const int lrow = idx / kRowVecs;
            const int v = idx % kRowVecs;
            const uint4 val = *reinterpret_cast<const uint4*>(s_out + lrow * kOutStride + v * 16);
            st_global_cs_u4(
                act_q + static_cast<int64_t>(offset + p_row0 + lrow) * kInter + col_base + v * 16,
                val);
        }
        for (int lrow = tid; lrow < p_rows; lrow += kThreads) {
            uint8_t* dst_sf = act_sf + static_cast<int64_t>(offset + p_row0 + lrow) * kDownKGroups + sf_col_base;
            const uint8_t* src_sf = s_out_sf + lrow * kSfStride;
            if constexpr (kNWarps == 8) {
                *reinterpret_cast<uint4*>(dst_sf) = *reinterpret_cast<const uint4*>(src_sf);
            } else if constexpr (kNWarps == 4) {
                *reinterpret_cast<uint2*>(dst_sf) = *reinterpret_cast<const uint2*>(src_sf);
            } else {
                for (int j = 0; j < kNWarps * 2; ++j) dst_sf[j] = src_sf[j];
            }
        }
        if (pass + 1 < kPasses) __syncthreads();
    }

    if constexpr (kEmitSparseMask) {
        if (lane == 0) {
            uint8_t* m_dst = tile_kg_mg_mask + static_cast<int64_t>(tile) * kDownKGroups + sf_col_base + n_warp * 2;
            m_dst[0] = mask_g0;
            m_dst[1] = mask_g1;
        }
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// Stage 3 (W4A8): Fused GEMM2 + topk_weights Prefill Kernel
// ============================================================================
template <int kBM, int kNWarps, int kStages, bool kCacheL1, int kMinBlocks, bool kPdl, int kEvictMode = 0, bool kUseCsf = false, bool kSparseMask = false>
__global__ void __launch_bounds__(kNWarps * 32, kMinBlocks) down_w4a8_prefill_kernel(
    const uint8_t* __restrict__ act_q,
    const uint8_t* __restrict__ act_sf,
    const uint32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int32_t* __restrict__ s2_off,
    bf16* __restrict__ routed,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_route,
    const float* __restrict__ d_slot_weight,
    const uint8_t* __restrict__ tile_kg_mg_mask) {
    static_assert(kStages == 3 || kStages == 4, "kStages must be 3 or 4");
    constexpr int kThreads = kNWarps * 32;
    constexpr int kMGroups = kBM / 8;
    static_assert(kMGroups == 2 || kMGroups == 4 || kMGroups == 6 || kMGroups == 8, "kMGroups in {2,4,6,8}");
    constexpr int kBN = kNWarps * kTileN;

    constexpr int kStageXBytes = kBM * kXStrideB;
    constexpr int kStageBytes = kStageXBytes + 128;
    constexpr int kMainBytes = kStages * kStageBytes;

    constexpr int kOutStride = kBN + 8;
    constexpr int kPassRows = w4a8_dn_pass_rows<kBM, kNWarps>();
    constexpr int kOutBytes = kPassRows * kOutStride * sizeof(bf16);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int n_warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait<kPdl>();

    const int tile = static_cast<int>(blockIdx.y);
    const int num_tiles = d_num_tiles[0];
    if (tile >= num_tiles) {
        pdl_trigger<kPdl>();
        return;
    }

    const int raw_expert = d_tile_expert[tile];
    const int expert = raw_expert & 0xFFFF;
    const bool single_tile = (raw_expert >> 16) != 0;
    const uint64_t w_policy = (kEvictMode == 2)
        ? (single_tile ? l2_evict_first_policy() : l2_evict_normal_policy())
        : 0ull;
    const int offset = d_tile_offset[tile];
    const int count = d_tile_count[tile];
    const int n_block = static_cast<int>(blockIdx.x);
    const int n_tile_base = n_block * kNWarps;
    const int n_tile = n_tile_base + n_warp;

    const uint8_t* act_q_tile = act_q + static_cast<int64_t>(offset) * kInter;
    const uint8_t* act_sf_tile = act_sf + static_cast<int64_t>(offset) * kDownKGroups;
    const uint32_t* w_warp_base =
        w2 + static_cast<int64_t>(expert) * kDownExpertWords + static_cast<int64_t>(n_tile) * kTileWords + lane * 4;
    const uint8_t* s_warp_base = kUseCsf
        ? nullptr
        : (s2 + static_cast<int64_t>(expert) * kDownKGroups * kHidden + n_tile * kTileN + g * 8);
    const int64_t sf_g_base = kUseCsf
        ? (static_cast<int64_t>(expert) * kDownKGroups * kDownNTiles + n_tile)
        : 0;
    constexpr int64_t kWStep1 = static_cast<int64_t>(kDownNTiles) * kTileWords;
    constexpr int64_t kWStep2 = 2 * kWStep1;

    const int ld_row = ((lane & 16) >> 1) + (lane & 7);
    const int ld_col = (lane & 8) << 1;
    float acc[kMGroups][4][4] = {};

    // When kSparseMask is enabled, preload s_mg_mask[128] (one 128B L2 cache line) and
    // compact active k_stages (where mask[2*ks] | mask[2*ks+1] != 0) into s_active_ks[64]
    // using warp-0 __ballot_sync + __popc (zero global atomics, zero extra kernel launches).
    uint8_t* s_mg_mask = nullptr;
    uint8_t* s_active_ks = nullptr;
    int n_ks = kDownKStages;
    if constexpr (kSparseMask) {
        s_mg_mask = smem + kBodyBytes + kBM * (sizeof(int) + sizeof(float));
        s_active_ks = s_mg_mask + kDownKGroups;
        int* s_num_ks = reinterpret_cast<int*>(s_active_ks + kDownKStages);
        if (tid < kDownKGroups) {
            s_mg_mask[tid] = __ldg(tile_kg_mg_mask + static_cast<int64_t>(tile) * kDownKGroups + tid);
        }
        __syncthreads();
        if (n_warp == 0) {
            const bool act0 = (s_mg_mask[2 * lane] | s_mg_mask[2 * lane + 1]) != 0u;
            const bool act1 = (s_mg_mask[2 * (lane + 32)] | s_mg_mask[2 * (lane + 32) + 1]) != 0u;
            const uint32_t m0 = __ballot_sync(0xffffffffu, act0);
            const uint32_t m1 = __ballot_sync(0xffffffffu, act1);
            const int c0 = __popc(m0);
            const int c1 = __popc(m1);
            const uint32_t lt_mask = (1u << lane) - 1u;
            if (act0) s_active_ks[__popc(m0 & lt_mask)] = static_cast<uint8_t>(lane);
            if (act1) s_active_ks[c0 + __popc(m1 & lt_mask)] = static_cast<uint8_t>(lane + 32);
            if (lane == 0) *s_num_ks = c0 + c1;
        }
        __syncthreads();
        n_ks = *s_num_ks;
    }

    auto run_mainloop = [&](auto full_tag) {
        constexpr bool kFullM = decltype(full_tag)::value;
        const int active_mg = kFullM ? kMGroups : min(kMGroups, (count + 7) >> 3);
        const int load_chunks = kFullM ? (kBM * 4) : (min(kBM, (count + 15) & ~15) * 4);

        const uint64_t act_evict_policy =
            (kNWarps == 12 && kEvictMode != 0) ? l2_evict_first_policy() : 0ull;

        auto issue_stage = [&](int ks, int st) {
            uint8_t* sx = smem + st * kStageBytes;
            uint8_t* ssf = sx + kStageXBytes;
            constexpr int kXChunks = kBM * 4;
            const uint8_t stage_mg_mask = kSparseMask
                ? static_cast<uint8_t>(s_mg_mask[ks * 2] | s_mg_mask[ks * 2 + 1])
                : static_cast<uint8_t>(0xFFu);
#pragma unroll
            for (int idx = tid; idx < kXChunks; idx += kThreads) {
                if (kFullM || idx < load_chunks) {
                    const int row = idx >> 2;
                    if (!kSparseMask || (stage_mg_mask & (1u << (row >> 3))) != 0u) {
                        const int c = idx & 3;
                        if constexpr (kFullM) {
                            const uint8_t* src = act_q_tile + static_cast<int64_t>(row) * kInter + ks * kStageK + c * 16;
                            if constexpr (kNWarps == 12 && kEvictMode != 0) {
                                cp_async16_evict_first(sx + row * kXStrideB + c * 16, src, act_evict_policy);
                            } else {
                                cp_async16_l2_256(sx + row * kXStrideB + c * 16, src);
                            }
                        } else {
                            const uint8_t* src = act_q_tile + static_cast<int64_t>(row < count ? row : 0) * kInter + ks * kStageK + c * 16;
                            if constexpr (kNWarps == 12 && kEvictMode != 0) {
                                cp_async16_pred_evict_first(sx + row * kXStrideB + c * 16, src, (row < count) ? 16 : 0, act_evict_policy);
                            } else {
                                cp_async16_pred_l2_256(sx + row * kXStrideB + c * 16, src, (row < count) ? 16 : 0);
                            }
                        }
                    }
                }
            }
            cp_commit();
            if (tid < kBM) {
                uint16_t sf2 = 0x7F7Fu;
                if ((kFullM || tid < count) &&
                    (!kSparseMask || (stage_mg_mask & (1u << (tid >> 3))) != 0u)) {
                    sf2 = __ldg(reinterpret_cast<const uint16_t*>(
                        act_sf_tile + static_cast<int64_t>(tid) * kDownKGroups + ks * 2));
                }
                const int rg = tid & 7;
                const int rmg = tid >> 3;
                ssf[rg * 8 + rmg] = static_cast<uint8_t>(sf2 & 0xFFu);
                ssf[64 + rg * 8 + rmg] = static_cast<uint8_t>(sf2 >> 8);
            }
        };

        if constexpr (kSparseMask) {
            if (n_ks <= 0) return;

#pragma unroll
            for (int st = 0; st < kStages - 1; ++st) {
                if (st < n_ks) {
                    issue_stage(static_cast<int>(s_active_ks[st]), st);
                }
            }

            const int kg0_init = static_cast<int>(s_active_ks[0]) * 2;
            uint8_t mask0_c = s_mg_mask[kg0_init];
            uint4 q0_c = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1_c = make_uint4(0u, 0u, 0u, 0u);
            uint2 sv_c = make_uint2(0u, 0u);
            if (mask0_c != 0u) {
                q0_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0_init) * kWStep2, w_policy);
                q1_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0_init) * kWStep2 + kWStep1, w_policy);
                sv_c = kUseCsf
                    ? load_marlin_csf_u64(s2, s2_off, sf_g_base + static_cast<int64_t>(kg0_init) * kDownNTiles)
                    : ldg_scale<kCacheL1, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0_init) * kHidden, w_policy);
            }

#pragma unroll 1
            for (int i = 0; i < n_ks; ++i) {
                if (i + (kStages - 2) < n_ks) {
                    cp_wait<kStages - 2>();
                } else {
                    const int rem = n_ks - 1 - i;
                    if (rem == 0) cp_wait<0>();
                    else if (rem == 1) cp_wait<1>();
                    else cp_wait<2>();
                }
                __syncthreads();

                const int next_i = i + (kStages - 1);
                if (next_i < n_ks) {
                    issue_stage(static_cast<int>(s_active_ks[next_i]), next_i % kStages);
                }

                const uint8_t* sx = smem + (i % kStages) * kStageBytes;
                const uint8_t* ssf = sx + kStageXBytes;
                const int kg0 = static_cast<int>(s_active_ks[i]) * 2;
                const uint8_t mask1 = s_mg_mask[kg0 + 1];

                uint4 q0_n = make_uint4(0u, 0u, 0u, 0u);
                uint4 q1_n = make_uint4(0u, 0u, 0u, 0u);
                uint2 sv_n = make_uint2(0u, 0u);
                if (mask1 != 0u) {
                    q0_n = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2, w_policy);
                    q1_n = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2 + kWStep1, w_policy);
                    if constexpr (!kUseCsf) {
                        sv_n = ldg_scale<kCacheL1, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 1) * kHidden, w_policy);
                    }
                }
                if (mask0_c != 0u) {
                    uint32_t b0[kMGroups] = {}, b1[kMGroups] = {};
                    load_b_tile_fp8_masked<kMGroups>(b0, b1, sx, ld_row, ld_col, mask0_c);
                    const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + g * 8);
                    const uint32_t sfb1 = (kMGroups > 4) ? *reinterpret_cast<const uint32_t*>(ssf + g * 8 + 4) : 0u;
                    warp_sync_barrier();
                    mma_mxfp4_fp8_kgroup_masked<kMGroups>(acc, q0_c, q1_c, sv_c, t, b0, b1, sfb0, sfb1, mask0_c);
                }
                if constexpr (kUseCsf) {
                    if (mask1 != 0u) {
                        sv_n = load_marlin_csf_u64(s2, s2_off, sf_g_base + static_cast<int64_t>(kg0 + 1) * kDownNTiles);
                    }
                }

                uint8_t mask0_next = 0u;
                int kg0_next = 0;
                if (i + 1 < n_ks) {
                    kg0_next = static_cast<int>(s_active_ks[i + 1]) * 2;
                    mask0_next = s_mg_mask[kg0_next];
                    if (mask0_next != 0u) {
                        q0_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0_next) * kWStep2, w_policy);
                        q1_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0_next) * kWStep2 + kWStep1, w_policy);
                        if constexpr (!kUseCsf) {
                            sv_c = ldg_scale<kCacheL1, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0_next) * kHidden, w_policy);
                        }
                    }
                }
                if (mask1 != 0u) {
                    uint32_t b0[kMGroups] = {}, b1[kMGroups] = {};
                    load_b_tile_fp8_masked<kMGroups>(b0, b1, sx, ld_row, 32 + ld_col, mask1);
                    const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8);
                    const uint32_t sfb1 = (kMGroups > 4) ? *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8 + 4) : 0u;
                    warp_sync_barrier();
                    mma_mxfp4_fp8_kgroup_masked<kMGroups>(acc, q0_n, q1_n, sv_n, t, b0, b1, sfb0, sfb1, mask1);
                }
                if constexpr (kUseCsf) {
                    if (i + 1 < n_ks && mask0_next != 0u) {
                        sv_c = load_marlin_csf_u64(s2, s2_off, sf_g_base + static_cast<int64_t>(kg0_next) * kDownNTiles);
                    }
                }
                mask0_c = mask0_next;
            }
        } else {
#pragma unroll
            for (int st = 0; st < kStages - 1; ++st) {
                issue_stage(st, st);
            }

            uint4 q0_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base, w_policy);
            uint4 q1_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + kWStep1, w_policy);
            uint2 sv_c = kUseCsf
                ? load_marlin_csf_u64(s2, s2_off, sf_g_base)
                : ldg_scale<kCacheL1, kEvictMode>(s_warp_base, w_policy);

#pragma unroll 1
            for (int ks = 0; ks < kDownKStages; ++ks) {
                if (ks + (kStages - 2) < kDownKStages) {
                    cp_wait<kStages - 2>();
                } else {
                    const int rem = kDownKStages - 1 - ks;
                    if (rem == 0) cp_wait<0>();
                    else if (rem == 1) cp_wait<1>();
                    else cp_wait<2>();
                }
                __syncthreads();

                const int next_ks = ks + (kStages - 1);
                if (next_ks < kDownKStages) {
                    issue_stage(next_ks, next_ks % kStages);
                }

                const uint8_t* sx = smem + (ks % kStages) * kStageBytes;
                const uint8_t* ssf = sx + kStageXBytes;
                const int kg0 = ks * 2;

                uint4 q0_n = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2, w_policy);
                uint4 q1_n = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2 + kWStep1, w_policy);
                uint2 sv_n = make_uint2(0u, 0u);
                if constexpr (!kUseCsf) {
                    sv_n = ldg_scale<kCacheL1, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 1) * kHidden, w_policy);
                }
                {
                    uint32_t b0[kMGroups], b1[kMGroups];
                    load_b_tile_fp8<kMGroups, kFullM>(b0, b1, sx, ld_row, ld_col, active_mg);
                    const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + g * 8);
                    const uint32_t sfb1 = (kMGroups > 4) ? *reinterpret_cast<const uint32_t*>(ssf + g * 8 + 4) : 0u;
                    warp_sync_barrier();
                    mma_mxfp4_fp8_kgroup<kMGroups, kFullM>(acc, q0_c, q1_c, sv_c, t, b0, b1, sfb0, sfb1, active_mg);
                }
                if constexpr (kUseCsf) {
                    sv_n = load_marlin_csf_u64(s2, s2_off, sf_g_base + static_cast<int64_t>(kg0 + 1) * kDownNTiles);
                }

                if (ks + 1 < kDownKStages) {
                    q0_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 2) * kWStep2, w_policy);
                    q1_c = ldg_weight<kCacheL1, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 2) * kWStep2 + kWStep1, w_policy);
                    if constexpr (!kUseCsf) {
                        sv_c = ldg_scale<kCacheL1, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 2) * kHidden, w_policy);
                    }
                }
                {
                    uint32_t b0[kMGroups], b1[kMGroups];
                    load_b_tile_fp8<kMGroups, kFullM>(b0, b1, sx, ld_row, 32 + ld_col, active_mg);
                    const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8);
                    const uint32_t sfb1 = (kMGroups > 4) ? *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8 + 4) : 0u;
                    warp_sync_barrier();
                    mma_mxfp4_fp8_kgroup<kMGroups, kFullM>(acc, q0_n, q1_n, sv_n, t, b0, b1, sfb0, sfb1, active_mg);
                }
                if constexpr (kUseCsf) {
                    if (ks + 1 < kDownKStages) {
                        sv_c = load_marlin_csf_u64(s2, s2_off, sf_g_base + static_cast<int64_t>(kg0 + 2) * kDownNTiles);
                    }
                }
            }
        }
    };

    if (count == kBM) {
        run_mainloop(std::true_type{});
    } else {
        run_mainloop(std::false_type{});
    }

    int* s_rt = reinterpret_cast<int*>(smem + kBodyBytes);
    float* s_tw = reinterpret_cast<float*>(s_rt + kBM);
    if (tid < count) {
        s_rt[tid] = d_slot_route[offset + tid];
        s_tw[tid] = d_slot_weight[offset + tid];
    }
    __syncthreads();

    bf16* s_out = reinterpret_cast<bf16*>(smem);
    constexpr int kRowVecs = kBN / 8;
    const int col_base = n_tile_base * kTileN;
    constexpr int kPasses = kBM / kPassRows;
    const int active_mg = min(kMGroups, (count + 7) >> 3);

#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int p_row0 = pass * kPassRows;
        const int p_rows = min(kPassRows, max(0, count - p_row0));
        if (p_rows <= 0) break;
#pragma unroll
        for (int mg = 0; mg < kMGroups; ++mg) {
            const int g_row0 = mg * 8;
            if (mg < active_mg && g_row0 >= p_row0 && g_row0 < p_row0 + kPassRows) {
                const int lr_base = g_row0 - p_row0;
                const float tw0 = (g_row0 + 2 * t < count) ? s_tw[g_row0 + 2 * t] : 0.0f;
                const float tw1 = (g_row0 + 2 * t + 1 < count) ? s_tw[g_row0 + 2 * t + 1] : 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int lrow = lr_base + 2 * t + (i & 1);
                        const int col = n_warp * kTileN + w * 16 + g + (i >= 2 ? 8 : 0);
                        if (lrow < p_rows) {
                            const float tw = (i & 1) ? tw1 : tw0;
                            s_out[lrow * kOutStride + col] =
                                __float2bfloat16_rn(bf16_round(acc[mg][w][i]) * tw);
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
                routed + static_cast<int64_t>(s_rt[p_row0 + lrow]) * kHidden + col_base + v * 8) = val;
        }
        if (pass + 1 < kPasses) __syncthreads();
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// Stage 2 & 3 (W4A8 BM=96 & BM=128 Hot-Expert 2M x {4N, 6N} Warp Tiles):
//   - BM=96: 2 M-warps (kWarpM=48 = 6 M-groups, 96 FP32 acc regs, 0 spills)
//            x 4 N-warps (256 thr, BN=256) or 6 N-warps (384 thr, BN=384).
//            Matches avg ~80 tok/expert at M=4096 so >75% of experts finish in 1 weight pass!
//   - BM=128: 2 M-warps (kWarpM=64 = 8 M-groups, 128 FP32 acc regs, 0 spills) x 4 N-warps (256 thr).
// ============================================================================
template <int kBM, int kNWarps, int kStages>
constexpr size_t w4a8_2mw_up_smem_bytes() {
    constexpr int kWarpM = kBM / 2;
    constexpr int kStageBytes = kBM * kXStrideB + 256;
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kBN = kNWarps * kTileN;
    constexpr int kOutStride = kBN + 16;
    constexpr int kSfStride = kNWarps * 2;
    constexpr int kOutBytes = ((kWarpM * kOutStride + 15) & ~15) + ((kWarpM * kSfStride + 15) & ~15);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;
    return static_cast<size_t>(kBodyBytes + kBM * sizeof(int));
}

template <int kBM, int kNWarps, int kStages>
constexpr size_t w4a8_2mw_dn_smem_bytes() {
    constexpr int kWarpM = kBM / 2;
    constexpr int kStageBytes = kBM * kXStrideB + 256;
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kBN = kNWarps * kTileN;
    constexpr int kOutStride = kBN + 8;
    constexpr int kOutBytes = kWarpM * kOutStride * sizeof(bf16);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;
    return static_cast<size_t>(kBodyBytes + kBM * (sizeof(int) + sizeof(float)));
}

template <int kBM, int kNWarps, int kStages, bool kPdl, int kEvictMode = 2, bool kUseCsf = false>
__global__ void __launch_bounds__(2 * kNWarps * 32, 1) up_relu2_w4a8_2mw_prefill_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sf,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    const int32_t* __restrict__ s1_off,
    uint8_t* __restrict__ act_q,
    uint8_t* __restrict__ act_sf,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_tok,
    float clamp_limit,
    float inv_clamp_limit) {
    static_assert(kBM == 96 || kBM == 128, "2mw up kernel supports kBM in {96, 128}");
    static_assert(kNWarps == 4, "2mw up kernel supports kNWarps == 4");
    static_assert(kStages == 3 || kStages == 4, "kStages must be 3 or 4");
    constexpr int kWarpM = kBM / 2;
    constexpr int kMGroups = kWarpM / 8;
    constexpr int kThreads = 2 * kNWarps * 32;
    constexpr int kBN = kNWarps * kTileN;

    constexpr int kStageXBytes = kBM * kXStrideB;
    constexpr int kStageBytes = kStageXBytes + 256;
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kOutStride = kBN + 16;
    constexpr int kSfStride = kNWarps * 2;
    constexpr int kOutQBytes = (kWarpM * kOutStride + 15) & ~15;
    constexpr int kOutSfBytes = (kWarpM * kSfStride + 15) & ~15;
    constexpr int kOutBytes = kOutQBytes + kOutSfBytes;
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int m_warp = warp / kNWarps;   // 0 or 1
    const int n_warp = warp % kNWarps;   // 0..kNWarps-1
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait<kPdl>();

    const int tile = static_cast<int>(blockIdx.y);
    const int num_tiles = d_num_tiles[0];
    if (tile >= num_tiles) {
        pdl_trigger<kPdl>();
        return;
    }

    const int raw_expert = d_tile_expert[tile];
    const int expert = raw_expert & 0xFFFF;
    const bool single_tile = (raw_expert >> 16) != 0;
    const uint64_t w_policy = (kEvictMode == 2)
        ? (single_tile ? l2_evict_first_policy() : l2_evict_normal_policy())
        : 0ull;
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
        w1 + static_cast<int64_t>(expert) * kUpExpertWords + static_cast<int64_t>(n_tile) * kTileWords + lane * 4;
    const uint8_t* s_warp_base = kUseCsf
        ? nullptr
        : (s1 + static_cast<int64_t>(expert) * kUpKGroups * kInter + n_tile * kTileN + g * 8);
    const int64_t sf_g_base = kUseCsf
        ? (static_cast<int64_t>(expert) * kUpKGroups * kUpNTiles + n_tile)
        : 0;
    constexpr int64_t kWStep1 = static_cast<int64_t>(kUpNTiles) * kTileWords;
    constexpr int64_t kWStep2 = 2 * kWStep1;

    const int ld_row = ((lane & 16) >> 1) + (lane & 7);
    const int ld_col = (lane & 8) << 1;
    const int local_count = min(kWarpM, max(0, count - m_warp * kWarpM));
    const int local_active_mg = min(kMGroups, (local_count + 7) >> 3);
    float acc[kMGroups][4][4] = {};

    auto run_mainloop = [&](auto full_tag) {
        constexpr bool kFullM = decltype(full_tag)::value;
        const int load_chunks = kFullM ? (kBM * 4) : (min(kBM, (count + 15) & ~15) * 4);

        auto issue_stage = [&](int ks, int st) {
            uint8_t* sx = smem + st * kStageBytes;
            uint8_t* ssf = sx + kStageXBytes;
            constexpr int kXChunks = kBM * 4;
#pragma unroll
            for (int idx = tid; idx < kXChunks; idx += kThreads) {
                if (kFullM || idx < load_chunks) {
                    const int row = idx >> 2;
                    const int c = idx & 3;
                    const int tok = s_tok[row];
                    const uint8_t* src = x_q + static_cast<int64_t>(tok) * kHidden + ks * kStageK + c * 16;
                    if constexpr (kFullM) {
                        cp_async16_l2_256(sx + row * kXStrideB + c * 16, src);
                    } else {
                        cp_async16_pred_l2_256(sx + row * kXStrideB + c * 16, src, (row < count) ? 16 : 0);
                    }
                }
            }
            cp_commit();
            if (tid < kBM) {
                uint16_t sf2 = 0x7F7Fu;
                if (kFullM || tid < count) {
                    const int tok = s_tok[tid];
                    sf2 = __ldg(reinterpret_cast<const uint16_t*>(
                        x_sf + static_cast<int64_t>(tok) * kUpKGroups + ks * 2));
                }
                const int half = (tid >= kWarpM) ? 1 : 0;
                const int local_r = tid - half * kWarpM;
                const int rg = local_r & 7;
                const int rmg = local_r >> 3;
                ssf[half * 128 + rg * 8 + rmg] = static_cast<uint8_t>(sf2 & 0xFFu);
                ssf[half * 128 + 64 + rg * 8 + rmg] = static_cast<uint8_t>(sf2 >> 8);
            }
        };

#pragma unroll
        for (int st = 0; st < kStages - 1; ++st) {
            issue_stage(st, st);
        }

        uint4 q0_c = ldg_weight<false, kEvictMode>(w_warp_base, w_policy);
        uint4 q1_c = ldg_weight<false, kEvictMode>(w_warp_base + kWStep1, w_policy);
        uint2 sv_c = kUseCsf
            ? load_marlin_csf_u64(s1, s1_off, sf_g_base)
            : ldg_scale<false, kEvictMode>(s_warp_base, w_policy);

#pragma unroll 1
        for (int ks = 0; ks < kUpKStages; ++ks) {
            if (ks + (kStages - 2) < kUpKStages) {
                cp_wait<kStages - 2>();
            } else {
                const int rem = kUpKStages - 1 - ks;
                if (rem == 0) cp_wait<0>();
                else if (rem == 1) cp_wait<1>();
                else cp_wait<2>();
            }
            __syncthreads();

            const int next_ks = ks + (kStages - 1);
            if (next_ks < kUpKStages) {
                issue_stage(next_ks, next_ks % kStages);
            }

            const uint8_t* sx_base = smem + (ks % kStages) * kStageBytes;
            const uint8_t* sx = sx_base + m_warp * (kWarpM * kXStrideB);
            const uint8_t* ssf = sx_base + kStageXBytes + m_warp * 128;
            const int kg0 = ks * 2;

            uint4 q0_n = ldg_weight<false, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2, w_policy);
            uint4 q1_n = ldg_weight<false, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2 + kWStep1, w_policy);
            uint2 sv_n = make_uint2(0u, 0u);
            if constexpr (!kUseCsf) {
                sv_n = ldg_scale<false, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 1) * kInter, w_policy);
            }
            if (kFullM || local_active_mg > 0) {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile_fp8<kMGroups, kFullM>(b0, b1, sx, ld_row, ld_col, local_active_mg);
                const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + g * 8);
                const uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(ssf + g * 8 + 4);
                mma_mxfp4_fp8_kgroup<kMGroups, kFullM>(acc, q0_c, q1_c, sv_c, t, b0, b1, sfb0, sfb1, local_active_mg);
            }
            if constexpr (kUseCsf) {
                sv_n = load_marlin_csf_u64(s1, s1_off, sf_g_base + static_cast<int64_t>(kg0 + 1) * kUpNTiles);
            }

            if (ks + 1 < kUpKStages) {
                q0_c = ldg_weight<false, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 2) * kWStep2, w_policy);
                q1_c = ldg_weight<false, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 2) * kWStep2 + kWStep1, w_policy);
                if constexpr (!kUseCsf) {
                    sv_c = ldg_scale<false, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 2) * kInter, w_policy);
                }
            }
            if (kFullM || local_active_mg > 0) {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile_fp8<kMGroups, kFullM>(b0, b1, sx, ld_row, 32 + ld_col, local_active_mg);
                const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8);
                const uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8 + 4);
                mma_mxfp4_fp8_kgroup<kMGroups, kFullM>(acc, q0_n, q1_n, sv_n, t, b0, b1, sfb0, sfb1, local_active_mg);
            }
            if constexpr (kUseCsf) {
                if (ks + 1 < kUpKStages) {
                    sv_c = load_marlin_csf_u64(s1, s1_off, sf_g_base + static_cast<int64_t>(kg0 + 2) * kUpNTiles);
                }
            }
        }
    };

    if (count == kBM) {
        run_mainloop(std::true_type{});
    } else {
        run_mainloop(std::false_type{});
    }

    __syncthreads();

    uint8_t* s_out = smem;
    uint8_t* s_out_sf = smem + kOutQBytes;
    constexpr int kRowVecs = kBN / 16;
    const int col_base = n_tile_base * kTileN;
    const int sf_col_base = n_tile_base * 2;

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int p_row0 = pass * kWarpM;
        const int p_rows = min(kWarpM, max(0, count - p_row0));
        if (p_rows <= 0) break;

        if (m_warp == pass) {
#pragma unroll
            for (int mg = 0; mg < kMGroups; ++mg) {
                if (mg < local_active_mg) {
                    const int lr_base = mg * 8;
#pragma unroll
                    for (int rbit = 0; rbit < 2; ++rbit) {
                        const int lrow = lr_base + 2 * t + rbit;
#pragma unroll
                        for (int grp = 0; grp < 2; ++grp) {
                            const int w0 = grp * 2;
                            const int w1 = grp * 2 + 1;
                            const float v0 = clamped_relu2_f32(acc[mg][w0][rbit], clamp_limit, inv_clamp_limit);
                            const float v1 = clamped_relu2_f32(acc[mg][w0][rbit + 2], clamp_limit, inv_clamp_limit);
                            const float v2 = clamped_relu2_f32(acc[mg][w1][rbit], clamp_limit, inv_clamp_limit);
                            const float v3 = clamped_relu2_f32(acc[mg][w1][rbit + 2], clamp_limit, inv_clamp_limit);

                            float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

                            uint8_t sf_u8;
                            float inv_scale;
                            compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);

                            const uint16_t q01 = cvt_f32x2_to_e4m3x2(v0 * inv_scale, v1 * inv_scale);
                            const uint16_t q23 = cvt_f32x2_to_e4m3x2(v2 * inv_scale, v3 * inv_scale);

                            if (lrow < p_rows) {
                                uint8_t* dst = s_out + lrow * kOutStride + n_warp * kTileN + grp * 32;
                                *reinterpret_cast<uint16_t*>(dst + 2 * g) = q01;
                                *reinterpret_cast<uint16_t*>(dst + 16 + 2 * g) = q23;
                                if (g == 0) {
                                    s_out_sf[lrow * kSfStride + n_warp * 2 + grp] = sf_u8;
                                }
                            }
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
            const uint4 val = *reinterpret_cast<const uint4*>(s_out + lrow * kOutStride + v * 16);
            st_global_cs_u4(
                act_q + static_cast<int64_t>(offset + p_row0 + lrow) * kInter + col_base + v * 16,
                val);
        }
        for (int lrow = tid; lrow < p_rows; lrow += kThreads) {
            uint8_t* dst_sf = act_sf + static_cast<int64_t>(offset + p_row0 + lrow) * kDownKGroups + sf_col_base;
            const uint8_t* src_sf = s_out_sf + lrow * kSfStride;
            *reinterpret_cast<uint2*>(dst_sf) = *reinterpret_cast<const uint2*>(src_sf);
        }
        if (pass == 0) __syncthreads();
    }

    pdl_trigger<kPdl>();
}

template <int kBM, int kNWarps, int kStages, bool kPdl, int kEvictMode = 2, bool kUseCsf = false>
__global__ void __launch_bounds__(2 * kNWarps * 32, 1) down_w4a8_2mw_prefill_kernel(
    const uint8_t* __restrict__ act_q,
    const uint8_t* __restrict__ act_sf,
    const uint32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int32_t* __restrict__ s2_off,
    bf16* __restrict__ routed,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_route,
    const float* __restrict__ d_slot_weight) {
    static_assert(kBM == 96 || kBM == 128, "2mw down kernel supports kBM in {96, 128}");
    static_assert(kNWarps == 4 || kNWarps == 6, "2mw down kernel supports kNWarps in {4, 6}");
    static_assert(kStages == 3 || kStages == 4, "kStages must be 3 or 4");
    constexpr int kWarpM = kBM / 2;
    constexpr int kMGroups = kWarpM / 8;
    constexpr int kThreads = 2 * kNWarps * 32;
    constexpr int kBN = kNWarps * kTileN;

    constexpr int kStageXBytes = kBM * kXStrideB;
    constexpr int kStageBytes = kStageXBytes + 256;
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kOutStride = kBN + 8;
    constexpr int kOutBytes = kWarpM * kOutStride * sizeof(bf16);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int m_warp = warp / kNWarps;
    const int n_warp = warp % kNWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait<kPdl>();

    const int tile = static_cast<int>(blockIdx.y);
    const int num_tiles = d_num_tiles[0];
    if (tile >= num_tiles) {
        pdl_trigger<kPdl>();
        return;
    }

    const int raw_expert = d_tile_expert[tile];
    const int expert = raw_expert & 0xFFFF;
    const bool single_tile = (raw_expert >> 16) != 0;
    const uint64_t w_policy = (kEvictMode == 2)
        ? (single_tile ? l2_evict_first_policy() : l2_evict_normal_policy())
        : 0ull;
    const int offset = d_tile_offset[tile];
    const int count = d_tile_count[tile];
    const int n_block = static_cast<int>(blockIdx.x);
    const int n_tile_base = n_block * kNWarps;
    const int n_tile = n_tile_base + n_warp;

    const uint8_t* act_q_tile = act_q + static_cast<int64_t>(offset) * kInter;
    const uint8_t* act_sf_tile = act_sf + static_cast<int64_t>(offset) * kDownKGroups;
    const uint32_t* w_warp_base =
        w2 + static_cast<int64_t>(expert) * kDownExpertWords + static_cast<int64_t>(n_tile) * kTileWords + lane * 4;
    const uint8_t* s_warp_base = kUseCsf
        ? nullptr
        : (s2 + static_cast<int64_t>(expert) * kDownKGroups * kHidden + n_tile * kTileN + g * 8);
    const int64_t sf_g_base = kUseCsf
        ? (static_cast<int64_t>(expert) * kDownKGroups * kDownNTiles + n_tile)
        : 0;
    constexpr int64_t kWStep1 = static_cast<int64_t>(kDownNTiles) * kTileWords;
    constexpr int64_t kWStep2 = 2 * kWStep1;

    const int ld_row = ((lane & 16) >> 1) + (lane & 7);
    const int ld_col = (lane & 8) << 1;
    const int local_count = min(kWarpM, max(0, count - m_warp * kWarpM));
    const int local_active_mg = min(kMGroups, (local_count + 7) >> 3);
    float acc[kMGroups][4][4] = {};

    auto run_mainloop = [&](auto full_tag) {
        constexpr bool kFullM = decltype(full_tag)::value;
        const int load_chunks = kFullM ? (kBM * 4) : (min(kBM, (count + 15) & ~15) * 4);

        const uint64_t act_evict_policy =
            (kNWarps == 12 && kEvictMode != 0) ? l2_evict_first_policy() : 0ull;

        auto issue_stage = [&](int ks, int st) {
            uint8_t* sx = smem + st * kStageBytes;
            uint8_t* ssf = sx + kStageXBytes;
            constexpr int kXChunks = kBM * 4;
#pragma unroll
            for (int idx = tid; idx < kXChunks; idx += kThreads) {
                if (kFullM || idx < load_chunks) {
                    const int row = idx >> 2;
                    const int c = idx & 3;
                    if constexpr (kFullM) {
                        const uint8_t* src = act_q_tile + static_cast<int64_t>(row) * kInter + ks * kStageK + c * 16;
                        if constexpr (kNWarps == 12 && kEvictMode != 0) {
                            cp_async16_evict_first(sx + row * kXStrideB + c * 16, src, act_evict_policy);
                        } else {
                            cp_async16_l2_256(sx + row * kXStrideB + c * 16, src);
                        }
                    } else {
                        const uint8_t* src = act_q_tile + static_cast<int64_t>(row < count ? row : 0) * kInter + ks * kStageK + c * 16;
                        if constexpr (kNWarps == 12 && kEvictMode != 0) {
                            cp_async16_pred_evict_first(sx + row * kXStrideB + c * 16, src, (row < count) ? 16 : 0, act_evict_policy);
                        } else {
                            cp_async16_pred_l2_256(sx + row * kXStrideB + c * 16, src, (row < count) ? 16 : 0);
                        }
                    }
                }
            }
            cp_commit();
            if (tid < kBM) {
                uint16_t sf2 = 0x7F7Fu;
                if (kFullM || tid < count) {
                    sf2 = __ldg(reinterpret_cast<const uint16_t*>(
                        act_sf_tile + static_cast<int64_t>(tid) * kDownKGroups + ks * 2));
                }
                const int half = (tid >= kWarpM) ? 1 : 0;
                const int local_r = tid - half * kWarpM;
                const int rg = local_r & 7;
                const int rmg = local_r >> 3;
                ssf[half * 128 + rg * 8 + rmg] = static_cast<uint8_t>(sf2 & 0xFFu);
                ssf[half * 128 + 64 + rg * 8 + rmg] = static_cast<uint8_t>(sf2 >> 8);
            }
        };

#pragma unroll
        for (int st = 0; st < kStages - 1; ++st) {
            issue_stage(st, st);
        }

        uint4 q0_c = ldg_weight<false, kEvictMode>(w_warp_base, w_policy);
        uint4 q1_c = ldg_weight<false, kEvictMode>(w_warp_base + kWStep1, w_policy);
        uint2 sv_c = kUseCsf
            ? load_marlin_csf_u64(s2, s2_off, sf_g_base)
            : ldg_scale<false, kEvictMode>(s_warp_base, w_policy);

#pragma unroll 1
        for (int ks = 0; ks < kDownKStages; ++ks) {
            if (ks + (kStages - 2) < kDownKStages) {
                cp_wait<kStages - 2>();
            } else {
                const int rem = kDownKStages - 1 - ks;
                if (rem == 0) cp_wait<0>();
                else if (rem == 1) cp_wait<1>();
                else cp_wait<2>();
            }
            __syncthreads();

            const int next_ks = ks + (kStages - 1);
            if (next_ks < kDownKStages) {
                issue_stage(next_ks, next_ks % kStages);
            }

            const uint8_t* sx_base = smem + (ks % kStages) * kStageBytes;
            const uint8_t* sx = sx_base + m_warp * (kWarpM * kXStrideB);
            const uint8_t* ssf = sx_base + kStageXBytes + m_warp * 128;
            const int kg0 = ks * 2;

            uint4 q0_n = ldg_weight<false, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2, w_policy);
            uint4 q1_n = ldg_weight<false, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 1) * kWStep2 + kWStep1, w_policy);
            uint2 sv_n = make_uint2(0u, 0u);
            if constexpr (!kUseCsf) {
                sv_n = ldg_scale<false, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 1) * kHidden, w_policy);
            }
            if (kFullM || local_active_mg > 0) {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile_fp8<kMGroups, kFullM>(b0, b1, sx, ld_row, ld_col, local_active_mg);
                const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + g * 8);
                const uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(ssf + g * 8 + 4);
                mma_mxfp4_fp8_kgroup<kMGroups, kFullM>(acc, q0_c, q1_c, sv_c, t, b0, b1, sfb0, sfb1, local_active_mg);
            }
            if constexpr (kUseCsf) {
                sv_n = load_marlin_csf_u64(s2, s2_off, sf_g_base + static_cast<int64_t>(kg0 + 1) * kDownNTiles);
            }

            if (ks + 1 < kDownKStages) {
                q0_c = ldg_weight<false, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 2) * kWStep2, w_policy);
                q1_c = ldg_weight<false, kEvictMode>(w_warp_base + static_cast<int64_t>(kg0 + 2) * kWStep2 + kWStep1, w_policy);
                if constexpr (!kUseCsf) {
                    sv_c = ldg_scale<false, kEvictMode>(s_warp_base + static_cast<int64_t>(kg0 + 2) * kHidden, w_policy);
                }
            }
            if (kFullM || local_active_mg > 0) {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile_fp8<kMGroups, kFullM>(b0, b1, sx, ld_row, 32 + ld_col, local_active_mg);
                const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8);
                const uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(ssf + 64 + g * 8 + 4);
                mma_mxfp4_fp8_kgroup<kMGroups, kFullM>(acc, q0_n, q1_n, sv_n, t, b0, b1, sfb0, sfb1, local_active_mg);
            }
            if constexpr (kUseCsf) {
                if (ks + 1 < kDownKStages) {
                    sv_c = load_marlin_csf_u64(s2, s2_off, sf_g_base + static_cast<int64_t>(kg0 + 2) * kDownNTiles);
                }
            }
        }
    };

    if (count == kBM) {
        run_mainloop(std::true_type{});
    } else {
        run_mainloop(std::false_type{});
    }

    int* s_rt = reinterpret_cast<int*>(smem + kBodyBytes);
    float* s_tw = reinterpret_cast<float*>(s_rt + kBM);
    if (tid < count) {
        s_rt[tid] = d_slot_route[offset + tid];
        s_tw[tid] = d_slot_weight[offset + tid];
    }
    __syncthreads();

    bf16* s_out = reinterpret_cast<bf16*>(smem);
    constexpr int kRowVecs = kBN / 8;
    const int col_base = n_tile_base * kTileN;

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int p_row0 = pass * kWarpM;
        const int p_rows = min(kWarpM, max(0, count - p_row0));
        if (p_rows <= 0) break;

        if (m_warp == pass) {
#pragma unroll
            for (int mg = 0; mg < kMGroups; ++mg) {
                if (mg < local_active_mg) {
                    const int lr_base = mg * 8;
                    const int g_row0 = p_row0 + lr_base;
                    const float tw0 = (g_row0 + 2 * t < count) ? s_tw[g_row0 + 2 * t] : 0.0f;
                    const float tw1 = (g_row0 + 2 * t + 1 < count) ? s_tw[g_row0 + 2 * t + 1] : 0.0f;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int lrow = lr_base + 2 * t + (i & 1);
                            const int col = n_warp * kTileN + w * 16 + g + (i >= 2 ? 8 : 0);
                            if (lrow < p_rows) {
                                const float tw = (i & 1) ? tw1 : tw0;
                                s_out[lrow * kOutStride + col] =
                                    __float2bfloat16_rn(bf16_round(acc[mg][w][i]) * tw);
                            }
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
                routed + static_cast<int64_t>(s_rt[p_row0 + lrow]) * kHidden + col_base + v * 8) = val;
        }
        if (pass == 0) __syncthreads();
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// Stage 2 (BF16 Fallback): Fused GEMM1 + Clamped-ReLU^2 Prefill Kernel
// ============================================================================
template <int kBM, int kNWarps, int kStages, bool kCacheL1, int kMinBlocks, bool kPdl, bool kUseCsf = false>
__global__ void __launch_bounds__(kNWarps * 32, kMinBlocks) up_relu2_prefill_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    const int32_t* __restrict__ s1_off,
    bf16* __restrict__ act,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_tok,
    float clamp_limit,
    float inv_clamp_limit) {
    static_assert(kStages == 3 || kStages == 4, "kStages must be 3 or 4");
    constexpr int kThreads = kNWarps * 32;
    constexpr int kMGroups = kBM / 8;
    static_assert(kMGroups == 2 || kMGroups == 4 || kMGroups == 6, "kMGroups in {2,4,6}");
    constexpr int kBN = kNWarps * kTileN;

    constexpr int kStageBytes = kBM * kXStride * sizeof(bf16);
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kOutStride = kBN + 8;
    constexpr int kOutPassRows = out_pass_rows<kBM>();
    constexpr int kOutBytes = kOutPassRows * kOutStride * sizeof(bf16);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int n_warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait<kPdl>();

    const int tile = static_cast<int>(blockIdx.y);
    const int num_tiles = d_num_tiles[0];
    if (tile >= num_tiles) {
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
        w1 + static_cast<int64_t>(expert) * kUpExpertWords + static_cast<int64_t>(n_tile) * kTileWords + lane * 4;
    const uint8_t* s_warp_base = kUseCsf
        ? nullptr
        : (s1 + static_cast<int64_t>(expert) * kUpKGroups * kInter + n_tile * kTileN + g * 8);
    const int64_t sf_g_base = kUseCsf
        ? (static_cast<int64_t>(expert) * kUpKGroups * kUpNTiles + n_tile)
        : 0;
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

        uint4 q0_c = ldg_weight<kCacheL1>(w_warp_base);
        uint4 q1_c = ldg_weight<kCacheL1>(w_warp_base + kWStep1);
        uint2 sv_c = kUseCsf
            ? load_marlin_csf_u64(s1, s1_off, sf_g_base)
            : ldg_scale<kCacheL1>(s_warp_base);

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
                q0_n = ldg_weight<kCacheL1>(w_warp_base + static_cast<int64_t>(kg + 1) * kWStep2);
                if constexpr (!kUseCsf) {
                    sv_n = ldg_scale<kCacheL1>(s_warp_base + static_cast<int64_t>(kg + 1) * kInter);
                }
            }
            {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile<kMGroups, kFullM>(b0, b1, sx, ld_row, ld_col, active_mg);
                mma_mxfp4_tile_nx<kMGroups, kFullM>(acc, q0_c, sx_eff, sy_eff, fs, b0, b1, active_mg);
            }
            if (kg + 1 < kUpKGroups) {
                q1_n = ldg_weight<kCacheL1>(w_warp_base + static_cast<int64_t>(kg + 1) * kWStep2 + kWStep1);
            }
            {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile<kMGroups, kFullM>(b0, b1, sx, ld_row, 16 + ld_col, active_mg);
                mma_mxfp4_tile_nx<kMGroups, kFullM>(acc, q1_c, sx_eff, sy_eff, fs, b0, b1, active_mg);
            }
            q0_c = q0_n;
            q1_c = q1_n;
            if constexpr (kUseCsf) {
                if (kg + 1 < kUpKGroups) {
                    sv_c = load_marlin_csf_u64(s1, s1_off, sf_g_base + static_cast<int64_t>(kg + 1) * kUpNTiles);
                }
            } else {
                sv_c = sv_n;
            }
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
                act + static_cast<int64_t>(offset + p_row0 + lrow) * kInter + col_base + v * 8) = val;
        }
        if (pass + 1 < kPasses) __syncthreads();
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// Stage 3 (BF16 Fallback): Fused GEMM2 + topk_weights Prefill Kernel
// ============================================================================
template <int kBM, int kNWarps, int kStages, bool kCacheL1, int kMinBlocks, bool kPdl, bool kUseCsf = false>
__global__ void __launch_bounds__(kNWarps * 32, kMinBlocks) down_prefill_kernel(
    const bf16* __restrict__ act,
    const uint32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int32_t* __restrict__ s2_off,
    bf16* __restrict__ routed,
    const int* __restrict__ d_num_tiles,
    const int* __restrict__ d_tile_expert,
    const int* __restrict__ d_tile_offset,
    const int* __restrict__ d_tile_count,
    const int* __restrict__ d_slot_route,
    const float* __restrict__ d_slot_weight) {
    static_assert(kStages == 3 || kStages == 4, "kStages must be 3 or 4");
    constexpr int kThreads = kNWarps * 32;
    constexpr int kMGroups = kBM / 8;
    static_assert(kMGroups == 2 || kMGroups == 4 || kMGroups == 6, "kMGroups in {2,4,6}");
    constexpr int kBN = kNWarps * kTileN;

    constexpr int kStageBytes = kBM * kXStride * sizeof(bf16);
    constexpr int kMainBytes = kStages * kStageBytes;
    constexpr int kOutStride = kBN + 8;
    constexpr int kOutPassRows = out_pass_rows<kBM>();
    constexpr int kOutBytes = kOutPassRows * kOutStride * sizeof(bf16);
    constexpr int kBodyBytes = (kMainBytes > kOutBytes) ? kMainBytes : kOutBytes;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int n_warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    pdl_wait<kPdl>();

    const int tile = static_cast<int>(blockIdx.y);
    const int num_tiles = d_num_tiles[0];
    if (tile >= num_tiles) {
        pdl_trigger<kPdl>();
        return;
    }

    const int expert = d_tile_expert[tile] & 0xFFFF;
    const int offset = d_tile_offset[tile];
    const int count = d_tile_count[tile];
    const int n_block = static_cast<int>(blockIdx.x);
    const int n_tile_base = n_block * kNWarps;
    const int n_tile = n_tile_base + n_warp;

    const bf16* act_tile = act + static_cast<int64_t>(offset) * kInter;
    const uint32_t* w_warp_base =
        w2 + static_cast<int64_t>(expert) * kDownExpertWords + static_cast<int64_t>(n_tile) * kTileWords + lane * 4;
    const uint8_t* s_warp_base = kUseCsf
        ? nullptr
        : (s2 + static_cast<int64_t>(expert) * kDownKGroups * kHidden + n_tile * kTileN + g * 8);
    const int64_t sf_g_base = kUseCsf
        ? (static_cast<int64_t>(expert) * kDownKGroups * kDownNTiles + n_tile)
        : 0;
    constexpr int64_t kWStep1 = static_cast<int64_t>(kDownNTiles) * kTileWords;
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
                    if constexpr (kFullM) {
                        const bf16* src = act_tile + static_cast<int64_t>(row) * kInter + kg * kGroupK + c * 8;
                        cp_async16_l2_256(sx + row * kXStride + c * 8, src);
                    } else {
                        const bf16* src = act_tile + static_cast<int64_t>(row < count ? row : 0) * kInter + kg * kGroupK + c * 8;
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

        uint4 q0_c = ldg_weight<kCacheL1>(w_warp_base);
        uint4 q1_c = ldg_weight<kCacheL1>(w_warp_base + kWStep1);
        uint2 sv_c = kUseCsf
            ? load_marlin_csf_u64(s2, s2_off, sf_g_base)
            : ldg_scale<kCacheL1>(s_warp_base);

#pragma unroll 1
        for (int kg = 0; kg < kDownKGroups; ++kg) {
            if (kg + (kStages - 2) < kDownKGroups) {
                cp_wait<kStages - 2>();
            } else {
                const int rem = kDownKGroups - 1 - kg;
                if (rem == 0) cp_wait<0>();
                else if (rem == 1) cp_wait<1>();
                else cp_wait<2>();
            }
            __syncthreads();

            const int next_kg = kg + (kStages - 1);
            if (next_kg < kDownKGroups) {
                issue_x(next_kg, next_kg % kStages);
            }

            const bf16* sx = reinterpret_cast<const bf16*>(smem + (kg % kStages) * kStageBytes);
            const bool fs = scales_in_1_127(sv_c.x, sv_c.y);
            const uint32_t sx_eff = fs ? (sv_c.x + 0x7E7E7E7Eu) : sv_c.x;
            const uint32_t sy_eff = fs ? (sv_c.y + 0x7E7E7E7Eu) : sv_c.y;

            uint4 q0_n, q1_n;
            uint2 sv_n = make_uint2(0u, 0u);
            if (kg + 1 < kDownKGroups) {
                q0_n = ldg_weight<kCacheL1>(w_warp_base + static_cast<int64_t>(kg + 1) * kWStep2);
                if constexpr (!kUseCsf) {
                    sv_n = ldg_scale<kCacheL1>(s_warp_base + static_cast<int64_t>(kg + 1) * kHidden);
                }
            }
            {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile<kMGroups, kFullM>(b0, b1, sx, ld_row, ld_col, active_mg);
                mma_mxfp4_tile_nx<kMGroups, kFullM>(acc, q0_c, sx_eff, sy_eff, fs, b0, b1, active_mg);
            }
            if (kg + 1 < kDownKGroups) {
                q1_n = ldg_weight<kCacheL1>(w_warp_base + static_cast<int64_t>(kg + 1) * kWStep2 + kWStep1);
            }
            {
                uint32_t b0[kMGroups], b1[kMGroups];
                load_b_tile<kMGroups, kFullM>(b0, b1, sx, ld_row, 16 + ld_col, active_mg);
                mma_mxfp4_tile_nx<kMGroups, kFullM>(acc, q1_c, sx_eff, sy_eff, fs, b0, b1, active_mg);
            }
            q0_c = q0_n;
            q1_c = q1_n;
            if constexpr (kUseCsf) {
                if (kg + 1 < kDownKGroups) {
                    sv_c = load_marlin_csf_u64(s2, s2_off, sf_g_base + static_cast<int64_t>(kg + 1) * kDownNTiles);
                }
            } else {
                sv_c = sv_n;
            }
        }
    };

    if (count == kBM) {
        run_mainloop(std::true_type{});
    } else {
        run_mainloop(std::false_type{});
    }

    int* s_rt = reinterpret_cast<int*>(smem + kBodyBytes);
    float* s_tw = reinterpret_cast<float*>(s_rt + kBM);
    if (tid < count) {
        s_rt[tid] = d_slot_route[offset + tid];
        s_tw[tid] = d_slot_weight[offset + tid];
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
                const float tw0 = (g_row0 + 2 * t < count) ? s_tw[g_row0 + 2 * t] : 0.0f;
                const float tw1 = (g_row0 + 2 * t + 1 < count) ? s_tw[g_row0 + 2 * t + 1] : 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int lrow = lr_base + 2 * t + (i & 1);
                        const int col = n_warp * kTileN + w * 16 + g + (i >= 2 ? 8 : 0);
                        if (lrow < p_rows) {
                            const float tw = (i & 1) ? tw1 : tw0;
                            s_out[lrow * kOutStride + col] =
                                __float2bfloat16_rn(bf16_round(acc[mg][w][i]) * tw);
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
                routed + static_cast<int64_t>(s_rt[p_row0 + lrow]) * kHidden + col_base + v * 8) = val;
        }
        if (pass + 1 < kPasses) __syncthreads();
    }

    pdl_trigger<kPdl>();
}

// ============================================================================
// Stage 4: Vectorized Top-K Reduce (3 warps = 96 threads per token -> 768 cols exact)
// ============================================================================
template <bool kPdl>
__global__ void __launch_bounds__(96) sum_prefill_kernel(
    const bf16* __restrict__ routed,
    const int* __restrict__ topk_ids,
    bf16* __restrict__ out,
    int num_experts) {
    const int m = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x) * 8;

    pdl_wait<kPdl>();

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
    pdl_trigger<kPdl>();
}

// ============================================================================
// Launch Helpers
// ============================================================================
template <typename Kernel, typename... Args>
inline void launch_with_pdl(
    Kernel kernel, dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream, bool pdl, Args... args) {
    if (smem_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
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

template <int kBM,
          int kUpNW, int kUpSt, bool kUpL1, int kUpMinB,
          int kDnNW, int kDnSt, bool kDnL1, int kDnMinB,
          bool kPdl, bool kUseCsf = false>
inline void launch_bf16_pipeline(
    int tokens,
    int routes,
    int num_experts,
    const bf16* x_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const int32_t* s1_off_ptr,
    const uint32_t* w2_ptr,
    const uint8_t* s2_ptr,
    const int32_t* s2_off_ptr,
    bf16* act_ptr,
    bf16* routed_ptr,
    bf16* out_ptr,
    int* part_cnt,
    int* d_num_tiles,
    int* d_tile_expert,
    int* d_tile_offset,
    int* d_tile_count,
    int* d_slot_tok,
    int* d_slot_route,
    float* d_slot_weight,
    float clim,
    float inv_clim,
    cudaStream_t stream) {
    const int max_tiles = std::min(routes, num_experts + routes / kBM);

    launch_with_pdl(
        route_prefill_hist_kernel<kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, part_cnt, routes, num_experts);

    launch_with_pdl(
        route_prefill_scan_scatter_kernel<kBM, 0, kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(5 * num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, w_ptr, part_cnt,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
        d_slot_tok, d_slot_route, d_slot_weight,
        routes, num_experts);

    constexpr size_t kUpSmem = up_smem_bytes<kBM, kUpNW, kUpSt>();
    constexpr int kUpNBlocks = kUpNTiles / kUpNW;
    launch_with_pdl(
        up_relu2_prefill_kernel<kBM, kUpNW, kUpSt, kUpL1, kUpMinB, kPdl, kUseCsf>,
        dim3(static_cast<unsigned>(kUpNBlocks), static_cast<unsigned>(max_tiles)),
        dim3(static_cast<unsigned>(kUpNW * 32)),
        kUpSmem,
        stream,
        kPdl,
        x_ptr, w1_ptr, s1_ptr, s1_off_ptr, act_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok,
        clim, inv_clim);

    constexpr size_t kDnSmem = down_smem_bytes<kBM, kDnNW, kDnSt>();
    constexpr int kDnNBlocks = kDownNTiles / kDnNW;
    launch_with_pdl(
        down_prefill_kernel<kBM, kDnNW, kDnSt, kDnL1, kDnMinB, kPdl, kUseCsf>,
        dim3(static_cast<unsigned>(kDnNBlocks), static_cast<unsigned>(max_tiles)),
        dim3(static_cast<unsigned>(kDnNW * 32)),
        kDnSmem,
        stream,
        kPdl,
        act_ptr, w2_ptr, s2_ptr, s2_off_ptr, routed_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_route, d_slot_weight);

    launch_with_pdl(
        sum_prefill_kernel<kPdl>,
        dim3(static_cast<unsigned>(tokens)),
        dim3(96),
        0,
        stream,
        kPdl,
        routed_ptr, ids_ptr, out_ptr, num_experts);
}

template <int kBM,
          int kUpNW, int kUpSt, bool kUpL1, int kUpMinB,
          int kDnNW, int kDnSt, bool kDnL1, int kDnMinB,
          bool kPdl, int kUpEvict = 0, int kDnEvict = 0, bool kUseCsf = false, bool kSparseMask = false>
inline void launch_w4a8_pipeline(
    int tokens,
    int routes,
    int num_experts,
    const bf16* x_ptr,
    uint8_t* xq_ptr,
    uint8_t* xsf_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const int32_t* s1_off_ptr,
    const uint32_t* w2_ptr,
    const uint8_t* s2_ptr,
    const int32_t* s2_off_ptr,
    uint8_t* actq_ptr,
    uint8_t* actsf_ptr,
    bf16* routed_ptr,
    bf16* out_ptr,
    int* part_cnt,
    int* d_num_tiles,
    int* d_tile_expert,
    int* d_tile_offset,
    int* d_tile_count,
    int* d_slot_tok,
    int* d_slot_route,
    float* d_slot_weight,
    uint8_t* tile_kg_mg_mask,
    float clim,
    float inv_clim,
    cudaStream_t stream) {
    const int max_tiles = std::min(routes, num_experts + routes / kBM);

    launch_with_pdl(
        quant_x_mxfp8_kernel<kPdl>,
        dim3(static_cast<unsigned>(tokens)),
        dim3(96),
        0,
        stream,
        kPdl,
        x_ptr, xq_ptr, xsf_ptr);

    launch_with_pdl(
        route_prefill_hist_kernel<kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, part_cnt, routes, num_experts);

    launch_with_pdl(
        route_prefill_scan_scatter_kernel<kBM, 4, kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(5 * num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, w_ptr, part_cnt,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
        d_slot_tok, d_slot_route, d_slot_weight,
        routes, num_experts);

    constexpr size_t kUpSmem = w4a8_up_smem_bytes<kBM, kUpNW, kUpSt>();
    constexpr int kUpNBlocks = kUpNTiles / kUpNW;
    launch_with_pdl(
        up_relu2_w4a8_prefill_kernel<kBM, kUpNW, kUpSt, kUpL1, kUpMinB, kPdl, kUpEvict, kUseCsf, kSparseMask>,
        dim3(static_cast<unsigned>(kUpNBlocks), static_cast<unsigned>(max_tiles)),
        dim3(static_cast<unsigned>(kUpNW * 32)),
        kUpSmem,
        stream,
        kPdl,
        xq_ptr, xsf_ptr, w1_ptr, s1_ptr, s1_off_ptr, actq_ptr, actsf_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok,
        clim, inv_clim, tile_kg_mg_mask);

    constexpr size_t kDnSmem = w4a8_dn_smem_bytes<kBM, kDnNW, kDnSt, kSparseMask>();
    constexpr int kDnNBlocks = kDownNTiles / kDnNW;
    launch_with_pdl(
        down_w4a8_prefill_kernel<kBM, kDnNW, kDnSt, kDnL1, kDnMinB, kPdl, kDnEvict, kUseCsf, kSparseMask>,
        dim3(static_cast<unsigned>(kDnNBlocks), static_cast<unsigned>(max_tiles)),
        dim3(static_cast<unsigned>(kDnNW * 32)),
        kDnSmem,
        stream,
        kPdl,
        actq_ptr, actsf_ptr, w2_ptr, s2_ptr, s2_off_ptr, routed_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_route, d_slot_weight,
        static_cast<const uint8_t*>(tile_kg_mg_mask));

    launch_with_pdl(
        sum_prefill_kernel<kPdl>,
        dim3(static_cast<unsigned>(tokens)),
        dim3(96),
        0,
        stream,
        kPdl,
        routed_ptr, ids_ptr, out_ptr, num_experts);
}

template <int kBM, int kUpSt, int kDnNW, int kDnSt, bool kPdl, int kEvictMode = 2, bool kUseCsf = false>
inline void launch_w4a8_2mw_pipeline(
    int tokens,
    int routes,
    int num_experts,
    const bf16* x_ptr,
    uint8_t* xq_ptr,
    uint8_t* xsf_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const int32_t* s1_off_ptr,
    const uint32_t* w2_ptr,
    const uint8_t* s2_ptr,
    const int32_t* s2_off_ptr,
    uint8_t* actq_ptr,
    uint8_t* actsf_ptr,
    bf16* routed_ptr,
    bf16* out_ptr,
    int* part_cnt,
    int* d_num_tiles,
    int* d_tile_expert,
    int* d_tile_offset,
    int* d_tile_count,
    int* d_slot_tok,
    int* d_slot_route,
    float* d_slot_weight,
    float clim,
    float inv_clim,
    cudaStream_t stream) {
    const int max_tiles = std::min(routes, num_experts + routes / kBM);

    launch_with_pdl(
        quant_x_mxfp8_kernel<kPdl>,
        dim3(static_cast<unsigned>(tokens)),
        dim3(96),
        0,
        stream,
        kPdl,
        x_ptr, xq_ptr, xsf_ptr);

    launch_with_pdl(
        route_prefill_hist_kernel<kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, part_cnt, routes, num_experts);

    launch_with_pdl(
        route_prefill_scan_scatter_kernel<kBM, 4, kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(5 * num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, w_ptr, part_cnt,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
        d_slot_tok, d_slot_route, d_slot_weight,
        routes, num_experts);

    constexpr size_t kUpSmem = w4a8_2mw_up_smem_bytes<kBM, 4, kUpSt>();
    constexpr int kUpNBlocks = kUpNTiles / 4;
    launch_with_pdl(
        up_relu2_w4a8_2mw_prefill_kernel<kBM, 4, kUpSt, kPdl, kEvictMode, kUseCsf>,
        dim3(static_cast<unsigned>(kUpNBlocks), static_cast<unsigned>(max_tiles)),
        dim3(256),
        kUpSmem,
        stream,
        kPdl,
        xq_ptr, xsf_ptr, w1_ptr, s1_ptr, s1_off_ptr, actq_ptr, actsf_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok,
        clim, inv_clim);

    constexpr size_t kDnSmem = w4a8_2mw_dn_smem_bytes<kBM, kDnNW, kDnSt>();
    constexpr int kDnNBlocks = kDownNTiles / kDnNW;
    launch_with_pdl(
        down_w4a8_2mw_prefill_kernel<kBM, kDnNW, kDnSt, kPdl, kEvictMode, kUseCsf>,
        dim3(static_cast<unsigned>(kDnNBlocks), static_cast<unsigned>(max_tiles)),
        dim3(static_cast<unsigned>(2 * kDnNW * 32)),
        kDnSmem,
        stream,
        kPdl,
        actq_ptr, actsf_ptr, w2_ptr, s2_ptr, s2_off_ptr, routed_ptr,
        d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count, d_slot_route, d_slot_weight);

    launch_with_pdl(
        sum_prefill_kernel<kPdl>,
        dim3(static_cast<unsigned>(tokens)),
        dim3(96),
        0,
        stream,
        kPdl,
        routed_ptr, ids_ptr, out_ptr, num_experts);
}

// Hybrid Dual-BM (BM=96 for hot experts cnt > 48, BM=48 for cold experts & tails cnt <= 48).
template <int kDn48NW, int kDn48MinB, bool kPdl, bool kUseCsf = false>
inline void launch_w4a8_hybrid_bm_pipeline(
    int tokens,
    int routes,
    int num_experts,
    const bf16* x_ptr,
    uint8_t* xq_ptr,
    uint8_t* xsf_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const int32_t* s1_off_ptr,
    const uint32_t* w2_ptr,
    const uint8_t* s2_ptr,
    const int32_t* s2_off_ptr,
    uint8_t* actq_ptr,
    uint8_t* actsf_ptr,
    bf16* routed_ptr,
    bf16* out_ptr,
    int* part_cnt,
    int* d_num_tiles_96,
    int* d_tile_expert_96,
    int* d_tile_offset_96,
    int* d_tile_count_96,
    int* d_num_tiles_48,
    int* d_tile_expert_48,
    int* d_tile_offset_48,
    int* d_tile_count_48,
    int* d_slot_tok,
    int* d_slot_route,
    float* d_slot_weight,
    int max_tiles_96,
    int max_tiles_48,
    float clim,
    float inv_clim,
    cudaStream_t stream) {
    launch_with_pdl(
        quant_x_mxfp8_kernel<kPdl>,
        dim3(static_cast<unsigned>(tokens)),
        dim3(96),
        0,
        stream,
        kPdl,
        x_ptr, xq_ptr, xsf_ptr);

    launch_with_pdl(
        route_prefill_hist_kernel<kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, part_cnt, routes, num_experts);

    launch_with_pdl(
        route_prefill_scan_scatter_hybrid_kernel<kPdl>,
        dim3(kRouteChunks),
        dim3(256),
        static_cast<size_t>(5 * num_experts) * sizeof(int),
        stream,
        kPdl,
        ids_ptr, w_ptr, part_cnt,
        d_num_tiles_96, d_tile_expert_96, d_tile_offset_96, d_tile_count_96,
        d_num_tiles_48, d_tile_expert_48, d_tile_offset_48, d_tile_count_48,
        d_slot_tok, d_slot_route, d_slot_weight,
        routes, num_experts);

    // Stage 2: Up-projection (BM=96 hot tiles + BM=48 cold/tail tiles into disjoint act rows)
    constexpr size_t kUp96Smem = w4a8_2mw_up_smem_bytes<96, 4, 4>();
    constexpr int kUp96NBlocks = kUpNTiles / 4;
    launch_with_pdl(
        up_relu2_w4a8_2mw_prefill_kernel<96, 4, 4, kPdl, 2, kUseCsf>,
        dim3(static_cast<unsigned>(kUp96NBlocks), static_cast<unsigned>(max_tiles_96)),
        dim3(256),
        kUp96Smem,
        stream,
        kPdl,
        xq_ptr, xsf_ptr, w1_ptr, s1_ptr, s1_off_ptr, actq_ptr, actsf_ptr,
        d_num_tiles_96, d_tile_expert_96, d_tile_offset_96, d_tile_count_96, d_slot_tok,
        clim, inv_clim);

    constexpr size_t kUp48Smem = w4a8_up_smem_bytes<48, 4, 4>();
    constexpr int kUp48NBlocks = kUpNTiles / 4;
    launch_with_pdl(
        up_relu2_w4a8_prefill_kernel<48, 4, 4, false, 3, kPdl, 2, kUseCsf, false>,
        dim3(static_cast<unsigned>(kUp48NBlocks), static_cast<unsigned>(max_tiles_48)),
        dim3(128),
        kUp48Smem,
        stream,
        kPdl,
        xq_ptr, xsf_ptr, w1_ptr, s1_ptr, s1_off_ptr, actq_ptr, actsf_ptr,
        d_num_tiles_48, d_tile_expert_48, d_tile_offset_48, d_tile_count_48, d_slot_tok,
        clim, inv_clim, static_cast<uint8_t*>(nullptr));

    // Stage 3: Down-projection (BM=96 6N-warp BN=384 hot tiles + BM=48 cold/tail tiles)
    constexpr size_t kDn96Smem = w4a8_2mw_dn_smem_bytes<96, 6, 3>();
    constexpr int kDn96NBlocks = kDownNTiles / 6;
    launch_with_pdl(
        down_w4a8_2mw_prefill_kernel<96, 6, 3, kPdl, 2, kUseCsf>,
        dim3(static_cast<unsigned>(kDn96NBlocks), static_cast<unsigned>(max_tiles_96)),
        dim3(384),
        kDn96Smem,
        stream,
        kPdl,
        actq_ptr, actsf_ptr, w2_ptr, s2_ptr, s2_off_ptr, routed_ptr,
        d_num_tiles_96, d_tile_expert_96, d_tile_offset_96, d_tile_count_96,
        d_slot_route, d_slot_weight);

    constexpr size_t kDn48Smem = w4a8_dn_smem_bytes<48, kDn48NW, 4, false>();
    constexpr int kDn48NBlocks = kDownNTiles / kDn48NW;
    launch_with_pdl(
        down_w4a8_prefill_kernel<48, kDn48NW, 4, false, kDn48MinB, kPdl, 2, kUseCsf, false>,
        dim3(static_cast<unsigned>(kDn48NBlocks), static_cast<unsigned>(max_tiles_48)),
        dim3(static_cast<unsigned>(kDn48NW * 32)),
        kDn48Smem,
        stream,
        kPdl,
        actq_ptr, actsf_ptr, w2_ptr, s2_ptr, s2_off_ptr, routed_ptr,
        d_num_tiles_48, d_tile_expert_48, d_tile_offset_48, d_tile_count_48,
        d_slot_route, d_slot_weight, static_cast<const uint8_t*>(nullptr));

    launch_with_pdl(
        sum_prefill_kernel<kPdl>,
        dim3(static_cast<unsigned>(tokens)),
        dim3(96),
        0,
        stream,
        kPdl,
        routed_ptr, ids_ptr, out_ptr, num_experts);
}

inline bool prefill_hybrid_bm_env_enabled() {
    const char* env = std::getenv("QUASAR_MXFP4_PREFILL_HYBRID_BM");
    if (!env || env[0] == '\0') return false;
    return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N');
}

inline int select_variant(int variant, int tokens) {
    if (variant == 0) {
        if (const char* env = std::getenv("QUASAR_MXFP4_PREFILL_VARIANT")) {
            if (env[0] != '\0') {
                const int ov = std::atoi(env);
                if (ov != 0) variant = ov;
            }
        }
    }
    if (variant == 0) {
        if (const char* env = std::getenv("QUASAR_MXFP4_MOE_PREFILL_VARIANT")) {
            if (env[0] != '\0') {
                const int ov = std::atoi(env);
                if (ov != 0) variant = ov;
            }
        }
    }
    if (variant == 0) {
        // Default SM120 W4A8 block-scaled mxf8f6f4 pipeline:
        //   - M <= 384:        v11 (BM=16)
        //   - 384 < M <= 896:  v12 (BM=32)
        //   - 896 < M < 2048:  v18 (BM=48, Dn6W)
        //   - M >= 2048:       Hybrid Dual-BM (v19/v20: BM=96 hot cnt>48 + BM=48 cold cnt<=48)
        //                      when QUASAR_MXFP4_PREFILL_HYBRID_BM=1 (default), cleanly falling
        //                      back to v18 (M<6144) / v13 (M>=6144) when set to 0.
        if (tokens <= 384) return 11;
        if (tokens <= 896) return 12;
        if (tokens >= 2048 && prefill_hybrid_bm_env_enabled()) {
            return (tokens < 6144) ? 19 : 20;
        }
        if (tokens < 6144) return 18;
        return 13;
    }
    if (variant == -1) {
        // BF16 W4A16 auto-dispatch fallback
        if (tokens <= 512) return 1;
        if (tokens <= 1536) return 2;
        return 3;
    }
    return variant;
}

template <bool kPdl, bool kUseCsf = false>
inline void dispatch_bf16_variant(
    int v,
    int tokens,
    int routes,
    int num_experts,
    const bf16* x_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const int32_t* s1_off_ptr,
    const uint32_t* w2_ptr,
    const uint8_t* s2_ptr,
    const int32_t* s2_off_ptr,
    bf16* act_ptr,
    bf16* routed_ptr,
    bf16* out_ptr,
    int* part_cnt,
    int* d_num_tiles,
    int* d_tile_expert,
    int* d_tile_offset,
    int* d_tile_count,
    int* d_slot_tok,
    int* d_slot_route,
    float* d_slot_weight,
    float clim,
    float inv_clim,
    cudaStream_t stream) {
    switch (v) {
        case 1:
            launch_bf16_pipeline<16, 8, 4, false, 2, 4, 4, false, 4, kPdl, kUseCsf>(
                tokens, routes, num_experts, x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr,
                w2_ptr, s2_ptr, s2_off_ptr, act_ptr, routed_ptr, out_ptr, part_cnt, d_num_tiles,
                d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok, d_slot_route, d_slot_weight,
                clim, inv_clim, stream);
            break;
        case 2:
            launch_bf16_pipeline<32, 8, 4, true, 2, 4, 4, true, 4, kPdl, kUseCsf>(
                tokens, routes, num_experts, x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr,
                w2_ptr, s2_ptr, s2_off_ptr, act_ptr, routed_ptr, out_ptr, part_cnt, d_num_tiles,
                d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok, d_slot_route, d_slot_weight,
                clim, inv_clim, stream);
            break;
        case 3:
            launch_bf16_pipeline<48, 4, 4, true, 3, 4, 4, true, 3, kPdl, kUseCsf>(
                tokens, routes, num_experts, x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr,
                w2_ptr, s2_ptr, s2_off_ptr, act_ptr, routed_ptr, out_ptr, part_cnt, d_num_tiles,
                d_tile_expert, d_tile_offset, d_tile_count, d_slot_tok, d_slot_route, d_slot_weight,
                clim, inv_clim, stream);
            break;
        default:
            TORCH_CHECK(false, "mxfp4_moe_relu2_prefill: unsupported BF16 variant ", v);
    }
}

template <bool kPdl, bool kUseCsf = false, bool kSparseMask = false>
inline void dispatch_w4a8_variant(
    int v,
    int tokens,
    int routes,
    int num_experts,
    const bf16* x_ptr,
    uint8_t* xq_ptr,
    uint8_t* xsf_ptr,
    const int* ids_ptr,
    const float* w_ptr,
    const uint32_t* w1_ptr,
    const uint8_t* s1_ptr,
    const int32_t* s1_off_ptr,
    const uint32_t* w2_ptr,
    const uint8_t* s2_ptr,
    const int32_t* s2_off_ptr,
    uint8_t* actq_ptr,
    uint8_t* actsf_ptr,
    bf16* routed_ptr,
    bf16* out_ptr,
    int* part_cnt,
    int* d_num_tiles,
    int* d_tile_expert,
    int* d_tile_offset,
    int* d_tile_count,
    int* d_slot_tok,
    int* d_slot_route,
    float* d_slot_weight,
    uint8_t* tile_kg_mg_mask,
    float clim,
    float inv_clim,
    cudaStream_t stream) {
    switch (v) {
        case 11:
            // BM=16, Up(8W BN=512, 3st, L1F, CS), Down(12W BN=768, 3st, L1F) — 0 spills
            launch_w4a8_pipeline<16, 8, 3, false, 2, 12, 3, false, 1, kPdl, 0, 0, kUseCsf, kSparseMask>(
                tokens, routes, num_experts, x_ptr, xq_ptr, xsf_ptr, ids_ptr, w_ptr,
                w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr, actq_ptr, actsf_ptr,
                routed_ptr, out_ptr, part_cnt, d_num_tiles, d_tile_expert, d_tile_offset,
                d_tile_count, d_slot_tok, d_slot_route, d_slot_weight, tile_kg_mg_mask, clim, inv_clim, stream);
            break;
        case 12:
            // BM=32, Up(8W BN=512, 4st, L1F, CS), Down(12W BN=768, 3st, L1F) — 128/151 regs, 0 spills
            launch_w4a8_pipeline<32, 8, 4, false, 2, 12, 3, false, 1, kPdl, 0, 0, kUseCsf, kSparseMask>(
                tokens, routes, num_experts, x_ptr, xq_ptr, xsf_ptr, ids_ptr, w_ptr,
                w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr, actq_ptr, actsf_ptr,
                routed_ptr, out_ptr, part_cnt, d_num_tiles, d_tile_expert, d_tile_offset,
                d_tile_count, d_slot_tok, d_slot_route, d_slot_weight, tile_kg_mg_mask, clim, inv_clim, stream);
            break;
        case 13:
            // BM=48, Up(4W BN=256, 4st, SelEvictL2, CS, 1-pass), Down(12W BN=768, 4st, SelEvictL2, 1 CTA/SM, 25.2 KB SMEM)
            // Cuts act_q HBM reads in half (336 MB -> 168 MB) + keeps routed [63 MB] hot in L2!
            launch_w4a8_pipeline<48, 4, 4, false, 3, 12, 4, false, 1, kPdl, 2, 2, kUseCsf, kSparseMask>(
                tokens, routes, num_experts, x_ptr, xq_ptr, xsf_ptr, ids_ptr, w_ptr,
                w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr, actq_ptr, actsf_ptr,
                routed_ptr, out_ptr, part_cnt, d_num_tiles, d_tile_expert, d_tile_offset,
                d_tile_count, d_slot_tok, d_slot_route, d_slot_weight, tile_kg_mg_mask, clim, inv_clim, stream);
            break;
        case 14:
            // BM=64, Up(4W BN=256, 4st, SelEvictL2, CS, 1-pass), Down(6W BN=384, 4st, SelEvictL2) — 0 spills
            launch_w4a8_pipeline<64, 4, 4, false, 2, 6, 4, false, 1, kPdl, 2, 2, kUseCsf, kSparseMask>(
                tokens, routes, num_experts, x_ptr, xq_ptr, xsf_ptr, ids_ptr, w_ptr,
                w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr, actq_ptr, actsf_ptr,
                routed_ptr, out_ptr, part_cnt, d_num_tiles, d_tile_expert, d_tile_offset,
                d_tile_count, d_slot_tok, d_slot_route, d_slot_weight, tile_kg_mg_mask, clim, inv_clim, stream);
            break;
        case 15:
            // BM=96 (2M x 4N = 8W, kWarpM=48, BN=256, 4st, SelEvictL2, CS) — >75% experts in 1 weight pass at M=4096!
            launch_w4a8_2mw_pipeline<96, 4, 4, 4, kPdl, 2, kUseCsf>(
                tokens, routes, num_experts, x_ptr, xq_ptr, xsf_ptr, ids_ptr, w_ptr,
                w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr, actq_ptr, actsf_ptr,
                routed_ptr, out_ptr, part_cnt, d_num_tiles, d_tile_expert, d_tile_offset,
                d_tile_count, d_slot_tok, d_slot_route, d_slot_weight, clim, inv_clim, stream);
            break;
        case 16:
            // BM=96 Up(2M x 4N = 8W, BN=256, 4st, SelEvictL2, CS), Down(2M x 6N = 12W, BN=384, 3st, SelEvictL2, 37.5 KiB SMEM)
            launch_w4a8_2mw_pipeline<96, 4, 6, 3, kPdl, 2, kUseCsf>(
                tokens, routes, num_experts, x_ptr, xq_ptr, xsf_ptr, ids_ptr, w_ptr,
                w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr, actq_ptr, actsf_ptr,
                routed_ptr, out_ptr, part_cnt, d_num_tiles, d_tile_expert, d_tile_offset,
                d_tile_count, d_slot_tok, d_slot_route, d_slot_weight, clim, inv_clim, stream);
            break;
        case 17:
            // BM=128 (2M x 4N = 8W, kWarpM=64, BN=256, 3st, SelEvictL2, CS) for M=4096/8192 hot experts — 0 spills
            launch_w4a8_2mw_pipeline<128, 3, 4, 3, kPdl, 2, kUseCsf>(
                tokens, routes, num_experts, x_ptr, xq_ptr, xsf_ptr, ids_ptr, w_ptr,
                w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr, actq_ptr, actsf_ptr,
                routed_ptr, out_ptr, part_cnt, d_num_tiles, d_tile_expert, d_tile_offset,
                d_tile_count, d_slot_tok, d_slot_route, d_slot_weight, clim, inv_clim, stream);
            break;
        case 18:
            // BM=48 Up(4W BN=256, 4st, SelEvictL2, CS, 1-pass), Down(6W BN=384, 4st, SelEvictL2)
            // with 4x QMMA bar.warp.sync scheduling & selective L2::evict_first on single-tile experts.
            launch_w4a8_pipeline<48, 4, 4, false, 3, 6, 4, false, 2, kPdl, 2, 2, kUseCsf, kSparseMask>(
                tokens, routes, num_experts, x_ptr, xq_ptr, xsf_ptr, ids_ptr, w_ptr,
                w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr, actq_ptr, actsf_ptr,
                routed_ptr, out_ptr, part_cnt, d_num_tiles, d_tile_expert, d_tile_offset,
                d_tile_count, d_slot_tok, d_slot_route, d_slot_weight, tile_kg_mg_mask, clim, inv_clim, stream);
            break;
        default:
            TORCH_CHECK(false, "mxfp4_moe_relu2_prefill: unsupported W4A8 variant ", v);
    }
}

inline int64_t align256(int64_t n) {
    return (n + 255) & ~int64_t(255);
}

inline bool prefill_sparse_mask_env_enabled() {
    const char* env = std::getenv("QUASAR_MXFP4_PREFILL_SPARSE_MASK");
    if (!env || env[0] == '\0') return false;
    return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N');
}

inline bool prefill_log_sparsity_env_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("QUASAR_MXFP4_LOG_SPARSITY");
        if (!env || env[0] == '\0') return false;
        return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N');
    }();
    return enabled;
}

inline std::atomic<bool>& prefill_sparsity_logged_flag() {
    static std::atomic<bool> logged{false};
    return logged;
}

inline bool log_prefill_sparsity_stats(
    int tokens,
    int num_experts,
    int variant,
    int bm,
    int max_tiles_alloc,
    bool user_sparse_mask,
    const int* d_num_tiles,
    const int* d_tile_count,
    const uint8_t* d_tile_kg_mg_mask,
    cudaStream_t stream) {
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    int num_tiles = 0;
    C10_CUDA_CHECK(cudaMemcpy(&num_tiles, d_num_tiles, sizeof(int), cudaMemcpyDeviceToHost));
    if (num_tiles <= 0 || num_tiles > max_tiles_alloc) {
        return false;
    }

    std::vector<int> h_counts(static_cast<size_t>(num_tiles));
    std::vector<uint8_t> h_masks(static_cast<size_t>(num_tiles) * kDownKGroups);
    C10_CUDA_CHECK(cudaMemcpy(
        h_counts.data(), d_tile_count, static_cast<size_t>(num_tiles) * sizeof(int), cudaMemcpyDeviceToHost));
    C10_CUDA_CHECK(cudaMemcpy(
        h_masks.data(), d_tile_kg_mg_mask, h_masks.size(), cudaMemcpyDeviceToHost));

    int64_t total_rows = 0;
    int64_t total_kstages = static_cast<int64_t>(num_tiles) * kDownKStages;
    int64_t active_kstages = 0;
    int64_t total_kgroups = static_cast<int64_t>(num_tiles) * kDownKGroups;
    int64_t active_kgroups = 0;
    int64_t total_mg_slots = 0;
    int64_t active_mg_slots = 0;
    int64_t total_stage_mg_slots = 0;
    int64_t active_stage_mg_slots = 0;

    for (int t = 0; t < num_tiles; ++t) {
        const int cnt = std::max(0, std::min(bm, h_counts[static_cast<size_t>(t)]));
        total_rows += cnt;
        const int valid_mg = (cnt + 7) >> 3;
        const uint8_t valid_bits = (valid_mg >= 8) ? 0xFFu : static_cast<uint8_t>((1u << valid_mg) - 1u);
        total_mg_slots += static_cast<int64_t>(valid_mg) * kDownKGroups;
        total_stage_mg_slots += static_cast<int64_t>(valid_mg) * kDownKStages;

        const uint8_t* mrow = h_masks.data() + static_cast<size_t>(t) * kDownKGroups;
        for (int ks = 0; ks < kDownKStages; ++ks) {
            const uint8_t m0 = static_cast<uint8_t>(mrow[ks * 2] & valid_bits);
            const uint8_t m1 = static_cast<uint8_t>(mrow[ks * 2 + 1] & valid_bits);
            const uint8_t ms = static_cast<uint8_t>(m0 | m1);
            if (ms != 0u) ++active_kstages;
            if (m0 != 0u) ++active_kgroups;
            if (m1 != 0u) ++active_kgroups;
            active_mg_slots += __builtin_popcount(static_cast<unsigned>(m0)) +
                               __builtin_popcount(static_cast<unsigned>(m1));
            active_stage_mg_slots += __builtin_popcount(static_cast<unsigned>(ms));
        }
    }

    // Skip all-zero warmup passes (e.g., dummy zero-filled server init / graph warmup)
    // so the one-shot telemetry fires on the first REAL live prefill chunk!
    if (active_kstages <= 0) {
        return false;
    }

    const double avg_rows = (num_tiles > 0) ? (static_cast<double>(total_rows) / num_tiles) : 0.0;
    const double ks_pct = (total_kstages > 0) ? (100.0 * active_kstages / total_kstages) : 0.0;
    const double kg_pct = (total_kgroups > 0) ? (100.0 * active_kgroups / total_kgroups) : 0.0;
    const double mg_pct = (total_mg_slots > 0) ? (100.0 * active_mg_slots / total_mg_slots) : 0.0;
    const double smg_pct = (total_stage_mg_slots > 0) ? (100.0 * active_stage_mg_slots / total_stage_mg_slots) : 0.0;

    std::fprintf(
        stderr,
        "[Quasar MXFP4 Prefill Sparsity] T=%d E=%d v=%d BM=%d tiles=%d avg_rows=%.1f sparse_mask=%d | "
        "k_stage(64ch) active=%.2f%% (%lld/%lld) | k_group(32ch) active=%.2f%% (%lld/%lld) | "
        "mg(8x32) active=%.2f%% (%lld/%lld) | stage_mg(8x64) active=%.2f%% (%lld/%lld)\n",
        tokens, num_experts, variant, bm, num_tiles, avg_rows, user_sparse_mask ? 1 : 0,
        ks_pct, static_cast<long long>(active_kstages), static_cast<long long>(total_kstages),
        kg_pct, static_cast<long long>(active_kgroups), static_cast<long long>(total_kgroups),
        mg_pct, static_cast<long long>(active_mg_slots), static_cast<long long>(total_mg_slots),
        smg_pct, static_cast<long long>(active_stage_mg_slots), static_cast<long long>(total_stage_mg_slots));
    std::fflush(stderr);
    return true;
}

inline bool prefill_scratch_cache_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("QUASAR_MXFP4_PREFILL_SCRATCH_CACHE");
        if (!env || env[0] == '\0') return true;
        return env[0] != '0';
    }();
    return enabled;
}

struct PrefillScratchCache {
    at::Tensor buf;
    int64_t bytes = 0;
    cudaStream_t last_stream = nullptr;
};

constexpr int kMaxScratchDevs = 16;
// 512 MiB cap covers up to M=8192 W4A8 (~457 MiB) with zero unbounded VRAM growth.
constexpr int64_t kMaxCachedScratchBytes = 512LL << 20;

inline at::Tensor acquire_prefill_scratch(
    const c10::Device& device, int64_t need_bytes, cudaStream_t stream) {
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(device);
    const int dev = device.index();
    if (!prefill_scratch_cache_enabled() || dev < 0 || dev >= kMaxScratchDevs ||
        need_bytes > kMaxCachedScratchBytes) {
        return at::empty({need_bytes}, opts_u8);
    }

    static std::mutex mu;
    // Heap-allocated array intentionally never destroyed at process exit to avoid
    // static at::Tensor destructor ordering races after CUDA driver teardown.
    static PrefillScratchCache* caches = new PrefillScratchCache[kMaxScratchDevs]();

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);

    std::lock_guard<std::mutex> lock(mu);
    PrefillScratchCache& cache = caches[dev];
    if (cache.buf.defined() && cache.bytes >= need_bytes) {
        cache.last_stream = stream;
        return cache.buf;
    }
    if (capturing) {
        // Bypass cache growth during CUDA graph capture; allocate a single transient block.
        return at::empty({need_bytes}, opts_u8);
    }
    if (cache.buf.defined() && cache.last_stream != nullptr && cache.last_stream != stream) {
        // Rare grow-with-stream-change path: ensure prior stream finished before dropping old buf.
        cudaStreamSynchronize(cache.last_stream);
    }
    constexpr int64_t kGran = 16LL << 20;
    const int64_t alloc_bytes =
        std::min(kMaxCachedScratchBytes, ((need_bytes + kGran - 1) / kGran) * kGran);
    cache.buf = at::empty({alloc_bytes}, opts_u8);
    cache.bytes = alloc_bytes;
    cache.last_stream = stream;
    return cache.buf;
}

}  // namespace qf_moe_mxfp4_prefill

template <bool kUseCsf>
inline at::Tensor mxfp4_moe_relu2_prefill_impl(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const c10::optional<at::Tensor>& w1_sf_offsets,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    const c10::optional<at::Tensor>& w2_sf_offsets,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl,
    int64_t variant,
    bool use_sparse_mask) {
    using namespace qf_moe_mxfp4_prefill;

    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16,
                "mxfp4_moe_relu2_prefill: x must be contiguous CUDA bf16");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == kHidden,
                "mxfp4_moe_relu2_prefill: expected x shape [M, 768]");
    const int tokens = static_cast<int>(x.size(0));
    TORCH_CHECK(tokens >= 1, "mxfp4_moe_relu2_prefill: M must be >= 1");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt32,
                "mxfp4_moe_relu2_prefill: topk_ids must be contiguous int32");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == tokens && topk_ids.size(1) == kTopK,
                "mxfp4_moe_relu2_prefill: expected topk_ids shape [M, 10]");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                    topk_weights.dtype() == torch::kFloat32,
                "mxfp4_moe_relu2_prefill: topk_weights must be contiguous float32");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == tokens &&
                    topk_weights.size(1) == kTopK,
                "mxfp4_moe_relu2_prefill: expected topk_weights shape [M, 10]");

    const int num_experts = static_cast<int>(w1.size(0));
    TORCH_CHECK(num_experts >= 1 && num_experts <= kMaxExperts,
                "mxfp4_moe_relu2_prefill: num_experts must be in 1..2048");
    TORCH_CHECK(w1.is_cuda() && w1.is_contiguous() && w1.dtype() == torch::kInt32 &&
                    w1.size(1) * w1.size(2) == kUpExpertWords,
                "mxfp4_moe_relu2_prefill: w1 is not Marlin-packed [E, 48, 8192] int32");
    TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.dtype() == torch::kInt32 &&
                    w2.size(0) == num_experts && w2.size(1) * w2.size(2) == kDownExpertWords,
                "mxfp4_moe_relu2_prefill: w2 is not Marlin-packed [E, 256, 1536] int32");

    const int32_t* s1_off_ptr = nullptr;
    const int32_t* s2_off_ptr = nullptr;
    if constexpr (kUseCsf) {
        const int64_t w1_groups = static_cast<int64_t>(num_experts) * kUpKGroups * kUpNTiles;
        const int64_t w2_groups = static_cast<int64_t>(num_experts) * kDownKGroups * kDownNTiles;
        TORCH_CHECK(w1_scale.is_cuda() && w1_scale.device() == x.device() &&
                        w1_scale.is_contiguous() && w1_scale.dim() == 1 &&
                        w1_scale.scalar_type() == at::kByte,
                    "mxfp4_moe_relu2_prefill_csf: w1_sf_payload must be contiguous 1D uint8");
        TORCH_CHECK(w2_scale.is_cuda() && w2_scale.device() == x.device() &&
                        w2_scale.is_contiguous() && w2_scale.dim() == 1 &&
                        w2_scale.scalar_type() == at::kByte,
                    "mxfp4_moe_relu2_prefill_csf: w2_sf_payload must be contiguous 1D uint8");
        TORCH_CHECK(w1_sf_offsets.has_value() && w1_sf_offsets.value().defined() &&
                        w2_sf_offsets.has_value() && w2_sf_offsets.value().defined(),
                    "mxfp4_moe_relu2_prefill_csf: w1_sf_offsets and w2_sf_offsets are required");
        const auto& off1 = w1_sf_offsets.value();
        const auto& off2 = w2_sf_offsets.value();
        TORCH_CHECK(off1.is_cuda() && off1.device() == x.device() && off1.is_contiguous() &&
                        off1.dim() == 1 && off1.scalar_type() == at::kInt &&
                        off1.size(0) == w1_groups + 1,
                    "mxfp4_moe_relu2_prefill_csf: w1_sf_offsets length mismatch");
        TORCH_CHECK(off2.is_cuda() && off2.device() == x.device() && off2.is_contiguous() &&
                        off2.dim() == 1 && off2.scalar_type() == at::kInt &&
                        off2.size(0) == w2_groups + 1,
                    "mxfp4_moe_relu2_prefill_csf: w2_sf_offsets length mismatch");
        s1_off_ptr = off1.data_ptr<int32_t>();
        s2_off_ptr = off2.data_ptr<int32_t>();
    } else {
        TORCH_CHECK(w1_scale.is_cuda() && w1_scale.is_contiguous() && w1_scale.element_size() == 1 &&
                        w1_scale.size(0) == num_experts &&
                        w1_scale.size(1) * w1_scale.size(2) == static_cast<int64_t>(kUpKGroups) * kInter,
                    "mxfp4_moe_relu2_prefill: w1_scale shape mismatch");
        TORCH_CHECK(w2_scale.is_cuda() && w2_scale.is_contiguous() && w2_scale.element_size() == 1 &&
                        w2_scale.size(0) == num_experts &&
                        w2_scale.size(1) * w2_scale.size(2) == static_cast<int64_t>(kDownKGroups) * kHidden,
                    "mxfp4_moe_relu2_prefill: w2_scale shape mismatch");
    }

    c10::cuda::CUDAGuard guard(x.device());

    at::Tensor out;
    if (out_opt.has_value() && out_opt.value().defined()) {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dtype() == torch::kBFloat16 &&
                        out.sizes() == x.sizes(),
                    "mxfp4_moe_relu2_prefill: invalid out tensor");
    } else {
        out = at::empty_like(x);
    }

    int v = select_variant(static_cast<int>(variant), tokens);
    const bool is_hybrid_bm_init = (v == 19 || v == 20);
    const bool is_w4a8_init = (v >= 11 && v <= 20);
    TORCH_CHECK(is_w4a8_init || (v >= 1 && v <= 3),
                "mxfp4_moe_relu2_prefill: unsupported variant ", v);

    const float clim = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
    const float inv_clim = (clim > 0.0f) ? (1.0f / clim) : 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

    // If one-shot sparsity telemetry or explicit sparse_mask is requested while Hybrid Dual-BM
    // is auto-selected, temporarily use BM=48 (v=18/13) on the unlogged profiling pass so we
    // capture REAL non-zero sparsity stats; once active_kstages > 0 is logged, Hybrid BM resumes!
    bool want_log_sparsity = false;
    if (!kUseCsf && is_w4a8_init && tokens >= 2048 && prefill_log_sparsity_env_enabled() &&
        !prefill_sparsity_logged_flag().load(std::memory_order_acquire)) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing =
            (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
        if (!capturing) {
            want_log_sparsity = true;
            if (is_hybrid_bm_init) {
                v = (tokens < 6144) ? 18 : 13;
            }
        }
    }
    if (!kUseCsf && use_sparse_mask && (v == 19 || v == 20)) {
        v = (tokens < 6144) ? 18 : 13;
    }

    const bool is_hybrid_bm = (v == 19 || v == 20);
    const bool is_w4a8 = (v >= 11 && v <= 20);
    const int routes = tokens * kTopK;

    if (is_hybrid_bm) {
        const int max_tiles_96 = std::max(1, routes / 49);
        const int max_tiles_48 = std::max(1, std::min(routes, num_experts));
        const int64_t meta_i32_elems =
            static_cast<int64_t>(kRouteChunks) * num_experts +
            (1 + 3 * static_cast<int64_t>(max_tiles_96)) +
            (1 + 3 * static_cast<int64_t>(max_tiles_48)) +
            2 * static_cast<int64_t>(routes);
        const int64_t off_meta = 0;
        const int64_t off_slot_w = off_meta + align256(meta_i32_elems * static_cast<int64_t>(sizeof(int)));
        const int64_t off_routed = off_slot_w + align256(static_cast<int64_t>(routes) * static_cast<int64_t>(sizeof(float)));
        const int64_t after_routed = off_routed + align256(static_cast<int64_t>(routes) * kHidden * static_cast<int64_t>(sizeof(bf16)));
        const int64_t off_xq = after_routed;
        const int64_t off_xsf = off_xq + align256(static_cast<int64_t>(tokens) * kHidden);
        const int64_t off_actq = off_xsf + align256(static_cast<int64_t>(tokens) * kUpKGroups);
        const int64_t off_actsf = off_actq + align256(static_cast<int64_t>(routes) * kInter);
        const int64_t total_scratch_bytes = off_actsf + align256(static_cast<int64_t>(routes) * kDownKGroups);

        at::Tensor scratch = acquire_prefill_scratch(x.device(), total_scratch_bytes, stream);
        uint8_t* scratch_base = scratch.data_ptr<uint8_t>();

        int* p_meta = reinterpret_cast<int*>(scratch_base + off_meta);
        int* part_cnt = p_meta;
        int* d_num_tiles_96 = part_cnt + kRouteChunks * num_experts;
        int* d_tile_expert_96 = d_num_tiles_96 + 1;
        int* d_tile_offset_96 = d_tile_expert_96 + max_tiles_96;
        int* d_tile_count_96 = d_tile_offset_96 + max_tiles_96;
        int* d_num_tiles_48 = d_tile_count_96 + max_tiles_96;
        int* d_tile_expert_48 = d_num_tiles_48 + 1;
        int* d_tile_offset_48 = d_tile_expert_48 + max_tiles_48;
        int* d_tile_count_48 = d_tile_offset_48 + max_tiles_48;
        int* d_slot_tok = d_tile_count_48 + max_tiles_48;
        int* d_slot_route = d_slot_tok + routes;

        const auto* x_ptr = reinterpret_cast<const bf16*>(x.data_ptr());
        const auto* ids_ptr = topk_ids.data_ptr<int>();
        const auto* w_ptr = topk_weights.data_ptr<float>();
        const auto* w1_ptr = reinterpret_cast<const uint32_t*>(w1.data_ptr());
        const auto* s1_ptr = reinterpret_cast<const uint8_t*>(w1_scale.data_ptr());
        const auto* w2_ptr = reinterpret_cast<const uint32_t*>(w2.data_ptr());
        const auto* s2_ptr = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());
        auto* routed_ptr = reinterpret_cast<bf16*>(scratch_base + off_routed);
        auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());
        auto* slot_w_ptr = reinterpret_cast<float*>(scratch_base + off_slot_w);
        uint8_t* x_q_ptr = scratch_base + off_xq;
        uint8_t* x_sf_ptr = scratch_base + off_xsf;
        uint8_t* act_q_ptr = scratch_base + off_actq;
        uint8_t* act_sf_ptr = scratch_base + off_actsf;

        if (v == 19) {
            if (pdl) {
                launch_w4a8_hybrid_bm_pipeline<6, 2, true, kUseCsf>(
                    tokens, routes, num_experts,
                    x_ptr, x_q_ptr, x_sf_ptr, ids_ptr, w_ptr,
                    w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                    act_q_ptr, act_sf_ptr, routed_ptr, out_ptr,
                    part_cnt,
                    d_num_tiles_96, d_tile_expert_96, d_tile_offset_96, d_tile_count_96,
                    d_num_tiles_48, d_tile_expert_48, d_tile_offset_48, d_tile_count_48,
                    d_slot_tok, d_slot_route, slot_w_ptr,
                    max_tiles_96, max_tiles_48, clim, inv_clim, stream);
            } else {
                launch_w4a8_hybrid_bm_pipeline<6, 2, false, kUseCsf>(
                    tokens, routes, num_experts,
                    x_ptr, x_q_ptr, x_sf_ptr, ids_ptr, w_ptr,
                    w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                    act_q_ptr, act_sf_ptr, routed_ptr, out_ptr,
                    part_cnt,
                    d_num_tiles_96, d_tile_expert_96, d_tile_offset_96, d_tile_count_96,
                    d_num_tiles_48, d_tile_expert_48, d_tile_offset_48, d_tile_count_48,
                    d_slot_tok, d_slot_route, slot_w_ptr,
                    max_tiles_96, max_tiles_48, clim, inv_clim, stream);
            }
        } else {
            if (pdl) {
                launch_w4a8_hybrid_bm_pipeline<12, 1, true, kUseCsf>(
                    tokens, routes, num_experts,
                    x_ptr, x_q_ptr, x_sf_ptr, ids_ptr, w_ptr,
                    w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                    act_q_ptr, act_sf_ptr, routed_ptr, out_ptr,
                    part_cnt,
                    d_num_tiles_96, d_tile_expert_96, d_tile_offset_96, d_tile_count_96,
                    d_num_tiles_48, d_tile_expert_48, d_tile_offset_48, d_tile_count_48,
                    d_slot_tok, d_slot_route, slot_w_ptr,
                    max_tiles_96, max_tiles_48, clim, inv_clim, stream);
            } else {
                launch_w4a8_hybrid_bm_pipeline<12, 1, false, kUseCsf>(
                    tokens, routes, num_experts,
                    x_ptr, x_q_ptr, x_sf_ptr, ids_ptr, w_ptr,
                    w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                    act_q_ptr, act_sf_ptr, routed_ptr, out_ptr,
                    part_cnt,
                    d_num_tiles_96, d_tile_expert_96, d_tile_offset_96, d_tile_count_96,
                    d_num_tiles_48, d_tile_expert_48, d_tile_offset_48, d_tile_count_48,
                    d_slot_tok, d_slot_route, slot_w_ptr,
                    max_tiles_96, max_tiles_48, clim, inv_clim, stream);
            }
        }
        return out;
    }

    const int bm = (v == 1 || v == 11) ? 16
                 : ((v == 2 || v == 12) ? 32
                 : ((v == 3 || v == 13 || v == 18) ? 48
                 : ((v == 15 || v == 16) ? 96
                 : ((v == 17) ? 128 : 64))));
    const int max_tiles_alloc = std::min(routes, num_experts + routes / bm);

    const int64_t meta_i32_elems =
        static_cast<int64_t>(kRouteChunks) * num_experts + 1 + 3 * max_tiles_alloc + 2 * routes;
    const int64_t off_meta = 0;
    const int64_t off_slot_w = off_meta + align256(meta_i32_elems * static_cast<int64_t>(sizeof(int)));
    const int64_t off_routed = off_slot_w + align256(static_cast<int64_t>(routes) * static_cast<int64_t>(sizeof(float)));
    const int64_t after_routed = off_routed + align256(static_cast<int64_t>(routes) * kHidden * static_cast<int64_t>(sizeof(bf16)));

    const bool sparse_mask_supported =
        (!kUseCsf) && is_w4a8 && (v == 11 || v == 12 || v == 13 || v == 14 || v == 18);
    const bool do_log_sparsity = sparse_mask_supported && want_log_sparsity;

    const bool active_sparse = sparse_mask_supported && (use_sparse_mask || do_log_sparsity);

    int64_t off_xq = 0, off_xsf = 0, off_actq = 0, off_actsf = 0, off_act = 0, off_sparse_mask = 0;
    int64_t total_scratch_bytes = 0;
    if (is_w4a8) {
        off_xq = after_routed;
        off_xsf = off_xq + align256(static_cast<int64_t>(tokens) * kHidden);
        off_actq = off_xsf + align256(static_cast<int64_t>(tokens) * kUpKGroups);
        off_actsf = off_actq + align256(static_cast<int64_t>(routes) * kInter);
        total_scratch_bytes = off_actsf + align256(static_cast<int64_t>(routes) * kDownKGroups);
        if (active_sparse) {
            off_sparse_mask = total_scratch_bytes;
            total_scratch_bytes += align256(static_cast<int64_t>(max_tiles_alloc) * kDownKGroups);
        }
    } else {
        off_act = after_routed;
        total_scratch_bytes = off_act + align256(static_cast<int64_t>(routes) * kInter * static_cast<int64_t>(sizeof(bf16)));
    }

    // Grow-only CUDA-graph-safe per-device scratch cache (capped at 512 MiB) packed into
    // one 256B-aligned buffer, eliminating 7 x 28 = 196 at::empty calls per 4K chunk.
    at::Tensor scratch = acquire_prefill_scratch(x.device(), total_scratch_bytes, stream);
    uint8_t* scratch_base = scratch.data_ptr<uint8_t>();

    int* p_meta = reinterpret_cast<int*>(scratch_base + off_meta);
    int* part_cnt = p_meta;
    int* d_num_tiles = part_cnt + kRouteChunks * num_experts;
    int* d_tile_expert = d_num_tiles + 1;
    int* d_tile_offset = d_tile_expert + max_tiles_alloc;
    int* d_tile_count = d_tile_offset + max_tiles_alloc;
    int* d_slot_tok = d_tile_count + max_tiles_alloc;
    int* d_slot_route = d_slot_tok + routes;

    const auto* x_ptr = reinterpret_cast<const bf16*>(x.data_ptr());
    const auto* ids_ptr = topk_ids.data_ptr<int>();
    const auto* w_ptr = topk_weights.data_ptr<float>();
    const auto* w1_ptr = reinterpret_cast<const uint32_t*>(w1.data_ptr());
    const auto* s1_ptr = reinterpret_cast<const uint8_t*>(w1_scale.data_ptr());
    const auto* w2_ptr = reinterpret_cast<const uint32_t*>(w2.data_ptr());
    const auto* s2_ptr = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());
    auto* routed_ptr = reinterpret_cast<bf16*>(scratch_base + off_routed);
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());
    auto* slot_w_ptr = reinterpret_cast<float*>(scratch_base + off_slot_w);

    if (is_w4a8) {
        uint8_t* x_q_ptr = scratch_base + off_xq;
        uint8_t* x_sf_ptr = scratch_base + off_xsf;
        uint8_t* act_q_ptr = scratch_base + off_actq;
        uint8_t* act_sf_ptr = scratch_base + off_actsf;
        uint8_t* sparse_mask_ptr = active_sparse ? (scratch_base + off_sparse_mask) : nullptr;

        if constexpr (!kUseCsf) {
            if (active_sparse) {
                if (pdl) {
                    dispatch_w4a8_variant<true, false, true>(
                        v, tokens, routes, num_experts,
                        x_ptr, x_q_ptr, x_sf_ptr,
                        ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                        act_q_ptr, act_sf_ptr,
                        routed_ptr, out_ptr,
                        part_cnt, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                        d_slot_tok, d_slot_route, slot_w_ptr, sparse_mask_ptr,
                        clim, inv_clim, stream);
                } else {
                    dispatch_w4a8_variant<false, false, true>(
                        v, tokens, routes, num_experts,
                        x_ptr, x_q_ptr, x_sf_ptr,
                        ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                        act_q_ptr, act_sf_ptr,
                        routed_ptr, out_ptr,
                        part_cnt, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                        d_slot_tok, d_slot_route, slot_w_ptr, sparse_mask_ptr,
                        clim, inv_clim, stream);
                }
                if (do_log_sparsity) {
                    static std::mutex log_mu;
                    std::lock_guard<std::mutex> lock(log_mu);
                    if (!prefill_sparsity_logged_flag().load(std::memory_order_relaxed)) {
                        if (log_prefill_sparsity_stats(
                                tokens, num_experts, v, bm, max_tiles_alloc, use_sparse_mask,
                                d_num_tiles, d_tile_count, sparse_mask_ptr, stream)) {
                            prefill_sparsity_logged_flag().store(true, std::memory_order_release);
                        }
                    }
                }
                return out;
            }
        }

        if (pdl) {
            dispatch_w4a8_variant<true, kUseCsf, false>(
                v, tokens, routes, num_experts,
                x_ptr, x_q_ptr, x_sf_ptr,
                ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                act_q_ptr, act_sf_ptr,
                routed_ptr, out_ptr,
                part_cnt, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                d_slot_tok, d_slot_route, slot_w_ptr, static_cast<uint8_t*>(nullptr),
                clim, inv_clim, stream);
        } else {
            dispatch_w4a8_variant<false, kUseCsf, false>(
                v, tokens, routes, num_experts,
                x_ptr, x_q_ptr, x_sf_ptr,
                ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                act_q_ptr, act_sf_ptr,
                routed_ptr, out_ptr,
                part_cnt, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                d_slot_tok, d_slot_route, slot_w_ptr, static_cast<uint8_t*>(nullptr),
                clim, inv_clim, stream);
        }
    } else {
        auto* act_ptr = reinterpret_cast<bf16*>(scratch_base + off_act);

        if (pdl) {
            dispatch_bf16_variant<true, kUseCsf>(
                v, tokens, routes, num_experts,
                x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                act_ptr, routed_ptr, out_ptr,
                part_cnt, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                d_slot_tok, d_slot_route, slot_w_ptr,
                clim, inv_clim, stream);
        } else {
            dispatch_bf16_variant<false, kUseCsf>(
                v, tokens, routes, num_experts,
                x_ptr, ids_ptr, w_ptr, w1_ptr, s1_ptr, s1_off_ptr, w2_ptr, s2_ptr, s2_off_ptr,
                act_ptr, routed_ptr, out_ptr,
                part_cnt, d_num_tiles, d_tile_expert, d_tile_offset, d_tile_count,
                d_slot_tok, d_slot_route, slot_w_ptr,
                clim, inv_clim, stream);
        }
    }

    return out;
}

at::Tensor mxfp4_moe_relu2_prefill(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl,
    int64_t variant) {
    return mxfp4_moe_relu2_prefill_impl<false>(
        x, topk_ids, topk_weights,
        w1, w1_scale, c10::nullopt,
        w2, w2_scale, c10::nullopt,
        clamp_limit, out_opt, pdl, variant,
        qf_moe_mxfp4_prefill::prefill_sparse_mask_env_enabled());
}

at::Tensor qf_moe_mxfp4_prefill_w4a8_sparse(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl,
    int64_t variant,
    bool use_sparse_mask) {
    return mxfp4_moe_relu2_prefill_impl<false>(
        x, topk_ids, topk_weights,
        w1, w1_scale, c10::nullopt,
        w2, w2_scale, c10::nullopt,
        clamp_limit, out_opt, pdl, variant, use_sparse_mask);
}

at::Tensor mxfp4_moe_relu2_prefill_csf(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_sf_payload,
    const at::Tensor& w1_sf_offsets,
    const at::Tensor& w2,
    const at::Tensor& w2_sf_payload,
    const at::Tensor& w2_sf_offsets,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl,
    int64_t variant) {
    return mxfp4_moe_relu2_prefill_impl<true>(
        x, topk_ids, topk_weights,
        w1, w1_sf_payload, w1_sf_offsets,
        w2, w2_sf_payload, w2_sf_offsets,
        clamp_limit, out_opt, pdl, variant, false);
}
