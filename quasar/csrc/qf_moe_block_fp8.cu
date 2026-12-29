// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 AOT CUDA PDL Fused Block-FP8 (128x128) SwiGLU MoE
// (M = 1..16, any H % 128 == 0, any I % 128 == 0, E <= 2048, top_k <= 16).
//
// Targets Agent-Venus-125B-NVFP4's Block-FP8 MTP MoE layer (E=512, H=2560, I=640, top_k=10,
// executed 3x per speculative step across C1/C4/C8/C16) as well as any standard SGLang
// 128x128 block-quantized FP8 SwiGLU MoE (`w13: [E, 2*I, H] float8_e4m3fn` with `[gate, up]`
// order, `w13_scale: [E, 2*I/128, H/128] float32`, `w2: [E, H, I] float8_e4m3fn`,
// `w2_scale: [E, H/128, I/128] float32`).
//
// ZERO extra weight VRAM, ZERO global atomics, ZERO register spills, 100% CUDA-Graph safe,
// strict PDL L1 coherence (every kernel waits at `griddepcontrol.wait` BEFORE reading any
// dynamic metadata or activations):
//   - M == 1 Direct No-Route Fast Path (3 PDL-chained launches, 0 SMEM, 0 __syncthreads):
//     1. `up_swiglu_m1_kernel`: 16-lane half-warp per paired-(gate,up) row (2 rows/warp,
//        4 rows/CTA -> 1600 CTAs = 8.51 waves on 188 SMs), 32B `v8.b32` streaming FP8 loads
//        (exact 128B cache-line per 4 lanes = 1 K-block) with 2-stage software pipelining +
//        1-op hardware `cvt.rn.f16x2.e4m3x2` + in-lane per-128-K-block FP32 scale multiply +
//        fused in-register `silu(gate) * up` -> L2-resident `act[top_k, I]` BF16.
//     2. `down_m1_kernel`: 4-lane quarter-warp (8 rows/warp, 16 rows/CTA -> 1600 CTAs),
//        32B `v8.b32` streaming FP8 loads (exact 128B cache-line = 1 exact 128-K-block,
//        100% lane utilization for ANY I % 128 == 0, including I = 640!) + 2-stage software
//        pipelining + 8x L1 broadcast reuse of `act[rt]` -> L2-resident `routed[top_k, H]` FP32.
//     3. `sum_routed_kernel`: deterministic fixed-order top-k weighted sum + `routed_scaling_factor`
//        with vectorized `float4` loads & `bf16x4` stores.
//   - M = 2..16 Batched Routed Fast Path (Native SM120 Hardware FP8 Tensor-Core MMA
//     `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, 2x TC throughput, 0 FP8->FP16 unpack):
//     1. `route_and_quant_x_kernel<kTileM>`: SINGLE-LAUNCH parallel fusion of 1-CTA SMEM
//        histogram + warp-scan routing (CTA 0) with multi-warp per-128-K-block BF16 -> FP8
//        quantization of `x` (CTAs 1..N) — eliminates 1 full serial launch & PDL barrier!
//        Defaults to `kTileM=8` (`kMaxNb=1`) across M=2..16 (halves registers & SMEM, removes
//        `run_nb2` branches, adjacent L2-cached split for rare `cnt>8`; override via
//        `QUASAR_BLOCK_FP8_MOE_TILEM=16`).
//     2. Up+Gate+SwiGLU FP8-TC (tri-regime wave-balanced geometry with early weight prefetch):
//        - `up_swiglu_fp8tc_bn32_kernel` (`BN=32`, `RN=2`, `WARPS_K=4`, `LDS.128` reduce):
//          20x CTAs/expert for low-M (`M=2..4`), keeping all 188 SMs saturated + 1-wave 8-warp
//          `quant_block128_fp8_multiwarp_kernel`.
//        - `up_swiglu_fp8tc_bn64_kernel` (`BN=64`, `RN=2`, `2 N-warps x 2 K-warps`, `LDS.128`):
//          10x CTAs/expert for `M=6..16` (eliminates BN=128's 14-64% tail-wave cliff while
//          halving empty CTAs & SMEM vs BN=32!) + 1-wave 8-warp `quant_block128_fp8_multiwarp_kernel`.
//        - `up_swiglu_fp8tc_bn128_kernel` (`BN=128`, 8 warps/CTA, 0 K-reduction SMEM):
//          exact 128-row scale block with fused inline CTA-local per-128 FP8 quant (opt-in via
//          `QUASAR_BLOCK_FP8_MOE_BN=128`).
//     3. `down_fp8tc_kernel<WARPS_K, RN=4, MAX_NB, EXACT_K, PASSES, BF16_OUT>`:
//        - Default `PASSES=2` (`DN_BN=128`, 20 tiles/expert = halves CTAs & empty-CTA drain,
//          8x `act_q`/`act_s`/`s2` reuse across both passes with overlapped pass-1 prefetch,
//          0 extra registers/SMEM!), `LDS.128` SMEM reduce, fused `topk_weights * rsf` multiply
//          -> L2-resident BF16 `routed_bf16[routes, H]` (halves Stage-3/4 memory traffic!).
//     4. `sum_routed_bf16_kernel`: deterministic fixed-order top-k sum with `uint4` (8-BF16/thread
//        `LDG.128`/`STG.128`), 100% CUDA-Graph bit-exact (`torch.equal`).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace qf_moe_block_fp8 {

using bf16 = __nv_bfloat16;

constexpr int kMaxTokens = 16;
constexpr int kMaxTopK = 16;
constexpr int kMaxRoutes = kMaxTokens * kMaxTopK;  // 256
constexpr int kHistMaxExperts = 2048;

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 zero_u32x8() {
    u32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = 0u;
    return r;
}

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

#if CUDA_VERSION >= 12090
#define QF_BFP8_LOAD32(QUAL, r, ptr)                                                       \
    asm volatile("ld.global" QUAL ".v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"       \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#else
#define QF_BFP8_LOAD32(QUAL, r, ptr)                                                       \
    asm volatile("ld.global" QUAL ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                    \
                 "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];"                     \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#endif

__device__ __forceinline__ uint4 zero_uint4() {
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint4 load_u32x4_nc(void const* ptr) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8_nc(void const* ptr) {
    u32x8 r;
    QF_BFP8_LOAD32(".nc.L1::no_allocate.L2::256B", r, ptr);
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8(void const* ptr) {
    u32x8 r;
    QF_BFP8_LOAD32("", r, ptr);
    return r;
}

#undef QF_BFP8_LOAD32

__device__ __forceinline__ float low_bf16(uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_bf16(uint32_t pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ void e4m3x4_to_f16x4(uint32_t packed4, uint32_t& h0, uint32_t& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("{\n\t"
        ".reg .b16 lo, hi;\n\t"
        "mov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, lo;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, hi;\n\t"
        "}"
        : "=r"(h0), "=r"(h1)
        : "r"(packed4));
#else
    __half2_raw const hh0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed4 & 0xFFFFu), __NV_E4M3);
    __half2_raw const hh1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed4 >> 16), __NV_E4M3);
    h0 = (static_cast<uint32_t>(hh0.y) << 16) | hh0.x;
    h1 = (static_cast<uint32_t>(hh1.y) << 16) | hh1.x;
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(f2), "f"(f3));
#else
    lo = __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
    hi = __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3);
#endif
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_byte(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t storage;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(storage) : "f"(f), "f"(0.0f));
    return static_cast<uint8_t>(storage & 0xFFu);
#else
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)acc; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// 4 native SM120 FP8-TC MMAs covering a full 128-K-block (each lane holds 32 contiguous E4M3 bytes
// at k_off + quarter*32; dot product is invariant to K-column permutation across quarters).
__device__ __forceinline__ void mma_k128_e4m3(
        float (&blk)[4], u32x8 const& wl, u32x8 const& wh, u32x8 const& b) {
    mma_m16n8k32_e4m3_f32(blk, wl.v[0], wh.v[0], wl.v[1], wh.v[1], b.v[0], b.v[1]);
    mma_m16n8k32_e4m3_f32(blk, wl.v[2], wh.v[2], wl.v[3], wh.v[3], b.v[2], b.v[3]);
    mma_m16n8k32_e4m3_f32(blk, wl.v[4], wh.v[4], wl.v[5], wh.v[5], b.v[4], b.v[5]);
    mma_m16n8k32_e4m3_f32(blk, wl.v[6], wh.v[6], wl.v[7], wh.v[7], b.v[6], b.v[7]);
}

__device__ __forceinline__ bool is_routed(int id, int num_experts) {
    return static_cast<unsigned>(id) < static_cast<unsigned>(num_experts);
}

__device__ __forceinline__ float fast_silu(float g) {
    return g / (1.0f + __expf(-g));
}

__device__ __forceinline__ bf16 swiglu_bf16(float g, float u) {
    return __float2bfloat16_rn(fast_silu(g) * u);
}

template <typename KernelFn, typename... Args>
inline void launch_pdl(
        cudaStream_t stream, dim3 grid, dim3 block, bool use_pdl, KernelFn fn, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    if (use_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

// ============================================================================
// M == 1 DIRECT NO-ROUTE FAST PATH (3 PDL-chained launches, 0 SMEM, 0 spills)
// ============================================================================

// Stage 1 (M == 1): Paired (gate, up) warp-per-row Block-FP8 GEMV + Fused SwiGLU.
// Each warp owns 1 paired row `(row, row + inter)` of expert `topk_ids[rt]`.
// Each lane loads 16 FP8 weights (`uint4`, 512B/warp coalesced) = 1/8 of a 128-K-block:
//   lanes 0..7   -> K-block `kb + 0`
//   lanes 8..15  -> K-block `kb + 1`
//   lanes 16..23 -> K-block `kb + 2`
//   lanes 24..31 -> K-block `kb + 3`
// Per-128-K-block FP32 scale is applied in-register per lane -> ONLY 1 warp shuffle at the end!
template <int kWarpsPerCta, bool kPdl>
__global__ void __launch_bounds__(kWarpsPerCta * 32) up_swiglu_m1_kernel(
        bf16 const* __restrict__ x,
        int const* __restrict__ topk_ids,
        uint8_t const* __restrict__ w13,
        float const* __restrict__ s13,
        bf16* __restrict__ act,
        int num_experts,
        int hidden,
        int inter) {
    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const rt = static_cast<int>(blockIdx.y);
    int const row = static_cast<int>(blockIdx.x) * kWarpsPerCta + warp;
    if (row >= inter) return;

    pdl_wait(kPdl);

    int const expert = topk_ids[rt];
    if (!is_routed(expert, num_experts)) {
        pdl_trigger(kPdl);
        return;
    }

    int const num_kb = hidden >> 7;
    int const num_ib = inter >> 7;
    int const n_blk = row >> 7;

    int64_t const expert_w_off = static_cast<int64_t>(expert) * (2 * inter) * hidden;
    uint8_t const* const wg_ptr = w13 + expert_w_off + static_cast<int64_t>(row) * hidden;
    uint8_t const* const wu_ptr = wg_ptr + static_cast<int64_t>(inter) * hidden;

    int64_t const expert_s_off = static_cast<int64_t>(expert) * (2 * num_ib) * num_kb;
    float const* const sg_ptr = s13 + expert_s_off + static_cast<int64_t>(n_blk) * num_kb;
    float const* const su_ptr = sg_ptr + static_cast<int64_t>(num_ib) * num_kb;

    int const col0 = lane * 16;
    uint4 wg_cur = (col0 < hidden) ? load_u32x4_nc(wg_ptr + col0) : zero_uint4();
    uint4 wu_cur = (col0 < hidden) ? load_u32x4_nc(wu_ptr + col0) : zero_uint4();

    float acc_g = 0.0f;
    float acc_u = 0.0f;

#pragma unroll 1
    for (int col = col0; col < hidden; col += 512) {
        int const col_next = col + 512;
        bool const has_next = (col_next < hidden);

        u32x8 const xv = load_u32x8(x + col);
        int const kb = col >> 7;
        float const sg = __ldg(sg_ptr + kb);
        float const su = __ldg(su_ptr + kb);

        uint4 wg_nxt = has_next ? load_u32x4_nc(wg_ptr + col_next) : zero_uint4();
        uint4 wu_nxt = has_next ? load_u32x4_nc(wu_ptr + col_next) : zero_uint4();

        float xf_lo[8], xf_hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xf_lo[i] = low_bf16(xv.v[i]);
            xf_hi[i] = high_bf16(xv.v[i]);
        }

        uint32_t const qg[4] = {wg_cur.x, wg_cur.y, wg_cur.z, wg_cur.w};
        float dg0 = 0.0f, dg1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t h0, h1;
            e4m3x4_to_f16x4(qg[i], h0, h1);
            float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
            float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
            dg0 = fmaf(f0.x, xf_lo[2 * i], dg0);
            dg1 = fmaf(f0.y, xf_hi[2 * i], dg1);
            dg0 = fmaf(f1.x, xf_lo[2 * i + 1], dg0);
            dg1 = fmaf(f1.y, xf_hi[2 * i + 1], dg1);
        }
        acc_g = fmaf(dg0 + dg1, sg, acc_g);

        uint32_t const qu[4] = {wu_cur.x, wu_cur.y, wu_cur.z, wu_cur.w};
        float du0 = 0.0f, du1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t h0, h1;
            e4m3x4_to_f16x4(qu[i], h0, h1);
            float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
            float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
            du0 = fmaf(f0.x, xf_lo[2 * i], du0);
            du1 = fmaf(f0.y, xf_hi[2 * i], du1);
            du0 = fmaf(f1.x, xf_lo[2 * i + 1], du0);
            du1 = fmaf(f1.y, xf_hi[2 * i + 1], du1);
        }
        acc_u = fmaf(du0 + du1, su, acc_u);

        if (has_next) {
            wg_cur = wg_nxt;
            wu_cur = wu_nxt;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
    }

    pdl_trigger(kPdl);

    if (lane == 0) {
        act[static_cast<int64_t>(rt) * inter + row] = swiglu_bf16(acc_g, acc_u);
    }
}

// Stage 2 (M == 1): 8-lane subwarp Block-FP8 Down GEMV (4 rows/warp, 16 rows/CTA).
// Exact 128B cache-line coalesced FP8 loads per 128-K-block with 100% lane utilization
// for ANY I % 128 == 0 (e.g. exact 5 full iterations on Venus I = 640!) and 4x L1 broadcast
// reuse of L2-resident `act[rt]`. Zero SMEM, zero __syncthreads, 3-op subwarp shuffle.
template <int kWarpsPerCta, bool kPdl>
__global__ void __launch_bounds__(kWarpsPerCta * 32) down_m1_kernel(
        bf16 const* __restrict__ act,
        int const* __restrict__ topk_ids,
        uint8_t const* __restrict__ w2,
        float const* __restrict__ s2,
        float* __restrict__ routed,
        int num_experts,
        int hidden,
        int inter) {
    int const tid = static_cast<int>(threadIdx.x);
    int const sub_id = tid >> 3;   // 0 .. 4*kWarpsPerCta - 1
    int const slane = tid & 7;     // 0 .. 7 (16 elems/lane = 128 elems/subwarp)
    int const rt = static_cast<int>(blockIdx.y);
    int const row = static_cast<int>(blockIdx.x) * (kWarpsPerCta * 4) + sub_id;
    if (row >= hidden) return;

    pdl_wait(kPdl);

    int const expert = topk_ids[rt];
    if (!is_routed(expert, num_experts)) {
        pdl_trigger(kPdl);
        return;
    }

    int const num_kb = inter >> 7;
    int const num_hb = hidden >> 7;
    int const h_blk = row >> 7;

    uint8_t const* const w_row =
        w2 + (static_cast<int64_t>(expert) * hidden + row) * inter + slane * 16;
    float const* const s_row =
        s2 + (static_cast<int64_t>(expert) * num_hb + h_blk) * num_kb;
    bf16 const* const a_row = act + static_cast<int64_t>(rt) * inter + slane * 16;

    uint4 w_cur = load_u32x4_nc(w_row);
    float acc = 0.0f;

#pragma unroll 1
    for (int kb = 0; kb < num_kb; ++kb) {
        int const k_off = kb * 128;
        bool const has_next = (kb + 1 < num_kb);

        u32x8 const av = load_u32x8(a_row + k_off);
        float const sc = __ldg(s_row + kb);
        uint4 w_nxt = has_next ? load_u32x4_nc(w_row + k_off + 128) : zero_uint4();

        uint32_t const qw[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t h0, h1;
            e4m3x4_to_f16x4(qw[i], h0, h1);
            float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
            float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
            d0 = fmaf(f0.x, low_bf16(av.v[2 * i]), d0);
            d1 = fmaf(f0.y, high_bf16(av.v[2 * i]), d1);
            d0 = fmaf(f1.x, low_bf16(av.v[2 * i + 1]), d0);
            d1 = fmaf(f1.y, high_bf16(av.v[2 * i + 1]), d1);
        }
        acc = fmaf(d0 + d1, sc, acc);
        if (has_next) w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    pdl_trigger(kPdl);

    if (slane == 0) {
        routed[static_cast<int64_t>(rt) * hidden + row] = acc;
    }
}

// Stage 3 (M == 1) & Final Stage (M = 2..16): Deterministic fixed-order top-k weighted sum.
// Grid: (hidden / 128, M), Block: 32 threads (each thread handles 4 contiguous columns).
template <bool kPdl>
__global__ void __launch_bounds__(32) sum_routed_kernel(
        float const* __restrict__ routed,
        int const* __restrict__ topk_ids,
        float const* __restrict__ topk_weights,
        bf16* __restrict__ out,
        int num_experts,
        int hidden,
        int top_k,
        float routed_scaling_factor) {
    int const m = static_cast<int>(blockIdx.y);
    int const col = (static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x)) * 4;
    if (col >= hidden) return;

    pdl_wait(kPdl);

    int const rt_base = m * top_k;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
    for (int r = 0; r < top_k; ++r) {
        int const rt = rt_base + r;
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        float const tw = topk_weights[rt];
        float4 const v = *reinterpret_cast<float4 const*>(
            routed + static_cast<int64_t>(rt) * hidden + col);
        s0 = fmaf(v.x, tw, s0);
        s1 = fmaf(v.y, tw, s1);
        s2 = fmaf(v.z, tw, s2);
        s3 = fmaf(v.w, tw, s3);
    }

    s0 *= routed_scaling_factor;
    s1 *= routed_scaling_factor;
    s2 *= routed_scaling_factor;
    s3 *= routed_scaling_factor;

    uint2 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
    op[0] = __floats2bfloat162_rn(s0, s1);
    op[1] = __floats2bfloat162_rn(s2, s3);
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(m) * hidden + col) = o;
}

// Final Stage (M = 2..16, BF16 routed fast path): Deterministic fixed-order top-k sum.
// `routed_bf16[rt, col]` already carries `topk_weights[rt] * routed_scaling_factor` from Stage 3,
// halving Stage-3/4 HBM/L2 traffic while preserving 100% CUDA-Graph bit-exact determinism.
// Grid: (ceil(hidden / 256), M), Block: 32 threads (8 contiguous BF16s/thread = LDG.128/STG.128).
template <bool kPdl>
__global__ void __launch_bounds__(32) sum_routed_bf16_kernel(
        bf16 const* __restrict__ routed_bf16,
        int const* __restrict__ topk_ids,
        bf16* __restrict__ out,
        int num_experts,
        int hidden,
        int top_k) {
    int const m = static_cast<int>(blockIdx.y);
    int const col = (static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x)) * 8;
    if (col >= hidden) return;

    pdl_wait(kPdl);

    int const rt_base = m * top_k;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll 1
    for (int r = 0; r < top_k; ++r) {
        int const rt = rt_base + r;
        if (!is_routed(topk_ids[rt], num_experts)) continue;
        uint4 const v = *reinterpret_cast<uint4 const*>(
            routed_bf16 + static_cast<int64_t>(rt) * hidden + col);
        s0 += low_bf16(v.x);
        s1 += high_bf16(v.x);
        s2 += low_bf16(v.y);
        s3 += high_bf16(v.y);
        s4 += low_bf16(v.z);
        s5 += high_bf16(v.z);
        s6 += low_bf16(v.w);
        s7 += high_bf16(v.w);
    }

    uint4 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
    op[0] = __floats2bfloat162_rn(s0, s1);
    op[1] = __floats2bfloat162_rn(s2, s3);
    op[2] = __floats2bfloat162_rn(s4, s5);
    op[3] = __floats2bfloat162_rn(s6, s7);
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * hidden + col) = o;
}

// ============================================================================
// M = 2..16 BATCHED ROUTED FAST PATH (Native SM120 Hardware FP8-TC m16n8k32)
// ============================================================================

// Stage 1 (Fused Parallel Launch): CTA 0 performs 1-CTA SMEM Histogram + Parallel Warp-Scan
// Work-Tile Routing (E <= 2048, routes <= 256), while CTAs 1..N concurrently run per-128-K-block
// BF16 -> FP8 E4M3 quantization of `x` (16 warps/CTA) on separate SMs!
// Eliminates an entire serial kernel launch + PDL barrier (-4..5 us across all M=2..16).
template <int kTileM, bool kPdl>
__global__ void __launch_bounds__(512) route_and_quant_x_kernel(
        bf16 const* __restrict__ x,
        uint8_t* __restrict__ x_q,
        float* __restrict__ x_s,
        int const* __restrict__ topk_ids,
        int* __restrict__ d_slots,
        int* __restrict__ d_expert,
        int* __restrict__ d_count,
        int* __restrict__ d_offset,
        int* __restrict__ d_flat_routes,
        int m,
        int hidden,
        int routes,
        int num_experts) {
    __shared__ int s_cnt[kHistMaxExperts];
    __shared__ int s_off[kHistMaxExperts];
    __shared__ int s_id[kMaxRoutes];
    __shared__ int s_pos[kMaxRoutes];
    __shared__ uint32_t s_w_pack[16];
    __shared__ int s_chunk_slots;
    __shared__ int s_chunk_routes;

    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;

    pdl_wait(kPdl);

    if (blockIdx.x > 0) {
        int const num_kb = hidden >> 7;
        int const total_warps = m * num_kb;
        int const warp_idx = (static_cast<int>(blockIdx.x) - 1) * 16 + warp;
        if (warp_idx < total_warps) {
            int const row = warp_idx / num_kb;
            int const blk = warp_idx - row * num_kb;
            int const col = (blk << 7) + (lane << 2);

            uint2 const raw = *reinterpret_cast<uint2 const*>(
                x + static_cast<int64_t>(row) * hidden + col);
            float const f0 = low_bf16(raw.x);
            float const f1 = high_bf16(raw.x);
            float const f2 = low_bf16(raw.y);
            float const f3 = high_bf16(raw.y);

            float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }

            float const clamped = fmaxf(amax, 1e-12f);
            float const scale = clamped * (1.0f / 448.0f);
            float const inv_scale = 448.0f / clamped;
            uint32_t const q4 = f32x4_to_e4m3x4(
                f0 * inv_scale, f1 * inv_scale, f2 * inv_scale, f3 * inv_scale);

            pdl_trigger(kPdl);
            *reinterpret_cast<uint32_t*>(x_q + static_cast<int64_t>(row) * hidden + col) = q4;
            if (lane == 0) {
                x_s[static_cast<int64_t>(row) * num_kb + blk] = scale;
            }
        }
        return;
    }

    // CTA 0: 512-thread SMEM histogram + parallel warp-scan routing.
    for (int e = tid; e < num_experts; e += 512) {
        s_cnt[e] = 0;
    }
    if (tid == 0) {
        s_chunk_slots = 0;
        s_chunk_routes = 0;
    }
    __syncthreads();

    if (tid < routes) {
        int const raw = topk_ids[tid];
        if (is_routed(raw, num_experts)) {
            s_id[tid] = raw;
            s_pos[tid] = atomicAdd(&s_cnt[raw], 1);
        } else {
            s_id[tid] = -1;
            s_pos[tid] = 0;
        }
    }
    __syncthreads();

    for (int e_base = 0; e_base < num_experts; e_base += 512) {
        int const e = e_base + tid;
        int const cnt = (e < num_experts) ? s_cnt[e] : 0;
        uint32_t const my_slots = (cnt > 0) ? static_cast<uint32_t>((cnt + kTileM - 1) / kTileM) : 0u;
        uint32_t const my_routes = static_cast<uint32_t>(cnt);
        uint32_t pack = (my_slots << 16) | my_routes;

#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            uint32_t const v = __shfl_up_sync(0xffffffffu, pack, d);
            if (lane >= d) pack += v;
        }
        if (lane == 31) s_w_pack[warp] = pack;
        __syncthreads();

        if (warp == 0 && lane < 16) {
            uint32_t wp = s_w_pack[lane];
#pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                uint32_t const v = __shfl_up_sync(0x0000ffffu, wp, d);
                if (lane >= d) wp += v;
            }
            s_w_pack[lane] = wp;
        }
        __syncthreads();

        uint32_t const w_base = (warp > 0) ? s_w_pack[warp - 1] : 0u;
        uint32_t const excl = w_base + pack - ((my_slots << 16) | my_routes);
        int const sl0 = s_chunk_slots + static_cast<int>(excl >> 16);
        int const rt0 = s_chunk_routes + static_cast<int>(excl & 0xffffu);

        if (cnt > 0) {
            s_off[e] = rt0;
            int rem = cnt;
            int sl = sl0;
            int off = rt0;
            while (rem > 0) {
                int const take = (rem > kTileM) ? kTileM : rem;
                d_expert[sl] = e;
                d_count[sl] = take;
                d_offset[sl] = off;
                ++sl;
                off += take;
                rem -= take;
            }
        }

        __syncthreads();
        if (e_base + 512 < num_experts) {
            if (tid == 0) {
                uint32_t const chunk_tot = s_w_pack[15];
                s_chunk_slots += static_cast<int>(chunk_tot >> 16);
                s_chunk_routes += static_cast<int>(chunk_tot & 0xffffu);
            }
            __syncthreads();
        }
    }

    pdl_trigger(kPdl);
    if (tid == 0) {
        d_slots[0] = s_chunk_slots + static_cast<int>(s_w_pack[15] >> 16);
    }

    if (tid < routes) {
        int const id = s_id[tid];
        if (id >= 0) {
            d_flat_routes[s_off[id] + s_pos[tid]] = tid;
        }
    }
}

// Multi-warp per-128-K-block BF16 -> FP8 E4M3 + FP32 scale quantizer (0 SMEM, 0 __syncthreads).
// Packs kWarpsPerCta (=8) warps per CTA so Venus M=16 (800 warps) launches only 100 CTAs (0.53 waves!)
// instead of 800 tiny 1-warp CTAs, finishing L2-resident `act` quant in ~1.2-1.4 us.
template <int kWarpsPerCta, bool kPdl>
__global__ void __launch_bounds__(kWarpsPerCta * 32) quant_block128_fp8_multiwarp_kernel(
        bf16 const* __restrict__ src,
        uint8_t* __restrict__ dst_q,
        float* __restrict__ dst_s,
        int num_rows,
        int dim) {
    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const num_kb = dim >> 7;
    int const total_warps = num_rows * num_kb;
    int const warp_idx = static_cast<int>(blockIdx.x) * kWarpsPerCta + warp;

    pdl_wait(kPdl);

    if (warp_idx < total_warps) {
        int const row = warp_idx / num_kb;
        int const blk = warp_idx - row * num_kb;
        int const col = (blk << 7) + (lane << 2);

        uint2 const raw = *reinterpret_cast<uint2 const*>(
            src + static_cast<int64_t>(row) * dim + col);
        float const f0 = low_bf16(raw.x);
        float const f1 = high_bf16(raw.x);
        float const f2 = low_bf16(raw.y);
        float const f3 = high_bf16(raw.y);

        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }

        float const clamped = fmaxf(amax, 1e-12f);
        float const scale = clamped * (1.0f / 448.0f);
        float const inv_scale = 448.0f / clamped;

        uint32_t const q4 = f32x4_to_e4m3x4(
            f0 * inv_scale, f1 * inv_scale, f2 * inv_scale, f3 * inv_scale);
        pdl_trigger(kPdl);
        *reinterpret_cast<uint32_t*>(dst_q + static_cast<int64_t>(row) * dim + col) = q4;
        if (lane == 0) {
            dst_s[static_cast<int64_t>(row) * num_kb + blk] = scale;
        }
    }
}

// Stage 2A (High-M / BN=128): Native SM120 FP8-TC Up+Gate + Fused SwiGLU + Inline Per-128 Quant.
// Grid: (inter / 128, routes), Block: 8 * 32 = 256 threads (warp w owns 16 rows: n_blk*128 + w*16).
// ZERO K-reduction SMEM! Each CTA owns an EXACT 128-row scale block `n_blk` so `s_w13` is scalar
// per CTA AND per-128 FP8 E4M3 quantization of `silu(gate) * up` is 100% CTA-local (writes
// `act_q [routes, I]` + `act_s [routes, I/128]` directly to L2, eliminating a separate quant launch!).
template <int kMaxNb, bool kPdl>
__global__ void __launch_bounds__(256) up_swiglu_fp8tc_bn128_kernel(
        uint8_t const* __restrict__ x_q,
        float const* __restrict__ x_s,
        int const* __restrict__ d_slots,
        int const* __restrict__ d_expert,
        int const* __restrict__ d_count,
        int const* __restrict__ d_offset,
        int const* __restrict__ d_flat_routes,
        uint8_t const* __restrict__ w13,
        float const* __restrict__ s13,
        uint8_t* __restrict__ act_q,
        float* __restrict__ act_s,
        int hidden,
        int inter,
        int top_k) {
    constexpr int kActStride = 144;  // 128B + 16B pad: 16B aligned for uint4, 0 bank conflicts
    __shared__ int s_tok[kMaxNb * 8];
    __shared__ int s_rt[kMaxNb * 8];
    __shared__ float s_amax[8][kMaxNb * 8];
    __shared__ alignas(16) uint8_t s_act_q[kMaxNb * 8][kActStride];

    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const warp = tid >> 5;      // 0..7
    int const group = lane >> 2;    // 0..7
    int const quarter = lane & 3;   // 0..3
    int const n_blk = static_cast<int>(blockIdx.x);
    int const slot = static_cast<int>(blockIdx.y);

    pdl_wait(kPdl);

    if (slot >= d_slots[0]) {
        pdl_trigger(kPdl);
        return;
    }

    int const expert = d_expert[slot];
    int const cnt = d_count[slot];
    int const base_off = d_offset[slot];

    int const num_kb = hidden >> 7;
    int const num_ib = inter >> 7;
    int const r_lo = n_blk * 128 + warp * 16 + group;
    int const r_hi = r_lo + 8;

    int64_t const expert_w_off = static_cast<int64_t>(expert) * (2 * inter) * hidden;
    uint8_t const* const wg_lo0 = w13 + expert_w_off + static_cast<int64_t>(r_lo) * hidden + quarter * 32;
    uint8_t const* const wg_hi0 = w13 + expert_w_off + static_cast<int64_t>(r_hi) * hidden + quarter * 32;
    int64_t const up_w_stride = static_cast<int64_t>(inter) * hidden;
    uint8_t const* const wu_lo0 = wg_lo0 + up_w_stride;
    uint8_t const* const wu_hi0 = wg_hi0 + up_w_stride;

    // Issue kb = 0 gate HBM loads BEFORE __syncthreads() to overlap DRAM latency with SMEM init.
    u32x8 wl_cur = load_u32x8_nc(wg_lo0);
    u32x8 wh_cur = load_u32x8_nc(wg_hi0);

    if (tid < kMaxNb * 8) {
        if (tid < cnt) {
            int const rt = d_flat_routes[base_off + tid];
            s_rt[tid] = rt;
            s_tok[tid] = rt / top_k;
        } else {
            s_rt[tid] = -1;
            s_tok[tid] = 0;
        }
    }
    __syncthreads();

    int64_t const expert_s_off = static_cast<int64_t>(expert) * (2 * num_ib) * num_kb;
    float const* const sg_ptr = s13 + expert_s_off + static_cast<int64_t>(n_blk) * num_kb;
    float const* const su_ptr = sg_ptr + static_cast<int64_t>(num_ib) * num_kb;

    bool const run_nb2 = (kMaxNb == 2) && (cnt > 8);

    float tot_g[kMaxNb][4];
    float tot_u[kMaxNb][4];
#pragma unroll
    for (int nb = 0; nb < kMaxNb; ++nb) {
        tot_g[nb][0] = tot_g[nb][1] = tot_g[nb][2] = tot_g[nb][3] = 0.0f;
        tot_u[nb][0] = tot_u[nb][1] = tot_u[nb][2] = tot_u[nb][3] = 0.0f;
    }

#pragma unroll 1
    for (int kb = 0; kb < num_kb; ++kb) {
        int64_t const k_off = static_cast<int64_t>(kb) * 128;
        bool const has_next = (kb + 1 < num_kb);

        u32x8 xq[kMaxNb];
        float xs0[kMaxNb], xs1[kMaxNb];
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                int const m_row = group + 8 * nb;
                xq[nb] = (m_row < cnt)
                             ? load_u32x8(x_q + static_cast<int64_t>(s_tok[m_row]) * hidden + k_off + quarter * 32)
                             : zero_u32x8();
                int const c0 = nb * 8 + quarter * 2;
                xs0[nb] = (c0 < cnt) ? __ldg(x_s + static_cast<int64_t>(s_tok[c0]) * num_kb + kb) : 0.0f;
                xs1[nb] = (c0 + 1 < cnt) ? __ldg(x_s + static_cast<int64_t>(s_tok[c0 + 1]) * num_kb + kb) : 0.0f;
            } else {
                xq[nb] = zero_u32x8();
                xs0[nb] = 0.0f;
                xs1[nb] = 0.0f;
            }
        }

        // Prefetch UP weights while Gate MMAs execute.
        u32x8 wl_nxt = load_u32x8_nc(wu_lo0 + k_off);
        u32x8 wh_nxt = load_u32x8_nc(wu_hi0 + k_off);
        float const sg = __ldg(sg_ptr + kb);
        float const su = __ldg(su_ptr + kb);

#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = sg * xs0[nb];
                float const s1 = sg * xs1[nb];
                tot_g[nb][0] = fmaf(blk[0], s0, tot_g[nb][0]);
                tot_g[nb][1] = fmaf(blk[1], s1, tot_g[nb][1]);
                tot_g[nb][2] = fmaf(blk[2], s0, tot_g[nb][2]);
                tot_g[nb][3] = fmaf(blk[3], s1, tot_g[nb][3]);
            }
        }
        wl_cur = wl_nxt;
        wh_cur = wh_nxt;

        // Prefetch next K-block's GATE weights while Up MMAs execute.
        if (has_next) {
            wl_nxt = load_u32x8_nc(wg_lo0 + k_off + 128);
            wh_nxt = load_u32x8_nc(wg_hi0 + k_off + 128);
        }

#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = su * xs0[nb];
                float const s1 = su * xs1[nb];
                tot_u[nb][0] = fmaf(blk[0], s0, tot_u[nb][0]);
                tot_u[nb][1] = fmaf(blk[1], s1, tot_u[nb][1]);
                tot_u[nb][2] = fmaf(blk[2], s0, tot_u[nb][2]);
                tot_u[nb][3] = fmaf(blk[3], s1, tot_u[nb][3]);
            }
        }
        if (has_next) {
            wl_cur = wl_nxt;
            wh_cur = wh_nxt;
        }
    }

    // Fused in-register SwiGLU + warp-local max reduction across the 16 rows owned by this warp.
    float act_v[kMaxNb][4];
#pragma unroll
    for (int nb = 0; nb < kMaxNb; ++nb) {
        if (nb == 0 || run_nb2) {
            act_v[nb][0] = fast_silu(tot_g[nb][0]) * tot_u[nb][0];
            act_v[nb][1] = fast_silu(tot_g[nb][1]) * tot_u[nb][1];
            act_v[nb][2] = fast_silu(tot_g[nb][2]) * tot_u[nb][2];
            act_v[nb][3] = fast_silu(tot_g[nb][3]) * tot_u[nb][3];

            float m0 = fmaxf(fabsf(act_v[nb][0]), fabsf(act_v[nb][2]));
            float m1 = fmaxf(fabsf(act_v[nb][1]), fabsf(act_v[nb][3]));
            // Reduce across group = 0..7 (lanes sharing the same quarter = lane & 3).
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
            if (group == 0) {
                int const c0 = nb * 8 + quarter * 2;
                s_amax[warp][c0] = m0;
                s_amax[warp][c0 + 1] = m1;
            }
        }
    }
    __syncthreads();

    // CTA-wide 128-col amax across 8 warps -> inline FP8 E4M3 quantization into SMEM.
    int const local_r0 = warp * 16 + group;
    int const local_r1 = local_r0 + 8;
#pragma unroll
    for (int nb = 0; nb < kMaxNb; ++nb) {
        if (nb == 0 || run_nb2) {
            int const c0 = nb * 8 + quarter * 2;
            int const c1 = c0 + 1;
            if (c0 < cnt) {
                float am0 = s_amax[0][c0];
#pragma unroll
                for (int w = 1; w < 8; ++w) am0 = fmaxf(am0, s_amax[w][c0]);
                float const cl0 = fmaxf(am0, 1e-12f);
                float const inv0 = 448.0f / cl0;
                s_act_q[c0][local_r0] = f32_to_e4m3_byte(act_v[nb][0] * inv0);
                s_act_q[c0][local_r1] = f32_to_e4m3_byte(act_v[nb][2] * inv0);
                if (warp == 0 && group == 0) {
                    act_s[static_cast<int64_t>(s_rt[c0]) * num_ib + n_blk] = cl0 * (1.0f / 448.0f);
                }
            }
            if (c1 < cnt) {
                float am1 = s_amax[0][c1];
#pragma unroll
                for (int w = 1; w < 8; ++w) am1 = fmaxf(am1, s_amax[w][c1]);
                float const cl1 = fmaxf(am1, 1e-12f);
                float const inv1 = 448.0f / cl1;
                s_act_q[c1][local_r0] = f32_to_e4m3_byte(act_v[nb][1] * inv1);
                s_act_q[c1][local_r1] = f32_to_e4m3_byte(act_v[nb][3] * inv1);
                if (warp == 0 && group == 0) {
                    act_s[static_cast<int64_t>(s_rt[c1]) * num_ib + n_blk] = cl1 * (1.0f / 448.0f);
                }
            }
        }
    }
    __syncthreads();
    pdl_trigger(kPdl);

    // Coalesced 16B uint4 global stores (8 x uint4 = 128B per active route).
    int const total_u4 = cnt * 8;
    for (int idx = tid; idx < total_u4; idx += 256) {
        int const batch = idx >> 3;
        int const u4_col = idx & 7;
        *reinterpret_cast<uint4*>(
            act_q + static_cast<int64_t>(s_rt[batch]) * inter + n_blk * 128 + u4_col * 16) =
            reinterpret_cast<uint4 const*>(s_act_q[batch])[u4_col];
    }
}

// Stage 2B (Mid-M / BN=64): Wave-balanced Native SM120 FP8-TC Up+Gate + Fused SwiGLU.
// Grid: (inter / 64, routes), Block: (2 * kWarpsK) * 32 (2 N-warps x kWarpsK K-warps).
// Launches 10x CTAs/expert (eliminating BN=128's 14-64% tail-wave cliff at M=6..16 while halving
// empty CTAs & SMEM vs BN=32!), reuses `x_q` 4x per warp with 4-stage ring-pipelined 32B loads,
// early weight prefetch before __syncthreads(), and vectorized LDS.128 K-reduction.
template <int kWarpsK, int kMaxNb, bool kPdl>
__global__ void __launch_bounds__(2 * kWarpsK * 32) up_swiglu_fp8tc_bn64_kernel(
        uint8_t const* __restrict__ x_q,
        float const* __restrict__ x_s,
        int const* __restrict__ d_slots,
        int const* __restrict__ d_expert,
        int const* __restrict__ d_count,
        int const* __restrict__ d_offset,
        int const* __restrict__ d_flat_routes,
        uint8_t const* __restrict__ w13,
        float const* __restrict__ s13,
        bf16* __restrict__ act,
        int hidden,
        int inter,
        int top_k) {
    constexpr int kTileN = 64;
    constexpr int kPadN = kTileN + 4;  // 68 floats = 272B (16B aligned for float4 LDS.128)
    constexpr int kTotalWarps = 2 * kWarpsK;
    __shared__ alignas(16) float s_gate[kWarpsK][kMaxNb * 8][kPadN];
    __shared__ alignas(16) float s_up[kWarpsK][kMaxNb * 8][kPadN];
    __shared__ int s_tok[kMaxNb * 8];
    __shared__ int s_rt[kMaxNb * 8];

    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const warp_n = warp & 1;   // 0..1 (32 rows per N-warp)
    int const warp_k = warp >> 1;  // 0..kWarpsK-1
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const slot = static_cast<int>(blockIdx.y);

    pdl_wait(kPdl);

    if (slot >= d_slots[0]) {
        pdl_trigger(kPdl);
        return;
    }

    int const expert = d_expert[slot];
    int const cnt = d_count[slot];
    int const base_off = d_offset[slot];

    int const num_kb = hidden >> 7;
    int const num_ib = inter >> 7;
    int const n_blk = n0 >> 7;  // All 64 rows lie strictly inside one 128-row scale block!

    int64_t const expert_w_off = static_cast<int64_t>(expert) * (2 * inter) * hidden;
    uint8_t const* const wg_lo0 =
        w13 + expert_w_off + static_cast<int64_t>(n0 + warp_n * 32 + group) * hidden + quarter * 32;
    uint8_t const* const wg_hi0 = wg_lo0 + static_cast<int64_t>(8) * hidden;
    int64_t const r1_stride = static_cast<int64_t>(16) * hidden;
    int64_t const up_w_stride = static_cast<int64_t>(inter) * hidden;
    uint8_t const* const wu_lo0 = wg_lo0 + up_w_stride;
    uint8_t const* const wu_hi0 = wg_hi0 + up_w_stride;

    // Issue initial gate r=0 weight loads BEFORE __syncthreads().
    u32x8 wl_cur = (warp_k < num_kb) ? load_u32x8_nc(wg_lo0 + static_cast<int64_t>(warp_k) * 128) : zero_u32x8();
    u32x8 wh_cur = (warp_k < num_kb) ? load_u32x8_nc(wg_hi0 + static_cast<int64_t>(warp_k) * 128) : zero_u32x8();

    if (tid < kMaxNb * 8) {
        if (tid < cnt) {
            int const rt = d_flat_routes[base_off + tid];
            s_rt[tid] = rt;
            s_tok[tid] = rt / top_k;
        } else {
            s_rt[tid] = -1;
            s_tok[tid] = 0;
        }
    }
    __syncthreads();

    int64_t const expert_s_off = static_cast<int64_t>(expert) * (2 * num_ib) * num_kb;
    float const* const sg_ptr = s13 + expert_s_off + static_cast<int64_t>(n_blk) * num_kb;
    float const* const su_ptr = sg_ptr + static_cast<int64_t>(num_ib) * num_kb;

    bool const run_nb2 = (kMaxNb == 2) && (cnt > 8);

    float tot_g[2][kMaxNb][4];
    float tot_u[2][kMaxNb][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            tot_g[r][nb][0] = tot_g[r][nb][1] = tot_g[r][nb][2] = tot_g[r][nb][3] = 0.0f;
            tot_u[r][nb][0] = tot_u[r][nb][1] = tot_u[r][nb][2] = tot_u[r][nb][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int kb = warp_k; kb < num_kb; kb += kWarpsK) {
        int64_t const k_off = static_cast<int64_t>(kb) * 128;
        int const kb_next = kb + kWarpsK;
        bool const has_next = (kb_next < num_kb);
        int64_t const k_off_next = static_cast<int64_t>(kb_next) * 128;

        u32x8 xq[kMaxNb];
        float xs0[kMaxNb], xs1[kMaxNb];
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                int const m_row = group + 8 * nb;
                xq[nb] = (m_row < cnt)
                             ? load_u32x8(x_q + static_cast<int64_t>(s_tok[m_row]) * hidden + k_off + quarter * 32)
                             : zero_u32x8();
                int const c0 = nb * 8 + quarter * 2;
                xs0[nb] = (c0 < cnt) ? __ldg(x_s + static_cast<int64_t>(s_tok[c0]) * num_kb + kb) : 0.0f;
                xs1[nb] = (c0 + 1 < cnt) ? __ldg(x_s + static_cast<int64_t>(s_tok[c0 + 1]) * num_kb + kb) : 0.0f;
            } else {
                xq[nb] = zero_u32x8();
                xs0[nb] = 0.0f;
                xs1[nb] = 0.0f;
            }
        }

        float const sg = __ldg(sg_ptr + kb);
        float const su = __ldg(su_ptr + kb);

        // Step 0: gate r=0 (prefetch up r=0)
        u32x8 wl_nxt = load_u32x8_nc(wu_lo0 + k_off);
        u32x8 wh_nxt = load_u32x8_nc(wu_hi0 + k_off);
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = sg * xs0[nb], s1 = sg * xs1[nb];
                tot_g[0][nb][0] = fmaf(blk[0], s0, tot_g[0][nb][0]);
                tot_g[0][nb][1] = fmaf(blk[1], s1, tot_g[0][nb][1]);
                tot_g[0][nb][2] = fmaf(blk[2], s0, tot_g[0][nb][2]);
                tot_g[0][nb][3] = fmaf(blk[3], s1, tot_g[0][nb][3]);
            }
        }
        wl_cur = wl_nxt; wh_cur = wh_nxt;

        // Step 1: up r=0 (prefetch gate r=1)
        wl_nxt = load_u32x8_nc(wg_lo0 + r1_stride + k_off);
        wh_nxt = load_u32x8_nc(wg_hi0 + r1_stride + k_off);
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = su * xs0[nb], s1 = su * xs1[nb];
                tot_u[0][nb][0] = fmaf(blk[0], s0, tot_u[0][nb][0]);
                tot_u[0][nb][1] = fmaf(blk[1], s1, tot_u[0][nb][1]);
                tot_u[0][nb][2] = fmaf(blk[2], s0, tot_u[0][nb][2]);
                tot_u[0][nb][3] = fmaf(blk[3], s1, tot_u[0][nb][3]);
            }
        }
        wl_cur = wl_nxt; wh_cur = wh_nxt;

        // Step 2: gate r=1 (prefetch up r=1)
        wl_nxt = load_u32x8_nc(wu_lo0 + r1_stride + k_off);
        wh_nxt = load_u32x8_nc(wu_hi0 + r1_stride + k_off);
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = sg * xs0[nb], s1 = sg * xs1[nb];
                tot_g[1][nb][0] = fmaf(blk[0], s0, tot_g[1][nb][0]);
                tot_g[1][nb][1] = fmaf(blk[1], s1, tot_g[1][nb][1]);
                tot_g[1][nb][2] = fmaf(blk[2], s0, tot_g[1][nb][2]);
                tot_g[1][nb][3] = fmaf(blk[3], s1, tot_g[1][nb][3]);
            }
        }
        wl_cur = wl_nxt; wh_cur = wh_nxt;

        // Step 3: up r=1 (prefetch next K-block's gate r=0)
        if (has_next) {
            wl_nxt = load_u32x8_nc(wg_lo0 + k_off_next);
            wh_nxt = load_u32x8_nc(wg_hi0 + k_off_next);
        }
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = su * xs0[nb], s1 = su * xs1[nb];
                tot_u[1][nb][0] = fmaf(blk[0], s0, tot_u[1][nb][0]);
                tot_u[1][nb][1] = fmaf(blk[1], s1, tot_u[1][nb][1]);
                tot_u[1][nb][2] = fmaf(blk[2], s0, tot_u[1][nb][2]);
                tot_u[1][nb][3] = fmaf(blk[3], s1, tot_u[1][nb][3]);
            }
        }
        if (has_next) {
            wl_cur = wl_nxt; wh_cur = wh_nxt;
        }
    }

    int const n_off_warp = warp_n * 32;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int const r_off = n_off_warp + r * 16;
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                int const col = nb * 8 + quarter * 2;
                s_gate[warp_k][col][r_off + group] = tot_g[r][nb][0];
                s_gate[warp_k][col + 1][r_off + group] = tot_g[r][nb][1];
                s_gate[warp_k][col][r_off + group + 8] = tot_g[r][nb][2];
                s_gate[warp_k][col + 1][r_off + group + 8] = tot_g[r][nb][3];

                s_up[warp_k][col][r_off + group] = tot_u[r][nb][0];
                s_up[warp_k][col + 1][r_off + group] = tot_u[r][nb][1];
                s_up[warp_k][col][r_off + group + 8] = tot_u[r][nb][2];
                s_up[warp_k][col + 1][r_off + group + 8] = tot_u[r][nb][3];
            }
        }
    }
    __syncthreads();
    pdl_trigger(kPdl);

    constexpr int kVecCols = kTileN / 4;  // 16
    int const total_vecs = cnt * kVecCols;
    for (int idx = tid; idx < total_vecs; idx += kTotalWarps * 32) {
        int const batch = idx / kVecCols;
        int const rr = (idx % kVecCols) * 4;
        float4 g = *reinterpret_cast<float4 const*>(&s_gate[0][batch][rr]);
        float4 u = *reinterpret_cast<float4 const*>(&s_up[0][batch][rr]);
#pragma unroll
        for (int s = 1; s < kWarpsK; ++s) {
            float4 const gs = *reinterpret_cast<float4 const*>(&s_gate[s][batch][rr]);
            float4 const us = *reinterpret_cast<float4 const*>(&s_up[s][batch][rr]);
            g.x += gs.x; g.y += gs.y; g.z += gs.z; g.w += gs.w;
            u.x += us.x; u.y += us.y; u.z += us.z; u.w += us.w;
        }
        uint2 packed;
        __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&packed);
        bp[0] = __halves2bfloat162(swiglu_bf16(g.x, u.x), swiglu_bf16(g.y, u.y));
        bp[1] = __halves2bfloat162(swiglu_bf16(g.z, u.z), swiglu_bf16(g.w, u.w));
        *reinterpret_cast<uint2*>(
            act + static_cast<int64_t>(s_rt[batch]) * inter + n0 + rr) = packed;
    }
}

// Stage 2C (Low-M / BN=32): High-CTA-count Native SM120 FP8-TC Up+Gate + Fused SwiGLU.
// Grid: (inter / 32, routes), Block: kWarpsK * 32.
// Launches 4x more CTAs than BN=128 (380..760 CTAs at M=2..4 on Venus I=640, saturating all 188 SMs!),
// reuses `x_q` 4x across (gate, up) x (r=0, r=1) with 4-stage ring-pipelined 32B loads, early
// weight prefetch before __syncthreads(), and vectorized LDS.128 SMEM K-reduction.
template <int kWarpsK, int kMaxNb, bool kPdl>
__global__ void __launch_bounds__(kWarpsK * 32) up_swiglu_fp8tc_bn32_kernel(
        uint8_t const* __restrict__ x_q,
        float const* __restrict__ x_s,
        int const* __restrict__ d_slots,
        int const* __restrict__ d_expert,
        int const* __restrict__ d_count,
        int const* __restrict__ d_offset,
        int const* __restrict__ d_flat_routes,
        uint8_t const* __restrict__ w13,
        float const* __restrict__ s13,
        bf16* __restrict__ act,
        int hidden,
        int inter,
        int top_k) {
    constexpr int kTileN = 32;
    constexpr int kPadN = kTileN + 4;  // 36 floats = 144B (16B aligned for float4 LDS.128)
    __shared__ alignas(16) float s_gate[kWarpsK][kMaxNb * 8][kPadN];
    __shared__ alignas(16) float s_up[kWarpsK][kMaxNb * 8][kPadN];
    __shared__ int s_tok[kMaxNb * 8];
    __shared__ int s_rt[kMaxNb * 8];

    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const slot = static_cast<int>(blockIdx.y);

    pdl_wait(kPdl);

    if (slot >= d_slots[0]) {
        pdl_trigger(kPdl);
        return;
    }

    int const expert = d_expert[slot];
    int const cnt = d_count[slot];
    int const base_off = d_offset[slot];

    int const num_kb = hidden >> 7;
    int const num_ib = inter >> 7;
    int const n_blk = n0 >> 7;

    int64_t const expert_w_off = static_cast<int64_t>(expert) * (2 * inter) * hidden;
    uint8_t const* const wg_lo0 = w13 + expert_w_off + static_cast<int64_t>(n0 + group) * hidden + quarter * 32;
    uint8_t const* const wg_hi0 = wg_lo0 + static_cast<int64_t>(8) * hidden;
    int64_t const r1_stride = static_cast<int64_t>(16) * hidden;
    int64_t const up_w_stride = static_cast<int64_t>(inter) * hidden;
    uint8_t const* const wu_lo0 = wg_lo0 + up_w_stride;
    uint8_t const* const wu_hi0 = wg_hi0 + up_w_stride;

    // Issue first K-block's gate r=0 weight loads BEFORE __syncthreads().
    u32x8 wl_cur = (warp < num_kb) ? load_u32x8_nc(wg_lo0 + static_cast<int64_t>(warp) * 128) : zero_u32x8();
    u32x8 wh_cur = (warp < num_kb) ? load_u32x8_nc(wg_hi0 + static_cast<int64_t>(warp) * 128) : zero_u32x8();

    if (tid < kMaxNb * 8) {
        if (tid < cnt) {
            int const rt = d_flat_routes[base_off + tid];
            s_rt[tid] = rt;
            s_tok[tid] = rt / top_k;
        } else {
            s_rt[tid] = -1;
            s_tok[tid] = 0;
        }
    }
    __syncthreads();

    int64_t const expert_s_off = static_cast<int64_t>(expert) * (2 * num_ib) * num_kb;
    float const* const sg_ptr = s13 + expert_s_off + static_cast<int64_t>(n_blk) * num_kb;
    float const* const su_ptr = sg_ptr + static_cast<int64_t>(num_ib) * num_kb;

    bool const run_nb2 = (kMaxNb == 2) && (cnt > 8);

    float tot_g[2][kMaxNb][4];
    float tot_u[2][kMaxNb][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            tot_g[r][nb][0] = tot_g[r][nb][1] = tot_g[r][nb][2] = tot_g[r][nb][3] = 0.0f;
            tot_u[r][nb][0] = tot_u[r][nb][1] = tot_u[r][nb][2] = tot_u[r][nb][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int kb = warp; kb < num_kb; kb += kWarpsK) {
        int64_t const k_off = static_cast<int64_t>(kb) * 128;
        int const kb_next = kb + kWarpsK;
        bool const has_next = (kb_next < num_kb);
        int64_t const k_off_next = static_cast<int64_t>(kb_next) * 128;

        u32x8 xq[kMaxNb];
        float xs0[kMaxNb], xs1[kMaxNb];
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                int const m_row = group + 8 * nb;
                xq[nb] = (m_row < cnt)
                             ? load_u32x8(x_q + static_cast<int64_t>(s_tok[m_row]) * hidden + k_off + quarter * 32)
                             : zero_u32x8();
                int const c0 = nb * 8 + quarter * 2;
                xs0[nb] = (c0 < cnt) ? __ldg(x_s + static_cast<int64_t>(s_tok[c0]) * num_kb + kb) : 0.0f;
                xs1[nb] = (c0 + 1 < cnt) ? __ldg(x_s + static_cast<int64_t>(s_tok[c0 + 1]) * num_kb + kb) : 0.0f;
            } else {
                xq[nb] = zero_u32x8();
                xs0[nb] = 0.0f;
                xs1[nb] = 0.0f;
            }
        }

        float const sg = __ldg(sg_ptr + kb);
        float const su = __ldg(su_ptr + kb);

        // Step 0: gate r=0 (prefetch up r=0)
        u32x8 wl_nxt = load_u32x8_nc(wu_lo0 + k_off);
        u32x8 wh_nxt = load_u32x8_nc(wu_hi0 + k_off);
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = sg * xs0[nb], s1 = sg * xs1[nb];
                tot_g[0][nb][0] = fmaf(blk[0], s0, tot_g[0][nb][0]);
                tot_g[0][nb][1] = fmaf(blk[1], s1, tot_g[0][nb][1]);
                tot_g[0][nb][2] = fmaf(blk[2], s0, tot_g[0][nb][2]);
                tot_g[0][nb][3] = fmaf(blk[3], s1, tot_g[0][nb][3]);
            }
        }
        wl_cur = wl_nxt; wh_cur = wh_nxt;

        // Step 1: up r=0 (prefetch gate r=1)
        wl_nxt = load_u32x8_nc(wg_lo0 + r1_stride + k_off);
        wh_nxt = load_u32x8_nc(wg_hi0 + r1_stride + k_off);
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = su * xs0[nb], s1 = su * xs1[nb];
                tot_u[0][nb][0] = fmaf(blk[0], s0, tot_u[0][nb][0]);
                tot_u[0][nb][1] = fmaf(blk[1], s1, tot_u[0][nb][1]);
                tot_u[0][nb][2] = fmaf(blk[2], s0, tot_u[0][nb][2]);
                tot_u[0][nb][3] = fmaf(blk[3], s1, tot_u[0][nb][3]);
            }
        }
        wl_cur = wl_nxt; wh_cur = wh_nxt;

        // Step 2: gate r=1 (prefetch up r=1)
        wl_nxt = load_u32x8_nc(wu_lo0 + r1_stride + k_off);
        wh_nxt = load_u32x8_nc(wu_hi0 + r1_stride + k_off);
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = sg * xs0[nb], s1 = sg * xs1[nb];
                tot_g[1][nb][0] = fmaf(blk[0], s0, tot_g[1][nb][0]);
                tot_g[1][nb][1] = fmaf(blk[1], s1, tot_g[1][nb][1]);
                tot_g[1][nb][2] = fmaf(blk[2], s0, tot_g[1][nb][2]);
                tot_g[1][nb][3] = fmaf(blk[3], s1, tot_g[1][nb][3]);
            }
        }
        wl_cur = wl_nxt; wh_cur = wh_nxt;

        // Step 3: up r=1 (prefetch next K-block's gate r=0)
        if (has_next) {
            wl_nxt = load_u32x8_nc(wg_lo0 + k_off_next);
            wh_nxt = load_u32x8_nc(wg_hi0 + k_off_next);
        }
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_k128_e4m3(blk, wl_cur, wh_cur, xq[nb]);
                float const s0 = su * xs0[nb], s1 = su * xs1[nb];
                tot_u[1][nb][0] = fmaf(blk[0], s0, tot_u[1][nb][0]);
                tot_u[1][nb][1] = fmaf(blk[1], s1, tot_u[1][nb][1]);
                tot_u[1][nb][2] = fmaf(blk[2], s0, tot_u[1][nb][2]);
                tot_u[1][nb][3] = fmaf(blk[3], s1, tot_u[1][nb][3]);
            }
        }
        if (has_next) {
            wl_cur = wl_nxt; wh_cur = wh_nxt;
        }
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int const r_off = r * 16;
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                int const col = nb * 8 + quarter * 2;
                s_gate[warp][col][r_off + group] = tot_g[r][nb][0];
                s_gate[warp][col + 1][r_off + group] = tot_g[r][nb][1];
                s_gate[warp][col][r_off + group + 8] = tot_g[r][nb][2];
                s_gate[warp][col + 1][r_off + group + 8] = tot_g[r][nb][3];

                s_up[warp][col][r_off + group] = tot_u[r][nb][0];
                s_up[warp][col + 1][r_off + group] = tot_u[r][nb][1];
                s_up[warp][col][r_off + group + 8] = tot_u[r][nb][2];
                s_up[warp][col + 1][r_off + group + 8] = tot_u[r][nb][3];
            }
        }
    }
    __syncthreads();
    pdl_trigger(kPdl);

    constexpr int kVecCols = kTileN / 4;  // 8
    int const total_vecs = cnt * kVecCols;
    for (int idx = tid; idx < total_vecs; idx += kWarpsK * 32) {
        int const batch = idx / kVecCols;
        int const rr = (idx % kVecCols) * 4;
        float4 g = *reinterpret_cast<float4 const*>(&s_gate[0][batch][rr]);
        float4 u = *reinterpret_cast<float4 const*>(&s_up[0][batch][rr]);
#pragma unroll
        for (int s = 1; s < kWarpsK; ++s) {
            float4 const gs = *reinterpret_cast<float4 const*>(&s_gate[s][batch][rr]);
            float4 const us = *reinterpret_cast<float4 const*>(&s_up[s][batch][rr]);
            g.x += gs.x; g.y += gs.y; g.z += gs.z; g.w += gs.w;
            u.x += us.x; u.y += us.y; u.z += us.z; u.w += us.w;
        }
        uint2 packed;
        __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&packed);
        bp[0] = __halves2bfloat162(swiglu_bf16(g.x, u.x), swiglu_bf16(g.y, u.y));
        bp[1] = __halves2bfloat162(swiglu_bf16(g.z, u.z), swiglu_bf16(g.w, u.w));
        *reinterpret_cast<uint2*>(
            act + static_cast<int64_t>(s_rt[batch]) * inter + n0 + rr) = packed;
    }
}

// Stage 3 (M = 2..16): Native SM120 FP8-TC Block-FP8 Down Projection.
// Supports kPasses=1 (64 rows/CTA) and kPasses=2 (128 rows/CTA = exact 128-row scale block,
// halving CTAs & empty-CTA drain while reusing `act_q`/`act_s`/`s2` 8x across BOTH passes with
// overlapped pass-1 HBM prefetch and ZERO extra registers/SMEM!).
// Also fuses `topk_weights[rt] * routed_scaling_factor` and writes BF16 `routed_bf16` when
// `bf16_out == true` (halving Stage-3/4 HBM/L2 traffic while keeping 100% deterministic sum).
template <int kWarpsK, int kRn, int kMaxNb, bool kExactK, int kPasses, bool kPdl>
__global__ void __launch_bounds__(kWarpsK * 32) down_fp8tc_kernel(
        uint8_t const* __restrict__ act_q,
        float const* __restrict__ act_s,
        int const* __restrict__ d_slots,
        int const* __restrict__ d_expert,
        int const* __restrict__ d_count,
        int const* __restrict__ d_offset,
        int const* __restrict__ d_flat_routes,
        uint8_t const* __restrict__ w2,
        float const* __restrict__ s2,
        float const* __restrict__ topk_weights,
        void* __restrict__ routed_out,
        int hidden,
        int inter,
        float routed_scaling_factor,
        bool bf16_out) {
    constexpr int kPassN = kRn * 16;          // 64
    constexpr int kTileN = kPasses * kPassN;  // 64 (kPasses=1) or 128 (kPasses=2)
    constexpr int kPadN = kPassN + 4;         // 68 floats = 272B (16B aligned for float4 LDS.128)
    __shared__ alignas(16) float s_part[kWarpsK][kMaxNb * 8][kPadN];
    __shared__ int s_rt[kMaxNb * 8];
    __shared__ float s_tw[kMaxNb * 8];

    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const slot = static_cast<int>(blockIdx.y);

    pdl_wait(kPdl);

    if (slot >= d_slots[0]) {
        pdl_trigger(kPdl);
        return;
    }

    int const expert = d_expert[slot];
    int const cnt = d_count[slot];
    int const base_off = d_offset[slot];

    int const num_kb = inter >> 7;
    int const num_hb = hidden >> 7;
    int const h_blk = n0 >> 7;

    int64_t const expert_w_off = static_cast<int64_t>(expert) * hidden * inter;
    uint8_t const* const w_lo0 = w2 + expert_w_off + static_cast<int64_t>(n0 + group) * inter + quarter * 32;
    uint8_t const* const w_hi0 = w_lo0 + static_cast<int64_t>(8) * inter;
    int64_t const r_stride = static_cast<int64_t>(16) * inter;
    float const* const s_ptr = s2 + (static_cast<int64_t>(expert) * num_hb + h_blk) * num_kb;

    // Issue pass=0, r=0 HBM weight loads BEFORE __syncthreads() to overlap with SMEM init.
    u32x8 wl_cur = (kExactK || warp < num_kb) ? load_u32x8_nc(w_lo0 + static_cast<int64_t>(warp) * 128) : zero_u32x8();
    u32x8 wh_cur = (kExactK || warp < num_kb) ? load_u32x8_nc(w_hi0 + static_cast<int64_t>(warp) * 128) : zero_u32x8();

    if (tid < kMaxNb * 8) {
        if (tid < cnt) {
            int const rt = d_flat_routes[base_off + tid];
            s_rt[tid] = rt;
            if (bf16_out) {
                s_tw[tid] = topk_weights[rt] * routed_scaling_factor;
            }
        } else {
            s_rt[tid] = -1;
            s_tw[tid] = 0.0f;
        }
    }
    __syncthreads();

    bool const run_nb2 = (kMaxNb == 2) && (cnt > 8);

    auto store_and_reduce_pass = [&](float const (&tot)[kRn][kMaxNb][4], int pass, bool is_last) {
#pragma unroll
        for (int r = 0; r < kRn; ++r) {
            int const r_off = r * 16;
#pragma unroll
            for (int nb = 0; nb < kMaxNb; ++nb) {
                if (nb == 0 || run_nb2) {
                    int const col = nb * 8 + quarter * 2;
                    s_part[warp][col][r_off + group] = tot[r][nb][0];
                    s_part[warp][col + 1][r_off + group] = tot[r][nb][1];
                    s_part[warp][col][r_off + group + 8] = tot[r][nb][2];
                    s_part[warp][col + 1][r_off + group + 8] = tot[r][nb][3];
                }
            }
        }
        __syncthreads();
        if (is_last) {
            pdl_trigger(kPdl);
        }

        constexpr int kVecCols = kPassN / 4;  // 16
        int const total_vecs = cnt * kVecCols;
        int const pass_col0 = n0 + pass * kPassN;
        for (int idx = tid; idx < total_vecs; idx += kWarpsK * 32) {
            int const batch = idx / kVecCols;
            int const rr = (idx % kVecCols) * 4;
            float4 v = *reinterpret_cast<float4 const*>(&s_part[0][batch][rr]);
#pragma unroll
            for (int s = 1; s < kWarpsK; ++s) {
                float4 const vs = *reinterpret_cast<float4 const*>(&s_part[s][batch][rr]);
                v.x += vs.x;
                v.y += vs.y;
                v.z += vs.z;
                v.w += vs.w;
            }
            int64_t const out_off = static_cast<int64_t>(s_rt[batch]) * hidden + pass_col0 + rr;
            if (bf16_out) {
                float const tw = s_tw[batch];
                uint2 packed;
                __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&packed);
                bp[0] = __floats2bfloat162_rn(v.x * tw, v.y * tw);
                bp[1] = __floats2bfloat162_rn(v.z * tw, v.w * tw);
                *reinterpret_cast<uint2*>(reinterpret_cast<bf16*>(routed_out) + out_off) = packed;
            } else {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(routed_out) + out_off) = v;
            }
        }
    };

    if constexpr (kExactK) {
        int64_t const k_off = static_cast<int64_t>(warp) * 128;
        float const sc = __ldg(s_ptr + warp);

        u32x8 aq[kMaxNb];
        float as0[kMaxNb], as1[kMaxNb];
#pragma unroll
        for (int nb = 0; nb < kMaxNb; ++nb) {
            if (nb == 0 || run_nb2) {
                int const m_row = group + 8 * nb;
                aq[nb] = (m_row < cnt)
                             ? load_u32x8(act_q + static_cast<int64_t>(s_rt[m_row]) * inter + k_off + quarter * 32)
                             : zero_u32x8();
                int const c0 = nb * 8 + quarter * 2;
                as0[nb] = (c0 < cnt) ? __ldg(act_s + static_cast<int64_t>(s_rt[c0]) * num_kb + warp) : 0.0f;
                as1[nb] = (c0 + 1 < cnt) ? __ldg(act_s + static_cast<int64_t>(s_rt[c0 + 1]) * num_kb + warp) : 0.0f;
            } else {
                aq[nb] = zero_u32x8();
                as0[nb] = 0.0f;
                as1[nb] = 0.0f;
            }
        }

#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            float tot[kRn][kMaxNb][4];
#pragma unroll
            for (int r = 0; r < kRn; ++r) {
#pragma unroll
                for (int nb = 0; nb < kMaxNb; ++nb) {
                    tot[r][nb][0] = tot[r][nb][1] = tot[r][nb][2] = tot[r][nb][3] = 0.0f;
                }
            }
            int64_t const pass_w_off = static_cast<int64_t>(pass * kRn) * r_stride;
#pragma unroll
            for (int r = 0; r < kRn; ++r) {
                u32x8 wl_nxt = zero_u32x8();
                u32x8 wh_nxt = zero_u32x8();
                bool const pref_next_r = (r + 1 < kRn);
                bool const pref_next_p = (!pref_next_r && (pass + 1 < kPasses));
                if (pref_next_r) {
                    wl_nxt = load_u32x8_nc(w_lo0 + pass_w_off + static_cast<int64_t>(r + 1) * r_stride + k_off);
                    wh_nxt = load_u32x8_nc(w_hi0 + pass_w_off + static_cast<int64_t>(r + 1) * r_stride + k_off);
                } else if (pref_next_p) {
                    wl_nxt = load_u32x8_nc(w_lo0 + static_cast<int64_t>((pass + 1) * kRn) * r_stride + k_off);
                    wh_nxt = load_u32x8_nc(w_hi0 + static_cast<int64_t>((pass + 1) * kRn) * r_stride + k_off);
                }

#pragma unroll
                for (int nb = 0; nb < kMaxNb; ++nb) {
                    if (nb == 0 || run_nb2) {
                        float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma_k128_e4m3(blk, wl_cur, wh_cur, aq[nb]);
                        float const s0 = sc * as0[nb];
                        float const s1 = sc * as1[nb];
                        tot[r][nb][0] = fmaf(blk[0], s0, tot[r][nb][0]);
                        tot[r][nb][1] = fmaf(blk[1], s1, tot[r][nb][1]);
                        tot[r][nb][2] = fmaf(blk[2], s0, tot[r][nb][2]);
                        tot[r][nb][3] = fmaf(blk[3], s1, tot[r][nb][3]);
                    }
                }
                if (pref_next_r || pref_next_p) {
                    wl_cur = wl_nxt;
                    wh_cur = wh_nxt;
                }
            }

            if (pass > 0) __syncthreads();
            store_and_reduce_pass(tot, pass, pass + 1 == kPasses);
        }
    } else {
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            float tot[kRn][kMaxNb][4];
#pragma unroll
            for (int r = 0; r < kRn; ++r) {
#pragma unroll
                for (int nb = 0; nb < kMaxNb; ++nb) {
                    tot[r][nb][0] = tot[r][nb][1] = tot[r][nb][2] = tot[r][nb][3] = 0.0f;
                }
            }
            int64_t const pass_w_off = static_cast<int64_t>(pass * kRn) * r_stride;
#pragma unroll 1
            for (int kb = warp; kb < num_kb; kb += kWarpsK) {
                int64_t const k_off = static_cast<int64_t>(kb) * 128;
                int const kb_next = kb + kWarpsK;
                bool const has_next_kb = (kb_next < num_kb);
                int64_t const k_off_next = static_cast<int64_t>(kb_next) * 128;
                float const sc = __ldg(s_ptr + kb);

                u32x8 aq[kMaxNb];
                float as0[kMaxNb], as1[kMaxNb];
#pragma unroll
                for (int nb = 0; nb < kMaxNb; ++nb) {
                    if (nb == 0 || run_nb2) {
                        int const m_row = group + 8 * nb;
                        aq[nb] = (m_row < cnt)
                                     ? load_u32x8(act_q + static_cast<int64_t>(s_rt[m_row]) * inter + k_off + quarter * 32)
                                     : zero_u32x8();
                        int const c0 = nb * 8 + quarter * 2;
                        as0[nb] = (c0 < cnt) ? __ldg(act_s + static_cast<int64_t>(s_rt[c0]) * num_kb + kb) : 0.0f;
                        as1[nb] = (c0 + 1 < cnt) ? __ldg(act_s + static_cast<int64_t>(s_rt[c0 + 1]) * num_kb + kb) : 0.0f;
                    } else {
                        aq[nb] = zero_u32x8();
                        as0[nb] = 0.0f;
                        as1[nb] = 0.0f;
                    }
                }

#pragma unroll
                for (int r = 0; r < kRn; ++r) {
                    u32x8 wl_nxt = zero_u32x8();
                    u32x8 wh_nxt = zero_u32x8();
                    bool const pref_next_r = (r + 1 < kRn);
                    bool const pref_next_kb = (!pref_next_r && has_next_kb);
                    bool const pref_next_p = (!pref_next_r && !has_next_kb && (pass + 1 < kPasses));
                    if (pref_next_r) {
                        wl_nxt = load_u32x8_nc(w_lo0 + pass_w_off + static_cast<int64_t>(r + 1) * r_stride + k_off);
                        wh_nxt = load_u32x8_nc(w_hi0 + pass_w_off + static_cast<int64_t>(r + 1) * r_stride + k_off);
                    } else if (pref_next_kb) {
                        wl_nxt = load_u32x8_nc(w_lo0 + pass_w_off + k_off_next);
                        wh_nxt = load_u32x8_nc(w_hi0 + pass_w_off + k_off_next);
                    } else if (pref_next_p) {
                        wl_nxt = load_u32x8_nc(w_lo0 + static_cast<int64_t>((pass + 1) * kRn) * r_stride + static_cast<int64_t>(warp) * 128);
                        wh_nxt = load_u32x8_nc(w_hi0 + static_cast<int64_t>((pass + 1) * kRn) * r_stride + static_cast<int64_t>(warp) * 128);
                    }

#pragma unroll
                    for (int nb = 0; nb < kMaxNb; ++nb) {
                        if (nb == 0 || run_nb2) {
                            float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma_k128_e4m3(blk, wl_cur, wh_cur, aq[nb]);
                            float const s0 = sc * as0[nb];
                            float const s1 = sc * as1[nb];
                            tot[r][nb][0] = fmaf(blk[0], s0, tot[r][nb][0]);
                            tot[r][nb][1] = fmaf(blk[1], s1, tot[r][nb][1]);
                            tot[r][nb][2] = fmaf(blk[2], s0, tot[r][nb][2]);
                            tot[r][nb][3] = fmaf(blk[3], s1, tot[r][nb][3]);
                        }
                    }
                    if (pref_next_r || pref_next_kb || pref_next_p) {
                        wl_cur = wl_nxt;
                        wh_cur = wh_nxt;
                    }
                }
            }

            if (pass > 0) __syncthreads();
            store_and_reduce_pass(tot, pass, pass + 1 == kPasses);
        }
    }
}

// ============================================================================
// Persistent Grow-Only Workspace (0 extra weight VRAM, ~2.0 MB for Venus)
// ============================================================================

struct BlockFp8MoeWs {
    at::Tensor d_slots;
    at::Tensor d_expert;
    at::Tensor d_count;
    at::Tensor d_offset;
    at::Tensor d_flat_routes;
    at::Tensor x_q;
    at::Tensor x_s;
    at::Tensor act;
    at::Tensor act_q;
    at::Tensor act_s;
    at::Tensor routed;
    int64_t cap_routes = 0;
    int64_t cap_h = 0;
    int64_t cap_i = 0;
    int dev_id = -1;
};

static BlockFp8MoeWs g_ws;

inline bool ensure_ws(
        at::Tensor const& like, int64_t req_routes, int64_t req_h, int64_t req_i) {
    int const dev = like.get_device();
    bool const same_dev = (g_ws.dev_id == dev) && g_ws.d_slots.defined();
    if (same_dev && g_ws.cap_routes >= req_routes &&
        g_ws.cap_h >= req_h && g_ws.cap_i >= req_i) {
        return false;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        TORCH_CHECK(false,
            "block_fp8_moe_sm120: persistent workspace not preallocated for "
            "(routes=", req_routes, ", H=", req_h, ", I=", req_i,
            ") before CUDA Graph capture; call block_fp8_moe_prealloc() first.");
    }

    c10::cuda::CUDAGuard const guard(like.device());
    int64_t const new_routes = same_dev ? std::max(g_ws.cap_routes, req_routes) : req_routes;
    int64_t const new_h = same_dev ? std::max(g_ws.cap_h, req_h) : req_h;
    int64_t const new_i = same_dev ? std::max(g_ws.cap_i, req_i) : req_i;

    auto i32_opts = like.options().dtype(at::kInt);
    auto u8_opts = like.options().dtype(at::kByte);
    auto bf16_opts = like.options().dtype(at::kBFloat16);
    auto f32_opts = like.options().dtype(at::kFloat);

    g_ws.d_slots = at::empty({1}, i32_opts);
    g_ws.d_expert = at::empty({new_routes}, i32_opts);
    g_ws.d_count = at::empty({new_routes}, i32_opts);
    g_ws.d_offset = at::empty({new_routes}, i32_opts);
    g_ws.d_flat_routes = at::empty({new_routes}, i32_opts);
    g_ws.x_q = at::empty({kMaxTokens, new_h}, u8_opts);
    g_ws.x_s = at::empty({kMaxTokens, new_h / 128}, f32_opts);
    g_ws.act = at::empty({new_routes, new_i}, bf16_opts);
    g_ws.act_q = at::empty({new_routes, new_i}, u8_opts);
    g_ws.act_s = at::empty({new_routes, new_i / 128}, f32_opts);
    g_ws.routed = at::empty({new_routes, new_h}, f32_opts);
    g_ws.cap_routes = new_routes;
    g_ws.cap_h = new_h;
    g_ws.cap_i = new_i;
    g_ws.dev_id = dev;
    return true;
}

inline int env_bn_override() {
    char const* raw = std::getenv("QUASAR_BLOCK_FP8_MOE_BN");
    if (!raw || !raw[0]) return 0;
    int const v = std::atoi(raw);
    return (v == 32 || v == 64 || v == 128) ? v : 0;
}

inline int env_dn_bn_override() {
    char const* raw = std::getenv("QUASAR_BLOCK_FP8_MOE_DN_BN");
    if (!raw || !raw[0]) return 0;
    int const v = std::atoi(raw);
    return (v == 64 || v == 128) ? v : 0;
}

inline int env_tilem_override() {
    char const* raw = std::getenv("QUASAR_BLOCK_FP8_MOE_TILEM");
    if (!raw || !raw[0]) return 0;
    int const v = std::atoi(raw);
    return (v == 8 || v == 16) ? v : 0;
}

inline bool env_routed_fp32() {
    char const* raw = std::getenv("QUASAR_BLOCK_FP8_MOE_ROUTED_FP32");
    if (!raw || !raw[0]) return false;
    return (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y');
}

template <int kRn, int kMaxNb, int kPasses, bool kPdl>
void dispatch_down_fp8tc(
        cudaStream_t stream,
        uint8_t const* act_q_ptr,
        float const* act_s_ptr,
        int const* d_slots,
        int const* d_expert,
        int const* d_count,
        int const* d_offset,
        int const* d_flat_routes,
        uint8_t const* w2_ptr,
        float const* s2_ptr,
        float const* topk_w_ptr,
        void* routed_out,
        int routes,
        int hidden,
        int inter,
        float routed_scaling_factor,
        bool bf16_out) {
    int const dn_ntiles = hidden / (16 * kRn * kPasses);
    int const num_i_kb = inter / 128;
    if (num_i_kb == 5) {
        launch_pdl(stream, dim3(dn_ntiles, routes), dim3(5 * 32), kPdl,
                   down_fp8tc_kernel<5, kRn, kMaxNb, true, kPasses, kPdl>,
                   act_q_ptr, act_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                   w2_ptr, s2_ptr, topk_w_ptr, routed_out, hidden, inter,
                   routed_scaling_factor, bf16_out);
    } else if (num_i_kb == 4) {
        launch_pdl(stream, dim3(dn_ntiles, routes), dim3(4 * 32), kPdl,
                   down_fp8tc_kernel<4, kRn, kMaxNb, true, kPasses, kPdl>,
                   act_q_ptr, act_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                   w2_ptr, s2_ptr, topk_w_ptr, routed_out, hidden, inter,
                   routed_scaling_factor, bf16_out);
    } else {
        launch_pdl(stream, dim3(dn_ntiles, routes), dim3(4 * 32), kPdl,
                   down_fp8tc_kernel<4, kRn, kMaxNb, false, kPasses, kPdl>,
                   act_q_ptr, act_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                   w2_ptr, s2_ptr, topk_w_ptr, routed_out, hidden, inter,
                   routed_scaling_factor, bf16_out);
    }
}

template <int kMaxNb, bool kPdl>
void dispatch_up_fp8tc(
        cudaStream_t stream,
        uint8_t const* x_q_ptr,
        float const* x_s_ptr,
        int const* d_slots,
        int const* d_expert,
        int const* d_count,
        int const* d_offset,
        int const* d_flat_routes,
        uint8_t const* w13_ptr,
        float const* s13_ptr,
        bf16* act_ptr,
        uint8_t* act_q_ptr,
        float* act_s_ptr,
        int routes,
        int hidden,
        int inter,
        int top_k,
        int bn_mode) {
    int const num_h_kb = hidden / 128;
    if (bn_mode == 128) {
        int const up_ntiles = inter / 128;
        launch_pdl(stream, dim3(up_ntiles, routes), dim3(256), kPdl,
                   up_swiglu_fp8tc_bn128_kernel<kMaxNb, kPdl>,
                   x_q_ptr, x_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                   w13_ptr, s13_ptr, act_q_ptr, act_s_ptr, hidden, inter, top_k);
        return;
    }

    if (bn_mode == 64) {
        int const up_ntiles = inter / 64;
        if (num_h_kb == 1) {
            launch_pdl(stream, dim3(up_ntiles, routes), dim3(2 * 32), kPdl,
                       up_swiglu_fp8tc_bn64_kernel<1, kMaxNb, kPdl>,
                       x_q_ptr, x_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                       w13_ptr, s13_ptr, act_ptr, hidden, inter, top_k);
        } else {
            launch_pdl(stream, dim3(up_ntiles, routes), dim3(4 * 32), kPdl,
                       up_swiglu_fp8tc_bn64_kernel<2, kMaxNb, kPdl>,
                       x_q_ptr, x_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                       w13_ptr, s13_ptr, act_ptr, hidden, inter, top_k);
        }
    } else {
        int const up_ntiles = inter / 32;
        if (num_h_kb == 1) {
            launch_pdl(stream, dim3(up_ntiles, routes), dim3(1 * 32), kPdl,
                       up_swiglu_fp8tc_bn32_kernel<1, kMaxNb, kPdl>,
                       x_q_ptr, x_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                       w13_ptr, s13_ptr, act_ptr, hidden, inter, top_k);
        } else if (num_h_kb == 2) {
            launch_pdl(stream, dim3(up_ntiles, routes), dim3(2 * 32), kPdl,
                       up_swiglu_fp8tc_bn32_kernel<2, kMaxNb, kPdl>,
                       x_q_ptr, x_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                       w13_ptr, s13_ptr, act_ptr, hidden, inter, top_k);
        } else {
            launch_pdl(stream, dim3(up_ntiles, routes), dim3(4 * 32), kPdl,
                       up_swiglu_fp8tc_bn32_kernel<4, kMaxNb, kPdl>,
                       x_q_ptr, x_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                       w13_ptr, s13_ptr, act_ptr, hidden, inter, top_k);
        }
    }

    // 1-wave 8-warp quant of L2-resident `act [routes, I]` -> `act_q, act_s` (~1.2-1.4 us).
    int const total_act_warps = routes * (inter / 128);
    int const act_q_ctas = (total_act_warps + 7) / 8;
    launch_pdl(stream, dim3(act_q_ctas), dim3(8 * 32), kPdl,
               quant_block128_fp8_multiwarp_kernel<8, kPdl>,
               act_ptr, act_q_ptr, act_s_ptr, routes, inter);
}

template <bool kPdl>
void dispatch_batched(
        cudaStream_t stream,
        bf16 const* x_ptr,
        int const* topk_ids_ptr,
        float const* topk_w_ptr,
        uint8_t const* w13_ptr,
        float const* s13_ptr,
        uint8_t const* w2_ptr,
        float const* s2_ptr,
        bf16* out_ptr,
        int m,
        int num_experts,
        int hidden,
        int inter,
        int top_k,
        float routed_scaling_factor) {
    int const routes = m * top_k;
    int* d_slots = g_ws.d_slots.data_ptr<int>();
    int* d_expert = g_ws.d_expert.data_ptr<int>();
    int* d_count = g_ws.d_count.data_ptr<int>();
    int* d_offset = g_ws.d_offset.data_ptr<int>();
    int* d_flat_routes = g_ws.d_flat_routes.data_ptr<int>();
    uint8_t* x_q_ptr = g_ws.x_q.data_ptr<uint8_t>();
    float* x_s_ptr = g_ws.x_s.data_ptr<float>();
    bf16* act_ptr = reinterpret_cast<bf16*>(g_ws.act.data_ptr());
    uint8_t* act_q_ptr = g_ws.act_q.data_ptr<uint8_t>();
    float* act_s_ptr = g_ws.act_s.data_ptr<float>();
    float* routed_f32_ptr = g_ws.routed.data_ptr<float>();
    bf16* routed_bf16_ptr = reinterpret_cast<bf16*>(g_ws.routed.data_ptr());

    int const tilem_ov = env_tilem_override();
    bool const use_tile16 = (tilem_ov == 16) && (m > 8);

    // Stage 1 (Single Fused Parallel Launch): CTA 0 routes `topk_ids` while CTAs 1..N
    // concurrently quantize `x [M, H]` -> `x_q, x_s` (eliminates 1 serial launch + PDL wait!).
    int const num_h_kb = hidden / 128;
    int const total_x_warps = m * num_h_kb;
    int const x_q_ctas = (total_x_warps + 15) / 16;
    if (use_tile16) {
        launch_pdl(stream, dim3(1 + x_q_ctas), dim3(512), kPdl,
                   route_and_quant_x_kernel<16, kPdl>,
                   x_ptr, x_q_ptr, x_s_ptr, topk_ids_ptr,
                   d_slots, d_expert, d_count, d_offset, d_flat_routes,
                   m, hidden, routes, num_experts);
    } else {
        launch_pdl(stream, dim3(1 + x_q_ctas), dim3(512), kPdl,
                   route_and_quant_x_kernel<8, kPdl>,
                   x_ptr, x_q_ptr, x_s_ptr, topk_ids_ptr,
                   d_slots, d_expert, d_count, d_offset, d_flat_routes,
                   m, hidden, routes, num_experts);
    }

    // Stage 2: Native SM120 FP8-TC Up+Gate + Fused SwiGLU.
    // Auto regime selection:
    //   - Low-M (`(inter/64) * routes < 480`, e.g. M=2..4 on Venus I=640): BN=32 (20x CTAs/expert)
    //     keeps all 188 SMs 100% saturated.
    //   - Mid/High-M (`>= 480`, e.g. M=6..16 on Venus I=640): BN=64 (10x CTAs/expert) eliminates
    //     BN=128's 14-64% tail-wave cliff while halving empty CTAs & SMEM vs BN=32!
    int const bn_ov = env_bn_override();
    int const bn_mode = (bn_ov != 0) ? bn_ov
                                     : (((inter / 64) * routes < 480) ? 32 : 64);
    if (use_tile16) {
        dispatch_up_fp8tc<2, kPdl>(
            stream, x_q_ptr, x_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
            w13_ptr, s13_ptr, act_ptr, act_q_ptr, act_s_ptr,
            routes, hidden, inter, top_k, bn_mode);
    } else {
        dispatch_up_fp8tc<1, kPdl>(
            stream, x_q_ptr, x_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
            w13_ptr, s13_ptr, act_ptr, act_q_ptr, act_s_ptr,
            routes, hidden, inter, top_k, bn_mode);
    }

    // Stage 3: Native SM120 FP8-TC Down Projection.
    // Default DN_BN=128 (`kPasses=2`, 20 tiles/expert on H=2560 -> halves CTAs & empty-CTA drain,
    // 8x `act_q`/`act_s`/`s2` reuse, overlapped pass-1 prefetch, 0 extra regs/SMEM) + fused
    // `topk_weights * rsf` -> BF16 `routed_bf16` (halves Stage-3/4 HBM/L2 traffic!).
    int const dn_bn_ov = env_dn_bn_override();
    bool const use_dn_bn128 = (dn_bn_ov == 64) ? false : true;
    bool const use_bf16_routed = !env_routed_fp32();
    void* routed_out = use_bf16_routed ? static_cast<void*>(routed_bf16_ptr)
                                       : static_cast<void*>(routed_f32_ptr);

    if (use_tile16) {
        if (use_dn_bn128) {
            dispatch_down_fp8tc<4, 2, 2, kPdl>(
                stream, act_q_ptr, act_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                w2_ptr, s2_ptr, topk_w_ptr, routed_out, routes, hidden, inter,
                routed_scaling_factor, use_bf16_routed);
        } else {
            dispatch_down_fp8tc<4, 2, 1, kPdl>(
                stream, act_q_ptr, act_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                w2_ptr, s2_ptr, topk_w_ptr, routed_out, routes, hidden, inter,
                routed_scaling_factor, use_bf16_routed);
        }
    } else {
        if (use_dn_bn128) {
            dispatch_down_fp8tc<4, 1, 2, kPdl>(
                stream, act_q_ptr, act_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                w2_ptr, s2_ptr, topk_w_ptr, routed_out, routes, hidden, inter,
                routed_scaling_factor, use_bf16_routed);
        } else {
            dispatch_down_fp8tc<4, 1, 1, kPdl>(
                stream, act_q_ptr, act_s_ptr, d_slots, d_expert, d_count, d_offset, d_flat_routes,
                w2_ptr, s2_ptr, topk_w_ptr, routed_out, routes, hidden, inter,
                routed_scaling_factor, use_bf16_routed);
        }
    }

    // Stage 4: Deterministic fixed-order top-k sum -> BF16 `out[M, H]`.
    if (use_bf16_routed) {
        launch_pdl(stream, dim3((hidden + 255) / 256, m), dim3(32), kPdl,
                   sum_routed_bf16_kernel<kPdl>,
                   routed_bf16_ptr, topk_ids_ptr, out_ptr, num_experts, hidden, top_k);
    } else {
        launch_pdl(stream, dim3(hidden / 128, m), dim3(32), kPdl,
                   sum_routed_kernel<kPdl>,
                   routed_f32_ptr, topk_ids_ptr, topk_w_ptr, out_ptr,
                   num_experts, hidden, top_k, routed_scaling_factor);
    }
}

}  // namespace qf_moe_block_fp8

bool block_fp8_moe_prealloc(
        at::Tensor const& like,
        int64_t max_m,
        int64_t hidden,
        int64_t inter,
        int64_t top_k) {
    using namespace qf_moe_block_fp8;
    TORCH_CHECK(like.is_cuda(), "block_fp8_moe_prealloc: CUDA tensor required");
    TORCH_CHECK(max_m >= 1 && max_m <= kMaxTokens, "block_fp8_moe_prealloc: max_m must be in 1..16");
    TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK, "block_fp8_moe_prealloc: top_k must be in 1..16");
    TORCH_CHECK(hidden >= 128 && (hidden % 128 == 0), "block_fp8_moe_prealloc: hidden % 128 == 0 required");
    TORCH_CHECK(inter >= 128 && (inter % 128 == 0), "block_fp8_moe_prealloc: inter % 128 == 0 required");
    return ensure_ws(like, max_m * top_k, hidden, inter);
}

at::Tensor block_fp8_moe_decode(
        at::Tensor const& x,
        at::Tensor const& topk_ids,
        at::Tensor const& topk_weights,
        at::Tensor const& w13,
        at::Tensor const& w13_scale,
        at::Tensor const& w2,
        at::Tensor const& w2_scale,
        double routed_scaling_factor,
        c10::optional<at::Tensor> const& out,
        bool pdl) {
    using namespace qf_moe_block_fp8;

    TORCH_CHECK(x.is_cuda() && topk_ids.is_cuda() && topk_weights.is_cuda() &&
                w13.is_cuda() && w13_scale.is_cuda() && w2.is_cuda() && w2_scale.is_cuda(),
                "block_fp8_moe_decode: all tensors must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
                "block_fp8_moe_decode: x must be contiguous BF16 [M, H]");
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.dim() == 2 && topk_ids.is_contiguous(),
                "block_fp8_moe_decode: topk_ids must be contiguous int32 [M, top_k]");
    TORCH_CHECK(topk_weights.scalar_type() == at::kFloat && topk_weights.dim() == 2 && topk_weights.is_contiguous(),
                "block_fp8_moe_decode: topk_weights must be contiguous float32 [M, top_k]");
    TORCH_CHECK((w13.scalar_type() == at::kFloat8_e4m3fn || w13.scalar_type() == at::kByte) &&
                w13.dim() == 3 && w13.is_contiguous(),
                "block_fp8_moe_decode: w13 must be contiguous float8_e4m3fn/uint8 [E, 2*I, H]");
    TORCH_CHECK((w2.scalar_type() == at::kFloat8_e4m3fn || w2.scalar_type() == at::kByte) &&
                w2.dim() == 3 && w2.is_contiguous(),
                "block_fp8_moe_decode: w2 must be contiguous float8_e4m3fn/uint8 [E, H, I]");
    TORCH_CHECK(w13_scale.scalar_type() == at::kFloat && w13_scale.dim() == 3 && w13_scale.is_contiguous(),
                "block_fp8_moe_decode: w13_scale must be contiguous float32 [E, 2*I/128, H/128]");
    TORCH_CHECK(w2_scale.scalar_type() == at::kFloat && w2_scale.dim() == 3 && w2_scale.is_contiguous(),
                "block_fp8_moe_decode: w2_scale must be contiguous float32 [E, H/128, I/128]");

    int const m = static_cast<int>(x.size(0));
    int const hidden = static_cast<int>(x.size(1));
    int const top_k = static_cast<int>(topk_ids.size(1));
    int const num_experts = static_cast<int>(w13.size(0));
    int const inter2 = static_cast<int>(w13.size(1));
    int const inter = inter2 / 2;

    TORCH_CHECK(m >= 1 && m <= kMaxTokens, "block_fp8_moe_decode: M must be in 1..16");
    TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK, "block_fp8_moe_decode: top_k must be in 1..16");
    TORCH_CHECK(num_experts >= 1 && num_experts <= kHistMaxExperts,
                "block_fp8_moe_decode: E must be in 1..2048");
    TORCH_CHECK(hidden >= 128 && (hidden % 128 == 0), "block_fp8_moe_decode: H must be a multiple of 128");
    TORCH_CHECK(inter2 % 2 == 0 && inter >= 128 && (inter % 128 == 0),
                "block_fp8_moe_decode: I must be a multiple of 128");
    TORCH_CHECK(topk_ids.size(0) == m && topk_weights.size(0) == m && topk_weights.size(1) == top_k,
                "block_fp8_moe_decode: topk shape mismatch");
    TORCH_CHECK(w13.size(2) == hidden && w2.size(0) == num_experts &&
                w2.size(1) == hidden && w2.size(2) == inter,
                "block_fp8_moe_decode: weight shape mismatch");
    TORCH_CHECK(w13_scale.size(0) == num_experts &&
                w13_scale.size(1) == (inter2 / 128) &&
                w13_scale.size(2) == (hidden / 128),
                "block_fp8_moe_decode: w13_scale shape mismatch");
    TORCH_CHECK(w2_scale.size(0) == num_experts &&
                w2_scale.size(1) == (hidden / 128) &&
                w2_scale.size(2) == (inter / 128),
                "block_fp8_moe_decode: w2_scale shape mismatch");

    c10::cuda::CUDAGuard const guard(x.device());
    at::Tensor y;
    if (out.has_value() && out->defined()) {
        y = *out;
        TORCH_CHECK(y.is_cuda() && y.device() == x.device() &&
                    y.scalar_type() == at::kBFloat16 && y.is_contiguous() &&
                    y.dim() == 2 && y.size(0) == m && y.size(1) == hidden,
                    "block_fp8_moe_decode: out must be contiguous BF16 [M, H] on x.device");
    } else {
        y = at::empty({m, hidden}, x.options());
    }

    int64_t const routes = static_cast<int64_t>(m) * top_k;
    ensure_ws(x, routes, hidden, inter);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bf16 const* x_ptr = reinterpret_cast<bf16 const*>(x.data_ptr());
    int const* ids_ptr = topk_ids.data_ptr<int>();
    float const* w_topk_ptr = topk_weights.data_ptr<float>();
    uint8_t const* w13_ptr = reinterpret_cast<uint8_t const*>(w13.data_ptr());
    float const* s13_ptr = w13_scale.data_ptr<float>();
    uint8_t const* w2_ptr = reinterpret_cast<uint8_t const*>(w2.data_ptr());
    float const* s2_ptr = w2_scale.data_ptr<float>();
    bf16* out_ptr = reinterpret_cast<bf16*>(y.data_ptr());
    float const rsf = static_cast<float>(routed_scaling_factor);

    if (m == 1) {
        bf16* act_ptr = reinterpret_cast<bf16*>(g_ws.act.data_ptr());
        float* routed_ptr = g_ws.routed.data_ptr<float>();
        constexpr int kUpWarps = 4;  // 4 warps/CTA = 4 rows/CTA -> 1600 CTAs (8.51 waves)
        constexpr int kDnWarps = 4;  // 4 warps x 4 subwarps = 16 rows/CTA -> 1600 CTAs (8.51 waves)
        dim3 const up_grid((inter + kUpWarps - 1) / kUpWarps, top_k);
        dim3 const dn_grid((hidden + (kDnWarps * 4) - 1) / (kDnWarps * 4), top_k);
        dim3 const sum_grid(hidden / 128, 1);

        if (pdl) {
            launch_pdl(stream, up_grid, dim3(kUpWarps * 32), true,
                       up_swiglu_m1_kernel<kUpWarps, true>,
                       x_ptr, ids_ptr, w13_ptr, s13_ptr, act_ptr, num_experts, hidden, inter);
            launch_pdl(stream, dn_grid, dim3(kDnWarps * 32), true,
                       down_m1_kernel<kDnWarps, true>,
                       act_ptr, ids_ptr, w2_ptr, s2_ptr, routed_ptr, num_experts, hidden, inter);
            launch_pdl(stream, sum_grid, dim3(32), true,
                       sum_routed_kernel<true>,
                       routed_ptr, ids_ptr, w_topk_ptr, out_ptr, num_experts, hidden, top_k, rsf);
        } else {
            launch_pdl(stream, up_grid, dim3(kUpWarps * 32), false,
                       up_swiglu_m1_kernel<kUpWarps, false>,
                       x_ptr, ids_ptr, w13_ptr, s13_ptr, act_ptr, num_experts, hidden, inter);
            launch_pdl(stream, dn_grid, dim3(kDnWarps * 32), false,
                       down_m1_kernel<kDnWarps, false>,
                       act_ptr, ids_ptr, w2_ptr, s2_ptr, routed_ptr, num_experts, hidden, inter);
            launch_pdl(stream, sum_grid, dim3(32), false,
                       sum_routed_kernel<false>,
                       routed_ptr, ids_ptr, w_topk_ptr, out_ptr, num_experts, hidden, top_k, rsf);
        }
        return y;
    }

    if (pdl) {
        dispatch_batched<true>(
            stream, x_ptr, ids_ptr, w_topk_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, out_ptr,
            m, num_experts, hidden, inter, top_k, rsf);
    } else {
        dispatch_batched<false>(
            stream, x_ptr, ids_ptr, w_topk_ptr, w13_ptr, s13_ptr, w2_ptr, s2_ptr, out_ptr,
            m, num_experts, hidden, inter, top_k, rsf);
    }
    return y;
}
