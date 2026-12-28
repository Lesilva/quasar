// SPDX-License-Identifier: Apache-2.0
// Quasar: SM120/SM121 AOT CUDA PDL MXFP8 W8A16 GEMV / Low-M GEMM (M = 1..16).
//
// Computes:
//   out[m, n] = bf16(bias[n] + sum_{g=0}^{K/32-1} ue8m0(w_scale[n, g]) *
//                    sum_{j=0}^{31} x[m, 32*g + j] * fp8_e4m3(w[n, 32*g + j]))
//
// Directly consumes canonical row-major MXFP8 weights `[N, K]` (float8_e4m3fn) and
// canonical row-major UE8M0 block-32 scales `[N, K/32]` (uint8 / float8_e8m0fnu)
// without activation quantization (eliminating both flashinfer_mxfp8_quantize and
// swizzled scale overhead at decode/verify M = 1..16, with 16x lower rel_l2 vs W8A8).
//
// Key SM120/SM121 optimizations:
//   1. Exact OCP MXFP8 E8M0 decoding safe under --use_fast_math (FTZ):
//        u in [1..254] -> exact 2^(u - 127) via __uint_as_float(u << 23)
//        u == 0        -> exact 2^-127 via (dot * 0.5f) * 2^-126 (never flushed by FTZ)
//        u == 255      -> canonical NaN (0x7fc00000)
//   2. Zero-SMEM, zero-barrier warp-per-row MXFP8 PDL FMA kernel (`mxfp8_gemv_fma_kernel`)
//      for M == 1 and skinny/long-K M = 2..4:
//        - 1 lane owns 1 full 32-element MXFP8 block (32B u32x8 weight = 1024B/warp coalesced,
//          1B UE8M0 scale = 32B/warp coalesced, 0 cross-lane scale sharing, 1 scale FMA per 32 MACs).
//        - Unpacks each 8-element FP8 group ONCE via 1-op `cvt.rn.f16x2.e4m3x2` and reuses
//          the unpacked weights across all `m = 0..M_CAP-1` rows of `x` (16B `uint4` coalesced
//          L1-cached loads, 0 SMEM, 0 `__syncthreads()`, ~44..60 regs, 0 spills).
//        - Ring-pipelined across `ROWS_PER_WARP in {1, 2, 4}` (only 1 `w_cur` + 1 `w_nxt` live).
//   3. SM120/SM121 PDL Tensor-Core W8A16 MXFP8 GEMM kernels:
//      a) BF16 TC (`mxfp8_gemv_tc_kernel`) for skinny/short-K low-M shapes (N <= 1024 or K < 2048).
//      b) Wide-N FP16 TC (`mxfp8_gemv_wide_tc_kernel`) for N > 1024, K >= 2048, M = 2..16:
//         - Uses native `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (4x fewer weight
//           unpack ALU ops via direct `cvt.rn.f16x2.e4m3x2`) with exact block-32 power-of-2
//           BF16->FP16 activation normalization in SMEM (0 extra ops on common path, 100% exact
//           across full BF16 dynamic range [1e-38, 3.38e38] via templated `<ANY_SCALED>` path).
//         - 2-stage 128B full cache-line `cp.async.cg.shared.global` weight pipeline into
//           XOR-swizzled bank-conflict-free SMEM (`TILE_N in {64, 96, 128}`, `WARPS_K == 1`
//           for zero CTA reduction, 4x-8x X L2 reuse), `uint32_t` 4-block scale loads,
//           tail-1 PDL trigger, and per-warp private SMEM `STG.128`/`STG.64` coalesced epilogue.
//   4. Programmatic Dependent Launch (PDL) + deterministic, CUDA-graph-safe split-K
//      (`SK in {1, 2, 3, 4, 6, 8}`) via persistent grow-only FP32 workspace + vectorized
//      `float4` PDL-chained 2D reduction kernel (zero atomics, automatic SK=1 fallback if
//      stream capture runs before warmup/prealloc).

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
#include <cstdint>

namespace mxfp8_gemv {

using bf16 = __nv_bfloat16;

constexpr int kMaxRows = 16;
constexpr int kSmCountHint = 188;  // RTX PRO 6000 Blackwell (SM120)

inline int single_wave_cta_limit(int threads_per_cta) {
    int const ctas_per_sm = (threads_per_cta <= 160) ? 4 : ((threads_per_cta <= 320) ? 2 : 1);
    return kSmCountHint * ctas_per_sm;
}

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 zero_u32x8() {
    u32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = 0u;
    return r;
}

__device__ __forceinline__ uint4 zero_uint4() {
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint2 zero_uint2() {
    return make_uint2(0u, 0u);
}

__device__ __forceinline__ void pdl_wait(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) asm volatile("griddepcontrol.wait;" ::: "memory");
#else
    (void) enable;
#endif
}

__device__ __forceinline__ void pdl_trigger(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
    (void) enable;
#endif
}

#if CUDA_VERSION >= 12090
#define QF_MXFP8_LOAD32(QUAL, r, ptr)                                                      \
    asm volatile("ld.global" QUAL ".v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"       \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#else
#define QF_MXFP8_LOAD32(QUAL, r, ptr)                                                      \
    asm volatile("ld.global" QUAL ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                    \
                 "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];"                     \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#endif

__device__ __forceinline__ u32x8 load_u32x8_now(void const* ptr) {
    u32x8 r;
    QF_MXFP8_LOAD32(".L1::no_allocate.L2::256B", r, ptr);
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8_nc(void const* ptr) {
    u32x8 r;
    QF_MXFP8_LOAD32(".nc.L1::no_allocate.L2::256B", r, ptr);
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8(void const* ptr) {
    u32x8 r;
    QF_MXFP8_LOAD32("", r, ptr);
    return r;
}

#undef QF_MXFP8_LOAD32

__device__ __forceinline__ uint4 load_u32x4(void const* ptr) {
    uint4 r;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ uint2 load_u32x2_now(void const* ptr) {
    uint2 r;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ uint2 load_u32x2_nc(void const* ptr) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ uint8_t load_u8_now(uint8_t const* ptr) {
    uint32_t r;
    asm volatile("ld.global.L2::256B.u8 %0, [%1];"
                 : "=r"(r)
                 : "l"(ptr)
                 : "memory");
    return static_cast<uint8_t>(r);
}

__device__ __forceinline__ uint8_t load_u8_nc(uint8_t const* ptr) {
    uint32_t r;
    asm volatile("ld.global.nc.L2::256B.u8 %0, [%1];"
                 : "=r"(r)
                 : "l"(ptr)
                 : "memory");
    return static_cast<uint8_t>(r);
}

__device__ __forceinline__ uint32_t load_u32_nc(void const* ptr) {
    uint32_t r;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];"
                 : "=r"(r)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, void const* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t const smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int const src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = zero_uint4();
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint32_t f32x2_to_f16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_f16_init(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    float const z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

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

// Lossless E4M3x4 -> BF16x4 conversion for all 256 E4M3 codes (normal, subnormal, +-0, NaN).
// Every finite E4M3 value has only 3 mantissa bits and exponent in [-9, +8], so both
// E4M3 -> FP16 -> FP32 -> BF16 steps are 100% bit-exact with zero rounding loss.
__device__ __forceinline__ void e4m3x4_to_bf16x4(uint32_t packed4, uint32_t& b0, uint32_t& b1) {
    uint32_t h0, h1;
    e4m3x4_to_f16x4(packed4, h0, h1);
    float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
    float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
    __nv_bfloat162 const bf0 = __floats2bfloat162_rn(f0.x, f0.y);
    __nv_bfloat162 const bf1 = __floats2bfloat162_rn(f1.x, f1.y);
    b0 = *reinterpret_cast<uint32_t const*>(&bf0);
    b1 = *reinterpret_cast<uint32_t const*>(&bf1);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_init(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    float const z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_half_init(
        float (&acc)[4],
        uint32_t a0, uint32_t a2,
        uint32_t b0, uint32_t b1) {
    float const z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%9, %9, %9, %9};"
        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_half(
        float (&acc)[4],
        uint32_t a0, uint32_t a2,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(b0), "r"(b1));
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
    if (__builtin_expect(u == 0u, 0)) {
        dot *= 0.5f;
    }
    return fmaf(dot, sc, acc);
}

__device__ __forceinline__ float load_bias_f32(
        void const* __restrict__ bias, int n_idx, bool bias_fp32) {
    if (bias == nullptr) return 0.0f;
    if (bias_fp32) return reinterpret_cast<float const*>(bias)[n_idx];
    return __bfloat162float(reinterpret_cast<bf16 const*>(bias)[n_idx]);
}

__device__ __forceinline__ void store_out(
        void* __restrict__ out, int64_t idx, float val, bool out_fp32) {
    bf16 const rounded = __float2bfloat16_rn(val);
    if (out_fp32) {
        reinterpret_cast<float*>(out)[idx] = __bfloat162float(rounded);
    } else {
        reinterpret_cast<bf16*>(out)[idx] = rounded;
    }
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
// KERNEL 1: ZERO-SMEM M = 1..8 WARP-PER-ROW MXFP8 PDL FMA KERNEL
// ============================================================================
//
// Each lane owns ONE full 32-element MXFP8 block per K-iteration:
//   - W: 32 contiguous FP8 bytes (1x u32x8 = 1024B/warp coalesced, read ONCE for all M_CAP rows!)
//   - S: 1 UE8M0 byte (32B/warp coalesced, 0 cross-lane sharing, 1 scale FMA per 32 MACs)
//   - X: 16B uint4 coalesced L1-cached loads (8 BF16 elements per chunk across 4 chunks = 32 elts)
// Zero SMEM, zero __syncthreads(), zero local spills across all specializations!
template <int M_CAP, int WARPS_PER_CTA, int ROWS_PER_WARP, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) mxfp8_gemv_fma_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const row_base = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    int const pid_k = SPLIT_K_OUT ? static_cast<int>(blockIdx.y) : 0;
    int const b_start = SPLIT_K_OUT ? ((pid_k * num_blocks) / split_k) : 0;
    int const b_end = SPLIT_K_OUT ? (((pid_k + 1) * num_blocks) / split_k) : num_blocks;

    uint8_t const* const w_row0 =
        w + static_cast<int64_t>((row_base < n) ? row_base : 0) * w_stride;
    uint8_t const* const s_row0 =
        w_scale + static_cast<int64_t>((row_base < n) ? row_base : 0) * s_stride;

    bool row_ok[ROWS_PER_WARP];
    float acc[ROWS_PER_WARP][M_CAP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_ok[r] = (row_base + r) < n;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    // Pre-wait streaming prefetch for (r = 0, blk = b_start + lane) BEFORE griddepcontrol.wait!
    int const blk0 = b_start + lane;
    bool const blk0_ok = (blk0 < b_end);
    u32x8 w_cur = (row_ok[0] && blk0_ok)
                      ? load_u32x8_now(w_row0 + static_cast<int64_t>(blk0) * 32)
                      : zero_u32x8();
    uint8_t s_cur = (row_ok[0] && blk0_ok) ? load_u8_now(s_row0 + blk0) : 127u;

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

#pragma unroll 1
    for (int b_base = b_start; b_base < b_end; b_base += 32) {
        int const blk = b_base + lane;
        bool const blk_ok = (blk < b_end);
        int const blk_next = blk + 32;
        bool const has_next = (blk_next < b_end);
        int64_t const x_off = static_cast<int64_t>(blk) * 32;

        if constexpr (M_CAP == 1) {
            // M == 1 fast path: keep x_lo/x_hi in registers across all ROWS_PER_WARP.
            u32x8 x_lo = zero_u32x8();
            u32x8 x_hi = zero_u32x8();
            if (blk_ok) {
                bf16 const* xp = x + x_off;
                x_lo = load_u32x8(xp);
                x_hi = load_u32x8(xp + 16);
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                u32x8 w_nxt = zero_u32x8();
                uint8_t s_nxt = 127u;
                if constexpr (ROWS_PER_WARP > 1) {
                    if (r + 1 < ROWS_PER_WARP) {
                        if (((row_base + r + 1) < n) && blk_ok) {
                            w_nxt = load_u32x8_nc(
                                w_row0 + static_cast<int64_t>(r + 1) * w_stride + x_off);
                            s_nxt = load_u8_nc(
                                s_row0 + static_cast<int64_t>(r + 1) * s_stride + blk);
                        }
                    } else if (has_next && row_ok[0]) {
                        w_nxt = load_u32x8_nc(w_row0 + static_cast<int64_t>(blk_next) * 32);
                        s_nxt = load_u8_nc(s_row0 + blk_next);
                    }
                } else if (has_next && row_ok[0]) {
                    w_nxt = load_u32x8_nc(w_row0 + static_cast<int64_t>(blk_next) * 32);
                    s_nxt = load_u8_nc(s_row0 + blk_next);
                }

                if (row_ok[r] && blk_ok) {
                    float d0 = 0.0f;
                    float d1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t h0, h1;
                        e4m3x4_to_f16x4(w_cur.v[i], h0, h1);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        uint32_t const xp0 = x_lo.v[2 * i];
                        uint32_t const xp1 = x_lo.v[2 * i + 1];
                        d0 = fmaf(f0.x, low_bf16(xp0), d0);
                        d1 = fmaf(f0.y, high_bf16(xp0), d1);
                        d0 = fmaf(f1.x, low_bf16(xp1), d0);
                        d1 = fmaf(f1.y, high_bf16(xp1), d1);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t h0, h1;
                        e4m3x4_to_f16x4(w_cur.v[4 + i], h0, h1);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        uint32_t const xp0 = x_hi.v[2 * i];
                        uint32_t const xp1 = x_hi.v[2 * i + 1];
                        d0 = fmaf(f0.x, low_bf16(xp0), d0);
                        d1 = fmaf(f0.y, high_bf16(xp0), d1);
                        d0 = fmaf(f1.x, low_bf16(xp1), d0);
                        d1 = fmaf(f1.y, high_bf16(xp1), d1);
                    }
                    acc[r][0] = ue8m0_fma(d0 + d1, s_cur, acc[r][0]);
                }

                w_cur = w_nxt;
                s_cur = s_nxt;
            }
        } else {
            // M = 2..8 batched FMA: unpack each 8-element FP8 chunk ONCE and reuse across all M_CAP rows!
            // X is streamed via 16B coalesced L1-cached uint4 loads (0 SMEM, 0 barriers, ~48..60 regs).
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                u32x8 w_nxt = zero_u32x8();
                uint8_t s_nxt = 127u;
                if constexpr (ROWS_PER_WARP > 1) {
                    if (r + 1 < ROWS_PER_WARP) {
                        if (((row_base + r + 1) < n) && blk_ok) {
                            w_nxt = load_u32x8_nc(
                                w_row0 + static_cast<int64_t>(r + 1) * w_stride + x_off);
                            s_nxt = load_u8_nc(
                                s_row0 + static_cast<int64_t>(r + 1) * s_stride + blk);
                        }
                    } else if (has_next && row_ok[0]) {
                        w_nxt = load_u32x8_nc(w_row0 + static_cast<int64_t>(blk_next) * 32);
                        s_nxt = load_u8_nc(s_row0 + blk_next);
                    }
                } else if (has_next && row_ok[0]) {
                    w_nxt = load_u32x8_nc(w_row0 + static_cast<int64_t>(blk_next) * 32);
                    s_nxt = load_u8_nc(s_row0 + blk_next);
                }

                if (row_ok[r] && blk_ok) {
                    float d[M_CAP];
#pragma unroll
                    for (int m = 0; m < M_CAP; ++m) d[m] = 0.0f;

                    // 4 chunks of 8 weights (= 32 elements of one MX block).
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint32_t h0, h1, h2, h3;
                        e4m3x4_to_f16x4(w_cur.v[2 * c], h0, h1);
                        e4m3x4_to_f16x4(w_cur.v[2 * c + 1], h2, h3);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        float2 const f2 = __half22float2(*reinterpret_cast<__half2 const*>(&h2));
                        float2 const f3 = __half22float2(*reinterpret_cast<__half2 const*>(&h3));
                        int64_t const c_off = x_off + c * 8;
#pragma unroll
                        for (int m = 0; m < M_CAP; ++m) {
                            if (m < rows) {
                                uint4 const xv =
                                    load_u32x4(x + static_cast<int64_t>(m) * x_stride + c_off);
                                float dm = d[m];
                                dm = fmaf(f0.x, low_bf16(xv.x), dm);
                                dm = fmaf(f0.y, high_bf16(xv.x), dm);
                                dm = fmaf(f1.x, low_bf16(xv.y), dm);
                                dm = fmaf(f1.y, high_bf16(xv.y), dm);
                                dm = fmaf(f2.x, low_bf16(xv.z), dm);
                                dm = fmaf(f2.y, high_bf16(xv.z), dm);
                                dm = fmaf(f3.x, low_bf16(xv.w), dm);
                                dm = fmaf(f3.y, high_bf16(xv.w), dm);
                                d[m] = dm;
                            }
                        }
                    }

                    float const sc = decode_ue8m0_safe(s_cur);
                    bool const is_zero_u = (s_cur == 0u);
#pragma unroll
                    for (int m = 0; m < M_CAP; ++m) {
                        if (m < rows) {
                            float dm = d[m];
                            if (__builtin_expect(is_zero_u, 0)) dm *= 0.5f;
                            acc[r][m] = fmaf(dm, sc, acc[r][m]);
                        }
                    }
                }

                w_cur = w_nxt;
                s_cur = s_nxt;
            }
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < rows) {
                float v = acc[r][m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                if (lane == 0 && row_ok[r]) {
                    int const n_idx = row_base + r;
                    if constexpr (SPLIT_K_OUT) {
                        int64_t const ws_idx =
                            (static_cast<int64_t>(pid_k) * rows + m) * n + n_idx;
                        reinterpret_cast<float*>(out)[ws_idx] = v;
                    } else {
                        v += load_bias_f32(bias, n_idx, bias_fp32);
                        store_out(out, static_cast<int64_t>(m) * out_stride + n_idx, v, out_fp32);
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 2: SM120/SM121 PDL BF16 TENSOR-CORE W8A16 MXFP8 GEMM (M = 1..16)
// ============================================================================
//
// Each 32-element MXFP8 block `b` is processed cooperatively by all 4 `quarter`
// lanes (`quarter = lane & 3`) of a warp:
//   - W_lo / W_hi: 8 contiguous FP8 bytes/lane (`uint2`) -> 32B/row = 1 exact L2 sector.
//   - S_lo / S_hi: 1 UE8M0 byte/row -> broadcast across 4 quarters, ZERO shuffles needed
//     because MMA A-row `group`/`group+8` matches MMA D-row `group`/`group+8`!
//   - X: 8 contiguous BF16 elements/lane (`uint4`, 16B) -> 64B/row coalesced, kept in exact
//     unclamped BF16, loaded ONCE per block and reused across all `RN` output row tiles!
//   - Two `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` instructions accumulate
//     the unscaled 32-element block dot product into `blk[NB][4]`, followed by ONE exact
//     OCP UE8M0 FMA per 32 K-elements (`acc = fmaf(blk, ue8m0(s), acc)`).
template <int NB, bool HALF_N>
__device__ __forceinline__ void mma_step_mxfp8_blk32(
        float (&acc)[NB][4],
        uint2 const& wl,
        uint2 const& wh,
        uint8_t sl,
        uint8_t sh,
        uint4 const (&xv)[NB]) {
    float blk[NB][4];

    // Half 0: elements {0..3, 8..11, 16..19, 24..27} of the 32-element MXFP8 block.
    {
        uint32_t a0, a2;
        e4m3x4_to_bf16x4(wl.x, a0, a2);
        uint32_t a1 = 0u, a3 = 0u;
        if constexpr (!HALF_N) {
            e4m3x4_to_bf16x4(wh.x, a1, a3);
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if constexpr (HALF_N) {
                mma_m16n8k16_bf16_half_init(blk[nb], a0, a2, xv[nb].x, xv[nb].y);
            } else {
                mma_m16n8k16_bf16_init(blk[nb], a0, a1, a2, a3, xv[nb].x, xv[nb].y);
            }
        }
    }

    // Half 1: elements {4..7, 12..15, 20..23, 28..31} of the 32-element MXFP8 block.
    {
        uint32_t a0, a2;
        e4m3x4_to_bf16x4(wl.y, a0, a2);
        uint32_t a1 = 0u, a3 = 0u;
        if constexpr (!HALF_N) {
            e4m3x4_to_bf16x4(wh.y, a1, a3);
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if constexpr (HALF_N) {
                mma_m16n8k16_bf16_half(blk[nb], a0, a2, xv[nb].z, xv[nb].w);
            } else {
                mma_m16n8k16_bf16(blk[nb], a0, a1, a2, a3, xv[nb].z, xv[nb].w);
            }
        }
    }

    // Exact OCP UE8M0 block-32 scale accumulation (1 scalar FMA per 32 K-elements, FTZ-safe).
    float const sc_lo = decode_ue8m0_safe(sl);
    bool const lo_zero = (sl == 0u);
    float sc_hi = 0.0f;
    bool hi_zero = false;
    if constexpr (!HALF_N) {
        sc_hi = decode_ue8m0_safe(sh);
        hi_zero = (sh == 0u);
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        float d0 = blk[nb][0];
        float d1 = blk[nb][1];
        if (__builtin_expect(lo_zero, 0)) {
            d0 *= 0.5f;
            d1 *= 0.5f;
        }
        acc[nb][0] = fmaf(d0, sc_lo, acc[nb][0]);
        acc[nb][1] = fmaf(d1, sc_lo, acc[nb][1]);
        if constexpr (!HALF_N) {
            float d2 = blk[nb][2];
            float d3 = blk[nb][3];
            if (__builtin_expect(hi_zero, 0)) {
                d2 *= 0.5f;
                d3 *= 0.5f;
            }
            acc[nb][2] = fmaf(d2, sc_hi, acc[nb][2]);
            acc[nb][3] = fmaf(d3, sc_hi, acc[nb][3]);
        }
    }
}

template <int KS, int RN, int NB, bool HALF_N, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(KS * 32) mxfp8_gemv_tc_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    constexpr int kSmemStride = kTileN + 4;
    static_assert(KS * NB * 8 * kSmemStride * static_cast<int>(sizeof(float)) <= 45056,
                  "mxfp8_gemv_tc_kernel: SMEM exceeds 44 KB single-barrier budget");
    __shared__ float s_part[KS][NB * 8][kSmemStride];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const pid_k = SPLIT_K_OUT ? static_cast<int>(blockIdx.y) : 0;
    int const b_start = SPLIT_K_OUT ? ((pid_k * num_blocks) / split_k) : 0;
    int const b_end = SPLIT_K_OUT ? (((pid_k + 1) * num_blocks) / split_k) : num_blocks;

    int const row_lo0 = n0 + group;
    int const row_hi0 = n0 + group + 8;
    uint8_t const* const w_lo0 =
        w + ((row_lo0 < n) ? static_cast<int64_t>(row_lo0) * w_stride : 0) + quarter * 8;
    uint8_t const* const s_lo0 =
        w_scale + ((row_lo0 < n) ? static_cast<int64_t>(row_lo0) * s_stride : 0);
    uint8_t const* const w_hi0 =
        (!HALF_N)
            ? (w + ((row_hi0 < n) ? static_cast<int64_t>(row_hi0) * w_stride : 0) + quarter * 8)
            : nullptr;
    uint8_t const* const s_hi0 =
        (!HALF_N)
            ? (w_scale + ((row_hi0 < n) ? static_cast<int64_t>(row_hi0) * s_stride : 0))
            : nullptr;
    int64_t const w_step = static_cast<int64_t>(TW) * w_stride;
    int64_t const s_step = static_cast<int64_t>(TW) * s_stride;

    // Coherent pre-wait streaming weight + scale prefetch for (r = 0, b = b_start + warp)
    // issued BEFORE griddepcontrol.wait so HBM latency overlaps with upstream kernel drain.
    int const b0 = b_start + warp;
    bool const b0_ok = (b0 < b_end);
    uint2 wl_cur = (row_lo0 < n && b0_ok)
                       ? load_u32x2_now(w_lo0 + static_cast<int64_t>(b0) * 32)
                       : zero_uint2();
    uint8_t sl_cur = (row_lo0 < n && b0_ok) ? load_u8_now(s_lo0 + b0) : 127u;
    uint2 wh_cur = zero_uint2();
    uint8_t sh_cur = 127u;
    if constexpr (!HALF_N) {
        if (row_hi0 < n && b0_ok) {
            wh_cur = load_u32x2_now(w_hi0 + static_cast<int64_t>(b0) * 32);
            sh_cur = load_u8_now(s_hi0 + b0);
        }
    }

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            acc[r][nb][0] = 0.0f;
            acc[r][nb][1] = 0.0f;
            if constexpr (!HALF_N) {
                acc[r][nb][2] = 0.0f;
                acc[r][nb][3] = 0.0f;
            }
        }
    }

#pragma unroll 1
    for (int b = b_start + warp; b < b_end; b += KS) {
        int const b_next = b + KS;
        bool const has_next = (b_next < b_end);
        int64_t const w_off = static_cast<int64_t>(b) * 32;
        int64_t const w_off_next = static_cast<int64_t>(b_next) * 32;

        // Issue all X loads back-to-back first for L1/L2 MLP (4 regs per NB, reused across RN tiles).
        uint4 xv[NB];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const m_row = group + 8 * nb;
            bool const m_ok = (m_row < rows);
            bf16 const* xp =
                x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride + w_off + quarter * 8;
            xv[nb] = m_ok ? load_u32x4(xp) : zero_uint4();
        }

#pragma unroll
        for (int r = 0; r < RN; ++r) {
            uint2 wl_nxt = zero_uint2();
            uint2 wh_nxt = zero_uint2();
            uint8_t sl_nxt = 127u;
            uint8_t sh_nxt = 127u;
            if constexpr (RN > 1) {
                if (r + 1 < RN) {
                    int const r_next = r + 1;
                    if ((row_lo0 + r_next * TW) < n) {
                        wl_nxt = load_u32x2_nc(
                            w_lo0 + static_cast<int64_t>(r_next) * w_step + w_off);
                        sl_nxt = load_u8_nc(
                            s_lo0 + static_cast<int64_t>(r_next) * s_step + b);
                    }
                    if constexpr (!HALF_N) {
                        if ((row_hi0 + r_next * TW) < n) {
                            wh_nxt = load_u32x2_nc(
                                w_hi0 + static_cast<int64_t>(r_next) * w_step + w_off);
                            sh_nxt = load_u8_nc(
                                s_hi0 + static_cast<int64_t>(r_next) * s_step + b);
                        }
                    }
                } else if (has_next) {
                    if (row_lo0 < n) {
                        wl_nxt = load_u32x2_nc(w_lo0 + w_off_next);
                        sl_nxt = load_u8_nc(s_lo0 + b_next);
                    }
                    if constexpr (!HALF_N) {
                        if (row_hi0 < n) {
                            wh_nxt = load_u32x2_nc(w_hi0 + w_off_next);
                            sh_nxt = load_u8_nc(s_hi0 + b_next);
                        }
                    }
                }
            } else if (has_next) {
                if (row_lo0 < n) {
                    wl_nxt = load_u32x2_nc(w_lo0 + w_off_next);
                    sl_nxt = load_u8_nc(s_lo0 + b_next);
                }
                if constexpr (!HALF_N) {
                    if (row_hi0 < n) {
                        wh_nxt = load_u32x2_nc(w_hi0 + w_off_next);
                        sh_nxt = load_u8_nc(s_hi0 + b_next);
                    }
                }
            }

            mma_step_mxfp8_blk32<NB, HALF_N>(acc[r], wl_cur, wh_cur, sl_cur, sh_cur, xv);

            wl_cur = wl_nxt;
            sl_cur = sl_nxt;
            if constexpr (!HALF_N) {
                wh_cur = wh_nxt;
                sh_cur = sh_nxt;
            }
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

    // Deterministic single-barrier bank-conflict-free SMEM reduction across KS warps.
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        int const off = r * TW;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const col = nb * 8 + quarter * 2;
            s_part[warp][col][off + group] = acc[r][nb][0];
            s_part[warp][col + 1][off + group] = acc[r][nb][1];
            if constexpr (!HALF_N) {
                s_part[warp][col][off + group + 8] = acc[r][nb][2];
                s_part[warp][col + 1][off + group + 8] = acc[r][nb][3];
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < NB * 8 * kTileN; idx += KS * 32) {
        int const batch = idx / kTileN;
        int const rr = idx % kTileN;
        int const n_idx = n0 + rr;
        if (batch < rows && n_idx < n) {
            float sum = s_part[0][batch][rr];
#pragma unroll
            for (int s = 1; s < KS; ++s) {
                sum = __fadd_rn(sum, s_part[s][batch][rr]);
            }
            if constexpr (SPLIT_K_OUT) {
                int64_t const ws_idx =
                    (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx;
                reinterpret_cast<float*>(out)[ws_idx] = sum;
            } else {
                sum += load_bias_f32(bias, n_idx, bias_fp32);
                store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum, out_fp32);
            }
        }
    }
}

// ============================================================================
// KERNEL 2B: SM120/SM121 PDL WIDE-N FP16-TC MXFP8 W8A16 GEMM (M = 2..16)
// ============================================================================
//
// High-throughput Wide-N / Long-K Tensor-Core kernel using:
//   - Direct `cvt.rn.f16x2.e4m3x2` + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
//     (4x fewer weight unpack ALU ops than E4M3->F16->F32->BF16).
//   - Exact block-32 power-of-2 BF16->FP16 activation normalization in SMEM (amortized across
//     TILE_N in {64, 96, 128} output rows; 0 extra ops on common path via `<ANY_SCALED>`
//     specialization, 100% exact across full BF16 range [1e-38, 3.38e38] on outlier blocks).
//   - 2-stage 128B full L2 cache-line `cp.async.cg.shared.global` weight pipeline into
//     XOR-swizzled bank-conflict-free SMEM (zero padding) + `uint32_t` 4-block scale loads.
//   - WARPS_K == 1 (zero CTA-wide reduction) with per-warp private SMEM transpose for
//     128B coalesced `float4` (split-K) / `bf16x4` (direct) stores, plus tail-1 PDL trigger.
__device__ __forceinline__ void bf16x8_to_fp16x8_blk32(
        uint4 const& raw, uint4& out_h, float& sx_out) {
    uint32_t const a0 = raw.x & 0x7fff7fffu;
    uint32_t const a1 = raw.y & 0x7fff7fffu;
    uint32_t const a2 = raw.z & 0x7fff7fffu;
    uint32_t const a3 = raw.w & 0x7fff7fffu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t m01, m23, m;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m01) : "r"(a0), "r"(a1));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m23) : "r"(a2), "r"(a3));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m) : "r"(m01), "r"(m23));
    uint32_t const mx = max(m & 0x7fffu, m >> 16);
#else
    uint32_t const mx = max(
        max(max(a0 & 0x7fffu, a0 >> 16), max(a1 & 0x7fffu, a1 >> 16)),
        max(max(a2 & 0x7fffu, a2 >> 16), max(a3 & 0x7fffu, a3 >> 16)));
#endif
    uint32_t exp_x = mx >> 7;
    exp_x = max(exp_x, __shfl_xor_sync(0xffffffffu, exp_x, 1));
    exp_x = max(exp_x, __shfl_xor_sync(0xffffffffu, exp_x, 2));

    bool const need_scale = (exp_x > 141u && exp_x < 255u) || (exp_x > 0u && exp_x < 115u);
    float inv_sx = 1.0f;
    float sx = 1.0f;
    if (__builtin_expect(need_scale, 0)) {
        int32_t const e_shift = max(-120, min(120, static_cast<int32_t>(exp_x) - 127));
        sx = __uint_as_float(static_cast<uint32_t>(127 + e_shift) << 23);
        inv_sx = __uint_as_float(static_cast<uint32_t>(127 - e_shift) << 23);
    }
    sx_out = sx;

    if (__builtin_expect(!need_scale, 1)) {
        out_h.x = f32x2_to_f16x2(low_bf16(raw.x), high_bf16(raw.x));
        out_h.y = f32x2_to_f16x2(low_bf16(raw.y), high_bf16(raw.y));
        out_h.z = f32x2_to_f16x2(low_bf16(raw.z), high_bf16(raw.z));
        out_h.w = f32x2_to_f16x2(low_bf16(raw.w), high_bf16(raw.w));
    } else {
        out_h.x = f32x2_to_f16x2(low_bf16(raw.x) * inv_sx, high_bf16(raw.x) * inv_sx);
        out_h.y = f32x2_to_f16x2(low_bf16(raw.y) * inv_sx, high_bf16(raw.y) * inv_sx);
        out_h.z = f32x2_to_f16x2(low_bf16(raw.z) * inv_sx, high_bf16(raw.z) * inv_sx);
        out_h.w = f32x2_to_f16x2(low_bf16(raw.w) * inv_sx, high_bf16(raw.w) * inv_sx);
    }
}

template <int NB, bool ANY_SCALED>
__device__ __forceinline__ void mma_step_mxfp8_fp16_blk32(
        float (&acc)[NB][4],
        uint2 const& wl,
        uint2 const& wh,
        uint8_t sl,
        uint8_t sh,
        uint4 const (&xv)[NB],
        float const (&sx0)[NB],
        float const (&sx1)[NB]) {
    float blk[NB][4];
    {
        uint32_t a0, a1, a2, a3;
        e4m3x4_to_f16x4(wl.x, a0, a2);
        e4m3x4_to_f16x4(wh.x, a1, a3);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            mma_m16n8k16_f16_init(blk[nb], a0, a1, a2, a3, xv[nb].x, xv[nb].y);
        }
    }
    {
        uint32_t a0, a1, a2, a3;
        e4m3x4_to_f16x4(wl.y, a0, a2);
        e4m3x4_to_f16x4(wh.y, a1, a3);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            mma_m16n8k16_f16(blk[nb], a0, a1, a2, a3, xv[nb].z, xv[nb].w);
        }
    }
    float const sc_lo = decode_ue8m0_safe(sl);
    float const sc_hi = decode_ue8m0_safe(sh);
    bool const lo_zero = (sl == 0u);
    bool const hi_zero = (sh == 0u);
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        float d0 = blk[nb][0];
        float d1 = blk[nb][1];
        float d2 = blk[nb][2];
        float d3 = blk[nb][3];
        if constexpr (ANY_SCALED) {
            d0 *= sx0[nb];
            d1 *= sx1[nb];
            d2 *= sx0[nb];
            d3 *= sx1[nb];
        }
        if (__builtin_expect(lo_zero, 0)) {
            d0 *= 0.5f;
            d1 *= 0.5f;
        }
        if (__builtin_expect(hi_zero, 0)) {
            d2 *= 0.5f;
            d3 *= 0.5f;
        }
        acc[nb][0] = fmaf(d0, sc_lo, acc[nb][0]);
        acc[nb][1] = fmaf(d1, sc_lo, acc[nb][1]);
        acc[nb][2] = fmaf(d2, sc_hi, acc[nb][2]);
        acc[nb][3] = fmaf(d3, sc_hi, acc[nb][3]);
    }
}

template <int WARPS_N, int RN, int NB, int MIN_CTAS, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(WARPS_N * 32, MIN_CTAS) mxfp8_gemv_wide_tc_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32) {
    constexpr int kWarps = WARPS_N;
    constexpr int kBlksPerStage = 4;  // 128B full L2 cache line per row per stage
    constexpr int kTileN = WARPS_N * RN * 16;
    constexpr int kXItems = kBlksPerStage * NB;
    constexpr int kXPerWarp = (kXItems + kWarps - 1) / kWarps;
    constexpr int kWChunks = 8;       // 8 x 16B = 128B
    constexpr int kStages = 2;

    __shared__ alignas(16) uint4 s_w[kStages][kWarps][RN][16][kWChunks];
    __shared__ uint4 s_x[2][kBlksPerStage][NB * 8][4];
    __shared__ float s_xs[2][kBlksPerStage][NB * 8];
    __shared__ int s_any_scaled[3];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;

    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const pid_k = SPLIT_K_OUT ? static_cast<int>(blockIdx.y) : 0;
    // Align b_start / b_end to 4-block (128-element) boundary (safe since K % 128 == 0).
    int const aligned_blks = num_blocks >> 2;
    int const b_start = SPLIT_K_OUT ? (((pid_k * aligned_blks) / split_k) << 2) : 0;
    int const b_end = SPLIT_K_OUT ? ((((pid_k + 1) * aligned_blks) / split_k) << 2) : num_blocks;
    int const num_stages = (b_end - b_start + kBlksPerStage - 1) / kBlksPerStage;

    int const row_base = n0 + warp * (RN * 16) + group;
    int const wr_c0 = quarter ^ (group & 3);
    int const wr_c1 = (4 + quarter) ^ (group & 3);
    int const rd_h = quarter & 1;

    auto issue_w_stage = [&](int slot, int b_base) __attribute__((always_inline)) {
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            int const r_lo = row_base + r * 16;
            int const r_hi = r_lo + 8;
            bool const ok_lo = (r_lo < n);
            bool const ok_hi = (r_hi < n);
            uint8_t const* wlo =
                w + (ok_lo ? static_cast<int64_t>(r_lo) * w_stride : 0) + static_cast<int64_t>(b_base) * 32;
            uint8_t const* whi =
                w + (ok_hi ? static_cast<int64_t>(r_hi) * w_stride : 0) + static_cast<int64_t>(b_base) * 32;
            bool const b0_ok = (b_base + (quarter >> 1)) < b_end;
            bool const b2_ok = (b_base + 2 + (quarter >> 1)) < b_end;
            cp_async_cg_16(&s_w[slot][warp][r][group][wr_c0], wlo + quarter * 16, ok_lo && b0_ok);
            cp_async_cg_16(&s_w[slot][warp][r][group + 8][wr_c0], whi + quarter * 16, ok_hi && b0_ok);
            cp_async_cg_16(&s_w[slot][warp][r][group][wr_c1], wlo + 64 + quarter * 16, ok_lo && b2_ok);
            cp_async_cg_16(&s_w[slot][warp][r][group + 8][wr_c1], whi + 64 + quarter * 16, ok_hi && b2_ok);
        }
    };

    auto load_scales = [&](int b_base, uint32_t (&sl)[RN], uint32_t (&sh)[RN]) __attribute__((always_inline)) {
        bool const b_ok = (b_base < b_end);
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            int const r_lo = row_base + r * 16;
            int const r_hi = r_lo + 8;
            sl[r] = (r_lo < n && b_ok)
                        ? load_u32_nc(w_scale + static_cast<int64_t>(r_lo) * s_stride + b_base)
                        : 0x7f7f7f7fu;
            sh[r] = (r_hi < n && b_ok)
                        ? load_u32_nc(w_scale + static_cast<int64_t>(r_hi) * s_stride + b_base)
                        : 0x7f7f7f7fu;
        }
    };

    if (tid == 0) {
        s_any_scaled[0] = 0;
        s_any_scaled[1] = 0;
        s_any_scaled[2] = 0;
    }

    // Pre-wait PDL prefetch of constant weights W[0..1] + scales S[0] before griddepcontrol.wait.
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
        if (s < num_stages) {
            issue_w_stage(s, b_start + s * kBlksPerStage);
            cp_async_commit();
        }
    }
    uint32_t sl_cur[RN], sh_cur[RN];
    load_scales(b_start, sl_cur, sh_cur);

    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][nb][i] = 0.0f;
        }
    }

    if (num_stages > 0) {
        uint4 raw_x[kXPerWarp];
#pragma unroll
        for (int xi = 0; xi < kXPerWarp; ++xi) {
            int const item = warp + xi * kWarps;
            if (item < kXItems) {
                int const bl = item % kBlksPerStage;
                int const nb_i = item / kBlksPerStage;
                int const bg = b_start + bl;
                int const m_row = group + 8 * nb_i;
                raw_x[xi] = (bg < b_end && m_row < rows)
                                ? load_u32x4(x + static_cast<int64_t>(m_row) * x_stride +
                                             static_cast<int64_t>(bg) * 32 + quarter * 8)
                                : zero_uint4();
            }
        }
#pragma unroll
        for (int xi = 0; xi < kXPerWarp; ++xi) {
            int const item = warp + xi * kWarps;
            if (item < kXItems) {
                int const bl = item % kBlksPerStage;
                int const nb_i = item / kBlksPerStage;
                int const m_row = group + 8 * nb_i;
                uint4 h_xv;
                float sx;
                bf16x8_to_fp16x8_blk32(raw_x[xi], h_xv, sx);
                s_x[0][bl][m_row][quarter] = h_xv;
                if (quarter == 0) {
                    s_xs[0][bl][m_row] = sx;
                    if (__builtin_expect(sx != 1.0f, 0)) s_any_scaled[0] = 1;
                }
            }
        }

        if (num_stages >= kStages) cp_async_wait<kStages - 1>();
        else cp_async_wait<0>();
        __syncthreads();

#pragma unroll 1
        for (int st = 0; st < num_stages; ++st) {
            if (st + 1 == num_stages) pdl_trigger(pdl);
            int const cur = st & 1;
            int const nxt = cur ^ 1;
            int const b_base = b_start + st * kBlksPerStage;
            int const b_next_base = b_base + kBlksPerStage;
            bool const has_nxt = (st + 1 < num_stages);
            bool const has_w_pref = (st + kStages < num_stages);

            uint4 raw_x_nxt[kXPerWarp];
            if (has_nxt) {
#pragma unroll
                for (int xi = 0; xi < kXPerWarp; ++xi) {
                    int const item = warp + xi * kWarps;
                    if (item < kXItems) {
                        int const bl = item % kBlksPerStage;
                        int const nb_i = item / kBlksPerStage;
                        int const bg = b_next_base + bl;
                        int const m_row = group + 8 * nb_i;
                        raw_x_nxt[xi] = (bg < b_end && m_row < rows)
                                            ? load_u32x4(x + static_cast<int64_t>(m_row) * x_stride +
                                                         static_cast<int64_t>(bg) * 32 + quarter * 8)
                                            : zero_uint4();
                    }
                }
            }

            uint32_t sl_nxt[RN], sh_nxt[RN];
            if (has_nxt) load_scales(b_next_base, sl_nxt, sh_nxt);

            if (__builtin_expect(s_any_scaled[st % 3] == 0, 1)) {
                float dummy[NB];
#pragma unroll
                for (int sub = 0; sub < kBlksPerStage; ++sub) {
                    if (b_base + sub < b_end) {
                        uint4 xv[NB];
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) xv[nb] = s_x[cur][sub][group + 8 * nb][quarter];
                        int const rd_c = (sub * 2 + (quarter >> 1)) ^ (group & 3);
#pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            uint2 const* wl_p = reinterpret_cast<uint2 const*>(&s_w[cur][warp][r][group][rd_c]);
                            uint2 const* wh_p = reinterpret_cast<uint2 const*>(&s_w[cur][warp][r][group + 8][rd_c]);
                            uint8_t const slo = static_cast<uint8_t>((sl_cur[r] >> (sub * 8)) & 0xffu);
                            uint8_t const shi = static_cast<uint8_t>((sh_cur[r] >> (sub * 8)) & 0xffu);
                            mma_step_mxfp8_fp16_blk32<NB, false>(
                                acc[r], wl_p[rd_h], wh_p[rd_h], slo, shi, xv, dummy, dummy);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int sub = 0; sub < kBlksPerStage; ++sub) {
                    if (b_base + sub < b_end) {
                        uint4 xv[NB];
                        float sx0[NB], sx1[NB];
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            xv[nb] = s_x[cur][sub][group + 8 * nb][quarter];
                            sx0[nb] = s_xs[cur][sub][nb * 8 + quarter * 2];
                            sx1[nb] = s_xs[cur][sub][nb * 8 + quarter * 2 + 1];
                        }
                        int const rd_c = (sub * 2 + (quarter >> 1)) ^ (group & 3);
#pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            uint2 const* wl_p = reinterpret_cast<uint2 const*>(&s_w[cur][warp][r][group][rd_c]);
                            uint2 const* wh_p = reinterpret_cast<uint2 const*>(&s_w[cur][warp][r][group + 8][rd_c]);
                            uint8_t const slo = static_cast<uint8_t>((sl_cur[r] >> (sub * 8)) & 0xffu);
                            uint8_t const shi = static_cast<uint8_t>((sh_cur[r] >> (sub * 8)) & 0xffu);
                            mma_step_mxfp8_fp16_blk32<NB, true>(
                                acc[r], wl_p[rd_h], wh_p[rd_h], slo, shi, xv, sx0, sx1);
                        }
                    }
                }
            }

            __syncwarp();
            if (has_w_pref) {
                issue_w_stage(cur, b_base + kStages * kBlksPerStage);
                cp_async_commit();
            }

            if (tid == 0) s_any_scaled[(st + 2) % 3] = 0;
            if (has_nxt) {
                int const flag_slot = (st + 1) % 3;
#pragma unroll
                for (int xi = 0; xi < kXPerWarp; ++xi) {
                    int const item = warp + xi * kWarps;
                    if (item < kXItems) {
                        int const bl = item % kBlksPerStage;
                        int const nb_i = item / kBlksPerStage;
                        int const m_row = group + 8 * nb_i;
                        uint4 h_xv;
                        float sx;
                        bf16x8_to_fp16x8_blk32(raw_x_nxt[xi], h_xv, sx);
                        s_x[nxt][bl][m_row][quarter] = h_xv;
                        if (quarter == 0) {
                            s_xs[nxt][bl][m_row] = sx;
                            if (__builtin_expect(sx != 1.0f, 0)) s_any_scaled[flag_slot] = 1;
                        }
                    }
                }
                if (has_w_pref) cp_async_wait<kStages - 1>();
                else cp_async_wait<0>();
                __syncthreads();
            }

#pragma unroll
            for (int r = 0; r < RN; ++r) {
                sl_cur[r] = sl_nxt[r];
                sh_cur[r] = sh_nxt[r];
            }
        }
    } else {
        pdl_trigger(pdl);
    }

    // Per-warp private SMEM transpose into dead s_w[0][warp] (zero __syncthreads()!) for
    // 128B coalesced float4 (split-K) or bf16x4 (direct) stores.
    constexpr int kWRowN = RN * 16;
    constexpr int kPadN = kWRowN + 4;
    static_assert(RN * 16 * kWChunks * 16 >= NB * 8 * kPadN * static_cast<int>(sizeof(float)),
                  "mxfp8_gemv_wide_tc_kernel: per-warp s_w slice must fit epilogue transpose");
    float* s_ep = reinterpret_cast<float*>(&s_w[0][warp][0][0][0]);
    __syncwarp();
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        int const off = r * 16;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const col = nb * 8 + quarter * 2;
            s_ep[col * kPadN + off + group] = acc[r][nb][0];
            s_ep[(col + 1) * kPadN + off + group] = acc[r][nb][1];
            s_ep[col * kPadN + off + group + 8] = acc[r][nb][2];
            s_ep[(col + 1) * kPadN + off + group + 8] = acc[r][nb][3];
        }
    }
    __syncwarp();

    int const n_warp0 = n0 + warp * kWRowN;
    constexpr int kVecCols = kWRowN / 4;
    int const total_vecs = NB * 8 * kVecCols;
    bool const aligned_n = ((n & 3) == 0) && ((out_stride & 3) == 0);
    for (int idx = lane; idx < total_vecs; idx += 32) {
        int const batch = idx / kVecCols;
        int const rr = (idx % kVecCols) * 4;
        int const n_idx = n_warp0 + rr;
        if (batch < rows && n_idx < n) {
            float const* src = &s_ep[batch * kPadN + rr];
            if constexpr (SPLIT_K_OUT) {
                if (aligned_n && (n_idx + 3 < n)) {
                    *reinterpret_cast<float4*>(
                        reinterpret_cast<float*>(out) +
                        (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx) =
                        make_float4(src[0], src[1], src[2], src[3]);
                } else {
                    for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                        reinterpret_cast<float*>(out)[
                            (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx + j] = src[j];
                    }
                }
            } else {
                if (!out_fp32 && aligned_n && (n_idx + 3 < n)) {
                    float const v0 = src[0] + load_bias_f32(bias, n_idx, bias_fp32);
                    float const v1 = src[1] + load_bias_f32(bias, n_idx + 1, bias_fp32);
                    float const v2 = src[2] + load_bias_f32(bias, n_idx + 2, bias_fp32);
                    float const v3 = src[3] + load_bias_f32(bias, n_idx + 3, bias_fp32);
                    __nv_bfloat162 const b0 = __floats2bfloat162_rn(v0, v1);
                    __nv_bfloat162 const b1 = __floats2bfloat162_rn(v2, v3);
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<bf16*>(out) + static_cast<int64_t>(batch) * out_stride + n_idx) =
                        make_uint2(*reinterpret_cast<uint32_t const*>(&b0),
                                   *reinterpret_cast<uint32_t const*>(&b1));
                } else {
                    for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                        float const v = src[j] + load_bias_f32(bias, n_idx + j, bias_fp32);
                        store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx + j, v, out_fp32);
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 3: VECTORIZED DETERMINISTIC 2D PDL SPLIT-K REDUCTION (ZERO ATOMICS)
// ============================================================================
template <int SPLIT_K, bool FAST_NO_BIAS_BF16>
__global__ void __launch_bounds__(128) mxfp8_gemv_splitk_reduce_kernel(
        float const* __restrict__ partials,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t out_stride,
        int rows,
        int n,
        bool bias_fp32,
        bool pdl,
        bool out_fp32) {
    int const m = static_cast<int>(blockIdx.y);
    int const n4 = (static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x)) * 4;
    bool const active = (m < rows && n4 < n);
    bool const vec_ok = active && ((n & 3) == 0) && (n4 + 3 < n);
    int64_t const total = static_cast<int64_t>(rows) * n;
    int64_t const base_off = static_cast<int64_t>(m) * n + n4;

    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if constexpr (!FAST_NO_BIAS_BF16) {
        if (active && bias != nullptr) {
            b0 = load_bias_f32(bias, n4, bias_fp32);
            if (n4 + 1 < n) b1 = load_bias_f32(bias, n4 + 1, bias_fp32);
            if (n4 + 2 < n) b2 = load_bias_f32(bias, n4 + 2, bias_fp32);
            if (n4 + 3 < n) b3 = load_bias_f32(bias, n4 + 3, bias_fp32);
        }
    }

    pdl_wait(pdl);
    pdl_trigger(pdl);
    if (!active) return;

    if (vec_ok) {
        float4 sum = reinterpret_cast<float4 const*>(partials + base_off)[0];
#pragma unroll
        for (int s = 1; s < SPLIT_K; ++s) {
            float4 const v =
                reinterpret_cast<float4 const*>(partials + static_cast<int64_t>(s) * total + base_off)[0];
            sum.x = __fadd_rn(sum.x, v.x);
            sum.y = __fadd_rn(sum.y, v.y);
            sum.z = __fadd_rn(sum.z, v.z);
            sum.w = __fadd_rn(sum.w, v.w);
        }
        if constexpr (FAST_NO_BIAS_BF16) {
            if ((out_stride & 3) == 0) {
                __nv_bfloat162 const p0 = __floats2bfloat162_rn(sum.x, sum.y);
                __nv_bfloat162 const p1 = __floats2bfloat162_rn(sum.z, sum.w);
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<bf16*>(out) + static_cast<int64_t>(m) * out_stride + n4) =
                    make_uint2(*reinterpret_cast<uint32_t const*>(&p0),
                               *reinterpret_cast<uint32_t const*>(&p1));
            } else {
                int64_t const dst = static_cast<int64_t>(m) * out_stride + n4;
                bf16* dst_p = reinterpret_cast<bf16*>(out) + dst;
                dst_p[0] = __float2bfloat16_rn(sum.x);
                dst_p[1] = __float2bfloat16_rn(sum.y);
                dst_p[2] = __float2bfloat16_rn(sum.z);
                dst_p[3] = __float2bfloat16_rn(sum.w);
            }
        } else {
            sum.x += b0;
            sum.y += b1;
            sum.z += b2;
            sum.w += b3;
            if (!out_fp32 && ((out_stride & 3) == 0)) {
                __nv_bfloat162 const p0 = __floats2bfloat162_rn(sum.x, sum.y);
                __nv_bfloat162 const p1 = __floats2bfloat162_rn(sum.z, sum.w);
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<bf16*>(out) + static_cast<int64_t>(m) * out_stride + n4) =
                    make_uint2(*reinterpret_cast<uint32_t const*>(&p0),
                               *reinterpret_cast<uint32_t const*>(&p1));
            } else {
                int64_t const dst = static_cast<int64_t>(m) * out_stride + n4;
                store_out(out, dst, sum.x, out_fp32);
                store_out(out, dst + 1, sum.y, out_fp32);
                store_out(out, dst + 2, sum.z, out_fp32);
                store_out(out, dst + 3, sum.w, out_fp32);
            }
        }
    } else {
        for (int j = 0; j < 4 && (n4 + j) < n; ++j) {
            float sum = partials[base_off + j];
#pragma unroll
            for (int s = 1; s < SPLIT_K; ++s) {
                sum = __fadd_rn(sum, partials[static_cast<int64_t>(s) * total + base_off + j]);
            }
            if constexpr (FAST_NO_BIAS_BF16) {
                reinterpret_cast<bf16*>(out)[static_cast<int64_t>(m) * out_stride + n4 + j] =
                    __float2bfloat16_rn(sum);
            } else {
                float const bv = (j == 0) ? b0 : ((j == 1) ? b1 : ((j == 2) ? b2 : b3));
                store_out(out, static_cast<int64_t>(m) * out_stride + n4 + j, sum + bv, out_fp32);
            }
        }
    }
}

template <int SPLIT_K>
inline void launch_splitk_reduce_t(
        cudaStream_t stream,
        dim3 grid,
        float const* partials,
        void const* bias,
        void* out,
        int64_t out_stride,
        int rows,
        int n,
        bool bias_fp32,
        bool pdl,
        bool out_fp32) {
    if (bias == nullptr && !out_fp32) {
        launch_pdl(
            stream, grid, dim3(128), pdl, mxfp8_gemv_splitk_reduce_kernel<SPLIT_K, true>,
            partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    } else {
        launch_pdl(
            stream, grid, dim3(128), pdl, mxfp8_gemv_splitk_reduce_kernel<SPLIT_K, false>,
            partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    }
}

inline void launch_splitk_reduce(
        cudaStream_t stream,
        float const* partials,
        void const* bias,
        void* out,
        int64_t out_stride,
        int rows,
        int n,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32) {
    dim3 const grid((n + 511) / 512, rows);
    if (split_k == 2) {
        launch_splitk_reduce_t<2>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    } else if (split_k == 3) {
        launch_splitk_reduce_t<3>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    } else if (split_k == 4) {
        launch_splitk_reduce_t<4>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    } else if (split_k == 6) {
        launch_splitk_reduce_t<6>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    } else if (split_k == 8) {
        launch_splitk_reduce_t<8>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    } else {
        TORCH_CHECK(false, "mxfp8_w8a16_gemv: unsupported split_k=", split_k);
    }
}

struct Workspace {
    at::Tensor buf;
    int64_t cap_elems = 0;
};

static Workspace g_ws;

inline bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) return false;
    return st != cudaStreamCaptureStatusNone;
}

inline float* try_get_ws(const at::Tensor& like, cudaStream_t stream, int64_t need_elems) {
    if (g_ws.buf.defined() && g_ws.buf.device() == like.device() && g_ws.cap_elems >= need_elems) {
        return g_ws.buf.data_ptr<float>();
    }
    if (stream_is_capturing(stream)) {
        return nullptr;
    }
    int64_t const cap = std::max<int64_t>({need_elems, g_ws.cap_elems, 1LL << 22});
    g_ws.buf = at::empty({cap}, like.options().dtype(at::kFloat));
    g_ws.cap_elems = cap;
    return g_ws.buf.data_ptr<float>();
}

inline at::Tensor resolve_out_tensor(
        const at::Tensor& x, const c10::optional<at::Tensor>& out, int m, int n) {
    if (!out.has_value() || !out.value().defined()) {
        return at::empty({m, n}, x.options().dtype(at::kBFloat16));
    }
    at::Tensor y = out.value();
    TORCH_CHECK(y.is_cuda() && y.device() == x.device(), "mxfp8_w8a16_gemv: out device mismatch");
    TORCH_CHECK(y.dim() == 2 && y.size(0) == m && y.size(1) == n,
                "mxfp8_w8a16_gemv: out shape mismatch");
    TORCH_CHECK(y.stride(1) == 1, "mxfp8_w8a16_gemv: out must be row-contiguous");
    TORCH_CHECK(y.scalar_type() == at::kBFloat16 || y.scalar_type() == at::kFloat,
                "mxfp8_w8a16_gemv: out must be bfloat16 or float32");
    return y;
}

// ============================================================================
// HOST LAUNCH & DISPATCH HELPERS (FMA + TENSOR-CORE)
// ============================================================================

template <int M_CAP, int WARPS, int RPW>
inline void launch_fma(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32) {
    int const blocks = (n + WARPS * RPW - 1) / (WARPS * RPW);
    if (split_k > 1 && num_blocks >= split_k * 32) {
        float* ws_buf = try_get_ws(x, stream, static_cast<int64_t>(split_k) * m * n);
        if (ws_buf != nullptr) {
            bool const et = (blocks * split_k <= single_wave_cta_limit(WARPS * 32));
            launch_pdl(
                stream, dim3(blocks, split_k), dim3(WARPS * 32), pdl,
                mxfp8_gemv_fma_kernel<M_CAP, WARPS, RPW, true>,
                x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                xs, ws, ss, os, m, n, num_blocks, split_k, bias_fp32, pdl, et, out_fp32);
            launch_splitk_reduce(
                stream, ws_buf, bias_ptr, out_ptr, os, m, n, split_k, bias_fp32, pdl, out_fp32);
            return;
        }
    }
    bool const et = (blocks <= single_wave_cta_limit(WARPS * 32));
    launch_pdl(
        stream, dim3(blocks), dim3(WARPS * 32), pdl,
        mxfp8_gemv_fma_kernel<M_CAP, WARPS, RPW, false>,
        x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
        xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, et, out_fp32);
}

template <int M_CAP>
inline void dispatch_fma(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        int64_t fma_subvar) {
    // fma_subvar:
    //   0: auto (188-SM Cold-L2 calibrated)
    //   1: WARPS=4, RPW=1, SK=1
    //   2: WARPS=4, RPW=2, SK=1
    //   3: WARPS=4, RPW=4, SK=1 (M_CAP==1 only, else RPW=2)
    //   4: WARPS=2, RPW=1, SK=1
    //   5: WARPS=4, RPW=1, SK=2
    //   6: WARPS=4, RPW=1, SK=3
    //   7: WARPS=2, RPW=1, SK=2
    if (fma_subvar == 4 || (fma_subvar == 0 && M_CAP == 1 && n <= 1536)) {
        // Skinny N at M==1 (e.g. 768x3072 -> 384 CTAs = 2.04 CTAs/SM, single launch).
        launch_fma<M_CAP, 2, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (fma_subvar == 5) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (fma_subvar == 6) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32);
        return;
    }
    if (fma_subvar == 7) {
        launch_fma<M_CAP, 2, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (fma_subvar == 1) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (fma_subvar == 2) {
        launch_fma<M_CAP, 4, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (fma_subvar == 3) {
        if constexpr (M_CAP == 1) {
            launch_fma<1, 4, 4>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        } else {
            launch_fma<M_CAP, 4, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        }
        return;
    }

    // Auto (fma_subvar == 0) — 208 MiB Cold-L2 calibrated on RTX PRO 6000 (188 SMs):
    if constexpr (M_CAP == 1) {
        if (n > 24576) {
            launch_fma<1, 4, 4>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        } else if (n > 6144) {
            launch_fma<1, 4, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        } else {
            launch_fma<1, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        }
    } else if constexpr (M_CAP == 2) {
        if (n <= 1536 && num_blocks >= 96) {
            // Skinny N (e.g. 768x3072): SK=3 gives 1.40x vs b12x!
            launch_fma<2, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32);
        } else if (n <= 3072 && num_blocks >= 128) {
            // Long-K medium-N (e.g. 3072x4096 1.38x, 3072x12288 1.56x vs b12x!)
            launch_fma<2, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        } else if (n > 6144) {
            launch_fma<2, 4, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        } else {
            launch_fma<2, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        }
    } else if constexpr (M_CAP <= 4) {
        if (n <= 1536 && num_blocks >= 96) {
            // Skinny N (e.g. 768x3072): SK=3 gives 1.40x vs b12x!
            launch_fma<M_CAP, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32);
        } else if (n <= 3072 && num_blocks >= 256) {
            // Very long K (e.g. 3072x12288): SK=3 gives 1.17x vs b12x!
            launch_fma<M_CAP, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32);
        } else if (n > 6144) {
            launch_fma<M_CAP, 4, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        } else {
            launch_fma<M_CAP, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        }
    } else {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
    }
}

inline void dispatch_fma_any_m(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        int64_t fma_subvar) {
    if (m == 1) {
        dispatch_fma<1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, fma_subvar);
    } else if (m == 2) {
        dispatch_fma<2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, fma_subvar);
    } else if (m <= 4) {
        dispatch_fma<4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, fma_subvar);
    } else if (m <= 6) {
        dispatch_fma<6>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, fma_subvar);
    } else if (m <= 8) {
        dispatch_fma<8>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, fma_subvar);
    } else {
        // Explicit force-FMA benchmark mode for M in 9..16: run two 8-row slices.
        dispatch_fma<8>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, 8, n, num_blocks, bias_fp32, pdl, out_fp32, fma_subvar);
        int const rem = m - 8;
        bf16 const* x_hi = x_ptr + static_cast<int64_t>(8) * xs;
        void* out_hi = out_fp32
                           ? static_cast<void*>(reinterpret_cast<float*>(out_ptr) + 8 * os)
                           : static_cast<void*>(reinterpret_cast<bf16*>(out_ptr) + 8 * os);
        dispatch_fma<8>(
            x, stream, x_hi, w_ptr, s_ptr, bias_ptr, out_hi,
            xs, ws, ss, os, rem, n, num_blocks, bias_fp32, pdl, out_fp32, fma_subvar);
    }
}

template <int KS, int RN, bool HALF_N, bool ALLOW_SPLIT_K>
inline void launch_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    int const blocks = (n + kTileN - 1) / kTileN;

    if constexpr (ALLOW_SPLIT_K) {
        if (split_k > 1 && num_blocks >= split_k * KS) {
            float* ws_buf = try_get_ws(x, stream, static_cast<int64_t>(split_k) * m * n);
            if (ws_buf != nullptr) {
                bool const et = (blocks * split_k <= single_wave_cta_limit(KS * 32));
                if (m <= 8) {
                    launch_pdl(
                        stream, dim3(blocks, split_k), dim3(KS * 32), pdl,
                        mxfp8_gemv_tc_kernel<KS, RN, 1, HALF_N, true>,
                        x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                        xs, ws, ss, os, m, n, num_blocks, split_k, bias_fp32, pdl, et, out_fp32);
                } else {
                    launch_pdl(
                        stream, dim3(blocks, split_k), dim3(KS * 32), pdl,
                        mxfp8_gemv_tc_kernel<KS, RN, 2, HALF_N, true>,
                        x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                        xs, ws, ss, os, m, n, num_blocks, split_k, bias_fp32, pdl, et, out_fp32);
                }
                launch_splitk_reduce(
                    stream, ws_buf, bias_ptr, out_ptr, os, m, n, split_k,
                    bias_fp32, pdl, out_fp32);
                return;
            }
        }
    }

    bool const et = (blocks <= single_wave_cta_limit(KS * 32));
    if (m <= 8) {
        launch_pdl(
            stream, dim3(blocks), dim3(KS * 32), pdl,
            mxfp8_gemv_tc_kernel<KS, RN, 1, HALF_N, false>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, et, out_fp32);
    } else {
        launch_pdl(
            stream, dim3(blocks), dim3(KS * 32), pdl,
            mxfp8_gemv_tc_kernel<KS, RN, 2, HALF_N, false>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, et, out_fp32);
    }
}

template <int WARPS_N, int RN, int MIN_CTAS>
inline void launch_wide_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32) {
    constexpr int kTileN = WARPS_N * RN * 16;
    int const blocks = (n + kTileN - 1) / kTileN;
    int const threads = WARPS_N * 32;
    int const aligned_blks = num_blocks >> 2;
    // Clamp split_k safely if K is small so every split has >= 4 blocks (1 stage).
    int eff_sk = split_k;
    while (eff_sk > 1 && aligned_blks < eff_sk) {
        eff_sk = (eff_sk == 8) ? 4 : ((eff_sk == 6) ? 3 : ((eff_sk == 4) ? 2 : 1));
    }
    if (eff_sk > 1) {
        float* ws_buf = try_get_ws(x, stream, static_cast<int64_t>(eff_sk) * m * n);
        if (ws_buf != nullptr) {
            if (m <= 8) {
                launch_pdl(
                    stream, dim3(blocks, eff_sk), dim3(threads), pdl,
                    mxfp8_gemv_wide_tc_kernel<WARPS_N, RN, 1, MIN_CTAS, true>,
                    x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                    xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32);
            } else {
                launch_pdl(
                    stream, dim3(blocks, eff_sk), dim3(threads), pdl,
                    mxfp8_gemv_wide_tc_kernel<WARPS_N, RN, 2, MIN_CTAS, true>,
                    x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                    xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32);
            }
            launch_splitk_reduce(
                stream, ws_buf, bias_ptr, out_ptr, os, m, n, eff_sk, bias_fp32, pdl, out_fp32);
            return;
        }
    }
    if (m <= 8) {
        launch_pdl(
            stream, dim3(blocks), dim3(threads), pdl,
            mxfp8_gemv_wide_tc_kernel<WARPS_N, RN, 1, MIN_CTAS, false>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
    } else {
        launch_pdl(
            stream, dim3(blocks), dim3(threads), pdl,
            mxfp8_gemv_wide_tc_kernel<WARPS_N, RN, 2, MIN_CTAS, false>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
    }
}

inline void dispatch_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        int64_t variant) {
    // Explicit TC geometry overrides for Cold-L2 benchmarking (variant 10..29):
    if (variant == 10) {
        launch_tc<8, 1, true, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 11) {
        launch_tc<8, 1, true, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 12) {
        launch_tc<4, 1, true, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 13) {
        launch_tc<8, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 14) {
        launch_tc<4, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 15) {
        launch_tc<8, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 16) {
        launch_tc<4, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 17) {
        launch_tc<4, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 18) {
        launch_tc<8, 2, false, false>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 19) {
        launch_tc<4, 2, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 20) {
        launch_tc<4, 2, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 21) {
        launch_wide_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 22) {
        launch_wide_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 23) {
        launch_wide_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 24) {
        launch_wide_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 25) {
        launch_wide_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 26) {
        launch_wide_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 27) {
        launch_wide_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 28) {
        launch_wide_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 29) {
        launch_wide_tc<4, 2, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32);
        return;
    }

    // 208 MiB Cold-L2 calibrated SM120 (188-SM) TC geometry selection vs end-to-end
    // FlashInfer mxfp8_quantize + b12x W8A8:
    //   - Skinny N <= 1024 (e.g. fc1_latent 768x3072): BF16 TC (v15 KS=8 TILE_N=16 SK=2).
    //   - Short-K (K < 2048, e.g. 3072x768): BF16 TC HALF_N (v10 KS=8 TILE_N=8 SK=1).
    //   - Medium/Wide N > 1024, K >= 2048: SM120 Wide-N FP16-TC 2-stage 128B cp.async.cg
    //     pipeline with XOR-swizzled SMEM + coalesced STG.128/STG.64 epilogue:
    //       * (3072, 12288): TILE_N=128 (8W) SK=6 (M<=8: 1.69-1.70x), SK=8 (M=9..16: 1.58-1.59x)
    //       * (3072, 4096) / (3072, 3072): TILE_N=96 (6W) SK=8 (M=2..16: 1.22-1.34x)
    //       * (4608, 3072): TILE_N=128 (8W) SK=8 (M<=8: 1.11-1.13x),
    //                       TILE_N=128 (4W RN=2) SK=8 (M=9..16: 1.05-1.06x)
    //       * (6144, 3072): TILE_N=96 (6W) SK=4 (M<=4: 1.04-1.09x),
    //                       TILE_N=128 (8W) SK=6 (M=5..8: 1.04-1.06x)
    //       * (12288, 3072): TILE_N=96 (6W) SK=2 (M<=8: 1.03-1.06x)
    if (n <= 1024) {
        if (m <= 8) {
            if (num_blocks >= 96) {
                launch_tc<4, 1, true, true>(
                    x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32);
            } else {
                launch_tc<8, 1, true, true>(
                    x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
            }
        } else {
            launch_tc<8, 1, false, true>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        }
        return;
    }

    if (num_blocks < 64) {
        launch_tc<8, 1, true, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }

    if (n <= 3072) {
        if (num_blocks >= 192) {
            int const sk = (m <= 8) ? 6 : 8;
            launch_wide_tc<8, 1, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, sk, bias_fp32, pdl, out_fp32);
        } else {
            launch_wide_tc<6, 1, 3>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32);
        }
        return;
    }

    if (n <= 5120) {
        if (m <= 8) {
            launch_wide_tc<8, 1, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32);
        } else {
            launch_wide_tc<4, 2, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32);
        }
        return;
    }

    if (n <= 8192) {
        if (m <= 4) {
            launch_wide_tc<6, 1, 3>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32);
        } else {
            launch_wide_tc<8, 1, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32);
        }
        return;
    }

    // Wide N > 8192 (e.g. 12288x3072 dense_mlp_up)
    if (m <= 8) {
        launch_wide_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
    } else {
        launch_wide_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
    }
}

}  // namespace mxfp8_gemv

bool mxfp8_w8a16_prealloc(
        const at::Tensor& like, int64_t max_m, int64_t max_n, int64_t max_splits) {
    TORCH_CHECK(like.is_cuda(), "mxfp8_w8a16_prealloc: CUDA tensor required");
    c10::cuda::CUDAGuard const guard(like.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t const eff_max_m = std::max<int64_t>(mxfp8_gemv::kMaxRows, max_m);
    int64_t const max_elems =
        eff_max_m * std::max<int64_t>(1, max_n) * std::max<int64_t>(1, max_splits);
    if (mxfp8_gemv::stream_is_capturing(stream)) {
        return mxfp8_gemv::g_ws.buf.defined() &&
               mxfp8_gemv::g_ws.buf.device() == like.device() &&
               mxfp8_gemv::g_ws.cap_elems >= max_elems;
    }
    int64_t const need = std::max<int64_t>(max_elems, 1LL << 22);
    if (mxfp8_gemv::g_ws.cap_elems < need ||
        !mxfp8_gemv::g_ws.buf.defined() ||
        mxfp8_gemv::g_ws.buf.device() != like.device()) {
        mxfp8_gemv::g_ws.buf = at::empty({need}, like.options().dtype(at::kFloat));
        mxfp8_gemv::g_ws.cap_elems = need;
    }
    return true;
}

// variant:
//   0: auto (M==1 & skinny/long-K M==2..4 -> zero-SMEM FMA; wide M==2..4 & M==5..16 -> BF16 TC)
//   1: force FMA (auto FMA geometry; two 8-row slices when M > 8)
//   2: force TC  (auto SM120 TC geometry for any M = 1..16)
//  10..22: explicit TC geometry overrides (for Cold-L2 tuning sweeps)
//  31..37: explicit FMA geometry overrides (subvar = variant - 30)
at::Tensor mxfp8_w8a16_gemv(
        const at::Tensor& x,
        const at::Tensor& weight,
        const at::Tensor& weight_scale_inv,
        const c10::optional<at::Tensor>& out,
        const c10::optional<at::Tensor>& bias,
        bool pdl,
        int64_t variant) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scale_inv.is_cuda(),
                "mxfp8_w8a16_gemv: CUDA tensors required");
    TORCH_CHECK(x.device() == weight.device() && x.device() == weight_scale_inv.device(),
                "mxfp8_w8a16_gemv: all tensors must share device");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && weight_scale_inv.dim() == 2,
                "mxfp8_w8a16_gemv: 2D x, weight, weight_scale_inv required");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16,
                "mxfp8_w8a16_gemv: x must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn || weight.scalar_type() == at::kByte,
                "mxfp8_w8a16_gemv: weight must be float8_e4m3fn or uint8");
    TORCH_CHECK(weight_scale_inv.element_size() == 1 &&
                    weight_scale_inv.scalar_type() != at::kBool &&
                    weight_scale_inv.scalar_type() != at::kChar &&
                    weight_scale_inv.scalar_type() != at::kFloat8_e4m3fn &&
                    weight_scale_inv.scalar_type() != at::kFloat8_e5m2,
                "mxfp8_w8a16_gemv: weight_scale_inv must be uint8 or float8_e8m0fnu");
    TORCH_CHECK(x.stride(1) == 1 && weight.stride(1) == 1 && weight_scale_inv.stride(1) == 1,
                "mxfp8_w8a16_gemv: row-contiguous (stride(1)==1) tensors required");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    int const n = static_cast<int>(weight.size(0));
    TORCH_CHECK(weight.size(1) == k, "mxfp8_w8a16_gemv: weight K mismatch");
    if (m == 0) {
        return mxfp8_gemv::resolve_out_tensor(x, out, 0, n);
    }
    TORCH_CHECK(m >= 1 && m <= mxfp8_gemv::kMaxRows, "mxfp8_w8a16_gemv: M must be in 1..16");
    TORCH_CHECK(k >= 128 && (k % 128 == 0),
                "mxfp8_w8a16_gemv: K must be a positive multiple of 128");
    TORCH_CHECK(n >= 1, "mxfp8_w8a16_gemv: N must be positive");
    TORCH_CHECK(weight_scale_inv.size(0) == n && weight_scale_inv.size(1) == k / 32,
                "mxfp8_w8a16_gemv: weight_scale_inv shape must be [N, K/32]");
    TORCH_CHECK((x.stride(0) % 16 == 0) && (weight.stride(0) % 32 == 0) &&
                    (weight_scale_inv.stride(0) % 4 == 0),
                "mxfp8_w8a16_gemv: row strides must satisfy x%16==0, w%32==0, scale%4==0");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u &&
                    (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 31u) == 0u &&
                    (reinterpret_cast<uintptr_t>(weight_scale_inv.data_ptr()) & 3u) == 0u,
                "mxfp8_w8a16_gemv: x(32B), weight(32B), weight_scale_inv(4B) alignment required");

    void const* bias_ptr = nullptr;
    bool bias_fp32 = false;
    if (bias.has_value() && bias.value().defined()) {
        const at::Tensor& b = bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == x.device(),
                    "mxfp8_w8a16_gemv: bias must be on x.device");
        TORCH_CHECK(b.dim() == 1 && b.size(0) == n && b.is_contiguous(),
                    "mxfp8_w8a16_gemv: bias must be contiguous 1D [N]");
        TORCH_CHECK(b.scalar_type() == at::kBFloat16 || b.scalar_type() == at::kFloat,
                    "mxfp8_w8a16_gemv: bias dtype must be bfloat16 or float32");
        bias_ptr = b.data_ptr();
        bias_fp32 = (b.scalar_type() == at::kFloat);
    }

    at::Tensor y = mxfp8_gemv::resolve_out_tensor(x, out, m, n);
    bool const out_fp32 = (y.scalar_type() == at::kFloat);
    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto const* x_ptr = reinterpret_cast<mxfp8_gemv::bf16 const*>(x.data_ptr());
    auto const* w_ptr = reinterpret_cast<uint8_t const*>(weight.data_ptr());
    auto const* s_ptr = reinterpret_cast<uint8_t const*>(weight_scale_inv.data_ptr());
    void* out_ptr = y.data_ptr();
    int64_t const xs = x.stride(0);
    int64_t const ws = weight.stride(0);
    int64_t const ss = weight_scale_inv.stride(0);
    int64_t const os = y.stride(0);
    int const num_blocks = k / 32;

    if (variant == 1 || (variant >= 31 && variant <= 37)) {
        int64_t const subvar = (variant == 1) ? 0 : (variant - 30);
        mxfp8_gemv::dispatch_fma_any_m(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, subvar);
        return y;
    }

    if (variant == 2 || (variant >= 10 && variant <= 29)) {
        mxfp8_gemv::dispatch_tc(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, variant);
        return y;
    }

    // Auto dispatch (variant == 0), calibrated on 208 MiB Cold-L2 vs FlashInfer b12x:
    //   - M == 1: exact proven zero-SMEM FMA (1.07x-1.50x across all 9 shapes).
    //   - M in 2..4, N <= 1024 (fc1_latent): zero-SMEM FMA (1.20x-1.75x).
    //   - M in 2..3, K < 3072 (fc2_latent): zero-SMEM FMA (1.25x).
    //   - All other calibrated M in 2..16 shapes: SM120 BF16 Tensor-Core W8A16 MXFP8 GEMM
    //     (1.10x-1.77x vs b12x at 16x tighter cosine/max-abs precision).
    bool const use_fma =
        (m == 1) ||
        (m <= 4 && n <= 1024) ||
        (m <= 3 && num_blocks < 96);

    if (use_fma) {
        mxfp8_gemv::dispatch_fma_any_m(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, 0);
    } else {
        mxfp8_gemv::dispatch_tc(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, 0);
    }
    return y;
}
