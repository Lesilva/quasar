// SPDX-License-Identifier: Apache-2.0
// Quasar v0.42.0: SM120/SM121 AOT CUDA PDL MXFP8 W8A16 GEMV (M = 1..8).
//
// Computes:
//   out[m, n] = bf16(bias[n] + sum_{g=0}^{K/32-1} ue8m0(w_scale[n, g]) *
//                    sum_{j=0}^{31} x[m, 32*g + j] * fp8_e4m3(w[n, 32*g + j]))
//
// Directly consumes canonical row-major MXFP8 weights `[N, K]` (float8_e4m3fn) and
// canonical row-major UE8M0 block-32 scales `[N, K/32]` (uint8 / float8_e8m0fnu)
// without activation quantization (eliminating both flashinfer_mxfp8_quantize and
// swizzled scale overhead at decode/verify M = 1..8, with 16x lower rel_l2 vs W8A8).
//
// Key SM120/SM121 optimizations:
//   1. Exact OCP MXFP8 E8M0 decoding safe under --use_fast_math (FTZ):
//        u in [1..254] -> exact 2^(u - 127) via __uint_as_float(u << 23)
//        u == 0        -> exact 2^-127 via (dot * 0.5f) * 2^-126 (never flushed by FTZ)
//        u == 255      -> canonical NaN (0x7fc00000)
//   2. Zero-SMEM, zero-barrier warp-per-row MXFP8 PDL FMA kernel (`mxfp8_gemv_fma_kernel`):
//        - 1 lane owns 1 full 32-element MXFP8 block (32B u32x8 weight = 1024B/warp coalesced,
//          1B UE8M0 scale = 32B/warp coalesced, 0 cross-lane scale sharing, 1 scale FMA per 32 MACs).
//        - Unpacks each 8-element FP8 group ONCE via 1-op `cvt.rn.f16x2.e4m3x2` and reuses
//          the unpacked weights across all `m = 0..M_CAP-1` rows of `x` (read via 16B `uint4`
//          coalesced L1-cached loads, 0 SMEM, 0 `__syncthreads()`, ~44..60 regs, 0 spills).
//        - Ring-pipelined across `ROWS_PER_WARP in {1, 2, 4}` (only 1 `w_cur` + 1 `w_nxt` live).
//   3. Programmatic Dependent Launch (PDL):
//        - Coherent pre-wait streaming weight + scale prefetch (`L1::no_allocate.L2::256B`)
//          issued BEFORE `griddepcontrol.wait`.
//        - Adaptive early/pre-reduction `griddepcontrol.launch_dependents`.
//   4. Deterministic, CUDA-graph-safe split-K via persistent grow-only FP32 workspace +
//      PDL-chained fixed-order reduction kernel (zero global atomics; automatic SK=1 fallback
//      if stream capture runs before warmup/prealloc).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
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

constexpr int kMaxRows = 8;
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
// KERNEL 2: DETERMINISTIC PDL SPLIT-K REDUCTION
// ============================================================================
template <int SPLIT_K>
__global__ void __launch_bounds__(256) mxfp8_gemv_splitk_reduce_kernel(
        float const* __restrict__ partials,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t out_stride,
        int rows,
        int n,
        bool bias_fp32,
        bool pdl,
        bool out_fp32) {
    int const idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    int const total = rows * n;
    if (idx >= total) return;
    int const m = idx / n;
    int const n_idx = idx - m * n;

    pdl_wait(pdl);

    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        sum += partials[static_cast<int64_t>(s) * total + idx];
    }
    sum += load_bias_f32(bias, n_idx, bias_fp32);

    pdl_trigger(pdl);
    store_out(out, static_cast<int64_t>(m) * out_stride + n_idx, sum, out_fp32);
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
    int const total = rows * n;
    int const blocks = (total + 255) / 256;
    if (split_k == 2) {
        launch_pdl(
            stream, dim3(blocks), dim3(256), pdl, mxfp8_gemv_splitk_reduce_kernel<2>,
            partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    } else if (split_k == 3) {
        launch_pdl(
            stream, dim3(blocks), dim3(256), pdl, mxfp8_gemv_splitk_reduce_kernel<3>,
            partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
    } else if (split_k == 4) {
        launch_pdl(
            stream, dim3(blocks), dim3(256), pdl, mxfp8_gemv_splitk_reduce_kernel<4>,
            partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32);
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
    int64_t const cap = std::max<int64_t>({need_elems, g_ws.cap_elems, 1LL << 21});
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
        int64_t variant) {
    // variant:
    //   0: auto (188-SM tuned)
    //   1: WARPS=4, RPW=1, SK=1
    //   2: WARPS=4, RPW=2, SK=1
    //   3: WARPS=4, RPW=4, SK=1 (M_CAP==1 only, else RPW=2)
    //   4: WARPS=2, RPW=1, SK=1
    //   5: WARPS=4, RPW=1, SK=2
    //   6: WARPS=4, RPW=1, SK=3
    //   7: WARPS=2, RPW=1, SK=2
    if (variant == 4 || (variant == 0 && M_CAP == 1 && n <= 1536)) {
        // Skinny N at M==1 (e.g. 768x3072 -> 384 CTAs = 2.04 CTAs/SM, single launch).
        launch_fma<M_CAP, 2, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 5) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 6) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 7) {
        launch_fma<M_CAP, 2, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 1) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 2) {
        launch_fma<M_CAP, 4, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32);
        return;
    }
    if (variant == 3) {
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

    // Auto (variant == 0) — 208 MiB Cold-L2 calibrated on RTX PRO 6000 (188 SMs):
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

}  // namespace mxfp8_gemv

bool mxfp8_w8a16_prealloc(
        const at::Tensor& like, int64_t max_m, int64_t max_n, int64_t max_splits) {
    TORCH_CHECK(like.is_cuda(), "mxfp8_w8a16_prealloc: CUDA tensor required");
    c10::cuda::CUDAGuard const guard(like.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t const max_elems =
        std::max<int64_t>(1, max_m) * std::max<int64_t>(1, max_n) * std::max<int64_t>(1, max_splits);
    if (mxfp8_gemv::stream_is_capturing(stream)) {
        return mxfp8_gemv::g_ws.buf.defined() &&
               mxfp8_gemv::g_ws.buf.device() == like.device() &&
               mxfp8_gemv::g_ws.cap_elems >= max_elems;
    }
    int64_t const need = std::max<int64_t>(max_elems, 1LL << 21);
    if (mxfp8_gemv::g_ws.cap_elems < need ||
        !mxfp8_gemv::g_ws.buf.defined() ||
        mxfp8_gemv::g_ws.buf.device() != like.device()) {
        mxfp8_gemv::g_ws.buf = at::empty({need}, like.options().dtype(at::kFloat));
        mxfp8_gemv::g_ws.cap_elems = need;
    }
    return true;
}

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
    TORCH_CHECK(m >= 1 && m <= mxfp8_gemv::kMaxRows, "mxfp8_w8a16_gemv: M must be in 1..8");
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

    if (m == 1) {
        mxfp8_gemv::dispatch_fma<1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, variant);
    } else if (m == 2) {
        mxfp8_gemv::dispatch_fma<2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, variant);
    } else if (m <= 4) {
        mxfp8_gemv::dispatch_fma<4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, variant);
    } else if (m <= 6) {
        mxfp8_gemv::dispatch_fma<6>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, variant);
    } else {
        mxfp8_gemv::dispatch_fma<8>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, variant);
    }
    return y;
}
