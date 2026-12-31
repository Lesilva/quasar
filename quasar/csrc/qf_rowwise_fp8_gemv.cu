// SPDX-License-Identifier: Apache-2.0
// Quasar: SM120/SM121 AOT CUDA PDL Rowwise-FP8 W8A16 GEMV / Low-M GEMM (M = 1..16).
//
// Computes:
//   out[m, n] = out_dtype(bias[n] + scale[n] * sum_{k=0}^{K-1} x[m, k] * fp8_e4m3(w[n, k]))
//
// Supports BOTH BF16 output (e.g. NemoChonk / Mistral 5 GDP `out_proj [3072, 1536]`,
// `in_proj [18528, 3072]`) AND direct full-precision FP32 output (e.g. `lm_head [262144, 3072]`)
// with vectorized 128-bit (`float4`) / 64-bit (`bf16x4`) coalesced stores and ZERO spills.
//
// Key SM120/SM121 optimizations:
//   1. Zero-SMEM, zero-barrier batched warp-per-row FP8 PDL FMA kernel (`M = 1..4`):
//      - 16B/lane (512B/warp) non-coherent streaming FP8 weight loads (`ld.global.nc.L1::no_allocate.L2::256B.v4.u32`)
//        with all `ROWS_PER_WARP` streams prefetched in parallel for full GDDR7 MLP.
//      - 32B/lane (`ld.global.v8.b32`) L1-cached BF16 activation loads (`u32x8`), 1-op hardware
//        `cvt.rn.f16x2.e4m3x2` FP8 unpack reused across all `M_CAP` rows, dual FP32 accumulators
//        to break FFMA latency chains, and vectorized `STG.128` (FP32) / `STG.64` (BF16) stores.
//      - Hits 1,571–1,581 GB/s (99%+ of 350W GDDR7 peak) on `lm_head [262144, 3072]` FP32 at
//        M=2..4 (+4.4%..+4.6% vs Triton, cos=1.000000) and +5.7% on `gdp_out [3072, 1536]` at M=2.
//   2. Specialized single-step exact-K (`K = 1536`, `WARPS_K = 12`) SM120 FP16-TC kernel:
//      - 100% of weights prefetched BEFORE `griddepcontrol.wait;` (zero K-loop, zero `w_nxt` regs).
//      - 32B `u32x8` X loads + 1-op `cvt.rn.f16x2.e4m3x2` + native `mma.sync.aligned.m16n8k16.f16`
//        + single-barrier SMEM reduction + vectorized `STG.64`/`STG.128` stores.
//      - Wins +11.0%..+15.8% Cold-L2 on `gdp_out [3072, 1536]` for M=8..16 vs `qf_pdl_fp8_gemv`.
//   3. General low-register Zero-W-SMEM Multi-Warp-K FP16-TC kernel (`rowwise_fp8_gemv_lowreg_tc_kernel`)
//      for arbitrary `K % 128 == 0`, `M = 2..16`, with zero global atomics and deterministic
//      fixed-warp-order SMEM reduction (100% CUDA-graph safe & bit-exact across replays).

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
#include <cstdlib>

namespace rowwise_fp8_gemv {

using bf16 = __nv_bfloat16;

constexpr int kMaxRows = 16;
constexpr int kSmCountHint = 188;  // RTX PRO 6000 Blackwell (SM120)
constexpr int kMaxDevices = 16;

inline bool sm120_l2_stream_enabled() {
    const char* env = std::getenv("QUASAR_SM120_L2_STREAM");
    if (!env || env[0] == '\0') return true;
    return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

inline bool sm120_l2_persist_enabled() {
    const char* env = std::getenv("QUASAR_SM120_L2_PERSIST");
    if (!env || env[0] == '\0') return false;
    return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

// Lightweight stream-level cudaAccessPolicyWindow RAII helper:
// clamps to cudaDevAttrMaxAccessPolicyWindowSize, skips cleanly during CUDA Graph capture,
// and resets num_bytes = 0 on exit so no L2 residency policy leaks to downstream kernels.
struct ScopedL2PersistWindow {
    cudaStream_t stream = nullptr;
    bool active = false;

    static int max_window_bytes(int dev) {
        static int s_max_win[kMaxDevices] = {};
        static int s_inited[kMaxDevices] = {};
        if (dev >= 0 && dev < kMaxDevices && s_inited[dev]) return s_max_win[dev];
        int win = 0;
        int max_persist = 0;
        cudaDeviceGetAttribute(&win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
        if (max_persist <= 0 || win <= 0) win = 0;
        if (dev >= 0 && dev < kMaxDevices) {
            s_max_win[dev] = win;
            s_inited[dev] = 1;
        }
        return win;
    }

    ScopedL2PersistWindow(cudaStream_t s, int dev, const void* base_ptr, size_t num_bytes, bool enable) {
        if (!enable || !base_ptr || num_bytes == 0) return;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap_status) != cudaSuccess ||
            cap_status != cudaStreamCaptureStatusNone) {
            return;
        }
        int const max_win = max_window_bytes(dev);
        if (max_win <= 0) return;
        size_t const clamped = std::min<size_t>(num_bytes, static_cast<size_t>(max_win));
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr = const_cast<void*>(base_ptr);
        attr.accessPolicyWindow.num_bytes = clamped;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            stream = s;
            active = true;
        } else {
            cudaGetLastError();
        }
    }

    ~ScopedL2PersistWindow() {
        if (!active) return;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status == cudaStreamCaptureStatusNone) {
            cudaStreamAttrValue attr = {};
            attr.accessPolicyWindow.num_bytes = 0;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
                cudaGetLastError();
            }
        }
    }
};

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
#define QF_RWF8_LOAD32(QUAL, r, ptr)                                                       \
    asm volatile("ld.global" QUAL ".v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"       \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#else
#define QF_RWF8_LOAD32(QUAL, r, ptr)                                                       \
    asm volatile("ld.global" QUAL ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                    \
                 "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];"                     \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#endif

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 load_u32x4(void const* ptr) {
    uint4 r;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
    return r;
}

template <bool L2_STREAM = true>
__device__ __forceinline__ uint4 load_u32x4_now(void const* ptr) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (L2_STREAM) {
        uint64_t const policy = l2_evict_first_policy();
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(policy)
                     : "memory");
    } else
#endif
    {
        asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr)
                     : "memory");
    }
    return r;
}

template <bool L2_STREAM = true>
__device__ __forceinline__ uint4 load_u32x4_nc(void const* ptr) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (L2_STREAM) {
        uint64_t const policy = l2_evict_first_policy();
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr), "l"(policy)
                     : "memory");
    } else
#endif
    {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(ptr)
                     : "memory");
    }
    return r;
}

template <bool L2_STREAM = true, bool ALIGN32 = true>
__device__ __forceinline__ u32x8 load_u32x8_now(void const* ptr) {
    u32x8 r;
    if constexpr (!ALIGN32) {
        uint4 const lo = load_u32x4_now<L2_STREAM>(ptr);
        uint4 const hi = load_u32x4_now<L2_STREAM>(reinterpret_cast<uint8_t const*>(ptr) + 16);
        r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
        r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDA_VERSION >= 12090
        if constexpr (L2_STREAM) {
            asm volatile(
                "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
                "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                  "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                : "l"(ptr)
                : "memory");
        } else
#endif
        {
            QF_RWF8_LOAD32(".L1::no_allocate.L2::256B", r, ptr);
        }
    }
    return r;
}

template <bool L2_STREAM = true, bool ALIGN32 = true>
__device__ __forceinline__ u32x8 load_u32x8_nc(void const* ptr) {
    u32x8 r;
    if constexpr (!ALIGN32) {
        uint4 const lo = load_u32x4_nc<L2_STREAM>(ptr);
        uint4 const hi = load_u32x4_nc<L2_STREAM>(reinterpret_cast<uint8_t const*>(ptr) + 16);
        r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
        r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDA_VERSION >= 12090
        if constexpr (L2_STREAM) {
            asm volatile(
                "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
                "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                  "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                : "l"(ptr)
                : "memory");
        } else
#endif
        {
            QF_RWF8_LOAD32(".nc.L1::no_allocate.L2::256B", r, ptr);
        }
    }
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8(void const* ptr) {
    u32x8 r;
    QF_RWF8_LOAD32("", r, ptr);
    return r;
}

#undef QF_RWF8_LOAD32

__device__ __forceinline__ float low_bf16(uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_bf16(uint32_t pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ uint32_t f32x2_to_f16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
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

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t bf2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t const lo_c = 0xc77fc77fu;
    uint32_t const hi_c = 0x477f477fu;
    uint32_t c;
    asm("max.bf16x2 %0, %1, %2;\n\t"
        "min.bf16x2 %0, %0, %3;"
        : "=r"(c)
        : "r"(bf2), "r"(lo_c), "r"(hi_c));
    return f32x2_to_f16x2(low_bf16(c), high_bf16(c));
#else
    return f32x2_to_f16x2(
        fminf(fmaxf(low_bf16(bf2), -65504.0f), 65504.0f),
        fminf(fmaxf(high_bf16(bf2), -65504.0f), 65504.0f));
#endif
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_clamped(uint4 const& raw) {
    uint4 out;
    out.x = bf16x2_to_f16x2_clamped(raw.x);
    out.y = bf16x2_to_f16x2_clamped(raw.y);
    out.z = bf16x2_to_f16x2_clamped(raw.z);
    out.w = bf16x2_to_f16x2_clamped(raw.w);
    return out;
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

__device__ __forceinline__ void mma_m16n8k16_f16_half(
        float (&acc)[4],
        uint32_t a0, uint32_t a2,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float load_bias_f32(
        void const* __restrict__ bias, int n_idx, bool bias_fp32) {
    if (bias == nullptr) return 0.0f;
    if (bias_fp32) return reinterpret_cast<float const*>(bias)[n_idx];
    return __bfloat162float(reinterpret_cast<bf16 const*>(bias)[n_idx]);
}

// Store final output value: direct full-precision FP32 when out_fp32 (lm_head),
// or rounded BF16 when !out_fp32 (gdp_in / gdp_out).
__device__ __forceinline__ void store_out(
        void* __restrict__ out, int64_t idx, float val, bool out_fp32) {
    if (out_fp32) {
        reinterpret_cast<float*>(out)[idx] = val;
    } else {
        reinterpret_cast<bf16*>(out)[idx] = __float2bfloat16_rn(val);
    }
}

__device__ __forceinline__ void store_out2(
        void* __restrict__ out,
        int64_t base_idx,
        float v0, float v1,
        bool out_fp32) {
    if (out_fp32) {
        *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + base_idx) =
            make_float2(v0, v1);
    } else {
        __nv_bfloat162 const b0 = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<bf16*>(out) + base_idx) =
            *reinterpret_cast<uint32_t const*>(&b0);
    }
}

__device__ __forceinline__ void store_out4(
        void* __restrict__ out,
        int64_t base_idx,
        float v0, float v1, float v2, float v3,
        bool out_fp32) {
    if (out_fp32) {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + base_idx) =
            make_float4(v0, v1, v2, v3);
    } else {
        __nv_bfloat162 const b0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 const b1 = __floats2bfloat162_rn(v2, v3);
        *reinterpret_cast<uint2*>(reinterpret_cast<bf16*>(out) + base_idx) =
            make_uint2(*reinterpret_cast<uint32_t const*>(&b0),
                       *reinterpret_cast<uint32_t const*>(&b1));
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
// KERNEL 1: ZERO-SMEM BATCHED WARP-PER-ROW FP8 PDL FMA KERNEL (M = 1..4)
// ============================================================================
//
// 16B/lane (512B/warp coalesced) streaming FP8 weight loads with all ROWS_PER_WARP
// streams prefetched in parallel + 32B/lane `u32x8` L1-cached BF16 X loads + 1-op
// `cvt.rn.f16x2.e4m3x2` unpack reused across all M_CAP rows + dual FP32 accumulators.
// Zero SMEM, zero __syncthreads(), zero local spills!
template <int M_CAP, int WARPS_PER_CTA, int ROWS_PER_WARP, bool L2_STREAM = true>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) rowwise_fp8_gemv_fma_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int k,
        bool per_channel,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const row_base = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    int const col0 = lane * 16;

    uint8_t const* const w_row0 =
        w + static_cast<int64_t>((row_base < n) ? row_base : 0) * w_stride;

    bool row_ok[ROWS_PER_WARP];
    float acc[ROWS_PER_WARP][M_CAP];
    uint4 w_cur[ROWS_PER_WARP];

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_ok[r] = (row_base + r) < n;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[r][m] = 0.0f;
        w_cur[r] = (row_ok[r] && col0 < k)
                       ? load_u32x4_now<L2_STREAM>(w_row0 + static_cast<int64_t>(r) * w_stride + col0)
                       : zero_uint4();
    }

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

#pragma unroll 1
    for (int col = col0; col < k; col += 512) {
        int const col_next = col + 512;
        bool const has_next = (col_next < k);

        uint4 w_nxt[ROWS_PER_WARP];
        if (has_next) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                w_nxt[r] = row_ok[r]
                               ? load_u32x4_nc<L2_STREAM>(w_row0 + static_cast<int64_t>(r) * w_stride + col_next)
                               : zero_uint4();
            }
        }

        if constexpr (M_CAP == 1) {
            u32x8 const xv = load_u32x8(x + col);
            float xf_lo[8], xf_hi[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xf_lo[i] = low_bf16(xv.v[i]);
                xf_hi[i] = high_bf16(xv.v[i]);
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                uint32_t const qw[4] = {w_cur[r].x, w_cur[r].y, w_cur[r].z, w_cur[r].w};
                float d0 = acc[r][0];
                float d1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t h0, h1;
                    e4m3x4_to_f16x4(qw[i], h0, h1);
                    float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                    float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                    d0 = fmaf(f0.x, xf_lo[2 * i], d0);
                    d1 = fmaf(f0.y, xf_hi[2 * i], d1);
                    d0 = fmaf(f1.x, xf_lo[2 * i + 1], d0);
                    d1 = fmaf(f1.y, xf_hi[2 * i + 1], d1);
                }
                acc[r][0] = d0 + d1;
                if (has_next) w_cur[r] = w_nxt[r];
            }
        } else {
            u32x8 xv[M_CAP];
#pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                xv[m] = (m < rows)
                            ? load_u32x8(x + static_cast<int64_t>(m) * x_stride + col)
                            : zero_u32x8();
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                uint32_t const qw[4] = {w_cur[r].x, w_cur[r].y, w_cur[r].z, w_cur[r].w};
                float d0[M_CAP], d1[M_CAP];
#pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    d0[m] = acc[r][m];
                    d1[m] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t h0, h1;
                    e4m3x4_to_f16x4(qw[i], h0, h1);
                    float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                    float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
#pragma unroll
                    for (int m = 0; m < M_CAP; ++m) {
                        if (m < rows) {
                            uint32_t const xp0 = xv[m].v[2 * i];
                            uint32_t const xp1 = xv[m].v[2 * i + 1];
                            d0[m] = fmaf(f0.x, low_bf16(xp0), d0[m]);
                            d1[m] = fmaf(f0.y, high_bf16(xp0), d1[m]);
                            d0[m] = fmaf(f1.x, low_bf16(xp1), d0[m]);
                            d1[m] = fmaf(f1.y, high_bf16(xp1), d1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < M_CAP; ++m) acc[r][m] = d0[m] + d1[m];
                if (has_next) w_cur[r] = w_nxt[r];
            }
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

    float const sc_scalar = per_channel ? 1.0f : scale[0];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < rows) {
            float out_v[ROWS_PER_WARP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                float v = acc[r][m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                out_v[r] = v;
            }
            if (lane == 0) {
                int64_t const row_off = static_cast<int64_t>(m) * out_stride;
                if constexpr (ROWS_PER_WARP == 4) {
                    if (row_base + 3 < n && ((row_base & 3) == 0) && ((out_stride & 3) == 0)) {
                        float4 const sc4 = per_channel
                                               ? *reinterpret_cast<float4 const*>(scale + row_base)
                                               : make_float4(sc_scalar, sc_scalar, sc_scalar, sc_scalar);
                        float const v0 = out_v[0] * sc4.x + load_bias_f32(bias, row_base + 0, bias_fp32);
                        float const v1 = out_v[1] * sc4.y + load_bias_f32(bias, row_base + 1, bias_fp32);
                        float const v2 = out_v[2] * sc4.z + load_bias_f32(bias, row_base + 2, bias_fp32);
                        float const v3 = out_v[3] * sc4.w + load_bias_f32(bias, row_base + 3, bias_fp32);
                        store_out4(out, row_off + row_base, v0, v1, v2, v3, out_fp32);
                    } else {
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int const ni = row_base + r;
                            if (ni < n) {
                                float const sc = per_channel ? scale[ni] : sc_scalar;
                                store_out(out, row_off + ni,
                                          out_v[r] * sc + load_bias_f32(bias, ni, bias_fp32), out_fp32);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        int const ni = row_base + r;
                        if (ni < n) {
                            float const sc = per_channel ? scale[ni] : sc_scalar;
                            store_out(out, row_off + ni,
                                      out_v[r] * sc + load_bias_f32(bias, ni, bias_fp32), out_fp32);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 1B: ZERO-SMEM 32-BYTE `v8.b32` RING-PIPELINED FP8 PDL FMA KERNEL (M = 1..4)
// ============================================================================
//
// Optimized for huge-N `lm_head` (`[262144, 3072]` FP32/BF16, 805 MB weight read 4x/step):
//   - 32B/lane (`ld.global.nc.L1::no_allocate.L2::256B.v8.b32` = 1024B/warp coalesced,
//     3 K-iterations for K=3072 vs 6 for 16B loads, halving LSU issue pressure).
//   - Ring-pipelined across `ROWS_PER_WARP in {1, 2, 4}` (only `w_cur` + `w_nxt` = 16 regs
//     live -> low register count, high occupancy, 0 spills, 0 SMEM, 0 `__syncthreads()`).
//   - `M == 1`: caches 64B `x_lo`/`x_hi` (32 BF16 elts) in registers across all `ROWS_PER_WARP`
//     rows with dual FP32 accumulators carried across the entire K-loop.
//   - `M = 2..4`: unpacks each 8-element FP8 group ONCE via 1-op `cvt.rn.f16x2.e4m3x2` and
//     reuses across all `M_CAP` rows via 16B L1-cached `uint4` loads.
//   - Vectorized `STG.128` (`float4` FP32) / `STG.64` (`bf16x4` BF16) stores for RPW=4,
//     and `STG.64` (`float2`) / `STG.32` (`bf16x2`) for RPW=2.
template <int M_CAP, int WARPS_PER_CTA, int ROWS_PER_WARP, bool L2_STREAM = true>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) rowwise_fp8_gemv_vec32_fma_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int k,
        bool per_channel,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const row_base = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    int const col0 = lane * 32;

    uint8_t const* const w_row0 =
        w + static_cast<int64_t>((row_base < n) ? row_base : 0) * w_stride;

    bool row_ok[ROWS_PER_WARP];
    float acc0[ROWS_PER_WARP][M_CAP];
    float acc1[ROWS_PER_WARP][(M_CAP == 1) ? 1 : 1];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_ok[r] = (row_base + r) < n;
        if constexpr (M_CAP == 1) {
            acc1[r][0] = 0.0f;
        }
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc0[r][m] = 0.0f;
        }
    }

    // Coherent pre-wait streaming prefetch for (r = 0, col = col0) BEFORE griddepcontrol.wait.
    bool const col0_ok = (col0 < k);
    u32x8 w_cur = (row_ok[0] && col0_ok) ? load_u32x8_now<L2_STREAM>(w_row0 + col0) : zero_u32x8();

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

#pragma unroll 1
    for (int k_base = 0; k_base < k; k_base += 1024) {
        int const col = k_base + col0;
        bool const col_ok = (col < k);
        int const col_next = col + 1024;
        bool const has_next = (col_next < k);

        if constexpr (M_CAP == 1) {
            u32x8 x_lo = zero_u32x8();
            u32x8 x_hi = zero_u32x8();
            if (col_ok) {
                bf16 const* xp = x + col;
                x_lo = load_u32x8(xp);
                x_hi = load_u32x8(xp + 16);
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                u32x8 w_nxt = zero_u32x8();
                if constexpr (ROWS_PER_WARP > 1) {
                    if (r + 1 < ROWS_PER_WARP) {
                        if (row_ok[r + 1] && col_ok) {
                            w_nxt = load_u32x8_nc<L2_STREAM>(
                                w_row0 + static_cast<int64_t>(r + 1) * w_stride + col);
                        }
                    } else if (has_next && row_ok[0]) {
                        w_nxt = load_u32x8_nc<L2_STREAM>(w_row0 + col_next);
                    }
                } else if (has_next && row_ok[0]) {
                    w_nxt = load_u32x8_nc<L2_STREAM>(w_row0 + col_next);
                }

                if (row_ok[r] && col_ok) {
                    float s0 = acc0[r][0];
                    float s1 = acc1[r][0];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t h0, h1;
                        e4m3x4_to_f16x4(w_cur.v[i], h0, h1);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        uint32_t const xp0 = x_lo.v[2 * i];
                        uint32_t const xp1 = x_lo.v[2 * i + 1];
                        s0 = fmaf(f0.x, low_bf16(xp0), s0);
                        s1 = fmaf(f0.y, high_bf16(xp0), s1);
                        s0 = fmaf(f1.x, low_bf16(xp1), s0);
                        s1 = fmaf(f1.y, high_bf16(xp1), s1);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t h0, h1;
                        e4m3x4_to_f16x4(w_cur.v[4 + i], h0, h1);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        uint32_t const xp0 = x_hi.v[2 * i];
                        uint32_t const xp1 = x_hi.v[2 * i + 1];
                        s0 = fmaf(f0.x, low_bf16(xp0), s0);
                        s1 = fmaf(f0.y, high_bf16(xp0), s1);
                        s0 = fmaf(f1.x, low_bf16(xp1), s0);
                        s1 = fmaf(f1.y, high_bf16(xp1), s1);
                    }
                    acc0[r][0] = s0;
                    acc1[r][0] = s1;
                }
                w_cur = w_nxt;
            }
        } else {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                u32x8 w_nxt = zero_u32x8();
                if constexpr (ROWS_PER_WARP > 1) {
                    if (r + 1 < ROWS_PER_WARP) {
                        if (row_ok[r + 1] && col_ok) {
                            w_nxt = load_u32x8_nc<L2_STREAM>(
                                w_row0 + static_cast<int64_t>(r + 1) * w_stride + col);
                        }
                    } else if (has_next && row_ok[0]) {
                        w_nxt = load_u32x8_nc<L2_STREAM>(w_row0 + col_next);
                    }
                } else if (has_next && row_ok[0]) {
                    w_nxt = load_u32x8_nc<L2_STREAM>(w_row0 + col_next);
                }

                if (row_ok[r] && col_ok) {
                    float d0[M_CAP];
                    float d1[M_CAP];
#pragma unroll
                    for (int m = 0; m < M_CAP; ++m) {
                        d0[m] = acc0[r][m];
                        d1[m] = 0.0f;
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint32_t h0, h1, h2, h3;
                        e4m3x4_to_f16x4(w_cur.v[2 * c], h0, h1);
                        e4m3x4_to_f16x4(w_cur.v[2 * c + 1], h2, h3);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        float2 const f2 = __half22float2(*reinterpret_cast<__half2 const*>(&h2));
                        float2 const f3 = __half22float2(*reinterpret_cast<__half2 const*>(&h3));
                        int64_t const c_off = col + c * 8;
#pragma unroll
                        for (int m = 0; m < M_CAP; ++m) {
                            if (m < rows) {
                                uint4 const xv =
                                    load_u32x4(x + static_cast<int64_t>(m) * x_stride + c_off);
                                float s0 = d0[m];
                                float s1 = d1[m];
                                s0 = fmaf(f0.x, low_bf16(xv.x), s0);
                                s1 = fmaf(f0.y, high_bf16(xv.x), s1);
                                s0 = fmaf(f1.x, low_bf16(xv.y), s0);
                                s1 = fmaf(f1.y, high_bf16(xv.y), s1);
                                s0 = fmaf(f2.x, low_bf16(xv.z), s0);
                                s1 = fmaf(f2.y, high_bf16(xv.z), s1);
                                s0 = fmaf(f3.x, low_bf16(xv.w), s0);
                                s1 = fmaf(f3.y, high_bf16(xv.w), s1);
                                d0[m] = s0;
                                d1[m] = s1;
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < M_CAP; ++m) {
                        acc0[r][m] = d0[m] + d1[m];
                    }
                }
                w_cur = w_nxt;
            }
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

    float const sc_scalar = per_channel ? 1.0f : scale[0];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < rows) {
            float out_v[ROWS_PER_WARP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                float v = (M_CAP == 1) ? (acc0[r][0] + acc1[r][0]) : acc0[r][m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                out_v[r] = v;
            }
            if (lane == 0) {
                int64_t const row_off = static_cast<int64_t>(m) * out_stride;
                if constexpr (ROWS_PER_WARP == 4) {
                    if (row_base + 3 < n && ((row_base & 3) == 0) && ((out_stride & 3) == 0)) {
                        float4 const sc4 = per_channel
                                               ? *reinterpret_cast<float4 const*>(scale + row_base)
                                               : make_float4(sc_scalar, sc_scalar, sc_scalar, sc_scalar);
                        float const v0 = out_v[0] * sc4.x + load_bias_f32(bias, row_base + 0, bias_fp32);
                        float const v1 = out_v[1] * sc4.y + load_bias_f32(bias, row_base + 1, bias_fp32);
                        float const v2 = out_v[2] * sc4.z + load_bias_f32(bias, row_base + 2, bias_fp32);
                        float const v3 = out_v[3] * sc4.w + load_bias_f32(bias, row_base + 3, bias_fp32);
                        store_out4(out, row_off + row_base, v0, v1, v2, v3, out_fp32);
                    } else {
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int const ni = row_base + r;
                            if (ni < n) {
                                float const sc = per_channel ? scale[ni] : sc_scalar;
                                store_out(out, row_off + ni,
                                          out_v[r] * sc + load_bias_f32(bias, ni, bias_fp32), out_fp32);
                            }
                        }
                    }
                } else if constexpr (ROWS_PER_WARP == 2) {
                    if (row_base + 1 < n && ((row_base & 1) == 0) && ((out_stride & 1) == 0)) {
                        float2 const sc2 = per_channel
                                               ? *reinterpret_cast<float2 const*>(scale + row_base)
                                               : make_float2(sc_scalar, sc_scalar);
                        float const v0 = out_v[0] * sc2.x + load_bias_f32(bias, row_base + 0, bias_fp32);
                        float const v1 = out_v[1] * sc2.y + load_bias_f32(bias, row_base + 1, bias_fp32);
                        store_out2(out, row_off + row_base, v0, v1, out_fp32);
                    } else {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            int const ni = row_base + r;
                            if (ni < n) {
                                float const sc = per_channel ? scale[ni] : sc_scalar;
                                store_out(out, row_off + ni,
                                          out_v[r] * sc + load_bias_f32(bias, ni, bias_fp32), out_fp32);
                            }
                        }
                    }
                } else {
                    int const ni = row_base;
                    if (ni < n) {
                        float const sc = per_channel ? scale[ni] : sc_scalar;
                        store_out(out, row_off + ni,
                                  out_v[0] * sc + load_bias_f32(bias, ni, bias_fp32), out_fp32);
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 2: SINGLE-STEP EXACT-K (K = 1536, WARPS_K = 12) SM120 FP16-TC KERNEL
// ============================================================================
//
// 100% of weights prefetched BEFORE `griddepcontrol.wait;` (zero K-loop, zero `w_nxt` regs),
// 32B `u32x8` X loads + 1-op `cvt.rn.f16x2.e4m3x2` + native FP16 MMA + deterministic single-barrier
// SMEM reduction (M_PAD=4 halves SMEM & epilogue work for M=1..4!) + vectorized `STG.64`/`STG.128`.
template <int WARPS_K, int M_PAD, bool HALF_N, bool L2_STREAM = true>
__global__ void __launch_bounds__(WARPS_K * 32) rowwise_fp8_gemv_exactk_tc_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        bool per_channel,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int NB = (M_PAD <= 8) ? 1 : 2;
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kPadN = TW + 4;
    __shared__ float s_part[WARPS_K][M_PAD][kPadN];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * TW;

    int const r_lo = n0 + group;
    int const r_hi = r_lo + 8;
    int64_t const k_col = static_cast<int64_t>(warp) * 128 + quarter * 32;

    u32x8 const wl = (r_lo < n)
                         ? load_u32x8_now<L2_STREAM>(w + static_cast<int64_t>(r_lo) * w_stride + k_col)
                         : zero_u32x8();
    u32x8 wh = zero_u32x8();
    if constexpr (!HALF_N) {
        if (r_hi < n) {
            wh = load_u32x8_now<L2_STREAM>(w + static_cast<int64_t>(r_hi) * w_stride + k_col);
        }
    }

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = acc[nb][1] = 0.0f;
        if constexpr (!HALF_N) acc[nb][2] = acc[nb][3] = 0.0f;
    }

    u32x8 x_lo[NB], x_hi[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        int const m_row = group + 8 * nb;
        bool const m_ok = (m_row < rows);
        bf16 const* xp = x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride + k_col;
        x_lo[nb] = m_ok ? load_u32x8(xp) : zero_u32x8();
        x_hi[nb] = m_ok ? load_u32x8(xp + 16) : zero_u32x8();
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x_lo[nb].v[i] = bf16x2_to_f16x2_clamped(x_lo[nb].v[i]);
            x_hi[nb].v[i] = bf16x2_to_f16x2_clamped(x_hi[nb].v[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a2, a1 = 0u, a3 = 0u;
        e4m3x4_to_f16x4(wl.v[i], a0, a2);
        if constexpr (!HALF_N) e4m3x4_to_f16x4(wh.v[i], a1, a3);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[nb], a0, a2, x_lo[nb].v[2 * i], x_lo[nb].v[2 * i + 1]);
            else mma_m16n8k16_f16(acc[nb], a0, a1, a2, a3, x_lo[nb].v[2 * i], x_lo[nb].v[2 * i + 1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a2, a1 = 0u, a3 = 0u;
        e4m3x4_to_f16x4(wl.v[4 + i], a0, a2);
        if constexpr (!HALF_N) e4m3x4_to_f16x4(wh.v[4 + i], a1, a3);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[nb], a0, a2, x_hi[nb].v[2 * i], x_hi[nb].v[2 * i + 1]);
            else mma_m16n8k16_f16(acc[nb], a0, a1, a2, a3, x_hi[nb].v[2 * i], x_hi[nb].v[2 * i + 1]);
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        int const col = nb * 8 + quarter * 2;
        if (M_PAD > 4 || col < M_PAD) {
            s_part[warp][col][group] = acc[nb][0];
            s_part[warp][col + 1][group] = acc[nb][1];
            if constexpr (!HALF_N) {
                s_part[warp][col][group + 8] = acc[nb][2];
                s_part[warp][col + 1][group + 8] = acc[nb][3];
            }
        }
    }
    __syncthreads();

    constexpr int kVecCols = TW / 4;
    int const total_vecs = M_PAD * kVecCols;
    bool const aligned_n = ((n & 3) == 0) && ((out_stride & 3) == 0);
    float const sc_scalar = per_channel ? 1.0f : scale[0];

    for (int idx = tid; idx < total_vecs; idx += WARPS_K * 32) {
        int const batch = idx / kVecCols;
        int const rr = (idx % kVecCols) * 4;
        int const n_idx = n0 + rr;
        if (batch < rows && n_idx < n) {
            float sum0 = s_part[0][batch][rr + 0];
            float sum1 = s_part[0][batch][rr + 1];
            float sum2 = s_part[0][batch][rr + 2];
            float sum3 = s_part[0][batch][rr + 3];
#pragma unroll
            for (int s = 1; s < WARPS_K; ++s) {
                sum0 = __fadd_rn(sum0, s_part[s][batch][rr + 0]);
                sum1 = __fadd_rn(sum1, s_part[s][batch][rr + 1]);
                sum2 = __fadd_rn(sum2, s_part[s][batch][rr + 2]);
                sum3 = __fadd_rn(sum3, s_part[s][batch][rr + 3]);
            }
            if (aligned_n && (n_idx + 3 < n)) {
                float4 const sc4 = per_channel
                                       ? *reinterpret_cast<float4 const*>(scale + n_idx)
                                       : make_float4(sc_scalar, sc_scalar, sc_scalar, sc_scalar);
                float const v0 = sum0 * sc4.x + load_bias_f32(bias, n_idx + 0, bias_fp32);
                float const v1 = sum1 * sc4.y + load_bias_f32(bias, n_idx + 1, bias_fp32);
                float const v2 = sum2 * sc4.z + load_bias_f32(bias, n_idx + 2, bias_fp32);
                float const v3 = sum3 * sc4.w + load_bias_f32(bias, n_idx + 3, bias_fp32);
                store_out4(out, static_cast<int64_t>(batch) * out_stride + n_idx, v0, v1, v2, v3, out_fp32);
            } else {
                float const sums[4] = {sum0, sum1, sum2, sum3};
                for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                    float const sc = per_channel ? scale[n_idx + j] : sc_scalar;
                    float const v = sums[j] * sc + load_bias_f32(bias, n_idx + j, bias_fp32);
                    store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx + j, v, out_fp32);
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 2B: MULTI-STEP EXACT-K RING-PIPELINED SM120 FP16-TC KERNEL
//            (GDP in_proj K=3072 [24 chunks] & GDP out_proj K=1536 [12 chunks])
// ============================================================================
//
// Combines:
//   - Compile-time exact chunk count `KC` per warp (zero runtime `num_c128` branching)
//   - 32B `u32x8` L1-cached X loads converted ONCE per K-chunk and reused across all `RN` tiles
//   - Ring-pipelined `L1::no_allocate.L2::256B` FP8 weight prefetch overlapped with X CVT + MMA
//   - Tight `M_PAD in {4, 8, 16}` SMEM reduction (M_PAD=4 halves SMEM & epilogue for C1 M=4!)
//   - Vectorized `float4` scale loads + `STG.64` (`bf16x4`) / `STG.128` (`float4`) stores + bias
template <int NB, bool HALF_N>
__device__ __forceinline__ void mma_step_fp8_k128(
        float (&acc)[NB][4],
        u32x8 const& wl,
        u32x8 const& wh,
        u32x8 const (&x_lo)[NB],
        u32x8 const (&x_hi)[NB]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a2, a1 = 0u, a3 = 0u;
        e4m3x4_to_f16x4(wl.v[i], a0, a2);
        if constexpr (!HALF_N) e4m3x4_to_f16x4(wh.v[i], a1, a3);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[nb], a0, a2, x_lo[nb].v[2 * i], x_lo[nb].v[2 * i + 1]);
            else mma_m16n8k16_f16(acc[nb], a0, a1, a2, a3, x_lo[nb].v[2 * i], x_lo[nb].v[2 * i + 1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a2, a1 = 0u, a3 = 0u;
        e4m3x4_to_f16x4(wl.v[4 + i], a0, a2);
        if constexpr (!HALF_N) e4m3x4_to_f16x4(wh.v[4 + i], a1, a3);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[nb], a0, a2, x_hi[nb].v[2 * i], x_hi[nb].v[2 * i + 1]);
            else mma_m16n8k16_f16(acc[nb], a0, a1, a2, a3, x_hi[nb].v[2 * i], x_hi[nb].v[2 * i + 1]);
        }
    }
}

template <int WARPS_K, int KC, int RN, int M_PAD, bool HALF_N, bool L2_STREAM = true>
__global__ void __launch_bounds__(WARPS_K * 32) rowwise_fp8_gemv_exactk_multi_tc_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        bool per_channel,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int NB = (M_PAD <= 8) ? 1 : 2;
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    constexpr int kPadN = kTileN + 4;
    __shared__ float s_part[WARPS_K][M_PAD][kPadN];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;

    int const r_lo0 = n0 + group;
    int const r_hi0 = r_lo0 + 8;
    uint8_t const* const w_lo0 =
        w + ((r_lo0 < n) ? static_cast<int64_t>(r_lo0) * w_stride : 0) + quarter * 32;
    uint8_t const* const w_hi0 =
        (!HALF_N) ? (w + ((r_hi0 < n) ? static_cast<int64_t>(r_hi0) * w_stride : 0) + quarter * 32) : nullptr;
    int64_t const w_step = static_cast<int64_t>(TW) * w_stride;

    // Pre-wait streaming weight prefetch of static model weights ONLY (strict PDL coherence).
    u32x8 wl_cur = (r_lo0 < n) ? load_u32x8_now<L2_STREAM>(w_lo0 + static_cast<int64_t>(warp) * 128) : zero_u32x8();
    u32x8 wh_cur = zero_u32x8();
    if constexpr (!HALF_N) {
        if (r_hi0 < n) {
            wh_cur = load_u32x8_now<L2_STREAM>(w_hi0 + static_cast<int64_t>(warp) * 128);
        }
    }

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            acc[r][nb][0] = acc[r][nb][1] = 0.0f;
            if constexpr (!HALF_N) acc[r][nb][2] = acc[r][nb][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int step = 0; step < KC; ++step) {
        int const c = warp + step * WARPS_K;
        bool const has_next = (step + 1 < KC);
        int64_t const k_off = static_cast<int64_t>(c) * 128;
        int64_t const k_off_next = k_off + static_cast<int64_t>(WARPS_K) * 128;

        // Back-to-back 32B L1-cached X loads for full MLP.
        u32x8 x_lo[NB], x_hi[NB];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const m_row = group + 8 * nb;
            bool const m_ok = (m_row < rows);
            bf16 const* xp = x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride + k_off + quarter * 32;
            x_lo[nb] = m_ok ? load_u32x8(xp) : zero_u32x8();
            x_hi[nb] = m_ok ? load_u32x8(xp + 16) : zero_u32x8();
        }

        // Prefetch next HBM weight BEFORE BF16->FP16 X conversion to hide DRAM latency.
        u32x8 wl_nxt = zero_u32x8();
        u32x8 wh_nxt = zero_u32x8();
        if constexpr (RN > 1) {
            wl_nxt = ((r_lo0 + TW) < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + w_step + k_off) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = ((r_hi0 + TW) < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + w_step + k_off) : zero_u32x8();
            }
        } else if (has_next) {
            wl_nxt = (r_lo0 < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + k_off_next) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = (r_hi0 < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + k_off_next) : zero_u32x8();
            }
        }

#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                x_lo[nb].v[i] = bf16x2_to_f16x2_clamped(x_lo[nb].v[i]);
                x_hi[nb].v[i] = bf16x2_to_f16x2_clamped(x_hi[nb].v[i]);
            }
        }

        mma_step_fp8_k128<NB, HALF_N>(acc[0], wl_cur, wh_cur, x_lo, x_hi);
        wl_cur = wl_nxt;
        if constexpr (!HALF_N) wh_cur = wh_nxt;

#pragma unroll
        for (int r = 1; r < RN; ++r) {
            u32x8 wl_n = zero_u32x8();
            u32x8 wh_n = zero_u32x8();
            if (r + 1 < RN) {
                wl_n = ((r_lo0 + (r + 1) * TW) < n)
                           ? load_u32x8_nc<L2_STREAM>(w_lo0 + static_cast<int64_t>(r + 1) * w_step + k_off)
                           : zero_u32x8();
                if constexpr (!HALF_N) {
                    wh_n = ((r_hi0 + (r + 1) * TW) < n)
                               ? load_u32x8_nc<L2_STREAM>(w_hi0 + static_cast<int64_t>(r + 1) * w_step + k_off)
                               : zero_u32x8();
                }
            } else if (has_next) {
                wl_n = (r_lo0 < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + k_off_next) : zero_u32x8();
                if constexpr (!HALF_N) {
                    wh_n = (r_hi0 < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + k_off_next) : zero_u32x8();
                }
            }
            mma_step_fp8_k128<NB, HALF_N>(acc[r], wl_cur, wh_cur, x_lo, x_hi);
            wl_cur = wl_n;
            if constexpr (!HALF_N) wh_cur = wh_n;
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int r = 0; r < RN; ++r) {
        int const off = r * TW;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const col = nb * 8 + quarter * 2;
            if (M_PAD > 4 || col < M_PAD) {
                s_part[warp][col][off + group] = acc[r][nb][0];
                s_part[warp][col + 1][off + group] = acc[r][nb][1];
                if constexpr (!HALF_N) {
                    s_part[warp][col][off + group + 8] = acc[r][nb][2];
                    s_part[warp][col + 1][off + group + 8] = acc[r][nb][3];
                }
            }
        }
    }
    __syncthreads();

    constexpr int kVecCols = kTileN / 4;
    int const total_vecs = M_PAD * kVecCols;
    bool const aligned_n = ((n & 3) == 0) && ((out_stride & 3) == 0);
    float const sc_scalar = per_channel ? 1.0f : scale[0];

    for (int idx = tid; idx < total_vecs; idx += WARPS_K * 32) {
        int const batch = idx / kVecCols;
        int const rr = (idx % kVecCols) * 4;
        int const n_idx = n0 + rr;
        if (batch < rows && n_idx < n) {
            float sum0 = s_part[0][batch][rr + 0];
            float sum1 = s_part[0][batch][rr + 1];
            float sum2 = s_part[0][batch][rr + 2];
            float sum3 = s_part[0][batch][rr + 3];
#pragma unroll
            for (int s = 1; s < WARPS_K; ++s) {
                sum0 = __fadd_rn(sum0, s_part[s][batch][rr + 0]);
                sum1 = __fadd_rn(sum1, s_part[s][batch][rr + 1]);
                sum2 = __fadd_rn(sum2, s_part[s][batch][rr + 2]);
                sum3 = __fadd_rn(sum3, s_part[s][batch][rr + 3]);
            }
            if (aligned_n && (n_idx + 3 < n)) {
                float4 const sc4 = per_channel
                                       ? *reinterpret_cast<float4 const*>(scale + n_idx)
                                       : make_float4(sc_scalar, sc_scalar, sc_scalar, sc_scalar);
                float const v0 = sum0 * sc4.x + load_bias_f32(bias, n_idx + 0, bias_fp32);
                float const v1 = sum1 * sc4.y + load_bias_f32(bias, n_idx + 1, bias_fp32);
                float const v2 = sum2 * sc4.z + load_bias_f32(bias, n_idx + 2, bias_fp32);
                float const v3 = sum3 * sc4.w + load_bias_f32(bias, n_idx + 3, bias_fp32);
                store_out4(out, static_cast<int64_t>(batch) * out_stride + n_idx, v0, v1, v2, v3, out_fp32);
            } else {
                float const sums[4] = {sum0, sum1, sum2, sum3};
                for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                    float const sc = per_channel ? scale[n_idx + j] : sc_scalar;
                    float const v = sums[j] * sc + load_bias_f32(bias, n_idx + j, bias_fp32);
                    store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx + j, v, out_fp32);
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 3: GENERAL LOW-REG ZERO-W-SMEM MULTI-WARP-K FP16-TC (ANY K % 128 == 0)
// ============================================================================
template <int WARPS_K, int RN, int NB, bool HALF_N, bool L2_STREAM = true, bool ALIGN32 = true>
__global__ void __launch_bounds__(WARPS_K * 32) rowwise_fp8_gemv_lowreg_tc_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_c128,
        bool per_channel,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    constexpr int kPadN = kTileN + 4;
    __shared__ float s_part[WARPS_K][NB * 8][kPadN];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;

    int const r_lo0 = n0 + group;
    int const r_hi0 = r_lo0 + 8;
    uint8_t const* const w_lo0 =
        w + ((r_lo0 < n) ? static_cast<int64_t>(r_lo0) * w_stride : 0) + quarter * 32;
    uint8_t const* const w_hi0 =
        (!HALF_N) ? (w + ((r_hi0 < n) ? static_cast<int64_t>(r_hi0) * w_stride : 0) + quarter * 32) : nullptr;
    int64_t const w_step = static_cast<int64_t>(TW) * w_stride;

    u32x8 wl_cur = (r_lo0 < n && warp < num_c128)
                       ? load_u32x8_now<L2_STREAM, ALIGN32>(w_lo0 + static_cast<int64_t>(warp) * 128)
                       : zero_u32x8();
    u32x8 wh_cur = zero_u32x8();
    if constexpr (!HALF_N) {
        if (r_hi0 < n && warp < num_c128) {
            wh_cur = load_u32x8_now<L2_STREAM, ALIGN32>(w_hi0 + static_cast<int64_t>(warp) * 128);
        }
    }

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            acc[r][nb][0] = acc[r][nb][1] = 0.0f;
            if constexpr (!HALF_N) acc[r][nb][2] = acc[r][nb][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int c = warp; c < num_c128; c += WARPS_K) {
        int const c_next = c + WARPS_K;
        bool const has_next = (c_next < num_c128);
        int64_t const k_off = static_cast<int64_t>(c) * 128;
        int64_t const k_off_next = static_cast<int64_t>(c_next) * 128;

        if constexpr (RN == 1) {
            u32x8 wl_nxt = (has_next && r_lo0 < n) ? load_u32x8_nc<L2_STREAM, ALIGN32>(w_lo0 + k_off_next) : zero_u32x8();
            u32x8 wh_nxt = zero_u32x8();
            if constexpr (!HALF_N) {
                if (has_next && r_hi0 < n) wh_nxt = load_u32x8_nc<L2_STREAM, ALIGN32>(w_hi0 + k_off_next);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint4 xv[NB];
                int64_t const x_col = k_off + quarter * 32 + p * 8;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    int const m_row = group + 8 * nb;
                    xv[nb] = (m_row < rows)
                                 ? bf16x8_to_f16x8_clamped(
                                       load_u32x4(x + static_cast<int64_t>(m_row) * x_stride + x_col))
                                 : zero_uint4();
                }
                uint32_t a0, a2, a1 = 0u, a3 = 0u;
                e4m3x4_to_f16x4(wl_cur.v[2 * p], a0, a2);
                if constexpr (!HALF_N) e4m3x4_to_f16x4(wh_cur.v[2 * p], a1, a3);
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[0][nb], a0, a2, xv[nb].x, xv[nb].y);
                    else mma_m16n8k16_f16(acc[0][nb], a0, a1, a2, a3, xv[nb].x, xv[nb].y);
                }
                e4m3x4_to_f16x4(wl_cur.v[2 * p + 1], a0, a2);
                if constexpr (!HALF_N) e4m3x4_to_f16x4(wh_cur.v[2 * p + 1], a1, a3);
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[0][nb], a0, a2, xv[nb].z, xv[nb].w);
                    else mma_m16n8k16_f16(acc[0][nb], a0, a1, a2, a3, xv[nb].z, xv[nb].w);
                }
            }
            wl_cur = wl_nxt;
            if constexpr (!HALF_N) wh_cur = wh_nxt;
        } else {
            u32x8 wl_r1 = ((r_lo0 + TW) < n) ? load_u32x8_nc<L2_STREAM, ALIGN32>(w_lo0 + w_step + k_off) : zero_u32x8();
            u32x8 wh_r1 = zero_u32x8();
            if constexpr (!HALF_N) {
                if ((r_hi0 + TW) < n) wh_r1 = load_u32x8_nc<L2_STREAM, ALIGN32>(w_hi0 + w_step + k_off);
            }
            u32x8 wl_nxt = (has_next && r_lo0 < n) ? load_u32x8_nc<L2_STREAM, ALIGN32>(w_lo0 + k_off_next) : zero_u32x8();
            u32x8 wh_nxt = zero_u32x8();
            if constexpr (!HALF_N) {
                if (has_next && r_hi0 < n) wh_nxt = load_u32x8_nc<L2_STREAM, ALIGN32>(w_hi0 + k_off_next);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint4 xv[NB];
                int64_t const x_col = k_off + quarter * 32 + p * 8;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    int const m_row = group + 8 * nb;
                    xv[nb] = (m_row < rows)
                                 ? bf16x8_to_f16x8_clamped(
                                       load_u32x4(x + static_cast<int64_t>(m_row) * x_stride + x_col))
                                 : zero_uint4();
                }
                {
                    uint32_t a0, a2, a1 = 0u, a3 = 0u;
                    e4m3x4_to_f16x4(wl_cur.v[2 * p], a0, a2);
                    if constexpr (!HALF_N) e4m3x4_to_f16x4(wh_cur.v[2 * p], a1, a3);
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[0][nb], a0, a2, xv[nb].x, xv[nb].y);
                        else mma_m16n8k16_f16(acc[0][nb], a0, a1, a2, a3, xv[nb].x, xv[nb].y);
                    }
                    e4m3x4_to_f16x4(wl_cur.v[2 * p + 1], a0, a2);
                    if constexpr (!HALF_N) e4m3x4_to_f16x4(wh_cur.v[2 * p + 1], a1, a3);
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[0][nb], a0, a2, xv[nb].z, xv[nb].w);
                        else mma_m16n8k16_f16(acc[0][nb], a0, a1, a2, a3, xv[nb].z, xv[nb].w);
                    }
                }
                {
                    uint32_t a0, a2, a1 = 0u, a3 = 0u;
                    e4m3x4_to_f16x4(wl_r1.v[2 * p], a0, a2);
                    if constexpr (!HALF_N) e4m3x4_to_f16x4(wh_r1.v[2 * p], a1, a3);
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[1][nb], a0, a2, xv[nb].x, xv[nb].y);
                        else mma_m16n8k16_f16(acc[1][nb], a0, a1, a2, a3, xv[nb].x, xv[nb].y);
                    }
                    e4m3x4_to_f16x4(wl_r1.v[2 * p + 1], a0, a2);
                    if constexpr (!HALF_N) e4m3x4_to_f16x4(wh_r1.v[2 * p + 1], a1, a3);
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        if constexpr (HALF_N) mma_m16n8k16_f16_half(acc[1][nb], a0, a2, xv[nb].z, xv[nb].w);
                        else mma_m16n8k16_f16(acc[1][nb], a0, a1, a2, a3, xv[nb].z, xv[nb].w);
                    }
                }
            }
            wl_cur = wl_nxt;
            if constexpr (!HALF_N) wh_cur = wh_nxt;
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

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

    constexpr int kVecCols = kTileN / 4;
    int const total_vecs = NB * 8 * kVecCols;
    bool const aligned_n = ((n & 3) == 0) && ((out_stride & 3) == 0);
    float const sc_scalar = per_channel ? 1.0f : scale[0];

    for (int idx = tid; idx < total_vecs; idx += WARPS_K * 32) {
        int const batch = idx / kVecCols;
        int const rr = (idx % kVecCols) * 4;
        int const n_idx = n0 + rr;
        if (batch < rows && n_idx < n) {
            float sum0 = s_part[0][batch][rr + 0];
            float sum1 = s_part[0][batch][rr + 1];
            float sum2 = s_part[0][batch][rr + 2];
            float sum3 = s_part[0][batch][rr + 3];
#pragma unroll
            for (int s = 1; s < WARPS_K; ++s) {
                sum0 = __fadd_rn(sum0, s_part[s][batch][rr + 0]);
                sum1 = __fadd_rn(sum1, s_part[s][batch][rr + 1]);
                sum2 = __fadd_rn(sum2, s_part[s][batch][rr + 2]);
                sum3 = __fadd_rn(sum3, s_part[s][batch][rr + 3]);
            }
            if (aligned_n && (n_idx + 3 < n)) {
                float4 const sc4 = per_channel
                                       ? *reinterpret_cast<float4 const*>(scale + n_idx)
                                       : make_float4(sc_scalar, sc_scalar, sc_scalar, sc_scalar);
                float const v0 = sum0 * sc4.x + load_bias_f32(bias, n_idx + 0, bias_fp32);
                float const v1 = sum1 * sc4.y + load_bias_f32(bias, n_idx + 1, bias_fp32);
                float const v2 = sum2 * sc4.z + load_bias_f32(bias, n_idx + 2, bias_fp32);
                float const v3 = sum3 * sc4.w + load_bias_f32(bias, n_idx + 3, bias_fp32);
                store_out4(out, static_cast<int64_t>(batch) * out_stride + n_idx, v0, v1, v2, v3, out_fp32);
            } else {
                float const sums[4] = {sum0, sum1, sum2, sum3};
                for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                    float const sc = per_channel ? scale[n_idx + j] : sc_scalar;
                    float const v = sums[j] * sc + load_bias_f32(bias, n_idx + j, bias_fp32);
                    store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx + j, v, out_fp32);
                }
            }
        }
    }
}

inline at::Tensor resolve_out_tensor(
        const at::Tensor& x, const c10::optional<at::Tensor>& out, int m, int n) {
    if (!out.has_value() || !out.value().defined()) {
        return at::empty({m, n}, x.options().dtype(at::kBFloat16));
    }
    at::Tensor y = out.value();
    TORCH_CHECK(y.is_cuda() && y.device() == x.device(), "rowwise_fp8_w8a16_gemv: out device mismatch");
    TORCH_CHECK(y.dim() == 2 && y.size(0) == m && y.size(1) == n, "rowwise_fp8_w8a16_gemv: out shape mismatch");
    TORCH_CHECK(y.stride(1) == 1, "rowwise_fp8_w8a16_gemv: out must be row-contiguous");
    TORCH_CHECK(y.scalar_type() == at::kBFloat16 || y.scalar_type() == at::kFloat,
                "rowwise_fp8_w8a16_gemv: out must be bfloat16 or float32");
    return y;
}

template <int M_CAP, int WARPS, int RPW>
inline void launch_fma(
        cudaStream_t stream, bf16 const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void const* bias_ptr, void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int m, int n, int k, bool per_channel, bool bias_fp32, bool pdl, bool out_fp32) {
    int const blocks = (n + WARPS * RPW - 1) / (WARPS * RPW);
    bool const et = (blocks <= single_wave_cta_limit(WARPS * 32));
    if (sm120_l2_stream_enabled()) {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   rowwise_fp8_gemv_fma_kernel<M_CAP, WARPS, RPW, true>,
                   x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k,
                   per_channel, bias_fp32, pdl, et, out_fp32);
    } else {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   rowwise_fp8_gemv_fma_kernel<M_CAP, WARPS, RPW, false>,
                   x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k,
                   per_channel, bias_fp32, pdl, et, out_fp32);
    }
}

template <int WARPS, int RPW>
inline void launch_fma_any_m(
        cudaStream_t stream, bf16 const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void const* bias_ptr, void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int m, int n, int k, bool per_channel, bool bias_fp32, bool pdl, bool out_fp32) {
    if (m == 1) launch_fma<1, WARPS, RPW>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
    else if (m == 2) launch_fma<2, WARPS, RPW>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
    else if (m == 3) launch_fma<3, WARPS, RPW>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
    else launch_fma<4, WARPS, RPW>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
}

template <int M_CAP, int WARPS, int RPW>
inline void launch_vec32_fma(
        cudaStream_t stream, bf16 const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void const* bias_ptr, void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int m, int n, int k, bool per_channel, bool bias_fp32, bool pdl, bool out_fp32) {
    int const blocks = (n + WARPS * RPW - 1) / (WARPS * RPW);
    bool const et = (blocks <= single_wave_cta_limit(WARPS * 32));
    if (sm120_l2_stream_enabled()) {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   rowwise_fp8_gemv_vec32_fma_kernel<M_CAP, WARPS, RPW, true>,
                   x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k,
                   per_channel, bias_fp32, pdl, et, out_fp32);
    } else {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   rowwise_fp8_gemv_vec32_fma_kernel<M_CAP, WARPS, RPW, false>,
                   x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k,
                   per_channel, bias_fp32, pdl, et, out_fp32);
    }
}

template <int WARPS, int RPW>
inline void launch_vec32_fma_any_m(
        cudaStream_t stream, bf16 const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void const* bias_ptr, void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int m, int n, int k, bool per_channel, bool bias_fp32, bool pdl, bool out_fp32) {
    if (m == 1) launch_vec32_fma<1, WARPS, RPW>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
    else if (m == 2) launch_vec32_fma<2, WARPS, RPW>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
    else launch_vec32_fma<4, WARPS, RPW>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
}

template <int WARPS_K, bool HALF_N>
inline void launch_exactk_tc(
        cudaStream_t stream, bf16 const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void const* bias_ptr, void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int m, int n, bool per_channel, bool bias_fp32, bool pdl, bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    int const blocks = (n + TW - 1) / TW;
    bool const et = (blocks <= single_wave_cta_limit(WARPS_K * 32));
    bool const l2s = sm120_l2_stream_enabled();
    auto dispatch_m = [&](auto l2_tag) {
        constexpr bool L2S = decltype(l2_tag)::value;
        if (m <= 4) {
            launch_pdl(stream, dim3(blocks), dim3(WARPS_K * 32), pdl,
                       rowwise_fp8_gemv_exactk_tc_kernel<WARPS_K, 4, HALF_N, L2S>,
                       x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n,
                       per_channel, bias_fp32, pdl, et, out_fp32);
        } else if (m <= 8) {
            launch_pdl(stream, dim3(blocks), dim3(WARPS_K * 32), pdl,
                       rowwise_fp8_gemv_exactk_tc_kernel<WARPS_K, 8, HALF_N, L2S>,
                       x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n,
                       per_channel, bias_fp32, pdl, et, out_fp32);
        } else {
            launch_pdl(stream, dim3(blocks), dim3(WARPS_K * 32), pdl,
                       rowwise_fp8_gemv_exactk_tc_kernel<WARPS_K, 16, HALF_N, L2S>,
                       x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n,
                       per_channel, bias_fp32, pdl, et, out_fp32);
        }
    };
    if (l2s) dispatch_m(std::true_type{});
    else dispatch_m(std::false_type{});
}

template <int WARPS_K, int KC, int RN, bool HALF_N>
inline void launch_exactk_multi_tc(
        cudaStream_t stream, bf16 const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void const* bias_ptr, void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int m, int n, bool per_channel, bool bias_fp32, bool pdl, bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    int const blocks = (n + kTileN - 1) / kTileN;
    bool const et = (blocks <= single_wave_cta_limit(WARPS_K * 32));
    bool const l2s = sm120_l2_stream_enabled();
    auto dispatch_m = [&](auto l2_tag) {
        constexpr bool L2S = decltype(l2_tag)::value;
        if (m <= 4) {
            launch_pdl(stream, dim3(blocks), dim3(WARPS_K * 32), pdl,
                       rowwise_fp8_gemv_exactk_multi_tc_kernel<WARPS_K, KC, RN, 4, HALF_N, L2S>,
                       x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n,
                       per_channel, bias_fp32, pdl, et, out_fp32);
        } else if (m <= 8) {
            launch_pdl(stream, dim3(blocks), dim3(WARPS_K * 32), pdl,
                       rowwise_fp8_gemv_exactk_multi_tc_kernel<WARPS_K, KC, RN, 8, HALF_N, L2S>,
                       x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n,
                       per_channel, bias_fp32, pdl, et, out_fp32);
        } else {
            launch_pdl(stream, dim3(blocks), dim3(WARPS_K * 32), pdl,
                       rowwise_fp8_gemv_exactk_multi_tc_kernel<WARPS_K, KC, RN, 16, HALF_N, L2S>,
                       x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n,
                       per_channel, bias_fp32, pdl, et, out_fp32);
        }
    };
    if (l2s) dispatch_m(std::true_type{});
    else dispatch_m(std::false_type{});
}

template <int WARPS_K, int RN, bool HALF_N, bool ALIGN32 = true>
inline void launch_lowreg_tc(
        cudaStream_t stream, bf16 const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void const* bias_ptr, void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int m, int n, int num_c128, bool per_channel, bool bias_fp32, bool pdl, bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    int const blocks = (n + kTileN - 1) / kTileN;
    bool const et = (blocks <= single_wave_cta_limit(WARPS_K * 32));
    bool const l2s = sm120_l2_stream_enabled();
    auto dispatch_m = [&](auto l2_tag) {
        constexpr bool L2S = decltype(l2_tag)::value;
        if (m <= 8) {
            launch_pdl(stream, dim3(blocks), dim3(WARPS_K * 32), pdl,
                       rowwise_fp8_gemv_lowreg_tc_kernel<WARPS_K, RN, 1, HALF_N, L2S, ALIGN32>,
                       x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, num_c128,
                       per_channel, bias_fp32, pdl, et, out_fp32);
        } else {
            launch_pdl(stream, dim3(blocks), dim3(WARPS_K * 32), pdl,
                       rowwise_fp8_gemv_lowreg_tc_kernel<WARPS_K, RN, 2, HALF_N, L2S, ALIGN32>,
                       x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, num_c128,
                       per_channel, bias_fp32, pdl, et, out_fp32);
        }
    };
    if (l2s) dispatch_m(std::true_type{});
    else dispatch_m(std::false_type{});
}

}  // namespace rowwise_fp8_gemv

// variant:
//   0: auto SM120 Cold-L2 calibrated dispatch
//   1: FMA 4W RPW=1 (M=1..4; gdp_out M=2 winner: +5.7%)
//   2: FMA 4W RPW=2 (M=1..4; lm_head M=2..4 winner: +4.4%..+4.6%)
//   3: FMA 4W RPW=4 (M=1..4; large-N vectorized STG.128)
//   4: Exact-K WK=12 HALF_N=true  (K=1536, TN=8, 100% pre-wait prefetch)
//   5: Exact-K WK=12 HALF_N=false (K=1536, TN=16; gdp_out M=8..16 winner: +11.0%..+15.8%)
//   6: Low-Reg TC WK=4 RN=2 FULL_N (general K%128==0, TN=32)
//   7: Low-Reg TC WK=8 RN=1 HALF_N (general K%128==0, TN=8)
//   8: 32B v8.b32 Ring-Pipelined FMA 4W RPW=1 (M=1..4)
//   9: 32B v8.b32 Ring-Pipelined FMA 4W RPW=2 (M=1..4; STG.64 FP32 / STG.32 BF16)
//  10: 32B v8.b32 Ring-Pipelined FMA 4W RPW=4 (M=1..4; huge-N lm_head STG.128 FP32)
//  11: 32B v8.b32 Ring-Pipelined FMA 8W RPW=2 (M=1; huge-N lm_head)
//  12: Exact-K=1536 WK=6 KC=2 RN=1 HALF_N=true  (K=1536, TN=8, 384 CTAs single-wave on gdp_out)
//  13: Exact-K=1536 WK=6 KC=2 RN=1 HALF_N=false (K=1536, TN=16, 192 CTAs single-wave on gdp_out)
//  14: Exact-K=3072 WK=4 KC=6 RN=2 FULL_N       (K=3072, TN=32, 579 CTAs, STG.64/128, M_PAD=4/8/16)
//  15: Exact-K=3072 WK=4 KC=6 RN=4 FULL_N       (K=3072, TN=64, 290 CTAs, STG.64/128, M_PAD=4/8/16)
//  16: Exact-K=3072 WK=6 KC=4 RN=2 FULL_N       (K=3072, TN=32, 579 CTAs, STG.64/128, M_PAD=4/8/16)
//  17: Exact-K=3072 WK=6 KC=4 RN=4 FULL_N       (K=3072, TN=64, 290 CTAs, STG.64/128, M_PAD=4/8/16)
//  18: Exact-K=3072 WK=8 KC=3 RN=2 FULL_N       (K=3072, TN=32, 579 CTAs, STG.64/128, M_PAD=4/8/16)
//  19: Exact-K=3072 WK=8 KC=3 RN=4 FULL_N       (K=3072, TN=64, 290 CTAs, STG.64/128, M_PAD=4/8/16)
//  20: FMA 8W RPW=1 (M=1..4; 384 CTAs single-wave on N=3072)
at::Tensor rowwise_fp8_w8a16_gemv(
        const at::Tensor& x,
        const at::Tensor& weight,
        const at::Tensor& scale,
        const c10::optional<at::Tensor>& out,
        const c10::optional<at::Tensor>& bias,
        bool pdl,
        int64_t variant) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && scale.is_cuda(),
                "rowwise_fp8_w8a16_gemv: CUDA tensors required");
    TORCH_CHECK(x.device() == weight.device() && x.device() == scale.device(),
                "rowwise_fp8_w8a16_gemv: all tensors must share device");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2,
                "rowwise_fp8_w8a16_gemv: 2D x and weight required");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16,
                "rowwise_fp8_w8a16_gemv: x must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn || weight.scalar_type() == at::kByte,
                "rowwise_fp8_w8a16_gemv: weight must be float8_e4m3fn or uint8");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous(),
                "rowwise_fp8_w8a16_gemv: scale must be contiguous float32");
    TORCH_CHECK(x.stride(1) == 1 && weight.stride(1) == 1,
                "rowwise_fp8_w8a16_gemv: row-contiguous (stride(1)==1) x and weight required");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    int const n = static_cast<int>(weight.size(0));
    TORCH_CHECK(weight.size(1) == k, "rowwise_fp8_w8a16_gemv: weight K mismatch");
    if (m == 0) return rowwise_fp8_gemv::resolve_out_tensor(x, out, 0, n);
    TORCH_CHECK(m >= 1 && m <= rowwise_fp8_gemv::kMaxRows, "rowwise_fp8_w8a16_gemv: M must be in 1..16");
    TORCH_CHECK(k >= 128 && (k % 128 == 0), "rowwise_fp8_w8a16_gemv: K must be a positive multiple of 128");
    TORCH_CHECK(n >= 1, "rowwise_fp8_w8a16_gemv: N must be positive");
    TORCH_CHECK(scale.numel() == 1 || scale.numel() == n, "rowwise_fp8_w8a16_gemv: scale numel must be 1 or N");
    TORCH_CHECK((x.stride(0) % 16 == 0) && (weight.stride(0) % 16 == 0),
                "rowwise_fp8_w8a16_gemv: row strides must satisfy x%16==0, w%16==0");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u &&
                    (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15u) == 0u,
                "rowwise_fp8_w8a16_gemv: x(32B) and weight(16B) alignment required");
    bool const w_aligned32 =
        ((weight.stride(0) & 31) == 0) &&
        ((reinterpret_cast<uintptr_t>(weight.data_ptr()) & 31u) == 0u);

    void const* bias_ptr = nullptr;
    bool bias_fp32 = false;
    if (bias.has_value() && bias.value().defined()) {
        const at::Tensor& b = bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == x.device(), "rowwise_fp8_w8a16_gemv: bias device mismatch");
        TORCH_CHECK(b.dim() == 1 && b.size(0) == n && b.is_contiguous(), "rowwise_fp8_w8a16_gemv: bias must be contiguous 1D [N]");
        TORCH_CHECK(b.scalar_type() == at::kBFloat16 || b.scalar_type() == at::kFloat, "rowwise_fp8_w8a16_gemv: bias dtype must be bf16 or fp32");
        bias_ptr = b.data_ptr();
        bias_fp32 = (b.scalar_type() == at::kFloat);
    }

    at::Tensor y = rowwise_fp8_gemv::resolve_out_tensor(x, out, m, n);
    bool const out_fp32 = (y.scalar_type() == at::kFloat);
    bool const per_channel = (scale.numel() > 1);
    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto const* x_ptr = reinterpret_cast<rowwise_fp8_gemv::bf16 const*>(x.data_ptr());
    auto const* w_ptr = reinterpret_cast<uint8_t const*>(weight.data_ptr());
    float const* s_ptr = scale.data_ptr<float>();
    void* out_ptr = y.data_ptr();
    int64_t const xs = x.stride(0);
    int64_t const ws = weight.stride(0);
    int64_t const os = y.stride(0);
    int const num_c128 = k / 128;

    using namespace rowwise_fp8_gemv;

    ScopedL2PersistWindow l2_win(
        stream,
        x.get_device(),
        x.data_ptr(),
        static_cast<size_t>(m) * static_cast<size_t>(xs) * sizeof(bf16),
        sm120_l2_persist_enabled());

    // 16-byte aligned weight fallback (avoids 256-bit v8.b32 misaligned address fault).
    if (!w_aligned32) {
        if (m <= 4) {
            if (n <= 4096) {
                launch_fma_any_m<4, 1>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
            } else {
                launch_fma_any_m<4, 2>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
            }
        } else if (n <= 4096) {
            launch_lowreg_tc<8, 1, true, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, num_c128, per_channel, bias_fp32, pdl, out_fp32);
        } else {
            launch_lowreg_tc<4, 2, false, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, num_c128, per_channel, bias_fp32, pdl, out_fp32);
        }
        return y;
    }

    if (variant == 1 && m <= 4) {
        launch_fma_any_m<4, 1>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 2 && m <= 4) {
        launch_fma_any_m<4, 2>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 3 && m <= 4) {
        launch_fma_any_m<4, 4>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 4 && num_c128 == 12) {
        launch_exactk_tc<12, true>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 5 && num_c128 == 12) {
        launch_exactk_tc<12, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 6) {
        launch_lowreg_tc<4, 2, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, num_c128, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 7) {
        launch_lowreg_tc<8, 1, true>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, num_c128, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 8 && m <= 4) {
        launch_vec32_fma_any_m<4, 1>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 9 && m <= 4) {
        launch_vec32_fma_any_m<4, 2>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 10 && m <= 4) {
        launch_vec32_fma_any_m<4, 4>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 11 && m == 1) {
        launch_vec32_fma<1, 8, 2>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 12 && num_c128 == 12) {
        launch_exactk_multi_tc<6, 2, 1, true>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 13 && num_c128 == 12) {
        launch_exactk_multi_tc<6, 2, 1, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 14 && num_c128 == 24) {
        launch_exactk_multi_tc<4, 6, 2, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 15 && num_c128 == 24) {
        launch_exactk_multi_tc<4, 6, 4, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 16 && num_c128 == 24) {
        launch_exactk_multi_tc<6, 4, 2, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 17 && num_c128 == 24) {
        launch_exactk_multi_tc<6, 4, 4, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 18 && num_c128 == 24) {
        launch_exactk_multi_tc<8, 3, 2, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 19 && num_c128 == 24) {
        launch_exactk_multi_tc<8, 3, 4, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }
    if (variant == 20 && m <= 4) {
        launch_fma_any_m<8, 1>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        return y;
    }

    // Calibrated SM120 350W Cold-L2 auto dispatch (variant == 0):
    //   - M == 1:
    //       * Huge-N lm_head (N > 32768, K % 1024 == 0, e.g. [262144, 3072]):
    //         zero-SMEM 32B v8.b32 ring-pipelined FMA 4W RPW=4 + STG.128 FP32
    //       * General M == 1: zero-SMEM FMA (RPW=1 for N<=4096, RPW=2 for N<=32768, RPW=4 otherwise)
    //   - M == 2..4:
    //       * K == 1536, N <= 4096, M == 2: zero-SMEM FMA 4W RPW=1 (+5.7% vs qf_pdl_fp8_gemv)
    //       * K == 1536, N <= 4096, M == 3..4: exact-K WK=12 HALF_N TC
    //       * N > 32768 (lm_head [262144, 3072]): zero-SMEM FMA 4W RPW=2 (+4.4%..+4.6% vs Triton, cos=1.000000)
    //       * General M == 2..4: zero-SMEM FMA 4W RPW=2
    //   - M == 5..16:
    //       * K == 1536, N <= 4096 (gdp_out [3072, 1536]): exact-K WK=12 FULL_N TC (+11.0%..+15.8% vs qf_pdl_fp8_gemv)
    //       * General: low-reg zero-W-SMEM multi-warp-K FP16-TC (TN=8 for N<=4096, TN=32 otherwise)
    if (m == 1) {
        if (n > 32768) {
            if ((k & 1023) == 0) {
                launch_vec32_fma<1, 4, 4>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
            } else {
                launch_fma<1, 4, 4>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
            }
        } else if (n > 4096) {
            if ((k & 1023) == 0) {
                launch_vec32_fma<1, 4, 4>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
            } else {
                launch_fma<1, 4, 2>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
            }
        } else {
            launch_fma<1, 4, 1>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        }
        return y;
    }

    if (num_c128 == 12 && n <= 4096) {
        if (m == 2) {
            launch_fma<2, 4, 1>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        } else if (m <= 4) {
            launch_exactk_tc<12, true>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        } else {
            launch_exactk_tc<12, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        }
        return y;
    }

    // Specialized Exact-K=3072 GDP in_proj [18528, 3072] (4096 < N <= 32768):
    // single-wave ring-pipelined FP16-TC with tight M_PAD={4,8,16} SMEM and STG.64/STG.128 stores.
    if (num_c128 == 24 && n > 4096 && n <= 32768) {
        if (m <= 8) {
            launch_exactk_multi_tc<4, 6, 2, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        } else {
            launch_exactk_multi_tc<4, 6, 4, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, per_channel, bias_fp32, pdl, out_fp32);
        }
        return y;
    }

    if (m <= 4) {
        if (n <= 4096) {
            launch_fma_any_m<4, 1>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        } else {
            launch_fma_any_m<4, 2>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, bias_fp32, pdl, out_fp32);
        }
        return y;
    }

    if (n <= 4096) {
        launch_lowreg_tc<8, 1, true>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, num_c128, per_channel, bias_fp32, pdl, out_fp32);
    } else {
        launch_lowreg_tc<4, 2, false>(stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr, xs, ws, os, m, n, num_c128, per_channel, bias_fp32, pdl, out_fp32);
    }
    return y;
}

// ============================================================================
// SINGLE-PASS AOT CUDA ROWWISE-FP8 WEIGHT QUANTIZER (WARM-BOOT FAST PATH)
// ============================================================================
//
// Quantizes a 2D contiguous BF16/FP16 weight [N, K] into:
//   - w_fp8     [N, K] float8_e4m3fn
//   - row_scale [N]    float32
// matching quasar/kernels/sm120_online_fp8.py exact math:
//   scale[r] = max(amax(|w[r, :]|), 1e-8f) / 448.0f
//   w_fp8[r, c] = fp8_e4m3fn(clamp(w[r, c] / scale[r], -448.0f, 448.0f))
//
// Kernel dispatch:
//   1. K % 8 == 0 && K <= 1024 (aligned): 1 warp/row, 4 warps/CTA, TRUE 1-PASS
//      register-cached (<= 4 uint4/lane, zero __syncthreads(), zero global re-read).
//   2. K % 8 == 0 && 1024 < K <= 4096 (aligned): 1 CTA (256 threads)/row, TRUE 1-PASS
//      register-cached (<= 2 uint4/thread = 8 regs, LDG.128 + STG.64, zero re-read).
//   3. K % 8 == 0 && K > 4096 (aligned): 1 CTA (256 threads)/row, 2-pass L1-cached
//      vectorized LDG.128 + STG.64.
//   4. Arbitrary K / unaligned fallback: 1 CTA (256 threads)/row scalar 2-pass.
namespace rowwise_fp8_quant {

template <bool IS_BF16>
__device__ __forceinline__ float2 unpack_half2_to_f32x2(uint32_t pair) {
    if constexpr (IS_BF16) {
        return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
    } else {
        return __half22float2(*reinterpret_cast<__half2 const*>(&pair));
    }
}

template <bool IS_BF16>
__device__ __forceinline__ float load_scalar_to_f32(void const* base, int64_t idx) {
    if constexpr (IS_BF16) {
        return __bfloat162float(reinterpret_cast<__nv_bfloat16 const*>(base)[idx]);
    } else {
        return __half2float(reinterpret_cast<__half const*>(base)[idx]);
    }
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_sat(float lo, float hi) {
    uint16_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
#else
    out = static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
#endif
    return out;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_sat(float v) {
    float const clamped = fminf(fmaxf(v, -448.0f), 448.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(clamped));
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
#endif
}

template <bool IS_BF16>
__device__ __forceinline__ float uint4_absmax(uint4 const& v) {
    float2 const f0 = unpack_half2_to_f32x2<IS_BF16>(v.x);
    float2 const f1 = unpack_half2_to_f32x2<IS_BF16>(v.y);
    float2 const f2 = unpack_half2_to_f32x2<IS_BF16>(v.z);
    float2 const f3 = unpack_half2_to_f32x2<IS_BF16>(v.w);
    float m0 = fmaxf(fabsf(f0.x), fabsf(f0.y));
    float m1 = fmaxf(fabsf(f1.x), fabsf(f1.y));
    float m2 = fmaxf(fabsf(f2.x), fabsf(f2.y));
    float m3 = fmaxf(fabsf(f3.x), fabsf(f3.y));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

template <bool IS_BF16>
__device__ __forceinline__ uint2 quantize_uint4_to_e4m3x8(uint4 const& v, float inv_scale) {
    float2 const f0 = unpack_half2_to_f32x2<IS_BF16>(v.x);
    float2 const f1 = unpack_half2_to_f32x2<IS_BF16>(v.y);
    float2 const f2 = unpack_half2_to_f32x2<IS_BF16>(v.z);
    float2 const f3 = unpack_half2_to_f32x2<IS_BF16>(v.w);

    uint16_t const p0 = f32x2_to_e4m3x2_sat(
        fminf(fmaxf(f0.x * inv_scale, -448.0f), 448.0f),
        fminf(fmaxf(f0.y * inv_scale, -448.0f), 448.0f));
    uint16_t const p1 = f32x2_to_e4m3x2_sat(
        fminf(fmaxf(f1.x * inv_scale, -448.0f), 448.0f),
        fminf(fmaxf(f1.y * inv_scale, -448.0f), 448.0f));
    uint16_t const p2 = f32x2_to_e4m3x2_sat(
        fminf(fmaxf(f2.x * inv_scale, -448.0f), 448.0f),
        fminf(fmaxf(f2.y * inv_scale, -448.0f), 448.0f));
    uint16_t const p3 = f32x2_to_e4m3x2_sat(
        fminf(fmaxf(f3.x * inv_scale, -448.0f), 448.0f),
        fminf(fmaxf(f3.y * inv_scale, -448.0f), 448.0f));

    return make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ float block_reduce_max(float v) {
    constexpr int kWarps = BLOCK_THREADS / 32;
    __shared__ float s_warp[kWarps];
    int const lane = threadIdx.x & 31;
    int const warp = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < kWarps) ? s_warp[threadIdx.x] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_max(out);
        if (lane == 0) s_warp[0] = out;
    }
    __syncthreads();
    return s_warp[0];
}

// Kernel 1: True 1-pass register-cached warp-per-row (K % 8 == 0 && K <= 1024).
template <bool IS_BF16, int WARPS_PER_CTA, int MAX_ITERS>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) quantize_rowwise_fp8_warp_reg_kernel(
        uint4 const* __restrict__ w_vec,
        uint2* __restrict__ out_vec,
        float* __restrict__ scales,
        int64_t n,
        int k_vec) {
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int64_t const row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp;
    if (row >= n) return;

    uint4 const* const src = w_vec + row * static_cast<int64_t>(k_vec);
    uint2* const dst = out_vec + row * static_cast<int64_t>(k_vec);

    uint4 cached[MAX_ITERS];
    float local_max = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int const idx = lane + it * 32;
        if (idx < k_vec) {
            uint4 const v = src[idx];
            cached[it] = v;
            local_max = fmaxf(local_max, uint4_absmax<IS_BF16>(v));
        }
    }

    float const amax = warp_reduce_max(local_max);
    float const scale = __fdiv_rn(fmaxf(amax, 1e-8f), 448.0f);
    float const inv_scale = __fdiv_rn(1.0f, scale);
    if (lane == 0) scales[row] = scale;

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int const idx = lane + it * 32;
        if (idx < k_vec) {
            dst[idx] = quantize_uint4_to_e4m3x8<IS_BF16>(cached[it], inv_scale);
        }
    }
}

// Kernel 2: True 1-pass register-cached CTA-per-row (K % 8 == 0 && 1024 < K <= 4096).
template <bool IS_BF16, int BLOCK_THREADS, int MAX_ITERS>
__global__ void __launch_bounds__(BLOCK_THREADS) quantize_rowwise_fp8_block_reg_kernel(
        uint4 const* __restrict__ w_vec,
        uint2* __restrict__ out_vec,
        float* __restrict__ scales,
        int64_t n,
        int k_vec) {
    int64_t const row = static_cast<int64_t>(blockIdx.x);
    if (row >= n) return;

    uint4 const* const src = w_vec + row * static_cast<int64_t>(k_vec);
    uint2* const dst = out_vec + row * static_cast<int64_t>(k_vec);

    uint4 cached[MAX_ITERS];
    float local_max = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int const idx = static_cast<int>(threadIdx.x) + it * BLOCK_THREADS;
        if (idx < k_vec) {
            uint4 const v = src[idx];
            cached[it] = v;
            local_max = fmaxf(local_max, uint4_absmax<IS_BF16>(v));
        }
    }

    float const amax = block_reduce_max<BLOCK_THREADS>(local_max);
    float const scale = __fdiv_rn(fmaxf(amax, 1e-8f), 448.0f);
    float const inv_scale = __fdiv_rn(1.0f, scale);
    if (threadIdx.x == 0) scales[row] = scale;

#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int const idx = static_cast<int>(threadIdx.x) + it * BLOCK_THREADS;
        if (idx < k_vec) {
            dst[idx] = quantize_uint4_to_e4m3x8<IS_BF16>(cached[it], inv_scale);
        }
    }
}

// Kernel 3: L1-cached vectorized 2-pass CTA-per-row (K % 8 == 0 && K > 4096).
template <bool IS_BF16, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) quantize_rowwise_fp8_block_2pass_kernel(
        uint4 const* __restrict__ w_vec,
        uint2* __restrict__ out_vec,
        float* __restrict__ scales,
        int64_t n,
        int k_vec) {
    int64_t const row = static_cast<int64_t>(blockIdx.x);
    if (row >= n) return;

    uint4 const* const src = w_vec + row * static_cast<int64_t>(k_vec);
    uint2* const dst = out_vec + row * static_cast<int64_t>(k_vec);

    float local_max = 0.0f;
    for (int idx = static_cast<int>(threadIdx.x); idx < k_vec; idx += BLOCK_THREADS) {
        local_max = fmaxf(local_max, uint4_absmax<IS_BF16>(src[idx]));
    }

    float const amax = block_reduce_max<BLOCK_THREADS>(local_max);
    float const scale = __fdiv_rn(fmaxf(amax, 1e-8f), 448.0f);
    float const inv_scale = __fdiv_rn(1.0f, scale);
    if (threadIdx.x == 0) scales[row] = scale;

    for (int idx = static_cast<int>(threadIdx.x); idx < k_vec; idx += BLOCK_THREADS) {
        dst[idx] = quantize_uint4_to_e4m3x8<IS_BF16>(src[idx], inv_scale);
    }
}

// Kernel 4: Generic arbitrary-K / unaligned fallback.
template <bool IS_BF16, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) quantize_rowwise_fp8_generic_kernel(
        void const* __restrict__ w_in,
        uint8_t* __restrict__ out_fp8,
        float* __restrict__ scales,
        int64_t n,
        int64_t k) {
    int64_t const row = static_cast<int64_t>(blockIdx.x);
    if (row >= n) return;

    int64_t const row_base = row * k;
    float local_max = 0.0f;
    for (int64_t c = static_cast<int64_t>(threadIdx.x); c < k; c += BLOCK_THREADS) {
        local_max = fmaxf(local_max, fabsf(load_scalar_to_f32<IS_BF16>(w_in, row_base + c)));
    }

    float const amax = block_reduce_max<BLOCK_THREADS>(local_max);
    float const scale = __fdiv_rn(fmaxf(amax, 1e-8f), 448.0f);
    float const inv_scale = __fdiv_rn(1.0f, scale);
    if (threadIdx.x == 0) scales[row] = scale;

    for (int64_t c = static_cast<int64_t>(threadIdx.x); c < k; c += BLOCK_THREADS) {
        float const v = load_scalar_to_f32<IS_BF16>(w_in, row_base + c);
        out_fp8[row_base + c] = f32_to_e4m3_sat(v * inv_scale);
    }
}

template <bool IS_BF16>
inline void launch_quantize_rowwise_fp8(
        cudaStream_t stream,
        void const* w_ptr,
        uint8_t* out_ptr,
        float* scale_ptr,
        int64_t n,
        int64_t k) {
    bool const aligned_vec8 =
        (k > 0) && ((k & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_ptr) & 7u) == 0u) &&
        (k <= (static_cast<int64_t>(INT32_MAX) * 8));

    if (aligned_vec8) {
        int const k_vec = static_cast<int>(k >> 3);
        auto const* w_v = reinterpret_cast<uint4 const*>(w_ptr);
        auto* out_v = reinterpret_cast<uint2*>(out_ptr);
        if (k <= 1024) {
            constexpr int kWarpsPerCta = 4;
            dim3 const grid(static_cast<unsigned int>((n + kWarpsPerCta - 1) / kWarpsPerCta));
            dim3 const block(kWarpsPerCta * 32);
            if (k <= 256) {
                quantize_rowwise_fp8_warp_reg_kernel<IS_BF16, kWarpsPerCta, 1>
                    <<<grid, block, 0, stream>>>(w_v, out_v, scale_ptr, n, k_vec);
            } else if (k <= 512) {
                quantize_rowwise_fp8_warp_reg_kernel<IS_BF16, kWarpsPerCta, 2>
                    <<<grid, block, 0, stream>>>(w_v, out_v, scale_ptr, n, k_vec);
            } else {
                quantize_rowwise_fp8_warp_reg_kernel<IS_BF16, kWarpsPerCta, 4>
                    <<<grid, block, 0, stream>>>(w_v, out_v, scale_ptr, n, k_vec);
            }
        } else if (k <= 4096) {
            dim3 const grid(static_cast<unsigned int>(n));
            dim3 const block(256);
            if (k <= 2048) {
                quantize_rowwise_fp8_block_reg_kernel<IS_BF16, 256, 1>
                    <<<grid, block, 0, stream>>>(w_v, out_v, scale_ptr, n, k_vec);
            } else {
                quantize_rowwise_fp8_block_reg_kernel<IS_BF16, 256, 2>
                    <<<grid, block, 0, stream>>>(w_v, out_v, scale_ptr, n, k_vec);
            }
        } else {
            dim3 const grid(static_cast<unsigned int>(n));
            dim3 const block(256);
            quantize_rowwise_fp8_block_2pass_kernel<IS_BF16, 256>
                <<<grid, block, 0, stream>>>(w_v, out_v, scale_ptr, n, k_vec);
        }
    } else {
        dim3 const grid(static_cast<unsigned int>(n));
        dim3 const block(256);
        quantize_rowwise_fp8_generic_kernel<IS_BF16, 256>
            <<<grid, block, 0, stream>>>(w_ptr, out_ptr, scale_ptr, n, k);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace rowwise_fp8_quant

std::tuple<at::Tensor, at::Tensor> qf_quantize_rowwise_fp8_sm120(const at::Tensor& w) {
    TORCH_CHECK(w.is_cuda(), "qf_quantize_rowwise_fp8_sm120: w must be a CUDA tensor");
    TORCH_CHECK(w.dim() == 2, "qf_quantize_rowwise_fp8_sm120: w must be 2D [N, K]");
    TORCH_CHECK(
        w.scalar_type() == at::kBFloat16 || w.scalar_type() == at::kHalf,
        "qf_quantize_rowwise_fp8_sm120: w must be BF16 or FP16");

    at::Tensor w_contig = w.is_contiguous() ? w : w.contiguous();
    int64_t const n = w_contig.size(0);
    int64_t const k = w_contig.size(1);

    c10::cuda::CUDAGuard const guard(w_contig.device());
    at::Tensor w_fp8 = at::empty(
        {n, k}, w_contig.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor row_scale = at::empty(
        {n}, w_contig.options().dtype(at::kFloat));

    if (n == 0) {
        return std::make_tuple(w_fp8, row_scale);
    }
    if (k == 0) {
        row_scale.fill_(1e-8f / 448.0f);
        return std::make_tuple(w_fp8, row_scale);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (w_contig.scalar_type() == at::kBFloat16) {
        rowwise_fp8_quant::launch_quantize_rowwise_fp8<true>(
            stream,
            w_contig.data_ptr(),
            reinterpret_cast<uint8_t*>(w_fp8.data_ptr()),
            row_scale.data_ptr<float>(),
            n,
            k);
    } else {
        rowwise_fp8_quant::launch_quantize_rowwise_fp8<false>(
            stream,
            w_contig.data_ptr(),
            reinterpret_cast<uint8_t*>(w_fp8.data_ptr()),
            row_scale.data_ptr<float>(),
            n,
            k);
    }
    return std::make_tuple(w_fp8, row_scale);
}
