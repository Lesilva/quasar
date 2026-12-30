// SPDX-License-Identifier: Apache-2.0
// Quasar v0.29.0 Track 2C: AOT SM120 CUDA PDL GEMV for BOTH BF16 & Rowwise-FP8 (M = 1..16).
//
// Computes:
//   1. qf_pdl_bf16_gemv: out[m, n] = bf16(sum_k x[m, k] * w[n, k])
//   2. qf_pdl_fp8_gemv:  out[m, n] = bf16((sum_k x[m, k] * fp8_e4m3(w[n, k])) * scale[n])
//      (supports both per-channel scale [N] and scalar scale [1], plus bf16 or fp32 out buffers
//       rounded via bf16 to stay bit-identical to Quasar's shared next-token logits path).
//
// Key SM120 optimizations:
//   - Generalized for ANY K % 64 == 0 (first-class static/pipelined paths for K in
//     {512, 640, 1024, 2048, 2560, 3072, 4096, 6144, 8192} covering Qwen4-35B, Qwen3.8 Flash-Next,
//     and Qwen4 Flash-Next H=3072, plus generic K % 64 == 0 fallback).
//   - Programmatic Dependent Launch (PDL):
//     * Coherent pre-wait streaming weight loads (ld.global.L1::no_allocate.L2::256B.v8.b32 / .v4.u32)
//       issued BEFORE griddepcontrol.wait so weights stream from HBM while the upstream kernel drains.
//     * Adaptive trigger placement: early griddepcontrol.launch_dependents on single-wave grids
//       (<= 188 CTAs) and pre-reduction trigger on multi-wave grids to avoid SM contention while
//       still overlapping tail drain with the downstream kernel's ramp + weight prefetch.
//   - Zero global atomics / zero split-K scratch buffers (in-CTA fixed-warp-order SMEM reduction
//     or warp-shuffle reduction for M == 1 -> 100% deterministic & CUDA-graph safe across streams).
//   - Exact M <= 8 (NB=1) vs M = 9..16 (NB=2) MMA specialization + dedicated zero-SMEM M == 1
//     warp-per-row FMA kernels.
//   - Multi-regime FP8 geometry for full 188-SM occupancy & HBM3 bandwidth:
//     * Small-N (N <= 2560):  TILE_N = 8  (HALF_N m16n8k16, 128..320 CTAs, 128B coalesced W loads)
//     * Medium-N (<= 16384):  TILE_N = 32 (RN = 2 ring-pipelined, 2x X reuse, 192..512 CTAs)
//     * Huge-N (> 16384):     TILE_N = 64 (RN = 4 ring-pipelined, 4x X reuse, 512..3880 CTAs)
//   - Hardware SM120 FP8 E4M3 -> FP16 unpack (1-op cvt.rn.f16x2.e4m3x2) + native SM120 FP16
//     Tensor-Core MMA (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) with clamped BF16->FP16
//     activation conversion amortized across RN row tiles and single post-reduction w_scale[n] mul.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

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

inline bool sm120_dsmem_splitk_enabled() {
    const char* env = std::getenv("QUASAR_SM120_DSMEM_SPLITK");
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

// 32-byte vectorized loads (v8.b32 on CUDA 12.9+ PTX 8.8; 2x v4.b32 fallback on older CUDA).
#if CUDA_VERSION >= 12090
#define QF_PDL_LOAD32(QUAL, r, ptr)                                                        \
    asm volatile("ld.global" QUAL ".v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"       \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#else
#define QF_PDL_LOAD32(QUAL, r, ptr)                                                        \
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

__device__ __forceinline__ float ld_dsm_f32(void const* smem_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v;
    uint32_t const saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n\t"
        ".reg .u32 raddr;\n\t"
        "mapa.shared::cluster.u32 raddr, %1, %2;\n\t"
        "ld.shared::cluster.f32 %0, [raddr];\n\t"
        "}"
        : "=f"(v)
        : "r"(saddr), "r"(peer_rank)
        : "memory");
    return v;
#else
    (void)peer_rank;
    return *reinterpret_cast<float const*>(smem_ptr);
#endif
}

__device__ __forceinline__ void cluster_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive;\n\tbarrier.cluster.wait;" ::: "memory");
#endif
}

// 16-byte streaming / cached loads (for 16-byte FP8 chunks & M == 1 warp-per-row).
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

// Coherent streaming load issued before griddepcontrol.wait so ptxas keeps it ahead of the wait.
template <bool L2_STREAM = true>
__device__ __forceinline__ u32x8 load_u32x8_now(void const* ptr) {
    u32x8 r;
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
        QF_PDL_LOAD32(".L1::no_allocate.L2::256B", r, ptr);
    }
    return r;
}

// Non-coherent streaming load issued after griddepcontrol.wait (bypasses L1 & evicts-first in L2 to keep X hot).
template <bool L2_STREAM = true>
__device__ __forceinline__ u32x8 load_u32x8_nc(void const* ptr) {
    u32x8 r;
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
        QF_PDL_LOAD32(".nc.L1::no_allocate.L2::256B", r, ptr);
    }
    return r;
}

// Default cached 32-byte load for activations X.
__device__ __forceinline__ u32x8 load_u32x8(void const* ptr) {
    u32x8 r;
    QF_PDL_LOAD32("", r, ptr);
    return r;
}

#undef QF_PDL_LOAD32

__device__ __forceinline__ float low_bf16(uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_bf16(uint32_t pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

// Hardware bit-exact 4x E4M3 FP8 -> 2x FP16x2 (1-op cvt.rn.f16x2.e4m3x2 on SM89+/SM120).
// Every finite E4M3 value (including all E4M3 subnormals) is exact in FP16.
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

// Convert BF16x2 -> FP16x2 clamped to FP16 range so extreme BF16 outliers never overflow to Inf.
// Every finite BF16 value in [-65280, +65280] is bit-identical to [-65504, +65504] (no BF16 exists
// between 65280 [0x477F] and 65536 [0x4780]). Native SM80+/SM120 HMNMX2.BF16_V2 halves clamp ALU.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t bf2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t const lo_c = 0xc77fc77fu;
    uint32_t const hi_c = 0x477f477fu;
    uint32_t c;
    asm("max.bf16x2 %0, %1, %2;\n\t"
        "min.bf16x2 %0, %0, %3;"
        : "=r"(c)
        : "r"(bf2), "r"(lo_c), "r"(hi_c));
    float const f0 = low_bf16(c);
    float const f1 = high_bf16(c);
#else
    float const f0 = fminf(fmaxf(low_bf16(bf2), -65504.0f), 65504.0f);
    float const f1 = fminf(fmaxf(high_bf16(bf2), -65504.0f), 65504.0f);
#endif
    __half2 const h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<uint32_t const*>(&h);
}

__device__ __forceinline__ u32x8 convert_bf16x16_to_f16x16_clamped(u32x8 const& in) {
    u32x8 out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out.v[i] = bf16x2_to_f16x2_clamped(in.v[i]);
    }
    return out;
}

// Fast SM120 sigmoid matching Triton tl.sigmoid (ex2.approx.ftz.f32 + rcp.approx.ftz.f32):
// ~22-bit FP32 accuracy (>15 bits past BF16's 7-bit mantissa) while cutting ~45 ALU cycles
// and ~12 scratch registers per element vs IEEE expf + div.rn.f32.
__device__ __forceinline__ float fast_sigmoid(float z) {
    float e, inv;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(z * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
    return inv;
}

// Load 4 norm weights (1x FP32 float4 LDG.128 or 1x BF16 uint2 LDG.64) into 4 FP32 registers.
// Uses byte-offset addressing so nvcc never tail-duplicates the downstream sigmoid/gate math.
__device__ __forceinline__ void load_nw4_bytes(
        uint8_t const* __restrict__ nw_bytes, int q_idx, bool nw_fp32, float (&w)[4]) {
    if (nw_fp32) {
        float4 const wf = *reinterpret_cast<float4 const*>(nw_bytes + q_idx * 16);
        w[0] = wf.x; w[1] = wf.y; w[2] = wf.z; w[3] = wf.w;
    } else {
        uint2 const wb = *reinterpret_cast<uint2 const*>(nw_bytes + q_idx * 8);
        w[0] = low_bf16(wb.x); w[1] = high_bf16(wb.x);
        w[2] = low_bf16(wb.y); w[3] = high_bf16(wb.y);
    }
}

// Fused group_size=128 RMSNormGated (norm_before_gate=True) on 32 BF16 elements/lane across
// 4 consecutive quarter lanes within the same MMA group (4 * 32 = 128 elements) -> clamped FP16x32.
// Matches `y = bf16(x * rsqrt(mean(x^2) + eps) * norm_w * gate(z))` -> clamped FP16 for FP16-MMA.
__device__ __forceinline__ void norm_gate_bf16x32_to_f16x32(
        u32x8& x_lo,
        u32x8& x_hi,
        u32x8 const& z_lo,
        u32x8 const& z_hi,
        void const* __restrict__ nw_ptr,
        float eps,
        bool nw_fp32,
        bool sigmoid_gate,
        bool m_ok) {
    float ss = 0.0f;
    if (m_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const f0 = low_bf16(x_lo.v[i]);
            float const f1 = high_bf16(x_lo.v[i]);
            float const f2 = low_bf16(x_hi.v[i]);
            float const f3 = high_bf16(x_hi.v[i]);
            ss = fmaf(f0, f0, ss);
            ss = fmaf(f1, f1, ss);
            ss = fmaf(f2, f2, ss);
            ss = fmaf(f3, f3, ss);
        }
    }
    // Warp-convergent 4-lane reduction across quarter = 0..3 within the same group (= 128 elements).
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);

    if (!m_ok) {
        x_lo = zero_u32x8();
        x_hi = zero_u32x8();
        return;
    }

    float const inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    if (nw_fp32) {
        float const* wf = reinterpret_cast<float const*>(nw_ptr);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const w0 = wf[2 * i];
            float const w1 = wf[2 * i + 1];
            float const z0 = low_bf16(z_lo.v[i]);
            float const z1 = high_bf16(z_lo.v[i]);
            float const s0 = fast_sigmoid(z0);
            float const s1 = fast_sigmoid(z1);
            float const g0 = sigmoid_gate ? s0 : (z0 * s0);
            float const g1 = sigmoid_gate ? s1 : (z1 * s1);
            float const y0 = __bfloat162float(__float2bfloat16_rn(low_bf16(x_lo.v[i]) * inv_rms * w0 * g0));
            float const y1 = __bfloat162float(__float2bfloat16_rn(high_bf16(x_lo.v[i]) * inv_rms * w1 * g1));
            __half2 const h = __floats2half2_rn(
                fminf(fmaxf(y0, -65504.0f), 65504.0f),
                fminf(fmaxf(y1, -65504.0f), 65504.0f));
            x_lo.v[i] = *reinterpret_cast<uint32_t const*>(&h);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const w0 = wf[16 + 2 * i];
            float const w1 = wf[16 + 2 * i + 1];
            float const z0 = low_bf16(z_hi.v[i]);
            float const z1 = high_bf16(z_hi.v[i]);
            float const s0 = fast_sigmoid(z0);
            float const s1 = fast_sigmoid(z1);
            float const g0 = sigmoid_gate ? s0 : (z0 * s0);
            float const g1 = sigmoid_gate ? s1 : (z1 * s1);
            float const y0 = __bfloat162float(__float2bfloat16_rn(low_bf16(x_hi.v[i]) * inv_rms * w0 * g0));
            float const y1 = __bfloat162float(__float2bfloat16_rn(high_bf16(x_hi.v[i]) * inv_rms * w1 * g1));
            __half2 const h = __floats2half2_rn(
                fminf(fmaxf(y0, -65504.0f), 65504.0f),
                fminf(fmaxf(y1, -65504.0f), 65504.0f));
            x_hi.v[i] = *reinterpret_cast<uint32_t const*>(&h);
        }
    } else {
        u32x8 const w_lo = load_u32x8(nw_ptr);
        u32x8 const w_hi = load_u32x8(reinterpret_cast<bf16 const*>(nw_ptr) + 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const w0 = low_bf16(w_lo.v[i]);
            float const w1 = high_bf16(w_lo.v[i]);
            float const z0 = low_bf16(z_lo.v[i]);
            float const z1 = high_bf16(z_lo.v[i]);
            float const s0 = fast_sigmoid(z0);
            float const s1 = fast_sigmoid(z1);
            float const g0 = sigmoid_gate ? s0 : (z0 * s0);
            float const g1 = sigmoid_gate ? s1 : (z1 * s1);
            float const y0 = __bfloat162float(__float2bfloat16_rn(low_bf16(x_lo.v[i]) * inv_rms * w0 * g0));
            float const y1 = __bfloat162float(__float2bfloat16_rn(high_bf16(x_lo.v[i]) * inv_rms * w1 * g1));
            __half2 const h = __floats2half2_rn(
                fminf(fmaxf(y0, -65504.0f), 65504.0f),
                fminf(fmaxf(y1, -65504.0f), 65504.0f));
            x_lo.v[i] = *reinterpret_cast<uint32_t const*>(&h);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const w0 = low_bf16(w_hi.v[i]);
            float const w1 = high_bf16(w_hi.v[i]);
            float const z0 = low_bf16(z_hi.v[i]);
            float const z1 = high_bf16(z_hi.v[i]);
            float const s0 = fast_sigmoid(z0);
            float const s1 = fast_sigmoid(z1);
            float const g0 = sigmoid_gate ? s0 : (z0 * s0);
            float const g1 = sigmoid_gate ? s1 : (z1 * s1);
            float const y0 = __bfloat162float(__float2bfloat16_rn(low_bf16(x_hi.v[i]) * inv_rms * w0 * g0));
            float const y1 = __bfloat162float(__float2bfloat16_rn(high_bf16(x_hi.v[i]) * inv_rms * w1 * g1));
            __half2 const h = __floats2half2_rn(
                fminf(fmaxf(y0, -65504.0f), 65504.0f),
                fminf(fmaxf(y1, -65504.0f), 65504.0f));
            x_hi.v[i] = *reinterpret_cast<uint32_t const*>(&h);
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

// Per-batch BF16 MMA step (64 K-cols). Keeps only ONE xv (8 regs) live at a time so NB=2
// static kernels (<32,2,2,false>, <10,1,2,false>, <16,1,2,true>) achieve 0 local spills and
// full occupancy without inflating KC=2 HALF_N register counts.
template <bool HALF_N>
__device__ __forceinline__ void mma_step_bf16_k64_one(
        float (&acc)[4], u32x8 const& lo, u32x8 const& hi, u32x8 const& b) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t const a1 = HALF_N ? 0u : hi.v[2 * i];
        uint32_t const a3 = HALF_N ? 0u : hi.v[2 * i + 1];
        mma_m16n8k16(acc, lo.v[2 * i], a1, lo.v[2 * i + 1], a3, b.v[2 * i], b.v[2 * i + 1]);
    }
}

// On-the-fly 1-op FP8->FP16 unpack (4 live FP16x2 registers) + 8 native FP16 MMAs covering 128 K-cols.
// Unpacks each weight word ONCE and reuses it across all NB batch fragments (halves unpack ALU for M=9..16).
template <int NB, bool HALF_N>
__device__ __forceinline__ void mma_step_fp8_k128(
        float (&acc)[NB][4],
        u32x8 const& wl,
        u32x8 const& wh,
        u32x8 const (&x_lo)[NB],
        u32x8 const (&x_hi)[NB]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a2;
        e4m3x4_to_f16x4(wl.v[i], a0, a2);
        uint32_t a1 = 0u, a3 = 0u;
        if constexpr (!HALF_N) {
            e4m3x4_to_f16x4(wh.v[i], a1, a3);
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if constexpr (HALF_N) {
                mma_m16n8k16_f16_half(acc[b], a0, a2, x_lo[b].v[2 * i], x_lo[b].v[2 * i + 1]);
            } else {
                mma_m16n8k16_f16(acc[b], a0, a1, a2, a3, x_lo[b].v[2 * i], x_lo[b].v[2 * i + 1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a2;
        e4m3x4_to_f16x4(wl.v[4 + i], a0, a2);
        uint32_t a1 = 0u, a3 = 0u;
        if constexpr (!HALF_N) {
            e4m3x4_to_f16x4(wh.v[4 + i], a1, a3);
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if constexpr (HALF_N) {
                mma_m16n8k16_f16_half(acc[b], a0, a2, x_hi[b].v[2 * i], x_hi[b].v[2 * i + 1]);
            } else {
                mma_m16n8k16_f16(acc[b], a0, a1, a2, a3, x_hi[b].v[2 * i], x_hi[b].v[2 * i + 1]);
            }
        }
    }
}

// 64 K-column FP8 native FP16 MMA step (16 FP8 bytes/lane via uint4 -> 4 MMAs) for K % 64 == 0 fallback.
template <int NB>
__device__ __forceinline__ void mma_step_fp8_k64(
        float (&acc)[NB][4],
        uint4 const& wl,
        uint4 const& wh,
        u32x8 const (&xv)[NB]) {
    uint32_t const lw[4] = {wl.x, wl.y, wl.z, wl.w};
    uint32_t const hw[4] = {wh.x, wh.y, wh.z, wh.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a0, a2, a1, a3;
        e4m3x4_to_f16x4(lw[i], a0, a2);
        e4m3x4_to_f16x4(hw[i], a1, a3);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            mma_m16n8k16_f16(acc[b], a0, a1, a2, a3, xv[b].v[2 * i], xv[b].v[2 * i + 1]);
        }
    }
}

// Store rounded output: when destination is fp32 (shared logits buffer), round to bf16 first
// before widening to fp32 so results match bf16 + `.copy_()` bit-for-bit.
__device__ __forceinline__ void store_out(void* __restrict__ out, int64_t idx, float val, bool out_fp32) {
    bf16 const rounded = __float2bfloat16_rn(val);
    if (out_fp32) {
        reinterpret_cast<float*>(out)[idx] = __bfloat162float(rounded);
    } else {
        reinterpret_cast<bf16*>(out)[idx] = rounded;
    }
}

template <typename KernelFn, typename... Args>
inline void launch_pdl(cudaStream_t stream, dim3 grid, dim3 block, bool use_pdl, KernelFn fn, Args... args) {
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

template <typename KernelFn, typename... Args>
inline void launch_pdl_cluster(
        cudaStream_t stream, dim3 grid, dim3 block, int cluster_y, bool use_pdl, KernelFn fn, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int num_attrs = 0;
    if (use_pdl) {
        attr[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
    }
    if (cluster_y > 1) {
        attr[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attr[num_attrs].val.clusterDim.x = 1;
        attr[num_attrs].val.clusterDim.y = static_cast<unsigned int>(cluster_y);
        attr[num_attrs].val.clusterDim.z = 1;
        ++num_attrs;
    }
    cfg.attrs = attr;
    cfg.numAttrs = num_attrs;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

// ============================================================================
// FAMILY 1: BF16 PDL GEMV (M = 1..16, ANY K % 64 == 0, arbitrary N)
// ============================================================================

// 1A. Static-K unrolled MMA kernel (generalization of #58344 to K in {512,640,1024,2048,2560,3072,4096}
//     plus HALF_N=true 8-row/CTA option for higher SM utilization on narrow N such as in_proj_ba/router).
template <int KS, int KC, int NB, bool HALF_N, bool L2_STREAM = true>
__global__ void __launch_bounds__(KS * 32) bf16_gemv_static_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ w,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int kVector = 16;
    constexpr int kSpan = 64;
    constexpr int kTileN = HALF_N ? 8 : 16;
    constexpr int kEarly = (KS >= 32 && NB > 1) ? 1 : ((KC <= 2) ? KC : 2);
    __shared__ float s_part[KS][NB * 8][kTileN + 1];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    bool const lo_ok = (n0 + group) < n;
    bool const hi_ok = (!HALF_N) && ((n0 + group + 8) < n);
    int const col0 = warp * (KC * kSpan) + quarter * kVector;

    bf16 const* lo_ptr = w + static_cast<int64_t>(lo_ok ? (n0 + group) : 0) * w_stride + col0;
    bf16 const* hi_ptr = w + static_cast<int64_t>(hi_ok ? (n0 + group + 8) : 0) * w_stride + col0;

    u32x8 wl[kEarly];
    u32x8 wh[HALF_N ? 1 : kEarly];
    if constexpr (HALF_N) wh[0] = zero_u32x8();
#pragma unroll
    for (int c = 0; c < kEarly; ++c) {
        wl[c] = lo_ok ? load_u32x8_now<L2_STREAM>(lo_ptr + c * kSpan) : zero_u32x8();
        if constexpr (!HALF_N) {
            wh[c] = hi_ok ? load_u32x8_now<L2_STREAM>(hi_ptr + c * kSpan) : zero_u32x8();
        }
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[NB][4];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    }

    // Consume pre-wait chunks (kEarly chunks).
    // For KC==1 NB>1 (tight 40-reg budget in <16,1,2,true> and <10,1,2,false>), stream one batch
    // tile b at a time to keep only 1 xv (8 regs) live and eliminate all local spills.
    constexpr bool kStreamBatchX = (NB > 1) && (KC == 1 || KS >= 32);
#pragma unroll
    for (int c = 0; c < kEarly; ++c) {
        if constexpr (kStreamBatchX) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int const m_row = group + 8 * b;
                bool const ok = m_row < rows;
                bf16 const* xp = x + static_cast<int64_t>(ok ? m_row : 0) * x_stride + col0 + c * kSpan;
                u32x8 const xvb = ok ? load_u32x8(xp) : zero_u32x8();
                mma_step_bf16_k64_one<HALF_N>(acc[b], wl[c], wh[HALF_N ? 0 : c], xvb);
            }
        } else {
            u32x8 xv[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int const m_row = group + 8 * b;
                bool const ok = m_row < rows;
                bf16 const* xp = x + static_cast<int64_t>(ok ? m_row : 0) * x_stride + col0 + c * kSpan;
                xv[b] = ok ? load_u32x8(xp) : zero_u32x8();
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                mma_step_bf16_k64_one<HALF_N>(acc[b], wl[c], wh[HALF_N ? 0 : c], xv[b]);
            }
        }
    }

    // Stream remaining chunks (if KC > kEarly) one chunk at a time to avoid register spilling.
#pragma unroll
    for (int c = kEarly; c < KC; ++c) {
        u32x8 const wlc = lo_ok ? load_u32x8_nc<L2_STREAM>(lo_ptr + c * kSpan) : zero_u32x8();
        u32x8 whc = zero_u32x8();
        if constexpr (!HALF_N) {
            whc = hi_ok ? load_u32x8_nc<L2_STREAM>(hi_ptr + c * kSpan) : zero_u32x8();
        }
        if constexpr (kStreamBatchX) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int const m_row = group + 8 * b;
                bool const ok = m_row < rows;
                bf16 const* xp = x + static_cast<int64_t>(ok ? m_row : 0) * x_stride + col0 + c * kSpan;
                u32x8 const xvb = ok ? load_u32x8(xp) : zero_u32x8();
                mma_step_bf16_k64_one<HALF_N>(acc[b], wlc, whc, xvb);
            }
        } else {
            u32x8 xv[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int const m_row = group + 8 * b;
                bool const ok = m_row < rows;
                bf16 const* xp = x + static_cast<int64_t>(ok ? m_row : 0) * x_stride + col0 + c * kSpan;
                xv[b] = ok ? load_u32x8(xp) : zero_u32x8();
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                mma_step_bf16_k64_one<HALF_N>(acc[b], wlc, whc, xv[b]);
            }
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int b = 0; b < NB; ++b) {
        int const col = b * 8 + quarter * 2;
        s_part[warp][col][group] = acc[b][0];
        s_part[warp][col + 1][group] = acc[b][1];
        if constexpr (!HALF_N) {
            s_part[warp][col][group + 8] = acc[b][2];
            s_part[warp][col + 1][group + 8] = acc[b][3];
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
            store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum, out_fp32);
        }
    }
}

// 1B. Generic streaming-K BF16 MMA kernel for ANY K % 64 == 0 (e.g., K=6144, K=8192, or arbitrary).
template <int KS, int NB, bool HALF_N, bool L2_STREAM = true>
__global__ void __launch_bounds__(KS * 32, 1) bf16_gemv_generic_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ w,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_chunks,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int kVector = 16;
    constexpr int kSpan = 64;
    constexpr int kTileN = HALF_N ? 8 : 16;
    __shared__ float s_part[KS][NB * 8][kTileN + 1];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    bool const lo_ok = (n0 + group) < n;
    bool const hi_ok = (!HALF_N) && ((n0 + group + 8) < n);

    bf16 const* lo_ptr = w + static_cast<int64_t>(lo_ok ? (n0 + group) : 0) * w_stride + quarter * kVector;
    bf16 const* hi_ptr = w + static_cast<int64_t>(hi_ok ? (n0 + group + 8) : 0) * w_stride + quarter * kVector;

    u32x8 wl_cur = zero_u32x8();
    u32x8 wh_cur = zero_u32x8();
    if (warp < num_chunks) {
        int64_t const k_off0 = static_cast<int64_t>(warp) * kSpan;
        wl_cur = lo_ok ? load_u32x8_now<L2_STREAM>(lo_ptr + k_off0) : zero_u32x8();
        if constexpr (!HALF_N) {
            wh_cur = hi_ok ? load_u32x8_now<L2_STREAM>(hi_ptr + k_off0) : zero_u32x8();
        }
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[NB][4];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    }

    for (int c = warp; c < num_chunks; c += KS) {
        int64_t const k_off = static_cast<int64_t>(c) * kSpan;
        int const c_next = c + KS;
        bool const has_next = (c_next < num_chunks);

        u32x8 xv[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            int const m_row = group + 8 * b;
            bool const ok = m_row < rows;
            bf16 const* xp = x + static_cast<int64_t>(ok ? m_row : 0) * x_stride + k_off + quarter * kVector;
            xv[b] = ok ? load_u32x8(xp) : zero_u32x8();
        }

        u32x8 wl_nxt = zero_u32x8();
        u32x8 wh_nxt = zero_u32x8();
        if (has_next) {
            int64_t const k_off_next = static_cast<int64_t>(c_next) * kSpan;
            wl_nxt = lo_ok ? load_u32x8_nc<L2_STREAM>(lo_ptr + k_off_next) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = hi_ok ? load_u32x8_nc<L2_STREAM>(hi_ptr + k_off_next) : zero_u32x8();
            }
        }

#pragma unroll
        for (int b = 0; b < NB; ++b) {
            mma_step_bf16_k64_one<HALF_N>(acc[b], wl_cur, wh_cur, xv[b]);
        }
        wl_cur = wl_nxt;
        if constexpr (!HALF_N) wh_cur = wh_nxt;
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int b = 0; b < NB; ++b) {
        int const col = b * 8 + quarter * 2;
        s_part[warp][col][group] = acc[b][0];
        s_part[warp][col + 1][group] = acc[b][1];
        if constexpr (!HALF_N) {
            s_part[warp][col][group + 8] = acc[b][2];
            s_part[warp][col + 1][group + 8] = acc[b][3];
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
            store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum, out_fp32);
        }
    }
}

// 1C. Dedicated zero-SMEM M == 1 warp-per-row BF16 PDL FMA kernel (32B/lane = 1024B/warp coalesced).
template <int WARPS_PER_CTA, int ROWS_PER_WARP, bool L2_STREAM = true>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) bf16_gemv_m1_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ w,
        void* __restrict__ out,
        int64_t w_stride,
        int n,
        int k,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const row_base = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    int const col0 = lane * 16;

    bf16 const* row_ptr[ROWS_PER_WARP];
    bool row_ok[ROWS_PER_WARP];
    u32x8 w_cur[ROWS_PER_WARP];
    float acc[ROWS_PER_WARP];

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_ok[r] = (row_base + r) < n;
        row_ptr[r] = w + static_cast<int64_t>(row_ok[r] ? (row_base + r) : 0) * w_stride;
        acc[r] = 0.0f;
        w_cur[r] = (row_ok[r] && col0 < k) ? load_u32x8_now<L2_STREAM>(row_ptr[r] + col0) : zero_u32x8();
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    for (int col = col0; col < k; col += 512) {
        u32x8 const xv = load_u32x8(x + col);
        int const col_next = col + 512;
        bool const has_next = (col_next < k);

        u32x8 w_nxt[ROWS_PER_WARP];
        if (has_next) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                w_nxt[r] = row_ok[r] ? load_u32x8_nc<L2_STREAM>(row_ptr[r] + col_next) : zero_u32x8();
            }
        }

        float xf_lo[8], xf_hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xf_lo[i] = low_bf16(xv.v[i]);
            xf_hi[i] = high_bf16(xv.v[i]);
        }

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float sum = acc[r];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum = fmaf(low_bf16(w_cur[r].v[i]), xf_lo[i], sum);
                sum = fmaf(high_bf16(w_cur[r].v[i]), xf_hi[i], sum);
            }
            acc[r] = sum;
            if (has_next) w_cur[r] = w_nxt[r];
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0 && row_ok[r]) {
            store_out(out, row_base + r, v, out_fp32);
        }
    }
}

// ============================================================================
// FAMILY 2: ROWWISE-FP8 PDL GEMV (M = 1..16, ANY K % 64 == 0, arbitrary N)
// ============================================================================

// 2A. Unified Ring-Pipelined SM120 FP8 -> Native FP16 MMA kernel for K % 128 == 0.
//     - Each lane loads 32 contiguous FP8 bytes (u32x8, 128B cache-line coalesced across 4 quarters)
//       covering 128 K-columns = 8 native FP16 MMAs (m16n8k16.f32.f16.f16.f32) with 1-op FP8->FP16 unpack.
//     - RN in {1, 2, 4} tiles per CTA (TILE_N = 8 [HALF_N], 16, 32, 64) convert X (BF16->clamped FP16)
//       ONCE per K-chunk and reuse it across all RN row tiles, overlapping HBM prefetch of tile r=1
//       (or next K-chunk) with both X conversion and tile r=0 MMAs.
//     - Single-barrier bank-conflict-free SMEM reduction (stride = kRedTileN + 4) whenever SMEM <= 44 KB.
template <int KS, int RN, int NB, bool HALF_N, bool L2_STREAM = true>
__global__ void __launch_bounds__(KS * 32) fp8_gemv_mma_k128_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_chunks,
        bool per_channel,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    constexpr int kFullStride = kTileN + 4;
    constexpr bool kSingleBarrier = (KS * NB * 8 * kFullStride * static_cast<int>(sizeof(float))) <= 45056;
    constexpr int kRedRN = kSingleBarrier ? RN : (RN > 1 ? 2 : 1);
    constexpr int kRedTileN = kRedRN * TW;
    constexpr int kRedStride = kRedTileN + 4;
    static_assert(RN % kRedRN == 0, "RN must be divisible by kRedRN");
    __shared__ float s_part[KS][NB * 8][kRedStride];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;

    // Compact base pointers + constant row-tile stride (saves 4*(RN-1) pointer registers).
    int const row_lo0 = n0 + group;
    int const row_hi0 = n0 + group + 8;
    uint8_t const* const w_lo0 =
        w + ((row_lo0 < n) ? static_cast<int64_t>(row_lo0) * w_stride : 0) + quarter * 32;
    uint8_t const* const w_hi0 =
        (!HALF_N) ? (w + ((row_hi0 < n) ? static_cast<int64_t>(row_hi0) * w_stride : 0) + quarter * 32) : nullptr;
    int64_t const w_step = static_cast<int64_t>(TW) * w_stride;

    // Pre-wait streaming weight prefetch: issue tile r=0 for chunk c=warp BEFORE griddepcontrol.wait!
    u32x8 wl_cur = zero_u32x8();
    u32x8 wh_cur = zero_u32x8();
    if (warp < num_chunks) {
        int64_t const k_off0 = static_cast<int64_t>(warp) * 128;
        wl_cur = (row_lo0 < n) ? load_u32x8_now<L2_STREAM>(w_lo0 + k_off0) : zero_u32x8();
        if constexpr (!HALF_N) {
            wh_cur = (row_hi0 < n) ? load_u32x8_now<L2_STREAM>(w_hi0 + k_off0) : zero_u32x8();
        }
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            acc[r][b][0] = acc[r][b][1] = acc[r][b][2] = acc[r][b][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int c = warp; c < num_chunks; c += KS) {
        int64_t const k_off = static_cast<int64_t>(c) * 128;
        int const c_next = c + KS;
        bool const has_next = (c_next < num_chunks);
        int64_t const k_off_next = static_cast<int64_t>(c_next) * 128;

        // Issue all X loads back-to-back first for L1/L2 MLP.
        u32x8 x_lo[NB], x_hi[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            int const m_row = group + 8 * b;
            bool const m_ok = (m_row < rows);
            bf16 const* xp = x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride + k_off + quarter * 32;
            x_lo[b] = m_ok ? load_u32x8(xp) : zero_u32x8();
            x_hi[b] = m_ok ? load_u32x8(xp + 16) : zero_u32x8();
        }

        // Issue next HBM weight load BEFORE BF16->FP16 X conversion so DRAM latency hides behind both X CVT and r=0 MMA!
        u32x8 wl_nxt = zero_u32x8();
        u32x8 wh_nxt = zero_u32x8();
        if constexpr (RN > 1) {
            wl_nxt = ((row_lo0 + TW) < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + w_step + k_off) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = ((row_hi0 + TW) < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + w_step + k_off) : zero_u32x8();
            }
        } else if (has_next) {
            wl_nxt = (row_lo0 < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + k_off_next) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = (row_hi0 < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + k_off_next) : zero_u32x8();
            }
        }

        // Convert activation X (BF16 -> clamped FP16) ONCE per K-chunk and reuse across all RN output tiles!
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            x_lo[b] = convert_bf16x16_to_f16x16_clamped(x_lo[b]);
            x_hi[b] = convert_bf16x16_to_f16x16_clamped(x_hi[b]);
        }

        // Tile r = 0
        mma_step_fp8_k128<NB, HALF_N>(acc[0], wl_cur, wh_cur, x_lo, x_hi);
        wl_cur = wl_nxt;
        if constexpr (!HALF_N) wh_cur = wh_nxt;

        // Remaining tiles r = 1 .. RN - 1
#pragma unroll
        for (int r = 1; r < RN; ++r) {
            u32x8 wl_n = zero_u32x8();
            u32x8 wh_n = zero_u32x8();
            if (r + 1 < RN) {
                wl_n = ((row_lo0 + (r + 1) * TW) < n)
                           ? load_u32x8_nc<L2_STREAM>(w_lo0 + static_cast<int64_t>(r + 1) * w_step + k_off)
                           : zero_u32x8();
                if constexpr (!HALF_N) {
                    wh_n = ((row_hi0 + (r + 1) * TW) < n)
                               ? load_u32x8_nc<L2_STREAM>(w_hi0 + static_cast<int64_t>(r + 1) * w_step + k_off)
                               : zero_u32x8();
                }
            } else if (has_next) {
                wl_n = (row_lo0 < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + k_off_next) : zero_u32x8();
                if constexpr (!HALF_N) {
                    wh_n = (row_hi0 < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + k_off_next) : zero_u32x8();
                }
            }

            mma_step_fp8_k128<NB, HALF_N>(acc[r], wl_cur, wh_cur, x_lo, x_hi);
            wl_cur = wl_n;
            if constexpr (!HALF_N) wh_cur = wh_n;
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

    // Deterministic fixed-warp-order SMEM reduction (single barrier when SMEM <= 44 KB) + post-reduction w_scale[n] mul.
#pragma unroll
    for (int g = 0; g < RN; g += kRedRN) {
        if (g > 0) __syncthreads();
#pragma unroll
        for (int lr = 0; lr < kRedRN; ++lr) {
            int const r = g + lr;
            int const off = lr * TW;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int const col = b * 8 + quarter * 2;
                s_part[warp][col][off + group] = acc[r][b][0];
                s_part[warp][col + 1][off + group] = acc[r][b][1];
                if constexpr (!HALF_N) {
                    s_part[warp][col][off + group + 8] = acc[r][b][2];
                    s_part[warp][col + 1][off + group + 8] = acc[r][b][3];
                }
            }
        }
        __syncthreads();

        int const n_base = n0 + g * TW;
        for (int idx = tid; idx < NB * 8 * kRedTileN; idx += KS * 32) {
            int const batch = idx / kRedTileN;
            int const rr = idx % kRedTileN;
            int const n_idx = n_base + rr;
            if (batch < rows && n_idx < n) {
                float sum = s_part[0][batch][rr];
#pragma unroll
                for (int s = 1; s < KS; ++s) {
                    sum = __fadd_rn(sum, s_part[s][batch][rr]);
                }
                float const sc = per_channel ? scale[n_idx] : scale[0];
                store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum * sc, out_fp32);
            }
        }
    }
}

// 2B. Generic K % 64 == 0 FP8 -> Native FP16 MMA fallback (16-byte uint4 weight loads, handles K % 128 != 0 or 16B alignment).
template <int KS, int NB, bool L2_STREAM = true>
__global__ void __launch_bounds__(KS * 32) fp8_gemv_mma_k64_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_chunks,
        bool per_channel,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int kTileN = 16;
    __shared__ float s_part[KS][NB * 8][kTileN + 4];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    bool const lo_ok = (n0 + group) < n;
    bool const hi_ok = (n0 + group + 8) < n;

    uint8_t const* lo_ptr = w + static_cast<int64_t>(lo_ok ? (n0 + group) : 0) * w_stride + quarter * 16;
    uint8_t const* hi_ptr = w + static_cast<int64_t>(hi_ok ? (n0 + group + 8) : 0) * w_stride + quarter * 16;

    uint4 wl_cur = zero_uint4();
    uint4 wh_cur = zero_uint4();
    if (warp < num_chunks) {
        int const k_off0 = warp * 64;
        wl_cur = lo_ok ? load_u32x4_now<L2_STREAM>(lo_ptr + k_off0) : zero_uint4();
        wh_cur = hi_ok ? load_u32x4_now<L2_STREAM>(hi_ptr + k_off0) : zero_uint4();
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[NB][4];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    }

    for (int c = warp; c < num_chunks; c += KS) {
        int const k_off = c * 64;
        int const c_next = c + KS;
        bool const has_next = (c_next < num_chunks);

        u32x8 xv[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            int const m_row = group + 8 * b;
            bool const m_ok = (m_row < rows);
            bf16 const* xp = x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride + k_off + quarter * 16;
            xv[b] = m_ok ? load_u32x8(xp) : zero_u32x8();
        }

        uint4 wl_nxt = zero_uint4();
        uint4 wh_nxt = zero_uint4();
        if (has_next) {
            int const k_off_next = c_next * 64;
            wl_nxt = lo_ok ? load_u32x4_nc<L2_STREAM>(lo_ptr + k_off_next) : zero_uint4();
            wh_nxt = hi_ok ? load_u32x4_nc<L2_STREAM>(hi_ptr + k_off_next) : zero_uint4();
        }

#pragma unroll
        for (int b = 0; b < NB; ++b) {
            xv[b] = convert_bf16x16_to_f16x16_clamped(xv[b]);
        }

        mma_step_fp8_k64<NB>(acc, wl_cur, wh_cur, xv);
        wl_cur = wl_nxt;
        wh_cur = wh_nxt;
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int b = 0; b < NB; ++b) {
        int const col = b * 8 + quarter * 2;
        s_part[warp][col][group] = acc[b][0];
        s_part[warp][col + 1][group] = acc[b][1];
        s_part[warp][col][group + 8] = acc[b][2];
        s_part[warp][col + 1][group + 8] = acc[b][3];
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
            float const sc = per_channel ? scale[n_idx] : scale[0];
            store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum * sc, out_fp32);
        }
    }
}

// 2C. Dedicated zero-SMEM M == 1 warp-per-row FP8 PDL FMA kernel (16B/lane = 512B/warp coalesced).
//     Dual FP32 accumulators halve FFMA latency dependency chains; ROWS_PER_WARP in {1, 2, 4} scales
//     X reuse and HBM MLP from narrow N up to lm_head (N = 248320).
template <int WARPS_PER_CTA, int ROWS_PER_WARP, bool L2_STREAM = true>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) fp8_gemv_m1_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void* __restrict__ out,
        int64_t w_stride,
        int n,
        int k,
        bool per_channel,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const row_base = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    int const col0 = lane * 16;

    uint8_t const* const row_ptr0 =
        w + static_cast<int64_t>((row_base < n) ? row_base : 0) * w_stride;
    bool row_ok[ROWS_PER_WARP];
    uint4 w_cur[ROWS_PER_WARP];
    float acc0[ROWS_PER_WARP];
    float acc1[ROWS_PER_WARP];

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_ok[r] = (row_base + r) < n;
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
        w_cur[r] = (row_ok[r] && col0 < k)
                       ? load_u32x4_now<L2_STREAM>(row_ptr0 + static_cast<int64_t>(r) * w_stride + col0)
                       : zero_uint4();
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    for (int col = col0; col < k; col += 512) {
        u32x8 const xv = load_u32x8(x + col);
        int const col_next = col + 512;
        bool const has_next = (col_next < k);

        uint4 w_nxt[ROWS_PER_WARP];
        if (has_next) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                w_nxt[r] = row_ok[r]
                               ? load_u32x4_nc<L2_STREAM>(row_ptr0 + static_cast<int64_t>(r) * w_stride + col_next)
                               : zero_uint4();
            }
        }

        float xf_lo[8], xf_hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xf_lo[i] = low_bf16(xv.v[i]);
            xf_hi[i] = high_bf16(xv.v[i]);
        }

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            uint32_t const qw[4] = {w_cur[r].x, w_cur[r].y, w_cur[r].z, w_cur[r].w};
            float s0 = acc0[r];
            float s1 = acc1[r];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t h0, h1;
                e4m3x4_to_f16x4(qw[i], h0, h1);
                float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                s0 = fmaf(f0.x, xf_lo[2 * i], s0);
                s1 = fmaf(f0.y, xf_hi[2 * i], s1);
                s0 = fmaf(f1.x, xf_lo[2 * i + 1], s0);
                s1 = fmaf(f1.y, xf_hi[2 * i + 1], s1);
            }
            acc0[r] = s0;
            acc1[r] = s1;
            if (has_next) w_cur[r] = w_nxt[r];
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float v = acc0[r] + acc1[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0 && row_ok[r]) {
            int const n_idx = row_base + r;
            float const sc = per_channel ? scale[n_idx] : scale[0];
            store_out(out, n_idx, v * sc, out_fp32);
        }
    }
}

// 2D. Batched Warp-per-Row FP8 PDL FMA kernel (M = 1..4, zero SMEM, zero barriers).
//     Supports both BF16 activations (INPUT_F16=false) and L2-resident pre-normed FP16 activations
//     (INPUT_F16=true). Unpacks each FP8 weight chunk ONCE via 1-op cvt.rn.f16x2.e4m3x2 and reuses
//     it across all M_CAP rows with dual FP32 accumulators to break FFMA latency chains.
template <int M_CAP, int WARPS_PER_CTA, int ROWS_PER_WARP, bool INPUT_F16, bool L2_STREAM = true>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) fp8_gemv_batched_fma_kernel(
        void const* __restrict__ x_raw,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int k,
        bool per_channel,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const row_base = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    int const col0 = lane * 16;

    uint8_t const* const row_ptr0 =
        w + static_cast<int64_t>((row_base < n) ? row_base : 0) * w_stride;
    bool row_ok[ROWS_PER_WARP];
    uint4 w_cur[ROWS_PER_WARP];
    float acc0[ROWS_PER_WARP][M_CAP];
    float acc1[ROWS_PER_WARP][M_CAP];

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_ok[r] = (row_base + r) < n;
        w_cur[r] = (row_ok[r] && col0 < k)
                       ? load_u32x4_now<L2_STREAM>(row_ptr0 + static_cast<int64_t>(r) * w_stride + col0)
                       : zero_uint4();
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc0[r][m] = 0.0f;
            acc1[r][m] = 0.0f;
        }
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    uint16_t const* const x16 = reinterpret_cast<uint16_t const*>(x_raw);
    for (int col = col0; col < k; col += 512) {
        int const col_next = col + 512;
        bool const has_next = (col_next < k);

        u32x8 xv[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            xv[m] = (m < rows) ? load_u32x8(x16 + static_cast<int64_t>(m) * x_stride + col) : zero_u32x8();
        }

        uint4 w_nxt[ROWS_PER_WARP];
        if (has_next) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                w_nxt[r] = row_ok[r]
                               ? load_u32x4_nc<L2_STREAM>(row_ptr0 + static_cast<int64_t>(r) * w_stride + col_next)
                               : zero_uint4();
            }
        }

        float xf_lo[M_CAP][8], xf_hi[M_CAP][8];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (INPUT_F16) {
                    float2 const f = __half22float2(*reinterpret_cast<__half2 const*>(&xv[m].v[i]));
                    xf_lo[m][i] = f.x;
                    xf_hi[m][i] = f.y;
                } else {
                    xf_lo[m][i] = low_bf16(xv[m].v[i]);
                    xf_hi[m][i] = high_bf16(xv[m].v[i]);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            uint32_t const qw[4] = {w_cur[r].x, w_cur[r].y, w_cur[r].z, w_cur[r].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t h0, h1;
                e4m3x4_to_f16x4(qw[i], h0, h1);
                float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
#pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    acc0[r][m] = fmaf(f0.x, xf_lo[m][2 * i], acc0[r][m]);
                    acc1[r][m] = fmaf(f0.y, xf_hi[m][2 * i], acc1[r][m]);
                    acc0[r][m] = fmaf(f1.x, xf_lo[m][2 * i + 1], acc0[r][m]);
                    acc1[r][m] = fmaf(f1.y, xf_hi[m][2 * i + 1], acc1[r][m]);
                }
            }
            if (has_next) w_cur[r] = w_nxt[r];
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if (!row_ok[r]) continue;
        int const n_idx = row_base + r;
        float const sc = (lane == 0) ? (per_channel ? scale[n_idx] : scale[0]) : 0.0f;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m >= rows) break;
            float v = acc0[r][m] + acc1[r][m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                store_out(out, static_cast<int64_t>(m) * out_stride + n_idx, v * sc, out_fp32);
            }
        }
    }
}

// ============================================================================
// FAMILY 3: FUSED RMSNORM-GATED (group_size=128) + ROWWISE-FP8 PDL GEMV (M = 1..16)
// ============================================================================

// 3A-0. L2-resident Stage-1 RMSNormGated (G=128) -> clamped FP16 pre-pass (<=196 KB in workspace).
//       1 warp = 128 elements (exact 5-op warp-shuffle RMSNorm). Triggers Stage-2 PDL immediately
//       after pdl_wait so Stage-2 pre-wait HBM FP8 weight loads overlap 100% with norm+gate ALU!
//       Always uses 4 warps/CTA (128 threads) so Qwen4/Venus M<=16 stay single-wave (<=192 CTAs)
//       with zero multi-wave PDL workspace overlap.
__global__ void __launch_bounds__(128) norm_gate_to_f16_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ z,
        void const* __restrict__ norm_w,
        __half* __restrict__ x_f16,
        int64_t x_stride,
        int64_t z_stride,
        int rows,
        int k,
        float eps,
        bool sigmoid_gate,
        bool nw_fp32,
        bool nw_full,
        bool pdl) {
    int const grp_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    int const num_grps = k >> 7;
    int const m = static_cast<int>(blockIdx.y);
    if (m >= rows || grp_id >= num_grps) return;
    int const lane = threadIdx.x & 31;
    int const col = (grp_id << 7) + (lane << 2);

    // Pre-wait static norm_w load.
    float nw[4];
    int const nw_off = nw_full ? col : (lane << 2);
    if (nw_fp32) {
        float4 const wf = *reinterpret_cast<float4 const*>(reinterpret_cast<float const*>(norm_w) + nw_off);
        nw[0] = wf.x; nw[1] = wf.y; nw[2] = wf.z; nw[3] = wf.w;
    } else {
        uint2 const wb = *reinterpret_cast<uint2 const*>(reinterpret_cast<bf16 const*>(norm_w) + nw_off);
        nw[0] = low_bf16(wb.x); nw[1] = high_bf16(wb.x);
        nw[2] = low_bf16(wb.y); nw[3] = high_bf16(wb.y);
    }

    pdl_wait(pdl);
    pdl_trigger(pdl);

    uint2 const xv = *reinterpret_cast<uint2 const*>(x + static_cast<int64_t>(m) * x_stride + col);
    uint2 const zv = *reinterpret_cast<uint2 const*>(z + static_cast<int64_t>(m) * z_stride + col);
    float const xf[4] = {low_bf16(xv.x), high_bf16(xv.x), low_bf16(xv.y), high_bf16(xv.y)};
    float const zf[4] = {low_bf16(zv.x), high_bf16(zv.x), low_bf16(zv.y), high_bf16(zv.y)};
    float ss = fmaf(xf[0], xf[0], fmaf(xf[1], xf[1], fmaf(xf[2], xf[2], xf[3] * xf[3])));
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    float const inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    uint32_t h_out[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int const i0 = 2 * p;
        int const i1 = 2 * p + 1;
        float const s0 = fast_sigmoid(zf[i0]);
        float const s1 = fast_sigmoid(zf[i1]);
        float const g0 = sigmoid_gate ? s0 : (zf[i0] * s0);
        float const g1 = sigmoid_gate ? s1 : (zf[i1] * s1);
        __nv_bfloat162 const bf2 = __floats2bfloat162_rn(
            xf[i0] * inv_rms * nw[i0] * g0,
            xf[i1] * inv_rms * nw[i1] * g1);
        h_out[p] = bf16x2_to_f16x2_clamped(*reinterpret_cast<uint32_t const*>(&bf2));
    }
    *reinterpret_cast<uint2*>(x_f16 + static_cast<int64_t>(m) * k + col) = make_uint2(h_out[0], h_out[1]);
}

// 3A-1. Stage-2 Pure-FP16-Input FP8-TC GEMV (0 BF16->FP16 conversion, 0 norm/gate, 0 splitk_reduce!).
template <int KS, int RN, int NB, bool HALF_N, bool L2_STREAM = true>
__global__ void __launch_bounds__(KS * 32) fp8_gemv_f16in_mma_k128_kernel(
        __half const* __restrict__ x,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_chunks,
        bool per_channel,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    constexpr int kFullStride = kTileN + 4;
    constexpr bool kSingleBarrier = (KS * NB * 8 * kFullStride * static_cast<int>(sizeof(float))) <= 45056;
    constexpr int kRedRN = kSingleBarrier ? RN : (RN > 1 ? 2 : 1);
    constexpr int kRedTileN = kRedRN * TW;
    constexpr int kRedStride = kRedTileN + 4;
    static_assert(RN % kRedRN == 0, "RN must be divisible by kRedRN");
    __shared__ float s_part[KS][NB * 8][kRedStride];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;

    int const row_lo0 = n0 + group;
    int const row_hi0 = n0 + group + 8;
    uint8_t const* const w_lo0 =
        w + ((row_lo0 < n) ? static_cast<int64_t>(row_lo0) * w_stride : 0) + quarter * 32;
    uint8_t const* const w_hi0 =
        (!HALF_N) ? (w + ((row_hi0 < n) ? static_cast<int64_t>(row_hi0) * w_stride : 0) + quarter * 32) : nullptr;
    int64_t const w_step = static_cast<int64_t>(TW) * w_stride;

    u32x8 wl_cur = zero_u32x8();
    u32x8 wh_cur = zero_u32x8();
    if (warp < num_chunks) {
        int64_t const k_off0 = static_cast<int64_t>(warp) * 128;
        wl_cur = (row_lo0 < n) ? load_u32x8_now<L2_STREAM>(w_lo0 + k_off0) : zero_u32x8();
        if constexpr (!HALF_N) {
            wh_cur = (row_hi0 < n) ? load_u32x8_now<L2_STREAM>(w_hi0 + k_off0) : zero_u32x8();
        }
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            acc[r][b][0] = acc[r][b][1] = acc[r][b][2] = acc[r][b][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int c = warp; c < num_chunks; c += KS) {
        int64_t const k_off = static_cast<int64_t>(c) * 128;
        int const c_next = c + KS;
        bool const has_next = (c_next < num_chunks);
        int64_t const k_off_next = static_cast<int64_t>(c_next) * 128;

        u32x8 x_lo[NB], x_hi[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            int const m_row = group + 8 * b;
            bool const m_ok = (m_row < rows);
            __half const* xp = x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride + k_off + quarter * 32;
            x_lo[b] = m_ok ? load_u32x8(xp) : zero_u32x8();
            x_hi[b] = m_ok ? load_u32x8(xp + 16) : zero_u32x8();
        }

        u32x8 wl_nxt = zero_u32x8();
        u32x8 wh_nxt = zero_u32x8();
        if constexpr (RN > 1) {
            wl_nxt = ((row_lo0 + TW) < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + w_step + k_off) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = ((row_hi0 + TW) < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + w_step + k_off) : zero_u32x8();
            }
        } else if (has_next) {
            wl_nxt = (row_lo0 < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + k_off_next) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = (row_hi0 < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + k_off_next) : zero_u32x8();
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
                wl_n = ((row_lo0 + (r + 1) * TW) < n)
                           ? load_u32x8_nc<L2_STREAM>(w_lo0 + static_cast<int64_t>(r + 1) * w_step + k_off)
                           : zero_u32x8();
                if constexpr (!HALF_N) {
                    wh_n = ((row_hi0 + (r + 1) * TW) < n)
                               ? load_u32x8_nc<L2_STREAM>(w_hi0 + static_cast<int64_t>(r + 1) * w_step + k_off)
                               : zero_u32x8();
                }
            } else if (has_next) {
                wl_n = (row_lo0 < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + k_off_next) : zero_u32x8();
                if constexpr (!HALF_N) {
                    wh_n = (row_hi0 < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + k_off_next) : zero_u32x8();
                }
            }
            mma_step_fp8_k128<NB, HALF_N>(acc[r], wl_cur, wh_cur, x_lo, x_hi);
            wl_cur = wl_n;
            if constexpr (!HALF_N) wh_cur = wh_n;
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int g = 0; g < RN; g += kRedRN) {
        if (g > 0) __syncthreads();
#pragma unroll
        for (int lr = 0; lr < kRedRN; ++lr) {
            int const r = g + lr;
            int const off = lr * TW;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int const col = b * 8 + quarter * 2;
                s_part[warp][col][off + group] = acc[r][b][0];
                s_part[warp][col + 1][off + group] = acc[r][b][1];
                if constexpr (!HALF_N) {
                    s_part[warp][col][off + group + 8] = acc[r][b][2];
                    s_part[warp][col + 1][off + group + 8] = acc[r][b][3];
                }
            }
        }
        __syncthreads();

        int const n_base = n0 + g * TW;
        for (int idx = tid; idx < NB * 8 * kRedTileN; idx += KS * 32) {
            int const batch = idx / kRedTileN;
            int const rr = idx % kRedTileN;
            int const n_idx = n_base + rr;
            if (batch < rows && n_idx < n) {
                float sum = s_part[0][batch][rr];
#pragma unroll
                for (int s = 1; s < KS; ++s) {
                    sum = __fadd_rn(sum, s_part[s][batch][rr]);
                }
                float const sc = per_channel ? scale[n_idx] : scale[0];
                store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum * sc, out_fp32);
            }
        }
    }
}
//
// Each k128 chunk IS one exact group_size=128 RMSNormGated group: the 4 consecutive
// quarter lanes within each MMA group hold all 128 elements of x[m, g*128 : (g+1)*128],
// so exact FP32 sum-of-squares takes only 2 warp shuffles (__shfl_xor_sync 1, 2) with
// zero SMEM and zero extra barriers. Supports both shared [128] and full [K] norm weights
// (BF16 or FP32), strided z [M, K] views, silu/sigmoid gate, and single-split or
// deterministic workspace split-K with SM120 PDL.
// SPLIT_K_MODE: 0 = single-split direct store, 1 = workspace split-K, 2 = SM120 DSMEM cluster split-K.
template <int KS, int RN, int NB, bool HALF_N, int SPLIT_K_MODE, bool L2_STREAM = true>
__global__ void __launch_bounds__(KS * 32) fp8_gemv_mma_k128_norm_gated_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ z,
        void const* __restrict__ norm_w,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t z_stride,
        int64_t w_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_chunks,
        int split_k,
        float eps,
        bool per_channel,
        bool sigmoid_gate,
        bool nw_fp32,
        bool nw_full,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    constexpr int kFullStride = kTileN + 4;
    constexpr bool kSingleBarrier = (KS * NB * 8 * kFullStride * static_cast<int>(sizeof(float))) <= 45056;
    constexpr int kRedRN = kSingleBarrier ? RN : (RN > 1 ? 2 : 1);
    constexpr int kRedTileN = kRedRN * TW;
    constexpr int kRedStride = kRedTileN + 4;
    static_assert(RN % kRedRN == 0, "RN must be divisible by kRedRN");
    __shared__ float s_part[KS][NB * 8][kRedStride];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const pid_k = (SPLIT_K_MODE > 0) ? static_cast<int>(blockIdx.y) : 0;
    int const c_start = (SPLIT_K_MODE > 0) ? ((pid_k * num_chunks) / split_k) : 0;
    int const c_end = (SPLIT_K_MODE > 0) ? (((pid_k + 1) * num_chunks) / split_k) : num_chunks;

    int const row_lo0 = n0 + group;
    int const row_hi0 = n0 + group + 8;
    uint8_t const* const w_lo0 =
        w + ((row_lo0 < n) ? static_cast<int64_t>(row_lo0) * w_stride : 0) + quarter * 32;
    uint8_t const* const w_hi0 =
        (!HALF_N) ? (w + ((row_hi0 < n) ? static_cast<int64_t>(row_hi0) * w_stride : 0) + quarter * 32) : nullptr;
    int64_t const w_step = static_cast<int64_t>(TW) * w_stride;

    // Pre-wait streaming weight prefetch BEFORE griddepcontrol.wait!
    u32x8 wl_cur = zero_u32x8();
    u32x8 wh_cur = zero_u32x8();
    if (c_start + warp < c_end) {
        int64_t const k_off0 = static_cast<int64_t>(c_start + warp) * 128;
        wl_cur = (row_lo0 < n) ? load_u32x8_now<L2_STREAM>(w_lo0 + k_off0) : zero_u32x8();
        if constexpr (!HALF_N) {
            wh_cur = (row_hi0 < n) ? load_u32x8_now<L2_STREAM>(w_hi0 + k_off0) : zero_u32x8();
        }
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            acc[r][b][0] = acc[r][b][1] = acc[r][b][2] = acc[r][b][3] = 0.0f;
        }
    }

    for (int c = c_start + warp; c < c_end; c += KS) {
        int64_t const k_off = static_cast<int64_t>(c) * 128;
        int const c_next = c + KS;
        bool const has_next = (c_next < c_end);
        int64_t const k_off_next = static_cast<int64_t>(c_next) * 128;

        // Issue X loads back-to-back first for L1/L2 MLP.
        u32x8 x_lo[NB], x_hi[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            int const m_row = group + 8 * b;
            bool const m_ok = (m_row < rows);
            bf16 const* xp = x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride + k_off + quarter * 32;
            x_lo[b] = m_ok ? load_u32x8(xp) : zero_u32x8();
            x_hi[b] = m_ok ? load_u32x8(xp + 16) : zero_u32x8();
        }

        // Issue next HBM weight load BEFORE RMSNormGated math so DRAM latency hides behind norm+gate+r=0 MMA.
        u32x8 wl_nxt = zero_u32x8();
        u32x8 wh_nxt = zero_u32x8();
        if constexpr (RN > 1) {
            wl_nxt = ((row_lo0 + TW) < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + w_step + k_off) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = ((row_hi0 + TW) < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + w_step + k_off) : zero_u32x8();
            }
        } else if (has_next) {
            wl_nxt = (row_lo0 < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + k_off_next) : zero_u32x8();
            if constexpr (!HALF_N) {
                wh_nxt = (row_hi0 < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + k_off_next) : zero_u32x8();
            }
        }

        // Fused RMSNormGated + BF16->clamped FP16 ONE row-tile b at a time (keeps z registers short-lived -> 0 spills).
        int64_t const nw_elem_off = (nw_full ? k_off : 0) + quarter * 32;
        void const* const nw_chunk_ptr = nw_fp32
            ? static_cast<void const*>(reinterpret_cast<float const*>(norm_w) + nw_elem_off)
            : static_cast<void const*>(reinterpret_cast<bf16 const*>(norm_w) + nw_elem_off);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            int const m_row = group + 8 * b;
            bool const m_ok = (m_row < rows);
            bf16 const* zp = z + static_cast<int64_t>(m_ok ? m_row : 0) * z_stride + k_off + quarter * 32;
            u32x8 const z_lo = m_ok ? load_u32x8(zp) : zero_u32x8();
            u32x8 const z_hi = m_ok ? load_u32x8(zp + 16) : zero_u32x8();
            norm_gate_bf16x32_to_f16x32(
                x_lo[b], x_hi[b], z_lo, z_hi, nw_chunk_ptr, eps, nw_fp32, sigmoid_gate, m_ok);
        }

        // Tile r = 0
        mma_step_fp8_k128<NB, HALF_N>(acc[0], wl_cur, wh_cur, x_lo, x_hi);
        wl_cur = wl_nxt;
        if constexpr (!HALF_N) wh_cur = wh_nxt;

        // Remaining tiles r = 1 .. RN - 1 (reusing normalized+gated x_lo/x_hi across all RN tiles!)
#pragma unroll
        for (int r = 1; r < RN; ++r) {
            u32x8 wl_n = zero_u32x8();
            u32x8 wh_n = zero_u32x8();
            if (r + 1 < RN) {
                wl_n = ((row_lo0 + (r + 1) * TW) < n)
                           ? load_u32x8_nc<L2_STREAM>(w_lo0 + static_cast<int64_t>(r + 1) * w_step + k_off)
                           : zero_u32x8();
                if constexpr (!HALF_N) {
                    wh_n = ((row_hi0 + (r + 1) * TW) < n)
                               ? load_u32x8_nc<L2_STREAM>(w_hi0 + static_cast<int64_t>(r + 1) * w_step + k_off)
                               : zero_u32x8();
                }
            } else if (has_next) {
                wl_n = (row_lo0 < n) ? load_u32x8_nc<L2_STREAM>(w_lo0 + k_off_next) : zero_u32x8();
                if constexpr (!HALF_N) {
                    wh_n = (row_hi0 < n) ? load_u32x8_nc<L2_STREAM>(w_hi0 + k_off_next) : zero_u32x8();
                }
            }

            mma_step_fp8_k128<NB, HALF_N>(acc[r], wl_cur, wh_cur, x_lo, x_hi);
            wl_cur = wl_n;
            if constexpr (!HALF_N) wh_cur = wh_n;
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int g = 0; g < RN; g += kRedRN) {
        if (g > 0) __syncthreads();
#pragma unroll
        for (int lr = 0; lr < kRedRN; ++lr) {
            int const r = g + lr;
            int const off = lr * TW;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                int const col = b * 8 + quarter * 2;
                s_part[warp][col][off + group] = acc[r][b][0];
                s_part[warp][col + 1][off + group] = acc[r][b][1];
                if constexpr (!HALF_N) {
                    s_part[warp][col][off + group + 8] = acc[r][b][2];
                    s_part[warp][col + 1][off + group + 8] = acc[r][b][3];
                }
            }
        }
        __syncthreads();

        int const n_base = n0 + g * TW;
        for (int idx = tid; idx < NB * 8 * kRedTileN; idx += KS * 32) {
            int const batch = idx / kRedTileN;
            int const rr = idx % kRedTileN;
            int const n_idx = n_base + rr;
            if (batch < rows && n_idx < n) {
                float sum = s_part[0][batch][rr];
#pragma unroll
                for (int s = 1; s < KS; ++s) {
                    sum = __fadd_rn(sum, s_part[s][batch][rr]);
                }
                if constexpr (SPLIT_K_MODE == 1) {
                    int64_t const ws_off =
                        (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx;
                    reinterpret_cast<float*>(out)[ws_off] = sum;
                } else if constexpr (SPLIT_K_MODE == 2) {
                    s_part[0][batch][rr] = sum;
                } else {
                    float const sc = per_channel ? scale[n_idx] : scale[0];
                    store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum * sc, out_fp32);
                }
            }
        }
        if constexpr (SPLIT_K_MODE == 2) {
            __syncthreads();
            cluster_sync();
            if (pid_k == 0) {
                for (int idx = tid; idx < NB * 8 * kRedTileN; idx += KS * 32) {
                    int const batch = idx / kRedTileN;
                    int const rr = idx % kRedTileN;
                    int const n_idx = n_base + rr;
                    if (batch < rows && n_idx < n) {
                        float sum = s_part[0][batch][rr];
                        for (int peer = 1; peer < split_k; ++peer) {
                            sum = __fadd_rn(sum, ld_dsm_f32(&s_part[0][batch][rr], static_cast<uint32_t>(peer)));
                        }
                        float const sc = per_channel ? scale[n_idx] : scale[0];
                        store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum * sc, out_fp32);
                    }
                }
            }
            cluster_sync();
        }
    }
}

// 3B. Dedicated zero-SMEM M == 1 warp-per-row fused RMSNormGated (G=128) + FP8 PDL FMA kernel.
//     - Each lane handles 16 K-columns (32B x, 32B z, 16B FP8 w/row -> 512B/warp coalesced).
//     - 8 consecutive lanes (lane & 7 = 0..7) form ONE exact group_size=128 RMSNorm group
//       (32 lanes = 4 groups = 512 K-cols/iter): exact FP32 sum-of-squares uses 3 warp shuffles
//       (__shfl_xor_sync 1, 2, 4) with ZERO SMEM and ZERO __syncthreads().
//     - Pre-wait streaming weight prefetch overlaps HBM weight loads with upstream kernel drain via PDL.
template <int WARPS_PER_CTA, int ROWS_PER_WARP, bool L2_STREAM = true>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) fp8_gemv_m1_norm_gated_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ z,
        void const* __restrict__ norm_w,
        uint8_t const* __restrict__ w,
        float const* __restrict__ scale,
        void* __restrict__ out,
        int64_t w_stride,
        int n,
        int k,
        float eps,
        bool per_channel,
        bool sigmoid_gate,
        bool nw_fp32,
        bool nw_full,
        bool pdl,
        bool early_trigger,
        bool out_fp32) {
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const sub_in_grp = lane & 7;
    int const row_base = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    int const col0 = lane * 16;

    uint8_t const* const row_ptr0 =
        w + static_cast<int64_t>((row_base < n) ? row_base : 0) * w_stride;
    bool row_ok[ROWS_PER_WARP];
    uint4 w_cur[ROWS_PER_WARP];
    float acc0[ROWS_PER_WARP];
    float acc1[ROWS_PER_WARP];

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_ok[r] = (row_base + r) < n;
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
        w_cur[r] = (row_ok[r] && col0 < k)
                       ? load_u32x4_now<L2_STREAM>(row_ptr0 + static_cast<int64_t>(r) * w_stride + col0)
                       : zero_uint4();
    }
    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

#pragma unroll 1
    for (int k_base = 0; k_base < k; k_base += 512) {
        int const col = k_base + col0;
        bool const col_ok = (col < k);
        int const col_next = col + 512;
        bool const has_next = (col_next < k);

        u32x8 const xv = col_ok ? load_u32x8(x + col) : zero_u32x8();

        // Issue next HBM weight loads BEFORE norm+gate ALU so DRAM latency hides behind norm+gate+FMA.
        uint4 w_nxt[ROWS_PER_WARP];
        if (has_next) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                w_nxt[r] = row_ok[r]
                               ? load_u32x4_nc<L2_STREAM>(row_ptr0 + static_cast<int64_t>(r) * w_stride + col_next)
                               : zero_uint4();
            }
        }

        float xf_lo[8], xf_hi[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const f0 = low_bf16(xv.v[i]);
            float const f1 = high_bf16(xv.v[i]);
            xf_lo[i] = f0;
            xf_hi[i] = f1;
            ss = fmaf(f0, f0, ss);
            ss = fmaf(f1, f1, ss);
        }
        // Warp-convergent 8-lane reduction across each 128-element RMSNorm group (lane & 7 = 0..7).
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);

        if (col_ok) {
            float const inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
            uint2 const* zq = reinterpret_cast<uint2 const*>(z + col);
            int const nw_off = nw_full ? col : (sub_in_grp * 16);
            uint8_t const* const nw_bytes =
                reinterpret_cast<uint8_t const*>(norm_w) +
                (static_cast<int64_t>(nw_off) << (nw_fp32 ? 2 : 1));

#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint2 const zv = zq[q];
                uint32_t const zp[2] = {zv.x, zv.y};
                float nw[4];
                load_nw4_bytes(nw_bytes, q, nw_fp32, nw);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int const i = 2 * q + j;
                    float const z0 = low_bf16(zp[j]);
                    float const z1 = high_bf16(zp[j]);
                    float const s0 = fast_sigmoid(z0);
                    float const s1 = fast_sigmoid(z1);
                    float const g0 = sigmoid_gate ? s0 : (z0 * s0);
                    float const g1 = sigmoid_gate ? s1 : (z1 * s1);
                    __nv_bfloat162 const bf2 = __floats2bfloat162_rn(
                        xf_lo[i] * inv_rms * nw[2 * j] * g0,
                        xf_hi[i] * inv_rms * nw[2 * j + 1] * g1);
                    uint32_t const packed = *reinterpret_cast<uint32_t const*>(&bf2);
                    xf_lo[i] = low_bf16(packed);
                    xf_hi[i] = high_bf16(packed);
                }
            }

#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                uint32_t const qw[4] = {w_cur[r].x, w_cur[r].y, w_cur[r].z, w_cur[r].w};
                float s0 = acc0[r];
                float s1 = acc1[r];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t h0, h1;
                    e4m3x4_to_f16x4(qw[i], h0, h1);
                    float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                    float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                    s0 = fmaf(f0.x, xf_lo[2 * i], s0);
                    s1 = fmaf(f0.y, xf_hi[2 * i], s1);
                    s0 = fmaf(f1.x, xf_lo[2 * i + 1], s0);
                    s1 = fmaf(f1.y, xf_hi[2 * i + 1], s1);
                }
                acc0[r] = s0;
                acc1[r] = s1;
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            w_cur[r] = w_nxt[r];
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float v = acc0[r] + acc1[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0 && row_ok[r]) {
            int const n_idx = row_base + r;
            float const sc = per_channel ? scale[n_idx] : scale[0];
            store_out(out, n_idx, v * sc, out_fp32);
        }
    }
}

// Deterministic PDL reduction kernel for split-K norm-gated FP8 GEMV (zero atomics, zero div/mod, CUDA-graph safe).
// Templated on static SK in {2, 3, 4} to eliminate nvcc's 16x unrolled loop bloat (64->~22 regs, 408->~45 insns)
// and issue all SK partial loads back-to-back for full L2/HBM MLP.
template <int SK>
__global__ void __launch_bounds__(128) fp8_gemv_splitk_reduce_kernel(
        float const* __restrict__ ws,
        float const* __restrict__ scale,
        void* __restrict__ out,
        int64_t out_stride,
        int rows,
        int n,
        int split_k,
        bool per_channel,
        bool pdl,
        bool out_fp32) {
    int const batch = static_cast<int>(blockIdx.y);
    int const n_idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    bool const active = (batch < rows && n_idx < n);
    float const sc = active ? (per_channel ? scale[n_idx] : scale[0]) : 0.0f;
    int64_t const total = static_cast<int64_t>(rows) * n;
    int64_t const base_off = static_cast<int64_t>(batch) * n + n_idx;
    pdl_wait(pdl);
    pdl_trigger(pdl);
    if (!active) return;

    float sum;
    if constexpr (SK > 0) {
        float v[SK];
#pragma unroll
        for (int s = 0; s < SK; ++s) {
            v[s] = ws[static_cast<int64_t>(s) * total + base_off];
        }
        sum = v[0];
#pragma unroll
        for (int s = 1; s < SK; ++s) {
            sum = __fadd_rn(sum, v[s]);
        }
    } else {
        sum = ws[base_off];
#pragma unroll 1
        for (int s = 1; s < split_k; ++s) {
            sum = __fadd_rn(sum, ws[static_cast<int64_t>(s) * total + base_off]);
        }
    }
    store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum * sc, out_fp32);
}

// ============================================================================
// HOST DISPATCH HELPERS
// ============================================================================

template <int KS, int KC, bool HALF_N>
inline void dispatch_bf16_static(
        cudaStream_t stream,
        bf16 const* x, bf16 const* w, void* out,
        int64_t x_stride, int64_t w_stride, int64_t out_stride,
        int rows, int n, bool pdl, bool out_fp32) {
    constexpr int kTileN = HALF_N ? 8 : 16;
    int const blocks = (n + kTileN - 1) / kTileN;
    bool const early_trigger = (blocks <= single_wave_cta_limit(KS * 32));
    auto go = [&](auto l2_tag) {
        constexpr bool L2S = decltype(l2_tag)::value;
        if (rows <= 8) {
            launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                       bf16_gemv_static_kernel<KS, KC, 1, HALF_N, L2S>,
                       x, w, out, x_stride, w_stride, out_stride, rows, n, pdl, early_trigger, out_fp32);
        } else {
            launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                       bf16_gemv_static_kernel<KS, KC, 2, HALF_N, L2S>,
                       x, w, out, x_stride, w_stride, out_stride, rows, n, pdl, early_trigger, out_fp32);
        }
    };
    if (sm120_l2_stream_enabled()) go(std::true_type{});
    else go(std::false_type{});
}

template <bool HALF_N>
inline void dispatch_bf16_generic(
        cudaStream_t stream,
        bf16 const* x, bf16 const* w, void* out,
        int64_t x_stride, int64_t w_stride, int64_t out_stride,
        int rows, int n, int k, bool pdl, bool out_fp32) {
    constexpr int kTileN = HALF_N ? 8 : 16;
    constexpr int KS = 16;
    int const blocks = (n + kTileN - 1) / kTileN;
    bool const early_trigger = (blocks <= single_wave_cta_limit(KS * 32));
    int const num_chunks = k / 64;
    auto go = [&](auto l2_tag) {
        constexpr bool L2S = decltype(l2_tag)::value;
        if (rows <= 8) {
            launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                       bf16_gemv_generic_kernel<KS, 1, HALF_N, L2S>,
                       x, w, out, x_stride, w_stride, out_stride, rows, n, num_chunks, pdl, early_trigger, out_fp32);
        } else {
            launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                       bf16_gemv_generic_kernel<KS, 2, HALF_N, L2S>,
                       x, w, out, x_stride, w_stride, out_stride, rows, n, num_chunks, pdl, early_trigger, out_fp32);
        }
    };
    if (sm120_l2_stream_enabled()) go(std::true_type{});
    else go(std::false_type{});
}

template <int KS, int RN, bool HALF_N>
inline void launch_fp8_k128(
        cudaStream_t stream,
        bf16 const* x, uint8_t const* w, float const* scale, void* out,
        int64_t x_stride, int64_t w_stride, int64_t out_stride,
        int rows, int n, int num_chunks, bool per_channel, bool pdl, bool out_fp32) {
    constexpr int kTileN = RN * (HALF_N ? 8 : 16);
    int const blocks = (n + kTileN - 1) / kTileN;
    bool const early_trigger = (blocks <= single_wave_cta_limit(KS * 32));
    auto go = [&](auto l2_tag) {
        constexpr bool L2S = decltype(l2_tag)::value;
        if (rows <= 8) {
            launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                       fp8_gemv_mma_k128_kernel<KS, RN, 1, HALF_N, L2S>,
                       x, w, scale, out, x_stride, w_stride, out_stride,
                       rows, n, num_chunks, per_channel, pdl, early_trigger, out_fp32);
        } else {
            launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                       fp8_gemv_mma_k128_kernel<KS, RN, 2, HALF_N, L2S>,
                       x, w, scale, out, x_stride, w_stride, out_stride,
                       rows, n, num_chunks, per_channel, pdl, early_trigger, out_fp32);
        }
    };
    if (sm120_l2_stream_enabled()) go(std::true_type{});
    else go(std::false_type{});
}

template <int WARPS, int RPW>
inline void launch_bf16_m1(
        cudaStream_t stream, bf16 const* x_ptr, bf16 const* w_ptr, void* out_ptr,
        int64_t ws, int n, int k, bool pdl, bool out_fp32) {
    int const blocks = (n + WARPS * RPW - 1) / (WARPS * RPW);
    bool const early_trigger = (blocks <= single_wave_cta_limit(WARPS * 32));
    if (sm120_l2_stream_enabled()) {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   bf16_gemv_m1_kernel<WARPS, RPW, true>,
                   x_ptr, w_ptr, out_ptr, ws, n, k, pdl, early_trigger, out_fp32);
    } else {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   bf16_gemv_m1_kernel<WARPS, RPW, false>,
                   x_ptr, w_ptr, out_ptr, ws, n, k, pdl, early_trigger, out_fp32);
    }
}

template <int WARPS, int RPW>
inline void launch_fp8_m1(
        cudaStream_t stream, bf16 const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void* out_ptr, int64_t ws, int n, int k, bool per_channel, bool pdl, bool out_fp32) {
    int const blocks = (n + WARPS * RPW - 1) / (WARPS * RPW);
    bool const early_trigger = (blocks <= single_wave_cta_limit(WARPS * 32));
    if (sm120_l2_stream_enabled()) {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   fp8_gemv_m1_kernel<WARPS, RPW, true>,
                   x_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, per_channel, pdl, early_trigger, out_fp32);
    } else {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   fp8_gemv_m1_kernel<WARPS, RPW, false>,
                   x_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, per_channel, pdl, early_trigger, out_fp32);
    }
}

template <int M_CAP, int WARPS, int RPW, bool INPUT_F16>
inline void launch_fp8_batched_fma(
        cudaStream_t stream, void const* x_ptr, uint8_t const* w_ptr, float const* s_ptr,
        void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int rows, int n, int k, bool per_channel, bool pdl, bool out_fp32,
        bool allow_l2_stream = true) {
    int const blocks = (n + WARPS * RPW - 1) / (WARPS * RPW);
    bool const early_trigger = (blocks <= single_wave_cta_limit(WARPS * 32));
    if (allow_l2_stream && sm120_l2_stream_enabled()) {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   fp8_gemv_batched_fma_kernel<M_CAP, WARPS, RPW, INPUT_F16, true>,
                   x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, rows, n, k, per_channel, pdl, early_trigger, out_fp32);
    } else {
        launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
                   fp8_gemv_batched_fma_kernel<M_CAP, WARPS, RPW, INPUT_F16, false>,
                   x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, rows, n, k, per_channel, pdl, early_trigger, out_fp32);
    }
}

template <int KS, int RN, int NB, bool HALF_N>
inline void launch_fp8_f16in(
        cudaStream_t stream, __half const* x_f16, uint8_t const* w_ptr, float const* s_ptr,
        void* out_ptr, int64_t xs, int64_t ws, int64_t os,
        int m, int n, int num_chunks, bool per_channel, bool pdl, bool out_fp32) {
    constexpr int kTileN = RN * (HALF_N ? 8 : 16);
    int const blocks = (n + kTileN - 1) / kTileN;
    bool const early_trigger = (blocks <= single_wave_cta_limit(KS * 32));
    bool const use_l2_stream = (m > 2) && sm120_l2_stream_enabled();
    if (use_l2_stream) {
        launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                   fp8_gemv_f16in_mma_k128_kernel<KS, RN, NB, HALF_N, true>,
                   x_f16, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, num_chunks, per_channel, pdl, early_trigger, out_fp32);
    } else {
        launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                   fp8_gemv_f16in_mma_k128_kernel<KS, RN, NB, HALF_N, false>,
                   x_f16, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, num_chunks, per_channel, pdl, early_trigger, out_fp32);
    }
}

template <int WARPS, int RPW>
inline void launch_fp8_m1_norm_gated(
        cudaStream_t stream, bf16 const* x_ptr, bf16 const* z_ptr, void const* nw_ptr,
        uint8_t const* w_ptr, float const* s_ptr, void* out_ptr,
        int64_t ws, int n, int k, float eps_f,
        bool per_channel, bool sigmoid_gate, bool nw_fp32, bool nw_full, bool pdl, bool out_fp32) {
    int const blocks = (n + WARPS * RPW - 1) / (WARPS * RPW);
    bool const early_trigger = (blocks <= single_wave_cta_limit(WARPS * 32));
    // M == 1 (<= 2): disable L2::evict_first on norm_gated to avoid -6.7% Cold-L2 regression.
    launch_pdl(stream, dim3(blocks), dim3(WARPS * 32), pdl,
               fp8_gemv_m1_norm_gated_kernel<WARPS, RPW, false>,
               x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, eps_f,
               per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, early_trigger, out_fp32);
}

template <int RN, bool HALF_N>
inline void dispatch_fp8_k128_ks(
        cudaStream_t stream,
        bf16 const* x, uint8_t const* w, float const* scale, void* out,
        int64_t x_stride, int64_t w_stride, int64_t out_stride,
        int rows, int n, int k, bool per_channel, bool pdl, bool out_fp32) {
    int const num_chunks = k / 128;
    // Choose KS to balance full-K warp parallelism (with clean divisibility of num_chunks)
    // against multi-CTA SM residency (fewer warps/CTA for wider RN tiles).
    if constexpr (HALF_N) {
        // TILE_N = 8 (small-N regime):
        // - For K >= 6144 (num_chunks >= 48), keep threads/CTA <= 320 so 320-CTA grids (N=2560)
        //   achieve >= 2 CTAs/SM (single wave on 188 SMs) with exact chunk divisibility and zero warp skew:
        //     K=6144 (48), K=8192 (64), K=15360 (120) -> KS=8  (256 thr, 6/8/15 iters/warp)
        //     K=7680 (60), K=12800 (100)              -> KS=10 (320 thr, 6/10 iters/warp)
        // - For K <= 4096 (num_chunks < 48), preserve the exact v0.29.0 high-KS fast paths.
        if (num_chunks >= 48) {
            if (num_chunks % 8 == 0) {
                launch_fp8_k128<8, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            } else if (num_chunks % 10 == 0) {
                launch_fp8_k128<10, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            } else if (num_chunks % 12 == 0) {
                launch_fp8_k128<12, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            } else if (num_chunks % 4 == 0) {
                launch_fp8_k128<4, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            } else {
                launch_fp8_k128<8, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            }
        } else if (num_chunks <= 4) {
            launch_fp8_k128<4, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks == 5) {
            launch_fp8_k128<5, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks <= 8) {
            launch_fp8_k128<8, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks == 20) {
            launch_fp8_k128<20, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks % 16 == 0) {
            launch_fp8_k128<16, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks % 12 == 0) {
            launch_fp8_k128<12, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks % 10 == 0) {
            launch_fp8_k128<10, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else {
            launch_fp8_k128<16, 1, true>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        }
    } else if constexpr (RN == 1) {
        // TILE_N = 16: when blocks > 188 on long-K (e.g. N=3072 -> 192 CTAs), prefer KS <= 10 for
        // >= 2 CTAs/SM residency; when blocks <= 188 (e.g. N=2560 -> 160 CTAs), maximize warps/SM.
        int const blocks = (n + 15) / 16;
        if (num_chunks >= 48 && blocks > kSmCountHint) {
            if (num_chunks % 8 == 0) {
                launch_fp8_k128<8, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            } else if (num_chunks % 10 == 0) {
                launch_fp8_k128<10, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            } else if (num_chunks % 12 == 0) {
                launch_fp8_k128<12, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            } else if (num_chunks % 4 == 0) {
                launch_fp8_k128<4, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            } else {
                launch_fp8_k128<8, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
            }
        } else if (num_chunks <= 4) {
            launch_fp8_k128<4, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks == 5) {
            launch_fp8_k128<5, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks <= 8) {
            launch_fp8_k128<8, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks % 16 == 0) {
            launch_fp8_k128<16, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks % 12 == 0) {
            launch_fp8_k128<12, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks % 10 == 0) {
            launch_fp8_k128<10, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else {
            launch_fp8_k128<8, 1, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        }
    } else {
        // TILE_N = 32 (RN=2) or TILE_N = 64 (RN=4):
        // On huge-N (e.g., draft lm_head N=32768 -> 512 CTAs, lm_head N=248320 -> 3880 CTAs),
        // KS = 4 doubles multi-CTA occupancy (>= 4 CTAs/SM), halves SMEM and epilogue reduction,
        // and runs 4-6 steady-state ring-pipelined K chunks per warp with 4x X reuse.
        constexpr int kTileN = RN * 16;
        int const blocks = (n + kTileN - 1) / kTileN;
        if (num_chunks <= 4 || (RN == 4 && blocks >= 2 * kSmCountHint && (num_chunks % 4 == 0))) {
            launch_fp8_k128<4, RN, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks == 5) {
            launch_fp8_k128<5, RN, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks % 10 == 0 && (num_chunks % 8 != 0)) {
            // Exact divisor for K=2560 (20 chunks -> 2 iters/warp) and K=1280 (10 chunks -> 1 iter/warp).
            launch_fp8_k128<10, RN, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else if (num_chunks % 12 == 0 && (num_chunks % 8 != 0)) {
            // Exact divisor for K=3072 (24 chunks -> 2 iters/warp).
            launch_fp8_k128<12, RN, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        } else {
            launch_fp8_k128<8, RN, false>(stream, x, w, scale, out, x_stride, w_stride, out_stride, rows, n, num_chunks, per_channel, pdl, out_fp32);
        }
    }
}

inline at::Tensor resolve_out_tensor(
        const at::Tensor& x,
        const c10::optional<at::Tensor>& out,
        int64_t m,
        int64_t n) {
    if (!out.has_value()) {
        return at::empty({m, n}, x.options().dtype(at::kBFloat16));
    }
    const at::Tensor& y = out.value();
    TORCH_CHECK(y.is_cuda() && y.device() == x.device(), "qf_pdl_gemv: out must be on x.device");
    TORCH_CHECK(y.dim() == 2 && y.size(0) == m && y.size(1) == n, "qf_pdl_gemv: out shape mismatch");
    TORCH_CHECK(y.stride(1) == 1, "qf_pdl_gemv: out must be row-contiguous (stride(1) == 1)");
    TORCH_CHECK(y.scalar_type() == at::kBFloat16 || y.scalar_type() == at::kFloat,
                "qf_pdl_gemv: out dtype must be bfloat16 or float32");
    return y;
}

template <int KS, int RN, bool HALF_N>
inline void launch_fp8_k128_norm_gated(
        cudaStream_t stream,
        bf16 const* x, bf16 const* z, void const* norm_w,
        uint8_t const* w, float const* scale, void* out, float* ws_ptr,
        int64_t x_stride, int64_t z_stride, int64_t w_stride, int64_t out_stride,
        int rows, int n, int num_chunks, int split_k, float eps,
        bool per_channel, bool sigmoid_gate, bool nw_fp32, bool nw_full,
        bool pdl, bool out_fp32) {
    constexpr int kTileN = RN * (HALF_N ? 8 : 16);
    int const blocks = (n + kTileN - 1) / kTileN;
    bool const use_l2_stream = (rows > 2) && sm120_l2_stream_enabled();
    bool const l2s = use_l2_stream;
    if (split_k > 1 && sm120_dsmem_splitk_enabled() && (split_k == 2 || split_k == 4)) {
        bool const early_trigger = (blocks * split_k <= single_wave_cta_limit(KS * 32));
        auto go_dsm = [&](auto l2_tag) {
            constexpr bool L2S = decltype(l2_tag)::value;
            if (rows <= 8) {
                launch_pdl_cluster(stream, dim3(blocks, split_k), dim3(KS * 32), split_k, pdl,
                                   fp8_gemv_mma_k128_norm_gated_kernel<KS, RN, 1, HALF_N, 2, L2S>,
                                   x, z, norm_w, w, scale, out,
                                   x_stride, z_stride, w_stride, out_stride,
                                   rows, n, num_chunks, split_k, eps,
                                   per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, early_trigger, out_fp32);
            } else {
                launch_pdl_cluster(stream, dim3(blocks, split_k), dim3(KS * 32), split_k, pdl,
                                   fp8_gemv_mma_k128_norm_gated_kernel<KS, RN, 2, HALF_N, 2, L2S>,
                                   x, z, norm_w, w, scale, out,
                                   x_stride, z_stride, w_stride, out_stride,
                                   rows, n, num_chunks, split_k, eps,
                                   per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, early_trigger, out_fp32);
            }
        };
        if (l2s) go_dsm(std::true_type{});
        else go_dsm(std::false_type{});
        return;
    }
    if (split_k > 1 && ws_ptr != nullptr) {
        bool const early_trigger = (blocks * split_k <= single_wave_cta_limit(KS * 32));
        auto go_ws = [&](auto l2_tag) {
            constexpr bool L2S = decltype(l2_tag)::value;
            if (rows <= 8) {
                launch_pdl(stream, dim3(blocks, split_k), dim3(KS * 32), pdl,
                           fp8_gemv_mma_k128_norm_gated_kernel<KS, RN, 1, HALF_N, 1, L2S>,
                           x, z, norm_w, w, scale, static_cast<void*>(ws_ptr),
                           x_stride, z_stride, w_stride, out_stride,
                           rows, n, num_chunks, split_k, eps,
                           per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, early_trigger, out_fp32);
            } else {
                launch_pdl(stream, dim3(blocks, split_k), dim3(KS * 32), pdl,
                           fp8_gemv_mma_k128_norm_gated_kernel<KS, RN, 2, HALF_N, 1, L2S>,
                           x, z, norm_w, w, scale, static_cast<void*>(ws_ptr),
                           x_stride, z_stride, w_stride, out_stride,
                           rows, n, num_chunks, split_k, eps,
                           per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, early_trigger, out_fp32);
            }
        };
        if (l2s) go_ws(std::true_type{});
        else go_ws(std::false_type{});
        int const red_blocks_x = (n + 127) / 128;
        if (split_k == 2) {
            launch_pdl(stream, dim3(red_blocks_x, rows), dim3(128), pdl,
                       fp8_gemv_splitk_reduce_kernel<2>,
                       ws_ptr, scale, out, out_stride, rows, n, split_k, per_channel, pdl, out_fp32);
        } else if (split_k == 3) {
            launch_pdl(stream, dim3(red_blocks_x, rows), dim3(128), pdl,
                       fp8_gemv_splitk_reduce_kernel<3>,
                       ws_ptr, scale, out, out_stride, rows, n, split_k, per_channel, pdl, out_fp32);
        } else if (split_k == 4) {
            launch_pdl(stream, dim3(red_blocks_x, rows), dim3(128), pdl,
                       fp8_gemv_splitk_reduce_kernel<4>,
                       ws_ptr, scale, out, out_stride, rows, n, split_k, per_channel, pdl, out_fp32);
        } else {
            launch_pdl(stream, dim3(red_blocks_x, rows), dim3(128), pdl,
                       fp8_gemv_splitk_reduce_kernel<0>,
                       ws_ptr, scale, out, out_stride, rows, n, split_k, per_channel, pdl, out_fp32);
        }
        return;
    }
    bool const early_trigger = (blocks <= single_wave_cta_limit(KS * 32));
    auto go_single = [&](auto l2_tag) {
        constexpr bool L2S = decltype(l2_tag)::value;
        if (rows <= 8) {
            launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                       fp8_gemv_mma_k128_norm_gated_kernel<KS, RN, 1, HALF_N, 0, L2S>,
                       x, z, norm_w, w, scale, out,
                       x_stride, z_stride, w_stride, out_stride,
                       rows, n, num_chunks, 1, eps,
                       per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, early_trigger, out_fp32);
        } else {
            launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                       fp8_gemv_mma_k128_norm_gated_kernel<KS, RN, 2, HALF_N, 0, L2S>,
                       x, z, norm_w, w, scale, out,
                       x_stride, z_stride, w_stride, out_stride,
                       rows, n, num_chunks, 1, eps,
                       per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, early_trigger, out_fp32);
        }
    };
    if (l2s) go_single(std::true_type{});
    else go_single(std::false_type{});
}

template <int RN, bool HALF_N>
inline void dispatch_fp8_k128_norm_gated_ks(
        cudaStream_t stream,
        bf16 const* x, bf16 const* z, void const* norm_w,
        uint8_t const* w, float const* scale, void* out,
        int64_t x_stride, int64_t z_stride, int64_t w_stride, int64_t out_stride,
        int rows, int n, int k, float eps,
        bool per_channel, bool sigmoid_gate, bool nw_fp32, bool nw_full,
        bool pdl, bool out_fp32) {
    int const num_chunks = k / 128;
    if constexpr (HALF_N || RN == 1) {
        // Keep threads/CTA <= 320 (KS <= 10) for long-K GDN out_proj (K=4096/6144/8192)
        // to sustain >= 2 CTAs/SM with zero register spills and clean chunk divisibility.
        if (num_chunks <= 4) {
            launch_fp8_k128_norm_gated<4, 1, HALF_N>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else if (num_chunks % 8 == 0) {
            launch_fp8_k128_norm_gated<8, 1, HALF_N>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else if (num_chunks % 10 == 0) {
            launch_fp8_k128_norm_gated<10, 1, HALF_N>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else if (num_chunks % 12 == 0) {
            launch_fp8_k128_norm_gated<12, 1, HALF_N>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else {
            launch_fp8_k128_norm_gated<8, 1, HALF_N>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        }
    } else {
        if (num_chunks <= 4 || (RN == 4 && (num_chunks % 4 == 0))) {
            launch_fp8_k128_norm_gated<4, RN, false>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else if (num_chunks % 8 == 0) {
            launch_fp8_k128_norm_gated<8, RN, false>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else if (num_chunks % 10 == 0) {
            launch_fp8_k128_norm_gated<10, RN, false>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else {
            launch_fp8_k128_norm_gated<4, RN, false>(stream, x, z, norm_w, w, scale, out, nullptr, x_stride, z_stride, w_stride, out_stride, rows, n, num_chunks, 1, eps, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        }
    }
}

}  // namespace

// ============================================================================
// PUBLIC PYBIND ENTRYPOINTS
// ============================================================================

// variant:
//   0: auto (default tuned SM120 dispatch)
//   1: force TILE_N=16 primary static/generic MMA (#58344-style)
//   2: force TILE_N=16 alt static KSxKC (fewer warps, more KC)
//   3: force TILE_N=8  HALF_N MMA (2x CTAs on narrow N)
//   4: force M==1 warp-per-row FMA (if M==1, else auto)
at::Tensor qf_pdl_bf16_gemv(
        const at::Tensor& x,
        const at::Tensor& w,
        const c10::optional<at::Tensor>& out,
        bool pdl,
        int64_t variant) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "qf_pdl_bf16_gemv: CUDA tensors on same device required");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "qf_pdl_bf16_gemv: 2D tensors required");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "qf_pdl_bf16_gemv: BF16 inputs required");
    TORCH_CHECK(x.stride(1) == 1 && w.stride(1) == 1, "qf_pdl_bf16_gemv: row-contiguous (stride(1)==1) x and w required");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    int const n = static_cast<int>(w.size(0));
    TORCH_CHECK(w.size(1) == k, "qf_pdl_bf16_gemv: K mismatch");
    TORCH_CHECK(m >= 1 && m <= kMaxRows, "qf_pdl_bf16_gemv: M must be in 1..16");
    TORCH_CHECK(k >= 64 && (k % 64 == 0), "qf_pdl_bf16_gemv: K must be a positive multiple of 64");
    TORCH_CHECK((x.stride(0) % 16 == 0) && (w.stride(0) % 16 == 0), "qf_pdl_bf16_gemv: x and w row strides must be multiples of 16");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u &&
                (reinterpret_cast<uintptr_t>(w.data_ptr()) & 31u) == 0u,
                "qf_pdl_bf16_gemv: x and w pointers must be 32-byte aligned");

    at::Tensor y = resolve_out_tensor(x, out, m, n);
    bool const out_fp32 = (y.scalar_type() == at::kFloat);
    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bf16 const* x_ptr = reinterpret_cast<bf16 const*>(x.data_ptr());
    bf16 const* w_ptr = reinterpret_cast<bf16 const*>(w.data_ptr());
    void* out_ptr = y.data_ptr();
    int64_t const xs = x.stride(0);
    int64_t const ws = w.stride(0);
    int64_t const os = y.stride(0);

    ScopedL2PersistWindow l2_win(
        stream, x.get_device(), x.data_ptr(),
        static_cast<size_t>(m) * static_cast<size_t>(xs) * sizeof(bf16),
        sm120_l2_persist_enabled());

    // M == 1 dedicated warp-per-row FMA path (zero SMEM, zero __syncthreads).
    // Narrow N <= 1024 (e.g. Venus router [512,2560], Qwen4 router [256,2048]) wins on static MMA.
    if (m == 1 && (variant == 4 || (variant == 0 && n > 1024))) {
        if (n <= 4096) {
            launch_bf16_m1<4, 1>(stream, x_ptr, w_ptr, out_ptr, ws, n, k, pdl, out_fp32);
        } else {
            launch_bf16_m1<4, 2>(stream, x_ptr, w_ptr, out_ptr, ws, n, k, pdl, out_fp32);
        }
        return y;
    }

    bool const use_half_n = (variant == 3);
    bool const use_alt = (variant == 2);

    if (use_half_n) {
        if (k == 512) {
            dispatch_bf16_static<8, 1, true>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else if (k == 640) {
            dispatch_bf16_static<10, 1, true>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else if (k == 1024) {
            dispatch_bf16_static<16, 1, true>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else if (k == 2048) {
            dispatch_bf16_static<16, 2, true>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else if (k == 2560) {
            dispatch_bf16_static<20, 2, true>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else if (k == 3072) {
            dispatch_bf16_static<24, 2, true>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else if (k == 4096) {
            dispatch_bf16_static<16, 4, true>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else {
            dispatch_bf16_generic<true>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, k, pdl, out_fp32);
        }
        return y;
    }

    if (k == 512) {
        dispatch_bf16_static<8, 1, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
    } else if (k == 640) {
        dispatch_bf16_static<10, 1, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
    } else if (k == 1024) {
        if (use_alt) {
            dispatch_bf16_static<8, 2, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else {
            dispatch_bf16_static<16, 1, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        }
    } else if (k == 2048) {
        if (use_alt) {
            dispatch_bf16_static<8, 4, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else {
            dispatch_bf16_static<16, 2, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        }
    } else if (k == 2560) {
        if (use_alt) {
            dispatch_bf16_static<10, 4, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else {
            dispatch_bf16_static<20, 2, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        }
    } else if (k == 3072) {
        dispatch_bf16_static<24, 2, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
    } else if (k == 4096) {
        if (use_alt) {
            dispatch_bf16_static<16, 4, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        } else {
            dispatch_bf16_static<32, 2, false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, pdl, out_fp32);
        }
    } else {
        dispatch_bf16_generic<false>(stream, x_ptr, w_ptr, out_ptr, xs, ws, os, m, n, k, pdl, out_fp32);
    }
    return y;
}

// variant:
//   0: auto (default multi-regime SM120 dispatch: M==1 warp-per-row; M>=2 TILE_N=8/32/64)
//   1: force TILE_N=8  (HALF_N k128 MMA, auto KS)
//   2: force TILE_N=16 (RN=1 k128 MMA, auto KS)
//   3: force TILE_N=32 (RN=2 k128 MMA, auto KS)
//   4: force TILE_N=64 (RN=4 k128 MMA, auto KS)
//   5: force M==1 warp-per-row FMA (ROWS_PER_WARP=1; falls back to auto if M>1)
//   6: force M==1 warp-per-2-rows FMA (ROWS_PER_WARP=2; falls back to auto if M>1)
//   7: force TILE_N=64 (RN=4, KS=4 low-warp high-occupancy k128 MMA)
//   8: force TILE_N=32 (RN=2, KS=4 low-warp high-occupancy k128 MMA)
//   9: force TILE_N=8  (HALF_N, KS=8 high-occupancy k128 MMA for long K)
//  10: force TILE_N=8  (HALF_N, KS=4 high-occupancy exact-divisor k128 MMA for long K)
//  11: force TILE_N=16 (RN=1, KS=8 high-occupancy k128 MMA)
//  12: force M==1 warp-per-4-rows FMA (ROWS_PER_WARP=4 for lm_head; falls back to auto if M>1)
//  13: force TILE_N=8  (HALF_N, KS=10 exact-divisor k128 MMA for K=7680/12800)
//  14: force TILE_N=32 (RN=2, KS=5 exact-divisor k128 MMA for K=2560)
//  15: force TILE_N=64 (RN=4, KS=5 exact-divisor k128 MMA for K=2560)
//  16: force TILE_N=32 (RN=2, KS=8 high-occupancy k128 MMA)
at::Tensor qf_pdl_fp8_gemv(
        const at::Tensor& x,
        const at::Tensor& w,
        const at::Tensor& scale,
        const c10::optional<at::Tensor>& out,
        bool pdl,
        int64_t variant) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && scale.is_cuda(), "qf_pdl_fp8_gemv: CUDA tensors required");
    TORCH_CHECK(x.device() == w.device() && x.device() == scale.device(), "qf_pdl_fp8_gemv: all tensors must share device");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "qf_pdl_fp8_gemv: 2D x and w required");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "qf_pdl_fp8_gemv: x must be BF16");
    TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn || w.scalar_type() == at::kByte,
                "qf_pdl_fp8_gemv: w must be float8_e4m3fn or uint8");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous(), "qf_pdl_fp8_gemv: scale must be contiguous float32");
    TORCH_CHECK(x.stride(1) == 1 && w.stride(1) == 1, "qf_pdl_fp8_gemv: row-contiguous (stride(1)==1) x and w required");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    int const n = static_cast<int>(w.size(0));
    TORCH_CHECK(w.size(1) == k, "qf_pdl_fp8_gemv: K mismatch");
    TORCH_CHECK(m >= 1 && m <= kMaxRows, "qf_pdl_fp8_gemv: M must be in 1..16");
    TORCH_CHECK(k >= 64 && (k % 64 == 0), "qf_pdl_fp8_gemv: K must be a positive multiple of 64");
    TORCH_CHECK(scale.numel() == 1 || scale.numel() == n, "qf_pdl_fp8_gemv: scale numel must be 1 or N");
    TORCH_CHECK((x.stride(0) % 16 == 0) && (w.stride(0) % 16 == 0), "qf_pdl_fp8_gemv: row strides must be multiples of 16");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u &&
                (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15u) == 0u,
                "qf_pdl_fp8_gemv: x must be 32-byte aligned and w 16-byte aligned");

    at::Tensor y = resolve_out_tensor(x, out, m, n);
    bool const out_fp32 = (y.scalar_type() == at::kFloat);
    bool const per_channel = (scale.numel() > 1);
    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bf16 const* x_ptr = reinterpret_cast<bf16 const*>(x.data_ptr());
    uint8_t const* w_ptr = reinterpret_cast<uint8_t const*>(w.data_ptr());
    float const* s_ptr = scale.data_ptr<float>();
    void* out_ptr = y.data_ptr();
    int64_t const xs = x.stride(0);
    int64_t const ws = w.stride(0);
    int64_t const os = y.stride(0);

    bool const k128_ok = (k % 128 == 0) &&
                         ((w.stride(0) % 32) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w.data_ptr()) & 31u) == 0u);

    ScopedL2PersistWindow l2_win(
        stream, x.get_device(), x.data_ptr(),
        static_cast<size_t>(m) * static_cast<size_t>(xs) * sizeof(bf16),
        sm120_l2_persist_enabled());

    // M == 1 dedicated warp-per-row FMA path (zero SMEM, zero __syncthreads, 512B coalesced W loads).
    // Empirically on RTX PRO 6000 (SM120) Cold-L2:
    // - Small-N/K (n <= 2560, k <= 2560): k128 single-step MMA wins +17%..+62% vs M1 FMA.
    // - Skinny very-long-K (n <= 3072, k >= 6144): k128 MMA TN=16 wins slightly vs M1 FMA.
    // - Qwen4 o_proj (n <= 2048, k == 4096) and wide-N (n > 3072): M1 FMA wins +5%..+13.4%!
    bool const use_m1_fma = (m == 1) && (
        variant == 5 || variant == 6 || variant == 12 ||
        (variant == 0 && !(k128_ok && ((n <= 2560 && k <= 2560) || (n <= 3072 && k >= 6144))))
    );
    if (use_m1_fma) {
        int const rpw = (variant == 5)  ? 1 :
                        (variant == 6)  ? 2 :
                        (variant == 12) ? 4 :
                        ((n > 16384) ? 4 : ((n > 8192) ? 2 : 1));
        if (rpw == 1) {
            launch_fp8_m1<4, 1>(stream, x_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, per_channel, pdl, out_fp32);
        } else if (rpw == 2) {
            launch_fp8_m1<4, 2>(stream, x_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, per_channel, pdl, out_fp32);
        } else {
            launch_fp8_m1<4, 4>(stream, x_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, per_channel, pdl, out_fp32);
        }
        return y;
    }

    // M = 2..4 wide-N (e.g. Venus qkv [6144, 2560]): zero-SMEM batched warp-per-row FMA (RPW=2)
    // reuses 1-op FP8 unpack across M rows and wins +5.4% Cold-L2 over MMA!
    if (variant == 0 && m >= 2 && m <= 4 && n > 5120 && n <= 8192 && k <= 4096) {
        if (m <= 2) {
            launch_fp8_batched_fma<2, 4, 2, false>(
                stream, static_cast<void const*>(x_ptr), w_ptr, s_ptr, out_ptr,
                xs, ws, os, m, n, k, per_channel, pdl, out_fp32);
        } else {
            launch_fp8_batched_fma<4, 4, 2, false>(
                stream, static_cast<void const*>(x_ptr), w_ptr, s_ptr, out_ptr,
                xs, ws, os, m, n, k, per_channel, pdl, out_fp32);
        }
        return y;
    }

    if (!k128_ok) {
        constexpr int KS = 8;
        int const blocks = (n + 15) / 16;
        bool const early_trigger = (blocks <= single_wave_cta_limit(KS * 32));
        int const num_chunks = k / 64;
        auto go_k64 = [&](auto l2_tag) {
            constexpr bool L2S = decltype(l2_tag)::value;
            if (m <= 8) {
                launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                           fp8_gemv_mma_k64_kernel<KS, 1, L2S>,
                           x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os,
                           m, n, num_chunks, per_channel, pdl, early_trigger, out_fp32);
            } else {
                launch_pdl(stream, dim3(blocks), dim3(KS * 32), pdl,
                           fp8_gemv_mma_k64_kernel<KS, 2, L2S>,
                           x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os,
                           m, n, num_chunks, per_channel, pdl, early_trigger, out_fp32);
            }
        };
        if (sm120_l2_stream_enabled()) go_k64(std::true_type{});
        else go_k64(std::false_type{});
        return y;
    }

    int64_t mode = variant;
    if (mode == 0 || mode == 5 || mode == 6 || mode == 12) {
        // Empirically tuned SM120 (188-SM) auto-dispatch (200 MB Cold-L2 + Graph-PDL):
        // - Skinny long-K (N<=3072, K>=6144) & M>8: TILE_N=16 (1.05x-1.12x on 2560x6144/7680, 1.40x vs TN8 @ M=12).
        // - Skinny K<=4096, M<=8: TILE_N=8 (1.13x-1.32x on 2048x4096).
        // - Long-K medium-N (N<=4096, K>=12288, e.g. H=4096 draft fc K=16384/20480): TILE_N=16 (256 CTAs > 188 SMs).
        // - Wide N (12288..24576, K<=4096) at M=9..16: TILE_N=64 KS=4 (mode 7: 4x X reuse, 192..384 CTAs, 1 wave).
        // - Wide N (9216..24576, K<=4096) at M<=8: TILE_N=32 KS=4 (mode 8: 288..768 CTAs, 2x X reuse).
        // - Huge N (>24576, lm_head): TILE_N=32 KS=4 for M<=12, TILE_N=64 for M=16.
        int const num_chunks = k / 128;
        if (n <= 3072) {
            if (k == 4096 || (n <= 256 && k <= 2048) || (n >= 2048 && k <= 640)) {
                // Single-wave TN=16 avoids 2-wave tail on Qwen4 o_proj (2048x4096, +6.7%)
                // and wins on Qwen4 router (256x2048) and Venus sh_dn (2560x640).
                mode = 2;
            } else if (n <= 1280 && k == 2560) {
                // Exact single-step HALF_N KS=20 wins across M=1..16 on Venus router (512x2560, +14% M=16)
                // and Venus sh_up (1280x2560, +26% M=1 / +4% M=16).
                mode = 1;
            } else {
                mode = (k >= 6144 || m > 8) ? 2 : 1;
            }
        } else if (n <= 5120) {
            // Keep >= 188 CTAs on 188-SM SM120 (e.g. Day-0 H=4096: TN=16 -> 256 CTAs vs TN=32 -> 128 CTAs).
            mode = 2;
        } else if (n <= 24576) {
            if (m > 8 && n > 13312 && n <= 16384 && k <= 3072) {
                // Venus GDN in_proj_qkvz [16384, 2560] M=16: TN=32 KS=4 (mode 8) wins +5.6% (34.90 vs 36.86 us).
                mode = 8;
            } else if (m > 8 && n >= 12288 && k <= 4096 && (num_chunks % 4 == 0)) {
                mode = 7;
            } else if (m > 4 && m <= 8 && n >= 12288 && n <= 13312 && k <= 3072 && (num_chunks % 5 == 0)) {
                // Venus QSA attn_qkv [13312, 2560] M=8: TN=32 KS=5 (mode 14) wins +3.4% (28.67 vs 29.65 us).
                mode = 14;
            } else {
                mode = (n >= 9216 && k <= 4096) ? 8 : 3;
            }
        } else {
            mode = (m <= 12) ? 8 : 4;
        }
    }

    if (mode == 7) {
        launch_fp8_k128<4, 4, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 8) {
        launch_fp8_k128<4, 2, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 9) {
        launch_fp8_k128<8, 1, true>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 10) {
        launch_fp8_k128<4, 1, true>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 11) {
        launch_fp8_k128<8, 1, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 13) {
        launch_fp8_k128<10, 1, true>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 14) {
        launch_fp8_k128<5, 2, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 15) {
        launch_fp8_k128<5, 4, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 16) {
        launch_fp8_k128<8, 2, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k / 128, per_channel, pdl, out_fp32);
    } else if (mode == 1) {
        dispatch_fp8_k128_ks<1, true>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, pdl, out_fp32);
    } else if (mode == 2) {
        dispatch_fp8_k128_ks<1, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, pdl, out_fp32);
    } else if (mode == 3) {
        dispatch_fp8_k128_ks<2, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, pdl, out_fp32);
    } else {
        dispatch_fp8_k128_ks<4, false>(stream, x_ptr, w_ptr, s_ptr, out_ptr, xs, ws, os, m, n, k, per_channel, pdl, out_fp32);
    }
    return y;
}

// variant:
//   0: auto (default SM120 dispatch: M==1 warp-per-row; M>=2 TN=8 for N<=2048 & M<=8, TN=16 for N<=3072, TN=32 for N<=16384, else TN=64)
//   1: force TILE_N=8  (HALF_N k128 MMA, auto KS, SK=1)
//   2: force TILE_N=16 (RN=1 k128 MMA, auto KS, SK=1)
//   3: force TILE_N=32 (RN=2 k128 MMA, auto KS, SK=1)
//   4: force TILE_N=64 (RN=4 k128 MMA, auto KS, SK=1)
//   5: force TILE_N=32 (RN=2, KS=4, SK=2 with workspace -> PDL reduce; falls back to SK=1 if workspace absent)
//   6: force TILE_N=32 (RN=2, KS=4, SK=4 with workspace -> PDL reduce; falls back to SK=1 if workspace absent)
//   7: force TILE_N=64 (RN=4, KS=4, SK=4 with workspace -> PDL reduce; falls back to SK=1 if workspace absent)
//   8: force TILE_N=16 (RN=1, KS=8, SK=1)
//   9: force TILE_N=8  (HALF_N, KS=8, SK=1)
//  10: force M==1 warp-per-row FMA (WARPS=4, ROWS_PER_WARP=1; falls back to auto if M>1)
//  11: force M==1 warp-per-2-rows FMA (WARPS=4, ROWS_PER_WARP=2; falls back to auto if M>1)
//  12: force TILE_N=64 (RN=4, KS=6, SK=4 with workspace -> PDL reduce; exact 160 CTAs x 6w for Q38 2560x6144)
//  13: force TILE_N=32 (RN=2, KS=6, SK=4 with workspace -> PDL reduce; 320 CTAs x 6w for Q38 2560x6144)
//  14: force TILE_N=32 (RN=2, KS=8, SK=2 with workspace -> PDL reduce; 160 CTAs x 8w, half SK traffic)
//  15: force TILE_N=16 (RN=1, KS=6, SK=2 with workspace -> PDL reduce; 320 CTAs x 6w)
//  16: force TILE_N=64 (RN=4, KS=8, SK=3 with workspace -> PDL reduce; 120/144 CTAs x 8w, 4x X reuse)
//  17: force M==1 warp-per-2-rows FMA (WARPS=2, ROWS_PER_WARP=2 -> 4 rows/CTA, 2x X/Z/norm reuse; falls back to auto if M>1)
//  18: force 2-stage L2 norm_gate_to_f16 -> TILE_N=16, KS=16 f16in MMA (when workspace present)
//  19: force 2-stage L2 norm_gate_to_f16 -> TILE_N=8 HALF_N, KS=8 f16in MMA (when workspace present)
//  20: force 2-stage L2 norm_gate_to_f16 -> TILE_N=16, KS=12 f16in MMA (when workspace present)
//  21: force 2-stage L2 norm_gate_to_f16 -> TILE_N=16, KS=8 f16in MMA (when workspace present)
at::Tensor qf_pdl_fp8_gemv_norm_gated(
        const at::Tensor& x,
        const at::Tensor& z,
        const at::Tensor& norm_weight,
        const at::Tensor& w,
        const at::Tensor& scale,
        double eps,
        bool sigmoid_gate,
        const c10::optional<at::Tensor>& out,
        const c10::optional<at::Tensor>& workspace,
        bool pdl,
        int64_t variant) {
    TORCH_CHECK(x.is_cuda() && z.is_cuda() && norm_weight.is_cuda() && w.is_cuda() && scale.is_cuda(),
                "qf_pdl_fp8_gemv_norm_gated: CUDA tensors required");
    TORCH_CHECK(x.device() == z.device() && x.device() == norm_weight.device() &&
                x.device() == w.device() && x.device() == scale.device(),
                "qf_pdl_fp8_gemv_norm_gated: all tensors must share device");
    TORCH_CHECK(x.dim() == 2 && z.dim() == 2 && w.dim() == 2,
                "qf_pdl_fp8_gemv_norm_gated: 2D x, z, w required");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && z.scalar_type() == at::kBFloat16,
                "qf_pdl_fp8_gemv_norm_gated: x and z must be BF16");
    TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn || w.scalar_type() == at::kByte,
                "qf_pdl_fp8_gemv_norm_gated: w must be float8_e4m3fn or uint8");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous(),
                "qf_pdl_fp8_gemv_norm_gated: scale must be contiguous float32");
    TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.is_contiguous(),
                "qf_pdl_fp8_gemv_norm_gated: norm_weight must be contiguous 1D");
    TORCH_CHECK(norm_weight.scalar_type() == at::kBFloat16 || norm_weight.scalar_type() == at::kFloat,
                "qf_pdl_fp8_gemv_norm_gated: norm_weight must be bfloat16 or float32");
    TORCH_CHECK(x.stride(1) == 1 && z.stride(1) == 1 && w.stride(1) == 1,
                "qf_pdl_fp8_gemv_norm_gated: row-contiguous (stride(1)==1) x, z, w required");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    int const n = static_cast<int>(w.size(0));
    TORCH_CHECK(z.size(0) == m && z.size(1) == k, "qf_pdl_fp8_gemv_norm_gated: z shape mismatch");
    TORCH_CHECK(w.size(1) == k, "qf_pdl_fp8_gemv_norm_gated: K mismatch");
    TORCH_CHECK(m >= 1 && m <= kMaxRows, "qf_pdl_fp8_gemv_norm_gated: M must be in 1..16");
    TORCH_CHECK(k >= 128 && (k % 128 == 0), "qf_pdl_fp8_gemv_norm_gated: K must be a positive multiple of 128");
    TORCH_CHECK(n >= 1, "qf_pdl_fp8_gemv_norm_gated: N must be positive");
    TORCH_CHECK(norm_weight.numel() == 128 || norm_weight.numel() == k,
                "qf_pdl_fp8_gemv_norm_gated: norm_weight numel must be 128 or K");
    TORCH_CHECK(scale.numel() == 1 || scale.numel() == n,
                "qf_pdl_fp8_gemv_norm_gated: scale numel must be 1 or N");
    TORCH_CHECK((x.stride(0) % 16 == 0) && (z.stride(0) % 16 == 0) && (w.stride(0) % 32 == 0),
                "qf_pdl_fp8_gemv_norm_gated: x/z row strides must be multiples of 16 and w stride multiple of 32");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u &&
                (reinterpret_cast<uintptr_t>(z.data_ptr()) & 31u) == 0u &&
                (reinterpret_cast<uintptr_t>(w.data_ptr()) & 31u) == 0u,
                "qf_pdl_fp8_gemv_norm_gated: x, z, w must be 32-byte aligned");

    bool const nw_fp32 = (norm_weight.scalar_type() == at::kFloat);
    bool const nw_full = (norm_weight.numel() == k);
    if (!nw_fp32) {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) & 31u) == 0u,
                    "qf_pdl_fp8_gemv_norm_gated: BF16 norm_weight must be 32-byte aligned");
    } else {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) & 15u) == 0u,
                    "qf_pdl_fp8_gemv_norm_gated: FP32 norm_weight must be 16-byte aligned");
    }

    at::Tensor y = resolve_out_tensor(x, out, m, n);
    bool const out_fp32 = (y.scalar_type() == at::kFloat);
    bool const per_channel = (scale.numel() > 1);
    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bf16 const* x_ptr = reinterpret_cast<bf16 const*>(x.data_ptr());
    bf16 const* z_ptr = reinterpret_cast<bf16 const*>(z.data_ptr());
    void const* nw_ptr = norm_weight.data_ptr();
    uint8_t const* w_ptr = reinterpret_cast<uint8_t const*>(w.data_ptr());
    float const* s_ptr = scale.data_ptr<float>();
    void* out_ptr = y.data_ptr();
    int64_t const xs = x.stride(0);
    int64_t const zs = z.stride(0);
    int64_t const ws = w.stride(0);
    int64_t const os = y.stride(0);
    float const eps_f = static_cast<float>(eps);
    int const num_chunks = k / 128;

    float* ws_buf = nullptr;
    int64_t ws_cap = 0;
    if (workspace.has_value()) {
        const at::Tensor& wsv = workspace.value();
        if (wsv.is_cuda() && wsv.device() == x.device() &&
            wsv.scalar_type() == at::kFloat && wsv.is_contiguous()) {
            ws_buf = wsv.data_ptr<float>();
            ws_cap = wsv.numel();
        }
    }

    ScopedL2PersistWindow l2_win(
        stream, x.get_device(), x.data_ptr(),
        static_cast<size_t>(m) * static_cast<size_t>(xs) * sizeof(bf16),
        sm120_l2_persist_enabled());

    // Fast L2-resident 2-stage PDL path (norm_gate_to_f16 -> pure-FP16-input FP8 GEMV):
    // Eliminates z/norm_w/sigmoid/BF16->FP16 clamp from the GEMV loop AND eliminates splitk_reduce.
    // Wins +20%..+70% vs old v0 and +3%..+30% vs old v6 across Venus (2560,6144) & Qwen4 (2048,4096) M=1..16!
    bool const can_2stage = (ws_buf != nullptr) && (ws_cap >= static_cast<int64_t>(m) * k / 2);
    bool const want_2stage = (variant == 0 || variant == 6 || (variant >= 18 && variant <= 21));
    if (can_2stage && want_2stage) {
        __half* const x_f16 = reinterpret_cast<__half*>(ws_buf);
        launch_pdl(stream, dim3((num_chunks + 3) / 4, m), dim3(128), pdl,
                   norm_gate_to_f16_kernel,
                   x_ptr, z_ptr, nw_ptr, x_f16, xs, zs, m, k, eps_f,
                   sigmoid_gate, nw_fp32, nw_full, pdl);

        if (variant == 18) {
            if (m <= 8) launch_fp8_f16in<16, 1, 1, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            else        launch_fp8_f16in<16, 1, 2, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            return y;
        }
        if (variant == 19) {
            if (m <= 8) launch_fp8_f16in<8, 1, 1, true>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            else        launch_fp8_f16in<8, 1, 2, true>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            return y;
        }
        if (variant == 20) {
            if (m <= 8) launch_fp8_f16in<12, 1, 1, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            else        launch_fp8_f16in<12, 1, 2, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            return y;
        }
        if (variant == 21) {
            if (m <= 8) launch_fp8_f16in<8, 1, 1, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            else        launch_fp8_f16in<8, 1, 2, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            return y;
        }

        if (m == 1) {
            if (n > 2048 && n <= 3072 && k >= 4096) {
                launch_fp8_f16in<16, 1, 1, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
                return y;
            }
            if (n <= 4096) {
                launch_fp8_batched_fma<1, 4, 1, true>(stream, static_cast<void const*>(x_f16), w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, k, per_channel, pdl, out_fp32, false);
            } else if (n <= 16384) {
                launch_fp8_batched_fma<1, 4, 2, true>(stream, static_cast<void const*>(x_f16), w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, k, per_channel, pdl, out_fp32, false);
            } else {
                launch_fp8_batched_fma<1, 4, 4, true>(stream, static_cast<void const*>(x_f16), w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, k, per_channel, pdl, out_fp32, false);
            }
            return y;
        }
        if (m <= 4 && n <= 3072 && k >= 6144) {
            if (m <= 2) {
                launch_fp8_batched_fma<2, 4, 1, true>(stream, static_cast<void const*>(x_f16), w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, k, per_channel, pdl, out_fp32, false);
            } else {
                launch_fp8_batched_fma<4, 4, 1, true>(stream, static_cast<void const*>(x_f16), w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, k, per_channel, pdl, out_fp32, true);
            }
            return y;
        }
        if (m <= 8 && n <= 2048) {
            launch_fp8_f16in<8, 1, 1, true>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            return y;
        }
        if (m <= 8 && n <= 3072) {
            launch_fp8_f16in<16, 1, 1, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            return y;
        }
        if (n <= 3072) {
            int const blocks = (n + 15) / 16;
            if (blocks <= kSmCountHint && (num_chunks % 12 == 0)) {
                launch_fp8_f16in<12, 1, 2, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            } else {
                launch_fp8_f16in<8, 1, 2, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            }
            return y;
        }
        if (n <= 16384) {
            if (m <= 8) launch_fp8_f16in<8, 2, 1, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            else        launch_fp8_f16in<8, 2, 2, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
            return y;
        }
        if (m <= 8) launch_fp8_f16in<4, 4, 1, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
        else        launch_fp8_f16in<4, 4, 2, false>(stream, x_f16, w_ptr, s_ptr, out_ptr, static_cast<int64_t>(k), ws, os, m, n, num_chunks, per_channel, pdl, out_fp32);
        return y;
    }

    // Dedicated zero-SMEM M == 1 warp-per-row fused RMSNormGated + FP8 PDL kernel (fallback when workspace is absent).
    if (m == 1 && (variant == 0 || variant == 10 || variant == 11 || variant == 17)) {
        if (variant == 10) {
            launch_fp8_m1_norm_gated<4, 1>(stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, eps_f, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else if (variant == 11 || (variant == 0 && n > 4096)) {
            launch_fp8_m1_norm_gated<4, 2>(stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, eps_f, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        } else {
            launch_fp8_m1_norm_gated<2, 2>(stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws, n, k, eps_f, per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
        }
        return y;
    }

    int64_t mode = variant;
    if (mode == 0 || mode == 10 || mode == 11 || mode == 17) {
        if (n <= 2048 && m <= 8) {
            mode = 1;
        } else if (n <= 3072) {
            mode = 2;
        } else if (n <= 16384) {
            mode = 3;
        } else {
            mode = 4;
        }
    }

    bool const dsm_ok = sm120_dsmem_splitk_enabled();
    if (mode == 5) {
        int const sk = ((dsm_ok || (ws_buf != nullptr && ws_cap >= static_cast<int64_t>(2) * m * n)) && num_chunks >= 8) ? 2 : 1;
        launch_fp8_k128_norm_gated<4, 2, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws_buf,
            xs, zs, ws, os, m, n, num_chunks, sk, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 6) {
        int const sk = ((dsm_ok || (ws_buf != nullptr && ws_cap >= static_cast<int64_t>(4) * m * n)) && num_chunks >= 16) ? 4 : 1;
        launch_fp8_k128_norm_gated<4, 2, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws_buf,
            xs, zs, ws, os, m, n, num_chunks, sk, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 7) {
        int const sk = ((dsm_ok || (ws_buf != nullptr && ws_cap >= static_cast<int64_t>(4) * m * n)) && num_chunks >= 16) ? 4 : 1;
        launch_fp8_k128_norm_gated<4, 4, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws_buf,
            xs, zs, ws, os, m, n, num_chunks, sk, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 8) {
        launch_fp8_k128_norm_gated<8, 1, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, nullptr,
            xs, zs, ws, os, m, n, num_chunks, 1, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 9) {
        launch_fp8_k128_norm_gated<8, 1, true>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, nullptr,
            xs, zs, ws, os, m, n, num_chunks, 1, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 12) {
        int const sk = ((dsm_ok || (ws_buf != nullptr && ws_cap >= static_cast<int64_t>(4) * m * n)) && num_chunks >= 24) ? 4 : 1;
        launch_fp8_k128_norm_gated<6, 4, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws_buf,
            xs, zs, ws, os, m, n, num_chunks, sk, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 13) {
        int const sk = ((dsm_ok || (ws_buf != nullptr && ws_cap >= static_cast<int64_t>(4) * m * n)) && num_chunks >= 24) ? 4 : 1;
        launch_fp8_k128_norm_gated<6, 2, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws_buf,
            xs, zs, ws, os, m, n, num_chunks, sk, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 14) {
        int const sk = ((dsm_ok || (ws_buf != nullptr && ws_cap >= static_cast<int64_t>(2) * m * n)) && num_chunks >= 16) ? 2 : 1;
        launch_fp8_k128_norm_gated<8, 2, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws_buf,
            xs, zs, ws, os, m, n, num_chunks, sk, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 15) {
        int const sk = ((dsm_ok || (ws_buf != nullptr && ws_cap >= static_cast<int64_t>(2) * m * n)) && num_chunks >= 12) ? 2 : 1;
        launch_fp8_k128_norm_gated<6, 1, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws_buf,
            xs, zs, ws, os, m, n, num_chunks, sk, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 16) {
        int const sk = (ws_buf != nullptr && ws_cap >= static_cast<int64_t>(3) * m * n && num_chunks >= 24) ? 3 : 1;
        launch_fp8_k128_norm_gated<8, 4, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr, ws_buf,
            xs, zs, ws, os, m, n, num_chunks, sk, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 1) {
        dispatch_fp8_k128_norm_gated_ks<1, true>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr,
            xs, zs, ws, os, m, n, k, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 2) {
        dispatch_fp8_k128_norm_gated_ks<1, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr,
            xs, zs, ws, os, m, n, k, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else if (mode == 3) {
        dispatch_fp8_k128_norm_gated_ks<2, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr,
            xs, zs, ws, os, m, n, k, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    } else {
        dispatch_fp8_k128_norm_gated_ks<4, false>(
            stream, x_ptr, z_ptr, nw_ptr, w_ptr, s_ptr, out_ptr,
            xs, zs, ws, os, m, n, k, eps_f,
            per_channel, sigmoid_gate, nw_fp32, nw_full, pdl, out_fp32);
    }
    return y;
}
