// SPDX-License-Identifier: Apache-2.0
// Quasar SM120 AOT PTX Tensor-Core NVFP4 Sparse-MQA Attention Kernel (Mistral 5 / NemoChonk-Nano).
//
// Directly consumes Quasar 288-byte NVFP4 Sparse-MQA KV rows in-place (zero dequant buffer,
// +57% GPU KV capacity over 528B FP8: ~7.2M-7.5M GPU KV tokens on 1x RTX PRO 6000 96GB!):
//   Row layout (288 B/slot = 18 * 16 B, 16-byte aligned, 0 SMEM bank conflicts):
//     [0..127]   K E2M1 codes  (256 dims packed, even=lo nibble, odd=hi nibble)
//     [128..143] K E4M3 scales (16 block-16 scales, pure E4M3 without global scale)
//     [144..271] V E2M1 codes  (256 dims packed, even=lo nibble, odd=hi nibble)
//     [272..287] V E4M3 scales (16 block-16 scales, pure E4M3 without global scale)
//
// Architecture (zero-spill 4-warp HD-Split VT=32, 100%-overlapped double-buffered cp.async):
//   - Adapted from Quasar qsa_sm120_fp4_verify.cu for direct physical-slot Sparse-MQA
//     indices [S_q, 1, index_topk] with per-row topk_length [S_q] and -1 / OOB masking.
//   - Supports 1 <= H_q <= 16 (N_SLICE=1 for H_q<=8, N_SLICE=2 for 9..16; NemoChonk-Nano H_q=16).
//   - Native SM120 PTX `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `__hmul2` +
//     `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (FP32 accumulators, cos = 0.999999).
//   - Single-split fused kernel for prefill (S_q >= 256 -> 0 workspace / 0 merge overhead)
//     and PDL-chained split-K + merge for low-batch decode/verify (S_q = 1..128).
//   - 100% CUDA-graph safe via persistent grow-only workspace.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace sparse_mqa_sm120 {

constexpr int kHD = 256;
constexpr int kHalfRow = 144;   // 128B E2M1 + 16B E4M3 scales (9 * 16B)
constexpr int kFullRow = 288;   // 144B K + 144B V (18 * 16B)
constexpr int kVT = 32;         // KV tokens per cp.async stage
constexpr int kSlotRing = 2;    // 2-slot index ring for staggered K/V overlap
constexpr float kLog2e = 1.44269504088896340736f;
constexpr int kMaxDevices = 16;

inline bool sm120_l2_stream_for_rows(int rows) {
    const char* env = std::getenv("QUASAR_SM120_L2_STREAM");
    if (env && env[0] != '\0') {
        return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
    }
    // Reuse-aware default: stream KV with L2::evict_first on decode/verify (rows <= 32)
    // where each token is read once, but keep normal L2 residency on prefill (rows > 32,
    // e.g. Q=4096 reusing the <=30 MiB 103K NVFP4 KV cache ~81x inside SM120's 128 MiB L2!).
    return rows <= 32;
}

inline bool sm120_l2_persist_enabled() {
    const char* env = std::getenv("QUASAR_SM120_L2_PERSIST");
    if (!env || env[0] == '\0') return false;
    return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

struct ScopedL2PersistWindow {
    cudaStream_t stream = nullptr;
    bool active = false;

    static int max_window_bytes(int dev) {
        static int s_max_win[kMaxDevices] = {};
        static int s_inited[kMaxDevices] = {};
        if (dev >= 0 && dev < kMaxDevices && s_inited[dev]) return s_max_win[dev];
        int win = 0, max_persist = 0;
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

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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

__device__ __forceinline__ void cp_async16_pred_cg_l2_128b(void* smem, const void* gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(smem_u32(smem)), "l"(gmem), "r"(src_bytes) : "memory");
#else
    (void)smem; (void)gmem; (void)src_bytes;
#endif
}

// Compile-time reuse-aware KV cp.async:
//   - L2_STREAM=true  (decode/verify): L2::evict_first avoids polluting L2 with single-use KV
//     (20-bit SMEM mask avoids ptxas 13.x sm_120a uniform-SMEM + cache_hint mis-encoding).
//   - L2_STREAM=false (prefill): L1-bypass cp.async.cg.L2::128B with normal L2 residency
//     and zero createpolicy/branch overhead so 4096 query CTAs reuse KV in SM120's 128 MiB L2.
template <bool L2_STREAM>
__device__ __forceinline__ void cp_async16_pred_kv(
    void* smem, const void* gmem, int src_bytes, uint64_t l2_ef_pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (L2_STREAM) {
        asm volatile(
            "{ .reg .u32 sm; and.b32 sm, %0, 0x000fffff; "
            "cp.async.cg.shared.global.L2::128B.L2::cache_hint [sm], [%1], 16, %2, %3; }"
            :: "r"(smem_u32(smem)), "l"(gmem), "r"(src_bytes), "l"(l2_ef_pol) : "memory");
        return;
    }
#endif
    (void)l2_ef_pol;
    cp_async16_pred_cg_l2_128b(smem, gmem, src_bytes);
}

__device__ __forceinline__ int32_t ld_global_na_efl2_i32(const int32_t* p, uint64_t policy) {
    int32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.s32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(policy));
#else
    (void)policy;
    v = __ldg(p);
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_global_na_efl2_u4(const void* p, uint64_t policy) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
#else
    (void)policy;
    v = *reinterpret_cast<const uint4*>(p);
#endif
    return v;
}

__device__ __forceinline__ uint2 ld_global_na_efl2_u2(const void* p, uint64_t policy) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(policy));
#else
    (void)policy;
    v = *reinterpret_cast<const uint2*>(p);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_global_na_efl2_u32(const void* p, uint64_t policy) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(policy));
#else
    (void)policy;
    v = *reinterpret_cast<const uint32_t*>(p);
#endif
    return v;
}

__device__ __forceinline__ void st_global_na_efl2_u32(void* p, uint32_t v, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(p), "r"(v), "l"(policy));
#else
    (void)policy;
    *reinterpret_cast<uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    r0 = r1 = r2 = r3 = 0u; (void)smem_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    r0 = r1 = r2 = r3 = 0u; (void)smem_addr;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ float fast_exp2(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float fast_rcp(float x) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t two_bytes) {
    uint32_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(two_bytes));
#else
    out = 0u;
#endif
    return out;
}

__device__ __forceinline__ void e2m1x8_to_f16x8(uint32_t word, uint32_t (&h)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(word));
#else
    h[0] = h[1] = h[2] = h[3] = 0u;
#endif
}

__device__ __forceinline__ void mma_f16_f32acc(
    const uint32_t (&a)[4], uint32_t b0, uint32_t b1, float (&d)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a),
                        *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t bf16x2_u32_to_f16x2(uint32_t raw) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f = __bfloat1622float2(b2);
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int sp_row(int kv) {
    return ((kv & 1) << 4) | (kv >> 1);
}

// Bank-conflict-free float4 index for 4-warp s_partial reduction (0 bank conflicts on LDS.128).
__device__ __forceinline__ int sp_vec_idx(int hs, int sr, int h) {
    const int grp = (sr & ~3) + (h >> 1);
    const int sub = (((sr & 3) << 1) | (h & 1)) ^ ((sr >> 4) & 1);
    return (hs * 32 + grp) * 8 + sub;
}

template <int N_SLICE>
struct SmemLayout {
    static constexpr int RAW_K_BYTES = kVT * kHalfRow;                         // 4,608 B (1-buf: loads during Softmax+PV)
    static constexpr int RAW_V_BYTES = 2 * kVT * kHalfRow;                     // 9,216 B (2-buf: 100% full-tile overlap)
    static constexpr int SP_BYTES    = 4 * N_SLICE * kVT * 8 * sizeof(float);  // 4,096 or 8,192 B
    static constexpr int SLOT_BYTES  = kSlotRing * kVT * sizeof(int64_t);      // 512 B
    static constexpr int P_BYTES     = (N_SLICE == 2) ? (2 * N_SLICE * 32 * sizeof(uint2)) : 0;  // 1,024 B
    static constexpr int ALPHA_BYTES = (N_SLICE == 2) ? (16 * sizeof(float)) : 0;                // 64 B
    static constexpr int META_BYTES  = 16;

    static constexpr int OFF_RAW_K = 0;
    static constexpr int OFF_RAW_V = OFF_RAW_K + RAW_K_BYTES;
    static constexpr int OFF_SP    = OFF_RAW_V + RAW_V_BYTES;
    static constexpr int OFF_SLOT  = OFF_SP + SP_BYTES;
    static constexpr int OFF_P     = OFF_SLOT + SLOT_BYTES;
    static constexpr int OFF_ALPHA = OFF_P + P_BYTES;
    static constexpr int OFF_META  = OFF_ALPHA + ALPHA_BYTES;
    static constexpr int TOTAL     = OFF_META + META_BYTES;
    static_assert(TOTAL >= (N_SLICE * 8 * 264 + N_SLICE * 16) * static_cast<int>(sizeof(float)),
                  "Epilogue o_smem + ml_smem must fit in SmemLayout::TOTAL");
    static_assert(TOTAL <= 25344, "SmemLayout::TOTAL must allow 4 CTAs/SM on SM120");
};

// SPLIT_MODE: 0 = single-split direct store, 1 = workspace split-K.
template <int N_SLICE, int SPLIT_MODE, bool HAS_TOPK_LEN, bool L2_STREAM>
__global__ void __launch_bounds__(128, 4)
sparse_mqa_sm120_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ kv_rows,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_length,
    float* __restrict__ m_out,
    float* __restrict__ l_out,
    float* __restrict__ acc_out,
    __nv_bfloat16* __restrict__ out_ptr,
    float scale,
    int64_t num_slots,
    int64_t q_stride_row,
    int64_t q_stride_head,
    int64_t kv_stride_slot,
    int64_t idx_stride_row,
    int64_t out_stride_row,
    int64_t out_stride_head,
    int index_topk,
    int num_splits,
    int heads_q) {
    constexpr bool SINGLE_SPLIT = (SPLIT_MODE == 0);
    const int row   = blockIdx.x;
    const int split = SINGLE_SPLIT ? 0 : blockIdx.y;

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;   // 0..3 (64 dims/warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    pdl_wait();

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* raw_k    = smem + SmemLayout<N_SLICE>::OFF_RAW_K;
    uint8_t* raw_v    = smem + SmemLayout<N_SLICE>::OFF_RAW_V;
    float* s_partial  = reinterpret_cast<float*>(smem + SmemLayout<N_SLICE>::OFF_SP);
    int64_t* s_slot   = reinterpret_cast<int64_t*>(smem + SmemLayout<N_SLICE>::OFF_SLOT);
    uint2* s_p_u2     = reinterpret_cast<uint2*>(smem + SmemLayout<N_SLICE>::OFF_P);
    float* s_alpha    = reinterpret_cast<float*>(smem + SmemLayout<N_SLICE>::OFF_ALPHA);
    uint32_t* s_valid = reinterpret_cast<uint32_t*>(smem + SmemLayout<N_SLICE>::OFF_META);

    // Single uniform L2::evict_first policy (2 UR regs, 0 R regs) for read-once Q/indices
    // and write-once O (~100 MiB at Q=4096) so the reused NVFP4 KV cache stays 100% L2-hot!
    const uint64_t l2_ef_pol = l2_evict_first_policy();

    // 1. Load Q into registers once via 128-bit L1::no_allocate + L2::evict_first loads
    //    (contiguous 8-elem blocks per lane matching ldmatrix.x4 K order: 4x fewer LDG ops!).
    //    kb=0: w*64 + 8*t + {0..3}, kb=1: w*64 + 8*t + {4..7},
    //    kb=2: w*64 + 32 + 8*t + {0..3}, kb=3: w*64 + 32 + 8*t + {4..7}
    uint32_t q_reg[N_SLICE][4][2];
    const __nv_bfloat16* q_row_base = q_ptr + static_cast<int64_t>(row) * q_stride_row;
    const bool q_aligned16 =
        ((reinterpret_cast<uintptr_t>(q_row_base) & 15u) == 0u) && ((q_stride_head & 7) == 0);
#pragma unroll
    for (int hs = 0; hs < N_SLICE; ++hs) {
        const int h_local = hs * 8 + g;
        if (h_local < heads_q) {
            const __nv_bfloat16* qh = q_row_base + static_cast<int64_t>(h_local) * q_stride_head + w * 64 + 8 * t;
            uint4 q0, q1;
            if (q_aligned16) {
                q0 = ld_global_na_efl2_u4(qh + 0, l2_ef_pol);
                q1 = ld_global_na_efl2_u4(qh + 32, l2_ef_pol);
            } else {
                q0.x = ld_global_na_efl2_u32(qh + 0, l2_ef_pol);
                q0.y = ld_global_na_efl2_u32(qh + 2, l2_ef_pol);
                q0.z = ld_global_na_efl2_u32(qh + 4, l2_ef_pol);
                q0.w = ld_global_na_efl2_u32(qh + 6, l2_ef_pol);
                q1.x = ld_global_na_efl2_u32(qh + 32, l2_ef_pol);
                q1.y = ld_global_na_efl2_u32(qh + 34, l2_ef_pol);
                q1.z = ld_global_na_efl2_u32(qh + 36, l2_ef_pol);
                q1.w = ld_global_na_efl2_u32(qh + 38, l2_ef_pol);
            }
            q_reg[hs][0][0] = bf16x2_u32_to_f16x2(q0.x);
            q_reg[hs][0][1] = bf16x2_u32_to_f16x2(q0.y);
            q_reg[hs][1][0] = bf16x2_u32_to_f16x2(q0.z);
            q_reg[hs][1][1] = bf16x2_u32_to_f16x2(q0.w);
            q_reg[hs][2][0] = bf16x2_u32_to_f16x2(q1.x);
            q_reg[hs][2][1] = bf16x2_u32_to_f16x2(q1.y);
            q_reg[hs][3][0] = bf16x2_u32_to_f16x2(q1.z);
            q_reg[hs][3][1] = bf16x2_u32_to_f16x2(q1.w);
        } else {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                q_reg[hs][kb][0] = 0u;
                q_reg[hs][kb][1] = 0u;
            }
        }
    }

    int eff_topk = index_topk;
    if constexpr (HAS_TOPK_LEN) {
        eff_topk = min(max(__ldg(topk_length + row), 0), index_topk);
    }

    const int32_t* idx_row = indices + static_cast<int64_t>(row) * idx_stride_row;
    const float eff_scale_log2 = scale * kLog2e;

    int split_start, split_end;
    if constexpr (SINGLE_SPLIT) {
        split_start = 0;
        split_end = eff_topk;
    } else {
        const int split_topk = (eff_topk + num_splits - 1) / num_splits;
        split_start = split * split_topk;
        split_end = min(split_start + split_topk, eff_topk);
    }
    const int n_keys  = max(0, split_end - split_start);
    const int n_tiles = (n_keys + kVT - 1) / kVT;

    float acc[4][N_SLICE][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            acc[kb][hs][0] = acc[kb][hs][1] = acc[kb][hs][2] = acc[kb][hs][3] = 0.f;
        }
    }
    // For N_SLICE==2, each warp owns online softmax state for 4 heads (1 scalar m_cur/l_cur per lane!).
    float m_cur[N_SLICE == 2 ? 1 : N_SLICE];
    float l_cur[N_SLICE == 2 ? 1 : N_SLICE];
#pragma unroll
    for (int hs = 0; hs < (N_SLICE == 2 ? 1 : N_SLICE); ++hs) {
        m_cur[hs] = -INFINITY;
        l_cur[hs] = 0.f;
    }

    // Half-row staging (144B K or 144B V per token):
    // 128 threads x 2 iterations -> 256 x 16B = 32 tokens x 8 x 16B codes
    // plus 32 threads (tid < 32) -> 32 tokens x 16B scales.
    const int cp_kv_row0 = tid >> 3;         // 0..15
    const int cp_col16   = tid & 7;          // 0..7
    const int cp_code_off = cp_col16 * 16;   // 0..112
    uint8_t* k_code_dst0 = raw_k + cp_kv_row0 * kHalfRow + cp_code_off;
    uint8_t* v_code_dst0 = raw_v + cp_kv_row0 * kHalfRow + cp_code_off;
    uint8_t* k_sc_dst    = (tid < kVT) ? (raw_k + tid * kHalfRow + 128) : nullptr;
    uint8_t* v_sc_dst    = (tid < kVT) ? (raw_v + tid * kHalfRow + 128) : nullptr;

    // Tile-order rotation across query rows in SINGLE_SPLIT prevents all 188 SMs from hitting
    // identical sink/hub KV cache lines simultaneously in L2.
    const int tile_rot = (SINGLE_SPLIT && n_tiles > 1) ? (row % n_tiles) : 0;

    auto prefetch_tile_slot = [&](int it) -> int32_t {
        if (tid < kVT) {
            int it_eff = it + tile_rot;
            if (it_eff >= n_tiles) it_eff -= n_tiles;
            const int e = split_start + it_eff * kVT + tid;
            return (e < split_end) ? ld_global_na_efl2_i32(idx_row + e, l2_ef_pol) : -1;
        }
        return -1;
    };

    auto commit_tile_slot = [&](int32_t slot32, int rslot) {
        if (tid < kVT) {
            const bool valid = (slot32 >= 0 && static_cast<int64_t>(slot32) < num_slots);
            const uint32_t mask = __ballot_sync(0xffffffffu, valid);
            s_slot[rslot * kVT + tid] = valid ? (static_cast<int64_t>(slot32) * kv_stride_slot) : 0LL;
            if (tid == 0) {
                s_valid[rslot] = mask;
            }
        }
    };

    auto resolve_tile = [&](int it, int rslot) {
        commit_tile_slot(prefetch_tile_slot(it), rslot);
    };

    auto stage_k = [&](int rslot) {
        const uint32_t vmask = s_valid[rslot];
        if (vmask != 0u) {
            const int64_t* sl = s_slot + rslot * kVT;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int kv_row = cp_kv_row0 + c * 16;
                const int sz     = ((vmask >> kv_row) & 1u) ? 16 : 0;
                cp_async16_pred_kv<L2_STREAM>(k_code_dst0 + c * 16 * kHalfRow, kv_rows + sl[kv_row] + cp_code_off, sz, l2_ef_pol);
            }
            if (tid < kVT) {
                const int sz = ((vmask >> tid) & 1u) ? 16 : 0;
                cp_async16_pred_kv<L2_STREAM>(k_sc_dst, kv_rows + sl[tid] + 128, sz, l2_ef_pol);
            }
        }
        cp_async_commit();
    };

    auto stage_v = [&](int vbuf, int rslot) {
        const uint32_t vmask = s_valid[rslot];
        if (vmask != 0u) {
            const int64_t* sl = s_slot + rslot * kVT;
            const int voff = vbuf * kVT * kHalfRow;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int kv_row = cp_kv_row0 + c * 16;
                const int sz     = ((vmask >> kv_row) & 1u) ? 16 : 0;
                cp_async16_pred_kv<L2_STREAM>(v_code_dst0 + voff + c * 16 * kHalfRow, kv_rows + sl[kv_row] + kHalfRow + cp_code_off, sz, l2_ef_pol);
            }
            if (tid < kVT) {
                const int sz = ((vmask >> tid) & 1u) ? 16 : 0;
                cp_async16_pred_kv<L2_STREAM>(v_sc_dst + voff, kv_rows + sl[tid] + kHalfRow + 128, sz, l2_ef_pol);
            }
        }
        cp_async_commit();
    };

    // Precompute ldmatrix SMEM base addresses for this lane
    const uint32_t ldm_k_base = smem_u32(raw_k + (lane & 15) * kHalfRow + w * 32 + (lane >> 4) * 16);
    const uint32_t ldm_v_base = smem_u32(raw_v + (lane & 15) * kHalfRow + w * 32 + (lane >> 4) * 16);
    const uint32_t sel_k_sc = (t & 2) ? 0x3131u : 0x2020u;
    const int g_blk = g >> 2;  // 0 for g=0..3, 1 for g=4..7
    const uint32_t psel_v_lo = static_cast<uint32_t>(g_blk) | (static_cast<uint32_t>(4 + g_blk) << 4);
    const uint32_t psel_v_hi = static_cast<uint32_t>(g_blk + 2) | (static_cast<uint32_t>(4 + g_blk + 2) << 4);

    bool any_valid = false;
    if (n_tiles > 0) {
        resolve_tile(0, 0);
        __syncthreads();
        stage_k(0);
        stage_v(0, 0);
        if (n_tiles > 1) {
            resolve_tile(1, 1);
        }
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int cur  = it & 1;
        const int nxt  = cur ^ 1;
        const int rs_c = cur;
        const int rs_n = nxt;

        // Wait for K[it] and V[it] (in raw_v[cur]) to arrive
        cp_async_wait<0>();
        __syncthreads();

        const uint32_t vmask = s_valid[rs_c];

        // Start V[it+1] into raw_v[nxt] IMMEDIATELY -> 100% full-tile latency hiding!
        if (it + 1 < n_tiles) {
            stage_v(nxt, rs_n);
        }

        // 2. QK^T using single ldmatrix.x4 per 16-token sub-tile (0 PRMT on K codes!)
        if (vmask != 0u) {
            any_valid = true;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const uint32_t sub_mask = (sub == 0) ? (vmask & 0xFFFFu) : (vmask >> 16);
                if (sub_mask == 0u) continue;

                float s_acc[N_SLICE][4];
#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    s_acc[hs][0] = s_acc[hs][1] = s_acc[hs][2] = s_acc[hs][3] = 0.f;
                }

                uint32_t k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3, ldm_k_base + static_cast<uint32_t>(sub * 16 * kHalfRow));

                const uint8_t* kU = raw_k + (sub * 16 + g) * kHalfRow;
                const uint8_t* kL = raw_k + (sub * 16 + g + 8) * kHalfRow;
                const uint32_t scU4 = *reinterpret_cast<const uint32_t*>(kU + 128 + w * 4);
                const uint32_t scL4 = *reinterpret_cast<const uint32_t*>(kL + 128 + w * 4);
                const uint32_t scU_p = e4m3x2_to_f16x2(static_cast<uint16_t>(__byte_perm(scU4, scU4, sel_k_sc)));
                const uint32_t scL_p = e4m3x2_to_f16x2(static_cast<uint16_t>(__byte_perm(scL4, scL4, sel_k_sc)));
                const uint32_t scU_01 = __byte_perm(scU_p, scU_p, 0x1010u);
                const uint32_t scL_01 = __byte_perm(scL_p, scL_p, 0x1010u);
                const uint32_t scU_23 = __byte_perm(scU_p, scU_p, 0x3232u);
                const uint32_t scL_23 = __byte_perm(scL_p, scL_p, 0x3232u);

                {
                    uint32_t u[4], l[4];
                    e2m1x8_to_f16x8(k0, u);
                    e2m1x8_to_f16x8(k1, l);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        u[j] = hmul2_u32(u[j], scU_01);
                        l[j] = hmul2_u32(l[j], scL_01);
                    }
                    const uint32_t af0[4] = {u[0], l[0], u[1], l[1]};
                    const uint32_t af1[4] = {u[2], l[2], u[3], l[3]};
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(af0, q_reg[hs][0][0], q_reg[hs][0][1], s_acc[hs]);
                        mma_f16_f32acc(af1, q_reg[hs][1][0], q_reg[hs][1][1], s_acc[hs]);
                    }
                }
                {
                    uint32_t u[4], l[4];
                    e2m1x8_to_f16x8(k2, u);
                    e2m1x8_to_f16x8(k3, l);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        u[j] = hmul2_u32(u[j], scU_23);
                        l[j] = hmul2_u32(l[j], scL_23);
                    }
                    const uint32_t af2[4] = {u[0], l[0], u[1], l[1]};
                    const uint32_t af3[4] = {u[2], l[2], u[3], l[3]};
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(af2, q_reg[hs][2][0], q_reg[hs][2][1], s_acc[hs]);
                        mma_f16_f32acc(af3, q_reg[hs][3][0], q_reg[hs][3][1], s_acc[hs]);
                    }
                }

                const int rU = sp_row(sub * 16 + g);
                const int rL = sp_row(sub * 16 + g + 8);
#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    s_partial[sp_vec_idx(hs, rU, 2 * t) * 4 + w]     = s_acc[hs][0];
                    s_partial[sp_vec_idx(hs, rU, 2 * t + 1) * 4 + w] = s_acc[hs][1];
                    s_partial[sp_vec_idx(hs, rL, 2 * t) * 4 + w]     = s_acc[hs][2];
                    s_partial[sp_vec_idx(hs, rL, 2 * t + 1) * 4 + w] = s_acc[hs][3];
                }
            }
        }

        // Wait for s_partial writes AND release raw_k for K[it+1]!
        __syncthreads();

        // Overlap K[it+1] load and non-blocking tile[it+2] index load with Softmax + PV!
        // Warp 0 issues only the global LDG here and commits s_slot/s_valid after PV so
        // Softmax's __syncthreads() NEVER stalls on indices[it+2] global memory latency!
        if (it + 1 < n_tiles) {
            stage_k(rs_n);
        }
        int32_t pref_slot32 = -1;
        if (it + 2 < n_tiles) {
            pref_slot32 = prefetch_tile_slot(it + 2);
        }

        if (vmask == 0u) {
            if (it + 2 < n_tiles) {
                commit_tile_slot(pref_slot32, rs_c);
            }
            continue;
        }

        // 3. Cross-warp dot reduction (vectorized LDS.128!) + online softmax + pack P
        uint32_t p_b_local[N_SLICE == 1 ? 2 : 1][1][2];
        const float4* sp_v4 = reinterpret_cast<const float4*>(s_partial);

        if constexpr (N_SLICE == 2) {
            // 4-warp parallel softmax: each warp owns 4 heads (8 lanes/head -> 4x less EX2/LDS/ALU!).
            const int hs_w    = w >> 1;                // 0..1
            const int h_local = ((w & 1) << 2) + (lane >> 3);  // 0..7 within hs_w
            const int sub_w   = (lane >> 2) & 1;       // 0..1
            const int t_w     = lane & 3;              // 0..3
            const int kv0     = sub_w * 16 + 2 * t_w;
            const int sr0     = sub_w * 8 + t_w;

            const int kv_4[4] = {kv0, kv0 + 1, kv0 + 8, kv0 + 9};
            const int sr_4[4] = {sr0, sr0 + 16, sr0 + 4, sr0 + 20};

            float sc[4];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v4 = sp_v4[sp_vec_idx(hs_w, sr_4[i], h_local)];
                const float sum = (v4.x + v4.y) + (v4.z + v4.w);
                const float val = ((vmask >> kv_4[i]) & 1u) ? (sum * eff_scale_log2) : -INFINITY;
                sc[i] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));

            const float m_new  = fmaxf(m_cur[0], mx);
            const float m_safe = (m_new > -1.0e30f) ? m_new : 0.f;
            const float alpha  = (m_cur[0] == m_new)
                                     ? 1.0f
                                     : ((m_cur[0] > -1.0e30f) ? fast_exp2(m_cur[0] - m_safe) : 0.f);

            float pv[4];
            float ps = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pv[i] = fast_exp2(sc[i] - m_safe);
                ps += pv[i];
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            ps += __shfl_xor_sync(0xffffffffu, ps, 4);

            l_cur[0] = fmaf(l_cur[0], alpha, ps);
            m_cur[0] = m_new;

            s_p_u2[(sub_w * 2 + hs_w) * 32 + h_local * 4 + t_w] =
                make_uint2(pack_f16(pv[0], pv[1]), pack_f16(pv[2], pv[3]));
            if ((lane & 7) == 0) {
                s_alpha[hs_w * 8 + h_local] = alpha;
            }
            __syncthreads();

#pragma unroll
            for (int hs = 0; hs < 2; ++hs) {
                const float2 a2 = *reinterpret_cast<const float2*>(&s_alpha[hs * 8 + 2 * t]);
                const float alpha_even = a2.x;
                const float alpha_odd  = a2.y;
                if (__any_sync(0xffffffffu, (alpha_even != 1.0f) | (alpha_odd != 1.0f))) {
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        acc[kb][hs][0] *= alpha_even;
                        acc[kb][hs][2] *= alpha_even;
                        acc[kb][hs][1] *= alpha_odd;
                        acc[kb][hs][3] *= alpha_odd;
                    }
                }
            }
        } else {
            const int kv_idx[8] = {
                2 * t,      2 * t + 1,      2 * t + 8,      2 * t + 9,
                16 + 2 * t, 16 + 2 * t + 1, 16 + 2 * t + 8, 16 + 2 * t + 9
            };
            const int sr_idx[8] = {
                t,      16 + t,      4 + t,  20 + t,
                8 + t,  24 + t,      12 + t, 28 + t
            };
            float sc[8];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v4 = sp_v4[sp_vec_idx(0, sr_idx[i], g)];
                const float sum = (v4.x + v4.y) + (v4.z + v4.w);
                const float val = ((vmask >> kv_idx[i]) & 1u) ? (sum * eff_scale_log2) : -INFINITY;
                sc[i] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

            const float m_new  = fmaxf(m_cur[0], mx);
            const float m_safe = (m_new > -1.0e30f) ? m_new : 0.f;
            const float alpha  = (m_cur[0] == m_new)
                                     ? 1.0f
                                     : ((m_cur[0] > -1.0e30f) ? fast_exp2(m_cur[0] - m_safe) : 0.f);

            float pv[8];
            float ps = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pv[i] = fast_exp2(sc[i] - m_safe);
                ps += pv[i];
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);

            l_cur[0] = fmaf(l_cur[0], alpha, ps);
            m_cur[0] = m_new;

            p_b_local[0][0][0] = pack_f16(pv[0], pv[1]);
            p_b_local[0][0][1] = pack_f16(pv[2], pv[3]);
            p_b_local[1][0][0] = pack_f16(pv[4], pv[5]);
            p_b_local[1][0][1] = pack_f16(pv[6], pv[7]);

            if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                const float alpha_even = __shfl_sync(0xffffffffu, alpha, (2 * t) * 4);
                const float alpha_odd  = __shfl_sync(0xffffffffu, alpha, (2 * t + 1) * 4);
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    acc[kb][0][0] *= alpha_even;
                    acc[kb][0][2] *= alpha_even;
                    acc[kb][0][1] *= alpha_odd;
                    acc[kb][0][3] *= alpha_odd;
                }
            }
        }

        // 4. PV using single ldmatrix.x4.trans per 16-token sub-tile (0 bit-ops, 2x fewer scale cvts!)
        const uint8_t* rv = raw_v + cur * kVT * kHalfRow;
        const uint32_t ldm_v_cur = ldm_v_base + static_cast<uint32_t>(cur * kVT * kHalfRow);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t sub_mask = (sub == 0) ? (vmask & 0xFFFFu) : (vmask >> 16);
            if (sub_mask == 0u) continue;

            uint2 pb_sub[N_SLICE];
            if constexpr (N_SLICE == 2) {
                pb_sub[0] = s_p_u2[(sub * 2 + 0) * 32 + lane];
                pb_sub[1] = s_p_u2[(sub * 2 + 1) * 32 + lane];
            } else {
                pb_sub[0] = make_uint2(p_b_local[sub][0][0], p_b_local[sub][0][1]);
            }

            uint32_t vr0, vr1, vr2, vr3;
            ldmatrix_x4_trans(vr0, vr1, vr2, vr3, ldm_v_cur + static_cast<uint32_t>(sub * 16 * kHalfRow));

            const uint8_t* v0 = rv + (sub * 16 + 2 * t) * kHalfRow;
            const uint8_t* v1 = rv + (sub * 16 + 2 * t + 1) * kHalfRow;
            const uint8_t* v2 = rv + (sub * 16 + 2 * t + 8) * kHalfRow;
            const uint8_t* v3 = rv + (sub * 16 + 2 * t + 9) * kHalfRow;

            const uint32_t sv0 = *reinterpret_cast<const uint32_t*>(v0 + 128 + w * 4);
            const uint32_t sv1 = *reinterpret_cast<const uint32_t*>(v1 + 128 + w * 4);
            const uint32_t sv2 = *reinterpret_cast<const uint32_t*>(v2 + 128 + w * 4);
            const uint32_t sv3 = *reinterpret_cast<const uint32_t*>(v3 + 128 + w * 4);

            // First 32 dims (acc[0] = dims 4g+{0,1}, acc[1] = dims 4g+{2,3})
            {
                const uint32_t sc01 = e4m3x2_to_f16x2(static_cast<uint16_t>(__byte_perm(sv0, sv1, psel_v_lo)));
                const uint32_t sc23 = e4m3x2_to_f16x2(static_cast<uint16_t>(__byte_perm(sv2, sv3, psel_v_lo)));
                uint32_t p0[4], p1[4];
                e2m1x8_to_f16x8(vr0, p0);
                e2m1x8_to_f16x8(vr1, p1);
                {
                    uint32_t vf[4];
                    vf[0] = hmul2_u32(__byte_perm(p0[0], p0[2], 0x5410u), sc01);
                    vf[1] = hmul2_u32(__byte_perm(p0[0], p0[2], 0x7632u), sc01);
                    vf[2] = hmul2_u32(__byte_perm(p1[0], p1[2], 0x5410u), sc23);
                    vf[3] = hmul2_u32(__byte_perm(p1[0], p1[2], 0x7632u), sc23);
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(vf, pb_sub[hs].x, pb_sub[hs].y, acc[0][hs]);
                    }
                }
                {
                    uint32_t vf[4];
                    vf[0] = hmul2_u32(__byte_perm(p0[1], p0[3], 0x5410u), sc01);
                    vf[1] = hmul2_u32(__byte_perm(p0[1], p0[3], 0x7632u), sc01);
                    vf[2] = hmul2_u32(__byte_perm(p1[1], p1[3], 0x5410u), sc23);
                    vf[3] = hmul2_u32(__byte_perm(p1[1], p1[3], 0x7632u), sc23);
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(vf, pb_sub[hs].x, pb_sub[hs].y, acc[1][hs]);
                    }
                }
            }
            // Next 32 dims (acc[2] = dims 32+4g+{0,1}, acc[3] = dims 32+4g+{2,3})
            {
                const uint32_t sc01 = e4m3x2_to_f16x2(static_cast<uint16_t>(__byte_perm(sv0, sv1, psel_v_hi)));
                const uint32_t sc23 = e4m3x2_to_f16x2(static_cast<uint16_t>(__byte_perm(sv2, sv3, psel_v_hi)));
                uint32_t p0[4], p1[4];
                e2m1x8_to_f16x8(vr2, p0);
                e2m1x8_to_f16x8(vr3, p1);
                {
                    uint32_t vf[4];
                    vf[0] = hmul2_u32(__byte_perm(p0[0], p0[2], 0x5410u), sc01);
                    vf[1] = hmul2_u32(__byte_perm(p0[0], p0[2], 0x7632u), sc01);
                    vf[2] = hmul2_u32(__byte_perm(p1[0], p1[2], 0x5410u), sc23);
                    vf[3] = hmul2_u32(__byte_perm(p1[0], p1[2], 0x7632u), sc23);
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(vf, pb_sub[hs].x, pb_sub[hs].y, acc[2][hs]);
                    }
                }
                {
                    uint32_t vf[4];
                    vf[0] = hmul2_u32(__byte_perm(p0[1], p0[3], 0x5410u), sc01);
                    vf[1] = hmul2_u32(__byte_perm(p0[1], p0[3], 0x7632u), sc01);
                    vf[2] = hmul2_u32(__byte_perm(p1[1], p1[3], 0x5410u), sc23);
                    vf[3] = hmul2_u32(__byte_perm(p1[1], p1[3], 0x7632u), sc23);
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(vf, pb_sub[hs].x, pb_sub[hs].y, acc[3][hs]);
                    }
                }
            }
        }

        // Commit prefetched tile[it+2] slot offsets after Softmax+PV hid 100% of index LDG latency.
        // Next iteration's __syncthreads() makes s_slot/s_valid visible before stage_v/stage_k.
        if (it + 2 < n_tiles) {
            commit_tile_slot(pref_slot32, rs_c);
        }
    }

    pdl_trigger();
    __syncthreads();
    constexpr int kOStride = 264;
    float* o_smem  = reinterpret_cast<float*>(smem);
    float* ml_smem = o_smem + (N_SLICE * 8) * kOStride;

    if constexpr (N_SLICE == 2) {
        if ((lane & 7) == 0) {
            const int hl = w * 4 + (lane >> 3);
            if (hl < heads_q) {
                ml_smem[2 * hl]     = m_cur[0];
                ml_smem[2 * hl + 1] = l_cur[0];
            }
        }
    } else {
        if (w == 0 && t == 0) {
            if (g < heads_q) {
                ml_smem[2 * g]     = m_cur[0];
                ml_smem[2 * g + 1] = l_cur[0];
            }
        }
    }
    if (any_valid) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int h0 = hs * 8 + 2 * t;
            const int h1 = h0 + 1;
            const bool ok0 = (h0 < heads_q);
            const bool ok1 = (h1 < heads_q);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int d0 = w * 64 + (kb >> 1) * 32 + 4 * g + (kb & 1) * 2;
                if (ok0) {
                    *reinterpret_cast<float2*>(o_smem + h0 * kOStride + d0) =
                        make_float2(acc[kb][hs][0], acc[kb][hs][2]);
                }
                if (ok1) {
                    *reinterpret_cast<float2*>(o_smem + h1 * kOStride + d0) =
                        make_float2(acc[kb][hs][1], acc[kb][hs][3]);
                }
            }
        }
    }
    __syncthreads();

    if constexpr (SPLIT_MODE == 0) {
        __nv_bfloat16* out_row_base = out_ptr + static_cast<int64_t>(row) * out_stride_row;
        for (int hl = 0; hl < heads_q; ++hl) {
            const float l_tot = ml_smem[2 * hl + 1];
            const float inv_l = (any_valid && l_tot > 0.f) ? fast_rcp(l_tot) : 0.f;
            const float2 ov = any_valid ? *reinterpret_cast<const float2*>(o_smem + hl * kOStride + 2 * tid)
                                        : make_float2(0.f, 0.f);
            st_global_na_efl2_u32(
                out_row_base + static_cast<int64_t>(hl) * out_stride_head + 2 * tid,
                pack_bf16(ov.x * inv_l, ov.y * inv_l),
                l2_ef_pol);
        }
    } else {
        if (tid < heads_q) {
            const int64_t base = (static_cast<int64_t>(row) * heads_q + tid) * num_splits + split;
            m_out[base] = ml_smem[2 * tid];
            l_out[base] = ml_smem[2 * tid + 1];
        }
        if (any_valid) {
            for (int hl = 0; hl < heads_q; ++hl) {
                const int64_t base = (static_cast<int64_t>(row) * heads_q + hl) * num_splits + split;
                *reinterpret_cast<float2*>(acc_out + base * kHD + 2 * tid) =
                    *reinterpret_cast<const float2*>(o_smem + hl * kOStride + 2 * tid);
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4)
sparse_mqa_sm120_nvfp4_merge_kernel(
    const float* __restrict__ m_in,
    const float* __restrict__ l_in,
    const float* __restrict__ acc_in,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t out_stride_row,
    int64_t out_stride_head,
    int heads_q,
    int num_splits) {
    const int rh   = blockIdx.x;
    const int row  = rh / heads_q;
    const int head = rh - row * heads_q;
    const int tid  = threadIdx.x;

    pdl_wait();

    __shared__ float s_w[64];
    __shared__ float s_inv_l;

    if (tid < 32) {
        const int64_t base = static_cast<int64_t>(rh) * num_splits;
        float m_local = -INFINITY;
        float m0 = -INFINITY, l0 = 0.f;
        float m1 = -INFINITY, l1 = 0.f;
        if (tid < num_splits) {
            m0 = m_in[base + tid];
            l0 = l_in[base + tid];
            if (l0 > 0.f) m_local = fmaxf(m_local, m0);
        }
        if (tid + 32 < num_splits) {
            m1 = m_in[base + tid + 32];
            l1 = l_in[base + tid + 32];
            if (l1 > 0.f) m_local = fmaxf(m_local, m1);
        }
        float m_max = m_local;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
        }
        const float m_safe = (m_max > -1.0e30f) ? m_max : 0.f;
        const float w0 = (tid < num_splits && l0 > 0.f) ? fast_exp2(m0 - m_safe) : 0.f;
        const float w1 = (tid + 32 < num_splits && l1 > 0.f) ? fast_exp2(m1 - m_safe) : 0.f;
        if (tid < num_splits) s_w[tid] = w0;
        if (tid + 32 < num_splits) s_w[tid + 32] = w1;

        float l_tot = w0 * l0 + w1 * l1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
        }
        if (tid == 0) {
            s_inv_l = (l_tot > 0.f) ? fast_rcp(l_tot) : 0.f;
        }
    }
    __syncthreads();
    pdl_trigger();

    float acc0 = 0.f, acc1 = 0.f;
    const float inv_l = s_inv_l;
    if (inv_l != 0.f) {
        const int64_t base = static_cast<int64_t>(rh) * num_splits;
        const float2* acc_p = reinterpret_cast<const float2*>(acc_in + base * kHD + 2 * tid);
        for (int s = 0; s < num_splits; ++s) {
            const float ws = s_w[s];
            if (ws > 0.f) {
                const float2 p = __ldg(acc_p + s * (kHD / 2));
                acc0 = fmaf(ws, p.x, acc0);
                acc1 = fmaf(ws, p.y, acc1);
            }
        }
        acc0 *= inv_l;
        acc1 *= inv_l;
    }

    __nv_bfloat16* op = out_ptr + static_cast<int64_t>(row) * out_stride_row +
                        static_cast<int64_t>(head) * out_stride_head + 2 * tid;
    *reinterpret_cast<uint32_t*>(op) = pack_bf16(acc0, acc1);
}

struct MqaWs {
    at::Tensor m, l, acc;
    int64_t cap_partials = 0;
};
static MqaWs g_ws;

template <typename KernelFn, typename... Args>
void launch_pdl(
    cudaStream_t s, dim3 grid, dim3 block, size_t smem_bytes, bool pdl, KernelFn fn, Args... args) {
    cudaLaunchAttribute lattr[1];
    lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    lattr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = s;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

int choose_num_splits(int rows, int topk) {
    if (topk <= 64 || rows >= 384) return 1;
    if (const char* env_force = std::getenv("QUASAR_SPARSE_MQA_SPLITS")) {
        int forced = std::atoi(env_force);
        if (forced > 0) return std::min(64, forced);
    }
    if (rows <= 2) return std::min(64, (topk + 31) / 32);
    if (rows <= 8) return std::min(32, (topk + 63) / 64);
    if (rows <= 32) return std::min(16, (topk + 63) / 64);
    if (rows <= 64) return std::min(8, (topk + 63) / 64);
    if (rows <= 128) return std::min(4, (topk + 127) / 128);
    return std::min(2, (topk + 127) / 128);
}

void ensure_ws(const at::Tensor& like, int64_t need_partials) {
    if (g_ws.cap_partials >= need_partials && g_ws.m.defined() && g_ws.m.device() == like.device()) {
        return;
    }
    auto f32 = like.options().dtype(torch::kFloat32);
    g_ws.m   = torch::empty({need_partials}, f32);
    g_ws.l   = torch::empty({need_partials}, f32);
    g_ws.acc = torch::empty({need_partials, kHD}, f32);
    g_ws.cap_partials = need_partials;
}

}  // namespace sparse_mqa_sm120

bool sparse_mqa_sm120_nvfp4_prealloc(
    const at::Tensor& like, int64_t max_rows, int64_t max_heads_q, int64_t max_splits) {
    c10::cuda::CUDAGuard guard(like.device());
    sparse_mqa_sm120::ensure_ws(like, max_rows * max_heads_q * max_splits);
    return true;
}

at::Tensor sparse_mqa_sm120_nvfp4_fwd(
    const at::Tensor& q,
    const at::Tensor& kv_rows,
    const at::Tensor& indices,
    const c10::optional<at::Tensor>& topk_length,
    double scale,
    const c10::optional<at::Tensor>& out_opt,
    int64_t num_splits_override,
    bool pdl) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3,
                "q must be CUDA BF16 [S_q, H_q, 256]");
    TORCH_CHECK(q.size(2) == sparse_mqa_sm120::kHD && q.stride(2) == 1,
                "q must have head_dim=256 and contiguous last dim");
    const int rows    = static_cast<int>(q.size(0));
    const int heads_q = static_cast<int>(q.size(1));
    TORCH_CHECK(heads_q >= 1 && heads_q <= 16, "sparse_mqa_sm120_nvfp4_fwd supports 1 <= H_q <= 16");
    TORCH_CHECK(kv_rows.is_cuda() && kv_rows.dtype() == torch::kUInt8 && kv_rows.dim() == 3 &&
                kv_rows.size(1) == 1 && kv_rows.size(2) == sparse_mqa_sm120::kFullRow &&
                kv_rows.stride(2) == 1,
                "kv_rows must be CUDA uint8 [num_slots, 1, 288]");
    TORCH_CHECK(indices.is_cuda() && indices.dtype() == torch::kInt32 && indices.dim() == 3 &&
                indices.size(0) == rows && indices.size(1) == 1 && indices.stride(2) == 1,
                "indices must be CUDA int32 [S_q, 1, index_topk]");

    c10::cuda::CUDAGuard guard(q.device());
    at::Tensor out = out_opt.has_value()
                         ? *out_opt
                         : torch::empty({rows, heads_q, sparse_mqa_sm120::kHD}, q.options());
    if (rows == 0) return out;

    const int index_topk = static_cast<int>(indices.size(2));
    const int num_splits = (num_splits_override > 0)
                               ? std::min(64, static_cast<int>(num_splits_override))
                               : sparse_mqa_sm120::choose_num_splits(rows, index_topk);

    const bool has_tlen = topk_length.has_value();
    const int32_t* tlen_ptr = has_tlen ? topk_length->data_ptr<int32_t>() : nullptr;
    const bool l2_stream = sparse_mqa_sm120::sm120_l2_stream_for_rows(rows);

    float* m_ptr = nullptr;
    float* l_ptr = nullptr;
    float* acc_ptr = nullptr;
    if (num_splits > 1) {
        const int64_t need = static_cast<int64_t>(rows) * heads_q * num_splits;
        sparse_mqa_sm120::ensure_ws(q, need);
        m_ptr   = sparse_mqa_sm120::g_ws.m.data_ptr<float>();
        l_ptr   = sparse_mqa_sm120::g_ws.l.data_ptr<float>();
        acc_ptr = sparse_mqa_sm120::g_ws.acc.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    sparse_mqa_sm120::ScopedL2PersistWindow l2_win(
        stream, q.get_device(), q.data_ptr(),
        static_cast<size_t>(q.numel()) * sizeof(__nv_bfloat16),
        sparse_mqa_sm120::sm120_l2_persist_enabled());

    const dim3 block(128);
    const dim3 grid = (num_splits == 1) ? dim3(rows, 1, 1) : dim3(rows, num_splits, 1);

    auto launch_one = [&](auto n_slice_tag, auto split_tag, auto tlen_tag, auto l2_tag) {
        constexpr int NS = decltype(n_slice_tag)::value;
        constexpr int SM = decltype(split_tag)::value;
        constexpr bool HT = decltype(tlen_tag)::value;
        constexpr bool L2S = decltype(l2_tag)::value;
        constexpr size_t kSmem = sparse_mqa_sm120::SmemLayout<NS>::TOTAL;
        auto fn = sparse_mqa_sm120::sparse_mqa_sm120_nvfp4_kernel<NS, SM, HT, L2S>;
        sparse_mqa_sm120::launch_pdl(
            stream, grid, block, kSmem, pdl, fn,
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            kv_rows.data_ptr<uint8_t>(),
            indices.data_ptr<int32_t>(),
            tlen_ptr,
            m_ptr, l_ptr, acc_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            static_cast<float>(scale),
            static_cast<int64_t>(kv_rows.size(0)),
            static_cast<int64_t>(q.stride(0)),
            static_cast<int64_t>(q.stride(1)),
            static_cast<int64_t>(kv_rows.stride(0)),
            static_cast<int64_t>(indices.stride(0)),
            static_cast<int64_t>(out.stride(0)),
            static_cast<int64_t>(out.stride(1)),
            index_topk,
            num_splits,
            heads_q);
    };

    auto dispatch_l2 = [&](auto n_slice_tag, auto split_tag, auto tlen_tag) {
        if (l2_stream) {
            launch_one(n_slice_tag, split_tag, tlen_tag, std::true_type{});
        } else {
            launch_one(n_slice_tag, split_tag, tlen_tag, std::false_type{});
        }
    };
    auto dispatch_tlen = [&](auto n_slice_tag, auto split_tag) {
        if (has_tlen) {
            dispatch_l2(n_slice_tag, split_tag, std::true_type{});
        } else {
            dispatch_l2(n_slice_tag, split_tag, std::false_type{});
        }
    };
    auto dispatch_ss = [&](auto n_slice_tag) {
        if (num_splits == 1) {
            dispatch_tlen(n_slice_tag, std::integral_constant<int, 0>{});
        } else {
            dispatch_tlen(n_slice_tag, std::integral_constant<int, 1>{});
        }
    };
    if (heads_q <= 8) {
        dispatch_ss(std::integral_constant<int, 1>{});
    } else {
        dispatch_ss(std::integral_constant<int, 2>{});
    }

    if (num_splits > 1) {
        sparse_mqa_sm120::launch_pdl(
            stream, dim3(rows * heads_q), block, 0, pdl,
            sparse_mqa_sm120::sparse_mqa_sm120_nvfp4_merge_kernel,
            m_ptr, l_ptr, acc_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            static_cast<int64_t>(out.stride(0)),
            static_cast<int64_t>(out.stride(1)),
            heads_q,
            num_splits);
    }

    return out;
}

// ===========================================================================
// Native SM120 AOT PTX FP8-KV Sparse-MQA Reader & Packer (528 B/slot layout)
// ===========================================================================
// Exact SGLang SparseMqaTokenToKVPool FP8 (`fp8_ds_mla`) row layout (528 B = 33 * 16 B):
//   [0..127]   K0 E4M3FN (dims 0..127)
//   [128..255] K1 E4M3FN (dims 128..255)
//   [256..383] V0 E4M3FN (dims 0..127)
//   [384..511] V1 E4M3FN (dims 128..255)
//   [512..527] 4x FP32 exact power-of-2 scales [sk0, sk1, sv0, sv1]

namespace sparse_mqa_sm120 {

constexpr int kFp8Half       = 256;   // 256B K or 256B V E4M3FN
constexpr int kFp8Row        = 528;   // 256B K + 256B V + 16B scales (33 * 16B)
constexpr int kFp8SmemStride = 272;   // 256 + 16B pad (17 * 16B -> 0 bank conflicts on ldmatrix)
constexpr int kVT_FP8        = 16;    // 16 KV tokens/stage -> <= 18.5 KB SMEM -> 4 CTAs/SM!

__device__ __forceinline__ int sp_row16(int kv) {
    return ((kv & 1) << 3) | (kv >> 1);
}

// Bank-conflict-free float4 index for 4-warp s_partial reduction (kVT_FP8 = 16).
__device__ __forceinline__ int sp_vec_idx16(int hs, int sr, int h) {
    const int grp = (sr & ~3) + (h >> 1);
    const int sub = (((sr & 3) << 1) | (h & 1)) ^ ((sr >> 3) & 1);
    return (hs * 16 + grp) * 8 + sub;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
#else
    (void)lo; (void)hi;
    out = 0u;
#endif
    return out;
}

__device__ __forceinline__ void st_global_cs_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

__device__ __forceinline__ void st_global_cs_u32(void* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.u32 [%0], %1;"
                 :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void nvfp4_cvt_scale_e4m3(float raw_sc, uint8_t& sc_u8, float& sc_f32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t fp8x2;
    uint32_t h2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(fp8x2) : "f"(0.0f), "f"(raw_sc));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
    sc_u8 = static_cast<uint8_t>(fp8x2 & 0xFFu);
    __half2 hh;
    memcpy(&hh, &h2, sizeof(hh));
    sc_f32 = __half22float2(hh).x;
#else
    (void)raw_sc;
    sc_u8 = 0u;
    sc_f32 = 0.0f;
#endif
}

__device__ __forceinline__ uint32_t nvfp4_pack_f32x8_e2m1(const float v[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t val;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(val)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    // Canonicalize -0.0 nibble (0x8) -> +0.0 (0x0) with zero cross-nibble carry for bit-exact parity.
    const uint32_t keep_mask =
        (((val & 0x77777777u) + 0x77777777u) & 0x88888888u) | 0x77777777u;
    return val & keep_mask;
#else
    uint32_t out = 0u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float xe = v[2 * p];
        const float xo = v[2 * p + 1];
        const float ae = fabsf(xe);
        const float ao = fabsf(xo);
        uint32_t ce = (ae > 0.25f) + (ae >= 0.75f) + (ae > 1.25f) + (ae >= 1.75f) +
                      (ae > 2.5f) + (ae >= 3.5f) + (ae > 5.0f);
        if (xe < 0.0f && ce != 0u) ce |= 8u;
        uint32_t co = (ao > 0.25f) + (ao >= 0.75f) + (ao > 1.25f) + (ao >= 1.75f) +
                      (ao > 2.5f) + (ao >= 3.5f) + (ao > 5.0f);
        if (xo < 0.0f && co != 0u) co |= 8u;
        out |= (ce | (co << 4)) << (8 * p);
    }
    return out;
#endif
}

template <int N_SLICE>
struct Fp8SmemLayout {
    static constexpr int RAW_K_BYTES  = kVT_FP8 * kFp8SmemStride;                 // 4,352 B (1-buf: loads during Softmax+PV)
    static constexpr int RAW_V_BYTES  = 2 * kVT_FP8 * kFp8SmemStride;             // 8,704 B (2-buf: 100% full-tile overlap)
    static constexpr int RAW_SC_BYTES = 2 * kVT_FP8 * 16;                         //   512 B (2-buf: 4x FP32 scales per token)
    static constexpr int SP_BYTES     = 4 * N_SLICE * kVT_FP8 * 8 * sizeof(float);// 2,048 or 4,096 B
    static constexpr int SLOT_BYTES   = kSlotRing * kVT_FP8 * sizeof(int64_t);    //   256 B
    static constexpr int P_BYTES      = (N_SLICE == 2) ? (N_SLICE * 32 * sizeof(uint2)) : 0;  // 512 B
    static constexpr int ALPHA_BYTES  = (N_SLICE == 2) ? (16 * sizeof(float)) : 0;            //  64 B
    static constexpr int META_BYTES   = 16;

    static constexpr int OFF_RAW_K  = 0;
    static constexpr int OFF_RAW_V  = OFF_RAW_K + RAW_K_BYTES;
    static constexpr int OFF_RAW_SC = OFF_RAW_V + RAW_V_BYTES;
    static constexpr int OFF_SP     = OFF_RAW_SC + RAW_SC_BYTES;
    static constexpr int OFF_SLOT   = OFF_SP + SP_BYTES;
    static constexpr int OFF_P      = OFF_SLOT + SLOT_BYTES;
    static constexpr int OFF_ALPHA  = OFF_P + P_BYTES;
    static constexpr int OFF_META   = OFF_ALPHA + ALPHA_BYTES;
    static constexpr int TOTAL      = OFF_META + META_BYTES;
    // N_SLICE=1: 15,888 B (15.5 KB -> 4 CTAs/SM)
    // N_SLICE=2: 18,512 B (18.1 KB -> 4 CTAs/SM)
    static_assert(TOTAL >= (N_SLICE * 8 * 264 + N_SLICE * 16) * static_cast<int>(sizeof(float)),
                  "Epilogue o_smem + ml_smem must fit in Fp8SmemLayout::TOTAL");
    static_assert(TOTAL <= 20480, "Fp8SmemLayout::TOTAL must stay <= 20 KB for 4 CTAs/SM on SM120");
};

template <int N_SLICE, int SPLIT_MODE, bool HAS_TOPK_LEN, bool L2_STREAM>
__global__ void __launch_bounds__(128, 4)
sparse_mqa_sm120_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ kv_rows,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_length,
    float* __restrict__ m_out,
    float* __restrict__ l_out,
    float* __restrict__ acc_out,
    __nv_bfloat16* __restrict__ out_ptr,
    float scale,
    int64_t num_slots,
    int64_t q_stride_row,
    int64_t q_stride_head,
    int64_t kv_stride_slot,
    int64_t idx_stride_row,
    int64_t out_stride_row,
    int64_t out_stride_head,
    int index_topk,
    int num_splits,
    int heads_q) {
    constexpr bool SINGLE_SPLIT = (SPLIT_MODE == 0);
    const int row   = blockIdx.x;
    const int split = SINGLE_SPLIT ? 0 : blockIdx.y;

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;   // 0..3 (64 dims/warp, scale block = w >> 1)
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    pdl_wait();

    using Layout = Fp8SmemLayout<N_SLICE>;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* raw_k    = smem + Layout::OFF_RAW_K;
    uint8_t* raw_v    = smem + Layout::OFF_RAW_V;
    float* raw_sc     = reinterpret_cast<float*>(smem + Layout::OFF_RAW_SC);
    float* s_partial  = reinterpret_cast<float*>(smem + Layout::OFF_SP);
    int64_t* s_slot   = reinterpret_cast<int64_t*>(smem + Layout::OFF_SLOT);
    uint2* s_p_u2     = reinterpret_cast<uint2*>(smem + Layout::OFF_P);
    float* s_alpha    = reinterpret_cast<float*>(smem + Layout::OFF_ALPHA);
    uint32_t* s_valid = reinterpret_cast<uint32_t*>(smem + Layout::OFF_META);

    const uint64_t l2_ef_pol = l2_evict_first_policy();

    // 1. Load Q into registers matching ldmatrix_x4 FP8 K-order:
    //    kb in 0..3 -> w*64 + kb*16 + 4*t + {0,1,2,3} (contiguous 4 BF16 = 8B per kb).
    uint32_t q_reg[N_SLICE][4][2];
    const __nv_bfloat16* q_row_base = q_ptr + static_cast<int64_t>(row) * q_stride_row;
    const bool q_aligned8 =
        ((reinterpret_cast<uintptr_t>(q_row_base) & 7u) == 0u) && ((q_stride_head & 3) == 0);
#pragma unroll
    for (int hs = 0; hs < N_SLICE; ++hs) {
        const int h_local = hs * 8 + g;
        if (h_local < heads_q) {
            const __nv_bfloat16* qh = q_row_base + static_cast<int64_t>(h_local) * q_stride_head + w * 64 + 4 * t;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint2 q2;
                if (q_aligned8) {
                    q2 = ld_global_na_efl2_u2(qh + kb * 16, l2_ef_pol);
                } else {
                    q2.x = ld_global_na_efl2_u32(qh + kb * 16, l2_ef_pol);
                    q2.y = ld_global_na_efl2_u32(qh + kb * 16 + 2, l2_ef_pol);
                }
                q_reg[hs][kb][0] = bf16x2_u32_to_f16x2(q2.x);
                q_reg[hs][kb][1] = bf16x2_u32_to_f16x2(q2.y);
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                q_reg[hs][kb][0] = 0u;
                q_reg[hs][kb][1] = 0u;
            }
        }
    }

    int eff_topk = index_topk;
    if constexpr (HAS_TOPK_LEN) {
        eff_topk = min(max(__ldg(topk_length + row), 0), index_topk);
    }

    const int32_t* idx_row = indices + static_cast<int64_t>(row) * idx_stride_row;
    const float eff_scale_log2 = scale * kLog2e;

    int split_start, split_end;
    if constexpr (SINGLE_SPLIT) {
        split_start = 0;
        split_end = eff_topk;
    } else {
        const int split_topk = (eff_topk + num_splits - 1) / num_splits;
        split_start = split * split_topk;
        split_end = min(split_start + split_topk, eff_topk);
    }
    const int n_keys  = max(0, split_end - split_start);
    const int n_tiles = (n_keys + kVT_FP8 - 1) / kVT_FP8;

    float acc[4][N_SLICE][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            acc[kb][hs][0] = acc[kb][hs][1] = acc[kb][hs][2] = acc[kb][hs][3] = 0.f;
        }
    }
    float m_cur[N_SLICE == 2 ? 1 : N_SLICE];
    float l_cur[N_SLICE == 2 ? 1 : N_SLICE];
#pragma unroll
    for (int hs = 0; hs < (N_SLICE == 2 ? 1 : N_SLICE); ++hs) {
        m_cur[hs] = -INFINITY;
        l_cur[hs] = 0.f;
    }

    // Half-row staging (256B K or 256B V per token, 16 tokens -> 256 x 16B = 128 threads x 2 iters)
    // plus 16 threads (tid < 16) -> 16 tokens x 16B scales (staged alongside V into double-buffered raw_sc).
    const int cp_kv_row0  = tid >> 4;          // 0..7
    const int cp_col16    = tid & 15;          // 0..15
    const int cp_code_off = cp_col16 * 16;     // 0..240
    uint8_t* k_code_dst0  = raw_k + cp_kv_row0 * kFp8SmemStride + cp_code_off;
    uint8_t* v_code_dst0  = raw_v + cp_kv_row0 * kFp8SmemStride + cp_code_off;
    uint8_t* sc_dst0      = (tid < kVT_FP8)
                                ? (reinterpret_cast<uint8_t*>(raw_sc) + tid * 16)
                                : nullptr;

    const int tile_rot = (SINGLE_SPLIT && n_tiles > 1) ? (row % n_tiles) : 0;

    auto prefetch_tile_slot = [&](int it) -> int32_t {
        if (tid < kVT_FP8) {
            int it_eff = it + tile_rot;
            if (it_eff >= n_tiles) it_eff -= n_tiles;
            const int e = split_start + it_eff * kVT_FP8 + tid;
            return (e < split_end) ? ld_global_na_efl2_i32(idx_row + e, l2_ef_pol) : -1;
        }
        return -1;
    };

    auto commit_tile_slot = [&](int32_t slot32, int rslot) {
        if (tid < 32) {
            const bool valid = (tid < kVT_FP8) && (slot32 >= 0 && static_cast<int64_t>(slot32) < num_slots);
            const uint32_t mask = __ballot_sync(0xffffffffu, valid);
            if (tid < kVT_FP8) {
                s_slot[rslot * kVT_FP8 + tid] = valid ? (static_cast<int64_t>(slot32) * kv_stride_slot) : 0LL;
            }
            if (tid == 0) {
                s_valid[rslot] = mask;
            }
        }
    };

    auto resolve_tile = [&](int it, int rslot) {
        commit_tile_slot(prefetch_tile_slot(it), rslot);
    };

    auto stage_k = [&](int rslot) {
        const uint32_t vmask = s_valid[rslot];
        if (vmask != 0u) {
            const int64_t* sl = s_slot + rslot * kVT_FP8;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int kv_row = cp_kv_row0 + c * 8;
                const int sz     = ((vmask >> kv_row) & 1u) ? 16 : 0;
                cp_async16_pred_kv<L2_STREAM>(
                    k_code_dst0 + c * 8 * kFp8SmemStride,
                    kv_rows + sl[kv_row] + cp_code_off,
                    sz, l2_ef_pol);
            }
        }
        cp_async_commit();
    };

    auto stage_v_and_sc = [&](int vbuf, int rslot) {
        const uint32_t vmask = s_valid[rslot];
        if (vmask != 0u) {
            const int64_t* sl = s_slot + rslot * kVT_FP8;
            const int voff = vbuf * kVT_FP8 * kFp8SmemStride;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int kv_row = cp_kv_row0 + c * 8;
                const int sz     = ((vmask >> kv_row) & 1u) ? 16 : 0;
                cp_async16_pred_kv<L2_STREAM>(
                    v_code_dst0 + voff + c * 8 * kFp8SmemStride,
                    kv_rows + sl[kv_row] + kFp8Half + cp_code_off,
                    sz, l2_ef_pol);
            }
            if (tid < kVT_FP8) {
                const int sz = ((vmask >> tid) & 1u) ? 16 : 0;
                cp_async16_pred_kv<L2_STREAM>(
                    sc_dst0 + vbuf * kVT_FP8 * 16,
                    kv_rows + sl[tid] + 512,
                    sz, l2_ef_pol);
            }
        }
        cp_async_commit();
    };

    const uint32_t ldm_k_base = smem_u32(raw_k + (lane & 15) * kFp8SmemStride + w * 64 + (lane >> 4) * 16);
    const uint32_t ldm_v_base = smem_u32(raw_v + (lane & 15) * kFp8SmemStride + w * 64 + (lane >> 4) * 16);
    const int k_sc_idx = w >> 1;      // 0 for w=0,1 (dims 0..127), 1 for w=2,3 (dims 128..255)
    const int v_sc_idx = 2 + (w >> 1);

    bool any_valid = false;
    if (n_tiles > 0) {
        resolve_tile(0, 0);
        __syncthreads();
        stage_k(0);
        stage_v_and_sc(0, 0);
        if (n_tiles > 1) {
            resolve_tile(1, 1);
        }
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int cur  = it & 1;
        const int nxt  = cur ^ 1;
        const int rs_c = cur;
        const int rs_n = nxt;

        cp_async_wait<0>();
        __syncthreads();

        const uint32_t vmask = s_valid[rs_c];

        // Start V[it+1] + scales[it+1] into nxt buffer immediately -> 100% overlapped with QK^T+Softmax+PV!
        if (it + 1 < n_tiles) {
            stage_v_and_sc(nxt, rs_n);
        }

        const float* sc_cur = raw_sc + cur * kVT_FP8 * 4;

        // 2. QK^T: 2x ldmatrix.x4 + cvt.rn.f16x2.e4m3x2 + mma.m16n8k16, then 1 FP32 scale multiply!
        if (vmask != 0u) {
            any_valid = true;

            float s_acc[N_SLICE][4];
#pragma unroll
            for (int hs = 0; hs < N_SLICE; ++hs) {
                s_acc[hs][0] = s_acc[hs][1] = s_acc[hs][2] = s_acc[hs][3] = 0.f;
            }

#pragma unroll
            for (int d32 = 0; d32 < 2; ++d32) {
                uint32_t k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3, ldm_k_base + static_cast<uint32_t>(d32 * 32));
                {
                    const uint32_t af0[4] = {
                        e4m3x2_to_f16x2(static_cast<uint16_t>(k0)),
                        e4m3x2_to_f16x2(static_cast<uint16_t>(k1)),
                        e4m3x2_to_f16x2(static_cast<uint16_t>(k0 >> 16)),
                        e4m3x2_to_f16x2(static_cast<uint16_t>(k1 >> 16)),
                    };
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(af0, q_reg[hs][d32 * 2 + 0][0], q_reg[hs][d32 * 2 + 0][1], s_acc[hs]);
                    }
                }
                {
                    const uint32_t af1[4] = {
                        e4m3x2_to_f16x2(static_cast<uint16_t>(k2)),
                        e4m3x2_to_f16x2(static_cast<uint16_t>(k3)),
                        e4m3x2_to_f16x2(static_cast<uint16_t>(k2 >> 16)),
                        e4m3x2_to_f16x2(static_cast<uint16_t>(k3 >> 16)),
                    };
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(af1, q_reg[hs][d32 * 2 + 1][0], q_reg[hs][d32 * 2 + 1][1], s_acc[hs]);
                    }
                }
            }

            // Apply per-128-dim block FP32 K-scale AFTER MMA (0 FP16 range loss, 0 inner-loop HMUL2!)
            const float skU = sc_cur[g * 4 + k_sc_idx];
            const float skL = sc_cur[(g + 8) * 4 + k_sc_idx];
            const int rU = sp_row16(g);
            const int rL = sp_row16(g + 8);
#pragma unroll
            for (int hs = 0; hs < N_SLICE; ++hs) {
                s_partial[sp_vec_idx16(hs, rU, 2 * t) * 4 + w]     = s_acc[hs][0] * skU;
                s_partial[sp_vec_idx16(hs, rU, 2 * t + 1) * 4 + w] = s_acc[hs][1] * skU;
                s_partial[sp_vec_idx16(hs, rL, 2 * t) * 4 + w]     = s_acc[hs][2] * skL;
                s_partial[sp_vec_idx16(hs, rL, 2 * t + 1) * 4 + w] = s_acc[hs][3] * skL;
            }
        }

        // Wait for s_partial writes AND release raw_k for K[it+1]!
        __syncthreads();

        if (it + 1 < n_tiles) {
            stage_k(rs_n);
        }
        int32_t pref_slot32 = -1;
        if (it + 2 < n_tiles) {
            pref_slot32 = prefetch_tile_slot(it + 2);
        }

        if (vmask == 0u) {
            if (it + 2 < n_tiles) {
                commit_tile_slot(pref_slot32, rs_c);
            }
            continue;
        }

        // 3. Cross-warp dot reduction (LDS.128) + online softmax + pack P
        uint2 pb_local = make_uint2(0u, 0u);
        const float4* sp_v4 = reinterpret_cast<const float4*>(s_partial);

        if constexpr (N_SLICE == 2) {
            // 4-warp parallel softmax: 8 lanes per head x 2 KV tokens per lane = 16 KV tokens.
            const int hs_w    = w >> 1;                         // 0..1
            const int h_local = ((w & 1) << 2) + (lane >> 3);   // 0..7 within hs_w
            const int half_w  = (lane >> 2) & 1;                // 0: kv 0..7, 1: kv 8..15
            const int t_w     = lane & 3;                       // 0..3
            const int kv0     = half_w * 8 + 2 * t_w;
            const int kv1     = kv0 + 1;
            const int sr0     = sp_row16(kv0);
            const int sr1     = sp_row16(kv1);

            const float4 v4_0 = sp_v4[sp_vec_idx16(hs_w, sr0, h_local)];
            const float4 v4_1 = sp_v4[sp_vec_idx16(hs_w, sr1, h_local)];
            const float sum0  = (v4_0.x + v4_0.y) + (v4_0.z + v4_0.w);
            const float sum1  = (v4_1.x + v4_1.y) + (v4_1.z + v4_1.w);
            const float sc0   = ((vmask >> kv0) & 1u) ? (sum0 * eff_scale_log2) : -INFINITY;
            const float sc1   = ((vmask >> kv1) & 1u) ? (sum1 * eff_scale_log2) : -INFINITY;

            float mx = fmaxf(sc0, sc1);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));

            const float m_new  = fmaxf(m_cur[0], mx);
            const float m_safe = (m_new > -1.0e30f) ? m_new : 0.f;
            const float alpha  = (m_cur[0] == m_new)
                                     ? 1.0f
                                     : ((m_cur[0] > -1.0e30f) ? fast_exp2(m_cur[0] - m_safe) : 0.f);

            const float pv0 = fast_exp2(sc0 - m_safe);
            const float pv1 = fast_exp2(sc1 - m_safe);
            float ps = pv0 + pv1;
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            ps += __shfl_xor_sync(0xffffffffu, ps, 4);

            l_cur[0] = fmaf(l_cur[0], alpha, ps);
            m_cur[0] = m_new;

            const uint32_t p_pair = pack_f16(pv0, pv1);
            const uint32_t p_hi   = __shfl_xor_sync(0xffffffffu, p_pair, 4);
            if (half_w == 0) {
                s_p_u2[hs_w * 32 + h_local * 4 + t_w] = make_uint2(p_pair, p_hi);
            }
            if ((lane & 7) == 0) {
                s_alpha[hs_w * 8 + h_local] = alpha;
            }
            __syncthreads();

#pragma unroll
            for (int hs = 0; hs < 2; ++hs) {
                const float2 a2 = *reinterpret_cast<const float2*>(&s_alpha[hs * 8 + 2 * t]);
                const float alpha_even = a2.x;
                const float alpha_odd  = a2.y;
                if (__any_sync(0xffffffffu, (alpha_even != 1.0f) | (alpha_odd != 1.0f))) {
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        acc[kb][hs][0] *= alpha_even;
                        acc[kb][hs][2] *= alpha_even;
                        acc[kb][hs][1] *= alpha_odd;
                        acc[kb][hs][3] *= alpha_odd;
                    }
                }
            }
        } else {
            const int kv_idx[4] = {2 * t, 2 * t + 1, 8 + 2 * t, 8 + 2 * t + 1};
            const int sr_idx[4] = {t, 8 + t, 4 + t, 12 + t};
            float sc[4];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v4 = sp_v4[sp_vec_idx16(0, sr_idx[i], g)];
                const float sum = (v4.x + v4.y) + (v4.z + v4.w);
                const float val = ((vmask >> kv_idx[i]) & 1u) ? (sum * eff_scale_log2) : -INFINITY;
                sc[i] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

            const float m_new  = fmaxf(m_cur[0], mx);
            const float m_safe = (m_new > -1.0e30f) ? m_new : 0.f;
            const float alpha  = (m_cur[0] == m_new)
                                     ? 1.0f
                                     : ((m_cur[0] > -1.0e30f) ? fast_exp2(m_cur[0] - m_safe) : 0.f);

            float pv[4];
            float ps = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pv[i] = fast_exp2(sc[i] - m_safe);
                ps += pv[i];
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);

            l_cur[0] = fmaf(l_cur[0], alpha, ps);
            m_cur[0] = m_new;

            pb_local = make_uint2(pack_f16(pv[0], pv[1]), pack_f16(pv[2], pv[3]));

            if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                const float alpha_even = __shfl_sync(0xffffffffu, alpha, (2 * t) * 4);
                const float alpha_odd  = __shfl_sync(0xffffffffu, alpha, (2 * t + 1) * 4);
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    acc[kb][0][0] *= alpha_even;
                    acc[kb][0][2] *= alpha_even;
                    acc[kb][0][1] *= alpha_odd;
                    acc[kb][0][3] *= alpha_odd;
                }
            }
        }

        // 4. PV: 2x ldmatrix.x4.trans + PRMT(even/odd) + cvt.rn.f16x2.e4m3x2 + hmul2(sv) + mma!
        uint2 pb_tile[N_SLICE];
        if constexpr (N_SLICE == 2) {
            pb_tile[0] = s_p_u2[0 * 32 + lane];
            pb_tile[1] = s_p_u2[1 * 32 + lane];
        } else {
            pb_tile[0] = pb_local;
        }

        // Exact power-of-2 FP32 sv[kv] is 100% lossless in FP16 down to 2^-24 (floor is 2^-22).
        const uint32_t sc01 = pack_f16(sc_cur[(2 * t) * 4 + v_sc_idx],
                                       sc_cur[(2 * t + 1) * 4 + v_sc_idx]);
        const uint32_t sc23 = pack_f16(sc_cur[(8 + 2 * t) * 4 + v_sc_idx],
                                       sc_cur[(8 + 2 * t + 1) * 4 + v_sc_idx]);
        const uint32_t ldm_v_cur = ldm_v_base + static_cast<uint32_t>(cur * kVT_FP8 * kFp8SmemStride);

#pragma unroll
        for (int d32 = 0; d32 < 2; ++d32) {
            uint32_t vr0, vr1, vr2, vr3;
            ldmatrix_x4_trans(vr0, vr1, vr2, vr3, ldm_v_cur + static_cast<uint32_t>(d32 * 32));
            {
                const uint32_t ev = __byte_perm(vr0, vr1, 0x6420u);
                const uint32_t od = __byte_perm(vr0, vr1, 0x7531u);
                uint32_t vf[4];
                vf[0] = hmul2_u32(e4m3x2_to_f16x2(static_cast<uint16_t>(ev)), sc01);
                vf[1] = hmul2_u32(e4m3x2_to_f16x2(static_cast<uint16_t>(od)), sc01);
                vf[2] = hmul2_u32(e4m3x2_to_f16x2(static_cast<uint16_t>(ev >> 16)), sc23);
                vf[3] = hmul2_u32(e4m3x2_to_f16x2(static_cast<uint16_t>(od >> 16)), sc23);
#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(vf, pb_tile[hs].x, pb_tile[hs].y, acc[d32 * 2 + 0][hs]);
                }
            }
            {
                const uint32_t ev = __byte_perm(vr2, vr3, 0x6420u);
                const uint32_t od = __byte_perm(vr2, vr3, 0x7531u);
                uint32_t vf[4];
                vf[0] = hmul2_u32(e4m3x2_to_f16x2(static_cast<uint16_t>(ev)), sc01);
                vf[1] = hmul2_u32(e4m3x2_to_f16x2(static_cast<uint16_t>(od)), sc01);
                vf[2] = hmul2_u32(e4m3x2_to_f16x2(static_cast<uint16_t>(ev >> 16)), sc23);
                vf[3] = hmul2_u32(e4m3x2_to_f16x2(static_cast<uint16_t>(od >> 16)), sc23);
#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(vf, pb_tile[hs].x, pb_tile[hs].y, acc[d32 * 2 + 1][hs]);
                }
            }
        }

        if (it + 2 < n_tiles) {
            commit_tile_slot(pref_slot32, rs_c);
        }
    }

    pdl_trigger();
    __syncthreads();
    constexpr int kOStride = 264;
    float* o_smem  = reinterpret_cast<float*>(smem);
    float* ml_smem = o_smem + (N_SLICE * 8) * kOStride;

    if constexpr (N_SLICE == 2) {
        if ((lane & 7) == 0) {
            const int hl = w * 4 + (lane >> 3);
            if (hl < heads_q) {
                ml_smem[2 * hl]     = m_cur[0];
                ml_smem[2 * hl + 1] = l_cur[0];
            }
        }
    } else {
        if (w == 0 && t == 0) {
            if (g < heads_q) {
                ml_smem[2 * g]     = m_cur[0];
                ml_smem[2 * g + 1] = l_cur[0];
            }
        }
    }
    if (any_valid) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int h0 = hs * 8 + 2 * t;
            const int h1 = h0 + 1;
            const bool ok0 = (h0 < heads_q);
            const bool ok1 = (h1 < heads_q);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int d0 = w * 64 + kb * 16 + 2 * g;
                if (ok0) {
                    *reinterpret_cast<float2*>(o_smem + h0 * kOStride + d0) =
                        make_float2(acc[kb][hs][0], acc[kb][hs][2]);
                }
                if (ok1) {
                    *reinterpret_cast<float2*>(o_smem + h1 * kOStride + d0) =
                        make_float2(acc[kb][hs][1], acc[kb][hs][3]);
                }
            }
        }
    }
    __syncthreads();

    if constexpr (SPLIT_MODE == 0) {
        __nv_bfloat16* out_row_base = out_ptr + static_cast<int64_t>(row) * out_stride_row;
        for (int hl = 0; hl < heads_q; ++hl) {
            const float l_tot = ml_smem[2 * hl + 1];
            const float inv_l = (any_valid && l_tot > 0.f) ? fast_rcp(l_tot) : 0.f;
            const float2 ov = any_valid ? *reinterpret_cast<const float2*>(o_smem + hl * kOStride + 2 * tid)
                                        : make_float2(0.f, 0.f);
            st_global_na_efl2_u32(
                out_row_base + static_cast<int64_t>(hl) * out_stride_head + 2 * tid,
                pack_bf16(ov.x * inv_l, ov.y * inv_l),
                l2_ef_pol);
        }
    } else {
        if (tid < heads_q) {
            const int64_t base = (static_cast<int64_t>(row) * heads_q + tid) * num_splits + split;
            m_out[base] = ml_smem[2 * tid];
            l_out[base] = ml_smem[2 * tid + 1];
        }
        if (any_valid) {
            for (int hl = 0; hl < heads_q; ++hl) {
                const int64_t base = (static_cast<int64_t>(row) * heads_q + hl) * num_splits + split;
                *reinterpret_cast<float2*>(acc_out + base * kHD + 2 * tid) =
                    *reinterpret_cast<const float2*>(o_smem + hl * kOStride + 2 * tid);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Native SM120 AOT PTX FP8-KV Sparse-MQA Packer (`qf_pack_sparse_mqa_fp8_kv_sm120`)
// 4 tokens/CTA (1 warp/token = 4 groups x 8 lanes x 16 BF16 elems = 512 elems -> 528B row).
// Bit-exact / 0-ULP match vs upstream Triton `store_sparse_mqa_kv`.
// ---------------------------------------------------------------------------
template <typename LocT, bool kPdl>
__global__ void __launch_bounds__(128)
pack_sparse_mqa_fp8_kv_kernel(
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const LocT* __restrict__ loc_ptr,
    uint8_t* __restrict__ rows_ptr,
    int64_t k_stride,
    int64_t v_stride,
    int64_t row_stride,
    int64_t n_tok,
    bool early_pdl_trigger) {
    constexpr int kWarpsPerCta = 4;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = lane >> 3;   // 0: K[0..127], 1: K[128..255], 2: V[0..127], 3: V[128..255]
    const int sub   = lane & 7;    // 0..7 (each lane owns 16 contiguous BF16 -> 16 E4M3 bytes)
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp;

    if constexpr (kPdl) {
        pdl_wait();
        if (early_pdl_trigger) pdl_trigger();
    }

    if (tok >= n_tok) {
        if constexpr (kPdl) {
            if (!early_pdl_trigger) pdl_trigger();
        }
        return;
    }

    const int64_t slot = static_cast<int64_t>(loc_ptr[tok]);
    if (slot < 0) {
        if constexpr (kPdl) {
            if (!early_pdl_trigger) pdl_trigger();
        }
        return;
    }

    const uint64_t l2_ef_pol = l2_evict_first_policy();
    const __nv_bfloat16* src =
        ((grp < 2) ? (k_ptr + tok * k_stride + grp * 128)
                   : (v_ptr + tok * v_stride + (grp - 2) * 128)) +
        sub * 16;

    const uint4 r0 = ld_global_na_efl2_u4(src, l2_ef_pol);
    const uint4 r1 = ld_global_na_efl2_u4(src + 8, l2_ef_pol);

    // Fast SM120 BF16x2 absmax across all 16 elements in this lane, then 8-lane group reduction.
    const uint32_t a0 = r0.x & 0x7fff7fffu;
    const uint32_t a1 = r0.y & 0x7fff7fffu;
    const uint32_t a2 = r0.z & 0x7fff7fffu;
    const uint32_t a3 = r0.w & 0x7fff7fffu;
    const uint32_t a4 = r1.x & 0x7fff7fffu;
    const uint32_t a5 = r1.y & 0x7fff7fffu;
    const uint32_t a6 = r1.z & 0x7fff7fffu;
    const uint32_t a7 = r1.w & 0x7fff7fffu;
    float amax;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t m01, m23, m45, m67, m03, m47, mall;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m01) : "r"(a0), "r"(a1));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m23) : "r"(a2), "r"(a3));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m45) : "r"(a4), "r"(a5));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m67) : "r"(a6), "r"(a7));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m03) : "r"(m01), "r"(m23));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m47) : "r"(m45), "r"(m67));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(mall) : "r"(m03), "r"(m47));
    const float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mall));
    amax = fmaxf(mf.x, mf.y);
#else
    auto bf2f = [](uint32_t u) -> float2 {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    };
    const float2 f0 = bf2f(a0), f1 = bf2f(a1), f2 = bf2f(a2), f3 = bf2f(a3);
    const float2 f4 = bf2f(a4), f5 = bf2f(a5), f6 = bf2f(a6), f7 = bf2f(a7);
    amax = fmaxf(
        fmaxf(fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
              fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))),
        fmaxf(fmaxf(fmaxf(f4.x, f4.y), fmaxf(f5.x, f5.y)),
              fmaxf(fmaxf(f6.x, f6.y), fmaxf(f7.x, f7.y))));
#endif
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    // Exact SGLang power-of-two scale (matches Triton `_quantize` bit-for-bit):
    //   raw = max(amax, 1e-4) / 448.0; bits = (u32(raw) + 0x007FFFFF) & 0x7F800000
    const float raw       = __fdiv_rn(fmaxf(amax, 1e-4f), 448.0f);
    const uint32_t bits   = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
    const float scale     = __uint_as_float(bits);
    const float inv_scale = __fdiv_rn(1.0f, scale);

    auto quant_bf16x2_pair = [&](uint32_t raw_lo, uint32_t raw_hi) -> uint32_t {
        const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo));
        const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi));
        const uint16_t p0 = f32x2_to_e4m3x2(d0.x * inv_scale, d0.y * inv_scale);
        const uint16_t p1 = f32x2_to_e4m3x2(d1.x * inv_scale, d1.y * inv_scale);
        return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    };

    const uint4 q_out = make_uint4(
        quant_bf16x2_pair(r0.x, r0.y),
        quant_bf16x2_pair(r0.z, r0.w),
        quant_bf16x2_pair(r1.x, r1.y),
        quant_bf16x2_pair(r1.z, r1.w));

    uint8_t* dst = rows_ptr + slot * row_stride;
    st_global_cs_u4(dst + grp * 128 + sub * 16, q_out);

    // Gather all 4 FP32 scales from lanes {0, 8, 16, 24} into lane 0 -> single 128-bit store!
    const uint32_t s0 = __float_as_uint(scale);
    const uint32_t s1 = __shfl_sync(0xffffffffu, s0, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, s0, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, s0, 24);
    if (lane == 0) {
        st_global_cs_u4(dst + 512, make_uint4(s0, s1, s2, s3));
    }

    if constexpr (kPdl) {
        if (!early_pdl_trigger) pdl_trigger();
    }
}

// ---------------------------------------------------------------------------
// Single-Launch SM120 AOT PTX Fused Sparse-MQA KV + Indexer K Cache Writer
// (`qf_pack_sparse_mqa_kv_and_index_sm120`)
//
// 1 CTA = 1 token = 2 independent warps (64 threads, ZERO SMEM, ZERO __syncthreads()):
//   - Warp 0 packs K/V [256] BF16 into Sparse-MQA KV row:
//       * kKvMode == 0: 288B NVFP4 (block-16 E2M1 + pure E4M3 scales)
//       * kKvMode == 1: 528B FP8   (block-128 E4M3FN + 4x FP32 power-of-2 scales)
//   - Warp 1 concurrently executes LayerNorm(128) + BF16 round + power-of-2 FP8 E4M3FN
//     quantization on index_k [128] and writes into the 64-slot DeepGEMM indexer page
//     [page * 8448 + offset * 128] (128B E4M3) + [page * 8448 + 8192 + offset * 4] (FP32 scale).
//
// Covers M = 1..128 (W1..W8 verify & decode) AND prefill M >= 129 in a SINGLE launch
// (-16 to -32 kernel launches/step across NemoChonk's 16 sparse layers, 0-KLD bit-exact!).
// ---------------------------------------------------------------------------
constexpr int kIndexHeadDim = 128;
constexpr int kIndexPage    = 64;
constexpr int kIndexPageStride = kIndexPage * (kIndexHeadDim + 4);  // 8,448 B

template <typename T>
struct TypeTag {
    using type = T;
};

template <int kKvMode, typename LocT, typename NormT, bool kHasBias, bool kPdl>
__global__ void __launch_bounds__(64)
pack_sparse_mqa_kv_and_index_kernel(
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const LocT* __restrict__ loc_ptr,
    uint8_t* __restrict__ rows_ptr,
    const __nv_bfloat16* __restrict__ ik_ptr,
    uint8_t* __restrict__ index_buf_ptr,
    const NormT* __restrict__ norm_w_ptr,
    const NormT* __restrict__ norm_b_ptr,
    float norm_eps,
    int64_t k_stride,
    int64_t v_stride,
    int64_t row_stride,
    int64_t ik_stride,
    int64_t n_tok,
    bool early_pdl_trigger) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0 = KV packer, 1 = Indexer K LayerNorm+Quant+Store
    const int lane = tid & 31;
    const int64_t tok = static_cast<int64_t>(blockIdx.x);

    if constexpr (kPdl) {
        pdl_wait();
        if (early_pdl_trigger) pdl_trigger();
    }

    if (tok >= n_tok) {
        if constexpr (kPdl) {
            if (!early_pdl_trigger) pdl_trigger();
        }
        return;
    }

    const int64_t slot = static_cast<int64_t>(loc_ptr[tok]);
    if (slot < 0) {
        if constexpr (kPdl) {
            if (!early_pdl_trigger) pdl_trigger();
        }
        return;
    }

    const uint64_t l2_ef_pol = l2_evict_first_policy();

    if (warp == 0) {
        if constexpr (kKvMode == 0) {
            // 288B NVFP4 KV row: lanes 0..15 own K[0..255], lanes 16..31 own V[0..255]
            const int is_v = lane >> 4;
            const int blk  = lane & 15;
            const __nv_bfloat16* src =
                (is_v ? (v_ptr + tok * v_stride) : (k_ptr + tok * k_stride)) + blk * 16;

            const uint4 r0 = ld_global_na_efl2_u4(src, l2_ef_pol);
            const uint4 r1 = ld_global_na_efl2_u4(src + 8, l2_ef_pol);

            const uint32_t a0 = r0.x & 0x7fff7fffu;
            const uint32_t a1 = r0.y & 0x7fff7fffu;
            const uint32_t a2 = r0.z & 0x7fff7fffu;
            const uint32_t a3 = r0.w & 0x7fff7fffu;
            const uint32_t a4 = r1.x & 0x7fff7fffu;
            const uint32_t a5 = r1.y & 0x7fff7fffu;
            const uint32_t a6 = r1.z & 0x7fff7fffu;
            const uint32_t a7 = r1.w & 0x7fff7fffu;
            float amax;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint32_t m01, m23, m45, m67, m03, m47, mall;
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m01) : "r"(a0), "r"(a1));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m23) : "r"(a2), "r"(a3));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m45) : "r"(a4), "r"(a5));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m67) : "r"(a6), "r"(a7));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m03) : "r"(m01), "r"(m23));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m47) : "r"(m45), "r"(m67));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(mall) : "r"(m03), "r"(m47));
            const float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mall));
            amax = fmaxf(mf.x, mf.y);
#else
            auto bf2f = [](uint32_t u) -> float2 {
                return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            };
            const float2 f0 = bf2f(a0), f1 = bf2f(a1), f2 = bf2f(a2), f3 = bf2f(a3);
            const float2 f4 = bf2f(a4), f5 = bf2f(a5), f6 = bf2f(a6), f7 = bf2f(a7);
            amax = fmaxf(
                fmaxf(fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                      fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))),
                fmaxf(fmaxf(fmaxf(f4.x, f4.y), fmaxf(f5.x, f5.y)),
                      fmaxf(fmaxf(f6.x, f6.y), fmaxf(f7.x, f7.y))));
#endif
            const float raw_sc = fminf(__fdiv_rn(amax, 6.0f), 448.0f);
            uint8_t sc_u8;
            float sc_f32;
            nvfp4_cvt_scale_e4m3(raw_sc, sc_u8, sc_f32);
            const float sc_inv = (sc_f32 > 0.0f) ? __fdiv_rn(1.0f, sc_f32) : 0.0f;

            float lo_v[8], hi_v[8];
            const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.x));
            const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.y));
            const float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.z));
            const float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.w));
            lo_v[0] = d0.x * sc_inv; lo_v[1] = d0.y * sc_inv;
            lo_v[2] = d1.x * sc_inv; lo_v[3] = d1.y * sc_inv;
            lo_v[4] = d2.x * sc_inv; lo_v[5] = d2.y * sc_inv;
            lo_v[6] = d3.x * sc_inv; lo_v[7] = d3.y * sc_inv;
            const uint32_t q_lo = nvfp4_pack_f32x8_e2m1(lo_v);

            const float2 d4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.x));
            const float2 d5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.y));
            const float2 d6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.z));
            const float2 d7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.w));
            hi_v[0] = d4.x * sc_inv; hi_v[1] = d4.y * sc_inv;
            hi_v[2] = d5.x * sc_inv; hi_v[3] = d5.y * sc_inv;
            hi_v[4] = d6.x * sc_inv; hi_v[5] = d6.y * sc_inv;
            hi_v[6] = d7.x * sc_inv; hi_v[7] = d7.y * sc_inv;
            const uint32_t q_hi = nvfp4_pack_f32x8_e2m1(hi_v);

            const uint32_t peer_lo = __shfl_xor_sync(0xffffffffu, q_lo, 1);
            const uint32_t peer_hi = __shfl_xor_sync(0xffffffffu, q_hi, 1);

            uint8_t* dst_half = rows_ptr + slot * row_stride + (is_v ? kHalfRow : 0);
            if ((blk & 1) == 0) {
                st_global_cs_u4(dst_half + blk * 8, make_uint4(q_lo, q_hi, peer_lo, peer_hi));
            }

            const uint32_t s0 = static_cast<uint32_t>(sc_u8);
            const uint32_t s1 = __shfl_down_sync(0xffffffffu, s0, 1);
            const uint32_t s2 = __shfl_down_sync(0xffffffffu, s0, 2);
            const uint32_t s3 = __shfl_down_sync(0xffffffffu, s0, 3);
            const uint32_t pack4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            const uint32_t sw1 = __shfl_down_sync(0xffffffffu, pack4, 4);
            const uint32_t sw2 = __shfl_down_sync(0xffffffffu, pack4, 8);
            const uint32_t sw3 = __shfl_down_sync(0xffffffffu, pack4, 12);
            if (blk == 0) {
                st_global_cs_u4(dst_half + 128, make_uint4(pack4, sw1, sw2, sw3));
            }
        } else {
            // 528B FP8 KV row: 4 groups x 8 lanes x 16 BF16 elems
            const int grp = lane >> 3;
            const int sub = lane & 7;
            const __nv_bfloat16* src =
                ((grp < 2) ? (k_ptr + tok * k_stride + grp * 128)
                           : (v_ptr + tok * v_stride + (grp - 2) * 128)) +
                sub * 16;

            const uint4 r0 = ld_global_na_efl2_u4(src, l2_ef_pol);
            const uint4 r1 = ld_global_na_efl2_u4(src + 8, l2_ef_pol);

            const uint32_t a0 = r0.x & 0x7fff7fffu;
            const uint32_t a1 = r0.y & 0x7fff7fffu;
            const uint32_t a2 = r0.z & 0x7fff7fffu;
            const uint32_t a3 = r0.w & 0x7fff7fffu;
            const uint32_t a4 = r1.x & 0x7fff7fffu;
            const uint32_t a5 = r1.y & 0x7fff7fffu;
            const uint32_t a6 = r1.z & 0x7fff7fffu;
            const uint32_t a7 = r1.w & 0x7fff7fffu;
            float amax;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint32_t m01, m23, m45, m67, m03, m47, mall;
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m01) : "r"(a0), "r"(a1));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m23) : "r"(a2), "r"(a3));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m45) : "r"(a4), "r"(a5));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m67) : "r"(a6), "r"(a7));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m03) : "r"(m01), "r"(m23));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(m47) : "r"(m45), "r"(m67));
            asm("max.bf16x2 %0, %1, %2;" : "=r"(mall) : "r"(m03), "r"(m47));
            const float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mall));
            amax = fmaxf(mf.x, mf.y);
#else
            auto bf2f = [](uint32_t u) -> float2 {
                return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            };
            const float2 f0 = bf2f(a0), f1 = bf2f(a1), f2 = bf2f(a2), f3 = bf2f(a3);
            const float2 f4 = bf2f(a4), f5 = bf2f(a5), f6 = bf2f(a6), f7 = bf2f(a7);
            amax = fmaxf(
                fmaxf(fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                      fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))),
                fmaxf(fmaxf(fmaxf(f4.x, f4.y), fmaxf(f5.x, f5.y)),
                      fmaxf(fmaxf(f6.x, f6.y), fmaxf(f7.x, f7.y))));
#endif
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

            const float raw       = __fdiv_rn(fmaxf(amax, 1e-4f), 448.0f);
            const uint32_t bits   = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
            const float scale     = __uint_as_float(bits);
            const float inv_scale = __fdiv_rn(1.0f, scale);

            auto quant_bf16x2_pair = [&](uint32_t raw_lo, uint32_t raw_hi) -> uint32_t {
                const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo));
                const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi));
                const uint16_t p0 = f32x2_to_e4m3x2(d0.x * inv_scale, d0.y * inv_scale);
                const uint16_t p1 = f32x2_to_e4m3x2(d1.x * inv_scale, d1.y * inv_scale);
                return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            };

            const uint4 q_out = make_uint4(
                quant_bf16x2_pair(r0.x, r0.y),
                quant_bf16x2_pair(r0.z, r0.w),
                quant_bf16x2_pair(r1.x, r1.y),
                quant_bf16x2_pair(r1.z, r1.w));

            uint8_t* dst = rows_ptr + slot * row_stride;
            st_global_cs_u4(dst + grp * 128 + sub * 16, q_out);

            const uint32_t s0 = __float_as_uint(scale);
            const uint32_t s1 = __shfl_sync(0xffffffffu, s0, 8);
            const uint32_t s2 = __shfl_sync(0xffffffffu, s0, 16);
            const uint32_t s3 = __shfl_sync(0xffffffffu, s0, 24);
            if (lane == 0) {
                st_global_cs_u4(dst + 512, make_uint4(s0, s1, s2, s3));
            }
        }
    } else {
        // Warp 1: Indexer K [128] BF16 -> LayerNorm(128) -> BF16 round -> FP8 E4M3FN + FP32 scale
        const uint2 raw = ld_global_na_efl2_u2(ik_ptr + tok * ik_stride + lane * 4, l2_ef_pol);
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float x0 = f01.x;
        float x1 = f01.y;
        float x2 = f23.x;
        float x3 = f23.y;

        float sum = (x0 + x1) + (x2 + x3);
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        const float mean = sum * (1.0f / 128.0f);

        x0 -= mean;
        x1 -= mean;
        x2 -= mean;
        x3 -= mean;

        float sq = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        const float rstd = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);

        float w0, w1, w2, w3;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if constexpr (std::is_same_v<NormT, float>) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(norm_w_ptr + lane * 4));
            w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            if constexpr (kHasBias) {
                const float4 bv = __ldg(reinterpret_cast<const float4*>(norm_b_ptr + lane * 4));
                b0 = bv.x; b1 = bv.y; b2 = bv.z; b3 = bv.w;
            }
        } else {
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(norm_w_ptr + lane * 4));
            const float2 wf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 wf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            w0 = wf01.x; w1 = wf01.y; w2 = wf23.x; w3 = wf23.y;
            if constexpr (kHasBias) {
                const uint2 bv = __ldg(reinterpret_cast<const uint2*>(norm_b_ptr + lane * 4));
                const float2 bf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                const float2 bf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                b0 = bf01.x; b1 = bf01.y; b2 = bf23.x; b3 = bf23.y;
            }
        }

        // Exact BF16 round-trip matching Triton `_fused_indexer_k_norm_quant_store`:
        //   x.to(K.dtype.element_ty).to(tl.float32)
        const uint32_t y01_bf = pack_bf16((x0 * rstd) * w0 + b0, (x1 * rstd) * w1 + b1);
        const uint32_t y23_bf = pack_bf16((x2 * rstd) * w2 + b2, (x3 * rstd) * w3 + b3);
        const float2 y01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y01_bf));
        const float2 y23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y23_bf));

        float amax = fmaxf(fmaxf(fabsf(y01.x), fabsf(y01.y)), fmaxf(fabsf(y23.x), fabsf(y23.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        const float raw_sc    = __fdiv_rn(fmaxf(amax, 1e-4f), 448.0f);
        const uint32_t bits   = (__float_as_uint(raw_sc) + 0x007FFFFFu) & 0x7F800000u;
        const float scale     = __uint_as_float(bits);
        const float inv_scale = __fdiv_rn(1.0f, scale);

        const uint16_t p0 = f32x2_to_e4m3x2(y01.x * inv_scale, y01.y * inv_scale);
        const uint16_t p1 = f32x2_to_e4m3x2(y23.x * inv_scale, y23.y * inv_scale);
        const uint32_t q4 = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);

        const int64_t page = slot >> 6;
        const int64_t off  = slot & 63;
        uint8_t* page_ptr = index_buf_ptr + page * static_cast<int64_t>(kIndexPageStride);
        st_global_cs_u32(page_ptr + off * kIndexHeadDim + lane * 4, q4);
        if (lane == 0) {
            st_global_cs_u32(
                page_ptr + static_cast<int64_t>(kIndexPage) * kIndexHeadDim + off * 4,
                __float_as_uint(scale));
        }
    }

    if constexpr (kPdl) {
        if (!early_pdl_trigger) pdl_trigger();
    }
}

}  // namespace sparse_mqa_sm120

at::Tensor sparse_mqa_sm120_fp8_fwd(
    const at::Tensor& q,
    const at::Tensor& kv_rows,
    const at::Tensor& indices,
    const c10::optional<at::Tensor>& topk_length,
    double scale,
    const c10::optional<at::Tensor>& out_opt,
    int64_t num_splits_override,
    bool pdl) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3,
                "q must be CUDA BF16 [S_q, H_q, 256]");
    TORCH_CHECK(q.size(2) == sparse_mqa_sm120::kHD && q.stride(2) == 1,
                "q must have head_dim=256 and contiguous last dim");
    const int rows    = static_cast<int>(q.size(0));
    const int heads_q = static_cast<int>(q.size(1));
    TORCH_CHECK(heads_q >= 1 && heads_q <= 16, "sparse_mqa_sm120_fp8_fwd supports 1 <= H_q <= 16");
    TORCH_CHECK(kv_rows.is_cuda() &&
                (kv_rows.dtype() == torch::kUInt8 || kv_rows.dtype() == torch::kFloat8_e4m3fn) &&
                kv_rows.dim() == 3 && kv_rows.size(1) == 1 &&
                kv_rows.size(2) == sparse_mqa_sm120::kFp8Row && kv_rows.stride(2) == 1,
                "kv_rows must be CUDA uint8/fp8 [num_slots, 1, 528]");
    TORCH_CHECK(indices.is_cuda() && indices.dtype() == torch::kInt32 && indices.dim() == 3 &&
                indices.size(0) == rows && indices.size(1) == 1 && indices.stride(2) == 1,
                "indices must be CUDA int32 [S_q, 1, index_topk]");

    c10::cuda::CUDAGuard guard(q.device());
    at::Tensor out = out_opt.has_value()
                         ? *out_opt
                         : torch::empty({rows, heads_q, sparse_mqa_sm120::kHD}, q.options());
    if (rows == 0) return out;

    const int index_topk = static_cast<int>(indices.size(2));
    const int num_splits = (num_splits_override > 0)
                               ? std::min(64, static_cast<int>(num_splits_override))
                               : sparse_mqa_sm120::choose_num_splits(rows, index_topk);

    const bool has_tlen = topk_length.has_value();
    const int32_t* tlen_ptr = has_tlen ? topk_length->data_ptr<int32_t>() : nullptr;
    const bool l2_stream = sparse_mqa_sm120::sm120_l2_stream_for_rows(rows);

    float* m_ptr = nullptr;
    float* l_ptr = nullptr;
    float* acc_ptr = nullptr;
    if (num_splits > 1) {
        const int64_t need = static_cast<int64_t>(rows) * heads_q * num_splits;
        sparse_mqa_sm120::ensure_ws(q, need);
        m_ptr   = sparse_mqa_sm120::g_ws.m.data_ptr<float>();
        l_ptr   = sparse_mqa_sm120::g_ws.l.data_ptr<float>();
        acc_ptr = sparse_mqa_sm120::g_ws.acc.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    sparse_mqa_sm120::ScopedL2PersistWindow l2_win(
        stream, q.get_device(), q.data_ptr(),
        static_cast<size_t>(q.numel()) * sizeof(__nv_bfloat16),
        sparse_mqa_sm120::sm120_l2_persist_enabled());

    const dim3 block(128);
    const dim3 grid = (num_splits == 1) ? dim3(rows, 1, 1) : dim3(rows, num_splits, 1);

    auto launch_one = [&](auto n_slice_tag, auto split_tag, auto tlen_tag, auto l2_tag) {
        constexpr int NS   = decltype(n_slice_tag)::value;
        constexpr int SM   = decltype(split_tag)::value;
        constexpr bool HT  = decltype(tlen_tag)::value;
        constexpr bool L2S = decltype(l2_tag)::value;
        constexpr size_t kSmem = sparse_mqa_sm120::Fp8SmemLayout<NS>::TOTAL;
        auto fn = sparse_mqa_sm120::sparse_mqa_sm120_fp8_kernel<NS, SM, HT, L2S>;
        sparse_mqa_sm120::launch_pdl(
            stream, grid, block, kSmem, pdl, fn,
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const uint8_t*>(kv_rows.data_ptr()),
            indices.data_ptr<int32_t>(),
            tlen_ptr,
            m_ptr, l_ptr, acc_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            static_cast<float>(scale),
            static_cast<int64_t>(kv_rows.size(0)),
            static_cast<int64_t>(q.stride(0)),
            static_cast<int64_t>(q.stride(1)),
            static_cast<int64_t>(kv_rows.stride(0)),
            static_cast<int64_t>(indices.stride(0)),
            static_cast<int64_t>(out.stride(0)),
            static_cast<int64_t>(out.stride(1)),
            index_topk,
            num_splits,
            heads_q);
    };

    auto dispatch_l2 = [&](auto n_slice_tag, auto split_tag, auto tlen_tag) {
        if (l2_stream) {
            launch_one(n_slice_tag, split_tag, tlen_tag, std::true_type{});
        } else {
            launch_one(n_slice_tag, split_tag, tlen_tag, std::false_type{});
        }
    };
    auto dispatch_tlen = [&](auto n_slice_tag, auto split_tag) {
        if (has_tlen) {
            dispatch_l2(n_slice_tag, split_tag, std::true_type{});
        } else {
            dispatch_l2(n_slice_tag, split_tag, std::false_type{});
        }
    };
    auto dispatch_ss = [&](auto n_slice_tag) {
        if (num_splits == 1) {
            dispatch_tlen(n_slice_tag, std::integral_constant<int, 0>{});
        } else {
            dispatch_tlen(n_slice_tag, std::integral_constant<int, 1>{});
        }
    };
    if (heads_q <= 8) {
        dispatch_ss(std::integral_constant<int, 1>{});
    } else {
        dispatch_ss(std::integral_constant<int, 2>{});
    }

    if (num_splits > 1) {
        sparse_mqa_sm120::launch_pdl(
            stream, dim3(rows * heads_q), block, 0, pdl,
            sparse_mqa_sm120::sparse_mqa_sm120_nvfp4_merge_kernel,
            m_ptr, l_ptr, acc_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            static_cast<int64_t>(out.stride(0)),
            static_cast<int64_t>(out.stride(1)),
            heads_q,
            num_splits);
    }

    return out;
}

void qf_pack_sparse_mqa_fp8_kv_sm120(
    const at::Tensor& rows,
    const at::Tensor& loc,
    const at::Tensor& k,
    const at::Tensor& v,
    bool pdl) {
    TORCH_CHECK(rows.is_cuda() && loc.is_cuda() && k.is_cuda() && v.is_cuda(),
                "qf_pack_sparse_mqa_fp8_kv_sm120: all tensors must be CUDA");
    TORCH_CHECK(rows.device() == loc.device() && rows.device() == k.device() && rows.device() == v.device(),
                "qf_pack_sparse_mqa_fp8_kv_sm120: device mismatch");
    TORCH_CHECK((rows.dtype() == torch::kUInt8 || rows.dtype() == torch::kFloat8_e4m3fn) &&
                    rows.dim() == 2 && rows.size(1) == sparse_mqa_sm120::kFp8Row &&
                    rows.stride(1) == 1 && (rows.stride(0) % 16) == 0 &&
                    ((reinterpret_cast<uintptr_t>(rows.data_ptr()) & 15) == 0),
                "qf_pack_sparse_mqa_fp8_kv_sm120: rows must be 16B-aligned [S, 528] uint8/fp8");
    TORCH_CHECK(loc.is_contiguous() && (loc.dtype() == torch::kInt32 || loc.dtype() == torch::kInt64),
                "qf_pack_sparse_mqa_fp8_kv_sm120: loc must be contiguous int32 or int64");
    const int64_t n_tok = loc.numel();
    if (n_tok == 0) return;

    TORCH_CHECK(k.dtype() == torch::kBFloat16 && v.dtype() == torch::kBFloat16 &&
                    k.dim() == 2 && v.dim() == 2 &&
                    k.size(0) == n_tok && k.size(1) == sparse_mqa_sm120::kHD &&
                    v.size(0) == n_tok && v.size(1) == sparse_mqa_sm120::kHD &&
                    k.stride(1) == 1 && v.stride(1) == 1 &&
                    (k.stride(0) % 8) == 0 && (v.stride(0) % 8) == 0 &&
                    ((reinterpret_cast<uintptr_t>(k.data_ptr()) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(v.data_ptr()) & 15) == 0),
                "qf_pack_sparse_mqa_fp8_kv_sm120: k and v must be 16B-aligned [T, 256] bf16");

    c10::cuda::CUDAGuard guard(rows.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(rows.device().index()).stream();

    constexpr int64_t kTokensPerCta = 4;
    const int64_t blocks = (n_tok + kTokensPerCta - 1) / kTokensPerCta;
    const bool early_pdl = (blocks <= 64);
    const dim3 grid(static_cast<unsigned>(blocks));
    const dim3 block(128);

    const auto* k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
    const auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
    auto* rows_ptr    = reinterpret_cast<uint8_t*>(rows.data_ptr());

    if (loc.dtype() == torch::kInt32) {
        const int32_t* loc_ptr = loc.data_ptr<int32_t>();
        if (pdl) {
            sparse_mqa_sm120::launch_pdl(
                stream, grid, block, 0, true,
                sparse_mqa_sm120::pack_sparse_mqa_fp8_kv_kernel<int32_t, true>,
                k_ptr, v_ptr, loc_ptr, rows_ptr,
                k.stride(0), v.stride(0), rows.stride(0), n_tok, early_pdl);
        } else {
            sparse_mqa_sm120::launch_pdl(
                stream, grid, block, 0, false,
                sparse_mqa_sm120::pack_sparse_mqa_fp8_kv_kernel<int32_t, false>,
                k_ptr, v_ptr, loc_ptr, rows_ptr,
                k.stride(0), v.stride(0), rows.stride(0), n_tok, early_pdl);
        }
    } else {
        const int64_t* loc_ptr = loc.data_ptr<int64_t>();
        if (pdl) {
            sparse_mqa_sm120::launch_pdl(
                stream, grid, block, 0, true,
                sparse_mqa_sm120::pack_sparse_mqa_fp8_kv_kernel<int64_t, true>,
                k_ptr, v_ptr, loc_ptr, rows_ptr,
                k.stride(0), v.stride(0), rows.stride(0), n_tok, early_pdl);
        } else {
            sparse_mqa_sm120::launch_pdl(
                stream, grid, block, 0, false,
                sparse_mqa_sm120::pack_sparse_mqa_fp8_kv_kernel<int64_t, false>,
                k_ptr, v_ptr, loc_ptr, rows_ptr,
                k.stride(0), v.stride(0), rows.stride(0), n_tok, early_pdl);
        }
    }
}

void qf_pack_sparse_mqa_kv_and_index_sm120(
    const at::Tensor& rows,
    const at::Tensor& loc,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& index_buf,
    const at::Tensor& index_k,
    const at::Tensor& norm_weight,
    const c10::optional<at::Tensor>& norm_bias,
    double norm_eps,
    bool pdl) {
    TORCH_CHECK(rows.is_cuda() && loc.is_cuda() && k.is_cuda() && v.is_cuda() &&
                    index_buf.is_cuda() && index_k.is_cuda() && norm_weight.is_cuda(),
                "qf_pack_sparse_mqa_kv_and_index_sm120: all tensors must be CUDA");
    TORCH_CHECK(rows.device() == loc.device() && rows.device() == k.device() &&
                    rows.device() == v.device() && rows.device() == index_buf.device() &&
                    rows.device() == index_k.device() && rows.device() == norm_weight.device(),
                "qf_pack_sparse_mqa_kv_and_index_sm120: device mismatch");
    TORCH_CHECK((rows.dtype() == torch::kUInt8 || rows.dtype() == torch::kFloat8_e4m3fn) &&
                    rows.dim() == 2 &&
                    (rows.size(1) == sparse_mqa_sm120::kFullRow ||
                     rows.size(1) == sparse_mqa_sm120::kFp8Row) &&
                    rows.stride(1) == 1 && (rows.stride(0) % 16) == 0 &&
                    ((reinterpret_cast<uintptr_t>(rows.data_ptr()) & 15) == 0),
                "qf_pack_sparse_mqa_kv_and_index_sm120: rows must be 16B-aligned [S, 288|528] uint8/fp8");
    TORCH_CHECK(loc.is_contiguous() && (loc.dtype() == torch::kInt32 || loc.dtype() == torch::kInt64),
                "qf_pack_sparse_mqa_kv_and_index_sm120: loc must be contiguous int32 or int64");
    const int64_t n_tok = loc.numel();
    if (n_tok == 0) return;

    TORCH_CHECK(k.dtype() == torch::kBFloat16 && v.dtype() == torch::kBFloat16 &&
                    k.dim() == 2 && v.dim() == 2 &&
                    k.size(0) == n_tok && k.size(1) == sparse_mqa_sm120::kHD &&
                    v.size(0) == n_tok && v.size(1) == sparse_mqa_sm120::kHD &&
                    k.stride(1) == 1 && v.stride(1) == 1 &&
                    (k.stride(0) % 8) == 0 && (v.stride(0) % 8) == 0 &&
                    ((reinterpret_cast<uintptr_t>(k.data_ptr()) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(v.data_ptr()) & 15) == 0),
                "qf_pack_sparse_mqa_kv_and_index_sm120: k and v must be 16B-aligned [T, 256] bf16");
    TORCH_CHECK(index_buf.is_contiguous() && index_buf.dtype() == torch::kUInt8 &&
                    index_buf.dim() == 2 && index_buf.size(1) == sparse_mqa_sm120::kIndexPageStride &&
                    ((reinterpret_cast<uintptr_t>(index_buf.data_ptr()) & 3) == 0),
                "qf_pack_sparse_mqa_kv_and_index_sm120: index_buf must be contiguous [P, 8448] uint8");
    TORCH_CHECK(index_k.dtype() == torch::kBFloat16 && index_k.dim() == 2 &&
                    index_k.size(0) == n_tok && index_k.size(1) == sparse_mqa_sm120::kIndexHeadDim &&
                    index_k.stride(1) == 1 && (index_k.stride(0) % 4) == 0 &&
                    ((reinterpret_cast<uintptr_t>(index_k.data_ptr()) & 7) == 0),
                "qf_pack_sparse_mqa_kv_and_index_sm120: index_k must be 8B-aligned [T, 128] bf16");
    TORCH_CHECK(norm_weight.is_contiguous() &&
                    (norm_weight.dtype() == torch::kBFloat16 || norm_weight.dtype() == torch::kFloat32) &&
                    norm_weight.numel() == sparse_mqa_sm120::kIndexHeadDim &&
                    ((reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) &
                      (norm_weight.dtype() == torch::kFloat32 ? 15 : 7)) == 0),
                "qf_pack_sparse_mqa_kv_and_index_sm120: norm_weight must be aligned contiguous [128] bf16/fp32");
    const bool has_bias = norm_bias.has_value() && norm_bias->defined();
    if (has_bias) {
        const auto& b = norm_bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == rows.device() && b.is_contiguous() &&
                        b.dtype() == norm_weight.dtype() &&
                        b.numel() == sparse_mqa_sm120::kIndexHeadDim &&
                        ((reinterpret_cast<uintptr_t>(b.data_ptr()) &
                          (b.dtype() == torch::kFloat32 ? 15 : 7)) == 0),
                    "qf_pack_sparse_mqa_kv_and_index_sm120: norm_bias must match aligned norm_weight [128]");
    }

    c10::cuda::CUDAGuard guard(rows.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(rows.device().index()).stream();

    const bool is_fp8_kv = (rows.size(1) == sparse_mqa_sm120::kFp8Row);
    const bool norm_is_fp32 = (norm_weight.dtype() == torch::kFloat32);
    const bool early_pdl = (n_tok <= 128);
    const dim3 grid(static_cast<unsigned>(n_tok));
    const dim3 block(64);

    const auto* k_ptr  = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
    const auto* v_ptr  = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
    auto* rows_ptr     = reinterpret_cast<uint8_t*>(rows.data_ptr());
    const auto* ik_ptr = reinterpret_cast<const __nv_bfloat16*>(index_k.data_ptr());
    auto* ibuf_ptr     = index_buf.data_ptr<uint8_t>();
    const float eps_f  = static_cast<float>(norm_eps);

    auto launch_typed = [&](auto kv_mode_tag, auto loc_ptr_typed, auto norm_tag, auto bias_tag, auto pdl_tag) {
        constexpr int kKvMode   = decltype(kv_mode_tag)::value;
        using LocT              = std::remove_const_t<std::remove_pointer_t<decltype(loc_ptr_typed)>>;
        using NormT             = typename decltype(norm_tag)::type;
        constexpr bool kHasBias = decltype(bias_tag)::value;
        constexpr bool kPdl     = decltype(pdl_tag)::value;
        const auto* nw_ptr = reinterpret_cast<const NormT*>(norm_weight.data_ptr());
        const NormT* nb_ptr = nullptr;
        if constexpr (kHasBias) {
            nb_ptr = reinterpret_cast<const NormT*>(norm_bias->data_ptr());
        }
        sparse_mqa_sm120::launch_pdl(
            stream, grid, block, 0, kPdl,
            sparse_mqa_sm120::pack_sparse_mqa_kv_and_index_kernel<kKvMode, LocT, NormT, kHasBias, kPdl>,
            k_ptr, v_ptr, loc_ptr_typed, rows_ptr,
            ik_ptr, ibuf_ptr, nw_ptr, nb_ptr, eps_f,
            k.stride(0), v.stride(0), rows.stride(0), index_k.stride(0), n_tok, early_pdl);
    };

    auto dispatch_pdl = [&](auto kv_tag, auto loc_p, auto norm_tag, auto bias_tag) {
        if (pdl) launch_typed(kv_tag, loc_p, norm_tag, bias_tag, std::true_type{});
        else     launch_typed(kv_tag, loc_p, norm_tag, bias_tag, std::false_type{});
    };
    auto dispatch_bias = [&](auto kv_tag, auto loc_p, auto norm_tag) {
        if (has_bias) dispatch_pdl(kv_tag, loc_p, norm_tag, std::true_type{});
        else          dispatch_pdl(kv_tag, loc_p, norm_tag, std::false_type{});
    };
    auto dispatch_norm = [&](auto kv_tag, auto loc_p) {
        if (norm_is_fp32) dispatch_bias(kv_tag, loc_p, sparse_mqa_sm120::TypeTag<float>{});
        else              dispatch_bias(kv_tag, loc_p, sparse_mqa_sm120::TypeTag<__nv_bfloat16>{});
    };
    auto dispatch_loc = [&](auto kv_tag) {
        if (loc.dtype() == torch::kInt32) {
            dispatch_norm(kv_tag, static_cast<const int32_t*>(loc.data_ptr<int32_t>()));
        } else {
            dispatch_norm(kv_tag, static_cast<const int64_t*>(loc.data_ptr<int64_t>()));
        }
    };

    if (is_fp8_kv) dispatch_loc(std::integral_constant<int, 1>{});
    else           dispatch_loc(std::integral_constant<int, 0>{});
}
