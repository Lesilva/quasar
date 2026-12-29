// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 AOT CUDA PDL Fused GDN Target-Verify Kernels
//
// Replaces the slow Triton GDN target-verify fallbacks across:
//   - Qwen4-35B-A3B (30 GDN layers, HK=16, HV=32, K=128, V=128, DFlash2 steps=4,6,8, L=32)
//   - Agent-Venus-125B (36 GDN layers, HK=16, HV=48, K=128, V=128, NEXTN steps=4, L=16)
//   - Future GDN models (arbitrary HV % HK == 0, K=128, V=128, steps=1..16, B=1..64)
//
// Two zero-spill, 100% CUDA-Graph-safe SM120/SM121 AOT PDL kernels:
//   1. `gdn_replayssm_verify_sm120`:
//      Replaces `gdn_replayssm_spec_circular_kernel` (live production path when
//      `--enable-linear-replayssm-spec` is enabled on Qwen4-35B & Agent-Venus-125B).
//      - Strict PDL L1 coherence: ONLY static `A_log[hv]` / `dt_bias[hv]` prefetched before
//        `griddepcontrol.wait;`. Every dynamic tensor read sits strictly after `pdl_wait()`.
//      - Supports BF16 & FP32 checkpoint states (`[slots, HV, V=128, K=128]`), BF16 & FP32
//        circular ring caches (`L <= 64`, power-of-two), compact residual & exact-raw modes,
//        zero-copy strided `q/k/v/a/b`, and `steps in 1..16`.
//      - Phase 1: 4-warp cooperative Q/K L2-norm + gates + bank-conflict-free SMEM staging +
//        parallel Gram (`kk_mat`, `kq_mat`) & history scores (`k_hist @ [Q^T, K^T]`) + UT
//        inversion `T = (I + A)^{-1}`.
//      - Phase 2: 8 half-warps (16 lanes = 1 full K=128 row via 128-bit coalesced
//        `ld.global.nc.L1::no_allocate.L2::256B.v4.u32`) compute `h0 @ [Q^T, K^T]` with
//        4-step butterfly shuffle and zero SMEM bank conflicts.
//      - Phase 3: Reuses dead `s_q/s_k` SMEM for 4/8-way MLP `d_cache` history replay,
//        UT-transform `D_spec = R @ T^T`, output `O = exp(G) * hw_q + D_spec @ F`, and
//        100% coalesced along-V stores of `out`, `d_cache`, and `d_residual` / `rawv`.
//
//   2. `gdn_recurrent_verify_sm120`:
//      Replaces `fused_sigmoid_gating_delta_rule_update` (standard non-ReplaySSM target-verify:
//      dense `intermediate_states_buffer`, lossless `(u, k, g)` tuples, or in-place state update).
//      - 100% in-register recurrence (`S[4][4]` = 16 FP32 regs/thread, 0 SMEM for K=128 dots!).
//      - Each warp handles 4 V-rows, each lane holds 4 K-cols (`32 * 4 = 128` exact!).
//      - `BV=16` (4 warps, 8 V-splits -> 256/384 CTAs at B=1!) for `B*HV <= 128`,
//        `BV=32` (8 warps, 4 V-splits) for `B*HV > 128`.
//      - Vectorized `ld.global.L1::no_allocate.L2::256B` state load and streaming
//        `st.global.cs` snapshot/tuple stores (zero L1 pollution).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace qf_gdn_verify_sm120 {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

constexpr int kHeadK = 128;
constexpr int kHeadV = 128;

// ---------------------------------------------------------------------------
// PDL & vectorized PTX memory primitives
// ---------------------------------------------------------------------------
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

template <typename Kernel, typename... Args>
inline void launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    bool pdl,
    Kernel kernel,
    Args... args) {
    cudaLaunchConfig_t cfg{};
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

__device__ __forceinline__ int64_t load_index(const void* ptr, bool is_i64, int64_t idx) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ float load_param_f32(const void* ptr, bool is_bf16, int idx) {
    return is_bf16 ? __bfloat162float(static_cast<const bf16*>(ptr)[idx])
                   : static_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ uint4 ld_u4_l2(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
#else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_u2_l2(const void* p) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
#else
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ float4 ld_f4_l2(const float* p) {
    float4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
#else
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_u2_g(const void* p) {
    uint2 r;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ float4 ld_f4_g(const float* p) {
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void st_u2_g(void* p, uint2 v) {
    asm volatile("st.global.v2.u32 [%0], {%1,%2};"
                 :: "l"(p), "r"(v.x), "r"(v.y)
                 : "memory");
}

__device__ __forceinline__ void st_u2_cs(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                 :: "l"(p), "r"(v.x), "r"(v.y)
                 : "memory");
}

__device__ __forceinline__ void st_f4_g(float* p, float4 v) {
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ void st_f4_cs(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ float4 unpack_bf16x4(uint2 u) {
    bf162 a = *reinterpret_cast<const bf162*>(&u.x);
    bf162 b = *reinterpret_cast<const bf162*>(&u.y);
    float2 fa = __bfloat1622float2(a);
    float2 fb = __bfloat1622float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

__device__ __forceinline__ uint2 pack_bf16x4(float a, float b, float c, float d) {
    bf162 p0 = __floats2bfloat162_rn(a, b);
    bf162 p1 = __floats2bfloat162_rn(c, d);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&p0);
    u.y = *reinterpret_cast<const uint32_t*>(&p1);
    return u;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_sum2(float& a, float& b) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, off);
        b += __shfl_xor_sync(0xffffffffu, b, off);
    }
}

__device__ __forceinline__ void warp_sum4(float& a, float& b, float& c, float& d) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, off);
        b += __shfl_xor_sync(0xffffffffu, b, off);
        c += __shfl_xor_sync(0xffffffffu, c, off);
        d += __shfl_xor_sync(0xffffffffu, d, off);
    }
}

__device__ __forceinline__ float halfwarp_sum(float v) {
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 16);
    }
    return v;
}

__device__ __forceinline__ float softplus_beta_f32(float x, float beta, float thresh) {
    float bx = beta * x;
    return (bx <= thresh) ? (log1pf(expf(bx)) / beta) : x;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<bf16>(bf16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ bf16 from_f32<bf16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ float4 ld_vec4_l2(const T* p);

template <>
__device__ __forceinline__ float4 ld_vec4_l2<bf16>(const bf16* p) {
    return unpack_bf16x4(ld_u2_l2(p));
}

template <>
__device__ __forceinline__ float4 ld_vec4_l2<float>(const float* p) {
    return ld_f4_l2(p);
}

template <typename T>
__device__ __forceinline__ float4 ld_vec4_g(const T* p);

template <>
__device__ __forceinline__ float4 ld_vec4_g<bf16>(const bf16* p) {
    return unpack_bf16x4(ld_u2_g(p));
}

template <>
__device__ __forceinline__ float4 ld_vec4_g<float>(const float* p) {
    return ld_f4_g(p);
}

template <typename T>
__device__ __forceinline__ void st_vec4_g(T* p, float4 v);

template <>
__device__ __forceinline__ void st_vec4_g<bf16>(bf16* p, float4 v) {
    st_u2_g(p, pack_bf16x4(v.x, v.y, v.z, v.w));
}

template <>
__device__ __forceinline__ void st_vec4_g<float>(float* p, float4 v) {
    st_f4_g(p, v);
}

template <typename T>
__device__ __forceinline__ void st_vec4_cs(T* p, float4 v);

template <>
__device__ __forceinline__ void st_vec4_cs<bf16>(bf16* p, float4 v) {
    st_u2_cs(p, pack_bf16x4(v.x, v.y, v.z, v.w));
}

template <>
__device__ __forceinline__ void st_vec4_cs<float>(float* p, float4 v) {
    st_f4_cs(p, v);
}

// ===========================================================================
// KERNEL 1: GDN ReplaySSM Speculative Target-Verify (SM120/SM121 AOT PDL)
// Replaces `gdn_replayssm_spec_circular_kernel` (launch_mode="verify").
// ===========================================================================
struct ReplaySSMArgs {
    const bf16* q;
    const bf16* k;
    const bf16* v;
    const bf16* a;
    const bf16* b;
    const void* A_log;
    const void* dt_bias;
    bf16* out;
    const void* h0;
    void* d_cache;
    void* k_cache;
    float* g_cache;
    void* rawv_cache;
    void* rawk_cache;
    float* beta_cache;
    const void* qsl;
    const void* state_idx;
    const void* replay_idx;
    const int32_t* write_pos;
    const int32_t* cache_base;
    const int8_t* is_flush;
    int64_t stride_q, stride_k, stride_v, stride_a, stride_b, stride_o;
    int64_t stride_h0, stride_d, stride_kc, stride_g, stride_rawv, stride_rawk, stride_beta;
    int64_t stride_qsl, stride_si, stride_ri, stride_wp, stride_cb, stride_fl;
    float scale;
    int32_t H, HV, L, null_block_id;
    int32_t store_mode;  // 0=none, 1=compact_residual, 2=exact_raw
    bool use_qk_l2norm;
    bool qsl_i64, si_i64, ri_i64, alog_bf16, dtb_bf16;
    bool pdl;
};

template <int kBV, int kMaxS, int kMaxL, typename StateT, typename RingT>
__global__ void __launch_bounds__(128, 4) gdn_replayssm_verify_kernel(const __grid_constant__ ReplaySSMArgs p) {
    constexpr int kWarps = 4;
    constexpr int kTileS = (kMaxS <= 4) ? 4 : 8;
    constexpr int kGroups = 128 / kBV;  // 8 for kBV=16, 4 for kBV=32

    const int i_v = blockIdx.x;
    const int i_n = blockIdx.y;
    const int i_hv = blockIdx.z;
    const int hv_per_h = p.HV / p.H;
    const int i_h = i_hv / hv_per_h;
    const int v_base = i_v * kBV;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // Bank-conflict-free SMEM mapping for K=128 (even lanes -> [0..63], odd lanes -> [64..127]):
    //   Phase 1 (32 lanes x 4):  lane -> ((lane&1)<<6) | ((lane>>1)<<2)
    //   Phase 2 (16 lanes x 8):  lane16 -> float4 at [lane16*4] and [64 + lane16*4] (0 conflicts!)
    const int smem_k = ((lane & 1) << 6) | ((lane >> 1) << 2);

    // Pre-wait: ONLY read static layer parameters A_log[i_hv] and dt_bias[i_hv]!
    const float A_log_val = load_param_f32(p.A_log, p.alog_bf16, i_hv);
    const float dt_bias_val = load_param_f32(p.dt_bias, p.dtb_bf16, i_hv);
    const float neg_exp_A = -expf(A_log_val);

    // STRICT PDL L1 COHERENCE: fence BEFORE reading ANY dynamic tensor!
    pdl_wait(p.pdl);
    pdl_trigger(p.pdl);

    // Shared memory layout: union reuses dead s_q/s_k as Phase-3 partial d-history accumulators.
    union SharedBuf {
        struct {
            float q[kMaxS][kHeadK];
            float k[kMaxS][kHeadK];
        } qk;
        struct {
            float dh_q[kGroups][kBV][kMaxS];
            float dh_k[kGroups][kBV][kMaxS];
        } dh;
    };
    __shared__ SharedBuf u_buf;
    __shared__ float s_sq[kMaxL][kMaxS];
    __shared__ float s_sk[kMaxL][kMaxS];
    __shared__ float s_hw_q[kBV][kMaxS];
    __shared__ float s_hw_k[kBV][kMaxS];
    __shared__ float s_T[kMaxS][kMaxS];
    __shared__ float s_F[kMaxS][kMaxS];
    __shared__ float s_kk[kMaxS][kMaxS];
    __shared__ float s_kq[kMaxS][kMaxS];
    __shared__ float s_g[kMaxS];
    __shared__ float s_G[kMaxS];
    __shared__ float s_expG[kMaxS];
    __shared__ float s_beta[kMaxS];
    __shared__ float s_rdec[kMaxL];
    __shared__ int64_t s_bos;
    __shared__ int64_t s_state_idx;
    __shared__ int64_t s_replay_idx;
    __shared__ int32_t s_spec_len;
    __shared__ int32_t s_wp;
    __shared__ int32_t s_base;
    __shared__ int32_t s_early_exit;  // 0=run, 1=null_zero, 2=flush_skip
    __shared__ float s_total_decay;

    if (tid == 0) {
        int64_t bos = load_index(p.qsl, p.qsl_i64, static_cast<int64_t>(i_n) * p.stride_qsl);
        int64_t eos = load_index(p.qsl, p.qsl_i64, static_cast<int64_t>(i_n + 1) * p.stride_qsl);
        int32_t slen = static_cast<int32_t>(eos - bos);
        if (slen > kMaxS) slen = kMaxS;
        int64_t si = load_index(p.state_idx, p.si_i64, static_cast<int64_t>(i_n) * p.stride_si);
        int64_t ri = load_index(p.replay_idx, p.ri_i64, static_cast<int64_t>(i_n) * p.stride_ri);
        s_bos = bos;
        s_spec_len = slen;
        s_state_idx = si;
        s_replay_idx = ri;
        if (slen <= 0) {
            s_early_exit = 2;
        } else if (si <= p.null_block_id) {
            s_early_exit = 1;
        } else {
            int8_t fl = p.is_flush[ri * p.stride_fl];
            if (fl != 0) {
                s_early_exit = 2;
            } else {
                s_early_exit = 0;
                int32_t wp = p.write_pos[ri * p.stride_wp];
                if (wp < 0) wp = 0;
                if (wp > p.L) wp = p.L;
                s_wp = wp;
                s_base = p.cache_base[ri * p.stride_cb];
            }
        }
    }
    __syncthreads();

    const int32_t exit_code = s_early_exit;
    if (exit_code == 2) return;

    const int64_t bos = s_bos;
    const int32_t S = s_spec_len;
    if (exit_code == 1) {
        // Null state slot: zero output for [bos, bos + S), v in [v_base, v_base + kBV).
        for (int idx = tid; idx < S * kBV; idx += 128) {
            int s = idx / kBV;
            int r = idx % kBV;
            p.out[(bos + s) * p.stride_o + static_cast<int64_t>(i_hv) * kHeadV + v_base + r] =
                __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const int64_t state_idx = s_state_idx;
    const int64_t replay_idx = s_replay_idx;
    const int32_t wp = s_wp;
    const int32_t base = s_base;
    const int32_t L = p.L;
    const int32_t mask_L = L - 1;
    const bool write_k = (i_v == 0) && (i_hv == i_h * hv_per_h);
    const bool write_g = (i_v == 0);

    RingT* d_cache_t = static_cast<RingT*>(p.d_cache);
    RingT* k_cache_t = static_cast<RingT*>(p.k_cache);
    bf16* rawv_bf16 = static_cast<bf16*>(p.rawv_cache);
    bf16* rawk_bf16 = static_cast<bf16*>(p.rawk_cache);

    // -----------------------------------------------------------------------
    // Phase 1a: Load Q, K, a, b; L2-norm Q/K; stage to SMEM; write k/g/beta ring
    // -----------------------------------------------------------------------
    for (int s = warp; s < S; s += kWarps) {
        const bf16* qp = p.q + (bos + s) * p.stride_q + static_cast<int64_t>(i_h) * kHeadK + lane * 4;
        const bf16* kp = p.k + (bos + s) * p.stride_k + static_cast<int64_t>(i_h) * kHeadK + lane * 4;
        float4 qv = unpack_bf16x4(ld_u2_g(qp));
        float4 kv = unpack_bf16x4(ld_u2_g(kp));
        float4 k_raw = kv;

        if (p.use_qk_l2norm) {
            float qsq = dot4(qv, qv);
            float ksq = dot4(kv, kv);
            warp_sum2(qsq, ksq);
            float qrn = rsqrtf(qsq + 1e-6f) * p.scale;
            float krn = rsqrtf(ksq + 1e-6f);
            qv.x *= qrn; qv.y *= qrn; qv.z *= qrn; qv.w *= qrn;
            kv.x *= krn; kv.y *= krn; kv.z *= krn; kv.w *= krn;
        } else {
            qv.x *= p.scale; qv.y *= p.scale; qv.z *= p.scale; qv.w *= p.scale;
        }

        *reinterpret_cast<float4*>(&u_buf.qk.q[s][smem_k]) = qv;
        *reinterpret_cast<float4*>(&u_buf.qk.k[s][smem_k]) = kv;

        const int32_t phys_spec = (base + wp + s) & mask_L;
        if (write_k && (wp + s < L)) {
            RingT* k_dst = k_cache_t + replay_idx * p.stride_kc
                         + (static_cast<int64_t>(i_h) * L + phys_spec) * kHeadK + lane * 4;
            st_vec4_g(k_dst, kv);
            if (p.store_mode == 1) {
                float4 khi;
                if constexpr (std::is_same_v<RingT, bf16>) {
                    khi.x = __bfloat162float(__float2bfloat16_rn(kv.x));
                    khi.y = __bfloat162float(__float2bfloat16_rn(kv.y));
                    khi.z = __bfloat162float(__float2bfloat16_rn(kv.z));
                    khi.w = __bfloat162float(__float2bfloat16_rn(kv.w));
                } else {
                    khi = kv;
                }
                float4 klo = make_float4(kv.x - khi.x, kv.y - khi.y, kv.z - khi.z, kv.w - khi.w);
                bf16* rk_dst = rawk_bf16 + replay_idx * p.stride_rawk
                             + (static_cast<int64_t>(i_h) * L + phys_spec) * kHeadK + lane * 4;
                st_u2_g(rk_dst, pack_bf16x4(klo.x, klo.y, klo.z, klo.w));
            } else if (p.store_mode == 2) {
                bf16* rk_dst = rawk_bf16 + replay_idx * p.stride_rawk
                             + (static_cast<int64_t>(i_h) * L + phys_spec) * kHeadK + lane * 4;
                st_u2_g(rk_dst, pack_bf16x4(k_raw.x, k_raw.y, k_raw.z, k_raw.w));
            }
        }

        if (lane == 0) {
            float a_val = __bfloat162float(p.a[(bos + s) * p.stride_a + i_hv]);
            float b_val = __bfloat162float(p.b[(bos + s) * p.stride_b + i_hv]);
            float x_val = a_val + dt_bias_val;
            float sp_val = (x_val <= 20.0f) ? log1pf(expf(x_val)) : x_val;
            float g_val = neg_exp_A * sp_val;
            float beta_val = sigmoid_f32(b_val);
            s_g[s] = g_val;
            s_beta[s] = beta_val;
            if (write_g && (wp + s < L)) {
                p.g_cache[replay_idx * p.stride_g + static_cast<int64_t>(i_hv) * L + phys_spec] = g_val;
                if (p.store_mode == 2) {
                    p.beta_cache[replay_idx * p.stride_beta + static_cast<int64_t>(i_hv) * L + phys_spec] = beta_val;
                }
            }
        }
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 1b: Parallel Gram matrices (kk_mat, kq_mat) + History scores (k_hist @ [Q^T, K^T])
    // -----------------------------------------------------------------------
    for (int i = warp; i < S; i += kWarps) {
        float4 ki = *reinterpret_cast<const float4*>(&u_buf.qk.k[i][smem_k]);
        for (int j = 0; j < i; ++j) {
            float4 kj = *reinterpret_cast<const float4*>(&u_buf.qk.k[j][smem_k]);
            float d = warp_sum(dot4(ki, kj));
            if (lane == 0) s_kk[i][j] = d;
        }
        for (int j = i; j < S; ++j) {
            float4 qj = *reinterpret_cast<const float4*>(&u_buf.qk.q[j][smem_k]);
            float d = warp_sum(dot4(ki, qj));
            if (lane == 0) s_kq[i][j] = d;
        }
    }

    if (wp > 0) {
        for (int c = warp; c < wp; c += kWarps) {
            int32_t phys_c = (base + c) & mask_L;
            const RingT* kh_ptr = k_cache_t + replay_idx * p.stride_kc
                                + (static_cast<int64_t>(i_h) * L + phys_c) * kHeadK + lane * 4;
            float4 kh = ld_vec4_g(kh_ptr);
            for (int s = 0; s < S; ++s) {
                float4 qs = *reinterpret_cast<const float4*>(&u_buf.qk.q[s][smem_k]);
                float4 ks = *reinterpret_cast<const float4*>(&u_buf.qk.k[s][smem_k]);
                float dq = dot4(kh, qs);
                float dk = dot4(kh, ks);
                warp_sum2(dq, dk);
                if (lane == 0) {
                    s_sq[c][s] = dq;
                    s_sk[c][s] = dk;
                }
            }
        }
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 1c: Cumsum G_s, UT inversion T = (I + A)^{-1}, F_mat, history decay
    // -----------------------------------------------------------------------
    if (tid == 0) {
        float acc_g = 0.0f;
        for (int i = 0; i < S; ++i) {
            acc_g += s_g[i];
            s_G[i] = acc_g;
            s_expG[i] = expf(acc_g);
        }
        // Strictly-lower A -> forward-substitute T = (I + A)^{-1}
        for (int i = 0; i < S; ++i) {
            s_T[i][i] = 1.0f;
            float Gi = s_G[i];
            float bi = s_beta[i];
            // Store -A[i][j] into s_kk[i][j] transiently
            for (int j = 0; j < i; ++j) {
                s_kk[i][j] = -(bi * expf(Gi - s_G[j]) * s_kk[i][j]);
            }
            for (int j = 0; j < i; ++j) {
                float sum = s_kk[i][j];
                for (int m = j + 1; m < i; ++m) {
                    sum = fmaf(s_kk[i][m], s_T[m][j], sum);
                }
                s_T[i][j] = sum;
            }
        }
        // Causal F_mat[j][i] = exp(G[i] - G[j]) * kq_mat[j][i] for j <= i
        for (int j = 0; j < S; ++j) {
            float Gj = s_G[j];
            for (int i = j; i < S; ++i) {
                s_F[j][i] = expf(s_G[i] - Gj) * s_kq[j][i];
            }
        }
        if (wp > 0) {
            const float* g_row = p.g_cache + replay_idx * p.stride_g + static_cast<int64_t>(i_hv) * L;
            float g_tot = 0.0f;
            for (int c = 0; c < wp; ++c) {
                int32_t phys_c = (base + c) & mask_L;
                float gc = g_row[phys_c];
                g_tot += gc;
                s_rdec[c] = g_tot;  // holds prefix sum temporarily
            }
            s_total_decay = expf(g_tot);
            for (int c = 0; c < wp; ++c) {
                s_rdec[c] = expf(g_tot - s_rdec[c]);
            }
        }
    }
    __syncthreads();

    // Scale s_sq / s_sk by replay_decay[c] in parallel across all 128 threads
    if (wp > 0) {
        const int total_sc = wp * S;
        for (int idx = tid; idx < total_sc; idx += 128) {
            int c = idx / S;
            int s = idx % S;
            float dec = s_rdec[c];
            s_sq[c][s] *= dec;
            s_sk[c][s] *= dec;
        }
        __syncthreads();
    }

    // -----------------------------------------------------------------------
    // Phase 2: h0 @ [Q^T, K^T] — 8 half-warps (16 lanes = 1 full K=128 row)
    //   128-bit coalesced ld.global.nc.L1::no_allocate.L2::256B.v4.u32 on h0,
    //   0-bank-conflict float4 SMEM reads on s_q / s_k!
    // -----------------------------------------------------------------------
    const int hw_id = tid >> 4;     // 0..7
    const int lane16 = tid & 15;    // 0..15
    const StateT* h0_head = static_cast<const StateT*>(p.h0)
                          + state_idx * p.stride_h0
                          + static_cast<int64_t>(i_hv) * kHeadV * kHeadK;

    for (int r = hw_id; r < kBV; r += 8) {
        const StateT* h_row = h0_head + static_cast<int64_t>(v_base + r) * kHeadK + lane16 * 8;
        float4 h_lo, h_hi;
        if constexpr (std::is_same_v<StateT, bf16>) {
            uint4 u = ld_u4_l2(h_row);
            h_lo = unpack_bf16x4(make_uint2(u.x, u.y));
            h_hi = unpack_bf16x4(make_uint2(u.z, u.w));
        } else {
            h_lo = ld_f4_l2(h_row);
            h_hi = ld_f4_l2(h_row + 4);
        }

        // Tile over S in chunks of kTileS (4 or 8) to keep registers <= 48 and 0 spills!
        for (int s0 = 0; s0 < S; s0 += kTileS) {
            float aq[kTileS];
            float ak[kTileS];
#pragma unroll
            for (int t = 0; t < kTileS; ++t) {
                int s = s0 + t;
                if (s < S) {
                    float4 ql = *reinterpret_cast<const float4*>(&u_buf.qk.q[s][lane16 * 4]);
                    float4 qh = *reinterpret_cast<const float4*>(&u_buf.qk.q[s][64 + lane16 * 4]);
                    float4 kl = *reinterpret_cast<const float4*>(&u_buf.qk.k[s][lane16 * 4]);
                    float4 kh = *reinterpret_cast<const float4*>(&u_buf.qk.k[s][64 + lane16 * 4]);
                    aq[t] = dot4(h_lo, ql) + dot4(h_hi, qh);
                    ak[t] = dot4(h_lo, kl) + dot4(h_hi, kh);
                } else {
                    aq[t] = 0.0f;
                    ak[t] = 0.0f;
                }
            }
#pragma unroll
            for (int t = 0; t < kTileS; ++t) {
                int s = s0 + t;
                if (s < S) {
                    float rq = halfwarp_sum(aq[t]);
                    float rk = halfwarp_sum(ak[t]);
                    if (lane16 == 0) {
                        s_hw_q[r][s] = rq;
                        s_hw_k[r][s] = rk;
                    }
                }
            }
        }
    }
    __syncthreads();

    // -----------------------------------------------------------------------
    // Phase 3: Parallel d_cache MLP (reusing u_buf.dh) + UT-transform + Coalesced Stores
    // -----------------------------------------------------------------------
    const int grp = tid / kBV;  // 0..kGroups-1 (8 groups for kBV=16, 4 groups for kBV=32)
    const int rv = tid % kBV;   // 0..kBV-1 (100% coalesced along V!)

    if (wp > 0) {
        const RingT* d_head = d_cache_t + replay_idx * p.stride_d
                            + static_cast<int64_t>(i_hv) * L * kHeadV;
        for (int s0 = 0; s0 < S; s0 += kTileS) {
            float dq[kTileS];
            float dk[kTileS];
#pragma unroll
            for (int t = 0; t < kTileS; ++t) {
                dq[t] = 0.0f;
                dk[t] = 0.0f;
            }
            for (int c = grp; c < wp; c += kGroups) {
                int32_t phys_c = (base + c) & mask_L;
                float dv = to_f32(d_head[static_cast<int64_t>(phys_c) * kHeadV + v_base + rv]);
#pragma unroll
                for (int t = 0; t < kTileS; ++t) {
                    int s = s0 + t;
                    if (s < S) {
                        dq[t] = fmaf(dv, s_sq[c][s], dq[t]);
                        dk[t] = fmaf(dv, s_sk[c][s], dk[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < kTileS; ++t) {
                int s = s0 + t;
                if (s < S) {
                    u_buf.dh.dh_q[grp][rv][s] = dq[t];
                    u_buf.dh.dh_k[grp][rv][s] = dk[t];
                }
            }
        }
        __syncthreads();
    }

    // Final per-V-row UT-transform & 100% coalesced along-V stores (first kBV threads).
    // Uses in-place SMEM slots (`s_hw_q`, `s_hw_k`, `u_buf.dh.dh_q[0]`) instead of
    // dynamic-indexed local arrays so ptxas guarantees 0 bytes stack frame & 0 spills!
    if (tid < kBV) {
        const int v_col = v_base + tid;
        const float tot_dec = (wp > 0) ? s_total_decay : 1.0f;

        for (int s = 0; s < S; ++s) {
            float hq = s_hw_q[tid][s];
            float hk = s_hw_k[tid][s];
            if (wp > 0) {
                float sq_sum = 0.0f;
                float sk_sum = 0.0f;
#pragma unroll
                for (int g = 0; g < kGroups; ++g) {
                    sq_sum += u_buf.dh.dh_q[g][tid][s];
                    sk_sum += u_buf.dh.dh_k[g][tid][s];
                }
                hq = fmaf(tot_dec, hq, sq_sum);
                hk = fmaf(tot_dec, hk, sk_sum);
            }
            s_hw_q[tid][s] = hq;
            float vs = __bfloat162float(
                p.v[(bos + s) * p.stride_v + static_cast<int64_t>(i_hv) * kHeadV + v_col]);
            // Overwrite s_hw_k[tid][s] in-place with R[s] (hw_k is dead).
            s_hw_k[tid][s] = s_beta[s] * (vs - s_expG[s] * hk);
        }

        // D_spec[s] = sum_{j=0..s} R[j] * T[s][j] -> store in dead u_buf.dh.dh_q[0][tid][s].
        for (int s = 0; s < S; ++s) {
            float acc = 0.0f;
            for (int j = 0; j <= s; ++j) {
                acc = fmaf(s_hw_k[tid][j], s_T[s][j], acc);
            }
            u_buf.dh.dh_q[0][tid][s] = acc;
        }

        // Output O[s] = expG[s] * hw_q[s] + sum_{j=0..s} D[j] * F[j][s] & coalesced ring stores.
        RingT* d_head = d_cache_t + replay_idx * p.stride_d
                      + static_cast<int64_t>(i_hv) * L * kHeadV;
        bf16* rv_head = rawv_bf16 + replay_idx * p.stride_rawv
                      + static_cast<int64_t>(i_hv) * L * kHeadV;

        for (int s = 0; s < S; ++s) {
            float df = 0.0f;
            for (int j = 0; j <= s; ++j) {
                df = fmaf(u_buf.dh.dh_q[0][tid][j], s_F[j][s], df);
            }
            float o_val = fmaf(s_expG[s], s_hw_q[tid][s], df);
            p.out[(bos + s) * p.stride_o + static_cast<int64_t>(i_hv) * kHeadV + v_col] =
                __float2bfloat16_rn(o_val);

            if (wp + s < L) {
                int32_t phys_spec = (base + wp + s) & mask_L;
                float d_val = u_buf.dh.dh_q[0][tid][s];
                RingT d_hi = from_f32<RingT>(d_val);
                d_head[static_cast<int64_t>(phys_spec) * kHeadV + v_col] = d_hi;
                if (p.store_mode == 1) {
                    float d_res = d_val - to_f32(d_hi);
                    rv_head[static_cast<int64_t>(phys_spec) * kHeadV + v_col] =
                        __float2bfloat16_rn(d_res);
                } else if (p.store_mode == 2) {
                    bf16 v_raw = p.v[(bos + s) * p.stride_v + static_cast<int64_t>(i_hv) * kHeadV + v_col];
                    rv_head[static_cast<int64_t>(phys_spec) * kHeadV + v_col] = v_raw;
                }
            }
        }
    }
}

// ===========================================================================
// KERNEL 2: Standard Recurrent GDN Target-Verify (SM120/SM121 AOT PDL)
// Replaces `fused_sigmoid_gating_delta_rule_update` (non-ReplaySSM verify:
// dense `intermediate_states_buffer`, lossless `(u, k, g)` tuples, or update).
//
// 100% in-register recurrence: each warp owns 4 V-rows, each lane owns 4 K-cols
// (`32 * 4 = 128` exact!), S[4][4] = 16 FP32 regs/thread, ZERO SMEM, ZERO spills!
// ===========================================================================
struct RecurrentVerifyArgs {
    const bf16* q;
    const bf16* k;
    const bf16* v;
    const bf16* a;
    const bf16* b;
    const void* A_log;
    const void* dt_bias;
    bf16* out;
    void* h0;
    const void* h0_indices;
    const void* cu_seqlens;
    void* inter_buf;
    const void* inter_indices;
    float* u_buf;
    float* k_buf;
    float* g_buf;
    int64_t stride_q, stride_k, stride_v, stride_a, stride_b;
    int64_t stride_h0;
    int64_t stride_inter_slot, stride_inter_step;
    int64_t stride_u_slot, stride_u_step;
    int64_t stride_kb_slot, stride_kb_step;
    int64_t stride_gb_slot, stride_gb_step;
    float scale, softplus_beta, softplus_threshold;
    int32_t N, T_all, H, HV;
    bool use_initial_state;
    bool is_varlen;
    bool use_qk_l2norm;
    bool disable_state_update;
    bool round_beta_bf16;
    bool h0_idx_i64, qsl_i64, inter_idx_i64, alog_bf16, dtb_bf16;
    bool pdl;
};

// kCacheMode: 0 = none, 1 = dense intermediate_states_buffer, 2 = lossless (u, k, g) tuples
template <int kWarps, int kCacheMode, typename StateT, typename InterT>
__global__ void __launch_bounds__(kWarps * 32, 4) gdn_recurrent_verify_kernel(
    const __grid_constant__ RecurrentVerifyArgs p) {
    constexpr int kRowsPerWarp = 4;
    constexpr int kBV = kWarps * kRowsPerWarp;  // 16 (4 warps) or 32 (8 warps)

    const int i_v = blockIdx.x;
    const int i_n = blockIdx.y;
    const int i_hv = blockIdx.z;
    const int i_h = i_hv / (p.HV / p.H);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_row0 = i_v * kBV + warp * kRowsPerWarp;
    const int k_col0 = lane * 4;

    // Pre-wait: ONLY read static layer weights A_log[i_hv], dt_bias[i_hv]!
    const float A_log_val = load_param_f32(p.A_log, p.alog_bf16, i_hv);
    const float dt_bias_val = load_param_f32(p.dt_bias, p.dtb_bf16, i_hv);
    const float neg_exp_A = -expf(A_log_val);

    // STRICT PDL L1 COHERENCE: wait BEFORE reading any dynamic tensor!
    pdl_wait(p.pdl);
    pdl_trigger(p.pdl);

    int64_t bos, eos;
    if (p.is_varlen) {
        bos = load_index(p.cu_seqlens, p.qsl_i64, i_n);
        eos = load_index(p.cu_seqlens, p.qsl_i64, i_n + 1);
    } else {
        bos = static_cast<int64_t>(i_n) * p.T_all;
        eos = bos + p.T_all;
    }
    const int64_t steps = eos - bos;

    // Clear CUDA-graph varlen padding tail on the last sequence (matching Triton exactly)
    if (p.is_varlen && i_n == p.N - 1) {
        if (lane < kRowsPerWarp) {
            for (int64_t pt = eos; pt < p.T_all; ++pt) {
                p.out[(pt * p.HV + i_hv) * kHeadV + v_row0 + lane] = __float2bfloat16_rn(0.0f);
            }
        }
    }

    // Load initial state S[4][4] ONCE into FP32 registers (16 regs/thread!)
    float S0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float S1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float S2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float S3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int64_t h0_idx = -1;
    StateT* h0_base = nullptr;
    if (p.use_initial_state) {
        h0_idx = load_index(p.h0_indices, p.h0_idx_i64, i_n);
        if (h0_idx >= 0) {
            h0_base = static_cast<StateT*>(p.h0)
                    + h0_idx * p.stride_h0
                    + static_cast<int64_t>(i_hv) * kHeadV * kHeadK
                    + static_cast<int64_t>(v_row0) * kHeadK
                    + k_col0;
            float4 r0 = ld_vec4_l2(h0_base);
            float4 r1 = ld_vec4_l2(h0_base + kHeadK);
            float4 r2 = ld_vec4_l2(h0_base + 2 * kHeadK);
            float4 r3 = ld_vec4_l2(h0_base + 3 * kHeadK);
            S0[0] = r0.x; S0[1] = r0.y; S0[2] = r0.z; S0[3] = r0.w;
            S1[0] = r1.x; S1[1] = r1.y; S1[2] = r1.z; S1[3] = r1.w;
            S2[0] = r2.x; S2[1] = r2.y; S2[2] = r2.z; S2[3] = r2.w;
            S3[0] = r3.x; S3[1] = r3.y; S3[2] = r3.z; S3[3] = r3.w;
        }
    }

    int64_t cache_idx = -1;
    if constexpr (kCacheMode != 0) {
        cache_idx = load_index(p.inter_indices, p.inter_idx_i64, i_n);
    }

    // Main recurrent step loop — 100% IN REGISTERS!
    for (int64_t t = 0; t < steps; ++t) {
        const int64_t tok = bos + t;

        // Vectorized loads of q_t, k_t (4 BF16s per lane -> exact K=128!)
        const bf16* qp = p.q + tok * p.stride_q + static_cast<int64_t>(i_h) * kHeadK + k_col0;
        const bf16* kp = p.k + tok * p.stride_k + static_cast<int64_t>(i_h) * kHeadK + k_col0;
        float4 qv = unpack_bf16x4(ld_u2_g(qp));
        float4 kv = unpack_bf16x4(ld_u2_g(kp));

        // Load 4 V-rows for this warp (1 single 64-bit load in lane 0, broadcast via shfl!)
        uint2 v_raw = (lane == 0)
            ? ld_u2_g(p.v + tok * p.stride_v + static_cast<int64_t>(i_hv) * kHeadV + v_row0)
            : make_uint2(0u, 0u);
        v_raw.x = __shfl_sync(0xffffffffu, v_raw.x, 0);
        v_raw.y = __shfl_sync(0xffffffffu, v_raw.y, 0);
        float4 vv = unpack_bf16x4(v_raw);

        // Scalar gate a_t, b_t (loaded by lane 0, broadcast)
        float a_val = (lane == 0) ? __bfloat162float(p.a[tok * p.stride_a + i_hv]) : 0.0f;
        float b_val = (lane == 0) ? __bfloat162float(p.b[tok * p.stride_b + i_hv]) : 0.0f;
        a_val = __shfl_sync(0xffffffffu, a_val, 0);
        b_val = __shfl_sync(0xffffffffu, b_val, 0);

        float x_val = a_val + dt_bias_val;
        float sp_val = softplus_beta_f32(x_val, p.softplus_beta, p.softplus_threshold);
        float g_val = neg_exp_A * sp_val;
        float decay = expf(g_val);
        float beta_val = sigmoid_f32(b_val);
        if (p.round_beta_bf16) {
            beta_val = __bfloat162float(__float2bfloat16_rn(beta_val));
        }

        if (p.use_qk_l2norm) {
            float qsq = dot4(qv, qv);
            float ksq = dot4(kv, kv);
            warp_sum2(qsq, ksq);
            float qrn = rsqrtf(qsq + 1e-6f) * p.scale;
            float krn = rsqrtf(ksq + 1e-6f);
            qv.x *= qrn; qv.y *= qrn; qv.z *= qrn; qv.w *= qrn;
            kv.x *= krn; kv.y *= krn; kv.z *= krn; kv.w *= krn;
        } else {
            qv.x *= p.scale; qv.y *= p.scale; qv.z *= p.scale; qv.w *= p.scale;
        }

        // 1. Decay state S *= exp(g) & compute v_pred = sum_k(S * k)
        float vp0 = 0.0f, vp1 = 0.0f, vp2 = 0.0f, vp3 = 0.0f;
        const float kf[4] = {kv.x, kv.y, kv.z, kv.w};
        const float qf[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            S0[j] *= decay; vp0 = fmaf(S0[j], kf[j], vp0);
            S1[j] *= decay; vp1 = fmaf(S1[j], kf[j], vp1);
            S2[j] *= decay; vp2 = fmaf(S2[j], kf[j], vp2);
            S3[j] *= decay; vp3 = fmaf(S3[j], kf[j], vp3);
        }
        warp_sum4(vp0, vp1, vp2, vp3);

        // 2. Delta u = (v - v_pred) * beta
        const float d0 = (vv.x - vp0) * beta_val;
        const float d1 = (vv.y - vp1) * beta_val;
        const float d2 = (vv.z - vp2) * beta_val;
        const float d3 = (vv.w - vp3) * beta_val;

        // 3. Rank-1 state update S += delta * k & compute output o = sum_k(S * q)
        float oo0 = 0.0f, oo1 = 0.0f, oo2 = 0.0f, oo3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            S0[j] = fmaf(d0, kf[j], S0[j]); oo0 = fmaf(S0[j], qf[j], oo0);
            S1[j] = fmaf(d1, kf[j], S1[j]); oo1 = fmaf(S1[j], qf[j], oo1);
            S2[j] = fmaf(d2, kf[j], S2[j]); oo2 = fmaf(S2[j], qf[j], oo2);
            S3[j] = fmaf(d3, kf[j], S3[j]); oo3 = fmaf(S3[j], qf[j], oo3);
        }
        warp_sum4(oo0, oo1, oo2, oo3);

        // 4. Store 4 BF16 outputs in ONE 64-bit transaction from lane 0!
        if (lane == 0) {
            bf16* op = p.out + (tok * p.HV + i_hv) * kHeadV + v_row0;
            st_u2_g(op, pack_bf16x4(oo0, oo1, oo2, oo3));
        }

        // 5. Optional streaming snapshot / lossless tuple stores (zero L1 pollution!)
        if constexpr (kCacheMode == 1) {
            if (cache_idx >= 0) {
                InterT* c_base = static_cast<InterT*>(p.inter_buf)
                               + cache_idx * p.stride_inter_slot
                               + t * p.stride_inter_step
                               + static_cast<int64_t>(i_hv) * kHeadV * kHeadK
                               + static_cast<int64_t>(v_row0) * kHeadK
                               + k_col0;
                st_vec4_cs(c_base, make_float4(S0[0], S0[1], S0[2], S0[3]));
                st_vec4_cs(c_base + kHeadK, make_float4(S1[0], S1[1], S1[2], S1[3]));
                st_vec4_cs(c_base + 2 * kHeadK, make_float4(S2[0], S2[1], S2[2], S2[3]));
                st_vec4_cs(c_base + 3 * kHeadK, make_float4(S3[0], S3[1], S3[2], S3[3]));
            }
        } else if constexpr (kCacheMode == 2) {
            if (cache_idx >= 0) {
                if (lane == 0) {
                    float* u_ptr = p.u_buf
                                 + cache_idx * p.stride_u_slot
                                 + t * p.stride_u_step
                                 + static_cast<int64_t>(i_hv) * kHeadV
                                 + v_row0;
                    st_f4_cs(u_ptr, make_float4(d0, d1, d2, d3));
                }
                if (i_v == 0 && warp == 0) {
                    float* k_ptr = p.k_buf
                                 + cache_idx * p.stride_kb_slot
                                 + t * p.stride_kb_step
                                 + static_cast<int64_t>(i_hv) * kHeadK
                                 + k_col0;
                    st_f4_cs(k_ptr, kv);
                    if (lane == 0) {
                        float* g_ptr = p.g_buf
                                     + cache_idx * p.stride_gb_slot
                                     + t * p.stride_gb_step
                                     + i_hv;
                        *g_ptr = g_val;
                    }
                }
            }
        }
    }

    // 6. Optional final state writeback
    if (!p.disable_state_update && p.use_initial_state && h0_idx >= 0) {
        st_vec4_g(h0_base, make_float4(S0[0], S0[1], S0[2], S0[3]));
        st_vec4_g(h0_base + kHeadK, make_float4(S1[0], S1[1], S1[2], S1[3]));
        st_vec4_g(h0_base + 2 * kHeadK, make_float4(S2[0], S2[1], S2[2], S2[3]));
        st_vec4_g(h0_base + 3 * kHeadK, make_float4(S3[0], S3[1], S3[2], S3[3]));
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------
template <int kBV, int kMaxS, int kMaxL>
void dispatch_replayssm_dtypes(
    cudaStream_t stream,
    dim3 grid,
    const ReplaySSMArgs& args,
    bool state_fp32,
    bool ring_fp32) {
    if (!state_fp32 && !ring_fp32) {
        launch_pdl(stream, grid, dim3(128), 0, args.pdl,
                   gdn_replayssm_verify_kernel<kBV, kMaxS, kMaxL, bf16, bf16>, args);
    } else if (state_fp32 && !ring_fp32) {
        launch_pdl(stream, grid, dim3(128), 0, args.pdl,
                   gdn_replayssm_verify_kernel<kBV, kMaxS, kMaxL, float, bf16>, args);
    } else if (state_fp32 && ring_fp32) {
        launch_pdl(stream, grid, dim3(128), 0, args.pdl,
                   gdn_replayssm_verify_kernel<kBV, kMaxS, kMaxL, float, float>, args);
    } else {
        launch_pdl(stream, grid, dim3(128), 0, args.pdl,
                   gdn_replayssm_verify_kernel<kBV, kMaxS, kMaxL, bf16, float>, args);
    }
}

template <int kWarps, int kCacheMode>
void dispatch_recurrent_dtypes(
    cudaStream_t stream,
    dim3 grid,
    const RecurrentVerifyArgs& args,
    bool state_fp32,
    bool inter_fp32) {
    dim3 block(kWarps * 32);
    if constexpr (kCacheMode == 1) {
        if (!state_fp32 && !inter_fp32) {
            launch_pdl(stream, grid, block, 0, args.pdl,
                       gdn_recurrent_verify_kernel<kWarps, 1, bf16, bf16>, args);
        } else if (state_fp32 && inter_fp32) {
            launch_pdl(stream, grid, block, 0, args.pdl,
                       gdn_recurrent_verify_kernel<kWarps, 1, float, float>, args);
        } else if (state_fp32 && !inter_fp32) {
            launch_pdl(stream, grid, block, 0, args.pdl,
                       gdn_recurrent_verify_kernel<kWarps, 1, float, bf16>, args);
        } else {
            launch_pdl(stream, grid, block, 0, args.pdl,
                       gdn_recurrent_verify_kernel<kWarps, 1, bf16, float>, args);
        }
    } else {
        if (!state_fp32) {
            launch_pdl(stream, grid, block, 0, args.pdl,
                       gdn_recurrent_verify_kernel<kWarps, kCacheMode, bf16, bf16>, args);
        } else {
            launch_pdl(stream, grid, block, 0, args.pdl,
                       gdn_recurrent_verify_kernel<kWarps, kCacheMode, float, float>, args);
        }
    }
}

}  // namespace qf_gdn_verify_sm120

// ---------------------------------------------------------------------------
// Public PyTorch C++ bindings
// ---------------------------------------------------------------------------
at::Tensor gdn_replayssm_verify_sm120(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& checkpoint_state,
    const at::Tensor& d_cache,
    const at::Tensor& k_cache,
    const at::Tensor& g_cache,
    const c10::optional<at::Tensor>& rawv_cache,
    const c10::optional<at::Tensor>& rawk_cache,
    const c10::optional<at::Tensor>& beta_cache,
    const at::Tensor& out,
    const at::Tensor& query_start_loc,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& replay_indices,
    const at::Tensor& write_pos,
    const at::Tensor& cache_base,
    const at::Tensor& is_flush,
    double scale,
    int64_t max_spec_len,
    bool use_qk_l2norm,
    int64_t null_block_id,
    bool pdl) {
    using namespace qf_gdn_verify_sm120;
    const at::cuda::OptionalCUDAGuard guard(q.device());

    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16, "q must be CUDA BF16");
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16, "k/v must be BF16");
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "a/b must be BF16");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must be BF16");
    TORCH_CHECK(q.size(2) == kHeadK && k.size(2) == kHeadK && v.size(2) == kHeadV, "K=128, V=128 required");

    const int32_t B = static_cast<int32_t>(query_start_loc.size(0) - 1);
    const int32_t H = static_cast<int32_t>(q.size(1));
    const int32_t HV = static_cast<int32_t>(v.size(1));
    const int32_t L = static_cast<int32_t>(d_cache.size(2));
    TORCH_CHECK(HV % H == 0, "HV must be divisible by H");
    TORCH_CHECK(L > 0 && (L & (L - 1)) == 0 && L <= 64, "L must be power-of-2 <= 64");
    TORCH_CHECK(max_spec_len >= 1 && max_spec_len <= 16, "max_spec_len must be in [1, 16]");
    if (B <= 0) return out;

    const bool state_fp32 = checkpoint_state.scalar_type() == at::kFloat;
    const bool ring_fp32 = d_cache.scalar_type() == at::kFloat;
    TORCH_CHECK(state_fp32 || checkpoint_state.scalar_type() == at::kBFloat16, "checkpoint_state must be BF16/FP32");
    TORCH_CHECK(d_cache.scalar_type() == k_cache.scalar_type(), "d_cache and k_cache dtypes must match");
    TORCH_CHECK(ring_fp32 || d_cache.scalar_type() == at::kBFloat16, "ring cache must be BF16/FP32");

    int32_t store_mode = 0;
    if (rawv_cache.has_value() && rawk_cache.has_value()) {
        store_mode = beta_cache.has_value() ? 2 : 1;
    }

    ReplaySSMArgs args{};
    args.q = reinterpret_cast<const bf16*>(q.data_ptr());
    args.k = reinterpret_cast<const bf16*>(k.data_ptr());
    args.v = reinterpret_cast<const bf16*>(v.data_ptr());
    args.a = reinterpret_cast<const bf16*>(a.data_ptr());
    args.b = reinterpret_cast<const bf16*>(b.data_ptr());
    args.A_log = A_log.data_ptr();
    args.dt_bias = dt_bias.data_ptr();
    args.out = reinterpret_cast<bf16*>(out.data_ptr());
    args.h0 = checkpoint_state.data_ptr();
    args.d_cache = d_cache.data_ptr();
    args.k_cache = k_cache.data_ptr();
    args.g_cache = g_cache.data_ptr<float>();
    args.rawv_cache = (store_mode != 0) ? rawv_cache->data_ptr() : nullptr;
    args.rawk_cache = (store_mode != 0) ? rawk_cache->data_ptr() : nullptr;
    args.beta_cache = (store_mode == 2) ? beta_cache->data_ptr<float>() : nullptr;
    args.qsl = query_start_loc.data_ptr();
    args.state_idx = ssm_state_indices.data_ptr();
    args.replay_idx = replay_indices.data_ptr();
    args.write_pos = write_pos.data_ptr<int32_t>();
    args.cache_base = cache_base.data_ptr<int32_t>();
    args.is_flush = is_flush.data_ptr<int8_t>();

    args.stride_q = q.stride(0);
    args.stride_k = k.stride(0);
    args.stride_v = v.stride(0);
    args.stride_a = a.stride(0);
    args.stride_b = b.stride(0);
    args.stride_o = out.stride(0);
    args.stride_h0 = checkpoint_state.stride(0);
    args.stride_d = d_cache.stride(0);
    args.stride_kc = k_cache.stride(0);
    args.stride_g = g_cache.stride(0);
    args.stride_rawv = (store_mode != 0) ? rawv_cache->stride(0) : 0;
    args.stride_rawk = (store_mode != 0) ? rawk_cache->stride(0) : 0;
    args.stride_beta = (store_mode == 2) ? beta_cache->stride(0) : 0;
    args.stride_qsl = query_start_loc.stride(0);
    args.stride_si = ssm_state_indices.stride(0);
    args.stride_ri = replay_indices.stride(0);
    args.stride_wp = write_pos.stride(0);
    args.stride_cb = cache_base.stride(0);
    args.stride_fl = is_flush.stride(0);

    args.scale = static_cast<float>(scale);
    args.H = H;
    args.HV = HV;
    args.L = L;
    args.null_block_id = static_cast<int32_t>(null_block_id);
    args.store_mode = store_mode;
    args.use_qk_l2norm = use_qk_l2norm;
    args.qsl_i64 = query_start_loc.scalar_type() == at::kLong;
    args.si_i64 = ssm_state_indices.scalar_type() == at::kLong;
    args.ri_i64 = replay_indices.scalar_type() == at::kLong;
    args.alog_bf16 = A_log.scalar_type() == at::kBFloat16;
    args.dtb_bf16 = dt_bias.scalar_type() == at::kBFloat16;
    args.pdl = pdl;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // BV=16 (8 V-splits) fills all 188 SMs at B=1..4; BV=32 (4 V-splits) halves redundant k_hist/q/k loads at larger B.
    const bool use_bv16 = (B * HV <= 128);
    const int bv = use_bv16 ? 16 : 32;
    dim3 grid(kHeadV / bv, B, HV);

    if (use_bv16) {
        if (max_spec_len <= 4) {
            dispatch_replayssm_dtypes<16, 4, 64>(stream, grid, args, state_fp32, ring_fp32);
        } else if (max_spec_len <= 8) {
            dispatch_replayssm_dtypes<16, 8, 64>(stream, grid, args, state_fp32, ring_fp32);
        } else {
            dispatch_replayssm_dtypes<16, 16, 64>(stream, grid, args, state_fp32, ring_fp32);
        }
    } else {
        if (max_spec_len <= 4) {
            dispatch_replayssm_dtypes<32, 4, 64>(stream, grid, args, state_fp32, ring_fp32);
        } else if (max_spec_len <= 8) {
            dispatch_replayssm_dtypes<32, 8, 64>(stream, grid, args, state_fp32, ring_fp32);
        } else {
            dispatch_replayssm_dtypes<32, 16, 64>(stream, grid, args, state_fp32, ring_fp32);
        }
    }
    return out;
}

at::Tensor gdn_recurrent_verify_sm120(
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& a,
    const at::Tensor& b,
    const c10::optional<at::Tensor>& initial_state_source,
    const c10::optional<at::Tensor>& initial_state_indices,
    const c10::optional<at::Tensor>& cu_seqlens,
    const c10::optional<at::Tensor>& intermediate_states_buffer,
    const c10::optional<at::Tensor>& intermediate_state_indices,
    const c10::optional<at::Tensor>& u_states_buffer,
    const c10::optional<at::Tensor>& k_states_buffer,
    const c10::optional<at::Tensor>& g_states_buffer,
    double scale,
    double softplus_beta,
    double softplus_threshold,
    bool use_qk_l2norm,
    bool disable_state_update,
    bool round_beta_bf16,
    bool pdl) {
    using namespace qf_gdn_verify_sm120;
    const at::cuda::OptionalCUDAGuard guard(q.device());

    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16, "q must be CUDA BF16");
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16, "k/v must be BF16");
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "a/b must be BF16");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q/k/v must be 4D [B, T, H, D]");
    TORCH_CHECK(q.size(3) == kHeadK && k.size(3) == kHeadK && v.size(3) == kHeadV, "K=128, V=128 required");

    const int32_t B_in = static_cast<int32_t>(k.size(0));
    const int32_t T_all = static_cast<int32_t>(k.size(1));
    const int32_t H = static_cast<int32_t>(k.size(2));
    const int32_t HV = static_cast<int32_t>(v.size(2));
    TORCH_CHECK(HV % H == 0, "HV must be divisible by H");

    const bool is_varlen = cu_seqlens.has_value();
    const int32_t N = is_varlen ? static_cast<int32_t>(cu_seqlens->size(0) - 1) : B_in;

    at::Tensor out = at::empty(v.sizes(), v.options());
    if (N <= 0 || T_all <= 0) return out;

    const bool has_h0 = initial_state_source.has_value() && initial_state_indices.has_value();
    const bool has_inter = intermediate_states_buffer.has_value() && intermediate_state_indices.has_value();
    const bool has_tuples = u_states_buffer.has_value() && k_states_buffer.has_value()
                         && g_states_buffer.has_value() && intermediate_state_indices.has_value();
    TORCH_CHECK(!(has_inter && has_tuples), "cannot enable both dense intermediate states and lossless tuples");

    const bool state_fp32 = !has_h0 || (initial_state_source->scalar_type() == at::kFloat);
    const bool inter_fp32 = !has_inter || (intermediate_states_buffer->scalar_type() == at::kFloat);

    RecurrentVerifyArgs args{};
    args.q = reinterpret_cast<const bf16*>(q.data_ptr());
    args.k = reinterpret_cast<const bf16*>(k.data_ptr());
    args.v = reinterpret_cast<const bf16*>(v.data_ptr());
    args.a = reinterpret_cast<const bf16*>(a.data_ptr());
    args.b = reinterpret_cast<const bf16*>(b.data_ptr());
    args.A_log = A_log.data_ptr();
    args.dt_bias = dt_bias.data_ptr();
    args.out = reinterpret_cast<bf16*>(out.data_ptr());
    args.h0 = has_h0 ? initial_state_source->data_ptr() : nullptr;
    args.h0_indices = has_h0 ? initial_state_indices->data_ptr() : nullptr;
    args.cu_seqlens = is_varlen ? cu_seqlens->data_ptr() : nullptr;
    args.inter_buf = has_inter ? intermediate_states_buffer->data_ptr() : nullptr;
    args.inter_indices = (has_inter || has_tuples) ? intermediate_state_indices->data_ptr() : nullptr;
    args.u_buf = has_tuples ? u_states_buffer->data_ptr<float>() : nullptr;
    args.k_buf = has_tuples ? k_states_buffer->data_ptr<float>() : nullptr;
    args.g_buf = has_tuples ? g_states_buffer->data_ptr<float>() : nullptr;

    args.stride_q = q.stride(1);
    args.stride_k = k.stride(1);
    args.stride_v = v.stride(1);
    args.stride_a = (a.dim() == 4) ? a.stride(1) : a.stride(a.dim() - 2);
    args.stride_b = b.stride(b.dim() - 2);
    args.stride_h0 = has_h0 ? initial_state_source->stride(0) : 0;
    args.stride_inter_slot = has_inter ? intermediate_states_buffer->stride(0) : 0;
    args.stride_inter_step = has_inter ? intermediate_states_buffer->stride(1) : 0;
    args.stride_u_slot = has_tuples ? u_states_buffer->stride(0) : 0;
    args.stride_u_step = has_tuples ? u_states_buffer->stride(1) : 0;
    args.stride_kb_slot = has_tuples ? k_states_buffer->stride(0) : 0;
    args.stride_kb_step = has_tuples ? k_states_buffer->stride(1) : 0;
    args.stride_gb_slot = has_tuples ? g_states_buffer->stride(0) : 0;
    args.stride_gb_step = has_tuples ? g_states_buffer->stride(1) : 0;

    args.scale = static_cast<float>(scale);
    args.softplus_beta = static_cast<float>(softplus_beta);
    args.softplus_threshold = static_cast<float>(softplus_threshold);
    args.N = N;
    args.T_all = T_all;
    args.H = H;
    args.HV = HV;
    args.use_initial_state = has_h0;
    args.is_varlen = is_varlen;
    args.use_qk_l2norm = use_qk_l2norm;
    args.disable_state_update = disable_state_update;
    args.round_beta_bf16 = round_beta_bf16;
    args.h0_idx_i64 = has_h0 && (initial_state_indices->scalar_type() == at::kLong);
    args.qsl_i64 = is_varlen && (cu_seqlens->scalar_type() == at::kLong);
    args.inter_idx_i64 = (has_inter || has_tuples) && (intermediate_state_indices->scalar_type() == at::kLong);
    args.alog_bf16 = A_log.scalar_type() == at::kBFloat16;
    args.dtb_bf16 = dt_bias.scalar_type() == at::kBFloat16;
    args.pdl = pdl;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool use_bv16 = (N * HV <= 128);
    const int bv = use_bv16 ? 16 : 32;
    dim3 grid(kHeadV / bv, N, HV);

    if (use_bv16) {
        if (has_inter) {
            dispatch_recurrent_dtypes<4, 1>(stream, grid, args, state_fp32, inter_fp32);
        } else if (has_tuples) {
            dispatch_recurrent_dtypes<4, 2>(stream, grid, args, state_fp32, false);
        } else {
            dispatch_recurrent_dtypes<4, 0>(stream, grid, args, state_fp32, false);
        }
    } else {
        if (has_inter) {
            dispatch_recurrent_dtypes<8, 1>(stream, grid, args, state_fp32, inter_fp32);
        } else if (has_tuples) {
            dispatch_recurrent_dtypes<8, 2>(stream, grid, args, state_fp32, false);
        } else {
            dispatch_recurrent_dtypes<8, 0>(stream, grid, args, state_fp32, false);
        }
    }
    return out;
}
