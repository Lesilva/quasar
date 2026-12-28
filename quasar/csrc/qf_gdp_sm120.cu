// SPDX-License-Identifier: Apache-2.0
// Quasar v0.43.0 Track 3: SM120/SM121 AOT CUDA PDL Fused GDP Decode & Verify
// (replaces `prepare_gdp` + `gdp_decode_triton` / `gdp_verify_triton` across all 32 GDP layers
// of Mistral 5 / NemoChonk-Nano-95B).
//
// Architecture (zero SMEM, zero __syncthreads(), zero register spills, 100% CUDA-Graph safe):
//   Stage 1 (`gdp_prep_kernel`, grid=(batch, num_heads), 8 warps = 256 threads):
//     - Each head h owns a completely disjoint 704-channel slice of `conv_dim = 16896`
//       (V[0..N-1]: N*64, K[0..N-1]: N*128, Q: 128).
//     - Warps 0..N-1 compute width-4 causal conv1d + SiLU for V[0..N-1], update `conv_states`
//       and optional verify `window` (supporting both dedup and non-dedup strides) bit-identically
//       to `prepare_gdp` (BF16-rounded tap products, FP32 sum).
//     - Warps N..2N-1 compute conv1d + SiLU + register warp-shuffle L2-norm for K[0..N-1]
//       (eliminating 8x redundant L2-norms across V-tiles in downstream state update!),
//       writing float4-aligned FP32 normalized keys to persistent L2-resident scratch.
//     - Warp 2N computes conv1d + SiLU + register warp-shuffle L2-norm * scale for Q.
//     - Warp 2N+1 (lane 0) computes FP32 decay `alpha = exp(-exp(A_log) * softplus(a + dt_bias))`
//       (with optional `decay_upper` clamp) and `beta = sigmoid(b)` for all `steps`.
//     - Issues `griddepcontrol.launch_dependents` upon completion.
//
//   Stage 2 (`gdp_state_kernel`, grid=(batch, num_heads, V/8), 4 warps = 128 threads):
//     - Each CTA covers BV=8 rows of V (at B=1, H=24 -> 192 CTAs saturating all 188 SM120 SMs!).
//     - Each warp covers 2 V-rows * ALL 128 K-cols (32 lanes * float4 = 512B coalesced row!).
//     - PRE-LOADS `ssm_states[slot]` (`float4` x 2 per lane = 8 regs!) BEFORE `pdl_wait()`,
//       overlapping the 768 KB/req HBM state read with `gdp_prep_kernel`'s conv1d + L2-norm!
//     - After `pdl_wait()`, reads pre-normalized K, Q, V, alpha, beta directly from L2 cache
//       (0.26 MB at B=1 S=4 -> 100% L2 hit!), performs N Householder rank-1 updates via 5-op
//       warp-shuffle dot products (0 SMEM, 0 __syncthreads()), writes BF16 `out`, and stores
//       updated FP32 state back to `ssm_states` (decode) or `scratch` via `st.global.cs.v4.f32`
//       L2-preserving streaming stores (verify).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace qf_gdp_sm120 {

using bf16 = __nv_bfloat16;

constexpr int kHeadK = 128;
constexpr int kMaxHouseholder = 3;
constexpr int kMaxSteps = 8;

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

__device__ __forceinline__ int64_t load_index(const void* ptr, bool is_i64, int idx) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ float4 load_f4(const float* p) {
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void store_f4(float* p, float4 v) {
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ void store_f4_cs(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Match prepare_gdp / causal_conv1d_update tap arithmetic: BF16 product -> FP32 accumulate -> SiLU -> BF16 round.
__device__ __forceinline__ float conv4_step_bf16(
    bf16& s0, bf16& s1, bf16& s2, bf16 x, bf16 w0, bf16 w1, bf16 w2, bf16 w3) {
    float acc = __bfloat162float(__hmul(s0, w0));
    acc += __bfloat162float(__hmul(s1, w1));
    acc += __bfloat162float(__hmul(s2, w2));
    acc += __bfloat162float(__hmul(x, w3));
    s0 = s1;
    s1 = s2;
    s2 = x;
    float silu = acc / (1.0f + expf(-acc));
    return __bfloat162float(__float2bfloat16_rn(silu));
}

// ============================================================================
// Stage 1: Fused Conv1d (width=4) + SiLU + L2-Norm(Q, K) + Gates(alpha, beta)
// Grid: (batch, num_heads), Block: 256 threads (8 warps for N=3; unused warps exit).
// ============================================================================
template <int kN, bool kHasWindow, bool kDedup, bool kPdl>
__global__ void __launch_bounds__(256) gdp_prep_kernel(
    const bf16* __restrict__ mixed_qkv,
    const bf16* __restrict__ a_in,
    const bf16* __restrict__ b_in,
    const bf16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ decay_upper,  // nullable
    bf16* __restrict__ conv_states,
    const void* __restrict__ cache_indices,
    bool slots_i64,
    bf16* __restrict__ window,
    const void* __restrict__ window_rows,
    bool win_rows_i64,
    float* __restrict__ q_buf,      // [tokens, H, 128]
    float* __restrict__ k_buf,      // [tokens, N, H, 128]
    float* __restrict__ v_buf,      // [tokens, N, H, V]
    float* __restrict__ alpha_buf,  // [tokens, H]
    float* __restrict__ beta_buf,   // [tokens, N, H]
    int64_t stride_x,
    int64_t stride_a,
    int64_t stride_b,
    int64_t w_sc,
    int64_t w_sw,
    int64_t ss,
    int64_t sc,
    int64_t st,
    int64_t ws,
    int64_t wt,
    int64_t wc,
    int64_t ww,
    int num_heads,
    int head_v_dim,
    int steps,
    float q_scale) {
    const int seq = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    pdl_wait(kPdl);

    const int64_t slot = load_index(cache_indices, slots_i64, seq);
    if (slot < 0) {
        pdl_trigger(kPdl);
        return;
    }

    const int64_t win_row = kHasWindow ? load_index(window_rows, win_rows_i64, seq) : 0;
    const int v_dim_total = kN * num_heads * head_v_dim;
    const int k_dim_total = kN * num_heads * kHeadK;

    if (warp < kN) {
        const int j = warp;
        const int c_base = (j * num_heads + h) * head_v_dim;
        for (int v_off = lane; v_off < head_v_dim; v_off += 32) {
            const int c = c_base + v_off;
            bf16* st_ptr = conv_states + slot * ss + static_cast<int64_t>(c) * sc;
            bf16 s0 = st_ptr[0];
            bf16 s1 = st_ptr[st];
            bf16 s2 = st_ptr[2 * st];
            const bf16* wp = conv_w + static_cast<int64_t>(c) * w_sc;
            const bf16 w0 = wp[0];
            const bf16 w1 = wp[w_sw];
            const bf16 w2 = wp[2 * w_sw];
            const bf16 w3 = wp[3 * w_sw];

            bf16* w_base = nullptr;
            if constexpr (kHasWindow) {
                w_base = window + win_row * ws + static_cast<int64_t>(c) * wc;
                if constexpr (kDedup) {
                    w_base[0] = s1;
                    w_base[ww] = s2;
                }
            }

            for (int step = 0; step < steps; ++step) {
                const int tok = seq * steps + step;
                const bf16 xv = mixed_qkv[static_cast<int64_t>(tok) * stride_x + c];
                const float y = conv4_step_bf16(s0, s1, s2, xv, w0, w1, w2, w3);
                if constexpr (kHasWindow) {
                    if constexpr (!kDedup) {
                        w_base[step * wt] = s0;
                        w_base[step * wt + ww] = s1;
                    }
                    w_base[step * wt + 2 * ww] = s2;
                }
                v_buf[(static_cast<int64_t>(tok) * kN + j) * (num_heads * head_v_dim) +
                      h * head_v_dim + v_off] = y;
            }
            st_ptr[0] = s0;
            st_ptr[st] = s1;
            st_ptr[2 * st] = s2;
        }
    } else if (warp < 2 * kN + 1) {
        const bool is_q = (warp == 2 * kN);
        const int j = is_q ? 0 : (warp - kN);
        const int c_base = is_q
                               ? (v_dim_total + k_dim_total + h * kHeadK)
                               : (v_dim_total + (j * num_heads + h) * kHeadK);
        const int k0 = lane * 4;

        bf16 s0[4], s1[4], s2[4];
        bf16 w0[4], w1[4], w2[4], w3[4];
        bf16* st_ptr[4];
        bf16* w_base[4];

#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = c_base + k0 + u;
            st_ptr[u] = conv_states + slot * ss + static_cast<int64_t>(c) * sc;
            s0[u] = st_ptr[u][0];
            s1[u] = st_ptr[u][st];
            s2[u] = st_ptr[u][2 * st];
            const bf16* wp = conv_w + static_cast<int64_t>(c) * w_sc;
            w0[u] = wp[0];
            w1[u] = wp[w_sw];
            w2[u] = wp[2 * w_sw];
            w3[u] = wp[3 * w_sw];
            if constexpr (kHasWindow) {
                w_base[u] = window + win_row * ws + static_cast<int64_t>(c) * wc;
                if constexpr (kDedup) {
                    w_base[u][0] = s1[u];
                    w_base[u][ww] = s2[u];
                }
            }
        }

        for (int step = 0; step < steps; ++step) {
            const int tok = seq * steps + step;
            const bf16* x_row = mixed_qkv + static_cast<int64_t>(tok) * stride_x + c_base + k0;
            uint2 x_raw = *reinterpret_cast<const uint2*>(x_row);
            const bf16* xv = reinterpret_cast<const bf16*>(&x_raw);

            float y[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                y[u] = conv4_step_bf16(s0[u], s1[u], s2[u], xv[u], w0[u], w1[u], w2[u], w3[u]);
                if constexpr (kHasWindow) {
                    if constexpr (!kDedup) {
                        w_base[u][step * wt] = s0[u];
                        w_base[u][step * wt + ww] = s1[u];
                    }
                    w_base[u][step * wt + 2 * ww] = s2[u];
                }
            }

            float sq = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
            float inv_norm = rsqrtf(warp_sum(sq) + 1e-6f);
            if (is_q) inv_norm *= q_scale;

            float4 out_v = make_float4(
                y[0] * inv_norm, y[1] * inv_norm, y[2] * inv_norm, y[3] * inv_norm);
            if (is_q) {
                store_f4(
                    q_buf + (static_cast<int64_t>(tok) * num_heads + h) * kHeadK + k0, out_v);
            } else {
                store_f4(
                    k_buf + ((static_cast<int64_t>(tok) * kN + j) * num_heads + h) * kHeadK + k0,
                    out_v);
            }
        }

#pragma unroll
        for (int u = 0; u < 4; ++u) {
            st_ptr[u][0] = s0[u];
            st_ptr[u][st] = s1[u];
            st_ptr[u][2 * st] = s2[u];
        }
    } else if (warp == 2 * kN + 1 && lane == 0) {
        const float neg_exp_A = -expf(A_log[h]);
        const float dt_val = dt_bias[h];
        const bool has_upper = (decay_upper != nullptr);
        const float upper_val = has_upper ? decay_upper[h] : 0.0f;

        for (int step = 0; step < steps; ++step) {
            const int tok = seq * steps + step;
            float a_val = __bfloat162float(a_in[static_cast<int64_t>(tok) * stride_a + h]);
            if (has_upper) {
                a_val = __bfloat162float(__float2bfloat16_rn(fminf(a_val, upper_val)));
            }
            alpha_buf[static_cast<int64_t>(tok) * num_heads + h] =
                expf(neg_exp_A * softplus_f32(a_val + dt_val));

#pragma unroll
            for (int j = 0; j < kN; ++j) {
                float b_val = __bfloat162float(
                    b_in[static_cast<int64_t>(tok) * stride_b + j * num_heads + h]);
                beta_buf[(static_cast<int64_t>(tok) * kN + j) * num_heads + h] =
                    sigmoid_f32(b_val);
            }
        }
    }

    pdl_trigger(kPdl);
}

// ============================================================================
// Stage 2: Vectorized FP32 State Update (Decode in-place or Verify to scratch)
// Grid: (batch, num_heads, head_v_dim / 8), Block: 128 threads (4 warps).
//   PRE-LOADS ssm_states BEFORE pdl_wait() to overlap HBM state read with conv1d!
// ============================================================================
template <int kN, bool kVerify, bool kPdl>
__global__ void __launch_bounds__(128) gdp_state_kernel(
    const float* __restrict__ q_buf,
    const float* __restrict__ k_buf,
    const float* __restrict__ v_buf,
    const float* __restrict__ alpha_buf,
    const float* __restrict__ beta_buf,
    float* __restrict__ ssm_states,
    const void* __restrict__ cache_indices,
    bool slots_i64,
    float* __restrict__ scratch,
    const void* __restrict__ scratch_rows,
    bool sc_rows_i64,
    bf16* __restrict__ out,
    int64_t s_s0,
    int64_t s_s1,
    int64_t s_s2,
    int64_t sc_s0,
    int64_t sc_s1,
    int64_t sc_s2,
    int64_t sc_s3,
    int num_heads,
    int head_v_dim,
    int steps) {
    const int seq = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int iv = static_cast<int>(blockIdx.z);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int v0 = iv * 8 + warp * 2;
    const int v1 = v0 + 1;
    const int k0 = lane * 4;

    const int64_t slot = load_index(cache_indices, slots_i64, seq);
    if (slot < 0) {
        pdl_wait(kPdl);
        if (lane == 0) {
            const bf16 z = __float2bfloat16_rn(0.0f);
            for (int step = 0; step < steps; ++step) {
                const int tok = seq * steps + step;
                bf16* o_ptr = out + (static_cast<int64_t>(tok) * num_heads + h) * head_v_dim;
                if (v0 < head_v_dim) o_ptr[v0] = z;
                if (v1 < head_v_dim) o_ptr[v1] = z;
            }
        }
        return;
    }

    // PRE-WAIT HBM LOAD: ssm_states is NOT written by gdp_prep_kernel, so we overlap
    // the entire 768 KB/req HBM state read with conv1d + L2-norm via SM120 PDL!
    float* st_head = ssm_states + slot * s_s0 + static_cast<int64_t>(h) * s_s1;
    float4 s0 = (v0 < head_v_dim) ? load_f4(st_head + static_cast<int64_t>(v0) * s_s2 + k0)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = (v1 < head_v_dim) ? load_f4(st_head + static_cast<int64_t>(v1) * s_s2 + k0)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float* sc_head = nullptr;
    if constexpr (kVerify) {
        const int64_t sc_row = load_index(scratch_rows, sc_rows_i64, seq);
        sc_head = scratch + sc_row * sc_s0 + static_cast<int64_t>(h) * sc_s2;
    }

    pdl_wait(kPdl);

    for (int step = 0; step < steps; ++step) {
        const int tok = seq * steps + step;
        const float alpha = alpha_buf[static_cast<int64_t>(tok) * num_heads + h];

        s0.x *= alpha; s0.y *= alpha; s0.z *= alpha; s0.w *= alpha;
        s1.x *= alpha; s1.y *= alpha; s1.z *= alpha; s1.w *= alpha;

#pragma unroll
        for (int j = 0; j < kN; ++j) {
            const float4 kv = load_f4(
                k_buf + ((static_cast<int64_t>(tok) * kN + j) * num_heads + h) * kHeadK + k0);
            const float beta = beta_buf[(static_cast<int64_t>(tok) * kN + j) * num_heads + h];
            const float* v_row =
                v_buf + (static_cast<int64_t>(tok) * kN + j) * (num_heads * head_v_dim) +
                h * head_v_dim;
            const float vv0 = (v0 < head_v_dim) ? v_row[v0] : 0.0f;
            const float vv1 = (v1 < head_v_dim) ? v_row[v1] : 0.0f;

            float d0 = warp_sum(s0.x * kv.x + s0.y * kv.y + s0.z * kv.z + s0.w * kv.w);
            float d1 = warp_sum(s1.x * kv.x + s1.y * kv.y + s1.z * kv.z + s1.w * kv.w);

            const float delta0 = beta * (vv0 - d0);
            const float delta1 = beta * (vv1 - d1);

            s0.x = fmaf(delta0, kv.x, s0.x);
            s0.y = fmaf(delta0, kv.y, s0.y);
            s0.z = fmaf(delta0, kv.z, s0.z);
            s0.w = fmaf(delta0, kv.w, s0.w);

            s1.x = fmaf(delta1, kv.x, s1.x);
            s1.y = fmaf(delta1, kv.y, s1.y);
            s1.z = fmaf(delta1, kv.z, s1.z);
            s1.w = fmaf(delta1, kv.w, s1.w);
        }

        const float4 qv = load_f4(
            q_buf + (static_cast<int64_t>(tok) * num_heads + h) * kHeadK + k0);
        float o0 = warp_sum(s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w);
        float o1 = warp_sum(s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w);

        if (lane == 0) {
            bf16* o_ptr = out + (static_cast<int64_t>(tok) * num_heads + h) * head_v_dim;
            if (v0 < head_v_dim) o_ptr[v0] = __float2bfloat16_rn(o0);
            if (v1 < head_v_dim) o_ptr[v1] = __float2bfloat16_rn(o1);
        }

        if constexpr (kVerify) {
            float* sc_step = sc_head + static_cast<int64_t>(step) * sc_s1;
            if (v0 < head_v_dim) store_f4_cs(sc_step + static_cast<int64_t>(v0) * sc_s3 + k0, s0);
            if (v1 < head_v_dim) store_f4_cs(sc_step + static_cast<int64_t>(v1) * sc_s3 + k0, s1);
        }
    }

    if constexpr (!kVerify) {
        if (v0 < head_v_dim) store_f4(st_head + static_cast<int64_t>(v0) * s_s2 + k0, s0);
        if (v1 < head_v_dim) store_f4(st_head + static_cast<int64_t>(v1) * s_s2 + k0, s1);
    }
}

// ============================================================================
// Persistent Grow-Only L2-Resident Workspace (~8.3 MiB for max_tokens=128)
// ============================================================================
struct GdpWorkspace {
    int device = -1;
    int max_tokens = 0;
    int max_heads = 0;
    int max_v = 0;
    int max_n = 0;
    at::Tensor q_buf;
    at::Tensor k_buf;
    at::Tensor v_buf;
    at::Tensor alpha_buf;
    at::Tensor beta_buf;

    bool ensure(const at::Tensor& like, int req_tok, int req_h, int req_v, int req_n) {
        const int dev = like.device().index();
        const int cap_tok = std::max(req_tok, 128);
        const int cap_h = std::max(req_h, 24);
        const int cap_v = std::max(req_v, 64);
        const int cap_n = std::max(req_n, kMaxHouseholder);
        if (device == dev && max_tokens >= cap_tok && max_heads >= cap_h &&
            max_v >= cap_v && max_n >= cap_n && q_buf.defined()) {
            return true;
        }
        auto stream = at::cuda::getCurrentCUDAStream(dev);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream.stream(), &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        c10::cuda::CUDAGuard guard(like.device());
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(like.device());
        q_buf = torch::empty({cap_tok, cap_h, kHeadK}, opts);
        k_buf = torch::empty({cap_tok, cap_n, cap_h, kHeadK}, opts);
        v_buf = torch::empty({cap_tok, cap_n, cap_h, cap_v}, opts);
        alpha_buf = torch::empty({cap_tok, cap_h}, opts);
        beta_buf = torch::empty({cap_tok, cap_n, cap_h}, opts);
        device = dev;
        max_tokens = cap_tok;
        max_heads = cap_h;
        max_v = cap_v;
        max_n = cap_n;
        return true;
    }
};

static GdpWorkspace g_gdp_ws;

template <typename Kernel, typename... Args>
inline void launch_with_pdl(
    Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, bool pdl, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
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

struct GdpLaunchArgs {
    const bf16* x_ptr;
    const bf16* a_ptr;
    const bf16* b_ptr;
    const bf16* cw_ptr;
    const float* A_ptr;
    const float* dt_ptr;
    const float* upper_ptr;
    bf16* cs_ptr;
    const void* slot_ptr;
    bool slots_i64;
    bf16* win_ptr;
    const void* win_rows_ptr;
    bool win_rows_i64;
    float* ssm_ptr;
    float* sc_ptr;
    const void* sc_rows_ptr;
    bool sc_rows_i64;
    bf16* out_ptr;
    float* q_buf;
    float* k_buf;
    float* v_buf;
    float* alpha_buf;
    float* beta_buf;
    int64_t stride_x, stride_a, stride_b;
    int64_t w_sc, w_sw;
    int64_t ss, sc, st;
    int64_t ws, wt, wc, ww;
    int64_t s_s0, s_s1, s_s2;
    int64_t sc_s0, sc_s1, sc_s2, sc_s3;
    int batch, num_heads, head_v_dim, steps;
    float q_scale;
    cudaStream_t stream;
};

template <int kN, bool kHasWin, bool kDed, bool kVer, bool kPdl>
inline void launch_gdp_pair(const GdpLaunchArgs& p) {
    launch_with_pdl(
        gdp_prep_kernel<kN, kHasWin, kDed, kPdl>,
        dim3(static_cast<unsigned>(p.batch), static_cast<unsigned>(p.num_heads)),
        dim3(256),
        p.stream,
        kPdl,
        p.x_ptr, p.a_ptr, p.b_ptr, p.cw_ptr, p.A_ptr, p.dt_ptr, p.upper_ptr,
        p.cs_ptr, p.slot_ptr, p.slots_i64,
        p.win_ptr, p.win_rows_ptr, p.win_rows_i64,
        p.q_buf, p.k_buf, p.v_buf, p.alpha_buf, p.beta_buf,
        p.stride_x, p.stride_a, p.stride_b,
        p.w_sc, p.w_sw,
        p.ss, p.sc, p.st,
        p.ws, p.wt, p.wc, p.ww,
        p.num_heads, p.head_v_dim, p.steps, p.q_scale);

    const int v_tiles = (p.head_v_dim + 7) / 8;
    launch_with_pdl(
        gdp_state_kernel<kN, kVer, kPdl>,
        dim3(static_cast<unsigned>(p.batch),
             static_cast<unsigned>(p.num_heads),
             static_cast<unsigned>(v_tiles)),
        dim3(128),
        p.stream,
        kPdl,
        p.q_buf, p.k_buf, p.v_buf, p.alpha_buf, p.beta_buf,
        p.ssm_ptr, p.slot_ptr, p.slots_i64,
        p.sc_ptr, p.sc_rows_ptr, p.sc_rows_i64,
        p.out_ptr,
        p.s_s0, p.s_s1, p.s_s2,
        p.sc_s0, p.sc_s1, p.sc_s2, p.sc_s3,
        p.num_heads, p.head_v_dim, p.steps);
}

template <int kN>
inline void dispatch_gdp_n(
    const GdpLaunchArgs& p, bool is_verify, bool has_window, bool dedup, bool pdl) {
    if (pdl) {
        if (is_verify) {
            if (has_window) {
                if (dedup) launch_gdp_pair<kN, true, true, true, true>(p);
                else       launch_gdp_pair<kN, true, false, true, true>(p);
            } else {
                launch_gdp_pair<kN, false, false, true, true>(p);
            }
        } else {
            launch_gdp_pair<kN, false, false, false, true>(p);
        }
    } else {
        if (is_verify) {
            if (has_window) {
                if (dedup) launch_gdp_pair<kN, true, true, true, false>(p);
                else       launch_gdp_pair<kN, true, false, true, false>(p);
            } else {
                launch_gdp_pair<kN, false, false, true, false>(p);
            }
        } else {
            launch_gdp_pair<kN, false, false, false, false>(p);
        }
    }
}

}  // namespace qf_gdp_sm120

bool gdp_sm120_prealloc(
    const at::Tensor& like,
    int64_t max_tokens,
    int64_t num_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t num_householder) {
    if (!like.is_cuda() || head_k_dim != qf_gdp_sm120::kHeadK ||
        num_householder < 1 || num_householder > qf_gdp_sm120::kMaxHouseholder) {
        return false;
    }
    return qf_gdp_sm120::g_gdp_ws.ensure(
        like,
        static_cast<int>(max_tokens),
        static_cast<int>(num_heads),
        static_cast<int>(head_v_dim),
        static_cast<int>(num_householder));
}

at::Tensor gdp_decode_verify_sm120(
    const at::Tensor& mixed_qkv,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& conv_weights,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const c10::optional<at::Tensor>& decay_upper_opt,
    const at::Tensor& conv_states,
    const at::Tensor& ssm_states,
    const at::Tensor& cache_indices,
    const c10::optional<at::Tensor>& window_opt,
    const c10::optional<at::Tensor>& window_rows_opt,
    const c10::optional<at::Tensor>& scratch_opt,
    const c10::optional<at::Tensor>& scratch_rows_opt,
    int64_t num_householder,
    int64_t steps,
    bool pdl) {
    using namespace qf_gdp_sm120;

    TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.dtype() == torch::kBFloat16 &&
                    mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1 &&
                    ((reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) & 7) == 0) &&
                    ((mixed_qkv.stride(0) & 3) == 0),
                "gdp_decode_verify_sm120: mixed_qkv must be 8B-aligned [T, conv_dim] bf16");
    TORCH_CHECK(ssm_states.is_cuda() && ssm_states.dtype() == torch::kFloat32 &&
                    ssm_states.dim() == 4 && ssm_states.stride(3) == 1 &&
                    ((reinterpret_cast<uintptr_t>(ssm_states.data_ptr()) & 15) == 0) &&
                    ((ssm_states.stride(2) & 3) == 0),
                "gdp_decode_verify_sm120: ssm_states must be 16B-aligned [pool, H, V, 128] FP32");
    TORCH_CHECK(conv_states.is_cuda() && conv_states.dtype() == torch::kBFloat16 &&
                    conv_states.dim() == 3,
                "gdp_decode_verify_sm120: conv_states must be [pool, conv_dim, 3] bf16");
    TORCH_CHECK(conv_weights.is_cuda() && conv_weights.dtype() == torch::kBFloat16 &&
                    conv_weights.dim() == 2 && conv_weights.size(1) == 4,
                "gdp_decode_verify_sm120: conv_weights must be [conv_dim, 4] bf16");
    TORCH_CHECK(cache_indices.is_cuda() && cache_indices.is_contiguous() &&
                    (cache_indices.dtype() == torch::kInt32 || cache_indices.dtype() == torch::kInt64),
                "gdp_decode_verify_sm120: cache_indices must be contiguous int32 or int64");

    const int tokens = static_cast<int>(mixed_qkv.size(0));
    const int num_heads = static_cast<int>(ssm_states.size(1));
    const int head_v_dim = static_cast<int>(ssm_states.size(2));
    const int head_k_dim = static_cast<int>(ssm_states.size(3));
    const int n = static_cast<int>(num_householder);
    const int s = static_cast<int>(steps);

    TORCH_CHECK(head_k_dim == kHeadK, "gdp_decode_verify_sm120: head_k_dim must be 128");
    TORCH_CHECK(n >= 1 && n <= kMaxHouseholder, "gdp_decode_verify_sm120: num_householder must be in 1..3");
    TORCH_CHECK(s >= 1 && s <= kMaxSteps && (tokens % s == 0),
                "gdp_decode_verify_sm120: steps must be in 1..8 and divide tokens");
    TORCH_CHECK(a.is_cuda() && a.dtype() == torch::kBFloat16 && a.dim() == 2 && a.stride(1) == 1,
                "gdp_decode_verify_sm120: a must be [T, H] bf16 with stride(1)==1");
    TORCH_CHECK(b.is_cuda() && b.dtype() == torch::kBFloat16 && b.dim() == 2 && b.stride(1) == 1,
                "gdp_decode_verify_sm120: b must be [T, N*H] bf16 with stride(1)==1");
    TORCH_CHECK(A_log.is_cuda() && A_log.is_contiguous() && A_log.dtype() == torch::kFloat32,
                "gdp_decode_verify_sm120: A_log must be contiguous fp32");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.is_contiguous() && dt_bias.dtype() == torch::kFloat32,
                "gdp_decode_verify_sm120: dt_bias must be contiguous fp32");

    const int expected_conv_dim = n * num_heads * (head_v_dim + head_k_dim) + num_heads * head_k_dim;
    TORCH_CHECK(mixed_qkv.size(1) == expected_conv_dim && conv_weights.size(0) == expected_conv_dim,
                "gdp_decode_verify_sm120: conv_dim mismatch");

    c10::cuda::CUDAGuard guard(mixed_qkv.device());
    at::Tensor out = at::empty({tokens, num_heads, head_v_dim}, mixed_qkv.options());
    if (tokens == 0) return out;

    TORCH_CHECK(g_gdp_ws.ensure(mixed_qkv, tokens, num_heads, head_v_dim, n),
                "gdp_decode_verify_sm120: workspace not preallocated before CUDA graph capture");

    const bool has_window = window_opt.has_value() && window_rows_opt.has_value();
    const bool is_verify = scratch_opt.has_value() && scratch_rows_opt.has_value();

    GdpLaunchArgs p = {};
    p.x_ptr = reinterpret_cast<const bf16*>(mixed_qkv.data_ptr());
    p.a_ptr = reinterpret_cast<const bf16*>(a.data_ptr());
    p.b_ptr = reinterpret_cast<const bf16*>(b.data_ptr());
    p.cw_ptr = reinterpret_cast<const bf16*>(conv_weights.data_ptr());
    p.A_ptr = A_log.data_ptr<float>();
    p.dt_ptr = dt_bias.data_ptr<float>();
    p.cs_ptr = reinterpret_cast<bf16*>(conv_states.data_ptr());
    p.slot_ptr = cache_indices.data_ptr();
    p.slots_i64 = (cache_indices.dtype() == torch::kInt64);
    p.ssm_ptr = ssm_states.data_ptr<float>();
    p.out_ptr = reinterpret_cast<bf16*>(out.data_ptr());
    p.q_buf = g_gdp_ws.q_buf.data_ptr<float>();
    p.k_buf = g_gdp_ws.k_buf.data_ptr<float>();
    p.v_buf = g_gdp_ws.v_buf.data_ptr<float>();
    p.alpha_buf = g_gdp_ws.alpha_buf.data_ptr<float>();
    p.beta_buf = g_gdp_ws.beta_buf.data_ptr<float>();
    p.stride_x = mixed_qkv.stride(0);
    p.stride_a = a.stride(0);
    p.stride_b = b.stride(0);
    p.w_sc = conv_weights.stride(0);
    p.w_sw = conv_weights.stride(1);
    p.ss = conv_states.stride(0);
    p.sc = conv_states.stride(1);
    p.st = conv_states.stride(2);
    p.s_s0 = ssm_states.stride(0);
    p.s_s1 = ssm_states.stride(1);
    p.s_s2 = ssm_states.stride(2);
    p.batch = tokens / s;
    p.num_heads = num_heads;
    p.head_v_dim = head_v_dim;
    p.steps = s;
    p.q_scale = 1.0f / sqrtf(static_cast<float>(kHeadK));
    p.stream = at::cuda::getCurrentCUDAStream(mixed_qkv.device().index()).stream();

    bool dedup = false;
    if (has_window) {
        const auto& w = window_opt.value();
        const auto& wr = window_rows_opt.value();
        TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kBFloat16 && w.dim() == 4,
                    "gdp_decode_verify_sm120: window must be 4D bf16");
        TORCH_CHECK(wr.is_cuda() && wr.is_contiguous() &&
                        (wr.dtype() == torch::kInt32 || wr.dtype() == torch::kInt64),
                    "gdp_decode_verify_sm120: window_rows must be contiguous int32/int64");
        p.win_ptr = reinterpret_cast<bf16*>(w.data_ptr());
        p.win_rows_ptr = wr.data_ptr();
        p.win_rows_i64 = (wr.dtype() == torch::kInt64);
        p.ws = w.stride(0);
        p.wt = w.stride(1);
        p.wc = w.stride(2);
        p.ww = w.stride(3);
        dedup = (p.wt == p.ww);
    }

    if (is_verify) {
        const auto& sc = scratch_opt.value();
        const auto& sr = scratch_rows_opt.value();
        TORCH_CHECK(sc.is_cuda() && sc.dtype() == torch::kFloat32 && sc.dim() == 5 &&
                        sc.stride(4) == 1 &&
                        ((reinterpret_cast<uintptr_t>(sc.data_ptr()) & 15) == 0) &&
                        ((sc.stride(3) & 3) == 0),
                    "gdp_decode_verify_sm120: scratch must be 16B-aligned 5D FP32");
        TORCH_CHECK(sr.is_cuda() && sr.is_contiguous() &&
                        (sr.dtype() == torch::kInt32 || sr.dtype() == torch::kInt64),
                    "gdp_decode_verify_sm120: scratch_rows must be contiguous int32/int64");
        p.sc_ptr = sc.data_ptr<float>();
        p.sc_rows_ptr = sr.data_ptr();
        p.sc_rows_i64 = (sr.dtype() == torch::kInt64);
        p.sc_s0 = sc.stride(0);
        p.sc_s1 = sc.stride(1);
        p.sc_s2 = sc.stride(2);
        p.sc_s3 = sc.stride(3);
    }

    at::Tensor upper_c;
    if (decay_upper_opt.has_value()) {
        upper_c = decay_upper_opt.value().dtype() == torch::kFloat32
                      ? decay_upper_opt.value().contiguous()
                      : decay_upper_opt.value().to(torch::kFloat32).contiguous();
        p.upper_ptr = upper_c.data_ptr<float>();
    }

    if (n == 3) {
        dispatch_gdp_n<3>(p, is_verify, has_window, dedup, pdl);
    } else if (n == 2) {
        dispatch_gdp_n<2>(p, is_verify, has_window, dedup, pdl);
    } else {
        dispatch_gdp_n<1>(p, is_verify, has_window, dedup, pdl);
    }

    return out;
}
