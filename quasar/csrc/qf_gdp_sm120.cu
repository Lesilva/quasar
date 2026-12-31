// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 AOT CUDA Fused GDP Decode & Verify
// (replaces `prepare_gdp` + `gdp_decode_triton` / `gdp_verify_triton` across all 32 GDP layers
// of Mistral 5 / NemoChonk-Nano-95B).
//
// Two-regime zero-spill SM120/SM121 architecture (100% CUDA-Graph safe):
//   Regime 1 — Single-Kernel SMEM-Fused `(H, B)` CTA (`gdp_fused_decode_kernel` for all
//     V=64 decode batches, `gdp_fused_verify_kernel` for V=64 verify B>=3):
//     - Grid=(num_heads, batch) streams per-sequence states monotonically across GDDR7 banks.
//     - Block=256 threads (8 warps): Phase 1 runs packed `bf162` width-4 causal conv1d + SiLU
//       + warp-shuffle L2-norm(K, Q) + gates(alpha, beta) + vectorized `uint4` streaming dedup
//       window stores into ~2.8-11.3 KB SMEM (eliminating all global/L2 q/k/v workspace traffic
//       and saving a full kernel launch).
//     - Phase 2 keeps 8 V-rows/warp (`8 x float4` per lane) in FP32 registers, reusing each
//       SMEM-loaded K/Q across all 8 rows with interleaved 4-way butterfly shuffles (`warp_sum4`)
//       and 128-bit `uint4` BF16 output stores.
//     - Verify fits in <=80 regs/thread (`__launch_bounds__(256, 3)`, 0 spills) -> 3 CTAs/SM
//       (564 concurrent CTAs on 188 SMs), eliminating wave-tail latency at B=16 (384 CTAs).
//
//   Regime 2 — 2-Stage PDL 8-Way Prep + 1-Warp/4-Row State (`gdp_prep_8way_kernel` +
//     `gdp_state_1w4r_kernel`) for low-batch verify (`B<=2`, where `B*H <= 48` CTAs would
//     underfill 188 SMs) and generic `head_v_dim != 64`:
//     - `gdp_prep_8way_kernel` launches `(batch, num_heads, 2*N+2)` 1-warp CTAs (192 CTAs at
//       B=1, N=3 -> full 188-SM saturation) with vectorized conv/window I/O and `griddepcontrol`.
//     - `gdp_state_1w4r_kernel` launches `(batch, num_heads, V/4)` 1-warp CTAs (384 CTAs at
//       B=1, V=64), pre-loading `ssm_states` BEFORE `pdl_wait()` to overlap HBM state reads
//       with conv1d + L2-norm.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace qf_gdp_sm120 {

inline bool gdp_stream_states_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("QUASAR_GDP_STREAM_STATES");
        if (!env || env[0] == '\0') {
            cached = 1;
        } else {
            cached = (env[0] != '0' && env[0] != 'f' && env[0] != 'F' &&
                      env[0] != 'n' && env[0] != 'N') ? 1 : 0;
        }
    }
    return cached != 0;
}

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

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

__device__ __forceinline__ float4 load_f4_ca(const float* p) {
    float4 r;
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void store_f4(float* p, float4 v) {
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ void store_f4_wb(float* p, float4 v) {
    asm volatile("st.global.wb.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ void store_f4_cs(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ void store_u2_cs(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                 :: "l"(p), "r"(v.x), "r"(v.y)
                 : "memory");
}

__device__ __forceinline__ void store_u4_cs(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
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

__device__ __forceinline__ void warp_sum4(float& a, float& b, float& c, float& d) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, off);
        b += __shfl_xor_sync(0xffffffffu, b, off);
        c += __shfl_xor_sync(0xffffffffu, c, off);
        d += __shfl_xor_sync(0xffffffffu, d, off);
    }
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// NaN-safe SM120 PTX fast-math sigmoid & SiLU (ex2.approx.ftz + rcp.approx.ftz).
// Clamping the exponent input to [-88, 88] keeps |x * log2(e)| <= 126.96 < 128 so
// ex2 is always finite and 0 * inf NaN is impossible (matches qf_gdp_prefill_sm120.cu).
__device__ __forceinline__ float sigmoid_f32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float xc = fminf(fmaxf(x, -88.0f), 88.0f);
    float e, inv;
    const float neg_x_log2e = xc * (-1.4426950408889634f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(neg_x_log2e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
    return inv;
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float fast_silu_f32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float x_lo = fmaxf(x, -88.0f);
    const float xc = fminf(x_lo, 88.0f);
    float e, inv;
    const float neg_x_log2e = xc * (-1.4426950408889634f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(neg_x_log2e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
    return x_lo * inv;
#else
    return x / (1.0f + expf(-x));
#endif
}

// Match prepare_gdp / causal_conv1d_update tap arithmetic: BF16 product -> FP32 accumulate -> SiLU -> BF16 round.
__device__ __forceinline__ float conv4_step_bf16(
    bf16& s0, bf16& s1, bf16& s2, bf16 x, bf16 w0, bf16 w1, bf16 w2, bf16 w3) {
    bf162 p01 = __hmul2(__halves2bfloat162(s0, s1), __halves2bfloat162(w0, w1));
    bf162 p23 = __hmul2(__halves2bfloat162(s2, x), __halves2bfloat162(w2, w3));
    float2 f01 = __bfloat1622float2(p01);
    float2 f23 = __bfloat1622float2(p23);
    float acc = ((f01.x + f01.y) + f23.x) + f23.y;
    s0 = s1;
    s1 = s2;
    s2 = x;
    float silu = fast_silu_f32(acc);
    return __bfloat162float(__float2bfloat16_rn(silu));
}

// Packed 2-channel version of conv4_step_bf16 (halves register footprint in Phase 1).
__device__ __forceinline__ float2 conv4_step_bf162(
    bf162& s0, bf162& s1, bf162& s2, bf162 x, bf162 w0, bf162 w1, bf162 w2, bf162 w3) {
    float2 p0 = __bfloat1622float2(__hmul2(s0, w0));
    float2 p1 = __bfloat1622float2(__hmul2(s1, w1));
    float2 p2 = __bfloat1622float2(__hmul2(s2, w2));
    float2 p3 = __bfloat1622float2(__hmul2(x, w3));
    float a0 = ((p0.x + p1.x) + p2.x) + p3.x;
    float a1 = ((p0.y + p1.y) + p2.y) + p3.y;
    s0 = s1;
    s1 = s2;
    s2 = x;
    float y0 = __bfloat162float(__float2bfloat16_rn(fast_silu_f32(a0)));
    float y1 = __bfloat162float(__float2bfloat16_rn(fast_silu_f32(a1)));
    return make_float2(y0, y1);
}

// Vectorized 2-channel conv_w loader (c0 even; fast path for 16B-aligned [conv_dim, 4]).
__device__ __forceinline__ void load_w2_packed(
    const bf16* conv_w, int c0, int64_t w_sc, int64_t w_sw,
    bf162& w0, bf162& w1, bf162& w2, bf162& w3) {
    if (w_sc == 4 && w_sw == 1 && ((reinterpret_cast<uintptr_t>(conv_w) & 15) == 0)) {
        uint4 a = *reinterpret_cast<const uint4*>(conv_w + static_cast<int64_t>(c0) * 4);
        const bf16* p = reinterpret_cast<const bf16*>(&a);
        w0 = __halves2bfloat162(p[0], p[4]);
        w1 = __halves2bfloat162(p[1], p[5]);
        w2 = __halves2bfloat162(p[2], p[6]);
        w3 = __halves2bfloat162(p[3], p[7]);
    } else {
        const bf16* p0 = conv_w + static_cast<int64_t>(c0) * w_sc;
        const bf16* p1 = p0 + w_sc;
        w0 = __halves2bfloat162(p0[0], p1[0]);
        w1 = __halves2bfloat162(p0[w_sw], p1[w_sw]);
        w2 = __halves2bfloat162(p0[2 * w_sw], p1[2 * w_sw]);
        w3 = __halves2bfloat162(p0[3 * w_sw], p1[3 * w_sw]);
    }
}

// Vectorized 2-channel conv_states load/store supporting both [pool, C, 3] (sc=3,st=1)
// and transposed [pool, 3, C].transpose(1,2) (sc=1,st=C), plus generic fallback.
__device__ __forceinline__ void load_state2_packed(
    const bf16* cs_slot, int c0, int64_t sc, int64_t st,
    bf162& s0, bf162& s1, bf162& s2) {
    const bool align4 = ((reinterpret_cast<uintptr_t>(cs_slot) & 3) == 0);
    if (sc == 3 && st == 1 && align4) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cs_slot + static_cast<int64_t>(c0) * 3);
        uint32_t r0 = p[0], r1 = p[1], r2 = p[2];
        const bf16* b0 = reinterpret_cast<const bf16*>(&r0);
        const bf16* b1 = reinterpret_cast<const bf16*>(&r1);
        const bf16* b2 = reinterpret_cast<const bf16*>(&r2);
        s0 = __halves2bfloat162(b0[0], b1[1]);
        s1 = __halves2bfloat162(b0[1], b2[0]);
        s2 = __halves2bfloat162(b1[0], b2[1]);
    } else if (sc == 1 && align4 && ((st & 1) == 0)) {
        s0 = *reinterpret_cast<const bf162*>(cs_slot + c0);
        s1 = *reinterpret_cast<const bf162*>(cs_slot + c0 + st);
        s2 = *reinterpret_cast<const bf162*>(cs_slot + c0 + 2 * st);
    } else {
        const bf16* p0 = cs_slot + static_cast<int64_t>(c0) * sc;
        const bf16* p1 = p0 + sc;
        s0 = __halves2bfloat162(p0[0], p1[0]);
        s1 = __halves2bfloat162(p0[st], p1[st]);
        s2 = __halves2bfloat162(p0[2 * st], p1[2 * st]);
    }
}

__device__ __forceinline__ void store_state2_packed(
    bf16* cs_slot, int c0, int64_t sc, int64_t st,
    bf162 s0, bf162 s1, bf162 s2) {
    const bool align4 = ((reinterpret_cast<uintptr_t>(cs_slot) & 3) == 0);
    if (sc == 3 && st == 1 && align4) {
        uint32_t r0, r1, r2;
        bf16* b0 = reinterpret_cast<bf16*>(&r0);
        bf16* b1 = reinterpret_cast<bf16*>(&r1);
        bf16* b2 = reinterpret_cast<bf16*>(&r2);
        b0[0] = __low2bfloat16(s0);  b0[1] = __low2bfloat16(s1);
        b1[0] = __low2bfloat16(s2);  b1[1] = __high2bfloat16(s0);
        b2[0] = __high2bfloat16(s1); b2[1] = __high2bfloat16(s2);
        uint32_t* p = reinterpret_cast<uint32_t*>(cs_slot + static_cast<int64_t>(c0) * 3);
        p[0] = r0; p[1] = r1; p[2] = r2;
    } else if (sc == 1 && align4 && ((st & 1) == 0)) {
        *reinterpret_cast<bf162*>(cs_slot + c0) = s0;
        *reinterpret_cast<bf162*>(cs_slot + c0 + st) = s1;
        *reinterpret_cast<bf162*>(cs_slot + c0 + 2 * st) = s2;
    } else {
        bf16* p0 = cs_slot + static_cast<int64_t>(c0) * sc;
        bf16* p1 = p0 + sc;
        p0[0] = __low2bfloat16(s0);    p1[0] = __high2bfloat16(s0);
        p0[st] = __low2bfloat16(s1);   p1[st] = __high2bfloat16(s1);
        p0[2 * st] = __low2bfloat16(s2); p1[2 * st] = __high2bfloat16(s2);
    }
}

// Vectorized 4-channel conv_w/conv_states helpers for decode fast path (steps==1).
__device__ __forceinline__ void load_w4(
    const bf16* conv_w, int c0, int64_t w_sc, int64_t w_sw,
    bf16 w0[4], bf16 w1[4], bf16 w2[4], bf16 w3[4]) {
    if (w_sc == 4 && w_sw == 1 && ((reinterpret_cast<uintptr_t>(conv_w) & 15) == 0)) {
        const uint4* wp = reinterpret_cast<const uint4*>(conv_w + static_cast<int64_t>(c0) * 4);
        uint4 a = wp[0], b = wp[1];
        const bf16* pa = reinterpret_cast<const bf16*>(&a);
        const bf16* pb = reinterpret_cast<const bf16*>(&b);
        w0[0] = pa[0]; w1[0] = pa[1]; w2[0] = pa[2]; w3[0] = pa[3];
        w0[1] = pa[4]; w1[1] = pa[5]; w2[1] = pa[6]; w3[1] = pa[7];
        w0[2] = pb[0]; w1[2] = pb[1]; w2[2] = pb[2]; w3[2] = pb[3];
        w0[3] = pb[4]; w1[3] = pb[5]; w2[3] = pb[6]; w3[3] = pb[7];
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const bf16* wp = conv_w + static_cast<int64_t>(c0 + u) * w_sc;
            w0[u] = wp[0]; w1[u] = wp[w_sw]; w2[u] = wp[2 * w_sw]; w3[u] = wp[3 * w_sw];
        }
    }
}

__device__ __forceinline__ void load_state4(
    const bf16* cs_slot, int c0, int64_t sc, int64_t st,
    bf16 s0[4], bf16 s1[4], bf16 s2[4]) {
    const bool align8 = ((reinterpret_cast<uintptr_t>(cs_slot) & 7) == 0);
    if (sc == 3 && st == 1 && align8) {
        const uint2* p = reinterpret_cast<const uint2*>(cs_slot + static_cast<int64_t>(c0) * 3);
        uint2 r0 = p[0], r1 = p[1], r2 = p[2];
        const bf16* b0 = reinterpret_cast<const bf16*>(&r0);
        const bf16* b1 = reinterpret_cast<const bf16*>(&r1);
        const bf16* b2 = reinterpret_cast<const bf16*>(&r2);
        s0[0] = b0[0]; s1[0] = b0[1]; s2[0] = b0[2]; s0[1] = b0[3];
        s1[1] = b1[0]; s2[1] = b1[1]; s0[2] = b1[2]; s1[2] = b1[3];
        s2[2] = b2[0]; s0[3] = b2[1]; s1[3] = b2[2]; s2[3] = b2[3];
    } else if (sc == 1 && align8 && ((st & 3) == 0)) {
        uint2 r0 = *reinterpret_cast<const uint2*>(cs_slot + c0);
        uint2 r1 = *reinterpret_cast<const uint2*>(cs_slot + c0 + st);
        uint2 r2 = *reinterpret_cast<const uint2*>(cs_slot + c0 + 2 * st);
        const bf16* b0 = reinterpret_cast<const bf16*>(&r0);
        const bf16* b1 = reinterpret_cast<const bf16*>(&r1);
        const bf16* b2 = reinterpret_cast<const bf16*>(&r2);
#pragma unroll
        for (int u = 0; u < 4; ++u) { s0[u] = b0[u]; s1[u] = b1[u]; s2[u] = b2[u]; }
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const bf16* p = cs_slot + static_cast<int64_t>(c0 + u) * sc;
            s0[u] = p[0]; s1[u] = p[st]; s2[u] = p[2 * st];
        }
    }
}

__device__ __forceinline__ void store_state4(
    bf16* cs_slot, int c0, int64_t sc, int64_t st,
    const bf16 s0[4], const bf16 s1[4], const bf16 s2[4]) {
    const bool align8 = ((reinterpret_cast<uintptr_t>(cs_slot) & 7) == 0);
    if (sc == 3 && st == 1 && align8) {
        uint2 r0, r1, r2;
        bf16* b0 = reinterpret_cast<bf16*>(&r0);
        bf16* b1 = reinterpret_cast<bf16*>(&r1);
        bf16* b2 = reinterpret_cast<bf16*>(&r2);
        b0[0] = s0[0]; b0[1] = s1[0]; b0[2] = s2[0]; b0[3] = s0[1];
        b1[0] = s1[1]; b1[1] = s2[1]; b1[2] = s0[2]; b1[3] = s1[2];
        b2[0] = s2[2]; b2[1] = s0[3]; b2[2] = s1[3]; b2[3] = s2[3];
        uint2* p = reinterpret_cast<uint2*>(cs_slot + static_cast<int64_t>(c0) * 3);
        p[0] = r0; p[1] = r1; p[2] = r2;
    } else if (sc == 1 && align8 && ((st & 3) == 0)) {
        uint2 r0, r1, r2;
        bf16* b0 = reinterpret_cast<bf16*>(&r0);
        bf16* b1 = reinterpret_cast<bf16*>(&r1);
        bf16* b2 = reinterpret_cast<bf16*>(&r2);
#pragma unroll
        for (int u = 0; u < 4; ++u) { b0[u] = s0[u]; b1[u] = s1[u]; b2[u] = s2[u]; }
        *reinterpret_cast<uint2*>(cs_slot + c0) = r0;
        *reinterpret_cast<uint2*>(cs_slot + c0 + st) = r1;
        *reinterpret_cast<uint2*>(cs_slot + c0 + 2 * st) = r2;
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            bf16* p = cs_slot + static_cast<int64_t>(c0 + u) * sc;
            p[0] = s0[u]; p[st] = s1[u]; p[2 * st] = s2[u];
        }
    }
}

// Vectorized coalesced dedup window writers for steps==4 (wc==6, wt==1, ww==1).
__device__ __forceinline__ void store_win2_dedup4(
    bf16* win_slot, int c0, bf162 init_s1, bf162 init_s2, bf162 x0, bf162 s0, bf162 s1, bf162 s2) {
    uint2 d0, d1, d2;
    bf16* p0 = reinterpret_cast<bf16*>(&d0);
    bf16* p1 = reinterpret_cast<bf16*>(&d1);
    bf16* p2 = reinterpret_cast<bf16*>(&d2);
    p0[0] = __low2bfloat16(init_s1);  p0[1] = __low2bfloat16(init_s2);
    p0[2] = __low2bfloat16(x0);       p0[3] = __low2bfloat16(s0);
    p1[0] = __low2bfloat16(s1);       p1[1] = __low2bfloat16(s2);
    p1[2] = __high2bfloat16(init_s1); p1[3] = __high2bfloat16(init_s2);
    p2[0] = __high2bfloat16(x0);      p2[1] = __high2bfloat16(s0);
    p2[2] = __high2bfloat16(s1);      p2[3] = __high2bfloat16(s2);
    uint2* dst = reinterpret_cast<uint2*>(win_slot + static_cast<int64_t>(c0) * 6);
    store_u2_cs(dst + 0, d0);
    store_u2_cs(dst + 1, d1);
    store_u2_cs(dst + 2, d2);
}

__device__ __forceinline__ void store_win4_dedup4(
    bf16* win_slot, int c0,
    bf162 is1a, bf162 is2a, bf162 x0a, bf162 s0a, bf162 s1a, bf162 s2a,
    bf162 is1b, bf162 is2b, bf162 x0b, bf162 s0b, bf162 s1b, bf162 s2b) {
    uint4 q0, q1, q2;
    bf16* p0 = reinterpret_cast<bf16*>(&q0);
    bf16* p1 = reinterpret_cast<bf16*>(&q1);
    bf16* p2 = reinterpret_cast<bf16*>(&q2);
    p0[0] = __low2bfloat16(is1a);  p0[1] = __low2bfloat16(is2a);
    p0[2] = __low2bfloat16(x0a);   p0[3] = __low2bfloat16(s0a);
    p0[4] = __low2bfloat16(s1a);   p0[5] = __low2bfloat16(s2a);
    p0[6] = __high2bfloat16(is1a); p0[7] = __high2bfloat16(is2a);
    p1[0] = __high2bfloat16(x0a);  p1[1] = __high2bfloat16(s0a);
    p1[2] = __high2bfloat16(s1a);  p1[3] = __high2bfloat16(s2a);
    p1[4] = __low2bfloat16(is1b);  p1[5] = __low2bfloat16(is2b);
    p1[6] = __low2bfloat16(x0b);   p1[7] = __low2bfloat16(s0b);
    p2[0] = __low2bfloat16(s1b);   p2[1] = __low2bfloat16(s2b);
    p2[2] = __high2bfloat16(is1b); p2[3] = __high2bfloat16(is2b);
    p2[4] = __high2bfloat16(x0b);  p2[5] = __high2bfloat16(s0b);
    p2[6] = __high2bfloat16(s1b);  p2[7] = __high2bfloat16(s2b);
    uint4* dst = reinterpret_cast<uint4*>(win_slot + static_cast<int64_t>(c0) * 6);
    store_u4_cs(dst + 0, q0);
    store_u4_cs(dst + 1, q1);
    store_u4_cs(dst + 2, q2);
}

// ============================================================================
// Regime 1A: Single-Kernel SMEM-Fused Decode (steps==1, V==64)
// Grid: (num_heads, batch), Block: 256 threads (8 warps), 0 spills.
// ============================================================================
template <int kN>
__global__ void __launch_bounds__(256, 2) gdp_fused_decode_kernel(
    const bf16* __restrict__ mixed_qkv,
    const bf16* __restrict__ a_in,
    const bf16* __restrict__ b_in,
    const bf16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ decay_upper,
    bf16* __restrict__ conv_states,
    float* __restrict__ ssm_states,
    const void* __restrict__ cache_indices,
    bool slots_i64,
    bf16* __restrict__ out,
    int64_t stride_x, int64_t stride_a, int64_t stride_b,
    int64_t w_sc, int64_t w_sw,
    int64_t ss, int64_t sc, int64_t st,
    int64_t s_s0, int64_t s_s1, int64_t s_s2,
    int num_heads, float q_scale) {

    // Static SMEM for steps==1: k[kN*128] + q[128] + v[kN*64] + alpha[1] + beta[kN]
    __shared__ float smem_k[kN * 128];
    __shared__ float smem_q[128];
    __shared__ float smem_v[kN * 64];
    __shared__ float smem_alpha;
    __shared__ float smem_beta[kN];

    const int h   = static_cast<int>(blockIdx.x);
    const int seq = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t slot = load_index(cache_indices, slots_i64, seq);
    if (slot < 0) {
        if (warp == 0) {
            reinterpret_cast<uint32_t*>(out + (static_cast<int64_t>(seq) * num_heads + h) * 64)[lane] = 0u;
        }
        return;
    }

    bf16* cs_slot = conv_states + slot * ss;
    const int v_dim_total = kN * num_heads * 64;
    const int k_dim_total = kN * num_heads * kHeadK;

    // Phase 1: Conv1d + SiLU + L2-Norm(K, Q) + Gates -> SMEM
    if (warp < kN) {
        const int j = warp;
        const int c0 = (j * num_heads + h) * 64 + lane * 2;
        bf162 s0, s1, s2, w0, w1, w2, w3;
        load_state2_packed(cs_slot, c0, sc, st, s0, s1, s2);
        load_w2_packed(conv_w, c0, w_sc, w_sw, w0, w1, w2, w3);
        bf162 xv = *reinterpret_cast<const bf162*>(mixed_qkv + static_cast<int64_t>(seq) * stride_x + c0);
        float2 y = conv4_step_bf162(s0, s1, s2, xv, w0, w1, w2, w3);
        *reinterpret_cast<float2*>(smem_v + j * 64 + lane * 2) = y;
        store_state2_packed(cs_slot, c0, sc, st, s0, s1, s2);
    } else if (warp < 2 * kN + 1) {
        const bool is_q = (warp == 2 * kN);
        const int j = is_q ? 0 : (warp - kN);
        const int c_base = is_q ? (v_dim_total + k_dim_total + h * kHeadK)
                                : (v_dim_total + (j * num_heads + h) * kHeadK);
        const int k0 = lane * 4;
        const int c0 = c_base + k0;
        bf16 s0[4], s1[4], s2[4], w0[4], w1[4], w2[4], w3[4];
        load_state4(cs_slot, c0, sc, st, s0, s1, s2);
        load_w4(conv_w, c0, w_sc, w_sw, w0, w1, w2, w3);
        uint2 xr = *reinterpret_cast<const uint2*>(mixed_qkv + static_cast<int64_t>(seq) * stride_x + c0);
        const bf16* xv = reinterpret_cast<const bf16*>(&xr);
        float y[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            y[u] = conv4_step_bf16(s0[u], s1[u], s2[u], xv[u], w0[u], w1[u], w2[u], w3[u]);
        }
        float sq = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
        float inv_norm = rsqrtf(warp_sum(sq) + 1e-6f);
        if (is_q) inv_norm *= q_scale;
        float4 ov = make_float4(y[0] * inv_norm, y[1] * inv_norm, y[2] * inv_norm, y[3] * inv_norm);
        if (is_q) *reinterpret_cast<float4*>(smem_q + k0) = ov;
        else      *reinterpret_cast<float4*>(smem_k + j * 128 + k0) = ov;
        store_state4(cs_slot, c0, sc, st, s0, s1, s2);
    } else if (warp == 2 * kN + 1 && lane == 0) {
        const float neg_exp_A = -expf(A_log[h]);
        const float dt_val = dt_bias[h];
        float a_val = __bfloat162float(a_in[static_cast<int64_t>(seq) * stride_a + h]);
        if (decay_upper != nullptr) {
            a_val = __bfloat162float(__float2bfloat16_rn(fminf(a_val, decay_upper[h])));
        }
        smem_alpha = expf(neg_exp_A * softplus_f32(a_val + dt_val));
#pragma unroll
        for (int j = 0; j < kN; ++j) {
            float b_val = __bfloat162float(b_in[static_cast<int64_t>(seq) * stride_b + j * num_heads + h]);
            smem_beta[j] = sigmoid_f32(b_val);
        }
    }

    __syncthreads();

    // Phase 2: All 8 warps update V=64 (8 V-rows/warp)
    const int v_base = warp * 8;
    const int k0 = lane * 4;
    float* st_head = ssm_states + slot * s_s0 + static_cast<int64_t>(h) * s_s1 +
                     static_cast<int64_t>(v_base) * s_s2 + k0;
    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = load_f4_ca(st_head + static_cast<int64_t>(r) * s_s2);
    }

    const float alpha = smem_alpha;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r].x *= alpha; s[r].y *= alpha; s[r].z *= alpha; s[r].w *= alpha;
    }

#pragma unroll
    for (int j = 0; j < kN; ++j) {
        const float4 kv = *reinterpret_cast<const float4*>(smem_k + j * 128 + k0);
        const float beta = smem_beta[j];
        const float* vp = smem_v + j * 64 + v_base;
        {
            float d0 = s[0].x * kv.x + s[0].y * kv.y + s[0].z * kv.z + s[0].w * kv.w;
            float d1 = s[1].x * kv.x + s[1].y * kv.y + s[1].z * kv.z + s[1].w * kv.w;
            float d2 = s[2].x * kv.x + s[2].y * kv.y + s[2].z * kv.z + s[2].w * kv.w;
            float d3 = s[3].x * kv.x + s[3].y * kv.y + s[3].z * kv.z + s[3].w * kv.w;
            warp_sum4(d0, d1, d2, d3);
            float dl0 = beta * (vp[0] - d0), dl1 = beta * (vp[1] - d1);
            float dl2 = beta * (vp[2] - d2), dl3 = beta * (vp[3] - d3);
            s[0].x = fmaf(dl0, kv.x, s[0].x); s[0].y = fmaf(dl0, kv.y, s[0].y); s[0].z = fmaf(dl0, kv.z, s[0].z); s[0].w = fmaf(dl0, kv.w, s[0].w);
            s[1].x = fmaf(dl1, kv.x, s[1].x); s[1].y = fmaf(dl1, kv.y, s[1].y); s[1].z = fmaf(dl1, kv.z, s[1].z); s[1].w = fmaf(dl1, kv.w, s[1].w);
            s[2].x = fmaf(dl2, kv.x, s[2].x); s[2].y = fmaf(dl2, kv.y, s[2].y); s[2].z = fmaf(dl2, kv.z, s[2].z); s[2].w = fmaf(dl2, kv.w, s[2].w);
            s[3].x = fmaf(dl3, kv.x, s[3].x); s[3].y = fmaf(dl3, kv.y, s[3].y); s[3].z = fmaf(dl3, kv.z, s[3].z); s[3].w = fmaf(dl3, kv.w, s[3].w);
        }
        {
            float d4 = s[4].x * kv.x + s[4].y * kv.y + s[4].z * kv.z + s[4].w * kv.w;
            float d5 = s[5].x * kv.x + s[5].y * kv.y + s[5].z * kv.z + s[5].w * kv.w;
            float d6 = s[6].x * kv.x + s[6].y * kv.y + s[6].z * kv.z + s[6].w * kv.w;
            float d7 = s[7].x * kv.x + s[7].y * kv.y + s[7].z * kv.z + s[7].w * kv.w;
            warp_sum4(d4, d5, d6, d7);
            float dl4 = beta * (vp[4] - d4), dl5 = beta * (vp[5] - d5);
            float dl6 = beta * (vp[6] - d6), dl7 = beta * (vp[7] - d7);
            s[4].x = fmaf(dl4, kv.x, s[4].x); s[4].y = fmaf(dl4, kv.y, s[4].y); s[4].z = fmaf(dl4, kv.z, s[4].z); s[4].w = fmaf(dl4, kv.w, s[4].w);
            s[5].x = fmaf(dl5, kv.x, s[5].x); s[5].y = fmaf(dl5, kv.y, s[5].y); s[5].z = fmaf(dl5, kv.z, s[5].z); s[5].w = fmaf(dl5, kv.w, s[5].w);
            s[6].x = fmaf(dl6, kv.x, s[6].x); s[6].y = fmaf(dl6, kv.y, s[6].y); s[6].z = fmaf(dl6, kv.z, s[6].z); s[6].w = fmaf(dl6, kv.w, s[6].w);
            s[7].x = fmaf(dl7, kv.x, s[7].x); s[7].y = fmaf(dl7, kv.y, s[7].y); s[7].z = fmaf(dl7, kv.z, s[7].z); s[7].w = fmaf(dl7, kv.w, s[7].w);
        }
    }

    const float4 qv = *reinterpret_cast<const float4*>(smem_q + k0);
    uint4 ov;
    bf16* op = reinterpret_cast<bf16*>(&ov);
    {
        float o0 = s[0].x * qv.x + s[0].y * qv.y + s[0].z * qv.z + s[0].w * qv.w;
        float o1 = s[1].x * qv.x + s[1].y * qv.y + s[1].z * qv.z + s[1].w * qv.w;
        float o2 = s[2].x * qv.x + s[2].y * qv.y + s[2].z * qv.z + s[2].w * qv.w;
        float o3 = s[3].x * qv.x + s[3].y * qv.y + s[3].z * qv.z + s[3].w * qv.w;
        warp_sum4(o0, o1, o2, o3);
        op[0] = __float2bfloat16_rn(o0); op[1] = __float2bfloat16_rn(o1);
        op[2] = __float2bfloat16_rn(o2); op[3] = __float2bfloat16_rn(o3);
    }
    {
        float o4 = s[4].x * qv.x + s[4].y * qv.y + s[4].z * qv.z + s[4].w * qv.w;
        float o5 = s[5].x * qv.x + s[5].y * qv.y + s[5].z * qv.z + s[5].w * qv.w;
        float o6 = s[6].x * qv.x + s[6].y * qv.y + s[6].z * qv.z + s[6].w * qv.w;
        float o7 = s[7].x * qv.x + s[7].y * qv.y + s[7].z * qv.z + s[7].w * qv.w;
        warp_sum4(o4, o5, o6, o7);
        op[4] = __float2bfloat16_rn(o4); op[5] = __float2bfloat16_rn(o5);
        op[6] = __float2bfloat16_rn(o6); op[7] = __float2bfloat16_rn(o7);
    }
    if (lane == 0) {
        *reinterpret_cast<uint4*>(out + (static_cast<int64_t>(seq) * num_heads + h) * 64 + v_base) = ov;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        store_f4_wb(st_head + static_cast<int64_t>(r) * s_s2, s[r]);
    }
}

// ============================================================================
// Regime 1B: Single-Kernel SMEM-Fused Verify (V==64, is_verify, B>=3)
// Grid: (num_heads, batch), Block: 256 threads (8 warps), <=80 regs, 0 spills -> 3 CTAs/SM!
// ============================================================================
template <int kN, bool kHasWindow, bool kDedup, bool kStreamStates>
__global__ void __launch_bounds__(256, 3) gdp_fused_verify_kernel(
    const bf16* __restrict__ mixed_qkv,
    const bf16* __restrict__ a_in,
    const bf16* __restrict__ b_in,
    const bf16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ decay_upper,
    bf16* __restrict__ conv_states,
    float* __restrict__ ssm_states,
    const void* __restrict__ cache_indices,
    bool slots_i64,
    bf16* __restrict__ window,
    const void* __restrict__ window_rows,
    bool win_rows_i64,
    float* __restrict__ scratch,
    const void* __restrict__ scratch_rows,
    bool sc_rows_i64,
    bf16* __restrict__ out,
    int64_t stride_x, int64_t stride_a, int64_t stride_b,
    int64_t w_sc, int64_t w_sw,
    int64_t ss, int64_t sc, int64_t st,
    int64_t ws, int64_t wt, int64_t wc, int64_t ww,
    int64_t s_s0, int64_t s_s1, int64_t s_s2,
    int64_t sc_s0, int64_t sc_s1, int64_t sc_s2, int64_t sc_s3,
    int num_heads, int steps, float q_scale) {

    extern __shared__ float smem[];
    const int off_q = steps * kN * 128;
    const int off_v = off_q + steps * 128;
    const int off_a = off_v + steps * kN * 64;
    const int off_b = off_a + steps;

    const int h   = static_cast<int>(blockIdx.x);
    const int seq = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t slot = load_index(cache_indices, slots_i64, seq);
    if (slot < 0) {
        if (warp == 0) {
            for (int step = 0; step < steps; ++step) {
                const int tok = seq * steps + step;
                reinterpret_cast<uint32_t*>(out + (static_cast<int64_t>(tok) * num_heads + h) * 64)[lane] = 0u;
            }
        }
        return;
    }

    // Phase 1: Packed bf162 Conv1d + SiLU + L2-Norm + Gates -> SMEM
    {
        bf16* cs_slot = conv_states + slot * ss;
        bf16* win_slot = kHasWindow ? (window + load_index(window_rows, win_rows_i64, seq) * ws) : nullptr;
        const int v_dim_total = kN * num_heads * 64;
        const int k_dim_total = kN * num_heads * kHeadK;

        if (warp < kN) {
            const int j = warp;
            const int c0 = (j * num_heads + h) * 64 + lane * 2;
            bf162 s0, s1, s2, w0, w1, w2, w3;
            load_state2_packed(cs_slot, c0, sc, st, s0, s1, s2);
            load_w2_packed(conv_w, c0, w_sc, w_sw, w0, w1, w2, w3);

            const bool fast_dedup_win = kHasWindow && kDedup && (wc == 6) && (wt == 1) && (ww == 1) &&
                                        (steps == 4) && ((reinterpret_cast<uintptr_t>(win_slot) & 7) == 0);
            bf162 init_s1 = s1, init_s2 = s2, x0_save = s0;
            if constexpr (kHasWindow && kDedup) {
                if (!fast_dedup_win) {
                    bf16* wb0 = win_slot + static_cast<int64_t>(c0) * wc;
                    bf16* wb1 = wb0 + wc;
                    wb0[0] = __low2bfloat16(s1);  wb0[ww] = __low2bfloat16(s2);
                    wb1[0] = __high2bfloat16(s1); wb1[ww] = __high2bfloat16(s2);
                }
            }
            for (int step = 0; step < steps; ++step) {
                const int tok = seq * steps + step;
                bf162 xv = *reinterpret_cast<const bf162*>(mixed_qkv + static_cast<int64_t>(tok) * stride_x + c0);
                if constexpr (kHasWindow) { if (fast_dedup_win && step == 0) x0_save = xv; }
                float2 y = conv4_step_bf162(s0, s1, s2, xv, w0, w1, w2, w3);
                if constexpr (kHasWindow) {
                    if (!fast_dedup_win) {
                        bf16* wb0 = win_slot + static_cast<int64_t>(c0) * wc + step * wt;
                        bf16* wb1 = wb0 + wc;
                        if constexpr (!kDedup) {
                            wb0[0] = __low2bfloat16(s0);  wb0[ww] = __low2bfloat16(s1);
                            wb1[0] = __high2bfloat16(s0); wb1[ww] = __high2bfloat16(s1);
                        }
                        wb0[2 * ww] = __low2bfloat16(s2); wb1[2 * ww] = __high2bfloat16(s2);
                    }
                }
                *reinterpret_cast<float2*>(smem + off_v + (step * kN + j) * 64 + lane * 2) = y;
            }
            store_state2_packed(cs_slot, c0, sc, st, s0, s1, s2);
            if constexpr (kHasWindow) {
                if (fast_dedup_win) store_win2_dedup4(win_slot, c0, init_s1, init_s2, x0_save, s0, s1, s2);
            }
        } else if (warp < 2 * kN + 1) {
            const bool is_q = (warp == 2 * kN);
            const int j = is_q ? 0 : (warp - kN);
            const int c_base = is_q ? (v_dim_total + k_dim_total + h * kHeadK)
                                    : (v_dim_total + (j * num_heads + h) * kHeadK);
            const int k0 = lane * 4;
            const int c0 = c_base + k0;
            bf162 s0a, s1a, s2a, w0a, w1a, w2a, w3a;
            bf162 s0b, s1b, s2b, w0b, w1b, w2b, w3b;
            load_state2_packed(cs_slot, c0, sc, st, s0a, s1a, s2a);
            load_state2_packed(cs_slot, c0 + 2, sc, st, s0b, s1b, s2b);
            load_w2_packed(conv_w, c0, w_sc, w_sw, w0a, w1a, w2a, w3a);
            load_w2_packed(conv_w, c0 + 2, w_sc, w_sw, w0b, w1b, w2b, w3b);

            const bool fast_dedup_win = kHasWindow && kDedup && (wc == 6) && (wt == 1) && (ww == 1) &&
                                        (steps == 4) && ((reinterpret_cast<uintptr_t>(win_slot) & 15) == 0);
            bf162 is1a = s1a, is2a = s2a, x0a = s0a;
            bf162 is1b = s1b, is2b = s2b, x0b = s0b;
            if constexpr (kHasWindow && kDedup) {
                if (!fast_dedup_win) {
                    bf16* wb0 = win_slot + static_cast<int64_t>(c0) * wc;
                    wb0[0] = __low2bfloat16(s1a);  wb0[ww] = __low2bfloat16(s2a);  wb0 += wc;
                    wb0[0] = __high2bfloat16(s1a); wb0[ww] = __high2bfloat16(s2a); wb0 += wc;
                    wb0[0] = __low2bfloat16(s1b);  wb0[ww] = __low2bfloat16(s2b);  wb0 += wc;
                    wb0[0] = __high2bfloat16(s1b); wb0[ww] = __high2bfloat16(s2b);
                }
            }
            for (int step = 0; step < steps; ++step) {
                const int tok = seq * steps + step;
                uint2 xr = *reinterpret_cast<const uint2*>(mixed_qkv + static_cast<int64_t>(tok) * stride_x + c0);
                bf162 xa = *reinterpret_cast<const bf162*>(&xr.x);
                bf162 xb = *reinterpret_cast<const bf162*>(&xr.y);
                if constexpr (kHasWindow) { if (fast_dedup_win && step == 0) { x0a = xa; x0b = xb; } }
                float2 ya = conv4_step_bf162(s0a, s1a, s2a, xa, w0a, w1a, w2a, w3a);
                float2 yb = conv4_step_bf162(s0b, s1b, s2b, xb, w0b, w1b, w2b, w3b);
                if constexpr (kHasWindow) {
                    if (!fast_dedup_win) {
                        bf16* wb0 = win_slot + static_cast<int64_t>(c0) * wc + step * wt;
                        if constexpr (!kDedup) {
                            wb0[0] = __low2bfloat16(s0a);  wb0[ww] = __low2bfloat16(s1a);  wb0[2 * ww] = __low2bfloat16(s2a);  wb0 += wc;
                            wb0[0] = __high2bfloat16(s0a); wb0[ww] = __high2bfloat16(s1a); wb0[2 * ww] = __high2bfloat16(s2a); wb0 += wc;
                            wb0[0] = __low2bfloat16(s0b);  wb0[ww] = __low2bfloat16(s1b);  wb0[2 * ww] = __low2bfloat16(s2b);  wb0 += wc;
                            wb0[0] = __high2bfloat16(s0b); wb0[ww] = __high2bfloat16(s1b); wb0[2 * ww] = __high2bfloat16(s2b);
                        } else {
                            wb0[2 * ww] = __low2bfloat16(s2a);  wb0 += wc;
                            wb0[2 * ww] = __high2bfloat16(s2a); wb0 += wc;
                            wb0[2 * ww] = __low2bfloat16(s2b);  wb0 += wc;
                            wb0[2 * ww] = __high2bfloat16(s2b);
                        }
                    }
                }
                float sq = ya.x * ya.x + ya.y * ya.y + yb.x * yb.x + yb.y * yb.y;
                float inv_norm = rsqrtf(warp_sum(sq) + 1e-6f);
                if (is_q) inv_norm *= q_scale;
                float4 ov = make_float4(ya.x * inv_norm, ya.y * inv_norm, yb.x * inv_norm, yb.y * inv_norm);
                float* dst = is_q ? (smem + off_q + step * 128 + k0)
                                  : (smem + (step * kN + j) * 128 + k0);
                *reinterpret_cast<float4*>(dst) = ov;
            }
            store_state2_packed(cs_slot, c0, sc, st, s0a, s1a, s2a);
            store_state2_packed(cs_slot, c0 + 2, sc, st, s0b, s1b, s2b);
            if constexpr (kHasWindow) {
                if (fast_dedup_win) {
                    store_win4_dedup4(win_slot, c0, is1a, is2a, x0a, s0a, s1a, s2a,
                                      is1b, is2b, x0b, s0b, s1b, s2b);
                }
            }
        } else if (warp == 2 * kN + 1 && lane < steps) {
            const float neg_exp_A = -expf(A_log[h]);
            const float dt_val = dt_bias[h];
            const bool has_upper = (decay_upper != nullptr);
            const float upper_val = has_upper ? decay_upper[h] : 0.0f;
            const int tok = seq * steps + lane;
            float a_val = __bfloat162float(a_in[static_cast<int64_t>(tok) * stride_a + h]);
            if (has_upper) a_val = __bfloat162float(__float2bfloat16_rn(fminf(a_val, upper_val)));
            smem[off_a + lane] = expf(neg_exp_A * softplus_f32(a_val + dt_val));
#pragma unroll
            for (int j = 0; j < kN; ++j) {
                float b_val = __bfloat162float(b_in[static_cast<int64_t>(tok) * stride_b + j * num_heads + h]);
                smem[off_b + lane * kN + j] = sigmoid_f32(b_val);
            }
        }
    }

    __syncthreads();

    // Phase 2: All 8 warps update V=64 (8 V-rows/warp), <=80 regs, 0 spills -> 3 CTAs/SM!
    const int v_base = warp * 8;
    const int k0 = lane * 4;
    float* st_head = ssm_states + slot * s_s0 + static_cast<int64_t>(h) * s_s1 +
                     static_cast<int64_t>(v_base) * s_s2 + k0;
    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = load_f4_ca(st_head + static_cast<int64_t>(r) * s_s2);
    }

    const int64_t sc_row = load_index(scratch_rows, sc_rows_i64, seq);
    float* sc_head = scratch + sc_row * sc_s0 + static_cast<int64_t>(h) * sc_s2 +
                     static_cast<int64_t>(v_base) * sc_s3 + k0;

#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const float alpha = smem[off_a + step];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r].x *= alpha; s[r].y *= alpha; s[r].z *= alpha; s[r].w *= alpha;
        }
#pragma unroll
        for (int j = 0; j < kN; ++j) {
            const float4 kv = *reinterpret_cast<const float4*>(smem + (step * kN + j) * 128 + k0);
            const float beta = smem[off_b + step * kN + j];
            const float* vp = smem + off_v + (step * kN + j) * 64 + v_base;
            {
                float d0 = s[0].x * kv.x + s[0].y * kv.y + s[0].z * kv.z + s[0].w * kv.w;
                float d1 = s[1].x * kv.x + s[1].y * kv.y + s[1].z * kv.z + s[1].w * kv.w;
                float d2 = s[2].x * kv.x + s[2].y * kv.y + s[2].z * kv.z + s[2].w * kv.w;
                float d3 = s[3].x * kv.x + s[3].y * kv.y + s[3].z * kv.z + s[3].w * kv.w;
                warp_sum4(d0, d1, d2, d3);
                float dl0 = beta * (vp[0] - d0), dl1 = beta * (vp[1] - d1);
                float dl2 = beta * (vp[2] - d2), dl3 = beta * (vp[3] - d3);
                s[0].x = fmaf(dl0, kv.x, s[0].x); s[0].y = fmaf(dl0, kv.y, s[0].y); s[0].z = fmaf(dl0, kv.z, s[0].z); s[0].w = fmaf(dl0, kv.w, s[0].w);
                s[1].x = fmaf(dl1, kv.x, s[1].x); s[1].y = fmaf(dl1, kv.y, s[1].y); s[1].z = fmaf(dl1, kv.z, s[1].z); s[1].w = fmaf(dl1, kv.w, s[1].w);
                s[2].x = fmaf(dl2, kv.x, s[2].x); s[2].y = fmaf(dl2, kv.y, s[2].y); s[2].z = fmaf(dl2, kv.z, s[2].z); s[2].w = fmaf(dl2, kv.w, s[2].w);
                s[3].x = fmaf(dl3, kv.x, s[3].x); s[3].y = fmaf(dl3, kv.y, s[3].y); s[3].z = fmaf(dl3, kv.z, s[3].z); s[3].w = fmaf(dl3, kv.w, s[3].w);
            }
            {
                float d4 = s[4].x * kv.x + s[4].y * kv.y + s[4].z * kv.z + s[4].w * kv.w;
                float d5 = s[5].x * kv.x + s[5].y * kv.y + s[5].z * kv.z + s[5].w * kv.w;
                float d6 = s[6].x * kv.x + s[6].y * kv.y + s[6].z * kv.z + s[6].w * kv.w;
                float d7 = s[7].x * kv.x + s[7].y * kv.y + s[7].z * kv.z + s[7].w * kv.w;
                warp_sum4(d4, d5, d6, d7);
                float dl4 = beta * (vp[4] - d4), dl5 = beta * (vp[5] - d5);
                float dl6 = beta * (vp[6] - d6), dl7 = beta * (vp[7] - d7);
                s[4].x = fmaf(dl4, kv.x, s[4].x); s[4].y = fmaf(dl4, kv.y, s[4].y); s[4].z = fmaf(dl4, kv.z, s[4].z); s[4].w = fmaf(dl4, kv.w, s[4].w);
                s[5].x = fmaf(dl5, kv.x, s[5].x); s[5].y = fmaf(dl5, kv.y, s[5].y); s[5].z = fmaf(dl5, kv.z, s[5].z); s[5].w = fmaf(dl5, kv.w, s[5].w);
                s[6].x = fmaf(dl6, kv.x, s[6].x); s[6].y = fmaf(dl6, kv.y, s[6].y); s[6].z = fmaf(dl6, kv.z, s[6].z); s[6].w = fmaf(dl6, kv.w, s[6].w);
                s[7].x = fmaf(dl7, kv.x, s[7].x); s[7].y = fmaf(dl7, kv.y, s[7].y); s[7].z = fmaf(dl7, kv.z, s[7].z); s[7].w = fmaf(dl7, kv.w, s[7].w);
            }
        }

        const float4 qv = *reinterpret_cast<const float4*>(smem + off_q + step * 128 + k0);
        uint4 ov;
        bf16* op = reinterpret_cast<bf16*>(&ov);
        {
            float o0 = s[0].x * qv.x + s[0].y * qv.y + s[0].z * qv.z + s[0].w * qv.w;
            float o1 = s[1].x * qv.x + s[1].y * qv.y + s[1].z * qv.z + s[1].w * qv.w;
            float o2 = s[2].x * qv.x + s[2].y * qv.y + s[2].z * qv.z + s[2].w * qv.w;
            float o3 = s[3].x * qv.x + s[3].y * qv.y + s[3].z * qv.z + s[3].w * qv.w;
            warp_sum4(o0, o1, o2, o3);
            op[0] = __float2bfloat16_rn(o0); op[1] = __float2bfloat16_rn(o1);
            op[2] = __float2bfloat16_rn(o2); op[3] = __float2bfloat16_rn(o3);
        }
        {
            float o4 = s[4].x * qv.x + s[4].y * qv.y + s[4].z * qv.z + s[4].w * qv.w;
            float o5 = s[5].x * qv.x + s[5].y * qv.y + s[5].z * qv.z + s[5].w * qv.w;
            float o6 = s[6].x * qv.x + s[6].y * qv.y + s[6].z * qv.z + s[6].w * qv.w;
            float o7 = s[7].x * qv.x + s[7].y * qv.y + s[7].z * qv.z + s[7].w * qv.w;
            warp_sum4(o4, o5, o6, o7);
            op[4] = __float2bfloat16_rn(o4); op[5] = __float2bfloat16_rn(o5);
            op[6] = __float2bfloat16_rn(o6); op[7] = __float2bfloat16_rn(o7);
        }
        if (lane == 0) {
            const int tok = seq * steps + step;
            *reinterpret_cast<uint4*>(out + (static_cast<int64_t>(tok) * num_heads + h) * 64 + v_base) = ov;
        }
        float* sc_step = sc_head + static_cast<int64_t>(step) * sc_s1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if constexpr (kStreamStates) {
                store_f4_cs(sc_step + static_cast<int64_t>(r) * sc_s3, s[r]);
            } else {
                store_f4(sc_step + static_cast<int64_t>(r) * sc_s3, s[r]);
            }
        }
    }
}

// ============================================================================
// Regime 2: 2-Stage PDL Pipeline (low-batch verify B<=2 and generic V!=64)
//   Stage 1 (`gdp_prep_8way_kernel`): Grid=(batch, num_heads, 2*N+2), Block=32 (1 warp/CTA)
//   Stage 2 (`gdp_state_1w4r_kernel`): Grid=(batch, num_heads, ceil(V/4)), Block=32 (1 warp/CTA)
// ============================================================================
template <int kN, bool kHasWindow, bool kDedup, bool kPdl>
__global__ void __launch_bounds__(32) gdp_prep_8way_kernel(
    const bf16* __restrict__ mixed_qkv,
    const bf16* __restrict__ a_in,
    const bf16* __restrict__ b_in,
    const bf16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ decay_upper,
    bf16* __restrict__ conv_states,
    const void* __restrict__ cache_indices,
    bool slots_i64,
    bf16* __restrict__ window,
    const void* __restrict__ window_rows,
    bool win_rows_i64,
    float* __restrict__ q_buf,
    float* __restrict__ k_buf,
    float* __restrict__ v_buf,
    float* __restrict__ alpha_buf,
    float* __restrict__ beta_buf,
    int64_t stride_x, int64_t stride_a, int64_t stride_b,
    int64_t w_sc, int64_t w_sw,
    int64_t ss, int64_t sc, int64_t st,
    int64_t ws, int64_t wt, int64_t wc, int64_t ww,
    int num_heads, int head_v_dim, int steps, float q_scale) {

    const int seq = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y);
    const int role = static_cast<int>(blockIdx.z);
    const int lane = threadIdx.x & 31;

    pdl_wait(kPdl);

    const int64_t slot = load_index(cache_indices, slots_i64, seq);
    if (slot < 0) {
        pdl_trigger(kPdl);
        return;
    }

    bf16* cs_slot = conv_states + slot * ss;
    bf16* win_slot = kHasWindow ? (window + load_index(window_rows, win_rows_i64, seq) * ws) : nullptr;
    const int v_dim_total = kN * num_heads * head_v_dim;
    const int k_dim_total = kN * num_heads * kHeadK;

    if (role < kN) {
        const int j = role;
        const int c_base = (j * num_heads + h) * head_v_dim;
        if (head_v_dim == 64) {
            const int c0 = c_base + lane * 2;
            bf162 s0, s1, s2, w0, w1, w2, w3;
            load_state2_packed(cs_slot, c0, sc, st, s0, s1, s2);
            load_w2_packed(conv_w, c0, w_sc, w_sw, w0, w1, w2, w3);
            const bool fast_dedup_win = kHasWindow && kDedup && (wc == 6) && (wt == 1) && (ww == 1) &&
                                        (steps == 4) && ((reinterpret_cast<uintptr_t>(win_slot) & 7) == 0);
            bf162 init_s1 = s1, init_s2 = s2, x0_save = s0;
            if constexpr (kHasWindow && kDedup) {
                if (!fast_dedup_win) {
                    bf16* wb0 = win_slot + static_cast<int64_t>(c0) * wc;
                    bf16* wb1 = wb0 + wc;
                    wb0[0] = __low2bfloat16(s1);  wb0[ww] = __low2bfloat16(s2);
                    wb1[0] = __high2bfloat16(s1); wb1[ww] = __high2bfloat16(s2);
                }
            }
            for (int step = 0; step < steps; ++step) {
                const int tok = seq * steps + step;
                bf162 xv = *reinterpret_cast<const bf162*>(mixed_qkv + static_cast<int64_t>(tok) * stride_x + c0);
                if constexpr (kHasWindow) { if (fast_dedup_win && step == 0) x0_save = xv; }
                float2 y = conv4_step_bf162(s0, s1, s2, xv, w0, w1, w2, w3);
                if constexpr (kHasWindow) {
                    if (!fast_dedup_win) {
                        bf16* wb0 = win_slot + static_cast<int64_t>(c0) * wc + step * wt;
                        bf16* wb1 = wb0 + wc;
                        if constexpr (!kDedup) {
                            wb0[0] = __low2bfloat16(s0);  wb0[ww] = __low2bfloat16(s1);
                            wb1[0] = __high2bfloat16(s0); wb1[ww] = __high2bfloat16(s1);
                        }
                        wb0[2 * ww] = __low2bfloat16(s2); wb1[2 * ww] = __high2bfloat16(s2);
                    }
                }
                *reinterpret_cast<float2*>(v_buf + ((static_cast<int64_t>(tok) * kN + j) * num_heads + h) * 64 + lane * 2) = y;
            }
            store_state2_packed(cs_slot, c0, sc, st, s0, s1, s2);
            if constexpr (kHasWindow) {
                if (fast_dedup_win) store_win2_dedup4(win_slot, c0, init_s1, init_s2, x0_save, s0, s1, s2);
            }
        } else {
            for (int v_off = lane; v_off < head_v_dim; v_off += 32) {
                const int c = c_base + v_off;
                bf16* st_ptr = cs_slot + static_cast<int64_t>(c) * sc;
                bf16 s0 = st_ptr[0], s1 = st_ptr[st], s2 = st_ptr[2 * st];
                const bf16* wp = conv_w + static_cast<int64_t>(c) * w_sc;
                const bf16 w0 = wp[0], w1 = wp[w_sw], w2 = wp[2 * w_sw], w3 = wp[3 * w_sw];
                bf16* w_base = kHasWindow ? (win_slot + static_cast<int64_t>(c) * wc) : nullptr;
                if constexpr (kHasWindow && kDedup) { w_base[0] = s1; w_base[ww] = s2; }
                for (int step = 0; step < steps; ++step) {
                    const int tok = seq * steps + step;
                    const bf16 xv = mixed_qkv[static_cast<int64_t>(tok) * stride_x + c];
                    const float y = conv4_step_bf16(s0, s1, s2, xv, w0, w1, w2, w3);
                    if constexpr (kHasWindow) {
                        if constexpr (!kDedup) { w_base[step * wt] = s0; w_base[step * wt + ww] = s1; }
                        w_base[step * wt + 2 * ww] = s2;
                    }
                    v_buf[((static_cast<int64_t>(tok) * kN + j) * num_heads + h) * head_v_dim + v_off] = y;
                }
                st_ptr[0] = s0; st_ptr[st] = s1; st_ptr[2 * st] = s2;
            }
        }
    } else if (role < 2 * kN + 1) {
        const bool is_q = (role == 2 * kN);
        const int j = is_q ? 0 : (role - kN);
        const int c_base = is_q ? (v_dim_total + k_dim_total + h * kHeadK)
                                : (v_dim_total + (j * num_heads + h) * kHeadK);
        const int k0 = lane * 4;
        const int c0 = c_base + k0;
        bf162 s0a, s1a, s2a, w0a, w1a, w2a, w3a;
        bf162 s0b, s1b, s2b, w0b, w1b, w2b, w3b;
        load_state2_packed(cs_slot, c0, sc, st, s0a, s1a, s2a);
        load_state2_packed(cs_slot, c0 + 2, sc, st, s0b, s1b, s2b);
        load_w2_packed(conv_w, c0, w_sc, w_sw, w0a, w1a, w2a, w3a);
        load_w2_packed(conv_w, c0 + 2, w_sc, w_sw, w0b, w1b, w2b, w3b);

        const bool fast_dedup_win = kHasWindow && kDedup && (wc == 6) && (wt == 1) && (ww == 1) &&
                                    (steps == 4) && ((reinterpret_cast<uintptr_t>(win_slot) & 15) == 0);
        bf162 is1a = s1a, is2a = s2a, x0a = s0a;
        bf162 is1b = s1b, is2b = s2b, x0b = s0b;
        if constexpr (kHasWindow && kDedup) {
            if (!fast_dedup_win) {
                bf16* wb0 = win_slot + static_cast<int64_t>(c0) * wc;
                wb0[0] = __low2bfloat16(s1a);  wb0[ww] = __low2bfloat16(s2a);  wb0 += wc;
                wb0[0] = __high2bfloat16(s1a); wb0[ww] = __high2bfloat16(s2a); wb0 += wc;
                wb0[0] = __low2bfloat16(s1b);  wb0[ww] = __low2bfloat16(s2b);  wb0 += wc;
                wb0[0] = __high2bfloat16(s1b); wb0[ww] = __high2bfloat16(s2b);
            }
        }
        for (int step = 0; step < steps; ++step) {
            const int tok = seq * steps + step;
            uint2 xr = *reinterpret_cast<const uint2*>(mixed_qkv + static_cast<int64_t>(tok) * stride_x + c0);
            bf162 xa = *reinterpret_cast<const bf162*>(&xr.x);
            bf162 xb = *reinterpret_cast<const bf162*>(&xr.y);
            if constexpr (kHasWindow) { if (fast_dedup_win && step == 0) { x0a = xa; x0b = xb; } }
            float2 ya = conv4_step_bf162(s0a, s1a, s2a, xa, w0a, w1a, w2a, w3a);
            float2 yb = conv4_step_bf162(s0b, s1b, s2b, xb, w0b, w1b, w2b, w3b);
            if constexpr (kHasWindow) {
                if (!fast_dedup_win) {
                    bf16* wb0 = win_slot + static_cast<int64_t>(c0) * wc + step * wt;
                    if constexpr (!kDedup) {
                        wb0[0] = __low2bfloat16(s0a);  wb0[ww] = __low2bfloat16(s1a);  wb0[2 * ww] = __low2bfloat16(s2a);  wb0 += wc;
                        wb0[0] = __high2bfloat16(s0a); wb0[ww] = __high2bfloat16(s1a); wb0[2 * ww] = __high2bfloat16(s2a); wb0 += wc;
                        wb0[0] = __low2bfloat16(s0b);  wb0[ww] = __low2bfloat16(s1b);  wb0[2 * ww] = __low2bfloat16(s2b);  wb0 += wc;
                        wb0[0] = __high2bfloat16(s0b); wb0[ww] = __high2bfloat16(s1b); wb0[2 * ww] = __high2bfloat16(s2b);
                    } else {
                        wb0[2 * ww] = __low2bfloat16(s2a);  wb0 += wc;
                        wb0[2 * ww] = __high2bfloat16(s2a); wb0 += wc;
                        wb0[2 * ww] = __low2bfloat16(s2b);  wb0 += wc;
                        wb0[2 * ww] = __high2bfloat16(s2b);
                    }
                }
            }
            float sq = ya.x * ya.x + ya.y * ya.y + yb.x * yb.x + yb.y * yb.y;
            float inv_norm = rsqrtf(warp_sum(sq) + 1e-6f);
            if (is_q) inv_norm *= q_scale;
            float4 ov = make_float4(ya.x * inv_norm, ya.y * inv_norm, yb.x * inv_norm, yb.y * inv_norm);
            if (is_q) store_f4(q_buf + (static_cast<int64_t>(tok) * num_heads + h) * kHeadK + k0, ov);
            else      store_f4(k_buf + ((static_cast<int64_t>(tok) * kN + j) * num_heads + h) * kHeadK + k0, ov);
        }
        store_state2_packed(cs_slot, c0, sc, st, s0a, s1a, s2a);
        store_state2_packed(cs_slot, c0 + 2, sc, st, s0b, s1b, s2b);
        if constexpr (kHasWindow) {
            if (fast_dedup_win) {
                store_win4_dedup4(win_slot, c0, is1a, is2a, x0a, s0a, s1a, s2a,
                                  is1b, is2b, x0b, s0b, s1b, s2b);
            }
        }
    } else if (role == 2 * kN + 1 && lane < steps) {
        const float neg_exp_A = -expf(A_log[h]);
        const float dt_val = dt_bias[h];
        const bool has_upper = (decay_upper != nullptr);
        const float upper_val = has_upper ? decay_upper[h] : 0.0f;
        const int tok = seq * steps + lane;
        float a_val = __bfloat162float(a_in[static_cast<int64_t>(tok) * stride_a + h]);
        if (has_upper) a_val = __bfloat162float(__float2bfloat16_rn(fminf(a_val, upper_val)));
        alpha_buf[static_cast<int64_t>(tok) * num_heads + h] =
            expf(neg_exp_A * softplus_f32(a_val + dt_val));
#pragma unroll
        for (int j = 0; j < kN; ++j) {
            float b_val = __bfloat162float(b_in[static_cast<int64_t>(tok) * stride_b + j * num_heads + h]);
            beta_buf[(static_cast<int64_t>(tok) * kN + j) * num_heads + h] = sigmoid_f32(b_val);
        }
    }

    pdl_trigger(kPdl);
}

template <int kN, bool kVerify, bool kPdl, bool kStreamStates>
__global__ void __launch_bounds__(32) gdp_state_1w4r_kernel(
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
    int64_t s_s0, int64_t s_s1, int64_t s_s2,
    int64_t sc_s0, int64_t sc_s1, int64_t sc_s2, int64_t sc_s3,
    int num_heads, int head_v_dim, int steps) {

    const int seq = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y);
    const int iv  = static_cast<int>(blockIdx.z);
    const int lane = threadIdx.x & 31;
    const int v_base = iv * 4;
    const int k0 = lane * 4;
    const bool full4 = (v_base + 3 < head_v_dim);

    const int64_t slot = load_index(cache_indices, slots_i64, seq);
    if (slot < 0) {
        pdl_wait(kPdl);
        if (lane == 0) {
            const bf16 z = __float2bfloat16_rn(0.0f);
            for (int step = 0; step < steps; ++step) {
                const int tok = seq * steps + step;
                bf16* o_ptr = out + (static_cast<int64_t>(tok) * num_heads + h) * head_v_dim + v_base;
                if (full4) {
                    *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (v_base + r < head_v_dim) o_ptr[r] = z;
                    }
                }
            }
        }
        return;
    }

    // PRE-WAIT HBM LOAD: overlap ssm_states read with Stage 1 conv1d + L2-norm via SM120 PDL.
    float* st_head = ssm_states + slot * s_s0 + static_cast<int64_t>(h) * s_s1 +
                     static_cast<int64_t>(v_base) * s_s2 + k0;
    float4 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        s[r] = (full4 || (v_base + r < head_v_dim))
                   ? load_f4_ca(st_head + static_cast<int64_t>(r) * s_s2)
                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int64_t sc_row = load_index(scratch_rows, sc_rows_i64, seq);
    float* sc_head = scratch + sc_row * sc_s0 + static_cast<int64_t>(h) * sc_s2 +
                     static_cast<int64_t>(v_base) * sc_s3 + k0;

    pdl_wait(kPdl);

    for (int step = 0; step < steps; ++step) {
        const int tok = seq * steps + step;
        const float alpha = alpha_buf[static_cast<int64_t>(tok) * num_heads + h];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r].x *= alpha; s[r].y *= alpha; s[r].z *= alpha; s[r].w *= alpha;
        }

#pragma unroll
        for (int j = 0; j < kN; ++j) {
            const float4 kv = load_f4(k_buf + ((static_cast<int64_t>(tok) * kN + j) * num_heads + h) * kHeadK + k0);
            const float beta = beta_buf[(static_cast<int64_t>(tok) * kN + j) * num_heads + h];
            const float* vp = v_buf + ((static_cast<int64_t>(tok) * kN + j) * num_heads + h) * head_v_dim + v_base;
            const float vv0 = (full4 || (v_base + 0 < head_v_dim)) ? vp[0] : 0.0f;
            const float vv1 = (full4 || (v_base + 1 < head_v_dim)) ? vp[1] : 0.0f;
            const float vv2 = (full4 || (v_base + 2 < head_v_dim)) ? vp[2] : 0.0f;
            const float vv3 = (full4 || (v_base + 3 < head_v_dim)) ? vp[3] : 0.0f;

            float d0 = s[0].x * kv.x + s[0].y * kv.y + s[0].z * kv.z + s[0].w * kv.w;
            float d1 = s[1].x * kv.x + s[1].y * kv.y + s[1].z * kv.z + s[1].w * kv.w;
            float d2 = s[2].x * kv.x + s[2].y * kv.y + s[2].z * kv.z + s[2].w * kv.w;
            float d3 = s[3].x * kv.x + s[3].y * kv.y + s[3].z * kv.z + s[3].w * kv.w;
            warp_sum4(d0, d1, d2, d3);

            const float dl0 = beta * (vv0 - d0), dl1 = beta * (vv1 - d1);
            const float dl2 = beta * (vv2 - d2), dl3 = beta * (vv3 - d3);
            s[0].x = fmaf(dl0, kv.x, s[0].x); s[0].y = fmaf(dl0, kv.y, s[0].y); s[0].z = fmaf(dl0, kv.z, s[0].z); s[0].w = fmaf(dl0, kv.w, s[0].w);
            s[1].x = fmaf(dl1, kv.x, s[1].x); s[1].y = fmaf(dl1, kv.y, s[1].y); s[1].z = fmaf(dl1, kv.z, s[1].z); s[1].w = fmaf(dl1, kv.w, s[1].w);
            s[2].x = fmaf(dl2, kv.x, s[2].x); s[2].y = fmaf(dl2, kv.y, s[2].y); s[2].z = fmaf(dl2, kv.z, s[2].z); s[2].w = fmaf(dl2, kv.w, s[2].w);
            s[3].x = fmaf(dl3, kv.x, s[3].x); s[3].y = fmaf(dl3, kv.y, s[3].y); s[3].z = fmaf(dl3, kv.z, s[3].z); s[3].w = fmaf(dl3, kv.w, s[3].w);
        }

        const float4 qv = load_f4(q_buf + (static_cast<int64_t>(tok) * num_heads + h) * kHeadK + k0);
        float o0 = s[0].x * qv.x + s[0].y * qv.y + s[0].z * qv.z + s[0].w * qv.w;
        float o1 = s[1].x * qv.x + s[1].y * qv.y + s[1].z * qv.z + s[1].w * qv.w;
        float o2 = s[2].x * qv.x + s[2].y * qv.y + s[2].z * qv.z + s[2].w * qv.w;
        float o3 = s[3].x * qv.x + s[3].y * qv.y + s[3].z * qv.z + s[3].w * qv.w;
        warp_sum4(o0, o1, o2, o3);

        if (lane == 0) {
            bf16* o_ptr = out + (static_cast<int64_t>(tok) * num_heads + h) * head_v_dim + v_base;
            if (full4 && ((reinterpret_cast<uintptr_t>(o_ptr) & 7) == 0)) {
                uint2 ov;
                bf16* op = reinterpret_cast<bf16*>(&ov);
                op[0] = __float2bfloat16_rn(o0); op[1] = __float2bfloat16_rn(o1);
                op[2] = __float2bfloat16_rn(o2); op[3] = __float2bfloat16_rn(o3);
                *reinterpret_cast<uint2*>(o_ptr) = ov;
            } else {
                if (v_base + 0 < head_v_dim) o_ptr[0] = __float2bfloat16_rn(o0);
                if (v_base + 1 < head_v_dim) o_ptr[1] = __float2bfloat16_rn(o1);
                if (v_base + 2 < head_v_dim) o_ptr[2] = __float2bfloat16_rn(o2);
                if (v_base + 3 < head_v_dim) o_ptr[3] = __float2bfloat16_rn(o3);
            }
        }

        if constexpr (kVerify) {
            float* sc_step = sc_head + static_cast<int64_t>(step) * sc_s1;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (full4 || (v_base + r < head_v_dim)) {
                    if constexpr (kStreamStates) {
                        store_f4_cs(sc_step + static_cast<int64_t>(r) * sc_s3, s[r]);
                    } else {
                        store_f4(sc_step + static_cast<int64_t>(r) * sc_s3, s[r]);
                    }
                }
            }
        }
    }

    if constexpr (!kVerify) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (full4 || (v_base + r < head_v_dim)) {
                store_f4_wb(st_head + static_cast<int64_t>(r) * s_s2, s[r]);
            }
        }
    }
}

// ============================================================================
// Persistent Grow-Only L2-Resident Workspace (used only by Regime 2: B<=2 verify / V!=64)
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
    Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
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

template <int kN, bool kHasWin, bool kDed, bool kStreamStates>
inline void launch_gdp_fused_verify(const GdpLaunchArgs& p) {
    const size_t smem_bytes =
        static_cast<size_t>(p.steps) * (kN * 128 + 128 + kN * 64 + 1 + kN) * sizeof(float);
    launch_with_pdl(
        gdp_fused_verify_kernel<kN, kHasWin, kDed, kStreamStates>,
        dim3(static_cast<unsigned>(p.num_heads), static_cast<unsigned>(p.batch)),
        dim3(256),
        smem_bytes,
        p.stream,
        false,
        p.x_ptr, p.a_ptr, p.b_ptr, p.cw_ptr, p.A_ptr, p.dt_ptr, p.upper_ptr,
        p.cs_ptr, p.ssm_ptr, p.slot_ptr, p.slots_i64,
        p.win_ptr, p.win_rows_ptr, p.win_rows_i64,
        p.sc_ptr, p.sc_rows_ptr, p.sc_rows_i64,
        p.out_ptr,
        p.stride_x, p.stride_a, p.stride_b,
        p.w_sc, p.w_sw,
        p.ss, p.sc, p.st,
        p.ws, p.wt, p.wc, p.ww,
        p.s_s0, p.s_s1, p.s_s2,
        p.sc_s0, p.sc_s1, p.sc_s2, p.sc_s3,
        p.num_heads, p.steps, p.q_scale);
}

template <int kN, bool kHasWin, bool kDed, bool kVer, bool kPdl, bool kStreamStates>
inline void launch_gdp_2stage(const GdpLaunchArgs& p) {
    launch_with_pdl(
        gdp_prep_8way_kernel<kN, kHasWin, kDed, kPdl>,
        dim3(static_cast<unsigned>(p.batch),
             static_cast<unsigned>(p.num_heads),
             static_cast<unsigned>(2 * kN + 2)),
        dim3(32),
        0,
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

    const int v_tiles = (p.head_v_dim + 3) / 4;
    launch_with_pdl(
        gdp_state_1w4r_kernel<kN, kVer, kPdl, kStreamStates>,
        dim3(static_cast<unsigned>(p.batch),
             static_cast<unsigned>(p.num_heads),
             static_cast<unsigned>(v_tiles)),
        dim3(32),
        0,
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

template <int kN, bool kStreamStates>
inline void dispatch_gdp_n_stream(
    const GdpLaunchArgs& p, bool use_fused, bool is_verify, bool has_window, bool dedup, bool pdl) {
    if (use_fused) {
        if (!is_verify && !has_window && p.steps == 1) {
            launch_with_pdl(
                gdp_fused_decode_kernel<kN>,
                dim3(static_cast<unsigned>(p.num_heads), static_cast<unsigned>(p.batch)),
                dim3(256),
                0,
                p.stream,
                false,
                p.x_ptr, p.a_ptr, p.b_ptr, p.cw_ptr, p.A_ptr, p.dt_ptr, p.upper_ptr,
                p.cs_ptr, p.ssm_ptr, p.slot_ptr, p.slots_i64,
                p.out_ptr,
                p.stride_x, p.stride_a, p.stride_b,
                p.w_sc, p.w_sw,
                p.ss, p.sc, p.st,
                p.s_s0, p.s_s1, p.s_s2,
                p.num_heads, p.q_scale);
            return;
        }
        if (has_window) {
            if (dedup) launch_gdp_fused_verify<kN, true, true, kStreamStates>(p);
            else       launch_gdp_fused_verify<kN, true, false, kStreamStates>(p);
        } else {
            launch_gdp_fused_verify<kN, false, false, kStreamStates>(p);
        }
        return;
    }

    if (pdl) {
        if (is_verify) {
            if (has_window) {
                if (dedup) launch_gdp_2stage<kN, true, true, true, true, kStreamStates>(p);
                else       launch_gdp_2stage<kN, true, false, true, true, kStreamStates>(p);
            } else {
                launch_gdp_2stage<kN, false, false, true, true, kStreamStates>(p);
            }
        } else {
            if (has_window) {
                if (dedup) launch_gdp_2stage<kN, true, true, false, true, false>(p);
                else       launch_gdp_2stage<kN, true, false, false, true, false>(p);
            } else {
                launch_gdp_2stage<kN, false, false, false, true, false>(p);
            }
        }
    } else {
        if (is_verify) {
            if (has_window) {
                if (dedup) launch_gdp_2stage<kN, true, true, true, false, kStreamStates>(p);
                else       launch_gdp_2stage<kN, true, false, true, false, kStreamStates>(p);
            } else {
                launch_gdp_2stage<kN, false, false, true, false, kStreamStates>(p);
            }
        } else {
            if (has_window) {
                if (dedup) launch_gdp_2stage<kN, true, true, false, false, false>(p);
                else       launch_gdp_2stage<kN, true, false, false, false, false>(p);
            } else {
                launch_gdp_2stage<kN, false, false, false, false, false>(p);
            }
        }
    }
}

template <int kN>
inline void dispatch_gdp_n(
    const GdpLaunchArgs& p, bool use_fused, bool is_verify, bool has_window, bool dedup, bool pdl) {
    if (gdp_stream_states_enabled()) {
        dispatch_gdp_n_stream<kN, true>(p, use_fused, is_verify, has_window, dedup, pdl);
    } else {
        dispatch_gdp_n_stream<kN, false>(p, use_fused, is_verify, has_window, dedup, pdl);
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

    const int batch = tokens / s;
    const bool has_window = window_opt.has_value() && window_rows_opt.has_value();
    const bool is_verify = scratch_opt.has_value() && scratch_rows_opt.has_value();

    // Regime selection (Cold-L2 calibrated on SM120 RTX PRO 6000):
    //   - Decode (steps==1, V==64): single-kernel SMEM-fused wins across ALL batches (B=1..16).
    //   - Verify (steps>1, V==64): 2-stage PDL 8-way+1w4r wins at B<=2 (full 188-SM saturation);
    //     single-kernel SMEM-fused (3 CTAs/SM, 0 spills) wins at B>=3 (zero q/k/v traffic & zero wave tail).
    //   - Generic V!=64: 2-stage PDL handles arbitrary head_v_dim cleanly.
    const bool use_fused = (head_v_dim == 64) &&
                           ((s == 1 && !is_verify && !has_window) || (is_verify && batch >= 3));

    if (!use_fused) {
        TORCH_CHECK(g_gdp_ws.ensure(mixed_qkv, tokens, num_heads, head_v_dim, n),
                    "gdp_decode_verify_sm120: workspace not preallocated before CUDA graph capture");
    }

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
    if (!use_fused) {
        p.q_buf = g_gdp_ws.q_buf.data_ptr<float>();
        p.k_buf = g_gdp_ws.k_buf.data_ptr<float>();
        p.v_buf = g_gdp_ws.v_buf.data_ptr<float>();
        p.alpha_buf = g_gdp_ws.alpha_buf.data_ptr<float>();
        p.beta_buf = g_gdp_ws.beta_buf.data_ptr<float>();
    }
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
    p.batch = batch;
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
        dispatch_gdp_n<3>(p, use_fused, is_verify, has_window, dedup, pdl);
    } else if (n == 2) {
        dispatch_gdp_n<2>(p, use_fused, is_verify, has_window, dedup, pdl);
    } else {
        dispatch_gdp_n<1>(p, use_fused, is_verify, has_window, dedup, pdl);
    }

    return out;
}
