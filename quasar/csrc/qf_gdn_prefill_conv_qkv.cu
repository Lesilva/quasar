// SPDX-License-Identifier: Apache-2.0
// Quasar v0.32.0 Wave 2C: SM120 1-Pass Fused GDN Prefill
//   causal_conv1d (W=4) + SiLU + conv_state update + QKV split + Q/K L2Norm
//
// Fuses SGLang's 2-kernel GDN prefill frontend (causal_conv1d_fn + 0102
// gdn_prefill_qkv_prepare_kernel) into ONE SM120/SM121 AOT CUDA kernel with:
//   - ZERO intermediate conv_out HBM traffic (-5.76 GB/4K on Qwen3.8, -3.84 GB/4K on Qwen4-35B)
//   - Direct row-major [T, D_total] input with arbitrary row stride (zero .transpose() / copy)
//   - Arbitrary conv_states [num_slots, D_total, >=3] strides (packed, slot-pitched, or transposed)
//   - 1 warp (32 threads) = 1 head (head_dim in {64, 128, 256}, 2/4/8 channels per thread):
//       * Coalesced 256B/warp loads (ld.global.nc.L2::256B.v2.u32) & stores (st.global.v2.u32)
//       * ZERO shared memory & ZERO __syncthreads() in the token loop (5-op warp shuffle L2Norm)
//       * 2-token register software pipelining to saturate SM120 1.8 TB/s HBM3e
//       * V heads skip L2Norm reduction completely (compile-time if constexpr)
//       * Q/K heads round SiLU output through BF16 before FP32 L2Norm to match 0102 bit-for-bit
//   - 100% CUDA Graph capture safe (grid depends only on static T and H_total; reads query_start_loc,
//     cache_indices, has_initial_state on device with zero host-device sync)
//   - Race-free multi-sequence varlen via adjusted tile boundaries adj(k):
//       * Every tile k owns [adj(k), adj(k+1)) where boundaries landing 1-2 tokens after a
//         sequence start shift left to seq_start, guaranteeing:
//           1. Exact partition of [0, total_valid_tokens) with zero gaps/overlaps
//           2. No mid-sequence tile ever starts at rel < 3 (never reads conv_states)
//           3. Only the unique tile owning seq_start ever reads or writes conv_states[slot]
//   - SM90+/SM120+ Programmatic Dependent Launch (PDL): loads static weights/bias and resolves
//     tile bounds BEFORE griddepcontrol.wait, and triggers downstream GDN prefill dependents.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <tuple>

namespace {

using bf16 = __nv_bfloat16;

constexpr int kConvWidth = 4;
constexpr int kStateLen = kConvWidth - 1;  // 3

// ============================================================================
// SM120 PTX / PDL Primitives
// ============================================================================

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

__device__ __forceinline__ uint32_t load_u32_nc(void const* ptr) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
#else
    r = *reinterpret_cast<uint32_t const*>(ptr);
#endif
    return r;
}

__device__ __forceinline__ uint2 load_u2_nc(void const* ptr) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("ld.global.nc.L2::256B.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
#else
    r = *reinterpret_cast<uint2 const*>(ptr);
#endif
    return r;
}

__device__ __forceinline__ uint4 load_u4_nc(void const* ptr) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
#else
    r = *reinterpret_cast<uint4 const*>(ptr);
#endif
    return r;
}

__device__ __forceinline__ float load_scalar_as_f32(void const* base, int64_t offset, bool is_fp32) {
    if (is_fp32) {
        return reinterpret_cast<float const*>(base)[offset];
    }
    return __bfloat162float(reinterpret_cast<bf16 const*>(base)[offset]);
}

__device__ __forceinline__ void store_scalar_from_f32(void* base, int64_t offset, float val, bool is_fp32) {
    if (is_fp32) {
        reinterpret_cast<float*>(base)[offset] = val;
    } else {
        reinterpret_cast<bf16*>(base)[offset] = __float2bfloat16_rn(val);
    }
}

__device__ __forceinline__ int32_t read_index(void const* ptr, int32_t idx, bool is_i64) {
    if (is_i64) {
        return static_cast<int32_t>(reinterpret_cast<int64_t const*>(ptr)[idx]);
    }
    return reinterpret_cast<int32_t const*>(ptr)[idx];
}

// ============================================================================
// Kernel Parameter Block
// ============================================================================

struct GdnPrefillConvQkvParams {
    bf16 const* x;               // [T, D_total] BF16 (stride(1) == 1)
    void const* weight;          // [D_total, 4] BF16 or FP32
    void const* bias;            // optional [D_total] BF16 or FP32
    void* conv_states;           // optional [num_cache_lines, D_total, >=3] BF16 or FP32
    void const* query_start_loc; // [B + 1] int32 or int64
    void const* cache_indices;   // optional [B] int32 or int64
    uint8_t const* has_init;     // optional [B] bool/uint8
    bf16* q_out;                 // [T, H_qk, D] BF16 contiguous
    bf16* k_out;                 // [T, H_qk, D] BF16 contiguous
    bf16* v_out;                 // [T, H_v,  D] BF16 contiguous

    int64_t stride_x_tok;
    int64_t stride_w_dim;
    int64_t stride_w_tap;
    int64_t stride_bias;
    int64_t stride_cs_slot;
    int64_t stride_cs_dim;
    int64_t stride_cs_tok;

    int32_t total_tokens;
    int32_t num_seqs;
    int32_t num_cache_lines;
    int32_t num_k_heads;
    int32_t num_v_heads;
    int32_t pad_slot_id;
    float eps;

    bool weight_fp32;
    bool bias_fp32;
    bool cs_fp32;
    bool qsl_i64;
    bool ci_i64;
    bool x_vec_aligned;
    bool pdl;
};

// ============================================================================
// Varlen Binary Search & Race-Free Adjusted Tile Boundaries
// ============================================================================

// Returns the largest sequence index s in [0, num_seqs) with qsl[s] <= pos < qsl[s + 1],
// or num_seqs if pos >= total_valid. Automatically skips zero-length sequences.
__device__ __forceinline__ int32_t find_seq_for_token(
        void const* qsl, int32_t num_seqs, int32_t total_valid, int32_t pos, bool qsl_i64) {
    if (pos >= total_valid) return num_seqs;
    int32_t lo = 0;
    int32_t hi = num_seqs;
    while (lo < hi) {
        int32_t const mid = (lo + hi + 1) >> 1;
        if (read_index(qsl, mid, qsl_i64) <= pos) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// Shifts a nominal tile boundary left to seq_start if it falls 1 or 2 tokens after seq_start.
// With BT >= 4, adj(0)=0 <= adj(1) <= ... <= adj(num_tiles)=total_valid forms an exact
// partition of [0, total_valid) where:
//   - No mid-sequence tile starts at rel < 3 (never reads conv_states)
//   - Only the unique tile owning seq_start ever reads or updates conv_states[slot]
__device__ __forceinline__ int32_t adjusted_boundary(
        void const* qsl, int32_t num_seqs, int32_t total_valid, int32_t nominal_pos, bool qsl_i64) {
    if (nominal_pos <= 0) return 0;
    if (nominal_pos >= total_valid) return total_valid;
    int32_t const s = find_seq_for_token(qsl, num_seqs, total_valid, nominal_pos, qsl_i64);
    if (s >= num_seqs) return total_valid;
    int32_t const seq_start = read_index(qsl, s, qsl_i64);
    return (nominal_pos - seq_start < kStateLen) ? seq_start : nominal_pos;
}

// ============================================================================
// Vector Pack / Unpack Helpers for kElems in {2, 4, 8}
// ============================================================================

template <int kElems>
struct VecStorage;

template <>
struct VecStorage<2> {
    using type = uint32_t;
    __device__ __forceinline__ static type zero() { return 0u; }
    __device__ __forceinline__ static type load_nc(bf16 const* ptr) { return load_u32_nc(ptr); }
    __device__ __forceinline__ static type load_scalar(bf16 const* ptr) {
        __nv_bfloat162 v = __halves2bfloat162(ptr[0], ptr[1]);
        return *reinterpret_cast<uint32_t const*>(&v);
    }
    __device__ __forceinline__ static void unpack(type raw, float out[2]) {
        float2 f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw));
        out[0] = f.x;
        out[1] = f.y;
    }
    __device__ __forceinline__ static void store(bf16* ptr, float const in[2]) {
        __nv_bfloat162 v = __floats2bfloat162_rn(in[0], in[1]);
        *reinterpret_cast<uint32_t*>(ptr) = *reinterpret_cast<uint32_t const*>(&v);
    }
};

template <>
struct VecStorage<4> {
    using type = uint2;
    __device__ __forceinline__ static type zero() { return make_uint2(0u, 0u); }
    __device__ __forceinline__ static type load_nc(bf16 const* ptr) { return load_u2_nc(ptr); }
    __device__ __forceinline__ static type load_scalar(bf16 const* ptr) {
        __nv_bfloat162 v0 = __halves2bfloat162(ptr[0], ptr[1]);
        __nv_bfloat162 v1 = __halves2bfloat162(ptr[2], ptr[3]);
        return make_uint2(*reinterpret_cast<uint32_t const*>(&v0), *reinterpret_cast<uint32_t const*>(&v1));
    }
    __device__ __forceinline__ static void unpack(type raw, float out[4]) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw.y));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    }
    __device__ __forceinline__ static void store(bf16* ptr, float const in[4]) {
        __nv_bfloat162 v0 = __floats2bfloat162_rn(in[0], in[1]);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(in[2], in[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t const*>(&v0);
        u.y = *reinterpret_cast<uint32_t const*>(&v1);
        *reinterpret_cast<uint2*>(ptr) = u;
    }
};

template <>
struct VecStorage<8> {
    using type = uint4;
    __device__ __forceinline__ static type zero() { return make_uint4(0u, 0u, 0u, 0u); }
    __device__ __forceinline__ static type load_nc(bf16 const* ptr) { return load_u4_nc(ptr); }
    __device__ __forceinline__ static type load_scalar(bf16 const* ptr) {
        __nv_bfloat162 v0 = __halves2bfloat162(ptr[0], ptr[1]);
        __nv_bfloat162 v1 = __halves2bfloat162(ptr[2], ptr[3]);
        __nv_bfloat162 v2 = __halves2bfloat162(ptr[4], ptr[5]);
        __nv_bfloat162 v3 = __halves2bfloat162(ptr[6], ptr[7]);
        return make_uint4(
            *reinterpret_cast<uint32_t const*>(&v0),
            *reinterpret_cast<uint32_t const*>(&v1),
            *reinterpret_cast<uint32_t const*>(&v2),
            *reinterpret_cast<uint32_t const*>(&v3));
    }
    __device__ __forceinline__ static void unpack(type raw, float out[8]) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw.w));
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
    }
    __device__ __forceinline__ static void store(bf16* ptr, float const in[8]) {
        __nv_bfloat162 v0 = __floats2bfloat162_rn(in[0], in[1]);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(in[2], in[3]);
        __nv_bfloat162 v2 = __floats2bfloat162_rn(in[4], in[5]);
        __nv_bfloat162 v3 = __floats2bfloat162_rn(in[6], in[7]);
        uint4 u;
        u.x = *reinterpret_cast<uint32_t const*>(&v0);
        u.y = *reinterpret_cast<uint32_t const*>(&v1);
        u.z = *reinterpret_cast<uint32_t const*>(&v2);
        u.w = *reinterpret_cast<uint32_t const*>(&v3);
        *reinterpret_cast<uint4*>(ptr) = u;
    }
};

template <int kElems>
__device__ __forceinline__ void load_x_token(
        GdnPrefillConvQkvParams const& p, int32_t tok, int32_t chan_base, float out[kElems]) {
    using VS = VecStorage<kElems>;
    bf16 const* ptr = p.x + static_cast<int64_t>(tok) * p.stride_x_tok + chan_base;
    typename VS::type raw = p.x_vec_aligned ? VS::load_nc(ptr) : VS::load_scalar(ptr);
    VS::unpack(raw, out);
}

template <int kElems>
__device__ __forceinline__ void load_conv_state(
        GdnPrefillConvQkvParams const& p,
        int32_t slot,
        int32_t chan_base,
        float s0[kElems],
        float s1[kElems],
        float s2[kElems]) {
    int64_t const slot_off = static_cast<int64_t>(slot) * p.stride_cs_slot;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        int64_t const c_off = slot_off + static_cast<int64_t>(chan_base + e) * p.stride_cs_dim;
        s0[e] = load_scalar_as_f32(p.conv_states, c_off + 0 * p.stride_cs_tok, p.cs_fp32);
        s1[e] = load_scalar_as_f32(p.conv_states, c_off + 1 * p.stride_cs_tok, p.cs_fp32);
        s2[e] = load_scalar_as_f32(p.conv_states, c_off + 2 * p.stride_cs_tok, p.cs_fp32);
    }
}

template <int kElems>
__device__ __forceinline__ void store_conv_state(
        GdnPrefillConvQkvParams const& p,
        int32_t slot,
        int32_t chan_base,
        float const s0[kElems],
        float const s1[kElems],
        float const s2[kElems]) {
    int64_t const slot_off = static_cast<int64_t>(slot) * p.stride_cs_slot;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        int64_t const c_off = slot_off + static_cast<int64_t>(chan_base + e) * p.stride_cs_dim;
        store_scalar_from_f32(p.conv_states, c_off + 0 * p.stride_cs_tok, s0[e], p.cs_fp32);
        store_scalar_from_f32(p.conv_states, c_off + 1 * p.stride_cs_tok, s1[e], p.cs_fp32);
        store_scalar_from_f32(p.conv_states, c_off + 2 * p.stride_cs_tok, s2[e], p.cs_fp32);
    }
}

// ============================================================================
// Pipelined Hot Token Segment Loop (Zero SMEM, Zero __syncthreads)
// ============================================================================

template <int kElems, bool kVecAligned>
__device__ __forceinline__ typename VecStorage<kElems>::type load_x_raw(
        bf16 const* __restrict__ x_chan_base, int64_t stride_x_tok, int32_t tok) {
    using VS = VecStorage<kElems>;
    bf16 const* ptr = x_chan_base + static_cast<int64_t>(tok) * stride_x_tok;
    if constexpr (kVecAligned) {
        return VS::load_nc(ptr);
    } else {
        return VS::load_scalar(ptr);
    }
}

template <int kElems, bool kSilu, bool kDoL2Norm, bool kVecAligned>
__device__ __forceinline__ void run_segment_loop(
        GdnPrefillConvQkvParams const& p,
        bf16 const* __restrict__ x_chan_base,
        bf16* __restrict__ out_base,
        int64_t out_tok_stride,
        int32_t cur_t,
        int32_t seg_end,
        float const w[kElems][kConvWidth],
        float const b[kElems],
        float s0[kElems],
        float s1[kElems],
        float s2[kElems]) {
    using VS = VecStorage<kElems>;
    using RawT = typename VS::type;

    int32_t const seg_len = seg_end - cur_t;
    RawT x_r0 = load_x_raw<kElems, kVecAligned>(x_chan_base, p.stride_x_tok, cur_t);
    RawT x_r1 = (seg_len > 1)
        ? load_x_raw<kElems, kVecAligned>(x_chan_base, p.stride_x_tok, cur_t + 1)
        : VS::zero();

    for (int32_t t = cur_t; t < seg_end; ++t) {
        RawT x_r2 = (t + 2 < seg_end)
            ? load_x_raw<kElems, kVecAligned>(x_chan_base, p.stride_x_tok, t + 2)
            : VS::zero();

        float xc[kElems];
        VS::unpack(x_r0, xc);

        float y[kElems];
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            float acc = b[e];
            acc = fmaf(s0[e], w[e][0], acc);
            acc = fmaf(s1[e], w[e][1], acc);
            acc = fmaf(s2[e], w[e][2], acc);
            acc = fmaf(xc[e], w[e][3], acc);

            s0[e] = s1[e];
            s1[e] = s2[e];
            s2[e] = xc[e];

            if constexpr (kSilu) {
                acc = acc / (1.0f + expf(-acc));
            }
            y[e] = acc;
        }

        if constexpr (kDoL2Norm) {
            // Round SiLU output to BF16 before FP32 L2Norm to match the 2-step
            // causal_conv1d_fn (BF16) -> 0102 gdn_prefill_qkv_prepare_kernel pipeline.
            float sq = 0.0f;
#pragma unroll
            for (int e = 0; e < kElems; e += 2) {
                __nv_bfloat162 const q2 = __floats2bfloat162_rn(y[e], y[e + 1]);
                float2 const qf = __bfloat1622float2(q2);
                y[e] = qf.x;
                y[e + 1] = qf.y;
                sq = fmaf(qf.x, qf.x, sq);
                sq = fmaf(qf.y, qf.y, sq);
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 16);
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            float const inv = rsqrtf(sq + p.eps);
#pragma unroll
            for (int e = 0; e < kElems; ++e) {
                y[e] *= inv;
            }
        }

        VS::store(out_base + static_cast<int64_t>(t) * out_tok_stride, y);

        x_r0 = x_r1;
        x_r1 = x_r2;
    }
}

// ============================================================================
// Main Fused Kernel: 1 Warp = 1 Head, kWarpsPerCta Heads per CTA
// ============================================================================

template <int kHeadDim, int kBT, int kWarpsPerCta, bool kSilu>
__global__ void __launch_bounds__(kWarpsPerCta * 32)
qf_gdn_prefill_conv_qkv_kernel(const __grid_constant__ GdnPrefillConvQkvParams p) {
    static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256, "head_dim must be 64, 128, or 256");
    static_assert(kBT >= 4, "kBT must be >= 4 for adjusted boundary monotonicity");
    constexpr int kElems = kHeadDim / 32;

    int32_t const warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    int32_t const lane = static_cast<int32_t>(threadIdx.x & 31);
    int32_t const head_idx = static_cast<int32_t>(blockIdx.y) * kWarpsPerCta + warp_id;
    int32_t const total_heads = 2 * p.num_k_heads + p.num_v_heads;
    if (head_idx >= total_heads) return;

    int32_t const tile_idx = static_cast<int32_t>(blockIdx.x);

    // Phase 1 (PRE-WAIT PDL): Resolve varlen tile bounds + load static conv weights & bias.
    // Neither query_start_loc nor static weights depend on upstream in_proj_qkvz GEMM output.
    int32_t total_valid = 0;
    int32_t t_start = 0;
    int32_t t_end = 0;
    int32_t first_seq = 0;
    if (lane == 0) {
        total_valid = min(p.total_tokens, read_index(p.query_start_loc, p.num_seqs, p.qsl_i64));
        t_start = adjusted_boundary(p.query_start_loc, p.num_seqs, total_valid, tile_idx * kBT, p.qsl_i64);
        t_end = adjusted_boundary(p.query_start_loc, p.num_seqs, total_valid, (tile_idx + 1) * kBT, p.qsl_i64);
        if (t_start < t_end) {
            first_seq = find_seq_for_token(p.query_start_loc, p.num_seqs, total_valid, t_start, p.qsl_i64);
        }
    }
    total_valid = __shfl_sync(0xffffffffu, total_valid, 0);
    t_start = __shfl_sync(0xffffffffu, t_start, 0);
    t_end = __shfl_sync(0xffffffffu, t_end, 0);
    first_seq = __shfl_sync(0xffffffffu, first_seq, 0);

    if (t_start >= t_end) {
        pdl_trigger(p.pdl);
        return;
    }

    int32_t const chan_base = head_idx * kHeadDim + lane * kElems;
    float w[kElems][kConvWidth];
    float b[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        int64_t const w_row = static_cast<int64_t>(chan_base + e) * p.stride_w_dim;
#pragma unroll
        for (int tap = 0; tap < kConvWidth; ++tap) {
            w[e][tap] = load_scalar_as_f32(p.weight, w_row + tap * p.stride_w_tap, p.weight_fp32);
        }
        b[e] = (p.bias != nullptr)
            ? load_scalar_as_f32(p.bias, static_cast<int64_t>(chan_base + e) * p.stride_bias, p.bias_fp32)
            : 0.0f;
    }

    bool const is_q = (head_idx < p.num_k_heads);
    bool const is_k = (!is_q) && (head_idx < 2 * p.num_k_heads);
    bool const is_qk = is_q || is_k;
    int32_t const out_head = is_q ? head_idx : (is_k ? (head_idx - p.num_k_heads) : (head_idx - 2 * p.num_k_heads));
    int64_t const out_tok_stride = static_cast<int64_t>(is_qk ? p.num_k_heads : p.num_v_heads) * kHeadDim;
    bf16* const out_base = (is_q ? p.q_out : (is_k ? p.k_out : p.v_out)) +
                           static_cast<int64_t>(out_head) * kHeadDim + lane * kElems;
    bf16 const* const x_chan_base = p.x + chan_base;

    // Wait for upstream in_proj_qkvz GEMM to finish writing x before reading x / conv_states.
    pdl_wait(p.pdl);

    int32_t cur_t = t_start;
    int32_t s = first_seq;
    while (cur_t < t_end && s < p.num_seqs) {
        int32_t seq_start = 0;
        int32_t seq_end = 0;
        if (lane == 0) {
            seq_start = read_index(p.query_start_loc, s, p.qsl_i64);
            seq_end = min(read_index(p.query_start_loc, s + 1, p.qsl_i64), total_valid);
        }
        seq_start = __shfl_sync(0xffffffffu, seq_start, 0);
        seq_end = __shfl_sync(0xffffffffu, seq_end, 0);

        if (seq_end <= cur_t) {
            ++s;
            continue;
        }

        int32_t const seg_end = min(t_end, seq_end);
        int32_t slot = s;
        int32_t has_init_i = 0;
        if (lane == 0) {
            if (p.cache_indices != nullptr) {
                slot = read_index(p.cache_indices, s, p.ci_i64);
            }
            if (p.has_init != nullptr) {
                has_init_i = (p.has_init[s] != 0) ? 1 : 0;
            }
        }
        slot = __shfl_sync(0xffffffffu, slot, 0);
        bool const has_init = (__shfl_sync(0xffffffffu, has_init_i, 0) != 0);

        if (slot == p.pad_slot_id) {
            cur_t = seg_end;
            ++s;
            continue;
        }

        float s0[kElems], s1[kElems], s2[kElems];
        bool const starts_here = (cur_t == seq_start);
        bool const ends_here = (seg_end == seq_end);
        bool const valid_cs = (p.conv_states != nullptr) && (slot >= 0) && (slot < p.num_cache_lines);

        if (starts_here) {
            if (valid_cs && has_init) {
                load_conv_state<kElems>(p, slot, chan_base, s0, s1, s2);
            } else {
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    s0[e] = 0.0f;
                    s1[e] = 0.0f;
                    s2[e] = 0.0f;
                }
            }
            // Multi-tile sequence: seqlen >= 4 is guaranteed by adj(k), and this CTA is the
            // ONLY CTA that reads or writes conv_states[slot] -> write final state now (zero race!).
            if (valid_cs && !ends_here) {
                float f0[kElems], f1[kElems], f2[kElems];
                load_x_token<kElems>(p, seq_end - 3, chan_base, f0);
                load_x_token<kElems>(p, seq_end - 2, chan_base, f1);
                load_x_token<kElems>(p, seq_end - 1, chan_base, f2);
                store_conv_state<kElems>(p, slot, chan_base, f0, f1, f2);
            }
        } else {
            // Mid-sequence tile: cur_t - seq_start >= 3 is guaranteed by adj(k).
            load_x_token<kElems>(p, cur_t - 3, chan_base, s0);
            load_x_token<kElems>(p, cur_t - 2, chan_base, s1);
            load_x_token<kElems>(p, cur_t - 1, chan_base, s2);
        }

        if (p.x_vec_aligned) {
            if (is_qk) {
                run_segment_loop<kElems, kSilu, true, true>(
                    p, x_chan_base, out_base, out_tok_stride, cur_t, seg_end, w, b, s0, s1, s2);
            } else {
                run_segment_loop<kElems, kSilu, false, true>(
                    p, x_chan_base, out_base, out_tok_stride, cur_t, seg_end, w, b, s0, s1, s2);
            }
        } else {
            if (is_qk) {
                run_segment_loop<kElems, kSilu, true, false>(
                    p, x_chan_base, out_base, out_tok_stride, cur_t, seg_end, w, b, s0, s1, s2);
            } else {
                run_segment_loop<kElems, kSilu, false, false>(
                    p, x_chan_base, out_base, out_tok_stride, cur_t, seg_end, w, b, s0, s1, s2);
            }
        }

        // Single-tile sequence (including seqlen in {1, 2, 3}): (s0, s1, s2) holds exact final state.
        if (starts_here && ends_here && valid_cs) {
            store_conv_state<kElems>(p, slot, chan_base, s0, s1, s2);
        }

        cur_t = seg_end;
        ++s;
    }

    pdl_trigger(p.pdl);
}

// ============================================================================
// Host Dispatch Helpers
// ============================================================================

template <int kHeadDim, int kBT, int kWarpsPerCta, bool kSilu>
inline void launch_gdn_conv_qkv(cudaStream_t stream, GdnPrefillConvQkvParams const& p) {
    int32_t const total_heads = 2 * p.num_k_heads + p.num_v_heads;
    int32_t const num_t_tiles = (p.total_tokens + kBT - 1) / kBT;
    int32_t const num_h_blocks = (total_heads + kWarpsPerCta - 1) / kWarpsPerCta;
    dim3 const grid(static_cast<unsigned>(num_t_tiles), static_cast<unsigned>(num_h_blocks), 1u);
    dim3 const block(static_cast<unsigned>(kWarpsPerCta * 32), 1u, 1u);
    launch_pdl(stream, grid, block, p.pdl, qf_gdn_prefill_conv_qkv_kernel<kHeadDim, kBT, kWarpsPerCta, kSilu>, p);
}

template <int kHeadDim>
inline void dispatch_bt_warps(cudaStream_t stream, GdnPrefillConvQkvParams const& p, bool silu, int64_t variant) {
    if (!silu) {
        launch_gdn_conv_qkv<kHeadDim, 64, 1, false>(stream, p);
        return;
    }
    int64_t mode = variant;
    if (mode == 0) {
        // SM120 (188-SM) auto dispatch:
        //   T <= 1024: BT=32, 1 warp/CTA -> 1024..2560 CTAs for full 188-SM wave saturation
        //   T >  1024: BT=64, 2 warps/CTA -> 4.7% halo overhead + 2048..2560 CTAs at T=4096
        mode = (p.total_tokens <= 1024) ? 1 : 3;
    }
    switch (mode) {
        case 1:
            launch_gdn_conv_qkv<kHeadDim, 32, 1, true>(stream, p);
            break;
        case 2:
            launch_gdn_conv_qkv<kHeadDim, 64, 1, true>(stream, p);
            break;
        case 4:
            launch_gdn_conv_qkv<kHeadDim, 64, 4, true>(stream, p);
            break;
        case 5:
            launch_gdn_conv_qkv<kHeadDim, 128, 2, true>(stream, p);
            break;
        case 6:
            launch_gdn_conv_qkv<kHeadDim, 128, 1, true>(stream, p);
            break;
        case 3:
        default:
            launch_gdn_conv_qkv<kHeadDim, 64, 2, true>(stream, p);
            break;
    }
}

}  // namespace

// ============================================================================
// PUBLIC PYBIND ENTRYPOINT
// ============================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_gdn_prefill_conv_qkv(
        const at::Tensor& x,
        const at::Tensor& weight,
        const c10::optional<at::Tensor>& bias,
        const c10::optional<at::Tensor>& conv_states,
        const at::Tensor& query_start_loc,
        const c10::optional<at::Tensor>& cache_indices,
        const c10::optional<at::Tensor>& has_initial_state,
        int64_t num_k_heads,
        int64_t num_v_heads,
        int64_t head_dim,
        double eps,
        int64_t pad_slot_id,
        bool silu,
        bool pdl,
        int64_t variant) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && query_start_loc.is_cuda(),
                "qf_gdn_prefill_conv_qkv: x, weight, and query_start_loc must be CUDA tensors");
    TORCH_CHECK(x.device() == weight.device() && x.device() == query_start_loc.device(),
                "qf_gdn_prefill_conv_qkv: all tensors must share device");
    TORCH_CHECK(x.dim() == 2, "qf_gdn_prefill_conv_qkv: x must be 2D [T, D_total]");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "qf_gdn_prefill_conv_qkv: x must be bfloat16");
    TORCH_CHECK(x.stride(1) == 1, "qf_gdn_prefill_conv_qkv: x must be row-major with stride(1) == 1");
    TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256,
                "qf_gdn_prefill_conv_qkv: head_dim must be 64, 128, or 256");
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0,
                "qf_gdn_prefill_conv_qkv: num_k_heads and num_v_heads must be positive");

    int64_t const total_tokens = x.size(0);
    int64_t const d_total = (2 * num_k_heads + num_v_heads) * head_dim;
    TORCH_CHECK(x.size(1) == d_total,
                "qf_gdn_prefill_conv_qkv: x.size(1) mismatch (expected (2*H_qk + H_v) * head_dim)");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == d_total && weight.size(1) == kConvWidth,
                "qf_gdn_prefill_conv_qkv: weight must have shape [D_total, 4]");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16 || weight.scalar_type() == at::kFloat,
                "qf_gdn_prefill_conv_qkv: weight dtype must be bfloat16 or float32");
    TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.is_contiguous() && query_start_loc.size(0) >= 1,
                "qf_gdn_prefill_conv_qkv: query_start_loc must be contiguous 1D [B + 1]");
    TORCH_CHECK(query_start_loc.scalar_type() == at::kInt || query_start_loc.scalar_type() == at::kLong,
                "qf_gdn_prefill_conv_qkv: query_start_loc dtype must be int32 or int64");

    int64_t const num_seqs = query_start_loc.size(0) - 1;

    c10::cuda::CUDAGuard const guard(x.device());
    auto const opts = x.options().dtype(at::kBFloat16);
    at::Tensor q_out = at::empty({total_tokens, num_k_heads, head_dim}, opts);
    at::Tensor k_out = at::empty({total_tokens, num_k_heads, head_dim}, opts);
    at::Tensor v_out = at::empty({total_tokens, num_v_heads, head_dim}, opts);

    if (total_tokens == 0 || num_seqs == 0) {
        return {q_out, k_out, v_out};
    }

    GdnPrefillConvQkvParams p = {};
    p.x = reinterpret_cast<bf16 const*>(x.data_ptr());
    p.weight = weight.data_ptr();
    p.weight_fp32 = (weight.scalar_type() == at::kFloat);
    p.stride_x_tok = x.stride(0);
    p.stride_w_dim = weight.stride(0);
    p.stride_w_tap = weight.stride(1);

    if (bias.has_value()) {
        at::Tensor const& b = bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == x.device() && b.dim() == 1 && b.size(0) == d_total,
                    "qf_gdn_prefill_conv_qkv: bias must be 1D [D_total] on x.device");
        TORCH_CHECK(b.scalar_type() == at::kBFloat16 || b.scalar_type() == at::kFloat,
                    "qf_gdn_prefill_conv_qkv: bias dtype must be bfloat16 or float32");
        p.bias = b.data_ptr();
        p.bias_fp32 = (b.scalar_type() == at::kFloat);
        p.stride_bias = b.stride(0);
    }

    if (conv_states.has_value()) {
        at::Tensor const& cs = conv_states.value();
        TORCH_CHECK(cs.is_cuda() && cs.device() == x.device() && cs.dim() == 3,
                    "qf_gdn_prefill_conv_qkv: conv_states must be 3D [num_slots, D_total, >=3] on x.device");
        TORCH_CHECK(cs.size(1) == d_total && cs.size(2) >= kStateLen,
                    "qf_gdn_prefill_conv_qkv: conv_states shape mismatch");
        TORCH_CHECK(cs.scalar_type() == at::kBFloat16 || cs.scalar_type() == at::kFloat,
                    "qf_gdn_prefill_conv_qkv: conv_states dtype must be bfloat16 or float32");
        p.conv_states = cs.data_ptr();
        p.cs_fp32 = (cs.scalar_type() == at::kFloat);
        p.num_cache_lines = static_cast<int32_t>(cs.size(0));
        p.stride_cs_slot = cs.stride(0);
        p.stride_cs_dim = cs.stride(1);
        p.stride_cs_tok = cs.stride(2);
    }

    p.query_start_loc = query_start_loc.data_ptr();
    p.qsl_i64 = (query_start_loc.scalar_type() == at::kLong);

    if (cache_indices.has_value()) {
        at::Tensor const& ci = cache_indices.value();
        TORCH_CHECK(ci.is_cuda() && ci.device() == x.device() && ci.dim() == 1 && ci.is_contiguous() &&
                        ci.size(0) >= num_seqs,
                    "qf_gdn_prefill_conv_qkv: cache_indices must be contiguous 1D [>=B] on x.device");
        TORCH_CHECK(ci.scalar_type() == at::kInt || ci.scalar_type() == at::kLong,
                    "qf_gdn_prefill_conv_qkv: cache_indices dtype must be int32 or int64");
        p.cache_indices = ci.data_ptr();
        p.ci_i64 = (ci.scalar_type() == at::kLong);
    }

    if (has_initial_state.has_value()) {
        at::Tensor const& hi = has_initial_state.value();
        TORCH_CHECK(hi.is_cuda() && hi.device() == x.device() && hi.dim() == 1 && hi.is_contiguous() &&
                        hi.size(0) >= num_seqs,
                    "qf_gdn_prefill_conv_qkv: has_initial_state must be contiguous 1D [>=B] on x.device");
        TORCH_CHECK(hi.scalar_type() == at::kBool || hi.scalar_type() == at::kByte,
                    "qf_gdn_prefill_conv_qkv: has_initial_state dtype must be bool or uint8");
        p.has_init = reinterpret_cast<uint8_t const*>(hi.data_ptr());
    }

    p.q_out = reinterpret_cast<bf16*>(q_out.data_ptr());
    p.k_out = reinterpret_cast<bf16*>(k_out.data_ptr());
    p.v_out = reinterpret_cast<bf16*>(v_out.data_ptr());

    p.total_tokens = static_cast<int32_t>(total_tokens);
    p.num_seqs = static_cast<int32_t>(num_seqs);
    p.num_k_heads = static_cast<int32_t>(num_k_heads);
    p.num_v_heads = static_cast<int32_t>(num_v_heads);
    p.pad_slot_id = static_cast<int32_t>(pad_slot_id);
    p.eps = static_cast<float>(eps);

    int64_t const elems = head_dim / 32;
    uintptr_t const x_addr = reinterpret_cast<uintptr_t>(x.data_ptr());
    p.x_vec_aligned = ((x_addr % static_cast<uintptr_t>(elems * 2)) == 0) && ((x.stride(0) % elems) == 0);
    p.pdl = pdl;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (head_dim == 128) {
        dispatch_bt_warps<128>(stream, p, silu, variant);
    } else if (head_dim == 64) {
        dispatch_bt_warps<64>(stream, p, silu, variant);
    } else {
        dispatch_bt_warps<256>(stream, p, silu, variant);
    }
    return {q_out, k_out, v_out};
}
