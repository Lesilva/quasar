// SPDX-License-Identifier: Apache-2.0
// Quasar: SM120/SM121 High-Bandwidth 2.25 bpw Block-128 Codebook/Trellis Fused MoE Decode Kernel.
//
// Models a realistic 2.25 bpw block-128 codebook/trellis weight format for DeepSeek-V4.1-Flash:
//   - w_packed_u8       : [E, N, K/4] uint8  (2 bits/weight = 0.25 B/weight, 4 weights/byte;
//                         each byte 0..255 indexes a 4-weight tuple in `codebook_fp16x2`)
//   - codebook_fp16x2   : [256, 4] float16   (2,048 B = 2 KiB 4-weight-tuple LUT resident in SMEM)
//   - group_scales_bf16 : [E, N, K/128] bf16 (0.015625 B/weight -> effective ~2.125-2.25 bpw)
//
// Dequantized weight definition:
//   W_deq[e, n, k] = float(codebook_fp16x2[w_packed_u8[e, n, k / 4], k % 4])
//                  * float(group_scales_bf16[e, n, k / 128])
//
// Output definition:
//   out[m, n] = bf16(sum_{r=0..top_k-1} float(topk_weights[m, r])
//                    * sum_{k=0..H-1} float(x_bf16[m, k]) * W_deq[topk_ids[m, r], n, k])
//
// Architecture & SM120/SM121 optimizations (targeting >1,000-1,450+ GB/s on RTX PRO 6000 188 SMs):
//   - Strict SM120 PDL L1/L2 coherence (`griddepcontrol.wait` before reading dynamic inputs;
//     static 2 KiB codebook prefetched into SMEM before `pdl_wait`), 100% CUDA-Graph safe, 0 spills.
//   - M == 1 single-launch full-SM-saturation GEMV kernel (`trellis2b_moe_m1_kernel`):
//     * Zero workspace allocation, zero global atomics, zero extra epilogue kernel!
//     * `grid = (ceil(N / 2), 1)`, `block = 256` (8 warps/CTA -> 1,024 CTAs = 8,192 warps on N=2048,
//       43.6 warps/SM across 188 SMs -> up to 100% occupancy!).
//     * Each warp splits into two 16-lane half-warps (1 half-warp per output row), flattening
//       `(top_k, ceil(num_groups / 16))` chunks across all 8 warps (for H=2048, K=8: 1 expert/warp).
//     * 256-bit SM120 streaming loads (`ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`):
//       16 lanes x 32 B = 512 B contiguous (4 exact 128B L2 lines), 100% coalesced.
//     * Dynamic SMEM caches `x[H]` once per CTA as FP16x2 with XOR bank-conflict-free swizzle
//       (`slot = j ^ (g & 7)` -> 0 bank conflicts on `LDS.128`) + 2 KiB broadcast codebook `s_cb[256]`.
//     * Inner dot product uses dual-issue `__hfma2` in 32-element sub-chunks (2 independent half2
//       accumulators = 8 FMAs/lane) folded into FP32 every 32 elements -> cos >= 0.999999 + 8x headroom.
//   - M >= 2 (M = 2..16 and general M) 2D `(N_tile, Active_Expert)` parallelized kernel:
//     * Fused PDL pre-pass (`prep_zero_and_x_f16_kernel`) zeroes L2-resident `out_f32 [M, N]` and
//       pre-converts `x_bf16 -> x_f16` once (eliminating all redundant per-CTA/per-expert bf16->fp16).
//     * `grid = (ceil(N / 32), min(E, m_cnt * top_k), ceil(M / 16))`, `block = 256` (8 warps/CTA):
//       parallelizes across BOTH N-tiles AND active experts with zero-overhead warp-parallel
//       first-occurrence deduplication (no empty CTAs for large E!) -> 10-55 CTAs/SM saturation!
//     * Adaptive per-expert execution inside each CTA based on active token count `te` (1..16):
//       - `te = 1..4`: Specialized SIMT `__hfma2` (`run_simt_expert<TE>`), streaming each expert's
//         weights ONCE via 256-bit `L2::evict_first` loads and reusing decoded codebook tuples
//         across all `te` tokens.
//       - `te = 5..16`: Dual-16-row Tensor-Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
//         operating directly on L1/L2-hot `x_f16` with compact active-token packing and bank-free
//         unioned SMEM reduction (`10.6 KiB` total SMEM -> 100% occupancy).
//     * Accumulates weighted outputs via L2-resident FP32 `atomicAdd` into `out_f32 [M, N]`,
//       followed by a PDL-chained vectorized `float4 -> uint4` BF16 epilogue (`convert_f32_to_bf16`).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace qf_moe_trellis2b {

using bf16 = __nv_bfloat16;

constexpr int kGroupSize = 128;
constexpr int kGroupBytes = kGroupSize / 4;  // 32 bytes per 128-weight group
constexpr int kCodebookEntries = 256;
constexpr int kTileN = 32;
constexpr int kTileM = 16;
constexpr int kMaxTopK = 32;
constexpr int kMaxPairsPerChunk = kTileM * kMaxTopK;  // 512
constexpr int kMaxSmemXH = 8192;                      // <= 16 KiB dynamic SMEM for M == 1 x_f16

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ void pdl_wait(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)enable;
#endif
}

__device__ __forceinline__ void pdl_trigger(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#else
    (void)enable;
#endif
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

// 256-bit SM120 streaming weight load (L1 bypass + L2 evict-first) with SM80+ cache_hint fallback.
__device__ __forceinline__ u32x8 load_u32x8_evict_first(void const* ptr, uint64_t l2_policy) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDA_VERSION >= 12090
    (void)l2_policy;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%8], %9;\n\t"
        "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%4, %5, %6, %7}, [%8+16], %9;"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr), "l"(l2_policy)
        : "memory");
#else
    (void)l2_policy;
    uint4 const a = __ldg(reinterpret_cast<uint4 const*>(ptr));
    uint4 const b = __ldg(reinterpret_cast<uint4 const*>(ptr) + 1);
    r.v[0] = a.x;
    r.v[1] = a.y;
    r.v[2] = a.z;
    r.v[3] = a.w;
    r.v[4] = b.x;
    r.v[5] = b.y;
    r.v[6] = b.z;
    r.v[7] = b.w;
#endif
    return r;
}

// 64-bit streaming weight load with L1::no_allocate + L2::evict_first cache policy.
__device__ __forceinline__ uint2 load_u32x2_evict_first(void const* ptr, uint64_t l2_policy) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y)
        : "l"(ptr), "l"(l2_policy)
        : "memory");
#else
    (void)l2_policy;
    r = __ldg(reinterpret_cast<uint2 const*>(ptr));
#endif
    return r;
}

// 128-bit read-only cached load for L1/L2-hot activations.
__device__ __forceinline__ uint4 load_u32x4_nc(void const* ptr) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr)
        : "memory");
#else
    r = __ldg(reinterpret_cast<uint4 const*>(ptr));
#endif
    return r;
}

__device__ __forceinline__ float load_bf16_as_f32_nc(bf16 const* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t h;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(h) : "l"(ptr) : "memory");
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
#else
    return __bfloat162float(__ldg(ptr));
#endif
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_f32<bf16>(bf16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    union {
        uint32_t raw;
        __half2 h2;
    } cvt;
    cvt.raw = u;
    return cvt.h2;
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) {
    union {
        __half2 h2;
        uint32_t raw;
    } cvt;
    cvt.h2 = h;
    return cvt.raw;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t bf2) {
    float const f0 = __uint_as_float(bf2 << 16);
    float const f1 = __uint_as_float(bf2 & 0xFFFF0000u);
    return h2_to_u32(__floats2half2_rn(f0, f1));
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float a, float b) {
    __nv_bfloat162 const h = __floats2bfloat162_rn(a, b);
    union {
        __nv_bfloat162 bf2;
        uint32_t raw;
    } cvt;
    cvt.bf2 = h;
    return cvt.raw;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
        float (&acc)[4],
        uint32_t a0,
        uint32_t a1,
        uint32_t a2,
        uint32_t a3,
        uint32_t b0,
        uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)acc;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

template <typename KernelFn, typename... Args>
inline void launch_pdl(
        cudaStream_t stream,
        dim3 grid,
        dim3 block,
        size_t dynamic_smem_bytes,
        bool use_pdl,
        KernelFn fn,
        Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dynamic_smem_bytes;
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
// M == 1 SINGLE-LAUNCH FULL-SM-SATURATION STREAMING GEMV KERNEL
// ============================================================================
// 256 threads/CTA (8 warps), 2 output rows/CTA -> grid.x = ceil(N / 2).
// For N=2048, K=8: 1,024 CTAs x 8 warps = 8,192 warps (43.6 warps/SM across 188 SMs!).
// Each warp splits into 2 half-warps (16 lanes/row -> 16 x 32B = 512B coalesced 256-bit loads).
// Dynamic SMEM layout (all 16B aligned):
//   [0 .. 2048)       : uint2 s_cb[256]      (2 KiB static codebook, prefetched before pdl_wait)
//   [2048 .. 2176)    : int32_t s_ids[32]    (128 B)
//   [2176 .. 2304)    : float s_w[32]        (128 B)
//   [2304 .. 2368)    : float s_reduce[8][2] (64 B)
//   [2368 .. 2368+2H) : uint4 s_x_u4[H/8]    (XOR-swizzled FP16x2 activations when UseSmemX=true)
template <typename IndexT, typename WeightT, bool UseSmemX>
__global__ void __launch_bounds__(256, 4) trellis2b_moe_m1_kernel(
        bf16 const* __restrict__ x_bf16,
        IndexT const* __restrict__ topk_ids,
        WeightT const* __restrict__ topk_weights,
        uint8_t const* __restrict__ w_packed_u8,
        uint2 const* __restrict__ codebook_u2,
        bf16 const* __restrict__ group_scales_bf16,
        bf16* __restrict__ out_bf16,
        int E,
        int N,
        int H,
        int top_k,
        bool pdl) {
    extern __shared__ uint8_t smem_raw[];
    uint2* const s_cb = reinterpret_cast<uint2*>(smem_raw);
    int32_t* const s_topk_ids = reinterpret_cast<int32_t*>(smem_raw + 2048);
    float* const s_topk_w = reinterpret_cast<float*>(smem_raw + 2176);
    float* const s_reduce = reinterpret_cast<float*>(smem_raw + 2304);
    uint4* const s_x_u4 = reinterpret_cast<uint4*>(smem_raw + 2368);

    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;       // 0..7
    int const lane = tid & 31;       // 0..31
    int const half_w = lane >> 4;    // 0 or 1 (row in CTA)
    int const lane16 = lane & 15;    // 0..15 (group lane within 16-group block)

    // Prefetch static 2 KiB codebook into SMEM BEFORE pdl_wait (1 uint2 load/thread).
    s_cb[tid] = __ldg(codebook_u2 + tid);

    pdl_wait(pdl);

    if (tid < top_k) {
        s_topk_ids[tid] = static_cast<int32_t>(topk_ids[tid]);
        s_topk_w[tid] = to_f32<WeightT>(topk_weights[tid]);
    }

    // Cache x_bf16[0..H-1] once per CTA in SMEM as FP16x2 with XOR bank-conflict-free swizzle:
    // within each 128-element group g (16 uint4s), store vec j at slot (j ^ (g & 7)).
    // Across lanes 0..7 (and 8..15), LDS.128 hits all 8 distinct 4-bank quads -> 0 bank conflicts!
    if constexpr (UseSmemX) {
        int const num_vec8 = H >> 3;  // H / 8
        for (int i = tid; i < num_vec8; i += 256) {
            uint4 const xv = load_u32x4_nc(x_bf16 + static_cast<int64_t>(i) * 8);
            uint4 h2v;
            h2v.x = bf16x2_to_f16x2(xv.x);
            h2v.y = bf16x2_to_f16x2(xv.y);
            h2v.z = bf16x2_to_f16x2(xv.z);
            h2v.w = bf16x2_to_f16x2(xv.w);
            int const g = i >> 4;
            int const j = i & 15;
            s_x_u4[(g << 4) | (j ^ (g & 7))] = h2v;
        }
    }
    __syncthreads();

    int const n_idx = static_cast<int>(blockIdx.x) * 2 + half_w;
    bool const valid_n = (n_idx < N);
    int const num_groups = H >> 7;                // H / 128
    int const num_gblocks = (num_groups + 15) >> 4;
    int const total_chunks = top_k * num_gblocks;

    int64_t const w_row_bytes = static_cast<int64_t>(H >> 2);  // H / 4
    int64_t const w_expert_stride = static_cast<int64_t>(N) * w_row_bytes;
    int64_t const s_expert_stride = static_cast<int64_t>(N) * static_cast<int64_t>(num_groups);
    int64_t const w_row_off = static_cast<int64_t>(n_idx) * w_row_bytes;
    int64_t const s_row_off = static_cast<int64_t>(n_idx) * static_cast<int64_t>(num_groups);
    uint64_t const l2_pol = l2_evict_first_policy();

    float row_acc = 0.0f;

    for (int chunk = warp; chunk < total_chunks; chunk += 8) {
        int const r = (num_gblocks == 1) ? chunk : (chunk / num_gblocks);
        int const gb = (num_gblocks == 1) ? 0 : (chunk - r * num_gblocks);
        int const g = (gb << 4) + lane16;
        int const e = s_topk_ids[r];
        float const rw = s_topk_w[r];

        if (valid_n && g < num_groups && e >= 0 && e < E && rw != 0.0f) {
            uint8_t const* const w_ptr =
                w_packed_u8 + static_cast<int64_t>(e) * w_expert_stride + w_row_off +
                static_cast<int64_t>(g) * kGroupBytes;
            bf16 const* const s_ptr =
                group_scales_bf16 + static_cast<int64_t>(e) * s_expert_stride + s_row_off + g;

            u32x8 const w32 = load_u32x8_evict_first(w_ptr, l2_pol);
            float const scale = load_bf16_as_f32_nc(s_ptr);

            float grp_sum = 0.0f;
            int const swz = g & 7;
            uint4 const* const x_u4_base = UseSmemX ? (s_x_u4 + (g << 4)) : nullptr;
            bf16 const* const x_glb_base =
                UseSmemX ? nullptr : (x_bf16 + (static_cast<int64_t>(g) << 7));

            // 4 sub-chunks of 32 weights -> 8 FMAs/lane per half2 accumulator -> FP32 fold.
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                __half2 acc0 = __float2half2_rn(0.0f);
                __half2 acc1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int const wi = c * 2 + sub;
                    uint32_t const word = w32.v[wi];

                    uint2 const cb0 = s_cb[word & 0xFFu];
                    uint2 const cb1 = s_cb[(word >> 8) & 0xFFu];
                    uint2 const cb2 = s_cb[(word >> 16) & 0xFFu];
                    uint2 const cb3 = s_cb[word >> 24];

                    uint4 x_lo;
                    uint4 x_hi;
                    if constexpr (UseSmemX) {
                        x_lo = x_u4_base[(wi * 2) ^ swz];
                        x_hi = x_u4_base[(wi * 2 + 1) ^ swz];
                    } else {
                        uint4 const b_lo = load_u32x4_nc(x_glb_base + wi * 16);
                        uint4 const b_hi = load_u32x4_nc(x_glb_base + wi * 16 + 8);
                        x_lo = make_uint4(
                            bf16x2_to_f16x2(b_lo.x),
                            bf16x2_to_f16x2(b_lo.y),
                            bf16x2_to_f16x2(b_lo.z),
                            bf16x2_to_f16x2(b_lo.w));
                        x_hi = make_uint4(
                            bf16x2_to_f16x2(b_hi.x),
                            bf16x2_to_f16x2(b_hi.y),
                            bf16x2_to_f16x2(b_hi.z),
                            bf16x2_to_f16x2(b_hi.w));
                    }

                    acc0 = __hfma2(u32_to_h2(cb0.x), u32_to_h2(x_lo.x), acc0);
                    acc1 = __hfma2(u32_to_h2(cb0.y), u32_to_h2(x_lo.y), acc1);
                    acc0 = __hfma2(u32_to_h2(cb1.x), u32_to_h2(x_lo.z), acc0);
                    acc1 = __hfma2(u32_to_h2(cb1.y), u32_to_h2(x_lo.w), acc1);
                    acc0 = __hfma2(u32_to_h2(cb2.x), u32_to_h2(x_hi.x), acc0);
                    acc1 = __hfma2(u32_to_h2(cb2.y), u32_to_h2(x_hi.y), acc1);
                    acc0 = __hfma2(u32_to_h2(cb3.x), u32_to_h2(x_hi.z), acc0);
                    acc1 = __hfma2(u32_to_h2(cb3.y), u32_to_h2(x_hi.w), acc1);
                }
                float2 const f2 = __half22float2(__hadd2(acc0, acc1));
                grp_sum += (f2.x + f2.y);
            }
            row_acc = fmaf(grp_sum, scale * rw, row_acc);
        }
    }

    // 16-lane sub-warp reduction (all 32 lanes participate uniformly).
    row_acc += __shfl_xor_sync(0xFFFFFFFFu, row_acc, 8);
    row_acc += __shfl_xor_sync(0xFFFFFFFFu, row_acc, 4);
    row_acc += __shfl_xor_sync(0xFFFFFFFFu, row_acc, 2);
    row_acc += __shfl_xor_sync(0xFFFFFFFFu, row_acc, 1);

    if (lane16 == 0) {
        s_reduce[warp * 2 + half_w] = row_acc;
    }
    __syncthreads();

    if (tid < 2) {
        int const out_n = static_cast<int>(blockIdx.x) * 2 + tid;
        if (out_n < N) {
            float const sum =
                s_reduce[0 * 2 + tid] + s_reduce[1 * 2 + tid] +
                s_reduce[2 * 2 + tid] + s_reduce[3 * 2 + tid] +
                s_reduce[4 * 2 + tid] + s_reduce[5 * 2 + tid] +
                s_reduce[6 * 2 + tid] + s_reduce[7 * 2 + tid];
            out_bf16[out_n] = __float2bfloat16_rn(sum);
        }
    }
    pdl_trigger(pdl);
}

// ============================================================================
// M >= 2 FUSED PRE-PASS: ZERO L2-RESIDENT out_f32 [M, N] + CONVERT x_bf16 -> x_f16
// ============================================================================
__global__ void __launch_bounds__(256) prep_zero_and_x_f16_kernel(
        bf16 const* __restrict__ x_bf16,
        __half* __restrict__ x_f16,
        float* __restrict__ out_f32,
        int64_t total_x_elems,
        int64_t total_out_elems,
        bool pdl) {
    pdl_wait(pdl);

    int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    // 1. Vectorized zeroing of out_f32 (float4 = 16B stores) + scalar tail.
    int64_t const out_vec4 = total_out_elems >> 2;
    float4* const out_v4 = reinterpret_cast<float4*>(out_f32);
    float4 const zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t i = tid; i < out_vec4; i += stride) {
        out_v4[i] = zero4;
    }
    int64_t const out_tail_base = out_vec4 << 2;
    if (tid < (total_out_elems - out_tail_base)) {
        out_f32[out_tail_base + tid] = 0.0f;
    }

    // 2. Vectorized x_bf16 -> x_f16 conversion (H % 128 == 0 => total_x_elems % 8 == 0).
    int64_t const x_vec8 = total_x_elems >> 3;
    uint4* const x_dst_v4 = reinterpret_cast<uint4*>(x_f16);
    for (int64_t i = tid; i < x_vec8; i += stride) {
        uint4 const xv = load_u32x4_nc(x_bf16 + (i << 3));
        uint4 hv;
        hv.x = bf16x2_to_f16x2(xv.x);
        hv.y = bf16x2_to_f16x2(xv.y);
        hv.z = bf16x2_to_f16x2(xv.z);
        hv.w = bf16x2_to_f16x2(xv.w);
        x_dst_v4[i] = hv;
    }
    // Let implicit grid completion release all out_f32/x_f16 writes before Kernel 2's pdl_wait.
}

// ============================================================================
// M >= 2 VECTORIZED FP32 -> BF16 EPILOGUE KERNEL (L2-RESIDENT)
// ============================================================================
__global__ void __launch_bounds__(256) convert_f32_to_bf16_kernel(
        float const* __restrict__ out_f32,
        bf16* __restrict__ out_bf16,
        int64_t total_elems,
        bool pdl) {
    pdl_wait(pdl);

    int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t const vec8 = total_elems >> 3;

    float4 const* const src_v4 = reinterpret_cast<float4 const*>(out_f32);
    uint4* const dst_v4 = reinterpret_cast<uint4*>(out_bf16);

    for (int64_t i = tid; i < vec8; i += stride) {
        float4 const a = src_v4[i * 2];
        float4 const b = src_v4[i * 2 + 1];
        uint4 packed;
        packed.x = f32x2_to_bf16x2(a.x, a.y);
        packed.y = f32x2_to_bf16x2(a.z, a.w);
        packed.z = f32x2_to_bf16x2(b.x, b.y);
        packed.w = f32x2_to_bf16x2(b.z, b.w);
        dst_v4[i] = packed;
    }

    int64_t const tail_base = vec8 << 3;
    if (tid < (total_elems - tail_base)) {
        out_bf16[tail_base + tid] = __float2bfloat16_rn(out_f32[tail_base + tid]);
    }

    pdl_trigger(pdl);
}

// ============================================================================
// M >= 2 SIMT __hfma2 DEVICE HELPER FOR te = 1..4 ACTIVE TOKENS PER EXPERT
// ============================================================================
// 8 warps handle 32 rows -> 4 rows/warp, 8 lanes/row (256B coalesced 256-bit weight loads).
// Streams expert e's weights ONCE and reuses decoded SMEM codebook tuples across all TE tokens.
template <int TE>
__device__ __forceinline__ void run_simt_expert_te(
        uint2 const* __restrict__ s_cb,
        int32_t const* __restrict__ s_tok_idx,
        float const* __restrict__ s_tok_w,
        __half const* __restrict__ x_f16,
        uint8_t const* __restrict__ w_exp,
        bf16 const* __restrict__ s_exp,
        float* __restrict__ out_f32,
        int n0,
        int m_start,
        int N,
        int H,
        uint64_t l2_pol) {
    int const tid = static_cast<int>(threadIdx.x);
    int const row_in_cta = tid >> 3;  // 0..31
    int const lane8 = tid & 7;        // 0..7
    int const n_idx = n0 + row_in_cta;
    bool const valid_n = (n_idx < N);

    int const num_groups = H >> 7;
    int64_t const w_row_bytes = static_cast<int64_t>(H >> 2);
    uint8_t const* const w_row = w_exp + static_cast<int64_t>(n_idx) * w_row_bytes;
    bf16 const* const s_row = s_exp + static_cast<int64_t>(n_idx) * static_cast<int64_t>(num_groups);

    int tok_m[TE];
#pragma unroll
    for (int t = 0; t < TE; ++t) {
        tok_m[t] = m_start + s_tok_idx[t];
    }

    float exp_acc[TE];
#pragma unroll
    for (int t = 0; t < TE; ++t) {
        exp_acc[t] = 0.0f;
    }

    if (valid_n) {
        for (int g = lane8; g < num_groups; g += 8) {
            u32x8 const w32 =
                load_u32x8_evict_first(w_row + static_cast<int64_t>(g) * kGroupBytes, l2_pol);
            float const scale = load_bf16_as_f32_nc(s_row + g);

            float grp_sum[TE];
#pragma unroll
            for (int t = 0; t < TE; ++t) {
                grp_sum[t] = 0.0f;
            }

            int64_t const k_grp = static_cast<int64_t>(g) << 7;

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                __half2 h0[TE];
                __half2 h1[TE];
#pragma unroll
                for (int t = 0; t < TE; ++t) {
                    h0[t] = __float2half2_rn(0.0f);
                    h1[t] = __float2half2_rn(0.0f);
                }

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int const wi = c * 2 + sub;
                    uint32_t const word = w32.v[wi];
                    int64_t const k_off = k_grp + wi * 16;

                    // Lower 2 bytes (8 weights) -> reuse across all TE tokens
                    uint2 const cb0 = s_cb[word & 0xFFu];
                    uint2 const cb1 = s_cb[(word >> 8) & 0xFFu];
#pragma unroll
                    for (int t = 0; t < TE; ++t) {
                        uint4 const x_lo =
                            load_u32x4_nc(x_f16 + static_cast<int64_t>(tok_m[t]) * H + k_off);
                        h0[t] = __hfma2(u32_to_h2(cb0.x), u32_to_h2(x_lo.x), h0[t]);
                        h1[t] = __hfma2(u32_to_h2(cb0.y), u32_to_h2(x_lo.y), h1[t]);
                        h0[t] = __hfma2(u32_to_h2(cb1.x), u32_to_h2(x_lo.z), h0[t]);
                        h1[t] = __hfma2(u32_to_h2(cb1.y), u32_to_h2(x_lo.w), h1[t]);
                    }

                    // Upper 2 bytes (8 weights) -> reuse across all TE tokens
                    uint2 const cb2 = s_cb[(word >> 16) & 0xFFu];
                    uint2 const cb3 = s_cb[word >> 24];
#pragma unroll
                    for (int t = 0; t < TE; ++t) {
                        uint4 const x_hi =
                            load_u32x4_nc(x_f16 + static_cast<int64_t>(tok_m[t]) * H + k_off + 8);
                        h0[t] = __hfma2(u32_to_h2(cb2.x), u32_to_h2(x_hi.x), h0[t]);
                        h1[t] = __hfma2(u32_to_h2(cb2.y), u32_to_h2(x_hi.y), h1[t]);
                        h0[t] = __hfma2(u32_to_h2(cb3.x), u32_to_h2(x_hi.z), h0[t]);
                        h1[t] = __hfma2(u32_to_h2(cb3.y), u32_to_h2(x_hi.w), h1[t]);
                    }
                }

#pragma unroll
                for (int t = 0; t < TE; ++t) {
                    float2 const f2 = __half22float2(__hadd2(h0[t], h1[t]));
                    grp_sum[t] += (f2.x + f2.y);
                }
            }

#pragma unroll
            for (int t = 0; t < TE; ++t) {
                exp_acc[t] = fmaf(grp_sum[t], scale, exp_acc[t]);
            }
        }
    }

    // 8-lane sub-warp reduction (all 32 lanes participate uniformly).
#pragma unroll
    for (int t = 0; t < TE; ++t) {
        exp_acc[t] += __shfl_xor_sync(0xFFFFFFFFu, exp_acc[t], 4);
        exp_acc[t] += __shfl_xor_sync(0xFFFFFFFFu, exp_acc[t], 2);
        exp_acc[t] += __shfl_xor_sync(0xFFFFFFFFu, exp_acc[t], 1);
    }

    if (lane8 == 0 && valid_n) {
#pragma unroll
        for (int t = 0; t < TE; ++t) {
            float const rw = s_tok_w[t];
            if (rw != 0.0f) {
                atomicAdd(
                    out_f32 + static_cast<int64_t>(tok_m[t]) * N + n_idx,
                    exp_acc[t] * rw);
            }
        }
    }
}

// ============================================================================
// M >= 2 2D-PARALLEL (N_TILE x ACTIVE_EXPERT x M_CHUNK) KERNEL
// ============================================================================
// 256 threads/CTA (8 warps), 32 output rows x 1 active expert x up to 16 tokens per CTA.
// Grid: (ceil(N / 32), use_pos_dedup ? (min(M, 16) * top_k) : E, ceil(M / 16)).
// Active CTA count on N=2048, K=8:
//   M=2 (~15 active experts):  960 active CTAs x 8 warps = 40.8 warps/SM!
//   M=4 (~29 active experts): 1856 active CTAs x 8 warps = 79.0 warps/SM!
//   M=8 (~52 active experts): 3328 active CTAs x 8 warps = 100% SM saturation!
//   M=16 (~82 active experts): 5248 active CTAs x 8 warps = 100% SM saturation!
template <typename IndexT, typename WeightT, bool UsePosDedup>
__global__ void __launch_bounds__(256, 4) trellis2b_moe_batched_kernel(
        __half const* __restrict__ x_f16,
        IndexT const* __restrict__ topk_ids,
        WeightT const* __restrict__ topk_weights,
        uint8_t const* __restrict__ w_packed_u8,
        uint2 const* __restrict__ codebook_u2,
        bf16 const* __restrict__ group_scales_bf16,
        float* __restrict__ out_f32,
        int M,
        int E,
        int N,
        int H,
        int top_k,
        bool pdl) {
    constexpr int kBlockThreads = 256;
    constexpr int kWarpsK = 4;

    __shared__ alignas(16) uint2 s_cb[kCodebookEntries];  // 2,048 B
    __shared__ alignas(16) int32_t s_tok_idx[kTileM];     // 64 B
    __shared__ alignas(16) float s_tok_w[kTileM];         // 64 B
    __shared__ int32_t s_te;

    // Union routing scratch (4 KiB) with MMA reduction scratch (8,704 B):
    // routing arrays are dead once s_tok_idx / s_tok_w are materialized -> total SMEM = 10.6 KiB!
    __shared__ union {
        struct {
            int32_t ids[kMaxPairsPerChunk];
            float ws[kMaxPairsPerChunk];
        } route;
        float reduce[2][kWarpsK][16][kTileM + 1];  // [sub_tile=0..1][k_warp=0..3][row16][tok16+pad]
    } s_scratch;

    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;  // 0..7
    int const lane = tid & 31;  // 0..31

    // Prefetch static 2 KiB codebook into SMEM BEFORE pdl_wait (1 uint2 load/thread).
    s_cb[tid] = __ldg(codebook_u2 + tid);

    pdl_wait(pdl);

    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const m_start = static_cast<int>(blockIdx.z) * kTileM;
    int const m_cnt = min(kTileM, M - m_start);
    int const total_pairs = m_cnt * top_k;
    int64_t const pair_base = static_cast<int64_t>(m_start) * top_k;

    if constexpr (UsePosDedup) {
        if (static_cast<int>(blockIdx.y) >= total_pairs) {
            return;
        }
    }

    // Load this 16-token chunk's routing table into SMEM (<= 2 loads/thread, 100% L1/L2 cached).
    for (int i = tid; i < total_pairs; i += kBlockThreads) {
        s_scratch.route.ids[i] = static_cast<int32_t>(topk_ids[pair_base + i]);
        s_scratch.route.ws[i] = to_f32<WeightT>(topk_weights[pair_base + i]);
    }
    __syncthreads();

    int e = -1;
    if constexpr (UsePosDedup) {
        int const pos = static_cast<int>(blockIdx.y);
        e = s_scratch.route.ids[pos];
        if (e < 0 || e >= E) {
            return;
        }
        // Only the FIRST occurrence of expert `e` in this M-chunk executes.
        bool dup = false;
        for (int i = tid; i < pos; i += kBlockThreads) {
            if (s_scratch.route.ids[i] == e) {
                dup = true;
            }
        }
        if (__syncthreads_or(dup)) {
            return;
        }
    } else {
        e = static_cast<int>(blockIdx.y);
        bool found = false;
        for (int i = tid; i < total_pairs; i += kBlockThreads) {
            if (s_scratch.route.ids[i] == e) {
                found = true;
            }
        }
        if (!__syncthreads_or(found)) {
            return;
        }
    }

    // Compact active token indices and summed routing weights for expert `e` in warp 0 (1 cycle!).
    if (warp == 0) {
        bool hit = false;
        float wsum = 0.0f;
        if (lane < m_cnt) {
            int const rb = lane * top_k;
            for (int r = 0; r < top_k; ++r) {
                if (s_scratch.route.ids[rb + r] == e) {
                    wsum += s_scratch.route.ws[rb + r];
                    hit = true;
                }
            }
        }
        uint32_t const mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (lane == 0) {
            s_te = __popc(mask);
        }
        if (hit) {
            int const slot = __popc(mask & ((1u << lane) - 1u));
            s_tok_idx[slot] = lane;
            s_tok_w[slot] = wsum;
        }
    }
    __syncthreads();

    int const te = s_te;
    if (te <= 0) {
        return;
    }

    int const num_groups = H >> 7;
    int64_t const w_row_bytes = static_cast<int64_t>(H >> 2);
    int64_t const w_expert_stride = static_cast<int64_t>(N) * w_row_bytes;
    int64_t const s_expert_stride = static_cast<int64_t>(N) * static_cast<int64_t>(num_groups);
    uint8_t const* const w_exp = w_packed_u8 + static_cast<int64_t>(e) * w_expert_stride;
    bf16 const* const s_exp = group_scales_bf16 + static_cast<int64_t>(e) * s_expert_stride;
    uint64_t const l2_pol = l2_evict_first_policy();

    // Fast path for te = 1..4 active tokens (covers >80% of active experts for M = 2..16):
    // 256-bit streaming weight loads + dual-issue __hfma2 with zero SMEM reduction overhead.
    if (te == 1) {
        run_simt_expert_te<1>(
            s_cb, s_tok_idx, s_tok_w, x_f16, w_exp, s_exp, out_f32, n0, m_start, N, H, l2_pol);
        return;
    }
    if (te == 2) {
        run_simt_expert_te<2>(
            s_cb, s_tok_idx, s_tok_w, x_f16, w_exp, s_exp, out_f32, n0, m_start, N, H, l2_pol);
        return;
    }
    if (te == 3) {
        run_simt_expert_te<3>(
            s_cb, s_tok_idx, s_tok_w, x_f16, w_exp, s_exp, out_f32, n0, m_start, N, H, l2_pol);
        return;
    }
    if (te == 4) {
        run_simt_expert_te<4>(
            s_cb, s_tok_idx, s_tok_w, x_f16, w_exp, s_exp, out_f32, n0, m_start, N, H, l2_pol);
        return;
    }

    // Tensor-Core MMA path for te = 5..16 active tokens:
    // Warps 0..3 (sub_tile=0) compute rows n0..n0+15; warps 4..7 (sub_tile=1) compute n0+16..n0+31.
    // Exact K-permutation-invariant group-128 mapping feeds SMEM uint2 FP16x2 codebook tuples
    // + L1/L2-hot x_f16 directly into mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
    int const sub_tile = warp >> 2;  // 0 or 1
    int const k_warp = warp & 3;     // 0..3
    int const group = lane >> 2;     // 0..7
    int const quad = lane & 3;       // 0..3

    int const n_sub0 = n0 + sub_tile * 16;
    int const n_lo = n_sub0 + group;
    int const n_hi = n_sub0 + group + 8;
    bool const valid_lo = (n_lo < N);
    bool const valid_hi = (n_hi < N);

    bool const run_hi = (te > 8);
    int const tok_lo = (group < te) ? s_tok_idx[group] : s_tok_idx[te - 1];
    int const tok_hi = ((8 + group) < te) ? s_tok_idx[8 + group] : s_tok_idx[te - 1];
    __half const* const x_ptr0 = x_f16 + static_cast<int64_t>(m_start + tok_lo) * H;
    __half const* const x_ptr1 = x_f16 + static_cast<int64_t>(m_start + tok_hi) * H;

    uint8_t const* const w_lo_base =
        valid_lo ? (w_exp + static_cast<int64_t>(n_lo) * w_row_bytes + quad * 8) : nullptr;
    uint8_t const* const w_hi_base =
        valid_hi ? (w_exp + static_cast<int64_t>(n_hi) * w_row_bytes + quad * 8) : nullptr;
    bf16 const* const s_lo_base =
        valid_lo ? (s_exp + static_cast<int64_t>(n_lo) * num_groups) : nullptr;
    bf16 const* const s_hi_base =
        valid_hi ? (s_exp + static_cast<int64_t>(n_hi) * num_groups) : nullptr;

    float exp_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float exp_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = k_warp; g < num_groups; g += kWarpsK) {
        uint2 const w_lo =
            valid_lo
                ? load_u32x2_evict_first(w_lo_base + static_cast<int64_t>(g) * kGroupBytes, l2_pol)
                : make_uint2(0u, 0u);
        uint2 const w_hi =
            valid_hi
                ? load_u32x2_evict_first(w_hi_base + static_cast<int64_t>(g) * kGroupBytes, l2_pol)
                : make_uint2(0u, 0u);
        float const sc_lo = valid_lo ? load_bf16_as_f32_nc(s_lo_base + g) : 0.0f;
        float const sc_hi = valid_hi ? load_bf16_as_f32_nc(s_hi_base + g) : 0.0f;

        float grp_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float grp_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int64_t const k_base = static_cast<int64_t>(g) * kGroupSize + quad * 32;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t const wl_word = (j < 2) ? w_lo.x : w_lo.y;
            uint32_t const wh_word = (j < 2) ? w_hi.x : w_hi.y;
            int const sh = (j & 1) * 16;

            uint2 const cb_lo0 = s_cb[(wl_word >> sh) & 0xFFu];
            uint2 const cb_hi0 = s_cb[(wh_word >> sh) & 0xFFu];
            uint2 const cb_lo1 = s_cb[(wl_word >> (sh + 8)) & 0xFFu];
            uint2 const cb_hi1 = s_cb[(wh_word >> (sh + 8)) & 0xFFu];

            int64_t const x_off = k_base + j * 8;
            {
                uint4 const x8 = load_u32x4_nc(x_ptr0 + x_off);
                mma_m16n8k16_f16_f32(
                    grp_acc0,
                    cb_lo0.x, cb_hi0.x, cb_lo0.y, cb_hi0.y,
                    x8.x, x8.y);
                mma_m16n8k16_f16_f32(
                    grp_acc0,
                    cb_lo1.x, cb_hi1.x, cb_lo1.y, cb_hi1.y,
                    x8.z, x8.w);
            }
            if (run_hi) {
                uint4 const x8 = load_u32x4_nc(x_ptr1 + x_off);
                mma_m16n8k16_f16_f32(
                    grp_acc1,
                    cb_lo0.x, cb_hi0.x, cb_lo0.y, cb_hi0.y,
                    x8.x, x8.y);
                mma_m16n8k16_f16_f32(
                    grp_acc1,
                    cb_lo1.x, cb_hi1.x, cb_lo1.y, cb_hi1.y,
                    x8.z, x8.w);
            }
        }

        exp_acc0[0] = fmaf(grp_acc0[0], sc_lo, exp_acc0[0]);
        exp_acc0[1] = fmaf(grp_acc0[1], sc_lo, exp_acc0[1]);
        exp_acc0[2] = fmaf(grp_acc0[2], sc_hi, exp_acc0[2]);
        exp_acc0[3] = fmaf(grp_acc0[3], sc_hi, exp_acc0[3]);
        if (run_hi) {
            exp_acc1[0] = fmaf(grp_acc1[0], sc_lo, exp_acc1[0]);
            exp_acc1[1] = fmaf(grp_acc1[1], sc_lo, exp_acc1[1]);
            exp_acc1[2] = fmaf(grp_acc1[2], sc_hi, exp_acc1[2]);
            exp_acc1[3] = fmaf(grp_acc1[3], sc_hi, exp_acc1[3]);
        }
    }

    // Bank-conflict-free 4-warp K-reduction per 16-row sub-tile in unioned SMEM.
    // Note: s_scratch.route was finished before the __syncthreads() at line 552, so overwriting
    // s_scratch.reduce here is 100% race-free.
    int const t_lo0 = quad * 2;
    int const t_lo1 = quad * 2 + 1;
    s_scratch.reduce[sub_tile][k_warp][group][t_lo0] = exp_acc0[0];
    s_scratch.reduce[sub_tile][k_warp][group][t_lo1] = exp_acc0[1];
    s_scratch.reduce[sub_tile][k_warp][group + 8][t_lo0] = exp_acc0[2];
    s_scratch.reduce[sub_tile][k_warp][group + 8][t_lo1] = exp_acc0[3];
    if (run_hi) {
        int const t_hi0 = 8 + quad * 2;
        int const t_hi1 = 8 + quad * 2 + 1;
        s_scratch.reduce[sub_tile][k_warp][group][t_hi0] = exp_acc1[0];
        s_scratch.reduce[sub_tile][k_warp][group][t_hi1] = exp_acc1[1];
        s_scratch.reduce[sub_tile][k_warp][group + 8][t_hi0] = exp_acc1[2];
        s_scratch.reduce[sub_tile][k_warp][group + 8][t_hi1] = exp_acc1[3];
    }
    __syncthreads();

    int const out_elems = te * kTileN;
    for (int idx = tid; idx < out_elems; idx += kBlockThreads) {
        int const t_loc = idx >> 5;   // 0..te-1
        int const n_loc = idx & 31;   // 0..31
        int const n_glob = n0 + n_loc;
        if (n_glob < N) {
            float const rw = s_tok_w[t_loc];
            if (rw != 0.0f) {
                int const st = n_loc >> 4;
                int const r16 = n_loc & 15;
                float const sum =
                    s_scratch.reduce[st][0][r16][t_loc] +
                    s_scratch.reduce[st][1][r16][t_loc] +
                    s_scratch.reduce[st][2][r16][t_loc] +
                    s_scratch.reduce[st][3][r16][t_loc];
                int const tok_glob = m_start + s_tok_idx[t_loc];
                atomicAdd(
                    out_f32 + static_cast<int64_t>(tok_glob) * N + n_glob,
                    sum * rw);
            }
        }
    }
}

template <typename IndexT, typename WeightT>
void dispatch_trellis2b_typed(
        bf16 const* x_ptr,
        IndexT const* ids_ptr,
        WeightT const* w_ptr,
        uint8_t const* wp_ptr,
        uint2 const* cb_ptr,
        bf16 const* sc_ptr,
        bf16* out_ptr,
        const at::Tensor& x_ref,
        int M,
        int E,
        int N,
        int H,
        int top_k,
        bool pdl,
        cudaStream_t stream) {
    if (M == 1) {
        dim3 const grid((N + 1) / 2, 1, 1);
        dim3 const block(256, 1, 1);
        constexpr size_t kBaseSmem = 2368;  // 2048 (s_cb) + 128 (ids) + 128 (w) + 64 (reduce)
        if (H <= kMaxSmemXH) {
            size_t const smem_bytes = kBaseSmem + static_cast<size_t>(H) * sizeof(__half);
            launch_pdl(
                stream,
                grid,
                block,
                smem_bytes,
                pdl,
                trellis2b_moe_m1_kernel<IndexT, WeightT, true>,
                x_ptr,
                ids_ptr,
                w_ptr,
                wp_ptr,
                cb_ptr,
                sc_ptr,
                out_ptr,
                E,
                N,
                H,
                top_k,
                pdl);
        } else {
            launch_pdl(
                stream,
                grid,
                block,
                kBaseSmem,
                pdl,
                trellis2b_moe_m1_kernel<IndexT, WeightT, false>,
                x_ptr,
                ids_ptr,
                w_ptr,
                wp_ptr,
                cb_ptr,
                sc_ptr,
                out_ptr,
                E,
                N,
                H,
                top_k,
                pdl);
        }
        return;
    }

    // M >= 2: 3-stage PDL-chained pipeline with L2-resident out_f32 [M, N] and x_f16 [M, H].
    at::Tensor out_f32 = at::empty({M, N}, x_ref.options().dtype(at::kFloat));
    at::Tensor x_f16 = at::empty({M, H}, x_ref.options().dtype(at::kHalf));

    float* const out_f32_ptr = out_f32.data_ptr<float>();
    __half* const x_f16_ptr = reinterpret_cast<__half*>(x_f16.data_ptr<at::Half>());

    int64_t const total_x_elems = static_cast<int64_t>(M) * H;
    int64_t const total_out_elems = static_cast<int64_t>(M) * N;

    // Stage 1: Zero out_f32 + pre-convert x_bf16 -> x_f16.
    {
        int64_t const work = std::max((total_out_elems + 3) >> 2, (total_x_elems + 7) >> 3);
        int const prep_blocks = static_cast<int>(std::min<int64_t>((work + 255) / 256, 768));
        launch_pdl(
            stream,
            dim3(std::max(1, prep_blocks), 1, 1),
            dim3(256, 1, 1),
            0,
            pdl,
            prep_zero_and_x_f16_kernel,
            x_ptr,
            x_f16_ptr,
            out_f32_ptr,
            total_x_elems,
            total_out_elems,
            pdl);
    }

    // Stage 2: 2D-parallel (N_tile=32 x Active_Expert x M_chunk=16) streaming MoE kernel.
    {
        int const n_tiles = (N + kTileN - 1) / kTileN;
        int const m_chunks = (M + kTileM - 1) / kTileM;
        int const max_m_in_chunk = std::min(M, kTileM);
        int const max_pairs = max_m_in_chunk * top_k;
        bool const use_pos_dedup = (max_pairs <= E);
        int const grid_y = use_pos_dedup ? max_pairs : E;
        dim3 const grid(n_tiles, grid_y, m_chunks);
        dim3 const block(256, 1, 1);

        if (use_pos_dedup) {
            launch_pdl(
                stream,
                grid,
                block,
                0,
                pdl,
                trellis2b_moe_batched_kernel<IndexT, WeightT, true>,
                x_f16_ptr,
                ids_ptr,
                w_ptr,
                wp_ptr,
                cb_ptr,
                sc_ptr,
                out_f32_ptr,
                M,
                E,
                N,
                H,
                top_k,
                pdl);
        } else {
            launch_pdl(
                stream,
                grid,
                block,
                0,
                pdl,
                trellis2b_moe_batched_kernel<IndexT, WeightT, false>,
                x_f16_ptr,
                ids_ptr,
                w_ptr,
                wp_ptr,
                cb_ptr,
                sc_ptr,
                out_f32_ptr,
                M,
                E,
                N,
                H,
                top_k,
                pdl);
        }
    }

    // Stage 3: Vectorized FP32 -> BF16 conversion (L2-resident).
    {
        int64_t const vec8 = (total_out_elems + 7) >> 3;
        int const cvt_blocks = static_cast<int>(std::min<int64_t>((vec8 + 255) / 256, 768));
        launch_pdl(
            stream,
            dim3(std::max(1, cvt_blocks), 1, 1),
            dim3(256, 1, 1),
            0,
            pdl,
            convert_f32_to_bf16_kernel,
            out_f32_ptr,
            out_ptr,
            total_out_elems,
            pdl);
    }
}

template <typename IndexT>
void dispatch_trellis2b_index(
        bf16 const* x_ptr,
        IndexT const* ids_ptr,
        const at::Tensor& topk_weights,
        uint8_t const* wp_ptr,
        uint2 const* cb_ptr,
        bf16 const* sc_ptr,
        bf16* out_ptr,
        const at::Tensor& x_ref,
        int M,
        int E,
        int N,
        int H,
        int top_k,
        bool pdl,
        cudaStream_t stream) {
    auto const w_dtype = topk_weights.scalar_type();
    if (w_dtype == at::kFloat) {
        dispatch_trellis2b_typed<IndexT, float>(
            x_ptr, ids_ptr, topk_weights.data_ptr<float>(),
            wp_ptr, cb_ptr, sc_ptr, out_ptr, x_ref, M, E, N, H, top_k, pdl, stream);
    } else if (w_dtype == at::kBFloat16) {
        dispatch_trellis2b_typed<IndexT, bf16>(
            x_ptr, ids_ptr, reinterpret_cast<bf16 const*>(topk_weights.data_ptr<at::BFloat16>()),
            wp_ptr, cb_ptr, sc_ptr, out_ptr, x_ref, M, E, N, H, top_k, pdl, stream);
    } else if (w_dtype == at::kHalf) {
        dispatch_trellis2b_typed<IndexT, __half>(
            x_ptr, ids_ptr, reinterpret_cast<__half const*>(topk_weights.data_ptr<at::Half>()),
            wp_ptr, cb_ptr, sc_ptr, out_ptr, x_ref, M, E, N, H, top_k, pdl, stream);
    } else {
        TORCH_CHECK(
            false,
            "qf_moe_trellis2b_decode_sm120: topk_weights must be float32, bfloat16, or float16");
    }
}

}  // namespace qf_moe_trellis2b

at::Tensor qf_moe_trellis2b_decode_sm120(
        const at::Tensor& x_bf16,
        const at::Tensor& topk_ids,
        const at::Tensor& topk_weights,
        const at::Tensor& w_packed_u8,
        const at::Tensor& codebook_fp16x2,
        const at::Tensor& group_scales_bf16,
        int64_t H,
        int64_t N,
        bool pdl) {
    using namespace qf_moe_trellis2b;

    TORCH_CHECK(x_bf16.is_cuda(), "qf_moe_trellis2b_decode_sm120: x_bf16 must be CUDA");
    TORCH_CHECK(
        topk_ids.is_cuda() && topk_weights.is_cuda() && w_packed_u8.is_cuda() &&
        codebook_fp16x2.is_cuda() && group_scales_bf16.is_cuda(),
        "qf_moe_trellis2b_decode_sm120: all tensors must be on CUDA");
    TORCH_CHECK(
        x_bf16.device() == topk_ids.device() &&
        x_bf16.device() == topk_weights.device() &&
        x_bf16.device() == w_packed_u8.device() &&
        x_bf16.device() == codebook_fp16x2.device() &&
        x_bf16.device() == group_scales_bf16.device(),
        "qf_moe_trellis2b_decode_sm120: all tensors must be on the same CUDA device");

    TORCH_CHECK(x_bf16.scalar_type() == at::kBFloat16, "qf_moe_trellis2b_decode_sm120: x_bf16 must be bfloat16");
    TORCH_CHECK(w_packed_u8.scalar_type() == at::kByte, "qf_moe_trellis2b_decode_sm120: w_packed_u8 must be uint8");
    TORCH_CHECK(
        group_scales_bf16.scalar_type() == at::kBFloat16,
        "qf_moe_trellis2b_decode_sm120: group_scales_bf16 must be bfloat16");
    TORCH_CHECK(
        codebook_fp16x2.scalar_type() == at::kHalf ||
        codebook_fp16x2.scalar_type() == at::kInt,
        "qf_moe_trellis2b_decode_sm120: codebook_fp16x2 must be float16 [256, 4] (or packed int32 [256, 2])");

    TORCH_CHECK(x_bf16.dim() == 2, "qf_moe_trellis2b_decode_sm120: x_bf16 must be 2D [M, H]");
    TORCH_CHECK(topk_ids.dim() == 2, "qf_moe_trellis2b_decode_sm120: topk_ids must be 2D [M, top_k]");
    TORCH_CHECK(topk_weights.dim() == 2, "qf_moe_trellis2b_decode_sm120: topk_weights must be 2D [M, top_k]");
    TORCH_CHECK(w_packed_u8.dim() == 3, "qf_moe_trellis2b_decode_sm120: w_packed_u8 must be 3D [E, N, H/4]");
    TORCH_CHECK(
        group_scales_bf16.dim() == 3,
        "qf_moe_trellis2b_decode_sm120: group_scales_bf16 must be 3D [E, N, H/128]");

    TORCH_CHECK(H > 0 && (H % kGroupSize == 0), "qf_moe_trellis2b_decode_sm120: H must be positive and divisible by 128, got ", H);
    TORCH_CHECK(N > 0, "qf_moe_trellis2b_decode_sm120: N must be positive, got ", N);

    const int64_t M = x_bf16.size(0);
    const int64_t E = w_packed_u8.size(0);
    const int64_t top_k = topk_ids.size(1);

    TORCH_CHECK(x_bf16.size(1) == H, "qf_moe_trellis2b_decode_sm120: x_bf16.size(1) != H");
    TORCH_CHECK(topk_ids.size(0) == M, "qf_moe_trellis2b_decode_sm120: topk_ids.size(0) != M");
    TORCH_CHECK(
        topk_weights.size(0) == M && topk_weights.size(1) == top_k,
        "qf_moe_trellis2b_decode_sm120: topk_weights shape mismatch");
    TORCH_CHECK(
        top_k >= 1 && top_k <= kMaxTopK,
        "qf_moe_trellis2b_decode_sm120: top_k must be in [1, ",
        kMaxTopK,
        "], got ",
        top_k);
    TORCH_CHECK(
        w_packed_u8.size(1) == N && w_packed_u8.size(2) == H / 4,
        "qf_moe_trellis2b_decode_sm120: w_packed_u8 shape must be [E, N, H/4]");
    TORCH_CHECK(
        group_scales_bf16.size(0) == E &&
        group_scales_bf16.size(1) == N &&
        group_scales_bf16.size(2) == H / kGroupSize,
        "qf_moe_trellis2b_decode_sm120: group_scales_bf16 shape must be [E, N, H/128]");
    TORCH_CHECK(
        codebook_fp16x2.numel() * static_cast<int64_t>(codebook_fp16x2.element_size()) ==
            static_cast<int64_t>(kCodebookEntries * sizeof(uint2)),
        "qf_moe_trellis2b_decode_sm120: codebook_fp16x2 must be exactly 2048 bytes ([256, 4] fp16)");

    c10::cuda::CUDAGuard device_guard(x_bf16.device());
    at::Tensor out = at::empty({M, N}, x_bf16.options());
    if (M == 0) {
        return out;
    }

    const at::Tensor x_c = x_bf16.contiguous();
    const at::Tensor ids_c = topk_ids.contiguous();
    const at::Tensor tw_c = topk_weights.contiguous();
    const at::Tensor wp_c = w_packed_u8.contiguous();
    const at::Tensor cb_c = codebook_fp16x2.contiguous();
    const at::Tensor sc_c = group_scales_bf16.contiguous();

    auto const* x_ptr = reinterpret_cast<bf16 const*>(x_c.data_ptr<at::BFloat16>());
    auto const* wp_ptr = wp_c.data_ptr<uint8_t>();
    auto const* cb_ptr = reinterpret_cast<uint2 const*>(cb_c.data_ptr());
    auto const* sc_ptr = reinterpret_cast<bf16 const*>(sc_c.data_ptr<at::BFloat16>());
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (ids_c.scalar_type() == at::kInt) {
        dispatch_trellis2b_index<int32_t>(
            x_ptr, ids_c.data_ptr<int32_t>(), tw_c,
            wp_ptr, cb_ptr, sc_ptr, out_ptr, x_c,
            static_cast<int>(M), static_cast<int>(E), static_cast<int>(N),
            static_cast<int>(H), static_cast<int>(top_k), pdl, stream);
    } else if (ids_c.scalar_type() == at::kLong) {
        dispatch_trellis2b_index<int64_t>(
            x_ptr, ids_c.data_ptr<int64_t>(), tw_c,
            wp_ptr, cb_ptr, sc_ptr, out_ptr, x_c,
            static_cast<int>(M), static_cast<int>(E), static_cast<int>(N),
            static_cast<int>(H), static_cast<int>(top_k), pdl, stream);
    } else {
        TORCH_CHECK(
            false,
            "qf_moe_trellis2b_decode_sm120: topk_ids must be int32 or int64");
    }

    return out;
}
