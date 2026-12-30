// SM120 Native Transposed m16n8k64 NVFP4 Decode MoE (qf_moe_nvfp4_transposed):
//   - Target: M = 1..32 decode / speculative verify on Qwen4-35B (H=2048, I=512, E=256/512, K=8/10)
//     and Agent-Venus-125B (H=2560, I=640, E=512, K=10), generalized to any
//     H >= 256 (H % 256 == 0), I >= 64 (I % 64 == 0), 1 <= E <= 1024, 1 <= K <= 32 (M*K <= 1024).
//   - Reads existing resident Quasar / FlashInfer NVFP4 MoE weights & 128x4 swizzled UE4M3
//     block-16 scales in-place (ZERO extra weight VRAM):
//       * w13: [E, 2*I, H/2] uint8  (rows [0..I-1] = up, rows [I..2*I-1] = gate)
//       * w13_sf: swizzled 128x4 UE4M3 block-16 scales (1 byte/elem)
//       * g1_alpha: [E] float32     (= 1 / (a1_gscale * w13_gscale))
//       * a1_gscale: [E] or [1] float32
//       * w2:  [E, H, I/2] uint8
//       * w2_sf: swizzled 128x4 UE4M3 block-16 scales (1 byte/elem)
//       * g2_alpha: [E] float32     (= 1 / (a2_gscale * w2_gscale))
//       * a2_gscale: [E] or [1] float32
//   - 4-kernel SM120 PDL chain (100% CUDA-Graph-safe, zero host sync, zero [M*K, H] down_out HBM):
//       1. nvfp4_t_route_group_zero_kernel: Deterministic SMEM route grouping into 8-token
//          expert chunks (each chunk = one n=8 tile for transposed m16n8k64) + BF16 output zeroing.
//       2. nvfp4_t_quant_a_kernel: Per-group NVFP4 E2M1 + UE4M3 activation quantization (M x H),
//          releasing FC1 immediately after route visibility so cold W13 DRAM prefetch overlaps QuantA.
//       3. nvfp4_t_fc1_swiglu_kernel<kWarps>: Transposed SM120 m16n8k64 (A = weight[16,64] with
//          256-bit L2::evict_first streaming prefetch before PDL wait, B = grouped_act[8,64] from L2)
//          computing up & gate projections, fused SiLU-mul SwiGLU, and inline block-16 NVFP4 quant.
//       4. nvfp4_t_fc2_scatter_kernel: Zero-split-K transposed m16n8k64 FC2 with early W2 prefetch
//          before griddepcontrol.wait + weighted BF16x2 atomic scatter-add directly into [M, H] output.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>

namespace {

constexpr int32_t kMaxM = 32;
constexpr int32_t kMaxTopK = 32;
constexpr int32_t kMaxExperts = 1024;
constexpr int32_t kMaxSlots = kMaxM * kMaxTopK;  // 1024
constexpr int32_t kChunkCap = 8;

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("bar.warp.sync 0xffffffff;\n\tgriddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint8_t to_e4m3(float v, float& back) {
    const __nv_fp8_e4m3 t = __nv_fp8_e4m3(v);
    back = static_cast<float>(t);
    return t.__x;
}

// 256-bit streaming weight load with L2::evict_first (pinned via asm volatile across PDL wait).
__device__ __forceinline__ u32x8 ld_w_evict_v8(void const* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDA_VERSION >= 12090
    asm volatile(
        "ld.global.nc.L2::evict_first.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "{\n"
        "  .reg .b64 p;\n"
        "  createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%8], p;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%4, %5, %6, %7}, [%8+16], p;\n"
        "}\n"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
#else
    uint4 const lo = *reinterpret_cast<uint4 const*>(ptr);
    uint4 const hi = *reinterpret_cast<uint4 const*>(reinterpret_cast<uint8_t const*>(ptr) + 16);
    r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
    r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
#endif
    return r;
}

__device__ __forceinline__ u32x8 ld_x_nc_v8(void const* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDA_VERSION >= 12090
    asm volatile(
        "ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
#else
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
        "ld.global.nc.v4.u32 {%4, %5, %6, %7}, [%8+16];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
#endif
    return r;
}

__device__ __forceinline__ uint4 ld_w_evict_v4(void const* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "{\n"
        "  .reg .b64 p;\n"
        "  createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], p;\n"
        "}\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
#else
    v = *reinterpret_cast<uint4 const*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_nc(void const* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_coherent(void const* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// 4x4 in-warp quad transpose across lanes c = lane & 3.
__device__ __forceinline__ void transpose_4x4(
        uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, int32_t c,
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    int32_t const c0 = c & 1;
    uint32_t const p0 = __shfl_xor_sync(0xFFFFFFFFu, c0 ? x0 : x1, 1);
    uint32_t const p1 = __shfl_xor_sync(0xFFFFFFFFu, c0 ? x2 : x3, 1);
    uint32_t const u0 = c0 ? p0 : x0;
    uint32_t const u1 = c0 ? x1 : p0;
    uint32_t const u2 = c0 ? p1 : x2;
    uint32_t const u3 = c0 ? x3 : p1;
    int32_t const c1 = (c >> 1) & 1;
    uint32_t const q0 = __shfl_xor_sync(0xFFFFFFFFu, c1 ? u0 : u2, 2);
    uint32_t const q1 = __shfl_xor_sync(0xFFFFFFFFu, c1 ? u1 : u3, 2);
    r0 = c1 ? q0 : u0;
    r1 = c1 ? q1 : u1;
    r2 = c1 ? u2 : q0;
    r3 = c1 ? u3 : q1;
}

// SM120 native NVFP4 block-scaled m16n8k64 MMA (E2M1 x E2M1, UE4M3 scale_vec::4X).
__device__ __forceinline__ void nvfp4_mma_m16n8k64(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t const zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(zero), "h"(zero),
          "r"(sfb), "h"(zero), "h"(zero));
#endif
}

__device__ __forceinline__ uint8_t cvt_e2m1x2_f32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t r;
    asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
        : "=h"(r) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    (void)lo; (void)hi;
    return 0;
#endif
}

__device__ __forceinline__ uint2 quant16_u8(const float (&v)[16], float gs, uint8_t& sf_code) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float sf_val;
    sf_code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
    float const out_scale = (amax != 0.f && sf_val != 0.f) ? rcp_approx(sf_val * rcp_approx(gs)) : 0.f;
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t packed = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint8_t const b = cvt_e2m1x2_f32(v[h * 8 + 2 * p] * out_scale,
                                             v[h * 8 + 2 * p + 1] * out_scale);
            packed |= static_cast<uint32_t>(b) << (8 * p);
        }
        w[h] = packed;
    }
    return make_uint2(w[0], w[1]);
}

// 128x4 swizzled UE4M3 weight scale address for row r and k64-slice ks.
__device__ __forceinline__ uint8_t const* sf_128x4_row_ptr(
        uint8_t const* sf_expert_base, int32_t sf_k_div4, int32_t r) {
    return sf_expert_base +
           (static_cast<int64_t>(r >> 7) * sf_k_div4) * 512 +
           (r & 31) * 16 +
           ((r >> 5) & 3) * 4;
}

__device__ __forceinline__ void scatter_add_bf16x2(__nv_bfloat16* dst_even, float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_even), __floats2bfloat162_rn(lo, hi));
#else
    (void)dst_even; (void)lo; (void)hi;
#endif
}

// ============================================================================
// Kernel 1: Deterministic SMEM route grouping into 8-token expert chunks +
//           parallel BF16 output zeroing.
// Grid: (1 + zero_ctas, 1, 1), Block: (256, 1, 1)
// ============================================================================
__global__ void __launch_bounds__(256) nvfp4_t_route_group_zero_kernel(
        int32_t const* __restrict__ topk_ids,
        float const* __restrict__ topk_weights,
        int32_t* __restrict__ u_expert,
        int32_t* __restrict__ u_count,
        int32_t* __restrict__ u_tok,
        float* __restrict__ u_wt,
        int32_t* __restrict__ u_num,
        __nv_bfloat16* __restrict__ out,
        int32_t M,
        int32_t H,
        int32_t E,
        int32_t topk) {
    int32_t const cta = blockIdx.x;
    int32_t const tid = threadIdx.x;
    pdl_wait();

    if (cta > 0) {
        int32_t const vec_total = (M * H) >> 3;  // 8 BF16 = 16B per uint4
        int32_t const idx = (cta - 1) * 256 + tid;
        if (idx < vec_total) {
            *reinterpret_cast<uint4*>(out + static_cast<int64_t>(idx) * 8) = make_uint4(0, 0, 0, 0);
        }
        pdl_trigger();
        return;
    }

    int32_t const n_slots = M * topk;
    if (M == 1) {
        for (int32_t r = tid; r < n_slots; r += 256) {
            int32_t const eid = topk_ids[r];
            float const wt = topk_weights[r];
            bool const valid = (static_cast<uint32_t>(eid) < static_cast<uint32_t>(E)) && (wt != 0.0f);
            if (valid) {
                u_expert[r] = eid;
                u_count[r] = 1;
                u_tok[r * kChunkCap] = 0;
                u_wt[r * kChunkCap] = wt;
            } else {
                u_expert[r] = 0;
                u_count[r] = 0;
                u_tok[r * kChunkCap] = 0;
                u_wt[r * kChunkCap] = 0.0f;
            }
        }
        if (tid == 0) {
            u_num[0] = n_slots;
        }
        pdl_trigger();
        return;
    }

    __shared__ int32_t s_eids[kMaxSlots];
    __shared__ int32_t s_pos[kMaxSlots];
    __shared__ int32_t s_counts[kMaxExperts];
    __shared__ int32_t s_chunk_base[kMaxExperts];
    __shared__ int32_t s_warp_totals[16];

    int32_t const e_pad = ((E + 31) >> 5) << 5;
    for (int32_t e = tid; e < e_pad; e += 256) {
        s_counts[e] = 0;
    }
    for (int32_t r = tid; r < n_slots; r += 256) {
        int32_t const eid = topk_ids[r];
        float const wt = topk_weights[r];
        bool const valid = (static_cast<uint32_t>(eid) < static_cast<uint32_t>(E)) && (wt != 0.0f);
        s_eids[r] = valid ? eid : -1;
    }
    __syncthreads();

    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;

    // Warp 0 deterministic rank + histogram using __match_any_sync (zero atomic contention).
    if (warp == 0) {
        uint32_t const lane_lt_mask = (1u << lane) - 1u;
        for (int32_t r_base = 0; r_base < n_slots; r_base += 32) {
            int32_t const r_cur = r_base + lane;
            int32_t const eid = (r_cur < n_slots) ? s_eids[r_cur] : -1;
            uint32_t const same_mask = __match_any_sync(0xFFFFFFFFu, eid);
            int32_t const rank = __popc(same_mask & lane_lt_mask);
            int32_t const cnt = __popc(same_mask);
            int32_t base_c = 0;
            if (eid >= 0) {
                base_c = s_counts[eid];
                s_pos[r_cur] = base_c + rank;
            }
            __syncwarp();
            if (eid >= 0 && rank == 0) {
                s_counts[eid] = base_c + cnt;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // 8-warp parallel exclusive prefix sum of ceil(s_counts[e] / 8) -> s_chunk_base[e].
    int32_t running_base = 0;
    for (int32_t tile_base = 0; tile_base < E; tile_base += 256) {
        int32_t const e = tile_base + tid;
        int32_t n_chunks = 0;
        if (e < E) {
            int32_t const c_e = s_counts[e];
            if (c_e > 0) n_chunks = (c_e + (kChunkCap - 1)) >> 3;
        }
        int32_t x = n_chunks;
#pragma unroll
        for (int32_t s = 1; s < 32; s <<= 1) {
            int32_t const y = __shfl_up_sync(0xFFFFFFFFu, x, s);
            if (lane >= s) x += y;
        }
        int32_t const excl_in_warp = x - n_chunks;
        if (lane == 31) s_warp_totals[warp] = x;
        __syncthreads();

        if (warp == 0) {
            int32_t w_val = (lane < 8) ? s_warp_totals[lane] : 0;
            int32_t w_sum = w_val;
#pragma unroll
            for (int32_t s = 1; s < 8; s <<= 1) {
                int32_t const y = __shfl_up_sync(0xFFFFFFFFu, w_sum, s);
                if (lane >= s) w_sum += y;
            }
            if (lane < 8) s_warp_totals[lane] = w_sum - w_val;
            if (lane == 7) s_warp_totals[8] = w_sum;
        }
        __syncthreads();

        if (e < E) {
            s_chunk_base[e] = running_base + s_warp_totals[warp] + excl_in_warp;
        }
        running_base += s_warp_totals[8];
        __syncthreads();
    }

    if (tid == 0) {
        u_num[0] = running_base;
    }

    // Write chunk headers.
    for (int32_t e = tid; e < E; e += 256) {
        int32_t const cnt_e = s_counts[e];
        if (cnt_e > 0) {
            int32_t const base_u = s_chunk_base[e];
            int32_t const n_chunks = (cnt_e + (kChunkCap - 1)) >> 3;
            for (int32_t ci = 0; ci < n_chunks; ++ci) {
                int32_t const u = base_u + ci;
                int32_t const rem = cnt_e - (ci << 3);
                u_expert[u] = e;
                u_count[u] = (rem < kChunkCap) ? rem : kChunkCap;
            }
        }
    }

    // Scatter per-chunk (token, weight) entries.
    for (int32_t r = tid; r < n_slots; r += 256) {
        int32_t const eid = s_eids[r];
        if (eid >= 0) {
            int32_t const pos_in_e = s_pos[r];
            int32_t const u = s_chunk_base[eid] + (pos_in_e >> 3);
            int32_t const slot_in_chunk = pos_in_e & (kChunkCap - 1);
            int32_t const out_slot = (u << 3) + slot_in_chunk;
            u_tok[out_slot] = r / topk;
            u_wt[out_slot] = topk_weights[r];
        }
    }

    pdl_trigger();
}

// ============================================================================
// Kernel 2: Per-group NVFP4 E2M1 + UE4M3 activation quantization (grouped by chunk).
// Grid: (max_chunks, 1, 1), Block: (min(256, align32(H/16)), 1, 1)
// ============================================================================
__global__ void __launch_bounds__(256) nvfp4_t_quant_a_kernel(
        __nv_bfloat16 const* __restrict__ x,
        float const* __restrict__ a1_gscale,
        int32_t a1_stride,
        int32_t const* __restrict__ u_expert,
        int32_t const* __restrict__ u_count,
        int32_t const* __restrict__ u_tok,
        int32_t const* __restrict__ u_num,
        uint8_t* __restrict__ a_fp4,
        uint8_t* __restrict__ a_sf,
        int32_t H) {
    pdl_wait();
    // RouteGroupAndZero is now retired and u_* metadata is globally visible;
    // launch FC1 CTAs early so cold W13 DRAM prefetch overlaps QuantA.
    pdl_trigger();

    int32_t const u = blockIdx.x;
    if (u >= u_num[0]) return;
    int32_t const cnt = u_count[u];
    if (cnt <= 0) return;

    int32_t const eid = u_expert[u];
    float const gs = a1_gscale[eid * a1_stride];
    int32_t const num_b = H >> 4;
    int32_t const num_b_padded = ((num_b + 31) >> 5) << 5;
    int32_t const h_half = H >> 1;

    for (int32_t j = 0; j < cnt; ++j) {
        int32_t const tok = u_tok[u * kChunkCap + j];
        int32_t const dst_row = u * kChunkCap + j;
        for (int32_t b = threadIdx.x; b < num_b_padded; b += blockDim.x) {
            uint8_t sf_code = 0;
            if (b < num_b) {
                u32x8 const raw = ld_x_nc_v8(x + static_cast<int64_t>(tok) * H + b * 16);
                __nv_bfloat162 const* h2 = reinterpret_cast<__nv_bfloat162 const*>(raw.v);
                float v[16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float2 const f = __bfloat1622float2(h2[i]);
                    v[2 * i] = f.x;
                    v[2 * i + 1] = f.y;
                }
                uint2 const q = quant16_u8(v, gs, sf_code);
                *reinterpret_cast<uint2*>(a_fp4 + static_cast<int64_t>(dst_row) * h_half + b * 8) = q;
            }
            uint32_t const s0 = static_cast<uint32_t>(sf_code);
            uint32_t const s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
            uint32_t const s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
            uint32_t const s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
            if (b < num_b && (b & 3) == 0) {
                uint32_t const s4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                *reinterpret_cast<uint32_t*>(a_sf + static_cast<int64_t>(dst_row) * num_b + b) = s4;
            }
        }
    }
}

// ============================================================================
// Kernel 3: Transposed SM120 m16n8k64 FC1 + SwiGLU + inline block-16 NVFP4 quant.
//   - A = weight[16, 64] (streaming L2::evict_first 256-bit loads, step-0 pre-wait prefetch)
//   - B = grouped_act[8, 64] (L2-resident coherent loads)
//   - Grid: (I / 16, max_chunks, 1), Block: (kWarps * 32, 1, 1)
// ============================================================================
template <int32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32) nvfp4_t_fc1_swiglu_kernel(
        uint8_t const* __restrict__ a_fp4,
        uint8_t const* __restrict__ a_sf,
        uint8_t const* __restrict__ w13,
        uint8_t const* __restrict__ w13_sf,
        float const* __restrict__ g1_alpha,
        float const* __restrict__ a2_gscale,
        int32_t a2_stride,
        int32_t const* __restrict__ u_expert,
        int32_t const* __restrict__ u_count,
        int32_t const* __restrict__ u_num,
        uint8_t* __restrict__ inter_fp4,
        uint8_t* __restrict__ inter_sf,
        int32_t H,
        int32_t I) {
    int32_t const n_tile = blockIdx.x;
    int32_t const u = blockIdx.y;
    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const q = lane >> 2;
    int32_t const c = lane & 3;

    // RouteGroupAndZero retired before QuantA emitted pdl_trigger(), so u_* is globally visible.
    if (u >= u_num[0]) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    int32_t const cnt = u_count[u];
    if (cnt <= 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    int32_t const eid = u_expert[u];
    int32_t const k_bytes = H >> 1;
    int32_t const k64 = H >> 6;
    int32_t const sf_k = H >> 4;
    int32_t const sf_k_div4 = sf_k >> 2;
    int32_t const n_w13 = 2 * I;
    int32_t const sf_n = ((n_w13 + 127) >> 7) << 7;
    int32_t const k_steps_per_warp = (H >> 8) / kWarps;

    uint8_t const* w_e = w13 + static_cast<int64_t>(eid) * (static_cast<int64_t>(n_w13) * k_bytes);
    uint8_t const* sfw_e = w13_sf + static_cast<int64_t>(eid) * (static_cast<int64_t>(sf_n) * sf_k);

    int32_t const ch_base = n_tile * 16;
    int32_t const up_r0 = ch_base + q;
    int32_t const up_r1 = up_r0 + 8;
    int32_t const gt_r0 = I + up_r0;
    int32_t const gt_r1 = I + up_r1;

    uint8_t const* wu0_base = w_e + static_cast<int64_t>(up_r0) * k_bytes;
    uint8_t const* wu1_base = w_e + static_cast<int64_t>(up_r1) * k_bytes;
    uint8_t const* wg0_base = w_e + static_cast<int64_t>(gt_r0) * k_bytes;
    uint8_t const* wg1_base = w_e + static_cast<int64_t>(gt_r1) * k_bytes;

    int32_t const sf_up_r = ch_base + q + 8 * (c & 1);
    int32_t const sf_gt_r = I + sf_up_r;
    uint8_t const* sfw_up_row = sf_128x4_row_ptr(sfw_e, sf_k_div4, sf_up_r);
    uint8_t const* sfw_gt_row = sf_128x4_row_ptr(sfw_e, sf_k_div4, sf_gt_r);

    // Prefetch step-0 cold W13 weights before waiting for QuantA activations.
    int32_t const k64_pre = (warp * k_steps_per_warp) * 4;
    int64_t const k_byte_pre = static_cast<int64_t>(k64_pre) * 32 + c * 32;
    u32x8 const wu0_pre = ld_w_evict_v8(wu0_base + k_byte_pre);
    u32x8 const wu1_pre = ld_w_evict_v8(wu1_base + k_byte_pre);
    u32x8 const wg0_pre = ld_w_evict_v8(wg0_base + k_byte_pre);
    u32x8 const wg1_pre = ld_w_evict_v8(wg1_base + k_byte_pre);

    pdl_wait();

    bool const tok_valid = (q < cnt);
    int64_t const a_row_idx = static_cast<int64_t>(u * kChunkCap + (tok_valid ? q : 0));
    uint8_t const* a_row_ptr = a_fp4 + a_row_idx * k_bytes;
    uint8_t const* asf_row_ptr = a_sf + a_row_idx * (k64 * 4);
    bool const load_sfa = (c < 2);

    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;

    for (int32_t step = 0; step < k_steps_per_warp; ++step) {
        int32_t const k64_base = (warp * k_steps_per_warp + step) * 4;
        int64_t const k_byte = static_cast<int64_t>(k64_base) * 32 + c * 32;
        u32x8 const wu0 = (step == 0) ? wu0_pre : ld_w_evict_v8(wu0_base + k_byte);
        u32x8 const wu1 = (step == 0) ? wu1_pre : ld_w_evict_v8(wu1_base + k_byte);
        u32x8 const wg0 = (step == 0) ? wg0_pre : ld_w_evict_v8(wg0_base + k_byte);
        u32x8 const wg1 = (step == 0) ? wg1_pre : ld_w_evict_v8(wg1_base + k_byte);

        uint32_t ua0[4], ua2[4], ua1[4], ua3[4];
        transpose_4x4(wu0.v[0], wu0.v[1], wu0.v[2], wu0.v[3], c, ua0[0], ua0[1], ua0[2], ua0[3]);
        transpose_4x4(wu0.v[4], wu0.v[5], wu0.v[6], wu0.v[7], c, ua2[0], ua2[1], ua2[2], ua2[3]);
        transpose_4x4(wu1.v[0], wu1.v[1], wu1.v[2], wu1.v[3], c, ua1[0], ua1[1], ua1[2], ua1[3]);
        transpose_4x4(wu1.v[4], wu1.v[5], wu1.v[6], wu1.v[7], c, ua3[0], ua3[1], ua3[2], ua3[3]);

        uint32_t ga0[4], ga2[4], ga1[4], ga3[4];
        transpose_4x4(wg0.v[0], wg0.v[1], wg0.v[2], wg0.v[3], c, ga0[0], ga0[1], ga0[2], ga0[3]);
        transpose_4x4(wg0.v[4], wg0.v[5], wg0.v[6], wg0.v[7], c, ga2[0], ga2[1], ga2[2], ga2[3]);
        transpose_4x4(wg1.v[0], wg1.v[1], wg1.v[2], wg1.v[3], c, ga1[0], ga1[1], ga1[2], ga1[3]);
        transpose_4x4(wg1.v[4], wg1.v[5], wg1.v[6], wg1.v[7], c, ga3[0], ga3[1], ga3[2], ga3[3]);

#pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            int32_t const ks = k64_base + s;
            int64_t const sf_off = static_cast<int64_t>(ks) * 512;
            uint32_t const sfa_u_r = load_sfa ? ld_u32_nc(sfw_up_row + sf_off) : 0u;
            uint32_t const sfa_g_r = load_sfa ? ld_u32_nc(sfw_gt_row + sf_off) : 0u;
            uint32_t const sfa_u = __shfl_sync(0xFFFFFFFFu, sfa_u_r, lane & ~2);
            uint32_t const sfa_g = __shfl_sync(0xFFFFFFFFu, sfa_g_r, lane & ~2);

            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (tok_valid) {
                int64_t const b_off = static_cast<int64_t>(ks) * 32 + c * 4;
                b0 = ld_u32_coherent(a_row_ptr + b_off);
                b1 = ld_u32_coherent(a_row_ptr + b_off + 16);
                sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks) * 4);
            }
            nvfp4_mma_m16n8k64(u0, u1, u2, u3, ua0[s], ua1[s], ua2[s], ua3[s], b0, b1, sfa_u, sfb);
            nvfp4_mma_m16n8k64(g0, g1, g2, g3, ga0[s], ga1[s], ga2[s], ga3[s], b0, b1, sfa_g, sfb);
        }
    }

    // Release FC2 early so cold W2 DRAM prefetch overlaps FC1 epilogue reduction & quant.
    pdl_trigger();

    __shared__ alignas(16) float s_red[kWarps][2][8][16];
    int32_t const m0 = c * 2;
    int32_t const m1 = m0 + 1;
    s_red[warp][0][m0][q] = u0;
    s_red[warp][0][m1][q] = u1;
    s_red[warp][0][m0][q + 8] = u2;
    s_red[warp][0][m1][q + 8] = u3;
    s_red[warp][1][m0][q] = g0;
    s_red[warp][1][m1][q] = g1;
    s_red[warp][1][m0][q + 8] = g2;
    s_red[warp][1][m1][q + 8] = g3;
    __syncthreads();

    int32_t const num_ib = I >> 4;
    if constexpr (kWarps >= 4) {
        int32_t const tok_in_g = tid >> 4;
        int32_t const ch = tid & 15;
        uint32_t const half_mask = 0x0000FFFFu << (lane & 16);
        if (tok_in_g < cnt) {
            float const alpha = __ldg(g1_alpha + eid);
            float const gs = __ldg(a2_gscale + eid * a2_stride);
            float up_v = 0.f, gt_v = 0.f;
#pragma unroll
            for (int32_t ww = 0; ww < kWarps; ++ww) {
                up_v += s_red[ww][0][tok_in_g][ch];
                gt_v += s_red[ww][1][tok_in_g][ch];
            }
            float const up_a = up_v * alpha;
            float const gt_a = gt_v * alpha;
            float const sig = rcp_approx(1.0f + __expf(-gt_a));
            float const act = __bfloat162float(__float2bfloat16_rn((gt_a * sig) * up_a));

            float amax = fabsf(act);
            amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));

            float sf_val;
            uint8_t const sf_code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
            float const out_scale = (amax != 0.f && sf_val != 0.f) ? rcp_approx(sf_val * rcp_approx(gs)) : 0.f;
            uint32_t const nib = static_cast<uint32_t>(cvt_e2m1x2_f32(act * out_scale, 0.0f) & 0xFu);

            uint32_t word = nib << ((ch & 7) * 4);
            word |= __shfl_xor_sync(half_mask, word, 1);
            word |= __shfl_xor_sync(half_mask, word, 2);
            word |= __shfl_xor_sync(half_mask, word, 4);
            uint32_t const word_hi = __shfl_xor_sync(half_mask, word, 8);
            if (ch == 0) {
                int64_t const dst = static_cast<int64_t>(u * kChunkCap + tok_in_g) * num_ib + n_tile;
                *reinterpret_cast<uint2*>(inter_fp4 + dst * 8) = make_uint2(word, word_hi);
                inter_sf[dst] = sf_code;
            }
        }
    } else {
        if (tid < cnt) {
            float const alpha = __ldg(g1_alpha + eid);
            float const gs = __ldg(a2_gscale + eid * a2_stride);
            float vals[16];
#pragma unroll
            for (int32_t ch = 0; ch < 16; ++ch) {
                float up_v = 0.f, gt_v = 0.f;
#pragma unroll
                for (int32_t ww = 0; ww < kWarps; ++ww) {
                    up_v += s_red[ww][0][tid][ch];
                    gt_v += s_red[ww][1][tid][ch];
                }
                float const up_a = up_v * alpha;
                float const gt_a = gt_v * alpha;
                float const sig = rcp_approx(1.0f + __expf(-gt_a));
                vals[ch] = __bfloat162float(__float2bfloat16_rn((gt_a * sig) * up_a));
            }
            uint8_t sf_code = 0;
            uint2 const q2 = quant16_u8(vals, gs, sf_code);
            int64_t const dst = static_cast<int64_t>(u * kChunkCap + tid) * num_ib + n_tile;
            *reinterpret_cast<uint2*>(inter_fp4 + dst * 8) = q2;
            inter_sf[dst] = sf_code;
        }
    }
}

// ============================================================================
// Kernel 4: Zero-split-K transposed m16n8k64 FC2 with early W2 prefetch before
//           griddepcontrol.wait + weighted BF16x2 atomic scatter-add into [M, H].
// Grid: (H / 64, max_chunks, 1), Block: (128, 1, 1) (4 warps, zero SMEM)
// ============================================================================
__global__ void __launch_bounds__(128, 4) nvfp4_t_fc2_scatter_kernel(
        uint8_t const* __restrict__ inter_fp4,
        uint8_t const* __restrict__ inter_sf,
        uint8_t const* __restrict__ w2,
        uint8_t const* __restrict__ w2_sf,
        float const* __restrict__ g2_alpha,
        int32_t const* __restrict__ u_expert,
        int32_t const* __restrict__ u_count,
        int32_t const* __restrict__ u_tok,
        float const* __restrict__ u_wt,
        int32_t const* __restrict__ u_num,
        __nv_bfloat16* __restrict__ out,
        int32_t H,
        int32_t I) {
    int32_t const n_tile = blockIdx.x;
    int32_t const u = blockIdx.y;
    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const q = lane >> 2;
    int32_t const c = lane & 3;

    if (u >= u_num[0]) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    int32_t const cnt = u_count[u];
    if (cnt <= 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    int32_t const eid = u_expert[u];
    int32_t const i_bytes = I >> 1;
    int32_t const i64 = I >> 6;
    int32_t const full_v8_steps = i64 >> 2;
    int32_t const tail_k64 = i64 & 3;
    int32_t const sf_n = ((H + 127) >> 7) << 7;
    int32_t const sf_k = I >> 4;
    int32_t const sf_k_div4 = sf_k >> 2;

    uint8_t const* w2_e = w2 + static_cast<int64_t>(eid) * (static_cast<int64_t>(H) * i_bytes);
    uint8_t const* sf2_e = w2_sf + static_cast<int64_t>(eid) * (static_cast<int64_t>(sf_n) * sf_k);

    int32_t const row_base = n_tile * 64 + warp * 16;
    int32_t const r0 = row_base + q;
    int32_t const r1 = r0 + 8;
    uint8_t const* r0_ptr = w2_e + static_cast<int64_t>(r0) * i_bytes;
    uint8_t const* r1_ptr = w2_e + static_cast<int64_t>(r1) * i_bytes;

    int32_t const sf_r = row_base + q + 8 * (c & 1);
    uint8_t const* sf2_row = sf_128x4_row_ptr(sf2_e, sf_k_div4, sf_r);

    // Prefetch step-0 cold W2 weights BEFORE griddepcontrol.wait (PDL overlap with FC1 epilogue).
    u32x8 w0_pre, w1_pre;
    if (full_v8_steps > 0) {
        w0_pre = ld_w_evict_v8(r0_ptr + c * 32);
        w1_pre = ld_w_evict_v8(r1_ptr + c * 32);
    }

    pdl_wait();

    bool const tok_valid = (q < cnt);
    int64_t const a_row_idx = static_cast<int64_t>(u * kChunkCap + (tok_valid ? q : 0));
    uint8_t const* a_row_ptr = inter_fp4 + a_row_idx * i_bytes;
    uint8_t const* asf_row_ptr = inter_sf + a_row_idx * (i64 * 4);
    bool const load_sfa = (c < 2);

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    for (int32_t step = 0; step < full_v8_steps; ++step) {
        int32_t const k64_base = step * 4;
        int64_t const k_byte = static_cast<int64_t>(k64_base) * 32 + c * 32;
        u32x8 const w0 = (step == 0) ? w0_pre : ld_w_evict_v8(r0_ptr + k_byte);
        u32x8 const w1 = (step == 0) ? w1_pre : ld_w_evict_v8(r1_ptr + k_byte);

        uint32_t a0[4], a2[4], a1[4], a3[4];
        transpose_4x4(w0.v[0], w0.v[1], w0.v[2], w0.v[3], c, a0[0], a0[1], a0[2], a0[3]);
        transpose_4x4(w0.v[4], w0.v[5], w0.v[6], w0.v[7], c, a2[0], a2[1], a2[2], a2[3]);
        transpose_4x4(w1.v[0], w1.v[1], w1.v[2], w1.v[3], c, a1[0], a1[1], a1[2], a1[3]);
        transpose_4x4(w1.v[4], w1.v[5], w1.v[6], w1.v[7], c, a3[0], a3[1], a3[2], a3[3]);

#pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            int32_t const ks = k64_base + s;
            uint32_t const sfa_r = load_sfa ? ld_u32_nc(sf2_row + static_cast<int64_t>(ks) * 512) : 0u;
            uint32_t const sfa = __shfl_sync(0xFFFFFFFFu, sfa_r, lane & ~2);
            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (tok_valid) {
                int64_t const b_off = static_cast<int64_t>(ks) * 32 + c * 4;
                b0 = ld_u32_coherent(a_row_ptr + b_off);
                b1 = ld_u32_coherent(a_row_ptr + b_off + 16);
                sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks) * 4);
            }
            nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0[s], a1[s], a2[s], a3[s], b0, b1, sfa, sfb);
        }
    }

    // Handle tail_k64 in {1, 2, 3} (e.g. I=640 -> tail_k64=2 uses coalesced 128-bit v4 loads).
    int32_t ks_cur = full_v8_steps * 4;
    if (tail_k64 >= 2) {
        int64_t const k_byte = static_cast<int64_t>(ks_cur) * 32 + c * 16;
        uint4 const tw0 = ld_w_evict_v4(r0_ptr + k_byte);
        uint4 const tw1 = ld_w_evict_v4(r1_ptr + k_byte);
        uint32_t ta0_0, ta2_0, ta0_1, ta2_1;
        uint32_t ta1_0, ta3_0, ta1_1, ta3_1;
        transpose_4x4(tw0.x, tw0.y, tw0.z, tw0.w, c, ta0_0, ta2_0, ta0_1, ta2_1);
        transpose_4x4(tw1.x, tw1.y, tw1.z, tw1.w, c, ta1_0, ta3_0, ta1_1, ta3_1);

        {
            uint32_t const sfa_r = load_sfa ? ld_u32_nc(sf2_row + static_cast<int64_t>(ks_cur) * 512) : 0u;
            uint32_t const sfa = __shfl_sync(0xFFFFFFFFu, sfa_r, lane & ~2);
            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (tok_valid) {
                int64_t const b_off = static_cast<int64_t>(ks_cur) * 32 + c * 4;
                b0 = ld_u32_coherent(a_row_ptr + b_off);
                b1 = ld_u32_coherent(a_row_ptr + b_off + 16);
                sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks_cur) * 4);
            }
            nvfp4_mma_m16n8k64(d0, d1, d2, d3, ta0_0, ta1_0, ta2_0, ta3_0, b0, b1, sfa, sfb);
        }
        {
            int32_t const ks1 = ks_cur + 1;
            uint32_t const sfa_r = load_sfa ? ld_u32_nc(sf2_row + static_cast<int64_t>(ks1) * 512) : 0u;
            uint32_t const sfa = __shfl_sync(0xFFFFFFFFu, sfa_r, lane & ~2);
            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (tok_valid) {
                int64_t const b_off = static_cast<int64_t>(ks1) * 32 + c * 4;
                b0 = ld_u32_coherent(a_row_ptr + b_off);
                b1 = ld_u32_coherent(a_row_ptr + b_off + 16);
                sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks1) * 4);
            }
            nvfp4_mma_m16n8k64(d0, d1, d2, d3, ta0_1, ta1_1, ta2_1, ta3_1, b0, b1, sfa, sfb);
        }
        ks_cur += 2;
    }
    if ((tail_k64 & 1) != 0) {
        int64_t const k_off = static_cast<int64_t>(ks_cur) * 32 + c * 4;
        uint32_t const a0 = ld_u32_nc(r0_ptr + k_off);
        uint32_t const a2 = ld_u32_nc(r0_ptr + k_off + 16);
        uint32_t const a1 = ld_u32_nc(r1_ptr + k_off);
        uint32_t const a3 = ld_u32_nc(r1_ptr + k_off + 16);
        uint32_t const sfa_r = load_sfa ? ld_u32_nc(sf2_row + static_cast<int64_t>(ks_cur) * 512) : 0u;
        uint32_t const sfa = __shfl_sync(0xFFFFFFFFu, sfa_r, lane & ~2);
        uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
        if (tok_valid) {
            b0 = ld_u32_coherent(a_row_ptr + k_off);
            b1 = ld_u32_coherent(a_row_ptr + k_off + 16);
            sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks_cur) * 4);
        }
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    }

    // Weighted BF16x2 atomic scatter-add directly into [M, H] output.
    float const alpha2 = __ldg(g2_alpha + eid);
    int32_t const m0 = c * 2;
    int32_t const m1 = m0 + 1;
    float const w_m0 = (m0 < cnt) ? (alpha2 * u_wt[u * kChunkCap + m0]) : 0.0f;
    float const w_m1 = (m1 < cnt) ? (alpha2 * u_wt[u * kChunkCap + m1]) : 0.0f;

    float const v0 = d0 * w_m0;
    float const v1 = d1 * w_m1;
    float const v2 = d2 * w_m0;
    float const v3 = d3 * w_m1;
    float const v0_p = __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
    float const v1_p = __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
    float const v2_p = __shfl_xor_sync(0xFFFFFFFFu, v2, 4);
    float const v3_p = __shfl_xor_sync(0xFFFFFFFFu, v3, 4);

    if ((q & 1) == 0) {
        if (m0 < cnt) {
            int32_t const t0 = u_tok[u * kChunkCap + m0];
            __nv_bfloat16* row_out = out + static_cast<int64_t>(t0) * H;
            scatter_add_bf16x2(row_out + r0, v0, v0_p);
            scatter_add_bf16x2(row_out + r1, v2, v2_p);
        }
        if (m1 < cnt) {
            int32_t const t1 = u_tok[u * kChunkCap + m1];
            __nv_bfloat16* row_out = out + static_cast<int64_t>(t1) * H;
            scatter_add_bf16x2(row_out + r0, v1, v1_p);
            scatter_add_bf16x2(row_out + r1, v3, v3_p);
        }
    }

    pdl_trigger();
}

// ============================================================================
// Workspace & PDL launch helpers
// ============================================================================
struct TransposedWs {
    at::Tensor u_expert, u_count, u_tok, u_wt, u_num;
    at::Tensor a_fp4, a_sf, inter_fp4, inter_sf;
    int32_t cap_chunks = 0;
    int32_t cap_h = 0;
    int32_t cap_i = 0;
};
static TransposedWs g_t_ws;

template <typename KernelFn, typename... Args>
void launch_pdl(cudaStream_t s, dim3 grid, dim3 block, bool pdl, KernelFn fn, Args... args) {
    cudaLaunchAttribute lattr[1];
    lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    lattr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = s;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

bool ensure_transposed_ws(
        const at::Tensor& like, int32_t req_chunks, int32_t req_h, int32_t req_i) {
    bool const same_dev = g_t_ws.u_num.defined() && g_t_ws.u_num.device() == like.device();
    if (same_dev && g_t_ws.cap_chunks >= req_chunks && g_t_ws.cap_h >= req_h && g_t_ws.cap_i >= req_i) {
        return false;
    }
    const c10::cuda::CUDAGuard guard(like.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(s, &cap_status));
    TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                "qf_moe_nvfp4_transposed_prealloc() must be called before CUDA graph capture");

    int32_t const new_chunks = same_dev ? std::max(g_t_ws.cap_chunks, req_chunks) : req_chunks;
    int32_t const new_h = same_dev ? std::max(g_t_ws.cap_h, req_h) : req_h;
    int32_t const new_i = same_dev ? std::max(g_t_ws.cap_i, req_i) : req_i;
    int32_t const padded_rows = new_chunks * kChunkCap;
    auto opts = like.options();

    g_t_ws.u_expert = at::empty({new_chunks}, opts.dtype(at::kInt));
    g_t_ws.u_count = at::empty({new_chunks}, opts.dtype(at::kInt));
    g_t_ws.u_tok = at::empty({padded_rows}, opts.dtype(at::kInt));
    g_t_ws.u_wt = at::empty({padded_rows}, opts.dtype(at::kFloat));
    g_t_ws.u_num = at::empty({1}, opts.dtype(at::kInt));
    g_t_ws.a_fp4 = at::empty({padded_rows, new_h / 2}, opts.dtype(at::kByte));
    g_t_ws.a_sf = at::empty({padded_rows, new_h / 16}, opts.dtype(at::kByte));
    g_t_ws.inter_fp4 = at::empty({padded_rows, new_i / 2}, opts.dtype(at::kByte));
    g_t_ws.inter_sf = at::empty({padded_rows, new_i / 16}, opts.dtype(at::kByte));
    g_t_ws.cap_chunks = new_chunks;
    g_t_ws.cap_h = new_h;
    g_t_ws.cap_i = new_i;
    return true;
}

int32_t select_fc1_warps(int32_t H) {
    int32_t const k_blocks256 = H >> 8;
    constexpr int32_t kCandidates[6] = {8, 6, 5, 4, 2, 1};
    for (int32_t w : kCandidates) {
        if ((k_blocks256 % w) == 0) return w;
    }
    return 1;
}

}  // namespace

bool qf_moe_nvfp4_transposed_prealloc(
        const at::Tensor& like,
        int64_t max_m,
        int64_t max_h,
        int64_t max_i,
        int64_t max_topk,
        int64_t max_e) {
    TORCH_CHECK(max_m >= 1 && max_m <= kMaxM, "max_m must be in [1, 32]");
    TORCH_CHECK(max_h >= 256 && (max_h % 256 == 0), "max_h must be a positive multiple of 256");
    TORCH_CHECK(max_i >= 64 && (max_i % 64 == 0), "max_i must be a positive multiple of 64");
    TORCH_CHECK(max_topk >= 1 && max_topk <= kMaxTopK, "max_topk must be in [1, 32]");
    TORCH_CHECK(max_e >= 1 && max_e <= kMaxExperts, "max_e must be in [1, 1024]");
    int64_t const n_slots = max_m * max_topk;
    TORCH_CHECK(n_slots <= kMaxSlots, "max_m * max_topk must be <= 1024");
    int32_t const req_chunks = static_cast<int32_t>(
        (n_slots <= max_e) ? n_slots : (max_e + (n_slots - max_e) / kChunkCap));
    return ensure_transposed_ws(like, req_chunks, static_cast<int32_t>(max_h), static_cast<int32_t>(max_i));
}

at::Tensor qf_moe_nvfp4_transposed(
        const at::Tensor& x,
        const at::Tensor& topk_ids,
        const at::Tensor& topk_weights,
        const at::Tensor& w13,
        const at::Tensor& w13_sf,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const c10::optional<at::Tensor>& out_opt,
        bool pdl) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous CUDA BF16 [M, H]");
    int32_t const M = static_cast<int32_t>(x.size(0));
    int32_t const H = static_cast<int32_t>(x.size(1));
    int32_t const K = static_cast<int32_t>(topk_ids.size(1));
    int32_t const E = static_cast<int32_t>(w13.size(0));
    int32_t const I = static_cast<int32_t>(w2.size(2) * 2);
    int32_t const n_slots = M * K;

    TORCH_CHECK(M >= 1 && M <= kMaxM, "qf_moe_nvfp4_transposed requires 1 <= M <= 32, got ", M);
    TORCH_CHECK(H >= 256 && (H % 256 == 0), "qf_moe_nvfp4_transposed requires H % 256 == 0, got ", H);
    TORCH_CHECK(I >= 64 && (I % 64 == 0), "qf_moe_nvfp4_transposed requires I % 64 == 0, got ", I);
    TORCH_CHECK(E >= 1 && E <= kMaxExperts, "qf_moe_nvfp4_transposed requires 1 <= E <= 1024, got ", E);
    TORCH_CHECK(K >= 1 && K <= kMaxTopK && n_slots <= kMaxSlots,
                "qf_moe_nvfp4_transposed requires 1 <= K <= 32 and M*K <= 1024");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt &&
                topk_ids.dim() == 2 && topk_ids.size(0) == M && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.scalar_type() == at::kFloat &&
                topk_weights.dim() == 2 && topk_weights.size(0) == M && topk_weights.size(1) == K &&
                topk_weights.is_contiguous());
    TORCH_CHECK(w13.is_cuda() && w13.scalar_type() == at::kByte && w13.is_contiguous() &&
                w13.dim() == 3 && w13.size(1) == 2 * I && w13.size(2) == H / 2 &&
                (reinterpret_cast<uintptr_t>(w13.data_ptr()) & 31u) == 0u,
                "w13 must be 32-byte aligned contiguous CUDA uint8 [E, 2*I, H/2]");
    TORCH_CHECK(w2.is_cuda() && w2.scalar_type() == at::kByte && w2.is_contiguous() &&
                w2.dim() == 3 && w2.size(1) == H && w2.size(2) == I / 2 &&
                (reinterpret_cast<uintptr_t>(w2.data_ptr()) & 31u) == 0u,
                "w2 must be 32-byte aligned contiguous CUDA uint8 [E, H, I/2]");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u,
                "x must be 32-byte aligned");
    TORCH_CHECK(w13_sf.is_cuda() && w13_sf.element_size() == 1 && w13_sf.is_contiguous());
    TORCH_CHECK(w2_sf.is_cuda() && w2_sf.element_size() == 1 && w2_sf.is_contiguous());
    TORCH_CHECK(g1_alpha.is_cuda() && g1_alpha.scalar_type() == at::kFloat && g1_alpha.is_contiguous() &&
                g1_alpha.numel() >= E);
    TORCH_CHECK(g2_alpha.is_cuda() && g2_alpha.scalar_type() == at::kFloat && g2_alpha.is_contiguous() &&
                g2_alpha.numel() >= E);
    TORCH_CHECK(a1_gscale.is_cuda() && a1_gscale.scalar_type() == at::kFloat && a1_gscale.is_contiguous() &&
                (a1_gscale.numel() == 1 || a1_gscale.numel() >= E));
    TORCH_CHECK(a2_gscale.is_cuda() && a2_gscale.scalar_type() == at::kFloat && a2_gscale.is_contiguous() &&
                (a2_gscale.numel() == 1 || a2_gscale.numel() >= E));

    int32_t const max_chunks = (n_slots <= E) ? n_slots : (E + (n_slots - E) / kChunkCap);
    ensure_transposed_ws(x, max_chunks, H, I);

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();

    at::Tensor out;
    if (out_opt.has_value()) {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.device() == x.device() &&
                    out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.dim() == 2 && out.size(0) == M && out.size(1) == H,
                    "out must be contiguous BF16 [M, H] on x.device");
    } else {
        out = at::empty({M, H}, x.options());
    }

    int32_t const a1_stride = (a1_gscale.numel() == 1) ? 0 : 1;
    int32_t const a2_stride = (a2_gscale.numel() == 1) ? 0 : 1;
    int32_t const zero_ctas = std::max<int32_t>(1, (((M * H) >> 3) + 255) / 256);
    int32_t const q_threads = std::min<int32_t>(256, (((H >> 4) + 31) >> 5) << 5);
    int32_t const fc1_warps = select_fc1_warps(H);

    // 1. Route group into 8-token chunks + zero BF16 output
    launch_pdl(s, dim3(1 + zero_ctas), dim3(256), pdl, nvfp4_t_route_group_zero_kernel,
               topk_ids.data_ptr<int32_t>(),
               topk_weights.data_ptr<float>(),
               g_t_ws.u_expert.data_ptr<int32_t>(),
               g_t_ws.u_count.data_ptr<int32_t>(),
               g_t_ws.u_tok.data_ptr<int32_t>(),
               g_t_ws.u_wt.data_ptr<float>(),
               g_t_ws.u_num.data_ptr<int32_t>(),
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               M, H, E, K);

    // 2. Quantize grouped activations into NVFP4 E2M1 + UE4M3
    launch_pdl(s, dim3(max_chunks), dim3(q_threads), pdl, nvfp4_t_quant_a_kernel,
               reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
               a1_gscale.data_ptr<float>(),
               a1_stride,
               g_t_ws.u_expert.data_ptr<int32_t>(),
               g_t_ws.u_count.data_ptr<int32_t>(),
               g_t_ws.u_tok.data_ptr<int32_t>(),
               g_t_ws.u_num.data_ptr<int32_t>(),
               g_t_ws.a_fp4.data_ptr<uint8_t>(),
               g_t_ws.a_sf.data_ptr<uint8_t>(),
               H);

    // 3. Transposed m16n8k64 FC1 + SwiGLU + inline block-16 NVFP4 quant
    dim3 const fc1_grid(I / 16, max_chunks);
    auto launch_fc1 = [&](auto tag) {
        constexpr int32_t kW = decltype(tag)::value;
        launch_pdl(s, fc1_grid, dim3(kW * 32), pdl, nvfp4_t_fc1_swiglu_kernel<kW>,
                   g_t_ws.a_fp4.data_ptr<uint8_t>(),
                   g_t_ws.a_sf.data_ptr<uint8_t>(),
                   w13.data_ptr<uint8_t>(),
                   reinterpret_cast<uint8_t const*>(w13_sf.data_ptr()),
                   g1_alpha.data_ptr<float>(),
                   a2_gscale.data_ptr<float>(),
                   a2_stride,
                   g_t_ws.u_expert.data_ptr<int32_t>(),
                   g_t_ws.u_count.data_ptr<int32_t>(),
                   g_t_ws.u_num.data_ptr<int32_t>(),
                   g_t_ws.inter_fp4.data_ptr<uint8_t>(),
                   g_t_ws.inter_sf.data_ptr<uint8_t>(),
                   H, I);
    };
    switch (fc1_warps) {
        case 8: launch_fc1(std::integral_constant<int32_t, 8>{}); break;
        case 6: launch_fc1(std::integral_constant<int32_t, 6>{}); break;
        case 5: launch_fc1(std::integral_constant<int32_t, 5>{}); break;
        case 4: launch_fc1(std::integral_constant<int32_t, 4>{}); break;
        case 2: launch_fc1(std::integral_constant<int32_t, 2>{}); break;
        default: launch_fc1(std::integral_constant<int32_t, 1>{}); break;
    }

    // 4. Zero-split-K transposed m16n8k64 FC2 + weighted BF16x2 atomic scatter-add
    launch_pdl(s, dim3(H / 64, max_chunks), dim3(128), pdl, nvfp4_t_fc2_scatter_kernel,
               g_t_ws.inter_fp4.data_ptr<uint8_t>(),
               g_t_ws.inter_sf.data_ptr<uint8_t>(),
               w2.data_ptr<uint8_t>(),
               reinterpret_cast<uint8_t const*>(w2_sf.data_ptr()),
               g2_alpha.data_ptr<float>(),
               g_t_ws.u_expert.data_ptr<int32_t>(),
               g_t_ws.u_count.data_ptr<int32_t>(),
               g_t_ws.u_tok.data_ptr<int32_t>(),
               g_t_ws.u_wt.data_ptr<float>(),
               g_t_ws.u_num.data_ptr<int32_t>(),
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               H, I);

    return out;
}
