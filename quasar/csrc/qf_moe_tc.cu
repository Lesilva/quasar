// Generalized SM120 NVFP4 MoE Tensor Core kernel (qf_moe_tc):
//   - Any H % 128 == 0, I % 64 == 0 (incl. TP > 1 sharded intermediate sizes),
//     1 <= top_k <= 32, 1 <= E <= 1024, 1 <= T <= 128 (T * top_k <= 4095).
//   - Fused GEMM1 + SwiGLU + Quant2 directly into NVFP4 act2_q / act2_sf (zero BF16 HBM roundtrip).
//   - Dual-N tiling (kMaxRows = 16): shares one NVFP4 weight load across 9..16 rows via two
//     m16n8k64 MMAs while keeping <=8-row tiles on the dedicated single-N fast path and reusing
//     8-row SMEM (2304B in GEMM1, 2176B in GEMM2).
//   - Non-persistent 1-tile/CTA GEMM1 with static CUDA-Graph-safe upper bound
//     max_ntiles = min(n_slots, E + (n_slots - 1) / 16) for balanced tail-wave scheduling.
//   - Capped-persistent adaptive GEMM2 (min(max_g2_tiles, sm_count * 8)):
//       * I <= 512 && (I & 64) == 0 -> 2-stage pipeline, 3 CTAs/SM (80 regs, 0 spills)
//       * I > 512 or k64-tail       -> 3-stage pipeline, 2 CTAs/SM (126 regs, 0 spills)
//   - Hardware mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 on SM120a.
//   - 100.0% bit-exact parity across all shapes and CUDA-Graph capture/replay.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>

#include "qf_csf_scales_sm120.cuh"

namespace {

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_x32(void const* ptr) {
    u32x8 r;
#if CUDA_VERSION >= 12090
    asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
#else
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
                 "ld.global.nc.v4.u32 {%4, %5, %6, %7}, [%8+16];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
#endif
    return r;
}

constexpr int32_t MAX_TOPK = 32;
constexpr int32_t MAX_EXPERTS = 1024;
constexpr int32_t MAX_T = 128;
constexpr int32_t MAX_ROWS_HARD = 4095;  // 12-bit row_start_global in tile_desc
constexpr int32_t kMaxRows = 16;         // Dual-N tile height (<=8 fast path, 9..16 dual-N)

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

__device__ __forceinline__ uint4 ld_w_l2(void const* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_sf_nc(void const* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_fw4_l2(void const* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
}

// Decode one 16x4 NVFP4 MMA scale register (`sfa`) from a preloaded warp-register
// CSF-FW4 slot buffer `raw_pair` where `kSlotOff` is 0 (first 9-word slot in lanes 0..8)
// or 9 (second contiguous 9-word slot in lanes 9..17). 100% bit-exact (0-ULP) to
// `CsfFw4ScaleReader::decode_nvfp4_16x4_mma_sfa`, with HBM latency fully hidden by the
// enclosing 2-stage (GEMM1) / 3-stage (GEMM2) software pipeline.
template <int32_t kSlotOff>
__device__ __forceinline__ uint32_t decode_fw4_mma_sfa_from_raw(
        uint32_t raw_pair,
        uint8_t const* __restrict__ overflow_raw,
        int32_t lane,
        int32_t grp,
        int32_t tid_g) {
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;
    uint32_t const hdr = __shfl_sync(kFullMask, raw_pair, kSlotOff);
    uint32_t const local_row = static_cast<uint32_t>(grp + ((tid_g & 1) << 3));
    if (__builtin_expect((hdr & quasar::csf::kCsfFw4OverflowFlag) != 0u, 0)) {
        uint32_t ov_val = 0u;
        if (tid_g < 2) {
            uint64_t const ov_idx = static_cast<uint64_t>(hdr >> 9);
            ov_val = ld_fw4_l2(overflow_raw + (ov_idx << 6) + (local_row << 2));
        }
        return __shfl_sync(kFullMask, ov_val, (lane & ~2));
    }
    uint32_t const word = __shfl_sync(
        kFullMask, raw_pair, static_cast<int>(kSlotOff + 1 + (local_row >> 1)));
    uint32_t const m16 = (local_row & 1u) ? (word >> 16) : (word & 0xFFFFu);
    uint32_t const base4 = (hdr & 0xFFu) * 0x01010101u;
    return base4 + quasar::csf::csf_expand_4bit_4(m16);
}

__device__ __forceinline__ void transpose_4x4(
        uint4 v, int32_t tid_g, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    int32_t const odd = tid_g & 1;
    uint32_t const p0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? v.x : v.y, 1);
    uint32_t const p1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? v.z : v.w, 1);
    uint32_t const u0 = odd ? p0 : v.x;
    uint32_t const u1 = odd ? v.y : p0;
    uint32_t const u2 = odd ? p1 : v.z;
    uint32_t const u3 = odd ? v.w : p1;
    int32_t const hi = (tid_g >> 1) & 1;
    uint32_t const q0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u0 : u2, 2);
    uint32_t const q1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u1 : u3, 2);
    r0 = hi ? q0 : u0;
    r1 = hi ? q1 : u1;
    r2 = hi ? u2 : q0;
    r3 = hi ? u3 : q1;
}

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

__device__ __forceinline__ uint2 quant16_u8(const float (&v)[16], float gs, uint8_t& sf_code) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float sf_val;
    sf_code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
    const float out_scale = (amax != 0.f && sf_val != 0.f) ? rcp_approx(sf_val * rcp_approx(gs)) : 0.f;
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t packed = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float a = v[h * 8 + 2 * p] * out_scale;
            const float b = v[h * 8 + 2 * p + 1] * out_scale;
            uint16_t r;
            asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
                : "=h"(r) : "f"(a), "f"(b));
            packed |= (uint32_t)(r & 0xFF) << (8 * p);
        }
        w[h] = packed;
    }
    return make_uint2(w[0], w[1]);
}

// Pack tile descriptor: [31:22] expert_id (10b, <1024), [21:10] row_start (12b, <=4095), [9:0] rows (1..16).
__device__ __forceinline__ uint32_t pack_tile_desc(int32_t e, int32_t row_start, int32_t rows) {
    return (static_cast<uint32_t>(e) << 22) |
           (static_cast<uint32_t>(row_start) << 10) |
           static_cast<uint32_t>(rows);
}

template <int32_t kMaxE>
__global__ void __launch_bounds__(kMaxE) route_meta_o1_tc_kernel(
        int32_t const* __restrict__ topk_ids,
        int32_t* __restrict__ offsets,
        int32_t* __restrict__ src2dst,
        int32_t* __restrict__ dst_token,
        int32_t* __restrict__ dst_expert,
        uint32_t* __restrict__ tile_desc,
        int32_t* __restrict__ total_ntiles_p,
        int32_t n_slots,
        int32_t n_experts,
        int32_t topk) {
    constexpr int32_t kWarps = kMaxE >> 5;
    __shared__ int32_t s_cnt[kMaxE];
    __shared__ int32_t s_warp_sum[kWarps];
    __shared__ int32_t s_nt_warp_sum[kWarps];

    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;

    s_cnt[tid] = 0;
    __syncthreads();
    pdl_wait();
    // Signal quant_act1 CTAs to launch onto idle SMs immediately; quant_act1 waits on its own pdl_wait().
    pdl_trigger();

    for (int32_t p = tid; p < n_slots; p += kMaxE) {
        int32_t const e = topk_ids[p];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(n_experts)) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    int32_t const my_cnt = (tid < n_experts) ? s_cnt[tid] : 0;
    int32_t const my_nt = (my_cnt + kMaxRows - 1) >> 4;

    int32_t val = my_cnt;
    int32_t nt_val = my_nt;
#pragma unroll
    for (int32_t s = 1; s < 32; s <<= 1) {
        int32_t const y = __shfl_up_sync(0xFFFFFFFFu, val, s);
        int32_t const ny = __shfl_up_sync(0xFFFFFFFFu, nt_val, s);
        if (lane >= s) { val += y; nt_val += ny; }
    }
    if (lane == 31) {
        s_warp_sum[warp] = val;
        s_nt_warp_sum[warp] = nt_val;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t wv = (lane < kWarps) ? s_warp_sum[lane] : 0;
        int32_t nwv = (lane < kWarps) ? s_nt_warp_sum[lane] : 0;
#pragma unroll
        for (int32_t s = 1; s < kWarps; s <<= 1) {
            int32_t const y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
            int32_t const ny = __shfl_up_sync(0xFFFFFFFFu, nwv, s);
            if (lane >= s) { wv += y; nwv += ny; }
        }
        if (lane < kWarps) {
            s_warp_sum[lane] = wv;
            s_nt_warp_sum[lane] = nwv;
        }
    }
    __syncthreads();

    int32_t const base = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    int32_t const excl = base + val - my_cnt;
    int32_t const nt_base = (warp > 0) ? s_nt_warp_sum[warp - 1] : 0;
    int32_t const nt_excl = nt_base + nt_val - my_nt;

    if (tid < n_experts) offsets[tid] = excl;
    if (tid == n_experts - 1) {
        offsets[n_experts] = base + val;
        total_ntiles_p[0] = s_nt_warp_sum[kWarps - 1];
    }

    for (int32_t lt = 0; lt < my_nt; ++lt) {
        int32_t const r_start = excl + lt * kMaxRows;
        int32_t const r_cnt = min(kMaxRows, my_cnt - lt * kMaxRows);
        tile_desc[nt_excl + lt] = pack_tile_desc(tid, r_start, r_cnt);
    }

    s_cnt[tid] = excl;
    __syncthreads();

    for (int32_t p = tid; p < n_slots; p += kMaxE) {
        int32_t const e = topk_ids[p];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(n_experts)) {
            int32_t const dst = atomicAdd(&s_cnt[e], 1);
            src2dst[p] = dst;
            dst_token[dst] = p / topk;
            dst_expert[dst] = e;
        } else {
            src2dst[p] = -1;
        }
    }
}

__global__ void __launch_bounds__(256) quant_act1_tc_kernel(
        __nv_bfloat16 const* __restrict__ x,
        int32_t const* __restrict__ offsets,
        int32_t const* __restrict__ dst_token,
        int32_t const* __restrict__ dst_expert,
        float const* __restrict__ a1_gs,
        int32_t a1_stride,
        int32_t n_experts,
        int32_t H,
        uint8_t* __restrict__ act_q,
        uint8_t* __restrict__ act_sf) {
    pdl_wait();
    int32_t const r = blockIdx.x;
    if (r >= offsets[n_experts]) {
        pdl_trigger();
        return;
    }
    int32_t const t = dst_token[r];
    int32_t const e = dst_expert[r];
    pdl_trigger();
    float const gs = a1_gs[e * a1_stride];
    int32_t const num_b = H >> 4;
    int32_t const num_b_padded = ((num_b + 31) >> 5) << 5;
    int32_t const h_half = H >> 1;

    for (int32_t b = threadIdx.x; b < num_b_padded; b += blockDim.x) {
        uint8_t sf_code = 0;
        if (b < num_b) {
            __nv_bfloat16 const* src = x + static_cast<int64_t>(t) * H + b * 16;
            u32x8 const u = ld_x32(src);
            __nv_bfloat162 const* h = reinterpret_cast<__nv_bfloat162 const*>(u.v);
            float v[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 const a = __bfloat1622float2(h[i]);
                v[2 * i] = a.x; v[2 * i + 1] = a.y;
            }
            uint2 const q = quant16_u8(v, gs, sf_code);
            *reinterpret_cast<uint2*>(act_q + static_cast<int64_t>(r) * h_half + b * 8) = q;
        }
        uint32_t const s0 = static_cast<uint32_t>(sf_code);
        uint32_t const s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
        uint32_t const s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
        uint32_t const s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
        if (b < num_b && (b & 3) == 0) {
            uint32_t const s4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            *reinterpret_cast<uint32_t*>(act_sf + static_cast<int64_t>(r) * num_b + b) = s4;
        }
    }
}

struct G1PipeSlot {
    uint4 b0, wu0, wu1, wg0, wg1;
    uint32_t sfb0, sfb1, sfau0, sfau1, sfag0, sfag1;
};

template <bool kUseCsfFw4>
__device__ __forceinline__ void load_g1_step(
        G1PipeSlot& s, int32_t step, bool b0_valid, bool load_sfa, int32_t lane,
        uint8_t const* B0_ptr, uint32_t const* SFB0_u32,
        uint8_t const* Wu_row0, int64_t row8_bytes, int64_t rowI_bytes,
        uint8_t const* SFW_u_ptr, uint8_t const* SFW_g_ptr,
        uint32_t const* fw4_up_lane_ptr, uint32_t const* fw4_gt_lane_ptr) {
    int32_t const kb = step * 64;
    int32_t const blk = step * 2;
    s.b0 = b0_valid ? __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb)) : make_uint4(0, 0, 0, 0);
    s.sfb0 = b0_valid ? ld_sf_nc(SFB0_u32 + blk) : 0u;
    s.sfb1 = b0_valid ? ld_sf_nc(SFB0_u32 + blk + 1) : 0u;
    uint8_t const* pu0 = Wu_row0 + kb;
    uint8_t const* pg0 = pu0 + rowI_bytes;
    s.wu0 = ld_w_l2(pu0);
    s.wu1 = ld_w_l2(pu0 + row8_bytes);
    if constexpr (kUseCsfFw4) {
        // Non-blocking paired 18-lane load (slot[blk] in lanes 0..8, slot[blk+1] in lanes 9..17).
        s.sfau0 = (lane < 18) ? ld_fw4_l2(fw4_up_lane_ptr + step * 18) : 0u;
    } else {
        int64_t const sf_off = static_cast<int64_t>(blk) * 512;
        s.sfau0 = load_sfa ? ld_sf_nc(SFW_u_ptr + sf_off) : 0u;
        s.sfau1 = load_sfa ? ld_sf_nc(SFW_u_ptr + sf_off + 512) : 0u;
    }
    s.wg0 = ld_w_l2(pg0);
    s.wg1 = ld_w_l2(pg0 + row8_bytes);
    if constexpr (kUseCsfFw4) {
        s.sfag0 = (lane < 18) ? ld_fw4_l2(fw4_gt_lane_ptr + step * 18) : 0u;
    } else {
        int64_t const sf_off = static_cast<int64_t>(blk) * 512;
        s.sfag0 = load_sfa ? ld_sf_nc(SFW_g_ptr + sf_off) : 0u;
        s.sfag1 = load_sfa ? ld_sf_nc(SFW_g_ptr + sf_off + 512) : 0u;
    }
}

template <bool kUseCsfFw4>
__device__ __forceinline__ void mma_g1_step(
        G1PipeSlot const& s, int32_t grp, int32_t tid_g, int32_t lane,
        uint8_t const* __restrict__ overflow_raw,
        float& du0, float& du1, float& du2, float& du3,
        float& dg0, float& dg1, float& dg2, float& dg3) {
    uint32_t b0_0, b1_0, b0_1, b1_1;
    transpose_4x4(s.b0, tid_g, b0_0, b1_0, b0_1, b1_1);

    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    transpose_4x4(s.wu0, tid_g, a0_0, a2_0, a0_1, a2_1);
    transpose_4x4(s.wu1, tid_g, a1_0, a3_0, a1_1, a3_1);
    if constexpr (kUseCsfFw4) {
        uint32_t const sfau0 = decode_fw4_mma_sfa_from_raw<0>(s.sfau0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(du0, du1, du2, du3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfau0, s.sfb0);
        uint32_t const sfau1 = decode_fw4_mma_sfa_from_raw<9>(s.sfau0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(du0, du1, du2, du3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfau1, s.sfb1);
    } else {
        uint32_t const sfau0 = __shfl_sync(0xFFFFFFFFu, s.sfau0, (lane & ~2));
        uint32_t const sfau1 = __shfl_sync(0xFFFFFFFFu, s.sfau1, (lane & ~2));
        nvfp4_mma_m16n8k64(du0, du1, du2, du3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfau0, s.sfb0);
        nvfp4_mma_m16n8k64(du0, du1, du2, du3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfau1, s.sfb1);
    }

    transpose_4x4(s.wg0, tid_g, a0_0, a2_0, a0_1, a2_1);
    transpose_4x4(s.wg1, tid_g, a1_0, a3_0, a1_1, a3_1);
    if constexpr (kUseCsfFw4) {
        uint32_t const sfag0 = decode_fw4_mma_sfa_from_raw<0>(s.sfag0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(dg0, dg1, dg2, dg3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfag0, s.sfb0);
        uint32_t const sfag1 = decode_fw4_mma_sfa_from_raw<9>(s.sfag0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(dg0, dg1, dg2, dg3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfag1, s.sfb1);
    } else {
        uint32_t const sfag0 = __shfl_sync(0xFFFFFFFFu, s.sfag0, (lane & ~2));
        uint32_t const sfag1 = __shfl_sync(0xFFFFFFFFu, s.sfag1, (lane & ~2));
        nvfp4_mma_m16n8k64(dg0, dg1, dg2, dg3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfag0, s.sfb0);
        nvfp4_mma_m16n8k64(dg0, dg1, dg2, dg3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfag1, s.sfb1);
    }
}

struct G1WSlot {
    uint4 wu0, wu1, wg0, wg1;
    uint32_t sfau0, sfau1, sfag0, sfag1;
};

template <bool kUseCsfFw4>
__device__ __forceinline__ void load_g1_w(
        G1WSlot& s, int32_t step, bool load_sfa, int32_t lane,
        uint8_t const* Wu_row0, int64_t row8_bytes, int64_t rowI_bytes,
        uint8_t const* SFW_u_ptr, uint8_t const* SFW_g_ptr,
        uint32_t const* fw4_up_lane_ptr, uint32_t const* fw4_gt_lane_ptr) {
    int32_t const kb = step * 64;
    int32_t const blk = step * 2;
    uint8_t const* pu0 = Wu_row0 + kb;
    uint8_t const* pg0 = pu0 + rowI_bytes;
    s.wu0 = ld_w_l2(pu0);
    s.wu1 = ld_w_l2(pu0 + row8_bytes);
    if constexpr (kUseCsfFw4) {
        s.sfau0 = (lane < 18) ? ld_fw4_l2(fw4_up_lane_ptr + step * 18) : 0u;
    } else {
        int64_t const sf_off = static_cast<int64_t>(blk) * 512;
        s.sfau0 = load_sfa ? ld_sf_nc(SFW_u_ptr + sf_off) : 0u;
        s.sfau1 = load_sfa ? ld_sf_nc(SFW_u_ptr + sf_off + 512) : 0u;
    }
    s.wg0 = ld_w_l2(pg0);
    s.wg1 = ld_w_l2(pg0 + row8_bytes);
    if constexpr (kUseCsfFw4) {
        s.sfag0 = (lane < 18) ? ld_fw4_l2(fw4_gt_lane_ptr + step * 18) : 0u;
    } else {
        int64_t const sf_off = static_cast<int64_t>(blk) * 512;
        s.sfag0 = load_sfa ? ld_sf_nc(SFW_g_ptr + sf_off) : 0u;
        s.sfag1 = load_sfa ? ld_sf_nc(SFW_g_ptr + sf_off + 512) : 0u;
    }
}

template <bool kUseCsfFw4>
__device__ __forceinline__ void mma_g1_dual(
        G1WSlot const& s, int32_t step, bool b1_valid,
        uint8_t const* B0_ptr, uint32_t const* SFB0_u32,
        uint8_t const* B1_ptr, uint32_t const* SFB1_u32,
        int32_t grp, int32_t tid_g, int32_t lane,
        uint8_t const* __restrict__ overflow_raw,
        float& du0, float& du1, float& du2, float& du3,
        float& dg0, float& dg1, float& dg2, float& dg3,
        float& du4, float& du5, float& du6, float& du7,
        float& dg4, float& dg5, float& dg6, float& dg7) {
    int32_t const kb = step * 64;
    int32_t const blk = step * 2;
    uint4 const b0 = __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb));
    uint32_t const sfb0_0 = ld_sf_nc(SFB0_u32 + blk);
    uint32_t const sfb0_1 = ld_sf_nc(SFB0_u32 + blk + 1);
    uint4 const b1 = b1_valid ? __ldg(reinterpret_cast<uint4 const*>(B1_ptr + kb)) : make_uint4(0, 0, 0, 0);
    uint32_t const sfb1_0 = b1_valid ? ld_sf_nc(SFB1_u32 + blk) : 0u;
    uint32_t const sfb1_1 = b1_valid ? ld_sf_nc(SFB1_u32 + blk + 1) : 0u;

    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    transpose_4x4(s.wu0, tid_g, a0_0, a2_0, a0_1, a2_1);
    transpose_4x4(s.wu1, tid_g, a1_0, a3_0, a1_1, a3_1);

    uint32_t b0_0, b0_1, b0_2, b0_3;
    uint32_t b1_0, b1_1, b1_2, b1_3;
    transpose_4x4(b0, tid_g, b0_0, b0_1, b0_2, b0_3);
    transpose_4x4(b1, tid_g, b1_0, b1_1, b1_2, b1_3);

    if constexpr (kUseCsfFw4) {
        uint32_t const sfau0 = decode_fw4_mma_sfa_from_raw<0>(s.sfau0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(du0, du1, du2, du3, a0_0, a1_0, a2_0, a3_0, b0_0, b0_1, sfau0, sfb0_0);
        nvfp4_mma_m16n8k64(du4, du5, du6, du7, a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sfau0, sfb1_0);
        uint32_t const sfau1 = decode_fw4_mma_sfa_from_raw<9>(s.sfau0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(du0, du1, du2, du3, a0_1, a1_1, a2_1, a3_1, b0_2, b0_3, sfau1, sfb0_1);
        nvfp4_mma_m16n8k64(du4, du5, du6, du7, a0_1, a1_1, a2_1, a3_1, b1_2, b1_3, sfau1, sfb1_1);
    } else {
        uint32_t const sfau0 = __shfl_sync(0xFFFFFFFFu, s.sfau0, (lane & ~2));
        uint32_t const sfau1 = __shfl_sync(0xFFFFFFFFu, s.sfau1, (lane & ~2));
        nvfp4_mma_m16n8k64(du0, du1, du2, du3, a0_0, a1_0, a2_0, a3_0, b0_0, b0_1, sfau0, sfb0_0);
        nvfp4_mma_m16n8k64(du0, du1, du2, du3, a0_1, a1_1, a2_1, a3_1, b0_2, b0_3, sfau1, sfb0_1);
        nvfp4_mma_m16n8k64(du4, du5, du6, du7, a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sfau0, sfb1_0);
        nvfp4_mma_m16n8k64(du4, du5, du6, du7, a0_1, a1_1, a2_1, a3_1, b1_2, b1_3, sfau1, sfb1_1);
    }

    transpose_4x4(s.wg0, tid_g, a0_0, a2_0, a0_1, a2_1);
    transpose_4x4(s.wg1, tid_g, a1_0, a3_0, a1_1, a3_1);
    if constexpr (kUseCsfFw4) {
        uint32_t const sfag0 = decode_fw4_mma_sfa_from_raw<0>(s.sfag0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(dg0, dg1, dg2, dg3, a0_0, a1_0, a2_0, a3_0, b0_0, b0_1, sfag0, sfb0_0);
        nvfp4_mma_m16n8k64(dg4, dg5, dg6, dg7, a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sfag0, sfb1_0);
        uint32_t const sfag1 = decode_fw4_mma_sfa_from_raw<9>(s.sfag0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(dg0, dg1, dg2, dg3, a0_1, a1_1, a2_1, a3_1, b0_2, b0_3, sfag1, sfb0_1);
        nvfp4_mma_m16n8k64(dg4, dg5, dg6, dg7, a0_1, a1_1, a2_1, a3_1, b1_2, b1_3, sfag1, sfb1_1);
    } else {
        uint32_t const sfag0 = __shfl_sync(0xFFFFFFFFu, s.sfag0, (lane & ~2));
        uint32_t const sfag1 = __shfl_sync(0xFFFFFFFFu, s.sfag1, (lane & ~2));
        nvfp4_mma_m16n8k64(dg0, dg1, dg2, dg3, a0_0, a1_0, a2_0, a3_0, b0_0, b0_1, sfag0, sfb0_0);
        nvfp4_mma_m16n8k64(dg0, dg1, dg2, dg3, a0_1, a1_1, a2_1, a3_1, b0_2, b0_3, sfag1, sfb0_1);
        nvfp4_mma_m16n8k64(dg4, dg5, dg6, dg7, a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sfag0, sfb1_0);
        nvfp4_mma_m16n8k64(dg4, dg5, dg6, dg7, a0_1, a1_1, a2_1, a3_1, b1_2, b1_3, sfag1, sfb1_1);
    }
}

__device__ __forceinline__ void epilogue_g1_8rows(
        __nv_bfloat16 (&s_up)[8][72], __nv_bfloat16 (&s_gt)[8][72],
        float du0, float du1, float du2, float du3,
        float dg0, float dg1, float dg2, float dg3,
        float alpha, float gs,
        int32_t rows_sub, int32_t row_base_global,
        int32_t warp, int32_t lane, int32_t grp, int32_t tid_g,
        int32_t i_tile, int32_t i_half, int32_t num_ib,
        uint8_t* __restrict__ act2_q, uint8_t* __restrict__ act2_sf) {
    int32_t const n0 = tid_g * 2;
    int32_t const n1 = tid_g * 2 + 1;
    if (n0 < rows_sub) {
        s_up[n0][warp * 16 + grp] = __float2bfloat16_rn(du0 * alpha);
        s_up[n0][warp * 16 + grp + 8] = __float2bfloat16_rn(du2 * alpha);
        s_gt[n0][warp * 16 + grp] = __float2bfloat16_rn(dg0 * alpha);
        s_gt[n0][warp * 16 + grp + 8] = __float2bfloat16_rn(dg2 * alpha);
    }
    if (n1 < rows_sub) {
        s_up[n1][warp * 16 + grp] = __float2bfloat16_rn(du1 * alpha);
        s_up[n1][warp * 16 + grp + 8] = __float2bfloat16_rn(du3 * alpha);
        s_gt[n1][warp * 16 + grp] = __float2bfloat16_rn(dg1 * alpha);
        s_gt[n1][warp * 16 + grp + 8] = __float2bfloat16_rn(dg3 * alpha);
    }
    __syncthreads();

    if (warp < rows_sub) {
        int32_t const r = warp + ((lane >> 4) << 2);
        int32_t const blk = (lane >> 2) & 3;
        int32_t const sub = lane & 3;
        bool const r_valid = (r < rows_sub);

        float v[4] = {0.f, 0.f, 0.f, 0.f};
        float amax = 0.f;
        if (r_valid) {
            int32_t const col0 = blk * 16 + sub * 4;
            uint2 const u_raw = *reinterpret_cast<uint2 const*>(&s_up[r][col0]);
            uint2 const g_raw = *reinterpret_cast<uint2 const*>(&s_gt[r][col0]);
            __nv_bfloat162 const* up2 = reinterpret_cast<__nv_bfloat162 const*>(&u_raw);
            __nv_bfloat162 const* gt2 = reinterpret_cast<__nv_bfloat162 const*>(&g_raw);
#pragma unroll
            for (int32_t j = 0; j < 2; ++j) {
                float2 const uf = __bfloat1622float2(up2[j]);
                float2 const gf = __bfloat1622float2(gt2[j]);
                float const y0 = __bfloat162float(__float2bfloat16_rn(gf.x * (1.f / (1.f + __expf(-gf.x))) * uf.x));
                float const y1 = __bfloat162float(__float2bfloat16_rn(gf.y * (1.f / (1.f + __expf(-gf.y))) * uf.y));
                v[2 * j] = y0;
                v[2 * j + 1] = y1;
                amax = fmaxf(amax, fabsf(y0));
                amax = fmaxf(amax, fabsf(y1));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t sf_code = 0;
        uint32_t q16 = 0u;
        if (r_valid) {
            float sf_val;
            sf_code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
            float const out_scale = (amax != 0.f && sf_val != 0.f) ? rcp_approx(sf_val * rcp_approx(gs)) : 0.f;
            uint16_t r0, r1;
            {
                float const a = v[0] * out_scale;
                float const b = v[1] * out_scale;
                asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
                    : "=h"(r0) : "f"(a), "f"(b));
            }
            {
                float const a = v[2] * out_scale;
                float const b = v[3] * out_scale;
                asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
                    : "=h"(r1) : "f"(a), "f"(b));
            }
            q16 = static_cast<uint32_t>(r0 & 0xFFu) | (static_cast<uint32_t>(r1 & 0xFFu) << 8);
        }

        uint32_t const q32 = q16 | (__shfl_xor_sync(0xFFFFFFFFu, q16, 1) << 16);
        uint32_t const q32_hi = __shfl_xor_sync(0xFFFFFFFFu, q32, 2);
        if (r_valid && sub == 0) {
            int32_t const global_b = i_tile * 4 + blk;
            *reinterpret_cast<uint2*>(
                act2_q + static_cast<int64_t>(row_base_global + r) * i_half + global_b * 8) =
                make_uint2(q32, q32_hi);
        }

        uint32_t const s0 = static_cast<uint32_t>(sf_code);
        uint32_t const s01 = s0 | (__shfl_xor_sync(0xFFFFFFFFu, s0, 4) << 8);
        uint32_t const s4 = s01 | (__shfl_xor_sync(0xFFFFFFFFu, s01, 8) << 16);
        if (r_valid && blk == 0 && sub == 0) {
            *reinterpret_cast<uint32_t*>(
                act2_sf + static_cast<int64_t>(row_base_global + r) * num_ib + i_tile * 4) = s4;
        }
    }
}

// Non-persistent 1-tile-per-CTA fused GEMM1 + SwiGLU + Quant2.
// Grid: dim3(I / 64, max_ntiles); CTAs with blockIdx.y >= total_ntiles exit immediately.
template <bool kUseCsfFw4 = false>
__global__ void __launch_bounds__(128, 4) nvfp4_gemm1_swiglu_quant_tc_4w_kernel(
        uint8_t const* __restrict__ A_acts,
        uint8_t const* __restrict__ B_weights,
        uint8_t const* __restrict__ SFA_rowmajor,
        uint8_t const* __restrict__ SFB_swizzled,
        uint8_t const* __restrict__ SFB_overflow,
        uint8_t* __restrict__ act2_q,
        uint8_t* __restrict__ act2_sf,
        uint32_t const* __restrict__ tile_desc,
        int32_t const* __restrict__ total_ntiles_p,
        float const* __restrict__ g1_alpha,
        float const* __restrict__ a2_gs,
        int32_t a2_stride,
        int32_t I,
        int32_t k) {
    constexpr int32_t kTileI = 64;

    __shared__ alignas(16) __nv_bfloat16 s_up[8][kTileI + 8];
    __shared__ alignas(16) __nv_bfloat16 s_gt[8][kTileI + 8];

    pdl_wait();
    int32_t const ntile_global = blockIdx.y;
    if (ntile_global >= total_ntiles_p[0]) {
        pdl_trigger();
        return;
    }

    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const grp = lane >> 2;
    int32_t const tid_g = lane & 3;
    bool const load_sfa = (tid_g < 2);

    int32_t const i_tile = blockIdx.x;
    int32_t const n_w13 = 2 * I;
    int32_t const k_bytes = k >> 1;
    int32_t const sf_n = ((n_w13 + 127) >> 7) << 7;
    int32_t const sf_k = k >> 4;
    int32_t const sf_k_div4 = sf_k >> 2;
    int32_t const num_k128 = k >> 7;
    int32_t const num_ib = I >> 4;
    int32_t const i_half = I >> 1;
    int64_t const row8_bytes = static_cast<int64_t>(8) * k_bytes;
    int64_t const rowI_bytes = static_cast<int64_t>(I) * k_bytes;

    uint32_t const desc = __ldg(tile_desc + ntile_global);
    int32_t const rows_this_tile = static_cast<int32_t>(desc & 0x3FFu);
    int32_t const row_start_global = static_cast<int32_t>((desc >> 10) & 0xFFFu);
    int32_t const e = static_cast<int32_t>(desc >> 22);
    int32_t const m_up = i_tile * kTileI + warp * 16;

    uint8_t const* W_e = B_weights + static_cast<int64_t>(e) * (static_cast<int64_t>(n_w13) * k_bytes);
    uint8_t const* Wu_row0 = W_e + static_cast<int64_t>(m_up + grp) * k_bytes + tid_g * 16;

    uint8_t const* SFW_u_ptr = nullptr;
    uint8_t const* SFW_g_ptr = nullptr;
    uint32_t const* fw4_up_lane_ptr = nullptr;
    uint32_t const* fw4_gt_lane_ptr = nullptr;
    if constexpr (kUseCsfFw4) {
        int64_t const g_up_base = (static_cast<int64_t>(e) * (n_w13 >> 4) + (m_up >> 4)) * sf_k_div4;
        int64_t const g_gt_base = g_up_base + static_cast<int64_t>(I >> 4) * sf_k_div4;
        uint32_t const* slots_base = reinterpret_cast<uint32_t const*>(SFB_swizzled);
        fw4_up_lane_ptr = slots_base + g_up_base * quasar::csf::kCsfFw4SlotWords + lane;
        fw4_gt_lane_ptr = slots_base + g_gt_base * quasar::csf::kCsfFw4SlotWords + lane;
    } else {
        uint8_t const* SFW_e = SFB_swizzled + static_cast<int64_t>(e) * (static_cast<int64_t>(sf_n) * sf_k);
        int32_t const sf_ru = m_up + grp + (lane & 1) * 8;
        int32_t const sf_rg = sf_ru + I;
        SFW_u_ptr = SFW_e +
            (static_cast<int64_t>(sf_ru >> 7) * sf_k_div4) * 512 + (sf_ru & 31) * 16 + ((sf_ru >> 5) & 3) * 4;
        SFW_g_ptr = SFW_e +
            (static_cast<int64_t>(sf_rg >> 7) * sf_k_div4) * 512 + (sf_rg & 31) * 16 + ((sf_rg >> 5) & 3) * 4;
    }

    if (rows_this_tile <= 8) {
        bool const b0_valid = (grp < rows_this_tile);
        int32_t const b0_global = row_start_global + (b0_valid ? grp : 0);
        uint8_t const* B0_ptr = A_acts + static_cast<int64_t>(b0_global) * k_bytes + tid_g * 16;
        uint32_t const* SFB0_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b0_global) * sf_k);

        float du0 = 0.f, du1 = 0.f, du2 = 0.f, du3 = 0.f;
        float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;

        G1PipeSlot s0, s1;
        if (num_k128 >= 2) {
            load_g1_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            load_g1_step<kUseCsfFw4>(s1, 1, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            int32_t ks = 0;
            for (; ks + 3 < num_k128; ks += 2) {
                mma_g1_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
                load_g1_step<kUseCsfFw4>(s0, ks + 2, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
                mma_g1_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
                load_g1_step<kUseCsfFw4>(s1, ks + 3, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            }
            mma_g1_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
            if (ks + 2 < num_k128) {
                load_g1_step<kUseCsfFw4>(s0, ks + 2, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
                mma_g1_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
                mma_g1_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
            } else {
                mma_g1_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
            }
        } else if (num_k128 == 1) {
            load_g1_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            mma_g1_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
        }

        pdl_trigger();
        float const alpha = __ldg(g1_alpha + e);
        float const gs = __ldg(a2_gs + e * a2_stride);
        epilogue_g1_8rows(s_up, s_gt, du0, du1, du2, du3, dg0, dg1, dg2, dg3, alpha, gs,
                          rows_this_tile, row_start_global, warp, lane, grp, tid_g,
                          i_tile, i_half, num_ib, act2_q, act2_sf);
    } else {
        int32_t const rows_hi = rows_this_tile - 8;
        bool const b1_valid = (grp < rows_hi);
        int32_t const b0_global = row_start_global + grp;
        int32_t const b1_global = row_start_global + 8 + (b1_valid ? grp : 0);
        uint8_t const* B0_ptr = A_acts + static_cast<int64_t>(b0_global) * k_bytes + tid_g * 16;
        uint32_t const* SFB0_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b0_global) * sf_k);
        uint8_t const* B1_ptr = A_acts + static_cast<int64_t>(b1_global) * k_bytes + tid_g * 16;
        uint32_t const* SFB1_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b1_global) * sf_k);

        float du0 = 0.f, du1 = 0.f, du2 = 0.f, du3 = 0.f;
        float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
        float du4 = 0.f, du5 = 0.f, du6 = 0.f, du7 = 0.f;
        float dg4 = 0.f, dg5 = 0.f, dg6 = 0.f, dg7 = 0.f;

        G1WSlot s0, s1;
        if (num_k128 >= 2) {
            load_g1_w<kUseCsfFw4>(s0, 0, load_sfa, lane, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            load_g1_w<kUseCsfFw4>(s1, 1, load_sfa, lane, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            int32_t ks = 0;
            for (; ks + 3 < num_k128; ks += 2) {
                mma_g1_dual<kUseCsfFw4>(s0, ks, b1_valid, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32, grp, tid_g, lane, SFB_overflow,
                                        du0, du1, du2, du3, dg0, dg1, dg2, dg3, du4, du5, du6, du7, dg4, dg5, dg6, dg7);
                load_g1_w<kUseCsfFw4>(s0, ks + 2, load_sfa, lane, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
                mma_g1_dual<kUseCsfFw4>(s1, ks + 1, b1_valid, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32, grp, tid_g, lane, SFB_overflow,
                                        du0, du1, du2, du3, dg0, dg1, dg2, dg3, du4, du5, du6, du7, dg4, dg5, dg6, dg7);
                load_g1_w<kUseCsfFw4>(s1, ks + 3, load_sfa, lane, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            }
            mma_g1_dual<kUseCsfFw4>(s0, ks, b1_valid, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32, grp, tid_g, lane, SFB_overflow,
                                    du0, du1, du2, du3, dg0, dg1, dg2, dg3, du4, du5, du6, du7, dg4, dg5, dg6, dg7);
            if (ks + 2 < num_k128) {
                load_g1_w<kUseCsfFw4>(s0, ks + 2, load_sfa, lane, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
                mma_g1_dual<kUseCsfFw4>(s1, ks + 1, b1_valid, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32, grp, tid_g, lane, SFB_overflow,
                                        du0, du1, du2, du3, dg0, dg1, dg2, dg3, du4, du5, du6, du7, dg4, dg5, dg6, dg7);
                mma_g1_dual<kUseCsfFw4>(s0, ks + 2, b1_valid, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32, grp, tid_g, lane, SFB_overflow,
                                        du0, du1, du2, du3, dg0, dg1, dg2, dg3, du4, du5, du6, du7, dg4, dg5, dg6, dg7);
            } else {
                mma_g1_dual<kUseCsfFw4>(s1, ks + 1, b1_valid, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32, grp, tid_g, lane, SFB_overflow,
                                        du0, du1, du2, du3, dg0, dg1, dg2, dg3, du4, du5, du6, du7, dg4, dg5, dg6, dg7);
            }
        } else if (num_k128 == 1) {
            load_g1_w<kUseCsfFw4>(s0, 0, load_sfa, lane, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            mma_g1_dual<kUseCsfFw4>(s0, 0, b1_valid, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32, grp, tid_g, lane, SFB_overflow,
                                    du0, du1, du2, du3, dg0, dg1, dg2, dg3, du4, du5, du6, du7, dg4, dg5, dg6, dg7);
        }

        pdl_trigger();
        float const alpha = __ldg(g1_alpha + e);
        float const gs = __ldg(a2_gs + e * a2_stride);
        epilogue_g1_8rows(s_up, s_gt, du0, du1, du2, du3, dg0, dg1, dg2, dg3, alpha, gs,
                          8, row_start_global, warp, lane, grp, tid_g,
                          i_tile, i_half, num_ib, act2_q, act2_sf);
        __syncthreads();
        epilogue_g1_8rows(s_up, s_gt, du4, du5, du6, du7, dg4, dg5, dg6, dg7, alpha, gs,
                          rows_hi, row_start_global + 8, warp, lane, grp, tid_g,
                          i_tile, i_half, num_ib, act2_q, act2_sf);
    }
}

// Low-T (T <= 8) 2-warp (kTileI = 32) fused GEMM1 + SwiGLU + Quant2 kernel:
//   - Single-N only (rows_this_tile <= T <= 8 guaranteed -> eliminates all dual-N registers!)
//   - 2x finer grid granularity (I/32 tiles/expert -> balances 188-SM waves at M=4, 6, 8)
//   - Only 1,280 B static SMEM, <= 80 regs, 0 spills, 100% bit-exact to 4-warp path.
template <bool kUseCsfFw4 = false>
__global__ void __launch_bounds__(64, 8) nvfp4_gemm1_swiglu_quant_tc_2w_le8_kernel(
        uint8_t const* __restrict__ A_acts,
        uint8_t const* __restrict__ B_weights,
        uint8_t const* __restrict__ SFA_rowmajor,
        uint8_t const* __restrict__ SFB_swizzled,
        uint8_t const* __restrict__ SFB_overflow,
        uint8_t* __restrict__ act2_q,
        uint8_t* __restrict__ act2_sf,
        uint32_t const* __restrict__ tile_desc,
        int32_t const* __restrict__ total_ntiles_p,
        float const* __restrict__ g1_alpha,
        float const* __restrict__ a2_gs,
        int32_t a2_stride,
        int32_t I,
        int32_t k) {
    constexpr int32_t kTileI = 32;

    __shared__ alignas(16) __nv_bfloat16 s_up[8][kTileI + 8];
    __shared__ alignas(16) __nv_bfloat16 s_gt[8][kTileI + 8];

    pdl_wait();
    int32_t const ntile_global = blockIdx.y;
    if (ntile_global >= total_ntiles_p[0]) {
        pdl_trigger();
        return;
    }

    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const grp = lane >> 2;
    int32_t const tid_g = lane & 3;
    bool const load_sfa = (tid_g < 2);

    int32_t const i_tile = blockIdx.x;
    int32_t const n_w13 = 2 * I;
    int32_t const k_bytes = k >> 1;
    int32_t const sf_n = ((n_w13 + 127) >> 7) << 7;
    int32_t const sf_k = k >> 4;
    int32_t const sf_k_div4 = sf_k >> 2;
    int32_t const num_k128 = k >> 7;
    int32_t const num_ib = I >> 4;
    int32_t const i_half = I >> 1;
    int64_t const row8_bytes = static_cast<int64_t>(8) * k_bytes;
    int64_t const rowI_bytes = static_cast<int64_t>(I) * k_bytes;

    uint32_t const desc = __ldg(tile_desc + ntile_global);
    int32_t const rows_this_tile = static_cast<int32_t>(desc & 0x3FFu);
    int32_t const row_start_global = static_cast<int32_t>((desc >> 10) & 0xFFFu);
    int32_t const e = static_cast<int32_t>(desc >> 22);
    int32_t const m_up = i_tile * kTileI + warp * 16;

    uint8_t const* W_e = B_weights + static_cast<int64_t>(e) * (static_cast<int64_t>(n_w13) * k_bytes);
    uint8_t const* Wu_row0 = W_e + static_cast<int64_t>(m_up + grp) * k_bytes + tid_g * 16;

    uint8_t const* SFW_u_ptr = nullptr;
    uint8_t const* SFW_g_ptr = nullptr;
    uint32_t const* fw4_up_lane_ptr = nullptr;
    uint32_t const* fw4_gt_lane_ptr = nullptr;
    if constexpr (kUseCsfFw4) {
        int64_t const g_up_base = (static_cast<int64_t>(e) * (n_w13 >> 4) + (m_up >> 4)) * sf_k_div4;
        int64_t const g_gt_base = g_up_base + static_cast<int64_t>(I >> 4) * sf_k_div4;
        uint32_t const* slots_base = reinterpret_cast<uint32_t const*>(SFB_swizzled);
        fw4_up_lane_ptr = slots_base + g_up_base * quasar::csf::kCsfFw4SlotWords + lane;
        fw4_gt_lane_ptr = slots_base + g_gt_base * quasar::csf::kCsfFw4SlotWords + lane;
    } else {
        uint8_t const* SFW_e = SFB_swizzled + static_cast<int64_t>(e) * (static_cast<int64_t>(sf_n) * sf_k);
        int32_t const sf_ru = m_up + grp + (lane & 1) * 8;
        int32_t const sf_rg = sf_ru + I;
        SFW_u_ptr = SFW_e +
            (static_cast<int64_t>(sf_ru >> 7) * sf_k_div4) * 512 + (sf_ru & 31) * 16 + ((sf_ru >> 5) & 3) * 4;
        SFW_g_ptr = SFW_e +
            (static_cast<int64_t>(sf_rg >> 7) * sf_k_div4) * 512 + (sf_rg & 31) * 16 + ((sf_rg >> 5) & 3) * 4;
    }

    bool const b0_valid = (grp < rows_this_tile);
    int32_t const b0_global = row_start_global + (b0_valid ? grp : 0);
    uint8_t const* B0_ptr = A_acts + static_cast<int64_t>(b0_global) * k_bytes + tid_g * 16;
    uint32_t const* SFB0_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b0_global) * sf_k);

    float du0 = 0.f, du1 = 0.f, du2 = 0.f, du3 = 0.f;
    float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;

    G1PipeSlot s0, s1;
    if (num_k128 >= 2) {
        load_g1_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
        load_g1_step<kUseCsfFw4>(s1, 1, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
        int32_t ks = 0;
        for (; ks + 3 < num_k128; ks += 2) {
            mma_g1_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
            load_g1_step<kUseCsfFw4>(s0, ks + 2, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            mma_g1_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
            load_g1_step<kUseCsfFw4>(s1, ks + 3, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
        }
        mma_g1_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
        if (ks + 2 < num_k128) {
            load_g1_step<kUseCsfFw4>(s0, ks + 2, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
            mma_g1_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
            mma_g1_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
        } else {
            mma_g1_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
        }
    } else if (num_k128 == 1) {
        load_g1_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, B0_ptr, SFB0_u32, Wu_row0, row8_bytes, rowI_bytes, SFW_u_ptr, SFW_g_ptr, fw4_up_lane_ptr, fw4_gt_lane_ptr);
        mma_g1_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, du0, du1, du2, du3, dg0, dg1, dg2, dg3);
    }

    pdl_trigger();
    float const alpha = __ldg(g1_alpha + e);
    float const gs = __ldg(a2_gs + e * a2_stride);

    int32_t const n0 = tid_g * 2;
    int32_t const n1 = tid_g * 2 + 1;
    if (n0 < rows_this_tile) {
        s_up[n0][warp * 16 + grp] = __float2bfloat16_rn(du0 * alpha);
        s_up[n0][warp * 16 + grp + 8] = __float2bfloat16_rn(du2 * alpha);
        s_gt[n0][warp * 16 + grp] = __float2bfloat16_rn(dg0 * alpha);
        s_gt[n0][warp * 16 + grp + 8] = __float2bfloat16_rn(dg2 * alpha);
    }
    if (n1 < rows_this_tile) {
        s_up[n1][warp * 16 + grp] = __float2bfloat16_rn(du1 * alpha);
        s_up[n1][warp * 16 + grp + 8] = __float2bfloat16_rn(du3 * alpha);
        s_gt[n1][warp * 16 + grp] = __float2bfloat16_rn(dg1 * alpha);
        s_gt[n1][warp * 16 + grp + 8] = __float2bfloat16_rn(dg3 * alpha);
    }
    __syncthreads();

    // 64 threads = 8 rows x 2 blocks x 4 sub-lanes (1 single parallel pass for all <=8 rows).
    int32_t const r = tid >> 3;
    int32_t const blk = (tid >> 2) & 1;
    int32_t const sub = tid & 3;
    bool const r_valid = (r < rows_this_tile);

    float v[4] = {0.f, 0.f, 0.f, 0.f};
    float amax = 0.f;
    if (r_valid) {
        int32_t const col0 = blk * 16 + sub * 4;
        uint2 const u_raw = *reinterpret_cast<uint2 const*>(&s_up[r][col0]);
        uint2 const g_raw = *reinterpret_cast<uint2 const*>(&s_gt[r][col0]);
        __nv_bfloat162 const* up2 = reinterpret_cast<__nv_bfloat162 const*>(&u_raw);
        __nv_bfloat162 const* gt2 = reinterpret_cast<__nv_bfloat162 const*>(&g_raw);
#pragma unroll
        for (int32_t j = 0; j < 2; ++j) {
            float2 const uf = __bfloat1622float2(up2[j]);
            float2 const gf = __bfloat1622float2(gt2[j]);
            float const y0 = __bfloat162float(__float2bfloat16_rn(gf.x * (1.f / (1.f + __expf(-gf.x))) * uf.x));
            float const y1 = __bfloat162float(__float2bfloat16_rn(gf.y * (1.f / (1.f + __expf(-gf.y))) * uf.y));
            v[2 * j] = y0;
            v[2 * j + 1] = y1;
            amax = fmaxf(amax, fabsf(y0));
            amax = fmaxf(amax, fabsf(y1));
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    uint8_t sf_code = 0;
    uint32_t q16 = 0u;
    if (r_valid) {
        float sf_val;
        sf_code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
        float const out_scale = (amax != 0.f && sf_val != 0.f) ? rcp_approx(sf_val * rcp_approx(gs)) : 0.f;
        uint16_t r0, r1;
        {
            float const a = v[0] * out_scale;
            float const b = v[1] * out_scale;
            asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
                : "=h"(r0) : "f"(a), "f"(b));
        }
        {
            float const a = v[2] * out_scale;
            float const b = v[3] * out_scale;
            asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
                : "=h"(r1) : "f"(a), "f"(b));
        }
        q16 = static_cast<uint32_t>(r0 & 0xFFu) | (static_cast<uint32_t>(r1 & 0xFFu) << 8);
    }

    uint32_t const q32 = q16 | (__shfl_xor_sync(0xFFFFFFFFu, q16, 1) << 16);
    uint32_t const q32_hi = __shfl_xor_sync(0xFFFFFFFFu, q32, 2);
    if (r_valid && sub == 0) {
        int32_t const global_b = i_tile * 2 + blk;
        *reinterpret_cast<uint2*>(
            act2_q + static_cast<int64_t>(row_start_global + r) * i_half + global_b * 8) =
            make_uint2(q32, q32_hi);
    }

    uint32_t const sf0 = static_cast<uint32_t>(sf_code);
    uint16_t const sf2 = static_cast<uint16_t>(sf0 | (__shfl_xor_sync(0xFFFFFFFFu, sf0, 4) << 8));
    if (r_valid && blk == 0 && sub == 0) {
        *reinterpret_cast<uint16_t*>(
            act2_sf + static_cast<int64_t>(row_start_global + r) * num_ib + i_tile * 2) = sf2;
    }
}

struct G2PipeSlot {
    uint4 w0, w1, b0;
    uint32_t sfa0, sfa1, sfb0, sfb1;
};

template <bool kUseCsfFw4>
__device__ __forceinline__ void load_g2_step(
        G2PipeSlot& s, int32_t step, bool b0_valid, bool load_sfa, int32_t lane,
        uint8_t const* W_row0, uint8_t const* W_row1, uint8_t const* SFW_ptr,
        uint32_t const* fw4_lane_ptr,
        uint8_t const* B0_ptr, uint32_t const* SFB0_u32) {
    int32_t const kb = step * 64;
    int32_t const blk = step * 2;
    s.w0 = ld_w_l2(W_row0 + kb);
    s.w1 = ld_w_l2(W_row1 + kb);
    if constexpr (kUseCsfFw4) {
        // Non-blocking paired 18-lane load (slot[blk] in lanes 0..8, slot[blk+1] in lanes 9..17).
        s.sfa0 = (lane < 18) ? ld_fw4_l2(fw4_lane_ptr + step * 18) : 0u;
    } else {
        int64_t const sf_off = static_cast<int64_t>(blk) * 512;
        s.sfa0 = load_sfa ? ld_sf_nc(SFW_ptr + sf_off) : 0u;
        s.sfa1 = load_sfa ? ld_sf_nc(SFW_ptr + sf_off + 512) : 0u;
    }
    s.b0 = b0_valid ? __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb)) : make_uint4(0, 0, 0, 0);
    s.sfb0 = b0_valid ? ld_sf_nc(SFB0_u32 + blk) : 0u;
    s.sfb1 = b0_valid ? ld_sf_nc(SFB0_u32 + blk + 1) : 0u;
}

template <bool kUseCsfFw4>
__device__ __forceinline__ void mma_g2_step(
        G2PipeSlot const& s, int32_t grp, int32_t tid_g, int32_t lane,
        uint8_t const* __restrict__ overflow_raw,
        float& d0, float& d1, float& d2, float& d3) {
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1, b0_0, b1_0, b0_1, b1_1;
    transpose_4x4(s.w0, tid_g, a0_0, a2_0, a0_1, a2_1);
    transpose_4x4(s.w1, tid_g, a1_0, a3_0, a1_1, a3_1);
    transpose_4x4(s.b0, tid_g, b0_0, b1_0, b0_1, b1_1);
    if constexpr (kUseCsfFw4) {
        uint32_t const sfa0 = decode_fw4_mma_sfa_from_raw<0>(s.sfa0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, s.sfb0);
        uint32_t const sfa1 = decode_fw4_mma_sfa_from_raw<9>(s.sfa0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, s.sfb1);
    } else {
        uint32_t const sfa0 = __shfl_sync(0xFFFFFFFFu, s.sfa0, (lane & ~2));
        uint32_t const sfa1 = __shfl_sync(0xFFFFFFFFu, s.sfa1, (lane & ~2));
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, s.sfb0);
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, s.sfb1);
    }
}

struct G2DualSlot {
    uint4 w0, w1, b0, b1;
    uint32_t sfa0, sfa1, sfb0_0, sfb0_1, sfb1_0, sfb1_1;
};

template <bool kUseCsfFw4>
__device__ __forceinline__ void load_g2_dual(
        G2DualSlot& s, int32_t step, bool b1_valid, bool load_sfa, int32_t lane,
        uint8_t const* W_row0, uint8_t const* W_row1, uint8_t const* SFW_ptr,
        uint32_t const* fw4_lane_ptr,
        uint8_t const* B0_ptr, uint32_t const* SFB0_u32,
        uint8_t const* B1_ptr, uint32_t const* SFB1_u32) {
    int32_t const kb = step * 64;
    int32_t const blk = step * 2;
    s.w0 = ld_w_l2(W_row0 + kb);
    s.w1 = ld_w_l2(W_row1 + kb);
    if constexpr (kUseCsfFw4) {
        s.sfa0 = (lane < 18) ? ld_fw4_l2(fw4_lane_ptr + step * 18) : 0u;
    } else {
        int64_t const sf_off = static_cast<int64_t>(blk) * 512;
        s.sfa0 = load_sfa ? ld_sf_nc(SFW_ptr + sf_off) : 0u;
        s.sfa1 = load_sfa ? ld_sf_nc(SFW_ptr + sf_off + 512) : 0u;
    }
    s.b0 = __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb));
    s.sfb0_0 = ld_sf_nc(SFB0_u32 + blk);
    s.sfb0_1 = ld_sf_nc(SFB0_u32 + blk + 1);
    s.b1 = b1_valid ? __ldg(reinterpret_cast<uint4 const*>(B1_ptr + kb)) : make_uint4(0, 0, 0, 0);
    s.sfb1_0 = b1_valid ? ld_sf_nc(SFB1_u32 + blk) : 0u;
    s.sfb1_1 = b1_valid ? ld_sf_nc(SFB1_u32 + blk + 1) : 0u;
}

template <bool kUseCsfFw4>
__device__ __forceinline__ void mma_g2_dual_slot(
        G2DualSlot const& s, int32_t grp, int32_t tid_g, int32_t lane,
        uint8_t const* __restrict__ overflow_raw,
        float& d0, float& d1, float& d2, float& d3,
        float& d4, float& d5, float& d6, float& d7) {
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    uint32_t b0_0, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2, b1_3;
    transpose_4x4(s.w0, tid_g, a0_0, a2_0, a0_1, a2_1);
    transpose_4x4(s.w1, tid_g, a1_0, a3_0, a1_1, a3_1);
    transpose_4x4(s.b0, tid_g, b0_0, b0_1, b0_2, b0_3);
    transpose_4x4(s.b1, tid_g, b1_0, b1_1, b1_2, b1_3);
    if constexpr (kUseCsfFw4) {
        uint32_t const sfa0 = decode_fw4_mma_sfa_from_raw<0>(s.sfa0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b0_1, sfa0, s.sfb0_0);
        nvfp4_mma_m16n8k64(d4, d5, d6, d7, a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sfa0, s.sfb1_0);
        uint32_t const sfa1 = decode_fw4_mma_sfa_from_raw<9>(s.sfa0, overflow_raw, lane, grp, tid_g);
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_2, b0_3, sfa1, s.sfb0_1);
        nvfp4_mma_m16n8k64(d4, d5, d6, d7, a0_1, a1_1, a2_1, a3_1, b1_2, b1_3, sfa1, s.sfb1_1);
    } else {
        uint32_t const sfa0 = __shfl_sync(0xFFFFFFFFu, s.sfa0, (lane & ~2));
        uint32_t const sfa1 = __shfl_sync(0xFFFFFFFFu, s.sfa1, (lane & ~2));
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b0_1, sfa0, s.sfb0_0);
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_2, b0_3, sfa1, s.sfb0_1);
        nvfp4_mma_m16n8k64(d4, d5, d6, d7, a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sfa0, s.sfb1_0);
        nvfp4_mma_m16n8k64(d4, d5, d6, d7, a0_1, a1_1, a2_1, a3_1, b1_2, b1_3, sfa1, s.sfb1_1);
    }
}

__device__ __forceinline__ void epilogue_g2_8rows(
        __nv_bfloat16 (&s_out)[8][136],
        float d0, float d1, float d2, float d3,
        float alpha, int32_t rows_sub, int32_t row_base_global,
        int32_t tid, int32_t warp, int32_t grp, int32_t tid_g,
        int32_t m_tile, int32_t n, __nv_bfloat16* __restrict__ D_out) {
    int32_t const n0 = tid_g * 2;
    int32_t const n1 = tid_g * 2 + 1;
    if (n0 < rows_sub) {
        s_out[n0][warp * 16 + grp] = __float2bfloat16_rn(d0 * alpha);
        s_out[n0][warp * 16 + grp + 8] = __float2bfloat16_rn(d2 * alpha);
    }
    if (n1 < rows_sub) {
        s_out[n1][warp * 16 + grp] = __float2bfloat16_rn(d1 * alpha);
        s_out[n1][warp * 16 + grp + 8] = __float2bfloat16_rn(d3 * alpha);
    }
    __syncthreads();
    int32_t const total_u4 = rows_sub * 16;
    if (tid < total_u4) {
        int32_t const r = tid >> 4;
        int32_t const c = (tid & 15) << 3;
        *reinterpret_cast<uint4*>(D_out + static_cast<int64_t>(row_base_global + r) * n + m_tile * 128 + c) =
            *reinterpret_cast<uint4 const*>(&s_out[r][c]);
    }
}

template <int32_t kStages, int32_t kMinBlocks, bool kUseCsfFw4 = false>
__global__ void __launch_bounds__(256, kMinBlocks) nvfp4_gemm_tc_8w_kernel(
        uint8_t const* __restrict__ A_acts,
        uint8_t const* __restrict__ B_weights,
        uint8_t const* __restrict__ SFA_rowmajor,
        uint8_t const* __restrict__ SFB_swizzled,
        uint8_t const* __restrict__ SFB_overflow,
        __nv_bfloat16* __restrict__ D_out,
        uint32_t const* __restrict__ tile_desc,
        int32_t const* __restrict__ total_ntiles_p,
        float const* __restrict__ g_alpha,
        int32_t n,
        int32_t k) {
    constexpr int32_t kTileM = 128;

    __shared__ alignas(16) __nv_bfloat16 s_out[8][kTileM + 8];

    pdl_wait();
    int32_t const total_ntiles = total_ntiles_p[0];
    int32_t const m_tiles_per_n = n / kTileM;
    int32_t const total_tiles = total_ntiles * m_tiles_per_n;
    if (blockIdx.x >= total_tiles) {
        pdl_trigger();
        return;
    }

    int32_t const step_q = gridDim.x / m_tiles_per_n;
    int32_t const step_r = gridDim.x - step_q * m_tiles_per_n;
    int32_t ntile_global = blockIdx.x / m_tiles_per_n;
    int32_t m_tile = blockIdx.x - ntile_global * m_tiles_per_n;

    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const grp = lane >> 2;
    int32_t const tid_g = lane & 3;
    bool const load_sfa = (tid_g < 2);
    int32_t const sf_r_local = warp * 16 + grp + (lane & 1) * 8;
    int32_t const sf_intra_off = (sf_r_local & 31) * 16 + ((sf_r_local >> 5) & 3) * 4;

    int32_t const k_bytes = k >> 1;
    int32_t const sf_n = ((n + 127) >> 7) << 7;
    int32_t const sf_k = k >> 4;
    int32_t const sf_k_div4 = sf_k >> 2;
    int32_t const num_k128 = k >> 7;
    bool const has_k64_tail = (k & 64) != 0;
    int64_t const w_expert_stride = static_cast<int64_t>(n) * k_bytes;
    int64_t const sf_expert_stride = static_cast<int64_t>(sf_n) * sf_k;
    int64_t const sf_m128_stride = static_cast<int64_t>(sf_k_div4) * 512;
    int32_t const n16_total = n >> 4;
    uint32_t const* fw4_slots_lane_base = nullptr;
    if constexpr (kUseCsfFw4) {
        fw4_slots_lane_base = reinterpret_cast<uint32_t const*>(SFB_swizzled) + lane;
    }

    for (int32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        bool const has_next_tile = (tile_id + gridDim.x < total_tiles);

        uint32_t const desc = __ldg(tile_desc + ntile_global);
        int32_t const rows_this_tile = static_cast<int32_t>(desc & 0x3FFu);
        int32_t const row_start_global = static_cast<int32_t>((desc >> 10) & 0xFFFu);
        int32_t const e = static_cast<int32_t>(desc >> 22);
        int32_t const m_base = m_tile * kTileM + warp * 16;

        uint8_t const* W_e = B_weights + static_cast<int64_t>(e) * w_expert_stride;
        uint8_t const* SFW_ptr = nullptr;
        uint32_t const* fw4_lane_ptr = nullptr;
        if constexpr (kUseCsfFw4) {
            int64_t const g_base = (static_cast<int64_t>(e) * n16_total + (m_base >> 4)) * sf_k_div4;
            fw4_lane_ptr = fw4_slots_lane_base + g_base * quasar::csf::kCsfFw4SlotWords;
        } else {
            SFW_ptr = SFB_swizzled + static_cast<int64_t>(e) * sf_expert_stride +
                      static_cast<int64_t>(m_tile) * sf_m128_stride + sf_intra_off;
        }
        uint8_t const* W_row0 = W_e + static_cast<int64_t>(m_base + grp) * k_bytes + tid_g * 16;
        uint8_t const* W_row1 = W_e + static_cast<int64_t>(m_base + grp + 8) * k_bytes + tid_g * 16;

        if (rows_this_tile <= 8) {
            bool const b0_valid = (grp < rows_this_tile);
            int32_t const b0_global = row_start_global + (b0_valid ? grp : 0);
            uint8_t const* B0_ptr = A_acts + static_cast<int64_t>(b0_global) * k_bytes + tid_g * 16;
            uint32_t const* SFB0_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b0_global) * sf_k);

            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

            if constexpr (kStages == 2) {
                G2PipeSlot s0, s1;
                if (num_k128 >= 2) {
                    load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    load_g2_step<kUseCsfFw4>(s1, 1, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    int32_t ks = 0;
                    for (; ks + 3 < num_k128; ks += 2) {
                        mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                        load_g2_step<kUseCsfFw4>(s0, ks + 2, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                        mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                        load_g2_step<kUseCsfFw4>(s1, ks + 3, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    }
                    mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                    if (ks + 2 < num_k128) {
                        load_g2_step<kUseCsfFw4>(s0, ks + 2, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                        mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                        mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                    } else {
                        mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                    }
                } else if (num_k128 == 1) {
                    load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                }
            } else {
                G2PipeSlot s0, s1, s2;
                if (num_k128 >= 3) {
                    load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    load_g2_step<kUseCsfFw4>(s1, 1, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    load_g2_step<kUseCsfFw4>(s2, 2, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    int32_t ks = 0;
                    for (; ks + 5 < num_k128; ks += 3) {
                        mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                        load_g2_step<kUseCsfFw4>(s0, ks + 3, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                        mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                        load_g2_step<kUseCsfFw4>(s1, ks + 4, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                        mma_g2_step<kUseCsfFw4>(s2, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                        load_g2_step<kUseCsfFw4>(s2, ks + 5, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    }
                    int32_t const rem = num_k128 - ks;
                    mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                    if (rem > 3) load_g2_step<kUseCsfFw4>(s0, ks + 3, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                    if (rem > 4) load_g2_step<kUseCsfFw4>(s1, ks + 4, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    mma_g2_step<kUseCsfFw4>(s2, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                    if (rem > 3) mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                    if (rem > 4) mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                } else if (num_k128 == 2) {
                    load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    load_g2_step<kUseCsfFw4>(s1, 1, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                    mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                } else if (num_k128 == 1) {
                    load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                    mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                }
            }
            if (has_k64_tail) {
                int32_t const kb = num_k128 * 64;
                int32_t const blk = num_k128 * 2;
                uint4 const w0 = (tid_g < 2) ? ld_w_l2(W_row0 + kb) : make_uint4(0, 0, 0, 0);
                uint4 const w1 = (tid_g < 2) ? ld_w_l2(W_row1 + kb) : make_uint4(0, 0, 0, 0);
                uint32_t sfa0_r = 0u;
                if constexpr (kUseCsfFw4) {
                    sfa0_r = (lane < 9) ? ld_fw4_l2(fw4_lane_ptr + num_k128 * 18) : 0u;
                } else {
                    sfa0_r = load_sfa ? ld_sf_nc(SFW_ptr + static_cast<int64_t>(blk) * 512) : 0u;
                }
                uint4 const b0 = (b0_valid && tid_g < 2) ? __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb)) : make_uint4(0, 0, 0, 0);
                uint32_t const sfb0_0 = b0_valid ? ld_sf_nc(SFB0_u32 + blk) : 0u;
                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1, b0_0, b1_0, b0_1, b1_1;
                transpose_4x4(w0, tid_g, a0_0, a2_0, a0_1, a2_1);
                transpose_4x4(w1, tid_g, a1_0, a3_0, a1_1, a3_1);
                transpose_4x4(b0, tid_g, b0_0, b1_0, b0_1, b1_1);
                uint32_t sfa0;
                if constexpr (kUseCsfFw4) {
                    sfa0 = decode_fw4_mma_sfa_from_raw<0>(sfa0_r, SFB_overflow, lane, grp, tid_g);
                } else {
                    sfa0 = __shfl_sync(0xFFFFFFFFu, sfa0_r, (lane & ~2));
                }
                nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0_0);
            }

            if (!has_next_tile) pdl_trigger();
            float const alpha = __ldg(g_alpha + e);
            epilogue_g2_8rows(s_out, d0, d1, d2, d3, alpha, rows_this_tile, row_start_global,
                              tid, warp, grp, tid_g, m_tile, n, D_out);
        } else {
            int32_t const rows_hi = rows_this_tile - 8;
            bool const b1_valid = (grp < rows_hi);
            int32_t const b0_global = row_start_global + grp;
            int32_t const b1_global = row_start_global + 8 + (b1_valid ? grp : 0);
            uint8_t const* B0_ptr = A_acts + static_cast<int64_t>(b0_global) * k_bytes + tid_g * 16;
            uint32_t const* SFB0_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b0_global) * sf_k);
            uint8_t const* B1_ptr = A_acts + static_cast<int64_t>(b1_global) * k_bytes + tid_g * 16;
            uint32_t const* SFB1_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b1_global) * sf_k);

            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            float d4 = 0.f, d5 = 0.f, d6 = 0.f, d7 = 0.f;

            if constexpr (kStages == 2) {
                G2DualSlot s0, s1;
                if (num_k128 >= 2) {
                    load_g2_dual<kUseCsfFw4>(s0, 0, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    load_g2_dual<kUseCsfFw4>(s1, 1, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    int32_t ks = 0;
                    for (; ks + 3 < num_k128; ks += 2) {
                        mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                        load_g2_dual<kUseCsfFw4>(s0, ks + 2, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                        mma_g2_dual_slot<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                        load_g2_dual<kUseCsfFw4>(s1, ks + 3, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    }
                    mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                    if (ks + 2 < num_k128) {
                        load_g2_dual<kUseCsfFw4>(s0, ks + 2, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                        mma_g2_dual_slot<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                        mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                    } else {
                        mma_g2_dual_slot<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                    }
                } else if (num_k128 == 1) {
                    load_g2_dual<kUseCsfFw4>(s0, 0, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                }
            } else {
                G2DualSlot s0, s1, s2;
                if (num_k128 >= 3) {
                    load_g2_dual<kUseCsfFw4>(s0, 0, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    load_g2_dual<kUseCsfFw4>(s1, 1, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    load_g2_dual<kUseCsfFw4>(s2, 2, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    int32_t ks = 0;
                    for (; ks + 5 < num_k128; ks += 3) {
                        mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                        load_g2_dual<kUseCsfFw4>(s0, ks + 3, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                        mma_g2_dual_slot<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                        load_g2_dual<kUseCsfFw4>(s1, ks + 4, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                        mma_g2_dual_slot<kUseCsfFw4>(s2, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                        load_g2_dual<kUseCsfFw4>(s2, ks + 5, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    }
                    int32_t const rem = num_k128 - ks;
                    mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                    if (rem > 3) load_g2_dual<kUseCsfFw4>(s0, ks + 3, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    mma_g2_dual_slot<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                    if (rem > 4) load_g2_dual<kUseCsfFw4>(s1, ks + 4, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    mma_g2_dual_slot<kUseCsfFw4>(s2, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                    if (rem > 3) mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                    if (rem > 4) mma_g2_dual_slot<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                } else if (num_k128 == 2) {
                    load_g2_dual<kUseCsfFw4>(s0, 0, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    load_g2_dual<kUseCsfFw4>(s1, 1, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                    mma_g2_dual_slot<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                } else if (num_k128 == 1) {
                    load_g2_dual<kUseCsfFw4>(s0, 0, b1_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32, B1_ptr, SFB1_u32);
                    mma_g2_dual_slot<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3, d4, d5, d6, d7);
                }
            }
            if (has_k64_tail) {
                int32_t const kb = num_k128 * 64;
                int32_t const blk = num_k128 * 2;
                uint4 const w0 = (tid_g < 2) ? ld_w_l2(W_row0 + kb) : make_uint4(0, 0, 0, 0);
                uint4 const w1 = (tid_g < 2) ? ld_w_l2(W_row1 + kb) : make_uint4(0, 0, 0, 0);
                uint32_t sfa0_r = 0u;
                if constexpr (kUseCsfFw4) {
                    sfa0_r = (lane < 9) ? ld_fw4_l2(fw4_lane_ptr + num_k128 * 18) : 0u;
                } else {
                    sfa0_r = load_sfa ? ld_sf_nc(SFW_ptr + static_cast<int64_t>(blk) * 512) : 0u;
                }
                uint4 const b0 = (tid_g < 2) ? __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb)) : make_uint4(0, 0, 0, 0);
                uint32_t const sfb0_0 = ld_sf_nc(SFB0_u32 + blk);
                uint4 const b1 = (b1_valid && tid_g < 2) ? __ldg(reinterpret_cast<uint4 const*>(B1_ptr + kb)) : make_uint4(0, 0, 0, 0);
                uint32_t const sfb1_0 = b1_valid ? ld_sf_nc(SFB1_u32 + blk) : 0u;
                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                uint32_t b0_0, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2, b1_3;
                transpose_4x4(w0, tid_g, a0_0, a2_0, a0_1, a2_1);
                transpose_4x4(w1, tid_g, a1_0, a3_0, a1_1, a3_1);
                transpose_4x4(b0, tid_g, b0_0, b0_1, b0_2, b0_3);
                transpose_4x4(b1, tid_g, b1_0, b1_1, b1_2, b1_3);
                uint32_t sfa0;
                if constexpr (kUseCsfFw4) {
                    sfa0 = decode_fw4_mma_sfa_from_raw<0>(sfa0_r, SFB_overflow, lane, grp, tid_g);
                } else {
                    sfa0 = __shfl_sync(0xFFFFFFFFu, sfa0_r, (lane & ~2));
                }
                nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b0_1, sfa0, sfb0_0);
                nvfp4_mma_m16n8k64(d4, d5, d6, d7, a0_0, a1_0, a2_0, a3_0, b1_0, b1_1, sfa0, sfb1_0);
            }

            if (!has_next_tile) pdl_trigger();
            float const alpha = __ldg(g_alpha + e);
            epilogue_g2_8rows(s_out, d0, d1, d2, d3, alpha, 8, row_start_global,
                              tid, warp, grp, tid_g, m_tile, n, D_out);
            __syncthreads();
            epilogue_g2_8rows(s_out, d4, d5, d6, d7, alpha, rows_hi, row_start_global + 8,
                              tid, warp, grp, tid_g, m_tile, n, D_out);
        }

        if (has_next_tile) {
            __syncthreads();
            ntile_global += step_q;
            m_tile += step_r;
            if (m_tile >= m_tiles_per_n) {
                m_tile -= m_tiles_per_n;
                ++ntile_global;
            }
        }
    }
}

// Low-T (T <= 8) non-persistent 4-warp (kTileM = 64) single-N GEMM2 kernel:
//   - Grid: dim3(H / 64, max_ntiles) -> 2x finer wave balance on 188 SMs at M=4, 6, 8
//   - Eliminates persistent loop + dual-N registers -> <= 64 regs (2-stage), 8 CTAs/SM!
template <int32_t kStages, int32_t kMinBlocks, bool kUseCsfFw4 = false>
__global__ void __launch_bounds__(128, kMinBlocks) nvfp4_gemm_tc_4w_le8_kernel(
        uint8_t const* __restrict__ A_acts,
        uint8_t const* __restrict__ B_weights,
        uint8_t const* __restrict__ SFA_rowmajor,
        uint8_t const* __restrict__ SFB_swizzled,
        uint8_t const* __restrict__ SFB_overflow,
        __nv_bfloat16* __restrict__ D_out,
        uint32_t const* __restrict__ tile_desc,
        int32_t const* __restrict__ total_ntiles_p,
        float const* __restrict__ g_alpha,
        int32_t n,
        int32_t k) {
    constexpr int32_t kTileM = 64;

    __shared__ alignas(16) __nv_bfloat16 s_out[8][kTileM + 8];

    pdl_wait();
    int32_t const ntile_global = blockIdx.y;
    if (ntile_global >= total_ntiles_p[0]) {
        pdl_trigger();
        return;
    }

    int32_t const m_tile = blockIdx.x;
    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const grp = lane >> 2;
    int32_t const tid_g = lane & 3;
    bool const load_sfa = (tid_g < 2);

    int32_t const k_bytes = k >> 1;
    int32_t const sf_n = ((n + 127) >> 7) << 7;
    int32_t const sf_k = k >> 4;
    int32_t const sf_k_div4 = sf_k >> 2;
    int32_t const num_k128 = k >> 7;
    bool const has_k64_tail = (k & 64) != 0;

    uint32_t const desc = __ldg(tile_desc + ntile_global);
    int32_t const rows_this_tile = static_cast<int32_t>(desc & 0x3FFu);
    int32_t const row_start_global = static_cast<int32_t>((desc >> 10) & 0xFFFu);
    int32_t const e = static_cast<int32_t>(desc >> 22);
    int32_t const m_base = m_tile * kTileM + warp * 16;

    uint8_t const* W_e = B_weights + static_cast<int64_t>(e) * (static_cast<int64_t>(n) * k_bytes);
    uint8_t const* SFW_ptr = nullptr;
    uint32_t const* fw4_lane_ptr = nullptr;
    if constexpr (kUseCsfFw4) {
        int64_t const g_base = (static_cast<int64_t>(e) * (n >> 4) + (m_base >> 4)) * sf_k_div4;
        fw4_lane_ptr = reinterpret_cast<uint32_t const*>(SFB_swizzled) +
                       g_base * quasar::csf::kCsfFw4SlotWords + lane;
    } else {
        int32_t const sf_r = m_base + grp + (lane & 1) * 8;
        SFW_ptr = SFB_swizzled + static_cast<int64_t>(e) * (static_cast<int64_t>(sf_n) * sf_k) +
                  (static_cast<int64_t>(sf_r >> 7) * sf_k_div4) * 512 +
                  (sf_r & 31) * 16 + ((sf_r >> 5) & 3) * 4;
    }
    uint8_t const* W_row0 = W_e + static_cast<int64_t>(m_base + grp) * k_bytes + tid_g * 16;
    uint8_t const* W_row1 = W_e + static_cast<int64_t>(m_base + grp + 8) * k_bytes + tid_g * 16;

    bool const b0_valid = (grp < rows_this_tile);
    int32_t const b0_global = row_start_global + (b0_valid ? grp : 0);
    uint8_t const* B0_ptr = A_acts + static_cast<int64_t>(b0_global) * k_bytes + tid_g * 16;
    uint32_t const* SFB0_u32 = reinterpret_cast<uint32_t const*>(SFA_rowmajor + static_cast<int64_t>(b0_global) * sf_k);

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    if constexpr (kStages == 2) {
        G2PipeSlot s0, s1;
        if (num_k128 >= 2) {
            load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            load_g2_step<kUseCsfFw4>(s1, 1, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            int32_t ks = 0;
            for (; ks + 3 < num_k128; ks += 2) {
                mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                load_g2_step<kUseCsfFw4>(s0, ks + 2, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                load_g2_step<kUseCsfFw4>(s1, ks + 3, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            }
            mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
            if (ks + 2 < num_k128) {
                load_g2_step<kUseCsfFw4>(s0, ks + 2, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
            } else {
                mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
            }
        } else if (num_k128 == 1) {
            load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
        }
    } else {
        G2PipeSlot s0, s1, s2;
        if (num_k128 >= 3) {
            load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            load_g2_step<kUseCsfFw4>(s1, 1, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            load_g2_step<kUseCsfFw4>(s2, 2, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            int32_t ks = 0;
            for (; ks + 5 < num_k128; ks += 3) {
                mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                load_g2_step<kUseCsfFw4>(s0, ks + 3, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                load_g2_step<kUseCsfFw4>(s1, ks + 4, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
                mma_g2_step<kUseCsfFw4>(s2, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
                load_g2_step<kUseCsfFw4>(s2, ks + 5, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            }
            int32_t const rem = num_k128 - ks;
            mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
            if (rem > 3) load_g2_step<kUseCsfFw4>(s0, ks + 3, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
            if (rem > 4) load_g2_step<kUseCsfFw4>(s1, ks + 4, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            mma_g2_step<kUseCsfFw4>(s2, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
            if (rem > 3) mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
            if (rem > 4) mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
        } else if (num_k128 == 2) {
            load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            load_g2_step<kUseCsfFw4>(s1, 1, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
            mma_g2_step<kUseCsfFw4>(s1, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
        } else if (num_k128 == 1) {
            load_g2_step<kUseCsfFw4>(s0, 0, b0_valid, load_sfa, lane, W_row0, W_row1, SFW_ptr, fw4_lane_ptr, B0_ptr, SFB0_u32);
            mma_g2_step<kUseCsfFw4>(s0, grp, tid_g, lane, SFB_overflow, d0, d1, d2, d3);
        }
    }
    if (has_k64_tail) {
        int32_t const kb = num_k128 * 64;
        int32_t const blk = num_k128 * 2;
        uint4 const w0 = (tid_g < 2) ? ld_w_l2(W_row0 + kb) : make_uint4(0, 0, 0, 0);
        uint4 const w1 = (tid_g < 2) ? ld_w_l2(W_row1 + kb) : make_uint4(0, 0, 0, 0);
        uint32_t sfa0_r = 0u;
        if constexpr (kUseCsfFw4) {
            sfa0_r = (lane < 9) ? ld_fw4_l2(fw4_lane_ptr + num_k128 * 18) : 0u;
        } else {
            sfa0_r = load_sfa ? ld_sf_nc(SFW_ptr + static_cast<int64_t>(blk) * 512) : 0u;
        }
        uint4 const b0 = (b0_valid && tid_g < 2) ? __ldg(reinterpret_cast<uint4 const*>(B0_ptr + kb)) : make_uint4(0, 0, 0, 0);
        uint32_t const sfb0_0 = b0_valid ? ld_sf_nc(SFB0_u32 + blk) : 0u;
        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1, b0_0, b1_0, b0_1, b1_1;
        transpose_4x4(w0, tid_g, a0_0, a2_0, a0_1, a2_1);
        transpose_4x4(w1, tid_g, a1_0, a3_0, a1_1, a3_1);
        transpose_4x4(b0, tid_g, b0_0, b1_0, b0_1, b1_1);
        uint32_t sfa0;
        if constexpr (kUseCsfFw4) {
            sfa0 = decode_fw4_mma_sfa_from_raw<0>(sfa0_r, SFB_overflow, lane, grp, tid_g);
        } else {
            sfa0 = __shfl_sync(0xFFFFFFFFu, sfa0_r, (lane & ~2));
        }
        nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0_0);
    }

    pdl_trigger();
    float const alpha = __ldg(g_alpha + e);
    int32_t const n0 = tid_g * 2;
    int32_t const n1 = tid_g * 2 + 1;
    if (n0 < rows_this_tile) {
        s_out[n0][warp * 16 + grp] = __float2bfloat16_rn(d0 * alpha);
        s_out[n0][warp * 16 + grp + 8] = __float2bfloat16_rn(d2 * alpha);
    }
    if (n1 < rows_this_tile) {
        s_out[n1][warp * 16 + grp] = __float2bfloat16_rn(d1 * alpha);
        s_out[n1][warp * 16 + grp + 8] = __float2bfloat16_rn(d3 * alpha);
    }
    __syncthreads();
    int32_t const total_u4 = rows_this_tile * 8;
    if (tid < total_u4) {
        int32_t const r = tid >> 3;
        int32_t const c = (tid & 7) << 3;
        *reinterpret_cast<uint4*>(D_out + static_cast<int64_t>(row_start_global + r) * n + m_tile * 64 + c) =
            *reinterpret_cast<uint4 const*>(&s_out[r][c]);
    }
}

__global__ void __launch_bounds__(512) combine_topk_tc_kernel(
        __nv_bfloat16 const* __restrict__ down_bf16,
        int32_t const* __restrict__ src2dst,
        float const* __restrict__ topk_w,
        __nv_bfloat16* __restrict__ out,
        __nv_bfloat16 const* __restrict__ shared_x,
        __nv_bfloat16 const* __restrict__ shared_gate_w,
        __nv_bfloat16 const* __restrict__ shared_out,
        int32_t T,
        int32_t H,
        int32_t topk,
        int32_t max_rows) {
    int32_t const t = blockIdx.x;
    if (t >= T) return;
    int32_t const stride_cols = blockDim.x * 8;

    // Overlap shared_expert_gate dot(x[t], gate_w) with gemm2 tail BEFORE pdl_wait()
    // since shared_x and shared_gate_w are already ready before gemm2 completes.
    float shared_g = 0.0f;
    __shared__ float s_warp_dot[16];
    bool const fuse_shared = (shared_out != nullptr && shared_gate_w != nullptr && shared_x != nullptr);
    if (fuse_shared) {
        float local_dot = 0.0f;
        for (int32_t col = threadIdx.x * 8; col < H; col += stride_cols) {
            uint4 const xr = *reinterpret_cast<uint4 const*>(shared_x + static_cast<int64_t>(t) * H + col);
            uint4 const wr = *reinterpret_cast<uint4 const*>(shared_gate_w + col);
            __nv_bfloat162 const* xh = reinterpret_cast<__nv_bfloat162 const*>(&xr);
            __nv_bfloat162 const* wh = reinterpret_cast<__nv_bfloat162 const*>(&wr);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 const xf = __bfloat1622float2(xh[i]);
                float2 const wf = __bfloat1622float2(wh[i]);
                local_dot = fmaf(xf.x, wf.x, local_dot);
                local_dot = fmaf(xf.y, wf.y, local_dot);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_dot += __shfl_down_sync(0xffffffffu, local_dot, offset);
        }
        int32_t const lane = threadIdx.x & 31;
        int32_t const warp = threadIdx.x >> 5;
        int32_t const nwarps = blockDim.x >> 5;
        if (lane == 0) s_warp_dot[warp] = local_dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.0f;
            for (int w = 0; w < nwarps; ++w) total += s_warp_dot[w];
            s_warp_dot[0] = 1.0f / (1.0f + __expf(-total));
        }
        __syncthreads();
        shared_g = s_warp_dot[0];
    }

    pdl_wait();
    __shared__ int32_t s_dst[MAX_TOPK];
    __shared__ float s_w[MAX_TOPK];
    if (threadIdx.x < topk) {
        s_dst[threadIdx.x] = src2dst[t * topk + threadIdx.x];
        s_w[threadIdx.x] = topk_w[t * topk + threadIdx.x];
    }
    __syncthreads();
    // Only T CTAs run combine_topk; trigger downstream HC boundary K0/K1/K2 early onto the
    // idle SMs so it streams norm_w/down_fp8/up_fp8 while we sum topk experts and write out.
    pdl_trigger();

    for (int32_t col = threadIdx.x * 8; col < H; col += stride_cols) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < topk; ++k) {
            int32_t const d = s_dst[k];
            if (static_cast<uint32_t>(d) < static_cast<uint32_t>(max_rows)) {
                float const w = s_w[k];
                uint4 const raw = *reinterpret_cast<uint4 const*>(down_bf16 + static_cast<int64_t>(d) * H + col);
                __nv_bfloat162 const* h2 = reinterpret_cast<__nv_bfloat162 const*>(&raw);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 const f = __bfloat1622float2(h2[i]);
                    acc[2 * i] = fmaf(f.x, w, acc[2 * i]);
                    acc[2 * i + 1] = fmaf(f.y, w, acc[2 * i + 1]);
                }
            }
        }
        if (fuse_shared) {
            uint4 const sraw = *reinterpret_cast<uint4 const*>(shared_out + static_cast<int64_t>(t) * H + col);
            __nv_bfloat162 const* sh2 = reinterpret_cast<__nv_bfloat162 const*>(&sraw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 const sf = __bfloat1622float2(sh2[i]);
                acc[2 * i] = fmaf(sf.x, shared_g, acc[2 * i]);
                acc[2 * i + 1] = fmaf(sf.y, shared_g, acc[2 * i + 1]);
            }
        }
        __nv_bfloat162 out2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out2[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        }
        *reinterpret_cast<uint4*>(out + static_cast<int64_t>(t) * H + col) = *reinterpret_cast<uint4 const*>(out2);
    }
}

struct TcWs {
    at::Tensor offsets, src2dst, dst_token, dst_expert, tile_desc, total_ntiles;
    at::Tensor act1_q, act1_sf, act2_q, act2_sf, down_out;
    int32_t sm_count = 0;
    int32_t cap_rows = 0;
    int32_t cap_h = 0;
    int32_t cap_i = 0;
    int32_t cap_e = 0;
};
static TcWs g_tc_ws;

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

bool ensure_tc_ws(const at::Tensor& like, int32_t req_h, int32_t req_i, int32_t req_topk, int32_t req_e) {
    int32_t const req_rows = std::min(MAX_T * req_topk, MAX_ROWS_HARD);
    bool const same_dev = g_tc_ws.offsets.defined() && g_tc_ws.offsets.device() == like.device();
    if (same_dev && g_tc_ws.cap_rows >= req_rows && g_tc_ws.cap_h >= req_h &&
        g_tc_ws.cap_i >= req_i && g_tc_ws.cap_e >= req_e) {
        return false;
    }
    const c10::cuda::CUDAGuard guard(like.device());
    auto opts = like.options();
    int32_t const new_rows = same_dev ? std::max(g_tc_ws.cap_rows, req_rows) : req_rows;
    int32_t const new_h = same_dev ? std::max(g_tc_ws.cap_h, req_h) : req_h;
    int32_t const new_i = same_dev ? std::max(g_tc_ws.cap_i, req_i) : req_i;
    int32_t const new_e = same_dev ? std::max(g_tc_ws.cap_e, req_e) : req_e;

    g_tc_ws.offsets = at::empty({new_e + 1}, opts.dtype(at::kInt));
    g_tc_ws.src2dst = at::empty({new_rows}, opts.dtype(at::kInt));
    g_tc_ws.dst_token = at::empty({new_rows}, opts.dtype(at::kInt));
    g_tc_ws.dst_expert = at::empty({new_rows}, opts.dtype(at::kInt));
    g_tc_ws.tile_desc = at::empty({new_rows}, opts.dtype(at::kInt));
    g_tc_ws.total_ntiles = at::empty({1}, opts.dtype(at::kInt));
    g_tc_ws.act1_q = at::empty({new_rows, new_h / 2}, opts.dtype(at::kByte));
    g_tc_ws.act1_sf = at::empty({new_rows, new_h / 16}, opts.dtype(at::kByte));
    g_tc_ws.act2_q = at::empty({new_rows, new_i / 2}, opts.dtype(at::kByte));
    g_tc_ws.act2_sf = at::empty({new_rows, new_i / 16}, opts.dtype(at::kByte));
    g_tc_ws.down_out = at::empty({new_rows, new_h}, opts.dtype(at::kBFloat16));
    cudaDeviceGetAttribute(&g_tc_ws.sm_count, cudaDevAttrMultiProcessorCount, like.get_device());
    g_tc_ws.cap_rows = new_rows;
    g_tc_ws.cap_h = new_h;
    g_tc_ws.cap_i = new_i;
    g_tc_ws.cap_e = new_e;
    return true;
}

template <bool kUseCsfFw4>
at::Tensor nvfp4_moe_tc_decode_impl(
        const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
        const at::Tensor& w13, const at::Tensor& w13_sf, const at::Tensor* w13_ov,
        const at::Tensor& g1_alpha, const at::Tensor& a1_gs,
        const at::Tensor& w2, const at::Tensor& w2_sf, const at::Tensor* w2_ov,
        const at::Tensor& g2_alpha, const at::Tensor& a2_gs, bool pdl,
        const c10::optional<at::Tensor>& shared_out,
        const c10::optional<at::Tensor>& shared_gate_w,
        int64_t shared_event_handle) {
    int32_t const T = static_cast<int32_t>(x.size(0));
    int32_t const H = static_cast<int32_t>(x.size(1));
    int32_t const TOPK = static_cast<int32_t>(topk_ids.size(1));
    int32_t const I = static_cast<int32_t>(w2.size(2) * 2);
    int32_t const W13_ROWS = 2 * I;
    int32_t const E = static_cast<int32_t>(w13.size(0));
    int32_t const n_slots = T * TOPK;

    TORCH_CHECK(H >= 128 && (H % 128 == 0), "qf_moe_tc requires H % 128 == 0, got H=", H);
    TORCH_CHECK(I >= 64 && (I % 64 == 0), "qf_moe_tc requires I % 64 == 0, got I=", I);
    TORCH_CHECK(TOPK >= 1 && TOPK <= MAX_TOPK, "qf_moe_tc requires 1 <= top_k <= 32, got ", TOPK);
    TORCH_CHECK(T >= 1 && T <= MAX_T && n_slots <= MAX_ROWS_HARD &&
                x.scalar_type() == at::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.size(0) == T && topk_ids.is_contiguous());
    TORCH_CHECK(topk_w.scalar_type() == at::kFloat && topk_w.is_contiguous());
    TORCH_CHECK(E >= 1 && E <= MAX_EXPERTS &&
                w13.size(1) == W13_ROWS && w13.size(2) == H / 2 &&
                w2.size(1) == H && w2.size(2) == I / 2);
    TORCH_CHECK(g_tc_ws.offsets.defined() && g_tc_ws.offsets.device() == x.device() &&
                g_tc_ws.cap_rows >= n_slots && g_tc_ws.cap_h >= H &&
                g_tc_ws.cap_i >= I && g_tc_ws.cap_e >= E,
                "nvfp4_moe_tc_prealloc() not called with sufficient capacity");

    uint8_t const* w13_ov_ptr = nullptr;
    uint8_t const* w2_ov_ptr = nullptr;
    if constexpr (kUseCsfFw4) {
        int64_t const w13_groups = (static_cast<int64_t>(E) * W13_ROWS * (H / 16)) / 64;
        int64_t const w2_groups = (static_cast<int64_t>(E) * H * (I / 16)) / 64;
        TORCH_CHECK(w13_sf.is_cuda() && w13_sf.device() == x.device() && w13_sf.is_contiguous() &&
                    w13_sf.scalar_type() == at::kInt && w13_sf.numel() == w13_groups * 9,
                    "qf_moe_tc_decode_csf_fw4: invalid w13_fw4_slots");
        TORCH_CHECK(w13_ov != nullptr && w13_ov->is_cuda() && w13_ov->device() == x.device() &&
                    w13_ov->is_contiguous() && w13_ov->scalar_type() == at::kByte,
                    "qf_moe_tc_decode_csf_fw4: invalid w13_overflow_raw");
        TORCH_CHECK(w2_sf.is_cuda() && w2_sf.device() == x.device() && w2_sf.is_contiguous() &&
                    w2_sf.scalar_type() == at::kInt && w2_sf.numel() == w2_groups * 9,
                    "qf_moe_tc_decode_csf_fw4: invalid w2_fw4_slots");
        TORCH_CHECK(w2_ov != nullptr && w2_ov->is_cuda() && w2_ov->device() == x.device() &&
                    w2_ov->is_contiguous() && w2_ov->scalar_type() == at::kByte,
                    "qf_moe_tc_decode_csf_fw4: invalid w2_overflow_raw");
        w13_ov_ptr = w13_ov->data_ptr<uint8_t>();
        w2_ov_ptr = w2_ov->data_ptr<uint8_t>();
    }

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    auto out = at::empty({T, H}, x.options());

    int32_t const a1_stride = (a1_gs.numel() == 1) ? 0 : 1;
    int32_t const a2_stride = (a2_gs.numel() == 1) ? 0 : 1;
    auto td = reinterpret_cast<uint32_t const*>(g_tc_ws.tile_desc.data_ptr<int32_t>());
    auto tn = g_tc_ws.total_ntiles.data_ptr<int32_t>();

    int32_t const q1_blocks = std::min<int32_t>(256, (((H / 16) + 31) / 32) * 32);
    int32_t const comb_blocks = std::min<int32_t>(512, std::max<int32_t>(32, (((H / 8) + 31) / 32) * 32));
    int32_t const max_ntiles = std::min<int32_t>(n_slots, E + (n_slots - 1) / kMaxRows);

    if (E <= 256) {
        launch_pdl(s, dim3(1), dim3(256), pdl, route_meta_o1_tc_kernel<256>,
                   topk_ids.data_ptr<int32_t>(), g_tc_ws.offsets.data_ptr<int32_t>(),
                   g_tc_ws.src2dst.data_ptr<int32_t>(), g_tc_ws.dst_token.data_ptr<int32_t>(),
                   g_tc_ws.dst_expert.data_ptr<int32_t>(),
                   reinterpret_cast<uint32_t*>(g_tc_ws.tile_desc.data_ptr<int32_t>()),
                   tn, n_slots, E, TOPK);
    } else if (E <= 512) {
        launch_pdl(s, dim3(1), dim3(512), pdl, route_meta_o1_tc_kernel<512>,
                   topk_ids.data_ptr<int32_t>(), g_tc_ws.offsets.data_ptr<int32_t>(),
                   g_tc_ws.src2dst.data_ptr<int32_t>(), g_tc_ws.dst_token.data_ptr<int32_t>(),
                   g_tc_ws.dst_expert.data_ptr<int32_t>(),
                   reinterpret_cast<uint32_t*>(g_tc_ws.tile_desc.data_ptr<int32_t>()),
                   tn, n_slots, E, TOPK);
    } else {
        launch_pdl(s, dim3(1), dim3(1024), pdl, route_meta_o1_tc_kernel<1024>,
                   topk_ids.data_ptr<int32_t>(), g_tc_ws.offsets.data_ptr<int32_t>(),
                   g_tc_ws.src2dst.data_ptr<int32_t>(), g_tc_ws.dst_token.data_ptr<int32_t>(),
                   g_tc_ws.dst_expert.data_ptr<int32_t>(),
                   reinterpret_cast<uint32_t*>(g_tc_ws.tile_desc.data_ptr<int32_t>()),
                   tn, n_slots, E, TOPK);
    }

    launch_pdl(s, dim3(n_slots), dim3(q1_blocks), pdl, quant_act1_tc_kernel,
               reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
               g_tc_ws.offsets.data_ptr<int32_t>(), g_tc_ws.dst_token.data_ptr<int32_t>(),
               g_tc_ws.dst_expert.data_ptr<int32_t>(), a1_gs.data_ptr<float>(), a1_stride, E, H,
               g_tc_ws.act1_q.data_ptr<uint8_t>(), g_tc_ws.act1_sf.data_ptr<uint8_t>());

    if (T <= 8 && max_ntiles * (I / 64) <= g_tc_ws.sm_count * 4) {
        launch_pdl(s, dim3(I / 32, max_ntiles), dim3(64), pdl, nvfp4_gemm1_swiglu_quant_tc_2w_le8_kernel<kUseCsfFw4>,
                   g_tc_ws.act1_q.data_ptr<uint8_t>(), w13.data_ptr<uint8_t>(),
                   g_tc_ws.act1_sf.data_ptr<uint8_t>(), reinterpret_cast<uint8_t const*>(w13_sf.data_ptr()), w13_ov_ptr,
                   g_tc_ws.act2_q.data_ptr<uint8_t>(), g_tc_ws.act2_sf.data_ptr<uint8_t>(),
                   td, tn, g1_alpha.data_ptr<float>(), a2_gs.data_ptr<float>(), a2_stride, I, H);
    } else {
        launch_pdl(s, dim3(I / 64, max_ntiles), dim3(128), pdl, nvfp4_gemm1_swiglu_quant_tc_4w_kernel<kUseCsfFw4>,
                   g_tc_ws.act1_q.data_ptr<uint8_t>(), w13.data_ptr<uint8_t>(),
                   g_tc_ws.act1_sf.data_ptr<uint8_t>(), reinterpret_cast<uint8_t const*>(w13_sf.data_ptr()), w13_ov_ptr,
                   g_tc_ws.act2_q.data_ptr<uint8_t>(), g_tc_ws.act2_sf.data_ptr<uint8_t>(),
                   td, tn, g1_alpha.data_ptr<float>(), a2_gs.data_ptr<float>(), a2_stride, I, H);
    }

    int32_t const m_tiles_per_n = H / 128;
    int32_t const max_g2_tiles = max_ntiles * m_tiles_per_n;
    if (T <= 8 && max_g2_tiles <= g_tc_ws.sm_count * 6) {
        dim3 const g2_4w_grid(H / 64, max_ntiles);
        if (I <= 512 && (I & 64) == 0) {
            launch_pdl(s, g2_4w_grid, dim3(128), pdl, nvfp4_gemm_tc_4w_le8_kernel<2, 6, kUseCsfFw4>,
                       g_tc_ws.act2_q.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(),
                       g_tc_ws.act2_sf.data_ptr<uint8_t>(), reinterpret_cast<uint8_t const*>(w2_sf.data_ptr()), w2_ov_ptr,
                       reinterpret_cast<__nv_bfloat16*>(g_tc_ws.down_out.data_ptr()),
                       td, tn, g2_alpha.data_ptr<float>(), H, I);
        } else {
            launch_pdl(s, g2_4w_grid, dim3(128), pdl, nvfp4_gemm_tc_4w_le8_kernel<3, 4, kUseCsfFw4>,
                       g_tc_ws.act2_q.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(),
                       g_tc_ws.act2_sf.data_ptr<uint8_t>(), reinterpret_cast<uint8_t const*>(w2_sf.data_ptr()), w2_ov_ptr,
                       reinterpret_cast<__nv_bfloat16*>(g_tc_ws.down_out.data_ptr()),
                       td, tn, g2_alpha.data_ptr<float>(), H, I);
        }
    } else {
        dim3 const g2_grid(std::min<int32_t>(max_g2_tiles, g_tc_ws.sm_count * 8));
        if (I <= 512 && (I & 64) == 0) {
            launch_pdl(s, g2_grid, dim3(256), pdl, nvfp4_gemm_tc_8w_kernel<2, 3, kUseCsfFw4>,
                       g_tc_ws.act2_q.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(),
                       g_tc_ws.act2_sf.data_ptr<uint8_t>(), reinterpret_cast<uint8_t const*>(w2_sf.data_ptr()), w2_ov_ptr,
                       reinterpret_cast<__nv_bfloat16*>(g_tc_ws.down_out.data_ptr()),
                       td, tn, g2_alpha.data_ptr<float>(), H, I);
        } else {
            launch_pdl(s, g2_grid, dim3(256), pdl, nvfp4_gemm_tc_8w_kernel<3, 2, kUseCsfFw4>,
                       g_tc_ws.act2_q.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(),
                       g_tc_ws.act2_sf.data_ptr<uint8_t>(), reinterpret_cast<uint8_t const*>(w2_sf.data_ptr()), w2_ov_ptr,
                       reinterpret_cast<__nv_bfloat16*>(g_tc_ws.down_out.data_ptr()),
                       td, tn, g2_alpha.data_ptr<float>(), H, I);
        }
    }

    __nv_bfloat16 const* shared_x_ptr = nullptr;
    __nv_bfloat16 const* shared_gw_ptr = nullptr;
    __nv_bfloat16 const* shared_out_ptr = nullptr;
    if (shared_out.has_value() && shared_gate_w.has_value()) {
        auto const& so = shared_out.value();
        auto const& sgw = shared_gate_w.value();
        TORCH_CHECK(so.scalar_type() == at::kBFloat16 && so.is_contiguous() &&
                    so.dim() == 2 && so.size(0) == T && so.size(1) == H &&
                    so.device() == x.device(),
                    "shared_out must be contiguous BF16 [T, H] on x.device");
        TORCH_CHECK(sgw.scalar_type() == at::kBFloat16 && sgw.is_contiguous() &&
                    sgw.numel() == H && sgw.device() == x.device(),
                    "shared_gate_w must be contiguous BF16 [H] on x.device");
        shared_x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
        shared_gw_ptr = reinterpret_cast<__nv_bfloat16 const*>(sgw.data_ptr());
        shared_out_ptr = reinterpret_cast<__nv_bfloat16 const*>(so.data_ptr());
        if (shared_event_handle != 0) {
            cudaStreamWaitEvent(s, reinterpret_cast<cudaEvent_t>(shared_event_handle), 0);
        }
    }

    launch_pdl(s, dim3(T), dim3(comb_blocks), pdl, combine_topk_tc_kernel,
               reinterpret_cast<__nv_bfloat16 const*>(g_tc_ws.down_out.data_ptr()),
               g_tc_ws.src2dst.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               shared_x_ptr, shared_gw_ptr, shared_out_ptr,
               T, H, TOPK, n_slots);

    return out;
}

}  // namespace

bool nvfp4_moe_tc_prealloc(
        const at::Tensor& like, int64_t max_h, int64_t max_i, int64_t max_topk, int64_t max_e) {
    TORCH_CHECK(max_h >= 128 && (max_h % 128 == 0), "max_h must be a positive multiple of 128");
    TORCH_CHECK(max_i >= 64 && (max_i % 64 == 0), "max_i must be a positive multiple of 64");
    TORCH_CHECK(max_topk >= 1 && max_topk <= MAX_TOPK, "max_topk must be in [1, 32]");
    TORCH_CHECK(max_e >= 1 && max_e <= MAX_EXPERTS, "max_e must be in [1, 1024]");
    return ensure_tc_ws(like, static_cast<int32_t>(max_h), static_cast<int32_t>(max_i),
                        static_cast<int32_t>(max_topk), static_cast<int32_t>(max_e));
}

at::Tensor nvfp4_moe_tc_decode(
        const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
        const at::Tensor& w13, const at::Tensor& w13_sf, const at::Tensor& g1_alpha,
        const at::Tensor& a1_gs, const at::Tensor& w2, const at::Tensor& w2_sf,
        const at::Tensor& g2_alpha, const at::Tensor& a2_gs, bool pdl,
        const c10::optional<at::Tensor>& shared_out,
        const c10::optional<at::Tensor>& shared_gate_w,
        int64_t shared_event_handle) {
    return nvfp4_moe_tc_decode_impl<false>(
        x, topk_ids, topk_w,
        w13, w13_sf, nullptr, g1_alpha, a1_gs,
        w2, w2_sf, nullptr, g2_alpha, a2_gs,
        pdl, shared_out, shared_gate_w, shared_event_handle);
}

at::Tensor qf_moe_tc_decode_csf_fw4(
        const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
        const at::Tensor& w13, const at::Tensor& w13_fw4_slots, const at::Tensor& w13_overflow_raw,
        const at::Tensor& g1_alpha, const at::Tensor& a1_gs,
        const at::Tensor& w2, const at::Tensor& w2_fw4_slots, const at::Tensor& w2_overflow_raw,
        const at::Tensor& g2_alpha, const at::Tensor& a2_gs, bool pdl,
        const c10::optional<at::Tensor>& shared_out,
        const c10::optional<at::Tensor>& shared_gate_w,
        int64_t shared_event_handle) {
    return nvfp4_moe_tc_decode_impl<true>(
        x, topk_ids, topk_w,
        w13, w13_fw4_slots, &w13_overflow_raw, g1_alpha, a1_gs,
        w2, w2_fw4_slots, &w2_overflow_raw, g2_alpha, a2_gs,
        pdl, shared_out, shared_gate_w, shared_event_handle);
}
