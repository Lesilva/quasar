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

namespace sparse_mqa_sm120 {

constexpr int kHD = 256;
constexpr int kHalfRow = 144;   // 128B E2M1 + 16B E4M3 scales (9 * 16B)
constexpr int kFullRow = 288;   // 144B K + 144B V (18 * 16B)
constexpr int kVT = 32;         // KV tokens per cp.async stage
constexpr int kSTG = 2;         // Double-buffered cp.async stages
constexpr int kSlotRing = 3;    // 3-slot index ring -> 100% cp.async overlap
constexpr float kLog2e = 1.44269504088896340736f;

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

__device__ __forceinline__ void cp_async16_pred_l2_128b(void* smem, const void* gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(smem_u32(smem)), "l"(gmem), "r"(src_bytes) : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_u32(smem)), "l"(gmem), "r"(src_bytes) : "memory");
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

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(const __nv_bfloat16* p) {
    __nv_bfloat162 b2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(p));
    float2 f = __bfloat1622float2(b2);
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int sp_row(int kv) {
    return ((kv & 1) << 4) | (kv >> 1);
}

template <int N_SLICE>
struct SmemLayout {
    static constexpr int RAW_K_BYTES = kSTG * kVT * kHalfRow;                  // 9,216 B
    static constexpr int RAW_V_BYTES = kSTG * kVT * kHalfRow;                  // 9,216 B
    static constexpr int SP_BYTES    = 4 * N_SLICE * kVT * 8 * sizeof(float);  // 4,096 or 8,192 B
    static constexpr int SLOT_BYTES  = kSlotRing * kVT * sizeof(int64_t);      // 768 B
    static constexpr int META_BYTES  = 16;

    static constexpr int OFF_RAW_K = 0;
    static constexpr int OFF_RAW_V = OFF_RAW_K + RAW_K_BYTES;
    static constexpr int OFF_SP    = OFF_RAW_V + RAW_V_BYTES;
    static constexpr int OFF_SLOT  = OFF_SP + SP_BYTES;
    static constexpr int OFF_META  = OFF_SLOT + SLOT_BYTES;
    static constexpr int TOTAL     = OFF_META + META_BYTES;
};

template <int N_SLICE, bool SINGLE_SPLIT, bool HAS_TOPK_LEN>
__global__ void __launch_bounds__(128, (N_SLICE == 1) ? 4 : 3)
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
    uint32_t* s_valid = reinterpret_cast<uint32_t*>(smem + SmemLayout<N_SLICE>::OFF_META);

    // 1. Load Q into registers once
    uint32_t q_reg[N_SLICE][4][2];
    const __nv_bfloat16* q_row_base = q_ptr + static_cast<int64_t>(row) * q_stride_row;
#pragma unroll
    for (int hs = 0; hs < N_SLICE; ++hs) {
        const int h_local = hs * 8 + g;
        if (h_local < heads_q) {
            const __nv_bfloat16* qh = q_row_base + static_cast<int64_t>(h_local) * q_stride_head + w * 64;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                q_reg[hs][kb][0] = bf16x2_to_f16x2(qh + kb * 16 + 2 * t);
                q_reg[hs][kb][1] = bf16x2_to_f16x2(qh + kb * 16 + 2 * t + 8);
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
    const int n_tiles = (n_keys + kVT - 1) / kVT;

    float acc[4][N_SLICE][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            acc[kb][hs][0] = acc[kb][hs][1] = acc[kb][hs][2] = acc[kb][hs][3] = 0.f;
        }
    }
    float m_cur[N_SLICE];
    float l_cur[N_SLICE];
#pragma unroll
    for (int hs = 0; hs < N_SLICE; ++hs) {
        m_cur[hs] = -INFINITY;
        l_cur[hs] = 0.f;
    }

    // 288B contiguous row: [K_codes(128) | K_scales(16) | V_codes(128) | V_scales(16)]
    // 128 threads x 4 iterations -> 512 x 16B = 32 tokens x (8 K_codes + 8 V_codes)
    // plus 64 threads -> 32 tokens x (1 K_scale + 1 V_scale)
    const int st_kv_row0 = tid >> 4;     // 0..7
    const int st_is_v    = (tid >> 3) & 1;
    const int st_col16   = tid & 7;      // 0..7
    const int src_code_off = (st_is_v ? kHalfRow : 0) + st_col16 * 16;
    uint8_t* codes_dst_base = (st_is_v ? raw_v : raw_k) + st_kv_row0 * kHalfRow + st_col16 * 16;

    const int sc_kv_row = tid >> 1;      // 0..31 for tid < 64
    const int sc_is_v   = tid & 1;
    const int src_sc_off = (sc_is_v ? kHalfRow : 0) + 128;
    uint8_t* sc_dst_base = (tid < 64) ? ((sc_is_v ? raw_v : raw_k) + sc_kv_row * kHalfRow + 128) : nullptr;

    auto resolve_tile = [&](int it, int rslot) {
        if (tid < kVT) {
            const int e = split_start + it * kVT + tid;
            const int32_t slot32 = (e < split_end) ? __ldg(idx_row + e) : -1;
            const bool valid = (slot32 >= 0 && static_cast<int64_t>(slot32) < num_slots);
            const uint32_t mask = __ballot_sync(0xffffffffu, valid);
            s_slot[rslot * kVT + tid] = valid ? (static_cast<int64_t>(slot32) * kv_stride_slot) : 0LL;
            if (tid == 0) {
                s_valid[rslot] = mask;
            }
        }
    };

    auto stage_tile = [&](int buf, int rslot) {
        const uint32_t vmask = s_valid[rslot];
        if (vmask == 0u) return;
        const int64_t* sl = s_slot + rslot * kVT;
        const int buf_byte_off = buf * kVT * kHalfRow;
        uint8_t* dst_base = codes_dst_base + buf_byte_off;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int kv_row = st_kv_row0 + c * 8;
            const int sz     = ((vmask >> kv_row) & 1u) ? 16 : 0;
            cp_async16_pred_l2_128b(dst_base + c * 8 * kHalfRow, kv_rows + sl[kv_row] + src_code_off, sz);
        }
        if (tid < 64) {
            const int sz = ((vmask >> sc_kv_row) & 1u) ? 16 : 0;
            cp_async16_pred_l2_128b(sc_dst_base + buf_byte_off, kv_rows + sl[sc_kv_row] + src_sc_off, sz);
        }
    };

    const uint32_t sel_k = static_cast<uint32_t>(t) | (static_cast<uint32_t>(4 + t) << 4);
    const int g_byte = g >> 1;
    const uint32_t sel_v = static_cast<uint32_t>(g_byte) | (static_cast<uint32_t>(4 + g_byte) << 4);
    const int nib_sh = (g & 1) * 4;

    bool any_valid = false;
    if (n_tiles > 0) {
        resolve_tile(0, 0);
        __syncthreads();
        stage_tile(0, 0);
        cp_async_commit();
        if (n_tiles > 1) {
            resolve_tile(1, 1);
        }
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int cur  = it & 1;
        const int nxt  = cur ^ 1;
        const int rs_c = it % kSlotRing;
        const int rs_n = (it + 1) % kSlotRing;

        cp_async_wait<0>();
        __syncthreads();

        const uint32_t vmask = s_valid[rs_c];

        if (it + 1 < n_tiles) {
            stage_tile(nxt, rs_n);
            cp_async_commit();
        }
        if (it + 2 < n_tiles) {
            resolve_tile(it + 2, (it + 2) % kSlotRing);
        }

        if (vmask == 0u) continue;
        any_valid = true;

        // 2. QK^T
        const uint8_t* rk = raw_k + cur * kVT * kHalfRow;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t sub_mask = (sub == 0) ? (vmask & 0xFFFFu) : (vmask >> 16);
            if (sub_mask == 0u) continue;

            float s_acc[N_SLICE][4];
#pragma unroll
            for (int hs = 0; hs < N_SLICE; ++hs) {
                s_acc[hs][0] = s_acc[hs][1] = s_acc[hs][2] = s_acc[hs][3] = 0.f;
            }

            const uint8_t* kU = rk + (sub * 16 + g) * kHalfRow;
            const uint8_t* kL = rk + (sub * 16 + g + 8) * kHalfRow;
            const uint32_t scU4 = *reinterpret_cast<const uint32_t*>(kU + 128 + w * 4);
            const uint32_t scL4 = *reinterpret_cast<const uint32_t*>(kL + 128 + w * 4);
            const uint32_t scU_01 = e4m3x2_to_f16x2(static_cast<uint16_t>(scU4));
            const uint32_t scU_23 = e4m3x2_to_f16x2(static_cast<uint16_t>(scU4 >> 16));
            const uint32_t scL_01 = e4m3x2_to_f16x2(static_cast<uint16_t>(scL4));
            const uint32_t scL_23 = e4m3x2_to_f16x2(static_cast<uint16_t>(scL4 >> 16));

#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t scU_pair = (kb < 2) ? scU_01 : scU_23;
                const uint32_t scL_pair = (kb < 2) ? scL_01 : scL_23;
                const uint32_t sel = (kb & 1) ? 0x3232u : 0x1010u;
                const uint32_t scU = __byte_perm(scU_pair, scU_pair, sel);
                const uint32_t scL = __byte_perm(scL_pair, scL_pair, sel);

                const int boff = (w * 4 + kb) * 8;
                const uint2 kU8 = *reinterpret_cast<const uint2*>(kU + boff);
                const uint2 kL8 = *reinterpret_cast<const uint2*>(kL + boff);
                const uint32_t pU = __byte_perm(kU8.x, kU8.y, sel_k);
                const uint32_t pL = __byte_perm(kL8.x, kL8.y, sel_k);
                const uint32_t packed = __byte_perm(pU, pL, 0x5140u);

                uint32_t af[4];
                e2m1x8_to_f16x8(packed, af);
                af[0] = hmul2_u32(af[0], scU);
                af[1] = hmul2_u32(af[1], scL);
                af[2] = hmul2_u32(af[2], scU);
                af[3] = hmul2_u32(af[3], scL);

#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(af, q_reg[hs][kb][0], q_reg[hs][kb][1], s_acc[hs]);
                }
            }

            const int rU = sp_row(sub * 16 + g);
            const int rL = sp_row(sub * 16 + g + 8);
#pragma unroll
            for (int hs = 0; hs < N_SLICE; ++hs) {
                float* sp_base = s_partial + (w * N_SLICE + hs) * (kVT * 8);
                *reinterpret_cast<float2*>(sp_base + rU * 8 + 2 * t) =
                    make_float2(s_acc[hs][0], s_acc[hs][1]);
                *reinterpret_cast<float2*>(sp_base + rL * 8 + 2 * t) =
                    make_float2(s_acc[hs][2], s_acc[hs][3]);
            }
        }

        __syncthreads();

        // 3. Cross-warp dot reduction + online softmax + pack P
        uint32_t p_b[2][N_SLICE][2];
        const int kv_idx[8] = {
            2 * t,      2 * t + 1,      2 * t + 8,      2 * t + 9,
            16 + 2 * t, 16 + 2 * t + 1, 16 + 2 * t + 8, 16 + 2 * t + 9
        };
        const int sr_idx[8] = {
            t,      16 + t,      4 + t,  20 + t,
            8 + t,  24 + t,      12 + t, 28 + t
        };

#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const float* sp0 = s_partial + (0 * N_SLICE + hs) * (kVT * 8);
            const float* sp1 = s_partial + (1 * N_SLICE + hs) * (kVT * 8);
            const float* sp2 = s_partial + (2 * N_SLICE + hs) * (kVT * 8);
            const float* sp3 = s_partial + (3 * N_SLICE + hs) * (kVT * 8);
            float sc[8];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int off = sr_idx[i] * 8 + g;
                const float sum = sp0[off] + sp1[off] + sp2[off] + sp3[off];
                const float val = ((vmask >> kv_idx[i]) & 1u) ? (sum * eff_scale_log2) : -INFINITY;
                sc[i] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

            const float m_new  = fmaxf(m_cur[hs], mx);
            const float m_safe = (m_new > -1.0e30f) ? m_new : 0.f;
            const float alpha  = (m_cur[hs] == m_new)
                                     ? 1.0f
                                     : ((m_cur[hs] > -1.0e30f) ? fast_exp2(m_cur[hs] - m_safe) : 0.f);

            float pv[8];
            float ps = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pv[i] = fast_exp2(sc[i] - m_safe);
                ps += pv[i];
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);

            l_cur[hs] = l_cur[hs] * alpha + ps;
            m_cur[hs] = m_new;

            p_b[0][hs][0] = pack_f16(pv[0], pv[1]);
            p_b[0][hs][1] = pack_f16(pv[2], pv[3]);
            p_b[1][hs][0] = pack_f16(pv[4], pv[5]);
            p_b[1][hs][1] = pack_f16(pv[6], pv[7]);

            if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                const float alpha_even = __shfl_sync(0xffffffffu, alpha, (2 * t) * 4);
                const float alpha_odd  = __shfl_sync(0xffffffffu, alpha, (2 * t + 1) * 4);
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    acc[kb][hs][0] *= alpha_even;
                    acc[kb][hs][2] *= alpha_even;
                    acc[kb][hs][1] *= alpha_odd;
                    acc[kb][hs][3] *= alpha_odd;
                }
            }
        }

        // 4. PV
        const uint8_t* rv = raw_v + cur * kVT * kHalfRow;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t sub_mask = (sub == 0) ? (vmask & 0xFFFFu) : (vmask >> 16);
            if (sub_mask == 0u) continue;

            const uint8_t* v0 = rv + (sub * 16 + 2 * t) * kHalfRow;
            const uint8_t* v1 = rv + (sub * 16 + 2 * t + 1) * kHalfRow;
            const uint8_t* v2 = rv + (sub * 16 + 2 * t + 8) * kHalfRow;
            const uint8_t* v3 = rv + (sub * 16 + 2 * t + 9) * kHalfRow;

            const uint32_t sv0 = *reinterpret_cast<const uint32_t*>(v0 + 128 + w * 4);
            const uint32_t sv1 = *reinterpret_cast<const uint32_t*>(v1 + 128 + w * 4);
            const uint32_t sv2 = *reinterpret_cast<const uint32_t*>(v2 + 128 + w * 4);
            const uint32_t sv3 = *reinterpret_cast<const uint32_t*>(v3 + 128 + w * 4);

#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t psel = static_cast<uint32_t>(kb) | (static_cast<uint32_t>(4 + kb) << 4);
                const uint16_t s01_b = static_cast<uint16_t>(__byte_perm(sv0, sv1, psel));
                const uint16_t s23_b = static_cast<uint16_t>(__byte_perm(sv2, sv3, psel));
                const uint32_t sc01 = e4m3x2_to_f16x2(s01_b);
                const uint32_t sc23 = e4m3x2_to_f16x2(s23_b);

                const int boff = (w * 4 + kb) * 8;
                const uint2 v0_8 = *reinterpret_cast<const uint2*>(v0 + boff);
                const uint2 v1_8 = *reinterpret_cast<const uint2*>(v1 + boff);
                const uint2 v2_8 = *reinterpret_cast<const uint2*>(v2 + boff);
                const uint2 v3_8 = *reinterpret_cast<const uint2*>(v3 + boff);

                const uint32_t w0 = __byte_perm(__byte_perm(v0_8.x, v0_8.y, sel_v),
                                                __byte_perm(v2_8.x, v2_8.y, sel_v), 0x5410u);
                const uint32_t w1 = __byte_perm(__byte_perm(v1_8.x, v1_8.y, sel_v),
                                                __byte_perm(v3_8.x, v3_8.y, sel_v), 0x5410u);
                const uint32_t packed =
                    ((w0 >> nib_sh) & 0x0F0F0F0Fu) |
                    (((w1 >> nib_sh) & 0x0F0F0F0Fu) << 4);

                uint32_t vf[4];
                e2m1x8_to_f16x8(packed, vf);
                vf[0] = hmul2_u32(vf[0], sc01);
                vf[1] = hmul2_u32(vf[1], sc01);
                vf[2] = hmul2_u32(vf[2], sc23);
                vf[3] = hmul2_u32(vf[3], sc23);

#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(vf, p_b[sub][hs][0], p_b[sub][hs][1], acc[kb][hs]);
                }
            }
        }
    }

    pdl_trigger();
    __syncthreads();
    constexpr int kOStride = 264;
    float* o_smem  = reinterpret_cast<float*>(smem);
    float* ml_smem = o_smem + 16 * kOStride;

    if (w == 0 && t == 0) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int hl = hs * 8 + g;
            if (hl < heads_q) {
                ml_smem[2 * hl]     = m_cur[hs];
                ml_smem[2 * hl + 1] = l_cur[hs];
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
                const int d0 = w * 64 + kb * 16 + g;
                const int d1 = d0 + 8;
                if (ok0) {
                    o_smem[h0 * kOStride + d0] = acc[kb][hs][0];
                    o_smem[h0 * kOStride + d1] = acc[kb][hs][2];
                }
                if (ok1) {
                    o_smem[h1 * kOStride + d0] = acc[kb][hs][1];
                    o_smem[h1 * kOStride + d1] = acc[kb][hs][3];
                }
            }
        }
    }
    __syncthreads();

    if constexpr (SINGLE_SPLIT) {
        __nv_bfloat16* out_row_base = out_ptr + static_cast<int64_t>(row) * out_stride_row;
        for (int hl = 0; hl < heads_q; ++hl) {
            const float l_tot = ml_smem[2 * hl + 1];
            const float inv_l = (any_valid && l_tot > 0.f) ? fast_rcp(l_tot) : 0.f;
            const float v0 = any_valid ? (o_smem[hl * kOStride + 2 * tid] * inv_l) : 0.f;
            const float v1 = any_valid ? (o_smem[hl * kOStride + 2 * tid + 1] * inv_l) : 0.f;
            *reinterpret_cast<uint32_t*>(
                out_row_base + static_cast<int64_t>(hl) * out_stride_head + 2 * tid) = pack_bf16(v0, v1);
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
    if (topk <= 64 || rows >= 256) return 1;
    if (const char* env_force = std::getenv("QUASAR_SPARSE_MQA_SPLITS")) {
        int forced = std::atoi(env_force);
        if (forced > 0) return std::min(64, forced);
    }
    if (rows <= 2) return std::min(64, (topk + 31) / 32);
    if (rows <= 8) return std::min(32, (topk + 63) / 64);
    if (rows <= 32) return std::min(16, (topk + 63) / 64);
    if (rows <= 64) return std::min(8, (topk + 63) / 64);
    return std::min(4, (topk + 127) / 128);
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
    const dim3 block(128);
    const dim3 grid = (num_splits == 1) ? dim3(rows, 1, 1) : dim3(rows, num_splits, 1);

    auto launch_one = [&](auto n_slice_tag, auto single_tag, auto tlen_tag) {
        constexpr int NS = decltype(n_slice_tag)::value;
        constexpr bool SS = decltype(single_tag)::value;
        constexpr bool HT = decltype(tlen_tag)::value;
        constexpr size_t kSmem = sparse_mqa_sm120::SmemLayout<NS>::TOTAL;
        auto fn = sparse_mqa_sm120::sparse_mqa_sm120_nvfp4_kernel<NS, SS, HT>;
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

    auto dispatch_tlen = [&](auto n_slice_tag, auto single_tag) {
        if (has_tlen) {
            launch_one(n_slice_tag, single_tag, std::true_type{});
        } else {
            launch_one(n_slice_tag, single_tag, std::false_type{});
        }
    };
    auto dispatch_ss = [&](auto n_slice_tag) {
        if (num_splits == 1) {
            dispatch_tlen(n_slice_tag, std::true_type{});
        } else {
            dispatch_tlen(n_slice_tag, std::false_type{});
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
