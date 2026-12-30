// SPDX-License-Identifier: Apache-2.0
// Quasar: SM120/SM121 AOT CUDA Bit-Exact Lossless BF12 + CSR Tensor-Core GEMV (M = 1..64).
//
// Targets large-vocab BF16 lm_head projections (e.g. NemoChonk-Nano-95B 262144x4096,
// Agent-Venus-125B 248320x2560, Qwen4-35B 248320x2048):
//   - Compresses 16-bit BF16 weights to 12 bits/elem dense (1-bit sign + 7-bit mantissa +
//     4-bit exponent LUT code, with code 15 = +0.0 / CSR outlier slot) plus a compact CSR
//     table for the rare (<0.5%) weights whose exponents fall outside the top-15 LUT.
//   - 0-ULP bit-exact lossless BF16 weight reconstruction in registers (every BF16 pattern
//     preserved bit-for-bit, including +0.0, -0.0, subnormals, normals, Inf, and NaN).
//   - Streams packed 16x128 tiles (3,072 B) with 256-bit SM120
//     `ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32` (3 warp loads = 3,072 B/tile),
//     keeping activations resident in L1/L2.
//   - Register-level 10-instruction BF12x4 -> BF16x4 unpack via `prmt.b32` + `lop3.b32(0xCA)`
//     feeding `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core accumulation.
//   - Strided FP32 CSR outlier dot-product accumulation + bank-conflict-free 1-stage / 2-stage
//     SoA SMEM warp reduction (single-launch, zero atomics, 100% CUDA-Graph-safe, SM120 PDL).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace bf12_csr_gemv {

using bf16 = __nv_bfloat16;

constexpr int kTileN = 16;
constexpr int kChunkK = 128;
constexpr int kChunkBytes = 3072;
constexpr int kMaxK = 65535;
constexpr int kMaxRows = 64;
constexpr int kRowPtrSmemSlots = 17;  // kTileN + 1

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 zero_u32x8() {
    u32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = 0u;
    return r;
}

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

// 256-bit SM120 streaming weight load (L1 bypass + L2 evict-first) with 128-bit fallback.
__device__ __forceinline__ u32x8 load_u32x8_evict_first(void const* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDA_VERSION >= 12090
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ld.global.nc.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
        "ld.global.nc.L1::evict_first.v4.u32 {%4, %5, %6, %7}, [%8+16];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
#else
    uint4 const a = *reinterpret_cast<uint4 const*>(ptr);
    uint4 const b = *(reinterpret_cast<uint4 const*>(ptr) + 1);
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

__device__ __forceinline__ uint4 load_u32x4_nc(void const* ptr) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ int32_t load_i32_nc(int32_t const* ptr) {
    int32_t r;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(ptr) : "memory");
    return r;
}

__device__ __forceinline__ uint32_t load_u32_nc(uint32_t const* ptr) {
    uint32_t r;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(ptr) : "memory");
    return r;
}

__device__ __forceinline__ float load_bf16_as_f32_nc(bf16 const* ptr) {
    uint16_t h;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(h) : "l"(ptr) : "memory");
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float u32_high_bf16_to_f32(uint32_t entry) {
    return __uint_as_float(entry & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t lop3_ca(uint32_t mask, uint32_t hi, uint32_t lo) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(d) : "r"(mask), "r"(hi), "r"(lo));
    return d;
}

// Bit-exact register-level unpack of 4 BF12 weights into 2 packed BF16x2 words.
//   sm4  : 4 bytes, byte i = (sign_i << 7) | mant_i
//   nib4 : low 16 bits hold 4x 4-bit exponent LUT codes (code 15 -> exp_lut[15] == 0, sm == 0 -> +0.0)
//   lut0..lut3 : 16-byte exponent LUT packed little-endian into 4 uint32 registers.
__device__ __forceinline__ void decode_bf12x4_lut(
        uint32_t sm4,
        uint32_t nib4,
        uint32_t lut0,
        uint32_t lut1,
        uint32_t lut2,
        uint32_t lut3,
        uint32_t& bf01,
        uint32_t& bf23) {
    uint32_t const sel3 = nib4 & 0x7777u;
    uint32_t const lo4 = prmt_b32(lut0, lut1, sel3);
    uint32_t const hi4 = prmt_b32(lut2, lut3, sel3);
    uint32_t const b3 = (nib4 >> 3) & 0x1111u;
    uint32_t const mask4 = prmt_b32(0x0000FF00u, 0u, b3);
    uint32_t const e4 = lop3_ca(mask4, hi4, lo4);

    uint32_t const sm_m = sm4 & 0x7F7F7F7Fu;
    uint32_t const sm_s = sm4 & 0x80808080u;
    uint32_t const bf01_sm = prmt_b32(sm_m, sm_s, 0x5140u);
    uint32_t const bf23_sm = prmt_b32(sm_m, sm_s, 0x7362u);
    uint32_t const e01 = prmt_b32(e4, 0u, 0x4140u) << 7;
    uint32_t const e23 = prmt_b32(e4, 0u, 0x4342u) << 7;
    bf01 = bf01_sm | e01;
    bf23 = bf23_sm | e23;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
        float (&acc)[4],
        uint32_t a0,
        uint32_t a1,
        uint32_t a2,
        uint32_t a3,
        uint32_t b0,
        uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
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

template <bool OUT_FP32>
__device__ __forceinline__ void store_elem(void* __restrict__ out, int64_t idx, float val) {
    if constexpr (OUT_FP32) {
        reinterpret_cast<float*>(out)[idx] = val;
    } else {
        reinterpret_cast<bf16*>(out)[idx] = __float2bfloat16_rn(val);
    }
}

constexpr int stage1_groups_for(int warps_per_n) {
    if (warps_per_n <= 4) return 1;
    if (warps_per_n == 8) return 4;
    if (warps_per_n == 16) return 4;
    if (warps_per_n == 24) return 6;
    return 4;
}

template <typename KernelFn, typename... Args>
inline void launch_pdl(
        cudaStream_t stream, dim3 grid, dim3 block, bool use_pdl, KernelFn fn, Args... args) {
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

// ============================================================================
// BIT-EXACT LOSSLESS BF12 + CSR TENSOR-CORE GEMV KERNEL
// ============================================================================
//
// Packed dense tile layout (16 output rows x 128 K-elements = 3,072 bytes):
//   [0,    1024): sm_lo  (rows 0..7,  8 groups x 4 quads x 32 B)
//   [1024, 2048): sm_hi  (rows 8..15, 8 groups x 4 quads x 32 B)
//   [2048, 3072): exp_lh (8 groups x 4 quads x (16 B lo nibbles | 16 B hi nibbles))
//
// Each lane l = group*4 + quad reads 32B from each plane (3x 256-bit v8.b32 loads/warp),
// unpacks 4 groups of 8 elements per half into BF16x2 pairs, and runs 8x m16n8k16 BF16 MMAs
// per M-tile of 8 rows, accumulating into FP32. CSR outliers are accumulated in FP32 and
// folded across WARPS_PER_N warps via bank-conflict-free SoA SMEM reduction.
template <int MAX_M_TILES, int WARPS_PER_N, int N_GROUPS, int SMEM_M_TILES, bool OUT_FP32>
__global__ void __launch_bounds__(WARPS_PER_N * N_GROUPS * 32) bf12_csr_gemv_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ packed_dense,
        int32_t const* __restrict__ csr_row_ptr,
        uint32_t const* __restrict__ csr_col_val,
        void* __restrict__ out,
        int rows,
        int n,
        int k,
        int chunks,
        int csr_nnz,
        int64_t x_stride,
        int64_t out_stride,
        uint32_t lut0,
        uint32_t lut1,
        uint32_t lut2,
        uint32_t lut3,
        bool pdl) {
    constexpr int kStage1Groups = stage1_groups_for(WARPS_PER_N);
    constexpr int kNumPasses = (MAX_M_TILES + SMEM_M_TILES - 1) / SMEM_M_TILES;
    constexpr int kLmStride = WARPS_PER_N * 128;
    constexpr int kNgStride = SMEM_M_TILES * kLmStride;
    constexpr int kPartialsSize = (WARPS_PER_N > 1) ? (N_GROUPS * kNgStride) : 1;
    constexpr int kRowPtrSize = (kStage1Groups > 1) ? (N_GROUPS * kRowPtrSmemSlots) : 1;
    static_assert(kPartialsSize * sizeof(float) + kRowPtrSize * sizeof(int32_t) <= 49152,
                  "bf12_csr_gemv_kernel: static SMEM exceeds 48 KB limit");

    __shared__ alignas(16) float s_partials[kPartialsSize];
    __shared__ alignas(16) int32_t s_row_ptrs[kRowPtrSize];

    int const tid = static_cast<int>(threadIdx.x);
    int const warp_global = tid >> 5;
    int const lane = tid & 31;
    int const group = lane >> 2;  // 0..7
    int const quad = lane & 3;    // 0..3

    int const ng = (N_GROUPS == 1) ? 0 : (warp_global / WARPS_PER_N);
    int const warp = (N_GROUPS == 1) ? warp_global : (warp_global % WARPS_PER_N);

    int const num_n_tiles = n / kTileN;
    int const n_tile_raw = static_cast<int>(blockIdx.x) * N_GROUPS + ng;
    bool const valid_tile = (n_tile_raw < num_n_tiles);
    int const n_tile = valid_tile ? n_tile_raw : (num_n_tiles - 1);
    int const first = n_tile * kTileN;

    uint8_t const* const w_base =
        packed_dense + static_cast<int64_t>(n_tile) * static_cast<int64_t>(chunks) * kChunkBytes +
        lane * 32;

    // Strict SM120 PDL pre-wait prefetch: ONLY static packed_dense chunk 0 + csr_row_ptr!
    u32x8 sm_lo = zero_u32x8();
    u32x8 sm_hi = zero_u32x8();
    u32x8 exp_lh = zero_u32x8();
    if (warp < chunks) {
        uint8_t const* const c0 = w_base + static_cast<int64_t>(warp) * kChunkBytes;
        sm_lo = load_u32x8_evict_first(c0);
        sm_hi = load_u32x8_evict_first(c0 + 1024);
        exp_lh = load_u32x8_evict_first(c0 + 2048);
    }

    if constexpr (kStage1Groups > 1) {
        if (warp == 0 && lane < kRowPtrSmemSlots && valid_tile && csr_nnz > 0) {
            int32_t const rp = load_i32_nc(csr_row_ptr + first + lane);
            s_row_ptrs[ng * kRowPtrSmemSlots + lane] =
                (rp < 0) ? 0 : ((rp > csr_nnz) ? csr_nnz : rp);
        }
    }

    pdl_wait(pdl);

    float acc[MAX_M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < MAX_M_TILES; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

#pragma unroll 1
    for (int chunk = warp; chunk < chunks; chunk += WARPS_PER_N) {
        int64_t const k_chunk = static_cast<int64_t>(chunk) * kChunkK + quad * 32;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t const el = exp_lh.v[j];
            uint32_t const eh = exp_lh.v[j + 4];
            uint32_t al0, al1, al2, al3;
            uint32_t ah0, ah1, ah2, ah3;
            decode_bf12x4_lut(sm_lo.v[2 * j], el & 0xFFFFu, lut0, lut1, lut2, lut3, al0, al1);
            decode_bf12x4_lut(sm_lo.v[2 * j + 1], el >> 16, lut0, lut1, lut2, lut3, al2, al3);
            decode_bf12x4_lut(sm_hi.v[2 * j], eh & 0xFFFFu, lut0, lut1, lut2, lut3, ah0, ah1);
            decode_bf12x4_lut(sm_hi.v[2 * j + 1], eh >> 16, lut0, lut1, lut2, lut3, ah2, ah3);

            int64_t const x_col = k_chunk + j * 8;
#pragma unroll
            for (int mt = 0; mt < MAX_M_TILES; ++mt) {
                int const row_x = (mt * 8 + group < rows) ? (mt * 8 + group) : (rows - 1);
                uint4 const bx = load_u32x4_nc(x + static_cast<int64_t>(row_x) * x_stride + x_col);
                mma_m16n8k16_bf16(acc[mt], al0, ah0, al1, ah1, bx.x, bx.y);
                mma_m16n8k16_bf16(acc[mt], al2, ah2, al3, ah3, bx.z, bx.w);
            }
        }

        int const next_chunk = chunk + WARPS_PER_N;
        if (next_chunk < chunks) {
            uint8_t const* const cn = w_base + static_cast<int64_t>(next_chunk) * kChunkBytes;
            sm_lo = load_u32x8_evict_first(cn);
            sm_hi = load_u32x8_evict_first(cn + 1024);
            exp_lh = load_u32x8_evict_first(cn + 2048);
        }
    }

    pdl_trigger(pdl);

    int const f_lo = first + group;
    int const f_hi = first + group + 8;

    // For WARPS_PER_N <= 4 (direct writeback or 1-stage reduction), all WARPS_PER_N warps
    // stride across CSR outliers directly before writing/reducing.
    if constexpr (kStage1Groups == 1) {
        if (valid_tile && csr_nnz > 0 && quad * 2 < rows) {
            int32_t s_lo = load_i32_nc(csr_row_ptr + f_lo);
            int32_t e_lo = load_i32_nc(csr_row_ptr + f_lo + 1);
            s_lo = (s_lo < 0) ? 0 : ((s_lo > csr_nnz) ? csr_nnz : s_lo);
            e_lo = (e_lo < s_lo) ? s_lo : ((e_lo > csr_nnz) ? csr_nnz : e_lo);
            for (int32_t idx = s_lo + warp; idx < e_lo; idx += WARPS_PER_N) {
                uint32_t const entry = load_u32_nc(csr_col_val + idx);
                int const col = static_cast<int>(entry & 0xFFFFu);
                if (col < k) {
                    float const val = u32_high_bf16_to_f32(entry);
#pragma unroll
                    for (int mt = 0; mt < MAX_M_TILES; ++mt) {
                        int const r0 = mt * 8 + quad * 2;
                        int const r1 = r0 + 1;
                        if (r0 < rows) {
                            acc[mt][0] = fmaf(
                                val,
                                load_bf16_as_f32_nc(x + static_cast<int64_t>(r0) * x_stride + col),
                                acc[mt][0]);
                        }
                        if (r1 < rows) {
                            acc[mt][1] = fmaf(
                                val,
                                load_bf16_as_f32_nc(x + static_cast<int64_t>(r1) * x_stride + col),
                                acc[mt][1]);
                        }
                    }
                }
            }

            int32_t s_hi = load_i32_nc(csr_row_ptr + f_hi);
            int32_t e_hi = load_i32_nc(csr_row_ptr + f_hi + 1);
            s_hi = (s_hi < 0) ? 0 : ((s_hi > csr_nnz) ? csr_nnz : s_hi);
            e_hi = (e_hi < s_hi) ? s_hi : ((e_hi > csr_nnz) ? csr_nnz : e_hi);
            for (int32_t idx = s_hi + warp; idx < e_hi; idx += WARPS_PER_N) {
                uint32_t const entry = load_u32_nc(csr_col_val + idx);
                int const col = static_cast<int>(entry & 0xFFFFu);
                if (col < k) {
                    float const val = u32_high_bf16_to_f32(entry);
#pragma unroll
                    for (int mt = 0; mt < MAX_M_TILES; ++mt) {
                        int const r0 = mt * 8 + quad * 2;
                        int const r1 = r0 + 1;
                        if (r0 < rows) {
                            acc[mt][2] = fmaf(
                                val,
                                load_bf16_as_f32_nc(x + static_cast<int64_t>(r0) * x_stride + col),
                                acc[mt][2]);
                        }
                        if (r1 < rows) {
                            acc[mt][3] = fmaf(
                                val,
                                load_bf16_as_f32_nc(x + static_cast<int64_t>(r1) * x_stride + col),
                                acc[mt][3]);
                        }
                    }
                }
            }
        }
    }

    if constexpr (WARPS_PER_N == 1) {
        if (valid_tile) {
#pragma unroll
            for (int mt = 0; mt < MAX_M_TILES; ++mt) {
                int const r0 = mt * 8 + quad * 2;
                int const r1 = r0 + 1;
                if (r0 < rows) {
                    store_elem<OUT_FP32>(out, static_cast<int64_t>(r0) * out_stride + f_lo, acc[mt][0]);
                    store_elem<OUT_FP32>(out, static_cast<int64_t>(r0) * out_stride + f_hi, acc[mt][2]);
                }
                if (r1 < rows) {
                    store_elem<OUT_FP32>(out, static_cast<int64_t>(r1) * out_stride + f_lo, acc[mt][1]);
                    store_elem<OUT_FP32>(out, static_cast<int64_t>(r1) * out_stride + f_hi, acc[mt][3]);
                }
            }
        }
        return;
    }

    // Bank-conflict-free SoA SMEM reduction across WARPS_PER_N warps.
#pragma unroll
    for (int p_idx = 0; p_idx < kNumPasses; ++p_idx) {
        int const mt_start = p_idx * SMEM_M_TILES;

        if constexpr (kStage1Groups == 1) {
            // Single-stage reduction for WARPS_PER_N <= 4 (1 barrier per pass).
#pragma unroll
            for (int lm = 0; lm < SMEM_M_TILES; ++lm) {
                int const mt = mt_start + lm;
                if (mt < MAX_M_TILES) {
                    int const owner = lm % WARPS_PER_N;
                    if (warp != owner) {
                        int const base = ng * kNgStride + lm * kLmStride + warp * 128 + lane;
                        s_partials[base + 0] = acc[mt][0];
                        s_partials[base + 32] = acc[mt][1];
                        s_partials[base + 64] = acc[mt][2];
                        s_partials[base + 96] = acc[mt][3];
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int lm = 0; lm < SMEM_M_TILES; ++lm) {
                int const mt = mt_start + lm;
                if (mt < MAX_M_TILES) {
                    int const owner = lm % WARPS_PER_N;
                    if (warp == owner && valid_tile) {
                        float t0 = acc[mt][0];
                        float t1 = acc[mt][1];
                        float t2 = acc[mt][2];
                        float t3 = acc[mt][3];
#pragma unroll
                        for (int sw = 0; sw < WARPS_PER_N; ++sw) {
                            if (sw != owner) {
                                int const pb = ng * kNgStride + lm * kLmStride + sw * 128 + lane;
                                t0 += s_partials[pb + 0];
                                t1 += s_partials[pb + 32];
                                t2 += s_partials[pb + 64];
                                t3 += s_partials[pb + 96];
                            }
                        }
                        int const r0 = mt * 8 + quad * 2;
                        int const r1 = r0 + 1;
                        if (r0 < rows) {
                            store_elem<OUT_FP32>(out, static_cast<int64_t>(r0) * out_stride + f_lo, t0);
                            store_elem<OUT_FP32>(out, static_cast<int64_t>(r0) * out_stride + f_hi, t2);
                        }
                        if (r1 < rows) {
                            store_elem<OUT_FP32>(out, static_cast<int64_t>(r1) * out_stride + f_lo, t1);
                            store_elem<OUT_FP32>(out, static_cast<int64_t>(r1) * out_stride + f_hi, t3);
                        }
                    }
                }
            }
        } else {
            // Two-stage parallel reduction for WARPS_PER_N > 4 (2 barriers per pass).
            if (warp >= kStage1Groups) {
#pragma unroll
                for (int lm = 0; lm < SMEM_M_TILES; ++lm) {
                    int const mt = mt_start + lm;
                    if (mt < MAX_M_TILES) {
                        int const base = ng * kNgStride + lm * kLmStride + warp * 128 + lane;
                        s_partials[base + 0] = acc[mt][0];
                        s_partials[base + 32] = acc[mt][1];
                        s_partials[base + 64] = acc[mt][2];
                        s_partials[base + 96] = acc[mt][3];
                    }
                }
            }
            __syncthreads();

            constexpr int kMaxSteps = (WARPS_PER_N - 1) / kStage1Groups;
            constexpr bool kExactDiv = ((WARPS_PER_N % kStage1Groups) == 0);
            if (warp < kStage1Groups) {
                if (valid_tile && csr_nnz > 0 && mt_start * 8 + quad * 2 < rows) {
                    int const rp_base = ng * kRowPtrSmemSlots;
                    int32_t const s_lo = s_row_ptrs[rp_base + group];
                    int32_t const e_lo_raw = s_row_ptrs[rp_base + group + 1];
                    int32_t const e_lo = (e_lo_raw > s_lo) ? e_lo_raw : s_lo;
                    for (int32_t idx = s_lo + warp; idx < e_lo; idx += kStage1Groups) {
                        uint32_t const entry = load_u32_nc(csr_col_val + idx);
                        int const col = static_cast<int>(entry & 0xFFFFu);
                        if (col < k) {
                            float const val = u32_high_bf16_to_f32(entry);
#pragma unroll
                            for (int lm = 0; lm < SMEM_M_TILES; ++lm) {
                                int const mt = mt_start + lm;
                                if (mt < MAX_M_TILES) {
                                    int const r0 = mt * 8 + quad * 2;
                                    int const r1 = r0 + 1;
                                    if (r0 < rows) {
                                        acc[mt][0] = fmaf(
                                            val,
                                            load_bf16_as_f32_nc(x + static_cast<int64_t>(r0) * x_stride + col),
                                            acc[mt][0]);
                                    }
                                    if (r1 < rows) {
                                        acc[mt][1] = fmaf(
                                            val,
                                            load_bf16_as_f32_nc(x + static_cast<int64_t>(r1) * x_stride + col),
                                            acc[mt][1]);
                                    }
                                }
                            }
                        }
                    }

                    int32_t const s_hi = s_row_ptrs[rp_base + group + 8];
                    int32_t const e_hi_raw = s_row_ptrs[rp_base + group + 9];
                    int32_t const e_hi = (e_hi_raw > s_hi) ? e_hi_raw : s_hi;
                    for (int32_t idx = s_hi + warp; idx < e_hi; idx += kStage1Groups) {
                        uint32_t const entry = load_u32_nc(csr_col_val + idx);
                        int const col = static_cast<int>(entry & 0xFFFFu);
                        if (col < k) {
                            float const val = u32_high_bf16_to_f32(entry);
#pragma unroll
                            for (int lm = 0; lm < SMEM_M_TILES; ++lm) {
                                int const mt = mt_start + lm;
                                if (mt < MAX_M_TILES) {
                                    int const r0 = mt * 8 + quad * 2;
                                    int const r1 = r0 + 1;
                                    if (r0 < rows) {
                                        acc[mt][2] = fmaf(
                                            val,
                                            load_bf16_as_f32_nc(x + static_cast<int64_t>(r0) * x_stride + col),
                                            acc[mt][2]);
                                    }
                                    if (r1 < rows) {
                                        acc[mt][3] = fmaf(
                                            val,
                                            load_bf16_as_f32_nc(x + static_cast<int64_t>(r1) * x_stride + col),
                                            acc[mt][3]);
                                    }
                                }
                            }
                        }
                    }
                }

#pragma unroll
                for (int lm = 0; lm < SMEM_M_TILES; ++lm) {
                    int const mt = mt_start + lm;
                    if (mt < MAX_M_TILES) {
                        float s0 = acc[mt][0];
                        float s1 = acc[mt][1];
                        float s2 = acc[mt][2];
                        float s3 = acc[mt][3];
#pragma unroll
                        for (int step = 1; step <= kMaxSteps; ++step) {
                            int const src_w = warp + step * kStage1Groups;
                            if (kExactDiv || step < kMaxSteps || src_w < WARPS_PER_N) {
                                int const pb = ng * kNgStride + lm * kLmStride + src_w * 128 + lane;
                                s0 += s_partials[pb + 0];
                                s1 += s_partials[pb + 32];
                                s2 += s_partials[pb + 64];
                                s3 += s_partials[pb + 96];
                            }
                        }
                        int const owner = lm % kStage1Groups;
                        if (warp == owner) {
                            acc[mt][0] = s0;
                            acc[mt][1] = s1;
                            acc[mt][2] = s2;
                            acc[mt][3] = s3;
                        } else {
                            int const wb = ng * kNgStride + lm * kLmStride + warp * 128 + lane;
                            s_partials[wb + 0] = s0;
                            s_partials[wb + 32] = s1;
                            s_partials[wb + 64] = s2;
                            s_partials[wb + 96] = s3;
                        }
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int lm = 0; lm < SMEM_M_TILES; ++lm) {
                int const mt = mt_start + lm;
                if (mt < MAX_M_TILES) {
                    int const owner = lm % kStage1Groups;
                    if (warp == owner && valid_tile) {
                        float t0 = acc[mt][0];
                        float t1 = acc[mt][1];
                        float t2 = acc[mt][2];
                        float t3 = acc[mt][3];
#pragma unroll
                        for (int sw = 0; sw < kStage1Groups; ++sw) {
                            if (sw != owner) {
                                int const pb = ng * kNgStride + lm * kLmStride + sw * 128 + lane;
                                t0 += s_partials[pb + 0];
                                t1 += s_partials[pb + 32];
                                t2 += s_partials[pb + 64];
                                t3 += s_partials[pb + 96];
                            }
                        }
                        int const r0 = mt * 8 + quad * 2;
                        int const r1 = r0 + 1;
                        if (r0 < rows) {
                            store_elem<OUT_FP32>(out, static_cast<int64_t>(r0) * out_stride + f_lo, t0);
                            store_elem<OUT_FP32>(out, static_cast<int64_t>(r0) * out_stride + f_hi, t2);
                        }
                        if (r1 < rows) {
                            store_elem<OUT_FP32>(out, static_cast<int64_t>(r1) * out_stride + f_lo, t1);
                            store_elem<OUT_FP32>(out, static_cast<int64_t>(r1) * out_stride + f_hi, t3);
                        }
                    }
                }
            }
        }

        if (p_idx + 1 < kNumPasses) {
            __syncthreads();
        }
    }
}

template <int MAX_M_TILES, int WARPS_PER_N, int N_GROUPS, int SMEM_M_TILES>
inline void launch_bf12_cfg(
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* pd_ptr,
        int32_t const* rp_ptr,
        uint32_t const* cv_ptr,
        void* out_ptr,
        int rows,
        int n,
        int k,
        int chunks,
        int csr_nnz,
        int64_t x_stride,
        int64_t out_stride,
        uint32_t lut0,
        uint32_t lut1,
        uint32_t lut2,
        uint32_t lut3,
        bool out_fp32,
        bool pdl) {
    int const num_n_tiles = n / kTileN;
    dim3 const grid((num_n_tiles + N_GROUPS - 1) / N_GROUPS);
    dim3 const block(WARPS_PER_N * N_GROUPS * 32);
    if (out_fp32) {
        launch_pdl(
            stream, grid, block, pdl,
            bf12_csr_gemv_kernel<MAX_M_TILES, WARPS_PER_N, N_GROUPS, SMEM_M_TILES, true>,
            x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
            rows, n, k, chunks, csr_nnz, x_stride, out_stride,
            lut0, lut1, lut2, lut3, pdl);
    } else {
        launch_pdl(
            stream, grid, block, pdl,
            bf12_csr_gemv_kernel<MAX_M_TILES, WARPS_PER_N, N_GROUPS, SMEM_M_TILES, false>,
            x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
            rows, n, k, chunks, csr_nnz, x_stride, out_stride,
            lut0, lut1, lut2, lut3, pdl);
    }
}

template <int MAX_M_TILES>
inline void dispatch_bf12_m(
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* pd_ptr,
        int32_t const* rp_ptr,
        uint32_t const* cv_ptr,
        void* out_ptr,
        int rows,
        int n,
        int k,
        int chunks,
        int csr_nnz,
        int64_t x_stride,
        int64_t out_stride,
        uint32_t lut0,
        uint32_t lut1,
        uint32_t lut2,
        uint32_t lut3,
        bool out_fp32,
        bool pdl,
        int64_t variant) {
    // Small K fallback (1..3 chunks = K in {128, 256, 384}): zero-SMEM 1 warp/N-tile, 4 N-tiles/CTA.
    if (chunks < 4 || variant == 5) {
        launch_bf12_cfg<MAX_M_TILES, 1, 4, 1>(
            stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
            rows, n, k, chunks, csr_nnz, x_stride, out_stride,
            lut0, lut1, lut2, lut3, out_fp32, pdl);
        return;
    }

    if constexpr (MAX_M_TILES == 1) {
        if (variant == 1 || (variant == 0 && chunks >= 8 && chunks < 16)) {
            launch_bf12_cfg<1, 8, 1, 1>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        } else if (variant == 2 || (variant == 0 && chunks >= 16 && chunks < 24)) {
            launch_bf12_cfg<1, 16, 1, 1>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        } else if (variant == 4 || (variant == 0 && chunks >= 24)) {
            launch_bf12_cfg<1, 24, 1, 1>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        } else {
            launch_bf12_cfg<1, 4, 2, 1>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        }
    } else if constexpr (MAX_M_TILES == 2) {
        if (variant == 1 || (variant == 0 && chunks >= 8 && chunks < 16)) {
            launch_bf12_cfg<2, 8, 1, 2>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        } else if (variant == 2 || (variant == 0 && chunks >= 16 && chunks < 24)) {
            launch_bf12_cfg<2, 16, 1, 2>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        } else if (variant == 4 || (variant == 0 && chunks >= 24)) {
            launch_bf12_cfg<2, 24, 1, 2>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        } else {
            launch_bf12_cfg<2, 4, 2, 2>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        }
    } else if constexpr (MAX_M_TILES == 4) {
        if (variant == 3 || chunks < 8) {
            launch_bf12_cfg<4, 4, 2, 2>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        } else {
            launch_bf12_cfg<4, 8, 1, 4>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        }
    } else {
        // MAX_M_TILES == 8 (M = 33..64): share L1 activation loads across 2..4 N-tiles/CTA.
        if (variant == 1 && chunks >= 8) {
            launch_bf12_cfg<8, 8, 1, 4>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        } else {
            launch_bf12_cfg<8, 4, 2, 2>(
                stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
                rows, n, k, chunks, csr_nnz, x_stride, out_stride,
                lut0, lut1, lut2, lut3, out_fp32, pdl);
        }
    }
}

}  // namespace bf12_csr_gemv

// variant:
//   0: auto SM120 schedule (WPN=24 NG=1 for M<=16 & K>=3072; WPN=16 NG=1 for K>=2048;
//      WPN=8 NG=1 for M=17..32; WPN=4 NG=2 for M=33..64)
//   1: force WPN=8, NG=1
//   2: force WPN=16, NG=1 (M<=16)
//   3: force WPN=4, NG=2
//   4: force WPN=24, NG=1 (M<=16)
//   5: force WPN=1, NG=4 (0 SMEM)
at::Tensor qf_bf12_csr_gemv(
        const at::Tensor& x,
        const at::Tensor& packed_dense,
        const at::Tensor& csr_row_ptr,
        const at::Tensor& csr_col_val,
        int64_t lut0,
        int64_t lut1,
        int64_t lut2,
        int64_t lut3,
        const c10::optional<at::Tensor>& out,
        bool out_fp32,
        bool pdl,
        int64_t variant) {
    TORCH_CHECK(x.is_cuda() && packed_dense.is_cuda() && csr_row_ptr.is_cuda() && csr_col_val.is_cuda(),
                "qf_bf12_csr_gemv: CUDA tensors required");
    TORCH_CHECK(x.device() == packed_dense.device() &&
                    x.device() == csr_row_ptr.device() &&
                    x.device() == csr_col_val.device(),
                "qf_bf12_csr_gemv: all tensors must share device");
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1,
                "qf_bf12_csr_gemv: x must be row-contiguous 2D bfloat16");
    TORCH_CHECK(packed_dense.dim() == 3 && packed_dense.scalar_type() == at::kByte &&
                    packed_dense.is_contiguous(),
                "qf_bf12_csr_gemv: packed_dense must be contiguous 3D uint8 [N/16, K/128, 3072]");
    TORCH_CHECK(packed_dense.size(2) == bf12_csr_gemv::kChunkBytes,
                "qf_bf12_csr_gemv: packed_dense.size(2) must be 3072");
    TORCH_CHECK(csr_row_ptr.dim() == 1 && csr_row_ptr.scalar_type() == at::kInt &&
                    csr_row_ptr.is_contiguous(),
                "qf_bf12_csr_gemv: csr_row_ptr must be contiguous 1D int32 [N+1]");
    TORCH_CHECK(csr_col_val.dim() == 1 &&
                    csr_col_val.element_size() == 4 &&
                    !csr_col_val.is_floating_point() &&
                    !csr_col_val.is_complex() &&
                    csr_col_val.is_contiguous(),
                "qf_bf12_csr_gemv: csr_col_val must be contiguous 1D uint32/int32");

    uint32_t const u_lut0 = static_cast<uint32_t>(lut0 & 0xFFFFFFFFLL);
    uint32_t const u_lut1 = static_cast<uint32_t>(lut1 & 0xFFFFFFFFLL);
    uint32_t const u_lut2 = static_cast<uint32_t>(lut2 & 0xFFFFFFFFLL);
    uint32_t const u_lut3 = static_cast<uint32_t>(lut3 & 0xFFFFFFFFLL);
    TORCH_CHECK((u_lut3 >> 24) == 0u,
                "qf_bf12_csr_gemv: exp_lut[15] (lut3 top byte) must be 0 for outlier/zero slot");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    int const num_n_tiles = static_cast<int>(packed_dense.size(0));
    int const chunks = static_cast<int>(packed_dense.size(1));
    int const n = num_n_tiles * bf12_csr_gemv::kTileN;

    TORCH_CHECK(n > 0 && k > 0 && k <= bf12_csr_gemv::kMaxK &&
                    k == chunks * bf12_csr_gemv::kChunkK,
                "qf_bf12_csr_gemv: invalid (N, K) or K != packed_dense.size(1) * 128");
    TORCH_CHECK(csr_row_ptr.size(0) == n + 1,
                "qf_bf12_csr_gemv: csr_row_ptr length must equal N + 1");
    TORCH_CHECK(csr_col_val.numel() <= INT32_MAX,
                "qf_bf12_csr_gemv: csr_col_val exceeds int32 capacity");

    at::Tensor y;
    bool eff_out_fp32 = out_fp32;
    if (out.has_value() && out.value().defined()) {
        y = out.value();
        TORCH_CHECK(y.is_cuda() && y.device() == x.device(),
                    "qf_bf12_csr_gemv: out device mismatch");
        TORCH_CHECK(y.dim() == 2 && y.size(0) == m && y.size(1) == n && y.stride(1) == 1,
                    "qf_bf12_csr_gemv: out must be row-contiguous [M, N]");
        TORCH_CHECK(y.scalar_type() == at::kFloat || y.scalar_type() == at::kBFloat16,
                    "qf_bf12_csr_gemv: out dtype must be float32 or bfloat16");
        eff_out_fp32 = (y.scalar_type() == at::kFloat);
    } else {
        y = at::empty({m, n}, x.options().dtype(eff_out_fp32 ? at::kFloat : at::kBFloat16));
    }

    if (m == 0) {
        return y;
    }
    TORCH_CHECK(m >= 1 && m <= bf12_csr_gemv::kMaxRows,
                "qf_bf12_csr_gemv: M must be in 1..64");
    TORCH_CHECK((x.stride(0) % 8) == 0 && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u,
                "qf_bf12_csr_gemv: x must be 16-byte aligned with stride(0) % 8 == 0");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(packed_dense.data_ptr()) & 31u) == 0u,
                "qf_bf12_csr_gemv: packed_dense must be 32-byte aligned");

    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto const* x_ptr = reinterpret_cast<bf12_csr_gemv::bf16 const*>(x.data_ptr());
    auto const* pd_ptr = reinterpret_cast<uint8_t const*>(packed_dense.data_ptr());
    auto const* rp_ptr = reinterpret_cast<int32_t const*>(csr_row_ptr.data_ptr());
    auto const* cv_ptr = reinterpret_cast<uint32_t const*>(csr_col_val.data_ptr());
    void* out_ptr = y.data_ptr();
    int const csr_nnz = static_cast<int>(csr_col_val.numel());
    int64_t const xs = x.stride(0);
    int64_t const os = y.stride(0);

    if (m <= 8) {
        bf12_csr_gemv::dispatch_bf12_m<1>(
            stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
            m, n, k, chunks, csr_nnz, xs, os,
            u_lut0, u_lut1, u_lut2, u_lut3, eff_out_fp32, pdl, variant);
    } else if (m <= 16) {
        bf12_csr_gemv::dispatch_bf12_m<2>(
            stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
            m, n, k, chunks, csr_nnz, xs, os,
            u_lut0, u_lut1, u_lut2, u_lut3, eff_out_fp32, pdl, variant);
    } else if (m <= 32) {
        bf12_csr_gemv::dispatch_bf12_m<4>(
            stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
            m, n, k, chunks, csr_nnz, xs, os,
            u_lut0, u_lut1, u_lut2, u_lut3, eff_out_fp32, pdl, variant);
    } else {
        bf12_csr_gemv::dispatch_bf12_m<8>(
            stream, x_ptr, pd_ptr, rp_ptr, cv_ptr, out_ptr,
            m, n, k, chunks, csr_nnz, xs, os,
            u_lut0, u_lut1, u_lut2, u_lut3, eff_out_fp32, pdl, variant);
    }

    return y;
}
