// SPDX-License-Identifier: Apache-2.0
// Quasar v0.41.0: Native SM120/SM121 AOT CUDA FP8 Sparse-MQA Indexer
// (Mistral Large 5 / NemoChonk-Nano-95B-A7B-Preview & generalized H in {4, 8, 16}).
//
// Eliminates DeepGEMM's 8x zero-padding waste (H=4 -> 32 heads) on Mistral 5 NoPE DSA:
//   score(t, s) = (sum_{h=0..H-1} w[t, h] * relu(q[t, h] . k[s])) * k_scale[s]
//
// Consumes the exact 64-token paged DeepGEMM index cache layout in-place (132 B/tok, 8448 B/page):
//   Page p bytes [0 .. 8191]:    64 FP8 E4M3 keys of 128 dims each (offset * 128 + col)
//   Page p bytes [8192 .. 8447]: 64 FP32 key scales                (offset * 4)
// And also provides a native ragged/packed prefill kernel on contiguous (k_fp8 [K, 128], k_scales [K]).
//
// Key SM120/SM121 Microarchitecture:
//   - Native SM120 FP8 Tensor Cores: `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
//     with exact FP32 accumulation (0 head-padding, 0 spills, 0 bytes local stack frame).
//   - 3-stage `cp.async.cg.shared.global.L2::256B` software pipeline staging K keys (XOR-swizzled
//     128B-row SMEM, 0 bank conflicts) + FP32 page scales in a single commit group per 64-key page.
//   - Q operands pinned permanently in MMA B-fragment registers + per-head weights `w[t, h]`
//     pinned in registers (0 Q SMEM, 0 Q LDSM inside the K-loop).
//   - Bank-conflict-free `ldmatrix.sync.aligned.m8n8.x4.shared.b16` feeding FP8 MMA.
//   - Warp-level ReLU + weighted head-sum + key-scale multiply + 16-lane coalesced STG.E.
//   - Two specialized regimes:
//       1) Paged Decode / Speculative Grouped Verify (`group_rows` in 1..8) with SM-balanced
//          split-K across disjoint 64-key pages (zero atomics/reductions, near-peak HBM3e BW).
//       2) Paged Prefill (with multi-request `row_to_req` grouping) & Ragged Prefill using
//          `BQ = 128 / H` x `BN = 64` (e.g. BQ=32 x BN=64 = 128x64 TC tile for H=4) for 32x K reuse.
//   - Full SM120 Programmatic Dependent Launch (PDL) + 100% CUDA Graph capture safety.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sparse_mqa_indexer_sm120 {

namespace {

constexpr int kHeadDim = 128;
constexpr int kPageSize = 64;
constexpr int kKeysBytesPerPage = kPageSize * kHeadDim;               // 8192 B
constexpr int kScalesBytesPerPage = kPageSize * static_cast<int>(sizeof(float));  // 256 B
constexpr int kBytesPerPage = kKeysBytesPerPage + kScalesBytesPerPage;            // 8448 B
constexpr int kKTiles = kHeadDim / 32;                                // 4 (32 FP8/MMA)
constexpr int kRowBytes = kHeadDim;                                   // 128 B/key
constexpr int kChunksPerRow = kRowBytes / 16;                         // 8 x 16B chunks/key
constexpr int kTotalKeyChunks = kPageSize * kChunksPerRow;            // 512 x 16B chunks/page
constexpr int kScaleChunks = kScalesBytesPerPage / 16;                // 16 x 16B chunks/page
constexpr int kMaxDevices = 16;

// ============================================================================
// SM120 / SM121 Low-Level PTX Primitives
// ============================================================================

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

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16b_l2_256_full(
    uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
      :
      : "r"(smem_addr), "l"(gmem_ptr)
      : "memory");
#else
  (void)smem_addr;
  (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cp_async_cg_16b_l2_256(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
      :
      : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
#else
  (void)smem_addr;
  (void)gmem_ptr;
  (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#else
  r0 = r1 = r2 = r3 = 0u;
  (void)smem_addr;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

__device__ __forceinline__ uint4 ld_global_nc_l1na_l2_256_u4(const void* ptr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
#else
  v = __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
  return v;
}

// Cache-streaming store (evict-first in L2) so multi-GB prefill logit writes do not
// evict the 40 MB K tensor out of SM120's 128 MB L2 cache.
__device__ __forceinline__ void st_global_cs_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.f32 [%0], %1;\n" ::"l"(ptr), "f"(val) : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void st_global_cs_v2_f32(float* ptr, float2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" ::"l"(ptr), "f"(val.x), "f"(val.y) : "memory");
#else
  *reinterpret_cast<float2*>(ptr) = val;
#endif
}

template <bool kStreamStore>
__device__ __forceinline__ void store_logit_v2_f32(float* ptr, float2 val) {
  if constexpr (kStreamStore) {
    st_global_cs_v2_f32(ptr, val);
  } else {
    *reinterpret_cast<float2*>(ptr) = val;
  }
}

template <bool kStreamStore>
__device__ __forceinline__ void store_logit_f32(float* ptr, float val) {
  if constexpr (kStreamStore) {
    st_global_cs_f32(ptr, val);
  } else {
    *ptr = val;
  }
}

// Bank-conflict-free 16B-chunk XOR swizzle for 128B SMEM rows (8 x 16B chunks).
__device__ __forceinline__ int swizzle_128b(int row, int chunk_16b) {
  return chunk_16b ^ (row & 7);
}

// Cooperatively fill [col_lo, col_hi) with -INFINITY for rows [row_base, row_base + valid_rows)
// across `splits` CTAs (`by` in 0..splits-1) with zero overlap.
template <int kThreads>
__device__ __forceinline__ void fill_neg_inf_range(
    float* __restrict__ logits,
    int64_t logits_stride_row,
    int row_base,
    int valid_rows,
    int col_lo,
    int col_hi,
    int by,
    int splits,
    int tid) {
  const int total_cols = col_hi - col_lo;
  if (total_cols <= 0 || valid_rows <= 0) {
    return;
  }
  const int chunk = (((total_cols + splits - 1) / splits) + 3) & ~3;
  const int my_lo = col_lo + by * chunk;
  const int my_hi = min(col_hi, my_lo + chunk);
  if (my_lo >= my_hi) {
    return;
  }
  for (int qi = 0; qi < valid_rows; ++qi) {
    float* row_ptr = logits + static_cast<int64_t>(row_base + qi) * logits_stride_row;
    for (int c = my_lo + tid; c < my_hi; c += kThreads) {
      row_ptr[c] = -INFINITY;
    }
  }
}

// Same cooperative -INFINITY fill, restricted to rows matching `row_mask` (bit qi == 1).
template <int kThreads>
__device__ __forceinline__ void fill_neg_inf_range_masked(
    float* __restrict__ logits,
    int64_t logits_stride_row,
    int row_base,
    int valid_rows,
    uint32_t row_mask,
    int col_lo,
    int col_hi,
    int by,
    int splits,
    int tid) {
  const int total_cols = col_hi - col_lo;
  if (total_cols <= 0 || row_mask == 0u) {
    return;
  }
  const int chunk = (((total_cols + splits - 1) / splits) + 3) & ~3;
  const int my_lo = col_lo + by * chunk;
  const int my_hi = min(col_hi, my_lo + chunk);
  if (my_lo >= my_hi) {
    return;
  }
  for (int qi = 0; qi < valid_rows; ++qi) {
    if (((row_mask >> qi) & 1u) == 0u) continue;
    float* row_ptr = logits + static_cast<int64_t>(row_base + qi) * logits_stride_row;
    for (int c = my_lo + tid; c < my_hi; c += kThreads) {
      row_ptr[c] = -INFINITY;
    }
  }
}

// ============================================================================
// Argument Structs (passed via __grid_constant__)
// ============================================================================

struct PagedIndexerArgs {
  const uint8_t* q;              // [M, H_q, 128] float8_e4m3fn bytes
  const float* weights;          // [M, H_w] float32
  const uint8_t* k_cache;        // [num_pages, 64 * 132] uint8 (strided by kv_page_stride_bytes)
  const int32_t* block_table;    // [M or num_reqs, max_pages] int32
  const int32_t* context_lens;   // [M] int32
  const int32_t* row_to_req;     // optional [M] int32 (nullptr if uniform group)
  float* logits;                 // [M, score_width] float32
  int64_t q_stride_row;          // in elements (bytes)
  int64_t q_stride_head;         // in elements (bytes)
  int64_t w_stride_row;          // in float elements
  int64_t kv_page_stride_bytes;  // bytes between consecutive pages (>= 8448, 16B aligned)
  int64_t pt_stride_row;         // in int32 elements
  int64_t logits_stride_row;     // in float elements
  int32_t num_rows;
  int32_t num_pages;
  int32_t max_pages;
  int32_t score_width;
  int32_t group_rows;            // runtime rows per CTA (<= template kMaxGroupRows)
  bool block_table_per_req;      // true if block_table indexed by row_to_req[r] instead of r
  bool use_pdl;
};

struct RaggedIndexerArgs {
  const uint8_t* q;              // [M, H_q, 128] float8_e4m3fn bytes
  const float* weights;          // [M, H_w] float32
  const uint8_t* k;              // [K, 128] float8_e4m3fn bytes
  const float* k_scales;         // [K] float32
  const int32_t* starts;         // [M] int32
  const int32_t* ends;           // [M] int32
  float* logits;                 // [M, width] float32
  int64_t q_stride_row;          // in elements (bytes)
  int64_t q_stride_head;         // in elements (bytes)
  int64_t w_stride_row;          // in float elements
  int64_t k_stride_row;          // in elements (bytes, 16B aligned)
  int64_t logits_stride_row;     // in float elements
  int32_t num_rows;
  int32_t num_keys;
  int32_t width;                 // >= num_keys
  bool use_pdl;
};

// ============================================================================
// Kernel 1A: Zero-SMEM, Zero-Barrier Direct-LDG128 Tensor Core Paged Decode (G=1, H=4/8)
// ============================================================================
//
// At G=1 (single query row per request), the 4-warp SMEM kernel wastes 50% of N-lanes
// and pays 2 __syncthreads() barriers per 64-key page for only 4 MMAs (~3 CTAs/SM = 25%
// thread occupancy). Here every warp is 100% independent (0 SMEM, 0 __syncthreads(),
// 256 threads/CTA, 6 CTAs/SM = 100% SM120 warp occupancy = 48 warps/SM!).
//
// Each warp loads a 16-key sub-tile directly from paged k_cache via 100% coalesced
// LDG.E.128 (uint4: 4 lanes x 16B = 64B half-cacheline per key, 2 transactions = full
// 128B cacheline, zero wasted bytes) with 2x register double-buffering across sub-tiles.
// Because dot product over D=128 is permutation-invariant, Q is permute-loaded once at
// kernel entry to match the exact uint4 layout -> zero shuffles, zero transpose, exact
// FP8 MMA + FP32 accumulation!

template <int kHeads, bool kCleanLogits>
__global__ void __launch_bounds__(256, 4)
sparse_mqa_indexer_paged_decode_g1_kernel(const __grid_constant__ PagedIndexerArgs args) {
  static_assert(kHeads == 4 || kHeads == 8, "G=1 direct kernel supports kHeads in {4, 8}");

  constexpr int kWarps = 8;
  constexpr int kThreads = 32 * kWarps;  // 256

  const int row = static_cast<int>(blockIdx.x);
  const int cta = static_cast<int>(blockIdx.y);
  const int ctas_per_req = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;    // 0..7
  const int tid_in_grp = lane & 3;   // 0..3
  const int base_lo = tid_in_grp * 16;
  const int base_hi = 64 + base_lo;

  pdl_wait(args.use_pdl);

  if (row >= args.num_rows) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const int32_t ctx_len = min(max(__ldg(args.context_lens + row), 0), args.score_width);
  const int num_active_pages = min((ctx_len + kPageSize - 1) >> 6, args.max_pages);

  if constexpr (kCleanLogits) {
    if (num_active_pages == 0) {
      fill_neg_inf_range<kThreads>(
          args.logits, args.logits_stride_row, row, 1, 0, args.score_width,
          cta, ctas_per_req, tid);
      pdl_trigger(args.use_pdl);
      return;
    }
    const int covered_end = min(args.score_width, num_active_pages * kPageSize);
    if (covered_end < args.score_width) {
      fill_neg_inf_range<kThreads>(
          args.logits, args.logits_stride_row, row, 1, covered_end, args.score_width,
          cta, ctas_per_req, tid);
    }
  }

  const int total_sub_tiles = num_active_pages * 4;
  const int warp_stride = ctas_per_req * kWarps;
  const int first_sub = cta * kWarps + warp_id;
  if (first_sub >= total_sub_tiles) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const int32_t pt_idx = args.block_table_per_req ? __ldg(args.row_to_req + row) : row;
  const int32_t* pt_row = args.block_table + static_cast<int64_t>(pt_idx) * args.pt_stride_row;
  float* out_row = args.logits + static_cast<int64_t>(row) * args.logits_stride_row;

  // Permute-load Q once into B-fragment registers matching K's uint4 layout.
  uint32_t q_reg[8];
  if (group_id < kHeads) {
    const uint8_t* q_ptr =
        args.q + static_cast<int64_t>(row) * args.q_stride_row +
        static_cast<int64_t>(group_id) * args.q_stride_head;
    q_reg[0] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_lo + 0));
    q_reg[1] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_lo + 4));
    q_reg[2] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_lo + 8));
    q_reg[3] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_lo + 12));
    q_reg[4] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_hi + 0));
    q_reg[5] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_hi + 4));
    q_reg[6] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_hi + 8));
    q_reg[7] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_hi + 12));
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      q_reg[i] = 0u;
    }
  }

  const int w_h0 = tid_in_grp * 2;
  const int w_h1 = w_h0 + 1;
  const float* w_ptr = args.weights + static_cast<int64_t>(row) * args.w_stride_row;
  const float w_even = (w_h0 < kHeads) ? __ldg(w_ptr + w_h0) : 0.0f;
  const float w_odd = (w_h1 < kHeads) ? __ldg(w_ptr + w_h1) : 0.0f;

  const int src_lane = ((lane & 7) << 2) | ((lane >> 3) & 1);
  const bool is_odd = (lane & 1) != 0;

  auto load_sub_tile = [&](int sub_tile, uint4& v0_lo, uint4& v0_hi, uint4& v8_lo, uint4& v8_hi,
                           float& k_sc) __attribute__((always_inline)) {
    const int page_idx = sub_tile >> 2;
    const int sub = sub_tile & 3;
    const int32_t phys_pg = __ldg(pt_row + page_idx);
    if (phys_pg >= 0 && phys_pg < args.num_pages) {
      const uint8_t* page_ptr =
          args.k_cache + static_cast<int64_t>(phys_pg) * args.kv_page_stride_bytes;
      const int row0 = sub * 16 + group_id;
      const uint8_t* r0_ptr = page_ptr + row0 * kRowBytes;
      const uint8_t* r8_ptr = r0_ptr + 8 * kRowBytes;
      v0_lo = ld_global_nc_l1na_l2_256_u4(r0_ptr + base_lo);
      v0_hi = ld_global_nc_l1na_l2_256_u4(r0_ptr + base_hi);
      v8_lo = ld_global_nc_l1na_l2_256_u4(r8_ptr + base_lo);
      v8_hi = ld_global_nc_l1na_l2_256_u4(r8_ptr + base_hi);
      const float* page_scales = reinterpret_cast<const float*>(page_ptr + kKeysBytesPerPage);
      k_sc = __ldg(page_scales + sub * 16 + (lane & 15));
    } else {
      v0_lo = make_uint4(0u, 0u, 0u, 0u);
      v0_hi = make_uint4(0u, 0u, 0u, 0u);
      v8_lo = make_uint4(0u, 0u, 0u, 0u);
      v8_hi = make_uint4(0u, 0u, 0u, 0u);
      k_sc = 0.0f;
    }
  };

  // Prime first sub-tile into registers
  uint4 c0_lo, c0_hi, c8_lo, c8_hi;
  float c_sc;
  load_sub_tile(first_sub, c0_lo, c0_hi, c8_lo, c8_hi, c_sc);

  for (int sub_tile = first_sub; sub_tile < total_sub_tiles; sub_tile += warp_stride) {
    // Software-pipelined prefetch of the next 16-key sub-tile into registers
    const int next_sub = sub_tile + warp_stride;
    uint4 n0_lo, n0_hi, n8_lo, n8_hi;
    float n_sc = 0.0f;
    if (next_sub < total_sub_tiles) {
      load_sub_tile(next_sub, n0_lo, n0_hi, n8_lo, n8_hi, n_sc);
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    mma_m16n8k32_e4m3_f32(acc0, acc1, acc2, acc3, c0_lo.x, c8_lo.x, c0_lo.y, c8_lo.y, q_reg[0], q_reg[1]);
    mma_m16n8k32_e4m3_f32(acc0, acc1, acc2, acc3, c0_lo.z, c8_lo.z, c0_lo.w, c8_lo.w, q_reg[2], q_reg[3]);
    mma_m16n8k32_e4m3_f32(acc0, acc1, acc2, acc3, c0_hi.x, c8_hi.x, c0_hi.y, c8_hi.y, q_reg[4], q_reg[5]);
    mma_m16n8k32_e4m3_f32(acc0, acc1, acc2, acc3, c0_hi.z, c8_hi.z, c0_hi.w, c8_hi.w, q_reg[6], q_reg[7]);

    const float s0 = fmaf(fmaxf(acc0, 0.0f), w_even, fmaxf(acc1, 0.0f) * w_odd);
    const float s1 = fmaf(fmaxf(acc2, 0.0f), w_even, fmaxf(acc3, 0.0f) * w_odd);
    float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
    if constexpr (kHeads == 8) {
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    }
    const float val = __shfl_sync(0xffffffffu, sum, src_lane) * c_sc;

    if (lane < 16) {
      const int pos_out = sub_tile * 16 + lane;
      if constexpr (kCleanLogits) {
        if (pos_out < args.score_width) {
          out_row[pos_out] = (pos_out < ctx_len) ? val : -INFINITY;
        }
      } else {
        if (pos_out < ctx_len) {
          out_row[pos_out] = val;
        }
      }
    }

    c0_lo = n0_lo;
    c0_hi = n0_hi;
    c8_lo = n8_lo;
    c8_hi = n8_hi;
    c_sc = n_sc;
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Kernel 1: Paged Decode / Speculative Grouped Verify (group_rows in 1..8)
// ============================================================================
//
// Each CTA owns `group_rows` contiguous query rows (sharing one request's page table)
// and strides across the request's 64-key physical pages (`step * gridDim.y + blockIdx.y`).
// 4 M-warps (16 keys/warp = 64 keys/page) x kNWarps (1 or 2) = 128 or 256 threads.
// 3-stage cp.async pipeline stages both K keys (8192 B, XOR-swizzled) and K scales (256 B)
// = 8448 B/stage -> 25,344 B total SMEM -> 3 CTAs/SM @ 128 threads, 2 CTAs/SM @ 256 threads.

template <int kHeads, int kMaxGroupRows, int kNWarps, int kStages, bool kCleanLogits>
__global__ void __launch_bounds__(128 * kNWarps, (kNWarps == 1) ? 4 : 2)
sparse_mqa_indexer_paged_decode_kernel(const __grid_constant__ PagedIndexerArgs args) {
  static_assert(kHeads == 4 || kHeads == 8 || kHeads == 16, "kHeads must be 4, 8, or 16");
  static_assert(kNWarps == 1 || kNWarps == 2, "kNWarps must be 1 or 2");
  static_assert(kStages == 2 || kStages == 3, "kStages must be 2 or 3");

  constexpr int kMWarps = 4;
  constexpr int kThreads = 128 * kNWarps;
  constexpr int kChunksPerThread = kTotalKeyChunks / kThreads;  // 4 or 2
  constexpr int kCols = kMaxGroupRows * kHeads;
  constexpr int kTotalNTiles = (kCols + 7) / 8;
  static_assert(kTotalNTiles % kNWarps == 0 || kNWarps == 1, "kTotalNTiles must divide by kNWarps");
  constexpr int kNTilesPerWarp = (kTotalNTiles + kNWarps - 1) / kNWarps;
  static_assert(kHeads == 4 || ((kNTilesPerWarp * 8) % kHeads == 0), "row must stay inside one warp");

  // ---------------- Pre-wait hoisted address math ----------------
  const int group_idx = static_cast<int>(blockIdx.x);
  const int cta = static_cast<int>(blockIdx.y);
  const int ctas_per_grp = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id & 3;   // 0..3 -> 16 keys each
  const int warp_n = warp_id >> 2;  // 0 or 1
  const int group_id = lane >> 2;   // 0..7
  const int tid_in_grp = lane & 3;  // 0..3
  const int row_base = group_idx * args.group_rows;

  extern __shared__ __align__(128) uint8_t smem_buf[];
  const uint32_t smem_base = smem_u32addr(smem_buf);

  // Precompute cp.async SMEM & per-page GMEM offsets (compile-time constants per thread!)
  int cp_gmem_off[kChunksPerThread];
  uint32_t cp_smem_off[kChunksPerThread];
  {
    const int chunk_col = tid & (kChunksPerRow - 1);
    const int rows_per_iter = kThreads / kChunksPerRow;
    const int row0 = tid / kChunksPerRow;
#pragma unroll
    for (int c = 0; c < kChunksPerThread; ++c) {
      const int r = row0 + c * rows_per_iter;
      const int sw_c = swizzle_128b(r, chunk_col);
      cp_gmem_off[c] = r * kRowBytes + chunk_col * 16;
      cp_smem_off[c] = static_cast<uint32_t>(r * kRowBytes + sw_c * 16);
    }
  }

  // Precompute ldmatrix.x4 SMEM source offsets for every k-tile (constant across all steps)
  uint32_t ldm_off[kKTiles];
  {
    const int r_in_page = warp_m * 16 + (lane & 15);
    const int half_k = lane >> 4;
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      const int c_chunk = ki * 2 + half_k;
      const int sw_c = swizzle_128b(r_in_page, c_chunk);
      ldm_off[ki] = static_cast<uint32_t>(r_in_page * kRowBytes + sw_c * 16);
    }
  }

  // ---------------- SM120 PDL wait ----------------
  pdl_wait(args.use_pdl);

  const int valid_rows = min(args.group_rows, args.num_rows - row_base);
  if (valid_rows <= 0) {
    pdl_trigger(args.use_pdl);
    return;
  }

  // ---------------- Resolve covering page-table row & max context_len ----------------
  int32_t max_ctx_len = 0;
  int32_t table_row = row_base;
#pragma unroll
  for (int qi = 0; qi < kMaxGroupRows; ++qi) {
    if (qi < valid_rows) {
      const int r = row_base + qi;
      const int32_t cl = min(max(__ldg(args.context_lens + r), 0), args.score_width);
      if (cl >= max_ctx_len) {
        max_ctx_len = cl;
        table_row = r;
      }
    }
  }

  const int num_active_pages = min((max_ctx_len + kPageSize - 1) >> 6, args.max_pages);

  if constexpr (kCleanLogits) {
    if (num_active_pages == 0) {
      fill_neg_inf_range<kThreads>(
          args.logits, args.logits_stride_row, row_base, valid_rows, 0, args.score_width,
          cta, ctas_per_grp, tid);
      pdl_trigger(args.use_pdl);
      return;
    }
    const int covered_end = min(args.score_width, num_active_pages * kPageSize);
    if (covered_end < args.score_width) {
      fill_neg_inf_range<kThreads>(
          args.logits, args.logits_stride_row, row_base, valid_rows, covered_end, args.score_width,
          cta, ctas_per_grp, tid);
    }
  }

  if (num_active_pages == 0 || cta >= num_active_pages) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const int num_steps = (num_active_pages - cta + ctas_per_grp - 1) / ctas_per_grp;
  const int32_t pt_idx = args.block_table_per_req ? __ldg(args.row_to_req + table_row) : table_row;
  const int32_t* pt_row = args.block_table + static_cast<int64_t>(pt_idx) * args.pt_stride_row;

  // ---------------- Pin Q into MMA B-fragment registers & weights into FP32 registers ----------------
  uint32_t q_reg[kNTilesPerWarp][kKTiles][2];
  float w_even[kNTilesPerWarp];
  float w_odd[kNTilesPerWarp];
  {
    const int col_base_warp = warp_n * kNTilesPerWarp * 8;
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      // Q B-fragment column for this lane: col = col_base_warp + nt * 8 + group_id
      const int q_col = col_base_warp + nt * 8 + group_id;
      const int q_qi = q_col / kHeads;
      const int q_h = q_col % kHeads;
      const bool valid_q = (q_qi < valid_rows);
      const uint8_t* q_ptr =
          valid_q ? (args.q + static_cast<int64_t>(row_base + q_qi) * args.q_stride_row +
                     static_cast<int64_t>(q_h) * args.q_stride_head)
                  : nullptr;
#pragma unroll
      for (int ki = 0; ki < kKTiles; ++ki) {
        if (valid_q) {
          const int off0 = ki * 32 + tid_in_grp * 4;
          const int off1 = off0 + 16;
          q_reg[nt][ki][0] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off0));
          q_reg[nt][ki][1] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off1));
        } else {
          q_reg[nt][ki][0] = 0u;
          q_reg[nt][ki][1] = 0u;
        }
      }

      // Epilogue weights for this lane's MMA D-fragment columns: col0, col0 + 1
      const int w_col0 = col_base_warp + nt * 8 + tid_in_grp * 2;
      const int w_col1 = w_col0 + 1;
      const int w_qi0 = w_col0 / kHeads;
      const int w_h0 = w_col0 % kHeads;
      const int w_qi1 = w_col1 / kHeads;
      const int w_h1 = w_col1 % kHeads;
      w_even[nt] = (w_qi0 < valid_rows)
                       ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi0) * args.w_stride_row + w_h0)
                       : 0.0f;
      w_odd[nt] = (w_qi1 < valid_rows)
                      ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi1) * args.w_stride_row + w_h1)
                      : 0.0f;
    }
  }

  // ---------------- Precompute epilogue lane-to-row routing ----------------
  constexpr int kNTilesPerRow = (kHeads >= 8) ? (kHeads / 8) : 1;
  constexpr int kRowsPerLane = (kHeads == 4) ? kNTilesPerWarp : (kNTilesPerWarp / kNTilesPerRow);
  float* out_row_ptr[kRowsPerLane];
  int32_t out_row_eff_len[kRowsPerLane];
  if constexpr (kHeads == 4) {
    const int half_lane = lane >> 4;  // 0 -> even row, 1 -> odd row
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int qi = (warp_n * kNTilesPerWarp + nt) * 2 + half_lane;
      if (qi < valid_rows) {
        const int r = row_base + qi;
        out_row_ptr[nt] = args.logits + static_cast<int64_t>(r) * args.logits_stride_row;
        out_row_eff_len[nt] = min(max(__ldg(args.context_lens + r), 0), args.score_width);
      } else {
        out_row_ptr[nt] = nullptr;
        out_row_eff_len[nt] = 0;
      }
    }
  } else {
    constexpr int kRowsPerWarp = kNTilesPerWarp / kNTilesPerRow;
#pragma unroll
    for (int rw = 0; rw < kRowsPerWarp; ++rw) {
      const int qi = warp_n * kRowsPerWarp + rw;
      if (qi < valid_rows) {
        const int r = row_base + qi;
        out_row_ptr[rw] = args.logits + static_cast<int64_t>(r) * args.logits_stride_row;
        out_row_eff_len[rw] = min(max(__ldg(args.context_lens + r), 0), args.score_width);
      } else {
        out_row_ptr[rw] = nullptr;
        out_row_eff_len[rw] = 0;
      }
    }
  }

  // ---------------- Async 64-key page loader (keys + scales in 1 commit) ----------------
  auto issue_k_page = [&](int page_idx, int stage_idx) __attribute__((always_inline)) {
    const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * kBytesPerPage);
    const int32_t phys_pg = (page_idx < args.max_pages) ? __ldg(pt_row + page_idx) : -1;
    const bool valid_pg = (phys_pg >= 0 && phys_pg < args.num_pages);
    const uint8_t* page_ptr =
        valid_pg ? (args.k_cache + static_cast<int64_t>(phys_pg) * args.kv_page_stride_bytes)
                 : args.k_cache;
    const int sz = valid_pg ? 16 : 0;
#pragma unroll
    for (int c = 0; c < kChunksPerThread; ++c) {
      cp_async_cg_16b_l2_256(stage_base + cp_smem_off[c], page_ptr + cp_gmem_off[c], sz);
    }
    if (tid < kScaleChunks) {
      cp_async_cg_16b_l2_256(
          stage_base + static_cast<uint32_t>(kKeysBytesPerPage + tid * 16),
          page_ptr + kKeysBytesPerPage + tid * 16,
          sz);
    }
    cp_async_commit();
  };

  // ---------------- Prologue: prime (kStages - 1) pages into flight ----------------
  const int preload_steps = min(kStages - 1, num_steps);
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < preload_steps) {
      issue_k_page(s * ctas_per_grp + cta, s);
    }
  }

  // ---------------- Main Pipelined Loop over 64-key pages ----------------
  for (int step = 0; step < num_steps; ++step) {
    const int cur_stage = step % kStages;
    const int next_step = step + (kStages - 1);
    const int next_stage = next_step % kStages;

    if (next_step < num_steps) {
      issue_k_page(next_step * ctas_per_grp + cta, next_stage);
      cp_async_wait<kStages - 1>();
    } else {
      const int remaining_in_flight = num_steps - 1 - step;
      if (remaining_in_flight <= 0) {
        cp_async_wait<0>();
      } else if constexpr (kStages == 3) {
        if (remaining_in_flight == 1) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<2>();
        }
      } else {
        cp_async_wait<1>();
      }
    }
    __syncthreads();

    // Load this lane's key scale from SMEM before MMA / stage release
    const float* cur_scales =
        reinterpret_cast<const float*>(smem_buf + cur_stage * kBytesPerPage + kKeysBytesPerPage);
    const float k_sc = cur_scales[warp_m * 16 + (lane & 15)];

    // Tensor Core GEMM: [64, 128] x [128, N]^T -> acc[kNTilesPerWarp][4]
    float acc[kNTilesPerWarp][4];
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      acc[nt][0] = 0.0f;
      acc[nt][1] = 0.0f;
      acc[nt][2] = 0.0f;
      acc[nt][3] = 0.0f;
    }

    const uint32_t cur_smem_base = smem_base + static_cast<uint32_t>(cur_stage * kBytesPerPage);
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, cur_smem_base + ldm_off[ki]);
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        mma_m16n8k32_e4m3_f32(
            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
            a0, a1, a2, a3,
            q_reg[nt][ki][0], q_reg[nt][ki][1]);
      }
    }

    // Release cur_stage SMEM before any future cp.async overwrites it
    if (next_step + 1 < num_steps) {
      __syncthreads();
    }

    // ---------------- Epilogue: ReLU + Weighted Head-Sum + K-Scale + Coalesced STG ----------------
    const int page_idx = step * ctas_per_grp + cta;
    const int pos_out = page_idx * kPageSize + warp_m * 16 + (lane & 15);
    const bool is_odd = (lane & 1) != 0;

    if constexpr (kHeads == 4) {
      // 2 query rows per n8 tile, 2 shuffles total, 16-lane coalesced STG.E for BOTH rows!
      const int src_lane = ((lane & 7) << 2) | ((lane >> 4) << 1) | ((lane >> 3) & 1);
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        const float s0 = fmaf(fmaxf(acc[nt][0], 0.0f), w_even[nt], fmaxf(acc[nt][1], 0.0f) * w_odd[nt]);
        const float s1 = fmaf(fmaxf(acc[nt][2], 0.0f), w_even[nt], fmaxf(acc[nt][3], 0.0f) * w_odd[nt]);
        const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
        const float val = __shfl_sync(0xffffffffu, sum, src_lane) * k_sc;
        float* rp = out_row_ptr[nt];
        if constexpr (kCleanLogits) {
          if (rp != nullptr && pos_out < args.score_width) {
            rp[pos_out] = (pos_out < out_row_eff_len[nt]) ? val : -INFINITY;
          }
        } else {
          if (pos_out < out_row_eff_len[nt]) {
            rp[pos_out] = val;
          }
        }
      }
    } else {
      // H == 8 or H == 16: full row inside one warp, 3 shuffles, 16-lane coalesced STG.E
      constexpr int kRowsPerWarp = kNTilesPerWarp / kNTilesPerRow;
      const int src_lane = ((lane & 7) << 2) | ((lane >> 3) & 1);
#pragma unroll
      for (int rw = 0; rw < kRowsPerWarp; ++rw) {
        float s0 = 0.0f;
        float s1 = 0.0f;
#pragma unroll
        for (int t = 0; t < kNTilesPerRow; ++t) {
          const int nt = rw * kNTilesPerRow + t;
          s0 = fmaf(fmaxf(acc[nt][0], 0.0f), w_even[nt], s0);
          s0 = fmaf(fmaxf(acc[nt][1], 0.0f), w_odd[nt], s0);
          s1 = fmaf(fmaxf(acc[nt][2], 0.0f), w_even[nt], s1);
          s1 = fmaf(fmaxf(acc[nt][3], 0.0f), w_odd[nt], s1);
        }
        float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        const float val = __shfl_sync(0xffffffffu, sum, src_lane) * k_sc;
        if (lane < 16) {
          float* rp = out_row_ptr[rw];
          if constexpr (kCleanLogits) {
            if (rp != nullptr && pos_out < args.score_width) {
              rp[pos_out] = (pos_out < out_row_eff_len[rw]) ? val : -INFINITY;
            }
          } else {
            if (pos_out < out_row_eff_len[rw]) {
              rp[pos_out] = val;
            }
          }
        }
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Kernel 2: Paged Prefill (BQ = 128 / H, BN = 64, multi-request row_to_req safe)
// ============================================================================
//
// 2 M-warps x 4 N-warps = 256 threads/CTA, kMTilesPerWarp = 2 (32 keys/warp),
// kNTilesPerWarp = 4 (32 cols/warp).
//   H=4  -> BQ=32 (32x K reuse!)
//   H=8  -> BQ=16 (16x K reuse!)
//   H=16 -> BQ=8  (8x  K reuse!)
// Handles both single-request CTAs (1 pass, zero overhead) and CTAs straddling
// multiple requests in a batch (loops over distinct req_ids in the CTA).

template <int kHeads, int kStages, bool kCleanLogits>
__global__ void __launch_bounds__(256, 2)
sparse_mqa_indexer_paged_prefill_kernel(const __grid_constant__ PagedIndexerArgs args) {
  static_assert(kHeads == 4 || kHeads == 8 || kHeads == 16, "kHeads must be 4, 8, or 16");
  static_assert(kStages == 2 || kStages == 3, "kStages must be 2 or 3");

  constexpr int kMWarps = 2;
  constexpr int kNWarps = 4;
  constexpr int kThreads = 32 * kMWarps * kNWarps;  // 256
  constexpr int kCols = 128;
  constexpr int kBlockQ = kCols / kHeads;           // 32, 16, or 8
  constexpr int kMTilesPerWarp = (kPageSize / 16) / kMWarps;  // 2
  constexpr int kNTilesPerWarp = (kCols / 8) / kNWarps;       // 4
  constexpr int kChunksPerThread = kTotalKeyChunks / kThreads;  // 2

  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int key_splits = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id % kMWarps;  // 0..1
  const int warp_n = warp_id / kMWarps;  // 0..3
  const int group_id = lane >> 2;        // 0..7
  const int tid_in_grp = lane & 3;       // 0..3
  const int row_base = bx * kBlockQ;

  extern __shared__ __align__(128) uint8_t smem_buf[];
  const uint32_t smem_base = smem_u32addr(smem_buf);

  int cp_gmem_off[kChunksPerThread];
  uint32_t cp_smem_off[kChunksPerThread];
  {
    const int chunk_col = tid & (kChunksPerRow - 1);
    const int rows_per_iter = kThreads / kChunksPerRow;
    const int row0 = tid / kChunksPerRow;
#pragma unroll
    for (int c = 0; c < kChunksPerThread; ++c) {
      const int r = row0 + c * rows_per_iter;
      const int sw_c = swizzle_128b(r, chunk_col);
      cp_gmem_off[c] = r * kRowBytes + chunk_col * 16;
      cp_smem_off[c] = static_cast<uint32_t>(r * kRowBytes + sw_c * 16);
    }
  }

  uint32_t ldm_off[kKTiles];
  {
    const int r_in_page = (warp_m * kMTilesPerWarp) * 16 + (lane & 15);
    const int half_k = lane >> 4;
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      const int c_chunk = ki * 2 + half_k;
      const int sw_c = swizzle_128b(r_in_page, c_chunk);
      ldm_off[ki] = static_cast<uint32_t>(r_in_page * kRowBytes + sw_c * 16);
    }
  }

  pdl_wait(args.use_pdl);

  const int valid_rows = min(kBlockQ, args.num_rows - row_base);
  if (valid_rows <= 0) {
    pdl_trigger(args.use_pdl);
    return;
  }

  // ---------------- Pin Q & per-head weights permanently in registers ----------------
  uint32_t q_reg[kNTilesPerWarp][kKTiles][2];
  float w_even[kNTilesPerWarp];
  float w_odd[kNTilesPerWarp];
  {
    const int col_base_warp = warp_n * kNTilesPerWarp * 8;
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int q_col = col_base_warp + nt * 8 + group_id;
      const int q_qi = q_col / kHeads;
      const int q_h = q_col % kHeads;
      const bool valid_q = (q_qi < valid_rows);
      const uint8_t* q_ptr =
          valid_q ? (args.q + static_cast<int64_t>(row_base + q_qi) * args.q_stride_row +
                     static_cast<int64_t>(q_h) * args.q_stride_head)
                  : nullptr;
#pragma unroll
      for (int ki = 0; ki < kKTiles; ++ki) {
        if (valid_q) {
          const int off0 = ki * 32 + tid_in_grp * 4;
          const int off1 = off0 + 16;
          q_reg[nt][ki][0] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off0));
          q_reg[nt][ki][1] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off1));
        } else {
          q_reg[nt][ki][0] = 0u;
          q_reg[nt][ki][1] = 0u;
        }
      }

      const int w_col0 = col_base_warp + nt * 8 + tid_in_grp * 2;
      const int w_col1 = w_col0 + 1;
      const int w_qi0 = w_col0 / kHeads;
      const int w_h0 = w_col0 % kHeads;
      const int w_qi1 = w_col1 / kHeads;
      const int w_h1 = w_col1 % kHeads;
      w_even[nt] = (w_qi0 < valid_rows)
                       ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi0) * args.w_stride_row + w_h0)
                       : 0.0f;
      w_odd[nt] = (w_qi1 < valid_rows)
                      ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi1) * args.w_stride_row + w_h1)
                      : 0.0f;
    }
  }

  // ---------------- Precompute epilogue lane-to-row routing ----------------
  constexpr int kNTilesPerRow = (kHeads >= 8) ? (kHeads / 8) : 1;
  constexpr int kRowsPerLane = (kHeads == 4) ? kNTilesPerWarp : (kNTilesPerWarp / kNTilesPerRow);
  float* out_row_ptr[kRowsPerLane];
  int32_t out_row_eff_len[kRowsPerLane];
  int out_row_qi[kRowsPerLane];
  if constexpr (kHeads == 4) {
    const int half_lane = lane >> 4;
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int qi = (warp_n * kNTilesPerWarp + nt) * 2 + half_lane;
      out_row_qi[nt] = qi;
      if (qi < valid_rows) {
        const int r = row_base + qi;
        out_row_ptr[nt] = args.logits + static_cast<int64_t>(r) * args.logits_stride_row;
        out_row_eff_len[nt] = min(max(__ldg(args.context_lens + r), 0), args.score_width);
      } else {
        out_row_ptr[nt] = nullptr;
        out_row_eff_len[nt] = 0;
      }
    }
  } else {
    constexpr int kRowsPerWarp = kNTilesPerWarp / kNTilesPerRow;
#pragma unroll
    for (int rw = 0; rw < kRowsPerWarp; ++rw) {
      const int qi = warp_n * kRowsPerWarp + rw;
      out_row_qi[rw] = qi;
      if (qi < valid_rows) {
        const int r = row_base + qi;
        out_row_ptr[rw] = args.logits + static_cast<int64_t>(r) * args.logits_stride_row;
        out_row_eff_len[rw] = min(max(__ldg(args.context_lens + r), 0), args.score_width);
      } else {
        out_row_ptr[rw] = nullptr;
        out_row_eff_len[rw] = 0;
      }
    }
  }

  // ---------------- Partition CTA rows by request ID (1 pass for 99.9% of CTAs!) ----------------
  const int32_t lane_req =
      (lane < valid_rows)
          ? (args.row_to_req != nullptr ? __ldg(args.row_to_req + row_base + lane)
                                        : ((row_base + lane) / args.group_rows))
          : -1;
  const int32_t lane_cl =
      (lane < valid_rows) ? min(max(__ldg(args.context_lens + row_base + lane), 0), args.score_width) : -1;
  uint32_t pending = (valid_rows == 32) ? 0xffffffffu : ((1u << valid_rows) - 1u);

  while (pending != 0u) {
    const int first_qi = __ffs(pending) - 1;
    const int32_t cur_req = __shfl_sync(0xffffffffu, lane_req, first_qi);
    const uint32_t cur_req_mask =
        __ballot_sync(0xffffffffu, (lane < valid_rows) && (lane_req == cur_req));
    pending &= ~cur_req_mask;

    // Warp-parallel argmax of context_lens among rows in cur_req_mask
    int32_t best_cl = ((cur_req_mask >> lane) & 1u) ? lane_cl : -1;
    int32_t best_row = ((cur_req_mask >> lane) & 1u) ? (row_base + lane) : row_base;
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      const int32_t o_cl = __shfl_xor_sync(0xffffffffu, best_cl, offset);
      const int32_t o_row = __shfl_xor_sync(0xffffffffu, best_row, offset);
      if (o_cl > best_cl) {
        best_cl = o_cl;
        best_row = o_row;
      }
    }

    const int32_t max_ctx_len = max(best_cl, 0);
    const int num_active_pages = min((max_ctx_len + kPageSize - 1) >> 6, args.max_pages);

    if constexpr (kCleanLogits) {
      if (num_active_pages == 0) {
        fill_neg_inf_range_masked<kThreads>(
            args.logits, args.logits_stride_row, row_base, valid_rows, cur_req_mask,
            0, args.score_width, by, key_splits, tid);
        continue;
      }
      const int covered_end = min(args.score_width, num_active_pages * kPageSize);
      if (covered_end < args.score_width) {
        fill_neg_inf_range_masked<kThreads>(
            args.logits, args.logits_stride_row, row_base, valid_rows, cur_req_mask,
            covered_end, args.score_width, by, key_splits, tid);
      }
    }

    if (num_active_pages == 0) {
      continue;
    }

    // Balanced page partition across key_splits CTAs
    const int base_pages = num_active_pages / key_splits;
    const int rem_pages = num_active_pages % key_splits;
    const int page_begin = by * base_pages + min(by, rem_pages);
    const int page_count = base_pages + (by < rem_pages ? 1 : 0);
    if (page_count <= 0) {
      continue;
    }

    const int32_t pt_idx = args.block_table_per_req ? cur_req : best_row;
    const int32_t* pt_row = args.block_table + static_cast<int64_t>(pt_idx) * args.pt_stride_row;

    auto issue_k_page = [&](int page_idx, int stage_idx) __attribute__((always_inline)) {
      const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * kBytesPerPage);
      const int32_t phys_pg = (page_idx < args.max_pages) ? __ldg(pt_row + page_idx) : -1;
      const bool valid_pg = (phys_pg >= 0 && phys_pg < args.num_pages);
      const uint8_t* page_ptr =
          valid_pg ? (args.k_cache + static_cast<int64_t>(phys_pg) * args.kv_page_stride_bytes)
                   : args.k_cache;
      const int sz = valid_pg ? 16 : 0;
#pragma unroll
      for (int c = 0; c < kChunksPerThread; ++c) {
        cp_async_cg_16b_l2_256(stage_base + cp_smem_off[c], page_ptr + cp_gmem_off[c], sz);
      }
      if (tid < kScaleChunks) {
        cp_async_cg_16b_l2_256(
            stage_base + static_cast<uint32_t>(kKeysBytesPerPage + tid * 16),
            page_ptr + kKeysBytesPerPage + tid * 16,
            sz);
      }
      cp_async_commit();
    };

    const int preload_steps = min(kStages - 1, page_count);
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
      if (s < preload_steps) {
        issue_k_page(page_begin + s, s);
      }
    }

    for (int step = 0; step < page_count; ++step) {
      const int cur_stage = step % kStages;
      const int next_step = step + (kStages - 1);
      const int next_stage = next_step % kStages;

      if (next_step < page_count) {
        issue_k_page(page_begin + next_step, next_stage);
        cp_async_wait<kStages - 1>();
      } else {
        const int remaining_in_flight = page_count - 1 - step;
        if (remaining_in_flight <= 0) {
          cp_async_wait<0>();
        } else if constexpr (kStages == 3) {
          if (remaining_in_flight == 1) {
            cp_async_wait<1>();
          } else {
            cp_async_wait<2>();
          }
        } else {
          cp_async_wait<1>();
        }
      }
      __syncthreads();

      const float* cur_scales =
          reinterpret_cast<const float*>(smem_buf + cur_stage * kBytesPerPage + kKeysBytesPerPage);
      float k_sc[kMTilesPerWarp];
#pragma unroll
      for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
        k_sc[mt] = cur_scales[(warp_m * kMTilesPerWarp + mt) * 16 + (lane & 15)];
      }

      float acc[kMTilesPerWarp][kNTilesPerWarp][4];
#pragma unroll
      for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
          acc[mt][nt][0] = 0.0f;
          acc[mt][nt][1] = 0.0f;
          acc[mt][nt][2] = 0.0f;
          acc[mt][nt][3] = 0.0f;
        }
      }

      const uint32_t cur_smem_base = smem_base + static_cast<uint32_t>(cur_stage * kBytesPerPage);
#pragma unroll
      for (int ki = 0; ki < kKTiles; ++ki) {
        const uint32_t ki_base = cur_smem_base + ldm_off[ki];
#pragma unroll
        for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, ki_base + static_cast<uint32_t>(mt * 16 * kRowBytes));
#pragma unroll
          for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            mma_m16n8k32_e4m3_f32(
                acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                a0, a1, a2, a3,
                q_reg[nt][ki][0], q_reg[nt][ki][1]);
          }
        }
      }

      if (next_step + 1 < page_count) {
        __syncthreads();
      }

      const int page_idx = page_begin + step;
      const int warp_pos_base = page_idx * kPageSize + (warp_m * kMTilesPerWarp) * 16;
      const bool is_odd = (lane & 1) != 0;

      if constexpr (kHeads == 4) {
        const int src_lane = ((lane & 7) << 2) | ((lane >> 4) << 1) | ((lane >> 3) & 1);
#pragma unroll
        for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
          const int pos_out = warp_pos_base + mt * 16 + (lane & 15);
          const float sc = k_sc[mt];
#pragma unroll
          for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const float s0 =
                fmaf(fmaxf(acc[mt][nt][0], 0.0f), w_even[nt], fmaxf(acc[mt][nt][1], 0.0f) * w_odd[nt]);
            const float s1 =
                fmaf(fmaxf(acc[mt][nt][2], 0.0f), w_even[nt], fmaxf(acc[mt][nt][3], 0.0f) * w_odd[nt]);
            const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
            const float val = __shfl_sync(0xffffffffu, sum, src_lane) * sc;
            const bool active = ((cur_req_mask >> out_row_qi[nt]) & 1u) != 0u;
            if (active) {
              float* rp = out_row_ptr[nt];
              if constexpr (kCleanLogits) {
                if (pos_out < args.score_width) {
                  rp[pos_out] = (pos_out < out_row_eff_len[nt]) ? val : -INFINITY;
                }
              } else {
                if (pos_out < out_row_eff_len[nt]) {
                  rp[pos_out] = val;
                }
              }
            }
          }
        }
      } else {
        constexpr int kRowsPerWarp = kNTilesPerWarp / kNTilesPerRow;
        const int src_lane = ((lane & 7) << 2) | ((lane >> 3) & 1);
#pragma unroll
        for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
          const int pos_out = warp_pos_base + mt * 16 + (lane & 15);
          const float sc = k_sc[mt];
#pragma unroll
          for (int rw = 0; rw < kRowsPerWarp; ++rw) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int t = 0; t < kNTilesPerRow; ++t) {
              const int nt = rw * kNTilesPerRow + t;
              s0 = fmaf(fmaxf(acc[mt][nt][0], 0.0f), w_even[nt], s0);
              s0 = fmaf(fmaxf(acc[mt][nt][1], 0.0f), w_odd[nt], s0);
              s1 = fmaf(fmaxf(acc[mt][nt][2], 0.0f), w_even[nt], s1);
              s1 = fmaf(fmaxf(acc[mt][nt][3], 0.0f), w_odd[nt], s1);
            }
            float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            const float val = __shfl_sync(0xffffffffu, sum, src_lane) * sc;
            const bool active = ((cur_req_mask >> out_row_qi[rw]) & 1u) != 0u;
            if (lane < 16 && active) {
              float* rp = out_row_ptr[rw];
              if constexpr (kCleanLogits) {
                if (pos_out < args.score_width) {
                  rp[pos_out] = (pos_out < out_row_eff_len[rw]) ? val : -INFINITY;
                }
              } else {
                if (pos_out < out_row_eff_len[rw]) {
                  rp[pos_out] = val;
                }
              }
            }
          }
        }
      }
    }

    if (pending != 0u) {
      __syncthreads();
    }
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Kernel 3: Ragged / Packed Prefill (drop-in for deep_gemm.fp8_mqa_logits)
// ============================================================================
//
// Scores contiguous packed keys (k_fp8 [K, 128], k_scales [K]) against queries
// q [M, H, 128] with per-row visible key window [starts[r], ends[r]).
// Supports two CTA shapes via kNWarps:
//   - kNWarps = 8 (512 threads, H=4, M >= 64): BQ=64 x BN=64 (256x64 TC tile = 512 FLOP/B on K,
//     2x higher K reuse, 1 cp.async.16B per thread with zero loader loop).
//   - kNWarps = 4 (256 threads, H in {4, 8, 16}): BQ=128/H x BN=64 (128x64 TC tile).
// Microarchitecture optimizations (SM120/SM121):
//   - 4-stage circular cp.async K pipeline (32 KB SMEM) with ONLY ONE __syncthreads() per
//     64-key tile (cuts barrier overhead in half & overlaps cp.async with MMA + epilogue).
//   - ldmatrix_x4 / mma register double-buffering (only 4 extra regs, hides LDSM latency).
//   - Interior unpredicated epilogue fast path (eliminates per-row range branches on >99%
//     of causal long-context tiles).
//   - L2-preserving streaming stores (st.global.cs.f32) when output > 64 MB so a 320K K
//     tensor (40 MB) stays 100% resident in RTX PRO 6000's 128 MB L2 cache!

template <int kHeads, int kNWarps, bool kCleanLogits, bool kStreamStore>
__global__ void __launch_bounds__(64 * kNWarps, (kNWarps == 8) ? 1 : 2)
sparse_mqa_indexer_ragged_prefill_kernel(const __grid_constant__ RaggedIndexerArgs args) {
  static_assert(kHeads == 4 || kHeads == 8 || kHeads == 16, "kHeads must be 4, 8, or 16");
  static_assert(kNWarps == 4 || kNWarps == 8, "kNWarps must be 4 or 8");

  constexpr int kMWarps = 2;
  constexpr int kStages = 4;
  constexpr int kThreads = 32 * kMWarps * kNWarps;              // 256 or 512
  constexpr int kBlockN = 64;
  constexpr int kNTilesPerWarp = 4;
  constexpr int kCols = kNWarps * kNTilesPerWarp * 8;           // 128 or 256
  constexpr int kBlockQ = kCols / kHeads;                       // 64, 32, 16, or 8
  constexpr int kStageBytes = kBlockN * kRowBytes;              // 8192 B
  constexpr int kMTilesPerWarp = (kBlockN / 16) / kMWarps;      // 2
  constexpr int kChunksPerThread = kTotalKeyChunks / kThreads;  // 2 or 1

  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int key_splits = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id % kMWarps;  // 0..1
  const int warp_n = warp_id / kMWarps;  // 0..3 or 0..7
  const int group_id = lane >> 2;        // 0..7
  const int tid_in_grp = lane & 3;       // 0..3
  const int row_base = bx * kBlockQ;

  extern __shared__ __align__(128) uint8_t smem_buf[];
  const uint32_t smem_base = smem_u32addr(smem_buf);

  int cp_row_in_tile[kChunksPerThread];
  const int cp_byte_in_row = (tid & (kChunksPerRow - 1)) * 16;
  uint32_t cp_smem_off[kChunksPerThread];
  {
    const int chunk_col = tid & (kChunksPerRow - 1);
    const int rows_per_iter = kThreads / kChunksPerRow;
    const int row0 = tid / kChunksPerRow;
#pragma unroll
    for (int c = 0; c < kChunksPerThread; ++c) {
      const int r = row0 + c * rows_per_iter;
      cp_row_in_tile[c] = r;
      const int sw_c = swizzle_128b(r, chunk_col);
      cp_smem_off[c] = static_cast<uint32_t>(r * kRowBytes + sw_c * 16);
    }
  }

  uint32_t ldm_off[kKTiles];
  {
    const int r_in_tile = (warp_m * kMTilesPerWarp) * 16 + (lane & 15);
    const int half_k = lane >> 4;
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      const int c_chunk = ki * 2 + half_k;
      const int sw_c = swizzle_128b(r_in_tile, c_chunk);
      ldm_off[ki] = static_cast<uint32_t>(r_in_tile * kRowBytes + sw_c * 16);
    }
  }

  pdl_wait(args.use_pdl);

  const int valid_rows = min(kBlockQ, args.num_rows - row_base);
  if (valid_rows <= 0) {
    pdl_trigger(args.use_pdl);
    return;
  }

  // ---------------- Warp-parallel start/end bounds reduction (supports kBlockQ up to 64) ----------------
  int32_t start_min = args.num_keys;
  int32_t end_max = 0;
  int32_t start_max = 0;
  int32_t end_min = args.num_keys;
  {
#pragma unroll
    for (int qi = lane; qi < kBlockQ; qi += 32) {
      if (qi < valid_rows) {
        const int32_t s = max(0, min(__ldg(args.starts + row_base + qi), args.num_keys));
        const int32_t e = max(0, min(__ldg(args.ends + row_base + qi), args.num_keys));
        start_max = max(start_max, s);
        end_min = min(end_min, e);
        if (e > s) {
          start_min = min(start_min, s);
          end_max = max(end_max, e);
        }
      }
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      start_min = min(start_min, __shfl_xor_sync(0xffffffffu, start_min, offset));
      end_max = max(end_max, __shfl_xor_sync(0xffffffffu, end_max, offset));
      start_max = max(start_max, __shfl_xor_sync(0xffffffffu, start_max, offset));
      end_min = min(end_min, __shfl_xor_sync(0xffffffffu, end_min, offset));
    }
  }

  const bool full_q_block = (valid_rows == kBlockQ);
  const int num_tiles = (end_max > start_min) ? ((end_max - start_min + kBlockN - 1) / kBlockN) : 0;

  if constexpr (kCleanLogits) {
    if (num_tiles == 0) {
      fill_neg_inf_range<kThreads>(
          args.logits, args.logits_stride_row, row_base, valid_rows, 0, args.width,
          by, key_splits, tid);
      pdl_trigger(args.use_pdl);
      return;
    }
    const int aligned_end = min(args.width, start_min + num_tiles * kBlockN);
    fill_neg_inf_range<kThreads>(
        args.logits, args.logits_stride_row, row_base, valid_rows, 0, start_min,
        by, key_splits, tid);
    fill_neg_inf_range<kThreads>(
        args.logits, args.logits_stride_row, row_base, valid_rows, aligned_end, args.width,
        by, key_splits, tid);
  } else {
    if (num_tiles == 0) {
      pdl_trigger(args.use_pdl);
      return;
    }
  }

  // Balanced key-tile partition across key_splits CTAs
  const int base_tiles = num_tiles / key_splits;
  const int rem_tiles = num_tiles % key_splits;
  const int tile_begin = by * base_tiles + min(by, rem_tiles);
  const int tile_count = base_tiles + (by < rem_tiles ? 1 : 0);
  if (tile_count <= 0) {
    pdl_trigger(args.use_pdl);
    return;
  }

  // ---------------- Pin Q & per-head weights permanently in registers ----------------
  uint32_t q_reg[kNTilesPerWarp][kKTiles][2];
  float w_even[kNTilesPerWarp];
  float w_odd[kNTilesPerWarp];
  {
    const int col_base_warp = warp_n * kNTilesPerWarp * 8;
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int q_col = col_base_warp + nt * 8 + group_id;
      const int q_qi = q_col / kHeads;
      const int q_h = q_col % kHeads;
      const bool valid_q = (q_qi < valid_rows);
      const uint8_t* q_ptr =
          valid_q ? (args.q + static_cast<int64_t>(row_base + q_qi) * args.q_stride_row +
                     static_cast<int64_t>(q_h) * args.q_stride_head)
                  : nullptr;
#pragma unroll
      for (int ki = 0; ki < kKTiles; ++ki) {
        if (valid_q) {
          const int off0 = ki * 32 + tid_in_grp * 4;
          const int off1 = off0 + 16;
          q_reg[nt][ki][0] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off0));
          q_reg[nt][ki][1] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off1));
        } else {
          q_reg[nt][ki][0] = 0u;
          q_reg[nt][ki][1] = 0u;
        }
      }

      const int w_col0 = col_base_warp + nt * 8 + tid_in_grp * 2;
      const int w_col1 = w_col0 + 1;
      const int w_qi0 = w_col0 / kHeads;
      const int w_h0 = w_col0 % kHeads;
      const int w_qi1 = w_col1 / kHeads;
      const int w_h1 = w_col1 % kHeads;
      w_even[nt] = (w_qi0 < valid_rows)
                       ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi0) * args.w_stride_row + w_h0)
                       : 0.0f;
      w_odd[nt] = (w_qi1 < valid_rows)
                      ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi1) * args.w_stride_row + w_h1)
                      : 0.0f;
    }
  }

  // ---------------- Precompute epilogue per-row metadata in registers ----------------
  constexpr int kNTilesPerRow = (kHeads >= 8) ? (kHeads / 8) : 1;
  constexpr int kRowsPerLane = (kHeads == 4) ? kNTilesPerWarp : (kNTilesPerWarp / kNTilesPerRow);
  float* out_row_ptr[kRowsPerLane];
  int32_t row_s[kRowsPerLane];
  int32_t row_e[kRowsPerLane];
  if constexpr (kHeads == 4) {
    const int half_lane = lane >> 4;
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int qi = (warp_n * kNTilesPerWarp + nt) * 2 + half_lane;
      if (qi < valid_rows) {
        const int r = row_base + qi;
        out_row_ptr[nt] = args.logits + static_cast<int64_t>(r) * args.logits_stride_row;
        row_s[nt] = max(0, min(__ldg(args.starts + r), args.num_keys));
        row_e[nt] = max(row_s[nt], min(__ldg(args.ends + r), args.num_keys));
      } else {
        out_row_ptr[nt] = nullptr;
        row_s[nt] = 0;
        row_e[nt] = 0;
      }
    }
  } else {
    constexpr int kRowsPerWarp = kNTilesPerWarp / kNTilesPerRow;
#pragma unroll
    for (int rw = 0; rw < kRowsPerWarp; ++rw) {
      const int qi = warp_n * kRowsPerWarp + rw;
      if (qi < valid_rows) {
        const int r = row_base + qi;
        out_row_ptr[rw] = args.logits + static_cast<int64_t>(r) * args.logits_stride_row;
        row_s[rw] = max(0, min(__ldg(args.starts + r), args.num_keys));
        row_e[rw] = max(row_s[rw], min(__ldg(args.ends + r), args.num_keys));
      } else {
        out_row_ptr[rw] = nullptr;
        row_s[rw] = 0;
        row_e[rw] = 0;
      }
    }
  }

  // ---------------- Async K-tile loader (unpredicated interior fast path) ----------------
  const uint8_t* k_base_col = args.k + cp_byte_in_row;
  auto issue_k_tile = [&](int key_base, int stage_idx) __attribute__((always_inline)) {
    const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * kStageBytes);
    if (key_base + kBlockN <= args.num_keys) {
      const uint8_t* tile_k_ptr = k_base_col + static_cast<int64_t>(key_base) * args.k_stride_row;
#pragma unroll
      for (int c = 0; c < kChunksPerThread; ++c) {
        cp_async_cg_16b_l2_256_full(
            stage_base + cp_smem_off[c],
            tile_k_ptr + static_cast<int64_t>(cp_row_in_tile[c]) * args.k_stride_row);
      }
    } else {
#pragma unroll
      for (int c = 0; c < kChunksPerThread; ++c) {
        const int key_idx = key_base + cp_row_in_tile[c];
        const bool valid = (key_idx < args.num_keys);
        const uint8_t* src_ptr =
            valid ? (k_base_col + static_cast<int64_t>(key_idx) * args.k_stride_row) : args.k;
        cp_async_cg_16b_l2_256(stage_base + cp_smem_off[c], src_ptr, valid ? 16 : 0);
      }
    }
    cp_async_commit();
  };

  // ---------------- Prologue: prime (kStages - 1 = 3) commit groups ----------------
  // Empty commit groups keep the exact in-flight group count = 3 so cp_async_wait<2>()
  // ALWAYS waits for exact group `step` with a single __syncthreads() per tile!
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < tile_count) {
      issue_k_tile(start_min + (tile_begin + s) * kBlockN, s);
    } else {
      cp_async_commit();
    }
  }

  // ---------------- Main 1-Barrier Circular-Pipelined Loop over 64-key tiles ----------------
  for (int step = 0; step < tile_count; ++step) {
    const int cur_stage = step & 3;
    cp_async_wait<kStages - 2>();  // wait until <= 2 groups remain -> cur_stage is complete
    __syncthreads();               // SINGLE barrier/tile: cur_stage ready AND prev_stage free!

    const int pf_step = step + (kStages - 1);
    if (pf_step < tile_count) {
      issue_k_tile(start_min + (tile_begin + pf_step) * kBlockN, pf_step & 3);
    } else {
      cp_async_commit();
    }

    // Issue k_scale __ldg loads BEFORE the MMA loop so latency hides behind 32 MMAs!
    const int key_base = start_min + (tile_begin + step) * kBlockN;
    const int warp_key_base = key_base + (warp_m * kMTilesPerWarp) * 16;
    float k_sc[kMTilesPerWarp];
#pragma unroll
    for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
      const int k_idx = warp_key_base + mt * 16 + (lane & 15);
      k_sc[mt] = (k_idx < args.num_keys) ? __ldg(args.k_scales + k_idx) : 0.0f;
    }

    float acc[kMTilesPerWarp][kNTilesPerWarp][4];
#pragma unroll
    for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        acc[mt][nt][0] = 0.0f;
        acc[mt][nt][1] = 0.0f;
        acc[mt][nt][2] = 0.0f;
        acc[mt][nt][3] = 0.0f;
      }
    }

    // Double-buffered ldmatrix_x4 / mma loop (only 4 extra regs, hides LDSM latency!)
    static_assert(kMTilesPerWarp == 2, "double-buffered ldmatrix assumes kMTilesPerWarp == 2");
    const uint32_t cur_smem_base = smem_base + static_cast<uint32_t>(cur_stage * kStageBytes);
    uint32_t a0_cur, a1_cur, a2_cur, a3_cur;
    uint32_t a0_nxt, a1_nxt, a2_nxt, a3_nxt;
    ldmatrix_x4(a0_cur, a1_cur, a2_cur, a3_cur, cur_smem_base + ldm_off[0]);
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      const uint32_t ki_base = cur_smem_base + ldm_off[ki];
      ldmatrix_x4(a0_nxt, a1_nxt, a2_nxt, a3_nxt, ki_base + static_cast<uint32_t>(16 * kRowBytes));
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        mma_m16n8k32_e4m3_f32(
            acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
            a0_cur, a1_cur, a2_cur, a3_cur,
            q_reg[nt][ki][0], q_reg[nt][ki][1]);
      }
      if (ki + 1 < kKTiles) {
        ldmatrix_x4(a0_cur, a1_cur, a2_cur, a3_cur, cur_smem_base + ldm_off[ki + 1]);
      }
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        mma_m16n8k32_e4m3_f32(
            acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
            a0_nxt, a1_nxt, a2_nxt, a3_nxt,
            q_reg[nt][ki][0], q_reg[nt][ki][1]);
      }
    }

    const bool is_odd = (lane & 1) != 0;
    const bool interior = full_q_block && (key_base >= start_max) && (key_base + kBlockN <= end_min);

    if constexpr (kHeads == 4) {
      const int src_lane = ((lane & 7) << 2) | ((lane >> 4) << 1) | ((lane >> 3) & 1);
      if (interior) {
        // Full 128-byte (32-lane) coalesced streaming stores per query row:
        // combine mt=0 (keys 0..15) and mt=1 (keys 16..31) via a single shfl_xor(16)
        // so all 32 lanes write one contiguous 128B cache line to row_even then row_odd.
        const bool hi_half = (lane >= 16);
        const int col_out = warp_key_base + lane;
#pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
          const float s0_0 =
              fmaf(fmaxf(acc[0][nt][0], 0.0f), w_even[nt], fmaxf(acc[0][nt][1], 0.0f) * w_odd[nt]);
          const float s1_0 =
              fmaf(fmaxf(acc[0][nt][2], 0.0f), w_even[nt], fmaxf(acc[0][nt][3], 0.0f) * w_odd[nt]);
          const float sum0 = (is_odd ? s1_0 : s0_0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0_0 : s1_0, 1);
          const float val0 = __shfl_sync(0xffffffffu, sum0, src_lane) * k_sc[0];

          const float s0_1 =
              fmaf(fmaxf(acc[1][nt][0], 0.0f), w_even[nt], fmaxf(acc[1][nt][1], 0.0f) * w_odd[nt]);
          const float s1_1 =
              fmaf(fmaxf(acc[1][nt][2], 0.0f), w_even[nt], fmaxf(acc[1][nt][3], 0.0f) * w_odd[nt]);
          const float sum1 = (is_odd ? s1_1 : s0_1) + __shfl_xor_sync(0xffffffffu, is_odd ? s0_1 : s1_1, 1);
          const float val1 = __shfl_sync(0xffffffffu, sum1, src_lane) * k_sc[1];

          const float swap_v = __shfl_xor_sync(0xffffffffu, hi_half ? val0 : val1, 16);
          const float out_e = hi_half ? swap_v : val0;
          const float out_o = hi_half ? val1 : swap_v;

          const int qi_even = (warp_n * kNTilesPerWarp + nt) * 2;
          float* rp_even = args.logits + static_cast<int64_t>(row_base + qi_even) * args.logits_stride_row;
          store_logit_f32<kStreamStore>(rp_even + col_out, out_e);
          store_logit_f32<kStreamStore>(rp_even + args.logits_stride_row + col_out, out_o);
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
          const int key_idx = warp_key_base + mt * 16 + (lane & 15);
          const float sc = k_sc[mt];
#pragma unroll
          for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const float s0 =
                fmaf(fmaxf(acc[mt][nt][0], 0.0f), w_even[nt], fmaxf(acc[mt][nt][1], 0.0f) * w_odd[nt]);
            const float s1 =
                fmaf(fmaxf(acc[mt][nt][2], 0.0f), w_even[nt], fmaxf(acc[mt][nt][3], 0.0f) * w_odd[nt]);
            const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
            const float val = __shfl_sync(0xffffffffu, sum, src_lane) * sc;
            float* rp = out_row_ptr[nt];
            if constexpr (kCleanLogits) {
              if (rp != nullptr && key_idx < args.width) {
                store_logit_f32<kStreamStore>(
                    rp + key_idx, (key_idx >= row_s[nt] && key_idx < row_e[nt]) ? val : -INFINITY);
              }
            } else {
              if (rp != nullptr && key_idx >= row_s[nt] && key_idx < row_e[nt]) {
                store_logit_f32<kStreamStore>(rp + key_idx, val);
              }
            }
          }
        }
      }
    } else {
      constexpr int kRowsPerWarp = kNTilesPerWarp / kNTilesPerRow;
      const int src_lane = ((lane & 7) << 2) | ((lane >> 3) & 1);
      if (interior) {
#pragma unroll
        for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
          const int key_idx = warp_key_base + mt * 16 + (lane & 15);
          const float sc = k_sc[mt];
#pragma unroll
          for (int rw = 0; rw < kRowsPerWarp; ++rw) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int t = 0; t < kNTilesPerRow; ++t) {
              const int nt = rw * kNTilesPerRow + t;
              s0 = fmaf(fmaxf(acc[mt][nt][0], 0.0f), w_even[nt], s0);
              s0 = fmaf(fmaxf(acc[mt][nt][1], 0.0f), w_odd[nt], s0);
              s1 = fmaf(fmaxf(acc[mt][nt][2], 0.0f), w_even[nt], s1);
              s1 = fmaf(fmaxf(acc[mt][nt][3], 0.0f), w_odd[nt], s1);
            }
            float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            const float val = __shfl_sync(0xffffffffu, sum, src_lane) * sc;
            if (lane < 16) {
              store_logit_f32<kStreamStore>(out_row_ptr[rw] + key_idx, val);
            }
          }
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
          const int key_idx = warp_key_base + mt * 16 + (lane & 15);
          const float sc = k_sc[mt];
#pragma unroll
          for (int rw = 0; rw < kRowsPerWarp; ++rw) {
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int t = 0; t < kNTilesPerRow; ++t) {
              const int nt = rw * kNTilesPerRow + t;
              s0 = fmaf(fmaxf(acc[mt][nt][0], 0.0f), w_even[nt], s0);
              s0 = fmaf(fmaxf(acc[mt][nt][1], 0.0f), w_odd[nt], s0);
              s1 = fmaf(fmaxf(acc[mt][nt][2], 0.0f), w_even[nt], s1);
              s1 = fmaf(fmaxf(acc[mt][nt][3], 0.0f), w_odd[nt], s1);
            }
            float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            const float val = __shfl_sync(0xffffffffu, sum, src_lane) * sc;
            if (lane < 16) {
              float* rp = out_row_ptr[rw];
              if constexpr (kCleanLogits) {
                if (rp != nullptr && key_idx < args.width) {
                  store_logit_f32<kStreamStore>(
                      rp + key_idx, (key_idx >= row_s[rw] && key_idx < row_e[rw]) ? val : -INFINITY);
                }
              } else {
                if (rp != nullptr && key_idx >= row_s[rw] && key_idx < row_e[rw]) {
                  store_logit_f32<kStreamStore>(rp + key_idx, val);
                }
              }
            }
          }
        }
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Kernel 3B: H=4 High-BW Ragged Prefill (kMWarps=1, kNWarps=8, BQ=32, 64 keys/warp)
// ============================================================================
//
// Each warp owns all 64 consecutive keys of a tile for 4 query rows (2 CTAs/SM =
// 16 warps/SM with zero barrier bubbles across CTAs), enabling single-row 64-bit
// vectorized streaming stores (`st.global.cs.v2.f32`, 256B = 2 full cache lines
// per warp instruction with zero multi-row bank conflicts).

template <bool kCleanLogits, bool kStreamStore>
__global__ void __launch_bounds__(256, 2)
sparse_mqa_indexer_ragged_prefill_mw1_kernel(const __grid_constant__ RaggedIndexerArgs args) {
  constexpr int kStages = 4;
  constexpr int kThreads = 256;
  constexpr int kBlockN = 64;
  constexpr int kNTilesPerWarp = 2;   // 16 cols/warp = 4 query rows/warp
  constexpr int kMTilesPerWarp = 4;   // all 64 keys/warp -> single-row 256B STG.E.64.CS
  constexpr int kBlockQ = 32;         // 8 warps * 4 rows = 32 query rows/CTA
  constexpr int kStageBytes = kBlockN * kRowBytes;              // 8192 B (32 KB total)
  constexpr int kChunksPerThread = kTotalKeyChunks / kThreads;  // 2

  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int key_splits = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_n = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int row_base = bx * kBlockQ;

  extern __shared__ __align__(128) uint8_t smem_buf[];
  const uint32_t smem_base = smem_u32addr(smem_buf);

  int cp_row_in_tile[kChunksPerThread];
  const int cp_byte_in_row = (tid & (kChunksPerRow - 1)) * 16;
  uint32_t cp_smem_off[kChunksPerThread];
  {
    const int chunk_col = tid & (kChunksPerRow - 1);
    const int rows_per_iter = kThreads / kChunksPerRow;
    const int row0 = tid / kChunksPerRow;
#pragma unroll
    for (int c = 0; c < kChunksPerThread; ++c) {
      const int r = row0 + c * rows_per_iter;
      cp_row_in_tile[c] = r;
      cp_smem_off[c] = static_cast<uint32_t>(r * kRowBytes + swizzle_128b(r, chunk_col) * 16);
    }
  }

  uint32_t ldm_off[kKTiles];
  {
    const int r_in_tile = lane & 15;
    const int half_k = lane >> 4;
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      const int c_chunk = ki * 2 + half_k;
      ldm_off[ki] = static_cast<uint32_t>(r_in_tile * kRowBytes + swizzle_128b(r_in_tile, c_chunk) * 16);
    }
  }

  pdl_wait(args.use_pdl);

  const int valid_rows = min(kBlockQ, args.num_rows - row_base);
  if (valid_rows <= 0) {
    pdl_trigger(args.use_pdl);
    return;
  }

  int32_t start_min = args.num_keys;
  int32_t end_max = 0;
  int32_t start_max = 0;
  int32_t end_min = args.num_keys;
  {
    if (lane < valid_rows) {
      const int32_t s = max(0, min(__ldg(args.starts + row_base + lane), args.num_keys));
      const int32_t e = max(0, min(__ldg(args.ends + row_base + lane), args.num_keys));
      start_max = s;
      end_min = e;
      if (e > s) {
        start_min = s;
        end_max = e;
      }
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      start_min = min(start_min, __shfl_xor_sync(0xffffffffu, start_min, offset));
      end_max = max(end_max, __shfl_xor_sync(0xffffffffu, end_max, offset));
      start_max = max(start_max, __shfl_xor_sync(0xffffffffu, start_max, offset));
      end_min = min(end_min, __shfl_xor_sync(0xffffffffu, end_min, offset));
    }
  }

  const bool full_q_block = (valid_rows == kBlockQ);
  const int num_tiles = (end_max > start_min) ? ((end_max - start_min + kBlockN - 1) / kBlockN) : 0;

  if constexpr (kCleanLogits) {
    if (num_tiles == 0) {
      fill_neg_inf_range<kThreads>(
          args.logits, args.logits_stride_row, row_base, valid_rows, 0, args.width,
          by, key_splits, tid);
      pdl_trigger(args.use_pdl);
      return;
    }
    const int aligned_end = min(args.width, start_min + num_tiles * kBlockN);
    fill_neg_inf_range<kThreads>(
        args.logits, args.logits_stride_row, row_base, valid_rows, 0, start_min,
        by, key_splits, tid);
    fill_neg_inf_range<kThreads>(
        args.logits, args.logits_stride_row, row_base, valid_rows, aligned_end, args.width,
        by, key_splits, tid);
  } else {
    if (num_tiles == 0) {
      pdl_trigger(args.use_pdl);
      return;
    }
  }

  const int base_tiles = num_tiles / key_splits;
  const int rem_tiles = num_tiles % key_splits;
  const int tile_begin = by * base_tiles + min(by, rem_tiles);
  const int tile_count = base_tiles + (by < rem_tiles ? 1 : 0);
  if (tile_count <= 0) {
    pdl_trigger(args.use_pdl);
    return;
  }

  uint32_t q_reg[kNTilesPerWarp][kKTiles][2];
  float w_even[kNTilesPerWarp];
  float w_odd[kNTilesPerWarp];
  {
    const int col_base_warp = warp_n * kNTilesPerWarp * 8;
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int q_col = col_base_warp + nt * 8 + group_id;
      const int q_qi = q_col >> 2;
      const int q_h = q_col & 3;
      const bool valid_q = (q_qi < valid_rows);
      const uint8_t* q_ptr =
          valid_q ? (args.q + static_cast<int64_t>(row_base + q_qi) * args.q_stride_row +
                     static_cast<int64_t>(q_h) * args.q_stride_head)
                  : nullptr;
#pragma unroll
      for (int ki = 0; ki < kKTiles; ++ki) {
        if (valid_q) {
          const int off0 = ki * 32 + tid_in_grp * 4;
          q_reg[nt][ki][0] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off0));
          q_reg[nt][ki][1] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off0 + 16));
        } else {
          q_reg[nt][ki][0] = 0u;
          q_reg[nt][ki][1] = 0u;
        }
      }
      const int w_col0 = col_base_warp + nt * 8 + tid_in_grp * 2;
      const int w_qi0 = w_col0 >> 2;
      const int w_h0 = w_col0 & 3;
      w_even[nt] = (w_qi0 < valid_rows)
                       ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi0) * args.w_stride_row + w_h0)
                       : 0.0f;
      w_odd[nt] = (w_qi0 < valid_rows)
                      ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi0) * args.w_stride_row + (w_h0 + 1))
                      : 0.0f;
    }
  }

  float* out_row_ptr[kNTilesPerWarp];
  int32_t row_s[kNTilesPerWarp];
  int32_t row_e[kNTilesPerWarp];
  {
    const int half_lane = lane >> 4;
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int qi = (warp_n * kNTilesPerWarp + nt) * 2 + half_lane;
      if (qi < valid_rows) {
        const int r = row_base + qi;
        out_row_ptr[nt] = args.logits + static_cast<int64_t>(r) * args.logits_stride_row;
        row_s[nt] = max(0, min(__ldg(args.starts + r), args.num_keys));
        row_e[nt] = max(row_s[nt], min(__ldg(args.ends + r), args.num_keys));
      } else {
        out_row_ptr[nt] = nullptr;
        row_s[nt] = 0;
        row_e[nt] = 0;
      }
    }
  }

  const uint8_t* k_base_col = args.k + cp_byte_in_row;
  auto issue_k_tile = [&](int key_base, int stage_idx) __attribute__((always_inline)) {
    const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * kStageBytes);
    if (key_base + kBlockN <= args.num_keys) {
      const uint8_t* tile_k_ptr = k_base_col + static_cast<int64_t>(key_base) * args.k_stride_row;
#pragma unroll
      for (int c = 0; c < kChunksPerThread; ++c) {
        cp_async_cg_16b_l2_256_full(
            stage_base + cp_smem_off[c],
            tile_k_ptr + static_cast<int64_t>(cp_row_in_tile[c]) * args.k_stride_row);
      }
    } else {
#pragma unroll
      for (int c = 0; c < kChunksPerThread; ++c) {
        const int key_idx = key_base + cp_row_in_tile[c];
        const bool valid = (key_idx < args.num_keys);
        const uint8_t* src_ptr =
            valid ? (k_base_col + static_cast<int64_t>(key_idx) * args.k_stride_row) : args.k;
        cp_async_cg_16b_l2_256(stage_base + cp_smem_off[c], src_ptr, valid ? 16 : 0);
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < tile_count) {
      issue_k_tile(start_min + (tile_begin + s) * kBlockN, s);
    } else {
      cp_async_commit();
    }
  }

  const bool is_odd = (lane & 1) != 0;
  const bool hi_half = (lane >= 16);
  const int src_lane = ((lane & 7) << 2) | ((lane >> 4) << 1) | ((lane >> 3) & 1);
  const int col2_off = ((lane & 1) << 5) + (lane & ~1);  // even->0..30, odd->32..62
  const bool v2_aligned = ((start_min & 1) == 0) && ((args.logits_stride_row & 1) == 0);

  for (int step = 0; step < tile_count; ++step) {
    const int cur_stage = step & 3;
    cp_async_wait<kStages - 2>();
    __syncthreads();

    const int pf_step = step + (kStages - 1);
    if (pf_step < tile_count) {
      issue_k_tile(start_min + (tile_begin + pf_step) * kBlockN, pf_step & 3);
    } else {
      cp_async_commit();
    }

    const int key_base = start_min + (tile_begin + step) * kBlockN;
    float k_sc[kMTilesPerWarp];
#pragma unroll
    for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
      const int k_idx = key_base + mt * 16 + (lane & 15);
      k_sc[mt] = (k_idx < args.num_keys) ? __ldg(args.k_scales + k_idx) : 0.0f;
    }

    float acc[kMTilesPerWarp][kNTilesPerWarp][4];
#pragma unroll
    for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
      }
    }

    const uint32_t cur_smem_base = smem_base + static_cast<uint32_t>(cur_stage * kStageBytes);
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      const uint32_t ki_base = cur_smem_base + ldm_off[ki];
      uint32_t a0_c, a1_c, a2_c, a3_c;
      uint32_t a0_n, a1_n, a2_n, a3_n;
      ldmatrix_x4(a0_c, a1_c, a2_c, a3_c, ki_base);
#pragma unroll
      for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
        if (mt + 1 < kMTilesPerWarp) {
          ldmatrix_x4(a0_n, a1_n, a2_n, a3_n, ki_base + static_cast<uint32_t>((mt + 1) * 16 * kRowBytes));
        }
#pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
          mma_m16n8k32_e4m3_f32(
              acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
              a0_c, a1_c, a2_c, a3_c,
              q_reg[nt][ki][0], q_reg[nt][ki][1]);
        }
        if (mt + 1 < kMTilesPerWarp) {
          a0_c = a0_n; a1_c = a1_n; a2_c = a2_n; a3_c = a3_n;
        }
      }
    }

    const bool interior = full_q_block && (key_base >= start_max) && (key_base + kBlockN <= end_min);
    if (interior && v2_aligned) {
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        float v[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const float s0 = fmaf(fmaxf(acc[mt][nt][0], 0.0f), w_even[nt], fmaxf(acc[mt][nt][1], 0.0f) * w_odd[nt]);
          const float s1 = fmaf(fmaxf(acc[mt][nt][2], 0.0f), w_even[nt], fmaxf(acc[mt][nt][3], 0.0f) * w_odd[nt]);
          const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          v[mt] = __shfl_sync(0xffffffffu, sum, src_lane) * k_sc[mt];
        }
        const float sw01 = __shfl_xor_sync(0xffffffffu, hi_half ? v[0] : v[1], 16);
        const float e_01 = hi_half ? sw01 : v[0];
        const float o_01 = hi_half ? v[1] : sw01;

        const float sw23 = __shfl_xor_sync(0xffffffffu, hi_half ? v[2] : v[3], 16);
        const float e_23 = hi_half ? sw23 : v[2];
        const float o_23 = hi_half ? v[3] : sw23;

        // Pack 64 consecutive keys per row into 32 x float2 (256B = 2 full cache lines on 1 row).
        const float ex0 = is_odd ? e_23 : e_01;
        const float ex1 = __shfl_xor_sync(0xffffffffu, is_odd ? e_01 : e_23, 1);
        const float2 e_out = is_odd ? make_float2(ex1, ex0) : make_float2(ex0, ex1);

        const float ox0 = is_odd ? o_23 : o_01;
        const float ox1 = __shfl_xor_sync(0xffffffffu, is_odd ? o_01 : o_23, 1);
        const float2 o_out = is_odd ? make_float2(ox1, ox0) : make_float2(ox0, ox1);

        const int qi_even = (warp_n * kNTilesPerWarp + nt) * 2;
        float* rp_even = args.logits + static_cast<int64_t>(row_base + qi_even) * args.logits_stride_row;
        store_logit_v2_f32<kStreamStore>(rp_even + key_base + col2_off, e_out);
        store_logit_v2_f32<kStreamStore>(rp_even + args.logits_stride_row + key_base + col2_off, o_out);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
        const int key_idx = key_base + mt * 16 + (lane & 15);
        const float sc = k_sc[mt];
#pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
          const float s0 = fmaf(fmaxf(acc[mt][nt][0], 0.0f), w_even[nt], fmaxf(acc[mt][nt][1], 0.0f) * w_odd[nt]);
          const float s1 = fmaf(fmaxf(acc[mt][nt][2], 0.0f), w_even[nt], fmaxf(acc[mt][nt][3], 0.0f) * w_odd[nt]);
          const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          const float val = __shfl_sync(0xffffffffu, sum, src_lane) * sc;
          float* rp = out_row_ptr[nt];
          if constexpr (kCleanLogits) {
            if (rp != nullptr && key_idx < args.width) {
              store_logit_f32<kStreamStore>(
                  rp + key_idx, (key_idx >= row_s[nt] && key_idx < row_e[nt]) ? val : -INFINITY);
            }
          } else {
            if (rp != nullptr && key_idx >= row_s[nt] && key_idx < row_e[nt]) {
              store_logit_f32<kStreamStore>(rp + key_idx, val);
            }
          }
        }
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Host Launch Helpers & SM-Count-Aware Grid Heuristics (CUDA-Graph Safe)
// ============================================================================

int get_sm_count(int dev) {
  static int s_sm_counts[kMaxDevices] = {};
  if (dev >= 0 && dev < kMaxDevices && s_sm_counts[dev] > 0) {
    return s_sm_counts[dev];
  }
  int sms = 128;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (sms <= 0) sms = 128;
  if (dev >= 0 && dev < kMaxDevices) {
    s_sm_counts[dev] = sms;
  }
  return sms;
}

template <typename KernelFn, typename ArgsT>
void launch_with_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    bool use_pdl,
    KernelFn fn,
    const ArgsT& args) {
  if (use_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute lattr[1] = {};
    lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    lattr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args));
  } else {
    fn<<<grid, block, smem_bytes, stream>>>(args);
    C10_CUDA_CHECK(cudaGetLastError());
  }
}

template <int kHeads, int kMaxGroupRows, bool kCleanLogits>
void dispatch_paged_decode_impl(
    const PagedIndexerArgs& args, int sm_count, cudaStream_t stream) {
  // For G=1 with H in {4, 8}, use the zero-SMEM, zero-barrier direct-LDG128 warp-independent
  // Tensor Core kernel (6 CTAs/SM = 48 warps/SM = 100% SM120 occupancy vs 12 warps/SM & 2 barriers).
  if constexpr (kMaxGroupRows == 1 && (kHeads == 4 || kHeads == 8)) {
    const int grid_x = args.num_rows;
    const int target_ctas = 4 * sm_count;
    const int max_sub_ctas = std::max(1, (args.max_pages * 4 + 7) / 8);
    int grid_y = std::max(1, (target_ctas + grid_x - 1) / grid_x);
    grid_y = std::min(grid_y, max_sub_ctas);
    grid_y = std::min(grid_y, 1024);

    auto fn = sparse_mqa_indexer_paged_decode_g1_kernel<kHeads, kCleanLogits>;
    launch_with_pdl(
        stream,
        dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
        dim3(256u, 1u, 1u),
        0,
        args.use_pdl,
        fn,
        args);
    return;
  }

  constexpr int kStages = 3;
  constexpr int kCols = kMaxGroupRows * kHeads;
  constexpr int kTotalNTiles = (kCols + 7) / 8;
  constexpr int kNWarps = (kTotalNTiles >= 4 && (kTotalNTiles % 2 == 0)) ? 2 : 1;
  constexpr int kThreads = 128 * kNWarps;
  constexpr size_t kSmemBytes = static_cast<size_t>(kStages) * kBytesPerPage;

  const int grid_x = (args.num_rows + args.group_rows - 1) / args.group_rows;
  const int target_ctas = (kNWarps == 1 ? 4 : 2) * sm_count;
  int grid_y = std::max(1, (target_ctas + grid_x - 1) / grid_x);
  grid_y = std::min(grid_y, args.max_pages);
  grid_y = std::min(grid_y, 1024);

  auto fn = sparse_mqa_indexer_paged_decode_kernel<kHeads, kMaxGroupRows, kNWarps, kStages, kCleanLogits>;
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
      dim3(static_cast<uint32_t>(kThreads), 1u, 1u),
      kSmemBytes,
      args.use_pdl,
      fn,
      args);
}

template <int kHeads, bool kCleanLogits>
void dispatch_paged_prefill_impl(
    const PagedIndexerArgs& args, int sm_count, cudaStream_t stream) {
  constexpr int kStages = 3;
  constexpr int kBlockQ = 128 / kHeads;
  constexpr size_t kSmemBytes = static_cast<size_t>(kStages) * kBytesPerPage;

  const int grid_x = (args.num_rows + kBlockQ - 1) / kBlockQ;
  const int target_ctas = 2 * sm_count;
  int grid_y = std::max(1, (target_ctas + grid_x - 1) / grid_x);
  grid_y = std::min(grid_y, args.max_pages);
  grid_y = std::min(grid_y, 512);

  auto fn = sparse_mqa_indexer_paged_prefill_kernel<kHeads, kStages, kCleanLogits>;
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
      dim3(256u, 1u, 1u),
      kSmemBytes,
      args.use_pdl,
      fn,
      args);
}

template <int kHeads, bool kCleanLogits>
void dispatch_ragged_prefill_impl(
    const RaggedIndexerArgs& args, int sm_count, cudaStream_t stream) {
  constexpr int kStages = 4;
  constexpr size_t kSmemBytes = static_cast<size_t>(kStages) * 64 * kRowBytes;  // 32 KB
  const int num_k_tiles = std::max(1, (args.num_keys + 63) / 64);
  const int64_t out_bytes =
      static_cast<int64_t>(args.num_rows) * static_cast<int64_t>(args.width) * static_cast<int64_t>(sizeof(float));
  // Use L2-evict-first streaming stores once output exceeds half of SM120's 128 MB L2 cache
  // so long-context K (e.g. 40 MB @ 320K) stays resident in L2 across Q-blocks!
  const bool stream_store = out_bytes > (64LL << 20);

  auto launch = [&](auto nwarps_tag, auto stream_tag) {
    constexpr int kNW = decltype(nwarps_tag)::value;
    constexpr bool kSS = decltype(stream_tag)::value;
    constexpr int kBlockQ = (kNW * 32) / kHeads;
    constexpr int kThreads = 64 * kNW;
    const int grid_x = (args.num_rows + kBlockQ - 1) / kBlockQ;
    const int resident_ctas = ((kNW == 8) ? 1 : 2) * sm_count;
    // Choose wave-exact grid_y (floor, never tiny orphan tail wave!) while giving each CTA
    // >= 16 K-tiles (or >= 4 for short contexts) so all SMs stay >=98% utilized and share K in L2.
    int max_splits_for_work = std::max(1, num_k_tiles / (num_k_tiles >= 128 ? 16 : 4));
    int desired_waves = (num_k_tiles >= 1024) ? 16 : ((num_k_tiles >= 256) ? 12 : 4);
    int grid_y = std::max(1, (desired_waves * resident_ctas) / grid_x);
    grid_y = std::min(grid_y, max_splits_for_work);
    // Snap down to avoid small orphan tail waves when total CTAs > resident_ctas.
    if (grid_x * grid_y > resident_ctas && grid_x < resident_ctas) {
      const int total = grid_x * grid_y;
      const int rem = total % resident_ctas;
      if (rem > 0 && rem < (resident_ctas * 3) / 4) {
        const int snapped = ((total - rem) / grid_x);
        if (snapped >= 1) grid_y = snapped;
      }
    }
    grid_y = std::min(grid_y, num_k_tiles);
    grid_y = std::min(grid_y, 512);

    auto fn = sparse_mqa_indexer_ragged_prefill_kernel<kHeads, kNW, kCleanLogits, kSS>;
    launch_with_pdl(
        stream,
        dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
        dim3(static_cast<uint32_t>(kThreads), 1u, 1u),
        kSmemBytes,
        args.use_pdl,
        fn,
        args);
  };

  // For H=4 prefill (M >= 64), dispatch the single-M-warp 64-keys/warp kernel (2 CTAs/SM,
  // 256B single-row STG.E.64.CS stores) with wave-exact floor grid_y (zero orphan tail waves).
  if constexpr (kHeads == 4) {
    if (args.num_rows >= 64) {
      const int grid_x = (args.num_rows + 31) / 32;
      const int resident_ctas = 2 * sm_count;
      int grid_y = std::max(1, (4 * resident_ctas) / grid_x);
      const int max_splits_for_work = std::max(1, num_k_tiles / (num_k_tiles >= 128 ? 8 : 4));
      grid_y = std::min(grid_y, max_splits_for_work);
      grid_y = std::min(grid_y, num_k_tiles);
      grid_y = std::min(grid_y, 512);
      if (stream_store) {
        launch_with_pdl(
            stream,
            dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
            dim3(256u, 1u, 1u),
            kSmemBytes,
            args.use_pdl,
            sparse_mqa_indexer_ragged_prefill_mw1_kernel<kCleanLogits, true>,
            args);
      } else {
        launch_with_pdl(
            stream,
            dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
            dim3(256u, 1u, 1u),
            kSmemBytes,
            args.use_pdl,
            sparse_mqa_indexer_ragged_prefill_mw1_kernel<kCleanLogits, false>,
            args);
      }
      return;
    }
  }
  if (stream_store) {
    launch(std::integral_constant<int, 4>{}, std::true_type{});
  } else {
    launch(std::integral_constant<int, 4>{}, std::false_type{});
  }
}

}  // namespace

}  // namespace sparse_mqa_indexer_sm120

// ============================================================================
// Public PyTorch C++ Entry Points (for bind.cpp / qfuse_ext)
// ============================================================================

at::Tensor sparse_mqa_indexer_paged_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k_cache,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    int64_t score_width,
    int64_t num_heads,
    int64_t group_rows,
    const c10::optional<at::Tensor>& row_to_req,
    const c10::optional<at::Tensor>& out_opt,
    bool clean_logits,
    bool pdl) {
  using namespace sparse_mqa_indexer_sm120;

  // Accept [M, H, 128] or [M, 1, H, 128] float8_e4m3fn
  at::Tensor q_3d = (q.dim() == 4 && q.size(1) == 1) ? q.squeeze(1) : q;
  TORCH_CHECK(q_3d.is_cuda() && q_3d.dim() == 3,
              "q must be CUDA [M, H, 128] or [M, 1, H, 128]");
  TORCH_CHECK(q_3d.scalar_type() == at::kFloat8_e4m3fn || q_3d.scalar_type() == at::kByte,
              "q must be float8_e4m3fn (or raw uint8 view)");
  TORCH_CHECK(q_3d.size(2) == kHeadDim && q_3d.stride(2) == 1,
              "q must have head_dim=128 with contiguous last dim");

  const int64_t M = q_3d.size(0);
  const int64_t eff_heads = (num_heads > 0) ? num_heads : q_3d.size(1);
  TORCH_CHECK(eff_heads == 4 || eff_heads == 8 || eff_heads == 16,
              "sparse_mqa_indexer_paged_sm120 supports num_heads in {4, 8, 16}, got ", eff_heads);
  TORCH_CHECK(q_3d.size(1) >= eff_heads,
              "q.size(1) (", q_3d.size(1), ") < num_heads (", eff_heads, ")");

  TORCH_CHECK(weights.is_cuda() && weights.dim() == 2 && weights.scalar_type() == at::kFloat,
              "weights must be CUDA float32 [M, H]");
  TORCH_CHECK(weights.size(0) == M && weights.size(1) >= eff_heads && weights.stride(1) == 1,
              "weights shape/stride mismatch");

  // Accept k_cache as [num_pages, 64*132] uint8 OR [num_pages, 64, 1, 132] uint8/fp8
  int64_t num_pages = k_cache.size(0);
  int64_t kv_page_stride_bytes = 0;
  if (k_cache.dim() == 2) {
    TORCH_CHECK(k_cache.size(1) == kBytesPerPage && k_cache.stride(1) == 1,
                "2D k_cache must have shape [num_pages, 8448] with stride(1)==1");
    kv_page_stride_bytes = (num_pages > 1) ? (k_cache.stride(0) * k_cache.element_size()) : kBytesPerPage;
  } else if (k_cache.dim() == 4) {
    TORCH_CHECK(k_cache.size(1) == kPageSize && k_cache.size(2) == 1 && k_cache.size(3) == 132 &&
                    k_cache.is_contiguous(),
                "4D k_cache must be contiguous [num_pages, 64, 1, 132]");
    kv_page_stride_bytes = kBytesPerPage;
  } else {
    TORCH_CHECK(false, "k_cache must be 2D [num_pages, 8448] or 4D [num_pages, 64, 1, 132]");
  }
  TORCH_CHECK(k_cache.is_cuda() && (kv_page_stride_bytes & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 15u) == 0u,
              "k_cache must be CUDA and 16-byte aligned (ptr & page stride)");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q_3d.data_ptr()) & 3u) == 0u,
              "q must be 4-byte aligned");

  TORCH_CHECK(block_table.is_cuda() && block_table.dim() == 2 &&
                  block_table.scalar_type() == at::kInt && block_table.stride(1) == 1,
              "block_table must be CUDA int32 [B_or_M, max_pages] with contiguous last dim");

  at::Tensor ctx_1d =
      (context_lens.dim() == 2 && context_lens.size(1) == 1) ? context_lens.squeeze(1) : context_lens;
  TORCH_CHECK(ctx_1d.is_cuda() && ctx_1d.dim() == 1 && ctx_1d.scalar_type() == at::kInt &&
                  ctx_1d.size(0) == M && ctx_1d.is_contiguous(),
              "context_lens must be contiguous CUDA int32 [M] or [M, 1]");

  const int32_t* row_to_req_ptr = nullptr;
  bool block_table_per_req = false;
  if (row_to_req.has_value()) {
    TORCH_CHECK(row_to_req->is_cuda() && row_to_req->dim() == 1 &&
                    row_to_req->scalar_type() == at::kInt && row_to_req->size(0) == M &&
                    row_to_req->is_contiguous(),
                "row_to_req must be contiguous CUDA int32 [M]");
    row_to_req_ptr = row_to_req->data_ptr<int32_t>();
    block_table_per_req = true;
  } else {
    TORCH_CHECK(block_table.size(0) == M,
                "block_table.size(0) must match M when row_to_req is not provided");
  }

  const int64_t max_pages = block_table.size(1);
  const int64_t width = (score_width > 0) ? score_width : (max_pages * kPageSize);
  TORCH_CHECK(width > 0, "score_width must be positive");

  c10::cuda::CUDAGuard guard(q_3d.device());
  at::Tensor out;
  if (out_opt.has_value()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kFloat &&
                    out.size(0) == M && out.size(1) >= width && out.stride(1) == 1,
                "out must be CUDA float32 [M, >=score_width] with stride(1)==1");
  } else {
    out = torch::empty({M, width}, weights.options().dtype(torch::kFloat32));
  }
  if (M == 0 || max_pages == 0 || num_pages == 0) {
    if (clean_logits && M > 0) {
      out.fill_(-INFINITY);
    }
    return out;
  }

  PagedIndexerArgs args;
  args.q = reinterpret_cast<const uint8_t*>(q_3d.data_ptr());
  args.weights = weights.data_ptr<float>();
  args.k_cache = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  args.block_table = block_table.data_ptr<int32_t>();
  args.context_lens = ctx_1d.data_ptr<int32_t>();
  args.row_to_req = row_to_req_ptr;
  args.logits = out.data_ptr<float>();
  args.q_stride_row = q_3d.stride(0);
  args.q_stride_head = q_3d.stride(1);
  args.w_stride_row = weights.stride(0);
  args.kv_page_stride_bytes = kv_page_stride_bytes;
  args.pt_stride_row = block_table.stride(0);
  args.logits_stride_row = out.stride(0);
  args.num_rows = static_cast<int32_t>(M);
  args.num_pages = static_cast<int32_t>(num_pages);
  args.max_pages = static_cast<int32_t>(max_pages);
  args.score_width = static_cast<int32_t>(width);
  args.group_rows = static_cast<int32_t>(std::max<int64_t>(1, group_rows));
  args.block_table_per_req = block_table_per_req;
  args.use_pdl = pdl;

  const int sm_count = get_sm_count(q_3d.get_device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Route to Paged Prefill when row_to_req is provided (multi-row request grouping) or
  // group_rows > 8 or (eff_heads == 16 && group_rows > 4).
  const bool use_prefill =
      (row_to_req_ptr != nullptr && group_rows <= 0) ||
      (group_rows > 8) ||
      (eff_heads == 16 && group_rows > 4);

  auto launch_h = [&](auto h_tag, auto clean_tag) {
    constexpr int H = decltype(h_tag)::value;
    constexpr bool C = decltype(clean_tag)::value;
    if (use_prefill) {
      dispatch_paged_prefill_impl<H, C>(args, sm_count, stream);
    } else if (args.group_rows == 1) {
      dispatch_paged_decode_impl<H, 1, C>(args, sm_count, stream);
    } else if (args.group_rows == 2) {
      dispatch_paged_decode_impl<H, 2, C>(args, sm_count, stream);
    } else if (args.group_rows <= 4) {
      dispatch_paged_decode_impl<H, 4, C>(args, sm_count, stream);
    } else {
      if constexpr (H == 16) {
        dispatch_paged_prefill_impl<H, C>(args, sm_count, stream);
      } else {
        dispatch_paged_decode_impl<H, 8, C>(args, sm_count, stream);
      }
    }
  };

  auto launch_clean = [&](auto h_tag) {
    if (clean_logits) {
      launch_h(h_tag, std::true_type{});
    } else {
      launch_h(h_tag, std::false_type{});
    }
  };

  if (eff_heads == 4) {
    launch_clean(std::integral_constant<int, 4>{});
  } else if (eff_heads == 8) {
    launch_clean(std::integral_constant<int, 8>{});
  } else {
    launch_clean(std::integral_constant<int, 16>{});
  }

  return out;
}

at::Tensor sparse_mqa_indexer_ragged_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k,
    const at::Tensor& k_scales,
    const at::Tensor& starts,
    const at::Tensor& ends,
    int64_t num_heads,
    const c10::optional<at::Tensor>& out_opt,
    bool clean_logits,
    bool pdl) {
  using namespace sparse_mqa_indexer_sm120;

  TORCH_CHECK(q.is_cuda() && q.dim() == 3, "q must be CUDA [M, H, 128]");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn || q.scalar_type() == at::kByte,
              "q must be float8_e4m3fn (or raw uint8 view)");
  TORCH_CHECK(q.size(2) == kHeadDim && q.stride(2) == 1,
              "q must have head_dim=128 with contiguous last dim");

  const int64_t M = q.size(0);
  const int64_t eff_heads = (num_heads > 0) ? num_heads : q.size(1);
  TORCH_CHECK(eff_heads == 4 || eff_heads == 8 || eff_heads == 16,
              "sparse_mqa_indexer_ragged_sm120 supports num_heads in {4, 8, 16}, got ", eff_heads);
  TORCH_CHECK(q.size(1) >= eff_heads,
              "q.size(1) (", q.size(1), ") < num_heads (", eff_heads, ")");

  TORCH_CHECK(weights.is_cuda() && weights.dim() == 2 && weights.scalar_type() == at::kFloat &&
                  weights.size(0) == M && weights.size(1) >= eff_heads && weights.stride(1) == 1,
              "weights must be CUDA float32 [M, >=H] with stride(1)==1");

  TORCH_CHECK(k.is_cuda() && k.dim() == 2 &&
                  (k.scalar_type() == at::kFloat8_e4m3fn || k.scalar_type() == at::kByte) &&
                  k.size(1) == kHeadDim && k.stride(1) == 1,
              "k must be CUDA float8_e4m3fn [K, 128] with stride(1)==1");
  const int64_t K = k.size(0);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(k.data_ptr()) & 15u) == 0u &&
                  (K <= 1 || (k.stride(0) & 15) == 0),
              "k must be 16-byte aligned (ptr & row stride)");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 3u) == 0u,
              "q must be 4-byte aligned");

  at::Tensor ks_1d = k_scales.reshape({-1});
  TORCH_CHECK(ks_1d.is_cuda() && ks_1d.scalar_type() == at::kFloat && ks_1d.size(0) >= K &&
                  ks_1d.is_contiguous(),
              "k_scales must be contiguous CUDA float32 [>=K]");

  TORCH_CHECK(starts.is_cuda() && starts.dim() == 1 && starts.scalar_type() == at::kInt &&
                  starts.size(0) == M && starts.is_contiguous(),
              "starts must be contiguous CUDA int32 [M]");
  TORCH_CHECK(ends.is_cuda() && ends.dim() == 1 && ends.scalar_type() == at::kInt &&
                  ends.size(0) == M && ends.is_contiguous(),
              "ends must be contiguous CUDA int32 [M]");

  c10::cuda::CUDAGuard guard(q.device());
  at::Tensor out;
  int64_t width = K;
  if (out_opt.has_value()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kFloat &&
                    out.size(0) == M && out.size(1) >= K && out.stride(1) == 1,
                "out must be CUDA float32 [M, >=K] with stride(1)==1");
    width = out.size(1);
  } else {
    out = torch::empty({M, K}, weights.options().dtype(torch::kFloat32));
  }
  if (M == 0 || K == 0) {
    if (clean_logits && M > 0 && width > 0) {
      out.fill_(-INFINITY);
    }
    return out;
  }

  RaggedIndexerArgs args;
  args.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  args.weights = weights.data_ptr<float>();
  args.k = reinterpret_cast<const uint8_t*>(k.data_ptr());
  args.k_scales = ks_1d.data_ptr<float>();
  args.starts = starts.data_ptr<int32_t>();
  args.ends = ends.data_ptr<int32_t>();
  args.logits = out.data_ptr<float>();
  args.q_stride_row = q.stride(0);
  args.q_stride_head = q.stride(1);
  args.w_stride_row = weights.stride(0);
  args.k_stride_row = k.stride(0);
  args.logits_stride_row = out.stride(0);
  args.num_rows = static_cast<int32_t>(M);
  args.num_keys = static_cast<int32_t>(K);
  args.width = static_cast<int32_t>(width);
  args.use_pdl = pdl;

  const int sm_count = get_sm_count(q.get_device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto launch_clean = [&](auto h_tag) {
    constexpr int H = decltype(h_tag)::value;
    if (clean_logits) {
      dispatch_ragged_prefill_impl<H, true>(args, sm_count, stream);
    } else {
      dispatch_ragged_prefill_impl<H, false>(args, sm_count, stream);
    }
  };

  if (eff_heads == 4) {
    launch_clean(std::integral_constant<int, 4>{});
  } else if (eff_heads == 8) {
    launch_clean(std::integral_constant<int, 8>{});
  } else {
    launch_clean(std::integral_constant<int, 16>{});
  }

  return out;
}
