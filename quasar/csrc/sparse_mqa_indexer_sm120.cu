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
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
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

inline bool sm120_l2_stream_enabled() {
  const char* env = std::getenv("QUASAR_SM120_L2_STREAM");
  if (!env || env[0] == '\0') return true;
  return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

inline bool sm120_l2_persist_enabled() {
  const char* env = std::getenv("QUASAR_SM120_L2_PERSIST");
  if (!env || env[0] == '\0') return false;
  return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

struct ScopedL2PersistWindow {
  cudaStream_t stream = nullptr;
  bool active = false;

  static int max_window_bytes(int dev) {
    static int s_max_win[kMaxDevices] = {};
    static int s_inited[kMaxDevices] = {};
    if (dev >= 0 && dev < kMaxDevices && s_inited[dev]) return s_max_win[dev];
    int win = 0, max_persist = 0;
    cudaDeviceGetAttribute(&win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (max_persist <= 0 || win <= 0) win = 0;
    if (dev >= 0 && dev < kMaxDevices) {
      s_max_win[dev] = win;
      s_inited[dev] = 1;
    }
    return win;
  }

  ScopedL2PersistWindow(cudaStream_t s, int dev, const void* base_ptr, size_t num_bytes, bool enable) {
    if (!enable || !base_ptr || num_bytes == 0) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
      return;
    }
    const int max_win = max_window_bytes(dev);
    if (max_win <= 0) return;
    const size_t clamped = std::min<size_t>(num_bytes, static_cast<size_t>(max_win));
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = clamped;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
      stream = s;
      active = true;
    } else {
      cudaGetLastError();
    }
  }

  ~ScopedL2PersistWindow() {
    if (!active) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone) {
      cudaStreamAttrValue attr = {};
      attr.accessPolicyWindow.num_bytes = 0;
      if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        cudaGetLastError();
      }
    }
  }
};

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

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
#else
  return 0ull;
#endif
}

template <bool kL2Stream = false>
__device__ __forceinline__ void cp_async_cg_16b_l2_256_full(
    uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  if constexpr (kL2Stream) {
    const uint64_t policy = l2_evict_first_policy();
    asm volatile(
        "{ .reg .u32 sm; and.b32 sm, %0, 0x000fffff; "
        "cp.async.cg.shared.global.L2::256B.L2::cache_hint [sm], [%1], 16, %2; }\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "l"(policy)
        : "memory");
    return;
  }
#endif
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

template <bool kL2Stream = false>
__device__ __forceinline__ void cp_async_cg_16b_l2_256(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  if constexpr (kL2Stream) {
    const uint64_t policy = l2_evict_first_policy();
    asm volatile(
        "{ .reg .u32 sm; and.b32 sm, %0, 0x000fffff; "
        "cp.async.cg.shared.global.L2::256B.L2::cache_hint [sm], [%1], 16, %2, %3; }\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes), "l"(policy)
        : "memory");
    return;
  }
#endif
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

template <bool kL2Stream = false>
__device__ __forceinline__ uint4 ld_global_nc_l1na_l2_256_u4(const void* ptr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  if constexpr (kL2Stream) {
    const uint64_t policy = l2_evict_first_policy();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
  }
#endif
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

template <bool kL2Stream = false>
__device__ __forceinline__ float ld_global_cs_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if constexpr (kL2Stream) {
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
  }
#endif
  return __ldg(ptr);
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
  bool l2_stream;                // stream single-use K pages with L2::evict_first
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
  bool l2_stream;                // stream oversized/single-use K tiles with L2::evict_first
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

template <int kHeads, bool kCleanLogits, bool kL2Stream>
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
      v0_lo = ld_global_nc_l1na_l2_256_u4<kL2Stream>(r0_ptr + base_lo);
      v0_hi = ld_global_nc_l1na_l2_256_u4<kL2Stream>(r0_ptr + base_hi);
      v8_lo = ld_global_nc_l1na_l2_256_u4<kL2Stream>(r8_ptr + base_lo);
      v8_hi = ld_global_nc_l1na_l2_256_u4<kL2Stream>(r8_ptr + base_hi);
      const float* page_scales = reinterpret_cast<const float*>(page_ptr + kKeysBytesPerPage);
      k_sc = ld_global_cs_f32<kL2Stream>(page_scales + sub * 16 + (lane & 15));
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

template <int kHeads, int kMaxGroupRows, int kNWarps, int kStages, bool kCleanLogits, bool kL2Stream>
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
      cp_async_cg_16b_l2_256<kL2Stream>(stage_base + cp_smem_off[c], page_ptr + cp_gmem_off[c], sz);
    }
    if (tid < kScaleChunks) {
      cp_async_cg_16b_l2_256<kL2Stream>(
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

template <int kHeads, int kStages, bool kCleanLogits, bool kL2Stream>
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
        cp_async_cg_16b_l2_256<kL2Stream>(stage_base + cp_smem_off[c], page_ptr + cp_gmem_off[c], sz);
      }
      if (tid < kScaleChunks) {
        cp_async_cg_16b_l2_256<kL2Stream>(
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

template <int kHeads, int kNWarps, bool kCleanLogits, bool kStreamStore, bool kL2Stream>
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
        cp_async_cg_16b_l2_256_full<kL2Stream>(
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
        cp_async_cg_16b_l2_256<kL2Stream>(stage_base + cp_smem_off[c], src_ptr, valid ? 16 : 0);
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

template <bool kCleanLogits, bool kStreamStore, bool kL2Stream>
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
        cp_async_cg_16b_l2_256_full<kL2Stream>(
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
        cp_async_cg_16b_l2_256<kL2Stream>(stage_base + cp_smem_off[c], src_ptr, valid ? 16 : 0);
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

    if (args.l2_stream) {
      launch_with_pdl(
          stream,
          dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
          dim3(256u, 1u, 1u),
          0,
          args.use_pdl,
          sparse_mqa_indexer_paged_decode_g1_kernel<kHeads, kCleanLogits, true>,
          args);
    } else {
      launch_with_pdl(
          stream,
          dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
          dim3(256u, 1u, 1u),
          0,
          args.use_pdl,
          sparse_mqa_indexer_paged_decode_g1_kernel<kHeads, kCleanLogits, false>,
          args);
    }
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

  if (args.l2_stream) {
    launch_with_pdl(
        stream,
        dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
        dim3(static_cast<uint32_t>(kThreads), 1u, 1u),
        kSmemBytes,
        args.use_pdl,
        sparse_mqa_indexer_paged_decode_kernel<kHeads, kMaxGroupRows, kNWarps, kStages, kCleanLogits, true>,
        args);
  } else {
    launch_with_pdl(
        stream,
        dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
        dim3(static_cast<uint32_t>(kThreads), 1u, 1u),
        kSmemBytes,
        args.use_pdl,
        sparse_mqa_indexer_paged_decode_kernel<kHeads, kMaxGroupRows, kNWarps, kStages, kCleanLogits, false>,
        args);
  }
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

  if (args.l2_stream) {
    launch_with_pdl(
        stream,
        dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
        dim3(256u, 1u, 1u),
        kSmemBytes,
        args.use_pdl,
        sparse_mqa_indexer_paged_prefill_kernel<kHeads, kStages, kCleanLogits, true>,
        args);
  } else {
    launch_with_pdl(
        stream,
        dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
        dim3(256u, 1u, 1u),
        kSmemBytes,
        args.use_pdl,
        sparse_mqa_indexer_paged_prefill_kernel<kHeads, kStages, kCleanLogits, false>,
        args);
  }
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

  auto launch = [&](auto nwarps_tag, auto stream_tag, auto l2_tag) {
    constexpr int kNW = decltype(nwarps_tag)::value;
    constexpr bool kSS = decltype(stream_tag)::value;
    constexpr bool kL2S = decltype(l2_tag)::value;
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

    auto fn = sparse_mqa_indexer_ragged_prefill_kernel<kHeads, kNW, kCleanLogits, kSS, kL2S>;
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
      auto launch_mw1 = [&](auto ss_tag, auto l2_tag) {
        constexpr bool kSS = decltype(ss_tag)::value;
        constexpr bool kL2S = decltype(l2_tag)::value;
        launch_with_pdl(
            stream,
            dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
            dim3(256u, 1u, 1u),
            kSmemBytes,
            args.use_pdl,
            sparse_mqa_indexer_ragged_prefill_mw1_kernel<kCleanLogits, kSS, kL2S>,
            args);
      };
      if (stream_store) {
        if (args.l2_stream) launch_mw1(std::true_type{}, std::true_type{});
        else launch_mw1(std::true_type{}, std::false_type{});
      } else {
        if (args.l2_stream) launch_mw1(std::false_type{}, std::true_type{});
        else launch_mw1(std::false_type{}, std::false_type{});
      }
      return;
    }
  }
  if (stream_store) {
    if (args.l2_stream) launch(std::integral_constant<int, 4>{}, std::true_type{}, std::true_type{});
    else launch(std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{});
  } else {
    if (args.l2_stream) launch(std::integral_constant<int, 4>{}, std::false_type{}, std::true_type{});
    else launch(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{});
  }
}

// ============================================================================
// Kernel 4: Fused Zero-Dense-Logit In-SMEM 10+10+6+6 Radix-TopK DSA Indexer
// ============================================================================
//
// Eliminates materializing dense [M, K] FP32 logit buffers in HBM (~339.5 GB
// W+R at 103K across 8 Sparse MQA layers). Scores a tile of queries (q_tile in
// {16, 32}; or 1 for single-row paged decode) against 256-key (4-page) K
// super-tiles double-buffered in SMEM using native SM120 FP8 Tensor Cores
// (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32), maintaining a compact
// L2-resident SoA carry buffer per persistent CTA trimmed on the fly via exact
// 512-thread in-SMEM 10+10+6+6 radix selection inside the quiescent 32 KiB K
// stage without disturbing the in-flight prefetch stage.

constexpr int kFusedThreads = 512;
constexpr int kFusedWarps = kFusedThreads / 32;  // 16
constexpr int kFusedStepPages = 4;
constexpr int kFusedStepTokens = kFusedStepPages * kPageSize;  // 256
constexpr int kFusedStageKBytes = kFusedStepTokens * kHeadDim;  // 32768 B
constexpr int kFusedTopkMax = 2048;
constexpr int kFusedCarryCapMax = 4096;

int get_l2_cache_bytes(int dev) {
  static int s_l2_bytes[kMaxDevices] = {};
  if (dev >= 0 && dev < kMaxDevices && s_l2_bytes[dev] > 0) {
    return s_l2_bytes[dev];
  }
  int l2 = 0;
  cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
  if (l2 <= 0) l2 = 96 << 20;
  if (dev >= 0 && dev < kMaxDevices) {
    s_l2_bytes[dev] = l2;
  }
  return l2;
}

__device__ __forceinline__ uint32_t f32_bits_to_sortable_u32(uint32_t bits) {
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t sortable_u32_to_f32_bits(uint32_t key) {
  return (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
}

__device__ __forceinline__ uint32_t retire_u32_and_sync_warp(uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t out;
  asm volatile(
      "{ .reg .pred p; .reg .b32 m; setp.ne.u32 p, %1, 0; "
      "vote.sync.ballot.b32 m, p, 0xffffffff; "
      "bar.warp.sync 0xffffffff; mov.b32 %0, %1; }"
      : "=r"(out)
      : "r"(val)
      : "memory");
  return out;
#else
  __syncwarp();
  return val;
#endif
}

// 512-thread 1024-bin suffix scan that zeroes `s_hist[0..1023]` in-place (2 barriers).
__device__ __forceinline__ void block_hist1024_find_bin(
    int32_t* __restrict__ s_hist,
    int32_t* __restrict__ s_wsum,
    int32_t rem_k,
    int warp,
    int lane,
    int32_t& thr_bin,
    int32_t& thr_gt,
    int32_t& thr_cnt) {
  const int b = warp * 64 + lane * 2;
  const int32_t v0 = s_hist[b];
  const int32_t v1 = s_hist[b + 1];
  s_hist[b] = 0;
  s_hist[b + 1] = 0;

  const int32_t pair_sum = v0 + v1;
  int32_t wsum = pair_sum;
#pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const int32_t other = __shfl_down_sync(0xffffffffu, wsum, delta);
    if (lane < 32 - delta) wsum += other;
  }

  int32_t after_lane = __shfl_down_sync(0xffffffffu, wsum, 1);
  if (lane == 31) after_lane = 0;

  if (lane == 0) s_wsum[warp] = wsum;
  __syncthreads();

  const int32_t ws = (lane < 16) ? s_wsum[lane] : 0;
  int32_t ws_suf = ws;
#pragma unroll
  for (int delta = 1; delta < 16; delta <<= 1) {
    const int32_t other = __shfl_down_sync(0xffffffffu, ws_suf, delta);
    if (lane < 16 - delta) ws_suf += other;
  }
  int32_t gt_w = __shfl_down_sync(0xffffffffu, ws_suf, 1);
  if (lane >= 15) gt_w = 0;

  const bool is_win_w = (lane < 16) && (ws_suf >= rem_k) && (gt_w < rem_k);
  const uint32_t wm = __ballot_sync(0xffffffffu, is_win_w);
  const int win_w = __ffs(static_cast<int>(wm)) - 1;
  const int32_t after_win_w = __shfl_sync(0xffffffffu, gt_w, win_w);

  if (warp == win_w) {
    const int32_t ge0 = pair_sum + after_lane + after_win_w;
    const int32_t gt0 = v1 + after_lane + after_win_w;
    const int32_t gt1 = after_lane + after_win_w;
    if (ge0 >= rem_k && gt0 < rem_k) {
      s_wsum[32] = b;
      s_wsum[33] = gt0;
      s_wsum[34] = v0;
    } else if (gt0 >= rem_k && gt1 < rem_k) {
      s_wsum[32] = b + 1;
      s_wsum[33] = gt1;
      s_wsum[34] = v1;
    }
  }
  __syncthreads();

  thr_bin = s_wsum[32];
  thr_gt = s_wsum[33];
  thr_cnt = s_wsum[34];
}

// Warp-local 64-bin suffix scan (zero CTA barriers, identical result across all warps).
__device__ __forceinline__ void warp_hist64_find_bin(
    const int32_t* __restrict__ s_hist,
    int32_t rem_k,
    int lane,
    int32_t& thr_bin,
    int32_t& thr_gt,
    int32_t& thr_cnt) {
  const int b = lane * 2;
  const int32_t v0 = s_hist[b];
  const int32_t v1 = s_hist[b + 1];

  const int32_t pair_sum = v0 + v1;
  int32_t wsum = pair_sum;
#pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const int32_t other = __shfl_down_sync(0xffffffffu, wsum, delta);
    if (lane < 32 - delta) wsum += other;
  }
  int32_t after_lane = __shfl_down_sync(0xffffffffu, wsum, 1);
  if (lane == 31) after_lane = 0;

  bool found = false;
  int32_t my_bin = 0;
  int32_t my_gt = 0;
  int32_t my_cnt = 0;

  const int32_t ge0 = pair_sum + after_lane;
  const int32_t gt0 = v1 + after_lane;
  const int32_t gt1 = after_lane;
  if (ge0 >= rem_k && gt0 < rem_k) {
    found = true;
    my_bin = b;
    my_gt = gt0;
    my_cnt = v0;
  } else if (gt0 >= rem_k && gt1 < rem_k) {
    found = true;
    my_bin = b + 1;
    my_gt = gt1;
    my_cnt = v1;
  }

  const uint32_t bm = __ballot_sync(0xffffffffu, found);
  const int win_lane = __ffs(static_cast<int>(bm)) - 1;
  thr_bin = __shfl_sync(0xffffffffu, my_bin, win_lane);
  thr_gt = __shfl_sync(0xffffffffu, my_gt, win_lane);
  thr_cnt = __shfl_sync(0xffffffffu, my_cnt, win_lane);
}

// In-SMEM 10+10+6+6 radix selection operating directly on pre-loaded sortable uint32 keys
// in `s_keys[0..n_total-1]`. Writes selected source positions into `s_kept_pos[0..topk-1]`
// (and optionally sortable keys into `s_kept_key[0..topk-1]` when `s_kept_key != nullptr`).
__device__ __forceinline__ void block_radix_select_from_smem_keys(
    const uint32_t* __restrict__ s_keys,
    int32_t n_total,
    int32_t topk,
    int tx,
    int warp,
    int lane,
    int32_t* __restrict__ s_hist,
    int32_t* __restrict__ s_kept_pos,
    uint32_t* __restrict__ s_kept_key,
    int32_t* __restrict__ s_wsum) {
  // Zero 1024-bin histogram (2 stores/thread).
  s_hist[tx * 2] = 0;
  s_hist[tx * 2 + 1] = 0;
  __syncthreads();

  // Pass 0 (top 10 bits).
  for (int idx = tx; idx < n_total; idx += kFusedThreads) {
    const uint32_t key = s_keys[idx];
    atomicAdd(&s_hist[(key >> 22) & 0x3ffu], 1);
  }
  __syncthreads();

  int32_t b0, gt0, cnt0;
  block_hist1024_find_bin(s_hist, s_wsum, topk, warp, lane, b0, gt0, cnt0);
  int32_t rem_k = topk - gt0;
  uint32_t prefix = static_cast<uint32_t>(b0) << 22;
  uint32_t pivot = 0u;
  int32_t ties_to_take = 0;
  if (rem_k == cnt0 && prefix > 0u) {
    pivot = prefix - 1u;
    ties_to_take = 0;
    rem_k = 0;
  }

  // Pass 1 (bits 21..12): s_hist was zeroed in-place by Pass 0.
  if (rem_k > 0) {
    for (int idx = tx; idx < n_total; idx += kFusedThreads) {
      const uint32_t key = s_keys[idx];
      if ((key & 0xffc00000u) == prefix) {
        atomicAdd(&s_hist[(key >> 12) & 0x3ffu], 1);
      }
    }
    __syncthreads();

    int32_t b1, gt1, cnt1;
    block_hist1024_find_bin(s_hist, s_wsum, rem_k, warp, lane, b1, gt1, cnt1);
    rem_k -= gt1;
    prefix |= (static_cast<uint32_t>(b1) << 12);
    if (rem_k == cnt1 && prefix > 0u) {
      pivot = prefix - 1u;
      ties_to_take = 0;
      rem_k = 0;
    }
  }

  // Pass 2 (bits 11..6) and Pass 3 (bits 5..0).
  if (rem_k > 0) {
    for (int idx = tx; idx < n_total; idx += kFusedThreads) {
      const uint32_t key = s_keys[idx];
      if ((key & 0xfffff000u) == prefix) {
        atomicAdd(&s_hist[(key >> 6) & 0x3fu], 1);
      }
    }
    __syncthreads();

    int32_t b2, gt2, cnt2;
    warp_hist64_find_bin(s_hist, rem_k, lane, b2, gt2, cnt2);
    rem_k -= gt2;
    prefix |= (static_cast<uint32_t>(b2) << 6);
    if (rem_k == cnt2 && prefix > 0u) {
      pivot = prefix - 1u;
      ties_to_take = 0;
      rem_k = 0;
    }
  }

  if (rem_k > 0) {
    int32_t* s_hist3 = s_hist + 64;
    for (int idx = tx; idx < n_total; idx += kFusedThreads) {
      const uint32_t key = s_keys[idx];
      if ((key & 0xffffffc0u) == prefix) {
        atomicAdd(&s_hist3[key & 0x3fu], 1);
      }
    }
    __syncthreads();

    int32_t b3, gt3, cnt3;
    warp_hist64_find_bin(s_hist3, rem_k, lane, b3, gt3, cnt3);
    rem_k -= gt3;
    pivot = prefix | static_cast<uint32_t>(b3);
    ties_to_take = rem_k;
  }

  // Phase B: deterministic atomic-free scatter into s_kept_pos (and optional s_kept_key).
  int32_t my_gt = 0;
  int32_t my_eq = 0;
  for (int idx = tx; idx < n_total; idx += kFusedThreads) {
    const uint32_t key = s_keys[idx];
    if (key > pivot) {
      ++my_gt;
    } else if (key == pivot) {
      ++my_eq;
    }
  }

  int32_t w_gt = my_gt;
  int32_t w_eq = my_eq;
#pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const int32_t og = __shfl_up_sync(0xffffffffu, w_gt, delta);
    const int32_t oe = __shfl_up_sync(0xffffffffu, w_eq, delta);
    if (lane >= delta) {
      w_gt += og;
      w_eq += oe;
    }
  }
  const int32_t lane_gt_exc = w_gt - my_gt;
  const int32_t lane_eq_exc = w_eq - my_eq;

  if (lane == 31) {
    s_wsum[warp] = w_gt;
    s_wsum[16 + warp] = w_eq;
  }
  __syncthreads();

  const int32_t wg = (lane < 16) ? s_wsum[lane] : 0;
  const int32_t we = (lane < 16) ? s_wsum[16 + lane] : 0;
  int32_t wg_inc = wg;
  int32_t we_inc = we;
#pragma unroll
  for (int delta = 1; delta < 16; delta <<= 1) {
    const int32_t og = __shfl_up_sync(0xffffffffu, wg_inc, delta);
    const int32_t oe = __shfl_up_sync(0xffffffffu, we_inc, delta);
    if (lane >= delta) {
      wg_inc += og;
      we_inc += oe;
    }
  }
  const int32_t total_gt = __shfl_sync(0xffffffffu, wg_inc, 15);
  const int32_t warp_gt_exc = __shfl_sync(0xffffffffu, wg_inc - wg, warp);
  const int32_t warp_eq_exc = __shfl_sync(0xffffffffu, we_inc - we, warp);

  int32_t gt_pos = warp_gt_exc + lane_gt_exc;
  int32_t eq_pos = warp_eq_exc + lane_eq_exc;

  // Ensure all warps finish reading s_hist before Phase B writes s_kept_pos (aliased).
  __syncthreads();

  for (int idx = tx; idx < n_total; idx += kFusedThreads) {
    const uint32_t key = s_keys[idx];
    if (key > pivot) {
      s_kept_pos[gt_pos] = idx;
      if (s_kept_key != nullptr) s_kept_key[gt_pos] = key;
      ++gt_pos;
    } else if (key == pivot && eq_pos < ties_to_take) {
      const int32_t dst = total_gt + eq_pos;
      s_kept_pos[dst] = idx;
      if (s_kept_key != nullptr) s_kept_key[dst] = key;
      ++eq_pos;
    }
  }
  __syncthreads();
}

// Exact 512-thread 10+10+6+6 in-SMEM radix selection inside one quiescent 32 KiB K stage.
// Layout inside `stage_u32` (32,768 B = 8,192 u32 words):
//   [0 .. 4095]:     s_keys     (uint32_t[4096] sortable score keys)
//   Phase A [4096 .. 5119]: s_hist     (int32_t[1024] radix histogram)
//   Phase B [4096 .. 6143]: s_kept_pos (int32_t[2048] selected source slots)
//   Phase B [6144 .. 8191]: s_kept_key (uint32_t[2048] selected sortable keys)
__device__ __forceinline__ void block_radix_select_smem(
    const uint32_t* __restrict__ carry_u32,
    int64_t score_base,
    int32_t n_total,
    int32_t topk,
    int tx,
    int warp,
    int lane,
    uint32_t* __restrict__ stage_u32,
    int32_t* __restrict__ s_wsum) {
  uint32_t* s_keys = stage_u32;
  int32_t* s_hist = reinterpret_cast<int32_t*>(stage_u32 + 4096);
  int32_t* s_kept_pos = reinterpret_cast<int32_t*>(stage_u32 + 4096);
  uint32_t* s_kept_key = stage_u32 + 6144;

  // Zero 1024-bin histogram (2 stores/thread).
  s_hist[tx * 2] = 0;
  s_hist[tx * 2 + 1] = 0;
  __syncthreads();

  // Pass 0 (top 10 bits): 4-way batched coalesced score loads (max n_total <= 4096).
  {
    const int i0 = tx;
    const int i1 = tx + 512;
    const int i2 = tx + 1024;
    const int i3 = tx + 1536;
    const uint32_t r0 = (i0 < n_total) ? carry_u32[score_base + i0] : 0u;
    const uint32_t r1 = (i1 < n_total) ? carry_u32[score_base + i1] : 0u;
    const uint32_t r2 = (i2 < n_total) ? carry_u32[score_base + i2] : 0u;
    const uint32_t r3 = (i3 < n_total) ? carry_u32[score_base + i3] : 0u;
    if (i0 < n_total) {
      const uint32_t k0 = f32_bits_to_sortable_u32(r0);
      s_keys[i0] = k0;
      atomicAdd(&s_hist[(k0 >> 22) & 0x3ffu], 1);
    }
    if (i1 < n_total) {
      const uint32_t k1 = f32_bits_to_sortable_u32(r1);
      s_keys[i1] = k1;
      atomicAdd(&s_hist[(k1 >> 22) & 0x3ffu], 1);
    }
    if (i2 < n_total) {
      const uint32_t k2 = f32_bits_to_sortable_u32(r2);
      s_keys[i2] = k2;
      atomicAdd(&s_hist[(k2 >> 22) & 0x3ffu], 1);
    }
    if (i3 < n_total) {
      const uint32_t k3 = f32_bits_to_sortable_u32(r3);
      s_keys[i3] = k3;
      atomicAdd(&s_hist[(k3 >> 22) & 0x3ffu], 1);
    }
  }
  if (n_total > 2048) {
    const int i4 = tx + 2048;
    const int i5 = tx + 2560;
    const int i6 = tx + 3072;
    const int i7 = tx + 3584;
    const uint32_t r4 = (i4 < n_total) ? carry_u32[score_base + i4] : 0u;
    const uint32_t r5 = (i5 < n_total) ? carry_u32[score_base + i5] : 0u;
    const uint32_t r6 = (i6 < n_total) ? carry_u32[score_base + i6] : 0u;
    const uint32_t r7 = (i7 < n_total) ? carry_u32[score_base + i7] : 0u;
    if (i4 < n_total) {
      const uint32_t k4 = f32_bits_to_sortable_u32(r4);
      s_keys[i4] = k4;
      atomicAdd(&s_hist[(k4 >> 22) & 0x3ffu], 1);
    }
    if (i5 < n_total) {
      const uint32_t k5 = f32_bits_to_sortable_u32(r5);
      s_keys[i5] = k5;
      atomicAdd(&s_hist[(k5 >> 22) & 0x3ffu], 1);
    }
    if (i6 < n_total) {
      const uint32_t k6 = f32_bits_to_sortable_u32(r6);
      s_keys[i6] = k6;
      atomicAdd(&s_hist[(k6 >> 22) & 0x3ffu], 1);
    }
    if (i7 < n_total) {
      const uint32_t k7 = f32_bits_to_sortable_u32(r7);
      s_keys[i7] = k7;
      atomicAdd(&s_hist[(k7 >> 22) & 0x3ffu], 1);
    }
  }
  __syncthreads();

  int32_t b0, gt0, cnt0;
  block_hist1024_find_bin(s_hist, s_wsum, topk, warp, lane, b0, gt0, cnt0);
  int32_t rem_k = topk - gt0;
  uint32_t prefix = static_cast<uint32_t>(b0) << 22;
  uint32_t pivot = 0u;
  int32_t ties_to_take = 0;
  if (rem_k == cnt0 && prefix > 0u) {
    pivot = prefix - 1u;
    ties_to_take = 0;
    rem_k = 0;
  }

  // Pass 1 (bits 21..12): s_hist was zeroed in-place by Pass 0.
  if (rem_k > 0) {
    for (int idx = tx; idx < n_total; idx += kFusedThreads) {
      const uint32_t key = s_keys[idx];
      if ((key & 0xffc00000u) == prefix) {
        atomicAdd(&s_hist[(key >> 12) & 0x3ffu], 1);
      }
    }
    __syncthreads();

    int32_t b1, gt1, cnt1;
    block_hist1024_find_bin(s_hist, s_wsum, rem_k, warp, lane, b1, gt1, cnt1);
    rem_k -= gt1;
    prefix |= (static_cast<uint32_t>(b1) << 12);
    if (rem_k == cnt1 && prefix > 0u) {
      pivot = prefix - 1u;
      ties_to_take = 0;
      rem_k = 0;
    }
  }

  // Pass 2 (bits 11..6, s_hist[0..63]) and Pass 3 (bits 5..0, s_hist[64..127]):
  // both regions were freshly zeroed by Pass 1's block_hist1024_find_bin.
  if (rem_k > 0) {
    for (int idx = tx; idx < n_total; idx += kFusedThreads) {
      const uint32_t key = s_keys[idx];
      if ((key & 0xfffff000u) == prefix) {
        atomicAdd(&s_hist[(key >> 6) & 0x3fu], 1);
      }
    }
    __syncthreads();

    int32_t b2, gt2, cnt2;
    warp_hist64_find_bin(s_hist, rem_k, lane, b2, gt2, cnt2);
    rem_k -= gt2;
    prefix |= (static_cast<uint32_t>(b2) << 6);
    if (rem_k == cnt2 && prefix > 0u) {
      pivot = prefix - 1u;
      ties_to_take = 0;
      rem_k = 0;
    }
  }

  if (rem_k > 0) {
    int32_t* s_hist3 = s_hist + 64;
    for (int idx = tx; idx < n_total; idx += kFusedThreads) {
      const uint32_t key = s_keys[idx];
      if ((key & 0xffffffc0u) == prefix) {
        atomicAdd(&s_hist3[key & 0x3fu], 1);
      }
    }
    __syncthreads();

    int32_t b3, gt3, cnt3;
    warp_hist64_find_bin(s_hist3, rem_k, lane, b3, gt3, cnt3);
    rem_k -= gt3;
    pivot = prefix | static_cast<uint32_t>(b3);
    ties_to_take = rem_k;
  }

  // Phase B: deterministic atomic-free scatter into s_kept_pos / s_kept_key.
  int32_t my_gt = 0;
  int32_t my_eq = 0;
  for (int idx = tx; idx < n_total; idx += kFusedThreads) {
    const uint32_t key = s_keys[idx];
    if (key > pivot) {
      ++my_gt;
    } else if (key == pivot) {
      ++my_eq;
    }
  }

  int32_t w_gt = my_gt;
  int32_t w_eq = my_eq;
#pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const int32_t og = __shfl_up_sync(0xffffffffu, w_gt, delta);
    const int32_t oe = __shfl_up_sync(0xffffffffu, w_eq, delta);
    if (lane >= delta) {
      w_gt += og;
      w_eq += oe;
    }
  }
  const int32_t lane_gt_exc = w_gt - my_gt;
  const int32_t lane_eq_exc = w_eq - my_eq;

  if (lane == 31) {
    s_wsum[warp] = w_gt;
    s_wsum[16 + warp] = w_eq;
  }
  __syncthreads();

  const int32_t wg = (lane < 16) ? s_wsum[lane] : 0;
  const int32_t we = (lane < 16) ? s_wsum[16 + lane] : 0;
  int32_t wg_inc = wg;
  int32_t we_inc = we;
#pragma unroll
  for (int delta = 1; delta < 16; delta <<= 1) {
    const int32_t og = __shfl_up_sync(0xffffffffu, wg_inc, delta);
    const int32_t oe = __shfl_up_sync(0xffffffffu, we_inc, delta);
    if (lane >= delta) {
      wg_inc += og;
      we_inc += oe;
    }
  }
  const int32_t total_gt = __shfl_sync(0xffffffffu, wg_inc, 15);
  const int32_t warp_gt_exc = __shfl_sync(0xffffffffu, wg_inc - wg, warp);
  const int32_t warp_eq_exc = __shfl_sync(0xffffffffu, we_inc - we, warp);

  int32_t gt_pos = warp_gt_exc + lane_gt_exc;
  int32_t eq_pos = warp_eq_exc + lane_eq_exc;

  for (int idx = tx; idx < n_total; idx += kFusedThreads) {
    const uint32_t key = s_keys[idx];
    if (key > pivot) {
      s_kept_pos[gt_pos] = idx;
      s_kept_key[gt_pos] = key;
      ++gt_pos;
    } else if (key == pivot && eq_pos < ties_to_take) {
      const int32_t dst = total_gt + eq_pos;
      s_kept_pos[dst] = idx;
      s_kept_key[dst] = key;
      ++eq_pos;
    }
  }
  __syncthreads();
}

// 4-way batched in-place carry compaction from s_kept_pos/s_kept_key + cutoff update.
__device__ __forceinline__ void block_compact_carry_from_smem(
    uint32_t* __restrict__ carry_u32,
    int64_t score_base,
    int64_t idx_base,
    int32_t topk,
    int tx,
    int warp,
    int lane,
    const uint32_t* __restrict__ stage_u32,
    int32_t* __restrict__ s_wsum,
    float* __restrict__ s_cutoff,
    int32_t* __restrict__ s_count,
    uint8_t* __restrict__ s_trimmed,
    int q_l) {
  const int32_t* s_kept_pos = reinterpret_cast<const int32_t*>(stage_u32 + 4096);
  const uint32_t* s_kept_key = stage_u32 + 6144;

  const int j0 = tx;
  const int j1 = tx + 512;
  const int j2 = tx + 1024;
  const int j3 = tx + 1536;
  uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
  uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
  float min_val = INFINITY;

  if (j0 < topk) {
    const int32_t p0 = s_kept_pos[j0];
    k0 = carry_u32[idx_base + p0];
    b0 = sortable_u32_to_f32_bits(s_kept_key[j0]);
    min_val = fminf(min_val, __uint_as_float(b0));
  }
  if (j1 < topk) {
    const int32_t p1 = s_kept_pos[j1];
    k1 = carry_u32[idx_base + p1];
    b1 = sortable_u32_to_f32_bits(s_kept_key[j1]);
    min_val = fminf(min_val, __uint_as_float(b1));
  }
  if (j2 < topk) {
    const int32_t p2 = s_kept_pos[j2];
    k2 = carry_u32[idx_base + p2];
    b2 = sortable_u32_to_f32_bits(s_kept_key[j2]);
    min_val = fminf(min_val, __uint_as_float(b2));
  }
  if (j3 < topk) {
    const int32_t p3 = s_kept_pos[j3];
    k3 = carry_u32[idx_base + p3];
    b3 = sortable_u32_to_f32_bits(s_kept_key[j3]);
    min_val = fminf(min_val, __uint_as_float(b3));
  }

#pragma unroll
  for (int delta = 16; delta >= 1; delta >>= 1) {
    min_val = fminf(min_val, __shfl_xor_sync(0xffffffffu, min_val, delta));
  }
  if (lane == 0) {
    s_wsum[warp] = static_cast<int32_t>(__float_as_uint(min_val));
  }

  // Ensure all 4 batched idx reads retire into registers before CTA-wide in-place write.
  (void)retire_u32_and_sync_warp(k0 ^ k1 ^ k2 ^ k3);
  __syncthreads();

  if (j0 < topk) {
    carry_u32[score_base + j0] = b0;
    carry_u32[idx_base + j0] = k0;
  }
  if (j1 < topk) {
    carry_u32[score_base + j1] = b1;
    carry_u32[idx_base + j1] = k1;
  }
  if (j2 < topk) {
    carry_u32[score_base + j2] = b2;
    carry_u32[idx_base + j2] = k2;
  }
  if (j3 < topk) {
    carry_u32[score_base + j3] = b3;
    carry_u32[idx_base + j3] = k3;
  }

  if (warp == 0) {
    float wm = (lane < 16) ? __uint_as_float(static_cast<uint32_t>(s_wsum[lane])) : INFINITY;
#pragma unroll
    for (int delta = 8; delta >= 1; delta >>= 1) {
      wm = fminf(wm, __shfl_xor_sync(0xffffffffu, wm, delta));
    }
    if (lane == 0) {
      s_cutoff[q_l] = wm;
      s_count[q_l] = topk;
      s_trimmed[q_l] = 1;
    }
  }
  __syncthreads();
}

// Compute per-lane admission predicates and 4-lane warp-quad prefix offsets.
__device__ __forceinline__ void prepare_quad_4(
    float s0,
    float s1,
    float s2,
    float s3,
    int32_t k0,
    int32_t k1,
    int32_t k2,
    int32_t k3,
    int32_t q_start,
    int32_t q_end,
    float q_cut,
    uint8_t q_trimmed,
    int tid,
    bool& p0,
    bool& p1,
    bool& p2,
    bool& p3,
    int32_t& pref,
    int32_t& lane_off) {
  const bool no_cut = (q_trimmed == 0);
  p0 = (k0 >= q_start) && (k0 < q_end) && (no_cut || s0 > q_cut);
  p1 = (k1 >= q_start) && (k1 < q_end) && (no_cut || s1 > q_cut);
  p2 = (k2 >= q_start) && (k2 < q_end) && (no_cut || s2 > q_cut);
  p3 = (k3 >= q_start) && (k3 < q_end) && (no_cut || s3 > q_cut);
  const int32_t my_cnt = static_cast<int32_t>(p0) + static_cast<int32_t>(p1) +
                         static_cast<int32_t>(p2) + static_cast<int32_t>(p3);
  pref = my_cnt;
  const int32_t c1 = __shfl_up_sync(0xffffffffu, pref, 1);
  if (tid >= 1) pref += c1;
  const int32_t c2 = __shfl_up_sync(0xffffffffu, pref, 2);
  if (tid >= 2) pref += c2;
  lane_off = pref - my_cnt;
}

__device__ __forceinline__ void store_quad_4(
    int q_local,
    int32_t base,
    int32_t lane_off,
    bool p0,
    bool p1,
    bool p2,
    bool p3,
    float s0,
    float s1,
    float s2,
    float s3,
    int32_t k0,
    int32_t k1,
    int32_t k2,
    int32_t k3,
    uint32_t* __restrict__ carry_u32,
    int64_t cta_carry_word_base,
    int32_t carry_cap) {
  if (p0 || p1 || p2 || p3) {
    int32_t slot = base + lane_off;
    const int64_t q_score_base =
        cta_carry_word_base + static_cast<int64_t>(q_local) * static_cast<int64_t>(2 * carry_cap);
    const int64_t q_idx_base = q_score_base + carry_cap;
    if (p0) {
      carry_u32[q_score_base + slot] = __float_as_uint(s0);
      carry_u32[q_idx_base + slot] = static_cast<uint32_t>(k0);
      ++slot;
    }
    if (p1) {
      carry_u32[q_score_base + slot] = __float_as_uint(s1);
      carry_u32[q_idx_base + slot] = static_cast<uint32_t>(k1);
      ++slot;
    }
    if (p2) {
      carry_u32[q_score_base + slot] = __float_as_uint(s2);
      carry_u32[q_idx_base + slot] = static_cast<uint32_t>(k2);
      ++slot;
    }
    if (p3) {
      carry_u32[q_score_base + slot] = __float_as_uint(s3);
      carry_u32[q_idx_base + slot] = static_cast<uint32_t>(k3);
    }
  }
}

// Accumulate one query head's weighted ReLU FP8 MMA scores into 8 running sums.
__device__ __forceinline__ void score_head_into_sums(
    uint32_t q_head_base,
    const uint32_t q_ldm_off[kKTiles],
    const uint32_t kb[kKTiles][4],
    float wl,
    float wh,
    float& sum_lo0,
    float& sum_lo1,
    float& sum_lo2,
    float& sum_lo3,
    float& sum_hi0,
    float& sum_hi1,
    float& sum_hi2,
    float& sum_hi3) {
  float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
  float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
#pragma unroll
  for (int ki = 0; ki < kKTiles; ++ki) {
    uint32_t qa0, qa1, qa2, qa3;
    ldmatrix_x4(qa0, qa1, qa2, qa3, q_head_base + q_ldm_off[ki]);
    mma_m16n8k32_e4m3_f32(a00, a01, a02, a03, qa0, qa1, qa2, qa3, kb[ki][0], kb[ki][1]);
    mma_m16n8k32_e4m3_f32(a10, a11, a12, a13, qa0, qa1, qa2, qa3, kb[ki][2], kb[ki][3]);
  }
  sum_lo0 = fmaf(fmaxf(a00, 0.0f), wl, sum_lo0);
  sum_lo1 = fmaf(fmaxf(a01, 0.0f), wl, sum_lo1);
  sum_lo2 = fmaf(fmaxf(a10, 0.0f), wl, sum_lo2);
  sum_lo3 = fmaf(fmaxf(a11, 0.0f), wl, sum_lo3);
  sum_hi0 = fmaf(fmaxf(a02, 0.0f), wh, sum_hi0);
  sum_hi1 = fmaf(fmaxf(a03, 0.0f), wh, sum_hi1);
  sum_hi2 = fmaf(fmaxf(a12, 0.0f), wh, sum_hi2);
  sum_hi3 = fmaf(fmaxf(a13, 0.0f), wh, sum_hi3);
}

struct RaggedTopkArgs {
  const uint8_t* q;
  const float* weights;
  const uint8_t* k;
  const float* k_scales;
  const int32_t* starts;
  const int32_t* ends;
  uint32_t* carry_u32;
  int32_t* out_indices;
  uint32_t* shared_cutoff;   // optional [M] sortable u32 max cutoff across split-K CTAs
  int32_t* split_counts;     // optional [M, split_k] final candidate count per (q, split)
  int64_t q_stride_row;
  int64_t q_stride_head;
  int64_t w_stride_row;
  int64_t k_stride_row;
  int64_t out_stride_row;
  int32_t num_rows;
  int32_t num_keys;
  int32_t topk;
  int32_t carry_cap;
  int32_t split_k;
  bool q_16b_aligned;
  bool use_pdl;
};

struct PagedTopkArgs {
  const uint8_t* q;
  const float* weights;
  const uint8_t* k_cache;
  const int32_t* block_table;
  const int32_t* context_lens;
  const int32_t* row_to_req;
  uint32_t* carry_u32;
  int32_t* out_indices;
  uint32_t* shared_cutoff;   // optional [M] sortable u32 max cutoff across split-K CTAs
  int32_t* split_counts;     // optional [M, split_k] final candidate count per (q, split)
  int64_t q_stride_row;
  int64_t q_stride_head;
  int64_t w_stride_row;
  int64_t kv_page_stride_bytes;
  int64_t pt_stride_row;
  int64_t out_stride_row;
  int32_t num_rows;
  int32_t num_pages;
  int32_t max_pages;
  int32_t topk;
  int32_t carry_cap;
  int32_t split_k;
  bool block_table_per_req;
  bool q_16b_aligned;
  bool use_pdl;
};

struct MergeSplitsArgs {
  const uint32_t* carry_u32;
  const int32_t* split_counts;
  int32_t* out_indices;
  int64_t out_stride_row;
  int32_t num_rows;
  int32_t split_k;
  int32_t topk;
  int32_t carry_cap;
  bool use_pdl;
};

template <int kHeads, int kQTile>
constexpr size_t fused_topk_smem_bytes() {
  constexpr int kSmemQRows = (kQTile < 16) ? 16 : kQTile;
  constexpr int kQSmemHeads = (kHeads > 8) ? 8 : kHeads;
  constexpr size_t kQBytes = static_cast<size_t>(kSmemQRows) * kQSmemHeads * kHeadDim;
  constexpr size_t kKBytes = static_cast<size_t>(2) * kFusedStageKBytes;  // 65536 B
  constexpr size_t kKsBytes = static_cast<size_t>(2) * kFusedStepTokens * sizeof(float);  // 2048 B
  constexpr size_t kWBytes = ((static_cast<size_t>(kSmemQRows) * kHeads * sizeof(float) + 127u) & ~127u);
  constexpr size_t kMetaBytes = 2048u;  // starts/ends/count/cutoff/trimmed/ctrl/wsum/admit_cnt
  return kQBytes + kKBytes + kKsBytes + kWBytes + kMetaBytes;
}

// ============================================================================
// Kernel 4A: Fused Ragged Prefill In-SMEM 10+10+6+6 Radix-TopK
// ============================================================================

template <int kHeads, int kQTile, bool kL2Stream>
__global__ void __launch_bounds__(kFusedThreads, 1)
sparse_mqa_indexer_ragged_topk_kernel(const __grid_constant__ RaggedTopkArgs args) {
  static_assert(kHeads == 4 || kHeads == 8 || kHeads == 16, "kHeads must be 4, 8, or 16");
  static_assert(kQTile == 16 || kQTile == 32, "Ragged fused topk supports kQTile in {16, 32}");
  static_assert(kHeads == 4 || kQTile == 16, "kQTile=32 is for kHeads==4");

  constexpr int kQGroups = kQTile / 16;
  constexpr bool kChunkedHeads = (kHeads > 8);
  constexpr int kQSmemHeads = kChunkedHeads ? 8 : kHeads;
  constexpr int kQBytes = kQTile * kQSmemHeads * kHeadDim;
  constexpr int kKsOffset = 2 * kFusedStageKBytes;  // 65536 B

  const int tx = static_cast<int>(threadIdx.x);
  const int block_id = static_cast<int>(blockIdx.x);
  const int grid_dim = static_cast<int>(gridDim.x);
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int group_id = lane >> 2;
  const int tid = lane & 3;

  // Dynamic SMEM partitioning (128B aligned).
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* s_q = smem_raw;
  uint8_t* s_k_union = s_q + kQBytes;
  float* s_ks = reinterpret_cast<float*>(s_k_union + kKsOffset);
  float* s_w = reinterpret_cast<float*>(s_k_union + kKsOffset + 2 * kFusedStepTokens * sizeof(float));
  constexpr size_t kWBytesAligned =
      ((static_cast<size_t>(kQTile) * kHeads * sizeof(float) + 127u) & ~127u);
  uint8_t* s_meta = reinterpret_cast<uint8_t*>(s_w) + kWBytesAligned;
  int32_t* s_start = reinterpret_cast<int32_t*>(s_meta);                    // [kQTile]
  int32_t* s_end = s_start + 32;                                            // [kQTile]
  int32_t* s_count = s_end + 32;                                            // [kQTile]
  float* s_cutoff = reinterpret_cast<float*>(s_count + 32);                 // [kQTile]
  int32_t* s_ctrl = reinterpret_cast<int32_t*>(s_cutoff + 32);              // [16]
  int32_t* s_wsum = s_ctrl + 16;                                            // [36]
  int32_t* s_admit_cnt = s_wsum + 48;                                       // [256] (1024 B)
  uint8_t* s_trimmed = reinterpret_cast<uint8_t*>(s_admit_cnt + 256);       // [32]

  const uint32_t s_q_base = smem_u32addr(s_q);
  const uint32_t s_k_base0 = smem_u32addr(s_k_union);
  const uint32_t s_k_base1 = s_k_base0 + static_cast<uint32_t>(kFusedStageKBytes);
  uint32_t* s_stage0_u32 = reinterpret_cast<uint32_t*>(s_k_union);
  uint32_t* s_stage1_u32 = reinterpret_cast<uint32_t*>(s_k_union + kFusedStageKBytes);

  // Precompute cp.async K-stage offsets (512 threads x 4 x 16B = 32 KiB = 256 keys).
  const int cp_page_slot = tx >> 7;      // 0..3
  const int tx_in_page = tx & 127;       // 0..127
  const int cp_tok0 = tx_in_page >> 3;   // 0..15
  const int cp_vec = tx_in_page & 7;     // 0..7
  const int cp_sw_vec = swizzle_128b(cp_tok0, cp_vec);
  const int cp_row_base = cp_page_slot * 64 + cp_tok0;
  const uint32_t k_cp_dst0 = static_cast<uint32_t>((cp_row_base + 0) * kHeadDim + cp_sw_vec * 16);
  const uint32_t k_cp_dst1 = static_cast<uint32_t>((cp_row_base + 16) * kHeadDim + cp_sw_vec * 16);
  const uint32_t k_cp_dst2 = static_cast<uint32_t>((cp_row_base + 32) * kHeadDim + cp_sw_vec * 16);
  const uint32_t k_cp_dst3 = static_cast<uint32_t>((cp_row_base + 48) * kHeadDim + cp_sw_vec * 16);
  const int cp_byte_in_row = cp_vec * 16;

  // Precompute ldmatrix.x4 offsets for Q (A-fragment) and K (B-fragment).
  uint32_t q_ldm_off[kKTiles];
  uint32_t k_ldm_off[kKTiles];
  {
    const int q_row = lane & 15;
    const int q_half = lane >> 4;
    const int k_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int k_half = (lane >> 3) & 1;
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      q_ldm_off[ki] =
          static_cast<uint32_t>(q_row * kHeadDim + swizzle_128b(q_row, 2 * ki + q_half) * 16);
      k_ldm_off[ki] =
          static_cast<uint32_t>(k_row * kHeadDim + swizzle_128b(k_row, 2 * ki + k_half) * 16);
    }
  }

  pdl_wait(args.use_pdl);

  const int32_t topk = args.topk;
  const int32_t carry_cap = args.carry_cap;
  const int32_t trim_trigger = carry_cap - kFusedStepTokens;
  const int64_t cta_carry_word_base =
      static_cast<int64_t>(block_id) * static_cast<int64_t>(kQTile) * static_cast<int64_t>(2 * carry_cap);
  const int num_q_tiles = (args.num_rows + kQTile - 1) / kQTile;
  const int q_lo_local = group_id;
  const int q_hi_local = group_id + 8;

  for (int tile_idx = block_id; tile_idx < num_q_tiles; tile_idx += grid_dim) {
    const int q_base = tile_idx * kQTile;
    const int valid_rows = min(kQTile, args.num_rows - q_base);

    if (tx < kQTile) {
      const int qg = q_base + tx;
      int32_t s = 0;
      int32_t e = 0;
      if (qg < args.num_rows) {
        s = max(0, min(__ldg(args.starts + qg), args.num_keys));
        e = max(s, min(__ldg(args.ends + qg), args.num_keys));
      }
      s_start[tx] = s;
      s_end[tx] = e;
      s_count[tx] = 0;
      s_cutoff[tx] = -INFINITY;
      s_trimmed[tx] = 0;
    }
    if (tx == 0) {
      s_ctrl[0] = 0;  // need_trim
    }
    __syncthreads();

    // Warp 0 reduces tile_start_min, tile_end_max, tile_max_len across valid_rows.
    if (warp == 0) {
      int32_t s_min = args.num_keys;
      int32_t e_max = 0;
      int32_t max_len = 0;
      if (lane < valid_rows) {
        const int32_t s = s_start[lane];
        const int32_t e = s_end[lane];
        const int32_t len = e - s;
        if (len > 0) {
          s_min = s;
          e_max = e;
          max_len = len;
        }
      }
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        s_min = min(s_min, __shfl_xor_sync(0xffffffffu, s_min, delta));
        e_max = max(e_max, __shfl_xor_sync(0xffffffffu, e_max, delta));
        max_len = max(max_len, __shfl_xor_sync(0xffffffffu, max_len, delta));
      }
      if (lane == 0) {
        s_ctrl[1] = s_min;
        s_ctrl[2] = e_max;
        s_ctrl[3] = max_len;
      }
    }
    __syncthreads();

    const int32_t tile_start_min = s_ctrl[1];
    const int32_t tile_end_max = s_ctrl[2];
    const int32_t tile_max_len = s_ctrl[3];

    // Trivial fast path: every query row in this tile has valid_len <= topk -> zero K loads!
    if (tile_max_len <= topk) {
      for (int q_l = 0; q_l < valid_rows; ++q_l) {
        const int qg = q_base + q_l;
        const int32_t s = s_start[q_l];
        const int32_t len = s_end[q_l] - s;
        int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;
        for (int pos = tx; pos < topk; pos += kFusedThreads) {
          out_row[pos] = (pos < len) ? (s + pos) : -1;
        }
      }
      __syncthreads();
      continue;
    }

    // Load per-head weights into SMEM.
    for (int v = tx; v < kQTile * kHeads; v += kFusedThreads) {
      const int ql = v / kHeads;
      const int h = v - ql * kHeads;
      const int qg = q_base + ql;
      s_w[v] = (qg < args.num_rows)
                   ? __ldg(args.weights + static_cast<int64_t>(qg) * args.w_stride_row + h)
                   : 0.0f;
    }

    // Load Q into SMEM (or registers for chunked H=16 mode).
    constexpr int kNumHChunks = (kHeads + kQSmemHeads - 1) / kQSmemHeads;
    constexpr int kQChunkSlots = (16 * kQSmemHeads * 8 + kFusedThreads - 1) / kFusedThreads;
    uint4 q_reg_chunks[kChunkedHeads ? (kNumHChunks * kQChunkSlots) : 1];

    if constexpr (!kChunkedHeads) {
      constexpr int kTotalQVecs = kQTile * kHeads * 8;
      if (args.q_16b_aligned) {
        for (int v = tx; v < kTotalQVecs; v += kFusedThreads) {
          const int col = v & 7;
          const int row_vh = v >> 3;
          const int ql = row_vh / kHeads;
          const int h = row_vh - ql * kHeads;
          const int qg = q_base + ql;
          const int q_sub = ql >> 4;
          const int ql_in_sub = ql & 15;
          const uint32_t dst_addr =
              s_q_base +
              static_cast<uint32_t>((q_sub * kHeads + h) * (16 * kHeadDim) +
                                    ql_in_sub * kHeadDim + swizzle_128b(ql_in_sub, col) * 16);
          const bool valid_q = (qg < args.num_rows);
          const uint8_t* src_ptr =
              valid_q ? (args.q + static_cast<int64_t>(qg) * args.q_stride_row +
                         static_cast<int64_t>(h) * args.q_stride_head + col * 16)
                      : args.q;
          cp_async_cg_16b_l2_256<false>(dst_addr, src_ptr, valid_q ? 16 : 0);
        }
        cp_async_commit();
        cp_async_wait<0>();
      } else {
        for (int v = tx; v < kTotalQVecs; v += kFusedThreads) {
          const int col = v & 7;
          const int row_vh = v >> 3;
          const int ql = row_vh / kHeads;
          const int h = row_vh - ql * kHeads;
          const int qg = q_base + ql;
          const int q_sub = ql >> 4;
          const int ql_in_sub = ql & 15;
          uint32_t* dst = reinterpret_cast<uint32_t*>(
              s_q + (q_sub * kHeads + h) * (16 * kHeadDim) + ql_in_sub * kHeadDim +
              swizzle_128b(ql_in_sub, col) * 16);
          if (qg < args.num_rows) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                args.q + static_cast<int64_t>(qg) * args.q_stride_row +
                static_cast<int64_t>(h) * args.q_stride_head + col * 16);
            dst[0] = __ldg(src + 0);
            dst[1] = __ldg(src + 1);
            dst[2] = __ldg(src + 2);
            dst[3] = __ldg(src + 3);
          } else {
            dst[0] = dst[1] = dst[2] = dst[3] = 0u;
          }
        }
      }
    } else {
      // H=16 chunked-head mode (kQTile=16, kQSmemHeads=8): preload both 8-head chunks into regs.
#pragma unroll
      for (int hc = 0; hc < kNumHChunks; ++hc) {
        constexpr int kChunkVecs = 16 * kQSmemHeads * 8;
#pragma unroll
        for (int slot = 0; slot < kQChunkSlots; ++slot) {
          const int v = tx + slot * kFusedThreads;
          uint4 qv = make_uint4(0u, 0u, 0u, 0u);
          if (v < kChunkVecs) {
            const int col = v & 7;
            const int row_vh = v >> 3;
            const int ql = row_vh / kQSmemHeads;
            const int h_loc = row_vh - ql * kQSmemHeads;
            const int h_glb = hc * kQSmemHeads + h_loc;
            const int qg = q_base + ql;
            if (qg < args.num_rows && h_glb < kHeads) {
              const uint8_t* src = args.q + static_cast<int64_t>(qg) * args.q_stride_row +
                                   static_cast<int64_t>(h_glb) * args.q_stride_head + col * 16;
              if (args.q_16b_aligned) {
                qv = __ldg(reinterpret_cast<const uint4*>(src));
              } else {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
                qv = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
              }
            }
          }
          q_reg_chunks[hc * kQChunkSlots + slot] = qv;
        }
      }
    }
    __syncthreads();

    // Pin weights & bounds in registers for kQGroups == 1 && kHeads <= 4.
    float w_lo_reg[kHeads <= 4 ? kHeads : 1];
    float w_hi_reg[kHeads <= 4 ? kHeads : 1];
    if constexpr (kQGroups == 1 && kHeads <= 4) {
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        w_lo_reg[h] = s_w[q_lo_local * kHeads + h];
        w_hi_reg[h] = s_w[q_hi_local * kHeads + h];
      }
    }

    int32_t q_s_lo_reg = s_start[q_lo_local];
    int32_t q_e_lo_reg = s_end[q_lo_local];
    int32_t q_s_hi_reg = s_start[q_hi_local];
    int32_t q_e_hi_reg = s_end[q_hi_local];
    float q_cut_lo_reg = -INFINITY;
    float q_cut_hi_reg = -INFINITY;
    uint8_t q_trim_lo_reg = 0;
    uint8_t q_trim_hi_reg = 0;

    const int32_t span = tile_end_max - tile_start_min;
    const int32_t num_steps = (span + kFusedStepTokens - 1) / kFusedStepTokens;

    auto issue_ragged_step = [&](int stage_idx, int32_t step_k_base) __attribute__((always_inline)) {
      const uint32_t stage_k_base = (stage_idx == 0) ? s_k_base0 : s_k_base1;
      const uint8_t* k_col_ptr = args.k + cp_byte_in_row;
      if (step_k_base + kFusedStepTokens <= args.num_keys) {
        const uint8_t* base_row =
            k_col_ptr + static_cast<int64_t>(step_k_base + cp_row_base) * args.k_stride_row;
        cp_async_cg_16b_l2_256_full<kL2Stream>(stage_k_base + k_cp_dst0, base_row);
        cp_async_cg_16b_l2_256_full<kL2Stream>(
            stage_k_base + k_cp_dst1, base_row + static_cast<int64_t>(16) * args.k_stride_row);
        cp_async_cg_16b_l2_256_full<kL2Stream>(
            stage_k_base + k_cp_dst2, base_row + static_cast<int64_t>(32) * args.k_stride_row);
        cp_async_cg_16b_l2_256_full<kL2Stream>(
            stage_k_base + k_cp_dst3, base_row + static_cast<int64_t>(48) * args.k_stride_row);
      } else {
        const int32_t k0 = step_k_base + cp_row_base;
        const int32_t k1 = k0 + 16;
        const int32_t k2 = k0 + 32;
        const int32_t k3 = k0 + 48;
        cp_async_cg_16b_l2_256<kL2Stream>(
            stage_k_base + k_cp_dst0,
            (k0 < args.num_keys) ? (k_col_ptr + static_cast<int64_t>(k0) * args.k_stride_row) : args.k,
            (k0 < args.num_keys) ? 16 : 0);
        cp_async_cg_16b_l2_256<kL2Stream>(
            stage_k_base + k_cp_dst1,
            (k1 < args.num_keys) ? (k_col_ptr + static_cast<int64_t>(k1) * args.k_stride_row) : args.k,
            (k1 < args.num_keys) ? 16 : 0);
        cp_async_cg_16b_l2_256<kL2Stream>(
            stage_k_base + k_cp_dst2,
            (k2 < args.num_keys) ? (k_col_ptr + static_cast<int64_t>(k2) * args.k_stride_row) : args.k,
            (k2 < args.num_keys) ? 16 : 0);
        cp_async_cg_16b_l2_256<kL2Stream>(
            stage_k_base + k_cp_dst3,
            (k3 < args.num_keys) ? (k_col_ptr + static_cast<int64_t>(k3) * args.k_stride_row) : args.k,
            (k3 < args.num_keys) ? 16 : 0);
      }
      cp_async_commit();
      if (tx < kFusedStepTokens) {
        const int32_t ki = step_k_base + tx;
        s_ks[stage_idx * kFusedStepTokens + tx] =
            (ki < args.num_keys) ? __ldg(args.k_scales + ki) : 0.0f;
      }
    };

    // Prime stage 0 (scanning backwards from newest keys for fastest cutoff tightening!).
    issue_ragged_step(0, tile_start_min + (num_steps - 1) * kFusedStepTokens);

    for (int step = 0; step < num_steps; ++step) {
      const int cur_stage = step & 1;
      const int nxt_stage = 1 - cur_stage;
      const bool has_next = (step + 1) < num_steps;
      if (has_next) {
        const int32_t nxt_k_base = tile_start_min + (num_steps - 2 - step) * kFusedStepTokens;
        issue_ragged_step(nxt_stage, nxt_k_base);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const uint32_t cur_k_base = (cur_stage == 0) ? s_k_base0 : s_k_base1;
      uint32_t* cur_stage_u32 = (cur_stage == 0) ? s_stage0_u32 : s_stage1_u32;
      const int32_t cur_k_step_base = tile_start_min + (num_steps - 1 - step) * kFusedStepTokens;
      const int32_t kg = cur_k_step_base + warp * 16 + 2 * tid;
      const int ks_off = cur_stage * kFusedStepTokens + warp * 16 + 2 * tid;
      const float ks0 = s_ks[ks_off + 0];
      const float ks1 = s_ks[ks_off + 1];
      const float ks2 = s_ks[ks_off + 8];
      const float ks3 = s_ks[ks_off + 9];

      // Preload K fragments ONCE per step and reuse across all heads & 16-query subtiles.
      uint32_t kb[kKTiles][4];
#pragma unroll
      for (int ki = 0; ki < kKTiles; ++ki) {
        ldmatrix_x4(kb[ki][0], kb[ki][1], kb[ki][2], kb[ki][3], cur_k_base + k_ldm_off[ki]);
      }

#pragma unroll
      for (int q_sub = 0; q_sub < kQGroups; ++q_sub) {
        if (q_base + q_sub * 16 < args.num_rows) {
          const int q_lo_cur = q_sub * 16 + q_lo_local;
          const int q_hi_cur = q_sub * 16 + q_hi_local;
          float sum_lo0 = 0.0f, sum_lo1 = 0.0f, sum_lo2 = 0.0f, sum_lo3 = 0.0f;
          float sum_hi0 = 0.0f, sum_hi1 = 0.0f, sum_hi2 = 0.0f, sum_hi3 = 0.0f;

          if constexpr (kChunkedHeads) {
#pragma unroll
            for (int hc = 0; hc < kNumHChunks; ++hc) {
              constexpr int kChunkVecs = 16 * kQSmemHeads * 8;
#pragma unroll
              for (int slot = 0; slot < kQChunkSlots; ++slot) {
                const int v = tx + slot * kFusedThreads;
                if (v < kChunkVecs) {
                  const int col = v & 7;
                  const int row_vh = v >> 3;
                  const int ql = row_vh / kQSmemHeads;
                  const int h_loc = row_vh - ql * kQSmemHeads;
                  uint4* dst = reinterpret_cast<uint4*>(
                      s_q + h_loc * (16 * kHeadDim) + ql * kHeadDim + swizzle_128b(ql, col) * 16);
                  *dst = q_reg_chunks[hc * kQChunkSlots + slot];
                }
              }
              __syncthreads();
#pragma unroll
              for (int h_loc = 0; h_loc < kQSmemHeads; ++h_loc) {
                const int h_glb = hc * kQSmemHeads + h_loc;
                const uint32_t q_head_base =
                    s_q_base + static_cast<uint32_t>(h_loc * (16 * kHeadDim));
                const float wl = s_w[q_lo_cur * kHeads + h_glb];
                const float wh = s_w[q_hi_cur * kHeads + h_glb];
                score_head_into_sums(
                    q_head_base, q_ldm_off, kb, wl, wh,
                    sum_lo0, sum_lo1, sum_lo2, sum_lo3,
                    sum_hi0, sum_hi1, sum_hi2, sum_hi3);
              }
              if (hc + 1 < kNumHChunks) __syncthreads();
            }
          } else {
            const uint32_t q_sub_base =
                s_q_base + static_cast<uint32_t>(q_sub * kHeads * (16 * kHeadDim));
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
              const uint32_t q_head_base =
                  q_sub_base + static_cast<uint32_t>(h * (16 * kHeadDim));
              float wl, wh;
              if constexpr (kQGroups == 1 && kHeads <= 4) {
                wl = w_lo_reg[h];
                wh = w_hi_reg[h];
              } else {
                wl = s_w[q_lo_cur * kHeads + h];
                wh = s_w[q_hi_cur * kHeads + h];
              }
              score_head_into_sums(
                  q_head_base, q_ldm_off, kb, wl, wh,
                  sum_lo0, sum_lo1, sum_lo2, sum_lo3,
                  sum_hi0, sum_hi1, sum_hi2, sum_hi3);
            }
          }

          const float s_lo0 = sum_lo0 * ks0;
          const float s_lo1 = sum_lo1 * ks1;
          const float s_lo2 = sum_lo2 * ks2;
          const float s_lo3 = sum_lo3 * ks3;
          const float s_hi0 = sum_hi0 * ks0;
          const float s_hi1 = sum_hi1 * ks1;
          const float s_hi2 = sum_hi2 * ks2;
          const float s_hi3 = sum_hi3 * ks3;

          int32_t q_s_lo, q_e_lo, q_s_hi, q_e_hi;
          float q_cut_lo, q_cut_hi;
          uint8_t q_tr_lo, q_tr_hi;
          if constexpr (kQGroups == 1) {
            q_s_lo = q_s_lo_reg; q_e_lo = q_e_lo_reg;
            q_s_hi = q_s_hi_reg; q_e_hi = q_e_hi_reg;
            q_cut_lo = q_cut_lo_reg; q_cut_hi = q_cut_hi_reg;
            q_tr_lo = q_trim_lo_reg; q_tr_hi = q_trim_hi_reg;
          } else {
            q_s_lo = s_start[q_lo_cur]; q_e_lo = s_end[q_lo_cur];
            q_s_hi = s_start[q_hi_cur]; q_e_hi = s_end[q_hi_cur];
            q_cut_lo = s_cutoff[q_lo_cur]; q_cut_hi = s_cutoff[q_hi_cur];
            q_tr_lo = s_trimmed[q_lo_cur]; q_tr_hi = s_trimmed[q_hi_cur];
          }

          bool p_lo0, p_lo1, p_lo2, p_lo3, p_hi0, p_hi1, p_hi2, p_hi3;
          int32_t pref_lo, lane_off_lo, pref_hi, lane_off_hi;
          prepare_quad_4(
              s_lo0, s_lo1, s_lo2, s_lo3, kg, kg + 1, kg + 8, kg + 9,
              q_s_lo, q_e_lo, q_cut_lo, q_tr_lo, tid,
              p_lo0, p_lo1, p_lo2, p_lo3, pref_lo, lane_off_lo);
          prepare_quad_4(
              s_hi0, s_hi1, s_hi2, s_hi3, kg, kg + 1, kg + 8, kg + 9,
              q_s_hi, q_e_hi, q_cut_hi, q_tr_hi, tid,
              p_hi0, p_hi1, p_hi2, p_hi3, pref_hi, lane_off_hi);

          if (tid == 3) {
            s_admit_cnt[group_id * 16 + warp] = pref_lo;
            s_admit_cnt[(group_id + 8) * 16 + warp] = pref_hi;
          }
          __syncthreads();

          // Warp `warp` computes the 16-warp deterministic prefix sum for query `q_sub*16 + warp`.
          const int q_scan = q_sub * 16 + warp;
          int32_t old_cnt = (lane == 15) ? s_count[q_scan] : 0;
          old_cnt = __shfl_sync(0xffffffffu, old_cnt, 15);
          const int32_t wc = (lane < 16) ? s_admit_cnt[warp * 16 + lane] : 0;
          int32_t inc = wc;
#pragma unroll
          for (int delta = 1; delta < 16; delta <<= 1) {
            const int32_t prev = __shfl_up_sync(0xffffffffu, inc, delta);
            if (lane >= delta) inc += prev;
          }
          if (lane < 16) {
            s_admit_cnt[warp * 16 + lane] = old_cnt + (inc - wc);
          }
          if (lane == 15) {
            const int32_t new_cnt = old_cnt + inc;
            s_count[q_scan] = new_cnt;
            if (new_cnt > trim_trigger) {
              atomicAdd(&s_ctrl[0], 1);
            }
          }
          __syncthreads();

          const int32_t base_lo = s_admit_cnt[group_id * 16 + warp];
          const int32_t base_hi = s_admit_cnt[(group_id + 8) * 16 + warp];
          store_quad_4(
              q_lo_cur, base_lo, lane_off_lo, p_lo0, p_lo1, p_lo2, p_lo3,
              s_lo0, s_lo1, s_lo2, s_lo3, kg, kg + 1, kg + 8, kg + 9,
              args.carry_u32, cta_carry_word_base, carry_cap);
          store_quad_4(
              q_hi_cur, base_hi, lane_off_hi, p_hi0, p_hi1, p_hi2, p_hi3,
              s_hi0, s_hi1, s_hi2, s_hi3, kg, kg + 1, kg + 8, kg + 9,
              args.carry_u32, cta_carry_word_base, carry_cap);
        }
        __syncthreads();
      }

      if (s_ctrl[0] != 0) {
        // Run exact 512-thread in-SMEM 10+10+6+6 radix inside quiescent cur_stage (32 KiB).
        for (int q_l = 0; q_l < valid_rows; ++q_l) {
          const int32_t cnt = s_count[q_l];
          if (cnt > topk && (cnt > trim_trigger || s_trimmed[q_l] == 0 || cnt >= topk + 256)) {
            const int64_t q_score_base =
                cta_carry_word_base + static_cast<int64_t>(q_l) * static_cast<int64_t>(2 * carry_cap);
            const int64_t q_idx_base = q_score_base + carry_cap;
            block_radix_select_smem(
                args.carry_u32, q_score_base, cnt, topk, tx, warp, lane, cur_stage_u32, s_wsum);
            block_compact_carry_from_smem(
                args.carry_u32, q_score_base, q_idx_base, topk, tx, warp, lane,
                cur_stage_u32, s_wsum, s_cutoff, s_count, s_trimmed, q_l);
          }
        }
        if (tx == 0) s_ctrl[0] = 0;
        __syncthreads();
        if constexpr (kQGroups == 1) {
          q_cut_lo_reg = s_cutoff[q_lo_local];
          q_cut_hi_reg = s_cutoff[q_hi_local];
          q_trim_lo_reg = s_trimmed[q_lo_local];
          q_trim_hi_reg = s_trimmed[q_hi_local];
        }
      }
    }

    // Tile epilogue: final exact radix select into out_indices using quiescent stage 0 SMEM.
    const int32_t* ep_kept_pos = reinterpret_cast<const int32_t*>(s_stage0_u32 + 4096);
    for (int q_l = 0; q_l < valid_rows; ++q_l) {
      const int qg = q_base + q_l;
      const int32_t cnt = s_count[q_l];
      const int64_t q_score_base =
          cta_carry_word_base + static_cast<int64_t>(q_l) * static_cast<int64_t>(2 * carry_cap);
      const int64_t q_idx_base = q_score_base + carry_cap;
      int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;
      if (cnt > topk) {
        block_radix_select_smem(
            args.carry_u32, q_score_base, cnt, topk, tx, warp, lane, s_stage0_u32, s_wsum);
        for (int pos = tx; pos < topk; pos += kFusedThreads) {
          const int32_t sel_pos = ep_kept_pos[pos];
          out_row[pos] = static_cast<int32_t>(args.carry_u32[q_idx_base + sel_pos]);
        }
        __syncthreads();
      } else {
        for (int pos = tx; pos < topk; pos += kFusedThreads) {
          out_row[pos] =
              (pos < cnt) ? static_cast<int32_t>(args.carry_u32[q_idx_base + pos]) : -1;
        }
      }
    }
    __syncthreads();
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Kernel 4B: Fused Paged Prefill / Decode In-SMEM 10+10+6+6 Radix-TopK
// ============================================================================

template <int kHeads, int kQTile, bool kL2Stream>
__global__ void __launch_bounds__(kFusedThreads, 1)
sparse_mqa_indexer_paged_topk_kernel(const __grid_constant__ PagedTopkArgs args) {
  static_assert(kHeads == 4 || kHeads == 8 || kHeads == 16, "kHeads must be 4, 8, or 16");
  static_assert(kQTile == 1 || kQTile == 16 || kQTile == 32, "Paged fused topk supports kQTile in {1, 16, 32}");
  static_assert(kHeads == 4 || kQTile <= 16, "kQTile=32 is for kHeads==4");

  constexpr int kSmemQRows = (kQTile < 16) ? 16 : kQTile;
  constexpr int kQGroups = kSmemQRows / 16;
  constexpr bool kChunkedHeads = (kHeads > 8);
  constexpr int kQSmemHeads = kChunkedHeads ? 8 : kHeads;
  constexpr int kQBytes = kSmemQRows * kQSmemHeads * kHeadDim;
  constexpr int kKsOffset = 2 * kFusedStageKBytes;  // 65536 B

  const int tx = static_cast<int>(threadIdx.x);
  const int block_id = static_cast<int>(blockIdx.x);
  const int grid_dim = static_cast<int>(gridDim.x);
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int group_id = lane >> 2;
  const int tid = lane & 3;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* s_q = smem_raw;
  uint8_t* s_k_union = s_q + kQBytes;
  float* s_ks = reinterpret_cast<float*>(s_k_union + kKsOffset);
  float* s_w = reinterpret_cast<float*>(s_k_union + kKsOffset + 2 * kFusedStepTokens * sizeof(float));
  constexpr size_t kWBytesAligned =
      ((static_cast<size_t>(kSmemQRows) * kHeads * sizeof(float) + 127u) & ~127u);
  uint8_t* s_meta = reinterpret_cast<uint8_t*>(s_w) + kWBytesAligned;
  int32_t* s_seqlen = reinterpret_cast<int32_t*>(s_meta);                  // [kSmemQRows]
  int32_t* s_req = s_seqlen + 32;                                          // [kSmemQRows]
  int32_t* s_count = s_req + 32;                                           // [kSmemQRows]
  float* s_cutoff = reinterpret_cast<float*>(s_count + 32);                // [kSmemQRows]
  int32_t* s_ctrl = reinterpret_cast<int32_t*>(s_cutoff + 32);             // [16]: 0=need_trim, 6..9=v_s0, 10..13=v_s1, 14=max_len
  int32_t* s_wsum = s_ctrl + 16;                                           // [36]
  int32_t* s_admit_cnt = s_wsum + 48;                                      // [256]
  uint8_t* s_trimmed = reinterpret_cast<uint8_t*>(s_admit_cnt + 256);      // [32]

  const uint32_t s_q_base = smem_u32addr(s_q);
  const uint32_t s_k_base0 = smem_u32addr(s_k_union);
  const uint32_t s_k_base1 = s_k_base0 + static_cast<uint32_t>(kFusedStageKBytes);
  const uint32_t s_ks_base0 = s_k_base0 + static_cast<uint32_t>(kKsOffset);
  const uint32_t s_ks_base1 = s_ks_base0 + static_cast<uint32_t>(kFusedStepTokens * sizeof(float));
  uint32_t* s_stage0_u32 = reinterpret_cast<uint32_t*>(s_k_union);
  uint32_t* s_stage1_u32 = reinterpret_cast<uint32_t*>(s_k_union + kFusedStageKBytes);

  // Precompute 4-page cp.async offsets (keys + scales in 1 commit group).
  const int cp_page_slot = tx >> 7;      // 0..3
  const int tx_in_page = tx & 127;       // 0..127
  const int cp_tok0 = tx_in_page >> 3;   // 0..15
  const int cp_vec = tx_in_page & 7;     // 0..7
  const int cp_sw_vec = swizzle_128b(cp_tok0, cp_vec);
  const int cp_page_byte_off = cp_page_slot * kKeysBytesPerPage;
  const uint32_t k_cp_dst0 =
      static_cast<uint32_t>(cp_page_byte_off + (cp_tok0 + 0) * kHeadDim + cp_sw_vec * 16);
  const uint32_t k_cp_dst1 =
      static_cast<uint32_t>(cp_page_byte_off + (cp_tok0 + 16) * kHeadDim + cp_sw_vec * 16);
  const uint32_t k_cp_dst2 =
      static_cast<uint32_t>(cp_page_byte_off + (cp_tok0 + 32) * kHeadDim + cp_sw_vec * 16);
  const uint32_t k_cp_dst3 =
      static_cast<uint32_t>(cp_page_byte_off + (cp_tok0 + 48) * kHeadDim + cp_sw_vec * 16);
  const int k_cp_src0 = cp_tok0 * kHeadDim + cp_vec * 16;
  const bool ks_cp_active = (tx_in_page < 16);
  const uint32_t ks_cp_dst = static_cast<uint32_t>(cp_page_slot * kScalesBytesPerPage + tx_in_page * 16);
  const int ks_cp_src = kKeysBytesPerPage + tx_in_page * 16;

  uint32_t q_ldm_off[kKTiles];
  uint32_t k_ldm_off[kKTiles];
  {
    const int q_row = lane & 15;
    const int q_half = lane >> 4;
    const int k_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int k_half = (lane >> 3) & 1;
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      q_ldm_off[ki] =
          static_cast<uint32_t>(q_row * kHeadDim + swizzle_128b(q_row, 2 * ki + q_half) * 16);
      k_ldm_off[ki] =
          static_cast<uint32_t>(k_row * kHeadDim + swizzle_128b(k_row, 2 * ki + k_half) * 16);
    }
  }

  pdl_wait(args.use_pdl);

  const int32_t topk = args.topk;
  const int32_t carry_cap = args.carry_cap;
  const int32_t trim_trigger = carry_cap - kFusedStepTokens;
  const int32_t max_width_tokens = args.max_pages * kPageSize;
  const int64_t cta_carry_word_base =
      static_cast<int64_t>(block_id) * static_cast<int64_t>(kQTile) * static_cast<int64_t>(2 * carry_cap);
  const int num_q_tiles = (args.num_rows + kQTile - 1) / kQTile;
  const int my_page_slot = warp >> 2;
  const int k_tok_base_in_page = (warp & 3) * 16;
  const int q_lo_local = group_id;
  const int q_hi_local = group_id + 8;

  for (int tile_idx = block_id; tile_idx < num_q_tiles; tile_idx += grid_dim) {
    const int q_base = tile_idx * kQTile;
    const int valid_rows = min(kQTile, args.num_rows - q_base);

    if (tx < kSmemQRows) {
      const int qg = q_base + tx;
      int32_t sl = 0;
      int32_t rq = -1;
      if (tx < valid_rows) {
        sl = max(0, min(__ldg(args.context_lens + qg), max_width_tokens));
        rq = args.block_table_per_req ? __ldg(args.row_to_req + qg) : qg;
      }
      s_seqlen[tx] = sl;
      s_req[tx] = rq;
      s_count[tx] = 0;
      s_cutoff[tx] = -INFINITY;
      s_trimmed[tx] = 0;
    }
    if (tx == 0) {
      s_ctrl[0] = 0;
    }
    __syncthreads();

    if (warp == 0) {
      int32_t ml = (lane < valid_rows) ? s_seqlen[lane] : 0;
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        ml = max(ml, __shfl_xor_sync(0xffffffffu, ml, delta));
      }
      if (lane == 0) s_ctrl[14] = ml;
    }
    __syncthreads();

    // Trivial fast path: every row in this tile has context_len <= topk.
    if (s_ctrl[14] <= topk) {
      for (int q_l = 0; q_l < valid_rows; ++q_l) {
        const int qg = q_base + q_l;
        const int32_t sl = s_seqlen[q_l];
        int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;
        for (int pos = tx; pos < topk; pos += kFusedThreads) {
          out_row[pos] = (pos < sl) ? pos : -1;
        }
      }
      __syncthreads();
      continue;
    }

    // Load weights into SMEM.
    for (int v = tx; v < kSmemQRows * kHeads; v += kFusedThreads) {
      const int ql = v / kHeads;
      const int h = v - ql * kHeads;
      const int qg = q_base + ql;
      s_w[v] = (ql < valid_rows)
                   ? __ldg(args.weights + static_cast<int64_t>(qg) * args.w_stride_row + h)
                   : 0.0f;
    }

    // Load Q into SMEM (or regs for chunked H=16).
    constexpr int kNumHChunks = (kHeads + kQSmemHeads - 1) / kQSmemHeads;
    constexpr int kQChunkSlots = (16 * kQSmemHeads * 8 + kFusedThreads - 1) / kFusedThreads;
    uint4 q_reg_chunks[kChunkedHeads ? (kNumHChunks * kQChunkSlots) : 1];

    if constexpr (!kChunkedHeads) {
      constexpr int kTotalQVecs = kSmemQRows * kHeads * 8;
      if (args.q_16b_aligned) {
        for (int v = tx; v < kTotalQVecs; v += kFusedThreads) {
          const int col = v & 7;
          const int row_vh = v >> 3;
          const int ql = row_vh / kHeads;
          const int h = row_vh - ql * kHeads;
          const int qg = q_base + ql;
          const int q_sub = ql >> 4;
          const int ql_in_sub = ql & 15;
          const uint32_t dst_addr =
              s_q_base +
              static_cast<uint32_t>((q_sub * kHeads + h) * (16 * kHeadDim) +
                                    ql_in_sub * kHeadDim + swizzle_128b(ql_in_sub, col) * 16);
          const bool valid_q = (ql < valid_rows);
          const uint8_t* src_ptr =
              valid_q ? (args.q + static_cast<int64_t>(qg) * args.q_stride_row +
                         static_cast<int64_t>(h) * args.q_stride_head + col * 16)
                      : args.q;
          cp_async_cg_16b_l2_256<false>(dst_addr, src_ptr, valid_q ? 16 : 0);
        }
        cp_async_commit();
        cp_async_wait<0>();
      } else {
        for (int v = tx; v < kTotalQVecs; v += kFusedThreads) {
          const int col = v & 7;
          const int row_vh = v >> 3;
          const int ql = row_vh / kHeads;
          const int h = row_vh - ql * kHeads;
          const int qg = q_base + ql;
          const int q_sub = ql >> 4;
          const int ql_in_sub = ql & 15;
          uint32_t* dst = reinterpret_cast<uint32_t*>(
              s_q + (q_sub * kHeads + h) * (16 * kHeadDim) + ql_in_sub * kHeadDim +
              swizzle_128b(ql_in_sub, col) * 16);
          if (ql < valid_rows) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                args.q + static_cast<int64_t>(qg) * args.q_stride_row +
                static_cast<int64_t>(h) * args.q_stride_head + col * 16);
            dst[0] = __ldg(src + 0);
            dst[1] = __ldg(src + 1);
            dst[2] = __ldg(src + 2);
            dst[3] = __ldg(src + 3);
          } else {
            dst[0] = dst[1] = dst[2] = dst[3] = 0u;
          }
        }
      }
    } else {
#pragma unroll
      for (int hc = 0; hc < kNumHChunks; ++hc) {
        constexpr int kChunkVecs = 16 * kQSmemHeads * 8;
#pragma unroll
        for (int slot = 0; slot < kQChunkSlots; ++slot) {
          const int v = tx + slot * kFusedThreads;
          uint4 qv = make_uint4(0u, 0u, 0u, 0u);
          if (v < kChunkVecs) {
            const int col = v & 7;
            const int row_vh = v >> 3;
            const int ql = row_vh / kQSmemHeads;
            const int h_loc = row_vh - ql * kQSmemHeads;
            const int h_glb = hc * kQSmemHeads + h_loc;
            const int qg = q_base + ql;
            if (ql < valid_rows && h_glb < kHeads) {
              const uint8_t* src = args.q + static_cast<int64_t>(qg) * args.q_stride_row +
                                   static_cast<int64_t>(h_glb) * args.q_stride_head + col * 16;
              if (args.q_16b_aligned) {
                qv = __ldg(reinterpret_cast<const uint4*>(src));
              } else {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
                qv = make_uint4(__ldg(s32 + 0), __ldg(s32 + 1), __ldg(s32 + 2), __ldg(s32 + 3));
              }
            }
          }
          q_reg_chunks[hc * kQChunkSlots + slot] = qv;
        }
      }
    }
    __syncthreads();

    float w_lo_reg[kHeads <= 4 ? kHeads : 1];
    float w_hi_reg[kHeads <= 4 ? kHeads : 1];
    if constexpr (kQGroups == 1 && kHeads <= 4) {
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        w_lo_reg[h] = s_w[q_lo_local * kHeads + h];
        w_hi_reg[h] = s_w[q_hi_local * kHeads + h];
      }
    }

    // Partition valid_rows by distinct request ID (1 pass for 99.9% of CTAs).
    const int32_t lane_req = (lane < valid_rows) ? s_req[lane] : -1;
    const int32_t lane_sl = (lane < valid_rows) ? s_seqlen[lane] : 0;
    uint32_t pending = (valid_rows == 32) ? 0xffffffffu : ((1u << valid_rows) - 1u);

    while (pending != 0u) {
      const int first_qi = __ffs(static_cast<int>(pending)) - 1;
      const int32_t cur_req = __shfl_sync(0xffffffffu, lane_req, first_qi);
      const uint32_t cur_req_mask =
          __ballot_sync(0xffffffffu, (lane < valid_rows) && (lane_req == cur_req));
      pending &= ~cur_req_mask;

      int32_t req_max_len = ((cur_req_mask >> lane) & 1u) ? lane_sl : 0;
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        req_max_len = max(req_max_len, __shfl_xor_sync(0xffffffffu, req_max_len, delta));
      }
      const int32_t tile_num_pages = min((req_max_len + kPageSize - 1) >> 6, args.max_pages);
      const int32_t num_steps = (tile_num_pages + 3) >> 2;
      if (num_steps <= 0 || cur_req < 0) continue;

      const int32_t* pt_row = args.block_table + static_cast<int64_t>(cur_req) * args.pt_stride_row;

      auto issue_paged_step = [&](int stage_idx, int32_t p_base) __attribute__((always_inline)) {
        const uint32_t stage_k_base = (stage_idx == 0) ? s_k_base0 : s_k_base1;
        const uint32_t stage_ks_base = (stage_idx == 0) ? s_ks_base0 : s_ks_base1;
        const int32_t p_my = p_base - cp_page_slot;
        const int32_t pid_my =
            (p_my >= 0 && p_my < args.max_pages) ? __ldg(pt_row + p_my) : -1;
        const int32_t v_my = (pid_my >= 0 && pid_my < args.num_pages) ? 1 : 0;
        if (tx_in_page == 0) {
          s_ctrl[6 + stage_idx * 4 + cp_page_slot] = v_my;
        }
        if (v_my != 0) {
          const uint8_t* page_ptr =
              args.k_cache + static_cast<int64_t>(pid_my) * args.kv_page_stride_bytes;
          const uint8_t* src0 = page_ptr + k_cp_src0;
          cp_async_cg_16b_l2_256_full<kL2Stream>(stage_k_base + k_cp_dst0, src0);
          cp_async_cg_16b_l2_256_full<kL2Stream>(stage_k_base + k_cp_dst1, src0 + 16 * kHeadDim);
          cp_async_cg_16b_l2_256_full<kL2Stream>(stage_k_base + k_cp_dst2, src0 + 32 * kHeadDim);
          cp_async_cg_16b_l2_256_full<kL2Stream>(stage_k_base + k_cp_dst3, src0 + 48 * kHeadDim);
          if (ks_cp_active) {
            cp_async_cg_16b_l2_256_full<kL2Stream>(stage_ks_base + ks_cp_dst, page_ptr + ks_cp_src);
          }
        }
        cp_async_commit();
      };

      issue_paged_step(0, tile_num_pages - 1);

      for (int step = 0; step < num_steps; ++step) {
        const int cur_stage = step & 1;
        const int nxt_stage = 1 - cur_stage;
        const bool has_next = (step + 1) < num_steps;
        if (has_next) {
          issue_paged_step(nxt_stage, tile_num_pages - 1 - 4 * (step + 1));
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t cur_k_base = (cur_stage == 0) ? s_k_base0 : s_k_base1;
        uint32_t* cur_stage_u32 = (cur_stage == 0) ? s_stage0_u32 : s_stage1_u32;
        const int32_t my_valid = s_ctrl[6 + cur_stage * 4 + my_page_slot];

        uint32_t kb[kKTiles][4];
        float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
        int32_t kg = 0;
        if (my_valid != 0) {
          const int32_t cur_p_my = tile_num_pages - 1 - 4 * step - my_page_slot;
          const int ks_off = cur_stage * kFusedStepTokens + warp * 16 + 2 * tid;
          kg = cur_p_my * kPageSize + k_tok_base_in_page + 2 * tid;
          ks0 = s_ks[ks_off + 0];
          ks1 = s_ks[ks_off + 1];
          ks2 = s_ks[ks_off + 8];
          ks3 = s_ks[ks_off + 9];
#pragma unroll
          for (int ki = 0; ki < kKTiles; ++ki) {
            ldmatrix_x4(kb[ki][0], kb[ki][1], kb[ki][2], kb[ki][3], cur_k_base + k_ldm_off[ki]);
          }
        }

#pragma unroll
        for (int q_sub = 0; q_sub < kQGroups; ++q_sub) {
          const uint32_t sub_mask = (cur_req_mask >> (q_sub * 16)) & 0xffffu;
          if (sub_mask != 0u) {
            const int q_lo_cur = q_sub * 16 + q_lo_local;
            const int q_hi_cur = q_sub * 16 + q_hi_local;
            float sum_lo0 = 0.0f, sum_lo1 = 0.0f, sum_lo2 = 0.0f, sum_lo3 = 0.0f;
            float sum_hi0 = 0.0f, sum_hi1 = 0.0f, sum_hi2 = 0.0f, sum_hi3 = 0.0f;

            if constexpr (kChunkedHeads) {
#pragma unroll
              for (int hc = 0; hc < kNumHChunks; ++hc) {
                constexpr int kChunkVecs = 16 * kQSmemHeads * 8;
#pragma unroll
                for (int slot = 0; slot < kQChunkSlots; ++slot) {
                  const int v = tx + slot * kFusedThreads;
                  if (v < kChunkVecs) {
                    const int col = v & 7;
                    const int row_vh = v >> 3;
                    const int ql = row_vh / kQSmemHeads;
                    const int h_loc = row_vh - ql * kQSmemHeads;
                    uint4* dst = reinterpret_cast<uint4*>(
                        s_q + h_loc * (16 * kHeadDim) + ql * kHeadDim + swizzle_128b(ql, col) * 16);
                    *dst = q_reg_chunks[hc * kQChunkSlots + slot];
                  }
                }
                __syncthreads();
                if (my_valid != 0) {
#pragma unroll
                  for (int h_loc = 0; h_loc < kQSmemHeads; ++h_loc) {
                    const int h_glb = hc * kQSmemHeads + h_loc;
                    const uint32_t q_head_base =
                        s_q_base + static_cast<uint32_t>(h_loc * (16 * kHeadDim));
                    const float wl = s_w[q_lo_cur * kHeads + h_glb];
                    const float wh = s_w[q_hi_cur * kHeads + h_glb];
                    score_head_into_sums(
                        q_head_base, q_ldm_off, kb, wl, wh,
                        sum_lo0, sum_lo1, sum_lo2, sum_lo3,
                        sum_hi0, sum_hi1, sum_hi2, sum_hi3);
                  }
                }
                if (hc + 1 < kNumHChunks) __syncthreads();
              }
            } else {
              if (my_valid != 0) {
                const uint32_t q_sub_base =
                    s_q_base + static_cast<uint32_t>(q_sub * kHeads * (16 * kHeadDim));
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                  const uint32_t q_head_base =
                      q_sub_base + static_cast<uint32_t>(h * (16 * kHeadDim));
                  float wl, wh;
                  if constexpr (kQGroups == 1 && kHeads <= 4) {
                    wl = w_lo_reg[h];
                    wh = w_hi_reg[h];
                  } else {
                    wl = s_w[q_lo_cur * kHeads + h];
                    wh = s_w[q_hi_cur * kHeads + h];
                  }
                  score_head_into_sums(
                      q_head_base, q_ldm_off, kb, wl, wh,
                      sum_lo0, sum_lo1, sum_lo2, sum_lo3,
                      sum_hi0, sum_hi1, sum_hi2, sum_hi3);
                }
              }
            }

            const float s_lo0 = sum_lo0 * ks0;
            const float s_lo1 = sum_lo1 * ks1;
            const float s_lo2 = sum_lo2 * ks2;
            const float s_lo3 = sum_lo3 * ks3;
            const float s_hi0 = sum_hi0 * ks0;
            const float s_hi1 = sum_hi1 * ks1;
            const float s_hi2 = sum_hi2 * ks2;
            const float s_hi3 = sum_hi3 * ks3;

            bool p_lo0 = false, p_lo1 = false, p_lo2 = false, p_lo3 = false;
            bool p_hi0 = false, p_hi1 = false, p_hi2 = false, p_hi3 = false;
            int32_t pref_lo = 0, lane_off_lo = 0, pref_hi = 0, lane_off_hi = 0;

            if (my_valid != 0) {
              const int32_t q_e_lo = (((cur_req_mask >> q_lo_cur) & 1u) != 0u) ? s_seqlen[q_lo_cur] : 0;
              const int32_t q_e_hi = (((cur_req_mask >> q_hi_cur) & 1u) != 0u) ? s_seqlen[q_hi_cur] : 0;
              prepare_quad_4(
                  s_lo0, s_lo1, s_lo2, s_lo3, kg, kg + 1, kg + 8, kg + 9,
                  0, q_e_lo, s_cutoff[q_lo_cur], s_trimmed[q_lo_cur], tid,
                  p_lo0, p_lo1, p_lo2, p_lo3, pref_lo, lane_off_lo);
              prepare_quad_4(
                  s_hi0, s_hi1, s_hi2, s_hi3, kg, kg + 1, kg + 8, kg + 9,
                  0, q_e_hi, s_cutoff[q_hi_cur], s_trimmed[q_hi_cur], tid,
                  p_hi0, p_hi1, p_hi2, p_hi3, pref_hi, lane_off_hi);
            }

            if (tid == 3) {
              s_admit_cnt[group_id * 16 + warp] = pref_lo;
              s_admit_cnt[(group_id + 8) * 16 + warp] = pref_hi;
            }
            __syncthreads();

            const int q_scan = q_sub * 16 + warp;
            int32_t old_cnt = (lane == 15) ? s_count[q_scan] : 0;
            old_cnt = __shfl_sync(0xffffffffu, old_cnt, 15);
            const int32_t wc = (lane < 16) ? s_admit_cnt[warp * 16 + lane] : 0;
            int32_t inc = wc;
#pragma unroll
            for (int delta = 1; delta < 16; delta <<= 1) {
              const int32_t prev = __shfl_up_sync(0xffffffffu, inc, delta);
              if (lane >= delta) inc += prev;
            }
            if (lane < 16) {
              s_admit_cnt[warp * 16 + lane] = old_cnt + (inc - wc);
            }
            if (lane == 15) {
              const int32_t new_cnt = old_cnt + inc;
              s_count[q_scan] = new_cnt;
              if (new_cnt > trim_trigger) {
                atomicAdd(&s_ctrl[0], 1);
              }
            }
            __syncthreads();

            if (my_valid != 0) {
              const int32_t base_lo = s_admit_cnt[group_id * 16 + warp];
              const int32_t base_hi = s_admit_cnt[(group_id + 8) * 16 + warp];
              store_quad_4(
                  q_lo_cur, base_lo, lane_off_lo, p_lo0, p_lo1, p_lo2, p_lo3,
                  s_lo0, s_lo1, s_lo2, s_lo3, kg, kg + 1, kg + 8, kg + 9,
                  args.carry_u32, cta_carry_word_base, carry_cap);
              store_quad_4(
                  q_hi_cur, base_hi, lane_off_hi, p_hi0, p_hi1, p_hi2, p_hi3,
                  s_hi0, s_hi1, s_hi2, s_hi3, kg, kg + 1, kg + 8, kg + 9,
                  args.carry_u32, cta_carry_word_base, carry_cap);
            }
          }
          __syncthreads();
        }

        if (s_ctrl[0] != 0) {
          for (int q_l = 0; q_l < valid_rows; ++q_l) {
            if (((cur_req_mask >> q_l) & 1u) == 0u) continue;
            const int32_t cnt = s_count[q_l];
            if (cnt > topk && (cnt > trim_trigger || s_trimmed[q_l] == 0 || cnt >= topk + 256)) {
              const int64_t q_score_base =
                  cta_carry_word_base + static_cast<int64_t>(q_l) * static_cast<int64_t>(2 * carry_cap);
              const int64_t q_idx_base = q_score_base + carry_cap;
              block_radix_select_smem(
                  args.carry_u32, q_score_base, cnt, topk, tx, warp, lane, cur_stage_u32, s_wsum);
              block_compact_carry_from_smem(
                  args.carry_u32, q_score_base, q_idx_base, topk, tx, warp, lane,
                  cur_stage_u32, s_wsum, s_cutoff, s_count, s_trimmed, q_l);
            }
          }
          if (tx == 0) s_ctrl[0] = 0;
          __syncthreads();
        }
      }

      if (pending != 0u) {
        __syncthreads();
      }
    }

    // Tile epilogue: final exact radix select into out_indices using quiescent stage 0 SMEM.
    const int32_t* ep_kept_pos = reinterpret_cast<const int32_t*>(s_stage0_u32 + 4096);
    for (int q_l = 0; q_l < valid_rows; ++q_l) {
      const int qg = q_base + q_l;
      const int32_t cnt = s_count[q_l];
      const int64_t q_score_base =
          cta_carry_word_base + static_cast<int64_t>(q_l) * static_cast<int64_t>(2 * carry_cap);
      const int64_t q_idx_base = q_score_base + carry_cap;
      int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;
      if (cnt > topk) {
        block_radix_select_smem(
            args.carry_u32, q_score_base, cnt, topk, tx, warp, lane, s_stage0_u32, s_wsum);
        for (int pos = tx; pos < topk; pos += kFusedThreads) {
          const int32_t sel_pos = ep_kept_pos[pos];
          out_row[pos] = static_cast<int32_t>(args.carry_u32[q_idx_base + sel_pos]);
        }
        __syncthreads();
      } else {
        for (int pos = tx; pos < topk; pos += kFusedThreads) {
          out_row[pos] =
              (pos < cnt) ? static_cast<int32_t>(args.carry_u32[q_idx_base + pos]) : -1;
        }
      }
    }
    __syncthreads();
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Kernel 4C: High-Throughput BQ=64 Register-Pinned Warp-Independent Radix-TopK
//            (H=4, 16 N-warps x 1 M-warp = 512 threads, 34.5 KiB SMEM, 2 CTAs/SM)
// ============================================================================
//
// Solves the Q_TILE=16/32 K-reuse and barrier bottlenecks:
//   - Q (64 x 4 x 128 B = 32 KiB) and weights are pinned 100% in MMA B-fragment
//     registers (0 bytes Q SMEM, 0 Q ldmatrix in the K-loop).
//   - 4-stage cp.async pipeline stages BK=64 keys (32 KiB) + scales (1 KiB) +
//     1.5 KiB metadata = 34.5 KiB SMEM (< 48 KiB -> 2 CTAs/SM, 376 resident CTAs
//     on 188-SM RTX PRO 6000, ~52 regs/thread with zero spills).
//   - Each of the 16 warps owns 4 disjoint queries across all 64 keys per step:
//     warp-only __ballot_sync + __popc coalesced admission (ZERO admission barriers,
//     ONLY 1 __syncthreads_or per 64-key step on the hot path!).
//   - Phased SMEM reuse: on rare trims (~1-3x/CTA) and epilogue, drains cp.async
//     and reuses the 32 KiB s_k buffer for exact 512-thread 10+10+6+6 radix select.
//   - Split-K across 188 SMs with atomicMax shared_cutoff pruning + 1-pass SMEM
//     merge kernel keeps all 188 SMs saturated at Q=1024..4096 while staying 100%
//     exact (0% approximation, 100.0000% cutoff validity).

constexpr int kBq64TileQ = 64;
constexpr int kBq64Stages = 4;
constexpr int kBq64StageBytes = kPageSize * kHeadDim;  // 8192 B (64 keys x 128 B)
constexpr int kBq64KSmemBytes = kBq64Stages * kBq64StageBytes;  // 32768 B (reused for radix!)
constexpr int kBq64KsSmemBytes = kBq64Stages * kPageSize * static_cast<int>(sizeof(float));  // 1024 B
constexpr int kBq64MetaSmemBytes = 1536;
constexpr size_t kBq64SmemBytes = kBq64KSmemBytes + kBq64KsSmemBytes + kBq64MetaSmemBytes;  // 35328 B

__device__ __forceinline__ uint32_t load_u32_cg(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

template <bool kSplitK, bool kL2Stream>
__global__ void __launch_bounds__(kFusedThreads, 2)
sparse_mqa_indexer_ragged_topk_bq64_kernel(const __grid_constant__ RaggedTopkArgs args) {
  constexpr int kHeads = 4;
  constexpr int kNTilesPerWarp = 2;  // 16 cols/warp = 4 queries x 4 heads
  constexpr int kMTilesPerWarp = 4;  // 64 keys/step = 4 x 16 keys

  const int tx = static_cast<int>(threadIdx.x);
  const int warp = tx >> 5;       // 0..15 (owns queries 4*warp + 0..3)
  const int lane = tx & 31;
  const int group_id = lane >> 2; // 0..7
  const int tid_in_grp = lane & 3;
  const int hi_half = lane >> 4;  // 0 -> even query, 1 -> odd query
  const int lane16 = lane & 15;
  const uint32_t lane16_lt_mask = (1u << lane16) - 1u;
  const bool is_odd = (lane & 1) != 0;
  const int src_lane = ((lane & 7) << 2) | (hi_half << 1) | ((lane >> 3) & 1);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* s_k = smem_raw;
  uint32_t* s_k_u32 = reinterpret_cast<uint32_t*>(s_k);
  float* s_ks = reinterpret_cast<float*>(s_k + kBq64KSmemBytes);
  uint8_t* s_meta = s_k + kBq64KSmemBytes + kBq64KsSmemBytes;
  int32_t* s_start = reinterpret_cast<int32_t*>(s_meta);                    // [64]
  int32_t* s_end = s_start + 64;                                            // [64]
  int32_t* s_count = s_end + 64;                                            // [64]
  float* s_cutoff = reinterpret_cast<float*>(s_count + 64);                 // [64]
  int32_t* s_wsum = reinterpret_cast<int32_t*>(s_cutoff + 64);              // [48]
  int32_t* s_ctrl = s_wsum + 48;                                            // [16]
  uint8_t* s_trimmed = reinterpret_cast<uint8_t*>(s_ctrl + 16);             // [64]

  const uint32_t s_k_base = smem_u32addr(s_k);

  // 512 threads x 1 x 16B = 8192 B = 64 keys x 128 B (1 cp.async per thread!).
  const int cp_row = tx >> 3;  // 0..63
  const int cp_col = tx & 7;   // 0..7
  const int cp_byte_in_row = cp_col * 16;
  const uint32_t cp_smem_off =
      static_cast<uint32_t>(cp_row * kHeadDim + swizzle_128b(cp_row, cp_col) * 16);

  // Precompute ldmatrix.x4 offsets for 16-key sub-tile (reused for mt=0..3).
  uint32_t ldm_off[kKTiles];
  {
    const int r_in_tile = lane & 15;
    const int half_k = lane >> 4;
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      ldm_off[ki] =
          static_cast<uint32_t>(r_in_tile * kHeadDim + swizzle_128b(r_in_tile, 2 * ki + half_k) * 16);
    }
  }

  pdl_wait(args.use_pdl);

  const int32_t topk = args.topk;
  const int32_t carry_cap = args.carry_cap;
  const int32_t trim_trigger = carry_cap - kPageSize;
  const int32_t split_k = kSplitK ? args.split_k : 1;
  const int32_t split_id = kSplitK ? static_cast<int32_t>(blockIdx.y) : 0;
  const int num_q_tiles = (args.num_rows + kBq64TileQ - 1) / kBq64TileQ;
  const int tile_begin = static_cast<int>(blockIdx.x);
  const int tile_stride = kSplitK ? num_q_tiles : static_cast<int>(gridDim.x);

  const uint8_t* k_base_col = args.k + cp_byte_in_row;

  for (int tile_idx = tile_begin; tile_idx < num_q_tiles; tile_idx += tile_stride) {
    const int q_base = tile_idx * kBq64TileQ;
    const int valid_rows = min(kBq64TileQ, args.num_rows - q_base);
    if (valid_rows <= 0) continue;

    if (tx < kBq64TileQ) {
      const int qg = q_base + tx;
      int32_t s = 0;
      int32_t e = 0;
      if (tx < valid_rows) {
        s = max(0, min(__ldg(args.starts + qg), args.num_keys));
        e = max(s, min(__ldg(args.ends + qg), args.num_keys));
      }
      s_start[tx] = s;
      s_end[tx] = e;
      s_count[tx] = 0;
      s_cutoff[tx] = -INFINITY;
      s_trimmed[tx] = 0;
    }
    __syncthreads();

    // Warp 0 reduces tile_start_min, tile_end_max, tile_max_len across all 64 rows.
    if (warp == 0) {
      int32_t s_min = args.num_keys;
      int32_t e_max = 0;
      int32_t max_len = 0;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 32 + lane;
        if (idx < valid_rows) {
          const int32_t s = s_start[idx];
          const int32_t e = s_end[idx];
          const int32_t len = e - s;
          if (len > 0) {
            s_min = min(s_min, s);
            e_max = max(e_max, e);
            max_len = max(max_len, len);
          }
        }
      }
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        s_min = min(s_min, __shfl_xor_sync(0xffffffffu, s_min, delta));
        e_max = max(e_max, __shfl_xor_sync(0xffffffffu, e_max, delta));
        max_len = max(max_len, __shfl_xor_sync(0xffffffffu, max_len, delta));
      }
      if (lane == 0) {
        s_ctrl[0] = s_min;
        s_ctrl[1] = e_max;
        s_ctrl[2] = max_len;
      }
    }
    __syncthreads();

    const int32_t tile_start_min = s_ctrl[0];
    const int32_t tile_end_max = s_ctrl[1];
    const int32_t tile_max_len = s_ctrl[2];

    auto get_q_score_base = [&](int q_l) __attribute__((always_inline)) -> int64_t {
      if constexpr (kSplitK) {
        const int64_t row_slot =
            static_cast<int64_t>(q_base + q_l) * static_cast<int64_t>(split_k) +
            static_cast<int64_t>(split_id);
        return row_slot * static_cast<int64_t>(2 * carry_cap);
      } else {
        const int64_t cta_base = static_cast<int64_t>(blockIdx.x) *
                                 static_cast<int64_t>(kBq64TileQ) *
                                 static_cast<int64_t>(2 * carry_cap);
        return cta_base + static_cast<int64_t>(q_l) * static_cast<int64_t>(2 * carry_cap);
      }
    };

    // Trivial fast path: every row in this tile has valid_len <= topk -> zero K loads!
    if (tile_max_len <= topk) {
      if constexpr (!kSplitK) {
        for (int q_l = 0; q_l < valid_rows; ++q_l) {
          const int qg = q_base + q_l;
          const int32_t s = s_start[q_l];
          const int32_t len = s_end[q_l] - s;
          int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;
          for (int pos = tx; pos < topk; pos += kFusedThreads) {
            out_row[pos] = (pos < len) ? (s + pos) : -1;
          }
        }
      } else {
        for (int q_l = 0; q_l < valid_rows; ++q_l) {
          const int qg = q_base + q_l;
          const int32_t s = s_start[q_l];
          const int32_t len = s_end[q_l] - s;
          if (split_id == 0) {
            const int64_t sb = get_q_score_base(q_l);
            const int64_t ib = sb + carry_cap;
            for (int pos = tx; pos < len; pos += kFusedThreads) {
              args.carry_u32[sb + pos] = 0u;
              args.carry_u32[ib + pos] = static_cast<uint32_t>(s + pos);
            }
            if (tx == 0) {
              args.split_counts[static_cast<int64_t>(qg) * split_k + 0] = len;
            }
          } else if (tx == 0) {
            args.split_counts[static_cast<int64_t>(qg) * split_k + split_id] = 0;
          }
        }
      }
      __syncthreads();
      continue;
    }

    const int32_t total_steps =
        (tile_end_max > tile_start_min) ? ((tile_end_max - tile_start_min + kPageSize - 1) >> 6) : 0;
    const int32_t base_steps = total_steps / split_k;
    const int32_t rem_steps = total_steps % split_k;
    const int32_t step_begin = split_id * base_steps + min(split_id, rem_steps);
    const int32_t step_count = base_steps + (split_id < rem_steps ? 1 : 0);

    if (step_count <= 0) {
      if constexpr (kSplitK) {
        if (tx < valid_rows) {
          args.split_counts[static_cast<int64_t>(q_base + tx) * split_k + split_id] = 0;
        }
      } else {
        for (int q_l = 0; q_l < valid_rows; ++q_l) {
          int32_t* out_row =
              args.out_indices + static_cast<int64_t>(q_base + q_l) * args.out_stride_row;
          for (int pos = tx; pos < topk; pos += kFusedThreads) {
            out_row[pos] = -1;
          }
        }
      }
      __syncthreads();
      continue;
    }

    // Pin Q (64 x 4 x 128 B = 32 KiB) into MMA B-fragment registers & weights into FP32 regs.
    uint32_t q_reg[kNTilesPerWarp][kKTiles][2];
    float w_even[kNTilesPerWarp];
    float w_odd[kNTilesPerWarp];
    {
      const int col_base_warp = warp * 16;
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        const int q_col = col_base_warp + nt * 8 + group_id;
        const int q_qi = q_col >> 2;
        const int q_h = q_col & 3;
        const bool valid_q = (q_qi < valid_rows);
        const uint8_t* q_ptr =
            valid_q ? (args.q + static_cast<int64_t>(q_base + q_qi) * args.q_stride_row +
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
        w_even[nt] =
            (w_qi0 < valid_rows)
                ? __ldg(args.weights + static_cast<int64_t>(q_base + w_qi0) * args.w_stride_row + w_h0)
                : 0.0f;
        w_odd[nt] =
            (w_qi0 < valid_rows)
                ? __ldg(args.weights + static_cast<int64_t>(q_base + w_qi0) * args.w_stride_row +
                        (w_h0 + 1))
                : 0.0f;
      }
    }

    // Per-lane query bounds & carry score base for the 2 queries (even/odd per nt) owned by this lane.
    const int q_warp_base = warp * 4;
    int32_t q_s_my[kNTilesPerWarp];
    int32_t q_e_my[kNTilesPerWarp];
    float q_cut_my[kNTilesPerWarp];
    uint8_t q_tr_my[kNTilesPerWarp];
    int64_t q_sb_my[kNTilesPerWarp];
    int32_t q_cnt[4] = {0, 0, 0, 0};
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int ql = q_warp_base + nt * 2 + hi_half;
      q_s_my[nt] = (ql < valid_rows) ? s_start[ql] : 0;
      q_e_my[nt] = (ql < valid_rows) ? s_end[ql] : 0;
      q_cut_my[nt] = -INFINITY;
      q_tr_my[nt] = 0;
      q_sb_my[nt] = (ql < valid_rows) ? get_q_score_base(ql) : 0;
    }

    auto step_to_key_base = [&](int i) __attribute__((always_inline)) -> int32_t {
      // Scan backwards within this split so newest keys tighten the cutoff first.
      const int32_t rev_step = step_begin + (step_count - 1 - i);
      return tile_start_min + rev_step * kPageSize;
    };

    auto issue_k_tile = [&](int32_t key_base, int stage_idx) __attribute__((always_inline)) {
      const uint32_t stage_base = s_k_base + static_cast<uint32_t>(stage_idx * kBq64StageBytes);
      if (key_base + kPageSize <= args.num_keys) {
        const uint8_t* src_ptr =
            k_base_col + static_cast<int64_t>(key_base + cp_row) * args.k_stride_row;
        cp_async_cg_16b_l2_256_full<kL2Stream>(stage_base + cp_smem_off, src_ptr);
      } else {
        const int32_t key_idx = key_base + cp_row;
        const bool valid = (key_idx < args.num_keys);
        const uint8_t* src_ptr =
            valid ? (k_base_col + static_cast<int64_t>(key_idx) * args.k_stride_row) : args.k;
        cp_async_cg_16b_l2_256<kL2Stream>(stage_base + cp_smem_off, src_ptr, valid ? 16 : 0);
      }
      cp_async_commit();
      if (tx < kPageSize) {
        const int32_t ki = key_base + tx;
        s_ks[stage_idx * kPageSize + tx] = (ki < args.num_keys) ? __ldg(args.k_scales + ki) : 0.0f;
      }
    };

    // Prime first (kBq64Stages - 1) = 3 stages.
#pragma unroll
    for (int s = 0; s < kBq64Stages - 1; ++s) {
      if (s < step_count) {
        issue_k_tile(step_to_key_base(s), s);
      } else {
        cp_async_commit();
      }
    }

    bool prev_need_trim = false;

    for (int step = 0; step < step_count; ++step) {
      const int cur_stage = step & 3;
      cp_async_wait<kBq64Stages - 2>();

      // Single merged barrier per 64-key step on the 99.8% non-trim hot path!
      if (__syncthreads_or(prev_need_trim)) {
        // Rare trim path: drain all in-flight cp.async stages so s_k (32 KiB) is quiescent.
        cp_async_wait<0>();
        __syncthreads();

        if (lane == 0) {
#pragma unroll
          for (int qi = 0; qi < 4; ++qi) {
            const int ql = q_warp_base + qi;
            if (ql < valid_rows) {
              s_count[ql] = q_cnt[qi];
            }
          }
        }
        __syncthreads();

        for (int q_l = 0; q_l < valid_rows; ++q_l) {
          const int32_t cnt = s_count[q_l];
          if (cnt > topk && (cnt > trim_trigger || s_trimmed[q_l] == 0 || cnt >= topk + 256)) {
            const int64_t sb = get_q_score_base(q_l);
            const int64_t ib = sb + carry_cap;
            block_radix_select_smem(
                args.carry_u32, sb, cnt, topk, tx, warp, lane, s_k_u32, s_wsum);
            block_compact_carry_from_smem(
                args.carry_u32, sb, ib, topk, tx, warp, lane, s_k_u32, s_wsum,
                s_cutoff, s_count, s_trimmed, q_l);
            if constexpr (kSplitK) {
              if (tx == 0) {
                const uint32_t sc_u = f32_bits_to_sortable_u32(__float_as_uint(s_cutoff[q_l]));
                atomicMax(args.shared_cutoff + (q_base + q_l), sc_u);
              }
            }
          }
        }
        __syncthreads();

        // Reload updated counts/cutoffs (preserving any higher shared_cutoff) and re-prime pipeline.
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
          const int ql = q_warp_base + qi;
          if (ql < valid_rows) {
            q_cnt[qi] = s_count[ql];
          }
        }
#pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
          const int ql = q_warp_base + nt * 2 + hi_half;
          if (ql < valid_rows) {
            if (s_trimmed[ql] != 0) {
              const float sc = s_cutoff[ql];
              if (!q_tr_my[nt] || sc > q_cut_my[nt]) {
                q_cut_my[nt] = sc;
                q_tr_my[nt] = 1;
              }
            }
          }
        }
        __syncthreads();

        // Re-prime stages for step, step+1, step+2.
#pragma unroll
        for (int p = 0; p < kBq64Stages - 1; ++p) {
          if (step + p < step_count) {
            issue_k_tile(step_to_key_base(step + p), (step + p) & 3);
          } else {
            cp_async_commit();
          }
        }
        cp_async_wait<kBq64Stages - 2>();
        __syncthreads();
        prev_need_trim = false;
      }

      // Prefetch stage (step + 3) into the now-free slot ((step + 3) & 3).
      const int pf_step = step + (kBq64Stages - 1);
      if (pf_step < step_count) {
        issue_k_tile(step_to_key_base(pf_step), pf_step & 3);
      } else {
        cp_async_commit();
      }

      // Periodically pull tightened cross-split shared_cutoff from L2 (every 8 steps = 512 keys).
      if constexpr (kSplitK) {
        if ((step & 7) == 0) {
#pragma unroll
          for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const int ql = q_warp_base + nt * 2 + hi_half;
            if (ql < valid_rows) {
              const uint32_t sc_u = load_u32_cg(args.shared_cutoff + (q_base + ql));
              if (sc_u != 0u) {
                const float sc_f = __uint_as_float(sortable_u32_to_f32_bits(sc_u));
                if (!q_tr_my[nt] || sc_f > q_cut_my[nt]) {
                  q_cut_my[nt] = sc_f;
                  q_tr_my[nt] = 1;
                }
              }
            }
          }
        }
      }

      const int32_t key_base = step_to_key_base(step);
      const uint32_t cur_smem_base = s_k_base + static_cast<uint32_t>(cur_stage * kBq64StageBytes);
      const float* cur_ks = s_ks + cur_stage * kPageSize;

      // Process 4 x 16-key subtiles (keeping register file <= 56 regs/thread -> 2 CTAs/SM!).
#pragma unroll
      for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t mt_base = cur_smem_base + static_cast<uint32_t>(mt * 16 * kHeadDim);
#pragma unroll
        for (int ki = 0; ki < kKTiles; ++ki) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, mt_base + ldm_off[ki]);
          mma_m16n8k32_e4m3_f32(
              acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, q_reg[0][ki][0], q_reg[0][ki][1]);
          mma_m16n8k32_e4m3_f32(
              acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, q_reg[1][ki][0], q_reg[1][ki][1]);
        }

        const float k_sc = cur_ks[mt * 16 + lane16];
        const int32_t k_idx = key_base + mt * 16 + lane16;

        // nt = 0 (queries q_warp_base + 0 [lo] and q_warp_base + 1 [hi])
        {
          const float s0 = fmaf(fmaxf(acc0[0], 0.0f), w_even[0], fmaxf(acc0[1], 0.0f) * w_odd[0]);
          const float s1 = fmaf(fmaxf(acc0[2], 0.0f), w_even[0], fmaxf(acc0[3], 0.0f) * w_odd[0]);
          const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          const float val = __shfl_sync(0xffffffffu, sum, src_lane) * k_sc;
          const bool admit =
              (k_idx >= q_s_my[0]) && (k_idx < q_e_my[0]) && (!q_tr_my[0] || val > q_cut_my[0]);
          const uint32_t mask = __ballot_sync(0xffffffffu, admit);
          if (mask != 0u) {
            const uint32_t mask_e = mask & 0x0000ffffu;
            const uint32_t mask_o = mask >> 16;
            if (admit) {
              const uint32_t hm = hi_half ? mask_o : mask_e;
              const int32_t off = __popc(hm & lane16_lt_mask);
              const int32_t slot = (hi_half ? q_cnt[1] : q_cnt[0]) + off;
              args.carry_u32[q_sb_my[0] + slot] = __float_as_uint(val);
              args.carry_u32[q_sb_my[0] + carry_cap + slot] = static_cast<uint32_t>(k_idx);
            }
            q_cnt[0] += __popc(mask_e);
            q_cnt[1] += __popc(mask_o);
          }
        }

        // nt = 1 (queries q_warp_base + 2 [lo] and q_warp_base + 3 [hi])
        {
          const float s0 = fmaf(fmaxf(acc1[0], 0.0f), w_even[1], fmaxf(acc1[1], 0.0f) * w_odd[1]);
          const float s1 = fmaf(fmaxf(acc1[2], 0.0f), w_even[1], fmaxf(acc1[3], 0.0f) * w_odd[1]);
          const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          const float val = __shfl_sync(0xffffffffu, sum, src_lane) * k_sc;
          const bool admit =
              (k_idx >= q_s_my[1]) && (k_idx < q_e_my[1]) && (!q_tr_my[1] || val > q_cut_my[1]);
          const uint32_t mask = __ballot_sync(0xffffffffu, admit);
          if (mask != 0u) {
            const uint32_t mask_e = mask & 0x0000ffffu;
            const uint32_t mask_o = mask >> 16;
            if (admit) {
              const uint32_t hm = hi_half ? mask_o : mask_e;
              const int32_t off = __popc(hm & lane16_lt_mask);
              const int32_t slot = (hi_half ? q_cnt[3] : q_cnt[2]) + off;
              args.carry_u32[q_sb_my[1] + slot] = __float_as_uint(val);
              args.carry_u32[q_sb_my[1] + carry_cap + slot] = static_cast<uint32_t>(k_idx);
            }
            q_cnt[2] += __popc(mask_e);
            q_cnt[3] += __popc(mask_o);
          }
        }
      }

      prev_need_trim = (q_cnt[0] > trim_trigger) || (q_cnt[1] > trim_trigger) ||
                       (q_cnt[2] > trim_trigger) || (q_cnt[3] > trim_trigger);
    }

    // Drain remaining cp.async commits before reusing s_k (32 KiB) for epilogue radix.
    cp_async_wait<0>();
    if (lane == 0) {
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) {
        const int ql = q_warp_base + qi;
        if (ql < valid_rows) {
          s_count[ql] = q_cnt[qi];
        }
      }
    }
    __syncthreads();

    // Epilogue: finalize exact Top-K (or compact to <= topk for split-K merge).
    const int32_t* ep_kept_pos = reinterpret_cast<const int32_t*>(s_k_u32 + 4096);
    for (int q_l = 0; q_l < valid_rows; ++q_l) {
      const int qg = q_base + q_l;
      const int32_t cnt = s_count[q_l];
      const int64_t sb = get_q_score_base(q_l);
      const int64_t ib = sb + carry_cap;
      if constexpr (!kSplitK) {
        int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;
        if (cnt > topk) {
          block_radix_select_smem(args.carry_u32, sb, cnt, topk, tx, warp, lane, s_k_u32, s_wsum);
          for (int pos = tx; pos < topk; pos += kFusedThreads) {
            const int32_t sel_pos = ep_kept_pos[pos];
            out_row[pos] = static_cast<int32_t>(args.carry_u32[ib + sel_pos]);
          }
          __syncthreads();
        } else {
          for (int pos = tx; pos < topk; pos += kFusedThreads) {
            out_row[pos] = (pos < cnt) ? static_cast<int32_t>(args.carry_u32[ib + pos]) : -1;
          }
        }
      } else {
        if (cnt > topk) {
          block_radix_select_smem(args.carry_u32, sb, cnt, topk, tx, warp, lane, s_k_u32, s_wsum);
          block_compact_carry_from_smem(
              args.carry_u32, sb, ib, topk, tx, warp, lane, s_k_u32, s_wsum,
              s_cutoff, s_count, s_trimmed, q_l);
          if (tx == 0) {
            args.split_counts[static_cast<int64_t>(qg) * split_k + split_id] = topk;
          }
        } else if (tx == 0) {
          args.split_counts[static_cast<int64_t>(qg) * split_k + split_id] = cnt;
        }
      }
    }
    __syncthreads();
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Kernel 4D: High-Throughput BQ=64 Paged Prefill Radix-TopK (H=4, 34.5 KiB SMEM)
// ============================================================================

template <bool kSplitK, bool kL2Stream>
__global__ void __launch_bounds__(kFusedThreads, 2)
sparse_mqa_indexer_paged_topk_bq64_kernel(const __grid_constant__ PagedTopkArgs args) {
  constexpr int kHeads = 4;
  constexpr int kNTilesPerWarp = 2;
  constexpr int kMTilesPerWarp = 4;

  const int tx = static_cast<int>(threadIdx.x);
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int hi_half = lane >> 4;
  const int lane16 = lane & 15;
  const uint32_t lane16_lt_mask = (1u << lane16) - 1u;
  const bool is_odd = (lane & 1) != 0;
  const int src_lane = ((lane & 7) << 2) | (hi_half << 1) | ((lane >> 3) & 1);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* s_k = smem_raw;
  uint32_t* s_k_u32 = reinterpret_cast<uint32_t*>(s_k);
  float* s_ks = reinterpret_cast<float*>(s_k + kBq64KSmemBytes);
  uint8_t* s_meta = s_k + kBq64KSmemBytes + kBq64KsSmemBytes;
  int32_t* s_seqlen = reinterpret_cast<int32_t*>(s_meta);                   // [64]
  int32_t* s_req = s_seqlen + 64;                                           // [64]
  int32_t* s_count = s_req + 64;                                            // [64]
  float* s_cutoff = reinterpret_cast<float*>(s_count + 64);                 // [64]
  int32_t* s_wsum = reinterpret_cast<int32_t*>(s_cutoff + 64);              // [48]
  int32_t* s_ctrl = s_wsum + 48;                                            // [16]
  uint8_t* s_trimmed = reinterpret_cast<uint8_t*>(s_ctrl + 16);             // [64]

  const uint32_t s_k_base = smem_u32addr(s_k);
  const uint32_t s_ks_base = smem_u32addr(s_ks);

  // 512 threads x 1 x 16B = 8192 B = 1 full 64-key page; tx < 16 copies 256 B scales.
  const int cp_row = tx >> 3;
  const int cp_col = tx & 7;
  const int cp_src_off = cp_row * kHeadDim + cp_col * 16;
  const uint32_t cp_smem_off =
      static_cast<uint32_t>(cp_row * kHeadDim + swizzle_128b(cp_row, cp_col) * 16);
  const bool ks_cp_active = (tx < 16);
  const uint32_t ks_cp_dst = static_cast<uint32_t>(tx * 16);
  const int ks_cp_src = kKeysBytesPerPage + tx * 16;

  uint32_t ldm_off[kKTiles];
  {
    const int r_in_tile = lane & 15;
    const int half_k = lane >> 4;
#pragma unroll
    for (int ki = 0; ki < kKTiles; ++ki) {
      ldm_off[ki] =
          static_cast<uint32_t>(r_in_tile * kHeadDim + swizzle_128b(r_in_tile, 2 * ki + half_k) * 16);
    }
  }

  pdl_wait(args.use_pdl);

  const int32_t topk = args.topk;
  const int32_t carry_cap = args.carry_cap;
  const int32_t trim_trigger = carry_cap - kPageSize;
  const int32_t max_width_tokens = args.max_pages * kPageSize;
  const int32_t split_k = kSplitK ? args.split_k : 1;
  const int32_t split_id = kSplitK ? static_cast<int32_t>(blockIdx.y) : 0;
  const int num_q_tiles = (args.num_rows + kBq64TileQ - 1) / kBq64TileQ;
  const int tile_begin = static_cast<int>(blockIdx.x);
  const int tile_stride = kSplitK ? num_q_tiles : static_cast<int>(gridDim.x);

  for (int tile_idx = tile_begin; tile_idx < num_q_tiles; tile_idx += tile_stride) {
    const int q_base = tile_idx * kBq64TileQ;
    const int valid_rows = min(kBq64TileQ, args.num_rows - q_base);
    if (valid_rows <= 0) continue;

    if (tx < kBq64TileQ) {
      const int qg = q_base + tx;
      int32_t sl = 0;
      int32_t rq = -1;
      if (tx < valid_rows) {
        sl = max(0, min(__ldg(args.context_lens + qg), max_width_tokens));
        rq = args.block_table_per_req ? __ldg(args.row_to_req + qg) : qg;
      }
      s_seqlen[tx] = sl;
      s_req[tx] = rq;
      s_count[tx] = 0;
      s_cutoff[tx] = -INFINITY;
      s_trimmed[tx] = 0;
    }
    __syncthreads();

    if (warp == 0) {
      int32_t ml = 0;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 32 + lane;
        if (idx < valid_rows) ml = max(ml, s_seqlen[idx]);
      }
#pragma unroll
      for (int delta = 16; delta >= 1; delta >>= 1) {
        ml = max(ml, __shfl_xor_sync(0xffffffffu, ml, delta));
      }
      if (lane == 0) s_ctrl[0] = ml;
    }
    __syncthreads();

    auto get_q_score_base = [&](int q_l) __attribute__((always_inline)) -> int64_t {
      if constexpr (kSplitK) {
        const int64_t row_slot =
            static_cast<int64_t>(q_base + q_l) * static_cast<int64_t>(split_k) +
            static_cast<int64_t>(split_id);
        return row_slot * static_cast<int64_t>(2 * carry_cap);
      } else {
        const int64_t cta_base = static_cast<int64_t>(blockIdx.x) *
                                 static_cast<int64_t>(kBq64TileQ) *
                                 static_cast<int64_t>(2 * carry_cap);
        return cta_base + static_cast<int64_t>(q_l) * static_cast<int64_t>(2 * carry_cap);
      }
    };

    if (s_ctrl[0] <= topk) {
      if constexpr (!kSplitK) {
        for (int q_l = 0; q_l < valid_rows; ++q_l) {
          const int qg = q_base + q_l;
          const int32_t sl = s_seqlen[q_l];
          int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;
          for (int pos = tx; pos < topk; pos += kFusedThreads) {
            out_row[pos] = (pos < sl) ? pos : -1;
          }
        }
      } else {
        for (int q_l = 0; q_l < valid_rows; ++q_l) {
          const int qg = q_base + q_l;
          const int32_t sl = s_seqlen[q_l];
          if (split_id == 0) {
            const int64_t sb = get_q_score_base(q_l);
            const int64_t ib = sb + carry_cap;
            for (int pos = tx; pos < sl; pos += kFusedThreads) {
              args.carry_u32[sb + pos] = 0u;
              args.carry_u32[ib + pos] = static_cast<uint32_t>(pos);
            }
            if (tx == 0) {
              args.split_counts[static_cast<int64_t>(qg) * split_k + 0] = sl;
            }
          } else if (tx == 0) {
            args.split_counts[static_cast<int64_t>(qg) * split_k + split_id] = 0;
          }
        }
      }
      __syncthreads();
      continue;
    }

    // Pin Q & weights in registers.
    uint32_t q_reg[kNTilesPerWarp][kKTiles][2];
    float w_even[kNTilesPerWarp];
    float w_odd[kNTilesPerWarp];
    {
      const int col_base_warp = warp * 16;
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        const int q_col = col_base_warp + nt * 8 + group_id;
        const int q_qi = q_col >> 2;
        const int q_h = q_col & 3;
        const bool valid_q = (q_qi < valid_rows);
        const uint8_t* q_ptr =
            valid_q ? (args.q + static_cast<int64_t>(q_base + q_qi) * args.q_stride_row +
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
        w_even[nt] =
            (w_qi0 < valid_rows)
                ? __ldg(args.weights + static_cast<int64_t>(q_base + w_qi0) * args.w_stride_row + w_h0)
                : 0.0f;
        w_odd[nt] =
            (w_qi0 < valid_rows)
                ? __ldg(args.weights + static_cast<int64_t>(q_base + w_qi0) * args.w_stride_row +
                        (w_h0 + 1))
                : 0.0f;
      }
    }

    const int q_warp_base = warp * 4;
    float q_cut_my[kNTilesPerWarp] = {-INFINITY, -INFINITY};
    uint8_t q_tr_my[kNTilesPerWarp] = {0, 0};
    int64_t q_sb_my[kNTilesPerWarp];
    int32_t q_cnt[4] = {0, 0, 0, 0};
#pragma unroll
    for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
      const int ql = q_warp_base + nt * 2 + hi_half;
      q_sb_my[nt] = (ql < valid_rows) ? get_q_score_base(ql) : 0;
    }

    // Partition valid_rows (<= 64) by distinct request ID using 64-bit mask (1 pass for 99.9% of CTAs).
    uint64_t pending =
        (valid_rows == 64) ? ~0ull : ((1ull << valid_rows) - 1ull);

    while (pending != 0ull) {
      const int first_qi = __ffsll(static_cast<long long>(pending)) - 1;
      const int32_t cur_req = s_req[first_qi];
      if (warp == 0) {
        const uint32_t m_lo = __ballot_sync(
            0xffffffffu, (lane < valid_rows) && (s_req[lane] == cur_req));
        const uint32_t m_hi = __ballot_sync(
            0xffffffffu, ((lane + 32) < valid_rows) && (s_req[lane + 32] == cur_req));
        int32_t rml = 0;
        if (((m_lo >> lane) & 1u) != 0u) rml = max(rml, s_seqlen[lane]);
        if (((m_hi >> lane) & 1u) != 0u) rml = max(rml, s_seqlen[lane + 32]);
#pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
          rml = max(rml, __shfl_xor_sync(0xffffffffu, rml, delta));
        }
        if (lane == 0) {
          s_ctrl[1] = static_cast<int32_t>(m_lo);
          s_ctrl[2] = static_cast<int32_t>(m_hi);
          s_ctrl[3] = rml;
        }
      }
      __syncthreads();

      const uint64_t cur_req_mask =
          static_cast<uint64_t>(static_cast<uint32_t>(s_ctrl[1])) |
          (static_cast<uint64_t>(static_cast<uint32_t>(s_ctrl[2])) << 32);
      const int32_t req_max_len = s_ctrl[3];
      pending &= ~cur_req_mask;

      const int32_t tile_num_pages = min((req_max_len + kPageSize - 1) >> 6, args.max_pages);
      const int32_t base_steps = tile_num_pages / split_k;
      const int32_t rem_steps = tile_num_pages % split_k;
      const int32_t step_begin = split_id * base_steps + min(split_id, rem_steps);
      const int32_t step_count = base_steps + (split_id < rem_steps ? 1 : 0);
      if (step_count <= 0 || cur_req < 0) continue;

      const int32_t* pt_row = args.block_table + static_cast<int64_t>(cur_req) * args.pt_stride_row;

      int32_t q_e_my[kNTilesPerWarp];
#pragma unroll
      for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
        const int ql = q_warp_base + nt * 2 + hi_half;
        q_e_my[nt] = (((cur_req_mask >> ql) & 1ull) != 0ull) ? s_seqlen[ql] : 0;
      }

      auto step_to_page = [&](int i) __attribute__((always_inline)) -> int32_t {
        return step_begin + (step_count - 1 - i);
      };

      auto issue_page_tile = [&](int32_t page_idx, int stage_idx) __attribute__((always_inline)) {
        const uint32_t stage_k = s_k_base + static_cast<uint32_t>(stage_idx * kBq64StageBytes);
        const uint32_t stage_ks = s_ks_base + static_cast<uint32_t>(stage_idx * kScalesBytesPerPage);
        const int32_t pid =
            (page_idx >= 0 && page_idx < args.max_pages) ? __ldg(pt_row + page_idx) : -1;
        const bool v_pg = (pid >= 0 && pid < args.num_pages);
        if (tx == 0) {
          s_ctrl[4 + stage_idx] = v_pg ? 1 : 0;
        }
        if (v_pg) {
          const uint8_t* page_ptr =
              args.k_cache + static_cast<int64_t>(pid) * args.kv_page_stride_bytes;
          cp_async_cg_16b_l2_256_full<kL2Stream>(stage_k + cp_smem_off, page_ptr + cp_src_off);
          if (ks_cp_active) {
            cp_async_cg_16b_l2_256_full<kL2Stream>(stage_ks + ks_cp_dst, page_ptr + ks_cp_src);
          }
        }
        cp_async_commit();
      };

#pragma unroll
      for (int s = 0; s < kBq64Stages - 1; ++s) {
        if (s < step_count) {
          issue_page_tile(step_to_page(s), s);
        } else {
          cp_async_commit();
        }
      }

      bool prev_need_trim = false;

      for (int step = 0; step < step_count; ++step) {
        const int cur_stage = step & 3;
        cp_async_wait<kBq64Stages - 2>();

        if (__syncthreads_or(prev_need_trim)) {
          cp_async_wait<0>();
          __syncthreads();
          if (lane == 0) {
#pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
              const int ql = q_warp_base + qi;
              if (ql < valid_rows) s_count[ql] = q_cnt[qi];
            }
          }
          __syncthreads();

          for (int q_l = 0; q_l < valid_rows; ++q_l) {
            if (((cur_req_mask >> q_l) & 1ull) == 0ull) continue;
            const int32_t cnt = s_count[q_l];
            if (cnt > topk && (cnt > trim_trigger || s_trimmed[q_l] == 0 || cnt >= topk + 256)) {
              const int64_t sb = get_q_score_base(q_l);
              const int64_t ib = sb + carry_cap;
              block_radix_select_smem(
                  args.carry_u32, sb, cnt, topk, tx, warp, lane, s_k_u32, s_wsum);
              block_compact_carry_from_smem(
                  args.carry_u32, sb, ib, topk, tx, warp, lane, s_k_u32, s_wsum,
                  s_cutoff, s_count, s_trimmed, q_l);
              if constexpr (kSplitK) {
                if (tx == 0) {
                  const uint32_t sc_u = f32_bits_to_sortable_u32(__float_as_uint(s_cutoff[q_l]));
                  atomicMax(args.shared_cutoff + (q_base + q_l), sc_u);
                }
              }
            }
          }
          __syncthreads();

#pragma unroll
          for (int qi = 0; qi < 4; ++qi) {
            const int ql = q_warp_base + qi;
            if (ql < valid_rows) q_cnt[qi] = s_count[ql];
          }
#pragma unroll
          for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
            const int ql = q_warp_base + nt * 2 + hi_half;
            if (ql < valid_rows && s_trimmed[ql] != 0) {
              const float sc = s_cutoff[ql];
              if (!q_tr_my[nt] || sc > q_cut_my[nt]) {
                q_cut_my[nt] = sc;
                q_tr_my[nt] = 1;
              }
            }
          }
          __syncthreads();

#pragma unroll
          for (int p = 0; p < kBq64Stages - 1; ++p) {
            if (step + p < step_count) {
              issue_page_tile(step_to_page(step + p), (step + p) & 3);
            } else {
              cp_async_commit();
            }
          }
          cp_async_wait<kBq64Stages - 2>();
          __syncthreads();
          prev_need_trim = false;
        }

        const int pf_step = step + (kBq64Stages - 1);
        if (pf_step < step_count) {
          issue_page_tile(step_to_page(pf_step), pf_step & 3);
        } else {
          cp_async_commit();
        }

        if (s_ctrl[4 + cur_stage] == 0) continue;

        if constexpr (kSplitK) {
          if ((step & 7) == 0) {
#pragma unroll
            for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
              const int ql = q_warp_base + nt * 2 + hi_half;
              if (ql < valid_rows) {
                const uint32_t sc_u = load_u32_cg(args.shared_cutoff + (q_base + ql));
                if (sc_u != 0u) {
                  const float sc_f = __uint_as_float(sortable_u32_to_f32_bits(sc_u));
                  if (!q_tr_my[nt] || sc_f > q_cut_my[nt]) {
                    q_cut_my[nt] = sc_f;
                    q_tr_my[nt] = 1;
                  }
                }
              }
            }
          }
        }

        const int32_t key_base = step_to_page(step) * kPageSize;
        const uint32_t cur_smem_base = s_k_base + static_cast<uint32_t>(cur_stage * kBq64StageBytes);
        const float* cur_ks = s_ks + cur_stage * kPageSize;

#pragma unroll
        for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
          float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          const uint32_t mt_base = cur_smem_base + static_cast<uint32_t>(mt * 16 * kHeadDim);
#pragma unroll
          for (int ki = 0; ki < kKTiles; ++ki) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, mt_base + ldm_off[ki]);
            mma_m16n8k32_e4m3_f32(
                acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, q_reg[0][ki][0], q_reg[0][ki][1]);
            mma_m16n8k32_e4m3_f32(
                acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, q_reg[1][ki][0], q_reg[1][ki][1]);
          }

          const float k_sc = cur_ks[mt * 16 + lane16];
          const int32_t k_idx = key_base + mt * 16 + lane16;

          {
            const float s0 = fmaf(fmaxf(acc0[0], 0.0f), w_even[0], fmaxf(acc0[1], 0.0f) * w_odd[0]);
            const float s1 = fmaf(fmaxf(acc0[2], 0.0f), w_even[0], fmaxf(acc0[3], 0.0f) * w_odd[0]);
            const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
            const float val = __shfl_sync(0xffffffffu, sum, src_lane) * k_sc;
            const bool admit = (k_idx < q_e_my[0]) && (!q_tr_my[0] || val > q_cut_my[0]);
            const uint32_t mask = __ballot_sync(0xffffffffu, admit);
            if (mask != 0u) {
              const uint32_t mask_e = mask & 0x0000ffffu;
              const uint32_t mask_o = mask >> 16;
              if (admit) {
                const uint32_t hm = hi_half ? mask_o : mask_e;
                const int32_t off = __popc(hm & lane16_lt_mask);
                const int32_t slot = (hi_half ? q_cnt[1] : q_cnt[0]) + off;
                args.carry_u32[q_sb_my[0] + slot] = __float_as_uint(val);
                args.carry_u32[q_sb_my[0] + carry_cap + slot] = static_cast<uint32_t>(k_idx);
              }
              q_cnt[0] += __popc(mask_e);
              q_cnt[1] += __popc(mask_o);
            }
          }

          {
            const float s0 = fmaf(fmaxf(acc1[0], 0.0f), w_even[1], fmaxf(acc1[1], 0.0f) * w_odd[1]);
            const float s1 = fmaf(fmaxf(acc1[2], 0.0f), w_even[1], fmaxf(acc1[3], 0.0f) * w_odd[1]);
            const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
            const float val = __shfl_sync(0xffffffffu, sum, src_lane) * k_sc;
            const bool admit = (k_idx < q_e_my[1]) && (!q_tr_my[1] || val > q_cut_my[1]);
            const uint32_t mask = __ballot_sync(0xffffffffu, admit);
            if (mask != 0u) {
              const uint32_t mask_e = mask & 0x0000ffffu;
              const uint32_t mask_o = mask >> 16;
              if (admit) {
                const uint32_t hm = hi_half ? mask_o : mask_e;
                const int32_t off = __popc(hm & lane16_lt_mask);
                const int32_t slot = (hi_half ? q_cnt[3] : q_cnt[2]) + off;
                args.carry_u32[q_sb_my[1] + slot] = __float_as_uint(val);
                args.carry_u32[q_sb_my[1] + carry_cap + slot] = static_cast<uint32_t>(k_idx);
              }
              q_cnt[2] += __popc(mask_e);
              q_cnt[3] += __popc(mask_o);
            }
          }
        }

        prev_need_trim = (q_cnt[0] > trim_trigger) || (q_cnt[1] > trim_trigger) ||
                         (q_cnt[2] > trim_trigger) || (q_cnt[3] > trim_trigger);
      }

      cp_async_wait<0>();
      __syncthreads();
    }

    if (lane == 0) {
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) {
        const int ql = q_warp_base + qi;
        if (ql < valid_rows) s_count[ql] = q_cnt[qi];
      }
    }
    __syncthreads();

    const int32_t* ep_kept_pos = reinterpret_cast<const int32_t*>(s_k_u32 + 4096);
    for (int q_l = 0; q_l < valid_rows; ++q_l) {
      const int qg = q_base + q_l;
      const int32_t cnt = s_count[q_l];
      const int64_t sb = get_q_score_base(q_l);
      const int64_t ib = sb + carry_cap;
      if constexpr (!kSplitK) {
        int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;
        if (cnt > topk) {
          block_radix_select_smem(args.carry_u32, sb, cnt, topk, tx, warp, lane, s_k_u32, s_wsum);
          for (int pos = tx; pos < topk; pos += kFusedThreads) {
            const int32_t sel_pos = ep_kept_pos[pos];
            out_row[pos] = static_cast<int32_t>(args.carry_u32[ib + sel_pos]);
          }
          __syncthreads();
        } else {
          for (int pos = tx; pos < topk; pos += kFusedThreads) {
            out_row[pos] = (pos < cnt) ? static_cast<int32_t>(args.carry_u32[ib + pos]) : -1;
          }
        }
      } else {
        if (cnt > topk) {
          block_radix_select_smem(args.carry_u32, sb, cnt, topk, tx, warp, lane, s_k_u32, s_wsum);
          block_compact_carry_from_smem(
              args.carry_u32, sb, ib, topk, tx, warp, lane, s_k_u32, s_wsum,
              s_cutoff, s_count, s_trimmed, q_l);
          if (tx == 0) {
            args.split_counts[static_cast<int64_t>(qg) * split_k + split_id] = topk;
          }
        } else if (tx == 0) {
          args.split_counts[static_cast<int64_t>(qg) * split_k + split_id] = cnt;
        }
      }
    }
    __syncthreads();
  }

  pdl_trigger(args.use_pdl);
}

// ============================================================================
// Kernel 4E: Exact 512-Thread In-SMEM 10+10+6+6 Split-K Merge Kernel (41 KiB SMEM)
// ============================================================================
//
// Merges `split_k` sorted/unsorted candidate lists (each <= topk <= 2048) per query row
// using 41 KiB SMEM (2 CTAs/SM, zero dynamic SMEM attribute):
//   - s_keys[4096] (16 KiB) + s_idx[4096] (16 KiB) + s_hist/s_kept_pos (8 KiB) + meta (1 KiB).
//   - When total candidates <= 4096 (~90%+ of SK=3 rows due to shared_cutoff pruning):
//     1 single in-SMEM radix select + direct coalesced write to out_indices!
//   - When total candidates > 4096: exact streaming chunk-merge in 2048-element steps,
//     always keeping exact top-K in SMEM (0 global temp writes, 0 SK limit).

constexpr size_t kMergeSmemBytes = (4096 + 4096 + 2048 + 128) * sizeof(uint32_t);  // 41472 B

__global__ void __launch_bounds__(kFusedThreads, 2)
sparse_mqa_indexer_merge_splits_kernel(const __grid_constant__ MergeSplitsArgs args) {
  const int qg = static_cast<int>(blockIdx.x);
  if (qg >= args.num_rows) return;

  const int tx = static_cast<int>(threadIdx.x);
  const int warp = tx >> 5;
  const int lane = tx & 31;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint32_t* s_keys = reinterpret_cast<uint32_t*>(smem_raw);                 // [4096] (16 KiB)
  int32_t* s_idx = reinterpret_cast<int32_t*>(s_keys + 4096);               // [4096] (16 KiB)
  int32_t* s_hist = s_idx + 4096;                                           // [1024] (aliased w/ s_kept_pos)
  int32_t* s_kept_pos = s_idx + 4096;                                       // [2048] (8 KiB)
  int32_t* s_wsum = s_kept_pos + 2048;                                      // [48]
  int32_t* s_meta = s_wsum + 48;                                            // [80]

  pdl_wait(args.use_pdl);

  const int32_t split_k = args.split_k;
  const int32_t topk = args.topk;
  const int32_t carry_cap = args.carry_cap;
  const int32_t* row_cnts = args.split_counts + static_cast<int64_t>(qg) * split_k;
  int32_t* out_row = args.out_indices + static_cast<int64_t>(qg) * args.out_stride_row;

  // Load split counts and compute total candidate count.
  if (warp == 0) {
    int32_t c = (lane < split_k) ? row_cnts[lane] : 0;
    if (lane < split_k) s_meta[lane] = c;
    int32_t tot = c;
#pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
      tot += __shfl_xor_sync(0xffffffffu, tot, delta);
    }
    if (lane == 0) s_meta[64] = tot;
  }
  __syncthreads();

  const int32_t total_cnt = s_meta[64];

  // Fast path 1: total_cnt <= topk -> copy directly + pad -1.
  if (total_cnt <= topk) {
    int32_t out_off = 0;
    for (int s = 0; s < split_k; ++s) {
      const int32_t cnt = s_meta[s];
      if (cnt <= 0) continue;
      const int64_t row_slot = static_cast<int64_t>(qg) * split_k + s;
      const int64_t ib = row_slot * static_cast<int64_t>(2 * carry_cap) + carry_cap;
      for (int pos = tx; pos < cnt; pos += kFusedThreads) {
        out_row[out_off + pos] = static_cast<int32_t>(args.carry_u32[ib + pos]);
      }
      out_off += cnt;
    }
    for (int pos = out_off + tx; pos < topk; pos += kFusedThreads) {
      out_row[pos] = -1;
    }
    pdl_trigger(args.use_pdl);
    return;
  }

  // Fast path 2: total_cnt <= 4096 -> single in-SMEM radix select!
  if (total_cnt <= 4096) {
    int32_t cur_off = 0;
    for (int s = 0; s < split_k; ++s) {
      const int32_t cnt = s_meta[s];
      if (cnt <= 0) continue;
      const int64_t row_slot = static_cast<int64_t>(qg) * split_k + s;
      const int64_t sb = row_slot * static_cast<int64_t>(2 * carry_cap);
      const int64_t ib = sb + carry_cap;
      for (int pos = tx; pos < cnt; pos += kFusedThreads) {
        s_keys[cur_off + pos] = f32_bits_to_sortable_u32(args.carry_u32[sb + pos]);
        s_idx[cur_off + pos] = static_cast<int32_t>(args.carry_u32[ib + pos]);
      }
      cur_off += cnt;
    }
    __syncthreads();

    block_radix_select_from_smem_keys(
        s_keys, total_cnt, topk, tx, warp, lane, s_hist, s_kept_pos, nullptr, s_wsum);
    for (int pos = tx; pos < topk; pos += kFusedThreads) {
      out_row[pos] = s_idx[s_kept_pos[pos]];
    }
    pdl_trigger(args.use_pdl);
    return;
  }

  // General streaming chunk-merge path (total_cnt > 4096):
  // Maintains exact running Top-K in s_keys[0..cur_n-1] / s_idx[0..cur_n-1],
  // appending each split (<= topk <= 2048) and compacting in SMEM whenever cur_n + cnt > 4096.
  int32_t cur_n = 0;
  for (int s = 0; s < split_k; ++s) {
    const int32_t cnt = s_meta[s];
    if (cnt <= 0) continue;
    if (cur_n + cnt > 4096) {
      __syncthreads();
      block_radix_select_from_smem_keys(
          s_keys, cur_n, topk, tx, warp, lane, s_hist, s_kept_pos, nullptr, s_wsum);
      // Compact s_keys & s_idx in registers (max 4 elements/thread for topk <= 2048).
      uint32_t rk[4];
      int32_t ri[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int pos = tx + u * kFusedThreads;
        if (pos < topk) {
          const int32_t sel = s_kept_pos[pos];
          rk[u] = s_keys[sel];
          ri[u] = s_idx[sel];
        }
      }
      __syncthreads();
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int pos = tx + u * kFusedThreads;
        if (pos < topk) {
          s_keys[pos] = rk[u];
          s_idx[pos] = ri[u];
        }
      }
      __syncthreads();
      cur_n = topk;
    }

    const int64_t row_slot = static_cast<int64_t>(qg) * split_k + s;
    const int64_t sb = row_slot * static_cast<int64_t>(2 * carry_cap);
    const int64_t ib = sb + carry_cap;
    for (int pos = tx; pos < cnt; pos += kFusedThreads) {
      s_keys[cur_n + pos] = f32_bits_to_sortable_u32(args.carry_u32[sb + pos]);
      s_idx[cur_n + pos] = static_cast<int32_t>(args.carry_u32[ib + pos]);
    }
    cur_n += cnt;
  }
  __syncthreads();

  if (cur_n > topk) {
    block_radix_select_from_smem_keys(
        s_keys, cur_n, topk, tx, warp, lane, s_hist, s_kept_pos, nullptr, s_wsum);
    for (int pos = tx; pos < topk; pos += kFusedThreads) {
      out_row[pos] = s_idx[s_kept_pos[pos]];
    }
  } else {
    for (int pos = tx; pos < topk; pos += kFusedThreads) {
      out_row[pos] = (pos < cur_n) ? s_idx[pos] : -1;
    }
  }
  pdl_trigger(args.use_pdl);
}

inline int choose_bq64_split_k(
    int64_t num_rows,
    int64_t num_keys,
    int32_t topk,
    int sm_count) {
  if (const char* env = std::getenv("QUASAR_SPARSE_MQA_FUSED_SPLITK")) {
    const int forced = std::atoi(env);
    if (forced >= 1 && forced <= 16) return forced;
  }
  const int64_t num_q_tiles = std::max<int64_t>(1, (num_rows + kBq64TileQ - 1) / kBq64TileQ);
  if (num_keys <= static_cast<int64_t>(2 * topk) || num_q_tiles >= sm_count) {
    return 1;
  }
  // Fill all SMs (188 on RTX PRO 6000) within 1 wave of 2 CTAs/SM (<= 376 CTAs),
  // requiring >= 2*topk keys per split so each split amortizes radix & merge cleanly.
  const int max_sk_keys =
      static_cast<int>(std::max<int64_t>(1, num_keys / std::max<int64_t>(1, 2 * topk)));
  const int ideal_sk = static_cast<int>((sm_count + num_q_tiles - 1) / num_q_tiles);
  int sk = std::min(std::min(ideal_sk, max_sk_keys), 12);
  if (num_q_tiles * sk > 2 * sm_count) {
    sk = std::max(1, static_cast<int>((2 * sm_count) / num_q_tiles));
  }
  return std::max(1, sk);
}

inline int32_t choose_bq64_carry_cap(int32_t topk, int split_k, int64_t total_rows_ctas, int64_t l2_bytes) {
  if (split_k > 1) {
    const int32_t base = std::max(2 * topk, topk + 512);
    const int32_t target = (topk == 2048) ? 2560 : (((base + 255) / 256) * 256);
    return std::min(target, kFusedCarryCapMax);
  }
  const int32_t base = std::max(2 * topk, topk + 1024);
  const int32_t aligned = ((base + 511) / 512) * 512;
  int32_t ccap = std::min(aligned, kFusedCarryCapMax);
  if (topk == 2048 && total_rows_ctas * static_cast<int64_t>(ccap) * 8 > l2_bytes) {
    ccap = 3072;
  }
  return ccap;
}

inline int32_t choose_fused_carry_cap(int32_t topk) {
  const int32_t base = std::max(2 * topk, topk + 1024);
  const int32_t aligned = ((base + 511) / 512) * 512;
  return std::min(aligned, kFusedCarryCapMax);
}

inline int choose_fused_q_tile(
    int eff_heads,
    int64_t num_rows,
    int32_t topk,
    int sm_count,
    int64_t l2_bytes,
    int32_t& carry_cap_out) {
  int32_t ccap = choose_fused_carry_cap(topk);
  if (eff_heads != 4) {
    carry_cap_out = ccap;
    return 16;
  }
  // Optional env override for profiling (QUASAR_SPARSE_MQA_FUSED_QTILE=16|32|64).
  if (const char* env = std::getenv("QUASAR_SPARSE_MQA_FUSED_QTILE")) {
    if (env[0] == '6' && env[1] == '4') {
      carry_cap_out = ccap;
      return 64;
    }
    if (env[0] == '3' && env[1] == '2') {
      const int64_t ctas32 = std::min<int64_t>((num_rows + 31) / 32, sm_count);
      if (ctas32 * 32 * ccap * 8 > l2_bytes && topk == 2048) ccap = 3072;
      carry_cap_out = ccap;
      return 32;
    }
    if (env[0] == '1' && env[1] == '6') {
      carry_cap_out = ccap;
      return 16;
    }
  }
  // Default to high-throughput BQ=64 register-pinned kernel for H=4 prefill (M >= 64).
  if (num_rows >= kBq64TileQ) {
    carry_cap_out = ccap;
    return 64;
  }
  const int64_t tiles16 = std::max<int64_t>(1, (num_rows + 15) / 16);
  const int64_t tiles32 = std::max<int64_t>(1, (num_rows + 31) / 32);
  const int64_t waves16 = (tiles16 + sm_count - 1) / sm_count;
  const int64_t waves32 = (tiles32 + sm_count - 1) / sm_count;
  if (waves32 < waves16 && waves32 * 32 <= waves16 * 16) {
    const int64_t ctas32 = std::min<int64_t>(tiles32, sm_count);
    if (ctas32 * 32 * static_cast<int64_t>(ccap) * 8 <= l2_bytes) {
      carry_cap_out = ccap;
      return 32;
    }
    if (topk == 2048 && ctas32 * 32 * 3072LL * 8 <= l2_bytes) {
      carry_cap_out = 3072;
      return 32;
    }
  }
  const int64_t ctas16 = std::min<int64_t>(tiles16, sm_count);
  if (topk == 2048 && ctas16 * 16 * static_cast<int64_t>(ccap) * 8 > l2_bytes) {
    ccap = 3072;
  }
  carry_cap_out = ccap;
  return 16;
}

template <bool kSplitK, bool kL2Stream>
void launch_ragged_topk_bq64_inst(
    const RaggedTopkArgs& args,
    dim3 grid,
    cudaStream_t stream) {
  launch_with_pdl(
      stream,
      grid,
      dim3(static_cast<uint32_t>(kFusedThreads), 1u, 1u),
      kBq64SmemBytes,
      args.use_pdl,
      sparse_mqa_indexer_ragged_topk_bq64_kernel<kSplitK, kL2Stream>,
      args);
}

template <bool kSplitK, bool kL2Stream>
void launch_paged_topk_bq64_inst(
    const PagedTopkArgs& args,
    dim3 grid,
    cudaStream_t stream) {
  launch_with_pdl(
      stream,
      grid,
      dim3(static_cast<uint32_t>(kFusedThreads), 1u, 1u),
      kBq64SmemBytes,
      args.use_pdl,
      sparse_mqa_indexer_paged_topk_bq64_kernel<kSplitK, kL2Stream>,
      args);
}

inline void launch_merge_splits(
    const MergeSplitsArgs& args,
    cudaStream_t stream) {
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(args.num_rows), 1u, 1u),
      dim3(static_cast<uint32_t>(kFusedThreads), 1u, 1u),
      kMergeSmemBytes,
      args.use_pdl,
      sparse_mqa_indexer_merge_splits_kernel,
      args);
}

template <int kHeads, int kQTile, bool kL2Stream>
void launch_ragged_topk_inst(
    const RaggedTopkArgs& args,
    int num_ctas,
    cudaStream_t stream) {
  constexpr size_t kSmemBytes = fused_topk_smem_bytes<kHeads, kQTile>();
  static bool s_configured[kMaxDevices] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (kSmemBytes > 48u * 1024u && (dev < 0 || dev >= kMaxDevices || !s_configured[dev])) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        sparse_mqa_indexer_ragged_topk_kernel<kHeads, kQTile, kL2Stream>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes)));
    if (dev >= 0 && dev < kMaxDevices) s_configured[dev] = true;
  }
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(num_ctas), 1u, 1u),
      dim3(static_cast<uint32_t>(kFusedThreads), 1u, 1u),
      kSmemBytes,
      args.use_pdl,
      sparse_mqa_indexer_ragged_topk_kernel<kHeads, kQTile, kL2Stream>,
      args);
}

template <int kHeads, int kQTile>
void launch_ragged_topk_typed(
    RaggedTopkArgs& args,
    int num_ctas,
    bool l2_stream,
    cudaStream_t stream) {
  if (l2_stream) {
    launch_ragged_topk_inst<kHeads, kQTile, true>(args, num_ctas, stream);
  } else {
    launch_ragged_topk_inst<kHeads, kQTile, false>(args, num_ctas, stream);
  }
}

template <int kHeads, int kQTile, bool kL2Stream>
void launch_paged_topk_inst(
    const PagedTopkArgs& args,
    int num_ctas,
    cudaStream_t stream) {
  constexpr size_t kSmemBytes = fused_topk_smem_bytes<kHeads, kQTile>();
  static bool s_configured[kMaxDevices] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (kSmemBytes > 48u * 1024u && (dev < 0 || dev >= kMaxDevices || !s_configured[dev])) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        sparse_mqa_indexer_paged_topk_kernel<kHeads, kQTile, kL2Stream>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes)));
    if (dev >= 0 && dev < kMaxDevices) s_configured[dev] = true;
  }
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(num_ctas), 1u, 1u),
      dim3(static_cast<uint32_t>(kFusedThreads), 1u, 1u),
      kSmemBytes,
      args.use_pdl,
      sparse_mqa_indexer_paged_topk_kernel<kHeads, kQTile, kL2Stream>,
      args);
}

template <int kHeads, int kQTile>
void launch_paged_topk_typed(
    PagedTopkArgs& args,
    int num_ctas,
    bool l2_stream,
    cudaStream_t stream) {
  if (l2_stream) {
    launch_paged_topk_inst<kHeads, kQTile, true>(args, num_ctas, stream);
  } else {
    launch_paged_topk_inst<kHeads, kQTile, false>(args, num_ctas, stream);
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

  // Reuse-aware L2 streaming policy (compile-time kL2Stream template -> zero overhead when false):
  // - Decode/verify scans each K page once -> always stream with L2::evict_first.
  // - Multi-Q-block prefill reuses K pages across Q-blocks when working set fits in <= 48 MiB L2;
  //   only stream K pages when K exceeds 48 MiB or q_blocks <= 16.
  const int64_t k_working_bytes = max_pages * static_cast<int64_t>(kBytesPerPage);
  const int64_t q_blocks_prefill = (M + (128 / eff_heads) - 1) / (128 / eff_heads);
  args.l2_stream = sm120_l2_stream_enabled() &&
                   (!use_prefill || k_working_bytes > (48LL << 20) || q_blocks_prefill <= 16);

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

  // Reuse-aware L2 streaming for ragged prefill (compile-time kL2Stream template -> exact
  // zero-overhead non-streaming SASS whenever !args.l2_stream):
  // When K fits in <= 48 MiB (e.g. 16 MiB @ 128K, 40 MiB @ 320K) and > 16 Q-blocks reuse K
  // (e.g. Q >= 2048), keep K in L2 while logit stores stream via st.global.cs.
  // Stream K with L2::evict_first only when K > 48 MiB or q_blocks <= 16.
  const int64_t k_bytes = K * k.stride(0);
  const int64_t q_blocks = (M + (128 / eff_heads) - 1) / (128 / eff_heads);
  args.l2_stream = sm120_l2_stream_enabled() && (k_bytes > (48LL << 20) || q_blocks <= 16);

  const int sm_count = get_sm_count(q.get_device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  ScopedL2PersistWindow l2_win(
      stream,
      q.get_device(),
      k.data_ptr(),
      static_cast<size_t>(k_bytes),
      sm120_l2_persist_enabled() && !args.l2_stream);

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

at::Tensor sparse_mqa_indexer_ragged_topk_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k,
    const at::Tensor& k_scales,
    const at::Tensor& starts,
    const at::Tensor& ends,
    int64_t topk,
    int64_t num_heads,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl) {
  using namespace sparse_mqa_indexer_sm120;

  TORCH_CHECK(q.is_cuda() && q.dim() == 3, "q must be CUDA [M, H, 128]");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn || q.scalar_type() == at::kByte,
              "q must be float8_e4m3fn (or raw uint8 view)");
  TORCH_CHECK(q.size(2) == kHeadDim && q.stride(2) == 1,
              "q must have head_dim=128 with contiguous last dim");
  TORCH_CHECK(topk > 0 && topk <= kFusedTopkMax,
              "sparse_mqa_indexer_ragged_topk_sm120 requires 0 < topk <= 2048, got ", topk);

  const int64_t M = q.size(0);
  const int64_t eff_heads = (num_heads > 0) ? num_heads : q.size(1);
  TORCH_CHECK(eff_heads == 4 || eff_heads == 8 || eff_heads == 16,
              "sparse_mqa_indexer_ragged_topk_sm120 supports num_heads in {4, 8, 16}, got ", eff_heads);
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
  if (out_opt.has_value()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kInt &&
                    out.size(0) == M && out.size(1) == topk && out.stride(1) == 1,
                "out must be CUDA int32 [M, topk] with stride(1)==1");
  } else {
    out = torch::empty({M, topk}, starts.options().dtype(torch::kInt32));
  }
  if (M == 0) {
    return out;
  }
  if (K == 0) {
    out.fill_(-1);
    return out;
  }

  const int dev = q.get_device();
  const int sm_count = get_sm_count(dev);
  const int64_t l2_bytes = static_cast<int64_t>(get_l2_cache_bytes(dev));
  int32_t carry_cap = 0;
  const int q_tile = choose_fused_q_tile(
      static_cast<int>(eff_heads), M, static_cast<int32_t>(topk), sm_count, l2_bytes, carry_cap);
  const int num_q_tiles = static_cast<int>((M + q_tile - 1) / q_tile);
  const int split_k =
      (eff_heads == 4 && q_tile == 64)
          ? choose_bq64_split_k(M, K, static_cast<int32_t>(topk), sm_count)
          : 1;
  const int num_ctas =
      (split_k > 1) ? num_q_tiles : std::max(1, std::min(num_q_tiles, sm_count));
  if (eff_heads == 4 && q_tile == 64) {
    carry_cap = choose_bq64_carry_cap(
        static_cast<int32_t>(topk),
        split_k,
        static_cast<int64_t>(num_ctas) * kBq64TileQ * split_k,
        l2_bytes);
  }

  const int64_t carry_words =
      (split_k > 1)
          ? (static_cast<int64_t>(M) * static_cast<int64_t>(split_k) *
             static_cast<int64_t>(2 * carry_cap))
          : (static_cast<int64_t>(num_ctas) * static_cast<int64_t>(q_tile) *
             static_cast<int64_t>(2 * carry_cap));
  at::Tensor carry_buf = torch::empty({carry_words}, starts.options().dtype(torch::kInt32));
  at::Tensor shared_cutoff_buf;
  at::Tensor split_counts_buf;
  if (split_k > 1) {
    shared_cutoff_buf = torch::zeros({M}, starts.options().dtype(torch::kInt32));
    split_counts_buf = torch::empty({M * split_k}, starts.options().dtype(torch::kInt32));
  }

  RaggedTopkArgs args;
  args.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  args.weights = weights.data_ptr<float>();
  args.k = reinterpret_cast<const uint8_t*>(k.data_ptr());
  args.k_scales = ks_1d.data_ptr<float>();
  args.starts = starts.data_ptr<int32_t>();
  args.ends = ends.data_ptr<int32_t>();
  args.carry_u32 = reinterpret_cast<uint32_t*>(carry_buf.data_ptr<int32_t>());
  args.out_indices = out.data_ptr<int32_t>();
  args.shared_cutoff =
      (split_k > 1) ? reinterpret_cast<uint32_t*>(shared_cutoff_buf.data_ptr<int32_t>()) : nullptr;
  args.split_counts = (split_k > 1) ? split_counts_buf.data_ptr<int32_t>() : nullptr;
  args.q_stride_row = q.stride(0);
  args.q_stride_head = q.stride(1);
  args.w_stride_row = weights.stride(0);
  args.k_stride_row = k.stride(0);
  args.out_stride_row = out.stride(0);
  args.num_rows = static_cast<int32_t>(M);
  args.num_keys = static_cast<int32_t>(K);
  args.topk = static_cast<int32_t>(topk);
  args.carry_cap = carry_cap;
  args.split_k = split_k;
  args.q_16b_aligned = ((reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u) == 0u) &&
                       ((q.stride(0) & 15) == 0) && ((q.stride(1) & 15) == 0);
  args.use_pdl = pdl;

  const int64_t k_bytes = K * k.stride(0);
  const int64_t carry_bytes = carry_words * static_cast<int64_t>(sizeof(uint32_t));
  // Keep K cached in L2 whenever K alone fits easily (<= 48 MiB) so all BQ=64 CTAs reuse K from L2!
  const bool l2_stream =
      sm120_l2_stream_enabled() &&
      ((eff_heads == 4 && q_tile == 64)
           ? (k_bytes > (48LL << 20))
           : ((k_bytes + carry_bytes) > (3 * l2_bytes) / 4));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (eff_heads == 4) {
    if (q_tile == 64) {
      if (split_k > 1) {
        const dim3 grid(static_cast<uint32_t>(num_q_tiles), static_cast<uint32_t>(split_k), 1u);
        if (l2_stream) launch_ragged_topk_bq64_inst<true, true>(args, grid, stream);
        else launch_ragged_topk_bq64_inst<true, false>(args, grid, stream);

        MergeSplitsArgs margs;
        margs.carry_u32 = args.carry_u32;
        margs.split_counts = args.split_counts;
        margs.out_indices = args.out_indices;
        margs.out_stride_row = args.out_stride_row;
        margs.num_rows = args.num_rows;
        margs.split_k = split_k;
        margs.topk = args.topk;
        margs.carry_cap = carry_cap;
        margs.use_pdl = pdl;
        launch_merge_splits(margs, stream);
      } else {
        const dim3 grid(static_cast<uint32_t>(num_ctas), 1u, 1u);
        if (l2_stream) launch_ragged_topk_bq64_inst<false, true>(args, grid, stream);
        else launch_ragged_topk_bq64_inst<false, false>(args, grid, stream);
      }
    } else if (q_tile == 32) {
      launch_ragged_topk_typed<4, 32>(args, num_ctas, l2_stream, stream);
    } else {
      launch_ragged_topk_typed<4, 16>(args, num_ctas, l2_stream, stream);
    }
  } else if (eff_heads == 8) {
    launch_ragged_topk_typed<8, 16>(args, num_ctas, l2_stream, stream);
  } else {
    launch_ragged_topk_typed<16, 16>(args, num_ctas, l2_stream, stream);
  }

  return out;
}

at::Tensor sparse_mqa_indexer_paged_topk_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k_cache,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    int64_t topk,
    int64_t num_heads,
    const c10::optional<at::Tensor>& row_to_req,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl) {
  using namespace sparse_mqa_indexer_sm120;

  at::Tensor q_3d = (q.dim() == 4 && q.size(1) == 1) ? q.squeeze(1) : q;
  TORCH_CHECK(q_3d.is_cuda() && q_3d.dim() == 3,
              "q must be CUDA [M, H, 128] or [M, 1, H, 128]");
  TORCH_CHECK(q_3d.scalar_type() == at::kFloat8_e4m3fn || q_3d.scalar_type() == at::kByte,
              "q must be float8_e4m3fn (or raw uint8 view)");
  TORCH_CHECK(q_3d.size(2) == kHeadDim && q_3d.stride(2) == 1,
              "q must have head_dim=128 with contiguous last dim");
  TORCH_CHECK(topk > 0 && topk <= kFusedTopkMax,
              "sparse_mqa_indexer_paged_topk_sm120 requires 0 < topk <= 2048, got ", topk);

  const int64_t M = q_3d.size(0);
  const int64_t eff_heads = (num_heads > 0) ? num_heads : q_3d.size(1);
  TORCH_CHECK(eff_heads == 4 || eff_heads == 8 || eff_heads == 16,
              "sparse_mqa_indexer_paged_topk_sm120 supports num_heads in {4, 8, 16}, got ", eff_heads);
  TORCH_CHECK(q_3d.size(1) >= eff_heads,
              "q.size(1) (", q_3d.size(1), ") < num_heads (", eff_heads, ")");

  TORCH_CHECK(weights.is_cuda() && weights.dim() == 2 && weights.scalar_type() == at::kFloat &&
                  weights.size(0) == M && weights.size(1) >= eff_heads && weights.stride(1) == 1,
              "weights must be CUDA float32 [M, >=H] with stride(1)==1");

  int64_t num_pages = k_cache.size(0);
  int64_t kv_page_stride_bytes = 0;
  if (k_cache.dim() == 2) {
    TORCH_CHECK(k_cache.size(1) == kBytesPerPage && k_cache.stride(1) == 1,
                "2D k_cache must have shape [num_pages, 8448] with stride(1)==1");
    kv_page_stride_bytes =
        (num_pages > 1) ? (k_cache.stride(0) * k_cache.element_size()) : kBytesPerPage;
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
              "block_table must be CUDA int32 [B_or_M, max_pages] with stride(1)==1");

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

  c10::cuda::CUDAGuard guard(q_3d.device());
  at::Tensor out;
  if (out_opt.has_value()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kInt &&
                    out.size(0) == M && out.size(1) == topk && out.stride(1) == 1,
                "out must be CUDA int32 [M, topk] with stride(1)==1");
  } else {
    out = torch::empty({M, topk}, ctx_1d.options().dtype(torch::kInt32));
  }
  if (M == 0) {
    return out;
  }
  if (max_pages == 0 || num_pages == 0) {
    out.fill_(-1);
    return out;
  }

  const int dev = q_3d.get_device();
  const int sm_count = get_sm_count(dev);
  const int64_t l2_bytes = static_cast<int64_t>(get_l2_cache_bytes(dev));
  int32_t carry_cap = 0;
  int q_tile = 1;
  if (block_table_per_req) {
    q_tile = choose_fused_q_tile(
        static_cast<int>(eff_heads), M, static_cast<int32_t>(topk), sm_count, l2_bytes, carry_cap);
  } else {
    carry_cap = choose_fused_carry_cap(static_cast<int32_t>(topk));
    q_tile = 1;
  }
  const int num_q_tiles = static_cast<int>((M + q_tile - 1) / q_tile);
  const int split_k =
      (eff_heads == 4 && q_tile == 64 && block_table_per_req)
          ? choose_bq64_split_k(M, max_pages * kPageSize, static_cast<int32_t>(topk), sm_count)
          : 1;
  const int num_ctas =
      (split_k > 1) ? num_q_tiles : std::max(1, std::min(num_q_tiles, sm_count));
  if (eff_heads == 4 && q_tile == 64) {
    carry_cap = choose_bq64_carry_cap(
        static_cast<int32_t>(topk),
        split_k,
        static_cast<int64_t>(num_ctas) * kBq64TileQ * split_k,
        l2_bytes);
  }

  const int64_t carry_words =
      (split_k > 1)
          ? (static_cast<int64_t>(M) * static_cast<int64_t>(split_k) *
             static_cast<int64_t>(2 * carry_cap))
          : (static_cast<int64_t>(num_ctas) * static_cast<int64_t>(q_tile) *
             static_cast<int64_t>(2 * carry_cap));
  at::Tensor carry_buf = torch::empty({carry_words}, ctx_1d.options().dtype(torch::kInt32));
  at::Tensor shared_cutoff_buf;
  at::Tensor split_counts_buf;
  if (split_k > 1) {
    shared_cutoff_buf = torch::zeros({M}, ctx_1d.options().dtype(torch::kInt32));
    split_counts_buf = torch::empty({M * split_k}, ctx_1d.options().dtype(torch::kInt32));
  }

  PagedTopkArgs args;
  args.q = reinterpret_cast<const uint8_t*>(q_3d.data_ptr());
  args.weights = weights.data_ptr<float>();
  args.k_cache = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  args.block_table = block_table.data_ptr<int32_t>();
  args.context_lens = ctx_1d.data_ptr<int32_t>();
  args.row_to_req = row_to_req_ptr;
  args.carry_u32 = reinterpret_cast<uint32_t*>(carry_buf.data_ptr<int32_t>());
  args.out_indices = out.data_ptr<int32_t>();
  args.shared_cutoff =
      (split_k > 1) ? reinterpret_cast<uint32_t*>(shared_cutoff_buf.data_ptr<int32_t>()) : nullptr;
  args.split_counts = (split_k > 1) ? split_counts_buf.data_ptr<int32_t>() : nullptr;
  args.q_stride_row = q_3d.stride(0);
  args.q_stride_head = q_3d.stride(1);
  args.w_stride_row = weights.stride(0);
  args.kv_page_stride_bytes = kv_page_stride_bytes;
  args.pt_stride_row = block_table.stride(0);
  args.out_stride_row = out.stride(0);
  args.num_rows = static_cast<int32_t>(M);
  args.num_pages = static_cast<int32_t>(num_pages);
  args.max_pages = static_cast<int32_t>(max_pages);
  args.topk = static_cast<int32_t>(topk);
  args.carry_cap = carry_cap;
  args.split_k = split_k;
  args.block_table_per_req = block_table_per_req;
  args.q_16b_aligned = ((reinterpret_cast<uintptr_t>(q_3d.data_ptr()) & 15u) == 0u) &&
                       ((q_3d.stride(0) & 15) == 0) && ((q_3d.stride(1) & 15) == 0);
  args.use_pdl = pdl;

  const int64_t k_working_bytes = max_pages * static_cast<int64_t>(kBytesPerPage);
  const int64_t carry_bytes = carry_words * static_cast<int64_t>(sizeof(uint32_t));
  const bool l2_stream =
      sm120_l2_stream_enabled() &&
      ((eff_heads == 4 && q_tile == 64)
           ? (!block_table_per_req || k_working_bytes > (48LL << 20))
           : (!block_table_per_req || (k_working_bytes + carry_bytes) > (3 * l2_bytes) / 4));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (eff_heads == 4) {
    if (q_tile == 64) {
      if (split_k > 1) {
        const dim3 grid(static_cast<uint32_t>(num_q_tiles), static_cast<uint32_t>(split_k), 1u);
        if (l2_stream) launch_paged_topk_bq64_inst<true, true>(args, grid, stream);
        else launch_paged_topk_bq64_inst<true, false>(args, grid, stream);

        MergeSplitsArgs margs;
        margs.carry_u32 = args.carry_u32;
        margs.split_counts = args.split_counts;
        margs.out_indices = args.out_indices;
        margs.out_stride_row = args.out_stride_row;
        margs.num_rows = args.num_rows;
        margs.split_k = split_k;
        margs.topk = args.topk;
        margs.carry_cap = carry_cap;
        margs.use_pdl = pdl;
        launch_merge_splits(margs, stream);
      } else {
        const dim3 grid(static_cast<uint32_t>(num_ctas), 1u, 1u);
        if (l2_stream) launch_paged_topk_bq64_inst<false, true>(args, grid, stream);
        else launch_paged_topk_bq64_inst<false, false>(args, grid, stream);
      }
    } else if (q_tile == 32) {
      launch_paged_topk_typed<4, 32>(args, num_ctas, l2_stream, stream);
    } else if (q_tile == 16) {
      launch_paged_topk_typed<4, 16>(args, num_ctas, l2_stream, stream);
    } else {
      launch_paged_topk_typed<4, 1>(args, num_ctas, l2_stream, stream);
    }
  } else if (eff_heads == 8) {
    if (q_tile == 16) {
      launch_paged_topk_typed<8, 16>(args, num_ctas, l2_stream, stream);
    } else {
      launch_paged_topk_typed<8, 1>(args, num_ctas, l2_stream, stream);
    }
  } else {
    if (q_tile == 16) {
      launch_paged_topk_typed<16, 16>(args, num_ctas, l2_stream, stream);
    } else {
      launch_paged_topk_typed<16, 1>(args, num_ctas, l2_stream, stream);
    }
  }

  return out;
}

// ============================================================================
// Kernel 5: 2-Kernel BF16-Score Ragged Prefill Indexer + 11+5-Bit Radix Top-K
//           with Inline `page_table` Gather (SM120/SM121)
//
// Kernel 5A (`sparse_mqa_indexer_ragged_bf16_mw1_kernel` + generic H in {8,16}):
//   - Branchless `mw1` FP8 Tensor-Core scorer emitting BF16 scores (`cvt.rn.bf16x2.f32`),
//     preserving full FP32 exponent range with 0 overflow while halving score HBM bandwidth
//     (2.15 GB -> 1.07 GB @ 65K; 3.4 GB -> 1.7 GB @ 103K).
//   - Fuses pairs of consecutive 64-key interior tiles in registers into single-row 256B
//     64-bit streaming stores (`st.global.cs.v2.u32` / `STG.E.EF.64`, 2 full cache lines
//     per warp instruction on 256B-aligned tile pairs) matching FP32 mw1's store width
//     at half the memory traffic.
// Kernel 5B (`sparse_mqa_bf16_radix_topk_slots_kernel`):
//   - 512-thread, 2-CTA/SM (32 warps/SM, L2-resident working set <= 76 MiB @ 103K)
//     11+5-bit Radix Top-K over order-preserving uint16_t keys:
//       * Pass 1: 2x-unrolled branchless `uint4` L2-cached loads + 4-way warp-replicated
//         2048-bin (sign + 8 exp + 2 mantissa -> 16x finer than 8-bit) direct SMEM
//         `atomicAdd` histogram (zero `__match_any_sync`).
//       * Pass 2: L2-hot `L2::evict_first` `uint4` scan with scalar fast-reject skipping
//         ~97% of elements, emitting `> pivot_hi` directly and compacting up to 9,216
//         `== pivot_hi` candidates (`(lo5 << 27) | lpos`) into the reused SMEM union.
//       * Pass 3: Single-warp 32-bin `lo5` scan + compact SMEM emission with inline
//         `page_table` gather (strictly 2 global passes on 99.999% of rows).
// ============================================================================

namespace sparse_mqa_indexer_sm120 {
namespace {

__device__ __forceinline__ uint32_t cvt_f32x2_to_bf16x2_u32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
  return out;
#else
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  uint32_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
#endif
}

__device__ __forceinline__ uint16_t cvt_f32_to_bf16_u16(float x) {
  __nv_bfloat16 v = __float2bfloat16_rn(x);
  return __bfloat16_as_ushort(v);
}

__device__ __forceinline__ void st_global_cs_v4_u32(void* ptr, uint4 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               ::"l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
#else
  *reinterpret_cast<uint4*>(ptr) = val;
#endif
}

__device__ __forceinline__ void st_global_cs_v2_u32(void* ptr, uint2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(ptr), "r"(val.x), "r"(val.y) : "memory");
#else
  *reinterpret_cast<uint2*>(ptr) = val;
#endif
}

__device__ __forceinline__ void st_global_cs_u32(void* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.u32 [%0], %1;\n" ::"l"(ptr), "r"(val) : "memory");
#else
  *reinterpret_cast<uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ void st_global_cs_u16(uint16_t* ptr, uint16_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.u16 [%0], %1;\n" ::"l"(ptr), "h"(val) : "memory");
#else
  *ptr = val;
#endif
}

template <bool kStreamStore>
__device__ __forceinline__ void store_logit_v4_bf16(uint16_t* ptr, uint2 val) {
  if constexpr (kStreamStore) {
    st_global_cs_v2_u32(ptr, val);
  } else {
    *reinterpret_cast<uint2*>(ptr) = val;
  }
}

template <bool kStreamStore>
__device__ __forceinline__ void store_logit_v2_bf16(uint16_t* ptr, uint32_t val) {
  if constexpr (kStreamStore) {
    st_global_cs_u32(ptr, val);
  } else {
    *reinterpret_cast<uint32_t*>(ptr) = val;
  }
}

template <bool kStreamStore>
__device__ __forceinline__ void store_logit_bf16(uint16_t* ptr, uint16_t val) {
  if constexpr (kStreamStore) {
    st_global_cs_u16(ptr, val);
  } else {
    *ptr = val;
  }
}

// Branchless order-preserving BF16 -> uint32_t key in [0..65535]:
//   NaN -> 0x0000, -inf -> 0x007F, finite neg -> [0x0080..0x7FFF],
//   +0.0 -> 0x8000, finite pos -> [0x8001..0xFF7F], +inf -> 0xFF80.
__device__ __forceinline__ uint32_t bf16_to_sortable_u32(uint32_t bits) {
  const uint32_t mask = (bits & 0x8000u) ? 0xFFFFu : 0x8000u;
  const uint32_t sortable = bits ^ mask;
  return ((bits & 0x7FFFu) > 0x7F80u) ? 0u : sortable;
}

template <int kThreads, bool kStreamStore>
__device__ __forceinline__ void fill_neg_inf_range_bf16(
    uint16_t* __restrict__ logits,
    int64_t logits_stride_row,
    int row_base,
    int valid_rows,
    int col_lo,
    int col_hi,
    int by,
    int splits,
    int tid) {
  constexpr uint16_t kNegInfBf16 = 0xFF80u;
  constexpr uint32_t kNegInfPair = 0xFF80FF80u;
  const uint4 neg_inf_u4 = make_uint4(kNegInfPair, kNegInfPair, kNegInfPair, kNegInfPair);
  const int total_cols = col_hi - col_lo;
  if (total_cols <= 0 || valid_rows <= 0) return;
  const int chunk = (((total_cols + splits - 1) / splits) + 7) & ~7;
  const int my_lo = col_lo + by * chunk;
  const int my_hi = min(col_hi, my_lo + chunk);
  if (my_lo >= my_hi) return;
  #pragma unroll 1
  for (int qi = 0; qi < valid_rows; ++qi) {
    uint16_t* row_ptr = logits + static_cast<int64_t>(row_base + qi) * logits_stride_row;
    if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) {
      const int v_lo = min(my_hi, (my_lo + 7) & ~7);
      const int v_hi = max(v_lo, my_hi & ~7);
      if (my_lo + tid < v_lo) {
        store_logit_bf16<kStreamStore>(row_ptr + my_lo + tid, kNegInfBf16);
      }
      if (v_hi + tid < my_hi) {
        store_logit_bf16<kStreamStore>(row_ptr + v_hi + tid, kNegInfBf16);
      }
      #pragma unroll 1
      for (int c = v_lo + tid * 8; c < v_hi; c += kThreads * 8) {
        if constexpr (kStreamStore) {
          st_global_cs_v4_u32(row_ptr + c, neg_inf_u4);
        } else {
          *reinterpret_cast<uint4*>(row_ptr + c) = neg_inf_u4;
        }
      }
    } else {
      #pragma unroll 1
      for (int c = my_lo + tid; c < my_hi; c += kThreads) {
        store_logit_bf16<kStreamStore>(row_ptr + c, kNegInfBf16);
      }
    }
  }
}

struct RaggedBf16IndexerArgs {
  const uint8_t* q;
  const float* weights;
  const uint8_t* k;
  const float* k_scales;
  const int32_t* starts;
  const int32_t* ends;
  uint16_t* logits;              // [M, width] raw BF16 uint16_t
  int64_t q_stride_row;
  int64_t q_stride_head;
  int64_t w_stride_row;
  int64_t k_stride_row;
  int64_t logits_stride_row;
  int32_t num_rows;
  int32_t num_keys;
  int32_t width;
  bool use_pdl;
  bool l2_stream;
};

struct Bf16RadixTopkArgs {
  const uint16_t* scores;
  const int32_t* starts;         // optional [M] (nullptr -> 0)
  const int32_t* ends;           // [M]
  const int32_t* page_table;     // optional [B_or_M, pt_stride_row] (nullptr -> logical pos)
  const int32_t* row_to_batch;   // optional [M] (nullptr -> row)
  int32_t* out_slots;            // [M, out_stride_row]
  int64_t scores_stride_row;
  int64_t pt_stride_row;
  int64_t out_stride_row;
  int32_t num_rows;
  int32_t width;
  int32_t topk;
  int32_t page_shift;            // >= 0 if page_size is power of 2, else -1
  int32_t page_mask;
  int32_t page_size;
  bool use_pdl;
};

template <bool kCleanLogits, bool kStreamStore, bool kL2Stream>
__global__ void __launch_bounds__(256, 2)
sparse_mqa_indexer_ragged_bf16_mw1_kernel(const __grid_constant__ RaggedBf16IndexerArgs args) {
  constexpr int kStages = 4;
  constexpr int kThreads = 256;
  constexpr int kBlockN = 64;
  constexpr int kNTilesPerWarp = 2;   // 16 cols/warp = 4 query rows/warp
  constexpr int kMTilesPerWarp = 4;   // all 64 keys/warp -> single-row 128B BF16x2 stores
  constexpr int kBlockQ = 32;         // 8 warps * 4 rows = 32 query rows/CTA
  constexpr int kStageBytes = kBlockN * kRowBytes;
  constexpr int kChunksPerThread = kTotalKeyChunks / kThreads;
  constexpr uint16_t kNegInfBf16 = 0xFF80u;

  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int key_splits = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_n = tid >> 5;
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
      fill_neg_inf_range_bf16<kThreads, kStreamStore>(
          args.logits, args.logits_stride_row, row_base, valid_rows, 0, args.width,
          by, key_splits, tid);
      pdl_trigger(args.use_pdl);
      return;
    }
    const int aligned_end = min(args.width, start_min + num_tiles * kBlockN);
    fill_neg_inf_range_bf16<kThreads, kStreamStore>(
        args.logits, args.logits_stride_row, row_base, valid_rows, 0, start_min,
        by, key_splits, tid);
    fill_neg_inf_range_bf16<kThreads, kStreamStore>(
        args.logits, args.logits_stride_row, row_base, valid_rows, aligned_end, args.width,
        by, key_splits, tid);
  } else {
    if (num_tiles == 0) {
      pdl_trigger(args.use_pdl);
      return;
    }
  }

  // Split cleanly on 1-tile (64-key = 128B full cache-line) boundaries, matching FP32 mw1.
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

  uint16_t* out_row_ptr[kNTilesPerWarp];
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
        cp_async_cg_16b_l2_256_full<kL2Stream>(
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
        cp_async_cg_16b_l2_256<kL2Stream>(stage_base + cp_smem_off[c], src_ptr, valid ? 16 : 0);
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
  const int col2_off = ((lane & 1) << 5) + (lane & ~1);
  const bool v2_aligned = ((start_min & 1) == 0) && ((args.logits_stride_row & 1) == 0) &&
                          ((reinterpret_cast<uintptr_t>(args.logits) & 3u) == 0u);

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
      // Emit 64 consecutive BF16s (128B = 1 exact full cache line, 4/4 32B sectors)
      // per row via single-row coalesced 32-bit STG.E.EF (`st.global.cs.u32`).
      // Eliminates 2-tile pair buffering (`has_pending` branch, loop cloning, 4 live
      // regs, extra shfl_xor(2), and 2x store-burst spikes) for linear 65K -> 103K scaling.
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

        const float ex0 = is_odd ? e_23 : e_01;
        const float ex1 = __shfl_xor_sync(0xffffffffu, is_odd ? e_01 : e_23, 1);
        const uint32_t e_bf16 = is_odd ? cvt_f32x2_to_bf16x2_u32(ex1, ex0)
                                       : cvt_f32x2_to_bf16x2_u32(ex0, ex1);

        const float ox0 = is_odd ? o_23 : o_01;
        const float ox1 = __shfl_xor_sync(0xffffffffu, is_odd ? o_01 : o_23, 1);
        const uint32_t o_bf16 = is_odd ? cvt_f32x2_to_bf16x2_u32(ox1, ox0)
                                       : cvt_f32x2_to_bf16x2_u32(ox0, ox1);

        const int qi_even = (warp_n * kNTilesPerWarp + nt) * 2;
        uint16_t* rp_even = args.logits + static_cast<int64_t>(row_base + qi_even) * args.logits_stride_row;
        store_logit_v2_bf16<kStreamStore>(rp_even + key_base + col2_off, e_bf16);
        store_logit_v2_bf16<kStreamStore>(rp_even + args.logits_stride_row + key_base + col2_off, o_bf16);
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
          uint16_t* rp = out_row_ptr[nt];
          if constexpr (kCleanLogits) {
            if (rp != nullptr && key_idx < args.width) {
              store_logit_bf16<kStreamStore>(
                  rp + key_idx,
                  (key_idx >= row_s[nt] && key_idx < row_e[nt]) ? cvt_f32_to_bf16_u16(val)
                                                                : kNegInfBf16);
            }
          } else {
            if (rp != nullptr && key_idx >= row_s[nt] && key_idx < row_e[nt]) {
              store_logit_bf16<kStreamStore>(rp + key_idx, cvt_f32_to_bf16_u16(val));
            }
          }
        }
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

// Generic H in {8, 16} BF16 ragged prefill scorer (2 M-warps x 4 N-warps = 256 threads).
template <int kHeads, bool kCleanLogits, bool kStreamStore, bool kL2Stream>
__global__ void __launch_bounds__(256, 2)
sparse_mqa_indexer_ragged_bf16_generic_kernel(const __grid_constant__ RaggedBf16IndexerArgs args) {
  static_assert(kHeads == 8 || kHeads == 16, "Generic BF16 ragged kernel supports kHeads in {8, 16}");
  constexpr int kStages = 4;
  constexpr int kThreads = 256;
  constexpr int kBlockN = 64;
  constexpr int kNTilesPerWarp = 4;
  constexpr int kMTilesPerWarp = 2;
  constexpr int kBlockQ = 128 / kHeads;
  constexpr int kRowsPerWarp = 32 / kHeads;
  constexpr int kStageBytes = kBlockN * kRowBytes;
  constexpr int kChunksPerThread = kTotalKeyChunks / kThreads;
  constexpr uint16_t kNegInfBf16 = 0xFF80u;

  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int key_splits = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int warp_m = warp_id & 1;
  const int warp_n = warp_id >> 1;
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
    const int r_in_tile = warp_m * 32 + (lane & 15);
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
  {
    if (lane < valid_rows) {
      const int32_t s = max(0, min(__ldg(args.starts + row_base + lane), args.num_keys));
      const int32_t e = max(0, min(__ldg(args.ends + row_base + lane), args.num_keys));
      if (e > s) {
        start_min = s;
        end_max = e;
      }
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      start_min = min(start_min, __shfl_xor_sync(0xffffffffu, start_min, offset));
      end_max = max(end_max, __shfl_xor_sync(0xffffffffu, end_max, offset));
    }
  }

  const int num_tiles = (end_max > start_min) ? ((end_max - start_min + kBlockN - 1) / kBlockN) : 0;
  if constexpr (kCleanLogits) {
    if (num_tiles == 0) {
      fill_neg_inf_range_bf16<kThreads, kStreamStore>(
          args.logits, args.logits_stride_row, row_base, valid_rows, 0, args.width,
          by, key_splits, tid);
      pdl_trigger(args.use_pdl);
      return;
    }
    const int aligned_end = min(args.width, start_min + num_tiles * kBlockN);
    fill_neg_inf_range_bf16<kThreads, kStreamStore>(
        args.logits, args.logits_stride_row, row_base, valid_rows, 0, start_min,
        by, key_splits, tid);
    fill_neg_inf_range_bf16<kThreads, kStreamStore>(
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
          q_reg[nt][ki][0] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off0));
          q_reg[nt][ki][1] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + off0 + 16));
        } else {
          q_reg[nt][ki][0] = 0u;
          q_reg[nt][ki][1] = 0u;
        }
      }
      const int w_col0 = col_base_warp + nt * 8 + tid_in_grp * 2;
      const int w_qi0 = w_col0 / kHeads;
      const int w_h0 = w_col0 % kHeads;
      w_even[nt] = (w_qi0 < valid_rows)
                       ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi0) * args.w_stride_row + w_h0)
                       : 0.0f;
      w_odd[nt] = (w_qi0 < valid_rows)
                      ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi0) * args.w_stride_row + (w_h0 + 1))
                      : 0.0f;
    }
  }

  uint16_t* out_row_ptr[kRowsPerWarp];
  int32_t row_s[kRowsPerWarp];
  int32_t row_e[kRowsPerWarp];
  {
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

  const uint8_t* k_base_col = args.k + cp_byte_in_row;
  auto issue_k_tile = [&](int key_base, int stage_idx) __attribute__((always_inline)) {
    const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * kStageBytes);
    if (key_base + kBlockN <= args.num_keys) {
      const uint8_t* tile_k_ptr = k_base_col + static_cast<int64_t>(key_base) * args.k_stride_row;
#pragma unroll
      for (int c = 0; c < kChunksPerThread; ++c) {
        cp_async_cg_16b_l2_256_full<kL2Stream>(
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
        cp_async_cg_16b_l2_256<kL2Stream>(stage_base + cp_smem_off[c], src_ptr, valid ? 16 : 0);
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
  const int src_lane = ((lane & 7) << 2) | ((lane >> 3) & 1);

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
      const int k_idx = key_base + warp_m * 32 + mt * 16 + (lane & 15);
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

#pragma unroll
    for (int mt = 0; mt < kMTilesPerWarp; ++mt) {
      const int key_idx = key_base + warp_m * 32 + mt * 16 + (lane & 15);
      const float sc = k_sc[mt];
      if constexpr (kHeads == 8) {
#pragma unroll
        for (int nt = 0; nt < kNTilesPerWarp; ++nt) {
          const float s0 = fmaf(fmaxf(acc[mt][nt][0], 0.0f), w_even[nt], fmaxf(acc[mt][nt][1], 0.0f) * w_odd[nt]);
          const float s1 = fmaf(fmaxf(acc[mt][nt][2], 0.0f), w_even[nt], fmaxf(acc[mt][nt][3], 0.0f) * w_odd[nt]);
          float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          sum += __shfl_xor_sync(0xffffffffu, sum, 2);
          const float val = __shfl_sync(0xffffffffu, sum, src_lane) * sc;
          if (lane < 16) {
            uint16_t* rp = out_row_ptr[nt];
            if constexpr (kCleanLogits) {
              if (rp != nullptr && key_idx < args.width) {
                store_logit_bf16<kStreamStore>(
                    rp + key_idx,
                    (key_idx >= row_s[nt] && key_idx < row_e[nt]) ? cvt_f32_to_bf16_u16(val)
                                                                  : kNegInfBf16);
              }
            } else {
              if (rp != nullptr && key_idx >= row_s[nt] && key_idx < row_e[nt]) {
                store_logit_bf16<kStreamStore>(rp + key_idx, cvt_f32_to_bf16_u16(val));
              }
            }
          }
        }
      } else {
#pragma unroll
        for (int rw = 0; rw < kRowsPerWarp; ++rw) {
          const int nt0 = rw * 2;
          const int nt1 = nt0 + 1;
          const float s0 =
              fmaf(fmaxf(acc[mt][nt0][0], 0.0f), w_even[nt0], fmaxf(acc[mt][nt0][1], 0.0f) * w_odd[nt0]) +
              fmaf(fmaxf(acc[mt][nt1][0], 0.0f), w_even[nt1], fmaxf(acc[mt][nt1][1], 0.0f) * w_odd[nt1]);
          const float s1 =
              fmaf(fmaxf(acc[mt][nt0][2], 0.0f), w_even[nt0], fmaxf(acc[mt][nt0][3], 0.0f) * w_odd[nt0]) +
              fmaf(fmaxf(acc[mt][nt1][2], 0.0f), w_even[nt1], fmaxf(acc[mt][nt1][3], 0.0f) * w_odd[nt1]);
          float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          sum += __shfl_xor_sync(0xffffffffu, sum, 2);
          const float val = __shfl_sync(0xffffffffu, sum, src_lane) * sc;
          if (lane < 16) {
            uint16_t* rp = out_row_ptr[rw];
            if constexpr (kCleanLogits) {
              if (rp != nullptr && key_idx < args.width) {
                store_logit_bf16<kStreamStore>(
                    rp + key_idx,
                    (key_idx >= row_s[rw] && key_idx < row_e[rw]) ? cvt_f32_to_bf16_u16(val)
                                                                  : kNegInfBf16);
              }
            } else {
              if (rp != nullptr && key_idx >= row_s[rw] && key_idx < row_e[rw]) {
                store_logit_bf16<kStreamStore>(rp + key_idx, cvt_f32_to_bf16_u16(val));
              }
            }
          }
        }
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

inline int bf16_indexer_default_chunk_mb(int dev) {
  // Size BF16 score slice to ~62.5% (5/8) of L2: 60 MiB on 96 MiB L2 (RTX PRO 6000),
  // 80 MiB on 128 MiB L2, floored at 32 MiB, leaving L2 headroom for the ~13.7 MiB
  // FP8 K-table so PDL-chained Kernel 5B consumes scores straight from L2.
  const int64_t l2_bytes = static_cast<int64_t>(get_l2_cache_bytes(dev));
  const int mb = static_cast<int>(((l2_bytes * 5) / 8) >> 20);
  return std::max(32, mb);
}

inline int bf16_indexer_chunk_mb(int dev) {
  const char* env = std::getenv("QUASAR_BF16_INDEXER_CHUNK_MB");
  if (!env || env[0] == '\0') return bf16_indexer_default_chunk_mb(dev);
  return std::atoi(env);
}

template <int kHeads, bool kCleanLogits>
void dispatch_ragged_bf16_impl(
    const RaggedBf16IndexerArgs& args, int sm_count, int dev, cudaStream_t stream) {
  constexpr int kStages = 4;
  constexpr size_t kSmemBytes = static_cast<size_t>(kStages) * 64 * kRowBytes;  // 32 KiB
  const int num_k_tiles = std::max(1, (args.num_keys + 63) / 64);
  const int64_t out_bytes =
      static_cast<int64_t>(args.num_rows) * static_cast<int64_t>(args.width) * static_cast<int64_t>(sizeof(uint16_t));
  // Stream scores with L2::evict_first once output exceeds (chunk_mb + 8 MiB) so K
  // stays L2-resident on oversized slices; keep L2-resident Q-chunks (e.g. <= 68 MiB
  // on 96 MiB L2 / <= 88 MiB on 128 MiB L2) cached in L2 for PDL-chained Kernel 5B.
  const int chunk_mb = bf16_indexer_chunk_mb(dev);
  const int stream_thresh_mb =
      ((chunk_mb > 0) ? chunk_mb : bf16_indexer_default_chunk_mb(dev)) + 8;
  const bool stream_store = out_bytes > (static_cast<int64_t>(stream_thresh_mb) << 20);

  if constexpr (kHeads == 4) {
    const int grid_x = (args.num_rows + 31) / 32;
    const int resident_ctas = 2 * sm_count;
    // Match FP32 mw1's wave-balanced 4-wave split (grid_y = 11 @ Q=4096 on 188 SMs)
    // to maximize K-tile amortization & avoid excess CTA/L2 contention at 103K.
    int grid_y = std::max(1, (4 * resident_ctas) / grid_x);
    const int max_splits_for_work = std::max(1, num_k_tiles / (num_k_tiles >= 128 ? 8 : 4));
    grid_y = std::min(grid_y, max_splits_for_work);
    grid_y = std::min(grid_y, num_k_tiles);
    grid_y = std::min(grid_y, 512);
    auto launch_mw1 = [&](auto ss_tag, auto l2_tag) {
      constexpr bool kSS = decltype(ss_tag)::value;
      constexpr bool kL2S = decltype(l2_tag)::value;
      launch_with_pdl(
          stream,
          dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
          dim3(256u, 1u, 1u),
          kSmemBytes,
          args.use_pdl,
          sparse_mqa_indexer_ragged_bf16_mw1_kernel<kCleanLogits, kSS, kL2S>,
          args);
    };
    if (stream_store) {
      if (args.l2_stream) launch_mw1(std::true_type{}, std::true_type{});
      else launch_mw1(std::true_type{}, std::false_type{});
    } else {
      if (args.l2_stream) launch_mw1(std::false_type{}, std::true_type{});
      else launch_mw1(std::false_type{}, std::false_type{});
    }
  } else {
    constexpr int kBlockQ = 128 / kHeads;
    const int grid_x = (args.num_rows + kBlockQ - 1) / kBlockQ;
    const int resident_ctas = 2 * sm_count;
    int grid_y = std::max(1, (4 * resident_ctas) / grid_x);
    const int max_splits_for_work = std::max(1, num_k_tiles / (num_k_tiles >= 128 ? 8 : 4));
    grid_y = std::min(grid_y, max_splits_for_work);
    grid_y = std::min(grid_y, num_k_tiles);
    grid_y = std::min(grid_y, 512);
    auto launch_gen = [&](auto ss_tag, auto l2_tag) {
      constexpr bool kSS = decltype(ss_tag)::value;
      constexpr bool kL2S = decltype(l2_tag)::value;
      launch_with_pdl(
          stream,
          dim3(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u),
          dim3(256u, 1u, 1u),
          kSmemBytes,
          args.use_pdl,
          sparse_mqa_indexer_ragged_bf16_generic_kernel<kHeads, kCleanLogits, kSS, kL2S>,
          args);
    };
    if (stream_store) {
      if (args.l2_stream) launch_gen(std::true_type{}, std::true_type{});
      else launch_gen(std::true_type{}, std::false_type{});
    } else {
      if (args.l2_stream) launch_gen(std::false_type{}, std::true_type{});
      else launch_gen(std::false_type{}, std::false_type{});
    }
  }
}

__device__ __forceinline__ int32_t bf16_topk_map_slot(
    int32_t logical_pos,
    const int32_t* __restrict__ pt_row,
    int32_t page_shift,
    int32_t page_mask,
    int32_t page_size) {
  if (pt_row == nullptr) return logical_pos;
  if (page_shift >= 0) {
    const int32_t pg = __ldg(pt_row + (logical_pos >> page_shift));
    return (pg << page_shift) | (logical_pos & page_mask);
  }
  const int32_t pg = __ldg(pt_row + (logical_pos / page_size));
  return pg * page_size + (logical_pos % page_size);
}

// 512-thread 11+5-Bit Radix Top-K over BF16 scores with inline `page_table` gather.
// ~36.2 KiB static SMEM -> hardware-guaranteed 2 CTAs/SM = 32 warps/SM on SM120
// (376 active CTAs x 202 KiB = 76 MiB @ 103K -> 100% L2-resident Pass 2!).
__global__ void __launch_bounds__(512, 2)
sparse_mqa_bf16_radix_topk_slots_kernel(const __grid_constant__ Bf16RadixTopkArgs args) {
  constexpr int kThreads = 512;
  constexpr int kWarps = 16;
  constexpr int kHistCopies = 4;
  constexpr int kHiBins = 2048;    // 11-bit MSB: sign + 8 exp + top 2 mantissa
  constexpr int kLoBins = 32;      // 5-bit LSB: bottom 5 mantissa
  constexpr int kCandCap = 9216;   // 36 KiB union with 32 KiB 4x2048 histogram

  __shared__ __align__(16) union {
    uint32_t hist[kHistCopies][kHiBins];  // 32,768 B (Pass 1)
    uint32_t cand[kCandCap];              // 36,864 B (Pass 2 -> Pass 3)
  } s_buf;
  __shared__ uint32_t s_hist_lo[kLoBins];
  __shared__ uint32_t s_wsum[kWarps];
  __shared__ uint32_t s_pivot;
  __shared__ uint32_t s_gt_cnt;
  __shared__ uint32_t s_pivot_cnt;
  __shared__ int32_t s_out_cnt;
  __shared__ int32_t s_cand_cnt;
  __shared__ int32_t s_tie_taken;

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait(args.use_pdl);

  if (row >= args.num_rows) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const int32_t start = (args.starts != nullptr)
                            ? max(0, min(__ldg(args.starts + row), args.width))
                            : 0;
  const int32_t end = max(start, min(__ldg(args.ends + row), args.width));
  const int32_t valid_len = end - start;
  const int32_t topk = args.topk;

  int32_t* out_row = args.out_slots + static_cast<int64_t>(row) * args.out_stride_row;
  const int32_t* pt_row = nullptr;
  if (args.page_table != nullptr) {
    const int32_t req_id = (args.row_to_batch != nullptr) ? __ldg(args.row_to_batch + row) : row;
    pt_row = args.page_table + static_cast<int64_t>(req_id) * args.pt_stride_row;
  }

  // Fast path: K_valid <= topk -> zero score reads, emit all valid slots + -1 pad.
  if (valid_len <= topk) {
    for (int i = tid; i < topk; i += kThreads) {
      out_row[i] = (i < valid_len)
                       ? bf16_topk_map_slot(i, pt_row, args.page_shift, args.page_mask, args.page_size)
                       : -1;
    }
    pdl_trigger(args.use_pdl);
    return;
  }

  const uint16_t* row_scores = args.scores + static_cast<int64_t>(row) * args.scores_stride_row;
  const bool row_16b_aligned = ((reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u);
  const int32_t vec_lo = row_16b_aligned ? min(end, (start + 7) & ~7) : end;
  const int32_t vec_hi = row_16b_aligned ? max(vec_lo, end & ~7) : end;
  const int32_t head_cnt = vec_lo - start;
  const int32_t tail_cnt = end - vec_hi;

  // ---------------- Pass 1: 11-Bit MSB Histogram (hi11 = key >> 5) ----------------
  // Zero 32 KiB 4-way histogram in 4 x STS.128 per thread.
  uint4* hist_u4 = reinterpret_cast<uint4*>(s_buf.hist);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    hist_u4[tid + i * kThreads] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  uint32_t* my_hist = s_buf.hist[warp & 3];
  auto hist_u32 = [&](uint32_t pair) __attribute__((always_inline)) {
    const uint32_t b0 = bf16_to_sortable_u32(pair & 0xFFFFu) >> 5;
    const uint32_t b1 = bf16_to_sortable_u32(pair >> 16) >> 5;
    atomicAdd(my_hist + b0, 1u);
    atomicAdd(my_hist + b1, 1u);
  };
  auto hist_u4_pack = [&](uint4 pack) __attribute__((always_inline)) {
    hist_u32(pack.x);
    hist_u32(pack.y);
    hist_u32(pack.z);
    hist_u32(pack.w);
  };

  if (row_16b_aligned) {
    if (tid < head_cnt) {
      const uint32_t b = bf16_to_sortable_u32(__ldg(row_scores + start + tid)) >> 5;
      atomicAdd(s_buf.hist[0] + b, 1u);
    }
    if (tid < tail_cnt) {
      const uint32_t b = bf16_to_sortable_u32(__ldg(row_scores + vec_hi + tid)) >> 5;
      atomicAdd(s_buf.hist[1] + b, 1u);
    }
    constexpr int32_t kStep1 = kThreads * 8;
    constexpr int32_t kStep2 = kThreads * 16;
    int32_t base = vec_lo;
    // 2x-unrolled branchless LDG.E.128 (L2::256B cached so Pass 2 hits L2!).
    for (; base + kStep2 <= vec_hi; base += kStep2) {
      const uint4 p0 = ld_global_nc_l1na_l2_256_u4<false>(row_scores + base + tid * 8);
      const uint4 p1 = ld_global_nc_l1na_l2_256_u4<false>(row_scores + base + kStep1 + tid * 8);
      hist_u4_pack(p0);
      hist_u4_pack(p1);
    }
    for (; base < vec_hi; base += kStep1) {
      const int32_t col0 = base + tid * 8;
      if (col0 < vec_hi) {
        const uint4 p0 = ld_global_nc_l1na_l2_256_u4<false>(row_scores + col0);
        hist_u4_pack(p0);
      }
    }
  } else {
    for (int32_t col = start + tid; col < end; col += kThreads) {
      const uint32_t b = bf16_to_sortable_u32(__ldg(row_scores + col)) >> 5;
      atomicAdd(my_hist + b, 1u);
    }
  }
  __syncthreads();

  // ---------------- Reduce 4x2048 Histogram & Find Unique 11-Bit Pivot ----------------
  // Each thread owns 4 consecutive descending bins: b0, b0-1, b0-2, b0-3.
  const int b0 = (kHiBins - 1) - (tid * 4);
  const uint32_t c0 = s_buf.hist[0][b0]     + s_buf.hist[1][b0]     + s_buf.hist[2][b0]     + s_buf.hist[3][b0];
  const uint32_t c1 = s_buf.hist[0][b0 - 1] + s_buf.hist[1][b0 - 1] + s_buf.hist[2][b0 - 1] + s_buf.hist[3][b0 - 1];
  const uint32_t c2 = s_buf.hist[0][b0 - 2] + s_buf.hist[1][b0 - 2] + s_buf.hist[2][b0 - 2] + s_buf.hist[3][b0 - 2];
  const uint32_t c3 = s_buf.hist[0][b0 - 3] + s_buf.hist[1][b0 - 3] + s_buf.hist[2][b0 - 3] + s_buf.hist[3][b0 - 3];
  const uint32_t t_sum = c0 + c1 + c2 + c3;

  uint32_t w_scan = t_sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, w_scan, d);
    if (lane >= d) w_scan += v;
  }
  if (lane == 31) {
    s_wsum[warp] = w_scan;
  }
  __syncthreads();

  if (warp == 0) {
    uint32_t ws = (lane < kWarps) ? s_wsum[lane] : 0u;
#pragma unroll
    for (int d = 1; d < kWarps; d <<= 1) {
      const uint32_t v = __shfl_up_sync(0xffffffffu, ws, d);
      if (lane >= d) ws += v;
    }
    if (lane < kWarps) s_wsum[lane] = ws;
  }
  __syncthreads();

  const uint32_t target = static_cast<uint32_t>(topk);
  const uint32_t excl_t = ((warp > 0) ? s_wsum[warp - 1] : 0u) + (w_scan - t_sum);
  const uint32_t incl_t = excl_t + t_sum;
  if (excl_t < target && incl_t >= target) {
    uint32_t acc = excl_t;
    if (acc + c0 >= target) {
      s_pivot = static_cast<uint32_t>(b0);
      s_gt_cnt = acc;
      s_pivot_cnt = c0;
    } else if (acc + c0 + c1 >= target) {
      s_pivot = static_cast<uint32_t>(b0 - 1);
      s_gt_cnt = acc + c0;
      s_pivot_cnt = c1;
    } else if (acc + c0 + c1 + c2 >= target) {
      s_pivot = static_cast<uint32_t>(b0 - 2);
      s_gt_cnt = acc + c0 + c1;
      s_pivot_cnt = c2;
    } else {
      s_pivot = static_cast<uint32_t>(b0 - 3);
      s_gt_cnt = acc + c0 + c1 + c2;
      s_pivot_cnt = c3;
    }
  }
  if (tid < kLoBins) {
    s_hist_lo[tid] = 0u;
  }
  if (tid == 0) {
    s_out_cnt = 0;
    s_cand_cnt = 0;
    s_tie_taken = 0;
  }
  __syncthreads();

  const uint32_t pivot_hi = s_pivot;
  const uint32_t gt_hi = s_gt_cnt;
  const uint32_t rem_k = target - gt_hi;
  const uint32_t pivot_hi_cnt = s_pivot_cnt;
  const bool exact_hi = (rem_k == pivot_hi_cnt);
  const bool collect_cands =
      (!exact_hi) && (pivot_hi_cnt <= static_cast<uint32_t>(kCandCap)) && (valid_len < (1 << 27));
  const uint32_t thresh_ge = pivot_hi << 5;
  const uint32_t thresh_gt = exact_hi ? thresh_ge : ((pivot_hi + 1u) << 5);

  // ---------------- Pass 2: L2-Hot Evict-First Scan + Fast-Reject ----------------
  // ~97% of elements fail (key >= thresh_ge) with 0 atomics, 0 shuffles, 0 SMEM writes.
  auto emit_pass2_hit = [&](int32_t col, uint32_t key) __attribute__((always_inline)) {
    if (key >= thresh_gt) {
      const int32_t p = atomicAdd(&s_out_cnt, 1);
      out_row[p] = bf16_topk_map_slot(col - start, pt_row, args.page_shift, args.page_mask, args.page_size);
    } else {
      const uint32_t lo5 = key & 31u;
      atomicAdd(s_hist_lo + lo5, 1u);
      if (collect_cands) {
        const int32_t c = atomicAdd(&s_cand_cnt, 1);
        s_buf.cand[c] = (lo5 << 27) | static_cast<uint32_t>(col - start);
      }
    }
  };

  auto pass2_u32 = [&](int32_t col, uint32_t pair) __attribute__((always_inline)) {
    const uint32_t k0 = bf16_to_sortable_u32(pair & 0xFFFFu);
    const uint32_t k1 = bf16_to_sortable_u32(pair >> 16);
    if (k0 >= thresh_ge) emit_pass2_hit(col, k0);
    if (k1 >= thresh_ge) emit_pass2_hit(col + 1, k1);
  };

  auto pass2_u4 = [&](int32_t col0, uint4 pack) __attribute__((always_inline)) {
    pass2_u32(col0 + 0, pack.x);
    pass2_u32(col0 + 2, pack.y);
    pass2_u32(col0 + 4, pack.z);
    pass2_u32(col0 + 6, pack.w);
  };

  if (row_16b_aligned) {
    if (tid < head_cnt) {
      const uint32_t k = bf16_to_sortable_u32(__ldg(row_scores + start + tid));
      if (k >= thresh_ge) emit_pass2_hit(start + tid, k);
    }
    if (tid < tail_cnt) {
      const uint32_t k = bf16_to_sortable_u32(__ldg(row_scores + vec_hi + tid));
      if (k >= thresh_ge) emit_pass2_hit(vec_hi + tid, k);
    }
    constexpr int32_t kStep1 = kThreads * 8;
    constexpr int32_t kStep2 = kThreads * 16;
    int32_t base = vec_lo;
    // Evict-first L2 reads in Pass 2 so finished rows free L2 immediately for next CTA wave.
    for (; base + kStep2 <= vec_hi; base += kStep2) {
      const int32_t c0_idx = base + tid * 8;
      const int32_t c1_idx = c0_idx + kStep1;
      const uint4 p0 = ld_global_nc_l1na_l2_256_u4<true>(row_scores + c0_idx);
      const uint4 p1 = ld_global_nc_l1na_l2_256_u4<true>(row_scores + c1_idx);
      pass2_u4(c0_idx, p0);
      pass2_u4(c1_idx, p1);
    }
    for (; base < vec_hi; base += kStep1) {
      const int32_t c0_idx = base + tid * 8;
      if (c0_idx < vec_hi) {
        const uint4 p0 = ld_global_nc_l1na_l2_256_u4<true>(row_scores + c0_idx);
        pass2_u4(c0_idx, p0);
      }
    }
  } else {
    for (int32_t col = start + tid; col < end; col += kThreads) {
      const uint32_t k = bf16_to_sortable_u32(__ldg(row_scores + col));
      if (k >= thresh_ge) emit_pass2_hit(col, k);
    }
  }
  __syncthreads();

  if (exact_hi) {
    pdl_trigger(args.use_pdl);
    return;
  }

  // ---------------- Single-Warp 32-Bin lo5 Pivot Search ----------------
  if (tid < kLoBins) {
    const int rev_bin = (kLoBins - 1) - tid;
    const uint32_t val = s_hist_lo[rev_bin];
    uint32_t lo_scan = val;
#pragma unroll
    for (int d = 1; d < kLoBins; d <<= 1) {
      const uint32_t v = __shfl_up_sync(0xffffffffu, lo_scan, d);
      if (tid >= d) lo_scan += v;
    }
    const uint32_t excl_gt = lo_scan - val;
    if (excl_gt < rem_k && lo_scan >= rem_k) {
      s_pivot = static_cast<uint32_t>(rev_bin);
      s_gt_cnt = excl_gt;
    }
  }
  __syncthreads();

  const uint32_t pivot_lo = s_pivot;
  const int32_t rem_k2 = static_cast<int32_t>(rem_k - s_gt_cnt);

  auto emit_lo_hit = [&](int32_t lpos, uint32_t lo5) __attribute__((always_inline)) {
    if (lo5 > pivot_lo) {
      const int32_t p = atomicAdd(&s_out_cnt, 1);
      out_row[p] = bf16_topk_map_slot(lpos, pt_row, args.page_shift, args.page_mask, args.page_size);
    } else if (lo5 == pivot_lo) {
      if (atomicAdd(&s_tie_taken, 1) < rem_k2) {
        const int32_t p = atomicAdd(&s_out_cnt, 1);
        out_row[p] = bf16_topk_map_slot(lpos, pt_row, args.page_shift, args.page_mask, args.page_size);
      }
    }
  };

  if (collect_cands) {
    // Fast path (99.999% of rows): compact SMEM candidate scan -> strictly 2 global passes!
    const int32_t cand_n = s_cand_cnt;
    for (int32_t idx = tid; idx < cand_n; idx += kThreads) {
      const uint32_t packed = s_buf.cand[idx];
      const uint32_t lo5 = packed >> 27;
      const int32_t lpos = static_cast<int32_t>(packed & 0x07FFFFFFu);
      emit_lo_hit(lpos, lo5);
    }
  } else {
    // Ultra-rare heavy-tie fallback (>9216 ties in one 11-bit bin): vectorized 3rd pass.
    auto pass3_u32 = [&](int32_t col, uint32_t pair) __attribute__((always_inline)) {
      const uint32_t k0 = bf16_to_sortable_u32(pair & 0xFFFFu);
      const uint32_t k1 = bf16_to_sortable_u32(pair >> 16);
      if ((k0 >> 5) == pivot_hi) emit_lo_hit(col - start, k0 & 31u);
      if ((k1 >> 5) == pivot_hi) emit_lo_hit((col + 1) - start, k1 & 31u);
    };
    if (row_16b_aligned) {
      if (tid < head_cnt) {
        const uint32_t k = bf16_to_sortable_u32(__ldg(row_scores + start + tid));
        if ((k >> 5) == pivot_hi) emit_lo_hit(tid, k & 31u);
      }
      if (tid < tail_cnt) {
        const uint32_t k = bf16_to_sortable_u32(__ldg(row_scores + vec_hi + tid));
        if ((k >> 5) == pivot_hi) emit_lo_hit((vec_hi + tid) - start, k & 31u);
      }
      for (int32_t base = vec_lo; base < vec_hi; base += kThreads * 8) {
        const int32_t col0 = base + tid * 8;
        if (col0 < vec_hi) {
          const uint4 pack = ld_global_nc_l1na_l2_256_u4<true>(row_scores + col0);
          pass3_u32(col0 + 0, pack.x);
          pass3_u32(col0 + 2, pack.y);
          pass3_u32(col0 + 4, pack.z);
          pass3_u32(col0 + 6, pack.w);
        }
      }
    } else {
      for (int32_t col = start + tid; col < end; col += kThreads) {
        const uint32_t k = bf16_to_sortable_u32(__ldg(row_scores + col));
        if ((k >> 5) == pivot_hi) emit_lo_hit(col - start, k & 31u);
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

// Coarse bucket sizing for the BF16 score scratch buffer so allocations align cleanly
// with L2-resident score slices (60 MiB on 96 MiB L2 / 80 MiB on 128 MiB L2) without
// over-allocating.
inline int64_t bf16_scratch_bucket_bytes(int64_t need_bytes, int64_t cap_bytes) {
  int64_t rounded = need_bytes;
  if (need_bytes > (128LL << 20)) {
    constexpr int64_t kGran = 256LL << 20;
    rounded = ((need_bytes + kGran - 1) / kGran) * kGran;
  } else if (need_bytes > (16LL << 20)) {
    constexpr int64_t kGran = 16LL << 20;
    rounded = ((need_bytes + kGran - 1) / kGran) * kGran;
  } else if (need_bytes > (4LL << 20)) {
    constexpr int64_t kGran = 4LL << 20;
    rounded = ((need_bytes + kGran - 1) / kGran) * kGran;
  }
  if (cap_bytes > 0) {
    rounded = std::min(rounded, std::max(need_bytes, cap_bytes));
  }
  return rounded;
}

inline bool bf16_scratch_cache_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("QUASAR_BF16_INDEXER_SCRATCH_CACHE");
    if (!env || env[0] == '\0') return true;
    return env[0] != '0';
  }();
  return enabled;
}

struct Bf16IndexerScratchCache {
  at::Tensor buf;
  int64_t bytes = 0;
  cudaStream_t last_stream = nullptr;
};

// 256 MiB cap covers L2-resident BF16 score slices (60-80 MiB default) and larger
// QUASAR_BF16_INDEXER_CHUNK_MB overrides with zero unbounded VRAM growth.
constexpr int64_t kMaxBf16CachedScratchBytes = 256LL << 20;

inline at::Tensor acquire_bf16_indexer_scratch(
    const c10::Device& device,
    int64_t need_bytes,
    int64_t cap_bytes,
    cudaStream_t stream) {
  const int64_t aligned_need = (need_bytes + 255) & ~int64_t(255);
  const int64_t bucket_bytes = bf16_scratch_bucket_bytes(aligned_need, cap_bytes);
  const int64_t alloc_bytes = (bucket_bytes + 255) & ~int64_t(255);
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(device);
  const int dev = device.index();
  if (!bf16_scratch_cache_enabled() || dev < 0 || dev >= kMaxDevices ||
      aligned_need > kMaxBf16CachedScratchBytes) {
    return torch::empty({alloc_bytes}, opts_u8);
  }

  static std::mutex mu;
  // Heap-allocated array intentionally never destroyed at process exit to avoid
  // static at::Tensor destructor ordering races after CUDA driver teardown.
  static Bf16IndexerScratchCache* caches = new Bf16IndexerScratchCache[kMaxDevices]();

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);

  std::lock_guard<std::mutex> lock(mu);
  Bf16IndexerScratchCache& cache = caches[dev];
  if (cache.buf.defined() && cache.bytes >= aligned_need) {
    cache.last_stream = stream;
    return cache.buf;
  }
  if (capturing) {
    // Bypass cache growth during CUDA graph capture; allocate a single transient block.
    return torch::empty({alloc_bytes}, opts_u8);
  }
  if (cache.buf.defined() && cache.last_stream != nullptr && cache.last_stream != stream) {
    // Rare grow-with-stream-change path: ensure prior stream finished before dropping old buf.
    cudaStreamSynchronize(cache.last_stream);
  }
  const int64_t grow_bytes =
      std::min(kMaxBf16CachedScratchBytes, std::max(aligned_need, alloc_bytes));
  cache.buf = torch::empty({grow_bytes}, opts_u8);
  cache.bytes = grow_bytes;
  cache.last_stream = stream;
  return cache.buf;
}

}  // namespace
}  // namespace sparse_mqa_indexer_sm120

at::Tensor sparse_mqa_indexer_ragged_bf16_sm120(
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
              "sparse_mqa_indexer_ragged_bf16_sm120 supports num_heads in {4, 8, 16}, got ", eff_heads);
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
  int64_t width = (K + 127) & ~127LL;
  if (out_opt.has_value() && out_opt->defined()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kBFloat16 &&
                    out.size(0) == M && out.size(1) >= K && out.stride(1) == 1,
                "out must be CUDA bfloat16 [M, >=K] with stride(1)==1");
    width = out.size(1);
  } else {
    out = torch::empty({M, width}, weights.options().dtype(torch::kBFloat16));
  }
  if (M == 0 || K == 0) {
    if (clean_logits && M > 0 && width > 0) {
      out.fill_(-INFINITY);
    }
    return out;
  }

  RaggedBf16IndexerArgs args;
  args.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  args.weights = weights.data_ptr<float>();
  args.k = reinterpret_cast<const uint8_t*>(k.data_ptr());
  args.k_scales = ks_1d.data_ptr<float>();
  args.starts = starts.data_ptr<int32_t>();
  args.ends = ends.data_ptr<int32_t>();
  args.logits = reinterpret_cast<uint16_t*>(out.data_ptr());
  args.q_stride_row = q.stride(0);
  args.q_stride_head = q.stride(1);
  args.w_stride_row = weights.stride(0);
  args.k_stride_row = k.stride(0);
  args.logits_stride_row = out.stride(0);
  args.num_rows = static_cast<int32_t>(M);
  args.num_keys = static_cast<int32_t>(K);
  args.width = static_cast<int32_t>(width);
  args.use_pdl = pdl;

  const int64_t k_bytes = K * k.stride(0);
  const int64_t q_blocks = (M + (128 / eff_heads) - 1) / (128 / eff_heads);
  args.l2_stream = sm120_l2_stream_enabled() && (k_bytes > (48LL << 20) || q_blocks <= 16);

  const int dev = q.get_device();
  const int sm_count = get_sm_count(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  ScopedL2PersistWindow l2_win(
      stream,
      dev,
      k.data_ptr(),
      static_cast<size_t>(k_bytes),
      sm120_l2_persist_enabled() && !args.l2_stream);

  auto launch_clean = [&](auto h_tag) {
    constexpr int H = decltype(h_tag)::value;
    if (clean_logits) {
      dispatch_ragged_bf16_impl<H, true>(args, sm_count, dev, stream);
    } else {
      dispatch_ragged_bf16_impl<H, false>(args, sm_count, dev, stream);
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

at::Tensor sparse_mqa_bf16_radix_topk_slots_sm120(
    const at::Tensor& scores,
    const c10::optional<at::Tensor>& starts_opt,
    const at::Tensor& ends,
    const c10::optional<at::Tensor>& page_table_opt,
    const c10::optional<at::Tensor>& row_to_batch_opt,
    int64_t topk,
    int64_t page_size,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl) {
  using namespace sparse_mqa_indexer_sm120;

  TORCH_CHECK(scores.is_cuda() && scores.dim() == 2 && scores.scalar_type() == at::kBFloat16 &&
                  scores.stride(1) == 1,
              "scores must be CUDA bfloat16 [M, width] with stride(1)==1");
  TORCH_CHECK(topk > 0 && topk <= kFusedTopkMax,
              "sparse_mqa_bf16_radix_topk_slots_sm120 requires 0 < topk <= 2048, got ", topk);
  TORCH_CHECK(page_size > 0, "page_size must be positive");

  const int64_t M = scores.size(0);
  const int64_t width = scores.size(1);

  const int32_t* starts_ptr = nullptr;
  if (starts_opt.has_value() && starts_opt->defined()) {
    const auto& s = *starts_opt;
    TORCH_CHECK(s.is_cuda() && s.dim() == 1 && s.scalar_type() == at::kInt &&
                    s.size(0) == M && s.is_contiguous(),
                "starts must be contiguous CUDA int32 [M]");
    starts_ptr = s.data_ptr<int32_t>();
  }
  TORCH_CHECK(ends.is_cuda() && ends.dim() == 1 && ends.scalar_type() == at::kInt &&
                  ends.size(0) == M && ends.is_contiguous(),
              "ends must be contiguous CUDA int32 [M]");

  const int32_t* pt_ptr = nullptr;
  int64_t pt_stride = 0;
  if (page_table_opt.has_value() && page_table_opt->defined()) {
    const auto& pt = *page_table_opt;
    TORCH_CHECK(pt.is_cuda() && pt.dim() == 2 && pt.scalar_type() == at::kInt && pt.stride(1) == 1,
                "page_table must be CUDA int32 [B, max_pages] with stride(1)==1");
    pt_ptr = pt.data_ptr<int32_t>();
    pt_stride = pt.stride(0);
  }
  const int32_t* r2b_ptr = nullptr;
  if (row_to_batch_opt.has_value() && row_to_batch_opt->defined()) {
    const auto& r2b = *row_to_batch_opt;
    TORCH_CHECK(r2b.is_cuda() && r2b.dim() == 1 && r2b.scalar_type() == at::kInt &&
                    r2b.size(0) == M && r2b.is_contiguous(),
                "row_to_batch must be contiguous CUDA int32 [M]");
    r2b_ptr = r2b.data_ptr<int32_t>();
  }

  c10::cuda::CUDAGuard guard(scores.device());
  at::Tensor out;
  if (out_opt.has_value() && out_opt->defined()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kInt &&
                    out.size(0) == M && out.size(1) == topk && out.stride(1) == 1,
                "out must be CUDA int32 [M, topk] with stride(1)==1");
  } else {
    out = torch::empty({M, topk}, ends.options().dtype(torch::kInt32));
  }
  if (M == 0) return out;
  if (width == 0) {
    out.fill_(-1);
    return out;
  }

  int32_t ps = static_cast<int32_t>(page_size);
  int32_t pshift = -1;
  int32_t pmask = 0;
  if ((ps & (ps - 1)) == 0) {
    pshift = 0;
    while ((1 << pshift) < ps) ++pshift;
    pmask = ps - 1;
  }

  Bf16RadixTopkArgs args;
  args.scores = reinterpret_cast<const uint16_t*>(scores.data_ptr());
  args.starts = starts_ptr;
  args.ends = ends.data_ptr<int32_t>();
  args.page_table = pt_ptr;
  args.row_to_batch = r2b_ptr;
  args.out_slots = out.data_ptr<int32_t>();
  args.scores_stride_row = scores.stride(0);
  args.pt_stride_row = pt_stride;
  args.out_stride_row = out.stride(0);
  args.num_rows = static_cast<int32_t>(M);
  args.width = static_cast<int32_t>(width);
  args.topk = static_cast<int32_t>(topk);
  args.page_shift = pshift;
  args.page_mask = pmask;
  args.page_size = ps;
  args.use_pdl = pdl;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(M), 1u, 1u),
      dim3(512u, 1u, 1u),
      0,
      pdl,
      sparse_mqa_bf16_radix_topk_slots_kernel,
      args);
  return out;
}

at::Tensor sparse_mqa_indexer_ragged_bf16_topk_slots_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k,
    const at::Tensor& k_scales,
    const at::Tensor& starts,
    const at::Tensor& ends,
    const c10::optional<at::Tensor>& page_table_opt,
    const c10::optional<at::Tensor>& row_to_batch_opt,
    int64_t topk,
    int64_t num_heads,
    int64_t page_size,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl) {
  using namespace sparse_mqa_indexer_sm120;

  TORCH_CHECK(q.is_cuda() && q.dim() == 3, "q must be CUDA [M, H, 128]");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn || q.scalar_type() == at::kByte,
              "q must be float8_e4m3fn (or raw uint8 view)");
  TORCH_CHECK(q.size(2) == kHeadDim && q.stride(2) == 1,
              "q must have head_dim=128 with contiguous last dim");
  TORCH_CHECK(topk > 0 && topk <= kFusedTopkMax,
              "sparse_mqa_indexer_ragged_bf16_topk_slots_sm120 requires 0 < topk <= 2048, got ", topk);
  TORCH_CHECK(page_size > 0, "page_size must be positive");

  const int64_t M = q.size(0);
  const int64_t eff_heads = (num_heads > 0) ? num_heads : q.size(1);
  TORCH_CHECK(eff_heads == 4 || eff_heads == 8 || eff_heads == 16,
              "sparse_mqa_indexer_ragged_bf16_topk_slots_sm120 supports num_heads in {4, 8, 16}, got ", eff_heads);
  TORCH_CHECK(q.size(1) >= eff_heads, "q.size(1) < num_heads");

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
              "k must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 3u) == 0u, "q must be 4-byte aligned");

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

  const int32_t* pt_ptr = nullptr;
  int64_t pt_stride = 0;
  if (page_table_opt.has_value() && page_table_opt->defined()) {
    const auto& pt = *page_table_opt;
    TORCH_CHECK(pt.is_cuda() && pt.dim() == 2 && pt.scalar_type() == at::kInt && pt.stride(1) == 1,
                "page_table must be CUDA int32 [B, max_pages] with stride(1)==1");
    pt_ptr = pt.data_ptr<int32_t>();
    pt_stride = pt.stride(0);
  }
  const int32_t* r2b_ptr = nullptr;
  if (row_to_batch_opt.has_value() && row_to_batch_opt->defined()) {
    const auto& r2b = *row_to_batch_opt;
    TORCH_CHECK(r2b.is_cuda() && r2b.dim() == 1 && r2b.scalar_type() == at::kInt &&
                    r2b.size(0) == M && r2b.is_contiguous(),
                "row_to_batch must be contiguous CUDA int32 [M]");
    r2b_ptr = r2b.data_ptr<int32_t>();
  }

  c10::cuda::CUDAGuard guard(q.device());
  at::Tensor out;
  if (out_opt.has_value() && out_opt->defined()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kInt &&
                    out.size(0) == M && out.size(1) == topk && out.stride(1) == 1,
                "out must be CUDA int32 [M, topk] with stride(1)==1");
  } else {
    out = torch::empty({M, topk}, starts.options().dtype(torch::kInt32));
  }
  if (M == 0) return out;
  if (K == 0) {
    out.fill_(-1);
    return out;
  }

  const int dev = q.get_device();
  const int64_t aligned_width = (K + 127) & ~127LL;
  const int64_t row_bytes = aligned_width * static_cast<int64_t>(sizeof(uint16_t));
  const int chunk_mb = bf16_indexer_chunk_mb(dev);
  const int64_t target_bytes = (chunk_mb > 0) ? (static_cast<int64_t>(chunk_mb) << 20) : 0;
  int64_t chunk_q = M;
  if (target_bytes > 0 && M * row_bytes > target_bytes) {
    int64_t raw_q = std::max<int64_t>(32, target_bytes / std::max<int64_t>(1, row_bytes));
    chunk_q = std::min<int64_t>(M, std::max<int64_t>(32, (raw_q / 32) * 32));
  }

  const int64_t need_bytes = chunk_q * row_bytes;
  const int sm_count = get_sm_count(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
  at::Tensor bf16_raw =
      acquire_bf16_indexer_scratch(q.device(), need_bytes, target_bytes, stream);

  int32_t ps = static_cast<int32_t>(page_size);
  int32_t pshift = -1;
  int32_t pmask = 0;
  if ((ps & (ps - 1)) == 0) {
    pshift = 0;
    while ((1 << pshift) < ps) ++pshift;
    pmask = ps - 1;
  }

  const int64_t k_bytes = K * k.stride(0);
  const int64_t total_q_blocks = (M + (128 / eff_heads) - 1) / (128 / eff_heads);
  const bool k_l2_stream =
      sm120_l2_stream_enabled() && (k_bytes > (48LL << 20) || total_q_blocks <= 16);
  const auto* q_base = reinterpret_cast<const uint8_t*>(q.data_ptr());
  const float* w_base = weights.data_ptr<float>();
  const int32_t* s_base = starts.data_ptr<int32_t>();
  const int32_t* e_base = ends.data_ptr<int32_t>();
  int32_t* out_base = out.data_ptr<int32_t>();
  auto* buf_ptr = reinterpret_cast<uint16_t*>(bf16_raw.data_ptr());
  const int64_t buf_stride = aligned_width;

  for (int64_t r0 = 0; r0 < M; r0 += chunk_q) {
    const int64_t cur_m = std::min<int64_t>(chunk_q, M - r0);

    RaggedBf16IndexerArgs sargs;
    sargs.q = q_base + r0 * q.stride(0);
    sargs.weights = w_base + r0 * weights.stride(0);
    sargs.k = reinterpret_cast<const uint8_t*>(k.data_ptr());
    sargs.k_scales = ks_1d.data_ptr<float>();
    sargs.starts = s_base + r0;
    sargs.ends = e_base + r0;
    sargs.logits = buf_ptr;
    sargs.q_stride_row = q.stride(0);
    sargs.q_stride_head = q.stride(1);
    sargs.w_stride_row = weights.stride(0);
    sargs.k_stride_row = k.stride(0);
    sargs.logits_stride_row = buf_stride;
    sargs.num_rows = static_cast<int32_t>(cur_m);
    sargs.num_keys = static_cast<int32_t>(K);
    sargs.width = static_cast<int32_t>(aligned_width);
    sargs.use_pdl = pdl;
    sargs.l2_stream = k_l2_stream;

    if (eff_heads == 4) {
      dispatch_ragged_bf16_impl<4, false>(sargs, sm_count, dev, stream);
    } else if (eff_heads == 8) {
      dispatch_ragged_bf16_impl<8, false>(sargs, sm_count, dev, stream);
    } else {
      dispatch_ragged_bf16_impl<16, false>(sargs, sm_count, dev, stream);
    }

    Bf16RadixTopkArgs targs;
    targs.scores = buf_ptr;
    targs.starts = s_base + r0;
    targs.ends = e_base + r0;
    targs.page_table = pt_ptr;
    targs.row_to_batch = (r2b_ptr != nullptr) ? (r2b_ptr + r0) : nullptr;
    targs.out_slots = out_base + r0 * out.stride(0);
    targs.scores_stride_row = buf_stride;
    targs.pt_stride_row = pt_stride;
    targs.out_stride_row = out.stride(0);
    targs.num_rows = static_cast<int32_t>(cur_m);
    targs.width = static_cast<int32_t>(K);
    targs.topk = static_cast<int32_t>(topk);
    targs.page_shift = pshift;
    targs.page_mask = pmask;
    targs.page_size = ps;
    targs.use_pdl = pdl;

    launch_with_pdl(
        stream,
        dim3(static_cast<uint32_t>(cur_m), 1u, 1u),
        dim3(512u, 1u, 1u),
        0,
        pdl,
        sparse_mqa_bf16_radix_topk_slots_kernel,
        targs);
  }

  return out;
}

// ============================================================================
// Kernel 6: CUDA-Graph-Safe 188-SM Split-K Paged Decode/Verify Indexer + Top-K
//           (SM120/SM121 — Phase C Track C3 / P7 for M <= 8 at 65K..524K+)
//
// Eliminates the 1-CTA-per-row SM underutilization (1-4 / 188 SMs = 2%) of
// `fast_topk_v2` during small-batch decode/verify at long context (>= 65K..524K):
//   - Stage 1 (`splitk_score_and_hist_kernel`):
//       Grid (num_splits_k, num_groups) targeting ~564-752 CTAs across all 188 SMs.
//       Zero-K-SMEM, zero-barrier direct-LDG128 FP8 Tensor-Core scorer with
//       `L2::evict_first` on K-cache reads, writing L2-resident FP32 scores
//       (only 1-8 MiB for M=1..4 @ 262K-512K!) AND accumulating a per-row 11-bit
//       ordered-float MSB histogram in SMEM + 1 global atomicAdd per non-zero bin.
//       Supports grouped verify (G=2..4) for 4x K-cache reuse on C1 verify!
//   - Stage 2 (`splitk_hist_pivot_kernel`):
//       M CTAs (256 threads/CTA) read + zero global_hist[m][2048] (zero extra
//       cudaMemsetAsync in CUDA Graphs!), scan exact descending prefix sums to
//       locate the 11-bit pivot bin `p_bin` and `rem = topk - gt_cnt`, and reset
//       atomic output counters. When `ctx_len <= topk`, takes an instant <1 us
//       fast-path emitting page_table slots + `-1` padding with 0 score reads.
//   - Stage 3 (`splitk_emit_topk_slots_kernel`):
//       Grid (min(48, max(1, sm_count / M)), M) CTAs saturate all 188 SMs,
//       reading L2-hot scores via vectorized float4 `L2::evict_first` loads.
//       Warp-aggregated ballot/atomicAdd unconditionally emits `bin > p_bin`
//       with inline `page_table` slot mapping, and compacts `bin == p_bin`
//       candidates (or falls back to warp-aggregated `tie_cnt` if > 65536 ties).
//   - Stage 3b (`splitk_refine_pivot_kernel`):
//       M CTAs (256 threads/CTA) perform an exact 11+10-bit radix selection over
//       only the ~1,500-4,000 L2-hot pivot-bin candidates -> 100.0% bit-exact
//       32-bit FP32 Top-K recall with 0 duplicates and 0 OOB writes.
// ============================================================================

namespace sparse_mqa_indexer_sm120 {
namespace {

constexpr int kSplitKHistBins = 2048;   // 11-bit ordered FP32 MSB histogram
constexpr int kSplitKMidBins = 2048;    // 11-bit secondary radix pass (bits 10..20)
constexpr int kSplitKLoBins = 1024;     // 10-bit final radix pass (bits 0..9)
constexpr int kSplitKCandCap = 65536;   // per-row exact tiebreak candidate cap
constexpr int kSplitKLoSmemCap = 2048;  // in-SMEM final-tie candidate buffer
constexpr uint32_t kSplitKSkipSentinel = 0xFFFFFFFFu;

struct alignas(32) SplitKRowMeta {
  uint32_t p_bin;        // 11-bit pivot bin [0..2047], or kSplitKSkipSentinel if fast-path done
  uint32_t gt_cnt;       // exact count with (key >> 21) > p_bin
  uint32_t rem;          // topk - gt_cnt (1..pivot_cnt)
  uint32_t pivot_cnt;    // exact count with (key >> 21) == p_bin
  uint32_t strict_cnt;   // atomic counter for emitting > p_bin into [0..gt_cnt-1]
  uint32_t tie_cnt;      // atomic counter for overflow fallback when pivot_cnt > kSplitKCandCap
  uint32_t cand_cnt;     // atomic counter for compacting == p_bin candidates
  uint32_t exact_hi;     // 1 if rem == pivot_cnt (no tiebreak needed), else 0
};
static_assert(sizeof(SplitKRowMeta) == 32, "SplitKRowMeta must be 32 bytes");

struct SplitKPagedScoreHistArgs {
  const uint8_t* q;              // [M, H_q, 128] float8_e4m3fn bytes
  const float* weights;          // [M, H_w] float32
  const uint8_t* k_cache;        // [num_pages, 8448] uint8
  const int32_t* block_table;    // [B_or_M, max_pages] int32
  const int32_t* context_lens;   // [M] int32
  const int32_t* row_to_req;     // optional [M] int32
  float* scores;                 // [M, scores_stride_row] float32 L2-hot scratch
  uint32_t* global_hist;         // [M, 2048] uint32 zero-initialized histogram
  int64_t q_stride_row;
  int64_t q_stride_head;
  int64_t w_stride_row;
  int64_t kv_page_stride_bytes;
  int64_t pt_stride_row;
  int64_t scores_stride_row;
  int32_t num_rows;
  int32_t num_pages;
  int32_t max_pages;
  int32_t score_width;
  int32_t topk;
  int32_t group_rows;
  bool block_table_per_req;
  bool use_pdl;
  bool l2_stream;
};

struct SplitKTopkArgs {
  const float* scores;           // [M, scores_stride_row] float32 L2-hot scratch
  const int32_t* block_table;    // [B_or_M, max_pages] int32
  const int32_t* context_lens;   // [M] int32
  const int32_t* row_to_req;     // optional [M] int32
  uint32_t* global_hist;         // [M, 2048] uint32 (read & reset to 0 in Stage 2)
  SplitKRowMeta* meta;           // [M] SplitKRowMeta
  uint32_t* cand_keys;           // [M, kSplitKCandCap] uint32
  int32_t* cand_pos;             // [M, kSplitKCandCap] int32
  int32_t* out_slots;            // [M, out_stride_row] int32
  int64_t scores_stride_row;
  int64_t pt_stride_row;
  int64_t out_stride_row;
  int32_t num_rows;
  int32_t score_width;
  int32_t topk;
  bool block_table_per_req;
  bool emit_slots;
  bool use_pdl;
};

// Strictly order-preserving FP32 -> uint32_t mapping:
//   NaN -> 0x00000000, -inf -> 0x007FFFFF, finite neg -> [0x00800000..0x7FFFFFFE],
//   -0.0/+0.0 -> 0x80000000, finite pos -> [0x80000001..0xFF7FFFFF], +inf -> 0xFF800000.
__device__ __forceinline__ uint32_t fp32_to_sortable_u32(float val) {
  uint32_t bits = __float_as_uint(val);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  if (bits == 0x80000000u) bits = 0u;
  const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return bits ^ mask;
}

__device__ __forceinline__ int32_t splitk_map_slot(
    int32_t logical_pos,
    const int32_t* __restrict__ pt_row,
    bool emit_slots) {
  if (!emit_slots || pt_row == nullptr) return logical_pos;
  const int32_t pg = __ldg(pt_row + (logical_pos >> 6));
  return (pg << 6) | (logical_pos & 63);
}

// ---------------- Stage 1: 188-SM Split-K Paged Score + 11-Bit Histogram ----------------
template <int kHeads, int kMaxGroupRows, bool kL2Stream>
__global__ void __launch_bounds__(256, (kMaxGroupRows == 1) ? 4 : 2)
splitk_score_and_hist_kernel(const __grid_constant__ SplitKPagedScoreHistArgs args) {
  static_assert(kHeads == 4 || kHeads == 8 || kHeads == 16, "kHeads must be 4, 8, or 16");
  static_assert(
      kMaxGroupRows == 1 || kMaxGroupRows == 2 || (kMaxGroupRows == 4 && kHeads != 16),
      "Unsupported (kHeads, kMaxGroupRows)");

  constexpr int kWarps = 8;
  constexpr int kThreads = 32 * kWarps;  // 256
  constexpr int kCols = kMaxGroupRows * kHeads;
  constexpr int kNTiles = (kCols + 7) / 8;
  // For G=1, replicate SMEM histogram 2-way (16 KiB) to halve SMEM atomic contention.
  constexpr int kHistCopies = (kMaxGroupRows == 1) ? 2 : kMaxGroupRows;

  __shared__ __align__(16) uint32_t s_hist[kHistCopies][kSplitKHistBins];

  const int cta = static_cast<int>(blockIdx.x);
  const int num_splits_k = static_cast<int>(gridDim.x);
  const int group_idx = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;   // 0..7
  const int tid_in_grp = lane & 3;  // 0..3
  const int base_lo = tid_in_grp * 16;
  const int base_hi = 64 + base_lo;
  const int row_base = group_idx * args.group_rows;

  pdl_wait(args.use_pdl);

  const int valid_rows = min(args.group_rows, args.num_rows - row_base);
  if (valid_rows <= 0) {
    pdl_trigger(args.use_pdl);
    return;
  }

  int32_t row_ctx_len[kMaxGroupRows];
  bool row_active[kMaxGroupRows];
  int32_t max_active_ctx = 0;
  int32_t table_row = row_base;
#pragma unroll
  for (int qi = 0; qi < kMaxGroupRows; ++qi) {
    if (qi < valid_rows) {
      const int r = row_base + qi;
      const int32_t cl = min(max(__ldg(args.context_lens + r), 0), args.score_width);
      row_ctx_len[qi] = cl;
      row_active[qi] = (cl > args.topk);
      if (row_active[qi] && cl >= max_active_ctx) {
        max_active_ctx = cl;
        table_row = r;
      }
    } else {
      row_ctx_len[qi] = 0;
      row_active[qi] = false;
    }
  }

  // All rows in this group take the <= topk fast-path in Stage 2 -> 0 work here!
  if (max_active_ctx <= args.topk) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const int num_active_pages = min((max_active_ctx + kPageSize - 1) >> 6, args.max_pages);
  const int total_sub_tiles = num_active_pages * 4;  // 16 keys per sub-tile
  const int cta_first_sub = cta * kWarps;
  if (cta_first_sub >= total_sub_tiles) {
    pdl_trigger(args.use_pdl);
    return;
  }

  // Vectorized SMEM histogram zeroing (4-8 x STS.128 per thread)
  constexpr int kHistU4 = (kHistCopies * kSplitKHistBins) / 4;
  uint4* sh_u4 = reinterpret_cast<uint4*>(s_hist);
#pragma unroll
  for (int i = tid; i < kHistU4; i += kThreads) {
    sh_u4[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int first_sub = cta_first_sub + warp_id;
  const int warp_stride = num_splits_k * kWarps;

  if (first_sub < total_sub_tiles) {
    const int32_t pt_idx = args.block_table_per_req ? __ldg(args.row_to_req + table_row) : table_row;
    const int32_t* pt_row = args.block_table + static_cast<int64_t>(pt_idx) * args.pt_stride_row;

    float* out_rows[kMaxGroupRows];
#pragma unroll
    for (int qi = 0; qi < kMaxGroupRows; ++qi) {
      out_rows[qi] = (qi < valid_rows)
                         ? (args.scores + static_cast<int64_t>(row_base + qi) * args.scores_stride_row)
                         : nullptr;
    }

    // Permute-load Q once into MMA B-fragment registers matching K's direct uint4 layout.
    uint32_t q_reg[kNTiles][8];
    float w_even[kNTiles];
    float w_odd[kNTiles];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int q_col = nt * 8 + group_id;
      const int q_qi = q_col / kHeads;
      const int q_h = q_col % kHeads;
      if (q_qi < valid_rows && row_active[q_qi]) {
        const uint8_t* q_ptr =
            args.q + static_cast<int64_t>(row_base + q_qi) * args.q_stride_row +
            static_cast<int64_t>(q_h) * args.q_stride_head;
        q_reg[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_lo + 0));
        q_reg[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_lo + 4));
        q_reg[nt][2] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_lo + 8));
        q_reg[nt][3] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_lo + 12));
        q_reg[nt][4] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_hi + 0));
        q_reg[nt][5] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_hi + 4));
        q_reg[nt][6] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_hi + 8));
        q_reg[nt][7] = __ldg(reinterpret_cast<const uint32_t*>(q_ptr + base_hi + 12));
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[nt][i] = 0u;
      }
      const int w_col0 = nt * 8 + tid_in_grp * 2;
      const int w_col1 = w_col0 + 1;
      const int w_qi0 = w_col0 / kHeads;
      const int w_h0 = w_col0 % kHeads;
      const int w_qi1 = w_col1 / kHeads;
      const int w_h1 = w_col1 % kHeads;
      w_even[nt] = (w_qi0 < valid_rows && row_active[w_qi0])
                       ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi0) * args.w_stride_row + w_h0)
                       : 0.0f;
      w_odd[nt] = (w_qi1 < valid_rows && row_active[w_qi1])
                      ? __ldg(args.weights + static_cast<int64_t>(row_base + w_qi1) * args.w_stride_row + w_h1)
                      : 0.0f;
    }

    auto load_sub_tile = [&](int sub_tile, uint4& v0_lo, uint4& v0_hi, uint4& v8_lo, uint4& v8_hi,
                             float& k_sc) __attribute__((always_inline)) {
      const int page_idx = sub_tile >> 2;
      const int sub = sub_tile & 3;
      const int32_t phys_pg = (page_idx < args.max_pages) ? __ldg(pt_row + page_idx) : -1;
      if (phys_pg >= 0 && phys_pg < args.num_pages) {
        const uint8_t* page_ptr =
            args.k_cache + static_cast<int64_t>(phys_pg) * args.kv_page_stride_bytes;
        const int row0 = sub * 16 + group_id;
        const uint8_t* r0_ptr = page_ptr + row0 * kRowBytes;
        const uint8_t* r8_ptr = r0_ptr + 8 * kRowBytes;
        v0_lo = ld_global_nc_l1na_l2_256_u4<kL2Stream>(r0_ptr + base_lo);
        v0_hi = ld_global_nc_l1na_l2_256_u4<kL2Stream>(r0_ptr + base_hi);
        v8_lo = ld_global_nc_l1na_l2_256_u4<kL2Stream>(r8_ptr + base_lo);
        v8_hi = ld_global_nc_l1na_l2_256_u4<kL2Stream>(r8_ptr + base_hi);
        const float* page_scales = reinterpret_cast<const float*>(page_ptr + kKeysBytesPerPage);
        k_sc = ld_global_cs_f32<kL2Stream>(page_scales + sub * 16 + (lane & 15));
      } else {
        v0_lo = make_uint4(0u, 0u, 0u, 0u);
        v0_hi = make_uint4(0u, 0u, 0u, 0u);
        v8_lo = make_uint4(0u, 0u, 0u, 0u);
        v8_hi = make_uint4(0u, 0u, 0u, 0u);
        k_sc = 0.0f;
      }
    };

    const bool is_odd = (lane & 1) != 0;
    const int half_lane = lane >> 4;
    const int src_lane_h4_multi = ((lane & 7) << 2) | (half_lane << 1) | ((lane >> 3) & 1);
    const int src_lane_single = ((lane & 7) << 2) | ((lane >> 3) & 1);
    uint32_t* g1_hist = s_hist[warp_id & 1];

    // Prime first 16-key sub-tile into registers
    uint4 c0_lo, c0_hi, c8_lo, c8_hi;
    float c_sc;
    load_sub_tile(first_sub, c0_lo, c0_hi, c8_lo, c8_hi, c_sc);

    for (int sub_tile = first_sub; sub_tile < total_sub_tiles; sub_tile += warp_stride) {
      const int next_sub = sub_tile + warp_stride;
      uint4 n0_lo, n0_hi, n8_lo, n8_hi;
      float n_sc = 0.0f;
      if (next_sub < total_sub_tiles) {
        load_sub_tile(next_sub, n0_lo, n0_hi, n8_lo, n8_hi, n_sc);
      }

      float acc[kNTiles][4];
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
        mma_m16n8k32_e4m3_f32(
            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
            c0_lo.x, c8_lo.x, c0_lo.y, c8_lo.y, q_reg[nt][0], q_reg[nt][1]);
        mma_m16n8k32_e4m3_f32(
            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
            c0_lo.z, c8_lo.z, c0_lo.w, c8_lo.w, q_reg[nt][2], q_reg[nt][3]);
        mma_m16n8k32_e4m3_f32(
            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
            c0_hi.x, c8_hi.x, c0_hi.y, c8_hi.y, q_reg[nt][4], q_reg[nt][5]);
        mma_m16n8k32_e4m3_f32(
            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
            c0_hi.z, c8_hi.z, c0_hi.w, c8_hi.w, q_reg[nt][6], q_reg[nt][7]);
      }

      const int pos_out = sub_tile * 16 + (lane & 15);
      if constexpr (kHeads == 4 && kMaxGroupRows == 1) {
        const float s0 = fmaf(fmaxf(acc[0][0], 0.0f), w_even[0], fmaxf(acc[0][1], 0.0f) * w_odd[0]);
        const float s1 = fmaf(fmaxf(acc[0][2], 0.0f), w_even[0], fmaxf(acc[0][3], 0.0f) * w_odd[0]);
        const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
        const float val = __shfl_sync(0xffffffffu, sum, src_lane_single) * c_sc;
        if (lane < 16 && pos_out < row_ctx_len[0]) {
          out_rows[0][pos_out] = val;
          const uint32_t bin = fp32_to_sortable_u32(val) >> 21;
          atomicAdd(g1_hist + bin, 1u);
        }
      } else if constexpr (kHeads == 4) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const float s0 = fmaf(fmaxf(acc[nt][0], 0.0f), w_even[nt], fmaxf(acc[nt][1], 0.0f) * w_odd[nt]);
          const float s1 = fmaf(fmaxf(acc[nt][2], 0.0f), w_even[nt], fmaxf(acc[nt][3], 0.0f) * w_odd[nt]);
          const float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          const float val = __shfl_sync(0xffffffffu, sum, src_lane_h4_multi) * c_sc;
          const int qi = nt * 2 + half_lane;
          if (qi < valid_rows && row_active[qi] && pos_out < row_ctx_len[qi]) {
            out_rows[qi][pos_out] = val;
            const uint32_t bin = fp32_to_sortable_u32(val) >> 21;
            atomicAdd(&s_hist[qi][bin], 1u);
          }
        }
      } else if constexpr (kHeads == 8) {
#pragma unroll
        for (int nt = 0; nt < kMaxGroupRows; ++nt) {
          const float s0 = fmaf(fmaxf(acc[nt][0], 0.0f), w_even[nt], fmaxf(acc[nt][1], 0.0f) * w_odd[nt]);
          const float s1 = fmaf(fmaxf(acc[nt][2], 0.0f), w_even[nt], fmaxf(acc[nt][3], 0.0f) * w_odd[nt]);
          float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          sum += __shfl_xor_sync(0xffffffffu, sum, 2);
          const float val = __shfl_sync(0xffffffffu, sum, src_lane_single) * c_sc;
          if (lane < 16 && nt < valid_rows && row_active[nt] && pos_out < row_ctx_len[nt]) {
            out_rows[nt][pos_out] = val;
            const uint32_t bin = fp32_to_sortable_u32(val) >> 21;
            if constexpr (kMaxGroupRows == 1) {
              atomicAdd(g1_hist + bin, 1u);
            } else {
              atomicAdd(&s_hist[nt][bin], 1u);
            }
          }
        }
      } else {
        // kHeads == 16: 2 N-tiles per query row
#pragma unroll
        for (int rw = 0; rw < kMaxGroupRows; ++rw) {
          const int nt0 = rw * 2;
          const int nt1 = nt0 + 1;
          const float s0 =
              fmaf(fmaxf(acc[nt0][0], 0.0f), w_even[nt0], fmaxf(acc[nt0][1], 0.0f) * w_odd[nt0]) +
              fmaf(fmaxf(acc[nt1][0], 0.0f), w_even[nt1], fmaxf(acc[nt1][1], 0.0f) * w_odd[nt1]);
          const float s1 =
              fmaf(fmaxf(acc[nt0][2], 0.0f), w_even[nt0], fmaxf(acc[nt0][3], 0.0f) * w_odd[nt0]) +
              fmaf(fmaxf(acc[nt1][2], 0.0f), w_even[nt1], fmaxf(acc[nt1][3], 0.0f) * w_odd[nt1]);
          float sum = (is_odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, is_odd ? s0 : s1, 1);
          sum += __shfl_xor_sync(0xffffffffu, sum, 2);
          const float val = __shfl_sync(0xffffffffu, sum, src_lane_single) * c_sc;
          if (lane < 16 && rw < valid_rows && row_active[rw] && pos_out < row_ctx_len[rw]) {
            out_rows[rw][pos_out] = val;
            const uint32_t bin = fp32_to_sortable_u32(val) >> 21;
            if constexpr (kMaxGroupRows == 1) {
              atomicAdd(g1_hist + bin, 1u);
            } else {
              atomicAdd(&s_hist[rw][bin], 1u);
            }
          }
        }
      }

      c0_lo = n0_lo;
      c0_hi = n0_hi;
      c8_lo = n8_lo;
      c8_hi = n8_hi;
      c_sc = n_sc;
    }
  }

  __syncthreads();

  // Flush non-zero SMEM histogram bins to global_hist via 1 atomicAdd per non-zero bin
  if constexpr (kMaxGroupRows == 1) {
    if (row_active[0]) {
      uint32_t* gh = args.global_hist + static_cast<int64_t>(row_base) * kSplitKHistBins;
#pragma unroll
      for (int b = tid; b < kSplitKHistBins; b += kThreads) {
        const uint32_t c = s_hist[0][b] + s_hist[1][b];
        if (c != 0u) {
          atomicAdd(gh + b, c);
        }
      }
    }
  } else {
#pragma unroll
    for (int qi = 0; qi < kMaxGroupRows; ++qi) {
      if (qi < valid_rows && row_active[qi]) {
        uint32_t* gh = args.global_hist + static_cast<int64_t>(row_base + qi) * kSplitKHistBins;
#pragma unroll
        for (int b = tid; b < kSplitKHistBins; b += kThreads) {
          const uint32_t c = s_hist[qi][b];
          if (c != 0u) {
            atomicAdd(gh + b, c);
          }
        }
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

// ---------------- Stage 2: 1-CTA/Row 2048-Bin Histogram Pivot + Fast-Path Emit ----------------
__global__ void __launch_bounds__(256, 4)
splitk_hist_pivot_kernel(const __grid_constant__ SplitKTopkArgs args) {
  constexpr int kWarps = 8;
  __shared__ uint32_t s_wsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait(args.use_pdl);

  if (row >= args.num_rows) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const int32_t ctx_len = min(max(__ldg(args.context_lens + row), 0), args.score_width);
  if (ctx_len <= args.topk) {
    // Fast path: zero score reads, directly emit page_table[req_id, 0..ctx_len-1] + -1 pad!
    const int32_t pt_idx = args.block_table_per_req ? __ldg(args.row_to_req + row) : row;
    const int32_t* pt_row = (args.block_table != nullptr)
                                ? (args.block_table + static_cast<int64_t>(pt_idx) * args.pt_stride_row)
                                : nullptr;
    int32_t* out_row = args.out_slots + static_cast<int64_t>(row) * args.out_stride_row;
    for (int i = tid; i < args.topk; i += 256) {
      out_row[i] = (i < ctx_len) ? splitk_map_slot(i, pt_row, args.emit_slots) : -1;
    }
    if (tid == 0) {
      SplitKRowMeta m = {};
      m.p_bin = kSplitKSkipSentinel;
      args.meta[row] = m;
    }
    pdl_trigger(args.use_pdl);
    return;
  }

  // Read 8 descending bins per thread AND clear non-zero global_hist bins back to 0
  // so the next invocation / CUDA-Graph replay starts with a guaranteed clean histogram.
  uint32_t* gh = args.global_hist + static_cast<int64_t>(row) * kSplitKHistBins;
  const int b_hi = (kSplitKHistBins - 1) - (tid * 8);
  uint32_t c[8];
  uint32_t t_sum = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int b = b_hi - j;
    const uint32_t v = gh[b];
    c[j] = v;
    t_sum += v;
    if (v != 0u) {
      gh[b] = 0u;
    }
  }

  uint32_t w_scan = t_sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, w_scan, d);
    if (lane >= d) w_scan += v;
  }
  if (lane == 31) {
    s_wsum[warp] = w_scan;
  }
  __syncthreads();

  if (warp == 0) {
    uint32_t ws = (lane < kWarps) ? s_wsum[lane] : 0u;
#pragma unroll
    for (int d = 1; d < kWarps; d <<= 1) {
      const uint32_t v = __shfl_up_sync(0xffffffffu, ws, d);
      if (lane >= d) ws += v;
    }
    if (lane < kWarps) s_wsum[lane] = ws;
  }
  __syncthreads();

  const uint32_t target = static_cast<uint32_t>(args.topk);
  const uint32_t excl_t = ((warp > 0) ? s_wsum[warp - 1] : 0u) + (w_scan - t_sum);
  const uint32_t incl_t = excl_t + t_sum;
  if (excl_t < target && incl_t >= target) {
    uint32_t acc = excl_t;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (acc + c[j] >= target) {
        SplitKRowMeta m;
        m.p_bin = static_cast<uint32_t>(b_hi - j);
        m.gt_cnt = acc;
        m.rem = target - acc;
        m.pivot_cnt = c[j];
        m.strict_cnt = 0u;
        m.tie_cnt = 0u;
        m.cand_cnt = 0u;
        m.exact_hi = (m.rem == m.pivot_cnt) ? 1u : 0u;
        args.meta[row] = m;
        break;
      }
      acc += c[j];
    }
  }

  pdl_trigger(args.use_pdl);
}

// ---------------- Stage 3: 188-SM Split-K Emit + Pivot Candidate Compaction ----------------
__global__ void __launch_bounds__(256, 4)
splitk_emit_topk_slots_kernel(const __grid_constant__ SplitKTopkArgs args) {
  const int split = static_cast<int>(blockIdx.x);
  const int num_splits = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;

  pdl_wait(args.use_pdl);

  if (row >= args.num_rows) {
    pdl_trigger(args.use_pdl);
    return;
  }

  SplitKRowMeta* meta_ptr = args.meta + row;
  const SplitKRowMeta m = *meta_ptr;
  if (m.p_bin == kSplitKSkipSentinel) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const int32_t ctx_len = min(max(__ldg(args.context_lens + row), 0), args.score_width);
  const int32_t vec_total = (ctx_len + 3) >> 2;
  const int32_t base_v = vec_total / num_splits;
  const int32_t rem_v = vec_total % num_splits;
  const int32_t v_lo = split * base_v + min(split, rem_v);
  const int32_t v_cnt = base_v + (split < rem_v ? 1 : 0);
  if (v_cnt <= 0) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const int32_t cta_hi = min(ctx_len, (v_lo + v_cnt) << 2);
  const int32_t v_end_real = v_lo + v_cnt;
  // Pad loop bound to a full 256-thread step so all 32 warp lanes converge on __ballot_sync.
  const int32_t v_end_cta = v_lo + ((v_cnt + 255) & ~255);

  const float* row_scores = args.scores + static_cast<int64_t>(row) * args.scores_stride_row;
  const int32_t pt_idx = args.block_table_per_req ? __ldg(args.row_to_req + row) : row;
  const int32_t* pt_row = (args.block_table != nullptr)
                              ? (args.block_table + static_cast<int64_t>(pt_idx) * args.pt_stride_row)
                              : nullptr;
  int32_t* out_row = args.out_slots + static_cast<int64_t>(row) * args.out_stride_row;
  uint32_t* cand_k_row = args.cand_keys + static_cast<int64_t>(row) * kSplitKCandCap;
  int32_t* cand_p_row = args.cand_pos + static_cast<int64_t>(row) * kSplitKCandCap;

  const uint32_t p_bin = m.p_bin;
  const uint32_t gt_cnt = m.gt_cnt;
  const uint32_t rem = m.rem;
  const bool exact_hi = (m.exact_hi != 0u);
  const bool use_cand = (!exact_hi) && (m.pivot_cnt <= static_cast<uint32_t>(kSplitKCandCap));
  const uint32_t thresh_ge = p_bin << 21;
  const uint32_t thresh_gt = exact_hi ? thresh_ge : ((p_bin + 1u) << 21);
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  auto process_elem = [&](int32_t pos, uint32_t raw_bits, bool valid) __attribute__((always_inline)) {
    bool is_strict = false;
    bool is_pivot = false;
    uint32_t key = 0u;
    if (valid) {
      key = fp32_to_sortable_u32(__uint_as_float(raw_bits));
      if (key >= thresh_ge) {
        is_strict = (key >= thresh_gt);
        is_pivot = !is_strict;
      }
    }
    const uint32_t strict_mask = __ballot_sync(0xffffffffu, is_strict);
    if (strict_mask != 0u) {
      const int leader = __ffs(strict_mask) - 1;
      const uint32_t count = static_cast<uint32_t>(__popc(strict_mask));
      uint32_t base = 0u;
      if (lane == leader) {
        base = atomicAdd(&meta_ptr->strict_cnt, count);
      }
      base = __shfl_sync(0xffffffffu, base, leader);
      if (is_strict) {
        const uint32_t rank = static_cast<uint32_t>(__popc(strict_mask & lane_lt_mask));
        out_row[base + rank] = splitk_map_slot(pos, pt_row, args.emit_slots);
      }
    }
    const uint32_t pivot_mask = __ballot_sync(0xffffffffu, is_pivot);
    if (pivot_mask != 0u) {
      const int leader = __ffs(pivot_mask) - 1;
      const uint32_t count = static_cast<uint32_t>(__popc(pivot_mask));
      if (use_cand) {
        uint32_t base = 0u;
        if (lane == leader) {
          base = atomicAdd(&meta_ptr->cand_cnt, count);
        }
        base = __shfl_sync(0xffffffffu, base, leader);
        if (is_pivot) {
          const uint32_t rank = static_cast<uint32_t>(__popc(pivot_mask & lane_lt_mask));
          const uint32_t cidx = base + rank;
          if (cidx < static_cast<uint32_t>(kSplitKCandCap)) {
            cand_k_row[cidx] = key;
            cand_p_row[cidx] = pos;
          }
        }
      } else {
        uint32_t base = 0u;
        if (lane == leader) {
          base = atomicAdd(&meta_ptr->tie_cnt, count);
        }
        base = __shfl_sync(0xffffffffu, base, leader);
        if (is_pivot) {
          const uint32_t rank = static_cast<uint32_t>(__popc(pivot_mask & lane_lt_mask));
          const uint32_t tidx = base + rank;
          if (tidx < rem) {
            out_row[gt_cnt + tidx] = splitk_map_slot(pos, pt_row, args.emit_slots);
          }
        }
      }
    }
  };

  for (int32_t v = v_lo + tid; v < v_end_cta; v += 256) {
    const int32_t pos0 = v << 2;
    uint4 pack = make_uint4(0u, 0u, 0u, 0u);
    const bool v_valid = (v < v_end_real);
    if (v_valid) {
      // L2::evict_first reads consume the L2-hot scores and immediately free L2 capacity.
      pack = ld_global_nc_l1na_l2_256_u4<true>(row_scores + pos0);
    }
    process_elem(pos0 + 0, pack.x, v_valid && (pos0 + 0 < cta_hi));
    process_elem(pos0 + 1, pack.y, v_valid && (pos0 + 1 < cta_hi));
    process_elem(pos0 + 2, pack.z, v_valid && (pos0 + 2 < cta_hi));
    process_elem(pos0 + 3, pack.w, v_valid && (pos0 + 3 < cta_hi));
  }

  pdl_trigger(args.use_pdl);
}

// ---------------- Stage 3b: Exact 11+10-Bit Secondary Tiebreak on Pivot Candidates ----------------
__global__ void __launch_bounds__(256, 3)
splitk_refine_pivot_kernel(const __grid_constant__ SplitKTopkArgs args) {
  constexpr int kWarps = 8;
  __shared__ uint32_t s_hist_mid[kSplitKMidBins];   // 8 KiB
  __shared__ uint32_t s_hist_lo[kSplitKLoBins];     // 4 KiB
  __shared__ uint32_t s_lo_keys[kSplitKLoSmemCap];  // 8 KiB
  __shared__ int32_t s_lo_pos[kSplitKLoSmemCap];    // 8 KiB
  __shared__ uint32_t s_wsum[kWarps];
  __shared__ uint32_t s_p_mid;
  __shared__ uint32_t s_gt_mid;
  __shared__ uint32_t s_eq_mid;
  __shared__ uint32_t s_p_lo;
  __shared__ uint32_t s_gt_lo;
  __shared__ int32_t s_out_off;
  __shared__ int32_t s_lo_cnt;
  __shared__ int32_t s_tie_taken;

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  pdl_wait(args.use_pdl);

  if (row >= args.num_rows) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const SplitKRowMeta m = args.meta[row];
  if (m.p_bin == kSplitKSkipSentinel || m.exact_hi != 0u ||
      m.pivot_cnt > static_cast<uint32_t>(kSplitKCandCap)) {
    pdl_trigger(args.use_pdl);
    return;
  }

  const uint32_t cand_n = min(m.cand_cnt, static_cast<uint32_t>(kSplitKCandCap));
  const uint32_t rem = m.rem;
  const uint32_t gt_cnt = m.gt_cnt;

  const uint32_t* cand_k = args.cand_keys + static_cast<int64_t>(row) * kSplitKCandCap;
  const int32_t* cand_p = args.cand_pos + static_cast<int64_t>(row) * kSplitKCandCap;
  const int32_t pt_idx = args.block_table_per_req ? __ldg(args.row_to_req + row) : row;
  const int32_t* pt_row = (args.block_table != nullptr)
                              ? (args.block_table + static_cast<int64_t>(pt_idx) * args.pt_stride_row)
                              : nullptr;
  int32_t* out_row = args.out_slots + static_cast<int64_t>(row) * args.out_stride_row;

  // Zero mid11 (2048) & lo10 (1024) histograms
#pragma unroll
  for (int i = tid; i < kSplitKMidBins; i += 256) s_hist_mid[i] = 0u;
#pragma unroll
  for (int i = tid; i < kSplitKLoBins; i += 256) s_hist_lo[i] = 0u;
  if (tid == 0) {
    s_out_off = 0;
    s_lo_cnt = 0;
    s_tie_taken = 0;
  }
  __syncthreads();

  // Pass A: 11-bit mid histogram (bits 10..20)
  for (uint32_t i = static_cast<uint32_t>(tid); i < cand_n; i += 256u) {
    const uint32_t mid = (__ldg(cand_k + i) >> 10) & 0x7FFu;
    atomicAdd(s_hist_mid + mid, 1u);
  }
  __syncthreads();

  // Descending prefix scan over s_hist_mid[2047..0] (8 bins/thread)
  {
    const int b_hi = (kSplitKMidBins - 1) - (tid * 8);
    uint32_t c[8];
    uint32_t t_sum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      c[j] = s_hist_mid[b_hi - j];
      t_sum += c[j];
    }
    uint32_t w_scan = t_sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t v = __shfl_up_sync(0xffffffffu, w_scan, d);
      if (lane >= d) w_scan += v;
    }
    if (lane == 31) s_wsum[warp] = w_scan;
    __syncthreads();
    if (warp == 0) {
      uint32_t ws = (lane < kWarps) ? s_wsum[lane] : 0u;
#pragma unroll
      for (int d = 1; d < kWarps; d <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, ws, d);
        if (lane >= d) ws += v;
      }
      if (lane < kWarps) s_wsum[lane] = ws;
    }
    __syncthreads();
    const uint32_t excl_t = ((warp > 0) ? s_wsum[warp - 1] : 0u) + (w_scan - t_sum);
    const uint32_t incl_t = excl_t + t_sum;
    if (excl_t < rem && incl_t >= rem) {
      uint32_t acc = excl_t;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (acc + c[j] >= rem) {
          s_p_mid = static_cast<uint32_t>(b_hi - j);
          s_gt_mid = acc;
          s_eq_mid = c[j];
          break;
        }
        acc += c[j];
      }
    }
  }
  __syncthreads();

  const uint32_t p_mid = s_p_mid;
  const uint32_t rem_lo = rem - s_gt_mid;
  const bool exact_mid = (rem_lo == s_eq_mid);
  const bool cache_lo_smem = (!exact_mid) && (s_eq_mid <= static_cast<uint32_t>(kSplitKLoSmemCap));

  // Pass B: Emit mid > p_mid directly, compact & histogram mid == p_mid by lo10
  for (uint32_t i = static_cast<uint32_t>(tid); i < cand_n; i += 256u) {
    const uint32_t k = __ldg(cand_k + i);
    const uint32_t mid = (k >> 10) & 0x7FFu;
    if (mid > p_mid || (exact_mid && mid == p_mid)) {
      const int32_t o = atomicAdd(&s_out_off, 1);
      out_row[gt_cnt + static_cast<uint32_t>(o)] =
          splitk_map_slot(__ldg(cand_p + i), pt_row, args.emit_slots);
    } else if (mid == p_mid) {
      const uint32_t lo = k & 0x3FFu;
      atomicAdd(s_hist_lo + lo, 1u);
      if (cache_lo_smem) {
        const int32_t lc = atomicAdd(&s_lo_cnt, 1);
        s_lo_keys[lc] = lo;
        s_lo_pos[lc] = __ldg(cand_p + i);
      }
    }
  }
  __syncthreads();

  if (exact_mid) {
    pdl_trigger(args.use_pdl);
    return;
  }

  // Pass C: Descending prefix scan over s_hist_lo[1023..0] (4 bins/thread)
  {
    const int b_hi = (kSplitKLoBins - 1) - (tid * 4);
    uint32_t c[4];
    uint32_t t_sum = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      c[j] = s_hist_lo[b_hi - j];
      t_sum += c[j];
    }
    uint32_t w_scan = t_sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t v = __shfl_up_sync(0xffffffffu, w_scan, d);
      if (lane >= d) w_scan += v;
    }
    if (lane == 31) s_wsum[warp] = w_scan;
    __syncthreads();
    if (warp == 0) {
      uint32_t ws = (lane < kWarps) ? s_wsum[lane] : 0u;
#pragma unroll
      for (int d = 1; d < kWarps; d <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, ws, d);
        if (lane >= d) ws += v;
      }
      if (lane < kWarps) s_wsum[lane] = ws;
    }
    __syncthreads();
    const uint32_t excl_t = ((warp > 0) ? s_wsum[warp - 1] : 0u) + (w_scan - t_sum);
    const uint32_t incl_t = excl_t + t_sum;
    if (excl_t < rem_lo && incl_t >= rem_lo) {
      uint32_t acc = excl_t;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (acc + c[j] >= rem_lo) {
          s_p_lo = static_cast<uint32_t>(b_hi - j);
          s_gt_lo = acc;
          break;
        }
        acc += c[j];
      }
    }
  }
  __syncthreads();

  const uint32_t p_lo = s_p_lo;
  const int32_t rem_tie = static_cast<int32_t>(rem_lo - s_gt_lo);

  if (cache_lo_smem) {
    const int32_t lo_n = s_lo_cnt;
    for (int32_t i = tid; i < lo_n; i += 256) {
      const uint32_t lo = s_lo_keys[i];
      if (lo > p_lo) {
        const int32_t o = atomicAdd(&s_out_off, 1);
        out_row[gt_cnt + static_cast<uint32_t>(o)] =
            splitk_map_slot(s_lo_pos[i], pt_row, args.emit_slots);
      } else if (lo == p_lo) {
        if (atomicAdd(&s_tie_taken, 1) < rem_tie) {
          const int32_t o = atomicAdd(&s_out_off, 1);
          out_row[gt_cnt + static_cast<uint32_t>(o)] =
              splitk_map_slot(s_lo_pos[i], pt_row, args.emit_slots);
        }
      }
    }
  } else {
    for (uint32_t i = static_cast<uint32_t>(tid); i < cand_n; i += 256u) {
      const uint32_t k = __ldg(cand_k + i);
      if (((k >> 10) & 0x7FFu) == p_mid) {
        const uint32_t lo = k & 0x3FFu;
        if (lo > p_lo) {
          const int32_t o = atomicAdd(&s_out_off, 1);
          out_row[gt_cnt + static_cast<uint32_t>(o)] =
              splitk_map_slot(__ldg(cand_p + i), pt_row, args.emit_slots);
        } else if (lo == p_lo) {
          if (atomicAdd(&s_tie_taken, 1) < rem_tie) {
            const int32_t o = atomicAdd(&s_out_off, 1);
            out_row[gt_cnt + static_cast<uint32_t>(o)] =
                splitk_map_slot(__ldg(cand_p + i), pt_row, args.emit_slots);
          }
        }
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

// ---------------- Grow-Only CUDA-Graph-Safe Split-K Workspace Cache ----------------
struct SplitKDecodeScratchCache {
  at::Tensor hist_buf;     // [hist_rows, 2048] int32/uint32, invariant: all zeros between calls
  int64_t hist_rows = 0;
  at::Tensor scratch_buf;  // uint8: [meta | cand_keys | cand_pos | scores]
  int64_t scratch_bytes = 0;
  cudaStream_t last_stream = nullptr;
};

struct SplitKWorkspaceView {
  at::Tensor hist_owner;
  at::Tensor scratch_owner;
  uint32_t* global_hist = nullptr;
  SplitKRowMeta* meta = nullptr;
  uint32_t* cand_keys = nullptr;
  int32_t* cand_pos = nullptr;
  float* scores = nullptr;
};

constexpr int64_t kMaxSplitKCachedScratchBytes = 256LL << 20;

inline SplitKWorkspaceView acquire_splitk_decode_workspace(
    const c10::Device& device,
    int64_t M,
    int64_t aligned_width,
    cudaStream_t stream) {
  auto align256 = [](int64_t x) -> int64_t { return (x + 255) & ~int64_t(255); };
  const int64_t meta_bytes = align256(M * static_cast<int64_t>(sizeof(SplitKRowMeta)));
  const int64_t cand_k_bytes =
      align256(M * static_cast<int64_t>(kSplitKCandCap) * static_cast<int64_t>(sizeof(uint32_t)));
  const int64_t cand_p_bytes =
      align256(M * static_cast<int64_t>(kSplitKCandCap) * static_cast<int64_t>(sizeof(int32_t)));
  const int64_t scores_bytes =
      align256(M * aligned_width * static_cast<int64_t>(sizeof(float)));
  const int64_t need_scratch = meta_bytes + cand_k_bytes + cand_p_bytes + scores_bytes;

  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(device);
  const int dev = device.index();

  SplitKWorkspaceView view;
  if (dev < 0 || dev >= kMaxDevices) {
    view.hist_owner = torch::zeros({M, kSplitKHistBins}, opts_i32);
    view.scratch_owner = torch::empty({need_scratch}, opts_u8);
  } else {
    static std::mutex mu;
    static SplitKDecodeScratchCache* caches = new SplitKDecodeScratchCache[kMaxDevices]();

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);

    std::lock_guard<std::mutex> lock(mu);
    SplitKDecodeScratchCache& cache = caches[dev];

    if (cache.hist_buf.defined() && cache.hist_rows >= M) {
      view.hist_owner = cache.hist_buf;
    } else if (capturing) {
      view.hist_owner = torch::zeros({M, kSplitKHistBins}, opts_i32);
    } else {
      if (cache.hist_buf.defined() && cache.last_stream != nullptr && cache.last_stream != stream) {
        cudaStreamSynchronize(cache.last_stream);
      }
      const int64_t new_rows = std::max<int64_t>(M, 16);
      cache.hist_buf = torch::zeros({new_rows, kSplitKHistBins}, opts_i32);
      cache.hist_rows = new_rows;
      view.hist_owner = cache.hist_buf;
    }

    if (need_scratch > kMaxSplitKCachedScratchBytes) {
      view.scratch_owner = torch::empty({need_scratch}, opts_u8);
    } else if (cache.scratch_buf.defined() && cache.scratch_bytes >= need_scratch) {
      view.scratch_owner = cache.scratch_buf;
    } else if (capturing) {
      view.scratch_owner = torch::empty({need_scratch}, opts_u8);
    } else {
      if (cache.scratch_buf.defined() && cache.last_stream != nullptr && cache.last_stream != stream) {
        cudaStreamSynchronize(cache.last_stream);
      }
      const int64_t grow_bytes = std::min<int64_t>(
          kMaxSplitKCachedScratchBytes,
          align256(std::max<int64_t>(need_scratch, 16LL << 20)));
      cache.scratch_buf = torch::empty({grow_bytes}, opts_u8);
      cache.scratch_bytes = grow_bytes;
      view.scratch_owner = cache.scratch_buf;
    }
    if (!capturing) {
      cache.last_stream = stream;
    }
  }

  uint8_t* base = view.scratch_owner.data_ptr<uint8_t>();
  view.global_hist = reinterpret_cast<uint32_t*>(view.hist_owner.data_ptr<int32_t>());
  view.meta = reinterpret_cast<SplitKRowMeta*>(base);
  view.cand_keys = reinterpret_cast<uint32_t*>(base + meta_bytes);
  view.cand_pos = reinterpret_cast<int32_t*>(base + meta_bytes + cand_k_bytes);
  view.scores = reinterpret_cast<float*>(base + meta_bytes + cand_k_bytes + cand_p_bytes);
  return view;
}

template <int kHeads, int kMaxGroupRows>
void dispatch_splitk_score_hist(
    const SplitKPagedScoreHistArgs& args, int sm_count, cudaStream_t stream) {
  const int num_groups = (args.num_rows + args.group_rows - 1) / args.group_rows;
  const int max_sub_ctas = std::max(1, (args.max_pages * 4 + 7) / 8);
  const int target_ctas = ((kMaxGroupRows == 1) ? 4 : 3) * sm_count;
  int num_splits_k = std::max(1, (target_ctas + num_groups - 1) / num_groups);
  num_splits_k = std::min(num_splits_k, max_sub_ctas);
  num_splits_k = std::min(num_splits_k, 768);

  const dim3 grid(static_cast<uint32_t>(num_splits_k), static_cast<uint32_t>(num_groups), 1u);
  const dim3 block(256u, 1u, 1u);
  if (args.l2_stream) {
    launch_with_pdl(
        stream, grid, block, 0, args.use_pdl,
        splitk_score_and_hist_kernel<kHeads, kMaxGroupRows, true>, args);
  } else {
    launch_with_pdl(
        stream, grid, block, 0, args.use_pdl,
        splitk_score_and_hist_kernel<kHeads, kMaxGroupRows, false>, args);
  }
}

}  // namespace
}  // namespace sparse_mqa_indexer_sm120

at::Tensor sparse_mqa_indexer_paged_splitk_bf16_topk_slots_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k_cache,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    int64_t topk,
    int64_t num_heads,
    int64_t group_rows,
    const c10::optional<at::Tensor>& row_to_req,
    const c10::optional<at::Tensor>& out_opt,
    bool emit_slots,
    bool pdl) {
  using namespace sparse_mqa_indexer_sm120;

  at::Tensor q_3d = (q.dim() == 4 && q.size(1) == 1) ? q.squeeze(1) : q;
  TORCH_CHECK(q_3d.is_cuda() && q_3d.dim() == 3,
              "q must be CUDA [M, H, 128] or [M, 1, H, 128]");
  TORCH_CHECK(q_3d.scalar_type() == at::kFloat8_e4m3fn || q_3d.scalar_type() == at::kByte,
              "q must be float8_e4m3fn (or raw uint8 view)");
  TORCH_CHECK(q_3d.size(2) == kHeadDim && q_3d.stride(2) == 1,
              "q must have head_dim=128 with contiguous last dim");
  TORCH_CHECK(topk > 0 && topk <= kFusedTopkMax,
              "sparse_mqa_indexer_paged_splitk_bf16_topk_slots_sm120 requires 0 < topk <= 2048, got ",
              topk);

  const int64_t M = q_3d.size(0);
  const int64_t eff_heads = (num_heads > 0) ? num_heads : q_3d.size(1);
  TORCH_CHECK(eff_heads == 4 || eff_heads == 8 || eff_heads == 16,
              "sparse_mqa_indexer_paged_splitk_bf16_topk_slots_sm120 supports num_heads in {4, 8, 16}, got ",
              eff_heads);
  TORCH_CHECK(q_3d.size(1) >= eff_heads,
              "q.size(1) (", q_3d.size(1), ") < num_heads (", eff_heads, ")");

  TORCH_CHECK(weights.is_cuda() && weights.dim() == 2 && weights.scalar_type() == at::kFloat &&
                  weights.size(0) == M && weights.size(1) >= eff_heads && weights.stride(1) == 1,
              "weights must be CUDA float32 [M, >=H] with stride(1)==1");

  int64_t num_pages = k_cache.size(0);
  int64_t kv_page_stride_bytes = 0;
  if (k_cache.dim() == 2) {
    TORCH_CHECK(k_cache.size(1) == kBytesPerPage && k_cache.stride(1) == 1,
                "2D k_cache must have shape [num_pages, 8448] with stride(1)==1");
    kv_page_stride_bytes =
        (num_pages > 1) ? (k_cache.stride(0) * k_cache.element_size()) : kBytesPerPage;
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
              "block_table must be CUDA int32 [B_or_M, max_pages] with stride(1)==1");

  at::Tensor ctx_1d =
      (context_lens.dim() == 2 && context_lens.size(1) == 1) ? context_lens.squeeze(1) : context_lens;
  TORCH_CHECK(ctx_1d.is_cuda() && ctx_1d.dim() == 1 && ctx_1d.scalar_type() == at::kInt &&
                  ctx_1d.size(0) == M && ctx_1d.is_contiguous(),
              "context_lens must be contiguous CUDA int32 [M] or [M, 1]");

  const int32_t* row_to_req_ptr = nullptr;
  bool block_table_per_req = false;
  if (row_to_req.has_value() && row_to_req->defined()) {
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

  c10::cuda::CUDAGuard guard(q_3d.device());
  at::Tensor out;
  if (out_opt.has_value() && out_opt->defined()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.scalar_type() == at::kInt &&
                    out.size(0) == M && out.size(1) == topk && out.stride(1) == 1,
                "out must be CUDA int32 [M, topk] with stride(1)==1");
  } else {
    out = torch::empty({M, topk}, ctx_1d.options().dtype(torch::kInt32));
  }
  const int64_t max_pages = block_table.size(1);
  if (M == 0) return out;
  if (max_pages == 0 || num_pages == 0) {
    out.fill_(-1);
    return out;
  }

  const int64_t score_width = max_pages * kPageSize;
  const int64_t aligned_width = (score_width + 127) & ~127LL;
  const int dev = q_3d.get_device();
  const int sm_count = get_sm_count(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  SplitKWorkspaceView ws = acquire_splitk_decode_workspace(q_3d.device(), M, aligned_width, stream);

  // Select valid K-sharing group size (stays strictly within one request's contiguous rows).
  int64_t eff_group = 1;
  const int64_t max_grp = (eff_heads == 16) ? 2 : 4;
  if (group_rows > 1 && (M % group_rows == 0)) {
    if (group_rows <= max_grp) {
      eff_group = group_rows;
    } else if (max_grp == 4 && (group_rows % 4 == 0)) {
      eff_group = 4;
    } else if (group_rows % 2 == 0) {
      eff_group = 2;
    }
  }

  SplitKPagedScoreHistArgs sargs;
  sargs.q = reinterpret_cast<const uint8_t*>(q_3d.data_ptr());
  sargs.weights = weights.data_ptr<float>();
  sargs.k_cache = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  sargs.block_table = block_table.data_ptr<int32_t>();
  sargs.context_lens = ctx_1d.data_ptr<int32_t>();
  sargs.row_to_req = row_to_req_ptr;
  sargs.scores = ws.scores;
  sargs.global_hist = ws.global_hist;
  sargs.q_stride_row = q_3d.stride(0);
  sargs.q_stride_head = q_3d.stride(1);
  sargs.w_stride_row = weights.stride(0);
  sargs.kv_page_stride_bytes = kv_page_stride_bytes;
  sargs.pt_stride_row = block_table.stride(0);
  sargs.scores_stride_row = aligned_width;
  sargs.num_rows = static_cast<int32_t>(M);
  sargs.num_pages = static_cast<int32_t>(num_pages);
  sargs.max_pages = static_cast<int32_t>(max_pages);
  sargs.score_width = static_cast<int32_t>(score_width);
  sargs.topk = static_cast<int32_t>(topk);
  sargs.group_rows = static_cast<int32_t>(eff_group);
  sargs.block_table_per_req = block_table_per_req;
  sargs.use_pdl = pdl;
  sargs.l2_stream = sm120_l2_stream_enabled();

  // Stage 1: 188-SM Split-K Paged FP8 TC Score + 11-Bit MSB Histogram
  if (eff_heads == 4) {
    if (eff_group == 1) {
      dispatch_splitk_score_hist<4, 1>(sargs, sm_count, stream);
    } else if (eff_group == 2) {
      dispatch_splitk_score_hist<4, 2>(sargs, sm_count, stream);
    } else {
      dispatch_splitk_score_hist<4, 4>(sargs, sm_count, stream);
    }
  } else if (eff_heads == 8) {
    if (eff_group == 1) {
      dispatch_splitk_score_hist<8, 1>(sargs, sm_count, stream);
    } else if (eff_group == 2) {
      dispatch_splitk_score_hist<8, 2>(sargs, sm_count, stream);
    } else {
      dispatch_splitk_score_hist<8, 4>(sargs, sm_count, stream);
    }
  } else {
    if (eff_group == 1) {
      dispatch_splitk_score_hist<16, 1>(sargs, sm_count, stream);
    } else {
      dispatch_splitk_score_hist<16, 2>(sargs, sm_count, stream);
    }
  }

  SplitKTopkArgs targs;
  targs.scores = ws.scores;
  targs.block_table = block_table.data_ptr<int32_t>();
  targs.context_lens = ctx_1d.data_ptr<int32_t>();
  targs.row_to_req = row_to_req_ptr;
  targs.global_hist = ws.global_hist;
  targs.meta = ws.meta;
  targs.cand_keys = ws.cand_keys;
  targs.cand_pos = ws.cand_pos;
  targs.out_slots = out.data_ptr<int32_t>();
  targs.scores_stride_row = aligned_width;
  targs.pt_stride_row = block_table.stride(0);
  targs.out_stride_row = out.stride(0);
  targs.num_rows = static_cast<int32_t>(M);
  targs.score_width = static_cast<int32_t>(score_width);
  targs.topk = static_cast<int32_t>(topk);
  targs.block_table_per_req = block_table_per_req;
  targs.emit_slots = emit_slots;
  targs.use_pdl = pdl;

  // Stage 2: 1-CTA/row 2048-bin histogram pivot search (+ fast-path emit when ctx_len <= topk)
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(M), 1u, 1u),
      dim3(256u, 1u, 1u),
      0,
      pdl,
      splitk_hist_pivot_kernel,
      targs);

  // Stage 3: 188-SM Split-K L2-evict-first emit (> pivot) + pivot candidate compaction
  const int emit_splits = std::min(48, std::max(1, sm_count / static_cast<int>(M)));
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(emit_splits), static_cast<uint32_t>(M), 1u),
      dim3(256u, 1u, 1u),
      0,
      pdl,
      splitk_emit_topk_slots_kernel,
      targs);

  // Stage 3b: 1-CTA/row exact 11+10-bit secondary tiebreak on pivot-bin candidates
  launch_with_pdl(
      stream,
      dim3(static_cast<uint32_t>(M), 1u, 1u),
      dim3(256u, 1u, 1u),
      0,
      pdl,
      splitk_refine_pivot_kernel,
      targs);

  return out;
}
