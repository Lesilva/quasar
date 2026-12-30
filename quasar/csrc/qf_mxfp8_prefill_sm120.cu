// SPDX-License-Identifier: Apache-2.0
// Quasar: SM120/SM121 AOT CUDA Native Hardware MXFP8 Prefill GEMM (`128x256` & `128x128`
// Hybrid DP + Tail Stream-K, PDL, Zero-BF16 Pre-Quantized & Fused `clamped_relu2`).
//
// Targets Blackwell RTX PRO 6000 (SM120a, 188 SMs) & DGX Spark (SM121a) prefill shapes
// (M >= 128, e.g. M in {256, 512, 1024, 2048, 4096, 8192}) for Mistral 5 / NemoChonk-Nano-95B
// dense projections (`fc1_latent_proj [768, 3072]`, `fc2_latent_proj [3072, 768]`,
// `shared_up [4096, 3072]`, `shared_down [3072, 4096]`, `dense_up [9216, 3072]`,
// `dense_down [3072, 9216]`, `qkv_proj [4608, 3072]`, `o_proj [3072, 4096]`, `wq_b [512, 3072]`).
//
// Key SM120/SM121 Microarchitecture:
//   - Native SM120 block-scaled Tensor Core:
//     `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`
//     directly consuming canonical row-major `(a_fp8 [M, K], a_sf [M, K/32])` and
//     `(w_fp8 [N, K], w_sf [N, K/32])` with ZERO weight repacking and ZERO extra weight VRAM.
//   - Two tuned CTA geometries (`256` threads = `2 x 4` warps, `BK = 64`, 3-stage `cp.async.cg`):
//       1) `128 x 256 x 64` (75.0 KiB SMEM, 1 CTA/SM, 0 spills): primary prefill tile for
//          `M >= 256, N >= 768`, maximizing A/B L2 reuse.
//       2) `128 x 128 x 64` (50.0 KiB SMEM, 1 CTA/SM, 0 spills): narrow-N / small-M tile
//          for `N < 768` (e.g. `wq_b [512, 3072]`) or `M < 256`.
//   - Bank-conflict-free 64B-row XOR swizzle (`col16 ^ ((row >> 1) & 3)`) for both `cp.async.cg`
//     and `ldmatrix.sync.aligned.m8n8.x4.shared.b16`.
//   - Hybrid DP + 2-Wave Tail Stream-K on `sm_count` SMs (`188` on RTX PRO 6000):
//     eliminates orphan tail waves such as `384 = 2*188 + 8` tiles on all `N=3072` GEMMs
//     (`fc2_latent`, `o_proj`, `shared_down`, `dense_down`) with self-cleaning GPU release/acquire
//     flags (ZERO `cudaMemset`, ZERO atomic races, 100% deterministic & CUDA-Graph safe).
//   - Coalesced 128-bit `uint4` epilogue reusing freed `s_A` SMEM with optional `L2::evict_first`
//     streaming stores (`st.global.cs.v4.u32` for outputs >= 64 MiB), optional bias (`bf16`/`fp32`),
//     and exact NaN-safe fused BF16 `clamped_relu2(y, clamp_limit)`.
//   - Fast SM120 vectorized `qf_mxfp8_quantize_bf16_sm120` (for both BF16 activations and
//     post-load GPU quantization of BF16 `fc1/fc2_latent_proj` weights).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <tuple>

namespace qf_mxfp8_prefill_sm120 {

namespace {

using bf16 = __nv_bfloat16;

constexpr int kMaxDevices = 16;
constexpr int kThreads = 256;
constexpr int kWarps = 8;
constexpr int kWarpsM = 2;
constexpr int kWarpsN = 4;
constexpr int kBK = 64;
constexpr int kStages = 3;

inline int get_sm_count(int dev) {
  static int s_sm_counts[kMaxDevices] = {};
  if (dev >= 0 && dev < kMaxDevices && s_sm_counts[dev] > 0) {
    return s_sm_counts[dev];
  }
  int sms = 188;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (sms <= 0) sms = 128;
  if (dev >= 0 && dev < kMaxDevices) {
    s_sm_counts[dev] = sms;
  }
  return sms;
}

// ============================================================================
// SM120 / SM121 Low-Level PTX Primitives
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

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int swizzle_64b(int row, int col16) {
  return col16 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ void cp_async_cg_16b_full(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr)
               : "memory");
#else
  (void)smem_addr;
  (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cp_async_cg_16b(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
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
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  (void)addr;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

template <int kBidA, int kBidB>
__device__ __forceinline__ void mma_mxf8f6f4_e4m3_e4m3(
    float (&d)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr uint16_t bidA = static_cast<uint16_t>(kBidA);
  constexpr uint16_t bidB = static_cast<uint16_t>(kBidB);
  constexpr uint16_t tid0 = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"(bidA), "h"(tid0),
        "r"(sfb), "h"(bidB), "h"(tid0));
#else
  (void)d;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.u32 [%0], %1;\n" : : "l"(ptr), "r"(val) : "memory");
#else
  __threadfence();
  *ptr = val;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t val;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(val) : "l"(ptr) : "memory");
  return val;
#else
  return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

template <bool kStreamStore>
__device__ __forceinline__ void store_u4_gmem(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if constexpr (kStreamStore) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
    return;
  }
#endif
  *reinterpret_cast<uint4*>(ptr) = v;
}

__device__ __forceinline__ float low_bf16(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_bf16(uint32_t pair) {
  return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
  return out;
#else
  return static_cast<uint16_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
#endif
}

// Exact OCP MXFP8 block-32 UE8M0 scale selection (matching qf_mxfp8_gemv.cu).
__device__ __forceinline__ void compute_ue8m0_e4m3_scale(
    float amax, uint8_t& sf_u8, float& inv_scale) {
  const bool nonzero = (amax > 1e-30f);
  const float ratio = (nonzero ? amax : 1.0f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(ratio);
  uint32_t exp_u = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
  exp_u = (exp_u < 1u) ? 1u : ((exp_u > 253u) ? 253u : exp_u);
  sf_u8 = static_cast<uint8_t>(nonzero ? exp_u : 127u);
  inv_scale = nonzero ? __uint_as_float((254u - exp_u) << 23) : 0.0f;
}

__device__ __forceinline__ void bf16x8_to_mxfp8x8_blk32(
    const uint4& raw, uint2& out_q, uint8_t& sf_u8) {
  const uint32_t a0 = raw.x & 0x7fff7fffu;
  const uint32_t a1 = raw.y & 0x7fff7fffu;
  const uint32_t a2 = raw.z & 0x7fff7fffu;
  const uint32_t a3 = raw.w & 0x7fff7fffu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t m01, m23, m;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(m01) : "r"(a0), "r"(a1));
  asm("max.bf16x2 %0, %1, %2;" : "=r"(m23) : "r"(a2), "r"(a3));
  asm("max.bf16x2 %0, %1, %2;" : "=r"(m) : "r"(m01), "r"(m23));
  float amax = fmaxf(low_bf16(m), high_bf16(m));
#else
  float amax = fmaxf(
      fmaxf(fmaxf(low_bf16(a0), high_bf16(a0)), fmaxf(low_bf16(a1), high_bf16(a1))),
      fmaxf(fmaxf(low_bf16(a2), high_bf16(a2)), fmaxf(low_bf16(a3), high_bf16(a3))));
#endif
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

  float inv_scale;
  compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);

  const uint16_t q01 = cvt_f32x2_to_e4m3x2(low_bf16(raw.x) * inv_scale, high_bf16(raw.x) * inv_scale);
  const uint16_t q23 = cvt_f32x2_to_e4m3x2(low_bf16(raw.y) * inv_scale, high_bf16(raw.y) * inv_scale);
  const uint16_t q45 = cvt_f32x2_to_e4m3x2(low_bf16(raw.z) * inv_scale, high_bf16(raw.z) * inv_scale);
  const uint16_t q67 = cvt_f32x2_to_e4m3x2(low_bf16(raw.w) * inv_scale, high_bf16(raw.w) * inv_scale);
  out_q.x = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
  out_q.y = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);
}

__device__ __forceinline__ float load_bias_f32(
    const void* __restrict__ bias, int n_idx, bool bias_fp32) {
  if (bias == nullptr) return 0.0f;
  if (bias_fp32) return reinterpret_cast<const float*>(bias)[n_idx];
  return __bfloat162float(reinterpret_cast<const bf16*>(bias)[n_idx]);
}

__device__ __forceinline__ float apply_clamped_relu2_if(
    float val, float clamp_limit, float inv_clamp_limit) {
  if (__builtin_expect(clamp_limit <= 0.0f, 1)) return val;
  const float x = __bfloat162float(__float2bfloat16_rn(val));
  if (x <= 0.0f) return 0.0f;
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp_limit));
  const float c = __bfloat162float(__float2bfloat16_rn(clamp_limit * t));
  return c * c;
}

template <typename KernelFn, typename... Args>
inline void launch_pdl_smem(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    bool use_pdl,
    KernelFn fn,
    Args... args) {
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
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
  } else {
    fn<<<grid, block, smem_bytes, stream>>>(args...);
    C10_CUDA_CHECK(cudaGetLastError());
  }
}

// ============================================================================
// Persistent Per-Device, Per-Stream Stream-K & Quant Workspace (Multi-Stream &
// CUDA-Graph Safe — safe under concurrent QUASAR_MISTRAL5_STREAM_OVERLAP=1!)
// ============================================================================

constexpr int kMaxStreamSlots = 8;

struct PrefillWorkspace {
  cudaStream_t stream = nullptr;
  bool in_use = false;
  float* sk_partials = nullptr;
  size_t sk_partials_bytes = 0;
  uint32_t* sk_flags = nullptr;
  int sk_flags_cap = 0;
  uint8_t* xq_buf = nullptr;
  size_t xq_bytes = 0;
  uint8_t* xsf_buf = nullptr;
  size_t xsf_bytes = 0;
};

PrefillWorkspace g_ws[kMaxDevices][kMaxStreamSlots];

PrefillWorkspace* find_or_claim_ws(int dev, cudaStream_t stream) {
  if (dev < 0 || dev >= kMaxDevices) return nullptr;
  for (int i = 0; i < kMaxStreamSlots; ++i) {
    if (g_ws[dev][i].in_use && g_ws[dev][i].stream == stream) {
      return &g_ws[dev][i];
    }
  }
  for (int i = 0; i < kMaxStreamSlots; ++i) {
    if (!g_ws[dev][i].in_use) {
      g_ws[dev][i].in_use = true;
      g_ws[dev][i].stream = stream;
      return &g_ws[dev][i];
    }
  }
  return nullptr;
}

PrefillWorkspace* ensure_sk_workspace(
    int dev, int sm_count, int max_bm, int max_bn, cudaStream_t stream) {
  PrefillWorkspace* ws = find_or_claim_ws(dev, stream);
  if (ws == nullptr) return nullptr;
  const size_t need_partials =
      static_cast<size_t>(sm_count) * static_cast<size_t>(max_bm) * static_cast<size_t>(max_bn) *
      sizeof(float);
  if (ws->sk_partials_bytes >= need_partials && ws->sk_flags_cap >= sm_count) {
    return ws;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return nullptr;
  }
  if (ws->sk_partials_bytes < need_partials) {
    if (ws->sk_partials != nullptr) cudaFree(ws->sk_partials);
    ws->sk_partials = nullptr;
    ws->sk_partials_bytes = 0;
    if (cudaMalloc(&ws->sk_partials, need_partials) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    ws->sk_partials_bytes = need_partials;
  }
  if (ws->sk_flags_cap < sm_count) {
    if (ws->sk_flags != nullptr) cudaFree(ws->sk_flags);
    ws->sk_flags = nullptr;
    ws->sk_flags_cap = 0;
    const size_t fbytes = static_cast<size_t>(sm_count) * sizeof(uint32_t);
    if (cudaMalloc(&ws->sk_flags, fbytes) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    C10_CUDA_CHECK(cudaMemsetAsync(ws->sk_flags, 0, fbytes, stream));
    ws->sk_flags_cap = sm_count;
  }
  return ws;
}

PrefillWorkspace* ensure_quant_workspace(
    int dev, size_t need_xq, size_t need_xsf, cudaStream_t stream) {
  PrefillWorkspace* ws = find_or_claim_ws(dev, stream);
  if (ws == nullptr) return nullptr;
  if (ws->xq_bytes >= need_xq && ws->xsf_bytes >= need_xsf) {
    return ws;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return nullptr;
  }
  if (ws->xq_bytes < need_xq) {
    if (ws->xq_buf != nullptr) cudaFree(ws->xq_buf);
    ws->xq_buf = nullptr;
    ws->xq_bytes = 0;
    if (cudaMalloc(&ws->xq_buf, need_xq) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    ws->xq_bytes = need_xq;
  }
  if (ws->xsf_bytes < need_xsf) {
    if (ws->xsf_buf != nullptr) cudaFree(ws->xsf_buf);
    ws->xsf_buf = nullptr;
    ws->xsf_bytes = 0;
    if (cudaMalloc(&ws->xsf_buf, need_xsf) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    ws->xsf_bytes = need_xsf;
  }
  return ws;
}

// ============================================================================
// Kernel 1: Vectorized SM120 BF16 -> Canonical MXFP8 (E4M3 + UE8M0 Block-32)
// ============================================================================
//
// Each 4-lane quarter-warp quantizes one 32-element block (64B BF16 -> 32B E4M3 + 1B UE8M0).
// 256 threads/CTA = 64 blocks = 2048 elements/CTA. Near-peak HBM3e bandwidth (~1.5+ TB/s).

__global__ void __launch_bounds__(256, 4)
qf_mxfp8_quantize_bf16_kernel(
    const bf16* __restrict__ x,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xsf,
    int64_t x_stride,
    int64_t xq_stride,
    int64_t xsf_stride,
    int32_t M,
    int32_t num_blocks,
    bool use_pdl) {
  const int tid = static_cast<int>(threadIdx.x);
  const int q_in_cta = tid >> 2;  // 0..63 blocks per CTA
  const int t = tid & 3;          // 0..3 (8 BF16s = 16B per lane)
  const int64_t total_blocks = static_cast<int64_t>(M) * static_cast<int64_t>(num_blocks);
  const int64_t blk_stride = static_cast<int64_t>(gridDim.x) * 64;

  pdl_wait(use_pdl);

  for (int64_t gblk = static_cast<int64_t>(blockIdx.x) * 64 + q_in_cta;
       gblk < total_blocks;
       gblk += blk_stride) {
    const int64_t row = gblk / num_blocks;
    const int64_t blk = gblk - row * num_blocks;
    const uint4 raw = *reinterpret_cast<const uint4*>(
        x + row * x_stride + blk * 32 + t * 8);
    uint2 q8;
    uint8_t sf_u8;
    bf16x8_to_mxfp8x8_blk32(raw, q8, sf_u8);
    *reinterpret_cast<uint2*>(xq + row * xq_stride + blk * 32 + t * 8) = q8;
    if (t == 0) {
      xsf[row * xsf_stride + blk] = sf_u8;
    }
  }

  pdl_trigger(use_pdl);
}

// ============================================================================
// Kernel 2: SM120 Native `mxf8f6f4` Prefill GEMM (`128x256x64` & `128x128x64`)
//           with Hybrid DP + 2-Wave Tail Stream-K & Coalesced Epilogue
// ============================================================================

struct PrefillGemmArgs {
  const uint8_t* a_fp8;
  const uint8_t* a_sf;
  const uint8_t* w_fp8;
  const uint8_t* w_sf;
  const void* bias;
  void* out;
  float* sk_partials;
  uint32_t* sk_flags;
  int64_t a_stride;
  int64_t a_sf_stride;
  int64_t w_stride;
  int64_t w_sf_stride;
  int64_t out_stride;
  int32_t M;
  int32_t N;
  int32_t K;
  int32_t tiles_m;
  int32_t tiles_n;
  int32_t group_m;
  int32_t dp_tiles;
  int32_t sk_tiles;
  int32_t k_iters;
  int32_t sm_count;
  float clamp_limit;
  float inv_clamp_limit;
  bool bias_fp32;
  bool out_fp32;
  bool use_pdl;
};

template <int kBM, int kBN>
constexpr size_t prefill_smem_bytes() {
  constexpr size_t kABytes = static_cast<size_t>(kStages) * kBM * kBK;
  constexpr size_t kBBytes = static_cast<size_t>(kStages) * kBN * kBK;
  constexpr size_t kSfaBytes = ((static_cast<size_t>(kStages) * kBM * 2 + 127u) & ~127u);
  constexpr size_t kSfbBytes = ((static_cast<size_t>(kStages) * kBN * 2 + 127u) & ~127u);
  return kABytes + kBBytes + kSfaBytes + kSfbBytes;
}

template <int kBM, int kBN, bool kUseStreamK, bool kStreamStore>
__global__ void __launch_bounds__(kThreads, 1)
qf_mxfp8_prefill_gemm_kernel(const __grid_constant__ PrefillGemmArgs args) {
  static_assert(kBM == 128 && (kBN == 128 || kBN == 256), "Supported tiles: 128x256, 128x128");
  constexpr int kWarpM = kBM / kWarpsM;       // 64
  constexpr int kWarpN = kBN / kWarpsN;       // 64 or 32
  constexpr int kMmaM = kWarpM / 16;          // 4
  constexpr int kMmaN = kWarpN / 8;           // 8 or 4
  constexpr int kMmaNPairs = kMmaN / 2;       // 4 or 2
  constexpr int kStageABytes = kBM * kBK;     // 8192 B
  constexpr int kStageBBytes = kBN * kBK;     // 16384 B or 8192 B
  constexpr int kBLoadsPerThr = kBN / 64;     // 4 or 2
  constexpr int kEpStrideU32 = (kWarpN / 2) + 1;  // 33 or 17 uint32s/row (bank-conflict-free)

  const int tid = static_cast<int>(threadIdx.x);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int grid_ctas = static_cast<int>(gridDim.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..1
  const int warp_n = warp & 3;   // 0..3
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* s_a = smem_raw;
  uint8_t* s_b = s_a + kStages * kStageABytes;
  uint16_t* s_sfa = reinterpret_cast<uint16_t*>(s_b + kStages * kStageBBytes);
  constexpr size_t kSfaBytesAligned = ((static_cast<size_t>(kStages) * kBM * 2 + 127u) & ~127u);
  uint16_t* s_sfb = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(s_sfa) + kSfaBytesAligned);

  const uint32_t s_a_base = smem_u32(s_a);
  const uint32_t s_b_base = smem_u32(s_b);

  // Precompute cp.async SMEM offsets for A (2x16B/thread) and B (2 or 4 x 16B/thread).
  const int cp_row0 = tid >> 2;  // 0..63
  const int cp_col16 = tid & 3;  // 0..3
  const int cp_byte_col = cp_col16 * 16;
  const uint32_t cp_dst_r0 =
      static_cast<uint32_t>(cp_row0 * kBK + swizzle_64b(cp_row0, cp_col16) * 16);
  const uint32_t cp_dst_r64 =
      static_cast<uint32_t>((cp_row0 + 64) * kBK + swizzle_64b(cp_row0 + 64, cp_col16) * 16);
  const uint32_t cp_dst_r128 =
      static_cast<uint32_t>((cp_row0 + 128) * kBK + swizzle_64b(cp_row0 + 128, cp_col16) * 16);
  const uint32_t cp_dst_r192 =
      static_cast<uint32_t>((cp_row0 + 192) * kBK + swizzle_64b(cp_row0 + 192, cp_col16) * 16);

  // Precompute ldmatrix.x4 SMEM offsets for A (k_sub=0,1) and B (k_sub=0,1).
  uint32_t ldm_a_off[2][kMmaM];
  uint32_t ldm_b_off[2][kMmaNPairs];
  {
    const int a_r_in_tile = lane & 15;
    const int a_hi = lane >> 4;
    const int b_r_in_pair = ((lane & 16) >> 1) + (lane & 7);
    const int b_hi = (lane >> 3) & 1;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int mi = 0; mi < kMmaM; ++mi) {
        const int r = warp_m * kWarpM + mi * 16 + a_r_in_tile;
        ldm_a_off[ks][mi] =
            static_cast<uint32_t>(r * kBK + swizzle_64b(r, ks * 2 + a_hi) * 16);
      }
#pragma unroll
      for (int np = 0; np < kMmaNPairs; ++np) {
        const int r = warp_n * kWarpN + np * 16 + b_r_in_pair;
        ldm_b_off[ks][np] =
            static_cast<uint32_t>(r * kBK + swizzle_64b(r, ks * 2 + b_hi) * 16);
      }
    }
  }

  pdl_wait(args.use_pdl);

  // Map linear tile_idx to L2-swizzled (m_base, n_base).
  auto decode_tile = [&](int tile_idx, int& m_base, int& n_base) __attribute__((always_inline)) {
    const int tiles_per_grp = args.group_m * args.tiles_n;
    const int grp_id = tile_idx / tiles_per_grp;
    const int first_tm = grp_id * args.group_m;
    const int cur_grp_m = min(args.group_m, args.tiles_m - first_tm);
    const int in_grp = tile_idx - grp_id * tiles_per_grp;
    const int tm = first_tm + (in_grp % cur_grp_m);
    const int tn = in_grp / cur_grp_m;
    m_base = tm * kBM;
    n_base = tn * kBN;
  };

  // Run the 3-stage SM120 mxf8f6f4 mainloop over K-tiles [k_lo, k_hi) into acc.
  auto run_mainloop = [&](int m_base, int n_base, int k_lo, int k_hi, float (&acc)[kMmaM][kMmaN][4])
      __attribute__((always_inline)) {
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
      for (int ni = 0; ni < kMmaN; ++ni) {
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;
      }
    }
    const int steps = k_hi - k_lo;
    if (steps <= 0) return;

    const bool full_m = (m_base + kBM <= args.M);
    const bool full_n = (n_base + kBN <= args.N);

    auto issue_stage = [&](int kt, int stage_idx) __attribute__((always_inline)) {
      const uint32_t sa_dst = s_a_base + static_cast<uint32_t>(stage_idx * kStageABytes);
      const uint32_t sb_dst = s_b_base + static_cast<uint32_t>(stage_idx * kStageBBytes);
      const int64_t k_byte_off = static_cast<int64_t>(kt) * kBK + cp_byte_col;
      const int64_t k_sf_off = static_cast<int64_t>(kt) * 2;

      // Load A (128 x 64 B)
      if (full_m) {
        const uint8_t* a0 = args.a_fp8 + static_cast<int64_t>(m_base + cp_row0) * args.a_stride + k_byte_off;
        cp_async_cg_16b_full(sa_dst + cp_dst_r0, a0);
        cp_async_cg_16b_full(sa_dst + cp_dst_r64, a0 + static_cast<int64_t>(64) * args.a_stride);
      } else {
        const int r0 = m_base + cp_row0;
        const int r1 = r0 + 64;
        cp_async_cg_16b(
            sa_dst + cp_dst_r0,
            (r0 < args.M) ? (args.a_fp8 + static_cast<int64_t>(r0) * args.a_stride + k_byte_off) : args.a_fp8,
            (r0 < args.M) ? 16 : 0);
        cp_async_cg_16b(
            sa_dst + cp_dst_r64,
            (r1 < args.M) ? (args.a_fp8 + static_cast<int64_t>(r1) * args.a_stride + k_byte_off) : args.a_fp8,
            (r1 < args.M) ? 16 : 0);
      }

      // Load B (kBN x 64 B)
      if (full_n) {
        const uint8_t* b0 = args.w_fp8 + static_cast<int64_t>(n_base + cp_row0) * args.w_stride + k_byte_off;
        cp_async_cg_16b_full(sb_dst + cp_dst_r0, b0);
        cp_async_cg_16b_full(sb_dst + cp_dst_r64, b0 + static_cast<int64_t>(64) * args.w_stride);
        if constexpr (kBLoadsPerThr == 4) {
          cp_async_cg_16b_full(sb_dst + cp_dst_r128, b0 + static_cast<int64_t>(128) * args.w_stride);
          cp_async_cg_16b_full(sb_dst + cp_dst_r192, b0 + static_cast<int64_t>(192) * args.w_stride);
        }
      } else {
        const int r0 = n_base + cp_row0;
        const int r1 = r0 + 64;
        cp_async_cg_16b(
            sb_dst + cp_dst_r0,
            (r0 < args.N) ? (args.w_fp8 + static_cast<int64_t>(r0) * args.w_stride + k_byte_off) : args.w_fp8,
            (r0 < args.N) ? 16 : 0);
        cp_async_cg_16b(
            sb_dst + cp_dst_r64,
            (r1 < args.N) ? (args.w_fp8 + static_cast<int64_t>(r1) * args.w_stride + k_byte_off) : args.w_fp8,
            (r1 < args.N) ? 16 : 0);
        if constexpr (kBLoadsPerThr == 4) {
          const int r2 = r0 + 128;
          const int r3 = r0 + 192;
          cp_async_cg_16b(
              sb_dst + cp_dst_r128,
              (r2 < args.N) ? (args.w_fp8 + static_cast<int64_t>(r2) * args.w_stride + k_byte_off) : args.w_fp8,
              (r2 < args.N) ? 16 : 0);
          cp_async_cg_16b(
              sb_dst + cp_dst_r192,
              (r3 < args.N) ? (args.w_fp8 + static_cast<int64_t>(r3) * args.w_stride + k_byte_off) : args.w_fp8,
              (r3 < args.N) ? 16 : 0);
        }
      }
      cp_async_commit();

      // Load 2-byte UE8M0 scale pairs (k_sub=0,1) for A and B into SMEM.
      uint16_t* sfa_st = s_sfa + stage_idx * kBM;
      uint16_t* sfb_st = s_sfb + stage_idx * kBN;
      if (tid < kBM) {
        const int r = m_base + tid;
        sfa_st[tid] =
            (r < args.M)
                ? __ldg(reinterpret_cast<const uint16_t*>(
                      args.a_sf + static_cast<int64_t>(r) * args.a_sf_stride + k_sf_off))
                : static_cast<uint16_t>(0x7f7fu);
      }
      if (tid < kBN) {
        const int r = n_base + tid;
        sfb_st[tid] =
            (r < args.N)
                ? __ldg(reinterpret_cast<const uint16_t*>(
                      args.w_sf + static_cast<int64_t>(r) * args.w_sf_stride + k_sf_off))
                : static_cast<uint16_t>(0x7f7fu);
      }
    };

    // Prime first (kStages - 1) = 2 stages.
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
      if (s < steps) {
        issue_stage(k_lo + s, s);
      } else {
        cp_async_commit();
      }
    }

    int cur_stage = 0;
    for (int st = 0; st < steps; ++st) {
      cp_async_wait<kStages - 2>();
      __syncthreads();

      const int pf_st = st + (kStages - 1);
      int pf_stage = cur_stage + (kStages - 1);
      if (pf_stage >= kStages) pf_stage -= kStages;
      if (pf_st < steps) {
        issue_stage(k_lo + pf_st, pf_stage);
      } else {
        cp_async_commit();
      }

      const uint32_t sa_cur = s_a_base + static_cast<uint32_t>(cur_stage * kStageABytes);
      const uint32_t sb_cur = s_b_base + static_cast<uint32_t>(cur_stage * kStageBBytes);
      const uint16_t* sfa_cur = s_sfa + cur_stage * kBM;
      const uint16_t* sfb_cur = s_sfb + cur_stage * kBN;

      // Load UE8M0 scale pairs into registers (reused across both k_sub=0 and k_sub=1!).
      uint32_t sfa[kMmaM];
#pragma unroll
      for (int mi = 0; mi < kMmaM; ++mi) {
        const int r = warp_m * kWarpM + mi * 16 + g + ((t & 1) ? 8 : 0);
        sfa[mi] = static_cast<uint32_t>(sfa_cur[r]);
      }
      uint32_t sfb[kMmaNPairs];
#pragma unroll
      for (int np = 0; np < kMmaNPairs; ++np) {
        const int r0 = warp_n * kWarpN + (2 * np) * 8 + g;
        sfb[np] = static_cast<uint32_t>(sfb_cur[r0]) |
                  (static_cast<uint32_t>(sfb_cur[r0 + 8]) << 16);
      }

      // k_sub = 0 (first 32 K-elements)
      {
        uint32_t af[kMmaM][4];
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
          ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], sa_cur + ldm_a_off[0][mi]);
        }
#pragma unroll
        for (int np = 0; np < kMmaNPairs; ++np) {
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, sb_cur + ldm_b_off[0][np]);
#pragma unroll
          for (int mi = 0; mi < kMmaM; ++mi) {
            mma_mxf8f6f4_e4m3_e4m3<0, 0>(
                acc[mi][2 * np], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0_0, b1_0, sfa[mi], sfb[np]);
            mma_mxf8f6f4_e4m3_e4m3<0, 2>(
                acc[mi][2 * np + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0_1, b1_1, sfa[mi], sfb[np]);
          }
        }
      }

      // k_sub = 1 (second 32 K-elements)
      {
        uint32_t af[kMmaM][4];
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
          ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], sa_cur + ldm_a_off[1][mi]);
        }
#pragma unroll
        for (int np = 0; np < kMmaNPairs; ++np) {
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, sb_cur + ldm_b_off[1][np]);
#pragma unroll
          for (int mi = 0; mi < kMmaM; ++mi) {
            mma_mxf8f6f4_e4m3_e4m3<1, 1>(
                acc[mi][2 * np], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0_0, b1_0, sfa[mi], sfb[np]);
            mma_mxf8f6f4_e4m3_e4m3<1, 3>(
                acc[mi][2 * np + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0_1, b1_1, sfa[mi], sfb[np]);
          }
        }
      }

      ++cur_stage;
      if (cur_stage == kStages) cur_stage = 0;
    }

    cp_async_wait<0>();
    __syncthreads();
  };

  // Coalesced epilogue reusing freed s_A SMEM (0 extra SMEM bytes!):
  // applies optional bias + exact NaN-safe BF16 clamped_relu2, then writes coalesced uint4 BF16
  // (or direct FP32 when out_fp32 == true).
  auto store_epilogue = [&](int m_base, int n_base, const float (&acc)[kMmaM][kMmaN][4])
      __attribute__((always_inline)) {
    const int wm_base = m_base + warp_m * kWarpM;
    const int wn_base = n_base + warp_n * kWarpN;

    if (!args.out_fp32 && ((args.N & 7) == 0) && ((args.out_stride & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(args.out) & 15u) == 0u)) {
      uint32_t* s_ep = reinterpret_cast<uint32_t*>(s_a) + warp * (16 * kEpStrideU32);
      constexpr int kVecsPerRow = kWarpN / 8;  // 8 or 4 uint4s per row
      constexpr int kTotalVecs = 16 * kVecsPerRow;
#pragma unroll
      for (int mi = 0; mi < kMmaM; ++mi) {
        const int r0 = wm_base + mi * 16;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
          const int c0 = wn_base + ni * 8 + t * 2;
          const float b0 = (c0 < args.N) ? load_bias_f32(args.bias, c0, args.bias_fp32) : 0.0f;
          const float b1 = (c0 + 1 < args.N) ? load_bias_f32(args.bias, c0 + 1, args.bias_fp32) : 0.0f;
          const float v0 = apply_clamped_relu2_if(acc[mi][ni][0] + b0, args.clamp_limit, args.inv_clamp_limit);
          const float v1 = apply_clamped_relu2_if(acc[mi][ni][1] + b1, args.clamp_limit, args.inv_clamp_limit);
          const float v2 = apply_clamped_relu2_if(acc[mi][ni][2] + b0, args.clamp_limit, args.inv_clamp_limit);
          const float v3 = apply_clamped_relu2_if(acc[mi][ni][3] + b1, args.clamp_limit, args.inv_clamp_limit);
          const __nv_bfloat162 p0 = __floats2bfloat162_rn(v0, v1);
          const __nv_bfloat162 p1 = __floats2bfloat162_rn(v2, v3);
          s_ep[g * kEpStrideU32 + ni * 4 + t] = *reinterpret_cast<const uint32_t*>(&p0);
          s_ep[(g + 8) * kEpStrideU32 + ni * 4 + t] = *reinterpret_cast<const uint32_t*>(&p1);
        }
        __syncwarp();
        for (int idx = lane; idx < kTotalVecs; idx += 32) {
          const int lr = idx / kVecsPerRow;
          const int vc = idx - lr * kVecsPerRow;
          const int gr = r0 + lr;
          const int gc = wn_base + vc * 8;
          if (gr < args.M && gc < args.N) {
            const uint32_t* src = &s_ep[lr * kEpStrideU32 + vc * 4];
            const uint4 v = make_uint4(src[0], src[1], src[2], src[3]);
            bf16* dst = reinterpret_cast<bf16*>(args.out) + static_cast<int64_t>(gr) * args.out_stride + gc;
            store_u4_gmem<kStreamStore>(dst, v);
          }
        }
        __syncwarp();
      }
      __syncthreads();
    } else {
      // General fallback (FP32 output or unaligned N/stride).
#pragma unroll
      for (int mi = 0; mi < kMmaM; ++mi) {
        const int gr0 = wm_base + mi * 16 + g;
        const int gr1 = gr0 + 8;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
          const int gc0 = wn_base + ni * 8 + t * 2;
          const int gc1 = gc0 + 1;
          const float b0 = (gc0 < args.N) ? load_bias_f32(args.bias, gc0, args.bias_fp32) : 0.0f;
          const float b1 = (gc1 < args.N) ? load_bias_f32(args.bias, gc1, args.bias_fp32) : 0.0f;
          if (gr0 < args.M) {
            if (gc0 < args.N) {
              const float v = apply_clamped_relu2_if(acc[mi][ni][0] + b0, args.clamp_limit, args.inv_clamp_limit);
              const bf16 r = __float2bfloat16_rn(v);
              if (args.out_fp32) {
                reinterpret_cast<float*>(args.out)[static_cast<int64_t>(gr0) * args.out_stride + gc0] =
                    __bfloat162float(r);
              } else {
                reinterpret_cast<bf16*>(args.out)[static_cast<int64_t>(gr0) * args.out_stride + gc0] = r;
              }
            }
            if (gc1 < args.N) {
              const float v = apply_clamped_relu2_if(acc[mi][ni][1] + b1, args.clamp_limit, args.inv_clamp_limit);
              const bf16 r = __float2bfloat16_rn(v);
              if (args.out_fp32) {
                reinterpret_cast<float*>(args.out)[static_cast<int64_t>(gr0) * args.out_stride + gc1] =
                    __bfloat162float(r);
              } else {
                reinterpret_cast<bf16*>(args.out)[static_cast<int64_t>(gr0) * args.out_stride + gc1] = r;
              }
            }
          }
          if (gr1 < args.M) {
            if (gc0 < args.N) {
              const float v = apply_clamped_relu2_if(acc[mi][ni][2] + b0, args.clamp_limit, args.inv_clamp_limit);
              const bf16 r = __float2bfloat16_rn(v);
              if (args.out_fp32) {
                reinterpret_cast<float*>(args.out)[static_cast<int64_t>(gr1) * args.out_stride + gc0] =
                    __bfloat162float(r);
              } else {
                reinterpret_cast<bf16*>(args.out)[static_cast<int64_t>(gr1) * args.out_stride + gc0] = r;
              }
            }
            if (gc1 < args.N) {
              const float v = apply_clamped_relu2_if(acc[mi][ni][3] + b1, args.clamp_limit, args.inv_clamp_limit);
              const bf16 r = __float2bfloat16_rn(v);
              if (args.out_fp32) {
                reinterpret_cast<float*>(args.out)[static_cast<int64_t>(gr1) * args.out_stride + gc1] =
                    __bfloat162float(r);
              } else {
                reinterpret_cast<bf16*>(args.out)[static_cast<int64_t>(gr1) * args.out_stride + gc1] = r;
              }
            }
          }
        }
      }
      __syncthreads();
    }
  };

  float acc[kMmaM][kMmaN][4];

  // Phase 1: Zero-overhead persistent Data-Parallel (DP) full waves.
  for (int tile_idx = cta_id; tile_idx < args.dp_tiles; tile_idx += grid_ctas) {
    int m_base, n_base;
    decode_tile(tile_idx, m_base, n_base);
    run_mainloop(m_base, n_base, 0, args.k_iters, acc);
    store_epilogue(m_base, n_base, acc);
  }

  // Phase 2: Deterministic Hybrid Tail Stream-K across all resident SMs (0 atomics, self-cleaning).
  if constexpr (kUseStreamK) {
    if (args.sk_tiles > 0 && cta_id < args.sm_count) {
      const int S = args.sm_count;
      const int total_sk_iters = args.sk_tiles * args.k_iters;
      const int base = total_sk_iters / S;
      const int rem = total_sk_iters % S;
      const int iter_start = cta_id * base + min(cta_id, rem);
      const int iter_end = iter_start + base + (cta_id < rem ? 1 : 0);
      constexpr int64_t kTileFloats = static_cast<int64_t>(kBM) * static_cast<int64_t>(kBN);

      int cur_iter = iter_start;
      while (cur_iter < iter_end) {
        const int sk_idx = cur_iter / args.k_iters;
        const int k_lo = cur_iter - sk_idx * args.k_iters;
        const int k_hi = min(args.k_iters, k_lo + (iter_end - cur_iter));
        const int tile_idx = args.dp_tiles + sk_idx;

        int m_base, n_base;
        decode_tile(tile_idx, m_base, n_base);
        run_mainloop(m_base, n_base, k_lo, k_hi, acc);

        if (k_lo == 0 && k_hi == args.k_iters) {
          // Full tile owned solely by this CTA -> direct epilogue store!
          store_epilogue(m_base, n_base, acc);
        } else if (k_lo > 0) {
          // Non-owning peer slice (happens at most ONCE per CTA, on its very first slice):
          // write register-native partial coalesced to sk_partials[cta_id] and release flag.
          float* dst_p = args.sk_partials + static_cast<int64_t>(cta_id) * kTileFloats;
          int slot = 0;
#pragma unroll
          for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
              dst_p[(slot + 0) * kThreads + tid] = acc[mi][ni][0];
              dst_p[(slot + 1) * kThreads + tid] = acc[mi][ni][1];
              dst_p[(slot + 2) * kThreads + tid] = acc[mi][ni][2];
              dst_p[(slot + 3) * kThreads + tid] = acc[mi][ni][3];
              slot += 4;
            }
          }
          __syncthreads();
          if (tid == 0) {
            st_release_gpu_u32(args.sk_flags + cta_id, 1u);
          }
        } else {
          // Owning slice (k_lo == 0 && k_hi < k_iters): reduce contiguous peers p > cta_id.
          const int tile_iter_end = (sk_idx + 1) * args.k_iters;
          for (int p = cta_id + 1; p < S; ++p) {
            const int p_start = p * base + min(p, rem);
            const int p_end = p_start + base + (p < rem ? 1 : 0);
            if (p_start >= tile_iter_end) break;
            if (p_start == p_end) continue;
            if (tid == 0) {
              while (ld_acquire_gpu_u32(args.sk_flags + p) == 0u) {
              }
            }
            __syncthreads();
            const float* src_p = args.sk_partials + static_cast<int64_t>(p) * kTileFloats;
            int slot = 0;
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
              for (int ni = 0; ni < kMmaN; ++ni) {
                acc[mi][ni][0] += src_p[(slot + 0) * kThreads + tid];
                acc[mi][ni][1] += src_p[(slot + 1) * kThreads + tid];
                acc[mi][ni][2] += src_p[(slot + 2) * kThreads + tid];
                acc[mi][ni][3] += src_p[(slot + 3) * kThreads + tid];
                slot += 4;
              }
            }
            __syncthreads();
            if (tid == 0) {
              // Self-clean flag to 0 after consuming peer p (zero cudaMemset, CUDA-Graph safe!).
              args.sk_flags[p] = 0u;
            }
          }
          store_epilogue(m_base, n_base, acc);
        }

        cur_iter += (k_hi - k_lo);
      }
    }
  }

  pdl_trigger(args.use_pdl);
}

template <int kBM, int kBN, bool kUseStreamK, bool kStreamStore>
void launch_prefill_inst(
    const PrefillGemmArgs& args, int grid_ctas, int dev, cudaStream_t stream) {
  constexpr size_t kSmemBytes = prefill_smem_bytes<kBM, kBN>();
  static bool s_configured[kMaxDevices] = {};
  if (kSmemBytes > 48u * 1024u && (dev < 0 || dev >= kMaxDevices || !s_configured[dev])) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        qf_mxfp8_prefill_gemm_kernel<kBM, kBN, kUseStreamK, kStreamStore>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes)));
    if (dev >= 0 && dev < kMaxDevices) s_configured[dev] = true;
  }
  launch_pdl_smem(
      stream,
      dim3(static_cast<uint32_t>(grid_ctas), 1u, 1u),
      dim3(static_cast<uint32_t>(kThreads), 1u, 1u),
      kSmemBytes,
      args.use_pdl,
      qf_mxfp8_prefill_gemm_kernel<kBM, kBN, kUseStreamK, kStreamStore>,
      args);
}

template <int kBM, int kBN>
void dispatch_prefill_tile(
    PrefillGemmArgs& args,
    bool allow_stream_k,
    bool stream_store,
    int dev,
    int sm_count,
    cudaStream_t stream) {
  const int tiles_m = (args.M + kBM - 1) / kBM;
  const int tiles_n = (args.N + kBN - 1) / kBN;
  const int total_tiles = tiles_m * tiles_n;
  const int k_iters = args.K / kBK;

  args.tiles_m = tiles_m;
  args.tiles_n = tiles_n;
  args.k_iters = k_iters;
  args.sm_count = sm_count;
  args.group_m = std::min(tiles_m, (tiles_n >= 16) ? 8 : 4);

  int dp_tiles = total_tiles;
  int sk_tiles = 0;
  bool use_sk = false;

  if (allow_stream_k && k_iters >= 4 && total_tiles > 0) {
    const int rem = total_tiles % sm_count;
    if (total_tiles < sm_count) {
      // Partial single wave -> full Stream-K across all SMs!
      dp_tiles = 0;
      sk_tiles = total_tiles;
      use_sk = true;
    } else if (rem > 0) {
      // Hybrid DP + Tail Stream-K:
      // Fold last full wave + small tail (rem <= sm_count/2) into 2-wave Stream-K to avoid
      // tiny K-slices (e.g. 384 = 188 DP + 196 SK on 188 SMs); otherwise Stream-K the tail wave.
      if (rem <= sm_count / 2 && total_tiles >= sm_count + rem) {
        sk_tiles = sm_count + rem;
        dp_tiles = total_tiles - sk_tiles;
      } else {
        sk_tiles = rem;
        dp_tiles = total_tiles - rem;
      }
      use_sk = true;
    }
  }

  if (use_sk) {
    PrefillWorkspace* ws = ensure_sk_workspace(dev, sm_count, 128, 256, stream);
    if (ws == nullptr) {
      use_sk = false;
      dp_tiles = total_tiles;
      sk_tiles = 0;
    } else {
      args.sk_partials = ws->sk_partials;
      args.sk_flags = ws->sk_flags;
    }
  }

  args.dp_tiles = dp_tiles;
  args.sk_tiles = sk_tiles;

  const int sk_ctas =
      (dp_tiles == 0) ? std::min(sm_count, std::max(1, sk_tiles * k_iters)) : sm_count;
  const int grid_ctas = use_sk ? sk_ctas : std::min(total_tiles, sm_count);
  if (use_sk) {
    args.sm_count = sk_ctas;
    if (stream_store) launch_prefill_inst<kBM, kBN, true, true>(args, grid_ctas, dev, stream);
    else launch_prefill_inst<kBM, kBN, true, false>(args, grid_ctas, dev, stream);
  } else {
    if (stream_store) launch_prefill_inst<kBM, kBN, false, true>(args, grid_ctas, dev, stream);
    else launch_prefill_inst<kBM, kBN, false, false>(args, grid_ctas, dev, stream);
  }
}

}  // namespace

}  // namespace qf_mxfp8_prefill_sm120

// ============================================================================
// Public PyTorch C++ Entry Points (for bind.cpp / qfuse_ext)
// ============================================================================

bool qf_mxfp8_prefill_prealloc(
    const at::Tensor& like,
    int64_t max_m,
    int64_t max_k) {
  using namespace qf_mxfp8_prefill_sm120;
  if (!like.is_cuda()) return false;
  c10::cuda::CUDAGuard guard(like.device());
  const int dev = like.get_device();
  const int sm_count = get_sm_count(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  bool ok = (ensure_sk_workspace(dev, sm_count, 128, 256, stream) != nullptr);
  if (max_m > 0 && max_k > 0) {
    const size_t need_xq = static_cast<size_t>(max_m) * static_cast<size_t>(max_k);
    const size_t need_xsf = static_cast<size_t>(max_m) * static_cast<size_t>(max_k / 32);
    ok = ok && (ensure_quant_workspace(dev, need_xq, need_xsf, stream) != nullptr);
  }
  return ok;
}

std::tuple<at::Tensor, at::Tensor> qf_mxfp8_quantize_bf16_sm120(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& xq_out_opt,
    const c10::optional<at::Tensor>& xsf_out_opt,
    bool pdl) {
  using namespace qf_mxfp8_prefill_sm120;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1,
              "x must be CUDA BF16 2D [M, K] with stride(1)==1");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(K >= 32 && (K & 31) == 0, "K must be positive multiple of 32, got ", K);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u &&
                  (M <= 1 || (x.stride(0) & 7) == 0),
              "x must be 16-byte aligned (ptr & row stride)");

  c10::cuda::CUDAGuard guard(x.device());
  const int64_t num_blocks = K / 32;
  at::Tensor xq = xq_out_opt.has_value()
                      ? *xq_out_opt
                      : torch::empty({M, K}, x.options().dtype(torch::kFloat8_e4m3fn));
  at::Tensor xsf = xsf_out_opt.has_value()
                       ? *xsf_out_opt
                       : torch::empty({M, num_blocks}, x.options().dtype(torch::kByte));
  TORCH_CHECK(xq.is_cuda() && xq.dim() == 2 && xq.size(0) == M && xq.size(1) == K &&
                  xq.stride(1) == 1 && (xq.scalar_type() == at::kFloat8_e4m3fn || xq.scalar_type() == at::kByte),
              "xq_out shape/dtype mismatch");
  TORCH_CHECK(xsf.is_cuda() && xsf.dim() == 2 && xsf.size(0) == M && xsf.size(1) == num_blocks &&
                  xsf.stride(1) == 1 && xsf.element_size() == 1 &&
                  xsf.scalar_type() != at::kBool && xsf.scalar_type() != at::kChar &&
                  xsf.scalar_type() != at::kFloat8_e4m3fn && xsf.scalar_type() != at::kFloat8_e5m2,
              "xsf_out shape/dtype mismatch");
  if (M == 0) {
    return std::make_tuple(xq, xsf);
  }

  const int dev = x.get_device();
  const int sm_count = get_sm_count(dev);
  const int64_t total_blocks = M * num_blocks;
  const int grid_ctas = static_cast<int>(
      std::min<int64_t>((total_blocks + 63) / 64, static_cast<int64_t>(sm_count) * 8));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  launch_pdl_smem(
      stream,
      dim3(static_cast<uint32_t>(grid_ctas), 1u, 1u),
      dim3(256u, 1u, 1u),
      0,
      pdl,
      qf_mxfp8_quantize_bf16_kernel,
      reinterpret_cast<const bf16*>(x.data_ptr()),
      reinterpret_cast<uint8_t*>(xq.data_ptr()),
      reinterpret_cast<uint8_t*>(xsf.data_ptr()),
      x.stride(0),
      xq.stride(0),
      xsf.stride(0),
      static_cast<int32_t>(M),
      static_cast<int32_t>(num_blocks),
      pdl);

  return std::make_tuple(xq, xsf);
}

at::Tensor qf_mxfp8_prefill_gemm_preq_sm120(
    const at::Tensor& a_fp8,
    const at::Tensor& a_sf,
    const at::Tensor& w_fp8,
    const at::Tensor& w_sf,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& bias_opt,
    bool pdl,
    int64_t variant,
    double clamp_limit) {
  using namespace qf_mxfp8_prefill_sm120;

  TORCH_CHECK(a_fp8.is_cuda() && a_fp8.dim() == 2 && a_fp8.stride(1) == 1 &&
                  (a_fp8.scalar_type() == at::kFloat8_e4m3fn || a_fp8.scalar_type() == at::kByte),
              "a_fp8 must be CUDA 2D [M, K] float8_e4m3fn/uint8 with stride(1)==1");
  TORCH_CHECK(w_fp8.is_cuda() && w_fp8.dim() == 2 && w_fp8.stride(1) == 1 &&
                  (w_fp8.scalar_type() == at::kFloat8_e4m3fn || w_fp8.scalar_type() == at::kByte),
              "w_fp8 must be CUDA 2D [N, K] float8_e4m3fn/uint8 with stride(1)==1");
  const int64_t M = a_fp8.size(0);
  const int64_t K = a_fp8.size(1);
  const int64_t N = w_fp8.size(0);
  TORCH_CHECK(w_fp8.size(1) == K && K >= kBK && (K % kBK) == 0 && N > 0,
              "MXFP8 prefill requires K >= 64, K % 64 == 0, N > 0; got M=", M, " N=", N, " K=", K);
  const int64_t num_blocks = K / 32;
  TORCH_CHECK(a_sf.is_cuda() && a_sf.dim() == 2 && a_sf.size(0) == M && a_sf.size(1) == num_blocks &&
                  a_sf.stride(1) == 1 && a_sf.element_size() == 1 &&
                  a_sf.scalar_type() != at::kBool && a_sf.scalar_type() != at::kChar &&
                  a_sf.scalar_type() != at::kFloat8_e4m3fn && a_sf.scalar_type() != at::kFloat8_e5m2,
              "a_sf must be CUDA [M, K/32] uint8/float8_e8m0fnu");
  TORCH_CHECK(w_sf.is_cuda() && w_sf.dim() == 2 && w_sf.size(0) == N && w_sf.size(1) == num_blocks &&
                  w_sf.stride(1) == 1 && w_sf.element_size() == 1 &&
                  w_sf.scalar_type() != at::kBool && w_sf.scalar_type() != at::kChar &&
                  w_sf.scalar_type() != at::kFloat8_e4m3fn && w_sf.scalar_type() != at::kFloat8_e5m2,
              "w_sf must be CUDA [N, K/32] uint8/float8_e8m0fnu");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a_fp8.data_ptr()) & 15u) == 0u &&
                  (M <= 1 || (a_fp8.stride(0) & 15) == 0) &&
                  (reinterpret_cast<uintptr_t>(w_fp8.data_ptr()) & 15u) == 0u &&
                  (N <= 1 || (w_fp8.stride(0) & 15) == 0),
              "a_fp8 and w_fp8 must be 16-byte aligned (ptr & row stride)");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a_sf.data_ptr()) & 1u) == 0u &&
                  (M <= 1 || (a_sf.stride(0) & 1) == 0) &&
                  (reinterpret_cast<uintptr_t>(w_sf.data_ptr()) & 1u) == 0u &&
                  (N <= 1 || (w_sf.stride(0) & 1) == 0),
              "a_sf and w_sf must be 2-byte aligned (ptr & row stride)");

  const void* bias_ptr = nullptr;
  bool bias_fp32 = false;
  if (bias_opt.has_value()) {
    const auto& b = *bias_opt;
    TORCH_CHECK(b.is_cuda() && b.dim() == 1 && b.size(0) == N && b.is_contiguous() &&
                    (b.scalar_type() == at::kBFloat16 || b.scalar_type() == at::kFloat),
                "bias must be contiguous CUDA [N] bf16/fp32");
    bias_ptr = b.data_ptr();
    bias_fp32 = (b.scalar_type() == at::kFloat);
  }

  c10::cuda::CUDAGuard guard(a_fp8.device());
  at::Tensor out;
  if (out_opt.has_value()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.size(0) == M && out.size(1) == N &&
                    out.stride(1) == 1 &&
                    (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
                "out must be CUDA [M, N] bf16/fp32 with stride(1)==1");
  } else {
    out = torch::empty({M, N}, a_fp8.options().dtype(torch::kBFloat16));
  }
  if (M == 0) {
    return out;
  }

  const int dev = a_fp8.get_device();
  const int sm_count = get_sm_count(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  PrefillGemmArgs args = {};
  args.a_fp8 = reinterpret_cast<const uint8_t*>(a_fp8.data_ptr());
  args.a_sf = reinterpret_cast<const uint8_t*>(a_sf.data_ptr());
  args.w_fp8 = reinterpret_cast<const uint8_t*>(w_fp8.data_ptr());
  args.w_sf = reinterpret_cast<const uint8_t*>(w_sf.data_ptr());
  args.bias = bias_ptr;
  args.out = out.data_ptr();
  args.a_stride = a_fp8.stride(0);
  args.a_sf_stride = a_sf.stride(0);
  args.w_stride = w_fp8.stride(0);
  args.w_sf_stride = w_sf.stride(0);
  args.out_stride = out.stride(0);
  args.M = static_cast<int32_t>(M);
  args.N = static_cast<int32_t>(N);
  args.K = static_cast<int32_t>(K);
  args.clamp_limit = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
  args.inv_clamp_limit = (clamp_limit > 0.0) ? static_cast<float>(1.0 / clamp_limit) : 0.0f;
  args.bias_fp32 = bias_fp32;
  args.out_fp32 = (out.scalar_type() == at::kFloat);
  args.use_pdl = pdl;

  const int64_t out_bytes = M * N * static_cast<int64_t>(args.out_fp32 ? 4 : 2);
  const bool stream_store = (out_bytes >= (64LL << 20));

  bool use_bn256 = (N >= 768 && M >= 256);
  bool allow_sk = true;
  if (variant == 1) {
    use_bn256 = true;
    allow_sk = true;
  } else if (variant == 2) {
    use_bn256 = false;
    allow_sk = true;
  } else if (variant == 3) {
    use_bn256 = true;
    allow_sk = false;
  } else if (variant == 4) {
    use_bn256 = false;
    allow_sk = false;
  }

  if (use_bn256) {
    dispatch_prefill_tile<128, 256>(args, allow_sk, stream_store, dev, sm_count, stream);
  } else {
    dispatch_prefill_tile<128, 128>(args, allow_sk, stream_store, dev, sm_count, stream);
  }

  return out;
}

at::Tensor qf_mxfp8_prefill_gemm_sm120(
    const at::Tensor& x,
    const at::Tensor& w_fp8,
    const at::Tensor& w_sf,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& bias_opt,
    bool pdl,
    int64_t variant,
    double clamp_limit) {
  using namespace qf_mxfp8_prefill_sm120;

  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1,
              "x must be CUDA BF16 [M, K] with stride(1)==1");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  if (M == 0) {
    if (out_opt.has_value()) return *out_opt;
    return torch::empty({0, w_fp8.size(0)}, x.options().dtype(torch::kBFloat16));
  }

  c10::cuda::CUDAGuard guard(x.device());
  const int dev = x.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t num_blocks = K / 32;
  const size_t need_xq = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t need_xsf = static_cast<size_t>(M) * static_cast<size_t>(num_blocks);

  at::Tensor xq, xsf;
  PrefillWorkspace* ws = ensure_quant_workspace(dev, need_xq, need_xsf, stream);
  if (ws != nullptr) {
    xq = torch::from_blob(
        ws->xq_buf, {M, K}, x.options().dtype(torch::kFloat8_e4m3fn));
    xsf = torch::from_blob(
        ws->xsf_buf, {M, num_blocks}, x.options().dtype(torch::kByte));
    qf_mxfp8_quantize_bf16_sm120(x, xq, xsf, pdl);
  } else {
    auto res = qf_mxfp8_quantize_bf16_sm120(x, c10::nullopt, c10::nullopt, pdl);
    xq = std::get<0>(res);
    xsf = std::get<1>(res);
  }

  return qf_mxfp8_prefill_gemm_preq_sm120(
      xq, xsf, w_fp8, w_sf, out_opt, bias_opt, pdl, variant, clamp_limit);
}
