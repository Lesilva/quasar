// SPDX-License-Identifier: Apache-2.0
// Quasar v0.29.0: SM120 AOT CUDA PDL Rowwise-FP8 HyperConnection Layer Boundary Fusion.
//
// Supported shapes (HC=4, M=1..16):
//   - Qwen4-35B-A3B:      H=2048, R=256 (K=8192)
//   - Qwen3.8 Flash-Next: H=2560, R=320 (K=10240)
//   - Qwen4 Flash-Next:   H=3072, R=384 (K=12288)
//
// Key SM120 optimizations (beats BOTH Triton FP8 and SGLang #58344 BF16):
//   1. Native FP16 Tensor-Core MMA (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
//      with hardware 1-instruction FP8->FP16 unpack (`cvt.rn.f16x2.e4m3x2`):
//      eliminates the 4-op FP8->FP16->FP32->BF16 CVT bottleneck (4x fewer CVT ops).
//   2. 32-byte coalesced streaming FP8 loads (`ld.global.L1::no_allocate.L2::256B.v8.b32`):
//      4 lanes span 128 contiguous bytes = 1 full cache line per instruction (2x fewer loads
//      and 2x fewer HBM bytes than BF16).
//   3. Pre-PDL-wait weight load + unpack into FP16 registers in K1 & K2 (zero weight
//      dequant on the post-wait critical path), plus pre-wait inject weight preload & K0 L2
//      prefetch (eliminates serialized inject DRAM stalls).
//   4. Post-reduction rowwise scale multiply (`s_down` / `s_up` applied once per output row).
//   5. 2-kernel fused norm+down path for M=1 (H=2048, 2560) and 3-kernel PDL-overlapped
//      tiled path for M=2..16, with zero global atomics and 100% CUDA Graph capture safety.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <cstdint>

namespace quasar::hc_boundary_fp8 {

namespace {

using bf16 = __nv_bfloat16;
using fp16 = __half;

constexpr int kStreams = 4;
constexpr int kMaxRows = 16;
constexpr int kVecBf16 = 16;       // 16 BF16/FP16 elements = 32 B (1 v8.b32 load)
constexpr int kVecFp8 = 32;        // 32 FP8 elements = 32 B (1 v8.b32 load)
constexpr int kSpan16 = 4 * kVecBf16;   // 64 cols (4 MMA k16 steps)
constexpr int kSpan32 = 4 * kVecFp8;    // 128 cols (8 MMA k16 steps, 1 full 128B cache line)
constexpr int kTileSlices = 16;         // 16 warps = 512 threads for tiled K1
constexpr int kTileDownThreads = kTileSlices * 32;
constexpr int kTileRankRows = 4;        // 4 output rows/CTA -> 64/80/96 CTAs (co-schedules with K0+K2!)
constexpr int kLowMRowsPerBlock = 2;    // 2 output rows/CTA for M=1 fused K1 -> 128/160 CTAs
constexpr int kUpWarps = 4;             // 4 warps = 128 threads for K2 (8 H-cols/CTA)
constexpr int kPrefetchStep = 256;
constexpr float kInvStreams = 0.25f;
constexpr uint32_t kFull = 0xffffffffu;

struct alignas(32) u32x8 {
  uint32_t v[8];
};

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

#if CUDA_VERSION >= 12090
#define QF_HCB_LOAD32(QUAL, r, ptr)                                                                                 \
  asm volatile("ld.global" QUAL ".v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"                                   \
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), \
                 "=r"(r.v[7])                                                                                       \
               : "l"(ptr)                                                                                           \
               : "memory")
#define QF_HCB_STORE32(r, ptr)                                                                                      \
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"                                           \
               :                                                                                                    \
               : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]), "r"(r.v[4]), "r"(r.v[5]),            \
                 "r"(r.v[6]), "r"(r.v[7])                                                                           \
               : "memory")
#else
#define QF_HCB_LOAD32(QUAL, r, ptr)                                                                                 \
  asm volatile("ld.global" QUAL ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                                               \
               "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];"                                                \
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), \
                 "=r"(r.v[7])                                                                                       \
               : "l"(ptr)                                                                                           \
               : "memory")
#define QF_HCB_STORE32(r, ptr)                                                                                      \
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};\n\t"                                                       \
               "st.global.v4.b32 [%0+16], {%5, %6, %7, %8};"                                                        \
               :                                                                                                    \
               : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]), "r"(r.v[4]), "r"(r.v[5]),            \
                 "r"(r.v[6]), "r"(r.v[7])                                                                           \
               : "memory")
#endif

// Coherent 32B streaming load issued before PDL wait so ptxas does not sink it past the wait.
__device__ __forceinline__ u32x8 load32_stream_now(void const* ptr) {
  u32x8 r;
  QF_HCB_LOAD32(".L1::no_allocate.L2::256B", r, ptr);
  return r;
}

__device__ __forceinline__ u32x8 load32_stream_nc(void const* ptr) {
  u32x8 r;
  QF_HCB_LOAD32(".nc.L1::no_allocate.L2::256B", r, ptr);
  return r;
}

// 16B streaming load for R=320 tail chunk in K2.
__device__ __forceinline__ uint4 load16_stream_now(void const* ptr) {
  uint4 r;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr)
               : "memory");
  return r;
}

__device__ __forceinline__ u32x8 load32(void const* ptr) {
  u32x8 r;
  QF_HCB_LOAD32("", r, ptr);
  return r;
}

__device__ __forceinline__ void store32(void* ptr, u32x8 const& r) {
  QF_HCB_STORE32(r, ptr);
}

__device__ __forceinline__ void prefetch_l2(void const* ptr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr) : "memory");
}

__device__ __forceinline__ float low_bf16(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_bf16(uint32_t pair) {
  return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float gate_scale(float dot) {
  return 2.0f / (1.0f + expf(-dot * kInvStreams));
}

template <bool GATE_PARTIAL>
__device__ __forceinline__ float read_gate_dot(float const* __restrict__ gate_in, int m, int stream) {
  if constexpr (GATE_PARTIAL) {
    int const base = m * (kStreams * kStreams) + stream;
    return __fadd_rn(
        __fadd_rn(gate_in[base], gate_in[base + kStreams]),
        __fadd_rn(gate_in[base + 2 * kStreams], gate_in[base + 3 * kStreams]));
  } else {
    return gate_in[m * kStreams + stream];
  }
}

// Hardware bit-exact 4x E4M3 FP8 -> 2x FP16x2 (SM89+/SM120).
// Every finite E4M3 value (including all E4M3 subnormals) is exact in FP16.
__device__ __forceinline__ void e4m3x4_to_f16x4(uint32_t packed4, uint32_t& h0, uint32_t& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm("{\n\t"
      ".reg .b16 lo, hi;\n\t"
      "mov.b32 {lo, hi}, %2;\n\t"
      "cvt.rn.f16x2.e4m3x2 %0, lo;\n\t"
      "cvt.rn.f16x2.e4m3x2 %1, hi;\n\t"
      "}"
      : "=r"(h0), "=r"(h1)
      : "r"(packed4));
#else
  h0 = 0u;
  h1 = 0u;
#endif
}

// Unpack 16 contiguous FP8 E4M3 weights (4 u32s) -> 8 f16x2 registers (u32x8).
__device__ __forceinline__ u32x8 unpack_fp8x16_to_f16x16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  u32x8 out;
  e4m3x4_to_f16x4(w0, out.v[0], out.v[1]);
  e4m3x4_to_f16x4(w1, out.v[2], out.v[3]);
  e4m3x4_to_f16x4(w2, out.v[4], out.v[5]);
  e4m3x4_to_f16x4(w3, out.v[6], out.v[7]);
  return out;
}

// Unpack 32 contiguous FP8 E4M3 weights (u32x8) -> two u32x8 of f16x2.
__device__ __forceinline__ void unpack_fp8x32_to_f16x32(u32x8 const& raw, u32x8& lo16, u32x8& hi16) {
  lo16 = unpack_fp8x16_to_f16x16(raw.v[0], raw.v[1], raw.v[2], raw.v[3]);
  hi16 = unpack_fp8x16_to_f16x16(raw.v[4], raw.v[5], raw.v[6], raw.v[7]);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t bf2) {
  __half2 const h = __floats2half2_rn(low_bf16(bf2), high_bf16(bf2));
  return *reinterpret_cast<uint32_t const*>(&h);
}

__device__ __forceinline__ u32x8 convert_bf16x16_to_f16x16(u32x8 const& in) {
  u32x8 out;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out.v[i] = bf16x2_to_f16x2(in.v[i]);
  }
  return out;
}

// Low-M FP16 m16n8k16 step (A rows 8..15 are zero; zero registers needed for high).
__device__ __forceinline__ void mma16_low_f16(float (&acc)[4], u32x8 const& a, u32x8 const& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a.v[2 * i]), "r"(0u), "r"(a.v[2 * i + 1]), "r"(b.v[2 * i]), "r"(b.v[2 * i + 1]));
  }
}

// Tiled FP16 m16n8k16 step (A rows 0..7 in low, A rows 8..15 in high).
__device__ __forceinline__ void mma16_tile_f16(float (&acc)[4], u32x8 const& low, u32x8 const& high, u32x8 const& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low.v[2 * i]), "r"(high.v[2 * i]), "r"(low.v[2 * i + 1]), "r"(high.v[2 * i + 1]), "r"(b.v[2 * i]),
          "r"(b.v[2 * i + 1]));
  }
}

template <bool T_IS_FP16>
__device__ __forceinline__ void store_t_pair(void* dst, float a, float b) {
  if constexpr (T_IS_FP16) {
    __half2 const h = __floats2half2_rn(a, b);
    *reinterpret_cast<__half2*>(dst) = h;
  } else {
    __nv_bfloat162 const bf = __floats2bfloat162_rn(a, b);
    *reinterpret_cast<__nv_bfloat162*>(dst) = bf;
  }
}

inline bool device_supports_pdl(int dev) {
  static int g_major[16] = {0};
  if (dev >= 0 && dev < 16) {
    int m = g_major[dev];
    if (m == 0) {
      cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev);
      g_major[dev] = m;
    }
    return m >= 9;
  }
  int m = 0;
  cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev);
  return m >= 9;
}

template <typename KernelFn, typename... Args>
inline void launch_pdl(cudaStream_t stream, dim3 grid, dim3 block, bool use_pdl, KernelFn fn, Args... args) {
  cudaLaunchConfig_t cfg{};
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

// =============================================================================
// Path 1 (M = 1, H in {2048, 2560}): 2-kernel fused norm+down+inject + up_mix
// Eliminates K0 launch completely; stages FP16 normed in static SMEM (16-20 KB).
// =============================================================================
template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool T_IS_FP16, bool PDL>
__global__ void __launch_bounds__((kStreams * kHidden) / kVecBf16) boundary_down_m1_fp8_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    uint8_t const* __restrict__ down_fp8,
    float const* __restrict__ s_down,
    bf16 const* __restrict__ inject_bf16,
    bf16* __restrict__ normed,
    void* __restrict__ t_out,
    float* __restrict__ gate_out,
    float eps) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kThreads = kWidth / kVecBf16;          // 512 (H=2048), 640 (H=2560)
  constexpr int kSlices = kThreads / 32;               // 16 (H=2048), 20 (H=2560)
  constexpr int kStreamThreads = kHidden / kVecBf16;   // 128 (H=2048), 160 (H=2560)
  constexpr int kStreamWarps = kStreamThreads / 32;    // 4 (H=2048), 5 (H=2560)
  constexpr int kDownChunks32 = kWidth / kSlices / kSpan32;  // 4 for BOTH H=2048 & H=2560!
  constexpr int kDownBlocks = kRank / kLowMRowsPerBlock;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  static_assert(kDownChunks32 == 4);

  __shared__ u32x8 s_value[kThreads];
  __shared__ float s_square[kSlices];
  __shared__ float2 s_part[kSlices];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = (blockIdx.x >= kDownBlocks);
  int const first = (is_inject ? (blockIdx.x - kDownBlocks) : blockIdx.x) * kLowMRowsPerBlock;
  int const col32 = warp * (kDownChunks32 * kSpan32) + quarter * kVecFp8;

  // Pre-wait: issue ALL loads back-to-back for max MLP, then unpack into w_f16[8] (64 regs).
  u32x8 const scale = load32_stream_now(norm_w + tid * kVecBf16);
  u32x8 w_f16[2 * kDownChunks32];
  if (!is_inject) {
    u32x8 raw[kDownChunks32];
    uint8_t const* wp = down_fp8 + static_cast<int64_t>(first + group) * kWidth + col32;
#pragma unroll
    for (int c = 0; c < kDownChunks32; ++c) {
      raw[c] = (group < kLowMRowsPerBlock) ? load32_stream_now(wp + c * kSpan32) : u32x8{};
    }
    pdl_trigger(PDL);
#pragma unroll
    for (int c = 0; c < kDownChunks32; ++c) {
      if (group < kLowMRowsPerBlock) {
        unpack_fp8x32_to_f16x32(raw[c], w_f16[2 * c], w_f16[2 * c + 1]);
      } else {
        w_f16[2 * c] = u32x8{};
        w_f16[2 * c + 1] = u32x8{};
      }
    }
  } else {
    bf16 const* ip = inject_bf16 + static_cast<int64_t>(first + group) * kWidth + col32;
#pragma unroll
    for (int c = 0; c < kDownChunks32; ++c) {
      w_f16[2 * c] = (group < kLowMRowsPerBlock) ? load32_stream_now(ip + c * kSpan32) : u32x8{};
      w_f16[2 * c + 1] = (group < kLowMRowsPerBlock) ? load32_stream_now(ip + c * kSpan32 + kVecBf16) : u32x8{};
    }
    pdl_trigger(PDL);
#pragma unroll
    for (int c = 0; c < 2 * kDownChunks32; ++c) {
      if (group < kLowMRowsPerBlock) {
        w_f16[c] = convert_bf16x16_to_f16x16(w_f16[c]);
      }
    }
  }

  pdl_wait(PDL);

  int const stream = tid / kStreamThreads;
  u32x8 value = load32(x + tid * kVecBf16);
  if constexpr (COMBINE) {
    u32x8 const block = load32(y + (tid % kStreamThreads) * kVecBf16);
    float const a = gate_scale(read_gate_dot<GATE_PARTIAL>(gate_in, 0, stream));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const r = value.v[i];
      uint32_t const b = block.v[i];
      __nv_bfloat162 const rounded =
          __floats2bfloat162_rn(low_bf16(r) + a * low_bf16(b), high_bf16(r) + a * high_bf16(b));
      __nv_bfloat162_raw const raw = rounded;
      value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
    }
    if (blockIdx.x == 0) {
      store32(x_out + tid * kVecBf16, value);
    }
  }

  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const a = low_bf16(value.v[i]);
    float const b = high_bf16(value.v[i]);
    sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, d));
  }
  if (lane == 0) s_square[warp] = sum;
  __syncthreads();

  float const* part = s_square + stream * kStreamWarps;
  float total = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
  if constexpr (kStreamWarps == 5) {
    total = __fadd_rn(total, part[4]);
  }
  float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));

  u32x8 val_f16;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    __nv_bfloat162 const rounded = __floats2bfloat162_rn(
        __fmul_rn(__fmul_rn(low_bf16(pair), factor), __fadd_rn(1.0f, low_bf16(scale.v[i]))),
        __fmul_rn(__fmul_rn(high_bf16(pair), factor), __fadd_rn(1.0f, high_bf16(scale.v[i]))));
    __nv_bfloat162_raw const raw = rounded;
    uint32_t const bf2 = (uint32_t{raw.y} << 16) | raw.x;
    value.v[i] = bf2;
    val_f16.v[i] = bf16x2_to_f16x2(bf2);
  }
  if (blockIdx.x == 0) {
    store32(normed + tid * kVecBf16, value);
  }
  s_value[tid] = val_f16;
  __syncthreads();

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int const smem_base = warp * (kDownChunks32 * 8) + quarter * 2;
#pragma unroll
  for (int c = 0; c < kDownChunks32; ++c) {
    u32x8 const a0 = (group == 0) ? s_value[smem_base + c * 8] : u32x8{};
    u32x8 const a1 = (group == 0) ? s_value[smem_base + c * 8 + 1] : u32x8{};
    mma16_low_f16(acc, a0, w_f16[2 * c]);
    mma16_low_f16(acc, a1, w_f16[2 * c + 1]);
  }

  if (group == 0 && quarter == 0) {
    s_part[warp] = make_float2(acc[0], acc[1]);
  }
  __syncthreads();

  if (tid == 0) {
    float2 st[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      int const b = s * kStreamWarps;
      float2 s01 = make_float2(__fadd_rn(s_part[b + 0].x, s_part[b + 1].x),
                               __fadd_rn(s_part[b + 0].y, s_part[b + 1].y));
      float2 s23 = make_float2(__fadd_rn(s_part[b + 2].x, s_part[b + 3].x),
                               __fadd_rn(s_part[b + 2].y, s_part[b + 3].y));
      st[s] = make_float2(__fadd_rn(s01.x, s23.x), __fadd_rn(s01.y, s23.y));
      if constexpr (kStreamWarps == 5) {
        st[s] = make_float2(__fadd_rn(st[s].x, s_part[b + 4].x), __fadd_rn(st[s].y, s_part[b + 4].y));
      }
    }
    float2 r02 = make_float2(__fadd_rn(st[0].x, st[2].x), __fadd_rn(st[0].y, st[2].y));
    float2 r13 = make_float2(__fadd_rn(st[1].x, st[3].x), __fadd_rn(st[1].y, st[3].y));
    float2 tot = make_float2(__fadd_rn(r02.x, r13.x), __fadd_rn(r02.y, r13.y));
    if (is_inject) {
      gate_out[first] = tot.x;
      gate_out[first + 1] = tot.y;
    } else {
      float const a = __fmul_rn(__fmul_rn(tot.x, s_down[first]), kInvStreams);
      float const b = __fmul_rn(__fmul_rn(tot.y, s_down[first + 1]), kInvStreams);
      store_t_pair<T_IS_FP16>(
          reinterpret_cast<uint16_t*>(t_out) + first,
          __fmul_rn(a, sigmoid_f32(a)),
          __fmul_rn(b, sigmoid_f32(b)));
    }
  }
}

// =============================================================================
// Path 2 (M = 2..16, and M=1 for H=3072): 3-kernel PDL-overlapped tiled path
// =============================================================================

// K0: Per-(row, stream) combine + Gemma RMSNorm + early PDL trigger + L2 prefetch.
template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool PREFETCH, bool PDL>
__global__ void __launch_bounds__(kHidden / kVecBf16) boundary_norm_fp8_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    uint8_t const* __restrict__ down_fp8,
    uint8_t const* __restrict__ up_fp8,
    bf16 const* __restrict__ inject_bf16,
    bf16* __restrict__ normed,
    float eps) {
  constexpr int kThreads = kHidden / kVecBf16;  // 128 (H=2048), 160 (H=2560), 192 (H=3072)
  constexpr int kWarps = kThreads / 32;         // 4, 5, 6
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kFp8WeightBytes = kRank * kWidth;
  constexpr int kInjectBytes = kStreams * kWidth * static_cast<int>(sizeof(bf16));
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);

  __shared__ float s_square[kWarps];

  int const tid = threadIdx.x;
  int const m = blockIdx.x / kStreams;
  int const stream = blockIdx.x % kStreams;
  int64_t const offset = static_cast<int64_t>(blockIdx.x) * kHidden + tid * kVecBf16;

  // Trigger K1 immediately so K1/K2 launch onto idle SMs and stream weights in parallel.
  pdl_trigger(PDL);

  // Pre-wait independent work: load norm_w and sequentially warm L2 for down/inject/up.
  u32x8 const scale = load32_stream_now(norm_w + stream * kHidden + tid * kVecBf16);
  if constexpr (PREFETCH) {
    int const total_threads = gridDim.x * kThreads;
    int const begin = (blockIdx.x * kThreads + tid) * kPrefetchStep;
    int const step = total_threads * kPrefetchStep;
    for (int at = begin; at < kFp8WeightBytes; at += step) {
      prefetch_l2(down_fp8 + at);
    }
    if (inject_bf16 != nullptr && begin < kInjectBytes) {
      prefetch_l2(reinterpret_cast<uint8_t const*>(inject_bf16) + begin);
    }
    for (int at = begin; at < kFp8WeightBytes; at += step) {
      prefetch_l2(up_fp8 + at);
    }
  }
  pdl_wait(PDL);

  u32x8 value = load32(x + offset);
  if constexpr (COMBINE) {
    u32x8 const block = load32(y + static_cast<int64_t>(m) * kHidden + tid * kVecBf16);
    float const a = gate_scale(read_gate_dot<GATE_PARTIAL>(gate_in, m, stream));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const r = value.v[i];
      uint32_t const b = block.v[i];
      __nv_bfloat162 const rounded =
          __floats2bfloat162_rn(low_bf16(r) + a * low_bf16(b), high_bf16(r) + a * high_bf16(b));
      __nv_bfloat162_raw const raw = rounded;
      value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
    }
    store32(x_out + offset, value);
  }

  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const a = low_bf16(value.v[i]);
    float const b = high_bf16(value.v[i]);
    sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, d));
  }
  if ((tid & 31) == 0) s_square[tid >> 5] = sum;
  __syncthreads();

  float total = __fadd_rn(__fadd_rn(s_square[0], s_square[2]), __fadd_rn(s_square[1], s_square[3]));
  if constexpr (kWarps >= 5) total = __fadd_rn(total, s_square[4]);
  if constexpr (kWarps >= 6) total = __fadd_rn(total, s_square[5]);
  float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    __nv_bfloat162 const rounded = __floats2bfloat162_rn(
        __fmul_rn(__fmul_rn(low_bf16(pair), factor), __fadd_rn(1.0f, low_bf16(scale.v[i]))),
        __fmul_rn(__fmul_rn(high_bf16(pair), factor), __fadd_rn(1.0f, high_bf16(scale.v[i]))));
    __nv_bfloat162_raw const raw = rounded;
    value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
  }
  store32(normed + offset, value);
}

// K1: Rowwise-FP8 down projection + optional BF16 inject CTA (4 rows/CTA, 16 warps).
// Uses 32B v8.b32 FP8 loads (128B cache-line coalescing across quarter=0..3) and
// native FP16 MMA with pre-wait FP8->FP16 unpack (zero weight dequant after pdl_wait!).
template <int kHidden, int kRank, bool FULL_LOW, bool HIGH, bool T_IS_FP16, bool PDL>
__global__ void __launch_bounds__(kTileDownThreads) boundary_down_tile_fp8_kernel(
    bf16 const* __restrict__ normed,
    uint8_t const* __restrict__ down_fp8,
    float const* __restrict__ s_down,
    bf16 const* __restrict__ inject_bf16,
    void* __restrict__ t_out,
    float* __restrict__ gate_out,
    int rows) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kDownChunks32 = kWidth / kTileSlices / kSpan32;  // 4 (H=2048), 5 (H=2560), 6 (H=3072)
  constexpr int R = kTileRankRows;
  constexpr bool kPreUnpack = (kDownChunks32 == 4) || (kDownChunks32 == 5 && !HIGH);
  static_assert(kWidth % (kTileSlices * kSpan32) == 0);

  __shared__ float2 s_part[kTileSlices][HIGH ? kMaxRows : 8][R / 2];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = (blockIdx.x == (kRank / R));
  int const first = is_inject ? 0 : blockIdx.x * R;
  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;

  int const col32 = warp * (kDownChunks32 * kSpan32) + quarter * kVecFp8;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  bf16 const* low_ptr = normed + static_cast<int64_t>(has_low ? group : 0) * kWidth + col32;
  bf16 const* high_ptr = normed + static_cast<int64_t>(has_high ? (group + 8) : 0) * kWidth + col32;

  if constexpr (kPreUnpack) {
    // Pre-wait: issue ALL loads back-to-back (max MLP!), trigger K2, then unpack to w_f16.
    // Both down_fp8 (32B FP8 -> 2x FP16x16) and inject_bf16 (2x 32B BF16 -> 2x FP16x16)
    // land in the exact same w_f16 register array -> ZERO branch & ZERO weight dequant post-wait!
    u32x8 w_f16[2 * kDownChunks32];
    if (!is_inject) {
      u32x8 raw[kDownChunks32];
      uint8_t const* wp = down_fp8 + static_cast<int64_t>(first + group) * kWidth + col32;
#pragma unroll
      for (int c = 0; c < kDownChunks32; ++c) {
        raw[c] = (group < R) ? load32_stream_now(wp + c * kSpan32) : u32x8{};
      }
      pdl_trigger(PDL);
#pragma unroll
      for (int c = 0; c < kDownChunks32; ++c) {
        if (group < R) {
          unpack_fp8x32_to_f16x32(raw[c], w_f16[2 * c], w_f16[2 * c + 1]);
        } else {
          w_f16[2 * c] = u32x8{};
          w_f16[2 * c + 1] = u32x8{};
        }
      }
    } else {
      bf16 const* ip = inject_bf16 + static_cast<int64_t>(group) * kWidth + col32;
#pragma unroll
      for (int c = 0; c < kDownChunks32; ++c) {
        w_f16[2 * c] = (group < R) ? load32_stream_now(ip + c * kSpan32) : u32x8{};
        w_f16[2 * c + 1] = (group < R) ? load32_stream_now(ip + c * kSpan32 + kVecBf16) : u32x8{};
      }
      pdl_trigger(PDL);
#pragma unroll
      for (int c = 0; c < 2 * kDownChunks32; ++c) {
        if (group < R) {
          w_f16[c] = convert_bf16x16_to_f16x16(w_f16[c]);
        }
      }
    }

    pdl_wait(PDL);

#pragma unroll
    for (int c = 0; c < kDownChunks32; ++c) {
      u32x8 low0_raw = has_low ? load32(low_ptr + c * kSpan32) : u32x8{};
      u32x8 low1_raw = has_low ? load32(low_ptr + c * kSpan32 + kVecBf16) : u32x8{};
      if constexpr (HIGH) {
        u32x8 high0_raw = has_high ? load32(high_ptr + c * kSpan32) : u32x8{};
        u32x8 high1_raw = has_high ? load32(high_ptr + c * kSpan32 + kVecBf16) : u32x8{};
        u32x8 const low0 = has_low ? convert_bf16x16_to_f16x16(low0_raw) : u32x8{};
        u32x8 const high0 = has_high ? convert_bf16x16_to_f16x16(high0_raw) : u32x8{};
        mma16_tile_f16(acc, low0, high0, w_f16[2 * c]);
        u32x8 const low1 = has_low ? convert_bf16x16_to_f16x16(low1_raw) : u32x8{};
        u32x8 const high1 = has_high ? convert_bf16x16_to_f16x16(high1_raw) : u32x8{};
        mma16_tile_f16(acc, low1, high1, w_f16[2 * c + 1]);
      } else {
        u32x8 const low0 = has_low ? convert_bf16x16_to_f16x16(low0_raw) : u32x8{};
        mma16_low_f16(acc, low0, w_f16[2 * c]);
        u32x8 const low1 = has_low ? convert_bf16x16_to_f16x16(low1_raw) : u32x8{};
        mma16_low_f16(acc, low1, w_f16[2 * c + 1]);
      }
    }
  } else {
    // High-K / High-M path (H=2560 M>8, or H=3072): hold compact 32B FP8 weights across pdl_wait
    // (40-48 regs -> zero spills!) and unpack with 8 hardware cvt.rn.f16x2.e4m3x2 per 16-col step.
    constexpr int kInjPreChunks = kDownChunks32 / 2;
    u32x8 w_raw[kDownChunks32];
    bf16 const* ip = inject_bf16 + static_cast<int64_t>(group < R ? group : 0) * kWidth + col32;
    if (!is_inject) {
      uint8_t const* wp = down_fp8 + static_cast<int64_t>(first + group) * kWidth + col32;
#pragma unroll
      for (int c = 0; c < kDownChunks32; ++c) {
        w_raw[c] = (group < R) ? load32_stream_now(wp + c * kSpan32) : u32x8{};
      }
    } else {
      // Pre-load first kInjPreChunks * 2 BF16 vectors (4 or 6 u32x8s) into w_raw before pdl_wait!
#pragma unroll
      for (int c = 0; c < kInjPreChunks; ++c) {
        w_raw[2 * c] = (group < R) ? load32_stream_now(ip + c * kSpan32) : u32x8{};
        w_raw[2 * c + 1] = (group < R) ? load32_stream_now(ip + c * kSpan32 + kVecBf16) : u32x8{};
      }
    }

    pdl_trigger(PDL);
    pdl_wait(PDL);

#pragma unroll
    for (int c = 0; c < kDownChunks32; ++c) {
      u32x8 low0_raw = has_low ? load32(low_ptr + c * kSpan32) : u32x8{};
      u32x8 low1_raw = has_low ? load32(low_ptr + c * kSpan32 + kVecBf16) : u32x8{};
      u32x8 high0_raw{}, high1_raw{};
      if constexpr (HIGH) {
        high0_raw = has_high ? load32(high_ptr + c * kSpan32) : u32x8{};
        high1_raw = has_high ? load32(high_ptr + c * kSpan32 + kVecBf16) : u32x8{};
      }
      u32x8 w0, w1;
      if (!is_inject) {
        if (group < R) {
          unpack_fp8x32_to_f16x32(w_raw[c], w0, w1);
        } else {
          w0 = u32x8{};
          w1 = u32x8{};
        }
      } else if (c < kInjPreChunks) {
        w0 = (group < R) ? convert_bf16x16_to_f16x16(w_raw[2 * c]) : u32x8{};
        w1 = (group < R) ? convert_bf16x16_to_f16x16(w_raw[2 * c + 1]) : u32x8{};
      } else {
        u32x8 i0 = (group < R) ? load32_stream_nc(ip + c * kSpan32) : u32x8{};
        u32x8 i1 = (group < R) ? load32_stream_nc(ip + c * kSpan32 + kVecBf16) : u32x8{};
        w0 = (group < R) ? convert_bf16x16_to_f16x16(i0) : u32x8{};
        w1 = (group < R) ? convert_bf16x16_to_f16x16(i1) : u32x8{};
      }
      u32x8 const low0 = has_low ? convert_bf16x16_to_f16x16(low0_raw) : u32x8{};
      u32x8 const low1 = has_low ? convert_bf16x16_to_f16x16(low1_raw) : u32x8{};
      if constexpr (HIGH) {
        u32x8 const high0 = has_high ? convert_bf16x16_to_f16x16(high0_raw) : u32x8{};
        u32x8 const high1 = has_high ? convert_bf16x16_to_f16x16(high1_raw) : u32x8{};
        mma16_tile_f16(acc, low0, high0, w0);
        mma16_tile_f16(acc, low1, high1, w1);
      } else {
        mma16_low_f16(acc, low0, w0);
        mma16_low_f16(acc, low1, w1);
      }
    }
  }

  if (2 * quarter < R) {
    if (has_low) s_part[warp][group][quarter] = make_float2(acc[0], acc[1]);
    if constexpr (HIGH) {
      if (has_high) s_part[warp][group + 8][quarter] = make_float2(acc[2], acc[3]);
    }
  }
  __syncthreads();

  if (tid < rows * (R / 2)) {
    int const row = tid / (R / 2);
    int const pair = tid % (R / 2);
    float2 sum[kTileSlices];
#pragma unroll
    for (int s = 0; s < kTileSlices; ++s) {
      sum[s] = s_part[s][row][pair];
    }
#pragma unroll
    for (int width = kTileSlices; width > 1; width >>= 1) {
#pragma unroll
      for (int s = 0; s < width / 2; ++s) {
        sum[s] = make_float2(__fadd_rn(sum[2 * s].x, sum[2 * s + 1].x), __fadd_rn(sum[2 * s].y, sum[2 * s + 1].y));
      }
    }
    if (is_inject) {
      gate_out[row * kStreams + 2 * pair] = sum[0].x;
      gate_out[row * kStreams + 2 * pair + 1] = sum[0].y;
    } else {
      float const sc0 = s_down[first + 2 * pair];
      float const sc1 = s_down[first + 2 * pair + 1];
      float const a = __fmul_rn(__fmul_rn(sum[0].x, sc0), kInvStreams);
      float const b = __fmul_rn(__fmul_rn(sum[0].y, sc1), kInvStreams);
      store_t_pair<T_IS_FP16>(
          reinterpret_cast<uint16_t*>(t_out) + row * kRank + first + 2 * pair,
          __fmul_rn(a, sigmoid_f32(a)),
          __fmul_rn(b, sigmoid_f32(b)));
    }
  }
}

// K2: Rowwise-FP8 up projection + sigmoid-gated mean across 4 HC streams.
// Uses 32B v8.b32 FP8 loads (128B/4-lanes = 1 full cache line per instruction),
// pre-wait FP8->FP16 unpack into w_f16 (0 weight dequant after pdl_wait!), and
// post-reduction rowwise scale multiply (s_up applied once per output column).
template <int kHidden, int kRank, bool FULL_LOW, bool HIGH, bool T_IS_FP16, bool PDL>
__global__ void __launch_bounds__(kUpWarps * 32) up_mix_fp8_kernel(
    void const* __restrict__ t_in,
    uint8_t const* __restrict__ up_fp8,
    float const* __restrict__ s_up,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out,
    int rows) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kUpChunks32 = kRank / kSpan32;           // 2 (R=256, 320), 3 (R=384)
  constexpr bool kUpTail16 = (kRank % kSpan32) != 0;     // false (256, 384), true (320)
  constexpr int kUpChunks16 = kRank / kSpan16;           // 4 (256), 5 (320), 6 (384)
  static_assert(kRank % kSpan16 == 0);

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const base = (blockIdx.x * kUpWarps + (tid >> 5)) * 2;
  int const source = (group & 3) * kHidden + base + (group >> 2);

  // Pre-wait: issue ALL up_fp8 32B loads back-to-back (max MLP!), trigger downstream, then unpack!
  u32x8 raw[kUpChunks32];
  uint4 raw_tail{};
  uint8_t const* wp_row = up_fp8 + static_cast<int64_t>(source) * kRank;
#pragma unroll
  for (int c = 0; c < kUpChunks32; ++c) {
    raw[c] = load32_stream_now(wp_row + c * kSpan32 + quarter * kVecFp8);
  }
  if constexpr (kUpTail16) {
    raw_tail = load16_stream_now(wp_row + kUpChunks32 * kSpan32 + quarter * kVecBf16);
  }

  int const column = base + (quarter >> 1);
  int const stream = (quarter & 1) * 2;
  float const sc0 = __ldg(s_up + stream * kHidden + column);
  float const sc1 = __ldg(s_up + (stream + 1) * kHidden + column);

  // Downstream projection (qkv_proj / in_proj_qkvz / router) starts streaming weights now!
  pdl_trigger(PDL);

  u32x8 w_f16[kUpChunks16];
#pragma unroll
  for (int c = 0; c < kUpChunks32; ++c) {
    unpack_fp8x32_to_f16x32(raw[c], w_f16[2 * c], w_f16[2 * c + 1]);
  }
  if constexpr (kUpTail16) {
    w_f16[2 * kUpChunks32] = unpack_fp8x16_to_f16x16(raw_tail.x, raw_tail.y, raw_tail.z, raw_tail.w);
  }

  pdl_wait(PDL);

  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;
  uint16_t const* t_low_row = reinterpret_cast<uint16_t const*>(t_in) + static_cast<int64_t>(has_low ? group : 0) * kRank;
  uint16_t const* t_high_row =
      reinterpret_cast<uint16_t const*>(t_in) + static_cast<int64_t>(has_high ? (group + 8) : 0) * kRank;

  u32x8 low[kUpChunks16];
  u32x8 high[kUpChunks16];
#pragma unroll
  for (int c = 0; c < kUpChunks32; ++c) {
    int const off0 = c * kSpan32 + quarter * kVecFp8;
    int const off1 = off0 + kVecBf16;
    low[2 * c] = has_low ? load32(t_low_row + off0) : u32x8{};
    low[2 * c + 1] = has_low ? load32(t_low_row + off1) : u32x8{};
    if constexpr (HIGH) {
      high[2 * c] = has_high ? load32(t_high_row + off0) : u32x8{};
      high[2 * c + 1] = has_high ? load32(t_high_row + off1) : u32x8{};
    }
  }
  if constexpr (kUpTail16) {
    int const off_tail = kUpChunks32 * kSpan32 + quarter * kVecBf16;
    low[2 * kUpChunks32] = has_low ? load32(t_low_row + off_tail) : u32x8{};
    if constexpr (HIGH) {
      high[2 * kUpChunks32] = has_high ? load32(t_high_row + off_tail) : u32x8{};
    }
  }
  if constexpr (!T_IS_FP16) {
#pragma unroll
    for (int c = 0; c < kUpChunks16; ++c) {
      if (has_low) low[c] = convert_bf16x16_to_f16x16(low[c]);
      if constexpr (HIGH) {
        if (has_high) high[c] = convert_bf16x16_to_f16x16(high[c]);
      }
    }
  }

  float value[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  if (has_low) {
    bf16 const* row = normed + static_cast<int64_t>(group) * kWidth + column;
    value[0][0] = __bfloat162float(row[stream * kHidden]);
    value[0][1] = __bfloat162float(row[(stream + 1) * kHidden]);
  }
  if constexpr (HIGH) {
    if (has_high) {
      bf16 const* row = normed + static_cast<int64_t>(group + 8) * kWidth + column;
      value[1][0] = __bfloat162float(row[stream * kHidden]);
      value[1][1] = __bfloat162float(row[(stream + 1) * kHidden]);
    }
  }

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int c = 0; c < kUpChunks16; ++c) {
    if constexpr (HIGH) {
      mma16_tile_f16(acc, low[c], high[c], w_f16[c]);
    } else {
      mma16_low_f16(acc, low[c], w_f16[c]);
    }
  }

  float mixed = __fadd_rn(
      __fmul_rn(sigmoid_f32(__fmul_rn(acc[0], sc0)), value[0][0]),
      __fmul_rn(sigmoid_f32(__fmul_rn(acc[1], sc1)), value[0][1]));
  mixed = __fadd_rn(mixed, __shfl_xor_sync(kFull, mixed, 1));
  bool const writer = (quarter & 1) == 0;
  if (has_low && writer) {
    out[group * kHidden + column] = __float2bfloat16_rn(__fmul_rn(mixed, kInvStreams));
  }
  if constexpr (HIGH) {
    float upper = __fadd_rn(
        __fmul_rn(sigmoid_f32(__fmul_rn(acc[2], sc0)), value[1][0]),
        __fmul_rn(sigmoid_f32(__fmul_rn(acc[3], sc1)), value[1][1]));
    upper = __fadd_rn(upper, __shfl_xor_sync(kFull, upper, 1));
    if (has_high && writer) {
      out[(group + 8) * kHidden + column] = __float2bfloat16_rn(__fmul_rn(upper, kInvStreams));
    }
  }
}

// =============================================================================
// Standalone deferred combine apply: out = bf16(r + 2 * sigmoid(gate / 4) * y)
// Supports arbitrary rows >= 1, arbitrary H % 16 == 0, HC = 4, and both
// [rows, 4] and [rows, 4, 4] gate layouts.
// =============================================================================
template <bool GATE_PARTIAL, bool PDL>
__global__ void __launch_bounds__(256) boundary_apply_sm120_kernel(
    bf16 const* __restrict__ y,
    bf16 const* __restrict__ r,
    float const* __restrict__ gate,
    bf16* __restrict__ out,
    int hidden) {
  int const m = blockIdx.x;
  int const stream = blockIdx.y;
  int const tid = threadIdx.x;
  int const width = kStreams * hidden;

  pdl_trigger(PDL);
  pdl_wait(PDL);

  float const a = gate_scale(read_gate_dot<GATE_PARTIAL>(gate, m, stream));
  bf16 const* r_row = r + static_cast<int64_t>(m) * width + stream * hidden;
  bf16 const* y_row = y + static_cast<int64_t>(m) * hidden;
  bf16* o_row = out + static_cast<int64_t>(m) * width + stream * hidden;

  for (int col = tid * kVecBf16; col < hidden; col += blockDim.x * kVecBf16) {
    u32x8 rv = load32(r_row + col);
    u32x8 const yv = load32(y_row + col);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const rp = rv.v[i];
      uint32_t const yp = yv.v[i];
      __nv_bfloat162 const rounded =
          __floats2bfloat162_rn(low_bf16(rp) + a * low_bf16(yp), high_bf16(rp) + a * high_bf16(yp));
      __nv_bfloat162_raw const raw = rounded;
      rv.v[i] = (uint32_t{raw.y} << 16) | raw.x;
    }
    store32(o_row + col, rv);
  }
}

// =============================================================================
// Host dispatch
// =============================================================================
struct BoundaryArgs {
  bf16 const* x;
  bf16 const* y;
  float const* gate_in;
  bf16* x_out;
  bf16 const* norm_w;
  uint8_t const* down_fp8;
  float const* s_down;
  uint8_t const* up_fp8;
  float const* s_up;
  bf16 const* inject_bf16;
  bf16* normed;
  void* t_buf;
  float* gate_out;
  bf16* out;
  float eps;
  int rows;
  bool has_inject;
  bool prefetch;
};

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool T_IS_FP16, bool PDL>
void launch_m1_fused(cudaStream_t stream, BoundaryArgs const& a) {
  constexpr int kFusedThreads = (kStreams * kHidden) / kVecBf16;
  int const down_blocks = (kRank / kLowMRowsPerBlock) + (a.has_inject ? (kStreams / kLowMRowsPerBlock) : 0);
  launch_pdl(
      stream, dim3(down_blocks), dim3(kFusedThreads), PDL,
      boundary_down_m1_fp8_kernel<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL>,
      a.x, a.y, a.gate_in, a.x_out, a.norm_w, a.down_fp8, a.s_down, a.inject_bf16,
      a.normed, a.t_buf, a.gate_out, a.eps);
  launch_pdl(
      stream, dim3(kHidden / (2 * kUpWarps)), dim3(kUpWarps * 32), PDL,
      up_mix_fp8_kernel<kHidden, kRank, false, false, T_IS_FP16, PDL>,
      a.t_buf, a.up_fp8, a.s_up, a.normed, a.out, 1);
}

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool FULL_LOW, bool HIGH, bool T_IS_FP16, bool PDL>
void launch_tiled(cudaStream_t stream, BoundaryArgs const& a) {
  constexpr int kNormThreads = kHidden / kVecBf16;
  if (a.prefetch) {
    launch_pdl(
        stream, dim3(a.rows * kStreams), dim3(kNormThreads), PDL,
        boundary_norm_fp8_kernel<kHidden, kRank, COMBINE, GATE_PARTIAL, true, PDL>,
        a.x, a.y, a.gate_in, a.x_out, a.norm_w, a.down_fp8, a.up_fp8,
        a.has_inject ? a.inject_bf16 : nullptr, a.normed, a.eps);
  } else {
    launch_pdl(
        stream, dim3(a.rows * kStreams), dim3(kNormThreads), PDL,
        boundary_norm_fp8_kernel<kHidden, kRank, COMBINE, GATE_PARTIAL, false, PDL>,
        a.x, a.y, a.gate_in, a.x_out, a.norm_w, a.down_fp8, a.up_fp8,
        a.has_inject ? a.inject_bf16 : nullptr, a.normed, a.eps);
  }
  int const down_blocks = (kRank / kTileRankRows) + (a.has_inject ? 1 : 0);
  launch_pdl(
      stream, dim3(down_blocks), dim3(kTileDownThreads), PDL,
      boundary_down_tile_fp8_kernel<kHidden, kRank, FULL_LOW, HIGH, T_IS_FP16, PDL>,
      a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, a.rows);
  launch_pdl(
      stream, dim3(kHidden / (2 * kUpWarps)), dim3(kUpWarps * 32), PDL,
      up_mix_fp8_kernel<kHidden, kRank, FULL_LOW, HIGH, T_IS_FP16, PDL>,
      a.t_buf, a.up_fp8, a.s_up, a.normed, a.out, a.rows);
}

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool T_IS_FP16, bool PDL>
void dispatch_rows(cudaStream_t stream, BoundaryArgs const& a) {
  if constexpr (kHidden == 2048 || kHidden == 2560) {
    if (a.rows == 1) {
      launch_m1_fused<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL>(stream, a);
      return;
    }
  }
  if (a.rows < 8) {
    launch_tiled<kHidden, kRank, COMBINE, GATE_PARTIAL, false, false, T_IS_FP16, PDL>(stream, a);
  } else if (a.rows == 8) {
    launch_tiled<kHidden, kRank, COMBINE, GATE_PARTIAL, true, false, T_IS_FP16, PDL>(stream, a);
  } else {
    launch_tiled<kHidden, kRank, COMBINE, GATE_PARTIAL, true, true, T_IS_FP16, PDL>(stream, a);
  }
}

template <int kHidden, int kRank, bool T_IS_FP16, bool PDL>
void dispatch_combine(cudaStream_t stream, BoundaryArgs const& a, bool combine, bool gate_partial) {
  if (combine) {
    if (gate_partial) {
      dispatch_rows<kHidden, kRank, true, true, T_IS_FP16, PDL>(stream, a);
    } else {
      dispatch_rows<kHidden, kRank, true, false, T_IS_FP16, PDL>(stream, a);
    }
  } else {
    dispatch_rows<kHidden, kRank, false, false, T_IS_FP16, PDL>(stream, a);
  }
}

template <int kHidden, int kRank>
void dispatch_mode(cudaStream_t stream, BoundaryArgs const& a, bool combine, bool gate_partial, bool t_is_fp16, bool use_pdl) {
  if (t_is_fp16) {
    if (use_pdl) {
      dispatch_combine<kHidden, kRank, true, true>(stream, a, combine, gate_partial);
    } else {
      dispatch_combine<kHidden, kRank, true, false>(stream, a, combine, gate_partial);
    }
  } else {
    if (use_pdl) {
      dispatch_combine<kHidden, kRank, false, true>(stream, a, combine, gate_partial);
    } else {
      dispatch_combine<kHidden, kRank, false, false>(stream, a, combine, gate_partial);
    }
  }
}

}  // namespace

}  // namespace quasar::hc_boundary_fp8

void hc_boundary_fp8_sm120(
    const at::Tensor& x,
    const at::Tensor& y,
    const at::Tensor& gate_in,
    const at::Tensor& x_out,
    const at::Tensor& norm_w,
    const at::Tensor& down_fp8,
    const at::Tensor& s_down,
    const at::Tensor& up_fp8,
    const at::Tensor& s_up,
    const at::Tensor& inject_bf16,
    const at::Tensor& normed,
    const at::Tensor& t_buf,
    const at::Tensor& gate_out,
    const at::Tensor& out,
    double eps,
    bool combine,
    bool has_inject,
    bool use_pdl,
    bool prefetch) {
  using namespace quasar::hc_boundary_fp8;

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  int const rows = static_cast<int>(x.size(0));
  int const width = static_cast<int>(x.size(1));
  int const hidden = width / kStreams;
  int const rank = static_cast<int>(down_fp8.size(0));

  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
              "hc_boundary_fp8_sm120: x must be contiguous CUDA BF16");
  TORCH_CHECK(rows >= 1 && rows <= kMaxRows, "hc_boundary_fp8_sm120: rows must be in 1..16, got ", rows);
  TORCH_CHECK(width == kStreams * hidden &&
                  ((hidden == 2048 && rank == 256) || (hidden == 2560 && rank == 320) || (hidden == 3072 && rank == 384)),
              "hc_boundary_fp8_sm120: supported shapes are (H=2048,R=256), (H=2560,R=320), (H=3072,R=384)");
  TORCH_CHECK(down_fp8.is_contiguous() && up_fp8.is_contiguous() && down_fp8.element_size() == 1 &&
                  up_fp8.element_size() == 1,
              "hc_boundary_fp8_sm120: down_fp8/up_fp8 must be contiguous 1-byte FP8/uint8");
  TORCH_CHECK(s_down.is_contiguous() && s_down.scalar_type() == at::kFloat && s_down.numel() == rank &&
                  s_up.is_contiguous() && s_up.scalar_type() == at::kFloat && s_up.numel() == width,
              "hc_boundary_fp8_sm120: s_down/s_up must be contiguous FP32 scales");
  TORCH_CHECK(norm_w.is_contiguous() && norm_w.scalar_type() == at::kBFloat16 && norm_w.numel() == width,
              "hc_boundary_fp8_sm120: norm_w must be contiguous BF16 [4*H]");
  TORCH_CHECK(normed.is_contiguous() && normed.scalar_type() == at::kBFloat16 &&
                  normed.size(0) == rows && normed.size(1) == width,
              "hc_boundary_fp8_sm120: normed must be contiguous BF16 [M, 4*H]");
  TORCH_CHECK(t_buf.is_contiguous() &&
                  (t_buf.scalar_type() == at::kHalf || t_buf.scalar_type() == at::kBFloat16) &&
                  t_buf.numel() >= static_cast<int64_t>(rows) * rank,
              "hc_boundary_fp8_sm120: t_buf must be contiguous FP16 or BF16 [M, R]");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.size(0) == rows && out.size(1) == hidden,
              "hc_boundary_fp8_sm120: out must be contiguous BF16 [M, H]");

  bool gate_partial = false;
  if (combine) {
    TORCH_CHECK(y.is_contiguous() && y.scalar_type() == at::kBFloat16 && y.size(0) == rows && y.size(1) == hidden,
                "hc_boundary_fp8_sm120: y must be contiguous BF16 [M, H]");
    TORCH_CHECK(x_out.is_contiguous() && x_out.scalar_type() == at::kBFloat16 &&
                    x_out.size(0) == rows && x_out.size(1) == width,
                "hc_boundary_fp8_sm120: x_out must be contiguous BF16 [M, 4*H]");
    TORCH_CHECK(gate_in.is_contiguous() && gate_in.scalar_type() == at::kFloat,
                "hc_boundary_fp8_sm120: gate_in must be contiguous FP32");
    int64_t const gn = gate_in.numel();
    TORCH_CHECK(gn == static_cast<int64_t>(rows) * kStreams || gn == static_cast<int64_t>(rows) * kStreams * kStreams,
                "hc_boundary_fp8_sm120: gate_in must have shape [M, 4] or [M, 4, 4]");
    gate_partial = (gn == static_cast<int64_t>(rows) * kStreams * kStreams);
  }
  if (has_inject) {
    TORCH_CHECK(inject_bf16.is_contiguous() && inject_bf16.scalar_type() == at::kBFloat16 &&
                    inject_bf16.size(0) == kStreams && inject_bf16.size(1) == width,
                "hc_boundary_fp8_sm120: inject_bf16 must be contiguous BF16 [4, 4*H]");
    TORCH_CHECK(gate_out.is_contiguous() && gate_out.scalar_type() == at::kFloat &&
                    gate_out.numel() >= static_cast<int64_t>(rows) * kStreams,
                "hc_boundary_fp8_sm120: gate_out must be contiguous FP32 [M, 4]");
  }

  // Guard PDL against pre-SM90 devices (cached per device, zero driver call on steady state).
  bool const effective_pdl = use_pdl && device_supports_pdl(x.get_device());

  bool const t_is_fp16 = (t_buf.scalar_type() == at::kHalf);

  BoundaryArgs const args{
      reinterpret_cast<bf16 const*>(x.data_ptr()),
      combine ? reinterpret_cast<bf16 const*>(y.data_ptr()) : nullptr,
      combine ? gate_in.data_ptr<float>() : nullptr,
      combine ? reinterpret_cast<bf16*>(x_out.data_ptr()) : nullptr,
      reinterpret_cast<bf16 const*>(norm_w.data_ptr()),
      reinterpret_cast<uint8_t const*>(down_fp8.data_ptr()),
      s_down.data_ptr<float>(),
      reinterpret_cast<uint8_t const*>(up_fp8.data_ptr()),
      s_up.data_ptr<float>(),
      has_inject ? reinterpret_cast<bf16 const*>(inject_bf16.data_ptr()) : nullptr,
      reinterpret_cast<bf16*>(normed.data_ptr()),
      t_buf.data_ptr(),
      has_inject ? gate_out.data_ptr<float>() : nullptr,
      reinterpret_cast<bf16*>(out.data_ptr()),
      static_cast<float>(eps),
      rows,
      has_inject,
      prefetch,
  };

  if (hidden == 2048) {
    dispatch_mode<2048, 256>(stream, args, combine, gate_partial, t_is_fp16, effective_pdl);
  } else if (hidden == 2560) {
    dispatch_mode<2560, 320>(stream, args, combine, gate_partial, t_is_fp16, effective_pdl);
  } else {
    dispatch_mode<3072, 384>(stream, args, combine, gate_partial, t_is_fp16, effective_pdl);
  }
}

void hc_boundary_apply_sm120(
    const at::Tensor& y,
    const at::Tensor& r,
    const at::Tensor& gate,
    const at::Tensor& out,
    bool use_pdl) {
  using namespace quasar::hc_boundary_fp8;

  c10::cuda::CUDAGuard guard(r.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  int const rows = static_cast<int>(r.size(0));
  if (rows == 0) return;
  int const width = static_cast<int>(r.size(1));
  int const hidden = static_cast<int>(y.size(1));
  TORCH_CHECK(width == kStreams * hidden && (hidden % kVecBf16 == 0),
              "hc_boundary_apply_sm120: requires HC=4 and H % 16 == 0");
  TORCH_CHECK(r.is_cuda() && r.is_contiguous() && r.scalar_type() == at::kBFloat16 &&
                  y.is_contiguous() && y.scalar_type() == at::kBFloat16 &&
                  out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  gate.is_contiguous() && gate.scalar_type() == at::kFloat,
              "hc_boundary_apply_sm120: invalid tensor layout or dtype");
  int64_t const gn = gate.numel();
  TORCH_CHECK(gn == static_cast<int64_t>(rows) * kStreams || gn == static_cast<int64_t>(rows) * kStreams * kStreams,
              "hc_boundary_apply_sm120: gate must have shape [M, 4] or [M, 4, 4]");
  bool const gate_partial = (gn == static_cast<int64_t>(rows) * kStreams * kStreams);

  bool const effective_pdl = use_pdl && device_supports_pdl(r.get_device());

  auto const* yp = reinterpret_cast<bf16 const*>(y.data_ptr());
  auto const* rp = reinterpret_cast<bf16 const*>(r.data_ptr());
  auto const* gp = gate.data_ptr<float>();
  auto* op = reinterpret_cast<bf16*>(out.data_ptr());
  dim3 grid(rows, kStreams);
  dim3 block(256);

  if (gate_partial) {
    if (effective_pdl) {
      launch_pdl(stream, grid, block, true, boundary_apply_sm120_kernel<true, true>, yp, rp, gp, op, hidden);
    } else {
      launch_pdl(stream, grid, block, false, boundary_apply_sm120_kernel<true, false>, yp, rp, gp, op, hidden);
    }
  } else {
    if (effective_pdl) {
      launch_pdl(stream, grid, block, true, boundary_apply_sm120_kernel<false, true>, yp, rp, gp, op, hidden);
    } else {
      launch_pdl(stream, grid, block, false, boundary_apply_sm120_kernel<false, false>, yp, rp, gp, op, hidden);
    }
  }
}
