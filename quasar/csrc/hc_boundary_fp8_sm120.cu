// SPDX-License-Identifier: Apache-2.0
// Quasar v0.36.0: SM120 AOT CUDA PDL Rowwise-FP8 HyperConnection Layer Boundary Fusion.
//
// Supported shapes (HC=4, M=1..128):
//   - Qwen4-35B-A3B:      H=2048, R=256 (K=8192)
//   - Qwen3.8 Flash-Next: H=2560, R=320 (K=10240)
//   - Qwen4 Flash-Next:   H=3072, R=384 (K=12288)
//   - Day-0 Large:        H=4096, R=512 (K=16384)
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
constexpr int kWideMaxRows = 128;
constexpr int kWideBM = 32;             // 32 rows/CTA (2 MMA M-tiles) for M=17..128 K1
constexpr int kWideMaxMBlocks = kWideMaxRows / kWideBM;  // 4
constexpr int kVecBf16 = 16;            // 16 BF16/FP16 elements = 32 B (1 v8.b32 load)
constexpr int kVecFp8 = 32;             // 32 FP8 elements = 32 B (1 v8.b32 load)
constexpr int kSpan16 = 4 * kVecBf16;   // 64 cols (4 MMA k16 steps)
constexpr int kSpan32 = 4 * kVecFp8;    // 128 cols (8 MMA k16 steps, 1 full 128B cache line)
constexpr int kTileSlices = 16;         // 16 warps = 512 threads for tiled K1
constexpr int kTileDownThreads = kTileSlices * 32;
constexpr int kTileRankRows = 4;        // 4 output rows/CTA -> 64/80/96 CTAs (co-schedules with K0+K2!)
constexpr int kLowMRowsPerBlock = 2;    // 2 output rows/CTA for M=1 fused K1 -> 128/160 CTAs
constexpr int kUpWarps = 4;             // 4 warps = 128 threads for K2 (8 H-cols/CTA)
constexpr int kM16RankTile = 32;        // 32 output rows/CTA (RN=4 full m16n8k16 tiles) for M=9..128 K1
constexpr int kM16SplitK = 16;          // 16-way deterministic split-K (1 K-chunk/warp across all 4 shapes)
constexpr int kMaxM16NBlocks = 20 + 1;  // Covers R=320 with kRankTile=16 (20+1) and R=512 with kRankTile=32 (16+1)
// Shared persistent L2 split-K workspace covering M=2..8 (kRankTile=16), M=9..16 (kRankTile=32),
// and M=17..128 (up to 4*21*8*32*32 = 688,128 floats = 2.63 MB, and 128 self-resetting counters).
constexpr int64_t kM16PartialsFloats =
    static_cast<int64_t>(kWideMaxMBlocks) * kMaxM16NBlocks * 8 * kWideBM * kM16RankTile;
constexpr int kM16CountersCount = 128;
constexpr int kMaxDevices = 16;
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

// Coherent 32B streaming load (non-.nc) for K0 norm_w so ptxas never sinks it past pdl_wait.
__device__ __forceinline__ u32x8 load32_stream_coherent(void const* ptr) {
  u32x8 r;
  QF_HCB_LOAD32(".L1::no_allocate.L2::256B", r, ptr);
  return r;
}

// Coherent 32B read-only streaming load issued before PDL wait so ptxas does not sink it past the wait.
__device__ __forceinline__ u32x8 load32_stream_now(void const* ptr) {
  u32x8 r;
  QF_HCB_LOAD32(".nc.L1::no_allocate.L2::256B", r, ptr);
  return r;
}

__device__ __forceinline__ u32x8 load32_stream_nc(void const* ptr) {
  u32x8 r;
  QF_HCB_LOAD32(".nc.L1::no_allocate.L2::256B", r, ptr);
  return r;
}

// 16B read-only streaming load for R=320 tail chunk in K2.
__device__ __forceinline__ uint4 load16_stream_now(void const* ptr) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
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

__device__ __forceinline__ void store_f32x2_cg(float* ptr, float2 v) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" : : "l"(ptr), "f"(v.x), "f"(v.y) : "memory");
}

__device__ __forceinline__ float2 load_f32x2_cg(float const* ptr) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void store_f32x4_cg(float* ptr, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ float4 load_f32x4_cg(float const* ptr) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ float low_bf16(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_bf16(uint32_t pair) {
  return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 const rounded = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t const*>(&rounded);
}

// Fast SM120 sigmoid matching Triton tl.sigmoid (ex2.approx.ftz.f32 + rcp.approx.ftz.f32):
// ~22-bit FP32 accuracy (>15 bits past BF16 mantissa, cos > 0.999999) while eliminating
// the ~150-insn IEEE __fdiv_rn slowpath subroutine + CALL.REL.NOINC.
__device__ __forceinline__ float fast_sigmoid(float x) {
  float e, inv;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
  return inv;
}

__device__ __forceinline__ float gate_scale(float dot) {
  return 2.0f * fast_sigmoid(dot * kInvStreams);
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

// Low-M FP16 m16n8k16 step using K-interleaved 4-reg tuples {v[0],v[1],v[2],v[3]}:
// Step 0 consumes the contiguous 4-reg tuple directly from LDG.256/LDS.128 with ZERO MOVs!
// Rows 8..15 (v[1],v[3] in step 0; v[0],v[2] in step 1) are finite unused values (acc[0..1] exact).
__device__ __forceinline__ void mma16_low_f16(float (&acc)[4], u32x8 const& a, u32x8 const& b) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int const k = 4 * p;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a.v[k + 0]), "r"(a.v[k + 1]), "r"(a.v[k + 2]), "r"(a.v[k + 3]),
          "r"(b.v[k + 0]), "r"(b.v[k + 2]));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a.v[k + 1]), "r"(a.v[k + 0]), "r"(a.v[k + 3]), "r"(a.v[k + 2]),
          "r"(b.v[k + 1]), "r"(b.v[k + 3]));
  }
}

// Low-M on-the-fly 1-op FP8->FP16 unpack + K-interleaved 8x m16n8k16 MMAs (128 K-cols).
__device__ __forceinline__ void mma16_low_fp8_k128(
    float (&acc)[4], u32x8 const& low0, u32x8 const& low1, u32x8 const& w_raw) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int const k = 4 * p;
    uint32_t b0, b1, b2, b3;
    e4m3x4_to_f16x4(w_raw.v[2 * p], b0, b1);
    e4m3x4_to_f16x4(w_raw.v[2 * p + 1], b2, b3);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low0.v[k + 0]), "r"(low0.v[k + 1]), "r"(low0.v[k + 2]), "r"(low0.v[k + 3]),
          "r"(b0), "r"(b2));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low0.v[k + 1]), "r"(low0.v[k + 0]), "r"(low0.v[k + 3]), "r"(low0.v[k + 2]),
          "r"(b1), "r"(b3));
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int const k = 4 * p;
    uint32_t b0, b1, b2, b3;
    e4m3x4_to_f16x4(w_raw.v[4 + 2 * p], b0, b1);
    e4m3x4_to_f16x4(w_raw.v[4 + 2 * p + 1], b2, b3);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low1.v[k + 0]), "r"(low1.v[k + 1]), "r"(low1.v[k + 2]), "r"(low1.v[k + 3]),
          "r"(b0), "r"(b2));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low1.v[k + 1]), "r"(low1.v[k + 0]), "r"(low1.v[k + 3]), "r"(low1.v[k + 2]),
          "r"(b1), "r"(b3));
  }
}

// Low-M on-the-fly 1-op FP8->FP16 unpack + K-interleaved 4x m16n8k16 MMAs (64 K-cols, R=320 tail).
__device__ __forceinline__ void mma16_low_fp8_k64(float (&acc)[4], u32x8 const& low, uint4 const& w_raw) {
  uint32_t const words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int const k = 4 * p;
    uint32_t b0, b1, b2, b3;
    e4m3x4_to_f16x4(words[2 * p], b0, b1);
    e4m3x4_to_f16x4(words[2 * p + 1], b2, b3);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low.v[k + 0]), "r"(low.v[k + 1]), "r"(low.v[k + 2]), "r"(low.v[k + 3]),
          "r"(b0), "r"(b2));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low.v[k + 1]), "r"(low.v[k + 0]), "r"(low.v[k + 3]), "r"(low.v[k + 2]),
          "r"(b1), "r"(b3));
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

// On-the-fly 1-op FP8->FP16 unpack (2 temp regs) + 8 native FP16 m16n8k16 MMAs covering 128 K-cols.
__device__ __forceinline__ void mma16_tile_fp8_k128(
    float (&acc)[4],
    u32x8 const& low0,
    u32x8 const& low1,
    u32x8 const& high0,
    u32x8 const& high1,
    u32x8 const& w_raw) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t b0, b1;
    e4m3x4_to_f16x4(w_raw.v[i], b0, b1);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low0.v[2 * i]), "r"(high0.v[2 * i]), "r"(low0.v[2 * i + 1]), "r"(high0.v[2 * i + 1]), "r"(b0),
          "r"(b1));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t b0, b1;
    e4m3x4_to_f16x4(w_raw.v[4 + i], b0, b1);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low1.v[2 * i]), "r"(high1.v[2 * i]), "r"(low1.v[2 * i + 1]), "r"(high1.v[2 * i + 1]), "r"(b0),
          "r"(b1));
  }
}

// On-the-fly 1-op FP8->FP16 unpack + 4 native FP16 m16n8k16 MMAs covering 64 K-cols (R=320 tail).
__device__ __forceinline__ void mma16_tile_fp8_k64(
    float (&acc)[4], u32x8 const& low, u32x8 const& high, uint4 const& w_raw) {
  uint32_t const words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t b0, b1;
    e4m3x4_to_f16x4(words[i], b0, b1);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low.v[2 * i]), "r"(high.v[2 * i]), "r"(low.v[2 * i + 1]), "r"(high.v[2 * i + 1]), "r"(b0), "r"(b1));
  }
}

template <bool T_IS_FP16>
__device__ __forceinline__ void store_t_pair(void* dst, float a, float b) {
  if constexpr (T_IS_FP16) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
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
template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool T_IS_FP16, bool PDL, bool WRITE_AUX = false>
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
    bf16* __restrict__ aux_out,
    float eps) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kThreads = kWidth / kVecBf16;          // 512 (H=2048), 640 (H=2560)
  constexpr int kSlices = kThreads / 32;               // 16 (H=2048), 20 (H=2560)
  constexpr int kStreamThreads = kHidden / kVecBf16;   // 128 (H=2048), 160 (H=2560)
  constexpr int kStreamWarps = kStreamThreads / 32;    // 4 (H=2048), 5 (H=2560)
  constexpr int kDownChunks32 = kWidth / kSlices / kSpan32;  // 4 for BOTH H=2048 & H=2560!
  constexpr int kRowsPerBlock = (kHidden == 2560) ? 4 : kLowMRowsPerBlock;
  constexpr int kPairsPerBlock = kRowsPerBlock / 2;
  constexpr int kDownBlocks = kRank / kRowsPerBlock;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  static_assert(kDownChunks32 == 4);

  __shared__ u32x8 s_value[kThreads];
  __shared__ float s_square[kSlices];
  __shared__ float2 s_part[kSlices][kPairsPerBlock];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = (blockIdx.x >= kDownBlocks);
  int const first = (is_inject ? (blockIdx.x - kDownBlocks) : blockIdx.x) * kRowsPerBlock;
  int const col32 = warp * (kDownChunks32 * kSpan32) + quarter * kVecFp8;

  // Pre-wait: for H=2048 (0 spills pre-unpacked), keep full w_f16 pre-unpack hidden behind
  // pdl_wait()+norm for zero MMA-loop unpack latency; for H>=2560, hold compact 32B FP8 w_raw[4]
  // (32 regs instead of 64) to eliminate 96B spills while preserving 100% pre-wait MLP.
  constexpr bool kPreUnpack = (kHidden == 2048);
  u32x8 const scale = load32_stream_now(norm_w + tid * kVecBf16);
  u32x8 w_raw[kPreUnpack ? 1 : kDownChunks32];
  u32x8 w_f16[kPreUnpack ? (2 * kDownChunks32) : 1];
  bf16 const* ip = inject_bf16 + static_cast<int64_t>(first + (group < kRowsPerBlock ? group : 0)) * kWidth + col32;
  if constexpr (kPreUnpack) {
    if (!is_inject) {
      u32x8 raw[kDownChunks32];
      uint8_t const* wp = down_fp8 + static_cast<int64_t>(first + group) * kWidth + col32;
#pragma unroll
      for (int c = 0; c < kDownChunks32; ++c) {
        raw[c] = (group < kRowsPerBlock) ? load32_stream_now(wp + c * kSpan32) : u32x8{};
      }
      pdl_trigger(PDL);
#pragma unroll
      for (int c = 0; c < kDownChunks32; ++c) {
        if (group < kRowsPerBlock) {
          unpack_fp8x32_to_f16x32(raw[c], w_f16[2 * c], w_f16[2 * c + 1]);
        } else {
          w_f16[2 * c] = u32x8{};
          w_f16[2 * c + 1] = u32x8{};
        }
      }
    } else {
#pragma unroll
      for (int c = 0; c < kDownChunks32; ++c) {
        w_f16[2 * c] = (group < kRowsPerBlock) ? load32_stream_now(ip + c * kSpan32) : u32x8{};
        w_f16[2 * c + 1] = (group < kRowsPerBlock) ? load32_stream_now(ip + c * kSpan32 + kVecBf16) : u32x8{};
      }
      pdl_trigger(PDL);
#pragma unroll
      for (int c = 0; c < 2 * kDownChunks32; ++c) {
        if (group < kRowsPerBlock) {
          w_f16[c] = convert_bf16x16_to_f16x16(w_f16[c]);
        }
      }
    }
  } else {
    if (!is_inject) {
      uint8_t const* wp = down_fp8 + static_cast<int64_t>(first + group) * kWidth + col32;
#pragma unroll
      for (int c = 0; c < kDownChunks32; ++c) {
        if (group < kRowsPerBlock) {
          w_raw[c] = load32_stream_now(wp + c * kSpan32);
        }
      }
      pdl_trigger(PDL);
    } else {
      // Only 1 inject CTA total for H=2560 (4 rows): preload chunks 0..1 (32 regs) pre-wait; stream 2..3 in MMA.
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        if (group < kRowsPerBlock) {
          w_raw[2 * c] = load32_stream_now(ip + c * kSpan32);
          w_raw[2 * c + 1] = load32_stream_now(ip + c * kSpan32 + kVecBf16);
        }
      }
      pdl_trigger(PDL);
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
      value.v[i] = pack_bf16x2(fmaf(a, low_bf16(b), low_bf16(r)), fmaf(a, high_bf16(b), high_bf16(r)));
    }
    if (blockIdx.x == 0) {
      store32(x_out + tid * kVecBf16, value);
    }
  }
  if constexpr (WRITE_AUX) {
    if (blockIdx.x == 0) {
      s_value[tid] = value;
    }
  }

  float sum0 = 0.0f;
  float sum1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const a = low_bf16(value.v[i]);
    float const b = high_bf16(value.v[i]);
    sum0 = fmaf(a, a, sum0);
    sum1 = fmaf(b, b, sum1);
  }
  float sum = __fadd_rn(sum0, sum1);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, d));
  }
  if (lane == 0) s_square[warp] = sum;
  __syncthreads();

  if constexpr (WRITE_AUX) {
    if (blockIdx.x == 0) {
      if (tid < kStreamThreads) {
        u32x8 const v1 = s_value[tid + kStreamThreads];
        u32x8 const v2 = s_value[tid + 2 * kStreamThreads];
        u32x8 const v3 = s_value[tid + 3 * kStreamThreads];
        u32x8 aux_v;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float const lo01 = __fadd_rn(low_bf16(value.v[i]), low_bf16(v1.v[i]));
          float const lo23 = __fadd_rn(low_bf16(v2.v[i]), low_bf16(v3.v[i]));
          float const hi01 = __fadd_rn(high_bf16(value.v[i]), high_bf16(v1.v[i]));
          float const hi23 = __fadd_rn(high_bf16(v2.v[i]), high_bf16(v3.v[i]));
          aux_v.v[i] = pack_bf16x2(
              __fmul_rn(__fadd_rn(lo01, lo23), kInvStreams),
              __fmul_rn(__fadd_rn(hi01, hi23), kInvStreams));
        }
        store32(aux_out + tid * kVecBf16, aux_v);
      }
      __syncthreads();
    }
  }

  float const* part = s_square + stream * kStreamWarps;
  float total = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
  if constexpr (kStreamWarps == 5) {
    total = __fadd_rn(total, part[4]);
  }
  float const factor = rsqrtf(fmaf(total, kInvHidden, eps));

  u32x8 val_f16;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    float const sf0 = fmaf(low_bf16(scale.v[i]), factor, factor);
    float const sf1 = fmaf(high_bf16(scale.v[i]), factor, factor);
    uint32_t const bf2 = pack_bf16x2(__fmul_rn(low_bf16(pair), sf0), __fmul_rn(high_bf16(pair), sf1));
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
  if constexpr (kPreUnpack) {
#pragma unroll
    for (int c = 0; c < kDownChunks32; ++c) {
      u32x8 const a0 = s_value[smem_base + c * 8];
      u32x8 const a1 = s_value[smem_base + c * 8 + 1];
      mma16_low_f16(acc, a0, w_f16[2 * c]);
      mma16_low_f16(acc, a1, w_f16[2 * c + 1]);
    }
  } else if (!is_inject) {
#pragma unroll
    for (int c = 0; c < kDownChunks32; ++c) {
      // smem_base is independent of group -> 8-way hardware SMEM broadcast, 0 bank conflicts, 0 branch!
      u32x8 const a0 = s_value[smem_base + c * 8];
      u32x8 const a1 = s_value[smem_base + c * 8 + 1];
      mma16_low_fp8_k128(acc, a0, a1, w_raw[c]);
    }
  } else {
#pragma unroll
    for (int c = 0; c < kDownChunks32; ++c) {
      u32x8 const a0 = s_value[smem_base + c * 8];
      u32x8 const a1 = s_value[smem_base + c * 8 + 1];
      u32x8 w0, w1;
      if (c < 2) {
        w0 = convert_bf16x16_to_f16x16(w_raw[2 * c]);
        w1 = convert_bf16x16_to_f16x16(w_raw[2 * c + 1]);
      } else {
        w0 = convert_bf16x16_to_f16x16(load32_stream_nc(ip + c * kSpan32));
        w1 = convert_bf16x16_to_f16x16(load32_stream_nc(ip + c * kSpan32 + kVecBf16));
      }
      mma16_low_f16(acc, a0, w0);
      mma16_low_f16(acc, a1, w1);
    }
  }

  if (group == 0 && quarter < kPairsPerBlock) {
    s_part[warp][quarter] = make_float2(acc[0], acc[1]);
  }
  __syncthreads();

  // Parallel warp shuffle reduction across kPairsPerBlock warps (1 warp per output pair).
  if (warp < kPairsPerBlock) {
    float2 v = (lane < kSlices) ? s_part[lane][warp] : make_float2(0.0f, 0.0f);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      v.x = __fadd_rn(v.x, __shfl_xor_sync(kFull, v.x, d));
      v.y = __fadd_rn(v.y, __shfl_xor_sync(kFull, v.y, d));
    }
    if (lane == 0) {
      int const out_idx = first + 2 * warp;
      if (is_inject) {
        gate_out[out_idx] = v.x;
        gate_out[out_idx + 1] = v.y;
      } else {
        float const a = __fmul_rn(__fmul_rn(v.x, __ldg(s_down + out_idx)), kInvStreams);
        float const b = __fmul_rn(__fmul_rn(v.y, __ldg(s_down + out_idx + 1)), kInvStreams);
        store_t_pair<T_IS_FP16>(
            reinterpret_cast<uint16_t*>(t_out) + out_idx,
            __fmul_rn(a, fast_sigmoid(a)),
            __fmul_rn(b, fast_sigmoid(b)));
      }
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
  constexpr int kThreads = kHidden / kVecBf16;  // 128 (H=2048), 160 (H=2560), 192 (H=3072), 256 (H=4096)
  constexpr int kWarps = kThreads / 32;         // 4, 5, 6, 8
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kFp8WeightBytes = kRank * kWidth;
  constexpr int kInjectBytes = kStreams * kWidth * static_cast<int>(sizeof(bf16));
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);

  __shared__ float s_square[kWarps];

  int const tid = threadIdx.x;
  int const m = blockIdx.x / kStreams;
  int const stream = blockIdx.x % kStreams;
  int64_t const offset = static_cast<int64_t>(blockIdx.x) * kHidden + tid * kVecBf16;

  // Pre-wait independent work: load norm_w (coherent so ptxas keeps it strictly before pdl_wait),
  // trigger K1 immediately; under PDL K1/K2 already stream weights directly via 32B .nc loads,
  // so skip redundant K0 L2 prefetches that delay norm completion and contend with K1/K2.
  u32x8 const scale = load32_stream_coherent(norm_w + stream * kHidden + tid * kVecBf16);
  pdl_trigger(PDL);
  if constexpr (PREFETCH && !PDL) {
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
      value.v[i] = pack_bf16x2(fmaf(a, low_bf16(b), low_bf16(r)), fmaf(a, high_bf16(b), high_bf16(r)));
    }
    store32(x_out + offset, value);
  }

  float sum0 = 0.0f;
  float sum1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const a = low_bf16(value.v[i]);
    float const b = high_bf16(value.v[i]);
    sum0 = fmaf(a, a, sum0);
    sum1 = fmaf(b, b, sum1);
  }
  float sum = __fadd_rn(sum0, sum1);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, d));
  }
  if ((tid & 31) == 0) s_square[tid >> 5] = sum;
  __syncthreads();

  float total = __fadd_rn(__fadd_rn(s_square[0], s_square[2]), __fadd_rn(s_square[1], s_square[3]));
  if constexpr (kWarps >= 5) total = __fadd_rn(total, s_square[4]);
  if constexpr (kWarps >= 6) total = __fadd_rn(total, s_square[5]);
  if constexpr (kWarps >= 7) total = __fadd_rn(total, s_square[6]);
  if constexpr (kWarps >= 8) total = __fadd_rn(total, s_square[7]);
  float const factor = rsqrtf(fmaf(total, kInvHidden, eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    float const sf0 = fmaf(low_bf16(scale.v[i]), factor, factor);
    float const sf1 = fmaf(high_bf16(scale.v[i]), factor, factor);
    value.v[i] = pack_bf16x2(__fmul_rn(low_bf16(pair), sf0), __fmul_rn(high_bf16(pair), sf1));
  }
  store32(normed + offset, value);
}

// K0-aux: Parallel 4-stream per-token combine + Gemma RMSNorm + zero-atomic aux_out stream-mean.
// Processes all 4 HC streams concurrently in 4*(H/16) threads with a single __syncthreads() (no serial stream loop).
// Launched ONLY when aux_out != nullptr so non-aux layers run untouched boundary_norm_fp8_kernel.
template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool PREFETCH, bool PDL>
__global__ void __launch_bounds__((kStreams * kHidden) / kVecBf16) boundary_norm_aux_fp8_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    uint8_t const* __restrict__ down_fp8,
    uint8_t const* __restrict__ up_fp8,
    bf16 const* __restrict__ inject_bf16,
    bf16* __restrict__ normed,
    bf16* __restrict__ aux_out,
    int64_t aux_stride,
    float eps) {
  constexpr int kStreamThreads = kHidden / kVecBf16;  // 128 (H=2048), 160 (H=2560), 192 (H=3072), 256 (H=4096)
  constexpr int kThreads = kStreams * kStreamThreads; // 512, 640, 768, 1024
  constexpr int kWarps = kThreads / 32;               // 16, 20, 24, 32
  constexpr int kStreamWarps = kStreamThreads / 32;   // 4, 5, 6, 8
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kFp8WeightBytes = kRank * kWidth;
  constexpr int kInjectBytes = kStreams * kWidth * static_cast<int>(sizeof(bf16));
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);

  // Stream 0 stays live in registers; only streams 1..3 stage in SMEM (-25% SMEM & traffic).
  __shared__ u32x8 s_val[(kStreams - 1) * kStreamThreads];
  __shared__ float s_square[kWarps];

  int const tid = threadIdx.x;
  int const m = blockIdx.x;
  int const stream = tid / kStreamThreads;
  int const col_t = tid % kStreamThreads;
  int64_t const offset = static_cast<int64_t>(m) * kWidth + tid * kVecBf16;

  u32x8 const scale = load32_stream_coherent(norm_w + tid * kVecBf16);
  pdl_trigger(PDL);
  if constexpr (PREFETCH && !PDL) {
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
    u32x8 const block = load32(y + static_cast<int64_t>(m) * kHidden + col_t * kVecBf16);
    float const a = gate_scale(read_gate_dot<GATE_PARTIAL>(gate_in, m, stream));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const r = value.v[i];
      uint32_t const b = block.v[i];
      value.v[i] = pack_bf16x2(fmaf(a, low_bf16(b), low_bf16(r)), fmaf(a, high_bf16(b), high_bf16(r)));
    }
    store32(x_out + offset, value);
  }
  if (tid >= kStreamThreads) {
    s_val[tid - kStreamThreads] = value;
  }

  float sum0 = 0.0f;
  float sum1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const lo = low_bf16(value.v[i]);
    float const hi = high_bf16(value.v[i]);
    sum0 = fmaf(lo, lo, sum0);
    sum1 = fmaf(hi, hi, sum1);
  }
  float sum = __fadd_rn(sum0, sum1);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, d));
  }
  if ((tid & 31) == 0) s_square[tid >> 5] = sum;
  __syncthreads();

  if (tid < kStreamThreads) {
    u32x8 const v1 = s_val[tid];
    u32x8 const v2 = s_val[tid + kStreamThreads];
    u32x8 const v3 = s_val[tid + 2 * kStreamThreads];
    u32x8 aux_v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float const lo01 = __fadd_rn(low_bf16(value.v[i]), low_bf16(v1.v[i]));
      float const lo23 = __fadd_rn(low_bf16(v2.v[i]), low_bf16(v3.v[i]));
      float const hi01 = __fadd_rn(high_bf16(value.v[i]), high_bf16(v1.v[i]));
      float const hi23 = __fadd_rn(high_bf16(v2.v[i]), high_bf16(v3.v[i]));
      aux_v.v[i] = pack_bf16x2(
          __fmul_rn(__fadd_rn(lo01, lo23), kInvStreams),
          __fmul_rn(__fadd_rn(hi01, hi23), kInvStreams));
    }
    store32(aux_out + static_cast<int64_t>(m) * aux_stride + tid * kVecBf16, aux_v);
  }

  float const* part = s_square + stream * kStreamWarps;
  float total = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
  if constexpr (kStreamWarps >= 5) total = __fadd_rn(total, part[4]);
  if constexpr (kStreamWarps >= 6) total = __fadd_rn(total, part[5]);
  if constexpr (kStreamWarps >= 7) total = __fadd_rn(total, part[6]);
  if constexpr (kStreamWarps >= 8) total = __fadd_rn(total, part[7]);
  float const factor = rsqrtf(fmaf(total, kInvHidden, eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    float const sf0 = fmaf(low_bf16(scale.v[i]), factor, factor);
    float const sf1 = fmaf(high_bf16(scale.v[i]), factor, factor);
    value.v[i] = pack_bf16x2(__fmul_rn(low_bf16(pair), sf0), __fmul_rn(high_bf16(pair), sf1));
  }
  store32(normed + offset, value);
}

// K1 fallback: Rowwise-FP8 down projection + optional BF16 inject CTA (4 rows/CTA, 16 warps).
// Compact pre-wait FP8 storage + on-the-fly 1-op FP8->FP16 unpack -> 0 local spills on all shapes.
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
  constexpr int kDownChunks32 = kWidth / kTileSlices / kSpan32;  // 4 (H=2048), 5 (H=2560), 6 (H=3072), 8 (H=4096)
  constexpr int R = kTileRankRows;
  // Cap pre-wait FP8 register queue at 4 chunks (32 regs) when HIGH=true or H>=3072 to keep
  // 0 local spills within 128-reg launch_bounds(512), software-pipelining tail chunks into the ring.
  constexpr int kPreChunks = (kDownChunks32 <= 4) ? kDownChunks32 : (HIGH ? 4 : 5);
  constexpr int kInjPreChunks = kPreChunks / 2;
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
  uint8_t const* wp = down_fp8 + static_cast<int64_t>(first + (group < R ? group : 0)) * kWidth + col32;
  bf16 const* ip = inject_bf16 + static_cast<int64_t>(group < R ? group : 0) * kWidth + col32;

  u32x8 w_raw[kPreChunks];
  if (!is_inject) {
#pragma unroll
    for (int c = 0; c < kPreChunks; ++c) {
      if (group < R) w_raw[c] = load32_stream_now(wp + c * kSpan32);
    }
  } else {
#pragma unroll
    for (int c = 0; c < kInjPreChunks; ++c) {
      if (group < R) {
        w_raw[2 * c] = load32_stream_now(ip + c * kSpan32);
        w_raw[2 * c + 1] = load32_stream_now(ip + c * kSpan32 + kVecBf16);
      }
    }
  }

  pdl_trigger(PDL);
  pdl_wait(PDL);

#pragma unroll
  for (int c = 0; c < kDownChunks32; ++c) {
    u32x8 const low0 = convert_bf16x16_to_f16x16(load32(low_ptr + c * kSpan32));
    u32x8 const low1 = convert_bf16x16_to_f16x16(load32(low_ptr + c * kSpan32 + kVecBf16));
    u32x8 high0{}, high1{};
    if constexpr (HIGH) {
      high0 = convert_bf16x16_to_f16x16(load32(high_ptr + c * kSpan32));
      high1 = convert_bf16x16_to_f16x16(load32(high_ptr + c * kSpan32 + kVecBf16));
    }
    if (!is_inject) {
      int const slot = (kPreChunks == kDownChunks32) ? c : (c % kPreChunks);
      if constexpr (HIGH) {
        mma16_tile_fp8_k128(acc, low0, low1, high0, high1, w_raw[slot]);
      } else {
        mma16_low_fp8_k128(acc, low0, low1, w_raw[slot]);
      }
      if constexpr (kPreChunks < kDownChunks32) {
        if (c + kPreChunks < kDownChunks32 && group < R) {
          w_raw[slot] = load32_stream_nc(wp + (c + kPreChunks) * kSpan32);
        }
      }
    } else {
      u32x8 w0, w1;
      if (c < kInjPreChunks) {
        w0 = convert_bf16x16_to_f16x16(w_raw[2 * c]);
        w1 = convert_bf16x16_to_f16x16(w_raw[2 * c + 1]);
      } else {
        w0 = (group < R) ? convert_bf16x16_to_f16x16(load32_stream_nc(ip + c * kSpan32)) : u32x8{};
        w1 = (group < R) ? convert_bf16x16_to_f16x16(load32_stream_nc(ip + c * kSpan32 + kVecBf16)) : u32x8{};
      }
      if constexpr (HIGH) {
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
      float const sc0 = __ldg(s_down + first + 2 * pair);
      float const sc1 = __ldg(s_down + first + 2 * pair + 1);
      float const a = __fmul_rn(__fmul_rn(sum[0].x, sc0), kInvStreams);
      float const b = __fmul_rn(__fmul_rn(sum[0].y, sc1), kInvStreams);
      store_t_pair<T_IS_FP16>(
          reinterpret_cast<uint16_t*>(t_out) + row * kRank + first + 2 * pair,
          __fmul_rn(a, fast_sigmoid(a)),
          __fmul_rn(b, fast_sigmoid(b)));
    }
  }
}

// K2 (M=1 fast-path & fallback): Rowwise-FP8 up projection + sigmoid-gated mean across 4 HC streams.
// Zero SMEM, zero __syncthreads(), 256/320 CTAs (100% SM120 coverage at M=1), compact pre-wait FP8
// loads (.nc.L1::no_allocate.L2::256B), on-the-fly 1-op unpack, single-chunk t_in streaming, fast_sigmoid.
template <int kHidden, int kRank, bool FULL_LOW, bool HIGH, bool T_IS_FP16, bool PDL>
__global__ void __launch_bounds__(kUpWarps * 32) up_mix_fp8_kernel(
    void const* __restrict__ t_in,
    uint8_t const* __restrict__ up_fp8,
    float const* __restrict__ s_up,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out,
    int rows) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kUpChunks32 = kRank / kSpan32;           // 2 (R=256, 320), 3 (R=384), 4 (R=512)
  constexpr bool kUpTail16 = (kRank % kSpan32) != 0;     // false (256, 384, 512), true (320)
  static_assert(kRank % kSpan16 == 0);

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const base = (blockIdx.x * kUpWarps + (tid >> 5)) * 2;
  int const source = (group & 3) * kHidden + base + (group >> 2);

  // Pre-wait: issue ALL up_fp8 compact 32B loads back-to-back (max MLP!), then trigger downstream!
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
  pdl_wait(PDL);

  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;
  uint16_t const* t_low_row =
      reinterpret_cast<uint16_t const*>(t_in) + static_cast<int64_t>(has_low ? group : 0) * kRank;
  uint16_t const* t_high_row =
      reinterpret_cast<uint16_t const*>(t_in) + static_cast<int64_t>(has_high ? (group + 8) : 0) * kRank;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int c = 0; c < kUpChunks32; ++c) {
    int const off0 = c * kSpan32 + quarter * kVecFp8;
    int const off1 = off0 + kVecBf16;
    u32x8 low0 = load32(t_low_row + off0);
    u32x8 low1 = load32(t_low_row + off1);
    if constexpr (!T_IS_FP16) {
      low0 = convert_bf16x16_to_f16x16(low0);
      low1 = convert_bf16x16_to_f16x16(low1);
    }
    if constexpr (HIGH) {
      u32x8 high0 = load32(t_high_row + off0);
      u32x8 high1 = load32(t_high_row + off1);
      if constexpr (!T_IS_FP16) {
        high0 = convert_bf16x16_to_f16x16(high0);
        high1 = convert_bf16x16_to_f16x16(high1);
      }
      mma16_tile_fp8_k128(acc, low0, low1, high0, high1, raw[c]);
    } else {
      mma16_low_fp8_k128(acc, low0, low1, raw[c]);
    }
  }
  if constexpr (kUpTail16) {
    int const off_tail = kUpChunks32 * kSpan32 + quarter * kVecBf16;
    u32x8 low_t = load32(t_low_row + off_tail);
    if constexpr (!T_IS_FP16) {
      low_t = convert_bf16x16_to_f16x16(low_t);
    }
    if constexpr (HIGH) {
      u32x8 high_t = load32(t_high_row + off_tail);
      if constexpr (!T_IS_FP16) {
        high_t = convert_bf16x16_to_f16x16(high_t);
      }
      mma16_tile_fp8_k64(acc, low_t, high_t, raw_tail);
    } else {
      mma16_low_fp8_k64(acc, low_t, raw_tail);
    }
  }

  float value00 = 0.0f;
  float value01 = 0.0f;
  if (has_low) {
    bf16 const* row = normed + static_cast<int64_t>(group) * kWidth + column;
    value00 = __bfloat162float(row[stream * kHidden]);
    value01 = __bfloat162float(row[(stream + 1) * kHidden]);
  }
  float mixed = fmaf(fast_sigmoid(__fmul_rn(acc[0], sc0)), value00,
                     __fmul_rn(fast_sigmoid(__fmul_rn(acc[1], sc1)), value01));
  mixed = __fadd_rn(mixed, __shfl_xor_sync(kFull, mixed, 1));
  bool const writer = (quarter & 1) == 0;
  if (has_low && writer) {
    out[static_cast<int64_t>(group) * kHidden + column] = __float2bfloat16_rn(__fmul_rn(mixed, kInvStreams));
  }
  if constexpr (HIGH) {
    float value10 = 0.0f;
    float value11 = 0.0f;
    if (has_high) {
      bf16 const* row = normed + static_cast<int64_t>(group + 8) * kWidth + column;
      value10 = __bfloat162float(row[stream * kHidden]);
      value11 = __bfloat162float(row[(stream + 1) * kHidden]);
    }
    float upper = fmaf(fast_sigmoid(__fmul_rn(acc[2], sc0)), value10,
                       __fmul_rn(fast_sigmoid(__fmul_rn(acc[3], sc1)), value11));
    upper = __fadd_rn(upper, __shfl_xor_sync(kFull, upper, 1));
    if (has_high && writer) {
      out[static_cast<int64_t>(group + 8) * kHidden + column] = __float2bfloat16_rn(__fmul_rn(upper, kInvStreams));
    }
  }
}

// =============================================================================
// Path 3 (M = 9..16): High-throughput SM120 Tensor-Core M=16 PDL kernels
//   - K1: Full-MMA N_TILE=32 (RN=4) + 16-way deterministic split-K with
//         self-resetting L2 last-CTA reduction -> 1 K-chunk/warp (zero K-loop!),
//         100% pre-wait 32B FP8 weight prefetch (4x DRAM MLP), 8x less normed
//         L2 traffic & BF16->FP16 ALU, 100% TC utilization, zero t_raw atomics.
//   - K2: BLOCK_J=16 contiguous H-cols/CTA (4 warps, 1 HC stream/warp, RN=2),
//         compact FP8 pre-wait weight storage + on-the-fly cvt.rn.f16x2.e4m3x2
//         unpack + single-chunk streaming t_in (<=102 regs, zero spills even at
//         H=4096/R=512), 8x less t_in traffic, and 4.6 KB SMEM gate transpose
//         for 100% coalesced 32B normed loads & 32B out stores.
// =============================================================================

struct M16Workspace {
  float* partials = nullptr;
  uint32_t* counters = nullptr;
};

inline bool get_m16_workspace(int dev, cudaStream_t stream, float*& partials, uint32_t*& counters) {
  static M16Workspace g_ws[kMaxDevices];
  if (dev < 0 || dev >= kMaxDevices) {
    return false;
  }
  M16Workspace& ws = g_ws[dev];
  if (ws.partials == nullptr) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t const cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
      return false;
    }
    float* p = nullptr;
    uint32_t* c = nullptr;
    if (cudaMalloc(&p, kM16PartialsFloats * sizeof(float)) != cudaSuccess) {
      return false;
    }
    if (cudaMalloc(&c, kM16CountersCount * sizeof(uint32_t)) != cudaSuccess) {
      cudaFree(p);
      return false;
    }
    C10_CUDA_CHECK(cudaMemset(c, 0, kM16CountersCount * sizeof(uint32_t)));
    ws.partials = p;
    ws.counters = c;
  }
  partials = ws.partials;
  counters = ws.counters;
  return true;
}

template <int kPartialStride>
__device__ __forceinline__ float2 reduce16_l2_cg(float const* __restrict__ p_block, int off) {
  float2 acc4[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    float2 const v0 = load_f32x2_cg(p_block + (g * 4 + 0) * kPartialStride + off);
    float2 const v1 = load_f32x2_cg(p_block + (g * 4 + 1) * kPartialStride + off);
    float2 const v2 = load_f32x2_cg(p_block + (g * 4 + 2) * kPartialStride + off);
    float2 const v3 = load_f32x2_cg(p_block + (g * 4 + 3) * kPartialStride + off);
    float2 const s01 = make_float2(__fadd_rn(v0.x, v1.x), __fadd_rn(v0.y, v1.y));
    float2 const s23 = make_float2(__fadd_rn(v2.x, v3.x), __fadd_rn(v2.y, v3.y));
    acc4[g] = make_float2(__fadd_rn(s01.x, s23.x), __fadd_rn(s01.y, s23.y));
  }
  float2 const t01 = make_float2(__fadd_rn(acc4[0].x, acc4[1].x), __fadd_rn(acc4[0].y, acc4[1].y));
  float2 const t23 = make_float2(__fadd_rn(acc4[2].x, acc4[3].x), __fadd_rn(acc4[2].y, acc4[3].y));
  return make_float2(__fadd_rn(t01.x, t23.x), __fadd_rn(t01.y, t23.y));
}

template <int kSplitK, int kPartialStride>
__device__ __forceinline__ float4 reduce_sk_f4_cg(float const* __restrict__ p_block, int off) {
  if constexpr (kSplitK == 4) {
    float4 const v0 = load_f32x4_cg(p_block + 0 * kPartialStride + off);
    float4 const v1 = load_f32x4_cg(p_block + 1 * kPartialStride + off);
    float4 const v2 = load_f32x4_cg(p_block + 2 * kPartialStride + off);
    float4 const v3 = load_f32x4_cg(p_block + 3 * kPartialStride + off);
    return make_float4(
        __fadd_rn(__fadd_rn(v0.x, v1.x), __fadd_rn(v2.x, v3.x)),
        __fadd_rn(__fadd_rn(v0.y, v1.y), __fadd_rn(v2.y, v3.y)),
        __fadd_rn(__fadd_rn(v0.z, v1.z), __fadd_rn(v2.z, v3.z)),
        __fadd_rn(__fadd_rn(v0.w, v1.w), __fadd_rn(v2.w, v3.w)));
  } else {
    constexpr int kGroups = kSplitK / 4;
    float4 acc[kGroups];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      float4 const v0 = load_f32x4_cg(p_block + (g * 4 + 0) * kPartialStride + off);
      float4 const v1 = load_f32x4_cg(p_block + (g * 4 + 1) * kPartialStride + off);
      float4 const v2 = load_f32x4_cg(p_block + (g * 4 + 2) * kPartialStride + off);
      float4 const v3 = load_f32x4_cg(p_block + (g * 4 + 3) * kPartialStride + off);
      acc[g] = make_float4(
          __fadd_rn(__fadd_rn(v0.x, v1.x), __fadd_rn(v2.x, v3.x)),
          __fadd_rn(__fadd_rn(v0.y, v1.y), __fadd_rn(v2.y, v3.y)),
          __fadd_rn(__fadd_rn(v0.z, v1.z), __fadd_rn(v2.z, v3.z)),
          __fadd_rn(__fadd_rn(v0.w, v1.w), __fadd_rn(v2.w, v3.w)));
    }
    if constexpr (kGroups == 2) {
      return make_float4(
          __fadd_rn(acc[0].x, acc[1].x), __fadd_rn(acc[0].y, acc[1].y),
          __fadd_rn(acc[0].z, acc[1].z), __fadd_rn(acc[0].w, acc[1].w));
    } else {
      float4 const t01 = make_float4(
          __fadd_rn(acc[0].x, acc[1].x), __fadd_rn(acc[0].y, acc[1].y),
          __fadd_rn(acc[0].z, acc[1].z), __fadd_rn(acc[0].w, acc[1].w));
      float4 const t23 = make_float4(
          __fadd_rn(acc[2].x, acc[3].x), __fadd_rn(acc[2].y, acc[3].y),
          __fadd_rn(acc[2].z, acc[3].z), __fadd_rn(acc[2].w, acc[3].w));
      return make_float4(
          __fadd_rn(t01.x, t23.x), __fadd_rn(t01.y, t23.y),
          __fadd_rn(t01.z, t23.z), __fadd_rn(t01.w, t23.w));
    }
  }
}

constexpr int kM16DownSplitK = 8;

template <int kHidden, int kRank, bool T_IS_FP16, bool PDL, bool HIGH = true, int kRankTile = kM16RankTile>
__global__ void __launch_bounds__(((kStreams * kHidden) / (kM16DownSplitK * kSpan32)) * 32) boundary_down_m16_fp8_kernel(
    bf16 const* __restrict__ normed,
    uint8_t const* __restrict__ down_fp8,
    float const* __restrict__ s_down,
    bf16 const* __restrict__ inject_bf16,
    void* __restrict__ t_out,
    float* __restrict__ gate_out,
    float* __restrict__ t_partial,
    uint32_t* __restrict__ counters,
    int rows) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kM16Warps = kWidth / (kM16DownSplitK * kSpan32);  // 8 (H=2048), 10 (H=2560), 12 (H=3072), 16 (H=4096)
  constexpr int kM16Threads = kM16Warps * 32;                     // 256, 320, 384, 512
  constexpr int kRN = kRankTile / 8;                              // 2 (kRankTile=16), 4 (kRankTile=32)
  constexpr int kNBlocks = kRank / kRankTile;                     // 16 (H=2048/16), 20 (H=2560/16), 8..16 (32)
  constexpr int kRowsCap = HIGH ? kMaxRows : 8;
  constexpr int kPartialStride = kRowsCap * kRankTile;            // 128/256/512 floats per (nb, sk) slice
  constexpr int kQuadsPerRow = kRankTile / 4;                     // 4 (16) or 8 (32)
  constexpr int kQuadShift = (kRankTile == 16) ? 2 : 3;
  constexpr int kQuadMask = kQuadsPerRow - 1;
  static_assert(kWidth == kM16DownSplitK * kM16Warps * kSpan32);
  static_assert(kRankTile == 16 || kRankTile == 32);
  static_assert(kRank % kRankTile == 0);
  static_assert(kNBlocks + 1 <= kMaxM16NBlocks);

  // +1 float2 padding eliminates 8-way SMEM bank conflicts across groups 0..7.
  __shared__ float2 s_part[kM16Warps][kRowsCap][kRankTile / 2 + 1];
  __shared__ uint32_t s_is_last;

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const nb = static_cast<int>(blockIdx.x);
  int const sk = static_cast<int>(blockIdx.y);
  bool const is_inject = (nb == kNBlocks);
  int const first = nb * kRankTile;
  int const col32 = (sk * kM16Warps + warp) * kSpan32 + quarter * kVecFp8;

  // Pre-PDL-wait: issue ALL kRN FP8 weight tile loads back-to-back (.nc), then trigger K2.
  u32x8 w_raw[kRN];
  if (!is_inject) {
    uint8_t const* wp = down_fp8 + static_cast<int64_t>(first + group) * kWidth + col32;
#pragma unroll
    for (int r = 0; r < kRN; ++r) {
      w_raw[r] = load32_stream_now(wp + static_cast<int64_t>(r * 8) * kWidth);
    }
    pdl_trigger(PDL);
  } else {
    bf16 const* ip = inject_bf16 + static_cast<int64_t>(group < kStreams ? group : 0) * kWidth + col32;
    if (group < kStreams) {
      w_raw[0] = load32_stream_now(ip);
      w_raw[1] = load32_stream_now(ip + kVecBf16);
    }
    pdl_trigger(PDL);
    if (group < kStreams) {
      w_raw[0] = convert_bf16x16_to_f16x16(w_raw[0]);
      w_raw[1] = convert_bf16x16_to_f16x16(w_raw[1]);
    }
  }

  pdl_wait(PDL);

  // Load & convert normed ONCE across all kRN N-tiles with zero branch divergence.
  int const low_row = HIGH ? group : ((group < rows) ? group : 0);
  bf16 const* low_ptr = normed + static_cast<int64_t>(low_row) * kWidth + col32;
  u32x8 const low0_raw = load32(low_ptr);
  u32x8 const low1_raw = load32(low_ptr + kVecBf16);

  bool const has_high = HIGH ? (group + 8 < rows) : false;
  u32x8 high0_raw{}, high1_raw{};
  if constexpr (HIGH) {
    bf16 const* high_ptr = normed + static_cast<int64_t>(has_high ? (group + 8) : 0) * kWidth + col32;
    high0_raw = load32(high_ptr);
    high1_raw = load32(high_ptr + kVecBf16);
  }

  u32x8 const low0 = convert_bf16x16_to_f16x16(low0_raw);
  u32x8 const low1 = convert_bf16x16_to_f16x16(low1_raw);
  u32x8 high0{}, high1{};
  if constexpr (HIGH) {
    high0 = convert_bf16x16_to_f16x16(high0_raw);
    high1 = convert_bf16x16_to_f16x16(high1_raw);
  }

  float acc[kRN][4];
#pragma unroll
  for (int r = 0; r < kRN; ++r) {
    acc[r][0] = 0.0f;
    acc[r][1] = 0.0f;
    acc[r][2] = 0.0f;
    acc[r][3] = 0.0f;
  }

  if (!is_inject) {
#pragma unroll
    for (int r = 0; r < kRN; ++r) {
      if constexpr (HIGH) {
        mma16_tile_fp8_k128(acc[r], low0, low1, high0, high1, w_raw[r]);
      } else {
        mma16_low_fp8_k128(acc[r], low0, low1, w_raw[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < kRN; ++r) {
      s_part[warp][group][r * 4 + quarter] = make_float2(acc[r][0], acc[r][1]);
      if constexpr (HIGH) {
        if (has_high) {
          s_part[warp][group + 8][r * 4 + quarter] = make_float2(acc[r][2], acc[r][3]);
        }
      }
    }
  } else {
    if constexpr (HIGH) {
      mma16_tile_f16(acc[0], low0, high0, w_raw[0]);
      mma16_tile_f16(acc[0], low1, high1, w_raw[1]);
    } else {
      mma16_low_f16(acc[0], low0, w_raw[0]);
      mma16_low_f16(acc[0], low1, w_raw[1]);
    }
    if (quarter < 2) {
      s_part[warp][group][quarter] = make_float2(acc[0][0], acc[0][1]);
      if constexpr (HIGH) {
        if (has_high) {
          s_part[warp][group + 8][quarter] = make_float2(acc[0][2], acc[0][3]);
        }
      }
    }
  }
  __syncthreads();

  // Reduce intra-CTA warps and store 16B float4 coalesced partials directly to L2 (cg).
  float* const p_block = t_partial + static_cast<int64_t>(nb) * (kM16DownSplitK * kPartialStride);
  float* const p_my = p_block + static_cast<int64_t>(sk) * kPartialStride;

  if (!is_inject) {
    int const total_quads = rows * kQuadsPerRow;
    if (tid < total_quads) {
      int const row = tid >> kQuadShift;
      int const q = tid & kQuadMask;
      float2 s0 = s_part[0][row][2 * q];
      float2 s1 = s_part[0][row][2 * q + 1];
#pragma unroll
      for (int w = 1; w < kM16Warps; ++w) {
        float2 const v0 = s_part[w][row][2 * q];
        float2 const v1 = s_part[w][row][2 * q + 1];
        s0.x = __fadd_rn(s0.x, v0.x);
        s0.y = __fadd_rn(s0.y, v0.y);
        s1.x = __fadd_rn(s1.x, v1.x);
        s1.y = __fadd_rn(s1.y, v1.y);
      }
      store_f32x4_cg(p_my + row * kRankTile + 4 * q, make_float4(s0.x, s0.y, s1.x, s1.y));
    }
  } else {
    if (tid < rows) {
      float2 s0 = s_part[0][tid][0];
      float2 s1 = s_part[0][tid][1];
#pragma unroll
      for (int w = 1; w < kM16Warps; ++w) {
        float2 const v0 = s_part[w][tid][0];
        float2 const v1 = s_part[w][tid][1];
        s0.x = __fadd_rn(s0.x, v0.x);
        s0.y = __fadd_rn(s0.y, v0.y);
        s1.x = __fadd_rn(s1.x, v1.x);
        s1.y = __fadd_rn(s1.y, v1.y);
      }
      store_f32x4_cg(p_my + tid * kRankTile, make_float4(s0.x, s0.y, s1.x, s1.y));
    }
  }

  // Ensure every thread's L2 store is visible before incrementing the arrival counter.
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(prev)
                 : "l"(counters + nb), "r"(1u)
                 : "memory");
    uint32_t const last = (prev + 1u == static_cast<uint32_t>(kM16DownSplitK)) ? 1u : 0u;
    if (last) {
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(counters + nb), "r"(0u) : "memory");
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last CTA reduces all 8 L2 partials via 16B float4 loads in deterministic order.
  if (!is_inject) {
    int const total_quads = rows * kQuadsPerRow;
    if (tid < total_quads) {
      int const row = tid >> kQuadShift;
      int const q = tid & kQuadMask;
      float4 const tot = reduce_sk_f4_cg<kM16DownSplitK, kPartialStride>(p_block, row * kRankTile + 4 * q);
      float4 const sc = *reinterpret_cast<float4 const*>(s_down + first + 4 * q);
      float const a0 = __fmul_rn(__fmul_rn(tot.x, sc.x), kInvStreams);
      float const a1 = __fmul_rn(__fmul_rn(tot.y, sc.y), kInvStreams);
      float const a2 = __fmul_rn(__fmul_rn(tot.z, sc.z), kInvStreams);
      float const a3 = __fmul_rn(__fmul_rn(tot.w, sc.w), kInvStreams);
      uint16_t* const dst = reinterpret_cast<uint16_t*>(t_out) + row * kRank + first + 4 * q;
      store_t_pair<T_IS_FP16>(dst, __fmul_rn(a0, fast_sigmoid(a0)), __fmul_rn(a1, fast_sigmoid(a1)));
      store_t_pair<T_IS_FP16>(dst + 2, __fmul_rn(a2, fast_sigmoid(a2)), __fmul_rn(a3, fast_sigmoid(a3)));
    }
  } else {
    if (tid < rows) {
      float4 const tot = reduce_sk_f4_cg<kM16DownSplitK, kPartialStride>(p_block, tid * kRankTile);
      *reinterpret_cast<float4*>(gate_out + tid * kStreams) = tot;
    }
  }
}

template <int kHidden, int kRank, bool T_IS_FP16, bool PDL, bool HIGH = true>
__global__ void __launch_bounds__(kStreams * 32) up_mix_m16_fp8_kernel(
    void const* __restrict__ t_in,
    uint8_t const* __restrict__ up_fp8,
    float const* __restrict__ s_up,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out,
    int rows) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kUpChunks32 = kRank / kSpan32;        // 2 (R=256, 320), 3 (R=384), 4 (R=512)
  constexpr bool kUpTail16 = (kRank % kSpan32) != 0;  // true (R=320), false otherwise
  constexpr int kPreChunks32 = (kUpChunks32 <= 3) ? kUpChunks32 : 2;
  constexpr int kRowsCap = HIGH ? kMaxRows : 8;
  static_assert(kRank % kSpan16 == 0);
  static_assert(kHidden % 16 == 0);

  __shared__ float s_gate[kStreams][kRowsCap][18];

  int const tid = threadIdx.x;
  int const warp = tid >> 5;       // HC stream s in 0..3
  int const lane = tid & 31;
  int const group = lane >> 2;     // 0..7
  int const quarter = lane & 3;    // 0..3
  int const j0 = static_cast<int>(blockIdx.x) * 16;

  int const row0 = warp * kHidden + j0 + group;
  int const row1 = row0 + 8;
  uint8_t const* wp0 = up_fp8 + static_cast<int64_t>(row0) * kRank;
  uint8_t const* wp1 = up_fp8 + static_cast<int64_t>(row1) * kRank;

  // Pre-wait: stream compact FP8 weights (.nc, half the regs of unpacked FP16!) + 4 rowwise scales.
  u32x8 w0_buf[kPreChunks32];
  u32x8 w1_buf[kPreChunks32];
  uint4 w0_tail{};
  uint4 w1_tail{};
#pragma unroll
  for (int c = 0; c < kPreChunks32; ++c) {
    int const off = c * kSpan32 + quarter * kVecFp8;
    w0_buf[c] = load32_stream_now(wp0 + off);
    w1_buf[c] = load32_stream_now(wp1 + off);
  }
  if constexpr (kUpTail16) {
    int const off_tail = kUpChunks32 * kSpan32 + quarter * kVecBf16;
    w0_tail = load16_stream_now(wp0 + off_tail);
    w1_tail = load16_stream_now(wp1 + off_tail);
  }

  int const sc_base = warp * kHidden + j0 + quarter * 2;
  float const sc00 = __ldg(s_up + sc_base);
  float const sc01 = __ldg(s_up + sc_base + 1);
  float const sc10 = __ldg(s_up + sc_base + 8);
  float const sc11 = __ldg(s_up + sc_base + 9);

  // Allow downstream projection (qkv_proj / in_proj_qkvz / router) to begin streaming weights.
  pdl_trigger(PDL);
  pdl_wait(PDL);

  int const m_base = static_cast<int>(blockIdx.y) << 4;
  int const rem = min(16, rows - m_base);
  int const low_row = m_base + ((group < rem) ? group : 0);
  uint16_t const* t_low = reinterpret_cast<uint16_t const*>(t_in) + static_cast<int64_t>(low_row) * kRank;
  bool const has_high = HIGH ? (group + 8 < rem) : false;
  uint16_t const* t_high =
      reinterpret_cast<uint16_t const*>(t_in) + static_cast<int64_t>(m_base + (has_high ? (group + 8) : 0)) * kRank;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int c = 0; c < kUpChunks32; ++c) {
    int const off0 = c * kSpan32 + quarter * kVecFp8;
    int const off1 = off0 + kVecBf16;
    u32x8 low0 = load32(t_low + off0);
    u32x8 low1 = load32(t_low + off1);
    if constexpr (!T_IS_FP16) {
      low0 = convert_bf16x16_to_f16x16(low0);
      low1 = convert_bf16x16_to_f16x16(low1);
    }
    int const slot = (kPreChunks32 == kUpChunks32) ? c : (c & 1);
    if constexpr (HIGH) {
      u32x8 high0 = load32(t_high + off0);
      u32x8 high1 = load32(t_high + off1);
      if constexpr (!T_IS_FP16) {
        high0 = convert_bf16x16_to_f16x16(high0);
        high1 = convert_bf16x16_to_f16x16(high1);
      }
      mma16_tile_fp8_k128(acc0, low0, low1, high0, high1, w0_buf[slot]);
      mma16_tile_fp8_k128(acc1, low0, low1, high0, high1, w1_buf[slot]);
    } else {
      mma16_low_fp8_k128(acc0, low0, low1, w0_buf[slot]);
      mma16_low_fp8_k128(acc1, low0, low1, w1_buf[slot]);
    }
    // Software-pipeline chunks 2..3 for R=512 into the just-consumed ring slot (zero extra regs!).
    if constexpr (kPreChunks32 < kUpChunks32) {
      if (c + kPreChunks32 < kUpChunks32) {
        int const next_off = (c + kPreChunks32) * kSpan32 + quarter * kVecFp8;
        w0_buf[slot] = load32_stream_nc(wp0 + next_off);
        w1_buf[slot] = load32_stream_nc(wp1 + next_off);
      }
    }
  }
  if constexpr (kUpTail16) {
    int const off_tail = kUpChunks32 * kSpan32 + quarter * kVecBf16;
    u32x8 low_t = load32(t_low + off_tail);
    if constexpr (!T_IS_FP16) {
      low_t = convert_bf16x16_to_f16x16(low_t);
    }
    if constexpr (HIGH) {
      u32x8 high_t = load32(t_high + off_tail);
      if constexpr (!T_IS_FP16) {
        high_t = convert_bf16x16_to_f16x16(high_t);
      }
      mma16_tile_fp8_k64(acc0, low_t, high_t, w0_tail);
      mma16_tile_fp8_k64(acc1, low_t, high_t, w1_tail);
    } else {
      mma16_low_fp8_k64(acc0, low_t, w0_tail);
      mma16_low_fp8_k64(acc1, low_t, w1_tail);
    }
  }

  // Stage fast-sigmoid gates in bank-conflict-free SMEM (2.3 KB for M<=8, 4.6 KB for M=9..16).
  int const c0 = quarter * 2;
  s_gate[warp][group][c0] = fast_sigmoid(__fmul_rn(acc0[0], sc00));
  s_gate[warp][group][c0 + 1] = fast_sigmoid(__fmul_rn(acc0[1], sc01));
  s_gate[warp][group][c0 + 8] = fast_sigmoid(__fmul_rn(acc1[0], sc10));
  s_gate[warp][group][c0 + 9] = fast_sigmoid(__fmul_rn(acc1[1], sc11));
  if constexpr (HIGH) {
    if (has_high) {
      s_gate[warp][group + 8][c0] = fast_sigmoid(__fmul_rn(acc0[2], sc00));
      s_gate[warp][group + 8][c0 + 1] = fast_sigmoid(__fmul_rn(acc0[3], sc01));
      s_gate[warp][group + 8][c0 + 8] = fast_sigmoid(__fmul_rn(acc1[2], sc10));
      s_gate[warp][group + 8][c0 + 9] = fast_sigmoid(__fmul_rn(acc1[3], sc11));
    }
  }
  __syncthreads();

  // 100% coalesced 32-byte normed reads (8 threads/row x 4B) + stream mean + 32-byte coalesced out stores.
  int const r_local = tid >> 3;
  int const col = (tid & 7) * 2;
  if (r_local < rem) {
    int const row = m_base + r_local;
    bf16 const* nrow = normed + static_cast<int64_t>(row) * kWidth + j0 + col;
    uint32_t const p0 = *reinterpret_cast<uint32_t const*>(nrow);
    uint32_t const p1 = *reinterpret_cast<uint32_t const*>(nrow + kHidden);
    uint32_t const p2 = *reinterpret_cast<uint32_t const*>(nrow + 2 * kHidden);
    uint32_t const p3 = *reinterpret_cast<uint32_t const*>(nrow + 3 * kHidden);
    float const sum0 = fmaf(
        s_gate[0][r_local][col], low_bf16(p0),
        fmaf(s_gate[1][r_local][col], low_bf16(p1),
             fmaf(s_gate[2][r_local][col], low_bf16(p2),
                  __fmul_rn(s_gate[3][r_local][col], low_bf16(p3)))));
    float const sum1 = fmaf(
        s_gate[0][r_local][col + 1], high_bf16(p0),
        fmaf(s_gate[1][r_local][col + 1], high_bf16(p1),
             fmaf(s_gate[2][r_local][col + 1], high_bf16(p2),
                  __fmul_rn(s_gate[3][r_local][col + 1], high_bf16(p3)))));
    __nv_bfloat162 const out2 = __floats2bfloat162_rn(__fmul_rn(sum0, kInvStreams), __fmul_rn(sum1, kInvStreams));
    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row) * kHidden + j0 + col) = out2;
  }
}

// =============================================================================
// Path 4 (M = 17..128): SM120 Wide Verify AOT CUDA PDL Tensor-Core kernels
//   - K0: Reuses zero-spill boundary_norm_fp8_kernel / boundary_norm_aux_fp8_kernel
//         (grid = M*4 or M for Aux=Y; 32B vectorized loads/stores, zero t_raw clear).
//   - K1: BM=32 (2 MMA M-tiles) x N_TILE=32 (RN=4) with adaptive deterministic
//         Last-CTA Split-K (kSplitK in {16, 8, 4} for M<=32, 33..96, 97..128):
//         * Pre-PDL-wait 32B FP8 weight loads (.nc.L1::no_allocate.L2::256B)
//         * Every loaded w_raw[4] reused across BOTH M-tiles (32 rows) in registers
//         * Optional BF16 inject fused as nb == kNBlocks -> direct [M, 4] gate_out
//         * Zero global float atomics, 100% deterministic Last-CTA reduction + SiLU
//   - K2: BLOCK_J=16 (4 warps = 4 HC streams) with register-resident w_up across
//         multi-M tile loop + double-buffered 9.2 KB SMEM gate transpose (only 1
//         __syncthreads() per 16-row tile, zero redundant SiLU, 32B coalesced I/O).
// =============================================================================

template <int kSplitK, int kPartialStride>
__device__ __forceinline__ float2 reduce_sk_l2_cg(float const* __restrict__ p_block, int off) {
  if constexpr (kSplitK == 4) {
    float2 const v0 = load_f32x2_cg(p_block + 0 * kPartialStride + off);
    float2 const v1 = load_f32x2_cg(p_block + 1 * kPartialStride + off);
    float2 const v2 = load_f32x2_cg(p_block + 2 * kPartialStride + off);
    float2 const v3 = load_f32x2_cg(p_block + 3 * kPartialStride + off);
    float2 const s01 = make_float2(__fadd_rn(v0.x, v1.x), __fadd_rn(v0.y, v1.y));
    float2 const s23 = make_float2(__fadd_rn(v2.x, v3.x), __fadd_rn(v2.y, v3.y));
    return make_float2(__fadd_rn(s01.x, s23.x), __fadd_rn(s01.y, s23.y));
  } else if constexpr (kSplitK == 8) {
    float2 acc2[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      float2 const v0 = load_f32x2_cg(p_block + (g * 4 + 0) * kPartialStride + off);
      float2 const v1 = load_f32x2_cg(p_block + (g * 4 + 1) * kPartialStride + off);
      float2 const v2 = load_f32x2_cg(p_block + (g * 4 + 2) * kPartialStride + off);
      float2 const v3 = load_f32x2_cg(p_block + (g * 4 + 3) * kPartialStride + off);
      float2 const s01 = make_float2(__fadd_rn(v0.x, v1.x), __fadd_rn(v0.y, v1.y));
      float2 const s23 = make_float2(__fadd_rn(v2.x, v3.x), __fadd_rn(v2.y, v3.y));
      acc2[g] = make_float2(__fadd_rn(s01.x, s23.x), __fadd_rn(s01.y, s23.y));
    }
    return make_float2(__fadd_rn(acc2[0].x, acc2[1].x), __fadd_rn(acc2[0].y, acc2[1].y));
  } else {
    return reduce16_l2_cg<kPartialStride>(p_block, off);
  }
}

template <int kHidden, int kRank, int kSplitK, int kKSteps, bool PDL>
__global__ void __launch_bounds__(((kStreams * kHidden) / (kSplitK * kKSteps * kSpan32)) * 32)
boundary_down_wide_fp8_kernel(
    bf16 const* __restrict__ normed,
    uint8_t const* __restrict__ down_fp8,
    float const* __restrict__ s_down,
    bf16 const* __restrict__ inject_bf16,
    void* __restrict__ t_out,
    float* __restrict__ gate_out,
    float* __restrict__ t_partial,
    uint32_t* __restrict__ counters,
    int rows,
    bool t_is_fp16) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kWideWarps = kWidth / (kSplitK * kKSteps * kSpan32);
  constexpr int kWideThreads = kWideWarps * 32;
  constexpr int kNBlocks = kRank / kM16RankTile;               // 8, 10, 12, 16
  constexpr int kPartialStride = kWideBM * kM16RankTile;       // 1024 floats per (mb, nb, sk) slice
  constexpr int kSmemRows = (kWideWarps * kWideBM > 320) ? 16 : kWideBM;
  constexpr int kSmemPasses = (kSmemRows < kWideBM) ? 2 : 1;
  static_assert(kWidth == kSplitK * kKSteps * kWideWarps * kSpan32);
  static_assert(kRank % kM16RankTile == 0);
  static_assert(kNBlocks + 1 <= kMaxM16NBlocks);

  // +1 float2 padding eliminates 8-way SMEM bank conflicts; kSmemRows caps static SMEM <= 43.5 KB.
  __shared__ float2 s_part[kWideWarps][kSmemRows][kM16RankTile / 2 + 1];
  __shared__ uint32_t s_is_last;

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const nb = static_cast<int>(blockIdx.x);
  int const sk = static_cast<int>(blockIdx.y);
  int const mb = static_cast<int>(blockIdx.z);
  bool const is_inject = (nb == kNBlocks);
  int const first = nb * kM16RankTile;
  int const m0 = mb * kWideBM;
  int const rem = min(kWideBM, rows - m0);

  // Pre-PDL-wait: load ks=0 weights back-to-back (.nc.L1::no_allocate.L2::256B), then trigger K2.
  int const col0 = (sk * kKSteps * kWideWarps + warp) * kSpan32 + quarter * kVecFp8;
  uint8_t const* wp_base = down_fp8 + static_cast<int64_t>(first + group) * kWidth;
  bf16 const* ip_base = inject_bf16 + static_cast<int64_t>(group < kStreams ? group : 0) * kWidth;

  u32x8 w_raw[4];
  if (!is_inject) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      w_raw[r] = load32_stream_now(wp_base + static_cast<int64_t>(r * 8) * kWidth + col0);
    }
    pdl_trigger(PDL);
  } else {
    if (group < kStreams) {
      w_raw[0] = load32_stream_now(ip_base + col0);
      w_raw[1] = load32_stream_now(ip_base + col0 + kVecBf16);
    } else {
      w_raw[0] = u32x8{};
      w_raw[1] = u32x8{};
    }
    pdl_trigger(PDL);
    if (group < kStreams) {
      w_raw[0] = convert_bf16x16_to_f16x16(w_raw[0]);
      w_raw[1] = convert_bf16x16_to_f16x16(w_raw[1]);
    }
  }

  pdl_wait(PDL);

  float acc0[4][4] = {
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
  };
  float acc1[4][4] = {
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
  };

  bool const has_mt0_hi = (rem > 8);
  bool const has_mt1 = (rem > 16);
  bool const has_mt1_hi = (rem > 24);
  int const r0_lo = m0 + ((group < rem) ? group : 0);
  int const r0_hi = m0 + ((group + 8 < rem) ? (group + 8) : 0);
  int const r1_lo = m0 + ((group + 16 < rem) ? (group + 16) : 0);
  int const r1_hi = m0 + ((group + 24 < rem) ? (group + 24) : 0);

#pragma unroll
  for (int ks = 0; ks < kKSteps; ++ks) {
    int const col = ((sk * kKSteps + ks) * kWideWarps + warp) * kSpan32 + quarter * kVecFp8;
    if (ks > 0) {
      if (!is_inject) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          w_raw[r] = load32_stream_nc(wp_base + static_cast<int64_t>(r * 8) * kWidth + col);
        }
      } else {
        if (group < kStreams) {
          w_raw[0] = convert_bf16x16_to_f16x16(load32_stream_nc(ip_base + col));
          w_raw[1] = convert_bf16x16_to_f16x16(load32_stream_nc(ip_base + col + kVecBf16));
        }
      }
    }

    // M-tile 0: rows m0 .. m0+15 (normed loaded & converted ONCE across all 4 N-tiles).
    {
      bf16 const* p_lo = normed + static_cast<int64_t>(r0_lo) * kWidth + col;
      u32x8 const low0 = convert_bf16x16_to_f16x16(load32(p_lo));
      u32x8 const low1 = convert_bf16x16_to_f16x16(load32(p_lo + kVecBf16));
      if (has_mt0_hi) {
        bf16 const* p_hi = normed + static_cast<int64_t>(r0_hi) * kWidth + col;
        u32x8 const high0 = convert_bf16x16_to_f16x16(load32(p_hi));
        u32x8 const high1 = convert_bf16x16_to_f16x16(load32(p_hi + kVecBf16));
        if (!is_inject) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            mma16_tile_fp8_k128(acc0[r], low0, low1, high0, high1, w_raw[r]);
          }
        } else {
          mma16_tile_f16(acc0[0], low0, high0, w_raw[0]);
          mma16_tile_f16(acc0[0], low1, high1, w_raw[1]);
        }
      } else {
        if (!is_inject) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            mma16_low_fp8_k128(acc0[r], low0, low1, w_raw[r]);
          }
        } else {
          mma16_low_f16(acc0[0], low0, w_raw[0]);
          mma16_low_f16(acc0[0], low1, w_raw[1]);
        }
      }
    }

    // M-tile 1: rows m0+16 .. m0+31 (reuses exact same register-resident w_raw[0..3]!).
    if (has_mt1) {
      bf16 const* p_lo = normed + static_cast<int64_t>(r1_lo) * kWidth + col;
      u32x8 const low0 = convert_bf16x16_to_f16x16(load32(p_lo));
      u32x8 const low1 = convert_bf16x16_to_f16x16(load32(p_lo + kVecBf16));
      if (has_mt1_hi) {
        bf16 const* p_hi = normed + static_cast<int64_t>(r1_hi) * kWidth + col;
        u32x8 const high0 = convert_bf16x16_to_f16x16(load32(p_hi));
        u32x8 const high1 = convert_bf16x16_to_f16x16(load32(p_hi + kVecBf16));
        if (!is_inject) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            mma16_tile_fp8_k128(acc1[r], low0, low1, high0, high1, w_raw[r]);
          }
        } else {
          mma16_tile_f16(acc1[0], low0, high0, w_raw[0]);
          mma16_tile_f16(acc1[0], low1, high1, w_raw[1]);
        }
      } else {
        if (!is_inject) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            mma16_low_fp8_k128(acc1[r], low0, low1, w_raw[r]);
          }
        } else {
          mma16_low_f16(acc1[0], low0, w_raw[0]);
          mma16_low_f16(acc1[0], low1, w_raw[1]);
        }
      }
    }
  }

  int const counter_idx = mb * (kNBlocks + 1) + nb;
  float* const p_block = t_partial + static_cast<int64_t>(counter_idx) * (kSplitK * kPartialStride);
  float* const p_my = p_block + static_cast<int64_t>(sk) * kPartialStride;

#pragma unroll
  for (int sp = 0; sp < kSmemPasses; ++sp) {
    if (sp > 0) __syncthreads();
    int const r_off = sp * 16;
    int const sp_rem = min(kSmemRows, max(0, rem - r_off));
    if (!is_inject) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (sp == 0) {
          if (group < rem) s_part[warp][group][r * 4 + quarter] = make_float2(acc0[r][0], acc0[r][1]);
          if (group + 8 < rem) s_part[warp][group + 8][r * 4 + quarter] = make_float2(acc0[r][2], acc0[r][3]);
          if constexpr (kSmemPasses == 1) {
            if (group + 16 < rem) s_part[warp][group + 16][r * 4 + quarter] = make_float2(acc1[r][0], acc1[r][1]);
            if (group + 24 < rem) s_part[warp][group + 24][r * 4 + quarter] = make_float2(acc1[r][2], acc1[r][3]);
          }
        } else {
          if (group + 16 < rem) s_part[warp][group][r * 4 + quarter] = make_float2(acc1[r][0], acc1[r][1]);
          if (group + 24 < rem) s_part[warp][group + 8][r * 4 + quarter] = make_float2(acc1[r][2], acc1[r][3]);
        }
      }
    } else if (quarter < 2) {
      if (sp == 0) {
        if (group < rem) s_part[warp][group][quarter] = make_float2(acc0[0][0], acc0[0][1]);
        if (group + 8 < rem) s_part[warp][group + 8][quarter] = make_float2(acc0[0][2], acc0[0][3]);
        if constexpr (kSmemPasses == 1) {
          if (group + 16 < rem) s_part[warp][group + 16][quarter] = make_float2(acc1[0][0], acc1[0][1]);
          if (group + 24 < rem) s_part[warp][group + 24][quarter] = make_float2(acc1[0][2], acc1[0][3]);
        }
      } else {
        if (group + 16 < rem) s_part[warp][group][quarter] = make_float2(acc1[0][0], acc1[0][1]);
        if (group + 24 < rem) s_part[warp][group + 8][quarter] = make_float2(acc1[0][2], acc1[0][3]);
      }
    }
    __syncthreads();

    if (!is_inject) {
      int const total_quads = sp_rem * (kM16RankTile / 4);
      for (int idx = tid; idx < total_quads; idx += kWideThreads) {
        int const row = idx >> 3;
        int const q = idx & 7;
        float2 s0 = s_part[0][row][2 * q];
        float2 s1 = s_part[0][row][2 * q + 1];
#pragma unroll
        for (int w = 1; w < kWideWarps; ++w) {
          float2 const v0 = s_part[w][row][2 * q];
          float2 const v1 = s_part[w][row][2 * q + 1];
          s0.x = __fadd_rn(s0.x, v0.x);
          s0.y = __fadd_rn(s0.y, v0.y);
          s1.x = __fadd_rn(s1.x, v1.x);
          s1.y = __fadd_rn(s1.y, v1.y);
        }
        store_f32x4_cg(p_my + (r_off + row) * kM16RankTile + 4 * q, make_float4(s0.x, s0.y, s1.x, s1.y));
      }
    } else {
      for (int row = tid; row < sp_rem; row += kWideThreads) {
        float2 s0 = s_part[0][row][0];
        float2 s1 = s_part[0][row][1];
#pragma unroll
        for (int w = 1; w < kWideWarps; ++w) {
          float2 const v0 = s_part[w][row][0];
          float2 const v1 = s_part[w][row][1];
          s0.x = __fadd_rn(s0.x, v0.x);
          s0.y = __fadd_rn(s0.y, v0.y);
          s1.x = __fadd_rn(s1.x, v1.x);
          s1.y = __fadd_rn(s1.y, v1.y);
        }
        store_f32x4_cg(p_my + (r_off + row) * kM16RankTile, make_float4(s0.x, s0.y, s1.x, s1.y));
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(prev)
                 : "l"(counters + counter_idx), "r"(1u)
                 : "memory");
    uint32_t const last = (prev + 1u == static_cast<uint32_t>(kSplitK)) ? 1u : 0u;
    if (last) {
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(counters + counter_idx), "r"(0u) : "memory");
    }
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last CTA reduces kSplitK L2 partials via 16B float4 loads deterministically and writes t_out / gate_out.
  if (!is_inject) {
    int const total_quads = rem * (kM16RankTile / 4);
    for (int idx = tid; idx < total_quads; idx += kWideThreads) {
      int const row = idx >> 3;
      int const q = idx & 7;
      float4 const tot = reduce_sk_f4_cg<kSplitK, kPartialStride>(p_block, row * kM16RankTile + 4 * q);
      float4 const sc = *reinterpret_cast<float4 const*>(s_down + first + 4 * q);
      float const a0 = __fmul_rn(__fmul_rn(tot.x, sc.x), kInvStreams);
      float const a1 = __fmul_rn(__fmul_rn(tot.y, sc.y), kInvStreams);
      float const a2 = __fmul_rn(__fmul_rn(tot.z, sc.z), kInvStreams);
      float const a3 = __fmul_rn(__fmul_rn(tot.w, sc.w), kInvStreams);
      float const s0 = __fmul_rn(a0, fast_sigmoid(a0));
      float const s1 = __fmul_rn(a1, fast_sigmoid(a1));
      float const s2 = __fmul_rn(a2, fast_sigmoid(a2));
      float const s3 = __fmul_rn(a3, fast_sigmoid(a3));
      uint16_t* const dst =
          reinterpret_cast<uint16_t*>(t_out) + static_cast<int64_t>(m0 + row) * kRank + first + 4 * q;
      if (t_is_fp16) {
        store_t_pair<true>(dst, s0, s1);
        store_t_pair<true>(dst + 2, s2, s3);
      } else {
        store_t_pair<false>(dst, s0, s1);
        store_t_pair<false>(dst + 2, s2, s3);
      }
    }
  } else {
    for (int row = tid; row < rem; row += kWideThreads) {
      float4 const tot = reduce_sk_f4_cg<kSplitK, kPartialStride>(p_block, row * kM16RankTile);
      *reinterpret_cast<float4*>(gate_out + static_cast<int64_t>(m0 + row) * kStreams) = tot;
    }
  }
}

template <int kHidden, int kRank, bool T_IS_FP16, bool PDL>
__global__ void __launch_bounds__(kStreams * 32) up_mix_wide_fp8_kernel(
    void const* __restrict__ t_in,
    uint8_t const* __restrict__ up_fp8,
    float const* __restrict__ s_up,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out,
    int rows) {
  constexpr int kWidth = kStreams * kHidden;
  constexpr int kUpChunks32 = kRank / kSpan32;        // 2 (R=256, 320), 3 (R=384), 4 (R=512)
  constexpr bool kUpTail16 = (kRank % kSpan32) != 0;  // true (R=320), false otherwise
  // Hold ALL compact FP8 up_fp8 chunks in registers across the entire multi-M tile loop
  // (32/40/48/64 regs for R=256/320/384/512 -> 0 spills at 128 threads/CTA, zero weight reloads!).
  constexpr int kPreChunks32 = kUpChunks32;
  static_assert(kRank % kSpan16 == 0);
  static_assert(kHidden % 16 == 0);

  // Double-buffered SMEM gate transpose (9.2 KB): eliminates the trailing __syncthreads() per M-tile!
  __shared__ float s_gate[2][kStreams][kMaxRows][18];

  int const tid = threadIdx.x;
  int const warp = tid >> 5;       // HC stream s in 0..3
  int const lane = tid & 31;
  int const group = lane >> 2;     // 0..7
  int const quarter = lane & 3;    // 0..3
  int const j0 = static_cast<int>(blockIdx.x) * 16;

  int const row0 = warp * kHidden + j0 + group;
  int const row1 = row0 + 8;
  uint8_t const* wp0 = up_fp8 + static_cast<int64_t>(row0) * kRank;
  uint8_t const* wp1 = up_fp8 + static_cast<int64_t>(row1) * kRank;

  // Pre-wait: stream ALL compact FP8 weights (.nc.L1::no_allocate.L2::256B) + 4 rowwise scales ONCE.
  u32x8 w0_buf[kPreChunks32];
  u32x8 w1_buf[kPreChunks32];
  uint4 w0_tail{};
  uint4 w1_tail{};
#pragma unroll
  for (int c = 0; c < kPreChunks32; ++c) {
    int const off = c * kSpan32 + quarter * kVecFp8;
    w0_buf[c] = load32_stream_now(wp0 + off);
    w1_buf[c] = load32_stream_now(wp1 + off);
  }
  if constexpr (kUpTail16) {
    int const off_tail = kUpChunks32 * kSpan32 + quarter * kVecBf16;
    w0_tail = load16_stream_now(wp0 + off_tail);
    w1_tail = load16_stream_now(wp1 + off_tail);
  }

  int const sc_base = warp * kHidden + j0 + quarter * 2;
  float const sc00 = __ldg(s_up + sc_base);
  float const sc01 = __ldg(s_up + sc_base + 1);
  float const sc10 = __ldg(s_up + sc_base + 8);
  float const sc11 = __ldg(s_up + sc_base + 9);

  // Trigger downstream projection (qkv_proj / in_proj_qkvz / router) early.
  pdl_trigger(PDL);
  pdl_wait(PDL);

  int const total_mtiles = (rows + 15) >> 4;
  int const m_blocks = static_cast<int>(gridDim.y);
  int const tiles_per_b = (total_mtiles + m_blocks - 1) / m_blocks;
  int const mt_begin = static_cast<int>(blockIdx.y) * tiles_per_b;
  int const mt_end = min(total_mtiles, mt_begin + tiles_per_b);

  int const c0 = quarter * 2;
  int const r_local = tid >> 3;
  int const col = (tid & 7) * 2;

  int buf = 0;
  for (int mt = mt_begin; mt < mt_end; ++mt, buf ^= 1) {
    int const m_base = mt << 4;
    int const rem = min(16, rows - m_base);
    bool const tile_high = (rem > 8);
    int const low_row = m_base + ((group < rem) ? group : 0);
    int const high_row = m_base + ((group + 8 < rem) ? (group + 8) : 0);

    uint16_t const* t_low = reinterpret_cast<uint16_t const*>(t_in) + static_cast<int64_t>(low_row) * kRank;
    uint16_t const* t_high = reinterpret_cast<uint16_t const*>(t_in) + static_cast<int64_t>(high_row) * kRank;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (tile_high) {
#pragma unroll
      for (int c = 0; c < kUpChunks32; ++c) {
        int const off0 = c * kSpan32 + quarter * kVecFp8;
        int const off1 = off0 + kVecBf16;
        u32x8 low0 = load32(t_low + off0);
        u32x8 low1 = load32(t_low + off1);
        u32x8 high0 = load32(t_high + off0);
        u32x8 high1 = load32(t_high + off1);
        if constexpr (!T_IS_FP16) {
          low0 = convert_bf16x16_to_f16x16(low0);
          low1 = convert_bf16x16_to_f16x16(low1);
          high0 = convert_bf16x16_to_f16x16(high0);
          high1 = convert_bf16x16_to_f16x16(high1);
        }
        mma16_tile_fp8_k128(acc0, low0, low1, high0, high1, w0_buf[c]);
        mma16_tile_fp8_k128(acc1, low0, low1, high0, high1, w1_buf[c]);
      }
      if constexpr (kUpTail16) {
        int const off_tail = kUpChunks32 * kSpan32 + quarter * kVecBf16;
        u32x8 low_t = load32(t_low + off_tail);
        u32x8 high_t = load32(t_high + off_tail);
        if constexpr (!T_IS_FP16) {
          low_t = convert_bf16x16_to_f16x16(low_t);
          high_t = convert_bf16x16_to_f16x16(high_t);
        }
        mma16_tile_fp8_k64(acc0, low_t, high_t, w0_tail);
        mma16_tile_fp8_k64(acc1, low_t, high_t, w1_tail);
      }
    } else {
#pragma unroll
      for (int c = 0; c < kUpChunks32; ++c) {
        int const off0 = c * kSpan32 + quarter * kVecFp8;
        int const off1 = off0 + kVecBf16;
        u32x8 low0 = load32(t_low + off0);
        u32x8 low1 = load32(t_low + off1);
        if constexpr (!T_IS_FP16) {
          low0 = convert_bf16x16_to_f16x16(low0);
          low1 = convert_bf16x16_to_f16x16(low1);
        }
        mma16_low_fp8_k128(acc0, low0, low1, w0_buf[c]);
        mma16_low_fp8_k128(acc1, low0, low1, w1_buf[c]);
      }
      if constexpr (kUpTail16) {
        int const off_tail = kUpChunks32 * kSpan32 + quarter * kVecBf16;
        u32x8 low_t = load32(t_low + off_tail);
        if constexpr (!T_IS_FP16) {
          low_t = convert_bf16x16_to_f16x16(low_t);
        }
        mma16_low_fp8_k64(acc0, low_t, w0_tail);
        mma16_low_fp8_k64(acc1, low_t, w1_tail);
      }
    }

    s_gate[buf][warp][group][c0] = fast_sigmoid(__fmul_rn(acc0[0], sc00));
    s_gate[buf][warp][group][c0 + 1] = fast_sigmoid(__fmul_rn(acc0[1], sc01));
    s_gate[buf][warp][group][c0 + 8] = fast_sigmoid(__fmul_rn(acc1[0], sc10));
    s_gate[buf][warp][group][c0 + 9] = fast_sigmoid(__fmul_rn(acc1[1], sc11));
    if (tile_high && (group + 8 < rem)) {
      s_gate[buf][warp][group + 8][c0] = fast_sigmoid(__fmul_rn(acc0[2], sc00));
      s_gate[buf][warp][group + 8][c0 + 1] = fast_sigmoid(__fmul_rn(acc0[3], sc01));
      s_gate[buf][warp][group + 8][c0 + 8] = fast_sigmoid(__fmul_rn(acc1[2], sc10));
      s_gate[buf][warp][group + 8][c0 + 9] = fast_sigmoid(__fmul_rn(acc1[3], sc11));
    }
    __syncthreads();

    if (r_local < rem) {
      int const row = m_base + r_local;
      bf16 const* nrow = normed + static_cast<int64_t>(row) * kWidth + j0 + col;
      uint32_t const p0 = *reinterpret_cast<uint32_t const*>(nrow);
      uint32_t const p1 = *reinterpret_cast<uint32_t const*>(nrow + kHidden);
      uint32_t const p2 = *reinterpret_cast<uint32_t const*>(nrow + 2 * kHidden);
      uint32_t const p3 = *reinterpret_cast<uint32_t const*>(nrow + 3 * kHidden);
      float const sum0 = fmaf(
          s_gate[buf][0][r_local][col], low_bf16(p0),
          fmaf(s_gate[buf][1][r_local][col], low_bf16(p1),
               fmaf(s_gate[buf][2][r_local][col], low_bf16(p2),
                    __fmul_rn(s_gate[buf][3][r_local][col], low_bf16(p3)))));
      float const sum1 = fmaf(
          s_gate[buf][0][r_local][col + 1], high_bf16(p0),
          fmaf(s_gate[buf][1][r_local][col + 1], high_bf16(p1),
               fmaf(s_gate[buf][2][r_local][col + 1], high_bf16(p2),
                    __fmul_rn(s_gate[buf][3][r_local][col + 1], high_bf16(p3)))));
      __nv_bfloat162 const out2 =
          __floats2bfloat162_rn(__fmul_rn(sum0, kInvStreams), __fmul_rn(sum1, kInvStreams));
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row) * kHidden + j0 + col) = out2;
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

  // Hoist row pointer calculation before PDL wait.
  bf16 const* r_row = r + static_cast<int64_t>(m) * width + stream * hidden;
  bf16 const* y_row = y + static_cast<int64_t>(m) * hidden;
  bf16* o_row = out + static_cast<int64_t>(m) * width + stream * hidden;

  pdl_trigger(PDL);
  pdl_wait(PDL);

  float const a = gate_scale(read_gate_dot<GATE_PARTIAL>(gate, m, stream));

  for (int col = tid * kVecBf16; col < hidden; col += blockDim.x * kVecBf16) {
    u32x8 rv = load32(r_row + col);
    u32x8 const yv = load32(y_row + col);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const rp = rv.v[i];
      uint32_t const yp = yv.v[i];
      rv.v[i] = pack_bf16x2(fmaf(a, low_bf16(yp), low_bf16(rp)), fmaf(a, high_bf16(yp), high_bf16(rp)));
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
  bf16* aux_out;
  int64_t aux_stride;
  float eps;
  int rows;
  int dev;
  bool has_inject;
  bool prefetch;
};

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool T_IS_FP16, bool PDL>
void launch_m1_fused(cudaStream_t stream, BoundaryArgs const& a) {
  constexpr int kFusedThreads = (kStreams * kHidden) / kVecBf16;
  constexpr int kRowsPerBlock = (kHidden == 2560) ? 4 : kLowMRowsPerBlock;
  int const down_blocks = (kRank / kRowsPerBlock) + (a.has_inject ? (kStreams / kRowsPerBlock) : 0);
  if (a.aux_out != nullptr) {
    launch_pdl(
        stream, dim3(down_blocks), dim3(kFusedThreads), PDL,
        boundary_down_m1_fp8_kernel<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL, true>,
        a.x, a.y, a.gate_in, a.x_out, a.norm_w, a.down_fp8, a.s_down, a.inject_bf16,
        a.normed, a.t_buf, a.gate_out, a.aux_out, a.eps);
  } else {
    launch_pdl(
        stream, dim3(down_blocks), dim3(kFusedThreads), PDL,
        boundary_down_m1_fp8_kernel<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL, false>,
        a.x, a.y, a.gate_in, a.x_out, a.norm_w, a.down_fp8, a.s_down, a.inject_bf16,
        a.normed, a.t_buf, a.gate_out, static_cast<bf16*>(nullptr), a.eps);
  }
  launch_pdl(
      stream, dim3(kHidden / (2 * kUpWarps)), dim3(kUpWarps * 32), PDL,
      up_mix_fp8_kernel<kHidden, kRank, false, false, T_IS_FP16, PDL>,
      a.t_buf, a.up_fp8, a.s_up, a.normed, a.out, 1);
}

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool T_IS_FP16, bool PDL>
void launch_k0(cudaStream_t stream, BoundaryArgs const& a) {
  constexpr int kNormThreads = kHidden / kVecBf16;
  constexpr int kAuxThreads = (kStreams * kHidden) / kVecBf16;
  if (a.aux_out != nullptr) {
    if (a.prefetch) {
      launch_pdl(
          stream, dim3(a.rows), dim3(kAuxThreads), PDL,
          boundary_norm_aux_fp8_kernel<kHidden, kRank, COMBINE, GATE_PARTIAL, true, PDL>,
          a.x, a.y, a.gate_in, a.x_out, a.norm_w, a.down_fp8, a.up_fp8,
          a.has_inject ? a.inject_bf16 : nullptr, a.normed, a.aux_out, a.aux_stride, a.eps);
    } else {
      launch_pdl(
          stream, dim3(a.rows), dim3(kAuxThreads), PDL,
          boundary_norm_aux_fp8_kernel<kHidden, kRank, COMBINE, GATE_PARTIAL, false, PDL>,
          a.x, a.y, a.gate_in, a.x_out, a.norm_w, a.down_fp8, a.up_fp8,
          a.has_inject ? a.inject_bf16 : nullptr, a.normed, a.aux_out, a.aux_stride, a.eps);
    }
  } else if (a.prefetch) {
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
}

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool FULL_LOW, bool HIGH, bool T_IS_FP16, bool PDL>
void launch_tiled(cudaStream_t stream, BoundaryArgs const& a) {
  launch_k0<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL>(stream, a);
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

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool HIGH, bool T_IS_FP16, bool PDL>
void launch_m16_tc(cudaStream_t stream, BoundaryArgs const& a) {
  float* partials = nullptr;
  uint32_t* counters = nullptr;
  if (!get_m16_workspace(a.dev, stream, partials, counters)) {
    launch_tiled<kHidden, kRank, COMBINE, GATE_PARTIAL, false, HIGH, T_IS_FP16, PDL>(stream, a);
    return;
  }
  launch_k0<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL>(stream, a);
  constexpr int kM16Warps = (kStreams * kHidden) / (kM16DownSplitK * kSpan32);
  // For M=2..8 on H=2048/2560, kRankTile=16 doubles K1 grid from 72/88 -> 136/168 CTAs
  // (1.9x more SMs streaming down_fp8 in 1 single wave on 188 SMs, lower regs & half SMEM!).
  constexpr int kRankTile = (!HIGH && kHidden <= 2560) ? 16 : kM16RankTile;
  int const n_blocks = (kRank / kRankTile) + (a.has_inject ? 1 : 0);
  launch_pdl(
      stream, dim3(n_blocks, kM16DownSplitK), dim3(kM16Warps * 32), PDL,
      boundary_down_m16_fp8_kernel<kHidden, kRank, T_IS_FP16, PDL, HIGH, kRankTile>,
      a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, partials, counters, a.rows);
  launch_pdl(
      stream, dim3(kHidden / 16, 1), dim3(kStreams * 32), PDL,
      up_mix_m16_fp8_kernel<kHidden, kRank, T_IS_FP16, PDL, HIGH>,
      a.t_buf, a.up_fp8, a.s_up, a.normed, a.out, a.rows);
}

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool T_IS_FP16, bool PDL>
void launch_wide_tc(cudaStream_t stream, BoundaryArgs const& a) {
  float* partials = nullptr;
  uint32_t* counters = nullptr;
  TORCH_CHECK(
      get_m16_workspace(a.dev, stream, partials, counters),
      "hc_boundary_fp8_sm120: persistent split-K workspace must be pre-warmed before CUDA Graph capture for M=17..128");
  launch_k0<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL>(stream, a);
  int const n_blocks = (kRank / kM16RankTile) + (a.has_inject ? 1 : 0);
  int const m_blocks_k1 = (a.rows + kWideBM - 1) / kWideBM;
  if constexpr (kHidden <= 2560) {
    if (m_blocks_k1 <= 2) {
      constexpr int kW = (kStreams * kHidden) / (8 * kSpan32);
      launch_pdl(
          stream, dim3(n_blocks, 8, m_blocks_k1), dim3(kW * 32), PDL,
          boundary_down_wide_fp8_kernel<kHidden, kRank, 8, 1, PDL>,
          a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, partials, counters, a.rows, T_IS_FP16);
    } else {
      constexpr int kW = (kStreams * kHidden) / (8 * kSpan32);
      launch_pdl(
          stream, dim3(n_blocks, 4, m_blocks_k1), dim3(kW * 32), PDL,
          boundary_down_wide_fp8_kernel<kHidden, kRank, 4, 2, PDL>,
          a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, partials, counters, a.rows, T_IS_FP16);
    }
  } else if constexpr (kHidden == 3072) {
    if (m_blocks_k1 == 1) {
      constexpr int kW = (kStreams * kHidden) / (8 * kSpan32);
      launch_pdl(
          stream, dim3(n_blocks, 8, 1), dim3(kW * 32), PDL,
          boundary_down_wide_fp8_kernel<kHidden, kRank, 8, 1, PDL>,
          a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, partials, counters, a.rows, T_IS_FP16);
    } else if (m_blocks_k1 == 2) {
      constexpr int kW = (kStreams * kHidden) / (8 * kSpan32);
      launch_pdl(
          stream, dim3(n_blocks, 4, 2), dim3(kW * 32), PDL,
          boundary_down_wide_fp8_kernel<kHidden, kRank, 4, 2, PDL>,
          a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, partials, counters, a.rows, T_IS_FP16);
    } else {
      constexpr int kW = (kStreams * kHidden) / (16 * kSpan32);
      launch_pdl(
          stream, dim3(n_blocks, 4, m_blocks_k1), dim3(kW * 32), PDL,
          boundary_down_wide_fp8_kernel<kHidden, kRank, 4, 4, PDL>,
          a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, partials, counters, a.rows, T_IS_FP16);
    }
  } else {
    constexpr int kW = (kStreams * kHidden) / (16 * kSpan32);
    if (m_blocks_k1 <= 2) {
      launch_pdl(
          stream, dim3(n_blocks, 8, m_blocks_k1), dim3(kW * 32), PDL,
          boundary_down_wide_fp8_kernel<kHidden, kRank, 8, 2, PDL>,
          a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, partials, counters, a.rows, T_IS_FP16);
    } else {
      launch_pdl(
          stream, dim3(n_blocks, 4, m_blocks_k1), dim3(kW * 32), PDL,
          boundary_down_wide_fp8_kernel<kHidden, kRank, 4, 4, PDL>,
          a.normed, a.down_fp8, a.s_down, a.inject_bf16, a.t_buf, a.gate_out, partials, counters, a.rows, T_IS_FP16);
    }
  }
  int const total_mtiles = (a.rows + 15) >> 4;
  if (kHidden <= 2560 && total_mtiles <= 4) {
    // 1 M-tile (16 rows) per CTA: zero M-tile loop, half SMEM (4.6 KB), lower regs.
    launch_pdl(
        stream, dim3(kHidden / 16, total_mtiles), dim3(kStreams * 32), PDL,
        up_mix_m16_fp8_kernel<kHidden, kRank, T_IS_FP16, PDL, true>,
        a.t_buf, a.up_fp8, a.s_up, a.normed, a.out, a.rows);
  } else {
    int const m_blocks_k2 =
        (total_mtiles >= 2 && (kHidden <= 2560 || total_mtiles >= 4)) ? 2 : 1;
    launch_pdl(
        stream, dim3(kHidden / 16, m_blocks_k2), dim3(kStreams * 32), PDL,
        up_mix_wide_fp8_kernel<kHidden, kRank, T_IS_FP16, PDL>,
        a.t_buf, a.up_fp8, a.s_up, a.normed, a.out, a.rows);
  }
}

template <int kHidden, int kRank, bool COMBINE, bool GATE_PARTIAL, bool T_IS_FP16, bool PDL>
void dispatch_rows(cudaStream_t stream, BoundaryArgs const& a) {
  if constexpr (kHidden == 2048 || kHidden == 2560) {
    if (a.rows == 1) {
      launch_m1_fused<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL>(stream, a);
      return;
    }
  }
  if (a.rows <= 8) {
    launch_m16_tc<kHidden, kRank, COMBINE, GATE_PARTIAL, false, T_IS_FP16, PDL>(stream, a);
  } else if (a.rows <= kMaxRows) {
    launch_m16_tc<kHidden, kRank, COMBINE, GATE_PARTIAL, true, T_IS_FP16, PDL>(stream, a);
  } else {
    launch_wide_tc<kHidden, kRank, COMBINE, GATE_PARTIAL, T_IS_FP16, PDL>(stream, a);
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
    bool prefetch,
    const c10::optional<at::Tensor>& aux_out) {
  using namespace quasar::hc_boundary_fp8;

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  int const rows = static_cast<int>(x.size(0));
  int const width = static_cast<int>(x.size(1));
  int const hidden = width / kStreams;
  int const rank = static_cast<int>(down_fp8.size(0));

  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
              "hc_boundary_fp8_sm120: x must be contiguous CUDA BF16");
  TORCH_CHECK(rows >= 1 && rows <= kWideMaxRows, "hc_boundary_fp8_sm120: rows must be in 1..128, got ", rows);
  TORCH_CHECK(width == kStreams * hidden &&
                  ((hidden == 2048 && rank == 256) || (hidden == 2560 && rank == 320) ||
                   (hidden == 3072 && rank == 384) || (hidden == 4096 && rank == 512)),
              "hc_boundary_fp8_sm120: supported shapes are (H=2048,R=256), (H=2560,R=320), (H=3072,R=384), (H=4096,R=512)");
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

  bf16* aux_ptr = nullptr;
  int64_t aux_stride = hidden;
  if (aux_out.has_value() && aux_out->defined()) {
    const at::Tensor& aux = *aux_out;
    TORCH_CHECK(aux.is_cuda() && aux.scalar_type() == at::kBFloat16 &&
                    aux.dim() == 2 && aux.size(0) == rows && aux.size(1) == hidden &&
                    aux.stride(1) == 1 && (rows <= 1 || aux.stride(0) >= hidden),
                "hc_boundary_fp8_sm120: aux_out must be CUDA BF16 [M, H] with stride(1)==1");
    aux_ptr = reinterpret_cast<bf16*>(aux.data_ptr());
    aux_stride = aux.stride(0);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(aux_ptr) % 32 == 0) &&
                    (rows <= 1 || (aux_stride * static_cast<int64_t>(sizeof(bf16))) % 32 == 0),
                "hc_boundary_fp8_sm120: aux_out pointer and row stride must be 32-byte aligned");
  }

  // Guard PDL against pre-SM90 devices (cached per device, zero driver call on steady state).
  int const dev = x.get_device();
  bool const effective_pdl = use_pdl && device_supports_pdl(dev);

  // Pre-warm the tiny static M=9..16 split-K workspace on any non-capturing call so a subsequent
  // M=9..16 CUDA Graph capture never misses the fast M16 TC path even without M=9..16 warmup.
  {
    float* p_unused = nullptr;
    uint32_t* c_unused = nullptr;
    (void)get_m16_workspace(dev, stream, p_unused, c_unused);
  }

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
      aux_ptr,
      aux_stride,
      static_cast<float>(eps),
      rows,
      dev,
      has_inject,
      prefetch,
  };

  if (hidden == 2048) {
    dispatch_mode<2048, 256>(stream, args, combine, gate_partial, t_is_fp16, effective_pdl);
  } else if (hidden == 2560) {
    dispatch_mode<2560, 320>(stream, args, combine, gate_partial, t_is_fp16, effective_pdl);
  } else if (hidden == 3072) {
    dispatch_mode<3072, 384>(stream, args, combine, gate_partial, t_is_fp16, effective_pdl);
  } else {
    dispatch_mode<4096, 512>(stream, args, combine, gate_partial, t_is_fp16, effective_pdl);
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
