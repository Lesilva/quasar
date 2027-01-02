// SPDX-License-Identifier: Apache-2.0
// Quasar SM12x AOT ZenMoE Fused NVFP4 SwiGLU Prefill MoE (generalized from SGLang PR #56196).
// Operates 100% IN-PLACE on ModelOpt / FlashInfer-CUTLASS canonical NVFP4 weights
// (zero weight duplication, zero B12x MMA scale copies -> reclaims +7.03 GiB on Qwen3.8 / +1.88 GiB on Qwen4-35B).
// Supports any 1 <= E <= 1024, 1 <= TopK <= 16 (C++ up to 32) for compiled (H, I) pairs:
//   - (2048, 512)  Qwen4-35B (e.g. E=256, TopK=8) + any (E, TopK)
//   - (2048, 256)  Qwen4-35B TP=2 sharded + any (E, TopK)
//   - (2560, 640)  Qwen3.8 Flash-Next (e.g. E=512, TopK=10) + any (E, TopK)
//   - (2560, 320)  Qwen3.8 Flash-Next TP=2 sharded (K64 tail) + any (E, TopK)
//   - (3072, 640), (3072, 768), (3072, 1024) Day-0 Qwen4 Flash-Next (H=3072) + any (E, TopK)
//   - (3072, 384), (3072, 512) Day-0 Qwen4 Flash-Next TP=2 sharded + any (E, TopK)
//   - (4096, 640), (4096, 768), (4096, 1024) Day-0 H=4096 MoE + any (E, TopK)
// Wave 3A (v0.30.0) SM120 Optimizations:
//   - Full 4-kernel SM120 PDL chain (cudaLaunchAttributeProgrammaticStreamSerialization +
//     griddepcontrol.wait / launch_dependents) including K4 pre-wait metadata + w2 L2 prefetch
//     and tail trigger into downstream SGLang kernels.
//   - CTA grid scheduling dim3(N_tiles, max_m_tiles) for simultaneous L2 activation + expert-weight
//     reuse, dead-CTA tail packing, and ~10x lower GEMM2 bf16x2 atomic contention.
//   - Loop-invariant pointer precomputation in mma_mainloop, zero-SMEM s_slot elimination in GEMM2,
//     predicated cp.async.ca scale loads, and cp.async L2::256B / L2::128B prefetch hints.
//   - Inactive-warp epilogue skip, bank-free bf16x2 GEMM2 epilogue packing, and 40-register BF16
//     prologue (0 spills across all SM120 templates, cos >= 0.999987 vs v0.29.0).
// Modes / Variants:
//   - variant=-1 (auto Mode 1 W4A4-1L; overridable via QUASAR_ZEN_MOE_PREFILL_VARIANT / QUASAR_ZEN_PREFILL_VARIANT):
//       * E >= 512 && T * TopK <= E * 40 -> variant 0 (BM64,  Stages=3, e.g. Venus T <= 2048)
//       * otherwise                      -> variant 1 (BM128, Stages=2, e.g. Venus 128K M=4096 & Qwen4 M=4096)
//   - variant=0  (Mode 1 W4A4-1L BM64,  Stages=3, 2 CTA/SM, PDL, SwappedGrid, selective L2::evict_first)
//   - variant=1  (Mode 1 W4A4-1L BM128, Stages=2, 2 CTA/SM, PDL, SwappedGrid, selective L2::evict_first)
//   - variant=2  (Mode 2 ZenMargin W4A4-2L BM64, Stages=2, 2 CTA/SM, PDL, SwappedGrid)
//   - variant=3  (Mode 1 W4A4-1L BM96,  Stages=3, 2 CTA/SM, 49.0 KiB SMEM, PDL, SwappedGrid, selective L2::evict_first)
//   - variant=4  (Mode 1 W4A4-1L BM96,  Stages=2, 2 CTA/SM, 33.25 KiB SMEM, PDL, SwappedGrid, selective L2::evict_first)
//   - variant=5  (Mode 1 W4A4-1L BM128, Stages=3, 1 CTA/SM, 56.0 KiB SMEM, PDL, SwappedGrid, selective L2::evict_first; flagship shapes)
//   - variant=6  (Mode 1 Hybrid Dual-BM: BM128 S2 hot experts >64 tok + BM64 S3 cold experts <=64 tok, wave-interleaved, PDL)
//   - variant=10 (Legacy v0.29.0 baseline: BM64,  Stages=3, no-PDL, OldGrid)
//   - variant=11 (Legacy v0.29.0 baseline: BM128, Stages=2, no-PDL, OldGrid)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace zen_prefill_sm120 {

// ============================================================================
// SM120a PTX Primitives
// ============================================================================

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return rcp_approx(1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 ld_global_nc_u4_l2_256(const void* ptr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
#else
  v = *reinterpret_cast<const uint4*>(ptr);
#endif
  return v;
}

__device__ __forceinline__ float4 ld_global_nc_f4(const void* ptr) {
  float4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
#else
  v = *reinterpret_cast<const float4*>(ptr);
#endif
  return v;
}

__device__ __forceinline__ void cvt_f32x2_to_e4m3x2_dequant(
    float lo, float hi, uint8_t& code_lo, uint8_t& code_hi, float& dq_lo, float& dq_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t fp8x2;
  uint32_t h2;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
      : "=h"(fp8x2)
      : "f"(hi), "f"(lo));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n"
      : "=r"(h2)
      : "h"(fp8x2));
  code_lo = static_cast<uint8_t>(fp8x2 & 0xFFu);
  code_hi = static_cast<uint8_t>(fp8x2 >> 8);
  const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  dq_lo = dq.x;
  dq_hi = dq.y;
#else
  __nv_fp8_e4m3 c0(fminf(lo, 448.0f));
  __nv_fp8_e4m3 c1(fminf(hi, 448.0f));
  code_lo = c0.__x;
  code_hi = c1.__x;
  dq_lo = static_cast<float>(c0);
  dq_hi = static_cast<float>(c1);
#endif
}

__device__ __forceinline__ void cvt_f32_to_e4m3_dequant(float v, uint8_t& code, float& dq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t fp8x2;
  uint32_t h2;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
      : "=h"(fp8x2)
      : "f"(0.0f), "f"(v));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n"
      : "=r"(h2)
      : "h"(fp8x2));
  code = static_cast<uint8_t>(fp8x2 & 0xFFu);
  dq = __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
#else
  __nv_fp8_e4m3 c(fminf(v, 448.0f));
  code = c.__x;
  dq = static_cast<float>(c);
#endif
}

template <bool UsePDL>
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (UsePDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif
}

template <bool UsePDL>
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (UsePDL) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(ptr) : "memory");
#else
  (void)ptr;
#endif
}

__device__ __forceinline__ int ld_global_cg_i32(const int* ptr) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ float ld_global_cg_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t d;
  asm volatile(
      "{\n"
      ".reg .b8 t;\n"
      "cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n"
      "cvt.u32.u8 %0, t;\n"
      "}\n"
      : "=r"(d)
      : "f"(hi), "f"(lo));
  return static_cast<uint8_t>(d);
#else
  return 0;
#endif
}

__device__ __forceinline__ float2 dequant_e2m1x2(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t h2;
  uint32_t b32 = static_cast<uint32_t>(b);
  asm volatile(
      "{\n"
      ".reg .b8 tb;\n"
      "cvt.u8.u32 tb, %1;\n"
      "cvt.rn.f16x2.e2m1x2 %0, tb;\n"
      "}\n"
      : "=r"(h2)
      : "r"(b32));
  __half2 hh = *reinterpret_cast<__half2*>(&h2);
  return __half22float2(hh);
#else
  return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ uint32_t fp32x8_to_e2m1x8(const float v[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t val;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(val)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return val;
#else
  return 0;
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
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

__device__ __forceinline__ void cp_async16_l2_256(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
  cp_async16(dst, src);
#endif
}

// 20-bit SMEM mask avoids ptxas 13.x sm_120a uniform-SMEM + L2::cache_hint desc[UR1] mis-encoding.
__device__ __forceinline__ void cp_async16_l2_256_hint(void* dst, const void* src, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "{ .reg .u32 sm; and.b32 sm, %0, 0x000fffff; "
      "cp.async.cg.shared.global.L2::256B.L2::cache_hint [sm], [%1], 16, %2; }\n"
      ::"r"(smem_u32(dst)), "l"(src), "l"(policy)
      : "memory");
#else
  (void)policy;
  cp_async16(dst, src);
#endif
}

__device__ __forceinline__ void cp_async16_pred(void* dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes)
               : "memory");
}

__device__ __forceinline__ void cp_async16_pred_l2_128(void* dst, const void* src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes)
               : "memory");
#else
  cp_async16_pred(dst, src, src_bytes);
#endif
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async8_l2_128(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
  cp_async8(dst, src);
#endif
}

__device__ __forceinline__ void cp_async8_l2_128_hint(void* dst, const void* src, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "{ .reg .u32 sm; and.b32 sm, %0, 0x000fffff; "
      "cp.async.ca.shared.global.L2::128B.L2::cache_hint [sm], [%1], 8, %2; }\n"
      ::"r"(smem_u32(dst)), "l"(src), "l"(policy)
      : "memory");
#else
  (void)policy;
  cp_async8(dst, src);
#endif
}

__device__ __forceinline__ void cp_async8_pred(void* dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes)
               : "memory");
}

__device__ __forceinline__ void cp_async8_pred_l2_128(void* dst, const void* src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 8, %2;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes)
               : "memory");
#else
  cp_async8_pred(dst, src, src_bytes);
#endif
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void
mma_fp4_m16n8k64(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const uint16_t zero = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"(zero), "h"(zero),
        "r"(sfb), "h"(zero), "h"(zero));
#endif
}

__device__ __forceinline__ void red_global_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
  uint32_t v = *reinterpret_cast<const uint32_t*>(&val);
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" ::"l"(addr), "r"(v));
}

__device__ __forceinline__ void red_global_add_v2_bf16x2(__nv_bfloat162* addr, uint2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1, %2};\n"
               ::"l"(addr), "r"(val.x), "r"(val.y));
#else
  red_global_add_bf16x2(addr, *reinterpret_cast<const __nv_bfloat162*>(&val.x));
  red_global_add_bf16x2(addr + 1, *reinterpret_cast<const __nv_bfloat162*>(&val.y));
#endif
}

__device__ __forceinline__ int swz64(int r) {
  return (r >> 1) & 3;
}

// ============================================================================
// Prefill Constants, Shared Memory Layout, and Kernel Parameters
// ============================================================================

constexpr int kBN = 128;
constexpr int kSeg = 64;
constexpr int kKS = 64;
constexpr int kCPS = 2;
constexpr int kThreads = 256;
constexpr int kRouteChunks = 32;
constexpr int kMaxE = 1024;
constexpr int kMaxTopK = 32;

template <int BM, int Stages, bool TwoLimb>
struct StageLayout {
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X0 = kBN * kKS;
  static constexpr int OFF_X1 = OFF_X0 + BM * kKS;
  static constexpr int OFF_WSF = TwoLimb ? (OFF_X1 + BM * kKS) : OFF_X1;
  static constexpr int OFF_XSF0 = OFF_WSF + kCPS * kBN * 4;
  static constexpr int OFF_XSF1 = OFF_XSF0 + BM * kCPS * 4;
  static constexpr int SLOTB = TwoLimb ? (OFF_XSF1 + BM * kCPS * 4) : OFF_XSF1;
  static constexpr int kSmemBytes = Stages * SLOTB;
};

struct PrefillParams {
  const __nv_bfloat16* x;
  const int32_t* topk_ids;
  const float* topk_weights;
  const uint8_t* w13;
  const uint8_t* w13_sf;
  const float* g1_alpha;  // [E]
  const float* gs1;       // [1] or [E]
  const uint8_t* w2;
  const uint8_t* w2_sf;
  const float* g2_alpha;  // [E]
  const float* gs2;       // [1] or [E]

  uint8_t* xq0;
  uint8_t* xsf0;
  uint8_t* xq1;
  uint8_t* xsf1;
  float* x_inv_gs;

  uint8_t* aq0;
  uint8_t* asf0;
  uint8_t* aq1;
  uint8_t* asf1;

  int32_t* part_cnt;
  int32_t* counts;
  int32_t* offsets;
  int32_t* slot_tok;
  float* slot_weight;
  int32_t* tile_desc;
  int32_t* num_m_tiles;
  int32_t* tile_desc_cold;
  int32_t* num_cold_tiles;

  __nv_bfloat16* out;
  const __nv_bfloat16* shared_out;
  const __nv_bfloat16* shared_gate_w_bf16;
  const float* shared_gate_w_f32;
  float* shared_g;

  int T;
  int E;
  int TopK;
  uint32_t topk_mul;
  uint32_t topk_shift;
  int max_m_tiles;
  int gs1_stride;
  int gs2_stride;
  float a2_headroom;
  bool evict_single_tile;
};

// ============================================================================
// Kernel 1: Overlapped 32-CTA Routing Histogram + Dynamic Activation Quant + Output Init
// SharedGateMode:
//   - 0: Routed-only (zeroes `out`).
//   - 1 (bf16 w_sg) / 2 (fp32 w_sg): In-ZenMoE shared_out fusion (v0.33.0 behavior):
//       * H <= 2048 (DeferSharedOut=true, e.g. Qwen4-35B): computes `shared_g[t] = sigmoid(dot(x[t], w_sg))`
//         into workspace and skips zeroing `out` so K1+K2+K3 overlap with shared_expert before K3.5
//         (`zen_init_shared_gated_out_kernel`) initializes `out = shared_g * shared_out` right before K4.
//       * H >= 2560 (DeferSharedOut=false, e.g. Qwen3.8 / H=3072 / H=4096): waits on shared_expert before K1
//         and fuses `sigmoid(dot(x, w_sg)) * shared_out` directly into `out` inside K1 to preserve K3->K4 PDL.
//   - 3 (bf16 w_sg) / 4 (fp32 w_sg): Deferred downstream fusion (v0.34.0 Wave 2A):
//       * ALL H: zeroes `out` during K1, computes `shared_g[t] = sigmoid(dot(x[t], w_sg))` into caller's
//         `shared_g_out` buffer, skips pre-K1 wait on `shared_event` AND skips K3.5 so K1->K2->K3->K4
//         remains 100% PDL-chained and overlaps `shared_expert` across the entire ZenMoE pipeline;
//         downstream `hc_norm_mix_prefill` K1 fuses `moe_out + shared_g * shared_out` in registers!
// Dynamic runtime E in [1, kMaxE] and TopK in [1, kMaxTopK]; compile-time H % 512 == 0.
// ============================================================================

template <int H, bool TwoLimb, bool FastPrologue, int SharedGateMode>
constexpr int kPrologueMinBlocks() {
  if constexpr (!FastPrologue || TwoLimb) return 1;
  if constexpr (H == 2048) return (SharedGateMode == 2 || SharedGateMode == 4) ? 2 : 3;
  if constexpr (H == 2560) return (SharedGateMode == 0) ? 3 : ((SharedGateMode == 2) ? 1 : 2);
  if constexpr (H == 3072) return (SharedGateMode == 0 || SharedGateMode == 3) ? 2 : 1;
  if constexpr (H == 4096) return (SharedGateMode == 0) ? 2 : 1;
  return 1;
}

template <int H, bool TwoLimb, bool UsePDL, bool FastPrologue, int SharedGateMode = 0>
__global__ void __launch_bounds__(256, kPrologueMinBlocks<H, TwoLimb, FastPrologue, SharedGateMode>())
prologue_hist_and_quant_kernel(PrefillParams p) {
  static_assert(H % 512 == 0, "H must be a multiple of 512");
  static_assert(SharedGateMode >= 0 && SharedGateMode <= 4, "SharedGateMode must be 0..4");
  constexpr bool HasSharedGate = (SharedGateMode != 0);
  constexpr bool SharedGateIsBf16 = (SharedGateMode == 1 || SharedGateMode == 3);
  constexpr bool SharedGateIsF32 = (SharedGateMode == 2 || SharedGateMode == 4);
  constexpr bool DeferDownstream = (SharedGateMode == 3 || SharedGateMode == 4);
  constexpr bool DeferSharedOut = (!DeferDownstream) && (H <= 2048);
  constexpr bool ZeroOutInK1 = (!HasSharedGate) || DeferDownstream;
  constexpr bool WriteSharedG = HasSharedGate && (DeferDownstream || DeferSharedOut);
  constexpr bool FuseSharedOutInK1 = HasSharedGate && (!DeferDownstream) && (!DeferSharedOut);

  extern __shared__ int s_cnt[];
  const int tid = threadIdx.x;

  if (blockIdx.x < kRouteChunks) {
    const int E = p.E;
    for (int e = tid; e < E; e += 256) {
      s_cnt[e] = 0;
    }
    __syncthreads();

    const int total = p.T * p.TopK;
    const int chunk_sz = (total + kRouteChunks - 1) / kRouteChunks;
    const int beg = blockIdx.x * chunk_sz;
    const int end = min(total, beg + chunk_sz);

    pdl_wait<UsePDL>();

    for (int i = beg + tid; i < end; i += 256) {
      const int e = p.topk_ids[i];
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
        atomicAdd(&s_cnt[e], 1);
      }
    }
    __syncthreads();
    for (int e = tid; e < E; e += 256) {
      p.part_cnt[blockIdx.x * E + e] = s_cnt[e];
    }
    pdl_trigger<UsePDL>();
    return;
  }

  const int q_cta = blockIdx.x - kRouteChunks;
  const int t = q_cta * 8 + (tid >> 5);
  const int lane = tid & 31;
  if (t >= p.T) {
    pdl_trigger<UsePDL>();
    return;
  }

  const __nv_bfloat16* x_row = p.x + static_cast<size_t>(t) * H;
  __nv_bfloat16* out_row = p.out + static_cast<size_t>(t) * H;
  (void)out_row;
  uint8_t* dst_q0 = p.xq0 + static_cast<size_t>(t) * (H / 2);
  uint8_t* dst_sf0 = p.xsf0 + static_cast<size_t>(t) * (H / 16);
  uint8_t* dst_q1 = TwoLimb ? (p.xq1 + static_cast<size_t>(t) * (H / 2)) : nullptr;
  uint8_t* dst_sf1 = TwoLimb ? (p.xsf1 + static_cast<size_t>(t) * (H / 16)) : nullptr;

  pdl_wait<UsePDL>();

  constexpr int kBPL = (H / 16) / 32;  // 4 for H=2048, 5 for H=2560, 6 for H=3072, 8 for H=4096

  if constexpr (FastPrologue) {
    uint4 raw0[kBPL];
    uint4 raw1[kBPL];
    __nv_bfloat162 row_amax2 = __float2bfloat162_rn(0.0f);
    float row_dot = 0.0f;

    if constexpr (ZeroOutInK1) {
      // Coalesced 512B/warp zeroing of out_row (2x fewer L1/L2 coalescer transactions than strided zeroing).
      constexpr int kZeroIters = H / 256;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int iter = 0; iter < kZeroIters; ++iter) {
        *reinterpret_cast<uint4*>(out_row + iter * 256 + lane * 8) = z4;
      }
    }

#pragma unroll
    for (int b = 0; b < kBPL; ++b) {
      const int blk = lane + b * 32;
      const int col = blk * 16;
      const uint4 v0 = ld_global_nc_u4_l2_256(x_row + col);
      raw0[b] = v0;
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          row_amax2 = __hmax2(row_amax2, __habs2(p0[i]));
        }
        if constexpr (SharedGateIsBf16) {
          const uint4 w0 = ld_global_nc_u4_l2_256(p.shared_gate_w_bf16 + col);
          const __nv_bfloat162* pw0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(p0[i]);
            float2 wf0 = __bfloat1622float2(pw0[i]);
            row_dot = fmaf(f0.x, wf0.x, row_dot);
            row_dot = fmaf(f0.y, wf0.y, row_dot);
          }
        } else if constexpr (SharedGateIsF32) {
          const float4 w0a = ld_global_nc_f4(p.shared_gate_w_f32 + col);
          const float4 w0b = ld_global_nc_f4(p.shared_gate_w_f32 + col + 4);
          const float2 f00 = __bfloat1622float2(p0[0]);
          const float2 f01 = __bfloat1622float2(p0[1]);
          const float2 f02 = __bfloat1622float2(p0[2]);
          const float2 f03 = __bfloat1622float2(p0[3]);
          row_dot = fmaf(f00.x, w0a.x, row_dot);
          row_dot = fmaf(f00.y, w0a.y, row_dot);
          row_dot = fmaf(f01.x, w0a.z, row_dot);
          row_dot = fmaf(f01.y, w0a.w, row_dot);
          row_dot = fmaf(f02.x, w0b.x, row_dot);
          row_dot = fmaf(f02.y, w0b.y, row_dot);
          row_dot = fmaf(f03.x, w0b.z, row_dot);
          row_dot = fmaf(f03.y, w0b.w, row_dot);
        }
      }

      const uint4 v1 = ld_global_nc_u4_l2_256(x_row + col + 8);
      raw1[b] = v1;
      {
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          row_amax2 = __hmax2(row_amax2, __habs2(p1[i]));
        }
        if constexpr (SharedGateIsBf16) {
          const uint4 w1 = ld_global_nc_u4_l2_256(p.shared_gate_w_bf16 + col + 8);
          const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float2 f1 = __bfloat1622float2(p1[i]);
            float2 wf1 = __bfloat1622float2(pw1[i]);
            row_dot = fmaf(f1.x, wf1.x, row_dot);
            row_dot = fmaf(f1.y, wf1.y, row_dot);
          }
        } else if constexpr (SharedGateIsF32) {
          const float4 w1a = ld_global_nc_f4(p.shared_gate_w_f32 + col + 8);
          const float4 w1b = ld_global_nc_f4(p.shared_gate_w_f32 + col + 12);
          const float2 f10 = __bfloat1622float2(p1[0]);
          const float2 f11 = __bfloat1622float2(p1[1]);
          const float2 f12 = __bfloat1622float2(p1[2]);
          const float2 f13 = __bfloat1622float2(p1[3]);
          row_dot = fmaf(f10.x, w1a.x, row_dot);
          row_dot = fmaf(f10.y, w1a.y, row_dot);
          row_dot = fmaf(f11.x, w1a.z, row_dot);
          row_dot = fmaf(f11.y, w1a.w, row_dot);
          row_dot = fmaf(f12.x, w1b.x, row_dot);
          row_dot = fmaf(f12.y, w1b.y, row_dot);
          row_dot = fmaf(f13.x, w1b.z, row_dot);
          row_dot = fmaf(f13.y, w1b.w, row_dot);
        }
      }
    }

    const float2 row_amax_f2 = __bfloat1622float2(row_amax2);
    float row_amax = fmaxf(row_amax_f2.x, row_amax_f2.y);

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffff, row_amax, d));
      if constexpr (HasSharedGate) {
        row_dot += __shfl_xor_sync(0xffffffff, row_dot, d);
      }
    }
    const float shared_g = HasSharedGate ? fast_sigmoid(row_dot) : 0.0f;
    if constexpr (WriteSharedG) {
      if (lane == 0) {
        p.shared_g[t] = shared_g;
      }
    }
    (void)row_dot;
    (void)shared_g;
    const float gs = (row_amax > 1e-12f) ? ((448.0f * 6.0f) * rcp_approx(row_amax)) : 1.0f;
    const float gs_div6 = gs * (1.0f / 6.0f);
    const float inv_gs = (row_amax > 1e-12f) ? (row_amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
    if (lane == 0) p.x_inv_gs[t] = inv_gs;

#pragma unroll
    for (int b = 0; b < kBPL; ++b) {
      const int blk = lane + b * 32;
      float fvals[16];
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0[b]);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1[b]);
      __nv_bfloat162 amax0_2 = __hmax2(__habs2(p0[0]), __habs2(p1[0]));
#pragma unroll
      for (int i = 1; i < 4; ++i) {
        amax0_2 = __hmax2(amax0_2, __hmax2(__habs2(p0[i]), __habs2(p1[i])));
      }
      const float2 amax0_f2 = __bfloat1622float2(amax0_2);
      const float amax0 = fmaxf(amax0_f2.x, amax0_f2.y);

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(p0[i]);
        float2 f1 = __bfloat1622float2(p1[i]);
        fvals[2 * i + 0] = f0.x;
        fvals[2 * i + 1] = f0.y;
        fvals[8 + 2 * i + 0] = f1.x;
        fvals[8 + 2 * i + 1] = f1.y;
      }

      uint8_t sf0_code;
      float sf0_dq;
      cvt_f32_to_e4m3_dequant(amax0 * gs_div6, sf0_code, sf0_dq);
      float step0 = sf0_dq * inv_gs;
      float inv_step0 = (step0 > 0.0f) ? rcp_approx(step0) : 0.0f;

      float s0_lo[8], s0_hi[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s0_lo[i] = fvals[i] * inv_step0;
        s0_hi[i] = fvals[8 + i] * inv_step0;
      }
      uint32_t q0_lo = fp32x8_to_e2m1x8(s0_lo);
      uint32_t q0_hi = fp32x8_to_e2m1x8(s0_hi);

      if constexpr (!FuseSharedOutInK1) {
        if (b == kBPL - 1) {
          pdl_trigger<UsePDL>();
        }
      }

      *reinterpret_cast<uint2*>(dst_q0 + blk * 8) = make_uint2(q0_lo, q0_hi);
      dst_sf0[blk] = sf0_code;

      if constexpr (TwoLimb) {
        float res[16];
        float amax1 = 0.0f;
        const uint8_t* q0_bytes_lo = reinterpret_cast<const uint8_t*>(&q0_lo);
        const uint8_t* q0_bytes_hi = reinterpret_cast<const uint8_t*>(&q0_hi);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 d0 = dequant_e2m1x2(q0_bytes_lo[i]);
          float2 d1 = dequant_e2m1x2(q0_bytes_hi[i]);
          res[2 * i + 0] = fvals[2 * i + 0] - d0.x * step0;
          res[2 * i + 1] = fvals[2 * i + 1] - d0.y * step0;
          res[8 + 2 * i + 0] = fvals[8 + 2 * i + 0] - d1.x * step0;
          res[8 + 2 * i + 1] = fvals[8 + 2 * i + 1] - d1.y * step0;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) amax1 = fmaxf(amax1, fabsf(res[i]));

        uint8_t sf1_code;
        float sf1_dq;
        cvt_f32_to_e4m3_dequant(amax1 * gs_div6, sf1_code, sf1_dq);
        float step1 = sf1_dq * inv_gs;
        float inv_step1 = (step1 > 0.0f) ? rcp_approx(step1) : 0.0f;

        float s1_lo[8], s1_hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          s1_lo[i] = res[i] * inv_step1;
          s1_hi[i] = res[8 + i] * inv_step1;
        }
        uint32_t q1_lo = fp32x8_to_e2m1x8(s1_lo);
        uint32_t q1_hi = fp32x8_to_e2m1x8(s1_hi);

        *reinterpret_cast<uint2*>(dst_q1 + blk * 8) = make_uint2(q1_lo, q1_hi);
        dst_sf1[blk] = sf1_code;
      }
    }

    if constexpr (FuseSharedOutInK1) {
      // raw0/raw1 are now dead: stream coalesced 512B/warp uint4 chunks from shared_out
      // and initialize out_row with sigmoid(dot(x, w_sg)) * shared_out before GEMM2 red.add.
      constexpr int kSharedIters = H / 256;
      const __nv_bfloat16* shared_row = p.shared_out + static_cast<size_t>(t) * H;
#pragma unroll
      for (int iter = 0; iter < kSharedIters; ++iter) {
        const int col = iter * 256 + lane * 8;
        const uint4 sraw = ld_global_nc_u4_l2_256(shared_row + col);
        const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&sraw);
        __nv_bfloat162 out2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 sf = __bfloat1622float2(sh2[i]);
          out2[i] = __floats2bfloat162_rn(sf.x * shared_g, sf.y * shared_g);
        }
        if (iter == kSharedIters - 1) {
          pdl_trigger<UsePDL>();
        }
        *reinterpret_cast<uint4*>(out_row + col) = *reinterpret_cast<const uint4*>(out2);
      }
    }
    return;
  }

  float vals[kBPL][16];
  float row_amax = 0.0f;
  float row_dot = 0.0f;

#pragma unroll
  for (int b = 0; b < kBPL; ++b) {
    const int blk = lane + b * 32;
    const int col = blk * 16;
    const uint4 v0 = *reinterpret_cast<const uint4*>(x_row + col);
    const uint4 v1 = *reinterpret_cast<const uint4*>(x_row + col + 8);
    if constexpr (ZeroOutInK1) {
      *reinterpret_cast<uint4*>(out_row + col + 0) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(out_row + col + 8) = make_uint4(0u, 0u, 0u, 0u);
    }

    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f0 = __bfloat1622float2(p0[i]);
      float2 f1 = __bfloat1622float2(p1[i]);
      vals[b][2 * i + 0] = f0.x;
      vals[b][2 * i + 1] = f0.y;
      vals[b][8 + 2 * i + 0] = f1.x;
      vals[b][8 + 2 * i + 1] = f1.y;
      row_amax = fmaxf(row_amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
      row_amax = fmaxf(row_amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    if constexpr (SharedGateIsBf16) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(p.shared_gate_w_bf16 + col);
      const uint4 w1 = *reinterpret_cast<const uint4*>(p.shared_gate_w_bf16 + col + 8);
      const __nv_bfloat162* pw0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 wf0 = __bfloat1622float2(pw0[i]);
        const float2 wf1 = __bfloat1622float2(pw1[i]);
        row_dot = fmaf(vals[b][2 * i + 0], wf0.x, row_dot);
        row_dot = fmaf(vals[b][2 * i + 1], wf0.y, row_dot);
        row_dot = fmaf(vals[b][8 + 2 * i + 0], wf1.x, row_dot);
        row_dot = fmaf(vals[b][8 + 2 * i + 1], wf1.y, row_dot);
      }
    } else if constexpr (SharedGateIsF32) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        row_dot = fmaf(vals[b][i], p.shared_gate_w_f32[col + i], row_dot);
      }
    }
  }

#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffff, row_amax, d));
    if constexpr (HasSharedGate) {
      row_dot += __shfl_xor_sync(0xffffffff, row_dot, d);
    }
  }
  const float shared_g = HasSharedGate ? (1.0f / (1.0f + expf(-row_dot))) : 0.0f;
  if constexpr (WriteSharedG) {
    if (lane == 0) {
      p.shared_g[t] = shared_g;
    }
  }
  (void)row_dot;
  (void)shared_g;
  const float gs = (row_amax > 1e-12f) ? ((448.0f * 6.0f) * rcp_approx(row_amax)) : 1.0f;
  const float inv_gs = (row_amax > 1e-12f) ? (row_amax * rcp_approx(448.0f * 6.0f)) : 0.0f;
  if (lane == 0) p.x_inv_gs[t] = inv_gs;

#pragma unroll
  for (int b = 0; b < kBPL; ++b) {
    const int blk = lane + b * 32;
    float amax0 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      amax0 = fmaxf(amax0, fabsf(vals[b][i]));

    float sf0_f = fminf(gs * (amax0 * rcp_approx(6.0f)), 448.0f);
    __nv_fp8_e4m3 sf0_fp8(sf0_f);
    float step0 = static_cast<float>(sf0_fp8) * inv_gs;
    float inv_step0 = (step0 > 0.0f) ? rcp_approx(step0) : 0.0f;

    float s0_lo[8], s0_hi[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s0_lo[i] = vals[b][i] * inv_step0;
      s0_hi[i] = vals[b][8 + i] * inv_step0;
    }
    uint32_t q0_lo = fp32x8_to_e2m1x8(s0_lo);
    uint32_t q0_hi = fp32x8_to_e2m1x8(s0_hi);

    *reinterpret_cast<uint2*>(dst_q0 + blk * 8) = make_uint2(q0_lo, q0_hi);
    dst_sf0[blk] = sf0_fp8.__x;

    if constexpr (TwoLimb) {
      float res[16];
      float amax1 = 0.0f;
      const uint8_t* q0_bytes_lo = reinterpret_cast<const uint8_t*>(&q0_lo);
      const uint8_t* q0_bytes_hi = reinterpret_cast<const uint8_t*>(&q0_hi);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 d0 = dequant_e2m1x2(q0_bytes_lo[i]);
        float2 d1 = dequant_e2m1x2(q0_bytes_hi[i]);
        res[2 * i + 0] = vals[b][2 * i + 0] - d0.x * step0;
        res[2 * i + 1] = vals[b][2 * i + 1] - d0.y * step0;
        res[8 + 2 * i + 0] = vals[b][8 + 2 * i + 0] - d1.x * step0;
        res[8 + 2 * i + 1] = vals[b][8 + 2 * i + 1] - d1.y * step0;
      }
#pragma unroll
      for (int i = 0; i < 16; ++i)
        amax1 = fmaxf(amax1, fabsf(res[i]));

      float sf1_f = fminf(gs * (amax1 * rcp_approx(6.0f)), 448.0f);
      __nv_fp8_e4m3 sf1_fp8(sf1_f);
      float step1 = static_cast<float>(sf1_fp8) * inv_gs;
      float inv_step1 = (step1 > 0.0f) ? rcp_approx(step1) : 0.0f;

      float s1_lo[8], s1_hi[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s1_lo[i] = res[i] * inv_step1;
        s1_hi[i] = res[8 + i] * inv_step1;
      }
      uint32_t q1_lo = fp32x8_to_e2m1x8(s1_lo);
      uint32_t q1_hi = fp32x8_to_e2m1x8(s1_hi);

      *reinterpret_cast<uint2*>(dst_q1 + blk * 8) = make_uint2(q1_lo, q1_hi);
      dst_sf1[blk] = sf1_fp8.__x;
    }
  }

  if constexpr (FuseSharedOutInK1) {
    constexpr int kSharedIters = H / 256;
    const __nv_bfloat16* shared_row = p.shared_out + static_cast<size_t>(t) * H;
#pragma unroll
    for (int iter = 0; iter < kSharedIters; ++iter) {
      const int col = iter * 256 + lane * 8;
      const uint4 sraw = *reinterpret_cast<const uint4*>(shared_row + col);
      const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&sraw);
      __nv_bfloat162 out2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 sf = __bfloat1622float2(sh2[i]);
        out2[i] = __floats2bfloat162_rn(sf.x * shared_g, sf.y * shared_g);
      }
      *reinterpret_cast<uint4*>(out_row + col) = *reinterpret_cast<const uint4*>(out2);
    }
  }
}

// ============================================================================
// Kernel 2: Prefix Scan + Tile Descriptor Build + Routing Scatter
// Templated on MaxE in {256, 512, 1024} for tight SMEM & unrolled register scan while
// supporting arbitrary runtime 1 <= E <= MaxE (unused e >= E padded to 0) and 1 <= TopK <= 32
// with exact 1-2 cycle host-precomputed magic-multiplier division (zero software integer div).
// ============================================================================

template <int BM>
__device__ __forceinline__ int div_ceil_bm(int c) {
  if constexpr (BM == 64) {
    return (c + 63) >> 6;
  } else if constexpr (BM == 128) {
    return (c + 127) >> 7;
  } else {
    return (c > 0) ? static_cast<int>(static_cast<uint32_t>(c + BM - 1) / static_cast<uint32_t>(BM)) : 0;
  }
}

template <int MaxE, int BM, bool UsePDL>
__global__ void __launch_bounds__(256) prologue_scan_and_scatter_kernel(PrefillParams p) {
  static_assert(MaxE == 256 || MaxE == 512 || MaxE == 1024, "MaxE must be 256, 512, or 1024");
  static_assert(BM == 64 || BM == 96 || BM == 128, "BM must be 64, 96, or 128");

  __shared__ int s_tot[MaxE];
  __shared__ int s_off[MaxE];
  __shared__ int s_toff[MaxE + 1];
  __shared__ int s_cur[MaxE];
  __shared__ uint16_t s_rank[UsePDL ? MaxE : 1];
  __shared__ int s_htoff[UsePDL ? (MaxE + 1) : 1];
  __shared__ int s_n_hot;
  __shared__ int s_n_cold;

  const int tid = threadIdx.x;
  const int chunk = blockIdx.x;
  const int E = p.E;
  const int TopK = p.TopK;
  const int total = p.T * TopK;
  const int chunk_sz = (total + kRouteChunks - 1) / kRouteChunks;
  const int beg = chunk * chunk_sz;
  const int end = min(total, beg + chunk_sz);

  pdl_wait<UsePDL>();

  constexpr int kExpPerThr = MaxE / 256;  // 1 for MaxE=256, 2 for MaxE=512, 4 for MaxE=1024
  int my_prefix[kExpPerThr];
  int tot[kExpPerThr];

#pragma unroll
  for (int j = 0; j < kExpPerThr; ++j) {
    const int e = tid + j * 256;
    if (e < E) {
      int mp = 0;
      int t = 0;
#pragma unroll
      for (int c = 0; c < kRouteChunks; ++c) {
        const int v = p.part_cnt[c * E + e];
        if (c < chunk) mp += v;
        t += v;
      }
      my_prefix[j] = mp;
      tot[j] = t;
      s_tot[e] = t;
    } else {
      s_tot[e] = 0;
    }
  }
  __syncthreads();

  if (tid < 32) {
    constexpr int kPerLane = MaxE / 32;  // 8 for MaxE=256, 16 for MaxE=512, 32 for MaxE=1024
    if constexpr (kPerLane <= 16) {
      int s = 0, st = 0;
      int lc[kPerLane], lt[kPerLane];
#pragma unroll
      for (int k = 0; k < kPerLane; ++k) {
        const int c = s_tot[tid * kPerLane + k];
        lc[k] = s;
        lt[k] = st;
        s += c;
        st += div_ceil_bm<BM>(c);
      }
      int tok_sum = s, tile_sum = st;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffff, tok_sum, d);
        const int b = __shfl_up_sync(0xffffffff, tile_sum, d);
        if (tid >= d) {
          tok_sum += a;
          tile_sum += b;
        }
      }
#pragma unroll
      for (int k = 0; k < kPerLane; ++k) {
        s_off[tid * kPerLane + k] = tok_sum - s + lc[k];
        s_toff[tid * kPerLane + k] = tile_sum - st + lt[k];
      }
      if (tid == 31) {
        s_toff[MaxE] = tile_sum;
        if (chunk == 0) *p.num_m_tiles = tile_sum;
      }
    } else {
      const int base = tid * kPerLane;
      int s = 0, st = 0;
#pragma unroll 4
      for (int k = 0; k < kPerLane; ++k) {
        const int c = s_tot[base + k];
        s += c;
        st += div_ceil_bm<BM>(c);
      }
      int tok_sum = s, tile_sum = st;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffff, tok_sum, d);
        const int b = __shfl_up_sync(0xffffffff, tile_sum, d);
        if (tid >= d) {
          tok_sum += a;
          tile_sum += b;
        }
      }
      int cur_tok = tok_sum - s;
      int cur_tile = tile_sum - st;
#pragma unroll 4
      for (int k = 0; k < kPerLane; ++k) {
        const int idx = base + k;
        const int c = s_tot[idx];
        s_off[idx] = cur_tok;
        s_toff[idx] = cur_tile;
        cur_tok += c;
        cur_tile += div_ceil_bm<BM>(c);
      }
      if (tid == 31) {
        s_toff[MaxE] = tile_sum;
        if (chunk == 0) *p.num_m_tiles = tile_sum;
      }
    }
  }
  __syncthreads();

  if constexpr (UsePDL) {
    if (chunk == 0) {
      if (tid < 32) {
        constexpr int kPerLane = MaxE / 32;
        const int base = tid * kPerLane;
        int hs = 0, cs = 0, hts = 0;
#pragma unroll 4
        for (int k = 0; k < kPerLane; ++k) {
          const int c = s_tot[base + k];
          if (c > BM) {
            ++hs;
            hts += div_ceil_bm<BM>(c);
          } else if (c > 0) {
            ++cs;
          }
        }
        int h_sum = hs, c_sum = cs, ht_sum = hts;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int ah = __shfl_up_sync(0xffffffff, h_sum, d);
          const int ac = __shfl_up_sync(0xffffffff, c_sum, d);
          const int aht = __shfl_up_sync(0xffffffff, ht_sum, d);
          if (tid >= d) {
            h_sum += ah;
            c_sum += ac;
            ht_sum += aht;
          }
        }
        int cur_h = h_sum - hs;
        int cur_c = c_sum - cs;
        int cur_ht = ht_sum - hts;
#pragma unroll 4
        for (int k = 0; k < kPerLane; ++k) {
          const int idx = base + k;
          const int c = s_tot[idx];
          if (c > BM) {
            s_rank[idx] = static_cast<uint16_t>(cur_h);
            s_htoff[cur_h] = cur_ht;
            ++cur_h;
            cur_ht += div_ceil_bm<BM>(c);
          } else if (c > 0) {
            s_rank[idx] = static_cast<uint16_t>(cur_c);
            ++cur_c;
          } else {
            s_rank[idx] = 0u;
          }
        }
        if (tid == 31) {
          s_htoff[h_sum] = ht_sum;
          s_n_hot = h_sum;
          s_n_cold = c_sum;
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int j = 0; j < kExpPerThr; ++j) {
    const int e = tid + j * 256;
    if (e < E) {
      s_cur[e] = s_off[e] + my_prefix[j];
      if (chunk == 0) {
        p.counts[e] = tot[j];
        p.offsets[e] = s_off[e];
        if constexpr (UsePDL) {
          const int n_hot = s_n_hot;
          const int n_cold = s_n_cold;
          if (n_hot == 0 || n_cold == 0) {
            const int t0 = s_toff[e];
            const int t1 = s_toff[e + 1];
            for (int u = t0; u < t1; ++u) {
              p.tile_desc[u] = e | ((u - t0) << 16);
            }
          } else {
            // Tile-proportional hot-cold spread: keep each multi-tile expert's tg=0..nt-1
            // consecutive for 100% L2 weight reuse while spacing distinct hot experts across
            // the sequential single-tile stream proportionally to tile count (O(1) bijection).
            const uint32_t ht_sum = static_cast<uint32_t>(s_htoff[n_hot]);
            const uint32_t nc_u = static_cast<uint32_t>(n_cold);
            const int c = tot[j];
            if (c > BM) {
              const int rh = static_cast<int>(s_rank[e]);
              const int nt = div_ceil_bm<BM>(c);
              const uint32_t h_off = static_cast<uint32_t>(s_htoff[rh]);
              const int base_u = static_cast<int>(h_off + (h_off * nc_u) / ht_sum);
              for (int tg = 0; tg < nt; ++tg) {
                p.tile_desc[base_u + tg] = e | (tg << 16);
              }
            } else if (c > 0) {
              const uint32_t rc = static_cast<uint32_t>(s_rank[e]);
              const int thresh = static_cast<int>(((rc + 1u) * ht_sum - 1u) / nc_u);
              int lo = 0, hi = n_hot;
              while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_htoff[mid] <= thresh) lo = mid + 1;
                else hi = mid;
              }
              p.tile_desc[static_cast<int>(rc) + s_htoff[lo]] = e;
            }
          }
        } else {
          const int t0 = s_toff[e];
          const int t1 = s_toff[e + 1];
          for (int u = t0; u < t1; ++u) {
            p.tile_desc[u] = e | ((u - t0) << 16);
          }
        }
      }
    }
  }
  __syncthreads();

  // Trigger GEMM1 CTA ramp on idle SMs while our 32 CTAs finish scattering slot_tok/slot_weight.
  pdl_trigger<UsePDL>();

  const uint32_t topk_mul = p.topk_mul;
  const uint32_t topk_shift = p.topk_shift;
  if (topk_mul == 0u) {
    for (int i = beg + tid; i < end; i += 256) {
      const int e = p.topk_ids[i];
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
        const int slot = atomicAdd(&s_cur[e], 1);
        p.slot_tok[slot] = static_cast<int>(static_cast<uint32_t>(i) >> topk_shift);
        p.slot_weight[slot] = p.topk_weights[i];
      }
    }
  } else {
    for (int i = beg + tid; i < end; i += 256) {
      const int e = p.topk_ids[i];
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
        const int slot = atomicAdd(&s_cur[e], 1);
        p.slot_tok[slot] = static_cast<int>(__umulhi(static_cast<uint32_t>(i), topk_mul) >> topk_shift);
        p.slot_weight[slot] = p.topk_weights[i];
      }
    }
  }
}

// ============================================================================
// Kernel 2-Hybrid: Dual-BM (BM=128 Hot / BM=64 Cold) Partition + Wave-Interleaved
// Tile Builder + Routing Scatter
//   - Hot experts (cnt > 64): routed to BM=128 Stages=2 tiles (zero double weight
//     streaming on 65..128-token experts!) with O(1) tile-proportional interleaving
//     of multi-tile (>128) and single-tile (65..128) hot experts across SM waves.
//   - Cold experts (1 <= cnt <= 64): routed to BM=64 Stages=3 tiles (4/4 active
//     warps, 2-deep cp.async pipeline, 100% L2::evict_first).
// ============================================================================

template <int MaxE, bool UsePDL>
__global__ void __launch_bounds__(256) prologue_scan_and_scatter_hybrid_kernel(PrefillParams p) {
  static_assert(MaxE == 256 || MaxE == 512 || MaxE == 1024, "MaxE must be 256, 512, or 1024");

  __shared__ int s_tot[MaxE];
  __shared__ int s_off[MaxE];
  __shared__ int s_cur[MaxE];
  __shared__ int s_hmtoff[MaxE + 1];
  __shared__ uint16_t s_rank[MaxE];
  __shared__ int s_n_hm;
  __shared__ int s_n_hs;
  __shared__ int s_n_cold;

  const int tid = threadIdx.x;
  const int chunk = blockIdx.x;
  const int E = p.E;
  const int TopK = p.TopK;
  const int total = p.T * TopK;
  const int chunk_sz = (total + kRouteChunks - 1) / kRouteChunks;
  const int beg = chunk * chunk_sz;
  const int end = min(total, beg + chunk_sz);

  pdl_wait<UsePDL>();

  constexpr int kExpPerThr = MaxE / 256;
  int my_prefix[kExpPerThr];
  int tot[kExpPerThr];

#pragma unroll
  for (int j = 0; j < kExpPerThr; ++j) {
    const int e = tid + j * 256;
    if (e < E) {
      int mp = 0;
      int t = 0;
#pragma unroll
      for (int c = 0; c < kRouteChunks; ++c) {
        const int v = p.part_cnt[c * E + e];
        if (c < chunk) mp += v;
        t += v;
      }
      my_prefix[j] = mp;
      tot[j] = t;
      s_tot[e] = t;
    } else {
      s_tot[e] = 0;
    }
  }
  __syncthreads();

  if (tid < 32) {
    constexpr int kPerLane = MaxE / 32;
    const int base = tid * kPerLane;
    int s_tok_l = 0, hm_l = 0, hs_l = 0, hmt_l = 0, cold_l = 0;
#pragma unroll 4
    for (int k = 0; k < kPerLane; ++k) {
      const int c = s_tot[base + k];
      s_tok_l += c;
      if (c > 128) {
        ++hm_l;
        hmt_l += (c + 127) >> 7;
      } else if (c > 64) {
        ++hs_l;
      } else if (c > 0) {
        ++cold_l;
      }
    }
    int tok_sum = s_tok_l, hm_sum = hm_l, hs_sum = hs_l, hmt_sum = hmt_l, cold_sum = cold_l;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a_tok = __shfl_up_sync(0xffffffff, tok_sum, d);
      const int a_hm = __shfl_up_sync(0xffffffff, hm_sum, d);
      const int a_hs = __shfl_up_sync(0xffffffff, hs_sum, d);
      const int a_hmt = __shfl_up_sync(0xffffffff, hmt_sum, d);
      const int a_cold = __shfl_up_sync(0xffffffff, cold_sum, d);
      if (tid >= d) {
        tok_sum += a_tok;
        hm_sum += a_hm;
        hs_sum += a_hs;
        hmt_sum += a_hmt;
        cold_sum += a_cold;
      }
    }
    int cur_tok = tok_sum - s_tok_l;
    int cur_hm = hm_sum - hm_l;
    int cur_hs = hs_sum - hs_l;
    int cur_hmt = hmt_sum - hmt_l;
    int cur_cold = cold_sum - cold_l;
#pragma unroll 4
    for (int k = 0; k < kPerLane; ++k) {
      const int idx = base + k;
      const int c = s_tot[idx];
      s_off[idx] = cur_tok;
      cur_tok += c;
      if (c > 128) {
        s_rank[idx] = static_cast<uint16_t>(cur_hm);
        s_hmtoff[cur_hm] = cur_hmt;
        ++cur_hm;
        cur_hmt += (c + 127) >> 7;
      } else if (c > 64) {
        s_rank[idx] = static_cast<uint16_t>(cur_hs);
        ++cur_hs;
      } else if (c > 0) {
        s_rank[idx] = static_cast<uint16_t>(cur_cold);
        ++cur_cold;
      } else {
        s_rank[idx] = 0u;
      }
    }
    if (tid == 31) {
      s_hmtoff[hm_sum] = hmt_sum;
      s_n_hm = hm_sum;
      s_n_hs = hs_sum;
      s_n_cold = cold_sum;
      if (chunk == 0) {
        *p.num_m_tiles = hmt_sum + hs_sum;
        *p.num_cold_tiles = cold_sum;
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < kExpPerThr; ++j) {
    const int e = tid + j * 256;
    if (e < E) {
      s_cur[e] = s_off[e] + my_prefix[j];
      if (chunk == 0) {
        const int c = tot[j];
        p.counts[e] = c;
        p.offsets[e] = s_off[e];
        if (c > 64) {
          const int n_hm = s_n_hm;
          const int n_hs = s_n_hs;
          if (n_hm == 0) {
            p.tile_desc[static_cast<int>(s_rank[e])] = e;
          } else if (n_hs == 0) {
            const int rh = static_cast<int>(s_rank[e]);
            const int nt = (c + 127) >> 7;
            const int base_u = s_hmtoff[rh];
            for (int tg = 0; tg < nt; ++tg) {
              p.tile_desc[base_u + tg] = e | (tg << 16);
            }
          } else {
            const uint32_t hm_tot = static_cast<uint32_t>(s_hmtoff[n_hm]);
            const uint32_t nhs_u = static_cast<uint32_t>(n_hs);
            if (c > 128) {
              const int rh = static_cast<int>(s_rank[e]);
              const int nt = (c + 127) >> 7;
              const uint32_t h_off = static_cast<uint32_t>(s_hmtoff[rh]);
              const int base_u = static_cast<int>(h_off + (h_off * nhs_u) / hm_tot);
              for (int tg = 0; tg < nt; ++tg) {
                p.tile_desc[base_u + tg] = e | (tg << 16);
              }
            } else {
              const uint32_t rc = static_cast<uint32_t>(s_rank[e]);
              const int thresh = static_cast<int>(((rc + 1u) * hm_tot - 1u) / nhs_u);
              int lo = 0, hi = n_hm;
              while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_hmtoff[mid] <= thresh) lo = mid + 1;
                else hi = mid;
              }
              p.tile_desc[static_cast<int>(rc) + s_hmtoff[lo]] = e;
            }
          }
        } else if (c > 0) {
          p.tile_desc_cold[static_cast<int>(s_rank[e])] = e;
        }
      }
    }
  }
  __syncthreads();

  pdl_trigger<UsePDL>();

  const uint32_t topk_mul = p.topk_mul;
  const uint32_t topk_shift = p.topk_shift;
  if (topk_mul == 0u) {
    for (int i = beg + tid; i < end; i += 256) {
      const int e = p.topk_ids[i];
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
        const int slot = atomicAdd(&s_cur[e], 1);
        p.slot_tok[slot] = static_cast<int>(static_cast<uint32_t>(i) >> topk_shift);
        p.slot_weight[slot] = p.topk_weights[i];
      }
    }
  } else {
    for (int i = beg + tid; i < end; i += 256) {
      const int e = p.topk_ids[i];
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
        const int slot = atomicAdd(&s_cur[e], 1);
        p.slot_tok[slot] = static_cast<int>(__umulhi(static_cast<uint32_t>(i), topk_mul) >> topk_shift);
        p.slot_weight[slot] = p.topk_weights[i];
      }
    }
  }
}

// ============================================================================
// Shared Tensor Core Mainloop (m16n8k64 NVFP4 block-scaled MMA, 2-3 stage cp.async)
// Works for any K % 64 == 0 (H=2048/2560/3072/4096; I=256/320/384/512/640/768/1024).
// ============================================================================

template <int K, int BM, int Stages, bool TwoLimb, bool IsGemm1, bool OptMainloop, bool PreloadW0 = false>
__device__ __forceinline__ void mma_mainloop(
    float (&acc)[4][BM / 32][4],
    uint8_t* smem,
    const uint8_t* wbase,
    const uint8_t* wsfbase,
    int seg0,
    int seg1,
    const uint8_t* xq0_base,
    const uint8_t* xsf0_base,
    const uint8_t* xq1_base,
    const uint8_t* xsf1_base,
    const int* s_row_idx,
    int m0_direct,
    int mcount,
    bool do_pdl_wait = true,
    uint64_t w_l2_policy = 0ull) {
  static_assert(K % 64 == 0, "K must be a multiple of 64");
  static_assert(BM == 64 || BM == 96 || BM == 128, "BM must be 64, 96, or 128");
  static_assert(!PreloadW0 || (OptMainloop && K >= 128), "PreloadW0 requires OptMainloop and K >= 128");

  using SL = StageLayout<BM, Stages, TwoLimb>;
  constexpr bool kHasK64Tail = (K % 128) == 64;
  constexpr int kNT = BM / 32;
  constexpr int kMPerWarp = BM / 4;
  constexpr int kRowB = K / 2;
  constexpr int kKP = K / 16;
  constexpr int kXsfStride = (kKP + 7) & ~7;  // 8B-aligned for cp.async8 (equals kKP whenever K % 128 == 0)
  constexpr int kKP4 = kKP / 4;
  constexpr int kNumFullStages = kRowB / kKS;
  constexpr int kNumStages = kNumFullStages + (kHasK64Tail ? 1 : 0);
  constexpr int kXIter = (BM * 4 + kThreads - 1) / kThreads;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;

  // Precompute loop-invariant global base pointers & SMEM offsets outside K-loop for OptMainloop.
  // Note: sw_off[1] == sw_off0 + 4096 and sx_off[i] == sw_off0 + i * 4096 (saves 3 live regs).
  const uint8_t* w_src0[2];
  int r0 = 0;
  int sw_off0 = 0;
  const uint8_t* x0_src0[kXIter];
  const uint8_t* x1_src0[kXIter];
  bool x_valid[kXIter];
  const uint8_t* sf_src0 = nullptr;
  const uint8_t* sf_src1 = nullptr;
  int sf_dst_off = 0;
  bool sf_valid = false;
  (void)m0_direct;
  (void)s_row_idx;
  (void)x1_src0;
  (void)sf_src1;
  (void)r0;
  (void)w_l2_policy;

  if constexpr (OptMainloop) {
    r0 = tid >> 2;
    const int pc0 = tid & 3;
    sw_off0 = r0 * kKS + ((pc0 ^ swz64(r0)) * 16);
    w_src0[0] = wbase + static_cast<size_t>(seg0 + r0) * kRowB + pc0 * 16;
    w_src0[1] = wbase + static_cast<size_t>(seg1 + r0) * kRowB + pc0 * 16;

    if (tid < 128) {
      const int c = tid & 1;
      const int i = (tid >> 1) & 31;
      const int sgi = tid >> 6;
      const int n = (sgi ? seg1 : seg0) + i;
      sf_src0 = wsfbase + (static_cast<size_t>(n >> 7) * kKP4 + c) * 512 + (n & 31) * 16 + ((n >> 5) & 3) * 4;
      sf_dst_off = SL::OFF_WSF + ((c * 2 + sgi) * 32 + i) * 8;
    }

    if constexpr (PreloadW0) {
      // Pre-wait PDL stage-0 weight + weight-scale cp.async directly into SMEM slot 0
      // while K3 (gemm1_swiglu_quant) finishes its epilogue!
      // w_l2_policy != 0ull is CTA-uniform: skip cache_hint + SMEM mask on multi-tile experts.
      if (w_l2_policy != 0ull) {
        cp_async16_l2_256_hint(smem + SL::OFF_W + sw_off0, w_src0[0], w_l2_policy);
        cp_async16_l2_256_hint(smem + SL::OFF_W + 4096 + sw_off0, w_src0[1], w_l2_policy);
        if (tid < 128) {
          cp_async8_l2_128_hint(smem + sf_dst_off, sf_src0, w_l2_policy);
        }
      } else {
        cp_async16_l2_256(smem + SL::OFF_W + sw_off0, w_src0[0]);
        cp_async16_l2_256(smem + SL::OFF_W + 4096 + sw_off0, w_src0[1]);
        if (tid < 128) {
          cp_async8_l2_128(smem + sf_dst_off, sf_src0);
        }
      }
      if (do_pdl_wait) {
        cp_commit();
        pdl_wait<true>();
      }
    }

#pragma unroll
    for (int i = 0; i < kXIter; ++i) {
      const int r = r0 + i * 64;
      if (r < BM) {
        const int src_row = IsGemm1 ? s_row_idx[r] : (m0_direct + min(r, mcount - 1));
        x_valid[i] = (r < mcount);
        const size_t off0 = static_cast<size_t>(src_row) * kRowB + pc0 * 16;
        x0_src0[i] = xq0_base + off0;
        if constexpr (TwoLimb) {
          x1_src0[i] = xq1_base + off0;
        }
      } else {
        x_valid[i] = false;
        x0_src0[i] = xq0_base;
        if constexpr (TwoLimb) {
          x1_src0[i] = xq1_base;
        }
      }
    }
    if (tid >= 128 && (BM == 128 || tid < 128 + BM)) {
      const int r = tid - 128;
      const int src_row = IsGemm1 ? s_row_idx[r] : (m0_direct + min(r, mcount - 1));
      const size_t off0 = static_cast<size_t>(src_row) * kXsfStride;
      sf_src0 = xsf0_base + off0;
      if constexpr (TwoLimb) {
        sf_src1 = xsf1_base + off0;
      }
      sf_dst_off = SL::OFF_XSF0 + r * 8;
      sf_valid = (r < mcount);
    }

    if constexpr (PreloadW0) {
#pragma unroll
      for (int i = 0; i < kXIter; ++i) {
        if (i == 0 || (mcount > 64 && (BM == 128 || r0 < (BM - 64)))) {
          cp_async16_pred_l2_128(smem + SL::OFF_X0 + i * 4096 + sw_off0, x0_src0[i], x_valid[i] ? 16 : 0);
          if constexpr (TwoLimb) {
            cp_async16_pred_l2_128(smem + SL::OFF_X1 + i * 4096 + sw_off0, x1_src0[i], x_valid[i] ? 16 : 0);
          }
        }
      }
      if (tid >= 128 && (BM == 128 || tid < 128 + BM) && (tid < 192 || mcount > 64)) {
        cp_async8_pred_l2_128(smem + sf_dst_off, sf_src0, sf_valid ? 8 : 0);
        if constexpr (TwoLimb) {
          cp_async8_pred_l2_128(smem + sf_dst_off + (SL::OFF_XSF1 - SL::OFF_XSF0), sf_src1, sf_valid ? 8 : 0);
        }
      }
      cp_commit();
    }
  }

  auto issue = [&](int s, int st_off) {
    uint8_t* st = smem + st_off;
    uint8_t* sw = st + SL::OFF_W;
    uint8_t* sx0 = st + SL::OFF_X0;
    uint8_t* sx1 = st + SL::OFF_X1;
    const bool is_tail_k64 = kHasK64Tail && (s == kNumFullStages);

    if constexpr (OptMainloop) {
      const size_t k_off = static_cast<size_t>(s) * kKS;
      const bool pc_ok = (!is_tail_k64 || ((tid & 3) < 2));
      if (pc_ok) {
        if (w_l2_policy != 0ull) {
          cp_async16_l2_256_hint(sw + sw_off0, w_src0[0] + k_off, w_l2_policy);
          cp_async16_l2_256_hint(sw + 4096 + sw_off0, w_src0[1] + k_off, w_l2_policy);
        } else {
          cp_async16_l2_256(sw + sw_off0, w_src0[0] + k_off);
          cp_async16_l2_256(sw + 4096 + sw_off0, w_src0[1] + k_off);
        }
#pragma unroll
        for (int i = 0; i < kXIter; ++i) {
          if (i == 0 || (mcount > 64 && (BM == 128 || r0 < (BM - 64)))) {
            cp_async16_pred_l2_128(sx0 + i * 4096 + sw_off0, x0_src0[i] + k_off, x_valid[i] ? 16 : 0);
            if constexpr (TwoLimb) {
              cp_async16_pred_l2_128(sx1 + i * 4096 + sw_off0, x1_src0[i] + k_off, x_valid[i] ? 16 : 0);
            }
          }
        }
      }
      if (tid < 128) {
        if (!is_tail_k64 || ((tid & 1) == 0)) {
          if (w_l2_policy != 0ull) {
            cp_async8_l2_128_hint(st + sf_dst_off, sf_src0 + static_cast<size_t>(s) * (kCPS * 512), w_l2_policy);
          } else {
            cp_async8_l2_128(st + sf_dst_off, sf_src0 + static_cast<size_t>(s) * (kCPS * 512));
          }
        }
      } else if ((BM == 128 || tid < 128 + BM) && (tid < 192 || mcount > 64)) {
        const size_t xsf_k_off = static_cast<size_t>(s) * (kCPS * 4);
        cp_async8_pred_l2_128(st + sf_dst_off, sf_src0 + xsf_k_off, sf_valid ? 8 : 0);
        if constexpr (TwoLimb) {
          cp_async8_pred_l2_128(
              st + sf_dst_off + (SL::OFF_XSF1 - SL::OFF_XSF0), sf_src1 + xsf_k_off, sf_valid ? 8 : 0);
        }
      }
    } else {
      uint8_t* swsf = st + SL::OFF_WSF;
      uint8_t* sxsf0 = st + SL::OFF_XSF0;
      uint8_t* sxsf1 = st + SL::OFF_XSF1;

#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * kThreads;
        const int r = idx >> 2;
        const int pc = idx & 3;
        if (!is_tail_k64 || pc < 2) {
          const int row_g = (r < kSeg) ? (seg0 + r) : (seg1 + r - kSeg);
          const uint8_t* src = wbase + static_cast<size_t>(row_g) * kRowB + s * kKS + pc * 16;
          cp_async16(sw + r * kKS + ((pc ^ swz64(r)) * 16), src);
        }
      }

#pragma unroll
      for (int i = 0; i < kXIter; ++i) {
        const int idx = tid + i * kThreads;
        const int r = idx >> 2;
        const int pc = idx & 3;
        if (!is_tail_k64 || pc < 2) {
          const int src_row = s_row_idx[r];
          const int bytes = (r < mcount) ? 16 : 0;
          const size_t off = static_cast<size_t>(src_row) * kRowB + s * kKS + pc * 16;
          cp_async16_pred(sx0 + r * kKS + ((pc ^ swz64(r)) * 16), xq0_base + off, bytes);
          if constexpr (TwoLimb) {
            cp_async16_pred(sx1 + r * kKS + ((pc ^ swz64(r)) * 16), xq1_base + off, bytes);
          }
        }
      }

      if (tid < 128) {
        const int c = tid & 1;
        if (!is_tail_k64 || c == 0) {
          const int i = (tid >> 1) & 31;
          const int sgi = tid >> 6;
          const int n = (sgi ? seg1 : seg0) + i;
          const uint8_t* src =
              wsfbase + (static_cast<size_t>(n >> 7) * kKP4 + (kCPS * s + c)) * 512 + (n & 31) * 16 + ((n >> 5) & 3) * 4;
          cp_async8(swsf + ((c * 2 + sgi) * 32 + i) * 8, src);
        }
      } else if (tid < 128 + BM) {
        const int r = tid - 128;
        const int src_row = s_row_idx[r];
        const size_t off = static_cast<size_t>(src_row) * kXsfStride + s * (kCPS * 4);
        cp_async8(sxsf0 + r * 8, xsf0_base + off);
        if constexpr (TwoLimb) cp_async8(sxsf1 + r * 8, xsf1_base + off);
      }
    }
  };

  auto load_wsf = [&](const uint8_t* swsf, int R, int c) -> uint32_t {
    const int sgi = R >> 6;
    const int h = (R >> 5) & 1;
    const int i = R & 31;
    return *reinterpret_cast<const uint32_t*>(swsf + ((c * 2 + sgi) * 32 + i) * 8 + h * 4);
  };

#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < kNT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[a][b][c] = 0.0f;

  constexpr int kPrefetchStart = PreloadW0 ? 1 : 0;
#pragma unroll
  for (int s = kPrefetchStart; s < Stages - 1; ++s) {
    if (s < kNumStages) issue(s, s * SL::SLOTB);
    cp_commit();
  }

  const int T_warp = wm * kMPerWarp;
  const bool warp_has_work = (T_warp < mcount);

  // Loop-invariant SMEM offsets for A and B fragments (swz64(16*k + x) == swz64(x)):
  // For OptMainloop B-fragment ldmatrix_x4, swap lane bits 3 & 4 so ldmatrix returns
  // even-aligned pairs (b0[2*bp], b1[2*bp]) and (b0[2*bp+1], b1[2*bp+1]) directly -> 0 MOVs before OMMA!
  const int a_lane_off = (lane & 15) * kKS + (((lane >> 4) ^ swz64(lane & 15)) * 16);
  const int b_row_in_16 = OptMainloop ? (((lane >> 4) << 3) | (lane & 7)) : (lane & 15);
  const int b_k_half = OptMainloop ? ((lane >> 3) & 1) : (lane >> 4);
  const int b_lane_off = T_warp * kKS + b_row_in_16 * kKS + ((b_k_half ^ swz64(b_row_in_16)) * 16);
  const int wsf_lane_off = (g + 8 * (lane & 1)) * 8;

  auto load_a_mt = [&](const uint8_t* sw, const uint8_t* swsf, int mt, int c, uint32_t (&af)[4], uint32_t& sfa) {
    if constexpr (OptMainloop) {
      const int R_base = IsGemm1 ? (((mt >> 1) * 64) + wn * 32 + (mt & 1) * 16) : (wn * 64 + mt * 16);
      ldmatrix_x4(af[0], af[1], af[2], af[3], smem_u32(sw + R_base * kKS + (a_lane_off ^ (c * 32))));
      const int sgi = R_base >> 6;
      const int h = (R_base >> 5) & 1;
      const int i_hi = R_base & 16;
      sfa = *reinterpret_cast<const uint32_t*>(swsf + ((c * 2 + sgi) * 32 + i_hi) * 8 + h * 4 + wsf_lane_off);
    } else {
      const int R_base = IsGemm1 ? (((mt >> 1) * 64) + wn * 32 + (mt & 1) * 16) : (wn * 64 + mt * 16);
      const int r_a = R_base + (lane & 15);
      const int p_a = (2 * c + (lane >> 4)) ^ swz64(r_a);
      ldmatrix_x4(af[0], af[1], af[2], af[3], smem_u32(sw + r_a * kKS + p_a * 16));
      sfa = load_wsf(swsf, R_base + g + 8 * (lane & 1), c);
    }
  };

  int st_rd_off = 0;
  int st_wr_off = ((Stages - 1) % Stages) * SL::SLOTB;

  for (int s = 0; s < kNumStages; ++s) {
    cp_wait<Stages - 2>();
    __syncthreads();

    if (s + Stages - 1 < kNumStages) {
      issue(s + Stages - 1, st_wr_off);
    }
    cp_commit();

    const uint8_t* st = smem + st_rd_off;
    if constexpr (Stages == 2) {
      st_rd_off ^= SL::SLOTB;
      st_wr_off ^= SL::SLOTB;
    } else {
      st_rd_off = (st_rd_off == (Stages - 1) * SL::SLOTB) ? 0 : (st_rd_off + SL::SLOTB);
      st_wr_off = (st_wr_off == (Stages - 1) * SL::SLOTB) ? 0 : (st_wr_off + SL::SLOTB);
    }

    if (!warp_has_work) continue;

    const uint8_t* sw = st + SL::OFF_W;
    const uint8_t* sx0 = st + SL::OFF_X0;
    const uint8_t* sx1 = st + SL::OFF_X1;
    const uint8_t* swsf = st + SL::OFF_WSF;
    const uint8_t* sxsf0 = st + SL::OFF_XSF0;
    const uint8_t* sxsf1 = st + SL::OFF_XSF1;

    const int c_end = (kHasK64Tail && (s == kNumFullStages)) ? 1 : kCPS;
    uint32_t af_buf[2][4];
    uint32_t sfa_buf[2];
    if constexpr (OptMainloop) {
      load_a_mt(sw, swsf, 0, 0, af_buf[0], sfa_buf[0]);
    }
#pragma unroll
    for (int c = 0; c < kCPS; ++c) {
      if constexpr (kHasK64Tail) {
        if (c >= c_end) break;
      }
      constexpr int kBPairs = kNT / 2;
      uint2 b_frag[kNT];
      uint32_t sfb[kNT];
      uint2 b_frag_1[kNT];
      uint32_t sfb_1[kNT];
#pragma unroll
      for (int bp = 0; bp < kBPairs; ++bp) {
        const int tb = T_warp + bp * 16;
        if constexpr (OptMainloop) {
          const int sx_off_bp = bp * 1024 + (b_lane_off ^ (c * 32));
          ldmatrix_x4(
              b_frag[2 * bp].x, b_frag[2 * bp].y, b_frag[2 * bp + 1].x, b_frag[2 * bp + 1].y,
              smem_u32(sx0 + sx_off_bp));
        } else {
          const int rb = tb + (lane & 15);
          const int pb = (2 * c + (lane >> 4)) ^ swz64(rb);
          ldmatrix_x4(
              b_frag[2 * bp].x, b_frag[2 * bp + 1].x, b_frag[2 * bp].y, b_frag[2 * bp + 1].y,
              smem_u32(sx0 + rb * kKS + pb * 16));
        }
        sfb[2 * bp] = *reinterpret_cast<const uint32_t*>(sxsf0 + (tb + g) * 8 + c * 4);
        sfb[2 * bp + 1] = *reinterpret_cast<const uint32_t*>(sxsf0 + (tb + 8 + g) * 8 + c * 4);
        if constexpr (TwoLimb) {
          if constexpr (OptMainloop) {
            const int sx_off_bp = bp * 1024 + (b_lane_off ^ (c * 32));
            ldmatrix_x4(
                b_frag_1[2 * bp].x, b_frag_1[2 * bp].y, b_frag_1[2 * bp + 1].x, b_frag_1[2 * bp + 1].y,
                smem_u32(sx1 + sx_off_bp));
          } else {
            const int rb = tb + (lane & 15);
            const int pb = (2 * c + (lane >> 4)) ^ swz64(rb);
            ldmatrix_x4(
                b_frag_1[2 * bp].x, b_frag_1[2 * bp + 1].x, b_frag_1[2 * bp].y, b_frag_1[2 * bp + 1].y,
                smem_u32(sx1 + rb * kKS + pb * 16));
          }
          sfb_1[2 * bp] = *reinterpret_cast<const uint32_t*>(sxsf1 + (tb + g) * 8 + c * 4);
          sfb_1[2 * bp + 1] = *reinterpret_cast<const uint32_t*>(sxsf1 + (tb + 8 + g) * 8 + c * 4);
        }
      }
      if constexpr ((kNT & 1) != 0) {
        const int tb = T_warp + (kBPairs * 2) * 8;
        if constexpr (OptMainloop) {
          const int sx_off_tail = kBPairs * 1024 + (b_lane_off ^ (c * 32));
          const uint32_t addr0 = (lane < 16) ? smem_u32(sx0 + sx_off_tail) : smem_u32(sx0);
          ldmatrix_x2(b_frag[kNT - 1].x, b_frag[kNT - 1].y, addr0);
          if constexpr (TwoLimb) {
            const uint32_t addr1 = (lane < 16) ? smem_u32(sx1 + sx_off_tail) : smem_u32(sx1);
            ldmatrix_x2(b_frag_1[kNT - 1].x, b_frag_1[kNT - 1].y, addr1);
          }
        } else {
          const int rb = tb + (lane & 7);
          const int pb = (2 * c + ((lane >> 3) & 1)) ^ swz64(rb);
          const uint32_t addr0 = (lane < 16) ? smem_u32(sx0 + rb * kKS + pb * 16) : smem_u32(sx0);
          ldmatrix_x2(b_frag[kNT - 1].x, b_frag[kNT - 1].y, addr0);
          if constexpr (TwoLimb) {
            const uint32_t addr1 = (lane < 16) ? smem_u32(sx1 + rb * kKS + pb * 16) : smem_u32(sx1);
            ldmatrix_x2(b_frag_1[kNT - 1].x, b_frag_1[kNT - 1].y, addr1);
          }
        }
        sfb[kNT - 1] = *reinterpret_cast<const uint32_t*>(sxsf0 + (tb + g) * 8 + c * 4);
        if constexpr (TwoLimb) {
          sfb_1[kNT - 1] = *reinterpret_cast<const uint32_t*>(sxsf1 + (tb + g) * 8 + c * 4);
        }
      }

      if constexpr (!OptMainloop) {
        load_a_mt(sw, swsf, 0, c, af_buf[0], sfa_buf[0]);
      }

#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int cur = mt & 1;
        const int nxt = cur ^ 1;
        if (mt + 1 < 4) {
          load_a_mt(sw, swsf, mt + 1, c, af_buf[nxt], sfa_buf[nxt]);
        } else if constexpr (OptMainloop) {
          if (c == 0 && (!kHasK64Tail || c_end > 1)) {
            load_a_mt(sw, swsf, 0, 1, af_buf[nxt], sfa_buf[nxt]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          mma_fp4_m16n8k64(acc[mt][nt], af_buf[cur], b_frag[nt].x, b_frag[nt].y, sfa_buf[cur], sfb[nt]);
          if constexpr (TwoLimb) {
            mma_fp4_m16n8k64(acc[mt][nt], af_buf[cur], b_frag_1[nt].x, b_frag_1[nt].y, sfa_buf[cur], sfb_1[nt]);
          }
        }
      }
    }
  }
  cp_wait<0>();
}

// ============================================================================
// Kernel 3: Fused GEMM1 + SwiGLU + NVFP4 Requantization (1L or 2L)
// ============================================================================

template <int H, int I, int BM, int Stages, bool TwoLimb, int MinBlocks, bool UsePDL, bool OptMainloop, bool SwappedGrid>
__global__ void __launch_bounds__(kThreads, MinBlocks) gemm1_swiglu_quant_kernel(PrefillParams p) {
  const int u = SwappedGrid ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
  const int sub = SwappedGrid ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;
  const int tig = lane & 3;

  pdl_wait<UsePDL>();

  const int n_m_tiles = *p.num_m_tiles;
  if (u >= n_m_tiles) {
    pdl_trigger<UsePDL>();
    return;
  }

  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_tok[BM];
  __shared__ float s_inv_gs[BM];

  const int desc = p.tile_desc[u];
  const int e = desc & 0xffff;
  const int tg = desc >> 16;
  const int cnt_e = p.counts[e];
  const int m0 = p.offsets[e] + tg * BM;
  const int mcount = min(BM, cnt_e - tg * BM);

  if (tid < BM) {
    const int tok = p.slot_tok[m0 + min(tid, mcount - 1)];
    s_tok[tid] = tok;
    s_inv_gs[tid] = p.x_inv_gs[tok];
  }
  __syncthreads();

  constexpr int kNT = BM / 32;
  constexpr int kMPerWarp = BM / 4;
  constexpr int kAsfStride = ((I / 16) + 7) & ~7;
  float acc[4][kNT][4];
  const uint8_t* wbase = p.w13 + static_cast<size_t>(e) * (2 * I) * (H / 2);
  const uint8_t* wsfbase = p.w13_sf + static_cast<size_t>(e) * (2 * I) * (H / 16);
  const uint64_t w_l2_policy =
      (p.evict_single_tile && cnt_e <= BM) ? l2_evict_first_policy() : 0ull;

  mma_mainloop<H, BM, Stages, TwoLimb, true, OptMainloop, false>(
      acc, smem, wbase, wsfbase, sub * kSeg, I + sub * kSeg, p.xq0, p.xsf0, p.xq1, p.xsf1, s_tok, m0, mcount, true, w_l2_policy);

  const float w13_s2 = p.g1_alpha[e] * p.gs1[e * p.gs1_stride];
  const float gs2 = p.gs2[e * p.gs2_stride] * p.a2_headroom;
  const float inv_gs2 = rcp_approx(gs2);
  const float gs2_div6 = gs2 * (1.0f / 6.0f);

  if constexpr (OptMainloop) {
    // Zero-SMEM, zero-barrier register-direct epilogue:
    //   - Trigger GEMM2 (or K3.5) NOW so its CTAs ramp, load metadata, and pre-issue
    //     stage-0 w2/w2_sf cp.async directly into SMEM while our SwiGLU+NVFP4 epilogue runs!
    //   - Pack 4 E2M1x2 bytes via 2x shfl_xor + 3x __byte_perm and write uint4 directly to aq0
    //     and uint16_t directly to asf0 (eliminating both __syncthreads() & 8-way STS.U8 bank conflicts).
    pdl_trigger<UsePDL>();

    if (__all_sync(0xffffffffu, wm * kMPerWarp < mcount)) {
      uint8_t* aq0_col = p.aq0 + sub * 32 + wn * 16;
      uint8_t* asf0_col = p.asf0 + sub * 4 + wn * 2;
      uint8_t* aq1_col = TwoLimb ? (p.aq1 + sub * 32 + wn * 16) : nullptr;
      uint8_t* asf1_col = TwoLimb ? (p.asf1 + sub * 4 + wn * 2) : nullptr;

#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const int tok0 = wm * kMPerWarp + nt * 8 + 2 * tig + 0;
        const int tok1 = tok0 + 1;
        const float alpha_t0 = s_inv_gs[tok0] * w13_s2;
        const float alpha_t1 = s_inv_gs[tok1] * w13_s2;

        uint32_t q0_t0_lo[2], q0_t0_hi[2], q0_t1_lo[2], q0_t1_hi[2];
        uint8_t sf0_t0_b[2], sf0_t1_b[2];
        uint32_t q1_t0_lo[2], q1_t0_hi[2], q1_t1_lo[2], q1_t1_hi[2];
        uint8_t sf1_t0_b[2], sf1_t1_b[2];

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          auto silu_mul = [](float gate, float up) -> float {
            return (gate * rcp_approx(1.0f + __expf(-gate))) * up;
          };

          const float a_t0_lo = silu_mul(alpha_t0 * acc[mt + 2][nt][0], alpha_t0 * acc[mt][nt][0]);
          const float a_t1_lo = silu_mul(alpha_t1 * acc[mt + 2][nt][1], alpha_t1 * acc[mt][nt][1]);
          const float a_t0_hi = silu_mul(alpha_t0 * acc[mt + 2][nt][2], alpha_t0 * acc[mt][nt][2]);
          const float a_t1_hi = silu_mul(alpha_t1 * acc[mt + 2][nt][3], alpha_t1 * acc[mt][nt][3]);

          float amax0_t0 = fmaxf(fabsf(a_t0_lo), fabsf(a_t0_hi));
          float amax0_t1 = fmaxf(fabsf(a_t1_lo), fabsf(a_t1_hi));
#pragma unroll
          for (int mask = 4; mask <= 16; mask <<= 1) {
            amax0_t0 = fmaxf(amax0_t0, __shfl_xor_sync(0xffffffffu, amax0_t0, mask));
            amax0_t1 = fmaxf(amax0_t1, __shfl_xor_sync(0xffffffffu, amax0_t1, mask));
          }

          float dq0_t0, dq0_t1;
          cvt_f32x2_to_e4m3x2_dequant(
              amax0_t0 * gs2_div6, amax0_t1 * gs2_div6, sf0_t0_b[mt], sf0_t1_b[mt], dq0_t0, dq0_t1);
          const float step0_t0 = dq0_t0 * inv_gs2;
          const float step0_t1 = dq0_t1 * inv_gs2;
          const float is0_t0 = (step0_t0 > 0.0f) ? rcp_approx(step0_t0) : 0.0f;
          const float is0_t1 = (step0_t1 > 0.0f) ? rcp_approx(step0_t1) : 0.0f;

          const float s0_t0_lo = a_t0_lo * is0_t0;
          const float s0_t0_hi = a_t0_hi * is0_t0;
          const float s0_t1_lo = a_t1_lo * is0_t1;
          const float s0_t1_hi = a_t1_hi * is0_t1;

          const float peer0_t0_lo = __shfl_xor_sync(0xffffffffu, s0_t0_lo, 4);
          const float peer0_t0_hi = __shfl_xor_sync(0xffffffffu, s0_t0_hi, 4);
          const float peer0_t1_lo = __shfl_xor_sync(0xffffffffu, s0_t1_lo, 4);
          const float peer0_t1_hi = __shfl_xor_sync(0xffffffffu, s0_t1_hi, 4);

          const uint8_t b0_t0_lo = cvt_f32x2_to_e2m1x2(s0_t0_lo, peer0_t0_lo);
          const uint8_t b0_t0_hi = cvt_f32x2_to_e2m1x2(s0_t0_hi, peer0_t0_hi);
          const uint8_t b0_t1_lo = cvt_f32x2_to_e2m1x2(s0_t1_lo, peer0_t1_lo);
          const uint8_t b0_t1_hi = cvt_f32x2_to_e2m1x2(s0_t1_hi, peer0_t1_hi);

          const uint32_t u_t0 = static_cast<uint32_t>(b0_t0_lo) | (static_cast<uint32_t>(b0_t0_hi) << 8);
          const uint32_t u_t1 = static_cast<uint32_t>(b0_t1_lo) | (static_cast<uint32_t>(b0_t1_hi) << 8);
          const uint32_t u_t0_p1 = __shfl_xor_sync(0xffffffffu, u_t0, 8);
          const uint32_t u_t1_p1 = __shfl_xor_sync(0xffffffffu, u_t1, 8);
          const uint32_t pk_t0 = __byte_perm(u_t0, u_t0_p1, 0x5140u);
          const uint32_t pk_t1 = __byte_perm(u_t1, u_t1_p1, 0x5140u);
          const uint32_t pk_t0_p2 = __shfl_xor_sync(0xffffffffu, pk_t0, 16);
          const uint32_t pk_t1_p2 = __shfl_xor_sync(0xffffffffu, pk_t1, 16);
          q0_t0_lo[mt] = __byte_perm(pk_t0, pk_t0_p2, 0x5410u);
          q0_t0_hi[mt] = __byte_perm(pk_t0, pk_t0_p2, 0x7632u);
          q0_t1_lo[mt] = __byte_perm(pk_t1, pk_t1_p2, 0x5410u);
          q0_t1_hi[mt] = __byte_perm(pk_t1, pk_t1_p2, 0x7632u);

          if constexpr (TwoLimb) {
            const uint32_t p_u_t0 = __shfl_xor_sync(0xffffffffu, u_t0, 4);
            const uint32_t p_u_t1 = __shfl_xor_sync(0xffffffffu, u_t1, 4);
            const uint32_t pair_t0 = (g & 1) ? p_u_t0 : u_t0;
            const uint32_t pair_t1 = (g & 1) ? p_u_t1 : u_t1;

            const float2 dq_t0_lo = dequant_e2m1x2(static_cast<uint8_t>(pair_t0 & 0xFFu));
            const float2 dq_t0_hi = dequant_e2m1x2(static_cast<uint8_t>((pair_t0 >> 8) & 0xFFu));
            const float2 dq_t1_lo = dequant_e2m1x2(static_cast<uint8_t>(pair_t1 & 0xFFu));
            const float2 dq_t1_hi = dequant_e2m1x2(static_cast<uint8_t>((pair_t1 >> 8) & 0xFFu));

            const float r_t0_lo = a_t0_lo - ((g & 1) ? dq_t0_lo.y : dq_t0_lo.x) * step0_t0;
            const float r_t0_hi = a_t0_hi - ((g & 1) ? dq_t0_hi.y : dq_t0_hi.x) * step0_t0;
            const float r_t1_lo = a_t1_lo - ((g & 1) ? dq_t1_lo.y : dq_t1_lo.x) * step0_t1;
            const float r_t1_hi = a_t1_hi - ((g & 1) ? dq_t1_hi.y : dq_t1_hi.x) * step0_t1;

            float amax1_t0 = fmaxf(fabsf(r_t0_lo), fabsf(r_t0_hi));
            float amax1_t1 = fmaxf(fabsf(r_t1_lo), fabsf(r_t1_hi));
#pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
              amax1_t0 = fmaxf(amax1_t0, __shfl_xor_sync(0xffffffffu, amax1_t0, mask));
              amax1_t1 = fmaxf(amax1_t1, __shfl_xor_sync(0xffffffffu, amax1_t1, mask));
            }

            float dq1_t0, dq1_t1;
            cvt_f32x2_to_e4m3x2_dequant(
                amax1_t0 * gs2_div6, amax1_t1 * gs2_div6, sf1_t0_b[mt], sf1_t1_b[mt], dq1_t0, dq1_t1);
            const float step1_t0 = dq1_t0 * inv_gs2;
            const float step1_t1 = dq1_t1 * inv_gs2;
            const float is1_t0 = (step1_t0 > 0.0f) ? rcp_approx(step1_t0) : 0.0f;
            const float is1_t1 = (step1_t1 > 0.0f) ? rcp_approx(step1_t1) : 0.0f;

            const float s1_t0_lo = r_t0_lo * is1_t0;
            const float s1_t0_hi = r_t0_hi * is1_t0;
            const float s1_t1_lo = r_t1_lo * is1_t1;
            const float s1_t1_hi = r_t1_hi * is1_t1;

            const float peer1_t0_lo = __shfl_xor_sync(0xffffffffu, s1_t0_lo, 4);
            const float peer1_t0_hi = __shfl_xor_sync(0xffffffffu, s1_t0_hi, 4);
            const float peer1_t1_lo = __shfl_xor_sync(0xffffffffu, s1_t1_lo, 4);
            const float peer1_t1_hi = __shfl_xor_sync(0xffffffffu, s1_t1_hi, 4);

            const uint8_t b1_t0_lo = cvt_f32x2_to_e2m1x2(s1_t0_lo, peer1_t0_lo);
            const uint8_t b1_t0_hi = cvt_f32x2_to_e2m1x2(s1_t0_hi, peer1_t0_hi);
            const uint8_t b1_t1_lo = cvt_f32x2_to_e2m1x2(s1_t1_lo, peer1_t1_lo);
            const uint8_t b1_t1_hi = cvt_f32x2_to_e2m1x2(s1_t1_hi, peer1_t1_hi);

            const uint32_t u1_t0 = static_cast<uint32_t>(b1_t0_lo) | (static_cast<uint32_t>(b1_t0_hi) << 8);
            const uint32_t u1_t1 = static_cast<uint32_t>(b1_t1_lo) | (static_cast<uint32_t>(b1_t1_hi) << 8);
            const uint32_t u1_t0_p1 = __shfl_xor_sync(0xffffffffu, u1_t0, 8);
            const uint32_t u1_t1_p1 = __shfl_xor_sync(0xffffffffu, u1_t1, 8);
            const uint32_t pk1_t0 = __byte_perm(u1_t0, u1_t0_p1, 0x5140u);
            const uint32_t pk1_t1 = __byte_perm(u1_t1, u1_t1_p1, 0x5140u);
            const uint32_t pk1_t0_p2 = __shfl_xor_sync(0xffffffffu, pk1_t0, 16);
            const uint32_t pk1_t1_p2 = __shfl_xor_sync(0xffffffffu, pk1_t1, 16);
            q1_t0_lo[mt] = __byte_perm(pk1_t0, pk1_t0_p2, 0x5410u);
            q1_t0_hi[mt] = __byte_perm(pk1_t0, pk1_t0_p2, 0x7632u);
            q1_t1_lo[mt] = __byte_perm(pk1_t1, pk1_t1_p2, 0x5410u);
            q1_t1_hi[mt] = __byte_perm(pk1_t1, pk1_t1_p2, 0x7632u);
          }
        }

        if (g == 0) {
          if (tok0 < mcount) {
            const size_t dst0 = static_cast<size_t>(m0 + tok0);
            *reinterpret_cast<uint4*>(aq0_col + dst0 * (I / 2)) =
                make_uint4(q0_t0_lo[0], q0_t0_hi[0], q0_t0_lo[1], q0_t0_hi[1]);
            *reinterpret_cast<uint16_t*>(asf0_col + dst0 * kAsfStride) =
                static_cast<uint16_t>(sf0_t0_b[0]) | (static_cast<uint16_t>(sf0_t0_b[1]) << 8);
            if constexpr (TwoLimb) {
              *reinterpret_cast<uint4*>(aq1_col + dst0 * (I / 2)) =
                  make_uint4(q1_t0_lo[0], q1_t0_hi[0], q1_t0_lo[1], q1_t0_hi[1]);
              *reinterpret_cast<uint16_t*>(asf1_col + dst0 * kAsfStride) =
                  static_cast<uint16_t>(sf1_t0_b[0]) | (static_cast<uint16_t>(sf1_t0_b[1]) << 8);
            }
          }
          if (tok1 < mcount) {
            const size_t dst1 = static_cast<size_t>(m0 + tok1);
            *reinterpret_cast<uint4*>(aq0_col + dst1 * (I / 2)) =
                make_uint4(q0_t1_lo[0], q0_t1_hi[0], q0_t1_lo[1], q0_t1_hi[1]);
            *reinterpret_cast<uint16_t*>(asf0_col + dst1 * kAsfStride) =
                static_cast<uint16_t>(sf0_t1_b[0]) | (static_cast<uint16_t>(sf0_t1_b[1]) << 8);
            if constexpr (TwoLimb) {
              *reinterpret_cast<uint4*>(aq1_col + dst1 * (I / 2)) =
                  make_uint4(q1_t1_lo[0], q1_t1_hi[0], q1_t1_lo[1], q1_t1_hi[1]);
              *reinterpret_cast<uint16_t*>(asf1_col + dst1 * kAsfStride) =
                  static_cast<uint16_t>(sf1_t1_b[0]) | (static_cast<uint16_t>(sf1_t1_b[1]) << 8);
            }
          }
        }
      }
    }
    return;
  }

  __syncthreads();

  uint8_t* sq0 = smem;
  uint8_t* ssf0 = sq0 + BM * 32;
  uint8_t* sq1 = ssf0 + BM * 4;
  uint8_t* ssf1 = sq1 + BM * 32;

  {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      const int tok0 = wm * kMPerWarp + nt * 8 + 2 * tig + 0;
      const int tok1 = wm * kMPerWarp + nt * 8 + 2 * tig + 1;
      const float alpha_t0 = s_inv_gs[tok0] * w13_s2;
      const float alpha_t1 = s_inv_gs[tok1] * w13_s2;

#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int blk_in_tile = wn * 2 + mt;

        auto silu_mul = [](float gate, float up) -> float {
          return (gate * rcp_approx(1.0f + __expf(-gate))) * up;
        };

        const float a_t0_lo = silu_mul(alpha_t0 * acc[mt + 2][nt][0], alpha_t0 * acc[mt][nt][0]);
        const float a_t1_lo = silu_mul(alpha_t1 * acc[mt + 2][nt][1], alpha_t1 * acc[mt][nt][1]);
        const float a_t0_hi = silu_mul(alpha_t0 * acc[mt + 2][nt][2], alpha_t0 * acc[mt][nt][2]);
        const float a_t1_hi = silu_mul(alpha_t1 * acc[mt + 2][nt][3], alpha_t1 * acc[mt][nt][3]);

        float amax0_t0 = fmaxf(fabsf(a_t0_lo), fabsf(a_t0_hi));
        float amax0_t1 = fmaxf(fabsf(a_t1_lo), fabsf(a_t1_hi));
#pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
          amax0_t0 = fmaxf(amax0_t0, __shfl_xor_sync(0xffffffff, amax0_t0, mask));
          amax0_t1 = fmaxf(amax0_t1, __shfl_xor_sync(0xffffffff, amax0_t1, mask));
        }

        const float sf0_raw_t0 = gs2 * (amax0_t0 * rcp_approx(6.0f));
        const float sf0_raw_t1 = gs2 * (amax0_t1 * rcp_approx(6.0f));
        __nv_fp8_e4m3 sf0_t0(fminf(sf0_raw_t0, 448.0f));
        __nv_fp8_e4m3 sf0_t1(fminf(sf0_raw_t1, 448.0f));
        const float step0_t0 = static_cast<float>(sf0_t0) * inv_gs2;
        const float step0_t1 = static_cast<float>(sf0_t1) * inv_gs2;
        const float is0_t0 = (step0_t0 > 0.0f) ? rcp_approx(step0_t0) : 0.0f;
        const float is0_t1 = (step0_t1 > 0.0f) ? rcp_approx(step0_t1) : 0.0f;

        const float s0_t0_lo = a_t0_lo * is0_t0;
        const float s0_t0_hi = a_t0_hi * is0_t0;
        const float s0_t1_lo = a_t1_lo * is0_t1;
        const float s0_t1_hi = a_t1_hi * is0_t1;

        const float peer0_t0_lo = __shfl_xor_sync(0xffffffff, s0_t0_lo, 4);
        const float peer0_t0_hi = __shfl_xor_sync(0xffffffff, s0_t0_hi, 4);
        const float peer0_t1_lo = __shfl_xor_sync(0xffffffff, s0_t1_lo, 4);
        const float peer0_t1_hi = __shfl_xor_sync(0xffffffff, s0_t1_hi, 4);

        uint8_t b0_t0_lo = 0, b0_t0_hi = 0, b0_t1_lo = 0, b0_t1_hi = 0;
        if ((g & 1) == 0) {
          b0_t0_lo = cvt_f32x2_to_e2m1x2(s0_t0_lo, peer0_t0_lo);
          b0_t0_hi = cvt_f32x2_to_e2m1x2(s0_t0_hi, peer0_t0_hi);
          b0_t1_lo = cvt_f32x2_to_e2m1x2(s0_t1_lo, peer0_t1_lo);
          b0_t1_hi = cvt_f32x2_to_e2m1x2(s0_t1_hi, peer0_t1_hi);
          const int byte_off = blk_in_tile * 8 + (g >> 1);
          sq0[tok0 * 32 + byte_off] = b0_t0_lo;
          sq0[tok0 * 32 + byte_off + 4] = b0_t0_hi;
          sq0[tok1 * 32 + byte_off] = b0_t1_lo;
          sq0[tok1 * 32 + byte_off + 4] = b0_t1_hi;
          if (g == 0) {
            ssf0[tok0 * 4 + blk_in_tile] = sf0_t0.__x;
            ssf0[tok1 * 4 + blk_in_tile] = sf0_t1.__x;
          }
        }

        if constexpr (TwoLimb) {
          uint32_t p_t0_lo = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(b0_t0_lo), 4);
          uint32_t p_t0_hi = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(b0_t0_hi), 4);
          uint32_t p_t1_lo = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(b0_t1_lo), 4);
          uint32_t p_t1_hi = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(b0_t1_hi), 4);
          const uint8_t u_t0_lo = (g & 1) ? static_cast<uint8_t>(p_t0_lo) : b0_t0_lo;
          const uint8_t u_t0_hi = (g & 1) ? static_cast<uint8_t>(p_t0_hi) : b0_t0_hi;
          const uint8_t u_t1_lo = (g & 1) ? static_cast<uint8_t>(p_t1_lo) : b0_t1_lo;
          const uint8_t u_t1_hi = (g & 1) ? static_cast<uint8_t>(p_t1_hi) : b0_t1_hi;

          const float2 dq_t0_lo = dequant_e2m1x2(u_t0_lo);
          const float2 dq_t0_hi = dequant_e2m1x2(u_t0_hi);
          const float2 dq_t1_lo = dequant_e2m1x2(u_t1_lo);
          const float2 dq_t1_hi = dequant_e2m1x2(u_t1_hi);

          const float r_t0_lo = a_t0_lo - ((g & 1) ? dq_t0_lo.y : dq_t0_lo.x) * step0_t0;
          const float r_t0_hi = a_t0_hi - ((g & 1) ? dq_t0_hi.y : dq_t0_hi.x) * step0_t0;
          const float r_t1_lo = a_t1_lo - ((g & 1) ? dq_t1_lo.y : dq_t1_lo.x) * step0_t1;
          const float r_t1_hi = a_t1_hi - ((g & 1) ? dq_t1_hi.y : dq_t1_hi.x) * step0_t1;

          float amax1_t0 = fmaxf(fabsf(r_t0_lo), fabsf(r_t0_hi));
          float amax1_t1 = fmaxf(fabsf(r_t1_lo), fabsf(r_t1_hi));
#pragma unroll
          for (int mask = 4; mask <= 16; mask <<= 1) {
            amax1_t0 = fmaxf(amax1_t0, __shfl_xor_sync(0xffffffff, amax1_t0, mask));
            amax1_t1 = fmaxf(amax1_t1, __shfl_xor_sync(0xffffffff, amax1_t1, mask));
          }

          const float sf1_raw_t0 = gs2 * (amax1_t0 * rcp_approx(6.0f));
          const float sf1_raw_t1 = gs2 * (amax1_t1 * rcp_approx(6.0f));
          __nv_fp8_e4m3 sf1_t0(fminf(sf1_raw_t0, 448.0f));
          __nv_fp8_e4m3 sf1_t1(fminf(sf1_raw_t1, 448.0f));
          const float step1_t0 = static_cast<float>(sf1_t0) * inv_gs2;
          const float step1_t1 = static_cast<float>(sf1_t1) * inv_gs2;
          const float is1_t0 = (step1_t0 > 0.0f) ? rcp_approx(step1_t0) : 0.0f;
          const float is1_t1 = (step1_t1 > 0.0f) ? rcp_approx(step1_t1) : 0.0f;

          const float s1_t0_lo = r_t0_lo * is1_t0;
          const float s1_t0_hi = r_t0_hi * is1_t0;
          const float s1_t1_lo = r_t1_lo * is1_t1;
          const float s1_t1_hi = r_t1_hi * is1_t1;

          const float peer1_t0_lo = __shfl_xor_sync(0xffffffff, s1_t0_lo, 4);
          const float peer1_t0_hi = __shfl_xor_sync(0xffffffff, s1_t0_hi, 4);
          const float peer1_t1_lo = __shfl_xor_sync(0xffffffff, s1_t1_lo, 4);
          const float peer1_t1_hi = __shfl_xor_sync(0xffffffff, s1_t1_hi, 4);

          if ((g & 1) == 0) {
            const int byte_off = blk_in_tile * 8 + (g >> 1);
            sq1[tok0 * 32 + byte_off] = cvt_f32x2_to_e2m1x2(s1_t0_lo, peer1_t0_lo);
            sq1[tok0 * 32 + byte_off + 4] = cvt_f32x2_to_e2m1x2(s1_t0_hi, peer1_t0_hi);
            sq1[tok1 * 32 + byte_off] = cvt_f32x2_to_e2m1x2(s1_t1_lo, peer1_t1_lo);
            sq1[tok1 * 32 + byte_off + 4] = cvt_f32x2_to_e2m1x2(s1_t1_hi, peer1_t1_hi);
            if (g == 0) {
              ssf1[tok0 * 4 + blk_in_tile] = sf1_t0.__x;
              ssf1[tok1 * 4 + blk_in_tile] = sf1_t1.__x;
            }
          }
        }
      }
    }
  }
  __syncthreads();

  pdl_trigger<UsePDL>();

  if (tid < BM * 2) {
    const int row = tid >> 1;
    const int half = tid & 1;
    if (row < mcount) {
      const size_t dst_slot = static_cast<size_t>(m0 + row);
      *reinterpret_cast<uint4*>(p.aq0 + dst_slot * (I / 2) + sub * 32 + half * 16) =
          *reinterpret_cast<const uint4*>(sq0 + row * 32 + half * 16);
      if constexpr (TwoLimb) {
        *reinterpret_cast<uint4*>(p.aq1 + dst_slot * (I / 2) + sub * 32 + half * 16) =
            *reinterpret_cast<const uint4*>(sq1 + row * 32 + half * 16);
      }
      if (half == 0) {
        *reinterpret_cast<uint32_t*>(p.asf0 + dst_slot * kAsfStride + sub * 4) =
            *reinterpret_cast<const uint32_t*>(ssf0 + row * 4);
        if constexpr (TwoLimb) {
          *reinterpret_cast<uint32_t*>(p.asf1 + dst_slot * kAsfStride + sub * 4) =
              *reinterpret_cast<const uint32_t*>(ssf1 + row * 4);
        }
      }
    }
  }
}

// ============================================================================
// Kernel 3.5 (SharedGateMode != 0): Initialize `out = bf16(shared_g * shared_out)`
// Runs after K3 + cudaStreamWaitEvent(shared_event) and right before K4 so that
// shared_expert (on current_stream) overlaps 100% with K1+K2+K3 (on alt_stream),
// while keeping total out writes = 1x (K1 skips zeroing out) and shared_out reads = 1x.
// ============================================================================

template <int H, bool UsePDL>
__global__ void __launch_bounds__(64) zen_init_shared_gated_out_kernel(PrefillParams p) {
  static_assert(H % 512 == 0, "H must be a multiple of 512");
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kIters = H / 512;  // 4 for H=2048, 5 for H=2560

  // shared_g[t] was written by K1 (retired strictly before K3); use L2-coherent
  // ld.global.cg so pre-wait execution never reads a stale L1 line from a prior layer.
  const float shared_g = ld_global_cg_f32(p.shared_g + t);
  const __nv_bfloat16* shared_row = p.shared_out + static_cast<size_t>(t) * H;
  __nv_bfloat16* out_row = p.out + static_cast<size_t>(t) * H;

#pragma unroll
  for (int iter = 0; iter < kIters; ++iter) {
    const int col = iter * 512 + tid * 8;
    const uint4 sraw = ld_global_nc_u4_l2_256(shared_row + col);
    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&sraw);
    __nv_bfloat162 out2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 sf = __bfloat1622float2(sh2[i]);
      out2[i] = __floats2bfloat162_rn(sf.x * shared_g, sf.y * shared_g);
    }
    if (iter == kIters - 1) {
      // Ensure K3 (gemm1_swiglu_quant) has fully retired before waking K4, so K4's
      // pdl_wait guarantees both K3 (aq0/asf0) and this kernel (out) are globally visible.
      pdl_wait<UsePDL>();
      pdl_trigger<UsePDL>();
    }
    *reinterpret_cast<uint4*>(out_row + col) = *reinterpret_cast<const uint4*>(out2);
  }
}

// ============================================================================
// Kernel 4: Fused GEMM2 + Vectorized red.global.add.noftz.bf16x2 Scatter-Reduce
// ============================================================================

template <int H, bool OptMainloop>
constexpr int kGemm2SubIters() {
  if constexpr (!OptMainloop) return 1;
  if constexpr (H >= 2560 && ((H / kBN) % 4 == 0)) return 4;
  if constexpr ((H / kBN) % 2 == 0) return 2;
  return 1;
}

template <bool OptMainloop, int BM>
struct Gemm2MetaSmem {
  int s_slot[BM];
  int s_tok[BM];
  float s_scale[BM];
  __device__ __forceinline__ int* s_slot_ptr() { return s_slot; }
};

template <int BM>
struct Gemm2MetaSmem<true, BM> {
  int s_tok[BM];
  float s_scale[BM];
  __device__ __forceinline__ int* s_slot_ptr() { return nullptr; }
};

template <int H, int I, int BM, int Stages, bool TwoLimb, int MinBlocks, bool UsePDL, bool OptMainloop, bool SwappedGrid>
__global__ void __launch_bounds__(kThreads, MinBlocks) gemm2_reduce_kernel(PrefillParams p) {
  const int u = SwappedGrid ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
  const int sub = SwappedGrid ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);

  // K2 (prologue_scan_and_scatter) retired strictly before K3 passed pdl_wait() and triggered K4.
  // Use L1-bypassing ld.global.cg (L2-coherent) when UsePDL is active so pre-wait metadata reads
  // never observe stale L1 lines across repeated layers in a CUDA Graph, while pre-issuing stage-0 w2 cp.async.
  const int n_m_tiles = (OptMainloop && UsePDL) ? ld_global_cg_i32(p.num_m_tiles) : *p.num_m_tiles;
  if (u >= n_m_tiles) {
    pdl_trigger<UsePDL>();
    return;
  }

  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Gemm2MetaSmem<OptMainloop, BM> g2_meta;
  int* const s_tok = g2_meta.s_tok;
  float* const s_scale = g2_meta.s_scale;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;
  const int tig = lane & 3;

  const int desc = (OptMainloop && UsePDL) ? ld_global_cg_i32(p.tile_desc + u) : p.tile_desc[u];
  const int e = desc & 0xffff;
  const int tg = desc >> 16;
  const int off_e = (OptMainloop && UsePDL) ? ld_global_cg_i32(p.offsets + e) : p.offsets[e];
  const int cnt_e = (OptMainloop && UsePDL) ? ld_global_cg_i32(p.counts + e) : p.counts[e];
  const int m0 = off_e + tg * BM;
  const int mcount = min(BM, cnt_e - tg * BM);

  // w2_s2[e] = g2_alpha[e] * gs2[e]; aq quantized with gs2_eff = gs2[e] * a2_headroom,
  // so effective dequant factor = w2_s2[e] / gs2_eff = g2_alpha[e] / a2_headroom.
  const float alpha2 = p.g2_alpha[e] * rcp_approx(p.a2_headroom);

  if (tid < BM) {
    const int slot = m0 + min(tid, mcount - 1);
    if constexpr (!OptMainloop) {
      g2_meta.s_slot[tid] = slot;
    }
    s_tok[tid] = (OptMainloop && UsePDL) ? ld_global_cg_i32(p.slot_tok + slot) : p.slot_tok[slot];
    const float sw = (OptMainloop && UsePDL) ? ld_global_cg_f32(p.slot_weight + slot) : p.slot_weight[slot];
    s_scale[tid] = alpha2 * sw;
  }

  constexpr int kNT = BM / 32;
  constexpr int kMPerWarp = BM / 4;
  constexpr bool kPreloadW0 = OptMainloop && UsePDL;
  float acc[4][kNT][4];
  const uint8_t* wbase = p.w2 + static_cast<size_t>(e) * H * (I / 2);
  const uint8_t* wsfbase = p.w2_sf + static_cast<size_t>(e) * H * (I / 16);
  const uint64_t w_l2_policy =
      (p.evict_single_tile && cnt_e <= BM) ? l2_evict_first_policy() : 0ull;

  if constexpr (!kPreloadW0) {
    pdl_wait<UsePDL>();
  }

  if constexpr (!OptMainloop) {
    __syncthreads();
  }

  constexpr int kG2SubIters = kGemm2SubIters<H, OptMainloop>();
  for (int si = 0; si < kG2SubIters; ++si) {
    const int cur_sub = (kG2SubIters > 1) ? (sub * kG2SubIters + si) : sub;
    if (si > 0) __syncthreads();

    mma_mainloop<I, BM, Stages, TwoLimb, false, OptMainloop, kPreloadW0>(
        acc,
        smem,
        wbase,
        wsfbase,
        cur_sub * kBN,
        cur_sub * kBN + kSeg,
        p.aq0,
        p.asf0,
        p.aq1,
        p.asf1,
        g2_meta.s_slot_ptr(),
        m0,
        mcount,
        si == 0,
        w_l2_policy);

    __syncthreads();

    constexpr int kOutLd = kBN + 8;
    __nv_bfloat16* sm_out = reinterpret_cast<__nv_bfloat16*>(smem);

    if constexpr (OptMainloop) {
      if (__all_sync(0xffffffffu, wm * kMPerWarp < mcount)) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          const int tok0 = wm * kMPerWarp + nt * 8 + 2 * tig + 0;
          const int tok1 = tok0 + 1;
          const float sc0 = s_scale[tok0];
          const float sc1 = s_scale[tok1];
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            const float v0 = acc[mt][nt][0] * sc0;
            const float v1 = acc[mt][nt][1] * sc1;
            const float v2 = acc[mt][nt][2] * sc0;
            const float v3 = acc[mt][nt][3] * sc1;
            const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
            const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
            const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
            const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
            if ((g & 1) == 0) {
              const int col0 = wn * 64 + mt * 16 + g;
              const int col1 = col0 + 8;
              *reinterpret_cast<__nv_bfloat162*>(sm_out + tok0 * kOutLd + col0) = __floats2bfloat162_rn(v0, p0);
              *reinterpret_cast<__nv_bfloat162*>(sm_out + tok1 * kOutLd + col0) = __floats2bfloat162_rn(v1, p1);
              *reinterpret_cast<__nv_bfloat162*>(sm_out + tok0 * kOutLd + col1) = __floats2bfloat162_rn(v2, p2);
              *reinterpret_cast<__nv_bfloat162*>(sm_out + tok1 * kOutLd + col1) = __floats2bfloat162_rn(v3, p3);
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          const int tok0 = wm * kMPerWarp + nt * 8 + 2 * tig + 0;
          const int tok1 = wm * kMPerWarp + nt * 8 + 2 * tig + 1;
          const float sc0 = s_scale[tok0];
          const float sc1 = s_scale[tok1];
          const int col0 = wn * 64 + mt * 16 + g;
          const int col1 = col0 + 8;
          sm_out[tok0 * kOutLd + col0] = __float2bfloat16_rn(acc[mt][nt][0] * sc0);
          sm_out[tok1 * kOutLd + col0] = __float2bfloat16_rn(acc[mt][nt][1] * sc1);
          sm_out[tok0 * kOutLd + col1] = __float2bfloat16_rn(acc[mt][nt][2] * sc0);
          sm_out[tok1 * kOutLd + col1] = __float2bfloat16_rn(acc[mt][nt][3] * sc1);
        }
      }
    }
    __syncthreads();

    if (si == kG2SubIters - 1) {
      // Trigger downstream consumer (e.g. _fused_gate_sigmoid_mul_add_kernel) while scatter-reduce drains.
      pdl_trigger<UsePDL>();
    }

    const int col_base = cur_sub * kBN;
    if constexpr (OptMainloop) {
      for (int row = warp; row < mcount; row += 8) {
        const int tok = s_tok[row];
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(tok) * H + col_base) + lane * 2;
        const uint2 v = reinterpret_cast<const uint2*>(sm_out + row * kOutLd)[lane];
        red_global_add_v2_bf16x2(dst, v);
      }
    } else {
      for (int row = warp; row < mcount; row += 8) {
        const int tok = s_tok[row];
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(tok) * H + col_base);
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(sm_out + row * kOutLd);
        red_global_add_bf16x2(dst + lane, src[lane]);
        red_global_add_bf16x2(dst + 32 + lane, src[32 + lane]);
      }
    }
  }
}

template <bool UsePDL, typename KernelFn, typename... Args>
inline void launch_zen_kernel(
    cudaStream_t stream, dim3 grid, dim3 block, size_t smem_bytes, KernelFn fn, Args... args) {
  if constexpr (UsePDL) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
  } else {
    fn<<<grid, block, smem_bytes, stream>>>(args...);
  }
}

template <int H, int I, int BM, int Stages, bool TwoLimb, int MinBlocks, bool UsePDL, bool OptMainloop, bool SwappedGrid>
void init_variant_smem() {
  constexpr int bytes = StageLayout<BM, Stages, TwoLimb>::kSmemBytes;
  auto cfg = [](auto kernel) {
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
  };
  cfg(gemm1_swiglu_quant_kernel<H, I, BM, Stages, TwoLimb, MinBlocks, UsePDL, OptMainloop, SwappedGrid>);
  cfg(gemm2_reduce_kernel<H, I, BM, Stages, TwoLimb, MinBlocks, UsePDL, OptMainloop, SwappedGrid>);
}

template <int H, int I, bool EnableLegacy>
void init_shape_smem() {
  // Optimized variants (SwappedGrid + PDL + selective L2::evict_first)
  init_variant_smem<H, I, 64, 3, false, 2, true, true, true>();   // variant 0 (BM64,  Stages=3, 42.0 KiB)
  init_variant_smem<H, I, 128, 2, false, 2, true, true, true>();  // variant 1 (BM128, Stages=2, 38.0 KiB)
  init_variant_smem<H, I, 64, 2, true, 2, true, true, true>();    // variant 2 (2L)
  init_variant_smem<H, I, 96, 3, false, 2, true, true, true>();   // variant 3 (BM96,  Stages=3, 49.0 KiB)
  init_variant_smem<H, I, 96, 2, false, 2, true, true, true>();   // variant 4 (BM96,  Stages=2, 33.25 KiB)
  if constexpr (EnableLegacy) {
    init_variant_smem<H, I, 128, 3, false, 1, true, true, true>();  // variant 5 (BM128, Stages=3, 1 CTA/SM, 56.0 KiB)
    // Legacy v0.29.0 baselines (no-PDL, OldGrid) for A/B regression checks
    init_variant_smem<H, I, 64, 3, false, 2, false, false, false>();   // variant 10
    init_variant_smem<H, I, 128, 2, false, 2, false, false, false>();  // variant 11
  }
}

template <int H, int I, int BM, int Stages, bool TwoLimb, int MinBlocks, bool UsePDL, bool OptMainloop, bool SwappedGrid>
void launch_prefill_impl(
    const torch::Tensor& x,
    const torch::Tensor& w13,
    const torch::Tensor& w13_sf,
    const torch::Tensor& g1_alpha,
    const torch::Tensor& gs1,
    const torch::Tensor& w2,
    const torch::Tensor& w2_sf,
    const torch::Tensor& g2_alpha,
    const torch::Tensor& gs2,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    torch::Tensor& ws_u8,
    torch::Tensor& ws_i32,
    torch::Tensor& ws_f32,
    torch::Tensor& out,
    const __nv_bfloat16* shared_out_ptr,
    const __nv_bfloat16* shared_gate_w_bf16_ptr,
    const float* shared_gate_w_f32_ptr,
    float* shared_g_out_ptr,
    int shared_gate_mode,
    int64_t shared_event_handle) {
  const int T = static_cast<int>(x.size(0));
  const int E = static_cast<int>(w13.size(0));
  const int TopK = static_cast<int>(topk_ids.size(1));
  const int64_t TR = static_cast<int64_t>(T) * TopK;
  const int max_m_tiles = E + static_cast<int>((TR + BM - 1) / BM);
  auto align256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t(255); };
  constexpr int kAsfStride = ((I / 16) + 7) & ~7;

  const int64_t need_u8 = (TwoLimb ? 2 : 1) * (
      align256(static_cast<int64_t>(T) * (H / 2)) +
      align256(static_cast<int64_t>(T) * (H / 16)) +
      align256(TR * (I / 2)) +
      align256(TR * kAsfStride));
  const int64_t need_i32 = static_cast<int64_t>(kRouteChunks + 2) * E + TR + max_m_tiles + 1;
  const int64_t need_f32 = TR + 2 * static_cast<int64_t>(T);

  TORCH_CHECK(ws_u8.numel() >= need_u8, "ws_u8 too small: ", ws_u8.numel(), " < ", need_u8);
  TORCH_CHECK(ws_i32.numel() >= need_i32, "ws_i32 too small: ", ws_i32.numel(), " < ", need_i32);
  TORCH_CHECK(ws_f32.numel() >= need_f32, "ws_f32 too small: ", ws_f32.numel(), " < ", need_f32);
  TORCH_CHECK(gs1.numel() == 1 || gs1.numel() == E, "gs1 must have numel 1 or E");
  TORCH_CHECK(gs2.numel() == 1 || gs2.numel() == E, "gs2 must have numel 1 or E");

  PrefillParams p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.topk_ids = topk_ids.data_ptr<int32_t>();
  p.topk_weights = topk_weights.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>();
  p.w13_sf = w13_sf.data_ptr<uint8_t>();
  p.g1_alpha = g1_alpha.data_ptr<float>();
  p.gs1 = gs1.data_ptr<float>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.w2_sf = w2_sf.data_ptr<uint8_t>();
  p.g2_alpha = g2_alpha.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.shared_out = shared_out_ptr;
  p.shared_gate_w_bf16 = shared_gate_w_bf16_ptr;
  p.shared_gate_w_f32 = shared_gate_w_f32_ptr;
  p.T = T;
  p.E = E;
  p.TopK = TopK;
  {
    const uint32_t topk_u = static_cast<uint32_t>(TopK);
    uint32_t log2_k = 0u;
    for (uint32_t v = topk_u; v > 1u; v >>= 1u) ++log2_k;
    if ((topk_u & (topk_u - 1u)) == 0u) {
      p.topk_mul = 0u;
      p.topk_shift = log2_k;
    } else {
      // Exact unsigned division for all 0 <= n < 2^31 and non-power-of-2 d in [3..31]:
      // floor(n / d) == __umulhi(n, ceil(2^(32 + floor(log2(d))) / d)) >> floor(log2(d)).
      p.topk_mul = static_cast<uint32_t>(((uint64_t{1} << (32u + log2_k)) + topk_u - 1u) / topk_u);
      p.topk_shift = log2_k;
    }
  }
  p.max_m_tiles = max_m_tiles;
  p.gs1_stride = (gs1.numel() == 1) ? 0 : 1;
  p.gs2_stride = (gs2.numel() == 1) ? 0 : 1;
  p.a2_headroom = 0.125f;
  {
    const char* ev = std::getenv("QUASAR_ZEN_MOE_L2_EVICT");
    p.evict_single_tile =
        (ev == nullptr || ev[0] == '\0' || (ev[0] != '0' && ev[0] != 'f' && ev[0] != 'F' && ev[0] != 'n' && ev[0] != 'N'));
  }

  uint8_t* u8 = ws_u8.data_ptr<uint8_t>();
  int64_t off_u8 = 0;
  p.xq0 = u8 + off_u8;  off_u8 += align256(static_cast<int64_t>(T) * (H / 2));
  p.xsf0 = u8 + off_u8; off_u8 += align256(static_cast<int64_t>(T) * (H / 16));
  p.aq0 = u8 + off_u8;  off_u8 += align256(TR * (I / 2));
  p.asf0 = u8 + off_u8; off_u8 += align256(TR * kAsfStride);
  if constexpr (TwoLimb) {
    p.xq1 = u8 + off_u8;  off_u8 += align256(static_cast<int64_t>(T) * (H / 2));
    p.xsf1 = u8 + off_u8; off_u8 += align256(static_cast<int64_t>(T) * (H / 16));
    p.aq1 = u8 + off_u8;  off_u8 += align256(TR * (I / 2));
    p.asf1 = u8 + off_u8; off_u8 += align256(TR * kAsfStride);
  }

  int32_t* i32 = ws_i32.data_ptr<int32_t>();
  int64_t off_i32 = 0;
  p.part_cnt = i32 + off_i32;    off_i32 += kRouteChunks * E;
  p.counts = i32 + off_i32;      off_i32 += E;
  p.offsets = i32 + off_i32;     off_i32 += E;
  p.slot_tok = i32 + off_i32;    off_i32 += TR;
  p.tile_desc = i32 + off_i32;   off_i32 += max_m_tiles;
  p.num_m_tiles = i32 + off_i32; off_i32 += 1;

  float* f32 = ws_f32.data_ptr<float>();
  p.slot_weight = f32;
  p.x_inv_gs = f32 + TR;
  p.shared_g = (shared_g_out_ptr != nullptr) ? shared_g_out_ptr : (f32 + TR + T);

  // Cold-L2 RTX PRO 6000 A/B:
  //   shared_gate_mode in {3, 4} (v0.34.0 Wave 2A deferred downstream):
  //     Zero pre-K1 wait on shared_event AND zero K3.5 between K3 and K4 for ALL H;
  //     K1 zeroes out + writes shared_g[t] into shared_g_out, keeping K1->K2->K3->K4 100% PDL-chained.
  //   shared_gate_mode in {1, 2} (v0.33.0 in-ZenMoE fallback):
  //     H <= 2048 (Qwen4-35B): deferred K3.5 shared_out overlap wins -1.22 ms/40L at T=4096.
  //     H >= 2560 (Qwen3.8 / H=3072 / H=4096): wait before K1 + fuse shared_out into K1.
  constexpr bool DeferSharedOut = (H <= 2048);
  const bool in_kernel_shared = (shared_gate_mode == 1 || shared_gate_mode == 2);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if constexpr (!DeferSharedOut) {
    if (in_kernel_shared && shared_event_handle != 0) {
      C10_CUDA_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(shared_event_handle), 0));
    }
  }
  const uint32_t p1_blocks = static_cast<uint32_t>(kRouteChunks + (T + 7) / 8);
  const size_t k1_smem = static_cast<size_t>(E) * sizeof(int);
  constexpr uint32_t smem_bytes = static_cast<uint32_t>(StageLayout<BM, Stages, TwoLimb>::kSmemBytes);

  constexpr int kG2GridN = (H / kBN) / kGemm2SubIters<H, OptMainloop>();
  const dim3 g1_grid = SwappedGrid ? dim3(I / kSeg, max_m_tiles) : dim3(max_m_tiles, I / kSeg);
  const dim3 g2_grid = SwappedGrid ? dim3(kG2GridN, max_m_tiles) : dim3(max_m_tiles, kG2GridN);

  if (shared_gate_mode == 1) {
    launch_zen_kernel<UsePDL>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, TwoLimb, UsePDL, OptMainloop, 1>, p);
  } else if (shared_gate_mode == 2) {
    launch_zen_kernel<UsePDL>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, TwoLimb, UsePDL, OptMainloop, 2>, p);
  } else if (shared_gate_mode == 3) {
    launch_zen_kernel<UsePDL>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, TwoLimb, UsePDL, OptMainloop, 3>, p);
  } else if (shared_gate_mode == 4) {
    launch_zen_kernel<UsePDL>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, TwoLimb, UsePDL, OptMainloop, 4>, p);
  } else {
    launch_zen_kernel<UsePDL>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, TwoLimb, UsePDL, OptMainloop, 0>, p);
  }
  if (E <= 256) {
    launch_zen_kernel<UsePDL>(
        stream, dim3(kRouteChunks), dim3(256), 0,
        prologue_scan_and_scatter_kernel<256, BM, UsePDL>, p);
  } else if (E <= 512) {
    launch_zen_kernel<UsePDL>(
        stream, dim3(kRouteChunks), dim3(256), 0,
        prologue_scan_and_scatter_kernel<512, BM, UsePDL>, p);
  } else {
    launch_zen_kernel<UsePDL>(
        stream, dim3(kRouteChunks), dim3(256), 0,
        prologue_scan_and_scatter_kernel<1024, BM, UsePDL>, p);
  }
  launch_zen_kernel<UsePDL>(
      stream, g1_grid, dim3(kThreads), smem_bytes,
      gemm1_swiglu_quant_kernel<H, I, BM, Stages, TwoLimb, MinBlocks, UsePDL, OptMainloop, SwappedGrid>, p);
  if constexpr (DeferSharedOut) {
    if (in_kernel_shared) {
      // Wait for shared_expert (on current_stream) only right before K4: by the time K1+K2+K3
      // finish (~600-800 us), shared_expert (~120 us) has already completed -> zero dual-stream stall.
      if (shared_event_handle != 0) {
        C10_CUDA_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(shared_event_handle), 0));
      }
      if (T > 0) {
        launch_zen_kernel<UsePDL>(
            stream, dim3(static_cast<uint32_t>(T)), dim3(64), 0,
            zen_init_shared_gated_out_kernel<H, UsePDL>, p);
      }
    }
  }
  launch_zen_kernel<UsePDL>(
      stream, g2_grid, dim3(kThreads), smem_bytes,
      gemm2_reduce_kernel<H, I, BM, Stages, TwoLimb, MinBlocks, UsePDL, OptMainloop, SwappedGrid>, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int H, int I>
void launch_prefill_hybrid_impl(
    const torch::Tensor& x,
    const torch::Tensor& w13,
    const torch::Tensor& w13_sf,
    const torch::Tensor& g1_alpha,
    const torch::Tensor& gs1,
    const torch::Tensor& w2,
    const torch::Tensor& w2_sf,
    const torch::Tensor& g2_alpha,
    const torch::Tensor& gs2,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    torch::Tensor& ws_u8,
    torch::Tensor& ws_i32,
    torch::Tensor& ws_f32,
    torch::Tensor& out,
    const __nv_bfloat16* shared_out_ptr,
    const __nv_bfloat16* shared_gate_w_bf16_ptr,
    const float* shared_gate_w_f32_ptr,
    float* shared_g_out_ptr,
    int shared_gate_mode,
    int64_t shared_event_handle) {
  const int T = static_cast<int>(x.size(0));
  const int E = static_cast<int>(w13.size(0));
  const int TopK = static_cast<int>(topk_ids.size(1));
  const int64_t TR = static_cast<int64_t>(T) * TopK;
  const int max_hot_tiles = std::max(1, std::min(E, static_cast<int>(TR / 65)) + static_cast<int>(TR / 128));
  const int max_cold_tiles = std::max(1, std::min(E, static_cast<int>(TR)));
  auto align256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t(255); };
  constexpr int kAsfStride = ((I / 16) + 7) & ~7;

  const int64_t need_u8 =
      align256(static_cast<int64_t>(T) * (H / 2)) +
      align256(static_cast<int64_t>(T) * (H / 16)) +
      align256(TR * (I / 2)) +
      align256(TR * kAsfStride);
  const int64_t need_i32 =
      static_cast<int64_t>(kRouteChunks + 2) * E + TR + max_hot_tiles + max_cold_tiles + 2;
  const int64_t need_f32 = TR + 2 * static_cast<int64_t>(T);

  TORCH_CHECK(ws_u8.numel() >= need_u8, "ws_u8 too small: ", ws_u8.numel(), " < ", need_u8);
  TORCH_CHECK(ws_i32.numel() >= need_i32, "ws_i32 too small: ", ws_i32.numel(), " < ", need_i32);
  TORCH_CHECK(ws_f32.numel() >= need_f32, "ws_f32 too small: ", ws_f32.numel(), " < ", need_f32);
  TORCH_CHECK(gs1.numel() == 1 || gs1.numel() == E, "gs1 must have numel 1 or E");
  TORCH_CHECK(gs2.numel() == 1 || gs2.numel() == E, "gs2 must have numel 1 or E");

  PrefillParams p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.topk_ids = topk_ids.data_ptr<int32_t>();
  p.topk_weights = topk_weights.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>();
  p.w13_sf = w13_sf.data_ptr<uint8_t>();
  p.g1_alpha = g1_alpha.data_ptr<float>();
  p.gs1 = gs1.data_ptr<float>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.w2_sf = w2_sf.data_ptr<uint8_t>();
  p.g2_alpha = g2_alpha.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.shared_out = shared_out_ptr;
  p.shared_gate_w_bf16 = shared_gate_w_bf16_ptr;
  p.shared_gate_w_f32 = shared_gate_w_f32_ptr;
  p.T = T;
  p.E = E;
  p.TopK = TopK;
  {
    const uint32_t topk_u = static_cast<uint32_t>(TopK);
    uint32_t log2_k = 0u;
    for (uint32_t v = topk_u; v > 1u; v >>= 1u) ++log2_k;
    if ((topk_u & (topk_u - 1u)) == 0u) {
      p.topk_mul = 0u;
      p.topk_shift = log2_k;
    } else {
      p.topk_mul = static_cast<uint32_t>(((uint64_t{1} << (32u + log2_k)) + topk_u - 1u) / topk_u);
      p.topk_shift = log2_k;
    }
  }
  p.max_m_tiles = max_hot_tiles;
  p.gs1_stride = (gs1.numel() == 1) ? 0 : 1;
  p.gs2_stride = (gs2.numel() == 1) ? 0 : 1;
  p.a2_headroom = 0.125f;
  {
    const char* ev = std::getenv("QUASAR_ZEN_MOE_L2_EVICT");
    p.evict_single_tile =
        (ev == nullptr || ev[0] == '\0' || (ev[0] != '0' && ev[0] != 'f' && ev[0] != 'F' && ev[0] != 'n' && ev[0] != 'N'));
  }

  uint8_t* u8 = ws_u8.data_ptr<uint8_t>();
  int64_t off_u8 = 0;
  p.xq0 = u8 + off_u8;  off_u8 += align256(static_cast<int64_t>(T) * (H / 2));
  p.xsf0 = u8 + off_u8; off_u8 += align256(static_cast<int64_t>(T) * (H / 16));
  p.aq0 = u8 + off_u8;  off_u8 += align256(TR * (I / 2));
  p.asf0 = u8 + off_u8; off_u8 += align256(TR * kAsfStride);

  int32_t* i32 = ws_i32.data_ptr<int32_t>();
  int64_t off_i32 = 0;
  p.part_cnt = i32 + off_i32;       off_i32 += kRouteChunks * E;
  p.counts = i32 + off_i32;         off_i32 += E;
  p.offsets = i32 + off_i32;        off_i32 += E;
  p.slot_tok = i32 + off_i32;       off_i32 += TR;
  p.tile_desc = i32 + off_i32;      off_i32 += max_hot_tiles;
  p.tile_desc_cold = i32 + off_i32; off_i32 += max_cold_tiles;
  p.num_m_tiles = i32 + off_i32;    off_i32 += 1;
  p.num_cold_tiles = i32 + off_i32; off_i32 += 1;

  float* f32 = ws_f32.data_ptr<float>();
  p.slot_weight = f32;
  p.x_inv_gs = f32 + TR;
  p.shared_g = (shared_g_out_ptr != nullptr) ? shared_g_out_ptr : (f32 + TR + T);

  PrefillParams p_cold = p;
  p_cold.tile_desc = p.tile_desc_cold;
  p_cold.num_m_tiles = p.num_cold_tiles;
  p_cold.max_m_tiles = max_cold_tiles;

  constexpr bool DeferSharedOut = (H <= 2048);
  const bool in_kernel_shared = (shared_gate_mode == 1 || shared_gate_mode == 2);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if constexpr (!DeferSharedOut) {
    if (in_kernel_shared && shared_event_handle != 0) {
      C10_CUDA_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(shared_event_handle), 0));
    }
  }

  const uint32_t p1_blocks = static_cast<uint32_t>(kRouteChunks + (T + 7) / 8);
  const size_t k1_smem = static_cast<size_t>(E) * sizeof(int);
  constexpr uint32_t smem_128 = static_cast<uint32_t>(StageLayout<128, 2, false>::kSmemBytes);
  constexpr uint32_t smem_64 = static_cast<uint32_t>(StageLayout<64, 3, false>::kSmemBytes);
  constexpr int kG2GridN = (H / kBN) / kGemm2SubIters<H, true>();

  if (shared_gate_mode == 1) {
    launch_zen_kernel<true>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, false, true, true, 1>, p);
  } else if (shared_gate_mode == 2) {
    launch_zen_kernel<true>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, false, true, true, 2>, p);
  } else if (shared_gate_mode == 3) {
    launch_zen_kernel<true>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, false, true, true, 3>, p);
  } else if (shared_gate_mode == 4) {
    launch_zen_kernel<true>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, false, true, true, 4>, p);
  } else {
    launch_zen_kernel<true>(
        stream, dim3(p1_blocks), dim3(256), k1_smem,
        prologue_hist_and_quant_kernel<H, false, true, true, 0>, p);
  }

  if (E <= 256) {
    launch_zen_kernel<true>(
        stream, dim3(kRouteChunks), dim3(256), 0,
        prologue_scan_and_scatter_hybrid_kernel<256, true>, p);
  } else if (E <= 512) {
    launch_zen_kernel<true>(
        stream, dim3(kRouteChunks), dim3(256), 0,
        prologue_scan_and_scatter_hybrid_kernel<512, true>, p);
  } else {
    launch_zen_kernel<true>(
        stream, dim3(kRouteChunks), dim3(256), 0,
        prologue_scan_and_scatter_hybrid_kernel<1024, true>, p);
  }

  const bool has_possible_hot = (TR >= 65);
  if (has_possible_hot) {
    launch_zen_kernel<true>(
        stream, dim3(I / kSeg, max_hot_tiles), dim3(kThreads), smem_128,
        gemm1_swiglu_quant_kernel<H, I, 128, 2, false, 2, true, true, true>, p);
  }
  launch_zen_kernel<true>(
      stream, dim3(I / kSeg, max_cold_tiles), dim3(kThreads), smem_64,
      gemm1_swiglu_quant_kernel<H, I, 64, 3, false, 2, true, true, true>, p_cold);

  if constexpr (DeferSharedOut) {
    if (in_kernel_shared) {
      if (shared_event_handle != 0) {
        C10_CUDA_CHECK(cudaStreamWaitEvent(stream, reinterpret_cast<cudaEvent_t>(shared_event_handle), 0));
      }
      if (T > 0) {
        launch_zen_kernel<true>(
            stream, dim3(static_cast<uint32_t>(T)), dim3(64), 0,
            zen_init_shared_gated_out_kernel<H, true>, p);
      }
    }
  }

  if (has_possible_hot) {
    launch_zen_kernel<true>(
        stream, dim3(kG2GridN, max_hot_tiles), dim3(kThreads), smem_128,
        gemm2_reduce_kernel<H, I, 128, 2, false, 2, true, true, true>, p);
  }
  launch_zen_kernel<true>(
      stream, dim3(kG2GridN, max_cold_tiles), dim3(kThreads), smem_64,
      gemm2_reduce_kernel<H, I, 64, 3, false, 2, true, true, true>, p_cold);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int H, int I, bool EnableLegacy>
void dispatch_variant(
    const torch::Tensor& x,
    const torch::Tensor& w13,
    const torch::Tensor& w13_sf,
    const torch::Tensor& g1_alpha,
    const torch::Tensor& gs1,
    const torch::Tensor& w2,
    const torch::Tensor& w2_sf,
    const torch::Tensor& g2_alpha,
    const torch::Tensor& gs2,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    torch::Tensor& ws_u8,
    torch::Tensor& ws_i32,
    torch::Tensor& ws_f32,
    torch::Tensor& out,
    int64_t variant,
    const __nv_bfloat16* shared_out_ptr,
    const __nv_bfloat16* shared_gate_w_bf16_ptr,
    const float* shared_gate_w_f32_ptr,
    float* shared_g_out_ptr,
    int shared_gate_mode,
    int64_t shared_event_handle) {
  if (variant == 0) {
    launch_prefill_impl<H, I, 64, 3, false, 2, true, true, true>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (variant == 1) {
    launch_prefill_impl<H, I, 128, 2, false, 2, true, true, true>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (variant == 2) {
    launch_prefill_impl<H, I, 64, 2, true, 2, true, true, true>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (variant == 3) {
    launch_prefill_impl<H, I, 96, 3, false, 2, true, true, true>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (variant == 4) {
    launch_prefill_impl<H, I, 96, 2, false, 2, true, true, true>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (variant == 6) {
    launch_prefill_hybrid_impl<H, I>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if constexpr (EnableLegacy) {
    if (variant == 5) {
      launch_prefill_impl<H, I, 128, 3, false, 1, true, true, true>(
          x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
          shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
    } else if (variant == 10) {
      launch_prefill_impl<H, I, 64, 3, false, 2, false, false, false>(
          x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
          shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
    } else if (variant == 11) {
      launch_prefill_impl<H, I, 128, 2, false, 2, false, false, false>(
          x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out,
          shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
    } else {
      TORCH_CHECK(false, "Unknown ZenMoE prefill variant: ", variant);
    }
  } else {
    TORCH_CHECK(false, "Unknown ZenMoE prefill variant ", variant, " for (H=", H, ", I=", I, ")");
  }
}

}  // namespace zen_prefill_sm120


namespace {

struct ZenPrefillWorkspace {
  int device = -1;
  bool smem_inited = false;
  at::Tensor ws_u8;
  at::Tensor ws_i32;
  at::Tensor ws_f32;
};

ZenPrefillWorkspace& zen_ws() {
  static ZenPrefillWorkspace ws;
  return ws;
}

inline int64_t zen_align256(int64_t n) { return (n + 255) & ~int64_t(255); }

inline bool zen_hybrid_bm_enabled() {
  const char* env = std::getenv("QUASAR_ZEN_HYBRID_BM");
  if (env == nullptr || env[0] == '\0') return true;
  return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

inline int64_t zen_need_i32(int64_t T, int64_t E, int64_t TopK) {
  const int64_t TR = T * TopK;
  const int64_t single_tiles = E + (TR + 63) / 64;
  const int64_t hot_tiles = std::max<int64_t>(1, std::min<int64_t>(E, TR / 65) + TR / 128);
  const int64_t cold_tiles = std::max<int64_t>(1, std::min<int64_t>(E, TR));
  const int64_t max_tiles = std::max<int64_t>(single_tiles, hot_tiles + cold_tiles);
  return static_cast<int64_t>(zen_prefill_sm120::kRouteChunks + 2) * E + TR + max_tiles + 2;
}

void ensure_zen_workspace(
    const at::Tensor& like,
    int64_t max_t,
    int64_t E,
    int64_t TopK,
    int64_t H,
    int64_t I,
    bool two_limb) {
  auto& ws = zen_ws();
  const int dev = like.get_device();
  const c10::cuda::CUDAGuard guard(like.device());

  if (!ws.smem_inited || ws.device != dev) {
    zen_prefill_sm120::init_shape_smem<2048, 512, true>();
    zen_prefill_sm120::init_shape_smem<2048, 256, false>();
    zen_prefill_sm120::init_shape_smem<2560, 640, true>();
    zen_prefill_sm120::init_shape_smem<2560, 320, false>();
    zen_prefill_sm120::init_shape_smem<3072, 640, false>();
    zen_prefill_sm120::init_shape_smem<3072, 768, false>();
    zen_prefill_sm120::init_shape_smem<3072, 1024, false>();
    zen_prefill_sm120::init_shape_smem<3072, 384, false>();
    zen_prefill_sm120::init_shape_smem<3072, 512, false>();
    zen_prefill_sm120::init_shape_smem<4096, 640, false>();
    zen_prefill_sm120::init_shape_smem<4096, 768, false>();
    zen_prefill_sm120::init_shape_smem<4096, 1024, false>();
    ws.smem_inited = true;
  }

  const int64_t TR = max_t * TopK;
  const int64_t asf_stride = ((I / 16) + 7) & ~int64_t(7);
  const int64_t need_u8 = (two_limb ? 2 : 1) * (
      zen_align256(max_t * (H / 2)) +
      zen_align256(max_t * (H / 16)) +
      zen_align256(TR * (I / 2)) +
      zen_align256(TR * asf_stride));
  const int64_t need_i32 = zen_need_i32(max_t, E, TopK);
  const int64_t need_f32 = TR + 2 * max_t;

  const bool reset = (ws.device != dev);
  if (reset || !ws.ws_u8.defined() || ws.ws_u8.numel() < need_u8) {
    ws.ws_u8 = at::empty({need_u8}, like.options().dtype(at::kByte));
  }
  if (reset || !ws.ws_i32.defined() || ws.ws_i32.numel() < need_i32) {
    ws.ws_i32 = at::empty({need_i32}, like.options().dtype(at::kInt));
  }
  if (reset || !ws.ws_f32.defined() || ws.ws_f32.numel() < need_f32) {
    ws.ws_f32 = at::empty({need_f32}, like.options().dtype(at::kFloat));
  }
  ws.device = dev;
}

}  // namespace

bool nvfp4_moe_zen_prealloc(
    const at::Tensor& like,
    int64_t max_t,
    int64_t max_e,
    int64_t max_topk,
    int64_t max_h,
    int64_t max_i,
    bool two_limb) {
  ensure_zen_workspace(like, max_t, max_e, max_topk, max_h, max_i, two_limb);
  return true;
}

at::Tensor nvfp4_moe_zen_prefill(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_w,
    const at::Tensor& w13,
    const at::Tensor& w13_sf,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gs,
    const at::Tensor& w2,
    const at::Tensor& w2_sf,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gs,
    int64_t variant,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& shared_gate_w,
    int64_t shared_event_handle,
    const c10::optional<at::Tensor>& shared_g_out) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == at::kBFloat16, "x must be contiguous bf16");
  TORCH_CHECK(topk_ids.is_contiguous() && topk_ids.scalar_type() == at::kInt, "topk_ids must be contiguous int32");
  TORCH_CHECK(topk_w.is_contiguous() && topk_w.scalar_type() == at::kFloat, "topk_w must be contiguous float32");

  const int64_t T = x.size(0);
  const int64_t E = w13.size(0);
  const int64_t H = x.size(1);
  const int64_t I = w2.size(2) * 2;
  const int64_t TopK = topk_ids.size(1);

  TORCH_CHECK(
      E >= 1 && E <= zen_prefill_sm120::kMaxE,
      "ZenMoE prefill requires 1 <= E <= ", zen_prefill_sm120::kMaxE, ", got E=", E);
  TORCH_CHECK(
      TopK >= 1 && TopK <= zen_prefill_sm120::kMaxTopK,
      "ZenMoE prefill requires 1 <= TopK <= ", zen_prefill_sm120::kMaxTopK, ", got TopK=", TopK);
  TORCH_CHECK(
      w13.is_contiguous() && w13_sf.is_contiguous() && w2.is_contiguous() && w2_sf.is_contiguous(),
      "ZenMoE weights and block scales must be contiguous");
  TORCH_CHECK(
      w13.dim() == 3 && w13.size(1) == 2 * I && w13.size(2) == H / 2 &&
      w2.dim() == 3 && w2.size(0) == E && w2.size(1) == H &&
      topk_ids.size(0) == T && topk_w.size(0) == T && topk_w.size(1) == TopK &&
      g1_alpha.numel() == E && g2_alpha.numel() == E,
      "ZenMoE tensor shape mismatch for (T=", T, ", E=", E, ", TopK=", TopK, ", H=", H, ", I=", I, ")");

  if (T == 0) {
    return at::empty_like(x);
  }

  const __nv_bfloat16* shared_out_ptr = nullptr;
  const __nv_bfloat16* shared_gate_w_bf16_ptr = nullptr;
  const float* shared_gate_w_f32_ptr = nullptr;
  float* shared_g_out_ptr = nullptr;
  int shared_gate_mode = 0;
  if (shared_g_out.has_value()) {
    TORCH_CHECK(
        shared_gate_w.has_value() && !shared_out.has_value(),
        "shared_g_out requires shared_gate_w and must omit shared_out");
    const auto& sgo = shared_g_out.value();
    const auto& sgw = shared_gate_w.value();
    TORCH_CHECK(
        sgo.scalar_type() == at::kFloat && sgo.is_contiguous() && sgo.dim() == 1 &&
        sgo.size(0) == T && sgo.device() == x.device(),
        "shared_g_out must be contiguous FP32 [T] on x.device");
    TORCH_CHECK(
        (sgw.scalar_type() == at::kBFloat16 || sgw.scalar_type() == at::kFloat) &&
        sgw.is_contiguous() && sgw.numel() == H && sgw.device() == x.device(),
        "shared_gate_w must be contiguous BF16 or FP32 [H] on x.device");
    shared_g_out_ptr = sgo.data_ptr<float>();
    if (sgw.scalar_type() == at::kBFloat16) {
      shared_gate_w_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(sgw.data_ptr());
      shared_gate_mode = 3;
    } else {
      shared_gate_w_f32_ptr = sgw.data_ptr<float>();
      shared_gate_mode = 4;
    }
    shared_event_handle = 0;
  } else {
    TORCH_CHECK(
        shared_out.has_value() == shared_gate_w.has_value(),
        "shared_out and shared_gate_w must both be provided or both omitted");
    if (shared_out.has_value() && shared_gate_w.has_value()) {
      const auto& so = shared_out.value();
      const auto& sgw = shared_gate_w.value();
      TORCH_CHECK(
          so.scalar_type() == at::kBFloat16 && so.is_contiguous() && so.dim() == 2 &&
          so.size(0) == T && so.size(1) == H && so.device() == x.device(),
          "shared_out must be contiguous BF16 [T, H] on x.device");
      TORCH_CHECK(
          (sgw.scalar_type() == at::kBFloat16 || sgw.scalar_type() == at::kFloat) &&
          sgw.is_contiguous() && sgw.numel() == H && sgw.device() == x.device(),
          "shared_gate_w must be contiguous BF16 or FP32 [H] on x.device");
      shared_out_ptr = reinterpret_cast<const __nv_bfloat16*>(so.data_ptr());
      if (sgw.scalar_type() == at::kBFloat16) {
        shared_gate_w_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(sgw.data_ptr());
        shared_gate_mode = 1;
      } else {
        shared_gate_w_f32_ptr = sgw.data_ptr<float>();
        shared_gate_mode = 2;
      }
    }
  }

  int64_t eff_variant = variant;
  if (eff_variant < 0) {
    const char* env_var = std::getenv("QUASAR_ZEN_MOE_PREFILL_VARIANT");
    if (env_var == nullptr || env_var[0] == '\0') {
      env_var = std::getenv("QUASAR_ZEN_PREFILL_VARIANT");
    }
    if (env_var != nullptr && env_var[0] != '\0' && std::strcmp(env_var, "auto") != 0) {
      char* endp = nullptr;
      const long parsed = std::strtol(env_var, &endp, 10);
      if (endp != env_var && *endp == '\0' && parsed >= 0) {
        eff_variant = static_cast<int64_t>(parsed);
      }
    }
  }
  if (eff_variant < 0) {
    // Auto tile-size selection by mean tokens/expert (TR / E):
    //   - Hybrid Dual-BM (variant 6, QUASAR_ZEN_HYBRID_BM=1): on E >= 512 with
    //     24 <= avg <= 160 (e.g. Venus 128K M=4096 avg=80), hot experts (>64 tok)
    //     run on BM=128 Stages=2 (eliminating double GDDR7 weight reads on 65..128
    //     tok experts) while cold experts (<=64 tok) run on BM=64 Stages=3 (full
    //     4/4 warp utilization + 2-deep cp.async pipeline + 100% L2::evict_first).
    //   - Fallback when QUASAR_ZEN_HYBRID_BM=0: E >= 512 && avg <= 96 -> variant 0
    //     (BM=64 S3), otherwise variant 1 (BM=128 S2, Qwen4 128K peak 0.416 ms).
    if (zen_hybrid_bm_enabled() && E >= 512 && T * TopK >= E * 24 && T * TopK <= E * 160) {
      eff_variant = 6;
    } else {
      eff_variant = (E >= 512 && T * TopK <= E * 96) ? 0 : 1;
    }
  }
  const bool two_limb = (eff_variant == 2);

  // Ensure workspace covers T (no-op when already preallocated before CUDA graph capture).
  auto& ws = zen_ws();
  const int64_t TR = T * TopK;
  const int64_t asf_stride = ((I / 16) + 7) & ~int64_t(7);
  const int64_t need_u8 = (two_limb ? 2 : 1) * (
      zen_align256(T * (H / 2)) +
      zen_align256(T * (H / 16)) +
      zen_align256(TR * (I / 2)) +
      zen_align256(TR * asf_stride));
  const int64_t need_i32 = zen_need_i32(T, E, TopK);
  const int64_t need_f32 = TR + 2 * T;
  if (!ws.smem_inited || ws.device != x.get_device() ||
      !ws.ws_u8.defined() || ws.ws_u8.numel() < need_u8 ||
      !ws.ws_i32.defined() || ws.ws_i32.numel() < need_i32 ||
      !ws.ws_f32.defined() || ws.ws_f32.numel() < need_f32) {
    ensure_zen_workspace(x, std::max<int64_t>(T, 4096), E, TopK, H, I, two_limb);
  }

  at::Tensor out = at::empty_like(x);
  if (H == 2048 && I == 512) {
    zen_prefill_sm120::dispatch_variant<2048, 512, true>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 2048 && I == 256) {
    zen_prefill_sm120::dispatch_variant<2048, 256, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 2560 && I == 640) {
    zen_prefill_sm120::dispatch_variant<2560, 640, true>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 2560 && I == 320) {
    zen_prefill_sm120::dispatch_variant<2560, 320, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 3072 && I == 640) {
    zen_prefill_sm120::dispatch_variant<3072, 640, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 3072 && I == 768) {
    zen_prefill_sm120::dispatch_variant<3072, 768, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 3072 && I == 1024) {
    zen_prefill_sm120::dispatch_variant<3072, 1024, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 3072 && I == 384) {
    zen_prefill_sm120::dispatch_variant<3072, 384, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 3072 && I == 512) {
    zen_prefill_sm120::dispatch_variant<3072, 512, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 4096 && I == 640) {
    zen_prefill_sm120::dispatch_variant<4096, 640, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 4096 && I == 768) {
    zen_prefill_sm120::dispatch_variant<4096, 768, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else if (H == 4096 && I == 1024) {
    zen_prefill_sm120::dispatch_variant<4096, 1024, false>(
        x, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, topk_ids, topk_w,
        ws.ws_u8, ws.ws_i32, ws.ws_f32, out, eff_variant,
        shared_out_ptr, shared_gate_w_bf16_ptr, shared_gate_w_f32_ptr, shared_g_out_ptr, shared_gate_mode, shared_event_handle);
  } else {
    TORCH_CHECK(
        false,
        "Unsupported ZenMoE prefill shape (E=", E, ", TopK=", TopK, ", H=", H, ", I=", I, ")");
  }
  return out;
}
