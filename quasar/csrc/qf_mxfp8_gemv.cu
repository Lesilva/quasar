// SPDX-License-Identifier: Apache-2.0
// Quasar: SM120/SM121 AOT CUDA PDL MXFP8 GEMV / Low-M & Mid-M GEMM (M = 1..64).
//
// Computes:
//   out[m, n] = bf16(bias[n] + sum_{g=0}^{K/32-1} ue8m0(w_scale[n, g]) *
//                    sum_{j=0}^{31} x[m, 32*g + j] * fp8_e4m3(w[n, 32*g + j]))
//
// Directly consumes canonical row-major MXFP8 weights `[N, K]` (float8_e4m3fn) and
// canonical row-major UE8M0 block-32 scales `[N, K/32]` (uint8 / float8_e8m0fnu)
// with ZERO extra weight VRAM and ZERO separate activation quantization launch:
//   - M = 1..16 (narrow/exact W8A16): FMA / BF16-TC / Wide-N FP16-TC without activation quant.
//   - M = 5..64 (wide-N / mid-M): SM120 native hardware MXFP8 `mxf8f6f4` Tensor Core
//     (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`)
//     with inline CTA-shared block-32 BF16 -> MXFP8 activation quantization, 32B `v8.b32`
//     streaming weight loads, XOR-swizzled bank-conflict-free `ldmatrix.x4`, and fused
//     `clamped_relu2` epilogue.
//
// Key SM120/SM121 optimizations:
//   1. Exact OCP MXFP8 E8M0 decoding safe under --use_fast_math (FTZ):
//        u in [1..254] -> exact 2^(u - 127) via __uint_as_float(u << 23)
//        u == 0        -> exact 2^-127 via (dot * 0.5f) * 2^-126 (never flushed by FTZ)
//        u == 255      -> canonical NaN (0x7fc00000)
//   2. Zero-SMEM, zero-barrier warp-per-row MXFP8 PDL FMA kernel (`mxfp8_gemv_fma_kernel`)
//      for M == 1 and skinny/long-K M = 2..4:
//        - 1 lane owns 1 full 32-element MXFP8 block (32B u32x8 weight = 1024B/warp coalesced,
//          1B UE8M0 scale = 32B/warp coalesced, 0 cross-lane scale sharing, 1 scale FMA per 32 MACs).
//        - Unpacks each 8-element FP8 group ONCE via 1-op `cvt.rn.f16x2.e4m3x2` and reuses
//          the unpacked weights across all `m = 0..M_CAP-1` rows of `x` (16B `uint4` coalesced
//          L1-cached loads, 0 SMEM, 0 `__syncthreads()`, ~44..60 regs, 0 spills).
//        - Ring-pipelined across `ROWS_PER_WARP in {1, 2, 4}` (only 1 `w_cur` + 1 `w_nxt` live).
//   3. SM120/SM121 PDL Tensor-Core W8A16 MXFP8 GEMM kernels:
//      a) BF16 TC (`mxfp8_gemv_tc_kernel`) for skinny/short-K low-M shapes (N <= 1024 or K < 2048).
//      b) Wide-N FP16 TC (`mxfp8_gemv_wide_tc_kernel`) for N > 1024, K >= 2048, M = 2..16:
//         - Uses native `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (4x fewer weight
//           unpack ALU ops via direct `cvt.rn.f16x2.e4m3x2`) with exact block-32 power-of-2
//           BF16->FP16 activation normalization in SMEM (0 extra ops on common path, 100% exact
//           across full BF16 dynamic range [1e-38, 3.38e38] via templated `<ANY_SCALED>` path).
//         - 2-stage 128B full cache-line `cp.async.cg.shared.global` weight pipeline into
//           XOR-swizzled bank-conflict-free SMEM (`TILE_N in {64, 96, 128}`, `WARPS_K == 1`
//           for zero CTA reduction, 4x-8x X L2 reuse), `uint32_t` 4-block scale loads,
//           tail-1 PDL trigger, and per-warp private SMEM `STG.128`/`STG.64` coalesced epilogue.
//   4. Programmatic Dependent Launch (PDL) + deterministic, CUDA-graph-safe split-K
//      (`SK in {1, 2, 3, 4, 5, 6, 7, 8}`) via persistent grow-only FP32 workspace + vectorized
//      `float4` PDL-chained 2D reduction kernel (zero atomics, automatic SK=1 fallback if
//      stream capture runs before warmup/prealloc), plus persistent pre-quantized L2-hot
//      activation workspace (`xq`, `xsf`) for 2-launch `mxf8f6f4` TC GEMM.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <tuple>

namespace mxfp8_gemv {

using bf16 = __nv_bfloat16;

constexpr int kMaxRows = 64;
constexpr int kSmCountHint = 188;  // RTX PRO 6000 Blackwell (SM120)

inline bool env_flag_enabled(char const* name, bool default_val) {
    char const* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

inline bool l2_stream_enabled() {
    return env_flag_enabled("QUASAR_MXFP8_L2_STREAM", true);
}

inline bool dsmem_enabled() {
    return env_flag_enabled("QUASAR_MXFP8_DSMEM", false);
}

inline bool latent_dsmem_enabled() {
    return env_flag_enabled("QUASAR_MXFP8_LATENT_DSMEM", true);
}

inline int single_wave_cta_limit(int threads_per_cta) {
    int const ctas_per_sm = (threads_per_cta <= 160) ? 4 : ((threads_per_cta <= 320) ? 2 : 1);
    return kSmCountHint * ctas_per_sm;
}

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 zero_u32x8() {
    u32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = 0u;
    return r;
}

__device__ __forceinline__ uint4 zero_uint4() {
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint2 zero_uint2() {
    return make_uint2(0u, 0u);
}

__device__ __forceinline__ void pdl_wait(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) asm volatile("griddepcontrol.wait;" ::: "memory");
#else
    (void) enable;
#endif
}

__device__ __forceinline__ void pdl_trigger(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
    (void) enable;
#endif
}

#if CUDA_VERSION >= 12090
#define QF_MXFP8_LOAD32(QUAL, r, ptr)                                                      \
    asm volatile("ld.global" QUAL ".v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"       \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#else
#define QF_MXFP8_LOAD32(QUAL, r, ptr)                                                      \
    asm volatile("ld.global" QUAL ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                    \
                 "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];"                     \
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),                \
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])                 \
                 : "l"(ptr)                                                                \
                 : "memory")
#endif

__device__ __forceinline__ u32x8 load_u32x8_now(void const* ptr) {
    u32x8 r;
    QF_MXFP8_LOAD32(".L1::no_allocate.L2::256B", r, ptr);
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8_nc(void const* ptr) {
    u32x8 r;
    QF_MXFP8_LOAD32(".nc.L1::no_allocate.L2::256B", r, ptr);
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8(void const* ptr) {
    u32x8 r;
    QF_MXFP8_LOAD32("", r, ptr);
    return r;
}

#undef QF_MXFP8_LOAD32

// SM120 256-bit streaming weight loads with L2::evict_first so streaming weights
// do not evict L2-hot activations and block scales (toggleable via QUASAR_MXFP8_L2_STREAM).
__device__ __forceinline__ u32x8 load_u32x8_evict_now(void const* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDA_VERSION >= 12090
    asm volatile("ld.global.L2::evict_first.v8.b32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr)
                 : "memory");
#else
    r = load_u32x8_now(ptr);
#endif
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8_evict_nc(void const* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDA_VERSION >= 12090
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr)
                 : "memory");
#else
    r = load_u32x8_nc(ptr);
#endif
    return r;
}

__device__ __forceinline__ u32x8 load_u32x8_w_now(void const* ptr, bool l2_stream) {
    return l2_stream ? load_u32x8_evict_now(ptr) : load_u32x8_now(ptr);
}

__device__ __forceinline__ u32x8 load_u32x8_w_nc(void const* ptr, bool l2_stream) {
    return l2_stream ? load_u32x8_evict_nc(ptr) : load_u32x8_nc(ptr);
}

// SM90+/SM120 Distributed Shared Memory (DSMEM) cluster synchronization & 128-bit loads.
__device__ __forceinline__ uint32_t cluster_ctarank() {
    uint32_t rank = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
#endif
    return rank;
}

__device__ __forceinline__ void cluster_arrive() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cluster_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float4 ld_dsm_v4_f32(uint32_t smem_addr, uint32_t peer_rank) {
    float4 res = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n\t"
        ".reg .u32 raddr;\n\t"
        "mapa.shared::cluster.u32 raddr, %4, %5;\n\t"
        "ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [raddr];\n\t"
        "}\n"
        : "=f"(res.x), "=f"(res.y), "=f"(res.z), "=f"(res.w)
        : "r"(smem_addr), "r"(peer_rank)
        : "memory");
#else
    (void)smem_addr;
    (void)peer_rank;
#endif
    return res;
}

__device__ __forceinline__ uint4 load_u32x4(void const* ptr) {
    uint4 r;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ uint2 load_u32x2_now(void const* ptr) {
    uint2 r;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ uint2 load_u32x2_nc(void const* ptr) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ uint8_t load_u8_now(uint8_t const* ptr) {
    uint32_t r;
    asm volatile("ld.global.L2::256B.u8 %0, [%1];"
                 : "=r"(r)
                 : "l"(ptr)
                 : "memory");
    return static_cast<uint8_t>(r);
}

__device__ __forceinline__ uint8_t load_u8_nc(uint8_t const* ptr) {
    uint32_t r;
    asm volatile("ld.global.nc.L2::256B.u8 %0, [%1];"
                 : "=r"(r)
                 : "l"(ptr)
                 : "memory");
    return static_cast<uint8_t>(r);
}

__device__ __forceinline__ uint32_t load_u32_nc(void const* ptr) {
    uint32_t r;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];"
                 : "=r"(r)
                 : "l"(ptr)
                 : "memory");
    return r;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, void const* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t const smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int const src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = zero_uint4();
    }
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
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint32_t f32x2_to_f16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_f16_init(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    float const z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float low_bf16(uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_bf16(uint32_t pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ uint32_t smem_u32(void const* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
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

__device__ __forceinline__ void ldmatrix_x2(
        uint32_t& r0, uint32_t& r1, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#else
    (void)addr;
    r0 = r1 = 0u;
#endif
}

template <int kBidA, int kBidB>
__device__ __forceinline__ void mma_mxf8f6f4_e4m3_e4m3(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        uint32_t sfa, uint32_t sfb) {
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

// Branchless UE8M0 block-32 scale selection for E4M3 activations (amax <= 448 * 2^(exp-127)).
// Zero blocks emit sf_u8 = 127 (2^0 = 1.0) and inv_scale = 0.0f so hardware never sees 0xFF (NaN).
__device__ __forceinline__ void compute_ue8m0_e4m3_scale(
        float amax, uint8_t& sf_u8, float& inv_scale) {
    bool const nonzero = (amax > 1e-30f);
    float const ratio = (nonzero ? amax : 1.0f) * (1.0f / 448.0f);
    uint32_t const bits = __float_as_uint(ratio);
    uint32_t exp_u = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
    exp_u = (exp_u < 1u) ? 1u : ((exp_u > 253u) ? 253u : exp_u);
    sf_u8 = static_cast<uint8_t>(nonzero ? exp_u : 127u);
    inv_scale = nonzero ? __uint_as_float((254u - exp_u) << 23) : 0.0f;
}

// Cooperative 4-lane quarter-warp block-32 BF16 -> MXFP8 (E4M3 + UE8M0) quantization.
// Each lane in a 4-lane quarter holds 8 contiguous BF16 values (`raw`, 16B) and outputs
// 8 contiguous E4M3 bytes (`out_q`, 8B) plus the shared block-32 UE8M0 scale (`sf_u8`).
__device__ __forceinline__ void bf16x8_to_mxfp8x8_blk32(
        uint4 const& raw, uint2& out_q, uint8_t& sf_u8) {
    uint32_t const a0 = raw.x & 0x7fff7fffu;
    uint32_t const a1 = raw.y & 0x7fff7fffu;
    uint32_t const a2 = raw.z & 0x7fff7fffu;
    uint32_t const a3 = raw.w & 0x7fff7fffu;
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

    uint16_t const q01 = cvt_f32x2_to_e4m3x2(low_bf16(raw.x) * inv_scale, high_bf16(raw.x) * inv_scale);
    uint16_t const q23 = cvt_f32x2_to_e4m3x2(low_bf16(raw.y) * inv_scale, high_bf16(raw.y) * inv_scale);
    uint16_t const q45 = cvt_f32x2_to_e4m3x2(low_bf16(raw.z) * inv_scale, high_bf16(raw.z) * inv_scale);
    uint16_t const q67 = cvt_f32x2_to_e4m3x2(low_bf16(raw.w) * inv_scale, high_bf16(raw.w) * inv_scale);
    out_q.x = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
    out_q.y = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);
}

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
    __half2_raw const hh0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed4 & 0xFFFFu), __NV_E4M3);
    __half2_raw const hh1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed4 >> 16), __NV_E4M3);
    h0 = (static_cast<uint32_t>(hh0.y) << 16) | hh0.x;
    h1 = (static_cast<uint32_t>(hh1.y) << 16) | hh1.x;
#endif
}

// Lossless E4M3x4 -> BF16x4 conversion for all 256 E4M3 codes (normal, subnormal, +-0, NaN).
// Every finite E4M3 value has only 3 mantissa bits and exponent in [-9, +8], so both
// E4M3 -> FP16 -> FP32 -> BF16 steps are 100% bit-exact with zero rounding loss.
__device__ __forceinline__ void e4m3x4_to_bf16x4(uint32_t packed4, uint32_t& b0, uint32_t& b1) {
    uint32_t h0, h1;
    e4m3x4_to_f16x4(packed4, h0, h1);
    float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
    float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
    __nv_bfloat162 const bf0 = __floats2bfloat162_rn(f0.x, f0.y);
    __nv_bfloat162 const bf1 = __floats2bfloat162_rn(f1.x, f1.y);
    b0 = *reinterpret_cast<uint32_t const*>(&bf0);
    b1 = *reinterpret_cast<uint32_t const*>(&bf1);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_init(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    float const z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
        float (&acc)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_half_init(
        float (&acc)[4],
        uint32_t a0, uint32_t a2,
        uint32_t b0, uint32_t b1) {
    float const z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%9, %9, %9, %9};"
        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_half(
        float (&acc)[4],
        uint32_t a0, uint32_t a2,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float decode_ue8m0_safe(uint8_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    if (__builtin_expect(u == 0u, 0)) {
        bits = 0x00800000u;
    } else if (__builtin_expect(u == 255u, 0)) {
        bits = 0x7fc00000u;
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue8m0_fma(float dot, uint8_t u, float acc) {
    float const sc = decode_ue8m0_safe(u);
    if (__builtin_expect(u == 0u, 0)) {
        dot *= 0.5f;
    }
    return fmaf(dot, sc, acc);
}

__device__ __forceinline__ float load_bias_f32(
        void const* __restrict__ bias, int n_idx, bool bias_fp32) {
    if (bias == nullptr) return 0.0f;
    if (bias_fp32) return reinterpret_cast<float const*>(bias)[n_idx];
    return __bfloat162float(reinterpret_cast<bf16 const*>(bias)[n_idx]);
}

__device__ __forceinline__ float apply_clamped_relu2_if(
        float val, float clamp_limit, float inv_clamp_limit) {
    if (__builtin_expect(clamp_limit <= 0.0f, 1)) return val;
    // Exact match to `clamped_relu2_sm120(bf16(val), clamp_limit)`:
    // NaN-safe fast-path: (NaN <= 0.0f) is false so NaN propagates through tanh -> bf16 -> sq.
    float const x = __bfloat162float(__float2bfloat16_rn(val));
    if (x <= 0.0f) return 0.0f;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp_limit));
    float const c = __bfloat162float(__float2bfloat16_rn(clamp_limit * t));
    return c * c;
}

__device__ __forceinline__ void store_out(
        void* __restrict__ out, int64_t idx, float val, bool out_fp32) {
    bf16 const rounded = __float2bfloat16_rn(val);
    if (out_fp32) {
        reinterpret_cast<float*>(out)[idx] = __bfloat162float(rounded);
    } else {
        reinterpret_cast<bf16*>(out)[idx] = rounded;
    }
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

template <int CLUSTER_K, typename KernelFn, typename... Args>
inline bool launch_pdl_cluster(
        cudaStream_t stream,
        dim3 grid,
        dim3 block,
        bool use_pdl,
        KernelFn fn,
        Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[3];
    int num_attrs = 0;

    attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
    attrs[num_attrs].val.clusterDim.x = 1;
    attrs[num_attrs].val.clusterDim.y = CLUSTER_K;
    attrs[num_attrs].val.clusterDim.z = 1;
    ++num_attrs;

    attrs[num_attrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attrs[num_attrs].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyDefault;
    ++num_attrs;

    if (use_pdl) {
        attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = num_attrs;

    cudaError_t const err = cudaLaunchKernelEx(&cfg, fn, args...);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

__device__ __forceinline__ uint32_t ue8m0_to_bf16x2_sm120(uint8_t s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    uint16_t const sf = static_cast<uint16_t>(s) | (static_cast<uint16_t>(s) << 8);
    asm("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(out) : "h"(sf));
    return out;
#else
    float const f = decode_ue8m0_safe(s);
    __nv_bfloat162 const b2 = __floats2bfloat162_rn(f, f);
    return *reinterpret_cast<uint32_t const*>(&b2);
#endif
}

__device__ __forceinline__ void e4m3x4_scaled_to_bf16x4_sm120(
        uint32_t packed4, uint32_t sf_bf16x2, uint32_t& b0, uint32_t& b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{\n\t"
        ".reg .b16 e01, e23;\n\t"
        ".reg .b32 v0, v1;\n\t"
        "mov.b32 {e01, e23}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 v0, e01;\n\t"
        "cvt.rn.bf16x2.e4m3x2 v1, e23;\n\t"
        "mul.bf16x2 %0, v0, %3;\n\t"
        "mul.bf16x2 %1, v1, %3;\n\t"
        "}"
        : "=r"(b0), "=r"(b1)
        : "r"(packed4), "r"(sf_bf16x2));
#else
    uint32_t h0, h1;
    e4m3x4_to_f16x4(packed4, h0, h1);
    float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
    float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
    float const sc = low_bf16(sf_bf16x2);
    __nv_bfloat162 const bf0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    __nv_bfloat162 const bf1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    b0 = *reinterpret_cast<uint32_t const*>(&bf0);
    b1 = *reinterpret_cast<uint32_t const*>(&bf1);
#endif
}

// ============================================================================
// KERNEL 1: ZERO-SMEM M = 1..8 WARP-PER-ROW MXFP8 PDL FMA KERNEL
// ============================================================================
//
// Each lane owns ONE full 32-element MXFP8 block per K-iteration:
//   - W: 32 contiguous FP8 bytes (1x u32x8 = 1024B/warp coalesced, read ONCE for all M_CAP rows!)
//   - S: 1 UE8M0 byte (32B/warp coalesced, 0 cross-lane sharing, 1 scale FMA per 32 MACs)
//   - X: 16B uint4 coalesced L1-cached loads (8 BF16 elements per chunk across 4 chunks = 32 elts)
// Zero SMEM, zero __syncthreads(), zero local spills across all specializations!
template <int M_CAP, int WARPS_PER_CTA, int ROWS_PER_WARP, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) mxfp8_gemv_fma_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        bool l2_stream) {
    int const tid = threadIdx.x;
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const row_base = (static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    int const pid_k = SPLIT_K_OUT ? static_cast<int>(blockIdx.y) : 0;
    int const b_start = SPLIT_K_OUT ? ((pid_k * num_blocks) / split_k) : 0;
    int const b_end = SPLIT_K_OUT ? (((pid_k + 1) * num_blocks) / split_k) : num_blocks;

    uint8_t const* const w_row0 =
        w + static_cast<int64_t>((row_base < n) ? row_base : 0) * w_stride;
    uint8_t const* const s_row0 =
        w_scale + static_cast<int64_t>((row_base < n) ? row_base : 0) * s_stride;

    bool row_ok[ROWS_PER_WARP];
    float acc[ROWS_PER_WARP][M_CAP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        row_ok[r] = (row_base + r) < n;
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    // Pre-wait streaming prefetch for (r = 0, blk = b_start + lane) BEFORE griddepcontrol.wait!
    int const blk0 = b_start + lane;
    bool const blk0_ok = (blk0 < b_end);
    u32x8 w_cur = (row_ok[0] && blk0_ok)
                      ? load_u32x8_w_now(w_row0 + static_cast<int64_t>(blk0) * 32, l2_stream)
                      : zero_u32x8();
    uint8_t s_cur = (row_ok[0] && blk0_ok) ? load_u8_now(s_row0 + blk0) : 127u;

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

#pragma unroll 1
    for (int b_base = b_start; b_base < b_end; b_base += 32) {
        int const blk = b_base + lane;
        bool const blk_ok = (blk < b_end);
        int const blk_next = blk + 32;
        bool const has_next = (blk_next < b_end);
        int64_t const x_off = static_cast<int64_t>(blk) * 32;

        if constexpr (M_CAP == 1) {
            // M == 1 fast path: keep x_lo/x_hi in registers across all ROWS_PER_WARP.
            u32x8 x_lo = zero_u32x8();
            u32x8 x_hi = zero_u32x8();
            if (blk_ok) {
                bf16 const* xp = x + x_off;
                x_lo = load_u32x8(xp);
                x_hi = load_u32x8(xp + 16);
            }
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                u32x8 w_nxt = zero_u32x8();
                uint8_t s_nxt = 127u;
                if constexpr (ROWS_PER_WARP > 1) {
                    if (r + 1 < ROWS_PER_WARP) {
                        if (((row_base + r + 1) < n) && blk_ok) {
                            w_nxt = load_u32x8_w_nc(
                                w_row0 + static_cast<int64_t>(r + 1) * w_stride + x_off, l2_stream);
                            s_nxt = load_u8_nc(
                                s_row0 + static_cast<int64_t>(r + 1) * s_stride + blk);
                        }
                    } else if (has_next && row_ok[0]) {
                        w_nxt = load_u32x8_w_nc(
                            w_row0 + static_cast<int64_t>(blk_next) * 32, l2_stream);
                        s_nxt = load_u8_nc(s_row0 + blk_next);
                    }
                } else if (has_next && row_ok[0]) {
                    w_nxt = load_u32x8_w_nc(
                        w_row0 + static_cast<int64_t>(blk_next) * 32, l2_stream);
                    s_nxt = load_u8_nc(s_row0 + blk_next);
                }

                if (row_ok[r] && blk_ok) {
                    float d0 = 0.0f;
                    float d1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t h0, h1;
                        e4m3x4_to_f16x4(w_cur.v[i], h0, h1);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        uint32_t const xp0 = x_lo.v[2 * i];
                        uint32_t const xp1 = x_lo.v[2 * i + 1];
                        d0 = fmaf(f0.x, low_bf16(xp0), d0);
                        d1 = fmaf(f0.y, high_bf16(xp0), d1);
                        d0 = fmaf(f1.x, low_bf16(xp1), d0);
                        d1 = fmaf(f1.y, high_bf16(xp1), d1);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t h0, h1;
                        e4m3x4_to_f16x4(w_cur.v[4 + i], h0, h1);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        uint32_t const xp0 = x_hi.v[2 * i];
                        uint32_t const xp1 = x_hi.v[2 * i + 1];
                        d0 = fmaf(f0.x, low_bf16(xp0), d0);
                        d1 = fmaf(f0.y, high_bf16(xp0), d1);
                        d0 = fmaf(f1.x, low_bf16(xp1), d0);
                        d1 = fmaf(f1.y, high_bf16(xp1), d1);
                    }
                    acc[r][0] = ue8m0_fma(d0 + d1, s_cur, acc[r][0]);
                }

                w_cur = w_nxt;
                s_cur = s_nxt;
            }
        } else {
            // M = 2..8 batched FMA: unpack each 8-element FP8 chunk ONCE and reuse across all M_CAP rows!
            // X is streamed via 16B coalesced L1-cached uint4 loads (0 SMEM, 0 barriers, ~48..60 regs).
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                u32x8 w_nxt = zero_u32x8();
                uint8_t s_nxt = 127u;
                if constexpr (ROWS_PER_WARP > 1) {
                    if (r + 1 < ROWS_PER_WARP) {
                        if (((row_base + r + 1) < n) && blk_ok) {
                            w_nxt = load_u32x8_w_nc(
                                w_row0 + static_cast<int64_t>(r + 1) * w_stride + x_off, l2_stream);
                            s_nxt = load_u8_nc(
                                s_row0 + static_cast<int64_t>(r + 1) * s_stride + blk);
                        }
                    } else if (has_next && row_ok[0]) {
                        w_nxt = load_u32x8_w_nc(
                            w_row0 + static_cast<int64_t>(blk_next) * 32, l2_stream);
                        s_nxt = load_u8_nc(s_row0 + blk_next);
                    }
                } else if (has_next && row_ok[0]) {
                    w_nxt = load_u32x8_w_nc(
                        w_row0 + static_cast<int64_t>(blk_next) * 32, l2_stream);
                    s_nxt = load_u8_nc(s_row0 + blk_next);
                }

                if (row_ok[r] && blk_ok) {
                    float d[M_CAP];
#pragma unroll
                    for (int m = 0; m < M_CAP; ++m) d[m] = 0.0f;

                    // 4 chunks of 8 weights (= 32 elements of one MX block).
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint32_t h0, h1, h2, h3;
                        e4m3x4_to_f16x4(w_cur.v[2 * c], h0, h1);
                        e4m3x4_to_f16x4(w_cur.v[2 * c + 1], h2, h3);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        float2 const f2 = __half22float2(*reinterpret_cast<__half2 const*>(&h2));
                        float2 const f3 = __half22float2(*reinterpret_cast<__half2 const*>(&h3));
                        int64_t const c_off = x_off + c * 8;
#pragma unroll
                        for (int m = 0; m < M_CAP; ++m) {
                            if (m < rows) {
                                uint4 const xv =
                                    load_u32x4(x + static_cast<int64_t>(m) * x_stride + c_off);
                                float dm = d[m];
                                dm = fmaf(f0.x, low_bf16(xv.x), dm);
                                dm = fmaf(f0.y, high_bf16(xv.x), dm);
                                dm = fmaf(f1.x, low_bf16(xv.y), dm);
                                dm = fmaf(f1.y, high_bf16(xv.y), dm);
                                dm = fmaf(f2.x, low_bf16(xv.z), dm);
                                dm = fmaf(f2.y, high_bf16(xv.z), dm);
                                dm = fmaf(f3.x, low_bf16(xv.w), dm);
                                dm = fmaf(f3.y, high_bf16(xv.w), dm);
                                d[m] = dm;
                            }
                        }
                    }

                    float const sc = decode_ue8m0_safe(s_cur);
                    bool const is_zero_u = (s_cur == 0u);
#pragma unroll
                    for (int m = 0; m < M_CAP; ++m) {
                        if (m < rows) {
                            float dm = d[m];
                            if (__builtin_expect(is_zero_u, 0)) dm *= 0.5f;
                            acc[r][m] = fmaf(dm, sc, acc[r][m]);
                        }
                    }
                }

                w_cur = w_nxt;
                s_cur = s_nxt;
            }
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < rows) {
                float v = acc[r][m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                if (lane == 0 && row_ok[r]) {
                    int const n_idx = row_base + r;
                    if constexpr (SPLIT_K_OUT) {
                        int64_t const ws_idx =
                            (static_cast<int64_t>(pid_k) * rows + m) * n + n_idx;
                        reinterpret_cast<float*>(out)[ws_idx] = v;
                    } else {
                        v += load_bias_f32(bias, n_idx, bias_fp32);
                        v = apply_clamped_relu2_if(v, clamp_limit, inv_clamp_limit);
                        store_out(out, static_cast<int64_t>(m) * out_stride + n_idx, v, out_fp32);
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 2: SM120/SM121 PDL BF16 TENSOR-CORE W8A16 MXFP8 GEMM (M = 1..16)
// ============================================================================
//
// Each 32-element MXFP8 block `b` is processed cooperatively by all 4 `quarter`
// lanes (`quarter = lane & 3`) of a warp:
//   - W_lo / W_hi: 8 contiguous FP8 bytes/lane (`uint2`) -> 32B/row = 1 exact L2 sector.
//   - S_lo / S_hi: 1 UE8M0 byte/row -> broadcast across 4 quarters, ZERO shuffles needed
//     because MMA A-row `group`/`group+8` matches MMA D-row `group`/`group+8`!
//   - X: 8 contiguous BF16 elements/lane (`uint4`, 16B) -> 64B/row coalesced, kept in exact
//     unclamped BF16, loaded ONCE per block and reused across all `RN` output row tiles!
//   - Two `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` instructions accumulate
//     the unscaled 32-element block dot product into `blk[NB][4]`, followed by ONE exact
//     OCP UE8M0 FMA per 32 K-elements (`acc = fmaf(blk, ue8m0(s), acc)`).
template <int NB, bool HALF_N>
__device__ __forceinline__ void mma_step_mxfp8_blk32(
        float (&acc)[NB][4],
        uint2 const& wl,
        uint2 const& wh,
        uint8_t sl,
        uint8_t sh,
        uint4 const (&xv)[NB]) {
    float blk[NB][4];

    // Half 0: elements {0..3, 8..11, 16..19, 24..27} of the 32-element MXFP8 block.
    {
        uint32_t a0, a2;
        e4m3x4_to_bf16x4(wl.x, a0, a2);
        uint32_t a1 = 0u, a3 = 0u;
        if constexpr (!HALF_N) {
            e4m3x4_to_bf16x4(wh.x, a1, a3);
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if constexpr (HALF_N) {
                mma_m16n8k16_bf16_half_init(blk[nb], a0, a2, xv[nb].x, xv[nb].y);
            } else {
                mma_m16n8k16_bf16_init(blk[nb], a0, a1, a2, a3, xv[nb].x, xv[nb].y);
            }
        }
    }

    // Half 1: elements {4..7, 12..15, 20..23, 28..31} of the 32-element MXFP8 block.
    {
        uint32_t a0, a2;
        e4m3x4_to_bf16x4(wl.y, a0, a2);
        uint32_t a1 = 0u, a3 = 0u;
        if constexpr (!HALF_N) {
            e4m3x4_to_bf16x4(wh.y, a1, a3);
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if constexpr (HALF_N) {
                mma_m16n8k16_bf16_half(blk[nb], a0, a2, xv[nb].z, xv[nb].w);
            } else {
                mma_m16n8k16_bf16(blk[nb], a0, a1, a2, a3, xv[nb].z, xv[nb].w);
            }
        }
    }

    // Exact OCP UE8M0 block-32 scale accumulation (1 scalar FMA per 32 K-elements, FTZ-safe).
    float const sc_lo = decode_ue8m0_safe(sl);
    bool const lo_zero = (sl == 0u);
    float sc_hi = 0.0f;
    bool hi_zero = false;
    if constexpr (!HALF_N) {
        sc_hi = decode_ue8m0_safe(sh);
        hi_zero = (sh == 0u);
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        float d0 = blk[nb][0];
        float d1 = blk[nb][1];
        if (__builtin_expect(lo_zero, 0)) {
            d0 *= 0.5f;
            d1 *= 0.5f;
        }
        acc[nb][0] = fmaf(d0, sc_lo, acc[nb][0]);
        acc[nb][1] = fmaf(d1, sc_lo, acc[nb][1]);
        if constexpr (!HALF_N) {
            float d2 = blk[nb][2];
            float d3 = blk[nb][3];
            if (__builtin_expect(hi_zero, 0)) {
                d2 *= 0.5f;
                d3 *= 0.5f;
            }
            acc[nb][2] = fmaf(d2, sc_hi, acc[nb][2]);
            acc[nb][3] = fmaf(d3, sc_hi, acc[nb][3]);
        }
    }
}

template <int KS, int RN, int NB, bool HALF_N, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(KS * 32) mxfp8_gemv_tc_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool early_trigger,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    constexpr int kSmemStride = kTileN + 4;
    static_assert(KS * NB * 8 * kSmemStride * static_cast<int>(sizeof(float)) <= 45056,
                  "mxfp8_gemv_tc_kernel: SMEM exceeds 44 KB single-barrier budget");
    __shared__ float s_part[KS][NB * 8][kSmemStride];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;
    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const pid_k = SPLIT_K_OUT ? static_cast<int>(blockIdx.y) : 0;
    int const b_start = SPLIT_K_OUT ? ((pid_k * num_blocks) / split_k) : 0;
    int const b_end = SPLIT_K_OUT ? (((pid_k + 1) * num_blocks) / split_k) : num_blocks;

    int const row_lo0 = n0 + group;
    int const row_hi0 = n0 + group + 8;
    uint8_t const* const w_lo0 =
        w + ((row_lo0 < n) ? static_cast<int64_t>(row_lo0) * w_stride : 0) + quarter * 8;
    uint8_t const* const s_lo0 =
        w_scale + ((row_lo0 < n) ? static_cast<int64_t>(row_lo0) * s_stride : 0);
    uint8_t const* const w_hi0 =
        (!HALF_N)
            ? (w + ((row_hi0 < n) ? static_cast<int64_t>(row_hi0) * w_stride : 0) + quarter * 8)
            : nullptr;
    uint8_t const* const s_hi0 =
        (!HALF_N)
            ? (w_scale + ((row_hi0 < n) ? static_cast<int64_t>(row_hi0) * s_stride : 0))
            : nullptr;
    int64_t const w_step = static_cast<int64_t>(TW) * w_stride;
    int64_t const s_step = static_cast<int64_t>(TW) * s_stride;

    // Coherent pre-wait streaming weight + scale prefetch for (r = 0, b = b_start + warp)
    // issued BEFORE griddepcontrol.wait so HBM latency overlaps with upstream kernel drain.
    int const b0 = b_start + warp;
    bool const b0_ok = (b0 < b_end);
    uint2 wl_cur = (row_lo0 < n && b0_ok)
                       ? load_u32x2_now(w_lo0 + static_cast<int64_t>(b0) * 32)
                       : zero_uint2();
    uint8_t sl_cur = (row_lo0 < n && b0_ok) ? load_u8_now(s_lo0 + b0) : 127u;
    uint2 wh_cur = zero_uint2();
    uint8_t sh_cur = 127u;
    if constexpr (!HALF_N) {
        if (row_hi0 < n && b0_ok) {
            wh_cur = load_u32x2_now(w_hi0 + static_cast<int64_t>(b0) * 32);
            sh_cur = load_u8_now(s_hi0 + b0);
        }
    }

    if (early_trigger) pdl_trigger(pdl);
    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            acc[r][nb][0] = 0.0f;
            acc[r][nb][1] = 0.0f;
            if constexpr (!HALF_N) {
                acc[r][nb][2] = 0.0f;
                acc[r][nb][3] = 0.0f;
            }
        }
    }

#pragma unroll 1
    for (int b = b_start + warp; b < b_end; b += KS) {
        int const b_next = b + KS;
        bool const has_next = (b_next < b_end);
        int64_t const w_off = static_cast<int64_t>(b) * 32;
        int64_t const w_off_next = static_cast<int64_t>(b_next) * 32;

        // Issue all X loads back-to-back first for L1/L2 MLP (4 regs per NB, reused across RN tiles).
        uint4 xv[NB];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const m_row = group + 8 * nb;
            bool const m_ok = (m_row < rows);
            bf16 const* xp =
                x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride + w_off + quarter * 8;
            xv[nb] = m_ok ? load_u32x4(xp) : zero_uint4();
        }

#pragma unroll
        for (int r = 0; r < RN; ++r) {
            uint2 wl_nxt = zero_uint2();
            uint2 wh_nxt = zero_uint2();
            uint8_t sl_nxt = 127u;
            uint8_t sh_nxt = 127u;
            if constexpr (RN > 1) {
                if (r + 1 < RN) {
                    int const r_next = r + 1;
                    if ((row_lo0 + r_next * TW) < n) {
                        wl_nxt = load_u32x2_nc(
                            w_lo0 + static_cast<int64_t>(r_next) * w_step + w_off);
                        sl_nxt = load_u8_nc(
                            s_lo0 + static_cast<int64_t>(r_next) * s_step + b);
                    }
                    if constexpr (!HALF_N) {
                        if ((row_hi0 + r_next * TW) < n) {
                            wh_nxt = load_u32x2_nc(
                                w_hi0 + static_cast<int64_t>(r_next) * w_step + w_off);
                            sh_nxt = load_u8_nc(
                                s_hi0 + static_cast<int64_t>(r_next) * s_step + b);
                        }
                    }
                } else if (has_next) {
                    if (row_lo0 < n) {
                        wl_nxt = load_u32x2_nc(w_lo0 + w_off_next);
                        sl_nxt = load_u8_nc(s_lo0 + b_next);
                    }
                    if constexpr (!HALF_N) {
                        if (row_hi0 < n) {
                            wh_nxt = load_u32x2_nc(w_hi0 + w_off_next);
                            sh_nxt = load_u8_nc(s_hi0 + b_next);
                        }
                    }
                }
            } else if (has_next) {
                if (row_lo0 < n) {
                    wl_nxt = load_u32x2_nc(w_lo0 + w_off_next);
                    sl_nxt = load_u8_nc(s_lo0 + b_next);
                }
                if constexpr (!HALF_N) {
                    if (row_hi0 < n) {
                        wh_nxt = load_u32x2_nc(w_hi0 + w_off_next);
                        sh_nxt = load_u8_nc(s_hi0 + b_next);
                    }
                }
            }

            mma_step_mxfp8_blk32<NB, HALF_N>(acc[r], wl_cur, wh_cur, sl_cur, sh_cur, xv);

            wl_cur = wl_nxt;
            sl_cur = sl_nxt;
            if constexpr (!HALF_N) {
                wh_cur = wh_nxt;
                sh_cur = sh_nxt;
            }
        }
    }

    if (!early_trigger) pdl_trigger(pdl);

    // Deterministic single-barrier bank-conflict-free SMEM reduction across KS warps.
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        int const off = r * TW;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const col = nb * 8 + quarter * 2;
            s_part[warp][col][off + group] = acc[r][nb][0];
            s_part[warp][col + 1][off + group] = acc[r][nb][1];
            if constexpr (!HALF_N) {
                s_part[warp][col][off + group + 8] = acc[r][nb][2];
                s_part[warp][col + 1][off + group + 8] = acc[r][nb][3];
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < NB * 8 * kTileN; idx += KS * 32) {
        int const batch = idx / kTileN;
        int const rr = idx % kTileN;
        int const n_idx = n0 + rr;
        if (batch < rows && n_idx < n) {
            float sum = s_part[0][batch][rr];
#pragma unroll
            for (int s = 1; s < KS; ++s) {
                sum = __fadd_rn(sum, s_part[s][batch][rr]);
            }
            if constexpr (SPLIT_K_OUT) {
                int64_t const ws_idx =
                    (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx;
                reinterpret_cast<float*>(out)[ws_idx] = sum;
            } else {
                sum += load_bias_f32(bias, n_idx, bias_fp32);
                sum = apply_clamped_relu2_if(sum, clamp_limit, inv_clamp_limit);
                store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx, sum, out_fp32);
            }
        }
    }
}

// ============================================================================
// KERNEL 2B: SM120/SM121 PDL WIDE-N FP16-TC MXFP8 W8A16 GEMM (M = 2..16)
// ============================================================================
//
// High-throughput Wide-N / Long-K Tensor-Core kernel using:
//   - Direct `cvt.rn.f16x2.e4m3x2` + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
//     (4x fewer weight unpack ALU ops than E4M3->F16->F32->BF16).
//   - Exact block-32 power-of-2 BF16->FP16 activation normalization in SMEM (amortized across
//     TILE_N in {64, 96, 128} output rows; 0 extra ops on common path via `<ANY_SCALED>`
//     specialization, 100% exact across full BF16 range [1e-38, 3.38e38] on outlier blocks).
//   - 2-stage 128B full L2 cache-line `cp.async.cg.shared.global` weight pipeline into
//     XOR-swizzled bank-conflict-free SMEM (zero padding) + `uint32_t` 4-block scale loads.
//   - WARPS_K == 1 (zero CTA-wide reduction) with per-warp private SMEM transpose for
//     128B coalesced `float4` (split-K) / `bf16x4` (direct) stores, plus tail-1 PDL trigger.
__device__ __forceinline__ void bf16x8_to_fp16x8_blk32(
        uint4 const& raw, uint4& out_h, float& sx_out) {
    uint32_t const a0 = raw.x & 0x7fff7fffu;
    uint32_t const a1 = raw.y & 0x7fff7fffu;
    uint32_t const a2 = raw.z & 0x7fff7fffu;
    uint32_t const a3 = raw.w & 0x7fff7fffu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t m01, m23, m;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m01) : "r"(a0), "r"(a1));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m23) : "r"(a2), "r"(a3));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m) : "r"(m01), "r"(m23));
    uint32_t const mx = max(m & 0x7fffu, m >> 16);
#else
    uint32_t const mx = max(
        max(max(a0 & 0x7fffu, a0 >> 16), max(a1 & 0x7fffu, a1 >> 16)),
        max(max(a2 & 0x7fffu, a2 >> 16), max(a3 & 0x7fffu, a3 >> 16)));
#endif
    uint32_t exp_x = mx >> 7;
    exp_x = max(exp_x, __shfl_xor_sync(0xffffffffu, exp_x, 1));
    exp_x = max(exp_x, __shfl_xor_sync(0xffffffffu, exp_x, 2));

    bool const need_scale = (exp_x > 141u && exp_x < 255u) || (exp_x > 0u && exp_x < 115u);
    float inv_sx = 1.0f;
    float sx = 1.0f;
    if (__builtin_expect(need_scale, 0)) {
        int32_t const e_shift = max(-120, min(120, static_cast<int32_t>(exp_x) - 127));
        sx = __uint_as_float(static_cast<uint32_t>(127 + e_shift) << 23);
        inv_sx = __uint_as_float(static_cast<uint32_t>(127 - e_shift) << 23);
    }
    sx_out = sx;

    if (__builtin_expect(!need_scale, 1)) {
        out_h.x = f32x2_to_f16x2(low_bf16(raw.x), high_bf16(raw.x));
        out_h.y = f32x2_to_f16x2(low_bf16(raw.y), high_bf16(raw.y));
        out_h.z = f32x2_to_f16x2(low_bf16(raw.z), high_bf16(raw.z));
        out_h.w = f32x2_to_f16x2(low_bf16(raw.w), high_bf16(raw.w));
    } else {
        out_h.x = f32x2_to_f16x2(low_bf16(raw.x) * inv_sx, high_bf16(raw.x) * inv_sx);
        out_h.y = f32x2_to_f16x2(low_bf16(raw.y) * inv_sx, high_bf16(raw.y) * inv_sx);
        out_h.z = f32x2_to_f16x2(low_bf16(raw.z) * inv_sx, high_bf16(raw.z) * inv_sx);
        out_h.w = f32x2_to_f16x2(low_bf16(raw.w) * inv_sx, high_bf16(raw.w) * inv_sx);
    }
}

template <int NB, bool ANY_SCALED>
__device__ __forceinline__ void mma_step_mxfp8_fp16_blk32(
        float (&acc)[NB][4],
        uint2 const& wl,
        uint2 const& wh,
        uint8_t sl,
        uint8_t sh,
        uint4 const (&xv)[NB],
        float const (&sx0)[NB],
        float const (&sx1)[NB]) {
    float blk[NB][4];
    {
        uint32_t a0, a1, a2, a3;
        e4m3x4_to_f16x4(wl.x, a0, a2);
        e4m3x4_to_f16x4(wh.x, a1, a3);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            mma_m16n8k16_f16_init(blk[nb], a0, a1, a2, a3, xv[nb].x, xv[nb].y);
        }
    }
    {
        uint32_t a0, a1, a2, a3;
        e4m3x4_to_f16x4(wl.y, a0, a2);
        e4m3x4_to_f16x4(wh.y, a1, a3);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            mma_m16n8k16_f16(blk[nb], a0, a1, a2, a3, xv[nb].z, xv[nb].w);
        }
    }
    float const sc_lo = decode_ue8m0_safe(sl);
    float const sc_hi = decode_ue8m0_safe(sh);
    bool const lo_zero = (sl == 0u);
    bool const hi_zero = (sh == 0u);
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        float d0 = blk[nb][0];
        float d1 = blk[nb][1];
        float d2 = blk[nb][2];
        float d3 = blk[nb][3];
        if constexpr (ANY_SCALED) {
            d0 *= sx0[nb];
            d1 *= sx1[nb];
            d2 *= sx0[nb];
            d3 *= sx1[nb];
        }
        if (__builtin_expect(lo_zero, 0)) {
            d0 *= 0.5f;
            d1 *= 0.5f;
        }
        if (__builtin_expect(hi_zero, 0)) {
            d2 *= 0.5f;
            d3 *= 0.5f;
        }
        acc[nb][0] = fmaf(d0, sc_lo, acc[nb][0]);
        acc[nb][1] = fmaf(d1, sc_lo, acc[nb][1]);
        acc[nb][2] = fmaf(d2, sc_hi, acc[nb][2]);
        acc[nb][3] = fmaf(d3, sc_hi, acc[nb][3]);
    }
}

template <int WARPS_N, int RN, int NB, int MIN_CTAS, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(WARPS_N * 32, MIN_CTAS) mxfp8_gemv_wide_tc_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    constexpr int kWarps = WARPS_N;
    constexpr int kBlksPerStage = 4;  // 128B full L2 cache line per row per stage
    constexpr int kTileN = WARPS_N * RN * 16;
    constexpr int kXItems = kBlksPerStage * NB;
    constexpr int kXPerWarp = (kXItems + kWarps - 1) / kWarps;
    constexpr int kWChunks = 8;       // 8 x 16B = 128B
    constexpr int kStages = 2;

    __shared__ alignas(16) uint4 s_w[kStages][kWarps][RN][16][kWChunks];
    __shared__ uint4 s_x[2][kBlksPerStage][NB * 8][4];
    __shared__ float s_xs[2][kBlksPerStage][NB * 8];
    __shared__ int s_any_scaled[3];

    int const tid = threadIdx.x;
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const group = lane >> 2;
    int const quarter = lane & 3;

    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const pid_k = SPLIT_K_OUT ? static_cast<int>(blockIdx.y) : 0;
    // Align b_start / b_end to 4-block (128-element) boundary (safe since K % 128 == 0).
    int const aligned_blks = num_blocks >> 2;
    int const b_start = SPLIT_K_OUT ? (((pid_k * aligned_blks) / split_k) << 2) : 0;
    int const b_end = SPLIT_K_OUT ? ((((pid_k + 1) * aligned_blks) / split_k) << 2) : num_blocks;
    int const num_stages = (b_end - b_start + kBlksPerStage - 1) / kBlksPerStage;

    int const row_base = n0 + warp * (RN * 16) + group;
    int const wr_c0 = quarter ^ (group & 3);
    int const wr_c1 = (4 + quarter) ^ (group & 3);
    int const rd_h = quarter & 1;

    auto issue_w_stage = [&](int slot, int b_base) __attribute__((always_inline)) {
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            int const r_lo = row_base + r * 16;
            int const r_hi = r_lo + 8;
            bool const ok_lo = (r_lo < n);
            bool const ok_hi = (r_hi < n);
            uint8_t const* wlo =
                w + (ok_lo ? static_cast<int64_t>(r_lo) * w_stride : 0) + static_cast<int64_t>(b_base) * 32;
            uint8_t const* whi =
                w + (ok_hi ? static_cast<int64_t>(r_hi) * w_stride : 0) + static_cast<int64_t>(b_base) * 32;
            bool const b0_ok = (b_base + (quarter >> 1)) < b_end;
            bool const b2_ok = (b_base + 2 + (quarter >> 1)) < b_end;
            cp_async_cg_16(&s_w[slot][warp][r][group][wr_c0], wlo + quarter * 16, ok_lo && b0_ok);
            cp_async_cg_16(&s_w[slot][warp][r][group + 8][wr_c0], whi + quarter * 16, ok_hi && b0_ok);
            cp_async_cg_16(&s_w[slot][warp][r][group][wr_c1], wlo + 64 + quarter * 16, ok_lo && b2_ok);
            cp_async_cg_16(&s_w[slot][warp][r][group + 8][wr_c1], whi + 64 + quarter * 16, ok_hi && b2_ok);
        }
    };

    auto load_scales = [&](int b_base, uint32_t (&sl)[RN], uint32_t (&sh)[RN]) __attribute__((always_inline)) {
        bool const b_ok = (b_base < b_end);
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            int const r_lo = row_base + r * 16;
            int const r_hi = r_lo + 8;
            sl[r] = (r_lo < n && b_ok)
                        ? load_u32_nc(w_scale + static_cast<int64_t>(r_lo) * s_stride + b_base)
                        : 0x7f7f7f7fu;
            sh[r] = (r_hi < n && b_ok)
                        ? load_u32_nc(w_scale + static_cast<int64_t>(r_hi) * s_stride + b_base)
                        : 0x7f7f7f7fu;
        }
    };

    if (tid == 0) {
        s_any_scaled[0] = 0;
        s_any_scaled[1] = 0;
        s_any_scaled[2] = 0;
    }

    // Pre-wait PDL prefetch of constant weights W[0..1] + scales S[0] before griddepcontrol.wait.
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
        if (s < num_stages) {
            issue_w_stage(s, b_start + s * kBlksPerStage);
            cp_async_commit();
        }
    }
    uint32_t sl_cur[RN], sh_cur[RN];
    load_scales(b_start, sl_cur, sh_cur);

    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][nb][i] = 0.0f;
        }
    }

    if (num_stages > 0) {
        uint4 raw_x[kXPerWarp];
#pragma unroll
        for (int xi = 0; xi < kXPerWarp; ++xi) {
            int const item = warp + xi * kWarps;
            if (item < kXItems) {
                int const bl = item % kBlksPerStage;
                int const nb_i = item / kBlksPerStage;
                int const bg = b_start + bl;
                int const m_row = group + 8 * nb_i;
                raw_x[xi] = (bg < b_end && m_row < rows)
                                ? load_u32x4(x + static_cast<int64_t>(m_row) * x_stride +
                                             static_cast<int64_t>(bg) * 32 + quarter * 8)
                                : zero_uint4();
            }
        }
#pragma unroll
        for (int xi = 0; xi < kXPerWarp; ++xi) {
            int const item = warp + xi * kWarps;
            if (item < kXItems) {
                int const bl = item % kBlksPerStage;
                int const nb_i = item / kBlksPerStage;
                int const m_row = group + 8 * nb_i;
                uint4 h_xv;
                float sx;
                bf16x8_to_fp16x8_blk32(raw_x[xi], h_xv, sx);
                s_x[0][bl][m_row][quarter] = h_xv;
                if (quarter == 0) {
                    s_xs[0][bl][m_row] = sx;
                    if (__builtin_expect(sx != 1.0f, 0)) s_any_scaled[0] = 1;
                }
            }
        }

        if (num_stages >= kStages) cp_async_wait<kStages - 1>();
        else cp_async_wait<0>();
        __syncthreads();

#pragma unroll 1
        for (int st = 0; st < num_stages; ++st) {
            if (st + 1 == num_stages) pdl_trigger(pdl);
            int const cur = st & 1;
            int const nxt = cur ^ 1;
            int const b_base = b_start + st * kBlksPerStage;
            int const b_next_base = b_base + kBlksPerStage;
            bool const has_nxt = (st + 1 < num_stages);
            bool const has_w_pref = (st + kStages < num_stages);

            uint4 raw_x_nxt[kXPerWarp];
            if (has_nxt) {
#pragma unroll
                for (int xi = 0; xi < kXPerWarp; ++xi) {
                    int const item = warp + xi * kWarps;
                    if (item < kXItems) {
                        int const bl = item % kBlksPerStage;
                        int const nb_i = item / kBlksPerStage;
                        int const bg = b_next_base + bl;
                        int const m_row = group + 8 * nb_i;
                        raw_x_nxt[xi] = (bg < b_end && m_row < rows)
                                            ? load_u32x4(x + static_cast<int64_t>(m_row) * x_stride +
                                                         static_cast<int64_t>(bg) * 32 + quarter * 8)
                                            : zero_uint4();
                    }
                }
            }

            uint32_t sl_nxt[RN], sh_nxt[RN];
            if (has_nxt) load_scales(b_next_base, sl_nxt, sh_nxt);

            if (__builtin_expect(s_any_scaled[st % 3] == 0, 1)) {
                float dummy[NB];
#pragma unroll
                for (int sub = 0; sub < kBlksPerStage; ++sub) {
                    if (b_base + sub < b_end) {
                        uint4 xv[NB];
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) xv[nb] = s_x[cur][sub][group + 8 * nb][quarter];
                        int const rd_c = (sub * 2 + (quarter >> 1)) ^ (group & 3);
#pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            uint2 const* wl_p = reinterpret_cast<uint2 const*>(&s_w[cur][warp][r][group][rd_c]);
                            uint2 const* wh_p = reinterpret_cast<uint2 const*>(&s_w[cur][warp][r][group + 8][rd_c]);
                            uint8_t const slo = static_cast<uint8_t>((sl_cur[r] >> (sub * 8)) & 0xffu);
                            uint8_t const shi = static_cast<uint8_t>((sh_cur[r] >> (sub * 8)) & 0xffu);
                            mma_step_mxfp8_fp16_blk32<NB, false>(
                                acc[r], wl_p[rd_h], wh_p[rd_h], slo, shi, xv, dummy, dummy);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int sub = 0; sub < kBlksPerStage; ++sub) {
                    if (b_base + sub < b_end) {
                        uint4 xv[NB];
                        float sx0[NB], sx1[NB];
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            xv[nb] = s_x[cur][sub][group + 8 * nb][quarter];
                            sx0[nb] = s_xs[cur][sub][nb * 8 + quarter * 2];
                            sx1[nb] = s_xs[cur][sub][nb * 8 + quarter * 2 + 1];
                        }
                        int const rd_c = (sub * 2 + (quarter >> 1)) ^ (group & 3);
#pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            uint2 const* wl_p = reinterpret_cast<uint2 const*>(&s_w[cur][warp][r][group][rd_c]);
                            uint2 const* wh_p = reinterpret_cast<uint2 const*>(&s_w[cur][warp][r][group + 8][rd_c]);
                            uint8_t const slo = static_cast<uint8_t>((sl_cur[r] >> (sub * 8)) & 0xffu);
                            uint8_t const shi = static_cast<uint8_t>((sh_cur[r] >> (sub * 8)) & 0xffu);
                            mma_step_mxfp8_fp16_blk32<NB, true>(
                                acc[r], wl_p[rd_h], wh_p[rd_h], slo, shi, xv, sx0, sx1);
                        }
                    }
                }
            }

            __syncwarp();
            if (has_w_pref) {
                issue_w_stage(cur, b_base + kStages * kBlksPerStage);
                cp_async_commit();
            }

            if (tid == 0) s_any_scaled[(st + 2) % 3] = 0;
            if (has_nxt) {
                int const flag_slot = (st + 1) % 3;
#pragma unroll
                for (int xi = 0; xi < kXPerWarp; ++xi) {
                    int const item = warp + xi * kWarps;
                    if (item < kXItems) {
                        int const bl = item % kBlksPerStage;
                        int const nb_i = item / kBlksPerStage;
                        int const m_row = group + 8 * nb_i;
                        uint4 h_xv;
                        float sx;
                        bf16x8_to_fp16x8_blk32(raw_x_nxt[xi], h_xv, sx);
                        s_x[nxt][bl][m_row][quarter] = h_xv;
                        if (quarter == 0) {
                            s_xs[nxt][bl][m_row] = sx;
                            if (__builtin_expect(sx != 1.0f, 0)) s_any_scaled[flag_slot] = 1;
                        }
                    }
                }
                if (has_w_pref) cp_async_wait<kStages - 1>();
                else cp_async_wait<0>();
                __syncthreads();
            }

#pragma unroll
            for (int r = 0; r < RN; ++r) {
                sl_cur[r] = sl_nxt[r];
                sh_cur[r] = sh_nxt[r];
            }
        }
    } else {
        pdl_trigger(pdl);
    }

    // Per-warp private SMEM transpose into dead s_w[0][warp] (zero __syncthreads()!) for
    // 128B coalesced float4 (split-K) or bf16x4 (direct) stores.
    constexpr int kWRowN = RN * 16;
    constexpr int kPadN = kWRowN + 4;
    static_assert(RN * 16 * kWChunks * 16 >= NB * 8 * kPadN * static_cast<int>(sizeof(float)),
                  "mxfp8_gemv_wide_tc_kernel: per-warp s_w slice must fit epilogue transpose");
    float* s_ep = reinterpret_cast<float*>(&s_w[0][warp][0][0][0]);
    __syncwarp();
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        int const off = r * 16;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const col = nb * 8 + quarter * 2;
            s_ep[col * kPadN + off + group] = acc[r][nb][0];
            s_ep[(col + 1) * kPadN + off + group] = acc[r][nb][1];
            s_ep[col * kPadN + off + group + 8] = acc[r][nb][2];
            s_ep[(col + 1) * kPadN + off + group + 8] = acc[r][nb][3];
        }
    }
    __syncwarp();

    int const n_warp0 = n0 + warp * kWRowN;
    constexpr int kVecCols = kWRowN / 4;
    int const total_vecs = NB * 8 * kVecCols;
    bool const aligned_n = ((n & 3) == 0) && ((out_stride & 3) == 0);
    for (int idx = lane; idx < total_vecs; idx += 32) {
        int const batch = idx / kVecCols;
        int const rr = (idx % kVecCols) * 4;
        int const n_idx = n_warp0 + rr;
        if (batch < rows && n_idx < n) {
            float const* src = &s_ep[batch * kPadN + rr];
            if constexpr (SPLIT_K_OUT) {
                if (aligned_n && (n_idx + 3 < n)) {
                    *reinterpret_cast<float4*>(
                        reinterpret_cast<float*>(out) +
                        (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx) =
                        make_float4(src[0], src[1], src[2], src[3]);
                } else {
                    for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                        reinterpret_cast<float*>(out)[
                            (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx + j] = src[j];
                    }
                }
            } else {
                if (!out_fp32 && aligned_n && (n_idx + 3 < n)) {
                    float const v0 = apply_clamped_relu2_if(
                        src[0] + load_bias_f32(bias, n_idx, bias_fp32), clamp_limit, inv_clamp_limit);
                    float const v1 = apply_clamped_relu2_if(
                        src[1] + load_bias_f32(bias, n_idx + 1, bias_fp32), clamp_limit, inv_clamp_limit);
                    float const v2 = apply_clamped_relu2_if(
                        src[2] + load_bias_f32(bias, n_idx + 2, bias_fp32), clamp_limit, inv_clamp_limit);
                    float const v3 = apply_clamped_relu2_if(
                        src[3] + load_bias_f32(bias, n_idx + 3, bias_fp32), clamp_limit, inv_clamp_limit);
                    __nv_bfloat162 const b0 = __floats2bfloat162_rn(v0, v1);
                    __nv_bfloat162 const b1 = __floats2bfloat162_rn(v2, v3);
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<bf16*>(out) + static_cast<int64_t>(batch) * out_stride + n_idx) =
                        make_uint2(*reinterpret_cast<uint32_t const*>(&b0),
                                   *reinterpret_cast<uint32_t const*>(&b1));
                } else {
                    for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                        float const v = apply_clamped_relu2_if(
                            src[j] + load_bias_f32(bias, n_idx + j, bias_fp32),
                            clamp_limit, inv_clamp_limit);
                        store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx + j, v, out_fp32);
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 2C: SM120/SM121 NATIVE HARDWARE MXFP8 (`mxf8f6f4`) GEMM (M = 1..64)
// ============================================================================
//
// Single-launch SM120 hardware block-scaled MXFP8 x MXFP8 Tensor Core GEMM:
//   - Uses `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.
//     row.col.f32.e4m3.e4m3.f32.ue8m0` (0 weight dequant ALU, 0 software scale FMA,
//     2x-4x higher Tensor Core throughput than BF16/FP16 MMA).
//   - Directly reads canonical row-major `weight [N, K]` (E4M3) via 32B `v8.b32`
//     streaming loads (`L1::no_allocate.L2::256B`, 1,024B/warp/instruction, full 128B L2
//     cache lines) and `weight_scale_inv [N, K/32]` via 4-block `uint32_t` loads (0 weight
//     repacking, 0 extra VRAM).
//   - Inline block-32 BF16 -> MXFP8 (`e4m3fn` + `ue8m0`) activation quantization in CTA
//     SMEM ONCE per 128-K stage (reused across all `WARPS_N * RN * 16` output rows),
//     eliminating the separate `flashinfer_mxfp8_quantize` launch & HBM roundtrip.
//   - Ring-pipelined 1-stage per-warp XOR-swizzled `s_w` (2 KB/warp, 0 bank conflicts for
//     both `STS.128` writes and `ldmatrix.x4` reads, only 16 weight regs live even for RN=2!)
//     + double-buffered XOR-swizzled `s_x` (only 1 `__syncthreads()` per 128-K stage).
//   - Strict SM120 PDL coherence: ONLY static `weight` and `weight_scale_inv` prefetched
//     before `pdl_wait(pdl)`, ZERO dynamic `x` reads before `pdl_wait(pdl)`.
//   - Per-warp private SMEM epilogue transpose (0 `__syncthreads()`) with fused bias +
//     NaN-safe BF16 `clamped_relu2` (`clamp_limit`) + coalesced `float4`/`bf16x4` stores.
template <int kSub, int NB>
__device__ __forceinline__ void mma_mxf8_sub_tile(
        float (&acc_r)[NB][4],
        uint4 const (&s_w_warp)[16][8],
        uint4 const (&s_x_cur)[NB * 8][8],
        uint8_t const (&s_xsf_cur)[4][8][8],
        uint32_t sfa_r,
        int lane,
        int g) {
    int const ldm_a_row = lane & 15;
    int const ldm_a_hi = (lane >> 4) & 1;
    int const col_a = (kSub * 2 + ldm_a_hi) ^ (ldm_a_row & 7);
    uint32_t a0, a1, a2, a3;
    ldmatrix_x4(a0, a1, a2, a3, smem_u32(&s_w_warp[ldm_a_row][col_a]));

    uint32_t const sfb0 = *reinterpret_cast<uint32_t const*>(&s_xsf_cur[kSub][g][0]);
    uint32_t sfb1 = 0x7f7f7f7fu;
    if constexpr (NB > 4) {
        sfb1 = *reinterpret_cast<uint32_t const*>(&s_xsf_cur[kSub][g][4]);
    }

    int const ldm_b_row = lane & 7;
    int const ldm_b_hi = (lane >> 3) & 1;
    int const col_b = (kSub * 2 + ldm_b_hi) ^ ldm_b_row;

    if constexpr (NB == 1) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, smem_u32(&s_x_cur[ldm_b_row][col_b]));
        mma_mxf8f6f4_e4m3_e4m3<kSub, 0>(acc_r[0], a0, a1, a2, a3, b0, b1, sfa_r, sfb0);
    } else {
        int const ldm_b_m0 = ((lane & 16) >> 1) + ldm_b_row;
        {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, smem_u32(&s_x_cur[ldm_b_m0][col_b]));
            mma_mxf8f6f4_e4m3_e4m3<kSub, 0>(acc_r[0], a0, a1, a2, a3, b0_0, b1_0, sfa_r, sfb0);
            mma_mxf8f6f4_e4m3_e4m3<kSub, 1>(acc_r[1], a0, a1, a2, a3, b0_1, b1_1, sfa_r, sfb0);
        }
        if constexpr (NB >= 4) {
            uint32_t b0_2, b1_2, b0_3, b1_3;
            ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, smem_u32(&s_x_cur[16 + ldm_b_m0][col_b]));
            mma_mxf8f6f4_e4m3_e4m3<kSub, 2>(acc_r[2], a0, a1, a2, a3, b0_2, b1_2, sfa_r, sfb0);
            mma_mxf8f6f4_e4m3_e4m3<kSub, 3>(acc_r[3], a0, a1, a2, a3, b0_3, b1_3, sfa_r, sfb0);
        }
        if constexpr (NB >= 8) {
            uint32_t b0_4, b1_4, b0_5, b1_5;
            ldmatrix_x4(b0_4, b1_4, b0_5, b1_5, smem_u32(&s_x_cur[32 + ldm_b_m0][col_b]));
            mma_mxf8f6f4_e4m3_e4m3<kSub, 0>(acc_r[4], a0, a1, a2, a3, b0_4, b1_4, sfa_r, sfb1);
            mma_mxf8f6f4_e4m3_e4m3<kSub, 1>(acc_r[5], a0, a1, a2, a3, b0_5, b1_5, sfa_r, sfb1);

            uint32_t b0_6, b1_6, b0_7, b1_7;
            ldmatrix_x4(b0_6, b1_6, b0_7, b1_7, smem_u32(&s_x_cur[48 + ldm_b_m0][col_b]));
            mma_mxf8f6f4_e4m3_e4m3<kSub, 2>(acc_r[6], a0, a1, a2, a3, b0_6, b1_6, sfa_r, sfb1);
            mma_mxf8f6f4_e4m3_e4m3<kSub, 3>(acc_r[7], a0, a1, a2, a3, b0_7, b1_7, sfa_r, sfb1);
        }
    }
}

template <int WARPS_N, int RN, int NB, int MIN_CTAS, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(WARPS_N * 32, (NB == 8 && MIN_CTAS > 2) ? 2 : MIN_CTAS)
mxfp8_gemm_mxf8_tc_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        bool l2_stream) {
    static_assert(NB == 1 || NB == 2 || NB == 4 || NB == 8, "NB must be in {1, 2, 4, 8}");
    constexpr int kWarps = WARPS_N;
    constexpr int kBlksPerStage = 4;  // 128 K-elements = 4 MXFP8 blocks per stage
    constexpr int kTileN = WARPS_N * RN * 16;
    constexpr int kXItems = kBlksPerStage * NB;
    constexpr int kXPerWarp = (kXItems + kWarps - 1) / kWarps;
    constexpr bool kPrefetchX = (kXPerWarp <= 2);

    // 1-stage per-warp XOR-swizzled weight staging (2 KB/warp, also reused for epilogue)
    // + 2-stage double-buffered XOR-swizzled E4M3 activations & packed UE8M0 scales.
    __shared__ alignas(16) uint4 s_w[kWarps][16][8];
    __shared__ alignas(16) uint4 s_x[2][NB * 8][8];
    __shared__ alignas(8) uint8_t s_xsf[2][kBlksPerStage][8][8];

    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const g = lane >> 2;  // 0..7
    int const t = lane & 3;   // 0..3

    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const pid_k = SPLIT_K_OUT ? static_cast<int>(blockIdx.y) : 0;
    // K % 128 == 0 guarantees num_blocks == (aligned_blks << 2).
    int const aligned_blks = num_blocks >> 2;
    int const b_start = SPLIT_K_OUT ? (((pid_k * aligned_blks) / split_k) << 2) : 0;
    int const b_end = SPLIT_K_OUT ? ((((pid_k + 1) * aligned_blks) / split_k) << 2) : num_blocks;
    int const num_stages = (b_end - b_start) >> 2;

    int const row_base = n0 + warp * (RN * 16) + g;
    int const wr_c0 = (2 * t) ^ g;
    int const wr_c1 = (2 * t + 1) ^ g;

    // Initialize s_xsf to 0x7f (1.0) BEFORE pdl_wait so unused NB lanes never see 0xFF (NaN).
    {
        uint32_t* xsf_u32 = reinterpret_cast<uint32_t*>(&s_xsf[0][0][0][0]);
        for (int i = tid; i < 128; i += kWarps * 32) {
            xsf_u32[i] = 0x7f7f7f7fu;
        }
        __syncthreads();
    }

    auto load_w_tile = [&](int b_base, int r, u32x8& w_lo, u32x8& w_hi) __attribute__((always_inline)) {
        int const r_lo = row_base + r * 16;
        int const r_hi = r_lo + 8;
        int64_t const blk_off = static_cast<int64_t>(b_base + t) * 32;
        w_lo = (r_lo < n) ? load_u32x8_w_nc(w + static_cast<int64_t>(r_lo) * w_stride + blk_off, l2_stream)
                          : zero_u32x8();
        w_hi = (r_hi < n) ? load_u32x8_w_nc(w + static_cast<int64_t>(r_hi) * w_stride + blk_off, l2_stream)
                          : zero_u32x8();
    };

    auto load_sfa_stage = [&](int b_base, uint32_t (&sfa)[RN]) __attribute__((always_inline)) {
        int const s_off = (t & 1) ? 8 : 0;
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            int const s_row = row_base + r * 16 + s_off;
            sfa[r] = (s_row < n)
                         ? load_u32_nc(w_scale + static_cast<int64_t>(s_row) * s_stride + b_base)
                         : 0x7f7f7f7fu;
        }
    };

    // Strict SM120 PDL pre-wait prefetch: ONLY static weight W(st=0, r=0) + scales SFA(st=0)!
    u32x8 w_lo_cur = zero_u32x8();
    u32x8 w_hi_cur = zero_u32x8();
    uint32_t sfa_cur[RN];
    if (num_stages > 0) {
        load_w_tile(b_start, 0, w_lo_cur, w_hi_cur);
        load_sfa_stage(b_start, sfa_cur);
    } else {
#pragma unroll
        for (int r = 0; r < RN; ++r) sfa_cur[r] = 0x7f7f7f7fu;
    }

    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][nb][i] = 0.0f;
        }
    }

    auto quant_x_to_slot = [&](int slot, int b_base) __attribute__((always_inline)) {
#pragma unroll
        for (int xi = 0; xi < kXPerWarp; ++xi) {
            int const item = warp + xi * kWarps;
            if (item < kXItems) {
                int const sub = item & 3;
                int const nb_i = item >> 2;
                int const bg = b_base + sub;
                int const m_row = g + 8 * nb_i;
                uint4 const raw = (m_row < rows)
                                      ? load_u32x4(x + static_cast<int64_t>(m_row) * x_stride +
                                                   static_cast<int64_t>(bg) * 32 + t * 8)
                                      : zero_uint4();
                uint2 q8;
                uint8_t sf_u8;
                bf16x8_to_mxfp8x8_blk32(raw, q8, sf_u8);
                int const col16 = (sub * 2 + (t >> 1)) ^ g;
                reinterpret_cast<uint2*>(&s_x[slot][m_row][col16])[t & 1] = q8;
                if (t == 0) {
                    s_xsf[slot][sub][g][nb_i] = sf_u8;
                }
            }
        }
    };

    if (num_stages > 0) {
        // Stage 0 inline BF16 -> MXFP8 activation quantization (post-pdl_wait).
        quant_x_to_slot(0, b_start);
        __syncthreads();

#pragma unroll 1
        for (int st = 0; st < num_stages; ++st) {
            if (st + 1 == num_stages) pdl_trigger(pdl);
            int const cur = st & 1;
            int const nxt = cur ^ 1;
            int const b_base = b_start + st * kBlksPerStage;
            int const b_next_base = b_base + kBlksPerStage;
            bool const has_nxt = (st + 1 < num_stages);

            // Optional low-register-count X prefetch when kXPerWarp <= 2.
            uint4 raw_x_nxt[kPrefetchX ? kXPerWarp : 1];
            if constexpr (kPrefetchX) {
                if (has_nxt) {
#pragma unroll
                    for (int xi = 0; xi < kXPerWarp; ++xi) {
                        int const item = warp + xi * kWarps;
                        if (item < kXItems) {
                            int const sub = item & 3;
                            int const nb_i = item >> 2;
                            int const bg = b_next_base + sub;
                            int const m_row = g + 8 * nb_i;
                            raw_x_nxt[xi] = (m_row < rows)
                                                ? load_u32x4(x + static_cast<int64_t>(m_row) * x_stride +
                                                             static_cast<int64_t>(bg) * 32 + t * 8)
                                                : zero_uint4();
                        }
                    }
                }
            }

            uint32_t sfa_nxt[RN];
            if (has_nxt) {
                load_sfa_stage(b_next_base, sfa_nxt);
            }

#pragma unroll
            for (int r = 0; r < RN; ++r) {
                // Stage current tile's 32B v8.b32 weights into XOR-swizzled per-warp SMEM (0 conflicts).
                s_w[warp][g][wr_c0] = make_uint4(
                    w_lo_cur.v[0], w_lo_cur.v[1], w_lo_cur.v[2], w_lo_cur.v[3]);
                s_w[warp][g][wr_c1] = make_uint4(
                    w_lo_cur.v[4], w_lo_cur.v[5], w_lo_cur.v[6], w_lo_cur.v[7]);
                s_w[warp][g + 8][wr_c0] = make_uint4(
                    w_hi_cur.v[0], w_hi_cur.v[1], w_hi_cur.v[2], w_hi_cur.v[3]);
                s_w[warp][g + 8][wr_c1] = make_uint4(
                    w_hi_cur.v[4], w_hi_cur.v[5], w_hi_cur.v[6], w_hi_cur.v[7]);
                __syncwarp();

                // Ring-prefetch next weight tile IMMEDIATELY so 32B HBM loads overlap with 4*NB MMAs!
                if constexpr (RN > 1) {
                    if (r + 1 < RN) {
                        load_w_tile(b_base, r + 1, w_lo_cur, w_hi_cur);
                    } else if (has_nxt) {
                        load_w_tile(b_next_base, 0, w_lo_cur, w_hi_cur);
                    }
                } else if (has_nxt) {
                    load_w_tile(b_next_base, 0, w_lo_cur, w_hi_cur);
                }

                // 4 consecutive block-32 native SM120 mxf8f6f4 Tensor Core steps (= 128 K).
                mma_mxf8_sub_tile<0, NB>(acc[r], s_w[warp], s_x[cur], s_xsf[cur], sfa_cur[r], lane, g);
                mma_mxf8_sub_tile<1, NB>(acc[r], s_w[warp], s_x[cur], s_xsf[cur], sfa_cur[r], lane, g);
                mma_mxf8_sub_tile<2, NB>(acc[r], s_w[warp], s_x[cur], s_xsf[cur], sfa_cur[r], lane, g);
                mma_mxf8_sub_tile<3, NB>(acc[r], s_w[warp], s_x[cur], s_xsf[cur], sfa_cur[r], lane, g);
                if constexpr (RN > 1) {
                    if (r + 1 < RN) __syncwarp();
                }
            }

            if (has_nxt) {
                if constexpr (kPrefetchX) {
#pragma unroll
                    for (int xi = 0; xi < kXPerWarp; ++xi) {
                        int const item = warp + xi * kWarps;
                        if (item < kXItems) {
                            int const sub = item & 3;
                            int const nb_i = item >> 2;
                            int const m_row = g + 8 * nb_i;
                            uint2 q8;
                            uint8_t sf_u8;
                            bf16x8_to_mxfp8x8_blk32(raw_x_nxt[xi], q8, sf_u8);
                            int const col16 = (sub * 2 + (t >> 1)) ^ g;
                            reinterpret_cast<uint2*>(&s_x[nxt][m_row][col16])[t & 1] = q8;
                            if (t == 0) {
                                s_xsf[nxt][sub][g][nb_i] = sf_u8;
                            }
                        }
                    }
                } else {
                    quant_x_to_slot(nxt, b_next_base);
                }
                __syncthreads();
#pragma unroll
                for (int r = 0; r < RN; ++r) {
                    sfa_cur[r] = sfa_nxt[r];
                }
            }
        }
    } else {
        pdl_trigger(pdl);
    }

    // Per-warp private SMEM epilogue transpose into dead s_w[warp] (2,048 B -> 0 __syncthreads()!)
    // Processes kPassNB in {1, 2} M-groups (8 or 16 rows) per pass -> 16 * 20 * 4B = 1,280 B <= 2,048 B.
    constexpr int kPadN = 20;
    constexpr int kPassNB = (NB >= 2) ? 2 : 1;
    constexpr int kPassRows = kPassNB * 8;
    constexpr int kTotalVecs = kPassRows * 4;  // 4 x float4 (or bf16x4) across 16 N-columns
    static_assert(kPassRows * kPadN * static_cast<int>(sizeof(float)) <= 16 * 8 * 16,
                  "mxfp8_gemm_mxf8_tc_kernel: epilogue pass must fit inside 2KB s_w[warp]");

    float* s_ep = reinterpret_cast<float*>(&s_w[warp][0][0]);
    bool const aligned_n = ((n & 3) == 0) && ((out_stride & 3) == 0);

#pragma unroll
    for (int r = 0; r < RN; ++r) {
        int const n_tile0 = n0 + (warp * RN + r) * 16;
        if (n_tile0 >= n) break;

#pragma unroll
        for (int pass_nb0 = 0; pass_nb0 < NB; pass_nb0 += kPassNB) {
            if (pass_nb0 * 8 >= rows) break;
            __syncwarp();
#pragma unroll
            for (int pnb = 0; pnb < kPassNB; ++pnb) {
                int const nb = pass_nb0 + pnb;
                int const col = pnb * 8 + t * 2;
                s_ep[col * kPadN + g] = acc[r][nb][0];
                s_ep[(col + 1) * kPadN + g] = acc[r][nb][1];
                s_ep[col * kPadN + g + 8] = acc[r][nb][2];
                s_ep[(col + 1) * kPadN + g + 8] = acc[r][nb][3];
            }
            __syncwarp();

#pragma unroll
            for (int idx = lane; idx < kTotalVecs; idx += 32) {
                int const lb = idx >> 2;
                int const rr = (idx & 3) * 4;
                int const batch = pass_nb0 * 8 + lb;
                int const n_idx = n_tile0 + rr;
                if (batch < rows && n_idx < n) {
                    float const* src = &s_ep[lb * kPadN + rr];
                    if constexpr (SPLIT_K_OUT) {
                        if (aligned_n && (n_idx + 3 < n)) {
                            *reinterpret_cast<float4*>(
                                reinterpret_cast<float*>(out) +
                                (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx) =
                                make_float4(src[0], src[1], src[2], src[3]);
                        } else {
                            for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                                reinterpret_cast<float*>(out)[
                                    (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx + j] =
                                    src[j];
                            }
                        }
                    } else {
                        if (!out_fp32 && aligned_n && (n_idx + 3 < n)) {
                            float const v0 = apply_clamped_relu2_if(
                                src[0] + load_bias_f32(bias, n_idx, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            float const v1 = apply_clamped_relu2_if(
                                src[1] + load_bias_f32(bias, n_idx + 1, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            float const v2 = apply_clamped_relu2_if(
                                src[2] + load_bias_f32(bias, n_idx + 2, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            float const v3 = apply_clamped_relu2_if(
                                src[3] + load_bias_f32(bias, n_idx + 3, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            __nv_bfloat162 const b0 = __floats2bfloat162_rn(v0, v1);
                            __nv_bfloat162 const b1 = __floats2bfloat162_rn(v2, v3);
                            *reinterpret_cast<uint2*>(
                                reinterpret_cast<bf16*>(out) +
                                static_cast<int64_t>(batch) * out_stride + n_idx) =
                                make_uint2(*reinterpret_cast<uint32_t const*>(&b0),
                                           *reinterpret_cast<uint32_t const*>(&b1));
                        } else {
                            for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                                float const v = apply_clamped_relu2_if(
                                    src[j] + load_bias_f32(bias, n_idx + j, bias_fp32),
                                    clamp_limit, inv_clamp_limit);
                                store_out(
                                    out, static_cast<int64_t>(batch) * out_stride + n_idx + j,
                                    v, out_fp32);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 2D: PRE-QUANTIZED 2-LAUNCH SM120 `mxf8f6f4` MXFP8 TC GEMM (M = 1..64)
// ============================================================================
//
// Eliminates redundant 128x-192x inline CTA BF16->MXFP8 quantization across CTAs:
//   Launch 1 (`mxfp8_quant_x_kernel`):
//     - PDL-enabled; quantizes `x [M, K]` BF16 -> contiguous `xq [M, K]` (E4M3, 32B aligned)
//       + `xsf [M, K/32]` (UE8M0, 4B aligned) into persistent L2-hot `g_ws.xq`/`g_ws.xsf`
//       (< 800 KB for M <= 64, K <= 12288) using exact `bf16x8_to_mxfp8x8_blk32`.
//     - Calls `pdl_trigger(pdl)` immediately after `pdl_wait(pdl)` so Launch 2 starts
//       prefetching static HBM weights `W[st=0]` + `SFA[st=0]` concurrently with X quant.
//   Launch 2 (`mxfp8_gemm_mxf8_preq_tc_kernel`):
//     - Zero inline BF16->FP8 conversion!
//     - Loads pre-quantized L2-warm `xq` with 32B `load_u32x8` (1 warp loads 8 rows x 128B
//       = 1024B in a single instruction, 0 bank conflicts on `STS.128`) and `xsf` with 4B
//       `uint32_t` loads (4 block-32 scales in one load).
//     - Double-buffered XOR-swizzled `s_x` + ring-prefetched 32B `load_u32x8_nc` weights +
//       per-warp private SMEM epilogue transpose (0 `__syncthreads()`) + fused bias &
//       NaN-safe BF16 `clamped_relu2`.
__global__ void __launch_bounds__(64) mxfp8_quant_x_kernel(
        bf16 const* __restrict__ x,
        uint8_t* __restrict__ xq,
        uint8_t* __restrict__ xsf,
        int64_t x_stride,
        int rows,
        int num_blocks,
        bool pdl) {
    int const m = static_cast<int>(blockIdx.y);
    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const q_id = lane >> 2;  // 0..7 (8 MXFP8 blocks per warp = 256 elements)
    int const t = lane & 3;      // 0..3 (8 BF16 -> 8 E4M3 per lane)
    int const b_base = (static_cast<int>(blockIdx.x) * 2 + warp) * 8;
    int const blk = b_base + q_id;
    int64_t const k = static_cast<int64_t>(num_blocks) * 32;

    pdl_wait(pdl);
    pdl_trigger(pdl);
    if (m >= rows) return;

    uint4 const raw = (blk < num_blocks)
                          ? load_u32x4(x + static_cast<int64_t>(m) * x_stride +
                                       static_cast<int64_t>(blk) * 32 + t * 8)
                          : zero_uint4();
    uint2 q8;
    uint8_t sf_u8;
    bf16x8_to_mxfp8x8_blk32(raw, q8, sf_u8);

    if (blk < num_blocks) {
        *reinterpret_cast<uint2*>(
            xq + static_cast<int64_t>(m) * k + static_cast<int64_t>(blk) * 32 + t * 8) = q8;
    }

    // Pack 4 consecutive UE8M0 block-32 scales into one 4B aligned store (num_blocks % 4 == 0).
    uint32_t const s_me = static_cast<uint32_t>(sf_u8);
    uint32_t const s1 = __shfl_sync(0xffffffffu, s_me, (lane + 4) & 31);
    uint32_t const s2 = __shfl_sync(0xffffffffu, s_me, (lane + 8) & 31);
    uint32_t const s3 = __shfl_sync(0xffffffffu, s_me, (lane + 12) & 31);
    if ((lane == 0 && b_base < num_blocks) || (lane == 16 && (b_base + 4) < num_blocks)) {
        int const sf_blk = b_base + (lane >> 2);
        uint32_t const packed4 = s_me | (s1 << 8) | (s2 << 16) | (s3 << 24);
        *reinterpret_cast<uint32_t*>(
            xsf + static_cast<int64_t>(m) * num_blocks + sf_blk) = packed4;
    }
}

template <int WARPS_N, int RN, int NB, int MIN_CTAS, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(WARPS_N * 32, (NB == 8 && MIN_CTAS > 2) ? 2 : MIN_CTAS)
mxfp8_gemm_mxf8_preq_tc_kernel(
        uint8_t const* __restrict__ xq,
        uint8_t const* __restrict__ xsf,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        bool l2_stream) {
    static_assert(NB == 1 || NB == 2 || NB == 4 || NB == 8, "NB must be in {1, 2, 4, 8}");
    constexpr int kWarps = WARPS_N;
    constexpr int kBlksPerStage = 4;  // 128 K-elements = 4 MXFP8 blocks per stage
    constexpr int kTileN = WARPS_N * RN * 16;
    constexpr int kNbPerWarp = (NB + kWarps - 1) / kWarps;
    constexpr bool kPrefetchX = (kNbPerWarp == 1);

    __shared__ alignas(16) uint4 s_w[kWarps][16][8];
    __shared__ alignas(16) uint4 s_x[2][NB * 8][8];
    __shared__ alignas(8) uint8_t s_xsf[2][kBlksPerStage][8][8];
    static_assert(sizeof(s_w) + sizeof(s_x) + sizeof(s_xsf) <= 45056,
                  "mxfp8_gemm_mxf8_preq_tc_kernel: SMEM exceeds 44 KB budget");

    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const g = lane >> 2;  // 0..7
    int const t = lane & 3;   // 0..3

    int const n0 = static_cast<int>(blockIdx.x) * kTileN;
    int const pid_k = SPLIT_K_OUT ? static_cast<int>(blockIdx.y) : 0;
    int const aligned_blks = num_blocks >> 2;
    int const b_start = SPLIT_K_OUT ? (((pid_k * aligned_blks) / split_k) << 2) : 0;
    int const b_end = SPLIT_K_OUT ? ((((pid_k + 1) * aligned_blks) / split_k) << 2) : num_blocks;
    int const num_stages = (b_end - b_start) >> 2;
    int64_t const xq_stride = static_cast<int64_t>(num_blocks) * 32;

    int const row_base = n0 + warp * (RN * 16) + g;
    int const wr_c0 = (2 * t) ^ g;
    int const wr_c1 = (2 * t + 1) ^ g;

    // Initialize s_xsf to 0x7f (1.0) BEFORE pdl_wait so unused NB lanes never see 0xFF (NaN).
    {
        uint32_t* xsf_u32 = reinterpret_cast<uint32_t*>(&s_xsf[0][0][0][0]);
        for (int i = tid; i < 128; i += kWarps * 32) {
            xsf_u32[i] = 0x7f7f7f7fu;
        }
        __syncthreads();
    }

    auto load_w_tile = [&](int b_base, int r, u32x8& w_lo, u32x8& w_hi) __attribute__((always_inline)) {
        int const r_lo = row_base + r * 16;
        int const r_hi = r_lo + 8;
        int64_t const blk_off = static_cast<int64_t>(b_base + t) * 32;
        w_lo = (r_lo < n) ? load_u32x8_w_nc(w + static_cast<int64_t>(r_lo) * w_stride + blk_off, l2_stream)
                          : zero_u32x8();
        w_hi = (r_hi < n) ? load_u32x8_w_nc(w + static_cast<int64_t>(r_hi) * w_stride + blk_off, l2_stream)
                          : zero_u32x8();
    };

    auto load_sfa_stage = [&](int b_base, uint32_t (&sfa)[RN]) __attribute__((always_inline)) {
        int const s_off = (t & 1) ? 8 : 0;
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            int const s_row = row_base + r * 16 + s_off;
            sfa[r] = (s_row < n)
                         ? load_u32_nc(w_scale + static_cast<int64_t>(s_row) * s_stride + b_base)
                         : 0x7f7f7f7fu;
        }
    };

    // Strict SM120 PDL pre-wait prefetch: ONLY static weight W(st=0, r=0) + scales SFA(st=0)!
    // Overlaps HBM weight fetch with concurrent `mxfp8_quant_x_kernel` activation quantization.
    u32x8 w_lo_cur = zero_u32x8();
    u32x8 w_hi_cur = zero_u32x8();
    uint32_t sfa_cur[RN];
    if (num_stages > 0) {
        load_w_tile(b_start, 0, w_lo_cur, w_hi_cur);
        load_sfa_stage(b_start, sfa_cur);
    } else {
#pragma unroll
        for (int r = 0; r < RN; ++r) sfa_cur[r] = 0x7f7f7f7fu;
    }

    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][nb][i] = 0.0f;
        }
    }

    auto load_x_to_slot = [&](int slot, int b_base) __attribute__((always_inline)) {
        int64_t const blk_off = static_cast<int64_t>(b_base + t) * 32;
#pragma unroll
        for (int xi = 0; xi < kNbPerWarp; ++xi) {
            int const nb_i = warp + xi * kWarps;
            if (nb_i < NB) {
                int const m_row = g + 8 * nb_i;
                u32x8 const xv = (m_row < rows)
                                     ? load_u32x8(xq + static_cast<int64_t>(m_row) * xq_stride + blk_off)
                                     : zero_u32x8();
                s_x[slot][m_row][wr_c0] = make_uint4(xv.v[0], xv.v[1], xv.v[2], xv.v[3]);
                s_x[slot][m_row][wr_c1] = make_uint4(xv.v[4], xv.v[5], xv.v[6], xv.v[7]);
                if (t == 0) {
                    uint32_t const sf4 =
                        (m_row < rows)
                            ? *reinterpret_cast<uint32_t const*>(
                                  xsf + static_cast<int64_t>(m_row) * num_blocks + b_base)
                            : 0x7f7f7f7fu;
                    s_xsf[slot][0][g][nb_i] = static_cast<uint8_t>(sf4 & 0xffu);
                    s_xsf[slot][1][g][nb_i] = static_cast<uint8_t>((sf4 >> 8) & 0xffu);
                    s_xsf[slot][2][g][nb_i] = static_cast<uint8_t>((sf4 >> 16) & 0xffu);
                    s_xsf[slot][3][g][nb_i] = static_cast<uint8_t>((sf4 >> 24) & 0xffu);
                }
            }
        }
    };

    if (num_stages > 0) {
        load_x_to_slot(0, b_start);
        __syncthreads();

#pragma unroll 1
        for (int st = 0; st < num_stages; ++st) {
            if (st + 1 == num_stages) pdl_trigger(pdl);
            int const cur = st & 1;
            int const nxt = cur ^ 1;
            int const b_base = b_start + st * kBlksPerStage;
            int const b_next_base = b_base + kBlksPerStage;
            bool const has_nxt = (st + 1 < num_stages);

            // Low-register-count prefetch of next L2-hot xq/xsf stage when kNbPerWarp == 1.
            u32x8 xq_nxt = zero_u32x8();
            uint32_t sf4_nxt = 0x7f7f7f7fu;
            if constexpr (kPrefetchX) {
                if (has_nxt && warp < NB) {
                    int const m_row = g + 8 * warp;
                    if (m_row < rows) {
                        xq_nxt = load_u32x8(
                            xq + static_cast<int64_t>(m_row) * xq_stride +
                            static_cast<int64_t>(b_next_base + t) * 32);
                        if (t == 0) {
                            sf4_nxt = *reinterpret_cast<uint32_t const*>(
                                xsf + static_cast<int64_t>(m_row) * num_blocks + b_next_base);
                        }
                    }
                }
            }

            uint32_t sfa_nxt[RN];
            if (has_nxt) {
                load_sfa_stage(b_next_base, sfa_nxt);
            }

#pragma unroll
            for (int r = 0; r < RN; ++r) {
                s_w[warp][g][wr_c0] = make_uint4(
                    w_lo_cur.v[0], w_lo_cur.v[1], w_lo_cur.v[2], w_lo_cur.v[3]);
                s_w[warp][g][wr_c1] = make_uint4(
                    w_lo_cur.v[4], w_lo_cur.v[5], w_lo_cur.v[6], w_lo_cur.v[7]);
                s_w[warp][g + 8][wr_c0] = make_uint4(
                    w_hi_cur.v[0], w_hi_cur.v[1], w_hi_cur.v[2], w_hi_cur.v[3]);
                s_w[warp][g + 8][wr_c1] = make_uint4(
                    w_hi_cur.v[4], w_hi_cur.v[5], w_hi_cur.v[6], w_hi_cur.v[7]);
                __syncwarp();

                if constexpr (RN > 1) {
                    if (r + 1 < RN) {
                        load_w_tile(b_base, r + 1, w_lo_cur, w_hi_cur);
                    } else if (has_nxt) {
                        load_w_tile(b_next_base, 0, w_lo_cur, w_hi_cur);
                    }
                } else if (has_nxt) {
                    load_w_tile(b_next_base, 0, w_lo_cur, w_hi_cur);
                }

                mma_mxf8_sub_tile<0, NB>(acc[r], s_w[warp], s_x[cur], s_xsf[cur], sfa_cur[r], lane, g);
                mma_mxf8_sub_tile<1, NB>(acc[r], s_w[warp], s_x[cur], s_xsf[cur], sfa_cur[r], lane, g);
                mma_mxf8_sub_tile<2, NB>(acc[r], s_w[warp], s_x[cur], s_xsf[cur], sfa_cur[r], lane, g);
                mma_mxf8_sub_tile<3, NB>(acc[r], s_w[warp], s_x[cur], s_xsf[cur], sfa_cur[r], lane, g);
                if constexpr (RN > 1) {
                    if (r + 1 < RN) __syncwarp();
                }
            }

            if (has_nxt) {
                if constexpr (kPrefetchX) {
                    if (warp < NB) {
                        int const m_row = g + 8 * warp;
                        s_x[nxt][m_row][wr_c0] = make_uint4(
                            xq_nxt.v[0], xq_nxt.v[1], xq_nxt.v[2], xq_nxt.v[3]);
                        s_x[nxt][m_row][wr_c1] = make_uint4(
                            xq_nxt.v[4], xq_nxt.v[5], xq_nxt.v[6], xq_nxt.v[7]);
                        if (t == 0) {
                            s_xsf[nxt][0][g][warp] = static_cast<uint8_t>(sf4_nxt & 0xffu);
                            s_xsf[nxt][1][g][warp] = static_cast<uint8_t>((sf4_nxt >> 8) & 0xffu);
                            s_xsf[nxt][2][g][warp] = static_cast<uint8_t>((sf4_nxt >> 16) & 0xffu);
                            s_xsf[nxt][3][g][warp] = static_cast<uint8_t>((sf4_nxt >> 24) & 0xffu);
                        }
                    }
                } else {
                    load_x_to_slot(nxt, b_next_base);
                }
                __syncthreads();
#pragma unroll
                for (int r = 0; r < RN; ++r) {
                    sfa_cur[r] = sfa_nxt[r];
                }
            }
        }
    } else {
        pdl_trigger(pdl);
    }

    // Per-warp private SMEM epilogue transpose into dead s_w[warp] (0 __syncthreads()).
    constexpr int kPadN = 20;
    constexpr int kPassNB = (NB >= 2) ? 2 : 1;
    constexpr int kPassRows = kPassNB * 8;
    constexpr int kTotalVecs = kPassRows * 4;
    static_assert(kPassRows * kPadN * static_cast<int>(sizeof(float)) <= 16 * 8 * 16,
                  "mxfp8_gemm_mxf8_preq_tc_kernel: epilogue pass must fit inside 2KB s_w[warp]");

    float* s_ep = reinterpret_cast<float*>(&s_w[warp][0][0]);
    bool const aligned_n = ((n & 3) == 0) && ((out_stride & 3) == 0);

#pragma unroll
    for (int r = 0; r < RN; ++r) {
        int const n_tile0 = n0 + (warp * RN + r) * 16;
        if (n_tile0 >= n) break;

#pragma unroll
        for (int pass_nb0 = 0; pass_nb0 < NB; pass_nb0 += kPassNB) {
            if (pass_nb0 * 8 >= rows) break;
            __syncwarp();
#pragma unroll
            for (int pnb = 0; pnb < kPassNB; ++pnb) {
                int const nb = pass_nb0 + pnb;
                int const col = pnb * 8 + t * 2;
                s_ep[col * kPadN + g] = acc[r][nb][0];
                s_ep[(col + 1) * kPadN + g] = acc[r][nb][1];
                s_ep[col * kPadN + g + 8] = acc[r][nb][2];
                s_ep[(col + 1) * kPadN + g + 8] = acc[r][nb][3];
            }
            __syncwarp();

#pragma unroll
            for (int idx = lane; idx < kTotalVecs; idx += 32) {
                int const lb = idx >> 2;
                int const rr = (idx & 3) * 4;
                int const batch = pass_nb0 * 8 + lb;
                int const n_idx = n_tile0 + rr;
                if (batch < rows && n_idx < n) {
                    float const* src = &s_ep[lb * kPadN + rr];
                    if constexpr (SPLIT_K_OUT) {
                        if (aligned_n && (n_idx + 3 < n)) {
                            *reinterpret_cast<float4*>(
                                reinterpret_cast<float*>(out) +
                                (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx) =
                                make_float4(src[0], src[1], src[2], src[3]);
                        } else {
                            for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                                reinterpret_cast<float*>(out)[
                                    (static_cast<int64_t>(pid_k) * rows + batch) * n + n_idx + j] =
                                    src[j];
                            }
                        }
                    } else {
                        if (!out_fp32 && aligned_n && (n_idx + 3 < n)) {
                            float const v0 = apply_clamped_relu2_if(
                                src[0] + load_bias_f32(bias, n_idx, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            float const v1 = apply_clamped_relu2_if(
                                src[1] + load_bias_f32(bias, n_idx + 1, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            float const v2 = apply_clamped_relu2_if(
                                src[2] + load_bias_f32(bias, n_idx + 2, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            float const v3 = apply_clamped_relu2_if(
                                src[3] + load_bias_f32(bias, n_idx + 3, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            __nv_bfloat162 const b0 = __floats2bfloat162_rn(v0, v1);
                            __nv_bfloat162 const b1 = __floats2bfloat162_rn(v2, v3);
                            *reinterpret_cast<uint2*>(
                                reinterpret_cast<bf16*>(out) +
                                static_cast<int64_t>(batch) * out_stride + n_idx) =
                                make_uint2(*reinterpret_cast<uint32_t const*>(&b0),
                                           *reinterpret_cast<uint32_t const*>(&b1));
                        } else {
                            for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                                float const v = apply_clamped_relu2_if(
                                    src[j] + load_bias_f32(bias, n_idx + j, bias_fp32),
                                    clamp_limit, inv_clamp_limit);
                                store_out(
                                    out, static_cast<int64_t>(batch) * out_stride + n_idx + j,
                                    v, out_fp32);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 3: VECTORIZED DETERMINISTIC 2D PDL SPLIT-K REDUCTION (ZERO ATOMICS)
// ============================================================================
template <int SPLIT_K, bool FAST_NO_BIAS_BF16>
__global__ void __launch_bounds__(128) mxfp8_gemv_splitk_reduce_kernel(
        float const* __restrict__ partials,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t out_stride,
        int rows,
        int n,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    int const m = static_cast<int>(blockIdx.y);
    int const n4 = (static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x)) * 4;
    bool const active = (m < rows && n4 < n);
    bool const vec_ok = active && ((n & 3) == 0) && (n4 + 3 < n);
    int64_t const total = static_cast<int64_t>(rows) * n;
    int64_t const base_off = static_cast<int64_t>(m) * n + n4;

    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if constexpr (!FAST_NO_BIAS_BF16) {
        if (active && bias != nullptr) {
            b0 = load_bias_f32(bias, n4, bias_fp32);
            if (n4 + 1 < n) b1 = load_bias_f32(bias, n4 + 1, bias_fp32);
            if (n4 + 2 < n) b2 = load_bias_f32(bias, n4 + 2, bias_fp32);
            if (n4 + 3 < n) b3 = load_bias_f32(bias, n4 + 3, bias_fp32);
        }
    }

    pdl_wait(pdl);
    pdl_trigger(pdl);
    if (!active) return;

    if (vec_ok) {
        float4 sum = reinterpret_cast<float4 const*>(partials + base_off)[0];
#pragma unroll
        for (int s = 1; s < SPLIT_K; ++s) {
            float4 const v =
                reinterpret_cast<float4 const*>(partials + static_cast<int64_t>(s) * total + base_off)[0];
            sum.x = __fadd_rn(sum.x, v.x);
            sum.y = __fadd_rn(sum.y, v.y);
            sum.z = __fadd_rn(sum.z, v.z);
            sum.w = __fadd_rn(sum.w, v.w);
        }
        if constexpr (FAST_NO_BIAS_BF16) {
            if ((out_stride & 3) == 0) {
                __nv_bfloat162 const p0 = __floats2bfloat162_rn(sum.x, sum.y);
                __nv_bfloat162 const p1 = __floats2bfloat162_rn(sum.z, sum.w);
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<bf16*>(out) + static_cast<int64_t>(m) * out_stride + n4) =
                    make_uint2(*reinterpret_cast<uint32_t const*>(&p0),
                               *reinterpret_cast<uint32_t const*>(&p1));
            } else {
                int64_t const dst = static_cast<int64_t>(m) * out_stride + n4;
                bf16* dst_p = reinterpret_cast<bf16*>(out) + dst;
                dst_p[0] = __float2bfloat16_rn(sum.x);
                dst_p[1] = __float2bfloat16_rn(sum.y);
                dst_p[2] = __float2bfloat16_rn(sum.z);
                dst_p[3] = __float2bfloat16_rn(sum.w);
            }
        } else {
            sum.x = apply_clamped_relu2_if(sum.x + b0, clamp_limit, inv_clamp_limit);
            sum.y = apply_clamped_relu2_if(sum.y + b1, clamp_limit, inv_clamp_limit);
            sum.z = apply_clamped_relu2_if(sum.z + b2, clamp_limit, inv_clamp_limit);
            sum.w = apply_clamped_relu2_if(sum.w + b3, clamp_limit, inv_clamp_limit);
            if (!out_fp32 && ((out_stride & 3) == 0)) {
                __nv_bfloat162 const p0 = __floats2bfloat162_rn(sum.x, sum.y);
                __nv_bfloat162 const p1 = __floats2bfloat162_rn(sum.z, sum.w);
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<bf16*>(out) + static_cast<int64_t>(m) * out_stride + n4) =
                    make_uint2(*reinterpret_cast<uint32_t const*>(&p0),
                               *reinterpret_cast<uint32_t const*>(&p1));
            } else {
                int64_t const dst = static_cast<int64_t>(m) * out_stride + n4;
                store_out(out, dst, sum.x, out_fp32);
                store_out(out, dst + 1, sum.y, out_fp32);
                store_out(out, dst + 2, sum.z, out_fp32);
                store_out(out, dst + 3, sum.w, out_fp32);
            }
        }
    } else {
        for (int j = 0; j < 4 && (n4 + j) < n; ++j) {
            float sum = partials[base_off + j];
#pragma unroll
            for (int s = 1; s < SPLIT_K; ++s) {
                sum = __fadd_rn(sum, partials[static_cast<int64_t>(s) * total + base_off + j]);
            }
            if constexpr (FAST_NO_BIAS_BF16) {
                reinterpret_cast<bf16*>(out)[static_cast<int64_t>(m) * out_stride + n4 + j] =
                    __float2bfloat16_rn(sum);
            } else {
                float const bv = (j == 0) ? b0 : ((j == 1) ? b1 : ((j == 2) ? b2 : b3));
                float const v = apply_clamped_relu2_if(sum + bv, clamp_limit, inv_clamp_limit);
                store_out(out, static_cast<int64_t>(m) * out_stride + n4 + j, v, out_fp32);
            }
        }
    }
}

template <int SPLIT_K>
inline void launch_splitk_reduce_t(
        cudaStream_t stream,
        dim3 grid,
        float const* partials,
        void const* bias,
        void* out,
        int64_t out_stride,
        int rows,
        int n,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    if (bias == nullptr && !out_fp32 && clamp_limit <= 0.0f) {
        launch_pdl(
            stream, grid, dim3(128), pdl, mxfp8_gemv_splitk_reduce_kernel<SPLIT_K, true>,
            partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            0.0f, 0.0f);
    } else {
        launch_pdl(
            stream, grid, dim3(128), pdl, mxfp8_gemv_splitk_reduce_kernel<SPLIT_K, false>,
            partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    }
}

inline void launch_splitk_reduce(
        cudaStream_t stream,
        float const* partials,
        void const* bias,
        void* out,
        int64_t out_stride,
        int rows,
        int n,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    dim3 const grid((n + 511) / 512, rows);
    if (split_k == 2) {
        launch_splitk_reduce_t<2>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else if (split_k == 3) {
        launch_splitk_reduce_t<3>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else if (split_k == 4) {
        launch_splitk_reduce_t<4>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else if (split_k == 5) {
        launch_splitk_reduce_t<5>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else if (split_k == 6) {
        launch_splitk_reduce_t<6>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else if (split_k == 7) {
        launch_splitk_reduce_t<7>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else if (split_k == 8) {
        launch_splitk_reduce_t<8>(
            stream, grid, partials, bias, out, out_stride, rows, n, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else {
        TORCH_CHECK(false, "mxfp8_w8a16_gemv: unsupported split_k=", split_k);
    }
}

constexpr int64_t kDefaultPreQMaxK = 16384;
constexpr int64_t kDefaultPreQBytes = static_cast<int64_t>(kMaxRows) * kDefaultPreQMaxK;
constexpr int64_t kDefaultPreQSFBytes = static_cast<int64_t>(kMaxRows) * (kDefaultPreQMaxK / 32);

struct Workspace {
    at::Tensor buf;
    int64_t cap_elems = 0;
    at::Tensor xq;
    int64_t cap_xq_bytes = 0;
    at::Tensor xsf;
    int64_t cap_xsf_bytes = 0;
};

static Workspace g_ws;

inline bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) return false;
    return st != cudaStreamCaptureStatusNone;
}

inline void ensure_preq_ws_uncaptured(
        const at::Tensor& like, int64_t need_xq_bytes, int64_t need_xsf_bytes) {
    int64_t const cap_xq = std::max<int64_t>({need_xq_bytes, g_ws.cap_xq_bytes, kDefaultPreQBytes});
    if (!g_ws.xq.defined() || g_ws.xq.device() != like.device() || g_ws.cap_xq_bytes < cap_xq) {
        g_ws.xq = at::empty({cap_xq}, like.options().dtype(at::kByte));
        g_ws.cap_xq_bytes = cap_xq;
    }
    int64_t const cap_xsf =
        std::max<int64_t>({need_xsf_bytes, g_ws.cap_xsf_bytes, kDefaultPreQSFBytes});
    if (!g_ws.xsf.defined() || g_ws.xsf.device() != like.device() || g_ws.cap_xsf_bytes < cap_xsf) {
        g_ws.xsf = at::empty({cap_xsf}, like.options().dtype(at::kByte));
        g_ws.cap_xsf_bytes = cap_xsf;
    }
}

inline float* try_get_ws(const at::Tensor& like, cudaStream_t stream, int64_t need_elems) {
    if (g_ws.buf.defined() && g_ws.buf.device() == like.device() && g_ws.cap_elems >= need_elems) {
        return g_ws.buf.data_ptr<float>();
    }
    if (stream_is_capturing(stream)) {
        return nullptr;
    }
    int64_t const cap = std::max<int64_t>({need_elems, g_ws.cap_elems, 1LL << 23});
    g_ws.buf = at::empty({cap}, like.options().dtype(at::kFloat));
    g_ws.cap_elems = cap;
    ensure_preq_ws_uncaptured(like, kDefaultPreQBytes, kDefaultPreQSFBytes);
    return g_ws.buf.data_ptr<float>();
}

inline bool try_get_preq_ws(
        const at::Tensor& like,
        cudaStream_t stream,
        int64_t need_xq_bytes,
        int64_t need_xsf_bytes,
        uint8_t*& xq_ptr,
        uint8_t*& xsf_ptr) {
    if (g_ws.xq.defined() && g_ws.xsf.defined() &&
        g_ws.xq.device() == like.device() && g_ws.xsf.device() == like.device() &&
        g_ws.cap_xq_bytes >= need_xq_bytes && g_ws.cap_xsf_bytes >= need_xsf_bytes) {
        xq_ptr = g_ws.xq.data_ptr<uint8_t>();
        xsf_ptr = g_ws.xsf.data_ptr<uint8_t>();
        return ((reinterpret_cast<uintptr_t>(xq_ptr) & 31u) == 0u) &&
               ((reinterpret_cast<uintptr_t>(xsf_ptr) & 3u) == 0u);
    }
    if (stream_is_capturing(stream)) {
        xq_ptr = nullptr;
        xsf_ptr = nullptr;
        return false;
    }
    ensure_preq_ws_uncaptured(like, need_xq_bytes, need_xsf_bytes);
    xq_ptr = g_ws.xq.data_ptr<uint8_t>();
    xsf_ptr = g_ws.xsf.data_ptr<uint8_t>();
    return ((reinterpret_cast<uintptr_t>(xq_ptr) & 31u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(xsf_ptr) & 3u) == 0u);
}

inline at::Tensor resolve_out_tensor(
        const at::Tensor& x, const c10::optional<at::Tensor>& out, int m, int n) {
    if (!out.has_value() || !out.value().defined()) {
        return at::empty({m, n}, x.options().dtype(at::kBFloat16));
    }
    at::Tensor y = out.value();
    TORCH_CHECK(y.is_cuda() && y.device() == x.device(), "mxfp8_w8a16_gemv: out device mismatch");
    TORCH_CHECK(y.dim() == 2 && y.size(0) == m && y.size(1) == n,
                "mxfp8_w8a16_gemv: out shape mismatch");
    TORCH_CHECK(y.stride(1) == 1, "mxfp8_w8a16_gemv: out must be row-contiguous");
    TORCH_CHECK(y.scalar_type() == at::kBFloat16 || y.scalar_type() == at::kFloat,
                "mxfp8_w8a16_gemv: out must be bfloat16 or float32");
    return y;
}

// ============================================================================
// HOST LAUNCH & DISPATCH HELPERS (FMA + TENSOR-CORE)
// ============================================================================

template <int M_CAP, int WARPS, int RPW>
inline void launch_fma(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    int const blocks = (n + WARPS * RPW - 1) / (WARPS * RPW);
    bool const l2_stream = l2_stream_enabled();
    if (split_k > 1 && num_blocks >= split_k * 32) {
        float* ws_buf = try_get_ws(x, stream, static_cast<int64_t>(split_k) * m * n);
        if (ws_buf != nullptr) {
            bool const et = (blocks * split_k <= single_wave_cta_limit(WARPS * 32));
            launch_pdl(
                stream, dim3(blocks, split_k), dim3(WARPS * 32), pdl,
                mxfp8_gemv_fma_kernel<M_CAP, WARPS, RPW, true>,
                x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                xs, ws, ss, os, m, n, num_blocks, split_k, bias_fp32, pdl, et, out_fp32,
                0.0f, 0.0f, l2_stream);
            launch_splitk_reduce(
                stream, ws_buf, bias_ptr, out_ptr, os, m, n, split_k, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
    }
    bool const et = (blocks <= single_wave_cta_limit(WARPS * 32));
    launch_pdl(
        stream, dim3(blocks), dim3(WARPS * 32), pdl,
        mxfp8_gemv_fma_kernel<M_CAP, WARPS, RPW, false>,
        x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
        xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, et, out_fp32,
        clamp_limit, inv_clamp_limit, l2_stream);
}

template <int M_CAP>
inline void dispatch_fma(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        int64_t fma_subvar) {
    // fma_subvar:
    //   0: auto (188-SM Cold-L2 calibrated)
    //   1: WARPS=4, RPW=1, SK=1
    //   2: WARPS=4, RPW=2, SK=1
    //   3: WARPS=4, RPW=4, SK=1 (M_CAP==1 only, else RPW=2)
    //   4: WARPS=2, RPW=1, SK=1
    //   5: WARPS=4, RPW=1, SK=2
    //   6: WARPS=4, RPW=1, SK=3
    //   7: WARPS=2, RPW=1, SK=2
    if (fma_subvar == 4 || (fma_subvar == 0 && M_CAP == 1 && n <= 1536)) {
        // Skinny N at M==1 (e.g. 768x3072 -> 384 CTAs = 2.04 CTAs/SM, single launch).
        launch_fma<M_CAP, 2, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (fma_subvar == 5) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (fma_subvar == 6) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (fma_subvar == 7) {
        launch_fma<M_CAP, 2, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (fma_subvar == 1) {
        launch_fma<M_CAP, 4, 1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (fma_subvar == 2) {
        launch_fma<M_CAP, 4, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (fma_subvar == 3) {
        if constexpr (M_CAP == 1) {
            launch_fma<1, 4, 4>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_fma<M_CAP, 4, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
        return;
    }

    // Auto (fma_subvar == 0) — 208 MiB Cold-L2 calibrated on RTX PRO 6000 (188 SMs):
    if constexpr (M_CAP == 1) {
        if (n > 24576) {
            launch_fma<1, 4, 4>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else if (n > 6144) {
            launch_fma<1, 4, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_fma<1, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
    } else if constexpr (M_CAP == 2) {
        if (n <= 1536 && num_blocks >= 96) {
            // Skinny N (e.g. fc1_latent 768x3072): single-launch WARPS=2 SK=1 (384 CTAs, 0 split-K reduce!).
            launch_fma<2, 2, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else if (n <= 3072 && num_blocks >= 128) {
            // Long-K medium-N (e.g. 3072x4096 1.38x, 3072x12288 1.56x vs b12x!)
            launch_fma<2, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else if (n > 6144) {
            launch_fma<2, 4, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_fma<2, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
    } else if constexpr (M_CAP <= 4) {
        if (n <= 1536 && num_blocks >= 96) {
            // Skinny N (e.g. fc1_latent 768x3072): single-launch WARPS=2 SK=1 (384 CTAs, 0 split-K reduce!).
            launch_fma<M_CAP, 2, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else if (n <= 3072 && num_blocks >= 256) {
            // Very long K (e.g. 3072x12288): SK=3 gives 1.17x vs b12x!
            launch_fma<M_CAP, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else if (n > 6144) {
            launch_fma<M_CAP, 4, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_fma<M_CAP, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
    } else {
        if (n <= 1536) {
            launch_fma<M_CAP, 2, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_fma<M_CAP, 4, 1>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
    }
}

inline void dispatch_fma_any_m(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        int64_t fma_subvar) {
    if (m == 1) {
        dispatch_fma<1>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, fma_subvar);
    } else if (m == 2) {
        dispatch_fma<2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, fma_subvar);
    } else if (m <= 4) {
        dispatch_fma<4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, fma_subvar);
    } else if (m <= 6) {
        dispatch_fma<6>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, fma_subvar);
    } else if (m <= 8) {
        dispatch_fma<8>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, fma_subvar);
    } else {
        // Explicit force-FMA benchmark mode for M > 8: run 8-row slices.
        for (int m0 = 0; m0 < m; m0 += 8) {
            int const chunk = std::min(8, m - m0);
            bf16 const* x_sl = x_ptr + static_cast<int64_t>(m0) * xs;
            void* out_sl = out_fp32
                               ? static_cast<void*>(reinterpret_cast<float*>(out_ptr) + static_cast<int64_t>(m0) * os)
                               : static_cast<void*>(reinterpret_cast<bf16*>(out_ptr) + static_cast<int64_t>(m0) * os);
            dispatch_fma<8>(
                x, stream, x_sl, w_ptr, s_ptr, bias_ptr, out_sl,
                xs, ws, ss, os, chunk, n, num_blocks, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit, fma_subvar);
        }
    }
}

template <int KS, int RN, bool HALF_N, bool ALLOW_SPLIT_K>
inline void launch_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    constexpr int TW = HALF_N ? 8 : 16;
    constexpr int kTileN = RN * TW;
    int const blocks = (n + kTileN - 1) / kTileN;

    if constexpr (ALLOW_SPLIT_K) {
        if (split_k > 1 && num_blocks >= split_k * KS) {
            float* ws_buf = try_get_ws(x, stream, static_cast<int64_t>(split_k) * m * n);
            if (ws_buf != nullptr) {
                bool const et = (blocks * split_k <= single_wave_cta_limit(KS * 32));
                if (m <= 8) {
                    launch_pdl(
                        stream, dim3(blocks, split_k), dim3(KS * 32), pdl,
                        mxfp8_gemv_tc_kernel<KS, RN, 1, HALF_N, true>,
                        x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                        xs, ws, ss, os, m, n, num_blocks, split_k, bias_fp32, pdl, et, out_fp32,
                        0.0f, 0.0f);
                } else {
                    launch_pdl(
                        stream, dim3(blocks, split_k), dim3(KS * 32), pdl,
                        mxfp8_gemv_tc_kernel<KS, RN, 2, HALF_N, true>,
                        x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                        xs, ws, ss, os, m, n, num_blocks, split_k, bias_fp32, pdl, et, out_fp32,
                        0.0f, 0.0f);
                }
                launch_splitk_reduce(
                    stream, ws_buf, bias_ptr, out_ptr, os, m, n, split_k,
                    bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
                return;
            }
        }
    }

    bool const et = (blocks <= single_wave_cta_limit(KS * 32));
    if (m <= 8) {
        launch_pdl(
            stream, dim3(blocks), dim3(KS * 32), pdl,
            mxfp8_gemv_tc_kernel<KS, RN, 1, HALF_N, false>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, et, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else {
        launch_pdl(
            stream, dim3(blocks), dim3(KS * 32), pdl,
            mxfp8_gemv_tc_kernel<KS, RN, 2, HALF_N, false>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, et, out_fp32,
            clamp_limit, inv_clamp_limit);
    }
}

template <int WARPS_N, int RN, int MIN_CTAS>
inline void launch_wide_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    constexpr int kTileN = WARPS_N * RN * 16;
    int const blocks = (n + kTileN - 1) / kTileN;
    int const threads = WARPS_N * 32;
    int const aligned_blks = num_blocks >> 2;
    // Clamp split_k safely if K is small so every split has >= 4 blocks (1 stage).
    int eff_sk = split_k;
    while (eff_sk > 1 && aligned_blks < eff_sk) {
        eff_sk = (eff_sk == 8) ? 4 : ((eff_sk == 6) ? 3 : ((eff_sk == 4) ? 2 : 1));
    }
    if (eff_sk > 1) {
        float* ws_buf = try_get_ws(x, stream, static_cast<int64_t>(eff_sk) * m * n);
        if (ws_buf != nullptr) {
            if (m <= 8) {
                launch_pdl(
                    stream, dim3(blocks, eff_sk), dim3(threads), pdl,
                    mxfp8_gemv_wide_tc_kernel<WARPS_N, RN, 1, MIN_CTAS, true>,
                    x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                    xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
                    0.0f, 0.0f);
            } else {
                launch_pdl(
                    stream, dim3(blocks, eff_sk), dim3(threads), pdl,
                    mxfp8_gemv_wide_tc_kernel<WARPS_N, RN, 2, MIN_CTAS, true>,
                    x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                    xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
                    0.0f, 0.0f);
            }
            launch_splitk_reduce(
                stream, ws_buf, bias_ptr, out_ptr, os, m, n, eff_sk, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
    }
    if (m <= 8) {
        launch_pdl(
            stream, dim3(blocks), dim3(threads), pdl,
            mxfp8_gemv_wide_tc_kernel<WARPS_N, RN, 1, MIN_CTAS, false>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else {
        launch_pdl(
            stream, dim3(blocks), dim3(threads), pdl,
            mxfp8_gemv_wide_tc_kernel<WARPS_N, RN, 2, MIN_CTAS, false>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    }
}

inline void dispatch_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        int64_t variant) {
    // Explicit TC geometry overrides for Cold-L2 benchmarking (variant 10..29):
    if (variant == 10) {
        launch_tc<8, 1, true, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 11) {
        launch_tc<8, 1, true, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 12) {
        launch_tc<4, 1, true, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 13) {
        launch_tc<8, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 14) {
        launch_tc<4, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 15) {
        launch_tc<8, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 16) {
        launch_tc<4, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 17) {
        launch_tc<4, 1, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 18) {
        launch_tc<8, 2, false, false>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 19) {
        launch_tc<4, 2, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 20) {
        launch_tc<4, 2, false, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 21) {
        launch_wide_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 22) {
        launch_wide_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 23) {
        launch_wide_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 24) {
        launch_wide_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 25) {
        launch_wide_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 26) {
        launch_wide_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 27) {
        launch_wide_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 28) {
        launch_wide_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 29) {
        launch_wide_tc<4, 2, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }

    // 208 MiB Cold-L2 calibrated SM120 (188-SM) TC geometry selection vs end-to-end
    // FlashInfer mxfp8_quantize + b12x W8A8:
    //   - Skinny N <= 1024 (e.g. fc1_latent 768x3072): BF16 TC (v15 KS=8 TILE_N=16 SK=2).
    //   - Short-K (K < 2048, e.g. 3072x768): BF16 TC HALF_N (v10 KS=8 TILE_N=8 SK=1).
    //   - Medium/Wide N > 1024, K >= 2048: SM120 Wide-N FP16-TC 2-stage 128B cp.async.cg
    //     pipeline with XOR-swizzled SMEM + coalesced STG.128/STG.64 epilogue:
    //       * (3072, 12288): TILE_N=128 (8W) SK=6 (M<=8: 1.69-1.70x), SK=8 (M=9..16: 1.58-1.59x)
    //       * (3072, 4096) / (3072, 3072): TILE_N=96 (6W) SK=8 (M=2..16: 1.22-1.34x)
    //       * (4608, 3072): TILE_N=128 (8W) SK=8 (M<=8: 1.11-1.13x),
    //                       TILE_N=128 (4W RN=2) SK=8 (M=9..16: 1.05-1.06x)
    //       * (6144, 3072): TILE_N=96 (6W) SK=4 (M<=4: 1.04-1.09x),
    //                       TILE_N=128 (8W) SK=6 (M=5..8: 1.04-1.06x)
    //       * (12288, 3072): TILE_N=96 (6W) SK=2 (M<=8: 1.03-1.06x)
    if (n <= 1024) {
        if (m <= 8) {
            if (num_blocks >= 96) {
                launch_tc<4, 1, true, true>(
                    x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
                    clamp_limit, inv_clamp_limit);
            } else {
                launch_tc<8, 1, true, true>(
                    x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                    clamp_limit, inv_clamp_limit);
            }
        } else {
            launch_tc<8, 1, false, true>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
        return;
    }

    if (num_blocks < 64) {
        launch_tc<8, 1, true, true>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }

    if (n <= 3072) {
        if (num_blocks >= 192) {
            int const sk = (m <= 8) ? 6 : 8;
            launch_wide_tc<8, 1, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, sk, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_wide_tc<6, 1, 3>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
        return;
    }

    if (n <= 5120) {
        if (m <= 8) {
            launch_wide_tc<8, 1, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_wide_tc<4, 2, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
        return;
    }

    if (n <= 8192) {
        if (m <= 4) {
            launch_wide_tc<6, 1, 3>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_wide_tc<8, 1, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
        return;
    }

    // Wide N > 8192 (e.g. 12288x3072 dense_mlp_up)
    if (m <= 8) {
        launch_wide_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    } else {
        launch_wide_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
    }
}

template <int WARPS_N, int RN, int MIN_CTAS, bool SPLIT_K_OUT>
inline void launch_mxf8_tc_nb(
        cudaStream_t stream,
        dim3 grid,
        dim3 block,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int eff_sk,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    bool const l2_stream = l2_stream_enabled();
    if (m <= 8) {
        launch_pdl(
            stream, grid, block, pdl,
            mxfp8_gemm_mxf8_tc_kernel<WARPS_N, RN, 1, MIN_CTAS, SPLIT_K_OUT>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, l2_stream);
    } else if (m <= 16) {
        launch_pdl(
            stream, grid, block, pdl,
            mxfp8_gemm_mxf8_tc_kernel<WARPS_N, RN, 2, MIN_CTAS, SPLIT_K_OUT>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, l2_stream);
    } else if (m <= 32) {
        launch_pdl(
            stream, grid, block, pdl,
            mxfp8_gemm_mxf8_tc_kernel<WARPS_N, RN, 4, MIN_CTAS, SPLIT_K_OUT>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, l2_stream);
    } else {
        launch_pdl(
            stream, grid, block, pdl,
            mxfp8_gemm_mxf8_tc_kernel<WARPS_N, RN, 8, MIN_CTAS, SPLIT_K_OUT>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, l2_stream);
    }
}

template <int WARPS_N, int RN, int MIN_CTAS>
inline void launch_mxf8_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    constexpr int kTileN = WARPS_N * RN * 16;
    int const blocks = (n + kTileN - 1) / kTileN;
    int const threads = WARPS_N * 32;
    int const aligned_blks = num_blocks >> 2;
    int const eff_sk = std::min(split_k, std::max(1, aligned_blks));
    if (eff_sk > 1) {
        float* ws_buf = try_get_ws(x, stream, static_cast<int64_t>(eff_sk) * m * n);
        if (ws_buf != nullptr) {
            launch_mxf8_tc_nb<WARPS_N, RN, MIN_CTAS, true>(
                stream, dim3(blocks, eff_sk), dim3(threads),
                x_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                xs, ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
                0.0f, 0.0f);
            launch_splitk_reduce(
                stream, ws_buf, bias_ptr, out_ptr, os, m, n, eff_sk, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
    }
    launch_mxf8_tc_nb<WARPS_N, RN, MIN_CTAS, false>(
        stream, dim3(blocks), dim3(threads),
        x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
        xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
        clamp_limit, inv_clamp_limit);
}

template <int WARPS_N, int RN, int MIN_CTAS, bool SPLIT_K_OUT>
inline void launch_mxf8_preq_tc_nb(
        cudaStream_t stream,
        dim3 grid,
        dim3 block,
        uint8_t const* xq_ptr,
        uint8_t const* xsf_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int eff_sk,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    bool const l2_stream = l2_stream_enabled();
    if (m <= 8) {
        launch_pdl(
            stream, grid, block, pdl,
            mxfp8_gemm_mxf8_preq_tc_kernel<WARPS_N, RN, 1, MIN_CTAS, SPLIT_K_OUT>,
            xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, l2_stream);
    } else if (m <= 16) {
        launch_pdl(
            stream, grid, block, pdl,
            mxfp8_gemm_mxf8_preq_tc_kernel<WARPS_N, RN, 2, MIN_CTAS, SPLIT_K_OUT>,
            xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, l2_stream);
    } else if (m <= 32) {
        launch_pdl(
            stream, grid, block, pdl,
            mxfp8_gemm_mxf8_preq_tc_kernel<WARPS_N, RN, 4, MIN_CTAS, SPLIT_K_OUT>,
            xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, l2_stream);
    } else {
        launch_pdl(
            stream, grid, block, pdl,
            mxfp8_gemm_mxf8_preq_tc_kernel<WARPS_N, RN, 8, MIN_CTAS, SPLIT_K_OUT>,
            xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit, l2_stream);
    }
}

template <int WARPS_N, int RN, int MIN_CTAS>
inline void launch_mxf8_preq_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    uint8_t* xq_ptr = nullptr;
    uint8_t* xsf_ptr = nullptr;
    int64_t const need_xq = static_cast<int64_t>(m) * (static_cast<int64_t>(num_blocks) * 32);
    int64_t const need_xsf = static_cast<int64_t>(m) * num_blocks;
    if (!try_get_preq_ws(x, stream, need_xq, need_xsf, xq_ptr, xsf_ptr)) {
        // Zero-allocation graph-capture fallback to inline quant when workspace is absent.
        launch_mxf8_tc<WARPS_N, RN, MIN_CTAS>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, split_k, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }

    // Launch 1: PDL-enabled BF16 -> MXFP8 activation quantization into L2-hot g_ws.xq/xsf.
    dim3 const q_grid((num_blocks + 15) / 16, m);
    launch_pdl(
        stream, q_grid, dim3(64), pdl,
        mxfp8_quant_x_kernel,
        x_ptr, xq_ptr, xsf_ptr, xs, m, num_blocks, pdl);

    // Launch 2: Pre-quantized SM120 mxf8f6f4 TC GEMM (overlaps W prefetch with Launch 1 via PDL).
    constexpr int kTileN = WARPS_N * RN * 16;
    int const blocks = (n + kTileN - 1) / kTileN;
    int const threads = WARPS_N * 32;
    int const aligned_blks = num_blocks >> 2;
    int const eff_sk = std::min(split_k, std::max(1, aligned_blks));
    if (eff_sk > 1) {
        float* ws_buf = try_get_ws(x, stream, static_cast<int64_t>(eff_sk) * m * n);
        if (ws_buf != nullptr) {
            launch_mxf8_preq_tc_nb<WARPS_N, RN, MIN_CTAS, true>(
                stream, dim3(blocks, eff_sk), dim3(threads),
                xq_ptr, xsf_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
                0.0f, 0.0f);
            launch_splitk_reduce(
                stream, ws_buf, bias_ptr, out_ptr, os, m, n, eff_sk, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
    }
    launch_mxf8_preq_tc_nb<WARPS_N, RN, MIN_CTAS, false>(
        stream, dim3(blocks), dim3(threads),
        xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
        ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
        clamp_limit, inv_clamp_limit);
}

inline void dispatch_mxf8_tc(
        const at::Tensor& x,
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        int64_t variant) {
    // Explicit SM120 hardware MXFP8 `mxf8f6f4` geometry overrides:
    //   Inline Cycle 3 (40..53):
    //     40..43: TILE_N=64  (4W x RN=1), SK = 1, 2, 4, 8
    //     44..46: TILE_N=128 (8W x RN=1), SK = 2, 4, 8
    //     47..48: TILE_N=96  (6W x RN=1), SK = 4, 6
    //     49..50: TILE_N=128 (4W x RN=2), SK = 2, 4
    //     51..52: TILE_N=32  (2W x RN=1), SK = 8, 2
    //     53:     TILE_N=128 (8W x RN=1), SK = 1
    //   Inline Zero-Tail-Wave <= 188-CTA (54..59):
    //     54: TILE_N=128 (8W x RN=1), SK=6  (3072x12288 -> 144 CTAs)
    //     55: TILE_N=96  (6W x RN=1), SK=5  (3072x12288 -> 160 CTAs)
    //     56: TILE_N=32  (2W x RN=1), SK=6  (768x3072   -> 144 CTAs)
    //     57: TILE_N=32  (2W x RN=1), SK=7  (768x3072   -> 168 CTAs)
    //     58: TILE_N=96  (6W x RN=1), SK=1  (12288x3072 -> 128 CTAs)
    //     59: TILE_N=64  (4W x RN=1), SK=3  (3072x3072  -> 144 CTAs)
    //   Pre-Quantized 2-Launch Zero-Tail-Wave <= 188-CTA (60..69):
    //     60: TILE_N=96  (6W x RN=1), SK=1  (12288 -> 128 CTAs)
    //     61: TILE_N=128 (8W x RN=1), SK=1  (12288 -> 96 CTAs)
    //     62: TILE_N=128 (4W x RN=2), SK=1  (12288 -> 96 CTAs, 2x X reuse/CTA)
    //     63: TILE_N=192 (6W x RN=2), SK=2  (12288 -> 128 CTAs, 2x X reuse/CTA)
    //     64: TILE_N=128 (8W x RN=1), SK=6  (3072x12288 -> 144 CTAs)
    //     65: TILE_N=96  (6W x RN=1), SK=5  (3072x12288 -> 160 CTAs)
    //     66: TILE_N=96  (6W x RN=1), SK=3  (4608x3072 -> 144 CTAs)
    //     67: TILE_N=96  (6W x RN=1), SK=2  (6144x3072 -> 128 CTAs)
    //     68: TILE_N=64  (4W x RN=1), SK=3  (3072x3072 -> 144 CTAs)
    //     69: TILE_N=32  (2W x RN=1), SK=6  (768x3072  -> 144 CTAs)
    if (variant == 40) {
        launch_mxf8_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 41) {
        launch_mxf8_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 42) {
        launch_mxf8_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 43) {
        launch_mxf8_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 44) {
        launch_mxf8_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 45) {
        launch_mxf8_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 46) {
        launch_mxf8_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 47) {
        launch_mxf8_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 48) {
        launch_mxf8_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 49) {
        launch_mxf8_tc<4, 2, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 50) {
        launch_mxf8_tc<4, 2, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 4, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 51) {
        launch_mxf8_tc<2, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 52) {
        launch_mxf8_tc<2, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 53) {
        launch_mxf8_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 54) {
        launch_mxf8_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 55) {
        launch_mxf8_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 5, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 56) {
        launch_mxf8_tc<2, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 57) {
        launch_mxf8_tc<2, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 7, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 58) {
        launch_mxf8_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 59) {
        launch_mxf8_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 60) {
        launch_mxf8_preq_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 61) {
        launch_mxf8_preq_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 62) {
        launch_mxf8_preq_tc<4, 2, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 63) {
        launch_mxf8_preq_tc<6, 2, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 64) {
        launch_mxf8_preq_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 65) {
        launch_mxf8_preq_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 5, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 66) {
        launch_mxf8_preq_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 67) {
        launch_mxf8_preq_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 68) {
        launch_mxf8_preq_tc<4, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 69) {
        launch_mxf8_preq_tc<2, 1, 4>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }

    if (variant == 4) {
        // Auto wave-balanced <= 188-CTA pre-quantized 2-launch `mxf8f6f4` TC (Cold-L2 calibrated):
        if (n <= 1024) {
            // fc1_latent (768x3072): v64 (8W SK=6) wins M=33..64 (12.3 us vs 14.0 us FI, 1.14x).
            launch_mxf8_preq_tc<8, 1, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
        if (num_blocks < 64) {
            launch_mxf8_preq_tc<4, 1, 4>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
        if (n <= 3072) {
            if (num_blocks >= 192) {
                // dense_mlp_down (3072x12288): v64 (8W SK=6, 144 CTAs) wins M=17..64 (40.5/42.5 us vs 57.9/58.7 us FI).
                launch_mxf8_preq_tc<8, 1, 2>(
                    x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
                    clamp_limit, inv_clamp_limit);
            } else {
                launch_mxf8_preq_tc<4, 1, 4>(
                    x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
                    clamp_limit, inv_clamp_limit);
            }
            return;
        }
        if (n <= 5120) {
            launch_mxf8_preq_tc<6, 1, 3>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
        if (n <= 8192) {
            launch_mxf8_preq_tc<6, 1, 3>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
        // dense_mlp_up (12288x3072): v67 (6W SK=2) wins M=49..64 (38.7 us vs 41.3 us FI+relu2, 1.07x).
        if (m <= 16) {
            launch_mxf8_preq_tc<6, 1, 3>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_mxf8_preq_tc<6, 1, 3>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
        return;
    }

    // Auto SM120 (188-SM) Cold-L2 calibrated geometry selection for inline `mxf8f6f4` TC:
    if (n <= 1024) {
        // Skinny N (e.g. fc1_latent 768x3072): v51 (2W SK=8) beats SK=6 at M=4..32 (9.4-10.7 us, 1.25-1.41x FI);
        // v54 (8W SK=6) wins M=33..64 (12.5 us vs 14.5 us).
        if (m <= 32) {
            launch_mxf8_tc<2, 1, 4>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 8, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        } else {
            launch_mxf8_tc<8, 1, 2>(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
        }
        return;
    }
    if (num_blocks < 64) {
        // Short K (e.g. fc2_latent 3072x768): v54 (8W SK=6 -> 144 CTAs <= 188) beats FI across M=4..32 (8.1-8.4 us).
        launch_mxf8_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (n <= 3072) {
        // Both dense_mlp_down (3072x12288) and o_proj (3072x3072): v54 (8W SK=6 -> 144 CTAs <= 188)
        // beats v42/v46 by 1.10-1.29x (33.4 us @ M=16 down; 14.5/16.4 us @ M=16/32 o_proj).
        launch_mxf8_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (n <= 5120) {
        launch_mxf8_tc<8, 1, 2>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    if (n <= 8192) {
        launch_mxf8_tc<6, 1, 3>(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32,
            clamp_limit, inv_clamp_limit);
        return;
    }
    launch_mxf8_tc<4, 1, 4>(
        x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
        xs, ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32,
        clamp_limit, inv_clamp_limit);
}

// ============================================================================
// KERNEL 2E: SM120 DSMEM 2/4-CTA CLUSTER SPLIT-K MXFP8 GEMV (M = 1..16)
// ============================================================================
//
// Eliminates global/L2 split-K partial writes, global atomics, and the second
// reduction launch by grouping CLUSTER_K in {2, 4} CTAs along the K dimension
// into one SM120 thread-block cluster:
//   - Streams canonical row-major weights via 256-bit v8.b32 L2::evict_first.
//   - Unpacks & scales E4M3 weights on-the-fly in registers using SM120 native
//     `cvt.rn.bf16x2.e4m3x2` + `cvt.rn.bf16x2.ue8m0x2` + `mul.bf16x2` -> BF16
//     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (0 SMEM in K-loop).
//   - Intra-CTA warp reduction into `s_part[slot][0][lane]`, followed by
//     `barrier.cluster.arrive/wait` + 128-bit `mapa.shared::cluster` +
//     `ld.shared::cluster.v4.f32` DSMEM reduction on cluster rank 0!
template <int WARPS_K, int RN, int NB, int CLUSTER_K>
__global__ void __launch_bounds__(WARPS_K * 32) qf_mxfp8_gemv_dsmem_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        bool l2_stream) {
    static_assert(NB == 1 || NB == 2, "qf_mxfp8_gemv_dsmem_kernel: NB must be 1 or 2");
    static_assert(CLUSTER_K == 2 || CLUSTER_K == 4, "qf_mxfp8_gemv_dsmem_kernel: CLUSTER_K in {2, 4}");
    static_assert(RN * NB <= WARPS_K, "qf_mxfp8_gemv_dsmem_kernel: WARPS_K must cover RN * NB slots");

    __shared__ alignas(16) float4 s_part[RN * NB][WARPS_K][32];

    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const group = lane >> 2;    // 0..7
    int const quarter = lane & 3;   // 0..3

    int const n0 = static_cast<int>(blockIdx.x) * (RN * 16);
    uint32_t const c_rank = cluster_ctarank();
    int const c_rank_i = static_cast<int>(c_rank);
    int const num_chunks = num_blocks >> 2;  // 4 MXFP8 blocks = 128 K-elements per chunk
    int const c_start = (c_rank_i * num_chunks) / CLUSTER_K;
    int const c_end = ((c_rank_i + 1) * num_chunks) / CLUSTER_K;

    // Pre-wait PDL prefetch of static chunk (c0 = c_start + warp, r = 0).
    int const c0 = c_start + warp;
    bool const c0_ok = (c0 < c_end);
    int const r_lo0 = n0 + group;
    int const r_hi0 = r_lo0 + 8;
    int const blk0 = c0 * 4 + quarter;
    int64_t const blk0_off = static_cast<int64_t>(blk0) * 32;

    u32x8 w_lo_cur = (c0_ok && r_lo0 < n)
                         ? load_u32x8_w_now(w + static_cast<int64_t>(r_lo0) * w_stride + blk0_off, l2_stream)
                         : zero_u32x8();
    u32x8 w_hi_cur = (c0_ok && r_hi0 < n)
                         ? load_u32x8_w_now(w + static_cast<int64_t>(r_hi0) * w_stride + blk0_off, l2_stream)
                         : zero_u32x8();
    uint8_t s_lo_cur = (c0_ok && r_lo0 < n)
                           ? load_u8_now(w_scale + static_cast<int64_t>(r_lo0) * s_stride + blk0)
                           : 127u;
    uint8_t s_hi_cur = (c0_ok && r_hi0 < n)
                           ? load_u8_now(w_scale + static_cast<int64_t>(r_hi0) * s_stride + blk0)
                           : 127u;

    pdl_wait(pdl);

    float acc[RN][NB][4];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            acc[r][nb][0] = 0.0f;
            acc[r][nb][1] = 0.0f;
            acc[r][nb][2] = 0.0f;
            acc[r][nb][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int c = c_start + warp; c < c_end; c += WARPS_K) {
        int const c_next = c + WARPS_K;
        bool const has_next = (c_next < c_end);
        int const blk = c * 4 + quarter;
        int64_t const blk_off = static_cast<int64_t>(blk) * 32;

#pragma unroll
        for (int r = 0; r < RN; ++r) {
            u32x8 w_lo_nxt = zero_u32x8();
            u32x8 w_hi_nxt = zero_u32x8();
            uint8_t s_lo_nxt = 127u;
            uint8_t s_hi_nxt = 127u;

            if constexpr (RN > 1) {
                if (r + 1 < RN) {
                    int const rn_lo = n0 + (r + 1) * 16 + group;
                    int const rn_hi = rn_lo + 8;
                    if (rn_lo < n) {
                        w_lo_nxt = load_u32x8_w_nc(
                            w + static_cast<int64_t>(rn_lo) * w_stride + blk_off, l2_stream);
                        s_lo_nxt = load_u8_nc(w_scale + static_cast<int64_t>(rn_lo) * s_stride + blk);
                    }
                    if (rn_hi < n) {
                        w_hi_nxt = load_u32x8_w_nc(
                            w + static_cast<int64_t>(rn_hi) * w_stride + blk_off, l2_stream);
                        s_hi_nxt = load_u8_nc(w_scale + static_cast<int64_t>(rn_hi) * s_stride + blk);
                    }
                } else if (has_next) {
                    int const blk_n = c_next * 4 + quarter;
                    int64_t const blk_n_off = static_cast<int64_t>(blk_n) * 32;
                    if (r_lo0 < n) {
                        w_lo_nxt = load_u32x8_w_nc(
                            w + static_cast<int64_t>(r_lo0) * w_stride + blk_n_off, l2_stream);
                        s_lo_nxt = load_u8_nc(w_scale + static_cast<int64_t>(r_lo0) * s_stride + blk_n);
                    }
                    if (r_hi0 < n) {
                        w_hi_nxt = load_u32x8_w_nc(
                            w + static_cast<int64_t>(r_hi0) * w_stride + blk_n_off, l2_stream);
                        s_hi_nxt = load_u8_nc(w_scale + static_cast<int64_t>(r_hi0) * s_stride + blk_n);
                    }
                }
            } else if (has_next) {
                int const blk_n = c_next * 4 + quarter;
                int64_t const blk_n_off = static_cast<int64_t>(blk_n) * 32;
                if (r_lo0 < n) {
                    w_lo_nxt = load_u32x8_w_nc(
                        w + static_cast<int64_t>(r_lo0) * w_stride + blk_n_off, l2_stream);
                    s_lo_nxt = load_u8_nc(w_scale + static_cast<int64_t>(r_lo0) * s_stride + blk_n);
                }
                if (r_hi0 < n) {
                    w_hi_nxt = load_u32x8_w_nc(
                        w + static_cast<int64_t>(r_hi0) * w_stride + blk_n_off, l2_stream);
                    s_hi_nxt = load_u8_nc(w_scale + static_cast<int64_t>(r_hi0) * s_stride + blk_n);
                }
            }

            uint32_t const sf_lo = ue8m0_to_bf16x2_sm120(s_lo_cur);
            uint32_t const sf_hi = ue8m0_to_bf16x2_sm120(s_hi_cur);

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t al0, al1, al2, al3;
                uint32_t ah0, ah1, ah2, ah3;
                e4m3x4_scaled_to_bf16x4_sm120(w_lo_cur.v[2 * j], sf_lo, al0, al1);
                e4m3x4_scaled_to_bf16x4_sm120(w_lo_cur.v[2 * j + 1], sf_lo, al2, al3);
                e4m3x4_scaled_to_bf16x4_sm120(w_hi_cur.v[2 * j], sf_hi, ah0, ah1);
                e4m3x4_scaled_to_bf16x4_sm120(w_hi_cur.v[2 * j + 1], sf_hi, ah2, ah3);

                int64_t const x_col = blk_off + j * 8;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    int const m_row = nb * 8 + group;
                    uint4 const bx =
                        (m_row < rows)
                            ? load_u32x4(x + static_cast<int64_t>(m_row) * x_stride + x_col)
                            : zero_uint4();
                    mma_m16n8k16_bf16(acc[r][nb], al0, ah0, al1, ah1, bx.x, bx.y);
                    mma_m16n8k16_bf16(acc[r][nb], al2, ah2, al3, ah3, bx.z, bx.w);
                }
            }

            w_lo_cur = w_lo_nxt;
            w_hi_cur = w_hi_nxt;
            s_lo_cur = s_lo_nxt;
            s_hi_cur = s_hi_nxt;
        }
    }

    pdl_trigger(pdl);

    // Stage 1: Intra-CTA warp reduction into s_part[slot][0][lane].
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int const slot = r * NB + nb;
            s_part[slot][warp][lane] =
                make_float4(acc[r][nb][0], acc[r][nb][1], acc[r][nb][2], acc[r][nb][3]);
        }
    }
    __syncthreads();

#pragma unroll
    for (int slot = 0; slot < RN * NB; ++slot) {
        if (warp == (slot % WARPS_K)) {
            float4 sum = s_part[slot][0][lane];
#pragma unroll
            for (int w_i = 1; w_i < WARPS_K; ++w_i) {
                float4 const v = s_part[slot][w_i][lane];
                sum.x = __fadd_rn(sum.x, v.x);
                sum.y = __fadd_rn(sum.y, v.y);
                sum.z = __fadd_rn(sum.z, v.z);
                sum.w = __fadd_rn(sum.w, v.w);
            }
            s_part[slot][0][lane] = sum;
        }
    }
    __syncthreads();

    // Stage 2: Inter-CTA DSMEM cluster reduction on rank 0 (zero global/L2 split-K traffic).
    cluster_arrive();
    cluster_wait();

    if (c_rank == 0u) {
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            int const row_lo = n0 + r * 16 + group;
            int const row_hi = row_lo + 8;
            float const b_lo = (row_lo < n) ? load_bias_f32(bias, row_lo, bias_fp32) : 0.0f;
            float const b_hi = (row_hi < n) ? load_bias_f32(bias, row_hi, bias_fp32) : 0.0f;
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int const slot = r * NB + nb;
                if (warp == (slot % WARPS_K)) {
                    uint32_t const dsm_addr = smem_u32(&s_part[slot][0][lane]);
                    float4 sum = s_part[slot][0][lane];
#pragma unroll
                    for (uint32_t peer = 1u; peer < static_cast<uint32_t>(CLUSTER_K); ++peer) {
                        float4 const pv = ld_dsm_v4_f32(dsm_addr, peer);
                        sum.x = __fadd_rn(sum.x, pv.x);
                        sum.y = __fadd_rn(sum.y, pv.y);
                        sum.z = __fadd_rn(sum.z, pv.z);
                        sum.w = __fadd_rn(sum.w, pv.w);
                    }
                    int const m0 = nb * 8 + quarter * 2;
                    int const m1 = m0 + 1;
                    if (row_lo < n) {
                        if (m0 < rows) {
                            float const v = apply_clamped_relu2_if(
                                sum.x + b_lo, clamp_limit, inv_clamp_limit);
                            store_out(
                                out, static_cast<int64_t>(m0) * out_stride + row_lo, v, out_fp32);
                        }
                        if (m1 < rows) {
                            float const v = apply_clamped_relu2_if(
                                sum.y + b_lo, clamp_limit, inv_clamp_limit);
                            store_out(
                                out, static_cast<int64_t>(m1) * out_stride + row_lo, v, out_fp32);
                        }
                    }
                    if (row_hi < n) {
                        if (m0 < rows) {
                            float const v = apply_clamped_relu2_if(
                                sum.z + b_hi, clamp_limit, inv_clamp_limit);
                            store_out(
                                out, static_cast<int64_t>(m0) * out_stride + row_hi, v, out_fp32);
                        }
                        if (m1 < rows) {
                            float const v = apply_clamped_relu2_if(
                                sum.w + b_hi, clamp_limit, inv_clamp_limit);
                            store_out(
                                out, static_cast<int64_t>(m1) * out_stride + row_hi, v, out_fp32);
                        }
                    }
                }
            }
        }
    }

    // Mandatory trailing cluster sync so peer CTAs keep SMEM alive until rank 0 finishes DSMEM reads.
    cluster_arrive();
    cluster_wait();
}

template <int WARPS_K, int RN, int CLUSTER_K>
inline bool launch_dsmem(
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    constexpr int kTileN = RN * 16;
    dim3 const grid((n + kTileN - 1) / kTileN, CLUSTER_K, 1);
    dim3 const block(WARPS_K * 32);
    bool const l2_stream = l2_stream_enabled();
    if (m <= 8) {
        return launch_pdl_cluster<CLUSTER_K>(
            stream, grid, block, pdl,
            qf_mxfp8_gemv_dsmem_kernel<WARPS_K, RN, 1, CLUSTER_K>,
            x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks,
            bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit, l2_stream);
    }
    return launch_pdl_cluster<CLUSTER_K>(
        stream, grid, block, pdl,
        qf_mxfp8_gemv_dsmem_kernel<WARPS_K, RN, 2, CLUSTER_K>,
        x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
        xs, ws, ss, os, m, n, num_blocks,
        bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit, l2_stream);
}

inline bool dispatch_dsmem(
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        int64_t variant) {
    if (variant == 70) {
        return launch_dsmem<4, 1, 2>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    if (variant == 71) {
        return launch_dsmem<4, 1, 4>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    if (variant == 72) {
        return launch_dsmem<8, 1, 2>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    if (variant == 73) {
        return launch_dsmem<8, 1, 4>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    if (variant == 74) {
        return launch_dsmem<4, 2, 2>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    if (variant == 75) {
        return launch_dsmem<4, 2, 4>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    // Auto SM120 DSMEM cluster geometry for M = 1..16:
    int const num_chunks = num_blocks >> 2;
    if (n <= 1536 && num_chunks >= 16) {
        return launch_dsmem<4, 1, 4>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    if (n <= 4608 && num_chunks >= 32) {
        return launch_dsmem<8, 1, 4>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    if (n <= 6144) {
        return launch_dsmem<8, 1, 2>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
    return launch_dsmem<4, 2, 2>(
        stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
        xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
}

// ============================================================================
// KERNEL 2F: SINGLE-LAUNCH (SK=1) IN-CTA / DSMEM `mxf8f6f4` TC FAST PATH
//            FOR LATENT DECODE/VERIFY SHAPES `(N=768, K=3072)` & `(N<=6144, K=768)` (M = 1..64)
// ============================================================================
//
// Eliminates the 2nd `launch_splitk_reduce` launch AND global FP32 partial HBM roundtrip:
//   - TILE_N = 16 per CTA, WARPS_K warps split K in 128-element stages (0 inter-warp sync
//     inside K-loop; each warp owns private s_w[warp]/s_x[warp]/s_xsf[warp]).
//   - Unioned SMEM (`s_part` & `s_ep` overlaid on dead `s_w + s_x + s_xsf`):
//     <= 38,400 B (37.5 KiB <= 38.4 KiB) across ALL M = 1..64 (NB in {1, 2, 4, 8}) ->
//     guaranteed 2 CTAs/SM on SM120!
//   - For `fc2_latent [3072/6144, 768]` (6 K-stages): WARPS_K=6, CLUSTER_K=1 ->
//     EXACTLY 1 stage/warp (0 K-loop, 100% pre-wait weight prefetch), eliminating the
//     M=17..64 split-K cliff under NEXTN steps=4!
//   - For `fc1_latent [768, 3072]` (24 K-stages): WARPS_K=6, CLUSTER_K=4 -> 48*4 = 192 CTAs,
//     EXACTLY 1 stage/warp + SM120 DSMEM cluster reduction (0 global workspace, 1 launch!).
template <int WARPS_K, int NB, int CLUSTER_K>
__global__ void __launch_bounds__(WARPS_K * 32, 2) mxfp8_gemv_mxf8_sk1_kernel(
        bf16 const* __restrict__ x,
        uint8_t const* __restrict__ w,
        uint8_t const* __restrict__ w_scale,
        void const* __restrict__ bias,
        void* __restrict__ out,
        int64_t x_stride,
        int64_t w_stride,
        int64_t s_stride,
        int64_t out_stride,
        int rows,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        bool l2_stream) {
    static_assert(NB == 1 || NB == 2 || NB == 4 || NB == 8,
                  "mxfp8_gemv_mxf8_sk1_kernel: NB in {1, 2, 4, 8}");
    static_assert(CLUSTER_K == 1 || CLUSTER_K == 4,
                  "mxfp8_gemv_mxf8_sk1_kernel: CLUSTER_K in {1, 4}");
    constexpr int NB_TILE = (WARPS_K <= 6) ? (NB < 4 ? NB : 4) : (NB < 2 ? NB : 2);
    constexpr int kPassesM = NB / NB_TILE;
    constexpr int kMaxPerWarp = (NB + WARPS_K - 1) / WARPS_K;
    constexpr int kPadN = 20;

    union alignas(16) Sk1Smem {
        struct {
            alignas(16) uint4 s_w[WARPS_K][16][8];
            alignas(16) uint4 s_x[WARPS_K][NB_TILE * 8][8];
            alignas(8) uint8_t s_xsf[WARPS_K][4][8][8];
        } main;
        alignas(16) float4 s_part[NB][WARPS_K][32];
        alignas(16) float s_ep[WARPS_K][8 * kPadN];
    };
    __shared__ Sk1Smem smem;
    static_assert(sizeof(Sk1Smem) <= 39321,
                  "mxfp8_gemv_mxf8_sk1_kernel: SMEM exceeds 38.4 KiB (2 CTA/SM) budget");

    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const g = lane >> 2;  // 0..7
    int const t = lane & 3;   // 0..3

    int const n0 = static_cast<int>(blockIdx.x) * 16;
    uint32_t const c_rank = (CLUSTER_K > 1) ? cluster_ctarank() : 0u;
    int const c_rank_i = static_cast<int>(c_rank);
    int const total_stages = num_blocks >> 2;  // 128 K-elements per stage
    int const st_start = (CLUSTER_K > 1) ? ((c_rank_i * total_stages) / CLUSTER_K) : 0;
    int const st_end = (CLUSTER_K > 1) ? (((c_rank_i + 1) * total_stages) / CLUSTER_K) : total_stages;

    int const r_lo = n0 + g;
    int const r_hi = r_lo + 8;
    int const s_row = n0 + g + ((t & 1) ? 8 : 0);
    int const wr_c0 = (2 * t) ^ g;
    int const wr_c1 = (2 * t + 1) ^ g;

    // Initialize this warp's private s_xsf to 0x7f (1.0) BEFORE pdl_wait (no CTA sync needed).
    {
        uint32_t* xsf_u32 = reinterpret_cast<uint32_t*>(&smem.main.s_xsf[warp][0][0][0]);
        xsf_u32[lane] = 0x7f7f7f7fu;
        xsf_u32[lane + 32] = 0x7f7f7f7fu;
        __syncwarp();
    }

    // Strict SM120 PDL pre-wait weight + scale prefetch for this warp's first K-stage.
    int const st0 = st_start + warp;
    bool const st0_ok = (st0 < st_end);
    u32x8 w_lo_cur = zero_u32x8();
    u32x8 w_hi_cur = zero_u32x8();
    uint32_t sfa_cur = 0x7f7f7f7fu;
    if (st0_ok) {
        int const b_base0 = st0 * 4;
        int64_t const blk_off0 = static_cast<int64_t>(b_base0 + t) * 32;
        w_lo_cur = (r_lo < n) ? load_u32x8_w_now(w + static_cast<int64_t>(r_lo) * w_stride + blk_off0, l2_stream)
                              : zero_u32x8();
        w_hi_cur = (r_hi < n) ? load_u32x8_w_now(w + static_cast<int64_t>(r_hi) * w_stride + blk_off0, l2_stream)
                              : zero_u32x8();
        sfa_cur = (s_row < n) ? load_u32_nc(w_scale + static_cast<int64_t>(s_row) * s_stride + b_base0)
                              : 0x7f7f7f7fu;
    }

    pdl_wait(pdl);

    float acc[kPassesM][NB_TILE][4];
#pragma unroll
    for (int pm = 0; pm < kPassesM; ++pm) {
#pragma unroll
        for (int nb_i = 0; nb_i < NB_TILE; ++nb_i) {
            acc[pm][nb_i][0] = 0.0f;
            acc[pm][nb_i][1] = 0.0f;
            acc[pm][nb_i][2] = 0.0f;
            acc[pm][nb_i][3] = 0.0f;
        }
    }

#pragma unroll 1
    for (int st = st_start + warp; st < st_end; st += WARPS_K) {
        int const b_base = st * 4;
        int const st_next = st + WARPS_K;
        bool const has_nxt = (st_next < st_end);

        // Stage current warp's 16x128 weight tile ONCE into private XOR-swizzled s_w[warp],
        // reused across all kPassesM M-halves (0 redundant weight loads!).
        smem.main.s_w[warp][g][wr_c0] = make_uint4(w_lo_cur.v[0], w_lo_cur.v[1], w_lo_cur.v[2], w_lo_cur.v[3]);
        smem.main.s_w[warp][g][wr_c1] = make_uint4(w_lo_cur.v[4], w_lo_cur.v[5], w_lo_cur.v[6], w_lo_cur.v[7]);
        smem.main.s_w[warp][g + 8][wr_c0] = make_uint4(w_hi_cur.v[0], w_hi_cur.v[1], w_hi_cur.v[2], w_hi_cur.v[3]);
        smem.main.s_w[warp][g + 8][wr_c1] = make_uint4(w_hi_cur.v[4], w_hi_cur.v[5], w_hi_cur.v[6], w_hi_cur.v[7]);

        uint32_t sfa_nxt = 0x7f7f7f7fu;
#pragma unroll
        for (int pm = 0; pm < kPassesM; ++pm) {
            int const m_base = pm * NB_TILE * 8;
            // Quantize NB_TILE*8 rows x 128 K-elements of x into private s_x[warp]/s_xsf[warp] (0 CTA sync!).
#pragma unroll
            for (int nb_i = 0; nb_i < NB_TILE; ++nb_i) {
                int const local_m = g + 8 * nb_i;
                int const m_row = m_base + local_m;
                bool const m_ok = (m_row < rows);
                bf16 const* x_row_p = x + static_cast<int64_t>(m_ok ? m_row : 0) * x_stride +
                                      static_cast<int64_t>(b_base) * 32 + t * 8;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint4 const raw = m_ok ? load_u32x4(x_row_p + sub * 32) : zero_uint4();
                    uint2 q8;
                    uint8_t sf_u8;
                    bf16x8_to_mxfp8x8_blk32(raw, q8, sf_u8);
                    int const col16 = (sub * 2 + (t >> 1)) ^ g;
                    reinterpret_cast<uint2*>(&smem.main.s_x[warp][local_m][col16])[t & 1] = q8;
                    if (t == 0) {
                        smem.main.s_xsf[warp][sub][g][nb_i] = sf_u8;
                    }
                }
            }
            __syncwarp();

            // On the final M-pass, overlap next K-stage weight prefetch with Tensor Core MMAs.
            if (pm == kPassesM - 1 && has_nxt) {
                int const b_nxt = st_next * 4;
                int64_t const blk_off_n = static_cast<int64_t>(b_nxt + t) * 32;
                w_lo_cur = (r_lo < n) ? load_u32x8_w_nc(w + static_cast<int64_t>(r_lo) * w_stride + blk_off_n, l2_stream)
                                      : zero_u32x8();
                w_hi_cur = (r_hi < n) ? load_u32x8_w_nc(w + static_cast<int64_t>(r_hi) * w_stride + blk_off_n, l2_stream)
                                      : zero_u32x8();
                sfa_nxt = (s_row < n) ? load_u32_nc(w_scale + static_cast<int64_t>(s_row) * s_stride + b_nxt)
                                      : 0x7f7f7f7fu;
            }

            mma_mxf8_sub_tile<0, NB_TILE>(acc[pm], smem.main.s_w[warp], smem.main.s_x[warp], smem.main.s_xsf[warp], sfa_cur, lane, g);
            mma_mxf8_sub_tile<1, NB_TILE>(acc[pm], smem.main.s_w[warp], smem.main.s_x[warp], smem.main.s_xsf[warp], sfa_cur, lane, g);
            mma_mxf8_sub_tile<2, NB_TILE>(acc[pm], smem.main.s_w[warp], smem.main.s_x[warp], smem.main.s_xsf[warp], sfa_cur, lane, g);
            mma_mxf8_sub_tile<3, NB_TILE>(acc[pm], smem.main.s_w[warp], smem.main.s_x[warp], smem.main.s_xsf[warp], sfa_cur, lane, g);

            if (pm + 1 < kPassesM || has_nxt) {
                __syncwarp();
            }
        }

        if (has_nxt) {
            sfa_cur = sfa_nxt;
        }
    }

    pdl_trigger(pdl);

    // Stage 1: Wait for all warps to finish reading smem.main before overlaying smem.s_part.
    __syncthreads();
#pragma unroll
    for (int pm = 0; pm < kPassesM; ++pm) {
#pragma unroll
        for (int nb_i = 0; nb_i < NB_TILE; ++nb_i) {
            int const nb = pm * NB_TILE + nb_i;
            smem.s_part[nb][warp][lane] =
                make_float4(acc[pm][nb_i][0], acc[pm][nb_i][1], acc[pm][nb_i][2], acc[pm][nb_i][3]);
        }
    }
    __syncthreads();

    float4 sum[kMaxPerWarp];
#pragma unroll
    for (int it = 0; it < kMaxPerWarp; ++it) {
        sum[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int const nb = warp + it * WARPS_K;
        if (nb < NB) {
            float4 s = smem.s_part[nb][0][lane];
#pragma unroll
            for (int w_i = 1; w_i < WARPS_K; ++w_i) {
                float4 const v = smem.s_part[nb][w_i][lane];
                s.x = __fadd_rn(s.x, v.x);
                s.y = __fadd_rn(s.y, v.y);
                s.z = __fadd_rn(s.z, v.z);
                s.w = __fadd_rn(s.w, v.w);
            }
            sum[it] = s;
        }
    }

    if constexpr (CLUSTER_K > 1) {
        __syncthreads();
#pragma unroll
        for (int it = 0; it < kMaxPerWarp; ++it) {
            int const nb = warp + it * WARPS_K;
            if (nb < NB) {
                smem.s_part[nb][0][lane] = sum[it];
            }
        }
        __syncthreads();
        cluster_arrive();
        cluster_wait();
        if (c_rank == 0u) {
#pragma unroll
            for (int it = 0; it < kMaxPerWarp; ++it) {
                int const nb = warp + it * WARPS_K;
                if (nb < NB) {
                    uint32_t const dsm_addr = smem_u32(&smem.s_part[nb][0][lane]);
#pragma unroll
                    for (uint32_t peer = 1u; peer < static_cast<uint32_t>(CLUSTER_K); ++peer) {
                        float4 const pv = ld_dsm_v4_f32(dsm_addr, peer);
                        sum[it].x = __fadd_rn(sum[it].x, pv.x);
                        sum[it].y = __fadd_rn(sum[it].y, pv.y);
                        sum[it].z = __fadd_rn(sum[it].z, pv.z);
                        sum[it].w = __fadd_rn(sum[it].w, pv.w);
                    }
                }
            }
        }
        cluster_arrive();
        cluster_wait();
    }

    // Wait for all warps to finish reading smem.s_part before overlaying smem.s_ep.
    __syncthreads();

    if (CLUSTER_K == 1 || c_rank == 0u) {
        float* s_ep = smem.s_ep[warp];
        int const col = t * 2;
        int const lb = lane >> 2;        // 0..7
        int const rr = (lane & 3) * 4;   // 0, 4, 8, 12
        int const n_idx = n0 + rr;
        bool const aligned_n = ((n & 3) == 0) && ((out_stride & 3) == 0);
#pragma unroll
        for (int it = 0; it < kMaxPerWarp; ++it) {
            int const nb = warp + it * WARPS_K;
            if (nb < NB) {
                s_ep[col * kPadN + g] = sum[it].x;
                s_ep[(col + 1) * kPadN + g] = sum[it].y;
                s_ep[col * kPadN + g + 8] = sum[it].z;
                s_ep[(col + 1) * kPadN + g + 8] = sum[it].w;
                __syncwarp();

                int const batch = nb * 8 + lb;
                if (batch < rows && n_idx < n) {
                    float const* src = &s_ep[lb * kPadN + rr];
                    if (!out_fp32 && aligned_n && (n_idx + 3 < n)) {
                        float const v0 = apply_clamped_relu2_if(
                            src[0] + load_bias_f32(bias, n_idx, bias_fp32), clamp_limit, inv_clamp_limit);
                        float const v1 = apply_clamped_relu2_if(
                            src[1] + load_bias_f32(bias, n_idx + 1, bias_fp32), clamp_limit, inv_clamp_limit);
                        float const v2 = apply_clamped_relu2_if(
                            src[2] + load_bias_f32(bias, n_idx + 2, bias_fp32), clamp_limit, inv_clamp_limit);
                        float const v3 = apply_clamped_relu2_if(
                            src[3] + load_bias_f32(bias, n_idx + 3, bias_fp32), clamp_limit, inv_clamp_limit);
                        __nv_bfloat162 const b0 = __floats2bfloat162_rn(v0, v1);
                        __nv_bfloat162 const b1 = __floats2bfloat162_rn(v2, v3);
                        *reinterpret_cast<uint2*>(
                            reinterpret_cast<bf16*>(out) + static_cast<int64_t>(batch) * out_stride + n_idx) =
                            make_uint2(*reinterpret_cast<uint32_t const*>(&b0),
                                       *reinterpret_cast<uint32_t const*>(&b1));
                    } else {
                        for (int j = 0; j < 4 && (n_idx + j) < n; ++j) {
                            float const v = apply_clamped_relu2_if(
                                src[j] + load_bias_f32(bias, n_idx + j, bias_fp32),
                                clamp_limit, inv_clamp_limit);
                            store_out(out, static_cast<int64_t>(batch) * out_stride + n_idx + j, v, out_fp32);
                        }
                    }
                }
                if (it + 1 < kMaxPerWarp) __syncwarp();
            }
        }
    }
}

template <int WARPS_K, int CLUSTER_K>
inline bool launch_mxf8_sk1(
        cudaStream_t stream,
        bf16 const* x_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t xs,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    dim3 const grid((n + 15) / 16, CLUSTER_K, 1);
    dim3 const block(WARPS_K * 32);
    bool const l2_stream = l2_stream_enabled();
    auto dispatch_nb = [&](auto nb_tag) -> bool {
        constexpr int kNB = decltype(nb_tag)::value;
        if constexpr (CLUSTER_K == 1) {
            launch_pdl(
                stream, grid, block, pdl,
                mxfp8_gemv_mxf8_sk1_kernel<WARPS_K, kNB, 1>,
                x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks,
                bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit, l2_stream);
            return true;
        } else {
            return launch_pdl_cluster<CLUSTER_K>(
                stream, grid, block, pdl,
                mxfp8_gemv_mxf8_sk1_kernel<WARPS_K, kNB, CLUSTER_K>,
                x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks,
                bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit, l2_stream);
        }
    };
    if (m <= 8) return dispatch_nb(std::integral_constant<int, 1>{});
    if (m <= 16) return dispatch_nb(std::integral_constant<int, 2>{});
    if (m <= 32) return dispatch_nb(std::integral_constant<int, 4>{});
    return dispatch_nb(std::integral_constant<int, 8>{});
}

// ============================================================================
// KERNEL 4A & 4B: ZERO-BF16-INTERMEDIATE FUSED RMSNORM / GATED-RMSNORM -> MXFP8
// ============================================================================
//
// Computes FP32 RMSNorm (with optional residual add or SiLU/sigmoid gate) in
// registers and directly emits `(xq [M, K] E4M3, xsf [M, K/32] UE8M0)` in the
// exact row-major layout consumed by `mxfp8_gemm_mxf8_preq_tc_kernel` — ZERO
// BF16 intermediate written to or read from global memory!
template <bool WEIGHT_FP32>
__device__ __forceinline__ void load_norm_w8(
        void const* __restrict__ weight, int col, float (&wf)[8]) {
    if constexpr (WEIGHT_FP32) {
        float const* wp = reinterpret_cast<float const*>(weight) + col;
        float4 const w0 = reinterpret_cast<float4 const*>(wp)[0];
        float4 const w1 = reinterpret_cast<float4 const*>(wp)[1];
        wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
        wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
    } else {
        uint4 const wb = load_u32x4(reinterpret_cast<bf16 const*>(weight) + col);
        wf[0] = low_bf16(wb.x);  wf[1] = high_bf16(wb.x);
        wf[2] = low_bf16(wb.y);  wf[3] = high_bf16(wb.y);
        wf[4] = low_bf16(wb.z);  wf[5] = high_bf16(wb.z);
        wf[6] = low_bf16(wb.w);  wf[7] = high_bf16(wb.w);
    }
}

__device__ __forceinline__ void unpack_bf16x8(uint4 const& raw, float (&f)[8]) {
    f[0] = low_bf16(raw.x);  f[1] = high_bf16(raw.x);
    f[2] = low_bf16(raw.y);  f[3] = high_bf16(raw.y);
    f[4] = low_bf16(raw.z);  f[5] = high_bf16(raw.z);
    f[6] = low_bf16(raw.w);  f[7] = high_bf16(raw.w);
}

__device__ __forceinline__ uint4 pack_bf16x8(float const (&f)[8]) {
    __nv_bfloat162 const p0 = __floats2bfloat162_rn(f[0], f[1]);
    __nv_bfloat162 const p1 = __floats2bfloat162_rn(f[2], f[3]);
    __nv_bfloat162 const p2 = __floats2bfloat162_rn(f[4], f[5]);
    __nv_bfloat162 const p3 = __floats2bfloat162_rn(f[6], f[7]);
    return make_uint4(
        *reinterpret_cast<uint32_t const*>(&p0),
        *reinterpret_cast<uint32_t const*>(&p1),
        *reinterpret_cast<uint32_t const*>(&p2),
        *reinterpret_cast<uint32_t const*>(&p3));
}

__device__ __forceinline__ void quantize_f32x8_blk32_and_store(
        float const (&y)[8],
        int m,
        int blk,
        int b_base,
        int num_blocks,
        int64_t k,
        int lane,
        int t,
        uint8_t* __restrict__ xq,
        uint8_t* __restrict__ xsf) {
    float amax = 0.0f;
    if (blk < num_blocks) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            amax = fmaxf(amax, fabsf(y[j]));
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t sf_u8;
    float inv_scale;
    compute_ue8m0_e4m3_scale(amax, sf_u8, inv_scale);

    if (blk < num_blocks) {
        uint16_t const q01 = cvt_f32x2_to_e4m3x2(y[0] * inv_scale, y[1] * inv_scale);
        uint16_t const q23 = cvt_f32x2_to_e4m3x2(y[2] * inv_scale, y[3] * inv_scale);
        uint16_t const q45 = cvt_f32x2_to_e4m3x2(y[4] * inv_scale, y[5] * inv_scale);
        uint16_t const q67 = cvt_f32x2_to_e4m3x2(y[6] * inv_scale, y[7] * inv_scale);
        uint2 const q8 = make_uint2(
            static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16),
            static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16));
        *reinterpret_cast<uint2*>(
            xq + static_cast<int64_t>(m) * k + static_cast<int64_t>(blk) * 32 + t * 8) = q8;
    }

    // Pack 4 consecutive UE8M0 block-32 scales into one 4B aligned store (num_blocks % 4 == 0).
    uint32_t const s_me = static_cast<uint32_t>(sf_u8);
    uint32_t const s1 = __shfl_sync(0xffffffffu, s_me, (lane + 4) & 31);
    uint32_t const s2 = __shfl_sync(0xffffffffu, s_me, (lane + 8) & 31);
    uint32_t const s3 = __shfl_sync(0xffffffffu, s_me, (lane + 12) & 31);
    if ((lane == 0 && b_base < num_blocks) || (lane == 16 && (b_base + 4) < num_blocks)) {
        int const sf_blk = b_base + (lane >> 2);
        uint32_t const packed4 = s_me | (s1 << 8) | (s2 << 16) | (s3 << 24);
        *reinterpret_cast<uint32_t*>(
            xsf + static_cast<int64_t>(m) * num_blocks + sf_blk) = packed4;
    }
}

template <int THREADS, int MAX_REG_ITERS, bool HAS_RESIDUAL, bool WEIGHT_FP32>
__global__ void __launch_bounds__(THREADS) qf_rmsnorm_to_mxfp8_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ residual,
        void const* __restrict__ weight,
        uint8_t* __restrict__ xq,
        uint8_t* __restrict__ xsf,
        bf16* __restrict__ residual_out,
        int64_t x_stride,
        int64_t r_stride,
        int64_t r_out_stride,
        int k,
        float eps,
        bool pdl) {
    constexpr int kWarps = THREADS / 32;
    constexpr int kBlksPerIter = THREADS / 4;
    constexpr int kRegSlots = (MAX_REG_ITERS > 0) ? MAX_REG_ITERS : 1;

    __shared__ float s_warp[kWarps];
    __shared__ float s_inv_rms;

    int const m = static_cast<int>(blockIdx.x);
    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const q_id = lane >> 2;
    int const t = lane & 3;
    int const num_blocks = k >> 5;
    int const n_iters = (num_blocks + kBlksPerIter - 1) / kBlksPerIter;

    pdl_wait(pdl);
    pdl_trigger(pdl);

    uint4 reg_x[HAS_RESIDUAL ? 1 : kRegSlots];
    float reg_h[HAS_RESIDUAL ? kRegSlots : 1][8];
    float ss = 0.0f;

    if constexpr (MAX_REG_ITERS > 0) {
#pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            int const b_base = it * kBlksPerIter + warp * 8;
            int const blk = b_base + q_id;
            if (blk < num_blocks) {
                int const col = blk * 32 + t * 8;
                uint4 const rx = load_u32x4(x + static_cast<int64_t>(m) * x_stride + col);
                float xf[8];
                unpack_bf16x8(rx, xf);
                if constexpr (HAS_RESIDUAL) {
                    uint4 const rr = load_u32x4(residual + static_cast<int64_t>(m) * r_stride + col);
                    float rf[8];
                    unpack_bf16x8(rr, rf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float const h = xf[j] + rf[j];
                        reg_h[it][j] = h;
                        ss = fmaf(h, h, ss);
                    }
                    if (residual_out != nullptr) {
                        *reinterpret_cast<uint4*>(
                            residual_out + static_cast<int64_t>(m) * r_out_stride + col) =
                            pack_bf16x8(reg_h[it]);
                    }
                } else {
                    reg_x[it] = rx;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ss = fmaf(xf[j], xf[j], ss);
                    }
                }
            }
        }
    } else {
        for (int it = 0; it < n_iters; ++it) {
            int const b_base = it * kBlksPerIter + warp * 8;
            int const blk = b_base + q_id;
            if (blk < num_blocks) {
                int const col = blk * 32 + t * 8;
                uint4 const rx = load_u32x4(x + static_cast<int64_t>(m) * x_stride + col);
                float xf[8];
                unpack_bf16x8(rx, xf);
                if constexpr (HAS_RESIDUAL) {
                    uint4 const rr = load_u32x4(residual + static_cast<int64_t>(m) * r_stride + col);
                    float rf[8];
                    unpack_bf16x8(rr, rf);
                    float hf[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        hf[j] = xf[j] + rf[j];
                        ss = fmaf(hf[j], hf[j], ss);
                    }
                    if (residual_out != nullptr) {
                        *reinterpret_cast<uint4*>(
                            residual_out + static_cast<int64_t>(m) * r_out_stride + col) =
                            pack_bf16x8(hf);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ss = fmaf(xf[j], xf[j], ss);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < kWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) {
            s_inv_rms = rsqrtf(tot / static_cast<float>(k) + eps);
        }
    }
    __syncthreads();

    float const inv_rms = s_inv_rms;

    if constexpr (MAX_REG_ITERS > 0) {
#pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            int const b_base = it * kBlksPerIter + warp * 8;
            int const blk = b_base + q_id;
            float y[8];
            if (blk < num_blocks) {
                int const col = blk * 32 + t * 8;
                float wf[8];
                load_norm_w8<WEIGHT_FP32>(weight, col, wf);
                if constexpr (HAS_RESIDUAL) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        y[j] = reg_h[it][j] * inv_rms * wf[j];
                    }
                } else {
                    float xf[8];
                    unpack_bf16x8(reg_x[it], xf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        y[j] = xf[j] * inv_rms * wf[j];
                    }
                }
            }
            quantize_f32x8_blk32_and_store(y, m, blk, b_base, num_blocks, k, lane, t, xq, xsf);
        }
    } else {
        for (int it = 0; it < n_iters; ++it) {
            int const b_base = it * kBlksPerIter + warp * 8;
            int const blk = b_base + q_id;
            float y[8];
            if (blk < num_blocks) {
                int const col = blk * 32 + t * 8;
                uint4 const rx = load_u32x4(x + static_cast<int64_t>(m) * x_stride + col);
                float xf[8];
                unpack_bf16x8(rx, xf);
                if constexpr (HAS_RESIDUAL) {
                    uint4 const rr = load_u32x4(residual + static_cast<int64_t>(m) * r_stride + col);
                    float rf[8];
                    unpack_bf16x8(rr, rf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) xf[j] += rf[j];
                }
                float wf[8];
                load_norm_w8<WEIGHT_FP32>(weight, col, wf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    y[j] = xf[j] * inv_rms * wf[j];
                }
            }
            quantize_f32x8_blk32_and_store(y, m, blk, b_base, num_blocks, k, lane, t, xq, xsf);
        }
    }
}

template <bool SIGMOID_GATE>
__device__ __forceinline__ float eval_gate_f32(float z) {
    float const sig = 1.0f / (1.0f + expf(-z));
    return SIGMOID_GATE ? sig : (z * sig);
}

// Zero-SMEM, zero-barrier warp-only grouped Gated RMSNorm -> MXFP8 kernel (GROUP_SIZE in {64, 128, 256}).
template <int GROUP_SIZE, bool SIGMOID_GATE, bool WEIGHT_FP32, bool NW_FULL>
__global__ void __launch_bounds__(64) qf_gated_rmsnorm_grouped_to_mxfp8_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ z,
        void const* __restrict__ weight,
        uint8_t* __restrict__ xq,
        uint8_t* __restrict__ xsf,
        int64_t x_stride,
        int64_t z_stride,
        int rows,
        int num_blocks,
        float eps,
        bool pdl) {
    static_assert(GROUP_SIZE == 64 || GROUP_SIZE == 128 || GROUP_SIZE == 256,
                  "GROUP_SIZE must be 64, 128, or 256");
    int const m = static_cast<int>(blockIdx.y);
    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const q_id = lane >> 2;
    int const t = lane & 3;
    int const b_base = (static_cast<int>(blockIdx.x) * 2 + warp) * 8;
    int const blk = b_base + q_id;
    int64_t const k = static_cast<int64_t>(num_blocks) * 32;

    pdl_wait(pdl);
    pdl_trigger(pdl);
    if (m >= rows) return;

    float xf[8];
    float zf[8];
    float ss = 0.0f;
    if (blk < num_blocks) {
        int const col = blk * 32 + t * 8;
        unpack_bf16x8(load_u32x4(x + static_cast<int64_t>(m) * x_stride + col), xf);
        unpack_bf16x8(load_u32x4(z + static_cast<int64_t>(m) * z_stride + col), zf);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ss = fmaf(xf[j], xf[j], ss);
        }
    }

    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if constexpr (GROUP_SIZE >= 128) ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    if constexpr (GROUP_SIZE >= 256) ss += __shfl_xor_sync(0xffffffffu, ss, 16);

    float const inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(GROUP_SIZE)) + eps);

    float y[8];
    if (blk < num_blocks) {
        int const col = blk * 32 + t * 8;
        int const w_col = NW_FULL ? col : (col & (GROUP_SIZE - 1));
        float wf[8];
        load_norm_w8<WEIGHT_FP32>(weight, w_col, wf);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            y[j] = xf[j] * inv_rms * wf[j] * eval_gate_f32<SIGMOID_GATE>(zf[j]);
        }
    }
    quantize_f32x8_blk32_and_store(y, m, blk, b_base, num_blocks, k, lane, t, xq, xsf);
}

// Full-row Gated RMSNorm -> MXFP8 kernel (group_size == 0 or group_size == K).
template <int THREADS, int MAX_REG_ITERS, bool SIGMOID_GATE, bool WEIGHT_FP32>
__global__ void __launch_bounds__(THREADS) qf_gated_rmsnorm_full_to_mxfp8_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ z,
        void const* __restrict__ weight,
        uint8_t* __restrict__ xq,
        uint8_t* __restrict__ xsf,
        int64_t x_stride,
        int64_t z_stride,
        int k,
        float eps,
        bool pdl) {
    constexpr int kWarps = THREADS / 32;
    constexpr int kBlksPerIter = THREADS / 4;
    constexpr int kRegSlots = (MAX_REG_ITERS > 0) ? MAX_REG_ITERS : 1;

    __shared__ float s_warp[kWarps];
    __shared__ float s_inv_rms;

    int const m = static_cast<int>(blockIdx.x);
    int const tid = static_cast<int>(threadIdx.x);
    int const warp = tid >> 5;
    int const lane = tid & 31;
    int const q_id = lane >> 2;
    int const t = lane & 3;
    int const num_blocks = k >> 5;
    int const n_iters = (num_blocks + kBlksPerIter - 1) / kBlksPerIter;

    pdl_wait(pdl);
    pdl_trigger(pdl);

    uint4 reg_x[kRegSlots];
    float ss = 0.0f;

    if constexpr (MAX_REG_ITERS > 0) {
#pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            int const b_base = it * kBlksPerIter + warp * 8;
            int const blk = b_base + q_id;
            if (blk < num_blocks) {
                int const col = blk * 32 + t * 8;
                uint4 const rx = load_u32x4(x + static_cast<int64_t>(m) * x_stride + col);
                reg_x[it] = rx;
                float xf[8];
                unpack_bf16x8(rx, xf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    ss = fmaf(xf[j], xf[j], ss);
                }
            }
        }
    } else {
        for (int it = 0; it < n_iters; ++it) {
            int const b_base = it * kBlksPerIter + warp * 8;
            int const blk = b_base + q_id;
            if (blk < num_blocks) {
                int const col = blk * 32 + t * 8;
                uint4 const rx = load_u32x4(x + static_cast<int64_t>(m) * x_stride + col);
                float xf[8];
                unpack_bf16x8(rx, xf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    ss = fmaf(xf[j], xf[j], ss);
                }
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < kWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) {
            s_inv_rms = rsqrtf(tot / static_cast<float>(k) + eps);
        }
    }
    __syncthreads();

    float const inv_rms = s_inv_rms;

    if constexpr (MAX_REG_ITERS > 0) {
#pragma unroll
        for (int it = 0; it < MAX_REG_ITERS; ++it) {
            int const b_base = it * kBlksPerIter + warp * 8;
            int const blk = b_base + q_id;
            float y[8];
            if (blk < num_blocks) {
                int const col = blk * 32 + t * 8;
                float xf[8], zf[8], wf[8];
                unpack_bf16x8(reg_x[it], xf);
                unpack_bf16x8(load_u32x4(z + static_cast<int64_t>(m) * z_stride + col), zf);
                load_norm_w8<WEIGHT_FP32>(weight, col, wf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    y[j] = xf[j] * inv_rms * wf[j] * eval_gate_f32<SIGMOID_GATE>(zf[j]);
                }
            }
            quantize_f32x8_blk32_and_store(y, m, blk, b_base, num_blocks, k, lane, t, xq, xsf);
        }
    } else {
        for (int it = 0; it < n_iters; ++it) {
            int const b_base = it * kBlksPerIter + warp * 8;
            int const blk = b_base + q_id;
            float y[8];
            if (blk < num_blocks) {
                int const col = blk * 32 + t * 8;
                float xf[8], zf[8], wf[8];
                unpack_bf16x8(load_u32x4(x + static_cast<int64_t>(m) * x_stride + col), xf);
                unpack_bf16x8(load_u32x4(z + static_cast<int64_t>(m) * z_stride + col), zf);
                load_norm_w8<WEIGHT_FP32>(weight, col, wf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    y[j] = xf[j] * inv_rms * wf[j] * eval_gate_f32<SIGMOID_GATE>(zf[j]);
                }
            }
            quantize_f32x8_blk32_and_store(y, m, blk, b_base, num_blocks, k, lane, t, xq, xsf);
        }
    }
}

template <bool HAS_RESIDUAL, bool WEIGHT_FP32>
inline void launch_rmsnorm_to_mxfp8_impl(
        cudaStream_t stream,
        bf16 const* x_ptr,
        bf16 const* r_ptr,
        void const* w_ptr,
        uint8_t* xq_ptr,
        uint8_t* xsf_ptr,
        bf16* r_out_ptr,
        int64_t xs,
        int64_t rs,
        int64_t ros,
        int m,
        int k,
        float eps,
        bool pdl) {
    dim3 const grid(m);
    if (k <= 2048) {
        launch_pdl(
            stream, grid, dim3(256), pdl,
            qf_rmsnorm_to_mxfp8_kernel<256, 1, HAS_RESIDUAL, WEIGHT_FP32>,
            x_ptr, r_ptr, w_ptr, xq_ptr, xsf_ptr, r_out_ptr, xs, rs, ros, k, eps, pdl);
    } else if (k <= 4096) {
        launch_pdl(
            stream, grid, dim3(256), pdl,
            qf_rmsnorm_to_mxfp8_kernel<256, 2, HAS_RESIDUAL, WEIGHT_FP32>,
            x_ptr, r_ptr, w_ptr, xq_ptr, xsf_ptr, r_out_ptr, xs, rs, ros, k, eps, pdl);
    } else if (k <= 16384) {
        launch_pdl(
            stream, grid, dim3(512), pdl,
            qf_rmsnorm_to_mxfp8_kernel<512, 4, HAS_RESIDUAL, WEIGHT_FP32>,
            x_ptr, r_ptr, w_ptr, xq_ptr, xsf_ptr, r_out_ptr, xs, rs, ros, k, eps, pdl);
    } else {
        launch_pdl(
            stream, grid, dim3(512), pdl,
            qf_rmsnorm_to_mxfp8_kernel<512, 0, HAS_RESIDUAL, WEIGHT_FP32>,
            x_ptr, r_ptr, w_ptr, xq_ptr, xsf_ptr, r_out_ptr, xs, rs, ros, k, eps, pdl);
    }
}

template <bool SIGMOID_GATE, bool WEIGHT_FP32>
inline void launch_gated_rmsnorm_full_impl(
        cudaStream_t stream,
        bf16 const* x_ptr,
        bf16 const* z_ptr,
        void const* w_ptr,
        uint8_t* xq_ptr,
        uint8_t* xsf_ptr,
        int64_t xs,
        int64_t zs,
        int m,
        int k,
        float eps,
        bool pdl) {
    dim3 const grid(m);
    if (k <= 2048) {
        launch_pdl(
            stream, grid, dim3(256), pdl,
            qf_gated_rmsnorm_full_to_mxfp8_kernel<256, 1, SIGMOID_GATE, WEIGHT_FP32>,
            x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr, xs, zs, k, eps, pdl);
    } else if (k <= 4096) {
        launch_pdl(
            stream, grid, dim3(256), pdl,
            qf_gated_rmsnorm_full_to_mxfp8_kernel<256, 2, SIGMOID_GATE, WEIGHT_FP32>,
            x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr, xs, zs, k, eps, pdl);
    } else if (k <= 16384) {
        launch_pdl(
            stream, grid, dim3(512), pdl,
            qf_gated_rmsnorm_full_to_mxfp8_kernel<512, 4, SIGMOID_GATE, WEIGHT_FP32>,
            x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr, xs, zs, k, eps, pdl);
    } else {
        launch_pdl(
            stream, grid, dim3(512), pdl,
            qf_gated_rmsnorm_full_to_mxfp8_kernel<512, 0, SIGMOID_GATE, WEIGHT_FP32>,
            x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr, xs, zs, k, eps, pdl);
    }
}

template <int GROUP_SIZE, bool SIGMOID_GATE, bool WEIGHT_FP32>
inline void launch_gated_rmsnorm_grouped_impl(
        cudaStream_t stream,
        bf16 const* x_ptr,
        bf16 const* z_ptr,
        void const* w_ptr,
        uint8_t* xq_ptr,
        uint8_t* xsf_ptr,
        int64_t xs,
        int64_t zs,
        int m,
        int num_blocks,
        float eps,
        bool nw_full,
        bool pdl) {
    dim3 const grid((num_blocks + 15) / 16, m);
    if (nw_full) {
        launch_pdl(
            stream, grid, dim3(64), pdl,
            qf_gated_rmsnorm_grouped_to_mxfp8_kernel<GROUP_SIZE, SIGMOID_GATE, WEIGHT_FP32, true>,
            x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr, xs, zs, m, num_blocks, eps, pdl);
    } else {
        launch_pdl(
            stream, grid, dim3(64), pdl,
            qf_gated_rmsnorm_grouped_to_mxfp8_kernel<GROUP_SIZE, SIGMOID_GATE, WEIGHT_FP32, false>,
            x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr, xs, zs, m, num_blocks, eps, pdl);
    }
}

template <int WARPS_N, int RN, int MIN_CTAS>
inline void launch_mxf8_preq_direct(
        const at::Tensor& xq,
        cudaStream_t stream,
        uint8_t const* xq_ptr,
        uint8_t const* xsf_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        int split_k,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit) {
    constexpr int kTileN = WARPS_N * RN * 16;
    int const blocks = (n + kTileN - 1) / kTileN;
    int const threads = WARPS_N * 32;
    int const aligned_blks = num_blocks >> 2;
    int const eff_sk = std::min(split_k, std::max(1, aligned_blks));
    if (eff_sk > 1) {
        float* ws_buf = try_get_ws(xq, stream, static_cast<int64_t>(eff_sk) * m * n);
        if (ws_buf != nullptr) {
            launch_mxf8_preq_tc_nb<WARPS_N, RN, MIN_CTAS, true>(
                stream, dim3(blocks, eff_sk), dim3(threads),
                xq_ptr, xsf_ptr, w_ptr, s_ptr, nullptr, static_cast<void*>(ws_buf),
                ws, ss, os, m, n, num_blocks, eff_sk, bias_fp32, pdl, out_fp32,
                0.0f, 0.0f);
            launch_splitk_reduce(
                stream, ws_buf, bias_ptr, out_ptr, os, m, n, eff_sk, bias_fp32, pdl, out_fp32,
                clamp_limit, inv_clamp_limit);
            return;
        }
    }
    launch_mxf8_preq_tc_nb<WARPS_N, RN, MIN_CTAS, false>(
        stream, dim3(blocks), dim3(threads),
        xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
        ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32,
        clamp_limit, inv_clamp_limit);
}

inline void dispatch_mxf8_preq_direct(
        const at::Tensor& xq,
        cudaStream_t stream,
        uint8_t const* xq_ptr,
        uint8_t const* xsf_ptr,
        uint8_t const* w_ptr,
        uint8_t const* s_ptr,
        void const* bias_ptr,
        void* out_ptr,
        int64_t ws,
        int64_t ss,
        int64_t os,
        int m,
        int n,
        int num_blocks,
        bool bias_fp32,
        bool pdl,
        bool out_fp32,
        float clamp_limit,
        float inv_clamp_limit,
        int64_t variant) {
    if (variant == 60) {
        launch_mxf8_preq_direct<6, 1, 3>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 61) {
        launch_mxf8_preq_direct<8, 1, 2>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 62) {
        launch_mxf8_preq_direct<4, 2, 2>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 63) {
        launch_mxf8_preq_direct<6, 2, 2>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 64) {
        launch_mxf8_preq_direct<8, 1, 2>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 65) {
        launch_mxf8_preq_direct<6, 1, 3>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 5, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 66) {
        launch_mxf8_preq_direct<6, 1, 3>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 67) {
        launch_mxf8_preq_direct<6, 1, 3>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 68) {
        launch_mxf8_preq_direct<4, 1, 4>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }
    if (variant == 69) {
        launch_mxf8_preq_direct<2, 1, 4>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        return;
    }

    // Auto wave-balanced <= 188-CTA pre-quantized mxf8f6f4 TC dispatch:
    if (n <= 1024) {
        launch_mxf8_preq_direct<8, 1, 2>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    } else if (num_blocks < 64) {
        launch_mxf8_preq_direct<4, 1, 4>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    } else if (n <= 3072) {
        if (num_blocks >= 192) {
            launch_mxf8_preq_direct<8, 1, 2>(
                xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                ws, ss, os, m, n, num_blocks, 6, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        } else {
            launch_mxf8_preq_direct<4, 1, 4>(
                xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
        }
    } else if (n <= 5120) {
        launch_mxf8_preq_direct<6, 1, 3>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 3, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    } else if (n <= 8192) {
        launch_mxf8_preq_direct<6, 1, 3>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    } else if (m <= 16) {
        launch_mxf8_preq_direct<6, 1, 3>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 1, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    } else {
        launch_mxf8_preq_direct<6, 1, 3>(
            xq, stream, xq_ptr, xsf_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            ws, ss, os, m, n, num_blocks, 2, bias_fp32, pdl, out_fp32, clamp_limit, inv_clamp_limit);
    }
}

}  // namespace mxfp8_gemv

bool mxfp8_w8a16_prealloc(
        const at::Tensor& like, int64_t max_m, int64_t max_n, int64_t max_splits) {
    TORCH_CHECK(like.is_cuda(), "mxfp8_w8a16_prealloc: CUDA tensor required");
    c10::cuda::CUDAGuard const guard(like.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t const eff_max_m = std::max<int64_t>(mxfp8_gemv::kMaxRows, max_m);
    int64_t const max_elems =
        eff_max_m * std::max<int64_t>(1, max_n) * std::max<int64_t>(1, max_splits);
    int64_t const need_xq =
        std::max<int64_t>(eff_max_m * mxfp8_gemv::kDefaultPreQMaxK, mxfp8_gemv::kDefaultPreQBytes);
    int64_t const need_xsf = std::max<int64_t>(
        eff_max_m * (mxfp8_gemv::kDefaultPreQMaxK / 32), mxfp8_gemv::kDefaultPreQSFBytes);
    if (mxfp8_gemv::stream_is_capturing(stream)) {
        return mxfp8_gemv::g_ws.buf.defined() &&
               mxfp8_gemv::g_ws.buf.device() == like.device() &&
               mxfp8_gemv::g_ws.cap_elems >= max_elems &&
               mxfp8_gemv::g_ws.xq.defined() &&
               mxfp8_gemv::g_ws.xq.device() == like.device() &&
               mxfp8_gemv::g_ws.cap_xq_bytes >= need_xq &&
               mxfp8_gemv::g_ws.xsf.defined() &&
               mxfp8_gemv::g_ws.xsf.device() == like.device() &&
               mxfp8_gemv::g_ws.cap_xsf_bytes >= need_xsf;
    }
    int64_t const need = std::max<int64_t>(max_elems, 1LL << 23);
    if (mxfp8_gemv::g_ws.cap_elems < need ||
        !mxfp8_gemv::g_ws.buf.defined() ||
        mxfp8_gemv::g_ws.buf.device() != like.device()) {
        mxfp8_gemv::g_ws.buf = at::empty({need}, like.options().dtype(at::kFloat));
        mxfp8_gemv::g_ws.cap_elems = need;
    }
    mxfp8_gemv::ensure_preq_ws_uncaptured(like, need_xq, need_xsf);
    return true;
}

// variant:
//   0: auto (M==1..4 & calibrated narrow M==5..16 -> exact W8A16 FMA/FP16-TC;
//            wide-N/short-K M==5..16 & ALL M==17..64 -> SM120 native hardware mxf8f6f4 TC)
//   1: force FMA (auto FMA geometry; 8-row slices when M > 8)
//   2: force W8A16 TC (auto SM120 BF16/FP16 TC geometry; 16-row slices when M > 16)
//   3: force SM120 native hardware MXFP8 `mxf8f6f4` TC inline (auto <= 188-CTA geometry, M=1..64)
//   4: force SM120 pre-quantized 2-launch `mxf8f6f4` TC (auto <= 188-CTA geometry, M=1..64)
//  10..29: explicit W8A16 TC / Wide-N FP16-TC geometry overrides
//  31..37: explicit FMA geometry overrides (subvar = variant - 30)
//  40..53: explicit Cycle 3 inline `mxf8f6f4` TC geometry overrides
//  54..59: explicit zero-tail-wave (<= 188-CTA) inline `mxf8f6f4` TC geometry overrides
//  60..69: explicit pre-quantized 2-launch (<= 188-CTA) `mxf8f6f4` TC geometry overrides
// clamp_limit:
//   <= 0.0: disabled (standard linear epilogue)
//    > 0.0: fused NaN-safe BF16 clamped_relu2(y, clamp_limit) epilogue in registers
at::Tensor mxfp8_w8a16_gemv(
        const at::Tensor& x,
        const at::Tensor& weight,
        const at::Tensor& weight_scale_inv,
        const c10::optional<at::Tensor>& out,
        const c10::optional<at::Tensor>& bias,
        bool pdl,
        int64_t variant,
        double clamp_limit) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scale_inv.is_cuda(),
                "mxfp8_w8a16_gemv: CUDA tensors required");
    TORCH_CHECK(x.device() == weight.device() && x.device() == weight_scale_inv.device(),
                "mxfp8_w8a16_gemv: all tensors must share device");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && weight_scale_inv.dim() == 2,
                "mxfp8_w8a16_gemv: 2D x, weight, weight_scale_inv required");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16,
                "mxfp8_w8a16_gemv: x must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn || weight.scalar_type() == at::kByte,
                "mxfp8_w8a16_gemv: weight must be float8_e4m3fn or uint8");
    TORCH_CHECK(weight_scale_inv.element_size() == 1 &&
                    weight_scale_inv.scalar_type() != at::kBool &&
                    weight_scale_inv.scalar_type() != at::kChar &&
                    weight_scale_inv.scalar_type() != at::kFloat8_e4m3fn &&
                    weight_scale_inv.scalar_type() != at::kFloat8_e5m2,
                "mxfp8_w8a16_gemv: weight_scale_inv must be uint8 or float8_e8m0fnu");
    TORCH_CHECK(x.stride(1) == 1 && weight.stride(1) == 1 && weight_scale_inv.stride(1) == 1,
                "mxfp8_w8a16_gemv: row-contiguous (stride(1)==1) tensors required");
    TORCH_CHECK(clamp_limit == 0.0 || (std::isfinite(clamp_limit) && clamp_limit > 0.0),
                "mxfp8_w8a16_gemv: clamp_limit must be 0.0 (disabled) or a finite positive float");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    int const n = static_cast<int>(weight.size(0));
    TORCH_CHECK(weight.size(1) == k, "mxfp8_w8a16_gemv: weight K mismatch");
    if (m == 0) {
        return mxfp8_gemv::resolve_out_tensor(x, out, 0, n);
    }
    TORCH_CHECK(m >= 1 && m <= mxfp8_gemv::kMaxRows, "mxfp8_w8a16_gemv: M must be in 1..64");
    TORCH_CHECK(k >= 128 && (k % 128 == 0),
                "mxfp8_w8a16_gemv: K must be a positive multiple of 128");
    TORCH_CHECK(n >= 1, "mxfp8_w8a16_gemv: N must be positive");
    TORCH_CHECK(weight_scale_inv.size(0) == n && weight_scale_inv.size(1) == k / 32,
                "mxfp8_w8a16_gemv: weight_scale_inv shape must be [N, K/32]");
    TORCH_CHECK((x.stride(0) % 16 == 0) && (weight.stride(0) % 32 == 0) &&
                    (weight_scale_inv.stride(0) % 4 == 0),
                "mxfp8_w8a16_gemv: row strides must satisfy x%16==0, w%32==0, scale%4==0");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 31u) == 0u &&
                    (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 31u) == 0u &&
                    (reinterpret_cast<uintptr_t>(weight_scale_inv.data_ptr()) & 3u) == 0u,
                "mxfp8_w8a16_gemv: x(32B), weight(32B), weight_scale_inv(4B) alignment required");

    void const* bias_ptr = nullptr;
    bool bias_fp32 = false;
    if (bias.has_value() && bias.value().defined()) {
        const at::Tensor& b = bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == x.device(),
                    "mxfp8_w8a16_gemv: bias must be on x.device");
        TORCH_CHECK(b.dim() == 1 && b.size(0) == n && b.is_contiguous(),
                    "mxfp8_w8a16_gemv: bias must be contiguous 1D [N]");
        TORCH_CHECK(b.scalar_type() == at::kBFloat16 || b.scalar_type() == at::kFloat,
                    "mxfp8_w8a16_gemv: bias dtype must be bfloat16 or float32");
        bias_ptr = b.data_ptr();
        bias_fp32 = (b.scalar_type() == at::kFloat);
    }

    at::Tensor y = mxfp8_gemv::resolve_out_tensor(x, out, m, n);
    bool const out_fp32 = (y.scalar_type() == at::kFloat);
    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto const* x_ptr = reinterpret_cast<mxfp8_gemv::bf16 const*>(x.data_ptr());
    auto const* w_ptr = reinterpret_cast<uint8_t const*>(weight.data_ptr());
    auto const* s_ptr = reinterpret_cast<uint8_t const*>(weight_scale_inv.data_ptr());
    void* out_ptr = y.data_ptr();
    int64_t const xs = x.stride(0);
    int64_t const ws = weight.stride(0);
    int64_t const ss = weight_scale_inv.stride(0);
    int64_t const os = y.stride(0);
    int const num_blocks = k / 32;
    float const clim = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
    float const inv_clim = (clim > 0.0f) ? static_cast<float>(1.0 / clamp_limit) : 0.0f;

    if (variant == 1 || (variant >= 31 && variant <= 37)) {
        int64_t const subvar = (variant == 1) ? 0 : (variant - 30);
        mxfp8_gemv::dispatch_fma_any_m(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clim, inv_clim, subvar);
        return y;
    }

    if (variant == 2 || (variant >= 10 && variant <= 29)) {
        for (int m0 = 0; m0 < m; m0 += 16) {
            int const chunk = std::min(16, m - m0);
            mxfp8_gemv::bf16 const* x_sl = x_ptr + static_cast<int64_t>(m0) * xs;
            void* out_sl = out_fp32
                               ? static_cast<void*>(reinterpret_cast<float*>(out_ptr) + static_cast<int64_t>(m0) * os)
                               : static_cast<void*>(reinterpret_cast<mxfp8_gemv::bf16*>(out_ptr) + static_cast<int64_t>(m0) * os);
            mxfp8_gemv::dispatch_tc(
                x, stream, x_sl, w_ptr, s_ptr, bias_ptr, out_sl,
                xs, ws, ss, os, chunk, n, num_blocks, bias_fp32, pdl, out_fp32,
                clim, inv_clim, variant);
        }
        return y;
    }

    if (variant == 3 || variant == 4 || (variant >= 40 && variant <= 69)) {
        mxfp8_gemv::dispatch_mxf8_tc(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clim, inv_clim, variant);
        return y;
    }

    // Explicit SM120 DSMEM 2/4-CTA Cluster Split-K (variant == 5 auto, 70..75 explicit geometries).
    if (variant == 5 || (variant >= 70 && variant <= 75)) {
        bool all_ok = true;
        for (int m0 = 0; m0 < m; m0 += 16) {
            int const chunk = std::min(16, m - m0);
            mxfp8_gemv::bf16 const* x_sl = x_ptr + static_cast<int64_t>(m0) * xs;
            void* out_sl = out_fp32
                               ? static_cast<void*>(reinterpret_cast<float*>(out_ptr) + static_cast<int64_t>(m0) * os)
                               : static_cast<void*>(reinterpret_cast<mxfp8_gemv::bf16*>(out_ptr) + static_cast<int64_t>(m0) * os);
            if (!mxfp8_gemv::dispatch_dsmem(
                    stream, x_sl, w_ptr, s_ptr, bias_ptr, out_sl,
                    xs, ws, ss, os, chunk, n, num_blocks, bias_fp32, pdl, out_fp32,
                    clim, inv_clim, variant)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) return y;
        // Graceful fallback if cluster launch is unavailable on the current device/runtime.
        for (int m0 = 0; m0 < m; m0 += 16) {
            int const chunk = std::min(16, m - m0);
            mxfp8_gemv::bf16 const* x_sl = x_ptr + static_cast<int64_t>(m0) * xs;
            void* out_sl = out_fp32
                               ? static_cast<void*>(reinterpret_cast<float*>(out_ptr) + static_cast<int64_t>(m0) * os)
                               : static_cast<void*>(reinterpret_cast<mxfp8_gemv::bf16*>(out_ptr) + static_cast<int64_t>(m0) * os);
            mxfp8_gemv::dispatch_tc(
                x, stream, x_sl, w_ptr, s_ptr, bias_ptr, out_sl,
                xs, ws, ss, os, chunk, n, num_blocks, bias_fp32, pdl, out_fp32,
                clim, inv_clim, 0);
        }
        return y;
    }

    // Explicit single-launch (SK=1) latent decode fast-path overrides (76..79):
    //   76: Zero-SMEM Batched FMA WARPS=2, RPW=1, SK=1 (384 CTAs on N=768, 0 split-K reduce)
    //   77: Single-launch In-CTA mxf8f6f4 TC WARPS_K=6, CK=1 (192 CTAs on N=3072 K=768, 0 K-loop)
    //   78: Single-launch DSMEM mxf8f6f4 TC WARPS_K=6, CK=4 (192 CTAs on N=768 K=3072, 0 K-loop)
    //   79: Single-launch In-CTA mxf8f6f4 TC WARPS_K=8, CK=1 (non-cluster fallback)
    if (variant == 76) {
        mxfp8_gemv::dispatch_fma_any_m(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clim, inv_clim, 4);
        return y;
    }
    if (variant >= 77 && variant <= 79) {
        if (variant == 77) {
            mxfp8_gemv::launch_mxf8_sk1<6, 1>(
                stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clim, inv_clim);
        } else if (variant == 78) {
            if (!mxfp8_gemv::launch_mxf8_sk1<6, 4>(
                    stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clim, inv_clim)) {
                mxfp8_gemv::launch_mxf8_sk1<8, 1>(
                    stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clim, inv_clim);
            }
        } else {
            mxfp8_gemv::launch_mxf8_sk1<8, 1>(
                stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clim, inv_clim);
        }
        return y;
    }

    // Opt-in SM120 DSMEM Cluster Split-K for M=1..16 (QUASAR_MXFP8_DSMEM=1, default 0).
    if (m <= 16 && num_blocks >= 32 && mxfp8_gemv::dsmem_enabled()) {
        if (mxfp8_gemv::dispatch_dsmem(
                stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
                clim, inv_clim, 5)) {
            return y;
        }
    }

    // Single-launch (SK=1, 0 split-K reduce launch, 0 FP32 workspace roundtrip, <=38.4 KiB SMEM = 2 CTA/SM)
    // fast paths for NemoChonk latent projections:
    //   - `fc2_latent` (N <= 6144, K < 2048, M = 4..64): 1-launch WARPS_K=6 mxf8f6f4 TC (0 K-loop at K=768!),
    //     eliminating the M=17..64 split-K cliff under NEXTN steps=4.
    //   - `fc1_latent` (N <= 1024, K >= 3072):
    //       * M = 2..4: 1-launch zero-SMEM FMA WARPS=2 SK=1 (384 CTAs, 0 SMEM, 0 sync)
    //       * M = 5..16: 1-launch DSMEM CK=4 WARPS_K=6 mxf8f6f4 TC (192 CTAs, 0 K-loop),
    //                    falling back to 1-launch FMA (M<=8) or CK=1 WARPS_K=8 mxf8f6f4 TC
    if (m >= 4 && m <= 64 && n <= 6144 && num_blocks < 64) {
        mxfp8_gemv::launch_mxf8_sk1<6, 1>(
            stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clim, inv_clim);
        return y;
    }
    if (m >= 2 && m <= 16 && n <= 1024 && num_blocks >= 96) {
        if (m <= 4) {
            mxfp8_gemv::dispatch_fma_any_m(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
                clim, inv_clim, 4);
            return y;
        }
        if (mxfp8_gemv::latent_dsmem_enabled() && (num_blocks >= 16)) {
            if (mxfp8_gemv::launch_mxf8_sk1<6, 4>(
                    stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                    xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clim, inv_clim)) {
                return y;
            }
        }
        if (m <= 8) {
            mxfp8_gemv::dispatch_fma_any_m(
                x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
                clim, inv_clim, 4);
        } else {
            mxfp8_gemv::launch_mxf8_sk1<8, 1>(
                stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
                xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32, clim, inv_clim);
        }
        return y;
    }

    // Auto dispatch (variant == 0), calibrated on 208 MiB Cold-L2 SM120 vs FlashInfer:
    //   - Pre-quantized 2-launch `mxf8f6f4` TC (variant=4) on its proven winners:
    //       * dense_mlp_down (N<=3072, K>=8192) M=17..64: v64 (40.5/42.5 us vs 57.9/58.7 us FI, 1.38-1.43x)
    //       * fc1_latent (N<=1024, K>=3072) M=33..64: v64 (12.3 us vs 14.0 us FI, 1.14x)
    //       * dense_mlp_up (N>8192) M=49..64: v67 (38.7 us vs 41.3 us FI+relu2, 1.07x)
    //   - Single-launch inline `mxf8f6f4` TC on its proven winners:
    //       * fc1_latent (N<=1024, K>=3072) M=4..32: v51 (9.4-10.7 us, 1.25-1.41x)
    //       * fc2_latent (K<3072, N<=3072) M=4..32: v54 (8.1-8.4 us vs 8.5-9.0 us FI, 1.05-1.11x)
    //       * dense_mlp_down (N<=3072, K>=8192) M=9..16: v54 (33.4-33.5 us vs 35.0-35.8 us W8A16, 1.73x FI)
    //       * o_proj (1024<N<=3072, 3072<=K<8192) M=13..32: v54 (14.5/16.4 us vs 18.0/18.4 us FI, 1.12-1.24x)
    //   - All other M in 1..16: exact W8A16 FMA / BF16-TC / Wide-N FP16-TC.
    bool const use_preq_tc =
        (m > 16 && n <= 3072 && num_blocks >= 192) ||
        (m > 32 && n <= 1024 && num_blocks >= 96) ||
        (m > 48 && n > 8192);
    if (use_preq_tc) {
        mxfp8_gemv::dispatch_mxf8_tc(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clim, inv_clim, 4);
        return y;
    }

    bool const use_mxf8_tc =
        (m > 16) ||
        (m >= 4 && n <= 1024 && num_blocks >= 96) ||
        (m >= 4 && n <= 3072 && num_blocks < 64) ||
        (m >= 9 && n <= 3072 && num_blocks >= 192) ||
        (m >= 13 && n <= 3072 && num_blocks >= 96 && num_blocks < 192);

    if (use_mxf8_tc) {
        mxfp8_gemv::dispatch_mxf8_tc(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clim, inv_clim, 0);
        return y;
    }

    bool const use_fma =
        (m == 1) ||
        (m <= 3 && n <= 1024) ||
        (m <= 3 && num_blocks < 96);

    if (use_fma) {
        mxfp8_gemv::dispatch_fma_any_m(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clim, inv_clim, 0);
    } else {
        mxfp8_gemv::dispatch_tc(
            x, stream, x_ptr, w_ptr, s_ptr, bias_ptr, out_ptr,
            xs, ws, ss, os, m, n, num_blocks, bias_fp32, pdl, out_fp32,
            clim, inv_clim, 0);
    }
    return y;
}

// Zero-BF16-Intermediate fused RMSNorm (+ optional residual add) -> MXFP8 (E4M3 + UE8M0).
// Directly emits `(xq [M, K] float8_e4m3fn, xsf [M, K/32] uint8)` in the exact row-major
// layout consumed by `mxfp8_gemm_preq` / `mxfp8_gemm_mxf8_preq_tc_kernel`.
// If `residual` and `residual_out` are both provided (e.g. `residual_out=residual` for
// in-place update), writes `bf16(x + residual)` to `residual_out`.
std::tuple<at::Tensor, at::Tensor> qf_rmsnorm_to_mxfp8(
        const at::Tensor& x,
        const at::Tensor& weight,
        double eps,
        const c10::optional<at::Tensor>& residual,
        const c10::optional<at::Tensor>& xq_out,
        const c10::optional<at::Tensor>& xsf_out,
        const c10::optional<at::Tensor>& residual_out,
        bool pdl) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "qf_rmsnorm_to_mxfp8: CUDA tensors required");
    TORCH_CHECK(x.device() == weight.device(), "qf_rmsnorm_to_mxfp8: device mismatch");
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1,
                "qf_rmsnorm_to_mxfp8: x must be row-contiguous 2D bfloat16");
    TORCH_CHECK(weight.dim() == 1 && weight.is_contiguous() &&
                    (weight.scalar_type() == at::kBFloat16 || weight.scalar_type() == at::kFloat),
                "qf_rmsnorm_to_mxfp8: weight must be contiguous 1D bfloat16 or float32");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    TORCH_CHECK(k >= 128 && (k % 128 == 0),
                "qf_rmsnorm_to_mxfp8: K must be a positive multiple of 128");
    TORCH_CHECK(weight.size(0) == k, "qf_rmsnorm_to_mxfp8: weight length must equal K");
    TORCH_CHECK((x.stride(0) % 8 == 0) && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u,
                "qf_rmsnorm_to_mxfp8: x must be 16B aligned with stride(0) % 8 == 0");

    int const num_blocks = k / 32;
    at::Tensor xq = (xq_out.has_value() && xq_out.value().defined())
                        ? xq_out.value()
                        : at::empty({m, k}, x.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor xsf = (xsf_out.has_value() && xsf_out.value().defined())
                         ? xsf_out.value()
                         : at::empty({m, num_blocks}, x.options().dtype(at::kByte));

    TORCH_CHECK(xq.is_cuda() && xq.device() == x.device() && xq.dim() == 2 &&
                    xq.size(0) == m && xq.size(1) == k && xq.is_contiguous() &&
                    (xq.scalar_type() == at::kFloat8_e4m3fn || xq.scalar_type() == at::kByte),
                "qf_rmsnorm_to_mxfp8: xq_out must be contiguous [M, K] float8_e4m3fn/uint8");
    TORCH_CHECK(xsf.is_cuda() && xsf.device() == x.device() && xsf.dim() == 2 &&
                    xsf.size(0) == m && xsf.size(1) == num_blocks && xsf.is_contiguous() &&
                    xsf.element_size() == 1,
                "qf_rmsnorm_to_mxfp8: xsf_out must be contiguous [M, K/32] uint8/e8m0");

    if (m == 0) {
        return std::make_tuple(xq, xsf);
    }

    bool const has_res = residual.has_value() && residual.value().defined();
    mxfp8_gemv::bf16 const* r_ptr = nullptr;
    int64_t r_stride = 0;
    if (has_res) {
        const at::Tensor& r = residual.value();
        TORCH_CHECK(r.is_cuda() && r.device() == x.device() && r.dim() == 2 &&
                        r.size(0) == m && r.size(1) == k &&
                        r.scalar_type() == at::kBFloat16 && r.stride(1) == 1 &&
                        (r.stride(0) % 8 == 0) &&
                        (reinterpret_cast<uintptr_t>(r.data_ptr()) & 15u) == 0u,
                    "qf_rmsnorm_to_mxfp8: residual must be 16B-aligned row-contiguous [M, K] bf16");
        r_ptr = reinterpret_cast<mxfp8_gemv::bf16 const*>(r.data_ptr());
        r_stride = r.stride(0);
    }

    mxfp8_gemv::bf16* r_out_ptr = nullptr;
    int64_t r_out_stride = 0;
    if (residual_out.has_value() && residual_out.value().defined()) {
        TORCH_CHECK(has_res, "qf_rmsnorm_to_mxfp8: residual_out requires residual");
        const at::Tensor& ro = residual_out.value();
        TORCH_CHECK(ro.is_cuda() && ro.device() == x.device() && ro.dim() == 2 &&
                        ro.size(0) == m && ro.size(1) == k &&
                        ro.scalar_type() == at::kBFloat16 && ro.stride(1) == 1 &&
                        (ro.stride(0) % 8 == 0) &&
                        (reinterpret_cast<uintptr_t>(ro.data_ptr()) & 15u) == 0u,
                    "qf_rmsnorm_to_mxfp8: residual_out must be 16B-aligned row-contiguous [M, K] bf16");
        r_out_ptr = reinterpret_cast<mxfp8_gemv::bf16*>(ro.data_ptr());
        r_out_stride = ro.stride(0);
    }

    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto const* x_ptr = reinterpret_cast<mxfp8_gemv::bf16 const*>(x.data_ptr());
    void const* w_ptr = weight.data_ptr();
    auto* xq_ptr = reinterpret_cast<uint8_t*>(xq.data_ptr());
    auto* xsf_ptr = reinterpret_cast<uint8_t*>(xsf.data_ptr());
    bool const w_fp32 = (weight.scalar_type() == at::kFloat);
    float const eps_f = static_cast<float>(eps);

    if (has_res) {
        if (w_fp32) {
            mxfp8_gemv::launch_rmsnorm_to_mxfp8_impl<true, true>(
                stream, x_ptr, r_ptr, w_ptr, xq_ptr, xsf_ptr, r_out_ptr,
                x.stride(0), r_stride, r_out_stride, m, k, eps_f, pdl);
        } else {
            mxfp8_gemv::launch_rmsnorm_to_mxfp8_impl<true, false>(
                stream, x_ptr, r_ptr, w_ptr, xq_ptr, xsf_ptr, r_out_ptr,
                x.stride(0), r_stride, r_out_stride, m, k, eps_f, pdl);
        }
    } else {
        if (w_fp32) {
            mxfp8_gemv::launch_rmsnorm_to_mxfp8_impl<false, true>(
                stream, x_ptr, nullptr, w_ptr, xq_ptr, xsf_ptr, nullptr,
                x.stride(0), 0, 0, m, k, eps_f, pdl);
        } else {
            mxfp8_gemv::launch_rmsnorm_to_mxfp8_impl<false, false>(
                stream, x_ptr, nullptr, w_ptr, xq_ptr, xsf_ptr, nullptr,
                x.stride(0), 0, 0, m, k, eps_f, pdl);
        }
    }
    return std::make_tuple(xq, xsf);
}

// Zero-BF16-Intermediate fused Gated RMSNorm (SiLU or Sigmoid gate, full-row or grouped
// G in {64, 128, 256}) -> MXFP8 (E4M3 + UE8M0).
std::tuple<at::Tensor, at::Tensor> qf_gated_rmsnorm_to_mxfp8(
        const at::Tensor& x,
        const at::Tensor& z,
        const at::Tensor& weight,
        double eps,
        int64_t group_size,
        bool sigmoid_gate,
        const c10::optional<at::Tensor>& xq_out,
        const c10::optional<at::Tensor>& xsf_out,
        bool pdl) {
    TORCH_CHECK(x.is_cuda() && z.is_cuda() && weight.is_cuda(),
                "qf_gated_rmsnorm_to_mxfp8: CUDA tensors required");
    TORCH_CHECK(x.device() == z.device() && x.device() == weight.device(),
                "qf_gated_rmsnorm_to_mxfp8: device mismatch");
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1,
                "qf_gated_rmsnorm_to_mxfp8: x must be row-contiguous 2D bfloat16");
    TORCH_CHECK(z.dim() == 2 && z.scalar_type() == at::kBFloat16 && z.stride(1) == 1 &&
                    z.size(0) == x.size(0) && z.size(1) == x.size(1),
                "qf_gated_rmsnorm_to_mxfp8: z must be row-contiguous [M, K] bfloat16");
    TORCH_CHECK(weight.dim() == 1 && weight.is_contiguous() &&
                    (weight.scalar_type() == at::kBFloat16 || weight.scalar_type() == at::kFloat),
                "qf_gated_rmsnorm_to_mxfp8: weight must be contiguous 1D bfloat16 or float32");

    int const m = static_cast<int>(x.size(0));
    int const k = static_cast<int>(x.size(1));
    TORCH_CHECK(k >= 128 && (k % 128 == 0),
                "qf_gated_rmsnorm_to_mxfp8: K must be a positive multiple of 128");
    TORCH_CHECK((x.stride(0) % 8 == 0) && (z.stride(0) % 8 == 0) &&
                    (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u &&
                    (reinterpret_cast<uintptr_t>(z.data_ptr()) & 15u) == 0u,
                "qf_gated_rmsnorm_to_mxfp8: x and z must be 16B aligned with stride(0) % 8 == 0");

    int const num_blocks = k / 32;
    at::Tensor xq = (xq_out.has_value() && xq_out.value().defined())
                        ? xq_out.value()
                        : at::empty({m, k}, x.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor xsf = (xsf_out.has_value() && xsf_out.value().defined())
                         ? xsf_out.value()
                         : at::empty({m, num_blocks}, x.options().dtype(at::kByte));

    TORCH_CHECK(xq.is_cuda() && xq.device() == x.device() && xq.dim() == 2 &&
                    xq.size(0) == m && xq.size(1) == k && xq.is_contiguous() &&
                    (xq.scalar_type() == at::kFloat8_e4m3fn || xq.scalar_type() == at::kByte),
                "qf_gated_rmsnorm_to_mxfp8: xq_out must be contiguous [M, K] float8_e4m3fn/uint8");
    TORCH_CHECK(xsf.is_cuda() && xsf.device() == x.device() && xsf.dim() == 2 &&
                    xsf.size(0) == m && xsf.size(1) == num_blocks && xsf.is_contiguous() &&
                    xsf.element_size() == 1,
                "qf_gated_rmsnorm_to_mxfp8: xsf_out must be contiguous [M, K/32] uint8/e8m0");

    bool const full_row = (group_size <= 0 || group_size == k);
    bool const nw_full = (weight.size(0) == k);
    if (full_row) {
        TORCH_CHECK(nw_full, "qf_gated_rmsnorm_to_mxfp8: full-row mode requires weight.size(0) == K");
    } else {
        TORCH_CHECK(group_size == 64 || group_size == 128 || group_size == 256,
                    "qf_gated_rmsnorm_to_mxfp8: grouped mode requires group_size in {64, 128, 256} or 0/K");
        TORCH_CHECK((k % group_size) == 0,
                    "qf_gated_rmsnorm_to_mxfp8: K must be divisible by group_size");
        TORCH_CHECK(nw_full || weight.size(0) == group_size,
                    "qf_gated_rmsnorm_to_mxfp8: weight length must equal K or group_size");
    }

    if (m == 0) {
        return std::make_tuple(xq, xsf);
    }

    c10::cuda::CUDAGuard const guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto const* x_ptr = reinterpret_cast<mxfp8_gemv::bf16 const*>(x.data_ptr());
    auto const* z_ptr = reinterpret_cast<mxfp8_gemv::bf16 const*>(z.data_ptr());
    void const* w_ptr = weight.data_ptr();
    auto* xq_ptr = reinterpret_cast<uint8_t*>(xq.data_ptr());
    auto* xsf_ptr = reinterpret_cast<uint8_t*>(xsf.data_ptr());
    bool const w_fp32 = (weight.scalar_type() == at::kFloat);
    float const eps_f = static_cast<float>(eps);

    if (full_row) {
        if (sigmoid_gate) {
            if (w_fp32) {
                mxfp8_gemv::launch_gated_rmsnorm_full_impl<true, true>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, k, eps_f, pdl);
            } else {
                mxfp8_gemv::launch_gated_rmsnorm_full_impl<true, false>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, k, eps_f, pdl);
            }
        } else {
            if (w_fp32) {
                mxfp8_gemv::launch_gated_rmsnorm_full_impl<false, true>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, k, eps_f, pdl);
            } else {
                mxfp8_gemv::launch_gated_rmsnorm_full_impl<false, false>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, k, eps_f, pdl);
            }
        }
    } else if (group_size == 64) {
        if (sigmoid_gate) {
            if (w_fp32) {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<64, true, true>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            } else {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<64, true, false>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            }
        } else {
            if (w_fp32) {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<64, false, true>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            } else {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<64, false, false>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            }
        }
    } else if (group_size == 128) {
        if (sigmoid_gate) {
            if (w_fp32) {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<128, true, true>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            } else {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<128, true, false>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            }
        } else {
            if (w_fp32) {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<128, false, true>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            } else {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<128, false, false>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            }
        }
    } else {
        if (sigmoid_gate) {
            if (w_fp32) {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<256, true, true>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            } else {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<256, true, false>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            }
        } else {
            if (w_fp32) {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<256, false, true>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            } else {
                mxfp8_gemv::launch_gated_rmsnorm_grouped_impl<256, false, false>(
                    stream, x_ptr, z_ptr, w_ptr, xq_ptr, xsf_ptr,
                    x.stride(0), z.stride(0), m, num_blocks, eps_f, nw_full, pdl);
            }
        }
    }
    return std::make_tuple(xq, xsf);
}

// Direct pre-quantized SM120 hardware `mxf8f6f4` TC GEMM consuming `(xq, xsf)` emitted by
// `qf_rmsnorm_to_mxfp8` / `qf_gated_rmsnorm_to_mxfp8` (ZERO BF16 intermediate, ZERO quant launch).
at::Tensor mxfp8_gemm_preq(
        const at::Tensor& xq,
        const at::Tensor& xsf,
        const at::Tensor& weight,
        const at::Tensor& weight_scale_inv,
        const c10::optional<at::Tensor>& out,
        const c10::optional<at::Tensor>& bias,
        bool pdl,
        int64_t variant,
        double clamp_limit) {
    TORCH_CHECK(xq.is_cuda() && xsf.is_cuda() && weight.is_cuda() && weight_scale_inv.is_cuda(),
                "mxfp8_gemm_preq: CUDA tensors required");
    TORCH_CHECK(xq.device() == xsf.device() && xq.device() == weight.device() &&
                    xq.device() == weight_scale_inv.device(),
                "mxfp8_gemm_preq: all tensors must share device");
    TORCH_CHECK(xq.dim() == 2 && xsf.dim() == 2 && weight.dim() == 2 && weight_scale_inv.dim() == 2,
                "mxfp8_gemm_preq: 2D tensors required");
    TORCH_CHECK(xq.scalar_type() == at::kFloat8_e4m3fn || xq.scalar_type() == at::kByte,
                "mxfp8_gemm_preq: xq must be float8_e4m3fn or uint8");
    TORCH_CHECK(xsf.element_size() == 1 && xsf.is_contiguous(),
                "mxfp8_gemm_preq: xsf must be contiguous [M, K/32] uint8/e8m0");
    TORCH_CHECK(xq.is_contiguous(), "mxfp8_gemm_preq: xq must be contiguous [M, K]");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn || weight.scalar_type() == at::kByte,
                "mxfp8_gemm_preq: weight must be float8_e4m3fn or uint8");
    TORCH_CHECK(weight_scale_inv.element_size() == 1,
                "mxfp8_gemm_preq: weight_scale_inv must be uint8 or float8_e8m0fnu");
    TORCH_CHECK(weight.stride(1) == 1 && weight_scale_inv.stride(1) == 1,
                "mxfp8_gemm_preq: row-contiguous weight & scales required");
    TORCH_CHECK(clamp_limit == 0.0 || (std::isfinite(clamp_limit) && clamp_limit > 0.0),
                "mxfp8_gemm_preq: clamp_limit must be 0.0 or finite positive");

    int const m = static_cast<int>(xq.size(0));
    int const k = static_cast<int>(xq.size(1));
    int const n = static_cast<int>(weight.size(0));
    TORCH_CHECK(weight.size(1) == k, "mxfp8_gemm_preq: weight K mismatch");
    if (m == 0) {
        return mxfp8_gemv::resolve_out_tensor(xq, out, 0, n);
    }
    TORCH_CHECK(m >= 1 && m <= mxfp8_gemv::kMaxRows, "mxfp8_gemm_preq: M must be in 1..64");
    TORCH_CHECK(k >= 128 && (k % 128 == 0), "mxfp8_gemm_preq: K must be a positive multiple of 128");
    TORCH_CHECK(n >= 1, "mxfp8_gemm_preq: N must be positive");
    int const num_blocks = k / 32;
    TORCH_CHECK(xsf.size(0) == m && xsf.size(1) == num_blocks,
                "mxfp8_gemm_preq: xsf shape must be [M, K/32]");
    TORCH_CHECK(weight_scale_inv.size(0) == n && weight_scale_inv.size(1) == num_blocks,
                "mxfp8_gemm_preq: weight_scale_inv shape must be [N, K/32]");
    TORCH_CHECK((weight.stride(0) % 32 == 0) && (weight_scale_inv.stride(0) % 4 == 0),
                "mxfp8_gemm_preq: weight/scale row stride alignment required");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(xq.data_ptr()) & 31u) == 0u &&
                    (reinterpret_cast<uintptr_t>(xsf.data_ptr()) & 3u) == 0u &&
                    (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 31u) == 0u &&
                    (reinterpret_cast<uintptr_t>(weight_scale_inv.data_ptr()) & 3u) == 0u,
                "mxfp8_gemm_preq: xq(32B), xsf(4B), weight(32B), weight_scale_inv(4B) alignment required");

    void const* bias_ptr = nullptr;
    bool bias_fp32 = false;
    if (bias.has_value() && bias.value().defined()) {
        const at::Tensor& b = bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == xq.device() && b.dim() == 1 &&
                        b.size(0) == n && b.is_contiguous() &&
                        (b.scalar_type() == at::kBFloat16 || b.scalar_type() == at::kFloat),
                    "mxfp8_gemm_preq: bias must be contiguous 1D [N] bf16/fp32");
        bias_ptr = b.data_ptr();
        bias_fp32 = (b.scalar_type() == at::kFloat);
    }

    at::Tensor y = mxfp8_gemv::resolve_out_tensor(xq, out, m, n);
    bool const out_fp32 = (y.scalar_type() == at::kFloat);
    c10::cuda::CUDAGuard const guard(xq.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    float const clim = (clamp_limit > 0.0) ? static_cast<float>(clamp_limit) : 0.0f;
    float const inv_clim = (clim > 0.0f) ? static_cast<float>(1.0 / clamp_limit) : 0.0f;

    mxfp8_gemv::dispatch_mxf8_preq_direct(
        xq, stream,
        reinterpret_cast<uint8_t const*>(xq.data_ptr()),
        reinterpret_cast<uint8_t const*>(xsf.data_ptr()),
        reinterpret_cast<uint8_t const*>(weight.data_ptr()),
        reinterpret_cast<uint8_t const*>(weight_scale_inv.data_ptr()),
        bias_ptr, y.data_ptr(),
        weight.stride(0), weight_scale_inv.stride(0), y.stride(0),
        m, n, num_blocks, bias_fp32, pdl, out_fp32, clim, inv_clim, variant);
    return y;
}
