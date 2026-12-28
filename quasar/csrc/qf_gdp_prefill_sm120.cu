// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 AOT CUDA 2-Stage BF16 Tensor-Core Chunk-16 WY DeltaProduct Prefill.
//
// Replaces the 5-kernel Triton `gdp_prefill_chunked_sm120` pipeline for standard
// Mistral 5 / NemoChonk-Nano-95B GDP layers (N=3 Householder steps/token, K=128, V=64,
// Chunk C=16 tokens => M=48 steps/chunk):
//
//   Stage A (parallel across all (head, chunk) blocks, 256 threads, ~27 KiB SMEM => 3 CTAs/SM):
//     - Loads BF16 Q[16][128] & K[48][128] (supporting strided conv-split views zero-copy),
//       applies exact FP32 half-warp L2-normalization (eps=1e-6), and writes XOR-swizzled BF16
//       directly to SMEM.
//     - Exact token-level log-domain cumulative decay gamma_t = sum_{u<=t} log(alpha_u) with
//       zero-count tracking (0 ULP drops across the 3 Householder steps per token).
//     - Computes lower-triangular KK^T (48x48) and QK^T (16x48) via BF16 mma.m16n8k16 + ldmatrix.
//     - Inverts the 3 diagonal 16x16 blocks via exact FP32 forward substitution in SMEM (0 spills,
//       0 stack frame, 0 bank conflicts), then assembles full 48x48 unit lower-triangular T^{-1}
//       via block Schur complement (B10 = L1 N10 L0, B21 = L2 N21 L1, B20 = L2 (N20 L0) + B21 (N10 L0)).
//     - Pre-folds T_s = diag(eg_end) * T^{-1} and Q_tilde = M_QK * T^{-1}, and writes compact
//       PackedPre (21,264 B/chunk, 16B-aligned, dropping the 3 zero upper 16x16 blocks of T_s).
//
//   Stage B (recurrent across chunks per sequence, 4 CTAs/head x B sequences, 288 threads):
//     - Double-buffered producer warp (TMA cp.async.bulk for PackedPre + cp.async.cg for BF16 V).
//     - 8 consumer warps hold FP32 state S[16][128] in registers (matching mma.m16n8k16 A-layout,
//       zero shuffles across the entire sequence), pre-loaded before PDL wait to overlap with Stage A.
//     - Computes SQ^T & SK^T, bank-conflict-free Ut[16][56] = (T_s @ Rb)^T, o_intra = Q_tilde @ Rb
//       with coalesced bf162 output stores, and software-pipelined S = g_end * S + Ut @ K.
//     - SM120 TMA safety invariant: fence.proxy.async.shared::cta + __syncwarp() before mbar_arrive(empty).
//
//   Varlen & CUDA-Graph Safety:
//     - Zero host-device synchronizations and zero persistent VRAM (transient scratch via PyTorch
//       caching allocator). Handles arbitrary varlen `cu_seqlens`, partial chunks (1..15 tokens),
//       empty sequences (eos <= bos), negative padding `cache_indices` slots, and L2-resident
//       strip-mining for single-sequence long prefills.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace qf_gdp_prefill_sm120 {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

constexpr int kHeadK = 128;
constexpr int kHeadV = 64;
constexpr int kTcC = 16;          // tokens per chunk
constexpr int kTcN = 3;           // Householder steps per token
constexpr int kTcM = kTcC * kTcN; // 48 steps per chunk
constexpr int kTcVTile = 16;      // V rows per Stage B CTA (4 CTAs/head)
constexpr int kTcCWarps = 8;      // consumer warps (each owns 16 K-cols of S)
constexpr int kTcStages = 2;      // double-buffered Stage B SMEM pipeline
constexpr int kUtLd = 56;         // 112 B: 16B-aligned & bank-conflict-free for ldmatrix
constexpr int kWallLd = 24;       // 48 B: 8B-aligned & bank-conflict-free reduction reads
constexpr int kVLd = 24;          // 48 B: 16B-aligned BF16 V row stride (reduces bank conflicts)

// Default L2-resident strip size for B==1 (64 chunks = 1024 tokens => ~32.7 MB at H=24 <= 96 MB L2).
constexpr int kDefaultStripChunks = 64;

// ---- PTX / SM120 Primitives --------------------------------------------------------------------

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

__device__ __forceinline__ uint32_t su32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(n) : "memory");
#else
    (void)b;
    (void)n;
#endif
}

__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(su32(b)), "r"(bytes) : "memory");
#else
    (void)b;
    (void)bytes;
#endif
}

__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t done = 0;
    while (!done) {
        asm volatile(
            "{ .reg .pred p; "
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 0x989680; "
            "selp.u32 %0, 1, 0, p; }"
            : "=r"(done)
            : "r"(su32(b)), "r"(parity)
            : "memory");
    }
#else
    (void)b;
    (void)parity;
#endif
}

__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(b))
        : "memory");
#else
    (void)dst;
    (void)src;
    (void)bytes;
    (void)b;
#endif
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(su32(dst)), "l"(src) : "memory");
#else
    (void)dst;
    (void)src;
#endif
}

__device__ __forceinline__ void cp_async_mbar_noinc(uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(su32(b)) : "memory");
#else
    (void)b;
#endif
}

__device__ __forceinline__ void consumer_sync() {
    asm volatile("bar.sync 1, 256;" ::: "memory");
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const bf162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(su32(p)));
#else
    (void)r;
    (void)p;
#endif
}

__device__ __forceinline__ void ldsm_x2(uint32_t r[2], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(su32(p)));
#else
    (void)r;
    (void)p;
#endif
}

__device__ __forceinline__ void ldsm_x2_trans(uint32_t r[2], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(su32(p)));
#else
    (void)r;
    (void)p;
#endif
}

__device__ __forceinline__ int swz_bf16(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ int64_t load_idx(const void* ptr, bool is_i64, int idx) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

// Half-warp (16 lanes x 8 bf16 = 128 elements) FP32 L2-normalization (eps = 1e-6).
__device__ __forceinline__ uint4 l2norm_bf16x8_halfwarp(uint4 raw) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.w));
    float ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
               f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float inv = rsqrtf(ss + 1e-6f);
    return make_uint4(
        pack_bf16x2(f0.x * inv, f0.y * inv),
        pack_bf16x2(f1.x * inv, f1.y * inv),
        pack_bf16x2(f2.x * inv, f2.y * inv),
        pack_bf16x2(f3.x * inv, f3.y * inv));
}

// ---- Data Structures ---------------------------------------------------------------------------

// Per-(head, chunk) packed Stage A -> Stage B record (21,264 B, 16B aligned).
struct alignas(16) PackedPre {
    bf16 Q[kTcC][kHeadK];         // 4096 B (L2-normalized, XOR-swizzled)
    bf16 K[kTcM][kHeadK];         // 12288 B (L2-normalized, XOR-swizzled)
    bf16 Tinv[6][16][16];         // 3072 B (6 lower-triangular 16x16 blocks of T_s)
    bf16 QK[kTcC][kTcM];          // 1536 B (Q_tilde = M_QK * T^{-1})
    float eg[kTcC];               // 64 B
    float beta[kTcM];             // 192 B
    float g_end;                  // 4 B
    float pad[3];                 // 12 B
};
static_assert(sizeof(PackedPre) == 21264 && (sizeof(PackedPre) % 16) == 0,
              "PackedPre must be 21264 bytes and 16B-aligned for TMA bulk_copy");

struct StageASmem {
    alignas(16) bf16 Q[kTcC][kHeadK];    // 4096 B (XOR-swizzled)
    alignas(16) bf16 K[kTcM][kHeadK];    // 12288 B (XOR-swizzled)
    alignas(16) bf16 T[kTcM][kTcM];      // 4608 B (holds -T_strict_lower, then full T^{-1}, then T_s)
    union {
        alignas(16) bf16 T2[3][16][16];  // 1536 B (Block Schur scratch & Q_tilde scratch)
        alignas(16) float Ldiag[3][16][16]; // 3072 B (FP32 diagonal forward-sub, 0 spills, 0 bank conflicts)
    } u;
    alignas(16) bf16 QK[kTcC][kTcM];     // 1536 B
    alignas(16) float dmat[kTcC][kTcC];  // 1024 B
    float gam[kTcC], eg[kTcC], eg_end[kTcC]; // 192 B
    float beta[kTcM];                    // 192 B
    int zcnt[kTcC];                      // 64 B
    float g_end;                         // 4 B
};                                       // Total: ~27.1 KiB => 3 CTAs/SM on SM120

struct StageBStage {
    PackedPre pre;                       // 21264 B
    alignas(16) bf16 V[kTcM][kVLd];      // 2304 B (BF16 V, 16B-aligned rows)
};                                       // Total: 23568 B (x2 = 47136 B)

struct StageBWork {
    alignas(16) bf16 w_all[4][kTcCWarps][16][kWallLd]; // 24576 B (bank-conflict-free)
    alignas(16) bf16 Rb[kTcM][kTcVTile];               // 1536 B
    alignas(16) bf16 Ut[kTcVTile][kUtLd];              // 1792 B (bank-conflict-free)
    alignas(16) float sq[kTcC][kTcVTile];              // 1024 B
};                                                     // Total: 28928 B

struct StageBSmem {
    alignas(16) StageBStage stg[kTcStages]; // 47136 B
    alignas(16) uint64_t full[kTcStages];   // 16 B
    alignas(16) uint64_t empty[kTcStages];  // 16 B
    alignas(16) StageBWork wk;              // 28928 B
};                                          // Total: 76096 B (74.3 KiB <= 101376 B SM120 opt-in cap)

constexpr size_t kStageBSmemBytes = sizeof(StageBSmem);
static_assert(kStageBSmemBytes <= 101376, "StageBSmem exceeds SM120 dynamic shared memory cap");

// ---- Varlen Chunk Planner (B > 1 only, 1 CTA, zero host sync) ----------------------------------

__global__ void __launch_bounds__(256)
gdp_varlen_plan_kernel(
    const void* __restrict__ cu_seqlens,
    bool cu_i64,
    const void* __restrict__ cache_indices,
    bool slots_i64,
    int batch,
    int num_tokens,
    int max_chunks,
    int32_t* __restrict__ chunk_offsets,
    int2* __restrict__ chunk_descs,
    bool pdl) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        int running = 0;
        for (int b = 0; b < batch; ++b) {
            chunk_offsets[b] = running;
            int bos = static_cast<int>(load_idx(cu_seqlens, cu_i64, b));
            int eos = static_cast<int>(load_idx(cu_seqlens, cu_i64, b + 1));
            if (bos < 0) bos = 0;
            if (eos > num_tokens) eos = num_tokens;
            const int64_t slot = load_idx(cache_indices, slots_i64, b);
            const int len = (slot >= 0 && eos > bos) ? (eos - bos) : 0;
            running += (len + kTcC - 1) >> 4;
        }
        chunk_offsets[batch] = running;
    }
    __syncthreads();

    const int total_chunks = chunk_offsets[batch];
    for (int gc = tid; gc < max_chunks; gc += 256) {
        if (gc >= total_chunks) {
            chunk_descs[gc] = make_int2(0, 0);
        } else {
            // upper_bound(chunk_offsets[0..batch], gc) - 1 skips any empty/padded sequences cleanly.
            int lo = 0, hi = batch;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (chunk_offsets[mid] <= gc) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            const int b = lo - 1;
            const int ci = gc - chunk_offsets[b];
            const int bos = static_cast<int>(load_idx(cu_seqlens, cu_i64, b));
            int eos = static_cast<int>(load_idx(cu_seqlens, cu_i64, b + 1));
            if (eos > num_tokens) eos = num_tokens;
            const int r0 = bos + ci * kTcC;
            const int bn = min(kTcC, eos - r0);
            chunk_descs[gc] = make_int2(r0, bn);
        }
    }
    pdl_trigger(pdl);
}

// ---- Stage A: Embarrassingly Parallel Over (head, chunk) ---------------------------------------

template <bool kVarlen>
__global__ void __launch_bounds__(256, 3)
gdp_prefill_stage_a_kernel(
    const bf16* __restrict__ q_ptr,
    int64_t q_s0,
    int64_t q_s1,
    const bf16* __restrict__ k_ptr,
    int64_t k_s0,
    int64_t k_s1,
    int64_t k_s2,
    const float* __restrict__ alpha_ptr,
    int64_t a_s0,
    int64_t a_s1,
    const float* __restrict__ beta_ptr,
    int64_t b_s0,
    int64_t b_s1,
    int64_t b_s2,
    const void* __restrict__ cu_seqlens,
    bool cu_i64,
    const void* __restrict__ cache_indices,
    bool slots_i64,
    const int2* __restrict__ chunk_descs,
    int num_tokens,
    int strip_tok0,
    int strip_tok1,
    int heads,
    int stride_chunks,
    PackedPre* __restrict__ pre,
    bool pdl_in,
    bool pdl_out) {
    __shared__ StageASmem sm;
    pdl_wait(pdl_in);

    const int tid = threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int idx = static_cast<int>(blockIdx.x);
    const int ci = idx / heads;
    const int h = idx % heads;

    int r0 = 0;
    int bn = 0;
    if constexpr (kVarlen) {
        const int2 desc = chunk_descs[ci];
        r0 = desc.x;
        bn = desc.y;
    } else {
        const int64_t slot = load_idx(cache_indices, slots_i64, 0);
        if (slot >= 0) {
            int bos = static_cast<int>(load_idx(cu_seqlens, cu_i64, 0));
            int eos = static_cast<int>(load_idx(cu_seqlens, cu_i64, 1));
            if (bos < 0) bos = 0;
            if (eos > num_tokens) eos = num_tokens;
            const int s_bos = bos + strip_tok0;
            const int s_eos = min(eos, bos + strip_tok1);
            r0 = s_bos + ci * kTcC;
            if (r0 < s_eos) {
                bn = min(kTcC, s_eos - r0);
            }
        }
    }
    if (bn <= 0) {
        pdl_trigger(pdl_out);
        return;
    }

    // 1. Load Q[16][128] and K[48][128] (128-bit coalesced), fuse FP32 half-warp L2-norm
    //    (eps=1e-6), and store XOR-swizzled BF16 directly into SMEM.
    {
        const int rr = tid >> 4;         // 0..15 (row within 16-row tile)
        const int cc = (tid & 15) << 3;  // 0, 8, ..., 120 (8 BF16 elements per lane)
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (rr < bn) {
            const bf16* src = q_ptr + static_cast<int64_t>(r0 + rr) * q_s0 +
                              static_cast<int64_t>(h) * q_s1 + cc;
            qv = *reinterpret_cast<const uint4*>(src);
        }
        qv = l2norm_bf16x8_halfwarp(qv);
        if (rr >= bn) qv = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm.Q[rr][swz_bf16(rr, cc)]) = qv;

#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int p = b * 16 + rr;
            const int tok = p / kTcN;
            const int j = p % kTcN;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (tok < bn) {
                const bf16* src = k_ptr + static_cast<int64_t>(r0 + tok) * k_s0 +
                                  static_cast<int64_t>(j) * k_s1 +
                                  static_cast<int64_t>(h) * k_s2 + cc;
                kv = *reinterpret_cast<const uint4*>(src);
            }
            kv = l2norm_bf16x8_halfwarp(kv);
            if (tok >= bn) kv = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.K[p][swz_bf16(p, cc)]) = kv;
        }
    }

    // 2. Exact token-level log-domain cumulative decay (0 ULP drops across Householder steps).
    if (wl == 0 && lane < kTcC) {
        float gv = 1.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        if (lane < bn) {
            const int64_t tok = static_cast<int64_t>(r0 + lane);
            gv = alpha_ptr[tok * a_s0 + static_cast<int64_t>(h) * a_s1];
            const float* bp = beta_ptr + tok * b_s0 + static_cast<int64_t>(h) * b_s2;
            b0 = bp[0 * b_s1];
            b1 = bp[1 * b_s1];
            b2 = bp[2 * b_s1];
        }
        const bool pos_g = (gv > 1e-30f);
        float lg = pos_g ? __logf(gv) : 0.0f;
        int zc = pos_g ? 0 : 1;
#pragma unroll
        for (int off = 1; off < kTcC; off <<= 1) {
            const float pl = __shfl_up_sync(0x0000ffffu, lg, off);
            const int pz = __shfl_up_sync(0x0000ffffu, zc, off);
            if (lane >= off) {
                lg += pl;
                zc += pz;
            }
        }
        const float g_last = __shfl_sync(0x0000ffffu, lg, kTcC - 1);
        const int z_last = __shfl_sync(0x0000ffffu, zc, kTcC - 1);
        sm.gam[lane] = lg;
        sm.zcnt[lane] = zc;
        sm.eg[lane] = (zc == 0) ? __expf(lg) : 0.0f;
        sm.eg_end[lane] = (z_last == zc) ? __expf(g_last - lg) : 0.0f;
        sm.beta[lane * kTcN + 0] = b0;
        sm.beta[lane * kTcN + 1] = b1;
        sm.beta[lane * kTcN + 2] = b2;
        if (lane == kTcC - 1) {
            sm.g_end = (z_last == 0) ? __expf(g_last) : 0.0f;
        }
    }
    __syncthreads();

    // Token-level relative decay matrix dmat[rr][ss] = exp(gam[rr] - gam[ss]) for ss <= rr.
    {
        const int rr = tid >> 4;
        const int ss = tid & 15;
        sm.dmat[rr][ss] = (ss <= rr && sm.zcnt[rr] == sm.zcnt[ss])
                              ? __expf(sm.gam[rr] - sm.gam[ss])
                              : 0.0f;
    }
    // Zero the 3 strict upper-right 16x16 blocks of T (diagonal upper triangles cleared in do_kk).
    if (tid < 96) {
        const int blk = tid >> 5, rem = tid & 31;
        const int rb = (blk == 2) ? 16 : 0;
        const int cb = (blk == 0) ? 16 : 32;
        const int rr = rb + (rem >> 1), cc = cb + (rem & 1) * 8;
        *reinterpret_cast<uint4*>(&sm.T[rr][cc]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    // 3. Lower-triangular KK^T (6 x 16x16) and QK^T (3 x 16x16) via BF16 mma.m16n8k16.
    auto do_kk = [&](int m0, int n0) {
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = m0 + (lane & 15), br = n0 + (lane & 7);
#pragma unroll
        for (int k0 = 0; k0 < kHeadK; k0 += 16) {
            uint32_t a[4], b0[2], b1[2];
            ldsm_x4(a, &sm.K[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b0, &sm.K[br][swz_bf16(br, bc)]);
            ldsm_x2(b1, &sm.K[br + 8][swz_bf16(br + 8, bc)]);
            mma_bf16(d0, a, b0);
            mma_bf16(d1, a, b1);
        }
        const int r0_ = m0 + g, r1_ = m0 + g + 8;
        const int tr0 = r0_ / kTcN, tr1 = r1_ / kTcN;
        const float b0_ = sm.beta[r0_], b1_ = sm.beta[r1_];
        const int c00 = n0 + 2 * t, c01 = c00 + 1, c10 = c00 + 8, c11 = c00 + 9;
        sm.T[r0_][c00] = __float2bfloat16_rn((c00 < r0_) ? (-b0_ * sm.dmat[tr0][c00 / kTcN] * d0[0]) : 0.f);
        sm.T[r0_][c01] = __float2bfloat16_rn((c01 < r0_) ? (-b0_ * sm.dmat[tr0][c01 / kTcN] * d0[1]) : 0.f);
        sm.T[r1_][c00] = __float2bfloat16_rn((c00 < r1_) ? (-b1_ * sm.dmat[tr1][c00 / kTcN] * d0[2]) : 0.f);
        sm.T[r1_][c01] = __float2bfloat16_rn((c01 < r1_) ? (-b1_ * sm.dmat[tr1][c01 / kTcN] * d0[3]) : 0.f);
        sm.T[r0_][c10] = __float2bfloat16_rn((c10 < r0_) ? (-b0_ * sm.dmat[tr0][c10 / kTcN] * d1[0]) : 0.f);
        sm.T[r0_][c11] = __float2bfloat16_rn((c11 < r0_) ? (-b0_ * sm.dmat[tr0][c11 / kTcN] * d1[1]) : 0.f);
        sm.T[r1_][c10] = __float2bfloat16_rn((c10 < r1_) ? (-b1_ * sm.dmat[tr1][c10 / kTcN] * d1[2]) : 0.f);
        sm.T[r1_][c11] = __float2bfloat16_rn((c11 < r1_) ? (-b1_ * sm.dmat[tr1][c11 / kTcN] * d1[3]) : 0.f);
    };
    auto do_qk = [&](int n0) {
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = lane & 15, br = n0 + (lane & 7);
#pragma unroll
        for (int k0 = 0; k0 < kHeadK; k0 += 16) {
            uint32_t a[4], b0[2], b1[2];
            ldsm_x4(a, &sm.Q[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b0, &sm.K[br][swz_bf16(br, bc)]);
            ldsm_x2(b1, &sm.K[br + 8][swz_bf16(br + 8, bc)]);
            mma_bf16(d0, a, b0);
            mma_bf16(d1, a, b1);
        }
        const int c00 = n0 + 2 * t, c01 = c00 + 1, c10 = c00 + 8, c11 = c00 + 9;
        sm.QK[g][c00]     = __float2bfloat16_rn((c00 < (g + 1) * kTcN) ? (sm.dmat[g][c00 / kTcN] * d0[0]) : 0.f);
        sm.QK[g][c01]     = __float2bfloat16_rn((c01 < (g + 1) * kTcN) ? (sm.dmat[g][c01 / kTcN] * d0[1]) : 0.f);
        sm.QK[g + 8][c00] = __float2bfloat16_rn((c00 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c00 / kTcN] * d0[2]) : 0.f);
        sm.QK[g + 8][c01] = __float2bfloat16_rn((c01 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c01 / kTcN] * d0[3]) : 0.f);
        sm.QK[g][c10]     = __float2bfloat16_rn((c10 < (g + 1) * kTcN) ? (sm.dmat[g][c10 / kTcN] * d1[0]) : 0.f);
        sm.QK[g][c11]     = __float2bfloat16_rn((c11 < (g + 1) * kTcN) ? (sm.dmat[g][c11 / kTcN] * d1[1]) : 0.f);
        sm.QK[g + 8][c10] = __float2bfloat16_rn((c10 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c10 / kTcN] * d1[2]) : 0.f);
        sm.QK[g + 8][c11] = __float2bfloat16_rn((c11 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c11 / kTcN] * d1[3]) : 0.f);
    };
    switch (wl) {
        case 0: do_kk(0, 0);   break;
        case 1: do_kk(16, 0);  break;
        case 2: do_kk(16, 16); break;
        case 3: do_kk(32, 0);  break;
        case 4: do_kk(32, 16); break;
        case 5: do_kk(32, 32); break;
        case 6: do_qk(0); do_qk(16); break;
        case 7: do_qk(32); break;
    }
    __syncthreads();

    // 4. Exact FP32 forward substitution for the 3 diagonal 16x16 blocks of T = I - N.
    //    Uses SMEM Ldiag[wl][r][c] (0 stack frame, 0 register spills, 0 bank conflicts).
    auto mm16x8 = [&](const bf16* A, int ldA, const bf16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };
    auto st16x8 = [&](bf16* dst, int ld, int half, const float d[4]) {
        *reinterpret_cast<bf162*>(dst + g * ld + half + 2 * t) = __floats2bfloat162_rn(d[0], d[1]);
        *reinterpret_cast<bf162*>(dst + (g + 8) * ld + half + 2 * t) = __floats2bfloat162_rn(d[2], d[3]);
    };
    if (wl < 3 && lane < 16) {
        const int b0 = wl * 16;
        const int c = lane;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            sm.u.Ldiag[wl][r][c] = (r == c) ? 1.0f : 0.0f;
        }
        for (int r = c + 1; r < 16; ++r) {
            float s = 0.0f;
            for (int m = c; m < r; ++m) {
                s += __bfloat162float(sm.T[b0 + r][b0 + m]) * sm.u.Ldiag[wl][m][c];
            }
            sm.u.Ldiag[wl][r][c] = s;
        }
        __syncwarp(0x0000ffffu);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            sm.T[b0 + r][b0 + c] = __float2bfloat16_rn(sm.u.Ldiag[wl][r][c]);
        }
    }
    __syncthreads();

    // 5. Block Schur assembly of exact full 48x48 unit lower-triangular inverse T^{-1}.
    if (wl < 6) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = (blk == 0) ? 16 : 32;
        const int cb = (blk == 1) ? 16 : 0;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[rb][cb], kTcM, &sm.T[cb][cb], kTcM, half, d);
        st16x8(&sm.u.T2[blk][0][0], 16, half, d);
    }
    __syncthreads();
    if (wl < 4) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = (blk == 0) ? 16 : 32;
        const int cb = (blk == 0) ? 0 : 16;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[rb][rb], kTcM, &sm.u.T2[blk][0][0], 16, half, d);
        st16x8(&sm.T[rb][cb], kTcM, half, d);
    }
    __syncthreads();
    if (wl < 2) {
        const int half = (wl & 1) * 8;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[32][32], kTcM, &sm.u.T2[2][0][0], 16, half, d);
        mm16x8(&sm.T[32][16], kTcM, &sm.u.T2[0][0][0], 16, half, d);
        st16x8(&sm.T[32][0], kTcM, half, d);
    }
    __syncthreads();

    // 6. Compute Q_tilde = M_QK * T^{-1} into sm.u.T2 (reused directly for global store in Step 7,
    //    skipping intermediate copy back to sm.QK; T_s = diag(eg_end) * T^{-1} is fused into Step 7).
    {
        bf16* Qtmp = &sm.u.T2[0][0][0];
        if (wl < 6) {
            const int blk = wl >> 1, half = (wl & 1) * 8;
            const int cb = blk * 16;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            for (int kb = cb; kb < kTcM; kb += 16) {
                mm16x8(&sm.QK[0][kb], kTcM, &sm.T[kb][cb], kTcM, half, d);
            }
            st16x8(Qtmp + cb, kTcM, half, d);
        }
    }
    __syncthreads();
    pdl_trigger(pdl_out);

    // 7. Coalesced 128-bit stores of PackedPre (fusing T_s = diag(eg_end) * T^{-1} into the
    //    6 lower-triangular 16x16 block stores and reading Q_tilde directly from sm.u.T2).
    PackedPre& dst = pre[static_cast<size_t>(h) * stride_chunks + ci];
    {
        uint4* dq = reinterpret_cast<uint4*>(dst.Q);
        const uint4* sq = reinterpret_cast<const uint4*>(sm.Q);
        for (int i = tid; i < (kTcC * kHeadK) / 8; i += 256) dq[i] = sq[i];

        uint4* dk = reinterpret_cast<uint4*>(dst.K);
        const uint4* sk = reinterpret_cast<const uint4*>(sm.K);
        for (int i = tid; i < (kTcM * kHeadK) / 8; i += 256) dk[i] = sk[i];

        if (tid < 6 * 32) {
            const int blk = tid >> 5, rem = tid & 31;
            const int rblk = (blk == 0) ? 0 : (blk <= 2 ? 16 : 32);
            const int cblk = (blk == 0 || blk == 1 || blk == 3) ? 0 : ((blk == 2 || blk == 4) ? 16 : 32);
            const int rr = rem >> 1, cc = (rem & 1) * 8;
            const int r = rblk + rr;
            const float scale = sm.eg_end[r / kTcN];
            const uint4 raw = *reinterpret_cast<const uint4*>(&sm.T[r][cblk + cc]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.w));
            const uint4 scaled = make_uint4(
                pack_bf16x2(f0.x * scale, f0.y * scale),
                pack_bf16x2(f1.x * scale, f1.y * scale),
                pack_bf16x2(f2.x * scale, f2.y * scale),
                pack_bf16x2(f3.x * scale, f3.y * scale));
            *reinterpret_cast<uint4*>(&dst.Tinv[blk][rr][cc]) = scaled;
        }

        uint4* dqk = reinterpret_cast<uint4*>(dst.QK);
        const uint4* sqk = reinterpret_cast<const uint4*>(&sm.u.T2[0][0][0]);
        for (int i = tid; i < (kTcC * kTcM) / 8; i += 256) dqk[i] = sqk[i];

        if (tid < kTcC) dst.eg[tid] = sm.eg[tid];
        if (tid < kTcM) dst.beta[tid] = sm.beta[tid];
        if (tid == 0) dst.g_end = sm.g_end;
    }
}

// ---- Stage B: Recurrent Over Chunks (4 CTAs/head x B sequences) --------------------------------

template <bool kVarlen>
__global__ void __launch_bounds__((kTcCWarps + 1) * 32, 1)
gdp_prefill_stage_b_kernel(
    const PackedPre* __restrict__ pre,
    const bf16* __restrict__ v_ptr,
    int64_t v_s0,
    int64_t v_s1,
    int64_t v_s2,
    float* __restrict__ ssm_states,
    int64_t s_s0,
    int64_t s_s1,
    int64_t s_s2,
    const void* __restrict__ cu_seqlens,
    bool cu_i64,
    const void* __restrict__ cache_indices,
    bool slots_i64,
    const int32_t* __restrict__ chunk_offsets,
    int num_tokens,
    int strip_tok0,
    int strip_tok1,
    int heads,
    int stride_chunks,
    bf16* __restrict__ out,
    bool pdl_in,
    bool pdl_out) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    StageBSmem& sm = *reinterpret_cast<StageBSmem*>(smem_raw);

    const int tid = threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    constexpr int kVCtas = kHeadV / kTcVTile; // 4
    const int h = static_cast<int>(blockIdx.x) / kVCtas;
    const int v0 = (static_cast<int>(blockIdx.x) % kVCtas) * kTcVTile;
    const int seq_b = kVarlen ? static_cast<int>(blockIdx.y) : 0;

    int bos = static_cast<int>(load_idx(cu_seqlens, cu_i64, seq_b));
    int eos = static_cast<int>(load_idx(cu_seqlens, cu_i64, seq_b + 1));
    if (bos < 0) bos = 0;
    if (eos > num_tokens) eos = num_tokens;
    if constexpr (!kVarlen) {
        const int orig_bos = bos;
        bos = orig_bos + strip_tok0;
        eos = min(eos, orig_bos + strip_tok1);
    }
    const int seq_len = eos - bos;
    if (seq_len <= 0) {
        pdl_trigger(pdl_out);
        return;
    }

    const int64_t slot = load_idx(cache_indices, slots_i64, seq_b);
    if (slot < 0) {
        // Negative padding slot: zero outputs and leave ssm_states untouched.
        if (wl < kTcCWarps) {
            const bf162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
            const int total_pairs = seq_len * (kTcVTile / 2);
            for (int i = tid; i < total_pairs; i += kTcCWarps * 32) {
                const int dt = i >> 3;
                const int dv2 = (i & 7) << 1;
                *reinterpret_cast<bf162*>(
                    &out[(static_cast<size_t>(bos + dt) * heads + h) * kHeadV + v0 + dv2]) = z2;
            }
        }
        pdl_trigger(pdl_out);
        return;
    }

    const int n_chunks = (seq_len + kTcC - 1) >> 4;
    const int c_off = kVarlen ? chunk_offsets[seq_b] : 0;

    constexpr int kVChunks = kTcN * (kTcVTile / 8); // 3 * 2 = 6 lanes for BF16 V
    constexpr int kProdArrivals = 1 + kVChunks;     // lane 0 (TMA PackedPre) + lanes 1..6 (cp.async V)

    if (tid == 0) {
        for (int i = 0; i < kTcStages; ++i) {
            mbar_init(&sm.full[i], kProdArrivals);
            mbar_init(&sm.empty[i], kTcCWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wl == kTcCWarps) {
        // Producer warp waits for Stage A completion before reading PackedPre.
        pdl_wait(pdl_in);
        if (lane >= kProdArrivals) return;
        const PackedPre* hp = pre + static_cast<size_t>(h) * stride_chunks + c_off;
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int sl = ci & 1;
            if (ci >= kTcStages) {
                mbar_wait(&sm.empty[sl], ((ci / kTcStages) - 1) & 1);
            }
            StageBStage& dst = sm.stg[sl];
            if (lane == 0) {
                const uint32_t bytes = static_cast<uint32_t>(sizeof(PackedPre));
                mbar_expect(&sm.full[sl], bytes);
                bulk_copy(&dst.pre, hp + ci, bytes, &sm.full[sl]);
            } else {
                const int vid = lane - 1;       // 0..5
                const int j = vid >> 1;         // 0..2
                const int vo = (vid & 1) << 3;  // 0 or 8 (8 bf16 = 16 B)
                const int r0 = bos + ci * kTcC;
                const int bn = min(kTcC, eos - r0);
                const bf16* src = v_ptr + static_cast<int64_t>(r0) * v_s0 +
                                  static_cast<int64_t>(j) * v_s1 +
                                  static_cast<int64_t>(h) * v_s2 + v0 + vo;
                for (int r = 0; r < bn; ++r) {
                    cp_async16_cg(&dst.V[r * kTcN + j][vo], src);
                    src += v_s0;
                }
                cp_async_mbar_noinc(&sm.full[sl]);
            }
        }
        return;
    }

    // Consumer warps (0..7): pre-load FP32 S[16][128] into registers before waiting on Stage A!
    const int kw0 = wl * 16;
    float s0[4], s1[4];
    float* const state_base = ssm_states + slot * s_s0 + static_cast<int64_t>(h) * s_s1;
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        const float* sptr0 = state_base + static_cast<int64_t>(sr0) * s_s2 + kw0 + 2 * t;
        const float* sptr1 = state_base + static_cast<int64_t>(sr1) * s_s2 + kw0 + 2 * t;
        const float2 f00 = *reinterpret_cast<const float2*>(sptr0);
        const float2 f01 = *reinterpret_cast<const float2*>(sptr1);
        const float2 f10 = *reinterpret_cast<const float2*>(sptr0 + 8);
        const float2 f11 = *reinterpret_cast<const float2*>(sptr1 + 8);
        s0[0] = f00.x; s0[1] = f00.y; s0[2] = f01.x; s0[3] = f01.y;
        s1[0] = f10.x; s1[1] = f10.y; s1[2] = f11.x; s1[3] = f11.y;
    }
    const float qscale = 1.0f / sqrtf(static_cast<float>(kHeadK));

    auto mm16x8 = [&](const bf16* A, int ldA, const bf16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int sl = ci & 1;
        mbar_wait(&sm.full[sl], (ci / kTcStages) & 1);
        const int r0 = bos + ci * kTcC;
        const int bn = min(kTcC, eos - r0);
        StageBStage& in = sm.stg[sl];
        StageBWork& wk = sm.wk;

        if (bn < kTcC) {
            const int n_zero_rows = (kTcC - bn) * kTcN;
            const bf16 z = __float2bfloat16_rn(0.0f);
            for (int p = tid; p < n_zero_rows * kTcVTile; p += kTcCWarps * 32) {
                const int row = bn * kTcN + (p / kTcVTile);
                const int col = p % kTcVTile;
                in.V[row][col] = z;
            }
            consumer_sync();
        }

        // 1. Software-pipelined SQ^T + 3 x SK^T directly from register-resident FP32 S (0 shuffles).
        uint32_t s_hi[4];
        s_hi[0] = pack_bf16x2(s0[0], s0[1]);
        s_hi[1] = pack_bf16x2(s0[2], s0[3]);
        s_hi[2] = pack_bf16x2(s1[0], s1[1]);
        s_hi[3] = pack_bf16x2(s1[2], s1[3]);
        auto store_wall = [&](int slot_idx, const float d0[4], const float d1[4]) {
            *reinterpret_cast<bf162*>(&wk.w_all[slot_idx][wl][g][2 * t]) = __floats2bfloat162_rn(d0[0], d0[1]);
            *reinterpret_cast<bf162*>(&wk.w_all[slot_idx][wl][g + 8][2 * t]) = __floats2bfloat162_rn(d0[2], d0[3]);
            *reinterpret_cast<bf162*>(&wk.w_all[slot_idx][wl][g][8 + 2 * t]) = __floats2bfloat162_rn(d1[0], d1[1]);
            *reinterpret_cast<bf162*>(&wk.w_all[slot_idx][wl][g + 8][8 + 2 * t]) = __floats2bfloat162_rn(d1[2], d1[3]);
        };
        const int br = lane & 7, bc = kw0 + (((lane >> 3) & 1) << 3);
        {
            uint32_t b0_cur[2], b1_cur[2], b0_nxt[2], b1_nxt[2];
            ldsm_x2(b0_cur, &in.pre.Q[br][swz_bf16(br, bc)]);
            ldsm_x2(b1_cur, &in.pre.Q[br + 8][swz_bf16(br + 8, bc)]);

            // Tile 0: S @ Q^T (overlap ldmatrix of K[0..15])
            {
                float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
                ldsm_x2(b0_nxt, &in.pre.K[br][swz_bf16(br, bc)]);
                ldsm_x2(b1_nxt, &in.pre.K[br + 8][swz_bf16(br + 8, bc)]);
                mma_bf16(d0, s_hi, b0_cur);
                mma_bf16(d1, s_hi, b1_cur);
                store_wall(0, d0, d1);
            }
            // Tile 1: S @ K[0..15]^T (overlap ldmatrix of K[16..31])
            {
                float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
                ldsm_x2(b0_cur, &in.pre.K[16 + br][swz_bf16(16 + br, bc)]);
                ldsm_x2(b1_cur, &in.pre.K[24 + br][swz_bf16(24 + br, bc)]);
                mma_bf16(d0, s_hi, b0_nxt);
                mma_bf16(d1, s_hi, b1_nxt);
                store_wall(1, d0, d1);
            }
            // Tile 2: S @ K[16..31]^T (overlap ldmatrix of K[32..47])
            {
                float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
                ldsm_x2(b0_nxt, &in.pre.K[32 + br][swz_bf16(32 + br, bc)]);
                ldsm_x2(b1_nxt, &in.pre.K[40 + br][swz_bf16(40 + br, bc)]);
                mma_bf16(d0, s_hi, b0_cur);
                mma_bf16(d1, s_hi, b1_cur);
                store_wall(2, d0, d1);
            }
            // Tile 3: S @ K[32..47]^T
            {
                float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
                mma_bf16(d0, s_hi, b0_nxt);
                mma_bf16(d1, s_hi, b1_nxt);
                store_wall(3, d0, d1);
            }
        }
        consumer_sync();

        // Reduce partial sums across 8 consumer warps -> sq[16][16] and Rb[48][16].
        {
            const int cube = tid >> 6;
            const int ctid = tid & 63;
            const int cvr = ctid >> 2;
            const int ct4 = (ctid & 3) << 2;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < kTcCWarps; ++w) {
                const uint2 v = *reinterpret_cast<const uint2*>(&wk.w_all[cube][w][cvr][ct4]);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v.y));
                sum.x += f0.x; sum.y += f0.y; sum.z += f1.x; sum.w += f1.y;
            }
            if (cube == 0) {
                wk.sq[ct4 + 0][cvr] = in.pre.eg[ct4 + 0] * sum.x;
                wk.sq[ct4 + 1][cvr] = in.pre.eg[ct4 + 1] * sum.y;
                wk.sq[ct4 + 2][cvr] = in.pre.eg[ct4 + 2] * sum.z;
                wk.sq[ct4 + 3][cvr] = in.pre.eg[ct4 + 3] * sum.w;
            } else {
                const int pbase = (cube - 1) * 16 + ct4;
                const float v0_ = __bfloat162float(in.V[pbase + 0][cvr]);
                const float v1_ = __bfloat162float(in.V[pbase + 1][cvr]);
                const float v2_ = __bfloat162float(in.V[pbase + 2][cvr]);
                const float v3_ = __bfloat162float(in.V[pbase + 3][cvr]);
                wk.Rb[pbase + 0][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 0] * (v0_ - in.pre.eg[(pbase + 0) / kTcN] * sum.x));
                wk.Rb[pbase + 1][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 1] * (v1_ - in.pre.eg[(pbase + 1) / kTcN] * sum.y));
                wk.Rb[pbase + 2][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 2] * (v2_ - in.pre.eg[(pbase + 2) / kTcN] * sum.z));
                wk.Rb[pbase + 3][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 3] * (v3_ - in.pre.eg[(pbase + 3) / kTcN] * sum.w));
            }
        }
        consumer_sync();

        // 2. Parallel U_scaled = T_s @ Rb (warps 0..5) and o_intra = Q_tilde @ Rb (warps 6..7).
        if (wl < 6) {
            const int blk = wl >> 1, half = (wl & 1) * 8;
            const int rb = blk * 16;
            const int tb0 = (blk * (blk + 1)) >> 1;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            for (int cbi = 0; cbi <= blk; ++cbi) {
                mm16x8(&in.pre.Tinv[tb0 + cbi][0][0], 16, &wk.Rb[cbi * 16][0], kTcVTile, half, d);
            }
            const int c0_ = half + 2 * t, c1_ = c0_ + 1;
            const int p0_ = rb + g, p1_ = rb + g + 8;
            wk.Ut[c0_][p0_] = __float2bfloat16_rn(d[0]);
            wk.Ut[c1_][p0_] = __float2bfloat16_rn(d[1]);
            wk.Ut[c0_][p1_] = __float2bfloat16_rn(d[2]);
            wk.Ut[c1_][p1_] = __float2bfloat16_rn(d[3]);
        } else {
            const int half = (wl - 6) * 8;
            float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int p0 = 0; p0 < kTcM; p0 += 16) {
                mm16x8(&in.pre.QK[0][p0], kTcM, &wk.Rb[p0][0], kTcVTile, half, o);
            }
            const int c0_ = half + 2 * t;
            if (g < bn) {
                const bf162 ov = __floats2bfloat162_rn(
                    (wk.sq[g][c0_] + o[0]) * qscale,
                    (wk.sq[g][c0_ + 1] + o[1]) * qscale);
                *reinterpret_cast<bf162*>(
                    &out[(static_cast<size_t>(r0 + g) * heads + h) * kHeadV + v0 + c0_]) = ov;
            }
            if (g + 8 < bn) {
                const bf162 ov = __floats2bfloat162_rn(
                    (wk.sq[g + 8][c0_] + o[2]) * qscale,
                    (wk.sq[g + 8][c0_ + 1] + o[3]) * qscale);
                *reinterpret_cast<bf162*>(
                    &out[(static_cast<size_t>(r0 + g + 8) * heads + h) * kHeadV + v0 + c0_]) = ov;
            }
        }
        consumer_sync();

        // 3. Software-pipelined S = g_end * S + Ut @ K into FP32 registers.
        const float ge = in.pre.g_end;
        s0[0] *= ge; s0[1] *= ge; s0[2] *= ge; s0[3] *= ge;
        s1[0] *= ge; s1[1] *= ge; s1[2] *= ge; s1[3] *= ge;
        uint32_t a[3][4], b0[3][2], b1[3][2];
#pragma unroll
        for (int s_ = 0; s_ < 3; ++s_) {
            const int p0 = s_ * 16;
            ldsm_x4(a[s_], &wk.Ut[lane & 15][p0 + ((lane >> 4) << 3)]);
            const int pr = p0 + (lane & 15);
            ldsm_x2_trans(b0[s_], &in.pre.K[pr][swz_bf16(pr, kw0)]);
            ldsm_x2_trans(b1[s_], &in.pre.K[pr][swz_bf16(pr, kw0 + 8)]);
        }
#pragma unroll
        for (int s_ = 0; s_ < 3; ++s_) {
            mma_bf16(s0, a[s_], b0[s_]);
            mma_bf16(s1, a[s_], b1[s_]);
        }

        // SM120 TMA safety invariant: fence async proxy + syncwarp before releasing empty mbarrier.
        // Note: no trailing consumer_sync() is needed because mbar_arrive(empty[sl]) tracks all
        // 8 consumer warps and next chunk's Step 1 writes only wk.w_all (disjoint from wk.Ut)
        // while reading the opposite double-buffer stage sm.stg[sl ^ 1].
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[sl]);
    }

    // Store final FP32 S[16][128] back to ssm_states in-place.
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        float* optr0 = state_base + static_cast<int64_t>(sr0) * s_s2 + kw0 + 2 * t;
        float* optr1 = state_base + static_cast<int64_t>(sr1) * s_s2 + kw0 + 2 * t;
        *reinterpret_cast<float2*>(optr0) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(optr1) = make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(optr0 + 8) = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(optr1 + 8) = make_float2(s1[2], s1[3]);
    }
    pdl_trigger(pdl_out);
}

// ---- Launch Helpers ----------------------------------------------------------------------------

template <typename Kernel, typename... Args>
inline void launch_with_pdl(
    Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

template <bool kVarlen>
inline void ensure_stage_b_smem(int dev) {
    static std::atomic<int> configured[64] = {};
    const bool cached = (dev >= 0 && dev < 64);
    if (cached && configured[dev].load(std::memory_order_acquire) >= static_cast<int>(kStageBSmemBytes)) {
        return;
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        gdp_prefill_stage_b_kernel<kVarlen>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kStageBSmemBytes)));
    if (cached) {
        configured[dev].store(static_cast<int>(kStageBSmemBytes), std::memory_order_release);
    }
}

inline int get_strip_chunks() {
    static int cached = []() {
        const char* env = std::getenv("QUASAR_GDP_PREFILL_STRIP_CHUNKS");
        if (env && *env) {
            const int v = std::atoi(env);
            if (v >= 16) return v;
        }
        return kDefaultStripChunks;
    }();
    return cached;
}

inline bool is_16b_aligned_3d(const at::Tensor& t) {
    return t.stride(2) == 1 &&
           ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0) &&
           ((t.stride(0) & 7) == 0) &&
           ((t.stride(1) & 7) == 0);
}

inline bool is_16b_aligned_4d(const at::Tensor& t) {
    return t.stride(3) == 1 &&
           ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0) &&
           ((t.stride(0) & 7) == 0) &&
           ((t.stride(1) & 7) == 0) &&
           ((t.stride(2) & 7) == 0);
}

}  // namespace qf_gdp_prefill_sm120

at::Tensor gdp_prefill_sm120(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& alpha,
    const at::Tensor& beta,
    const at::Tensor& ssm_states,
    const at::Tensor& cache_indices,
    const at::Tensor& cu_seqlens,
    bool pdl) {
    using namespace qf_gdp_prefill_sm120;

    TORCH_CHECK(query.is_cuda() && query.dtype() == torch::kBFloat16 && query.dim() == 3,
                "gdp_prefill_sm120: query must be [T, H, 128] bf16 CUDA tensor");
    TORCH_CHECK(key.is_cuda() && key.dtype() == torch::kBFloat16 && key.dim() == 4,
                "gdp_prefill_sm120: key must be [T, 3, H, 128] bf16 CUDA tensor");
    TORCH_CHECK(value.is_cuda() && value.dtype() == torch::kBFloat16 && value.dim() == 4,
                "gdp_prefill_sm120: value must be [T, 3, H, 64] bf16 CUDA tensor");
    TORCH_CHECK(alpha.is_cuda() && alpha.dim() == 2,
                "gdp_prefill_sm120: alpha must be [T, H] CUDA tensor");
    TORCH_CHECK(beta.is_cuda() && (beta.dim() == 3 || beta.dim() == 2),
                "gdp_prefill_sm120: beta must be [T, 3, H] or [T, 3*H] CUDA tensor");
    TORCH_CHECK(ssm_states.is_cuda() && ssm_states.dtype() == torch::kFloat32 &&
                    ssm_states.dim() == 4 && ssm_states.stride(3) == 1 &&
                    ((reinterpret_cast<uintptr_t>(ssm_states.data_ptr()) & 15u) == 0) &&
                    ((ssm_states.stride(2) & 3) == 0),
                "gdp_prefill_sm120: ssm_states must be 16B-aligned [pool, H, 64, 128] fp32");
    TORCH_CHECK(cache_indices.is_cuda() && cache_indices.is_contiguous() &&
                    (cache_indices.dtype() == torch::kInt32 || cache_indices.dtype() == torch::kInt64),
                "gdp_prefill_sm120: cache_indices must be contiguous int32/int64");
    TORCH_CHECK(cu_seqlens.is_cuda() && cu_seqlens.is_contiguous() && cu_seqlens.dim() == 1 &&
                    (cu_seqlens.dtype() == torch::kInt32 || cu_seqlens.dtype() == torch::kInt64),
                "gdp_prefill_sm120: cu_seqlens must be contiguous 1D int32/int64");

    const int num_tokens = static_cast<int>(key.size(0));
    const int num_householder = static_cast<int>(key.size(1));
    const int num_heads = static_cast<int>(key.size(2));
    const int head_k_dim = static_cast<int>(key.size(3));
    const int head_v_dim = static_cast<int>(value.size(3));
    const int batch = static_cast<int>(cu_seqlens.size(0)) - 1;

    TORCH_CHECK(num_householder == kTcN && head_k_dim == kHeadK && head_v_dim == kHeadV,
                "gdp_prefill_sm120: requires N=3, K=128, V=64");
    TORCH_CHECK(query.size(0) == num_tokens && query.size(1) == num_heads && query.size(2) == kHeadK,
                "gdp_prefill_sm120: query shape mismatch");
    TORCH_CHECK(value.size(0) == num_tokens && value.size(1) == kTcN && value.size(2) == num_heads,
                "gdp_prefill_sm120: value shape mismatch");
    TORCH_CHECK(ssm_states.size(1) == num_heads && ssm_states.size(2) == kHeadV &&
                    ssm_states.size(3) == kHeadK,
                "gdp_prefill_sm120: ssm_states shape mismatch");
    TORCH_CHECK(batch >= 0 && cache_indices.size(0) >= batch,
                "gdp_prefill_sm120: batch/cache_indices mismatch");

    c10::cuda::CUDAGuard guard(query.device());
    at::Tensor out = at::empty({num_tokens, num_heads, kHeadV}, query.options());
    if (num_tokens == 0 || batch == 0) {
        return out;
    }

    // Zero-copy for 16B-aligned strided conv-split views; contiguous fallback only if unaligned.
    at::Tensor q_t = is_16b_aligned_3d(query) ? query : query.contiguous();
    at::Tensor k_t = is_16b_aligned_4d(key) ? key : key.contiguous();
    at::Tensor v_t = is_16b_aligned_4d(value) ? value : value.contiguous();
    at::Tensor a_t = (alpha.dtype() == torch::kFloat32) ? alpha : alpha.to(torch::kFloat32);
    at::Tensor b_3d = (beta.dim() == 3) ? beta : beta.reshape({num_tokens, kTcN, num_heads});
    at::Tensor b_t = (b_3d.dtype() == torch::kFloat32) ? b_3d : b_3d.to(torch::kFloat32);

    const bf16* q_ptr = reinterpret_cast<const bf16*>(q_t.data_ptr());
    const bf16* k_ptr = reinterpret_cast<const bf16*>(k_t.data_ptr());
    const bf16* v_ptr = reinterpret_cast<const bf16*>(v_t.data_ptr());
    const float* a_ptr = a_t.data_ptr<float>();
    const float* b_ptr = b_t.data_ptr<float>();
    float* ssm_ptr = ssm_states.data_ptr<float>();
    bf16* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

    const void* cu_ptr = cu_seqlens.data_ptr();
    const bool cu_i64 = (cu_seqlens.dtype() == torch::kInt64);
    const void* slot_ptr = cache_indices.data_ptr();
    const bool slots_i64 = (cache_indices.dtype() == torch::kInt64);

    const int dev = query.device().index();
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(query.device());

    if (batch == 1) {
        ensure_stage_b_smem<false>(dev);
        const int total_chunks = (num_tokens + kTcC - 1) / kTcC;
        const int strip_chunks = std::min(total_chunks, get_strip_chunks());
        const int strip_tokens = strip_chunks * kTcC;

        // Zero persistent VRAM: transient L2-resident PackedPre scratch via caching allocator.
        const int64_t pre_bytes =
            static_cast<int64_t>(num_heads) * strip_chunks * static_cast<int64_t>(sizeof(PackedPre));
        at::Tensor pre_buf = at::empty({pre_bytes}, opts_u8);
        PackedPre* pre_ptr = reinterpret_cast<PackedPre*>(pre_buf.data_ptr());

        const int num_strips = (num_tokens + strip_tokens - 1) / strip_tokens;
        for (int s = 0; s < num_strips; ++s) {
            const int s_tok0 = s * strip_tokens;
            const int s_tok1 = std::min(num_tokens, s_tok0 + strip_tokens);
            const int s_chunks = (s_tok1 - s_tok0 + kTcC - 1) / kTcC;
            const bool a_pdl_in = (s > 0) ? pdl : false;
            const bool b_pdl_out = (s + 1 < num_strips) ? pdl : false;

            launch_with_pdl(
                gdp_prefill_stage_a_kernel<false>,
                dim3(static_cast<unsigned>(num_heads * s_chunks)),
                dim3(256),
                0,
                stream,
                a_pdl_in,
                q_ptr, q_t.stride(0), q_t.stride(1),
                k_ptr, k_t.stride(0), k_t.stride(1), k_t.stride(2),
                a_ptr, a_t.stride(0), a_t.stride(1),
                b_ptr, b_t.stride(0), b_t.stride(1), b_t.stride(2),
                cu_ptr, cu_i64,
                slot_ptr, slots_i64,
                nullptr,
                num_tokens, s_tok0, s_tok1,
                num_heads, s_chunks,
                pre_ptr,
                a_pdl_in, pdl);

            launch_with_pdl(
                gdp_prefill_stage_b_kernel<false>,
                dim3(static_cast<unsigned>(num_heads * (kHeadV / kTcVTile))),
                dim3((kTcCWarps + 1) * 32),
                kStageBSmemBytes,
                stream,
                pdl,
                pre_ptr,
                v_ptr, v_t.stride(0), v_t.stride(1), v_t.stride(2),
                ssm_ptr, ssm_states.stride(0), ssm_states.stride(1), ssm_states.stride(2),
                cu_ptr, cu_i64,
                slot_ptr, slots_i64,
                nullptr,
                num_tokens, s_tok0, s_tok1,
                num_heads, s_chunks,
                out_ptr,
                pdl, b_pdl_out);
        }
        return out;
    }

    // Multi-sequence varlen path (B > 1): zero host sync, full cross-sequence parallelism.
    ensure_stage_b_smem<true>(dev);
    const int max_chunks = std::min(num_tokens, (num_tokens / kTcC) + batch);

    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(query.device());
    at::Tensor chunk_offsets = at::empty({batch + 1}, opts_i32);
    at::Tensor chunk_descs = at::empty({max_chunks * 2}, opts_i32);
    const int64_t pre_bytes =
        static_cast<int64_t>(num_heads) * max_chunks * static_cast<int64_t>(sizeof(PackedPre));
    at::Tensor pre_buf = at::empty({pre_bytes}, opts_u8);

    int32_t* offsets_ptr = chunk_offsets.data_ptr<int32_t>();
    int2* descs_ptr = reinterpret_cast<int2*>(chunk_descs.data_ptr<int32_t>());
    PackedPre* pre_ptr = reinterpret_cast<PackedPre*>(pre_buf.data_ptr());

    launch_with_pdl(
        gdp_varlen_plan_kernel,
        dim3(1),
        dim3(256),
        0,
        stream,
        false,
        cu_ptr, cu_i64,
        slot_ptr, slots_i64,
        batch, num_tokens, max_chunks,
        offsets_ptr, descs_ptr,
        pdl);

    launch_with_pdl(
        gdp_prefill_stage_a_kernel<true>,
        dim3(static_cast<unsigned>(num_heads * max_chunks)),
        dim3(256),
        0,
        stream,
        pdl,
        q_ptr, q_t.stride(0), q_t.stride(1),
        k_ptr, k_t.stride(0), k_t.stride(1), k_t.stride(2),
        a_ptr, a_t.stride(0), a_t.stride(1),
        b_ptr, b_t.stride(0), b_t.stride(1), b_t.stride(2),
        cu_ptr, cu_i64,
        slot_ptr, slots_i64,
        descs_ptr,
        num_tokens, 0, num_tokens,
        num_heads, max_chunks,
        pre_ptr,
        pdl, pdl);

    launch_with_pdl(
        gdp_prefill_stage_b_kernel<true>,
        dim3(static_cast<unsigned>(num_heads * (kHeadV / kTcVTile)), static_cast<unsigned>(batch)),
        dim3((kTcCWarps + 1) * 32),
        kStageBSmemBytes,
        stream,
        pdl,
        pre_ptr,
        v_ptr, v_t.stride(0), v_t.stride(1), v_t.stride(2),
        ssm_ptr, ssm_states.stride(0), ssm_states.stride(1), ssm_states.stride(2),
        cu_ptr, cu_i64,
        slot_ptr, slots_i64,
        offsets_ptr,
        num_tokens, 0, num_tokens,
        num_heads, max_chunks,
        out_ptr,
        pdl, false);

    return out;
}
