// Single-Launch SM120 PDL + DSMEM Cluster Fused BF16 Router GEMV + Top-K (qf_fused_router_sm120):
//   - Target: M <= 32, H >= 64 (H % 64 == 0: e.g. H=2048, 2560, 3072, 4096), E <= 512, K <= 16.
//   - Fuses BF16 Router GEMV ([M, H] @ [E, H]^T) + Top-K (softmax or sigmoid + optional
//     correction_bias + renormalize + routed_scaling_factor) into ONE CUDA-Graph-safe launch:
//       1. PDL pre-wait prologue: streams up to 2 K-chunks/warp of immutable BF16 router weights
//          directly into registers via 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.b32
//          (with 128-bit fallback when unaligned to 32B) + L2 prefetch of correction_bias.
//       2. Post-PDL-wait BF16 m16n8k16 Tensor Core GEMV using register-resident prefetched weights
//          and L2-resident coherent activation loads (zero SMEM staging, zero K-shuffles).
//       3. Split-K reduction via SM120 CUDA Cluster Launch (cluster=(1, split_k, 1), split_k=2 or 4)
//          using DSMEM mapa.shared::cluster.u32 + ld.shared::cluster.v4.f32 (falling back cleanly
//          to L2 global partials scratch when cluster launch is unavailable or disabled).
//       4. Deadlock-free self-resetting GPU-scope release-acquire atomic arrival barrier
//          (atom.acq_rel.gpu.global.add.s32 + st.relaxed.gpu.global.s32).
//       5. Last-arriving CTA/cluster computes parallel warp Top-K over finalized L2 router_logits
//          with IEEE-754 order-preserving uint64 keys + griddepcontrol.launch_dependents.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>

namespace {

constexpr int32_t kRouterMaxM = 32;
constexpr int32_t kRouterMaxE = 512;
constexpr int32_t kRouterMaxK = 16;
constexpr int32_t kRouterMaxWarps = 8;
constexpr int32_t kRouterMaxEPerLane = kRouterMaxE / 32;  // 16
constexpr int32_t kRouterMaxNBlocks = (kRouterMaxE + 15) / 16;  // 32

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("bar.warp.sync 0xffffffff;\n\tgriddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t smem_u32(void const* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cluster_arrive() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void cluster_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ float4 ld_dsm_v4_f32(uint32_t smem_addr, uint32_t peer_rank) {
    float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n"
        "  .reg .u32 raddr;\n"
        "  mapa.shared::cluster.u32 raddr, %4, %5;\n"
        "  ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [raddr];\n"
        "}\n"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "r"(smem_addr), "r"(peer_rank)
        : "memory");
#else
    (void)smem_addr; (void)peer_rank;
#endif
    return r;
}

__device__ __forceinline__ void st_dsm_i32(uint32_t smem_addr, uint32_t peer_rank, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n"
        "  .reg .u32 raddr;\n"
        "  mapa.shared::cluster.u32 raddr, %0, %1;\n"
        "  st.shared::cluster.s32 [raddr], %2;\n"
        "}\n"
        :
        : "r"(smem_addr), "r"(peer_rank), "r"(val)
        : "memory");
#else
    (void)smem_addr; (void)peer_rank; (void)val;
#endif
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ int32_t atomic_add_acq_rel_gpu_i32(int32_t* ptr, int32_t val) {
    int32_t prev = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(prev)
                 : "l"(ptr), "r"(val)
                 : "memory");
#else
    prev = atomicAdd(ptr, val);
#endif
    return prev;
}

__device__ __forceinline__ void st_relaxed_gpu_i32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;"
                 :
                 : "l"(ptr), "r"(val)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void prefetch_l2(void const* ptr) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
}

// Side-effecting 256-bit streaming weight load pinned ahead of griddepcontrol.wait.
__device__ __forceinline__ u32x8 ld_w_evict_v8_pinned(void const* ptr, bool aligned32) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDA_VERSION >= 12090
    if (aligned32) {
        asm volatile(
            "ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
            : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
              "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
            : "l"(ptr)
            : "memory");
        return r;
    }
#else
    (void)aligned32;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "{\n"
        "  .reg .b64 p;\n"
        "  createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "  ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%8], p;\n"
        "  ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%4, %5, %6, %7}, [%8+16], p;\n"
        "}\n"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
#else
    uint4 const lo = *reinterpret_cast<uint4 const*>(ptr);
    uint4 const hi = *reinterpret_cast<uint4 const*>(reinterpret_cast<uint8_t const*>(ptr) + 16);
    r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
    r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
#endif
    return r;
}

__device__ __forceinline__ u32x8 ld_x_coherent_v8(void const* ptr) {
    u32x8 r;
    asm volatile(
        "ld.global.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
        "ld.global.v4.u32 {%4, %5, %6, %7}, [%8+16];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
    return r;
}

__device__ __forceinline__ float ld_cg_f32(float const* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ float4 ld_cg_v4_f32(float const* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float4 ld_nc_v4_f32(float const* ptr) {
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_v4_f32(float* ptr, float4 v) {
    asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ void bf16_mma_m16n8k16(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float div_rn_f32(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t const lo = static_cast<uint32_t>(v & 0xFFFFFFFFull);
        uint32_t const hi = static_cast<uint32_t>(v >> 32);
        uint32_t const plo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
        uint32_t const phi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
        uint64_t const peer = (static_cast<uint64_t>(phi) << 32) | static_cast<uint64_t>(plo);
        if (peer > v) v = peer;
    }
    return v;
}

// IEEE-754 order-preserving float -> uint64 key:
//   - Larger float -> strictly larger key_u32 (all non-NaN floats map to key_u32 >= 0x007FFFFF > 0)
//   - Ties broken by smaller expert_id (0xFFFF - expert_id)
//   - NaN or invalid maps to 0.
__device__ __forceinline__ uint64_t pack_key_asc_id(float sel, int32_t expert_id) {
    if (!(sel == sel)) return 0ull;  // exclude NaN
    float const clean = sel + 0.0f;  // normalize -0.0f -> +0.0f
    uint32_t const bits = __float_as_uint(clean);
    uint32_t const key_u32 = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    uint32_t const inv_id = 0xFFFFu - static_cast<uint32_t>(expert_id & 0xFFFF);
    return (static_cast<uint64_t>(key_u32) << 16) | static_cast<uint64_t>(inv_id);
}

template <int32_t kMaxMTiles>
__device__ __forceinline__ void mma_chunk_64(
        float (&acc)[kMaxMTiles][4],
        u32x8 const& wa,
        u32x8 const& wb,
        uint8_t const* x_base,
        int64_t x_row_bytes,
        int64_t k_off_bytes,
        int32_t group,
        int32_t rows) {
#pragma unroll
    for (int32_t mt = 0; mt < kMaxMTiles; ++mt) {
        if (mt * 8 < rows) {
            int32_t const tok = min(mt * 8 + group, rows - 1);
            u32x8 const xs = ld_x_coherent_v8(x_base + static_cast<int64_t>(tok) * x_row_bytes + k_off_bytes);
            float a0 = acc[mt][0], a1 = acc[mt][1], a2 = acc[mt][2], a3 = acc[mt][3];
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                bf16_mma_m16n8k16(a0, a1, a2, a3,
                                  wa.v[2 * s], wb.v[2 * s], wa.v[2 * s + 1], wb.v[2 * s + 1],
                                  xs.v[2 * s], xs.v[2 * s + 1]);
            }
            acc[mt][0] = a0; acc[mt][1] = a1; acc[mt][2] = a2; acc[mt][3] = a3;
        }
    }
}

// ============================================================================
// Single-Launch SM120 PDL + DSMEM Cluster Fused Router GEMV + Top-K Kernel
// Grid:    (n_blocks = ceil(E/16), kSplitK, 1)
// Cluster: (1, kSplitK, 1) when kUseDsmem == true
// Block:   (warps * 32, 1, 1) with warps in [1, 8]
// ============================================================================
template <int32_t kSplitK, bool kUseDsmem, int32_t kMaxMTiles>
__global__ void __launch_bounds__(256, 2) qf_fused_router_topk_kernel(
        __nv_bfloat16 const* __restrict__ x,
        __nv_bfloat16 const* __restrict__ weight,
        void const* __restrict__ correction_bias,
        float* __restrict__ partials_gmem,
        int32_t* __restrict__ arrive_counter,
        float* __restrict__ router_logits,
        float* __restrict__ topk_weights,
        int32_t* __restrict__ topk_ids,
        int32_t M,
        int32_t H,
        int32_t E,
        int32_t K,
        int32_t warps,
        int32_t chunks_per_split,
        int32_t chunks_per_warp,
        int32_t score_func,          // 0 = softmax, 1 = sigmoid
        bool renormalize,
        bool has_bias,
        bool bias_is_bf16,
        bool w_aligned32,
        bool use_pdl,
        float routed_scaling_factor) {
    int32_t const tid = threadIdx.x;
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const group = lane >> 2;
    int32_t const quad = lane & 3;
    int32_t const n_tile = blockIdx.x;
    int32_t const k_split = blockIdx.y;
    int32_t const n_blocks = gridDim.x;
    int32_t const threads = warps * 32;

    int32_t const first_e = n_tile * 16;
    int32_t const row_a = min(first_e + group, E - 1);
    int32_t const row_b = min(first_e + group + 8, E - 1);

    uint8_t const* x_base = reinterpret_cast<uint8_t const*>(x);
    uint8_t const* w_base = reinterpret_cast<uint8_t const*>(weight);
    int64_t const row_bytes = static_cast<int64_t>(H) * 2;
    int32_t const split_chunk_base = k_split * chunks_per_split;
    int32_t const chunk0 = split_chunk_base + warp * chunks_per_warp;

    // Stage 1 (PDL overlap prologue): prefetch up to 2 K-chunks/warp of immutable BF16
    // router weights into registers via streaming L2::evict_first loads before PDL wait.
    int64_t const off0 = static_cast<int64_t>(chunk0) * 128 + quad * 32;
    u32x8 const wa_p0 = ld_w_evict_v8_pinned(w_base + static_cast<int64_t>(row_a) * row_bytes + off0, w_aligned32);
    u32x8 const wb_p0 = ld_w_evict_v8_pinned(w_base + static_cast<int64_t>(row_b) * row_bytes + off0, w_aligned32);

    u32x8 wa_p1, wb_p1;
    int64_t const off1 = static_cast<int64_t>(chunk0 + 1) * 128 + quad * 32;
    if (chunks_per_warp >= 2) {
        wa_p1 = ld_w_evict_v8_pinned(w_base + static_cast<int64_t>(row_a) * row_bytes + off1, w_aligned32);
        wb_p1 = ld_w_evict_v8_pinned(w_base + static_cast<int64_t>(row_b) * row_bytes + off1, w_aligned32);
    }

    if (has_bias && k_split == 0 && tid == 0) {
        int32_t const elem_bytes = bias_is_bf16 ? 2 : 4;
        prefetch_l2(reinterpret_cast<uint8_t const*>(correction_bias) + static_cast<int64_t>(first_e) * elem_bytes);
    }

    float acc[kMaxMTiles][4];
#pragma unroll
    for (int32_t mt = 0; mt < kMaxMTiles; ++mt) {
        acc[mt][0] = 0.f; acc[mt][1] = 0.f; acc[mt][2] = 0.f; acc[mt][3] = 0.f;
    }

    if (use_pdl) {
        pdl_wait();
    }

    // Stage 2: BF16 m16n8k16 Tensor Core GEMV using register-resident prefetched weights.
    mma_chunk_64<kMaxMTiles>(acc, wa_p0, wb_p0, x_base, row_bytes, off0, group, M);
    if (chunks_per_warp >= 2) {
        mma_chunk_64<kMaxMTiles>(acc, wa_p1, wb_p1, x_base, row_bytes, off1, group, M);
    }
    for (int32_t step = 2; step < chunks_per_warp; ++step) {
        int64_t const off = static_cast<int64_t>(chunk0 + step) * 128 + quad * 32;
        u32x8 const wa = ld_w_evict_v8_pinned(w_base + static_cast<int64_t>(row_a) * row_bytes + off, w_aligned32);
        u32x8 const wb = ld_w_evict_v8_pinned(w_base + static_cast<int64_t>(row_b) * row_bytes + off, w_aligned32);
        mma_chunk_64<kMaxMTiles>(acc, wa, wb, x_base, row_bytes, off, group, M);
    }

    // Stage 3: CTA-local transposed SMEM warp reduction.
    __shared__ alignas(16) float s_partials[kMaxMTiles * kRouterMaxWarps * 128];
    __shared__ alignas(16) float s_reduced[kUseDsmem ? (kMaxMTiles * 8 * 16) : 4];
    __shared__ int32_t s_is_last;

#pragma unroll
    for (int32_t mt = 0; mt < kMaxMTiles; ++mt) {
        if (mt * 8 < M) {
            int32_t const w_base_s = (mt * warps + warp) * 128;
            int32_t const lr0 = quad * 2;
            int32_t const lr1 = lr0 + 1;
            s_partials[w_base_s + lr0 * 16 + group]     = acc[mt][0];
            s_partials[w_base_s + lr1 * 16 + group]     = acc[mt][1];
            s_partials[w_base_s + lr0 * 16 + group + 8] = acc[mt][2];
            s_partials[w_base_s + lr1 * 16 + group + 8] = acc[mt][3];
        }
    }
    __syncthreads();

    // Stage 4: Split-K reduction + deadlock-free self-resetting GPU-scope atomic arrival.
    int32_t const total_elems = M * 16;
    bool const vec4_e = ((E & 3) == 0);
    bool const multi_cta_final = kUseDsmem && (M > warps);

    if constexpr (kSplitK == 1) {
        for (int32_t elem = tid; elem < total_elems; elem += threads) {
            int32_t const r_idx = elem >> 4;
            int32_t const local_e = elem & 15;
            int32_t const feat = first_e + local_e;
            if (feat < E) {
                int32_t const mt_idx = r_idx >> 3;
                int32_t const lr_idx = r_idx & 7;
                int32_t const s_off = (mt_idx * warps) * 128 + lr_idx * 16 + local_e;
                float total = 0.f;
                for (int32_t w = 0; w < warps; ++w) {
                    total += s_partials[s_off + w * 128];
                }
                router_logits[static_cast<int64_t>(r_idx) * E + feat] = total;
            }
        }
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
            int32_t const prev = atomic_add_acq_rel_gpu_i32(arrive_counter + n_blocks, 1);
            if (prev == n_blocks - 1) {
                st_relaxed_gpu_i32(arrive_counter + n_blocks, 0);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
    } else if constexpr (kUseDsmem) {
        for (int32_t elem = tid; elem < total_elems; elem += threads) {
            int32_t const r_idx = elem >> 4;
            int32_t const local_e = elem & 15;
            int32_t const mt_idx = r_idx >> 3;
            int32_t const lr_idx = r_idx & 7;
            int32_t const s_off = (mt_idx * warps) * 128 + lr_idx * 16 + local_e;
            float total = 0.f;
            for (int32_t w = 0; w < warps; ++w) {
                total += s_partials[s_off + w * 128];
            }
            s_reduced[elem] = total;
        }
        if (tid == 0) s_is_last = 0;
        __syncthreads();
        cluster_arrive();
        cluster_wait();

        uint32_t const reduced_smem_addr = smem_u32(s_reduced);
        uint32_t const is_last_smem_addr = smem_u32(&s_is_last);
        if (k_split == 0) {
            int32_t const total_vecs = M * 4;
            for (int32_t vec_idx = tid; vec_idx < total_vecs; vec_idx += threads) {
                int32_t const r_idx = vec_idx >> 2;
                int32_t const local_e4 = (vec_idx & 3) * 4;
                int32_t const feat = first_e + local_e4;
                uint32_t const dsm_off = reduced_smem_addr + static_cast<uint32_t>(vec_idx) * 16u;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int32_t sp = 0; sp < kSplitK; ++sp) {
                    float4 const v = ld_dsm_v4_f32(dsm_off, static_cast<uint32_t>(sp));
                    sum.x += v.x;
                    sum.y += v.y;
                    sum.z += v.z;
                    sum.w += v.w;
                }
                if (vec4_e) {
                    if (feat < E) {
                        st_global_v4_f32(router_logits + static_cast<int64_t>(r_idx) * E + feat, sum);
                    }
                } else {
                    int64_t const row_off = static_cast<int64_t>(r_idx) * E;
                    if (feat + 0 < E) router_logits[row_off + feat + 0] = sum.x;
                    if (feat + 1 < E) router_logits[row_off + feat + 1] = sum.y;
                    if (feat + 2 < E) router_logits[row_off + feat + 2] = sum.z;
                    if (feat + 3 < E) router_logits[row_off + feat + 3] = sum.w;
                }
            }
            if (multi_cta_final) {
                fence_acq_rel_gpu();
                __syncthreads();
                if (tid == 0) {
                    int32_t const prev_n = atomic_add_acq_rel_gpu_i32(arrive_counter + n_blocks, 1);
                    int32_t const win = (prev_n == n_blocks - 1) ? 1 : 0;
                    if (win) st_relaxed_gpu_i32(arrive_counter + n_blocks, 0);
                    s_is_last = win;
#pragma unroll
                    for (int32_t peer = 1; peer < kSplitK; ++peer) {
                        st_dsm_i32(is_last_smem_addr, static_cast<uint32_t>(peer), win);
                    }
                }
            }
        }
        cluster_arrive();
        cluster_wait();
        if (!multi_cta_final) {
            if (k_split == 0) {
                fence_acq_rel_gpu();
                __syncthreads();
                if (tid == 0) {
                    int32_t const prev_n = atomic_add_acq_rel_gpu_i32(arrive_counter + n_blocks, 1);
                    if (prev_n == n_blocks - 1) {
                        st_relaxed_gpu_i32(arrive_counter + n_blocks, 0);
                        s_is_last = 1;
                    } else {
                        s_is_last = 0;
                    }
                }
                __syncthreads();
            }
        } else {
            __syncthreads();
        }
    } else {
        // Non-cluster L2 scratch fallback (two-level reduction via arrive_counter[0..n_blocks]).
        int64_t const split_stride_elems = static_cast<int64_t>(M) * 16;
        int64_t const tile_partials_base = static_cast<int64_t>(n_tile) * kSplitK * split_stride_elems;
        int64_t const split_partials_base = tile_partials_base + static_cast<int64_t>(k_split) * split_stride_elems;
        for (int32_t elem = tid; elem < total_elems; elem += threads) {
            int32_t const r_idx = elem >> 4;
            int32_t const local_e = elem & 15;
            int32_t const mt_idx = r_idx >> 3;
            int32_t const lr_idx = r_idx & 7;
            int32_t const s_off = (mt_idx * warps) * 128 + lr_idx * 16 + local_e;
            float total = 0.f;
            for (int32_t w = 0; w < warps; ++w) {
                total += s_partials[s_off + w * 128];
            }
            partials_gmem[split_partials_base + elem] = total;
        }
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
            int32_t const prev_k = atomic_add_acq_rel_gpu_i32(arrive_counter + n_tile, 1);
            if (prev_k == kSplitK - 1) {
                st_relaxed_gpu_i32(arrive_counter + n_tile, 0);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        if (s_is_last == 1) {
            fence_acq_rel_gpu();
            for (int32_t elem = tid; elem < total_elems; elem += threads) {
                int32_t const r_idx = elem >> 4;
                int32_t const local_e = elem & 15;
                int32_t const feat = first_e + local_e;
                if (feat < E) {
                    float acc_f = 0.f;
#pragma unroll
                    for (int32_t sp = 0; sp < kSplitK; ++sp) {
                        acc_f += ld_cg_f32(partials_gmem + tile_partials_base +
                                           static_cast<int64_t>(sp) * split_stride_elems + elem);
                    }
                    router_logits[static_cast<int64_t>(r_idx) * E + feat] = acc_f;
                }
            }
            fence_acq_rel_gpu();
            __syncthreads();
            if (tid == 0) {
                int32_t const prev_n = atomic_add_acq_rel_gpu_i32(arrive_counter + n_blocks, 1);
                if (prev_n == n_blocks - 1) {
                    st_relaxed_gpu_i32(arrive_counter + n_blocks, 0);
                    s_is_last = 2;
                } else {
                    s_is_last = 0;
                }
            }
            __syncthreads();
        }
    }

    // Stage 5: Last-arriving CTA (or full winning cluster when multi_cta_final) runs parallel
    // warp Top-K over finalized L2 router_logits.
    bool const is_final = (kSplitK == 1 || kUseDsmem) ? (s_is_last == 1) : (s_is_last == 2);
    if (is_final) {
        fence_acq_rel_gpu();
        int32_t const experts_per_lane = (E + 31) >> 5;
        bool const use_vec4 = vec4_e && ((experts_per_lane & 3) == 0);

        int32_t const row_start = multi_cta_final ? (k_split * warps + warp) : warp;
        int32_t const row_step = multi_cta_final ? (kSplitK * warps) : warps;

        for (int32_t row = row_start; row < M; row += row_step) {
            float vals_reg[kRouterMaxEPerLane];
            uint64_t packed_reg[kRouterMaxEPerLane];
            int64_t const row_logit_base = static_cast<int64_t>(row) * E;
            float row_max = -INFINITY;

            if (use_vec4) {
                int32_t const v4_iters = experts_per_lane >> 2;
                for (int32_t vi = 0; vi < v4_iters; ++vi) {
                    int32_t const e_base = (vi * 32 + lane) * 4;
                    float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    if (e_base < E) {
                        v = ld_cg_v4_f32(router_logits + row_logit_base + e_base);
                        row_max = fmaxf(row_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
                    }
                    vals_reg[vi * 4 + 0] = v.x;
                    vals_reg[vi * 4 + 1] = v.y;
                    vals_reg[vi * 4 + 2] = v.z;
                    vals_reg[vi * 4 + 3] = v.w;
                }
            } else {
                for (int32_t ei = 0; ei < experts_per_lane; ++ei) {
                    int32_t const e_idx = ei * 32 + lane;
                    float v = -INFINITY;
                    if (e_idx < E) {
                        v = ld_cg_f32(router_logits + row_logit_base + e_idx);
                        row_max = fmaxf(row_max, v);
                    }
                    vals_reg[ei] = v;
                }
            }

            // Compute score transform & pack selection keys into packed_reg.
            // To minimize register pressure (zero spills at E=512), vals_reg holds:
            //   - sigmoid: sigmoid(logit)
            //   - softmax + renormalize: raw logit (global softmax computed on the fly only if has_bias)
            //   - softmax + !renormalize: global softmax probability
            bool const need_global_softmax = (score_func == 0) && (has_bias || !renormalize);
            float safe_max = 0.0f;
            float inv_exp_sum = 0.0f;
            bool finite_max = false;
            if (need_global_softmax) {
                row_max = warp_reduce_max_f32(row_max);
                finite_max = (row_max > -INFINITY) && (row_max < INFINITY);
                safe_max = finite_max ? row_max : 0.0f;
                float exp_sum = 0.0f;
                for (int32_t ei = 0; ei < experts_per_lane; ++ei) {
                    int32_t const e_idx = use_vec4
                        ? (((ei >> 2) * 32 + lane) * 4 + (ei & 3))
                        : (ei * 32 + lane);
                    if (e_idx < E && finite_max) {
                        exp_sum += expf(vals_reg[ei] - safe_max);
                    }
                }
                exp_sum = warp_reduce_sum_f32(exp_sum);
                inv_exp_sum = (exp_sum > 0.0f) ? div_rn_f32(1.0f, exp_sum) : 0.0f;
            }

            float const* bias_f32 = reinterpret_cast<float const*>(correction_bias);
            __nv_bfloat16 const* bias_bf16 = reinterpret_cast<__nv_bfloat16 const*>(correction_bias);

            if (use_vec4 && has_bias && !bias_is_bf16) {
                int32_t const v4_iters = experts_per_lane >> 2;
                for (int32_t vi = 0; vi < v4_iters; ++vi) {
                    int32_t const e_base = (vi * 32 + lane) * 4;
                    float4 bv = (e_base < E) ? ld_nc_v4_f32(bias_f32 + e_base)
                                             : make_float4(0.f, 0.f, 0.f, 0.f);
                    float const b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                    for (int32_t sub = 0; sub < 4; ++sub) {
                        int32_t const ei = vi * 4 + sub;
                        int32_t const e_idx = e_base + sub;
                        uint64_t p_val = 0ull;
                        if (e_idx < E) {
                            float sel = vals_reg[ei];
                            if (score_func == 1) {
                                float const s = div_rn_f32(1.0f, 1.0f + expf(-vals_reg[ei]));
                                vals_reg[ei] = s;
                                sel = s;
                            } else if (need_global_softmax) {
                                float const p = finite_max ? (expf(vals_reg[ei] - safe_max) * inv_exp_sum) : 0.0f;
                                if (!renormalize) vals_reg[ei] = p;
                                sel = p;
                            }
                            p_val = pack_key_asc_id(sel + b_arr[sub], e_idx);
                        }
                        packed_reg[ei] = p_val;
                    }
                }
            } else {
                for (int32_t ei = 0; ei < experts_per_lane; ++ei) {
                    int32_t const e_idx = use_vec4
                        ? (((ei >> 2) * 32 + lane) * 4 + (ei & 3))
                        : (ei * 32 + lane);
                    uint64_t p_val = 0ull;
                    if (e_idx < E) {
                        float sel = vals_reg[ei];
                        if (score_func == 1) {
                            float const s = div_rn_f32(1.0f, 1.0f + expf(-vals_reg[ei]));
                            vals_reg[ei] = s;
                            sel = s;
                        } else if (need_global_softmax) {
                            float const p = finite_max ? (expf(vals_reg[ei] - safe_max) * inv_exp_sum) : 0.0f;
                            if (!renormalize) {
                                vals_reg[ei] = p;
                            }
                            sel = p;
                        }
                        if (has_bias) {
                            float const b = bias_is_bf16
                                ? __bfloat162float(bias_bf16[e_idx])
                                : __ldg(bias_f32 + e_idx);
                            sel += b;
                        }
                        p_val = pack_key_asc_id(sel, e_idx);
                    }
                    packed_reg[ei] = p_val;
                }
            }

            // Iterative warp-parallel Top-K selection into lanes 0..K-1.
            int32_t slot_id = -1;
            float slot_val = 0.0f;
            for (int32_t slot = 0; slot < K; ++slot) {
                uint64_t best_local = 0ull;
                for (int32_t ei = 0; ei < experts_per_lane; ++ei) {
                    if (packed_reg[ei] > best_local) best_local = packed_reg[ei];
                }
                uint64_t const best = warp_reduce_max_u64(best_local);
                bool const has_best = (best != 0ull);
                int32_t const best_id = has_best ? (0xFFFF - static_cast<int32_t>(best & 0xFFFFull)) : -1;
                float hit_val = 0.0f;
                if (has_best) {
                    for (int32_t ei = 0; ei < experts_per_lane; ++ei) {
                        if (packed_reg[ei] == best) {
                            hit_val = vals_reg[ei];
                            packed_reg[ei] = 0ull;
                        }
                    }
                }
                int32_t const owner_lane = use_vec4 ? ((best_id >> 2) & 31) : (best_id & 31);
                float const bcast_val = __shfl_sync(0xFFFFFFFFu, hit_val, owner_lane);
                if (lane == slot) {
                    slot_id = best_id;
                    slot_val = has_best ? bcast_val : 0.0f;
                }
            }

            // Finalize Top-K weights across lanes 0..K-1.
            bool const in_topk = (lane < K);
            bool const filled = in_topk && (slot_id >= 0);
            float w_val = 0.0f;
            if (score_func == 1) {
                w_val = filled ? slot_val : 0.0f;
                if (renormalize) {
                    float const w_sum = warp_reduce_sum_f32(w_val);
                    w_val = div_rn_f32(w_val, w_sum + 1e-20f);
                }
            } else if (renormalize) {
                float const ml = filled ? slot_val : -INFINITY;
                float const m_max = warp_reduce_max_f32(ml);
                bool const fmax_ok = (m_max > -INFINITY) && (m_max < INFINITY);
                float const smax = fmax_ok ? m_max : 0.0f;
                float const el = (filled && fmax_ok) ? expf(ml - smax) : 0.0f;
                float const el_sum = warp_reduce_sum_f32(el);
                w_val = (el_sum > 0.0f) ? div_rn_f32(el, el_sum) : 0.0f;
            } else {
                w_val = filled ? slot_val : 0.0f;
            }

            w_val = filled ? (w_val * routed_scaling_factor) : 0.0f;
            if (in_topk) {
                int64_t const out_off = static_cast<int64_t>(row) * K + lane;
                topk_ids[out_off] = slot_id;
                topk_weights[out_off] = w_val;
            }
        }
    }

    if (use_pdl) {
        __syncthreads();
        pdl_trigger();
    }
}

// ============================================================================
// Workspace, Cluster Feasibility Check & Launch Dispatch
// ============================================================================
struct RouterWs {
    at::Tensor partials;
    at::Tensor arrive_counter;
    int32_t cap_m = 0;
    int32_t cap_n_blocks = 0;
    int32_t cap_split_k = 0;
};
static RouterWs g_router_ws;

bool ensure_router_ws(const at::Tensor& like, int32_t req_m, int32_t req_e, int32_t req_split_k) {
    int32_t const req_nb = (req_e + 15) / 16;
    bool const same_dev = g_router_ws.arrive_counter.defined() &&
                          g_router_ws.arrive_counter.device() == like.device();
    if (same_dev && g_router_ws.cap_m >= req_m &&
        g_router_ws.cap_n_blocks >= req_nb && g_router_ws.cap_split_k >= req_split_k) {
        return false;
    }
    const c10::cuda::CUDAGuard guard(like.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(s, &cap_status));
    TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                "qf_fused_router_topk_prealloc() must be called before CUDA graph capture");

    int32_t const new_m = same_dev ? std::max(g_router_ws.cap_m, req_m) : std::max(req_m, kRouterMaxM);
    int32_t const new_nb = same_dev ? std::max(g_router_ws.cap_n_blocks, req_nb) : std::max(req_nb, kRouterMaxNBlocks);
    int32_t const new_sk = same_dev ? std::max(g_router_ws.cap_split_k, req_split_k) : std::max(req_split_k, 4);
    auto opts = like.options();

    g_router_ws.partials = at::empty({new_nb, new_sk, new_m, 16}, opts.dtype(at::kFloat));
    g_router_ws.arrive_counter = at::zeros({new_nb + 1}, opts.dtype(at::kInt));
    g_router_ws.cap_m = new_m;
    g_router_ws.cap_n_blocks = new_nb;
    g_router_ws.cap_split_k = new_sk;
    return true;
}

int32_t select_router_warps(int32_t chunks_per_split) {
    // Prefer chunks_per_warp == 2 (100% pre-wait weight prefetch in 2 register slots)
    constexpr int32_t kCands[6] = {8, 6, 5, 4, 2, 1};
    for (int32_t w : kCands) {
        if ((chunks_per_split % w) == 0 && (chunks_per_split / w) == 2) return w;
    }
    for (int32_t w : kCands) {
        if ((chunks_per_split % w) == 0) return w;
    }
    return 1;
}

template <int32_t kSplitK, bool kUseDsmem, int32_t kMaxMTiles>
bool can_launch_cluster(int32_t dev_idx, dim3 grid, dim3 block) {
    if constexpr (!kUseDsmem || kSplitK <= 1) {
        return false;
    } else {
        int32_t const d = dev_idx & 15;
        int32_t const w = static_cast<int32_t>(block.x >> 5);
        static int8_t s_cache[16][kRouterMaxWarps + 1] = {};
        if (w >= 1 && w <= kRouterMaxWarps) {
            int8_t const cached = s_cache[d][w];
            if (cached != 0) return cached > 0;
        }
        int32_t major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_idx);
        bool ok = false;
        if (major >= 9) {
            cudaLaunchConfig_t cfg = {};
            cfg.gridDim = grid;
            cfg.blockDim = block;
            cfg.dynamicSmemBytes = 0;
            int max_cluster = 0;
            cudaError_t err = cudaOccupancyMaxPotentialClusterSize(
                &max_cluster,
                qf_fused_router_topk_kernel<kSplitK, true, kMaxMTiles>,
                &cfg);
            if (err != cudaSuccess) {
                cudaGetLastError();  // clear sticky error
                ok = false;
            } else {
                ok = (max_cluster >= kSplitK);
            }
        }
        if (w >= 1 && w <= kRouterMaxWarps) {
            s_cache[d][w] = ok ? 1 : -1;
        }
        return ok;
    }
}

template <int32_t kSplitK, bool kUseDsmem, int32_t kMaxMTiles>
void launch_router_impl(
        cudaStream_t s,
        int32_t n_blocks,
        int32_t warps,
        bool pdl,
        __nv_bfloat16 const* x_ptr,
        __nv_bfloat16 const* w_ptr,
        void const* bias_ptr,
        float* partials_ptr,
        int32_t* counter_ptr,
        float* logits_ptr,
        float* topk_w_ptr,
        int32_t* topk_ids_ptr,
        int32_t M,
        int32_t H,
        int32_t E,
        int32_t K,
        int32_t chunks_per_split,
        int32_t chunks_per_warp,
        int32_t score_func,
        bool renormalize,
        bool has_bias,
        bool bias_is_bf16,
        bool w_aligned32,
        float routed_scaling_factor) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n_blocks, kSplitK, 1);
    cfg.blockDim = dim3(warps * 32, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = s;

    cudaLaunchAttribute attrs[2];
    int num_attrs = 0;
    attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[num_attrs].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    ++num_attrs;

    if constexpr (kUseDsmem && kSplitK > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim.x = 1;
        attrs[num_attrs].val.clusterDim.y = kSplitK;
        attrs[num_attrs].val.clusterDim.z = 1;
        ++num_attrs;
    }

    cfg.attrs = attrs;
    cfg.numAttrs = num_attrs;

    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        qf_fused_router_topk_kernel<kSplitK, kUseDsmem, kMaxMTiles>,
        x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
        logits_ptr, topk_w_ptr, topk_ids_ptr,
        M, H, E, K, warps, chunks_per_split, chunks_per_warp,
        score_func, renormalize, has_bias, bias_is_bf16, w_aligned32, pdl,
        routed_scaling_factor));
}

template <int32_t kMaxMTiles>
void dispatch_router_mt(
        cudaStream_t s,
        int32_t dev_idx,
        int32_t split_k,
        bool want_dsmem,
        int32_t n_blocks,
        int32_t warps,
        bool pdl,
        __nv_bfloat16 const* x_ptr,
        __nv_bfloat16 const* w_ptr,
        void const* bias_ptr,
        float* partials_ptr,
        int32_t* counter_ptr,
        float* logits_ptr,
        float* topk_w_ptr,
        int32_t* topk_ids_ptr,
        int32_t M,
        int32_t H,
        int32_t E,
        int32_t K,
        int32_t chunks_per_split,
        int32_t chunks_per_warp,
        int32_t score_func,
        bool renormalize,
        bool has_bias,
        bool bias_is_bf16,
        bool w_aligned32,
        float routed_scaling_factor) {
    dim3 const block(warps * 32, 1, 1);
    if (split_k == 4) {
        if (want_dsmem && can_launch_cluster<4, true, kMaxMTiles>(dev_idx, dim3(n_blocks, 4, 1), block)) {
            launch_router_impl<4, true, kMaxMTiles>(
                s, n_blocks, warps, pdl, x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
                logits_ptr, topk_w_ptr, topk_ids_ptr, M, H, E, K, chunks_per_split, chunks_per_warp,
                score_func, renormalize, has_bias, bias_is_bf16, w_aligned32, routed_scaling_factor);
        } else {
            launch_router_impl<4, false, kMaxMTiles>(
                s, n_blocks, warps, pdl, x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
                logits_ptr, topk_w_ptr, topk_ids_ptr, M, H, E, K, chunks_per_split, chunks_per_warp,
                score_func, renormalize, has_bias, bias_is_bf16, w_aligned32, routed_scaling_factor);
        }
    } else if (split_k == 2) {
        if (want_dsmem && can_launch_cluster<2, true, kMaxMTiles>(dev_idx, dim3(n_blocks, 2, 1), block)) {
            launch_router_impl<2, true, kMaxMTiles>(
                s, n_blocks, warps, pdl, x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
                logits_ptr, topk_w_ptr, topk_ids_ptr, M, H, E, K, chunks_per_split, chunks_per_warp,
                score_func, renormalize, has_bias, bias_is_bf16, w_aligned32, routed_scaling_factor);
        } else {
            launch_router_impl<2, false, kMaxMTiles>(
                s, n_blocks, warps, pdl, x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
                logits_ptr, topk_w_ptr, topk_ids_ptr, M, H, E, K, chunks_per_split, chunks_per_warp,
                score_func, renormalize, has_bias, bias_is_bf16, w_aligned32, routed_scaling_factor);
        }
    } else {
        launch_router_impl<1, false, kMaxMTiles>(
            s, n_blocks, warps, pdl, x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
            logits_ptr, topk_w_ptr, topk_ids_ptr, M, H, E, K, chunks_per_split, chunks_per_warp,
            score_func, renormalize, has_bias, bias_is_bf16, w_aligned32, routed_scaling_factor);
    }
}

}  // namespace

bool qf_fused_router_topk_prealloc(
        const at::Tensor& like,
        int64_t max_m,
        int64_t max_experts,
        int64_t max_split_k) {
    TORCH_CHECK(max_m >= 1 && max_m <= kRouterMaxM, "max_m must be in [1, 32]");
    TORCH_CHECK(max_experts >= 1 && max_experts <= kRouterMaxE, "max_experts must be in [1, 512]");
    TORCH_CHECK(max_split_k == 1 || max_split_k == 2 || max_split_k == 4,
                "max_split_k must be 1, 2, or 4");
    return ensure_router_ws(like, static_cast<int32_t>(max_m),
                            static_cast<int32_t>(max_experts),
                            static_cast<int32_t>(max_split_k));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_fused_router_topk(
        const at::Tensor& x,
        const at::Tensor& weight,
        const c10::optional<at::Tensor>& correction_bias,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl,
        int64_t cluster_size_override) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous CUDA BF16 [M, H]");
    TORCH_CHECK(weight.is_cuda() && weight.dim() == 2 && weight.scalar_type() == at::kBFloat16 &&
                weight.is_contiguous() && weight.device() == x.device(),
                "weight must be contiguous CUDA BF16 [E, H] on x.device");

    int32_t const M = static_cast<int32_t>(x.size(0));
    int32_t const H = static_cast<int32_t>(x.size(1));
    int32_t const E = static_cast<int32_t>(weight.size(0));
    int32_t const K = static_cast<int32_t>(top_k);

    TORCH_CHECK(weight.size(1) == H, "weight.size(1) must match x.size(1)");
    TORCH_CHECK(M >= 1 && M <= kRouterMaxM, "qf_fused_router_topk requires 1 <= M <= 32, got ", M);
    TORCH_CHECK(H >= 64 && (H % 64 == 0), "qf_fused_router_topk requires H % 64 == 0, got ", H);
    TORCH_CHECK(E >= 1 && E <= kRouterMaxE, "qf_fused_router_topk requires 1 <= E <= 512, got ", E);
    TORCH_CHECK(K >= 1 && K <= std::min(kRouterMaxK, E),
                "qf_fused_router_topk requires 1 <= top_k <= min(16, E), got ", K);
    TORCH_CHECK(score_func == 0 || score_func == 1,
                "score_func must be 0 (softmax) or 1 (sigmoid), got ", score_func);
    TORCH_CHECK(cluster_size_override == 0 || cluster_size_override == 1 ||
                cluster_size_override == 2 || cluster_size_override == 4,
                "cluster_size_override must be 0 (auto), 1 (no cluster), 2, or 4");

    bool has_bias = false;
    bool bias_is_bf16 = false;
    void const* bias_ptr = nullptr;
    if (correction_bias.has_value() && correction_bias.value().defined()) {
        auto const& b = correction_bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == x.device() && b.is_contiguous() && b.numel() == E,
                    "correction_bias must be contiguous CUDA [E] on x.device");
        TORCH_CHECK(b.scalar_type() == at::kFloat || b.scalar_type() == at::kBFloat16,
                    "correction_bias must be float32 or bfloat16");
        has_bias = true;
        bias_is_bf16 = (b.scalar_type() == at::kBFloat16);
        bias_ptr = b.data_ptr();
    }

    int32_t const total_chunks = H / 64;
    int32_t split_k = 1;
    bool want_dsmem = true;
    if (cluster_size_override == 4 && (total_chunks % 4) == 0) {
        split_k = 4;
        want_dsmem = true;
    } else if (cluster_size_override == 2 && (total_chunks % 2) == 0) {
        split_k = 2;
        want_dsmem = true;
    } else if (cluster_size_override == 1) {
        want_dsmem = false;
        split_k = ((total_chunks % 4) == 0) ? 4 : (((total_chunks % 2) == 0) ? 2 : 1);
    } else {
        // Auto: prefer split_k=4 DSMEM cluster when total_chunks divisible by 4, else 2, else 1.
        split_k = ((total_chunks % 4) == 0) ? 4 : (((total_chunks % 2) == 0) ? 2 : 1);
        want_dsmem = (split_k > 1);
    }

    int32_t const chunks_per_split = total_chunks / split_k;
    int32_t const warps = select_router_warps(chunks_per_split);
    int32_t const chunks_per_warp = chunks_per_split / warps;
    int32_t const n_blocks = (E + 15) / 16;

    ensure_router_ws(x, M, E, split_k);

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    int32_t const dev_idx = x.get_device();

    auto opts = x.options();
    auto router_logits = at::empty({M, E}, opts.dtype(at::kFloat));
    auto topk_weights = at::empty({M, K}, opts.dtype(at::kFloat));
    auto topk_ids = at::empty({M, K}, opts.dtype(at::kInt));

    auto const w_addr = reinterpret_cast<uintptr_t>(weight.data_ptr());
    bool const w_aligned32 = ((w_addr & 31u) == 0u) && (((H * 2) & 31) == 0);

    auto const* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
    auto const* w_ptr = reinterpret_cast<__nv_bfloat16 const*>(weight.data_ptr());
    float* partials_ptr = g_router_ws.partials.data_ptr<float>();
    int32_t* counter_ptr = g_router_ws.arrive_counter.data_ptr<int32_t>();
    float* logits_ptr = router_logits.data_ptr<float>();
    float* topk_w_ptr = topk_weights.data_ptr<float>();
    int32_t* topk_ids_ptr = topk_ids.data_ptr<int32_t>();
    float const rsf = static_cast<float>(routed_scaling_factor);

    if (M <= 8) {
        dispatch_router_mt<1>(
            s, dev_idx, split_k, want_dsmem, n_blocks, warps, pdl,
            x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
            logits_ptr, topk_w_ptr, topk_ids_ptr,
            M, H, E, K, chunks_per_split, chunks_per_warp,
            static_cast<int32_t>(score_func), renormalize, has_bias, bias_is_bf16,
            w_aligned32, rsf);
    } else if (M <= 16) {
        dispatch_router_mt<2>(
            s, dev_idx, split_k, want_dsmem, n_blocks, warps, pdl,
            x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
            logits_ptr, topk_w_ptr, topk_ids_ptr,
            M, H, E, K, chunks_per_split, chunks_per_warp,
            static_cast<int32_t>(score_func), renormalize, has_bias, bias_is_bf16,
            w_aligned32, rsf);
    } else {
        dispatch_router_mt<4>(
            s, dev_idx, split_k, want_dsmem, n_blocks, warps, pdl,
            x_ptr, w_ptr, bias_ptr, partials_ptr, counter_ptr,
            logits_ptr, topk_w_ptr, topk_ids_ptr,
            M, H, E, K, chunks_per_split, chunks_per_warp,
            static_cast<int32_t>(score_func), renormalize, has_bias, bias_is_bf16,
            w_aligned32, rsf);
    }

    return std::make_tuple(topk_weights, topk_ids, router_logits);
}
