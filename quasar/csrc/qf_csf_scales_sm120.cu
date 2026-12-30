// SPDX-License-Identifier: Apache-2.0
// Quasar: SM120/SM121 AOT CUDA Parallel Encoder & Bit-Exact Decoders for Lossless CSF
// Expert Scale Compression (`csf_32x2_v1`, `group_size` in {32, 64}).
//
// Exports five PyTorch/CUDA operators:
//   1. `qf_csf_encode_scales(scales_u8, group_size)`
//      -> `(payload_u8, group_offsets_i32, meta_i64)`
//      2-pass GPU parallel encoder + CUB exclusive scan. Globally optimizes every group
//      across all 6 lossless modes (`CONST`, `1BIT`, `2BIT`, `3BIT`, `4BIT`, `RAW`) and all
//      candidate bases in a single warp pass (<5 ms for 100 MiB, <50 ms for 3.2 GiB on SM120).
//   2. `qf_csf_decode_scales(payload_u8, group_offsets_i32, num_rows, num_cols, group_size, out, pdl)`
//      -> `uint8 [num_rows, num_cols]` (0-ULP bit-exact, zero-SMEM, 100% CUDA-Graph-safe, PDL).
//   3. `qf_csf_decode_experts_subset(payload_u8, group_offsets_i32, expert_ids_i32,
//                                    num_experts, expert_bytes, group_size, out, pdl)`
//      -> `uint8 [num_active, expert_bytes]` expanding ONLY active routed experts into a tiny
//      L2-resident scratch buffer (L2::evict_first read on compressed payload, L2-cached write
//      on expanded active scratch, zero-invasive bridge for all existing Quasar MoE kernels!).
//   4. `qf_csf_scatter_topk_experts(payload_u8, group_offsets_i32, topk_ids_i32,
//                                   num_experts, expert_bytes, group_size, out_u8, pdl)`
//      -> scatters ONLY unique active routed experts directly into a layer-shared
//      `[num_experts, expert_bytes]` scratch buffer at `out_u8[eid]` with zero CPU sync,
//      in-CTA deterministic deduplication, zero integer division, and SM120 PDL overlap.
//   5. `qf_csf_scatter_topk_experts_pair(...)`
//      -> single-launch fused scatter for BOTH `(w13_scale, w2_scale)` into shared
//      `[E, ...]` scratch buffers (1 launch, 100% CUDA-Graph safe, 0-ULP bit-exact).
//   6. `qf_csf_encode_nvfp4_16x4(scales_128x4_u8, num_experts, n_rows, k_sf_cols)`
//      -> fused 0-extra-VRAM GPU reorder+encode from CUTLASS/FlashInfer `128x4` swizzled
//      NVFP4 scales directly into MMA-tile-aligned `[E, N/16, K/64, 16, 4]` `G=64` CSF.
//   7. `qf_csf_decode_nvfp4_16x4_to_128x4(payload_u8, group_offsets_i32, num_experts,
//                                        n_rows, k_sf_cols, out, pdl)`
//      -> 0-ULP bit-exact GPU decoder from `16x4` CSF back to standard `128x4` swizzle
//      (for prefill / CUTLASS `M > 16` consumers).

#include "qf_csf_scales_sm120.cuh"

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <tuple>

namespace quasar {
namespace csf {
namespace {

constexpr int kWarpsPerCta = 4;
constexpr int kThreadsPerCta = kWarpsPerCta * 32;  // 128
constexpr int64_t kMaxGridCtas = 262144;

template <typename KernelFn, typename... Args>
inline void launch_pdl(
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
    cudaLaunchAttribute attr[1];
    if (use_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) {
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;
    v = min(v, __shfl_xor_sync(kFullMask, v, 16));
    v = min(v, __shfl_xor_sync(kFullMask, v, 8));
    v = min(v, __shfl_xor_sync(kFullMask, v, 4));
    v = min(v, __shfl_xor_sync(kFullMask, v, 2));
    v = min(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;
    v = max(v, __shfl_xor_sync(kFullMask, v, 16));
    v = max(v, __shfl_xor_sync(kFullMask, v, 8));
    v = max(v, __shfl_xor_sync(kFullMask, v, 4));
    v = max(v, __shfl_xor_sync(kFullMask, v, 2));
    v = max(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t warp_or_u32(uint32_t v) {
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;
    v |= __shfl_xor_sync(kFullMask, v, 16);
    v |= __shfl_xor_sync(kFullMask, v, 8);
    v |= __shfl_xor_sync(kFullMask, v, 4);
    v |= __shfl_xor_sync(kFullMask, v, 2);
    v |= __shfl_xor_sync(kFullMask, v, 1);
    return v;
}

__device__ __forceinline__ void eval_candidate_base(
        uint8_t cand,
        const uint8_t* __restrict__ s_vals,
        int len,
        int group_size,
        uint32_t raw_cost,
        uint32_t& best_key) {
    int c1 = 0;
    int c2 = 0;
    int c4 = 0;
    int c8 = 0;
    int c16 = 0;

    // Uniform aligned uint32_t broadcast reads from 64-byte warp SMEM (0 bank conflicts).
    const int full_words = len >> 2;
    const uint32_t* s_words = reinterpret_cast<const uint32_t*>(s_vals);
    for (int w = 0; w < full_words; ++w) {
        const uint32_t packed = s_words[w];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t x = static_cast<uint8_t>((packed >> (b << 3)) & 0xFFu);
            const uint32_t d = static_cast<uint8_t>(x - cand);
            c1 += (d == 0u);
            c2 += (d < 2u);
            c4 += (d < 4u);
            c8 += (d < 8u);
            c16 += (d < 16u);
        }
    }
    for (int j = (full_words << 2); j < len; ++j) {
        const uint32_t d = static_cast<uint8_t>(s_vals[j] - cand);
        c1 += (d == 0u);
        c2 += (d < 2u);
        c4 += (d < 4u);
        c8 += (d < 8u);
        c16 += (d < 16u);
    }

    auto consider = [&](uint8_t mode, int hits) {
        const int exc = len - hits;
        if (exc <= 31) {
            const uint32_t cost =
                static_cast<uint32_t>(2 + csf_mask_bytes(mode, group_size) + (exc << 1));
            // Strictly require cost < raw_cost so every non-RAW group is <= 64 B (<= 32 halfwords),
            // guaranteeing all headers, masks, and exceptions fit in 32 warp lanes (0 SMEM!).
            if (cost < raw_cost) {
                const uint32_t key =
                    (cost << 16) | (static_cast<uint32_t>(mode) << 8) | static_cast<uint32_t>(cand);
                if (key < best_key) {
                    best_key = key;
                }
            }
        }
    };

    consider(CSF_MODE_CONST, c1);
    consider(CSF_MODE_1BIT, c2);
    consider(CSF_MODE_2BIT, c4);
    consider(CSF_MODE_3BIT, c8);
    consider(CSF_MODE_4BIT, c16);
}

// ============================================================================
// Pass 1: Parallel Optimal Mode + Base Selection (1 warp per group, 256 B SMEM)
// ============================================================================
template <int kGroupSize, typename SizeT>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_analyze_groups_kernel(
        const uint8_t* __restrict__ scales_u8,
        int64_t total_elems,
        int64_t num_groups,
        SizeT* __restrict__ group_sizes,
        uint16_t* __restrict__ group_plans) {
    static_assert(kGroupSize == 32 || kGroupSize == 64, "group_size must be 32 or 64");
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;

    __shared__ alignas(16) uint8_t s_group[kWarpsPerCta][64];

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const uint64_t cache_policy = csf_l2_evict_first_policy();

    uint8_t* my_smem = s_group[warp_in_cta];

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t base_idx = g * kGroupSize;
        const int len = static_cast<int>(
            min(static_cast<int64_t>(kGroupSize), total_elems - base_idx));

        uint8_t v0 =
            (lane < len) ? csf_ld_nc_evict_u8(scales_u8 + base_idx + lane, cache_policy) : 0u;
        const uint8_t fallback0 =
            static_cast<uint8_t>(__shfl_sync(kFullMask, static_cast<uint32_t>(v0), 0));
        if (lane >= len) {
            v0 = fallback0;
        }
        uint8_t v1 = v0;
        if constexpr (kGroupSize == 64) {
            if (lane + 32 < len) {
                v1 = csf_ld_nc_evict_u8(scales_u8 + base_idx + lane + 32, cache_policy);
            }
        }

        uint32_t local_min = static_cast<uint32_t>(v0);
        uint32_t local_max = static_cast<uint32_t>(v0);
        if constexpr (kGroupSize == 64) {
            local_min = min(local_min, static_cast<uint32_t>(v1));
            local_max = max(local_max, static_cast<uint32_t>(v1));
        }
        const uint32_t gmin = warp_min_u32(local_min);
        const uint32_t gmax = warp_max_u32(local_max);
        const uint32_t span = gmax - gmin;

        // Default RAW fallback key (always even length, <= G + 2 bytes).
        const uint32_t raw_cost = static_cast<uint32_t>(2 + ((len + 1) & ~1));
        uint32_t best_key = (raw_cost << 16) | (static_cast<uint32_t>(CSF_MODE_RAW) << 8);

        if (span == 0u) {
            // Fast path #1: all elements identical -> MODE_CONST (2 bytes!).
            best_key = (2u << 16) | (static_cast<uint32_t>(CSF_MODE_CONST) << 8) | gmin;
        } else if (span == 1u) {
            // Fast path #2: MXFP4 UE8M0 common case ({gmin, gmin + 1}) -> zero SMEM loop!
            const uint32_t m0 = __ballot_sync(kFullMask, (lane < len) && (v0 == gmin));
            int cnt_min = __popc(m0);
            if constexpr (kGroupSize == 64) {
                const uint32_t m1 = __ballot_sync(kFullMask, (lane + 32 < len) && (v1 == gmin));
                cnt_min += __popc(m1);
            }
            const int cnt_max = len - cnt_min;
            // Check 1-bit delta (0 exceptions).
            const uint32_t cost_1b =
                static_cast<uint32_t>(2 + csf_mask_bytes(CSF_MODE_1BIT, kGroupSize));
            if (cost_1b < raw_cost) {
                const uint32_t key_1b =
                    (cost_1b << 16) | (static_cast<uint32_t>(CSF_MODE_1BIT) << 8) | gmin;
                if (key_1b < best_key) best_key = key_1b;
            }

            // Check CONST with majority element as base (beats 1BIT when <= 3 exceptions).
            const bool max_wins = (cnt_max > cnt_min);
            const int exc_const = max_wins ? cnt_min : cnt_max;
            const uint32_t base_const = max_wins ? gmax : gmin;
            if (exc_const <= 31) {
                const uint32_t cost_c = static_cast<uint32_t>(2 + (exc_const << 1));
                if (cost_c < raw_cost) {
                    const uint32_t key_c =
                        (cost_c << 16) | (static_cast<uint32_t>(CSF_MODE_CONST) << 8) | base_const;
                    if (key_c < best_key) best_key = key_c;
                }
            }
        } else {
            // General optimal search over all distinct elements in the group.
            if (lane < len) {
                my_smem[lane] = v0;
            }
            if constexpr (kGroupSize == 64) {
                if (lane + 32 < len) {
                    my_smem[lane + 32] = v1;
                }
            }
            __syncwarp(kFullMask);

            if (lane < len) {
                eval_candidate_base(v0, my_smem, len, kGroupSize, raw_cost, best_key);
            }
            if constexpr (kGroupSize == 64) {
                if (lane + 32 < len && v1 != v0) {
                    eval_candidate_base(v1, my_smem, len, kGroupSize, raw_cost, best_key);
                }
            }
            best_key = warp_min_u32(best_key);
        }

        if (lane == 0) {
            const uint32_t best_cost = best_key >> 16;
            const uint16_t best_plan = static_cast<uint16_t>(best_key & 0xFFFFu);
            group_sizes[g] = static_cast<SizeT>(best_cost);
            group_plans[g] = best_plan;
        }
    }
}

// ============================================================================
// Pass 2: Parallel Bit-Exact Group Emission (1 warp per group, 0 SMEM, 0 atomics)
// ============================================================================
__device__ __forceinline__ void store_u32_align2(uint8_t* dst, uint32_t word) {
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst);
    dst16[0] = static_cast<uint16_t>(word & 0xFFFFu);
    dst16[1] = static_cast<uint16_t>(word >> 16);
}

template <int kGroupSize>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_emit_groups_kernel(
        const uint8_t* __restrict__ scales_u8,
        int64_t total_elems,
        int64_t num_groups,
        const uint16_t* __restrict__ group_plans,
        const int32_t* __restrict__ group_offsets,
        uint8_t* __restrict__ payload_u8) {
    static_assert(kGroupSize == 32 || kGroupSize == 64, "group_size must be 32 or 64");
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const uint64_t cache_policy = csf_l2_evict_first_policy();

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t base_idx = g * kGroupSize;
        const int len = static_cast<int>(
            min(static_cast<int64_t>(kGroupSize), total_elems - base_idx));

        uint16_t plan = 0u;
        int32_t off = 0;
        if (lane == 0) {
            plan = __ldg(group_plans + g);
            off = __ldg(group_offsets + g);
        }
        plan = static_cast<uint16_t>(__shfl_sync(kFullMask, static_cast<uint32_t>(plan), 0));
        off = __shfl_sync(kFullMask, off, 0);

        const uint8_t base = static_cast<uint8_t>(plan & 0xFFu);
        const uint8_t mode = static_cast<uint8_t>((plan >> 8) & 0x07u);

        const uint8_t v0 =
            (lane < len) ? csf_ld_nc_evict_u8(scales_u8 + base_idx + lane, cache_policy) : 0u;
        uint8_t v1 = 0u;
        if constexpr (kGroupSize == 64) {
            if (lane + 32 < len) {
                v1 = csf_ld_nc_evict_u8(scales_u8 + base_idx + lane + 32, cache_policy);
            }
        }

        uint8_t* grp_out = payload_u8 + off;
        uint8_t* body_out = grp_out + 2;

        if (mode == CSF_MODE_RAW) {
            if (lane == 0) {
                *reinterpret_cast<uint16_t*>(grp_out) = csf_pack_header(0u, CSF_MODE_RAW, 0u);
                if (len & 1) {
                    body_out[len] = 0u;
                }
            }
            if (lane < len) {
                body_out[lane] = v0;
            }
            if constexpr (kGroupSize == 64) {
                if (lane + 32 < len) {
                    body_out[lane + 32] = v1;
                }
            }
            continue;
        }

        const uint32_t width = csf_mode_width(mode);
        const uint32_t d0 = static_cast<uint8_t>(v0 - base);
        const bool is_exc0 = (lane < len) && (d0 >= width);
        const uint32_t code0 = (lane < len && !is_exc0) ? d0 : 0u;

        bool is_exc1 = false;
        uint32_t code1 = 0u;
        if constexpr (kGroupSize == 64) {
            const uint32_t d1 = static_cast<uint8_t>(v1 - base);
            is_exc1 = (lane + 32 < len) && (d1 >= width);
            code1 = (lane + 32 < len && !is_exc1) ? d1 : 0u;
        }

        // Compact exceptions in ascending `pos` order via warp ballot + popc (0 SMEM, 0 atomics).
        const uint32_t exc_mask0 = __ballot_sync(kFullMask, is_exc0);
        const int exc_count0 = __popc(exc_mask0);
        uint32_t exc_mask1 = 0u;
        int exc_count = exc_count0;
        if constexpr (kGroupSize == 64) {
            exc_mask1 = __ballot_sync(kFullMask, is_exc1);
            exc_count += __popc(exc_mask1);
        }

        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(grp_out) =
                csf_pack_header(base, mode, static_cast<uint8_t>(exc_count));
        }

        // Emit packed delta mask in warp registers.
        if (mode == CSF_MODE_1BIT) {
            const uint32_t w0 = __ballot_sync(kFullMask, (code0 & 1u) != 0u);
            if (lane == 0) {
                store_u32_align2(body_out, w0);
            }
            if constexpr (kGroupSize == 64) {
                const uint32_t w1 = __ballot_sync(kFullMask, (code1 & 1u) != 0u);
                if (lane == 1) {
                    store_u32_align2(body_out + 4, w1);
                }
            }
        } else if (mode == CSF_MODE_2BIT) {
            uint32_t w0 = (code0 & 3u) << ((lane & 15) << 1);
            w0 |= __shfl_xor_sync(kFullMask, w0, 1);
            w0 |= __shfl_xor_sync(kFullMask, w0, 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 4);
            w0 |= __shfl_xor_sync(kFullMask, w0, 8);
            if ((lane & 15) == 0) {
                store_u32_align2(body_out + ((lane >> 4) << 2), w0);
            }
            if constexpr (kGroupSize == 64) {
                uint32_t w1 = (code1 & 3u) << ((lane & 15) << 1);
                w1 |= __shfl_xor_sync(kFullMask, w1, 1);
                w1 |= __shfl_xor_sync(kFullMask, w1, 2);
                w1 |= __shfl_xor_sync(kFullMask, w1, 4);
                w1 |= __shfl_xor_sync(kFullMask, w1, 8);
                if ((lane & 15) == 0) {
                    store_u32_align2(body_out + 8 + ((lane >> 4) << 2), w1);
                }
            }
        } else if (mode == CSF_MODE_3BIT) {
            // Continuous 96-bit stream per 32 elements (3 x uint32_t).
            const int bstart = lane * 3;
            const int wlo = bstart >> 5;
            const int sh = bstart & 31;
            const uint32_t c0 = code0 & 7u;
            uint32_t t0 = (wlo == 0) ? (c0 << sh) : 0u;
            uint32_t t1 = (wlo == 1) ? (c0 << sh) : 0u;
            uint32_t t2 = (wlo == 2) ? (c0 << sh) : 0u;
            if (sh > 29) {
                const uint32_t spill = c0 >> (32 - sh);
                if (wlo == 0) t1 |= spill;
                else if (wlo == 1) t2 |= spill;
            }
            t0 = warp_or_u32(t0);
            t1 = warp_or_u32(t1);
            t2 = warp_or_u32(t2);
            if (lane == 0) store_u32_align2(body_out + 0, t0);
            if (lane == 1) store_u32_align2(body_out + 4, t1);
            if (lane == 2) store_u32_align2(body_out + 8, t2);

            if constexpr (kGroupSize == 64) {
                const uint32_t c1 = code1 & 7u;
                uint32_t u0 = (wlo == 0) ? (c1 << sh) : 0u;
                uint32_t u1 = (wlo == 1) ? (c1 << sh) : 0u;
                uint32_t u2 = (wlo == 2) ? (c1 << sh) : 0u;
                if (sh > 29) {
                    const uint32_t spill = c1 >> (32 - sh);
                    if (wlo == 0) u1 |= spill;
                    else if (wlo == 1) u2 |= spill;
                }
                u0 = warp_or_u32(u0);
                u1 = warp_or_u32(u1);
                u2 = warp_or_u32(u2);
                if (lane == 3) store_u32_align2(body_out + 12, u0);
                if (lane == 4) store_u32_align2(body_out + 16, u1);
                if (lane == 5) store_u32_align2(body_out + 20, u2);
            }
        } else if (mode == CSF_MODE_4BIT) {
            uint32_t w0 = (code0 & 15u) << ((lane & 7) << 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 1);
            w0 |= __shfl_xor_sync(kFullMask, w0, 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 4);
            if ((lane & 7) == 0) {
                store_u32_align2(body_out + ((lane >> 3) << 2), w0);
            }
            if constexpr (kGroupSize == 64) {
                uint32_t w1 = (code1 & 15u) << ((lane & 7) << 2);
                w1 |= __shfl_xor_sync(kFullMask, w1, 1);
                w1 |= __shfl_xor_sync(kFullMask, w1, 2);
                w1 |= __shfl_xor_sync(kFullMask, w1, 4);
                if ((lane & 7) == 0) {
                    store_u32_align2(body_out + 16 + ((lane >> 3) << 2), w1);
                }
            }
        }

        // Emit sorted (pos, val) exception records.
        if (exc_count > 0) {
            uint16_t* exc_out = reinterpret_cast<uint16_t*>(
                body_out + csf_mask_bytes(mode, kGroupSize));
            const uint32_t lower_mask = (1u << lane) - 1u;
            if (is_exc0) {
                const int idx0 = __popc(exc_mask0 & lower_mask);
                exc_out[idx0] =
                    static_cast<uint16_t>(lane) | (static_cast<uint16_t>(v0) << 8);
            }
            if constexpr (kGroupSize == 64) {
                if (is_exc1) {
                    const int idx1 = exc_count0 + __popc(exc_mask1 & lower_mask);
                    exc_out[idx1] =
                        static_cast<uint16_t>(lane + 32) | (static_cast<uint16_t>(v1) << 8);
                }
            }
        }
    }
}

// ============================================================================
// Full Parallel Bit-Exact Decoder (1 warp per group, 0 SMEM, coalesced u32 store)
// ============================================================================
template <int kGroupSize>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_decode_groups_kernel(
        const uint8_t* __restrict__ payload_u8,
        const int32_t* __restrict__ group_offsets,
        int64_t total_elems,
        int64_t num_groups,
        uint8_t* __restrict__ out_u8,
        bool pdl) {
    static_assert(kGroupSize == 32 || kGroupSize == 64, "group_size must be 32 or 64");
    csf_pdl_wait(pdl);

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;

    const CsfScaleReader reader = CsfScaleReader::make(payload_u8, group_offsets);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t base_idx = g * kGroupSize;
        const int len = static_cast<int>(
            min(static_cast<int64_t>(kGroupSize), total_elems - base_idx));

        uint8_t v0 = 0u;
        uint8_t v1 = 0u;
        reader.decode_group_warp<kGroupSize>(g, v0, v1);

        if (len == kGroupSize &&
            ((reinterpret_cast<uintptr_t>(out_u8 + base_idx) & 3u) == 0u)) {
            const uint32_t packed = CsfScaleReader::pack_warp_u32<kGroupSize>(v0, v1, lane);
            if (lane < (kGroupSize >> 2)) {
                reinterpret_cast<uint32_t*>(out_u8 + base_idx)[lane] = packed;
            }
        } else {
            if (lane < len) {
                out_u8[base_idx + lane] = v0;
            }
            if constexpr (kGroupSize == 64) {
                if (lane + 32 < len) {
                    out_u8[base_idx + lane + 32] = v1;
                }
            }
        }
    }

    csf_pdl_trigger(pdl);
}

// ============================================================================
// Active-Expert Subset Decoder (Aligned Fast Path: expert_bytes % G == 0)
//   Streams compressed payload with L2::evict_first and writes ONLY active
//   experts into an L2-resident scratch buffer (default L2 write-allocate).
// ============================================================================
template <int kGroupSize>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_decode_experts_subset_aligned_kernel(
        const uint8_t* __restrict__ payload_u8,
        const int32_t* __restrict__ group_offsets,
        const int32_t* __restrict__ expert_ids,
        int64_t num_active,
        int64_t num_experts,
        int64_t groups_per_expert,
        uint8_t* __restrict__ out_u8,
        bool pdl) {
    static_assert(kGroupSize == 32 || kGroupSize == 64, "group_size must be 32 or 64");
    csf_pdl_wait(pdl);

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const int64_t total_work = num_active * groups_per_expert;

    const CsfScaleReader reader = CsfScaleReader::make(payload_u8, group_offsets);

    for (int64_t w = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         w < total_work;
         w += total_warps) {
        const int64_t active_idx = w / groups_per_expert;
        const int64_t local_g = w - active_idx * groups_per_expert;
        const int32_t eid = __ldg(expert_ids + active_idx);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(out_u8 + w * kGroupSize);

        if (eid < 0 || static_cast<int64_t>(eid) >= num_experts) {
            if (lane < (kGroupSize >> 2)) {
                dst32[lane] = 0u;
            }
            continue;
        }

        const int64_t src_group = static_cast<int64_t>(eid) * groups_per_expert + local_g;
        const uint32_t packed = reader.decode_group_warp_u32<kGroupSize>(src_group);
        if (lane < (kGroupSize >> 2)) {
            dst32[lane] = packed;
        }
    }

    csf_pdl_trigger(pdl);
}

// ============================================================================
// Active-Expert Subset Decoder (General Path: arbitrary expert_bytes)
// ============================================================================
template <int kGroupSize>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_decode_experts_subset_general_kernel(
        const uint8_t* __restrict__ payload_u8,
        const int32_t* __restrict__ group_offsets,
        const int32_t* __restrict__ expert_ids,
        int64_t num_active,
        int64_t num_experts,
        int64_t expert_bytes,
        int64_t max_groups_per_expert,
        uint8_t* __restrict__ out_u8,
        bool pdl) {
    static_assert(kGroupSize == 32 || kGroupSize == 64, "group_size must be 32 or 64");
    csf_pdl_wait(pdl);

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const int64_t total_work = num_active * max_groups_per_expert;

    const CsfScaleReader reader = CsfScaleReader::make(payload_u8, group_offsets);

    for (int64_t w = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         w < total_work;
         w += total_warps) {
        const int64_t active_idx = w / max_groups_per_expert;
        const int64_t local_g = w - active_idx * max_groups_per_expert;
        const int32_t eid = __ldg(expert_ids + active_idx);
        uint8_t* dst_expert = out_u8 + active_idx * expert_bytes;

        if (eid < 0 || static_cast<int64_t>(eid) >= num_experts) {
            const int64_t b0 = local_g * kGroupSize + lane;
            if (b0 < expert_bytes) dst_expert[b0] = 0u;
            if constexpr (kGroupSize == 64) {
                if (b0 + 32 < expert_bytes) dst_expert[b0 + 32] = 0u;
            }
            continue;
        }

        const int64_t exp_start = static_cast<int64_t>(eid) * expert_bytes;
        const int64_t exp_end = exp_start + expert_bytes;
        const int64_t first_g = exp_start / kGroupSize;
        const int64_t last_g = (exp_end - 1) / kGroupSize;
        const int64_t src_g = first_g + local_g;
        if (src_g > last_g) {
            continue;
        }

        uint8_t v0 = 0u;
        uint8_t v1 = 0u;
        reader.decode_group_warp<kGroupSize>(src_g, v0, v1);

        const int64_t pos0 = src_g * kGroupSize + lane;
        if (pos0 >= exp_start && pos0 < exp_end) {
            dst_expert[pos0 - exp_start] = v0;
        }
        if constexpr (kGroupSize == 64) {
            const int64_t pos1 = pos0 + 32;
            if (pos1 >= exp_start && pos1 < exp_end) {
                dst_expert[pos1 - exp_start] = v1;
            }
        }
    }

    csf_pdl_trigger(pdl);
}

// ============================================================================
// Top-K Direct-Scatter Active-Expert Decoder (Fused Single-Launch w13 + w2 Pair)
//   - Consumes GPU `topk_ids[num_slots]` directly (ZERO host sync, 100% CUDA-Graph safe).
//   - Exact in-CTA zero-atomic deduplication: if `eid` already appeared at any
//     earlier slot `j < slot`, the CTA exits immediately (~25 ns, 0 duplicate DRAM reads).
//   - Scatters decoded scales directly into `out[eid * expert_bytes]` in a single
//     layer-shared `[E, ...]` scratch buffer so all existing MoE kernels (`qf_moe`,
//     `qf_moe_tc`, `qf_moe_nvfp4_transposed`, `ZenMoE`, `mxfp4_moe`, FlashInfer CUTLASS)
//     work unchanged with 0-ULP bit-exact accuracy and zero per-layer scale storage!
//   - Aligned fast path (`expert_bytes % G == 0`): zero 64-bit integer divisions,
//     coalesced 32-bit stores with normal L2 write-allocate (L2-warm for consumer MoE!).
// ============================================================================
template <int kGroupSize>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_scatter_topk_pair_aligned_kernel(
        const uint8_t* __restrict__ w13_payload,
        const int32_t* __restrict__ w13_offsets,
        int64_t w13_gpe,
        const uint8_t* __restrict__ w2_payload,
        const int32_t* __restrict__ w2_offsets,
        int64_t w2_gpe,
        const int32_t* __restrict__ topk_ids,
        int64_t num_experts,
        uint8_t* __restrict__ w13_out,
        uint8_t* __restrict__ w2_out,
        bool pdl) {
    static_assert(kGroupSize == 32 || kGroupSize == 64, "group_size must be 32 or 64");
    csf_pdl_wait(pdl);

    const int32_t slot = static_cast<int32_t>(blockIdx.y);
    const int32_t eid = __ldg(topk_ids + slot);
    if (eid < 0 || static_cast<int64_t>(eid) >= num_experts) {
        csf_pdl_trigger(pdl);
        return;
    }

    if (slot > 0) {
        __shared__ int32_t s_dup;
        if (threadIdx.x == 0) {
            s_dup = 0;
        }
        __syncthreads();
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < slot; j += kThreadsPerCta) {
            if (__ldg(topk_ids + j) == eid) {
                s_dup = 1;
                break;
            }
        }
        __syncthreads();
        if (s_dup != 0) {
            csf_pdl_trigger(pdl);
            return;
        }
    }

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t warps_per_slot = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const int64_t start_w = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
    const int64_t total_gpe = w13_gpe + w2_gpe;

    const CsfScaleReader r13 = CsfScaleReader::make(w13_payload, w13_offsets);
    const CsfScaleReader r2 = CsfScaleReader::make(w2_payload, w2_offsets);
    const int64_t w13_src_base = static_cast<int64_t>(eid) * w13_gpe;
    const int64_t w2_src_base = static_cast<int64_t>(eid) * w2_gpe;
    uint8_t* const w13_dst_base =
        (w13_gpe > 0) ? (w13_out + static_cast<int64_t>(eid) * (w13_gpe * kGroupSize)) : nullptr;
    uint8_t* const w2_dst_base =
        (w2_gpe > 0) ? (w2_out + static_cast<int64_t>(eid) * (w2_gpe * kGroupSize)) : nullptr;

    for (int64_t g = start_w; g < total_gpe; g += warps_per_slot) {
        if (g < w13_gpe) {
            const uint32_t packed = r13.decode_group_warp_u32<kGroupSize>(w13_src_base + g);
            if (lane < (kGroupSize >> 2)) {
                reinterpret_cast<uint32_t*>(w13_dst_base + g * kGroupSize)[lane] = packed;
            }
        } else {
            const int64_t g2 = g - w13_gpe;
            const uint32_t packed = r2.decode_group_warp_u32<kGroupSize>(w2_src_base + g2);
            if (lane < (kGroupSize >> 2)) {
                reinterpret_cast<uint32_t*>(w2_dst_base + g2 * kGroupSize)[lane] = packed;
            }
        }
    }

    csf_pdl_trigger(pdl);
}

template <int kGroupSize>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_scatter_topk_pair_general_kernel(
        const uint8_t* __restrict__ w13_payload,
        const int32_t* __restrict__ w13_offsets,
        int64_t w13_expert_bytes,
        int64_t w13_max_gpe,
        const uint8_t* __restrict__ w2_payload,
        const int32_t* __restrict__ w2_offsets,
        int64_t w2_expert_bytes,
        int64_t w2_max_gpe,
        const int32_t* __restrict__ topk_ids,
        int64_t num_experts,
        uint8_t* __restrict__ w13_out,
        uint8_t* __restrict__ w2_out,
        bool pdl) {
    static_assert(kGroupSize == 32 || kGroupSize == 64, "group_size must be 32 or 64");
    csf_pdl_wait(pdl);

    const int32_t slot = static_cast<int32_t>(blockIdx.y);
    const int32_t eid = __ldg(topk_ids + slot);
    if (eid < 0 || static_cast<int64_t>(eid) >= num_experts) {
        csf_pdl_trigger(pdl);
        return;
    }

    if (slot > 0) {
        __shared__ int32_t s_dup;
        if (threadIdx.x == 0) {
            s_dup = 0;
        }
        __syncthreads();
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < slot; j += kThreadsPerCta) {
            if (__ldg(topk_ids + j) == eid) {
                s_dup = 1;
                break;
            }
        }
        __syncthreads();
        if (s_dup != 0) {
            csf_pdl_trigger(pdl);
            return;
        }
    }

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t warps_per_slot = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const int64_t start_w = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
    const int64_t total_gpe = w13_max_gpe + w2_max_gpe;

    const CsfScaleReader r13 = CsfScaleReader::make(w13_payload, w13_offsets);
    const CsfScaleReader r2 = CsfScaleReader::make(w2_payload, w2_offsets);

    for (int64_t g = start_w; g < total_gpe; g += warps_per_slot) {
        if (g < w13_max_gpe) {
            const int64_t exp_start = static_cast<int64_t>(eid) * w13_expert_bytes;
            const int64_t exp_end = exp_start + w13_expert_bytes;
            const int64_t first_g = exp_start / kGroupSize;
            const int64_t last_g = (exp_end - 1) / kGroupSize;
            const int64_t src_g = first_g + g;
            if (src_g > last_g) continue;
            uint8_t v0 = 0u, v1 = 0u;
            r13.decode_group_warp<kGroupSize>(src_g, v0, v1);
            uint8_t* dst = w13_out + exp_start;
            const int64_t pos0 = src_g * kGroupSize + lane;
            if (pos0 >= exp_start && pos0 < exp_end) dst[pos0 - exp_start] = v0;
            if constexpr (kGroupSize == 64) {
                const int64_t pos1 = pos0 + 32;
                if (pos1 >= exp_start && pos1 < exp_end) dst[pos1 - exp_start] = v1;
            }
        } else {
            const int64_t local_g = g - w13_max_gpe;
            const int64_t exp_start = static_cast<int64_t>(eid) * w2_expert_bytes;
            const int64_t exp_end = exp_start + w2_expert_bytes;
            const int64_t first_g = exp_start / kGroupSize;
            const int64_t last_g = (exp_end - 1) / kGroupSize;
            const int64_t src_g = first_g + local_g;
            if (src_g > last_g) continue;
            uint8_t v0 = 0u, v1 = 0u;
            r2.decode_group_warp<kGroupSize>(src_g, v0, v1);
            uint8_t* dst = w2_out + exp_start;
            const int64_t pos0 = src_g * kGroupSize + lane;
            if (pos0 >= exp_start && pos0 < exp_end) dst[pos0 - exp_start] = v0;
            if constexpr (kGroupSize == 64) {
                const int64_t pos1 = pos0 + 32;
                if (pos1 >= exp_start && pos1 < exp_end) dst[pos1 - exp_start] = v1;
            }
        }
    }

    csf_pdl_trigger(pdl);
}

inline dim3 compute_scatter_grid(int64_t groups_per_slot, int64_t num_slots) {
    // Target ~1504 CTAs (~8 CTAs/SM on 188-SM RTX PRO 6000) across active slots while
    // capping CTAs/slot to the actual warp count needed for `groups_per_slot`.
    const int64_t max_ctas_for_work =
        std::max<int64_t>(1, (groups_per_slot + kWarpsPerCta - 1) / kWarpsPerCta);
    const int64_t target_per_slot = std::max<int64_t>(1, (1504 + num_slots - 1) / num_slots);
    const int64_t ctas_x = std::min(max_ctas_for_work, std::min<int64_t>(target_per_slot, 512));
    return dim3(static_cast<unsigned int>(ctas_x), static_cast<unsigned int>(num_slots));
}

inline dim3 compute_grid(int64_t num_work_groups) {
    const int64_t ctas = (num_work_groups + kWarpsPerCta - 1) / kWarpsPerCta;
    const int64_t clamped = std::min(std::max<int64_t>(ctas, 1), kMaxGridCtas);
    return dim3(static_cast<unsigned int>(clamped));
}

template <int kGroupSize>
std::tuple<at::Tensor, at::Tensor, at::Tensor> encode_impl(
        const at::Tensor& scales_contig,
        int64_t num_rows,
        int64_t num_cols) {
    const int64_t total_elems = scales_contig.numel();
    const int64_t num_groups =
        (total_elems == 0) ? 0 : (total_elems + kGroupSize - 1) / kGroupSize;

    auto opts_u8 = scales_contig.options().dtype(at::kByte);
    auto opts_i32 = scales_contig.options().dtype(at::kInt);
    auto opts_u16 = scales_contig.options().dtype(at::kShort);

    at::Tensor meta_cpu = at::empty({kCsfMetaFields}, at::TensorOptions().dtype(at::kLong));
    int64_t* meta = meta_cpu.data_ptr<int64_t>();
    meta[0] = kCsfFormatVersion;
    meta[1] = kGroupSize;
    meta[2] = total_elems;
    meta[3] = num_groups;
    meta[6] = num_rows;
    meta[7] = num_cols;

    if (total_elems == 0) {
        at::Tensor payload_u8 = at::empty({0}, opts_u8);
        at::Tensor group_offsets_i32 = at::zeros({1}, opts_i32);
        meta[4] = 0;
        meta[5] = 4;
        return std::make_tuple(payload_u8, group_offsets_i32, meta_cpu);
    }

    c10::cuda::CUDAGuard const guard(scales_contig.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const uint8_t* src_ptr = scales_contig.data_ptr<uint8_t>();
    at::Tensor group_plans = at::empty({num_groups}, opts_u16);
    at::Tensor group_offsets_i32 = at::empty({num_groups + 1}, opts_i32);

    const dim3 grid = compute_grid(num_groups);
    const dim3 block(kThreadsPerCta);

    // Worst-case compressed size: num_groups * (G + 2). If that could exceed INT32_MAX,
    // scan in int64 first to catch overflow cleanly before casting to int32 offsets.
    const int64_t max_possible_bytes = num_groups * (kGroupSize + 2);
    int64_t total_payload_bytes = 0;

    if (max_possible_bytes <= static_cast<int64_t>(INT32_MAX)) {
        at::Tensor group_sizes = at::empty({num_groups + 1}, opts_i32);
        C10_CUDA_CHECK(cudaMemsetAsync(
            group_sizes.data_ptr<int32_t>() + num_groups, 0, sizeof(int32_t), stream));

        csf_analyze_groups_kernel<kGroupSize, int32_t><<<grid, block, 0, stream>>>(
            src_ptr,
            total_elems,
            num_groups,
            group_sizes.data_ptr<int32_t>(),
            reinterpret_cast<uint16_t*>(group_plans.data_ptr<int16_t>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        size_t temp_bytes = 0;
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr,
            temp_bytes,
            group_sizes.data_ptr<int32_t>(),
            group_offsets_i32.data_ptr<int32_t>(),
            static_cast<int>(num_groups + 1),
            stream));
        at::Tensor temp = at::empty({static_cast<int64_t>(temp_bytes)}, opts_u8);
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            temp.data_ptr(),
            temp_bytes,
            group_sizes.data_ptr<int32_t>(),
            group_offsets_i32.data_ptr<int32_t>(),
            static_cast<int>(num_groups + 1),
            stream));

        int32_t total_i32 = 0;
        C10_CUDA_CHECK(cudaMemcpyAsync(
            &total_i32,
            group_offsets_i32.data_ptr<int32_t>() + num_groups,
            sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        total_payload_bytes = static_cast<int64_t>(total_i32);
    } else {
        auto opts_i64 = scales_contig.options().dtype(at::kLong);
        at::Tensor group_sizes64 = at::empty({num_groups + 1}, opts_i64);
        at::Tensor offsets64 = at::empty({num_groups + 1}, opts_i64);
        C10_CUDA_CHECK(cudaMemsetAsync(
            group_sizes64.data_ptr<int64_t>() + num_groups, 0, sizeof(int64_t), stream));

        csf_analyze_groups_kernel<kGroupSize, int64_t><<<grid, block, 0, stream>>>(
            src_ptr,
            total_elems,
            num_groups,
            group_sizes64.data_ptr<int64_t>(),
            reinterpret_cast<uint16_t*>(group_plans.data_ptr<int16_t>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        size_t temp_bytes = 0;
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr,
            temp_bytes,
            group_sizes64.data_ptr<int64_t>(),
            offsets64.data_ptr<int64_t>(),
            static_cast<int64_t>(num_groups + 1),
            stream));
        at::Tensor temp = at::empty({static_cast<int64_t>(temp_bytes)}, opts_u8);
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            temp.data_ptr(),
            temp_bytes,
            group_sizes64.data_ptr<int64_t>(),
            offsets64.data_ptr<int64_t>(),
            static_cast<int64_t>(num_groups + 1),
            stream));

        C10_CUDA_CHECK(cudaMemcpyAsync(
            &total_payload_bytes,
            offsets64.data_ptr<int64_t>() + num_groups,
            sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CHECK(
            total_payload_bytes <= static_cast<int64_t>(INT32_MAX),
            "qf_csf_encode_scales: compressed payload (", total_payload_bytes,
            " bytes) exceeds int32 group_offsets capacity (2 GiB); shard across layers/experts");
        group_offsets_i32.copy_(offsets64.to(at::kInt));
    }

    at::Tensor payload_u8 = at::empty({total_payload_bytes}, opts_u8);

    csf_emit_groups_kernel<kGroupSize><<<grid, block, 0, stream>>>(
        src_ptr,
        total_elems,
        num_groups,
        reinterpret_cast<const uint16_t*>(group_plans.data_ptr<int16_t>()),
        group_offsets_i32.data_ptr<int32_t>(),
        payload_u8.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    meta[4] = total_payload_bytes;
    meta[5] = (num_groups + 1) * static_cast<int64_t>(sizeof(int32_t));
    return std::make_tuple(payload_u8, group_offsets_i32, meta_cpu);
}

// ============================================================================
// 16x4 MMA-Tile-Aligned NVFP4 G=64 Codec (Fused 128x4 <-> 16x4, 0 Extra VRAM)
//   Each G=64 group `g = ((eid * (N/16) + n16) * (K/64) + ks)` stores the exact
//   16 rows x 4 K-scales = 64 bytes consumed by one `nvfp4_mma_m16n8k64` warp.
// ============================================================================
template <typename SizeT>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_analyze_nvfp4_16x4_kernel(
        const uint8_t* __restrict__ scales_128x4_u8,
        int32_t n16_total,
        int32_t kq,
        int64_t expert_bytes,
        int64_t num_groups,
        SizeT* __restrict__ group_sizes,
        uint16_t* __restrict__ group_plans) {
    constexpr int kGroupSize = 64;
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;
    constexpr uint32_t kRawCost = 2u + kGroupSize;  // 66

    __shared__ alignas(16) uint8_t s_group[kWarpsPerCta][64];

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const uint64_t cache_policy = csf_l2_evict_first_policy();

    uint8_t* my_smem = s_group[warp_in_cta];

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t tmp = g / kq;
        const int32_t ks = static_cast<int32_t>(g - tmp * kq);
        const int64_t eid = tmp / n16_total;
        const int32_t n16 = static_cast<int32_t>(tmp - eid * n16_total);

        const int32_t r0 = n16 * 16 + (lane >> 2);
        const int64_t off0 =
            eid * expert_bytes +
            CsfScaleReader::nvfp4_128x4_byte_offset(r0, ks, lane & 3, kq);
        // r1 = r0 + 8 shares (r >> 7) and ((r >> 5) & 3), so (r1 & 31) = (r0 & 31) + 8 -> +128 B.
        const uint8_t v0 = csf_ld_nc_evict_u8(scales_128x4_u8 + off0, cache_policy);
        const uint8_t v1 = csf_ld_nc_evict_u8(scales_128x4_u8 + off0 + 128, cache_policy);

        const uint32_t local_min = min(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1));
        const uint32_t local_max = max(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1));
        const uint32_t gmin = warp_min_u32(local_min);
        const uint32_t gmax = warp_max_u32(local_max);
        const uint32_t span = gmax - gmin;

        uint32_t best_key = (kRawCost << 16) | (static_cast<uint32_t>(CSF_MODE_RAW) << 8);

        if (span == 0u) {
            best_key = (2u << 16) | (static_cast<uint32_t>(CSF_MODE_CONST) << 8) | gmin;
        } else if (span == 1u) {
            const int cnt_min =
                __popc(__ballot_sync(kFullMask, v0 == gmin)) +
                __popc(__ballot_sync(kFullMask, v1 == gmin));
            const int cnt_max = kGroupSize - cnt_min;
            const uint32_t cost_1b =
                static_cast<uint32_t>(2 + csf_mask_bytes(CSF_MODE_1BIT, kGroupSize));
            const uint32_t key_1b =
                (cost_1b << 16) | (static_cast<uint32_t>(CSF_MODE_1BIT) << 8) | gmin;
            if (key_1b < best_key) best_key = key_1b;

            const bool max_wins = (cnt_max > cnt_min);
            const int exc_const = max_wins ? cnt_min : cnt_max;
            const uint32_t base_const = max_wins ? gmax : gmin;
            if (exc_const <= 31) {
                const uint32_t cost_c = static_cast<uint32_t>(2 + (exc_const << 1));
                if (cost_c < kRawCost) {
                    const uint32_t key_c =
                        (cost_c << 16) | (static_cast<uint32_t>(CSF_MODE_CONST) << 8) | base_const;
                    if (key_c < best_key) best_key = key_c;
                }
            }
        } else {
            my_smem[lane] = v0;
            my_smem[lane + 32] = v1;
            __syncwarp(kFullMask);

            eval_candidate_base(v0, my_smem, kGroupSize, kGroupSize, kRawCost, best_key);
            if (v1 != v0) {
                eval_candidate_base(v1, my_smem, kGroupSize, kGroupSize, kRawCost, best_key);
            }
            best_key = warp_min_u32(best_key);
        }

        if (lane == 0) {
            group_sizes[g] = static_cast<SizeT>(best_key >> 16);
            group_plans[g] = static_cast<uint16_t>(best_key & 0xFFFFu);
        }
    }
}

__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_emit_nvfp4_16x4_kernel(
        const uint8_t* __restrict__ scales_128x4_u8,
        int32_t n16_total,
        int32_t kq,
        int64_t expert_bytes,
        int64_t num_groups,
        const uint16_t* __restrict__ group_plans,
        const int32_t* __restrict__ group_offsets,
        uint8_t* __restrict__ payload_u8) {
    constexpr int kGroupSize = 64;
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const uint64_t cache_policy = csf_l2_evict_first_policy();

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t tmp = g / kq;
        const int32_t ks = static_cast<int32_t>(g - tmp * kq);
        const int64_t eid = tmp / n16_total;
        const int32_t n16 = static_cast<int32_t>(tmp - eid * n16_total);

        uint16_t plan = 0u;
        int32_t off = 0;
        if (lane == 0) {
            plan = __ldg(group_plans + g);
            off = __ldg(group_offsets + g);
        }
        plan = static_cast<uint16_t>(__shfl_sync(kFullMask, static_cast<uint32_t>(plan), 0));
        off = __shfl_sync(kFullMask, off, 0);

        const uint8_t base = static_cast<uint8_t>(plan & 0xFFu);
        const uint8_t mode = static_cast<uint8_t>((plan >> 8) & 0x07u);

        const int32_t r0 = n16 * 16 + (lane >> 2);
        const int64_t off0 =
            eid * expert_bytes +
            CsfScaleReader::nvfp4_128x4_byte_offset(r0, ks, lane & 3, kq);
        const uint8_t v0 = csf_ld_nc_evict_u8(scales_128x4_u8 + off0, cache_policy);
        const uint8_t v1 = csf_ld_nc_evict_u8(scales_128x4_u8 + off0 + 128, cache_policy);

        uint8_t* grp_out = payload_u8 + off;
        uint8_t* body_out = grp_out + 2;

        if (mode == CSF_MODE_RAW) {
            if (lane == 0) {
                *reinterpret_cast<uint16_t*>(grp_out) = csf_pack_header(0u, CSF_MODE_RAW, 0u);
            }
            body_out[lane] = v0;
            body_out[lane + 32] = v1;
            continue;
        }

        const uint32_t width = csf_mode_width(mode);
        const uint32_t d0 = static_cast<uint8_t>(v0 - base);
        const bool is_exc0 = (d0 >= width);
        const uint32_t code0 = is_exc0 ? 0u : d0;

        const uint32_t d1 = static_cast<uint8_t>(v1 - base);
        const bool is_exc1 = (d1 >= width);
        const uint32_t code1 = is_exc1 ? 0u : d1;

        const uint32_t exc_mask0 = __ballot_sync(kFullMask, is_exc0);
        const uint32_t exc_mask1 = __ballot_sync(kFullMask, is_exc1);
        const int exc_count0 = __popc(exc_mask0);
        const int exc_count = exc_count0 + __popc(exc_mask1);

        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(grp_out) =
                csf_pack_header(base, mode, static_cast<uint8_t>(exc_count));
        }

        if (mode == CSF_MODE_1BIT) {
            const uint32_t w0 = __ballot_sync(kFullMask, (code0 & 1u) != 0u);
            const uint32_t w1 = __ballot_sync(kFullMask, (code1 & 1u) != 0u);
            if (lane == 0) store_u32_align2(body_out, w0);
            if (lane == 1) store_u32_align2(body_out + 4, w1);
        } else if (mode == CSF_MODE_2BIT) {
            uint32_t w0 = (code0 & 3u) << ((lane & 15) << 1);
            w0 |= __shfl_xor_sync(kFullMask, w0, 1);
            w0 |= __shfl_xor_sync(kFullMask, w0, 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 4);
            w0 |= __shfl_xor_sync(kFullMask, w0, 8);
            if ((lane & 15) == 0) store_u32_align2(body_out + ((lane >> 4) << 2), w0);

            uint32_t w1 = (code1 & 3u) << ((lane & 15) << 1);
            w1 |= __shfl_xor_sync(kFullMask, w1, 1);
            w1 |= __shfl_xor_sync(kFullMask, w1, 2);
            w1 |= __shfl_xor_sync(kFullMask, w1, 4);
            w1 |= __shfl_xor_sync(kFullMask, w1, 8);
            if ((lane & 15) == 0) store_u32_align2(body_out + 8 + ((lane >> 4) << 2), w1);
        } else if (mode == CSF_MODE_3BIT) {
            const int bstart = lane * 3;
            const int wlo = bstart >> 5;
            const int sh = bstart & 31;

            const uint32_t c0 = code0 & 7u;
            uint32_t t0 = (wlo == 0) ? (c0 << sh) : 0u;
            uint32_t t1 = (wlo == 1) ? (c0 << sh) : 0u;
            uint32_t t2 = (wlo == 2) ? (c0 << sh) : 0u;
            if (sh > 29) {
                const uint32_t spill = c0 >> (32 - sh);
                if (wlo == 0) t1 |= spill;
                else if (wlo == 1) t2 |= spill;
            }
            t0 = warp_or_u32(t0);
            t1 = warp_or_u32(t1);
            t2 = warp_or_u32(t2);
            if (lane == 0) store_u32_align2(body_out + 0, t0);
            if (lane == 1) store_u32_align2(body_out + 4, t1);
            if (lane == 2) store_u32_align2(body_out + 8, t2);

            const uint32_t c1 = code1 & 7u;
            uint32_t u0 = (wlo == 0) ? (c1 << sh) : 0u;
            uint32_t u1 = (wlo == 1) ? (c1 << sh) : 0u;
            uint32_t u2 = (wlo == 2) ? (c1 << sh) : 0u;
            if (sh > 29) {
                const uint32_t spill = c1 >> (32 - sh);
                if (wlo == 0) u1 |= spill;
                else if (wlo == 1) u2 |= spill;
            }
            u0 = warp_or_u32(u0);
            u1 = warp_or_u32(u1);
            u2 = warp_or_u32(u2);
            if (lane == 3) store_u32_align2(body_out + 12, u0);
            if (lane == 4) store_u32_align2(body_out + 16, u1);
            if (lane == 5) store_u32_align2(body_out + 20, u2);
        } else if (mode == CSF_MODE_4BIT) {
            uint32_t w0 = (code0 & 15u) << ((lane & 7) << 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 1);
            w0 |= __shfl_xor_sync(kFullMask, w0, 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 4);
            if ((lane & 7) == 0) store_u32_align2(body_out + ((lane >> 3) << 2), w0);

            uint32_t w1 = (code1 & 15u) << ((lane & 7) << 2);
            w1 |= __shfl_xor_sync(kFullMask, w1, 1);
            w1 |= __shfl_xor_sync(kFullMask, w1, 2);
            w1 |= __shfl_xor_sync(kFullMask, w1, 4);
            if ((lane & 7) == 0) store_u32_align2(body_out + 16 + ((lane >> 3) << 2), w1);
        }

        if (exc_count > 0) {
            uint16_t* exc_out = reinterpret_cast<uint16_t*>(
                body_out + csf_mask_bytes(mode, kGroupSize));
            const uint32_t lower_mask = (1u << lane) - 1u;
            if (is_exc0) {
                const int idx0 = __popc(exc_mask0 & lower_mask);
                exc_out[idx0] =
                    static_cast<uint16_t>(lane) | (static_cast<uint16_t>(v0) << 8);
            }
            if (is_exc1) {
                const int idx1 = exc_count0 + __popc(exc_mask1 & lower_mask);
                exc_out[idx1] =
                    static_cast<uint16_t>(lane + 32) | (static_cast<uint16_t>(v1) << 8);
            }
        }
    }
}

__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_decode_nvfp4_16x4_to_128x4_kernel(
        const uint8_t* __restrict__ payload_u8,
        const int32_t* __restrict__ group_offsets,
        int32_t n16_total,
        int32_t kq,
        int64_t expert_bytes,
        int64_t num_groups,
        uint8_t* __restrict__ out_u8,
        bool pdl) {
    csf_pdl_wait(pdl);

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(out_u8) & 3u) == 0u);

    const CsfScaleReader reader = CsfScaleReader::make(payload_u8, group_offsets);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t tmp = g / kq;
        const int32_t ks = static_cast<int32_t>(g - tmp * kq);
        const int64_t eid = tmp / n16_total;
        const int32_t n16 = static_cast<int32_t>(tmp - eid * n16_total);

        const uint32_t packed = reader.decode_group_warp_u32<64>(g);
        if (lane < 16) {
            const int32_t r = n16 * 16 + lane;
            const int64_t dst_off =
                eid * expert_bytes +
                CsfScaleReader::nvfp4_128x4_byte_offset(r, ks, 0, kq);
            if (aligned4) {
                *reinterpret_cast<uint32_t*>(out_u8 + dst_off) = packed;
            } else {
                out_u8[dst_off + 0] = static_cast<uint8_t>(packed & 0xFFu);
                out_u8[dst_off + 1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
                out_u8[dst_off + 2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
                out_u8[dst_off + 3] = static_cast<uint8_t>((packed >> 24) & 0xFFu);
            }
        }
    }

    csf_pdl_trigger(pdl);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> encode_nvfp4_16x4_impl(
        const at::Tensor& scales_contig,
        int64_t num_experts,
        int64_t n_rows,
        int64_t k_sf_cols) {
    constexpr int kGroupSize = 64;
    const int64_t total_elems = num_experts * n_rows * k_sf_cols;
    const int64_t num_groups = total_elems / kGroupSize;

    auto opts_u8 = scales_contig.options().dtype(at::kByte);
    auto opts_i32 = scales_contig.options().dtype(at::kInt);
    auto opts_u16 = scales_contig.options().dtype(at::kShort);

    at::Tensor meta_cpu = at::empty({kCsfMetaFields}, at::TensorOptions().dtype(at::kLong));
    int64_t* meta = meta_cpu.data_ptr<int64_t>();
    meta[0] = kCsfFormatVersion;
    meta[1] = kGroupSize;
    meta[2] = total_elems;
    meta[3] = num_groups;
    meta[6] = num_experts * n_rows;
    meta[7] = k_sf_cols;

    if (total_elems == 0) {
        at::Tensor payload_u8 = at::empty({0}, opts_u8);
        at::Tensor group_offsets_i32 = at::zeros({1}, opts_i32);
        meta[4] = 0;
        meta[5] = 4;
        return std::make_tuple(payload_u8, group_offsets_i32, meta_cpu);
    }

    c10::cuda::CUDAGuard const guard(scales_contig.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(scales_contig.data_ptr());
    const int32_t n16_total = static_cast<int32_t>(n_rows / 16);
    const int32_t kq = static_cast<int32_t>(k_sf_cols / 4);
    const int64_t expert_bytes = n_rows * k_sf_cols;

    at::Tensor group_plans = at::empty({num_groups}, opts_u16);
    at::Tensor group_offsets_i32 = at::empty({num_groups + 1}, opts_i32);

    const dim3 grid = compute_grid(num_groups);
    const dim3 block(kThreadsPerCta);

    const int64_t max_possible_bytes = num_groups * (kGroupSize + 2);
    int64_t total_payload_bytes = 0;

    if (max_possible_bytes <= static_cast<int64_t>(INT32_MAX)) {
        at::Tensor group_sizes = at::empty({num_groups + 1}, opts_i32);
        C10_CUDA_CHECK(cudaMemsetAsync(
            group_sizes.data_ptr<int32_t>() + num_groups, 0, sizeof(int32_t), stream));

        csf_analyze_nvfp4_16x4_kernel<int32_t><<<grid, block, 0, stream>>>(
            src_ptr,
            n16_total,
            kq,
            expert_bytes,
            num_groups,
            group_sizes.data_ptr<int32_t>(),
            reinterpret_cast<uint16_t*>(group_plans.data_ptr<int16_t>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        size_t temp_bytes = 0;
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr,
            temp_bytes,
            group_sizes.data_ptr<int32_t>(),
            group_offsets_i32.data_ptr<int32_t>(),
            static_cast<int>(num_groups + 1),
            stream));
        at::Tensor temp = at::empty({static_cast<int64_t>(temp_bytes)}, opts_u8);
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            temp.data_ptr(),
            temp_bytes,
            group_sizes.data_ptr<int32_t>(),
            group_offsets_i32.data_ptr<int32_t>(),
            static_cast<int>(num_groups + 1),
            stream));

        int32_t total_i32 = 0;
        C10_CUDA_CHECK(cudaMemcpyAsync(
            &total_i32,
            group_offsets_i32.data_ptr<int32_t>() + num_groups,
            sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        total_payload_bytes = static_cast<int64_t>(total_i32);
    } else {
        auto opts_i64 = scales_contig.options().dtype(at::kLong);
        at::Tensor group_sizes64 = at::empty({num_groups + 1}, opts_i64);
        at::Tensor offsets64 = at::empty({num_groups + 1}, opts_i64);
        C10_CUDA_CHECK(cudaMemsetAsync(
            group_sizes64.data_ptr<int64_t>() + num_groups, 0, sizeof(int64_t), stream));

        csf_analyze_nvfp4_16x4_kernel<int64_t><<<grid, block, 0, stream>>>(
            src_ptr,
            n16_total,
            kq,
            expert_bytes,
            num_groups,
            group_sizes64.data_ptr<int64_t>(),
            reinterpret_cast<uint16_t*>(group_plans.data_ptr<int16_t>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        size_t temp_bytes = 0;
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr,
            temp_bytes,
            group_sizes64.data_ptr<int64_t>(),
            offsets64.data_ptr<int64_t>(),
            static_cast<int64_t>(num_groups + 1),
            stream));
        at::Tensor temp = at::empty({static_cast<int64_t>(temp_bytes)}, opts_u8);
        C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            temp.data_ptr(),
            temp_bytes,
            group_sizes64.data_ptr<int64_t>(),
            offsets64.data_ptr<int64_t>(),
            static_cast<int64_t>(num_groups + 1),
            stream));

        C10_CUDA_CHECK(cudaMemcpyAsync(
            &total_payload_bytes,
            offsets64.data_ptr<int64_t>() + num_groups,
            sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CHECK(
            total_payload_bytes <= static_cast<int64_t>(INT32_MAX),
            "qf_csf_encode_nvfp4_16x4: compressed payload (", total_payload_bytes,
            " bytes) exceeds int32 group_offsets capacity (2 GiB)");
        group_offsets_i32.copy_(offsets64.to(at::kInt));
    }

    at::Tensor payload_u8 = at::empty({total_payload_bytes}, opts_u8);

    csf_emit_nvfp4_16x4_kernel<<<grid, block, 0, stream>>>(
        src_ptr,
        n16_total,
        kq,
        expert_bytes,
        num_groups,
        reinterpret_cast<const uint16_t*>(group_plans.data_ptr<int16_t>()),
        group_offsets_i32.data_ptr<int32_t>(),
        payload_u8.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    meta[4] = total_payload_bytes;
    meta[5] = (num_groups + 1) * static_cast<int64_t>(sizeof(int32_t));
    return std::make_tuple(payload_u8, group_offsets_i32, meta_cpu);
}

// ============================================================================
// Single-Launch Fused Pair Full-Layer 6-Mode CSF Decoder (for Hybrid Prefill)
// ============================================================================
template <int kGroupSize>
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_decode_groups_pair_kernel(
        const uint8_t* __restrict__ w1_payload,
        const int32_t* __restrict__ w1_offsets,
        int64_t w1_total_elems,
        int64_t w1_num_groups,
        uint8_t* __restrict__ w1_out,
        const uint8_t* __restrict__ w2_payload,
        const int32_t* __restrict__ w2_offsets,
        int64_t w2_total_elems,
        int64_t w2_num_groups,
        uint8_t* __restrict__ w2_out,
        bool pdl) {
    static_assert(kGroupSize == 32 || kGroupSize == 64, "group_size must be 32 or 64");
    csf_pdl_wait(pdl);

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const int64_t total_groups = w1_num_groups + w2_num_groups;

    const CsfScaleReader r1 = CsfScaleReader::make(w1_payload, w1_offsets);
    const CsfScaleReader r2 = CsfScaleReader::make(w2_payload, w2_offsets);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         idx < total_groups;
         idx += total_warps) {
        const bool is_w1 = (idx < w1_num_groups);
        const int64_t g = is_w1 ? idx : (idx - w1_num_groups);
        const int64_t total_elems = is_w1 ? w1_total_elems : w2_total_elems;
        uint8_t* const out_u8 = is_w1 ? w1_out : w2_out;
        const int64_t base_idx = g * kGroupSize;
        const int len = static_cast<int>(
            min(static_cast<int64_t>(kGroupSize), total_elems - base_idx));

        uint8_t v0 = 0u;
        uint8_t v1 = 0u;
        if (is_w1) {
            r1.decode_group_warp<kGroupSize>(g, v0, v1);
        } else {
            r2.decode_group_warp<kGroupSize>(g, v0, v1);
        }

        if (len == kGroupSize &&
            ((reinterpret_cast<uintptr_t>(out_u8 + base_idx) & 3u) == 0u)) {
            const uint32_t packed = CsfScaleReader::pack_warp_u32<kGroupSize>(v0, v1, lane);
            if (lane < (kGroupSize >> 2)) {
                reinterpret_cast<uint32_t*>(out_u8 + base_idx)[lane] = packed;
            }
        } else {
            if (lane < len) {
                out_u8[base_idx + lane] = v0;
            }
            if constexpr (kGroupSize == 64) {
                if (lane + 32 < len) {
                    out_u8[base_idx + lane + 32] = v1;
                }
            }
        }
    }

    csf_pdl_trigger(pdl);
}

// ============================================================================
// CSF-FW4: Fixed-Width 36-Byte (9 x uint32_t) 0-ULP Lossless Codec (G=64)
//   - Pass 1: count overflow groups (max - min > 15) per warp.
//   - CUB ExclusiveSum: deterministic 23-bit overflow indices.
//   - Pass 2: emit fixed 9-word slots + compact overflow_raw[num_ov, 64].
// ============================================================================
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_count_overflow_kernel(
        const uint8_t* __restrict__ scales_u8,
        int64_t total_elems,
        int64_t num_groups,
        int32_t* __restrict__ overflow_flags) {
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;
    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const uint64_t cache_policy = csf_l2_evict_first_policy();

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t base_idx = g * kCsfFw4GroupSize;
        const int len = static_cast<int>(
            min(static_cast<int64_t>(kCsfFw4GroupSize), total_elems - base_idx));

        uint8_t v0 =
            (lane < len) ? csf_ld_nc_evict_u8(scales_u8 + base_idx + lane, cache_policy) : 0u;
        const uint8_t fallback0 =
            static_cast<uint8_t>(__shfl_sync(kFullMask, static_cast<uint32_t>(v0), 0));
        if (lane >= len) v0 = fallback0;
        const uint8_t v1 = (lane + 32 < len)
            ? csf_ld_nc_evict_u8(scales_u8 + base_idx + lane + 32, cache_policy)
            : fallback0;

        const uint32_t gmin = warp_min_u32(
            min(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1)));
        const uint32_t gmax = warp_max_u32(
            max(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1)));
        if (lane == 0) {
            overflow_flags[g] = ((gmax - gmin) > 15u) ? 1 : 0;
        }
    }
}

__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_emit_kernel(
        const uint8_t* __restrict__ scales_u8,
        int64_t total_elems,
        int64_t num_groups,
        const int32_t* __restrict__ overflow_offsets,
        uint32_t* __restrict__ fw4_slots,
        uint8_t* __restrict__ overflow_raw) {
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;
    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const uint64_t cache_policy = csf_l2_evict_first_policy();

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t base_idx = g * kCsfFw4GroupSize;
        const int len = static_cast<int>(
            min(static_cast<int64_t>(kCsfFw4GroupSize), total_elems - base_idx));

        uint8_t v0 =
            (lane < len) ? csf_ld_nc_evict_u8(scales_u8 + base_idx + lane, cache_policy) : 0u;
        const uint8_t fallback0 =
            static_cast<uint8_t>(__shfl_sync(kFullMask, static_cast<uint32_t>(v0), 0));
        const uint8_t v0_m = (lane < len) ? v0 : fallback0;
        const uint8_t v1 = (lane + 32 < len)
            ? csf_ld_nc_evict_u8(scales_u8 + base_idx + lane + 32, cache_policy)
            : 0u;
        const uint8_t v1_m = (lane + 32 < len) ? v1 : fallback0;

        const uint32_t gmin = warp_min_u32(
            min(static_cast<uint32_t>(v0_m), static_cast<uint32_t>(v1_m)));
        const uint32_t gmax = warp_max_u32(
            max(static_cast<uint32_t>(v0_m), static_cast<uint32_t>(v1_m)));
        uint32_t* slot = fw4_slots + static_cast<uint64_t>(g) * kCsfFw4SlotWords;

        if ((gmax - gmin) > 15u) {
            uint32_t ov_idx = 0u;
            if (lane == 0) {
                ov_idx = static_cast<uint32_t>(__ldg(overflow_offsets + g));
                slot[0] = csf_fw4_pack_header(0u, true, ov_idx);
            } else if (lane < kCsfFw4SlotWords) {
                slot[lane] = 0u;
            }
            ov_idx = __shfl_sync(kFullMask, ov_idx, 0);
            uint8_t* ov_dst = overflow_raw + (static_cast<uint64_t>(ov_idx) << 6);
            ov_dst[lane] = (lane < len) ? v0 : 0u;
            ov_dst[lane + 32] = (lane + 32 < len) ? v1 : 0u;
        } else {
            const uint32_t d0 = (lane < len) ? (static_cast<uint32_t>(v0) - gmin) : 0u;
            const uint32_t d1 = (lane + 32 < len) ? (static_cast<uint32_t>(v1) - gmin) : 0u;

            uint32_t w0 = (d0 & 0xFu) << ((lane & 7) << 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 1);
            w0 |= __shfl_xor_sync(kFullMask, w0, 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 4);

            uint32_t w1 = (d1 & 0xFu) << ((lane & 7) << 2);
            w1 |= __shfl_xor_sync(kFullMask, w1, 1);
            w1 |= __shfl_xor_sync(kFullMask, w1, 2);
            w1 |= __shfl_xor_sync(kFullMask, w1, 4);

            if (lane == 0) {
                slot[0] = csf_fw4_pack_header(static_cast<uint8_t>(gmin), false, 0u);
            }
            if ((lane & 7) == 0) {
                const int wi = lane >> 3;  // 0..3
                slot[1 + wi] = w0;
                slot[5 + wi] = w1;
            }
        }
    }
}

__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_decode_groups_kernel(
        const uint32_t* __restrict__ fw4_slots,
        const uint8_t* __restrict__ overflow_raw,
        int64_t total_elems,
        int64_t num_groups,
        uint8_t* __restrict__ out_u8,
        bool pdl) {
    csf_pdl_wait(pdl);

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const CsfFw4ScaleReader reader = CsfFw4ScaleReader::make(fw4_slots, overflow_raw);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t base_idx = g * kCsfFw4GroupSize;
        const int len = static_cast<int>(
            min(static_cast<int64_t>(kCsfFw4GroupSize), total_elems - base_idx));
        const uint32_t packed = reader.decode_group_warp_u32(g);

        if (len == kCsfFw4GroupSize &&
            ((reinterpret_cast<uintptr_t>(out_u8 + base_idx) & 3u) == 0u)) {
            if (lane < 16) {
                reinterpret_cast<uint32_t*>(out_u8 + base_idx)[lane] = packed;
            }
        } else if (lane < 16) {
            const int b0 = lane << 2;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b0 + b < len) {
                    out_u8[base_idx + b0 + b] = static_cast<uint8_t>((packed >> (b << 3)) & 0xFFu);
                }
            }
        }
    }

    csf_pdl_trigger(pdl);
}

// ============================================================================
// CSF-FW4 16x4 MMA-Tile-Aligned NVFP4 GPU Codec (Fused 128x4 <-> 16x4)
// ============================================================================
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_count_overflow_nvfp4_16x4_kernel(
        const uint8_t* __restrict__ scales_128x4_u8,
        int32_t n16_total,
        int32_t kq,
        int64_t expert_bytes,
        int64_t num_groups,
        int32_t* __restrict__ overflow_flags) {
    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const uint64_t cache_policy = csf_l2_evict_first_policy();

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t tmp = g / kq;
        const int32_t ks = static_cast<int32_t>(g - tmp * kq);
        const int64_t eid = tmp / n16_total;
        const int32_t n16 = static_cast<int32_t>(tmp - eid * n16_total);

        const int32_t r0 = n16 * 16 + (lane >> 2);
        const int64_t off0 =
            eid * expert_bytes +
            CsfScaleReader::nvfp4_128x4_byte_offset(r0, ks, lane & 3, kq);
        const uint8_t v0 = csf_ld_nc_evict_u8(scales_128x4_u8 + off0, cache_policy);
        const uint8_t v1 = csf_ld_nc_evict_u8(scales_128x4_u8 + off0 + 128, cache_policy);

        const uint32_t gmin = warp_min_u32(
            min(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1)));
        const uint32_t gmax = warp_max_u32(
            max(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1)));
        if (lane == 0) {
            overflow_flags[g] = ((gmax - gmin) > 15u) ? 1 : 0;
        }
    }
}

__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_emit_nvfp4_16x4_kernel(
        const uint8_t* __restrict__ scales_128x4_u8,
        int32_t n16_total,
        int32_t kq,
        int64_t expert_bytes,
        int64_t num_groups,
        const int32_t* __restrict__ overflow_offsets,
        uint32_t* __restrict__ fw4_slots,
        uint8_t* __restrict__ overflow_raw) {
    constexpr uint32_t kFullMask = 0xFFFFFFFFu;
    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const uint64_t cache_policy = csf_l2_evict_first_policy();

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t tmp = g / kq;
        const int32_t ks = static_cast<int32_t>(g - tmp * kq);
        const int64_t eid = tmp / n16_total;
        const int32_t n16 = static_cast<int32_t>(tmp - eid * n16_total);

        const int32_t r0 = n16 * 16 + (lane >> 2);
        const int64_t off0 =
            eid * expert_bytes +
            CsfScaleReader::nvfp4_128x4_byte_offset(r0, ks, lane & 3, kq);
        const uint8_t v0 = csf_ld_nc_evict_u8(scales_128x4_u8 + off0, cache_policy);
        const uint8_t v1 = csf_ld_nc_evict_u8(scales_128x4_u8 + off0 + 128, cache_policy);

        const uint32_t gmin = warp_min_u32(
            min(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1)));
        const uint32_t gmax = warp_max_u32(
            max(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1)));
        uint32_t* slot = fw4_slots + static_cast<uint64_t>(g) * kCsfFw4SlotWords;

        if ((gmax - gmin) > 15u) {
            uint32_t ov_idx = 0u;
            if (lane == 0) {
                ov_idx = static_cast<uint32_t>(__ldg(overflow_offsets + g));
                slot[0] = csf_fw4_pack_header(0u, true, ov_idx);
            } else if (lane < kCsfFw4SlotWords) {
                slot[lane] = 0u;
            }
            ov_idx = __shfl_sync(kFullMask, ov_idx, 0);
            uint8_t* ov_dst = overflow_raw + (static_cast<uint64_t>(ov_idx) << 6);
            ov_dst[lane] = v0;
            ov_dst[lane + 32] = v1;
        } else {
            const uint32_t d0 = static_cast<uint32_t>(v0) - gmin;
            const uint32_t d1 = static_cast<uint32_t>(v1) - gmin;

            uint32_t w0 = (d0 & 0xFu) << ((lane & 7) << 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 1);
            w0 |= __shfl_xor_sync(kFullMask, w0, 2);
            w0 |= __shfl_xor_sync(kFullMask, w0, 4);

            uint32_t w1 = (d1 & 0xFu) << ((lane & 7) << 2);
            w1 |= __shfl_xor_sync(kFullMask, w1, 1);
            w1 |= __shfl_xor_sync(kFullMask, w1, 2);
            w1 |= __shfl_xor_sync(kFullMask, w1, 4);

            if (lane == 0) {
                slot[0] = csf_fw4_pack_header(static_cast<uint8_t>(gmin), false, 0u);
            }
            if ((lane & 7) == 0) {
                const int wi = lane >> 3;
                slot[1 + wi] = w0;
                slot[5 + wi] = w1;
            }
        }
    }
}

__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_decode_nvfp4_16x4_to_128x4_kernel(
        const uint32_t* __restrict__ fw4_slots,
        const uint8_t* __restrict__ overflow_raw,
        int32_t n16_total,
        int32_t kq,
        int64_t expert_bytes,
        int64_t num_groups,
        uint8_t* __restrict__ out_u8,
        bool pdl) {
    csf_pdl_wait(pdl);

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(out_u8) & 3u) == 0u);

    const CsfFw4ScaleReader reader = CsfFw4ScaleReader::make(fw4_slots, overflow_raw);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
         g < num_groups;
         g += total_warps) {
        const int64_t tmp = g / kq;
        const int32_t ks = static_cast<int32_t>(g - tmp * kq);
        const int64_t eid = tmp / n16_total;
        const int32_t n16 = static_cast<int32_t>(tmp - eid * n16_total);

        const uint32_t packed = reader.decode_group_warp_u32(g);
        if (lane < 16) {
            const int32_t r = n16 * 16 + lane;
            const int64_t dst_off =
                eid * expert_bytes +
                CsfScaleReader::nvfp4_128x4_byte_offset(r, ks, 0, kq);
            if (aligned4) {
                *reinterpret_cast<uint32_t*>(out_u8 + dst_off) = packed;
            } else {
                out_u8[dst_off + 0] = static_cast<uint8_t>(packed & 0xFFu);
                out_u8[dst_off + 1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
                out_u8[dst_off + 2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
                out_u8[dst_off + 3] = static_cast<uint8_t>((packed >> 24) & 0xFFu);
            }
        }
    }

    csf_pdl_trigger(pdl);
}

// ============================================================================
// CSF-FW4 Top-K Direct-Scatter Pair Decoders (Linear & 16x4 -> 128x4)
// ============================================================================
__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_scatter_topk_pair_aligned_kernel(
        const uint32_t* __restrict__ w13_slots,
        const uint8_t* __restrict__ w13_ov,
        int64_t w13_gpe,
        const uint32_t* __restrict__ w2_slots,
        const uint8_t* __restrict__ w2_ov,
        int64_t w2_gpe,
        const int32_t* __restrict__ topk_ids,
        int64_t num_experts,
        uint8_t* __restrict__ w13_out,
        uint8_t* __restrict__ w2_out,
        bool pdl) {
    csf_pdl_wait(pdl);

    const int32_t slot = static_cast<int32_t>(blockIdx.y);
    const int32_t eid = __ldg(topk_ids + slot);
    if (eid < 0 || static_cast<int64_t>(eid) >= num_experts) {
        csf_pdl_trigger(pdl);
        return;
    }

    if (slot > 0) {
        __shared__ int32_t s_dup;
        if (threadIdx.x == 0) s_dup = 0;
        __syncthreads();
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < slot; j += kThreadsPerCta) {
            if (__ldg(topk_ids + j) == eid) {
                s_dup = 1;
                break;
            }
        }
        __syncthreads();
        if (s_dup != 0) {
            csf_pdl_trigger(pdl);
            return;
        }
    }

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t warps_per_slot = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const int64_t start_w = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
    const int64_t total_gpe = w13_gpe + w2_gpe;

    const CsfFw4ScaleReader r13 = CsfFw4ScaleReader::make(w13_slots, w13_ov);
    const CsfFw4ScaleReader r2 = CsfFw4ScaleReader::make(w2_slots, w2_ov);
    const int64_t w13_src_base = static_cast<int64_t>(eid) * w13_gpe;
    const int64_t w2_src_base = static_cast<int64_t>(eid) * w2_gpe;
    uint8_t* const w13_dst_base =
        (w13_gpe > 0) ? (w13_out + static_cast<int64_t>(eid) * (w13_gpe * kCsfFw4GroupSize)) : nullptr;
    uint8_t* const w2_dst_base =
        (w2_gpe > 0) ? (w2_out + static_cast<int64_t>(eid) * (w2_gpe * kCsfFw4GroupSize)) : nullptr;

    for (int64_t g = start_w; g < total_gpe; g += warps_per_slot) {
        if (g < w13_gpe) {
            const uint32_t packed = r13.decode_group_warp_u32(w13_src_base + g);
            if (lane < 16) {
                reinterpret_cast<uint32_t*>(w13_dst_base + g * kCsfFw4GroupSize)[lane] = packed;
            }
        } else {
            const int64_t g2 = g - w13_gpe;
            const uint32_t packed = r2.decode_group_warp_u32(w2_src_base + g2);
            if (lane < 16) {
                reinterpret_cast<uint32_t*>(w2_dst_base + g2 * kCsfFw4GroupSize)[lane] = packed;
            }
        }
    }

    csf_pdl_trigger(pdl);
}

__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_scatter_topk_pair_general_kernel(
        const uint32_t* __restrict__ w13_slots,
        const uint8_t* __restrict__ w13_ov,
        int64_t w13_expert_bytes,
        int64_t w13_max_gpe,
        const uint32_t* __restrict__ w2_slots,
        const uint8_t* __restrict__ w2_ov,
        int64_t w2_expert_bytes,
        int64_t w2_max_gpe,
        const int32_t* __restrict__ topk_ids,
        int64_t num_experts,
        uint8_t* __restrict__ w13_out,
        uint8_t* __restrict__ w2_out,
        bool pdl) {
    csf_pdl_wait(pdl);

    const int32_t slot = static_cast<int32_t>(blockIdx.y);
    const int32_t eid = __ldg(topk_ids + slot);
    if (eid < 0 || static_cast<int64_t>(eid) >= num_experts) {
        csf_pdl_trigger(pdl);
        return;
    }

    if (slot > 0) {
        __shared__ int32_t s_dup;
        if (threadIdx.x == 0) s_dup = 0;
        __syncthreads();
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < slot; j += kThreadsPerCta) {
            if (__ldg(topk_ids + j) == eid) {
                s_dup = 1;
                break;
            }
        }
        __syncthreads();
        if (s_dup != 0) {
            csf_pdl_trigger(pdl);
            return;
        }
    }

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t warps_per_slot = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const int64_t start_w = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
    const int64_t total_gpe = w13_max_gpe + w2_max_gpe;

    const CsfFw4ScaleReader r13 = CsfFw4ScaleReader::make(w13_slots, w13_ov);
    const CsfFw4ScaleReader r2 = CsfFw4ScaleReader::make(w2_slots, w2_ov);

    for (int64_t g = start_w; g < total_gpe; g += warps_per_slot) {
        const bool is_w13 = (g < w13_max_gpe);
        const int64_t local_g = is_w13 ? g : (g - w13_max_gpe);
        const int64_t exp_bytes = is_w13 ? w13_expert_bytes : w2_expert_bytes;
        const int64_t exp_start = static_cast<int64_t>(eid) * exp_bytes;
        const int64_t exp_end = exp_start + exp_bytes;
        const int64_t first_g = exp_start / kCsfFw4GroupSize;
        const int64_t last_g = (exp_end - 1) / kCsfFw4GroupSize;
        const int64_t src_g = first_g + local_g;
        if (src_g > last_g) continue;

        const uint32_t packed =
            is_w13 ? r13.decode_group_warp_u32(src_g) : r2.decode_group_warp_u32(src_g);
        uint8_t* const dst = (is_w13 ? w13_out : w2_out) + exp_start;
        if (lane < 16) {
            const int64_t base_pos = src_g * kCsfFw4GroupSize + (lane << 2);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int64_t pos = base_pos + b;
                if (pos >= exp_start && pos < exp_end) {
                    dst[pos - exp_start] = static_cast<uint8_t>((packed >> (b << 3)) & 0xFFu);
                }
            }
        }
    }

    csf_pdl_trigger(pdl);
}

__global__ __launch_bounds__(kThreadsPerCta, 8) void csf_fw4_scatter_topk_nvfp4_16x4_pair_kernel(
        const uint32_t* __restrict__ w13_slots,
        const uint8_t* __restrict__ w13_ov,
        int32_t w13_n16,
        int32_t w13_kq,
        int64_t w13_expert_bytes,
        const uint32_t* __restrict__ w2_slots,
        const uint8_t* __restrict__ w2_ov,
        int32_t w2_n16,
        int32_t w2_kq,
        int64_t w2_expert_bytes,
        const int32_t* __restrict__ topk_ids,
        int64_t num_experts,
        uint8_t* __restrict__ w13_out,
        uint8_t* __restrict__ w2_out,
        bool pdl) {
    csf_pdl_wait(pdl);

    const int32_t slot = static_cast<int32_t>(blockIdx.y);
    const int32_t eid = __ldg(topk_ids + slot);
    if (eid < 0 || static_cast<int64_t>(eid) >= num_experts) {
        csf_pdl_trigger(pdl);
        return;
    }

    if (slot > 0) {
        __shared__ int32_t s_dup;
        if (threadIdx.x == 0) s_dup = 0;
        __syncthreads();
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < slot; j += kThreadsPerCta) {
            if (__ldg(topk_ids + j) == eid) {
                s_dup = 1;
                break;
            }
        }
        __syncthreads();
        if (s_dup != 0) {
            csf_pdl_trigger(pdl);
            return;
        }
    }

    const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t warps_per_slot = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
    const int64_t start_w = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
    const int64_t w13_gpe = static_cast<int64_t>(w13_n16) * w13_kq;
    const int64_t w2_gpe = static_cast<int64_t>(w2_n16) * w2_kq;
    const int64_t total_gpe = w13_gpe + w2_gpe;

    const CsfFw4ScaleReader r13 = CsfFw4ScaleReader::make(w13_slots, w13_ov);
    const CsfFw4ScaleReader r2 = CsfFw4ScaleReader::make(w2_slots, w2_ov);
    const int64_t w13_src_base = static_cast<int64_t>(eid) * w13_gpe;
    const int64_t w2_src_base = static_cast<int64_t>(eid) * w2_gpe;
    uint8_t* const w13_dst_e = w13_out + static_cast<int64_t>(eid) * w13_expert_bytes;
    uint8_t* const w2_dst_e = w2_out + static_cast<int64_t>(eid) * w2_expert_bytes;
    const bool w13_al4 = ((reinterpret_cast<uintptr_t>(w13_dst_e) & 3u) == 0u);
    const bool w2_al4 = ((reinterpret_cast<uintptr_t>(w2_dst_e) & 3u) == 0u);

    for (int64_t g = start_w; g < total_gpe; g += warps_per_slot) {
        if (g < w13_gpe) {
            const int32_t n16 = static_cast<int32_t>(g / w13_kq);
            const int32_t ks = static_cast<int32_t>(g - static_cast<int64_t>(n16) * w13_kq);
            const uint32_t packed = r13.decode_group_warp_u32(w13_src_base + g);
            if (lane < 16) {
                const int64_t dst_off =
                    CsfScaleReader::nvfp4_128x4_byte_offset(n16 * 16 + lane, ks, 0, w13_kq);
                if (w13_al4) {
                    *reinterpret_cast<uint32_t*>(w13_dst_e + dst_off) = packed;
                } else {
                    w13_dst_e[dst_off + 0] = static_cast<uint8_t>(packed & 0xFFu);
                    w13_dst_e[dst_off + 1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
                    w13_dst_e[dst_off + 2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
                    w13_dst_e[dst_off + 3] = static_cast<uint8_t>((packed >> 24) & 0xFFu);
                }
            }
        } else {
            const int64_t g2 = g - w13_gpe;
            const int32_t n16 = static_cast<int32_t>(g2 / w2_kq);
            const int32_t ks = static_cast<int32_t>(g2 - static_cast<int64_t>(n16) * w2_kq);
            const uint32_t packed = r2.decode_group_warp_u32(w2_src_base + g2);
            if (lane < 16) {
                const int64_t dst_off =
                    CsfScaleReader::nvfp4_128x4_byte_offset(n16 * 16 + lane, ks, 0, w2_kq);
                if (w2_al4) {
                    *reinterpret_cast<uint32_t*>(w2_dst_e + dst_off) = packed;
                } else {
                    w2_dst_e[dst_off + 0] = static_cast<uint8_t>(packed & 0xFFu);
                    w2_dst_e[dst_off + 1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
                    w2_dst_e[dst_off + 2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
                    w2_dst_e[dst_off + 3] = static_cast<uint8_t>((packed >> 24) & 0xFFu);
                }
            }
        }
    }

    csf_pdl_trigger(pdl);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fw4_encode_impl(
        const at::Tensor& scales_contig,
        int64_t num_rows,
        int64_t num_cols) {
    const int64_t total_elems = scales_contig.numel();
    const int64_t num_groups =
        (total_elems == 0) ? 0 : (total_elems + kCsfFw4GroupSize - 1) / kCsfFw4GroupSize;

    auto opts_u8 = scales_contig.options().dtype(at::kByte);
    auto opts_i32 = scales_contig.options().dtype(at::kInt);

    at::Tensor meta_cpu = at::empty({kCsfMetaFields}, at::TensorOptions().dtype(at::kLong));
    int64_t* meta = meta_cpu.data_ptr<int64_t>();
    meta[0] = kCsfFw4FormatVersion;
    meta[1] = kCsfFw4GroupSize;
    meta[2] = total_elems;
    meta[3] = num_groups;
    meta[6] = num_rows;
    meta[7] = num_cols;

    if (total_elems == 0) {
        at::Tensor slots = at::empty({0, kCsfFw4SlotWords}, opts_i32);
        at::Tensor ov = at::empty({0, kCsfFw4GroupSize}, opts_u8);
        meta[4] = 0;
        meta[5] = 0;
        return std::make_tuple(slots, ov, meta_cpu);
    }

    TORCH_CHECK(num_groups < static_cast<int64_t>(INT32_MAX),
                "qf_csf_fw4_encode_scales: num_groups exceeds int32 scan capacity");

    c10::cuda::CUDAGuard const guard(scales_contig.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid = compute_grid(num_groups);
    const dim3 block(kThreadsPerCta);
    const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(scales_contig.data_ptr());

    at::Tensor ov_flags = at::empty({num_groups + 1}, opts_i32);
    at::Tensor ov_offsets = at::empty({num_groups + 1}, opts_i32);
    C10_CUDA_CHECK(cudaMemsetAsync(
        ov_flags.data_ptr<int32_t>() + num_groups, 0, sizeof(int32_t), stream));

    csf_fw4_count_overflow_kernel<<<grid, block, 0, stream>>>(
        src_ptr, total_elems, num_groups, ov_flags.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    size_t temp_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr,
        temp_bytes,
        ov_flags.data_ptr<int32_t>(),
        ov_offsets.data_ptr<int32_t>(),
        static_cast<int>(num_groups + 1),
        stream));
    at::Tensor temp = at::empty({static_cast<int64_t>(temp_bytes)}, opts_u8);
    C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        temp.data_ptr(),
        temp_bytes,
        ov_flags.data_ptr<int32_t>(),
        ov_offsets.data_ptr<int32_t>(),
        static_cast<int>(num_groups + 1),
        stream));

    int32_t num_ov_i32 = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(
        &num_ov_i32,
        ov_offsets.data_ptr<int32_t>() + num_groups,
        sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    const int64_t num_ov = static_cast<int64_t>(num_ov_i32);
    TORCH_CHECK(num_ov <= static_cast<int64_t>(kCsfFw4MaxOverflowGroups),
                "qf_csf_fw4_encode_scales: overflow group count (", num_ov,
                ") exceeds 23-bit capacity (", kCsfFw4MaxOverflowGroups, ")");

    at::Tensor fw4_slots = at::empty({num_groups, kCsfFw4SlotWords}, opts_i32);
    at::Tensor overflow_raw = at::empty({num_ov, kCsfFw4GroupSize}, opts_u8);

    csf_fw4_emit_kernel<<<grid, block, 0, stream>>>(
        src_ptr,
        total_elems,
        num_groups,
        ov_offsets.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(fw4_slots.data_ptr<int32_t>()),
        (num_ov > 0) ? overflow_raw.data_ptr<uint8_t>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    meta[4] = num_groups * static_cast<int64_t>(kCsfFw4SlotBytes);
    meta[5] = num_ov * static_cast<int64_t>(kCsfFw4GroupSize);
    return std::make_tuple(fw4_slots, overflow_raw, meta_cpu);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fw4_encode_nvfp4_16x4_impl(
        const at::Tensor& scales_contig,
        int64_t num_experts,
        int64_t n_rows,
        int64_t k_sf_cols) {
    const int64_t total_elems = num_experts * n_rows * k_sf_cols;
    const int64_t num_groups = total_elems / kCsfFw4GroupSize;

    auto opts_u8 = scales_contig.options().dtype(at::kByte);
    auto opts_i32 = scales_contig.options().dtype(at::kInt);

    at::Tensor meta_cpu = at::empty({kCsfMetaFields}, at::TensorOptions().dtype(at::kLong));
    int64_t* meta = meta_cpu.data_ptr<int64_t>();
    meta[0] = kCsfFw4FormatVersion;
    meta[1] = kCsfFw4GroupSize;
    meta[2] = total_elems;
    meta[3] = num_groups;
    meta[6] = num_experts * n_rows;
    meta[7] = k_sf_cols;

    if (total_elems == 0) {
        at::Tensor slots = at::empty({0, kCsfFw4SlotWords}, opts_i32);
        at::Tensor ov = at::empty({0, kCsfFw4GroupSize}, opts_u8);
        meta[4] = 0;
        meta[5] = 0;
        return std::make_tuple(slots, ov, meta_cpu);
    }

    TORCH_CHECK(num_groups < static_cast<int64_t>(INT32_MAX),
                "qf_csf_fw4_encode_nvfp4_16x4: num_groups exceeds int32 scan capacity");

    c10::cuda::CUDAGuard const guard(scales_contig.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid = compute_grid(num_groups);
    const dim3 block(kThreadsPerCta);
    const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(scales_contig.data_ptr());
    const int32_t n16_total = static_cast<int32_t>(n_rows / 16);
    const int32_t kq = static_cast<int32_t>(k_sf_cols / 4);
    const int64_t expert_bytes = n_rows * k_sf_cols;

    at::Tensor ov_flags = at::empty({num_groups + 1}, opts_i32);
    at::Tensor ov_offsets = at::empty({num_groups + 1}, opts_i32);
    C10_CUDA_CHECK(cudaMemsetAsync(
        ov_flags.data_ptr<int32_t>() + num_groups, 0, sizeof(int32_t), stream));

    csf_fw4_count_overflow_nvfp4_16x4_kernel<<<grid, block, 0, stream>>>(
        src_ptr, n16_total, kq, expert_bytes, num_groups, ov_flags.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    size_t temp_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr,
        temp_bytes,
        ov_flags.data_ptr<int32_t>(),
        ov_offsets.data_ptr<int32_t>(),
        static_cast<int>(num_groups + 1),
        stream));
    at::Tensor temp = at::empty({static_cast<int64_t>(temp_bytes)}, opts_u8);
    C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        temp.data_ptr(),
        temp_bytes,
        ov_flags.data_ptr<int32_t>(),
        ov_offsets.data_ptr<int32_t>(),
        static_cast<int>(num_groups + 1),
        stream));

    int32_t num_ov_i32 = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(
        &num_ov_i32,
        ov_offsets.data_ptr<int32_t>() + num_groups,
        sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    const int64_t num_ov = static_cast<int64_t>(num_ov_i32);
    TORCH_CHECK(num_ov <= static_cast<int64_t>(kCsfFw4MaxOverflowGroups),
                "qf_csf_fw4_encode_nvfp4_16x4: overflow group count (", num_ov,
                ") exceeds 23-bit capacity (", kCsfFw4MaxOverflowGroups, ")");

    at::Tensor fw4_slots = at::empty({num_groups, kCsfFw4SlotWords}, opts_i32);
    at::Tensor overflow_raw = at::empty({num_ov, kCsfFw4GroupSize}, opts_u8);

    csf_fw4_emit_nvfp4_16x4_kernel<<<grid, block, 0, stream>>>(
        src_ptr,
        n16_total,
        kq,
        expert_bytes,
        num_groups,
        ov_offsets.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(fw4_slots.data_ptr<int32_t>()),
        (num_ov > 0) ? overflow_raw.data_ptr<uint8_t>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    meta[4] = num_groups * static_cast<int64_t>(kCsfFw4SlotBytes);
    meta[5] = num_ov * static_cast<int64_t>(kCsfFw4GroupSize);
    return std::make_tuple(fw4_slots, overflow_raw, meta_cpu);
}

}  // namespace
}  // namespace csf
}  // namespace quasar

// ============================================================================
// Exported C++ / PyTorch Entry Points (for bind.cpp)
// ============================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_csf_encode_scales(
        const at::Tensor& scales_u8,
        int64_t group_size) {
    TORCH_CHECK(scales_u8.is_cuda(), "qf_csf_encode_scales: scales_u8 must be a CUDA tensor");
    TORCH_CHECK(scales_u8.scalar_type() == at::kByte,
                "qf_csf_encode_scales: scales_u8 must have dtype uint8");
    TORCH_CHECK(scales_u8.dim() >= 1, "qf_csf_encode_scales: scales_u8 must have dim >= 1");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "qf_csf_encode_scales: group_size must be 32 or 64, got ", group_size);

    at::Tensor contig = scales_u8.is_contiguous() ? scales_u8 : scales_u8.contiguous();
    const int64_t num_cols = contig.size(-1);
    const int64_t num_rows = (num_cols > 0) ? (contig.numel() / num_cols) : 0;

    if (group_size == 64) {
        return quasar::csf::encode_impl<64>(contig, num_rows, num_cols);
    }
    return quasar::csf::encode_impl<32>(contig, num_rows, num_cols);
}

at::Tensor qf_csf_decode_scales(
        const at::Tensor& payload_u8,
        const at::Tensor& group_offsets_i32,
        int64_t num_rows,
        int64_t num_cols,
        int64_t group_size,
        const c10::optional<at::Tensor>& out,
        bool pdl) {
    TORCH_CHECK(payload_u8.is_cuda() && group_offsets_i32.is_cuda(),
                "qf_csf_decode_scales: CUDA tensors required");
    TORCH_CHECK(payload_u8.device() == group_offsets_i32.device(),
                "qf_csf_decode_scales: device mismatch");
    TORCH_CHECK(payload_u8.dim() == 1 && payload_u8.scalar_type() == at::kByte &&
                    payload_u8.is_contiguous(),
                "qf_csf_decode_scales: payload_u8 must be contiguous 1D uint8");
    TORCH_CHECK(group_offsets_i32.dim() == 1 && group_offsets_i32.scalar_type() == at::kInt &&
                    group_offsets_i32.is_contiguous(),
                "qf_csf_decode_scales: group_offsets_i32 must be contiguous 1D int32");
    TORCH_CHECK(num_rows >= 0 && num_cols >= 0,
                "qf_csf_decode_scales: num_rows and num_cols must be non-negative");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "qf_csf_decode_scales: group_size must be 32 or 64, got ", group_size);

    const int64_t total_elems = num_rows * num_cols;
    const int64_t num_groups =
        (total_elems == 0) ? 0 : (total_elems + group_size - 1) / group_size;
    TORCH_CHECK(group_offsets_i32.size(0) == num_groups + 1,
                "qf_csf_decode_scales: expected group_offsets length ", num_groups + 1,
                ", got ", group_offsets_i32.size(0));

    at::Tensor y;
    if (out.has_value() && out.value().defined()) {
        y = out.value();
        TORCH_CHECK(y.is_cuda() && y.device() == payload_u8.device(),
                    "qf_csf_decode_scales: out device mismatch");
        TORCH_CHECK(y.scalar_type() == at::kByte && y.is_contiguous(),
                    "qf_csf_decode_scales: out must be contiguous uint8");
        TORCH_CHECK(y.numel() == total_elems,
                    "qf_csf_decode_scales: out numel (", y.numel(),
                    ") must equal num_rows * num_cols (", total_elems, ")");
    } else {
        y = at::empty({num_rows, num_cols}, payload_u8.options().dtype(at::kByte));
    }

    if (total_elems == 0) {
        return y;
    }

    c10::cuda::CUDAGuard const guard(payload_u8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid = quasar::csf::compute_grid(num_groups);
    const dim3 block(quasar::csf::kThreadsPerCta);

    if (group_size == 64) {
        quasar::csf::launch_pdl(
            stream, grid, block, pdl,
            quasar::csf::csf_decode_groups_kernel<64>,
            payload_u8.data_ptr<uint8_t>(),
            group_offsets_i32.data_ptr<int32_t>(),
            total_elems,
            num_groups,
            y.data_ptr<uint8_t>(),
            pdl);
    } else {
        quasar::csf::launch_pdl(
            stream, grid, block, pdl,
            quasar::csf::csf_decode_groups_kernel<32>,
            payload_u8.data_ptr<uint8_t>(),
            group_offsets_i32.data_ptr<int32_t>(),
            total_elems,
            num_groups,
            y.data_ptr<uint8_t>(),
            pdl);
    }
    return y;
}

at::Tensor qf_csf_decode_experts_subset(
        const at::Tensor& payload_u8,
        const at::Tensor& group_offsets_i32,
        const at::Tensor& expert_ids_i32,
        int64_t num_experts,
        int64_t expert_bytes,
        int64_t group_size,
        const c10::optional<at::Tensor>& out,
        bool pdl) {
    TORCH_CHECK(payload_u8.is_cuda() && group_offsets_i32.is_cuda() && expert_ids_i32.is_cuda(),
                "qf_csf_decode_experts_subset: CUDA tensors required");
    TORCH_CHECK(payload_u8.device() == group_offsets_i32.device() &&
                    payload_u8.device() == expert_ids_i32.device(),
                "qf_csf_decode_experts_subset: device mismatch");
    TORCH_CHECK(payload_u8.dim() == 1 && payload_u8.scalar_type() == at::kByte &&
                    payload_u8.is_contiguous(),
                "qf_csf_decode_experts_subset: payload_u8 must be contiguous 1D uint8");
    TORCH_CHECK(group_offsets_i32.dim() == 1 && group_offsets_i32.scalar_type() == at::kInt &&
                    group_offsets_i32.is_contiguous(),
                "qf_csf_decode_experts_subset: group_offsets_i32 must be contiguous 1D int32");
    TORCH_CHECK(expert_ids_i32.dim() == 1 && expert_ids_i32.scalar_type() == at::kInt &&
                    expert_ids_i32.is_contiguous(),
                "qf_csf_decode_experts_subset: expert_ids_i32 must be contiguous 1D int32");
    TORCH_CHECK(num_experts > 0 && expert_bytes >= 0,
                "qf_csf_decode_experts_subset: invalid num_experts or expert_bytes");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "qf_csf_decode_experts_subset: group_size must be 32 or 64, got ", group_size);

    const int64_t total_elems = num_experts * expert_bytes;
    const int64_t num_groups =
        (total_elems == 0) ? 0 : (total_elems + group_size - 1) / group_size;
    TORCH_CHECK(group_offsets_i32.size(0) == num_groups + 1,
                "qf_csf_decode_experts_subset: group_offsets length mismatch");

    const int64_t num_active = expert_ids_i32.size(0);
    at::Tensor y;
    if (out.has_value() && out.value().defined()) {
        y = out.value();
        TORCH_CHECK(y.is_cuda() && y.device() == payload_u8.device(),
                    "qf_csf_decode_experts_subset: out device mismatch");
        TORCH_CHECK(y.scalar_type() == at::kByte && y.is_contiguous(),
                    "qf_csf_decode_experts_subset: out must be contiguous uint8");
        TORCH_CHECK(y.numel() == num_active * expert_bytes,
                    "qf_csf_decode_experts_subset: out numel (", y.numel(),
                    ") must equal num_active * expert_bytes (", num_active * expert_bytes, ")");
    } else {
        y = at::empty({num_active, expert_bytes}, payload_u8.options().dtype(at::kByte));
    }

    if (num_active == 0 || expert_bytes == 0) {
        return y;
    }

    c10::cuda::CUDAGuard const guard(payload_u8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 block(quasar::csf::kThreadsPerCta);

    if ((expert_bytes % group_size) == 0 &&
        (reinterpret_cast<uintptr_t>(y.data_ptr()) & 3u) == 0u) {
        const int64_t groups_per_expert = expert_bytes / group_size;
        const dim3 grid = quasar::csf::compute_grid(num_active * groups_per_expert);
        if (group_size == 64) {
            quasar::csf::launch_pdl(
                stream, grid, block, pdl,
                quasar::csf::csf_decode_experts_subset_aligned_kernel<64>,
                payload_u8.data_ptr<uint8_t>(),
                group_offsets_i32.data_ptr<int32_t>(),
                expert_ids_i32.data_ptr<int32_t>(),
                num_active,
                num_experts,
                groups_per_expert,
                y.data_ptr<uint8_t>(),
                pdl);
        } else {
            quasar::csf::launch_pdl(
                stream, grid, block, pdl,
                quasar::csf::csf_decode_experts_subset_aligned_kernel<32>,
                payload_u8.data_ptr<uint8_t>(),
                group_offsets_i32.data_ptr<int32_t>(),
                expert_ids_i32.data_ptr<int32_t>(),
                num_active,
                num_experts,
                groups_per_expert,
                y.data_ptr<uint8_t>(),
                pdl);
        }
    } else {
        // Unaligned expert_bytes fallback: an expert can overlap at most
        // ceil(expert_bytes / G) + 1 global groups.
        const int64_t max_groups_per_expert = (expert_bytes + group_size - 1) / group_size + 1;
        const dim3 grid = quasar::csf::compute_grid(num_active * max_groups_per_expert);
        if (group_size == 64) {
            quasar::csf::launch_pdl(
                stream, grid, block, pdl,
                quasar::csf::csf_decode_experts_subset_general_kernel<64>,
                payload_u8.data_ptr<uint8_t>(),
                group_offsets_i32.data_ptr<int32_t>(),
                expert_ids_i32.data_ptr<int32_t>(),
                num_active,
                num_experts,
                expert_bytes,
                max_groups_per_expert,
                y.data_ptr<uint8_t>(),
                pdl);
        } else {
            quasar::csf::launch_pdl(
                stream, grid, block, pdl,
                quasar::csf::csf_decode_experts_subset_general_kernel<32>,
                payload_u8.data_ptr<uint8_t>(),
                group_offsets_i32.data_ptr<int32_t>(),
                expert_ids_i32.data_ptr<int32_t>(),
                num_active,
                num_experts,
                expert_bytes,
                max_groups_per_expert,
                y.data_ptr<uint8_t>(),
                pdl);
        }
    }
    return y;
}

void qf_csf_scatter_topk_experts_pair(
        const at::Tensor& w13_payload_u8,
        const at::Tensor& w13_group_offsets_i32,
        int64_t w13_expert_bytes,
        const at::Tensor& w2_payload_u8,
        const at::Tensor& w2_group_offsets_i32,
        int64_t w2_expert_bytes,
        const at::Tensor& topk_ids_i32,
        int64_t num_experts,
        int64_t group_size,
        const at::Tensor& w13_out_u8,
        const at::Tensor& w2_out_u8,
        bool pdl) {
    TORCH_CHECK(topk_ids_i32.is_cuda() && topk_ids_i32.scalar_type() == at::kInt &&
                    topk_ids_i32.is_contiguous(),
                "qf_csf_scatter_topk_experts_pair: topk_ids_i32 must be contiguous CUDA int32");
    TORCH_CHECK(num_experts > 0 && w13_expert_bytes >= 0 && w2_expert_bytes >= 0,
                "qf_csf_scatter_topk_experts_pair: invalid num_experts or expert_bytes");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "qf_csf_scatter_topk_experts_pair: group_size must be 32 or 64, got ", group_size);

    const int64_t num_slots = topk_ids_i32.numel();
    if (num_slots == 0 || (w13_expert_bytes == 0 && w2_expert_bytes == 0)) {
        return;
    }
    TORCH_CHECK(num_slots <= 65535,
                "qf_csf_scatter_topk_experts_pair: num_slots (", num_slots,
                ") exceeds grid.y cap (65535); use qf_csf_decode_scales for large prefill");

    const auto dev = topk_ids_i32.device();
    const uint8_t* w13_p_ptr = nullptr;
    const int32_t* w13_o_ptr = nullptr;
    uint8_t* w13_y_ptr = nullptr;
    if (w13_expert_bytes > 0) {
        TORCH_CHECK(w13_payload_u8.is_cuda() && w13_payload_u8.device() == dev &&
                        w13_payload_u8.dim() == 1 && w13_payload_u8.scalar_type() == at::kByte &&
                        w13_payload_u8.is_contiguous(),
                    "qf_csf_scatter_topk_experts_pair: invalid w13_payload_u8");
        TORCH_CHECK(w13_group_offsets_i32.is_cuda() && w13_group_offsets_i32.device() == dev &&
                        w13_group_offsets_i32.dim() == 1 &&
                        w13_group_offsets_i32.scalar_type() == at::kInt &&
                        w13_group_offsets_i32.is_contiguous(),
                    "qf_csf_scatter_topk_experts_pair: invalid w13_group_offsets_i32");
        const int64_t w13_groups = (num_experts * w13_expert_bytes + group_size - 1) / group_size;
        TORCH_CHECK(w13_group_offsets_i32.size(0) == w13_groups + 1,
                    "qf_csf_scatter_topk_experts_pair: w13_group_offsets length mismatch");
        TORCH_CHECK(w13_out_u8.is_cuda() && w13_out_u8.device() == dev &&
                        w13_out_u8.element_size() == 1 && w13_out_u8.is_contiguous() &&
                        w13_out_u8.numel() >= num_experts * w13_expert_bytes,
                    "qf_csf_scatter_topk_experts_pair: w13_out_u8 must be contiguous 1-byte tensor >= E * expert_bytes");
        w13_p_ptr = w13_payload_u8.data_ptr<uint8_t>();
        w13_o_ptr = w13_group_offsets_i32.data_ptr<int32_t>();
        w13_y_ptr = reinterpret_cast<uint8_t*>(w13_out_u8.data_ptr());
    }

    const uint8_t* w2_p_ptr = nullptr;
    const int32_t* w2_o_ptr = nullptr;
    uint8_t* w2_y_ptr = nullptr;
    if (w2_expert_bytes > 0) {
        TORCH_CHECK(w2_payload_u8.is_cuda() && w2_payload_u8.device() == dev &&
                        w2_payload_u8.dim() == 1 && w2_payload_u8.scalar_type() == at::kByte &&
                        w2_payload_u8.is_contiguous(),
                    "qf_csf_scatter_topk_experts_pair: invalid w2_payload_u8");
        TORCH_CHECK(w2_group_offsets_i32.is_cuda() && w2_group_offsets_i32.device() == dev &&
                        w2_group_offsets_i32.dim() == 1 &&
                        w2_group_offsets_i32.scalar_type() == at::kInt &&
                        w2_group_offsets_i32.is_contiguous(),
                    "qf_csf_scatter_topk_experts_pair: invalid w2_group_offsets_i32");
        const int64_t w2_groups = (num_experts * w2_expert_bytes + group_size - 1) / group_size;
        TORCH_CHECK(w2_group_offsets_i32.size(0) == w2_groups + 1,
                    "qf_csf_scatter_topk_experts_pair: w2_group_offsets length mismatch");
        TORCH_CHECK(w2_out_u8.is_cuda() && w2_out_u8.device() == dev &&
                        w2_out_u8.element_size() == 1 && w2_out_u8.is_contiguous() &&
                        w2_out_u8.numel() >= num_experts * w2_expert_bytes,
                    "qf_csf_scatter_topk_experts_pair: w2_out_u8 must be contiguous 1-byte tensor >= E * expert_bytes");
        w2_p_ptr = w2_payload_u8.data_ptr<uint8_t>();
        w2_o_ptr = w2_group_offsets_i32.data_ptr<int32_t>();
        w2_y_ptr = reinterpret_cast<uint8_t*>(w2_out_u8.data_ptr());
    }

    c10::cuda::CUDAGuard const guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 block(quasar::csf::kThreadsPerCta);

    const bool aligned =
        ((w13_expert_bytes % group_size) == 0) &&
        ((w2_expert_bytes % group_size) == 0) &&
        (w13_y_ptr == nullptr || (reinterpret_cast<uintptr_t>(w13_y_ptr) & 3u) == 0u) &&
        (w2_y_ptr == nullptr || (reinterpret_cast<uintptr_t>(w2_y_ptr) & 3u) == 0u);

    if (aligned) {
        const int64_t w13_gpe = w13_expert_bytes / group_size;
        const int64_t w2_gpe = w2_expert_bytes / group_size;
        const dim3 grid = quasar::csf::compute_scatter_grid(w13_gpe + w2_gpe, num_slots);
        if (group_size == 64) {
            quasar::csf::launch_pdl(
                stream, grid, block, pdl,
                quasar::csf::csf_scatter_topk_pair_aligned_kernel<64>,
                w13_p_ptr, w13_o_ptr, w13_gpe,
                w2_p_ptr, w2_o_ptr, w2_gpe,
                topk_ids_i32.data_ptr<int32_t>(),
                num_experts,
                w13_y_ptr, w2_y_ptr, pdl);
        } else {
            quasar::csf::launch_pdl(
                stream, grid, block, pdl,
                quasar::csf::csf_scatter_topk_pair_aligned_kernel<32>,
                w13_p_ptr, w13_o_ptr, w13_gpe,
                w2_p_ptr, w2_o_ptr, w2_gpe,
                topk_ids_i32.data_ptr<int32_t>(),
                num_experts,
                w13_y_ptr, w2_y_ptr, pdl);
        }
    } else {
        const int64_t w13_max_gpe =
            (w13_expert_bytes > 0) ? ((w13_expert_bytes + group_size - 1) / group_size + 1) : 0;
        const int64_t w2_max_gpe =
            (w2_expert_bytes > 0) ? ((w2_expert_bytes + group_size - 1) / group_size + 1) : 0;
        const dim3 grid = quasar::csf::compute_scatter_grid(w13_max_gpe + w2_max_gpe, num_slots);
        if (group_size == 64) {
            quasar::csf::launch_pdl(
                stream, grid, block, pdl,
                quasar::csf::csf_scatter_topk_pair_general_kernel<64>,
                w13_p_ptr, w13_o_ptr, w13_expert_bytes, w13_max_gpe,
                w2_p_ptr, w2_o_ptr, w2_expert_bytes, w2_max_gpe,
                topk_ids_i32.data_ptr<int32_t>(),
                num_experts,
                w13_y_ptr, w2_y_ptr, pdl);
        } else {
            quasar::csf::launch_pdl(
                stream, grid, block, pdl,
                quasar::csf::csf_scatter_topk_pair_general_kernel<32>,
                w13_p_ptr, w13_o_ptr, w13_expert_bytes, w13_max_gpe,
                w2_p_ptr, w2_o_ptr, w2_expert_bytes, w2_max_gpe,
                topk_ids_i32.data_ptr<int32_t>(),
                num_experts,
                w13_y_ptr, w2_y_ptr, pdl);
        }
    }
}

void qf_csf_scatter_topk_experts(
        const at::Tensor& payload_u8,
        const at::Tensor& group_offsets_i32,
        const at::Tensor& topk_ids_i32,
        int64_t num_experts,
        int64_t expert_bytes,
        int64_t group_size,
        const at::Tensor& out_u8,
        bool pdl) {
    qf_csf_scatter_topk_experts_pair(
        payload_u8,
        group_offsets_i32,
        expert_bytes,
        payload_u8,
        group_offsets_i32,
        0,
        topk_ids_i32,
        num_experts,
        group_size,
        out_u8,
        out_u8,
        pdl);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_csf_encode_nvfp4_16x4(
        const at::Tensor& scales_128x4_u8,
        int64_t num_experts,
        int64_t n_rows,
        int64_t k_sf_cols) {
    TORCH_CHECK(scales_128x4_u8.is_cuda(),
                "qf_csf_encode_nvfp4_16x4: scales_128x4_u8 must be a CUDA tensor");
    TORCH_CHECK(scales_128x4_u8.element_size() == 1,
                "qf_csf_encode_nvfp4_16x4: scales_128x4_u8 must be a 1-byte dtype (uint8 or float8_e4m3fn)");
    TORCH_CHECK(num_experts >= 0 && n_rows > 0 && k_sf_cols > 0,
                "qf_csf_encode_nvfp4_16x4: invalid dimensions");
    TORCH_CHECK((n_rows % 128) == 0 && (k_sf_cols % 4) == 0,
                "qf_csf_encode_nvfp4_16x4: n_rows (", n_rows,
                ") must be a multiple of 128 and k_sf_cols (", k_sf_cols,
                ") must be a multiple of 4");
    TORCH_CHECK(scales_128x4_u8.numel() == num_experts * n_rows * k_sf_cols,
                "qf_csf_encode_nvfp4_16x4: numel (", scales_128x4_u8.numel(),
                ") must equal num_experts * n_rows * k_sf_cols (",
                num_experts * n_rows * k_sf_cols, ")");

    at::Tensor contig =
        scales_128x4_u8.is_contiguous() ? scales_128x4_u8 : scales_128x4_u8.contiguous();
    return quasar::csf::encode_nvfp4_16x4_impl(contig, num_experts, n_rows, k_sf_cols);
}

at::Tensor qf_csf_decode_nvfp4_16x4_to_128x4(
        const at::Tensor& payload_u8,
        const at::Tensor& group_offsets_i32,
        int64_t num_experts,
        int64_t n_rows,
        int64_t k_sf_cols,
        const c10::optional<at::Tensor>& out,
        bool pdl) {
    TORCH_CHECK(payload_u8.is_cuda() && group_offsets_i32.is_cuda(),
                "qf_csf_decode_nvfp4_16x4_to_128x4: CUDA tensors required");
    TORCH_CHECK(payload_u8.device() == group_offsets_i32.device(),
                "qf_csf_decode_nvfp4_16x4_to_128x4: device mismatch");
    TORCH_CHECK(payload_u8.dim() == 1 && payload_u8.scalar_type() == at::kByte &&
                    payload_u8.is_contiguous(),
                "qf_csf_decode_nvfp4_16x4_to_128x4: payload_u8 must be contiguous 1D uint8");
    TORCH_CHECK(group_offsets_i32.dim() == 1 && group_offsets_i32.scalar_type() == at::kInt &&
                    group_offsets_i32.is_contiguous(),
                "qf_csf_decode_nvfp4_16x4_to_128x4: group_offsets_i32 must be contiguous 1D int32");
    TORCH_CHECK(num_experts >= 0 && n_rows > 0 && k_sf_cols > 0,
                "qf_csf_decode_nvfp4_16x4_to_128x4: invalid dimensions");
    TORCH_CHECK((n_rows % 128) == 0 && (k_sf_cols % 4) == 0,
                "qf_csf_decode_nvfp4_16x4_to_128x4: n_rows must be multiple of 128 and k_sf_cols multiple of 4");

    const int64_t total_elems = num_experts * n_rows * k_sf_cols;
    const int64_t num_groups = total_elems / 64;
    TORCH_CHECK(group_offsets_i32.size(0) == num_groups + 1,
                "qf_csf_decode_nvfp4_16x4_to_128x4: expected group_offsets length ",
                num_groups + 1, ", got ", group_offsets_i32.size(0));

    at::Tensor y;
    if (out.has_value() && out.value().defined()) {
        y = out.value();
        TORCH_CHECK(y.is_cuda() && y.device() == payload_u8.device(),
                    "qf_csf_decode_nvfp4_16x4_to_128x4: out device mismatch");
        TORCH_CHECK(y.element_size() == 1 && y.is_contiguous(),
                    "qf_csf_decode_nvfp4_16x4_to_128x4: out must be contiguous 1-byte tensor");
        TORCH_CHECK(y.numel() == total_elems,
                    "qf_csf_decode_nvfp4_16x4_to_128x4: out numel (", y.numel(),
                    ") must equal total_elems (", total_elems, ")");
    } else {
        y = at::empty({num_experts, n_rows, k_sf_cols}, payload_u8.options().dtype(at::kByte));
    }

    if (total_elems == 0) {
        return y;
    }

    c10::cuda::CUDAGuard const guard(payload_u8.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid = quasar::csf::compute_grid(num_groups);
    const dim3 block(quasar::csf::kThreadsPerCta);
    const int32_t n16_total = static_cast<int32_t>(n_rows / 16);
    const int32_t kq = static_cast<int32_t>(k_sf_cols / 4);
    const int64_t expert_bytes = n_rows * k_sf_cols;

    quasar::csf::launch_pdl(
        stream, grid, block, pdl,
        quasar::csf::csf_decode_nvfp4_16x4_to_128x4_kernel,
        payload_u8.data_ptr<uint8_t>(),
        group_offsets_i32.data_ptr<int32_t>(),
        n16_total,
        kq,
        expert_bytes,
        num_groups,
        reinterpret_cast<uint8_t*>(y.data_ptr()),
        pdl);
    return y;
}

std::tuple<at::Tensor, at::Tensor> qf_csf_decode_scales_pair(
        const at::Tensor& w1_payload_u8,
        const at::Tensor& w1_group_offsets_i32,
        int64_t w1_total_elems,
        const at::Tensor& w2_payload_u8,
        const at::Tensor& w2_group_offsets_i32,
        int64_t w2_total_elems,
        int64_t group_size,
        const c10::optional<at::Tensor>& w1_out,
        const c10::optional<at::Tensor>& w2_out,
        bool pdl) {
    TORCH_CHECK(w1_payload_u8.is_cuda() && w1_group_offsets_i32.is_cuda() &&
                    w2_payload_u8.is_cuda() && w2_group_offsets_i32.is_cuda(),
                "qf_csf_decode_scales_pair: CUDA tensors required");
    const auto dev = w1_payload_u8.device();
    TORCH_CHECK(w1_group_offsets_i32.device() == dev && w2_payload_u8.device() == dev &&
                    w2_group_offsets_i32.device() == dev,
                "qf_csf_decode_scales_pair: device mismatch");
    TORCH_CHECK(w1_payload_u8.dim() == 1 && w1_payload_u8.scalar_type() == at::kByte &&
                    w1_payload_u8.is_contiguous() &&
                    w2_payload_u8.dim() == 1 && w2_payload_u8.scalar_type() == at::kByte &&
                    w2_payload_u8.is_contiguous(),
                "qf_csf_decode_scales_pair: payloads must be contiguous 1D uint8");
    TORCH_CHECK(w1_group_offsets_i32.dim() == 1 && w1_group_offsets_i32.scalar_type() == at::kInt &&
                    w1_group_offsets_i32.is_contiguous() &&
                    w2_group_offsets_i32.dim() == 1 && w2_group_offsets_i32.scalar_type() == at::kInt &&
                    w2_group_offsets_i32.is_contiguous(),
                "qf_csf_decode_scales_pair: group_offsets must be contiguous 1D int32");
    TORCH_CHECK(w1_total_elems >= 0 && w2_total_elems >= 0,
                "qf_csf_decode_scales_pair: total_elems must be non-negative");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "qf_csf_decode_scales_pair: group_size must be 32 or 64, got ", group_size);

    const int64_t w1_groups =
        (w1_total_elems == 0) ? 0 : (w1_total_elems + group_size - 1) / group_size;
    const int64_t w2_groups =
        (w2_total_elems == 0) ? 0 : (w2_total_elems + group_size - 1) / group_size;
    TORCH_CHECK(w1_group_offsets_i32.size(0) == w1_groups + 1,
                "qf_csf_decode_scales_pair: w1_group_offsets length mismatch");
    TORCH_CHECK(w2_group_offsets_i32.size(0) == w2_groups + 1,
                "qf_csf_decode_scales_pair: w2_group_offsets length mismatch");

    auto opts_u8 = w1_payload_u8.options().dtype(at::kByte);
    at::Tensor y1;
    if (w1_out.has_value() && w1_out.value().defined()) {
        y1 = w1_out.value();
        TORCH_CHECK(y1.is_cuda() && y1.device() == dev && y1.element_size() == 1 &&
                        y1.is_contiguous() && y1.numel() >= w1_total_elems,
                    "qf_csf_decode_scales_pair: invalid w1_out");
    } else {
        y1 = at::empty({w1_total_elems}, opts_u8);
    }

    at::Tensor y2;
    if (w2_out.has_value() && w2_out.value().defined()) {
        y2 = w2_out.value();
        TORCH_CHECK(y2.is_cuda() && y2.device() == dev && y2.element_size() == 1 &&
                        y2.is_contiguous() && y2.numel() >= w2_total_elems,
                    "qf_csf_decode_scales_pair: invalid w2_out");
    } else {
        y2 = at::empty({w2_total_elems}, opts_u8);
    }

    const int64_t total_groups = w1_groups + w2_groups;
    if (total_groups == 0) {
        return std::make_tuple(y1, y2);
    }

    c10::cuda::CUDAGuard const guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid = quasar::csf::compute_grid(total_groups);
    const dim3 block(quasar::csf::kThreadsPerCta);

    if (group_size == 64) {
        quasar::csf::launch_pdl(
            stream, grid, block, pdl,
            quasar::csf::csf_decode_groups_pair_kernel<64>,
            w1_payload_u8.data_ptr<uint8_t>(),
            w1_group_offsets_i32.data_ptr<int32_t>(),
            w1_total_elems,
            w1_groups,
            reinterpret_cast<uint8_t*>(y1.data_ptr()),
            w2_payload_u8.data_ptr<uint8_t>(),
            w2_group_offsets_i32.data_ptr<int32_t>(),
            w2_total_elems,
            w2_groups,
            reinterpret_cast<uint8_t*>(y2.data_ptr()),
            pdl);
    } else {
        quasar::csf::launch_pdl(
            stream, grid, block, pdl,
            quasar::csf::csf_decode_groups_pair_kernel<32>,
            w1_payload_u8.data_ptr<uint8_t>(),
            w1_group_offsets_i32.data_ptr<int32_t>(),
            w1_total_elems,
            w1_groups,
            reinterpret_cast<uint8_t*>(y1.data_ptr()),
            w2_payload_u8.data_ptr<uint8_t>(),
            w2_group_offsets_i32.data_ptr<int32_t>(),
            w2_total_elems,
            w2_groups,
            reinterpret_cast<uint8_t*>(y2.data_ptr()),
            pdl);
    }
    return std::make_tuple(y1, y2);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_csf_fw4_encode_scales(
        const at::Tensor& scales_u8) {
    TORCH_CHECK(scales_u8.is_cuda(), "qf_csf_fw4_encode_scales: scales_u8 must be a CUDA tensor");
    TORCH_CHECK(scales_u8.element_size() == 1,
                "qf_csf_fw4_encode_scales: scales_u8 must be a 1-byte dtype");
    TORCH_CHECK(scales_u8.dim() >= 1, "qf_csf_fw4_encode_scales: scales_u8 must have dim >= 1");

    at::Tensor contig = scales_u8.is_contiguous() ? scales_u8 : scales_u8.contiguous();
    const int64_t num_cols = contig.size(-1);
    const int64_t num_rows = (num_cols > 0) ? (contig.numel() / num_cols) : 0;
    return quasar::csf::fw4_encode_impl(contig, num_rows, num_cols);
}

at::Tensor qf_csf_fw4_decode_scales(
        const at::Tensor& fw4_slots,
        const at::Tensor& overflow_raw,
        int64_t num_rows,
        int64_t num_cols,
        const c10::optional<at::Tensor>& out,
        bool pdl) {
    TORCH_CHECK(fw4_slots.is_cuda() && overflow_raw.is_cuda(),
                "qf_csf_fw4_decode_scales: CUDA tensors required");
    TORCH_CHECK(fw4_slots.device() == overflow_raw.device(),
                "qf_csf_fw4_decode_scales: device mismatch");
    TORCH_CHECK(fw4_slots.element_size() == 4 && fw4_slots.is_contiguous(),
                "qf_csf_fw4_decode_scales: fw4_slots must be contiguous 4-byte words");
    TORCH_CHECK(overflow_raw.element_size() == 1 && overflow_raw.is_contiguous(),
                "qf_csf_fw4_decode_scales: overflow_raw must be contiguous 1-byte tensor");
    TORCH_CHECK(num_rows >= 0 && num_cols >= 0,
                "qf_csf_fw4_decode_scales: num_rows and num_cols must be non-negative");

    const int64_t total_elems = num_rows * num_cols;
    const int64_t num_groups =
        (total_elems == 0) ? 0
                           : (total_elems + quasar::csf::kCsfFw4GroupSize - 1) /
                                 quasar::csf::kCsfFw4GroupSize;
    TORCH_CHECK(fw4_slots.numel() == num_groups * quasar::csf::kCsfFw4SlotWords,
                "qf_csf_fw4_decode_scales: expected fw4_slots numel ",
                num_groups * quasar::csf::kCsfFw4SlotWords, ", got ", fw4_slots.numel());
    TORCH_CHECK((overflow_raw.numel() % quasar::csf::kCsfFw4GroupSize) == 0,
                "qf_csf_fw4_decode_scales: overflow_raw numel must be multiple of 64");

    at::Tensor y;
    if (out.has_value() && out.value().defined()) {
        y = out.value();
        TORCH_CHECK(y.is_cuda() && y.device() == fw4_slots.device(),
                    "qf_csf_fw4_decode_scales: out device mismatch");
        TORCH_CHECK(y.element_size() == 1 && y.is_contiguous(),
                    "qf_csf_fw4_decode_scales: out must be contiguous 1-byte tensor");
        TORCH_CHECK(y.numel() == total_elems,
                    "qf_csf_fw4_decode_scales: out numel (", y.numel(),
                    ") must equal num_rows * num_cols (", total_elems, ")");
    } else {
        y = at::empty({num_rows, num_cols}, fw4_slots.options().dtype(at::kByte));
    }

    if (total_elems == 0) {
        return y;
    }

    c10::cuda::CUDAGuard const guard(fw4_slots.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid = quasar::csf::compute_grid(num_groups);
    const dim3 block(quasar::csf::kThreadsPerCta);
    const uint8_t* ov_ptr =
        (overflow_raw.numel() > 0) ? reinterpret_cast<const uint8_t*>(overflow_raw.data_ptr())
                                   : nullptr;

    quasar::csf::launch_pdl(
        stream, grid, block, pdl,
        quasar::csf::csf_fw4_decode_groups_kernel,
        reinterpret_cast<const uint32_t*>(fw4_slots.data_ptr()),
        ov_ptr,
        total_elems,
        num_groups,
        reinterpret_cast<uint8_t*>(y.data_ptr()),
        pdl);
    return y;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_csf_fw4_encode_nvfp4_16x4(
        const at::Tensor& scales_128x4_u8,
        int64_t num_experts,
        int64_t n_rows,
        int64_t k_sf_cols) {
    TORCH_CHECK(scales_128x4_u8.is_cuda(),
                "qf_csf_fw4_encode_nvfp4_16x4: scales_128x4_u8 must be a CUDA tensor");
    TORCH_CHECK(scales_128x4_u8.element_size() == 1,
                "qf_csf_fw4_encode_nvfp4_16x4: scales_128x4_u8 must be a 1-byte dtype");
    TORCH_CHECK(num_experts >= 0 && n_rows > 0 && k_sf_cols > 0,
                "qf_csf_fw4_encode_nvfp4_16x4: invalid dimensions");
    TORCH_CHECK((n_rows % 128) == 0 && (k_sf_cols % 4) == 0,
                "qf_csf_fw4_encode_nvfp4_16x4: n_rows must be multiple of 128 and k_sf_cols multiple of 4");
    TORCH_CHECK(scales_128x4_u8.numel() == num_experts * n_rows * k_sf_cols,
                "qf_csf_fw4_encode_nvfp4_16x4: numel mismatch");

    at::Tensor contig =
        scales_128x4_u8.is_contiguous() ? scales_128x4_u8 : scales_128x4_u8.contiguous();
    return quasar::csf::fw4_encode_nvfp4_16x4_impl(contig, num_experts, n_rows, k_sf_cols);
}

at::Tensor qf_csf_fw4_decode_nvfp4_16x4_to_128x4(
        const at::Tensor& fw4_slots,
        const at::Tensor& overflow_raw,
        int64_t num_experts,
        int64_t n_rows,
        int64_t k_sf_cols,
        const c10::optional<at::Tensor>& out,
        bool pdl) {
    TORCH_CHECK(fw4_slots.is_cuda() && overflow_raw.is_cuda(),
                "qf_csf_fw4_decode_nvfp4_16x4_to_128x4: CUDA tensors required");
    TORCH_CHECK(fw4_slots.device() == overflow_raw.device(),
                "qf_csf_fw4_decode_nvfp4_16x4_to_128x4: device mismatch");
    TORCH_CHECK(fw4_slots.element_size() == 4 && fw4_slots.is_contiguous(),
                "qf_csf_fw4_decode_nvfp4_16x4_to_128x4: fw4_slots must be contiguous 4-byte words");
    TORCH_CHECK(overflow_raw.element_size() == 1 && overflow_raw.is_contiguous(),
                "qf_csf_fw4_decode_nvfp4_16x4_to_128x4: overflow_raw must be contiguous 1-byte tensor");
    TORCH_CHECK(num_experts >= 0 && n_rows > 0 && k_sf_cols > 0,
                "qf_csf_fw4_decode_nvfp4_16x4_to_128x4: invalid dimensions");
    TORCH_CHECK((n_rows % 128) == 0 && (k_sf_cols % 4) == 0,
                "qf_csf_fw4_decode_nvfp4_16x4_to_128x4: n_rows must be multiple of 128 and k_sf_cols multiple of 4");

    const int64_t total_elems = num_experts * n_rows * k_sf_cols;
    const int64_t num_groups = total_elems / quasar::csf::kCsfFw4GroupSize;
    TORCH_CHECK(fw4_slots.numel() == num_groups * quasar::csf::kCsfFw4SlotWords,
                "qf_csf_fw4_decode_nvfp4_16x4_to_128x4: fw4_slots numel mismatch");

    at::Tensor y;
    if (out.has_value() && out.value().defined()) {
        y = out.value();
        TORCH_CHECK(y.is_cuda() && y.device() == fw4_slots.device() &&
                        y.element_size() == 1 && y.is_contiguous() && y.numel() == total_elems,
                    "qf_csf_fw4_decode_nvfp4_16x4_to_128x4: invalid out tensor");
    } else {
        y = at::empty({num_experts, n_rows, k_sf_cols}, fw4_slots.options().dtype(at::kByte));
    }

    if (total_elems == 0) {
        return y;
    }

    c10::cuda::CUDAGuard const guard(fw4_slots.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid = quasar::csf::compute_grid(num_groups);
    const dim3 block(quasar::csf::kThreadsPerCta);
    const int32_t n16_total = static_cast<int32_t>(n_rows / 16);
    const int32_t kq = static_cast<int32_t>(k_sf_cols / 4);
    const int64_t expert_bytes = n_rows * k_sf_cols;
    const uint8_t* ov_ptr =
        (overflow_raw.numel() > 0) ? reinterpret_cast<const uint8_t*>(overflow_raw.data_ptr())
                                   : nullptr;

    quasar::csf::launch_pdl(
        stream, grid, block, pdl,
        quasar::csf::csf_fw4_decode_nvfp4_16x4_to_128x4_kernel,
        reinterpret_cast<const uint32_t*>(fw4_slots.data_ptr()),
        ov_ptr,
        n16_total,
        kq,
        expert_bytes,
        num_groups,
        reinterpret_cast<uint8_t*>(y.data_ptr()),
        pdl);
    return y;
}

void qf_csf_fw4_scatter_topk_experts_pair(
        const at::Tensor& w13_slots,
        const at::Tensor& w13_overflow,
        int64_t w13_expert_bytes,
        const at::Tensor& w2_slots,
        const at::Tensor& w2_overflow,
        int64_t w2_expert_bytes,
        const at::Tensor& topk_ids_i32,
        int64_t num_experts,
        const at::Tensor& w13_out_u8,
        const at::Tensor& w2_out_u8,
        bool pdl) {
    TORCH_CHECK(topk_ids_i32.is_cuda() && topk_ids_i32.scalar_type() == at::kInt &&
                    topk_ids_i32.is_contiguous(),
                "qf_csf_fw4_scatter_topk_experts_pair: topk_ids_i32 must be contiguous CUDA int32");
    TORCH_CHECK(num_experts > 0 && w13_expert_bytes >= 0 && w2_expert_bytes >= 0,
                "qf_csf_fw4_scatter_topk_experts_pair: invalid num_experts or expert_bytes");

    const int64_t num_slots = topk_ids_i32.numel();
    if (num_slots == 0 || (w13_expert_bytes == 0 && w2_expert_bytes == 0)) {
        return;
    }
    TORCH_CHECK(num_slots <= 65535,
                "qf_csf_fw4_scatter_topk_experts_pair: num_slots exceeds grid.y cap (65535)");

    const auto dev = topk_ids_i32.device();
    constexpr int64_t kG = quasar::csf::kCsfFw4GroupSize;
    constexpr int64_t kW = quasar::csf::kCsfFw4SlotWords;

    const uint32_t* w13_s_ptr = nullptr;
    const uint8_t* w13_ov_ptr = nullptr;
    uint8_t* w13_y_ptr = nullptr;
    if (w13_expert_bytes > 0) {
        const int64_t w13_groups = (num_experts * w13_expert_bytes + kG - 1) / kG;
        TORCH_CHECK(w13_slots.is_cuda() && w13_slots.device() == dev &&
                        w13_slots.element_size() == 4 && w13_slots.is_contiguous() &&
                        w13_slots.numel() == w13_groups * kW,
                    "qf_csf_fw4_scatter_topk_experts_pair: invalid w13_slots");
        TORCH_CHECK(w13_overflow.is_cuda() && w13_overflow.device() == dev &&
                        w13_overflow.element_size() == 1 && w13_overflow.is_contiguous(),
                    "qf_csf_fw4_scatter_topk_experts_pair: invalid w13_overflow");
        TORCH_CHECK(w13_out_u8.is_cuda() && w13_out_u8.device() == dev &&
                        w13_out_u8.element_size() == 1 && w13_out_u8.is_contiguous() &&
                        w13_out_u8.numel() >= num_experts * w13_expert_bytes,
                    "qf_csf_fw4_scatter_topk_experts_pair: invalid w13_out_u8");
        w13_s_ptr = reinterpret_cast<const uint32_t*>(w13_slots.data_ptr());
        w13_ov_ptr = (w13_overflow.numel() > 0)
            ? reinterpret_cast<const uint8_t*>(w13_overflow.data_ptr())
            : nullptr;
        w13_y_ptr = reinterpret_cast<uint8_t*>(w13_out_u8.data_ptr());
    }

    const uint32_t* w2_s_ptr = nullptr;
    const uint8_t* w2_ov_ptr = nullptr;
    uint8_t* w2_y_ptr = nullptr;
    if (w2_expert_bytes > 0) {
        const int64_t w2_groups = (num_experts * w2_expert_bytes + kG - 1) / kG;
        TORCH_CHECK(w2_slots.is_cuda() && w2_slots.device() == dev &&
                        w2_slots.element_size() == 4 && w2_slots.is_contiguous() &&
                        w2_slots.numel() == w2_groups * kW,
                    "qf_csf_fw4_scatter_topk_experts_pair: invalid w2_slots");
        TORCH_CHECK(w2_overflow.is_cuda() && w2_overflow.device() == dev &&
                        w2_overflow.element_size() == 1 && w2_overflow.is_contiguous(),
                    "qf_csf_fw4_scatter_topk_experts_pair: invalid w2_overflow");
        TORCH_CHECK(w2_out_u8.is_cuda() && w2_out_u8.device() == dev &&
                        w2_out_u8.element_size() == 1 && w2_out_u8.is_contiguous() &&
                        w2_out_u8.numel() >= num_experts * w2_expert_bytes,
                    "qf_csf_fw4_scatter_topk_experts_pair: invalid w2_out_u8");
        w2_s_ptr = reinterpret_cast<const uint32_t*>(w2_slots.data_ptr());
        w2_ov_ptr = (w2_overflow.numel() > 0)
            ? reinterpret_cast<const uint8_t*>(w2_overflow.data_ptr())
            : nullptr;
        w2_y_ptr = reinterpret_cast<uint8_t*>(w2_out_u8.data_ptr());
    }

    c10::cuda::CUDAGuard const guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 block(quasar::csf::kThreadsPerCta);

    const bool aligned =
        ((w13_expert_bytes % kG) == 0) &&
        ((w2_expert_bytes % kG) == 0) &&
        (w13_y_ptr == nullptr || (reinterpret_cast<uintptr_t>(w13_y_ptr) & 3u) == 0u) &&
        (w2_y_ptr == nullptr || (reinterpret_cast<uintptr_t>(w2_y_ptr) & 3u) == 0u);

    if (aligned) {
        const int64_t w13_gpe = w13_expert_bytes / kG;
        const int64_t w2_gpe = w2_expert_bytes / kG;
        const dim3 grid = quasar::csf::compute_scatter_grid(w13_gpe + w2_gpe, num_slots);
        quasar::csf::launch_pdl(
            stream, grid, block, pdl,
            quasar::csf::csf_fw4_scatter_topk_pair_aligned_kernel,
            w13_s_ptr, w13_ov_ptr, w13_gpe,
            w2_s_ptr, w2_ov_ptr, w2_gpe,
            topk_ids_i32.data_ptr<int32_t>(),
            num_experts,
            w13_y_ptr, w2_y_ptr, pdl);
    } else {
        const int64_t w13_max_gpe =
            (w13_expert_bytes > 0) ? ((w13_expert_bytes + kG - 1) / kG + 1) : 0;
        const int64_t w2_max_gpe =
            (w2_expert_bytes > 0) ? ((w2_expert_bytes + kG - 1) / kG + 1) : 0;
        const dim3 grid = quasar::csf::compute_scatter_grid(w13_max_gpe + w2_max_gpe, num_slots);
        quasar::csf::launch_pdl(
            stream, grid, block, pdl,
            quasar::csf::csf_fw4_scatter_topk_pair_general_kernel,
            w13_s_ptr, w13_ov_ptr, w13_expert_bytes, w13_max_gpe,
            w2_s_ptr, w2_ov_ptr, w2_expert_bytes, w2_max_gpe,
            topk_ids_i32.data_ptr<int32_t>(),
            num_experts,
            w13_y_ptr, w2_y_ptr, pdl);
    }
}

void qf_csf_fw4_scatter_topk_nvfp4_16x4_pair(
        const at::Tensor& w13_slots,
        const at::Tensor& w13_overflow,
        int64_t w13_n_rows,
        int64_t w13_k_sf_cols,
        const at::Tensor& w2_slots,
        const at::Tensor& w2_overflow,
        int64_t w2_n_rows,
        int64_t w2_k_sf_cols,
        const at::Tensor& topk_ids_i32,
        int64_t num_experts,
        const at::Tensor& w13_out_u8,
        const at::Tensor& w2_out_u8,
        bool pdl) {
    TORCH_CHECK(topk_ids_i32.is_cuda() && topk_ids_i32.scalar_type() == at::kInt &&
                    topk_ids_i32.is_contiguous(),
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: topk_ids_i32 must be contiguous CUDA int32");
    TORCH_CHECK(num_experts > 0 && w13_n_rows > 0 && w13_k_sf_cols > 0 &&
                    w2_n_rows > 0 && w2_k_sf_cols > 0,
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: invalid dimensions");
    TORCH_CHECK((w13_n_rows % 128) == 0 && (w13_k_sf_cols % 4) == 0 &&
                    (w2_n_rows % 128) == 0 && (w2_k_sf_cols % 4) == 0,
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: n_rows must be %128==0 and k_sf_cols %4==0");

    const int64_t num_slots = topk_ids_i32.numel();
    if (num_slots == 0) {
        return;
    }
    TORCH_CHECK(num_slots <= 65535,
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: num_slots exceeds grid.y cap (65535)");

    const auto dev = topk_ids_i32.device();
    constexpr int64_t kG = quasar::csf::kCsfFw4GroupSize;
    constexpr int64_t kW = quasar::csf::kCsfFw4SlotWords;
    const int64_t w13_expert_bytes = w13_n_rows * w13_k_sf_cols;
    const int64_t w2_expert_bytes = w2_n_rows * w2_k_sf_cols;
    const int64_t w13_groups = (num_experts * w13_expert_bytes) / kG;
    const int64_t w2_groups = (num_experts * w2_expert_bytes) / kG;

    TORCH_CHECK(w13_slots.is_cuda() && w13_slots.device() == dev &&
                    w13_slots.element_size() == 4 && w13_slots.is_contiguous() &&
                    w13_slots.numel() == w13_groups * kW,
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: invalid w13_slots");
    TORCH_CHECK(w13_overflow.is_cuda() && w13_overflow.device() == dev &&
                    w13_overflow.element_size() == 1 && w13_overflow.is_contiguous(),
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: invalid w13_overflow");
    TORCH_CHECK(w2_slots.is_cuda() && w2_slots.device() == dev &&
                    w2_slots.element_size() == 4 && w2_slots.is_contiguous() &&
                    w2_slots.numel() == w2_groups * kW,
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: invalid w2_slots");
    TORCH_CHECK(w2_overflow.is_cuda() && w2_overflow.device() == dev &&
                    w2_overflow.element_size() == 1 && w2_overflow.is_contiguous(),
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: invalid w2_overflow");
    TORCH_CHECK(w13_out_u8.is_cuda() && w13_out_u8.device() == dev &&
                    w13_out_u8.element_size() == 1 && w13_out_u8.is_contiguous() &&
                    w13_out_u8.numel() >= num_experts * w13_expert_bytes,
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: invalid w13_out_u8");
    TORCH_CHECK(w2_out_u8.is_cuda() && w2_out_u8.device() == dev &&
                    w2_out_u8.element_size() == 1 && w2_out_u8.is_contiguous() &&
                    w2_out_u8.numel() >= num_experts * w2_expert_bytes,
                "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair: invalid w2_out_u8");

    c10::cuda::CUDAGuard const guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const dim3 block(quasar::csf::kThreadsPerCta);
    const int32_t w13_n16 = static_cast<int32_t>(w13_n_rows / 16);
    const int32_t w13_kq = static_cast<int32_t>(w13_k_sf_cols / 4);
    const int32_t w2_n16 = static_cast<int32_t>(w2_n_rows / 16);
    const int32_t w2_kq = static_cast<int32_t>(w2_k_sf_cols / 4);
    const int64_t gpe_sum =
        static_cast<int64_t>(w13_n16) * w13_kq + static_cast<int64_t>(w2_n16) * w2_kq;
    const dim3 grid = quasar::csf::compute_scatter_grid(gpe_sum, num_slots);

    const uint8_t* w13_ov_ptr = (w13_overflow.numel() > 0)
        ? reinterpret_cast<const uint8_t*>(w13_overflow.data_ptr())
        : nullptr;
    const uint8_t* w2_ov_ptr = (w2_overflow.numel() > 0)
        ? reinterpret_cast<const uint8_t*>(w2_overflow.data_ptr())
        : nullptr;

    quasar::csf::launch_pdl(
        stream, grid, block, pdl,
        quasar::csf::csf_fw4_scatter_topk_nvfp4_16x4_pair_kernel,
        reinterpret_cast<const uint32_t*>(w13_slots.data_ptr()),
        w13_ov_ptr,
        w13_n16,
        w13_kq,
        w13_expert_bytes,
        reinterpret_cast<const uint32_t*>(w2_slots.data_ptr()),
        w2_ov_ptr,
        w2_n16,
        w2_kq,
        w2_expert_bytes,
        topk_ids_i32.data_ptr<int32_t>(),
        num_experts,
        reinterpret_cast<uint8_t*>(w13_out_u8.data_ptr()),
        reinterpret_cast<uint8_t*>(w2_out_u8.data_ptr()),
        pdl);
}
