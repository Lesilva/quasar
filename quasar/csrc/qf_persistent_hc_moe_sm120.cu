// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 (GB202) Single-Launch Persistent Post-Attention NVFP4 MoE Megakernel
// Targets:
//   - Qwen4-35B-A3B-NVFP4   (`H = 2048, I = 512, E = 256, K = 8,  M = 1..128`)
//   - Agent-Venus-125B-NVFP4 (`H = 2560, I = 640, E = 512, K = 10, M = 1..128`)
//
// Execution Contract:
//   - `__launch_bounds__(128, 3)`: 3 CTAs/SM x 128 threads = 564 persistent CTAs on GB202 (188 SMs)
//   - Static + dynamic SMEM <= 32,768 B (verified via static_assert; actual union peak ~5.6 KiB)
//   - Runtime occupancy guard via query_persistent_ctas() (deadlock-free under Green Contexts)
//   - ZERO extra weight VRAM: consumes resident Quasar / FlashInfer NVFP4 `w13/w13_sf/w2/w2_sf`,
//     BF16 `gate_w`, optional BF16 `shared_gate_w`, and optional BF16 or Rowwise-FP8
//     `shared_gate_up_w` / `shared_down_w` in-place
//   - 100% CUDA-Graph & SM120 PDL safe across unlimited replays (zero host memset between replays,
//     deterministic canonical top-k FP32 reduction order with zero BF16 atomic race)
//
// Dual-Regime Persistent DAG (replaces 7-13 separate launches -> 1 launch):
//   - `kSmallM = true` (`M = 1..4`):
//       * Zero-split-K 256-CTA Router GEMV (L2::evict_first v8, 0 router_partials, 0 splitk barrier)
//         || inline pre-unpacked DP4A activation quant (`x -> a_i8, a_sf_f32`) || SharedGate dot
//         || optional Fused Shared Expert `gate_up + SwiGLU` (100% concurrent in Wave 0!)
//       * Static Wave-0 (zero dag_cursor contention!) + 2-stage pipelined 256-bit L2::evict_first
//         DP4A FC1 (adaptive 2-way split-K at M=1 Qwen4 -> 512 active CTAs!) + SwiGLU + block-16
//         NVFP4 quant directly to `inter_i8, inter_sf_f32` || optional Shared Expert `down_proj`
//       * ZERO global barrier FC1 -> FC2 (per-expert exp_sense[u]) + 2-stage pipelined 256-bit
//         DP4A FC2 (adaptive 32-row/CTA tiling at M=1 Qwen4 -> 512 active CTAs!)
//       * ZERO Barrier 2: per-`h_tile` `s_last` epilogue (deterministic canonical Top-K FP32 sum
//         + fused `sigmoid(shared_gate) * shared_out` directly into BF16 `out [M, H]`)
//   - `kSmallM = false` (`M = 5..128`):
//       * BF16 m16n8k16 TC Router || NVFP4 Quant X || SharedGate || optional m16n8k16 TC Shared `gate_up+SwiGLU`
//       * Static-Bulk (4-tile/CTA) + Batched-Tail Transposed SM120 `m16n8k64` NVFP4 FC1+SwiGLU+Quant
//         || optional m16n8k16 TC Shared `down_proj` (0 SMEM, 0 warp waste on I=640)
//       * ZERO global barrier FC1 -> FC2 + Static-Bulk + Batched-Tail Transposed `m16n8k64` NVFP4 FC2
//       * ZERO Barrier 2: per-`h_tile` `s_last` canonical Top-K + Shared-Gate epilogue

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "qf_persistent_sync_sm120.cuh"
#include "qf_csf_scales_sm120.cuh"

namespace qf_persistent_hc_moe_impl {

using bf16 = __nv_bfloat16;
using namespace qf_persistent;

constexpr int32_t kHcMaxM = 128;
constexpr int32_t kHcTileM = 16;
constexpr int32_t kHcMaxRoutes = kHcMaxM * kMaxTopK;  // 1280
constexpr int32_t kMaxSupportedH = 2560;
constexpr int32_t kMaxSupportedI = 640;
constexpr int32_t kMaxSupportedE = 512;
constexpr int32_t kHcStreams = 4;
constexpr int32_t kMaxHcRank = kMaxSupportedH / 8;  // 320 (Qwen4=256, Venus=320)
constexpr int32_t kSmallMThreshold = 4;
constexpr int32_t kSmallMaxRoutes = kSmallMThreshold * kMaxTopK;  // 40
constexpr int32_t kMaxRouterNBlocks = kMaxSupportedE / 16;        // 32
constexpr int32_t kMaxRouterSplits = (kMaxSupportedH / 64) / kPersistentWarps;  // 10
constexpr int32_t kMaxFc1SplitKTiles = 256;  // M=1 Qwen4: 8 * 32 = 256

// ============================================================================
// Extended Persistent Sync Header & Route Table for M = 1..128 (<= 1280 routes)
// ============================================================================
struct alignas(128) HcSyncHeader {
    PersistentSyncHeader base;
    SyncSlot hc_exp_cnt[kHcMaxRoutes];    // 1280 x 128B cacheline-isolated FC1->FC2 arrival
    SyncSlot hc_exp_sense[kHcMaxRoutes];  // 1280 x 128B cacheline-isolated FC1->FC2 sense
};

struct alignas(128) HcRouteTable {
    int32_t num_groups;
    int32_t pad0[31];
    int32_t g_expert[kHcMaxRoutes];
    int32_t g_count[kHcMaxRoutes];
    int32_t g_routes[kHcMaxRoutes * kChunkCap];
    int32_t g_toks[kHcMaxRoutes * kChunkCap];
    float g_weights[kHcMaxRoutes * kChunkCap];
};

struct alignas(16) HcRouteGroupSmem {
    int32_t cnt[kMaxExperts];
    int32_t off[kMaxExperts];
    int16_t eid[kHcMaxRoutes];  // E <= 512 (-1 sentinel); 1280 * 2B = 2,560 B (0 SMEM growth!)
    int16_t pos[kHcMaxRoutes];  // pos < kHcMaxRoutes = 1280; 1280 * 2B = 2,560 B (0 SMEM growth!)
    int32_t w_hot[kPersistentWarps];
    int32_t w_cold[kPersistentWarps];
};
static_assert(sizeof(HcRouteGroupSmem) <= 9248,
              "HcRouteGroupSmem must stay <= 9,248 B (0 SMEM growth at kHcMaxM = 128)");

__device__ __forceinline__ uint4 ld_global_nc_v4(void const* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#else
    v = *reinterpret_cast<uint4 const*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ void hc_route_dedup_o1_warp(
        int32_t const* __restrict__ topk_ids,
        float const* __restrict__ topk_weights,
        HcRouteTable* __restrict__ tbl,
        HcRouteGroupSmem& smem,
        int32_t n_routes,
        int32_t K,
        int32_t E) {
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t e = tid; e < E; e += kPersistentThreads) {
        smem.off[e] = -1;
    }
    __syncthreads();

    if (tid < 32) {
        int32_t const lane = tid;
        uint32_t const lt_mask = (1u << lane) - 1u;

        int32_t eid0 = -1;
        float wt0 = 0.0f;
        if (lane < n_routes) {
            int32_t const raw = topk_ids[lane];
            float const w = topk_weights[lane];
            if (static_cast<uint32_t>(raw) < static_cast<uint32_t>(E) && w != 0.0f) {
                eid0 = raw;
                wt0 = w;
            }
        }
        uint32_t const same0 = __match_any_sync(0xFFFFFFFFu, eid0);
        bool const is_leader0 = (eid0 >= 0) && ((same0 & lt_mask) == 0u);
        uint32_t const leaders0 = __ballot_sync(0xFFFFFFFFu, is_leader0);
        int32_t const n_grp0 = __popc(leaders0);
        int32_t const ldr_lane0 = __ffs(same0) - 1;
        int32_t grp0 = __popc(leaders0 & lt_mask);
        grp0 = __shfl_sync(0xFFFFFFFFu, grp0, ldr_lane0);
        int32_t const rank0 = __popc(same0 & lt_mask);
        int32_t const cnt0 = __popc(same0);
        if (is_leader0) {
            smem.off[eid0] = grp0;
            tbl->g_expert[grp0] = eid0;
            tbl->g_count[grp0] = (cnt0 < kChunkCap) ? cnt0 : kChunkCap;
        }
        if (eid0 >= 0 && rank0 < kChunkCap) {
            int32_t const slot = grp0 * kChunkCap + rank0;
            tbl->g_routes[slot] = lane;
            tbl->g_toks[slot] = lane / K;
            tbl->g_weights[slot] = wt0;
        }
        __syncwarp();

        if (n_routes > 32) {
            int32_t const r1 = 32 + lane;
            int32_t eid1 = -1;
            float wt1 = 0.0f;
            if (r1 < n_routes) {
                int32_t const raw = topk_ids[r1];
                float const w = topk_weights[r1];
                if (static_cast<uint32_t>(raw) < static_cast<uint32_t>(E) && w != 0.0f) {
                    eid1 = raw;
                    wt1 = w;
                }
            }
            int32_t const prev_grp = (eid1 >= 0) ? smem.off[eid1] : -1;
            uint32_t const same1 = __match_any_sync(0xFFFFFFFFu, eid1);
            bool const is_pass_ldr1 = (eid1 >= 0) && ((same1 & lt_mask) == 0u);
            bool const is_new_ldr1 = is_pass_ldr1 && (prev_grp < 0);
            uint32_t const new_leaders1 = __ballot_sync(0xFFFFFFFFu, is_new_ldr1);
            int32_t const ldr_lane1 = __ffs(same1) - 1;
            int32_t new_grp1 = n_grp0 + __popc(new_leaders1 & lt_mask);
            new_grp1 = __shfl_sync(0xFFFFFFFFu, new_grp1, ldr_lane1);
            int32_t const grp1 = (prev_grp >= 0) ? prev_grp : new_grp1;
            int32_t const base_cnt = (prev_grp >= 0) ? tbl->g_count[prev_grp] : 0;
            int32_t const rank1 = base_cnt + __popc(same1 & lt_mask);
            int32_t const add_cnt = __popc(same1);
            __syncwarp();
            if (is_pass_ldr1) {
                if (prev_grp < 0) {
                    smem.off[eid1] = grp1;
                    tbl->g_expert[grp1] = eid1;
                }
                int32_t const tot = base_cnt + add_cnt;
                tbl->g_count[grp1] = (tot < kChunkCap) ? tot : kChunkCap;
            }
            if (eid1 >= 0 && rank1 < kChunkCap) {
                int32_t const slot = grp1 * kChunkCap + rank1;
                tbl->g_routes[slot] = r1;
                tbl->g_toks[slot] = r1 / K;
                tbl->g_weights[slot] = wt1;
            }
            if (lane == 0) {
                tbl->num_groups = n_grp0 + __popc(new_leaders1);
            }
        } else {
            if (lane == 0) {
                tbl->num_groups = n_grp0;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void hc_route_group_cta_smem(
        int32_t const* __restrict__ topk_ids,
        float const* __restrict__ topk_weights,
        HcRouteTable* __restrict__ tbl,
        HcRouteGroupSmem& smem,
        int32_t n_routes,
        int32_t K,
        int32_t E) {
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;

    reinterpret_cast<int4*>(smem.cnt)[tid] = make_int4(0, 0, 0, 0);
    __syncthreads();

    for (int32_t r = tid; r < n_routes; r += kPersistentThreads) {
        int32_t const raw = topk_ids[r];
        float const w = topk_weights[r];
        if (static_cast<uint32_t>(raw) < static_cast<uint32_t>(E) && w != 0.0f) {
            smem.eid[r] = static_cast<int16_t>(raw);
            smem.pos[r] = static_cast<int16_t>(atomicAdd(&smem.cnt[raw], 1));
        } else {
            smem.eid[r] = static_cast<int16_t>(-1);
            smem.pos[r] = static_cast<int16_t>(0);
        }
    }
    __syncthreads();

    int32_t const e0 = tid * 4;
    int32_t const c0 = (e0 + 0 < E) ? smem.cnt[e0 + 0] : 0;
    int32_t const c1 = (e0 + 1 < E) ? smem.cnt[e0 + 1] : 0;
    int32_t const c2 = (e0 + 2 < E) ? smem.cnt[e0 + 2] : 0;
    int32_t const c3 = (e0 + 3 < E) ? smem.cnt[e0 + 3] : 0;
    int32_t const cs[4] = {c0, c1, c2, c3};

    int32_t my_hot = 0;
    int32_t my_cold = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (cs[j] >= 4) {
            my_hot += (cs[j] + (kChunkCap - 1)) >> 3;
        } else if (cs[j] > 0) {
            my_cold += 1;
        }
    }

    uint32_t pack = (static_cast<uint32_t>(my_hot) << 16) | static_cast<uint32_t>(my_cold);
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t const v = __shfl_up_sync(0xFFFFFFFFu, pack, d);
        if (lane >= d) pack += v;
    }
    if (lane == 31) {
        smem.w_hot[warp] = static_cast<int32_t>(pack >> 16);
        smem.w_cold[warp] = static_cast<int32_t>(pack & 0xFFFFu);
    }
    __syncthreads();

    int32_t const total_hot = smem.w_hot[0] + smem.w_hot[1] + smem.w_hot[2] + smem.w_hot[3];
    int32_t const total_cold = smem.w_cold[0] + smem.w_cold[1] + smem.w_cold[2] + smem.w_cold[3];

    int32_t h_warp_base = 0;
    int32_t c_warp_base = 0;
    if (warp > 0) { h_warp_base += smem.w_hot[0]; c_warp_base += smem.w_cold[0]; }
    if (warp > 1) { h_warp_base += smem.w_hot[1]; c_warp_base += smem.w_cold[1]; }
    if (warp > 2) { h_warp_base += smem.w_hot[2]; c_warp_base += smem.w_cold[2]; }

    int32_t h_cur = h_warp_base + (static_cast<int32_t>(pack >> 16) - my_hot);
    int32_t c_cur = total_hot + c_warp_base + (static_cast<int32_t>(pack & 0xFFFFu) - my_cold);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int32_t const c = cs[j];
        if (c > 0) {
            int32_t const e = e0 + j;
            int32_t const n_ch = (c + (kChunkCap - 1)) >> 3;
            int32_t const base_u = (c >= 4) ? h_cur : c_cur;
            smem.off[e] = base_u;
            for (int32_t ci = 0; ci < n_ch; ++ci) {
                int32_t const u = base_u + ci;
                int32_t const rem = c - (ci << 3);
                tbl->g_expert[u] = e;
                tbl->g_count[u] = (rem > kChunkCap) ? kChunkCap : rem;
            }
            if (c >= 4) {
                h_cur += n_ch;
            } else {
                c_cur += n_ch;
            }
        }
    }
    if (tid == 0) {
        tbl->num_groups = total_hot + total_cold;
    }
    __syncthreads();

    for (int32_t r = tid; r < n_routes; r += kPersistentThreads) {
        int32_t const e = static_cast<int32_t>(smem.eid[r]);
        if (e >= 0) {
            int32_t const p = static_cast<int32_t>(smem.pos[r]);
            int32_t const u = smem.off[e] + (p >> 3);
            int32_t const s = p & (kChunkCap - 1);
            int32_t const slot = u * kChunkCap + s;
            tbl->g_routes[slot] = r;
            tbl->g_toks[slot] = r / K;
            tbl->g_weights[slot] = topk_weights[r];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void hc_build_route_table(
        int32_t const* __restrict__ topk_ids,
        float const* __restrict__ topk_weights,
        HcRouteTable* __restrict__ tbl,
        HcRouteGroupSmem& smem,
        int32_t M,
        int32_t K,
        int32_t E) {
    int32_t const n_routes = M * K;
    if (n_routes <= 64 && M <= kChunkCap) {
        hc_route_dedup_o1_warp(topk_ids, topk_weights, tbl, smem, n_routes, K, E);
    } else {
        hc_route_group_cta_smem(topk_ids, topk_weights, tbl, smem, n_routes, K, E);
    }
}

// ============================================================================
// L2-Pinned Contiguous Work Scratch (~22.1 MiB <= 24 MiB <= 32 MiB L2 persist window)
// ============================================================================
struct alignas(256) HcMoeWorkScratch {
    HcRouteTable route_tbl;
    float router_partials[kMaxRouterNBlocks * kMaxRouterSplits * kHcMaxM * 16];
    float router_logits[kHcMaxM * kMaxSupportedE];
    int32_t topk_ids[kHcMaxM * kMaxTopK];
    float topk_weights[kHcMaxM * kMaxTopK];
    float shared_gate_out[kHcMaxM];

    // Phase -1 Fused HC_boundary_2 L2-pinned intermediates (ZERO global HBM alloc!)
    alignas(256) bf16 hc_normed[kHcMaxM * kHcStreams * kMaxSupportedH];   // 2.50 MiB
    alignas(256) __half hc_t_buf[kHcMaxM * kMaxHcRank];                   //   80 KiB
    alignas(256) float hc_down_partials[2 * kHcMaxM * kMaxHcRank];        //  320 KiB
    alignas(256) bf16 hc_x_hidden[kHcMaxM * kMaxSupportedH];              //  640 KiB

    // Transposed m16n8k64 TC path (M = 5..128)
    alignas(256) uint8_t a_fp4[kHcMaxRoutes * (kMaxSupportedH / 2)];
    alignas(256) uint8_t a_sf[kHcMaxRoutes * (kMaxSupportedH / 16)];
    alignas(256) uint8_t inter_fp4[kHcMaxRoutes * (kMaxSupportedI / 2)];
    alignas(256) uint8_t inter_sf[kHcMaxRoutes * (kMaxSupportedI / 16)];

    // Pre-unpacked DP4A path (M = 1..4): 0 activation unpack ALU in FC1 & FC2!
    alignas(256) int8_t a_i8[kSmallMaxRoutes * kMaxSupportedH];
    alignas(256) float a_sf_f32[kSmallMaxRoutes * (kMaxSupportedH / 16)];
    alignas(256) int8_t inter_i8[kSmallMaxRoutes * kMaxSupportedI];
    alignas(256) float inter_sf_f32[kSmallMaxRoutes * (kMaxSupportedI / 16)];
    alignas(256) float fc1_splitk_partials[2][kMaxFc1SplitKTiles][32];

    // Weighted FC2 partials
    alignas(256) float fc2_partials[kHcMaxRoutes * kMaxSupportedH];

    // Fused Shared Expert L2-pinned intermediate & output buffers
    alignas(256) bf16 shared_mid[kHcMaxM * kMaxSupportedI];
    alignas(256) bf16 shared_out_buf[kHcMaxM * kMaxSupportedH];
};
static_assert(sizeof(HcMoeWorkScratch) <= 24ull * 1024ull * 1024ull,
              "HcMoeWorkScratch must stay <= 24 MiB (<= 32 MiB SM120 L2 persist window)");

// ============================================================================
// Unioned Per-CTA Shared Memory (Strictly <= 32,768 B for 3 CTAs/SM on GB202)
// ============================================================================
struct alignas(16) HcMoeSmem {
    struct {
        int32_t epoch_tag;
        int32_t task_idx;
        int32_t flag;
        int32_t num_groups;
        float gdot[kPersistentWarps];
    } ctrl;

    union {
        float router_red[kPersistentWarps][kHcTileM][16];      // 4,096 B
        HcRouteGroupSmem route;                                // 9,248 B
        float fc1_red[kPersistentWarps][2][kChunkCap][16];     // 4,096 B
        struct {
            float dot[32][kSmallMThreshold];                   //   512 B
            uint32_t csf_sf[2][2][4][24];                      // 1,536 B (double-buffered 16x4 CSF staging, 0 bank conflicts)
        } dp4a;
        struct {
            float norm_ss[kPersistentWarps];                   //    16 B
            float red[kPersistentWarps][kHcTileM];             //   256 B
            float mix[kHcStreams][kHcTileM][8];                // 2,048 B
        } hc_b;                                                // 2,320 B (<= 9,248 B -> 0 SMEM growth!)
    } stage;
};
static_assert(sizeof(HcMoeSmem) <= kPersistentSmemCapBytes,
              "HcMoeSmem exceeds GB202 3-CTA/SM 32 KiB SMEM limit");

// ============================================================================
// SM120 Native NVFP4 (`mxf4nvf4`) & DP4A Block-Scaled Primitives
// ============================================================================
__device__ __forceinline__ uint8_t to_e4m3(float v, float& back) {
    __nv_fp8_e4m3 const t = __nv_fp8_e4m3(v);
    back = static_cast<float>(t);
    return t.__x;
}

__device__ __forceinline__ uint8_t cvt_e2m1x2_f32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t r;
    asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}"
        : "=h"(r) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    (void)lo; (void)hi;
    return 0;
#endif
}

__device__ __forceinline__ uint2 quant16_u8(
        float const (&v)[16], float gs, uint8_t& sf_code, float& sf_val_out) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float sf_val;
    sf_code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
    sf_val_out = sf_val;
    float const out_scale = (amax != 0.0f && sf_val != 0.0f)
                                ? rcp_approx(sf_val * rcp_approx(gs))
                                : 0.0f;
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t packed = 0u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint8_t const b = cvt_e2m1x2_f32(v[h * 8 + 2 * p] * out_scale,
                                             v[h * 8 + 2 * p + 1] * out_scale);
            packed |= static_cast<uint32_t>(b) << (8 * p);
        }
        w[h] = packed;
    }
    return make_uint2(w[0], w[1]);
}

__device__ __forceinline__ void transpose_4x4(
        uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, int32_t c,
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    int32_t const c0 = c & 1;
    uint32_t const p0 = __shfl_xor_sync(0xFFFFFFFFu, c0 ? x0 : x1, 1);
    uint32_t const p1 = __shfl_xor_sync(0xFFFFFFFFu, c0 ? x2 : x3, 1);
    uint32_t const u0 = c0 ? p0 : x0;
    uint32_t const u1 = c0 ? x1 : p0;
    uint32_t const u2 = c0 ? p1 : x2;
    uint32_t const u3 = c0 ? x3 : p1;
    int32_t const c1 = (c >> 1) & 1;
    uint32_t const q0 = __shfl_xor_sync(0xFFFFFFFFu, c1 ? u0 : u2, 2);
    uint32_t const q1 = __shfl_xor_sync(0xFFFFFFFFu, c1 ? u1 : u3, 2);
    r0 = c1 ? q0 : u0;
    r1 = c1 ? q1 : u1;
    r2 = c1 ? u2 : q0;
    r3 = c1 ? u3 : q1;
}

__device__ __forceinline__ void nvfp4_mma_m16n8k64(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t const zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(zero), "h"(zero),
          "r"(sfb), "h"(zero), "h"(zero));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint8_t const* sf_128x4_row_ptr(
        uint8_t const* sf_expert_base, int32_t sf_k_div4, int32_t r) {
    return sf_expert_base +
           (static_cast<int64_t>(r >> 7) * sf_k_div4) * 512 +
           (r & 31) * 16 +
           ((r >> 5) & 3) * 4;
}

__device__ __forceinline__ int64_t sf_quad_offset(int32_t row, int32_t quad, int32_t kq) {
    return (static_cast<int64_t>(row >> 7) * kq + quad) * 512 +
           (row & 31) * 16 +
           ((row & 127) >> 5) * 4;
}

__device__ __forceinline__ void bf16_mma_chunk64_2mt(
        float (&acc)[2][4],
        u32x8 const& wa,
        u32x8 const& wb,
        uint8_t const* x_base,
        int64_t x_row_bytes,
        int64_t k_off_bytes,
        int32_t group,
        int32_t M) {
#pragma unroll
    for (int32_t mt = 0; mt < 2; ++mt) {
        if (mt * 8 < M) {
            int32_t const tok = min(mt * 8 + group, M - 1);
            u32x8 const xs = ld_global_coherent_v8(
                x_base + static_cast<int64_t>(tok) * x_row_bytes + k_off_bytes);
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

// Quantize a single BF16 row x[src_tok, 0..H-1] into NVFP4 a_fp4 / a_sf (TC path, M=5..16).
template <int32_t H, bool kCoherentX = false>
__device__ __forceinline__ void quant_bf16_row_to_nvfp4(
        bf16 const* __restrict__ x_row,
        float gs,
        uint8_t* __restrict__ dst_fp4,
        uint8_t* __restrict__ dst_sf) {
    constexpr int32_t kNumB = H / 16;  // 128 (Qwen4) or 160 (Venus)
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t b = tid; b < kNumB; b += kPersistentThreads) {
        u32x8 const raw = kCoherentX ? ld_global_coherent_v8(x_row + b * 16)
                                     : ld_global_nc_v8(x_row + b * 16);
        __nv_bfloat162 const* h2 = reinterpret_cast<__nv_bfloat162 const*>(raw.v);
        float v[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 const f = __bfloat1622float2(h2[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
        uint8_t sf_code = 0u;
        float sf_val = 0.0f;
        uint2 const q = quant16_u8(v, gs, sf_code, sf_val);
        *reinterpret_cast<uint2*>(dst_fp4 + b * 8) = q;

        uint32_t const s0 = static_cast<uint32_t>(sf_code);
        uint32_t const s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
        uint32_t const s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
        uint32_t const s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
        if ((b & 3) == 0) {
            uint32_t const s4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            *reinterpret_cast<uint32_t*>(dst_sf + b) = s4;
        }
    }
}

// Quantize a single BF16 row x[src_tok, 0..H-1] directly into pre-unpacked DP4A int8 + float32 sf
// (bit-exact to NVFP4 E2M1 + UE4M3 block-16 quant, ZERO unpack ALU in FC1!).
template <int32_t H, bool kCoherentX = false>
__device__ __forceinline__ void quant_bf16_row_to_dp4a_i8(
        bf16 const* __restrict__ x_row,
        float gs,
        int8_t* __restrict__ dst_i8,
        float* __restrict__ dst_sf_f32) {
    constexpr int32_t kNumB = H / 16;  // 128 (Qwen4) or 160 (Venus)
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t b = tid; b < kNumB; b += kPersistentThreads) {
        u32x8 const raw = kCoherentX ? ld_global_coherent_v8(x_row + b * 16)
                                     : ld_global_nc_v8(x_row + b * 16);
        __nv_bfloat162 const* h2 = reinterpret_cast<__nv_bfloat162 const*>(raw.v);
        float v[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 const f = __bfloat1622float2(h2[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
        uint8_t sf_code = 0u;
        float sf_val = 0.0f;
        uint2 const q = quant16_u8(v, gs, sf_code, sf_val);
        int2 const i0 = fp4x8_to_i8(q.x);
        int2 const i1 = fp4x8_to_i8(q.y);
        *reinterpret_cast<int4*>(dst_i8 + b * 16) = make_int4(i0.x, i0.y, i1.x, i1.y);
        dst_sf_f32[b] = sf_val;
    }
}

// Parallel 4-warp Softmax/Sigmoid + optional bias + Top-K + renormalize over router_logits[M, E].
template <int32_t E, int32_t TOPK>
__device__ __forceinline__ void hc_topk_parallel(
        float const* __restrict__ router_logits,
        void const* __restrict__ correction_bias,
        bool has_bias,
        bool bias_is_bf16,
        int32_t score_func,  // 0 = softmax, 1 = sigmoid
        bool renormalize,
        float routed_scaling_factor,
        int32_t* __restrict__ topk_ids,
        float* __restrict__ topk_weights,
        int32_t M) {
    constexpr int32_t kExpertsPerLane = E / 32;  // 8 (Qwen4) or 16 (Venus)
    constexpr int32_t kV4Iters = kExpertsPerLane / 4;
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;

    float const* bias_f32 = reinterpret_cast<float const*>(correction_bias);
    bf16 const* bias_bf16 = reinterpret_cast<bf16 const*>(correction_bias);

    for (int32_t row = warp; row < M; row += kPersistentWarps) {
        float vals_reg[kExpertsPerLane];
        uint64_t packed_reg[kExpertsPerLane];
        float const* row_lg = router_logits + static_cast<int64_t>(row) * E;
        float row_max = -INFINITY;

#pragma unroll
        for (int32_t vi = 0; vi < kV4Iters; ++vi) {
            int32_t const e_base = (vi * 32 + lane) * 4;
            float4 const v = ld_cg_v4_f32(row_lg + e_base);
            row_max = fmaxf(row_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            vals_reg[vi * 4 + 0] = v.x;
            vals_reg[vi * 4 + 1] = v.y;
            vals_reg[vi * 4 + 2] = v.z;
            vals_reg[vi * 4 + 3] = v.w;
        }

        bool const need_global_softmax = (score_func == 0) && (has_bias || !renormalize);
        float safe_max = 0.0f;
        float inv_exp_sum = 0.0f;
        bool finite_max = false;
        if (need_global_softmax) {
            row_max = warp_reduce_max_f32(row_max);
            finite_max = (row_max > -INFINITY) && (row_max < INFINITY);
            safe_max = finite_max ? row_max : 0.0f;
            float exp_sum = 0.0f;
#pragma unroll
            for (int32_t ei = 0; ei < kExpertsPerLane; ++ei) {
                if (finite_max) exp_sum += expf(vals_reg[ei] - safe_max);
            }
            exp_sum = warp_reduce_sum_f32(exp_sum);
            inv_exp_sum = (exp_sum > 0.0f) ? div_rn_f32(1.0f, exp_sum) : 0.0f;
        }

#pragma unroll
        for (int32_t vi = 0; vi < kV4Iters; ++vi) {
            int32_t const e_base = (vi * 32 + lane) * 4;
            float b_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (has_bias) {
                if (bias_is_bf16) {
                    uint2 const raw = *reinterpret_cast<uint2 const*>(bias_bf16 + e_base);
                    __nv_bfloat162 const* bp = reinterpret_cast<__nv_bfloat162 const*>(&raw);
                    float2 const f0 = __bfloat1622float2(bp[0]);
                    float2 const f1 = __bfloat1622float2(bp[1]);
                    b_arr[0] = f0.x; b_arr[1] = f0.y; b_arr[2] = f1.x; b_arr[3] = f1.y;
                } else {
                    float4 const bv = ld_nc_v4_f32(bias_f32 + e_base);
                    b_arr[0] = bv.x; b_arr[1] = bv.y; b_arr[2] = bv.z; b_arr[3] = bv.w;
                }
            }
#pragma unroll
            for (int32_t sub = 0; sub < 4; ++sub) {
                int32_t const ei = vi * 4 + sub;
                int32_t const e_idx = e_base + sub;
                float sel = vals_reg[ei];
                if (score_func == 1) {
                    float const s = exact_sigmoid(vals_reg[ei]);
                    vals_reg[ei] = s;
                    sel = s;
                } else if (need_global_softmax) {
                    float const p = finite_max ? (expf(vals_reg[ei] - safe_max) * inv_exp_sum) : 0.0f;
                    if (!renormalize) vals_reg[ei] = p;
                    sel = p;
                }
                packed_reg[ei] = pack_key_asc_id(sel + b_arr[sub], e_idx);
            }
        }

        int32_t sel_ids[TOPK];
        float sel_vals[TOPK];
#pragma unroll
        for (int32_t k = 0; k < TOPK; ++k) {
            uint64_t best_local = 0ull;
            int32_t best_ei = -1;
#pragma unroll
            for (int32_t ei = 0; ei < kExpertsPerLane; ++ei) {
                if (packed_reg[ei] > best_local) {
                    best_local = packed_reg[ei];
                    best_ei = ei;
                }
            }
            uint64_t const winner = warp_reduce_max_u64(best_local);
            int32_t const win_id = (winner != 0ull)
                                       ? (0xFFFF - static_cast<int32_t>(winner & 0xFFFFull))
                                       : 0;
            bool const i_won = (winner != 0ull) && (best_local == winner) && (best_ei >= 0);
            uint32_t const win_ballot = __ballot_sync(0xFFFFFFFFu, i_won);
            int32_t const win_lane = (win_ballot != 0u) ? (__ffs(win_ballot) - 1) : 0;
            float const win_val = __shfl_sync(
                0xFFFFFFFFu, (i_won ? vals_reg[best_ei] : 0.0f), win_lane);
            if (i_won) packed_reg[best_ei] = 0ull;
            sel_ids[k] = win_id;
            sel_vals[k] = win_val;
        }

        if (lane == 0) {
            if (score_func == 0 && renormalize) {
                float tmax = sel_vals[0];
#pragma unroll
                for (int32_t k = 1; k < TOPK; ++k) tmax = fmaxf(tmax, sel_vals[k]);
                float esum = 0.0f;
#pragma unroll
                for (int32_t k = 0; k < TOPK; ++k) {
                    sel_vals[k] = expf(sel_vals[k] - tmax);
                    esum += sel_vals[k];
                }
                float const inv = (esum > 0.0f) ? div_rn_f32(1.0f, esum) : 0.0f;
#pragma unroll
                for (int32_t k = 0; k < TOPK; ++k) sel_vals[k] *= inv;
            } else if (score_func == 1 && renormalize) {
                float ssum = 0.0f;
#pragma unroll
                for (int32_t k = 0; k < TOPK; ++k) ssum += sel_vals[k];
                float const inv = div_rn_f32(1.0f, ssum + 1e-20f);
#pragma unroll
                for (int32_t k = 0; k < TOPK; ++k) sel_vals[k] *= inv;
            }
#pragma unroll
            for (int32_t k = 0; k < TOPK; ++k) {
                topk_ids[row * TOPK + k] = sel_ids[k];
                topk_weights[row * TOPK + k] = sel_vals[k] * routed_scaling_factor;
            }
        }
    }
    __syncthreads();
}

// ============================================================================
// Fused Shared Expert Helpers (Dual-Regime: Scalar GEMV for M<=4, m16n8k16 TC for M>=5)
// ============================================================================
__device__ __forceinline__ uint32_t hc_pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 const r = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t const*>(&r);
}

// 0-ULP exact in-register Rowwise-FP8 E4M3x16 -> BF16x16 unpack for m16n8k16 Tensor Cores.
__device__ __forceinline__ u32x8 e4m3x16_to_bf16x16(uint4 const& w) {
    u32x8 out;
    uint32_t const ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t h0, h1;
        e4m3x4_to_f16x4(ww[i], h0, h1);
        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
        out.v[2 * i + 0] = hc_pack_bf16x2(f0.x, f0.y);
        out.v[2 * i + 1] = hc_pack_bf16x2(f1.x, f1.y);
    }
    return out;
}

// Computes paired (gate[j], up[j]) channels, fuses SwiGLU in registers, and writes
// BF16 shared_mid[m, j] directly to L2 scratch:
//   - kSmallM (M=1..4): 4 channels/CTA (1 warp/channel), zero-SMEM scalar FP32 GEMV.
//   - !kSmallM (M=5..64): 8 channels/CTA packed as (8 gate rows, 8 up rows) into ONE
//     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, loading each K=64 weight
//     tile ONCE and multiplying against all ceil(M/8) token tiles in registers (0 weight
//     re-reads across M=16/32/64, 0 extra SMEM via smem.stage.router_red!).
template <int32_t H, int32_t I, bool kSmallM, bool kSharedFp8, bool kCoherentX = false>
__device__ __forceinline__ void hc_shared_gate_up_task(
        bf16 const* __restrict__ x,
        void const* __restrict__ sh_gu_w,
        float const* __restrict__ sh_gu_scale,
        int32_t sh_gu_scale_stride,
        bf16* __restrict__ shared_mid,
        HcMoeSmem& smem,
        int32_t sh_t,
        int32_t M) {
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;

    if constexpr (kSmallM) {
        (void)smem;
        constexpr int32_t kMCap = kSmallMThreshold;
        int32_t const j = sh_t * kPersistentWarps + warp;  // 0 .. I-1
        int32_t const gate_row = j;
        int32_t const up_row = I + j;
        float const sc_g = (kSharedFp8 && lane == 0) ? __ldg(sh_gu_scale + gate_row * sh_gu_scale_stride) : 1.0f;
        float const sc_u = (kSharedFp8 && lane == 0) ? __ldg(sh_gu_scale + up_row * sh_gu_scale_stride) : 1.0f;

        float acc_g[kMCap];
        float acc_u[kMCap];
#pragma unroll
        for (int32_t m = 0; m < kMCap; ++m) {
            acc_g[m] = 0.0f;
            acc_u[m] = 0.0f;
        }

        if constexpr (!kSharedFp8) {
            bf16 const* wg_row = reinterpret_cast<bf16 const*>(sh_gu_w) + static_cast<int64_t>(gate_row) * H;
            bf16 const* wu_row = reinterpret_cast<bf16 const*>(sh_gu_w) + static_cast<int64_t>(up_row) * H;
            for (int32_t col = lane * 16; col < H; col += 512) {
                u32x8 const wg = ld_global_evict_v8(wg_row + col);
                u32x8 const wu = ld_global_evict_v8(wu_row + col);
                float gf_lo[8], gf_hi[8], uf_lo[8], uf_hi[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    gf_lo[i] = low_bf16(wg.v[i]);
                    gf_hi[i] = high_bf16(wg.v[i]);
                    uf_lo[i] = low_bf16(wu.v[i]);
                    uf_hi[i] = high_bf16(wu.v[i]);
                }
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    u32x8 const xv = kCoherentX ? ld_global_coherent_v8(x + static_cast<int64_t>(m) * H + col)
                                                : ld_global_nc_v8(x + static_cast<int64_t>(m) * H + col);
                    float sg = acc_g[m];
                    float su = acc_u[m];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float const x0 = low_bf16(xv.v[i]);
                        float const x1 = high_bf16(xv.v[i]);
                        sg = fmaf(gf_lo[i], x0, sg);
                        sg = fmaf(gf_hi[i], x1, sg);
                        su = fmaf(uf_lo[i], x0, su);
                        su = fmaf(uf_hi[i], x1, su);
                    }
                    acc_g[m] = sg;
                    acc_u[m] = su;
                }
            }
        } else {
            uint8_t const* wg_row = reinterpret_cast<uint8_t const*>(sh_gu_w) + static_cast<int64_t>(gate_row) * H;
            uint8_t const* wu_row = reinterpret_cast<uint8_t const*>(sh_gu_w) + static_cast<int64_t>(up_row) * H;
            for (int32_t col = lane * 16; col < H; col += 512) {
                uint4 const wg = ld_global_evict_v4(wg_row + col);
                uint4 const wu = ld_global_evict_v4(wu_row + col);
                uint32_t const wgw[4] = {wg.x, wg.y, wg.z, wg.w};
                uint32_t const wuw[4] = {wu.x, wu.y, wu.z, wu.w};
                float gf_lo[8], gf_hi[8], uf_lo[8], uf_hi[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t gh0, gh1, uh0, uh1;
                    e4m3x4_to_f16x4(wgw[i], gh0, gh1);
                    e4m3x4_to_f16x4(wuw[i], uh0, uh1);
                    float2 const g0 = __half22float2(*reinterpret_cast<__half2 const*>(&gh0));
                    float2 const g1 = __half22float2(*reinterpret_cast<__half2 const*>(&gh1));
                    float2 const u0 = __half22float2(*reinterpret_cast<__half2 const*>(&uh0));
                    float2 const u1 = __half22float2(*reinterpret_cast<__half2 const*>(&uh1));
                    gf_lo[2 * i] = g0.x;     gf_hi[2 * i] = g0.y;
                    gf_lo[2 * i + 1] = g1.x; gf_hi[2 * i + 1] = g1.y;
                    uf_lo[2 * i] = u0.x;     uf_hi[2 * i] = u0.y;
                    uf_lo[2 * i + 1] = u1.x; uf_hi[2 * i + 1] = u1.y;
                }
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    u32x8 const xv = kCoherentX ? ld_global_coherent_v8(x + static_cast<int64_t>(m) * H + col)
                                                : ld_global_nc_v8(x + static_cast<int64_t>(m) * H + col);
                    float sg = acc_g[m];
                    float su = acc_u[m];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float const x0 = low_bf16(xv.v[i]);
                        float const x1 = high_bf16(xv.v[i]);
                        sg = fmaf(gf_lo[i], x0, sg);
                        sg = fmaf(gf_hi[i], x1, sg);
                        su = fmaf(uf_lo[i], x0, su);
                        su = fmaf(uf_hi[i], x1, su);
                    }
                    acc_g[m] = sg;
                    acc_u[m] = su;
                }
            }
        }

#pragma unroll
        for (int32_t m = 0; m < kMCap; ++m) {
            if (m >= M) break;
            float const g_sum = warp_reduce_sum_f32(acc_g[m]);
            float const u_sum = warp_reduce_sum_f32(acc_u[m]);
            if (lane == 0) {
                float const gv = bf16_round(g_sum * sc_g);
                float const uv = bf16_round(u_sum * sc_u);
                float const sig = rcp_approx(1.0f + __expf(-gv));
                shared_mid[static_cast<int64_t>(m) * I + j] = __float2bfloat16_rn((gv * sig) * uv);
            }
        }
    } else {
        // !kSmallM (M = 5..128): Tensor-Core BF16 m16n8k16 with 8 gate + 8 up rows packed into A!
        // Tiled in outer 64-token chunks (`kShChunkM = 64`) to keep accumulator registers fixed at
        // 32 FP32 regs (0 spills at 3 CTAs/SM!) and 16-token reduction slices via router_red (0 new SMEM!).
        constexpr int32_t kShChunkM = 64;
        static_assert((kHcMaxM % kShChunkM) == 0 && (kShChunkM % kHcTileM) == 0 && kHcTileM == 16,
                      "kShChunkM must divide kHcMaxM and be a multiple of kHcTileM == 16");
        constexpr int32_t kShChunkMT = kShChunkM / 8;                // 8 token tiles (64 tokens)
        constexpr int32_t kShChunkMSlices = kShChunkM / kHcTileM;    // 4 reduction slices of 16 tokens
        constexpr int32_t kChunksTotal = H / 64;                     // 32 (Qwen4) or 40 (Venus)
        constexpr int32_t kChunksPerWarp = kChunksTotal / kPersistentWarps;  // 8 or 10 exact!

        int32_t const q = lane >> 2;  // 0..7
        int32_t const c = lane & 3;   // 0..3
        int32_t const ch_base = sh_t * 8;
        int32_t const gate_row = ch_base + q;
        int32_t const up_row = I + ch_base + q;
        int32_t const chunk_base = warp * kChunksPerWarp;

        int32_t const m_loc = tid >> 3;  // 0..15
        int32_t const ch = tid & 7;      // 0..7
        float const sc_g = kSharedFp8 ? __ldg(sh_gu_scale + (ch_base + ch) * sh_gu_scale_stride) : 1.0f;
        float const sc_u = kSharedFp8 ? __ldg(sh_gu_scale + (I + ch_base + ch) * sh_gu_scale_stride) : 1.0f;

        for (int32_t m_chunk = 0; m_chunk < M; m_chunk += kShChunkM) {
            int32_t const m_chunk_cur = min(kShChunkM, M - m_chunk);
            bool const cache_w_l2 = (m_chunk + kShChunkM < M);

            float acc[kShChunkMT][4];
#pragma unroll
            for (int32_t mt = 0; mt < kShChunkMT; ++mt) {
                acc[mt][0] = 0.0f;
                acc[mt][1] = 0.0f;
                acc[mt][2] = 0.0f;
                acc[mt][3] = 0.0f;
            }

#pragma unroll 1
            for (int32_t step = 0; step < kChunksPerWarp; ++step) {
                int32_t const k_elem = (chunk_base + step) * 64 + c * 16;
                u32x8 wa, wb;
                if constexpr (!kSharedFp8) {
                    bf16 const* w_base = reinterpret_cast<bf16 const*>(sh_gu_w);
                    bf16 const* wg_ptr = w_base + static_cast<int64_t>(gate_row) * H + k_elem;
                    bf16 const* wu_ptr = w_base + static_cast<int64_t>(up_row) * H + k_elem;
                    wa = cache_w_l2 ? ld_global_nc_v8(wg_ptr) : ld_global_evict_v8(wg_ptr);
                    wb = cache_w_l2 ? ld_global_nc_v8(wu_ptr) : ld_global_evict_v8(wu_ptr);
                } else {
                    uint8_t const* w_base = reinterpret_cast<uint8_t const*>(sh_gu_w);
                    uint8_t const* wg_ptr = w_base + static_cast<int64_t>(gate_row) * H + k_elem;
                    uint8_t const* wu_ptr = w_base + static_cast<int64_t>(up_row) * H + k_elem;
                    wa = e4m3x16_to_bf16x16(cache_w_l2 ? ld_global_nc_v4(wg_ptr) : ld_global_evict_v4(wg_ptr));
                    wb = e4m3x16_to_bf16x16(cache_w_l2 ? ld_global_nc_v4(wu_ptr) : ld_global_evict_v4(wu_ptr));
                }

#pragma unroll
                for (int32_t mt = 0; mt < kShChunkMT; ++mt) {
                    if (mt * 8 >= m_chunk_cur) break;
                    int32_t const tok = m_chunk + min(mt * 8 + q, m_chunk_cur - 1);
                    bf16 const* x_ptr = x + static_cast<int64_t>(tok) * H + k_elem;
                    u32x8 const xs = kCoherentX ? ld_global_coherent_v8(x_ptr) : ld_global_nc_v8(x_ptr);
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

            // Cross-warp K-reduction + Rowwise-FP8 scale + SwiGLU in 16-token slices via router_red (0 new SMEM!)
#pragma unroll
            for (int32_t ms = 0; ms < kShChunkMSlices; ++ms) {
                int32_t const m_off = ms * kHcTileM;
                if (m_off >= m_chunk_cur) break;
                int32_t const m_cur = min(kHcTileM, m_chunk_cur - m_off);
                int32_t const m_base = m_chunk + m_off;
#pragma unroll
                for (int32_t sub = 0; sub < 2; ++sub) {
                    int32_t const mt = ms * 2 + sub;
                    if (sub * 8 < m_cur) {
                        int32_t const r0 = sub * 8 + c * 2;
                        int32_t const r1 = r0 + 1;
                        if (r0 < m_cur) {
                            smem.stage.router_red[warp][r0][q]     = acc[mt][0];
                            smem.stage.router_red[warp][r0][q + 8] = acc[mt][2];
                        }
                        if (r1 < m_cur) {
                            smem.stage.router_red[warp][r1][q]     = acc[mt][1];
                            smem.stage.router_red[warp][r1][q + 8] = acc[mt][3];
                        }
                    }
                }
                __syncthreads();

                if (m_loc < m_cur) {
                    float const g_sum =
                        smem.stage.router_red[0][m_loc][ch] + smem.stage.router_red[1][m_loc][ch] +
                        smem.stage.router_red[2][m_loc][ch] + smem.stage.router_red[3][m_loc][ch];
                    float const u_sum =
                        smem.stage.router_red[0][m_loc][ch + 8] + smem.stage.router_red[1][m_loc][ch + 8] +
                        smem.stage.router_red[2][m_loc][ch + 8] + smem.stage.router_red[3][m_loc][ch + 8];
                    float const gv = bf16_round(g_sum * sc_g);
                    float const uv = bf16_round(u_sum * sc_u);
                    float const sig = rcp_approx(1.0f + __expf(-gv));
                    shared_mid[static_cast<int64_t>(m_base + m_loc) * I + ch_base + ch] =
                        __float2bfloat16_rn((gv * sig) * uv);
                }
                __syncthreads();
            }
        }
    }
}

// Computes shared_down_proj (`shared_mid [M, I] @ sh_dn_w [H, I]^T -> shared_out [M, H]`):
//   - kSmallM (M=1..4): 16 rows/CTA (4 warps x 4 rows), zero-SMEM scalar FP32 GEMV.
//   - !kSmallM (M=5..64): 64 rows/CTA (4 warps x 16 rows/warp), Tensor-Core BF16 m16n8k16
//     with exact k64 tiling (`I/64 = 8` Qwen4 / `10` Venus -> ZERO warp waste!), loading
//     each weight tile ONCE across all ceil(M/8) token tiles (0 SMEM, 0 __syncthreads()!).
template <int32_t H, int32_t I, bool kSmallM, bool kSharedFp8>
__device__ __forceinline__ void hc_shared_down_task(
        bf16 const* __restrict__ shared_mid,
        void const* __restrict__ sh_dn_w,
        float const* __restrict__ sh_dn_scale,
        int32_t sh_dn_scale_stride,
        bf16* __restrict__ shared_out_buf,
        int32_t sh_t,
        int32_t M) {
    int32_t const warp = static_cast<int32_t>(threadIdx.x) >> 5;
    int32_t const lane = static_cast<int32_t>(threadIdx.x) & 31;

    if constexpr (kSmallM) {
        constexpr int32_t kMCap = kSmallMThreshold;
        int32_t const row_base = sh_t * 16 + warp * 4;

#pragma unroll
        for (int32_t r_pass = 0; r_pass < 2; ++r_pass) {
            int32_t const r0 = row_base + r_pass * 2;
            int32_t const r1 = r0 + 1;
            float const sc0 = (kSharedFp8 && lane == 0) ? __ldg(sh_dn_scale + r0 * sh_dn_scale_stride) : 1.0f;
            float const sc1 = (kSharedFp8 && lane == 0) ? __ldg(sh_dn_scale + r1 * sh_dn_scale_stride) : 1.0f;

            float acc0[kMCap];
            float acc1[kMCap];
#pragma unroll
            for (int32_t m = 0; m < kMCap; ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            for (int32_t col_base = 0; col_base < I; col_base += 512) {
                int32_t const col = col_base + lane * 16;
                if (col >= I) continue;

                float w0_lo[8], w0_hi[8], w1_lo[8], w1_hi[8];
                if constexpr (!kSharedFp8) {
                    bf16 const* w_base = reinterpret_cast<bf16 const*>(sh_dn_w);
                    u32x8 const wv0 = ld_global_evict_v8(w_base + static_cast<int64_t>(r0) * I + col);
                    u32x8 const wv1 = ld_global_evict_v8(w_base + static_cast<int64_t>(r1) * I + col);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        w0_lo[i] = low_bf16(wv0.v[i]);
                        w0_hi[i] = high_bf16(wv0.v[i]);
                        w1_lo[i] = low_bf16(wv1.v[i]);
                        w1_hi[i] = high_bf16(wv1.v[i]);
                    }
                } else {
                    uint8_t const* w_base = reinterpret_cast<uint8_t const*>(sh_dn_w);
                    uint4 const wv0 = ld_global_evict_v4(w_base + static_cast<int64_t>(r0) * I + col);
                    uint4 const wv1 = ld_global_evict_v4(w_base + static_cast<int64_t>(r1) * I + col);
                    uint32_t const ww0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                    uint32_t const ww1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t h0, h1, k0, k1;
                        e4m3x4_to_f16x4(ww0[i], h0, h1);
                        e4m3x4_to_f16x4(ww1[i], k0, k1);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        float2 const g0 = __half22float2(*reinterpret_cast<__half2 const*>(&k0));
                        float2 const g1 = __half22float2(*reinterpret_cast<__half2 const*>(&k1));
                        w0_lo[2 * i] = f0.x;     w0_hi[2 * i] = f0.y;
                        w0_lo[2 * i + 1] = f1.x; w0_hi[2 * i + 1] = f1.y;
                        w1_lo[2 * i] = g0.x;     w1_hi[2 * i] = g0.y;
                        w1_lo[2 * i + 1] = g1.x; w1_hi[2 * i + 1] = g1.y;
                    }
                }

#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= M) break;
                    u32x8 const xv = ld_global_coherent_v8(
                        shared_mid + static_cast<int64_t>(m) * I + col);
                    float s0 = acc0[m];
                    float s1 = acc1[m];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float const x0 = low_bf16(xv.v[i]);
                        float const x1 = high_bf16(xv.v[i]);
                        s0 = fmaf(w0_lo[i], x0, s0);
                        s0 = fmaf(w0_hi[i], x1, s0);
                        s1 = fmaf(w1_lo[i], x0, s1);
                        s1 = fmaf(w1_hi[i], x1, s1);
                    }
                    acc0[m] = s0;
                    acc1[m] = s1;
                }
            }

#pragma unroll
            for (int32_t m = 0; m < kMCap; ++m) {
                if (m >= M) break;
                float const sum0 = warp_reduce_sum_f32(acc0[m]);
                float const sum1 = warp_reduce_sum_f32(acc1[m]);
                if (lane == 0) {
                    shared_out_buf[static_cast<int64_t>(m) * H + r0] = __float2bfloat16_rn(sum0 * sc0);
                    shared_out_buf[static_cast<int64_t>(m) * H + r1] = __float2bfloat16_rn(sum1 * sc1);
                }
            }
        }
    } else {
        // !kSmallM (M = 5..128): 4 warps x 16 rows/warp = 64 rows/CTA, BF16 m16n8k16 Tensor Cores!
        // Tiled in outer 64-token chunks (`kShChunkM = 64`) to keep accumulator registers fixed at
        // 32 FP32 regs (0 spills at 3 CTAs/SM!, 0 SMEM, 0 __syncthreads()!).
        constexpr int32_t kShChunkM = 64;
        constexpr int32_t kShChunkMT = kShChunkM / 8;  // 8 token tiles (64 tokens)
        constexpr int32_t kChunksTotal = I / 64;       // 8 (Qwen4) or 10 (Venus), ZERO warp waste!

        int32_t const q = lane >> 2;  // 0..7
        int32_t const c = lane & 3;   // 0..3
        int32_t const row_base = sh_t * 64 + warp * 16;
        int32_t const row_a = row_base + q;
        int32_t const row_b = row_a + 8;

        float const sc_a = kSharedFp8 ? __ldg(sh_dn_scale + row_a * sh_dn_scale_stride) : 1.0f;
        float const sc_b = kSharedFp8 ? __ldg(sh_dn_scale + row_b * sh_dn_scale_stride) : 1.0f;

        for (int32_t m_chunk = 0; m_chunk < M; m_chunk += kShChunkM) {
            int32_t const m_chunk_cur = min(kShChunkM, M - m_chunk);
            bool const cache_w_l2 = (m_chunk + kShChunkM < M);

            float acc[kShChunkMT][4];
#pragma unroll
            for (int32_t mt = 0; mt < kShChunkMT; ++mt) {
                acc[mt][0] = 0.0f;
                acc[mt][1] = 0.0f;
                acc[mt][2] = 0.0f;
                acc[mt][3] = 0.0f;
            }

#pragma unroll 1
            for (int32_t chunk = 0; chunk < kChunksTotal; ++chunk) {
                int32_t const k_elem = chunk * 64 + c * 16;
                u32x8 wa, wb;
                if constexpr (!kSharedFp8) {
                    bf16 const* w_base = reinterpret_cast<bf16 const*>(sh_dn_w);
                    bf16 const* wa_ptr = w_base + static_cast<int64_t>(row_a) * I + k_elem;
                    bf16 const* wb_ptr = w_base + static_cast<int64_t>(row_b) * I + k_elem;
                    wa = cache_w_l2 ? ld_global_nc_v8(wa_ptr) : ld_global_evict_v8(wa_ptr);
                    wb = cache_w_l2 ? ld_global_nc_v8(wb_ptr) : ld_global_evict_v8(wb_ptr);
                } else {
                    uint8_t const* w_base = reinterpret_cast<uint8_t const*>(sh_dn_w);
                    uint8_t const* wa_ptr = w_base + static_cast<int64_t>(row_a) * I + k_elem;
                    uint8_t const* wb_ptr = w_base + static_cast<int64_t>(row_b) * I + k_elem;
                    wa = e4m3x16_to_bf16x16(cache_w_l2 ? ld_global_nc_v4(wa_ptr) : ld_global_evict_v4(wa_ptr));
                    wb = e4m3x16_to_bf16x16(cache_w_l2 ? ld_global_nc_v4(wb_ptr) : ld_global_evict_v4(wb_ptr));
                }

#pragma unroll
                for (int32_t mt = 0; mt < kShChunkMT; ++mt) {
                    if (mt * 8 >= m_chunk_cur) break;
                    int32_t const tok = m_chunk + min(mt * 8 + q, m_chunk_cur - 1);
                    u32x8 const xs = ld_global_coherent_v8(
                        shared_mid + static_cast<int64_t>(tok) * I + k_elem);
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

#pragma unroll
            for (int32_t mt = 0; mt < kShChunkMT; ++mt) {
                if (mt * 8 >= m_chunk_cur) break;
                int32_t const m0 = m_chunk + mt * 8 + c * 2;
                int32_t const m1 = m0 + 1;
                if (m0 < M) {
                    shared_out_buf[static_cast<int64_t>(m0) * H + row_a] = __float2bfloat16_rn(acc[mt][0] * sc_a);
                    shared_out_buf[static_cast<int64_t>(m0) * H + row_b] = __float2bfloat16_rn(acc[mt][2] * sc_b);
                }
                if (m1 < M) {
                    shared_out_buf[static_cast<int64_t>(m1) * H + row_a] = __float2bfloat16_rn(acc[mt][1] * sc_a);
                    shared_out_buf[static_cast<int64_t>(m1) * H + row_b] = __float2bfloat16_rn(acc[mt][3] * sc_b);
                }
            }
        }
    }
}

// ============================================================================
// Phase -1 Fused HC_boundary_2 Helpers (Exact Parity with hc_boundary_fp8_sm120.cu)
// Eliminates 80 (Qwen4) / 96 (Venus) boundary launches/step at M=1 and 120-144 at M=16!
// ============================================================================
struct HcBoundaryParams {
    bf16 const* hc_x;           // [M, 4*H] BF16 (4-stream residual before combine)
    bf16 const* hc_y;           // optional [M, H] BF16 (attention output when combine=true)
    float const* hc_gate_in;    // optional [M, 4] or [M, 4, 4] FP32
    bf16* hc_x_out;             // optional [M, 4*H] BF16 (updated 4-stream residual)
    bf16 const* hc_norm_w;      // [4*H] BF16 (Gemma RMSNorm weight)
    uint8_t const* hc_down_fp8; // [R, 4*H] FP8 E4M3
    float const* hc_s_down;     // [R] FP32
    uint8_t const* hc_up_fp8;   // [4*H, R] FP8 E4M3
    float const* hc_s_up;       // [4*H] FP32
    bf16 const* hc_inject_bf16; // optional [4, 4*H] BF16
    float* hc_gate_out;         // optional [M, 4] FP32
    float hc_eps;
    bool hc_combine;
    bool hc_gate_partial;
    bool hc_has_inject;
};

__device__ __forceinline__ float hc_fast_sigmoid(float x) {
    float e, inv;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
    return inv;
}

__device__ __forceinline__ void hc_store32(void* ptr, u32x8 const& r) {
    asm volatile(
        "st.global.v4.u32 [%0], {%1, %2, %3, %4};\n\t"
        "st.global.v4.u32 [%0+16], {%5, %6, %7, %8};"
        :
        : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]),
          "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
        : "memory");
}

__device__ __forceinline__ float hc_read_gate_dot(
        float const* __restrict__ gate_in, int32_t m, int32_t s, bool gate_partial) {
    if (gate_partial) {
        int32_t const base = m * 16 + s;
        return __fadd_rn(
            __fadd_rn(gate_in[base], gate_in[base + 4]),
            __fadd_rn(gate_in[base + 8], gate_in[base + 12]));
    }
    return gate_in[m * 4 + s];
}

template <int32_t H, bool kSmallM>
__device__ __forceinline__ void run_fused_hc_boundary_phase_neg1(
        HcBoundaryParams const& hb,
        HcSyncHeader* __restrict__ hdr,
        HcMoeWorkScratch* __restrict__ ws,
        HcMoeSmem& smem,
        int32_t cta,
        int32_t num_ctas,
        int32_t s_tag,
        int32_t M) {
    constexpr int32_t kW = kHcStreams * H;  // 8192 (Qwen4) or 10240 (Venus)
    constexpr int32_t kRank = H / 8;        // 256 (Qwen4) or 320 (Venus)
    constexpr float kInvH = 1.0f / static_cast<float>(H);
    constexpr float kInvStreams = 0.25f;
    constexpr int32_t kMCap = kSmallM ? kSmallMThreshold : kHcTileM;

    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;

    // ------------------------------------------------------------------------
    // Phase -1A: Combine + Per-Stream Gemma RMSNorm (M * 4 CTAs)
    //   Produces updated 4-stream residual hc_x_out & L2-hot ws->hc_normed[M, 4*H]
    // ------------------------------------------------------------------------
    int32_t const norm_tasks = M * kHcStreams;
    for (int32_t task = cta; task < norm_tasks; task += num_ctas) {
        int32_t const m = task >> 2;
        int32_t const s = task & 3;
        int64_t const row_off = static_cast<int64_t>(m) * kW + static_cast<int64_t>(s) * H;
        float const a_gate = hb.hc_combine
            ? (2.0f * hc_fast_sigmoid(hc_read_gate_dot(hb.hc_gate_in, m, s, hb.hc_gate_partial) * kInvStreams))
            : 0.0f;

        // Primary 2048-elem chunk (all 128 threads x 16 BF16 = 2048 exact)
        int32_t const col0 = tid * 16;
        u32x8 v0 = ld_global_coherent_v8(hb.hc_x + row_off + col0);
        if (hb.hc_combine) {
            u32x8 const y0 = ld_global_coherent_v8(hb.hc_y + static_cast<int64_t>(m) * H + col0);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v0.v[i] = hc_pack_bf16x2(
                    fmaf(a_gate, low_bf16(y0.v[i]), low_bf16(v0.v[i])),
                    fmaf(a_gate, high_bf16(y0.v[i]), high_bf16(v0.v[i])));
            }
            hc_store32(hb.hc_x_out + row_off + col0, v0);
        }

        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const lo = low_bf16(v0.v[i]);
            float const hi = high_bf16(v0.v[i]);
            sum0 = fmaf(lo, lo, sum0);
            sum1 = fmaf(hi, hi, sum1);
        }

        // Venus tail (cols 2048..2559): warp 0 (32 threads x 16 BF16 = 512 exact)
        u32x8 v1 = zero_u32x8();
        bool const has_tail = (H > 2048) && (tid < 32);
        int32_t const col1 = 2048 + tid * 16;
        if constexpr (H > 2048) {
            if (has_tail) {
                v1 = ld_global_coherent_v8(hb.hc_x + row_off + col1);
                if (hb.hc_combine) {
                    u32x8 const y1 = ld_global_coherent_v8(hb.hc_y + static_cast<int64_t>(m) * H + col1);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v1.v[i] = hc_pack_bf16x2(
                            fmaf(a_gate, low_bf16(y1.v[i]), low_bf16(v1.v[i])),
                            fmaf(a_gate, high_bf16(y1.v[i]), high_bf16(v1.v[i])));
                    }
                    hc_store32(hb.hc_x_out + row_off + col1, v1);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float const lo = low_bf16(v1.v[i]);
                    float const hi = high_bf16(v1.v[i]);
                    sum0 = fmaf(lo, lo, sum0);
                    sum1 = fmaf(hi, hi, sum1);
                }
            }
        }

        float w_sum = warp_reduce_sum_f32(__fadd_rn(sum0, sum1));
        if (lane == 0) smem.stage.hc_b.norm_ss[warp] = w_sum;
        __syncthreads();

        float const total_ss = __fadd_rn(
            __fadd_rn(smem.stage.hc_b.norm_ss[0], smem.stage.hc_b.norm_ss[2]),
            __fadd_rn(smem.stage.hc_b.norm_ss[1], smem.stage.hc_b.norm_ss[3]));
        float const factor = rsqrtf(fmaf(total_ss, kInvH, hb.hc_eps));

        u32x8 const sc0 = ld_global_nc_v8(hb.hc_norm_w + static_cast<int64_t>(s) * H + col0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float const sf0 = fmaf(low_bf16(sc0.v[i]), factor, factor);
            float const sf1 = fmaf(high_bf16(sc0.v[i]), factor, factor);
            v0.v[i] = hc_pack_bf16x2(
                __fmul_rn(low_bf16(v0.v[i]), sf0),
                __fmul_rn(high_bf16(v0.v[i]), sf1));
        }
        hc_store32(ws->hc_normed + row_off + col0, v0);

        if constexpr (H > 2048) {
            if (has_tail) {
                u32x8 const sc1 = ld_global_nc_v8(hb.hc_norm_w + static_cast<int64_t>(s) * H + col1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float const sf0 = fmaf(low_bf16(sc1.v[i]), factor, factor);
                    float const sf1 = fmaf(high_bf16(sc1.v[i]), factor, factor);
                    v1.v[i] = hc_pack_bf16x2(
                        __fmul_rn(low_bf16(v1.v[i]), sf0),
                        __fmul_rn(high_bf16(v1.v[i]), sf1));
                }
                hc_store32(ws->hc_normed + row_off + col1, v1);
            }
        }
        (void)producer_barrier_arrive(
            &hdr->base.phase_cnt[6].val, &hdr->base.phase_sense[6].val, norm_tasks, s_tag);
        __syncthreads();
    }

    consumer_barrier_wait(&hdr->base.phase_sense[6].val, s_tag);

    // ------------------------------------------------------------------------
    // Phase -1B: Low-Rank Down Projection (FP8) + SiLU || Inject Gate Dot (BF16)
    //   - Qwen4 (H=2048, R=256): 2-way split-K -> 512 down + 4 inject = 516 <= 564 CTAs!
    //   - Venus (H=2560, R=320): 1-way split-K -> 320 down + 4 inject = 324 <= 564 CTAs!
    // ------------------------------------------------------------------------
    constexpr int32_t kDownSplits = (H == 2048) ? 2 : 1;
    constexpr int32_t kDownTasks = kRank * kDownSplits;
    int32_t const b1_tasks = kDownTasks + (hb.hc_has_inject ? kHcStreams : 0);

    for (int32_t task = cta; task < b1_tasks; task += num_ctas) {
        if (task < kDownTasks) {
            int32_t const r = (kDownSplits == 2) ? (task >> 1) : task;
            int32_t const sp = (kDownSplits == 2) ? (task & 1) : 0;
            constexpr int32_t kColsPerSplit = kW / kDownSplits;  // 4096 (Qwen4) or 10240 (Venus)
            int32_t const col_begin = sp * kColsPerSplit;
            int32_t const col_end = col_begin + kColsPerSplit;
            float const sd_direct = (kDownSplits == 1) ? (__ldg(hb.hc_s_down + r) * kInvStreams) : 0.0f;

            uint8_t const* w_row = hb.hc_down_fp8 + static_cast<int64_t>(r) * kW;
            for (int32_t m_base = 0; m_base < M; m_base += kMCap) {
                int32_t const m_cur = min(kMCap, M - m_base);
                float acc[kMCap];
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) acc[m] = 0.0f;

                for (int32_t col = col_begin + tid * 32; col < col_end; col += kPersistentThreads * 32) {
                    u32x8 const wb = (M > kMCap) ? ld_global_nc_v8(w_row + col)
                                                 : ld_global_evict_v8(w_row + col);
                    float wf_lo[8], wf_hi[8];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t h0, h1;
                            e4m3x4_to_f16x4(wb.v[h * 4 + i], h0, h1);
                            float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                            float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                            wf_lo[2 * i] = f0.x;     wf_hi[2 * i] = f0.y;
                            wf_lo[2 * i + 1] = f1.x; wf_hi[2 * i + 1] = f1.y;
                        }
#pragma unroll
                        for (int32_t m = 0; m < kMCap; ++m) {
                            if (m >= m_cur) break;
                            u32x8 const xv = ld_global_coherent_v8(
                                ws->hc_normed + static_cast<int64_t>(m_base + m) * kW + col + h * 16);
                            float s = acc[m];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                s = fmaf(wf_lo[i], low_bf16(xv.v[i]), s);
                                s = fmaf(wf_hi[i], high_bf16(xv.v[i]), s);
                            }
                            acc[m] = s;
                        }
                    }
                }

#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= m_cur) break;
                    float const v = warp_reduce_sum_f32(acc[m]);
                    if (lane == 0) smem.stage.hc_b.red[warp][m] = v;
                }
                __syncthreads();

                if constexpr (kDownSplits == 2) {
                    if (tid < m_cur) {
                        float const psum =
                            smem.stage.hc_b.red[0][tid] + smem.stage.hc_b.red[1][tid] +
                            smem.stage.hc_b.red[2][tid] + smem.stage.hc_b.red[3][tid];
                        ws->hc_down_partials[(sp * kHcMaxM + m_base + tid) * kMaxHcRank + r] = psum;
                    }
                } else {
                    if (tid < m_cur) {
                        float const psum =
                            smem.stage.hc_b.red[0][tid] + smem.stage.hc_b.red[1][tid] +
                            smem.stage.hc_b.red[2][tid] + smem.stage.hc_b.red[3][tid];
                        float const a = __fmul_rn(psum, sd_direct);
                        float const silu_a = fminf(fmaxf(__fmul_rn(a, hc_fast_sigmoid(a)), -65504.0f), 65504.0f);
                        ws->hc_t_buf[(m_base + tid) * kRank + r] = __float2half_rn(silu_a);
                    }
                }
                __syncthreads();
            }

            if constexpr (kDownSplits == 2) {
                bool const last_sp = producer_barrier_arrive(
                    &hdr->base.splitk_cnt[256 + r].val, nullptr, 2, s_tag);
                if (tid == 0) smem.ctrl.flag = last_sp ? 1 : 0;
                __syncthreads();
                if (smem.ctrl.flag) {
                    float const sd = __ldg(hb.hc_s_down + r) * kInvStreams;
                    for (int32_t m = tid; m < M; m += kPersistentThreads) {
                        float const p0 = ld_cg_f32(&ws->hc_down_partials[(0 * kHcMaxM + m) * kMaxHcRank + r]);
                        float const p1 = ld_cg_f32(&ws->hc_down_partials[(1 * kHcMaxM + m) * kMaxHcRank + r]);
                        float const a = __fmul_rn(__fadd_rn(p0, p1), sd);
                        float const silu_a = fminf(fmaxf(__fmul_rn(a, hc_fast_sigmoid(a)), -65504.0f), 65504.0f);
                        ws->hc_t_buf[m * kRank + r] = __float2half_rn(silu_a);
                    }
                    (void)producer_barrier_arrive(
                        &hdr->base.phase_cnt[7].val, &hdr->base.phase_sense[7].val, kRank, s_tag);
                }
            } else {
                (void)producer_barrier_arrive(
                    &hdr->base.phase_cnt[7].val, &hdr->base.phase_sense[7].val, kRank, s_tag);
            }
        } else {
            // Inject gate dot (4 CTAs total, 1 CTA per stream 0..3; zero barrier impact on Phase -1C!)
            int32_t const inj_s = task - kDownTasks;
            bf16 const* iw_row = hb.hc_inject_bf16 + static_cast<int64_t>(inj_s) * kW;
            for (int32_t m_base = 0; m_base < M; m_base += kMCap) {
                int32_t const m_cur = min(kMCap, M - m_base);
                float acc[kMCap];
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) acc[m] = 0.0f;

                for (int32_t col = tid * 16; col < kW; col += kPersistentThreads * 16) {
                    u32x8 const wv = (M > kMCap) ? ld_global_nc_v8(iw_row + col)
                                                 : ld_global_evict_v8(iw_row + col);
                    float wf_lo[8], wf_hi[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        wf_lo[i] = low_bf16(wv.v[i]);
                        wf_hi[i] = high_bf16(wv.v[i]);
                    }
#pragma unroll
                    for (int32_t m = 0; m < kMCap; ++m) {
                        if (m >= m_cur) break;
                        u32x8 const xv = ld_global_coherent_v8(
                            ws->hc_normed + static_cast<int64_t>(m_base + m) * kW + col);
                        float s = acc[m];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            s = fmaf(wf_lo[i], low_bf16(xv.v[i]), s);
                            s = fmaf(wf_hi[i], high_bf16(xv.v[i]), s);
                        }
                        acc[m] = s;
                    }
                }
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= m_cur) break;
                    float const v = warp_reduce_sum_f32(acc[m]);
                    if (lane == 0) smem.stage.hc_b.red[warp][m] = v;
                }
                __syncthreads();
                if (tid < m_cur) {
                    hb.hc_gate_out[(m_base + tid) * kHcStreams + inj_s] =
                        smem.stage.hc_b.red[0][tid] + smem.stage.hc_b.red[1][tid] +
                        smem.stage.hc_b.red[2][tid] + smem.stage.hc_b.red[3][tid];
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }

    consumer_barrier_wait(&hdr->base.phase_sense[7].val, s_tag);

    // ------------------------------------------------------------------------
    // Phase -1C: Low-Rank Up Projection (FP8) + Sigmoid + 4-Stream Gated Mix
    //   1 warp per stream (4 warps = 4 HC streams!), producing L2-hot ws->hc_x_hidden[M, H]!
    //   - Qwen4 (H=2048): 4 cols/CTA -> 512 <= 564 CTAs (1 single wave!)
    //   - Venus (H=2560): 8 cols/CTA -> 320 <= 564 CTAs (1 single wave!)
    // ------------------------------------------------------------------------
    constexpr int32_t kUpColsPerCta = (H == 2048) ? 4 : 8;
    constexpr int32_t kUpTasks = H / kUpColsPerCta;  // 512 (Qwen4) or 320 (Venus)

    for (int32_t task = cta; task < kUpTasks; task += num_ctas) {
        int32_t const h_base = task * kUpColsPerCta;
        int32_t const s = warp;  // 0..3

        for (int32_t m_base = 0; m_base < M; m_base += kMCap) {
            int32_t const m_cur = min(kMCap, M - m_base);
#pragma unroll 1
            for (int32_t ci = 0; ci < kUpColsPerCta; ++ci) {
                int32_t const h = h_base + ci;
                int32_t const up_row = s * H + h;
                uint8_t const* uw = hb.hc_up_fp8 + static_cast<int64_t>(up_row) * kRank;

                float acc[kMCap];
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) acc[m] = 0.0f;

                {
                    int32_t const r_col = lane * 8;
                    uint2 const w8 = ld_global_evict_v2(uw + r_col);
                    uint32_t h0, h1, h2, h3;
                    e4m3x4_to_f16x4(w8.x, h0, h1);
                    e4m3x4_to_f16x4(w8.y, h2, h3);
                    float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                    float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                    float2 const f2 = __half22float2(*reinterpret_cast<__half2 const*>(&h2));
                    float2 const f3 = __half22float2(*reinterpret_cast<__half2 const*>(&h3));
#pragma unroll
                    for (int32_t m = 0; m < kMCap; ++m) {
                        if (m >= m_cur) break;
                        int4 const tv = ld_global_coherent_i4(ws->hc_t_buf + static_cast<int64_t>(m_base + m) * kRank + r_col);
                        float2 const t0 = __half22float2(*reinterpret_cast<__half2 const*>(&tv.x));
                        float2 const t1 = __half22float2(*reinterpret_cast<__half2 const*>(&tv.y));
                        float2 const t2 = __half22float2(*reinterpret_cast<__half2 const*>(&tv.z));
                        float2 const t3 = __half22float2(*reinterpret_cast<__half2 const*>(&tv.w));
                        float sm = acc[m];
                        sm = fmaf(f0.x, t0.x, sm); sm = fmaf(f0.y, t0.y, sm);
                        sm = fmaf(f1.x, t1.x, sm); sm = fmaf(f1.y, t1.y, sm);
                        sm = fmaf(f2.x, t2.x, sm); sm = fmaf(f2.y, t2.y, sm);
                        sm = fmaf(f3.x, t3.x, sm); sm = fmaf(f3.y, t3.y, sm);
                        acc[m] = sm;
                    }
                }

                if constexpr (kRank > 256) {
                    if (lane < 8) {
                        int32_t const r_col = 256 + lane * 8;
                        uint2 const w8 = ld_global_evict_v2(uw + r_col);
                        uint32_t h0, h1, h2, h3;
                        e4m3x4_to_f16x4(w8.x, h0, h1);
                        e4m3x4_to_f16x4(w8.y, h2, h3);
                        float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&h0));
                        float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&h1));
                        float2 const f2 = __half22float2(*reinterpret_cast<__half2 const*>(&h2));
                        float2 const f3 = __half22float2(*reinterpret_cast<__half2 const*>(&h3));
#pragma unroll
                        for (int32_t m = 0; m < kMCap; ++m) {
                            if (m >= m_cur) break;
                            int4 const tv = ld_global_coherent_i4(ws->hc_t_buf + static_cast<int64_t>(m_base + m) * kRank + r_col);
                            float2 const t0 = __half22float2(*reinterpret_cast<__half2 const*>(&tv.x));
                            float2 const t1 = __half22float2(*reinterpret_cast<__half2 const*>(&tv.y));
                            float2 const t2 = __half22float2(*reinterpret_cast<__half2 const*>(&tv.z));
                            float2 const t3 = __half22float2(*reinterpret_cast<__half2 const*>(&tv.w));
                            float sm = acc[m];
                            sm = fmaf(f0.x, t0.x, sm); sm = fmaf(f0.y, t0.y, sm);
                            sm = fmaf(f1.x, t1.x, sm); sm = fmaf(f1.y, t1.y, sm);
                            sm = fmaf(f2.x, t2.x, sm); sm = fmaf(f2.y, t2.y, sm);
                            sm = fmaf(f3.x, t3.x, sm); sm = fmaf(f3.y, t3.y, sm);
                            acc[m] = sm;
                        }
                    }
                }

                float const su = (lane == 0) ? __ldg(hb.hc_s_up + up_row) : 0.0f;
#pragma unroll
                for (int32_t m = 0; m < kMCap; ++m) {
                    if (m >= m_cur) break;
                    float const dot = warp_reduce_sum_f32(acc[m]);
                    if (lane == 0) {
                        float const g = hc_fast_sigmoid(__fmul_rn(dot, su));
                        uint16_t n_u16;
                        asm volatile("ld.global.u16 %0, [%1];"
                                     : "=h"(n_u16)
                                     : "l"(ws->hc_normed + static_cast<int64_t>(m_base + m) * kW + up_row)
                                     : "memory");
                        float const nv = __uint_as_float(static_cast<uint32_t>(n_u16) << 16);
                        smem.stage.hc_b.mix[s][m][ci] = __fmul_rn(g, nv);
                    }
                }
            }
            __syncthreads();

            int32_t const total_out = m_cur * kUpColsPerCta;
            for (int32_t idx = tid; idx < total_out; idx += kPersistentThreads) {
                int32_t const m = idx / kUpColsPerCta;
                int32_t const ci = idx % kUpColsPerCta;
                float const sum =
                    __fadd_rn(
                        __fadd_rn(smem.stage.hc_b.mix[0][m][ci], smem.stage.hc_b.mix[1][m][ci]),
                        __fadd_rn(smem.stage.hc_b.mix[2][m][ci], smem.stage.hc_b.mix[3][m][ci]));
                ws->hc_x_hidden[static_cast<int64_t>(m_base + m) * H + h_base + ci] =
                    __float2bfloat16_rn(__fmul_rn(sum, kInvStreams));
            }
            __syncthreads();
        }
        (void)producer_barrier_arrive(
            &hdr->base.phase_cnt[3].val, &hdr->base.phase_sense[3].val, kUpTasks, s_tag);
        __syncthreads();
    }

    consumer_barrier_wait(&hdr->base.phase_sense[3].val, s_tag);
}

// ============================================================================
// Single-Launch GB202 Persistent Post-Attn NVFP4 MoE Kernel (`3 CTAs/SM x 128 thr`)
// ============================================================================
template <int32_t H, int32_t I, int32_t E, int32_t TOPK, bool kSmallM, bool kFuseShared, bool kSharedFp8, int kCsfMode, bool kFusedHcBoundary = false>
__global__ void __launch_bounds__(kPersistentThreads, kPersistentCtasPerSm)
qf_persistent_hc_moe_kernel(
        bf16 const* __restrict__ x,
        bf16 const* __restrict__ gate_w,
        void const* __restrict__ correction_bias,
        uint8_t const* __restrict__ w13,
        uint8_t const* __restrict__ w13_sf,
        int32_t const* __restrict__ w13_sf_offsets,
        float const* __restrict__ g1_alpha,
        float const* __restrict__ a1_gscale,
        uint8_t const* __restrict__ w2,
        uint8_t const* __restrict__ w2_sf,
        int32_t const* __restrict__ w2_sf_offsets,
        float const* __restrict__ g2_alpha,
        float const* __restrict__ a2_gscale,
        bf16 const* __restrict__ shared_out,
        bf16 const* __restrict__ shared_gate_w,
        void const* __restrict__ sh_gu_w,
        float const* __restrict__ sh_gu_scale,
        int32_t sh_gu_scale_stride,
        void const* __restrict__ sh_dn_w,
        float const* __restrict__ sh_dn_scale,
        int32_t sh_dn_scale_stride,
        bf16* __restrict__ out,
        HcSyncHeader* __restrict__ hdr,
        HcMoeWorkScratch* __restrict__ ws,
        int32_t M,
        int32_t a1_stride,
        int32_t a2_stride,
        int32_t score_func,
        bool has_bias,
        bool bias_is_bf16,
        bool renormalize,
        float routed_scaling_factor,
        bool use_pdl,
        HcBoundaryParams hb) {
    static_assert(H % 256 == 0, "H must be a multiple of 256");
    static_assert(I % 64 == 0, "I must be a multiple of 64");
    static_assert(E % 256 == 0 && E <= kMaxSupportedE, "E must be 256 or 512");

    __shared__ HcMoeSmem smem;

    int32_t const cta = static_cast<int32_t>(blockIdx.x);
    int32_t const num_ctas = static_cast<int32_t>(gridDim.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const warp = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const q = lane >> 2;
    int32_t const c = lane & 3;

    // Entry: PDL wait + monotonic self-resetting epoch latch
    pdl_wait(use_pdl);
    int32_t const s_tag = entry_latch_epoch(&hdr->base, num_ctas, smem.ctrl.epoch_tag);

    // Optional Phase -1: Fused HC_boundary_2 (Combine + Gemma RMSNorm + FP8 Low-Rank Mix)
    if constexpr (kFusedHcBoundary) {
        run_fused_hc_boundary_phase_neg1<H, kSmallM>(
            hb, hdr, ws, smem, cta, num_ctas, s_tag, M);
    }
    bf16 const* const eff_x = kFusedHcBoundary ? ws->hc_x_hidden : x;

    // ========================================================================
    // PHASE 0: Concurrent Router || Quant X + SharedGate || Optional Shared gate_up+SwiGLU
    //   - kSmallM (M=1..4): 256 zero-split-K Router CTAs (1 exp/CTA Qwen4, 2 exp/CTA Venus)
    //     -> eliminates router_partials L2 traffic AND eliminates splitk_cnt barrier!
    //   - !kSmallM (M=5..16): BF16 m16n8k16 TC Router (128 Qwen4 / 320 Venus)
    //   - kFuseShared: + I/4 (128 Qwen4 / 160 Venus) Shared gate_up+SwiGLU CTAs in Wave 0!
    // ========================================================================
    constexpr int32_t kRouterNBlocks = E / 16;
    constexpr int32_t kRouterKSplits = (H / 64) / kPersistentWarps;  // 8 (Qwen4) or 10 (Venus)
    constexpr int32_t kSmallRouterCtas = 256;
    constexpr int32_t kRouterTasks = kSmallM ? kSmallRouterCtas : (kRouterNBlocks * kRouterKSplits);
    // kSmallM: 4 ch/CTA (128 Qwen4 / 160 Venus); !kSmallM: 8 paired (gate,up) ch/CTA (64 / 80)
    constexpr int32_t kShGateUpTasks = kFuseShared ? (kSmallM ? (I / kPersistentWarps) : (I / 8)) : 0;
    int32_t const aux_end = kRouterTasks + M;
    int32_t const phase0_tasks = aux_end + kShGateUpTasks;

    uint8_t const* const x_bytes = reinterpret_cast<uint8_t const*>(eff_x);
    uint8_t const* const gw_bytes = reinterpret_cast<uint8_t const*>(gate_w);
    constexpr int64_t kHRowBytes = static_cast<int64_t>(H) * 2;
    constexpr int32_t kHHalf = H / 2;
    constexpr int32_t kHSfK = H / 16;

    for (int32_t task = cta; task < phase0_tasks; task += num_ctas) {
        if (task < kRouterTasks) {
            if constexpr (kSmallM) {
                // Zero-split-K 256-CTA direct BF16 FMA Router (1 expert/CTA Qwen4, 2/CTA Venus)
                constexpr int32_t kExpPerCta = E / kSmallRouterCtas;  // 1 or 2
                int32_t const e_base = task * kExpPerCta;
                float acc[kExpPerCta][kSmallMThreshold];
#pragma unroll
                for (int32_t er = 0; er < kExpPerCta; ++er) {
#pragma unroll
                    for (int32_t m = 0; m < kSmallMThreshold; ++m) acc[er][m] = 0.0f;
                }

                // Primary 2048-elem chunk: 128 threads x 16 BF16 = 2048 exact (1 v8 load/thread!)
                int32_t const col0 = tid * 16;
                u32x8 x0[kSmallMThreshold];
#pragma unroll
                for (int32_t m = 0; m < kSmallMThreshold; ++m) {
                    x0[m] = (m < M)
                        ? (kFusedHcBoundary ? ld_global_coherent_v8(eff_x + static_cast<int64_t>(m) * H + col0)
                                            : ld_global_nc_v8(eff_x + static_cast<int64_t>(m) * H + col0))
                        : zero_u32x8();
                }
#pragma unroll
                for (int32_t er = 0; er < kExpPerCta; ++er) {
                    u32x8 const w0 = ld_global_evict_v8(
                        gate_w + static_cast<int64_t>(e_base + er) * H + col0);
                    float wf_lo[8], wf_hi[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        wf_lo[i] = low_bf16(w0.v[i]);
                        wf_hi[i] = high_bf16(w0.v[i]);
                    }
#pragma unroll
                    for (int32_t m = 0; m < kSmallMThreshold; ++m) {
                        if (m >= M) break;
                        float s = acc[er][m];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            s = fmaf(wf_lo[i], low_bf16(x0[m].v[i]), s);
                            s = fmaf(wf_hi[i], high_bf16(x0[m].v[i]), s);
                        }
                        acc[er][m] = s;
                    }
                }

                if constexpr (H > 2048) {
                    // Venus tail (cols 2048..2559): 32 threads (warp 0) x 16 BF16 = 512 exact!
                    int32_t const col1 = 2048 + tid * 16;
                    if (col1 < H) {
                        u32x8 x1[kSmallMThreshold];
#pragma unroll
                        for (int32_t m = 0; m < kSmallMThreshold; ++m) {
                            x1[m] = (m < M)
                                ? (kFusedHcBoundary ? ld_global_coherent_v8(eff_x + static_cast<int64_t>(m) * H + col1)
                                                    : ld_global_nc_v8(eff_x + static_cast<int64_t>(m) * H + col1))
                                : zero_u32x8();
                        }
#pragma unroll
                        for (int32_t er = 0; er < kExpPerCta; ++er) {
                            u32x8 const w1 = ld_global_evict_v8(
                                gate_w + static_cast<int64_t>(e_base + er) * H + col1);
                            float wf_lo[8], wf_hi[8];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                wf_lo[i] = low_bf16(w1.v[i]);
                                wf_hi[i] = high_bf16(w1.v[i]);
                            }
#pragma unroll
                            for (int32_t m = 0; m < kSmallMThreshold; ++m) {
                                if (m >= M) break;
                                float s = acc[er][m];
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    s = fmaf(wf_lo[i], low_bf16(x1[m].v[i]), s);
                                    s = fmaf(wf_hi[i], high_bf16(x1[m].v[i]), s);
                                }
                                acc[er][m] = s;
                            }
                        }
                    }
                }

#pragma unroll
                for (int32_t er = 0; er < kExpPerCta; ++er) {
#pragma unroll
                    for (int32_t m = 0; m < kSmallMThreshold; ++m) {
                        if (m >= M) break;
                        float const v = warp_reduce_sum_f32(acc[er][m]);
                        if (lane == 0) smem.stage.router_red[warp][m][er] = v;
                    }
                }
                __syncthreads();

                if (tid < M * kExpPerCta) {
                    int32_t const m = tid / kExpPerCta;
                    int32_t const er = tid % kExpPerCta;
                    float const sum =
                        smem.stage.router_red[0][m][er] + smem.stage.router_red[1][m][er] +
                        smem.stage.router_red[2][m][er] + smem.stage.router_red[3][m][er];
                    ws->router_logits[m * E + e_base + er] = sum;
                }

                bool const last_n = producer_barrier_arrive(
                    &hdr->base.phase_cnt[0].val, nullptr, kSmallRouterCtas, s_tag);
                if (tid == 0) smem.ctrl.flag = last_n ? 1 : 0;
                __syncthreads();

                if (smem.ctrl.flag) {
                    hc_topk_parallel<E, TOPK>(
                        ws->router_logits, correction_bias, has_bias, bias_is_bf16,
                        score_func, renormalize, routed_scaling_factor,
                        ws->topk_ids, ws->topk_weights, M);

                    hc_build_route_table(
                        ws->topk_ids, ws->topk_weights, &ws->route_tbl, smem.stage.route,
                        M, TOPK, E);

                    fence_acq_rel_gpu();
                    __syncthreads();
                    if (tid == 0) {
                        st_relaxed_gpu_s32(&hdr->base.dag_cursor[0].val, 0);
                        st_relaxed_gpu_s32(&hdr->base.dag_cursor[1].val, 0);
                        st_release_gpu_s32(&hdr->base.phase_sense[0].val, s_tag);
                    }
                    __syncthreads();
                }
            } else {
                // M = 5..128: BF16 m16n8k16 TC Router (tiled in 16-token slices -> 0 extra regs/SMEM!)
                int32_t const n_blk = task / kRouterKSplits;
                int32_t const k_sp = task % kRouterKSplits;
                int32_t const first_e = n_blk * 16;
                int32_t const row_a = first_e + q;
                int32_t const row_b = row_a + 8;

                int32_t const chunk = k_sp * kPersistentWarps + warp;
                int64_t const off = static_cast<int64_t>(chunk) * 128 + c * 32;
                u32x8 const wa = ld_global_evict_v8(gw_bytes + static_cast<int64_t>(row_a) * kHRowBytes + off);
                u32x8 const wb = ld_global_evict_v8(gw_bytes + static_cast<int64_t>(row_b) * kHRowBytes + off);

                float* p_dst = ws->router_partials +
                               static_cast<int64_t>(n_blk * kRouterKSplits + k_sp) * (kHcMaxM * 16);

                for (int32_t m_base = 0; m_base < M; m_base += kHcTileM) {
                    int32_t const m_cur = min(kHcTileM, M - m_base);
                    float acc[2][4] = {};
                    bf16_mma_chunk64_2mt(
                        acc, wa, wb, x_bytes + static_cast<int64_t>(m_base) * kHRowBytes,
                        kHRowBytes, off, q, m_cur);

#pragma unroll
                    for (int32_t mt = 0; mt < 2; ++mt) {
                        if (mt * 8 < m_cur) {
                            int32_t const r0 = mt * 8 + c * 2;
                            int32_t const r1 = r0 + 1;
                            if (r0 < m_cur) {
                                smem.stage.router_red[warp][r0][q] = acc[mt][0];
                                smem.stage.router_red[warp][r0][q + 8] = acc[mt][2];
                            }
                            if (r1 < m_cur) {
                                smem.stage.router_red[warp][r1][q] = acc[mt][1];
                                smem.stage.router_red[warp][r1][q + 8] = acc[mt][3];
                            }
                        }
                    }
                    __syncthreads();

                    int32_t const slice_elems = m_cur * 16;
                    for (int32_t elem = tid; elem < slice_elems; elem += kPersistentThreads) {
                        int32_t const m = elem >> 4;
                        int32_t const col = elem & 15;
                        p_dst[(m_base + m) * 16 + col] =
                            smem.stage.router_red[0][m][col] + smem.stage.router_red[1][m][col] +
                            smem.stage.router_red[2][m][col] + smem.stage.router_red[3][m][col];
                    }
                    __syncthreads();
                }

                bool const last_k = producer_barrier_arrive(
                    &hdr->base.splitk_cnt[n_blk].val, nullptr, kRouterKSplits, s_tag);
                if (tid == 0) smem.ctrl.flag = last_k ? 1 : 0;
                __syncthreads();

                if (smem.ctrl.flag) {
                    int32_t const total_elems = M * 16;
                    float const* p_base = ws->router_partials +
                                          static_cast<int64_t>(n_blk * kRouterKSplits) * (kHcMaxM * 16);
                    for (int32_t elem = tid; elem < total_elems; elem += kPersistentThreads) {
                        int32_t const m = elem >> 4;
                        int32_t const col = elem & 15;
                        float sum = 0.0f;
#pragma unroll
                        for (int32_t sp = 0; sp < kRouterKSplits; ++sp) {
                            sum += ld_cg_f32(p_base + sp * (kHcMaxM * 16) + m * 16 + col);
                        }
                        ws->router_logits[m * E + first_e + col] = sum;
                    }

                    bool const last_n = producer_barrier_arrive(
                        &hdr->base.phase_cnt[0].val, nullptr, kRouterNBlocks, s_tag);
                    if (tid == 0) smem.ctrl.flag = last_n ? 1 : 0;
                    __syncthreads();

                    if (smem.ctrl.flag) {
                        hc_topk_parallel<E, TOPK>(
                            ws->router_logits, correction_bias, has_bias, bias_is_bf16,
                            score_func, renormalize, routed_scaling_factor,
                            ws->topk_ids, ws->topk_weights, M);

                        hc_build_route_table(
                            ws->topk_ids, ws->topk_weights, &ws->route_tbl, smem.stage.route,
                            M, TOPK, E);

                        fence_acq_rel_gpu();
                        __syncthreads();
                        if (tid == 0) {
                            st_relaxed_gpu_s32(&hdr->base.dag_cursor[0].val, 0);
                            st_relaxed_gpu_s32(&hdr->base.dag_cursor[1].val, 0);
                            st_release_gpu_s32(&hdr->base.phase_sense[0].val, s_tag);
                        }
                        __syncthreads();
                    }
                }
            }
        } else if (task < aux_end) {
            // Aux token task m: parallel Quant X (scalar a1_gscale) + Shared Expert Gate dot
            int32_t const m = task - kRouterTasks;
            bf16 const* x_row = eff_x + static_cast<int64_t>(m) * H;

            if (shared_gate_w != nullptr) {
                float gdot = 0.0f;
                for (int32_t col = tid * 16; col < H; col += kPersistentThreads * 16) {
                    u32x8 const xr = kFusedHcBoundary ? ld_global_coherent_v8(x_row + col)
                                                      : ld_global_nc_v8(x_row + col);
                    u32x8 const wr = ld_global_nc_v8(shared_gate_w + col);
                    __nv_bfloat162 const* xh = reinterpret_cast<__nv_bfloat162 const*>(xr.v);
                    __nv_bfloat162 const* wh = reinterpret_cast<__nv_bfloat162 const*>(wr.v);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float2 const xf = __bfloat1622float2(xh[i]);
                        float2 const wf = __bfloat1622float2(wh[i]);
                        gdot = fmaf(xf.x, wf.x, gdot);
                        gdot = fmaf(xf.y, wf.y, gdot);
                    }
                }
                gdot = warp_reduce_sum_f32(gdot);
                if (lane == 0) smem.ctrl.gdot[warp] = gdot;
                __syncthreads();
                if (tid == 0) {
                    float const tot = smem.ctrl.gdot[0] + smem.ctrl.gdot[1] +
                                      smem.ctrl.gdot[2] + smem.ctrl.gdot[3];
                    ws->shared_gate_out[m] = 1.0f / (1.0f + __expf(-tot));
                }
            }

            if (a1_stride == 0) {
                float const gs = __ldg(a1_gscale);
                if constexpr (kSmallM) {
                    quant_bf16_row_to_dp4a_i8<H, kFusedHcBoundary>(
                        x_row,
                        gs,
                        ws->a_i8 + static_cast<int64_t>(m) * H,
                        ws->a_sf_f32 + static_cast<int64_t>(m) * kHSfK);
                } else {
                    quant_bf16_row_to_nvfp4<H, kFusedHcBoundary>(
                        x_row,
                        gs,
                        ws->a_fp4 + static_cast<int64_t>(m) * kHHalf,
                        ws->a_sf + static_cast<int64_t>(m) * kHSfK);
                }
            }

            (void)producer_barrier_arrive(
                &hdr->base.phase_cnt[1].val, &hdr->base.phase_sense[1].val, M, s_tag);
        } else if constexpr (kFuseShared) {
            // Fused Shared Expert gate_up_proj + SwiGLU (100% concurrent in Phase 0 Wave 0!)
            int32_t const sh_t = task - aux_end;
            hc_shared_gate_up_task<H, I, kSmallM, kSharedFp8, kFusedHcBoundary>(
                eff_x, sh_gu_w, sh_gu_scale, sh_gu_scale_stride, ws->shared_mid, smem, sh_t, M);
            (void)producer_barrier_arrive(
                &hdr->base.phase_cnt[4].val, &hdr->base.phase_sense[4].val, kShGateUpTasks, s_tag);
        }
        __syncthreads();
    }

    // ========================================================================
    // BARRIER 1 (Producer-Only Monotonic Epoch Wait):
    //   Wait until RouteTable (phase_sense[0]), QuantX/SharedGate (phase_sense[1]),
    //   and optional Shared gate_up (phase_sense[4]) are visible in L2!
    // ========================================================================
    consumer_barrier_wait(&hdr->base.phase_sense[0].val, s_tag);
    consumer_barrier_wait(&hdr->base.phase_sense[1].val, s_tag);
    if constexpr (kFuseShared) {
        consumer_barrier_wait(&hdr->base.phase_sense[4].val, s_tag);
    }

    if (tid == 0) {
        smem.ctrl.num_groups = ws->route_tbl.num_groups;
    }
    __syncthreads();
    int32_t const num_groups = smem.ctrl.num_groups;

    // If per-expert a1_gscale[E] is used (a1_stride != 0), quantize grouped routes in parallel.
    if (a1_stride != 0 && num_groups > 0) {
        for (int32_t u = cta; u < num_groups; u += num_ctas) {
            int32_t const eid = ws->route_tbl.g_expert[u];
            int32_t const cnt = ws->route_tbl.g_count[u];
            float const gs = __ldg(a1_gscale + eid);
            for (int32_t j = 0; j < cnt; ++j) {
                int32_t const tok = ws->route_tbl.g_toks[u * kChunkCap + j];
                int32_t const rt = ws->route_tbl.g_routes[u * kChunkCap + j];
                if constexpr (kSmallM) {
                    quant_bf16_row_to_dp4a_i8<H, kFusedHcBoundary>(
                        eff_x + static_cast<int64_t>(tok) * H,
                        gs,
                        ws->a_i8 + static_cast<int64_t>(rt) * H,
                        ws->a_sf_f32 + static_cast<int64_t>(rt) * kHSfK);
                } else {
                    quant_bf16_row_to_nvfp4<H, kFusedHcBoundary>(
                        eff_x + static_cast<int64_t>(tok) * H,
                        gs,
                        ws->a_fp4 + static_cast<int64_t>(rt) * kHHalf,
                        ws->a_sf + static_cast<int64_t>(rt) * kHSfK);
                }
            }
        }
        arrive_and_wait_epoch(&hdr->base.phase_cnt[2].val, &hdr->base.phase_sense[2].val, num_ctas, s_tag);
    }

    // ========================================================================
    // PHASE 1: Static-Bulk (4-tile/CTA L2-local) + Batched Dynamic Tail FC1+SwiGLU+Quant
    //          || Optional Fused Shared Expert down_proj (16 rows/CTA smallM, 64 rows/CTA TC)
    // ========================================================================
    constexpr int32_t kFc1NTiles = I / 16;  // 32 (Qwen4) or 40 (Venus)
    constexpr int32_t kNW13 = 2 * I;
    constexpr int32_t kW13SfN = ((kNW13 + 127) >> 7) << 7;
    constexpr int32_t kW13SfKDiv4 = kHSfK / 4;
    constexpr int32_t kIHalf = I / 2;
    constexpr int32_t kISfK = I / 16;
    constexpr int32_t kShDownTasks = kFuseShared ? (kSmallM ? (H / 16) : (H / 64)) : 0;

    bool const use_fc1_sk2 = kSmallM && (M == 1) && (num_groups > 0) &&
                             (num_groups * kFc1NTiles <= kMaxFc1SplitKTiles) &&
                             (num_groups * kFc1NTiles * 2 + kShDownTasks <= num_ctas);
    int32_t const fc1_sk = use_fc1_sk2 ? 2 : 1;
    int32_t const total_fc1_tasks = num_groups * kFc1NTiles * fc1_sk;
    int32_t const total_phase1_tasks = total_fc1_tasks + kShDownTasks;

    // Static bulk waves (chunks of up to 4 consecutive n_tiles/CTA -> 0 atomics + 4x a_fp4 L2 reuse)
    // leaving ~2 waves for batched dynamic load-balancing tail (eliminates 85-92% of dag_cursor atomics!).
    int32_t const p1_full_waves = total_phase1_tasks / num_ctas;
    int32_t const p1_static_waves = (p1_full_waves > 3) ? (p1_full_waves - 2) : 1;
    int32_t const p1_static_tasks = (p1_full_waves > 0) ? (p1_static_waves * num_ctas) : total_phase1_tasks;
    int32_t const p1_tail_tasks = total_phase1_tasks - p1_static_tasks;
    int32_t const p1_dyn_batch = (p1_tail_tasks > 2 * num_ctas) ? 2 : 1;

    int32_t p1_w_start = 0;
    int32_t p1_j = 0;
    int32_t p1_dyn_cur = 0;
    int32_t p1_dyn_end = 0;
    for (;;) {
        int32_t task;
        if (p1_w_start < p1_static_waves) {
            int32_t const w_cnt = min(4, p1_static_waves - p1_w_start);
            task = p1_w_start * num_ctas + cta * w_cnt + p1_j;
            ++p1_j;
            if (p1_j == w_cnt) {
                p1_j = 0;
                p1_w_start += w_cnt;
            }
            if (task >= total_phase1_tasks) break;
        } else {
            if (p1_tail_tasks <= 0) break;
            if (p1_dyn_cur >= p1_dyn_end) {
                if (tid == 0) {
                    smem.ctrl.task_idx =
                        p1_static_tasks + atom_add_relaxed_gpu_s32(&hdr->base.dag_cursor[0].val, p1_dyn_batch);
                }
                __syncthreads();
                p1_dyn_cur = smem.ctrl.task_idx;
                p1_dyn_end = p1_dyn_cur + p1_dyn_batch;
            }
            task = p1_dyn_cur++;
            if (task >= total_phase1_tasks) break;
        }

        if constexpr (kFuseShared) {
            if (task >= total_fc1_tasks) {
                int32_t const sh_t = task - total_fc1_tasks;
                hc_shared_down_task<H, I, kSmallM, kSharedFp8>(
                    ws->shared_mid, sh_dn_w, sh_dn_scale, sh_dn_scale_stride,
                    ws->shared_out_buf, sh_t, M);
                (void)producer_barrier_arrive(
                    &hdr->base.phase_cnt[5].val, &hdr->base.phase_sense[5].val, kShDownTasks, s_tag);
                continue;
            }
        }

        if constexpr (kSmallM) {
            // Fast DP4A NVFP4 FC1 (2-stage pipelined 256-bit L2::evict_first, 0 transpose_4x4!)
            int32_t const tile_id = use_fc1_sk2 ? (task >> 1) : task;
            int32_t const k_sp = use_fc1_sk2 ? (task & 1) : 0;
            int32_t const u = tile_id / kFc1NTiles;
            int32_t const n_tile = tile_id % kFc1NTiles;
            int32_t const eid = ws->route_tbl.g_expert[u];
            int32_t const cnt = ws->route_tbl.g_count[u];

            int32_t const r = warp * 8 + q;  // 0..31 (0..15 = up, 16..31 = gate)
            int32_t const grow = (r < 16 ? 0 : I) + n_tile * 16 + (r & 15);
            uint8_t const* wrow = w13 + (static_cast<int64_t>(eid) * kNW13 + grow) * kHHalf;
            constexpr bool kUseCsf = (kCsfMode != 0);
            constexpr bool kUseCsfV1 = (kCsfMode == 1);
            constexpr bool kUseCsfFw4 = (kCsfMode == 2);
            uint8_t const* sfe = kUseCsf
                ? nullptr
                : (w13_sf + static_cast<int64_t>(eid) * (static_cast<int64_t>(kW13SfN) * kHSfK));

            constexpr int32_t kHQ = kHSfK / 4;   // 32 (Qwen4) or 40 (Venus)
            constexpr int32_t kQIters = kHQ / 4; // 8 (Qwen4) or 10 (Venus)
            constexpr int32_t kW13N16 = kNW13 / 16;
            int32_t const i_start = use_fc1_sk2 ? (k_sp * (kQIters / 2)) : 0;
            int32_t const i_end = use_fc1_sk2 ? (i_start + (kQIters / 2)) : kQIters;
            int64_t const g_up_base = kUseCsf
                ? ((static_cast<int64_t>(eid) * kW13N16 + n_tile) * kHQ)
                : 0;
            int64_t const g_gt_base = kUseCsf
                ? (g_up_base + static_cast<int64_t>(kFc1NTiles) * kHQ)
                : 0;
            auto const w13_csf = quasar::csf::CsfScaleReader::make(w13_sf, w13_sf_offsets);
            auto const w13_fw4 = quasar::csf::CsfFw4ScaleReader::make(
                reinterpret_cast<uint32_t const*>(w13_sf),
                reinterpret_cast<uint8_t const*>(w13_sf_offsets));
            int64_t const g_row_base = (r < 16) ? g_up_base : g_gt_base;

            int64_t a_row_idx[kSmallMThreshold];
#pragma unroll
            for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) {
                if (rk < cnt) {
                    a_row_idx[rk] = static_cast<int64_t>(
                        a1_stride == 0
                            ? ws->route_tbl.g_toks[u * kChunkCap + rk]
                            : ws->route_tbl.g_routes[u * kChunkCap + rk]);
                } else {
                    a_row_idx[rk] = 0;
                }
            }

            // 2-stage software-pipelined 256-bit L2::evict_first weight prefetch
            u32x8 wv[2];
            uint32_t sv[2] = {0u, 0u};
            (void)sv;
            int32_t const q_init0 = c + 4 * i_start;
            int32_t const q_init1 = c + 4 * (i_start + 1);
            wv[0] = ld_global_evict_v8(wrow + static_cast<int64_t>(q_init0) * 32);
            wv[1] = ld_global_evict_v8(wrow + static_cast<int64_t>(q_init1) * 32);
            if constexpr (!kUseCsf) {
                sv[0] = ld_u32_nc(sfe + sf_quad_offset(grow, q_init0, kHQ));
                sv[1] = ld_u32_nc(sfe + sf_quad_offset(grow, q_init1, kHQ));
            } else if constexpr (kUseCsfFw4) {
                sv[0] = w13_fw4.decode_4bytes(g_row_base + q_init0, static_cast<uint32_t>(r & 15));
                sv[1] = w13_fw4.decode_4bytes(g_row_base + q_init1, static_cast<uint32_t>(r & 15));
            }

            float acc[kSmallMThreshold];
#pragma unroll
            for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) acc[rk] = 0.0f;

            for (int32_t it = i_start; it < i_end; ++it) {
                int32_t const qq = c + 4 * it;
                int32_t const slot = (it - i_start) & 1;

                uint32_t sv_cur;
                if constexpr (kUseCsfV1) {
                    int32_t const q_base = 4 * it;
                    uint32_t const p_up = w13_csf.decode_group_warp_u32<64>(g_up_base + q_base + warp);
                    uint32_t const p_gt = w13_csf.decode_group_warp_u32<64>(g_gt_base + q_base + warp);
                    if (lane < 16) {
                        smem.stage.dp4a.csf_sf[slot][0][warp][lane] = p_up;
                        smem.stage.dp4a.csf_sf[slot][1][warp][lane] = p_gt;
                    }
                    __syncthreads();
                    sv_cur = smem.stage.dp4a.csf_sf[slot][r >> 4][c][r & 15];
                } else {
                    sv_cur = sv[slot];
                }

                int2 wi[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8(wv[slot].v[k]);
                float wsf[4];
#pragma unroll
                for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv_cur >> (8 * b)) & 0xFFu);

                if (it + 2 < i_end) {
                    int32_t const qn = c + 4 * (it + 2);
                    wv[slot] = ld_global_evict_v8(wrow + static_cast<int64_t>(qn) * 32);
                    if constexpr (!kUseCsf) {
                        sv[slot] = ld_u32_nc(sfe + sf_quad_offset(grow, qn, kHQ));
                    } else if constexpr (kUseCsfFw4) {
                        sv[slot] = w13_fw4.decode_4bytes(g_row_base + qn, static_cast<uint32_t>(r & 15));
                    }
                }

#pragma unroll
                for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) {
                    if (rk >= cnt) break;
                    int8_t const* x_base = ws->a_i8 + a_row_idx[rk] * H + qq * 64;
                    float const* xsf_base = ws->a_sf_f32 + a_row_idx[rk] * kHSfK + qq * 4;
                    float part = 0.0f;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        int4 const xv = ld_global_coherent_i4(x_base + b * 16);
                        int32_t s = 0;
                        s = __dp4a(wi[b * 2 + 0].x, xv.x, s);
                        s = __dp4a(wi[b * 2 + 0].y, xv.y, s);
                        s = __dp4a(wi[b * 2 + 1].x, xv.z, s);
                        s = __dp4a(wi[b * 2 + 1].y, xv.w, s);
                        part = fmaf(static_cast<float>(s), wsf[b] * xsf_base[b], part);
                    }
                    acc[rk] += part;
                }
            }

            float const alpha = __ldg(g1_alpha + eid) * 0.25f;
            if (use_fc1_sk2) {
                // M == 1, cnt == 1, 2-way CTA split-K merge
                float v = acc[0];
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                if (c == 0) {
                    ws->fc1_splitk_partials[k_sp][tile_id][r] = v * alpha;
                }
                bool const last_sk = producer_barrier_arrive(
                    &hdr->base.splitk_cnt[tile_id].val, nullptr, 2, s_tag);
                if (tid == 0) smem.ctrl.flag = last_sk ? 1 : 0;
                __syncthreads();

                if (smem.ctrl.flag) {
                    if (tid < 16) {
                        uint32_t const half_mask = 0x0000FFFFu;
                        float const gs = __ldg(a2_gscale + eid * a2_stride);
                        float const up_v = bf16_round(
                            ld_cg_f32(&ws->fc1_splitk_partials[0][tile_id][tid]) +
                            ld_cg_f32(&ws->fc1_splitk_partials[1][tile_id][tid]));
                        float const gt_v = bf16_round(
                            ld_cg_f32(&ws->fc1_splitk_partials[0][tile_id][16 + tid]) +
                            ld_cg_f32(&ws->fc1_splitk_partials[1][tile_id][16 + tid]));
                        float const sig = rcp_approx(1.0f + __expf(-gt_v));
                        float const act = bf16_round((gt_v * sig) * up_v);

                        float amax = fabsf(act);
                        amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 8));
                        amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 4));
                        amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));

                        float sf_val;
                        (void)to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
                        float const out_scale = (amax != 0.0f && sf_val != 0.0f)
                                                    ? rcp_approx(sf_val * rcp_approx(gs))
                                                    : 0.0f;
                        uint32_t const nib = static_cast<uint32_t>(
                            cvt_e2m1x2_f32(act * out_scale, 0.0f) & 0xFu);

                        uint32_t word = nib << ((tid & 7) * 4);
                        word |= __shfl_xor_sync(half_mask, word, 1);
                        word |= __shfl_xor_sync(half_mask, word, 2);
                        word |= __shfl_xor_sync(half_mask, word, 4);
                        uint32_t const word_hi = __shfl_xor_sync(half_mask, word, 8);
                        if (tid == 0) {
                            int32_t const rt = ws->route_tbl.g_routes[u * kChunkCap];
                            int2 const i0 = fp4x8_to_i8(word);
                            int2 const i1 = fp4x8_to_i8(word_hi);
                            *reinterpret_cast<int4*>(
                                ws->inter_i8 + static_cast<int64_t>(rt) * I + n_tile * 16) =
                                make_int4(i0.x, i0.y, i1.x, i1.y);
                            ws->inter_sf_f32[static_cast<int64_t>(rt) * kISfK + n_tile] = sf_val;
                        }
                    }
                    signal_expert_fc1_done(hdr->hc_exp_cnt, hdr->hc_exp_sense, u, kFc1NTiles, s_tag);
                }
            } else {
                // Non-split-K DP4A FC1 epilogue (M = 1..4)
#pragma unroll
                for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) {
                    if (rk >= cnt) break;
                    float v = acc[rk];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    if (c == 0) smem.stage.dp4a.dot[r][rk] = v * alpha;
                }
                __syncthreads();

                int32_t const tok_in_g = tid >> 4;  // 0..7 half-warps (cnt <= 4!)
                int32_t const ch = tid & 15;
                uint32_t const half_mask = 0x0000FFFFu << (lane & 16);
                if (tok_in_g < cnt) {
                    float const gs = __ldg(a2_gscale + eid * a2_stride);
                    float const up_v = bf16_round(smem.stage.dp4a.dot[ch][tok_in_g]);
                    float const gt_v = bf16_round(smem.stage.dp4a.dot[16 + ch][tok_in_g]);
                    float const sig = rcp_approx(1.0f + __expf(-gt_v));
                    float const act = bf16_round((gt_v * sig) * up_v);

                    float amax = fabsf(act);
                    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));

                    float sf_val;
                    (void)to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
                    float const out_scale = (amax != 0.0f && sf_val != 0.0f)
                                                ? rcp_approx(sf_val * rcp_approx(gs))
                                                : 0.0f;
                    uint32_t const nib = static_cast<uint32_t>(
                        cvt_e2m1x2_f32(act * out_scale, 0.0f) & 0xFu);

                    uint32_t word = nib << ((ch & 7) * 4);
                    word |= __shfl_xor_sync(half_mask, word, 1);
                    word |= __shfl_xor_sync(half_mask, word, 2);
                    word |= __shfl_xor_sync(half_mask, word, 4);
                    uint32_t const word_hi = __shfl_xor_sync(half_mask, word, 8);
                    if (ch == 0) {
                        int32_t const rt = ws->route_tbl.g_routes[u * kChunkCap + tok_in_g];
                        int2 const i0 = fp4x8_to_i8(word);
                        int2 const i1 = fp4x8_to_i8(word_hi);
                        *reinterpret_cast<int4*>(
                            ws->inter_i8 + static_cast<int64_t>(rt) * I + n_tile * 16) =
                            make_int4(i0.x, i0.y, i1.x, i1.y);
                        ws->inter_sf_f32[static_cast<int64_t>(rt) * kISfK + n_tile] = sf_val;
                    }
                }
                signal_expert_fc1_done(hdr->hc_exp_cnt, hdr->hc_exp_sense, u, kFc1NTiles, s_tag);
            }
        } else {
            // M = 5..16: Proven Transposed SM120 m16n8k64 NVFP4 FC1 + SwiGLU + Quant
            constexpr int32_t kK64Total = H / 64;
            constexpr int32_t kK64PerWarp = kK64Total / kPersistentWarps;
            constexpr int32_t kFc1FullV8 = kK64PerWarp / 4;
            constexpr int32_t kFc1TailK64 = kK64PerWarp & 3;
            bool const load_sfa = (c < 2);

            int32_t const u = task / kFc1NTiles;
            int32_t const n_tile = task % kFc1NTiles;
            int32_t const eid = ws->route_tbl.g_expert[u];
            int32_t const cnt = ws->route_tbl.g_count[u];

            constexpr bool kUseCsf = (kCsfMode != 0);
            constexpr bool kUseCsfV1 = (kCsfMode == 1);
            constexpr bool kUseCsfFw4 = (kCsfMode == 2);
            uint8_t const* w_e = w13 + static_cast<int64_t>(eid) * (static_cast<int64_t>(kNW13) * kHHalf);
            uint8_t const* sfw_e = kUseCsf
                ? nullptr
                : (w13_sf + static_cast<int64_t>(eid) * (static_cast<int64_t>(kW13SfN) * kHSfK));

            constexpr int32_t kW13N16 = kNW13 / 16;
            int64_t const g_up_base = kUseCsf
                ? ((static_cast<int64_t>(eid) * kW13N16 + n_tile) * kK64Total)
                : 0;
            int64_t const g_gt_base = kUseCsf
                ? (g_up_base + static_cast<int64_t>(kFc1NTiles) * kK64Total)
                : 0;
            auto const w13_csf = quasar::csf::CsfScaleReader::make(w13_sf, w13_sf_offsets);
            auto const w13_fw4 = quasar::csf::CsfFw4ScaleReader::make(
                reinterpret_cast<uint32_t const*>(w13_sf),
                reinterpret_cast<uint8_t const*>(w13_sf_offsets));

            int32_t const ch_base = n_tile * 16;
            int32_t const up_r0 = ch_base + q;
            int32_t const up_r1 = up_r0 + 8;
            int32_t const gt_r0 = I + up_r0;
            int32_t const gt_r1 = I + up_r1;

            uint8_t const* wu0_base = w_e + static_cast<int64_t>(up_r0) * kHHalf;
            uint8_t const* wu1_base = w_e + static_cast<int64_t>(up_r1) * kHHalf;
            uint8_t const* wg0_base = w_e + static_cast<int64_t>(gt_r0) * kHHalf;
            uint8_t const* wg1_base = w_e + static_cast<int64_t>(gt_r1) * kHHalf;

            int32_t const sf_up_r = ch_base + q + 8 * (c & 1);
            int32_t const sf_gt_r = I + sf_up_r;
            uint8_t const* sfw_up_row = kUseCsf ? nullptr : sf_128x4_row_ptr(sfw_e, kW13SfKDiv4, sf_up_r);
            uint8_t const* sfw_gt_row = kUseCsf ? nullptr : sf_128x4_row_ptr(sfw_e, kW13SfKDiv4, sf_gt_r);

            bool const tok_valid = (q < cnt);
            int64_t const a_row_idx = tok_valid
                ? static_cast<int64_t>(a1_stride == 0
                                           ? ws->route_tbl.g_toks[u * kChunkCap + q]
                                           : ws->route_tbl.g_routes[u * kChunkCap + q])
                : 0;
            uint8_t const* a_row_ptr = ws->a_fp4 + a_row_idx * kHHalf;
            uint8_t const* asf_row_ptr = ws->a_sf + a_row_idx * kHSfK;

            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;

            int32_t const k64_warp_base = warp * kK64PerWarp;
#pragma unroll
            for (int32_t step = 0; step < kFc1FullV8; ++step) {
                int32_t const k64_base = k64_warp_base + step * 4;
                int64_t const k_byte = static_cast<int64_t>(k64_base) * 32 + c * 32;
                u32x8 const wu0 = ld_global_evict_v8(wu0_base + k_byte);
                u32x8 const wu1 = ld_global_evict_v8(wu1_base + k_byte);
                u32x8 const wg0 = ld_global_evict_v8(wg0_base + k_byte);
                u32x8 const wg1 = ld_global_evict_v8(wg1_base + k_byte);

                uint32_t ua0[4], ua2[4], ua1[4], ua3[4];
                transpose_4x4(wu0.v[0], wu0.v[1], wu0.v[2], wu0.v[3], c, ua0[0], ua0[1], ua0[2], ua0[3]);
                transpose_4x4(wu0.v[4], wu0.v[5], wu0.v[6], wu0.v[7], c, ua2[0], ua2[1], ua2[2], ua2[3]);
                transpose_4x4(wu1.v[0], wu1.v[1], wu1.v[2], wu1.v[3], c, ua1[0], ua1[1], ua1[2], ua1[3]);
                transpose_4x4(wu1.v[4], wu1.v[5], wu1.v[6], wu1.v[7], c, ua3[0], ua3[1], ua3[2], ua3[3]);

                uint32_t ga0[4], ga2[4], ga1[4], ga3[4];
                transpose_4x4(wg0.v[0], wg0.v[1], wg0.v[2], wg0.v[3], c, ga0[0], ga0[1], ga0[2], ga0[3]);
                transpose_4x4(wg0.v[4], wg0.v[5], wg0.v[6], wg0.v[7], c, ga2[0], ga2[1], ga2[2], ga2[3]);
                transpose_4x4(wg1.v[0], wg1.v[1], wg1.v[2], wg1.v[3], c, ga1[0], ga1[1], ga1[2], ga1[3]);
                transpose_4x4(wg1.v[4], wg1.v[5], wg1.v[6], wg1.v[7], c, ga3[0], ga3[1], ga3[2], ga3[3]);

#pragma unroll
                for (int32_t s = 0; s < 4; ++s) {
                    int32_t const ks = k64_base + s;
                    uint32_t sfa_u, sfa_g;
                    if constexpr (kUseCsfFw4) {
                        sfa_u = w13_fw4.decode_nvfp4_16x4_mma_sfa(g_up_base + ks);
                        sfa_g = w13_fw4.decode_nvfp4_16x4_mma_sfa(g_gt_base + ks);
                    } else if constexpr (kUseCsfV1) {
                        sfa_u = w13_csf.decode_nvfp4_16x4_mma_sfa(g_up_base + ks);
                        sfa_g = w13_csf.decode_nvfp4_16x4_mma_sfa(g_gt_base + ks);
                    } else {
                        int64_t const sf_off = static_cast<int64_t>(ks) * 512;
                        uint32_t const sfa_u_r = load_sfa ? ld_u32_nc(sfw_up_row + sf_off) : 0u;
                        uint32_t const sfa_g_r = load_sfa ? ld_u32_nc(sfw_gt_row + sf_off) : 0u;
                        sfa_u = __shfl_sync(0xFFFFFFFFu, sfa_u_r, lane & ~2);
                        sfa_g = __shfl_sync(0xFFFFFFFFu, sfa_g_r, lane & ~2);
                    }

                    uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                    if (tok_valid) {
                        int64_t const b_off = static_cast<int64_t>(ks) * 32 + c * 4;
                        b0 = ld_u32_coherent(a_row_ptr + b_off);
                        b1 = ld_u32_coherent(a_row_ptr + b_off + 16);
                        sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks) * 4);
                    }
                    nvfp4_mma_m16n8k64(u0, u1, u2, u3, ua0[s], ua1[s], ua2[s], ua3[s], b0, b1, sfa_u, sfb);
                    nvfp4_mma_m16n8k64(g0, g1, g2, g3, ga0[s], ga1[s], ga2[s], ga3[s], b0, b1, sfa_g, sfb);
                }
            }

            if constexpr (kFc1TailK64 == 2) {
                int32_t const ks_cur = k64_warp_base + kFc1FullV8 * 4;
                int64_t const k_byte = static_cast<int64_t>(ks_cur) * 32 + c * 16;
                uint4 const twu0 = ld_global_evict_v4(wu0_base + k_byte);
                uint4 const twu1 = ld_global_evict_v4(wu1_base + k_byte);
                uint4 const twg0 = ld_global_evict_v4(wg0_base + k_byte);
                uint4 const twg1 = ld_global_evict_v4(wg1_base + k_byte);

                uint32_t tua0[2], tua2[2], tua1[2], tua3[2];
                transpose_4x4(twu0.x, twu0.y, twu0.z, twu0.w, c, tua0[0], tua2[0], tua0[1], tua2[1]);
                transpose_4x4(twu1.x, twu1.y, twu1.z, twu1.w, c, tua1[0], tua3[0], tua1[1], tua3[1]);

                uint32_t tga0[2], tga2[2], tga1[2], tga3[2];
                transpose_4x4(twg0.x, twg0.y, twg0.z, twg0.w, c, tga0[0], tga2[0], tga0[1], tga2[1]);
                transpose_4x4(twg1.x, twg1.y, twg1.z, twg1.w, c, tga1[0], tga3[0], tga1[1], tga3[1]);

#pragma unroll
                for (int32_t s = 0; s < 2; ++s) {
                    int32_t const ks = ks_cur + s;
                    uint32_t sfa_u, sfa_g;
                    if constexpr (kUseCsfFw4) {
                        sfa_u = w13_fw4.decode_nvfp4_16x4_mma_sfa(g_up_base + ks);
                        sfa_g = w13_fw4.decode_nvfp4_16x4_mma_sfa(g_gt_base + ks);
                    } else if constexpr (kUseCsfV1) {
                        sfa_u = w13_csf.decode_nvfp4_16x4_mma_sfa(g_up_base + ks);
                        sfa_g = w13_csf.decode_nvfp4_16x4_mma_sfa(g_gt_base + ks);
                    } else {
                        int64_t const sf_off = static_cast<int64_t>(ks) * 512;
                        uint32_t const sfa_u_r = load_sfa ? ld_u32_nc(sfw_up_row + sf_off) : 0u;
                        uint32_t const sfa_g_r = load_sfa ? ld_u32_nc(sfw_gt_row + sf_off) : 0u;
                        sfa_u = __shfl_sync(0xFFFFFFFFu, sfa_u_r, lane & ~2);
                        sfa_g = __shfl_sync(0xFFFFFFFFu, sfa_g_r, lane & ~2);
                    }

                    uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                    if (tok_valid) {
                        int64_t const b_off = static_cast<int64_t>(ks) * 32 + c * 4;
                        b0 = ld_u32_coherent(a_row_ptr + b_off);
                        b1 = ld_u32_coherent(a_row_ptr + b_off + 16);
                        sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks) * 4);
                    }
                    nvfp4_mma_m16n8k64(u0, u1, u2, u3, tua0[s], tua1[s], tua2[s], tua3[s], b0, b1, sfa_u, sfb);
                    nvfp4_mma_m16n8k64(g0, g1, g2, g3, tga0[s], tga1[s], tga2[s], tga3[s], b0, b1, sfa_g, sfb);
                }
            }

            int32_t const m0 = c * 2;
            int32_t const m1 = m0 + 1;
            smem.stage.fc1_red[warp][0][m0][q] = u0;
            smem.stage.fc1_red[warp][0][m1][q] = u1;
            smem.stage.fc1_red[warp][0][m0][q + 8] = u2;
            smem.stage.fc1_red[warp][0][m1][q + 8] = u3;
            smem.stage.fc1_red[warp][1][m0][q] = g0;
            smem.stage.fc1_red[warp][1][m1][q] = g1;
            smem.stage.fc1_red[warp][1][m0][q + 8] = g2;
            smem.stage.fc1_red[warp][1][m1][q + 8] = g3;
            __syncthreads();

            int32_t const tok_in_g = tid >> 4;
            int32_t const ch = tid & 15;
            uint32_t const half_mask = 0x0000FFFFu << (lane & 16);
            if (tok_in_g < cnt) {
                float const alpha = __ldg(g1_alpha + eid);
                float const gs = __ldg(a2_gscale + eid * a2_stride);
                float const up_v = smem.stage.fc1_red[0][0][tok_in_g][ch] +
                                   smem.stage.fc1_red[1][0][tok_in_g][ch] +
                                   smem.stage.fc1_red[2][0][tok_in_g][ch] +
                                   smem.stage.fc1_red[3][0][tok_in_g][ch];
                float const gt_v = smem.stage.fc1_red[0][1][tok_in_g][ch] +
                                   smem.stage.fc1_red[1][1][tok_in_g][ch] +
                                   smem.stage.fc1_red[2][1][tok_in_g][ch] +
                                   smem.stage.fc1_red[3][1][tok_in_g][ch];
                float const up_a = up_v * alpha;
                float const gt_a = gt_v * alpha;
                float const sig = rcp_approx(1.0f + __expf(-gt_a));
                float const act = bf16_round((gt_a * sig) * up_a);

                float amax = fabsf(act);
                amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));

                float sf_val;
                uint8_t const sf_code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf_val);
                float const out_scale = (amax != 0.0f && sf_val != 0.0f)
                                            ? rcp_approx(sf_val * rcp_approx(gs))
                                            : 0.0f;
                uint32_t const nib = static_cast<uint32_t>(cvt_e2m1x2_f32(act * out_scale, 0.0f) & 0xFu);

                uint32_t word = nib << ((ch & 7) * 4);
                word |= __shfl_xor_sync(half_mask, word, 1);
                word |= __shfl_xor_sync(half_mask, word, 2);
                word |= __shfl_xor_sync(half_mask, word, 4);
                uint32_t const word_hi = __shfl_xor_sync(half_mask, word, 8);
                if (ch == 0) {
                    int32_t const rt = ws->route_tbl.g_routes[u * kChunkCap + tok_in_g];
                    int64_t const dst = static_cast<int64_t>(rt) * kISfK + n_tile;
                    *reinterpret_cast<uint2*>(ws->inter_fp4 + dst * 8) = make_uint2(word, word_hi);
                    ws->inter_sf[dst] = sf_code;
                }
            }

            signal_expert_fc1_done(hdr->hc_exp_cnt, hdr->hc_exp_sense, u, kFc1NTiles, s_tag);
        }
    }

    // ========================================================================
    // PHASE 2 (ZERO Global Barrier from Phase 1 AND ZERO Barrier 2 to Epilogue!):
    //   - Spins ONLY on per-expert exp_sense[u] == s_tag!
    //   - Static Wave-0 + dynamic tail!
    //   - Per-`h_tile` `s_last` arrival on hdr->tile_cnt[h_tile]: the last expert group
    //     finishing `h_tile` immediately executes deterministic canonical Top-K FP32 sum
    //     + optional sigmoid(shared_gate) * shared_out directly into out[M, H]!
    // ========================================================================
    constexpr int32_t kI64 = I / 64;          // 8 (Qwen4) or 10 (Venus)
    constexpr int32_t kW2SfN = ((H + 127) >> 7) << 7;
    constexpr int32_t kW2SfKDiv4 = kISfK / 4;

    bool const use_fc2_32 = kSmallM && ((kI64 % 4) == 0) && (num_groups > 0) &&
                            ((H / 32) <= kMaxTileSlots) &&
                            (num_groups * (H / 32) <= num_ctas);
    int32_t const fc2_tile_rows = use_fc2_32 ? 32 : 64;
    int32_t const fc2_h_tiles = H / fc2_tile_rows;  // 64 (Qwen4 M=1), 32 (Qwen4 M>=2), 40 (Venus)
    int32_t const total_fc2_tasks = num_groups * fc2_h_tiles;

    bf16 const* const eff_shared_out = kFuseShared ? ws->shared_out_buf : shared_out;
    bool const fuse_shared_epilogue = kFuseShared || (shared_out != nullptr && shared_gate_w != nullptr);
    bool const has_shared_gate = (shared_gate_w != nullptr);

    int32_t const p2_full_waves = total_fc2_tasks / num_ctas;
    int32_t const p2_static_waves = (p2_full_waves > 3) ? (p2_full_waves - 2) : 1;
    int32_t const p2_static_tasks = (p2_full_waves > 0) ? (p2_static_waves * num_ctas) : total_fc2_tasks;
    int32_t const p2_tail_tasks = total_fc2_tasks - p2_static_tasks;
    int32_t const p2_dyn_batch = (p2_tail_tasks > 2 * num_ctas) ? 2 : 1;

    int32_t p2_w_start = 0;
    int32_t p2_j = 0;
    int32_t p2_dyn_cur = 0;
    int32_t p2_dyn_end = 0;
    for (;;) {
        int32_t task;
        if (p2_w_start < p2_static_waves) {
            int32_t const w_cnt = min(4, p2_static_waves - p2_w_start);
            task = p2_w_start * num_ctas + cta * w_cnt + p2_j;
            ++p2_j;
            if (p2_j == w_cnt) {
                p2_j = 0;
                p2_w_start += w_cnt;
            }
            if (task >= total_fc2_tasks) break;
        } else {
            if (p2_tail_tasks <= 0) break;
            if (p2_dyn_cur >= p2_dyn_end) {
                if (tid == 0) {
                    smem.ctrl.task_idx =
                        p2_static_tasks + atom_add_relaxed_gpu_s32(&hdr->base.dag_cursor[1].val, p2_dyn_batch);
                }
                __syncthreads();
                p2_dyn_cur = smem.ctrl.task_idx;
                p2_dyn_end = p2_dyn_cur + p2_dyn_batch;
            }
            task = p2_dyn_cur++;
            if (task >= total_fc2_tasks) break;
        }

        int32_t const u = task / fc2_h_tiles;
        int32_t const h_tile = task % fc2_h_tiles;

        // Per-expert zero-barrier acquire wait!
        wait_expert_fc1_done(hdr->hc_exp_sense, u, s_tag);

        int32_t const eid = ws->route_tbl.g_expert[u];
        int32_t const cnt = ws->route_tbl.g_count[u];

        constexpr bool kUseCsf = (kCsfMode != 0);
        constexpr bool kUseCsfV1 = (kCsfMode == 1);
        constexpr bool kUseCsfFw4 = (kCsfMode == 2);
        uint8_t const* w2_e = w2 + static_cast<int64_t>(eid) * (static_cast<int64_t>(H) * kIHalf);
        uint8_t const* sf2_e = kUseCsf
            ? nullptr
            : (w2_sf + static_cast<int64_t>(eid) * (static_cast<int64_t>(kW2SfN) * kISfK));
        constexpr int32_t kW2N16 = H / 16;
        auto const w2_csf = quasar::csf::CsfScaleReader::make(w2_sf, w2_sf_offsets);
        auto const w2_fw4 = quasar::csf::CsfFw4ScaleReader::make(
            reinterpret_cast<uint32_t const*>(w2_sf),
            reinterpret_cast<uint8_t const*>(w2_sf_offsets));

        if constexpr (kSmallM) {
            // Fast DP4A NVFP4 FC2 (2-stage pipelined 256-bit L2::evict_first, 0 transpose_4x4!)
            int32_t rt_arr[kSmallMThreshold];
            float wt_arr[kSmallMThreshold];
#pragma unroll
            for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) {
                if (rk < cnt) {
                    rt_arr[rk] = ws->route_tbl.g_routes[u * kChunkCap + rk];
                    wt_arr[rk] = ws->route_tbl.g_weights[u * kChunkCap + rk];
                } else {
                    rt_arr[rk] = 0;
                    wt_arr[rk] = 0.0f;
                }
            }

            float const alpha2 = __ldg(g2_alpha + eid) * 0.25f;

            bool done_fc2 = false;
            if constexpr ((kI64 % 4) == 0) {
                if (use_fc2_32) {
                    done_fc2 = true;
                    // 32 rows/CTA, 4 lanes/row (q0 = c in 0..3), 2 K-iters on Qwen4 I=512!
                    constexpr int32_t kIters4 = kI64 / 4;  // 2 on Qwen4
                    int32_t const r = warp * 8 + q;
                    int32_t const grow = h_tile * 32 + r;
                    uint8_t const* wrow = w2_e + static_cast<int64_t>(grow) * kIHalf;
                    int64_t const g_w2_0 = kUseCsf
                        ? ((static_cast<int64_t>(eid) * kW2N16 + h_tile * 2) * kI64)
                        : 0;
                    int64_t const g_w2_1 = kUseCsf ? (g_w2_0 + kI64) : 0;
                    int64_t const g_w2_row = (r < 16) ? g_w2_0 : g_w2_1;

                    u32x8 wv[2];
                    uint32_t sv[2] = {0u, 0u};
                    (void)sv;
                    wv[0] = ld_global_evict_v8(wrow + static_cast<int64_t>(c) * 32);
                    if constexpr (!kUseCsf) {
                        sv[0] = ld_u32_nc(sf2_e + sf_quad_offset(grow, c, kI64));
                    } else if constexpr (kUseCsfFw4) {
                        sv[0] = w2_fw4.decode_4bytes(g_w2_row + c, static_cast<uint32_t>(r & 15));
                    }
                    if constexpr (kIters4 >= 2) {
                        wv[1] = ld_global_evict_v8(wrow + static_cast<int64_t>(c + 4) * 32);
                        if constexpr (!kUseCsf) {
                            sv[1] = ld_u32_nc(sf2_e + sf_quad_offset(grow, c + 4, kI64));
                        } else if constexpr (kUseCsfFw4) {
                            sv[1] = w2_fw4.decode_4bytes(g_w2_row + (c + 4), static_cast<uint32_t>(r & 15));
                        }
                    }

                    float part[kSmallMThreshold];
#pragma unroll
                    for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) part[rk] = 0.0f;

#pragma unroll
                    for (int32_t it = 0; it < kIters4; ++it) {
                        int32_t const qq = c + 4 * it;
                        int32_t const slot = it & 1;

                        uint32_t sv_cur;
                        if constexpr (kUseCsfV1) {
                            int32_t const q_base = 4 * it;
                            uint32_t const p0 = w2_csf.decode_group_warp_u32<64>(g_w2_0 + q_base + warp);
                            uint32_t const p1 = w2_csf.decode_group_warp_u32<64>(g_w2_1 + q_base + warp);
                            if (lane < 16) {
                                smem.stage.dp4a.csf_sf[slot][0][warp][lane] = p0;
                                smem.stage.dp4a.csf_sf[slot][1][warp][lane] = p1;
                            }
                            __syncthreads();
                            sv_cur = smem.stage.dp4a.csf_sf[slot][r >> 4][c][r & 15];
                        } else {
                            sv_cur = sv[slot];
                        }

                        int2 wi[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8(wv[slot].v[k]);
                        float wsf[4];
#pragma unroll
                        for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv_cur >> (8 * b)) & 0xFFu);
                        if (it + 2 < kIters4) {
                            int32_t const qn = c + 4 * (it + 2);
                            wv[slot] = ld_global_evict_v8(wrow + static_cast<int64_t>(qn) * 32);
                            if constexpr (!kUseCsf) {
                                sv[slot] = ld_u32_nc(sf2_e + sf_quad_offset(grow, qn, kI64));
                            } else if constexpr (kUseCsfFw4) {
                                sv[slot] = w2_fw4.decode_4bytes(g_w2_row + qn, static_cast<uint32_t>(r & 15));
                            }
                        }
#pragma unroll
                        for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) {
                            if (rk >= cnt) break;
                            int8_t const* h_base = ws->inter_i8 + static_cast<int64_t>(rt_arr[rk]) * I + qq * 64;
                            float const* hsf_base = ws->inter_sf_f32 + static_cast<int64_t>(rt_arr[rk]) * kISfK + qq * 4;
                            float p = 0.0f;
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                int4 const hv = ld_global_coherent_i4(h_base + b * 16);
                                int32_t s = 0;
                                s = __dp4a(wi[b * 2 + 0].x, hv.x, s);
                                s = __dp4a(wi[b * 2 + 0].y, hv.y, s);
                                s = __dp4a(wi[b * 2 + 1].x, hv.z, s);
                                s = __dp4a(wi[b * 2 + 1].y, hv.w, s);
                                p = fmaf(static_cast<float>(s), wsf[b] * hsf_base[b], p);
                            }
                            part[rk] += p;
                        }
                    }
#pragma unroll
                    for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) {
                        if (rk >= cnt) break;
                        float v = part[rk];
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                        if (c == 0) {
                            ws->fc2_partials[static_cast<int64_t>(rt_arr[rk]) * H + grow] =
                                v * alpha2 * wt_arr[rk];
                        }
                    }
                }
            }
            if (!done_fc2) {
                // 64 rows/CTA, 2 lanes/row (q0 = lane & 1), 4 K-iters Qwen4 / 5 K-iters Venus!
                // Note: each warp owns 1 exact 16-row tile -> ZERO SMEM & ZERO __syncthreads() for CSF!
                constexpr int32_t kIters2 = kI64 / 2;
                int32_t const q0 = lane & 1;
                int32_t const local_row = lane >> 1;
                int32_t const grow = h_tile * 64 + warp * 16 + local_row;
                uint8_t const* wrow = w2_e + static_cast<int64_t>(grow) * kIHalf;
                int64_t const g_w2_base = kUseCsf
                    ? ((static_cast<int64_t>(eid) * kW2N16 + (h_tile * 4 + warp)) * kI64)
                    : 0;

                u32x8 wv[2];
                uint32_t sv[2] = {0u, 0u};
                (void)sv;
                wv[0] = ld_global_evict_v8(wrow + static_cast<int64_t>(q0) * 32);
                wv[1] = ld_global_evict_v8(wrow + static_cast<int64_t>(q0 + 2) * 32);
                if constexpr (!kUseCsf) {
                    sv[0] = ld_u32_nc(sf2_e + sf_quad_offset(grow, q0, kI64));
                    sv[1] = ld_u32_nc(sf2_e + sf_quad_offset(grow, q0 + 2, kI64));
                } else if constexpr (kUseCsfFw4) {
                    sv[0] = w2_fw4.decode_4bytes(g_w2_base + q0, static_cast<uint32_t>(local_row));
                    sv[1] = w2_fw4.decode_4bytes(g_w2_base + (q0 + 2), static_cast<uint32_t>(local_row));
                }

                float part[kSmallMThreshold];
#pragma unroll
                for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) part[rk] = 0.0f;

#pragma unroll
                for (int32_t it = 0; it < kIters2; ++it) {
                    int32_t const qq = q0 + 2 * it;
                    int32_t const slot = it & 1;

                    uint32_t sv_cur;
                    if constexpr (kUseCsfV1) {
                        uint32_t const q_even = w2_csf.decode_group_warp_u32<64>(g_w2_base + 2 * it + 0);
                        uint32_t const q_odd  = w2_csf.decode_group_warp_u32<64>(g_w2_base + 2 * it + 1);
                        uint32_t const sv_even = __shfl_sync(0xFFFFFFFFu, q_even, local_row);
                        uint32_t const sv_odd  = __shfl_sync(0xFFFFFFFFu, q_odd,  local_row);
                        sv_cur = (q0 == 0) ? sv_even : sv_odd;
                    } else {
                        sv_cur = sv[slot];
                    }

                    int2 wi[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8(wv[slot].v[k]);
                    float wsf[4];
#pragma unroll
                    for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv_cur >> (8 * b)) & 0xFFu);
                    if (it + 2 < kIters2) {
                        int32_t const qn = q0 + 2 * (it + 2);
                        wv[slot] = ld_global_evict_v8(wrow + static_cast<int64_t>(qn) * 32);
                        if constexpr (!kUseCsf) {
                            sv[slot] = ld_u32_nc(sf2_e + sf_quad_offset(grow, qn, kI64));
                        } else if constexpr (kUseCsfFw4) {
                            sv[slot] = w2_fw4.decode_4bytes(g_w2_base + qn, static_cast<uint32_t>(local_row));
                        }
                    }
#pragma unroll
                    for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) {
                        if (rk >= cnt) break;
                        int8_t const* h_base = ws->inter_i8 + static_cast<int64_t>(rt_arr[rk]) * I + qq * 64;
                        float const* hsf_base = ws->inter_sf_f32 + static_cast<int64_t>(rt_arr[rk]) * kISfK + qq * 4;
                        float p = 0.0f;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            int4 const hv = ld_global_coherent_i4(h_base + b * 16);
                            int32_t s = 0;
                            s = __dp4a(wi[b * 2 + 0].x, hv.x, s);
                            s = __dp4a(wi[b * 2 + 0].y, hv.y, s);
                            s = __dp4a(wi[b * 2 + 1].x, hv.z, s);
                            s = __dp4a(wi[b * 2 + 1].y, hv.w, s);
                            p = fmaf(static_cast<float>(s), wsf[b] * hsf_base[b], p);
                        }
                        part[rk] += p;
                    }
                }
#pragma unroll
                for (int32_t rk = 0; rk < kSmallMThreshold; ++rk) {
                    if (rk >= cnt) break;
                    float const v = part[rk] + __shfl_xor_sync(0xFFFFFFFFu, part[rk], 1);
                    if (q0 == 0) {
                        ws->fc2_partials[static_cast<int64_t>(rt_arr[rk]) * H + grow] =
                            v * alpha2 * wt_arr[rk];
                    }
                }
            }
        } else {
            // M = 5..16: Proven Transposed SM120 m16n8k64 NVFP4 FC2
            constexpr int32_t kFc2FullV8 = kI64 / 4;
            constexpr int32_t kFc2TailK64 = kI64 & 3;
            bool const load_sfa = (c < 2);

            int32_t const row_base = h_tile * 64 + warp * 16;
            int32_t const r0 = row_base + q;
            int32_t const r1 = r0 + 8;
            uint8_t const* r0_ptr = w2_e + static_cast<int64_t>(r0) * kIHalf;
            uint8_t const* r1_ptr = w2_e + static_cast<int64_t>(r1) * kIHalf;

            int32_t const sf_r = row_base + q + 8 * (c & 1);
            uint8_t const* sf2_row = kUseCsf ? nullptr : sf_128x4_row_ptr(sf2_e, kW2SfKDiv4, sf_r);
            int64_t const g_w2_base = kUseCsf
                ? ((static_cast<int64_t>(eid) * kW2N16 + (h_tile * 4 + warp)) * kI64)
                : 0;

            bool const tok_valid = (q < cnt);
            int64_t const rt_in = tok_valid
                ? static_cast<int64_t>(ws->route_tbl.g_routes[u * kChunkCap + q])
                : 0;
            uint8_t const* a_row_ptr = ws->inter_fp4 + rt_in * kIHalf;
            uint8_t const* asf_row_ptr = ws->inter_sf + rt_in * kISfK;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#pragma unroll
            for (int32_t step = 0; step < kFc2FullV8; ++step) {
                int32_t const k64_base = step * 4;
                int64_t const k_byte = static_cast<int64_t>(k64_base) * 32 + c * 32;
                u32x8 const w0 = ld_global_evict_v8(r0_ptr + k_byte);
                u32x8 const w1_v = ld_global_evict_v8(r1_ptr + k_byte);

                uint32_t a0[4], a2[4], a1[4], a3[4];
                transpose_4x4(w0.v[0], w0.v[1], w0.v[2], w0.v[3], c, a0[0], a0[1], a0[2], a0[3]);
                transpose_4x4(w0.v[4], w0.v[5], w0.v[6], w0.v[7], c, a2[0], a2[1], a2[2], a2[3]);
                transpose_4x4(w1_v.v[0], w1_v.v[1], w1_v.v[2], w1_v.v[3], c, a1[0], a1[1], a1[2], a1[3]);
                transpose_4x4(w1_v.v[4], w1_v.v[5], w1_v.v[6], w1_v.v[7], c, a3[0], a3[1], a3[2], a3[3]);

#pragma unroll
                for (int32_t s = 0; s < 4; ++s) {
                    int32_t const ks = k64_base + s;
                    uint32_t sfa;
                    if constexpr (kUseCsfFw4) {
                        sfa = w2_fw4.decode_nvfp4_16x4_mma_sfa(g_w2_base + ks);
                    } else if constexpr (kUseCsfV1) {
                        sfa = w2_csf.decode_nvfp4_16x4_mma_sfa(g_w2_base + ks);
                    } else {
                        uint32_t const sfa_r = load_sfa ? ld_u32_nc(sf2_row + static_cast<int64_t>(ks) * 512) : 0u;
                        sfa = __shfl_sync(0xFFFFFFFFu, sfa_r, lane & ~2);
                    }
                    uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                    if (tok_valid) {
                        int64_t const b_off = static_cast<int64_t>(ks) * 32 + c * 4;
                        b0 = ld_u32_coherent(a_row_ptr + b_off);
                        b1 = ld_u32_coherent(a_row_ptr + b_off + 16);
                        sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks) * 4);
                    }
                    nvfp4_mma_m16n8k64(d0, d1, d2, d3, a0[s], a1[s], a2[s], a3[s], b0, b1, sfa, sfb);
                }
            }

            if constexpr (kFc2TailK64 == 2) {
                int32_t const ks_cur = kFc2FullV8 * 4;
                int64_t const k_byte = static_cast<int64_t>(ks_cur) * 32 + c * 16;
                uint4 const tw0 = ld_global_evict_v4(r0_ptr + k_byte);
                uint4 const tw1 = ld_global_evict_v4(r1_ptr + k_byte);
                uint32_t ta0[2], ta2[2], ta1[2], ta3[2];
                transpose_4x4(tw0.x, tw0.y, tw0.z, tw0.w, c, ta0[0], ta2[0], ta0[1], ta2[1]);
                transpose_4x4(tw1.x, tw1.y, tw1.z, tw1.w, c, ta1[0], ta3[0], ta1[1], ta3[1]);

#pragma unroll
                for (int32_t s = 0; s < 2; ++s) {
                    int32_t const ks = ks_cur + s;
                    uint32_t sfa;
                    if constexpr (kUseCsfFw4) {
                        sfa = w2_fw4.decode_nvfp4_16x4_mma_sfa(g_w2_base + ks);
                    } else if constexpr (kUseCsfV1) {
                        sfa = w2_csf.decode_nvfp4_16x4_mma_sfa(g_w2_base + ks);
                    } else {
                        uint32_t const sfa_r = load_sfa ? ld_u32_nc(sf2_row + static_cast<int64_t>(ks) * 512) : 0u;
                        sfa = __shfl_sync(0xFFFFFFFFu, sfa_r, lane & ~2);
                    }
                    uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                    if (tok_valid) {
                        int64_t const b_off = static_cast<int64_t>(ks) * 32 + c * 4;
                        b0 = ld_u32_coherent(a_row_ptr + b_off);
                        b1 = ld_u32_coherent(a_row_ptr + b_off + 16);
                        sfb = ld_u32_coherent(asf_row_ptr + static_cast<int64_t>(ks) * 4);
                    }
                    nvfp4_mma_m16n8k64(d0, d1, d2, d3, ta0[s], ta1[s], ta2[s], ta3[s], b0, b1, sfa, sfb);
                }
            }

            float const alpha2 = __ldg(g2_alpha + eid);
            int32_t const m0 = c * 2;
            int32_t const m1 = m0 + 1;
            if (m0 < cnt) {
                int32_t const rt0 = ws->route_tbl.g_routes[u * kChunkCap + m0];
                float const w0 = alpha2 * ws->route_tbl.g_weights[u * kChunkCap + m0];
                float* dst = ws->fc2_partials + static_cast<int64_t>(rt0) * H;
                dst[r0] = d0 * w0;
                dst[r1] = d2 * w0;
            }
            if (m1 < cnt) {
                int32_t const rt1 = ws->route_tbl.g_routes[u * kChunkCap + m1];
                float const w1_s = alpha2 * ws->route_tbl.g_weights[u * kChunkCap + m1];
                float* dst = ws->fc2_partials + static_cast<int64_t>(rt1) * H;
                dst[r0] = d1 * w1_s;
                dst[r1] = d3 * w1_s;
            }
        }

        // Per-`h_tile` `s_last` arrival: ZERO global Barrier 2!
        bool const is_last_tile_exp = producer_barrier_arrive(
            &hdr->base.tile_cnt[h_tile].val, nullptr, num_groups, s_tag);
        if (tid == 0) smem.ctrl.flag = is_last_tile_exp ? 1 : 0;
        __syncthreads();

        if (smem.ctrl.flag) {
            if constexpr (kFuseShared) {
                consumer_barrier_wait(&hdr->base.phase_sense[5].val, s_tag);
            }
            int32_t const tile_vecs = fc2_tile_rows >> 3;  // 4 (32-row) or 8 (64-row)
            int32_t const total_vecs = M * tile_vecs;
            int32_t const col_base = h_tile * fc2_tile_rows;
            for (int32_t v = tid; v < total_vecs; v += kPersistentThreads) {
                int32_t const m = v / tile_vecs;
                int32_t const col = col_base + (v % tile_vecs) * 8;

                float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int32_t k = 0; k < TOPK; ++k) {
                    int32_t const rt = m * TOPK + k;
                    int32_t const reid = ws->topk_ids[rt];
                    float const tw = ws->topk_weights[rt];
                    if (static_cast<uint32_t>(reid) >= static_cast<uint32_t>(E) || tw == 0.0f) continue;
                    float const* src = ws->fc2_partials + static_cast<int64_t>(rt) * H + col;
                    float4 const a0 = ld_cg_v4_f32(src);
                    float4 const a1 = ld_cg_v4_f32(src + 4);
                    s0.x += a0.x; s0.y += a0.y; s0.z += a0.z; s0.w += a0.w;
                    s1.x += a1.x; s1.y += a1.y; s1.z += a1.z; s1.w += a1.w;
                }

                if (fuse_shared_epilogue) {
                    float const sg = has_shared_gate ? ld_cg_f32(ws->shared_gate_out + m) : 1.0f;
                    int4 const sr = ld_cg_i4(eff_shared_out + static_cast<int64_t>(m) * H + col);
                    __nv_bfloat162 const* sh2 = reinterpret_cast<__nv_bfloat162 const*>(&sr);
                    float2 const f0 = __bfloat1622float2(sh2[0]);
                    float2 const f1 = __bfloat1622float2(sh2[1]);
                    float2 const f2 = __bfloat1622float2(sh2[2]);
                    float2 const f3 = __bfloat1622float2(sh2[3]);
                    s0.x = fmaf(f0.x, sg, s0.x);
                    s0.y = fmaf(f0.y, sg, s0.y);
                    s0.z = fmaf(f1.x, sg, s0.z);
                    s0.w = fmaf(f1.y, sg, s0.w);
                    s1.x = fmaf(f2.x, sg, s1.x);
                    s1.y = fmaf(f2.y, sg, s1.y);
                    s1.z = fmaf(f3.x, sg, s1.z);
                    s1.w = fmaf(f3.y, sg, s1.w);
                }

                uint4 packed;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&packed);
                op[0] = __floats2bfloat162_rn(s0.x, s0.y);
                op[1] = __floats2bfloat162_rn(s0.z, s0.w);
                op[2] = __floats2bfloat162_rn(s1.x, s1.y);
                op[3] = __floats2bfloat162_rn(s1.z, s1.w);
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H + col) = packed;
            }
            __syncthreads();
        }
    }

    // Degenerate empty-route guard (num_groups == 0)
    if (num_groups == 0) {
        if constexpr (kFuseShared) {
            consumer_barrier_wait(&hdr->base.phase_sense[5].val, s_tag);
        }
        constexpr int32_t kVecsPerRow = H / 8;
        int64_t const total_vecs = static_cast<int64_t>(M) * kVecsPerRow;
        int64_t const grid_stride = static_cast<int64_t>(num_ctas) * kPersistentThreads;
        for (int64_t v = static_cast<int64_t>(cta) * kPersistentThreads + tid;
             v < total_vecs;
             v += grid_stride) {
            int32_t const m = static_cast<int32_t>(v / kVecsPerRow);
            int32_t const col = static_cast<int32_t>(v % kVecsPerRow) * 8;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (fuse_shared_epilogue) {
                float const sg = has_shared_gate ? ld_cg_f32(ws->shared_gate_out + m) : 1.0f;
                int4 const sr = ld_cg_i4(eff_shared_out + static_cast<int64_t>(m) * H + col);
                __nv_bfloat162 const* sh2 = reinterpret_cast<__nv_bfloat162 const*>(&sr);
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 const f = __bfloat1622float2(sh2[i]);
                    op[i] = __floats2bfloat162_rn(f.x * sg, f.y * sg);
                }
            }
            *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H + col) = packed;
        }
    }

    // Epilogue: monotonic epoch advance + PDL release (zero spin for non-last CTAs!)
    epilogue_bump_epoch_and_trigger(&hdr->base, num_ctas, s_tag, use_pdl);
}

// ============================================================================
// Persistent Per-Device State (Isolated Sync Header + L2-Pinned Work Scratch)
// ============================================================================
struct HcMoePersistentState {
    int32_t device = -1;
    at::Tensor sync_buf;  // Pre-zeroed ONCE, NEVER aliased
    at::Tensor work_buf;  // Single contiguous L2-pinned arena
    // Indexed by [shape_idx (0=qwen4, 1=venus)][smallM (0=mid, 1=small)][shared_mode (0=none, 1=bf16, 2=fp8)][csf_mode (0=raw, 1=v1, 2=fw4)]
    int32_t grid_ctas[2][2][3][3] = {};
    // Fused HC_boundary_2 Phase -1 variants: [shape_idx][smallM][shared_fp8 (0=bf16, 1=fp8)][csf_mode (0=raw, 1=v1, 2=fw4)]
    int32_t grid_ctas_hb[2][2][2][3] = {};

    bool ensure(at::Tensor const& like) {
        int32_t const dev = like.device().index();
        if (device == dev && sync_buf.defined() && work_buf.defined()) {
            return true;
        }
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        c10::cuda::CUDAGuard guard(like.device());
        auto opts = torch::TensorOptions().dtype(torch::kByte).device(like.device());
        sync_buf = at::zeros({static_cast<int64_t>(sizeof(HcSyncHeader))}, opts);
        work_buf = at::empty({static_cast<int64_t>(sizeof(HcMoeWorkScratch))}, opts);
        device = dev;

#define QUERY_STD_CSF(SHP_, H_, I_, E_, K_, CM_)                                                                  \
    grid_ctas[SHP_][0][0][CM_] = query_persistent_ctas(                                                           \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, false, false, false, CM_>, kPersistentThreads, 0, dev);       \
    grid_ctas[SHP_][1][0][CM_] = query_persistent_ctas(                                                           \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, true, false, false, CM_>, kPersistentThreads, 0, dev);        \
    grid_ctas[SHP_][0][1][CM_] = query_persistent_ctas(                                                           \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, false, true, false, CM_>, kPersistentThreads, 0, dev);        \
    grid_ctas[SHP_][1][1][CM_] = query_persistent_ctas(                                                           \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, true, true, false, CM_>, kPersistentThreads, 0, dev);         \
    grid_ctas[SHP_][0][2][CM_] = query_persistent_ctas(                                                           \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, false, true, true, CM_>, kPersistentThreads, 0, dev);         \
    grid_ctas[SHP_][1][2][CM_] = query_persistent_ctas(                                                           \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, true, true, true, CM_>, kPersistentThreads, 0, dev)

        QUERY_STD_CSF(0, 2048, 512, 256, 8, 0);
        QUERY_STD_CSF(0, 2048, 512, 256, 8, 1);
        QUERY_STD_CSF(0, 2048, 512, 256, 8, 2);
        QUERY_STD_CSF(1, 2560, 640, 512, 10, 0);
        QUERY_STD_CSF(1, 2560, 640, 512, 10, 1);
        QUERY_STD_CSF(1, 2560, 640, 512, 10, 2);
#undef QUERY_STD_CSF

        // Phase -1 Fused HC_boundary_2 + Shared Expert variants (Qwen4 & Venus, raw, v1 CSF, & CSF-FW4)
#define QUERY_HB_CSF(SHP_, H_, I_, E_, K_, CM_)                                                                   \
    grid_ctas_hb[SHP_][0][0][CM_] = query_persistent_ctas(                                                        \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, false, true, false, CM_, true>, kPersistentThreads, 0, dev);  \
    grid_ctas_hb[SHP_][1][0][CM_] = query_persistent_ctas(                                                        \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, true, true, false, CM_, true>, kPersistentThreads, 0, dev);   \
    grid_ctas_hb[SHP_][0][1][CM_] = query_persistent_ctas(                                                        \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, false, true, true, CM_, true>, kPersistentThreads, 0, dev);   \
    grid_ctas_hb[SHP_][1][1][CM_] = query_persistent_ctas(                                                        \
        qf_persistent_hc_moe_kernel<H_, I_, E_, K_, true, true, true, CM_, true>, kPersistentThreads, 0, dev)

        QUERY_HB_CSF(0, 2048, 512, 256, 8, 0);
        QUERY_HB_CSF(0, 2048, 512, 256, 8, 1);
        QUERY_HB_CSF(0, 2048, 512, 256, 8, 2);
        QUERY_HB_CSF(1, 2560, 640, 512, 10, 0);
        QUERY_HB_CSF(1, 2560, 640, 512, 10, 1);
        QUERY_HB_CSF(1, 2560, 640, 512, 10, 2);
#undef QUERY_HB_CSF

        (void)configure_persistent_l2_window(
            stream, dev, work_buf.data_ptr(), sizeof(HcMoeWorkScratch));
        return true;
    }
};

static HcMoePersistentState g_hc_state;

template <int32_t H, int32_t I, int32_t E, int32_t TOPK, bool kSmallM, bool kFuseShared, bool kSharedFp8, int kCsfMode, bool kFusedHcBoundary = false>
inline void launch_hc_persistent(
        int32_t num_ctas,
        cudaStream_t stream,
        bool pdl,
        bf16 const* x_ptr,
        bf16 const* gw_ptr,
        void const* bias_ptr,
        uint8_t const* w13_ptr,
        uint8_t const* w13_sf_ptr,
        int32_t const* w13_sf_off_ptr,
        float const* g1_alpha_ptr,
        float const* a1_gs_ptr,
        uint8_t const* w2_ptr,
        uint8_t const* w2_sf_ptr,
        int32_t const* w2_sf_off_ptr,
        float const* g2_alpha_ptr,
        float const* a2_gs_ptr,
        bf16 const* shared_out_ptr,
        bf16 const* shared_gw_ptr,
        void const* sh_gu_w_ptr,
        float const* sh_gu_s_ptr,
        int32_t sh_gu_s_stride,
        void const* sh_dn_w_ptr,
        float const* sh_dn_s_ptr,
        int32_t sh_dn_s_stride,
        bf16* out_ptr,
        HcSyncHeader* hdr_ptr,
        HcMoeWorkScratch* ws_ptr,
        int32_t M,
        int32_t a1_stride,
        int32_t a2_stride,
        int32_t score_func,
        bool has_bias,
        bool bias_is_bf16,
        bool renormalize,
        float routed_scaling_factor,
        HcBoundaryParams hb = {}) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(num_ctas));
    cfg.blockDim = dim3(static_cast<unsigned>(kPersistentThreads));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    if (pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg,
        qf_persistent_hc_moe_kernel<H, I, E, TOPK, kSmallM, kFuseShared, kSharedFp8, kCsfMode, kFusedHcBoundary>,
        x_ptr, gw_ptr, bias_ptr,
        w13_ptr, w13_sf_ptr, w13_sf_off_ptr, g1_alpha_ptr, a1_gs_ptr,
        w2_ptr, w2_sf_ptr, w2_sf_off_ptr, g2_alpha_ptr, a2_gs_ptr,
        shared_out_ptr, shared_gw_ptr,
        sh_gu_w_ptr, sh_gu_s_ptr, sh_gu_s_stride,
        sh_dn_w_ptr, sh_dn_s_ptr, sh_dn_s_stride,
        out_ptr, hdr_ptr, ws_ptr, M, a1_stride, a2_stride,
        score_func, has_bias, bias_is_bf16, renormalize,
        routed_scaling_factor, pdl, hb));
}

template <int kCsfMode>
inline at::Tensor dispatch_hc_moe_impl(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_sf,
        const c10::optional<at::Tensor>& w13_sf_offsets,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf,
        const c10::optional<at::Tensor>& w2_sf_offsets,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const c10::optional<at::Tensor>& shared_out,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& shared_gate_up_w,
        const c10::optional<at::Tensor>& shared_gate_up_scale,
        const c10::optional<at::Tensor>& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl,
        int64_t shared_event_handle) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.dim() == 2,
                "qf_persistent_hc_moe: x must be contiguous CUDA BF16 [M, H]");
    int32_t const M = static_cast<int32_t>(x.size(0));
    int32_t const H = static_cast<int32_t>(x.size(1));
    int32_t const E = static_cast<int32_t>(w13.size(0));
    int32_t const I = static_cast<int32_t>(w2.size(2)) * 2;
    int32_t const K = static_cast<int32_t>(top_k);

    bool const is_qwen4 = (H == 2048 && I == 512 && E == 256 && K == 8);
    bool const is_venus = (H == 2560 && I == 640 && E == 512 && K == 10);
    TORCH_CHECK(is_qwen4 || is_venus,
                "qf_persistent_hc_moe: unsupported shape (expected Qwen4 H=2048,I=512,E=256,K=8 "
                "or Venus H=2560,I=640,E=512,K=10)");
    TORCH_CHECK(M >= 1 && M <= kHcMaxM, "qf_persistent_hc_moe: M must be in 1..128");
    TORCH_CHECK(score_func == 0 || score_func == 1,
                "qf_persistent_hc_moe: score_func must be 0 (softmax) or 1 (sigmoid)");

    TORCH_CHECK(gate_w.is_cuda() && gate_w.device() == x.device() && gate_w.is_contiguous() &&
                    gate_w.dtype() == torch::kBFloat16 && gate_w.dim() == 2 &&
                    gate_w.size(0) == E && gate_w.size(1) == H,
                "qf_persistent_hc_moe: gate_w must be contiguous BF16 [E, H]");
    TORCH_CHECK(w13.is_cuda() && w13.device() == x.device() && w13.is_contiguous() &&
                    w13.dtype() == torch::kByte && w13.dim() == 3 &&
                    w13.size(1) == 2 * I && w13.size(2) == H / 2,
                "qf_persistent_hc_moe: w13 must be contiguous uint8 [E, 2*I, H/2]");
    TORCH_CHECK(w2.is_cuda() && w2.device() == x.device() && w2.is_contiguous() &&
                    w2.dtype() == torch::kByte && w2.dim() == 3 &&
                    w2.size(0) == E && w2.size(1) == H && w2.size(2) == I / 2,
                "qf_persistent_hc_moe: w2 must be contiguous uint8 [E, H, I/2]");

    int32_t const* w13_sf_off_ptr = nullptr;
    int32_t const* w2_sf_off_ptr = nullptr;
    if constexpr (kCsfMode == 1) {
        int64_t const w13_groups = (static_cast<int64_t>(E) * (2 * I) * (H / 16)) / 64;
        int64_t const w2_groups = (static_cast<int64_t>(E) * H * (I / 16)) / 64;
        TORCH_CHECK(w13_sf.is_cuda() && w13_sf.device() == x.device() && w13_sf.is_contiguous() &&
                        w13_sf.dim() == 1 && w13_sf.scalar_type() == at::kByte,
                    "qf_persistent_hc_moe_csf: w13_sf_payload must be contiguous 1D uint8");
        TORCH_CHECK(w2_sf.is_cuda() && w2_sf.device() == x.device() && w2_sf.is_contiguous() &&
                        w2_sf.dim() == 1 && w2_sf.scalar_type() == at::kByte,
                    "qf_persistent_hc_moe_csf: w2_sf_payload must be contiguous 1D uint8");
        TORCH_CHECK(w13_sf_offsets.has_value() && w13_sf_offsets.value().defined() &&
                        w2_sf_offsets.has_value() && w2_sf_offsets.value().defined(),
                    "qf_persistent_hc_moe_csf: w13_sf_offsets and w2_sf_offsets are required");
        const auto& off13 = w13_sf_offsets.value();
        const auto& off2 = w2_sf_offsets.value();
        TORCH_CHECK(off13.is_cuda() && off13.device() == x.device() && off13.is_contiguous() &&
                        off13.dim() == 1 && off13.scalar_type() == at::kInt &&
                        off13.size(0) == w13_groups + 1,
                    "qf_persistent_hc_moe_csf: w13_sf_offsets length mismatch");
        TORCH_CHECK(off2.is_cuda() && off2.device() == x.device() && off2.is_contiguous() &&
                        off2.dim() == 1 && off2.scalar_type() == at::kInt &&
                        off2.size(0) == w2_groups + 1,
                    "qf_persistent_hc_moe_csf: w2_sf_offsets length mismatch");
        w13_sf_off_ptr = off13.data_ptr<int32_t>();
        w2_sf_off_ptr = off2.data_ptr<int32_t>();
    } else if constexpr (kCsfMode == 2) {
        int64_t const w13_groups = (static_cast<int64_t>(E) * (2 * I) * (H / 16)) / 64;
        int64_t const w2_groups = (static_cast<int64_t>(E) * H * (I / 16)) / 64;
        TORCH_CHECK(w13_sf.is_cuda() && w13_sf.device() == x.device() && w13_sf.is_contiguous() &&
                        w13_sf.scalar_type() == at::kInt && w13_sf.numel() == w13_groups * 9,
                    "qf_persistent_hc_moe_csf_fw4: w13_fw4_slots shape/dtype mismatch");
        TORCH_CHECK(w2_sf.is_cuda() && w2_sf.device() == x.device() && w2_sf.is_contiguous() &&
                        w2_sf.scalar_type() == at::kInt && w2_sf.numel() == w2_groups * 9,
                    "qf_persistent_hc_moe_csf_fw4: w2_fw4_slots shape/dtype mismatch");
        TORCH_CHECK(w13_sf_offsets.has_value() && w13_sf_offsets.value().defined() &&
                        w2_sf_offsets.has_value() && w2_sf_offsets.value().defined(),
                    "qf_persistent_hc_moe_csf_fw4: overflow tables are required");
        const auto& ov13 = w13_sf_offsets.value();
        const auto& ov2 = w2_sf_offsets.value();
        TORCH_CHECK(ov13.is_cuda() && ov13.device() == x.device() && ov13.is_contiguous() &&
                        ov13.scalar_type() == at::kByte && (ov13.numel() % 64 == 0),
                    "qf_persistent_hc_moe_csf_fw4: w13_overflow_raw invalid");
        TORCH_CHECK(ov2.is_cuda() && ov2.device() == x.device() && ov2.is_contiguous() &&
                        ov2.scalar_type() == at::kByte && (ov2.numel() % 64 == 0),
                    "qf_persistent_hc_moe_csf_fw4: w2_overflow_raw invalid");
        w13_sf_off_ptr = reinterpret_cast<int32_t const*>(ov13.data_ptr<uint8_t>());
        w2_sf_off_ptr = reinterpret_cast<int32_t const*>(ov2.data_ptr<uint8_t>());
    } else {
        TORCH_CHECK(w13_sf.is_cuda() && w13_sf.device() == x.device() && w13_sf.is_contiguous() &&
                        w13_sf.element_size() == 1 &&
                        w13_sf.numel() == static_cast<int64_t>(E) * (2 * I) * (H / 16),
                    "qf_persistent_hc_moe: w13_sf shape mismatch");
        TORCH_CHECK(w2_sf.is_cuda() && w2_sf.device() == x.device() && w2_sf.is_contiguous() &&
                        w2_sf.element_size() == 1 &&
                        w2_sf.numel() == static_cast<int64_t>(E) * H * (I / 16),
                    "qf_persistent_hc_moe: w2_sf shape mismatch");
    }
    TORCH_CHECK(g1_alpha.is_cuda() && g1_alpha.device() == x.device() && g1_alpha.is_contiguous() &&
                    g1_alpha.dtype() == torch::kFloat32 && g1_alpha.numel() == E &&
                    g2_alpha.is_cuda() && g2_alpha.device() == x.device() && g2_alpha.is_contiguous() &&
                    g2_alpha.dtype() == torch::kFloat32 && g2_alpha.numel() == E,
                "qf_persistent_hc_moe: g1_alpha/g2_alpha must be contiguous fp32 [E]");
    TORCH_CHECK(a1_gscale.is_cuda() && a1_gscale.device() == x.device() && a1_gscale.is_contiguous() &&
                    a1_gscale.dtype() == torch::kFloat32 &&
                    (a1_gscale.numel() == 1 || a1_gscale.numel() == E) &&
                    a2_gscale.is_cuda() && a2_gscale.device() == x.device() && a2_gscale.is_contiguous() &&
                    a2_gscale.dtype() == torch::kFloat32 &&
                    (a2_gscale.numel() == 1 || a2_gscale.numel() == E),
                "qf_persistent_hc_moe: a1_gscale/a2_gscale must be fp32 [1] or [E]");

    void const* bias_ptr = nullptr;
    bool has_bias = false;
    bool bias_is_bf16 = false;
    if (correction_bias.has_value() && correction_bias.value().defined()) {
        const auto& b = correction_bias.value();
        TORCH_CHECK(b.is_cuda() && b.device() == x.device() && b.is_contiguous() &&
                        b.numel() == E &&
                        (b.dtype() == torch::kFloat32 || b.dtype() == torch::kBFloat16),
                    "qf_persistent_hc_moe: correction_bias must be [E] fp32 or bf16");
        bias_ptr = b.data_ptr();
        has_bias = true;
        bias_is_bf16 = (b.dtype() == torch::kBFloat16);
    }

    bf16 const* shared_out_ptr = nullptr;
    bf16 const* shared_gw_ptr = nullptr;
    void const* sh_gu_w_ptr = nullptr;
    float const* sh_gu_s_ptr = nullptr;
    int32_t sh_gu_s_stride = 0;
    void const* sh_dn_w_ptr = nullptr;
    float const* sh_dn_s_ptr = nullptr;
    int32_t sh_dn_s_stride = 0;

    bool const fuse_shared = shared_gate_up_w.has_value() && shared_gate_up_w.value().defined() &&
                             shared_down_w.has_value() && shared_down_w.value().defined();
    bool shared_fp8 = false;

    if (fuse_shared) {
        const auto& guw = shared_gate_up_w.value();
        const auto& dnw = shared_down_w.value();
        bool const gu_fp8 = shared_gate_up_scale.has_value() && shared_gate_up_scale.value().defined();
        bool const dn_fp8 = shared_down_scale.has_value() && shared_down_scale.value().defined();
        TORCH_CHECK(gu_fp8 == dn_fp8,
                    "qf_persistent_hc_moe_with_shared: shared_gate_up_w and shared_down_w must both be BF16 or both be Rowwise-FP8");
        shared_fp8 = gu_fp8;
        TORCH_CHECK(guw.is_cuda() && guw.device() == x.device() && guw.is_contiguous() &&
                        guw.dim() == 2 && guw.size(0) == 2 * I && guw.size(1) == H &&
                        (shared_fp8 ? (guw.element_size() == 1) : (guw.dtype() == torch::kBFloat16)),
                    "qf_persistent_hc_moe_with_shared: invalid shared_gate_up_w shape/dtype");
        TORCH_CHECK(dnw.is_cuda() && dnw.device() == x.device() && dnw.is_contiguous() &&
                        dnw.dim() == 2 && dnw.size(0) == H && dnw.size(1) == I &&
                        (shared_fp8 ? (dnw.element_size() == 1) : (dnw.dtype() == torch::kBFloat16)),
                    "qf_persistent_hc_moe_with_shared: invalid shared_down_w shape/dtype");
        sh_gu_w_ptr = guw.data_ptr();
        sh_dn_w_ptr = dnw.data_ptr();
        if (shared_fp8) {
            const auto& gus = shared_gate_up_scale.value();
            const auto& dns = shared_down_scale.value();
            TORCH_CHECK(gus.is_cuda() && gus.device() == x.device() && gus.is_contiguous() &&
                            gus.dtype() == torch::kFloat32 && (gus.numel() == 1 || gus.numel() == 2 * I),
                        "qf_persistent_hc_moe_with_shared: shared_gate_up_scale must be fp32 [1] or [2*I]");
            TORCH_CHECK(dns.is_cuda() && dns.device() == x.device() && dns.is_contiguous() &&
                            dns.dtype() == torch::kFloat32 && (dns.numel() == 1 || dns.numel() == H),
                        "qf_persistent_hc_moe_with_shared: shared_down_scale must be fp32 [1] or [H]");
            sh_gu_s_ptr = gus.data_ptr<float>();
            sh_gu_s_stride = (gus.numel() == 1) ? 0 : 1;
            sh_dn_s_ptr = dns.data_ptr<float>();
            sh_dn_s_stride = (dns.numel() == 1) ? 0 : 1;
        }
        if (shared_gate_w.has_value() && shared_gate_w.value().defined()) {
            const auto& sgw = shared_gate_w.value();
            TORCH_CHECK(sgw.is_cuda() && sgw.device() == x.device() && sgw.is_contiguous() &&
                            sgw.dtype() == torch::kBFloat16 && sgw.numel() == H,
                        "qf_persistent_hc_moe_with_shared: shared_gate_w must be contiguous BF16 [H]");
            shared_gw_ptr = reinterpret_cast<bf16 const*>(sgw.data_ptr());
        }
    } else if (shared_out.has_value() && shared_out.value().defined() &&
               shared_gate_w.has_value() && shared_gate_w.value().defined()) {
        const auto& so = shared_out.value();
        const auto& sgw = shared_gate_w.value();
        TORCH_CHECK(so.is_cuda() && so.device() == x.device() && so.is_contiguous() &&
                        so.dtype() == torch::kBFloat16 && so.dim() == 2 &&
                        so.size(0) == M && so.size(1) == H,
                    "qf_persistent_hc_moe: shared_out must be contiguous BF16 [M, H]");
        TORCH_CHECK(sgw.is_cuda() && sgw.device() == x.device() && sgw.is_contiguous() &&
                        sgw.dtype() == torch::kBFloat16 && sgw.numel() == H,
                    "qf_persistent_hc_moe: shared_gate_w must be contiguous BF16 [H]");
        shared_out_ptr = reinterpret_cast<bf16 const*>(so.data_ptr());
        shared_gw_ptr = reinterpret_cast<bf16 const*>(sgw.data_ptr());
    }

    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(g_hc_state.ensure(x),
                "qf_persistent_hc_moe: prealloc() must be called before CUDA graph capture");

    bool const small_m = (M <= kSmallMThreshold);
    int32_t const shape_idx = is_qwen4 ? 0 : 1;
    int32_t const small_idx = small_m ? 1 : 0;
    int32_t const sh_idx = fuse_shared ? (shared_fp8 ? 2 : 1) : 0;
    int32_t const csf_idx = kCsfMode;
    int32_t const num_ctas = g_hc_state.grid_ctas[shape_idx][small_idx][sh_idx][csf_idx];
    TORCH_CHECK(num_ctas >= 1,
                "qf_persistent_hc_moe: persistent occupancy residency guard failed (0 CTAs)");

    at::Tensor out;
    if (out_opt.has_value() && out_opt.value().defined()) {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.device() == x.device() && out.is_contiguous() &&
                        out.dtype() == torch::kBFloat16 && out.sizes() == x.sizes(),
                    "qf_persistent_hc_moe: invalid out tensor");
    } else {
        out = at::empty_like(x);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    if (!fuse_shared && shared_out_ptr != nullptr && shared_event_handle != 0) {
        C10_CUDA_CHECK(cudaStreamWaitEvent(
            stream, reinterpret_cast<cudaEvent_t>(shared_event_handle), 0));
    }

    auto* hdr_ptr = reinterpret_cast<HcSyncHeader*>(g_hc_state.sync_buf.data_ptr());
    auto* ws_ptr = reinterpret_cast<HcMoeWorkScratch*>(g_hc_state.work_buf.data_ptr());

    int32_t const a1_stride = (a1_gscale.numel() == 1) ? 0 : 1;
    int32_t const a2_stride = (a2_gscale.numel() == 1) ? 0 : 1;
    float const rscale_f = static_cast<float>(routed_scaling_factor);

    auto const* x_ptr = reinterpret_cast<bf16 const*>(x.data_ptr());
    auto const* gw_ptr = reinterpret_cast<bf16 const*>(gate_w.data_ptr());
    auto const* w13_ptr = reinterpret_cast<uint8_t const*>(w13.data_ptr());
    auto const* w13_sf_ptr = reinterpret_cast<uint8_t const*>(w13_sf.data_ptr());
    auto const* g1_alpha_ptr = g1_alpha.data_ptr<float>();
    auto const* a1_gs_ptr = a1_gscale.data_ptr<float>();
    auto const* w2_ptr = reinterpret_cast<uint8_t const*>(w2.data_ptr());
    auto const* w2_sf_ptr = reinterpret_cast<uint8_t const*>(w2_sf.data_ptr());
    auto const* g2_alpha_ptr = g2_alpha.data_ptr<float>();
    auto const* a2_gs_ptr = a2_gscale.data_ptr<float>();
    auto* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

#define LAUNCH_HC_VARIANT(H_, I_, E_, K_, SM_, FS_, FP8_)                             \
    launch_hc_persistent<H_, I_, E_, K_, SM_, FS_, FP8_, kCsfMode>(                   \
        num_ctas, stream, pdl, x_ptr, gw_ptr, bias_ptr,                               \
        w13_ptr, w13_sf_ptr, w13_sf_off_ptr, g1_alpha_ptr, a1_gs_ptr,                 \
        w2_ptr, w2_sf_ptr, w2_sf_off_ptr, g2_alpha_ptr, a2_gs_ptr,                    \
        shared_out_ptr, shared_gw_ptr,                                                \
        sh_gu_w_ptr, sh_gu_s_ptr, sh_gu_s_stride,                                     \
        sh_dn_w_ptr, sh_dn_s_ptr, sh_dn_s_stride,                                     \
        out_ptr, hdr_ptr, ws_ptr, M, a1_stride, a2_stride,                            \
        static_cast<int32_t>(score_func), has_bias, bias_is_bf16,                     \
        renormalize, rscale_f)

    if (is_qwen4) {
        if (!fuse_shared) {
            if (small_m) {
                LAUNCH_HC_VARIANT(2048, 512, 256, 8, true, false, false);
            } else {
                LAUNCH_HC_VARIANT(2048, 512, 256, 8, false, false, false);
            }
        } else if (!shared_fp8) {
            if (small_m) {
                LAUNCH_HC_VARIANT(2048, 512, 256, 8, true, true, false);
            } else {
                LAUNCH_HC_VARIANT(2048, 512, 256, 8, false, true, false);
            }
        } else {
            if (small_m) {
                LAUNCH_HC_VARIANT(2048, 512, 256, 8, true, true, true);
            } else {
                LAUNCH_HC_VARIANT(2048, 512, 256, 8, false, true, true);
            }
        }
    } else {
        if (!fuse_shared) {
            if (small_m) {
                LAUNCH_HC_VARIANT(2560, 640, 512, 10, true, false, false);
            } else {
                LAUNCH_HC_VARIANT(2560, 640, 512, 10, false, false, false);
            }
        } else if (!shared_fp8) {
            if (small_m) {
                LAUNCH_HC_VARIANT(2560, 640, 512, 10, true, true, false);
            } else {
                LAUNCH_HC_VARIANT(2560, 640, 512, 10, false, true, false);
            }
        } else {
            if (small_m) {
                LAUNCH_HC_VARIANT(2560, 640, 512, 10, true, true, true);
            } else {
                LAUNCH_HC_VARIANT(2560, 640, 512, 10, false, true, true);
            }
        }
    }

#undef LAUNCH_HC_VARIANT

    return out;
}

template <int kCsfMode>
inline at::Tensor dispatch_hc_moe_boundary_impl(
        const at::Tensor& hc_x,
        const c10::optional<at::Tensor>& hc_y,
        const c10::optional<at::Tensor>& hc_gate_in,
        const c10::optional<at::Tensor>& hc_x_out,
        const at::Tensor& hc_norm_w,
        const at::Tensor& hc_down_fp8,
        const at::Tensor& hc_s_down,
        const at::Tensor& hc_up_fp8,
        const at::Tensor& hc_s_up,
        const c10::optional<at::Tensor>& hc_inject_bf16,
        const c10::optional<at::Tensor>& hc_gate_out,
        double hc_eps,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_sf,
        const c10::optional<at::Tensor>& w13_sf_offsets,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf,
        const c10::optional<at::Tensor>& w2_sf_offsets,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const at::Tensor& shared_gate_up_w,
        const c10::optional<at::Tensor>& shared_gate_up_scale,
        const at::Tensor& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl) {
    TORCH_CHECK(hc_x.is_cuda() && hc_x.is_contiguous() && hc_x.dtype() == torch::kBFloat16 && hc_x.dim() == 2,
                "qf_persistent_hc_moe_with_shared_boundary: hc_x must be contiguous CUDA BF16 [M, 4*H]");
    int32_t const M = static_cast<int32_t>(hc_x.size(0));
    int32_t const W = static_cast<int32_t>(hc_x.size(1));
    int32_t const H = W / kHcStreams;
    int32_t const R = H / 8;
    int32_t const E = static_cast<int32_t>(w13.size(0));
    int32_t const I = static_cast<int32_t>(w2.size(2)) * 2;
    int32_t const K = static_cast<int32_t>(top_k);

    bool const is_qwen4 = (W == kHcStreams * H && H == 2048 && I == 512 && E == 256 && K == 8);
    bool const is_venus = (W == kHcStreams * H && H == 2560 && I == 640 && E == 512 && K == 10);
    TORCH_CHECK(is_qwen4 || is_venus,
                "qf_persistent_hc_moe_with_shared_boundary: unsupported shape");
    TORCH_CHECK(M >= 1 && M <= kHcMaxM, "qf_persistent_hc_moe_with_shared_boundary: M must be in 1..128");
    TORCH_CHECK(score_func == 0 || score_func == 1,
                "qf_persistent_hc_moe_with_shared_boundary: score_func must be 0 or 1");

    // Validate HC_boundary_2 weights & optional combine / inject tensors
    TORCH_CHECK(hc_norm_w.is_cuda() && hc_norm_w.device() == hc_x.device() && hc_norm_w.is_contiguous() &&
                    hc_norm_w.dtype() == torch::kBFloat16 && hc_norm_w.numel() == W,
                "qf_persistent_hc_moe_with_shared_boundary: hc_norm_w must be BF16 [4*H]");
    TORCH_CHECK(hc_down_fp8.is_cuda() && hc_down_fp8.device() == hc_x.device() && hc_down_fp8.is_contiguous() &&
                    hc_down_fp8.element_size() == 1 && hc_down_fp8.dim() == 2 &&
                    hc_down_fp8.size(0) == R && hc_down_fp8.size(1) == W,
                "qf_persistent_hc_moe_with_shared_boundary: hc_down_fp8 must be FP8 [R, 4*H]");
    TORCH_CHECK(hc_s_down.is_cuda() && hc_s_down.device() == hc_x.device() && hc_s_down.is_contiguous() &&
                    hc_s_down.dtype() == torch::kFloat32 && hc_s_down.numel() == R,
                "qf_persistent_hc_moe_with_shared_boundary: hc_s_down must be FP32 [R]");
    TORCH_CHECK(hc_up_fp8.is_cuda() && hc_up_fp8.device() == hc_x.device() && hc_up_fp8.is_contiguous() &&
                    hc_up_fp8.element_size() == 1 && hc_up_fp8.dim() == 2 &&
                    hc_up_fp8.size(0) == W && hc_up_fp8.size(1) == R,
                "qf_persistent_hc_moe_with_shared_boundary: hc_up_fp8 must be FP8 [4*H, R]");
    TORCH_CHECK(hc_s_up.is_cuda() && hc_s_up.device() == hc_x.device() && hc_s_up.is_contiguous() &&
                    hc_s_up.dtype() == torch::kFloat32 && hc_s_up.numel() == W,
                "qf_persistent_hc_moe_with_shared_boundary: hc_s_up must be FP32 [4*H]");

    HcBoundaryParams hb = {};
    hb.hc_x = reinterpret_cast<bf16 const*>(hc_x.data_ptr());
    hb.hc_norm_w = reinterpret_cast<bf16 const*>(hc_norm_w.data_ptr());
    hb.hc_down_fp8 = reinterpret_cast<uint8_t const*>(hc_down_fp8.data_ptr());
    hb.hc_s_down = hc_s_down.data_ptr<float>();
    hb.hc_up_fp8 = reinterpret_cast<uint8_t const*>(hc_up_fp8.data_ptr());
    hb.hc_s_up = hc_s_up.data_ptr<float>();
    hb.hc_eps = static_cast<float>(hc_eps);

    if (hc_y.has_value() && hc_y.value().defined()) {
        const auto& y_t = hc_y.value();
        TORCH_CHECK(hc_gate_in.has_value() && hc_gate_in.value().defined() &&
                        hc_x_out.has_value() && hc_x_out.value().defined(),
                    "qf_persistent_hc_moe_with_shared_boundary: combine requires hc_gate_in and hc_x_out");
        const auto& g_t = hc_gate_in.value();
        const auto& xo_t = hc_x_out.value();
        TORCH_CHECK(y_t.is_cuda() && y_t.is_contiguous() && y_t.dtype() == torch::kBFloat16 &&
                        y_t.dim() == 2 && y_t.size(0) == M && y_t.size(1) == H,
                    "qf_persistent_hc_moe_with_shared_boundary: hc_y must be BF16 [M, H]");
        TORCH_CHECK(xo_t.is_cuda() && xo_t.is_contiguous() && xo_t.dtype() == torch::kBFloat16 &&
                        xo_t.dim() == 2 && xo_t.size(0) == M && xo_t.size(1) == W,
                    "qf_persistent_hc_moe_with_shared_boundary: hc_x_out must be BF16 [M, 4*H]");
        TORCH_CHECK(g_t.is_cuda() && g_t.is_contiguous() && g_t.dtype() == torch::kFloat32 &&
                        (g_t.numel() == static_cast<int64_t>(M) * 4 || g_t.numel() == static_cast<int64_t>(M) * 16),
                    "qf_persistent_hc_moe_with_shared_boundary: hc_gate_in must be FP32 [M, 4] or [M, 4, 4]");
        hb.hc_y = reinterpret_cast<bf16 const*>(y_t.data_ptr());
        hb.hc_gate_in = g_t.data_ptr<float>();
        hb.hc_x_out = reinterpret_cast<bf16*>(xo_t.data_ptr());
        hb.hc_combine = true;
        hb.hc_gate_partial = (g_t.numel() == static_cast<int64_t>(M) * 16);
    }

    if (hc_inject_bf16.has_value() && hc_inject_bf16.value().defined()) {
        TORCH_CHECK(hc_gate_out.has_value() && hc_gate_out.value().defined(),
                    "qf_persistent_hc_moe_with_shared_boundary: inject requires hc_gate_out");
        const auto& inj_t = hc_inject_bf16.value();
        const auto& go_t = hc_gate_out.value();
        TORCH_CHECK(inj_t.is_cuda() && inj_t.is_contiguous() && inj_t.dtype() == torch::kBFloat16 &&
                        inj_t.dim() == 2 && inj_t.size(0) == kHcStreams && inj_t.size(1) == W,
                    "qf_persistent_hc_moe_with_shared_boundary: hc_inject_bf16 must be BF16 [4, 4*H]");
        TORCH_CHECK(go_t.is_cuda() && go_t.is_contiguous() && go_t.dtype() == torch::kFloat32 &&
                        go_t.numel() >= static_cast<int64_t>(M) * kHcStreams,
                    "qf_persistent_hc_moe_with_shared_boundary: hc_gate_out must be FP32 [M, 4]");
        hb.hc_inject_bf16 = reinterpret_cast<bf16 const*>(inj_t.data_ptr());
        hb.hc_gate_out = go_t.data_ptr<float>();
        hb.hc_has_inject = true;
    }

    // Validate MoE + Shared Expert tensors (exact same checks as dispatch_hc_moe_impl)
    TORCH_CHECK(gate_w.is_cuda() && gate_w.device() == hc_x.device() && gate_w.is_contiguous() &&
                    gate_w.dtype() == torch::kBFloat16 && gate_w.dim() == 2 &&
                    gate_w.size(0) == E && gate_w.size(1) == H,
                "qf_persistent_hc_moe_with_shared_boundary: invalid gate_w");
    TORCH_CHECK(w13.is_cuda() && w13.device() == hc_x.device() && w13.is_contiguous() &&
                    w13.dtype() == torch::kByte && w13.dim() == 3 &&
                    w13.size(1) == 2 * I && w13.size(2) == H / 2,
                "qf_persistent_hc_moe_with_shared_boundary: invalid w13");
    TORCH_CHECK(w2.is_cuda() && w2.device() == hc_x.device() && w2.is_contiguous() &&
                    w2.dtype() == torch::kByte && w2.dim() == 3 &&
                    w2.size(0) == E && w2.size(1) == H && w2.size(2) == I / 2,
                "qf_persistent_hc_moe_with_shared_boundary: invalid w2");

    int32_t const* w13_sf_off_ptr = nullptr;
    int32_t const* w2_sf_off_ptr = nullptr;
    if constexpr (kCsfMode == 1) {
        int64_t const w13_groups = (static_cast<int64_t>(E) * (2 * I) * (H / 16)) / 64;
        int64_t const w2_groups = (static_cast<int64_t>(E) * H * (I / 16)) / 64;
        TORCH_CHECK(w13_sf.is_cuda() && w13_sf.is_contiguous() && w13_sf.dim() == 1 && w13_sf.scalar_type() == at::kByte &&
                        w2_sf.is_cuda() && w2_sf.is_contiguous() && w2_sf.dim() == 1 && w2_sf.scalar_type() == at::kByte &&
                        w13_sf_offsets.has_value() && w13_sf_offsets.value().defined() &&
                        w2_sf_offsets.has_value() && w2_sf_offsets.value().defined() &&
                        w13_sf_offsets.value().size(0) == w13_groups + 1 &&
                        w2_sf_offsets.value().size(0) == w2_groups + 1,
                    "qf_persistent_hc_moe_with_shared_boundary_csf: invalid CSF scales/offsets");
        w13_sf_off_ptr = w13_sf_offsets.value().data_ptr<int32_t>();
        w2_sf_off_ptr = w2_sf_offsets.value().data_ptr<int32_t>();
    } else if constexpr (kCsfMode == 2) {
        int64_t const w13_groups = (static_cast<int64_t>(E) * (2 * I) * (H / 16)) / 64;
        int64_t const w2_groups = (static_cast<int64_t>(E) * H * (I / 16)) / 64;
        TORCH_CHECK(w13_sf.is_cuda() && w13_sf.is_contiguous() && w13_sf.scalar_type() == at::kInt &&
                        w13_sf.numel() == w13_groups * 9 &&
                        w2_sf.is_cuda() && w2_sf.is_contiguous() && w2_sf.scalar_type() == at::kInt &&
                        w2_sf.numel() == w2_groups * 9 &&
                        w13_sf_offsets.has_value() && w13_sf_offsets.value().defined() &&
                        w2_sf_offsets.has_value() && w2_sf_offsets.value().defined() &&
                        w13_sf_offsets.value().is_cuda() && w13_sf_offsets.value().is_contiguous() &&
                        w13_sf_offsets.value().scalar_type() == at::kByte &&
                        w2_sf_offsets.value().is_cuda() && w2_sf_offsets.value().is_contiguous() &&
                        w2_sf_offsets.value().scalar_type() == at::kByte,
                    "qf_persistent_hc_moe_with_shared_boundary_csf_fw4: invalid CSF-FW4 slots/overflow");
        w13_sf_off_ptr = reinterpret_cast<int32_t const*>(w13_sf_offsets.value().data_ptr<uint8_t>());
        w2_sf_off_ptr = reinterpret_cast<int32_t const*>(w2_sf_offsets.value().data_ptr<uint8_t>());
    } else {
        TORCH_CHECK(w13_sf.is_cuda() && w13_sf.is_contiguous() && w13_sf.element_size() == 1 &&
                        w13_sf.numel() == static_cast<int64_t>(E) * (2 * I) * (H / 16) &&
                        w2_sf.is_cuda() && w2_sf.is_contiguous() && w2_sf.element_size() == 1 &&
                        w2_sf.numel() == static_cast<int64_t>(E) * H * (I / 16),
                    "qf_persistent_hc_moe_with_shared_boundary: invalid w13_sf/w2_sf");
    }

    void const* bias_ptr = nullptr;
    bool has_bias = false;
    bool bias_is_bf16 = false;
    if (correction_bias.has_value() && correction_bias.value().defined()) {
        const auto& b = correction_bias.value();
        TORCH_CHECK(b.is_cuda() && b.is_contiguous() && b.numel() == E &&
                        (b.dtype() == torch::kFloat32 || b.dtype() == torch::kBFloat16),
                    "qf_persistent_hc_moe_with_shared_boundary: invalid correction_bias");
        bias_ptr = b.data_ptr();
        has_bias = true;
        bias_is_bf16 = (b.dtype() == torch::kBFloat16);
    }

    bool const gu_fp8 = shared_gate_up_scale.has_value() && shared_gate_up_scale.value().defined();
    bool const dn_fp8 = shared_down_scale.has_value() && shared_down_scale.value().defined();
    TORCH_CHECK(gu_fp8 == dn_fp8, "qf_persistent_hc_moe_with_shared_boundary: shared weights dtype mismatch");
    bool const shared_fp8 = gu_fp8;
    float const* sh_gu_s_ptr = shared_fp8 ? shared_gate_up_scale.value().data_ptr<float>() : nullptr;
    int32_t const sh_gu_s_stride = (shared_fp8 && shared_gate_up_scale.value().numel() > 1) ? 1 : 0;
    float const* sh_dn_s_ptr = shared_fp8 ? shared_down_scale.value().data_ptr<float>() : nullptr;
    int32_t const sh_dn_s_stride = (shared_fp8 && shared_down_scale.value().numel() > 1) ? 1 : 0;
    bf16 const* shared_gw_ptr = (shared_gate_w.has_value() && shared_gate_w.value().defined())
        ? reinterpret_cast<bf16 const*>(shared_gate_w.value().data_ptr())
        : nullptr;

    c10::cuda::CUDAGuard guard(hc_x.device());
    TORCH_CHECK(g_hc_state.ensure(hc_x),
                "qf_persistent_hc_moe_with_shared_boundary: prealloc() must be called before CUDA graph capture");

    bool const small_m = (M <= kSmallMThreshold);
    int32_t const shape_idx = is_qwen4 ? 0 : 1;
    int32_t const small_idx = small_m ? 1 : 0;
    int32_t const fp8_idx = shared_fp8 ? 1 : 0;
    int32_t const csf_idx = kCsfMode;
    int32_t const num_ctas = g_hc_state.grid_ctas_hb[shape_idx][small_idx][fp8_idx][csf_idx];
    TORCH_CHECK(num_ctas >= 1,
                "qf_persistent_hc_moe_with_shared_boundary: persistent occupancy residency guard failed");

    at::Tensor out;
    if (out_opt.has_value() && out_opt.value().defined()) {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.device() == hc_x.device() && out.is_contiguous() &&
                        out.dtype() == torch::kBFloat16 && out.dim() == 2 &&
                        out.size(0) == M && out.size(1) == H,
                    "qf_persistent_hc_moe_with_shared_boundary: invalid out tensor");
    } else {
        out = at::empty({M, H}, hc_x.options());
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(hc_x.device().index()).stream();
    auto* hdr_ptr = reinterpret_cast<HcSyncHeader*>(g_hc_state.sync_buf.data_ptr());
    auto* ws_ptr = reinterpret_cast<HcMoeWorkScratch*>(g_hc_state.work_buf.data_ptr());

    int32_t const a1_stride = (a1_gscale.numel() == 1) ? 0 : 1;
    int32_t const a2_stride = (a2_gscale.numel() == 1) ? 0 : 1;
    float const rscale_f = static_cast<float>(routed_scaling_factor);

#define LAUNCH_HB_VARIANT(H_, I_, E_, K_, SM_, FP8_)                                  \
    launch_hc_persistent<H_, I_, E_, K_, SM_, true, FP8_, kCsfMode, true>(            \
        num_ctas, stream, pdl, nullptr,                                               \
        reinterpret_cast<bf16 const*>(gate_w.data_ptr()), bias_ptr,                   \
        reinterpret_cast<uint8_t const*>(w13.data_ptr()),                             \
        reinterpret_cast<uint8_t const*>(w13_sf.data_ptr()), w13_sf_off_ptr,          \
        g1_alpha.data_ptr<float>(), a1_gscale.data_ptr<float>(),                      \
        reinterpret_cast<uint8_t const*>(w2.data_ptr()),                              \
        reinterpret_cast<uint8_t const*>(w2_sf.data_ptr()), w2_sf_off_ptr,            \
        g2_alpha.data_ptr<float>(), a2_gscale.data_ptr<float>(),                      \
        nullptr, shared_gw_ptr,                                                       \
        shared_gate_up_w.data_ptr(), sh_gu_s_ptr, sh_gu_s_stride,                     \
        shared_down_w.data_ptr(), sh_dn_s_ptr, sh_dn_s_stride,                        \
        reinterpret_cast<bf16*>(out.data_ptr()), hdr_ptr, ws_ptr, M,                  \
        a1_stride, a2_stride, static_cast<int32_t>(score_func), has_bias,             \
        bias_is_bf16, renormalize, rscale_f, hb)

    if (is_qwen4) {
        if (!shared_fp8) {
            if (small_m) { LAUNCH_HB_VARIANT(2048, 512, 256, 8, true, false); }
            else         { LAUNCH_HB_VARIANT(2048, 512, 256, 8, false, false); }
        } else {
            if (small_m) { LAUNCH_HB_VARIANT(2048, 512, 256, 8, true, true); }
            else         { LAUNCH_HB_VARIANT(2048, 512, 256, 8, false, true); }
        }
    } else {
        if (!shared_fp8) {
            if (small_m) { LAUNCH_HB_VARIANT(2560, 640, 512, 10, true, false); }
            else         { LAUNCH_HB_VARIANT(2560, 640, 512, 10, false, false); }
        } else {
            if (small_m) { LAUNCH_HB_VARIANT(2560, 640, 512, 10, true, true); }
            else         { LAUNCH_HB_VARIANT(2560, 640, 512, 10, false, true); }
        }
    }
#undef LAUNCH_HB_VARIANT

    return out;
}

}  // namespace qf_persistent_hc_moe_impl

// ============================================================================
// Exported C++ Entrypoints (for bind.cpp)
// ============================================================================
bool qf_persistent_hc_moe_prealloc(
        const at::Tensor& like,
        int64_t max_m,
        int64_t max_h,
        int64_t max_i,
        int64_t max_e,
        int64_t max_topk) {
    if (!like.is_cuda()) return false;
    (void)max_m; (void)max_h; (void)max_i; (void)max_e; (void)max_topk;
    return qf_persistent_hc_moe_impl::g_hc_state.ensure(like);
}

// Existing 100% backward-compatible entrypoint (used by Track 1 SGLang wiring).
at::Tensor qf_persistent_hc_moe(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_sf,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const c10::optional<at::Tensor>& shared_out,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl,
        int64_t shared_event_handle) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_impl<0>(
        x, gate_w, correction_bias,
        w13, w13_sf, c10::nullopt, g1_alpha, a1_gscale,
        w2, w2_sf, c10::nullopt, g2_alpha, a2_gscale,
        shared_out, shared_gate_w,
        c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
        out_opt, top_k, score_func, renormalize, routed_scaling_factor,
        pdl, shared_event_handle);
}

// New fused Shared Expert entrypoint: runs BF16 or Rowwise-FP8 Shared Expert
// (gate_up_proj + SiLU + down_proj + optional sigmoid(shared_gate)) concurrently
// inside the SAME persistent launch!
at::Tensor qf_persistent_hc_moe_with_shared(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_sf,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const at::Tensor& shared_gate_up_w,
        const c10::optional<at::Tensor>& shared_gate_up_scale,
        const at::Tensor& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_impl<0>(
        x, gate_w, correction_bias,
        w13, w13_sf, c10::nullopt, g1_alpha, a1_gscale,
        w2, w2_sf, c10::nullopt, g2_alpha, a2_gscale,
        c10::nullopt, shared_gate_w,
        shared_gate_up_w, shared_gate_up_scale, shared_down_w, shared_down_scale,
        out_opt, top_k, score_func, renormalize, routed_scaling_factor,
        pdl, 0);
}

// Inline 16x4 G=64 CSF Scale Decompression entrypoints (0 extra launch, 0 shared scratch!)
at::Tensor qf_persistent_hc_moe_csf(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_sf_payload,
        const at::Tensor& w13_sf_offsets,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf_payload,
        const at::Tensor& w2_sf_offsets,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const c10::optional<at::Tensor>& shared_out,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl,
        int64_t shared_event_handle) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_impl<1>(
        x, gate_w, correction_bias,
        w13, w13_sf_payload, w13_sf_offsets, g1_alpha, a1_gscale,
        w2, w2_sf_payload, w2_sf_offsets, g2_alpha, a2_gscale,
        shared_out, shared_gate_w,
        c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
        out_opt, top_k, score_func, renormalize, routed_scaling_factor,
        pdl, shared_event_handle);
}

at::Tensor qf_persistent_hc_moe_with_shared_csf(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_sf_payload,
        const at::Tensor& w13_sf_offsets,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf_payload,
        const at::Tensor& w2_sf_offsets,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const at::Tensor& shared_gate_up_w,
        const c10::optional<at::Tensor>& shared_gate_up_scale,
        const at::Tensor& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_impl<1>(
        x, gate_w, correction_bias,
        w13, w13_sf_payload, w13_sf_offsets, g1_alpha, a1_gscale,
        w2, w2_sf_payload, w2_sf_offsets, g2_alpha, a2_gscale,
        c10::nullopt, shared_gate_w,
        shared_gate_up_w, shared_gate_up_scale, shared_down_w, shared_down_scale,
        out_opt, top_k, score_func, renormalize, routed_scaling_factor,
        pdl, 0);
}

// Inline 16x4 Fixed-36B 0-ULP CSF-FW4 Scale Decompression entrypoints (0 SMEM, 0 DP4A __syncthreads()!)
at::Tensor qf_persistent_hc_moe_csf_fw4(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_fw4_slots,
        const at::Tensor& w13_overflow_raw,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_fw4_slots,
        const at::Tensor& w2_overflow_raw,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const c10::optional<at::Tensor>& shared_out,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl,
        int64_t shared_event_handle) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_impl<2>(
        x, gate_w, correction_bias,
        w13, w13_fw4_slots, w13_overflow_raw, g1_alpha, a1_gscale,
        w2, w2_fw4_slots, w2_overflow_raw, g2_alpha, a2_gscale,
        shared_out, shared_gate_w,
        c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
        out_opt, top_k, score_func, renormalize, routed_scaling_factor,
        pdl, shared_event_handle);
}

at::Tensor qf_persistent_hc_moe_with_shared_csf_fw4(
        const at::Tensor& x,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_fw4_slots,
        const at::Tensor& w13_overflow_raw,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_fw4_slots,
        const at::Tensor& w2_overflow_raw,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const at::Tensor& shared_gate_up_w,
        const c10::optional<at::Tensor>& shared_gate_up_scale,
        const at::Tensor& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_impl<2>(
        x, gate_w, correction_bias,
        w13, w13_fw4_slots, w13_overflow_raw, g1_alpha, a1_gscale,
        w2, w2_fw4_slots, w2_overflow_raw, g2_alpha, a2_gscale,
        c10::nullopt, shared_gate_w,
        shared_gate_up_w, shared_gate_up_scale, shared_down_w, shared_down_scale,
        out_opt, top_k, score_func, renormalize, routed_scaling_factor,
        pdl, 0);
}

// Phase -1 Fused HC_boundary_2 + Persistent Post-Attn NVFP4 MoE + Shared Expert entrypoints:
// Eliminates 80 (Qwen4) / 96 (Venus) boundary launches/step at M=1 and 120-144 at M=16!
at::Tensor qf_persistent_hc_moe_with_shared_boundary(
        const at::Tensor& hc_x,
        const c10::optional<at::Tensor>& hc_y,
        const c10::optional<at::Tensor>& hc_gate_in,
        const c10::optional<at::Tensor>& hc_x_out,
        const at::Tensor& hc_norm_w,
        const at::Tensor& hc_down_fp8,
        const at::Tensor& hc_s_down,
        const at::Tensor& hc_up_fp8,
        const at::Tensor& hc_s_up,
        const c10::optional<at::Tensor>& hc_inject_bf16,
        const c10::optional<at::Tensor>& hc_gate_out,
        double hc_eps,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_sf,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const at::Tensor& shared_gate_up_w,
        const c10::optional<at::Tensor>& shared_gate_up_scale,
        const at::Tensor& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_boundary_impl<0>(
        hc_x, hc_y, hc_gate_in, hc_x_out,
        hc_norm_w, hc_down_fp8, hc_s_down, hc_up_fp8, hc_s_up,
        hc_inject_bf16, hc_gate_out, hc_eps,
        gate_w, correction_bias,
        w13, w13_sf, c10::nullopt, g1_alpha, a1_gscale,
        w2, w2_sf, c10::nullopt, g2_alpha, a2_gscale,
        shared_gate_up_w, shared_gate_up_scale, shared_down_w, shared_down_scale,
        shared_gate_w, out_opt, top_k, score_func, renormalize, routed_scaling_factor, pdl);
}

at::Tensor qf_persistent_hc_moe_with_shared_boundary_csf(
        const at::Tensor& hc_x,
        const c10::optional<at::Tensor>& hc_y,
        const c10::optional<at::Tensor>& hc_gate_in,
        const c10::optional<at::Tensor>& hc_x_out,
        const at::Tensor& hc_norm_w,
        const at::Tensor& hc_down_fp8,
        const at::Tensor& hc_s_down,
        const at::Tensor& hc_up_fp8,
        const at::Tensor& hc_s_up,
        const c10::optional<at::Tensor>& hc_inject_bf16,
        const c10::optional<at::Tensor>& hc_gate_out,
        double hc_eps,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_sf_payload,
        const at::Tensor& w13_sf_offsets,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_sf_payload,
        const at::Tensor& w2_sf_offsets,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const at::Tensor& shared_gate_up_w,
        const c10::optional<at::Tensor>& shared_gate_up_scale,
        const at::Tensor& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_boundary_impl<1>(
        hc_x, hc_y, hc_gate_in, hc_x_out,
        hc_norm_w, hc_down_fp8, hc_s_down, hc_up_fp8, hc_s_up,
        hc_inject_bf16, hc_gate_out, hc_eps,
        gate_w, correction_bias,
        w13, w13_sf_payload, w13_sf_offsets, g1_alpha, a1_gscale,
        w2, w2_sf_payload, w2_sf_offsets, g2_alpha, a2_gscale,
        shared_gate_up_w, shared_gate_up_scale, shared_down_w, shared_down_scale,
        shared_gate_w, out_opt, top_k, score_func, renormalize, routed_scaling_factor, pdl);
}

at::Tensor qf_persistent_hc_moe_with_shared_boundary_csf_fw4(
        const at::Tensor& hc_x,
        const c10::optional<at::Tensor>& hc_y,
        const c10::optional<at::Tensor>& hc_gate_in,
        const c10::optional<at::Tensor>& hc_x_out,
        const at::Tensor& hc_norm_w,
        const at::Tensor& hc_down_fp8,
        const at::Tensor& hc_s_down,
        const at::Tensor& hc_up_fp8,
        const at::Tensor& hc_s_up,
        const c10::optional<at::Tensor>& hc_inject_bf16,
        const c10::optional<at::Tensor>& hc_gate_out,
        double hc_eps,
        const at::Tensor& gate_w,
        const c10::optional<at::Tensor>& correction_bias,
        const at::Tensor& w13,
        const at::Tensor& w13_fw4_slots,
        const at::Tensor& w13_overflow_raw,
        const at::Tensor& g1_alpha,
        const at::Tensor& a1_gscale,
        const at::Tensor& w2,
        const at::Tensor& w2_fw4_slots,
        const at::Tensor& w2_overflow_raw,
        const at::Tensor& g2_alpha,
        const at::Tensor& a2_gscale,
        const at::Tensor& shared_gate_up_w,
        const c10::optional<at::Tensor>& shared_gate_up_scale,
        const at::Tensor& shared_down_w,
        const c10::optional<at::Tensor>& shared_down_scale,
        const c10::optional<at::Tensor>& shared_gate_w,
        const c10::optional<at::Tensor>& out_opt,
        int64_t top_k,
        int64_t score_func,
        bool renormalize,
        double routed_scaling_factor,
        bool pdl) {
    return qf_persistent_hc_moe_impl::dispatch_hc_moe_boundary_impl<2>(
        hc_x, hc_y, hc_gate_in, hc_x_out,
        hc_norm_w, hc_down_fp8, hc_s_down, hc_up_fp8, hc_s_up,
        hc_inject_bf16, hc_gate_out, hc_eps,
        gate_w, correction_bias,
        w13, w13_fw4_slots, w13_overflow_raw, g1_alpha, a1_gscale,
        w2, w2_fw4_slots, w2_overflow_raw, g2_alpha, a2_gscale,
        shared_gate_up_w, shared_gate_up_scale, shared_down_w, shared_down_scale,
        shared_gate_w, out_opt, top_k, score_func, renormalize, routed_scaling_factor, pdl);
}
