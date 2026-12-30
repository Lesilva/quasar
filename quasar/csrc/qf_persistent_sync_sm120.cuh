// SPDX-License-Identifier: Apache-2.0
// Quasar SM120/SM121 (GB202) Persistent Decode Megakernel Synchronization & Runtime Primitives
//
// Target Architecture: NVIDIA RTX PRO 6000 Blackwell (GB202, sm_120a / sm_121a)
//   - 188 SMs, 3 CTAs/SM x 128 threads = 564 persistent CTAs (12 warps/SM, <= 168 regs/thr)
//   - Hard SMEM cap: <= 32,768 B (32 KiB) per CTA for guaranteed 3-CTA/SM residency
//   - 128-byte cacheline-isolated monotonic self-resetting grid barriers (ZERO host memset
//     between CUDA Graph replays; 100% CUDA-Graph & SM120 PDL safe across unlimited replays)
//   - Per-expert zero-barrier FC1 -> FC2 release/acquire sense counters
//   - Runtime residency guard via cudaOccupancyMaxActiveBlocksPerMultiprocessor
//   - O(1) warp-level __match_any_sync route dedup (M*K <= 64) + CTA-parallel SMEM LPT
//     route grouping (M*K <= 160, M <= 16, K <= 10)
//   - Stream-level ScopedL2PersistWindow + persistent L2 pinning + 256-bit L2::evict_first loads

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace qf_persistent {

// ============================================================================
// GB202 3-CTA/SM x 128-Thread Persistent Contract Constants
// ============================================================================
constexpr int32_t kPersistentThreads = 128;
constexpr int32_t kPersistentWarps = 4;
constexpr int32_t kPersistentCtasPerSm = 3;
constexpr int32_t kGb202SmCount = 188;
constexpr int32_t kTargetGridCtas = kGb202SmCount * kPersistentCtasPerSm;  // 564
constexpr size_t kPersistentSmemCapBytes = 32768;                           // 32 KiB hard cap
constexpr size_t kCacheLineBytes = 128;

constexpr int32_t kMaxM = 16;
constexpr int32_t kMaxTopK = 10;
constexpr int32_t kMaxRoutes = kMaxM * kMaxTopK;  // 160
constexpr int32_t kMaxExperts = 512;
constexpr int32_t kChunkCap = 8;                  // m16n8k{32,64} n=8 tile cap

constexpr int32_t kMaxPhaseBarriers = 8;
constexpr int32_t kMaxDagCursors = 8;
constexpr int32_t kMaxSplitKSlots = 512;
constexpr int32_t kMaxTileSlots = 128;
constexpr int32_t kMaxDevices = 16;
constexpr size_t kDefaultL2PersistBytes = 32ull * 1024ull * 1024ull;  // 32 MiB on 128 MiB L2

// ============================================================================
// 128-Byte Cacheline-Isolated Persistent Synchronization Header
// Allocated ONCE per device via at::zeros, NEVER aliased with ephemeral scratch.
// ============================================================================
struct alignas(128) SyncSlot {
    int32_t val;
    uint8_t pad[124];
};
static_assert(sizeof(SyncSlot) == 128, "SyncSlot must be 128B cacheline isolated");

// Paired 256B barrier slot for 3-arg arrive_and_wait_epoch(int* barrier, ...).
struct alignas(128) BarrierPair {
    SyncSlot cnt;
    SyncSlot sense;
};
static_assert(sizeof(BarrierPair) == 256, "BarrierPair must be 256B (2 cachelines)");

struct alignas(128) PersistentSyncHeader {
    SyncSlot epoch_word;                      // Monotonic replay epoch (0 at init, updated at epilogue)
    SyncSlot entry_cnt;                       // Entry-arrival atomic counter
    SyncSlot entry_sense;                     // Entry-arrival sense tag
    SyncSlot exit_cnt;                        // Epilogue exit counter (last CTA bumps epoch_word)
    SyncSlot phase_cnt[kMaxPhaseBarriers];    // Inter-phase barrier counters (128B isolated)
    SyncSlot phase_sense[kMaxPhaseBarriers];  // Inter-phase barrier senses (128B isolated)
    SyncSlot dag_cursor[kMaxDagCursors];      // Dynamic work-stealing cursors
    SyncSlot exp_cnt[kMaxRoutes];             // Per-expert FC1->FC2 arrival counters
    SyncSlot exp_sense[kMaxRoutes];           // Per-expert FC1->FC2 sense tags
    SyncSlot splitk_cnt[kMaxSplitKSlots];     // Split-K arrival counters
    SyncSlot splitk_sense[kMaxSplitKSlots];   // Split-K sense tags
    SyncSlot tile_cnt[kMaxTileSlots];         // Per-output-tile s_last / epilogue arrival counters
};

// ============================================================================
// L2-Pinned Route Metadata Table (M <= 16, K <= 10 => <= 160 chunks of <= 8 routes)
// ============================================================================
struct alignas(128) RouteTable {
    int32_t num_groups;
    int32_t pad0[31];
    int32_t g_expert[kMaxRoutes];
    int32_t g_count[kMaxRoutes];
    int32_t g_routes[kMaxRoutes * kChunkCap];  // Canonical flat route index r = tok * K + k
    int32_t g_toks[kMaxRoutes * kChunkCap];    // Token index tok in [0, M)
    float g_weights[kMaxRoutes * kChunkCap];   // Routing weight for route r
};

struct alignas(16) RouteGroupSmem {
    int32_t cnt[kMaxExperts];
    int32_t off[kMaxExperts];
    int32_t eid[kMaxRoutes];
    int32_t pos[kMaxRoutes];
    int32_t w_hot[kPersistentWarps];
    int32_t w_cold[kPersistentWarps];
};

// ============================================================================
// 256-Bit & 128-Bit Streaming Weight Loaders (L1::no_allocate + L2::evict_first)
// ============================================================================
struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 zero_u32x8() {
    u32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = 0u;
    return r;
}

__device__ __forceinline__ u32x8 ld_global_evict_v8(void const* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDA_VERSION >= 12090
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr)
        : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "{\n"
        "  .reg .b64 p;\n"
        "  createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%8], p;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%4, %5, %6, %7}, [%8+16], p;\n"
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

__device__ __forceinline__ u32x8 ld_global_evict_v8_aligned(void const* ptr, bool aligned32) {
    if (aligned32) return ld_global_evict_v8(ptr);
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "{\n"
        "  .reg .b64 p;\n"
        "  createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%8], p;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%4, %5, %6, %7}, [%8+16], p;\n"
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

__device__ __forceinline__ uint4 ld_global_evict_v4(void const* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "{\n"
        "  .reg .b64 p;\n"
        "  createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], p;\n"
        "}\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
#else
    v = *reinterpret_cast<uint4 const*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint2 ld_global_evict_v2(void const* ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "{\n"
        "  .reg .b64 p;\n"
        "  createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], p;\n"
        "}\n"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
#else
    v = *reinterpret_cast<uint2 const*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ u32x8 ld_global_nc_v8(void const* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDA_VERSION >= 12090
    asm volatile(
        "ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
#else
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
        "ld.global.nc.v4.u32 {%4, %5, %6, %7}, [%8+16];"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
          "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
        : "l"(ptr));
#endif
    return r;
}

__device__ __forceinline__ u32x8 ld_global_coherent_v8(void const* ptr) {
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

__device__ __forceinline__ uint32_t ld_u32_nc(void const* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_coherent(void const* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint8_t ld_u8_nc(uint8_t const* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint8_t ld_u8_coherent(uint8_t const* ptr) {
    uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return static_cast<uint8_t>(v);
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

__device__ __forceinline__ int4 ld_global_coherent_i4(void const* ptr) {
    int4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ int4 ld_cg_i4(void const* ptr) {
    int4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float low_bf16(uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_bf16(uint32_t pair) {
    return __uint_as_float(pair & 0xFFFF0000u);
}

__device__ __forceinline__ int2 fp4x8_to_i8(uint32_t q) {
    constexpr uint32_t t0 = 0x03020100u, t1 = 0x0C080604u;
    constexpr uint32_t t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    uint32_t const sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t const s = q >> (16 * i);
        uint32_t const lo = __byte_perm(t0, t1, s);
        uint32_t const hi = __byte_perm(t2, t3, s);
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_int2(
        static_cast<int32_t>(__byte_perm(tmp[0], tmp[1], 0x6420u)),
        static_cast<int32_t>(__byte_perm(tmp[0], tmp[1], 0x7531u)));
}

__device__ __forceinline__ float e4m3_to_float(uint32_t code) {
    __nv_fp8_e4m3 t;
    t.__x = static_cast<uint8_t>(code);
    return static_cast<float>(t);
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

// ============================================================================
// GPU-Scope Memory Ordering, PDL & Persistent Barrier Primitives
// ============================================================================
__device__ __forceinline__ void pdl_wait(bool enable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (enable) asm volatile("bar.warp.sync 0xffffffff;\n\tgriddepcontrol.wait;" ::: "memory");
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

__device__ __forceinline__ void fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ int32_t ld_acquire_gpu_s32(int32_t const* ptr) {
    int32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
#else
    v = *reinterpret_cast<int32_t const volatile*>(ptr);
    __threadfence();
#endif
    return v;
}

__device__ __forceinline__ int32_t ld_cg_s32(int32_t const* ptr) {
    int32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
#else
    v = *reinterpret_cast<int32_t const volatile*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ void st_relaxed_gpu_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    *reinterpret_cast<int32_t volatile*>(ptr) = val;
#endif
}

__device__ __forceinline__ void st_release_gpu_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence();
    *reinterpret_cast<int32_t volatile*>(ptr) = val;
#endif
}

__device__ __forceinline__ int32_t atom_add_acq_rel_gpu_s32(int32_t* ptr, int32_t val) {
    int32_t prev;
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

__device__ __forceinline__ int32_t atom_add_relaxed_gpu_s32(int32_t* ptr, int32_t val) {
    int32_t prev;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(prev)
                 : "l"(ptr), "r"(val)
                 : "memory");
#else
    prev = atomicAdd(ptr, val);
#endif
    return prev;
}

__device__ __forceinline__ void nanosleep_u32(uint32_t ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
    (void)ns;
#endif
}

// Entry-arrival epoch latch:
//   - Every CTA latches monotonic next epoch (skipping 0 so initial zeroed memory never aliases).
//   - Participates in 128B-isolated entry_cnt / entry_sense latch without blocking Phase 0;
//     epilogue waits for all CTAs (exit_cnt == num_ctas) before advancing epoch_word.
__device__ __forceinline__ int32_t entry_latch_epoch(
        PersistentSyncHeader* hdr, int32_t num_ctas, int32_t& s_tag_smem) {
    if (threadIdx.x == 0) {
        int32_t const base = ld_acquire_gpu_s32(&hdr->epoch_word.val);
        uint32_t next = static_cast<uint32_t>(base) + 1u;
        if (next == 0u) next = 1u;
        int32_t const tag = static_cast<int32_t>(next);
        s_tag_smem = tag;
        int32_t const prev = atom_add_acq_rel_gpu_s32(&hdr->entry_cnt.val, 1);
        if (prev == num_ctas - 1) {
            st_relaxed_gpu_s32(&hdr->entry_cnt.val, 0);
            st_release_gpu_s32(&hdr->entry_sense.val, tag);
        }
    }
    __syncthreads();
    return s_tag_smem;
}

// Self-resetting monotonic epoch grid barrier (128B-isolated cnt and sense).
// Optional reset0..2 pointers are zeroed by the last arriving CTA BEFORE releasing sense.
__device__ __forceinline__ void arrive_and_wait_epoch(
        int32_t* barrier_cnt,
        int32_t* barrier_sense,
        int32_t num_ctas,
        int32_t target_epoch,
        int32_t* reset0 = nullptr,
        int32_t* reset1 = nullptr,
        int32_t* reset2 = nullptr) {
    fence_acq_rel_gpu();
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t const prev = atom_add_acq_rel_gpu_s32(barrier_cnt, 1);
        if (prev == num_ctas - 1) {
            st_relaxed_gpu_s32(barrier_cnt, 0);
            if (reset0 != nullptr) st_relaxed_gpu_s32(reset0, 0);
            if (reset1 != nullptr) st_relaxed_gpu_s32(reset1, 0);
            if (reset2 != nullptr) st_relaxed_gpu_s32(reset2, 0);
            st_release_gpu_s32(barrier_sense, target_epoch);
        } else {
            while (ld_cg_s32(barrier_sense) != target_epoch) {
                nanosleep_u32(16u);
            }
            (void)ld_acquire_gpu_s32(barrier_sense);
        }
    }
    __syncthreads();
}

// Convenience 3-arg overload for a 256B-paired barrier ([cnt (128B), sense (128B)]).
__device__ __forceinline__ void arrive_and_wait_epoch(
        int32_t* barrier, int32_t num_ctas, int32_t target_epoch) {
    arrive_and_wait_epoch(barrier, barrier + 32, num_ctas, target_epoch);
}

// Producer-only barrier arrival: only the expected_producers CTAs execute the atomic.
__device__ __forceinline__ bool producer_barrier_arrive(
        int32_t* cnt,
        int32_t* sense,
        int32_t expected_producers,
        int32_t target_epoch,
        int32_t* reset0 = nullptr,
        int32_t* reset1 = nullptr) {
    fence_acq_rel_gpu();
    __syncthreads();
    bool is_last = false;
    if (threadIdx.x == 0) {
        int32_t const prev = atom_add_acq_rel_gpu_s32(cnt, 1);
        if (prev == expected_producers - 1) {
            st_relaxed_gpu_s32(cnt, 0);
            if (reset0 != nullptr) st_relaxed_gpu_s32(reset0, 0);
            if (reset1 != nullptr) st_relaxed_gpu_s32(reset1, 0);
            if (sense != nullptr) st_release_gpu_s32(sense, target_epoch);
            is_last = true;
        }
    }
    return is_last;
}

__device__ __forceinline__ void consumer_barrier_wait(
        int32_t const* sense, int32_t target_epoch) {
    if (threadIdx.x == 0) {
        while (ld_cg_s32(sense) != target_epoch) {
            nanosleep_u32(16u);
        }
        (void)ld_acquire_gpu_s32(sense);
    }
    __syncthreads();
}

// Per-expert zero-barrier FC1 -> FC2 release/acquire handoff.
__device__ __forceinline__ void signal_expert_fc1_done(
        SyncSlot* exp_cnt,
        SyncSlot* exp_sense,
        int32_t exp_slot,
        int32_t expected_tiles,
        int32_t target_epoch) {
    fence_acq_rel_gpu();
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t const prev = atom_add_acq_rel_gpu_s32(&exp_cnt[exp_slot].val, 1);
        if (prev == expected_tiles - 1) {
            st_relaxed_gpu_s32(&exp_cnt[exp_slot].val, 0);
            st_release_gpu_s32(&exp_sense[exp_slot].val, target_epoch);
        }
    }
}

__device__ __forceinline__ void wait_expert_fc1_done(
        SyncSlot const* exp_sense, int32_t exp_slot, int32_t target_epoch) {
    if (threadIdx.x == 0) {
        while (ld_cg_s32(&exp_sense[exp_slot].val) != target_epoch) {
            nanosleep_u32(16u);
        }
        (void)ld_acquire_gpu_s32(&exp_sense[exp_slot].val);
    }
    __syncthreads();
}

// Epilogue monotonic epoch advance + PDL release.
// Non-last CTAs exit immediately (zero spin); last CTA guarantees all CTAs have passed
// entry and fenced all stores, resets exit_cnt, bumps epoch_word = target_epoch, and
// issues griddepcontrol.launch_dependents so the next replay latches target_epoch + 1.
__device__ __forceinline__ void epilogue_bump_epoch_and_trigger(
        PersistentSyncHeader* hdr, int32_t num_ctas, int32_t target_epoch, bool use_pdl) {
    fence_acq_rel_gpu();
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t const prev = atom_add_acq_rel_gpu_s32(&hdr->exit_cnt.val, 1);
        if (prev == num_ctas - 1) {
            st_relaxed_gpu_s32(&hdr->exit_cnt.val, 0);
            while (ld_cg_s32(&hdr->entry_sense.val) != target_epoch) {
                nanosleep_u32(16u);
            }
            (void)ld_acquire_gpu_s32(&hdr->entry_sense.val);
            st_release_gpu_s32(&hdr->epoch_word.val, target_epoch);
            pdl_trigger(use_pdl);
        }
    }
}

// ============================================================================
// Common Warp & Tensor-Core Math Primitives
// ============================================================================
__device__ __forceinline__ float div_rn_f32(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float exact_sigmoid(float x) {
    return div_rn_f32(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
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

__device__ __forceinline__ uint64_t pack_key_asc_id(float sel, int32_t expert_id) {
    if (!(sel == sel)) return 0ull;
    float const clean = sel + 0.0f;
    uint32_t const bits = __float_as_uint(clean);
    uint32_t const key_u32 = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    uint32_t const inv_id = 0xFFFFu - static_cast<uint32_t>(expert_id & 0xFFFF);
    return (static_cast<uint64_t>(key_u32) << 16) | static_cast<uint64_t>(inv_id);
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
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void bf16_mma_m16n8k16_half(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a2,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(0u), "r"(a2), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a2; (void)b0; (void)b1;
#endif
}

// ============================================================================
// Hybrid O(1) Warp Dedup (M*K <= 64, M <= 8) + CTA-Parallel SMEM LPT Route Grouping
// Must be called by all 128 threads of a CTA.
// ============================================================================
__device__ __forceinline__ void route_dedup_o1_warp(
        int32_t const* __restrict__ topk_ids,
        float const* __restrict__ topk_weights,
        RouteTable* __restrict__ tbl,
        RouteGroupSmem& smem,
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

        // Pass 0: routes 0..min(32, n_routes)-1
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

__device__ __forceinline__ void route_group_cta_smem(
        int32_t const* __restrict__ topk_ids,
        float const* __restrict__ topk_weights,
        RouteTable* __restrict__ tbl,
        RouteGroupSmem& smem,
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
            smem.eid[r] = raw;
            smem.pos[r] = atomicAdd(&smem.cnt[raw], 1);
        } else {
            smem.eid[r] = -1;
            smem.pos[r] = 0;
        }
    }
    __syncthreads();

    int32_t const e0 = tid * 4;
    int32_t const c0 = (e0 + 0 < E) ? smem.cnt[e0 + 0] : 0;
    int32_t const c1 = (e0 + 1 < E) ? smem.cnt[e0 + 1] : 0;
    int32_t const c2 = (e0 + 2 < E) ? smem.cnt[e0 + 2] : 0;
    int32_t const c3 = (e0 + 3 < E) ? smem.cnt[e0 + 3] : 0;
    int32_t const cs[4] = {c0, c1, c2, c3};

    // 2-bucket LPT: place heavy experts (cnt >= 4) before cold experts (1..3) so
    // multi-token chunks launch in Wave 0.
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
        int32_t const e = smem.eid[r];
        if (e >= 0) {
            int32_t const p = smem.pos[r];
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

__device__ __forceinline__ void build_route_table(
        int32_t const* __restrict__ topk_ids,
        float const* __restrict__ topk_weights,
        RouteTable* __restrict__ tbl,
        RouteGroupSmem& smem,
        int32_t M,
        int32_t K,
        int32_t E) {
    int32_t const n_routes = M * K;
    if (n_routes <= 64 && M <= kChunkCap) {
        route_dedup_o1_warp(topk_ids, topk_weights, tbl, smem, n_routes, K, E);
    } else {
        route_group_cta_smem(topk_ids, topk_weights, tbl, smem, n_routes, K, E);
    }
}

// ============================================================================
// Host-Side Runtime Residency Guard & L2 AccessPolicyWindow Helpers
// ============================================================================
template <typename KernelFn>
inline int32_t query_persistent_ctas(
        KernelFn kernel_fn, int32_t threads, size_t smem_bytes, int32_t dev) {
    int32_t bpsm = 0;
    int32_t sms = 0;
    cudaError_t const e1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bpsm, kernel_fn, threads, smem_bytes);
    cudaError_t const e2 = cudaDeviceGetAttribute(
        &sms, cudaDevAttrMultiProcessorCount, dev);
    if (e1 != cudaSuccess || e2 != cudaSuccess || bpsm < 1 || sms < 1) {
        (void)cudaGetLastError();
        return 0;
    }
    int32_t const eff_bpsm = std::min<int32_t>(kPersistentCtasPerSm, bpsm);
    return sms * eff_bpsm;
}

inline size_t query_max_l2_persist_window(int32_t dev) {
    static size_t s_max_win[kMaxDevices] = {};
    static int s_inited[kMaxDevices] = {};
    if (dev >= 0 && dev < kMaxDevices && s_inited[dev]) return s_max_win[dev];
    int win = 0;
    int max_persist = 0;
    cudaDeviceGetAttribute(&win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    size_t res = 0;
    if (win > 0 && max_persist > 0) {
        res = std::min<size_t>(
            std::min<size_t>(static_cast<size_t>(win), static_cast<size_t>(max_persist)),
            kDefaultL2PersistBytes);
    }
    if (dev >= 0 && dev < kMaxDevices) {
        s_max_win[dev] = res;
        s_inited[dev] = 1;
    }
    return res;
}

// Persistent (non-resetting) L2 pinning helper called during prealloc/warmup outside capture.
inline bool configure_persistent_l2_window(
        cudaStream_t s, int32_t dev, void const* base_ptr, size_t num_bytes) {
    if (!base_ptr || num_bytes == 0) return false;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    size_t const max_win = query_max_l2_persist_window(dev);
    if (max_win == 0) return false;
    size_t const clamped = std::min<size_t>(num_bytes, max_win);
    (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped);
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(base_ptr);
    attr.accessPolicyWindow.num_bytes = clamped;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// RAII stream-level L2 persistence window helper (graph-capture safe).
struct ScopedL2PersistWindow {
    cudaStream_t stream = nullptr;
    bool active = false;

    ScopedL2PersistWindow(
            cudaStream_t s, int32_t dev, void const* base_ptr, size_t num_bytes, bool enable) {
        if (!enable || !base_ptr || num_bytes == 0) return;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap_status) != cudaSuccess ||
            cap_status != cudaStreamCaptureStatusNone) {
            return;
        }
        size_t const max_win = query_max_l2_persist_window(dev);
        if (max_win == 0) return;
        size_t const clamped = std::min<size_t>(num_bytes, max_win);
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped);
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
            (void)cudaGetLastError();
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
                (void)cudaGetLastError();
            }
        }
    }
};

}  // namespace qf_persistent
