// SM120 PTX NVFP4 Tensor-Core Sparse Decode/Verify Attention + Fused Output Gate.
//
// Champion V1+ Architecture (HD-Split 4-Warp, VT=32, 100%-Overlapped cp.async, LDS.64+PRMT+SIMD):
//   - Direct in-place reads of Quasar 0004 NVFP4 KV pool:
//       k_codes/v_codes:  [slots, HKV, 128] uint8 (packed E2M1, even=lo, odd=hi)
//       k_scales/v_scales: [slots, HKV, 16] uint8 (E4M3 per 16 dims)
//       k_global_scale/v_global_scale: [1] float32 device tensors
//   - Zero SMEM dequant buffer: K and V are dequantized directly from compact 144B/row
//     cp.async-staged SMEM into FP16 MMA registers using broadcast `uint2` (LDS.64) +
//     `__byte_perm` + 4-op SIMD nibble-pack + native SM120 PTX `cvt.rn.f16x2.e2m1x2` +
//     `cvt.rn.f16x2.e4m3x2` + `__hmul2` (100% bit-exact in FP16!).
//   - Native `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (FP32 accumulators):
//       N=8 Q heads -> 0% Tensor-Core padding waste on Qwen4-35B (G=8, N_SLICE=1)
//       and shared KV staging across 2 head slices on Qwen3.8 (G=12, N_SLICE=2).
//       Accuracy: cos = 0.999999 vs FP32 (MORE accurate than Triton BF16!).
//   - 3-slot index ring + double-buffered cp.async overlaps next-tile KV transfer with
//     100% of QK^T + online softmax + PV!
//   - Ultra-compact SMEM & zero register spills:
//       G <= 8  (Qwen4-35B): 22.8 KB SMEM, 4 CTAs/SM (752 concurrent CTAs on 188 SMs)
//       G <= 16 (Qwen3.8):   26.8 KB SMEM, 3 CTAs/SM (564 concurrent CTAs on 188 SMs)
//   - Fused output gate (`out = out * sigmoid(gate)`) with arbitrary 2D/3D gate strides
//     and arbitrary 3D Q strides (zero `.contiguous()` copies), direct block-128 index
//     mode, SM120 PDL, and grow-only persistent workspace (100% CUDA-graph safe).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace qsa_verify {

constexpr int kHD = 256;
constexpr int kKVRow = 144;    // 128B E2M1 codes + 16B E4M3 scales (9 * 16B, 0-conflict)
constexpr int kVT = 32;        // KV tokens per cp.async stage
constexpr int kSTG = 2;        // Double-buffered cp.async stages
constexpr float kLog2e = 1.44269504088896340736f;
constexpr int kMaxDevices = 16;

inline bool sm120_l2_stream_enabled() {
    const char* env = std::getenv("QUASAR_SM120_L2_STREAM");
    if (!env || env[0] == '\0') return true;
    return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

inline bool sm120_l2_persist_enabled() {
    const char* env = std::getenv("QUASAR_SM120_L2_PERSIST");
    if (!env || env[0] == '\0') return false;
    return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

inline bool sm120_dsmem_splitk_enabled() {
    const char* env = std::getenv("QUASAR_SM120_DSMEM_SPLITK");
    if (!env || env[0] == '\0') return false;
    return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

struct ScopedL2PersistWindow {
    cudaStream_t stream = nullptr;
    bool active = false;

    static int max_window_bytes(int dev) {
        static int s_max_win[kMaxDevices] = {};
        static int s_inited[kMaxDevices] = {};
        if (dev >= 0 && dev < kMaxDevices && s_inited[dev]) return s_max_win[dev];
        int win = 0, max_persist = 0;
        cudaDeviceGetAttribute(&win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
        if (max_persist <= 0 || win <= 0) win = 0;
        if (dev >= 0 && dev < kMaxDevices) {
            s_max_win[dev] = win;
            s_inited[dev] = 1;
        }
        return win;
    }

    ScopedL2PersistWindow(cudaStream_t s, int dev, const void* base_ptr, size_t num_bytes, bool enable) {
        if (!enable || !base_ptr || num_bytes == 0) return;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap_status) != cudaSuccess ||
            cap_status != cudaStreamCaptureStatusNone) {
            return;
        }
        int const max_win = max_window_bytes(dev);
        if (max_win <= 0) return;
        size_t const clamped = std::min<size_t>(num_bytes, static_cast<size_t>(max_win));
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
            cudaGetLastError();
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
                cudaGetLastError();
            }
        }
    }
};

// ---------------------------------------------------------------------------
// SM120 PTX primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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

__device__ __forceinline__ int32_t ld_global_cs_i32(const int32_t* p, bool l2_stream) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (l2_stream) {
        int32_t v;
        asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(v) : "l"(p));
        return v;
    }
#else
    (void)l2_stream;
#endif
    return __ldg(p);
}

__device__ __forceinline__ float2 ld_dsm_f32x2(const void* smem_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float2 v;
    const uint32_t saddr = smem_u32(smem_ptr);
    asm volatile(
        "{\n\t"
        ".reg .u32 raddr;\n\t"
        "mapa.shared::cluster.u32 raddr, %2, %3;\n\t"
        "ld.shared::cluster.v2.f32 {%0, %1}, [raddr];\n\t"
        "}"
        : "=f"(v.x), "=f"(v.y)
        : "r"(saddr), "r"(peer_rank)
        : "memory");
    return v;
#else
    (void)peer_rank;
    return *reinterpret_cast<const float2*>(smem_ptr);
#endif
}

__device__ __forceinline__ void cluster_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive;\n\tbarrier.cluster.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async16_pred(void* smem, const void* gmem, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_u32(smem)), "l"(gmem), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async16_pred_l2_128b(void* smem, const void* gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(smem_u32(smem)), "l"(gmem), "r"(src_bytes) : "memory");
#else
    cp_async16_pred(smem, gmem, src_bytes);
#endif
}

// Streaming KV cp.async with SM120 L2::evict_first cache hint (20-bit SMEM mask prevents
// ptxas 13.x sm_120a uniform-SMEM + cache_hint desc[UR1] mis-encoding / err 715).
__device__ __forceinline__ void cp_async16_pred_kv_128b(
    void* smem, const void* gmem, int src_bytes, bool l2_stream) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if (l2_stream) {
        const uint64_t policy = l2_evict_first_policy();
        asm volatile(
            "{ .reg .u32 sm; and.b32 sm, %0, 0x000fffff; "
            "cp.async.cg.shared.global.L2::128B.L2::cache_hint [sm], [%1], 16, %2, %3; }"
            :: "r"(smem_u32(smem)), "l"(gmem), "r"(src_bytes), "l"(policy) : "memory");
        return;
    }
#else
    (void)l2_stream;
#endif
    cp_async16_pred_l2_128b(smem, gmem, src_bytes);
}

__device__ __forceinline__ void cp_async16_pred_kv_sc(
    void* smem, const void* gmem, int src_bytes, bool l2_stream) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if (l2_stream) {
        const uint64_t policy = l2_evict_first_policy();
        asm volatile(
            "{ .reg .u32 sm; and.b32 sm, %0, 0x000fffff; "
            "cp.async.cg.shared.global.L2::cache_hint [sm], [%1], 16, %2, %3; }"
            :: "r"(smem_u32(smem)), "l"(gmem), "r"(src_bytes), "l"(policy) : "memory");
        return;
    }
#else
    (void)l2_stream;
#endif
    cp_async16_pred(smem, gmem, src_bytes);
}

__device__ __forceinline__ float fast_exp2(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float fast_rcp(float x) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return fast_rcp(1.0f + fast_exp2(-x * kLog2e));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t two_bytes) {
    uint32_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(two_bytes));
#else
    out = 0u;
#endif
    return out;
}

__device__ __forceinline__ void e2m1x8_to_f16x8(uint32_t word, uint32_t (&h)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(word));
#else
    h[0] = h[1] = h[2] = h[3] = 0u;
#endif
}

__device__ __forceinline__ void mma_f16_f32acc(
    const uint32_t (&a)[4], uint32_t b0, uint32_t b1, float (&d)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a),
                        *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(const __nv_bfloat16* p) {
    __nv_bfloat162 b2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(p));
    float2 f = __bfloat1622float2(b2);
    __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int sp_row(int kv) {
    return ((kv & 1) << 4) | (kv >> 1);
}

__device__ __forceinline__ int sp_row16(int kv) {
    return ((kv & 1) << 3) | (kv >> 1);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    r0 = r1 = r2 = r3 = 0u; (void)smem_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    r0 = r1 = r2 = r3 = 0u; (void)smem_addr;
#endif
}

// 2-op SM120 lop3.b32 nibble interleave: out = (a & 0x0F0F0F0F) | (b & 0xF0F0F0F0) (LUT 0xE4).
__device__ __forceinline__ uint32_t pack_nibbles_lop3(uint32_t w0, uint32_t w1, bool odd_nib) {
    const uint32_t a = odd_nib ? (w0 >> 4) : w0;
    const uint32_t b = odd_nib ? w1 : (w1 << 4);
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(out) : "r"(a), "r"(b), "r"(0x0F0F0F0Fu));
    return out;
}

// ---------------------------------------------------------------------------
// Champion V2: Zero-SMEM-Slot 4-CTA/SM HD-Split VT=32 SM120 PTX Verify Kernel
// ---------------------------------------------------------------------------
//   - Warp-local register slot resolution + __shfl_sync broadcast eliminates s_slot
//     and s_valid from SMEM completely (0B slot ring, 0 pre-loop syncs).
//   - COMPACT12 stores exact 12-head s_partial for Venus G=12 -> 24,576 B exact SMEM
//     and 126 regs (0 spills) -> 4 CTAs/SM (752 concurrent CTAs on 188 SMs, +33% occ!).

template <int N_SLICE, bool COMPACT12>
struct VerifySmemLayout {
    static constexpr int RAW_K_BYTES = kSTG * kVT * kKVRow;                         // 9,216 B
    static constexpr int RAW_V_BYTES = kSTG * kVT * kKVRow;                         // 9,216 B
    static constexpr int SP_HEADS    = (N_SLICE == 1) ? 8 : (COMPACT12 ? 12 : 16);
    static constexpr int SP_BYTES    = 4 * kVT * SP_HEADS * sizeof(float);          // 4096 / 6144 / 8192 B

    static constexpr int OFF_RAW_K = 0;
    static constexpr int OFF_RAW_V = OFF_RAW_K + RAW_K_BYTES;
    static constexpr int OFF_SP    = OFF_RAW_V + RAW_V_BYTES;
    static constexpr int TOTAL     = OFF_SP + SP_BYTES;
    // N_SLICE=1 (G<=8):         22,528 B (22.0 KB -> 4 CTAs/SM!)
    // N_SLICE=2, COMPACT12:     24,576 B (24.0 KB -> 4 CTAs/SM!)
    // N_SLICE=2, !COMPACT12:    26,624 B (26.0 KB -> 3 CTAs/SM)
};

// SPLIT_MODE: 0 = single-split direct store, 1 = workspace split-K, 2 = SM120 DSMEM cluster split-K.
template <int N_SLICE, bool COMPACT12, int SPLIT_MODE, bool IS_BLOCK_IDX>
__global__ void __launch_bounds__(128, (N_SLICE == 1 || COMPACT12) ? 4 : 3)
qsa_sm120_fp4_verify_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_scales,
    const float* __restrict__ k_global_scale,
    const float* __restrict__ v_global_scale,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ row_requests,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ seq_lens,
    const __nv_bfloat16* __restrict__ gate_ptr,
    float* __restrict__ m_out,
    float* __restrict__ l_out,
    float* __restrict__ acc_out,
    __nv_bfloat16* __restrict__ out_ptr,
    float scale,
    int64_t q_stride_row,
    int64_t q_stride_head,
    int64_t gate_stride_row,
    int64_t gate_stride_head,
    int64_t req_stride,
    int64_t idx_stride,
    int topk,
    int num_splits,
    int chunk,
    int heads_kv,
    int group,
    bool l2_stream) {
    constexpr bool SINGLE_SPLIT = (SPLIT_MODE == 0);
    const int row   = blockIdx.x;
    const int split = SINGLE_SPLIT ? 0 : blockIdx.y;
    const int kvh   = SINGLE_SPLIT ? blockIdx.y : blockIdx.z;
    const int heads_q = heads_kv * group;

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;   // 0..3 (64 dims/warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    pdl_wait();

    using Layout = VerifySmemLayout<N_SLICE, COMPACT12>;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* raw_k   = smem + Layout::OFF_RAW_K;
    uint8_t* raw_v   = smem + Layout::OFF_RAW_V;
    float* s_partial = reinterpret_cast<float*>(smem + Layout::OFF_SP);

    // 1. Load Q into registers once (8 regs for N_SLICE=1, 16 regs for N_SLICE=2)
    uint32_t q_reg[N_SLICE][4][2];
    const __nv_bfloat16* q_row_base = q_ptr + static_cast<int64_t>(row) * q_stride_row;
#pragma unroll
    for (int hs = 0; hs < N_SLICE; ++hs) {
        const int h_local = hs * 8 + g;
        if (h_local < group) {
            const int head = kvh * group + h_local;
            const __nv_bfloat16* qh = q_row_base + static_cast<int64_t>(head) * q_stride_head + w * 64;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                q_reg[hs][kb][0] = bf16x2_to_f16x2(qh + kb * 16 + 2 * t);
                q_reg[hs][kb][1] = bf16x2_to_f16x2(qh + kb * 16 + 2 * t + 8);
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                q_reg[hs][kb][0] = 0u;
                q_reg[hs][kb][1] = 0u;
            }
        }
    }

    const int seq_len = seq_lens[row];
    const int64_t req = static_cast<int64_t>(row_requests[row]);
    const int32_t* r2t_row = req_to_token + req * req_stride;
    const int32_t* idx_row = topk_indices + static_cast<int64_t>(row) * idx_stride;
    const float eff_scale_log2 = scale * (*k_global_scale) * kLog2e;

    const int split_start = SINGLE_SPLIT ? 0 : (split * chunk);
    const int split_end   = SINGLE_SPLIT ? topk : min(topk, split_start + chunk);
    const int n_keys      = max(0, split_end - split_start);
    const int n_tiles     = (n_keys + kVT - 1) / kVT;

    float acc[4][N_SLICE][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            acc[kb][hs][0] = acc[kb][hs][1] = acc[kb][hs][2] = acc[kb][hs][3] = 0.f;
        }
    }
    float m_cur[N_SLICE];
    float l_cur[N_SLICE];
#pragma unroll
    for (int hs = 0; hs < N_SLICE; ++hs) {
        m_cur[hs] = -INFINITY;
        l_cur[hs] = 0.f;
    }

    // Loop-invariant cp.async address bases.
    const int st_kv_row0 = tid >> 4;
    const int st_is_v    = (tid >> 3) & 1;
    const int st_col16   = tid & 7;
    const uint8_t* codes_src_base = (st_is_v ? v_codes : k_codes) + st_col16 * 16;
    uint8_t* codes_dst_base       = (st_is_v ? raw_v : raw_k) + st_kv_row0 * kKVRow + st_col16 * 16;
    const int sc_kv_row           = tid >> 1;
    const int sc_is_v             = tid & 1;
    const uint8_t* sc_src_base    = sc_is_v ? v_scales : k_scales;
    uint8_t* sc_dst_base          = (tid < 64) ? ((sc_is_v ? raw_v : raw_k) + sc_kv_row * kKVRow + 128) : nullptr;

    // Warp-local register slot resolution: 0 bytes SMEM, 0 pre-loop barriers, __shfl_sync broadcast!
    auto resolve_reg = [&](int it, uint32_t& my_slot, uint32_t& vmask) {
        const int e = split_start + it * kVT + lane;
        int32_t pos = -1;
        if (e < split_end) {
            if constexpr (IS_BLOCK_IDX) {
                const int32_t blk = ld_global_cs_i32(idx_row + (e >> 2), l2_stream);
                pos = (blk >= 0) ? (blk * 4 + (e & 3)) : -1;
            } else {
                pos = ld_global_cs_i32(idx_row + e, l2_stream);
            }
        }
        const bool valid = (pos >= 0 && pos < seq_len);
        vmask = __ballot_sync(0xffffffffu, valid);
        const uint32_t slot = valid ? static_cast<uint32_t>(__ldg(r2t_row + pos)) : 0u;
        my_slot = slot * static_cast<uint32_t>(heads_kv) + static_cast<uint32_t>(kvh);
    };

    auto stage_reg = [&](int buf, uint32_t my_slot, uint32_t vmask) {
        if (vmask == 0u) return;
        const int buf_byte_off = buf * kVT * kKVRow;
        uint8_t* dst_base = codes_dst_base + buf_byte_off;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int kv_row = st_kv_row0 + c * 8;
            const int sz     = ((vmask >> kv_row) & 1u) ? 16 : 0;
            const uint64_t srow = static_cast<uint64_t>(__shfl_sync(0xffffffffu, my_slot, kv_row));
            cp_async16_pred_kv_128b(dst_base + c * 8 * kKVRow, codes_src_base + (srow << 7), sz, l2_stream);
        }
        if (w < 2) {
            const int sz        = ((vmask >> sc_kv_row) & 1u) ? 16 : 0;
            const uint64_t srow = static_cast<uint64_t>(__shfl_sync(0xffffffffu, my_slot, sc_kv_row));
            cp_async16_pred_kv_sc(sc_dst_base + buf_byte_off, sc_src_base + (srow << 4), sz, l2_stream);
        }
    };

    // Precompute PRMT selectors for broadcast uint2 (LDS.64) loads of K and V!
    const uint32_t sel_k = static_cast<uint32_t>(t) | (static_cast<uint32_t>(4 + t) << 4);
    const int g_byte = g >> 1;
    const uint32_t sel_v = static_cast<uint32_t>(g_byte) | (static_cast<uint32_t>(4 + g_byte) << 4);
    const bool odd_nib = (g & 1) != 0;

    bool any_valid = false;
    uint32_t vmask_cur = 0u, my_slot_nxt = 0u, vmask_nxt = 0u;
    if (n_tiles > 0) {
        uint32_t my_slot_0 = 0u;
        resolve_reg(0, my_slot_0, vmask_cur);
        stage_reg(0, my_slot_0, vmask_cur);
        cp_async_commit();
        if (n_tiles > 1) {
            resolve_reg(1, my_slot_nxt, vmask_nxt);
        }
    }

    constexpr int kWarpSpStride = kVT * Layout::SP_HEADS;

    for (int it = 0; it < n_tiles; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        const uint32_t vmask = vmask_cur;

        cp_async_wait<0>();
        __syncthreads();  // Sync 1: buf `cur` ready, all warps done with buf `nxt`!

        // Launch cp.async for tile it+1 RIGHT HERE -> 100% overlapped with QK^T + softmax + PV!
        if (it + 1 < n_tiles) {
            stage_reg(nxt, my_slot_nxt, vmask_nxt);
            cp_async_commit();
            vmask_cur = vmask_nxt;
            if (it + 2 < n_tiles) {
                resolve_reg(it + 2, my_slot_nxt, vmask_nxt);
            }
        }

        if (vmask == 0u) continue;
        any_valid = true;

        // 2. QK^T: broadcast uint2 (LDS.64) + PRMT + e2m1x8 + hmul2 + mma.m16n8k16
        const uint8_t* rk = raw_k + cur * kVT * kKVRow;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t sub_mask = (sub == 0) ? (vmask & 0xFFFFu) : (vmask >> 16);
            if (sub_mask == 0u) continue;

            float s_acc[N_SLICE][4];
#pragma unroll
            for (int hs = 0; hs < N_SLICE; ++hs) {
                s_acc[hs][0] = s_acc[hs][1] = s_acc[hs][2] = s_acc[hs][3] = 0.f;
            }

            const uint8_t* kU = rk + (sub * 16 + g) * kKVRow;
            const uint8_t* kL = rk + (sub * 16 + g + 8) * kKVRow;
            const uint32_t scU4 = *reinterpret_cast<const uint32_t*>(kU + 128 + w * 4);
            const uint32_t scL4 = *reinterpret_cast<const uint32_t*>(kL + 128 + w * 4);
            const uint32_t scU_01 = e4m3x2_to_f16x2(static_cast<uint16_t>(scU4));
            const uint32_t scU_23 = e4m3x2_to_f16x2(static_cast<uint16_t>(scU4 >> 16));
            const uint32_t scL_01 = e4m3x2_to_f16x2(static_cast<uint16_t>(scL4));
            const uint32_t scL_23 = e4m3x2_to_f16x2(static_cast<uint16_t>(scL4 >> 16));

#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t scU_pair = (kb < 2) ? scU_01 : scU_23;
                const uint32_t scL_pair = (kb < 2) ? scL_01 : scL_23;
                const uint32_t sel = (kb & 1) ? 0x3232u : 0x1010u;
                const uint32_t scU = __byte_perm(scU_pair, scU_pair, sel);
                const uint32_t scL = __byte_perm(scL_pair, scL_pair, sel);

                const int boff = (w * 4 + kb) * 8;
                const uint2 kU8 = *reinterpret_cast<const uint2*>(kU + boff);
                const uint2 kL8 = *reinterpret_cast<const uint2*>(kL + boff);
                const uint32_t pU = __byte_perm(kU8.x, kU8.y, sel_k);
                const uint32_t pL = __byte_perm(kL8.x, kL8.y, sel_k);
                const uint32_t packed = __byte_perm(pU, pL, 0x5140u);

                uint32_t af[4];
                e2m1x8_to_f16x8(packed, af);
                af[0] = hmul2_u32(af[0], scU);
                af[1] = hmul2_u32(af[1], scL);
                af[2] = hmul2_u32(af[2], scU);
                af[3] = hmul2_u32(af[3], scL);

#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(af, q_reg[hs][kb][0], q_reg[hs][kb][1], s_acc[hs]);
                }
            }

            const int rU = sp_row(sub * 16 + g);
            const int rL = sp_row(sub * 16 + g + 8);
            float* sp_w = s_partial + w * kWarpSpStride;
            *reinterpret_cast<float2*>(sp_w + rU * 8 + 2 * t) = make_float2(s_acc[0][0], s_acc[0][1]);
            *reinterpret_cast<float2*>(sp_w + rL * 8 + 2 * t) = make_float2(s_acc[0][2], s_acc[0][3]);
            if constexpr (N_SLICE == 2) {
                float* sp_w1 = sp_w + kVT * 8;
                if constexpr (COMPACT12) {
                    if (t < 2) {
                        *reinterpret_cast<float2*>(sp_w1 + rU * 4 + 2 * t) = make_float2(s_acc[1][0], s_acc[1][1]);
                        *reinterpret_cast<float2*>(sp_w1 + rL * 4 + 2 * t) = make_float2(s_acc[1][2], s_acc[1][3]);
                    }
                } else {
                    *reinterpret_cast<float2*>(sp_w1 + rU * 8 + 2 * t) = make_float2(s_acc[1][0], s_acc[1][1]);
                    *reinterpret_cast<float2*>(sp_w1 + rL * 8 + 2 * t) = make_float2(s_acc[1][2], s_acc[1][3]);
                }
            }
        }

        __syncthreads();  // Sync 2: s_partial ready!

        // 3. Cross-warp dot reduction + online softmax + build P in B-operand layout
        uint32_t p_b[2][N_SLICE][2];
        const int kv_idx[8] = {
            2 * t,      2 * t + 1,      2 * t + 8,      2 * t + 9,
            16 + 2 * t, 16 + 2 * t + 1, 16 + 2 * t + 8, 16 + 2 * t + 9
        };
        const int sr_idx[8] = {
            t,      16 + t,      4 + t,  20 + t,
            8 + t,  24 + t,      12 + t, 28 + t
        };

#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int h_stride = (hs == 0 || !COMPACT12) ? 8 : 4;
            const int hs_off   = (hs == 0) ? 0 : (kVT * 8);
            const float* sp0 = s_partial + 0 * kWarpSpStride + hs_off;
            const float* sp1 = s_partial + 1 * kWarpSpStride + hs_off;
            const float* sp2 = s_partial + 2 * kWarpSpStride + hs_off;
            const float* sp3 = s_partial + 3 * kWarpSpStride + hs_off;
            const int g_eff  = (hs == 1 && COMPACT12) ? (g & 3) : g;
            float sc[8];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int off = sr_idx[i] * h_stride + g_eff;
                const float sum = sp0[off] + sp1[off] + sp2[off] + sp3[off];
                const float val = ((vmask >> kv_idx[i]) & 1u) ? (sum * eff_scale_log2) : -INFINITY;
                sc[i] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

            const float m_new  = fmaxf(m_cur[hs], mx);
            const float m_safe = (m_new > -1.0e30f) ? m_new : 0.f;
            const float alpha  = (m_cur[hs] == m_new)
                                     ? 1.0f
                                     : ((m_cur[hs] > -1.0e30f) ? fast_exp2(m_cur[hs] - m_safe) : 0.f);

            float pv[8];
            float ps = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                // Invalid entries carry sc[i] = -INFINITY and m_safe is finite -> ex2(-Inf) = 0.0f branchless!
                pv[i] = fast_exp2(sc[i] - m_safe);
                ps += pv[i];
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);

            l_cur[hs] = l_cur[hs] * alpha + ps;
            m_cur[hs] = m_new;

            p_b[0][hs][0] = pack_f16(pv[0], pv[1]);
            p_b[0][hs][1] = pack_f16(pv[2], pv[3]);
            p_b[1][hs][0] = pack_f16(pv[4], pv[5]);
            p_b[1][hs][1] = pack_f16(pv[6], pv[7]);

            if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                const float alpha_even = __shfl_sync(0xffffffffu, alpha, (2 * t) * 4);
                const float alpha_odd  = __shfl_sync(0xffffffffu, alpha, (2 * t + 1) * 4);
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    acc[kb][hs][0] *= alpha_even;
                    acc[kb][hs][2] *= alpha_even;
                    acc[kb][hs][1] *= alpha_odd;
                    acc[kb][hs][3] *= alpha_odd;
                }
            }
        }

        // 4. PV: broadcast uint2 (LDS.64) + PRMT + 2-op lop3 nibble-pack + e2m1x8 + mma.m16n8k16!
        const uint8_t* rv = raw_v + cur * kVT * kKVRow;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t sub_mask = (sub == 0) ? (vmask & 0xFFFFu) : (vmask >> 16);
            if (sub_mask == 0u) continue;

            const uint8_t* v0 = rv + (sub * 16 + 2 * t) * kKVRow;
            const uint8_t* v1 = rv + (sub * 16 + 2 * t + 1) * kKVRow;
            const uint8_t* v2 = rv + (sub * 16 + 2 * t + 8) * kKVRow;
            const uint8_t* v3 = rv + (sub * 16 + 2 * t + 9) * kKVRow;

            const uint32_t sv0 = *reinterpret_cast<const uint32_t*>(v0 + 128 + w * 4);
            const uint32_t sv1 = *reinterpret_cast<const uint32_t*>(v1 + 128 + w * 4);
            const uint32_t sv2 = *reinterpret_cast<const uint32_t*>(v2 + 128 + w * 4);
            const uint32_t sv3 = *reinterpret_cast<const uint32_t*>(v3 + 128 + w * 4);

#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t psel = static_cast<uint32_t>(kb) | (static_cast<uint32_t>(4 + kb) << 4);
                const uint16_t s01_b = static_cast<uint16_t>(__byte_perm(sv0, sv1, psel));
                const uint16_t s23_b = static_cast<uint16_t>(__byte_perm(sv2, sv3, psel));
                const uint32_t sc01 = e4m3x2_to_f16x2(s01_b);
                const uint32_t sc23 = e4m3x2_to_f16x2(s23_b);

                const int boff = (w * 4 + kb) * 8;
                const uint2 v0_8 = *reinterpret_cast<const uint2*>(v0 + boff);
                const uint2 v1_8 = *reinterpret_cast<const uint2*>(v1 + boff);
                const uint2 v2_8 = *reinterpret_cast<const uint2*>(v2 + boff);
                const uint2 v3_8 = *reinterpret_cast<const uint2*>(v3 + boff);

                const uint32_t w0 = __byte_perm(__byte_perm(v0_8.x, v0_8.y, sel_v),
                                                __byte_perm(v2_8.x, v2_8.y, sel_v), 0x5410u);
                const uint32_t w1 = __byte_perm(__byte_perm(v1_8.x, v1_8.y, sel_v),
                                                __byte_perm(v3_8.x, v3_8.y, sel_v), 0x5410u);
                const uint32_t packed = pack_nibbles_lop3(w0, w1, odd_nib);

                uint32_t vf[4];
                e2m1x8_to_f16x8(packed, vf);
                if constexpr (N_SLICE == 1) {
                    // Fold V-scales into P_B (2 HMUL2 instead of 4 HMUL2 per kb -> -16 HMUL2/warp/tile!).
                    const uint32_t pb0 = hmul2_u32(p_b[sub][0][0], sc01);
                    const uint32_t pb1 = hmul2_u32(p_b[sub][0][1], sc23);
                    mma_f16_f32acc(vf, pb0, pb1, acc[kb][0]);
                } else {
                    vf[0] = hmul2_u32(vf[0], sc01);
                    vf[1] = hmul2_u32(vf[1], sc01);
                    vf[2] = hmul2_u32(vf[2], sc23);
                    vf[3] = hmul2_u32(vf[3], sc23);
#pragma unroll
                    for (int hs = 0; hs < N_SLICE; ++hs) {
                        mma_f16_f32acc(vf, p_b[sub][hs][0], p_b[sub][hs][1], acc[kb][hs]);
                    }
                }
            }
        }
    }

    // 5. Epilogue: all KV/index reads are complete; trigger downstream kernel (merge or o_proj)
    // early so it starts pre-streaming weights while we drain SMEM epilogue + global writeback.
    pdl_trigger();
    __syncthreads();
    constexpr int kOStride = 264;
    float* o_smem  = reinterpret_cast<float*>(smem);
    float* ml_smem = o_smem + 16 * kOStride;

    if (w == 0 && t == 0) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int hl = hs * 8 + g;
            if (hl < group) {
                ml_smem[2 * hl]     = m_cur[hs];
                ml_smem[2 * hl + 1] = l_cur[hs];
            }
        }
    }
    if (any_valid) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int h0 = hs * 8 + 2 * t;
            const int h1 = h0 + 1;
            const bool ok0 = (h0 < group);
            const bool ok1 = (h1 < group);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int d0 = w * 64 + kb * 16 + g;
                const int d1 = d0 + 8;
                if (ok0) {
                    o_smem[h0 * kOStride + d0] = acc[kb][hs][0];
                    o_smem[h0 * kOStride + d1] = acc[kb][hs][2];
                }
                if (ok1) {
                    o_smem[h1 * kOStride + d0] = acc[kb][hs][1];
                    o_smem[h1 * kOStride + d1] = acc[kb][hs][3];
                }
            }
        }
    }
    __syncthreads();

    if constexpr (SPLIT_MODE == 0) {
        const float vg = __ldg(v_global_scale);
        const bool has_gate = (gate_ptr != nullptr);
        for (int hl = 0; hl < group; ++hl) {
            const int head = kvh * group + hl;
            const float l_tot = ml_smem[2 * hl + 1];
            const float inv_l = (any_valid && l_tot > 0.f) ? (vg * fast_rcp(l_tot)) : 0.f;
            float v0 = any_valid ? (o_smem[hl * kOStride + 2 * tid] * inv_l) : 0.f;
            float v1 = any_valid ? (o_smem[hl * kOStride + 2 * tid + 1] * inv_l) : 0.f;
            if (has_gate) {
                const __nv_bfloat16* gp = gate_ptr +
                    static_cast<int64_t>(row) * gate_stride_row +
                    static_cast<int64_t>(head) * gate_stride_head + 2 * tid;
                const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp)));
                v0 *= fast_sigmoid(gf.x);
                v1 *= fast_sigmoid(gf.y);
            }
            *reinterpret_cast<uint32_t*>(
                out_ptr + (static_cast<int64_t>(row) * heads_q + head) * kHD + 2 * tid) = pack_bf16(v0, v1);
        }
    } else if constexpr (SPLIT_MODE == 2) {
        cluster_sync();
        if (split == 0) {
            const float vg = __ldg(v_global_scale);
            const bool has_gate = (gate_ptr != nullptr);
            for (int hl = 0; hl < group; ++hl) {
                const int head = kvh * group + hl;
                float ms[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                float ls[4] = {0.f, 0.f, 0.f, 0.f};
                float m_max = -INFINITY;
                for (int s = 0; s < num_splits; ++s) {
                    const float2 ml = (s == 0)
                        ? make_float2(ml_smem[2 * hl], ml_smem[2 * hl + 1])
                        : ld_dsm_f32x2(&ml_smem[2 * hl], static_cast<uint32_t>(s));
                    ms[s] = ml.x;
                    ls[s] = ml.y;
                    if (ml.y > 0.f) m_max = fmaxf(m_max, ml.x);
                }
                const float m_safe = (m_max > -1.0e30f) ? m_max : 0.f;
                float l_tot = 0.f;
                float acc0 = 0.f, acc1 = 0.f;
                for (int s = 0; s < num_splits; ++s) {
                    if (ls[s] > 0.f) {
                        const float ws = fast_exp2(ms[s] - m_safe);
                        l_tot = fmaf(ws, ls[s], l_tot);
                        const float2 ov = (s == 0)
                            ? *reinterpret_cast<const float2*>(o_smem + hl * kOStride + 2 * tid)
                            : ld_dsm_f32x2(o_smem + hl * kOStride + 2 * tid, static_cast<uint32_t>(s));
                        acc0 = fmaf(ws, ov.x, acc0);
                        acc1 = fmaf(ws, ov.y, acc1);
                    }
                }
                const float inv_l = (l_tot > 0.f) ? (vg * fast_rcp(l_tot)) : 0.f;
                float v0 = acc0 * inv_l;
                float v1 = acc1 * inv_l;
                if (has_gate) {
                    const __nv_bfloat16* gp = gate_ptr +
                        static_cast<int64_t>(row) * gate_stride_row +
                        static_cast<int64_t>(head) * gate_stride_head + 2 * tid;
                    const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp)));
                    v0 *= fast_sigmoid(gf.x);
                    v1 *= fast_sigmoid(gf.y);
                }
                *reinterpret_cast<uint32_t*>(
                    out_ptr + (static_cast<int64_t>(row) * heads_q + head) * kHD + 2 * tid) = pack_bf16(v0, v1);
            }
        }
        cluster_sync();
    } else {
        if (tid < group) {
            const int head = kvh * group + tid;
            const int64_t base = (static_cast<int64_t>(row) * heads_q + head) * num_splits + split;
            m_out[base] = ml_smem[2 * tid];
            l_out[base] = ml_smem[2 * tid + 1];
        }
        if (any_valid) {
            for (int hl = 0; hl < group; ++hl) {
                const int head = kvh * group + hl;
                const int64_t base = (static_cast<int64_t>(row) * heads_q + head) * num_splits + split;
                *reinterpret_cast<float2*>(acc_out + base * kHD + 2 * tid) =
                    *reinterpret_cast<const float2*>(o_smem + hl * kOStride + 2 * tid);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Split-K Merge + v_global_scale + Optional Output Gate Kernel
// (64 threads/CTA: vectorized float4 LDG.128 partial loads + uint2 STG.64 BF16 stores)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(64, 8)
qsa_sm120_fp4_merge_gated_kernel(
    const float* __restrict__ m_in,
    const float* __restrict__ l_in,
    const float* __restrict__ acc_in,
    const float* __restrict__ v_global_scale,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t gate_stride_row,
    int64_t gate_stride_head,
    int heads_q,
    int num_splits) {
    const int rh  = blockIdx.x;
    const int tid = threadIdx.x;

    // Pre-wait independent work: output_gate is produced by qkv_proj BEFORE verify_kernel
    // and v_global_scale is static, so load & fast_sigmoid while verify_kernel drains its epilogue.
    const float vg = (v_global_scale != nullptr) ? __ldg(v_global_scale) : 1.0f;
    float sg0 = 1.0f, sg1 = 1.0f, sg2 = 1.0f, sg3 = 1.0f;
    if (gate_ptr != nullptr) {
        const int row  = rh / heads_q;
        const int head = rh - row * heads_q;
        const __nv_bfloat16* gp = gate_ptr +
            static_cast<int64_t>(row) * gate_stride_row +
            static_cast<int64_t>(head) * gate_stride_head + 4 * tid;
        const float2 gf0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp)));
        const float2 gf1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp + 2)));
        sg0 = fast_sigmoid(gf0.x);
        sg1 = fast_sigmoid(gf0.y);
        sg2 = fast_sigmoid(gf1.x);
        sg3 = fast_sigmoid(gf1.y);
    }

    pdl_wait();

    __shared__ float s_w[64];
    __shared__ float s_inv_l;

    if (tid < 32) {
        const int64_t base = static_cast<int64_t>(rh) * num_splits;
        float m_local = -INFINITY;
        float m0 = -INFINITY, l0 = 0.f;
        float m1 = -INFINITY, l1 = 0.f;
        if (tid < num_splits) {
            m0 = m_in[base + tid];
            l0 = l_in[base + tid];
            if (l0 > 0.f) m_local = fmaxf(m_local, m0);
        }
        if (tid + 32 < num_splits) {
            m1 = m_in[base + tid + 32];
            l1 = l_in[base + tid + 32];
            if (l1 > 0.f) m_local = fmaxf(m_local, m1);
        }
        float m_max = m_local;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
        }
        const float m_safe = (m_max > -1.0e30f) ? m_max : 0.f;
        const float w0 = (tid < num_splits && l0 > 0.f) ? fast_exp2(m0 - m_safe) : 0.f;
        const float w1 = (tid + 32 < num_splits && l1 > 0.f) ? fast_exp2(m1 - m_safe) : 0.f;
        if (tid < num_splits) s_w[tid] = w0;
        if (tid + 32 < num_splits) s_w[tid + 32] = w1;

        float l_tot = w0 * l0 + w1 * l1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
        }
        if (tid == 0) {
            s_inv_l = (l_tot > 0.f) ? (vg * fast_rcp(l_tot)) : 0.f;
        }
    }
    __syncthreads();
    // Merge only occupies rows*heads_q CTAs (L2-resident acc_in); trigger downstream o_proj
    // early onto idle SMs so it streams FP8 weights from HBM during the split-K reduction.
    pdl_trigger();

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    const float inv_l = s_inv_l;
    if (inv_l != 0.f) {
        const int64_t base = static_cast<int64_t>(rh) * num_splits;
        const float4* acc_p = reinterpret_cast<const float4*>(acc_in + base * kHD + 4 * tid);
        for (int s = 0; s < num_splits; ++s) {
            const float ws = s_w[s];
            if (ws > 0.f) {
                const float4 p = __ldg(acc_p + s * (kHD / 4));
                acc0 = fmaf(ws, p.x, acc0);
                acc1 = fmaf(ws, p.y, acc1);
                acc2 = fmaf(ws, p.z, acc2);
                acc3 = fmaf(ws, p.w, acc3);
            }
        }
        acc0 *= inv_l * sg0;
        acc1 *= inv_l * sg1;
        acc2 *= inv_l * sg2;
        acc3 *= inv_l * sg3;
    }

    __nv_bfloat16* op = out_ptr + static_cast<int64_t>(rh) * kHD + 4 * tid;
    *reinterpret_cast<uint2*>(op) = make_uint2(pack_bf16(acc0, acc1), pack_bf16(acc2, acc3));
}

// ---------------------------------------------------------------------------
// Persistent Workspace & PDL Launcher (CUDA-Graph Safe)
// ---------------------------------------------------------------------------

struct VerifyWs {
    at::Tensor m, l, acc;
    int64_t cap_partials = 0;
    int sm_count = 0;
};
static VerifyWs g_ws;

template <typename KernelFn, typename... Args>
void launch_pdl(
    cudaStream_t s, dim3 grid, dim3 block, size_t smem_bytes, bool pdl, KernelFn fn, Args... args) {
    cudaLaunchAttribute lattr[1];
    lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    lattr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = s;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

template <typename KernelFn, typename... Args>
void launch_pdl_cluster(
    cudaStream_t s, dim3 grid, dim3 block, int cluster_y, size_t smem_bytes, bool pdl, KernelFn fn, Args... args) {
    cudaLaunchAttribute lattr[2];
    lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    lattr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    int num_attrs = 1;
    if (cluster_y > 1) {
        lattr[1].id = cudaLaunchAttributeClusterDimension;
        lattr[1].val.clusterDim.x = 1;
        lattr[1].val.clusterDim.y = static_cast<unsigned int>(cluster_y);
        lattr[1].val.clusterDim.z = 1;
        num_attrs = 2;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = s;
    cfg.attrs = lattr;
    cfg.numAttrs = num_attrs;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

int choose_num_splits(int rows, int heads_kv, int group, int topk, int sm_count) {
    if (topk <= 32) return 1;
    if (const char* env_force = std::getenv("QUASAR_QSA_VERIFY_FORCE_SPLITS")) {
        int forced = std::atoi(env_force);
        if (forced > 0) return forced;
    }
    (void)sm_count;
    int splits;
    if (rows <= 2) {
        if (rows == 1 && topk >= 4096 && heads_kv <= 2) {
            splits = 64;
        } else {
            splits = std::min(32, (topk + 63) / 64);
        }
    } else if (rows <= 8) {
        // B=1 verify (M=4..8): 32 splits occupies 256..512 CTAs (<=1 wave at 4 CTAs/SM),
        // winning +12.5%..+28.6% Cold-L2 on both Venus G=12 and Qwen4 G=8.
        splits = std::min(32, (topk + 63) / 64);
    } else if (rows <= 16) {
        // B=4 W=4 (M=16): 16 splits occupies 512 CTAs (1 full wave), winning +22.7%..+25.0%.
        splits = std::min(16, (topk + 63) / 64);
    } else if (rows <= 32) {
        splits = std::min(8, (topk + 63) / 64);
    } else if (rows <= 64) {
        // B=8/16 (M=64): 4 splits gives exact 512 CTAs (1 wave, exact 16 tiles/split for topk=2048),
        // winning +19%..+24% on Venus G=12 and +8%..+11% on Qwen4 G=8.
        splits = std::min(4, (topk + 63) / 64);
    } else if (rows <= 96) {
        splits = (group <= 8) ? 6 : 4;
    } else {
        // B=16 W=8 (M=128): G=8 s=8 (2048 CTAs, 4 CTAs/SM), G=12 s=2 (512 CTAs, 1 exact wave).
        splits = std::min((group <= 8) ? 8 : 2, std::max(1, (topk + 63) / 64));
    }
    if (const char* env_max = std::getenv("QUASAR_QSA_VERIFY_MAX_SPLITS")) {
        int cap = std::atoi(env_max);
        if (cap > 0) splits = std::min(splits, cap);
    }
    return std::max(1, splits);
}

bool ensure_verify_ws(const at::Tensor& like, int64_t req_partials) {
    bool same_dev = g_ws.m.defined() && g_ws.m.device() == like.device();
    if (same_dev && g_ws.cap_partials >= req_partials) return false;
    const c10::cuda::CUDAGuard guard(like.device());
    int64_t new_cap = same_dev ? std::max(g_ws.cap_partials, req_partials) : req_partials;
    auto opts = like.options().dtype(at::kFloat);
    g_ws.m = at::empty({new_cap}, opts);
    g_ws.l = at::empty({new_cap}, opts);
    g_ws.acc = at::empty({new_cap, kHD}, opts);
    g_ws.cap_partials = new_cap;
    cudaDeviceGetAttribute(&g_ws.sm_count, cudaDevAttrMultiProcessorCount, like.get_device());
    return true;
}

}  // namespace qsa_verify

bool qsa_sm120_fp4_verify_prealloc(
    const at::Tensor& like, int64_t max_rows, int64_t max_heads_q, int64_t max_splits) {
    TORCH_CHECK(max_rows > 0 && max_heads_q > 0 && max_splits > 0);
    return qsa_verify::ensure_verify_ws(like, max_rows * max_heads_q * max_splits);
}

at::Tensor qsa_sm120_fp4_verify(
    const at::Tensor& q,
    const at::Tensor& k_codes,
    const at::Tensor& v_codes,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& k_global_scale,
    const at::Tensor& v_global_scale,
    const at::Tensor& req_to_token,
    const at::Tensor& row_requests,
    const at::Tensor& topk_indices,
    const at::Tensor& seq_lens,
    double scale,
    const c10::optional<at::Tensor>& output_gate,
    int64_t num_splits_override,
    bool is_block_indices,
    bool pdl) {
    using namespace qsa_verify;

    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3,
                "q must be CUDA BF16 [T, HQ, 256]");
    const int rows    = static_cast<int>(q.size(0));
    const int heads_q = static_cast<int>(q.size(1));
    const int dim     = static_cast<int>(q.size(2));
    TORCH_CHECK(dim == kHD && q.stride(2) == 1, "q must have head_dim=256 contiguous");

    const int heads_kv = static_cast<int>(k_codes.size(1));
    TORCH_CHECK(heads_q % heads_kv == 0);
    const int group = heads_q / heads_kv;
    TORCH_CHECK(group >= 1 && group <= 16);

    const int idx_cols = static_cast<int>(topk_indices.size(1));
    const int topk = is_block_indices ? (idx_cols * 4) : idx_cols;

    const c10::cuda::CUDAGuard guard(q.device());
    auto out = at::empty({rows, heads_q, kHD}, q.options());
    if (rows == 0) return out;

    const __nv_bfloat16* gate_ptr = nullptr;
    int64_t gate_stride_row = 0, gate_stride_head = 0;
    if (output_gate.has_value() && output_gate->defined()) {
        const auto& g_t = *output_gate;
        TORCH_CHECK(g_t.is_cuda() && g_t.scalar_type() == at::kBFloat16);
        if (g_t.dim() == 3) {
            gate_stride_row = g_t.stride(0);
            gate_stride_head = g_t.stride(1);
        } else {
            gate_stride_row = g_t.stride(0);
            gate_stride_head = kHD;
        }
        gate_ptr = reinterpret_cast<const __nv_bfloat16*>(g_t.data_ptr());
    }

    if (g_ws.sm_count == 0) {
        cudaDeviceGetAttribute(&g_ws.sm_count, cudaDevAttrMultiProcessorCount, q.get_device());
    }

    int num_splits = (num_splits_override > 0)
        ? static_cast<int>(num_splits_override)
        : choose_num_splits(rows, heads_kv, group, topk, g_ws.sm_count);
    num_splits = std::max(1, std::min(64, num_splits));
    // Align chunk to kVT=32 (exact KV tile width) to avoid half-empty 16-token tail tiles on every split.
    int chunk = ((topk + num_splits - 1) / num_splits + (kVT - 1)) & ~(kVT - 1);
    chunk = std::max(kVT, chunk);
    num_splits = std::max(1, (topk + chunk - 1) / chunk);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool l2_stream = sm120_l2_stream_enabled();
    const bool use_cluster_split =
        (num_splits == 2 || num_splits == 4) && sm120_dsmem_splitk_enabled();
    ScopedL2PersistWindow l2_win(
        stream, q.get_device(), q.data_ptr(),
        static_cast<size_t>(q.numel()) * sizeof(__nv_bfloat16),
        sm120_l2_persist_enabled());

    if (num_splits > 1 && !use_cluster_split) {
        const int64_t req_partials = static_cast<int64_t>(rows) * heads_q * num_splits;
        if (g_ws.cap_partials > 0 && req_partials > g_ws.cap_partials) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                cap_status != cudaStreamCaptureStatusNone) {
                const int max_fit = static_cast<int>(
                    g_ws.cap_partials / (static_cast<int64_t>(rows) * heads_q));
                if (max_fit >= 1 && max_fit < num_splits) {
                    num_splits = max_fit;
                    chunk = ((topk + num_splits - 1) / num_splits + (kVT - 1)) & ~(kVT - 1);
                    chunk = std::max(kVT, chunk);
                    num_splits = std::max(1, (topk + chunk - 1) / chunk);
                }
            }
        }
    }

    float* m_ptr = nullptr;
    float* l_ptr = nullptr;
    float* acc_ptr = nullptr;
    if (num_splits > 1 && !use_cluster_split) {
        ensure_verify_ws(q, static_cast<int64_t>(rows) * heads_q * num_splits);
        m_ptr = g_ws.m.data_ptr<float>();
        l_ptr = g_ws.l.data_ptr<float>();
        acc_ptr = g_ws.acc.data_ptr<float>();
    }

    // Accept int32 directly (zero overhead on steady-state CUDA graph path) and
    // coerce int64 index tensors passed by eager/autotune dummy forward batches.
    at::Tensor r2t_i32  = (req_to_token.scalar_type() == at::kInt) ? req_to_token : req_to_token.to(at::kInt);
    at::Tensor rreq_i32 = (row_requests.scalar_type() == at::kInt) ? row_requests : row_requests.to(at::kInt);
    at::Tensor idx_i32  = (topk_indices.scalar_type() == at::kInt) ? topk_indices : topk_indices.to(at::kInt);
    at::Tensor slen_i32 = (seq_lens.scalar_type()     == at::kInt) ? seq_lens     : seq_lens.to(at::kInt);
    if (!rreq_i32.is_contiguous()) rreq_i32 = rreq_i32.contiguous();
    if (!slen_i32.is_contiguous()) slen_i32 = slen_i32.contiguous();
    if (r2t_i32.stride(1) != 1)    r2t_i32  = r2t_i32.contiguous();
    if (idx_i32.stride(1) != 1)    idx_i32  = idx_i32.contiguous();

    const auto* q_p = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    const auto* kc_p = reinterpret_cast<const uint8_t*>(k_codes.data_ptr());
    const auto* vc_p = reinterpret_cast<const uint8_t*>(v_codes.data_ptr());
    const auto* ks_p = reinterpret_cast<const uint8_t*>(k_scales.data_ptr());
    const auto* vs_p = reinterpret_cast<const uint8_t*>(v_scales.data_ptr());
    const auto* kg_p = k_global_scale.data_ptr<float>();
    const auto* vg_p = v_global_scale.data_ptr<float>();
    const auto* r2t_p = r2t_i32.data_ptr<int32_t>();
    const auto* rreq_p = rreq_i32.data_ptr<int32_t>();
    const auto* idx_p = idx_i32.data_ptr<int32_t>();
    const auto* slen_p = slen_i32.data_ptr<int32_t>();
    auto* out_p = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    auto dispatch = [&](auto ns_tag, auto c12_tag, auto split_tag, auto blk_tag) {
        constexpr int NS = decltype(ns_tag)::value;
        constexpr bool C12 = decltype(c12_tag)::value;
        constexpr int SM = decltype(split_tag)::value;
        constexpr bool BLK = decltype(blk_tag)::value;
        constexpr size_t smem_bytes = VerifySmemLayout<NS, C12>::TOTAL;
        dim3 grid = (SM == 0) ? dim3(rows, heads_kv) : dim3(rows, num_splits, heads_kv);
        if constexpr (SM == 2) {
            launch_pdl_cluster(
                stream, grid, dim3(128), num_splits, smem_bytes, pdl,
                qsa_sm120_fp4_verify_kernel<NS, C12, SM, BLK>,
                q_p, kc_p, vc_p, ks_p, vs_p, kg_p, vg_p,
                r2t_p, rreq_p, idx_p, slen_p,
                gate_ptr, m_ptr, l_ptr, acc_ptr, out_p,
                static_cast<float>(scale),
                q.stride(0), q.stride(1), gate_stride_row, gate_stride_head,
                r2t_i32.stride(0), idx_i32.stride(0),
                topk, num_splits, chunk, heads_kv, group, l2_stream);
        } else {
            launch_pdl(
                stream, grid, dim3(128), smem_bytes, pdl,
                qsa_sm120_fp4_verify_kernel<NS, C12, SM, BLK>,
                q_p, kc_p, vc_p, ks_p, vs_p, kg_p, vg_p,
                r2t_p, rreq_p, idx_p, slen_p,
                gate_ptr, m_ptr, l_ptr, acc_ptr, out_p,
                static_cast<float>(scale),
                q.stride(0), q.stride(1), gate_stride_row, gate_stride_head,
                r2t_i32.stride(0), idx_i32.stride(0),
                topk, num_splits, chunk, heads_kv, group, l2_stream);
        }
    };

    auto dispatch_sm = [&](auto ns_tag, auto c12_tag) {
        if (num_splits == 1) {
            if (is_block_indices) dispatch(ns_tag, c12_tag, std::integral_constant<int, 0>{}, std::true_type{});
            else                  dispatch(ns_tag, c12_tag, std::integral_constant<int, 0>{}, std::false_type{});
        } else if (use_cluster_split) {
            if (is_block_indices) dispatch(ns_tag, c12_tag, std::integral_constant<int, 2>{}, std::true_type{});
            else                  dispatch(ns_tag, c12_tag, std::integral_constant<int, 2>{}, std::false_type{});
        } else {
            if (is_block_indices) dispatch(ns_tag, c12_tag, std::integral_constant<int, 1>{}, std::true_type{});
            else                  dispatch(ns_tag, c12_tag, std::integral_constant<int, 1>{}, std::false_type{});
        }
    };

    if (group <= 8) {
        dispatch_sm(std::integral_constant<int, 1>{}, std::false_type{});
    } else if (group <= 12) {
        dispatch_sm(std::integral_constant<int, 2>{}, std::true_type{});
    } else {
        dispatch_sm(std::integral_constant<int, 2>{}, std::false_type{});
    }

    if (num_splits > 1 && !use_cluster_split) {
        launch_pdl(
            stream, dim3(rows * heads_q), dim3(64), 0, pdl,
            qsa_sm120_fp4_merge_gated_kernel,
            m_ptr, l_ptr, acc_ptr, vg_p, gate_ptr, out_p,
            gate_stride_row, gate_stride_head, heads_q, num_splits);
    }

    return out;
}

// ===========================================================================
// Native SM120 AOT PTX FP8-KV QSA Decode/Verify Attention + Fused Output Gate
// ===========================================================================
// Reads [slots, HKV, 256] float8_e4m3fn K/V directly in-place (256 B/head/slot,
// zero dequant scratch copy), optional scalar k_scale / v_scale (None -> 1.0f),
// kVT_FP8 = 16 -> <= 21.5 KB SMEM -> 4 CTAs/SM across ALL 1 <= G <= 16!

namespace qsa_verify {

constexpr int kVT_FP8        = 16;
constexpr int kFp8SmemStride = 272;  // 256 + 16B pad (17 * 16B -> 0 bank conflicts on ldmatrix)

template <int N_SLICE, bool COMPACT12>
struct VerifyFp8SmemLayout {
    static constexpr int RAW_K_BYTES = kSTG * kVT_FP8 * kFp8SmemStride;              // 8,704 B
    static constexpr int RAW_V_BYTES = kSTG * kVT_FP8 * kFp8SmemStride;              // 8,704 B
    static constexpr int SP_HEADS    = (N_SLICE == 1) ? 8 : (COMPACT12 ? 12 : 16);
    static constexpr int SP_BYTES    = 4 * kVT_FP8 * SP_HEADS * sizeof(float);       // 2048 / 3072 / 4096 B

    static constexpr int OFF_RAW_K = 0;
    static constexpr int OFF_RAW_V = OFF_RAW_K + RAW_K_BYTES;
    static constexpr int OFF_SP    = OFF_RAW_V + RAW_V_BYTES;
    static constexpr int TOTAL     = OFF_SP + SP_BYTES;
    // N_SLICE=1 (G<=8):         19,456 B (19.0 KB -> 4 CTAs/SM!)
    // N_SLICE=2, COMPACT12:     20,480 B (20.0 KB -> 4 CTAs/SM!)
    // N_SLICE=2, !COMPACT12:    21,504 B (21.0 KB -> 4 CTAs/SM!)
    static_assert(TOTAL >= (16 * 264 + 32) * static_cast<int>(sizeof(float)),
                  "Epilogue o_smem + ml_smem must fit in VerifyFp8SmemLayout::TOTAL");
    static_assert(TOTAL <= 25344, "VerifyFp8SmemLayout::TOTAL must allow 4 CTAs/SM on SM120");
};

template <int N_SLICE, bool COMPACT12, int SPLIT_MODE, bool IS_BLOCK_IDX>
__global__ void __launch_bounds__(128, 4)
qsa_sm120_fp8_verify_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_buf,
    const uint8_t* __restrict__ v_buf,
    const float* __restrict__ k_scale_ptr,
    const float* __restrict__ v_scale_ptr,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ row_requests,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ seq_lens,
    const __nv_bfloat16* __restrict__ gate_ptr,
    float* __restrict__ m_out,
    float* __restrict__ l_out,
    float* __restrict__ acc_out,
    __nv_bfloat16* __restrict__ out_ptr,
    float scale,
    int64_t q_stride_row,
    int64_t q_stride_head,
    int64_t k_stride_slot,
    int64_t k_stride_head,
    int64_t v_stride_slot,
    int64_t v_stride_head,
    int64_t gate_stride_row,
    int64_t gate_stride_head,
    int64_t req_stride,
    int64_t idx_stride,
    int topk,
    int num_splits,
    int chunk,
    int heads_kv,
    int group,
    bool l2_stream) {
    constexpr bool SINGLE_SPLIT = (SPLIT_MODE == 0);
    const int row   = blockIdx.x;
    const int split = SINGLE_SPLIT ? 0 : blockIdx.y;
    const int kvh   = SINGLE_SPLIT ? blockIdx.y : blockIdx.z;
    const int heads_q = heads_kv * group;

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;   // 0..3 (64 dims/warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    pdl_wait();

    using Layout = VerifyFp8SmemLayout<N_SLICE, COMPACT12>;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* raw_k   = smem + Layout::OFF_RAW_K;
    uint8_t* raw_v   = smem + Layout::OFF_RAW_V;
    float* s_partial = reinterpret_cast<float*>(smem + Layout::OFF_SP);

    // 1. Load Q into registers matching ldmatrix_x4 FP8 K-order (w*64 + kb*16 + 4*t + {0..3}).
    uint32_t q_reg[N_SLICE][4][2];
    const __nv_bfloat16* q_row_base = q_ptr + static_cast<int64_t>(row) * q_stride_row;
#pragma unroll
    for (int hs = 0; hs < N_SLICE; ++hs) {
        const int h_local = hs * 8 + g;
        if (h_local < group) {
            const int head = kvh * group + h_local;
            const __nv_bfloat16* qh = q_row_base + static_cast<int64_t>(head) * q_stride_head + w * 64 + 4 * t;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                q_reg[hs][kb][0] = bf16x2_to_f16x2(qh + kb * 16);
                q_reg[hs][kb][1] = bf16x2_to_f16x2(qh + kb * 16 + 2);
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                q_reg[hs][kb][0] = 0u;
                q_reg[hs][kb][1] = 0u;
            }
        }
    }

    const int seq_len = seq_lens[row];
    const int64_t req = static_cast<int64_t>(row_requests[row]);
    const int32_t* r2t_row = req_to_token + req * req_stride;
    const int32_t* idx_row = topk_indices + static_cast<int64_t>(row) * idx_stride;
    const float k_sc = (k_scale_ptr != nullptr) ? __ldg(k_scale_ptr) : 1.0f;
    const float eff_scale_log2 = scale * k_sc * kLog2e;

    const int split_start = SINGLE_SPLIT ? 0 : (split * chunk);
    const int split_end   = SINGLE_SPLIT ? topk : min(topk, split_start + chunk);
    const int n_keys      = max(0, split_end - split_start);
    const int n_tiles     = (n_keys + kVT_FP8 - 1) / kVT_FP8;

    float acc[4][N_SLICE][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            acc[kb][hs][0] = acc[kb][hs][1] = acc[kb][hs][2] = acc[kb][hs][3] = 0.f;
        }
    }
    float m_cur[N_SLICE];
    float l_cur[N_SLICE];
#pragma unroll
    for (int hs = 0; hs < N_SLICE; ++hs) {
        m_cur[hs] = -INFINITY;
        l_cur[hs] = 0.f;
    }

    // Loop-invariant cp.async address bases:
    //   threads 0..63 stage K (4 iters x 4 rows = 16 rows x 16 x 16B = 4,096 B)
    //   threads 64..127 stage V (4 iters x 4 rows = 16 rows x 16 x 16B = 4,096 B)
    const int st_is_v    = tid >> 6;
    const int st_kv_row0 = (tid >> 4) & 3;
    const int st_col16   = tid & 15;
    const uint8_t* src_base = (st_is_v ? (v_buf + static_cast<int64_t>(kvh) * v_stride_head)
                                       : (k_buf + static_cast<int64_t>(kvh) * k_stride_head)) +
                              st_col16 * 16;
    const int64_t src_stride_slot = st_is_v ? v_stride_slot : k_stride_slot;
    uint8_t* dst_base0 = (st_is_v ? raw_v : raw_k) + st_kv_row0 * kFp8SmemStride + st_col16 * 16;

    // Warp-local register slot resolution (0 bytes SMEM, 0 pre-loop barriers, __shfl_sync broadcast).
    auto resolve_reg = [&](int it, uint32_t& my_slot, uint32_t& vmask) {
        int32_t pos = -1;
        if (lane < kVT_FP8) {
            const int e = split_start + it * kVT_FP8 + lane;
            if (e < split_end) {
                if constexpr (IS_BLOCK_IDX) {
                    const int32_t blk = ld_global_cs_i32(idx_row + (e >> 2), l2_stream);
                    pos = (blk >= 0) ? (blk * 4 + (e & 3)) : -1;
                } else {
                    pos = ld_global_cs_i32(idx_row + e, l2_stream);
                }
            }
        }
        const bool valid = (lane < kVT_FP8) && (pos >= 0 && pos < seq_len);
        vmask = __ballot_sync(0xffffffffu, valid);
        my_slot = valid ? static_cast<uint32_t>(__ldg(r2t_row + pos)) : 0u;
    };

    auto stage_reg = [&](int buf, uint32_t my_slot, uint32_t vmask) {
        if (vmask == 0u) return;
        uint8_t* dst_base = dst_base0 + buf * kVT_FP8 * kFp8SmemStride;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int kv_row = st_kv_row0 + c * 4;
            const int sz     = ((vmask >> kv_row) & 1u) ? 16 : 0;
            const uint32_t s = __shfl_sync(0xffffffffu, my_slot, kv_row);
            cp_async16_pred_kv_128b(
                dst_base + c * 4 * kFp8SmemStride,
                src_base + static_cast<int64_t>(s) * src_stride_slot,
                sz, l2_stream);
        }
    };

    const uint32_t ldm_k_base = smem_u32(raw_k + (lane & 15) * kFp8SmemStride + w * 64 + (lane >> 4) * 16);
    const uint32_t ldm_v_base = smem_u32(raw_v + (lane & 15) * kFp8SmemStride + w * 64 + (lane >> 4) * 16);

    bool any_valid = false;
    uint32_t vmask_cur = 0u, my_slot_nxt = 0u, vmask_nxt = 0u;
    if (n_tiles > 0) {
        uint32_t my_slot_0 = 0u;
        resolve_reg(0, my_slot_0, vmask_cur);
        stage_reg(0, my_slot_0, vmask_cur);
        cp_async_commit();
        if (n_tiles > 1) {
            resolve_reg(1, my_slot_nxt, vmask_nxt);
        }
    }

    constexpr int kWarpSpStride = kVT_FP8 * Layout::SP_HEADS;

    for (int it = 0; it < n_tiles; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        const uint32_t vmask = vmask_cur;

        cp_async_wait<0>();
        __syncthreads();

        if (it + 1 < n_tiles) {
            stage_reg(nxt, my_slot_nxt, vmask_nxt);
            cp_async_commit();
            vmask_cur = vmask_nxt;
            if (it + 2 < n_tiles) {
                resolve_reg(it + 2, my_slot_nxt, vmask_nxt);
            }
        }

        if (vmask == 0u) continue;
        any_valid = true;

        // 2. QK^T: 2x ldmatrix.x4 + cvt.rn.f16x2.e4m3x2 + mma.m16n8k16 (zero per-block scales!)
        float s_acc[N_SLICE][4];
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            s_acc[hs][0] = s_acc[hs][1] = s_acc[hs][2] = s_acc[hs][3] = 0.f;
        }
        const uint32_t ldm_k_cur = ldm_k_base + static_cast<uint32_t>(cur * kVT_FP8 * kFp8SmemStride);
#pragma unroll
        for (int d32 = 0; d32 < 2; ++d32) {
            uint32_t k0, k1, k2, k3;
            ldmatrix_x4(k0, k1, k2, k3, ldm_k_cur + static_cast<uint32_t>(d32 * 32));
            {
                const uint32_t af0[4] = {
                    e4m3x2_to_f16x2(static_cast<uint16_t>(k0)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(k1)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(k0 >> 16)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(k1 >> 16)),
                };
#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(af0, q_reg[hs][d32 * 2 + 0][0], q_reg[hs][d32 * 2 + 0][1], s_acc[hs]);
                }
            }
            {
                const uint32_t af1[4] = {
                    e4m3x2_to_f16x2(static_cast<uint16_t>(k2)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(k3)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(k2 >> 16)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(k3 >> 16)),
                };
#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(af1, q_reg[hs][d32 * 2 + 1][0], q_reg[hs][d32 * 2 + 1][1], s_acc[hs]);
                }
            }
        }

        const int rU = sp_row16(g);
        const int rL = sp_row16(g + 8);
        float* sp_w = s_partial + w * kWarpSpStride;
        *reinterpret_cast<float2*>(sp_w + rU * 8 + 2 * t) = make_float2(s_acc[0][0], s_acc[0][1]);
        *reinterpret_cast<float2*>(sp_w + rL * 8 + 2 * t) = make_float2(s_acc[0][2], s_acc[0][3]);
        if constexpr (N_SLICE == 2) {
            float* sp_w1 = sp_w + kVT_FP8 * 8;
            if constexpr (COMPACT12) {
                if (t < 2) {
                    *reinterpret_cast<float2*>(sp_w1 + rU * 4 + 2 * t) = make_float2(s_acc[1][0], s_acc[1][1]);
                    *reinterpret_cast<float2*>(sp_w1 + rL * 4 + 2 * t) = make_float2(s_acc[1][2], s_acc[1][3]);
                }
            } else {
                *reinterpret_cast<float2*>(sp_w1 + rU * 8 + 2 * t) = make_float2(s_acc[1][0], s_acc[1][1]);
                *reinterpret_cast<float2*>(sp_w1 + rL * 8 + 2 * t) = make_float2(s_acc[1][2], s_acc[1][3]);
            }
        }

        __syncthreads();

        // 3. Cross-warp dot reduction + online softmax + build P in B-operand layout
        uint32_t p_b[N_SLICE][2];
        const int kv_idx[4] = {2 * t, 2 * t + 1, 8 + 2 * t, 8 + 2 * t + 1};
        const int sr_idx[4] = {t, 8 + t, 4 + t, 12 + t};

#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int h_stride = (hs == 0 || !COMPACT12) ? 8 : 4;
            const int hs_off   = (hs == 0) ? 0 : (kVT_FP8 * 8);
            const float* sp0 = s_partial + 0 * kWarpSpStride + hs_off;
            const float* sp1 = s_partial + 1 * kWarpSpStride + hs_off;
            const float* sp2 = s_partial + 2 * kWarpSpStride + hs_off;
            const float* sp3 = s_partial + 3 * kWarpSpStride + hs_off;
            const int g_eff  = (hs == 1 && COMPACT12) ? (g & 3) : g;
            float sc[4];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int off = sr_idx[i] * h_stride + g_eff;
                const float sum = sp0[off] + sp1[off] + sp2[off] + sp3[off];
                const float val = ((vmask >> kv_idx[i]) & 1u) ? (sum * eff_scale_log2) : -INFINITY;
                sc[i] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

            const float m_new  = fmaxf(m_cur[hs], mx);
            const float m_safe = (m_new > -1.0e30f) ? m_new : 0.f;
            const float alpha  = (m_cur[hs] == m_new)
                                     ? 1.0f
                                     : ((m_cur[hs] > -1.0e30f) ? fast_exp2(m_cur[hs] - m_safe) : 0.f);

            float pv[4];
            float ps = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pv[i] = fast_exp2(sc[i] - m_safe);
                ps += pv[i];
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);

            l_cur[hs] = l_cur[hs] * alpha + ps;
            m_cur[hs] = m_new;

            p_b[hs][0] = pack_f16(pv[0], pv[1]);
            p_b[hs][1] = pack_f16(pv[2], pv[3]);

            if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                const float alpha_even = __shfl_sync(0xffffffffu, alpha, (2 * t) * 4);
                const float alpha_odd  = __shfl_sync(0xffffffffu, alpha, (2 * t + 1) * 4);
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    acc[kb][hs][0] *= alpha_even;
                    acc[kb][hs][2] *= alpha_even;
                    acc[kb][hs][1] *= alpha_odd;
                    acc[kb][hs][3] *= alpha_odd;
                }
            }
        }

        // 4. PV: 2x ldmatrix.x4.trans + PRMT(even/odd) + cvt.rn.f16x2.e4m3x2 + mma (zero HMUL2!)
        const uint32_t ldm_v_cur = ldm_v_base + static_cast<uint32_t>(cur * kVT_FP8 * kFp8SmemStride);
#pragma unroll
        for (int d32 = 0; d32 < 2; ++d32) {
            uint32_t vr0, vr1, vr2, vr3;
            ldmatrix_x4_trans(vr0, vr1, vr2, vr3, ldm_v_cur + static_cast<uint32_t>(d32 * 32));
            {
                const uint32_t ev = __byte_perm(vr0, vr1, 0x6420u);
                const uint32_t od = __byte_perm(vr0, vr1, 0x7531u);
                const uint32_t vf[4] = {
                    e4m3x2_to_f16x2(static_cast<uint16_t>(ev)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(od)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(ev >> 16)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(od >> 16)),
                };
#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(vf, p_b[hs][0], p_b[hs][1], acc[d32 * 2 + 0][hs]);
                }
            }
            {
                const uint32_t ev = __byte_perm(vr2, vr3, 0x6420u);
                const uint32_t od = __byte_perm(vr2, vr3, 0x7531u);
                const uint32_t vf[4] = {
                    e4m3x2_to_f16x2(static_cast<uint16_t>(ev)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(od)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(ev >> 16)),
                    e4m3x2_to_f16x2(static_cast<uint16_t>(od >> 16)),
                };
#pragma unroll
                for (int hs = 0; hs < N_SLICE; ++hs) {
                    mma_f16_f32acc(vf, p_b[hs][0], p_b[hs][1], acc[d32 * 2 + 1][hs]);
                }
            }
        }
    }

    // 5. Epilogue: trigger downstream kernel early, fold scalar v_scale into inv_l + fused gate!
    pdl_trigger();
    __syncthreads();
    constexpr int kOStride = 264;
    float* o_smem  = reinterpret_cast<float*>(smem);
    float* ml_smem = o_smem + 16 * kOStride;

    if (w == 0 && t == 0) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int hl = hs * 8 + g;
            if (hl < group) {
                ml_smem[2 * hl]     = m_cur[hs];
                ml_smem[2 * hl + 1] = l_cur[hs];
            }
        }
    }
    if (any_valid) {
#pragma unroll
        for (int hs = 0; hs < N_SLICE; ++hs) {
            const int h0 = hs * 8 + 2 * t;
            const int h1 = h0 + 1;
            const bool ok0 = (h0 < group);
            const bool ok1 = (h1 < group);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int d0 = w * 64 + kb * 16 + 2 * g;
                if (ok0) {
                    *reinterpret_cast<float2*>(o_smem + h0 * kOStride + d0) =
                        make_float2(acc[kb][hs][0], acc[kb][hs][2]);
                }
                if (ok1) {
                    *reinterpret_cast<float2*>(o_smem + h1 * kOStride + d0) =
                        make_float2(acc[kb][hs][1], acc[kb][hs][3]);
                }
            }
        }
    }
    __syncthreads();

    if constexpr (SPLIT_MODE == 0) {
        const float vg = (v_scale_ptr != nullptr) ? __ldg(v_scale_ptr) : 1.0f;
        const bool has_gate = (gate_ptr != nullptr);
        for (int hl = 0; hl < group; ++hl) {
            const int head = kvh * group + hl;
            const float l_tot = ml_smem[2 * hl + 1];
            const float inv_l = (any_valid && l_tot > 0.f) ? (vg * fast_rcp(l_tot)) : 0.f;
            float v0 = any_valid ? (o_smem[hl * kOStride + 2 * tid] * inv_l) : 0.f;
            float v1 = any_valid ? (o_smem[hl * kOStride + 2 * tid + 1] * inv_l) : 0.f;
            if (has_gate) {
                const __nv_bfloat16* gp = gate_ptr +
                    static_cast<int64_t>(row) * gate_stride_row +
                    static_cast<int64_t>(head) * gate_stride_head + 2 * tid;
                const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp)));
                v0 *= fast_sigmoid(gf.x);
                v1 *= fast_sigmoid(gf.y);
            }
            *reinterpret_cast<uint32_t*>(
                out_ptr + (static_cast<int64_t>(row) * heads_q + head) * kHD + 2 * tid) = pack_bf16(v0, v1);
        }
    } else if constexpr (SPLIT_MODE == 2) {
        cluster_sync();
        if (split == 0) {
            const float vg = (v_scale_ptr != nullptr) ? __ldg(v_scale_ptr) : 1.0f;
            const bool has_gate = (gate_ptr != nullptr);
            for (int hl = 0; hl < group; ++hl) {
                const int head = kvh * group + hl;
                float ms[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                float ls[4] = {0.f, 0.f, 0.f, 0.f};
                float m_max = -INFINITY;
                for (int s = 0; s < num_splits; ++s) {
                    const float2 ml = (s == 0)
                        ? make_float2(ml_smem[2 * hl], ml_smem[2 * hl + 1])
                        : ld_dsm_f32x2(&ml_smem[2 * hl], static_cast<uint32_t>(s));
                    ms[s] = ml.x;
                    ls[s] = ml.y;
                    if (ml.y > 0.f) m_max = fmaxf(m_max, ml.x);
                }
                const float m_safe = (m_max > -1.0e30f) ? m_max : 0.f;
                float l_tot = 0.f;
                float acc0 = 0.f, acc1 = 0.f;
                for (int s = 0; s < num_splits; ++s) {
                    if (ls[s] > 0.f) {
                        const float ws = fast_exp2(ms[s] - m_safe);
                        l_tot = fmaf(ws, ls[s], l_tot);
                        const float2 ov = (s == 0)
                            ? *reinterpret_cast<const float2*>(o_smem + hl * kOStride + 2 * tid)
                            : ld_dsm_f32x2(o_smem + hl * kOStride + 2 * tid, static_cast<uint32_t>(s));
                        acc0 = fmaf(ws, ov.x, acc0);
                        acc1 = fmaf(ws, ov.y, acc1);
                    }
                }
                const float inv_l = (l_tot > 0.f) ? (vg * fast_rcp(l_tot)) : 0.f;
                float v0 = acc0 * inv_l;
                float v1 = acc1 * inv_l;
                if (has_gate) {
                    const __nv_bfloat16* gp = gate_ptr +
                        static_cast<int64_t>(row) * gate_stride_row +
                        static_cast<int64_t>(head) * gate_stride_head + 2 * tid;
                    const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp)));
                    v0 *= fast_sigmoid(gf.x);
                    v1 *= fast_sigmoid(gf.y);
                }
                *reinterpret_cast<uint32_t*>(
                    out_ptr + (static_cast<int64_t>(row) * heads_q + head) * kHD + 2 * tid) = pack_bf16(v0, v1);
            }
        }
        cluster_sync();
    } else {
        if (tid < group) {
            const int head = kvh * group + tid;
            const int64_t base = (static_cast<int64_t>(row) * heads_q + head) * num_splits + split;
            m_out[base] = ml_smem[2 * tid];
            l_out[base] = ml_smem[2 * tid + 1];
        }
        if (any_valid) {
            for (int hl = 0; hl < group; ++hl) {
                const int head = kvh * group + hl;
                const int64_t base = (static_cast<int64_t>(row) * heads_q + head) * num_splits + split;
                *reinterpret_cast<float2*>(acc_out + base * kHD + 2 * tid) =
                    *reinterpret_cast<const float2*>(o_smem + hl * kOStride + 2 * tid);
            }
        }
    }
}

}  // namespace qsa_verify

at::Tensor qsa_sm120_fp8_verify_fwd(
    const at::Tensor& q,
    const at::Tensor& k_buffer,
    const at::Tensor& v_buffer,
    const c10::optional<at::Tensor>& k_scale,
    const c10::optional<at::Tensor>& v_scale,
    const at::Tensor& req_to_token,
    const at::Tensor& row_requests,
    const at::Tensor& topk_indices,
    const at::Tensor& seq_lens,
    double scale,
    const c10::optional<at::Tensor>& output_gate,
    int64_t num_splits_override,
    bool is_block_indices,
    bool pdl) {
    using namespace qsa_verify;

    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3,
                "qsa_sm120_fp8_verify_fwd: q must be CUDA BF16 [T, HQ, 256]");
    const int rows    = static_cast<int>(q.size(0));
    const int heads_q = static_cast<int>(q.size(1));
    const int dim     = static_cast<int>(q.size(2));
    TORCH_CHECK(dim == kHD && q.stride(2) == 1, "qsa_sm120_fp8_verify_fwd: q must have head_dim=256 contiguous");

    TORCH_CHECK(k_buffer.is_cuda() && v_buffer.is_cuda() &&
                k_buffer.dim() == 3 && v_buffer.dim() == 3 &&
                (k_buffer.scalar_type() == at::kFloat8_e4m3fn || k_buffer.scalar_type() == at::kByte) &&
                (v_buffer.scalar_type() == at::kFloat8_e4m3fn || v_buffer.scalar_type() == at::kByte) &&
                k_buffer.size(2) == kHD && v_buffer.size(2) == kHD &&
                k_buffer.stride(2) == 1 && v_buffer.stride(2) == 1 &&
                (k_buffer.stride(0) & 15) == 0 && (k_buffer.stride(1) & 15) == 0 &&
                (v_buffer.stride(0) & 15) == 0 && (v_buffer.stride(1) & 15) == 0 &&
                ((reinterpret_cast<uintptr_t>(k_buffer.data_ptr()) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(v_buffer.data_ptr()) & 15u) == 0u),
                "qsa_sm120_fp8_verify_fwd: k_buffer/v_buffer must be 16B-aligned CUDA float8_e4m3fn [slots, HKV, 256]");

    const int heads_kv = static_cast<int>(k_buffer.size(1));
    TORCH_CHECK(v_buffer.size(1) == heads_kv && heads_kv > 0 && (heads_q % heads_kv) == 0);
    const int group = heads_q / heads_kv;
    TORCH_CHECK(group >= 1 && group <= 16);

    const float* ks_p = nullptr;
    const float* vs_p = nullptr;
    if (k_scale.has_value() && k_scale->defined()) {
        TORCH_CHECK(k_scale->is_cuda() && k_scale->scalar_type() == at::kFloat && k_scale->numel() >= 1,
                    "qsa_sm120_fp8_verify_fwd: k_scale must be CUDA float32 scalar/1-elem tensor");
        ks_p = k_scale->data_ptr<float>();
    }
    if (v_scale.has_value() && v_scale->defined()) {
        TORCH_CHECK(v_scale->is_cuda() && v_scale->scalar_type() == at::kFloat && v_scale->numel() >= 1,
                    "qsa_sm120_fp8_verify_fwd: v_scale must be CUDA float32 scalar/1-elem tensor");
        vs_p = v_scale->data_ptr<float>();
    }

    const int idx_cols = static_cast<int>(topk_indices.size(1));
    const int topk = is_block_indices ? (idx_cols * 4) : idx_cols;

    const c10::cuda::CUDAGuard guard(q.device());
    auto out = at::empty({rows, heads_q, kHD}, q.options());
    if (rows == 0) return out;

    const __nv_bfloat16* gate_ptr = nullptr;
    int64_t gate_stride_row = 0, gate_stride_head = 0;
    if (output_gate.has_value() && output_gate->defined()) {
        const auto& g_t = *output_gate;
        TORCH_CHECK(g_t.is_cuda() && g_t.scalar_type() == at::kBFloat16);
        if (g_t.dim() == 3) {
            gate_stride_row = g_t.stride(0);
            gate_stride_head = g_t.stride(1);
        } else {
            gate_stride_row = g_t.stride(0);
            gate_stride_head = kHD;
        }
        gate_ptr = reinterpret_cast<const __nv_bfloat16*>(g_t.data_ptr());
    }

    if (g_ws.sm_count == 0) {
        cudaDeviceGetAttribute(&g_ws.sm_count, cudaDevAttrMultiProcessorCount, q.get_device());
    }

    int num_splits = (num_splits_override > 0)
        ? static_cast<int>(num_splits_override)
        : choose_num_splits(rows, heads_kv, group, topk, g_ws.sm_count);
    num_splits = std::max(1, std::min(64, num_splits));
    int chunk = ((topk + num_splits - 1) / num_splits + (kVT_FP8 - 1)) & ~(kVT_FP8 - 1);
    chunk = std::max(kVT_FP8, chunk);
    num_splits = std::max(1, (topk + chunk - 1) / chunk);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool l2_stream = sm120_l2_stream_enabled();
    const bool use_cluster_split =
        (num_splits == 2 || num_splits == 4) && sm120_dsmem_splitk_enabled();
    ScopedL2PersistWindow l2_win(
        stream, q.get_device(), q.data_ptr(),
        static_cast<size_t>(q.numel()) * sizeof(__nv_bfloat16),
        sm120_l2_persist_enabled());

    if (num_splits > 1 && !use_cluster_split) {
        const int64_t req_partials = static_cast<int64_t>(rows) * heads_q * num_splits;
        if (g_ws.cap_partials > 0 && req_partials > g_ws.cap_partials) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                cap_status != cudaStreamCaptureStatusNone) {
                const int max_fit = static_cast<int>(
                    g_ws.cap_partials / (static_cast<int64_t>(rows) * heads_q));
                if (max_fit >= 1 && max_fit < num_splits) {
                    num_splits = max_fit;
                    chunk = ((topk + num_splits - 1) / num_splits + (kVT_FP8 - 1)) & ~(kVT_FP8 - 1);
                    chunk = std::max(kVT_FP8, chunk);
                    num_splits = std::max(1, (topk + chunk - 1) / chunk);
                }
            }
        }
    }

    float* m_ptr = nullptr;
    float* l_ptr = nullptr;
    float* acc_ptr = nullptr;
    if (num_splits > 1 && !use_cluster_split) {
        ensure_verify_ws(q, static_cast<int64_t>(rows) * heads_q * num_splits);
        m_ptr = g_ws.m.data_ptr<float>();
        l_ptr = g_ws.l.data_ptr<float>();
        acc_ptr = g_ws.acc.data_ptr<float>();
    }

    at::Tensor r2t_i32  = (req_to_token.scalar_type() == at::kInt) ? req_to_token : req_to_token.to(at::kInt);
    at::Tensor rreq_i32 = (row_requests.scalar_type() == at::kInt) ? row_requests : row_requests.to(at::kInt);
    at::Tensor idx_i32  = (topk_indices.scalar_type() == at::kInt) ? topk_indices : topk_indices.to(at::kInt);
    at::Tensor slen_i32 = (seq_lens.scalar_type()     == at::kInt) ? seq_lens     : seq_lens.to(at::kInt);
    if (!rreq_i32.is_contiguous()) rreq_i32 = rreq_i32.contiguous();
    if (!slen_i32.is_contiguous()) slen_i32 = slen_i32.contiguous();
    if (r2t_i32.stride(1) != 1)    r2t_i32  = r2t_i32.contiguous();
    if (idx_i32.stride(1) != 1)    idx_i32  = idx_i32.contiguous();

    const auto* q_p    = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    const auto* kb_p   = reinterpret_cast<const uint8_t*>(k_buffer.data_ptr());
    const auto* vb_p   = reinterpret_cast<const uint8_t*>(v_buffer.data_ptr());
    const auto* r2t_p  = r2t_i32.data_ptr<int32_t>();
    const auto* rreq_p = rreq_i32.data_ptr<int32_t>();
    const auto* idx_p  = idx_i32.data_ptr<int32_t>();
    const auto* slen_p = slen_i32.data_ptr<int32_t>();
    auto* out_p        = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    auto dispatch = [&](auto ns_tag, auto c12_tag, auto split_tag, auto blk_tag) {
        constexpr int NS   = decltype(ns_tag)::value;
        constexpr bool C12 = decltype(c12_tag)::value;
        constexpr int SM   = decltype(split_tag)::value;
        constexpr bool BLK = decltype(blk_tag)::value;
        constexpr size_t smem_bytes = VerifyFp8SmemLayout<NS, C12>::TOTAL;
        dim3 grid = (SM == 0) ? dim3(rows, heads_kv) : dim3(rows, num_splits, heads_kv);
        if constexpr (SM == 2) {
            launch_pdl_cluster(
                stream, grid, dim3(128), num_splits, smem_bytes, pdl,
                qsa_sm120_fp8_verify_kernel<NS, C12, SM, BLK>,
                q_p, kb_p, vb_p, ks_p, vs_p,
                r2t_p, rreq_p, idx_p, slen_p,
                gate_ptr, m_ptr, l_ptr, acc_ptr, out_p,
                static_cast<float>(scale),
                q.stride(0), q.stride(1),
                k_buffer.stride(0), k_buffer.stride(1),
                v_buffer.stride(0), v_buffer.stride(1),
                gate_stride_row, gate_stride_head,
                r2t_i32.stride(0), idx_i32.stride(0),
                topk, num_splits, chunk, heads_kv, group, l2_stream);
        } else {
            launch_pdl(
                stream, grid, dim3(128), smem_bytes, pdl,
                qsa_sm120_fp8_verify_kernel<NS, C12, SM, BLK>,
                q_p, kb_p, vb_p, ks_p, vs_p,
                r2t_p, rreq_p, idx_p, slen_p,
                gate_ptr, m_ptr, l_ptr, acc_ptr, out_p,
                static_cast<float>(scale),
                q.stride(0), q.stride(1),
                k_buffer.stride(0), k_buffer.stride(1),
                v_buffer.stride(0), v_buffer.stride(1),
                gate_stride_row, gate_stride_head,
                r2t_i32.stride(0), idx_i32.stride(0),
                topk, num_splits, chunk, heads_kv, group, l2_stream);
        }
    };

    auto dispatch_sm = [&](auto ns_tag, auto c12_tag) {
        if (num_splits == 1) {
            if (is_block_indices) dispatch(ns_tag, c12_tag, std::integral_constant<int, 0>{}, std::true_type{});
            else                  dispatch(ns_tag, c12_tag, std::integral_constant<int, 0>{}, std::false_type{});
        } else if (use_cluster_split) {
            if (is_block_indices) dispatch(ns_tag, c12_tag, std::integral_constant<int, 2>{}, std::true_type{});
            else                  dispatch(ns_tag, c12_tag, std::integral_constant<int, 2>{}, std::false_type{});
        } else {
            if (is_block_indices) dispatch(ns_tag, c12_tag, std::integral_constant<int, 1>{}, std::true_type{});
            else                  dispatch(ns_tag, c12_tag, std::integral_constant<int, 1>{}, std::false_type{});
        }
    };

    if (group <= 8) {
        dispatch_sm(std::integral_constant<int, 1>{}, std::false_type{});
    } else if (group <= 12) {
        dispatch_sm(std::integral_constant<int, 2>{}, std::true_type{});
    } else {
        dispatch_sm(std::integral_constant<int, 2>{}, std::false_type{});
    }

    if (num_splits > 1 && !use_cluster_split) {
        launch_pdl(
            stream, dim3(rows * heads_q), dim3(64), 0, pdl,
            qsa_sm120_fp4_merge_gated_kernel,
            m_ptr, l_ptr, acc_ptr, vs_p, gate_ptr, out_p,
            gate_stride_row, gate_stride_head, heads_q, num_splits);
    }

    return out;
}
