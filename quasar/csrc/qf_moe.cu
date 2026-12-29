// Modified for qfuse D2 (2026-12-01): templated MAXT in {4, 8, 16} + 2-stage pipelined GEMM2
// and 16B vectorized s_last epilogue (Cycle 4 / dev-v056, gated by QUASAR_MOE_DP4A_V56=1).
// Original: SSHdotCodes/qwen-3.8-flash-next-pro6000 serve/qwenfast/qf_moe.cu @ b19f075 (Apache-2.0).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdlib>

namespace {

static inline bool dp4a_v56_enabled() {
    const char * env = std::getenv("QUASAR_MOE_DP4A_V56");
    if (!env || env[0] == '\0') return true;
    if (env[0] == '0' && env[1] == '\0') return false;
    if (env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') return false;
    if ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F')) return false;
    return true;
}

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 load_w32(void const* ptr) {
    u32x8 r;
#if CUDA_VERSION >= 12090
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
#else
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
                 "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%4, %5, %6, %7}, [%8+16];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
#endif
    return r;
}

__device__ __forceinline__ u32x8 load_x32(void const* ptr) {
    u32x8 r;
#if CUDA_VERSION >= 12090
    asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
#else
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%8];\n\t"
                 "ld.global.nc.v4.u32 {%4, %5, %6, %7}, [%8+16];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
#endif
    return r;
}

constexpr int MAX_H = 2560, MAX_I = 640, MAX_TOPK = 10;
constexpr int MAXT_CAP = 16;
constexpr int G1_THREADS = 128;
constexpr int G2_THREADS = 256, G2_ROWS = 128, MAX_G2_TILES = MAX_H / G2_ROWS;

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

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint8_t to_e4m3(float v, float & back) {
    const __nv_fp8_e4m3 t = __nv_fp8_e4m3(v);
    back = static_cast<float>(t);
    return t.__x;
}

__device__ __forceinline__ float e4m3_to_float(uint32_t code) {
    __nv_fp8_e4m3 t;
    t.__x = (uint8_t) code;
    return static_cast<float>(t);
}

__device__ __forceinline__ uint2 quant16(const float (&v)[16], float gs, float & sf_val) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float sf;
    const uint8_t code = to_e4m3(gs * (amax * rcp_approx(6.0f)), sf);
    (void) code;
    const float out_scale = amax != 0.f ? rcp_approx(sf * rcp_approx(gs)) : 0.f;
    sf_val = sf;
    uint32_t w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t packed = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float a = v[h * 8 + 2 * p] * out_scale, b = v[h * 8 + 2 * p + 1] * out_scale;
            uint16_t r;
            asm("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u16.u8 %0, t;\n}" : "=h"(r) : "f"(a), "f"(b));
            packed |= (uint32_t) (r & 0xFF) << (8 * p);
        }
        w[h] = packed;
    }
    return make_uint2(w[0], w[1]);
}

__device__ __forceinline__ int2 fp4x8_to_i8(uint32_t q) {
    constexpr uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t s = q >> (16 * i);
        const uint32_t lo = __byte_perm(t0, t1, s);
        const uint32_t hi = __byte_perm(t2, t3, s);
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ size_t sf_quad_offset(int row, int quad, int kq) {
    return ((size_t) (row >> 7) * kq + quad) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4;
}

__device__ __forceinline__ void quant_x_block(const __nv_bfloat16 * __restrict__ src, float gs, int2 * dst8, float & sf) {
    const u32x8 u = load_x32(src);
    float v[16];
    const __nv_bfloat162 * h = reinterpret_cast<const __nv_bfloat162 *>(u.v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 a = __bfloat1622float2(h[i]);
        v[2 * i] = a.x; v[2 * i + 1] = a.y;
    }
    const uint2 q = quant16(v, gs, sf);
    dst8[0] = fp4x8_to_i8(q.x);
    dst8[1] = fp4x8_to_i8(q.y);
}

template <int MAXT, int H, int I, int TOPK, bool kV56>
__global__ void __launch_bounds__(G1_THREADS) moe_gemm1_kernel(
        const __nv_bfloat16 * __restrict__ x, int T, const int * __restrict__ ids,
        const uint8_t * __restrict__ w13, const uint8_t * __restrict__ w13_sf, const float * __restrict__ g1_alpha,
        const float * __restrict__ a1_gs_p, const float * __restrict__ a2_gs_p, int n_experts, int a1_stride, int a2_stride,
        uint32_t * __restrict__ hq, float * __restrict__ hsf,
        const __nv_bfloat16 * __restrict__ shared_gate_w, float * __restrict__ shared_gate_out) {
    constexpr int HB = H / 16, IB = I / 16;
    constexpr int HQ = HB / 4, Q_ITERS = HQ / 4;
    constexpr int W13_ROWS = 2 * I;
    constexpr int MAXSLOT = MAXT * TOPK;
    extern __shared__ int2 s_x[];
    __shared__ int s_ids[MAXSLOT];
    __shared__ unsigned s_mask;
    __shared__ float s_dot[32][MAXT];
    __shared__ float s_act[MAXT][16];
    __shared__ float s_gdot[4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = T * TOPK, pos = blockIdx.x / (I / 16), jt = blockIdx.x % (I / 16);
    // Pre-wait router-independent work: x is produced by HC boundary BEFORE router,
    // shared_gate_w is static, and shared_gate_out is read only by moe_gemm2_kernel.
    if (tid == 0) s_mask = 0;
    if (shared_gate_w != nullptr && blockIdx.x < (unsigned) T) {
        const int gt = (int) blockIdx.x;
        float gdot = 0.f;
        if constexpr (kV56 && (H % 16 == 0)) {
            for (int col = tid * 16; col < H; col += G1_THREADS * 16) {
                const u32x8 xr = load_x32(x + (size_t) gt * H + col);
                const u32x8 wr = load_x32(shared_gate_w + col);
                const __nv_bfloat162 * xh = reinterpret_cast<const __nv_bfloat162 *>(xr.v);
                const __nv_bfloat162 * wh = reinterpret_cast<const __nv_bfloat162 *>(wr.v);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 xf = __bfloat1622float2(xh[i]);
                    const float2 wf = __bfloat1622float2(wh[i]);
                    gdot = fmaf(xf.x, wf.x, gdot);
                    gdot = fmaf(xf.y, wf.y, gdot);
                }
            }
        } else {
            for (int col = tid * 8; col < H; col += G1_THREADS * 8) {
                const uint4 xr = __ldg(reinterpret_cast<const uint4 *>(x + (size_t) gt * H + col));
                const uint4 wr = __ldg(reinterpret_cast<const uint4 *>(shared_gate_w + col));
                const __nv_bfloat162 * xh = reinterpret_cast<const __nv_bfloat162 *>(&xr);
                const __nv_bfloat162 * wh = reinterpret_cast<const __nv_bfloat162 *>(&wr);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(xh[i]);
                    const float2 wf = __bfloat1622float2(wh[i]);
                    gdot = fmaf(xf.x, wf.x, gdot);
                    gdot = fmaf(xf.y, wf.y, gdot);
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, off);
        if (lane == 0) s_gdot[warp] = gdot;
        __syncthreads();
        if (tid == 0) {
            const float tot = s_gdot[0] + s_gdot[1] + s_gdot[2] + s_gdot[3];
            shared_gate_out[gt] = 1.f / (1.f + __expf(-tot));
            __threadfence();
        }
        __syncthreads();
    }
    // Wait for upstream router to finish producing topk_ids before reading ids.
    pdl_wait();
    for (int idx = tid; idx < n; idx += G1_THREADS) s_ids[idx] = ids[idx];
    __syncthreads();
    pdl_trigger();
    const int e = s_ids[pos];
    if (e < 0 || e >= n_experts) return;
    bool dup = false;
    for (int idx = tid; idx < pos; idx += G1_THREADS) {
        if (s_ids[idx] == e) dup = true;
    }
    if (__syncthreads_or(dup)) return;

    const int r = warp * 8 + (lane >> 2), q0 = lane & 3;
    const int grow = (r < 16 ? 0 : I) + jt * 16 + (r & 15);
    const uint8_t * wrow = w13 + ((size_t) e * W13_ROWS + grow) * (H / 2);
    const uint8_t * sfe = w13_sf + (size_t) e * W13_ROWS * HB;
    // 2-stage software-pipelined 32B weight loads: cuts register footprint from 121 -> ~68 regs
    // (+1.5-2x SM120 CTA occupancy at M=4..8) while hiding initial 64B/thread latency behind
    // s_mask + quant_x_block + __syncthreads().
    u32x8 wv[2];
    uint32_t sv[2];
    wv[0] = load_w32(wrow + q0 * 32);
    sv[0] = __ldg(reinterpret_cast<const unsigned int *>(sfe + sf_quad_offset(grow, q0, HQ)));
    wv[1] = load_w32(wrow + (q0 + 4) * 32);
    sv[1] = __ldg(reinterpret_cast<const unsigned int *>(sfe + sf_quad_offset(grow, q0 + 4, HQ)));

    for (int idx = tid; idx < n; idx += G1_THREADS) {
        if (s_ids[idx] == e) atomicOr(&s_mask, 1u << (idx / TOPK));
    }
    __syncthreads();
    const unsigned mask = s_mask;
    const int te = __popc(mask);
    float * s_xsf = reinterpret_cast<float *>(s_x + te * (H / 8));
    const float a1_gs = a1_gs_p[e * a1_stride];
    {
        unsigned m = mask;
        for (int rk = 0; rk < te; ++rk) {
            const int t = __ffs(m) - 1;
            m &= m - 1;
            for (int b = tid; b < HB; b += G1_THREADS) {
                quant_x_block(x + (size_t) t * H + b * 16, a1_gs, s_x + rk * (H / 8) + b * 2, s_xsf[rk * HB + b]);
            }
        }
    }
    __syncthreads();

    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) acc[t] = 0.f;
#pragma unroll
    for (int i = 0; i < Q_ITERS; ++i) {
        const int q = q0 + 4 * i;
        const int slot = i & 1;
        int2 wi[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8(wv[slot].v[k]);
        float wsf[4];
        const uint32_t sv_cur = sv[slot];
#pragma unroll
        for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv_cur >> (8 * b)) & 0xFF);
        if (i + 2 < Q_ITERS) {
            const int qn = q0 + 4 * (i + 2);
            wv[slot] = load_w32(wrow + qn * 32);
            sv[slot] = __ldg(reinterpret_cast<const unsigned int *>(sfe + sf_quad_offset(grow, qn, HQ)));
        }
#pragma unroll
        for (int rk = 0; rk < MAXT; ++rk) {
            if (rk >= te) break;
            float part = 0.f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int s = 0;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int2 xv = s_x[rk * (H / 8) + q * 8 + b * 2 + k];
                    s = __dp4a(wi[b * 2 + k].x, xv.x, s);
                    s = __dp4a(wi[b * 2 + k].y, xv.y, s);
                }
                part = fmaf((float) s, wsf[b] * s_xsf[rk * HB + q * 4 + b], part);
            }
            acc[rk] += part;
        }
    }
    const float alpha = g1_alpha[e] * 0.25f;
#pragma unroll
    for (int rk = 0; rk < MAXT; ++rk) {
        if (rk >= te) break;
        float v = acc[rk];
        v += __shfl_xor_sync(0xffffffff, v, 1);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        if (q0 == 0) s_dot[r][rk] = v * alpha;
    }
    __syncthreads();
    for (int c = tid; c < 16 * te; c += G1_THREADS) {
        const int j = c & 15, rk = c >> 4;
        const float up = __bfloat162float(__float2bfloat16(s_dot[j][rk]));
        const float gate = __bfloat162float(__float2bfloat16(s_dot[16 + j][rk]));
        s_act[rk][j] = __bfloat162float(__float2bfloat16(gate * (1.f / (1.f + __expf(-gate))) * up));
    }
    __syncthreads();
    if (tid < te) {
        const int rk = tid;
        unsigned m = mask;
        for (int k = 0; k < rk; ++k) m &= m - 1;
        const int t = __ffs(m) - 1;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = s_act[rk][j];
        float sf;
        const uint2 q = quant16(v, a2_gs_p[e * a2_stride], sf);
        const size_t pair = (size_t) pos * MAXT + t;
        hq[pair * (I / 8) + 2 * jt] = q.x;
        hq[pair * (I / 8) + 2 * jt + 1] = q.y;
        hsf[pair * IB + jt] = sf;
    }
}

template <int MAXT, int H, int I, int TOPK, bool kPipe2>
__global__ void __launch_bounds__(G2_THREADS) moe_gemm2_kernel(
        int T, const int * __restrict__ ids, const float * __restrict__ tw,
        const uint32_t * __restrict__ hq, const float * __restrict__ hsf,
        const uint8_t * __restrict__ w2, const uint8_t * __restrict__ w2_sf, const float * __restrict__ g2_alpha,
        float * __restrict__ part_out, unsigned * __restrict__ done, __nv_bfloat16 * __restrict__ out, int n_experts,
        const __nv_bfloat16 * __restrict__ shared_out, const float * __restrict__ shared_gate_in) {
    constexpr int IB = I / 16, IQ = IB / 4, IQ_ITERS = IQ / 2;
    static_assert(IQ_ITERS >= 2, "2-stage pipelined moe_gemm2_kernel requires IQ_ITERS >= 2");
    constexpr int kWBuf = kPipe2 ? 2 : IQ_ITERS;
    constexpr int G2_TILES = H / G2_ROWS;
    constexpr int MAXSLOT = MAXT * TOPK;
    __shared__ int s_ids[MAXSLOT], s_fpos[MAXSLOT];
    __shared__ unsigned s_mask;
    __shared__ float s_w[MAXT];
    __shared__ int2 s_h[MAXT][I / 8];
    __shared__ float s_hsf[MAXT][IB];
    __shared__ bool s_last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = T * TOPK, pos = blockIdx.x / G2_TILES, tile = blockIdx.x % G2_TILES;
    if (tid < n) s_ids[tid] = ids[tid];
    if (tid == 0) s_mask = 0;
    __syncthreads();
    const int e = s_ids[pos];
    if (e < 0 || e >= n_experts) return;
    if (__syncthreads_or(tid < pos && s_ids[tid] == e)) return;

    const int row = warp * 16 + (lane >> 1), q0 = lane & 1;
    const int grow = tile * G2_ROWS + row;
    const uint8_t * wrow = w2 + ((size_t) e * H + grow) * (I / 2);
    const uint8_t * sfe = w2_sf + (size_t) e * H * IB;
    // kPipe2=true: 2-stage software-pipelined 32B weight loads cut live weight registers from
    // 40 (I=640) / 32 (I=512) -> 16 regs, boosting SM120 occupancy while hiding initial 64B/thread
    // HBM latency behind metadata + pdl_wait() + s_h/s_hsf SMEM load.
    u32x8 wv[kWBuf];
    uint32_t sv[kWBuf];
#pragma unroll
    for (int i = 0; i < kWBuf; ++i) {
        const int q = q0 + 2 * i;
        wv[i] = load_w32(wrow + q * 32);
        sv[i] = __ldg(reinterpret_cast<const unsigned int *>(sfe + sf_quad_offset(grow, q, IQ)));
    }
    int fp = -1;
    if (tid < n) {
        const int ej = s_ids[tid];
        if (ej >= 0 && ej < n_experts) {
            fp = tid;
            for (int k = 0; k < tid; ++k)
                if (s_ids[k] == ej) { fp = k; break; }
        }
        s_fpos[tid] = fp;
        if (ej == e) {
            atomicOr(&s_mask, 1u << (tid / TOPK));
            s_w[tid / TOPK] = tw[tid];
        }
    }
    const int n_active = __syncthreads_count(tid < n && fp == tid);
    pdl_wait();
    const unsigned mask = s_mask;
    const int te = __popc(mask);
    {
        unsigned m = mask;
        for (int rk = 0; rk < te; ++rk) {
            const int t = __ffs(m) - 1;
            m &= m - 1;
            const size_t pair = (size_t) pos * MAXT + t;
            if (tid < (I / 8)) {
                s_h[rk][tid] = fp4x8_to_i8(__ldcg(hq + pair * (I / 8) + tid));
            }
            if (tid < IB) {
                s_hsf[rk][tid] = __ldcg(hsf + pair * IB + tid);
            }
        }
    }
    __syncthreads();

    float part[MAXT];
#pragma unroll
    for (int rk = 0; rk < MAXT; ++rk) part[rk] = 0.f;
#pragma unroll
    for (int i = 0; i < IQ_ITERS; ++i) {
        const int q = q0 + 2 * i;
        const int slot = kPipe2 ? (i & 1) : i;
        int2 wi[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) wi[k] = fp4x8_to_i8(wv[slot].v[k]);
        float wsf[4];
        const uint32_t sv_cur = sv[slot];
#pragma unroll
        for (int b = 0; b < 4; ++b) wsf[b] = e4m3_to_float((sv_cur >> (8 * b)) & 0xFF);
        if constexpr (kPipe2) {
            if (i + 2 < IQ_ITERS) {
                const int qn = q0 + 2 * (i + 2);
                wv[slot] = load_w32(wrow + qn * 32);
                sv[slot] = __ldg(reinterpret_cast<const unsigned int *>(sfe + sf_quad_offset(grow, qn, IQ)));
            }
        }
#pragma unroll
        for (int rk = 0; rk < MAXT; ++rk) {
            if (rk >= te) break;
            float p = 0.f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int s = 0;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int2 hv = s_h[rk][q * 8 + b * 2 + k];
                    s = __dp4a(wi[b * 2 + k].x, hv.x, s);
                    s = __dp4a(wi[b * 2 + k].y, hv.y, s);
                }
                p = fmaf((float) s, wsf[b] * s_hsf[rk][q * 4 + b], p);
            }
            part[rk] += p;
        }
    }
    // K-loop and all w2 HBM weight reads are complete; trigger downstream kernel (e.g. HC
    // boundary K0/K1/K2) to start streaming its weights while we drain part_out + s_last epilogue.
    pdl_trigger();
    const float alpha = g2_alpha[e] * 0.25f;
    unsigned m = mask;
#pragma unroll
    for (int rk = 0; rk < MAXT; ++rk) {
        if (rk >= te) break;
        const float v = part[rk] + __shfl_xor_sync(0xffffffff, part[rk], 1);
        const int t = __ffs(m) - 1;
        m &= m - 1;
        if (q0 == 0) part_out[((size_t) pos * MAXT + t) * H + grow] = v * alpha * s_w[t];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(done + tile, 1u) == (unsigned) n_active - 1;
    __syncthreads();
    if (s_last) {
        __threadfence();
        if constexpr (kPipe2) {
            // Vectorized 16B (8 BF16) coalesced epilogue: 16 vecs/token, 2x float4 loads + uint4 store,
            // bit-exact FP32 accumulation order (k = 0..TOPK-1) and fmaf(s, sg, v) rounding.
            for (int c = tid; c < T * (G2_ROWS / 8); c += G2_THREADS) {
                const int t = c / (G2_ROWS / 8), r8 = (c % (G2_ROWS / 8)) * 8;
                float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int k = 0; k < TOPK; ++k) {
                    const int p = s_fpos[t * TOPK + k];
                    if (p < 0) continue;
                    const float * src = part_out + ((size_t) p * MAXT + t) * H + tile * G2_ROWS + r8;
                    const float4 a0 = __ldcg(reinterpret_cast<const float4 *>(src));
                    const float4 a1 = __ldcg(reinterpret_cast<const float4 *>(src + 4));
                    v0.x += a0.x; v0.y += a0.y; v0.z += a0.z; v0.w += a0.w;
                    v1.x += a1.x; v1.y += a1.y; v1.z += a1.z; v1.w += a1.w;
                }
                if (shared_out != nullptr && shared_gate_in != nullptr) {
                    const float sg = __ldcg(shared_gate_in + t);
                    const uint4 sr = *reinterpret_cast<const uint4 *>(shared_out + (size_t) t * H + tile * G2_ROWS + r8);
                    const __nv_bfloat162 * sh2 = reinterpret_cast<const __nv_bfloat162 *>(&sr);
                    const float2 s0 = __bfloat1622float2(sh2[0]);
                    const float2 s1 = __bfloat1622float2(sh2[1]);
                    const float2 s2 = __bfloat1622float2(sh2[2]);
                    const float2 s3 = __bfloat1622float2(sh2[3]);
                    v0.x = fmaf(s0.x, sg, v0.x);
                    v0.y = fmaf(s0.y, sg, v0.y);
                    v0.z = fmaf(s1.x, sg, v0.z);
                    v0.w = fmaf(s1.y, sg, v0.w);
                    v1.x = fmaf(s2.x, sg, v1.x);
                    v1.y = fmaf(s2.y, sg, v1.y);
                    v1.z = fmaf(s3.x, sg, v1.z);
                    v1.w = fmaf(s3.y, sg, v1.w);
                }
                __nv_bfloat162 h0 = __floats2bfloat162_rn(v0.x, v0.y);
                __nv_bfloat162 h1 = __floats2bfloat162_rn(v0.z, v0.w);
                __nv_bfloat162 h2 = __floats2bfloat162_rn(v1.x, v1.y);
                __nv_bfloat162 h3 = __floats2bfloat162_rn(v1.z, v1.w);
                uint4 packed;
                packed.x = *reinterpret_cast<uint32_t *>(&h0);
                packed.y = *reinterpret_cast<uint32_t *>(&h1);
                packed.z = *reinterpret_cast<uint32_t *>(&h2);
                packed.w = *reinterpret_cast<uint32_t *>(&h3);
                *reinterpret_cast<uint4 *>(out + (size_t) t * H + tile * G2_ROWS + r8) = packed;
            }
        } else {
            for (int c = tid; c < T * (G2_ROWS / 4); c += G2_THREADS) {
                const int t = c / (G2_ROWS / 4), r4 = (c % (G2_ROWS / 4)) * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int k = 0; k < TOPK; ++k) {
                    const int p = s_fpos[t * TOPK + k];
                    if (p < 0) continue;
                    const float4 a = __ldcg(reinterpret_cast<const float4 *>(part_out + ((size_t) p * MAXT + t) * H + tile * G2_ROWS + r4));
                    v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
                }
                if (shared_out != nullptr && shared_gate_in != nullptr) {
                    const float sg = __ldcg(shared_gate_in + t);
                    const uint2 sr = *reinterpret_cast<const uint2 *>(shared_out + (size_t) t * H + tile * G2_ROWS + r4);
                    const __nv_bfloat162 * sh2 = reinterpret_cast<const __nv_bfloat162 *>(&sr);
                    const float2 s0 = __bfloat1622float2(sh2[0]);
                    const float2 s1 = __bfloat1622float2(sh2[1]);
                    v.x = fmaf(s0.x, sg, v.x);
                    v.y = fmaf(s0.y, sg, v.y);
                    v.z = fmaf(s1.x, sg, v.z);
                    v.w = fmaf(s1.y, sg, v.w);
                }
                __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
                uint2 packed;
                packed.x = *reinterpret_cast<uint32_t *>(&lo);
                packed.y = *reinterpret_cast<uint32_t *>(&hi);
                *reinterpret_cast<uint2 *>(out + (size_t) t * H + tile * G2_ROWS + r4) = packed;
            }
        }
        if (tid == 0) done[tile] = 0;
    }
}

template <int MAXT, int H, int I, int TOPK, bool kV56>
void launch_moe_impl(
        const at::Tensor & x, int T, const at::Tensor & topk_ids, const at::Tensor & topk_w,
        const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
        const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
        const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl,
        at::Tensor & part_out, at::Tensor & done, at::Tensor & out,
        at::Tensor & hq, at::Tensor & hsf, cudaStream_t s,
        const __nv_bfloat16 * shared_out_ptr, const __nv_bfloat16 * shared_gw_ptr,
        float * shared_gate_buf, int64_t shared_event_handle) {
    constexpr int HB = H / 16, G2_TILES = H / G2_ROWS;
    const int g1_smem = T * ((H / 8) * (int) sizeof(int2) + HB * (int) sizeof(float));
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(moe_gemm1_kernel<MAXT, H, I, TOPK, kV56>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MAXT * ((H / 8) * (int) sizeof(int2) + HB * (int) sizeof(float)));
        attr_set = true;
    }
    cudaLaunchAttribute lattr[1];
    lattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    lattr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(T * TOPK * (I / 16));
        cfg.blockDim = dim3(G1_THREADS);
        cfg.dynamicSmemBytes = g1_smem;
        cfg.stream = s;
        cfg.attrs = lattr;
        cfg.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_gemm1_kernel<MAXT, H, I, TOPK, kV56>, (const __nv_bfloat16 *) x.data_ptr(), T,
                                          (const int *) topk_ids.data_ptr<int>(), (const uint8_t *) w13.data_ptr(),
                                          (const uint8_t *) w13_sf.data_ptr(), (const float *) g1_alpha.data_ptr<float>(),
                                          (const float *) a1_gs.data_ptr<float>(), (const float *) a2_gs.data_ptr<float>(),
                                          (int) w13.size(0), a1_gs.numel() == 1 ? 0 : 1, a2_gs.numel() == 1 ? 0 : 1,
                                          reinterpret_cast<uint32_t *>(hq.data_ptr<int>()), hsf.data_ptr<float>(),
                                          shared_gw_ptr, shared_gate_buf));
    }
    if (shared_out_ptr != nullptr && shared_event_handle != 0) {
        cudaStreamWaitEvent(s, reinterpret_cast<cudaEvent_t>(shared_event_handle), 0);
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(T * TOPK * G2_TILES);
    cfg.blockDim = dim3(G2_THREADS);
    cfg.stream = s;
    cfg.attrs = lattr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_gemm2_kernel<MAXT, H, I, TOPK, kV56>, T, (const int *) topk_ids.data_ptr<int>(),
                                      (const float *) topk_w.data_ptr<float>(),
                                      reinterpret_cast<const uint32_t *>(hq.data_ptr<int>()), hsf.data_ptr<float>(),
                                      (const uint8_t *) w2.data_ptr(), (const uint8_t *) w2_sf.data_ptr(),
                                      (const float *) g2_alpha.data_ptr<float>(), part_out.data_ptr<float>(),
                                      reinterpret_cast<unsigned *>(done.data_ptr<int>()),
                                      (__nv_bfloat16 *) out.data_ptr(), (int) w13.size(0),
                                      shared_out_ptr, shared_gate_buf));
}

}  // namespace

static at::Tensor g_part_out, g_done, g_shared_gate, g_hq, g_hsf;
static int g_maxt_alloc = 0;

bool nvfp4_moe_prealloc(const at::Tensor & like, int max_t) {
    max_t = (max_t <= 8) ? 8 : MAXT_CAP;
    if (g_part_out.defined() && g_part_out.device() == like.device() && g_maxt_alloc >= max_t && g_shared_gate.defined() && g_hq.defined() && g_hsf.defined()) return false;
    auto opts = like.options();
    g_part_out = at::empty({(int64_t) max_t * MAX_TOPK * max_t * MAX_H}, opts.dtype(at::kFloat));
    g_done = at::zeros({MAX_G2_TILES}, opts.dtype(at::kInt));
    g_shared_gate = at::empty({MAXT_CAP}, opts.dtype(at::kFloat));
    g_hq = at::empty({(int64_t) max_t * MAX_TOPK * max_t * (MAX_I / 8)}, opts.dtype(at::kInt));
    g_hsf = at::empty({(int64_t) max_t * MAX_TOPK * max_t * (MAX_I / 16)}, opts.dtype(at::kFloat));
    g_maxt_alloc = max_t;
    return true;
}

at::Tensor nvfp4_moe_decode(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                            const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                            const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                            const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl,
                            const c10::optional<at::Tensor> & shared_out,
                            const c10::optional<at::Tensor> & shared_gate_w,
                            int64_t shared_event_handle) {
    const int T = x.size(0);
    const int H = x.size(1);
    const int TOPK = topk_ids.size(1);
    const int I = w2.size(2) * 2;
    const int W13_ROWS = 2 * I;
    const int HB = H / 16, IB = I / 16;
    const bool shape_qwen38 = (H == 2560 && I == 640 && TOPK == 10);
    const bool shape_qwen4_35b = (H == 2048 && I == 512 && TOPK == 8);
    TORCH_CHECK(shape_qwen38 || shape_qwen4_35b, "Unsupported qf_moe shape (H, I, TOPK)");
    TORCH_CHECK(T >= 1 && T <= MAXT_CAP && x.scalar_type() == at::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.size(0) == T && topk_ids.is_contiguous());
    TORCH_CHECK(topk_w.scalar_type() == at::kFloat && topk_w.is_contiguous());
    TORCH_CHECK(w13.size(1) == W13_ROWS && w13.size(2) == H / 2 && w2.size(1) == H && w2.size(2) == I / 2);
    TORCH_CHECK(w13_sf.numel() == w13.size(0) * W13_ROWS * HB && w2_sf.numel() == w2.size(0) * H * IB);
    TORCH_CHECK(w13.size(0) == w2.size(0) && g1_alpha.numel() == w13.size(0) && g2_alpha.numel() == w13.size(0));
    TORCH_CHECK(a1_gs.scalar_type() == at::kFloat && a2_gs.scalar_type() == at::kFloat && (a1_gs.numel() == 1 || a1_gs.numel() == w13.size(0)) && (a2_gs.numel() == 1 || a2_gs.numel() == w13.size(0)));
    TORCH_CHECK(g_part_out.defined() && g_part_out.device() == x.device() && g_hq.defined() && g_hsf.defined() && g_maxt_alloc >= T, "nvfp4_moe_prealloc() insufficient or not called");
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream();
    auto out = at::empty({T, H}, x.options());
    const __nv_bfloat16 * shared_out_ptr = nullptr;
    const __nv_bfloat16 * shared_gw_ptr = nullptr;
    float * shared_gate_buf = nullptr;
    if (shared_out.has_value() && shared_gate_w.has_value()) {
        const auto & so = shared_out.value();
        const auto & sgw = shared_gate_w.value();
        TORCH_CHECK(so.scalar_type() == at::kBFloat16 && so.is_contiguous() && so.dim() == 2 &&
                    so.size(0) == T && so.size(1) == H && so.device() == x.device(),
                    "shared_out must be contiguous BF16 [T, H] on x.device");
        TORCH_CHECK(sgw.scalar_type() == at::kBFloat16 && sgw.is_contiguous() &&
                    sgw.numel() == H && sgw.device() == x.device(),
                    "shared_gate_w must be contiguous BF16 [H] on x.device");
        TORCH_CHECK(g_shared_gate.defined() && g_shared_gate.device() == x.device(),
                    "nvfp4_moe_prealloc() shared_gate scratch not allocated");
        shared_out_ptr = reinterpret_cast<const __nv_bfloat16 *>(so.data_ptr());
        shared_gw_ptr = reinterpret_cast<const __nv_bfloat16 *>(sgw.data_ptr());
        shared_gate_buf = g_shared_gate.data_ptr<float>();
    }
    const bool use_v56 = dp4a_v56_enabled();
    if (shape_qwen38) {
        if (use_v56) {
            if (T <= 4) {
                launch_moe_impl<4, 2560, 640, 10, true>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, g_hq, g_hsf, s, shared_out_ptr, shared_gw_ptr, shared_gate_buf, shared_event_handle);
            } else if (T <= 8) {
                launch_moe_impl<8, 2560, 640, 10, true>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, g_hq, g_hsf, s, shared_out_ptr, shared_gw_ptr, shared_gate_buf, shared_event_handle);
            } else {
                launch_moe_impl<16, 2560, 640, 10, true>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, g_hq, g_hsf, s, shared_out_ptr, shared_gw_ptr, shared_gate_buf, shared_event_handle);
            }
        } else {
            if (T <= 8) {
                launch_moe_impl<8, 2560, 640, 10, false>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, g_hq, g_hsf, s, shared_out_ptr, shared_gw_ptr, shared_gate_buf, shared_event_handle);
            } else {
                launch_moe_impl<16, 2560, 640, 10, false>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, g_hq, g_hsf, s, shared_out_ptr, shared_gw_ptr, shared_gate_buf, shared_event_handle);
            }
        }
    } else {
        // Qwen4 (H=2048, I=512, IQ_ITERS=4): Cold-L2 showed unpipelined GEMM2 stays 1.4% faster
        // because all 4 weight tiles fit in registers; reserve kV56 2-stage GEMM2 for Venus I=640.
        if (T <= 8) {
            launch_moe_impl<8, 2048, 512, 8, false>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, g_hq, g_hsf, s, shared_out_ptr, shared_gw_ptr, shared_gate_buf, shared_event_handle);
        } else {
            launch_moe_impl<16, 2048, 512, 8, false>(x, T, topk_ids, topk_w, w13, w13_sf, g1_alpha, a1_gs, w2, w2_sf, g2_alpha, a2_gs, pdl, g_part_out, g_done, out, g_hq, g_hsf, s, shared_out_ptr, shared_gw_ptr, shared_gate_buf, shared_event_handle);
        }
    }
    return out;
}
