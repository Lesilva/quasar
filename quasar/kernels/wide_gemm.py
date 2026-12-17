"""Local patch (2026-11-24, levers I and J): rowwise-FP8 W8A16 skinny GEMM for 16 < M <= 64 on SM120.

Used by the dense online-FP8 linears (lever J, QWEN_J_WIDE_FP8LIN=1, qwen4_exp.py) and the rowwise-FP8
lm_head / FR-Spec hot head (lever I, QWEN_I_WIDE_LMHEAD=1, sm120_online_fp8.py).

    y[M, N] = bf16( (x[M, K] @ W[N, K]^T) * scale[N] ),  W fp8 e4m3 [N, K] K-contiguous (the resident
    online-FP8 weight exactly as Penny stores it: layer.weight is the [K, N] view, .t() gives [N, K]).

Penny's ``w8a16_gemv`` stops at M = 16. Above that, ``Fp8LinearMethod.apply`` falls back to the CUTLASS
W8A8 path with per-token activation quantization, which costs ~40 us per call on SM120 whatever the
shape (2560x6144 o_proj: 7.7 us at M=16 -> 39.8 us at M=20). NEXTN verify runs at M = 4*bs, so every
batch of 5..16 requests pays that on every dense linear (~3 ms per step).

Two kernel families, chosen per (N, K, M bucket) by a measured table:
  * "tile": an M-tiled kernel (one CTA per (M tile, N block), M tile fastest so CTAs sharing a weight
    tile run back to back and hit L2). No split-K, no scratch, nothing to prealloc, no stream hazard.
  * "splitk": Penny's own ``_w8a16_gemv_kernel`` (imported, unmodified) launched with M_PAD 32/64 and a
    private split-K scratch sized for M_PAD 64 (two slots, honouring Penny's ``scratch_slot`` choice,
    because the shared expert may run on an alternate stream). Must be prealloc'd before graph capture.
Numerics in both: bf16 operands, fp32 accumulation, acc * scale[n] rounded to bf16 -- Penny's epilogue.
"""

import functools
import os

import torch
import triton
import triton.language as tl
from quasar.kernels._pdl import PDL, pdl_trigger, pdl_wait

MIN_M = 17
MAX_M = 128


def _flag(name):
    return os.environ.get(name, "0").lower() in ("1", "true", "yes", "on")


def j_enabled() -> bool:
    return _flag("QUASAR_WIDE_FP8LIN") or _flag("QWEN_J_WIDE_FP8LIN")


def i_enabled() -> bool:
    return _flag("QUASAR_WIDE_LMHEAD") or _flag("QWEN_I_WIDE_LMHEAD")


def fp8tc_enabled() -> bool:
    return os.environ.get("QUASAR_WIDE_FP8TC", "1").lower() not in ("0", "false", "no", "off")


def fp16_mma_enabled() -> bool:
    return _flag("QUASAR_WIDE_FP16_MMA")


def evict_w_enabled() -> bool:
    return _flag("QUASAR_WIDE_EVICT_W")


def fp8tc_1pass_max_k() -> int:
    try:
        return int(os.environ.get("QUASAR_WIDE_FP8TC_1PASS_MAX_K", "8192"))
    except ValueError:
        return 8192


# ----------------------------------------------------------------------------------------------
# family "fp8tc": per-token FP8 quant + native SM120 cuBLASLt FP8xFP8 Tensor Core (_scaled_mm)
# Reuses the exact resident [N, K] FP8 weight + [N] FP32 row scale via w.t() (0 extra VRAM).
# 208 MiB Cold-L2 RTX PRO 6000 wins at M=96/128:
#   Q38 lm_head M=128: 1060.9 -> 505.9 us (2.10x) | frspec_head M=96/128: 1.64x / 1.79x
#   Q38 in_proj_qkvz M=96/128: 52.3/53.2 -> 41.0 us (1.28x-1.30x x 36L)
#   Q38 attn_qkv M=128: 51.2 -> 37.9 us (1.35x x 12L)
#   Q4  lm_head M=96/128: 1.30x / 2.31x | frspec_head M=96/128: 1.70x / 2.16x
#   Q4  in_proj_qkvz M=96/128: 1.20x / 1.33x x 30L | attn_qkv M=96/128: 1.17x / 1.25x x 10L
# ----------------------------------------------------------------------------------------------
@triton.jit
def _per_token_fp8_quant_1pass_kernel(
    x_ptr, xq_ptr, xs_ptr, M, K, stride_xm,
    BLOCK_K: tl.constexpr, USE_PDL: tl.constexpr = False,
):
    """Single-pass register-resident per-token FP8 quant (halves x reads, up to K <= 16384)."""
    m = tl.program_id(0)
    if m >= M:
        return
    pdl_wait(USE_PDL)
    row_x = m.to(tl.int64) * stride_xm
    row_q = m.to(tl.int64) * K
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    v = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    tl.store(xs_ptr + m, scale)
    q = tl.clamp(v * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(xq_ptr + row_q + offs, q, mask=mask)
    pdl_trigger(USE_PDL)


@triton.jit
def _per_token_fp8_quant_wide_kernel(
    x_ptr, xq_ptr, xs_ptr, M, K, stride_xm,
    BLOCK_K: tl.constexpr, USE_PDL: tl.constexpr = False,
):
    m = tl.program_id(0)
    if m >= M:
        return
    pdl_wait(USE_PDL)
    amax = 0.0
    row_x = m.to(tl.int64) * stride_xm
    row_q = m.to(tl.int64) * K
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_s = 1.0 / scale
    tl.store(xs_ptr + m, scale)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(xq_ptr + row_q + offs, q, mask=mask)
    pdl_trigger(USE_PDL)


def _launch_fp8tc(x, w, s, out=None, *, max_1pass_k=None, wide_bk=2048, wide_warps=8):
    """Per-token FP8 quant + native SM120 cuBLASLt FP8xFP8 Tensor Core (_scaled_mm).

    Uses single-pass register-resident quant when K <= max_1pass_k (default 8192,
    covering K=6144 o_proj/out_proj and K=7680 draft down_proj in 1 pass) and
    zero-copy ``out=out`` directly into ``torch._scaled_mm``.
    """
    M, K = x.shape
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    lim = fp8tc_1pass_max_k() if max_1pass_k is None else max_1pass_k
    if K <= lim:
        bk = max(128, triton.next_power_of_2(K))
        warps = 16 if bk >= 16384 else (8 if bk >= 4096 else 4)
        _per_token_fp8_quant_1pass_kernel[(M,)](
            x, xq, xs, M, K, x.stride(0),
            BLOCK_K=bk, USE_PDL=PDL, launch_pdl=PDL, num_warps=warps,
        )
    else:
        _per_token_fp8_quant_wide_kernel[(M,)](
            x, xq, xs, M, K, x.stride(0),
            BLOCK_K=wide_bk, USE_PDL=PDL, launch_pdl=PDL, num_warps=wide_warps,
        )
    if out is not None:
        return torch._scaled_mm(
            xq, w.t(),
            scale_a=xs,
            scale_b=s.view(1, -1),
            out_dtype=torch.bfloat16,
            out=out,
        )
    return torch._scaled_mm(
        xq, w.t(),
        scale_a=xs,
        scale_b=s.view(1, -1),
        out_dtype=torch.bfloat16,
    )


launch_fp8tc = _launch_fp8tc


# ----------------------------------------------------------------------------------------------
# family "tile"
# ----------------------------------------------------------------------------------------------
@triton.jit
def _w8a16_mtile_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    FP16_MMA: tl.constexpr = False,
    EVICT_W: tl.constexpr = False,
    EVEN_M: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    rows = tl.minimum(offs_n, N - 1)
    w_rows = w_ptr + rows.to(tl.int64)[:, None] * stride_wn
    x_rows = x_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        if EVEN_K:
            if EVICT_W:
                w = tl.load(w_rows + kk[None, :], eviction_policy="evict_first")
                if EVEN_M:
                    x = tl.load(x_rows + kk[None, :], eviction_policy="evict_last")
                else:
                    x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_last")
            else:
                w = tl.load(w_rows + kk[None, :])
                if EVEN_M:
                    x = tl.load(x_rows + kk[None, :])
                else:
                    x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
        else:
            k_mask = kk < K
            if EVICT_W:
                w = tl.load(w_rows + kk[None, :], mask=k_mask[None, :], other=0.0, eviction_policy="evict_first")
                if EVEN_M:
                    x = tl.load(x_rows + kk[None, :], mask=k_mask[None, :], other=0.0, eviction_policy="evict_last")
                else:
                    x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                w = tl.load(w_rows + kk[None, :], mask=k_mask[None, :], other=0.0)
                if EVEN_M:
                    x = tl.load(x_rows + kk[None, :], mask=k_mask[None, :], other=0.0)
                else:
                    x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        if FP16_MMA:
            # SM120: fp8e4nv -> fp16 is a single hardware instruction (cvt.rn.f16x2.e4m3x2),
            # whereas fp8e4nv -> bf16 lowers to a 4-op e4m3->f16->f32->bf16 sequence.
            # Clamp BF16 activations in FP32 to [-65504, 65504] before FP16 cast so outlier
            # activations never produce Inf/NaN while normal BF16 values stay bit-exact in FP16.
            x_f16 = tl.clamp(x.to(tl.float32), -65504.0, 65504.0).to(tl.float16)
            w_f16 = w.to(tl.float16)
            acc = tl.dot(x_f16, tl.trans(w_f16), acc, out_dtype=tl.float32)
        else:
            acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc, out_dtype=tl.float32)
    scale = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
    out = (acc * scale[None, :]).to(tl.bfloat16)
    tl.store(y_ptr + offs_m.to(tl.int64)[:, None] * stride_ym + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])
    pdl_trigger(USE_PDL)


def _launch_tile(x, w, s, y, cfg, *, fp16_mma=None, evict_w=None):
    bm, bn, bk, warps, stages = cfg[1:6]
    use_evict_w = evict_w if evict_w is not None else (bool(cfg[6]) if len(cfg) >= 7 else evict_w_enabled())
    use_fp16_mma = fp16_mma if fp16_mma is not None else (bool(cfg[7]) if len(cfg) >= 8 else fp16_mma_enabled())
    M, K = x.shape
    N = w.shape[0]
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    _w8a16_mtile_kernel[grid](
        x, w, s, y, M, N, K, x.stride(0), w.stride(0), y.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, EVEN_K=K % bk == 0,
        USE_PDL=PDL, FP16_MMA=use_fp16_mma, EVICT_W=use_evict_w, EVEN_M=M % bm == 0,
        launch_pdl=PDL, num_warps=warps, num_stages=stages,
    )


# ----------------------------------------------------------------------------------------------
# family "splitk": Penny's kernel, private scratch
# ----------------------------------------------------------------------------------------------
_WS_FLOATS = 1 << 22  # 16 MiB per slot
_WS_COUNTERS = 4096
_WS = {}


def _scratch(device, slot):
    key = (device, slot)
    ws = _WS.get(key)
    if ws is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("w8a16_wide split-K scratch must be prealloc'd before CUDA graph capture")
        ws = (torch.empty(_WS_FLOATS, dtype=torch.float32, device=device),
              torch.zeros(_WS_COUNTERS, dtype=torch.int32, device=device))
        _WS[key] = ws
    return ws


def prealloc(device) -> None:
    from quasar.kernels import w8a16_gemv as g

    for slot in range(g._N_SLOTS):
        _scratch(device, slot)


def _splitk_fits(N, cfg):
    _, bn, bk, splits, warps, stages, m_pad = cfg
    nb = triton.cdiv(N, bn)
    return splits == 1 or (nb <= _WS_COUNTERS and nb * splits * m_pad * bn <= _WS_FLOATS)


def _launch_splitk(x, w, s, y, cfg):
    from quasar.kernels._pdl import PDL
    from quasar.kernels import w8a16_gemv as g

    _, bn, bk, splits, warps, stages, m_pad = cfg
    M, K = x.shape
    N = w.shape[0]
    assert M <= m_pad and _splitk_fits(N, cfg)
    ws, cnt = _scratch(x.device, g._SLOT)
    g._w8a16_gemv_kernel[(triton.cdiv(N, bn), splits)](
        x, w, s, y, y, ws, cnt, x, x, M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1), y.stride(0), y.stride(1), y.stride(0),
        x.stride(0), 0.0,
        SPLIT_N=0, PER_CHANNEL=True, BLOCK_N=bn, BLOCK_K=bk, M_PAD=m_pad, SPLITS=splits,
        EVEN_K=K % bk == 0, W_KN=False, USE_DOT=True, USE_PDL=PDL, SEG_NB0=0, NORM_G=0,
        NORM_SIGMOID=False, launch_pdl=PDL, num_warps=warps, num_stages=stages,
    )


# ----------------------------------------------------------------------------------------------
# plans
# ----------------------------------------------------------------------------------------------
def m_bucket(M: int) -> int:
    if M <= 32:
        return 32
    if M <= 48:
        return 48
    if M <= 64:
        return 64
    if M <= 96:
        return 96
    return 128


# (N, K, M bucket) -> cfg; filled from 200 MB cold-L2 sweeps on RTX PRO 6000 (SM120, 188 SMs).
# tile cfg:   ("tile", BLOCK_M, BLOCK_N, BLOCK_K, warps, stages)
# splitk cfg: ("splitk", BLOCK_N, BLOCK_K, SPLITS, warps, stages, M_PAD)
TUNED = {
    # Qwen3.8 Flash-Next (H=2560) target head, FR-Spec hot head & Dynamic FR-Spec (99,328)
    (248320, 2560, 32): ("tile", 32, 128, 256, 8, 3),         # 444.4 us (1.98x bf16, 1.17x prev)
    (248320, 2560, 48): ("tile", 64, 128, 128, 8, 3),         # 534.5 us (1.65x bf16, 1.38x prev)
    (248320, 2560, 64): ("tile", 64, 128, 128, 8, 3),         # 563.2 us (1.58x bf16, 1.16x prev)
    (248320, 2560, 96): ("tile", 32, 128, 128, 8, 3),         # 497.7 us (exact W8A16 for target logits KL)
    (248320, 2560, 128): ("tile", 64, 128, 128, 8, 2, True, True),  # 610.3 us vs 628.7 us (1.03x FP16-MMA, exact W8A16)
    (98304, 2560, 32): ("tile", 32, 64, 128, 4, 3),
    (98304, 2560, 48): ("tile", 64, 128, 128, 8, 3),
    (98304, 2560, 64): ("fp8tc",),                            # 202.8 us vs 208.9 us W8A16 (1.03x 1-pass)
    (98304, 2560, 96): ("fp8tc",),                            # 216.1 us vs 350.2 us W8A16 (1.62x!)
    (98304, 2560, 128): ("fp8tc",),                           # 216.1 us vs 395.3 us W8A16 (1.83x!)
    (99328, 2560, 32): ("tile", 32, 64, 128, 4, 3),           # 184.3 us (1.99x bf16, 1.08x prev)
    (99328, 2560, 48): ("tile", 64, 128, 128, 8, 3),          # 212.0 us (1.74x bf16, 1.29x prev)
    (99328, 2560, 64): ("fp8tc",),                            # 202.8 us vs 208.9 us W8A16 (1.03x 1-pass)
    (99328, 2560, 96): ("fp8tc",),                            # 216.1 us vs 350.2 us W8A16 (1.62x!)
    (99328, 2560, 128): ("fp8tc",),                           # 216.1 us vs 395.3 us W8A16 (1.83x!)
    # Qwen3.8 Flash-Next (H=2560) dense backbone & DFlash2 draft (200 MB cold-L2 swept, v0.19.9 + v0.22.0)
    (2560, 6144, 32): ("splitk", 64, 256, 4, 8, 3, 32),       # GDN out_proj / attn o_proj  20.4 us (1.70x bf16)
    (2560, 6144, 48): ("splitk", 64, 256, 4, 8, 3, 64),       #                             22.5 us (1.36x bf16)
    (2560, 6144, 64): ("splitk", 64, 256, 4, 8, 3, 64),       #                             24.6 us (1.25x bf16)
    (2560, 6144, 96): ("tile", 32, 64, 256, 8, 4, False, True),   # 26.6 us vs 32.8 us (1.23x FP16-MMA x 48L!)
    (2560, 6144, 128): ("tile", 32, 64, 256, 8, 4, False, True),  # 28.7 us vs 34.8 us (1.21x FP16-MMA x 48L!)
    (16384, 2560, 32): ("tile", 32, 128, 256, 8, 3),          # GDN in_proj_qkvz            34.8 us (1.88x bf16)
    (16384, 2560, 48): ("tile", 32, 64, 128, 4, 3),           #                             36.9 us (1.78x bf16)
    (16384, 2560, 64): ("tile", 32, 64, 128, 4, 3),           #                             36.9 us (1.78x bf16)
    (16384, 2560, 96): ("fp8tc",),                            #                             41.0 us vs 52.3 us W8A16 (1.28x x 36L!)
    (16384, 2560, 128): ("fp8tc",),                           #                             41.0 us vs 53.2 us W8A16 (1.30x x 36L!)
    (13312, 2560, 32): ("tile", 32, 128, 256, 8, 3),          # attention qkv               30.7 us (2.07x bf16)
    (13312, 2560, 48): ("tile", 16, 64, 128, 4, 3, False, True),  # 30.7 us vs 32.7 us (1.07x FP16-MMA)
    (13312, 2560, 64): ("tile", 32, 64, 128, 4, 3),               # 32.8 us (1.69x bf16)
    (13312, 2560, 96): ("tile", 32, 128, 128, 4, 3, True, True),  # 32.8 us vs 36.9 us (1.12x FP16-MMA)
    (13312, 2560, 128): ("fp8tc",),                           #                             37.9 us vs 51.2 us W8A16 (1.35x x 12L!)
    (10240, 2560, 32): ("tile", 32, 128, 256, 8, 3),          # Qwen3.8 aux proj / flat_kv  24.6 us (1.08x prev)
    (10240, 2560, 48): ("tile", 32, 128, 256, 8, 3),          #                             24.6 us (1.08x prev)
    (10240, 2560, 64): ("tile", 32, 128, 256, 8, 3),          #                             26.6 us (1.08x prev)
    (10240, 2560, 96): ("fp8tc",),                            #                             29.7 us vs 32.8 us (1.10x)
    (10240, 2560, 128): ("fp8tc",),                           #                             28.7 us vs 31.7 us (1.11x)
    # Qwen3.8 DFlash2 0056 FP8 qkv_proj (6144x2560, 200 MB cold-L2 swept v0.24.0 Wave 3)
    (6144, 2560, 32): ("tile", 16, 32, 256, 4, 3, False, True),   # draft qkv_proj 18.4 us vs 20.5 us (1.11x FP16-MMA)
    (6144, 2560, 48): ("tile", 16, 64, 256, 4, 3, False, True),   #                18.4 us vs 20.5 us (1.11x FP16-MMA)
    (6144, 2560, 64): ("tile", 32, 128, 256, 8, 3),           #                             20.5 us (1.30x prev)
    (6144, 2560, 96): ("tile", 32, 128, 256, 8, 3),           #                             20.5 us (1.40x prev)
    (6144, 2560, 128): ("fp8tc",),                            #                             23.6 us (1.22x prev)
    (2560, 2560, 32): ("splitk", 32, 256, 4, 4, 3, 32),       # Qwen3.8 square proj         14.3 us (1.43x prev)
    (2560, 2560, 48): ("tile", 16, 32, 256, 4, 3),            #                             16.4 us (1.38x prev)
    (2560, 2560, 64): ("tile", 16, 32, 256, 4, 3),            #                             16.4 us (1.25x prev)
    (2560, 2560, 96): ("tile", 16, 32, 256, 4, 3),            #                             18.4 us (1.22x prev)
    (2560, 2560, 128): ("tile", 32, 64, 256, 4, 3),           #                             18.4 us (1.22x prev)
    (640, 2560, 32): ("splitk", 16, 128, 4, 4, 3, 32),        # DF/shared narrow            10.2 us (1.60x prev)
    (640, 2560, 48): ("splitk", 16, 128, 4, 4, 3, 64),        #                             10.2 us (1.60x prev)
    (640, 2560, 64): ("splitk", 16, 128, 4, 4, 3, 64),        #                             10.2 us (1.60x prev)
    (640, 2560, 96): ("tile", 16, 32, 256, 4, 3),             #                             12.3 us (1.50x prev)
    (640, 2560, 128): ("tile", 16, 32, 256, 4, 3),            #                             12.3 us (1.50x prev)
    (1280, 2560, 32): ("splitk", 16, 128, 4, 4, 3, 32),       # shared-expert gate_up        6.1 us
    (1280, 2560, 48): ("splitk", 32, 128, 4, 4, 3, 64),
    (1280, 2560, 64): ("tile", 16, 32, 256, 4, 4, False, True),   # 12.3 us vs 14.3 us (1.17x FP16-MMA x 48L!)
    (1280, 2560, 96): ("tile", 16, 64, 256, 4, 4, False, True),   # 12.3 us vs 14.3 us (1.17x FP16-MMA x 48L!)
    (1280, 2560, 128): ("tile", 16, 32, 256, 4, 3),               # 14.3 us
    (2560, 640, 32): ("tile", 16, 32, 256, 4, 3),                 # shared-expert down           3.4 us
    (2560, 640, 48): ("tile", 16, 64, 256, 4, 3),                 #                              8.2 us vs 10.2 us (1.25x x 48L!)
    (2560, 640, 64): ("tile", 16, 64, 256, 8, 3, False, True),    # 8.2 us vs 10.2 us (1.25x FP16-MMA x 48L!)
    (2560, 640, 96): ("tile", 16, 32, 128, 4, 3),             #                             10.2 us
    (2560, 640, 128): ("tile", 16, 32, 128, 4, 3),            #                             10.2 us
    # Qwen3.8 DFlash2 5-layer draft backbone (H=2560, I=7680, o_proj=4096, fc=12800)
    (2560, 4096, 32): ("splitk", 32, 256, 4, 4, 3, 32),       # draft o_proj                16.4 us (1.50x bf16, 1.87x prev)
    (2560, 4096, 48): ("splitk", 32, 256, 2, 4, 3, 64),       #                             20.5 us (1.50x prev)
    (2560, 4096, 64): ("splitk", 32, 256, 2, 4, 3, 64),       #                             20.5 us (1.50x prev)
    (2560, 4096, 96): ("tile", 16, 32, 256, 4, 3),            #                             24.6 us (1.33x prev)
    (2560, 4096, 128): ("tile", 32, 64, 256, 4, 3),           #                             24.6 us (1.33x prev)
    (2560, 7680, 32): ("splitk", 64, 256, 4, 8, 3, 32),       # draft down_proj             22.5 us (1.91x bf16, 2.18x prev)
    (2560, 7680, 48): ("splitk", 64, 256, 4, 8, 3, 64),       #                             26.6 us (1.46x bf16, 1.92x prev)
    (2560, 7680, 64): ("splitk", 64, 256, 4, 8, 3, 64),       #                             26.6 us (1.46x bf16, 1.92x prev)
    (2560, 7680, 96): ("tile", 32, 64, 256, 8, 4, False, True),   # 32.8 us vs 38.9 us (1.19x FP16-MMA)
    (2560, 7680, 128): ("tile", 32, 64, 256, 8, 4, False, True),  # 34.8 us vs 43.0 us (1.23x FP16-MMA)
    (2560, 12800, 32): ("splitk", 64, 256, 4, 8, 3, 32),          # draft fc                    32.7 us (1.88x bf16, 2.07x prev)
    (2560, 12800, 48): ("splitk", 64, 256, 4, 8, 3, 64),          #                             36.9 us (1.56x bf16, 1.83x prev)
    (2560, 12800, 64): ("splitk", 64, 256, 4, 8, 3, 64),          #                             38.9 us (1.47x bf16, 1.74x prev)
    (2560, 12800, 96): ("tile", 32, 64, 256, 8, 4, True, True),   # 51.2 us vs 61.4 us (1.20x FP16-MMA)
    (2560, 12800, 128): ("tile", 32, 64, 256, 8, 4, False, True), # 53.2 us vs 61.4 us (1.15x FP16-MMA)
    (15360, 2560, 32): ("tile", 32, 128, 256, 8, 3),              # draft gate_up_proj          32.8 us (1.94x bf16)
    (15360, 2560, 48): ("tile", 16, 128, 256, 8, 2, True, True),  # 32.8 us vs 34.8 us (1.06x FP16-MMA)
    (15360, 2560, 64): ("tile", 32, 64, 128, 4, 3),               # 34.8 us (2.06x bf16, 1.44x prev)
    (15360, 2560, 96): ("tile", 32, 128, 128, 4, 3, True, True),  # 34.8 us vs 38.9 us (1.12x FP16-MMA)
    (15360, 2560, 128): ("fp8tc",),                           #                             ~39 us vs 53.3 us W8A16
    # Qwen4-35B-A3B (hs=2048, shared_inter=512, gdn_v=4096, q_heads=16*256=4096; M=96/128 cold-L2 swept v0.22.0)
    (248320, 2048, 32): ("tile", 16, 64, 256, 4, 3),          # target lm_head
    (248320, 2048, 48): ("tile", 16, 64, 256, 4, 3),
    (248320, 2048, 64): ("tile", 32, 128, 256, 8, 3),
    (248320, 2048, 96): ("tile", 32, 128, 128, 8, 3),         # 567.4 us vs 682.0 us prev (1.20x, exact W8A16)
    (248320, 2048, 128): ("tile", 64, 128, 64, 4, 3),         # 743.5 us vs 856.1 us prev (1.15x, exact W8A16)
    (98304, 2048, 32): ("tile", 32, 64, 128, 4, 3),           # FR-Spec hot head 149.5 us (1.04x prev)
    (98304, 2048, 48): ("tile", 64, 128, 128, 8, 3),          #                  159.7 us (1.04x prev)
    (98304, 2048, 64): ("tile", 32, 128, 256, 8, 3),
    (98304, 2048, 96): ("fp8tc",),                            # 167.9 us vs 290.8 us W8A16 (1.73x!)
    (98304, 2048, 128): ("fp8tc",),                           # 176.2 us vs 378.9 us W8A16 (2.15x!)
    (99328, 2048, 32): ("tile", 32, 64, 128, 4, 3),           # 96K + 1024 dynamic FR-Spec hot head
    (99328, 2048, 48): ("tile", 64, 128, 128, 8, 3),
    (99328, 2048, 64): ("tile", 32, 128, 256, 8, 3),
    (99328, 2048, 96): ("fp8tc",),                            # 167.9 us vs 290.8 us W8A16 (1.73x!)
    (99328, 2048, 128): ("fp8tc",),                           # 176.2 us vs 378.9 us W8A16 (2.15x!)
    (2048, 4096, 32): ("tile", 16, 64, 256, 4, 4, False, True),   # GDN out_proj / attn o_proj 16.4 us vs 18.4 us (1.12x FP16-MMA x 40L!)
    (2048, 4096, 48): ("tile", 16, 64, 256, 8, 4, False, True),   # 16.4 us vs 18.4 us (1.12x FP16-MMA x 40L!)
    (2048, 4096, 64): ("splitk", 32, 256, 2, 4, 3, 64),
    (2048, 4096, 96): ("tile", 32, 64, 256, 8, 4, True, True),    # 18.4 us vs 20.5 us (1.11x FP16-MMA x 40L!)
    (2048, 4096, 128): ("tile", 32, 64, 256, 8, 4, False, True),  # 20.4 us vs 22.5 us (1.10x FP16-MMA x 40L!)
    (12288, 2048, 32): ("tile", 16, 32, 256, 4, 2, False, True),  # GDN in_proj_qkvz 24.6 us vs 26.6 us (1.08x FP16-MMA x 30L!)
    (12288, 2048, 48): ("tile", 16, 64, 256, 4, 2, True, True),   # 24.6 us vs 26.6 us (1.08x FP16-MMA x 30L!)
    (12288, 2048, 64): ("tile", 32, 64, 128, 4, 3),
    (12288, 2048, 96): ("tile", 32, 128, 128, 4, 3, False, True), # 26.6 us vs 30.7 us (1.15x FP16-MMA x 30L!)
    (12288, 2048, 128): ("fp8tc",),                           # 29.7 us vs 41.0 us W8A16 (1.38x x 30L!)
    (9216, 2048, 32): ("tile", 32, 128, 256, 8, 3),           # attention qkv
    (9216, 2048, 48): ("tile", 32, 128, 256, 8, 3),           # 20.5 us vs 26.6 us (1.30x x 10L!)
    (9216, 2048, 64): ("tile", 32, 128, 256, 8, 3),           # 20.5 us vs 28.7 us (1.40x x 10L!)
    (9216, 2048, 96): ("fp8tc",),                             # 23.6 us vs 28.7 us W8A16 (1.22x x 10L!)
    (9216, 2048, 128): ("fp8tc",),                            # 24.6 us vs 30.7 us W8A16 (1.25x x 10L!)
    # Qwen4-35B DFlash2 0056 FP8 qkv_proj & flat_kv (2560x2048, 200 MB cold-L2 swept v0.24.0 Wave 3)
    (2560, 2048, 32): ("splitk", 32, 256, 2, 4, 3, 64),       # draft qkv/flat_kv 12.3 us (1.50x prev!)
    (2560, 2048, 48): ("splitk", 32, 256, 2, 4, 3, 64),       #                   14.3 us (1.29x prev!)
    (2560, 2048, 64): ("splitk", 32, 256, 2, 4, 3, 64),       #                   14.3 us (1.29x prev!)
    (2560, 2048, 96): ("tile", 32, 128, 256, 8, 3),           #                   16.4 us (1.13x prev)
    (2560, 2048, 128): ("tile", 32, 128, 256, 8, 3),          #                   16.4 us (1.13x prev)
    (1024, 2048, 32): ("splitk", 16, 128, 4, 4, 3, 32),       # shared-expert gate_up
    (1024, 2048, 48): ("splitk", 32, 128, 4, 4, 3, 64),
    (1024, 2048, 64): ("tile", 16, 32, 256, 4, 4, False, True),   # 10.2 us vs 12.3 us (1.20x FP16-MMA x 40L!)
    (1024, 2048, 96): ("tile", 16, 32, 256, 4, 4, False, True),   # 10.2 us vs 12.3 us (1.20x FP16-MMA x 40L!)
    (1024, 2048, 128): ("tile", 16, 32, 256, 4, 3),           # 12.3 us
    (2048, 512, 32): ("tile", 16, 32, 256, 4, 3),             # shared-expert down
    (2048, 512, 48): ("tile", 16, 32, 256, 4, 3),             #  8.2 us vs 10.2 us (1.25x x 40L!)
    (2048, 512, 64): ("tile", 16, 32, 128, 4, 3),
    (2048, 512, 96): ("tile", 16, 64, 256, 4, 3),             #  8.2 us vs 10.2 us (1.25x x 40L!)
    (2048, 512, 128): ("tile", 32, 64, 256, 4, 3),            #  8.2 us vs 10.2 us (1.25x x 40L!)
    # Qwen4-35B DFlash2 5-layer draft backbone (cold-L2 swept on RTX PRO 6000 SM120, 200 MB L2 flush)
    (2048, 6144, 32): ("splitk", 64, 256, 4, 8, 3, 32),       # draft down_proj   16.4 us (1.75x vs BF16)
    (2048, 6144, 64): ("splitk", 32, 256, 2, 4, 3, 64),       #                   24.6 us (1.08x vs BF16)
    (2048, 6144, 96): ("tile", 16, 32, 256, 4, 3),            #                   30.7 us vs 32.8 us (1.07x)
    (2048, 6144, 128): ("tile", 16, 32, 256, 4, 3),           #                   32.8 us
    (2048, 2048, 32): ("splitk", 64, 256, 4, 8, 3, 32),       # draft o_proj      10.2 us (1.40x vs BF16)
    (2048, 2048, 64): ("splitk", 32, 256, 2, 4, 3, 64),       #                   12.3 us (1.17x vs BF16)
    (2048, 10240, 32): ("splitk", 64, 256, 4, 8, 3, 32),      # draft fc          24.6 us (1.67x vs BF16)
    (2048, 10240, 64): ("splitk", 32, 256, 4, 4, 3, 64),      #                   34.8 us (1.18x vs BF16)
    (2048, 10240, 96): ("tile", 16, 32, 256, 4, 3),           #                   49.2 us
    (2048, 10240, 128): ("tile", 32, 64, 256, 4, 3),          #                   51.2 us
}


@functools.lru_cache(maxsize=256)
def plan(M: int, N: int, K: int):
    mb = m_bucket(M)
    cfg = TUNED.get((N, K, mb))
    if cfg is None:
        if mb == 48:
            cfg = TUNED.get((N, K, 64))
        elif mb == 96:
            cfg = TUNED.get((N, K, 128)) or TUNED.get((N, K, 64))
        elif mb == 128:
            cfg = TUNED.get((N, K, 96)) or TUNED.get((N, K, 64))
    if cfg is not None:
        if cfg[0] == "fp8tc" and (not fp8tc_enabled() or (M % 16 != 0) or (N % 16 != 0) or (K % 16 != 0)):
            return ("tile", 32 if M > 64 else 16, 128, 128, 8, 3)
        # For M > 64 (e.g. DFlash2 block_size=8 at C12/C16: M=96..128), splitk's
        # static scratch only sizes up to M_PAD=64, so fall back to scratch-free tile.
        if M > 64 and cfg[0] == "splitk":
            return ("tile", 32, 64, 256 if (K % 256 == 0 and K >= 2048) else 128, 4, 3)
        return cfg
    # untuned shape: the scratch-free tile family with a generic tile
    return ("tile", 32 if M > 64 else 16, 64, 128, 4, 3)


def supported(x, w, scale) -> bool:
    return (
        x.dim() == 2 and MIN_M <= x.shape[0] <= MAX_M and x.dtype is torch.bfloat16 and x.stride(1) == 1
        and w.dim() == 2 and w.dtype is torch.float8_e4m3fn and w.stride(1) == 1 and w.shape[1] == x.shape[1]
        and scale.dtype is torch.float32 and scale.numel() == w.shape[0] and scale.is_contiguous()
        and x.device == w.device
        and plan(x.shape[0], w.shape[0], w.shape[1])[0] != "off"
    )


_SEEN = set()


def w8a16_gemv_wide(x, w, scale, cfg=None, out=None, tag="?"):
    """x [M, K] bf16 (17 <= M <= 128); w fp8 [N, K] K-contiguous; scale fp32 [N] -> bf16 [M, N]."""
    M, K = x.shape
    N = w.shape[0]
    s = scale.reshape(-1)
    if cfg is None:
        cfg = plan(M, N, K)
        key = (tag, N, K, M)
        if key not in _SEEN:
            _SEEN.add(key)
            import logging

            logging.getLogger(__name__).info("hillclimb %s wide W8A16: N=%d K=%d M=%d cfg=%s", tag, N, K, M, cfg)
    if cfg[0] == "fp8tc":
        return _launch_fp8tc(x, w, s, out)
    y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if cfg[0] == "tile":
        _launch_tile(x, w, s, y, cfg)
    else:
        _launch_splitk(x, w, s, y, cfg)
    return y
