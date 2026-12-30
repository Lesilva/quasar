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
from quasar.kernels._pdl import _HAS_GDC, PDL, pdl_trigger, pdl_wait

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


def v36_enabled() -> bool:
    """1-flag killswitch for Quasar v0.36.0 SM120 wide_gemm upgrades (FP16-MMA expansion,
    EVEN_N unmasked epilogue, early PDL trigger, 2-tile exact FP8TC quant)."""
    return os.environ.get("QUASAR_WIDE_GEMM_V36", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def v55_enabled() -> bool:
    """1-flag killswitch for Quasar v0.55 SM120 wide_gemm wave-aligned upgrades
    (Agent-Venus C8/C16 M=32/64 & Qwen4 M=32/64 188-SM fill + SPLIT_K==1 EVEN_N)."""
    return os.environ.get("QUASAR_WIDE_GEMM_V55", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def wide_pdl_enabled() -> bool:
    """Resolve Triton PDL for wide_gemm; QUASAR_WIDE_GEMM_PDL overrides global PDL when set."""
    if not _HAS_GDC:
        return False
    raw = os.environ.get("QUASAR_WIDE_GEMM_PDL", "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    return bool(PDL)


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


def _launch_fp8tc(
    x,
    w,
    s,
    out=None,
    *,
    out_dtype=torch.bfloat16,
    max_1pass_k=None,
    wide_bk=2048,
    wide_warps=8,
):
    """Per-token FP8 quant + native SM120 cuBLASLt FP8xFP8 Tensor Core (_scaled_mm).

    Uses single-pass register-resident quant when K <= max_1pass_k (default 8192,
    covering K=6144 o_proj/out_proj and K=7680 draft down_proj in 1 pass) and
    zero-copy ``out=out`` directly into ``torch._scaled_mm``.
    """
    M, K = x.shape
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    lim = fp8tc_1pass_max_k() if max_1pass_k is None else max_1pass_k
    use_pdl = wide_pdl_enabled()
    if K <= lim:
        bk = max(128, triton.next_power_of_2(K))
        warps = 16 if bk >= 16384 else (8 if bk >= 4096 else 4)
        _per_token_fp8_quant_1pass_kernel[(M,)](
            x, xq, xs, M, K, x.stride(0),
            BLOCK_K=bk, USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=warps,
        )
    else:
        _per_token_fp8_quant_wide_kernel[(M,)](
            x, xq, xs, M, K, x.stride(0),
            BLOCK_K=wide_bk, USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=wide_warps,
        )
    eff_dtype = out.dtype if out is not None else out_dtype
    if out is not None:
        return torch._scaled_mm(
            xq, w.t(),
            scale_a=xs,
            scale_b=s.view(1, -1),
            out_dtype=eff_dtype,
            out=out,
        )
    return torch._scaled_mm(
        xq, w.t(),
        scale_a=xs,
        scale_b=s.view(1, -1),
        out_dtype=eff_dtype,
    )


launch_fp8tc = _launch_fp8tc


# ----------------------------------------------------------------------------------------------
# family "tile" (supports optional SPLIT_K > 1 via zero-atomic L2-resident FP32 reduce)
# ----------------------------------------------------------------------------------------------
@triton.jit
def _w8a16_mtile_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, ws_ptr, M, N, K, stride_xm, stride_wn, stride_ym, stride_pk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    FP16_MMA: tl.constexpr = False,
    EVICT_W: tl.constexpr = False,
    EVEN_M: tl.constexpr = False,
    SPLIT_K: tl.constexpr = 1,
    EVEN_N: tl.constexpr = False,
    EARLY_PDL: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_N:
        n_mask = offs_n < N
        rows = tl.minimum(offs_n, N - 1)
        w_rows = w_ptr + rows.to(tl.int64)[:, None] * stride_wn
    else:
        w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
    x_rows = x_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
    if SPLIT_K == 1:
        k_start = 0
        k_end = K
    else:
        pid_k = tl.program_id(2)
        k_tiles = tl.cdiv(K, BLOCK_K)
        base_tiles = k_tiles // SPLIT_K
        rem_tiles = k_tiles % SPLIT_K
        my_tiles = base_tiles + tl.where(pid_k < rem_tiles, 1, 0)
        start_tile = pid_k * base_tiles + tl.minimum(pid_k, rem_tiles)
        k_start = tl.minimum(start_tile * BLOCK_K, K)
        k_end = tl.minimum((start_tile + my_tiles) * BLOCK_K, K)
    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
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
    if SPLIT_K == 1:
        if EVEN_N:
            scale = tl.load(s_ptr + offs_n)
        else:
            scale = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
        out = (acc * scale[None, :]).to(y_ptr.dtype.element_ty)
        if EARLY_PDL:
            pdl_trigger(USE_PDL)
        y_dst = y_ptr + offs_m.to(tl.int64)[:, None] * stride_ym + offs_n[None, :]
        if EVEN_M and EVEN_N:
            tl.store(y_dst, out)
        elif EVEN_M:
            tl.store(y_dst, out, mask=n_mask[None, :])
        elif EVEN_N:
            tl.store(y_dst, out, mask=m_mask[:, None])
        else:
            tl.store(y_dst, out, mask=m_mask[:, None] & n_mask[None, :])
    else:
        if EARLY_PDL:
            pdl_trigger(USE_PDL)
        pk64 = tl.program_id(2).to(tl.int64)
        ws_dst = ws_ptr + pk64 * stride_pk + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
        if EVEN_M and EVEN_N:
            tl.store(ws_dst, acc)
        elif EVEN_M:
            tl.store(ws_dst, acc, mask=n_mask[None, :])
        elif EVEN_N:
            tl.store(ws_dst, acc, mask=m_mask[:, None])
        else:
            tl.store(ws_dst, acc, mask=m_mask[:, None] & n_mask[None, :])
    if not EARLY_PDL:
        pdl_trigger(USE_PDL)


@triton.jit
def _splitk_reduce_kernel(
    ws_ptr, s_ptr, y_ptr, M, N, stride_pk, stride_ym,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    EARLY_PDL: tl.constexpr = False,
):
    """Zero-atomic L2-resident Split-K FP32 partial reduction + scale + BF16 store."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_N:
        n_mask = offs_n < N
    # Preload static per-channel scale before waiting on producer split-K GEMM via PDL.
    if EVEN_N:
        scale = tl.load(s_ptr + offs_n, eviction_policy="evict_last")
    else:
        scale = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0, eviction_policy="evict_last")
    pdl_wait(USE_PDL)
    m64 = offs_m.to(tl.int64)
    base_off = m64[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        p_ptr = ws_ptr + tl.full((), sk, tl.int64) * stride_pk + base_off
        if EVEN_M and EVEN_N:
            acc += tl.load(p_ptr, eviction_policy="evict_first")
        elif EVEN_M:
            acc += tl.load(p_ptr, mask=n_mask[None, :], other=0.0, eviction_policy="evict_first")
        elif EVEN_N:
            acc += tl.load(p_ptr, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            acc += tl.load(p_ptr, mask=m_mask[:, None] & n_mask[None, :], other=0.0, eviction_policy="evict_first")
    out = (acc * scale[None, :]).to(y_ptr.dtype.element_ty)
    if EARLY_PDL:
        pdl_trigger(USE_PDL)
    y_dst = y_ptr + m64[:, None] * stride_ym + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(y_dst, out)
    elif EVEN_M:
        tl.store(y_dst, out, mask=n_mask[None, :])
    elif EVEN_N:
        tl.store(y_dst, out, mask=m_mask[:, None])
    else:
        tl.store(y_dst, out, mask=m_mask[:, None] & n_mask[None, :])
    if not EARLY_PDL:
        pdl_trigger(USE_PDL)


def _tile_splitk_fits(M: int, N: int, split_k: int) -> bool:
    return split_k <= 1 or (split_k * M * N <= _WS_FLOATS)


def _launch_tile(x, w, s, y, cfg, *, fp16_mma=None, evict_w=None, split_k=None):
    bm, bn, bk, warps, stages = cfg[1:6]
    use_evict_w = evict_w if evict_w is not None else (bool(cfg[6]) if len(cfg) >= 7 else evict_w_enabled())
    use_fp16_mma = fp16_mma if fp16_mma is not None else (bool(cfg[7]) if len(cfg) >= 8 else fp16_mma_enabled())
    req_split_k = int(split_k) if split_k is not None else (int(cfg[8]) if len(cfg) >= 9 else 1)
    M, K = x.shape
    N = w.shape[0]
    use_pdl = wide_pdl_enabled()
    use_v36 = v36_enabled()
    use_v55 = v55_enabled()
    eff_split_k = min(max(1, req_split_k), max(1, triton.cdiv(K, bk)))
    if eff_split_k > 1 and not _tile_splitk_fits(M, N, eff_split_k):
        eff_split_k = 1
    if eff_split_k == 1:
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        # Empirical SM120 Cold-L2 A/B: keep EARLY_PDL=False on SPLIT_K==1 and multi-wave
        # grids so dependent CTAs never steal SM occupancy from active GEMM waves.
        # Enable unmasked EVEN_N epilogue when N is an exact multiple of BLOCK_N (removes
        # n_mask + tl.minimum predication on every aligned Venus/Qwen4 linear).
        even_n = bool(use_v55 and (N % bn == 0))
        _w8a16_mtile_kernel[grid](
            x, w, s, y, y, M, N, K, x.stride(0), w.stride(0), y.stride(0), 0,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, EVEN_K=K % bk == 0,
            USE_PDL=use_pdl, FP16_MMA=use_fp16_mma, EVICT_W=use_evict_w, EVEN_M=M % bm == 0,
            SPLIT_K=1, EVEN_N=even_n, EARLY_PDL=False,
            launch_pdl=use_pdl, num_warps=warps, num_stages=stages,
        )
    else:
        from quasar.kernels import w8a16_gemv as g

        ws, _ = _scratch(x.device, g._SLOT)
        stride_pk = M * N
        gm = triton.cdiv(M, bm)
        gn = triton.cdiv(N, bn)
        grid = (gm, gn, eff_split_k)
        # Single-wave Split-K (<= 188 SM120 SMs, e.g. Q38 (2560,6144,M=96) = 180 CTAs -> 1.104x):
        # all GEMM CTAs are already resident, so early PDL overlaps reduce launch + scale preload
        # with zero SM-slot contention; multi-wave (>188 CTAs, e.g. (2048,4096,M=128) = 512 CTAs)
        # keeps EARLY_PDL=False to avoid wave-2 occupancy regression.
        single_wave_early_pdl = bool(use_v36 and (gm * gn * eff_split_k <= 188))
        even_n = bool(single_wave_early_pdl and (N % bn == 0))
        _w8a16_mtile_kernel[grid](
            x, w, s, y, ws, M, N, K, x.stride(0), w.stride(0), y.stride(0), stride_pk,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, EVEN_K=K % bk == 0,
            USE_PDL=use_pdl, FP16_MMA=use_fp16_mma, EVICT_W=use_evict_w, EVEN_M=M % bm == 0,
            SPLIT_K=eff_split_k, EVEN_N=even_n, EARLY_PDL=single_wave_early_pdl,
            launch_pdl=use_pdl, num_warps=warps, num_stages=stages,
        )
        red_bm = 16 if M >= 64 else 8
        red_bn = 64
        red_grid = (triton.cdiv(M, red_bm), triton.cdiv(N, red_bn))
        _splitk_reduce_kernel[red_grid](
            ws, s, y, M, N, stride_pk, y.stride(0),
            SPLIT_K=eff_split_k, BLOCK_M=red_bm, BLOCK_N=red_bn,
            EVEN_M=M % red_bm == 0, EVEN_N=N % red_bn == 0,
            USE_PDL=use_pdl, EARLY_PDL=False,
            launch_pdl=use_pdl, num_warps=4, num_stages=2,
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


def _splitk_fits(N, cfg, M=None):
    bn, bk, splits, warps, stages = cfg[1:6]
    m_pad = int(cfg[6]) if len(cfg) >= 7 else (max(16, triton.next_power_of_2(M)) if M is not None else 64)
    nb = triton.cdiv(N, bn)
    return splits == 1 or (nb <= _WS_COUNTERS and nb * splits * m_pad * bn <= _WS_FLOATS)


def _launch_splitk(x, w, s, y, cfg, *, fp16_mma=None):
    from quasar.kernels import w8a16_gemv as g

    bn, bk, splits, warps, stages = cfg[1:6]
    M, K = x.shape
    N = w.shape[0]
    m_pad = int(cfg[6]) if len(cfg) >= 7 else max(16, triton.next_power_of_2(M))
    use_fp16_mma = fp16_mma if fp16_mma is not None else (bool(cfg[7]) if len(cfg) >= 8 else fp16_mma_enabled())
    use_pdl = wide_pdl_enabled()
    assert M <= m_pad and _splitk_fits(N, cfg, M)
    ws, cnt = _scratch(x.device, g._SLOT)
    g._w8a16_gemv_kernel[(triton.cdiv(N, bn), splits)](
        x, w, s, y, y, ws, cnt, x, x, M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1), y.stride(0), y.stride(1), y.stride(0),
        x.stride(0), 0.0,
        SPLIT_N=0, PER_CHANNEL=True, BLOCK_N=bn, BLOCK_K=bk, M_PAD=m_pad, SPLITS=splits,
        EVEN_K=K % bk == 0, W_KN=False, USE_DOT=True, USE_PDL=use_pdl, SEG_NB0=0, NORM_G=0,
        NORM_SIGMOID=False, FP16_MMA=use_fp16_mma, launch_pdl=use_pdl, num_warps=warps, num_stages=stages,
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
# tile cfg:   ("tile", BLOCK_M, BLOCK_N, BLOCK_K, warps, stages[, evict_w[, fp16_mma[, split_k]]])
# splitk cfg: ("splitk", BLOCK_N, BLOCK_K, SPLITS, warps, stages[, M_PAD[, fp16_mma]])
TUNED = {
    # Qwen3.8 Flash-Next / Agent-Venus-125B (H=2560) target head, FR-Spec hot head & Dynamic FR-Spec (99,328)
    (248320, 2560, 32): ("tile", 32, 128, 256, 8, 3, True, False),  # 414.3 us vs 434.7 us (1.05x Cold-L2, exact W8A16)
    (248320, 2560, 48): ("tile", 16, 64, 256, 4, 3, True, True),    # 442.4 us vs 456.7 us (1.03x tile_f16, exact W8A16)
    (248320, 2560, 64): ("tile", 64, 128, 128, 8, 3, True, False),  # 446.8 us vs 463.2 us (1.04x Cold-L2, exact W8A16)
    (248320, 2560, 96): ("tile", 32, 128, 128, 8, 3),               # 481.5 us (exact W8A16 for target logits KL)
    (248320, 2560, 128): ("tile", 64, 256, 128, 4, 2, False, False),  # 538.5 us vs 601.9 us (1.12x BN=256, exact W8A16)
    (98304, 2560, 32): ("tile", 32, 64, 256, 4, 2, False, True),  # 178.2 us vs 184.3 us (1.03x tile_f16)
    (98304, 2560, 48): ("tile", 64, 128, 128, 8, 3),
    (98304, 2560, 64): ("fp8tc",),                            # 202.8 us vs 208.9 us W8A16 (1.03x 1-pass)
    (98304, 2560, 96): ("fp8tc",),                            # 216.1 us vs 350.2 us W8A16 (1.62x!)
    (98304, 2560, 128): ("fp8tc",),                           # 216.1 us vs 395.3 us W8A16 (1.83x!)
    (99328, 2560, 32): ("tile", 32, 64, 256, 4, 2, False, True),  # 178.2 us vs 184.3 us (1.03x tile_f16)
    (99328, 2560, 48): ("tile", 64, 128, 128, 8, 3),          # 196.6 us (1.74x bf16, 1.29x prev)
    (99328, 2560, 64): ("fp8tc",),                            # 202.8 us vs 208.9 us W8A16 (1.03x 1-pass)
    (99328, 2560, 96): ("fp8tc",),                            # 216.1 us vs 350.2 us W8A16 (1.62x!)
    (99328, 2560, 128): ("fp8tc",),                           # 216.1 us vs 395.3 us W8A16 (1.83x!)
    # Qwen3.8 Flash-Next (H=2560) dense backbone & DFlash2 draft (200 MB cold-L2 swept, v0.31.0 Wave 1B)
    (2560, 6144, 32): ("splitk", 64, 256, 4, 8, 3, 32),       # GDN out_proj / attn o_proj  18.4 us
    (2560, 6144, 48): ("tile", 16, 64, 128, 4, 3, True, True, 3),   # 18.4 us vs 22.5 us (1.22x tile_sk3 x 48L!)
    (2560, 6144, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3), # 18.4 us vs 22.5 us (1.22x tile_sk3 x 48L!)
    (2560, 6144, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3), # 20.5 us vs 26.6 us (1.30x tile_sk3 x 48L!)
    (2560, 6144, 128): ("tile", 32, 128, 128, 4, 3, True, False, 4), # 19.0 us vs 20.1 us GraphSpan (1.06x x 48L!)
    (16384, 2560, 32): ("tile", 32, 128, 256, 8, 3),          # GDN in_proj_qkvz            34.8 us (1.88x bf16)
    (16384, 2560, 48): ("tile", 32, 64, 128, 4, 3, False, True),  # 36.9 us vs 38.9 us (1.06x FP16-MMA x 36L)
    (16384, 2560, 64): ("tile", 32, 64, 128, 4, 3, False, True),  # 36.9 us vs 38.9 us (1.06x FP16-MMA x 36L)
    (16384, 2560, 96): ("fp8tc",),                            #                             41.0 us vs 52.3 us W8A16 (1.28x x 36L!)
    (16384, 2560, 128): ("fp8tc",),                           #                             41.0 us vs 53.2 us W8A16 (1.30x x 36L!)
    (13312, 2560, 32): ("tile", 32, 128, 256, 8, 3),          # attention qkv               30.7 us (2.07x bf16)
    (13312, 2560, 48): ("tile", 16, 128, 256, 4, 2, True, True),  # 30.7 us vs 32.8 us (1.07x tile_f16 x 12L)
    (13312, 2560, 64): ("tile", 32, 64, 128, 4, 3),               # 32.8 us (1.69x bf16)
    (13312, 2560, 96): ("tile", 32, 128, 128, 4, 3, True, False), # 29.9 us vs 31.0 us GraphSpan (1.04x x 12L)
    (13312, 2560, 128): ("fp8tc",),                           #                             37.9 us vs 51.2 us W8A16 (1.35x x 12L!)
    # Agent-Venus-125B QSA o_proj (2560x3072 x 12L; previously untuned 80-CTA fallback!)
    (2560, 3072, 32): ("tile", 32, 64, 128, 4, 4, False, True, 4),  # 160 CTAs single-wave early PDL, zero M-split, FP16-MMA
    (2560, 3072, 48): ("tile", 16, 64, 128, 4, 4, False, True, 3),  # 360 CTAs (1.91 waves), FP16-MMA
    (2560, 3072, 64): ("tile", 32, 128, 128, 4, 4, False, True, 4), # 160 CTAs single-wave early PDL, FP16-MMA
    (2560, 3072, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3), # 180 CTAs single-wave early PDL, FP16-MMA
    (2560, 3072, 128): ("tile", 32, 128, 128, 4, 3, True, True, 4), # 320 CTAs, FP16-MMA
    # Agent-Venus-125B Cold-L2 swept shapes: GDN in_proj_ba (96x2560 x 36L, 1.60-1.94x), QSA index_q_proj (512x2560 x 12L, 1.45-1.85x), MTP fc (2560x5120 x 1L, 1.72-2.09x)
    (96, 2560, 32): ("splitk", 16, 256, 10, 4, 3, 32, True),        # in_proj_ba (36L): 6.15 us vs 11.93 us fallback (1.94x!)
    (96, 2560, 48): ("splitk", 16, 256, 8, 4, 3, 64, False),        # in_proj_ba (36L): 7.50 us vs 12.28 us fallback (1.64x!)
    (96, 2560, 64): ("splitk", 16, 128, 10, 4, 3, 64, False),       # in_proj_ba (36L): 7.71 us vs 12.31 us fallback (1.60x!)
    (96, 2560, 96): ("tile", 32, 16, 128, 4, 3, False, True, 8),    # in_proj_ba (36L): 144 CTAs 1-wave early PDL, EVEN_N
    (96, 2560, 128): ("tile", 32, 32, 128, 4, 3, False, True, 8),   # in_proj_ba (36L): 96 CTAs 1-wave early PDL, EVEN_N
    (512, 2560, 32): ("splitk", 16, 128, 8, 4, 3, 32, True),        # index_q_proj (12L): 8.11 us vs 13.06 us fallback (1.61x!)
    (512, 2560, 48): ("splitk", 16, 256, 4, 4, 3, 64, True),        # index_q_proj (12L): 8.61 us vs 13.19 us fallback (1.53x!)
    (512, 2560, 64): ("splitk", 16, 128, 8, 4, 3, 64, True),        # index_q_proj (12L): 9.45 us vs 13.69 us fallback (1.45x!)
    (512, 2560, 96): ("tile", 32, 64, 256, 8, 3, False, True, 4),   # index_q_proj (12L): 96 CTAs 1-wave early PDL, EVEN_N
    (512, 2560, 128): ("tile", 32, 64, 256, 8, 4, False, True, 4),  # index_q_proj (12L): 128 CTAs 1-wave early PDL, EVEN_N
    (2560, 5120, 32): ("tile", 32, 64, 128, 8, 3, False, True, 4),  # mtp_fc (1L): 16.27 us vs 32.77 us fallback (2.01x!)
    (2560, 5120, 48): ("tile", 16, 128, 128, 4, 4, False, True, 3), # mtp_fc (1L): 16.28 us vs 34.01 us fallback (2.09x!)
    (2560, 5120, 64): ("tile", 32, 128, 128, 4, 4, False, True, 4), # mtp_fc (1L): 16.81 us vs 34.43 us fallback (2.05x!)
    (2560, 5120, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3), # mtp_fc (1L): 180 CTAs 1-wave early PDL, FP16-MMA
    (2560, 5120, 128): ("tile", 32, 128, 128, 4, 3, True, True, 4), # mtp_fc (1L): 320 CTAs, FP16-MMA
    (10240, 2560, 32): ("tile", 16, 64, 128, 8, 4, False, True),  # Qwen3.8 aux proj 24.6 us vs 26.6 us (1.08x tile_f16)
    (10240, 2560, 48): ("tile", 32, 128, 256, 8, 3),          #                             26.6 us
    (10240, 2560, 64): ("tile", 32, 128, 256, 8, 3),          #                             26.6 us
    (10240, 2560, 96): ("fp8tc",),                            #                             29.7 us vs 32.8 us (1.10x)
    (10240, 2560, 128): ("fp8tc",),                           #                             28.7 us vs 31.7 us (1.11x)
    # Qwen3.8 DFlash2 0056 FP8 qkv_proj (6144x2560, 200 MB cold-L2 swept v0.24.0 Wave 3)
    (6144, 2560, 32): ("tile", 16, 32, 256, 4, 3, False, True),   # draft qkv_proj 18.4 us vs 20.5 us (1.11x FP16-MMA)
    (6144, 2560, 48): ("tile", 16, 64, 256, 4, 3, False, True),   #                18.4 us vs 20.5 us (1.11x FP16-MMA)
    (6144, 2560, 64): ("tile", 32, 128, 256, 8, 3),           #                             20.5 us (1.30x prev)
    (6144, 2560, 96): ("tile", 32, 128, 256, 8, 3),           #                             20.5 us (1.40x prev)
    (6144, 2560, 128): ("fp8tc",),                            #                             23.6 us (1.22x prev)
    (2560, 2560, 32): ("splitk", 64, 128, 4, 8, 3, 32, True),     # Qwen3.8 square proj 12.3 us vs 14.3 us (1.17x splitk_f16)
    (2560, 2560, 48): ("tile", 16, 64, 256, 4, 4, False, True),   #                     12.3 us vs 16.4 us (1.33x tile_f16)
    (2560, 2560, 64): ("tile", 32, 64, 128, 8, 4, False, True, 4), #                    12.3 us vs 14.3 us (1.17x tile_sk4)
    (2560, 2560, 96): ("tile", 32, 64, 256, 8, 4, False, True),   #                     14.3 us vs 16.4 us (1.14x tile_f16)
    (2560, 2560, 128): ("tile", 32, 128, 128, 4, 3, True, True, 4), #                   14.3 us vs 18.4 us (1.29x tile_sk4)
    (640, 2560, 32): ("splitk", 16, 128, 8, 4, 3, 32, True),      # DF/shared narrow    8.2 us vs 10.2 us (1.25x splitk_f16)
    (640, 2560, 48): ("tile", 16, 32, 256, 4, 4, False, True, 3), #                     8.2 us vs 10.2 us (1.25x tile_sk3)
    (640, 2560, 64): ("splitk", 16, 128, 4, 4, 3, 64),        #                             10.2 us
    (640, 2560, 96): ("tile", 16, 32, 256, 4, 4, False, True),    #                     10.2 us vs 12.3 us (1.20x tile_f16)
    (640, 2560, 128): ("tile", 16, 32, 256, 4, 4, True, True),    #                     10.2 us vs 12.3 us (1.20x tile_f16)
    (1280, 2560, 32): ("splitk", 16, 256, 4, 4, 3, 32, True),     # shared-expert gate_up 10.2 us vs 12.3 us (1.20x splitk_f16 x 48L)
    (1280, 2560, 48): ("tile", 16, 128, 256, 4, 3, False, True, 4), #                     10.2 us vs 12.3 us (1.20x tile_sk4 x 48L)
    (1280, 2560, 64): ("tile", 16, 64, 128, 4, 4, False, True, 4),  #                     10.2 us vs 12.3 us (1.20x tile_sk4 x 48L)
    (1280, 2560, 96): ("tile", 32, 128, 128, 4, 4, True, True, 4),  #                     12.3 us vs 14.3 us (1.17x tile_sk4 x 48L)
    (1280, 2560, 128): ("tile", 32, 64, 128, 4, 3, True, True, 4),  #                     12.3 us vs 14.3 us (1.17x tile_sk4 x 48L)
    (2560, 640, 32): ("tile", 16, 32, 256, 4, 3),                 # shared-expert down           8.2 us
    (2560, 640, 48): ("tile", 16, 64, 256, 4, 3),                 #                              8.2 us vs 10.2 us (1.25x x 48L!)
    (2560, 640, 64): ("tile", 16, 64, 256, 8, 3, False, True),    # 8.2 us vs 10.2 us (1.25x FP16-MMA x 48L!)
    (2560, 640, 96): ("tile", 32, 64, 128, 8, 4, True, True),     # 8.2 us vs 10.2 us (1.25x tile_f16 x 48L!)
    (2560, 640, 128): ("tile", 16, 32, 128, 4, 3),            #                             10.2 us
    # Qwen3.8 DFlash2 5-layer draft backbone (H=2560, I=7680, o_proj=4096, fc=12800)
    (2560, 4096, 32): ("splitk", 64, 128, 4, 8, 4, 32, True),     # draft o_proj 14.3 us vs 16.4 us (1.15x splitk_f16)
    (2560, 4096, 48): ("tile", 32, 64, 128, 8, 4, True, True, 4), #              15.4 us vs 20.5 us (1.33x tile_sk4)
    (2560, 4096, 64): ("tile", 32, 128, 128, 8, 4, True, True, 4), #             14.3 us vs 20.5 us (1.43x tile_sk4)
    (2560, 4096, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3), #            16.4 us vs 22.5 us (1.38x tile_sk3)
    (2560, 4096, 128): ("tile", 32, 64, 256, 8, 4, False, True),  #              20.5 us vs 22.5 us (1.10x tile_f16)
    (2560, 7680, 32): ("splitk", 64, 256, 4, 8, 3, 32),       # draft down_proj             20.5 us
    (2560, 7680, 48): ("tile", 16, 128, 256, 4, 3, True, True, 3),  # 22.5 us vs 26.6 us (1.18x tile_sk3)
    (2560, 7680, 64): ("tile", 16, 128, 128, 4, 3, True, True, 4),  # 22.5 us vs 26.6 us (1.18x tile_sk4)
    (2560, 7680, 96): ("tile", 32, 128, 256, 4, 3, False, True, 3), # 24.6 us vs 32.8 us (1.33x tile_sk3)
    (2560, 7680, 128): ("tile", 32, 128, 128, 4, 3, False, True, 4), # 28.7 us vs 34.8 us (1.21x tile_sk4)
    (2560, 12800, 32): ("splitk", 64, 256, 4, 8, 3, 32, True),      # draft fc 30.7 us vs 32.7 us (1.07x splitk_f16)
    (2560, 12800, 48): ("tile", 32, 128, 128, 4, 4, False, True, 4), #         30.7 us vs 36.9 us (1.20x tile_sk4)
    (2560, 12800, 64): ("tile", 16, 128, 128, 4, 3, True, True, 4),  #         32.8 us vs 36.9 us (1.12x tile_sk4)
    (2560, 12800, 96): ("tile", 32, 128, 256, 4, 3, False, True, 3), #         34.8 us vs 51.2 us (1.47x tile_sk3)
    (2560, 12800, 128): ("tile", 32, 128, 128, 4, 3, False, True, 4), #        41.0 us vs 57.4 us (1.40x tile_sk4)
    (15360, 2560, 32): ("tile", 32, 128, 256, 8, 3),              # draft gate_up_proj          34.8 us (1.94x bf16)
    (15360, 2560, 48): ("tile", 16, 128, 256, 8, 2, True, True),  # 32.8 us vs 34.8 us (1.06x FP16-MMA)
    (15360, 2560, 64): ("tile", 32, 64, 128, 4, 3),               # 36.9 us (2.06x bf16, 1.44x prev)
    (15360, 2560, 96): ("tile", 32, 128, 128, 4, 3, True, True),  # 34.8 us vs 38.9 us (1.12x FP16-MMA)
    (15360, 2560, 128): ("fp8tc",),                           #                             ~39 us vs 53.3 us W8A16
    # Qwen4-35B-A3B (hs=2048, shared_inter=512, gdn_v=4096, q_heads=16*256=4096; 208 MiB Cold-L2 swept SM120)
    (248320, 2048, 32): ("tile", 32, 128, 256, 8, 3, True, False),  # target lm_head 341.0 us vs 361.0 us Cold-L2 (1.06x, exact W8A16)
    (248320, 2048, 48): ("tile", 16, 64, 256, 4, 3),
    (248320, 2048, 64): ("tile", 64, 128, 128, 8, 3, True, False),  # target lm_head 357.3 us vs 375.0 us Cold-L2 (1.05x, exact W8A16)
    (248320, 2048, 96): ("tile", 32, 128, 128, 4, 3, True, True), # 708.6 us vs 743.5 us (1.05x tile_f16, exact W8A16)
    (248320, 2048, 128): ("tile", 64, 128, 64, 4, 3),         # 557.1 us (exact W8A16)
    (98304, 2048, 32): ("tile", 32, 128, 128, 4, 2, False, True), # FR-Spec hot head 143.4 us vs 149.5 us (1.04x tile_f16)
    (98304, 2048, 48): ("tile", 32, 128, 128, 4, 2, True, True),  #                  149.5 us vs 165.9 us (1.11x tile_f16)
    (98304, 2048, 64): ("tile", 32, 128, 256, 8, 3),
    (98304, 2048, 96): ("fp8tc",),                            # 167.9 us vs 290.8 us W8A16 (1.73x!)
    (98304, 2048, 128): ("fp8tc",),                           # 176.2 us vs 378.9 us W8A16 (2.15x!)
    (99328, 2048, 32): ("tile", 32, 128, 128, 4, 2, False, True), # 96K+1024 FR-Spec 143.4 us vs 149.5 us (1.04x tile_f16)
    (99328, 2048, 48): ("tile", 32, 128, 128, 4, 2, True, True),  #                  149.5 us vs 165.9 us (1.11x tile_f16)
    (99328, 2048, 64): ("tile", 32, 128, 256, 8, 3),
    (99328, 2048, 96): ("fp8tc",),                            # 167.9 us vs 290.8 us W8A16 (1.73x!)
    (99328, 2048, 128): ("fp8tc",),                           # 176.2 us vs 378.9 us W8A16 (2.15x!)
    (2048, 4096, 32): ("tile", 16, 128, 128, 4, 4, False, True, 4), # GDN out_proj / o_proj 12.3 us vs 16.4 us (1.33x tile_sk4 x 40L!)
    (2048, 4096, 48): ("tile", 16, 128, 128, 8, 4, False, True, 3), #                       14.3 us vs 16.4 us (1.14x tile_sk3 x 40L!)
    (2048, 4096, 64): ("tile", 16, 128, 128, 4, 3, True, True, 4),  #                       14.3 us vs 20.5 us (1.43x tile_sk4 x 40L!)
    (2048, 4096, 96): ("tile", 32, 64, 128, 4, 4, True, False, 3),  # 10.1 us vs 11.9 us RG / 12.3 vs 14.3 us 1G (1.17x x 40L!)
    (2048, 4096, 128): ("tile", 32, 64, 128, 4, 3, True, False, 4), # 15.9 us vs 17.5 us CUPTI / 12.4 vs 13.3 us RG (1.10x x 40L!)
    (12288, 2048, 32): ("tile", 32, 128, 128, 8, 4, False, True),   # GDN in_proj_qkvz 24.6 us vs 28.7 us (1.17x tile_f16 x 30L!)
    (12288, 2048, 48): ("tile", 16, 64, 128, 4, 3, False, True),    #                  24.6 us vs 26.6 us (1.08x tile_f16 x 30L!)
    (12288, 2048, 64): ("tile", 32, 64, 128, 4, 3),
    (12288, 2048, 96): ("tile", 32, 128, 128, 4, 3, True, False),   # 20.9 us vs 23.4 us RG / 23.3 vs 24.8 us 1G (1.12x x 30L!)
    (12288, 2048, 128): ("fp8tc",),                           # 29.7 us vs 41.0 us W8A16 (1.38x x 30L!)
    (9216, 2048, 32): ("tile", 32, 128, 256, 8, 3),           # attention qkv
    (9216, 2048, 48): ("tile", 32, 128, 256, 8, 3),           # 20.5 us vs 26.6 us (1.30x x 10L!)
    (9216, 2048, 64): ("tile", 32, 128, 256, 8, 3),           # 20.5 us vs 28.7 us (1.40x x 10L!)
    (9216, 2048, 96): ("fp8tc",),                             # 23.6 us vs 28.7 us W8A16 (1.22x x 10L!)
    (9216, 2048, 128): ("fp8tc",),                            # 24.6 us vs 30.7 us W8A16 (1.25x x 10L!)
    # Qwen4-35B DFlash2 0056 FP8 qkv_proj & flat_kv (2560x2048, 200 MB cold-L2 swept v0.31.0 Wave 1B)
    (2560, 2048, 32): ("tile", 16, 32, 256, 4, 4, False, True, 2),  # draft qkv/flat_kv 10.2 us vs 14.3 us (1.40x tile_sk2)
    (2560, 2048, 48): ("tile", 32, 64, 128, 8, 4, True, True, 4),   #                   10.2 us vs 14.3 us (1.40x tile_sk4)
    (2560, 2048, 64): ("tile", 16, 32, 256, 4, 4, False, True),     #                   12.3 us vs 14.3 us (1.17x tile_f16)
    (2560, 2048, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3), #                   12.3 us vs 16.4 us (1.33x tile_sk3)
    (2560, 2048, 128): ("tile", 32, 64, 256, 4, 4, False, True),    #                   14.3 us vs 16.4 us (1.14x tile_f16)
    (1024, 2048, 32): ("tile", 16, 64, 256, 8, 3, True, True, 4),   # shared-expert gate_up 8.2 us vs 10.2 us (1.25x tile_sk4 x 40L)
    (1024, 2048, 48): ("tile", 32, 64, 256, 8, 4, True, True, 4),   #                       8.2 us vs 10.2 us (1.25x tile_sk4 x 40L)
    (1024, 2048, 64): ("tile", 16, 32, 256, 4, 4, False, True),     # 10.2 us vs 12.3 us (1.20x FP16-MMA x 40L!)
    (1024, 2048, 96): ("tile", 16, 64, 256, 4, 4, False, True),     # 10.2 us vs 12.3 us (1.20x tile_f16 x 40L!)
    (1024, 2048, 128): ("tile", 32, 64, 256, 4, 4, False, True, 2), # 10.2 us vs 12.3 us (1.20x tile_sk2 x 40L!)
    (2048, 512, 32): ("tile", 16, 32, 256, 4, 3),             # shared-expert down
    (2048, 512, 48): ("tile", 16, 32, 256, 4, 3),             #  8.2 us vs 10.2 us (1.25x x 40L!)
    (2048, 512, 64): ("tile", 16, 32, 128, 4, 3),
    (2048, 512, 96): ("tile", 16, 64, 256, 4, 3),             #  8.2 us vs 10.2 us (1.25x x 40L!)
    (2048, 512, 128): ("tile", 32, 64, 256, 4, 3),            #  8.2 us vs 10.2 us (1.25x x 40L!)
    # Qwen4-35B DFlash2 5-layer draft backbone (200 MB cold-L2 swept v0.31.0 Wave 1B)
    (2048, 6144, 32): ("splitk", 64, 256, 4, 8, 3, 32, True),       # draft down_proj 16.4 us vs 18.4 us (1.12x splitk_f16)
    (2048, 6144, 48): ("tile", 16, 64, 128, 4, 4, False, True, 3),  #                 16.4 us vs 24.6 us (1.50x tile_sk3)
    (2048, 6144, 64): ("tile", 32, 128, 128, 4, 4, False, True, 4), #                 16.4 us vs 24.6 us (1.50x tile_sk4)
    (2048, 6144, 96): ("tile", 32, 128, 128, 8, 4, True, True, 3),  #                 18.4 us vs 30.7 us (1.67x tile_sk3)
    (2048, 6144, 128): ("tile", 32, 128, 128, 4, 3, False, True, 4), #                22.5 us vs 32.8 us (1.46x tile_sk4)
    (2048, 2048, 32): ("splitk", 64, 256, 4, 8, 3, 32),             # draft o_proj / PLE val 10.2 us
    (2048, 2048, 48): ("tile", 16, 64, 128, 4, 3, False, True, 4),  #                        10.2 us vs 12.3 us (1.20x tile_sk4)
    (2048, 2048, 64): ("tile", 32, 64, 128, 8, 4, False, True, 4),  #                        10.2 us vs 14.3 us (1.40x tile_sk4)
    (2048, 2048, 96): ("tile", 32, 64, 256, 8, 4, False, True),     #                        12.3 us vs 14.3 us (1.17x tile_f16 x 40L!)
    (2048, 2048, 128): ("tile", 32, 64, 256, 8, 4, False, True),    #                        12.3 us vs 16.4 us (1.33x tile_f16 x 40L!)
    # Qwen4-35B PLE key_proj (8192x2048 x 40L) & QSA index_qk_proj (640/512x2048 x 10L) (v0.32.0 Wave 3)
    (8192, 2048, 32): ("tile", 16, 64, 256, 8, 3, False, True),     # PLE key_proj           18.4 us vs 22.5 us (1.22x x 40L!)
    (8192, 2048, 48): ("tile", 16, 64, 128, 4, 3, False, True),     #                        20.5 us vs 22.5 us (1.10x x 40L!)
    (8192, 2048, 64): ("tile", 32, 128, 128, 8, 4, True, False),    #                        13.5 us vs 15.5 us RG / 15.3 vs 16.4 us 1G (1.15x x 40L!)
    (8192, 2048, 96): ("fp8tc",),                                   #                        21.5 us vs 26.6 us (1.24x x 40L!)
    (8192, 2048, 128): ("fp8tc",),                                  #                        22.5 us vs 24.6 us (1.09x x 40L!)
    (640, 2048, 32): ("tile", 16, 32, 128, 4, 4, False, True, 3),   # index_qk_proj 640       8.2 us vs 14.3 us (1.75x x 10L!)
    (640, 2048, 48): ("tile", 16, 32, 128, 4, 4, False, True, 4),   #                         8.2 us vs 14.3 us (1.75x x 10L!)
    (640, 2048, 64): ("tile", 16, 64, 256, 4, 3, False, True, 4),   #                         8.2 us vs 14.3 us (1.75x x 10L!)
    (640, 2048, 96): ("tile", 32, 64, 256, 8, 4, False, True, 4),   #                        10.2 us vs 16.4 us (1.60x x 10L!)
    (640, 2048, 128): ("tile", 32, 32, 128, 4, 4, False, True, 3),  #                        10.2 us vs 14.4 us (1.40x x 10L!)
    (512, 2048, 32): ("splitk", 16, 256, 4, 4, 3, 32, True),        # index_q_proj 512        8.2 us vs 12.3 us (1.50x)
    (512, 2048, 48): ("tile", 16, 32, 128, 4, 4, False, True, 4),   #                         8.2 us vs 14.3 us (1.75x)
    (512, 2048, 64): ("tile", 16, 32, 128, 4, 4, False, True, 4),   #                         8.2 us vs 14.3 us (1.75x)
    (512, 2048, 96): ("tile", 32, 64, 256, 8, 3, False, True, 4),   #                         8.2 us vs 14.3 us (1.75x)
    (512, 2048, 128): ("tile", 32, 64, 256, 8, 4, False, True, 4),  #                        10.2 us vs 14.3 us (1.40x)
    (2048, 10240, 32): ("splitk", 64, 256, 4, 8, 3, 32),            # draft fc        22.5 us
    (2048, 10240, 48): ("tile", 16, 128, 256, 4, 3, True, True, 3), #                 22.5 us vs 34.8 us (1.54x tile_sk3)
    (2048, 10240, 64): ("tile", 32, 128, 256, 4, 3, True, True, 4), #                 24.5 us vs 36.9 us (1.50x tile_sk4)
    (2048, 10240, 96): ("tile", 32, 128, 256, 4, 3, True, True, 3), #                 26.6 us vs 47.1 us (1.77x tile_sk3)
    (2048, 10240, 128): ("tile", 32, 64, 128, 8, 3, False, True, 4), #                32.8 us vs 51.2 us (1.56x tile_sk4)
    # Qwen4-Next Day-1 readiness (H=3072, 200 MB cold-L2 swept v0.31.0 Wave 1B: 1.38x-1.59x step speedup!)
    (3072, 6144, 32): ("splitk", 64, 256, 2, 8, 4, 32, True),       # out_proj 6k     20.5 us vs 45.1 us (2.20x splitk_f16)
    (3072, 6144, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3), #                 20.5 us vs 45.1 us (2.20x tile_sk3)
    (3072, 6144, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3), #                 20.5 us vs 45.1 us (2.20x tile_sk3)
    (3072, 6144, 96): ("tile", 32, 128, 128, 4, 4, False, True, 2), #                 24.6 us vs 47.1 us (1.92x tile_sk2)
    (3072, 6144, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3), #                28.7 us vs 49.1 us (1.71x tile_sk3)
    (3072, 8192, 32): ("splitk", 64, 256, 2, 8, 4, 32, True),       # out_proj 8k     24.6 us vs 49.1 us (2.00x splitk_f16)
    (3072, 8192, 48): ("tile", 16, 128, 128, 4, 4, False, True, 2), #                 24.6 us vs 51.2 us (2.08x tile_sk2)
    (3072, 8192, 64): ("tile", 32, 64, 128, 8, 4, False, True, 3),  #                 26.6 us vs 51.2 us (1.92x tile_sk3)
    (3072, 8192, 96): ("tile", 32, 128, 128, 4, 4, False, True, 2), #                 30.7 us vs 53.2 us (1.73x tile_sk2)
    (3072, 8192, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3), #                36.9 us vs 61.5 us (1.67x tile_sk3)
    (20480, 3072, 32): ("tile", 16, 128, 256, 4, 2, False, True),   # in_proj_qkvz    49.1 us vs 51.2 us (1.04x tile_f16)
    (20480, 3072, 48): ("tile", 32, 128, 128, 4, 3, True, True),    #                 51.2 us vs 65.5 us (1.28x tile_f16)
    (20480, 3072, 64): ("tile", 32, 128, 256, 4, 2, False, True),   #                 53.2 us vs 63.5 us (1.19x tile_f16)
    (20480, 3072, 96): ("fp8tc",),                                  #                 55.3 us vs 67.6 us (1.22x fp8tc)
    (20480, 3072, 128): ("fp8tc",),                                 #                 57.3 us vs 94.2 us (1.64x fp8tc)
    (16384, 3072, 32): ("tile", 16, 64, 256, 4, 2, False, True),    # attn_qkv        41.0 us vs 43.0 us (1.05x tile_f16)
    (16384, 3072, 48): ("fp8tc",),                                  #                 44.1 us vs 53.3 us (1.21x fp8tc)
    (16384, 3072, 64): ("fp8tc",),                                  #                 45.1 us vs 67.7 us (1.50x fp8tc)
    (16384, 3072, 96): ("fp8tc",),                                  #                 49.1 us vs 75.8 us (1.54x fp8tc)
    (16384, 3072, 128): ("fp8tc",),                                 #                 48.2 us vs 86.0 us (1.79x fp8tc)
    (1536, 3072, 32): ("tile", 16, 32, 256, 4, 3, False, True, 3),  # sh_gate_up      10.2 us vs 20.5 us (2.00x tile_sk3)
    (1536, 3072, 48): ("tile", 16, 64, 128, 4, 4, False, True, 4),  #                 10.2 us vs 20.5 us (2.00x tile_sk4)
    (1536, 3072, 64): ("tile", 16, 64, 128, 4, 4, False, True, 3),  #                 12.3 us vs 22.5 us (1.83x tile_sk3)
    (1536, 3072, 96): ("tile", 32, 64, 128, 4, 3, True, True, 4),   #                 12.3 us vs 22.5 us (1.83x tile_sk4)
    (1536, 3072, 128): ("tile", 32, 64, 128, 8, 4, False, True, 3), #                 14.3 us vs 24.6 us (1.71x tile_sk3)
    (3072, 768, 32): ("splitk", 64, 128, 2, 8, 4, 32, True),        # sh_down          8.2 us vs 10.2 us (1.25x splitk_f16)
    (3072, 768, 48): ("tile", 16, 64, 256, 4, 4, True, True),       #                  8.2 us vs 12.3 us (1.50x tile_f16)
    (3072, 768, 64): ("tile", 16, 64, 128, 4, 3),                   # Cold-L2 pruned -> generic winner
    (3072, 768, 96): ("tile", 16, 32, 128, 4, 4, True, True),       #                 10.2 us vs 12.3 us (1.20x tile_f16)
    (3072, 768, 128): ("tile", 32, 64, 128, 4, 3),                  # Cold-L2 pruned -> generic winner
    (248320, 3072, 32): ("tile", 32, 128, 256, 8, 3, False, True),  # lm_head M<=32   (exact W8A16 FP16-MMA)
    (248320, 3072, 48): ("tile", 64, 128, 128, 8, 3, False, True),  # lm_head        649.2 us vs 882.7 us (1.36x tile_f16)
    (248320, 3072, 64): ("tile", 64, 128, 128, 8, 3, False, True),  #                686.1 us vs 1134.6 us (1.65x tile_f16)
    (248320, 3072, 96): ("tile", 32, 128, 128, 4, 3, False, True),  #               1071.1 us vs 1230.9 us (1.15x tile_f16)
    (248320, 3072, 128): ("tile", 64, 128, 128, 8, 3, False, True), #               1247.3 us vs 1603.6 us (1.29x tile_f16)
    (98304, 3072, 32): ("tile", 32, 128, 128, 4, 2, False, True),   # frspec 96K M<=32 (FP16-MMA)
    (98304, 3072, 48): ("fp8tc",),                                  # frspec 96K     243.7 us vs 303.1 us (1.24x fp8tc)
    (98304, 3072, 64): ("fp8tc",),                                  #                245.8 us vs 434.2 us (1.77x fp8tc)
    (98304, 3072, 96): ("fp8tc",),                                  #                251.9 us vs 475.2 us (1.89x fp8tc)
    (98304, 3072, 128): ("fp8tc",),                                 #                258.1 us vs 623.6 us (2.42x fp8tc)
    (99328, 3072, 32): ("tile", 32, 128, 128, 4, 2, False, True),   # frspec 96K+1K M<=32 (FP16-MMA)
    (99328, 3072, 48): ("fp8tc",),                                  # frspec 96K+1K  243.7 us vs 303.1 us (1.24x fp8tc)
    (99328, 3072, 64): ("fp8tc",),                                  #                245.8 us vs 434.2 us (1.77x fp8tc)
    (99328, 3072, 96): ("fp8tc",),                                  #                251.9 us vs 475.2 us (1.89x fp8tc)
    (99328, 3072, 128): ("fp8tc",),                                 #                258.1 us vs 623.6 us (2.42x fp8tc)
    # Qwen4-Next PLE key_proj/value_proj & index_qk_proj (v0.32.0 Wave 3: -1.95 ms/step Day-0!)
    (12288, 3072, 32): ("tile", 32, 64, 128, 8, 4, False, True),    # PLE key_proj    32.8 us vs 34.8 us (1.06x)
    (12288, 3072, 48): ("tile", 16, 64, 128, 4, 3),                 # Cold-L2 pruned -> generic winner
    (12288, 3072, 64): ("fp8tc",),                                  #                 36.9 us vs 49.2 us (1.34x)
    (12288, 3072, 96): ("tile", 32, 128, 128, 4, 3, False, True),   #                 40.0 us vs 55.4 us (1.39x)
    (12288, 3072, 128): ("fp8tc",),                                 #                 42.0 us vs 69.7 us (1.66x)
    (3072, 3072, 32): ("tile", 16, 64, 256, 4, 4, True, True),      # PLE val_proj    14.3 us vs 24.6 us (1.71x)
    (3072, 3072, 48): ("tile", 16, 64, 256, 4, 4, True, True),      #                 14.3 us vs 24.6 us (1.71x)
    (3072, 3072, 64): ("tile", 32, 128, 128, 8, 4, False, True, 3), #                 14.3 us vs 24.6 us (1.71x)
    (3072, 3072, 96): ("tile", 32, 64, 256, 8, 4, False, True),     #                 16.4 us vs 26.6 us (1.62x)
    (3072, 3072, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3),#                 18.4 us vs 26.6 us (1.44x)
    (640, 3072, 32): ("splitk", 16, 256, 8, 4, 3, 32, True),        # index_qk_proj    8.2 us vs 16.4 us (2.00x)
    (640, 3072, 48): ("tile", 16, 64, 256, 8, 4, False, True, 4),   #                  8.2 us vs 18.4 us (2.25x)
    (640, 3072, 64): ("tile", 32, 64, 256, 4, 3, False, True, 4),   #                 10.2 us vs 18.4 us (1.80x)
    (640, 3072, 96): ("tile", 32, 64, 128, 8, 4, False, True, 4),   #                 10.2 us vs 18.4 us (1.80x)
    (640, 3072, 128): ("tile", 32, 64, 128, 8, 4, False, True, 4),  #                 10.2 us vs 20.5 us (2.00x)
    # Day-0 H=3072 additional MoE/Attn/Draft/Indexer shapes (v0.34.0 Wave 3B)
    (13312, 3072, 32): ("tile", 16, 64, 256, 4, 2, False, True),    # attn_qkv (24H*256 + 2KV*256)
    (13312, 3072, 48): ("tile", 16, 64, 128, 4, 3),
    (13312, 3072, 64): ("fp8tc",),
    (13312, 3072, 96): ("fp8tc",),
    (13312, 3072, 128): ("fp8tc",),
    (512, 3072, 32): ("splitk", 16, 256, 8, 4, 3, 32, True),        # index_q_proj 512
    (512, 3072, 48): ("tile", 16, 32, 128, 4, 4, False, True, 4),
    (512, 3072, 64): ("tile", 16, 32, 128, 4, 4, False, True, 4),
    (512, 3072, 96): ("tile", 32, 64, 128, 8, 4, False, True, 4),
    (512, 3072, 128): ("tile", 32, 64, 128, 8, 4, False, True, 4),
    (1280, 3072, 32): ("tile", 16, 32, 256, 4, 3, False, True, 3),  # sh_gate_up (I=640)
    (1280, 3072, 48): ("tile", 16, 64, 128, 4, 4, False, True, 4),
    (1280, 3072, 64): ("tile", 16, 64, 128, 4, 4, False, True, 3),
    (1280, 3072, 96): ("tile", 32, 64, 128, 4, 3, True, True, 4),
    (1280, 3072, 128): ("tile", 32, 64, 128, 8, 4, False, True, 3),
    (3072, 640, 32): ("tile", 16, 64, 128, 4, 4, False, True),      # sh_down (I=640, EVEN_K @ BK=128)
    (3072, 640, 48): ("tile", 16, 64, 128, 4, 4, True, True),
    (3072, 640, 64): ("tile", 16, 64, 128, 4, 4, False, True),
    (3072, 640, 96): ("tile", 32, 64, 128, 8, 4, True, True),
    (3072, 640, 128): ("tile", 32, 64, 128, 4, 4, False, True),
    (2048, 3072, 32): ("tile", 16, 64, 256, 4, 3, False, True, 3),  # sh_gate_up (I=1024)
    (2048, 3072, 48): ("tile", 16, 64, 128, 4, 4, False, True, 4),
    (2048, 3072, 64): ("tile", 16, 64, 128, 4, 4, False, True, 3),
    (2048, 3072, 96): ("tile", 32, 64, 128, 4, 3, True, True, 4),
    (2048, 3072, 128): ("tile", 32, 64, 128, 8, 4, False, True, 3),
    (3072, 1024, 32): ("splitk", 64, 128, 2, 8, 4, 32, True),       # sh_down (I=1024)
    (3072, 1024, 48): ("tile", 16, 64, 256, 4, 4, True, True),
    (3072, 1024, 64): ("tile", 16, 64, 128, 4, 3),
    (3072, 1024, 96): ("tile", 32, 64, 256, 4, 4, True, True),
    (3072, 1024, 128): ("tile", 32, 64, 128, 4, 3),
    (6144, 3072, 32): ("tile", 16, 64, 256, 4, 3, False, True),     # draft qkv_proj
    (6144, 3072, 48): ("tile", 16, 64, 256, 4, 3, False, True),
    (6144, 3072, 64): ("tile", 16, 64, 128, 4, 3),
    (6144, 3072, 96): ("tile", 32, 128, 128, 4, 3, False, True),
    (6144, 3072, 128): ("fp8tc",),
    (3072, 4096, 32): ("splitk", 64, 256, 2, 8, 4, 32, True),       # draft o_proj
    (3072, 4096, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3),
    (3072, 4096, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (3072, 4096, 96): ("tile", 32, 128, 128, 4, 4, False, True, 2),
    (3072, 4096, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3),
    (18432, 3072, 32): ("tile", 16, 128, 256, 4, 2, False, True),   # draft gate_up (I_d=9216)
    (18432, 3072, 48): ("fp8tc",),
    (18432, 3072, 64): ("fp8tc",),
    (18432, 3072, 96): ("fp8tc",),
    (18432, 3072, 128): ("fp8tc",),
    (3072, 9216, 32): ("splitk", 64, 256, 2, 8, 4, 32, True),       # draft down_proj (I_d=9216)
    (3072, 9216, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3),
    (3072, 9216, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (3072, 9216, 96): ("tile", 32, 128, 128, 4, 4, False, True, 2),
    (3072, 9216, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3),
    (3072, 15360, 32): ("splitk", 64, 256, 4, 8, 3, 32, True),      # draft fc (5L * 3072)
    (3072, 15360, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3),
    (3072, 15360, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (3072, 15360, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (3072, 15360, 128): ("tile", 32, 128, 128, 4, 3, False, True, 4),
    # Day-0 H=4096 readiness (SM120 FP16-MMA + Zero-Atomic Split-K + 1-pass FP8TC, v0.34.0 Wave 3B)
    (24576, 4096, 32): ("tile", 16, 64, 128, 4, 3),                 # GDN in_proj_qkvz (HK=32, HV=64) Cold-L2 pruned
    (24576, 4096, 48): ("tile", 16, 64, 128, 4, 3),
    (24576, 4096, 64): ("fp8tc",),
    (24576, 4096, 96): ("fp8tc",),
    (24576, 4096, 128): ("fp8tc",),
    (20480, 4096, 32): ("tile", 16, 64, 128, 4, 3),                 # GDN in_proj_qkvz (HK=16, HV=64) Cold-L2 pruned
    (20480, 4096, 48): ("fp8tc",),
    (20480, 4096, 64): ("fp8tc",),
    (20480, 4096, 96): ("fp8tc",),
    (20480, 4096, 128): ("fp8tc",),
    (18432, 4096, 32): ("tile", 16, 128, 256, 4, 2, False, True),   # attn_qkv (32H*256 + 4KV*256)
    (18432, 4096, 48): ("fp8tc",),
    (18432, 4096, 64): ("fp8tc",),
    (18432, 4096, 96): ("fp8tc",),
    (18432, 4096, 128): ("fp8tc",),
    (17408, 4096, 32): ("tile", 16, 128, 256, 4, 2, False, True),   # attn_qkv (32H*256 + 2KV*256)
    (17408, 4096, 48): ("fp8tc",),
    (17408, 4096, 64): ("fp8tc",),
    (17408, 4096, 96): ("fp8tc",),
    (17408, 4096, 128): ("fp8tc",),
    (16384, 4096, 32): ("tile", 16, 64, 128, 4, 3),                 # PLE key_proj (4*4096) / qkv Cold-L2 pruned
    (16384, 4096, 48): ("fp8tc",),
    (16384, 4096, 64): ("fp8tc",),
    (16384, 4096, 96): ("fp8tc",),
    (16384, 4096, 128): ("fp8tc",),
    (12288, 4096, 32): ("tile", 16, 64, 128, 4, 3),                 # std QKV / KDA qkv Cold-L2 pruned
    (12288, 4096, 48): ("tile", 16, 64, 128, 4, 3),
    (12288, 4096, 64): ("fp8tc",),
    (12288, 4096, 96): ("fp8tc",),
    (12288, 4096, 128): ("fp8tc",),
    (8192, 4096, 32): ("tile", 16, 64, 256, 4, 3, False, True),     # draft qkv / 2*H
    (8192, 4096, 48): ("tile", 16, 64, 128, 4, 3, False, True),
    (8192, 4096, 64): ("tile", 16, 64, 128, 4, 3),
    (8192, 4096, 96): ("fp8tc",),
    (8192, 4096, 128): ("fp8tc",),
    (4096, 8192, 32): ("splitk", 64, 256, 4, 8, 4, 32, True),       # GDN out_proj (HV=64) / o_proj (32*256)
    (4096, 8192, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3),
    (4096, 8192, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (4096, 8192, 96): ("tile", 32, 128, 128, 4, 4, False, True, 2),
    (4096, 8192, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3),
    (4096, 6144, 32): ("splitk", 64, 256, 4, 8, 4, 32, True),       # GDN out_proj (HV=48)
    (4096, 6144, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3),
    (4096, 6144, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (4096, 6144, 96): ("tile", 32, 128, 128, 4, 4, False, True, 2),
    (4096, 6144, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3),
    (4096, 4096, 32): ("splitk", 64, 256, 2, 8, 4, 32, True),       # PLE val_proj / square / draft o_proj
    (4096, 4096, 48): ("tile", 16, 64, 256, 4, 4, True, True),
    (4096, 4096, 64): ("tile", 32, 128, 128, 8, 4, False, True, 3),
    (4096, 4096, 96): ("tile", 32, 64, 256, 8, 4, False, True),
    (4096, 4096, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3),
    (4096, 12288, 32): ("splitk", 64, 256, 4, 8, 3, 32, True),      # draft down_proj (I_d=12288)
    (4096, 12288, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3),
    (4096, 12288, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (4096, 12288, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (4096, 12288, 128): ("tile", 32, 128, 128, 4, 3, False, True, 3),
    (4096, 16384, 32): ("splitk", 64, 256, 4, 8, 3, 32, True),      # draft fc (4L * 4096)
    (4096, 16384, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3),
    (4096, 16384, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (4096, 16384, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (4096, 16384, 128): ("tile", 32, 128, 128, 4, 3, False, True, 4),
    (4096, 20480, 32): ("splitk", 64, 256, 4, 8, 3, 32, True),      # draft fc (5L * 4096)
    (4096, 20480, 48): ("tile", 16, 128, 128, 4, 3, False, True, 3),
    (4096, 20480, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (4096, 20480, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3),
    (4096, 20480, 128): ("tile", 32, 128, 128, 4, 3, False, True, 4),
    # Note: (2048, 4096) [H=4096 sh_gate_up I=1024] is already Cold-L2 tuned above (Qwen4-35B out_proj).
    (1536, 4096, 32): ("tile", 16, 32, 256, 4, 3, False, True, 3),  # sh_gate_up (I=768)
    (1536, 4096, 48): ("tile", 16, 64, 128, 4, 4, False, True, 4),
    (1536, 4096, 64): ("tile", 16, 64, 128, 4, 4, False, True, 3),
    (1536, 4096, 96): ("tile", 32, 64, 128, 4, 3, True, True, 4),
    (1536, 4096, 128): ("tile", 32, 64, 128, 8, 4, False, True, 3),
    (1280, 4096, 32): ("tile", 16, 32, 256, 4, 3, False, True, 3),  # sh_gate_up (I=640)
    (1280, 4096, 48): ("tile", 16, 64, 128, 4, 4, False, True, 4),
    (1280, 4096, 64): ("tile", 16, 64, 128, 4, 4, False, True, 3),
    (1280, 4096, 96): ("tile", 32, 64, 128, 4, 3, True, True, 4),
    (1280, 4096, 128): ("tile", 32, 64, 128, 8, 4, False, True, 3),
    (4096, 1024, 32): ("splitk", 64, 128, 2, 8, 4, 32, True),       # sh_down (I=1024)
    (4096, 1024, 48): ("tile", 16, 64, 256, 4, 4, True, True),
    (4096, 1024, 64): ("tile", 16, 64, 128, 4, 3),
    (4096, 1024, 96): ("tile", 32, 64, 128, 4, 3),
    (4096, 1024, 128): ("tile", 32, 64, 128, 4, 3),
    (4096, 768, 32): ("splitk", 64, 128, 2, 8, 4, 32, True),        # sh_down (I=768)
    (4096, 768, 48): ("tile", 16, 64, 128, 4, 3),
    (4096, 768, 64): ("tile", 16, 64, 128, 4, 3),
    (4096, 768, 96): ("tile", 32, 64, 128, 4, 3),
    (4096, 768, 128): ("tile", 32, 64, 128, 4, 3),
    (4096, 640, 32): ("tile", 16, 64, 128, 4, 4, False, True),      # sh_down (I=640, EVEN_K @ BK=128)
    (4096, 640, 48): ("tile", 16, 64, 128, 4, 4, True, True),
    (4096, 640, 64): ("tile", 16, 64, 128, 4, 4, False, True),
    (4096, 640, 96): ("tile", 32, 64, 128, 8, 4, True, True),
    (4096, 640, 128): ("tile", 32, 64, 128, 4, 4, False, True),
    (640, 4096, 32): ("splitk", 16, 256, 8, 4, 3, 32, True),        # index_qk_proj 640
    (640, 4096, 48): ("tile", 16, 64, 256, 8, 4, False, True, 4),
    (640, 4096, 64): ("tile", 32, 64, 256, 4, 3, False, True, 4),
    (640, 4096, 96): ("tile", 32, 64, 128, 8, 4, False, True, 4),
    (640, 4096, 128): ("tile", 32, 64, 128, 8, 4, False, True, 4),
    (512, 4096, 32): ("splitk", 16, 256, 8, 4, 3, 32, True),        # index_q_proj 512
    (512, 4096, 48): ("tile", 16, 32, 128, 4, 4, False, True, 4),
    (512, 4096, 64): ("tile", 16, 32, 128, 4, 4, False, True, 4),
    (512, 4096, 96): ("tile", 32, 64, 128, 8, 4, False, True, 4),
    (512, 4096, 128): ("tile", 32, 64, 128, 8, 4, False, True, 4),
    (248320, 4096, 32): ("tile", 32, 128, 256, 8, 3, False, True),  # target lm_head (exact W8A16 FP16-MMA)
    (248320, 4096, 48): ("tile", 64, 128, 128, 8, 3, False, True),
    (248320, 4096, 64): ("tile", 64, 128, 128, 8, 3, False, True),
    (248320, 4096, 96): ("tile", 32, 128, 128, 4, 3, False, True),
    (248320, 4096, 128): ("tile", 64, 128, 128, 8, 3, False, True),
    (98304, 4096, 32): ("tile", 32, 128, 128, 4, 2, False, True),   # frspec 96K
    (98304, 4096, 48): ("fp8tc",),
    (98304, 4096, 64): ("fp8tc",),
    (98304, 4096, 96): ("fp8tc",),
    (98304, 4096, 128): ("fp8tc",),
    (99328, 4096, 32): ("tile", 32, 128, 128, 4, 2, False, True),   # frspec 96K+1K
    (99328, 4096, 48): ("fp8tc",),
    (99328, 4096, 64): ("fp8tc",),
    (99328, 4096, 96): ("fp8tc",),
    (99328, 4096, 128): ("fp8tc",),
    # Mistral 5 Nano / NemoChonk-Nano-95B (H=3072, vocab=262144; 208 MiB Cold-L2 swept on SM120)
    (18528, 3072, 32): ("tile", 32, 128, 256, 4, 3),               # gdp_in_proj M=24/32 43.0 us (1.05x base, 1.95x-2.24x BF16)
    (18528, 3072, 48): ("tile", 32, 128, 256, 4, 2),               # gdp_in_proj M=48    45.1 us (1.27x base, 1.82x BF16)
    (18528, 3072, 64): ("tile", 64, 128, 128, 8, 4, False, True),  # gdp_in_proj M=64    45.1 us (1.27x base, 1.82x BF16)
    (18528, 3072, 96): ("fp8tc",),                                 # gdp_in_proj M=96    49.2 us (1.25x base, 1.75x BF16)
    (18528, 3072, 128): ("fp8tc",),                                # gdp_in_proj M=128   50.9 us (1.93x base, 1.73x BF16)
    (3072, 1536, 32): ("tile", 16, 64, 256, 4, 4, False, True),    # gdp_out_proj M=24/32 8.2 us (1.50x-1.75x base, 2.00x-2.25x BF16)
    (3072, 1536, 48): ("tile", 16, 64, 256, 4, 4, False, True),    # gdp_out_proj M=48    8.2 us (1.50x base, 1.75x BF16)
    (3072, 1536, 64): ("tile", 16, 64, 128, 4, 3, False, True, 2), # gdp_out_proj M=64   10.2 us (1.20x base, 1.20x BF16)
    (3072, 1536, 96): ("tile", 32, 64, 256, 4, 4, False, True),    # gdp_out_proj M=96   10.2 us (1.20x base, 1.80x BF16)
    (3072, 1536, 128): ("tile", 16, 64, 128, 4, 3, True, True),    # gdp_out_proj M=128  12.3 us (1.17x base, 1.33x BF16)
    (262144, 3072, 32): ("tile", 32, 128, 128, 4, 2, True, True),  # lm_head M=32       534.6 us (1.05x base, 2.12x BF16, exact W8A16)
    (262144, 3072, 48): ("fp8tc",),                                # lm_head M=48       586.1 us (1.44x base, 2.87x BF16, cos=0.99965)
    (262144, 3072, 64): ("fp8tc",),                                # lm_head M=64       594.0 us (1.82x base, 2.87x BF16, cos=0.99965)
    (262144, 3072, 96): ("fp8tc",),                                # lm_head M=96       606.7 us (2.01x base, 2.93x BF16, cos=0.99965)
    (262144, 3072, 128): ("fp8tc",),                               # lm_head M=128      621.6 us (2.54x base, 1.95x BF16, cos=0.99965)
}


# Quasar v0.36.0 SM120 FP16-MMA + evict_first winners (208 MiB Cold-L2 Graph-PDL A/B pruned:
# keeps ONLY empirically proven >= 1.02x winners; all neutral & <1.00x entries pruned).
# Gated by QUASAR_WIDE_GEMM_V36=1 (default on) so QUASAR_WIDE_GEMM_V36=0 gives a clean 1-flag
# killswitch back to v0.35.0. Together with single-wave Split-K early PDL on (2560, 6144, 96)
# (1.104x x 48L), gives 10 proven >= 1.02x winners with zero regressions.
TUNED_V36 = {
    # Qwen4-35B-A3B (H=2048): 208 MiB Cold-L2 verified winners (zero regressions)
    (248320, 2048, 128): ("tile", 64, 256, 128, 4, 2, False, True), # 439.2 us vs 487.8 us Cold-L2 (1.11x BN=256, exact W8A16)
    (2048, 512, 96): ("tile", 16, 64, 256, 4, 3, False, True),      # 1.297x-1.328x (40L shared_down!)
    # Day-0 H=3072
    (12288, 3072, 48): ("tile", 16, 64, 128, 4, 3, False, True),     # 1.067x (PLE key_proj)
    (3072, 1024, 64): ("tile", 16, 64, 128, 4, 3, False, True),      # 1.200x-1.201x (sh_down I=1024)
    # Day-0 H=4096
    (24576, 4096, 48): ("tile", 16, 64, 128, 4, 3, False, True),     # 1.026x-1.048x (GDN in_proj_qkvz)
    (20480, 4096, 32): ("tile", 16, 64, 128, 4, 3, True, True),      # 1.001x-1.031x (GDN in_proj_qkvz)
    (8192, 4096, 64): ("tile", 16, 64, 128, 4, 3, False, True),      # 1.013x-1.128x (draft qkv / 2*H)
}


# Quasar v0.55/v0.56 SM120 188-SM wave-aligned upgrades (208 MiB Cold-L2 A/B pruned:
# keeps ONLY strictly proven >= 1.07x winners; all neutral / < 1.00x entries pruned).
# Gated by QUASAR_WIDE_GEMM_V55=1 (default on; set 0 for clean A/B).
TUNED_V55 = {
    # Agent-Venus-125B (H=2560): out_proj M=64 single-wave SK4 (20.22 -> 18.18 us, 1.11x x 36L).
    (2560, 6144, 64): ("tile", 32, 128, 128, 4, 4, False, True, 4),
    # Agent-Venus-125B (H=2560): sh_gate_up M=64 (11.06 -> 10.33 us, 1.07x x 48L) & sh_down M=32 (8.18 -> 7.63 us, 1.07x x 48L).
    (1280, 2560, 64): ("tile", 16, 128, 128, 4, 4, False, True, 4),
    (2560, 640, 32): ("tile", 16, 64, 256, 4, 4, False, False, 1),
    # Qwen4-35B (H=2048): attn_qkv M=32 2x SM fill + FP16-MMA (20.48 -> 18.50 us, 1.11x x 10L).
    (9216, 2048, 32): ("tile", 32, 64, 128, 4, 3, True, True),
}


@functools.lru_cache(maxsize=512)
def _plan_cached(M: int, N: int, K: int, use_v36: bool, use_v55: bool, use_fp8tc: bool):
    mb = m_bucket(M)

    def _lookup(bucket: int):
        if use_v55:
            c = TUNED_V55.get((N, K, bucket))
            if c is not None:
                return c
        if use_v36:
            c = TUNED_V36.get((N, K, bucket))
            if c is not None:
                return c
        return TUNED.get((N, K, bucket))

    cfg = _lookup(mb)
    if cfg is None:
        if mb == 48:
            cfg = _lookup(64)
        elif mb == 96:
            cfg = _lookup(128) or _lookup(64)
        elif mb == 128:
            cfg = _lookup(96) or _lookup(64)
    if cfg is not None:
        if cfg[0] == "fp8tc" and (not use_fp8tc or (M % 16 != 0) or (N % 16 != 0) or (K % 16 != 0)):
            return ("tile", 32 if M > 64 else 16, 128, 128, 8, 3)
        # For M > 64 (e.g. DFlash2 block_size=8 at C12/C16: M=96..128), splitk's
        # static scratch only sizes up to M_PAD=64, so fall back to scratch-free tile.
        if M > 64 and cfg[0] == "splitk":
            return ("tile", 32, 64, 256 if (K % 256 == 0 and K >= 2048) else 128, 4, 3)
        return cfg
    # untuned shape: the scratch-free tile family with a generic tile
    return ("tile", 32 if M > 64 else 16, 64, 128, 4, 3)


def plan(M: int, N: int, K: int):
    return _plan_cached(M, N, K, v36_enabled(), v55_enabled(), fp8tc_enabled())


def supported(x, w, scale) -> bool:
    return (
        x.dim() == 2 and MIN_M <= x.shape[0] <= MAX_M and x.dtype is torch.bfloat16 and x.stride(1) == 1
        and w.dim() == 2 and w.dtype is torch.float8_e4m3fn and w.stride(1) == 1 and w.shape[1] == x.shape[1]
        and scale.dtype is torch.float32 and scale.numel() == w.shape[0] and scale.is_contiguous()
        and x.device == w.device
        and plan(x.shape[0], w.shape[0], w.shape[1])[0] != "off"
    )


_SEEN = set()


def w8a16_gemv_wide(x, w, scale, cfg=None, out=None, tag="?", out_dtype=None):
    """x [M, K] bf16 (17 <= M <= 128); w fp8 [N, K] K-contiguous; scale fp32 [N] -> bf16/fp32 [M, N]."""
    M, K = x.shape
    N = w.shape[0]
    s = scale.reshape(-1)
    eff_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else torch.bfloat16)
    if cfg is None:
        cfg = plan(M, N, K)
        key = (tag, N, K, M)
        if key not in _SEEN:
            _SEEN.add(key)
            import logging

            logging.getLogger(__name__).info("hillclimb %s wide W8A16: N=%d K=%d M=%d cfg=%s", tag, N, K, M, cfg)
    if cfg[0] == "fp8tc":
        return _launch_fp8tc(x, w, s, out, out_dtype=eff_dtype)
    y = out if out is not None else torch.empty((M, N), dtype=eff_dtype, device=x.device)
    if cfg[0] == "tile":
        _launch_tile(x, w, s, y, cfg)
    else:
        _launch_splitk(x, w, s, y, cfg)
    return y


# ----------------------------------------------------------------------------------------------
# Startup prewarm (eliminates cold-boot mid-request Triton JIT stalls on eager M=17..128)
# ----------------------------------------------------------------------------------------------
_PREWARMED_SHAPES: set[tuple] = set()


def prewarm_enabled() -> bool:
    return os.environ.get("QUASAR_WIDE_GEMM_PREWARM", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def skip_cached_prewarm_enabled() -> bool:
    """Return True when warm /cache restarts may skip redundant Triton prewarm loops."""
    return os.environ.get("QUASAR_SKIP_CACHED_PREWARM", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _resolve_prewarm_cache_paths() -> tuple[str | None, str | None]:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    triton_dir = os.environ.get("TRITON_CACHE_DIR", "").strip()
    if xdg:
        return xdg, (triton_dir or os.path.join(xdg, "triton"))
    if triton_dir:
        return os.path.dirname(triton_dir.rstrip(os.sep)) or None, triton_dir
    return None, None


def _triton_cache_nonempty(triton_dir: str | None) -> bool:
    if not triton_dir or not os.path.isdir(triton_dir):
        return False
    try:
        with os.scandir(triton_dir) as it:
            return next(it, None) is not None
    except OSError:
        return False


def _prewarm_marker_path(device, tag: str = "") -> str | None:
    cache_root, _ = _resolve_prewarm_cache_paths()
    if not cache_root:
        return None
    try:
        maj, minor = torch.cuda.get_device_capability(device)
        sm = f"sm{maj}{minor}"
    except Exception:
        sm = "sm_unknown"
    cuda_ver = str(getattr(torch.version, "cuda", None) or "nocuda").replace(".", "_")
    try:
        from quasar import __version__ as _qver
    except Exception:
        _qver = "unknown"
    safe_ver = str(_qver).replace("/", "_").replace(" ", "_")
    safe_tag = f"_{tag}" if tag else ""
    return os.path.join(
        cache_root, f"quasar_prewarm_{sm}_{cuda_ver}_{safe_ver}{safe_tag}.ok"
    )


def is_prewarm_cache_valid(device, tag: str = "", *, fingerprint: str = "") -> bool:
    """Return True if a versioned prewarm marker exists and the Triton cache is non-empty."""
    if not skip_cached_prewarm_enabled():
        return False
    _, triton_dir = _resolve_prewarm_cache_paths()
    if not _triton_cache_nonempty(triton_dir):
        return False
    marker = _prewarm_marker_path(device, tag)
    if not marker or not os.path.isfile(marker):
        return False
    try:
        import json

        with open(marker, encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("triton") != str(getattr(triton, "__version__", "")):
            return False
        if fingerprint and meta.get("fingerprint") != fingerprint:
            return False
        return True
    except Exception:
        return False


def mark_prewarm_cache_valid(
    device, tag: str = "", *, fingerprint: str = ""
) -> str | None:
    """Atomically write a versioned prewarm completion marker under XDG_CACHE_HOME."""
    marker = _prewarm_marker_path(device, tag)
    if not marker:
        return None
    try:
        import json

        os.makedirs(os.path.dirname(marker), exist_ok=True)
        payload = {
            "triton": str(getattr(triton, "__version__", "")),
            "cuda": str(getattr(torch.version, "cuda", None) or ""),
            "fingerprint": fingerprint,
        }
        tmp = f"{marker}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, sort_keys=True)
        os.replace(tmp, marker)
        return marker
    except Exception:
        return None


def collect_model_specializations(hidden_size: int, *, shapes=None) -> dict[str, set]:
    """Collect the exact deduplicated set of reachable Triton specializations for a model.

    Matches all unique ``(N, K)`` shapes in ``TUNED`` where ``K == hidden_size``
    or ``N == hidden_size`` (or exact ``(N, K)`` pairs when ``shapes`` is
    provided) and resolves every ``M in [MIN_M, MAX_M]`` through ``plan(M, N, K)``
    so cross-bucket fallbacks (e.g. ``mb=96 -> 64``), non-div16 ``fp8tc``
    fallbacks, and untuned generic fallback tiles are 100% covered.
    """
    hs = int(hidden_size or 0)
    if shapes is not None:
        nk_pairs = sorted({(int(n), int(k)) for n, k in shapes})
    else:
        nk_pairs = sorted(
            {
                (N, K)
                for (N, K, _mb) in TUNED
                if hs <= 0 or K == hs or N == hs
            }
        )
    tile_specs: set[tuple] = set()
    splitk_specs: set[tuple] = set()
    reduce_specs: set[tuple] = set()
    fp8tc_specs: set[tuple] = set()

    def_evict_w = evict_w_enabled()
    def_fp16_mma = fp16_mma_enabled()
    lim_1pass = fp8tc_1pass_max_k()
    use_v36 = v36_enabled()
    use_v55 = v55_enabled()

    for N, K in nk_pairs:
        even_n_red = (N % 64 == 0)
        for m in range(MIN_M, MAX_M + 1):
            cfg = plan(m, N, K)
            fam = cfg[0]
            if fam == "tile":
                bm, bn, bk, warps, stages = cfg[1:6]
                use_evict_w = bool(cfg[6]) if len(cfg) >= 7 else def_evict_w
                use_fp16_mma = bool(cfg[7]) if len(cfg) >= 8 else def_fp16_mma
                req_sk = int(cfg[8]) if len(cfg) >= 9 else 1
                eff_sk = min(max(1, req_sk), max(1, (K + bk - 1) // bk))
                if eff_sk > 1 and not _tile_splitk_fits(m, N, eff_sk):
                    eff_sk = 1
                even_k = (K % bk == 0)
                gm = (m + bm - 1) // bm
                gn = (N + bn - 1) // bn
                early_pdl = bool(use_v36 and eff_sk > 1 and (gm * gn * eff_sk <= 188))
                even_n = bool(((eff_sk == 1 and use_v55) or early_pdl) and (N % bn == 0))
                tile_specs.add(
                    (bm, bn, bk, warps, stages, use_evict_w, use_fp16_mma, eff_sk, even_k, m % bm == 0, m % 16 == 0, even_n, early_pdl)
                )
                if eff_sk > 1:
                    red_bm = 16 if m >= 64 else 8
                    reduce_specs.add((eff_sk, red_bm, m % red_bm == 0, even_n_red, m % 16 == 0))
            elif fam == "splitk":
                bn, bk, splits, warps, stages = cfg[1:6]
                m_pad = int(cfg[6]) if len(cfg) >= 7 else max(16, 1 << (m - 1).bit_length())
                use_fp16_mma = bool(cfg[7]) if len(cfg) >= 8 else def_fp16_mma
                even_k = (K % bk == 0)
                splitk_specs.add((bn, bk, splits, warps, stages, m_pad, use_fp16_mma, even_k, m % 16 == 0))
            elif fam == "fp8tc":
                if K <= lim_1pass:
                    bk = max(128, 1 << (K - 1).bit_length())
                    w_fp8 = 16 if bk >= 16384 else (8 if bk >= 4096 else 4)
                    fp8tc_specs.add((True, bk, w_fp8))
                else:
                    fp8tc_specs.add((False, 2048, 8))

    # Generic untuned fallback in plan(): ("tile", 32 if M > 64 else 16, 64, 128, 4, 3)
    if tile_specs or splitk_specs or fp8tc_specs:
        for bm in (16, 32):
            for even_m, m_div16 in ((True, True), (False, False)):
                tile_specs.add((bm, 64, 128, 4, 3, def_evict_w, def_fp16_mma, 1, True, even_m, m_div16, use_v55, False))
        tile_specs.add((32, 64, 128, 4, 3, def_evict_w, def_fp16_mma, 1, True, False, True, use_v55, False))

    return {
        "tile": tile_specs,
        "splitk": splitk_specs,
        "reduce": reduce_specs,
        "fp8tc": fp8tc_specs,
    }


def prewarm_model_shapes(
    device,
    hidden_size: int,
    *,
    shapes=None,
    force: bool = False,
) -> dict[str, int]:
    """Prewarm unique Triton specializations of ``wide_gemm`` for ``hidden_size``.

    Since ``M, N, K`` are runtime args in ``_w8a16_mtile_kernel``,
    ``_splitk_reduce_kernel``, and ``_w8a16_gemv_kernel`` (only tile/split/even
    flags and ``M_PAD`` are ``tl.constexpr``), tiny dummy tensors (<2 MiB peak,
    immediately freed) compile the exact PTX/CUBIN needed for both graph and
    eager mixed-chunk shapes (e.g. ``M=17, 27, 34, 76, 79, 91``) at startup.

    Safe no-op on CPU, non-SM120 GPUs, active CUDA graph capture, or when
    disabled via env. Idempotent per ``(device, hidden_size, shapes, flags)``.
    """
    empty = {"tile": 0, "splitk": 0, "reduce": 0, "fp8tc": 0}
    if not force and (not prewarm_enabled() or not (j_enabled() or i_enabled())):
        return empty
    if not torch.cuda.is_available():
        return empty
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        return empty
    if torch.cuda.get_device_capability(dev) != (12, 0):
        return empty
    if torch.cuda.is_current_stream_capturing():
        return empty

    hs = int(hidden_size or 0)
    if hs <= 0 and shapes is None:
        return empty

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    shape_key = frozenset((int(n), int(k)) for n, k in shapes) if shapes is not None else None
    use_v36 = v36_enabled()
    use_v55 = v55_enabled()
    use_pdl = wide_pdl_enabled()
    dedup_key = (
        dev_idx,
        hs,
        shape_key,
        fp8tc_enabled(),
        fp16_mma_enabled(),
        evict_w_enabled(),
        fp8tc_1pass_max_k(),
        use_pdl,
        use_v36,
        use_v55,
    )
    if not force and dedup_key in _PREWARMED_SHAPES:
        return empty

    cache_tag = f"wide_hs{hs}" if shape_key is None else f"wide_hs{hs}_custom"
    cache_fp = (
        f"hs={hs}|fp8tc={int(fp8tc_enabled())}|f16={int(fp16_mma_enabled())}"
        f"|ew={int(evict_w_enabled())}|k1p={fp8tc_1pass_max_k()}"
        f"|pdl={int(use_pdl)}|v36={int(use_v36)}|v55={int(use_v55)}"
    )
    if not force and is_prewarm_cache_valid(dev, cache_tag, fingerprint=cache_fp):
        # Split-K scratch MUST still be preallocated before CUDA graph capture.
        prealloc(dev)
        _PREWARMED_SHAPES.add(dedup_key)
        import logging

        logging.getLogger(__name__).info(
            "Quasar: skipped cached wide_gemm Triton prewarm (hs=%d, marker=%s)",
            hs,
            _prewarm_marker_path(dev, cache_tag),
        )
        return empty

    specs = collect_model_specializations(hs, shapes=shapes)
    tile_specs = sorted(specs["tile"])
    splitk_specs = sorted(specs["splitk"])
    reduce_specs = sorted(specs["reduce"])
    fp8tc_specs = sorted(specs["fp8tc"])
    if not (tile_specs or splitk_specs or reduce_specs or fp8tc_specs):
        return empty

    prealloc(dev)
    ws, cnt = _scratch(dev, 0)

    # Size one tiny reusable pool (<1 MiB) covering all dummy M/N/K shapes.
    max_n = 128
    max_k = 256
    for bm, bn, bk, _w, _st, _ew, _f16, eff_sk, even_k, _em, _md16, _en, _ep in tile_specs:
        max_n = max(max_n, bn)
        kd = bk * eff_sk + (0 if even_k else (64 if bk >= 128 else 16))
        max_k = max(max_k, kd)
    for bn, bk, splits, _w, _st, _mp, _f16, even_k, _md16 in splitk_specs:
        max_n = max(max_n, bn)
        kd = bk * splits + (0 if even_k else (64 if bk >= 128 else 16))
        max_k = max(max_k, kd)
    max_n = ((max_n + 63) // 64) * 64
    max_k = ((max_k + 63) // 64) * 64
    max_m = 65

    with torch.no_grad():
        x_pool = torch.empty((max_m, max_k), dtype=torch.bfloat16, device=dev)
        w_pool = torch.empty((max_n, max_k), dtype=torch.float8_e4m3fn, device=dev)
        y_pool = torch.empty((max_m, max_n), dtype=torch.bfloat16, device=dev)
        s_pool = torch.ones((max_n,), dtype=torch.float32, device=dev)

        for bm, bn, bk, warps, stages, use_evict_w, use_fp16_mma, eff_sk, even_k, even_m, m_div16, even_n, early_pdl in tile_specs:
            if even_m:
                m_d = bm
            elif m_div16:
                m_d = 16
            else:
                m_d = 17
            n_d = max(128, bn)
            k_d = bk * eff_sk + (0 if even_k else (64 if bk >= 128 else 16))
            x = x_pool[:m_d, :k_d]
            w = w_pool[:n_d, :k_d]
            y = y_pool[:m_d, :n_d]
            s = s_pool[:n_d]
            if eff_sk == 1:
                grid = (triton.cdiv(m_d, bm), triton.cdiv(n_d, bn))
                _w8a16_mtile_kernel[grid](
                    x, w, s, y, y, m_d, n_d, k_d, x.stride(0), w.stride(0), y.stride(0), 0,
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, EVEN_K=even_k,
                    USE_PDL=use_pdl, FP16_MMA=use_fp16_mma, EVICT_W=use_evict_w, EVEN_M=even_m,
                    SPLIT_K=1, EVEN_N=even_n, EARLY_PDL=early_pdl,
                    launch_pdl=use_pdl, num_warps=warps, num_stages=stages,
                )
            else:
                stride_pk = m_d * n_d
                grid = (triton.cdiv(m_d, bm), triton.cdiv(n_d, bn), eff_sk)
                _w8a16_mtile_kernel[grid](
                    x, w, s, y, ws, m_d, n_d, k_d, x.stride(0), w.stride(0), y.stride(0), stride_pk,
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, EVEN_K=even_k,
                    USE_PDL=use_pdl, FP16_MMA=use_fp16_mma, EVICT_W=use_evict_w, EVEN_M=even_m,
                    SPLIT_K=eff_sk, EVEN_N=even_n, EARLY_PDL=early_pdl,
                    launch_pdl=use_pdl, num_warps=warps, num_stages=stages,
                )

        for eff_sk, red_bm, even_m, even_n, m_div16 in reduce_specs:
            if red_bm == 8:
                m_d = 16 if (even_m and m_div16) else (24 if even_m else 17)
            else:
                m_d = 64 if even_m else 65
            n_d = 128 if even_n else 80
            stride_pk = m_d * n_d
            y = y_pool[:m_d, :n_d]
            s = s_pool[:n_d]
            red_grid = (triton.cdiv(m_d, red_bm), triton.cdiv(n_d, 64))
            _splitk_reduce_kernel[red_grid](
                ws, s, y, m_d, n_d, stride_pk, y.stride(0),
                SPLIT_K=eff_sk, BLOCK_M=red_bm, BLOCK_N=64,
                EVEN_M=even_m, EVEN_N=even_n,
                USE_PDL=use_pdl, EARLY_PDL=False,
                launch_pdl=use_pdl, num_warps=4, num_stages=2,
            )

        if splitk_specs:
            from quasar.kernels import w8a16_gemv as g

            for bn, bk, splits, warps, stages, m_pad, use_fp16_mma, even_k, m_div16 in splitk_specs:
                m_d = m_pad if m_div16 else (m_pad - 1)
                n_d = max(128, bn)
                k_d = bk * splits + (0 if even_k else (64 if bk >= 128 else 16))
                x = x_pool[:m_d, :k_d]
                w = w_pool[:n_d, :k_d]
                y = y_pool[:m_d, :n_d]
                s = s_pool[:n_d]
                g._w8a16_gemv_kernel[(triton.cdiv(n_d, bn), splits)](
                    x, w, s, y, y, ws, cnt, x, x, m_d, n_d, k_d,
                    x.stride(0), x.stride(1), w.stride(0), w.stride(1), y.stride(0), y.stride(1), y.stride(0),
                    x.stride(0), 0.0,
                    SPLIT_N=0, PER_CHANNEL=True, BLOCK_N=bn, BLOCK_K=bk, M_PAD=m_pad, SPLITS=splits,
                    EVEN_K=even_k, W_KN=False, USE_DOT=True, USE_PDL=use_pdl, SEG_NB0=0, NORM_G=0,
                    NORM_SIGMOID=False, FP16_MMA=use_fp16_mma, launch_pdl=use_pdl, num_warps=warps, num_stages=stages,
                )

        del x_pool, w_pool, y_pool, s_pool

        for is_1pass, bk, w_fp8 in fp8tc_specs:
            m_d = 32
            k_d = bk if is_1pass else max(bk * 2, 4096)
            x_q = torch.empty((m_d, k_d), dtype=torch.bfloat16, device=dev)
            xq = torch.empty((m_d, k_d), dtype=torch.float8_e4m3fn, device=dev)
            xs = torch.empty((m_d, 1), dtype=torch.float32, device=dev)
            if is_1pass:
                _per_token_fp8_quant_1pass_kernel[(m_d,)](
                    x_q, xq, xs, m_d, k_d, x_q.stride(0),
                    BLOCK_K=bk, USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=w_fp8,
                )
            else:
                _per_token_fp8_quant_wide_kernel[(m_d,)](
                    x_q, xq, xs, m_d, k_d, x_q.stride(0),
                    BLOCK_K=bk, USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=w_fp8,
                )
            del x_q, xq, xs

    # Also prewarm eager M < 1536 HC Prefill v3 Triton branches (sk2/sk1 + quad + aux)
    # so fresh containers never hit mid-serving Triton JIT stalls on first C4/C8 traffic.
    hc_lowrank_map = {2048: 256, 2560: 320, 3072: 384, 4096: 512}
    if hs in hc_lowrank_map:
        try:
            from quasar.kernels import hc_mix_prefill as _hcp

            _hcp.prewarm(
                dev,
                hidden_size=hs,
                hc_count=4,
                hc_lowrank=hc_lowrank_map[hs],
                with_aux=True,
            )
        except Exception:
            pass

    _PREWARMED_SHAPES.add(dedup_key)
    mark_prewarm_cache_valid(dev, cache_tag, fingerprint=cache_fp)
    return {
        "tile": len(tile_specs),
        "splitk": len(splitk_specs),
        "reduce": len(reduce_specs),
        "fp8tc": len(fp8tc_specs),
    }
