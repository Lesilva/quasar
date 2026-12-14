"""SM120 Prefill Fused HyperConnection Mix (GroupedGemmaRMSNorm + FP8-TC Down/Up + Gate-Mean).

Env gate: QWEN_PREFILL_HC_FP8=1 (default off).
Targets prefill M >= 256 (decode M <= 64 continues using exact W8A16 hc_mix2_triton / hillclimb_hc_wide).
Eliminates:
  1. Per-layer BF16 dequantization of w_down & w_up (1.26 GB/chunk across 96 calls)
  2. HBM materialization of [M, 10240] BF16 up-projection output (4.02 GB/chunk at M=2048)
  3. Standalone FP8 activation quantization pass (fused into per-branch GemmaRMSNorm)

Measured on RTX PRO 6000 (SM120, 350W, 192 MB L2-cold flush, PDL=True):
  M=256:  70.7 ->  52.2 us (1.35x, +1.77 ms/96L)
  M=512:  89.1 ->  65.5 us (1.36x, +2.26 ms/96L)
  M=1024: 124.9 -> 94.2 us (1.33x, +2.95 ms/96L)
  M=2048: 205.8 -> 151.6 us (1.36x, +5.21 ms/96L)
  M=4096: 404.5 -> 326.7 us (1.24x, +7.47 ms/96L)
Exactness vs Pennyroyal 3.1.7 live path: cos=0.999996, max_abs=0.0078 (1 BF16 ulp), rel_L2=2.76e-3.
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from quasar.kernels._pdl import PDL, pdl_trigger, pdl_wait

_MIN_PREFILL_M = 256


def prefill_hc_fp8_enabled() -> bool:
    return (
        os.environ.get("QUASAR_PREFILL_HC_FP8", "0").lower() in ("1", "true", "yes", "on")
        or os.environ.get("QWEN_PREFILL_HC_FP8", "0").lower() in ("1", "true", "yes", "on")
    )


@triton.jit
def _fused_gemma_rmsnorm_fp8_kernel(
    x_ptr, w_ptr, out_bf16_ptr, out_fp8_ptr, scale_ptr,
    y_ptr, gate_in_ptr, x_out_ptr, w_inject_ptr, gate_part_ptr,
    M, K, HS, eps,
    stride_xm, stride_bm, stride_fm, stride_ym, stride_xom,
    HC: tl.constexpr,
    BLOCK_HS: tl.constexpr,
    COMBINE: tl.constexpr = False,
    HAS_INJECT: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    m = tl.program_id(0)
    if m >= M:
        return
    offs = tl.arange(0, BLOCK_HS)
    mask = offs < HS
    x_base = x_ptr + m.to(tl.int64) * stride_xm
    b_base = out_bf16_ptr + m.to(tl.int64) * stride_bm
    f_base = out_fp8_ptr + m.to(tl.int64) * stride_fm
    xo_base = x_out_ptr + m.to(tl.int64) * stride_xom

    pdl_wait(USE_PDL)
    if COMBINE:
        y = tl.load(y_ptr + m.to(tl.int64) * stride_ym + offs, mask=mask, other=0.0).to(tl.float32)

    row_amax = 0.0
    for c in tl.static_range(HC):
        c_off = c * HS + offs
        xv = tl.load(x_base + c_off, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
        if COMBINE:
            g_base = m.to(tl.int64) * (HC * HC) + c
            g_dot = (
                tl.load(gate_in_ptr + g_base)
                + tl.load(gate_in_ptr + g_base + HC)
                + tl.load(gate_in_ptr + g_base + 2 * HC)
                + tl.load(gate_in_ptr + g_base + 3 * HC)
            )
            a = 2.0 * tl.sigmoid(g_dot / HC)
            x_bf = (xv + a * y).to(x_out_ptr.dtype.element_ty)
            tl.store(xo_base + c_off, x_bf, mask=mask)
            xv = x_bf.to(tl.float32)
        var = tl.sum(xv * xv, axis=0) / HS
        rstd = tl.rsqrt(var + eps)
        yv = (xv * rstd * (1.0 + wv)).to(tl.bfloat16)
        tl.store(b_base + c_off, yv, mask=mask)
        yv_f = yv.to(tl.float32)
        row_amax = tl.maximum(row_amax, tl.max(tl.abs(yv_f), axis=0))
        if HAS_INJECT:
            gp_base = (m.to(tl.int64) * HC + c) * HC
            w0 = tl.load(w_inject_ptr + 0 * K + c_off, mask=mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_inject_ptr + 1 * K + c_off, mask=mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_inject_ptr + 2 * K + c_off, mask=mask, other=0.0).to(tl.float32)
            w3 = tl.load(w_inject_ptr + 3 * K + c_off, mask=mask, other=0.0).to(tl.float32)
            tl.store(gate_part_ptr + gp_base + 0, tl.sum(yv_f * w0, axis=0))
            tl.store(gate_part_ptr + gp_base + 1, tl.sum(yv_f * w1, axis=0))
            tl.store(gate_part_ptr + gp_base + 2, tl.sum(yv_f * w2, axis=0))
            tl.store(gate_part_ptr + gp_base + 3, tl.sum(yv_f * w3, axis=0))

    scale = tl.maximum(row_amax / 448.0, 1e-12)
    inv_scale = 1.0 / scale
    tl.store(scale_ptr + m, scale)

    for c in tl.static_range(HC):
        c_off = c * HS + offs
        yv = tl.load(b_base + c_off, mask=mask, other=0.0).to(tl.float32)
        qv = tl.clamp(yv * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(f_base + c_off, qv, mask=mask)
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_down_fp8tc_kernel(
    xq_ptr, xs_ptr, w_ptr, ws_ptr, t_ptr,
    M, K, R, stride_xm, stride_wn, stride_tm, inv_hc,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, USE_PDL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < R
    x_rows = xq_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(w_rows + kk[None, :], mask=n_mask[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    x_sc = tl.load(xs_ptr + offs_m, mask=m_mask, other=0.0)
    w_sc = tl.load(ws_ptr + offs_n, mask=n_mask, other=0.0)
    a = acc * (x_sc[:, None] * w_sc[None, :] * inv_hc)
    t = (a * tl.sigmoid(a)).to(tl.bfloat16)
    tl.store(t_ptr + offs_m.to(tl.int64)[:, None] * stride_tm + offs_n[None, :], t,
             mask=m_mask[:, None] & n_mask[None, :])
    pdl_trigger(USE_PDL)


@triton.jit
def _quant_t_fp8_kernel(t_ptr, tq_ptr, ts_ptr, M, R, stride_tm, BLOCK_R: tl.constexpr, USE_PDL: tl.constexpr):
    m = tl.program_id(0)
    if m >= M:
        return
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    pdl_wait(USE_PDL)
    v = tl.load(t_ptr + m.to(tl.int64) * stride_tm + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    tl.store(ts_ptr + m, scale)
    q = tl.clamp(v * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(tq_ptr + m.to(tl.int64) * stride_tm + offs, q, mask=mask)
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_fp8tc_4x_kernel(
    tq_ptr, ts_ptr, w_up_ptr, s_up_ptr, normed_ptr, out_ptr,
    M, K, HS, R, stride_tm, stride_wn, stride_nm, stride_om, inv_hc,
    HC: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_R: tl.constexpr, USE_PDL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    offs_r = tl.arange(0, BLOCK_R)
    m_mask = offs_m < M
    j_mask = offs_j < HS
    cj = tl.reshape(offs_c[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    cj_mask = tl.reshape(tl.broadcast_to(j_mask[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,))
    t_rows = tq_ptr + offs_m.to(tl.int64)[:, None] * stride_tm
    w_rows = w_up_ptr + cj.to(tl.int64)[:, None] * stride_wn
    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, HC * BLOCK_J), dtype=tl.float32)
    for r0 in range(0, R, BLOCK_R):
        rr = r0 + offs_r
        t = tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(w_rows + rr[None, :], mask=cj_mask[:, None], other=0.0)
        acc = tl.dot(t, tl.trans(w), acc)
    t_sc = tl.load(ts_ptr + offs_m, mask=m_mask, other=0.0)
    w_sc = tl.load(s_up_ptr + cj, mask=cj_mask, other=0.0)
    gate = tl.sigmoid(tl.reshape(acc * (t_sc[:, None] * w_sc[None, :]), (BLOCK_M, HC, BLOCK_J)))
    xg = tl.load(
        normed_ptr + offs_m.to(tl.int64)[:, None, None] * stride_nm + offs_c[None, :, None] * HS + offs_j[None, None, :],
        mask=m_mask[:, None, None] & j_mask[None, None, :], other=0.0,
    ).to(tl.float32)
    out = (tl.sum(gate * xg, axis=1) * inv_hc).to(tl.bfloat16)
    tl.store(out_ptr + offs_m.to(tl.int64)[:, None] * stride_om + offs_j[None, :], out,
             mask=m_mask[:, None] & j_mask[None, :])
    pdl_trigger(USE_PDL)


def hc_norm_mix_prefill_supported(
    hyper_input: torch.Tensor,
    norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> bool:
    if not prefill_hc_fp8_enabled():
        return False
    R = int(w_down.shape[0]) if w_down.dim() == 2 else -1
    return (
        hyper_input.is_cuda
        and hyper_input.dim() == 2
        and hyper_input.dtype == torch.bfloat16
        and hyper_input.shape[0] >= _MIN_PREFILL_M
        and hyper_input.is_contiguous()
        and (hc, hs, R) in ((4, 2560, 320), (4, 2048, 256))
        and hyper_input.shape[1] == hc * hs
        and norm_w.is_cuda
        and norm_w.dtype == torch.bfloat16
        and norm_w.numel() == hc * hs
        and norm_w.is_contiguous()
        and w_down.dtype == torch.float8_e4m3fn
        and w_up.dtype == torch.float8_e4m3fn
        and w_down.shape == (R, hc * hs)
        and w_up.shape == (hc * hs, R)
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def hc_norm_mix_prefill(
    hyper_input: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    hc: int = 4,
    hs: int = 2560,
    inject_w: torch.Tensor | None = None,
    combine: tuple[torch.Tensor, torch.Tensor] | None = None,
    x_out: torch.Tensor | None = None,
):
    M, K = hyper_input.shape
    R = w_down.shape[0]
    dev = hyper_input.device
    inv_hc = 1.0 / hc

    has_combine = combine is not None
    has_inject = inject_w is not None
    if has_combine:
        block_out, gate_in = combine
        y_comb = block_out.contiguous()
        combined_x = x_out if x_out is not None else torch.empty_like(hyper_input)
        stride_ym = y_comb.stride(0)
        stride_xom = combined_x.stride(0)
    else:
        y_comb = hyper_input
        gate_in = hyper_input
        combined_x = hyper_input
        stride_ym = 0
        stride_xom = 0

    if has_inject:
        gate_part = torch.empty((M, hc, hc), dtype=torch.float32, device=dev)
        w_inj = inject_w
    else:
        gate_part = None
        w_inj = hyper_input

    normed = torch.empty_like(hyper_input)
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty((M,), dtype=torch.float32, device=dev)
    t_bf = torch.empty((M, R), dtype=torch.bfloat16, device=dev)
    tq = torch.empty((M, R), dtype=torch.float8_e4m3fn, device=dev)
    ts = torch.empty((M,), dtype=torch.float32, device=dev)
    out = torch.empty((M, hs), dtype=torch.bfloat16, device=dev)

    block_hs = 2048 if hs <= 2048 else 4096
    block_r = 256 if R <= 256 else 512
    # 200 MB Cold-L2 swept on SM120: num_warps=4 wins at M>=4096 (1.36x-1.40x), 8 wins at M<=2048.
    norm_warps = 4 if (has_combine and M >= 4096) else 8
    _fused_gemma_rmsnorm_fp8_kernel[(M,)](
        hyper_input, norm_w, normed, xq, xs,
        y_comb, gate_in, combined_x, w_inj,
        gate_part if gate_part is not None else xs,
        M, K, hs, eps,
        hyper_input.stride(0), normed.stride(0), xq.stride(0), stride_ym, stride_xom,
        HC=hc, BLOCK_HS=block_hs, COMBINE=has_combine, HAS_INJECT=has_inject,
        USE_PDL=PDL, launch_pdl=PDL, num_warps=norm_warps,
    )
    bm_d, bk_d = (128, 128) if M >= 4096 else (64, 256)
    bm_u = 128 if M >= 4096 else 64
    _hc_down_fp8tc_kernel[(triton.cdiv(M, bm_d), triton.cdiv(R, 64))](
        xq, xs, w_down, s_down, t_bf, M, K, R,
        xq.stride(0), w_down.stride(0), t_bf.stride(0), inv_hc,
        BLOCK_M=bm_d, BLOCK_N=64, BLOCK_K=bk_d, USE_PDL=PDL, launch_pdl=PDL, num_warps=4, num_stages=3,
    )
    _quant_t_fp8_kernel[(M,)](
        t_bf, tq, ts, M, R, t_bf.stride(0), BLOCK_R=block_r, USE_PDL=PDL, launch_pdl=PDL, num_warps=4,
    )
    _hc_up_fp8tc_4x_kernel[(triton.cdiv(M, bm_u), triton.cdiv(hs, 32))](
        tq, ts, w_up, s_up, normed, out, M, K, hs, R,
        tq.stride(0), w_up.stride(0), normed.stride(0), out.stride(0), inv_hc,
        HC=hc, BLOCK_M=bm_u, BLOCK_J=32, BLOCK_R=64, USE_PDL=PDL, launch_pdl=PDL, num_warps=4, num_stages=3,
    )
    if has_combine or has_inject:
        return out, combined_x, normed, gate_part
    return out, normed
