"""SM120 Prefill Fused HyperConnection Mix v2 (Zero-`normed` Per-Branch-FP8 + Fused Blockwise Down-Quant + Exact Up-Combine).

Env gate: QUASAR_PREFILL_HC_FP8=1 / QWEN_PREFILL_HC_FP8=1 (default off).
Targets prefill M >= 256 (decode M <= 64 continues using exact W8A16 hc_mix2_triton / hillclimb_hc_wide).

v2 architecture (3 kernels, zero intermediate `normed` & `t_bf` on boundary-fusion hot path):
  1. k1 (`_fused_gemma_rmsnorm_fp8_kernel`, grid=(M * HC,), num_warps=4):
     - Single-pass per-branch Combine + GemmaRMSNorm + Per-Branch FP8 Quant + Exact FP32 Inject Dots.
     - Computes per-branch `xs[M, HC]` & `rstd[M, HC]` in registers; writes FP8 `xq[M, 4*H]` only.
     - Eliminates the 80 MB BF16 `normed` allocation, 80 MB write, and 80 MB Pass-2 re-read when
       `has_inject` or `has_combine` (boundary-fusion hot path; legacy `QUASAR_HC_BOUNDARY=0` still
       materializes `normed` with `evict_first` in a single pass with zero Pass-2 re-read).
     - Marks dead `x`/`y` loads `evict_first` on COMBINE so `x_out` + `xq` stay resident in L2.
  2. k2 (`_hc_down_fp8tc_fused_quant_kernel`, grid=(cdiv(M, bm_d), cdiv(R, 64))):
     - Full Split-N SM parallelism across 64-col low-rank tiles with exact single-accumulator
       per-branch `xs[m, c]` rescaling across the 4 branch segments (`c in 0..3`).
     - Fuses SiLU + per-64-col blockwise FP8 quantization (`tq[M, R]`, `ts[M, cdiv(R, 64)]`)
       directly into k2's epilogue, eliminating the standalone `k3` launch and `t_bf` round-trip.
  3. k3 (`_hc_up_fp8tc_4x_kernel`, grid=(cdiv(M, bm_u), cdiv(hs, 32))):
     - Pipelined FP8-TC up projection with exact per-64-col `ts[m, r_idx]` rescaling.
     - Reconstructs exact FP32 normalized branch activations from L2-resident `combined_x` +
       `rstd[M, HC]` + `norm_w[4*H]` (`cos >= 0.999997`, tighter than v1) with zero `normed` buffer.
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
    x_ptr, w_ptr, out_bf16_ptr, out_fp8_ptr, xs_ptr, rstd_ptr,
    y_ptr, gate_in_ptr, x_out_ptr, w_inject_ptr, gate_part_ptr,
    M, K, HS, eps,
    stride_xm, stride_bm, stride_fm, stride_ym, stride_xom,
    HC: tl.constexpr,
    BLOCK_HS: tl.constexpr,
    COMBINE: tl.constexpr = False,
    HAS_INJECT: tl.constexpr = False,
    WRITE_NORMED: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0)
    m = pid // HC
    c = pid % HC
    if m >= M:
        return
    m64 = m.to(tl.int64)
    offs = tl.arange(0, BLOCK_HS)
    mask = offs < HS
    c_off = c * HS + offs

    pdl_wait(USE_PDL)
    if COMBINE:
        xv = tl.load(
            x_ptr + m64 * stride_xm + c_off,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    else:
        xv = tl.load(x_ptr + m64 * stride_xm + c_off, mask=mask, other=0.0).to(tl.float32)
    wv = tl.load(w_ptr + c_off, mask=mask, other=0.0).to(tl.float32)

    if COMBINE:
        y = tl.load(
            y_ptr + m64 * stride_ym + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        g_base = m64 * (HC * HC) + c
        g_dot = (
            tl.load(gate_in_ptr + g_base)
            + tl.load(gate_in_ptr + g_base + HC)
            + tl.load(gate_in_ptr + g_base + 2 * HC)
            + tl.load(gate_in_ptr + g_base + 3 * HC)
        )
        a = 2.0 * tl.sigmoid(g_dot / HC)
        x_bf = (xv + a * y).to(x_out_ptr.dtype.element_ty)
        tl.store(x_out_ptr + m64 * stride_xom + c_off, x_bf, mask=mask)
        xv = x_bf.to(tl.float32)

    var = tl.sum(xv * xv, axis=0) / HS
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + m64 * HC + c, rstd)

    yv_f = xv * rstd * (1.0 + wv)
    if WRITE_NORMED:
        yv_bf = yv_f.to(tl.bfloat16)
        tl.store(
            out_bf16_ptr + m64 * stride_bm + c_off,
            yv_bf,
            mask=mask,
            eviction_policy="evict_first",
        )

    b_amax = tl.max(tl.abs(yv_f), axis=0)
    scale = tl.maximum(b_amax / 448.0, 1e-12)
    tl.store(xs_ptr + m64 * HC + c, scale)
    qv = tl.clamp(yv_f * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + m64 * stride_fm + c_off, qv, mask=mask)

    if HAS_INJECT:
        yv_inj = yv_f.to(tl.bfloat16).to(tl.float32)
        gp_base = (m64 * HC + c) * HC
        for o in tl.static_range(HC):
            wo = tl.load(w_inject_ptr + o * K + c_off, mask=mask, other=0.0).to(tl.float32)
            tl.store(gate_part_ptr + gp_base + o, tl.sum(yv_inj * wo, axis=0))
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_down_fp8tc_fused_quant_kernel(
    xq_ptr, xs_ptr, w_ptr, ws_ptr, tq_ptr, ts_ptr,
    M, HS, R, stride_xm, stride_wn, stride_tm, stride_tsm, inv_hc,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < R
    m64 = offs_m.to(tl.int64)
    x_rows = xq_ptr + m64[:, None] * stride_xm
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn

    pdl_wait(USE_PDL)
    xs0 = tl.load(xs_ptr + m64 * HC + 0, mask=m_mask, other=1.0)
    xs1 = tl.load(xs_ptr + m64 * HC + 1, mask=m_mask, other=1.0)
    xs2 = tl.load(xs_ptr + m64 * HC + 2, mask=m_mask, other=1.0)
    xs3 = tl.load(xs_ptr + m64 * HC + 3, mask=m_mask, other=1.0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_sub in range(0, HS, BLOCK_K):
        kk = k_sub + offs_k
        x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(w_rows + kk[None, :], mask=n_mask[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    acc = acc * (xs0 / xs1)[:, None]

    for k_sub in range(0, HS, BLOCK_K):
        kk = HS + k_sub + offs_k
        x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(w_rows + kk[None, :], mask=n_mask[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    acc = acc * (xs1 / xs2)[:, None]

    for k_sub in range(0, HS, BLOCK_K):
        kk = 2 * HS + k_sub + offs_k
        x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(w_rows + kk[None, :], mask=n_mask[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    acc = acc * (xs2 / xs3)[:, None]

    for k_sub in range(0, HS, BLOCK_K):
        kk = 3 * HS + k_sub + offs_k
        x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(w_rows + kk[None, :], mask=n_mask[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)

    w_sc = tl.load(ws_ptr + offs_n, mask=n_mask, other=0.0)
    a = acc * (xs3[:, None] * w_sc[None, :] * inv_hc)
    t = tl.where(n_mask[None, :], a * tl.sigmoid(a), 0.0)

    amax = tl.max(tl.abs(t), axis=1)
    ts = tl.maximum(amax / 448.0, 1e-12)
    tl.store(ts_ptr + m64 * stride_tsm + pid_n, ts, mask=m_mask)
    tq = tl.clamp(t * (1.0 / ts)[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(
        tq_ptr + m64[:, None] * stride_tm + offs_n[None, :],
        tq,
        mask=m_mask[:, None] & n_mask[None, :],
    )
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_fp8tc_4x_kernel(
    tq_ptr, ts_ptr, w_up_ptr, s_up_ptr, x_src_ptr, rstd_ptr, norm_w_ptr, out_ptr,
    M, HS, R, stride_tm, stride_tsm, stride_wn, stride_xm, stride_om, inv_hc,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_R_TILES: tl.constexpr,
    R_DIVISIBLE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    offs_r = tl.arange(0, BLOCK_R)
    m_mask = offs_m < M
    j_mask = offs_j < HS
    m64 = offs_m.to(tl.int64)
    cj = tl.reshape(offs_c[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    cj_mask = tl.reshape(tl.broadcast_to(j_mask[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,))
    t_rows = tq_ptr + m64[:, None] * stride_tm
    w_rows = w_up_ptr + cj.to(tl.int64)[:, None] * stride_wn
    ts_base = ts_ptr + m64 * stride_tsm

    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, HC * BLOCK_J), dtype=tl.float32)
    prev_ts = tl.load(ts_base + 0, mask=m_mask, other=1.0)
    for r_idx in range(NUM_R_TILES):
        rr = r_idx * BLOCK_R + offs_r
        cur_ts = tl.load(ts_base + r_idx, mask=m_mask, other=1.0)
        acc = acc * (prev_ts / cur_ts)[:, None]
        prev_ts = cur_ts
        if R_DIVISIBLE:
            t = tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
            w = tl.load(w_rows + rr[None, :], mask=cj_mask[:, None], other=0.0)
        else:
            r_mask = rr < R
            t = tl.load(t_rows + rr[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
            w = tl.load(w_rows + rr[None, :], mask=cj_mask[:, None] & r_mask[None, :], other=0.0)
        acc = tl.dot(t, tl.trans(w), acc)

    w_sc = tl.load(s_up_ptr + cj, mask=cj_mask, other=0.0)
    gate = tl.sigmoid(tl.reshape(acc * (prev_ts[:, None] * w_sc[None, :]), (BLOCK_M, HC, BLOCK_J)))
    x_raw = tl.load(
        x_src_ptr
        + m64[:, None, None] * stride_xm
        + offs_c[None, :, None] * HS
        + offs_j[None, None, :],
        mask=m_mask[:, None, None] & j_mask[None, None, :],
        other=0.0,
    ).to(tl.float32)
    rstd_mc = tl.load(rstd_ptr + m64[:, None] * HC + offs_c[None, :], mask=m_mask[:, None], other=0.0)
    nw_cj = tl.load(
        norm_w_ptr + offs_c[:, None] * HS + offs_j[None, :],
        mask=j_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    xg = x_raw * rstd_mc[:, :, None] * (1.0 + nw_cj[None, :, :])
    out = (tl.sum(gate * xg, axis=1) * inv_hc).to(tl.bfloat16)
    tl.store(
        out_ptr + m64[:, None] * stride_om + offs_j[None, :],
        out,
        mask=m_mask[:, None] & j_mask[None, :],
    )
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
        and hc == 4
        and 128 <= hs <= 4096
        and hs % 128 == 0
        and 16 <= R <= 512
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
    return_normed: bool | None = None,
):
    M, K = hyper_input.shape
    R = w_down.shape[0]
    dev = hyper_input.device
    inv_hc = 1.0 / hc

    has_combine = combine is not None
    has_inject = inject_w is not None
    # On the 0077 boundary-fusion path (has_inject or has_combine), GatedResidual.combine never
    # reads `hyper_input_normed`, so skip the 80 MB BF16 allocation and HBM write completely.
    # On legacy non-boundary fallback (has_inject=False, has_combine=False), keep `normed`
    # populated unless the caller explicitly opts out via return_normed=False.
    need_normed = (not (has_inject or has_combine)) if return_normed is None else return_normed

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

    if need_normed:
        normed = torch.empty_like(hyper_input)
        normed_arg = normed
        stride_bm = normed.stride(0)
    else:
        normed = None
        normed_arg = hyper_input
        stride_bm = 0

    num_r_tiles = triton.cdiv(R, 64)
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty((M, hc), dtype=torch.float32, device=dev)
    rstd = torch.empty((M, hc), dtype=torch.float32, device=dev)
    tq = torch.empty((M, R), dtype=torch.float8_e4m3fn, device=dev)
    ts = torch.empty((M, num_r_tiles), dtype=torch.float32, device=dev)
    out = torch.empty((M, hs), dtype=torch.bfloat16, device=dev)

    block_hs = 2048 if hs <= 2048 else 4096
    # v1 row-loop used: norm_warps = 4 if (has_combine and M >= 4096) else 8
    # v2 per-branch CTA grid=(M * hc,) wins with num_warps=4 across all M=256..4096 on SM120.
    k1_warps = 4
    _fused_gemma_rmsnorm_fp8_kernel[(M * hc,)](
        hyper_input, norm_w, normed_arg, xq, xs, rstd,
        y_comb, gate_in, combined_x, w_inj,
        gate_part if gate_part is not None else xs,
        M, K, hs, eps,
        hyper_input.stride(0), stride_bm, xq.stride(0), stride_ym, stride_xom,
        HC=hc, BLOCK_HS=block_hs, COMBINE=has_combine, HAS_INJECT=has_inject,
        WRITE_NORMED=need_normed, USE_PDL=PDL, launch_pdl=PDL, num_warps=k1_warps,
    )

    if M <= 512:
        bm_d, bk_d, st_d = 32, (256 if hs % 256 == 0 else 128), 3
    elif M <= 2048:
        bm_d, bk_d, st_d = 64, 128, 3
    else:
        bm_d, bk_d, st_d = 128, 128, 4

    _hc_down_fp8tc_fused_quant_kernel[(triton.cdiv(M, bm_d), num_r_tiles)](
        xq, xs, w_down, s_down, tq, ts,
        M, hs, R, xq.stride(0), w_down.stride(0), tq.stride(0), ts.stride(0), inv_hc,
        HC=hc, BLOCK_M=bm_d, BLOCK_N=64, BLOCK_K=bk_d,
        USE_PDL=PDL, launch_pdl=PDL, num_warps=4, num_stages=st_d,
    )

    bm_u = 64
    _hc_up_fp8tc_4x_kernel[(triton.cdiv(M, bm_u), triton.cdiv(hs, 32))](
        tq, ts, w_up, s_up, combined_x, rstd, norm_w, out,
        M, hs, R, tq.stride(0), ts.stride(0), w_up.stride(0), combined_x.stride(0), out.stride(0), inv_hc,
        HC=hc, BLOCK_M=bm_u, BLOCK_J=32, BLOCK_R=64,
        NUM_R_TILES=num_r_tiles, R_DIVISIBLE=(R % 64 == 0),
        USE_PDL=PDL, launch_pdl=PDL, num_warps=4, num_stages=3,
    )
    if has_combine or has_inject:
        return out, combined_x, normed, gate_part
    return out, normed
