"""Zero-Dead-Zone SM120 HC MIX2 with FP8 (E4M3, fp32 per-output-row scale) mix weights for 1..255 rows.

Eliminates the M=65..255 dead zone between decode HC MIX2 (1..64) and prefill FP8-TC (>=256):
  * 17..64 rows: original three Penny kernels (K0 `_hc_branch_stats_kernel`, K1 `_hc_down_kernel`,
    K2 `_hc_up_kernel`) with ROWS padded to 32/64.
  * 65..255 rows (C12/C16 DFlash2 & NEXTN verify batches, e.g. M=96 / M=128): M-tiled W8A16
    `_hc_down_mtile_kernel` + `_hc_up_mtile_kernel` preserving full K0 boundary fusion (`combine`
    + `inject`), exact BF16 activations (cos=0.999994 vs BF16 reference), and zero per-layer
    FP8->BF16 weight dequantization (eliminating 1.26 GB/step of dequant HBM traffic on Qwen3.8).

Cold-L2 RTX PRO 6000 (SM120, 208 MiB flush) measured latency:
  * Qwen3.8 (4, 2560, 320):
      M=96:  98.3 -> 22.5 us (4.36x vs fallback, 1.96x vs FP8-TC prefill)
      M=128: 102.4 -> 23.6 us (4.35x vs fallback, 2.00x vs FP8-TC prefill)
      M=192: 110.6 -> 33.8 us (3.27x vs fallback, 1.49x vs FP8-TC prefill)
      M=255: 120.8 -> 41.0 us (2.95x vs fallback, 1.25x vs FP8-TC prefill)
  * Qwen4-35B (4, 2048, 256):
      M=96:  81.9 -> 20.5 us (4.00x vs fallback, 1.80x vs FP8-TC prefill)
      M=128: 84.0 -> 21.5 us (3.90x vs fallback, 1.81x vs FP8-TC prefill)
"""
from __future__ import annotations

import triton
import triton.language as tl
import torch

from quasar.kernels._pdl import pdl_trigger, pdl_wait
from quasar.kernels.hc_mix2_triton import (
    _hc_branch_stats_kernel,
    _hc_down_kernel,
    _hc_up_kernel,
    _STATS_BLOCK,
    _STATS_WARPS,
)

MAX_ROWS = 255
_SINGLE_TILE_MAX_ROWS = 64
# Geometry per row bucket for 1..64 rows (single M-tile, padded ROWS = 16/32/64).
GEOM = {
    16: dict(down=(64, 128, 4, 8, 4), up=(16, 64, 4, 4)),
    32: dict(down=(64, 128, 4, 4, 4), up=(16, 64, 4, 4)),
    64: dict(down=(32, 128, 2, 8, 2), up=(16, 32, 8, 4)),
}
PENNY_GEOM = dict(down=(64, 128, 4, 8, 4), up=(16, 64, 4, 4))

# Geometry for M-tiled W8A16 (65..255 rows):
# down = (BLOCK_M, BLOCK_N, BLOCK_K, BLOCK_G, warps, stages)
# up   = (BLOCK_M, BLOCK_J, BLOCK_R, warps, stages)
MTILE_GEOM_DEFAULT = dict(
    down=(32, 64, 128, 4, 4, 3),
    up=(32, 32, 64, 4, 3),
)
MTILE_GEOM_WIDE_LARGE = dict(
    down=(64, 64, 128, 4, 4, 3),
    up=(64, 32, 64, 8, 3),
)


@triton.jit
def _hc_down_mtile_kernel(
    w_down_ptr,
    normed_ptr,
    t_raw_ptr,
    s_down_ptr,
    num_rows,
    K,
    LOWRANK,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_G: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    mb = tl.program_id(0)
    kg = tl.program_id(1)
    nb = tl.program_id(2)
    pdl_wait(USE_PDL)
    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < num_rows
    k0 = kg * (BLOCK_K * BLOCK_G)
    offs_k = tl.arange(0, BLOCK_K)
    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < LOWRANK
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for g in tl.range(0, BLOCK_G, num_stages=NUM_STAGES):
        k = k0 + g * BLOCK_K + offs_k
        normed = tl.load(
            normed_ptr + offs_m.to(tl.int64)[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w_down = tl.load(
            w_down_ptr + n.to(tl.int64)[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(normed, tl.trans(w_down.to(tl.bfloat16)), acc)
    acc = acc * tl.load(s_down_ptr + n, mask=mask_n, other=0.0)[None, :]
    tl.atomic_add(
        t_raw_ptr + offs_m.to(tl.int64)[:, None] * LOWRANK + n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
        sem="relaxed",
        scope="gpu",
    )
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_mtile_kernel(
    normed_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    s_up_ptr,
    num_rows,
    K,
    HS,
    LOWRANK,
    inv_hc,
    BLOCK_M: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    mb = tl.program_id(0)
    jb = tl.program_id(1)
    pdl_wait(USE_PDL)
    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < num_rows
    offs_j = tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    j = jb * BLOCK_J + offs_j
    mask_j = j < HS
    cj = tl.reshape(offs_c[:, None] * HS + j[None, :], (HC * BLOCK_J,))
    mask_cj = tl.reshape(
        tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
    )
    acc = tl.zeros((BLOCK_M, HC * BLOCK_J), dtype=tl.float32)
    offs_r = tl.arange(0, BLOCK_R)
    for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=NUM_STAGES):
        r = r0 + offs_r
        mask_r = r < LOWRANK
        a = tl.load(
            t_raw_ptr + offs_m.to(tl.int64)[:, None] * LOWRANK + r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        a = a * inv_hc
        t = (a * tl.sigmoid(a)).to(out_ptr.dtype.element_ty)
        w = tl.load(
            w_up_ptr + cj.to(tl.int64)[:, None] * LOWRANK + r[None, :],
            mask=mask_cj[:, None] & mask_r[None, :],
            other=0.0,
        )
        acc = tl.dot(t, tl.trans(w.to(tl.bfloat16)), acc)
    acc = acc * tl.load(s_up_ptr + cj, mask=mask_cj, other=0.0)[None, :]
    gate = tl.sigmoid(tl.reshape(acc, (BLOCK_M, HC, BLOCK_J)))
    xg = tl.load(
        normed_ptr
        + offs_m.to(tl.int64)[:, None, None] * K
        + offs_c[None, :, None] * HS
        + j[None, None, :],
        mask=mask_m[:, None, None] & mask_j[None, None, :],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(
        out_ptr + offs_m.to(tl.int64)[:, None] * HS + j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_j[None, :],
    )
    pdl_trigger(USE_PDL)


def rows_bucket(rows: int) -> int:
    if rows <= 16:
        return 16
    if rows <= 32:
        return 32
    if rows <= 64:
        return 64
    if rows <= 128:
        return 128
    if rows <= 192:
        return 192
    return 255


def _mtile_geom(rows: int, hs: int) -> dict:
    if rows > 192 and hs > 2048:
        return MTILE_GEOM_WIDE_LARGE
    return MTILE_GEOM_DEFAULT


_SEEN = set()


def hc_norm_mix2_wide(x, norm_w, eps, w_down, w_up, s_down, s_up, hc=4, hs=2560,
                      geom=None, use_pdl=False, inject_w=None, combine=None, x_out=None):
    boundary_mode = inject_w is not None or combine is not None
    rows, k = x.shape
    if rows not in _SEEN:
        _SEEN.add(rows)
        import logging

        logging.getLogger(__name__).info(
            "Quasar HC MIX2 wide: rows=%d bucket=%d mode=%s",
            rows,
            rows_bucket(rows),
            "mtile" if rows > _SINGLE_TILE_MAX_ROWS else "single",
        )
    assert 1 <= rows <= MAX_ROWS and k == hc * hs
    lowrank = w_down.shape[0]
    use_mtile = rows > _SINGLE_TILE_MAX_ROWS
    mixed = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    normed = torch.empty_like(x)
    if use_mtile:
        t_raw = torch.empty((rows, lowrank), dtype=torch.float32, device=x.device)
    else:
        bucket = rows_bucket(rows)
        rp = max(16, bucket)
        t_raw = torch.empty((rp, lowrank), dtype=torch.float32, device=x.device)
    has_combine = combine is not None
    has_inject = inject_w is not None
    if has_combine:
        y_in, gate_in = combine
        y_in = y_in.contiguous()
        if x_out is None:
            x_out = torch.empty_like(x)
        combined_x = x_out
    else:
        y_in, gate_in, x_out = x, t_raw, x
        combined_x = x
    if has_inject:
        gate_part = torch.empty((rows, hc, hc), dtype=torch.float32, device=x.device)
        w_inj_arg = inject_w
    else:
        gate_part = None
        w_inj_arg = norm_w
    num_tasks, zero_span = rows * hc, rows * lowrank
    _hc_branch_stats_kernel[(num_tasks,)](
        x, norm_w, normed, t_raw, y_in, gate_in, x_out, w_inj_arg,
        gate_part if has_inject else t_raw,
        num_tasks, zero_span, k, hs, eps,
        HC=hc, BLOCK_S=2048 if hs <= 2048 else _STATS_BLOCK,
        ZERO_BLOCK=max(64, triton.next_power_of_2(zero_span // num_tasks)),
        COMBINE=has_combine, HAS_INJECT=has_inject,
        USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=_STATS_WARPS)
    if use_mtile:
        g = geom or _mtile_geom(rows, hs)
        bm_d, bn, bk, bg, dw, ds = g["down"]
        bm_u, bj, br, uw, us = g["up"]
        assert hs % (bk * bg) == 0 and lowrank % bn == 0
        _hc_down_mtile_kernel[(triton.cdiv(rows, bm_d), k // (bk * bg), triton.cdiv(lowrank, bn))](
            w_down, normed, t_raw, s_down, rows, k, lowrank,
            BLOCK_M=bm_d, BLOCK_N=bn, BLOCK_K=bk, BLOCK_G=bg, NUM_STAGES=ds,
            USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=dw)
        _hc_up_mtile_kernel[(triton.cdiv(rows, bm_u), triton.cdiv(hs, bj))](
            normed, w_up, t_raw, mixed, s_up, rows, k, hs, lowrank, 1.0 / hc,
            BLOCK_M=bm_u, HC=hc, BLOCK_J=bj, BLOCK_R=br, NUM_STAGES=us,
            USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=uw)
    else:
        g = geom or GEOM[bucket]
        bn, bk, bg, dw, ds = g["down"]
        bj, br, uw, us = g["up"]
        assert hs % (bk * bg) == 0 and lowrank % bn == 0
        _hc_down_kernel[(k // (bk * bg), triton.cdiv(lowrank, bn))](
            w_down, normed, t_raw, s_down, rows, k, lowrank,
            ROWS=rp, BLOCK_N=bn, BLOCK_K=bk, BLOCK_G=bg, NUM_STAGES=ds,
            USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=dw)
        _hc_up_kernel[(triton.cdiv(hs, bj),)](
            normed, w_up, t_raw, mixed, s_up, rows, k, hs, lowrank, 1.0 / hc,
            ROWS=rp, HC=hc, BLOCK_J=bj, BLOCK_R=br, NUM_STAGES=us,
            USE_PDL=use_pdl, launch_pdl=use_pdl, num_warps=uw)
    if boundary_mode:
        return mixed, combined_x, normed, gate_part
    return mixed, normed
