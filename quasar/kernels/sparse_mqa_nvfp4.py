# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120 NVFP4 Sparse-MQA KV Storage (288B/tok) & PTX Tensor-Core Attention.

Compresses Mistral 5 / NemoChonk-Nano Sparse-MQA KV cache from 528B FP8 -> 288B NVFP4
per slot per layer (420B total including 132B index key vs 660B FP8 -> +57% GPU KV capacity,
unlocking ~7.2M-7.5M GPU KV tokens on 1x RTX PRO 6000 96GB!).

288-byte row layout (16B-aligned, matches ``quasar/csrc/sparse_mqa_sm120.cu``):
  [0..127]   K E2M1 codes  (256 dims packed, even=lo nibble, odd=hi nibble)
  [128..143] K E4M3 scales (16 block-16 scales, pure float8_e4m3fn, no global scale)
  [144..271] V E2M1 codes  (256 dims packed, even=lo nibble, odd=hi nibble)
  [272..287] V E4M3 scales (16 block-16 scales, pure float8_e4m3fn, no global scale)
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

NVFP4_ROW_BYTES = 288
_HALF_ROW_BYTES = 144
_HEAD_DIM = 256
_BLOCK = 16
_NUM_BLOCKS = _HEAD_DIM // _BLOCK  # 16

_LOGGED_ACTIVE = False


def sparse_mqa_nvfp4_enabled() -> bool:
    return os.environ.get("QUASAR_SPARSE_MQA_NVFP4", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


@triton.jit
def _e2m1_quant_16(x_pair_even, x_pair_odd, scale_inv):
    """Exact round-to-nearest E2M1 quantization of 8 even/odd pairs -> 8 packed bytes."""
    e_abs = tl.abs(x_pair_even * scale_inv)
    o_abs = tl.abs(x_pair_odd * scale_inv)

    # E2M1 positive levels: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    # Midpoints (round-to-nearest-even): 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    e_code = (
        (e_abs > 0.25).to(tl.uint8)
        + (e_abs >= 0.75).to(tl.uint8)
        + (e_abs > 1.25).to(tl.uint8)
        + (e_abs >= 1.75).to(tl.uint8)
        + (e_abs > 2.5).to(tl.uint8)
        + (e_abs >= 3.5).to(tl.uint8)
        + (e_abs > 5.0).to(tl.uint8)
    )
    e_sign = tl.where((x_pair_even < 0.0) & (e_code != 0), 8, 0).to(tl.uint8)
    e_nib = e_code | e_sign

    o_code = (
        (o_abs > 0.25).to(tl.uint8)
        + (o_abs >= 0.75).to(tl.uint8)
        + (o_abs > 1.25).to(tl.uint8)
        + (o_abs >= 1.75).to(tl.uint8)
        + (o_abs > 2.5).to(tl.uint8)
        + (o_abs >= 3.5).to(tl.uint8)
        + (o_abs > 5.0).to(tl.uint8)
    )
    o_sign = tl.where((x_pair_odd < 0.0) & (o_code != 0), 8, 0).to(tl.uint8)
    o_nib = o_code | o_sign

    return e_nib | (o_nib << 4)


@triton.jit
def _fused_store_nvfp4_kv_block16(
    K,
    V,
    Loc,
    Rows,
    stride_k,
    stride_v,
    stride_row,
):
    """Store one token's K (256) and V (256) into a 288B NVFP4 row (16 blocks of 16)."""
    row = tl.program_id(0).to(tl.int64)
    is_v = tl.program_id(1)  # 0 = K, 1 = V
    slot = tl.load(Loc + row).to(tl.int64)
    if slot < 0:
        return

    # 16 blocks x 8 pairs = 128 bytes
    blk = tl.arange(0, 16)[:, None]
    pair = tl.arange(0, 8)[None, :]
    even_col = blk * 16 + pair * 2
    odd_col = even_col + 1

    src_ptr = (V + row * stride_v) if is_v == 1 else (K + row * stride_k)
    x_even = tl.load(src_ptr + even_col).to(tl.float32)
    x_odd = tl.load(src_ptr + odd_col).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x_even), axis=1), tl.max(tl.abs(x_odd), axis=1))
    # Pure E4M3 block-16 scale (max E4M3 = 448.0, max E2M1 = 6.0)
    raw_sc = tl.minimum(amax / 6.0, 448.0)
    sc_e4m3 = raw_sc.to(tl.float8e4nv)
    sc_f32 = sc_e4m3.to(tl.float32)
    sc_inv = tl.where(sc_f32 > 0.0, 1.0 / sc_f32, 0.0)[:, None]

    packed = _e2m1_quant_16(x_even, x_odd, sc_inv)  # [16, 8] uint8

    dst_base = Rows + slot * stride_row + (144 if is_v == 1 else 0)
    code_off = blk * 8 + pair  # 0..127
    tl.store(dst_base + code_off, packed)
    tl.store(dst_base + 128 + tl.arange(0, 16), sc_e4m3.to(tl.uint8, bitcast=True))


def store_sparse_mqa_kv_nvfp4(
    rows: torch.Tensor,
    loc: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """Quantize BF16 K [T, 256] and V [T, 256] into 288B NVFP4 Sparse-MQA rows."""
    k_2d = k.view(-1, _HEAD_DIM)
    v_2d = v.view(-1, _HEAD_DIM)
    rows_2d = rows.view(-1, NVFP4_ROW_BYTES)
    assert k_2d.stride(-1) == 1 and v_2d.stride(-1) == 1
    assert rows_2d.dtype == torch.uint8 and rows_2d.stride(0) == NVFP4_ROW_BYTES
    n_tok = int(loc.numel())
    if n_tok == 0:
        return
    _fused_store_nvfp4_kv_block16[(n_tok, 2)](
        k_2d,
        v_2d,
        loc.contiguous(),
        rows_2d,
        k_2d.stride(0),
        v_2d.stride(0),
        rows_2d.stride(0),
        num_warps=4,
    )


def sparse_mqa_sm120_nvfp4_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, None, None]:
    """Drop-in replacement for ``triton_sparse_mqa_fp8_fwd`` on 288B NVFP4 rows."""
    global _LOGGED_ACTIVE
    assert attn_sink is None, "SM120 NVFP4 Sparse-MQA does not support attn_sink"
    from quasar.runtime.moe import _load_ext

    ext = _load_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_sm120_nvfp4_fwd"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_sm120_nvfp4_fwd is not compiled in this Quasar build"
        )
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120 AOT PTX Tensor-Core NVFP4 Sparse-MQA active "
            "(288B/tok, H_q=%d, HD=256)",
            int(q.shape[1]),
        )
    res = ext.sparse_mqa_sm120_nvfp4_fwd(
        q,
        kv,
        indices,
        topk_length,
        float(sm_scale),
        out,
        int(num_splits) if num_splits is not None and num_splits > 0 else 0,
        True,
    )
    return res, None, None
