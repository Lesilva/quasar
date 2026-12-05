"""NVFP4 KV reads for QSA (Quasar SM120 vectorized + PDL kernels).

The NVFP4 recipe stores each full-attention layer as packed E2M1 pairs
``[slots, heads, dim/2]`` (even element in the low nibble) plus one linear E4M3
block scale per 16 elements ``[slots, heads, dim/16]``; a value is
``e2m1 * block_scale * global_scale`` (flashinfer ``nvfp4_kv_quantize``).

QSA never reads the pool directly: decode/verify/draft gather the selected
top-k rows into a scratch, and prefix chunk-prefill gathers the whole context
into a packed tensor.  These kernels do the same gathers but dequantize on the
way, so the scratch keeps its FP8 (or BF16) dtype and every downstream kernel
is unchanged -- no per-pool dequant workspace is needed.

Quasar v0.7.0 upgrades all three paths (``_compact_kv_nvfp4``,
``_gather_dequant_kv_vec``, and ``_gather_dequant``) to contiguous vectorized
``dim/2`` byte + ``dim/16`` scale loads unpacked via ``tl.interleave``
(preserving L2 reuse across NEXTN verify draft positions) and SM120
Programmatic Dependent Launch (PDL) overlap.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from quasar.kernels._pdl import PDL, pdl_trigger, pdl_wait


def _is_vec_dim(dim: int) -> bool:
    return dim >= 16 and (dim & (dim - 1)) == 0


@triton.jit
def _e2m1_to_f32(nib):
    # nib: 4-bit code, bit 3 = sign, bits 2..1 = exponent, bit 0 = mantissa.
    # Magnitudes 0,.5,1,1.5,2,3,4,6 as exact piecewise-linear fp32 math
    # (tl.exp2 may lower to ex2.approx and miss the last bit).
    m = (nib & 7).to(tl.float32)
    val = tl.where(m < 4.0, 0.5 * m, tl.where(m < 6.0, m - 2.0, 2.0 * m - 8.0))
    return tl.where((nib & 8) != 0, -val, val)


@triton.jit
def _dequant_rows(data, sf, rows, row_mask, head, g, heads: tl.constexpr, dim: tl.constexpr, dims):
    # Generic fallback for non-power-of-two head_dim; rows: [R] slot ids -> [R, dim] float32.
    mask = row_mask[:, None] & (dims[None, :] < dim)
    byte = tl.load(
        data + rows[:, None] * (heads * (dim // 2)) + head * (dim // 2) + dims[None, :] // 2,
        mask=mask,
        other=0,
    )
    nib = (byte >> ((dims[None, :] % 2) * 4).to(tl.uint8)) & 15
    scale = tl.load(
        sf + rows[:, None] * (heads * (dim // 16)) + head * (dim // 16) + dims[None, :] // 16,
        mask=mask,
        other=0,
    )
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return _e2m1_to_f32(nib) * scale * g


@triton.jit
def _compact_kv_nvfp4_vec(
    k,
    v,
    k_sf,
    v_sf,
    k_g,
    v_g,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Vectorized SM120 QSA top-k KV compaction with contiguous 128B NVFP4 loads + PDL."""
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)

    HALF_D: tl.constexpr = DIM // 2
    SF_D: tl.constexpr = DIM // 16
    half_offs = tl.arange(0, HALF_D)
    sf_offs = tl.arange(0, SF_D)
    dim_offs = tl.arange(0, DIM)

    pdl_wait(USE_PDL)

    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    ).to(tl.int64)

    kg = tl.load(k_g)
    vg = tl.load(v_g)
    v_mask = valid[:, None]
    dst = (pack_start + cols)[:, None].to(tl.int64) * (HEADS * DIM) + head * DIM + dim_offs[None, :]

    kb = tl.load(
        k + slots[:, None] * (HEADS * HALF_D) + head * HALF_D + half_offs[None, :],
        mask=v_mask,
        other=0,
    )
    ks = (
        tl.load(
            k_sf + slots[:, None] * (HEADS * SF_D) + head * SF_D + sf_offs[None, :],
            mask=v_mask,
            other=0,
            )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * kg
    )
    ks_pair = tl.reshape(tl.broadcast_to(ks[:, :, None], (BLOCK_TOPK, SF_D, 8)), (BLOCK_TOPK, HALF_D))
    k_out = tl.interleave(_e2m1_to_f32(kb & 15) * ks_pair, _e2m1_to_f32((kb >> 4) & 15) * ks_pair)
    tl.store(out_k + dst, k_out.to(out_k.dtype.element_ty), mask=v_mask)

    vb = tl.load(
        v + slots[:, None] * (HEADS * HALF_D) + head * HALF_D + half_offs[None, :],
        mask=v_mask,
        other=0,
    )
    vs = (
        tl.load(
            v_sf + slots[:, None] * (HEADS * SF_D) + head * SF_D + sf_offs[None, :],
            mask=v_mask,
            other=0,
            )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * vg
    )
    vs_pair = tl.reshape(tl.broadcast_to(vs[:, :, None], (BLOCK_TOPK, SF_D, 8)), (BLOCK_TOPK, HALF_D))
    v_out = tl.interleave(_e2m1_to_f32(vb & 15) * vs_pair, _e2m1_to_f32((vb >> 4) & 15) * vs_pair)
    tl.store(out_v + dst, v_out.to(out_v.dtype.element_ty), mask=v_mask)

    pdl_trigger(USE_PDL)


@triton.jit
def _compact_kv_nvfp4(
    k,
    v,
    k_sf,
    v_sf,
    k_g,
    v_g,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    # Generic fallback for non-power-of-two head_dim.
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    pdl_wait(USE_PDL)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    ).to(tl.int64)
    dst = (pack_start + cols)[:, None].to(tl.int64) * heads * dim + head * dim + dims[None, :]
    mask = valid[:, None] & (dims[None, :] < dim)
    kv = _dequant_rows(k, k_sf, slots, valid, head, tl.load(k_g), heads, dim, dims)
    tl.store(out_k + dst, kv.to(out_k.dtype.element_ty), mask=mask)
    vv = _dequant_rows(v, v_sf, slots, valid, head, tl.load(v_g), heads, dim, dims)
    tl.store(out_v + dst, vv.to(out_v.dtype.element_ty), mask=mask)
    pdl_trigger(USE_PDL)


# SM120 launch geometry constants (tuned on RTX PRO 6000 Blackwell).
_COMPACT_BLOCK_TOPK = 16
_COMPACT_NUM_WARPS = 4
_GATHER_BLOCK_N = 16
_GATHER_NUM_WARPS = 4


def qwen_sparse_kv_extraction_compact_nvfp4_triton(
    k, v, k_sf, v_sf, k_g, v_g, req_to_token, req_indices, indices, seq_lens, cu_k,
    out_k, out_v, batch, topk,
):
    """NVFP4 twin of qwen_sparse_kv_extraction_compact_triton.

    k/v: packed ``[slots, heads, dim/2]`` uint8; k_sf/v_sf: ``[slots, heads, dim/16]``
    (any 1-byte dtype); k_g/v_g: 1-element float32 device tensors (graph-safe);
    out_k/out_v: ``[rows, heads, dim]`` FP8 E4M3 or BF16 scratch.
    """
    _, heads, half = k.shape
    dim = half * 2
    block_topk = _COMPACT_BLOCK_TOPK
    grid = (batch, heads, triton.cdiv(topk, block_topk))
    if _is_vec_dim(dim):
        _compact_kv_nvfp4_vec[grid](
            k.view(torch.uint8),
            v.view(torch.uint8),
            k_sf.view(torch.uint8),
            v_sf.view(torch.uint8),
            k_g,
            v_g,
            req_to_token,
            req_indices,
            indices,
            seq_lens,
            cu_k,
            out_k,
            out_v,
            topk,
            HEADS=heads,
            DIM=dim,
            req_stride=req_to_token.stride(0),
            idx_stride=indices.stride(0),
            BLOCK_TOPK=block_topk,
            USE_PDL=PDL,
            launch_pdl=PDL,
            num_warps=_COMPACT_NUM_WARPS,
        )
    else:
        _compact_kv_nvfp4[grid](
            k.view(torch.uint8),
            v.view(torch.uint8),
            k_sf.view(torch.uint8),
            v_sf.view(torch.uint8),
            k_g,
            v_g,
            req_to_token,
            req_indices,
            indices,
            seq_lens,
            cu_k,
            out_k,
            out_v,
            topk,
            heads,
            dim,
            req_to_token.stride(0),
            indices.stride(0),
            BLOCK_TOPK=block_topk,
            BLOCK_D=triton.next_power_of_2(dim),
            USE_PDL=PDL,
            launch_pdl=PDL,
            num_warps=8,
        )


@triton.jit
def _gather_dequant_vec(
    data,
    sf,
    g,
    index,
    out,
    n,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid, head = tl.program_id(0), tl.program_id(1)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < n

    HALF_D: tl.constexpr = DIM // 2
    SF_D: tl.constexpr = DIM // 16
    half_offs = tl.arange(0, HALF_D)
    sf_offs = tl.arange(0, SF_D)
    dim_offs = tl.arange(0, DIM)

    pdl_wait(USE_PDL)

    slots = tl.load(index + rows, mask=row_mask, other=0).to(tl.int64)
    gv = tl.load(g)
    r_mask = row_mask[:, None]
    b = tl.load(
        data + slots[:, None] * (HEADS * HALF_D) + head * HALF_D + half_offs[None, :],
        mask=r_mask,
        other=0,
    )
    s = (
        tl.load(
            sf + slots[:, None] * (HEADS * SF_D) + head * SF_D + sf_offs[None, :],
            mask=r_mask,
            other=0,
            )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * gv
    )
    s_pair = tl.reshape(tl.broadcast_to(s[:, :, None], (BLOCK_N, SF_D, 8)), (BLOCK_N, HALF_D))
    x = tl.interleave(_e2m1_to_f32(b & 15) * s_pair, _e2m1_to_f32((b >> 4) & 15) * s_pair)
    dst = rows[:, None].to(tl.int64) * (HEADS * DIM) + head * DIM + dim_offs[None, :]
    tl.store(out + dst, x.to(out.dtype.element_ty), mask=r_mask)

    pdl_trigger(USE_PDL)


@triton.jit
def _gather_dequant(
    data,
    sf,
    g,
    index,
    out,
    n,
    heads: tl.constexpr,
    dim: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid, head = tl.program_id(0), tl.program_id(1)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    row_mask = rows < n
    pdl_wait(USE_PDL)
    slots = tl.load(index + rows, mask=row_mask, other=0).to(tl.int64)
    x = _dequant_rows(data, sf, slots, row_mask, head, tl.load(g), heads, dim, dims)
    dst = rows[:, None].to(tl.int64) * heads * dim + head * dim + dims[None, :]
    tl.store(out + dst, x.to(out.dtype.element_ty), mask=row_mask[:, None] & (dims[None, :] < dim))
    pdl_trigger(USE_PDL)


def nvfp4_gather_dequant(data, sf, g, index, out_dtype):
    """``data.index_select(0, index)`` for an NVFP4 layer, dequantized to out_dtype.

    Returns ``[len(index), heads, dim]`` -- the same packed full-context tensor
    the prefix chunk-prefill kernel already consumes for FP8 caches.
    """
    _, heads, half = data.shape
    dim = half * 2
    n = index.numel()
    out = torch.empty((n, heads, dim), dtype=out_dtype, device=data.device)
    if n == 0:
        return out
    block_n = _GATHER_BLOCK_N
    grid = (triton.cdiv(n, block_n), heads)
    if _is_vec_dim(dim):
        _gather_dequant_vec[grid](
            data.view(torch.uint8),
            sf.view(torch.uint8),
            g,
            index,
            out,
            n,
            HEADS=heads,
            DIM=dim,
            BLOCK_N=block_n,
            USE_PDL=PDL,
            launch_pdl=PDL,
            num_warps=_GATHER_NUM_WARPS,
        )
    else:
        _gather_dequant[grid](
            data.view(torch.uint8),
            sf.view(torch.uint8),
            g,
            index,
            out,
            n,
            heads,
            dim,
            BLOCK_N=block_n,
            BLOCK_D=triton.next_power_of_2(dim),
            USE_PDL=PDL,
            launch_pdl=PDL,
            num_warps=8,
        )
    return out


def reference_dequant(data, sf, g, out_dtype=torch.float32):
    """Independent PyTorch reference: ``[m, heads, dim/2]`` + ``[m, heads, dim/16]`` -> ``[m, heads, dim]``."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=data.device,
    )
    b = data.view(torch.uint8)
    m, heads, half = b.shape
    codes = torch.empty((m, heads, half * 2), dtype=torch.long, device=data.device)
    codes[..., 0::2] = (b & 0x0F).long()
    codes[..., 1::2] = (b >> 4).long()
    vals = lut[codes].view(m, heads, half * 2 // 16, 16)
    scale = sf.view(torch.uint8).view(torch.float8_e4m3fn).float().unsqueeze(-1)
    return (vals * scale * g.float().reshape(())).view(m, heads, half * 2).to(out_dtype)


@triton.jit
def _gather_dequant_kv_vec(
    k_fp4, v_fp4, k_sf, v_sf, k_g, v_g, index,
    out_k, out_v, n,
    HEADS: tl.constexpr, DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-launch vectorized K+V gather-dequant with contiguous 128B NVFP4 loads + PDL."""
    pid, head = tl.program_id(0), tl.program_id(1)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < n

    HALF_D: tl.constexpr = DIM // 2
    SF_D: tl.constexpr = DIM // 16
    half_offs = tl.arange(0, HALF_D)
    sf_offs = tl.arange(0, SF_D)
    dim_offs = tl.arange(0, DIM)

    pdl_wait(USE_PDL)

    slots = tl.load(index + rows, mask=row_mask, other=0).to(tl.int64)
    kg = tl.load(k_g)
    vg = tl.load(v_g)
    r_mask = row_mask[:, None]
    dst = rows[:, None].to(tl.int64) * (HEADS * DIM) + head * DIM + dim_offs[None, :]

    kb = tl.load(
        k_fp4 + slots[:, None] * (HEADS * HALF_D) + head * HALF_D + half_offs[None, :],
        mask=r_mask,
        other=0,
    )
    ks = (
        tl.load(
            k_sf + slots[:, None] * (HEADS * SF_D) + head * SF_D + sf_offs[None, :],
            mask=r_mask,
            other=0,
            )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * kg
    )
    ks_pair = tl.reshape(tl.broadcast_to(ks[:, :, None], (BLOCK_N, SF_D, 8)), (BLOCK_N, HALF_D))
    k_out = tl.interleave(_e2m1_to_f32(kb & 15) * ks_pair, _e2m1_to_f32((kb >> 4) & 15) * ks_pair)
    tl.store(out_k + dst, k_out.to(out_k.dtype.element_ty), mask=r_mask)

    vb = tl.load(
        v_fp4 + slots[:, None] * (HEADS * HALF_D) + head * HALF_D + half_offs[None, :],
        mask=r_mask,
        other=0,
    )
    vs = (
        tl.load(
            v_sf + slots[:, None] * (HEADS * SF_D) + head * SF_D + sf_offs[None, :],
            mask=r_mask,
            other=0,
            )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
        * vg
    )
    vs_pair = tl.reshape(tl.broadcast_to(vs[:, :, None], (BLOCK_N, SF_D, 8)), (BLOCK_N, HALF_D))
    v_out = tl.interleave(_e2m1_to_f32(vb & 15) * vs_pair, _e2m1_to_f32((vb >> 4) & 15) * vs_pair)
    tl.store(out_v + dst, v_out.to(out_v.dtype.element_ty), mask=r_mask)

    pdl_trigger(USE_PDL)


def nvfp4_gather_dequant_kv(k_fp4, v_fp4, k_sf, v_sf, k_g, v_g, index, out_dtype):
    """Fused K+V vectorized twin of calling nvfp4_gather_dequant twice (bit-exact)."""
    _, heads, half = k_fp4.shape
    dim = half * 2
    n = index.numel()
    out_k = torch.empty((n, heads, dim), dtype=out_dtype, device=k_fp4.device)
    out_v = torch.empty((n, heads, dim), dtype=out_dtype, device=k_fp4.device)
    if n == 0:
        return out_k, out_v
    block_n = _GATHER_BLOCK_N
    _gather_dequant_kv_vec[(triton.cdiv(n, block_n), heads)](
        k_fp4.view(torch.uint8),
        v_fp4.view(torch.uint8),
        k_sf.view(torch.uint8),
        v_sf.view(torch.uint8),
        k_g,
        v_g,
        index,
        out_k,
        out_v,
        n,
        HEADS=heads,
        DIM=dim,
        BLOCK_N=block_n,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=_GATHER_NUM_WARPS,
    )
    return out_k, out_v
