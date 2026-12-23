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
    kg = tl.load(k_g)
    vg = tl.load(v_g)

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
    gv = tl.load(g)
    dst = rows[:, None].to(tl.int64) * (HEADS * DIM) + head * DIM + dim_offs[None, :]

    pdl_wait(USE_PDL)

    slots = tl.load(index + rows, mask=row_mask, other=0).to(tl.int64)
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
    kg = tl.load(k_g)
    vg = tl.load(v_g)
    dst = rows[:, None].to(tl.int64) * (HEADS * DIM) + head * DIM + dim_offs[None, :]

    pdl_wait(USE_PDL)

    slots = tl.load(index + rows, mask=row_mask, other=0).to(tl.int64)
    r_mask = row_mask[:, None]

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


@triton.jit
def _rcp_approx_ftz(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _f32_pair_to_e2m1x2(x_even, x_odd):
    # PTX cvt.rn.satfinite.e2m1x2.f32 d, a, b packs b -> low nibble, a -> high nibble.
    # Matches FlashInfer fp4_kv_quantization.cu (even element in low nibble).
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b8 b;
            cvt.rn.satfinite.e2m1x2.f32 b, $2, $1;
            cvt.u32.u8 $0, b;
        }
        """,
        constraints="=r,f,f",
        args=[x_even, x_odd],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _quantize_and_store_nvfp4_kv_kernel(
    k_ptr,
    v_ptr,
    loc_ptr,
    k_dst_ptr,
    v_dst_ptr,
    k_sf_dst_ptr,
    v_sf_dst_ptr,
    k_g_ptr,
    v_g_ptr,
    k_g_val,
    v_g_val,
    M,
    k_sm,
    k_sh,
    k_sd,
    v_sm,
    v_sh,
    v_sd,
    loc_stride,
    dst_k_sm,
    dst_k_sh,
    dst_v_sm,
    dst_v_sh,
    dst_ksf_sm,
    dst_ksf_sh,
    dst_vsf_sm,
    dst_vsf_sh,
    HD: tl.constexpr,
    SF_D: tl.constexpr,
    HALF_D: tl.constexpr,
    SF_PAD: tl.constexpr,
    EVEN_D: tl.constexpr,
    UNIT_D: tl.constexpr,
    HAS_K_G_PTR: tl.constexpr,
    HAS_V_G_PTR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """1-launch strided SM120/SM100 NVFP4 KV quantize + scatter kernel with PDL.

    Grid: ``(cdiv(M, BLOCK_M), HKV, 2)`` where ``pid(2) == 0`` processes K and
    ``pid(2) == 1`` processes V (2x SM occupancy on small verify batches with
    zero ``.contiguous()`` copies and zero intermediate HBM traffic).
    Bit-exact with FlashInfer ``nvfp4_kv_quantize`` + ``store_nvfp4_kv_cache``.
    """
    pid_m = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    is_v = tl.program_id(2)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    sf_offs = tl.arange(0, SF_PAD)
    half_offs = tl.arange(0, SF_PAD * 8)
    dim_offs = tl.arange(0, SF_PAD * 16)

    if is_v == 0:
        src_ptr = k_ptr
        sm, sh, sd = k_sm, k_sh, k_sd
        dst_ptr = k_dst_ptr
        dst_sm, dst_sh = dst_k_sm, dst_k_sh
        sf_dst_ptr = k_sf_dst_ptr
        sf_sm, sf_sh = dst_ksf_sm, dst_ksf_sh
        g = tl.load(k_g_ptr).to(tl.float32) if HAS_K_G_PTR else k_g_val
    else:
        src_ptr = v_ptr
        sm, sh, sd = v_sm, v_sh, v_sd
        dst_ptr = v_dst_ptr
        dst_sm, dst_sh = dst_v_sm, dst_v_sh
        sf_dst_ptr = v_sf_dst_ptr
        sf_sm, sf_sh = dst_vsf_sm, dst_vsf_sh
        g = tl.load(v_g_ptr).to(tl.float32) if HAS_V_G_PTR else v_g_val

    if UNIT_D:
        src_offs = rows[:, None].to(tl.int64) * sm + head * sh + dim_offs[None, :]
    else:
        src_offs = (
            rows[:, None].to(tl.int64) * sm
            + head * sh
            + dim_offs[None, :].to(tl.int64) * sd
        )

    rcp_g = _rcp_approx_ftz(g)
    rcp_6 = _rcp_approx_ftz(tl.full((), 6.0, dtype=tl.float32))
    loc_offs = rows.to(tl.int64) * loc_stride

    pdl_wait(USE_PDL)

    slots = tl.load(loc_ptr + loc_offs, mask=row_mask, other=-1).to(tl.int64)
    valid = row_mask & (slots >= 0)

    load_mask = valid[:, None] if EVEN_D else (valid[:, None] & (dim_offs[None, :] < HD))
    x = tl.load(src_ptr + src_offs, mask=load_mask, other=0.0).to(tl.float32)
    x_blk = tl.reshape(x, (BLOCK_M, SF_PAD, 16))
    vec_max = tl.max(tl.abs(x_blk), axis=2)

    sf_fp8 = tl.minimum(rcp_g * (vec_max * rcp_6), 448.0).to(tl.float8e4nv)
    sf_u8 = sf_fp8.to(tl.uint8, bitcast=True)
    sf_f32 = sf_fp8.to(tl.float32)

    out_scale = tl.where(sf_f32 != 0.0, _rcp_approx_ftz(sf_f32 * g), 0.0)
    scaled = x_blk * out_scale[:, :, None]

    x_even, x_odd = tl.split(tl.reshape(scaled, (BLOCK_M, SF_PAD, 8, 2)))
    packed = _f32_pair_to_e2m1x2(
        tl.reshape(x_even, (BLOCK_M, SF_PAD * 8)),
        tl.reshape(x_odd, (BLOCK_M, SF_PAD * 8)),
    )

    dst_offs = slots[:, None] * dst_sm + head * dst_sh + half_offs[None, :]
    sf_dst_offs = slots[:, None] * sf_sm + head * sf_sh + sf_offs[None, :]
    if EVEN_D:
        tl.store(dst_ptr + dst_offs, packed, mask=valid[:, None])
        tl.store(sf_dst_ptr + sf_dst_offs, sf_u8, mask=valid[:, None])
    else:
        tl.store(
            dst_ptr + dst_offs,
            packed,
            mask=valid[:, None] & (half_offs[None, :] < HALF_D),
        )
        tl.store(
            sf_dst_ptr + sf_dst_offs,
            sf_u8,
            mask=valid[:, None] & (sf_offs[None, :] < SF_D),
        )

    pdl_trigger(USE_PDL)


def _quant_store_launch_config(m: int, sf_pad: int) -> tuple[int, int]:
    """Select ``(BLOCK_M, num_warps)`` for SM120 zero-SMEM/zero-barrier small-M and wide prefill.

    On SM120, single-warp (``num_warps=1``) tiles with ``BLOCK_M * sf_pad <= 32`` keep
    block-16 max reductions in warp shuffles with 0 B shared memory, 0 ``BAR.SYNC``,
    128-bit BF16 loads, 32/64-bit packed FP4 stores, and 2x higher CTA saturation for
    ``M <= 512`` (decode, NEXTN/DFlash verify, and short chunks).
    """
    max_bm = max(1, min(16, 4096 // (sf_pad * 16)))
    if sf_pad >= 16:
        if m <= 64:
            return 1, 1
        if m <= 512:
            return min(2, max_bm), 1
        return max_bm, 4
    if sf_pad == 8:
        if m <= 128:
            return min(2, max_bm), 1
        if m <= 512:
            return min(4, max_bm), 1
        return max_bm, 4
    if m <= 64:
        return min(2, max_bm), 4
    if m <= 256:
        return min(4, max_bm), 4
    return max_bm, 4


def _quant_store_block_m(m: int, sf_pad: int) -> int:
    return _quant_store_launch_config(m, sf_pad)[0]


def quantize_and_store_nvfp4_kv_fused(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    loc: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    k_scale_buffer: torch.Tensor,
    v_scale_buffer: torch.Tensor,
    k_scale=None,
    v_scale=None,
) -> None:
    """Single-launch strided SM120/SM100 NVFP4 KV quantize + scatter (bit-exact, graph-safe).

    Reads non-contiguous ``cache_k`` / ``cache_v`` ``[M, HKV, HD]`` (BF16/FP16) directly
    without ``.contiguous()`` copies, quantizes both K and V with block-16 E4M3 scales +
    packed E2M1 nibbles (matching FlashInfer ``nvfp4_kv_quantize``), and scatters directly
    into ``(k_buffer, v_buffer, k_scale_buffer, v_scale_buffer)`` at ``loc`` while safely
    skipping ``loc < 0`` padding entries.
    """
    m, hkv, hd = cache_k.shape
    if m == 0:
        return
    if hd % 16 != 0:
        raise ValueError(f"NVFP4 KV head_dim must be divisible by 16, got {hd}.")

    k_u8 = k_buffer.view(torch.uint8)
    v_u8 = v_buffer.view(torch.uint8)
    k_sf_u8 = k_scale_buffer.view(torch.uint8)
    v_sf_u8 = v_scale_buffer.view(torch.uint8)

    sf_d = hd // 16
    half_d = hd // 2
    sf_pad = triton.next_power_of_2(sf_d)
    even_d = sf_pad == sf_d
    unit_d = cache_k.stride(2) == 1 and cache_v.stride(2) == 1

    has_k_ptr = isinstance(k_scale, torch.Tensor)
    has_v_ptr = isinstance(v_scale, torch.Tensor)
    if has_k_ptr and k_scale.device != cache_k.device:
        raise ValueError("NVFP4 k_scale tensor must already be on the KV tensor device.")
    if has_v_ptr and v_scale.device != cache_v.device:
        raise ValueError("NVFP4 v_scale tensor must already be on the KV tensor device.")

    k_g_ptr = k_scale if has_k_ptr else k_u8
    v_g_ptr = v_scale if has_v_ptr else v_u8
    k_g_val = 1.0 if (has_k_ptr or k_scale is None) else float(k_scale)
    v_g_val = 1.0 if (has_v_ptr or v_scale is None) else float(v_scale)

    block_m, num_warps = _quant_store_launch_config(m, sf_pad)
    grid = (triton.cdiv(m, block_m), hkv, 2)
    _quantize_and_store_nvfp4_kv_kernel[grid](
        cache_k,
        cache_v,
        loc,
        k_u8,
        v_u8,
        k_sf_u8,
        v_sf_u8,
        k_g_ptr,
        v_g_ptr,
        k_g_val,
        v_g_val,
        m,
        cache_k.stride(0),
        cache_k.stride(1),
        cache_k.stride(2),
        cache_v.stride(0),
        cache_v.stride(1),
        cache_v.stride(2),
        loc.stride(0),
        k_u8.stride(0),
        k_u8.stride(1),
        v_u8.stride(0),
        v_u8.stride(1),
        k_sf_u8.stride(0),
        k_sf_u8.stride(1),
        v_sf_u8.stride(0),
        v_sf_u8.stride(1),
        HD=hd,
        SF_D=sf_d,
        HALF_D=half_d,
        SF_PAD=sf_pad,
        EVEN_D=even_d,
        UNIT_D=unit_d,
        HAS_K_G_PTR=has_k_ptr,
        HAS_V_G_PTR=has_v_ptr,
        BLOCK_M=block_m,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=num_warps,
    )
