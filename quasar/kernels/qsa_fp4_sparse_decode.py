# SPDX-License-Identifier: Apache-2.0
"""In-place SM120 QSA sparse decode/verify attention straight from the NVFP4 KV pool.

Adapted from upstream SGLang SM120 QSA FP4 sparse decode (PR #55374 / #55246)
with Quasar additions:
  * Per-layer float32 global-scale tensors ``k_g`` / ``v_g`` folded algebraically
    into softmax scale (``scale * k_g``) and final merge output (``out * v_g``)
    with zero extra inner-loop FLOPs (CUDA-graph safe).
  * SM120 Programmatic Dependent Launch (PDL) overlap between indexer -> split -> merge.
  * Adaptive split-K tiling across single-request (rows=1..8) and multi-request
    verify batches (rows=16..128) for both Qwen3.8 (HKV=4) and Qwen4-35B (HKV=2).
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

from quasar.kernels._pdl import PDL, pdl_trigger, pdl_wait


def _tiling(rows: int, batch_invariant: bool) -> tuple[int, int]:
    if batch_invariant:
        return (32, 32)
    if rows >= 32:
        return (128, 64)
    if rows >= 8:
        return (64, 64)
    return (32, 32)


def workspace_partials(
    max_rows: int, heads_q: int, topk: int, batch_invariant: bool = False
) -> int:
    """Maximum ``rows * heads_q * num_splits`` across all ``1 <= rows <= max_rows``."""
    if max_rows <= 0 or topk <= 0:
        return 0
    if batch_invariant:
        return max_rows * heads_q * triton.cdiv(topk, 32)
    best = 0
    for r in (min(max_rows, 7), min(max_rows, 31), max_rows):
        if r > 0:
            chunk, _ = _tiling(r, False)
            best = max(best, r * heads_q * triton.cdiv(topk, chunk))
    return best


@triton.jit
def _e2m1_times_scale(nib, scale):
    """Exact E2M1 nibble value (built from its bits) times an FP32 scale."""
    e = (nib >> 1) & 3
    m = nib & 1
    bits = tl.where(e > 0, ((e + 126) << 23) | (m << 22), m * 0x3F000000)
    bits = bits | ((nib & 8) << 28)
    return bits.to(tl.float32, bitcast=True) * scale


@triton.jit
def _load_fp4_rows(CODES, SCALES, kv_row, valid, HALF: tl.constexpr):
    """Even/odd dimensions [BLOCK_N, HALF] of the selected FP4 rows, in BF16."""
    cols = tl.arange(0, HALF)
    vmask = valid[:, None]
    byte = tl.load(
        CODES + kv_row[:, None] * HALF + cols[None, :], mask=vmask, other=0
    ).to(tl.int32)
    sc_cols = tl.arange(0, HALF // 8)
    sc = tl.load(
        SCALES + kv_row[:, None] * (HALF // 8) + sc_cols[None, :], mask=vmask, other=0
    )
    sc = sc.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.reshape(
        tl.broadcast_to(sc[:, :, None], (sc.shape[0], HALF // 8, 8)),
        (sc.shape[0], HALF),
    )
    lo = _e2m1_times_scale(byte & 15, sc).to(tl.bfloat16)
    hi = _e2m1_times_scale(byte >> 4, sc).to(tl.bfloat16)
    return lo, hi


@triton.jit
def _qsa_fp4_split_kernel(
    Q,
    KC,
    VC,
    KS,
    VS,
    K_G,
    REQ_TO_TOKEN,
    ROW_REQ,
    IDX,
    SEQ_LENS,
    M_OUT,
    L_OUT,
    ACC_OUT,
    scale,
    stride_q_row,
    req_stride,
    idx_stride,
    topk,
    num_splits,
    HEADS_KV: tl.constexpr,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    heads_q: tl.constexpr = HEADS_KV * GROUP
    HALF: tl.constexpr = D // 2
    g = tl.arange(0, GROUP_PAD)
    half = tl.arange(0, HALF)
    q_rows = Q + row * stride_q_row + (kvh * GROUP + g)[:, None] * D
    gmask = (g < GROUP)[:, None]

    pdl_wait(USE_PDL)

    q_even = tl.load(q_rows + 2 * half[None, :], mask=gmask, other=0.0)
    q_odd = tl.load(q_rows + 2 * half[None, :] + 1, mask=gmask, other=0.0)
    length = tl.load(SEQ_LENS + row)
    req = tl.load(ROW_REQ + row).to(tl.int64)
    eff_scale = scale * tl.load(K_G)

    m_i = tl.full((GROUP_PAD,), float("-inf"), tl.float32)
    l_i = tl.zeros((GROUP_PAD,), tl.float32)
    acc_even = tl.zeros((GROUP_PAD, HALF), tl.float32)
    acc_odd = tl.zeros((GROUP_PAD, HALF), tl.float32)
    start = split * CHUNK
    any_valid = tl.zeros((), tl.int32)
    for n0 in range(0, CHUNK, BLOCK_N):
        cols = start + n0 + tl.arange(0, BLOCK_N)
        pos = tl.load(IDX + row * idx_stride + cols, mask=cols < topk, other=-1)
        valid = (pos >= 0) & (pos < length)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            any_valid = 1
            slot = tl.load(
                REQ_TO_TOKEN + req * req_stride + tl.where(valid, pos, 0),
                mask=valid,
                other=0,
            ).to(tl.int64)
            kv_row = slot * HEADS_KV + kvh
            k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid, HALF)
            s = tl.dot(q_even, tl.trans(k_lo)) + tl.dot(q_odd, tl.trans(k_hi))
            s = tl.where(valid[None, :], s * eff_scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp(s - m_safe[:, None])
            alpha = tl.exp(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid, HALF)
            pb = p.to(tl.bfloat16)
            acc_even = acc_even * alpha[:, None] + tl.dot(pb, v_lo)
            acc_odd = acc_odd * alpha[:, None] + tl.dot(pb, v_hi)
            m_i = m_new

    head = kvh * GROUP + g
    base = (row * heads_q + head) * num_splits + split
    keep = g < GROUP
    tl.store(M_OUT + base, m_i, mask=keep)
    tl.store(L_OUT + base, l_i, mask=keep)
    if any_valid > 0:
        out_rows = ACC_OUT + base[:, None] * D
        tl.store(out_rows + 2 * half[None, :], acc_even, mask=keep[:, None])
        tl.store(out_rows + 2 * half[None, :] + 1, acc_odd, mask=keep[:, None])

    pdl_trigger(USE_PDL)


@triton.jit
def _qsa_fp4_merge_kernel(
    M_OUT,
    L_OUT,
    ACC_OUT,
    V_G,
    OUT,
    num_splits,
    D: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    rh = tl.program_id(0)
    s = tl.arange(0, SPLITS_PAD)
    dims = tl.arange(0, D)
    smask = s < num_splits

    pdl_wait(USE_PDL)

    m = tl.load(M_OUT + rh * num_splits + s, mask=smask, other=float("-inf"))
    l = tl.load(L_OUT + rh * num_splits + s, mask=smask, other=0.0)
    vg = tl.load(V_G)
    active = smask & (m > float("-inf"))
    m_max = tl.max(m, axis=0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    w = tl.where(active, tl.exp(m - m_safe), 0.0)
    acc = tl.load(
        ACC_OUT + (rh * num_splits + s)[:, None] * D + dims[None, :],
        mask=active[:, None],
        other=0.0,
    )
    total = tl.sum(w * l, axis=0)
    out = (tl.sum(w[:, None] * acc, axis=0) / tl.where(total > 0, total, 1.0)) * vg
    tl.store(OUT + rh * D + dims, out.to(OUT.dtype.element_ty))

    pdl_trigger(USE_PDL)


_PTX_PREALLOC_CAP: tuple[int, int, int, int] | None = None
_PTX_LOGGED = False
_PTX_FP8_LOGGED = False
_SM12X_CACHE: dict[int, bool] = {}
_QFUSE_EXT = None
_QFUSE_EXT_LOADED = False


def _ptx_verify_enabled() -> bool:
    for var in ("QUASAR_QSA_DECODE_CUDA", "QUASAR_QSA_PTX_VERIFY"):
        if os.environ.get(var, "1").strip().lower() in ("0", "false", "no", "off"):
            return False
    return True


def qsa_fp8_verify_enabled() -> bool:
    """Return True iff native SM120 AOT PTX FP8-KV QSA decode/verify is enabled."""
    if not _ptx_verify_enabled():
        return False
    return os.environ.get("QUASAR_QSA_FP8_VERIFY", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _get_sm120_verify_ext(device: torch.device):
    global _QFUSE_EXT, _QFUSE_EXT_LOADED
    dev_idx = device.index if device.index is not None else 0
    is_sm12x = _SM12X_CACHE.get(dev_idx)
    if is_sm12x is None:
        from quasar.runtime.moe import _is_sm12x

        is_sm12x = bool(_is_sm12x(device))
        _SM12X_CACHE[dev_idx] = is_sm12x
    if not is_sm12x:
        return None
    if not _QFUSE_EXT_LOADED:
        from quasar.runtime.moe import _load_ext

        ext = _load_ext()
        _QFUSE_EXT = ext if (ext is not None and hasattr(ext, "qsa_sm120_fp4_verify")) else None
        _QFUSE_EXT_LOADED = True
    return _QFUSE_EXT


def _try_sm120_ptx_verify(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    k_global_scale: torch.Tensor,
    v_global_scale: torch.Tensor,
    req_to_token: torch.Tensor,
    row_requests: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    output_gate: torch.Tensor | None,
    batch_invariant: bool,
) -> torch.Tensor | None:
    global _PTX_PREALLOC_CAP, _PTX_LOGGED
    if batch_invariant or not _ptx_verify_enabled() or not q.is_cuda or q.dtype != torch.bfloat16:
        return None
    rows, heads_q, dim = q.shape
    heads_kv = int(k_codes.shape[1])
    if dim != 256 or heads_kv <= 0 or (heads_q % heads_kv) != 0:
        return None
    group = heads_q // heads_kv
    if group <= 0 or group > 16:
        return None
    if output_gate is not None and (not output_gate.is_cuda or output_gate.dtype != torch.bfloat16):
        return None
    ext = _get_sm120_verify_ext(q.device)
    if ext is None:
        return None
    dev_idx = q.device.index if q.device.index is not None else 0
    need_prealloc = (
        _PTX_PREALLOC_CAP is None
        or _PTX_PREALLOC_CAP[0] != dev_idx
        or _PTX_PREALLOC_CAP[1] < rows
        or _PTX_PREALLOC_CAP[2] < heads_q
    )
    if need_prealloc:
        if not torch.cuda.is_current_stream_capturing():
            req_rows = max(
                rows,
                256,
                _PTX_PREALLOC_CAP[1]
                if (_PTX_PREALLOC_CAP and _PTX_PREALLOC_CAP[0] == dev_idx)
                else 0,
            )
            req_hq = max(
                heads_q,
                32,
                _PTX_PREALLOC_CAP[2]
                if (_PTX_PREALLOC_CAP and _PTX_PREALLOC_CAP[0] == dev_idx)
                else 0,
            )
            # 256 * 32 * 8 = 65,536 partials (~64 MiB): covers rows=1..8 @ 64 splits,
            # rows=16..32 @ 32 splits, rows=48..64 @ 16 splits, rows=96..256 @ 8 splits
            # while saving ~128 MiB VRAM vs 256*24*32.
            ext.qsa_sm120_fp4_verify_prealloc(q, req_rows, req_hq, 8)
            _PTX_PREALLOC_CAP = (dev_idx, req_rows, req_hq, 8)
        else:
            return None
    if not _PTX_LOGGED:
        _PTX_LOGGED = True
        logging.getLogger(__name__).info(
            "Quasar: SM120 PTX NVFP4 Tensor-Core QSA verify/decode attention active (G=%d, fused_gate=%s)",
            group,
            output_gate is not None,
        )
    if q.stride(2) != 1:
        q = q.contiguous()
    if output_gate is not None and output_gate.stride(-1) != 1:
        output_gate = output_gate.contiguous()
    # FlashInfer autotune / eager dummy batches can pass int64 req_pool_indices;
    # cast lazily so steady-state int32 CUDA graph paths incur zero kernel overhead.
    if req_to_token.dtype != torch.int32:
        req_to_token = req_to_token.to(torch.int32)
    if row_requests.dtype != torch.int32:
        row_requests = row_requests.to(torch.int32)
    if topk_indices.dtype != torch.int32:
        topk_indices = topk_indices.to(torch.int32)
    if seq_lens.dtype != torch.int32:
        seq_lens = seq_lens.to(torch.int32)
    if k_codes.dtype != torch.uint8:
        k_codes = k_codes.view(torch.uint8)
    if v_codes.dtype != torch.uint8:
        v_codes = v_codes.view(torch.uint8)
    if k_scales.dtype != torch.uint8:
        k_scales = k_scales.view(torch.uint8)
    if v_scales.dtype != torch.uint8:
        v_scales = v_scales.view(torch.uint8)
    return ext.qsa_sm120_fp4_verify(
        q,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        k_global_scale,
        v_global_scale,
        req_to_token,
        row_requests,
        topk_indices,
        seq_lens,
        float(scale),
        output_gate,
        0,
        False,
        PDL,
    )


def qsa_fp4_sparse_decode(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    k_global_scale: torch.Tensor,
    v_global_scale: torch.Tensor,
    req_to_token: torch.Tensor,
    row_requests: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    batch_invariant: bool = False,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    output_gate: torch.Tensor | None = None,
    gate_applied: list[bool] | None = None,
) -> torch.Tensor:
    """In-place NVFP4 QSA sparse decode/verify attention (zero KV scratch copy).

    q: [rows, heads_q, D] BF16
    k_codes/v_codes: [slots, heads_kv, D/2] uint8 packed E2M1
    k_scales/v_scales: [slots, heads_kv, D/16] uint8 (E4M3 bits)
    k_global_scale/v_global_scale: 1-element float32 device tensors
    topk_indices: [rows, topk] int32 logical positions
    workspace: optional preallocated ``(m_buf, l_buf, acc_buf)`` for CUDA graph reuse.
    output_gate: optional BF16 gate tensor (2D `[rows, heads_q*D]` or 3D `[rows, heads_q, D]`)
        fused directly inside the SM120 PTX merge kernel when supported; sets ``gate_applied[0]=True``.
    Returns: [rows, heads_q, D] BF16.
    """
    if q.dtype != torch.bfloat16:
        raise ValueError(f"qsa_fp4_sparse_decode needs BF16 queries, got {q.dtype}")
    rows, heads_q, dim = q.shape
    if rows == 0:
        if gate_applied is not None and output_gate is not None:
            gate_applied[0] = True
        return torch.empty_like(q)
    ptx_out = _try_sm120_ptx_verify(
        q,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        k_global_scale,
        v_global_scale,
        req_to_token,
        row_requests,
        topk_indices,
        seq_lens,
        scale,
        output_gate,
        batch_invariant,
    )
    if ptx_out is not None:
        if gate_applied is not None and output_gate is not None:
            gate_applied[0] = True
        return ptx_out
    q = q.contiguous()
    heads_kv = k_codes.shape[1]
    group = heads_q // heads_kv
    topk = topk_indices.shape[1]
    chunk, block_n = _tiling(rows, batch_invariant)
    num_splits = triton.cdiv(topk, chunk)
    out = torch.empty_like(q)
    partials = rows * heads_q * num_splits
    if workspace is not None and workspace[0].numel() >= partials:
        m_buf, l_buf, acc_buf = workspace
        m = m_buf[:partials]
        l = l_buf[:partials]
        acc = acc_buf[:partials]
    else:
        m = torch.empty((partials,), dtype=torch.float32, device=q.device)
        l = torch.empty_like(m)
        acc = torch.empty((partials, dim), dtype=torch.float32, device=q.device)
    _qsa_fp4_split_kernel[(rows, heads_kv, num_splits)](
        q,
        k_codes.view(torch.uint8),
        v_codes.view(torch.uint8),
        k_scales.view(torch.uint8),
        v_scales.view(torch.uint8),
        k_global_scale,
        req_to_token,
        row_requests,
        topk_indices,
        seq_lens,
        m,
        l,
        acc,
        scale,
        q.stride(0),
        req_to_token.stride(0),
        topk_indices.stride(0),
        topk,
        num_splits,
        HEADS_KV=heads_kv,
        GROUP=group,
        GROUP_PAD=max(16, triton.next_power_of_2(group)),
        D=dim,
        CHUNK=chunk,
        BLOCK_N=block_n,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
    )
    _qsa_fp4_merge_kernel[(rows * heads_q,)](
        m,
        l,
        acc,
        v_global_scale,
        out,
        num_splits,
        D=dim,
        SPLITS_PAD=triton.next_power_of_2(num_splits),
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
    )
    return out


def qsa_fp8_sparse_decode(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    row_requests: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    *,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    batch_invariant: bool = False,
    output_gate: torch.Tensor | None = None,
    gate_applied: list[bool] | None = None,
    is_block_indices: bool = False,
    num_splits: int = 0,
) -> torch.Tensor | None:
    """In-place SM120 AOT PTX FP8-KV QSA decode/verify attention (zero scratch copy).

    Consumes ``k_buffer, v_buffer: [slots, HKV, 256] float8_e4m3fn`` directly with
    optional scalar ``k_scale`` / ``v_scale`` (``None`` -> ``1.0f``) and optional
    fused ``sigmoid(output_gate)``. Returns ``None`` if ineligible so callers fall
    back cleanly.
    """
    global _PTX_PREALLOC_CAP, _PTX_FP8_LOGGED
    if (
        batch_invariant
        or not qsa_fp8_verify_enabled()
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or q.ndim != 3
    ):
        return None
    rows, heads_q, dim = q.shape
    if rows == 0:
        if gate_applied is not None and output_gate is not None:
            gate_applied[0] = True
        return torch.empty_like(q)
    if (
        dim != 256
        or not k_buffer.is_cuda
        or not v_buffer.is_cuda
        or k_buffer.ndim != 3
        or v_buffer.ndim != 3
        or k_buffer.dtype != torch.float8_e4m3fn
        or v_buffer.dtype != torch.float8_e4m3fn
        or k_buffer.shape[2] != 256
        or v_buffer.shape[2] != 256
        or k_buffer.stride(2) != 1
        or v_buffer.stride(2) != 1
        or (k_buffer.stride(0) & 15) != 0
        or (k_buffer.stride(1) & 15) != 0
        or (v_buffer.stride(0) & 15) != 0
        or (v_buffer.stride(1) & 15) != 0
        or (k_buffer.data_ptr() & 15) != 0
        or (v_buffer.data_ptr() & 15) != 0
    ):
        return None
    heads_kv = int(k_buffer.shape[1])
    if heads_kv <= 0 or int(v_buffer.shape[1]) != heads_kv or (heads_q % heads_kv) != 0:
        return None
    group = heads_q // heads_kv
    if group <= 0 or group > 16:
        return None
    if output_gate is not None and (not output_gate.is_cuda or output_gate.dtype != torch.bfloat16):
        return None

    # Validate optional scalar float32 CUDA k_scale / v_scale.
    if k_scale is not None and (
        not isinstance(k_scale, torch.Tensor)
        or not k_scale.is_cuda
        or k_scale.dtype != torch.float32
        or k_scale.numel() != 1
    ):
        return None
    if v_scale is not None and (
        not isinstance(v_scale, torch.Tensor)
        or not v_scale.is_cuda
        or v_scale.dtype != torch.float32
        or v_scale.numel() != 1
    ):
        return None

    ext = _get_sm120_verify_ext(q.device)
    if ext is None or not hasattr(ext, "qsa_sm120_fp8_verify_fwd"):
        return None

    dev_idx = q.device.index if q.device.index is not None else 0
    need_prealloc = (
        _PTX_PREALLOC_CAP is None
        or _PTX_PREALLOC_CAP[0] != dev_idx
        or _PTX_PREALLOC_CAP[1] < rows
        or _PTX_PREALLOC_CAP[2] < heads_q
    )
    if need_prealloc:
        if not torch.cuda.is_current_stream_capturing():
            req_rows = max(
                rows,
                256,
                _PTX_PREALLOC_CAP[1]
                if (_PTX_PREALLOC_CAP and _PTX_PREALLOC_CAP[0] == dev_idx)
                else 0,
            )
            req_hq = max(
                heads_q,
                32,
                _PTX_PREALLOC_CAP[2]
                if (_PTX_PREALLOC_CAP and _PTX_PREALLOC_CAP[0] == dev_idx)
                else 0,
            )
            ext.qsa_sm120_fp4_verify_prealloc(q, req_rows, req_hq, 8)
            _PTX_PREALLOC_CAP = (dev_idx, req_rows, req_hq, 8)
        else:
            return None

    if not _PTX_FP8_LOGGED:
        _PTX_FP8_LOGGED = True
        logging.getLogger(__name__).info(
            "Quasar: SM120 PTX FP8-KV Tensor-Core QSA verify/decode attention active "
            "(kVT=16, 4 CTAs/SM, G=%d, fused_gate=%s)",
            group,
            output_gate is not None,
        )

    if q.stride(2) != 1:
        q = q.contiguous()
    if output_gate is not None and output_gate.stride(-1) != 1:
        output_gate = output_gate.contiguous()
    if req_to_token.dtype != torch.int32:
        req_to_token = req_to_token.to(torch.int32)
    if row_requests.dtype != torch.int32:
        row_requests = row_requests.to(torch.int32)
    if topk_indices.dtype != torch.int32:
        topk_indices = topk_indices.to(torch.int32)
    if seq_lens.dtype != torch.int32:
        seq_lens = seq_lens.to(torch.int32)

    out = ext.qsa_sm120_fp8_verify_fwd(
        q,
        k_buffer,
        v_buffer,
        k_scale,
        v_scale,
        req_to_token,
        row_requests,
        topk_indices,
        seq_lens,
        float(scale),
        output_gate,
        int(num_splits) if num_splits and num_splits > 0 else 0,
        bool(is_block_indices),
        PDL,
    )
    if gate_applied is not None and output_gate is not None:
        gate_applied[0] = True
    return out
