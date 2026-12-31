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
_PTX_FP8_UNION_LOGGED = False
_SM12X_CACHE: dict[int, bool] = {}
_QFUSE_EXT = None
_QFUSE_EXT_LOADED = False
_FP8_PREFILL_MAX_CTX = int(os.environ.get("QUASAR_QSA_FP8_PREFILL_MAX_CTX", "1048576"))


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


def qsa_sm120_fp8_union_prefill_enabled() -> bool:
    """Return True iff native SM120 FP8-KV Tile-Union QSA prefill is enabled."""
    if os.environ.get("QUASAR_QSA_FP8_UNION_PREFILL", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    return True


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


def qsa_sm120_fp8_union_prefill_fwd(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    scale: float,
    *,
    req_indices: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    gate_applied: list[bool] | None = None,
    q_lens: list[int] | None = None,
    kv_lens_cpu: list[int] | None = None,
    max_kv_len: int = 0,
    nsplit: int = 0,
    batch_invariant: bool = False,
) -> torch.Tensor | None:
    """Native SM120 FP8-KV Tile-Union QSA prefill attention (zero KV unpack copy).

    Consumes ``k_buffer, v_buffer: [slots, HKV, D] float8_e4m3fn`` (``D in (128, 256)``)
    directly in-place using 4-token block Tile-Union deduplication (``G=8`` query tokens/tile),
    native SM120 FP8 Tensor Cores (``mma.m16n8k32.f32.e4m3.e4m3.f32``), Basalt #5508
    L2-aware ``dim3(tiles, stripes)`` rasterization, and optional fused ``sigmoid(output_gate)``.
    Returns ``None`` if ineligible so callers fall back cleanly to Triton FP8.
    """
    global _PTX_FP8_UNION_LOGGED
    if (
        batch_invariant
        or not qsa_sm120_fp8_union_prefill_enabled()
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
        dim not in (128, 256)
        or not k_buffer.is_cuda
        or not v_buffer.is_cuda
        or k_buffer.ndim != 3
        or v_buffer.ndim != 3
        or k_buffer.dtype != torch.float8_e4m3fn
        or v_buffer.dtype != torch.float8_e4m3fn
        or k_buffer.shape[2] != dim
        or v_buffer.shape[2] != dim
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
    if (
        heads_kv <= 0
        or int(v_buffer.shape[1]) != heads_kv
        or heads_q <= 0
        or (heads_q % heads_kv) != 0
    ):
        return None
    if (
        not topk_indices.is_cuda
        or topk_indices.ndim != 2
        or topk_indices.shape[0] != rows
        or topk_indices.shape[1] <= 0
    ):
        return None
    if (
        not cu_seqlens_q.is_cuda
        or cu_seqlens_q.ndim != 1
        or not kv_lens.is_cuda
        or kv_lens.ndim != 1
        or cu_seqlens_q.shape[0] != kv_lens.shape[0] + 1
        or kv_lens.shape[0] <= 0
    ):
        return None
    if not req_to_token.is_cuda or req_to_token.ndim != 2:
        return None
    if req_indices is not None and (
        not req_indices.is_cuda or req_indices.numel() < kv_lens.shape[0]
    ):
        return None
    if output_gate is not None and (
        not output_gate.is_cuda or output_gate.dtype != torch.bfloat16
    ):
        return None

    # Validate optional scalar [1] or per-KV-head [HKV] float32 scales.
    for sc in (k_scale, v_scale):
        if sc is not None and (
            not isinstance(sc, torch.Tensor)
            or not sc.is_cuda
            or sc.dtype != torch.float32
            or sc.numel() not in (1, heads_kv)
        ):
            return None

    eff_max_k = int(max_kv_len) if max_kv_len and max_kv_len > 0 else 0
    if kv_lens_cpu is not None:
        if len(kv_lens_cpu) != kv_lens.shape[0]:
            return None
        eff_max_k = max(kv_lens_cpu, default=0)
        if eff_max_k <= 0 or eff_max_k > _FP8_PREFILL_MAX_CTX:
            return None
    elif eff_max_k == 0:
        eff_max_k = int(req_to_token.shape[1])
        if eff_max_k <= 0 or eff_max_k > _FP8_PREFILL_MAX_CTX:
            return None

    n_tiles_hint = 0
    if q_lens is not None:
        if len(q_lens) != kv_lens.shape[0] or sum(q_lens) != rows:
            return None
        if kv_lens_cpu is not None and any(
            ql <= 0 or ql > kl for ql, kl in zip(q_lens, kv_lens_cpu)
        ):
            return None
        n_tiles_hint = sum((ql + 7) // 8 for ql in q_lens)

    ext = _get_sm120_verify_ext(q.device)
    if ext is None or not hasattr(ext, "qsa_sm120_fp8_union_prefill_fwd"):
        return None

    if not _PTX_FP8_UNION_LOGGED:
        _PTX_FP8_UNION_LOGGED = True
        logging.getLogger(__name__).info(
            "Quasar: SM120 FP8-KV Tile-Union QSA prefill active "
            "(HQ=%d, HKV=%d, D=%d, m16n8k32.f32, L2 dim3(tiles,stripes), fused_gate=%s)",
            heads_q,
            heads_kv,
            dim,
            output_gate is not None,
        )

    q_in = (
        q
        if (
            q.stride(2) == 1
            and (q.data_ptr() & 15) == 0
            and (rows <= 1 or (q.stride(0) & 7) == 0)
            and (heads_q <= 1 or (q.stride(1) & 7) == 0)
        )
        else q.contiguous()
    )
    if topk_indices.dtype != torch.int32 or topk_indices.stride(1) != 1:
        topk_indices = topk_indices.to(torch.int32).contiguous()
    if cu_seqlens_q.dtype != torch.int32 or not cu_seqlens_q.is_contiguous():
        cu_seqlens_q = cu_seqlens_q.to(torch.int32).contiguous()
    if kv_lens.dtype != torch.int32 or not kv_lens.is_contiguous():
        kv_lens = kv_lens.to(torch.int32).contiguous()
    if req_to_token.dtype != torch.int32 or req_to_token.stride(1) != 1:
        req_to_token = req_to_token.to(torch.int32).contiguous()
    if req_indices is not None and (
        req_indices.dtype != torch.int32 or not req_indices.is_contiguous()
    ):
        req_indices = req_indices.to(torch.int32).contiguous()

    out = ext.qsa_sm120_fp8_union_prefill_fwd(
        q_in,
        k_buffer,
        v_buffer,
        k_scale,
        v_scale,
        topk_indices,
        cu_seqlens_q,
        kv_lens,
        req_to_token,
        req_indices,
        float(scale),
        output_gate,
        int(eff_max_k),
        int(n_tiles_hint),
        int(nsplit) if nsplit and nsplit > 0 else 0,
        PDL,
    )
    if gate_applied is not None and output_gate is not None:
        gate_applied[0] = True
    return out


def _reference_fp8_sparse_prefill_f32(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    scale: float,
    *,
    req_indices: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for sparse FP8-KV prefill (supports varlen, causal, scales, gate)."""
    T, hq, hd = q.shape
    hkv = k_buffer.shape[1]
    grp = hq // hkv
    out = torch.zeros((T, hq, hd), dtype=torch.float32, device=q.device)
    cu_cpu = cu_seqlens_q.tolist()
    kv_cpu = kv_lens.tolist()
    req_cpu = req_indices.tolist() if req_indices is not None else list(range(len(kv_cpu)))
    k_f32 = k_buffer.float()
    v_f32 = v_buffer.float()
    if k_scale is not None:
        k_f32 = k_f32 * k_scale.view(1, -1, 1)
    if v_scale is not None:
        v_f32 = v_f32 * v_scale.view(1, -1, 1)
    q_f32 = q.float()
    for b, kl in enumerate(kv_cpu):
        q0, q1 = cu_cpu[b], cu_cpu[b + 1]
        ql = q1 - q0
        r_row = req_cpu[b]
        r2t = req_to_token[r_row]
        for j in range(ql):
            row = q0 + j
            pos_max = kl - ql + j
            idx = topk_indices[row]
            valid = (idx >= 0) & (idx <= pos_max)
            if not valid.any():
                continue
            pos = idx[valid].long()
            slots = r2t[pos].long()
            k_sel = k_f32[slots]  # [N, HKV, D]
            v_sel = v_f32[slots]  # [N, HKV, D]
            for gk in range(hkv):
                qh = q_f32[row, gk * grp : (gk + 1) * grp]  # [G, D]
                scores = (qh @ k_sel[:, gk].t()) * scale
                probs = torch.softmax(scores, dim=-1)
                out[row, gk * grp : (gk + 1) * grp] = probs @ v_sel[:, gk]
    if output_gate is not None:
        out = out * torch.sigmoid(output_gate.reshape_as(out).float())
    return out.to(q.dtype)


def verify_and_benchmark_fp8_union_prefill(
    *,
    shapes: tuple[tuple[str, int, int, int, int, int, int], ...] = (
        # (label, T, prefix_len, HQ, HKV, D, topk)
        ("Qwen4-35B T=512", 512, 4096, 16, 2, 256, 2048),
        ("Qwen4-35B T=4096", 4096, 16384, 16, 2, 256, 2048),
        ("Agent-Venus-125B T=512", 512, 4096, 24, 2, 256, 2048),
        ("Agent-Venus-125B T=4096", 4096, 16384, 24, 2, 256, 2048),
    ),
    iters: int = 20,
    warmup: int = 5,
    l2_flush_mb: int = 256,
) -> list[dict[str, float | str | bool]]:
    """Standalone accuracy + 256 MiB Cold-L2 benchmark for SM120 FP8-KV Tile-Union prefill.

    Compares ``qsa_sm120_fp8_union_prefill_fwd`` against exact FP32 reference (on a
    sampled prefix/varlen subset + edge cases) and against Triton FP8
    ``sparse_gqa_paged_prefill_triton`` (when installed) under 256 MiB L2 cache flush.
    """
    import math

    device = torch.device("cuda")
    torch.manual_seed(42)
    l2_buf = torch.empty((l2_flush_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)

    try:
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            sparse_gqa_paged_prefill_triton as _triton_fp8_prefill,
        )
    except ImportError:
        _triton_fp8_prefill = None

    def _make_correlated_topk(q_lens: list[int], kv_lens_list: list[int], topk: int) -> torch.Tensor:
        """Generate realistic QSA block-4 correlated top-k indices (~85% tile overlap)."""
        rows = []
        for ql, kl in zip(q_lens, kv_lens_list):
            num_blks = max(1, (kl + 3) // 4)
            blk_k = min(num_blks, max(1, topk // 4))
            # Shared anchor blocks + sliding local window per 8-row tile
            anchors = torch.randperm(num_blks, device=device, dtype=torch.int32)[: max(1, blk_k - 64)]
            for j in range(ql):
                pos = kl - ql + j
                tile_id = j // 8
                local_end = min(num_blks, (pos // 4) + 1)
                local_start = max(0, local_end - 64)
                local_blks = torch.arange(local_start, local_end, device=device, dtype=torch.int32)
                # Slight per-row jitter of 4 blocks to exercise partial union masks
                jitter = ((torch.arange(4, device=device, dtype=torch.int32) + tile_id * 7 + j) % num_blks).to(
                    torch.int32
                )
                blks = torch.unique(torch.cat([local_blks, jitter, anchors]), sorted=False)[:blk_k]
                toks = (blks[:, None] * 4 + torch.arange(4, device=device, dtype=torch.int32)[None, :]).reshape(-1)
                toks = torch.where(toks <= pos, toks, torch.full_like(toks, -1))
                if toks.numel() < topk:
                    toks = torch.cat(
                        [toks, torch.full((topk - toks.numel(),), -1, dtype=torch.int32, device=device)]
                    )
                else:
                    toks = toks[:topk]
                rows.append(toks)
        return torch.stack(rows, dim=0).contiguous()

    def _cos_and_max_err(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
        af = a.float().reshape(-1)
        bf = b.float().reshape(-1)
        cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
        max_err = float((af - bf).abs().max().item())
        return cos, max_err

    # 1. Edge-case accuracy suite (varlen, partial tiles, empty -1 rows, D=128 & D=256, per-head scales, gate)
    edge_cases = [
        ("Edge varlen+partial+empty D=256 G=8", [13, 5, 19], [64, 32, 96], 16, 2, 256, 48, True, True),
        ("Edge varlen+partial D=256 G=12", [11, 17], [128, 96], 24, 2, 256, 64, True, True),
        ("Edge varlen+partial D=128 G=8", [9, 15], [80, 64], 16, 2, 128, 48, False, True),
    ]
    for label, ql_list, kl_list, hq, hkv, hd, topk, use_ph_scale, use_gate in edge_cases:
        T = sum(ql_list)
        max_k = max(kl_list)
        slots = max_k * len(ql_list) + 64
        q = torch.randn((T, hq, hd), dtype=torch.bfloat16, device=device) * 0.5
        k_buf = (torch.randn((slots, hkv, hd), dtype=torch.float32, device=device) * 0.5).to(torch.float8_e4m3fn)
        v_buf = (torch.randn((slots, hkv, hd), dtype=torch.float32, device=device) * 0.5).to(torch.float8_e4m3fn)
        r2t = torch.randint(0, slots, (len(ql_list), max_k), dtype=torch.int32, device=device)
        idx = _make_correlated_topk(ql_list, kl_list, topk)
        idx[0].fill_(-1)  # empty row check
        cu_q = torch.tensor([0] + list(torch.tensor(ql_list).cumsum(0).tolist()), dtype=torch.int32, device=device)
        kv_t = torch.tensor(kl_list, dtype=torch.int32, device=device)
        k_sc = torch.linspace(0.7, 1.3, hkv, dtype=torch.float32, device=device) if use_ph_scale else None
        v_sc = torch.linspace(0.8, 1.2, hkv, dtype=torch.float32, device=device) if use_ph_scale else None
        gate = torch.randn((T, hq, hd), dtype=torch.bfloat16, device=device) if use_gate else None
        scale = 1.0 / math.sqrt(hd)
        ref = _reference_fp8_sparse_prefill_f32(
            q, k_buf, v_buf, idx, cu_q, kv_t, r2t, scale, k_scale=k_sc, v_scale=v_sc, output_gate=gate
        )
        got = qsa_sm120_fp8_union_prefill_fwd(
            q, k_buf, v_buf, idx, cu_q, kv_t, r2t, scale,
            k_scale=k_sc, v_scale=v_sc, output_gate=gate, q_lens=ql_list, kv_lens_cpu=kl_list,
        )
        assert got is not None, f"Kernel returned None on {label}"
        cos, max_err = _cos_and_max_err(got, ref)
        print(f"[ACC] {label:36s} cos={cos:.6f} max_err={max_err:.5f}")
        assert cos > 0.999, f"Accuracy check failed on {label}: cos={cos}"

    # 2. Cold-L2 benchmark across Qwen4-35B & Agent-Venus-125B shapes
    results: list[dict[str, float | str | bool]] = []
    for label, T, prefix_len, hq, hkv, hd, topk in shapes:
        kl = prefix_len + T
        slots = kl + 128
        q = torch.randn((T, hq, hd), dtype=torch.bfloat16, device=device) * 0.5
        k_buf = (torch.randn((slots, hkv, hd), dtype=torch.float32, device=device) * 0.5).to(torch.float8_e4m3fn)
        v_buf = (torch.randn((slots, hkv, hd), dtype=torch.float32, device=device) * 0.5).to(torch.float8_e4m3fn)
        r2t = torch.arange(kl, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
        idx = _make_correlated_topk([T], [kl], topk)
        cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
        kv_t = torch.tensor([kl], dtype=torch.int32, device=device)
        scale = 1.0 / math.sqrt(hd)

        # Verify accuracy on first 32 rows (or against Triton on all rows)
        got = qsa_sm120_fp8_union_prefill_fwd(
            q, k_buf, v_buf, idx, cu_q, kv_t, r2t, scale, q_lens=[T], kv_lens_cpu=[kl]
        )
        assert got is not None, f"Kernel returned None on {label}"
        if _triton_fp8_prefill is not None:
            ref_t = _triton_fp8_prefill(q, k_buf, v_buf, r2t, idx, cu_q, kv_t, scale, max_q=T)
            cos, max_err = _cos_and_max_err(got, ref_t)
        else:
            sub_T = min(T, 16)
            sub_cu = torch.tensor([0, sub_T], dtype=torch.int32, device=device)
            sub_kv = torch.tensor([prefix_len + sub_T], dtype=torch.int32, device=device)
            ref_sub = _reference_fp8_sparse_prefill_f32(
                q[:sub_T], k_buf, v_buf, idx[:sub_T], sub_cu, sub_kv, r2t, scale
            )
            cos, max_err = _cos_and_max_err(got[:sub_T], ref_sub)

        def _bench_cold(fn):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                l2_buf.zero_()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                fn()
                e1.record()
                torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1))
            times.sort()
            return times[len(times) // 2]

        quasar_ms = _bench_cold(
            lambda: qsa_sm120_fp8_union_prefill_fwd(
                q, k_buf, v_buf, idx, cu_q, kv_t, r2t, scale, q_lens=[T], kv_lens_cpu=[kl]
            )
        )
        triton_ms = (
            _bench_cold(lambda: _triton_fp8_prefill(q, k_buf, v_buf, r2t, idx, cu_q, kv_t, scale, max_q=T))
            if _triton_fp8_prefill is not None
            else float("nan")
        )
        speedup = (triton_ms / quasar_ms) if (_triton_fp8_prefill is not None and quasar_ms > 0) else float("nan")
        print(
            f"[BENCH 256MiB Cold-L2] {label:24s} quasar={quasar_ms:.3f}ms "
            f"triton={triton_ms:.3f}ms speedup={speedup:.2f}x cos={cos:.6f} max_err={max_err:.5f}"
        )
        results.append(
            {
                "label": label,
                "quasar_ms": quasar_ms,
                "triton_ms": triton_ms,
                "speedup": speedup,
                "cos": cos,
                "max_err": max_err,
                "pass": cos > 0.999,
            }
        )
    return results
