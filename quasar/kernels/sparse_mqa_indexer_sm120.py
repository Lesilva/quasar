# SPDX-License-Identifier: Apache-2.0
"""Quasar v0.41.0: Native SM120/SM121 AOT CUDA FP8 Sparse-MQA Indexer.

Eliminates DeepGEMM's 8x head-padding waste on Mistral Large 5 / NemoChonk-Nano
(``n_heads=4`` padded to 32 for DeepGEMM) by computing exact FP8 Tensor-Core
``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` MQA indexer logits for
``H in {4, 8, 16}``, ``D = 128``, ``INDEX_PAGE = 64`` (132 B/tok = 8448 B/page):

    score(t, s) = (sum_{h=0..H-1} w[t, h] * relu(q[t, h] . k[s])) * k_scale[s]

Supports both:
  - Paged decode / speculative grouped verify / paged prefill directly over
    ``SparseMqaTokenToKVPool``'s 8448-byte pages (zero DeepGEMM schedule launch).
  - Ragged / packed prefill directly over contiguous ``(k_fp8, k_scales)``.

Killswitch:
  ``QUASAR_SPARSE_MQA_INDEXER_SM120=0`` disables the SM120 AOT indexer and falls
  back to upstream DeepGEMM (and 32-head query padding in ``MistralLarge5Indexer``).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

SUPPORTED_HEADS = (4, 8, 16)
INDEX_HEAD_DIM = 128
INDEX_PAGE_SIZE = 64
FUSED_TOPK_MAX = 2048

_LOGGED_ACTIVE = False
_LOGGED_FUSED_TOPK_ACTIVE = False
_LOGGED_BF16_TOPK_ACTIVE = False


def _env_enabled() -> bool:
    return os.environ.get("QUASAR_SPARSE_MQA_INDEXER_SM120", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _bf16_topk_env_enabled() -> bool:
    return os.environ.get("QUASAR_BF16_INDEXER_TOPK", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _fused_topk_env_enabled() -> bool:
    return os.environ.get(
        "QUASAR_SPARSE_MQA_INDEXER_FUSED_TOPK", "0"
    ).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_ext():
    from quasar.runtime.moe import _load_ext

    return _load_ext()


def sparse_mqa_indexer_sm120_enabled(
    n_heads: Optional[int] = None,
    head_dim: int = INDEX_HEAD_DIM,
) -> bool:
    """Return True iff the SM120 AOT Sparse-MQA Indexer is enabled and available."""
    if not _env_enabled():
        return False
    if head_dim != INDEX_HEAD_DIM:
        return False
    if n_heads is not None and n_heads not in SUPPORTED_HEADS:
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "sparse_mqa_indexer_paged_sm120")
        and hasattr(ext, "sparse_mqa_indexer_ragged_sm120")
    )


def _log_active_once(mode: str, num_heads: int) -> None:
    global _LOGGED_ACTIVE
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120 AOT FP8 Sparse-MQA Indexer active "
            "(first=%s, H=%d, D=128, PAGE=64, 0 head-padding)",
            mode,
            num_heads,
        )


def sparse_mqa_indexer_paged_sm120(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    score_width: int = 0,
    *,
    num_heads: int = 0,
    group_rows: int = 0,
    row_to_req: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    clean_logits: bool = False,
    pdl: bool = True,
) -> torch.Tensor:
    """Compute paged FP8 Sparse-MQA indexer logits on SM120/SM121.

    Args:
        q: ``[M, H, 128]`` or ``[M, 1, H, 128]`` ``float8_e4m3fn`` queries.
        weights: ``[M, H]`` ``float32`` per-head weights (already folded with q_scale).
        k_cache: ``[num_pages, 64 * 132]`` ``uint8`` or ``[num_pages, 64, 1, 132]``
            paged index keys + FP32 scales.
        block_table: ``[M, max_pages]`` ``int32`` page table (or ``[B, max_pages]``
            when ``row_to_req`` is supplied).
        context_lens: ``[M]`` or ``[M, 1]`` ``int32`` causal key counts.
        score_width: output column width (defaults to ``block_table.shape[1] * 64``).
        num_heads: active head count in ``{4, 8, 16}`` (defaults to ``q.shape[-2]``).
            Allows slicing the leading active heads of a zero-padded ``q`` with zero copy.
        group_rows: rows per request sharing a page table (e.g. ``draft_token_num`` in
            target verify for 4x K-cache reuse; ``0`` = auto).
        row_to_req: optional ``[M]`` ``int32`` request ID per row for multi-request
            paged prefill with ``BQ = 128 // H`` shared K-page loading.
        out: optional preallocated ``[M, score_width]`` ``float32`` output tensor.
        clean_logits: if True, write ``-inf`` to columns outside ``[0, context_len)``.
        pdl: enable SM120 Programmatic Dependent Launch.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_indexer_paged_sm120"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_indexer_paged_sm120 is not compiled in this Quasar build"
        )
    eff_heads = int(num_heads) if num_heads > 0 else int(q.shape[-2])
    _log_active_once("paged", eff_heads)
    if context_lens.dtype != torch.int32:
        context_lens = context_lens.to(torch.int32)
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    if row_to_req is not None and row_to_req.dtype != torch.int32:
        row_to_req = row_to_req.to(torch.int32)
    return ext.sparse_mqa_indexer_paged_sm120(
        q,
        weights,
        k_cache,
        block_table,
        context_lens,
        int(score_width),
        eff_heads,
        int(group_rows),
        row_to_req,
        out,
        bool(clean_logits),
        bool(pdl),
    )


def sparse_mqa_indexer_ragged_sm120(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    *,
    num_heads: int = 0,
    out: Optional[torch.Tensor] = None,
    clean_logits: bool = False,
    pdl: bool = True,
) -> torch.Tensor:
    """Drop-in replacement for ``deep_gemm.fp8_mqa_logits`` on SM120/SM121.

    Args:
        q: ``[M, H, 128]`` ``float8_e4m3fn`` queries.
        kv: tuple ``(k_fp8, k_scales)`` with ``k_fp8`` ``[K, 128]`` ``float8_e4m3fn``
            and ``k_scales`` ``[K]`` ``float32``.
        weights: ``[M, H]`` ``float32`` per-head weights.
        starts: ``[M]`` ``int32`` inclusive visible key start per query row.
        ends: ``[M]`` ``int32`` exclusive visible key end per query row.
        num_heads: active head count in ``{4, 8, 16}`` (defaults to ``q.shape[1]``).
        out: optional preallocated ``[M, >=K]`` ``float32`` output tensor.
        clean_logits: if True, write ``-inf`` outside ``[starts[r], ends[r])``.
        pdl: enable SM120 Programmatic Dependent Launch.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_indexer_ragged_sm120"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_indexer_ragged_sm120 is not compiled in this Quasar build"
        )
    k_fp8, k_scales = kv
    eff_heads = int(num_heads) if num_heads > 0 else int(q.shape[1])
    _log_active_once("ragged", eff_heads)
    if starts.dtype != torch.int32:
        starts = starts.to(torch.int32)
    if ends.dtype != torch.int32:
        ends = ends.to(torch.int32)
    return ext.sparse_mqa_indexer_ragged_sm120(
        q,
        weights,
        k_fp8,
        k_scales,
        starts,
        ends,
        eff_heads,
        out,
        bool(clean_logits),
        bool(pdl),
    )


def fused_topk_enabled(
    n_heads: Optional[int] = None,
    head_dim: int = INDEX_HEAD_DIM,
    topk: Optional[int] = None,
) -> bool:
    """Return True iff the SM120 fused zero-dense-logit Radix-TopK indexer is available."""
    if not _env_enabled() or not _fused_topk_env_enabled():
        return False
    if head_dim != INDEX_HEAD_DIM:
        return False
    if n_heads is not None and n_heads not in SUPPORTED_HEADS:
        return False
    if topk is not None and not (0 < int(topk) <= FUSED_TOPK_MAX):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "sparse_mqa_indexer_ragged_topk_sm120")
        and hasattr(ext, "sparse_mqa_indexer_paged_topk_sm120")
    )


def _log_fused_topk_active_once(mode: str, num_heads: int, topk: int) -> None:
    global _LOGGED_FUSED_TOPK_ACTIVE
    if not _LOGGED_FUSED_TOPK_ACTIVE:
        _LOGGED_FUSED_TOPK_ACTIVE = True
        logger.info(
            "Quasar: SM120 AOT Fused BQ=64 In-SMEM 10+10+6+6 Radix-TopK Sparse-MQA Indexer active "
            "(first=%s, H=%d, D=128, topk=%d, 0 dense HBM logits)",
            mode,
            num_heads,
            topk,
        )


def sparse_mqa_indexer_ragged_topk_sm120(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    topk: int = FUSED_TOPK_MAX,
    *,
    num_heads: int = 0,
    out: Optional[torch.Tensor] = None,
    pdl: bool = True,
) -> torch.Tensor:
    """Fused ragged FP8 Sparse-MQA indexer + exact in-SMEM 10+10+6+6 Radix-TopK.

    Eliminates materializing the dense ``[M, K]`` FP32 logit matrix in HBM.
    Returns ``int32`` packed key indices ``[M, topk]`` within ``[starts[r], ends[r])``,
    padded with ``-1`` when ``ends[r] - starts[r] < topk``.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_indexer_ragged_topk_sm120"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_indexer_ragged_topk_sm120 is not compiled in this Quasar build"
        )
    k_fp8, k_scales = kv
    eff_heads = int(num_heads) if num_heads > 0 else int(q.shape[1])
    _log_fused_topk_active_once("ragged_topk", eff_heads, int(topk))
    if starts.dtype != torch.int32:
        starts = starts.to(torch.int32)
    if ends.dtype != torch.int32:
        ends = ends.to(torch.int32)
    return ext.sparse_mqa_indexer_ragged_topk_sm120(
        q,
        weights,
        k_fp8,
        k_scales,
        starts,
        ends,
        int(topk),
        eff_heads,
        out,
        bool(pdl),
    )


def sparse_mqa_indexer_paged_topk_sm120(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    topk: int = FUSED_TOPK_MAX,
    *,
    num_heads: int = 0,
    row_to_req: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    pdl: bool = True,
) -> torch.Tensor:
    """Fused paged FP8 Sparse-MQA indexer + exact in-SMEM 10+10+6+6 Radix-TopK.

    Eliminates materializing the dense ``[M, score_width]`` FP32 logit matrix in HBM.
    Returns ``int32`` logical token indices ``[M, topk]`` within ``[0, context_lens[r])``,
    padded with ``-1`` when ``context_lens[r] < topk``.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_indexer_paged_topk_sm120"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_indexer_paged_topk_sm120 is not compiled in this Quasar build"
        )
    eff_heads = int(num_heads) if num_heads > 0 else int(q.shape[-2])
    _log_fused_topk_active_once("paged_topk", eff_heads, int(topk))
    if context_lens.dtype != torch.int32:
        context_lens = context_lens.to(torch.int32)
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    if row_to_req is not None and row_to_req.dtype != torch.int32:
        row_to_req = row_to_req.to(torch.int32)
    return ext.sparse_mqa_indexer_paged_topk_sm120(
        q,
        weights,
        k_cache,
        block_table,
        context_lens,
        int(topk),
        eff_heads,
        row_to_req,
        out,
        bool(pdl),
    )


def bf16_indexer_topk_enabled(
    n_heads: Optional[int] = None,
    head_dim: int = INDEX_HEAD_DIM,
    topk: Optional[int] = None,
) -> bool:
    """Return True iff the 2-kernel BF16-score + 11+5-bit Radix Top-K indexer is enabled."""
    if not _env_enabled() or not _bf16_topk_env_enabled():
        return False
    if head_dim != INDEX_HEAD_DIM:
        return False
    if n_heads is not None and n_heads not in SUPPORTED_HEADS:
        return False
    if topk is not None and not (0 < int(topk) <= FUSED_TOPK_MAX):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "sparse_mqa_indexer_ragged_bf16_topk_slots_sm120")
        and hasattr(ext, "sparse_mqa_indexer_ragged_bf16_sm120")
        and hasattr(ext, "sparse_mqa_bf16_radix_topk_slots_sm120")
    )


def _log_bf16_topk_active_once(num_heads: int, topk: int) -> None:
    global _LOGGED_BF16_TOPK_ACTIVE
    if not _LOGGED_BF16_TOPK_ACTIVE:
        _LOGGED_BF16_TOPK_ACTIVE = True
        logger.info(
            "Quasar: SM120 2-Kernel BF16-Score Indexer + 11+5-bit Radix Top-K "
            "with inline page_table gather active (H=%d, D=128, topk=%d)",
            num_heads,
            topk,
        )


def sparse_mqa_indexer_ragged_bf16_sm120(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    *,
    num_heads: int = 0,
    out: Optional[torch.Tensor] = None,
    clean_logits: bool = False,
    pdl: bool = True,
) -> torch.Tensor:
    """Compute ragged FP8 Sparse-MQA indexer logits directly in BF16 (2x lower score BW)."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_indexer_ragged_bf16_sm120"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_indexer_ragged_bf16_sm120 is not compiled in this Quasar build"
        )
    k_fp8, k_scales = kv
    eff_heads = int(num_heads) if num_heads > 0 else int(q.shape[1])
    if starts.dtype != torch.int32:
        starts = starts.to(torch.int32)
    if ends.dtype != torch.int32:
        ends = ends.to(torch.int32)
    return ext.sparse_mqa_indexer_ragged_bf16_sm120(
        q,
        weights,
        k_fp8,
        k_scales,
        starts,
        ends,
        eff_heads,
        out,
        bool(clean_logits),
        bool(pdl),
    )


def sparse_mqa_bf16_radix_topk_slots_sm120(
    scores: torch.Tensor,
    ends: torch.Tensor,
    *,
    starts: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    row_to_batch: Optional[torch.Tensor] = None,
    topk: int = FUSED_TOPK_MAX,
    page_size: int = INDEX_PAGE_SIZE,
    out: Optional[torch.Tensor] = None,
    pdl: bool = True,
) -> torch.Tensor:
    """2-pass 11+5-bit Radix Top-K over BF16 scores with inline ``page_table`` gather."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_bf16_radix_topk_slots_sm120"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_bf16_radix_topk_slots_sm120 is not compiled in this Quasar build"
        )
    if starts is not None and starts.dtype != torch.int32:
        starts = starts.to(torch.int32)
    if ends.dtype != torch.int32:
        ends = ends.to(torch.int32)
    if page_table is not None:
        if page_table.dtype != torch.int32:
            page_table = page_table.to(torch.int32)
        if page_table.stride(1) != 1:
            page_table = page_table.contiguous()
    if row_to_batch is not None and row_to_batch.dtype != torch.int32:
        row_to_batch = row_to_batch.to(torch.int32)
    return ext.sparse_mqa_bf16_radix_topk_slots_sm120(
        scores,
        starts,
        ends,
        page_table,
        row_to_batch,
        int(topk),
        int(page_size),
        out,
        bool(pdl),
    )


def sparse_mqa_indexer_ragged_bf16_topk_slots_sm120(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    *,
    page_table: Optional[torch.Tensor] = None,
    row_to_batch: Optional[torch.Tensor] = None,
    topk: int = FUSED_TOPK_MAX,
    num_heads: int = 0,
    page_size: int = INDEX_PAGE_SIZE,
    out: Optional[torch.Tensor] = None,
    pdl: bool = True,
) -> torch.Tensor:
    """2-kernel PDL-chained BF16-score Indexer + 11+5-bit Radix Top-K with inline page_table gather.

    Directly emits physical KV slot indices (or logical token positions when
    ``page_table is None``) in ``[M, topk] int32`` with ``-1`` padding when
    ``ends[r] - starts[r] < topk``. Eliminates both 2x FP32 score HBM traffic
    and the 3rd ``packed_topk_to_slots`` kernel launch.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_indexer_ragged_bf16_topk_slots_sm120"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_indexer_ragged_bf16_topk_slots_sm120 is not compiled in this Quasar build"
        )
    k_fp8, k_scales = kv
    eff_heads = int(num_heads) if num_heads > 0 else int(q.shape[1])
    _log_bf16_topk_active_once(eff_heads, int(topk))
    if starts.dtype != torch.int32:
        starts = starts.to(torch.int32)
    if ends.dtype != torch.int32:
        ends = ends.to(torch.int32)
    if page_table is not None:
        if page_table.dtype != torch.int32:
            page_table = page_table.to(torch.int32)
        if page_table.stride(1) != 1:
            page_table = page_table.contiguous()
    if row_to_batch is not None and row_to_batch.dtype != torch.int32:
        row_to_batch = row_to_batch.to(torch.int32)
    return ext.sparse_mqa_indexer_ragged_bf16_topk_slots_sm120(
        q,
        weights,
        k_fp8,
        k_scales,
        starts,
        ends,
        page_table,
        row_to_batch,
        int(topk),
        eff_heads,
        int(page_size),
        out,
        bool(pdl),
    )


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _packed_topk_to_slots_kernel(
        idx_ptr,
        out_ptr,
        starts_ptr,
        req_ptr,
        pt_ptr,
        idx_stride_row,
        out_stride_row,
        pt_stride_row,
        topk,
        HAS_STARTS: tl.constexpr,
        HAS_REQ: tl.constexpr,
        HAS_PT: tl.constexpr,
        PAGE_SHIFT: tl.constexpr,
        PAGE_MASK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        start_val = tl.load(starts_ptr + row) if HAS_STARTS else 0
        req_id = tl.load(req_ptr + row) if HAS_REQ else row
        pt_row_base = req_id.to(tl.int64) * pt_stride_row
        idx_row_base = row.to(tl.int64) * idx_stride_row
        out_row_base = row.to(tl.int64) * out_stride_row

        for col_start in range(0, topk, BLOCK_K):
            cols = col_start + tl.arange(0, BLOCK_K)
            mask = cols < topk
            raw = tl.load(idx_ptr + idx_row_base + cols, mask=mask, other=-1)
            valid = mask & (raw >= 0)
            pos = tl.where(valid, raw - start_val, 0)
            if HAS_PT:
                pg = tl.load(
                    pt_ptr + pt_row_base + (pos >> PAGE_SHIFT),
                    mask=valid,
                    other=0,
                )
                slot = (pg << PAGE_SHIFT) | (pos & PAGE_MASK)
                res = tl.where(valid, slot, -1)
            else:
                res = tl.where(valid, pos, -1)
            tl.store(out_ptr + out_row_base + cols, res, mask=mask)

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def packed_topk_to_slots_sm120(
    packed_indices: torch.Tensor,
    page_table: Optional[torch.Tensor],
    *,
    starts: Optional[torch.Tensor] = None,
    row_to_batch: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    page_size: int = INDEX_PAGE_SIZE,
) -> torch.Tensor:
    """Single-launch transform of fused top-k packed/logical indices to physical KV slots.

    Maps each valid ``idx >= 0`` via ``pos = idx - starts[r]`` (or ``idx`` when
    ``starts is None``), then looks up ``page_table[b, pos // page_size] * page_size +
    (pos % page_size)`` (or outputs logical ``pos`` when ``page_table is None``).
    Invalid entries (``idx < 0``) remain ``-1``.
    """
    num_rows, topk = int(packed_indices.shape[0]), int(packed_indices.shape[1])
    if out is None:
        out = torch.empty_like(packed_indices)
    if num_rows == 0 or topk == 0:
        return out
    if starts is not None and starts.dtype != torch.int32:
        starts = starts.to(torch.int32)
    if row_to_batch is not None and row_to_batch.dtype != torch.int32:
        row_to_batch = row_to_batch.to(torch.int32)
    if page_table is not None:
        if page_table.dtype != torch.int32:
            page_table = page_table.to(torch.int32)
        if page_table.stride(1) != 1:
            page_table = page_table.contiguous()

    is_pow2_page = page_size > 0 and (page_size & (page_size - 1)) == 0
    if _HAS_TRITON and packed_indices.is_cuda and is_pow2_page:
        page_shift = page_size.bit_length() - 1
        page_mask = page_size - 1
        block_k = 1024 if topk >= 1024 else 256
        dummy = packed_indices
        _packed_topk_to_slots_kernel[(num_rows,)](
            packed_indices,
            out,
            starts if starts is not None else dummy,
            row_to_batch if row_to_batch is not None else dummy,
            page_table if page_table is not None else dummy,
            int(packed_indices.stride(0)),
            int(out.stride(0)),
            int(page_table.stride(0)) if page_table is not None else 0,
            topk,
            HAS_STARTS=starts is not None,
            HAS_REQ=row_to_batch is not None,
            HAS_PT=page_table is not None,
            PAGE_SHIFT=page_shift,
            PAGE_MASK=page_mask,
            BLOCK_K=block_k,
            num_warps=8 if block_k == 1024 else 4,
        )
        return out

    valid = packed_indices >= 0
    pos = packed_indices - starts[:, None] if starts is not None else packed_indices
    if page_table is None:
        out.copy_(pos.masked_fill(~valid, -1))
        return out
    pos_clamped = pos.clamp_min(0)
    req_idx = (
        row_to_batch
        if row_to_batch is not None
        else torch.arange(num_rows, device=packed_indices.device, dtype=torch.int32)
    )
    pages = page_table[req_idx[:, None], pos_clamped // page_size]
    slots = pages * page_size + (pos_clamped % page_size)
    out.copy_(slots.masked_fill(~valid, -1))
    return out


def verify_and_benchmark_fused_topk(
    *,
    num_heads: int = 4,
    topk: int = FUSED_TOPK_MAX,
    verify_lengths: tuple[int, ...] = (512, 2048, 4096, 16384, 65536, 103438),
    verify_qs: tuple[int, ...] = (1, 16, 1024, 4096),
    bench_q: int = 4096,
    bench_lengths: tuple[int, ...] = (65536, 103438),
    warmup: int = 5,
    iters: int = 20,
    seed: int = 42,
) -> dict:
    """Verify exact Top-K set overlap & benchmark cold-L2 speedup on SM120/SM121.

    1. Verifies exact Top-2048 set overlap (>= 99.99% / 100.0% exact match, with
       boundary-tie score-cutoff verification = 100.0%) of
       ``sparse_mqa_indexer_ragged_topk_sm120`` against
       ``sparse_mqa_indexer_ragged_sm120(..., clean_logits=True) + torch.topk``
       across ``L in {512, 2048, 4096, 16384, 65536, 103438}`` and
       ``Q in {1, 16, 1024, 4096}`` (plus paged verification).
    2. Benchmarks cold-L2 latency of fused ``sparse_mqa_indexer_ragged_topk_sm120``
       vs separate ``sparse_mqa_indexer_ragged_sm120 + fast_topk_v2`` (or ``torch.topk``
       fallback) at ``Q=4096, L in {65536, 103438}``.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("verify_and_benchmark_fused_topk requires a CUDA GPU")
    if not fused_topk_enabled(n_heads=num_heads, topk=topk):
        raise RuntimeError(
            "Fused SM120 Radix-TopK indexer is not enabled/compiled on this device"
        )

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    results: dict = {"verify": [], "benchmark": []}

    # --- 1. Exactness Verification ---
    print(
        f"[verify] H={num_heads}, D={INDEX_HEAD_DIM}, topk={topk}, "
        f"Ls={verify_lengths}, Qs={verify_qs}"
    )
    for kv_len in verify_lengths:
        k_fp8 = torch.randn(
            (kv_len, INDEX_HEAD_DIM), device=device, dtype=torch.float32, generator=gen
        ).clamp(-3.0, 3.0).to(torch.float8_e4m3fn)
        k_scales = (
            torch.rand((kv_len,), device=device, dtype=torch.float32, generator=gen) * 0.5
            + 0.25
        )
        for q_len in verify_qs:
            q_fp8 = torch.randn(
                (q_len, num_heads, INDEX_HEAD_DIM),
                device=device,
                dtype=torch.float32,
                generator=gen,
            ).clamp(-3.0, 3.0).to(torch.float8_e4m3fn)
            weights = (
                torch.rand((q_len, num_heads), device=device, dtype=torch.float32, generator=gen)
                + 0.1
            )
            starts = torch.zeros((q_len,), device=device, dtype=torch.int32)
            # Causal prefill ends: query i sees [0, max(1, kv_len - q_len + i + 1))
            base_pos = max(1, kv_len - q_len + 1)
            ends = (
                torch.arange(q_len, device=device, dtype=torch.int32) + base_pos
            ).clamp(max=kv_len)

            fused_idx = sparse_mqa_indexer_ragged_topk_sm120(
                q_fp8, (k_fp8, k_scales), weights, starts, ends, topk=topk, num_heads=num_heads
            )
            torch.cuda.synchronize()

            # Chunk reference scoring to bound verification VRAM on any GPU.
            ref_chunk = max(1, min(q_len, (256 << 20) // max(1, 4 * kv_len)))
            total_slots = 0
            exact_matches = 0
            cutoff_valid_matches = 0
            pad_errors = 0

            for r0 in range(0, q_len, ref_chunk):
                r1 = min(q_len, r0 + ref_chunk)
                ref_scores = sparse_mqa_indexer_ragged_sm120(
                    q_fp8[r0:r1],
                    (k_fp8, k_scales),
                    weights[r0:r1],
                    starts[r0:r1],
                    ends[r0:r1],
                    num_heads=num_heads,
                    clean_logits=True,
                )
                k_eff = min(topk, kv_len)
                ref_vals, ref_idx = torch.topk(ref_scores, k=k_eff, dim=-1, largest=True, sorted=True)
                ref_idx_cpu = ref_idx.to(torch.int32).cpu()
                ref_scores_cpu = ref_scores.cpu()
                ref_vals_cpu = ref_vals.cpu()
                fused_cpu = fused_idx[r0:r1].cpu()
                ends_cpu = ends[r0:r1].cpu()

                for local_r in range(r1 - r0):
                    vlen = int(ends_cpu[local_r].item())
                    exp_valid = min(vlen, topk)
                    f_row = fused_cpu[local_r]
                    f_valid = f_row[f_row >= 0].tolist()
                    f_pad = (f_row < 0).sum().item()
                    if len(f_valid) != exp_valid or f_pad != (topk - exp_valid):
                        pad_errors += 1
                    f_set = set(f_valid)
                    if len(f_set) != len(f_valid):
                        pad_errors += 1

                    if vlen <= topk:
                        r_set = set(range(vlen))
                        overlap = len(f_set & r_set)
                        exact_matches += overlap
                        cutoff_valid_matches += overlap
                        total_slots += exp_valid
                    else:
                        r_list = ref_idx_cpu[local_r, :exp_valid].tolist()
                        r_set = set(r_list)
                        overlap = len(f_set & r_set)
                        exact_matches += overlap
                        total_slots += exp_valid
                        # For any boundary tie, confirm fused element score == ref kth cutoff.
                        if overlap == exp_valid:
                            cutoff_valid_matches += exp_valid
                        else:
                            kth_val = float(ref_vals_cpu[local_r, exp_valid - 1].item())
                            extra_ok = 0
                            for idx_val in f_set - r_set:
                                if float(ref_scores_cpu[local_r, idx_val].item()) >= kth_val - 1e-6:
                                    extra_ok += 1
                            cutoff_valid_matches += overlap + extra_ok
                del ref_scores

            overlap_pct = 100.0 * exact_matches / max(1, total_slots)
            valid_pct = 100.0 * cutoff_valid_matches / max(1, total_slots)
            rec = {
                "Q": q_len,
                "L": kv_len,
                "overlap_pct": overlap_pct,
                "cutoff_valid_pct": valid_pct,
                "pad_errors": pad_errors,
            }
            results["verify"].append(rec)
            print(
                f"  Q={q_len:4d} L={kv_len:6d} | set_overlap={overlap_pct:7.4f}% "
                f"| cutoff_valid={valid_pct:7.4f}% | pad_err={pad_errors}"
            )
            assert pad_errors == 0, f"Padding/duplicate error at Q={q_len}, L={kv_len}"
            assert valid_pct >= 99.99, (
                f"Cutoff validity {valid_pct:.4f}% < 99.99% at Q={q_len}, L={kv_len}"
            )

    # Also verify paged fused topk at representative BQ=64 + Split-K shape (Q=128, L=16384).
    pg_l = 16384
    pg_q = 128
    num_pg = (pg_l + INDEX_PAGE_SIZE - 1) // INDEX_PAGE_SIZE
    k_cache = torch.empty((num_pg, INDEX_PAGE_SIZE * (INDEX_HEAD_DIM + 4)), device=device, dtype=torch.uint8)
    k_flat = torch.randn((pg_l, INDEX_HEAD_DIM), device=device, dtype=torch.float32, generator=gen).clamp(-3.0, 3.0).to(torch.float8_e4m3fn)
    ks_flat = torch.rand((pg_l,), device=device, dtype=torch.float32, generator=gen) * 0.5 + 0.25
    k_cache[:, : INDEX_PAGE_SIZE * INDEX_HEAD_DIM].copy_(
        k_flat.view(torch.uint8).reshape(num_pg, INDEX_PAGE_SIZE * INDEX_HEAD_DIM)
    )
    k_cache[:, INDEX_PAGE_SIZE * INDEX_HEAD_DIM :].copy_(
        ks_flat.view(torch.uint8).reshape(num_pg, INDEX_PAGE_SIZE * 4)
    )
    perm_pages = torch.randperm(num_pg, device=device, dtype=torch.int32, generator=gen).unsqueeze(0)
    # Re-pack k_cache according to perm_pages so physical != logical
    k_cache_perm = torch.empty_like(k_cache)
    k_cache_perm[perm_pages[0]] = k_cache
    q_pg = torch.randn((pg_q, num_heads, INDEX_HEAD_DIM), device=device, dtype=torch.float32, generator=gen).clamp(-3.0, 3.0).to(torch.float8_e4m3fn)
    w_pg = torch.rand((pg_q, num_heads), device=device, dtype=torch.float32, generator=gen) + 0.1
    ctx_pg = torch.arange(pg_l - pg_q + 1, pg_l + 1, device=device, dtype=torch.int32)
    r2r_pg = torch.zeros((pg_q,), device=device, dtype=torch.int32)
    fused_pg = sparse_mqa_indexer_paged_topk_sm120(
        q_pg, w_pg, k_cache_perm, perm_pages, ctx_pg, topk=topk, num_heads=num_heads, row_to_req=r2r_pg
    )
    ref_pg_scores = sparse_mqa_indexer_paged_sm120(
        q_pg, w_pg, k_cache_perm, perm_pages, ctx_pg, num_heads=num_heads, row_to_req=r2r_pg, clean_logits=True
    )
    ref_pg_vals, ref_pg_idx = torch.topk(ref_pg_scores, k=topk, dim=-1, largest=True, sorted=True)
    pg_ok = 0
    for r in range(pg_q):
        f_set = set(fused_pg[r].cpu().tolist())
        r_set = set(ref_pg_idx[r].cpu().tolist())
        kth = float(ref_pg_vals[r, -1].item())
        overlap = len(f_set & r_set)
        extra = sum(1 for i in (f_set - r_set) if float(ref_pg_scores[r, i].item()) >= kth - 1e-6)
        pg_ok += overlap + extra
    pg_pct = 100.0 * pg_ok / (pg_q * topk)
    print(f"  [paged] Q={pg_q} L={pg_l} | cutoff_valid={pg_pct:7.4f}%")
    assert pg_pct >= 99.99, f"Paged cutoff validity {pg_pct:.4f}% < 99.99%"

    # --- 2. Cold-L2 Speedup Benchmark ---
    try:
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_packed_v2

        has_fast_topk_v2 = True
    except Exception:
        topk_transform_packed_v2 = None
        has_fast_topk_v2 = False

    l2_flush = torch.empty((256 << 20) // 4, device=device, dtype=torch.int32)
    print(
        f"\n[benchmark] Cold-L2 Q={bench_q}, Ls={bench_lengths}, "
        f"ref_topk={'fast_topk_v2' if has_fast_topk_v2 else 'torch.topk'}"
    )
    for kv_len in bench_lengths:
        k_fp8 = torch.randn(
            (kv_len, INDEX_HEAD_DIM), device=device, dtype=torch.float32, generator=gen
        ).clamp(-3.0, 3.0).to(torch.float8_e4m3fn)
        k_scales = (
            torch.rand((kv_len,), device=device, dtype=torch.float32, generator=gen) * 0.5 + 0.25
        )
        q_fp8 = torch.randn(
            (bench_q, num_heads, INDEX_HEAD_DIM),
            device=device,
            dtype=torch.float32,
            generator=gen,
        ).clamp(-3.0, 3.0).to(torch.float8_e4m3fn)
        weights = (
            torch.rand((bench_q, num_heads), device=device, dtype=torch.float32, generator=gen) + 0.1
        )
        starts = torch.zeros((bench_q,), device=device, dtype=torch.int32)
        ends = torch.arange(kv_len - bench_q + 1, kv_len + 1, device=device, dtype=torch.int32)
        num_pages = (kv_len + INDEX_PAGE_SIZE - 1) // INDEX_PAGE_SIZE
        page_table = torch.arange(num_pages, device=device, dtype=torch.int32).unsqueeze(0)
        row_to_batch = torch.zeros((bench_q,), device=device, dtype=torch.int32)
        out_fused = torch.empty((bench_q, topk), device=device, dtype=torch.int32)
        out_slots = torch.empty((bench_q, topk), device=device, dtype=torch.int32)

        def _run_fused():
            sparse_mqa_indexer_ragged_topk_sm120(
                q_fp8, (k_fp8, k_scales), weights, starts, ends,
                topk=topk, num_heads=num_heads, out=out_fused,
            )

        def _run_fused_plus_slots():
            sparse_mqa_indexer_ragged_topk_sm120(
                q_fp8, (k_fp8, k_scales), weights, starts, ends,
                topk=topk, num_heads=num_heads, out=out_fused,
            )
            packed_topk_to_slots_sm120(
                out_fused, page_table, starts=starts, row_to_batch=row_to_batch, out=out_slots
            )

        # Align score_stride to 4 floats (16 B) so fast_topk_v2 float4 loads work
        # for non-multiple-of-4 lengths such as L=103438 (103438 % 4 == 2).
        sep_chunk = max(1, (512 << 20) // (4 * kv_len))
        aligned_width = (kv_len + 3) & ~3
        sep_score_buf = torch.empty(
            (min(bench_q, sep_chunk), aligned_width), device=device, dtype=torch.float32
        )

        def _run_separate():
            for s in range(0, bench_q, sep_chunk):
                e = min(bench_q, s + sep_chunk)
                scores = sparse_mqa_indexer_ragged_sm120(
                    q_fp8[s:e],
                    (k_fp8, k_scales),
                    weights[s:e],
                    starts[s:e],
                    ends[s:e],
                    num_heads=num_heads,
                    out=sep_score_buf[: e - s],
                    clean_logits=not has_fast_topk_v2,
                )
                if has_fast_topk_v2:
                    topk_transform_packed_v2(
                        scores,
                        ends[s:e],
                        page_table,
                        out_slots[s:e],
                        INDEX_PAGE_SIZE,
                        row_starts=starts[s:e],
                        row_to_batch=row_to_batch[s:e],
                    )
                else:
                    _, idx = torch.topk(
                        scores[:, :kv_len], k=topk, dim=-1, largest=True, sorted=False
                    )
                    out_slots[s:e].copy_(idx.to(torch.int32))

        def _time_cold(fn):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            times_ms = []
            for _ in range(iters):
                l2_flush.zero_()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize()
                times_ms.append(ev0.elapsed_time(ev1))
            times_ms.sort()
            return times_ms[len(times_ms) // 2]

        t_fused = _time_cold(_run_fused)
        t_fused_slots = _time_cold(_run_fused_plus_slots)
        t_sep = _time_cold(_run_separate)
        speedup = t_sep / max(t_fused_slots, 1e-6)
        brec = {
            "Q": bench_q,
            "L": kv_len,
            "fused_ms": t_fused,
            "fused_plus_slots_ms": t_fused_slots,
            "separate_ms": t_sep,
            "speedup": speedup,
            "ref_topk": "fast_topk_v2" if has_fast_topk_v2 else "torch.topk",
        }
        results["benchmark"].append(brec)
        print(
            f"  Q={bench_q} L={kv_len:6d} | fused={t_fused:6.3f} ms "
            f"| fused+slots={t_fused_slots:6.3f} ms | separate={t_sep:6.3f} ms "
            f"| speedup={speedup:5.2f}x"
        )

    return results


if __name__ == "__main__":
    verify_and_benchmark_fused_topk()
