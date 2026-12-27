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

_LOGGED_ACTIVE = False


def _env_enabled() -> bool:
    return os.environ.get("QUASAR_SPARSE_MQA_INDEXER_SM120", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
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
