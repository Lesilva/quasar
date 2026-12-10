"""Online NVFP4 Marlin draft ``lm_head`` & zero-concat two-stage Top-K.

Provides:
  1. ``resolve_draft_lm_head_dtype()`` reading ``QUASAR_DRAFT_LM_HEAD_DTYPE``
     (``"auto"`` | ``"nvfp4"`` | ``"fp8"`` | ``"bf16"``): auto-enables NVFP4 on
     SM121 (GB10 / DGX Spark, 273 GB/s -> -1.3 to -3.9 ms/step) while keeping
     the default rowwise-FP8 path on SM120 (PRO 6000 / PRO 5000 / RTX 5090)
     unless the user opts in explicitly.
  2. ``NVFP4MarlinDraftHead``: wraps ``flashinfer.nvfp4_quantize`` (linear
     scale layout) + ``prepare_nvfp4_layer_for_marlin`` +
     ``apply_fp4_marlin_linear`` (W4A16, ~0.5625 B/param, 100% CUDA-graph-safe).
     Supports both dense BF16/FP16 and Quasar SM120 rowwise-FP8 weights via
     chunked dequantization so peak extra VRAM stays < 100 MB.
  3. ``two_stage_candidate_topk``: zero-concat two-stage Top-K (and optional
     exact combined log-sum-exp partition) for Split Static NVFP4 Marlin Base +
     Dynamic CLOCK-2 Ring Tail without ever materializing an
     ``[M, N_base + N_dyn]`` logits concatenation buffer.
"""
from __future__ import annotations

import logging
import os
from typing import Callable, Optional, Tuple

import torch
from torch import nn

logger = logging.getLogger(__name__)

_NVFP4_MAX = float(torch.finfo(torch.float8_e4m3fn).max) * 6.0
_VALID_EXPLICIT_DTYPES = frozenset({"nvfp4", "fp8", "bf16"})
_DEQUANT_CHUNK_BUDGET_BYTES = 64 * 1024 * 1024


def resolve_draft_lm_head_dtype(
    *,
    env_val: Optional[str] = None,
    cuda_available: Optional[bool] = None,
    capability: Optional[Tuple[int, int]] = None,
) -> str:
    """Resolve effective DFlash2 draft ``lm_head`` dtype mode.

    Reads ``QUASAR_DRAFT_LM_HEAD_DTYPE``:
      - ``"nvfp4"`` / ``"fp8"`` / ``"bf16"`` -> returned verbatim.
      - ``"auto"`` (default) / ``""`` / ``"default"`` -> returns ``"nvfp4"`` on
        SM121 (GB10 / DGX Spark) and ``"default"`` elsewhere (preserving SM120
        rowwise-FP8 default on PRO 6000 / PRO 5000 / RTX 5090).
    """
    raw = (
        os.environ.get("QUASAR_DRAFT_LM_HEAD_DTYPE", "auto")
        if env_val is None
        else env_val
    )
    mode = raw.strip().lower()
    if mode in _VALID_EXPLICIT_DTYPES:
        return mode
    if mode not in ("", "auto", "default"):
        logger.warning(
            "Quasar: ignoring unknown QUASAR_DRAFT_LM_HEAD_DTYPE=%r; using 'auto'.",
            raw,
        )
    cuda_ok = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    if not cuda_ok:
        return "default"
    cap = torch.cuda.get_device_capability() if capability is None else capability
    if cap == (12, 1):
        return "nvfp4"
    return "default"


class _MarlinNVFP4Layer(nn.Module):
    """Minimal module matching fields mutated by ``prepare_nvfp4_layer_for_marlin``."""

    def __init__(
        self,
        *,
        output_size_per_partition: int,
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_global_scale: torch.Tensor,
    ) -> None:
        super().__init__()
        self.output_size_per_partition = int(output_size_per_partition)
        self.input_size_per_partition = int(input_size_per_partition)
        self.params_dtype = params_dtype
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale = nn.Parameter(weight_scale, requires_grad=False)
        self.weight_global_scale = nn.Parameter(
            weight_global_scale, requires_grad=False
        )
        self.workspace: Optional[torch.Tensor] = None


def _quantize_weight_to_nvfp4_chunks(
    weight: torch.Tensor,
    *,
    rows: Optional[torch.Tensor],
    act_dtype: torch.dtype,
    chunk_rows: int,
    nvfp4_quantize_fn: Callable[..., Tuple[torch.Tensor, torch.Tensor]],
    sf_layout: object,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked global-amax + NVFP4 quantization (supports BF16/FP16 & SM120 rowwise-FP8).

    Bounds peak temporary VRAM to <= 64 MB by computing global amax and
    dequantizing/quantizing in fixed row chunks.
    """
    scale = getattr(weight, "_sm120_rowwise_scale", None)
    is_rowwise_fp8 = weight.dtype == torch.float8_e4m3fn and scale is not None
    n = int(rows.numel()) if rows is not None else int(weight.shape[0])
    k = int(weight.shape[1])
    device = weight.device
    rows_dev = rows.to(device=device, dtype=torch.long) if rows is not None else None

    budget_rows = max(128, _DEQUANT_CHUNK_BUDGET_BYTES // max(1, k * 4))
    eff_chunk = min(int(chunk_rows), budget_rows)
    eff_chunk = max(128, (eff_chunk // 128) * 128)

    with torch.no_grad():
        # Pass 1: exact global abs-max over the target rows without allocating
        # a full [N, K] BF16 dequant buffer.
        w_amax = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, n, eff_chunk):
            end = min(start + eff_chunk, n)
            if rows_dev is not None:
                idx = rows_dev[start:end]
                w_chunk = weight.index_select(0, idx)
                sc_chunk = scale.index_select(0, idx) if is_rowwise_fp8 else None
            else:
                w_chunk = weight[start:end]
                sc_chunk = scale[start:end] if is_rowwise_fp8 else None
            if sc_chunk is not None:
                chunk_max = (w_chunk.float().abs().amax(dim=1) * sc_chunk.abs()).amax()
            else:
                chunk_max = w_chunk.abs().amax().float()
            w_amax = torch.maximum(w_amax, chunk_max)

        w_amax = w_amax.clamp(min=1e-6)
        w_global_scale = (w_amax / _NVFP4_MAX).reshape(1)
        w_global_scale_inv = (_NVFP4_MAX / w_amax).reshape(1)

        # Pass 2: chunked NVFP4 quantization into linear scale layout.
        w_q: Optional[torch.Tensor] = None
        w_sf_fp8 = torch.empty((n, k // 16), dtype=torch.float8_e4m3fn, device=device)
        for start in range(0, n, eff_chunk):
            end = min(start + eff_chunk, n)
            chunk_n = end - start
            if rows_dev is not None:
                idx = rows_dev[start:end]
                w_chunk = weight.index_select(0, idx)
                sc_chunk = scale.index_select(0, idx) if is_rowwise_fp8 else None
            else:
                w_chunk = weight[start:end]
                sc_chunk = scale[start:end] if is_rowwise_fp8 else None
            if sc_chunk is not None:
                dense = (w_chunk.float() * sc_chunk[:, None]).to(act_dtype).contiguous()
            elif w_chunk.dtype != act_dtype:
                dense = w_chunk.to(act_dtype).contiguous()
            else:
                dense = w_chunk.contiguous()
            q_c, sf_c = nvfp4_quantize_fn(
                dense, w_global_scale_inv, sfLayout=sf_layout
            )
            if w_q is None:
                w_q = torch.empty((n, q_c.shape[1]), dtype=q_c.dtype, device=device)
            w_q[start:end] = q_c
            w_sf_fp8[start:end] = sf_c.view(torch.float8_e4m3fn).reshape(
                chunk_n, k // 16
            )

    assert w_q is not None
    return w_q, w_sf_fp8, w_global_scale


class NVFP4MarlinDraftHead:
    """Prebuilt NVFP4 Marlin W4A16 draft head projection (CUDA-graph-safe)."""

    def __init__(
        self,
        *,
        layer: nn.Module,
        size_n: int,
        size_k: int,
        params_dtype: torch.dtype,
        apply_fn: Callable[..., torch.Tensor],
    ) -> None:
        self._layer = layer
        self.size_n = int(size_n)
        self.size_k = int(size_k)
        self.params_dtype = params_dtype
        self._apply_fn = apply_fn

    @property
    def weight_bytes(self) -> int:
        return int(
            self._layer.weight.numel() * self._layer.weight.element_size()
            + self._layer.weight_scale.numel() * self._layer.weight_scale.element_size()
        )

    @classmethod
    def from_weight(
        cls,
        weight: Optional[torch.Tensor],
        *,
        rows: Optional[torch.Tensor] = None,
        params_dtype: Optional[torch.dtype] = None,
        chunk_rows: int = 16384,
    ) -> Optional["NVFP4MarlinDraftHead"]:
        """Quantize a 2D weight (or selected row subset) into NVFP4 Marlin format.

        Accepts either dense BF16/FP16 or Quasar SM120 rowwise-FP8 weights
        (carrying ``_sm120_rowwise_scale``). Dequantizes and quantizes in bounded
        row chunks so peak temporary VRAM stays well below 100 MB.

        Returns ``None`` cleanly when shape is not divisible by 128, input is not
        on CUDA, dtype is unsupported, or ``flashinfer`` / ``marlin_utils_fp4``
        is unavailable.
        """
        if weight is None or weight.ndim != 2 or not weight.is_cuda:
            return None

        scale = getattr(weight, "_sm120_rowwise_scale", None)
        is_rowwise_fp8 = weight.dtype == torch.float8_e4m3fn and scale is not None
        if not is_rowwise_fp8 and weight.dtype not in (torch.bfloat16, torch.float16):
            return None

        act_dtype = (
            (torch.bfloat16 if is_rowwise_fp8 else weight.dtype)
            if params_dtype is None
            else params_dtype
        )
        if act_dtype not in (torch.bfloat16, torch.float16):
            return None

        n = int(rows.numel()) if rows is not None else int(weight.shape[0])
        k = int(weight.shape[1])
        if n <= 0 or k <= 0 or (n % 128) != 0 or (k % 128) != 0:
            logger.debug(
                "NVFP4MarlinDraftHead skipped: incompatible shape (%d, %d); "
                "requires N %% 128 == 0 and K %% 128 == 0.",
                n,
                k,
            )
            return None

        try:
            from flashinfer import SfLayout, nvfp4_quantize
            from sglang.srt.layers.quantization.marlin_utils_fp4 import (
                apply_fp4_marlin_linear,
                prepare_nvfp4_layer_for_marlin,
            )
        except ImportError:
            return None

        w_q, w_sf_fp8, w_global_scale = _quantize_weight_to_nvfp4_chunks(
            weight,
            rows=rows,
            act_dtype=act_dtype,
            chunk_rows=chunk_rows,
            nvfp4_quantize_fn=nvfp4_quantize,
            sf_layout=SfLayout.layout_linear,
        )
        with torch.no_grad():
            layer = _MarlinNVFP4Layer(
                output_size_per_partition=n,
                input_size_per_partition=k,
                params_dtype=act_dtype,
                weight=w_q,
                weight_scale=w_sf_fp8,
                weight_global_scale=w_global_scale,
            )
            prepare_nvfp4_layer_for_marlin(layer)

        return cls(
            layer=layer,
            size_n=n,
            size_k=k,
            params_dtype=act_dtype,
            apply_fn=apply_fp4_marlin_linear,
        )

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project ``hidden`` [..., K] -> [..., N] via Marlin W4A16 GEMM."""
        h = hidden if hidden.dtype == self.params_dtype else hidden.to(self.params_dtype)
        if not h.is_contiguous():
            h = h.contiguous()
        return self._apply_fn(
            input=h,
            weight=self._layer.weight,
            weight_scale=self._layer.weight_scale,
            weight_global_scale=self._layer.weight_global_scale,
            workspace=self._layer.workspace,
            size_n=self.size_n,
            size_k=self.size_k,
            bias=None,
        )


def _fast_topk(
    logits: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Use SGLang's FlashInfer radix_topk on CUDA when available, else torch.topk."""
    if logits.is_cuda:
        try:
            from sglang.kernels.ops.sampling.topk import radix_topk

            return radix_topk(logits, k)
        except ImportError:
            pass
    return torch.topk(logits, k, dim=-1, sorted=True)


def _fast_topk_lse(
    logits: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-k values/indices and exact float32 log-sum-exp."""
    if logits.is_cuda:
        try:
            from sglang.kernels.ops.speculative.lilicorr import lilicorr_topk_lse

            return lilicorr_topk_lse(logits, k)
        except ImportError:
            pass
    vals, idx = _fast_topk(logits, k)
    lse = torch.logsumexp(logits.float(), dim=-1)
    return vals, idx, lse


def two_stage_candidate_topk(
    logits_base: torch.Tensor,
    logits_dyn: Optional[torch.Tensor],
    *,
    top_k: int,
    hot_token_ids: Optional[torch.Tensor],
    with_partition: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Zero-concat two-stage Top-K across static base + dynamic ring tail logits.

    Avoids allocating an ``[M, N_base + N_dyn]`` concatenated logits tensor:
      1. Base stage: ``_fast_topk(logits_base, top_k)`` over the large static base.
      2. Dynamic tail stage: ``torch.topk(logits_dyn, min(top_k, N_dyn))`` over
         the small dynamic tail, offsetting local indices by ``N_base``.
      3. Merge ``2 * top_k`` candidates per row and map local indices through
         ``hot_token_ids`` to global vocabulary token IDs.
      4. When ``with_partition=True``, computes the exact combined float32
         log-sum-exp via ``torch.logaddexp(lse_base, lse_dyn)``.

    Returns ``(global_ids, best_vals, lse)`` where ``lse`` is ``None`` unless
    ``with_partition=True``. 100% CUDA-graph-safe (zero host syncs).
    """
    k = int(top_k)
    n_base = int(logits_base.shape[-1])
    base_k = min(k, n_base)

    lse_base: Optional[torch.Tensor] = None
    if with_partition:
        base_vals, base_idx, lse_base = _fast_topk_lse(logits_base, base_k)
    else:
        base_vals, base_idx = _fast_topk(logits_base, base_k)
    base_idx = base_idx.long()

    has_dyn = logits_dyn is not None and int(logits_dyn.shape[-1]) > 0
    if not has_dyn:
        global_ids = (
            hot_token_ids[base_idx] if hot_token_ids is not None else base_idx
        )
        return global_ids, base_vals, lse_base

    assert logits_dyn is not None
    dyn_k = min(k, int(logits_dyn.shape[-1]))
    dyn_vals, dyn_idx = torch.topk(logits_dyn, k=dyn_k, dim=-1, sorted=True)
    dyn_idx = dyn_idx.long() + n_base

    merged_vals = torch.cat([base_vals.float(), dyn_vals.float()], dim=-1)
    merged_idx = torch.cat([base_idx, dyn_idx], dim=-1)
    merge_k = min(k, int(merged_vals.shape[-1]))
    best_vals, sel = torch.topk(merged_vals, k=merge_k, dim=-1, sorted=True)
    best_local = torch.gather(merged_idx, -1, sel)
    global_ids = (
        hot_token_ids[best_local] if hot_token_ids is not None else best_local
    )

    lse: Optional[torch.Tensor] = None
    if with_partition:
        assert lse_base is not None
        lse_dyn = torch.logsumexp(logits_dyn.float(), dim=-1)
        lse = torch.logaddexp(lse_base.float(), lse_dyn)

    return global_ids, best_vals, lse


__all__ = [
    "NVFP4MarlinDraftHead",
    "resolve_draft_lm_head_dtype",
    "two_stage_candidate_topk",
]
