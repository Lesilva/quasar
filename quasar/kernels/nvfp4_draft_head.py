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

try:
    import triton
    import triton.language as tl
    from quasar.kernels._pdl import _HAS_GDC, pdl_trigger, pdl_wait

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_GDC = False
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

_NVFP4_MAX = float(torch.finfo(torch.float8_e4m3fn).max) * 6.0
_VALID_EXPLICIT_DTYPES = frozenset({"nvfp4", "fp8", "bf16"})
_DEQUANT_CHUNK_BUDGET_BYTES = 64 * 1024 * 1024
_FUSED_TWO_STAGE_MAX_K = 256
_SM_GE90_CACHE: dict[int, bool] = {}


def fused_two_stage_enabled() -> bool:
    """1-flag killswitch for 1-kernel Triton PDL dynamic-tail merge in two_stage_candidate_topk."""
    return os.environ.get("QUASAR_NVFP4_FUSED_TWO_STAGE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _device_sm_ge90(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM_GE90_CACHE.get(idx)
    if cached is None:
        major, _minor = torch.cuda.get_device_capability(idx)
        cached = major >= 9
        _SM_GE90_CACHE[idx] = cached
    return cached


def fused_two_stage_pdl_enabled(device: torch.device) -> bool:
    """Resolve Triton PDL for fused two-stage merge (default 1 on SM90+ when GDC is available)."""
    if not _HAS_GDC or device.type != "cuda":
        return False
    raw = os.environ.get("QUASAR_NVFP4_FUSED_TWO_STAGE_PDL", "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    return _device_sm_ge90(device)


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

            if logits.ndim != 2:
                lead = logits.shape[:-1]
                v2d, i2d = radix_topk(logits.reshape(-1, logits.shape[-1]), k)
                return v2d.reshape(*lead, k), i2d.reshape(*lead, k)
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

            if logits.ndim != 2:
                lead = logits.shape[:-1]
                v2d, i2d, lse1d = lilicorr_topk_lse(
                    logits.reshape(-1, logits.shape[-1]), k
                )
                return v2d.reshape(*lead, k), i2d.reshape(*lead, k), lse1d.reshape(*lead)
            return lilicorr_topk_lse(logits, k)
        except ImportError:
            pass
    vals, idx = _fast_topk(logits, k)
    lse = torch.logsumexp(logits.float(), dim=-1)
    return vals, idx, lse


if _HAS_TRITON:

    @triton.jit
    def _pack_desc_key_i64(val_f32, idx_i64):
        """Pack (float32 val DESC, uint32 idx ASC) into a sortable signed int64 key.

        Canonicalizes -0.0 -> +0.0 so -0.0 and +0.0 tie-break strictly by ascending idx.
        Every float32 value (including -inf, negative floats < -2.0, subnormals, +inf)
        with idx in [0, 2^32 - 1] maps strictly above MIN_I64 = -(1 << 63), which serves
        as the out-of-bounds padding sentinel.
        """
        v = tl.where(val_f32 == 0.0, 0.0, val_f32).to(tl.float32)
        bits = v.to(tl.int32, bitcast=True)
        sign_mask = tl.full((), 0x7FFFFFFF, tl.int32)
        ordered = tl.where(bits < 0, bits ^ sign_mask, bits)
        mask32 = tl.full((), 0xFFFFFFFF, tl.int64)
        hi = ordered.to(tl.int64) << 32
        lo = (mask32 - idx_i64) & mask32
        return hi | lo

    @triton.jit
    def _unpack_desc_key_i64(key_i64):
        """Exact inverse of `_pack_desc_key_i64` -> (float32 val, int64 idx)."""
        ordered = (key_i64 >> 32).to(tl.int32)
        sign_mask = tl.full((), 0x7FFFFFFF, tl.int32)
        bits = tl.where(ordered < 0, ordered ^ sign_mask, ordered)
        val_f32 = bits.to(tl.float32, bitcast=True)
        mask32 = tl.full((), 0xFFFFFFFF, tl.int64)
        lo = key_i64 & mask32
        idx_i64 = mask32 - lo
        return val_f32, idx_i64

    @triton.jit
    def _fused_dyn_tail_merge_topk_kernel(
        base_vals_ptr,
        base_idx_ptr,
        dyn_logits_ptr,
        lse_base_ptr,
        hot_ids_ptr,
        out_ids_ptr,
        out_vals_ptr,
        out_lse_ptr,
        n_base,
        n_dyn,
        base_k,
        merge_k,
        stride_bv,
        stride_bi,
        stride_dl,
        stride_hot,
        stride_oi,
        stride_ov,
        BLOCK_K: tl.constexpr,
        HAS_HOT_IDS: tl.constexpr,
        WITH_PARTITION: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """1-kernel Triton PDL dynamic-tail top-k + merge + hot_token_ids lookup + optional LSE.

        Replaces 10-15 eager PyTorch launches (`base_idx.long`, `torch.topk(logits_dyn)`,
        `+ n_base`, `float` casts, 2x `torch.cat`, `torch.topk(merged)`, `torch.gather`,
        `hot_token_ids[best_local]`, `logsumexp`, `logaddexp`) with a single register-resident
        kernel featuring exact `(-val, +idx)` tie-breaking and threshold fast-rejection.
        """
        m = tl.program_id(0)
        m64 = m.to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        # Smallest signed int64 = -(1 << 63) = -9223372036854775808 (strictly below -inf key).
        min_i64 = tl.full((), -9223372036854775807, tl.int64) - 1

        # Wait on Stage 1 (_fast_topk / _fast_topk_lse) and dyn_logits producer via PDL.
        pdl_wait(USE_PDL)

        b_mask = offs_k < base_k
        b_val = tl.load(
            base_vals_ptr + m64 * stride_bv + offs_k,
            mask=b_mask,
            other=-float("inf"),
            eviction_policy="evict_first",
        ).to(tl.float32)
        b_idx = tl.load(
            base_idx_ptr + m64 * stride_bi + offs_k,
            mask=b_mask,
            other=0,
            eviction_policy="evict_first",
        ).to(tl.int64)
        base_keys = tl.where(b_mask, _pack_desc_key_i64(b_val, b_idx), min_i64)
        top_keys = tl.sort(base_keys, descending=True)
        min_top_key = tl.min(top_keys, axis=0)

        dyn_m = -float("inf")
        dyn_sum = 0.0

        for d0 in range(0, n_dyn, BLOCK_K):
            d_cols = d0 + offs_k
            d_mask = d_cols < n_dyn
            d_val = tl.load(
                dyn_logits_ptr + m64 * stride_dl + d_cols,
                mask=d_mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)

            if WITH_PARTITION:
                blk_m = tl.max(d_val, axis=0)
                new_m = tl.maximum(dyn_m, blk_m)
                diff_prev = tl.where(dyn_m > -float("inf"), dyn_m - new_m, -float("inf"))
                d_valid = d_mask & (d_val > -float("inf"))
                diff_cur = tl.where(d_valid, d_val - new_m, -float("inf"))
                dyn_sum = dyn_sum * tl.exp(diff_prev) + tl.sum(
                    tl.where(d_valid, tl.exp(diff_cur), 0.0), axis=0
                )
                dyn_m = new_m

            d_idx = d_cols.to(tl.int64) + n_base
            d_keys = tl.where(d_mask, _pack_desc_key_i64(d_val, d_idx), min_i64)
            if tl.max(d_keys, axis=0) > min_top_key:
                merged = tl.reshape(tl.join(top_keys, d_keys), (2 * BLOCK_K,))
                sorted_2k = tl.sort(merged, descending=True)
                top_keys, _ = tl.split(tl.trans(tl.reshape(sorted_2k, (2, BLOCK_K))))
                min_top_key = tl.min(top_keys, axis=0)

        out_vals, out_local_idx = _unpack_desc_key_i64(top_keys)
        out_mask = offs_k < merge_k
        if HAS_HOT_IDS:
            safe_idx = tl.where(out_mask, out_local_idx, 0)
            out_ids = tl.load(hot_ids_ptr + safe_idx * stride_hot, mask=out_mask, other=0)
        else:
            out_ids = out_local_idx

        if WITH_PARTITION:
            lse_dyn = tl.where(dyn_sum > 0.0, dyn_m + tl.log(dyn_sum), -float("inf"))
            lse_b = tl.load(lse_base_ptr + m64, eviction_policy="evict_first").to(tl.float32)
            lse_hi = tl.maximum(lse_b, lse_dyn)
            lse_lo = tl.minimum(lse_b, lse_dyn)
            lse_finite = (lse_hi > -float("inf")) & (lse_hi < float("inf"))
            lse_diff = tl.where(lse_finite, lse_lo - lse_hi, -float("inf"))
            lse_out = tl.where(
                lse_hi == float("inf"),
                float("inf"),
                tl.where(
                    lse_hi > -float("inf"),
                    lse_hi + tl.log(1.0 + tl.exp(lse_diff)),
                    -float("inf"),
                ),
            )

        pdl_trigger(USE_PDL)
        tl.store(out_ids_ptr + m64 * stride_oi + offs_k, out_ids, mask=out_mask)
        tl.store(out_vals_ptr + m64 * stride_ov + offs_k, out_vals, mask=out_mask)
        if WITH_PARTITION:
            tl.store(out_lse_ptr + m64, lse_out)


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
      2. Dynamic tail + merge + ``hot_token_ids`` lookup (+ optional exact LSE):
         On CUDA when ``QUASAR_NVFP4_FUSED_TWO_STAGE=1`` (default) and ``top_k <= 256``,
         runs in a single Triton PDL kernel (``_fused_dyn_tail_merge_topk_kernel``)
         with exact deterministic ``(-val, +idx)`` bit-packed int64 sorting; otherwise
         falls back to the legacy PyTorch multi-kernel sequence.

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

    has_dyn = logits_dyn is not None and int(logits_dyn.shape[-1]) > 0
    if not has_dyn:
        base_idx_long = base_idx.long()
        global_ids = (
            hot_token_ids[base_idx_long] if hot_token_ids is not None else base_idx_long
        )
        return global_ids, base_vals, lse_base

    assert logits_dyn is not None
    n_dyn = int(logits_dyn.shape[-1])
    merge_k = min(k, base_k + n_dyn)

    if (
        _HAS_TRITON
        and fused_two_stage_enabled()
        and logits_base.is_cuda
        and logits_dyn.is_cuda
        and base_k <= _FUSED_TWO_STAGE_MAX_K
        and merge_k <= _FUSED_TWO_STAGE_MAX_K
        and merge_k > 0
    ):
        lead_shape = logits_base.shape[:-1]
        bv_2d = base_vals.reshape(-1, base_k)
        bi_2d = base_idx.reshape(-1, base_k)
        dl_2d = logits_dyn.reshape(-1, n_dyn)
        if bv_2d.stride(-1) != 1:
            bv_2d = bv_2d.contiguous()
        if bi_2d.stride(-1) != 1:
            bi_2d = bi_2d.contiguous()
        if dl_2d.stride(-1) != 1:
            dl_2d = dl_2d.contiguous()
        m_rows = int(bv_2d.shape[0])
        device = logits_base.device

        out_ids_dtype = hot_token_ids.dtype if hot_token_ids is not None else torch.int64
        out_ids_2d = torch.empty((m_rows, merge_k), dtype=out_ids_dtype, device=device)
        out_vals_2d = torch.empty((m_rows, merge_k), dtype=torch.float32, device=device)
        if with_partition:
            assert lse_base is not None
            lse_base_1d = lse_base.reshape(-1).contiguous()
            out_lse_1d = torch.empty((m_rows,), dtype=torch.float32, device=device)
        else:
            lse_base_1d = out_vals_2d
            out_lse_1d = out_vals_2d

        has_hot = hot_token_ids is not None
        hot_ptr = hot_token_ids if has_hot else out_ids_2d
        stride_hot = int(hot_token_ids.stride(0)) if has_hot else 0
        block_k = max(32, triton.next_power_of_2(max(base_k, merge_k)))
        use_pdl = fused_two_stage_pdl_enabled(device)

        _fused_dyn_tail_merge_topk_kernel[(m_rows,)](
            bv_2d,
            bi_2d,
            dl_2d,
            lse_base_1d,
            hot_ptr,
            out_ids_2d,
            out_vals_2d,
            out_lse_1d,
            n_base,
            n_dyn,
            base_k,
            merge_k,
            bv_2d.stride(0),
            bi_2d.stride(0),
            dl_2d.stride(0),
            stride_hot,
            out_ids_2d.stride(0),
            out_vals_2d.stride(0),
            BLOCK_K=block_k,
            HAS_HOT_IDS=has_hot,
            WITH_PARTITION=with_partition,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
            num_warps=4,
        )
        global_ids = out_ids_2d.reshape(*lead_shape, merge_k)
        best_vals = out_vals_2d.reshape(*lead_shape, merge_k)
        lse_out = out_lse_1d.reshape(*lead_shape) if with_partition else None
        return global_ids, best_vals, lse_out

    base_idx = base_idx.long()
    dyn_k = min(k, n_dyn)
    dyn_vals, dyn_idx = torch.topk(logits_dyn, k=dyn_k, dim=-1, sorted=True)
    dyn_idx = dyn_idx.long() + n_base

    merged_vals = torch.cat([base_vals.float(), dyn_vals.float()], dim=-1)
    merged_idx = torch.cat([base_idx, dyn_idx], dim=-1)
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
    "fused_two_stage_enabled",
    "fused_two_stage_pdl_enabled",
    "resolve_draft_lm_head_dtype",
    "two_stage_candidate_topk",
]
