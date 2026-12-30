# SPDX-License-Identifier: Apache-2.0
"""Quasar: SM120 Post-Load Rowwise-FP8 Quantization for Mistral 5 / NemoChonk GDP Linears.

In Mistral 5 / NemoChonk-Nano-95B (`mistral5_mx`), the 32 GDP layers' `in_proj`
(`[18528, 3072]`, 3.64 GB BF16) and `out_proj` (`[3072, 1536]`, 302 MB BF16) are
not listed in `mxfp8_modules` and stay `UnquantizedLinearMethod` (BF16).

This module quantizes those BF16 GDP linears post-load (after checkpoint weights
are loaded and before KV-cache allocation) to SM120 rowwise-FP8:
  - Contiguous `[N, K]` `torch.float8_e4m3fn` weight + contiguous `[N, 1]`
    `torch.float32` per-row scale (`clamp_min(amax / 448.0, 1e-12)`), computed
    in 4096-row chunks on GPU with zero VRAM spike. Every individual row —
    including each of the 96 `a`/`b` gate rows inside `in_proj` — receives its
    own exact FP32 scale.
  - Reclaims ~1.97 GB VRAM and releases it via `torch.cuda.empty_cache()` before
    KV-cache pool allocation.
  - Routes execution through SM120's three proven CUDA-Graph-safe fast paths:
      * `M in 1..16`   : Quasar SM120 AOT PDL `w8a16_gemv` (`qf_pdl_fp8_gemv` /
                         Triton W8A16 GEMV)
      * `M in 17..128` : Quasar SM120 `wide_gemm.w8a16_gemv_wide` (scratch-free
                         M-tiled W8A16 GEMM)
      * `M >= 129`     : Quasar 1-pass register-resident per-token FP8 quant
                         (`per_token_fp8_quant_1pass`, unmasked 2-tile for
                         `K=3072` & `K=1536`) + SM120 cuBLASLt FP8 Tensor Core
                         (`torch._scaled_mm`)

Environment controls:
  - `QUASAR_MISTRAL5_GDP_FP8` (default `"1"`): `"0"` disables completely.
  - `QUASAR_MISTRAL5_GDP_FP8_INCLUDE_OUT` (default `"1"`): `"0"` quantizes only
    `in_proj` and keeps `out_proj` in BF16.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch
import torch.nn.functional as F

try:
    from sglang.srt.layers.quantization.base_config import (
        LinearMethodBase as _LinearMethodBase,
    )
except ImportError:

    class _LinearMethodBase:  # type: ignore[no-redef]
        def create_weights(self, layer: torch.nn.Module, *args, **kwargs):
            raise NotImplementedError()

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            return

        def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
            return

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            raise NotImplementedError()


logger = logging.getLogger(__name__)

_FP8_E4M3_MAX: float = 448.0
_SCALE_MIN: float = 1e-12
_QUANT_CHUNK_ROWS: int = 4096
_DEQUANT_CHUNK_ROWS: int = 4096
_GEMV_MAX_M: int = 16
_WIDE_MAX_M: int = 128

_OFF_VALUES = frozenset(("0", "false", "no", "off"))
_PREALLOC_DEVICES: set[int] = set()
_ROWWISE_FP8_EXT_TRIED: bool = False
_ROWWISE_FP8_GEMV_FN = None


class PreQuantRowwiseFp8:
    """Lightweight carrier for pre-quantized per-token Rowwise-FP8 activations.

    Allows fused norm+quant producers (e.g. ``wide_residual_norm_rowwise_fp8_sm120``)
    to pass ``(x_fp8 [T, H], x_scale [T, 1])`` straight into GDP ``in_proj``
    ``torch._scaled_mm``, skipping ``per_token_fp8_quant_1pass`` and eliminating
    the intermediate BF16 activation round-trip across all 32 GDP layers.
    """

    __slots__ = ("x_fp8", "x_scale", "shape", "dtype", "device", "ndim")

    def __init__(self, x_fp8: torch.Tensor, x_scale: torch.Tensor) -> None:
        self.x_fp8 = x_fp8
        self.x_scale = x_scale
        self.shape = x_fp8.shape
        self.dtype = x_fp8.dtype
        self.device = x_fp8.device
        self.ndim = x_fp8.ndim

    @property
    def is_cuda(self) -> bool:
        return self.x_fp8.is_cuda


_PreQuantRowwiseFp8 = PreQuantRowwiseFp8


def accepts_rowwise_fp8_input(linear: torch.nn.Module) -> bool:
    """Return True if ``linear`` accepts ``PreQuantRowwiseFp8`` via SM120 ``_scaled_mm``."""
    qmethod = getattr(linear, "quant_method", None)
    if qmethod is None or not getattr(qmethod, "accepts_prequant_rowwise_fp8", False):
        return False
    if getattr(linear, "gather_output", False):
        return False
    w = getattr(linear, "weight", None)
    ws = getattr(linear, "weight_scale", None)
    if (
        not isinstance(w, torch.Tensor)
        or not isinstance(ws, torch.Tensor)
        or not w.is_cuda
        or w.dtype != torch.float8_e4m3fn
        or w.dim() != 2
        or w.stride(1) != 1
    ):
        return False
    n, k = int(w.shape[0]), int(w.shape[1])
    if (n % 16) != 0 or (k % 16) != 0:
        return False
    from quasar.kernels import wide_gemm as _wide_gemm

    return _wide_gemm.fp8tc_enabled()


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in _OFF_VALUES


def rowwise_fp8_cuda_enabled() -> bool:
    """Return True if SM120 AOT PDL `rowwise_fp8_w8a16_gemv` fast path is enabled."""
    return _env_flag("QUASAR_MISTRAL5_ROWWISE_FP8_CUDA", "1")


def _get_rowwise_fp8_gemv_fn():
    global _ROWWISE_FP8_EXT_TRIED, _ROWWISE_FP8_GEMV_FN
    if not _ROWWISE_FP8_EXT_TRIED:
        _ROWWISE_FP8_EXT_TRIED = True
        try:
            from quasar.runtime.moe import _load_ext

            ext = _load_ext()
            if ext is not None:
                _ROWWISE_FP8_GEMV_FN = getattr(ext, "rowwise_fp8_w8a16_gemv", None)
        except Exception:
            _ROWWISE_FP8_GEMV_FN = None
    return _ROWWISE_FP8_GEMV_FN


def _rowwise_fp8_pdl_flag() -> bool:
    raw = os.environ.get("SGLANG_TRITON_PDL", os.environ.get("QUASAR_TRITON_PDL", "1"))
    return raw.strip().lower() not in _OFF_VALUES


def _rowwise_fp8_cuda_wins(m: int, n: int, k: int) -> bool:
    """Strictly Cold-L2 winning SM120 cells for `qf_rowwise_fp8_gemv.cu`:
      - GDP `out_proj` (`K == 1536, N <= 4096`):
          * `M == 2`       : +4.7%..+5.7% (zero-SMEM batched FMA 4W RPW=1)
          * `M in 3..4`    : up to +24.8% at M=4 (8.21 vs 10.24 us, Exact-K WK=12 HALF_N TC)
          * `M in 9..16`   : +8.1%..+15.8% (single-step exact-K WK=12 FULL_N FP16-TC)
          * `M in 1,5..8`  : opt-in via `QUASAR_MISTRAL5_GDP_OUT_ALL_CUDA=1`
      - GDP `in_proj` (`K == 3072, 4096 < N <= 32768`, e.g. `[18528, 3072]`):
          * `M == 2`       : +3.36% (40.99 vs 42.37 us, Exact-K=3072 WK=4 KC=6 RN=2 FULL_N TC)
          * `M != 2`       : opt-in via `QUASAR_MISTRAL5_GDP_IN_CUDA=1`
      - Huge-N `lm_head` (`N > 32768`, e.g. `[262144, 3072]` FP32/BF16):
          * `M == 1`       : opt-in via `QUASAR_MISTRAL5_LMHEAD_M1_CUDA=1`
          * `M in 2..4`    : +4.2%..+5.4% (zero-SMEM batched FMA 4W RPW=2, cos=1.000000)
    All non-winning cells are pruned back to `w8a16_gemv` (`qf_pdl_fp8_gemv` / Triton).
    """
    if k == 1536 and n <= 4096:
        if 2 <= m <= 4 or 9 <= m <= 16:
            return True
        if 1 <= m <= 16 and _env_flag("QUASAR_MISTRAL5_GDP_OUT_ALL_CUDA", "0"):
            return True
    if k == 3072 and 4096 < n <= 32768 and 1 <= m <= 16:
        if m == 2 or _env_flag("QUASAR_MISTRAL5_GDP_IN_CUDA", "0"):
            return True
    if n > 32768 and (k % 128 == 0):
        if 2 <= m <= 4:
            return True
        if m == 1 and (k % 1024 == 0) and _env_flag("QUASAR_MISTRAL5_LMHEAD_M1_CUDA", "0"):
            return True
    return False


def try_rowwise_fp8_cuda_gemv(
    x_2d: torch.Tensor,
    w_nk: torch.Tensor,
    s_1d: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    out_2d: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Dispatch strictly-winning SM120 cells to AOT PDL `rowwise_fp8_w8a16_gemv` (else None)."""
    if not rowwise_fp8_cuda_enabled():
        return None
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_nk.shape[0])
    if not _rowwise_fp8_cuda_wins(m, n, k):
        return None
    if (
        k < 128
        or (k & 127) != 0
        or (x_2d.stride(0) & 15) != 0
        or (w_nk.stride(0) & 31) != 0
        or (x_2d.data_ptr() & 31) != 0
        or (w_nk.data_ptr() & 31) != 0
        or not _is_exact_sm120(x_2d.device)
    ):
        return None
    fn = _get_rowwise_fp8_gemv_fn()
    if fn is None:
        return None
    s_contig = s_1d if (s_1d.dtype is torch.float32 and s_1d.is_contiguous()) else s_1d.contiguous().float()
    b_arg = None
    if bias is not None:
        if (
            bias.is_cuda
            and bias.device == x_2d.device
            and bias.dim() == 1
            and bias.numel() == n
            and bias.dtype in (torch.bfloat16, torch.float32)
        ):
            b_arg = bias if bias.is_contiguous() else bias.contiguous()
        else:
            return None
    direct_out = out_2d if _can_write_out_gemv(out_2d) else None
    res = fn(x_2d, w_nk, s_contig, direct_out, b_arg, _rowwise_fp8_pdl_flag(), 0)
    if out_2d is not None and res is not out_2d:
        out_2d.copy_(res)
        return out_2d
    return res


def enabled() -> bool:
    """Return True if SM120 post-load rowwise-FP8 GDP quantization is enabled."""
    return _env_flag("QUASAR_MISTRAL5_GDP_FP8", "1")


def include_out_proj() -> bool:
    """Return True if GDP `out_proj` should also be quantized alongside `in_proj`."""
    return _env_flag("QUASAR_MISTRAL5_GDP_FP8_INCLUDE_OUT", "1")


def lm_head_fp8_enabled() -> bool:
    """Return True if SM120 post-load rowwise-FP8 `lm_head` quantization is enabled."""
    return _env_flag("QUASAR_MISTRAL5_LM_HEAD_FP8", "1")


def _is_exact_sm120(device: Optional[torch.device] = None) -> bool:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability(device) == (12, 0)
    except Exception:
        return False


def _is_deterministic_mode() -> bool:
    try:
        from sglang.srt.layers.quantization.mxfp8_input import (
            batch_invariant_or_deterministic,
        )

        if batch_invariant_or_deterministic():
            return True
    except ImportError:
        try:
            from sglang.srt.batch_invariant_ops import (
                is_batch_invariant_mode_enabled,
            )

            if is_batch_invariant_mode_enabled():
                return True
        except ImportError:
            pass
    try:
        if torch.are_deterministic_algorithms_enabled():
            return True
    except Exception:
        pass
    return False


def shape_supported(out_features: int, in_features: int) -> bool:
    """Return True if `[N, K]` satisfies SM120 FP8 GEMV / wide_gemm / _scaled_mm alignment.

    Requires `N > 0`, `N % 16 == 0`, `K >= 128`, `K % 128 == 0` so:
      - `qf_pdl_fp8_gemv` hits its aligned `k128` Tensor-Core / warp-FMA paths,
      - `wide_gemm` hits its `EVEN_K=True` M-tiled W8A16 path,
      - `torch._scaled_mm` satisfies cuBLASLt SM120 16-byte alignment on `K` and `N`.
    Covers NemoChonk-Nano-95B `in_proj [18528, 3072]` and `out_proj [3072, 1536]`
    at TP=1, TP=2, and TP=4.
    """
    n = int(out_features)
    k = int(in_features)
    return n > 0 and k >= 128 and (n % 16 == 0) and (k % 128 == 0)


@torch.no_grad()
def quantize_weight_rowwise_fp8(
    weight: torch.Tensor,
    *,
    chunk_rows: int = _QUANT_CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D BF16 weight `[N, K]` -> contiguous `(fp8 [N, K], fp32 [N, 1])`.

    Processes `chunk_rows` rows at a time on `weight.device` so peak temporary
    FP32 memory stays bounded (~48 MiB at `chunk_rows=4096, K=3072`).
    """
    if weight.dim() != 2 or weight.dtype != torch.bfloat16:
        raise TypeError(
            "Mistral5 rowwise-FP8 quantization requires a 2-D BF16 weight, got "
            f"shape={tuple(weight.shape)} dtype={weight.dtype}"
        )
    n, k = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    q_weight = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device)
    scale = torch.empty((n, 1), dtype=torch.float32, device=device)
    step = max(1, int(chunk_rows))
    for start in range(0, n, step):
        end = min(start + step, n)
        block = weight[start:end].float()
        amax = block.abs().amax(dim=1, keepdim=True)
        block_scale = (amax / _FP8_E4M3_MAX).clamp_min(_SCALE_MIN)
        q_weight[start:end] = (
            (block / block_scale)
            .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
        scale[start:end] = block_scale
    return q_weight, scale


def _prealloc_kernels(device: torch.device) -> None:
    """Preallocate W8A16 GEMV & wide_gemm scratch before CUDA graph capture."""
    if device.type != "cuda":
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if dev_idx in _PREALLOC_DEVICES:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    from quasar.kernels import wide_gemm as _wide_gemm
    from quasar.kernels.w8a16_gemv import prealloc as _gemv_prealloc

    _gemv_prealloc(device)
    _wide_gemm.prealloc(device)
    _PREALLOC_DEVICES.add(dev_idx)


def _copy_parameter_attrs(source: torch.Tensor, destination: torch.Tensor) -> None:
    """Retain sharding / metadata attributes when replacing a Parameter."""
    for name, value in vars(source).items():
        if name != "weight_loader":
            setattr(destination, name, value)


def _reload_rowwise_fp8_weight(
    linear: torch.nn.Module,
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    *args,
    **kwargs,
) -> None:
    """Guard against silent BF16 copies into FP8 storage if a reload occurs."""
    if args or kwargs or tuple(loaded_weight.shape) != tuple(param.shape):
        raise RuntimeError(
            "Mistral5 rowwise-FP8 post-load weight cannot be reloaded with "
            f"sharded/mismatched tensor shape={tuple(loaded_weight.shape)} "
            f"(expected {tuple(param.shape)})."
        )
    if loaded_weight.dtype != torch.bfloat16:
        raise RuntimeError(
            "Mistral5 rowwise-FP8 weight reload requires BF16 source weights, "
            f"got {loaded_weight.dtype}"
        )
    src = (
        loaded_weight
        if loaded_weight.device == param.device
        else loaded_weight.to(device=param.device)
    )
    q_weight, scale = quantize_weight_rowwise_fp8(src)
    param.data.copy_(q_weight)
    ws = getattr(linear, "weight_scale", None)
    if isinstance(ws, torch.Tensor) and tuple(ws.shape) == tuple(scale.shape):
        ws.data.copy_(scale)
    else:
        linear.register_parameter(
            "weight_scale", torch.nn.Parameter(scale, requires_grad=False)
        )


def _can_write_out_bf16(out: Optional[torch.Tensor]) -> bool:
    return (
        out is not None
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
    )


def _can_write_out_gemv(out: Optional[torch.Tensor]) -> bool:
    return (
        out is not None
        and out.is_cuda
        and out.dtype in (torch.bfloat16, torch.float32)
        and out.stride(1) == 1
    )


def _launch_prefill_fp8tc_preq(
    qx: torch.Tensor,
    xs: torch.Tensor,
    w_nk: torch.Tensor,
    ws_col: torch.Tensor,
    *,
    out_2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SM120 cuBLASLt FP8xFP8 Tensor Core (`_scaled_mm`) on pre-quantized `(qx, xs)`."""
    if qx.stride(1) != 1:
        qx = qx.contiguous()
    if xs.ndim == 1:
        xs = xs.view(-1, 1)
    if not xs.is_contiguous():
        xs = xs.contiguous()
    m = int(qx.shape[0])
    pad = (-m) % 16
    scale_b = ws_col.view(1, -1)
    w_t = w_nk.t()
    if pad == 0:
        if _can_write_out_bf16(out_2d):
            return torch._scaled_mm(
                qx,
                w_t,
                scale_a=xs,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
                out=out_2d,
            )
        return torch._scaled_mm(
            qx,
            w_t,
            scale_a=xs,
            scale_b=scale_b,
            out_dtype=torch.bfloat16,
        )
    qx_pad = torch.empty((m + pad, int(qx.shape[1])), dtype=qx.dtype, device=qx.device)
    qx_pad[:m].copy_(qx)
    qx_pad[m:].zero_()
    xs_pad = torch.ones((m + pad, 1), dtype=xs.dtype, device=xs.device)
    xs_pad[:m].copy_(xs)
    res = torch._scaled_mm(
        qx_pad,
        w_t,
        scale_a=xs_pad,
        scale_b=scale_b,
        out_dtype=torch.bfloat16,
    )[:m]
    if out_2d is not None:
        out_2d.copy_(res)
        return out_2d
    return res


def _launch_prefill_fp8tc(
    x_2d: torch.Tensor,
    w_nk: torch.Tensor,
    ws_col: torch.Tensor,
    *,
    out_2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dynamic per-token 1-pass FP8 quant + SM120 cuBLASLt FP8xFP8 Tensor Core."""
    from quasar.kernels.prefill_fp8_fusion import per_token_fp8_quant_1pass

    m = int(x_2d.shape[0])
    pad = (-m) % 16
    scale_b = ws_col.view(1, -1)
    w_t = w_nk.t()
    if pad == 0:
        qx, xs = per_token_fp8_quant_1pass(x_2d)
        if _can_write_out_bf16(out_2d):
            return torch._scaled_mm(
                qx,
                w_t,
                scale_a=xs,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
                out=out_2d,
            )
        return torch._scaled_mm(
            qx,
            w_t,
            scale_a=xs,
            scale_b=scale_b,
            out_dtype=torch.bfloat16,
        )
    x_pad = F.pad(x_2d, (0, 0, 0, pad))
    qx, xs = per_token_fp8_quant_1pass(x_pad)
    res = torch._scaled_mm(
        qx,
        w_t,
        scale_a=xs,
        scale_b=scale_b,
        out_dtype=torch.bfloat16,
    )[:m]
    if out_2d is not None:
        out_2d.copy_(res)
        return out_2d
    return res


def _dequant_mm_fallback(
    x_2d: torch.Tensor,
    w_nk: torch.Tensor,
    ws_col: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact chunked BF16/dtype dequant + GEMM fallback (no VRAM spike)."""
    m = int(x_2d.shape[0])
    n = int(w_nk.shape[0])
    dtype = x_2d.dtype
    res = (
        out_2d
        if (out_2d is not None and out_2d.dtype == dtype)
        else torch.empty((m, n), dtype=dtype, device=x_2d.device)
    )
    if n <= _DEQUANT_CHUNK_ROWS * 2:
        w_dense = (w_nk.float() * ws_col).to(dtype)
        torch.mm(x_2d, w_dense.t(), out=res)
    else:
        for start in range(0, n, _DEQUANT_CHUNK_ROWS):
            end = min(start + _DEQUANT_CHUNK_ROWS, n)
            w_chunk = (w_nk[start:end].float() * ws_col[start:end]).to(dtype)
            res[:, start:end] = torch.mm(x_2d, w_chunk.t())
    if bias is not None:
        res.add_(bias)
    if out_2d is not None and res is not out_2d:
        out_2d.copy_(res)
        return out_2d
    return res


def _apply_rowwise_fp8(
    layer: torch.nn.Module,
    x: torch.Tensor | PreQuantRowwiseFp8,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    w_nk: torch.Tensor = layer.weight
    ws_col: torch.Tensor = layer.weight_scale
    n, k = int(w_nk.shape[0]), int(w_nk.shape[1])

    if isinstance(x, PreQuantRowwiseFp8):
        qx_raw = x.x_fp8
        xs_raw = x.x_scale
        orig_shape = qx_raw.shape[:-1]
        qx_2d = qx_raw if qx_raw.ndim == 2 else qx_raw.reshape(-1, k)
        xs_2d = xs_raw.reshape(-1, 1)
        m = int(qx_2d.shape[0])
        if m == 0:
            if out is not None:
                return out
            return torch.empty((*orig_shape, n), dtype=torch.bfloat16, device=qx_2d.device)
        out_2d = out.reshape(m, n) if (out is not None and out.ndim != 2) else out
        if (
            qx_2d.is_cuda
            and w_nk.is_cuda
            and qx_2d.dtype == torch.float8_e4m3fn
            and w_nk.dtype == torch.float8_e4m3fn
            and w_nk.stride(1) == 1
            and (n % 16 == 0)
            and (k % 16 == 0)
        ):
            direct_out = out_2d if bias is None else None
            res = _launch_prefill_fp8tc_preq(
                qx_2d, xs_2d, w_nk, ws_col, out_2d=direct_out
            )
            if bias is not None:
                res = res + bias
            if out_2d is not None and res is not out_2d:
                out_2d.copy_(res)
                res = out_2d
            return res if out is not None else res.reshape(*orig_shape, n)
        x_deq = (qx_2d.float() * xs_2d).to(torch.bfloat16)
        res = _dequant_mm_fallback(x_deq, w_nk, ws_col, bias=bias, out_2d=out_2d)
        return res if out is not None else res.reshape(*orig_shape, n)

    orig_shape = x.shape[:-1]
    x_2d = x if x.ndim == 2 else x.reshape(-1, k)
    m = int(x_2d.shape[0])

    if m == 0:
        if out is not None:
            return out
        return torch.empty((*orig_shape, n), dtype=x.dtype, device=x.device)

    out_2d = out.reshape(m, n) if (out is not None and out.ndim != 2) else out

    if (
        x_2d.is_cuda
        and w_nk.is_cuda
        and x_2d.dtype == torch.bfloat16
        and w_nk.dtype == torch.float8_e4m3fn
        and w_nk.stride(1) == 1
    ):
        if x_2d.stride(1) != 1:
            x_2d = x_2d.contiguous()
        s_1d = ws_col.reshape(-1)

        # Tier 1 (M = 1..16): SM120 AOT PDL `rowwise_fp8_w8a16_gemv` on strictly-winning
        # Cold-L2 cells (>= 3%: `gdp_out` M=2 and M=9..16; `lm_head` M=2..4), falling back to
        # `w8a16_gemv` (`qf_pdl_fp8_gemv` / Triton W8A16 GEMV) everywhere else.
        if m <= _GEMV_MAX_M:
            res = try_rowwise_fp8_cuda_gemv(
                x_2d, w_nk, s_1d, bias=bias, out_2d=out_2d
            )
            if res is not None:
                return res if out is not None else res.reshape(*orig_shape, n)

            from quasar.kernels.w8a16_gemv import w8a16_gemv

            direct_out = out_2d if (bias is None and _can_write_out_gemv(out_2d)) else None
            res = w8a16_gemv(x_2d, w_nk, s_1d, out=direct_out)
            if bias is not None:
                res = res + bias
            if out_2d is not None and res is not out_2d:
                out_2d.copy_(res)
                res = out_2d
            return res if out is not None else res.reshape(*orig_shape, n)

        # Tier 2 (M = 17..128): Quasar SM120 scratch-free M-tiled W8A16 wide_gemm.
        if m <= _WIDE_MAX_M:
            from quasar.kernels import wide_gemm as _wide_gemm

            if _wide_gemm.supported(x_2d, w_nk, s_1d):
                direct_out = (
                    out_2d if (bias is None and _can_write_out_bf16(out_2d)) else None
                )
                res = _wide_gemm.w8a16_gemv_wide(
                    x_2d, w_nk, s_1d, out=direct_out, tag="M5GDP"
                )
                if bias is not None:
                    res = res + bias
                if out_2d is not None and res is not out_2d:
                    out_2d.copy_(res)
                    res = out_2d
                return res if out is not None else res.reshape(*orig_shape, n)

        # Tier 3 (M >= 129, or wide_gemm fallback): 1-pass per-token FP8 quant
        # + SM120 cuBLASLt FP8xFP8 Tensor Core (_scaled_mm).
        from quasar.kernels import wide_gemm as _wide_gemm

        if _wide_gemm.fp8tc_enabled() and (n % 16 == 0) and (k % 16 == 0):
            direct_out = out_2d if bias is None else None
            res = _launch_prefill_fp8tc(x_2d, w_nk, ws_col, out_2d=direct_out)
            if bias is not None:
                res = res + bias
            if out_2d is not None and res is not out_2d:
                out_2d.copy_(res)
                res = out_2d
            return res if out is not None else res.reshape(*orig_shape, n)

    res = _dequant_mm_fallback(x_2d, w_nk, ws_col, bias=bias, out_2d=out_2d)
    return res if out is not None else res.reshape(*orig_shape, n)


class Mistral5RowwiseFp8LinearMethod(_LinearMethodBase):
    """Post-load SM120 rowwise-FP8 linear method for Mistral 5 GDP projections.

    Preserves the exact `ColumnParallelLinear` and `RowParallelLinear` forward
    contract (`apply` and `apply_into`, `bias`, TP all-reduce/all-gather, and
    idempotent `process_weights_after_loading`).
    """

    accepts_prequant_rowwise_fp8: bool = True

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        raise NotImplementedError(
            "Mistral5RowwiseFp8LinearMethod is installed post-load on BF16 linears."
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = getattr(layer, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.is_cuda:
            _prealloc_kernels(weight.device)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _apply_rowwise_fp8(layer, x, bias=bias, out=None)

    def apply_into(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        out: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _apply_rowwise_fp8(layer, x, bias=bias, out=out)


@torch.no_grad()
def quantize_mistral5_gdp_linears(
    root: torch.nn.Module,
    *,
    gdp_mixer_cls: Optional[type] = None,
) -> tuple[int, int]:
    """Post-load quantize eligible BF16 GDP `in_proj` / `out_proj` linears to SM120 rowwise-FP8.

    Idempotent: linears already converted to FP8 or using non-BF16/MXFP8 quant
    methods are skipped cleanly. Releases reclaimed BF16 memory via
    `torch.cuda.empty_cache()` so KV-cache allocation immediately sees the freed
    VRAM.

    Returns:
        `(num_quantized, reclaimed_bytes)`
    """
    if not enabled():
        return 0, 0
    if not _is_exact_sm120():
        return 0, 0
    if _is_deterministic_mode():
        return 0, 0

    try:
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    except ImportError:
        UnquantizedLinearMethod = None

    target_attrs = ("in_proj", "out_proj") if include_out_proj() else ("in_proj",)
    method = Mistral5RowwiseFp8LinearMethod()

    num_quantized = 0
    reclaimed_bytes = 0
    touched_devices: set[torch.device] = set()

    for module in root.modules():
        is_gdp_mixer = (
            isinstance(module, gdp_mixer_cls)
            if gdp_mixer_cls is not None
            else type(module).__name__ == "NemotronShortcutGDPMixer"
        )
        if not is_gdp_mixer:
            continue

        for attr in target_attrs:
            linear = getattr(module, attr, None)
            if linear is None:
                continue
            qmethod = getattr(linear, "quant_method", None)
            if UnquantizedLinearMethod is not None:
                if not isinstance(qmethod, UnquantizedLinearMethod):
                    continue
            elif type(qmethod).__name__ != "UnquantizedLinearMethod":
                continue

            old_weight = getattr(linear, "weight", None)
            if (
                not isinstance(old_weight, torch.nn.Parameter)
                or not old_weight.is_cuda
                or old_weight.dtype != torch.bfloat16
                or old_weight.dim() != 2
            ):
                continue
            if not _is_exact_sm120(old_weight.device):
                continue
            if not shape_supported(old_weight.shape[0], old_weight.shape[1]):
                continue

            before_bytes = old_weight.numel() * old_weight.element_size()
            q_weight, scale = quantize_weight_rowwise_fp8(old_weight.data)
            after_bytes = (
                q_weight.numel() * q_weight.element_size()
                + scale.numel() * scale.element_size()
            )

            new_weight = torch.nn.Parameter(q_weight, requires_grad=False)
            _copy_parameter_attrs(old_weight, new_weight)
            if hasattr(old_weight, "weight_loader"):
                new_weight.weight_loader = functools.partial(
                    _reload_rowwise_fp8_weight, linear
                )

            linear.weight = new_weight
            linear.register_parameter(
                "weight_scale", torch.nn.Parameter(scale, requires_grad=False)
            )
            linear.quant_method = method

            touched_devices.add(q_weight.device)
            reclaimed_bytes += max(0, before_bytes - after_bytes)
            num_quantized += 1
            del old_weight

    if num_quantized > 0:
        for dev in touched_devices:
            _prealloc_kernels(dev)
        torch.cuda.empty_cache()
        logger.info(
            "Quasar: SM120 post-load rowwise-FP8 quantized %d Mistral 5 GDP linears (reclaimed %.2f GB)",
            num_quantized,
            reclaimed_bytes / (1024**3),
        )

    return num_quantized, reclaimed_bytes


def _reload_rowwise_fp8_lm_head_weight(
    lm_head: torch.nn.Module,
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    *args,
    **kwargs,
) -> None:
    """Guard against silent BF16 copies into FP8 lm_head storage on reload."""
    if args or kwargs or tuple(loaded_weight.shape) != tuple(param.shape):
        raise RuntimeError(
            "Mistral5 rowwise-FP8 lm_head cannot be reloaded with "
            f"sharded/mismatched tensor shape={tuple(loaded_weight.shape)} "
            f"(expected {tuple(param.shape)})."
        )
    if loaded_weight.dtype != torch.bfloat16:
        raise RuntimeError(
            "Mistral5 rowwise-FP8 lm_head reload requires BF16 source weights, "
            f"got {loaded_weight.dtype}"
        )
    src = (
        loaded_weight
        if loaded_weight.device == param.device
        else loaded_weight.to(device=param.device)
    )
    q_weight, scale_col = quantize_weight_rowwise_fp8(src)
    scale_1d = scale_col.reshape(-1).contiguous()
    param.data.copy_(q_weight)
    existing_scale = getattr(param, "_sm120_rowwise_scale", None)
    if isinstance(existing_scale, torch.Tensor) and tuple(existing_scale.shape) == tuple(
        scale_1d.shape
    ):
        existing_scale.copy_(scale_1d)
    else:
        param._sm120_rowwise_scale = scale_1d


@torch.no_grad()
def quantize_mistral5_lm_head_fp8(model: torch.nn.Module) -> int:
    """Post-load quantize Mistral 5 / NemoChonk BF16 `lm_head` to SM120 rowwise-FP8.

    Controlled by ``QUASAR_MISTRAL5_LM_HEAD_FP8`` (default ``"1"``). Only runs on
    exact SM120 (``major == 12 and minor == 0``, NOT SM121) and non-deterministic
    mode. Quantizes ``lm_head.weight`` in 4096-row GPU chunks (zero VRAM spike) to
    contiguous ``torch.float8_e4m3fn`` ``[N, K]`` + FP32 ``[N]`` rowwise scale
    stored on ``lm_head.weight._sm120_rowwise_scale`` (matching
    ``sm120_online_fp8.py`` and ``draft_lm_head_nvfp4.py``).

    Idempotent: already-quantized, tied, non-BF16, or incompatible shapes are
    skipped cleanly. Returns exact reclaimed bytes.
    """
    if not lm_head_fp8_enabled():
        return 0
    if not _is_exact_sm120():
        return 0
    if _is_deterministic_mode():
        return 0

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        return 0

    qmethod = getattr(lm_head, "quant_method", None)
    if qmethod is not None and type(qmethod).__name__ not in (
        "UnquantizedEmbeddingMethod",
        "UnquantizedLinearMethod",
    ):
        return 0

    old_weight = getattr(lm_head, "weight", None)
    if (
        not isinstance(old_weight, torch.nn.Parameter)
        or not old_weight.is_cuda
        or old_weight.dim() != 2
    ):
        return 0
    if (
        old_weight.dtype == torch.float8_e4m3fn
        and getattr(old_weight, "_sm120_rowwise_scale", None) is not None
    ):
        return 0
    if old_weight.dtype != torch.bfloat16:
        return 0
    if not _is_exact_sm120(old_weight.device):
        return 0
    if old_weight.shape[0] <= 0 or old_weight.shape[1] < 32 or (old_weight.shape[1] % 32) != 0:
        return 0

    # Never quantize a tied embedding weight in place of lm_head.
    get_embed = getattr(model, "get_input_embeddings", None)
    if callable(get_embed):
        embed = get_embed()
        if getattr(embed, "weight", None) is old_weight:
            return 0

    before_bytes = old_weight.numel() * old_weight.element_size()
    q_weight, scale_col = quantize_weight_rowwise_fp8(old_weight.data)
    scale_1d = scale_col.reshape(-1).contiguous()
    after_bytes = (
        q_weight.numel() * q_weight.element_size()
        + scale_1d.numel() * scale_1d.element_size()
    )

    new_weight = torch.nn.Parameter(q_weight, requires_grad=False)
    _copy_parameter_attrs(old_weight, new_weight)
    new_weight._sm120_rowwise_scale = scale_1d
    if hasattr(old_weight, "weight_loader"):
        new_weight.weight_loader = functools.partial(
            _reload_rowwise_fp8_lm_head_weight, lm_head
        )

    lm_head.weight = new_weight
    del old_weight, scale_col

    _prealloc_kernels(q_weight.device)
    torch.cuda.empty_cache()

    reclaimed_bytes = max(0, before_bytes - after_bytes)
    logger.info(
        "Quasar: SM120 post-load rowwise-FP8 quantized Mistral 5 lm_head [%d, %d] "
        "(%.2f GB -> %.2f GB, reclaimed %.1f MB)",
        q_weight.shape[0],
        q_weight.shape[1],
        before_bytes / 1e9,
        after_bytes / 1e9,
        reclaimed_bytes / 1e6,
    )
    return reclaimed_bytes
