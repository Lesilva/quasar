# SPDX-License-Identifier: Apache-2.0
"""Quasar v0.42.0 Track 2: SM120/SM121 AOT CUDA PDL MXFP8 W8A16 GEMV.

Replaces the 2-kernel ``flashinfer_mxfp8_quantize`` + ``flashinfer.mm_mxfp8``
path at decode / verify batch sizes (``1 <= M <= QUASAR_MXFP8_GEMV_MAX_M``,
default ``16``, supported up to ``32``) with a single AOT SM120/SM121 PDL
weight-only MXFP8 GEMV directly reading canonical row-major ``weight``
(``[N, K]``, ``float8_e4m3fn``) and canonical UE8M0 ``weight_scale_inv``
(``[N, K // 32]``, ``uint8`` / ``float8_e8m0fnu``).

Environment controls:
  - ``QUASAR_MXFP8_GEMV`` (default ``"1"``): set ``"0"`` to disable and fall
    back to FlashInfer W8A8 MXFP8.
  - ``QUASAR_MXFP8_GEMV_MAX_M`` (default ``"16"``): maximum token count ``M``
    routed to ``mxfp8_w8a16_gemv`` (clamped to ``[0, 32]``).
  - ``QUASAR_MXFP8_GEMV_PDL`` (default ``"1"``): enable SM120 PDL overlap.
  - ``QUASAR_MXFP8_GEMV_VARIANT`` (default ``"0"``): kernel variant override
    (``0`` = auto SM120 dispatch).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

MAX_SUPPORTED_M = 8
_LOGGED_ACTIVE = False
_PREALLOC_DEVICES: set[int] = set()

_UE8M0_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for dt in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
    if dt is not None
)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def max_m() -> int:
    """Return configured max M for SM120 MXFP8 W8A16 GEMV (default 4, max 8)."""
    raw = os.environ.get("QUASAR_MXFP8_GEMV_MAX_M", "4").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 4
    return max(0, min(MAX_SUPPORTED_M, val))


def _default_pdl() -> bool:
    return _env_flag("QUASAR_MXFP8_GEMV_PDL", "1")


def _default_variant() -> int:
    raw = os.environ.get("QUASAR_MXFP8_GEMV_VARIANT", "0").strip()
    try:
        return int(raw)
    except ValueError:
        return 0


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_ext():
    from quasar.runtime.moe import _load_ext

    return _load_ext()


def enabled() -> bool:
    """Return True iff the SM120/SM121 AOT MXFP8 W8A16 GEMV is enabled and compiled."""
    if not _env_flag("QUASAR_MXFP8_GEMV", "1"):
        return False
    if max_m() <= 0:
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "mxfp8_w8a16_gemv")


def prealloc(
    like: torch.Tensor,
    *,
    max_m_cap: int = MAX_SUPPORTED_M,
    max_n: int = 16384,
    max_splits: int = 4,
) -> bool:
    """Preallocate persistent split-K workspace on ``like.device`` before graph capture."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "mxfp8_w8a16_prealloc"):
        return False
    ok = bool(
        ext.mxfp8_w8a16_prealloc(like, int(max_m_cap), int(max_n), int(max_splits))
    )
    if ok:
        _PREALLOC_DEVICES.add(like.device.index or 0)
    return ok


def can_use_mxfp8_w8a16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
) -> bool:
    """Fast eligibility guard for ``mxfp8_w8a16_gemv`` on an MXFP8 linear call."""
    if not enabled():
        return False
    if weight_scale_inv is None or not isinstance(x, torch.Tensor):
        return False
    if not (x.is_cuda and weight.is_cuda and weight_scale_inv.is_cuda):
        return False
    if x.dtype != torch.bfloat16:
        return False
    if weight.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return False
    if weight_scale_inv.dtype not in _UE8M0_DTYPES:
        return False
    if x.ndim < 2 or weight.ndim != 2 or weight_scale_inv.ndim != 2:
        return False

    k = x.shape[-1]
    n = weight.shape[0]
    if weight.shape[1] != k or k < 128 or (k % 128) != 0 or n < 1:
        return False
    if weight_scale_inv.shape != (n, k // 32):
        return False

    m = x.numel() // k
    if m < 1 or m > max_m():
        return False
    # 208 MiB Cold-L2 calibrated shape gate on SM120 (RTX PRO 6000):
    #   M == 1: beats b12x across all 9 NemoChonk-Nano shapes (1.18x, +0.66 ms/step).
    #   M == 2: beats/ties b12x across shapes except wide (N=4608, K=3072) -> gate N <= 4096 or N >= 12288.
    #   M in 3..4: strictly beats b12x on skinny/long-K (N <= 3072, K >= 3072: 1.10x-1.40x);
    #              wide N >= 4096 hands off to b12x TMA+TensorCore.
    if m == 2 and n > 4096 and n < 12288:
        return False
    if m >= 3 and (n > 3072 or k < 3072):
        return False

    if x.ndim == 2:
        if x.stride(1) != 1 or (x.stride(0) % 16) != 0:
            return False
    elif not x.is_contiguous():
        return False

    if (
        weight.stride(1) != 1
        or (weight.stride(0) % 32) != 0
        or weight_scale_inv.stride(1) != 1
        or (weight_scale_inv.stride(0) % 4) != 0
    ):
        return False
    if (
        (x.data_ptr() & 31) != 0
        or (weight.data_ptr() & 31) != 0
        or (weight_scale_inv.data_ptr() & 3) != 0
    ):
        return False

    if bias is not None:
        if (
            not bias.is_cuda
            or bias.ndim != 1
            or bias.shape[0] != n
            or not bias.is_contiguous()
            or bias.dtype not in (torch.bfloat16, torch.float32)
        ):
            return False

    return True


def _log_active_once(m: int, n: int, k: int) -> None:
    global _LOGGED_ACTIVE
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120/SM121 AOT PDL MXFP8 W8A16 GEMV active "
            "(first=(M=%d, N=%d, K=%d), max_m=%d, pdl=%s)",
            m,
            n,
            k,
            max_m(),
            _default_pdl(),
        )


def mxfp8_w8a16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    variant: Optional[int] = None,
) -> torch.Tensor:
    """Compute ``x @ dequant(weight, weight_scale_inv)^T + bias`` on SM120/SM121.

    Args:
        x: ``[..., K]`` ``bfloat16`` activations with total rows ``M in 1..32``.
        weight: ``[N, K]`` ``float8_e4m3fn`` (or ``uint8``) row-major MXFP8 weights.
        weight_scale_inv: ``[N, K // 32]`` ``uint8`` (or ``float8_e8m0fnu``)
            canonical UE8M0 block-32 scales.
        bias: optional ``[N]`` ``bfloat16`` or ``float32`` bias.
        out: optional preallocated 2D ``[M, N]`` ``bfloat16`` or ``float32`` output.
        pdl: enable SM120 Programmatic Dependent Launch (defaults to env flag).
        variant: kernel dispatch variant override (``0`` = auto).
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "mxfp8_w8a16_gemv"):
        raise RuntimeError(
            "qfuse_ext.mxfp8_w8a16_gemv is not compiled in this Quasar build"
        )

    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
    m, k = x_2d.shape
    n = weight.shape[0]
    _log_active_once(m, n, k)

    dev_idx = x_2d.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(x_2d)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    var = _default_variant() if variant is None else int(variant)
    y = ext.mxfp8_w8a16_gemv(
        x_2d,
        weight,
        weight_scale_inv,
        out,
        bias,
        use_pdl,
        var,
    )
    if len(orig_shape) != 2:
        return y.view(*orig_shape[:-1], n)
    return y
