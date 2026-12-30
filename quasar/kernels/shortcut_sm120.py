# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120/SM121 AOT CUDA PDL `wide_residual_norm` and `clamped_relu2`.

Replaces the Triton `_wide_residual_write_read_rmsnorm_kernel` (which stages two
full HBM passes for `tokens > 512` and pads `H=3072` to `BLOCK=4096` for decode)
and `_clamped_relu2_kernel` (which computes software `libdevice.tanh` on all
elements including negative/zero entries and runs out-of-place) with zero-spill,
zero-allocation, PDL-overlapped AOT SM120 CUDA kernels.

Environment controls:
  - ``QUASAR_WIDE_RESIDUAL_SM120`` (default ``"1"``): set ``"0"`` to fall back to Triton.
  - ``QUASAR_WIDE_RESIDUAL_GDP_FP8`` (default ``"1"``): fuse ``wide_residual_norm`` ->
    per-token Rowwise-FP8 directly for GDP ``in_proj`` when ``tokens >= 1024``.
  - ``QUASAR_CLAMPED_RELU2_SM120`` (default ``"1"``): set ``"0"`` to fall back to Triton.
  - ``QUASAR_SHORTCUT_PDL`` (default ``"1"``): enable SM120 PDL overlap.
"""

from __future__ import annotations

import functools
import logging
import math
import os
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_LOGGED_WIDE_RESIDUAL = False
_LOGGED_WIDE_RESIDUAL_MXFP8 = False
_LOGGED_WIDE_RESIDUAL_ROWWISE_FP8 = False
_LOGGED_CLAMPED_RELU2 = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _default_pdl() -> bool:
    return _env_flag("QUASAR_SHORTCUT_PDL", "1")


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_ext():
    from quasar.runtime.moe import _load_ext

    return _load_ext()


def wide_residual_enabled() -> bool:
    if not _env_flag("QUASAR_WIDE_RESIDUAL_SM120", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "wide_residual_norm_sm120")


def wide_residual_mxfp8_enabled() -> bool:
    if not _env_flag("QUASAR_FUSED_WIDE_NORM_MXFP8", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_wide_residual_norm_mxfp8_swizzled_sm120")


def wide_residual_rowwise_fp8_enabled() -> bool:
    if not _env_flag("QUASAR_WIDE_RESIDUAL_GDP_FP8", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_wide_residual_norm_rowwise_fp8_sm120")


def clamped_relu2_enabled() -> bool:
    if not _env_flag("QUASAR_CLAMPED_RELU2_SM120", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "clamped_relu2_sm120")


def can_use_wide_residual_norm_sm120(
    streams: torch.Tensor,
    read: torch.Tensor,
    norm: torch.Tensor,
    *,
    update: Optional[torch.Tensor] = None,
    extra: Optional[torch.Tensor] = None,
    write: Optional[torch.Tensor] = None,
    retain: Optional[torch.Tensor] = None,
    read2: Optional[torch.Tensor] = None,
    norm2: Optional[torch.Tensor] = None,
) -> bool:
    if not wide_residual_enabled():
        return False
    if torch.compiler.is_compiling():
        return False
    if (
        not streams.is_cuda
        or streams.dtype != torch.float32
        or streams.ndim != 2
        or streams.stride(1) != 1
        or (streams.data_ptr() & 15) != 0
        or (streams.stride(0) & 3) != 0
    ):
        return False
    dev = streams.device
    tokens = streams.shape[0]
    # Cold-L2 SM120 calibration (H=3072): Triton two-pass splits at tokens > 512,
    # where single-pass CUDA beats Triton by 1.03x-1.05x at tokens >= 1024;
    # below 1024, Triton is parity or faster (0.89x at M=512).
    if tokens < 1024:
        return False
    hidden = norm.numel()
    if hidden < 16 or hidden > 4096 or (hidden & 15) != 0:
        return False
    if streams.shape[1] != 3 * hidden:
        return False
    if (
        not norm.is_cuda
        or norm.device != dev
        or norm.dtype != torch.bfloat16
        or not norm.is_contiguous()
        or (norm.data_ptr() & 7) != 0
    ):
        return False
    if (
        not read.is_cuda
        or read.device != dev
        or read.dtype != torch.float32
        or not read.is_contiguous()
        or read.numel() != 3
    ):
        return False

    if update is not None:
        if write is None or retain is None:
            return False
        if (
            not update.is_cuda
            or update.device != dev
            or update.dtype != torch.bfloat16
            or update.ndim != 2
            or update.shape[0] != tokens
            or update.shape[1] != hidden
            or update.stride(1) != 1
            or (update.data_ptr() & 7) != 0
            or (update.stride(0) & 3) != 0
        ):
            return False
        if (
            not write.is_cuda
            or write.device != dev
            or write.dtype != torch.float32
            or not write.is_contiguous()
            or write.numel() != 3
            or not retain.is_cuda
            or retain.device != dev
            or retain.dtype != torch.float32
            or not retain.is_contiguous()
            or retain.numel() != 3
        ):
            return False
    elif extra is not None:
        return False

    if extra is not None:
        if (
            not extra.is_cuda
            or extra.device != dev
            or extra.dtype != torch.bfloat16
            or extra.ndim != 2
            or extra.shape[0] != tokens
            or extra.shape[1] != hidden
            or extra.stride(1) != 1
            or (extra.data_ptr() & 7) != 0
            or (extra.stride(0) & 3) != 0
        ):
            return False

    if read2 is not None:
        if norm2 is None:
            return False
        if (
            not read2.is_cuda
            or read2.device != dev
            or read2.dtype != torch.float32
            or not read2.is_contiguous()
            or read2.numel() != 3
            or not norm2.is_cuda
            or norm2.device != dev
            or norm2.dtype != torch.bfloat16
            or not norm2.is_contiguous()
            or norm2.numel() != hidden
            or (norm2.data_ptr() & 7) != 0
        ):
            return False

    return True


def _log_wide_residual_once(
    tokens: int, hidden: int, do_write: bool, has_extra: bool, do_read2: bool, pdl: bool
) -> None:
    global _LOGGED_WIDE_RESIDUAL
    if not _LOGGED_WIDE_RESIDUAL:
        _LOGGED_WIDE_RESIDUAL = True
        logger.info(
            "Quasar: SM120/SM121 AOT PDL wide_residual_norm active "
            "(first=(T=%d, H=%d, write=%s, extra=%s, read2=%s), pdl=%s)",
            tokens,
            hidden,
            do_write,
            has_extra,
            do_read2,
            pdl,
        )


def wide_residual_norm_sm120(
    streams: torch.Tensor,
    read: torch.Tensor,
    norm: torch.Tensor,
    eps: float,
    *,
    update: Optional[torch.Tensor] = None,
    extra: Optional[torch.Tensor] = None,
    write: Optional[torch.Tensor] = None,
    retain: Optional[torch.Tensor] = None,
    read2: Optional[torch.Tensor] = None,
    norm2: Optional[torch.Tensor] = None,
    eps2: float = 0.0,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Single-pass SM120 PDL wide-residual stream update + RMSNorm."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "wide_residual_norm_sm120"):
        raise RuntimeError(
            "qfuse_ext.wide_residual_norm_sm120 is not compiled in this Quasar build"
        )
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    _log_wide_residual_once(
        int(streams.shape[0]),
        int(norm.numel()),
        update is not None,
        extra is not None,
        read2 is not None,
        use_pdl,
    )
    return ext.wide_residual_norm_sm120(
        streams,
        read,
        norm,
        float(eps),
        update,
        extra,
        write,
        retain,
        read2,
        norm2,
        float(eps2),
        use_pdl,
    )


def can_use_wide_residual_norm_mxfp8_swizzled_sm120(
    streams: torch.Tensor,
    read: torch.Tensor,
    norm: torch.Tensor,
    *,
    update: Optional[torch.Tensor] = None,
    extra: Optional[torch.Tensor] = None,
    write: Optional[torch.Tensor] = None,
    retain: Optional[torch.Tensor] = None,
    read2: Optional[torch.Tensor] = None,
    norm2: Optional[torch.Tensor] = None,
    min_tokens: int = 65,
) -> bool:
    if not wide_residual_mxfp8_enabled():
        return False
    if torch.compiler.is_compiling():
        return False
    if (
        not streams.is_cuda
        or streams.dtype != torch.float32
        or streams.ndim != 2
        or streams.stride(1) != 1
        or (streams.data_ptr() & 15) != 0
        or (streams.stride(0) & 3) != 0
    ):
        return False
    dev = streams.device
    tokens = streams.shape[0]
    if tokens < min_tokens:
        return False
    hidden = norm.numel()
    if hidden < 32 or hidden > 4096 or (hidden & 31) != 0:
        return False
    if streams.shape[1] != 3 * hidden:
        return False
    if (
        not norm.is_cuda
        or norm.device != dev
        or norm.dtype != torch.bfloat16
        or not norm.is_contiguous()
        or (norm.data_ptr() & 7) != 0
    ):
        return False
    if (
        not read.is_cuda
        or read.device != dev
        or read.dtype != torch.float32
        or not read.is_contiguous()
        or read.numel() != 3
    ):
        return False
    if update is not None:
        if write is None or retain is None:
            return False
        if (
            not update.is_cuda
            or update.device != dev
            or update.dtype != torch.bfloat16
            or update.ndim != 2
            or update.shape[0] != tokens
            or update.shape[1] != hidden
            or update.stride(1) != 1
            or (update.data_ptr() & 7) != 0
            or (update.stride(0) & 3) != 0
            or not write.is_cuda
            or write.device != dev
            or write.dtype != torch.float32
            or not write.is_contiguous()
            or write.numel() != 3
            or not retain.is_cuda
            or retain.device != dev
            or retain.dtype != torch.float32
            or not retain.is_contiguous()
            or retain.numel() != 3
        ):
            return False
    elif extra is not None:
        return False
    if extra is not None:
        if (
            not extra.is_cuda
            or extra.device != dev
            or extra.dtype != torch.bfloat16
            or extra.ndim != 2
            or extra.shape[0] != tokens
            or extra.shape[1] != hidden
            or extra.stride(1) != 1
            or (extra.data_ptr() & 7) != 0
            or (extra.stride(0) & 3) != 0
        ):
            return False
    if read2 is not None:
        if (
            norm2 is None
            or not read2.is_cuda
            or read2.device != dev
            or read2.dtype != torch.float32
            or not read2.is_contiguous()
            or read2.numel() != 3
            or not norm2.is_cuda
            or norm2.device != dev
            or norm2.dtype != torch.bfloat16
            or not norm2.is_contiguous()
            or norm2.numel() != hidden
            or (norm2.data_ptr() & 7) != 0
        ):
            return False
    return True


def _log_wide_residual_mxfp8_once(
    tokens: int,
    hidden: int,
    do_write: bool,
    has_extra: bool,
    do_read2: bool,
    return_bf16: bool,
    pdl: bool,
) -> None:
    global _LOGGED_WIDE_RESIDUAL_MXFP8
    if not _LOGGED_WIDE_RESIDUAL_MXFP8:
        _LOGGED_WIDE_RESIDUAL_MXFP8 = True
        logger.info(
            "Quasar: SM120 AOT PDL fused wide_residual_norm -> 128x4 swizzled MXFP8 active "
            "(first=(T=%d, H=%d, write=%s, extra=%s, read2=%s, bf16=%s), pdl=%s)",
            tokens,
            hidden,
            do_write,
            has_extra,
            do_read2,
            return_bf16,
            pdl,
        )


def wide_residual_norm_mxfp8_swizzled_sm120(
    streams: torch.Tensor,
    read: torch.Tensor,
    norm: torch.Tensor,
    eps: float,
    *,
    update: Optional[torch.Tensor] = None,
    extra: Optional[torch.Tensor] = None,
    write: Optional[torch.Tensor] = None,
    retain: Optional[torch.Tensor] = None,
    read2: Optional[torch.Tensor] = None,
    norm2: Optional[torch.Tensor] = None,
    eps2: float = 0.0,
    return_bf16: bool = False,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused single-pass wide-residual stream update + RMSNorm -> FlashInfer 128x4 swizzled MXFP8.

    Returns ``(out1_fp8, out1_sf, out1_bf16_or_None, out2_bf16_or_None)``.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_wide_residual_norm_mxfp8_swizzled_sm120"):
        raise RuntimeError(
            "qfuse_ext.qf_wide_residual_norm_mxfp8_swizzled_sm120 is not compiled in this Quasar build"
        )
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    _log_wide_residual_mxfp8_once(
        int(streams.shape[0]),
        int(norm.numel()),
        update is not None,
        extra is not None,
        read2 is not None,
        bool(return_bf16),
        use_pdl,
    )
    return ext.qf_wide_residual_norm_mxfp8_swizzled_sm120(
        streams,
        read,
        norm,
        float(eps),
        update,
        extra,
        write,
        retain,
        read2,
        norm2,
        float(eps2),
        bool(return_bf16),
        use_pdl,
    )


def can_use_wide_residual_norm_rowwise_fp8_sm120(
    streams: torch.Tensor,
    read: torch.Tensor,
    norm: torch.Tensor,
    *,
    update: Optional[torch.Tensor] = None,
    extra: Optional[torch.Tensor] = None,
    write: Optional[torch.Tensor] = None,
    retain: Optional[torch.Tensor] = None,
    read2: Optional[torch.Tensor] = None,
    norm2: Optional[torch.Tensor] = None,
    min_tokens: int = 1024,
) -> bool:
    if not wide_residual_rowwise_fp8_enabled():
        return False
    if torch.compiler.is_compiling():
        return False
    if (
        not streams.is_cuda
        or streams.dtype != torch.float32
        or streams.ndim != 2
        or streams.stride(1) != 1
        or (streams.data_ptr() & 15) != 0
        or (streams.stride(0) & 3) != 0
    ):
        return False
    dev = streams.device
    tokens = streams.shape[0]
    if tokens < min_tokens:
        return False
    hidden = norm.numel()
    if hidden < 16 or hidden > 4096 or (hidden & 15) != 0:
        return False
    if streams.shape[1] != 3 * hidden:
        return False
    if (
        not norm.is_cuda
        or norm.device != dev
        or norm.dtype != torch.bfloat16
        or not norm.is_contiguous()
        or (norm.data_ptr() & 7) != 0
    ):
        return False
    if (
        not read.is_cuda
        or read.device != dev
        or read.dtype != torch.float32
        or not read.is_contiguous()
        or read.numel() != 3
    ):
        return False
    if update is not None:
        if write is None or retain is None:
            return False
        if (
            not update.is_cuda
            or update.device != dev
            or update.dtype != torch.bfloat16
            or update.ndim != 2
            or update.shape[0] != tokens
            or update.shape[1] != hidden
            or update.stride(1) != 1
            or (update.data_ptr() & 7) != 0
            or (update.stride(0) & 3) != 0
            or not write.is_cuda
            or write.device != dev
            or write.dtype != torch.float32
            or not write.is_contiguous()
            or write.numel() != 3
            or not retain.is_cuda
            or retain.device != dev
            or retain.dtype != torch.float32
            or not retain.is_contiguous()
            or retain.numel() != 3
        ):
            return False
    elif extra is not None:
        return False
    if extra is not None:
        if (
            not extra.is_cuda
            or extra.device != dev
            or extra.dtype != torch.bfloat16
            or extra.ndim != 2
            or extra.shape[0] != tokens
            or extra.shape[1] != hidden
            or extra.stride(1) != 1
            or (extra.data_ptr() & 7) != 0
            or (extra.stride(0) & 3) != 0
        ):
            return False
    if read2 is not None:
        if (
            norm2 is None
            or not read2.is_cuda
            or read2.device != dev
            or read2.dtype != torch.float32
            or not read2.is_contiguous()
            or read2.numel() != 3
            or not norm2.is_cuda
            or norm2.device != dev
            or norm2.dtype != torch.bfloat16
            or not norm2.is_contiguous()
            or norm2.numel() != hidden
            or (norm2.data_ptr() & 7) != 0
        ):
            return False
    return True


def _log_wide_residual_rowwise_fp8_once(
    tokens: int,
    hidden: int,
    do_write: bool,
    has_extra: bool,
    do_read2: bool,
    return_bf16: bool,
    pdl: bool,
) -> None:
    global _LOGGED_WIDE_RESIDUAL_ROWWISE_FP8
    if not _LOGGED_WIDE_RESIDUAL_ROWWISE_FP8:
        _LOGGED_WIDE_RESIDUAL_ROWWISE_FP8 = True
        logger.info(
            "Quasar: SM120 AOT PDL fused wide_residual_norm -> Rowwise-FP8 active "
            "(first=(T=%d, H=%d, write=%s, extra=%s, read2=%s, bf16=%s), pdl=%s)",
            tokens,
            hidden,
            do_write,
            has_extra,
            do_read2,
            return_bf16,
            pdl,
        )


def wide_residual_norm_rowwise_fp8_sm120(
    streams: torch.Tensor,
    read: torch.Tensor,
    norm: torch.Tensor,
    eps: float,
    *,
    update: Optional[torch.Tensor] = None,
    extra: Optional[torch.Tensor] = None,
    write: Optional[torch.Tensor] = None,
    retain: Optional[torch.Tensor] = None,
    read2: Optional[torch.Tensor] = None,
    norm2: Optional[torch.Tensor] = None,
    eps2: float = 0.0,
    return_bf16: bool = False,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused single-pass wide-residual stream update + RMSNorm -> per-token Rowwise-FP8.

    Returns ``(out1_fp8, out1_scale, out1_bf16_or_None, out2_bf16_or_None)``.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_wide_residual_norm_rowwise_fp8_sm120"):
        raise RuntimeError(
            "qfuse_ext.qf_wide_residual_norm_rowwise_fp8_sm120 is not compiled in this Quasar build"
        )
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    _log_wide_residual_rowwise_fp8_once(
        int(streams.shape[0]),
        int(norm.numel()),
        update is not None,
        extra is not None,
        read2 is not None,
        bool(return_bf16),
        use_pdl,
    )
    return ext.qf_wide_residual_norm_rowwise_fp8_sm120(
        streams,
        read,
        norm,
        float(eps),
        update,
        extra,
        write,
        retain,
        read2,
        norm2,
        float(eps2),
        bool(return_bf16),
        use_pdl,
    )


def can_use_clamped_relu2_sm120(x: torch.Tensor, limit: float) -> bool:
    if not clamped_relu2_enabled():
        return False
    if torch.compiler.is_compiling():
        return False
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return False
    # Cold-L2 SM120 calibration: CUDA PDL wins up to 1.50x on decode / small-M
    # (numel <= 4M), whereas Triton edges out at huge prefill (167M elems: 0.98x)
    # while still benefiting from Marlin in-place scratch reduction (-607 MB).
    if x.numel() > 4 * 1024 * 1024:
        return False
    if limit is None:
        return False
    lim = float(limit)
    if not math.isfinite(lim) or lim <= 0.0:
        return False
    return True


def _log_clamped_relu2_once(numel: int, inplace: bool, pdl: bool) -> None:
    global _LOGGED_CLAMPED_RELU2
    if not _LOGGED_CLAMPED_RELU2:
        _LOGGED_CLAMPED_RELU2 = True
        logger.info(
            "Quasar: SM120/SM121 AOT PDL clamped_relu2 active "
            "(first=(numel=%d, inplace=%s), pdl=%s)",
            numel,
            inplace,
            pdl,
        )


def clamped_relu2_sm120(
    x: torch.Tensor,
    limit: float,
    *,
    inplace: bool = False,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Vectorized SM120 PDL BF16 clamped ReLU^2 (in-place or out-of-place)."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "clamped_relu2_sm120"):
        raise RuntimeError(
            "qfuse_ext.clamped_relu2_sm120 is not compiled in this Quasar build"
        )
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    _log_clamped_relu2_once(int(x.numel()), bool(inplace), use_pdl)
    return ext.clamped_relu2_sm120(x, float(limit), bool(inplace), use_pdl)
