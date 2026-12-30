# SPDX-License-Identifier: Apache-2.0
"""Quasar: SM120/SM121 AOT CUDA PDL MXFP8 GEMV / Low-M & Mid-M Tensor-Core GEMM.

Replaces the 2-kernel ``flashinfer_mxfp8_quantize`` + ``flashinfer.mm_mxfp8``
path at decode / verify / MTP-draft / batched-agent sizes
(``1 <= M <= QUASAR_MXFP8_GEMV_MAX_M``, default ``64`` when
``QUASAR_MXFP8_MXF8_TC=1``, else ``16``) with an AOT SM120/SM121 PDL hybrid
MXFP8 engine directly reading canonical row-major ``weight`` (``[N, K]``,
``float8_e4m3fn``) and canonical UE8M0 ``weight_scale_inv`` (``[N, K // 32]``,
``uint8`` / ``float8_e8m0fnu``):
  - ``M == 1`` and skinny/long-K ``M in 2..4``: zero-SMEM warp-per-row W8A16 FMA
  - calibrated narrow ``M in 2..16``: exact W8A16 BF16 / Wide-N FP16 Tensor-Core
    ``mma.sync.aligned.m16n8k16`` with post-block-32 exact OCP UE8M0 scaling
  - wide-N / short-K ``M in 5..16`` and ``M in 17..64`` (gated by
    ``QUASAR_MXFP8_MXF8_TC``): single-launch SM120 native hardware MXFP8
    ``mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`` with
    inline CTA-shared block-32 activation quantization and fused ``clamped_relu2``

Environment controls:
  - ``QUASAR_MXFP8_GEMV`` (default ``"1"``): set ``"0"`` to disable and fall
    back to FlashInfer W8A8 MXFP8.
  - ``QUASAR_MXFP8_MXF8_TC`` (default ``"1"``): enable SM120 hardware
    ``mxf8f6f4`` Tensor-Core path for wide-N ``M=5..16`` and ``M=17..64`` cells.
  - ``QUASAR_MXFP8_PREQ_TC`` (default ``"1"``): opt-in 2-launch pre-quantized
    SM120 ``mxf8f6f4`` Tensor-Core path (``mxfp8_quant_x_kernel`` +
    ``mxfp8_gemm_mxf8_preq_tc_kernel``) for mid-M wide-N / square cells.
  - ``QUASAR_MXFP8_L2_STREAM`` (default ``"1"``): use SM120 256-bit
    ``L1::no_allocate.L2::evict_first.v8.b32`` streaming weight loads so
    streaming weights keep activations & scales resident in L2.
  - ``QUASAR_MXFP8_DSMEM`` (default ``"0"``): opt-in SM120 2/4-CTA DSMEM
    cluster split-K (``qf_mxfp8_gemv_dsmem_kernel`` via ``cudaLaunchKernelEx``)
    for ``M=1..16``, eliminating global/L2 split-K workspace round-trips.
  - ``QUASAR_MXFP8_GEMV_MAX_M`` (default ``"64"`` if ``QUASAR_MXFP8_MXF8_TC=1``
    else ``"16"``): maximum token count ``M`` routed to ``mxfp8_w8a16_gemv``
    (clamped to ``[0, 64]``).
  - ``QUASAR_MXFP8_GEMV_PDL`` (default ``"1"``): enable SM120 PDL overlap.
  - ``QUASAR_MXFP8_GEMV_VARIANT`` (default ``"0"``): kernel variant override
    (``0`` = auto SM120 dispatch, ``1`` = force FMA, ``2`` = force W8A16 TC,
    ``3`` = force SM120 inline ``mxf8f6f4`` TC, ``4`` = force SM120 pre-quantized
    2-launch ``mxf8f6f4`` TC, ``5`` = force SM120 DSMEM cluster split-K,
    ``10..29`` = explicit W8A16 TC geometry, ``31..37`` = explicit FMA geometry,
    ``40..53`` = explicit inline ``mxf8f6f4`` geometry, ``54..59`` = explicit
    zero-tail-wave ``<= 188``-CTA inline ``mxf8f6f4`` geometry, ``60..69`` =
    explicit pre-quantized ``<= 188``-CTA ``mxf8f6f4`` geometry, ``70..75`` =
    explicit SM120 DSMEM 2/4-CTA cluster split-K geometry).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

MAX_SUPPORTED_M = 64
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


def mxf8_tc_enabled() -> bool:
    """Return True iff the SM120 hardware ``mxf8f6f4`` TC path is enabled."""
    return _env_flag("QUASAR_MXFP8_MXF8_TC", "1")


def preq_tc_enabled() -> bool:
    """Return True iff the 2-launch pre-quantized SM120 ``mxf8f6f4`` TC path is enabled."""
    return mxf8_tc_enabled() and _env_flag("QUASAR_MXFP8_PREQ_TC", "1")


def l2_stream_enabled() -> bool:
    """Return True iff SM120 256-bit ``L2::evict_first`` streaming weight loads are enabled."""
    return _env_flag("QUASAR_MXFP8_L2_STREAM", "1")


def dsmem_enabled() -> bool:
    """Return True iff opt-in SM120 2/4-CTA DSMEM cluster split-K is enabled (default False)."""
    return _env_flag("QUASAR_MXFP8_DSMEM", "0")


def max_m() -> int:
    """Return configured max M for SM120 MXFP8 GEMV/GEMM (default 64 when mxf8_tc enabled, else 16)."""
    cap = MAX_SUPPORTED_M if mxf8_tc_enabled() else 16
    raw = os.environ.get("QUASAR_MXFP8_GEMV_MAX_M", str(cap)).strip()
    try:
        val = int(raw)
    except ValueError:
        val = cap
    return max(0, min(cap, val))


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
    """Return True iff the SM120/SM121 AOT MXFP8 W8A16 GEMV/GEMM is enabled and compiled."""
    if not _env_flag("QUASAR_MXFP8_GEMV", "1"):
        return False
    if max_m() <= 0:
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "mxfp8_w8a16_gemv")


def supports_clamped_relu2() -> bool:
    """Return True iff compiled `mxfp8_w8a16_gemv` supports fused `clamp_limit` epilogue."""
    if not enabled():
        return False
    ext = _get_ext()
    if ext is None or not hasattr(ext, "mxfp8_w8a16_gemv"):
        return False
    return "clamp_limit" in (getattr(ext.mxfp8_w8a16_gemv, "__doc__", "") or "")


def supports_norm_to_mxfp8() -> bool:
    """Return True iff zero-BF16 fused RMSNorm/Gated-RMSNorm -> MXFP8 kernels are compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_rmsnorm_to_mxfp8")
        and hasattr(ext, "qf_gated_rmsnorm_to_mxfp8")
        and hasattr(ext, "mxfp8_gemm_preq")
    )


def prealloc(
    like: torch.Tensor,
    *,
    max_m_cap: int = MAX_SUPPORTED_M,
    max_n: int = 16896,
    max_splits: int = 8,
) -> bool:
    """Preallocate persistent split-K workspace on ``like.device`` before graph capture."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "mxfp8_w8a16_prealloc"):
        return False
    eff_max_m = max(MAX_SUPPORTED_M, int(max_m_cap))
    ok = bool(
        ext.mxfp8_w8a16_prealloc(like, eff_max_m, int(max_n), int(max_splits))
    )
    if ok:
        _PREALLOC_DEVICES.add(like.device.index or 0)
    return ok


def can_use_mxfp8_w8a16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    *,
    clamp_limit: Optional[float] = None,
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
    dev_idx = x.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(x)
    if m < 1 or m > max_m():
        return False

    # 208 MiB Cold-L2 calibrated SM120 dispatch boundary vs end-to-end
    # FlashInfer mxfp8_quantize + b12x W8A8 (zero losing cells):
    #   - M == 1: wins all dense shapes (1.12x-1.51x, zero-SMEM FMA).
    #   - K < 2048 (fc2_latent 3072/6144x768): W8A16 FMA M=1..3, single-launch SK=1 WARPS_K=6 mxf8f6f4
    #     M=4..64 (unioned <=38.4 KiB SMEM = 2 CTAs/SM, 0 K-loop at K=768, 0 split-K cliff).
    #   - 2048 <= K < 3072: W8A16 M=1..3, inline mxf8f6f4 v54 M=4..32 (N <= 3072).
    #   - K >= 3072:
    #       * N <= 1024 (fc1_latent 768x3072, 40L): W8A16 M=1..3, inline v51 M=4..32 (1.25x-1.41x),
    #         PreQ v64 M=33..64 (1.14x).
    #       * N <= 3072, K >= 8192 (dense_mlp_down 3072x12288, 40L): W8A16 M=1..8 (1.48x-1.78x),
    #         inline v54 M=9..16 (1.73x), PreQ v64 M=17..64 (1.38x-1.43x).
    #       * N <= 3072, K < 8192 (o_proj 3072x3072): W8A16 M=1..12, inline v54 M=13..32 (1.12x-1.24x).
    #       * 3072 < N <= 4608 (qkv_4608 4608x3072): W8A16 M=1..16 (1.06x-1.17x).
    #       * 4608 < N <= 6144 (proj_6144 6144x3072): W8A16 M=1..8 (1.03x-1.13x).
    #       * 8192 < N <= 12288 (dense_mlp_up 12288x3072, 40L): W8A16 M=1..8 with fused
    #         clamped_relu2 (1.085x at M=8) / M=1..4 unfused, plus PreQ v67 M=49..64 (1.06x-1.07x).
    if m >= 2:
        has_relu2 = clamp_limit is not None and clamp_limit > 0.0
        use_mxf8 = mxf8_tc_enabled()
        use_preq = preq_tc_enabled()
        if k < 2048:
            if n > 6144 or m > (64 if use_mxf8 else 3):
                return False
        elif k < 3072:
            if n > 3072 or m > (32 if use_mxf8 else 3):
                return False
        elif n <= 1024:
            if m > (64 if use_preq else (32 if use_mxf8 else 16)):
                return False
        elif n <= 3072:
            if k >= 8192:
                if m > (64 if use_mxf8 else 16):
                    return False
            elif m > (32 if use_mxf8 else 16):
                return False
        elif n <= 4608:
            if m > 16:
                return False
        elif n <= 6144:
            if m > 8:
                return False
        elif n <= 8192:
            return False
        elif n <= 12288:
            if use_preq and 49 <= m <= 64:
                pass
            elif m > (8 if has_relu2 else 4):
                return False
        else:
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
            "Quasar: SM120/SM121 AOT PDL MXFP8 GEMV/GEMM active "
            "(first=(M=%d, N=%d, K=%d), max_m=%d, mxf8_tc=%s, preq_tc=%s, l2_stream=%s, dsmem=%s, pdl=%s, variant=%d)",
            m,
            n,
            k,
            max_m(),
            mxf8_tc_enabled(),
            preq_tc_enabled(),
            l2_stream_enabled(),
            dsmem_enabled(),
            _default_pdl(),
            _default_variant(),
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
    clamp_limit: Optional[float] = None,
) -> torch.Tensor:
    """Compute ``x @ dequant(weight, weight_scale_inv)^T + bias`` on SM120/SM121.

    When ``clamp_limit`` is provided and ``> 0``, fuses exact NaN-safe BF16
    ``clamped_relu2(y, clamp_limit)`` directly into the register epilogue with
    zero extra kernel launch and zero intermediate HBM roundtrip.

    Args:
        x: ``[..., K]`` ``bfloat16`` activations with total rows ``M in 1..64``.
        weight: ``[N, K]`` ``float8_e4m3fn`` (or ``uint8``) row-major MXFP8 weights.
        weight_scale_inv: ``[N, K // 32]`` ``uint8`` (or ``float8_e8m0fnu``)
            canonical UE8M0 block-32 scales.
        bias: optional ``[N]`` ``bfloat16`` or ``float32`` bias.
        out: optional preallocated 2D ``[M, N]`` ``bfloat16`` or ``float32`` output.
        pdl: enable SM120 Programmatic Dependent Launch (defaults to env flag).
        variant: kernel dispatch variant override (``0`` = auto, ``1`` = FMA,
            ``2`` = W8A16 TC, ``3`` = SM120 inline ``mxf8f6f4`` TC, ``4`` = SM120
            pre-quantized 2-launch ``mxf8f6f4`` TC, ``40..53`` = explicit Cycle 3
            inline ``mxf8f6f4`` geometry, ``54..59`` = zero-tail-wave inline
            ``mxf8f6f4`` geometry, ``60..69`` = pre-quantized ``mxf8f6f4`` geometry).
        clamp_limit: optional positive float enabling fused ``clamped_relu2`` epilogue.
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
    if var == 0 and not preq_tc_enabled() and m > 16:
        var = 3
    clim = float(clamp_limit) if clamp_limit is not None else 0.0
    if clim > 0.0:
        y = ext.mxfp8_w8a16_gemv(
            x_2d,
            weight,
            weight_scale_inv,
            out,
            bias,
            use_pdl,
            var,
            clim,
        )
    else:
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


def rmsnorm_to_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    residual: Optional[torch.Tensor] = None,
    xq_out: Optional[torch.Tensor] = None,
    xsf_out: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-BF16-intermediate fused RMSNorm (+ optional residual add) -> MXFP8.

    Computes FP32 RMSNorm directly in registers and emits ``(xq [..., K] float8_e4m3fn,
    xsf [..., K // 32] uint8)`` in the exact row-major layout consumed by
    :func:`mxfp8_gemm_preq` — zero BF16 intermediate written to or read from global memory.

    Pass ``residual_out=residual`` to update ``residual`` in-place with ``bf16(x + residual)``.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_rmsnorm_to_mxfp8"):
        raise RuntimeError(
            "qfuse_ext.qf_rmsnorm_to_mxfp8 is not compiled in this Quasar build"
        )

    orig_shape = x.shape
    k = int(orig_shape[-1])
    x_2d = x if x.ndim == 2 else x.reshape(-1, k)
    r_2d = (
        None
        if residual is None
        else (residual if residual.ndim == 2 else residual.reshape(-1, k))
    )
    ro_2d = (
        None
        if residual_out is None
        else (residual_out if residual_out.ndim == 2 else residual_out.reshape(-1, k))
    )
    xq_2d = (
        None
        if xq_out is None
        else (xq_out if xq_out.ndim == 2 else xq_out.reshape(-1, k))
    )
    xsf_2d = (
        None
        if xsf_out is None
        else (xsf_out if xsf_out.ndim == 2 else xsf_out.reshape(-1, k // 32))
    )

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    xq, xsf = ext.qf_rmsnorm_to_mxfp8(
        x_2d,
        weight,
        float(eps),
        r_2d,
        xq_2d,
        xsf_2d,
        ro_2d,
        use_pdl,
    )
    if len(orig_shape) != 2:
        return xq.view(*orig_shape), xsf.view(*orig_shape[:-1], k // 32)
    return xq, xsf


def gated_rmsnorm_to_mxfp8(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    group_size: int = 0,
    sigmoid_gate: bool = False,
    xq_out: Optional[torch.Tensor] = None,
    xsf_out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-BF16-intermediate fused Gated RMSNorm (SiLU or Sigmoid) -> MXFP8.

    Supports both full-row (``group_size=0`` or ``group_size=K``) and zero-SMEM
    warp-only grouped RMSNormGated (``group_size in {64, 128, 256}``, e.g. GDN
    ``group_size=128`` with ``[128]`` or ``[K]`` norm weight). Directly emits
    ``(xq [..., K] float8_e4m3fn, xsf [..., K // 32] uint8)`` for :func:`mxfp8_gemm_preq`.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_gated_rmsnorm_to_mxfp8"):
        raise RuntimeError(
            "qfuse_ext.qf_gated_rmsnorm_to_mxfp8 is not compiled in this Quasar build"
        )

    orig_shape = x.shape
    k = int(orig_shape[-1])
    x_2d = x if x.ndim == 2 else x.reshape(-1, k)
    z_2d = z if z.ndim == 2 else z.reshape(-1, k)
    xq_2d = (
        None
        if xq_out is None
        else (xq_out if xq_out.ndim == 2 else xq_out.reshape(-1, k))
    )
    xsf_2d = (
        None
        if xsf_out is None
        else (xsf_out if xsf_out.ndim == 2 else xsf_out.reshape(-1, k // 32))
    )

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    xq, xsf = ext.qf_gated_rmsnorm_to_mxfp8(
        x_2d,
        z_2d,
        weight,
        float(eps),
        int(group_size),
        bool(sigmoid_gate),
        xq_2d,
        xsf_2d,
        use_pdl,
    )
    if len(orig_shape) != 2:
        return xq.view(*orig_shape), xsf.view(*orig_shape[:-1], k // 32)
    return xq, xsf


def mxfp8_gemm_preq(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    variant: Optional[int] = None,
    clamp_limit: Optional[float] = None,
) -> torch.Tensor:
    """Run SM120 hardware ``mxf8f6f4`` TC GEMM directly on pre-quantized ``(xq, xsf)``.

    Pairs with :func:`rmsnorm_to_mxfp8` / :func:`gated_rmsnorm_to_mxfp8` for a
    zero-BF16-intermediate Norm -> MXFP8 GEMM pipeline with PDL weight-prefetch overlap.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "mxfp8_gemm_preq"):
        raise RuntimeError(
            "qfuse_ext.mxfp8_gemm_preq is not compiled in this Quasar build"
        )

    orig_shape = xq.shape
    k = int(orig_shape[-1])
    n = int(weight.shape[0])
    xq_2d = xq if xq.ndim == 2 else xq.reshape(-1, k)
    xsf_2d = xsf if xsf.ndim == 2 else xsf.reshape(-1, k // 32)

    dev_idx = xq_2d.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(xq_2d)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    var = 0 if variant is None else int(variant)
    clim = float(clamp_limit) if clamp_limit is not None else 0.0
    y = ext.mxfp8_gemm_preq(
        xq_2d,
        xsf_2d,
        weight,
        weight_scale_inv,
        out,
        bias,
        use_pdl,
        var,
        clim,
    )
    if len(orig_shape) != 2:
        return y.view(*orig_shape[:-1], n)
    return y
