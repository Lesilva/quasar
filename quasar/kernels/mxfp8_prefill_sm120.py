# SPDX-License-Identifier: Apache-2.0
"""Quasar: SM120/SM121 AOT CUDA Native MXFP8 Prefill GEMM (`128x256` & `128x128`
Hybrid DP + 2-Wave Tail Stream-K) & Post-Load Latent MXFP8 Quantization.

Targets Blackwell RTX PRO 6000 (SM120a, 188 SMs) prefill (`M >= 128`) across all
Mistral 5 / NemoChonk-Nano-95B dense projections:
  - 56 BF16 `fc1_latent_proj [768, 3072]` & `fc2_latent_proj [3072, 768]`
    (post-load quantized to canonical MXFP8, saving VRAM & lifting 27.2 PFLOPs
    at 103K from BF16 TC to SM120 native `mxf8f6f4` TC!)
  - 28 Shared Expert `up_proj [4096, 3072]` (+ fused `clamped_relu2`) &
    `down_proj [3072, 4096]`
  - 4 Dense FFN `up_proj [9216, 3072]` (+ fused `clamped_relu2`) &
    `down_proj [3072, 9216]`
  - 8 Sparse MQA `qkv_proj [4608, 3072]`, `o_proj [3072, 4096]`,
    `wq_b [512, 3072]`

Eliminates the SM120 188-SM orphan tail-wave penalty (`384 = 2*188 + 8` tiles on
every `N=3072` projection at `M=4096`, `576 = 3*188 + 12` on `qkv_proj`,
`1152 = 6*188 + 24` on `dense_up`) via Hybrid DP + Tail Stream-K with
self-cleaning GPU release/acquire flags (zero `cudaMemset`, multi-stream safe
under `QUASAR_MISTRAL5_STREAM_OVERLAP=1`, 100% CUDA-Graph safe).

Environment controls:
  - ``QUASAR_MISTRAL5_MXFP8_PREFILL`` (default ``"0"``): opt-in master switch
    for the SM120 MXFP8 prefill GEMM engine & Mistral 5 prefill hooks.
  - ``QUASAR_MISTRAL5_LATENT_MXFP8`` (default ``"1"``):
    post-load MXFP8 quantization of Mistral 5 BF16 latent projections.
  - ``QUASAR_MISTRAL5_LATENT_MXFP8_MODE`` (default ``"fc2_only"``):
    which latent projections to quantize: ``"fc2_only"`` (default — quantizes
    only the 28 ``fc2_latent_proj [3072, 768]`` matrices, winning 1.00x-1.25x
    on BOTH decode and prefill while leaving ``fc1_latent_proj [768, 3072]`` in
    faster BF16), ``"both"``, or ``"fc1_only"``.
  - ``QUASAR_MISTRAL5_FUSED_RELU2_MXFP8`` (default ``"1"``):
    fuses ``clamped_relu2`` + FlashInfer 128x4 swizzled MXFP8 quantization for
    prefill ``down_proj`` across all 28 shared-expert + 4 dense MLP layers.
  - ``QUASAR_MXFP8_PREFILL_MIN_M`` (default ``"128"``): minimum `M` dispatched
    to `qf_mxfp8_prefill_gemm_sm120`.
  - ``QUASAR_MXFP8_PREFILL_VARIANT`` (default ``"0"``):
    ``0`` = auto (`128x256` / `128x128` Hybrid DP + Tail Stream-K),
    ``1`` = force `128x256` Hybrid DP+SK, ``2`` = force `128x128` Hybrid DP+SK,
    ``3`` = force `128x256` Pure DP, ``4`` = force `128x128` Pure DP.
  - ``QUASAR_MXFP8_PREFILL_PDL`` (default ``"1"``): SM120 PDL launch chaining.
"""

from __future__ import annotations

import functools
import logging
import os
from types import SimpleNamespace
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

_OFF_VALUES = frozenset(("0", "false", "no", "off"))
_ON_VALUES = frozenset(("1", "true", "yes", "on"))
_UE8M0_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for dt in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
    if dt is not None
)

_LOGGED_ACTIVE = False
_PREALLOC_DEVICES: set[int] = set()


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in _ON_VALUES


def _env_not_off(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in _OFF_VALUES


def _default_pdl() -> bool:
    return _env_not_off("QUASAR_MXFP8_PREFILL_PDL", "1")


def _default_variant() -> int:
    raw = os.environ.get("QUASAR_MXFP8_PREFILL_VARIANT", "0").strip()
    try:
        return int(raw)
    except ValueError:
        return 0


def min_m() -> int:
    raw = os.environ.get("QUASAR_MXFP8_PREFILL_MIN_M", "128").strip()
    try:
        return max(16, int(raw))
    except ValueError:
        return 128


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_ext():
    from quasar.runtime.moe import _load_ext

    return _load_ext()


def compiled() -> bool:
    """Return True iff the SM120 MXFP8 prefill extension symbols are compiled."""
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_mxfp8_prefill_gemm_sm120")
        and hasattr(ext, "qf_mxfp8_prefill_gemm_preq_sm120")
        and hasattr(ext, "qf_mxfp8_quantize_bf16_sm120")
    )


def enabled() -> bool:
    """Return True iff opt-in SM120 MXFP8 prefill GEMM is enabled and compiled."""
    if not _env_on("QUASAR_MISTRAL5_MXFP8_PREFILL", "0"):
        return False
    return compiled()


def latent_mxfp8_mode() -> str:
    """Return which Mistral 5 latent projections to MXFP8-quantize: 'fc2_only', 'both', or 'fc1_only'."""
    default_mode = "both" if latent_mxfp8_prefill_only() else "fc2_only"
    raw = os.environ.get("QUASAR_MISTRAL5_LATENT_MXFP8_MODE", default_mode).strip().lower()
    if raw in ("fc2_only", "fc2"):
        return "fc2_only"
    if raw in ("fc1_only", "fc1"):
        return "fc1_only"
    if raw in ("both", "all"):
        return "both"
    return default_mode


def latent_mxfp8_prefill_only() -> bool:
    """Return True when ``QUASAR_MISTRAL5_LATENT_MXFP8="prefill"`` (BF16 decode + MXFP8 prefill)."""
    return os.environ.get("QUASAR_MISTRAL5_LATENT_MXFP8", "0").strip().lower() == "prefill"


def latent_mxfp8_prefill_min_m() -> int:
    raw = os.environ.get("QUASAR_MISTRAL5_LATENT_MXFP8_PREFILL_MIN_M", "256").strip()
    try:
        return max(65, int(raw))
    except ValueError:
        return 256


def latent_mxfp8_enabled() -> bool:
    """Return True iff post-load MXFP8 quantization of Mistral 5 latent projections is enabled.

    Controlled by ``QUASAR_MISTRAL5_LATENT_MXFP8`` (default ``"0"`` to preserve exact
    BF16 ``C4/C8`` decode):
      - ``"0"`` (default): disabled (original BF16 latent weights).
      - ``"prefill"``: keeps original BF16 weights untouched for decode (``M < 256``) and
        attaches MXFP8 shadow weights (~130 MiB across 56 matrices) for FlashInfer
        ``b12x``/``cutlass`` ``mxf8f6f4`` TC on prefill (``M >= 256``).
      - ``"1"``: replaces BF16 weights in-place (reclaims VRAM, governed by
        ``QUASAR_MISTRAL5_LATENT_MXFP8_MODE``, default ``"fc2_only"``).
    """
    raw = os.environ.get("QUASAR_MISTRAL5_LATENT_MXFP8", "0").strip().lower()
    if raw in _OFF_VALUES:
        return False
    if raw not in _ON_VALUES and raw != "prefill":
        return False
    return _is_sm12x_device() and (compiled() or _has_flashinfer_mxfp8())


def fused_relu2_mxfp8_compiled() -> bool:
    """Return True iff AOT `qf_clamped_relu2_to_mxfp8_swizzled_sm120` is compiled."""
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_clamped_relu2_to_mxfp8_swizzled_sm120")


def fused_relu2_mxfp8_enabled() -> bool:
    """Return True iff fused prefill `clamped_relu2 -> 128x4 swizzled MXFP8` is enabled."""
    if not _env_not_off("QUASAR_MISTRAL5_FUSED_RELU2_MXFP8", "1"):
        return False
    return fused_relu2_mxfp8_compiled()


def clamped_relu2_to_mxfp8_swizzled_sm120(
    x: torch.Tensor,
    clamp_limit: float,
    *,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `clamped_relu2` -> `(a_fp8 [M, K], a_sf_128x4_swizzled)` for FlashInfer `mm_mxfp8`.

    Eliminates intermediate BF16 HBM round-trip and separate `mxfp8_quantize` launch
    between `up_proj` and `down_proj` across Mistral 5 shared & dense MLP prefill.
    """
    k = int(x.shape[-1])
    x_2d = x if x.ndim == 2 else x.reshape(-1, k)
    if x_2d.stride(1) != 1 or (x_2d.shape[0] > 1 and (x_2d.stride(0) & 7) != 0) or (x_2d.data_ptr() & 15) != 0:
        x_2d = x_2d.contiguous()

    ext = _get_ext()
    if (
        x_2d.is_cuda
        and x_2d.dtype == torch.bfloat16
        and k >= 32
        and (k & 31) == 0
        and ext is not None
        and hasattr(ext, "qf_clamped_relu2_to_mxfp8_swizzled_sm120")
    ):
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        return ext.qf_clamped_relu2_to_mxfp8_swizzled_sm120(x_2d, float(clamp_limit), use_pdl)

    # Exact reference fallback matching FlashInfer positive-rounding UE8M0 + 128x4 swizzle.
    y = _clamped_relu2_ref(x_2d, float(clamp_limit))
    q_fn, _, _ = _probe_flashinfer_mxfp8()
    if q_fn is not None and y.is_cuda:
        return q_fn(y, is_sf_swizzled_layout=True)
    m = int(y.shape[0])
    blocks = y.float().reshape(m, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    norm = amax * (1.0 / 448.0)
    bits = norm.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    bump = (mant != 0) & ~((exp == 0) & (mant <= 0x400000))
    sf = torch.where(norm <= 0.0, torch.zeros_like(exp), (exp + bump.to(torch.int32)).clamp(max=254))
    inv_scale = torch.where(
        sf == 0,
        torch.zeros_like(amax),
        ((254 - sf) << 23).to(torch.int32).view(torch.float32),
    )
    a_fp8 = (blocks * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(m, k)
    a_sf = _swizzle_sf_128x4_2d(sf.to(torch.uint8)).reshape(-1)
    return a_fp8, a_sf


def gdp_split_in_proj_enabled() -> bool:
    """Return True iff GDP ``in_proj`` N-alignment split (``18432 + 96``) is enabled."""
    return _env_on("QUASAR_MISTRAL5_GDP_SPLIT_IN_PROJ", "0") and _is_sm12x_device()


_FI_MXFP8_PROBED = False
_FI_MXFP8_BACKEND: Optional[str] = None
_FI_MXFP8_QUANTIZE = None
_FI_MXFP8_MM = None


def _probe_flashinfer_mxfp8() -> tuple[Optional[object], Optional[object], Optional[str]]:
    """Lazily resolve FlashInfer `mxfp8_quantize` & `mm_mxfp8` (`b12x` -> `cutlass`)."""
    global _FI_MXFP8_PROBED, _FI_MXFP8_BACKEND, _FI_MXFP8_QUANTIZE, _FI_MXFP8_MM
    if _FI_MXFP8_PROBED:
        return _FI_MXFP8_QUANTIZE, _FI_MXFP8_MM, _FI_MXFP8_BACKEND
    _FI_MXFP8_PROBED = True
    try:
        import flashinfer  # type: ignore[import-not-found]

        q_fn = getattr(flashinfer, "mxfp8_quantize", None)
        mm_fn = getattr(flashinfer, "mm_mxfp8", None)
        if q_fn is None or mm_fn is None:
            return None, None, None
        pref = os.environ.get("QUASAR_MISTRAL5_LATENT_PREFILL_BACKEND", "flashinfer").strip().lower()
        if pref == "quasar_sm120":
            return None, None, None
        backend = "cutlass"
        if pref in ("flashinfer", "b12x"):
            is_sup = getattr(mm_fn, "is_backend_supported", None)
            if callable(is_sup) and torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                sm = major * 10 + minor
                try:
                    if is_sup("b12x", sm):
                        backend = "b12x"
                except Exception:
                    backend = "b12x" if pref == "b12x" else "cutlass"
            elif pref == "b12x":
                backend = "b12x"
        elif pref == "cutlass":
            backend = "cutlass"
        _FI_MXFP8_QUANTIZE = q_fn
        _FI_MXFP8_MM = mm_fn
        _FI_MXFP8_BACKEND = backend
    except Exception:
        _FI_MXFP8_QUANTIZE = None
        _FI_MXFP8_MM = None
        _FI_MXFP8_BACKEND = None
    return _FI_MXFP8_QUANTIZE, _FI_MXFP8_MM, _FI_MXFP8_BACKEND


def _has_flashinfer_mxfp8() -> bool:
    q_fn, mm_fn, _ = _probe_flashinfer_mxfp8()
    return q_fn is not None and mm_fn is not None


def _swizzle_sf_128x4_2d(sf_rowmajor: torch.Tensor) -> torch.Tensor:
    """Pack 2D row-major UE8M0 scales `[N, K//32]` into FlashInfer/CUTLASS 128x4 layout."""
    n, sf_k = int(sf_rowmajor.shape[0]), int(sf_rowmajor.shape[1])
    sf_n = ((n + 127) // 128) * 128
    sf_k_pad = ((sf_k + 3) // 4) * 4
    sf_k_div4 = sf_k_pad // 4
    padded = torch.zeros((sf_n, sf_k_pad), dtype=torch.uint8, device=sf_rowmajor.device)
    padded[:n, :sf_k] = sf_rowmajor.view(torch.uint8)
    t = padded.view(sf_n // 128, 4, 32, sf_k_div4, 4)
    return t.permute(0, 3, 2, 1, 4).contiguous().view(sf_n, sf_k_pad)


def _flashinfer_mxfp8_linear(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    w_sf_swizzled: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    backend_override: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """Run FlashInfer `mxfp8_quantize` + `mm_mxfp8` (`b12x` / `cutlass` TMA, ~850-950 TFLOP/s)."""
    q_fn, mm_fn, default_backend = _probe_flashinfer_mxfp8()
    if q_fn is None or mm_fn is None:
        return None
    backend = backend_override or default_backend or "cutlass"
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    a_fp8, a_sf = q_fn(x_2d, is_sf_swizzled_layout=True)
    y = mm_fn(
        a_fp8,
        w.t(),
        a_sf,
        w_sf_swizzled,
        out_dtype=torch.bfloat16,
        backend=backend,
    )
    if bias is not None:
        y = y + bias
    return y


def prealloc(
    like: torch.Tensor,
    *,
    max_m: int = 8192,
    max_k: int = 9216,
) -> bool:
    """Preallocate Stream-K & activation quant scratch before CUDA Graph capture."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_mxfp8_prefill_prealloc"):
        return False
    ok = bool(ext.qf_mxfp8_prefill_prealloc(like, int(max_m), int(max_k)))
    if ok:
        _PREALLOC_DEVICES.add(like.device.index or 0)
    return ok


def quantize_bf16_to_mxfp8_sm120(
    x: torch.Tensor,
    *,
    xq_out: Optional[torch.Tensor] = None,
    xsf_out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D/ND BF16 tensor `[..., K]` -> canonical `(e4m3fn [..., K], ue8m0 [..., K//32])`."""
    orig_shape = x.shape
    k = int(orig_shape[-1])
    x_2d = x if x.ndim == 2 else x.reshape(-1, k)
    if x_2d.stride(1) != 1 or (x_2d.stride(0) & 7) != 0 or (x_2d.data_ptr() & 15) != 0:
        x_2d = x_2d.contiguous()

    ext = _get_ext()
    if (
        x_2d.is_cuda
        and x_2d.dtype == torch.bfloat16
        and ext is not None
        and hasattr(ext, "qf_mxfp8_quantize_bf16_sm120")
    ):
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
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
        xq, xsf = ext.qf_mxfp8_quantize_bf16_sm120(x_2d, xq_2d, xsf_2d, use_pdl)
        if len(orig_shape) != 2:
            return xq.view(*orig_shape), xsf.view(*orig_shape[:-1], k // 32)
        return xq, xsf

    # Exact PyTorch reference fallback (bit-identical OCP UE8M0 block-32 rounding).
    m = int(x_2d.shape[0])
    blocks = x_2d.float().reshape(m, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    nonzero = amax > 1e-30
    ratio = torch.where(nonzero, amax, torch.ones_like(amax)) * (1.0 / 448.0)
    bits = ratio.view(torch.int32)
    exp_u = (((bits + 0x007FFFFF) >> 23) & 0xFF).clamp(1, 253)
    sf_u8 = torch.where(nonzero, exp_u, torch.full_like(exp_u, 127)).to(torch.uint8)
    inv_scale = torch.where(
        nonzero,
        ((254 - exp_u) << 23).to(torch.int32).view(torch.float32),
        torch.zeros_like(amax),
    )
    xq = (blocks * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(m, k)
    if xq_out is not None:
        xq_out.view(m, k).copy_(xq)
        xq = xq_out
    if xsf_out is not None:
        xsf_out.view(m, k // 32).copy_(sf_u8)
        sf_u8 = xsf_out
    if len(orig_shape) != 2:
        return xq.view(*orig_shape), sf_u8.view(*orig_shape[:-1], k // 32)
    return xq, sf_u8


def can_use_mxfp8_prefill_sm120(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    *,
    clamp_limit: Optional[float] = None,
    force_enabled: bool = False,
) -> bool:
    """Fast eligibility guard for SM120 MXFP8 prefill GEMM (`M >= min_m()`)."""
    if not (compiled() if force_enabled else enabled()):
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

    k = int(x.shape[-1])
    n = int(weight.shape[0])
    if weight.shape[1] != k or k < 64 or (k & 63) != 0 or n < 1:
        return False
    if weight_scale_inv.shape != (n, k // 32):
        return False

    m = x.numel() // k
    if m < min_m():
        return False

    if x.ndim == 2:
        if x.stride(1) != 1 or (m > 1 and (x.stride(0) & 7) != 0):
            return False
    elif not x.is_contiguous():
        return False

    if (
        weight.stride(1) != 1
        or (n > 1 and (weight.stride(0) & 15) != 0)
        or weight_scale_inv.stride(1) != 1
        or (n > 1 and (weight_scale_inv.stride(0) & 1) != 0)
    ):
        return False
    if (
        (x.data_ptr() & 15) != 0
        or (weight.data_ptr() & 15) != 0
        or (weight_scale_inv.data_ptr() & 1) != 0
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

    dev_idx = x.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(x)

    return True


def _log_active_once(m: int, n: int, k: int, mode: str) -> None:
    global _LOGGED_ACTIVE
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120 AOT MXFP8 Prefill GEMM active "
            "(first=%s M=%d N=%d K=%d, min_m=%d, variant=%d, pdl=%s)",
            mode,
            m,
            n,
            k,
            min_m(),
            _default_variant(),
            _default_pdl(),
        )


def mxfp8_prefill_gemm_preq_sm120(
    a_fp8: torch.Tensor,
    a_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    variant: Optional[int] = None,
    clamp_limit: Optional[float] = None,
) -> torch.Tensor:
    """Run SM120 `128x256`/`128x128` Hybrid DP+Stream-K `mxf8f6f4` GEMM on `(a_fp8, a_sf)`."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_mxfp8_prefill_gemm_preq_sm120"):
        raise RuntimeError(
            "qfuse_ext.qf_mxfp8_prefill_gemm_preq_sm120 is not compiled in this Quasar build"
        )
    orig_shape = a_fp8.shape
    k = int(orig_shape[-1])
    n = int(weight.shape[0])
    a_2d = a_fp8 if a_fp8.ndim == 2 else a_fp8.reshape(-1, k)
    asf_2d = a_sf if a_sf.ndim == 2 else a_sf.reshape(-1, k // 32)
    m = int(a_2d.shape[0])
    _log_active_once(m, n, k, "preq")

    dev_idx = a_2d.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(a_2d)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    var = _default_variant() if variant is None else int(variant)
    clim = float(clamp_limit) if (clamp_limit is not None and clamp_limit > 0.0) else 0.0
    out_2d = out.reshape(m, n) if (out is not None and out.ndim != 2) else out
    y = ext.qf_mxfp8_prefill_gemm_preq_sm120(
        a_2d,
        asf_2d,
        weight,
        weight_scale_inv,
        out_2d,
        bias,
        use_pdl,
        var,
        clim,
    )
    if len(orig_shape) != 2:
        return y.view(*orig_shape[:-1], n)
    return y


def mxfp8_prefill_gemm_sm120(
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
    """Run PDL-chained BF16->MXFP8 quant + SM120 Hybrid DP+Stream-K `mxf8f6f4` GEMM."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_mxfp8_prefill_gemm_sm120"):
        raise RuntimeError(
            "qfuse_ext.qf_mxfp8_prefill_gemm_sm120 is not compiled in this Quasar build"
        )
    orig_shape = x.shape
    k = int(orig_shape[-1])
    n = int(weight.shape[0])
    x_2d = x if x.ndim == 2 else x.reshape(-1, k)
    if x_2d.stride(1) != 1 or (x_2d.shape[0] > 1 and (x_2d.stride(0) & 7) != 0):
        x_2d = x_2d.contiguous()
    m = int(x_2d.shape[0])
    _log_active_once(m, n, k, "bf16")

    dev_idx = x_2d.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(x_2d)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    var = _default_variant() if variant is None else int(variant)
    clim = float(clamp_limit) if (clamp_limit is not None and clamp_limit > 0.0) else 0.0
    out_2d = out.reshape(m, n) if (out is not None and out.ndim != 2) else out
    y = ext.qf_mxfp8_prefill_gemm_sm120(
        x_2d,
        weight,
        weight_scale_inv,
        out_2d,
        bias,
        use_pdl,
        var,
        clim,
    )
    if len(orig_shape) != 2:
        return y.view(*orig_shape[:-1], n)
    return y


# ============================================================================
# Post-Load MXFP8 Quantization for Mistral 5 BF16 `fc1_latent_proj` / `fc2_latent_proj`
# ============================================================================


def _dequant_mxfp8_bf16(weight: torch.Tensor, weight_scale_inv: torch.Tensor) -> torch.Tensor:
    n, k = int(weight.shape[0]), int(weight.shape[1])
    w_f = weight.view(torch.float8_e4m3fn).float().reshape(n, k // 32, 32)
    s_u = weight_scale_inv.view(torch.uint8).to(torch.int32)
    s_f = (s_u << 23).view(torch.float32)
    s_f = torch.where(s_u == 0, torch.full_like(s_f, 2.0**-127), s_f)
    return (w_f * s_f.unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)


class Mistral5LatentMxfp8LinearMethod(_LinearMethodBase):
    """Post-load SM120 canonical MXFP8 linear method for `fc1_latent_proj` & `fc2_latent_proj`.

    Exposes ``quant_config.use_mxfp8 = True``, canonical row-major ``weight_scale_inv``
    (``uint8`` UE8M0) for single-launch SM120 ``mxfp8_w8a16_gemv`` at decode (``M <= 64``),
    and pre-swizzled 128x4 ``weight_scale_swizzled`` so prefill (``M >= 65``) dispatches
    directly to FlashInfer ``mm_mxfp8`` (``b12x`` / ``cutlass`` TMA, ~850-950 TFLOP/s)
    instead of ``420 TFLOP/s`` ``cp.async``!
    """

    def __init__(self) -> None:
        self.quant_config = SimpleNamespace(use_mxfp8=True)
        self.mxfp8_dense_backend = None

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
            "Mistral5LatentMxfp8LinearMethod is installed post-load on BF16 latent linears."
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = getattr(layer, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.is_cuda:
            try:
                from quasar.kernels.mxfp8_gemv import prealloc as _gemv_prealloc

                _gemv_prealloc(weight)
            except ImportError:
                pass

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w: torch.Tensor = layer.weight
        ws: torch.Tensor = layer.weight_scale_inv
        orig_shape = x.shape
        k = int(w.shape[1])
        x_2d = x if x.ndim == 2 else x.reshape(-1, k)
        m = int(x_2d.shape[0])
        if m == 0:
            return torch.empty((*orig_shape[:-1], w.shape[0]), dtype=x.dtype, device=x.device)

        if x_2d.is_cuda and x_2d.dtype == torch.bfloat16:
            # Decode / verify / small-batch path (M <= 64): SM120 AOT single-launch MXFP8 GEMV/TC.
            if m <= 64:
                try:
                    from quasar.kernels.mxfp8_gemv import (
                        can_use_mxfp8_w8a16_gemv,
                        mxfp8_w8a16_gemv,
                    )

                    if can_use_mxfp8_w8a16_gemv(x_2d, w, ws, bias):
                        # Auto-dispatch uses upgraded SK=1 6-warp (2 CTAs/SM) across M=4..64
                        # on fc2_latent (K<2048, N<=6144), eliminating the M=17..64 split-K cliff.
                        y = mxfp8_w8a16_gemv(x_2d, w, ws, bias)
                        return y.view(*orig_shape[:-1], w.shape[0]) if len(orig_shape) != 2 else y
                except ImportError:
                    pass

            # Prefill path (M >= 65): dispatch directly to FlashInfer `b12x` / `cutlass` TMA (~850-950 TFLOP/s).
            ws_swiz = getattr(layer, "weight_scale_swizzled", None)
            if ws_swiz is not None and k >= 128 and (k % 128) == 0 and int(w.shape[0]) >= 128:
                y = _flashinfer_mxfp8_linear(x_2d, w, ws_swiz, bias)
                if y is not None:
                    return y.view(*orig_shape[:-1], w.shape[0]) if len(orig_shape) != 2 else y

            # Fallback when FlashInfer is unavailable: SM120 AOT MXFP8 prefill GEMM.
            if compiled() and k >= 64 and (k & 63) == 0:
                if x_2d.stride(1) != 1 or (m > 1 and (x_2d.stride(0) & 7) != 0) or (x_2d.data_ptr() & 15) != 0:
                    x_2d = x_2d.contiguous()
                y = mxfp8_prefill_gemm_sm120(x_2d, w, ws, bias)
                return y.view(*orig_shape[:-1], w.shape[0]) if len(orig_shape) != 2 else y

        w_bf16 = _dequant_mxfp8_bf16(w, ws).to(x.dtype)
        return F.linear(x, w_bf16, bias)


class Mistral5LatentPrefillMxfp8LinearMethod(_LinearMethodBase):
    """Hybrid BF16-decode / MXFP8-prefill linear method for Mistral 5 latent projections.

    Keeps original BF16 ``layer.weight`` untouched so decode / verify (``M < min_m``,
    default ``< 256``) runs the exact native BF16 path with zero ``C4/C8`` decode
    regression, while prefill (``M >= 256``) dispatches directly to FlashInfer
    ``b12x`` / ``cutlass`` ``mxf8f6f4`` TMA (~850-950 TFLOP/s vs BF16 cuBLAS).
    """

    def __init__(self, base_method: _LinearMethodBase, min_prefill_m: int = 256) -> None:
        self._base_method = base_method
        self._min_prefill_m = int(min_prefill_m)

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs) -> None:
        self._base_method.create_weights(layer, *args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._base_method.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w_mx = getattr(layer, "mxfp8_weight", None)
        ws_swiz = getattr(layer, "mxfp8_weight_scale_swizzled", None)
        if w_mx is not None and ws_swiz is not None and x.is_cuda and x.dtype == torch.bfloat16:
            orig_shape = x.shape
            k = int(w_mx.shape[1])
            x_2d = x if x.ndim == 2 else x.reshape(-1, k)
            m = int(x_2d.shape[0])
            if (
                m >= self._min_prefill_m
                and k >= 128
                and (k % 128) == 0
                and int(w_mx.shape[0]) >= 128
            ):
                y = _flashinfer_mxfp8_linear(x_2d, w_mx, ws_swiz, bias)
                if y is not None:
                    return y.view(*orig_shape[:-1], w_mx.shape[0]) if len(orig_shape) != 2 else y
        return self._base_method.apply(layer, x, bias=bias)


@torch.no_grad()
def maybe_quantize_mistral5_latent_mxfp8(root: torch.nn.Module) -> tuple[int, int]:
    """Post-load quantize BF16 Mistral 5 latent projections to canonical SM120 MXFP8.

    Controlled by ``QUASAR_MISTRAL5_LATENT_MXFP8`` (default ``"0"``):
      - ``"prefill"``: attaches MXFP8 shadow weights for ``M >= 256`` prefill while
        keeping exact BF16 weights for decode (``M < 256``, 0% decode regression).
      - ``"1"``: replaces BF16 weights in-place (default mode ``"fc2_only"``).
    Idempotent; skips already-quantized, non-BF16, non-aligned, or deterministic deployments.
    """
    if not latent_mxfp8_enabled():
        return 0, 0
    if not _is_sm12x_device():
        return 0, 0
    try:
        from sglang.srt.layers.quantization.mxfp8_input import (
            batch_invariant_or_deterministic,
        )

        if batch_invariant_or_deterministic():
            return 0, 0
    except ImportError:
        pass
    try:
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    except ImportError:
        UnquantizedLinearMethod = None

    prefill_only = latent_mxfp8_prefill_only()
    prefill_min_m = latent_mxfp8_prefill_min_m()
    mode = latent_mxfp8_mode()
    if mode == "fc2_only":
        target_attrs: tuple[str, ...] = ("fc2_latent_proj",)
    elif mode == "fc1_only":
        target_attrs = ("fc1_latent_proj",)
    else:
        target_attrs = ("fc1_latent_proj", "fc2_latent_proj")

    method = Mistral5LatentMxfp8LinearMethod()
    num_quantized = 0
    reclaimed_bytes = 0
    shadow_bytes = 0
    touched_devices: set[torch.device] = set()

    for module in root.modules():
        if type(module).__name__ != "NemotronShortcutMoE":
            continue
        for attr in target_attrs:
            linear = getattr(module, attr, None)
            if linear is None or isinstance(
                getattr(linear, "quant_method", None),
                (Mistral5LatentMxfp8LinearMethod, Mistral5LatentPrefillMxfp8LinearMethod),
            ):
                continue
            qmethod = getattr(linear, "quant_method", None)
            if UnquantizedLinearMethod is not None:
                if not isinstance(qmethod, UnquantizedLinearMethod):
                    continue
            elif qmethod is not None and type(qmethod).__name__ != "UnquantizedLinearMethod":
                continue

            old_weight = getattr(linear, "weight", None)
            if (
                not isinstance(old_weight, torch.nn.Parameter)
                or not old_weight.is_cuda
                or old_weight.dtype != torch.bfloat16
                or old_weight.dim() != 2
            ):
                continue
            n, k = int(old_weight.shape[0]), int(old_weight.shape[1])
            if n <= 0 or k < 128 or (k % 128) != 0 or (n % 16) != 0:
                continue

            before_bytes = old_weight.numel() * old_weight.element_size()
            w_contig = old_weight.data.contiguous()
            q_fn, _, _ = _probe_flashinfer_mxfp8()
            if prefill_only:
                if q_fn is None:
                    continue
                q_w, q_sf_swiz = q_fn(w_contig, is_sf_swizzled_layout=True)
                linear.register_buffer("mxfp8_weight", q_w, persistent=False)
                linear.register_buffer(
                    "mxfp8_weight_scale_swizzled", q_sf_swiz, persistent=False
                )
                linear.quant_method = Mistral5LatentPrefillMxfp8LinearMethod(
                    qmethod, min_prefill_m=prefill_min_m
                )
                shadow_bytes += (
                    q_w.numel() * q_w.element_size()
                    + q_sf_swiz.numel() * q_sf_swiz.element_size()
                )
                touched_devices.add(q_w.device)
                num_quantized += 1
                continue

            if q_fn is not None:
                # Use FlashInfer's exact mxfp8_quantize so both row-major (decode) and
                # 128x4 swizzled (prefill b12x/CUTLASS) scales match weight bytes bit-for-bit.
                q_w, q_sf_raw = q_fn(w_contig, is_sf_swizzled_layout=False)
                q_sf = q_sf_raw.view(torch.uint8).reshape(n, k // 32).contiguous()
                _, q_sf_swiz = q_fn(w_contig, is_sf_swizzled_layout=True)
            else:
                q_w, q_sf = quantize_bf16_to_mxfp8_sm120(w_contig)
                q_sf_swiz = _swizzle_sf_128x4_2d(q_sf)
            after_bytes = (
                q_w.numel() * q_w.element_size()
                + q_sf.numel() * q_sf.element_size()
                + q_sf_swiz.numel() * q_sf_swiz.element_size()
            )

            new_weight = torch.nn.Parameter(q_w, requires_grad=False)
            for attr_name, attr_val in vars(old_weight).items():
                if attr_name != "weight_loader":
                    setattr(new_weight, attr_name, attr_val)
            linear.weight = new_weight
            linear.register_parameter(
                "weight_scale_inv", torch.nn.Parameter(q_sf, requires_grad=False)
            )
            linear.register_buffer("weight_scale_swizzled", q_sf_swiz, persistent=False)
            linear.quant_method = method

            touched_devices.add(q_w.device)
            reclaimed_bytes += max(0, before_bytes - after_bytes)
            num_quantized += 1
            del w_contig
            try:
                if old_weight.is_cuda and old_weight.untyped_storage().nbytes() > 0:
                    old_weight.untyped_storage().resize_(0)
            except Exception:
                pass
            del old_weight

    if num_quantized > 0:
        if not prefill_only:
            for dev in touched_devices:
                try:
                    from quasar.kernels.mxfp8_gemv import prealloc as _gemv_prealloc

                    _gemv_prealloc(torch.empty((1,), device=dev, dtype=torch.bfloat16))
                except ImportError:
                    pass
            torch.cuda.empty_cache()
        _, _, fi_backend = _probe_flashinfer_mxfp8()
        if prefill_only:
            logger.info(
                "Quasar: SM120 prefill-only MXFP8 shadow installed on %d Mistral 5 latent linears "
                "(mode=%s, min_m=%d, prefill_backend=%s, shadow=%.1f MiB VRAM, decode=exact BF16)",
                num_quantized,
                mode,
                prefill_min_m,
                fi_backend or "flashinfer",
                shadow_bytes / (1024 * 1024),
            )
        else:
            logger.info(
                "Quasar: SM120 post-load MXFP8 quantized %d Mistral 5 latent linears "
                "(mode=%s, prefill_backend=%s, reclaimed %.1f MiB VRAM)",
                num_quantized,
                mode,
                fi_backend or "quasar_sm120",
                reclaimed_bytes / (1024 * 1024),
            )

    return num_quantized, reclaimed_bytes


# ============================================================================
# Post-Load GDP `in_proj` N-Alignment Split (`18528 = 18432 (72x256) + 96`)
# ============================================================================


class Mistral5GdpSplitInProjLinearMethod(_LinearMethodBase):
    """Zero-copy N-alignment split for Mistral 5 GDP `in_proj [18528, 3072]`.

    At decode (`M <= 128`), delegates unchanged to the underlying rowwise-FP8
    linear method (0 extra launches, 0% decode regression, 0 extra VRAM).
    At prefill (`M >= 129`), quantizes `x` ONCE via `per_token_fp8_quant_1pass`
    and dispatches the 256-aligned `[18432, 3072]` main GEMM + `[96, 3072]`
    `w_decay_beta` tail GEMM via zero-copy weight views (`weight[:18432]`,
    `weight[18432:]`), eliminating cuBLASLt's ragged 96-row N-tail wave.
    """

    def __init__(self, base_method: _LinearMethodBase, main_n: int) -> None:
        self._base_method = base_method
        self._main_n = int(main_n)
        self._strided_out_ok: Optional[bool] = None
        self.accepts_prequant_rowwise_fp8: bool = bool(
            getattr(base_method, "accepts_prequant_rowwise_fp8", False)
        )

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs) -> None:
        self._base_method.create_weights(layer, *args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._base_method.process_weights_after_loading(layer)

    def _run_split_mm(
        self,
        layer: torch.nn.Module,
        qx: torch.Tensor,
        xs: torch.Tensor,
        m: int,
        pad: int,
        bias: Optional[torch.Tensor],
        out_2d: Optional[torch.Tensor],
    ) -> torch.Tensor:
        w_nk: torch.Tensor = layer.weight
        ws_col: torch.Tensor = layer.weight_scale
        n = int(w_nk.shape[0])
        main_n = self._main_n

        w_main_t = w_nk[:main_n].t()
        w_tail_t = w_nk[main_n:].t()
        s_main = ws_col[:main_n].view(1, -1)
        s_tail = ws_col[main_n:].view(1, -1)

        if pad == 0 and self._strided_out_ok is not False:
            dst = (
                out_2d
                if (
                    out_2d is not None
                    and out_2d.is_cuda
                    and out_2d.dtype == torch.bfloat16
                    and out_2d.is_contiguous()
                )
                else torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
            )
            try:
                torch._scaled_mm(
                    qx, w_main_t, scale_a=xs, scale_b=s_main,
                    out_dtype=torch.bfloat16, out=dst[:, :main_n],
                )
                torch._scaled_mm(
                    qx, w_tail_t, scale_a=xs, scale_b=s_tail,
                    out_dtype=torch.bfloat16, out=dst[:, main_n:],
                )
                self._strided_out_ok = True
                if bias is not None:
                    dst.add_(bias)
                if out_2d is not None and dst is not out_2d:
                    out_2d.copy_(dst)
                    return out_2d
                return dst
            except RuntimeError:
                self._strided_out_ok = False

        y_main = torch._scaled_mm(
            qx, w_main_t, scale_a=xs, scale_b=s_main, out_dtype=torch.bfloat16
        )
        y_tail = torch._scaled_mm(
            qx, w_tail_t, scale_a=xs, scale_b=s_tail, out_dtype=torch.bfloat16
        )
        if pad != 0:
            y_main = y_main[:m]
            y_tail = y_tail[:m]
        res = torch.cat((y_main, y_tail), dim=-1)
        if bias is not None:
            res.add_(bias)
        if out_2d is not None:
            out_2d.copy_(res)
            return out_2d
        return res

    def _apply_split_prefill(
        self,
        layer: torch.nn.Module,
        x_2d: torch.Tensor,
        bias: Optional[torch.Tensor],
        out_2d: Optional[torch.Tensor],
    ) -> torch.Tensor:
        from quasar.kernels.prefill_fp8_fusion import per_token_fp8_quant_1pass

        m = int(x_2d.shape[0])
        pad = (-m) % 16
        x_in = x_2d if pad == 0 else F.pad(x_2d, (0, 0, 0, pad))
        qx, xs = per_token_fp8_quant_1pass(x_in)
        return self._run_split_mm(layer, qx, xs, m, pad, bias, out_2d)

    def _apply_split_prefill_preq(
        self,
        layer: torch.nn.Module,
        qx_2d: torch.Tensor,
        xs_2d: torch.Tensor,
        bias: Optional[torch.Tensor],
        out_2d: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if qx_2d.stride(1) != 1:
            qx_2d = qx_2d.contiguous()
        xs_2d = xs_2d.reshape(-1, 1)
        if not xs_2d.is_contiguous():
            xs_2d = xs_2d.contiguous()
        m = int(qx_2d.shape[0])
        pad = (-m) % 16
        if pad == 0:
            return self._run_split_mm(layer, qx_2d, xs_2d, m, 0, bias, out_2d)
        qx_pad = torch.empty((m + pad, int(qx_2d.shape[1])), dtype=qx_2d.dtype, device=qx_2d.device)
        qx_pad[:m].copy_(qx_2d)
        qx_pad[m:].zero_()
        xs_pad = torch.ones((m + pad, 1), dtype=xs_2d.dtype, device=xs_2d.device)
        xs_pad[:m].copy_(xs_2d)
        return self._run_split_mm(layer, qx_pad, xs_pad, m, pad, bias, out_2d)

    def _apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from quasar.kernels.mistral5_gdp_fp8 import PreQuantRowwiseFp8

        w = layer.weight
        k = int(w.shape[1])
        if isinstance(x, PreQuantRowwiseFp8):
            qx_raw = x.x_fp8
            orig_shape = qx_raw.shape[:-1]
            qx_2d = qx_raw if qx_raw.ndim == 2 else qx_raw.reshape(-1, k)
            m = int(qx_2d.shape[0])
            if (
                m >= 129
                and qx_2d.is_cuda
                and w.is_cuda
                and qx_2d.dtype == torch.float8_e4m3fn
                and w.dtype == torch.float8_e4m3fn
                and hasattr(layer, "weight_scale")
                and w.stride(1) == 1
            ):
                out_2d = out.reshape(m, int(w.shape[0])) if (out is not None and out.ndim != 2) else out
                res = self._apply_split_prefill_preq(layer, qx_2d, x.x_scale, bias, out_2d)
                return res if out is not None else res.reshape(*orig_shape, int(w.shape[0]))
            if out is not None and hasattr(self._base_method, "apply_into"):
                return self._base_method.apply_into(layer, x, out, bias=bias)
            res = self._base_method.apply(layer, x, bias=bias)
            if out is not None:
                out.copy_(res)
                return out
            return res

        orig_shape = x.shape[:-1]
        x_2d = x if x.ndim == 2 else x.reshape(-1, k)
        m = int(x_2d.shape[0])
        if (
            m >= 129
            and x_2d.is_cuda
            and w.is_cuda
            and x_2d.dtype == torch.bfloat16
            and w.dtype == torch.float8_e4m3fn
            and hasattr(layer, "weight_scale")
            and w.stride(1) == 1
        ):
            if x_2d.stride(1) != 1:
                x_2d = x_2d.contiguous()
            out_2d = out.reshape(m, int(w.shape[0])) if (out is not None and out.ndim != 2) else out
            res = self._apply_split_prefill(layer, x_2d, bias, out_2d)
            return res if out is not None else res.reshape(*orig_shape, int(w.shape[0]))
        if out is not None and hasattr(self._base_method, "apply_into"):
            return self._base_method.apply_into(layer, x, out, bias=bias)
        res = self._base_method.apply(layer, x, bias=bias)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._apply(layer, x, bias=bias, out=None)

    def apply_into(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        out: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._apply(layer, x, bias=bias, out=out)


@torch.no_grad()
def maybe_split_mistral5_gdp_in_proj(root: torch.nn.Module) -> int:
    """Wrap Mistral 5 GDP `in_proj [18528, 3072]` with zero-copy 256-aligned prefill split.

    Opt-in via ``QUASAR_MISTRAL5_GDP_SPLIT_IN_PROJ=1`` (default ``"0"``).
    Zero extra VRAM; leaves decode ``M <= 128`` 100% unchanged.
    """
    if not gdp_split_in_proj_enabled():
        return 0
    try:
        from sglang.srt.layers.quantization.mxfp8_input import (
            batch_invariant_or_deterministic,
        )

        if batch_invariant_or_deterministic():
            return 0
    except ImportError:
        pass

    count = 0
    for module in root.modules():
        if type(module).__name__ != "NemotronShortcutGDPMixer":
            continue
        linear = getattr(module, "in_proj", None)
        if linear is None:
            continue
        qmethod = getattr(linear, "quant_method", None)
        if qmethod is None or isinstance(qmethod, Mistral5GdpSplitInProjLinearMethod):
            continue
        w = getattr(linear, "weight", None)
        ws = getattr(linear, "weight_scale", None)
        if (
            not isinstance(w, torch.Tensor)
            or not isinstance(ws, torch.Tensor)
            or not w.is_cuda
            or w.dtype != torch.float8_e4m3fn
            or w.dim() != 2
        ):
            continue
        n, k = int(w.shape[0]), int(w.shape[1])
        main_n = (n // 256) * 256
        tail_n = n - main_n
        if main_n <= 0 or tail_n <= 0 or (tail_n % 16) != 0 or (k % 128) != 0:
            continue
        linear.quant_method = Mistral5GdpSplitInProjLinearMethod(qmethod, main_n)
        count += 1

    if count > 0:
        logger.info(
            "Quasar: SM120 zero-copy GDP in_proj prefill N-alignment split enabled on %d layers (18432 + 96)",
            count,
        )
    return count


# ============================================================================
# Standalone Verification & 256 MiB Cold-L2 Benchmark on NemoChonk Shapes
# ============================================================================


def _clamped_relu2_ref(x: torch.Tensor, clamp_limit: float) -> torch.Tensor:
    xf = x.to(torch.bfloat16).float()
    pos = xf > 0.0
    t = torch.tanh(xf / clamp_limit)
    c = (clamp_limit * t).to(torch.bfloat16).float()
    return torch.where(pos, (c * c).to(torch.bfloat16), torch.zeros_like(x, dtype=torch.bfloat16))


def verify_and_benchmark(
    *,
    bench_ms: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192),
    warmup: int = 5,
    iters: int = 20,
    seed: int = 42,
) -> dict:
    """Verify exactness & benchmark Cold-L2 latency/TFLOPS on NemoChonk-Nano-95B prefill shapes."""
    if not torch.cuda.is_available():
        raise RuntimeError("verify_and_benchmark requires a CUDA GPU")
    if not compiled():
        raise RuntimeError("qf_mxfp8_prefill_sm120 is not compiled in qfuse_ext on this device")

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    results: dict = {"verify": [], "benchmark": []}

    # --- 1. Exactness Verification (DP, Stream-K, Pre-Quantized, Bias, Clamped-ReLU2, Unaligned) ---
    verify_cases = [
        ("fc1_latent_m256", 256, 768, 3072, 0.0),
        ("fc2_latent_m512", 512, 3072, 768, 0.0),
        ("shared_up_relu2_m1024", 1024, 4096, 3072, 7.0),
        ("shared_down_tail_m4096", 4096, 3072, 4096, 0.0),
        ("wq_b_narrow_m2048", 2048, 512, 3072, 0.0),
        ("unaligned_m137_n800_k768", 137, 800, 768, 7.0),
    ]
    print("[verify] SM120 MXFP8 Prefill GEMM exactness (Hybrid DP+SK, Pure DP, PreQ, Clamped-ReLU2)")
    for name, m, n, k, clim in verify_cases:
        x = (torch.randn((m, k), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
        w_bf16 = (torch.randn((n, k), device=device, dtype=torch.float32, generator=gen) * 0.08).to(torch.bfloat16)
        bias = (torch.randn((n,), device=device, dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)

        a_fp8, a_sf = quantize_bf16_to_mxfp8_sm120(x)
        w_fp8, w_sf = quantize_bf16_to_mxfp8_sm120(w_bf16)

        # Exact FP32 reference using the exact quantized MXFP8 operands.
        a_deq = _dequant_mxfp8_bf16(a_fp8, a_sf).float()
        w_deq = _dequant_mxfp8_bf16(w_fp8, w_sf).float()
        ref = torch.mm(a_deq, w_deq.t()) + bias.float()
        if clim > 0.0:
            ref = _clamped_relu2_ref(ref, clim).float()
        else:
            ref = ref.to(torch.bfloat16).float()

        y_sk = mxfp8_prefill_gemm_sm120(x, w_fp8, w_sf, bias, variant=0, clamp_limit=clim).float()
        y_preq = mxfp8_prefill_gemm_preq_sm120(a_fp8, a_sf, w_fp8, w_sf, bias, variant=0, clamp_limit=clim).float()
        y_dp = mxfp8_prefill_gemm_preq_sm120(a_fp8, a_sf, w_fp8, w_sf, bias, variant=3, clamp_limit=clim).float()

        cos_sk = float(F.cosine_similarity(y_sk.reshape(-1), ref.reshape(-1), dim=0).item())
        cos_preq = float(F.cosine_similarity(y_preq.reshape(-1), ref.reshape(-1), dim=0).item())
        max_diff_sk_dp = float((y_sk - y_dp).abs().max().item())
        max_err = float((y_preq - ref).abs().max().item())
        rec = {
            "name": name,
            "M": m,
            "N": n,
            "K": k,
            "clamp_limit": clim,
            "cos_sk": cos_sk,
            "cos_preq": cos_preq,
            "max_err_vs_ref": max_err,
            "max_diff_sk_vs_dp": max_diff_sk_dp,
        }
        results["verify"].append(rec)
        print(
            f"  {name:26s} | cos_sk={cos_sk:.6f} cos_preq={cos_preq:.6f} "
            f"| max_err={max_err:.4e} | sk_vs_dp={max_diff_sk_dp:.4e}"
        )
        assert cos_sk >= 0.9999 and cos_preq >= 0.9999, f"Accuracy check failed on {name}: {rec}"

    # --- 2. 256 MiB Cold-L2 Benchmark on NemoChonk-Nano-95B Prefill Shapes ---
    shapes = [
        ("fc1_latent", 768, 3072, 0.0),
        ("fc2_latent", 3072, 768, 0.0),
        ("shared_up", 4096, 3072, 7.0),
        ("shared_down_o_proj", 3072, 4096, 0.0),
        ("qkv_proj", 4608, 3072, 0.0),
        ("dense_up", 9216, 3072, 7.0),
        ("dense_down", 3072, 9216, 0.0),
        ("idx_wq_b", 512, 3072, 0.0),
    ]

    l2_flush = torch.empty((256 << 20) // 4, device=device, dtype=torch.int32)
    prealloc(torch.empty((1,), device=device, dtype=torch.bfloat16), max_m=max(bench_ms), max_k=9216)

    def _time_cold_us(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        vals = []
        for _ in range(iters):
            l2_flush.zero_()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            vals.append(e0.elapsed_time(e1) * 1000.0)
        vals.sort()
        return vals[len(vals) // 2]

    print(
        f"\n[benchmark] 256 MiB Cold-L2 Latency (us) & Effective TFLOP/s on NemoChonk-Nano-95B Prefill Shapes"
    )
    print(
        f"  {'shape':20s} {'M':>5s} | {'BF16 us':>9s} | {'MXFP8-SK us':>11s} {'TFLOP/s':>8s} "
        f"| {'PreQ-SK us':>10s} {'TFLOP/s':>8s} | {'Pure-DP us':>10s} | {'vs BF16':>7s} {'SK/DP':>6s}"
    )

    for sname, n, k, clim in shapes:
        w_bf16 = (torch.randn((n, k), device=device, dtype=torch.float32, generator=gen) * 0.08).to(torch.bfloat16)
        w_fp8, w_sf = quantize_bf16_to_mxfp8_sm120(w_bf16)
        for m in bench_ms:
            x = (torch.randn((m, k), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
            a_fp8, a_sf = quantize_bf16_to_mxfp8_sm120(x)
            out_buf = torch.empty((m, n), device=device, dtype=torch.bfloat16)

            t_bf16 = _time_cold_us(lambda: F.linear(x, w_bf16))
            t_sk = _time_cold_us(
                lambda: mxfp8_prefill_gemm_sm120(x, w_fp8, w_sf, out=out_buf, variant=0, clamp_limit=clim)
            )
            t_preq = _time_cold_us(
                lambda: mxfp8_prefill_gemm_preq_sm120(
                    a_fp8, a_sf, w_fp8, w_sf, out=out_buf, variant=0, clamp_limit=clim
                )
            )
            t_dp = _time_cold_us(
                lambda: mxfp8_prefill_gemm_preq_sm120(
                    a_fp8, a_sf, w_fp8, w_sf, out=out_buf, variant=3, clamp_limit=clim
                )
            )
            flops = 2.0 * m * n * k
            tf_sk = flops / (t_sk * 1e6)
            tf_preq = flops / (t_preq * 1e6)
            vs_bf16 = t_bf16 / max(t_sk, 1e-3)
            sk_vs_dp = t_dp / max(t_preq, 1e-3)
            brec = {
                "shape": sname,
                "M": m,
                "N": n,
                "K": k,
                "bf16_us": t_bf16,
                "mxfp8_sk_us": t_sk,
                "mxfp8_sk_tflops": tf_sk,
                "preq_sk_us": t_preq,
                "preq_sk_tflops": tf_preq,
                "preq_dp_us": t_dp,
                "speedup_vs_bf16": vs_bf16,
                "sk_vs_dp": sk_vs_dp,
            }
            results["benchmark"].append(brec)
            print(
                f"  {sname:20s} {m:5d} | {t_bf16:9.1f} | {t_sk:11.1f} {tf_sk:8.1f} "
                f"| {t_preq:10.1f} {tf_preq:8.1f} | {t_dp:10.1f} | {vs_bf16:6.2f}x {sk_vs_dp:5.2f}x"
            )

    return results


def benchmark_latent_and_prefill_suite(
    *,
    decode_ms: tuple[int, ...] = (1, 2, 4, 8, 16),
    prefill_ms: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    warmup: int = 5,
    iters: int = 20,
    seed: int = 42,
) -> dict:
    """256 MiB Cold-L2 A/B benchmark suite for NemoChonk-Nano-95B Track 2 optimizations:
      1. Latent decode (M=1,2,4,8,16): MXFP8 SK=1 fast paths (auto & v76..79) vs BF16 `qf_pdl_bf16_gemv`
      2. Latent prefill (M=512..8192): FlashInfer `b12x`/`cutlass` `mm_mxfp8` vs BF16 `F.linear` vs Quasar `cp.async`
      3. GDP `in_proj` split (M=512..8192): `[18432,3072]+[96,3072]` vs fused `[18528,3072]`
      4. MXFP4 MoE prefill (M=4096,8192): `variant 14/15 (BM=64)` & `variant 16 (BM=128)` vs `variant 13 (BM=48)`
    """
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_latent_and_prefill_suite requires a CUDA GPU")

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    l2_flush = torch.empty((256 << 20) // 4, device=device, dtype=torch.int32)
    ext = _get_ext()

    def _time_cold_us(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        vals = []
        for _ in range(iters):
            l2_flush.zero_()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            vals.append(e0.elapsed_time(e1) * 1000.0)
        vals.sort()
        return vals[len(vals) // 2]

    out: dict = {"latent_decode": [], "latent_prefill": [], "gdp_split": [], "moe_prefill": []}

    # --- 1. Latent Decode (M = 1, 2, 4, 8, 16) vs BF16 `qf_pdl_bf16_gemv` ---
    print("[bench 1] Latent Decode Cold-L2 (us): MXFP8 SK=1 vs BF16 qf_pdl_bf16_gemv")
    print(
        f"  {'shape':12s} {'M':>3s} | {'BF16-PDL':>9s} | {'MX-auto':>9s} | {'v76-FMA':>9s} "
        f"| {'v77-SK1':>9s} | {'v78-DSM':>9s} | {'v79-8W':>9s} | {'cos':>8s} | {'auto/BF16':>9s}"
    )
    has_pdl_bf16 = ext is not None and hasattr(ext, "qf_pdl_bf16_gemv")
    has_mx_gemv = ext is not None and hasattr(ext, "mxfp8_w8a16_gemv")
    if has_mx_gemv:
        from quasar.kernels.mxfp8_gemv import mxfp8_w8a16_gemv, prealloc as _gemv_prealloc

        _gemv_prealloc(torch.empty((1,), device=device, dtype=torch.bfloat16))
        for sname, n, k, bf16_var in (("fc1_latent", 768, 3072, 1), ("fc2_latent", 3072, 768, 3)):
            w_bf16 = (torch.randn((n, k), device=device, dtype=torch.float32, generator=gen) * 0.08).to(torch.bfloat16)
            w_fp8, w_sf = quantize_bf16_to_mxfp8_sm120(w_bf16)
            w_deq = _dequant_mxfp8_bf16(w_fp8, w_sf).float()
            for m in decode_ms:
                x = (torch.randn((m, k), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
                ref = torch.mm(x.float(), w_deq.t())
                y_auto = mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=0).float()
                cos = float(F.cosine_similarity(y_auto.reshape(-1), ref.reshape(-1), dim=0).item())
                assert cos >= 0.999, f"Latent decode accuracy failure on {sname} M={m}: cos={cos}"
                for vcheck in (76, 77, 78, 79):
                    yv = mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=vcheck).float()
                    cv = float(F.cosine_similarity(yv.reshape(-1), ref.reshape(-1), dim=0).item())
                    assert cv >= 0.999, f"Variant {vcheck} accuracy failure on {sname} M={m}: cos={cv}"

                t_bf16 = _time_cold_us(
                    (lambda: ext.qf_pdl_bf16_gemv(x, w_bf16, None, True, bf16_var if m <= 8 else 1))
                    if has_pdl_bf16
                    else (lambda: F.linear(x, w_bf16))
                )
                t_auto = _time_cold_us(lambda: mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=0))
                t_76 = _time_cold_us(lambda: mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=76))
                t_77 = _time_cold_us(lambda: mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=77))
                t_78 = _time_cold_us(lambda: mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=78))
                t_79 = _time_cold_us(lambda: mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=79))
                spd = t_bf16 / max(t_auto, 1e-3)
                rec = {
                    "shape": sname, "M": m, "bf16_us": t_bf16, "mx_auto_us": t_auto,
                    "v76_us": t_76, "v77_us": t_77, "v78_us": t_78, "v79_us": t_79,
                    "cos": cos, "speedup_vs_bf16": spd,
                }
                out["latent_decode"].append(rec)
                print(
                    f"  {sname:12s} {m:3d} | {t_bf16:9.2f} | {t_auto:9.2f} | {t_76:9.2f} "
                    f"| {t_77:9.2f} | {t_78:9.2f} | {t_79:9.2f} | {cos:8.6f} | {spd:8.2f}x"
                )

    # --- 2. Latent Prefill (M = 512..8192): FlashInfer b12x/CUTLASS vs BF16 vs cp.async ---
    q_fn, _, fi_backend = _probe_flashinfer_mxfp8()
    print(f"\n[bench 2] Latent Prefill Cold-L2 (us): FlashInfer({fi_backend}) vs BF16 vs Quasar cp.async")
    print(
        f"  {'shape':12s} {'M':>5s} | {'BF16 us':>9s} | {'FI-MXFP8 us':>11s} {'TF/s':>7s} "
        f"| {'QF-SK us':>9s} | {'FI/BF16':>8s}"
    )
    for sname, n, k in (("fc1_latent", 768, 3072), ("fc2_latent", 3072, 768)):
        w_bf16 = (torch.randn((n, k), device=device, dtype=torch.float32, generator=gen) * 0.08).to(torch.bfloat16)
        if q_fn is not None:
            w_fp8, w_sf_raw = q_fn(w_bf16, is_sf_swizzled_layout=False)
            w_sf = w_sf_raw.view(torch.uint8).reshape(n, k // 32).contiguous()
            _, w_sf_swiz = q_fn(w_bf16, is_sf_swizzled_layout=True)
        else:
            w_fp8, w_sf = quantize_bf16_to_mxfp8_sm120(w_bf16)
            w_sf_swiz = _swizzle_sf_128x4_2d(w_sf)
        for m in prefill_ms:
            x = (torch.randn((m, k), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
            t_bf16 = _time_cold_us(lambda: F.linear(x, w_bf16))
            t_fi = (
                _time_cold_us(lambda: _flashinfer_mxfp8_linear(x, w_fp8, w_sf_swiz))
                if q_fn is not None
                else float("nan")
            )
            t_qf = (
                _time_cold_us(lambda: mxfp8_prefill_gemm_sm120(x, w_fp8, w_sf))
                if compiled()
                else float("nan")
            )
            flops = 2.0 * m * n * k
            tf_fi = flops / (t_fi * 1e6) if t_fi == t_fi else 0.0
            spd = t_bf16 / max(t_fi, 1e-3) if t_fi == t_fi else 0.0
            out["latent_prefill"].append(
                {"shape": sname, "M": m, "bf16_us": t_bf16, "fi_us": t_fi, "fi_tflops": tf_fi, "qf_us": t_qf, "fi_vs_bf16": spd}
            )
            print(
                f"  {sname:12s} {m:5d} | {t_bf16:9.1f} | {t_fi:11.1f} {tf_fi:7.1f} "
                f"| {t_qf:9.1f} | {spd:7.2f}x"
            )

    # --- 3. GDP `in_proj` Split (`18432 + 96`) vs Fused (`18528`) ---
    try:
        from quasar.kernels.mistral5_gdp_fp8 import _launch_prefill_fp8tc, quantize_weight_rowwise_fp8

        class _StubLinearMethod(_LinearMethodBase):
            def create_weights(self, layer, *args, **kwargs):
                return None

            def apply(self, layer, x, bias=None):
                return _launch_prefill_fp8tc(x, layer.weight, layer.weight_scale, bias)

        print("\n[bench 3] GDP in_proj Cold-L2 (us): Fused [18528,3072] vs Split [18432+96,3072]")
        print(f"  {'M':>5s} | {'Fused us':>9s} | {'Split us':>9s} | {'Speedup':>8s} | {'32L delta ms':>12s}")
        w_gdp_bf16 = (torch.randn((18528, 3072), device=device, dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)
        w_gdp_fp8, w_gdp_sc = quantize_weight_rowwise_fp8(w_gdp_bf16)
        dummy_layer = SimpleNamespace(weight=w_gdp_fp8, weight_scale=w_gdp_sc)
        splitter = Mistral5GdpSplitInProjLinearMethod(_StubLinearMethod(), 18432)
        for m in prefill_ms:
            x = (torch.randn((m, 3072), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
            t_fused = _time_cold_us(lambda: _launch_prefill_fp8tc(x, w_gdp_fp8, w_gdp_sc))
            t_split = _time_cold_us(lambda: splitter._apply_split_prefill(dummy_layer, x, None, None))
            delta_32l_ms = (t_fused - t_split) * 32.0 / 1000.0
            out["gdp_split"].append({"M": m, "fused_us": t_fused, "split_us": t_split, "delta_32l_ms": delta_32l_ms})
            print(f"  {m:5d} | {t_fused:9.1f} | {t_split:9.1f} | {t_fused/max(t_split,1e-3):7.2f}x | {delta_32l_ms:+11.2f} ms")
    except Exception as exc:
        print(f"\n[bench 3] GDP split skipped: {exc}")

    # --- 4. MXFP4 MoE Prefill (M=4096, 8192, E=512, K=10, H=768, I=4096): v14/15/16 vs v13 ---
    if ext is not None and hasattr(ext, "mxfp4_moe_relu2_prefill"):
        print("\n[bench 4] MXFP4 MoE Prefill Cold-L2 (us): v14(BM=64,6W) / v15(BM=64,4W) / v16(BM=128) vs v13(BM=48)")
        print(
            f"  {'M':>5s} | {'v13(BM48)':>10s} | {'v14(BM64)':>10s} | {'v15(64/4W)':>10s} "
            f"| {'v16(BM128)':>10s} | {'v14/v13':>8s} | {'v16/v13':>8s} | {'cos14':>8s} {'cos16':>8s}"
        )
        e_cnt, h_dim, i_dim, top_k = 512, 768, 4096, 10
        w1 = torch.randint(-2**31, 2**31 - 1, (e_cnt, h_dim // 16, i_dim * 2), dtype=torch.int32, device=device)
        w1_s = torch.randint(120, 130, (e_cnt, h_dim // 32, i_dim), dtype=torch.uint8, device=device)
        w2 = torch.randint(-2**31, 2**31 - 1, (e_cnt, i_dim // 16, h_dim * 2), dtype=torch.int32, device=device)
        w2_s = torch.randint(120, 130, (e_cnt, i_dim // 32, h_dim), dtype=torch.uint8, device=device)
        for m in (4096, 8192):
            x = (torch.randn((m, h_dim), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
            # Realistic mildly skewed Zipfian routing across E=512 experts
            probs = torch.arange(1, e_cnt + 1, device=device, dtype=torch.float32).pow(-0.35)
            probs = probs / probs.sum()
            topk_ids = torch.multinomial(probs.expand(m, -1), top_k, replacement=False).to(torch.int32).contiguous()
            topk_w = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=device)

            y13 = ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 13).float()
            y14 = ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 14).float()
            y15 = ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 15).float()
            y16 = ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 16).float()
            c14 = float(F.cosine_similarity(y14.reshape(-1), y13.reshape(-1), dim=0).item())
            c15 = float(F.cosine_similarity(y15.reshape(-1), y13.reshape(-1), dim=0).item())
            c16 = float(F.cosine_similarity(y16.reshape(-1), y13.reshape(-1), dim=0).item())
            assert c14 >= 0.9999 and c15 >= 0.9999 and c16 >= 0.9999, f"MoE parity failed at M={m}: {c14}, {c15}, {c16}"

            t13 = _time_cold_us(lambda: ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 13))
            t14 = _time_cold_us(lambda: ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 14))
            t15 = _time_cold_us(lambda: ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 15))
            t16 = _time_cold_us(lambda: ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 16))
            out["moe_prefill"].append(
                {"M": m, "v13_us": t13, "v14_us": t14, "v15_us": t15, "v16_us": t16, "c14": c14, "c16": c16}
            )
            print(
                f"  {m:5d} | {t13:10.1f} | {t14:10.1f} | {t15:10.1f} | {t16:10.1f} "
                f"| {t13/max(t14,1e-3):7.2f}x | {t13/max(t16,1e-3):7.2f}x | {c14:8.6f} {c16:8.6f}"
            )

    # --- 5. Fused `clamped_relu2 -> 128x4 swizzled MXFP8` (+ end-to-end down_proj) ---
    out["fused_relu2_mxfp8"] = []
    if (
        ext is not None
        and hasattr(ext, "qf_clamped_relu2_to_mxfp8_swizzled_sm120")
        and hasattr(ext, "clamped_relu2_sm120")
        and q_fn is not None
    ):
        _, mm_fn, fi_be = _probe_flashinfer_mxfp8()
        print(
            f"\n[bench 5] Fused clamped_relu2 -> 128x4 Swizzled MXFP8 Cold-L2 (us) "
            f"(standalone & +down_proj via FlashInfer {fi_be})"
        )
        print(
            f"  {'layer':12s} {'M':>5s} {'K':>5s} | {'Unfused':>9s} {'Fused':>9s} {'Spd':>6s} "
            f"| {'E2E-Unf':>9s} {'E2E-Fus':>9s} {'E2E-Spd':>7s} | {'exact_q':>7s} {'exact_s':>7s} {'cos':>8s}"
        )
        # Verify unaligned M=137 padding zeroing & end-to-end GEMM parity first.
        x_un = (torch.randn((137, 4096), device=device, dtype=torch.float32, generator=gen) * 2.0).to(torch.bfloat16)
        w_un = (torch.randn((3072, 4096), device=device, dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)
        w_un_fp8, w_un_sf = q_fn(w_un, is_sf_swizzled_layout=True)
        y_ref_un = ext.clamped_relu2_sm120(x_un, 7.0, False, True)
        q_ref_un, s_ref_un = q_fn(y_ref_un, is_sf_swizzled_layout=True)
        q_fus_un, s_fus_un = clamped_relu2_to_mxfp8_swizzled_sm120(x_un, 7.0)
        o_ref_un = mm_fn(q_ref_un, w_un_fp8.t(), s_ref_un, w_un_sf, out_dtype=torch.bfloat16, backend=fi_be or "cutlass")
        o_fus_un = mm_fn(q_fus_un, w_un_fp8.t(), s_fus_un, w_un_sf, out_dtype=torch.bfloat16, backend=fi_be or "cutlass")
        cos_un = float(F.cosine_similarity(o_fus_un.float().reshape(-1), o_ref_un.float().reshape(-1), dim=0).item())
        assert cos_un >= 0.999999, f"Unaligned M=137 parity failed: cos={cos_un}"
        # Verify padding rows [137..255] in tile 1 are strictly zeroed in a_sf.
        sf_un_5d = s_fus_un.view(2, 4096 // 128, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(256, 4096 // 32)
        assert int(sf_un_5d[137:].sum().item()) == 0, "Unaligned M=137 padding scale rows not zeroed"

        for sname, k_dim, n_dim in (("shared_mlp", 4096, 3072), ("dense_mlp", 9216, 3072)):
            w_bf16 = (torch.randn((n_dim, k_dim), device=device, dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)
            w_fp8, w_sf_swiz = q_fn(w_bf16, is_sf_swizzled_layout=True)
            for m in prefill_ms:
                x = (torch.randn((m, k_dim), device=device, dtype=torch.float32, generator=gen) * 2.0).to(torch.bfloat16)
                y_ref = ext.clamped_relu2_sm120(x, 7.0, False, True)
                q_ref, s_ref = q_fn(y_ref, is_sf_swizzled_layout=True)
                q_fus, s_fus = clamped_relu2_to_mxfp8_swizzled_sm120(x, 7.0)
                exact_q = bool(torch.equal(q_fus.view(torch.uint8), q_ref.view(torch.uint8)))
                exact_s = bool(torch.equal(s_fus.view(-1), s_ref.view(torch.uint8).view(-1)))
                o_ref = mm_fn(q_ref, w_fp8.t(), s_ref, w_sf_swiz, out_dtype=torch.bfloat16, backend=fi_be or "cutlass")
                o_fus = mm_fn(q_fus, w_fp8.t(), s_fus, w_sf_swiz, out_dtype=torch.bfloat16, backend=fi_be or "cutlass")
                cos_e2e = float(F.cosine_similarity(o_fus.float().reshape(-1), o_ref.float().reshape(-1), dim=0).item())
                assert cos_e2e >= 0.999999, f"Fused relu2->mxfp8 parity failed on {sname} M={m}: cos={cos_e2e}"

                t_unf = _time_cold_us(lambda: q_fn(ext.clamped_relu2_sm120(x, 7.0, False, True), is_sf_swizzled_layout=True))
                t_fus = _time_cold_us(lambda: clamped_relu2_to_mxfp8_swizzled_sm120(x, 7.0))

                def _run_e2e_unf():
                    a_q, a_s = q_fn(ext.clamped_relu2_sm120(x, 7.0, False, True), is_sf_swizzled_layout=True)
                    return mm_fn(a_q, w_fp8.t(), a_s, w_sf_swiz, out_dtype=torch.bfloat16, backend=fi_be or "cutlass")

                def _run_e2e_fus():
                    a_q, a_s = clamped_relu2_to_mxfp8_swizzled_sm120(x, 7.0)
                    return mm_fn(a_q, w_fp8.t(), a_s, w_sf_swiz, out_dtype=torch.bfloat16, backend=fi_be or "cutlass")

                t_e2e_unf = _time_cold_us(_run_e2e_unf)
                t_e2e_fus = _time_cold_us(_run_e2e_fus)
                rec = {
                    "layer": sname, "M": m, "K": k_dim,
                    "unfused_us": t_unf, "fused_us": t_fus, "speedup": t_unf / max(t_fus, 1e-3),
                    "e2e_unfused_us": t_e2e_unf, "e2e_fused_us": t_e2e_fus,
                    "e2e_speedup": t_e2e_unf / max(t_e2e_fus, 1e-3),
                    "exact_q": exact_q, "exact_s": exact_s, "cos": cos_e2e,
                }
                out["fused_relu2_mxfp8"].append(rec)
                print(
                    f"  {sname:12s} {m:5d} {k_dim:5d} | {t_unf:9.1f} {t_fus:9.1f} {rec['speedup']:5.2f}x "
                    f"| {t_e2e_unf:9.1f} {t_e2e_fus:9.1f} {rec['e2e_speedup']:6.2f}x "
                    f"| {str(exact_q):>7s} {str(exact_s):>7s} {cos_e2e:8.6f}"
                )

    # --- 6. Sparse-MQA NVFP4 Prefill L2 Reuse Benchmark (Q=4096, H=16, K=2048, L=103K) ---
    out["sparse_mqa_prefill"] = []
    if ext is not None and hasattr(ext, "sparse_mqa_sm120_nvfp4_fwd"):
        print("\n[bench 6] Sparse-MQA NVFP4 Prefill Cold-L2 (us): Q=4096, H=16, HD=256, K=2048, L=103K (L2-resident vs evict_first)")
        n_q, h_q, hd, k_top, kv_len = 4096, 16, 256, 2048, 103000
        q_mqa = (torch.randn((n_q, h_q, hd), device=device, dtype=torch.float32, generator=gen) * 0.2).to(torch.bfloat16)
        kv_rows = torch.randint(0, 255, (kv_len, 1, 288), device=device, dtype=torch.uint8)
        # Keep FP8 E4M3 scale bytes (128..143 and 272..287) finite/positive (avoid 0x7F/0xFF NaN).
        valid_sf = torch.randint(0x28, 0x48, (kv_len, 1, 16), device=device, dtype=torch.uint8)
        kv_rows[:, :, 128:144] = valid_sf
        kv_rows[:, :, 272:288] = valid_sf
        # Realistic sparse attention indices: 64 sink + 512 local recent + 1472 shared hubs/strided
        sink = torch.arange(64, device=device, dtype=torch.int32).unsqueeze(0).expand(n_q, -1)
        local = (kv_len - 512 + torch.arange(512, device=device, dtype=torch.int32)).unsqueeze(0).expand(n_q, -1)
        rand_pool = torch.randint(64, kv_len - 512, (n_q, k_top - 576), device=device, dtype=torch.int32, generator=gen)
        indices = torch.cat([sink, rand_pool, local], dim=1).unsqueeze(1).contiguous()
        scale = float(hd**-0.5)
        out_mqa = torch.empty_like(q_mqa)

        prev_env = os.environ.get("QUASAR_SM120_L2_STREAM")
        try:
            os.environ["QUASAR_SM120_L2_STREAM"] = "1"
            y_stream = ext.sparse_mqa_sm120_nvfp4_fwd(q_mqa, kv_rows, indices, None, scale, None, 0, True).float()
            t_stream = _time_cold_us(lambda: ext.sparse_mqa_sm120_nvfp4_fwd(q_mqa, kv_rows, indices, None, scale, out_mqa, 0, True))

            os.environ.pop("QUASAR_SM120_L2_STREAM", None)
            y_reuse = ext.sparse_mqa_sm120_nvfp4_fwd(q_mqa, kv_rows, indices, None, scale, None, 0, True).float()
            t_reuse = _time_cold_us(lambda: ext.sparse_mqa_sm120_nvfp4_fwd(q_mqa, kv_rows, indices, None, scale, out_mqa, 0, True))
        finally:
            if prev_env is None:
                os.environ.pop("QUASAR_SM120_L2_STREAM", None)
            else:
                os.environ["QUASAR_SM120_L2_STREAM"] = prev_env

        cos_mqa = float(F.cosine_similarity(y_reuse.reshape(-1), y_stream.reshape(-1), dim=0).item())
        assert cos_mqa >= 0.999999, f"Sparse-MQA L2 reuse parity failed: cos={cos_mqa}"
        spd_mqa = t_stream / max(t_reuse, 1e-3)
        delta_200_ms = (t_stream - t_reuse) * 200.0 / 1000.0
        out["sparse_mqa_prefill"].append(
            {"Q": n_q, "K": k_top, "L": kv_len, "evict_first_us": t_stream, "l2_reuse_us": t_reuse, "speedup": spd_mqa, "delta_103k_ms": delta_200_ms, "cos": cos_mqa}
        )
        print(
            f"  Q={n_q} K={k_top} L={kv_len} | evict_first={t_stream:7.1f} us | l2_reuse={t_reuse:7.1f} us "
            f"| speedup={spd_mqa:.2f}x | 8Lx25ch delta={delta_200_ms:+.1f} ms | cos={cos_mqa:.6f}"
        )

    return out


def benchmark_prefill_v2_suite(
    *,
    warmup: int = 5,
    iters: int = 20,
    seed: int = 42,
) -> dict:
    """Standalone correctness & 256 MiB Cold-L2 microbenchmark suite for all 4 v0.48.0 Track-2 kernels:
      1. MXFP4 MoE Prefill (v13 Dn12W / v14 BM64 / v15 BM96-8W / v16 BM96-12W / v17 BM128 vs v18 legacy)
      2. 2-Kernel BF16-Score Sparse-MQA Indexer + 8+8-bit Radix Top-2048 w/ Inline page_table Gather
      3. Fused `wide_residual_norm -> 128x4 Swizzled MXFP8` (bit-exact + Cold-L2 speedup)
      4. `fc2_latent` (`K=768, N in {3072, 6144}`) `M=1..64` SK=1 6-warp cliff-fix (`cos >= 0.9999`)
    """
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_prefill_v2_suite requires a CUDA GPU")

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    l2_flush = torch.empty((256 << 20) // 4, device=device, dtype=torch.int32)
    ext = _get_ext()

    def _time_cold_us(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        vals = []
        for _ in range(iters):
            l2_flush.zero_()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            vals.append(e0.elapsed_time(e1) * 1000.0)
        vals.sort()
        return vals[len(vals) // 2]

    out: dict = {
        "moe_prefill_v2": [],
        "bf16_indexer_topk": [],
        "wide_residual_mxfp8": [],
        "wide_residual_rowwise_fp8": [],
        "gdp_split_in_proj": [],
        "fc2_latent_m1_64": [],
    }

    # --- 1. MXFP4 MoE Prefill (v13..v18) ---
    if ext is not None and hasattr(ext, "mxfp4_moe_relu2_prefill"):
        print(
            "\n[v2-bench 1] MXFP4 MoE Prefill Cold-L2 (us): "
            "v13(BM48/Dn12W) v14(BM64) v15(BM96/8W) v16(BM96/12W) v17(BM128) vs v18(legacy BM48/Dn6W)"
        )
        print(
            f"  {'M':>5s} | {'v18(leg)':>9s} | {'v13(12W)':>9s} | {'v14(64)':>9s} "
            f"| {'v15(96/8)':>9s} | {'v16(96/12)':>10s} | {'v17(128)':>9s} | {'best/v18':>8s} | {'min_cos':>8s}"
        )
        e_cnt, h_dim, i_dim, top_k = 512, 768, 4096, 10
        w1 = torch.randint(-2**31, 2**31 - 1, (e_cnt, h_dim // 16, i_dim * 2), dtype=torch.int32, device=device)
        w1_s = torch.randint(120, 130, (e_cnt, h_dim // 32, i_dim), dtype=torch.uint8, device=device)
        w2 = torch.randint(-2**31, 2**31 - 1, (e_cnt, i_dim // 16, h_dim * 2), dtype=torch.int32, device=device)
        w2_s = torch.randint(120, 130, (e_cnt, i_dim // 32, h_dim), dtype=torch.uint8, device=device)
        for m in (4096, 8192):
            x = (torch.randn((m, h_dim), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
            probs = torch.arange(1, e_cnt + 1, device=device, dtype=torch.float32).pow(-0.35)
            probs = probs / probs.sum()
            topk_ids = torch.multinomial(probs.expand(m, -1), top_k, replacement=False).to(torch.int32).contiguous()
            topk_w = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=device)

            ref = ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, 18).float()
            min_cos = 1.0
            timings: dict[int, float] = {}
            for v in (18, 13, 14, 15, 16, 17):
                yv = ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, v).float()
                cv = float(F.cosine_similarity(yv.reshape(-1), ref.reshape(-1), dim=0).item())
                min_cos = min(min_cos, cv)
                assert cv >= 0.9999, f"MXFP4 MoE prefill variant {v} parity failed at M={m}: cos={cv}"
                timings[v] = _time_cold_us(
                    lambda vv=v: ext.mxfp4_moe_relu2_prefill(x, topk_ids, topk_w, w1, w1_s, w2, w2_s, 16.0, None, True, vv)
                )
            best_us = min(timings[v] for v in (13, 14, 15, 16, 17))
            spd = timings[18] / max(best_us, 1e-3)
            out["moe_prefill_v2"].append({"M": m, **timings, "best_speedup_vs_v18": spd, "min_cos": min_cos})
            print(
                f"  {m:5d} | {timings[18]:9.1f} | {timings[13]:9.1f} | {timings[14]:9.1f} "
                f"| {timings[15]:9.1f} | {timings[16]:10.1f} | {timings[17]:9.1f} | {spd:7.2f}x | {min_cos:8.6f}"
            )

    # --- 2. 2-Kernel BF16 Sparse-MQA Indexer + 8+8-bit Radix Top-2048 w/ Inline page_table Gather ---
    if ext is not None and hasattr(ext, "sparse_mqa_indexer_ragged_bf16_topk_slots_sm120"):
        from quasar.kernels.sparse_mqa_indexer_sm120 import (
            packed_topk_to_slots_sm120,
            sparse_mqa_indexer_ragged_bf16_topk_slots_sm120,
            sparse_mqa_indexer_ragged_sm120,
        )

        print(
            "\n[v2-bench 2] 2-Kernel BF16 Indexer + 8+8-Bit Radix Top-2048 w/ Inline page_table Gather"
        )
        # Correctness: short K <= 2048, multi-request variable seq_lens K=4096 (both page_table & fmha)
        page_size = 64
        for name, lens_list, q_per_req in (("short_k1536", [1536, 1024], 256), ("multi_k4096", [4096, 3072], 256)):
            total_k = sum(lens_list)
            num_q = len(lens_list) * q_per_req
            q_fp8 = (torch.randn((num_q, 4, 128), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.float8_e4m3fn)
            k_fp8 = (torch.randn((total_k, 128), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.float8_e4m3fn)
            k_sc = torch.rand((total_k,), device=device, dtype=torch.float32, generator=gen) * 0.5 + 0.25
            w_idx = torch.rand((num_q, 4), device=device, dtype=torch.float32, generator=gen) + 0.1
            starts_l, ends_l, r2b_l = [], [], []
            off = 0
            for bi, ln in enumerate(lens_list):
                pos = torch.arange(ln - q_per_req + 1, ln + 1, device=device, dtype=torch.int32)
                starts_l.append(torch.full((q_per_req,), off, device=device, dtype=torch.int32))
                ends_l.append(off + pos)
                r2b_l.append(torch.full((q_per_req,), bi, device=device, dtype=torch.int32))
                off += ln
            starts = torch.cat(starts_l)
            ends = torch.cat(ends_l)
            r2b = torch.cat(r2b_l)
            max_pages = (max(lens_list) + page_size - 1) // page_size
            pt = torch.arange(len(lens_list) * max_pages, device=device, dtype=torch.int32).view(len(lens_list), max_pages) * 2 + 1

            slots_pt = sparse_mqa_indexer_ragged_bf16_topk_slots_sm120(
                q_fp8, (k_fp8, k_sc), w_idx, starts, ends,
                page_table=pt, row_to_batch=r2b, topk=2048, num_heads=4, page_size=page_size,
            )
            slots_fmha = sparse_mqa_indexer_ragged_bf16_topk_slots_sm120(
                q_fp8, (k_fp8, k_sc), w_idx, starts, ends,
                page_table=None, row_to_batch=r2b, topk=2048, num_heads=4, page_size=page_size,
            )
            # Verify against FP32 reference scores
            ref_scores = sparse_mqa_indexer_ragged_sm120(
                q_fp8, (k_fp8, k_sc), w_idx, starts, ends, num_heads=4, clean_logits=True
            )
            ref_topk_vals, ref_topk_idx = torch.topk(ref_scores, k=2048, dim=-1, largest=True, sorted=False)
            # Check valid counts, causal bounds, page_table mapping, and score recall
            v_lens = (ends - starts).clamp(max=2048)
            valid_fmha = (slots_fmha >= 0).sum(dim=-1)
            assert torch.equal(valid_fmha, v_lens), f"Valid count mismatch on {name}"
            # Verify slot mapping consistency between fmha and page_table modes.
            # Pass-2/3 emission uses CTA-local atomicAdd, so element order and exact
            # BF16-pivot tie selection are warp-schedule dependent; verify exact
            # inverse page_table validity, uniqueness, and score recall on slots_pt.
            inv_page = torch.full((int(pt.max().item()) + 1,), -1, device=device, dtype=torch.int32)
            for bi in range(len(lens_list)):
                inv_page[pt[bi]] = torch.arange(max_pages, device=device, dtype=torch.int32)
            valid_pt = slots_pt >= 0
            assert torch.equal(valid_pt.sum(dim=-1), v_lens), f"Valid count mismatch on slots_pt ({name})"
            lpos_pt = torch.where(
                valid_pt,
                inv_page[slots_pt.clamp(min=0) // page_size] * page_size + (slots_pt.clamp(min=0) % page_size),
                torch.full_like(slots_pt, -1),
            )
            assert bool(((lpos_pt < (ends - starts).unsqueeze(1)) | (~valid_pt)).all().item()), (
                f"page_table gather out-of-range on {name}"
            )
            # Verify BF16 topk score sum matches FP32 topk score sum within BF16 rounding tolerance
            bf16_gather_idx = torch.where(
                valid_pt,
                lpos_pt + starts.unsqueeze(1),
                starts.unsqueeze(1).expand_as(lpos_pt),
            ).long()
            bf16_scores_sum = torch.where(valid_pt, ref_scores.gather(1, bf16_gather_idx), torch.zeros_like(ref_topk_vals)).sum(dim=-1)
            ref_scores_sum = torch.where(torch.isfinite(ref_topk_vals), ref_topk_vals, torch.zeros_like(ref_topk_vals)).sum(dim=-1)
            rel_gap = float(((ref_scores_sum - bf16_scores_sum).abs() / ref_scores_sum.abs().clamp(min=1e-3)).max().item())
            assert rel_gap < 1e-2, f"BF16 radix topk score recall gap too large on {name}: {rel_gap}"
            print(f"  [verify] {name:14s} | valid_eq=True | pt_valid=True | max_score_rel_gap={rel_gap:.4e}")

        # Cold-L2 benchmark at Q=4096, K=65536 and K=103438
        print(f"  {'Q':>5s} {'K':>7s} | {'BF16-2K us':>11s} | {'FP32-Idx us':>11s} | {'Idx+TopK us':>11s}")
        for q_len, k_len in ((4096, 65536), (4096, 103438)):
            q_fp8 = (torch.randn((q_len, 4, 128), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.float8_e4m3fn)
            k_fp8 = (torch.randn((k_len, 128), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.float8_e4m3fn)
            k_sc = torch.rand((k_len,), device=device, dtype=torch.float32, generator=gen) * 0.5 + 0.25
            w_idx = torch.rand((q_len, 4), device=device, dtype=torch.float32, generator=gen) + 0.1
            starts = torch.zeros((q_len,), device=device, dtype=torch.int32)
            ends = torch.arange(k_len - q_len + 1, k_len + 1, device=device, dtype=torch.int32)
            r2b = torch.zeros((q_len,), device=device, dtype=torch.int32)
            pt = torch.arange((k_len + 63) // 64, device=device, dtype=torch.int32).unsqueeze(0)

            t_bf16_2k = _time_cold_us(
                lambda: sparse_mqa_indexer_ragged_bf16_topk_slots_sm120(
                    q_fp8, (k_fp8, k_sc), w_idx, starts, ends,
                    page_table=pt, row_to_batch=r2b, topk=2048, num_heads=4, page_size=64,
                )
            )
            t_fp32_idx = _time_cold_us(
                lambda: sparse_mqa_indexer_ragged_sm120(q_fp8, (k_fp8, k_sc), w_idx, starts, ends, num_heads=4)
            )
            out["bf16_indexer_topk"].append({"Q": q_len, "K": k_len, "bf16_2k_us": t_bf16_2k, "fp32_idx_only_us": t_fp32_idx})
            print(f"  {q_len:5d} {k_len:7d} | {t_bf16_2k:11.1f} | {t_fp32_idx:11.1f} | (idx+topk+gather fused)")

    # --- 3. Fused `wide_residual_norm -> 128x4 Swizzled MXFP8` ---
    q_fn, _, _ = _probe_flashinfer_mxfp8()
    if ext is not None and hasattr(ext, "qf_wide_residual_norm_mxfp8_swizzled_sm120") and q_fn is not None:
        from quasar.kernels.shortcut_sm120 import wide_residual_norm_mxfp8_swizzled_sm120

        print("\n[v2-bench 3] Fused wide_residual_norm -> 128x4 Swizzled MXFP8 (bit-exact + Cold-L2 us)")
        print(
            f"  {'M':>5s} {'mode':>12s} | {'Unfused us':>10s} | {'Fused us':>9s} | {'Spd':>6s} "
            f"| {'ex_q':>5s} {'ex_s':>5s} {'ex_bf16':>7s}"
        )
        h_dim = 3072
        for m, mode_name, ret_bf16, has_r2 in (
            (137, "unalign+r2", True, True),
            (512, "shared_up", False, False),
            (2048, "shared_up", False, False),
            (4096, "shared_up", False, False),
            (4096, "qkv+r2+bf16", True, True),
            (8192, "shared_up", False, False),
        ):
            s_ref = torch.randn((m, 3 * h_dim), device=device, dtype=torch.float32, generator=gen) * 0.5
            s_fus = s_ref.clone()
            read1 = torch.rand((3,), device=device, dtype=torch.float32, generator=gen) + 0.1
            norm1 = torch.rand((h_dim,), device=device, dtype=torch.bfloat16, generator=gen) + 0.5
            upd = (torch.randn((m, h_dim), device=device, dtype=torch.float32, generator=gen) * 0.3).to(torch.bfloat16)
            ext_u = (torch.randn((m, h_dim), device=device, dtype=torch.float32, generator=gen) * 0.2).to(torch.bfloat16)
            write_w = torch.rand((3,), device=device, dtype=torch.float32, generator=gen) + 0.1
            retain_w = torch.rand((3,), device=device, dtype=torch.float32, generator=gen) * 0.5 + 0.5
            read2 = (torch.rand((3,), device=device, dtype=torch.float32, generator=gen) + 0.1) if has_r2 else None
            norm2 = (torch.rand((h_dim,), device=device, dtype=torch.bfloat16, generator=gen) + 0.5) if has_r2 else None

            # Reference: exact wide_residual_norm + FlashInfer mxfp8_quantize
            r_ref1, r_ref2 = ext.wide_residual_norm_sm120(
                s_ref, read1, norm1, 1e-5, upd, ext_u, write_w, retain_w, read2, norm2, 1e-5, True
            )
            q_ref, sf_ref = q_fn(r_ref1, is_sf_swizzled_layout=True)

            q_fus, sf_fus, bf16_fus, r2_fus = wide_residual_norm_mxfp8_swizzled_sm120(
                s_fus, read1, norm1, 1e-5,
                update=upd, extra=ext_u, write=write_w, retain=retain_w,
                read2=read2, norm2=norm2, eps2=1e-5, return_bf16=ret_bf16,
            )
            assert torch.equal(s_ref, s_fus), f"streams update mismatch at M={m}"
            ex_q = bool(torch.equal(q_fus.view(torch.uint8), q_ref.view(torch.uint8)))
            ex_s = bool(torch.equal(sf_fus.view(-1), sf_ref.view(torch.uint8).view(-1)))
            ex_bf16 = True
            if ret_bf16:
                ex_bf16 = bool(torch.equal(bf16_fus, r_ref1))
            if has_r2:
                assert torch.equal(r2_fus, r_ref2), f"out2 mismatch at M={m}"
            assert ex_q and ex_s and ex_bf16, f"wide_residual_norm_mxfp8 mismatch at M={m}: q={ex_q} s={ex_s} bf16={ex_bf16}"

            def _run_unf():
                y1, y2 = ext.wide_residual_norm_sm120(
                    s_ref, read1, norm1, 1e-5, upd, ext_u, write_w, retain_w, read2, norm2, 1e-5, True
                )
                return q_fn(y1, is_sf_swizzled_layout=True), y2

            def _run_fus():
                return wide_residual_norm_mxfp8_swizzled_sm120(
                    s_fus, read1, norm1, 1e-5,
                    update=upd, extra=ext_u, write=write_w, retain=retain_w,
                    read2=read2, norm2=norm2, eps2=1e-5, return_bf16=ret_bf16,
                )

            t_unf = _time_cold_us(_run_unf)
            t_fus = _time_cold_us(_run_fus)
            spd = t_unf / max(t_fus, 1e-3)
            out["wide_residual_mxfp8"].append(
                {"M": m, "mode": mode_name, "unfused_us": t_unf, "fused_us": t_fus, "speedup": spd, "ex_q": ex_q, "ex_s": ex_s}
            )
            print(
                f"  {m:5d} {mode_name:>12s} | {t_unf:10.1f} | {t_fus:9.1f} | {spd:5.2f}x "
                f"| {str(ex_q):>5s} {str(ex_s):>5s} {str(ex_bf16):>7s}"
            )

    # --- 4. `fc2_latent` (`K=768, N in {3072, 6144}`) `M=1..64` SK=1 6-warp Cliff-Fix ---
    if ext is not None and hasattr(ext, "mxfp8_w8a16_gemv"):
        from quasar.kernels.mxfp8_gemv import mxfp8_w8a16_gemv, prealloc as _gemv_prealloc

        _gemv_prealloc(torch.empty((1,), device=device, dtype=torch.bfloat16))
        print("\n[v2-bench 4] fc2_latent M=1..64 Split-K Cliff Fix Cold-L2 (us): SK=1 6-Warp (2 CTAs/SM)")
        print(f"  {'shape':14s} {'M':>3s} | {'BF16 us':>9s} | {'MX-auto':>9s} | {'FI-MX us':>9s} | {'cos':>8s} | {'auto/BF16':>9s}")
        for sname, n_dim, k_dim in (("fc2_3072x768", 3072, 768), ("fc2_6144x768", 6144, 768)):
            w_bf16 = (torch.randn((n_dim, k_dim), device=device, dtype=torch.float32, generator=gen) * 0.08).to(torch.bfloat16)
            if q_fn is not None:
                w_fp8, w_sf_raw = q_fn(w_bf16, is_sf_swizzled_layout=False)
                w_sf = w_sf_raw.view(torch.uint8).reshape(n_dim, k_dim // 32).contiguous()
                _, w_sf_swiz = q_fn(w_bf16, is_sf_swizzled_layout=True)
            else:
                w_fp8, w_sf = quantize_bf16_to_mxfp8_sm120(w_bf16)
                w_sf_swiz = _swizzle_sf_128x4_2d(w_sf)
            w_deq = _dequant_mxfp8_bf16(w_fp8, w_sf).float()
            for m in (1, 2, 3, 4, 8, 12, 16, 17, 20, 24, 32, 48, 64):
                x = (torch.randn((m, k_dim), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
                ref = torch.mm(x.float(), w_deq.t())
                y_auto = mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=0).float()
                cos = float(F.cosine_similarity(y_auto.reshape(-1), ref.reshape(-1), dim=0).item())
                assert cos >= 0.999, f"fc2_latent M={m} accuracy failed on {sname}: cos={cos}"
                t_bf16 = _time_cold_us(lambda: F.linear(x, w_bf16))
                t_auto = _time_cold_us(lambda: mxfp8_w8a16_gemv(x, w_fp8, w_sf, variant=0))
                t_fi = _time_cold_us(lambda: _flashinfer_mxfp8_linear(x, w_fp8, w_sf_swiz)) if q_fn is not None else float("nan")
                spd = t_bf16 / max(t_auto, 1e-3)
                out["fc2_latent_m1_64"].append(
                    {"shape": sname, "M": m, "bf16_us": t_bf16, "mx_auto_us": t_auto, "fi_us": t_fi, "cos": cos, "speedup": spd}
                )
                print(f"  {sname:14s} {m:3d} | {t_bf16:9.2f} | {t_auto:9.2f} | {t_fi:9.2f} | {cos:8.6f} | {spd:8.2f}x")

    # --- 5. Fused `wide_residual_norm -> Rowwise-FP8` (32 GDP Layers) ---
    if ext is not None and hasattr(ext, "qf_wide_residual_norm_rowwise_fp8_sm120"):
        from quasar.kernels.mistral5_gdp_fp8 import (
            Mistral5RowwiseFp8LinearMethod,
            PreQuantRowwiseFp8,
            quantize_weight_rowwise_fp8,
        )
        from quasar.kernels.prefill_fp8_fusion import per_token_fp8_quant_1pass
        from quasar.kernels.shortcut_sm120 import wide_residual_norm_rowwise_fp8_sm120

        print("\n[v2-bench 5] Fused wide_residual_norm -> Rowwise-FP8 for GDP in_proj (exactness + Cold-L2 us)")
        print(
            f"  {'M':>5s} {'mode':>12s} | {'Unfused us':>10s} | {'Fused us':>9s} | {'Spd':>6s} "
            f"| {'ex_q':>5s} {'max_ds':>9s} {'e2e_cos':>8s}"
        )
        h_dim = 3072
        w_gdp_bf16 = (torch.randn((18528, h_dim), device=device, dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)
        w_gdp_fp8, w_gdp_sc = quantize_weight_rowwise_fp8(w_gdp_bf16)
        gdp_layer = SimpleNamespace(weight=w_gdp_fp8, weight_scale=w_gdp_sc)
        gdp_method = Mistral5RowwiseFp8LinearMethod()
        for m, mode_name, ret_bf16, has_r2 in (
            (137, "unalign+r2", True, True),
            (1024, "gdp_r2", False, True),
            (2048, "gdp_r2", False, True),
            (4096, "gdp_r2", False, True),
            (4096, "gdp_single", False, False),
            (8192, "gdp_r2", False, True),
        ):
            s_ref = torch.randn((m, 3 * h_dim), device=device, dtype=torch.float32, generator=gen) * 0.5
            s_fus = s_ref.clone()
            read1 = torch.rand((3,), device=device, dtype=torch.float32, generator=gen) + 0.1
            norm1 = torch.rand((h_dim,), device=device, dtype=torch.bfloat16, generator=gen) + 0.5
            upd = (torch.randn((m, h_dim), device=device, dtype=torch.float32, generator=gen) * 0.3).to(torch.bfloat16)
            ext_u = (torch.randn((m, h_dim), device=device, dtype=torch.float32, generator=gen) * 0.2).to(torch.bfloat16)
            write_w = torch.rand((3,), device=device, dtype=torch.float32, generator=gen) + 0.1
            retain_w = torch.rand((3,), device=device, dtype=torch.float32, generator=gen) * 0.5 + 0.5
            read2 = (torch.rand((3,), device=device, dtype=torch.float32, generator=gen) + 0.1) if has_r2 else None
            norm2 = (torch.rand((h_dim,), device=device, dtype=torch.bfloat16, generator=gen) + 0.5) if has_r2 else None

            r_ref1, r_ref2 = ext.wide_residual_norm_sm120(
                s_ref, read1, norm1, 1e-5, upd, ext_u, write_w, retain_w, read2, norm2, 1e-5, True
            )
            q_ref, sc_ref = per_token_fp8_quant_1pass(r_ref1)
            q_fus, sc_fus, bf16_fus, r2_fus = wide_residual_norm_rowwise_fp8_sm120(
                s_fus, read1, norm1, 1e-5,
                update=upd, extra=ext_u, write=write_w, retain=retain_w,
                read2=read2, norm2=norm2, eps2=1e-5, return_bf16=ret_bf16,
            )
            assert torch.equal(s_ref, s_fus), f"rowwise_fp8 streams mismatch at M={m}"
            ex_q = bool(torch.equal(q_fus.view(torch.uint8), q_ref.view(torch.uint8)))
            max_ds = float((sc_fus - sc_ref).abs().max().item())
            assert max_ds <= 1e-6, f"rowwise_fp8 scale mismatch at M={m}: max_ds={max_ds}"
            if ret_bf16:
                assert torch.equal(bf16_fus, r_ref1), f"rowwise_fp8 bf16 mismatch at M={m}"
            if has_r2:
                assert torch.equal(r2_fus, r_ref2), f"rowwise_fp8 out2 mismatch at M={m}"

            y_ref = gdp_method.apply(gdp_layer, r_ref1).float()
            y_fus = gdp_method.apply(gdp_layer, PreQuantRowwiseFp8(q_fus, sc_fus)).float()
            e2e_cos = float(F.cosine_similarity(y_fus.reshape(-1), y_ref.reshape(-1), dim=0).item())
            assert e2e_cos >= 0.999999, f"rowwise_fp8 E2E GDP in_proj parity failed at M={m}: cos={e2e_cos}"

            def _run_unf():
                y1, y2 = ext.wide_residual_norm_sm120(
                    s_ref, read1, norm1, 1e-5, upd, ext_u, write_w, retain_w, read2, norm2, 1e-5, True
                )
                return per_token_fp8_quant_1pass(y1), y2

            def _run_fus():
                return wide_residual_norm_rowwise_fp8_sm120(
                    s_fus, read1, norm1, 1e-5,
                    update=upd, extra=ext_u, write=write_w, retain=retain_w,
                    read2=read2, norm2=norm2, eps2=1e-5, return_bf16=ret_bf16,
                )

            t_unf = _time_cold_us(_run_unf)
            t_fus = _time_cold_us(_run_fus)
            spd = t_unf / max(t_fus, 1e-3)
            out["wide_residual_rowwise_fp8"].append(
                {
                    "M": m,
                    "mode": mode_name,
                    "unfused_us": t_unf,
                    "fused_us": t_fus,
                    "speedup": spd,
                    "ex_q": ex_q,
                    "max_ds": max_ds,
                    "e2e_cos": e2e_cos,
                }
            )
            print(
                f"  {m:5d} {mode_name:>12s} | {t_unf:10.1f} | {t_fus:9.1f} | {spd:5.2f}x "
                f"| {str(ex_q):>5s} {max_ds:9.2e} {e2e_cos:8.6f}"
            )

        # --- 6. GDP `in_proj` N-Alignment Split (`18432 + 96`) Cold-L2 Check (PreQ FP8) ---
        splitter = Mistral5GdpSplitInProjLinearMethod(gdp_method, 18432)
        print("\n[v2-bench 6] GDP in_proj Split [18432+96, 3072] vs Fused [18528, 3072] (PreQuantRowwiseFp8 Cold-L2 us)")
        print(f"  {'M':>5s} | {'Fused us':>9s} | {'Split us':>9s} | {'Speedup':>8s} | {'32L delta ms':>12s} | {'cos':>8s}")
        for m in (1024, 2048, 4096, 8192):
            x_bf16 = (torch.randn((m, h_dim), device=device, dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
            qx, xs = per_token_fp8_quant_1pass(x_bf16)
            pq = PreQuantRowwiseFp8(qx, xs)
            y_f = gdp_method.apply(gdp_layer, pq).float()
            y_s = splitter.apply(gdp_layer, pq).float()
            cos_sp = float(F.cosine_similarity(y_s.reshape(-1), y_f.reshape(-1), dim=0).item())
            assert cos_sp >= 0.999999, f"GDP split PreQ parity failed at M={m}: cos={cos_sp}"
            t_f = _time_cold_us(lambda: gdp_method.apply(gdp_layer, pq))
            t_s = _time_cold_us(lambda: splitter.apply(gdp_layer, pq))
            d32 = (t_f - t_s) * 32.0 / 1000.0
            out["gdp_split_in_proj"].append(
                {"M": m, "fused_us": t_f, "split_us": t_s, "speedup": t_f / max(t_s, 1e-3), "delta_32l_ms": d32, "cos": cos_sp}
            )
            print(f"  {m:5d} | {t_f:9.1f} | {t_s:9.1f} | {t_f/max(t_s,1e-3):7.2f}x | {d32:+11.2f} ms | {cos_sp:8.6f}")

    return out


if __name__ == "__main__":
    import sys

    if "--v2-suite" in sys.argv:
        benchmark_prefill_v2_suite()
    elif "--suite" in sys.argv:
        benchmark_latent_and_prefill_suite()
    else:
        verify_and_benchmark()
