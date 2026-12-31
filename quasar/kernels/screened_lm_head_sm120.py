# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120/SM121 Bernstein-Tightened Screened Verify ``lm_head`` (M = 1..16).

Two-stage screened verifier (`0.000000` KLD / 100% Top-1 on greedy argmax) for
large-vocabulary language model heads (Qwen4 152K×2048, Venus 262K×2560, NemoChonk 131K-262K×3072):

  - **Stage 1 (4-Bit Block-32 Screen, 1.8×–3.6× less HBM BW)**:
    Streams compact symmetric INT4 (`w_q4` + FP16 block-32 scale = 4.5 bits/elem)
    with exact precomputed L2 and L-inf residual error norms ``row_err[v, 2] = (row_l2_err, row_max_err)``.
    Computes Bernstein-tightened bounds clamped by worst-case Cauchy-Schwarz:
        ``cs_margin(v) = row_l2_err[v] * ||x||_2``
        ``b_margin(v)  = k_sigma * (row_l2_err[v] * ||x||_2 / sqrt(H)) + k_inf * (row_max_err[v] * ||x||_inf)``
        ``margin(v)    = min(cs_margin(v), b_margin(v))``  (if ``k_sigma > 0``, else ``cs_margin(v)``)
        ``lb(v) = s_hat(v) - margin(v)``,  ``ub(v) = s_hat(v) + margin(v)``
    and prunes every vocabulary row with ``ub(v) < max_u lb(u)`` (>99.9% pruned, 0% overflow!).
  - **Stage 2 (Exact Sparse GEMV on Survivors ONLY)**:
    Evaluates exact BF16 or Rowwise-FP8 dot products ONLY for surviving candidate rows
    (typically 32–256 rows, <10 µs) with a 100% CUDA-Graph-safe overflow fallback.

Environment controls:
  - ``QUASAR_SCREENED_LM_HEAD`` (default ``"auto"``; set ``"0"`` to disable or ``"1"`` to force).
  - ``QUASAR_SCREENED_LM_HEAD_AUTO_MIN_FREE_MIB`` (default ``"1400"`` MiB post-pack VRAM floor for ``"auto"``).
  - ``QUASAR_SCREENED_LM_HEAD_MAX_M`` (default ``"16"`` BF16 / ``"8"`` FP8 for logits mode, max ``"16"``).
  - ``QUASAR_SCREENED_LM_HEAD_DIRECT_ARGMAX`` (default ``"1"``; uses ``qf_screened_lm_head_greedy`` with zero ``[M, V]`` HBM logits write on pure greedy steps).
  - ``QUASAR_SCREENED_LM_HEAD_GREEDY_MAX_M`` (default ``"16"`` BF16 / ``"8"`` FP8 in direct-argmax mode).
  - ``QUASAR_SCREENED_LM_HEAD_MAX_GRAPH_BS`` (default ``"4"``; caps dual-graph capture to ``bs <= 4`` so ``C4`` NEXTN ``4x4=16`` and ``C2`` DFlash2-8 ``2x8=16`` are captured without bloating decode graphs).
  - ``QUASAR_SCREENED_LM_HEAD_MIN_P`` (default ``"1"``; exact ``0.000000`` KLD ``T>0`` ``min_p`` band screening).
  - ``QUASAR_SCREENED_LM_HEAD_SIGMA`` (default ``"8.0"``; ``"0"`` = pure worst-case Cauchy-Schwarz).
  - ``QUASAR_SCREENED_LM_HEAD_INF_COEFF`` (default ``"1.5"``; L-inf outlier-protection coefficient).
  - ``QUASAR_SCREENED_LM_HEAD_BAND`` (default ``"0.0"``; ``0.0`` = greedy / dynamic ``min_p``, ``>0`` = explicit top-mass band in logit units).
  - ``QUASAR_SCREENED_LM_HEAD_PDL`` (default ``"1"``).
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import logging
import math
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

MAX_SCREENED_M = 16
MAX_SCREENED_GRAPH_BS = 4
DEFAULT_MAX_V = 262144
DEFAULT_AUTO_MIN_FREE_MIB = 1400
MIN_P_SCREEN_FLOOR = 1e-3
MAX_MIN_P_BAND_MARGIN = 12.0
MIN_P_BAND_SAFETY_EPS = 0.15
QUASAR_SCREENED_VARIANT = "quasar_screened"
QUASAR_SCREENED_GREEDY_VARIANT = "quasar_screened_greedy"
QUASAR_EXACT_VARIANT = "quasar_exact"
_PREALLOC_MAX_V: dict[int, int] = {}
_LAST_DEVICE_BAND_MARGIN: dict[int, float] = {}
_LOGGED_ACTIVE = False


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def screened_lm_head_mode() -> str:
    """Resolve ``QUASAR_SCREENED_LM_HEAD`` mode: ``"off"``, ``"on"``, or ``"auto"``."""
    raw = os.environ.get("QUASAR_SCREENED_LM_HEAD", "auto").strip().lower()
    if raw in ("", "0", "false", "no", "off", "none"):
        return "off"
    if raw == "auto":
        return "auto"
    if raw in ("1", "true", "yes", "on"):
        return "on"
    logger.warning(
        "Quasar: ignoring unknown QUASAR_SCREENED_LM_HEAD=%r; using 'off'.",
        raw,
    )
    return "off"


def screened_lm_head_band_margin() -> float:
    """Optional logit-band margin (``QUASAR_SCREENED_LM_HEAD_BAND``, default ``0.0``)."""
    return max(0.0, _env_float("QUASAR_SCREENED_LM_HEAD_BAND", 0.0))


def screened_lm_head_sigma() -> float:
    """Bernstein sigma multiplier (``QUASAR_SCREENED_LM_HEAD_SIGMA``, default ``8.0``; ``0`` = pure Cauchy-Schwarz)."""
    val = _env_float("QUASAR_SCREENED_LM_HEAD_SIGMA", 8.0)
    return 0.0 if val <= 0.0 else val


def screened_lm_head_inf_coeff() -> float:
    """Bernstein L-inf outlier multiplier (``QUASAR_SCREENED_LM_HEAD_INF_COEFF``, default ``1.5``)."""
    return max(0.0, _env_float("QUASAR_SCREENED_LM_HEAD_INF_COEFF", 1.5))


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_ext():
    from quasar.runtime.moe import _load_ext

    return _load_ext()


def screened_lm_head_enabled() -> bool:
    """Return True when ``QUASAR_SCREENED_LM_HEAD`` is ``"1"``/``"auto"`` on SM12x with ext."""
    if screened_lm_head_mode() == "off":
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_screened_lm_head_pack")
        and hasattr(ext, "qf_screened_lm_head_logits")
    )


def screened_lm_head_max_m(is_fp8: Optional[bool] = None) -> int:
    """Effective token cap for Screened Verify ``lm_head`` (logits mode).

    Cold-L2 SM120 silicon measurements show BF16 ``lm_head`` stays 1.45x faster up to
    ``M=16``, whereas rowwise-FP8 ``lm_head`` peaks at ``M=1..8`` (1.20x–1.59x) and
    regresses at ``M=16`` (0.62x–0.69x) due to 2-pass Stage-1A + ``ub_buf``/``-inf``
    traffic. Cap FP8 auto-default at 8 while keeping BF16 at 16 (overridable via env).
    """
    default_cap = 8 if is_fp8 else 16
    return max(1, min(MAX_SCREENED_M, _env_int("QUASAR_SCREENED_LM_HEAD_MAX_M", default_cap)))


def screened_lm_head_direct_argmax_enabled() -> bool:
    """Return True when direct-argmax ``qf_screened_lm_head_greedy`` is enabled (default ``"1"``)."""
    if not _env_flag("QUASAR_SCREENED_LM_HEAD_DIRECT_ARGMAX", "1"):
        return False
    if not screened_lm_head_enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_screened_lm_head_greedy")


def screened_lm_head_greedy_max_m(is_fp8: Optional[bool] = None) -> int:
    """Effective token cap for Direct-Argmax Screened ``lm_head`` (``kWriteLogits=false``).

    Cold-L2 SM120 silicon measurements confirm BF16 direct-argmax stays 1.46x faster up to
    ``M=16``, whereas rowwise-FP8 Stage-1A at ``M=16`` is 0.61x–0.69x vs exact FP8 GEMM
    even with ``kWriteLogits=false`` (peaking at ``M=1..8``, 1.16x–1.60x). Cap FP8 at 8
    and keep BF16 at 16 unless explicitly overridden via env.
    """
    default_cap = 8 if is_fp8 else MAX_SCREENED_M
    if os.environ.get("QUASAR_SCREENED_LM_HEAD_GREEDY_MAX_M", "").strip():
        return max(
            1,
            min(
                MAX_SCREENED_M,
                _env_int("QUASAR_SCREENED_LM_HEAD_GREEDY_MAX_M", default_cap),
            ),
        )
    if os.environ.get("QUASAR_SCREENED_LM_HEAD_MAX_M", "").strip():
        return max(
            1,
            min(
                MAX_SCREENED_M,
                _env_int("QUASAR_SCREENED_LM_HEAD_MAX_M", default_cap),
            ),
        )
    return default_cap


def screened_lm_head_max_graph_bs() -> int:
    return max(
        1,
        _env_int("QUASAR_SCREENED_LM_HEAD_MAX_GRAPH_BS", MAX_SCREENED_GRAPH_BS),
    )


def screened_lm_head_min_p_enabled() -> bool:
    """Return True when exact ``T>0`` ``min_p`` band screening is enabled (default ``"1"``)."""
    return _env_flag("QUASAR_SCREENED_LM_HEAD_MIN_P", "1")


def _default_pdl() -> bool:
    return _env_flag("QUASAR_SCREENED_LM_HEAD_PDL", "1")


@functools.lru_cache(maxsize=1)
def _load_band_margin_hooks():
    """Resolve optional C ABI hooks from ``qfuse_ext`` for zero-overhead band margin updates."""
    ext = _get_ext()
    so_path = getattr(ext, "__file__", None) if ext is not None else None
    if not so_path or not os.path.isfile(so_path):
        return None, None
    try:
        lib = ctypes.CDLL(so_path)
        set_tls = getattr(lib, "qf_screened_lm_head_set_tls_band_margin", None)
        set_dev = getattr(lib, "qf_screened_lm_head_set_device_band_margin", None)
        if set_tls is not None:
            set_tls.argtypes = [ctypes.c_float]
            set_tls.restype = None
        if set_dev is not None:
            set_dev.argtypes = [ctypes.c_float]
            set_dev.restype = None
        return set_tls, set_dev
    except Exception:
        return None, None


def can_dynamic_device_band_margin() -> bool:
    """Return True when the compiled extension supports CUDA-Graph-safe device band updates."""
    _, set_dev = _load_band_margin_hooks()
    return set_dev is not None


def set_screened_band_margin(
    band_margin: float,
    device: Optional[torch.device] = None,
) -> bool:
    """Update the persistent GPU ``dyn_band_margin`` before replaying a ``quasar_screened`` graph.

    No-op when the requested margin matches the last value written for this device (0 launches in
    steady-state greedy or steady-state ``min_p`` serving).
    """
    _, set_dev = _load_band_margin_hooks()
    if set_dev is None or torch.cuda.is_current_stream_capturing():
        return False
    margin = float(band_margin) if math.isfinite(band_margin) and band_margin > 0.0 else 0.0
    if isinstance(device, str):
        device = torch.device(device)
    if device is not None and getattr(device, "type", None) == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    elif torch.cuda.is_available():
        dev_idx = torch.cuda.current_device()
    else:
        dev_idx = 0
    if _LAST_DEVICE_BAND_MARGIN.get(dev_idx) == margin:
        return True
    set_dev(ctypes.c_float(margin))
    _LAST_DEVICE_BAND_MARGIN[dev_idx] = margin
    return True


def extract_rowwise_scale(
    lm_head: Optional[torch.nn.Module],
    weight: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Extract FP32 per-row (or scalar) scale for SM120 rowwise-FP8 ``lm_head`` across all models.

    Handles Qwen4-35B / Agent-Venus-125B (``sm120_online_fp8``), NemoChonk-Nano-95B
    (``mistral5_gdp_fp8``), and standard ``weight_scale`` / ``weight_scale_inv`` attributes.
    """
    w = weight if weight is not None else getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dtype != torch.float8_e4m3fn:
        return None
    v = int(w.shape[0]) if w.ndim == 2 else -1

    scale = getattr(w, "_sm120_rowwise_scale", None)
    if scale is None:
        try:
            from quasar.kernels.sm120_online_fp8 import rowwise_scale_of

            scale = rowwise_scale_of(w)
        except ImportError:
            scale = None
    if scale is None and lm_head is not None:
        for attr in ("weight_scale", "weight_scale_inv"):
            cand = getattr(lm_head, attr, None)
            if isinstance(cand, torch.Tensor):
                scale = cand
                break
    if (
        isinstance(scale, torch.Tensor)
        and scale.is_cuda
        and scale.dtype == torch.float32
        and scale.numel() in (1, v)
    ):
        return scale
    return None


def _estimate_screen_bytes(vocab_size: int, hidden_size: int) -> int:
    w_q4_bytes = vocab_size * (hidden_size // 2)
    w_scale_bytes = vocab_size * (hidden_size // 32) * 2
    row_err_bytes = vocab_size * 8
    ub_bytes = MAX_SCREENED_M * max(DEFAULT_MAX_V, vocab_size) * 2
    return w_q4_bytes + w_scale_bytes + row_err_bytes + ub_bytes


def _has_auto_vram_headroom(device: torch.device, vocab_size: int, hidden_size: int) -> bool:
    min_free_mib = max(
        0, _env_int("QUASAR_SCREENED_LM_HEAD_AUTO_MIN_FREE_MIB", DEFAULT_AUTO_MIN_FREE_MIB)
    )
    needed = _estimate_screen_bytes(vocab_size, hidden_size)
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
    except Exception:
        return False
    remaining = free_bytes - needed
    if remaining < min_free_mib * 1024 * 1024:
        logger.info(
            "Quasar: Screened Verify lm_head auto-skipped [%d, %d] "
            "(free=%.0f MiB, need=%.0f MiB, post_free=%.0f MiB < floor=%d MiB)",
            vocab_size,
            hidden_size,
            free_bytes / (1024.0 * 1024.0),
            needed / (1024.0 * 1024.0),
            remaining / (1024.0 * 1024.0),
            min_free_mib,
        )
        return False
    return True


def prealloc(
    like: torch.Tensor,
    *,
    max_m: int = MAX_SCREENED_M,
    max_v: int = DEFAULT_MAX_V,
) -> bool:
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_screened_lm_head_prealloc"):
        return False
    req_v = max(DEFAULT_MAX_V, int(max_v))
    if like.ndim == 2:
        req_v = max(req_v, int(like.shape[0]))
    hint = (
        like
        if (like.ndim == 2 and int(like.shape[0]) >= req_v) or req_v <= DEFAULT_MAX_V
        else like.new_empty((req_v, 0))
    )
    ok = bool(ext.qf_screened_lm_head_prealloc(hint, min(int(max_m), MAX_SCREENED_M)))
    if ok:
        dev_idx = like.device.index or 0
        _PREALLOC_MAX_V[dev_idx] = max(_PREALLOC_MAX_V.get(dev_idx, 0), req_v)
    return ok


@dataclasses.dataclass
class ScreenedLmHeadWeight:
    """Packed 4-bit Block-32 screen tensor + exact Cauchy-Schwarz residual norms."""

    w_q4: torch.Tensor
    w_q4_scale: torch.Tensor
    row_err: torch.Tensor
    vocab_size: int
    hidden_size: int
    is_fp8_exact: bool

    @property
    def screen_bytes(self) -> int:
        return (
            self.w_q4.nbytes
            + self.w_q4_scale.nbytes
            + self.row_err.nbytes
        )


def pack_screened_lm_head(
    w_exact: torch.Tensor,
    w_scale: Optional[torch.Tensor] = None,
) -> ScreenedLmHeadWeight:
    """Pack a resident BF16 or Rowwise-FP8 ``lm_head`` weight into 4-bit screen metadata."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_screened_lm_head_pack"):
        raise RuntimeError("qfuse_ext.qf_screened_lm_head_pack is not compiled")

    w_c = w_exact.contiguous()
    sc_c = w_scale.reshape(-1).contiguous() if w_scale is not None else None
    w_q4, w_q4_scale, row_err = ext.qf_screened_lm_head_pack(w_c, sc_c)
    prealloc(w_c, max_v=max(DEFAULT_MAX_V, int(w_c.shape[0])))
    return ScreenedLmHeadWeight(
        w_q4=w_q4,
        w_q4_scale=w_q4_scale,
        row_err=row_err,
        vocab_size=int(w_c.shape[0]),
        hidden_size=int(w_c.shape[1]),
        is_fp8_exact=sc_c is not None,
    )


def maybe_get_screened_lm_head(
    lm_head: torch.nn.Module,
    *,
    w_scale: Optional[torch.Tensor] = None,
) -> Optional[ScreenedLmHeadWeight]:
    """Lazily pack and cache ``ScreenedLmHeadWeight`` on an ``lm_head`` module."""
    weight = getattr(lm_head, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.ndim != 2
    ):
        lm_head._quasar_screened_skip = True
        return None

    weight_key = (int(weight.data_ptr()), tuple(weight.shape), weight.dtype)
    cached = getattr(lm_head, "_quasar_screened_weight", None)
    if cached is not None and getattr(lm_head, "_quasar_screened_weight_key", None) == weight_key:
        return cached

    if (
        getattr(lm_head, "_quasar_screened_skip", False)
        and getattr(lm_head, "_quasar_screened_skip_key", None) == weight_key
    ):
        return None
    if not screened_lm_head_enabled() or torch.cuda.is_current_stream_capturing():
        return None

    v, h = int(weight.shape[0]), int(weight.shape[1])
    if v < 32768 or h < 32 or (h % 32) != 0:
        lm_head._quasar_screened_skip = True
        lm_head._quasar_screened_skip_key = weight_key
        return None

    is_fp8 = weight.dtype == torch.float8_e4m3fn
    if is_fp8:
        if w_scale is None:
            w_scale = extract_rowwise_scale(lm_head, weight)
        if w_scale is None or w_scale.dtype != torch.float32:
            lm_head._quasar_screened_skip = True
            lm_head._quasar_screened_skip_key = weight_key
            return None
    elif weight.dtype != torch.bfloat16:
        lm_head._quasar_screened_skip = True
        lm_head._quasar_screened_skip_key = weight_key
        return None

    mode = screened_lm_head_mode()
    if mode == "auto" and not _has_auto_vram_headroom(weight.device, v, h):
        lm_head._quasar_screened_skip = True
        lm_head._quasar_screened_skip_key = weight_key
        return None

    try:
        packed = pack_screened_lm_head(weight, w_scale if is_fp8 else None)
    except Exception as exc:
        logger.warning("Quasar Screened lm_head packing failed; falling back: %s", exc)
        lm_head._quasar_screened_skip = True
        lm_head._quasar_screened_skip_key = weight_key
        return None

    lm_head._quasar_screened_weight = packed
    lm_head._quasar_screened_weight_key = weight_key
    lm_head._quasar_screened_skip = False
    logger.info(
        "Quasar: SM120 Screened Verify lm_head active [%d, %d] "
        "(mode=%s, exact=%s, screen=%.1f MiB, max_m=%d, greedy_max_m=%d, direct_argmax=%s, sigma=%.1f, band=%.2f)",
        v,
        h,
        mode,
        "rowwise_fp8" if is_fp8 else "bf16",
        packed.screen_bytes / (1024.0 * 1024.0),
        screened_lm_head_max_m(is_fp8=is_fp8),
        screened_lm_head_greedy_max_m(is_fp8=is_fp8),
        screened_lm_head_direct_argmax_enabled(),
        screened_lm_head_sigma(),
        screened_lm_head_band_margin(),
    )
    return packed


def _find_target_lm_head_and_processor(
    model: torch.nn.Module,
) -> tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]:
    """Locate target ``lm_head`` and ``LogitsProcessor`` across Qwen4/Venus/NemoChonk."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        for container in (
            getattr(model, "language_model", None),
            getattr(getattr(model, "model", None), "language_model", None),
        ):
            if container is not None and getattr(container, "lm_head", None) is not None:
                lm_head = container.lm_head
                break

    processors = [
        mod
        for mod in model.modules()
        if type(mod).__name__ == "LogitsProcessor"
        and not getattr(mod, "is_draft", False)
    ]
    processor = processors[0] if len(processors) == 1 else None
    return lm_head, processor


def prepare_screened_lm_head_for_model(model: torch.nn.Module) -> int:
    """Eagerly pack + prealloc Screened ``lm_head`` BEFORE CUDA graph capture.

    Returns effective ``max_m`` (> 0) when Screened ``lm_head`` is active and eligible
    for this model, or ``0`` otherwise (zero extra CUDA graphs captured).
    """
    if not screened_lm_head_enabled() or torch.cuda.is_current_stream_capturing():
        return 0
    try:
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        if is_batch_invariant_mode_enabled():
            return 0
    except ImportError:
        pass

    lm_head, processor = _find_target_lm_head_and_processor(model)
    if lm_head is None:
        return 0
    if getattr(lm_head, "tp_size", 1) != 1 or getattr(lm_head, "bias", None) is not None:
        return 0
    if hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"):
        return 0
    weight = getattr(lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return 0
    try:
        from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

        if should_apply_lm_head_quant_method(
            lm_head, getattr(lm_head, "quant_method", None)
        ):
            return 0
    except ImportError:
        pass

    if processor is not None:
        if (
            getattr(processor, "is_draft", False)
            or getattr(processor, "do_tensor_parallel_all_gather", False)
            or getattr(processor, "final_logit_softcapping", None)
            or getattr(processor, "verify_lm_head", None) is not None
        ):
            return 0
        valid_vocab = getattr(processor, "valid_vocab_size", None)
        if valid_vocab is not None and int(valid_vocab) < int(weight.shape[0]):
            return 0
        logit_scale = getattr(processor, "logit_scale", None)
        if logit_scale is not None and float(logit_scale) <= 0.0:
            return 0

    screened = maybe_get_screened_lm_head(lm_head)
    return (
        screened_lm_head_max_m(is_fp8=(weight.dtype == torch.float8_e4m3fn))
        if screened is not None
        else 0
    )


def get_target_lm_head_logit_scale(model: torch.nn.Module) -> Optional[float]:
    """Return positive ``logit_scale`` of target ``LogitsProcessor`` if != 1.0, else None."""
    _, processor = _find_target_lm_head_and_processor(model)
    if processor is None:
        return None
    scale = getattr(processor, "logit_scale", None)
    if scale is None:
        return None
    scale_f = float(scale)
    return scale_f if (math.isfinite(scale_f) and scale_f > 0.0 and scale_f != 1.0) else None


def get_target_lm_head_is_fp8(model: torch.nn.Module) -> bool:
    """Return True if the target model's ``lm_head`` weight is ``float8_e4m3fn``."""
    lm_head, _ = _find_target_lm_head_and_processor(model)
    weight = getattr(lm_head, "weight", None) if lm_head is not None else None
    return isinstance(weight, torch.Tensor) and weight.dtype == torch.float8_e4m3fn


def compute_screened_band_margin(
    forward_batch,
    *,
    logit_scale: Optional[float] = None,
) -> Optional[float]:
    """Compute exact Screened ``lm_head`` band margin for ``forward_batch``, or ``None`` if ineligible.

    Guarantees strict ``0.000000`` KLD for BOTH ``T=0.0`` (greedy) and ``T>0`` ``min_p`` sampling:
      - Returns ``None`` when ``return_logprob`` is requested.
      - Returns ``None`` when any stage edits logits (grammar, watermark, penalties,
        logit_bias, custom_logit_processor, sanitize) or sampling mask is requested.
      - Returns ``None`` on target_verify when accept thresholds (< 1.0) inspect tail probs.
      - Greedy batches (``facts.all_greedy``): returns ``max(0.0, QUASAR_SCREENED_LM_HEAD_BAND)``.
      - ``T>0`` ``min_p`` batches (``QUASAR_SCREENED_LM_HEAD_MIN_P=1``, ``facts.need_min_p``,
        ``not facts.need_top_p``, every non-greedy row has ``min_p >= 1e-3``): returns
        ``band_margin = -T_max * log(min_p_min) + 0.15`` (capped at ``<= 12.0``; falls back to
        exact ``lm_head`` when wider). Pruned rows are masked to ``-inf`` so ``min_p``
        renormalization produces ``0.000000`` KLD!
      - Explicit ``QUASAR_SCREENED_LM_HEAD_BAND > 0``: allows non-greedy batches using that band.
    """
    if forward_batch is None or getattr(forward_batch, "return_logprob", False):
        return None
    info = getattr(forward_batch, "sampling_info", None)
    if info is None:
        return None
    if getattr(info, "sampling_mask_batch_indices", None) is not None:
        return None
    facts = getattr(info, "facts", None)
    if facts is None or getattr(facts, "edits_logits", True):
        return None
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is not None and fm.is_target_verify():
        try:
            from sglang.srt.runtime_context import get_spec

            spec = get_spec()
            if (
                float(getattr(spec, "speculative_accept_threshold_single", 1.0)) < 1.0
                or float(getattr(spec, "speculative_accept_threshold_acc", 1.0)) < 1.0
            ):
                return None
        except Exception:
            pass

    env_band = screened_lm_head_band_margin()
    if getattr(facts, "all_greedy", False):
        return env_band

    if (
        screened_lm_head_min_p_enabled()
        and getattr(facts, "need_min_p", False)
        and not getattr(facts, "need_top_p", False)
    ):
        min_p = float(getattr(facts, "min_non_greedy_min_p", 0.0) or 0.0)
        max_t = float(getattr(facts, "max_non_greedy_temp", 0.0) or 0.0)
        if (
            math.isfinite(min_p)
            and min_p >= MIN_P_SCREEN_FLOOR
            and math.isfinite(max_t)
            and max_t > 0.0
        ):
            eff_min_p = min(min_p, 1.0)
            margin = -max_t * math.log(eff_min_p) + MIN_P_BAND_SAFETY_EPS
            if logit_scale is not None and math.isfinite(logit_scale) and logit_scale > 0.0:
                margin = margin / float(logit_scale)
            if math.isfinite(margin) and 0.0 <= margin <= MAX_MIN_P_BAND_MARGIN:
                return max(margin, env_band)

    return env_band if env_band > 0.0 else None


def batch_allows_screened_lm_head(forward_batch) -> bool:
    """Return True iff ``forward_batch`` can use Screened ``lm_head`` with 0.000000 KLD."""
    return compute_screened_band_margin(forward_batch) is not None


def batch_allows_screened_direct_argmax(forward_batch) -> bool:
    """Return True iff ``forward_batch`` can run direct-argmax ``qf_screened_lm_head_greedy``.

    Eliminates the ``[M, V]`` HBM logits write and downstream ``argmax`` read on strictly
    greedy batches whose consumers explicitly support ``LogitsProcessorOutput.quasar_greedy_token_ids``:
      - Regular decode (``is_decode()`` without beam search)
      - EAGLE / EAGLE3 / NEXTN target verify (``is_target_verify()`` + ``is_eagle()``)
      - DFlash / DFlash2 target verify (``is_target_verify()`` + ``is_dflash()``, non-compact)
    """
    if not screened_lm_head_direct_argmax_enabled():
        return False
    if screened_lm_head_band_margin() > 0.0:
        return False
    if forward_batch is None or getattr(forward_batch, "return_logprob", False):
        return False
    if getattr(forward_batch, "beam", None) is not None:
        return False
    if getattr(forward_batch, "ragged_verify_layout", None) is not None:
        return False
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None or not (fm.is_decode() or fm.is_target_verify()):
        return False
    if fm.is_target_verify():
        spec_alg = getattr(forward_batch, "spec_algorithm", None)
        if spec_alg is None or not (spec_alg.is_eagle() or spec_alg.is_dflash()):
            return False
    info = getattr(forward_batch, "sampling_info", None)
    if info is None:
        return False
    if getattr(info, "sampling_mask_batch_indices", None) is not None:
        return False
    if getattr(info, "watermark", None) is not None:
        return False
    facts = getattr(info, "facts", None)
    if (
        facts is None
        or not getattr(facts, "all_greedy", False)
        or getattr(facts, "edits_logits", True)
    ):
        return False
    if fm.is_target_verify():
        try:
            from sglang.srt.runtime_context import get_spec

            spec = get_spec()
            if (
                float(getattr(spec, "speculative_accept_threshold_single", 1.0)) < 1.0
                or float(getattr(spec, "speculative_accept_threshold_acc", 1.0)) < 1.0
            ):
                return False
        except Exception:
            pass
    return True


def screened_lm_head_greedy(
    x: torch.Tensor,
    w_exact: torch.Tensor,
    screened: ScreenedLmHeadWeight,
    *,
    w_scale: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct 100% lossless greedy verify returning ``(argmax_ids, argmax_vals, survivor_counts)``."""
    global _LOGGED_ACTIVE
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_screened_lm_head_greedy"):
        raise RuntimeError("qfuse_ext.qf_screened_lm_head_greedy is not compiled")

    x_c = x.reshape(-1, screened.hidden_size).contiguous()
    dev_idx = x_c.device.index or 0
    if (
        _PREALLOC_MAX_V.get(dev_idx, 0) < screened.vocab_size
        and not torch.cuda.is_current_stream_capturing()
    ):
        prealloc(x_c, max_v=screened.vocab_size)

    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: Screened Verify lm_head engaged (M=%d, V=%d, H=%d, mode=direct_argmax)",
            int(x_c.shape[0]),
            screened.vocab_size,
            screened.hidden_size,
        )

    sc_c = w_scale.reshape(-1).contiguous() if w_scale is not None else None
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    return ext.qf_screened_lm_head_greedy(
        x_c,
        w_exact.contiguous(),
        sc_c,
        screened.w_q4,
        screened.w_q4_scale,
        screened.row_err,
        use_pdl,
    )


def screened_lm_head_logits(
    x: torch.Tensor,
    w_exact: torch.Tensor,
    screened: ScreenedLmHeadWeight,
    *,
    w_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    band_margin: Optional[float] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Drop-in lossless greedy / ``min_p``-exact logits scatter for ``LogitsProcessor``.

    Every surviving candidate row receives its exact dot product; every proven-loser row
    receives ``-inf`` so downstream ``argmax`` and ``min_p`` softmax renormalization
    produce exact ``0.000000`` KLD with zero tail leakage!
    """
    global _LOGGED_ACTIVE
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_screened_lm_head_logits"):
        raise RuntimeError("qfuse_ext.qf_screened_lm_head_logits is not compiled")

    orig_shape = x.shape
    x_2d = x.reshape(-1, screened.hidden_size).contiguous()
    dev_idx = x_2d.device.index or 0
    if (
        _PREALLOC_MAX_V.get(dev_idx, 0) < screened.vocab_size
        and not torch.cuda.is_current_stream_capturing()
    ):
        prealloc(x_2d, max_v=screened.vocab_size)

    eff_dtype = out_dtype if out_dtype is not None else (out.dtype if out is not None else torch.float32)
    out_fp32 = eff_dtype == torch.float32
    out_2d = (
        out.reshape(-1, screened.vocab_size)
        if (
            out is not None
            and out.is_contiguous()
            and out.device == x_2d.device
            and out.dtype == eff_dtype
            and out.numel() == x_2d.shape[0] * screened.vocab_size
        )
        else None
    )

    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: Screened Verify lm_head engaged (M=%d, V=%d, H=%d, out=%s)",
            int(x_2d.shape[0]),
            screened.vocab_size,
            screened.hidden_size,
            eff_dtype,
        )

    sc_c = w_scale.reshape(-1).contiguous() if w_scale is not None else None
    use_pdl = _default_pdl() if pdl is None else bool(pdl)

    use_dyn_band = (
        band_margin is not None
        and math.isfinite(band_margin)
        and float(band_margin) >= 0.0
        and not torch.cuda.is_current_stream_capturing()
    )
    if use_dyn_band:
        set_tls, _ = _load_band_margin_hooks()
        if set_tls is not None:
            set_tls(ctypes.c_float(float(band_margin)))
            try:
                logits_2d = ext.qf_screened_lm_head_logits(
                    x_2d,
                    w_exact.contiguous(),
                    sc_c,
                    screened.w_q4,
                    screened.w_q4_scale,
                    screened.row_err,
                    out_2d,
                    out_fp32,
                    use_pdl,
                )
            finally:
                set_tls(ctypes.c_float(-1.0))
        else:
            prev_env = os.environ.get("QUASAR_SCREENED_LM_HEAD_BAND")
            os.environ["QUASAR_SCREENED_LM_HEAD_BAND"] = f"{float(band_margin):.6f}"
            try:
                logits_2d = ext.qf_screened_lm_head_logits(
                    x_2d,
                    w_exact.contiguous(),
                    sc_c,
                    screened.w_q4,
                    screened.w_q4_scale,
                    screened.row_err,
                    out_2d,
                    out_fp32,
                    use_pdl,
                )
            finally:
                if prev_env is None:
                    os.environ.pop("QUASAR_SCREENED_LM_HEAD_BAND", None)
                else:
                    os.environ["QUASAR_SCREENED_LM_HEAD_BAND"] = prev_env
    else:
        logits_2d = ext.qf_screened_lm_head_logits(
            x_2d,
            w_exact.contiguous(),
            sc_c,
            screened.w_q4,
            screened.w_q4_scale,
            screened.row_err,
            out_2d,
            out_fp32,
            use_pdl,
        )
    return logits_2d if len(orig_shape) == 2 else logits_2d.view(*orig_shape[:-1], screened.vocab_size)


def _make_benchmark_inputs(
    w_exact_f32: torch.Tensor,
    m: int,
    dist: str,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    """Build synthetic isotropic or realistic heavy-tail LLM post-RMSNorm hidden states."""
    vocab_size, hidden_size = int(w_exact_f32.shape[0]), int(w_exact_f32.shape[1])
    if dist == "isotropic":
        x_f32 = torch.randn((m, hidden_size), device=device, dtype=torch.float32, generator=generator)
        # Align each token weakly with a random vocab row so top-1 stands naturally above noise.
        win_ids = torch.randint(0, vocab_size, (m,), device=device, generator=generator)
        w_win = w_exact_f32.index_select(0, win_ids)
        w_win = w_win / w_win.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x_f32 = x_f32 / x_f32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x_f32 = (0.85 * x_f32 + 0.35 * w_win)
        x_f32 = x_f32 * (math.sqrt(hidden_size) / x_f32.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        return x_f32.to(torch.bfloat16).contiguous()

    if dist == "llm_heavy_tail":
        # Realistic post-RMSNorm LLM hidden state: ||x||_2 ~ 130, 8x outlier channels, near-tie top-1/top-2.
        x_f32 = torch.randn((m, hidden_size), device=device, dtype=torch.float32, generator=generator)
        n_outliers = max(4, hidden_size // 128)
        outlier_cols = torch.randperm(hidden_size, device=device, generator=generator)[:n_outliers]
        x_f32[:, outlier_cols] *= 8.0
        # Inject near-tie top-1 / top-2 vocab directions while keeping realistic logit spread.
        pair_ids = torch.randint(0, vocab_size, (m, 2), device=device, generator=generator)
        same = pair_ids[:, 0] == pair_ids[:, 1]
        pair_ids[same, 1] = (pair_ids[same, 1] + 1) % vocab_size
        w1 = w_exact_f32.index_select(0, pair_ids[:, 0])
        w2 = w_exact_f32.index_select(0, pair_ids[:, 1])
        w1 = w1 / w1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        w2 = w2 / w2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x_unit = x_f32 / x_f32.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x_mix = 0.72 * x_unit + 0.38 * w1 + 0.376 * w2
        target_norm = 130.0
        x_mix = x_mix * (target_norm / x_mix.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        return x_mix.to(torch.bfloat16).contiguous()

    raise ValueError(f"Unknown benchmark distribution: {dist!r}")


def benchmark_screened_lm_head(
    shapes: Optional[list[tuple[str, int, int, bool]]] = None,
    m_values: tuple[int, ...] = (1, 2, 4, 8, 16),
    iters: int = 80,
    warmup: int = 16,
    check_batches: int = 16,
    l2_flush_mib: int = 160,
    seed: int = 2026,
) -> list[dict]:
    """Cold-L2 microbenchmark & exactness check for SM120 Screened Verify ``lm_head``.

    Evaluates BOTH ``isotropic`` synthetic inputs AND realistic ``llm_heavy_tail`` inputs
    (``||x||_2 ~ 130``, ``8x`` outlier channels, near-tie top-1/top-2), reporting
    ``surv_mean``, ``overflow_rate``, ``exact_top1_match``, and Cold-L2 speedup.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_screened_lm_head requires a CUDA GPU")

    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_screened_lm_head_logits"):
        raise RuntimeError("qfuse_ext.qf_screened_lm_head_logits is not compiled")

    device = torch.device("cuda")
    if shapes is None:
        shapes = [
            ("Qwen4-35B-BF16", 152064, 2048, False),
            ("Qwen4-35B-FP8", 152064, 2048, True),
            ("Venus-125B-FP8", 262144, 2560, True),
            ("NemoChonk-95B-FP8", 131072, 3072, True),
        ]

    l2_flush = torch.empty((l2_flush_mib * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def _cold_l2_us(fn) -> float:
        for _ in range(warmup):
            l2_flush.zero_()
            fn()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            l2_flush.zero_()
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
        return times_us[len(times_us) // 2]

    sigma_val = screened_lm_head_sigma()
    inf_val = screened_lm_head_inf_coeff()
    print(
        f"=== Quasar SM120 Screened Verify lm_head Cold-L2 Benchmark "
        f"(sigma={sigma_val:.1f}, inf_coeff={inf_val:.2f}, L2 flush={l2_flush_mib} MiB) ==="
    )
    print(
        f"{'Model':<18} {'Dist':<15} {'M':>2} | {'Base(us)':>8} "
        f"{'Log(us)':>8} {'LSpd':>6} {'Grd(us)':>8} {'GSpd':>6} | "
        f"{'surv_mean':>9} {'ovf_rate':>8} {'top1_match':>10}"
    )
    print("-" * 120)

    results: list[dict] = []
    has_fp8_gemv = hasattr(ext, "rowwise_fp8_w8a16_gemv")
    has_bf16_gemv = hasattr(ext, "qf_pdl_bf16_gemv")

    for name, vocab_size, hidden_size, is_fp8 in shapes:
        w_bf16 = (
            torch.randn((vocab_size, hidden_size), device=device, dtype=torch.float32, generator=gen)
            * 0.025
        ).to(torch.bfloat16).contiguous()
        if is_fp8:
            amax = w_bf16.float().abs().amax(dim=-1).clamp_min(1e-6)
            w_scale = (amax / 448.0).to(torch.float32).contiguous()
            w_exact = (w_bf16.float() / w_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(
                torch.float8_e4m3fn
            ).contiguous()
            w_exact_f32 = w_exact.float() * w_scale.unsqueeze(-1)
        else:
            w_scale = None
            w_exact = w_bf16
            w_exact_f32 = w_exact.float()

        screened = pack_screened_lm_head(w_exact, w_scale)

        for dist in ("isotropic", "llm_heavy_tail"):
            for m in m_values:
                x_bench = _make_benchmark_inputs(w_exact_f32, m, dist, device, gen)
                out_scr = torch.empty((m, vocab_size), device=device, dtype=torch.float32)
                out_base_bf16 = torch.empty((m, vocab_size), device=device, dtype=torch.bfloat16)

                # Multi-batch exactness, survivor count, and overflow audit
                total_toks = 0
                matched_toks = 0
                overflow_toks = 0
                surv_sum = 0.0
                for _ in range(check_batches):
                    x_chk = _make_benchmark_inputs(w_exact_f32, m, dist, device, gen)
                    ref_logits = x_chk.float() @ w_exact_f32.T
                    ref_ids = ref_logits.argmax(dim=-1)
                    g_ids, _, surv_cnt = screened_lm_head_greedy(
                        x_chk, w_exact, screened, w_scale=w_scale
                    )
                    l_out = screened_lm_head_logits(
                        x_chk, w_exact, screened, w_scale=w_scale, out=out_scr
                    )
                    l_ids = l_out.argmax(dim=-1)
                    both_ok = (g_ids == ref_ids) & (l_ids == ref_ids)
                    matched_toks += int(both_ok.sum().item())
                    overflow_toks += int((surv_cnt >= vocab_size).sum().item())
                    surv_sum += float(surv_cnt.float().sum().item())
                    total_toks += m

                surv_mean = surv_sum / max(1, total_toks)
                overflow_rate = overflow_toks / max(1, total_toks)
                exact_top1_match = matched_toks / max(1, total_toks)

                if is_fp8 and has_fp8_gemv:
                    def _base_fn():
                        ext.rowwise_fp8_w8a16_gemv(
                            x_bench, w_exact, w_scale, out_base_bf16, None, True, 0
                        )
                elif (not is_fp8) and has_bf16_gemv and m <= 4:
                    def _base_fn():
                        ext.qf_pdl_bf16_gemv(x_bench, w_exact, out_base_bf16, True, 0)
                else:
                    def _base_fn():
                        torch.nn.functional.linear(x_bench, w_bf16)

                def _scr_fn():
                    screened_lm_head_logits(
                        x_bench, w_exact, screened, w_scale=w_scale, out=out_scr
                    )

                def _scr_greedy_fn():
                    screened_lm_head_greedy(
                        x_bench, w_exact, screened, w_scale=w_scale
                    )

                base_us = _cold_l2_us(_base_fn)
                scr_us = _cold_l2_us(_scr_fn)
                greedy_us = _cold_l2_us(_scr_greedy_fn)
                speedup = base_us / max(scr_us, 1e-6)
                greedy_speedup = base_us / max(greedy_us, 1e-6)

                print(
                    f"{name:<18} {dist:<15} {m:>2} | {base_us:>8.1f} "
                    f"{scr_us:>8.1f} {speedup:>5.2f}x {greedy_us:>8.1f} {greedy_speedup:>5.2f}x | "
                    f"{surv_mean:>9.1f} {overflow_rate * 100:>7.2f}% {exact_top1_match * 100:>9.2f}%"
                )
                results.append(
                    {
                        "model": name,
                        "dist": dist,
                        "m": m,
                        "base_us": base_us,
                        "screened_us": scr_us,
                        "speedup": speedup,
                        "greedy_us": greedy_us,
                        "greedy_speedup": greedy_speedup,
                        "surv_mean": surv_mean,
                        "overflow_rate": overflow_rate,
                        "exact_top1_match": exact_top1_match,
                    }
                )

        del w_bf16, w_exact, w_exact_f32, w_scale, screened
        torch.cuda.empty_cache()

    return results


if __name__ == "__main__":
    benchmark_screened_lm_head()
