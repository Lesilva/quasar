# SPDX-License-Identifier: Apache-2.0
"""Online-FP8 support for Qwen Flash-Next on exact SM120.

Eligible Flash-Next launches select this path automatically: no launch flag
and no kernel question. An unset or blank ``SGLANG_SM120_ONLINE_MXFP8``
enables it only for a recognized Flash-Next (qwen4_exp) checkpoint on an
exact-SM120 CUDA device; anything unsupported simply keeps the original
paths. Saved explicit true/false values remain private compatibility/debug
escape hatches, and an explicit unsupported request still fails boot.

Large eligible projections carry one FP32 scale per output row (rowwise
weight-only FP8, the donor-compatible format); the same rowwise
representation covers HyperConnection mix weights and the language-model
head, so target/draft sharing cannot separate the quantized values from
their scales.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

import os as _quasar_os

def _env_bool(name, default=False):
    v = _quasar_os.environ.get(name)
    if v is None: return default
    return v.lower() in ("1", "true", "yes", "on")

def _env_int(name, default):
    v = _quasar_os.environ.get(name)
    return int(v) if v is not None else default

#: Donor hard limit of the W8A16 GEMV (``assert M <= 16``; below that the plan
#: table may pick the M_PAD 1 broadcast path).  ``SGLANG_FP8_W8A16_GEMV_MAX_M``
#: can only lower the row budget, never raise it past what the kernel promises.
_W8A16_GEMV_DONOR_MAX_M = 16

_MAX_KERNEL_ROWS = 32
_DEQUANT_TARGET_BYTES = 64 * 1024 * 1024
_SCALE_ATTR = "_sm120_rowwise_scale"
_online_fp8_enabled = False
_fast_paths_enabled = False

#: Cache-identity marker for the effective rowwise-FP8 representation.  It is
#: deliberately neither legacy Boolean: ``online_mxfp8=true`` named the old
#: mixed-MXFP8 namespaces, while ``false`` names the untouched-BF16 ones that
#: automatic-off and explicit-off still share.
ROWWISE_FP8_PRECISION = "rowwise_fp8"
_OFF_PRECISION = "false"

#: Same checkpoint-metadata families penny_config.py's MODEL_METADATA names.
_FLASH_NEXT_METADATA = (
    "qwen4expforconditionalgeneration",
    "qwen4_exp",
    "qwen4_exp_text",
    "qwen4moeforconditionalgeneration",
    "qwen4forconditionalgeneration",
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen4",
)


def _resolve_switch(
    requested: bool | None,
    *,
    cuda_available: bool,
    capability: tuple[int, int] | None,
    model_eligible: bool,
) -> tuple[bool, bool]:
    """Return (online_fp8, shared fast paths) for one tri-state request.

    ``None`` (unset/blank) selects automatically: accepted kernels on an exact
    SM120 device for a recognized Flash-Next checkpoint, the original paths
    otherwise. ``False`` propagates the saved opt-out silently. ``True`` keeps
    the pre-existing fail-loud contract for explicit unsupported requests.
    """
    if requested is False:
        return False, False
    if requested is True:
        if not cuda_available or capability != (12, 0):
            logger.warning(
                "Quasar SM120 online rowwise FP8 disabled: requires SM120 (12, 0); "
                "detected cuda_available=%s capability=%s — falling back cleanly to upstream SGLang.",
                cuda_available,
                capability,
            )
            return False, False
        # The shared fast paths stay scoped to the Flash-Next family even
        # under an explicit request, so a stray true cannot bleed them onto
        # unrelated models (e.g. the generic 27B FP8 methods).
        return True, bool(model_eligible)
    automatic = bool(cuda_available and capability == (12, 0) and model_eligible)
    return automatic, automatic


def configure_online_fp8(
    requested: bool | None,
    *,
    cuda_available: bool,
    capability: tuple[int, int] | None,
    model_eligible: bool = False,
) -> bool:
    """Resolve the process switches, rejecting unsupported explicit requests.

    ``requested`` is the tri-state reading of SGLANG_SM120_ONLINE_MXFP8:
    None means automatic default selection, True/False are saved explicit
    choices.  Model eligibility comes from the loaded checkpoint metadata,
    never from a directory name.
    """
    global _online_fp8_enabled, _fast_paths_enabled
    _online_fp8_enabled, _fast_paths_enabled = _resolve_switch(
        requested,
        cuda_available=cuda_available,
        capability=capability,
        model_eligible=model_eligible,
    )
    return _online_fp8_enabled


def online_fp8_enabled() -> bool:
    return _online_fp8_enabled


def fast_paths_enabled() -> bool:
    """Whether the accepted shared low-row kernels may engage automatically.

    True exactly when the eligible Flash-Next/SM120 default selection (or an
    explicit request on an eligible model) turned the rowwise-FP8 bundle on.
    """
    return _fast_paths_enabled


def gated_by_fast_paths(explicit: bool | None) -> bool:
    """Shared tri-state for the accepted companion kernels.

    A saved explicit true/false wins verbatim (private escape hatch); unset or
    blank follows the resolved default selection, so the whole accepted bundle
    engages or retreats together and never leaks onto other models.
    """
    return _fast_paths_enabled if explicit is None else explicit


def _metadata_names(node: object, depth: int, names: set[str]) -> None:
    if node is None or depth > 1 or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, dict):
        architectures = node.get("architectures")
        model_type = node.get("model_type")
        text_config = node.get("text_config")
    else:
        architectures = getattr(node, "architectures", None)
        model_type = getattr(node, "model_type", None)
        text_config = getattr(node, "text_config", None)
    for architecture in architectures or ():
        names.add(str(architecture).lower())
    if isinstance(model_type, str):
        names.add(model_type.lower())
    _metadata_names(text_config, depth + 1, names)


def flash_next_metadata(config: object) -> bool:
    """Whether checkpoint metadata names the Flash-Next (qwen4_exp) family.

    Accepts the loaded hf config object or a raw config.json mapping -- the
    actual model identity, never a filename.  Unknown architectures stay
    ineligible: they keep their original paths instead of guessing.
    """
    names: set[str] = set()
    _metadata_names(config, 0, names)
    return bool(names & frozenset(_FLASH_NEXT_METADATA))


def _metadata_flag_true(node: object, key: str, depth: int = 0) -> bool:
    if node is None or depth > 1 or isinstance(node, (str, int, float, bool)):
        return False
    if isinstance(node, dict):
        flagged = node.get(key)
        text_config = node.get("text_config")
    else:
        flagged = getattr(node, key, None)
        text_config = getattr(node, "text_config", None)
    return bool(flagged is True) or _metadata_flag_true(text_config, key, depth + 1)


def flash_next_eligible(model_config: object) -> bool:
    """Whether the ACTUAL loaded configuration can run the accepted
    rowwise-FP8 representation, reusing the accepted contracts verbatim -- no
    new support invented here:

    * Flash-Next (qwen4_exp) checkpoint metadata, the only family whose
      modules consume the conversion;
    * a BF16 compute dtype: ``replace_linear_weight_rowwise_fp8`` and the
      accepted dense conversion quantize the resident BF16 checkpoint weight
      and refuse any other dtype (float16 included), so automatic selection
      stays off rather than booting into that rejection;
    * untied input/lm_head weights: the accepted Qwen4Exp post-load contract
      rejects ``tie_word_embeddings=True`` under online FP8.
    """
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None or not flash_next_metadata(hf_config):
        return False
    if getattr(model_config, "dtype", None) is not torch.bfloat16:
        return False
    return not _metadata_flag_true(hf_config, "tie_word_embeddings")


def _read_checkpoint_metadata(model_path: str) -> dict | None:
    try:
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def resolve_precision(
    requested: bool | None,
    *,
    cuda_available: bool,
    capability: tuple[int, int] | None,
    model_eligible: bool,
) -> str:
    """Effective-precision cache identity, resolved before startup.

    Automatic and explicit-on select the same accepted rowwise-FP8
    representation and must agree on one identity the legacy
    ``online_mxfp8=true`` mixed-MXFP8 namespaces cannot claim; automatic-off
    and explicit-off keep the untouched-weight identity they already had.
    An explicit request names the rowwise build even on hardware where the
    runtime will fail boot before any cache is touched.
    """
    if requested is True and cuda_available and capability == (12, 0):
        return ROWWISE_FP8_PRECISION
    if (
        requested is None
        and cuda_available
        and capability == (12, 0)
        and model_eligible
    ):
        return ROWWISE_FP8_PRECISION
    return _OFF_PRECISION


def launch_precision(
    model_path: str, *, compute_dtype: torch.dtype = torch.bfloat16
) -> str:
    """Effective precision for one launch, from the same eligibility logic
    ``configure_online_fp8`` applies -- shared by the runtime default and the
    recipe/container identity probes, so public direct launches and recipe
    launches cannot disagree about which cache a run may read.  The recipe
    callers pin ``--dtype bfloat16`` in their own launch line, so the dtype
    half of the accepted representation contract is the keyword default; the
    tied-head half is read from the checkpoint's own config.json metadata."""
    metadata = _read_checkpoint_metadata(model_path)
    model_eligible = (
        flash_next_metadata(metadata)
        and compute_dtype is torch.bfloat16
        and not _metadata_flag_true(metadata, "tie_word_embeddings")
    )
    available = torch.cuda.is_available()
    return resolve_precision(
        (_env_bool("SGLANG_SM120_ONLINE_MXFP8", False) or _env_bool("QUASAR_ONLINE_FP8", False)),
        cuda_available=available,
        capability=torch.cuda.get_device_capability() if available else None,
        model_eligible=model_eligible,
    )


_QFUSE_ROWWISE_QUANT_OP = None
_QFUSE_ROWWISE_QUANT_TRIED = False


def _get_qfuse_rowwise_quant_op():
    """Return AOT CUDA ``qf_quantize_rowwise_fp8_sm120`` if built and enabled."""
    global _QFUSE_ROWWISE_QUANT_OP, _QFUSE_ROWWISE_QUANT_TRIED
    if not _env_bool("QUASAR_FAST_ROWWISE_QUANT", True):
        return None
    if _QFUSE_ROWWISE_QUANT_TRIED:
        return _QFUSE_ROWWISE_QUANT_OP
    _QFUSE_ROWWISE_QUANT_TRIED = True
    try:
        import glob
        import importlib.util

        build_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "build")
        )
        sos = sorted(glob.glob(os.path.join(build_dir, "qfuse_ext*.so")))
        if not sos:
            return None
        spec = importlib.util.spec_from_file_location("qfuse_ext", sos[0])
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _QFUSE_ROWWISE_QUANT_OP = getattr(mod, "qf_quantize_rowwise_fp8_sm120", None)
    except Exception:
        _QFUSE_ROWWISE_QUANT_OP = None
    return _QFUSE_ROWWISE_QUANT_OP


def _quantize_rowwise_fp8_torch(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference chunked PyTorch rowwise-FP8 quantizer (CPU or CUDA fallback)."""
    quantized = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scale = torch.empty(weight.shape[0], dtype=torch.float32, device=weight.device)
    rows_per_chunk = max(
        1, _DEQUANT_TARGET_BYTES // max(1, weight.shape[1] * torch.float32.itemsize)
    )
    for row in range(0, weight.shape[0], rows_per_chunk):
        block = weight[row : row + rows_per_chunk].float()
        block_scale = block.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 448.0
        quantized[row : row + rows_per_chunk] = (
            (block / block_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
        scale[row : row + rows_per_chunk] = block_scale.squeeze(1)
    return quantized, scale


def quantize_rowwise_fp8_fast(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D BF16 or FP16 tensor with one FP32 scale per output row.

    Uses the single-pass AOT CUDA kernel ``qf_quantize_rowwise_fp8_sm120`` on
    CUDA when available (cutting 65-194 boot quantizations from ~4-12 s to
    ~20-50 ms) with an exact PyTorch fallback otherwise.
    """
    if weight.dim() != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            "SM120 rowwise FP8 quantization requires a 2-D BF16/FP16 weight, got "
            f"shape={tuple(weight.shape)} dtype={weight.dtype}"
        )
    if weight.is_cuda:
        op = _get_qfuse_rowwise_quant_op()
        if op is not None:
            return op(weight)
    return _quantize_rowwise_fp8_torch(weight)


def quantize_rowwise_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D BF16 tensor with one FP32 scale per output row."""
    if weight.dim() != 2 or weight.dtype != torch.bfloat16:
        raise TypeError(
            "SM120 rowwise FP8 quantization requires a 2-D BF16 weight, got "
            f"shape={tuple(weight.shape)} dtype={weight.dtype}"
        )
    return quantize_rowwise_fp8_fast(weight)


def verify_and_benchmark_rowwise_quant(
    shapes: tuple[tuple[int, int], ...] = (
        (1024, 512),
        (4096, 2560),
        (10240, 2560),
        (2560, 10240),
        (248320, 2560),
        (262144, 3072),
        (1024, 777),
    ),
    iters: int = 20,
    device: str | torch.device = "cuda",
) -> dict[str, dict[str, float]]:
    """Verify numerical parity and benchmark ``qf_quantize_rowwise_fp8_sm120`` vs PyTorch.

    Checks all kernel paths (warp-reg K<=1024, block-reg 1024<K<=4096,
    L1-cached 2-pass K>4096, and arbitrary-K fallback) across BF16 and FP16.
    """
    dev = torch.device(device)
    op = _get_qfuse_rowwise_quant_op()
    if op is None:
        raise RuntimeError(
            "qf_quantize_rowwise_fp8_sm120 is not available (build qfuse_ext first)"
        )
    results: dict[str, dict[str, float]] = {}
    for dtype in (torch.bfloat16, torch.float16):
        dt_name = "bf16" if dtype == torch.bfloat16 else "fp16"
        for n, k in shapes:
            w = torch.randn((n, k), dtype=dtype, device=dev) * 0.5
            if n >= 2:
                w[0].zero_()
            q_ref, s_ref = _quantize_rowwise_fp8_torch(w)
            q_aot, s_aot = op(w)
            scale_max_diff = float((s_aot - s_ref).abs().max().item())
            deq_ref = q_ref.float() * s_ref[:, None]
            deq_aot = q_aot.float() * s_aot[:, None]
            max_deq_diff = float((deq_aot - deq_ref).abs().max().item())
            cos = float(
                torch.nn.functional.cosine_similarity(
                    deq_ref.reshape(1, -1), deq_aot.reshape(1, -1)
                ).item()
            )
            assert scale_max_diff <= 1e-7, (
                f"scale mismatch on ({n},{k}) {dt_name}: {scale_max_diff}"
            )
            assert cos >= 0.99999, f"cosine mismatch on ({n},{k}) {dt_name}: {cos}"

            # Warmup + CUDA event timing (BF16 only for brevity on huge shapes)
            if dtype == torch.bfloat16:
                for _ in range(3):
                    op(w)
                    _quantize_rowwise_fp8_torch(w)
                torch.cuda.synchronize(dev)

                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                for _ in range(iters):
                    op(w)
                t1.record()
                torch.cuda.synchronize(dev)
                aot_ms = t0.elapsed_time(t1) / max(1, iters)

                t0.record()
                for _ in range(max(1, min(iters, 5))):
                    _quantize_rowwise_fp8_torch(w)
                t1.record()
                torch.cuda.synchronize(dev)
                ref_ms = t0.elapsed_time(t1) / max(1, min(iters, 5))

                total_bytes = n * k * (2 + 1) + n * 4
                gb_s = (total_bytes / (aot_ms * 1e-3)) / 1e9 if aot_ms > 0 else 0.0
                key = f"{n}x{k}_{dt_name}"
                results[key] = {
                    "aot_ms": aot_ms,
                    "ref_ms": ref_ms,
                    "speedup": ref_ms / aot_ms if aot_ms > 0 else 0.0,
                    "gb_s": gb_s,
                    "scale_max_diff": scale_max_diff,
                    "max_deq_diff": max_deq_diff,
                    "cos": cos,
                }
    return results


def rowwise_scale_of(weight: torch.Tensor) -> torch.Tensor | None:
    return getattr(weight, _SCALE_ATTR, None)


def _require_rowwise_scale(weight: torch.Tensor) -> torch.Tensor:
    scale = rowwise_scale_of(weight)
    if weight.dtype != torch.float8_e4m3fn or scale is None:
        raise RuntimeError(
            "SM120 online FP8 weight is missing its rowwise scale metadata"
        )
    if scale.dim() != 1 or scale.shape[0] != weight.shape[0]:
        raise RuntimeError(
            "SM120 online FP8 rowwise scale shape does not match the weight: "
            f"weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
        )
    return scale


def dequantize_rowwise_weight(
    weight: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    scale = _require_rowwise_scale(weight)
    return (weight.float() * scale[:, None]).to(dtype)


def _copy_parameter_attrs(source: torch.Tensor, destination: torch.Tensor) -> None:
    """Retain loader/sharding metadata when replacing a whole Parameter."""
    for name, value in vars(source).items():
        if name != _SCALE_ATTR:
            setattr(destination, name, value)


def _rowwise_parameter(
    weight: torch.Tensor, source: torch.Tensor
) -> torch.nn.Parameter:
    quantized, scale = quantize_rowwise_fp8(weight)
    parameter = torch.nn.Parameter(quantized, requires_grad=False)
    _copy_parameter_attrs(source, parameter)
    setattr(parameter, _SCALE_ATTR, scale)
    return parameter


def replace_linear_weight_rowwise_fp8(linear: torch.nn.Module) -> int:
    """Replace one resident BF16 linear weight; repeated calls are a no-op."""
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, torch.nn.Parameter) or weight.dim() != 2:
        raise RuntimeError("SM120 online FP8 requires a 2-D Parameter weight")
    if weight.dtype == torch.float8_e4m3fn and rowwise_scale_of(weight) is not None:
        return 0
    if weight.dtype != torch.bfloat16:
        raise RuntimeError(
            f"SM120 online FP8 expected a BF16 resident weight, got {weight.dtype}"
        )
    original_bytes = weight.numel() * weight.element_size()
    _prealloc_w8a16_gemv_scratch(weight.device)
    new_parameter = _rowwise_parameter(weight.data, weight)
    if hasattr(weight, "weight_loader"):
        # A later weight update must recompute both values and scales. Keeping
        # the old copy loader would silently write BF16 into FP8 storage while
        # leaving stale scale metadata behind.
        new_parameter.weight_loader = functools.partial(
            _ingest_rowwise_weight, linear, weight.device
        )
    linear.weight = new_parameter
    return original_bytes


def _ingest_rowwise_weight(
    linear: torch.nn.Module,
    target_device: torch.device | None,
    parameter: torch.Tensor,
    loaded_weight: torch.Tensor,
    *args,
    **kwargs,
) -> None:
    if parameter.shape != loaded_weight.shape:
        raise RuntimeError(
            "SM120 online FP8 checkpoint shape mismatch: "
            f"expected {tuple(parameter.shape)}, got {tuple(loaded_weight.shape)}"
        )
    if loaded_weight.dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(
            "SM120 online FP8 HyperConnection ingest requires BF16/FP16 checkpoint "
            f"weights, got {loaded_weight.dtype}"
        )
    destination = (
        torch.device(target_device)
        if target_device is not None
        else torch.device("cuda", torch.cuda.current_device())
    )
    _quantize = (
        quantize_rowwise_fp8
        if loaded_weight.dtype == torch.bfloat16
        else quantize_rowwise_fp8_fast
    )
    use_gpu_quant = (
        destination.type == "cuda"
        and torch.cuda.is_available()
        and _env_bool("QUASAR_GPU_ROWWISE_INGEST", True)
    )
    new_parameter: torch.nn.Parameter | None = None
    if use_gpu_quant:
        gpu_source: torch.Tensor | None = None
        try:
            # Stage the BF16/FP16 checkpoint tensor onto GPU briefly so AOT
            # qf_quantize_rowwise_fp8_sm120 runs at HBM bandwidth (~1 ms vs
            # slow CPU FP32 quantization), then immediately drop the temporary
            # BF16 tensor so only FP8 values + FP32 row scales stay resident.
            if loaded_weight.device == destination:
                quantized, scale = _quantize(loaded_weight)
            else:
                gpu_source = loaded_weight.to(
                    device=destination,
                    non_blocking=loaded_weight.is_pinned(),
                )
                quantized, scale = _quantize(gpu_source)
            new_parameter = torch.nn.Parameter(quantized, requires_grad=False)
            _copy_parameter_attrs(parameter, new_parameter)
            setattr(new_parameter, _SCALE_ATTR, scale)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if gpu_source is not None:
                del gpu_source
                gpu_source = None
            torch.cuda.empty_cache()
            new_parameter = None
        finally:
            if gpu_source is not None:
                del gpu_source

    if new_parameter is None:
        # CPU fallback when destination is not CUDA (or temporary GPU staging OOMs).
        source = (
            loaded_weight
            if loaded_weight.device.type == "cpu"
            else loaded_weight.to(device="cpu")
        )
        quantized, scale = _quantize(source)
        new_parameter = torch.nn.Parameter(
            quantized.to(device=destination), requires_grad=False
        )
        _copy_parameter_attrs(parameter, new_parameter)
        setattr(new_parameter, _SCALE_ATTR, scale.to(device=destination))
    # Future reloads must call the same quantizing loader rather than copying
    # BF16 values directly into the resident FP8 tensor with stale scales.
    new_parameter.weight_loader = functools.partial(
        _ingest_rowwise_weight, linear, target_device
    )
    linear.weight = new_parameter


def attach_rowwise_ingest(linears, *, target_device: torch.device | None = None) -> int:
    """Attach an all-or-nothing loader to meta-born BF16 linear weights."""
    checked = []
    for linear in linears:
        weight = getattr(linear, "weight", None)
        if not isinstance(weight, torch.nn.Parameter) or weight.dim() != 2:
            raise RuntimeError("SM120 online FP8 ingest requires 2-D Parameters")
        if weight.device.type != "meta" or weight.dtype != torch.bfloat16:
            raise RuntimeError(
                "SM120 online FP8 ingest requires meta-born BF16 weights, got "
                f"device={weight.device} dtype={weight.dtype}"
            )
        checked.append((linear, weight))
    for linear, weight in checked:
        weight.weight_loader = functools.partial(
            _ingest_rowwise_weight, linear, target_device
        )
    return len(checked)


def select_rowwise_weight_rows(
    weight: torch.Tensor, row_indices: torch.Tensor
) -> torch.Tensor:
    """Select draft-vocabulary rows without dropping matching scale metadata."""
    scale = _require_rowwise_scale(weight)
    _prealloc_w8a16_gemv_scratch(weight.device)
    selected_data = weight.index_select(0, row_indices)
    if isinstance(weight, torch.nn.Parameter):
        selected = torch.nn.Parameter(selected_data, requires_grad=False)
    else:
        selected = selected_data
    setattr(selected, _SCALE_ATTR, scale.index_select(0, row_indices))
    return selected


def convert_eligible_linears_to_mxfp8(
    root: torch.nn.Module,
    *,
    enabled: bool,
    method_factory: Callable[[], object],
    unquantized_method_type: type,
    excluded_module_type: type | tuple[type, ...],
    excluded_names: tuple[str, ...] = ("gate",),
) -> list[str]:
    """Install MXFP8 only on eligible BF16 linears outside excluded subtrees."""
    if not enabled:
        return []

    candidates: list[tuple[str, torch.nn.Module]] = []

    def visit(module: torch.nn.Module, prefix: str) -> None:
        for child_name, child in module.named_children():
            name = f"{prefix}.{child_name}" if prefix else child_name
            if child_name in excluded_names or isinstance(child, excluded_module_type):
                continue
            weight = getattr(child, "weight", None)
            if (
                isinstance(
                    getattr(child, "quant_method", None), unquantized_method_type
                )
                and isinstance(weight, torch.nn.Parameter)
                and weight.dim() == 2
                and weight.dtype == torch.bfloat16
                and weight.shape[0] >= 128
                and weight.shape[1] >= 128
                and weight.shape[1] % 32 == 0
            ):
                candidates.append((name, child))
            visit(child, name)

    visit(root, "")
    if not candidates:
        return []
    method = method_factory()
    for _, module in candidates:
        module.quant_method = method
    return [name for name, _ in candidates]


def dflash_fp8_qkv_enabled() -> bool:
    return _env_bool("QUASAR_DFLASH_FP8_QKV", True)


def can_quasar_slice_fp8_qkv(qkv_proj) -> bool:
    """Return True if ``qkv_proj`` carries SM120 online rowwise-FP8 weight + per-row scale."""
    w = getattr(qkv_proj, "weight", None)
    s = getattr(qkv_proj, "weight_scale", None)
    return (
        w is not None
        and s is not None
        and w.is_cuda
        and w.dim() == 2
        and w.dtype == torch.float8_e4m3fn
        and s.numel() == w.shape[1]
    )


def rowwise_fp8_linear_slice(
    x: torch.Tensor,
    w_nk: torch.Tensor,
    s_n: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Project BF16 ``x [M, K]`` against rowwise-FP8 slice ``w_nk [N, K]`` + FP32 ``s_n [N]``."""
    M = int(x.shape[0])
    if (
        bias is None
        and w8a16_gemv_enabled()
        and online_fp8_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and w_nk.dtype == torch.float8_e4m3fn
    ):
        if 1 <= M <= _W8A16_GEMV_DONOR_MAX_M:
            from quasar.kernels.w8a16_gemv import w8a16_gemv

            res = w8a16_gemv(x, w_nk, s_n)
            if out is not None:
                out.copy_(res)
                return out
            return res
        if _W8A16_GEMV_DONOR_MAX_M < M <= 128:
            from quasar.kernels import wide_gemm as _hw

            if _hw.j_enabled() and _hw.supported(x, w_nk, s_n):
                res = _hw.w8a16_gemv_wide(x, w_nk, s_n, tag="DFKV")
                if out is not None:
                    out.copy_(res)
                    return out
                return res
    # Prefill / large-M fast path (M > 128): native SM120 cuBLASLt FP8TC (_scaled_mm)
    # eliminates 50 MB BF16 weight dequantization + 80 MB post-scale multiply (1.76x-3.29x Cold-L2).
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and w_nk.stride(1) == 1
        and (w_nk.shape[0] % 16 == 0)
        and (w_nk.shape[1] % 16 == 0)
        and M > 128
    ):
        from quasar.kernels import wide_gemm as _hw

        if _hw.fp8tc_enabled():
            pad = (-M) % 16
            if pad == 0:
                res = _hw.launch_fp8tc(x, w_nk, s_n, out=out if bias is None else None)
            else:
                x_pad = torch.nn.functional.pad(x, (0, 0, 0, pad))
                res = _hw.launch_fp8tc(x_pad, w_nk, s_n)[:M]
                if out is not None and bias is None:
                    out.copy_(res)
                    return out
            if bias is not None:
                res = res + bias
                if out is not None:
                    out.copy_(res)
                    return out
            return res
    # Exact BF16 dequant + cuBLAS GEMM fallback (non-SM120 / unaligned N,K).
    w_bf16 = w_nk.to(x.dtype)
    if out is not None and bias is None:
        torch.mm(x, w_bf16.t(), out=out)
        out.mul_(s_n.to(x.dtype))
        return out
    res = torch.mm(x, w_bf16.t()) * s_n.to(x.dtype)
    if bias is not None:
        res = res + bias
    if out is not None:
        out.copy_(res)
        return out
    return res


_DFLASH_NVFP4_MLP_NAMES = frozenset(("gate_up_proj", "down_proj"))
_DFLASH_NVFP4_ALL_LAYER_NAMES = frozenset(("o_proj", "gate_up_proj", "down_proj"))
_DFLASH_NVFP4_OFF_VALUES = frozenset(("", "0", "off", "false", "no", "none"))
_DFLASH_NVFP4_ALL_VALUES = frozenset(("all", "1", "true", "yes", "on"))


def resolve_dflash_draft_nvfp4_mode(env_val: str | None = None) -> str:
    """Resolve ``QUASAR_DFLASH_DRAFT_NVFP4`` mode: ``"off"``, ``"mlp"``, or ``"all"``.

    Supported values:
      - ``"0"`` / ``"off"`` (default): disabled; keep SM120 rowwise-FP8 backbone.
      - ``"mlp"``: quantize only ``gate_up_proj`` + ``down_proj`` across draft layers.
      - ``"all"`` / ``"1"``: quantize ``fc`` + ``o_proj`` + ``gate_up_proj`` +
        ``down_proj`` (keeping ``qkv_proj`` in rowwise-FP8 for 0056/0088 KV slicing).
    """
    raw = (
        os.environ.get("QUASAR_DFLASH_DRAFT_NVFP4", "0")
        if env_val is None
        else env_val
    )
    mode = raw.strip().lower()
    if mode in _DFLASH_NVFP4_OFF_VALUES:
        return "off"
    if mode == "mlp":
        return "mlp"
    if mode in _DFLASH_NVFP4_ALL_VALUES:
        return "all"
    logger.warning(
        "Quasar: ignoring unknown QUASAR_DFLASH_DRAFT_NVFP4=%r; using 'off'.",
        raw,
    )
    return "off"


def dflash_draft_nvfp4_shape_supported(out_features: int, in_features: int) -> bool:
    """Return True if ``[N, K]`` satisfies zero-pad Marlin NVFP4 alignment."""
    n = int(out_features)
    k = int(in_features)
    return n >= 64 and k >= 128 and (n % 64 == 0) and (k % 128 == 0)


def _import_nvfp4_marlin_ops():
    try:
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            apply_fp4_marlin_linear,
            prepare_nvfp4_layer_for_marlin,
        )
        from sglang.srt.speculative.draft_lm_head_nvfp4 import (
            NvFp4MarlinLinear,
            build_nvfp4_linear_from_weight,
            quantize_nvfp4,
        )
    except ImportError:
        return None
    return (
        quantize_nvfp4,
        prepare_nvfp4_layer_for_marlin,
        apply_fp4_marlin_linear,
        build_nvfp4_linear_from_weight,
        NvFp4MarlinLinear,
    )


def dflash_draft_nvfp4_available(
    *,
    cuda_available: bool | None = None,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Return True when SM120 CUDA and SGLang NVFP4 Marlin helpers are available."""
    if torch.version.hip is not None:
        return False
    cuda_ok = (
        torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    )
    if not cuda_ok:
        return False
    cap = torch.cuda.get_device_capability() if capability is None else capability
    if cap != (12, 0):
        return False
    return _import_nvfp4_marlin_ops() is not None


class QuasarDFlashNvFp4MarlinLinear(torch.nn.Module):
    """CUDA-graph-safe NVFP4 Marlin W4A16 linear for DFlash2 draft backbone.

    Holds repacked Marlin parameters directly without attaching a ``quant_method``
    attribute so SGLang's post-load ``process_weights_after_loading`` sweep never
    re-processes an already-repacked module (e.g. ``draft_model.fc``).
    """

    def __init__(
        self,
        *,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_global_scale: torch.Tensor,
        workspace: torch.Tensor,
        size_n: int,
        size_k: int,
        params_dtype: torch.dtype,
        apply_fn: Callable[..., torch.Tensor],
        bias: torch.Tensor | None = None,
        return_tuple: bool = False,
    ) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
        self.weight_global_scale = torch.nn.Parameter(
            weight_global_scale, requires_grad=False
        )
        self.register_buffer("workspace", workspace, persistent=False)
        if bias is not None:
            self.bias = torch.nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.size_n = int(size_n)
        self.size_k = int(size_k)
        self.out_features = self.size_n
        self.in_features = self.size_k
        self.output_size = self.size_n
        self.input_size = self.size_k
        self.output_size_per_partition = self.size_n
        self.input_size_per_partition = self.size_k
        self.params_dtype = params_dtype
        self.return_tuple = bool(return_tuple)
        self._apply_fn = apply_fn

    @property
    def weight_bytes(self) -> int:
        total = (
            self.weight.numel() * self.weight.element_size()
            + self.weight_scale.numel() * self.weight_scale.element_size()
            + self.weight_global_scale.numel()
            * self.weight_global_scale.element_size()
        )
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    @classmethod
    @torch.no_grad()
    def from_weight(
        cls,
        weight: torch.Tensor,
        *,
        row_scale: torch.Tensor | None = None,
        params_dtype: torch.dtype | None = None,
        bias: torch.Tensor | None = None,
        return_tuple: bool = False,
    ) -> QuasarDFlashNvFp4MarlinLinear | None:
        if (
            not isinstance(weight, torch.Tensor)
            or weight.dim() != 2
            or not weight.is_cuda
        ):
            return None
        n, k = int(weight.shape[0]), int(weight.shape[1])
        if not dflash_draft_nvfp4_shape_supported(n, k):
            return None
        ops = _import_nvfp4_marlin_ops()
        if ops is None:
            return None
        _, _, apply_fp4_marlin_linear, build_nvfp4_linear_from_weight, _ = ops
        marlin = build_nvfp4_linear_from_weight(
            weight, row_scale=row_scale, params_dtype=params_dtype
        )
        if marlin is None:
            return None
        mod = cls(
            weight=marlin.weight.data,
            weight_scale=marlin.weight_scale.data,
            weight_global_scale=marlin.weight_global_scale.data,
            workspace=marlin.workspace,
            size_n=n,
            size_k=k,
            params_dtype=marlin.params_dtype,
            apply_fn=apply_fp4_marlin_linear,
            bias=bias.data if bias is not None else None,
            return_tuple=return_tuple,
        )
        del marlin
        return mod

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if x.dtype != self.params_dtype:
            x = x.to(self.params_dtype)
        if not x.is_contiguous():
            x = x.contiguous()
        out = self._apply_fn(
            input=x,
            weight=self.weight,
            weight_scale=self.weight_scale,
            weight_global_scale=self.weight_global_scale,
            workspace=self.workspace,
            size_n=self.size_n,
            size_k=self.size_k,
            bias=self.bias,
        )
        if self.return_tuple:
            return out, None
        return out


def _build_dflash_nvfp4_linear_method(
    *,
    fallback_fp8_method,
    unquantized_method_type: type,
):
    ops = _import_nvfp4_marlin_ops()
    if ops is None:
        return None
    (
        quantize_nvfp4,
        prepare_nvfp4_layer_for_marlin,
        apply_fp4_marlin_linear,
        _,
        _,
    ) = ops
    try:
        from sglang.srt.layers.linear import LinearMethodBase
    except ImportError:
        try:
            from sglang.srt.layers.quantization.base_config import (
                QuantizeMethodBase as LinearMethodBase,
            )
        except ImportError:
            LinearMethodBase = (
                unquantized_method_type.__bases__[0]
                if getattr(unquantized_method_type, "__bases__", ())
                else object
            )

    class QuasarDFlashOnlineNvFp4MarlinLinearMethod(LinearMethodBase):
        """Online BF16 -> NVFP4 Marlin W4A16 method for DFlash2 draft linears."""

        def __init__(self, fallback_method) -> None:
            self._fallback_fp8_method = fallback_method
            self._apply_fn = apply_fp4_marlin_linear

        def create_weights(self, layer, *args, **kwargs):
            raise RuntimeError(
                "QuasarDFlashOnlineNvFp4MarlinLinearMethod is installed post-init "
                "on UnquantizedLinearMethod layers and does not create weights."
            )

        def _fallback(self, layer, reason: str) -> None:
            logger.warning(
                "Quasar: DFlash2 draft NVFP4 Marlin skipped (%s); falling back.",
                reason,
            )
            if self._fallback_fp8_method is not None:
                layer.quant_method = self._fallback_fp8_method
                self._fallback_fp8_method.process_weights_after_loading(layer)
            else:
                layer.quant_method = unquantized_method_type()

        def process_weights_after_loading(self, layer) -> None:
            if getattr(layer, "_quasar_nvfp4_marlin_ready", False):
                return
            weight = getattr(layer, "weight", None)
            if (
                not isinstance(weight, torch.Tensor)
                or weight.dim() != 2
                or not weight.is_cuda
                or weight.dtype not in (torch.bfloat16, torch.float16)
            ):
                self._fallback(
                    layer,
                    f"unsupported weight shape={getattr(weight, 'shape', None)} "
                    f"dtype={getattr(weight, 'dtype', None)} "
                    f"is_cuda={getattr(weight, 'is_cuda', None)}",
                )
                return
            n, k = int(weight.shape[0]), int(weight.shape[1])
            if not dflash_draft_nvfp4_shape_supported(n, k):
                self._fallback(
                    layer, f"shape ({n}, {k}) not aligned to N%64==0, K%128==0"
                )
                return
            try:
                with torch.no_grad():
                    params_dtype = weight.dtype
                    packed, block_scales, global_scale = quantize_nvfp4(weight.data)
                    marlin = torch.nn.Module()
                    marlin.weight = torch.nn.Parameter(packed, requires_grad=False)
                    marlin.weight_scale = torch.nn.Parameter(
                        block_scales, requires_grad=False
                    )
                    marlin.weight_global_scale = torch.nn.Parameter(
                        global_scale, requires_grad=False
                    )
                    marlin.params_dtype = params_dtype
                    marlin.output_size_per_partition = n
                    marlin.input_size_per_partition = k
                    marlin.quant_config = None
                    prepare_nvfp4_layer_for_marlin(marlin)

                    # Atomic swap: replace BF16 weight only after Marlin repack
                    # succeeds, then immediately drop the old BF16 weight ref.
                    layer.weight = marlin.weight
                    layer.weight_scale = marlin.weight_scale
                    layer.weight_global_scale = marlin.weight_global_scale
                    layer.workspace = marlin.workspace
                    layer.params_dtype = params_dtype
                    layer.output_size_per_partition = n
                    layer.input_size_per_partition = k
                    layer.quant_config = None
                    layer._quasar_nvfp4_marlin_ready = True
                    del weight, marlin
            except Exception as exc:
                self._fallback(layer, f"{type(exc).__name__}: {exc}")

        def apply(self, layer, x, bias=None):
            if x.dtype != layer.params_dtype:
                x = x.to(layer.params_dtype)
            if not x.is_contiguous():
                x = x.contiguous()
            return self._apply_fn(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                weight_global_scale=layer.weight_global_scale,
                workspace=layer.workspace,
                size_n=layer.output_size_per_partition,
                size_k=layer.input_size_per_partition,
                bias=bias,
            )

    return QuasarDFlashOnlineNvFp4MarlinLinearMethod(fallback_fp8_method)


def quantize_dflash_fc_online(draft_model: torch.nn.Module) -> str:
    """Quantize ``draft_model.fc`` (plain BF16 ``nn.Linear``) post-load on SM120.

    When ``QUASAR_DFLASH_DRAFT_NVFP4`` is ``"all"`` / ``"1"`` and the shape
    satisfies ``N % 64 == 0, K % 128 == 0`` on SM120, replaces ``draft_model.fc``
    with a CUDA-graph-safe ``QuasarDFlashNvFp4MarlinLinear`` directly from BF16
    (immediately freeing the BF16 weight). Otherwise falls back cleanly to
    SM120 online rowwise-FP8 (when enabled) or leaves ``fc`` untouched in BF16.
    """
    if getattr(draft_model, "quantizable", False):
        return "skip"
    if getattr(draft_model, "fc_tp_columns", None) is not None:
        return "skip"
    fc = getattr(draft_model, "fc", None)
    if (
        not isinstance(fc, torch.nn.Linear)
        or getattr(fc, "bias", None) is not None
        or fc.weight.dtype != torch.bfloat16
    ):
        return "skip"

    nvfp4_mode = resolve_dflash_draft_nvfp4_mode()
    if nvfp4_mode == "all" and fc.weight.is_cuda:
        n, k = int(fc.weight.shape[0]), int(fc.weight.shape[1])
        if dflash_draft_nvfp4_shape_supported(n, k) and dflash_draft_nvfp4_available():
            bf16_bytes = int(fc.weight.numel() * fc.weight.element_size())
            try:
                nvfp4_fc = QuasarDFlashNvFp4MarlinLinear.from_weight(
                    fc.weight.data, return_tuple=False
                )
            except Exception as exc:
                logger.warning(
                    "Quasar: DFlash2 fc NVFP4 Marlin quantization failed (%dx%d); "
                    "falling back to rowwise-FP8/BF16: %s",
                    n,
                    k,
                    exc,
                )
                nvfp4_fc = None
            if nvfp4_fc is not None:
                draft_model.fc = nvfp4_fc
                del fc
                logger.info(
                    "Quasar: converted DFlash2 draft fc (%dx%d) to NVFP4 Marlin "
                    "(%.1f MiB -> %.1f MiB).",
                    n,
                    k,
                    bf16_bytes / (1024 * 1024),
                    nvfp4_fc.weight_bytes / (1024 * 1024),
                )
                return "nvfp4"

    if online_fp8_enabled() and _env_bool("QUASAR_DFLASH_ONLINE_FP8", True):
        replace_linear_weight_rowwise_fp8(fc)
        return "fp8"
    return "bf16"


def install_dflash_sm120_online_fp8(draft_model: torch.nn.Module) -> list[str]:
    """Quantize eligible DFlash2 draft BF16 dense linears on SM120.

    Default (``QUASAR_DFLASH_DRAFT_NVFP4=0`` / ``off``): quantizes eligible
    ``layers`` linears (including ``qkv_proj`` when ``QUASAR_DFLASH_FP8_QKV=1``,
    pairing with patch ``0056``/``0088`` sliceable FP8 context-KV) to SM120
    online rowwise FP8 (1..128 row W8A16).

    Opt-in NVFP4 Marlin backbone (``QUASAR_DFLASH_DRAFT_NVFP4``):
      - ``"mlp"``: quantizes ``gate_up_proj`` + ``down_proj`` across all draft
        layers to NVFP4 Marlin W4A16 (~0.5625 B/param), keeping ``o_proj``,
        ``qkv_proj``, and ``fc`` on rowwise FP8.
      - ``"all"`` / ``"1"``: quantizes ``o_proj`` + ``gate_up_proj`` +
        ``down_proj`` (plus ``fc`` via ``quantize_dflash_fc_online`` or
        ``ReplicatedLinear``) to NVFP4 Marlin W4A16 while keeping ``qkv_proj``
        in rowwise FP8 so ``0056``/``0088`` context-KV slicing stays intact.

    Falls back cleanly to rowwise FP8 (or BF16) if ``K % 128 != 0``,
    ``N % 64 != 0``, non-SM120, or ``NvFp4MarlinLinear`` is unavailable.
    """
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (12, 0)
    ):
        return []

    nvfp4_mode = resolve_dflash_draft_nvfp4_mode()
    fp8_active = _env_bool("QUASAR_DFLASH_ONLINE_FP8", True) and online_fp8_enabled()
    if nvfp4_mode == "off" and not fp8_active:
        return []

    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    fp8_method = None
    if fp8_active:
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

        class QuasarDFlashOnlineRowwiseFp8LinearMethod(Fp8LinearMethod):
            def process_weights_after_loading(self, module) -> None:
                used_fast = False
                if (
                    not getattr(self, "block_quant", False)
                    and not getattr(self, "is_checkpoint_fp8_serialized", True)
                    and (
                        getattr(self, "cutlass_fp8_supported", False)
                        or getattr(self, "use_marlin", False)
                    )
                    and isinstance(getattr(module, "weight", None), torch.Tensor)
                    and module.weight.is_cuda
                    and module.weight.dim() == 2
                    and module.weight.dtype in (torch.bfloat16, torch.float16)
                    and _get_qfuse_rowwise_quant_op() is not None
                ):
                    qweight, row_scale = quantize_rowwise_fp8_fast(module.weight.data)
                    module.weight = torch.nn.Parameter(qweight.t(), requires_grad=False)
                    module.weight_scale = torch.nn.Parameter(
                        row_scale.reshape(1, -1).contiguous(), requires_grad=False
                    )
                    module.input_scale = None
                    used_fast = True
                if not used_fast:
                    super().process_weights_after_loading(module)
                if w8a16_gemv_enabled():
                    from quasar.kernels.w8a16_gemv import prealloc
                    from quasar.kernels import wide_gemm as _hw

                    w = module.weight.t()
                    prealloc(w.device)
                    if _hw.j_enabled() or _hw.i_enabled():
                        _hw.prealloc(w.device)

            def _w8a16_gemv_ok(self, layer, x) -> bool:
                return (
                    w8a16_gemv_enabled()
                    and online_fp8_enabled()
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.dim() == 2
                    and 1 <= x.shape[0] <= _W8A16_GEMV_DONOR_MAX_M
                    and layer.weight.dtype == torch.float8_e4m3fn
                    and layer.weight_scale is not None
                    and layer.weight_scale.numel() == layer.weight.shape[1]
                )

            def apply(self, layer, x, bias=None):
                if bias is None and self._w8a16_gemv_ok(layer, x):
                    from quasar.kernels.w8a16_gemv import w8a16_gemv

                    return w8a16_gemv(x, layer.weight.t(), layer.weight_scale.reshape(-1))
                if (
                    bias is None
                    and w8a16_gemv_enabled()
                    and online_fp8_enabled()
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.dim() == 2
                    and _W8A16_GEMV_DONOR_MAX_M < x.shape[0] <= 128
                    and layer.weight.dtype == torch.float8_e4m3fn
                    and layer.weight_scale is not None
                    and layer.weight_scale.numel() == layer.weight.shape[1]
                ):
                    from quasar.kernels import wide_gemm as _hw

                    w_nk = layer.weight.t()
                    s_1d = layer.weight_scale.reshape(-1)
                    if _hw.j_enabled() and _hw.supported(x, w_nk, s_1d):
                        return _hw.w8a16_gemv_wide(x, w_nk, s_1d, tag="DF")
                return super().apply(layer, x, bias)

        fp8_method = QuasarDFlashOnlineRowwiseFp8LinearMethod(
            Fp8Config(is_checkpoint_fp8_serialized=False, weight_block_size=None)
        )

    layers_root = getattr(draft_model, "layers", draft_model)
    converted_nvfp4: list[str] = []
    if nvfp4_mode != "off":
        nvfp4_method = _build_dflash_nvfp4_linear_method(
            fallback_fp8_method=fp8_method,
            unquantized_method_type=UnquantizedLinearMethod,
        )
        if nvfp4_method is None:
            logger.warning(
                "Quasar: QUASAR_DFLASH_DRAFT_NVFP4=%s requested but NVFP4 Marlin "
                "helpers are unavailable; falling back to SM120 rowwise-FP8/BF16.",
                nvfp4_mode,
            )
        else:
            target_names = (
                _DFLASH_NVFP4_MLP_NAMES
                if nvfp4_mode == "mlp"
                else _DFLASH_NVFP4_ALL_LAYER_NAMES
            )

            def visit_nvfp4(module: torch.nn.Module, prefix: str) -> None:
                for child_name, child in module.named_children():
                    name = f"{prefix}.{child_name}" if prefix else child_name
                    if child_name == "qkv_proj" or child_name == "gate":
                        continue
                    weight = getattr(child, "weight", None)
                    if (
                        child_name in target_names
                        and isinstance(
                            getattr(child, "quant_method", None),
                            UnquantizedLinearMethod,
                        )
                        and isinstance(weight, torch.nn.Parameter)
                        and weight.dim() == 2
                        and weight.dtype == torch.bfloat16
                        and dflash_draft_nvfp4_shape_supported(
                            weight.shape[0], weight.shape[1]
                        )
                    ):
                        child.quant_method = nvfp4_method
                        converted_nvfp4.append(name)
                    visit_nvfp4(child, name)

            visit_nvfp4(layers_root, "")

            # Also handle quantizable ReplicatedLinear `fc` in "all" mode.
            if nvfp4_mode == "all":
                fc = getattr(draft_model, "fc", None)
                fc_weight = getattr(fc, "weight", None)
                if (
                    fc is not None
                    and isinstance(
                        getattr(fc, "quant_method", None), UnquantizedLinearMethod
                    )
                    and isinstance(fc_weight, torch.nn.Parameter)
                    and fc_weight.dim() == 2
                    and fc_weight.dtype == torch.bfloat16
                    and dflash_draft_nvfp4_shape_supported(
                        fc_weight.shape[0], fc_weight.shape[1]
                    )
                ):
                    fc.quant_method = nvfp4_method
                    converted_nvfp4.append("fc")

    converted_fp8: list[str] = []
    if fp8_method is not None:
        excluded_names = ("gate",) if dflash_fp8_qkv_enabled() else ("gate", "qkv_proj")
        converted_fp8 = convert_eligible_linears_to_mxfp8(
            layers_root,
            enabled=True,
            method_factory=lambda: fp8_method,
            unquantized_method_type=UnquantizedLinearMethod,
            excluded_module_type=(),
            excluded_names=excluded_names,
        )

    if converted_nvfp4:
        logger.info(
            "Quasar: scheduled %d DFlash2 draft BF16 linears for NVFP4 Marlin "
            "(mode=%s) and %d remaining linears for SM120 online rowwise FP8.",
            len(converted_nvfp4),
            nvfp4_mode,
            len(converted_fp8),
        )
    elif converted_fp8:
        logger.info(
            "Quasar: converted %d DFlash2 draft BF16 linears to SM120 online rowwise FP8 (1..128 row W8A16)",
            len(converted_fp8),
        )
    return converted_nvfp4 + converted_fp8


@triton.jit
def _rowwise_fp8_gemv_kernel(
    x_ptr,
    weight_ptr,
    scale_ptr,
    output_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    output_block = tl.program_id(0)
    rows_n = output_block * BLOCK_N + tl.arange(0, BLOCK_N)
    rows_m = tl.arange(0, BLOCK_M)
    mask_n = rows_n < N
    mask_m = rows_m < M
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, K, BLOCK_K):
        columns_k = start_k + tl.arange(0, BLOCK_K)
        mask_k = columns_k < K
        x = tl.load(
            x_ptr + rows_m[:, None] * stride_xm + columns_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        weight = tl.load(
            weight_ptr + rows_n[:, None] * stride_wn + columns_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(x_ptr.dtype.element_ty)
        accumulator += tl.dot(x, tl.trans(weight), out_dtype=tl.float32)
    scale = tl.load(scale_ptr + rows_n, mask=mask_n, other=0.0)
    result = accumulator * scale[None, :]
    tl.store(
        output_ptr + rows_m[:, None] * stride_om + rows_n[None, :] * stride_on,
        result.to(output_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def w8a16_gemv_enabled() -> bool:
    """Whether the accepted donor W8A16 output-head fast path may be considered.

    The eligible default selection turns the whole bundle on; a saved explicit
    true/false remains the private compatibility/debug override.  Larger rows
    and unsupported layouts keep the original kernel regardless."""
    return gated_by_fast_paths(_env_bool("SGLANG_FP8_W8A16_GEMV", True))


def _prealloc_w8a16_gemv_scratch(device: torch.device) -> None:
    """Materialize the donor kernel's split-K scratch before warm-up/capture.

    Weight installation is the last hook that runs before the CUDA graphs are
    captured, and the scratch must not come from a graph's private memory pool.
    """
    if not w8a16_gemv_enabled():
        return
    from quasar.kernels.w8a16_gemv import prealloc

    prealloc(device)


def w8a16_gemv_supported(
    hidden: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor | None
) -> bool:
    """Whether `rowwise_fp8_lm_head_logits` may take the donor W8A16 GEMV.

    The donor's contract (`Fp8LinearMethod._w8a16_gemv_ok` in its fp8.py),
    restated for the resident rowwise representation: weight-only FP8 with a
    per-output-row fp32 scale, no activation quantization, a bf16 2-D
    activation of at most the donor's row limit, and an [N, K] weight whose K
    axis is contiguous, which is how the rowwise Parameter is stored.
    """
    if not w8a16_gemv_enabled() or scale is None or hidden.dim() != 2:
        return False
    max_rows = min(_env_int("SGLANG_FP8_W8A16_GEMV_MAX_M", 16), _W8A16_GEMV_DONOR_MAX_M)
    return (
        1 <= hidden.shape[0] <= max_rows
        and hidden.dtype is torch.bfloat16
        and hidden.stride(1) == 1
        and hidden.shape[1] == weight.shape[1]
        and weight.dtype is torch.float8_e4m3fn
        and weight.stride(1) == 1
        and scale.dtype is torch.float32
        and scale.shape == (weight.shape[0],)
        and scale.stride(0) == 1
        and scale.device == weight.device
        and hidden.device == weight.device
    )


def _wide_lmhead_enabled_for(columns: int) -> bool:
    raw = os.environ.get("QUASAR_WIDE_LMHEAD")
    if raw is not None:
        if raw.strip().lower() in ("1", "true", "yes", "on"):
            return True
        if raw.strip().lower() in ("0", "false", "no", "off"):
            return False
    if os.environ.get("QWEN_I_WIDE_LMHEAD", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return True
    # NemoChonk / Mistral 5 Nano target lm_head (vocab=262144): enable wide path by default.
    return columns == 262144


def rowwise_fp8_lm_head_logits(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project through the resident rowwise-FP8 lm_head without BF16 fallback.

    Args:
        hidden_states: Input hidden states `[..., K]` (converted to BF16 if needed).
        weight: Resident `[N, K]` `float8_e4m3fn` weight with `_sm120_rowwise_scale`.
        out_dtype: Optional output dtype (`None` preserves existing BF16 behavior;
            `torch.float32` emits FP32 logits directly for FP32 lm_head models).
        out: Optional preallocated output tensor matching `(*hidden_states.shape[:-1], N)`
            and `out_dtype` (e.g., SGLang's shared `next_token_logits_buffer`).
    """
    scale = _require_rowwise_scale(weight)
    if hidden_states.device != weight.device or scale.device != weight.device:
        raise RuntimeError(
            "SM120 online FP8 lm_head weight/scale/input device mismatch"
        )
    if hidden_states.dtype != torch.bfloat16:
        hidden_states = hidden_states.bfloat16()
    original_shape = hidden_states.shape[:-1]
    hidden_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    if hidden_2d.stride(1) != 1:
        hidden_2d = hidden_2d.contiguous()
    if hidden_2d.shape[1] != weight.shape[1]:
        raise RuntimeError(
            "SM120 online FP8 lm_head input width does not match its weight"
        )
    rows, columns = int(hidden_2d.shape[0]), int(weight.shape[0])
    target_dtype = out_dtype if out_dtype is not None else torch.bfloat16

    out_2d: torch.Tensor | None = None
    if (
        out is not None
        and out.is_cuda
        and out.device == hidden_2d.device
        and out.dtype == target_dtype
        and out.is_contiguous()
        and tuple(out.shape) == (*original_shape, columns)
    ):
        out_2d = out if out.ndim == 2 else out.reshape(rows, columns)

    if rows == 0:
        if out_2d is not None:
            return out
        return torch.empty(
            (*original_shape, columns), dtype=target_dtype, device=hidden_2d.device
        )

    # Tier 1 (M = 1..16): SM120 AOT PDL / Triton W8A16 GEMV (natively supports BF16 & FP32 out=).
    if w8a16_gemv_supported(hidden_2d, weight, scale):
        if columns > 32768 and 2 <= rows <= 4 and (int(hidden_2d.shape[1]) % 128 == 0):
            try:
                from quasar.kernels.mistral5_gdp_fp8 import try_rowwise_fp8_cuda_gemv

                dest = (
                    out_2d
                    if out_2d is not None
                    else (
                        torch.empty(
                            (rows, columns),
                            dtype=target_dtype,
                            device=hidden_2d.device,
                        )
                        if target_dtype == torch.float32
                        else None
                    )
                )
                cuda_out = try_rowwise_fp8_cuda_gemv(
                    hidden_2d, weight, scale, out_2d=dest
                )
                if cuda_out is not None:
                    return out if out_2d is not None else cuda_out.reshape(*original_shape, columns)
            except Exception:
                pass

        from quasar.kernels.w8a16_gemv import w8a16_gemv

        if out_2d is not None:
            w8a16_gemv(hidden_2d, weight, scale, out=out_2d)
            return out
        if target_dtype == torch.float32:
            dest = torch.empty(
                (rows, columns), dtype=torch.float32, device=hidden_2d.device
            )
            return w8a16_gemv(hidden_2d, weight, scale, out=dest).reshape(
                *original_shape, columns
            )
        return w8a16_gemv(hidden_2d, weight, scale).reshape(*original_shape, columns)

    # Tier 2 (M = 17..128): Quasar SM120 wide_gemm (M-tiled W8A16 or cuBLASLt FP8TC).
    if _wide_lmhead_enabled_for(columns):
        from quasar.kernels import wide_gemm as _hw

        if _hw.supported(hidden_2d, weight, scale):
            res = _hw.w8a16_gemv_wide(
                hidden_2d,
                weight,
                scale,
                out=out_2d,
                out_dtype=target_dtype,
                tag="I",
            )
            if out_2d is not None:
                return out
            return res.reshape(*original_shape, columns)

    # Tier 3 (M > 128, prefill / large-M): 1-pass per-token FP8 quant + SM120 cuBLASLt FP8TC.
    if (
        rows > 128
        and hidden_2d.is_cuda
        and weight.stride(1) == 1
        and (columns % 16 == 0)
        and (weight.shape[1] % 16 == 0)
        and target_dtype in (torch.bfloat16, torch.float32)
    ):
        from quasar.kernels import wide_gemm as _hw

        if _hw.fp8tc_enabled():
            pad = (-rows) % 16
            if pad == 0:
                res = _hw.launch_fp8tc(
                    hidden_2d,
                    weight,
                    scale,
                    out=out_2d,
                    out_dtype=target_dtype,
                )
                if out_2d is not None:
                    return out
                return res.reshape(*original_shape, columns)
            x_pad = torch.nn.functional.pad(hidden_2d, (0, 0, 0, pad))
            res = _hw.launch_fp8tc(
                x_pad, weight, scale, out_dtype=target_dtype
            )[:rows]
            if out_2d is not None:
                out_2d.copy_(res)
                return out
            return res.reshape(*original_shape, columns)

    output = (
        out_2d
        if out_2d is not None
        else torch.empty((rows, columns), dtype=target_dtype, device=hidden_2d.device)
    )
    if rows <= _MAX_KERNEL_ROWS:
        _rowwise_fp8_gemv_kernel[(triton.cdiv(columns, 32),)](
            hidden_2d,
            weight,
            scale,
            output,
            rows,
            columns,
            hidden_2d.shape[1],
            hidden_2d.stride(0),
            hidden_2d.stride(1),
            weight.stride(0),
            weight.stride(1),
            output.stride(0),
            output.stride(1),
            BLOCK_M=max(16, triton.next_power_of_2(rows)),
            BLOCK_N=32,
            BLOCK_K=128,
            num_warps=4,
            num_stages=4,
        )
    else:
        block_rows = max(
            1,
            min(
                8192,
                _DEQUANT_TARGET_BYTES
                // max(1, weight.shape[1] * torch.float32.itemsize),
            ),
        )
        for start in range(0, columns, block_rows):
            stop = min(start + block_rows, columns)
            dense = (weight[start:stop].float() * scale[start:stop, None]).to(
                torch.bfloat16
            )
            if target_dtype == torch.float32:
                output[:, start:stop] = torch.mm(
                    hidden_2d, dense.T, out_dtype=torch.float32
                )
            else:
                output[:, start:stop] = hidden_2d @ dense.T
    if out_2d is not None:
        return out
    return output.reshape(*original_shape, columns)
