"""Quasar SM120 native gated NVFP4 MoE dispatch (qf_moe<8> + qf_moe_tc).

First-class direct hook called from SGLang's `flashinfer_cutlass.py` right beside
upstream `sm120_nvfp4_moe` (which handles non-gated ReLU^2 models only):
  - qf_moe<8>  (nvfp4_moe_decode):    single-kernel DP4A W4A4 decode, fastest at T=1..8 for (2048, 512, 8)
  - qf_moe_tc  (nvfp4_moe_tc_decode): generalized SM120 mxf4nvf4.block_scale Tensor Core (fused G1+SwiGLU+Quant2!)
                                      (H % 128 == 0, I % 64 == 0, 1 <= top_k <= 32, 1 <= E <= 1024,
                                       including TP > 1 sharded intermediate sizes, 100.0% bit-exact to CUTLASS)
  - T > 64     -> returns None (falls through to FlashInfer CUTLASS / B12x for prefill)
"""
from __future__ import annotations

import glob
import importlib.util
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_TRIED = False
_PREALLOC_DP4A_DONE = False
_PREALLOC_TC_CAP: tuple[int, int, int, int, int] | None = None
_PREALLOC_TRANSPOSED_CAP: tuple[int, int, int, int, int] | None = None
_PREALLOC_ZEN_CAP: tuple[int, int, int, int, int, int, bool] | None = None
_NVFP4_TRANSPOSED_MOD = None
_NVFP4_TRANSPOSED_TRIED = False
_PERSISTENT_HC_MOD = None
_PERSISTENT_HC_TRIED = False
_PERSISTENT_HC_PREALLOC_DEVS: set[int] = set()
_PERSISTENT_HC_SHARED_LOGGED: bool = False
_CSF_FW4_TC_LOGGED: bool = False
_ZEN_LOGGED_SHAPES: set[tuple[int, int, int, int]] = set()
_SM12X_CACHE: dict[int, bool] = {}
_ZEN_SUPPORTED_HI = frozenset(
    (
        (2048, 512),
        (2048, 256),
        (2560, 640),
        (2560, 320),
        (3072, 640),
        (3072, 768),
        (3072, 1024),
        (3072, 384),
        (3072, 512),
        (4096, 640),
        (4096, 768),
        (4096, 1024),
    )
)
_ZEN_MAX_E = 1024
_ZEN_MAX_TOPK = 16


def _zen_shape_supported(E: int, top_k: int, H: int, I: int) -> bool:
    return (
        1 <= E <= _ZEN_MAX_E
        and 1 <= top_k <= _ZEN_MAX_TOPK
        and (H, I) in _ZEN_SUPPORTED_HI
    )
_STAGED_SHARED_GATE: tuple[torch.Tensor, torch.Tensor, Optional[torch.cuda.Event]] | None = None
_STAGED_SHARED_CONSUMED: bool = False
_EXT_HAS_SHARED_FUSE: bool | None = None
_EXT_HAS_ZEN_SHARED_FUSE: bool | None = None
_EXT_HAS_ZEN_DEFER_DOWNSTREAM: bool | None = None
_ZEN_DEFER_SHARED_ARMED: bool = False
_DEFERRED_SHARED_DOWNSTREAM: tuple[torch.Tensor, torch.Tensor] | None = None
_ZEN_SHARED_G_BUF: dict[int, torch.Tensor] = {}


def fused_shared_gate_enabled() -> bool:
    return os.environ.get("QUASAR_MOE_FUSED_SHARED_GATE", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def zen_prefill_shared_gate_enabled() -> bool:
    return os.environ.get("QUASAR_ZEN_PREFILL_SHARED_GATE", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def zen_defer_shared_downstream_enabled() -> bool:
    return os.environ.get("QUASAR_ZEN_DEFER_SHARED_DOWNSTREAM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def arm_zen_defer_shared_downstream(armed: bool) -> None:
    """Arm/disarm deferred shared_out downstream fusion into hc_norm_mix_prefill K1."""
    global _ZEN_DEFER_SHARED_ARMED
    _ZEN_DEFER_SHARED_ARMED = bool(armed) and zen_defer_shared_downstream_enabled()


def pop_deferred_shared_downstream() -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return and clear deferred (shared_out, shared_g) produced by ZenMoE K1."""
    global _DEFERRED_SHARED_DOWNSTREAM
    val = _DEFERRED_SHARED_DOWNSTREAM
    _DEFERRED_SHARED_DOWNSTREAM = None
    return val


def _ensure_zen_shared_g_buf(device: torch.device, min_t: int) -> Optional[torch.Tensor]:
    dev_idx = device.index if device.index is not None else 0
    buf = _ZEN_SHARED_G_BUF.get(dev_idx)
    if buf is not None and buf.numel() >= min_t:
        return buf
    if torch.cuda.is_current_stream_capturing():
        return None
    cap = max(int(min_t), 8192, int(buf.numel()) if buf is not None else 0)
    buf = torch.empty((cap,), dtype=torch.float32, device=device)
    _ZEN_SHARED_G_BUF[dev_idx] = buf
    return buf


def stage_shared_gate_add(
    shared_out: torch.Tensor,
    gate_weight: torch.Tensor,
    event: Optional[torch.cuda.Event] = None,
) -> None:
    """Stage (shared_out, gate_weight, event) for fusion into Quasar MoE."""
    global _STAGED_SHARED_GATE, _STAGED_SHARED_CONSUMED
    _STAGED_SHARED_CONSUMED = False
    if not fused_shared_gate_enabled():
        _STAGED_SHARED_GATE = None
        return
    _STAGED_SHARED_GATE = (shared_out, gate_weight, event)


def consume_staged_shared_gate_add() -> bool:
    """Clear staged shared-expert add state and return True iff Quasar MoE fused it."""
    global _STAGED_SHARED_GATE, _STAGED_SHARED_CONSUMED
    consumed = _STAGED_SHARED_CONSUMED
    _STAGED_SHARED_GATE = None
    _STAGED_SHARED_CONSUMED = False
    return consumed


def _is_sm12x(device: torch.device) -> bool:
    idx = device.index if device.index is not None else 0
    cached = _SM12X_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        maj, mn = torch.cuda.get_device_capability(device)
        ok = (maj == 12) and (mn in (0, 1))
    except Exception:
        ok = False
    _SM12X_CACHE[idx] = ok
    return ok


def enabled() -> bool:
    val = os.environ.get("QUASAR_MOE", os.environ.get("QFUSE_MOE_TC", "1"))
    return val.lower() in ("1", "true", "yes", "on")


def moe_nvfp4_transposed_enabled() -> bool:
    return os.environ.get("QUASAR_MOE_NVFP4_TRANSPOSED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _transposed_nvfp4_shape_eligible(H: int, I: int) -> bool:
    """Selective SM120 transposed m16n8k64 NVFP4 decode MoE shape gate.

    Cold-L2 RTX PRO 6000 benchmarks prove transposed m16n8k64 beats qf_moe_tc on
    Agent-Venus (H=2560, I=640, E=512, K=10) at M=16..32 (-6.1 to -16.3 us/layer,
    cos=0.9996, zero extra weight VRAM), while qf_moe DP4A still wins M<=5 and
    qf_moe_tc still wins Qwen4 (H=2048, I=512) and Venus M=6..15, 33..128.
    """
    return H >= 2560 and (H % 256) == 0 and I >= 640 and (I % 128) == 0


def _load_nvfp4_transposed_mod():
    global _NVFP4_TRANSPOSED_MOD, _NVFP4_TRANSPOSED_TRIED
    if _NVFP4_TRANSPOSED_TRIED:
        return _NVFP4_TRANSPOSED_MOD
    _NVFP4_TRANSPOSED_TRIED = True
    try:
        from quasar.kernels import nvfp4_decode_tc_sm120 as mod

        _NVFP4_TRANSPOSED_MOD = mod
    except Exception:
        _NVFP4_TRANSPOSED_MOD = None
    return _NVFP4_TRANSPOSED_MOD


def _load_persistent_hc_mod():
    global _PERSISTENT_HC_MOD, _PERSISTENT_HC_TRIED
    if _PERSISTENT_HC_TRIED:
        return _PERSISTENT_HC_MOD
    _PERSISTENT_HC_TRIED = True
    try:
        from quasar.kernels import persistent_decode_sm120 as mod

        _PERSISTENT_HC_MOD = mod
    except Exception:
        _PERSISTENT_HC_MOD = None
    return _PERSISTENT_HC_MOD


def persistent_hc_moe_enabled() -> bool:
    """Return True if single-launch SM120 persistent Post-Attn HC NVFP4 MoE is enabled."""
    if not enabled():
        return False
    if os.environ.get("QUASAR_PERSISTENT_HC_MOE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    mod = _load_persistent_hc_mod()
    return mod is not None and mod.persistent_hc_moe_enabled()


def persistent_hc_moe_with_shared_enabled() -> bool:
    """Return True if single-launch SM120 persistent HC NVFP4 MoE + fused Shared Expert is enabled."""
    if not persistent_hc_moe_enabled():
        return False
    if os.environ.get("QUASAR_PERSISTENT_HC_MOE_WITH_SHARED", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    mod = _load_persistent_hc_mod()
    return mod is not None and mod.persistent_hc_moe_with_shared_enabled()


def persistent_hc_moe_is_preallocated(device: torch.device) -> bool:
    """Return True if the per-device persistent HC MoE scratch arena is already allocated."""
    dev_idx = device.index if device.index is not None else 0
    return dev_idx in _PERSISTENT_HC_PREALLOC_DEVS


def resolve_persistent_hc_moe_m_range(
    H: int, I: int, E: int, topk: int
) -> tuple[int, int]:
    """Resolve silicon-proven (min_m, max_m) window for `qf_persistent_hc_moe_sm120`.

    Cold-L2 RTX PRO 6000 benchmarks (5/5 CUDA-Graph bit-exact):
      - Agent-Venus-125B (H=2560, I=640, E=512, K=10): wins at M=8..16
        (1.03x at M=8, 1.23x / -3.14 ms/48L at M=16).
      - Qwen4-35B (H=2048, I=512, E=256, K=8): wins at M=16 (1.04x).
    Override via `QUASAR_PERSISTENT_HC_MOE_MIN_M` / `QUASAR_PERSISTENT_HC_MOE_MAX_M`
    (e.g. `MIN_M=1` once M=1..4 DP4A persistent specialization is active).
    """
    shape = (int(H), int(I), int(E), int(topk))
    if shape == (2560, 640, 512, 10):
        default_min, default_max = 8, 16
    elif shape == (2048, 512, 256, 8):
        default_min, default_max = 16, 32
    else:
        return 1, 0

    raw_min = os.environ.get("QUASAR_PERSISTENT_HC_MOE_MIN_M", "").strip().lower()
    raw_max = os.environ.get("QUASAR_PERSISTENT_HC_MOE_MAX_M", "").strip().lower()
    try:
        min_m = int(raw_min) if raw_min and raw_min != "auto" else default_min
    except ValueError:
        min_m = default_min
    try:
        max_m = int(raw_max) if raw_max and raw_max != "auto" else default_max
    except ValueError:
        max_m = default_max

    min_m = max(1, min(128, min_m))
    max_m = max(0, min(128, max_m))
    return min_m, max_m


def resolve_persistent_hc_moe_with_shared_m_range(
    H: int, I: int, E: int, topk: int
) -> tuple[int, int]:
    """Resolve silicon-proven (min_m, max_m) window for `qf_persistent_hc_moe_with_shared`.

    Cold-L2 + live RTX PRO 6000 benchmarks (FP32 router parity cos>=0.99995, 5/5 CUDA-Graph bit-exact):
      - Qwen4-35B-A3B (H=2048, I=512, E=256, K=8): wins across M=1..32
        (keeps C1/C2/C4/C8 live wins AND C16=2,556+; TC takes over at M>=33);
        overridable up to 128 via `QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MAX_M`.
      - Agent-Venus-125B (H=2560, I=640, E=512, K=10): wins across M=1..16
        (1.20x at M=1, 1.09-1.13x at M=2..8, 1.30x / -4.18 ms/48L at M=16; qf_moe_tc /
        qf_moe_tc_decode_csf_fw4 wins at M=17..128);
        overridable up to 128 via `QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MAX_M` /
        `QUASAR_PERSISTENT_HC_MOE_MAX_M`.
    Override via `QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MIN_M` /
    `QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MAX_M` (or `QUASAR_PERSISTENT_HC_MOE_MAX_M`).
    """
    shape = (int(H), int(I), int(E), int(topk))
    if shape == (2048, 512, 256, 8):
        default_min, default_max = 1, 32
    elif shape == (2560, 640, 512, 10):
        default_min, default_max = 1, 16
    else:
        return 1, 0
    raw_min = (
        os.environ.get("QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MIN_M", "")
        .strip()
        .lower()
    )
    raw_max = (
        os.environ.get("QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MAX_M", "")
        .strip()
        .lower()
    ) or os.environ.get("QUASAR_PERSISTENT_HC_MOE_MAX_M", "").strip().lower()
    try:
        min_m = int(raw_min) if raw_min and raw_min != "auto" else default_min
    except ValueError:
        min_m = default_min
    try:
        max_m = int(raw_max) if raw_max and raw_max != "auto" else default_max
    except ValueError:
        max_m = default_max

    min_m = max(1, min(128, min_m))
    max_m = max(0, min(128, max_m))
    return min_m, max_m


def _ensure_tc_prealloc(
    like: torch.Tensor, H: int, I: int, topk: int, E: int
) -> bool:
    """Ensure persistent qf_moe_tc workspace is preallocated for `(H, I, topk, E)`."""
    global _PREALLOC_TC_CAP
    ext = _load_ext()
    if ext is None or not hasattr(ext, "nvfp4_moe_tc_prealloc"):
        return False
    dev_idx = like.device.index if like.device.index is not None else 0
    if (
        _PREALLOC_TC_CAP is not None
        and _PREALLOC_TC_CAP[0] == dev_idx
        and _PREALLOC_TC_CAP[1] >= H
        and _PREALLOC_TC_CAP[2] >= I
        and _PREALLOC_TC_CAP[3] >= topk
        and _PREALLOC_TC_CAP[4] >= E
    ):
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    same_dev = _PREALLOC_TC_CAP is not None and _PREALLOC_TC_CAP[0] == dev_idx
    req_h = max(H, _PREALLOC_TC_CAP[1]) if same_dev else H
    req_i = max(I, _PREALLOC_TC_CAP[2]) if same_dev else I
    req_k = max(topk, _PREALLOC_TC_CAP[3]) if same_dev else topk
    req_e = max(E, _PREALLOC_TC_CAP[4]) if same_dev else E
    ext.nvfp4_moe_tc_prealloc(like, req_h, req_i, req_k, req_e)
    _PREALLOC_TC_CAP = (dev_idx, req_h, req_i, req_k, req_e)
    return True


def _is_csf_fw4_16x4(obj) -> bool:
    return (
        obj is not None
        and getattr(obj, "layout", None) == "nvfp4_16x4"
        and hasattr(obj, "slots")
        and hasattr(obj, "overflow_raw")
    )


def maybe_prealloc_qf_moe_tc_for_layer(layer) -> bool:
    """Eagerly preallocate qf_moe_tc workspace for an NVFP4 MoE layer before graph capture."""
    if not enabled() or layer is None:
        return False
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    if (
        not isinstance(w13, torch.Tensor)
        or not isinstance(w2, torch.Tensor)
        or not w13.is_cuda
        or not _is_sm12x(w13.device)
        or w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or w13.ndim != 3
        or w2.ndim != 3
    ):
        return False
    cfg = getattr(layer, "moe_runner_config", None)
    topk = int(getattr(cfg, "top_k", 0) or getattr(layer, "top_k", 0) or 0)
    E = int(w13.shape[0])
    H = int(w2.shape[1])
    I = int(w2.shape[2]) * 2
    if (
        not (1 <= E <= 1024)
        or H < 128
        or (H % 128) != 0
        or I < 64
        or (I % 64) != 0
        or not (1 <= topk <= 32)
    ):
        return False
    return _ensure_tc_prealloc(w13, H, I, topk, E)


def _route_topk_from_gate(
    x_c: torch.Tensor,
    gate_w: torch.Tensor,
    top_k: int,
    score_func: str,
    correction_bias: Optional[torch.Tensor],
    renormalize: bool,
    routed_scaling_factor: float,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """CUDA-Graph-safe BF16 router GEMM + exact FP32 Top-K (softmax / sigmoid)."""
    logits_f32 = torch.nn.functional.linear(x_c, gate_w).float()
    if score_func == "softmax":
        if correction_bias is not None:
            return None
        if renormalize:
            topk_vals, topk_ids = torch.topk(logits_f32, k=top_k, dim=-1, sorted=True)
            topk_weights = torch.softmax(topk_vals, dim=-1)
        else:
            probs = torch.softmax(logits_f32, dim=-1)
            topk_weights, topk_ids = torch.topk(probs, k=top_k, dim=-1, sorted=True)
    elif score_func == "sigmoid":
        scores = torch.sigmoid(logits_f32)
        if correction_bias is not None:
            if (
                not correction_bias.is_cuda
                or correction_bias.device != x_c.device
                or correction_bias.numel() != int(gate_w.shape[0])
            ):
                return None
            choice = scores + correction_bias.reshape(1, -1).to(dtype=torch.float32)
            _, topk_ids = torch.topk(choice, k=top_k, dim=-1, sorted=True)
            topk_weights = scores.gather(1, topk_ids)
        else:
            topk_weights, topk_ids = torch.topk(scores, k=top_k, dim=-1, sorted=True)
        if renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    else:
        return None
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * float(routed_scaling_factor)
    return topk_ids.to(torch.int32).contiguous(), topk_weights.to(torch.float32).contiguous()


def _dispatch_qf_moe_tc_csf_fw4(
    ext,
    x_c: torch.Tensor,
    ids_i32: torch.Tensor,
    w_f32: torch.Tensor,
    w13: torch.Tensor,
    csf_w13,
    g1_alpha: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    csf_w2,
    g2_alpha: torch.Tensor,
    a2_gscale: torch.Tensor,
) -> torch.Tensor:
    """Invoke `qf_moe_tc_decode_csf_fw4` with optional staged shared-expert gate-add."""
    global _STAGED_SHARED_GATE, _STAGED_SHARED_CONSUMED, _CSF_FW4_TC_LOGGED
    T, H = int(x_c.shape[0]), int(x_c.shape[1])
    staged = _STAGED_SHARED_GATE
    if staged is not None:
        so, sgw, sev = staged
        if (
            so is not None
            and sgw is not None
            and so.is_cuda
            and sgw.is_cuda
            and so.device == x_c.device
            and sgw.device == x_c.device
            and so.dtype == torch.bfloat16
            and sgw.dtype == torch.bfloat16
            and so.dim() == 2
            and so.shape[0] == T
            and so.shape[1] == H
            and sgw.numel() == H
        ):
            if not _CSF_FW4_TC_LOGGED:
                _CSF_FW4_TC_LOGGED = True
                logger.info(
                    "Quasar: zero-scratch inline CSF-FW4 qf_moe_tc_decode active "
                    "(first=(M=%d, H=%d, I=%d, E=%d, K=%d), fused_shared_gate=True)",
                    T,
                    H,
                    int(w2.shape[2]) * 2,
                    int(w13.shape[0]),
                    int(ids_i32.shape[1]),
                )
            so_c = so.contiguous()
            sgw_c = sgw.contiguous()
            if sev is not None and so_c is not so:
                so_c.record_stream(torch.cuda.current_stream())
            ev_handle = int(sev.cuda_event) if sev is not None else 0
            out_t = ext.qf_moe_tc_decode_csf_fw4(
                x_c,
                ids_i32,
                w_f32,
                w13,
                csf_w13.slots,
                csf_w13.overflow_raw,
                g1_alpha,
                a1_gscale,
                w2,
                csf_w2.slots,
                csf_w2.overflow_raw,
                g2_alpha,
                a2_gscale,
                True,
                so_c,
                sgw_c,
                ev_handle,
            )
            _STAGED_SHARED_CONSUMED = True
            _STAGED_SHARED_GATE = None
            return out_t
    if not _CSF_FW4_TC_LOGGED:
        _CSF_FW4_TC_LOGGED = True
        logger.info(
            "Quasar: zero-scratch inline CSF-FW4 qf_moe_tc_decode active "
            "(first=(M=%d, H=%d, I=%d, E=%d, K=%d), fused_shared_gate=False)",
            T,
            H,
            int(w2.shape[2]) * 2,
            int(w13.shape[0]),
            int(ids_i32.shape[1]),
        )
    return ext.qf_moe_tc_decode_csf_fw4(
        x_c,
        ids_i32,
        w_f32,
        w13,
        csf_w13.slots,
        csf_w13.overflow_raw,
        g1_alpha,
        a1_gscale,
        w2,
        csf_w2.slots,
        csf_w2.overflow_raw,
        g2_alpha,
        a2_gscale,
    )


def maybe_prealloc_persistent_hc_moe(
    like: torch.Tensor,
    *,
    H: int,
    I: int,
    E: int,
    topk: int,
) -> bool:
    """Preallocate tiny (~2.28 MiB) L2-pinned workspace for persistent HC MoE before capture."""
    if (
        not isinstance(like, torch.Tensor)
        or not like.is_cuda
        or not _is_sm12x(like.device)
        or not persistent_hc_moe_enabled()
    ):
        return False
    b_min, b_max = resolve_persistent_hc_moe_m_range(H, I, E, topk)
    s_min, s_max = resolve_persistent_hc_moe_with_shared_m_range(H, I, E, topk)
    base_ok = b_max >= b_min
    shared_ok = persistent_hc_moe_with_shared_enabled() and (s_max >= s_min)
    if not base_ok and not shared_ok:
        return False
    max_m = max(b_max if base_ok else 0, s_max if shared_ok else 0)
    dev_idx = like.device.index if like.device.index is not None else 0
    if (
        H >= 128
        and (H % 128) == 0
        and I >= 64
        and (I % 64) == 0
        and 1 <= topk <= 32
        and 1 <= E <= 1024
    ):
        _ensure_tc_prealloc(like, H, I, topk, E)
    if dev_idx in _PERSISTENT_HC_PREALLOC_DEVS:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    mod = _load_persistent_hc_mod()
    if mod is None:
        return False
    ok = mod.persistent_hc_moe_prealloc(
        like, max_m=max_m, max_h=H, max_i=I, max_e=E, max_topk=topk
    )
    if ok:
        _PERSISTENT_HC_PREALLOC_DEVS.add(dev_idx)
    return ok


def _extract_nvfp4_experts_csf_tensors(
    experts, device: torch.device
) -> Optional[
    tuple[
        torch.Tensor,
        object,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        object,
        torch.Tensor,
        torch.Tensor,
        str,
    ]
]:
    """Validate and extract resident NVFP4 weights + 16x4 CSF-FW4/v1 compressed scales."""
    csf_w13 = getattr(experts, "_quasar_csf_w13_sf", None)
    csf_w2 = getattr(experts, "_quasar_csf_w2_sf", None)
    if csf_w13 is None or csf_w2 is None:
        return None
    if getattr(csf_w13, "layout", None) != "nvfp4_16x4" or getattr(csf_w2, "layout", None) != "nvfp4_16x4":
        return None
    if getattr(experts, "is_draft", False):
        return None
    if getattr(experts, "moe_tp_size", 1) != 1 or getattr(experts, "moe_ep_size", 1) != 1:
        return None

    cfg = getattr(experts, "moe_runner_config", None)
    if (
        cfg is None
        or cfg.activation != "silu"
        or not cfg.is_gated
        or cfg.no_combine
        or cfg.apply_router_weight_on_input
        or cfg.gemm1_clamp_limit is not None
        or cfg.swiglu_limit is not None
    ):
        return None

    slot = getattr(experts, "_nvfp4_layout_slot", None)
    if slot is not None and slot[0].is_pair:
        return None

    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    g1_alpha = getattr(experts, "g1_alphas", None)
    g2_alpha = getattr(experts, "g2_alphas", None)
    a1_gscale = getattr(experts, "w13_input_scale_quant", None)
    a2_gscale = getattr(experts, "w2_input_scale_quant", None)
    if (
        w13 is None
        or w2 is None
        or g1_alpha is None
        or g2_alpha is None
        or a1_gscale is None
        or a2_gscale is None
        or not w13.is_cuda
        or not w2.is_cuda
        or not g1_alpha.is_cuda
        or not g2_alpha.is_cuda
        or not a1_gscale.is_cuda
        or not a2_gscale.is_cuda
        or w13.device != device
        or w2.device != device
        or g1_alpha.device != device
        or g2_alpha.device != device
        or a1_gscale.device != device
        or a2_gscale.device != device
        or w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or w13.ndim != 3
        or w2.ndim != 3
        or not w13.is_contiguous()
        or not w2.is_contiguous()
        or g1_alpha.dtype != torch.float32
        or g2_alpha.dtype != torch.float32
        or a1_gscale.dtype != torch.float32
        or a2_gscale.dtype != torch.float32
        or not g1_alpha.is_contiguous()
        or not g2_alpha.is_contiguous()
        or not a1_gscale.is_contiguous()
        or not a2_gscale.is_contiguous()
    ):
        return None
    E = int(w13.shape[0])
    if (
        g1_alpha.numel() != E
        or g2_alpha.numel() != E
        or a1_gscale.numel() not in (1, E)
        or a2_gscale.numel() not in (1, E)
    ):
        return None

    if hasattr(csf_w13, "slots") and hasattr(csf_w2, "slots"):
        codec = "fw4"
        if (
            not hasattr(csf_w13, "overflow_raw")
            or not hasattr(csf_w2, "overflow_raw")
            or not csf_w13.slots.is_cuda
            or not csf_w2.slots.is_cuda
            or not csf_w13.overflow_raw.is_cuda
            or not csf_w2.overflow_raw.is_cuda
            or csf_w13.slots.device != device
            or csf_w2.slots.device != device
            or csf_w13.overflow_raw.device != device
            or csf_w2.overflow_raw.device != device
            or not csf_w13.slots.is_contiguous()
            or not csf_w2.slots.is_contiguous()
            or not csf_w13.overflow_raw.is_contiguous()
            or not csf_w2.overflow_raw.is_contiguous()
        ):
            return None
    elif hasattr(csf_w13, "payload") and hasattr(csf_w2, "payload"):
        codec = "v1"
        if (
            not csf_w13.payload.is_cuda
            or not csf_w2.payload.is_cuda
            or csf_w13.payload.device != device
            or csf_w2.payload.device != device
        ):
            return None
    else:
        return None
    return w13, csf_w13, g1_alpha, a1_gscale, w2, csf_w2, g2_alpha, a2_gscale, codec


def _extract_nvfp4_experts_tensors(
    experts, device: torch.device
) -> Optional[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    """Validate and extract resident FlashInfer CUTLASS NVFP4 routed-expert tensors."""
    # Skip when CSF scale compression is active on this layer (requires topk_ids before MoE).
    if getattr(experts, "_quasar_csf_w13_sf", None) is not None:
        return None
    if getattr(experts, "is_draft", False):
        return None
    if getattr(experts, "moe_tp_size", 1) != 1 or getattr(experts, "moe_ep_size", 1) != 1:
        return None

    cfg = getattr(experts, "moe_runner_config", None)
    if (
        cfg is None
        or cfg.activation != "silu"
        or not cfg.is_gated
        or cfg.no_combine
        or cfg.apply_router_weight_on_input
        or cfg.gemm1_clamp_limit is not None
        or cfg.swiglu_limit is not None
    ):
        return None

    slot = getattr(experts, "_nvfp4_layout_slot", None)
    if slot is not None and slot[0].is_pair:
        return None

    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    w13_sf = getattr(experts, "w13_blockscale_swizzled", None)
    w2_sf = getattr(experts, "w2_blockscale_swizzled", None)
    if w13_sf is None or w2_sf is None:
        # CompressedTensorsW4A4Nvfp4MoE swizzles w13_weight_scale / w2_weight_scale in-place
        # (and loads W13 in [up; gate] CUTLASS order when not TRT-LLM).
        qm_scheme = getattr(getattr(experts, "quant_method", None), "scheme", None)
        if (
            qm_scheme is not None
            and type(qm_scheme).__name__ == "CompressedTensorsW4A4Nvfp4MoE"
            and not getattr(qm_scheme, "use_flashinfer_trtllm", False)
        ):
            w13_sf = getattr(experts, "w13_weight_scale", None)
            w2_sf = getattr(experts, "w2_weight_scale", None)
    g1_alpha = getattr(experts, "g1_alphas", None)
    g2_alpha = getattr(experts, "g2_alphas", None)
    a1_gscale = getattr(experts, "w13_input_scale_quant", None)
    a2_gscale = getattr(experts, "w2_input_scale_quant", None)
    if (
        w13 is None
        or w2 is None
        or w13_sf is None
        or w2_sf is None
        or g1_alpha is None
        or g2_alpha is None
        or a1_gscale is None
        or a2_gscale is None
        or not w13.is_cuda
        or not w2.is_cuda
        or not w13_sf.is_cuda
        or not w2_sf.is_cuda
        or not g1_alpha.is_cuda
        or not g2_alpha.is_cuda
        or not a1_gscale.is_cuda
        or not a2_gscale.is_cuda
        or w13.device != device
        or w2.device != device
        or w13_sf.device != device
        or w2_sf.device != device
        or g1_alpha.device != device
        or g2_alpha.device != device
        or a1_gscale.device != device
        or a2_gscale.device != device
        or w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or w13.ndim != 3
        or w2.ndim != 3
        or not w13.is_contiguous()
        or not w2.is_contiguous()
        or not w13_sf.is_contiguous()
        or not w2_sf.is_contiguous()
        or w13_sf.element_size() != 1
        or w2_sf.element_size() != 1
        or g1_alpha.dtype != torch.float32
        or g2_alpha.dtype != torch.float32
        or a1_gscale.dtype != torch.float32
        or a2_gscale.dtype != torch.float32
        or not g1_alpha.is_contiguous()
        or not g2_alpha.is_contiguous()
        or not a1_gscale.is_contiguous()
        or not a2_gscale.is_contiguous()
    ):
        return None
    E = int(w13.shape[0])
    if (
        g1_alpha.numel() != E
        or g2_alpha.numel() != E
        or a1_gscale.numel() not in (1, E)
        or a2_gscale.numel() not in (1, E)
    ):
        return None
    return w13, w13_sf, g1_alpha, a1_gscale, w2, w2_sf, g2_alpha, a2_gscale


def _extract_shared_linear_weight(
    proj, out_dim: int, in_dim: int, device: torch.device
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Extract zero-copy C-contiguous ``[out_dim, in_dim]`` BF16 or Rowwise-FP8 weight & scale.

    Handles both:
      - Plain BF16 ``UnquantizedLinearMethod`` (C-contiguous ``[N, K]``, ``scale=None``).
      - Online Rowwise-FP8 ``QuasarOnlineRowwiseFp8LinearMethod`` / non-block ``Fp8LinearMethod``:
        ``Fp8LinearMethod.process_weights_after_loading()`` stores ``layer.weight`` Fortran-
        contiguous ``[K, N]`` (``float8_e4m3fn``) with ``layer.weight_scale`` ``(1, N)`` or ``(N,)``
        (``float32``), so ``layer.weight.t()`` is ALREADY zero-copy C-contiguous ``[N, K]`` and
        ``layer.weight_scale.reshape(-1)`` is zero-copy C-contiguous ``[N]``.
    Returns ``None`` for NVFP4, Block-FP8, MXFP8, LoRA, biased, or TP-sharded projections.
    """
    if proj is None:
        return None
    if getattr(proj, "bias", None) is not None:
        return None
    if hasattr(proj, "apply_lora"):
        return None
    if getattr(proj, "tp_size", 1) != 1:
        return None

    w = getattr(proj, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or type(w.data) is not torch.Tensor
        or not w.is_cuda
        or w.device != device
        or w.ndim != 2
    ):
        return None

    qm = getattr(proj, "quant_method", None)
    if w.dtype == torch.bfloat16:
        if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
            return None
        if tuple(w.shape) != (out_dim, in_dim) or not w.is_contiguous():
            return None
        return w, None

    if w.dtype == torch.float8_e4m3fn:
        if (
            qm is None
            or getattr(qm, "block_quant", False)
            or getattr(qm, "use_marlin", False)
            or getattr(qm, "use_mxfp8", False)
            or getattr(proj, "weight_scale_inv", None) is not None
            or getattr(proj, "input_scale", None) is not None
        ):
            return None
        s = getattr(proj, "weight_scale", None)
        if (
            not isinstance(s, torch.Tensor)
            or not s.is_cuda
            or s.device != device
            or s.dtype != torch.float32
            or s.numel() not in (1, out_dim)
        ):
            return None
        # For Qwen4/Venus, (out_dim, in_dim) is (2*I, H) or (H, I) — never square!
        if tuple(w.shape) == (in_dim, out_dim):
            w_nk = w.t()
        elif tuple(w.shape) == (out_dim, in_dim):
            w_nk = w
        else:
            return None
        if not w_nk.is_contiguous():
            return None
        s_1d = s.reshape(-1)
        if not s_1d.is_contiguous():
            return None
        return w_nk, s_1d

    return None


def try_quasar_persistent_hc_moe_with_shared(
    *,
    x: torch.Tensor,
    gate_w: torch.Tensor,
    experts,
    shared_expert,
    shared_expert_gate=None,
    top_k: int,
    score_func: str = "softmax",
    correction_bias: Optional[torch.Tensor] = None,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> Optional[torch.Tensor]:
    """Attempt single-launch GB202 persistent Post-Attn NVFP4 MoE + Fused Shared Expert.

    Fuses Router + Top-K + Quant + SharedGate + Shared Expert (`gate_up + SwiGLU + down`,
    BF16 or Rowwise-FP8) + Routed NVFP4 FC1/SwiGLU/FC2 + Canonical Top-K Sum +
    `sigmoid(shared_gate) * shared_out` add in ONE persistent launch across `M=1..16`,
    eliminating `alt_stream` forks, event syncs, and separate shared-expert kernel launches.
    Returns `None` to fall back cleanly.
    """
    global _PERSISTENT_HC_SHARED_LOGGED
    if (
        not persistent_hc_moe_with_shared_enabled()
        or shared_expert is None
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not _is_sm12x(x.device)
    ):
        return None

    if getattr(shared_expert, "_enable_silu_fp4_quant_fusion", False):
        return None
    act_fn = getattr(shared_expert, "act_fn", None)
    if act_fn is None or type(act_fn).__name__ != "SiluAndMul":
        return None
    gu_proj = getattr(shared_expert, "gate_up_proj", None)
    dn_proj = getattr(shared_expert, "down_proj", None)
    if gu_proj is None or dn_proj is None:
        return None

    csf_mode: Optional[str] = None
    csf_w13 = None
    csf_w2 = None
    ext_tensors = _extract_nvfp4_experts_tensors(experts, x.device)
    if ext_tensors is not None:
        w13, w13_sf, g1_alpha, a1_gscale, w2, w2_sf, g2_alpha, a2_gscale = ext_tensors
    else:
        csf_tensors = _extract_nvfp4_experts_csf_tensors(experts, x.device)
        if csf_tensors is None:
            return None
        w13, csf_w13, g1_alpha, a1_gscale, w2, csf_w2, g2_alpha, a2_gscale, csf_mode = csf_tensors
        ext = _load_ext()
        if csf_mode == "fw4":
            if ext is None or not hasattr(ext, "qf_persistent_hc_moe_with_shared_csf_fw4"):
                return None
        else:
            if (
                os.environ.get("QUASAR_PERSISTENT_HC_MOE_INLINE_CSF_V1", "0").strip().lower()
                not in ("1", "true", "yes", "on")
                or ext is None
                or not hasattr(ext, "qf_persistent_hc_moe_with_shared_csf")
            ):
                return None
        w13_sf = None
        w2_sf = None

    M, H = int(x.shape[0]), int(x.shape[1])
    E = int(w13.shape[0])
    I = int(w2.shape[2]) * 2
    K = int(top_k)

    min_m, max_m = resolve_persistent_hc_moe_with_shared_m_range(H, I, E, K)
    if max_m < min_m:
        return None

    # Eagerly prealloc before CUDA-Graph capture even if first call is M=4096 prefill warmup!
    dev_idx = x.device.index if x.device.index is not None else 0
    if dev_idx not in _PERSISTENT_HC_PREALLOC_DEVS:
        if not maybe_prealloc_persistent_hc_moe(x, H=H, I=I, E=E, topk=K):
            return None

    if M < min_m or M > max_m:
        return None

    if (
        int(w13.shape[1]) != 2 * I
        or int(w13.shape[2]) != H // 2
        or int(w2.shape[0]) != E
        or int(w2.shape[1]) != H
    ):
        return None
    if csf_mode is None:
        if (
            w13_sf.numel() != E * (2 * I) * (H // 16)
            or w2_sf.numel() != E * H * (I // 16)
        ):
            return None
    else:
        if (
            csf_w13.raw_bytes != E * (2 * I) * (H // 16)
            or csf_w2.raw_bytes != E * H * (I // 16)
        ):
            return None

    gu_res = _extract_shared_linear_weight(gu_proj, 2 * I, H, x.device)
    if gu_res is None:
        return None
    dn_res = _extract_shared_linear_weight(dn_proj, H, I, x.device)
    if dn_res is None:
        return None
    sh_gu_w, sh_gu_s = gu_res
    sh_dn_w, sh_dn_s = dn_res
    if (sh_gu_s is not None) != (sh_dn_s is not None):
        return None

    sgw: Optional[torch.Tensor] = None
    if shared_expert_gate is not None:
        if (
            getattr(shared_expert_gate, "bias", None) is not None
            or hasattr(shared_expert_gate, "apply_lora")
        ):
            return None
        sg_qm = getattr(shared_expert_gate, "quant_method", None)
        if sg_qm is not None and type(sg_qm).__name__ != "UnquantizedLinearMethod":
            return None
        sgw_raw = getattr(shared_expert_gate, "weight", None)
        if (
            not isinstance(sgw_raw, torch.Tensor)
            or type(sgw_raw.data) is not torch.Tensor
            or not sgw_raw.is_cuda
            or sgw_raw.device != x.device
            or sgw_raw.dtype != torch.bfloat16
            or sgw_raw.numel() != H
            or not sgw_raw.is_contiguous()
        ):
            return None
        sgw = sgw_raw.reshape(H)

    mod = _load_persistent_hc_mod()
    if mod is None:
        return None

    x_c = x if x.is_contiguous() else x.contiguous()
    if csf_mode is not None:
        if score_func not in ("softmax", "sigmoid"):
            return None
        if (
            not gate_w.is_cuda
            or gate_w.device != x_c.device
            or not gate_w.is_contiguous()
            or gate_w.dtype != torch.bfloat16
            or tuple(gate_w.shape) != (E, H)
        ):
            return None
        if not _PERSISTENT_HC_SHARED_LOGGED:
            _PERSISTENT_HC_SHARED_LOGGED = True
            sh_kind = "rowwise-FP8" if sh_gu_s is not None else "BF16"
            logger.info(
                "Quasar: GB202 persistent HC NVFP4 MoE + fused %s shared expert (inline CSF-%s) active "
                "(first=(M=%d, H=%d, I=%d, E=%d, K=%d), M=%d..%d, pdl=%s)",
                sh_kind,
                csf_mode.upper(),
                M,
                H,
                I,
                E,
                K,
                min_m,
                max_m,
                mod._default_pdl(),
            )
        ext = _load_ext()
        score_id = 0 if score_func == "softmax" else 1
        use_pdl = mod._default_pdl()
        if csf_mode == "fw4":
            return ext.qf_persistent_hc_moe_with_shared_csf_fw4(
                x_c,
                gate_w,
                correction_bias.contiguous() if correction_bias is not None else None,
                w13,
                csf_w13.slots,
                csf_w13.overflow_raw,
                g1_alpha,
                a1_gscale,
                w2,
                csf_w2.slots,
                csf_w2.overflow_raw,
                g2_alpha,
                a2_gscale,
                sh_gu_w,
                sh_gu_s.reshape(-1).contiguous() if sh_gu_s is not None else None,
                sh_dn_w,
                sh_dn_s.reshape(-1).contiguous() if sh_dn_s is not None else None,
                sgw,
                None,
                K,
                score_id,
                bool(renormalize),
                float(routed_scaling_factor),
                use_pdl,
            )
        return ext.qf_persistent_hc_moe_with_shared_csf(
            x_c,
            gate_w,
            correction_bias.contiguous() if correction_bias is not None else None,
            w13,
            csf_w13.payload,
            csf_w13.group_offsets,
            g1_alpha,
            a1_gscale,
            w2,
            csf_w2.payload,
            csf_w2.group_offsets,
            g2_alpha,
            a2_gscale,
            sh_gu_w,
            sh_gu_s.reshape(-1).contiguous() if sh_gu_s is not None else None,
            sh_dn_w,
            sh_dn_s.reshape(-1).contiguous() if sh_dn_s is not None else None,
            sgw,
            None,
            K,
            score_id,
            bool(renormalize),
            float(routed_scaling_factor),
            use_pdl,
        )

    if not mod.can_use_persistent_hc_moe_with_shared(
        x_c,
        gate_w,
        w13,
        w13_sf,
        w2,
        w2_sf,
        sh_gu_w,
        sh_dn_w,
        K,
        shared_gate_up_scale=sh_gu_s,
        shared_down_scale=sh_dn_s,
        shared_gate_w=sgw,
        score_func=score_func,
        max_m=max_m,
    ):
        return None

    if not _PERSISTENT_HC_SHARED_LOGGED:
        _PERSISTENT_HC_SHARED_LOGGED = True
        sh_kind = "rowwise-FP8" if sh_gu_s is not None else "BF16"
        logger.info(
            "Quasar: GB202 persistent HC NVFP4 MoE + fused %s shared expert active "
            "(first=(M=%d, H=%d, I=%d, E=%d, K=%d), M=%d..%d, pdl=%s)",
            sh_kind,
            M,
            H,
            I,
            E,
            K,
            min_m,
            max_m,
            mod._default_pdl(),
        )

    return mod.persistent_hc_moe_with_shared_sm120(
        x_c,
        gate_w,
        w13,
        w13_sf,
        g1_alpha,
        a1_gscale,
        w2,
        w2_sf,
        g2_alpha,
        a2_gscale,
        sh_gu_w,
        sh_dn_w,
        top_k=K,
        correction_bias=correction_bias,
        shared_gate_up_scale=sh_gu_s,
        shared_down_scale=sh_dn_s,
        shared_gate_w=sgw,
        score_func=score_func,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )


def try_quasar_persistent_hc_moe(
    *,
    x: torch.Tensor,
    gate_w: torch.Tensor,
    experts,
    top_k: int,
    score_func: str = "softmax",
    correction_bias: Optional[torch.Tensor] = None,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> Optional[torch.Tensor]:
    """Attempt single-launch GB202 persistent Post-Attn NVFP4 MoE (Router + MoE + SharedGate).

    Consumes resident NVFP4 weights & 128x4 swizzled scales in-place (0 B extra weight VRAM)
    and optionally fuses staged `(shared_out, shared_gate_w, shared_event)` into the canonical
    FP32 Top-K sum epilogue. Returns `None` to fall back cleanly to standard router + experts.
    """
    global _STAGED_SHARED_GATE, _STAGED_SHARED_CONSUMED
    if (
        not persistent_hc_moe_enabled()
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not _is_sm12x(x.device)
    ):
        return None

    csf_mode: Optional[str] = None
    csf_w13 = None
    csf_w2 = None
    ext_tensors = _extract_nvfp4_experts_tensors(experts, x.device)
    if ext_tensors is not None:
        w13, w13_sf, g1_alpha, a1_gscale, w2, w2_sf, g2_alpha, a2_gscale = ext_tensors
    else:
        csf_tensors = _extract_nvfp4_experts_csf_tensors(experts, x.device)
        if csf_tensors is None:
            return None
        w13, csf_w13, g1_alpha, a1_gscale, w2, csf_w2, g2_alpha, a2_gscale, csf_mode = csf_tensors
        ext = _load_ext()
        if csf_mode == "fw4":
            if ext is None or (
                not hasattr(ext, "qf_persistent_hc_moe_csf_fw4")
                and not hasattr(ext, "qf_moe_tc_decode_csf_fw4")
            ):
                return None
        else:
            if (
                os.environ.get("QUASAR_PERSISTENT_HC_MOE_INLINE_CSF_V1", "0").strip().lower()
                not in ("1", "true", "yes", "on")
                or ext is None
                or not hasattr(ext, "qf_persistent_hc_moe_csf")
            ):
                return None
        w13_sf = None
        w2_sf = None

    M, H = int(x.shape[0]), int(x.shape[1])
    E = int(w13.shape[0])
    I = int(w2.shape[2]) * 2
    K = int(top_k)

    # Prealloc before graph capture even on M=1 warmup calls so M=8..16 graph captures succeed!
    min_m, max_m = resolve_persistent_hc_moe_m_range(H, I, E, K)
    if max_m < min_m:
        return None
    dev_idx = x.device.index if x.device.index is not None else 0
    if dev_idx not in _PERSISTENT_HC_PREALLOC_DEVS:
        if not maybe_prealloc_persistent_hc_moe(x, H=H, I=I, E=E, topk=K):
            return None

    # For M outside the persistent HC window (e.g. M=17..128 on Agent-Venus-125B), return None
    # so Qwen2MoeSparseMoeBlock._forward_router_experts runs its fast fused router+topk
    # (_quasar_fused_router_topk_output for M<=32 or _pdl_router_fn + fused topk for M=33..128)
    # and dispatches directly to zero-scratch inline CSF-FW4 qf_moe_tc_decode via
    # ModelOptNvFp4FusedMoEMethod.apply -> try_quasar_gated_fp4_moe!
    if M < min_m or M > max_m:
        return None

    if (
        int(w13.shape[1]) != 2 * I
        or int(w13.shape[2]) != H // 2
        or int(w2.shape[0]) != E
        or int(w2.shape[1]) != H
    ):
        return None
    if csf_mode is None:
        if (
            w13_sf.numel() != E * (2 * I) * (H // 16)
            or w2_sf.numel() != E * H * (I // 16)
        ):
            return None
    else:
        if (
            csf_w13.raw_bytes != E * (2 * I) * (H // 16)
            or csf_w2.raw_bytes != E * H * (I // 16)
        ):
            return None

    mod = _load_persistent_hc_mod()
    if mod is None:
        return None

    x_c = x if x.is_contiguous() else x.contiguous()
    if csf_mode is None:
        if not mod.can_use_persistent_hc_moe(
            x_c, gate_w, w13, w13_sf, w2, w2_sf, K, score_func=score_func, max_m=max_m
        ):
            return None
    else:
        if score_func not in ("softmax", "sigmoid"):
            return None
        if (
            not gate_w.is_cuda
            or gate_w.device != x_c.device
            or not gate_w.is_contiguous()
            or gate_w.dtype != torch.bfloat16
            or tuple(gate_w.shape) != (E, H)
        ):
            return None

    # Consume optional staged shared-expert gate-add ONLY when already on the same stream
    # (sev is None). In dual-stream mode (sev is not None), qf_persistent_hc_moe would have
    # to wait_event(sev) BEFORE launching its single persistent kernel, serializing the whole
    # routed MoE behind shared_expert (~25 us/layer). Leaving staged unconsumed lets routed
    # MoE overlap fully with shared_expert on alt_stream and finishes with the ~4 us
    # fused_gate_sigmoid_mul_add after join.
    so_arg = None
    sgw_arg = None
    staged = _STAGED_SHARED_GATE
    if staged is not None:
        so, sgw, sev = staged
        if (
            sev is None
            and so is not None
            and sgw is not None
            and so.is_cuda
            and sgw.is_cuda
            and so.device == x_c.device
            and sgw.device == x_c.device
            and so.dtype == torch.bfloat16
            and sgw.dtype == torch.bfloat16
            and so.dim() == 2
            and so.shape[0] == M
            and so.shape[1] == H
            and sgw.numel() == H
        ):
            so_arg = so.contiguous()
            sgw_arg = sgw.contiguous()

    if csf_mode is not None:
        ext = _load_ext()
        score_id = 0 if score_func == "softmax" else 1
        use_pdl = mod._default_pdl()
        if csf_mode == "fw4":
            if not hasattr(ext, "qf_persistent_hc_moe_csf_fw4"):
                return None
            out_t = ext.qf_persistent_hc_moe_csf_fw4(
                x_c,
                gate_w,
                correction_bias.contiguous() if correction_bias is not None else None,
                w13,
                csf_w13.slots,
                csf_w13.overflow_raw,
                g1_alpha,
                a1_gscale,
                w2,
                csf_w2.slots,
                csf_w2.overflow_raw,
                g2_alpha,
                a2_gscale,
                so_arg,
                sgw_arg,
                None,
                K,
                score_id,
                bool(renormalize),
                float(routed_scaling_factor),
                use_pdl,
                0,
            )
        else:
            out_t = ext.qf_persistent_hc_moe_csf(
                x_c,
                gate_w,
                correction_bias.contiguous() if correction_bias is not None else None,
                w13,
                csf_w13.payload,
                csf_w13.group_offsets,
                g1_alpha,
                a1_gscale,
                w2,
                csf_w2.payload,
                csf_w2.group_offsets,
                g2_alpha,
                a2_gscale,
                so_arg,
                sgw_arg,
                None,
                K,
                score_id,
                bool(renormalize),
                float(routed_scaling_factor),
                use_pdl,
                0,
            )
        if so_arg is not None:
            _STAGED_SHARED_CONSUMED = True
            _STAGED_SHARED_GATE = None
        return out_t

    out_t = mod.persistent_hc_moe_sm120(
        x_c,
        gate_w,
        w13,
        w13_sf,
        g1_alpha,
        a1_gscale,
        w2,
        w2_sf,
        g2_alpha,
        a2_gscale,
        top_k=K,
        correction_bias=correction_bias,
        shared_out=so_arg,
        shared_gate_w=sgw_arg,
        score_func=score_func,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        shared_event=0,
    )
    if so_arg is not None:
        _STAGED_SHARED_CONSUMED = True
        _STAGED_SHARED_GATE = None
    return out_t


def zen_prefill_mode() -> int:
    """Return ZenMoE-SM120 prefill mode: 0=off, 1=W4A4-1L (auto BM64/128), 2=ZenMargin W4A4-2L."""
    raw = os.environ.get("QUASAR_ZEN_PREFILL_MOE", "1").strip().lower()
    if raw in ("0", "false", "no", "off", ""):
        return 0
    if raw == "2":
        return 2
    return 1


def zen_prefill_min_tokens() -> int:
    raw = os.environ.get("QUASAR_ZEN_PREFILL_MIN_T", "129").strip()
    try:
        return max(65, int(raw))
    except ValueError:
        return 129


def zen_prefill_prealloc_tokens() -> int:
    """Initial ZenMoE prefill workspace token capacity (default 4096 matching chunked prefill).

    Saves ~20.1 MiB on Agent-Venus-125B vs 8192 while still growing dynamically outside
    CUDA graph capture if a prefill chunk ever exceeds 4096 tokens.
    """
    raw = os.environ.get("QUASAR_ZEN_PREFILL_PREALLOC_T", "4096").strip()
    try:
        return max(512, int(raw))
    except ValueError:
        return 4096


def zen_prefill_handles_layer(layer) -> bool:
    """Return True if Quasar's AOT in-place ZenMoE-SM120 prefill covers this MoE layer.

    Used by B12xMoE.maybe_create() to skip allocating B12x's duplicate MMA block-scale
    copies (reclaiming +7.03 GiB on Qwen3.8 Flash-Next and +1.88 GiB on Qwen4-35B!).
    """
    if not enabled() or zen_prefill_mode() <= 0:
        return False
    try:
        cfg = layer.moe_runner_config
        w1, w2 = layer.w13_weight, layer.w2_weight
        if (
            getattr(layer, "is_draft", False)
            or getattr(layer, "moe_ep_size", 1) != 1
            or cfg.activation != "silu"
            or not cfg.is_gated
            or cfg.no_combine
            or cfg.apply_router_weight_on_input
            or cfg.gemm1_clamp_limit is not None
            or cfg.swiglu_limit is not None
            or w1.dtype != torch.uint8
            or w2.dtype != torch.uint8
            or not w1.is_cuda
            or not _is_sm12x(w1.device)
        ):
            return False
        shape = (
            int(w1.shape[0]),
            int(cfg.top_k),
            int(w2.shape[1]),
            int(cfg.intermediate_size_per_partition),
        )
        if not _zen_shape_supported(*shape):
            return False
        ext = _load_ext()
        if ext is None or not hasattr(ext, "nvfp4_moe_zen_prefill"):
            return False
        global _PREALLOC_ZEN_CAP
        dev_idx = w1.device.index if w1.device.index is not None else 0
        two_limb = zen_prefill_mode() == 2
        default_zen_t = zen_prefill_prealloc_tokens()
        if (
            not torch.cuda.is_current_stream_capturing()
            and (
                _PREALLOC_ZEN_CAP is None
                or _PREALLOC_ZEN_CAP[0] != dev_idx
                or _PREALLOC_ZEN_CAP[1] < default_zen_t
                or _PREALLOC_ZEN_CAP[2] < shape[0]
                or _PREALLOC_ZEN_CAP[3] < shape[1]
                or _PREALLOC_ZEN_CAP[4] < shape[2]
                or _PREALLOC_ZEN_CAP[5] < shape[3]
                or (two_limb and not _PREALLOC_ZEN_CAP[6])
            )
        ):
            same_dev = _PREALLOC_ZEN_CAP is not None and _PREALLOC_ZEN_CAP[0] == dev_idx
            req_t = max(default_zen_t, _PREALLOC_ZEN_CAP[1] if same_dev else 0)
            req_e = max(shape[0], _PREALLOC_ZEN_CAP[2] if same_dev else shape[0])
            req_k = max(shape[1], _PREALLOC_ZEN_CAP[3] if same_dev else shape[1])
            req_h = max(shape[2], _PREALLOC_ZEN_CAP[4] if same_dev else shape[2])
            req_i = max(shape[3], _PREALLOC_ZEN_CAP[5] if same_dev else shape[3])
            req_2l = two_limb or (_PREALLOC_ZEN_CAP[6] if same_dev else False)
            ext.nvfp4_moe_zen_prealloc(w1, req_t, req_e, req_k, req_h, req_i, req_2l)
            _ensure_zen_shared_g_buf(w1.device, req_t)
            _PREALLOC_ZEN_CAP = (dev_idx, req_t, req_e, req_k, req_h, req_i, req_2l)
        if shape not in _ZEN_LOGGED_SHAPES:
            _ZEN_LOGGED_SHAPES.add(shape)
            logger.info(
                "Quasar: AOT ZenMoE-SM120 in-place prefill active for (E=%d, top_k=%d, H=%d, I=%d) "
                "mode=%d (T>=%d); skipping B12x duplicate scale allocation",
                shape[0],
                shape[1],
                shape[2],
                shape[3],
                zen_prefill_mode(),
                zen_prefill_min_tokens(),
            )
        return True
    except Exception:
        return False


def _load_ext():
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build"))
    candidates = sorted(glob.glob(os.path.join(build_dir, "qfuse_ext*.so")))
    if not candidates:
        logger.warning(
            "Quasar SM120 MoE extension not found under %s (run `quasar build-kernels`); using CUTLASS.",
            build_dir,
        )
        return None
    so_path = candidates[-1]
    try:
        spec = importlib.util.spec_from_file_location("qfuse_ext", so_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        logger.info("Quasar SM120 gated NVFP4 MoE extension loaded from %s", so_path)
    except Exception as exc:
        logger.warning("Failed to load Quasar SM120 MoE extension %s: %s", so_path, exc)
        _EXT = None
    return _EXT


def _resolve_thresholds(H: int, I: int, topk: int, tp_size: int) -> tuple[int, int, int]:
    """Resolve (dp4a_max_t, tc_min_t, tc_max_t).

    Live RTX PRO 6000 (SM120) 200 MiB cold-L2 microbenchmarks show:
      - Qwen4-35B TP=1 (2048, 512, 8): DP4A wins at T=1..8; fused G1+SwiGLU+Quant2 TC
        wins from T=9..128 (1.17x-1.28x over CUTLASS & ZenMoE-BM64 even under Zipf 1.2);
        ZenMoE-SM120 BM64 takes over seamlessly at T>=129 (zero T=65..255 dead zone!).
      - Qwen3.8-85B / Agent-Venus-125B TP=1 (2560, 640, 10): DP4A beats TC at T=1..2
        (-5.4 to -6.6 us/layer at T=1, -1.0 to -2.1 us/layer at T=2); with Dual-N +
        non-persistent GEMM1 + capped-persistent GEMM2, fused TC wins from T=3..128
        (including T=4 NEXTN verify across Zipf/Hot-100/Uniform, -1.3 to -2.5 us/layer);
        ZenMoE-SM120 BM64 takes over seamlessly at T>=129.
      - Other / TP>1 shapes: fused TC covers T=1..128.
    Explicit env vars QUASAR_MOE_MAX_T / QUASAR_MOE_TC_MIN_T / QUASAR_MOE_TC_MAX_T always override.
    """
    dp4a_shape = (tp_size == 1) and ((H, I, topk) in ((2048, 512, 8), (2560, 640, 10)))
    if tp_size == 1 and (H, I, topk) == (2048, 512, 8):
        default_max_t = 5
    elif tp_size == 1 and (H, I, topk) == (2560, 640, 10):
        default_max_t = 5
    else:
        default_max_t = 0
    default_tc_min_t = (default_max_t + 1) if default_max_t > 0 else 1

    env_max_t = os.environ.get("QUASAR_MOE_MAX_T", os.environ.get("QFUSE_MOE_MAX_T"))
    env_tc_min = os.environ.get("QUASAR_MOE_TC_MIN_T", os.environ.get("QFUSE_MOE_TC_MIN_T"))
    env_tc_max = os.environ.get("QUASAR_MOE_TC_MAX_T", os.environ.get("QFUSE_MOE_TC_MAX_T"))

    max_t = int(env_max_t) if env_max_t is not None and env_max_t.lower() != "auto" else default_max_t
    if not dp4a_shape:
        max_t = 0
        tc_min_t = 1
    else:
        tc_min_t = (
            int(env_tc_min)
            if env_tc_min is not None and env_tc_min.lower() != "auto"
            else (max_t + 1 if max_t > 0 else default_tc_min_t)
        )
    tc_max_t = int(env_tc_max) if env_tc_max is not None and env_tc_max.lower() != "auto" else 128
    return max_t, tc_min_t, tc_max_t


def try_quasar_gated_fp4_moe(
    *,
    x: torch.Tensor,
    quant_info,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output_dtype: torch.dtype,
    output: Optional[torch.Tensor] = None,
    moe_tp_size: Optional[int] = None,
    layer=None,
) -> Optional[torch.Tensor]:
    """Attempt Quasar SM12x native gated SiLU NVFP4 MoE; return None to fall back."""
    global _PREALLOC_DP4A_DONE, _PREALLOC_TC_CAP, _PREALLOC_TRANSPOSED_CAP, _PREALLOC_ZEN_CAP
    global _STAGED_SHARED_GATE, _STAGED_SHARED_CONSUMED, _EXT_HAS_SHARED_FUSE, _EXT_HAS_ZEN_SHARED_FUSE
    global _EXT_HAS_ZEN_DEFER_DOWNSTREAM, _DEFERRED_SHARED_DOWNSTREAM
    if (
        not enabled()
        or output is not None
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or not _is_sm12x(x.device)
        or getattr(quant_info, "moe_ep_size", 1) != 1
    ):
        return None
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or output_dtype != torch.bfloat16
        or topk_ids.dim() != 2
        or quant_info.w13_weight.dtype != torch.uint8
        or quant_info.w2_weight.dtype != torch.uint8
        or quant_info.quant_scales is None
        or len(quant_info.quant_scales) != 6
    ):
        return None

    E = int(quant_info.w13_weight.shape[0])
    H = int(x.shape[1])
    I = int(quant_info.w2_weight.shape[2]) * 2
    topk = int(topk_ids.shape[-1])
    if (
        not (1 <= E <= 1024)
        or H < 128
        or (H % 128) != 0
        or I < 64
        or (I % 64) != 0
        or not (1 <= topk <= 32)
        or int(quant_info.w13_weight.shape[1]) != 2 * I
        or int(quant_info.w13_weight.shape[2]) != H // 2
        or int(quant_info.w2_weight.shape[1]) != H
    ):
        return None

    T = int(x.shape[0])
    tp_size = int(moe_tp_size if moe_tp_size is not None else getattr(quant_info, "moe_tp_size", 1))
    max_t, tc_min_t, tc_max_t = _resolve_thresholds(H, I, topk, tp_size)
    # 12-bit row_start_global in tile_desc caps T * topk <= 4095.
    tc_max_t = min(tc_max_t, 128, 4095 // topk)
    eff_max = max(max_t, tc_max_t)

    z_mode = zen_prefill_mode()
    use_zen_prefill = (
        z_mode > 0
        and T >= zen_prefill_min_tokens()
        and _zen_shape_supported(E, topk, H, I)
        and isinstance(quant_info.quant_scales[1], torch.Tensor)
        and isinstance(quant_info.quant_scales[4], torch.Tensor)
    )
    if T <= 0 or (T > eff_max and not use_zen_prefill):
        return None

    ext = _load_ext()
    if ext is None:
        return None

    dev_idx = x.device.index if x.device.index is not None else 0
    if use_zen_prefill:
        if not hasattr(ext, "nvfp4_moe_zen_prefill"):
            return None
        two_limb = z_mode == 2
        need_zen_prealloc = (
            _PREALLOC_ZEN_CAP is None
            or _PREALLOC_ZEN_CAP[0] != dev_idx
            or _PREALLOC_ZEN_CAP[1] < T
            or _PREALLOC_ZEN_CAP[2] < E
            or _PREALLOC_ZEN_CAP[3] < topk
            or _PREALLOC_ZEN_CAP[4] < H
            or _PREALLOC_ZEN_CAP[5] < I
            or (two_limb and not _PREALLOC_ZEN_CAP[6])
        )
        if need_zen_prealloc:
            if not torch.cuda.is_current_stream_capturing():
                default_zen_t = zen_prefill_prealloc_tokens()
                req_t = max(T, default_zen_t, _PREALLOC_ZEN_CAP[1] if (_PREALLOC_ZEN_CAP and _PREALLOC_ZEN_CAP[0] == dev_idx) else 0)
                req_e = max(E, _PREALLOC_ZEN_CAP[2] if (_PREALLOC_ZEN_CAP and _PREALLOC_ZEN_CAP[0] == dev_idx) else E)
                req_k = max(topk, _PREALLOC_ZEN_CAP[3] if (_PREALLOC_ZEN_CAP and _PREALLOC_ZEN_CAP[0] == dev_idx) else topk)
                req_h = max(H, _PREALLOC_ZEN_CAP[4] if (_PREALLOC_ZEN_CAP and _PREALLOC_ZEN_CAP[0] == dev_idx) else H)
                req_i = max(I, _PREALLOC_ZEN_CAP[5] if (_PREALLOC_ZEN_CAP and _PREALLOC_ZEN_CAP[0] == dev_idx) else I)
                ext.nvfp4_moe_zen_prealloc(x, req_t, req_e, req_k, req_h, req_i, two_limb)
                _ensure_zen_shared_g_buf(x.device, req_t)
                _PREALLOC_ZEN_CAP = (dev_idx, req_t, req_e, req_k, req_h, req_i, two_limb)
            else:
                return None
        qs = quant_info.quant_scales
        x_c = x.contiguous()
        ids_i32 = topk_ids.to(torch.int32).contiguous()
        w_f32 = topk_weights.to(torch.float32).contiguous()
        variant = 2 if two_limb else -1
        staged = _STAGED_SHARED_GATE
        if (
            staged is not None
            and zen_prefill_shared_gate_enabled()
            and _EXT_HAS_ZEN_SHARED_FUSE is not False
        ):
            so, sgw, sev = staged
            if (
                so is not None
                and sgw is not None
                and so.is_cuda
                and sgw.is_cuda
                and so.device == x.device
                and sgw.device == x.device
                and so.dtype == torch.bfloat16
                and sgw.dtype in (torch.bfloat16, torch.float32)
                and so.dim() == 2
                and so.shape[0] == T
                and so.shape[1] == H
                and sgw.numel() == H
            ):
                sgw_c = sgw.contiguous()
                if (
                    _ZEN_DEFER_SHARED_ARMED
                    and zen_defer_shared_downstream_enabled()
                    and _EXT_HAS_ZEN_DEFER_DOWNSTREAM is not False
                    and so.is_contiguous()
                ):
                    sg_full = _ensure_zen_shared_g_buf(x.device, T)
                    if sg_full is not None:
                        sg_buf = sg_full[:T]
                        try:
                            out_t = ext.nvfp4_moe_zen_prefill(
                                x_c, ids_i32, w_f32,
                                quant_info.w13_weight, qs[1].view(torch.uint8), qs[2], qs[0],
                                quant_info.w2_weight, qs[4].view(torch.uint8), qs[5], qs[3],
                                variant, None, sgw_c, 0, sg_buf,
                            )
                            _EXT_HAS_ZEN_DEFER_DOWNSTREAM = True
                            _STAGED_SHARED_CONSUMED = True
                            _STAGED_SHARED_GATE = None
                            _DEFERRED_SHARED_DOWNSTREAM = (so, sg_buf)
                            return out_t
                        except TypeError:
                            _EXT_HAS_ZEN_DEFER_DOWNSTREAM = False
                so_c = so.contiguous()
                # When so_c is so (the contiguous down_proj output), forward_normal_dual_stream
                # already runs current_stream.wait_stream(self.alt_stream) before dropping
                # shared_output. Calling record_stream(alt_stream) on so during CUDA graph
                # capture prevents the caching allocator from reusing the 20 MiB block across
                # layers (pinning 48 x 20 MiB = ~960 MiB). Only a fresh .contiguous() copy
                # needs record_stream so current_stream cannot reclaim it before alt_stream finishes.
                if sev is not None and so_c is not so:
                    so_c.record_stream(torch.cuda.current_stream())
                ev_handle = int(sev.cuda_event) if sev is not None else 0
                try:
                    out_t = ext.nvfp4_moe_zen_prefill(
                        x_c, ids_i32, w_f32,
                        quant_info.w13_weight, qs[1].view(torch.uint8), qs[2], qs[0],
                        quant_info.w2_weight, qs[4].view(torch.uint8), qs[5], qs[3],
                        variant, so_c, sgw_c, ev_handle,
                    )
                    _EXT_HAS_ZEN_SHARED_FUSE = True
                    _STAGED_SHARED_CONSUMED = True
                    _STAGED_SHARED_GATE = None
                    return out_t
                except TypeError:
                    _EXT_HAS_ZEN_SHARED_FUSE = False
        return ext.nvfp4_moe_zen_prefill(
            x_c, ids_i32, w_f32,
            quant_info.w13_weight, qs[1].view(torch.uint8), qs[2], qs[0],
            quant_info.w2_weight, qs[4].view(torch.uint8), qs[5], qs[3],
            variant,
        )

    qs = quant_info.quant_scales
    csf_w13 = None
    csf_w2 = None
    if layer is not None:
        _c13 = getattr(layer, "_quasar_csf_w13_sf", None)
        _c2 = getattr(layer, "_quasar_csf_w2_sf", None)
        if _is_csf_fw4_16x4(_c13) and _is_csf_fw4_16x4(_c2):
            csf_w13, csf_w2 = _c13, _c2
    if csf_w13 is None:
        _c13 = getattr(quant_info, "_quasar_csf_w13_sf", None)
        _c2 = getattr(quant_info, "_quasar_csf_w2_sf", None)
        if _is_csf_fw4_16x4(_c13) and _is_csf_fw4_16x4(_c2):
            csf_w13, csf_w2 = _c13, _c2
    if csf_w13 is None and _is_csf_fw4_16x4(qs[1]) and _is_csf_fw4_16x4(qs[4]):
        csf_w13, csf_w2 = qs[1], qs[4]

    if csf_w13 is not None and csf_w2 is not None and 1 <= T <= tc_max_t:
        if (
            hasattr(ext, "qf_moe_tc_decode_csf_fw4")
            and csf_w13.slots.is_cuda
            and csf_w2.slots.is_cuda
            and csf_w13.overflow_raw.is_cuda
            and csf_w2.overflow_raw.is_cuda
            and csf_w13.slots.device == x.device
            and csf_w2.slots.device == x.device
            and csf_w13.overflow_raw.device == x.device
            and csf_w2.overflow_raw.device == x.device
            and csf_w13.slots.is_contiguous()
            and csf_w2.slots.is_contiguous()
            and csf_w13.overflow_raw.is_contiguous()
            and csf_w2.overflow_raw.is_contiguous()
            and getattr(csf_w13, "raw_bytes", -1) == E * (2 * I) * (H // 16)
            and getattr(csf_w2, "raw_bytes", -1) == E * H * (I // 16)
            and _ensure_tc_prealloc(x, H, I, topk, E)
        ):
            x_c = x if x.is_contiguous() else x.contiguous()
            ids_i32 = (
                topk_ids
                if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
                else topk_ids.to(torch.int32).contiguous()
            )
            w_f32 = (
                topk_weights
                if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
                else topk_weights.to(torch.float32).contiguous()
            )
            return _dispatch_qf_moe_tc_csf_fw4(
                ext,
                x_c,
                ids_i32,
                w_f32,
                quant_info.w13_weight,
                csf_w13,
                qs[2],
                qs[0],
                quant_info.w2_weight,
                csf_w2,
                qs[5],
                qs[3],
            )
        if (
            qs[1] is None
            or qs[4] is None
            or _is_csf_fw4_16x4(qs[1])
            or _is_csf_fw4_16x4(qs[4])
        ):
            return None

    use_dp4a = (1 <= T <= max_t) and (E <= 512)
    use_tc = (not use_dp4a) and (tc_min_t <= T <= tc_max_t)
    if not use_dp4a and not use_tc:
        return None

    if use_dp4a and not _PREALLOC_DP4A_DONE:
        if not torch.cuda.is_current_stream_capturing():
            ext.nvfp4_moe_prealloc(x, max(max_t, 8))
            _PREALLOC_DP4A_DONE = True
        else:
            return None

    if not _ensure_tc_prealloc(x, H, I, topk, E) and use_tc:
        return None

    transposed_shape_ok = (
        _STAGED_SHARED_GATE is None
        and moe_nvfp4_transposed_enabled()
        and _transposed_nvfp4_shape_eligible(H, I)
        and hasattr(ext, "qf_moe_nvfp4_transposed")
    )
    transposed_ready = False
    if transposed_shape_ok:
        need_transposed_prealloc = (
            _PREALLOC_TRANSPOSED_CAP is None
            or _PREALLOC_TRANSPOSED_CAP[0] != dev_idx
            or _PREALLOC_TRANSPOSED_CAP[1] < H
            or _PREALLOC_TRANSPOSED_CAP[2] < I
            or _PREALLOC_TRANSPOSED_CAP[3] < topk
            or _PREALLOC_TRANSPOSED_CAP[4] < E
        )
        if need_transposed_prealloc:
            if not torch.cuda.is_current_stream_capturing():
                t_mod = _load_nvfp4_transposed_mod()
                if t_mod is not None and t_mod.enabled():
                    same_dev = _PREALLOC_TRANSPOSED_CAP is not None and _PREALLOC_TRANSPOSED_CAP[0] == dev_idx
                    req_h = max(H, _PREALLOC_TRANSPOSED_CAP[1]) if same_dev else H
                    req_i = max(I, _PREALLOC_TRANSPOSED_CAP[2]) if same_dev else I
                    req_k = max(topk, _PREALLOC_TRANSPOSED_CAP[3]) if same_dev else topk
                    req_e = max(E, _PREALLOC_TRANSPOSED_CAP[4]) if same_dev else E
                    if t_mod.prealloc(
                        x,
                        max_m_cap=min(32, t_mod.max_m()),
                        hidden=req_h,
                        inter=req_i,
                        top_k=req_k,
                        num_experts=req_e,
                    ):
                        _PREALLOC_TRANSPOSED_CAP = (dev_idx, req_h, req_i, req_k, req_e)
                        transposed_ready = True
        else:
            transposed_ready = True

    qs = quant_info.quant_scales
    x_c = x.contiguous()
    ids_i32 = topk_ids.to(torch.int32).contiguous()
    w_f32 = topk_weights.to(torch.float32).contiguous()

    if use_dp4a:
        staged = _STAGED_SHARED_GATE
        if staged is not None and _EXT_HAS_SHARED_FUSE is not False:
            so, sgw, sev = staged
            if (
                so is not None
                and sgw is not None
                and so.is_cuda
                and sgw.is_cuda
                and so.device == x.device
                and sgw.device == x.device
                and so.dtype == torch.bfloat16
                and sgw.dtype == torch.bfloat16
                and so.dim() == 2
                and so.shape[0] == T
                and so.shape[1] == H
                and sgw.numel() == H
            ):
                so_c = so.contiguous()
                sgw_c = sgw.contiguous()
                # When so_c is so, forward_normal_dual_stream already runs
                # current_stream.wait_stream(self.alt_stream) before dropping shared_output;
                # skip record_stream to avoid pinning per-layer blocks during graph capture.
                if sev is not None and so_c is not so:
                    so_c.record_stream(torch.cuda.current_stream())
                ev_handle = int(sev.cuda_event) if sev is not None else 0
                try:
                    out_t = ext.nvfp4_moe_decode(
                        x_c, ids_i32, w_f32,
                        quant_info.w13_weight, qs[1], qs[2], qs[0],
                        quant_info.w2_weight, qs[4], qs[5], qs[3],
                        True, so_c, sgw_c, ev_handle,
                    )
                    _EXT_HAS_SHARED_FUSE = True
                    _STAGED_SHARED_CONSUMED = True
                    _STAGED_SHARED_GATE = None
                    return out_t
                except TypeError:
                    _EXT_HAS_SHARED_FUSE = False
        return ext.nvfp4_moe_decode(
            x_c, ids_i32, w_f32,
            quant_info.w13_weight, qs[1], qs[2], qs[0],
            quant_info.w2_weight, qs[4], qs[5], qs[3],
        )
    if use_tc:
        staged = _STAGED_SHARED_GATE
        # Only dispatch transposed m16n8k64 when no shared-expert gate-add is staged
        # (so we never lose qf_moe_tc's in-kernel event wait + fused shared gate-add).
        if staged is None and transposed_ready and 16 <= T <= 32:
            t_mod = _load_nvfp4_transposed_mod()
            if t_mod is not None:
                w13_sf_u8 = qs[1].view(torch.uint8)
                w2_sf_u8 = qs[4].view(torch.uint8)
                if t_mod.can_use_nvfp4_decode_tc_sm120(
                    x_c,
                    ids_i32,
                    w_f32,
                    quant_info.w13_weight,
                    w13_sf_u8,
                    quant_info.w2_weight,
                    w2_sf_u8,
                ):
                    return t_mod.nvfp4_decode_tc_sm120(
                        x_c,
                        ids_i32,
                        w_f32,
                        quant_info.w13_weight,
                        w13_sf_u8,
                        qs[2],
                        qs[0],
                        quant_info.w2_weight,
                        w2_sf_u8,
                        qs[5],
                        qs[3],
                    )
        if staged is not None and _EXT_HAS_SHARED_FUSE is not False:
            so, sgw, sev = staged
            if (
                so is not None
                and sgw is not None
                and so.is_cuda
                and sgw.is_cuda
                and so.device == x.device
                and sgw.device == x.device
                and so.dtype == torch.bfloat16
                and sgw.dtype == torch.bfloat16
                and so.dim() == 2
                and so.shape[0] == T
                and so.shape[1] == H
                and sgw.numel() == H
            ):
                so_c = so.contiguous()
                sgw_c = sgw.contiguous()
                # When so_c is so, forward_normal_dual_stream already runs
                # current_stream.wait_stream(self.alt_stream) before dropping shared_output;
                # skip record_stream to avoid pinning per-layer blocks during graph capture.
                if sev is not None and so_c is not so:
                    so_c.record_stream(torch.cuda.current_stream())
                ev_handle = int(sev.cuda_event) if sev is not None else 0
                try:
                    out_t = ext.nvfp4_moe_tc_decode(
                        x_c, ids_i32, w_f32,
                        quant_info.w13_weight, qs[1].view(torch.uint8), qs[2], qs[0],
                        quant_info.w2_weight, qs[4].view(torch.uint8), qs[5], qs[3],
                        True, so_c, sgw_c, ev_handle,
                    )
                    _EXT_HAS_SHARED_FUSE = True
                    _STAGED_SHARED_CONSUMED = True
                    _STAGED_SHARED_GATE = None
                    return out_t
                except TypeError:
                    _EXT_HAS_SHARED_FUSE = False
        return ext.nvfp4_moe_tc_decode(
            x_c, ids_i32, w_f32,
            quant_info.w13_weight, qs[1].view(torch.uint8), qs[2], qs[0],
            quant_info.w2_weight, qs[4].view(torch.uint8), qs[5], qs[3],
        )
    return None
