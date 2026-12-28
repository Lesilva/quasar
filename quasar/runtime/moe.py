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
_PREALLOC_ZEN_CAP: tuple[int, int, int, int, int, int, bool] | None = None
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
        if (
            not torch.cuda.is_current_stream_capturing()
            and (
                _PREALLOC_ZEN_CAP is None
                or _PREALLOC_ZEN_CAP[0] != dev_idx
                or _PREALLOC_ZEN_CAP[1] < 8192
                or _PREALLOC_ZEN_CAP[2] < shape[0]
                or _PREALLOC_ZEN_CAP[3] < shape[1]
                or _PREALLOC_ZEN_CAP[4] < shape[2]
                or _PREALLOC_ZEN_CAP[5] < shape[3]
                or (two_limb and not _PREALLOC_ZEN_CAP[6])
            )
        ):
            same_dev = _PREALLOC_ZEN_CAP is not None and _PREALLOC_ZEN_CAP[0] == dev_idx
            req_t = max(8192, _PREALLOC_ZEN_CAP[1] if same_dev else 0)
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
        default_max_t = 8
    elif tp_size == 1 and (H, I, topk) == (2560, 640, 10):
        default_max_t = 2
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
) -> Optional[torch.Tensor]:
    """Attempt Quasar SM12x native gated SiLU NVFP4 MoE; return None to fall back."""
    global _PREALLOC_DP4A_DONE, _PREALLOC_TC_CAP, _PREALLOC_ZEN_CAP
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
                req_t = max(T, 8192, _PREALLOC_ZEN_CAP[1] if (_PREALLOC_ZEN_CAP and _PREALLOC_ZEN_CAP[0] == dev_idx) else 0)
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

    need_tc_prealloc = (
        _PREALLOC_TC_CAP is None
        or _PREALLOC_TC_CAP[0] != dev_idx
        or _PREALLOC_TC_CAP[1] < H
        or _PREALLOC_TC_CAP[2] < I
        or _PREALLOC_TC_CAP[3] < topk
        or _PREALLOC_TC_CAP[4] < E
    )
    if need_tc_prealloc:
        if not torch.cuda.is_current_stream_capturing():
            req_h = max(H, _PREALLOC_TC_CAP[1]) if (_PREALLOC_TC_CAP and _PREALLOC_TC_CAP[0] == dev_idx) else H
            req_i = max(I, _PREALLOC_TC_CAP[2]) if (_PREALLOC_TC_CAP and _PREALLOC_TC_CAP[0] == dev_idx) else I
            req_k = max(topk, _PREALLOC_TC_CAP[3]) if (_PREALLOC_TC_CAP and _PREALLOC_TC_CAP[0] == dev_idx) else topk
            req_e = max(E, _PREALLOC_TC_CAP[4]) if (_PREALLOC_TC_CAP and _PREALLOC_TC_CAP[0] == dev_idx) else E
            ext.nvfp4_moe_tc_prealloc(x, req_h, req_i, req_k, req_e)
            _PREALLOC_TC_CAP = (dev_idx, req_h, req_i, req_k, req_e)
        elif use_tc:
            return None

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
