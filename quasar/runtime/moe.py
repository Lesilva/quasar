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
    ((2048, 512), (2048, 256), (2560, 640), (3072, 640), (3072, 768), (3072, 1024))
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
_EXT_HAS_ZEN_POST_SHARED: bool | None = None
_PENDING_ZEN_POST_SHARED: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
_ALLOW_DEFER_ZEN_POST_SHARED: bool = False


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


def zen_post_fuse_shared_enabled() -> bool:
    """Zero-PDL-break PostFuseSharedOut for ZenMoE-SM120 (gated off by default until GPU verified)."""
    return os.environ.get("QUASAR_ZEN_POST_FUSE_SHARED", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def zen_post_fuse_ple_enabled() -> bool:
    """When PostFuseSharedOut is enabled, fuse `out + shared_g * shared_out` into next-layer PLE-HC."""
    return os.environ.get("QUASAR_ZEN_POST_FUSE_PLE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def apply_zen_post_shared_add(
    out: torch.Tensor,
    shared_out: torch.Tensor,
    shared_g: torch.Tensor,
    *,
    pdl: bool = True,
) -> torch.Tensor:
    """In-place `out = bf16(out + shared_g * shared_out)` on the current CUDA stream."""
    if out.shape[0] == 0:
        return out
    so_c = shared_out if shared_out.is_contiguous() else shared_out.contiguous()
    sg_c = shared_g if shared_g.is_contiguous() else shared_g.contiguous()
    ext = _load_ext()
    if (
        ext is not None
        and hasattr(ext, "nvfp4_moe_zen_add_shared_gated_out")
        and out.is_cuda
        and out.is_contiguous()
        and out.dtype == torch.bfloat16
        and out.dim() == 2
        and (out.shape[1] & 7) == 0
        and so_c.is_cuda
        and so_c.dtype == torch.bfloat16
        and sg_c.is_cuda
        and sg_c.dtype == torch.float32
    ):
        return ext.nvfp4_moe_zen_add_shared_gated_out(out, so_c, sg_c, pdl)
    out.copy_((out.float() + sg_c.unsqueeze(-1) * so_c.float()).to(out.dtype))
    return out


def set_allow_defer_zen_post_shared(allow: bool) -> bool:
    """Allow PostFuseSharedOut to defer `shared_g * shared_out` into next-layer PLE-HC combine."""
    global _ALLOW_DEFER_ZEN_POST_SHARED
    prev = _ALLOW_DEFER_ZEN_POST_SHARED
    _ALLOW_DEFER_ZEN_POST_SHARED = (
        bool(allow) and zen_post_fuse_shared_enabled() and zen_post_fuse_ple_enabled()
    )
    return prev


def pop_pending_zen_post_shared() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Pop any deferred `(router_out, shared_out, shared_g)` tuple for PLE-HC boundary fusion."""
    global _PENDING_ZEN_POST_SHARED
    pending = _PENDING_ZEN_POST_SHARED
    _PENDING_ZEN_POST_SHARED = None
    return pending


def flush_pending_zen_post_shared() -> None:
    """Materialize any unconsumed deferred post-shared add on the current stream."""
    pending = pop_pending_zen_post_shared()
    if pending is not None:
        out_t, so, shared_g = pending
        apply_zen_post_shared_add(out_t, so, shared_g)


def stage_shared_gate_add(
    shared_out: torch.Tensor,
    gate_weight: torch.Tensor,
    event: Optional[torch.cuda.Event] = None,
) -> None:
    """Stage (shared_out, gate_weight, event) for fusion into Quasar MoE."""
    global _STAGED_SHARED_GATE, _STAGED_SHARED_CONSUMED, _PENDING_ZEN_POST_SHARED
    _STAGED_SHARED_CONSUMED = False
    _PENDING_ZEN_POST_SHARED = None
    if not fused_shared_gate_enabled():
        _STAGED_SHARED_GATE = None
        return
    _STAGED_SHARED_GATE = (shared_out, gate_weight, event)


def consume_staged_shared_gate_add() -> bool:
    """Clear staged shared-expert add state and return True iff Quasar MoE fused it."""
    global _STAGED_SHARED_GATE, _STAGED_SHARED_CONSUMED, _PENDING_ZEN_POST_SHARED
    consumed = _STAGED_SHARED_CONSUMED
    _STAGED_SHARED_GATE = None
    _STAGED_SHARED_CONSUMED = False
    pending = _PENDING_ZEN_POST_SHARED
    if pending is not None:
        out_t, so, shared_g = pending
        # shared_g (16 KiB) was written on alt_stream and is read on current_stream.
        shared_g.record_stream(torch.cuda.current_stream())
        if not _ALLOW_DEFER_ZEN_POST_SHARED:
            _PENDING_ZEN_POST_SHARED = None
            apply_zen_post_shared_add(out_t, so, shared_g)
        elif not so.is_contiguous():
            _PENDING_ZEN_POST_SHARED = (out_t, so.contiguous(), shared_g)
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
      - Qwen3.8-85B TP=1 (2560, 640, 10): with Wave 2 fused DP4A shared-expert
        gate-sigmoid-mul-add, DP4A beats TC across T=1..6 (-0.10 to -0.40 ms/48L
        Cold-L2, accelerating NEXTN C1 and DFlash2 adaptive widths 4 & 6);
        fused TC wins at T=7..128 (1.14x-1.28x over CUTLASS, -6.0 to -9.2 ms/48L at T=96..128);
        ZenMoE-SM120 BM64 takes over seamlessly at T>=129.
      - Other / TP>1 shapes: fused TC covers T=1..128.
    Explicit env vars QUASAR_MOE_MAX_T / QUASAR_MOE_TC_MIN_T / QUASAR_MOE_TC_MAX_T always override.
    """
    dp4a_shape = (tp_size == 1) and ((H, I, topk) in ((2048, 512, 8), (2560, 640, 10)))
    if tp_size == 1 and (H, I, topk) == (2048, 512, 8):
        default_max_t = 8
    elif tp_size == 1 and (H, I, topk) == (2560, 640, 10):
        default_max_t = 6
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
    global _EXT_HAS_ZEN_POST_SHARED, _PENDING_ZEN_POST_SHARED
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
                    zen_post_fuse_shared_enabled()
                    and _EXT_HAS_ZEN_POST_SHARED is not False
                    and hasattr(ext, "nvfp4_moe_zen_add_shared_gated_out")
                ):
                    shared_g_buf = torch.empty((T,), dtype=torch.float32, device=x.device)
                    try:
                        out_t = ext.nvfp4_moe_zen_prefill(
                            x_c, ids_i32, w_f32,
                            quant_info.w13_weight, qs[1].view(torch.uint8), qs[2], qs[0],
                            quant_info.w2_weight, qs[4].view(torch.uint8), qs[5], qs[3],
                            variant, None, sgw_c, 0, shared_g_buf, 2,
                        )
                        _EXT_HAS_ZEN_POST_SHARED = True
                        _EXT_HAS_ZEN_SHARED_FUSE = True
                        _STAGED_SHARED_CONSUMED = True
                        _STAGED_SHARED_GATE = None
                        _PENDING_ZEN_POST_SHARED = (out_t, so, shared_g_buf)
                        return out_t
                    except TypeError:
                        _EXT_HAS_ZEN_POST_SHARED = False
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
