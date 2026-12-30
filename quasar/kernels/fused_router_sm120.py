# SPDX-License-Identifier: Apache-2.0
"""Quasar Single-Launch SM120 PDL + DSMEM Cluster Fused BF16 Router GEMV + Top-K.

Fuses BF16 router projection (``[M, H] @ [E, H]^T``) and Top-K selection
(``softmax`` or ``sigmoid`` + optional ``correction_bias`` + ``renormalize`` +
``routed_scaling_factor``) into a single CUDA-Graph-safe launch for
``1 <= M <= 32``, ``H % 64 == 0`` (e.g. ``H=2048, 2560, 3072, 4096``),
``1 <= E <= 512``, ``1 <= K <= 16``:

  - Pre-PDL-wait 256-bit ``ld.global.L1::no_allocate.L2::evict_first.v8.b32``
    streaming prefetch of immutable BF16 router weights directly into registers.
  - BF16 ``m16n8k16`` Tensor Core GEMV (zero SMEM staging, zero K-shuffles).
  - CUDA Cluster Launch (``cluster_size=2`` or ``4``) with DSMEM
    ``mapa.shared::cluster.u32`` + ``ld.shared::cluster.v4.f32`` split-K reduction,
    automatically falling back to L2 global partials scratch when cluster launch
    is unavailable or disabled.
  - Deadlock-free self-resetting GPU-scope release-acquire atomic arrival barrier
    (``arrive_counter``) electing the last-arriving CTA/cluster for parallel warp
    Top-K + ``griddepcontrol.launch_dependents``.

Environment controls:
  - ``QUASAR_FUSED_ROUTER_SM120`` (default ``"1"``): disable with ``"0"``.
  - ``QUASAR_FUSED_ROUTER_PDL`` (default ``"1"``): enable SM120 PDL.
  - ``QUASAR_FUSED_ROUTER_CLUSTER_SIZE`` (default ``"0"`` = auto): ``"1"`` disables
    DSMEM clusters (L2 scratch fallback); ``"2"`` or ``"4"`` forces cluster size.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
import statistics
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

MAX_SUPPORTED_M = 32
MAX_SUPPORTED_EXPERTS = 512
MAX_SUPPORTED_TOPK = 16

_SCORE_FUNC_MAP = {
    "softmax": 0,
    "sigmoid": 1,
}

_LOGGED_ACTIVE = False
_PREALLOC_CAPS: dict[int, tuple[int, int]] = {}


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _default_pdl() -> bool:
    return _env_flag("QUASAR_FUSED_ROUTER_PDL", "1")


def _default_cluster_size() -> int:
    raw = os.environ.get("QUASAR_FUSED_ROUTER_CLUSTER_SIZE", "0").strip()
    try:
        val = int(raw)
    except ValueError:
        return 0
    return val if val in (0, 1, 2, 4) else 0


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
    if not _env_flag("QUASAR_FUSED_ROUTER_SM120", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_fused_router_topk")


def prealloc(
    like: torch.Tensor,
    *,
    max_m: int = MAX_SUPPORTED_M,
    max_experts: int = MAX_SUPPORTED_EXPERTS,
    max_split_k: int = 4,
) -> bool:
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_fused_router_topk_prealloc"):
        return False
    eff_m = max(1, min(MAX_SUPPORTED_M, int(max_m)))
    eff_e = max(1, min(MAX_SUPPORTED_EXPERTS, int(max_experts)))
    eff_sk = int(max_split_k) if int(max_split_k) in (1, 2, 4) else 4
    ok = bool(ext.qf_fused_router_topk_prealloc(like, eff_m, eff_e, eff_sk))
    dev_idx = like.device.index if like.device.index is not None else 0
    prev = _PREALLOC_CAPS.get(dev_idx, (0, 0))
    _PREALLOC_CAPS[dev_idx] = (max(prev[0], eff_m), max(prev[1], eff_e))
    return ok


def can_use_fused_router_sm120(
    x: torch.Tensor,
    weight: torch.Tensor,
    top_k: int,
    *,
    score_func: str = "softmax",
    correction_bias: Optional[torch.Tensor] = None,
) -> bool:
    if not enabled() or torch.compiler.is_compiling():
        return False
    if score_func not in _SCORE_FUNC_MAP:
        return False
    if (
        not x.is_cuda
        or not weight.is_cuda
        or x.device != weight.device
        or x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return False
    m, hidden = int(x.shape[0]), int(x.shape[1])
    e, w_h = int(weight.shape[0]), int(weight.shape[1])
    k = int(top_k)
    if (
        m < 1
        or m > MAX_SUPPORTED_M
        or hidden < 64
        or (hidden % 64) != 0
        or w_h != hidden
        or e < 1
        or e > MAX_SUPPORTED_EXPERTS
        or k < 1
        or k > min(MAX_SUPPORTED_TOPK, e)
    ):
        return False
    if correction_bias is not None:
        if (
            not correction_bias.is_cuda
            or correction_bias.device != x.device
            or not correction_bias.is_contiguous()
            or correction_bias.numel() != e
            or correction_bias.dtype not in (torch.float32, torch.bfloat16)
        ):
            return False
    return True


def _log_active_once(m: int, hidden: int, e: int, top_k: int, score_func: str) -> None:
    global _LOGGED_ACTIVE
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120 PDL+DSMEM Single-Launch Fused Router+TopK active "
            "(first=(M=%d, H=%d, E=%d, K=%d, score=%s), pdl=%s, cluster=%d)",
            m,
            hidden,
            e,
            top_k,
            score_func,
            _default_pdl(),
            _default_cluster_size(),
        )


def fused_router_topk_sm120(
    x: torch.Tensor,
    weight: torch.Tensor,
    top_k: int,
    *,
    score_func: str = "softmax",
    correction_bias: Optional[torch.Tensor] = None,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    pdl: Optional[bool] = None,
    cluster_size: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run single-launch SM120 PDL + DSMEM Cluster Fused BF16 Router GEMV + Top-K.

    Returns ``(topk_weights [M, K] fp32, topk_ids [M, K] int32, router_logits [M, E] fp32)``.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_fused_router_topk"):
        raise RuntimeError(
            "qfuse_ext.qf_fused_router_topk is not compiled in this Quasar build"
        )
    if score_func not in _SCORE_FUNC_MAP:
        raise ValueError(f"Unsupported score_func={score_func!r}; expected 'softmax' or 'sigmoid'")

    x_c = x.contiguous()
    w_c = weight.contiguous()
    bias_c = correction_bias.contiguous() if correction_bias is not None else None

    m, hidden = int(x_c.shape[0]), int(x_c.shape[1])
    e = int(w_c.shape[0])
    k = int(top_k)
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    cs = _default_cluster_size() if cluster_size is None else int(cluster_size)

    _log_active_once(m, hidden, e, k, score_func)

    dev_idx = x_c.device.index if x_c.device.index is not None else 0
    cap_m, cap_e = _PREALLOC_CAPS.get(dev_idx, (0, 0))
    if (cap_m < m or cap_e < e) and not torch.cuda.is_current_stream_capturing():
        prealloc(x_c, max_m=max(cap_m, MAX_SUPPORTED_M), max_experts=max(cap_e, e), max_split_k=4)

    return ext.qf_fused_router_topk(
        x_c,
        w_c,
        bias_c,
        k,
        _SCORE_FUNC_MAP[score_func],
        bool(renormalize),
        float(routed_scaling_factor),
        use_pdl,
        cs,
    )


# ============================================================================
# Standalone PyTorch Verification & Cold-L2 Benchmark Helpers
# ============================================================================
def _ref_router_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    top_k: int,
    *,
    score_func: str = "softmax",
    correction_bias: Optional[torch.Tensor] = None,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 reference for BF16 router projection + Top-K."""
    logits = F.linear(x.to(torch.float32), weight.to(torch.float32))
    if score_func == "sigmoid":
        scores = torch.sigmoid(logits)
        sel = scores + correction_bias.to(torch.float32) if correction_bias is not None else scores
        _, ids = torch.topk(sel, k=top_k, dim=-1, largest=True, sorted=True)
        w = torch.gather(scores, -1, ids)
        if renormalize:
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    else:
        if correction_bias is not None:
            probs = torch.softmax(logits, dim=-1)
            sel = probs + correction_bias.to(torch.float32)
            _, ids = torch.topk(sel, k=top_k, dim=-1, largest=True, sorted=True)
            if renormalize:
                sel_logits = torch.gather(logits, -1, ids)
                w = torch.softmax(sel_logits, dim=-1)
            else:
                w = torch.gather(probs, -1, ids)
        else:
            if renormalize:
                top_logits, ids = torch.topk(logits, k=top_k, dim=-1, largest=True, sorted=True)
                w = torch.softmax(top_logits, dim=-1)
            else:
                probs = torch.softmax(logits, dim=-1)
                w, ids = torch.topk(probs, k=top_k, dim=-1, largest=True, sorted=True)
    w = w * float(routed_scaling_factor)
    return w.to(torch.float32), ids.to(torch.int32), logits.to(torch.float32)


def _measure_cold_l2_us(
    fn,
    *,
    l2_flush_buf: torch.Tensor,
    warmup: int = 10,
    iters: int = 60,
) -> tuple[float, float, float]:
    """Return (median_us, p10_us, p90_us) with 256 MiB Cold-L2 flush between iterations."""
    for _ in range(warmup):
        l2_flush_buf.zero_()
        fn()
    torch.cuda.synchronize()

    times_us: list[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        l2_flush_buf.zero_()
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        times_us.append(start_ev.elapsed_time(end_ev) * 1000.0)
    times_us.sort()
    n = len(times_us)
    return (
        statistics.median(times_us),
        times_us[max(0, int(0.1 * n))],
        times_us[min(n - 1, int(0.9 * n))],
    )


def verify_and_benchmark(
    *,
    shapes: tuple[tuple[str, int, int, int], ...] = (
        ("Qwen4-35B", 2048, 256, 8),
        ("Venus-125B", 2560, 512, 10),
        ("H4096-E512", 4096, 512, 10),
    ),
    m_values: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    warmup: int = 10,
    iters: int = 60,
) -> list[dict[str, float | int | str]]:
    """Verify accuracy across softmax/sigmoid/bias/cluster modes and benchmark Cold-L2 latency."""
    device = torch.device("cuda")
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_fused_router_topk"):
        raise RuntimeError("qfuse_ext.qf_fused_router_topk is not available")

    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)  # 256 MiB
    results: list[dict[str, float | int | str]] = []

    for name, hidden, e, k in shapes:
        gen = torch.Generator(device=device)
        gen.manual_seed(2026)
        weight = (torch.randn((e, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
        bias_f32 = (torch.randn((e,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()
        bias_bf16 = bias_f32.to(torch.bfloat16).contiguous()
        prealloc(weight, max_m=max(m_values), max_experts=e, max_split_k=4)

        print(f"\n=== {name} (H={hidden}, E={e}, K={k}) ===")
        # Correctness sweep at M=1, 8, 16, 32 across score_func, bias, renormalize, and cluster modes
        for m_chk in (1, 8, 16, 32):
            if m_chk > max(m_values):
                continue
            x_chk = (torch.randn((m_chk, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).contiguous()
            for sf in ("softmax", "sigmoid"):
                for bias_obj, b_tag in ((None, "nobias"), (bias_f32, "fp32b"), (bias_bf16, "bf16b")):
                    for renorm in (True, False):
                        for cs in (0, 1, 2, 4):
                            w_out, ids_out, logits_out = fused_router_topk_sm120(
                                x_chk,
                                weight,
                                k,
                                score_func=sf,
                                correction_bias=bias_obj,
                                renormalize=renorm,
                                routed_scaling_factor=1.5,
                                cluster_size=cs,
                            )
                            w_ref, ids_ref, logits_ref = _ref_router_topk(
                                x_chk,
                                weight,
                                k,
                                score_func=sf,
                                correction_bias=bias_obj,
                                renormalize=renorm,
                                routed_scaling_factor=1.5,
                            )
                            logit_err = (logits_out - logits_ref).abs().max().item()
                            w_err = (w_out - w_ref).abs().max().item()
                            id_match = (ids_out == ids_ref).float().mean().item()
                            if logit_err > 5e-2 or w_err > 5e-3 or id_match < 0.99:
                                print(
                                    f"  [WARN] M={m_chk} {sf} {b_tag} renorm={renorm} cs={cs}: "
                                    f"logit_err={logit_err:.4e} w_err={w_err:.4e} id_match={id_match:.4f}"
                                )

        # Cold-L2 latency benchmark
        for m in m_values:
            x = (torch.randn((m, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).contiguous()
            dsmem_us, dsmem_p10, dsmem_p90 = _measure_cold_l2_us(
                lambda: fused_router_topk_sm120(
                    x, weight, k, score_func="sigmoid", correction_bias=bias_f32, cluster_size=0
                ),
                l2_flush_buf=l2_flush,
                warmup=warmup,
                iters=iters,
            )
            scratch_us, _, _ = _measure_cold_l2_us(
                lambda: fused_router_topk_sm120(
                    x, weight, k, score_func="sigmoid", correction_bias=bias_f32, cluster_size=1
                ),
                l2_flush_buf=l2_flush,
                warmup=warmup,
                iters=iters,
            )
            torch_us, _, _ = _measure_cold_l2_us(
                lambda: _ref_router_topk(
                    x, weight, k, score_func="sigmoid", correction_bias=bias_f32
                ),
                l2_flush_buf=l2_flush,
                warmup=warmup,
                iters=iters,
            )
            print(
                f"  M={m:2d} | dsmem={dsmem_us:5.1f} us (p10={dsmem_p10:4.1f}, p90={dsmem_p90:4.1f}) "
                f"| l2_scratch={scratch_us:5.1f} us | torch_ref={torch_us:5.1f} us "
                f"| speedup={torch_us / max(dsmem_us, 1e-6):.2f}x"
            )
            results.append(
                {
                    "model": name,
                    "M": m,
                    "dsmem_us": dsmem_us,
                    "l2_scratch_us": scratch_us,
                    "torch_ref_us": torch_us,
                }
            )
    return results


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify & Cold-L2 benchmark SM120 PDL+DSMEM Fused Router+TopK"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()
    verify_and_benchmark(warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    _main()
