# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120 Native Transposed m16n8k64 NVFP4 Decode MoE.

Consumes existing resident Quasar / FlashInfer NVFP4 gated SwiGLU MoE weight
tensors and 128x4 swizzled UE4M3 block-16 scales in-place (ZERO extra weight
VRAM) for decode and speculative verify batches (``1 <= M <= 32``) on
Qwen4-35B (``H=2048, I=512, E=256/512, K=8/10``), Agent-Venus-125B
(``H=2560, I=640, E=512, K=10``), and any ``H % 256 == 0``, ``I % 64 == 0``.

4-kernel SM120 PDL chain (100% CUDA-Graph-safe, zero host sync):
  1. ``nvfp4_t_route_group_zero_kernel``: deterministic SMEM 8-token chunk grouping + BF16 zero.
  2. ``nvfp4_t_quant_a_kernel``: grouped BF16 -> NVFP4 E2M1 + UE4M3 quantization.
  3. ``nvfp4_t_fc1_swiglu_kernel``: transposed ``m16n8k64`` FC1 (pre-wait W13 prefetch,
     ``L2::evict_first``) + SwiGLU + inline block-16 NVFP4 quantization.
  4. ``nvfp4_t_fc2_scatter_kernel``: zero-split-K transposed ``m16n8k64`` FC2 (pre-wait W2
     prefetch) + weighted ``BF16x2`` atomic scatter-add directly into ``[M, H]``.

Environment controls:
  - ``QUASAR_NVFP4_TRANSPOSED_MOE`` (default ``"1"``): disable with ``"0"``.
  - ``QUASAR_NVFP4_TRANSPOSED_MOE_MAX_M`` (default ``"32"``): max batch size in ``[0, 32]``.
  - ``QUASAR_NVFP4_TRANSPOSED_MOE_PDL`` (default ``"1"``): enable SM120 PDL chaining.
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
MAX_SUPPORTED_TOPK = 32
MAX_SUPPORTED_EXPERTS = 1024
MAX_SUPPORTED_SLOTS = 1024

_LOGGED_ACTIVE = False
_PREALLOC_CAPS: dict[int, tuple[int, int, int]] = {}

# Exact E2M1 representable magnitude table (unsigned 3-bit code -> float).
_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def max_m() -> int:
    raw = os.environ.get("QUASAR_NVFP4_TRANSPOSED_MOE_MAX_M", str(MAX_SUPPORTED_M)).strip()
    try:
        val = int(raw)
    except ValueError:
        val = MAX_SUPPORTED_M
    return max(0, min(MAX_SUPPORTED_M, val))


def _default_pdl() -> bool:
    return _env_flag("QUASAR_NVFP4_TRANSPOSED_MOE_PDL", "1")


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
    if not _env_flag("QUASAR_NVFP4_TRANSPOSED_MOE", "1"):
        return False
    if max_m() <= 0:
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_moe_nvfp4_transposed")


def prealloc(
    like: torch.Tensor,
    *,
    max_m_cap: int = MAX_SUPPORTED_M,
    hidden: int = 2560,
    inter: int = 640,
    top_k: int = 10,
    num_experts: int = 512,
) -> bool:
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_nvfp4_transposed_prealloc"):
        return False
    eff_m = max(1, min(MAX_SUPPORTED_M, int(max_m_cap)))
    eff_k = max(1, min(MAX_SUPPORTED_TOPK, int(top_k)))
    eff_e = max(1, min(MAX_SUPPORTED_EXPERTS, int(num_experts)))
    eff_h = int(hidden)
    eff_i = int(inter)
    ok = bool(ext.qf_moe_nvfp4_transposed_prealloc(like, eff_m, eff_h, eff_i, eff_k, eff_e))
    dev_idx = like.device.index if like.device.index is not None else 0
    prev = _PREALLOC_CAPS.get(dev_idx, (0, 0, 0))
    n_slots = eff_m * eff_k
    chunks = n_slots if n_slots <= eff_e else (eff_e + (n_slots - eff_e) // 8)
    _PREALLOC_CAPS[dev_idx] = (
        max(prev[0], chunks),
        max(prev[1], eff_h),
        max(prev[2], eff_i),
    )
    return ok


def can_use_nvfp4_decode_tc_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
) -> bool:
    if not enabled() or torch.compiler.is_compiling():
        return False
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        return False
    m, hidden = int(x.shape[0]), int(x.shape[1])
    if m < 1 or m > max_m() or hidden < 256 or (hidden % 256) != 0:
        return False
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != m
        or topk_ids.shape[1] < 1
        or topk_ids.shape[1] > MAX_SUPPORTED_TOPK
        or m * int(topk_ids.shape[1]) > MAX_SUPPORTED_SLOTS
    ):
        return False
    if topk_weights.ndim != 2 or topk_weights.shape != topk_ids.shape:
        return False
    if (
        w13.ndim != 3
        or w2.ndim != 3
        or w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or not w13.is_contiguous()
        or not w2.is_contiguous()
        or w13_sf.element_size() != 1
        or w2_sf.element_size() != 1
        or not w13_sf.is_contiguous()
        or not w2_sf.is_contiguous()
    ):
        return False
    e = int(w13.shape[0])
    inter = int(w2.shape[2]) * 2
    if (
        e < 1
        or e > MAX_SUPPORTED_EXPERTS
        or inter < 64
        or (inter % 64) != 0
        or int(w13.shape[1]) != 2 * inter
        or int(w13.shape[2]) != hidden // 2
        or int(w2.shape[0]) != e
        or int(w2.shape[1]) != hidden
    ):
        return False
    return True


def _log_active_once(m: int, e: int, hidden: int, inter: int, top_k: int) -> None:
    global _LOGGED_ACTIVE
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120 Transposed m16n8k64 NVFP4 Decode MoE active "
            "(first=(M=%d, E=%d, H=%d, I=%d, K=%d), max_m=%d, pdl=%s)",
            m,
            e,
            hidden,
            inter,
            top_k,
            max_m(),
            _default_pdl(),
        )


def nvfp4_decode_tc_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alpha: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alpha: torch.Tensor,
    a2_gscale: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Execute SM120 Native Transposed m16n8k64 NVFP4 Decode MoE."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_nvfp4_transposed"):
        raise RuntimeError(
            "qfuse_ext.qf_moe_nvfp4_transposed is not compiled in this Quasar build"
        )

    x_c = x.contiguous()
    ids_i32 = topk_ids.to(torch.int32).contiguous()
    w_f32 = topk_weights.to(torch.float32).contiguous()
    w13_sf_u8 = w13_sf.view(torch.uint8).contiguous()
    w2_sf_u8 = w2_sf.view(torch.uint8).contiguous()

    m, hidden = int(x_c.shape[0]), int(x_c.shape[1])
    e = int(w13.shape[0])
    inter = int(w2.shape[2]) * 2
    top_k = int(ids_i32.shape[1])
    use_pdl = _default_pdl() if pdl is None else bool(pdl)

    _log_active_once(m, e, hidden, inter, top_k)

    dev_idx = x_c.device.index if x_c.device.index is not None else 0
    cap_chunks, cap_h, cap_i = _PREALLOC_CAPS.get(dev_idx, (0, 0, 0))
    n_slots = m * top_k
    need_chunks = n_slots if n_slots <= e else (e + (n_slots - e) // 8)
    if (
        (cap_chunks < need_chunks or cap_h < hidden or cap_i < inter)
        and not torch.cuda.is_current_stream_capturing()
    ):
        prealloc(
            x_c,
            max_m_cap=max(m, max_m()),
            hidden=max(cap_h, hidden),
            inter=max(cap_i, inter),
            top_k=top_k,
            num_experts=e,
        )

    return ext.qf_moe_nvfp4_transposed(
        x_c,
        ids_i32,
        w_f32,
        w13,
        w13_sf_u8,
        g1_alpha,
        a1_gscale,
        w2,
        w2_sf_u8,
        g2_alpha,
        a2_gscale,
        out,
        use_pdl,
    )


# ============================================================================
# Standalone PyTorch Verification & Cold-L2 Benchmark Helpers
# ============================================================================
def _swizzle_sf_128x4(sf_rowmajor: torch.Tensor) -> torch.Tensor:
    """Pack row-major UE4M3 block-16 scales [E, N, K//16] into FlashInfer/CUTLASS 128x4 layout."""
    e, n, sf_k = sf_rowmajor.shape
    sf_n = ((n + 127) // 128) * 128
    assert sf_k % 4 == 0, f"sf_k={sf_k} must be divisible by 4"
    sf_k_div4 = sf_k // 4
    padded = torch.zeros((e, sf_n, sf_k), dtype=torch.uint8, device=sf_rowmajor.device)
    padded[:, :n, :] = sf_rowmajor.view(torch.uint8)
    # [E, sf_n//128, 4 (32-row quarters), 32 (lane), sf_k_div4, 4 (k-blocks)]
    # -> [E, sf_n//128, sf_k_div4, 32, 4, 4] matching offset:
    #    (r>>7)*sf_k_div4*512 + ks*512 + (r&31)*16 + ((r>>5)&3)*4 + sub_k
    t = padded.view(e, sf_n // 128, 4, 32, sf_k_div4, 4)
    return t.permute(0, 1, 4, 3, 2, 5).contiguous().view(e, sf_n, sf_k)


def _dequant_nvfp4_matrix(
    packed_u8: torch.Tensor,
    sf_rowmajor_u8: torch.Tensor,
    global_scale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize [E, N, K//2] E2M1 + [E, N, K//16] E4M3 -> [E, N, K] float32."""
    e, n, k_half = packed_u8.shape
    k = k_half * 2
    device = packed_u8.device
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=device,
    )
    lo = (packed_u8 & 0x0F).to(torch.int64)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).view(e, n, k // 16, 16)
    sf_f32 = sf_rowmajor_u8.view(torch.float8_e4m3fn).to(torch.float32).unsqueeze(-1)
    gs = global_scale.view(e, 1, 1, 1)
    return (vals * sf_f32 / gs).view(e, n, k)


def _make_synthetic_nvfp4_moe(
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    device: torch.device,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Generate realistic synthetic resident NVFP4 MoE tensors matching Quasar/FlashInfer layout."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Random E2M1 nibble bytes
    w13 = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device, generator=gen)

    # Well-conditioned UE4M3 positive scales in [0.125, 1.0]
    w13_sf_rm = (
        torch.empty((num_experts, 2 * inter, hidden // 16), dtype=torch.float32, device=device)
        .uniform_(0.125, 0.75, generator=gen)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    w2_sf_rm = (
        torch.empty((num_experts, hidden, inter // 16), dtype=torch.float32, device=device)
        .uniform_(0.125, 0.75, generator=gen)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    w13_sf = _swizzle_sf_128x4(w13_sf_rm)
    w2_sf = _swizzle_sf_128x4(w2_sf_rm)

    w13_gscale = torch.full((num_experts,), 16.0, dtype=torch.float32, device=device)
    w2_gscale = torch.full((num_experts,), 16.0, dtype=torch.float32, device=device)
    a1_gscale = torch.full((num_experts,), 4.0, dtype=torch.float32, device=device)
    a2_gscale = torch.full((num_experts,), 4.0, dtype=torch.float32, device=device)
    g1_alpha = 1.0 / (a1_gscale * w13_gscale)
    g2_alpha = 1.0 / (a2_gscale * w2_gscale)

    return {
        "w13": w13,
        "w13_sf": w13_sf,
        "w13_sf_rm": w13_sf_rm,
        "w13_gscale": w13_gscale,
        "g1_alpha": g1_alpha,
        "a1_gscale": a1_gscale,
        "w2": w2,
        "w2_sf": w2_sf,
        "w2_sf_rm": w2_sf_rm,
        "w2_gscale": w2_gscale,
        "g2_alpha": g2_alpha,
        "a2_gscale": a2_gscale,
    }


def _ref_nvfp4_swiglu_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    bundle: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Exact FP32 dequantized SwiGLU MoE reference for accuracy verification."""
    m, hidden = x.shape
    top_k = topk_ids.shape[1]
    inter = bundle["w2"].shape[2] * 2
    out = torch.zeros((m, hidden), dtype=torch.float32, device=x.device)
    x_f32 = x.to(torch.float32)

    active_experts = torch.unique(topk_ids).tolist()
    for eid in active_experts:
        if eid < 0:
            continue
        w13_e = _dequant_nvfp4_matrix(
            bundle["w13"][eid : eid + 1],
            bundle["w13_sf_rm"][eid : eid + 1],
            bundle["w13_gscale"][eid : eid + 1],
        )[0]  # [2*I, H]
        w2_e = _dequant_nvfp4_matrix(
            bundle["w2"][eid : eid + 1],
            bundle["w2_sf_rm"][eid : eid + 1],
            bundle["w2_gscale"][eid : eid + 1],
        )[0]  # [H, I]
        w_up = w13_e[:inter]
        w_gt = w13_e[inter:]
        tok_idx, slot_idx = torch.where(topk_ids == eid)
        for ti, si in zip(tok_idx.tolist(), slot_idx.tolist()):
            up = F.linear(x_f32[ti], w_up)
            gt = F.linear(x_f32[ti], w_gt)
            act = F.silu(gt) * up
            y = F.linear(act, w2_e)
            out[ti] += topk_weights[ti, si] * y
    return out.to(torch.bfloat16)


def _measure_cold_l2_us(
    fn,
    *,
    l2_flush_buf: torch.Tensor,
    warmup: int = 10,
    iters: int = 50,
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
    shapes: tuple[tuple[str, int, int, int, int], ...] = (
        ("Qwen4-35B", 256, 8, 2048, 512),
        ("Venus-125B", 512, 10, 2560, 640),
    ),
    m_values: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    warmup: int = 10,
    iters: int = 50,
) -> list[dict[str, float | int | str]]:
    """Verify accuracy (cosine sim & max abs err) and benchmark Cold-L2 latency vs qf_moe / qf_moe_tc."""
    device = torch.device("cuda")
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_nvfp4_transposed"):
        raise RuntimeError("qfuse_ext.qf_moe_nvfp4_transposed is not available")

    has_dp4a = hasattr(ext, "nvfp4_moe_decode") and hasattr(ext, "nvfp4_moe_prealloc")
    has_tc = hasattr(ext, "nvfp4_moe_tc_decode") and hasattr(ext, "nvfp4_moe_tc_prealloc")
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)  # 256 MiB

    results: list[dict[str, float | int | str]] = []
    for name, e, k, hidden, inter in shapes:
        bundle = _make_synthetic_nvfp4_moe(
            num_experts=e, hidden=hidden, inter=inter, device=device, seed=1234
        )
        prealloc(
            bundle["w13"],
            max_m_cap=max(m_values),
            hidden=hidden,
            inter=inter,
            top_k=k,
            num_experts=e,
        )
        if has_tc:
            ext.nvfp4_moe_tc_prealloc(bundle["w13"], hidden, inter, k, e)
        if has_dp4a and (hidden, inter, k) in ((2048, 512, 8), (2560, 640, 10)):
            ext.nvfp4_moe_prealloc(bundle["w13"], 8)

        print(f"\n=== {name} (E={e}, K={k}, H={hidden}, I={inter}) ===")
        for m in m_values:
            gen = torch.Generator(device=device)
            gen.manual_seed(1000 + m)
            x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
            scores = torch.randn((m, e), dtype=torch.float32, device=device, generator=gen)
            topv, topi = torch.topk(scores, k=k, dim=-1)
            topk_ids = topi.to(torch.int32).contiguous()
            topk_w = torch.softmax(topv, dim=-1).to(torch.float32).contiguous()

            y_trans = nvfp4_decode_tc_sm120(
                x,
                topk_ids,
                topk_w,
                bundle["w13"],
                bundle["w13_sf"],
                bundle["g1_alpha"],
                bundle["a1_gscale"],
                bundle["w2"],
                bundle["w2_sf"],
                bundle["g2_alpha"],
                bundle["a2_gscale"],
            )
            y_ref = _ref_nvfp4_swiglu_moe(x, topk_ids, topk_w, bundle)
            cos_ref = F.cosine_similarity(
                y_trans.float().flatten(), y_ref.float().flatten(), dim=0
            ).item()
            max_err_ref = (y_trans.float() - y_ref.float()).abs().max().item()

            cos_tc = float("nan")
            max_err_tc = float("nan")
            tc_us = float("nan")
            dp4a_us = float("nan")

            if has_tc:
                y_tc = ext.nvfp4_moe_tc_decode(
                    x,
                    topk_ids,
                    topk_w,
                    bundle["w13"],
                    bundle["w13_sf"],
                    bundle["g1_alpha"],
                    bundle["a1_gscale"],
                    bundle["w2"],
                    bundle["w2_sf"],
                    bundle["g2_alpha"],
                    bundle["a2_gscale"],
                )
                cos_tc = F.cosine_similarity(
                    y_trans.float().flatten(), y_tc.float().flatten(), dim=0
                ).item()
                max_err_tc = (y_trans.float() - y_tc.float()).abs().max().item()
                tc_us, _, _ = _measure_cold_l2_us(
                    lambda: ext.nvfp4_moe_tc_decode(
                        x,
                        topk_ids,
                        topk_w,
                        bundle["w13"],
                        bundle["w13_sf"],
                        bundle["g1_alpha"],
                        bundle["a1_gscale"],
                        bundle["w2"],
                        bundle["w2_sf"],
                        bundle["g2_alpha"],
                        bundle["a2_gscale"],
                    ),
                    l2_flush_buf=l2_flush,
                    warmup=warmup,
                    iters=iters,
                )

            if has_dp4a and m <= 8 and (hidden, inter, k) in ((2048, 512, 8), (2560, 640, 10)):
                dp4a_us, _, _ = _measure_cold_l2_us(
                    lambda: ext.nvfp4_moe_decode(
                        x,
                        topk_ids,
                        topk_w,
                        bundle["w13"],
                        bundle["w13_sf"],
                        bundle["g1_alpha"],
                        bundle["a1_gscale"],
                        bundle["w2"],
                        bundle["w2_sf"],
                        bundle["g2_alpha"],
                        bundle["a2_gscale"],
                    ),
                    l2_flush_buf=l2_flush,
                    warmup=warmup,
                    iters=iters,
                )

            trans_us, trans_p10, trans_p90 = _measure_cold_l2_us(
                lambda: nvfp4_decode_tc_sm120(
                    x,
                    topk_ids,
                    topk_w,
                    bundle["w13"],
                    bundle["w13_sf"],
                    bundle["g1_alpha"],
                    bundle["a1_gscale"],
                    bundle["w2"],
                    bundle["w2_sf"],
                    bundle["g2_alpha"],
                    bundle["a2_gscale"],
                ),
                l2_flush_buf=l2_flush,
                warmup=warmup,
                iters=iters,
            )

            print(
                f"  M={m:2d} | transposed={trans_us:6.1f} us (p10={trans_p10:5.1f}, p90={trans_p90:5.1f}) "
                f"| qf_moe_tc={tc_us:6.1f} us | qf_moe={dp4a_us:6.1f} us "
                f"| cos(ref)={cos_ref:.5f} maxErr(ref)={max_err_ref:.4f} "
                f"| cos(tc)={cos_tc:.5f} maxErr(tc)={max_err_tc:.4f}"
            )
            results.append(
                {
                    "model": name,
                    "M": m,
                    "transposed_us": trans_us,
                    "qf_moe_tc_us": tc_us,
                    "qf_moe_us": dp4a_us,
                    "cos_ref": cos_ref,
                    "max_err_ref": max_err_ref,
                    "cos_tc": cos_tc,
                    "max_err_tc": max_err_tc,
                }
            )
    return results


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify & Cold-L2 benchmark SM120 Transposed NVFP4 Decode MoE"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    verify_and_benchmark(warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    _main()
