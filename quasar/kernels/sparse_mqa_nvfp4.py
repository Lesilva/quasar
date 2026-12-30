# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120 NVFP4 Sparse-MQA KV Storage (288B/tok) & PTX Tensor-Core Attention.

Compresses Mistral 5 / NemoChonk-Nano Sparse-MQA KV cache from 528B FP8 -> 288B NVFP4
per slot per layer (420B total including 132B index key vs 660B FP8 -> +57% GPU KV capacity,
unlocking ~7.2M-7.5M GPU KV tokens on 1x RTX PRO 6000 96GB!).

288-byte row layout (16B-aligned, matches ``quasar/csrc/sparse_mqa_sm120.cu``):
  [0..127]   K E2M1 codes  (256 dims packed, even=lo nibble, odd=hi nibble)
  [128..143] K E4M3 scales (16 block-16 scales, pure float8_e4m3fn, no global scale)
  [144..271] V E2M1 codes  (256 dims packed, even=lo nibble, odd=hi nibble)
  [272..287] V E4M3 scales (16 block-16 scales, pure float8_e4m3fn, no global scale)
"""

from __future__ import annotations

import functools
import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

NVFP4_ROW_BYTES = 288
FP8_ROW_BYTES = 528
_HALF_ROW_BYTES = 144
_HEAD_DIM = 256
_BLOCK = 16
_NUM_BLOCKS = _HEAD_DIM // _BLOCK  # 16

_OFF_VALUES = frozenset(("0", "false", "no", "off"))
_LOGGED_ACTIVE = False
_LOGGED_FP8_ACTIVE = False
_LOGGED_PACK_CUDA = False
_LOGGED_FP8_PACK_CUDA = False
_PACK_EXT_TRIED = False
_PACK_EXT_FN = None
_FP8_PACK_EXT_TRIED = False
_FP8_PACK_EXT_FN = None


def sparse_mqa_nvfp4_enabled() -> bool:
    return os.environ.get("QUASAR_SPARSE_MQA_NVFP4", "1").strip().lower() not in _OFF_VALUES


def sparse_mqa_fp8_enabled() -> bool:
    """Return True iff native SM120 AOT PTX FP8-KV Sparse-MQA reader/packer is enabled."""
    if os.environ.get("QUASAR_SPARSE_MQA_FP8", "1").strip().lower() in _OFF_VALUES:
        return False
    if not _is_sm12x_device():
        return False
    try:
        from quasar.runtime.moe import _load_ext

        ext = _load_ext()
        return ext is not None and hasattr(ext, "sparse_mqa_sm120_fp8_fwd")
    except Exception:
        return False


def sparse_mqa_kv_pack_cuda_enabled() -> bool:
    """Return True iff SM120 AOT PTX `qf_pack_sparse_mqa_nvfp4_kv_sm120` is enabled."""
    return (
        os.environ.get("QUASAR_SPARSE_MQA_KV_PACK_CUDA", "1").strip().lower()
        not in _OFF_VALUES
    )


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_pack_cuda_fn():
    global _PACK_EXT_TRIED, _PACK_EXT_FN
    if not _PACK_EXT_TRIED:
        _PACK_EXT_TRIED = True
        try:
            from quasar.runtime.moe import _load_ext

            ext = _load_ext()
            if ext is not None:
                _PACK_EXT_FN = getattr(ext, "qf_pack_sparse_mqa_nvfp4_kv_sm120", None)
        except Exception:
            _PACK_EXT_FN = None
    return _PACK_EXT_FN


def _get_fp8_pack_cuda_fn():
    global _FP8_PACK_EXT_TRIED, _FP8_PACK_EXT_FN
    if not _FP8_PACK_EXT_TRIED:
        _FP8_PACK_EXT_TRIED = True
        try:
            from quasar.runtime.moe import _load_ext

            ext = _load_ext()
            if ext is not None:
                _FP8_PACK_EXT_FN = getattr(ext, "qf_pack_sparse_mqa_fp8_kv_sm120", None)
        except Exception:
            _FP8_PACK_EXT_FN = None
    return _FP8_PACK_EXT_FN


def _pdl_enabled() -> bool:
    raw = os.environ.get("QUASAR_SPARSE_MQA_KV_PACK_PDL", "1")
    return raw.strip().lower() not in _OFF_VALUES


@triton.jit
def _e2m1_quant_16(x_pair_even, x_pair_odd, scale_inv):
    """Exact round-to-nearest E2M1 quantization of 8 even/odd pairs -> 8 packed bytes."""
    e_abs = tl.abs(x_pair_even * scale_inv)
    o_abs = tl.abs(x_pair_odd * scale_inv)

    # E2M1 positive levels: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    # Midpoints (round-to-nearest-even): 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    e_code = (
        (e_abs > 0.25).to(tl.uint8)
        + (e_abs >= 0.75).to(tl.uint8)
        + (e_abs > 1.25).to(tl.uint8)
        + (e_abs >= 1.75).to(tl.uint8)
        + (e_abs > 2.5).to(tl.uint8)
        + (e_abs >= 3.5).to(tl.uint8)
        + (e_abs > 5.0).to(tl.uint8)
    )
    e_sign = tl.where((x_pair_even < 0.0) & (e_code != 0), 8, 0).to(tl.uint8)
    e_nib = e_code | e_sign

    o_code = (
        (o_abs > 0.25).to(tl.uint8)
        + (o_abs >= 0.75).to(tl.uint8)
        + (o_abs > 1.25).to(tl.uint8)
        + (o_abs >= 1.75).to(tl.uint8)
        + (o_abs > 2.5).to(tl.uint8)
        + (o_abs >= 3.5).to(tl.uint8)
        + (o_abs > 5.0).to(tl.uint8)
    )
    o_sign = tl.where((x_pair_odd < 0.0) & (o_code != 0), 8, 0).to(tl.uint8)
    o_nib = o_code | o_sign

    return e_nib | (o_nib << 4)


@triton.jit
def _fused_store_nvfp4_kv_block16(
    K,
    V,
    Loc,
    Rows,
    stride_k,
    stride_v,
    stride_row,
):
    """Store one token's K (256) and V (256) into a 288B NVFP4 row (16 blocks of 16)."""
    row = tl.program_id(0).to(tl.int64)
    is_v = tl.program_id(1)  # 0 = K, 1 = V
    slot = tl.load(Loc + row).to(tl.int64)
    if slot < 0:
        return

    # 16 blocks x 8 pairs = 128 bytes
    blk = tl.arange(0, 16)[:, None]
    pair = tl.arange(0, 8)[None, :]
    even_col = blk * 16 + pair * 2
    odd_col = even_col + 1

    src_ptr = (V + row * stride_v) if is_v == 1 else (K + row * stride_k)
    x_even = tl.load(src_ptr + even_col).to(tl.float32)
    x_odd = tl.load(src_ptr + odd_col).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x_even), axis=1), tl.max(tl.abs(x_odd), axis=1))
    # Pure E4M3 block-16 scale (max E4M3 = 448.0, max E2M1 = 6.0)
    raw_sc = tl.minimum(amax / 6.0, 448.0)
    sc_e4m3 = raw_sc.to(tl.float8e4nv)
    sc_f32 = sc_e4m3.to(tl.float32)
    sc_inv = tl.where(sc_f32 > 0.0, 1.0 / sc_f32, 0.0)[:, None]

    packed = _e2m1_quant_16(x_even, x_odd, sc_inv)  # [16, 8] uint8

    dst_base = Rows + slot * stride_row + (144 if is_v == 1 else 0)
    code_off = blk * 8 + pair  # 0..127
    tl.store(dst_base + code_off, packed)
    tl.store(dst_base + 128 + tl.arange(0, 16), sc_e4m3.to(tl.uint8, bitcast=True))


def store_sparse_mqa_kv_nvfp4_triton(
    rows: torch.Tensor,
    loc: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """Reference Triton NVFP4 Sparse-MQA KV writer (288B/tok, block-16 E2M1 + E4M3)."""
    k_2d = k.view(-1, _HEAD_DIM)
    v_2d = v.view(-1, _HEAD_DIM)
    rows_2d = rows.view(-1, NVFP4_ROW_BYTES)
    assert k_2d.stride(-1) == 1 and v_2d.stride(-1) == 1
    assert rows_2d.dtype == torch.uint8 and rows_2d.stride(0) == NVFP4_ROW_BYTES
    n_tok = int(loc.numel())
    if n_tok == 0:
        return
    _fused_store_nvfp4_kv_block16[(n_tok, 2)](
        k_2d,
        v_2d,
        loc.contiguous(),
        rows_2d,
        k_2d.stride(0),
        v_2d.stride(0),
        rows_2d.stride(0),
        num_warps=4,
    )


def store_sparse_mqa_kv_nvfp4(
    rows: torch.Tensor,
    loc: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """Quantize BF16 K [T, 256] and V [T, 256] into 288B NVFP4 Sparse-MQA rows.

    Uses SM120 AOT PTX ``qf_pack_sparse_mqa_nvfp4_kv_sm120`` (hardware
    ``cvt.rn.satfinite.e2m1x2.f32`` + ``cvt.rn.satfinite.e4m3x2.f32`` + 128-bit
    ``st.global.cs.v4.u32`` + PDL) by default when ``QUASAR_SPARSE_MQA_KV_PACK_CUDA=1``,
    falling back to Triton ``_fused_store_nvfp4_kv_block16`` on non-SM12x or unaligned inputs.
    """
    global _LOGGED_PACK_CUDA
    k_2d = k.view(-1, _HEAD_DIM)
    v_2d = v.view(-1, _HEAD_DIM)
    rows_2d = rows.view(-1, NVFP4_ROW_BYTES)
    assert k_2d.stride(-1) == 1 and v_2d.stride(-1) == 1
    assert rows_2d.dtype == torch.uint8 and rows_2d.stride(0) == NVFP4_ROW_BYTES
    n_tok = int(loc.numel())
    if n_tok == 0:
        return

    if sparse_mqa_kv_pack_cuda_enabled() and _is_sm12x_device():
        fn = _get_pack_cuda_fn()
        if (
            fn is not None
            and k_2d.is_cuda
            and v_2d.is_cuda
            and rows_2d.is_cuda
            and loc.is_cuda
            and k_2d.dtype == torch.bfloat16
            and v_2d.dtype == torch.bfloat16
            and loc.dtype in (torch.int32, torch.int64)
            and k_2d.shape[0] == n_tok
            and v_2d.shape[0] == n_tok
            and (k_2d.stride(0) & 7) == 0
            and (v_2d.stride(0) & 7) == 0
            and (k_2d.data_ptr() & 15) == 0
            and (v_2d.data_ptr() & 15) == 0
            and (rows_2d.data_ptr() & 15) == 0
        ):
            if not _LOGGED_PACK_CUDA:
                _LOGGED_PACK_CUDA = True
                logger.info(
                    "Quasar: SM120 AOT PTX NVFP4 Sparse-MQA KV writer active "
                    "(cvt.rn.satfinite.e2m1x2.f32, 288B/tok, pdl=%s)",
                    _pdl_enabled(),
                )
            fn(rows_2d, loc.contiguous(), k_2d, v_2d, _pdl_enabled())
            return

    store_sparse_mqa_kv_nvfp4_triton(rows_2d, loc, k_2d, v_2d)


def sparse_mqa_sm120_nvfp4_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, None, None]:
    """Drop-in replacement for ``triton_sparse_mqa_fp8_fwd`` on 288B NVFP4 rows."""
    global _LOGGED_ACTIVE
    assert attn_sink is None, "SM120 NVFP4 Sparse-MQA does not support attn_sink"
    from quasar.runtime.moe import _load_ext

    ext = _load_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_sm120_nvfp4_fwd"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_sm120_nvfp4_fwd is not compiled in this Quasar build"
        )
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120 AOT PTX Tensor-Core NVFP4 Sparse-MQA active "
            "(288B/tok, H_q=%d, HD=256)",
            int(q.shape[1]),
        )
    res = ext.sparse_mqa_sm120_nvfp4_fwd(
        q,
        kv,
        indices,
        topk_length,
        float(sm_scale),
        out,
        int(num_splits) if num_splits is not None and num_splits > 0 else 0,
        True,
    )
    return res, None, None


def store_sparse_mqa_kv_fp8(
    rows: torch.Tensor,
    loc: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> bool:
    """Pack BF16 K [T, 256] and V [T, 256] into 528B SGLang FP8 rows on SM12x.

    Uses SM120 AOT PTX ``qf_pack_sparse_mqa_fp8_kv_sm120`` (exact 0-ULP match to
    Triton ``store_sparse_mqa_kv``: 512B E4M3FN + 4x FP32 power-of-2 scales) when
    ``QUASAR_SPARSE_MQA_FP8=1`` and ``QUASAR_SPARSE_MQA_KV_PACK_CUDA=1``.
    Returns ``True`` if handled, or ``False`` so caller falls back to Triton.
    """
    global _LOGGED_FP8_PACK_CUDA
    if (
        os.environ.get("QUASAR_SPARSE_MQA_FP8", "1").strip().lower() in _OFF_VALUES
        or not sparse_mqa_kv_pack_cuda_enabled()
        or not _is_sm12x_device()
    ):
        return False
    fn = _get_fp8_pack_cuda_fn()
    if fn is None:
        return False
    n_tok = int(loc.numel())
    if n_tok == 0:
        return True
    k_2d = k.view(-1, _HEAD_DIM)
    v_2d = v.view(-1, _HEAD_DIM)
    rows_2d = rows.view(-1, FP8_ROW_BYTES)
    if not (
        k_2d.is_cuda
        and v_2d.is_cuda
        and rows_2d.is_cuda
        and loc.is_cuda
        and k_2d.dtype == torch.bfloat16
        and v_2d.dtype == torch.bfloat16
        and rows_2d.dtype in (torch.uint8, torch.float8_e4m3fn)
        and loc.dtype in (torch.int32, torch.int64)
        and k_2d.shape[0] == n_tok
        and v_2d.shape[0] == n_tok
        and k_2d.stride(1) == 1
        and v_2d.stride(1) == 1
        and rows_2d.stride(1) == 1
        and (rows_2d.stride(0) & 15) == 0
        and (k_2d.stride(0) & 7) == 0
        and (v_2d.stride(0) & 7) == 0
        and (k_2d.data_ptr() & 15) == 0
        and (v_2d.data_ptr() & 15) == 0
        and (rows_2d.data_ptr() & 15) == 0
    ):
        return False
    if not _LOGGED_FP8_PACK_CUDA:
        _LOGGED_FP8_PACK_CUDA = True
        logger.info(
            "Quasar: SM120 AOT PTX FP8 Sparse-MQA KV writer active "
            "(cvt.rn.satfinite.e4m3x2.f32, 528B/tok, pdl=%s)",
            _pdl_enabled(),
        )
    fn(rows_2d, loc.contiguous(), k_2d, v_2d, _pdl_enabled())
    return True


def sparse_mqa_sm120_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, None, None]:
    """Drop-in replacement for ``triton_sparse_mqa_fp8_fwd`` on 528B FP8 rows."""
    global _LOGGED_FP8_ACTIVE
    assert attn_sink is None, "SM120 FP8 Sparse-MQA does not support attn_sink"
    from quasar.runtime.moe import _load_ext

    ext = _load_ext()
    if ext is None or not hasattr(ext, "sparse_mqa_sm120_fp8_fwd"):
        raise RuntimeError(
            "qfuse_ext.sparse_mqa_sm120_fp8_fwd is not compiled in this Quasar build"
        )
    if not _LOGGED_FP8_ACTIVE:
        _LOGGED_FP8_ACTIVE = True
        logger.info(
            "Quasar: SM120 AOT PTX Tensor-Core FP8 Sparse-MQA active "
            "(528B/tok, kVT=16, 4 CTAs/SM, H_q=%d, HD=256)",
            int(q.shape[1]),
        )
    res = ext.sparse_mqa_sm120_fp8_fwd(
        q,
        kv,
        indices,
        topk_length,
        float(sm_scale),
        out,
        int(num_splits) if num_splits is not None and num_splits > 0 else 0,
        True,
    )
    return res, None, None


def verify_and_benchmark_kv_pack(
    *,
    bench_ts: tuple[int, ...] = (1, 16, 256, 1024, 4096, 8192),
    warmup: int = 5,
    iters: int = 30,
    seed: int = 42,
) -> dict:
    """Verify bit-exactness & 256 MiB Cold-L2 speedup of AOT PTX KV pack vs Triton."""
    if not torch.cuda.is_available():
        raise RuntimeError("verify_and_benchmark_kv_pack requires a CUDA GPU")
    fn = _get_pack_cuda_fn()
    if fn is None:
        raise RuntimeError("qf_pack_sparse_mqa_nvfp4_kv_sm120 is not compiled in qfuse_ext")

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    results: dict = {"verify": [], "benchmark": []}
    print("[verify] SM120 AOT PTX `qf_pack_sparse_mqa_nvfp4_kv_sm120` vs Triton reference")
    for name, n_tok, loc_dtype, strided_qkv in (
        ("c1_i32", 1, torch.int32, False),
        ("m17_i64_strided", 17, torch.int64, True),
        ("prefill_4096_i32_strided", 4096, torch.int32, True),
    ):
        slots = n_tok + 16
        if strided_qkv:
            qkv = (torch.randn((n_tok, 4608), device=device, dtype=torch.float32, generator=gen) * 2.5).to(torch.bfloat16)
            k = qkv[:, 4096:4352]
            v = qkv[:, 4352:4608]
        else:
            k = (torch.randn((n_tok, 256), device=device, dtype=torch.float32, generator=gen) * 2.5).to(torch.bfloat16)
            v = (torch.randn((n_tok, 256), device=device, dtype=torch.float32, generator=gen) * 2.5).to(torch.bfloat16)
        if n_tok >= 4:
            k[0, :16] = 0.0
            v[1, 16:32] = -1e-6
            k[2, 32:48] = 3000.0  # saturate E4M3 scale at 448.0
        loc = torch.arange(n_tok, device=device, dtype=loc_dtype)
        if n_tok >= 8:
            loc[3] = -1  # negative slot must be skipped

        rows_tri = torch.full((slots, NVFP4_ROW_BYTES), 0xA5, dtype=torch.uint8, device=device)
        rows_cu = rows_tri.clone()
        store_sparse_mqa_kv_nvfp4_triton(rows_tri, loc, k, v)
        fn(rows_cu, loc, k, v, True)

        mismatches = int((rows_tri != rows_cu).sum().item())
        rec = {"name": name, "T": n_tok, "mismatched_bytes": mismatches, "total_bytes": rows_tri.numel()}
        results["verify"].append(rec)
        print(f"  {name:26s} | mismatched_bytes={mismatches}/{rows_tri.numel()}")
        assert mismatches == 0, f"Bit-exact mismatch on {name}: {mismatches} bytes differ"

    l2_flush = torch.empty((256 << 20) // 4, device=device, dtype=torch.int32)

    def _time_cold_us(call) -> float:
        for _ in range(warmup):
            call()
        torch.cuda.synchronize()
        vals = []
        for _ in range(iters):
            l2_flush.zero_()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            call()
            e1.record()
            torch.cuda.synchronize()
            vals.append(e0.elapsed_time(e1) * 1000.0)
        vals.sort()
        return vals[len(vals) // 2]

    print("\n[benchmark] 256 MiB Cold-L2 Latency (us): AOT PTX vs Triton NVFP4 KV Pack")
    print(f"  {'T':>6s} | {'Triton us':>10s} | {'PTX CUDA us':>11s} | {'Speedup':>8s} | {'Eff BW GB/s':>11s}")
    for n_tok in bench_ts:
        qkv = torch.randn((n_tok, 4608), device=device, dtype=torch.bfloat16)
        k = qkv[:, 4096:4352]
        v = qkv[:, 4352:4608]
        loc = torch.arange(n_tok, device=device, dtype=torch.int32)
        rows = torch.empty((n_tok, NVFP4_ROW_BYTES), dtype=torch.uint8, device=device)

        t_tri = _time_cold_us(lambda: store_sparse_mqa_kv_nvfp4_triton(rows, loc, k, v))
        t_cu = _time_cold_us(lambda: fn(rows, loc, k, v, True))
        bw = (n_tok * (512 + 512 + NVFP4_ROW_BYTES)) / (t_cu * 1e3)
        spd = t_tri / max(t_cu, 1e-3)
        results["benchmark"].append(
            {"T": n_tok, "triton_us": t_tri, "cuda_us": t_cu, "speedup": spd, "bw_gbs": bw}
        )
        print(f"  {n_tok:6d} | {t_tri:10.2f} | {t_cu:11.2f} | {spd:7.2f}x | {bw:11.1f}")
    return results


if __name__ == "__main__":
    verify_and_benchmark_kv_pack()
