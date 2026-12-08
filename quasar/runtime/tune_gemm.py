"""Day-0 SM120 Cold-L2 W8A16 `wide_gemm` Autotuner (`quasar tune-gemm`).

Reads any HuggingFace model's `config.json` (plus optional DFlash2 draft `config.json`),
extracts all online rowwise-FP8 dense & draft linear `(N, K)` shapes, and sweeps
`quasar.kernels.wide_gemm` `tile` + `splitk` configs across `M in {32, 48, 64, 96, 128}`
using a 200 MB L2 cache flush on RTX PRO 6000 / Blackwell SM120 GPUs.

Enables 60-second Day-0 kernel tuning when new models (e.g. Qwen4 Flash-Next) release.
"""
from __future__ import annotations

import json
import os
from typing import Any


TILE_CANDIDATES: tuple[tuple[Any, ...], ...] = (
    ("tile", 16, 32, 128, 4, 3),
    ("tile", 16, 32, 256, 4, 3),
    ("tile", 16, 64, 128, 4, 3),
    ("tile", 16, 64, 256, 4, 3),
    ("tile", 32, 64, 128, 4, 3),
    ("tile", 32, 64, 256, 4, 3),
    ("tile", 32, 128, 128, 8, 3),
    ("tile", 32, 128, 256, 8, 3),
    ("tile", 64, 64, 128, 4, 3),
    ("tile", 64, 128, 128, 8, 3),
    ("tile", 64, 128, 256, 8, 3),
)

SPLITK_CANDIDATES: tuple[tuple[Any, ...], ...] = (
    ("splitk", 16, 128, 4, 4, 3),
    ("splitk", 32, 256, 2, 4, 3),
    ("splitk", 32, 256, 4, 4, 3),
    ("splitk", 64, 256, 2, 8, 3),
    ("splitk", 64, 256, 4, 8, 3),
)

DEFAULT_M_BUCKETS: tuple[int, ...] = (32, 48, 64, 96, 128)


def _load_text_config(model_dir: str) -> dict[str, Any]:
    cfg_path = os.path.join(model_dir, "config.json") if os.path.isdir(model_dir) else model_dir
    with open(cfg_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    text_cfg = raw.get("text_config")
    return text_cfg if isinstance(text_cfg, dict) else raw


def extract_model_shapes(
    model_path: str,
    draft_model_path: str | None = None,
    *,
    hot_vocab_rows: int = 99328,
) -> list[tuple[str, int, int]]:
    """Extract unique `(label, N, K)` online-FP8 linear shapes from HF config.json files."""
    cfg = _load_text_config(model_path)
    seen: set[tuple[int, int]] = set()
    shapes: list[tuple[str, int, int]] = []

    def _add(label: str, n: int | None, k: int | None) -> None:
        if not n or not k or n <= 0 or k <= 0:
            return
        key = (int(n), int(k))
        if key not in seen:
            seen.add(key)
            shapes.append((label, key[0], key[1]))

    h = int(cfg.get("hidden_size") or 0)
    vocab = int(cfg.get("vocab_size") or 0)
    n_heads = int(cfg.get("num_attention_heads") or 0)
    n_kv = int(cfg.get("num_key_value_heads") or n_heads)
    head_dim = int(cfg.get("head_dim") or (h // n_heads if n_heads else 0))
    shared_i = int(cfg.get("shared_expert_intermediate_size") or cfg.get("moe_intermediate_size") or 0)

    if h > 0:
        if n_heads > 0 and head_dim > 0:
            q_dim = n_heads * head_dim
            kv_dim = n_kv * head_dim
            # Qwen4 / QSA attention uses gated Q (2x q_dim) + K + V when partial/gated, else q_dim + 2*kv_dim.
            qkv_n = (2 * q_dim + 2 * kv_dim) if str(cfg.get("model_type") or "").startswith("qwen4") else (q_dim + 2 * kv_dim)
            _add("attn_qkv", qkv_n, h)
            _add("attn_o_proj", h, q_dim)
        # GDN linear attention projections if present
        gdn_v = int(cfg.get("linear_value_head_dim") or 0) * int(cfg.get("linear_num_value_heads") or 0)
        gdn_k = int(cfg.get("linear_key_head_dim") or 0) * int(cfg.get("linear_num_key_heads") or 0)
        if gdn_v > 0:
            _add("gdn_in_proj_qkvz", 2 * gdn_k + 2 * gdn_v if gdn_k > 0 else 4 * gdn_v, h)
            _add("gdn_out_proj", h, gdn_v)
        if shared_i > 0:
            _add("shared_gate_up", 2 * shared_i, h)
            _add("shared_down", h, shared_i)
            _add("shared_half", shared_i, h)
        if hot_vocab_rows > 0 and vocab > hot_vocab_rows:
            _add("frspec_dyn_head", hot_vocab_rows, h)
        if vocab > 0:
            _add("lm_head", vocab, h)

    if draft_model_path:
        dcfg = _load_text_config(draft_model_path)
        dh = int(dcfg.get("hidden_size") or h)
        di = int(dcfg.get("intermediate_size") or 0)
        dn_heads = int(dcfg.get("num_attention_heads") or 0)
        d_hd = int(dcfg.get("head_dim") or (dh // dn_heads if dn_heads else 0))
        dflash_sub = dcfg.get("dflash_config") or {}
        n_target_ids = len(dflash_sub.get("target_layer_ids") or ()) or int(dcfg.get("num_hidden_layers") or 5)
        if dh > 0:
            if dn_heads > 0 and d_hd > 0:
                _add("dflash_o_proj", dh, dn_heads * d_hd)
            if di > 0:
                _add("dflash_gate_up", 2 * di, dh)
                _add("dflash_down", dh, di)
            if h > 0 and n_target_ids > 0:
                _add("dflash_fc", dh, h * n_target_ids)

    return shapes


def run_cold_l2_sweep(
    shapes: list[tuple[str, int, int]],
    *,
    m_buckets: tuple[int, ...] = DEFAULT_M_BUCKETS,
    l2_flush_mb: int = 200,
    iters: int = 10,
) -> dict[tuple[int, int, int], dict[str, Any]]:
    """Run a real cold-L2 SM120 sweep for each `(label, N, K)` across `m_buckets`."""
    import torch
    from quasar.kernels import wide_gemm as wg

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live `quasar tune-gemm` sweep (use --dry-run offline).")
    device = torch.device("cuda")
    wg.prealloc(device)
    flush_buf = torch.empty((l2_flush_mb * 1024 * 1024) // 4, dtype=torch.int32, device=device)

    def _bench(fn, warmup: int = 2, n_iters: int = iters) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_iters):
            flush_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2]

    results: dict[tuple[int, int, int], dict[str, Any]] = {}
    for label, N, K in shapes:
        w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.02
        scale = w_bf16.abs().amax(dim=1).float().clamp(min=1e-6) / 448.0
        w_fp8 = (w_bf16.float() / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        for M in m_buckets:
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            y = torch.empty((M, N), dtype=torch.bfloat16, device=device)
            t_bf16 = _bench(lambda: torch.matmul(x, w_bf16.T), warmup=2, n_iters=max(6, iters))
            cur_cfg = wg.plan(M, N, K)
            t_cur = _bench(lambda: wg.w8a16_gemv_wide(x, w_fp8, scale, cfg=cur_cfg, out=y, tag="cur"), warmup=2)
            best_t, best_cfg = t_cur, cur_cfg
            cands = list(TILE_CANDIDATES)
            if M <= 64:
                mpad = 32 if M <= 32 else 64
                for sc in SPLITK_CANDIDATES:
                    cfg = (*sc, mpad)
                    if wg._splitk_fits(N, cfg):
                        cands.append(cfg)
            for cfg in cands:
                try:
                    t = _bench(lambda c=cfg: wg.w8a16_gemv_wide(x, w_fp8, scale, cfg=c, out=y, tag="sw"), warmup=1, n_iters=max(6, iters - 2))
                    if t < best_t:
                        best_t, best_cfg = t, cfg
                except Exception:
                    pass
            results[(N, K, M)] = {
                "label": label,
                "cfg": best_cfg,
                "best_us": round(best_t, 2),
                "cur_us": round(t_cur, 2),
                "bf16_us": round(t_bf16, 2),
                "speedup_vs_bf16": round(t_bf16 / best_t, 2) if best_t > 0 else 1.0,
                "speedup_vs_cur": round(t_cur / best_t, 2) if best_t > 0 else 1.0,
            }
            print(
                f"  ({N:6d}, {K:5d}, {M:3d}): {best_cfg!r},  "
                f"# {label} {best_t:.1f} us ({t_bf16 / best_t:.2f}x bf16, {t_cur / best_t:.2f}x cur)"
            )
    return results
