"""Day-0 SM120 Cold-L2 W8A16 `wide_gemm` Autotuner (`quasar tune-gemm`).

Reads any HuggingFace model's `config.json` (Qwen4Exp / Qwen4 Flash-Next, Gemma-4,
GLM-4.7/5 MLA/KDA/MoE, DeepSeek-V3/V4 MLA/MoE, or generic Llama/Qwen3/Hunyuan)
plus an optional DFlash2 draft `config.json`, extracts all online rowwise-FP8 dense
and draft linear `(N, K)` shapes, and sweeps `quasar.kernels.wide_gemm` `tile` +
`splitk` configs across `M in {32, 48, 64, 96, 128}` using a 200 MB L2 cache flush
on RTX PRO 6000 / Blackwell SM120 GPUs.

Enables 60-second Day-0 kernel tuning when new models (e.g. Qwen4 Flash-Next) release:
  quasar tune-gemm --config /path/to/config.json --draft-config /path/to/draft/config.json
"""
from __future__ import annotations

import argparse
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


def _load_config_bundle(model_dir_or_file: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(root_config, text_config)` from a model directory or config.json path."""
    cfg_path = (
        os.path.join(model_dir_or_file, "config.json")
        if os.path.isdir(model_dir_or_file)
        else model_dir_or_file
    )
    with open(cfg_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    text_cfg = raw.get("text_config")
    return raw, (text_cfg if isinstance(text_cfg, dict) else raw)


def _load_text_config(model_dir: str) -> dict[str, Any]:
    _, text_cfg = _load_config_bundle(model_dir)
    return text_cfg


def extract_shapes_from_config(
    config_path: str,
    draft_config_path: str | None = None,
    *,
    hot_vocab_rows: int = 99328,
) -> list[tuple[str, int, int]]:
    """Extract unique `(label, N, K)` online-FP8 linear shapes from HF config.json files.

    Supports:
      - Qwen4Exp / Qwen4 Flash-Next (gated QKV, GDN linear attention, PLE key/value
        projections, shared & routed MoE experts, FR-Spec hot vocab, lm_head)
      - Gemma-4 MoE / multimodal (standard + `attention_k_eq_v` + `global_head_dim`,
        dense `intermediate_size` + `moe_intermediate_size`)
      - GLM-4.7/5 & DeepSeek-V3/V4 MLA/MoE (`q_lora_rank`, `kv_lora_rank`, `o_lora_rank`,
        `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`, KDA `linear_attn_config`,
        shared + routed experts, dense first-k MLP)
      - Generic Llama / Qwen3 / Mistral / Hunyuan dense & MoE configs
      - Optional DFlash2 draft `config.json` (`dflash_qkv`, `dflash_o_proj`,
        `dflash_gate_up`, `dflash_down`, `dflash_fc`, `dflash_lm_head`).
    """
    raw_cfg, cfg = _load_config_bundle(config_path)
    seen: set[tuple[int, int]] = set()
    shapes: list[tuple[str, int, int]] = []

    def _add(label: str, n: int | None, k: int | None) -> None:
        if not n or not k or n <= 0 or k <= 0:
            return
        key = (int(n), int(k))
        if key not in seen:
            seen.add(key)
            shapes.append((label, key[0], key[1]))

    model_types = {
        str(raw_cfg.get("model_type") or "").lower(),
        str(cfg.get("model_type") or "").lower(),
    }
    archs = {str(a).lower() for a in (raw_cfg.get("architectures") or ())}
    is_qwen_gated_q = (
        any(mt.startswith(("qwen4", "qwen3_5", "qwen3_next")) for mt in model_types)
        or any(a.startswith(("qwen4", "qwen3_5", "qwen3next")) for a in archs)
        or bool(cfg.get("attn_output_gate"))
    )

    h = int(cfg.get("hidden_size") or 0)
    vocab = int(cfg.get("vocab_size") or raw_cfg.get("vocab_size") or 0)
    n_heads = int(cfg.get("num_attention_heads") or 0)
    n_kv = int(cfg.get("num_key_value_heads") or n_heads)
    head_dim = int(cfg.get("head_dim") or (h // n_heads if n_heads else 0))

    kv_lora_rank = int(cfg.get("kv_lora_rank") or 0)
    q_lora_rank = int(cfg.get("q_lora_rank") or 0)
    o_lora_rank = int(cfg.get("o_lora_rank") or 0)
    qk_nope_hd = int(cfg.get("qk_nope_head_dim") or 0)
    qk_rope_hd = int(cfg.get("qk_rope_head_dim") or 0)
    v_hd = int(cfg.get("v_head_dim") or qk_nope_hd or head_dim)
    is_mla = kv_lora_rank > 0 and (qk_nope_hd > 0 or qk_rope_hd > 0)

    if h > 0:
        # 1. Attention projections: MLA (DeepSeek-V3/V4, GLM-4.7/5) vs Standard/GQA/Gemma4/Qwen4
        if is_mla and n_heads > 0:
            qk_hd = qk_nope_hd + qk_rope_hd
            if q_lora_rank > 0:
                _add("mla_qkv_a_proj", q_lora_rank + kv_lora_rank + qk_rope_hd, h)
                _add("mla_q_a_proj", q_lora_rank, h)
                if qk_hd > 0:
                    _add("mla_q_b_proj", n_heads * qk_hd, q_lora_rank)
            else:
                if qk_hd > 0:
                    _add("mla_q_proj", n_heads * qk_hd, h)
                _add("mla_kv_a_proj", kv_lora_rank + qk_rope_hd, h)
            if qk_nope_hd + v_hd > 0:
                _add("mla_kv_b_proj", n_heads * (qk_nope_hd + v_hd), kv_lora_rank)
            if o_lora_rank > 0 and v_hd > 0:
                _add("mla_o_a_proj", o_lora_rank, n_heads * v_hd)
                _add("mla_o_b_proj", h, o_lora_rank)
            elif v_hd > 0:
                _add("mla_o_proj", h, n_heads * v_hd)
        elif n_heads > 0 and head_dim > 0:
            q_dim = n_heads * head_dim
            kv_dim = n_kv * head_dim
            # Qwen4 / QSA attention uses gated Q (2x q_dim) + K + V; standard GQA uses q_dim + 2*kv_dim.
            qkv_n = (2 * q_dim + 2 * kv_dim) if is_qwen_gated_q else (q_dim + 2 * kv_dim)
            _add("attn_qkv", qkv_n, h)
            # Gemma-4 full-attention layers with attention_k_eq_v=True omit v_proj (q_dim + kv_dim).
            if cfg.get("attention_k_eq_v"):
                _add("attn_qkv_keqv", q_dim + kv_dim, h)
            _add("attn_o_proj", h, q_dim)

            # Gemma-4 global attention layers may use a distinct global_head_dim / num_global_key_value_heads.
            g_hd = int(cfg.get("global_head_dim") or 0)
            if g_hd > 0 and g_hd != head_dim:
                g_kv = int(cfg.get("num_global_key_value_heads") or n_kv)
                gq_dim = n_heads * g_hd
                gkv_dim = g_kv * g_hd
                gqkv_n = (gq_dim + gkv_dim) if cfg.get("attention_k_eq_v") else (gq_dim + 2 * gkv_dim)
                _add("attn_global_qkv", gqkv_n, h)
                _add("attn_global_o_proj", h, gq_dim)

        # 2. GDN linear attention projections (Qwen4Exp / Qwen3.5 / Qwen4 Flash-Next)
        gdn_v = int(cfg.get("linear_value_head_dim") or 0) * int(cfg.get("linear_num_value_heads") or 0)
        gdn_k = int(cfg.get("linear_key_head_dim") or 0) * int(cfg.get("linear_num_key_heads") or 0)
        if gdn_v > 0:
            _add("gdn_in_proj_qkvz", 2 * gdn_k + 2 * gdn_v if gdn_k > 0 else 4 * gdn_v, h)
            _add("gdn_out_proj", h, gdn_v)

        # 2b. KDA linear attention projections (GLM-5-Next `linear_attn_config`)
        lin_cfg = cfg.get("linear_attn_config")
        if isinstance(lin_cfg, dict):
            kda_hd = int(lin_cfg.get("head_dim") or 0)
            kda_nh = int(lin_cfg.get("num_heads") or 0)
            kda_dim = kda_hd * kda_nh
            if kda_dim > 0:
                _add("kda_in_proj_qkv", 3 * kda_dim, h)
                _add("kda_out_proj", h, kda_dim)

        # 3. PLE projections (Qwen4Exp `ple_embed_dim`, `hc_count`)
        ple_dim = int(cfg.get("ple_embed_dim") or raw_cfg.get("ple_embed_dim") or 0)
        if ple_dim > 0:
            hc_count = int(cfg.get("hc_count") or raw_cfg.get("hc_count") or 4)
            _add("ple_key_proj", h * hc_count, ple_dim)
            _add("ple_value_proj", h, ple_dim)

        # 4. MLP / Shared expert / MoE expert projections
        moe_i = int(cfg.get("moe_intermediate_size") or 0)
        shared_i = int(cfg.get("shared_expert_intermediate_size") or 0)
        n_shared = int(cfg.get("n_shared_experts") or 0)
        if shared_i <= 0 and n_shared > 0 and moe_i > 0:
            shared_i = n_shared * moe_i
        elif shared_i <= 0 and moe_i > 0 and is_qwen_gated_q:
            shared_i = moe_i
        dense_i = int(cfg.get("intermediate_size") or 0)

        if shared_i > 0:
            _add("shared_gate_up", 2 * shared_i, h)
            _add("shared_down", h, shared_i)
            _add("shared_half", shared_i, h)
        if moe_i > 0 and moe_i != shared_i:
            _add("moe_expert_gate_up", 2 * moe_i, h)
            _add("moe_expert_down", h, moe_i)
        if dense_i > 0:
            _add("mlp_gate_up", 2 * dense_i, h)
            _add("mlp_down", h, dense_i)

        # 5. FR-Spec dynamic hot head + full lm_head
        if hot_vocab_rows > 0 and vocab > hot_vocab_rows:
            _add("frspec_dyn_head", hot_vocab_rows, h)
        if vocab > 0:
            _add("lm_head", vocab, h)

    if draft_config_path:
        _, dcfg = _load_config_bundle(draft_config_path)
        dh = int(dcfg.get("hidden_size") or h)
        di = int(dcfg.get("intermediate_size") or 0)
        dn_heads = int(dcfg.get("num_attention_heads") or 0)
        dn_kv = int(dcfg.get("num_key_value_heads") or dn_heads)
        d_hd = int(dcfg.get("head_dim") or (dh // dn_heads if dn_heads else 0))
        dflash_sub = dcfg.get("dflash_config") or {}
        n_target_ids = len(dflash_sub.get("target_layer_ids") or ()) or int(dcfg.get("num_hidden_layers") or 5)
        d_vocab = int(dcfg.get("vocab_size") or 0)
        if dh > 0:
            if dn_heads > 0 and d_hd > 0:
                dq_dim = dn_heads * d_hd
                dkv_dim = dn_kv * d_hd
                _add("dflash_qkv", dq_dim + 2 * dkv_dim, dh)
                _add("dflash_o_proj", dh, dq_dim)
            if di > 0:
                _add("dflash_gate_up", 2 * di, dh)
                _add("dflash_down", dh, di)
            if h > 0 and n_target_ids > 0:
                _add("dflash_fc", dh, h * n_target_ids)
            if d_vocab > 0 and d_vocab != vocab:
                _add("dflash_lm_head", d_vocab, dh)

    return shapes


def extract_model_shapes(
    model_path: str,
    draft_model_path: str | None = None,
    *,
    hot_vocab_rows: int = 99328,
) -> list[tuple[str, int, int]]:
    """Backwards-compatible alias for `extract_shapes_from_config`."""
    return extract_shapes_from_config(
        model_path,
        draft_model_path,
        hot_vocab_rows=hot_vocab_rows,
    )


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
            cands: list[tuple[Any, ...]] = list(TILE_CANDIDATES)
            # FP16_MMA=True tile candidates (+ split-K=2/4 for narrow-N shapes)
            for tc in TILE_CANDIDATES:
                cands.append((*tc, False, True))
                bm, bn, bk = tc[1], tc[2], tc[3]
                if bm <= 32 and bn <= 128 and K >= 1024 and N <= 4096:
                    for sk in (2, 4):
                        if wg._tile_splitk_fits(M, N, sk) and (K // bk) >= sk:
                            cands.append((*tc, False, True, sk))
            if M <= 64:
                mpad = 32 if M <= 32 else 64
                for sc in SPLITK_CANDIDATES:
                    cfg_bf16 = (*sc, mpad)
                    if wg._splitk_fits(N, cfg_bf16, M):
                        cands.append(cfg_bf16)
                        cands.append((*sc, mpad, True))
            if label != "lm_head" and M % 16 == 0 and N % 16 == 0 and K % 16 == 0:
                cands.append(("fp8tc",))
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quasar tune-gemm",
        description="Day-0 SM120 cold-L2 wide_gemm autotuner from any HF model/draft config.json",
    )
    parser.add_argument(
        "--config",
        "--model-path",
        dest="config_path",
        required=True,
        help="Target model directory or config.json path",
    )
    parser.add_argument(
        "--draft-config",
        "--draft-model-path",
        dest="draft_config_path",
        default=None,
        help="Optional DFlash2 draft model directory or config.json path",
    )
    parser.add_argument("--m-buckets", default="32,48,64,96,128")
    parser.add_argument("--hot-vocab-rows", type=int, default=99328)
    parser.add_argument("--l2-flush-mb", type=int, default=200)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    shapes = extract_shapes_from_config(
        args.config_path,
        args.draft_config_path,
        hot_vocab_rows=args.hot_vocab_rows,
    )
    m_buckets = tuple(int(x.strip()) for x in args.m_buckets.split(",") if x.strip()) or DEFAULT_M_BUCKETS
    print(
        f"[quasar tune-gemm] Extracted {len(shapes)} unique (N, K) shapes "
        f"for M buckets {list(m_buckets)} (L2 flush {args.l2_flush_mb} MB):"
    )
    for label, n, k in shapes:
        print(f"  - {label:20s}: N={n:<6d} K={k:<5d}")
    if args.dry_run:
        return 0
    results = run_cold_l2_sweep(
        shapes,
        m_buckets=m_buckets,
        l2_flush_mb=args.l2_flush_mb,
        iters=args.iters,
    )
    if args.out:
        serializable = {f"{n},{k},{m}": v for (n, k, m), v in results.items()}
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(serializable, fh, indent=2)
        print(f"[quasar tune-gemm] Wrote sweep JSON -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
