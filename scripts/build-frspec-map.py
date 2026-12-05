#!/usr/bin/env python3
"""Build a model-aligned FR-Spec hot-vocab token map (.pt) for Quasar / SGLang.

Takes an existing frequency-ranked token map (e.g. mixed-96k.pt) and guarantees
that every special/added token defined in the target model's
``tokenizer_config.json`` is present while preserving an exact multiple-of-128
sorted unique ID list (default: 98,304 tokens = 96K).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch


def build_frspec_map(
    base_map_path: str,
    tokenizer_config_path: str,
    target_size: int = 98304,
    vocab_size: int | None = None,
) -> tuple[list[int], dict]:
    if target_size <= 0 or target_size % 128 != 0:
        raise ValueError(f"target_size must be a positive multiple of 128, got {target_size}")

    raw = torch.load(base_map_path, map_location="cpu", weights_only=True)
    if isinstance(raw, torch.Tensor):
        base_ids = [int(x) for x in raw.tolist()]
    else:
        base_ids = [int(x) for x in raw]

    with open(tokenizer_config_path, encoding="utf-8") as fh:
        tc = json.load(fh)
    added = tc.get("added_tokens_decoder") or {}
    special_ids = sorted(int(k) for k in added.keys())
    if vocab_size is not None:
        special_ids = [tid for tid in special_ids if 0 <= tid < vocab_size]
        base_ids = [tid for tid in base_ids if 0 <= tid < vocab_size]

    special_set = set(special_ids)
    min_special = min(special_ids) if special_ids else 10**9

    # Keep unique base IDs in sorted order.
    dedup_base = sorted(set(base_ids))
    base_set = set(dedup_base)
    missing_special = [tid for tid in special_ids if tid not in base_set]

    # Separate non-special base IDs from special IDs so we can preserve exact target_size.
    non_special = [tid for tid in dedup_base if tid not in special_set]
    keep_non_special_count = target_size - len(special_ids)
    if keep_non_special_count < 0:
        raise ValueError(
            f"special token count ({len(special_ids)}) exceeds target_size ({target_size})"
        )
    if len(non_special) < keep_non_special_count:
        # Backfill from lowest base IDs not yet present if base map was smaller.
        used = set(non_special) | special_set
        for cand in range(min_special):
            if cand not in used:
                non_special.append(cand)
                used.add(cand)
                if len(non_special) >= keep_non_special_count:
                    break
        non_special.sort()

    # Drop highest-ID tail BPE merges (lowest frequency in BPE merge order) if trimming.
    dropped = non_special[keep_non_special_count:]
    kept_non_special = non_special[:keep_non_special_count]

    final_ids = sorted(set(kept_non_special) | special_set)
    assert len(final_ids) == target_size, f"Expected {target_size}, got {len(final_ids)}"
    assert all(final_ids[i] < final_ids[i + 1] for i in range(len(final_ids) - 1))
    assert all(tid in set(final_ids) for tid in special_ids)

    stats = {
        "base_count": len(dedup_base),
        "target_size": target_size,
        "special_total": len(special_ids),
        "special_added": len(missing_special),
        "special_added_ids": missing_special,
        "tail_dropped": len(dropped),
        "tail_dropped_ids": dropped,
        "min_id": final_ids[0],
        "max_id": final_ids[-1],
    }
    return final_ids, stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build model-aligned FR-Spec token map (.pt)")
    p.add_argument("--base-map", required=True, help="Path to base frequency token map .pt")
    p.add_argument("--tokenizer-config", required=True, help="Path to target tokenizer_config.json")
    p.add_argument("--config", default=None, help="Optional target config.json to validate vocab_size")
    p.add_argument("--size", type=int, default=98304, help="Output map size (multiple of 128, default 98304)")
    p.add_argument("--out", required=True, help="Output .pt path")
    args = p.parse_args(argv)

    vocab_size = None
    if args.config:
        with open(args.config, encoding="utf-8") as fh:
            cfg = json.load(fh)
        tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        vocab_size = tcfg.get("vocab_size")

    ids, stats = build_frspec_map(
        args.base_map, args.tokenizer_config, target_size=args.size, vocab_size=vocab_size
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(ids, args.out)
    print(f"[build-frspec-map] Saved {len(ids)} token IDs -> {args.out}")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
