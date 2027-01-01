# SPDX-License-Identifier: Apache-2.0
"""Deterministic 64K Coding & Multilingual FR-Spec Draft Vocab Map Builder.

Builds and caches a sorted ``int64[65536]`` hot-token ID map for large-vocab
(131K / 262K / 248K) MTP / EAGLE draft ``lm_head`` slicing (e.g., NemoChonk /
Mistral 5 ``tekken.json`` and Qwen / HuggingFace ``tokenizer.json``).

Because target verification always runs on the unmodified full target ``lm_head``,
draft-head vocabulary reduction is **100% mathematically lossless** (``0.000000``
KLD) while cutting draft ``lm_head`` GEMV bandwidth by 2x-4x.

Priority tiers (deterministic, < 0.5 s build time):
  0. All special / control tokens (Tekken ``0..num_special-1``, HF ``added_tokens``,
     plus ``bos/eos/pad`` IDs from ``config.json`` / ``tokenizer_config.json``)
     and all 256 single-byte raw UTF-8 tokens.
  1. Pure-ASCII code/JSON/whitespace/punctuation/operator/digit tokens, common
     programming & tool-calling keywords, and short ASCII tokens (<= 4 chars).
  2. High-frequency core BPE tokens in merge-rank order (first ~32K regular BPE
     ranks — captures common English, code subwords, and frequent multilingual
     tokens), followed by remaining pure-ASCII coding identifiers and CJK Unified
     Ideographs / punctuation in BPE frequency order, then remaining BPE tokens
     by merge rank until exact ``target_size`` (default ``65536``) is reached.

Cache path:
  ``<cache_dir>/<tokenizer_sha256[:16]>_64k.pt`` (default ``/cache/sglang/frspec``
  when writable, falling back to ``$SGLANG_CACHE_DIR/frspec``,
  ``$XDG_CACHE_HOME/sglang/frspec``, or ``~/.cache/sglang/frspec``).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import re
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_FRSPEC_SIZE = 65536

# Common coding, JSON, tool-calling, Markdown, and shell tokens prioritized in Tier 1.
_CODE_KEYWORDS: frozenset[str] = frozenset(
    {
        "def",
        "class",
        "return",
        "import",
        "from",
        "as",
        "if",
        "elif",
        "else",
        "for",
        "while",
        "break",
        "continue",
        "pass",
        "try",
        "except",
        "finally",
        "raise",
        "with",
        "yield",
        "lambda",
        "async",
        "await",
        "and",
        "or",
        "not",
        "in",
        "is",
        "None",
        "True",
        "False",
        "true",
        "false",
        "null",
        "self",
        "cls",
        "this",
        "super",
        "new",
        "const",
        "let",
        "var",
        "function",
        "export",
        "default",
        "interface",
        "type",
        "enum",
        "struct",
        "impl",
        "trait",
        "pub",
        "fn",
        "mut",
        "match",
        "mod",
        "use",
        "crate",
        "void",
        "int",
        "int32",
        "int64",
        "uint8",
        "float",
        "float32",
        "bfloat16",
        "double",
        "bool",
        "char",
        "str",
        "string",
        "bytes",
        "list",
        "dict",
        "set",
        "tuple",
        "auto",
        "static",
        "inline",
        "constexpr",
        "template",
        "typename",
        "namespace",
        "include",
        "define",
        "pragma",
        "sizeof",
        "switch",
        "case",
        "public",
        "private",
        "protected",
        "virtual",
        "override",
        "final",
        "abstract",
        "package",
        "select",
        "where",
        "join",
        "group",
        "order",
        "limit",
        "insert",
        "update",
        "delete",
        "create",
        "table",
        "index",
        "torch",
        "cuda",
        "tensor",
        "shape",
        "dtype",
        "device",
        "kernel",
        "block",
        "thread",
        "warp",
        "shared",
        "sync",
        "error",
        "warning",
        "info",
        "debug",
        "assert",
        "test",
        "main",
        "init",
        "args",
        "kwargs",
        "config",
        "model",
        "layer",
        "weight",
        "bias",
        "input",
        "output",
        "batch",
        "token",
        "tokens",
        "cache",
        "memory",
        "buffer",
        "index",
        "length",
        "size",
        "count",
        "value",
        "values",
        "key",
        "keys",
        "item",
        "items",
        "data",
        "result",
        "status",
        "code",
        "path",
        "file",
        "line",
        "name",
        "id",
        "role",
        "content",
        "message",
        "messages",
        "system",
        "user",
        "assistant",
        "tool",
        "tools",
        "tool_call",
        "tool_calls",
        "arguments",
        "parameters",
        "properties",
        "required",
        "description",
        "json",
        "python",
        "bash",
        "rust",
        "cpp",
        "http",
        "https",
        "utf",
    }
)

_ASCII_CODE_PUNCT_RE = re.compile(r"^[\s0-9!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]+$")
_ASCII_IDENT_RE = re.compile(r"^[\s._\-/]*[A-Za-z_][A-Za-z0-9_]*[\s.,:;()\[\]{}=]*$")


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
        or 0x3000 <= cp <= 0x303F  # CJK Symbols and Punctuation
        or 0xFF00 <= cp <= 0xFFEF  # Fullwidth Forms
        or 0x3040 <= cp <= 0x30FF  # Hiragana / Katakana
        or 0xAC00 <= cp <= 0xD7AF  # Hangul Syllables
    )


def _decode_hf_token_text(token_str: str) -> Tuple[str, bytes]:
    """Best-effort decode of a HuggingFace BPE/SentencePiece vocab string."""
    # Handle GPT-2 / Qwen byte-level BPE space markers and SentencePiece markers.
    text = token_str.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n")
    try:
        raw = text.encode("utf-8", errors="ignore")
    except Exception:
        raw = b""
    return text, raw


def _is_hf_byte_fallback(token_str: str) -> bool:
    return (
        len(token_str) == 6
        and token_str.startswith("<0x")
        and token_str.endswith(">")
    )


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_frspec_cache_dir(cache_dir: Optional[str] = None) -> Optional[str]:
    """Return the first writable directory for cached FR-Spec ``.pt`` maps."""
    candidates: List[str] = []
    if cache_dir:
        candidates.append(os.path.expanduser(str(cache_dir)))
    env_dir = os.environ.get("QUASAR_FRSPEC_CACHE_DIR", "").strip()
    if env_dir:
        candidates.append(os.path.expanduser(env_dir))
    if os.path.isdir("/cache"):
        candidates.append("/cache/sglang/frspec")
    env_sgl = os.environ.get("SGLANG_CACHE_DIR", "").strip()
    if env_sgl:
        candidates.append(os.path.join(os.path.expanduser(env_sgl), "frspec"))
    env_xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if env_xdg:
        candidates.append(os.path.join(os.path.expanduser(env_xdg), "sglang", "frspec"))
    candidates.append(os.path.expanduser("~/.cache/sglang/frspec"))

    seen: Set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            os.makedirs(cand, exist_ok=True)
            if os.path.isdir(cand) and os.access(cand, os.W_OK):
                return cand
        except OSError:
            continue
    return None


def find_tokenizer_file(model_path: str) -> Tuple[str, str]:
    """Locate ``tekken.json`` or ``tokenizer.json`` inside ``model_path``.

    Returns ``(kind, filepath)`` where ``kind`` is ``"tekken"`` or ``"hf"``.
    For Mistral checkpoints shipping ``tekken.json`` without ``tokenizer.json``,
    ``tekken.json`` is selected directly so token IDs match ``mistral-common``.
    """
    real_path = os.path.realpath(os.path.expanduser(str(model_path)))
    if os.path.isfile(real_path):
        base = os.path.basename(real_path)
        if base == "tekken.json":
            return "tekken", real_path
        if base == "tokenizer.json":
            return "hf", real_path
        raise FileNotFoundError(
            f"Unsupported tokenizer file {real_path!r}; expected tekken.json or tokenizer.json"
        )
    if not os.path.isdir(real_path):
        raise FileNotFoundError(f"Model path does not exist: {model_path!r}")

    tekken_path = os.path.join(real_path, "tekken.json")
    hf_path = os.path.join(real_path, "tokenizer.json")
    if os.path.isfile(tekken_path) and not os.path.isfile(hf_path):
        return "tekken", tekken_path
    if os.path.isfile(hf_path):
        return "hf", hf_path
    if os.path.isfile(tekken_path):
        return "tekken", tekken_path
    raise FileNotFoundError(
        f"Neither tekken.json nor tokenizer.json found in {real_path!r}"
    )


def _collect_config_special_ids(model_dir: str) -> Set[int]:
    """Read special token IDs (bos/eos/pad/unk) from config.json / tokenizer_config.json."""
    out: Set[int] = set()
    if not os.path.isdir(model_dir):
        return out
    for fname in ("config.json", "tokenizer_config.json", "generation_config.json"):
        fpath = os.path.join(model_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                obj = json.load(fh)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        objs = [obj]
        text_cfg = obj.get("text_config")
        if isinstance(text_cfg, dict):
            objs.append(text_cfg)
        for d in objs:
            for key in (
                "bos_token_id",
                "eos_token_id",
                "pad_token_id",
                "unk_token_id",
                "image_token_index",
                "image_token_id",
            ):
                val = d.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    out.add(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                            out.add(item)
    return out


def _parse_tekken_vocab(
    tekken_path: str, vocab_size_hint: Optional[int] = None
) -> Tuple[int, Set[int], List[Tuple[int, int, str, bytes]]]:
    """Parse Mistral ``tekken.json`` into ``(vocab_size, special_ids, entries)``.

    Each entry is ``(token_id, bpe_rank, decoded_text, raw_bytes)``.
    In Tekken, IDs ``0 .. num_special - 1`` are special/control tokens and regular
    BPE tokens live at ``num_special + rank`` in ascending corpus-frequency rank.
    """
    with open(tekken_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    cfg = data.get("config", {}) if isinstance(data, dict) else {}
    num_special = int(cfg.get("default_num_special_tokens", 1000))
    cfg_vocab = int(
        cfg.get("default_vocab_size")
        or cfg.get("num_vocab_tokens")
        or 0
    )

    special_ids: Set[int] = set(range(max(0, num_special)))
    raw_specials = data.get("special_tokens") or []
    if isinstance(raw_specials, list):
        for sp in raw_specials:
            if isinstance(sp, dict) and "rank" in sp:
                sid = int(sp["rank"])
                if sid >= 0:
                    special_ids.add(sid)

    raw_vocab = data.get("vocab") or []
    entries: List[Tuple[int, int, str, bytes]] = []
    max_seen_id = max(special_ids) if special_ids else 0
    for idx, item in enumerate(raw_vocab):
        if not isinstance(item, dict):
            continue
        rank = int(item.get("rank", idx))
        tid = num_special + rank
        if tid < 0:
            continue
        if tid > max_seen_id:
            max_seen_id = tid
        tok_bytes_b64 = item.get("token_bytes")
        raw_bytes = b""
        if isinstance(tok_bytes_b64, str) and tok_bytes_b64:
            try:
                raw_bytes = base64.b64decode(tok_bytes_b64)
            except Exception:
                raw_bytes = b""
        tok_str = item.get("token_str")
        if isinstance(tok_str, str):
            text = tok_str
        elif raw_bytes:
            text = raw_bytes.decode("utf-8", errors="ignore")
        else:
            text = ""
        entries.append((tid, rank, text, raw_bytes))

    inferred_vocab = max(cfg_vocab, max_seen_id + 1)
    vocab_size = int(vocab_size_hint) if vocab_size_hint else inferred_vocab
    if vocab_size_hint and vocab_size_hint > 0:
        special_ids = {tid for tid in special_ids if 0 <= tid < vocab_size}
        entries = [e for e in entries if 0 <= e[0] < vocab_size]
    return vocab_size, special_ids, entries


def _parse_hf_tokenizer_vocab(
    hf_path: str, vocab_size_hint: Optional[int] = None
) -> Tuple[int, Set[int], List[Tuple[int, int, str, bytes]]]:
    """Parse HuggingFace ``tokenizer.json`` into ``(vocab_size, special_ids, entries)``."""
    with open(hf_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    special_ids: Set[int] = set()
    added = data.get("added_tokens") or []
    if isinstance(added, list):
        for tok in added:
            if isinstance(tok, dict) and "id" in tok:
                tid = int(tok["id"])
                if tid >= 0:
                    special_ids.add(tid)

    model = data.get("model") or {}
    vocab = model.get("vocab")
    entries: List[Tuple[int, int, str, bytes]] = []
    max_seen_id = max(special_ids) if special_ids else 0

    if isinstance(vocab, dict):
        for tok_str, tid_raw in vocab.items():
            tid = int(tid_raw)
            if tid < 0:
                continue
            if tid > max_seen_id:
                max_seen_id = tid
            if _is_hf_byte_fallback(tok_str):
                try:
                    raw = bytes([int(tok_str[3:5], 16)])
                    text = raw.decode("utf-8", errors="ignore")
                except Exception:
                    text, raw = _decode_hf_token_text(tok_str)
            else:
                text, raw = _decode_hf_token_text(tok_str)
            entries.append((tid, tid, text, raw))
    elif isinstance(vocab, list):
        for tid, item in enumerate(vocab):
            tok_str = item[0] if isinstance(item, (list, tuple)) and item else str(item)
            if tid > max_seen_id:
                max_seen_id = tid
            text, raw = _decode_hf_token_text(tok_str)
            entries.append((tid, tid, text, raw))

    vocab_size = int(vocab_size_hint) if vocab_size_hint else (max_seen_id + 1)
    if vocab_size_hint and vocab_size_hint > 0:
        special_ids = {tid for tid in special_ids if 0 <= tid < vocab_size}
        entries = [e for e in entries if 0 <= e[0] < vocab_size]
    return vocab_size, special_ids, entries


def select_hot_token_ids(
    *,
    vocab_size: int,
    special_ids: Iterable[int],
    entries: Sequence[Tuple[int, int, str, bytes]],
    target_size: int = DEFAULT_FRSPEC_SIZE,
) -> List[int]:
    """Deterministically select ``target_size`` sorted unique hot token IDs.

    Guarantees:
      - Strictly unique, strictly sorted ascending, all in ``[0, vocab_size)``.
      - Exact length ``min(target_size, vocab_size)``.
      - Includes all special/control tokens, all single-byte tokens, all pure-ASCII
        punctuation/whitespace/digits/operators/keywords, top high-frequency BPE
        core tokens, coding identifiers, and common CJK/multilingual tokens.
    """
    vocab_size = int(vocab_size)
    if vocab_size <= 0:
        raise ValueError(f"Invalid vocab_size: {vocab_size}")
    want = min(int(target_size), vocab_size)
    if want <= 0:
        raise ValueError(f"Invalid target_size: {target_size}")
    if want >= vocab_size:
        return list(range(vocab_size))

    selected: Set[int] = set()

    def _add(tid: int) -> None:
        if len(selected) < want and 0 <= tid < vocab_size:
            selected.add(tid)

    # Sort entries once by ascending BPE rank (frequency order) with token_id tie-break.
    ordered = sorted(entries, key=lambda e: (e[1], e[0]))

    # Tier 0a: Special / control tokens (capped safely if a tokenizer defines excessive specials).
    for tid in sorted(special_ids):
        _add(tid)

    # Tier 0b: All single-byte tokens (256 UTF-8 byte primitives — guarantees fallback).
    for tid, _rank, _text, raw in ordered:
        if len(raw) == 1:
            _add(tid)

    # Tier 1: Pure-ASCII punctuation, whitespace, indentation, digits, code keywords,
    # and short ASCII tokens (<= 4 bytes).
    tier1_code_ids: List[int] = []
    tier2_ascii_ident_ids: List[int] = []
    tier2_cjk_ids: List[int] = []
    tier2_other_ids: List[int] = []

    for tid, _rank, text, raw in ordered:
        if tid in selected:
            continue
        is_pure_ascii = bool(raw) and all(b < 128 for b in raw)
        if is_pure_ascii:
            stripped = text.strip()
            if (
                not stripped
                or _ASCII_CODE_PUNCT_RE.match(text) is not None
                or len(raw) <= 4
                or stripped in _CODE_KEYWORDS
                or stripped.lower() in _CODE_KEYWORDS
            ):
                tier1_code_ids.append(tid)
                continue
            if _ASCII_IDENT_RE.match(text) is not None:
                tier2_ascii_ident_ids.append(tid)
                continue
        if text and any(_is_cjk_char(ch) for ch in text):
            tier2_cjk_ids.append(tid)
            continue
        tier2_other_ids.append(tid)

    # Commit Tier 1 ASCII/code/whitespace/punctuation/short tokens first.
    for tid in tier1_code_ids:
        _add(tid)
        if len(selected) >= want:
            break

    # Tier 2a: Top corpus-frequency BPE core (~50% of target_size) across ALL scripts.
    # This preserves the dense Zipf head for English prose, code, JSON, math, and
    # multilingual tokens directly from the tokenizer's BPE merge frequency order.
    core_budget = min(want, max(len(selected), (want * 3) // 4))
    for tid, _rank, _text, _raw in ordered:
        if len(selected) >= core_budget:
            break
        _add(tid)

    # Tier 2b: Balanced coding identifiers + common Chinese/CJK tokens from the remaining budget.
    if len(selected) < want:
        rem = want - len(selected)
        cjk_quota = min(len(tier2_cjk_ids), max(4096, rem // 2))
        cjk_added = 0
        for tid in tier2_cjk_ids:
            if len(selected) >= want or cjk_added >= cjk_quota:
                break
            if tid not in selected:
                selected.add(tid)
                cjk_added += 1

    if len(selected) < want:
        for tid in tier2_ascii_ident_ids:
            if len(selected) >= want:
                break
            _add(tid)

    # Tier 3: Fill remaining slots strictly in BPE frequency rank order.
    if len(selected) < want:
        for tid, _rank, _text, _raw in ordered:
            if len(selected) >= want:
                break
            _add(tid)

    # Final safety backfill (in case tokenizer file omits unused pad IDs below vocab_size).
    if len(selected) < want:
        for tid in range(vocab_size):
            if len(selected) >= want:
                break
            _add(tid)

    out = sorted(selected)
    assert len(out) == want, f"Expected {want} hot token IDs, got {len(out)}"
    return out


def build_frspec_token_ids(
    model_path: str,
    *,
    target_size: int = DEFAULT_FRSPEC_SIZE,
    vocab_size: Optional[int] = None,
) -> Tuple[List[int], str, str]:
    """Parse tokenizer in ``model_path`` and build deterministic hot token IDs.

    Returns ``(sorted_ids, tokenizer_sha256, tokenizer_file_path)``.
    """
    kind, tok_path = find_tokenizer_file(model_path)
    tok_hash = _sha256_file(tok_path)
    model_dir = os.path.dirname(tok_path)

    if kind == "tekken":
        inferred_vocab, special_ids, entries = _parse_tekken_vocab(
            tok_path, vocab_size_hint=vocab_size
        )
    else:
        inferred_vocab, special_ids, entries = _parse_hf_tokenizer_vocab(
            tok_path, vocab_size_hint=vocab_size
        )

    special_ids.update(
        tid for tid in _collect_config_special_ids(model_dir) if 0 <= tid < inferred_vocab
    )
    ids = select_hot_token_ids(
        vocab_size=inferred_vocab,
        special_ids=special_ids,
        entries=entries,
        target_size=target_size,
    )
    return ids, tok_hash, tok_path


def frspec_cache_path(
    cache_dir: str,
    tokenizer_hash: str,
    *,
    target_size: int = DEFAULT_FRSPEC_SIZE,
) -> str:
    """Cache path ``<cache_dir>/<hash16>_64k.pt`` (or ``_<size>.pt`` for custom sizes)."""
    suffix = "64k" if int(target_size) == 65536 else str(int(target_size))
    return os.path.join(cache_dir, f"{tokenizer_hash[:16]}_{suffix}.pt")


def get_or_build_frspec_map(
    model_path: str,
    *,
    target_size: int = DEFAULT_FRSPEC_SIZE,
    vocab_size: Optional[int] = None,
    cache_dir: Optional[str] = None,
):
    """Load cached ``int64[target_size]`` FR-Spec map or build & atomically cache it.

    Returns a 1-D sorted unique CPU ``torch.Tensor`` of dtype ``torch.int64``.
    """
    import torch

    kind, tok_path = find_tokenizer_file(model_path)
    tok_hash = _sha256_file(tok_path)
    resolved_cache_dir = resolve_frspec_cache_dir(cache_dir)
    cache_file = (
        frspec_cache_path(resolved_cache_dir, tok_hash, target_size=target_size)
        if resolved_cache_dir is not None
        else None
    )

    if cache_file and os.path.isfile(cache_file):
        try:
            loaded = torch.load(cache_file, map_location="cpu", weights_only=True)
            if (
                isinstance(loaded, torch.Tensor)
                and loaded.dim() == 1
                and loaded.dtype == torch.int64
                and loaded.numel() == int(target_size)
                and (vocab_size is None or int(loaded[-1].item()) < int(vocab_size))
                and int(loaded[0].item()) >= 0
                and bool((loaded[1:] > loaded[:-1]).all().item())
            ):
                logger.info(
                    "Quasar FR-Spec: loaded cached %d-token map %s (%s)",
                    loaded.numel(),
                    cache_file,
                    kind,
                )
                return loaded
        except Exception as exc:
            logger.warning(
                "Quasar FR-Spec: ignoring corrupt cache %s (%s); rebuilding",
                cache_file,
                exc,
            )

    tic = time.perf_counter()
    ids, tok_hash, tok_path = build_frspec_token_ids(
        model_path, target_size=target_size, vocab_size=vocab_size
    )
    tensor = torch.tensor(ids, dtype=torch.int64)
    elapsed_ms = (time.perf_counter() - tic) * 1000.0

    if cache_file is not None:
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            tmp = f"{cache_file}.tmp.{os.getpid()}"
            torch.save(tensor, tmp)
            os.replace(tmp, cache_file)
            logger.info(
                "Quasar FR-Spec: built & cached %d-token map from %s -> %s in %.1f ms",
                tensor.numel(),
                os.path.basename(tok_path),
                cache_file,
                elapsed_ms,
            )
        except Exception as exc:
            logger.warning(
                "Quasar FR-Spec: built %d-token map in %.1f ms (cache write failed: %s)",
                tensor.numel(),
                elapsed_ms,
                exc,
            )
    else:
        logger.info(
            "Quasar FR-Spec: built %d-token map from %s in %.1f ms",
            tensor.numel(),
            os.path.basename(tok_path),
            elapsed_ms,
        )
    return tensor


_FP8_E4M3_MAX = 448.0
_FP8_SCALE_MIN = 1e-12


def slice_and_pack_frspec_lm_head_fp8(
    target_lm_head_weight,
    hot_token_ids,
    *,
    chunk_rows: int = 4096,
):
    """Slice ``target_lm_head_weight`` to ``hot_token_ids`` and pack rowwise FP8.

    Per Penny Royal ``#494``: slices ``[V_full, H]`` (e.g. ``262144`` / ``131072``)
    to ``[V_hot, H]`` (e.g. ``65536``) and returns a contiguous ``torch.nn.Parameter``
    of dtype ``torch.float8_e4m3fn`` carrying ``_sm120_rowwise_scale`` (1-D contiguous
    ``torch.float32`` ``[V_hot]``), cutting draft ``lm_head`` DRAM read in half
    (e.g. ``384 MiB -> 192.25 MiB`` at ``65536 x 3072``).

    Handles both:
      - Unquantized BF16 / FP16 / FP32 target weights: slices and quantizes in
        bounded ``chunk_rows`` chunks (avoiding a full BF16 intermediate copy).
      - Already rowwise-FP8 weights (``torch.float8_e4m3fn`` carrying
        ``_sm120_rowwise_scale``): slices both the quantized weight and its
        per-row FP32 scales directly with zero re-quantization loss.
    """
    import torch

    if not isinstance(target_lm_head_weight, torch.Tensor) or target_lm_head_weight.ndim != 2:
        raise TypeError(
            "slice_and_pack_frspec_lm_head_fp8 expects a 2-D target lm_head weight tensor"
        )

    v_full, hidden = int(target_lm_head_weight.shape[0]), int(target_lm_head_weight.shape[1])
    device = target_lm_head_weight.device
    if isinstance(hot_token_ids, torch.Tensor):
        idx = hot_token_ids.to(device=device, dtype=torch.int64).reshape(-1)
    else:
        idx = torch.as_tensor(list(hot_token_ids), device=device, dtype=torch.int64).reshape(-1)

    v_hot = int(idx.numel())
    if v_hot <= 0:
        raise ValueError("hot_token_ids must be non-empty")
    if int(idx.min().item()) < 0 or int(idx.max().item()) >= v_full:
        raise IndexError(
            f"hot_token_ids out of bounds for vocab_size={v_full}: "
            f"min={int(idx.min().item())}, max={int(idx.max().item())}"
        )

    with torch.no_grad():
        src_data = target_lm_head_weight.data
        if src_data.dtype == torch.float8_e4m3fn:
            src_scale = getattr(target_lm_head_weight, "_sm120_rowwise_scale", None)
            if not isinstance(src_scale, torch.Tensor):
                raise ValueError(
                    "Rowwise-FP8 target_lm_head_weight is missing _sm120_rowwise_scale"
                )
            src_scale_1d = src_scale.reshape(-1)
            if int(src_scale_1d.numel()) != v_full:
                raise ValueError(
                    f"_sm120_rowwise_scale length ({int(src_scale_1d.numel())}) != vocab_size ({v_full})"
                )
            q_weight = src_data.index_select(0, idx).contiguous()
            scale_1d = (
                src_scale_1d.to(device=device, dtype=torch.float32)
                .index_select(0, idx)
                .contiguous()
            )
        elif src_data.dtype in (torch.bfloat16, torch.float16, torch.float32):
            q_weight = torch.empty((v_hot, hidden), dtype=torch.float8_e4m3fn, device=device)
            scale_1d = torch.empty((v_hot,), dtype=torch.float32, device=device)
            step = max(1, int(chunk_rows))
            for start in range(0, v_hot, step):
                end = min(start + step, v_hot)
                sub_idx = idx[start:end]
                block = src_data.index_select(0, sub_idx).float()
                amax = block.abs().amax(dim=1)
                block_scale = (amax / _FP8_E4M3_MAX).clamp_min(_FP8_SCALE_MIN)
                q_weight[start:end] = (
                    (block / block_scale.unsqueeze(1))
                    .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
                    .to(torch.float8_e4m3fn)
                )
                scale_1d[start:end] = block_scale
        else:
            raise TypeError(
                f"Unsupported target_lm_head_weight dtype {src_data.dtype}; "
                "expected bfloat16, float16, float32, or float8_e4m3fn with _sm120_rowwise_scale"
            )

    param = torch.nn.Parameter(q_weight, requires_grad=False)
    param._sm120_rowwise_scale = scale_1d
    return param


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or load a deterministic 64K Coding/Multilingual FR-Spec vocab map."
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Model checkpoint directory (or direct path to tekken.json / tokenizer.json).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_FRSPEC_SIZE,
        help=f"Hot vocabulary size (default: {DEFAULT_FRSPEC_SIZE}).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Optional target vocab_size upper bound.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional cache directory override (default: /cache/sglang/frspec).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional explicit output .pt file path.",
    )
    args = parser.parse_args(argv)

    import torch

    tensor = get_or_build_frspec_map(
        args.model_path,
        target_size=args.size,
        vocab_size=args.vocab_size,
        cache_dir=args.cache_dir,
    )
    if args.output:
        out_path = os.path.expanduser(args.output)
        out_dir = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(out_dir, exist_ok=True)
        tmp = f"{out_path}.tmp.{os.getpid()}"
        torch.save(tensor, tmp)
        os.replace(tmp, out_path)
        print(f"Saved {tensor.numel()} hot token IDs -> {out_path}")
    else:
        print(
            f"Ready: {tensor.numel()} sorted unique int64 hot token IDs "
            f"(min={int(tensor[0])}, max={int(tensor[-1])})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
