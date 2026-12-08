"""Built-in true-streaming benchmark and acceptance CLI suite (`quasar bench`).

Zero external dependencies (Python stdlib only) so it runs identically inside
Docker containers and from any macOS/Linux client host against Quasar, stock
SGLang, vLLM, Basalt, or any OpenAI-compatible server.

Methodology:
  - All decode & needle latency benchmarks use true SSE streaming (`stream: true`,
    `stream_options: {include_usage: true}`) to measure genuine TTFT, per-chunk ITL
    (p50/p95/p99), TPOT (strictly excluding TTFT), and pure decode tok/s.
  - Long-context needle haystacks are built from deterministic, non-repetitive,
    multi-domain technical/financial/scientific paragraphs with unique record IDs,
    metrics, and per-run nonces so prefix caching and repetition compression cannot
    inflate scores.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import random
import struct
import time
import urllib.error
import urllib.request
import zlib
from typing import Any


def _make_solid_png_b64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    """Create a tiny valid RGB PNG (no PIL dependency) encoded as base64."""
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = min(len(s) - 1, lo + 1)
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


_ACTIVE_API_KEY: str | None = None


def _auth_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    hdrs = {"Content-Type": "application/json"}
    if _ACTIVE_API_KEY:
        hdrs["Authorization"] = f"Bearer {_ACTIVE_API_KEY}"
        hdrs["x-api-key"] = _ACTIVE_API_KEY
    if extra:
        hdrs.update(extra)
    return hdrs


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], float]:
    hdrs = _auth_headers(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data is not None else "GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
            return resp.status, body, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": raw}
        return e.code, body, time.perf_counter() - t0


def _try_flush_cache(base_url: str) -> None:
    """Best-effort server KV/prefix cache flush (SGLang/Quasar); silently ignored elsewhere."""
    for _ in range(3):
        try:
            st, _, _ = _http_json(f"{base_url}/flush_cache", payload={}, timeout=10.0)
            if st == 200:
                return
        except Exception:
            return
        time.sleep(0.2)


def _discover_model(base_url: str, requested: str) -> str:
    if requested != "auto":
        return requested
    status, body, _ = _http_json(f"{base_url}/v1/models", timeout=15.0)
    if status != 200 or not body.get("data"):
        raise RuntimeError(f"Failed to auto-detect model from {base_url}/v1/models: HTTP {status} {body}")
    return str(body["data"][0]["id"])


def _chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 128,
    temperature: float = 0.0,
    extra: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> tuple[int, dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if extra:
        payload.update(extra)
    return _http_json(f"{base_url}/v1/chat/completions", payload=payload, timeout=timeout)


def _chat_stream(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    extra: dict[str, Any] | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Execute a true SSE streaming `/v1/chat/completions` call and measure exact TTFT/ITL/TPOT."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers=_auth_headers({"Accept": "text/event-stream"}),
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    t_last: float | None = None
    itl_ms: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    chunk_events = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    ev = json.loads(payload_str)
                except ValueError:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens"):
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens"):
                        completion_tokens = int(usage["completion_tokens"])
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or ""
                if c_txt or r_txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        itl_ms.append((now - t_prev) * 1000.0)
                    t_prev = now
                    t_last = now
                    chunk_events += 1
                    if c_txt:
                        content_parts.append(c_txt)
                    if r_txt:
                        reasoning_parts.append(r_txt)
    except urllib.error.HTTPError as exc:
        return {
            "status": exc.code,
            "error": exc.read().decode("utf-8", errors="replace")[:300],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "ttft_s": 0.0,
            "decode_s": 0.0,
            "wall_s": time.perf_counter() - t0,
            "tpot_ms": 0.0,
            "decode_tok_s": 0.0,
            "itl_ms": [],
            "content": "",
            "reasoning": "",
        }

    t_end = t_last or time.perf_counter()
    wall_s = max(t_end - t0, 1e-6)
    ttft_s = max((t_first - t0) if t_first is not None else wall_s, 1e-6)
    decode_s = max((t_end - t_first) if t_first is not None else 0.0, 0.0)
    if completion_tokens <= 0:
        completion_tokens = chunk_events
    gen_after_first = max(completion_tokens - 1, 0)
    if gen_after_first > 0 and decode_s > 0.0:
        tpot_ms = (decode_s / gen_after_first) * 1000.0
        decode_tok_s = gen_after_first / decode_s
    elif completion_tokens > 0:
        tpot_ms = (wall_s / completion_tokens) * 1000.0
        decode_tok_s = completion_tokens / wall_s
    else:
        tpot_ms = 0.0
        decode_tok_s = 0.0

    return {
        "status": status,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "chunk_events": chunk_events,
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "wall_s": wall_s,
        "tpot_ms": tpot_ms,
        "decode_tok_s": decode_tok_s,
        "itl_ms": itl_ms,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


# ---------------------------------------------------------------------------
# Realistic, non-repetitive multi-domain haystack builder for long-context NIAH
# ---------------------------------------------------------------------------
_DOMAINS = (
    "distributed-storage",
    "kernel-scheduler",
    "compiler-codegen",
    "quant-risk-ledger",
    "genomics-pipeline",
    "satellite-telemetry",
    "database-wal",
    "network-congestion",
    "robotics-kinematics",
    "power-grid-dispatch",
    "rendering-bvh",
    "audio-dsp-filter",
)
_REGIONS = ("us-west-2", "eu-central-1", "ap-northeast-1", "us-east-1", "eu-west-2", "ap-southeast-1", "ca-central-1")
_ACTIONS = (
    "rebalanced shard ownership across quorum replicas after epoch rotation",
    "compacted write-ahead segments and verified CRC32C block manifest parity",
    "adjusted proportional-integral thermal control loop gain during peak load",
    "migrated NUMA memory pages away from contended memory channels on socket",
    "recomputed sparse matrix preconditioner pivots under mixed-precision tolerance",
    "reconciled settlement batch deltas against clearinghouse snapshot checksums",
    "calibrated gyroscope drift residuals using Kalman innovation covariance",
    "scheduled speculative branch target prefetch hints across instruction caches",
    "throttled background scrubbing queues to protect tail p99 read latency",
    "partitioned streaming time-series windows into columnar Parquet micro-blocks",
    "rewrote loop-invariant register spills inside innermost fused reduction stage",
    "audited TLS session ticket rotation intervals across ingress edge proxies",
)
_OBSERVATIONS = (
    "Tail latency settled below SLA thresholds without triggering circuit breakers.",
    "Memory allocator fragmentation remained flat across sustained burst windows.",
    "Secondary standby verification reported zero diverging Merkle leaf digests.",
    "Operator review noted nominal queue depth and balanced PCIe lane utilization.",
    "Downstream consumers acknowledged watermark progression within one heartbeat.",
    "Post-maintenance regression checks passed with bit-identical state hashes.",
    "Telemetry histograms showed steady throughput with negligible thermal throttling.",
    "Automated canary rollout advanced to the next availability zone on schedule.",
)


def build_diverse_haystack(
    target_tokens: int,
    needle_code: str,
    *,
    depth: float = 0.50,
    seed: int | None = None,
) -> str:
    """Build a diverse, non-repetitive multi-domain haystack (~55-65 tokens/paragraph).

    Every paragraph has unique record IDs, dates, regions, numeric metrics, and
    shuffled technical prose so trivial repetition shortcuts or prefix caches
    cannot distort long-context prefill or needle retrieval results.
    """
    run_seed = seed if seed is not None else int(time.time() * 1000) & 0xFFFFFFFF
    rng = random.Random(run_seed)
    # Empirically ~110 BPE tokens per dense technical paragraph on Qwen/Llama tokenizers.
    est_paras = max(12, int(target_tokens / 110.0))
    needle_idx = max(1, min(est_paras - 1, int(est_paras * depth)))
    nonce = hashlib.sha256(f"{run_seed}:{needle_code}".encode()).hexdigest()[:10].upper()

    parts: list[str] = [
        f"Engineering Operations Digest (Session {nonce}). Review the heterogeneous field reports below carefully.\n\n"
    ]
    for idx in range(est_paras):
        if idx == needle_idx:
            parts.append(
                f"[ARCHIVE-RECORD-{idx:05d}] Special verification directive: the authoritative benchmark "
                f"identifier for this run is {needle_code}. Preserve this exact string for audit queries.\n\n"
            )
            continue
        dom = _DOMAINS[(idx + rng.randint(0, len(_DOMAINS) - 1)) % len(_DOMAINS)]
        reg = _REGIONS[rng.randrange(len(_REGIONS))]
        act = _ACTIONS[rng.randrange(len(_ACTIONS))]
        obs = _OBSERVATIONS[rng.randrange(len(_OBSERVATIONS))]
        day = 1 + (idx % 28)
        month = 1 + ((idx // 28) % 12)
        hour = rng.randrange(24)
        minute = rng.randrange(60)
        p50 = round(rng.uniform(1.2, 48.9), 2)
        p99 = round(p50 * rng.uniform(1.8, 6.4), 2)
        bw = round(rng.uniform(12.4, 1680.5), 1)
        node = f"{dom[:4]}-{reg[:2]}-{rng.randint(100, 999)}"
        ticket = f"OPS-{rng.randint(10000, 99999)}"
        parts.append(
            f"[{ticket} | 2026-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}Z | {dom}@{reg}] "
            f"Node {node} {act} (p50={p50}ms, p99={p99}ms, bw={bw}GB/s, seq={idx}). {obs}\n\n"
        )
    parts.append(
        "Question: Based strictly on the Special verification directive in the digest above, "
        "what is the exact authoritative benchmark identifier? Reply with the identifier string only."
    )
    return "".join(parts)


_CONCURRENCY_TOPICS = (
    "CUDA warp scheduling, register file banking, and occupancy trade-offs on Blackwell SM120",
    "Lock-free ring buffers, memory ordering (acquire/release), and cache-line false sharing in C++20",
    "LSM-tree write amplification, leveled compaction, and Bloom filter tuning in RocksDB",
    "B+Tree latch crabbing versus optimistic lock coupling in high-concurrency OLTP engines",
    "QUIC congestion control (BBRv2 vs Cubic), 0-RTT handshakes, and head-of-line blocking elimination",
    "Linux io_uring submission/completion queues, registered buffers, and zero-copy NVMe direct I/O",
    "Paged KV cache memory management, radix prefix trees, and fragmentation mitigation in LLM serving",
    "Speculative decoding rejection sampling, draft acceptance distributions, and tree verification",
    "FP4 block-scaled quantization (E2M1 + UE4M3 microscaling) and dynamic range preservation",
    "Compiler register allocation via linear scan versus graph coloring with live-range splitting",
    "Distributed consensus in Raft: log compaction, PreVote, and leader lease read linearizability",
    "Sparse matrix-vector multiplication (SpMV) load balancing across warps using CSR-Adaptive",
    "SIMD vectorization of UTF-8 validation and JSON structural indexing using AVX-512",
    "GPU Tensor Core warp-group MMA pipelines, TMA asynchronous bulk copies, and shared memory swizzling",
    "Garbage collection write barriers, colored pointers, and concurrent compaction pauses",
    "Time-series compression using Gorilla XOR delta-of-delta encoding and SIMD bitpacking",
)


def _run_functional_gates(base_url: str, model: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    # 1. Exact math (non-thinking)
    st, body, dt = _chat(
        base_url,
        model,
        [{"role": "user", "content": "Compute 17 * 23. Reply with the integer only."}],
        max_tokens=32,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    txt = (((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip() if st == 200 else ""
    results.append({"name": "math_non_thinking", "ok": st == 200 and "391" in txt, "latency_s": round(dt, 3), "detail": txt[:60]})

    # 2. Chinese + thinking mode
    st, body, dt = _chat(
        base_url,
        model,
        [{"role": "user", "content": "用一句话解释什么是KV Cache。"}],
        max_tokens=256,
        temperature=0.0,
    )
    msg = ((body.get("choices") or [{}])[0].get("message") or {}) if st == 200 else {}
    txt = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    results.append({
        "name": "zh_thinking",
        "ok": st == 200 and (len(txt) > 5 or len(reasoning) > 10),
        "latency_s": round(dt, 3),
        "detail": f"content={len(txt)}c reasoning={len(reasoning)}c",
    })

    # 3. Tool calling
    st, body, dt = _chat(
        base_url,
        model,
        [{"role": "user", "content": "Check current weather in Tokyo using the get_weather tool."}],
        max_tokens=160,
        temperature=0.0,
        extra={
            "chat_template_kwargs": {"enable_thinking": False},
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
        },
    )
    tc = (((body.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []) if st == 200 else []
    ok_tc = st == 200 and len(tc) > 0 and tc[0].get("function", {}).get("name") == "get_weather"
    results.append({"name": "tool_call", "ok": ok_tc, "latency_s": round(dt, 3), "detail": f"calls={len(tc)}"})

    # 4. Vision (32x32 pure red + pure blue PNGs — catches constant-color broken vision towers)
    red_b64 = _make_solid_png_b64(32, 32, (255, 0, 0))
    blue_b64 = _make_solid_png_b64(32, 32, (0, 0, 255))
    st_r, body_r, dt_r = _chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{red_b64}"}},
                    {"type": "text", "text": "What single primary color is this image? Reply with one word."},
                ],
            }
        ],
        max_tokens=32,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    st_b, body_b, dt_b = _chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{blue_b64}"}},
                    {"type": "text", "text": "What single primary color is this image? Reply with one word."},
                ],
            }
        ],
        max_tokens=32,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    txt_r = (((body_r.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip() if st_r == 200 else ""
    txt_b = (((body_b.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip() if st_b == 200 else ""
    ok_vl = (
        st_r == 200
        and st_b == 200
        and ("red" in txt_r.lower() or "红" in txt_r)
        and ("blue" in txt_b.lower() or "蓝" in txt_b)
    )
    results.append({"name": "vl_red_blue_png", "ok": ok_vl, "latency_s": round(dt_r + dt_b, 3), "detail": f"R={txt_r[:16]} B={txt_b[:16]}"})

    # 5. Anthropic /v1/messages 2-turn thinking continuity (budget_tokens >= 1024)
    t1_payload = {
        "model": model,
        "max_tokens": 1536,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "Compute 18 * 25. End with the integer."}],
    }
    st1, b1, dt1 = _http_json(f"{base_url}/v1/messages", payload=t1_payload, headers={"anthropic-version": "2023-06-01"})
    ok_ant = False
    detail = f"t1_http={st1}"
    if st1 == 200 and isinstance(b1.get("content"), list):
        t2_payload = {
            "model": model,
            "max_tokens": 1536,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [
                {"role": "user", "content": "Compute 18 * 25. End with the integer."},
                {"role": "assistant", "content": b1["content"]},
                {"role": "user", "content": "Add 50 to your previous result. Reply with the final integer."},
            ],
        }
        st2, b2, dt2 = _http_json(f"{base_url}/v1/messages", payload=t2_payload, headers={"anthropic-version": "2023-06-01"})
        dt = dt1 + dt2
        text_blocks = " ".join(c.get("text", "") for c in (b2.get("content") or []) if isinstance(c, dict) and c.get("type") == "text")
        ok_ant = st2 == 200 and "500" in text_blocks
        detail = f"t2_http={st2} ans={text_blocks.strip()[:40]}"
    else:
        dt = dt1
    results.append({"name": "anthropic_2turn_thinking", "ok": ok_ant, "latency_s": round(dt, 3), "detail": detail})
    return results


def _run_concurrency_sweep(
    base_url: str,
    model: str,
    conc_list: list[int],
    temperature: float,
    max_tokens: int,
    *,
    thinking: bool = False,
) -> list[dict[str, Any]]:
    # Warm up streaming decode path once before timed sweep.
    _chat_stream(
        base_url,
        model,
        [{"role": "user", "content": "Reply with one word: ready."}],
        max_tokens=16,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=60.0,
    )
    rows: list[dict[str, Any]] = []
    run_tag = f"{int(time.time()) % 100000:05d}"
    for c in conc_list:
        prompts = [
            (
                f"[Run {run_tag} · Slot {i}/{c} · T={temperature:.1f}] "
                f"Write a concise, concrete engineering deep-dive on {_CONCURRENCY_TOPICS[i % len(_CONCURRENCY_TOPICS)]}, "
                f"including key performance bottlenecks and a short annotated code snippet."
            )
            for i in range(c)
        ]
        t0 = time.perf_counter()

        def _one(idx: int) -> dict[str, Any]:
            return _chat_stream(
                base_url,
                model,
                [{"role": "user", "content": prompts[idx]}],
                max_tokens=max_tokens,
                temperature=temperature,
                extra={"chat_template_kwargs": {"enable_thinking": thinking}},
                timeout=300.0,
            )

        with ThreadPoolExecutor(max_workers=c) as ex:
            outs = list(ex.map(_one, range(c)))
        wall = max(time.perf_counter() - t0, 1e-6)
        valid = [o for o in outs if o["status"] == 200 and o["completion_tokens"] > 0]
        ok_n = len(valid)
        tot_tok = sum(o["completion_tokens"] for o in valid)
        agg_tps = tot_tok / wall
        per_req = agg_tps / max(c, 1)
        ttfts_ms = [o["ttft_s"] * 1000.0 for o in valid]
        tpots_ms = [o["tpot_ms"] for o in valid if o["tpot_ms"] > 0.0]
        all_itls = [x for o in valid for x in o["itl_ms"]]
        dec_tps = [o["decode_tok_s"] for o in valid if o["decode_tok_s"] > 0.0]
        mean_dec_tps = (sum(dec_tps) / len(dec_tps)) if dec_tps else 0.0
        rows.append({
            "temperature": temperature,
            "concurrency": c,
            "ok": ok_n == c,
            "total_tokens": tot_tok,
            "wall_s": round(wall, 3),
            "agg_tok_s": round(agg_tps, 1),
            "per_req_tok_s": round(per_req, 1),
            "decode_tok_s": round(mean_dec_tps, 1),
            "ttft_p50_ms": round(_percentile(ttfts_ms, 50.0), 1),
            "ttft_p95_ms": round(_percentile(ttfts_ms, 95.0), 1),
            "tpot_p50_ms": round(_percentile(tpots_ms, 50.0), 2),
            "itl_p50_ms": round(_percentile(all_itls, 50.0), 2),
            "itl_p95_ms": round(_percentile(all_itls, 95.0), 2),
            "itl_p99_ms": round(_percentile(all_itls, 99.0), 2),
        })
    return rows


def _run_needle_test(
    base_url: str,
    model: str,
    target_tokens: int,
    *,
    depth: float = 0.50,
    flush_cache: bool = True,
) -> dict[str, Any]:
    if flush_cache:
        _try_flush_cache(base_url)
    needle_code = f"QSR-NIAH-{target_tokens // 1000}K-{random.randint(1000, 9999)}"
    body_text = build_diverse_haystack(target_tokens, needle_code, depth=depth)
    res = _chat_stream(
        base_url,
        model,
        [{"role": "user", "content": body_text}],
        max_tokens=48,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=600.0,
    )
    ptok = int(res["prompt_tokens"] or 0)
    ctok = int(res["completion_tokens"] or 0)
    ttft_s = float(res["ttft_s"] or 0.0)
    wall = float(res["wall_s"] or 0.0)
    ans = (res["content"] or "").strip()
    hit = res["status"] == 200 and needle_code in ans
    # True prefill throughput uses streaming TTFT (excludes answer decode time).
    prefill_tps = (ptok / max(ttft_s, 1e-6)) if ptok > 0 else 0.0
    return {
        "target_tokens": target_tokens,
        "depth": depth,
        "needle_mode": "diverse_non_repetitive",
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft_s, 3),
        "wall_s": round(wall, 3),
        "prefill_tok_s": round(prefill_tps, 1),
        "tpot_ms": round(float(res["tpot_ms"]), 2),
        "hit": hit,
        "answer": ans[:80],
    }


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    max_regression_pct: float = 5.0,
    min_gain_pct: float = 0.0,
) -> dict[str, Any]:
    """Compare a candidate `quasar bench` JSON report against a baseline report.

    Enforces:
      - Zero functional/protocol or needle-hit regressions (PASS -> FAIL / HIT -> MISS).
      - Worst single throughput metric delta >= -max_regression_pct.
      - Geometric-mean throughput delta >= min_gain_pct (when >=1 metric matched).
    """
    rows: list[dict[str, Any]] = []
    gate_regressions: list[str] = []

    base_func = {r["name"]: bool(r.get("ok")) for r in baseline.get("functional", [])}
    cand_func = {r["name"]: bool(r.get("ok")) for r in candidate.get("functional", [])}
    for name, was_ok in base_func.items():
        now_ok = cand_func.get(name)
        if was_ok and now_ok is False:
            gate_regressions.append(f"functional:{name} PASS->FAIL")

    base_sweeps = {
        (round(float(r["temperature"]), 2), int(r["concurrency"])): r
        for r in baseline.get("sweeps", [])
    }
    for r in candidate.get("sweeps", []):
        key = (round(float(r["temperature"]), 2), int(r["concurrency"]))
        br = base_sweeps.get(key)
        if not br:
            continue
        b_val = float(br.get("agg_tok_s") or 0.0)
        c_val = float(r.get("agg_tok_s") or 0.0)
        if b_val > 0.0 and c_val > 0.0:
            ratio = c_val / b_val
            delta_pct = (ratio - 1.0) * 100.0
            rows.append({
                "metric": f"T={key[0]:.1f} C{key[1]} agg tok/s",
                "baseline": round(b_val, 1),
                "candidate": round(c_val, 1),
                "ratio": round(ratio, 4),
                "delta_pct": round(delta_pct, 2),
                "regressed": delta_pct < -max_regression_pct,
            })

    base_needles = {int(r["target_tokens"]): r for r in baseline.get("needles", [])}
    for r in candidate.get("needles", []):
        nt = int(r["target_tokens"])
        br = base_needles.get(nt)
        if not br:
            continue
        if bool(br.get("hit")) and not bool(r.get("hit")):
            gate_regressions.append(f"needle:{nt} HIT->MISS")
        b_val = float(br.get("prefill_tok_s") or 0.0)
        c_val = float(r.get("prefill_tok_s") or 0.0)
        if b_val > 0.0 and c_val > 0.0:
            ratio = c_val / b_val
            delta_pct = (ratio - 1.0) * 100.0
            rows.append({
                "metric": f"Needle {nt // 1000}K prefill tok/s",
                "baseline": round(b_val, 1),
                "candidate": round(c_val, 1),
                "ratio": round(ratio, 4),
                "delta_pct": round(delta_pct, 2),
                "regressed": delta_pct < -max_regression_pct,
            })

    if rows:
        geomean_ratio = math.exp(sum(math.log(r["ratio"]) for r in rows) / len(rows))
        geomean_pct = (geomean_ratio - 1.0) * 100.0
        worst_delta_pct = min(r["delta_pct"] for r in rows)
    else:
        geomean_ratio = 1.0
        geomean_pct = 0.0
        worst_delta_pct = 0.0

    regressions = [r["metric"] for r in rows if r["regressed"]]
    passed = (
        not gate_regressions
        and not regressions
        and (not rows or geomean_pct >= min_gain_pct)
    )
    return {
        "matched_metrics": len(rows),
        "rows": rows,
        "geomean_ratio": round(geomean_ratio, 4),
        "geomean_pct": round(geomean_pct, 2),
        "worst_delta_pct": round(worst_delta_pct, 2),
        "max_regression_pct": max_regression_pct,
        "min_gain_pct": min_gain_pct,
        "gate_regressions": gate_regressions,
        "metric_regressions": regressions,
        "passed": passed,
    }


def _print_comparison(comp: dict[str, Any]) -> None:
    print("\n## A/B Comparison vs Baseline")
    if comp["rows"]:
        print("| Metric | Baseline | Candidate | Delta (%) | Gate |")
        print("|--------|---------:|----------:|----------:|------|")
        for r in comp["rows"]:
            sign = "+" if r["delta_pct"] >= 0 else ""
            status = "REGRESS" if r["regressed"] else "OK"
            print(
                f"| {r['metric']:<26s} | {r['baseline']:8.1f} | {r['candidate']:9.1f} | "
                f"{sign}{r['delta_pct']:8.2f}% | {status} |"
            )
    else:
        print("  (No overlapping sweep or needle metrics between baseline and candidate.)")
    sign = "+" if comp["geomean_pct"] >= 0 else ""
    print(
        f"  Geomean: {comp['geomean_ratio']:.4f}x ({sign}{comp['geomean_pct']:.2f}%) | "
        f"Worst delta: {comp['worst_delta_pct']:+.2f}% (limit -{comp['max_regression_pct']:.1f}%) | "
        f"Min gain: {comp['min_gain_pct']:+.1f}%"
    )
    if comp["gate_regressions"]:
        print("  Gate regressions:", ", ".join(comp["gate_regressions"]))
    print(f"  A/B Gate Verdict: {'PASS' if comp['passed'] else 'FAIL'}")


def _print_sweep_table(rows: list[dict[str, Any]]) -> None:
    print("| Temp | Conc | Status | Tok | TTFT p50/p95 (ms) | TPOT p50 (ms) | ITL p95 (ms) | Decode tok/s | Agg tok/s |")
    print("|------|------|--------|----:|------------------:|--------------:|-------------:|-------------:|----------:|")
    for r in rows:
        print(
            f"| {r['temperature']:.1f} | C{r['concurrency']:<2d} | {'PASS' if r['ok'] else 'FAIL'} | "
            f"{r['total_tokens']:4d} | {r['ttft_p50_ms']:7.1f} / {r['ttft_p95_ms']:7.1f} | "
            f"{r['tpot_p50_ms']:13.2f} | {r['itl_p95_ms']:12.2f} | "
            f"{r['decode_tok_s']:12.1f} | {r['agg_tok_s']:9.1f} |"
        )


def run_bench_suite(
    url: str,
    model: str = "auto",
    suite: str = "quick",
    max_tokens: int = 256,
    needle_tokens: int | None = None,
    out_path: str | None = None,
    compare_path: str | None = None,
    candidate_path: str | None = None,
    max_regression_pct: float = 5.0,
    min_gain_pct: float = 0.0,
    api_key: str | None = None,
    card_svg: str | None = None,
    card_md: str | None = None,
    gpu_label: str | None = None,
    power_w: int | None = None,
    kv_pool: str | None = None,
    spec_label: str | None = None,
    dry_run: bool = False,
    skip_functional: bool = False,
    needle_depth: float = 0.50,
) -> int:
    global _ACTIVE_API_KEY
    _ACTIVE_API_KEY = api_key or None
    if candidate_path is not None:
        if not compare_path and not card_svg and not card_md:
            raise SystemExit("ERROR: --candidate requires --compare <baseline.json> or --card <out.svg>")
        with open(candidate_path, encoding="utf-8") as fh:
            cand_rep = json.load(fh)
        if card_svg or card_md:
            from quasar.runtime.card import generate_benchmark_card

            generate_benchmark_card(
                cand_rep,
                svg_out=card_svg,
                md_out=card_md,
                gpu_label=gpu_label,
                power_w=power_w,
                kv_pool=kv_pool,
                spec_label=spec_label,
            )
            if card_svg:
                print(f"[quasar bench] Wrote SVG scorecard -> {card_svg}")
            if card_md:
                print(f"[quasar bench] Wrote Markdown scorecard -> {card_md}")
        if not compare_path:
            return 0
        with open(compare_path, encoding="utf-8") as fh:
            base_rep = json.load(fh)
        comp = compare_reports(
            base_rep,
            cand_rep,
            max_regression_pct=max_regression_pct,
            min_gain_pct=min_gain_pct,
        )
        _print_comparison(comp)
        if out_path:
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(comp, fh, indent=2, ensure_ascii=False)
            print(f"\n[quasar bench] Wrote A/B diff JSON -> {out_path}")
        return 0 if comp["passed"] else 1

    base_url = url.rstrip("/")
    plan = {
        "quick": {"t0": [1, 4], "t07": [], "needles": []},
        "full": {"t0": [1, 2, 4, 8, 16], "t07": [4, 8, 16], "needles": [128000]},
        "long": {"t0": [1, 2, 4, 8, 16], "t07": [4, 8, 16], "needles": [128000, 386000]},
    }[suite]
    needles = list(plan["needles"])
    if needle_tokens is not None and needle_tokens not in needles:
        needles.append(needle_tokens)

    if dry_run:
        print(
            f"[quasar bench] dry-run: url={base_url} model={model} suite={suite} "
            f"streaming=True needle_mode=diverse_non_repetitive depth={needle_depth} "
            f"t0={plan['t0']} t07={plan['t07']} needles={needles} max_tokens={max_tokens}"
            + (f" compare={compare_path}" if compare_path else "")
        )
        return 0

    resolved_model = _discover_model(base_url, model)
    print(f"[quasar bench] Target: {base_url} | Model: {resolved_model} | Suite: {suite} | Streaming: SSE")

    report: dict[str, Any] = {
        "url": base_url,
        "model": resolved_model,
        "suite": suite,
        "streaming": True,
        "needle_mode": "diverse_non_repetitive",
        "functional": [],
        "sweeps": [],
        "needles": [],
    }

    if not skip_functional:
        print("\n## Functional & Protocol Gates")
        report["functional"] = _run_functional_gates(base_url, resolved_model)
        for r in report["functional"]:
            mark = "PASS" if r["ok"] else "FAIL"
            print(f"  [{mark}] {r['name']:26s} {r['latency_s']:6.3f}s | {r['detail']}")

    if plan["t0"]:
        print(f"\n## Streaming Decode Concurrency Sweep (T=0.0, max_tokens={max_tokens})")
        s0 = _run_concurrency_sweep(base_url, resolved_model, plan["t0"], 0.0, max_tokens)
        report["sweeps"].extend(s0)
        _print_sweep_table(s0)

    if plan["t07"]:
        print(f"\n## Streaming Decode Concurrency Sweep (T=0.7, max_tokens={max_tokens})")
        s7 = _run_concurrency_sweep(base_url, resolved_model, plan["t07"], 0.7, max_tokens)
        report["sweeps"].extend(s7)
        _print_sweep_table(s7)

    if needles:
        print(f"\n## Long-Context Diverse Non-Repetitive Needle Tests (depth={needle_depth:.0%})")
        for nt in needles:
            nr = _run_needle_test(base_url, resolved_model, nt, depth=needle_depth)
            report["needles"].append(nr)
            print(
                f"  [{'HIT ' if nr['hit'] else 'MISS'}] target={nt} actual={nr['prompt_tokens']} tok | "
                f"TTFT={nr['ttft_s']}s | prefill={nr['prefill_tok_s']} tok/s | TPOT={nr['tpot_ms']}ms | ans={nr['answer']}"
            )

    all_ok = (
        all(r["ok"] for r in report["functional"])
        and all(r["ok"] for r in report["sweeps"])
        and all(r["hit"] for r in report["needles"])
    )
    if compare_path:
        with open(compare_path, encoding="utf-8") as fh:
            base_rep = json.load(fh)
        comp = compare_reports(
            base_rep,
            report,
            max_regression_pct=max_regression_pct,
            min_gain_pct=min_gain_pct,
        )
        report["comparison"] = comp
        _print_comparison(comp)
        all_ok = all_ok and bool(comp["passed"])

    report["passed"] = all_ok
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"\n[quasar bench] Wrote JSON report -> {out_path}")

    if card_svg or card_md:
        from quasar.runtime.card import generate_benchmark_card

        generate_benchmark_card(
            report,
            svg_out=card_svg,
            md_out=card_md,
            gpu_label=gpu_label,
            power_w=power_w,
            kv_pool=kv_pool,
            spec_label=spec_label,
        )
        if card_svg:
            print(f"[quasar bench] Wrote SVG scorecard -> {card_svg}")
        if card_md:
            print(f"[quasar bench] Wrote Markdown scorecard -> {card_md}")

    print(f"\n[quasar bench] Verdict: {'ALL GATES PASSED' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1
