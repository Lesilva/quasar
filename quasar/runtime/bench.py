"""Built-in benchmark and acceptance CLI suite (`quasar bench`).

Zero external dependencies (Python stdlib only) so it runs identically inside the
Quasar container and from any macOS/Linux client host.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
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


_ACTIVE_API_KEY: str | None = None


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0, headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any], float]:
    hdrs = {"Content-Type": "application/json"}
    if _ACTIVE_API_KEY:
        hdrs["Authorization"] = f"Bearer {_ACTIVE_API_KEY}"
        hdrs["x-api-key"] = _ACTIVE_API_KEY
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data is not None else "GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": raw}
        return e.code, body, time.perf_counter() - t0


def _discover_model(base_url: str, requested: str) -> str:
    if requested != "auto":
        return requested
    status, body, _ = _http_json(f"{base_url}/v1/models", timeout=15.0)
    if status != 200 or not body.get("data"):
        raise RuntimeError(f"Failed to auto-detect model from {base_url}/v1/models: HTTP {status} {body}")
    return str(body["data"][0]["id"])


def _chat(base_url: str, model: str, messages: list[dict[str, Any]], max_tokens: int = 128, temperature: float = 0.0, extra: dict[str, Any] | None = None, timeout: float = 300.0) -> tuple[int, dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if extra:
        payload.update(extra)
    return _http_json(f"{base_url}/v1/chat/completions", payload=payload, timeout=timeout)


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


def _run_concurrency_sweep(base_url: str, model: str, conc_list: list[int], temperature: float, max_tokens: int) -> list[dict[str, Any]]:
    prompts = [
        f"Request {i}: Write a detailed technical explanation of CUDA warp scheduling, tensor cores, and memory coalescing with a short code example."
        for i in range(max(conc_list))
    ]
    # Warm up decode path once before timed concurrency sweep.
    _chat(
        base_url,
        model,
        [{"role": "user", "content": "Say ready."}],
        max_tokens=16,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=60.0,
    )
    rows: list[dict[str, Any]] = []
    for c in conc_list:
        t0 = time.perf_counter()

        def _one(idx: int) -> tuple[int, int, float]:
            st, body, dt = _chat(
                base_url,
                model,
                [{"role": "user", "content": prompts[idx]}],
                max_tokens=max_tokens,
                temperature=temperature,
                extra={"chat_template_kwargs": {"enable_thinking": False}},
                timeout=300.0,
            )
            usage = body.get("usage") or {}
            return st, int(usage.get("completion_tokens") or 0), dt

        with ThreadPoolExecutor(max_workers=c) as ex:
            outs = list(ex.map(_one, range(c)))
        wall = time.perf_counter() - t0
        ok_n = sum(1 for st, tok, _ in outs if st == 200 and tok > 0)
        tot_tok = sum(tok for st, tok, _ in outs if st == 200)
        agg_tps = tot_tok / max(wall, 1e-6)
        per_req = agg_tps / max(c, 1)
        rows.append({
            "temperature": temperature,
            "concurrency": c,
            "ok": ok_n == c,
            "total_tokens": tot_tok,
            "wall_s": round(wall, 3),
            "agg_tok_s": round(agg_tps, 1),
            "per_req_tok_s": round(per_req, 1),
        })
    return rows


def _run_needle_test(base_url: str, model: str, target_tokens: int) -> dict[str, Any]:
    needle_code = f"QUASAR-NEEDLE-{target_tokens // 1000}K-7919"
    # ~15 tokens per line on Qwen3.8/Qwen4 BPE; place needle near 55% depth.
    chunk_line = "Telemetry log entry: subsystem nominal, checksum verified, queue balanced.\n"
    approx_lines = max(100, int(target_tokens / 15.0))
    mid = int(approx_lines * 0.55)
    body_text = (
        chunk_line * mid
        + f"\nTELEMETRY ARCHIVE RECORD: The benchmark batch identifier is {needle_code}. Record it verbatim.\n\n"
        + chunk_line * (approx_lines - mid)
        + "\nQuestion: What is the exact benchmark batch identifier from the TELEMETRY ARCHIVE RECORD? Reply with the identifier only."
    )
    st, body, wall = _chat(
        base_url,
        model,
        [{"role": "user", "content": body_text}],
        max_tokens=48,
        temperature=0.0,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=600.0,
    )
    usage = body.get("usage") or {}
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    ans = (((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip() if st == 200 else ""
    hit = st == 200 and needle_code in ans
    return {
        "target_tokens": target_tokens,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "wall_s": round(wall, 2),
        "prefill_tok_s": round(ptok / max(wall, 1e-6), 1),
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
            f"t0={plan['t0']} t07={plan['t07']} needles={needles} max_tokens={max_tokens}"
            + (f" compare={compare_path}" if compare_path else "")
        )
        return 0

    resolved_model = _discover_model(base_url, model)
    print(f"[quasar bench] Target: {base_url} | Model: {resolved_model} | Suite: {suite}")

    report: dict[str, Any] = {
        "url": base_url,
        "model": resolved_model,
        "suite": suite,
        "functional": [],
        "sweeps": [],
        "needles": [],
    }

    print("\n## Functional & Protocol Gates")
    report["functional"] = _run_functional_gates(base_url, resolved_model)
    for r in report["functional"]:
        mark = "PASS" if r["ok"] else "FAIL"
        print(f"  [{mark}] {r['name']:26s} {r['latency_s']:6.3f}s | {r['detail']}")

    if plan["t0"]:
        print(f"\n## Decode Concurrency Sweep (T=0.0, max_tokens={max_tokens})")
        s0 = _run_concurrency_sweep(base_url, resolved_model, plan["t0"], 0.0, max_tokens)
        report["sweeps"].extend(s0)
        print("| Temp | Conc | Status | Total Tok | Wall (s) | Agg tok/s | Per-Req tok/s |")
        print("|------|------|--------|-----------|----------|-----------|---------------|")
        for r in s0:
            print(f"| {r['temperature']:.1f} | C{r['concurrency']:<2d} | {'PASS' if r['ok'] else 'FAIL'} | {r['total_tokens']:9d} | {r['wall_s']:8.3f} | {r['agg_tok_s']:9.1f} | {r['per_req_tok_s']:13.1f} |")

    if plan["t07"]:
        print(f"\n## Decode Concurrency Sweep (T=0.7, max_tokens={max_tokens})")
        s7 = _run_concurrency_sweep(base_url, resolved_model, plan["t07"], 0.7, max_tokens)
        report["sweeps"].extend(s7)
        print("| Temp | Conc | Status | Total Tok | Wall (s) | Agg tok/s | Per-Req tok/s |")
        print("|------|------|--------|-----------|----------|-----------|---------------|")
        for r in s7:
            print(f"| {r['temperature']:.1f} | C{r['concurrency']:<2d} | {'PASS' if r['ok'] else 'FAIL'} | {r['total_tokens']:9d} | {r['wall_s']:8.3f} | {r['agg_tok_s']:9.1f} | {r['per_req_tok_s']:13.1f} |")

    if needles:
        print("\n## Long-Context Needle Tests")
        for nt in needles:
            nr = _run_needle_test(base_url, resolved_model, nt)
            report["needles"].append(nr)
            print(f"  [{'HIT ' if nr['hit'] else 'MISS'}] target={nt} actual={nr['prompt_tokens']} tok | wall={nr['wall_s']}s | prefill~={nr['prefill_tok_s']} tok/s | ans={nr['answer']}")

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
