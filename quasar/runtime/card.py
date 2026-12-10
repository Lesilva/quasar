"""Shareable SVG and Markdown benchmark scorecard generator (`quasar bench --card` / `quasar card`).

Zero external dependencies (Python stdlib only) — produces crisp dark-mode SVG cards
ready to embed in GitHub READMEs, X/Twitter posts, Reddit r/LocalLLaMA, and community leaderboards.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
import os
from typing import Any

from quasar import __version__
from quasar.runtime.hardware import detect_hardware


def _fmt_num(val: float | int | None, decimals: int = 1) -> str:
    if val is None:
        return "—"
    if decimals == 0:
        return f"{int(round(float(val))):,}"
    return f"{float(val):,.{decimals}f}"


def _fmt_tokens(n: int | None) -> str:
    if not n:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def _extract_summary(report: dict[str, Any]) -> dict[str, Any]:
    sweeps = report.get("sweeps") or []
    t0_sweeps = sorted(
        [s for s in sweeps if abs(float(s.get("temperature", 0.0))) < 0.05],
        key=lambda s: int(s.get("concurrency", 0)),
    )
    t07_sweeps = sorted(
        [s for s in sweeps if abs(float(s.get("temperature", 0.0)) - 0.7) < 0.15],
        key=lambda s: int(s.get("concurrency", 0)),
    )

    c1_row = next((s for s in t0_sweeps if int(s.get("concurrency", 0)) == 1), None)
    if c1_row is None and t0_sweeps:
        c1_row = t0_sweeps[0]
    peak_row = max(sweeps, key=lambda s: float(s.get("agg_tok_s") or 0.0)) if sweeps else None

    func = report.get("functional") or []
    func_pass = sum(1 for r in func if r.get("ok"))
    func_total = len(func)

    needles = sorted(report.get("needles") or [], key=lambda n: int(n.get("target_tokens") or 0))
    best_needle = next((n for n in reversed(needles) if n.get("hit")), needles[-1] if needles else None)

    passed = report.get("passed")
    if passed is None:
        passed = (
            all(r.get("ok", True) for r in func)
            and all(r.get("ok", True) for r in sweeps)
            and all(n.get("hit", True) for n in needles)
        )

    return {
        "model": str(report.get("model") or "quasar-model"),
        "suite": str(report.get("suite") or "custom"),
        "passed": bool(passed),
        "c1_tps": float(c1_row["agg_tok_s"]) if c1_row and c1_row.get("agg_tok_s") else None,
        "peak_tps": float(peak_row["agg_tok_s"]) if peak_row and peak_row.get("agg_tok_s") else None,
        "peak_label": (
            f"C{int(peak_row['concurrency'])} · T={float(peak_row['temperature']):.1f}"
            if peak_row
            else "—"
        ),
        "func_pass": func_pass,
        "func_total": func_total,
        "best_needle": best_needle,
        "t0_sweeps": t0_sweeps,
        "t07_sweeps": t07_sweeps,
    }


def _resolve_gpu_label(gpu_label: str | None) -> str:
    if gpu_label:
        return gpu_label
    hw = detect_hardware()
    if hw.primary is not None and not hw.simulated:
        prefix = f"{len(hw.gpus)}× " if len(hw.gpus) > 1 else "1× "
        return f"{prefix}{hw.primary.name} ({hw.primary.vram_gib:.0f} GB)"
    return "1× NVIDIA RTX PRO 6000 Blackwell (96 GB)"


def _get_agent_sweeps(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract multi-agent sweeps from either `agent_sweeps` or `agent_suite`."""
    sweeps = report.get("agent_sweeps")
    if isinstance(sweeps, list) and sweeps:
        return sweeps
    ag = report.get("agent_suite")
    if isinstance(ag, list) and ag:
        return ag
    if isinstance(ag, dict):
        inner = ag.get("sweeps")
        if isinstance(inner, list) and inner:
            return inner
    return []


def _is_agent_report(report: dict[str, Any]) -> bool:
    """Return True when the report represents a `--suite agent` benchmark."""
    agent_sweeps = _get_agent_sweeps(report)
    if not agent_sweeps:
        return False
    return str(report.get("suite") or "") == "agent" or not (report.get("sweeps") or [])


def _extract_agent_summary(report: dict[str, Any]) -> dict[str, Any]:
    sweeps = sorted(
        _get_agent_sweeps(report),
        key=lambda sw: int(sw.get("concurrency") or 0),
    )
    ag_meta = report.get("agent_suite") if isinstance(report.get("agent_suite"), dict) else {}

    t1_prompt_toks: list[int] = []
    all_turns: list[tuple[int, dict[str, Any]]] = []
    warm_turns: list[dict[str, Any]] = []
    passed_turns = 0

    for sw in sweeps:
        conc = int(sw.get("concurrency") or 0)
        for t in sw.get("turns") or []:
            all_turns.append((conc, t))
            if t.get("ok", True):
                passed_turns += 1
            tnum = int(t.get("turn") or 0)
            if tnum == 1 and int(t.get("prompt_tokens_p50") or 0) > 0:
                t1_prompt_toks.append(int(t["prompt_tokens_p50"]))
            elif tnum >= 2:
                warm_turns.append(t)

    if t1_prompt_toks:
        prefix_tokens = max(t1_prompt_toks)
    else:
        prefix_tokens = int(
            ag_meta.get("prefix_tokens_target")
            or (sweeps[0].get("prefix_tokens_target") if sweeps else 0)
            or 0
        )

    def _sweep_speedup(sw: dict[str, Any], field: str) -> float:
        val = float(sw.get(field) or 0.0)
        if val > 0.0:
            return val
        turns = sw.get("turns") or []
        t1 = next((t for t in turns if int(t.get("turn") or 0) == 1), None)
        warm = [t for t in turns if int(t.get("turn") or 0) >= 2]
        key = "ttft_p50_ms" if "p50" in field else "ttft_p95_ms"
        if t1 and warm:
            w_mean = sum(float(t.get(key) or 0.0) for t in warm) / len(warm)
            t1_val = float(t1.get(key) or 0.0)
            if t1_val > 0.0 and w_mean > 0.0:
                return round(t1_val / w_mean, 2)
        return 0.0

    best_sw = max(sweeps, key=lambda sw: _sweep_speedup(sw, "cache_speedup_p50_x")) if sweeps else None
    best_speedup_p50 = _sweep_speedup(best_sw, "cache_speedup_p50_x") if best_sw else 0.0
    best_speedup_p95 = _sweep_speedup(best_sw, "cache_speedup_p95_x") if best_sw else 0.0
    best_speedup_conc = int(best_sw.get("concurrency") or 0) if best_sw else 0

    peak_pair = max(all_turns, key=lambda item: float(item[1].get("agg_tok_s") or 0.0)) if all_turns else None
    peak_conc = peak_pair[0] if peak_pair else 0
    peak_turn = peak_pair[1] if peak_pair else None

    warm_tpots = [float(t.get("tpot_p50_ms") or 0.0) for t in warm_turns if float(t.get("tpot_p50_ms") or 0.0) > 0.0]
    warm_itl95s = [float(t.get("itl_p95_ms") or 0.0) for t in warm_turns if float(t.get("itl_p95_ms") or 0.0) > 0.0]
    warm_tpot_p50 = (sum(warm_tpots) / len(warm_tpots)) if warm_tpots else None
    warm_itl_p95 = (sum(warm_itl95s) / len(warm_itl95s)) if warm_itl95s else None

    passed = report.get("passed")
    if passed is None:
        passed = all(sw.get("ok", True) for sw in sweeps) and all(t.get("ok", True) for _, t in all_turns)

    return {
        "model": str(report.get("model") or "quasar-model"),
        "suite": str(report.get("suite") or "agent"),
        "passed": bool(passed),
        "sweeps": sweeps,
        "prefix_tokens": prefix_tokens,
        "total_turns": len(all_turns),
        "passed_turns": passed_turns,
        "best_speedup_p50": best_speedup_p50,
        "best_speedup_p95": best_speedup_p95,
        "best_speedup_conc": best_speedup_conc,
        "peak_conc": peak_conc,
        "peak_turn": peak_turn,
        "warm_tpot_p50": warm_tpot_p50,
        "warm_itl_p95": warm_itl_p95,
        "sweep_speedup_fn": _sweep_speedup,
    }


def _render_agent_svg(
    report: dict[str, Any],
    *,
    gpu_label: str | None = None,
    power_w: int | None = None,
    kv_pool: str | None = None,
    spec_label: str | None = None,
    title: str | None = None,
) -> str:
    """Render a dark-mode Multi-Agent Shared-Prefix Coding Benchmark SVG scorecard."""
    s = _extract_agent_summary(report)
    gpu_txt = _resolve_gpu_label(gpu_label)
    if power_w:
        gpu_txt = f"{gpu_txt} · {power_w} W"

    badge_bg = "#0d3b2e" if s["passed"] else "#45121b"
    badge_stroke = "#10b981" if s["passed"] else "#f43f5e"
    badge_fg = "#34d399" if s["passed"] else "#fb7185"
    badge_txt = "ALL GATES PASSED" if s["passed"] else "GATE FAILED"

    prefix_label = f"~{_fmt_tokens(s['prefix_tokens'])} tok" if s["prefix_tokens"] else "—"
    conc_tags = " & ".join(f"C{int(sw.get('concurrency') or 0)}" for sw in s["sweeps"]) or "Multi-Agent"

    speedup_val = f"{s['best_speedup_p50']:.2f}×" if s["best_speedup_p50"] > 0 else "—"
    speedup_sub = (
        f"C{s['best_speedup_conc']} TTFT p50 · p95 {s['best_speedup_p95']:.2f}×"
        if s["best_speedup_conc"]
        else "T1 → T2/T3 prefix reuse"
    )

    if s["peak_turn"]:
        pt = s["peak_turn"]
        peak_val = f"{_fmt_num(pt.get('agg_tok_s'))} tok/s"
        peak_sub = f"C{s['peak_conc']} T{int(pt.get('turn') or 0)} · {pt.get('label') or ''}"
    else:
        peak_val = "—"
        peak_sub = "—"

    tpot_val = f"{_fmt_num(s['warm_tpot_p50'], 2)} ms" if s["warm_tpot_p50"] is not None else "—"
    tpot_sub = (
        f"ITL p95 {_fmt_num(s['warm_itl_p95'], 2)} ms · {s['passed_turns']}/{s['total_turns']} PASS"
        if s["warm_itl_p95"] is not None
        else f"{s['passed_turns']}/{s['total_turns']} turns PASS"
    )

    meta_chips: list[str] = [f"Model: {s['model']}", f"Prefix: {prefix_label}"]
    if kv_pool:
        meta_chips.append(f"KV Pool: {kv_pool}")
    if spec_label:
        meta_chips.append(f"Spec: {spec_label}")
    meta_chips.append(f"Suite: {s['suite']} (3-turn)")
    meta_line = "  ·  ".join(meta_chips)

    all_agg = [
        float(t.get("agg_tok_s") or 0.0)
        for sw in s["sweeps"]
        for t in (sw.get("turns") or [])
    ]
    global_max_agg = max(all_agg, default=1.0) or 1.0

    panel_top = 224
    panel_gap = 16
    row_h = 38
    panel_parts: list[str] = []
    cur_y = panel_top
    speedup_fn = s["sweep_speedup_fn"]

    for sw in s["sweeps"]:
        conc = int(sw.get("concurrency") or 0)
        turns = list(sw.get("turns") or [])
        n_rows = max(1, len(turns))
        panel_h = 64 + n_rows * row_h + 10
        sw_sp50 = speedup_fn(sw, "cache_speedup_p50_x")
        max_ttft = max((float(t.get("ttft_p50_ms") or 0.0) for t in turns), default=1.0) or 1.0

        sp_badge_txt = f"PREFIX REUSE {sw_sp50:.2f}×" if sw_sp50 > 0 else "PREFIX REUSE —"
        panel_parts.append(
            f'<rect x="36" y="{cur_y}" width="848" height="{panel_h}" rx="12" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>'
            f'<text x="52" y="{cur_y + 26}" fill="#f8fafc" font-size="13" font-weight="700" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">C{conc} CONCURRENT AGENTS</text>'
            f'<text x="234" y="{cur_y + 26}" fill="#94a3b8" font-size="11.5" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">'
            f'{escape("T1 Cold Prefill → T2 Tool Followup → T3 Patch Edit")}</text>'
            f'<rect x="690" y="{cur_y + 10}" width="178" height="24" rx="12" fill="#0d3b2e" stroke="#10b981" stroke-width="1"/>'
            f'<text x="779" y="{cur_y + 26}" text-anchor="middle" fill="#34d399" font-size="11" font-weight="700" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">{escape(sp_badge_txt)}</text>'
            f'<text x="52" y="{cur_y + 48}" fill="#64748b" font-size="9.5" font-weight="700" letter-spacing="0.6" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">PHASE / PROMPT</text>'
            f'<text x="204" y="{cur_y + 48}" fill="#64748b" font-size="9.5" font-weight="700" letter-spacing="0.6" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">{escape("TTFT P50 (LOWER IS BETTER)")}</text>'
            f'<text x="496" y="{cur_y + 48}" fill="#64748b" font-size="9.5" font-weight="700" letter-spacing="0.6" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">AGGREGATE TOK/S</text>'
            f'<text x="868" y="{cur_y + 48}" text-anchor="end" fill="#64748b" font-size="9.5" font-weight="700" letter-spacing="0.6" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">TPOT P50 / ITL P95</text>'
            f'<line x1="52" y1="{cur_y + 56}" x2="868" y2="{cur_y + 56}" stroke="#1e293b" stroke-width="1"/>'
        )

        for tidx, t in enumerate(turns):
            ry = cur_y + 64 + tidx * row_h
            tnum = int(t.get("turn") or (tidx + 1))
            label = str(t.get("label") or f"Turn {tnum}")
            ptok = int(t.get("prompt_tokens_p50") or 0)
            ttft_p50 = float(t.get("ttft_p50_ms") or 0.0)
            agg = float(t.get("agg_tok_s") or 0.0)
            tpot_p50 = float(t.get("tpot_p50_ms") or 0.0)
            itl_p95 = float(t.get("itl_p95_ms") or 0.0)
            t_sp = float(t.get("ttft_speedup_vs_t1") or 1.0)

            phase_color = "#fbbf24" if tnum == 1 else ("#38bdf8" if tnum == 2 else "#c084fc")
            ttft_grad = "barGradCold" if tnum == 1 else "barGradWarm"
            agg_grad = "barGradPrimary" if tnum == 3 else "barGradCyan"
            ttft_w = max(6.0, (ttft_p50 / max_ttft) * 144.0) if ttft_p50 > 0 else 6.0
            agg_w = max(6.0, (agg / global_max_agg) * 106.0) if agg > 0 else 6.0

            ttft_txt = f"{_fmt_num(ttft_p50, 1)} ms"
            ttft_sp_svg = (
                f'<tspan fill="#34d399" font-weight="700"> ({t_sp:.2f}×)</tspan>'
                if tnum >= 2 and t_sp > 0
                else ""
            )
            ptok_txt = f"{_fmt_num(ptok, 0)} tok" if ptok > 0 else "—"

            panel_parts.append(
                f'<text x="52" y="{ry + 14}" fill="{phase_color}" font-size="11.5" font-weight="700" '
                f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">'
                f'{escape(f"T{tnum} {label}")}</text>'
                f'<text x="52" y="{ry + 28}" fill="#64748b" font-size="10" '
                f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">{escape(ptok_txt)}</text>'
                f'<rect x="204" y="{ry + 9}" width="144" height="12" rx="3" fill="#1e293b"/>'
                f'<rect x="204" y="{ry + 9}" width="{ttft_w:.1f}" height="12" rx="3" fill="url(#{ttft_grad})"/>'
                f'<text x="356" y="{ry + 19}" fill="#e2e8f0" font-size="11" font-weight="600" '
                f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">'
                f'{escape(ttft_txt)}{ttft_sp_svg}</text>'
                f'<rect x="496" y="{ry + 9}" width="106" height="12" rx="3" fill="#1e293b"/>'
                f'<rect x="496" y="{ry + 9}" width="{agg_w:.1f}" height="12" rx="3" fill="url(#{agg_grad})"/>'
                f'<text x="610" y="{ry + 19}" fill="#f8fafc" font-size="11" font-weight="700" '
                f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">'
                f'{escape(f"{_fmt_num(agg, 1)} tok/s")}</text>'
                f'<text x="868" y="{ry + 14}" text-anchor="end" fill="#e2e8f0" font-size="10.5" font-weight="600" '
                f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">'
                f'{escape(f"TPOT {_fmt_num(tpot_p50, 2)} ms")}</text>'
                f'<text x="868" y="{ry + 28}" text-anchor="end" fill="#94a3b8" font-size="10" '
                f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">'
                f'{escape(f"ITL95 {_fmt_num(itl_p95, 2)} ms")}</text>'
            )

        cur_y += panel_h + panel_gap

    card_h = max(440, cur_y + 44)
    divider_y = card_h - 46
    footer_y = card_h - 22
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    header_title = title or f"QUASAR v{__version__} · MULTI-AGENT BENCHMARK"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{card_h}" viewBox="0 0 920 {card_h}" role="img" aria-label="Quasar Multi-Agent Shared-Prefix Coding Benchmark Scorecard">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#070b14"/>
      <stop offset="55%" stop-color="#0b1222"/>
      <stop offset="100%" stop-color="#111827"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="50%" stop-color="#818cf8"/>
      <stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
    <linearGradient id="barGradCold" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#d97706"/>
      <stop offset="100%" stop-color="#fbbf24"/>
    </linearGradient>
    <linearGradient id="barGradWarm" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="barGradCyan" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="barGradPrimary" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#6366f1"/>
      <stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
  </defs>

  <!-- Card frame -->
  <rect x="1" y="1" width="918" height="{card_h - 2}" rx="16" fill="url(#bgGrad)" stroke="#1e293b" stroke-width="1.5"/>
  <rect x="1" y="1" width="918" height="4" rx="2" fill="url(#accentGrad)"/>

  <!-- Header -->
  <g font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">
    <circle cx="48" cy="46" r="14" fill="#1e1b4b" stroke="#818cf8" stroke-width="1.5"/>
    <circle cx="48" cy="46" r="5" fill="#38bdf8"/>
    <ellipse cx="48" cy="46" rx="18" ry="6" fill="none" stroke="#c084fc" stroke-width="1.2" transform="rotate(-24 48 46)"/>

    <text x="76" y="43" fill="#f8fafc" font-size="19.5" font-weight="800" letter-spacing="0.5">{escape(header_title)}</text>
    <text x="76" y="63" fill="#94a3b8" font-size="12.5" font-weight="500">{escape(gpu_txt)}</text>

    <!-- Status pill -->
    <rect x="720" y="30" width="166" height="30" rx="15" fill="{badge_bg}" stroke="{badge_stroke}" stroke-width="1.2"/>
    <text x="803" y="49" text-anchor="middle" fill="{badge_fg}" font-size="11.5" font-weight="700" letter-spacing="0.5">{escape(badge_txt)}</text>
  </g>

  <!-- Meta line -->
  <text x="36" y="92" fill="#cbd5e1" font-size="12" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">{escape(meta_line)}</text>

  <!-- 4 KPI cards -->
  <g font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">
    <!-- KPI 1: Shared Prefix -->
    <rect x="36" y="110" width="204" height="92" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
    <text x="52" y="133" fill="#94a3b8" font-size="11" font-weight="600" letter-spacing="0.6">SHARED REPO PREFIX</text>
    <text x="52" y="167" fill="#38bdf8" font-size="24" font-weight="800">{escape(prefix_label)}</text>
    <text x="52" y="188" fill="#64748b" font-size="11">{escape(f"{conc_tags} · 3-turn coding")}</text>

    <!-- KPI 2: Cache Speedup -->
    <rect x="252" y="110" width="204" height="92" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
    <text x="268" y="133" fill="#94a3b8" font-size="11" font-weight="600" letter-spacing="0.6">PREFIX-REUSE SPEEDUP</text>
    <text x="268" y="167" fill="#34d399" font-size="24" font-weight="800">{escape(speedup_val)}</text>
    <text x="268" y="188" fill="#64748b" font-size="11">{escape(speedup_sub)}</text>

    <!-- KPI 3: Peak Aggregate -->
    <rect x="468" y="110" width="204" height="92" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
    <text x="484" y="133" fill="#94a3b8" font-size="11" font-weight="600" letter-spacing="0.6">PEAK AGG THROUGHPUT</text>
    <text x="484" y="167" fill="#c084fc" font-size="24" font-weight="800">{escape(peak_val)}</text>
    <text x="484" y="188" fill="#64748b" font-size="11">{escape(peak_sub)}</text>

    <!-- KPI 4: Warm Decode Latency -->
    <rect x="684" y="110" width="200" height="92" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
    <text x="700" y="133" fill="#94a3b8" font-size="11" font-weight="600" letter-spacing="0.6">WARM TPOT P50</text>
    <text x="700" y="167" fill="#f8fafc" font-size="24" font-weight="800">{escape(tpot_val)}</text>
    <text x="700" y="188" fill="#64748b" font-size="11">{escape(tpot_sub)}</text>
  </g>

  <!-- Per-Concurrency Multi-Turn Panels -->
  {"".join(panel_parts)}

  <!-- Footer -->
  <line x1="36" y1="{divider_y}" x2="884" y2="{divider_y}" stroke="#1e293b" stroke-width="1"/>
  <text x="36" y="{footer_y}" fill="#64748b" font-size="11.5" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">github.com/Lesilva/quasar  ·  Blackwell SM12x NVFP4 Runtime</text>
  <text x="884" y="{footer_y}" text-anchor="end" fill="#64748b" font-size="11.5" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">Verified {date_str}</text>
</svg>
"""


def _render_agent_markdown(
    report: dict[str, Any],
    *,
    gpu_label: str | None = None,
    power_w: int | None = None,
    kv_pool: str | None = None,
    spec_label: str | None = None,
) -> str:
    """Render a copy-paste Markdown scorecard for Multi-Agent Shared-Prefix Coding benchmarks."""
    s = _extract_agent_summary(report)
    gpu_txt = _resolve_gpu_label(gpu_label)
    if power_w:
        gpu_txt = f"{gpu_txt} ({power_w} W)"
    prefix_label = f"~{_fmt_tokens(s['prefix_tokens'])} tok" if s["prefix_tokens"] else "—"
    speedup_fn = s["sweep_speedup_fn"]
    speedup_summary = " · ".join(
        f"C{int(sw.get('concurrency') or 0)}: **{speedup_fn(sw, 'cache_speedup_p50_x'):.2f}×** "
        f"(p95 {speedup_fn(sw, 'cache_speedup_p95_x'):.2f}×)"
        for sw in s["sweeps"]
    )
    lines = [
        f"### Quasar v{__version__} Multi-Agent Shared-Prefix Coding Benchmark — `{s['model']}`",
        f"- **Hardware**: {gpu_txt}",
        f"- **Config**: suite=`{s['suite']}` · Shared Prefix=`{prefix_label}`"
        + (f" · KV Pool=`{kv_pool}`" if kv_pool else "")
        + (f" · Spec=`{spec_label}`" if spec_label else ""),
        f"- **Verdict**: {'ALL GATES PASSED' if s['passed'] else 'GATE FAILED'} (`{s['passed_turns']}/{s['total_turns']}` turns passed)",
    ]
    if speedup_summary:
        lines.append(f"- **Prefix-Reuse TTFT Speedup**: {speedup_summary}")
    lines.append("")
    lines.append(
        "| Conc | Turn | Phase | Prompt tok | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | ITL p95 (ms) | Agg tok/s | Cache Speedup |"
    )
    lines.append(
        "|------|------|-------|-----------:|--------------:|--------------:|--------------:|-------------:|----------:|--------------:|"
    )
    for sw in s["sweeps"]:
        conc = int(sw.get("concurrency") or 0)
        for t in sw.get("turns") or []:
            tnum = int(t.get("turn") or 0)
            label = str(t.get("label") or f"Turn {tnum}")
            ptok = int(t.get("prompt_tokens_p50") or 0)
            lines.append(
                f"| C{conc} | T{tnum} | {label} | {ptok:,} | "
                f"{float(t.get('ttft_p50_ms') or 0.0):,.1f} | "
                f"{float(t.get('ttft_p95_ms') or 0.0):,.1f} | "
                f"{float(t.get('tpot_p50_ms') or 0.0):.2f} | "
                f"{float(t.get('itl_p95_ms') or 0.0):.2f} | "
                f"**{float(t.get('agg_tok_s') or 0.0):,.1f}** | "
                f"{float(t.get('ttft_speedup_vs_t1') or 1.0):.2f}× |"
            )
    lines.append("")
    lines.append("*Generated by `quasar bench --suite agent --card` — https://github.com/Lesilva/quasar*")
    return "\n".join(lines) + "\n"


def render_benchmark_svg(
    report: dict[str, Any],
    *,
    gpu_label: str | None = None,
    power_w: int | None = None,
    kv_pool: str | None = None,
    spec_label: str | None = None,
    title: str | None = None,
) -> str:
    """Render a self-contained dark-mode SVG hardware benchmark scorecard."""
    if _is_agent_report(report):
        return _render_agent_svg(
            report,
            gpu_label=gpu_label,
            power_w=power_w,
            kv_pool=kv_pool,
            spec_label=spec_label,
            title=title,
        )
    s = _extract_summary(report)
    gpu_txt = _resolve_gpu_label(gpu_label)
    if power_w:
        gpu_txt = f"{gpu_txt} · {power_w} W"

    badge_bg = "#0d3b2e" if s["passed"] else "#45121b"
    badge_stroke = "#10b981" if s["passed"] else "#f43f5e"
    badge_fg = "#34d399" if s["passed"] else "#fb7185"
    badge_txt = "ALL GATES PASSED" if s["passed"] else "GATE FAILED"

    c1_val = f"{_fmt_num(s['c1_tps'])} tok/s" if s["c1_tps"] is not None else "—"
    peak_val = f"{_fmt_num(s['peak_tps'])} tok/s" if s["peak_tps"] is not None else "—"
    if s["best_needle"]:
        bn = s["best_needle"]
        ntok = int(bn.get("prompt_tokens") or bn.get("target_tokens") or 0)
        needle_val = f"{_fmt_tokens(ntok)} {'HIT' if bn.get('hit') else 'MISS'}"
        needle_sub = f"{_fmt_num(bn.get('prefill_tok_s'), 0)} tok/s · {bn.get('wall_s', 0)}s"
    else:
        needle_val = "Not Run"
        needle_sub = "use --suite long"

    func_val = f"{s['func_pass']}/{s['func_total']} PASS" if s["func_total"] else "—"
    func_sub = "Math · ZH · Tool · VL · Anthropic" if s["func_total"] >= 5 else f"{s['func_total']} checks"

    # Build horizontal bar rows from T=0 sweeps (fall back to T=0.7 if T=0 empty).
    bars_src = s["t0_sweeps"] or s["t07_sweeps"]
    bars_src = bars_src[:6]
    max_bar_tps = max((float(r.get("agg_tok_s") or 0.0) for r in bars_src), default=1.0)
    bar_svg_parts: list[str] = []
    bar_top = 248
    row_h = 28
    bar_x = 128
    bar_max_w = 570
    for idx, row in enumerate(bars_src):
        y = bar_top + idx * row_h
        conc = int(row.get("concurrency", 1))
        temp = float(row.get("temperature", 0.0))
        agg = float(row.get("agg_tok_s") or 0.0)
        per_req = float(row.get("per_req_tok_s") or 0.0)
        w = max(8.0, (agg / max(max_bar_tps, 1e-6)) * bar_max_w)
        grad_id = "barGradPrimary" if idx == len(bars_src) - 1 else "barGradCyan"
        bar_svg_parts.append(
            f'<text x="36" y="{y + 15}" fill="#94a3b8" font-size="12" font-weight="600" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">'
            f'C{conc:<2d} (T={temp:.1f})</text>'
            f'<rect x="{bar_x}" y="{y + 3}" width="{bar_max_w}" height="15" rx="4" fill="#1e293b"/>'
            f'<rect x="{bar_x}" y="{y + 3}" width="{w:.1f}" height="15" rx="4" fill="url(#{grad_id})"/>'
            f'<text x="{bar_x + bar_max_w + 14}" y="{y + 15}" fill="#f8fafc" font-size="12" font-weight="700" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">'
            f'{_fmt_num(agg)} tok/s</text>'
            f'<text x="884" y="{y + 15}" text-anchor="end" fill="#64748b" font-size="11" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">'
            f'{_fmt_num(per_req)}/req</text>'
        )

    if not bar_svg_parts:
        bar_svg_parts.append(
            '<text x="36" y="268" fill="#64748b" font-size="13" '
            'font-family="system-ui, -apple-system, Segoe UI, sans-serif">'
            'No concurrency sweep data in report.</text>'
        )

    card_h = max(350, bar_top + max(1, len(bars_src)) * row_h + 62)
    footer_y = card_h - 24
    divider_y = card_h - 50

    meta_chips: list[str] = [f"Model: {s['model']}"]
    if kv_pool:
        meta_chips.append(f"KV Pool: {kv_pool}")
    if spec_label:
        meta_chips.append(f"Spec: {spec_label}")
    suite_chip = f"{s['suite']} (unique-prompt)" if report.get("unique_prompt") else s["suite"]
    meta_chips.append(f"Suite: {suite_chip}")
    meta_line = "  ·  ".join(meta_chips)

    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    header_title = title or f"QUASAR v{__version__}"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{card_h}" viewBox="0 0 920 {card_h}" role="img" aria-label="Quasar Benchmark Scorecard">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#070b14"/>
      <stop offset="55%" stop-color="#0b1222"/>
      <stop offset="100%" stop-color="#111827"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="50%" stop-color="#818cf8"/>
      <stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
    <linearGradient id="barGradCyan" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="barGradPrimary" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#6366f1"/>
      <stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
  </defs>

  <!-- Card frame -->
  <rect x="1" y="1" width="918" height="{card_h - 2}" rx="16" fill="url(#bgGrad)" stroke="#1e293b" stroke-width="1.5"/>
  <rect x="1" y="1" width="918" height="4" rx="2" fill="url(#accentGrad)"/>

  <!-- Header -->
  <g font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">
    <circle cx="48" cy="46" r="14" fill="#1e1b4b" stroke="#818cf8" stroke-width="1.5"/>
    <circle cx="48" cy="46" r="5" fill="#38bdf8"/>
    <ellipse cx="48" cy="46" rx="18" ry="6" fill="none" stroke="#c084fc" stroke-width="1.2" transform="rotate(-24 48 46)"/>

    <text x="76" y="43" fill="#f8fafc" font-size="20" font-weight="800" letter-spacing="0.6">{escape(header_title)}</text>
    <text x="76" y="63" fill="#94a3b8" font-size="12.5" font-weight="500">{escape(gpu_txt)}</text>

    <!-- Status pill -->
    <rect x="720" y="30" width="166" height="30" rx="15" fill="{badge_bg}" stroke="{badge_stroke}" stroke-width="1.2"/>
    <text x="803" y="49" text-anchor="middle" fill="{badge_fg}" font-size="11.5" font-weight="700" letter-spacing="0.5">{escape(badge_txt)}</text>
  </g>

  <!-- Meta line -->
  <text x="36" y="92" fill="#cbd5e1" font-size="12" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">{escape(meta_line)}</text>

  <!-- 4 KPI cards -->
  <g font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">
    <!-- KPI 1: C1 -->
    <rect x="36" y="110" width="204" height="92" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
    <text x="52" y="133" fill="#94a3b8" font-size="11" font-weight="600" letter-spacing="0.6">SINGLE-STREAM (C1)</text>
    <text x="52" y="167" fill="#38bdf8" font-size="24" font-weight="800">{escape(c1_val)}</text>
    <text x="52" y="188" fill="#64748b" font-size="11">Greedy T=0.0 decode</text>

    <!-- KPI 2: Peak Aggregate -->
    <rect x="252" y="110" width="204" height="92" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
    <text x="268" y="133" fill="#94a3b8" font-size="11" font-weight="600" letter-spacing="0.6">PEAK AGGREGATE</text>
    <text x="268" y="167" fill="#c084fc" font-size="24" font-weight="800">{escape(peak_val)}</text>
    <text x="268" y="188" fill="#64748b" font-size="11">{escape(s['peak_label'])}</text>

    <!-- KPI 3: Long Context Needle -->
    <rect x="468" y="110" width="204" height="92" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
    <text x="484" y="133" fill="#94a3b8" font-size="11" font-weight="600" letter-spacing="0.6">LONG-CONTEXT NEEDLE</text>
    <text x="484" y="167" fill="#34d399" font-size="24" font-weight="800">{escape(needle_val)}</text>
    <text x="484" y="188" fill="#64748b" font-size="11">{escape(needle_sub)}</text>

    <!-- KPI 4: Functional Gates -->
    <rect x="684" y="110" width="200" height="92" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>
    <text x="700" y="133" fill="#94a3b8" font-size="11" font-weight="600" letter-spacing="0.6">FUNCTIONAL GATES</text>
    <text x="700" y="167" fill="#f8fafc" font-size="24" font-weight="800">{escape(func_val)}</text>
    <text x="700" y="188" fill="#64748b" font-size="11">{escape(func_sub)}</text>
  </g>

  <!-- Concurrency Sweep Section -->
  <text x="36" y="232" fill="#94a3b8" font-size="11" font-weight="700" letter-spacing="0.8" font-family="system-ui, -apple-system, Segoe UI, sans-serif">CONCURRENCY THROUGHPUT SWEEP (AGGREGATE TOK/S)</text>
  {"".join(bar_svg_parts)}

  <!-- Footer -->
  <line x1="36" y1="{divider_y}" x2="884" y2="{divider_y}" stroke="#1e293b" stroke-width="1"/>
  <text x="36" y="{footer_y}" fill="#64748b" font-size="11.5" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">github.com/Lesilva/quasar  ·  Blackwell SM12x NVFP4 Runtime</text>
  <text x="884" y="{footer_y}" text-anchor="end" fill="#64748b" font-size="11.5" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace">Verified {date_str}</text>
</svg>
"""


def render_benchmark_markdown(
    report: dict[str, Any],
    *,
    gpu_label: str | None = None,
    power_w: int | None = None,
    kv_pool: str | None = None,
    spec_label: str | None = None,
) -> str:
    """Render a copy-paste Markdown summary block for Reddit / GitHub / X."""
    if _is_agent_report(report):
        return _render_agent_markdown(
            report,
            gpu_label=gpu_label,
            power_w=power_w,
            kv_pool=kv_pool,
            spec_label=spec_label,
        )
    s = _extract_summary(report)
    gpu_txt = _resolve_gpu_label(gpu_label)
    if power_w:
        gpu_txt = f"{gpu_txt} ({power_w} W)"
    lines = [
        f"### Quasar v{__version__} Benchmark — `{s['model']}`",
        f"- **Hardware**: {gpu_txt}",
        f"- **Config**: suite=`{s['suite']}`"
        + (" · mode=`unique-prompt`" if report.get("unique_prompt") else "")
        + (f" · KV Pool=`{kv_pool}`" if kv_pool else "")
        + (f" · Spec=`{spec_label}`" if spec_label else ""),
        f"- **Verdict**: {'PASS' if s['passed'] else 'FAIL'} (`{s['func_pass']}/{s['func_total']}` functional gates)",
        "",
    ]
    sweeps = report.get("sweeps") or []
    if sweeps:
        lines.append("| Temp | Conc | Agg tok/s | Per-Req tok/s | Wall (s) |")
        lines.append("|------|------|----------:|--------------:|---------:|")
        for r in sweeps:
            lines.append(
                f"| T={float(r['temperature']):.1f} | C{int(r['concurrency'])} | "
                f"**{float(r['agg_tok_s']):,.1f}** | {float(r['per_req_tok_s']):,.1f} | {float(r['wall_s']):.2f} |"
            )
        lines.append("")
    needles = report.get("needles") or []
    if needles:
        lines.append("| Needle Context | Prefill tok/s | Wall (s) | Result |")
        lines.append("|----------------|--------------:|---------:|--------|")
        for n in needles:
            ntok = int(n.get("prompt_tokens") or n.get("target_tokens") or 0)
            lines.append(
                f"| {_fmt_tokens(ntok)} (`{ntok:,}` tok) | {float(n.get('prefill_tok_s') or 0):,.1f} | "
                f"{float(n.get('wall_s') or 0):.2f} | {'HIT' if n.get('hit') else 'MISS'} |"
            )
        lines.append("")
    lines.append("*Generated by `quasar bench --card` — https://github.com/Lesilva/quasar*")
    return "\n".join(lines) + "\n"


def generate_benchmark_card(
    report_or_path: dict[str, Any] | str,
    svg_out: str | None = None,
    md_out: str | None = None,
    *,
    gpu_label: str | None = None,
    power_w: int | None = None,
    kv_pool: str | None = None,
    spec_label: str | None = None,
    title: str | None = None,
) -> tuple[str | None, str | None]:
    """Generate SVG and/or Markdown scorecards from a report dict or JSON file."""
    if isinstance(report_or_path, str):
        with open(report_or_path, encoding="utf-8") as fh:
            report = json.load(fh)
    else:
        report = report_or_path

    svg_str: str | None = None
    md_str: str | None = None
    if svg_out:
        svg_str = render_benchmark_svg(
            report,
            gpu_label=gpu_label,
            power_w=power_w,
            kv_pool=kv_pool,
            spec_label=spec_label,
            title=title,
        )
        parent = os.path.dirname(os.path.abspath(svg_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(svg_out, "w", encoding="utf-8") as fh:
            fh.write(svg_str)
    if md_out:
        md_str = render_benchmark_markdown(
            report,
            gpu_label=gpu_label,
            power_w=power_w,
            kv_pool=kv_pool,
            spec_label=spec_label,
        )
        parent = os.path.dirname(os.path.abspath(md_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(md_out, "w", encoding="utf-8") as fh:
            fh.write(md_str)
    return svg_str, md_str


# Backwards/ergonomic aliases for direct Python callers
render_svg_card = render_benchmark_svg
render_markdown_card = render_benchmark_markdown
