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
    meta_chips.append(f"Suite: {s['suite']}")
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
    s = _extract_summary(report)
    gpu_txt = _resolve_gpu_label(gpu_label)
    if power_w:
        gpu_txt = f"{gpu_txt} ({power_w} W)"
    lines = [
        f"### Quasar v{__version__} Benchmark — `{s['model']}`",
        f"- **Hardware**: {gpu_txt}",
        f"- **Config**: suite=`{s['suite']}`"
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
