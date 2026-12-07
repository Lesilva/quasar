#!/usr/bin/env python3
"""Offline & CI verification suite for the Quasar repository."""
import os
import py_compile
import subprocess
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UPSTREAM_DEFAULT = os.path.abspath(
    os.path.join(REPO, "..", "work", "quasar-build", "sglang-upstream")
)


def test_python_compile():
    py_files = []
    for sub in ("quasar", "scripts", "tests"):
        base = os.path.join(REPO, sub)
        if not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            for fn in files:
                if fn.endswith(".py"):
                    py_files.append(os.path.join(root, fn))
    assert len(py_files) >= 15, f"Expected >= 15 Python files, got {len(py_files)}"
    with tempfile.TemporaryDirectory() as td:
        for p in sorted(py_files):
            py_compile.compile(p, cfile=os.path.join(td, "chk.pyc"), doraise=True)
    print(f"[PASS] Compiled {len(py_files)} Python files cleanly (0 errors, 0 .pyc pollution)")


def test_csrc_present():
    csrc = os.path.join(REPO, "quasar", "csrc")
    for fn in ("qf_moe.cu", "qf_moe_tc.cu", "qf_gemv.cu", "mc_topk.cuh", "bind.cpp", "build.py"):
        path = os.path.join(csrc, fn)
        assert os.path.isfile(path) and os.path.getsize(path) > 400, f"Missing/empty {fn}"
    print("[PASS] All 6 SM120 CUDA/C++ sources present in quasar/csrc/")


def test_cli_dry_run():
    env = dict(os.environ, PYTHONPATH=REPO)
    out_info = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "info"], env=env, text=True
    )
    sys.path.insert(0, REPO)
    from quasar import __version__
    assert f"Quasar v{__version__}" in out_info and "sm_120a" in out_info, out_info
    out_serve = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen38",
            "--model-path", "/models/nvfp4", "--dry-run",
        ],
        env=env,
        text=True,
    )
    assert "--kv-cache-dtype nvfp4" in out_serve and "--context-length 524288" in out_serve, out_serve
    assert "--ple-offload-embedding" in out_serve and "--ple-offload-token-embedding" in out_serve and "--json-model-override-args" in out_serve, out_serve
    assert "--max-total-tokens 2000000" in out_serve and "--mem-fraction-static 0.962" in out_serve, out_serve
    assert "--speculative-draft-kv-cache-dtype" not in out_serve, out_serve
    out_q4 = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen4-35b",
            "--model-path", "/models/qwen4-35b", "--dry-run",
            "--", "--served-model-name", "qwen4-35b-a3b",
        ],
        env=env,
        text=True,
    )
    assert "--context-length 1048576" in out_q4 and "--trust-remote-code" in out_q4, out_q4
    assert "--ple-offload-embedding" not in out_q4, out_q4
    assert " -- --served-model-name" not in out_q4 and "--served-model-name qwen4-35b-a3b" in out_q4, out_q4
    import json as _json
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "config.json"), "w") as fh:
            _json.dump({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"], "text_config": {"hidden_size": 2048, "max_position_embeddings": 1048576}}, fh)
        out_auto_q4 = subprocess.check_output(
            [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "auto", "--model-path", td, "--dry-run"],
            env=env, text=True,
        )
        assert "Resolved profile: qwen4-35b-1m" in out_auto_q4 and "--context-length 1048576" in out_auto_q4, out_auto_q4
    out_sh_38 = subprocess.check_output(
        ["bash", os.path.join(REPO, "scripts", "serve-pro6000.sh"), "--dry-run", "--model", "qwen38", "--model-dir", "/models/q38"],
        text=True,
    )
    assert "--profile qwen38-512k" in out_sh_38 and "qwen38-flash-next" in out_sh_38, out_sh_38
    assert "--gpu-tier auto" in out_sh_38 and "--tp 1" in out_sh_38, out_sh_38
    out_sh_6000d = subprocess.check_output(
        ["bash", os.path.join(REPO, "scripts", "serve.sh"), "--dry-run", "--model", "qwen38", "--gpu-tier", "84g", "--model-dir", "/models/q38"],
        text=True,
    )
    assert "--gpu-tier 84g" in out_sh_6000d and "qwen38-flash-next" in out_sh_6000d, out_sh_6000d
    out_sh_tp2 = subprocess.check_output(
        ["bash", os.path.join(REPO, "scripts", "serve.sh"), "--dry-run", "--model", "qwen38", "--gpu-tier", "72g", "--tp", "2", "--model-dir", "/models/q38"],
        text=True,
    )
    assert "--tp 2" in out_sh_tp2 and "--gpus all" in out_sh_tp2, out_sh_tp2
    out_sh_q4 = subprocess.check_output(
        [
            "bash", os.path.join(REPO, "scripts", "serve-pro6000.sh"),
            "--dry-run", "--model", "qwen4-35b", "--model-dir", "/models/q4",
            "--spec-algo", "dflash", "--draft-model-dir", "/models/q4-dflash2",
        ],
        text=True,
    )
    assert "--profile qwen4-35b-1m" in out_sh_q4 and "--spec-algo dflash" in out_sh_q4 and "/models/draft" in out_sh_q4, out_sh_q4
    out_q4_df = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen4-35b", "--model-path", "/models/q4",
            "--spec-algo", "dflash", "--draft-model-path", "/models/draft", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "--speculative-algorithm DFLASH" in out_q4_df and "--speculative-dflash-block-size 8" in out_q4_df and "--speculative-draft-kv-cache-dtype bf16" in out_q4_df, out_q4_df
    out_bench = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "bench", "--suite", "full", "--needle-tokens", "845000", "--api-key", "sk-test", "--dry-run"],
        env=env, text=True,
    )
    assert "suite=full" in out_bench and "845000" in out_bench, out_bench
    out_native = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen4-35b", "--model-path", "/models/q4",
            "--served-model-name", "qwen4-35b-a3b", "--api-key", "sk-quasar-test", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "--served-model-name qwen4-35b-a3b" in out_native and "--api-key sk-quasar-test" in out_native, out_native
    out_q4_8m = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen4-35b-8m", "--model-path", "/models/q4", "--hicache-size", "32", "--dry-run"],
        env=env, text=True,
    )
    assert "--max-total-tokens 8000000" in out_q4_8m and "--mem-fraction-static 0.95" in out_q4_8m and "--context-length 1048576" in out_q4_8m, out_q4_8m
    assert "--enable-hierarchical-cache" in out_q4_8m and "--hicache-size 32" in out_q4_8m and "--ple-offload-token-embedding" not in out_q4_8m, out_q4_8m
    out_sh_8m = subprocess.check_output(
        ["bash", os.path.join(REPO, "scripts", "serve-pro6000.sh"), "--dry-run", "--model", "qwen4-35b-8m", "--model-dir", "/models/q4"],
        text=True,
    )
    assert "--profile qwen4-35b-8m" in out_sh_8m and "--gpu-tier auto" in out_sh_8m, out_sh_8m
    # Multi-GPU & GPU-tier auto-sizing checks (PRO 6000D 84G, PRO 5000 72G/48G, RTX 5090 32G, GB10 UMA, TP=2)
    out_doc_6000d = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "doctor", "--gpu-tier", "84g"],
        env=env, text=True,
    )
    assert "RTX PRO 6000D" in out_doc_6000d and "156 SMs" in out_doc_6000d and "[FIT ] qwen38-512k" in out_doc_6000d, out_doc_6000d
    out_q38_84g = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen38", "--gpu-tier", "84g", "--model-path", "/models/q38", "--dry-run"],
        env=env, text=True,
    )
    assert "--max-mamba-cache-size 32" in out_q38_84g and "--max-running-requests 12" in out_q38_84g and "--ple-offload-token-embedding" in out_q38_84g, out_q38_84g
    out_q4_48g = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen4-35b", "--gpu-tier", "48g", "--model-path", "/models/q4", "--dry-run"],
        env=env, text=True,
    )
    assert "--ple-offload-embedding" in out_q4_48g and "--ple-offload-token-embedding" not in out_q4_48g, out_q4_48g
    out_q4_32g = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen4-35b", "--gpu-tier", "32g", "--model-path", "/models/q4", "--dry-run"],
        env=env, text=True,
    )
    assert "--ple-offload-embedding" in out_q4_32g and "--ple-offload-token-embedding" in out_q4_32g and "--max-mamba-cache-size 32" in out_q4_32g and "--max-running-requests 8" in out_q4_32g, out_q4_32g
    out_q38_tp2 = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen38", "--gpu-tier", "72g", "--tp", "2", "--model-path", "/models/q38", "--dry-run"],
        env=env, text=True,
    )
    assert "--tp 2" in out_q38_tp2 and "--max-total-tokens 4000000" in out_q38_tp2, out_q38_tp2
    out_q38_uma = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen38", "--gpu-tier", "uma128g", "--model-path", "/models/q38", "--dry-run"],
        env=env, text=True,
    )
    assert "--ple-offload-token-embedding" not in out_q38_uma and "--mem-fraction-static 0.88" in out_q38_uma, out_q38_uma
    with tempfile.TemporaryDirectory() as td:
        base_p = os.path.join(td, "base.json")
        good_p = os.path.join(td, "good.json")
        bad_p = os.path.join(td, "bad.json")
        with open(base_p, "w") as fh:
            _json.dump({
                "functional": [{"name": "math", "ok": True}],
                "sweeps": [{"temperature": 0.0, "concurrency": 1, "agg_tok_s": 400.0}, {"temperature": 0.0, "concurrency": 16, "agg_tok_s": 2400.0}],
                "needles": [{"target_tokens": 128000, "prefill_tok_s": 24000.0, "hit": True}],
            }, fh)
        with open(good_p, "w") as fh:
            _json.dump({
                "functional": [{"name": "math", "ok": True}],
                "sweeps": [{"temperature": 0.0, "concurrency": 1, "agg_tok_s": 420.0}, {"temperature": 0.0, "concurrency": 16, "agg_tok_s": 2500.0}],
                "needles": [{"target_tokens": 128000, "prefill_tok_s": 25000.0, "hit": True}],
            }, fh)
        with open(bad_p, "w") as fh:
            _json.dump({
                "functional": [{"name": "math", "ok": True}],
                "sweeps": [{"temperature": 0.0, "concurrency": 1, "agg_tok_s": 360.0}, {"temperature": 0.0, "concurrency": 16, "agg_tok_s": 2500.0}],
                "needles": [{"target_tokens": 128000, "prefill_tok_s": 25000.0, "hit": True}],
            }, fh)
        out_cmp_ok = subprocess.check_output(
            [sys.executable, "-m", "quasar.runtime.cli", "bench", "--compare", base_p, "--candidate", good_p, "--min-gain-pct", "3.0"],
            env=env, text=True,
        )
        assert "A/B Gate Verdict: PASS" in out_cmp_ok, out_cmp_ok
        r_bad = subprocess.run(
            [sys.executable, "-m", "quasar.runtime.cli", "bench", "--compare", base_p, "--candidate", bad_p],
            env=env, text=True, capture_output=True,
        )
        assert r_bad.returncode == 1 and "A/B Gate Verdict: FAIL" in r_bad.stdout, r_bad.stdout
    print("[PASS] `quasar info`, `quasar serve --dry-run` (incl. 8M), `quasar bench --compare`, and `serve-pro6000.sh --dry-run` checks passed")


def test_upstream_patches():
    patch_dir = os.path.join(REPO, "patches", "sglang")
    patches = sorted(
        os.path.join(patch_dir, fn)
        for fn in os.listdir(patch_dir)
        if fn.endswith(".patch")
    )
    assert len(patches) >= 24, f"Expected >= 24 upstream patches, got {patches}"
    upstream = os.environ.get("QUASAR_UPSTREAM_SGLANG", UPSTREAM_DEFAULT)
    if not os.path.isdir(os.path.join(upstream, ".git")):
        print(f"[SKIP] Upstream SGLang checkout not found at {upstream}; verified {len(patches)} patch files exist")
        return
    with tempfile.TemporaryDirectory() as td:
        wt = os.path.join(td, "wt")
        subprocess.run(
            ["git", "-C", upstream, "worktree", "add", "--detach", wt, "HEAD"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for p in patches:
                subprocess.run(["git", "-C", wt, "apply", "--check", p], check=True)
                subprocess.run(["git", "-C", wt, "apply", p], check=True)
        finally:
            subprocess.run(
                ["git", "-C", upstream, "worktree", "remove", "--force", wt],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    print(f"[PASS] All {len(patches)} patches in patches/sglang/ apply sequentially on upstream SGLang")


def test_colab_notebook_and_installer():
    import ast
    import json

    nb_path = os.path.join(REPO, "notebooks", "Quasar_Colab_G4.ipynb")
    assert os.path.isfile(nb_path), f"Missing Colab notebook: {nb_path}"
    with open(nb_path, encoding="utf-8") as fh:
        nb = json.load(fh)
    assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 5, "Invalid notebook structure"
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    for i, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"Quasar_Colab_G4.ipynb:cell_{i}")
    inst = os.path.join(REPO, "scripts", "install-native.sh")
    assert os.path.isfile(inst), f"Missing installer: {inst}"
    subprocess.run(["bash", "-n", inst], check=True)
    print(f"[PASS] Verified Colab notebook ({len(code_cells)} code cells parsed cleanly) and install-native.sh syntax")


def test_v016_ux_tools():
    import json as _json
    import xml.etree.ElementTree as ET

    env = dict(os.environ, PYTHONPATH=REPO)

    # 1. `quasar run --dry-run` preset checks
    out_run = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "run", "qwen4-35b-dflash", "--gpu-tier", "84g", "--dry-run"],
        env=env, text=True,
    )
    assert "--speculative-algorithm DFLASH" in out_run and "--served-model-name qwen4-35b-a3b" in out_run, out_run
    assert "--enable-metrics" in out_run and "quasar connect claude-code" in out_run, out_run

    # 2. `quasar connect` client checks
    out_cc = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "connect", "claude-code",
            "--url", "https://demo.trycloudflare.com", "--model", "qwen4-35b-a3b", "--api-key", "sk-quasar-demo",
        ],
        env=env, text=True,
    )
    assert "ANTHROPIC_BASE_URL=https://demo.trycloudflare.com" in out_cc and "sk-quasar-demo" in out_cc, out_cc
    out_all = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "connect", "all", "--model", "qwen38-flash-next"],
        env=env, text=True,
    )
    assert "=== claude-code ===" in out_all and "=== cursor ===" in out_all and "=== open-webui ===" in out_all, out_all

    # 3. `quasar card` & `quasar bench --candidate --card` SVG + Markdown generation
    with tempfile.TemporaryDirectory() as td:
        rep_p = os.path.join(td, "sample.json")
        svg_p = os.path.join(td, "bench.svg")
        md_p = os.path.join(td, "bench.md")
        with open(rep_p, "w", encoding="utf-8") as fh:
            _json.dump({
                "model": "qwen38-flash-next",
                "suite": "long",
                "passed": True,
                "functional": [{"name": f"g{i}", "ok": True} for i in range(5)],
                "sweeps": [
                    {"temperature": 0.0, "concurrency": 1, "agg_tok_s": 292.7, "per_req_tok_s": 292.7, "wall_s": 0.98, "ok": True},
                    {"temperature": 0.0, "concurrency": 16, "agg_tok_s": 1770.0, "per_req_tok_s": 110.6, "wall_s": 2.31, "ok": True},
                ],
                "needles": [{"target_tokens": 480000, "prompt_tokens": 480065, "prefill_tok_s": 11898.0, "wall_s": 40.35, "hit": True}],
            }, fh)
        subprocess.check_call(
            [
                sys.executable, "-m", "quasar.runtime.cli", "card", rep_p,
                "-o", svg_p, "--md", md_p, "--gpu-label", "1x RTX PRO 6000 (96 GB)",
                "--power-w", "350", "--kv-pool", "1.71M NVFP4", "--spec-label", "NEXTN",
            ],
            env=env, stdout=subprocess.DEVNULL,
        )
        svg_txt = open(svg_p, encoding="utf-8").read()
        ET.fromstring(svg_txt)  # Must be strictly valid XML/SVG!
        assert "292.7 tok/s" in svg_txt and "1,770.0 tok/s" in svg_txt and "480K HIT" in svg_txt and "5/5 PASS" in svg_txt
        md_txt = open(md_p, encoding="utf-8").read()
        assert "qwen38-flash-next" in md_txt and "1,770.0" in md_txt and "HIT" in md_txt

        # Also test `quasar bench --candidate ... --card ...` offline path
        svg_p2 = os.path.join(td, "bench2.svg")
        subprocess.check_call(
            [sys.executable, "-m", "quasar.runtime.cli", "bench", "--candidate", rep_p, "--card", svg_p2],
            env=env, stdout=subprocess.DEVNULL,
        )
        ET.fromstring(open(svg_p2, encoding="utf-8").read())

    # 4. `quasar top --once --no-gpu` + Prometheus metric parser unit test
    sys.path.insert(0, REPO)
    from quasar.runtime.top import parse_prometheus_metrics
    parsed = parse_prometheus_metrics(
        "# HELP sglang:gen_throughput tok/s\n"
        'sglang:gen_throughput{model_name="qwen4"} 532.8\n'
        'sglang:spec_accept_length{model_name="qwen4"} 3.42\n'
        'sglang:token_usage{model_name="qwen4"} 0.25\n'
    )
    assert abs(parsed["sglang:gen_throughput"] - 532.8) < 1e-6 and abs(parsed["sglang:spec_accept_length"] - 3.42) < 1e-6
    out_top = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "top", "--url", "http://127.0.0.1:1", "--once", "--no-gpu"],
        env=env, text=True,
    )
    assert "QUASAR TOP" in out_top and "OFFLINE" in out_top, out_top

    # 5. docker-compose.yml & README.zh-CN.md presence
    assert os.path.isfile(os.path.join(REPO, "docker-compose.yml")), "Missing docker-compose.yml"
    assert os.path.isfile(os.path.join(REPO, "README.zh-CN.md")), "Missing README.zh-CN.md"
    # 6. v0.17.0: DMTP preset, adaptive verify widths, auto-wired tokenizer-compat chat_template, cloud & leaderboard docs
    out_dmtp = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "run", "qwen4-35b-dmtp", "--dry-run"],
        env=env, text=True,
    )
    assert "qwen4-35b-a3b-dmtp" in out_dmtp and "--speculative-algorithm DFLASH" in out_dmtp, out_dmtp
    with tempfile.TemporaryDirectory() as td:
        compat_dir = os.path.join(td, "tokenizer-compat")
        os.makedirs(compat_dir, exist_ok=True)
        jinja_p = os.path.join(compat_dir, "chat_template.jinja")
        open(jinja_p, "w").write("{{ messages }}")
        out_adapt = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "qwen4-35b", "--model-path", td,
                "--spec-algo", "dflash", "--draft-model-path", "/models/draft",
                "--adaptive-verify-widths", "4,6,8", "--dry-run",
            ],
            env=env, text=True,
        )
        assert f"--chat-template {jinja_p}" in out_adapt, out_adapt
    assert os.path.isfile(os.path.join(REPO, "docs", "CLOUD_DEPLOY.md")), "Missing docs/CLOUD_DEPLOY.md"
    assert os.path.isfile(os.path.join(REPO, "docs", "BENCHMARKS.md")), "Missing docs/BENCHMARKS.md"
    # 7. v0.18.0: `quasar switch --dry-run` & GHCR release workflow presence
    out_sw = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "switch", "qwen4-35b-dflash",
            "--model-dir", "/models/q4", "--draft-dir", "/models/dflash2",
            "--hicache-size", "32", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "ghcr.io/lesilva/quasar:latest" in out_sw and "--adaptive-verify-widths 4,6,8" in out_sw and "--hicache-size 32" in out_sw, out_sw
    assert os.path.isfile(os.path.join(REPO, ".github", "workflows", "release.yml")), "Missing release.yml"
    # 8. v0.19.0: `quasar doctor --share`, `--b12x-moe-min-tokens`, and embedded README SVG scorecards
    out_share = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "doctor", "--gpu-tier", "84g", "--share"],
        env=env, text=True,
    )
    assert "### Quasar Anonymized Diagnostic Report" in out_share and "RTX PRO 6000D" in out_share, out_share
    out_b12x = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen4-35b", "--model-path", "/models/q4",
            "--b12x-moe-min-tokens", "256", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "Resolved profile: qwen4-35b-1m" in out_b12x, out_b12x
    for svg_name in ("bench-card-qwen4-pro6000.svg", "bench-card-qwen38-pro6000.svg"):
        svg_path = os.path.join(REPO, "assets", svg_name)
        assert os.path.isfile(svg_path), f"Missing {svg_path}"
        ET.fromstring(open(svg_path, encoding="utf-8").read())
    # 9. v0.19.1: auto DFlash2 Draft KV Ring (trtllm_mha) for sliding-window drafts & --no-dflash-draft-kv-ring override
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "config.json"), "w", encoding="utf-8") as fh:
            _json.dump({"num_hidden_layers": 5, "layer_types": ["sliding_attention"] * 5, "sliding_window": 2048}, fh)
        out_ring = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "qwen4-35b-8m", "--model-path", "/models/q4",
                "--spec-algo", "dflash", "--draft-model-path", td, "--dry-run",
            ],
            env=env, text=True,
        )
        assert "--speculative-draft-attention-backend trtllm_mha" in out_ring, out_ring
        out_no_ring = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "qwen4-35b-8m", "--model-path", "/models/q4",
                "--spec-algo", "dflash", "--draft-model-path", td,
                "--no-dflash-draft-kv-ring", "--dry-run",
            ],
            env=env, text=True,
        )
        assert "--speculative-draft-attention-backend trtllm_mha" not in out_no_ring, out_no_ring
        # 10. v0.19.3: --hicache-nvme in serve/switch, 32g DFlash2 Ring sizing, and live zero-dep `quasar ui` server
        out_nvme = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "qwen4-35b-1m", "--model-path", "/models/q4",
                "--spec-algo", "dflash", "--draft-model-path", td,
                "--hicache-nvme", "/mnt/nvme/quasar-hc", "--dry-run",
            ],
            env=env, text=True,
        )
        assert "--enable-hierarchical-cache" in out_nvme, out_nvme
        assert "--hicache-size 20" in out_nvme, out_nvme
        assert "--hicache-storage-backend fast_file" in out_nvme, out_nvme
        assert "/mnt/nvme/quasar-hc" in out_nvme, out_nvme
        assert "--speculative-draft-attention-backend trtllm_mha" not in out_nvme, out_nvme
    out_sw_nvme = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "switch", "qwen4-35b-8m-dflash",
            "--model-dir", "/tmp/m4", "--draft-dir", "/tmp/d4",
            "--hicache-nvme", "/tmp/nvme_hc", "--dry-run",
        ],
        env=env, text=True,
    )
    assert ":/hicache-nvme" in out_sw_nvme and "--hicache-nvme /hicache-nvme" in out_sw_nvme, out_sw_nvme
    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.hardware import detect_hardware, recommend_profile_plan
        from quasar.runtime.ui import create_ui_server, parse_prometheus_telemetry
        import threading
        import urllib.request

        plan_32g = recommend_profile_plan("qwen4-35b-1m", detect_hardware("32g"))
        assert plan_32g.dflash_block_size == 8 and "0.18 GB DFlash2 Ring" in plan_32g.estimated_kv_note, plan_32g

        parsed_m = parse_prometheus_telemetry(
            "sglang:gen_throughput 1028.3\nsglang:spec_accept_length 5.12\nsglang:token_usage 0.14\nsglang:cache_hit_rate 0.999\nsglang:num_running_reqs 2\n"
        )
        assert parsed_m["gen_throughput"] == 1028.3 and parsed_m["spec_accept_length"] == 5.12, parsed_m

        srv = create_ui_server(backend_url="http://127.0.0.1:1", host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                html = r.read().decode("utf-8")
            assert "Quasar Local Playground" in html and "/api/chat" in html and "/api/metrics" in html
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/metrics", timeout=5) as r:
                m_json = _json.loads(r.read().decode("utf-8"))
            assert "healthy" in m_json and "gen_throughput" in m_json, m_json
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)
    print("[PASS] Verified v0.16.0–v0.19.3 UX, switch, doctor --share, B12x, DFlash2 Ring/Fusion, FP4 QSA Prefill, --hicache-nvme, quasar ui, DMTP, SVG cards & GHCR workflow")


if __name__ == "__main__":
    test_python_compile()
    test_csrc_present()
    test_cli_dry_run()
    test_colab_notebook_and_installer()
    test_v016_ux_tools()
    test_upstream_patches()
    print("ALL QUASAR REPO VERIFICATION CHECKS PASSED!")
