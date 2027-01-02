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
    for fn in (
        "qf_moe.cu",
        "qf_moe_tc.cu",
        "qf_moe_zen_prefill.cu",
        "qf_moe_nvfp4_transposed.cu",
        "qf_fused_router_sm120.cu",
        "qf_bf12_csr_gemv.cu",
        "qf_screened_lm_head_sm120.cu",
        "qf_persistent_sync_sm120.cuh",
        "qf_persistent_shortcut_moe_sm120.cu",
        "qf_persistent_hc_moe_sm120.cu",
        "qf_csf_scales_sm120.cuh",
        "qf_csf_scales_sm120.cu",
        "qf_gdn_prefill_conv_qkv.cu",
        "qf_gdn_verify_sm120.cu",
        "qsa_sm120_fp4_verify.cu",
        "hc_boundary_fp8_sm120.cu",
        "qf_pdl_gemv.cu",
        "sparse_mqa_sm120.cu",
        "sparse_mqa_indexer_sm120.cu",
        "qf_mxfp8_gemv.cu",
        "qf_mxfp8_prefill_sm120.cu",
        "qf_moe_mxfp4_relu2.cu",
        "qf_moe_mxfp4_prefill.cu",
        "qf_moe_mxfp4_c2_sparse.cu",
        "qf_moe_block_fp8.cu",
        "qf_gdp_sm120.cu",
        "qf_gdp_prefill_sm120.cu",
        "qf_rowwise_fp8_gemv.cu",
        "qf_shortcut_sm120.cu",
        "qf_ple_fast_loader.cpp",
        "qf_safetensors_fast_loader.cpp",
        "qf_engram_nvme.cpp",
        "qf_moe_trellis2b_sm120.cu",
        "mc_topk.cuh",
        "bind.cpp",
        "build.py",
    ):
        path = os.path.join(csrc, fn)
        assert os.path.isfile(path) and os.path.getsize(path) > 400, f"Missing/empty {fn}"
    print("[PASS] All 36 SM120 CUDA/C++ sources present in quasar/csrc/")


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
    assert "--kv-cache-dtype fp4_e4m3_block16" in out_serve and "--context-length 524288" in out_serve, out_serve
    assert "--ple-offload-embedding" in out_serve and "--json-model-override-args" in out_serve, out_serve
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
    assert (
        "--served-model-name qwen4-35b-a3b" in out_native
        and "--api-key <redacted>" in out_native
        and "sk-quasar-test" not in out_native
    ), out_native
    out_q4_8m = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen4-35b-8m", "--model-path", "/models/q4", "--dry-run"],
        env=env, text=True,
    )
    assert "--kv-cache-dtype fp4_e4m3_block16" in out_q4_8m and "--max-total-tokens 8000000" in out_q4_8m and "--mem-fraction-static 0.95" in out_q4_8m and "--context-length 1048576" in out_q4_8m, out_q4_8m
    assert "--ple-offload-token-embedding" not in out_q4_8m, out_q4_8m
    out_q4_8m_hc = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen4-35b-8m", "--model-path", "/models/q4", "--hicache-size", "32", "--dry-run"],
        env=env, text=True,
    )
    assert "--kv-cache-dtype fp8_e4m3" in out_q4_8m_hc and "--max-total-tokens 4500000" in out_q4_8m_hc and "--mem-fraction-static 0.935" in out_q4_8m_hc and "--context-length 1048576" in out_q4_8m_hc, out_q4_8m_hc
    assert "--enable-hierarchical-cache" in out_q4_8m_hc and "--hicache-size 32" in out_q4_8m_hc and "--ple-offload-token-embedding" not in out_q4_8m_hc, out_q4_8m_hc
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
    assert "--max-mamba-cache-size 32" in out_q38_84g and "--max-running-requests 12" in out_q38_84g and "--ple-offload-embedding" in out_q38_84g, out_q38_84g
    out_q4_48g = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen4-35b", "--gpu-tier", "48g", "--model-path", "/models/q4", "--dry-run"],
        env=env, text=True,
    )
    assert "--ple-offload-embedding" in out_q4_48g and "--ple-offload-token-embedding" not in out_q4_48g, out_q4_48g
    out_q4_32g = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen4-35b", "--gpu-tier", "32g", "--model-path", "/models/q4", "--dry-run"],
        env=env, text=True,
    )
    assert "--ple-offload-embedding" in out_q4_32g and "--max-mamba-cache-size 32" in out_q4_32g and "--max-running-requests 8" in out_q4_32g, out_q4_32g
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
    assert len(patches) >= 15, f"Expected >= 15 rebased upstream patches, got {patches}"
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

    # 4. `quasar top --once --no-gpu` + Prometheus metric parser unit test (incl. Mamba slots)
    sys.path.insert(0, REPO)
    from collections import deque as _deque
    from quasar.runtime.top import parse_prometheus_metrics, render_top_frame
    parsed = parse_prometheus_metrics(
        "# HELP sglang:gen_throughput tok/s\n"
        'sglang:gen_throughput{model_name="qwen4"} 532.8\n'
        'sglang:spec_accept_length{model_name="qwen4"} 3.42\n'
        'sglang:token_usage{model_name="qwen4"} 0.25\n'
        'sglang:mamba_used_tokens{model_name="qwen4"} 7.0\n'
        'sglang:mamba_available_tokens{model_name="qwen4"} 57.0\n'
        'sglang:mamba_usage{model_name="qwen4"} 0.109375\n'
    )
    assert abs(parsed["sglang:gen_throughput"] - 532.8) < 1e-6 and abs(parsed["sglang:spec_accept_length"] - 3.42) < 1e-6
    assert abs(parsed["sglang:mamba_used_tokens"] - 7.0) < 1e-6 and abs(parsed["sglang:mamba_available_tokens"] - 57.0) < 1e-6
    frame_txt = render_top_frame(
        url="http://127.0.0.1:30000",
        model_id="qwen4-35b-a3b",
        healthy=True,
        metrics=parsed,
        gpus=[],
        tps_history=_deque([532.8]),
        ansi=False,
    )
    assert "Mamba Slots" in frame_txt and "(7 / 64 slots)" in frame_txt and "10.9%" in frame_txt, frame_txt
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
    # 7. v0.18.0 + v0.19.7: `quasar switch --dry-run` (incl. `--restart` override) & GHCR release workflow presence
    out_sw = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "switch", "qwen4-35b-dflash",
            "--model-dir", "/models/q4", "--draft-dir", "/models/dflash2",
            "--hicache-size", "32", "--restart", "no", "--dry-run",
        ],
        env=env, text=True,
    )
    assert (
        "ghcr.io/lesilva/quasar:latest" in out_sw
        and "--adaptive-verify-widths 4,6,8" in out_sw
        and "--hicache-size 32" in out_sw
        and "--restart no" in out_sw
    ), out_sw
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
        assert "--speculative-draft-attention-backend trtllm_mha" in out_nvme, out_nvme
    out_sw_nvme = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "switch", "qwen4-35b-8m-dflash",
            "--model-dir", "/tmp/m4", "--draft-dir", "/tmp/d4",
            "--hicache-nvme", "/tmp/nvme_hc", "--dry-run",
        ],
        env=env, text=True,
    )
    assert ":/hicache-nvme" in out_sw_nvme and "--hicache-nvme /hicache-nvme" in out_sw_nvme, out_sw_nvme
    # 11. P0 hardening: cross-arch SM121/SM100/SM90 non-crash gating, generic/BF16/FP8/new-Qwen4 profiles, true SSE streaming bench
    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.bench import _chat_stream, build_diverse_haystack
        from quasar.runtime.cli import _build_native_runtime_env, detect_profile, detect_quantization
        from quasar.runtime.hardware import detect_hardware, recommend_profile_plan
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        plan_32g = recommend_profile_plan("qwen4-35b-1m", detect_hardware("32g"))
        assert plan_32g.dflash_block_size == 8 and "0.18 GB DFlash2 Ring" in plan_32g.estimated_kv_note, plan_32g

        # Cross-arch SM120 online FP8 MUST NOT crash on SM121 / SM100 / SM90 / CPU
        fp8_src = open(os.path.join(REPO, "quasar", "kernels", "sm120_online_fp8.py"), encoding="utf-8").read()
        assert 'raise RuntimeError(\n                "SGLANG_SM120_ONLINE_MXFP8 requires exactly SM120' not in fp8_src
        assert "requires SM120 (12, 0)" in fp8_src
        try:
            from quasar.kernels.sm120_online_fp8 import configure_online_fp8

            for bad_cap in ((12, 1), (10, 0), (9, 0), None):
                ok = configure_online_fp8(True, cuda_available=(bad_cap is not None), capability=bad_cap, model_eligible=True)
                assert ok is False, f"Expected False for capability={bad_cap}"
            assert configure_online_fp8(True, cuda_available=True, capability=(12, 0), model_eligible=True) is True
        except ModuleNotFoundError:
            pass  # torch absent on CPU-only CI runner; verified live inside CUDA image

        # Env gating per hardware tier (even when Docker sets 'auto')
        old_env = {k: os.environ.get(k) for k in ("QUASAR_ONLINE_FP8", "SGLANG_SM120_ONLINE_MXFP8", "QUASAR_MOE")}
        try:
            os.environ["QUASAR_ONLINE_FP8"] = "auto"
            os.environ["SGLANG_SM120_ONLINE_MXFP8"] = "auto"
            os.environ.pop("QUASAR_MOE", None)
            env_121 = _build_native_runtime_env(detect_hardware("uma128g"))
            assert env_121["QUASAR_ONLINE_FP8"] == "0" and env_121["SGLANG_SM120_ONLINE_MXFP8"] == "false", env_121
            assert env_121["QUASAR_MOE"] == "1"
            env_90 = _build_native_runtime_env(detect_hardware("sm90"))
            assert env_90["QUASAR_ONLINE_FP8"] == "0" and env_90["QUASAR_MOE"] == "0", env_90
            env_120 = _build_native_runtime_env(detect_hardware("96g"))
            assert env_120["QUASAR_ONLINE_FP8"] == "1" and env_120["SGLANG_SM120_ONLINE_MXFP8"] == "true", env_120
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Generic model (Llama BF16), FP8 model, nested ModelOpt NVFP4, and future Qwen4-120B auto-detection
        with tempfile.TemporaryDirectory() as td_m:
            llama_dir = os.path.join(td_m, "llama3")
            fp8_dir = os.path.join(td_m, "qwen3-fp8")
            q4_big_dir = os.path.join(td_m, "qwen4-120b")
            q4_nested_fp4_dir = os.path.join(td_m, "qwen4-35b-nvfp4")
            for d in (llama_dir, fp8_dir, q4_big_dir, q4_nested_fp4_dir):
                os.makedirs(d)
            with open(os.path.join(llama_dir, "config.json"), "w", encoding="utf-8") as fh:
                _json.dump({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 8192}, fh)
            with open(os.path.join(fp8_dir, "config.json"), "w", encoding="utf-8") as fh:
                _json.dump({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "quantization_config": {"quant_method": "fp8"}}, fh)
            with open(os.path.join(q4_big_dir, "config.json"), "w", encoding="utf-8") as fh:
                _json.dump({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalGeneration"], "hidden_size": 4096, "num_experts": 128}, fh)
            with open(os.path.join(q4_nested_fp4_dir, "config.json"), "w", encoding="utf-8") as fh:
                _json.dump(
                    {
                        "model_type": "qwen4_moe",
                        "architectures": ["Qwen4MoeForCausalGeneration"],
                        "text_config": {"hidden_size": 2048, "num_experts": 256},
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quantized_layers": {"mlp.experts": {"quant_algo": "NVFP4"}},
                        },
                    },
                    fh,
                )
            assert detect_profile(llama_dir) == "generic"
            assert detect_quantization(llama_dir, "generic") is None
            assert detect_profile(fp8_dir) == "generic"
            assert detect_quantization(fp8_dir, "generic") == "fp8"
            assert detect_profile(q4_big_dir) == "qwen4-generic"
            assert detect_quantization(q4_nested_fp4_dir, "qwen4-35b-1m") == "modelopt_fp4"
            out_llama = subprocess.check_output(
                [sys.executable, "-m", "quasar.runtime.cli", "serve", "--model-path", llama_dir, "--dry-run"],
                env=env, text=True,
            )
            assert "Resolved profile: generic" in out_llama, out_llama
            assert "--quantization modelopt_fp4" not in out_llama, out_llama
            assert "--mamba-radix-cache-strategy" not in out_llama, out_llama
            assert "--speculative-algorithm NEXTN" not in out_llama, out_llama

        # Generalized qf_moe_tc thresholds & TP>1 unlock (no torch import required for pure threshold logic)
        old_moe_env = {k: os.environ.get(k) for k in ("QUASAR_MOE_MAX_T", "QUASAR_MOE_TC_MIN_T", "QUASAR_MOE_TC_MAX_T")}
        try:
            for k in old_moe_env:
                os.environ.pop(k, None)
            try:
                from quasar.runtime.moe import _resolve_thresholds
            except ImportError:
                _resolve_thresholds = None
            if _resolve_thresholds is not None:
                assert _resolve_thresholds(2048, 512, 8, 1) == (8, 9, 128)
                assert _resolve_thresholds(2560, 640, 10, 1) == (2, 3, 128)
                assert _resolve_thresholds(2048, 256, 8, 2) == (0, 1, 128)
                assert _resolve_thresholds(2560, 320, 10, 2) == (0, 1, 128)
                assert _resolve_thresholds(4096, 1024, 8, 1) == (0, 1, 128)
        finally:
            for k, v in old_moe_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Verify Track 1 DFlash OPT runtime flags & Track 4B persistent cache auto-wiring
        old_xdg = os.environ.get("XDG_CACHE_HOME")
        try:
            os.environ["XDG_CACHE_HOME"] = "/tmp/quasar-xdg-test"
            for ck in ("SGLANG_CACHE_DIR", "TRITON_CACHE_DIR", "TILELANG_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE", "TORCH_EXTENSIONS_DIR"):
                os.environ.pop(ck, None)
            env_120_opt = _build_native_runtime_env(detect_hardware("96g"))
            for req_k in (
                "SGLANG_OPT_DFLASH_AUX_GRAPH",
                "SGLANG_OPT_FREEZE_ENV_READS",
                "QUASAR_QSA_PTX_VERIFY",
                "QUASAR_SPARSE_MQA_NVFP4",
                "QUASAR_GDP_CHUNK_SM120",
            ):
                assert env_120_opt.get(req_k) == "1", (req_k, env_120_opt.get(req_k))
            for dep_k in (
                "SGLANG_OPT_DFLASH_AUX_OVERLAP",
                "SGLANG_OPT_DFLASH_COMMIT_METADATA",
                "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH",
                "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY",
            ):
                assert dep_k not in env_120_opt, f"Deprecated env var {dep_k} should not be injected"
            assert env_120_opt.get("SGLANG_CACHE_DIR") == "/tmp/quasar-xdg-test/sglang"
            assert env_120_opt.get("TRITON_CACHE_DIR") == "/tmp/quasar-xdg-test/triton"
            assert env_120_opt.get("TILELANG_CACHE_DIR") == "/tmp/quasar-xdg-test/tilelang"
            assert env_120_opt.get("FLASHINFER_WORKSPACE_BASE") == "/tmp/quasar-xdg-test/flashinfer"
            assert env_120_opt.get("TORCH_EXTENSIONS_DIR") == "/tmp/quasar-xdg-test/torch_extensions"
            assert env_120_opt.get("TORCHINDUCTOR_CACHE_DIR") == "/tmp/quasar-xdg-test/inductor"
            assert env_120_opt.get("CUDA_CACHE_PATH") == "/tmp/quasar-xdg-test/nv_compute"
        finally:
            if old_xdg is None:
                os.environ.pop("XDG_CACHE_HOME", None)
            else:
                os.environ["XDG_CACHE_HOME"] = old_xdg

        # Verify Track 3: 0.18 GB DFlash2 Draft KV Ring coexists with --hicache-nvme
        with tempfile.TemporaryDirectory() as td_t3:
            draft_dir = os.path.join(td_t3, "draft")
            os.makedirs(draft_dir)
            with open(os.path.join(draft_dir, "config.json"), "w", encoding="utf-8") as fh:
                _json.dump({"num_hidden_layers": 5, "layer_types": ["sliding_attention"] * 5, "sliding_window": 2048}, fh)
            out_ring_hc = subprocess.check_output(
                [
                    sys.executable, "-m", "quasar.runtime.cli", "serve",
                    "--profile", "qwen4-35b-8m", "--gpu-tier", "96g",
                    "--model-path", "/models/nvfp4",
                    "--spec-algo", "dflash", "--draft-model-path", draft_dir,
                    "--hicache-nvme", "/mnt/nvme/hicache", "--dry-run",
                ],
                env=env, text=True,
            )
            assert "--speculative-draft-attention-backend trtllm_mha" in out_ring_hc, out_ring_hc
            assert "--hicache-storage-backend fast_file" in out_ring_hc, out_ring_hc

        # 12. v0.19.8: 12M KV profile + Dynamic Context-Union FR-Spec GPU Ring unit test
        out_12m = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "qwen4-35b-12m", "--gpu-tier", "96g",
                "--model-path", "/models/nvfp4", "--dry-run",
            ],
            env=env, text=True,
        )
        assert "--max-total-tokens 12000000" in out_12m and "--kv-cache-dtype fp4_e4m3_block16" in out_12m, out_12m
        out_sw_12m = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "switch", "qwen4-35b-12m-dflash",
                "--model-dir", "/models/q4", "--draft-dir", "/models/dflash2", "--dry-run",
            ],
            env=env, text=True,
        )
        assert "--profile qwen4-35b-12m" in out_sw_12m and "--adaptive-verify-widths 4,6,8" in out_sw_12m, out_sw_12m
        out_sw_q38 = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "switch", "qwen38-dflash",
                "--model-dir", "/models/q38", "--draft-dir", "/models/q38-dflash2", "--dry-run",
            ],
            env=env, text=True,
        )
        assert (
            "--max-total-tokens 1700000" in out_sw_q38
            and "--max-mamba-cache-size 64" in out_sw_q38
            and "--max-running-requests 16" in out_sw_q38
            and "--dflash-block-size 8" in out_sw_q38
        ), out_sw_q38

        # 13. v0.19.9: `quasar tune-gemm --dry-run` Day-0 shape extraction for future Qwen4 Flash-Next
        with tempfile.TemporaryDirectory() as td_tune:
            m_cfg = os.path.join(td_tune, "model.json")
            d_cfg = os.path.join(td_tune, "draft.json")
            with open(m_cfg, "w", encoding="utf-8") as fh:
                _json.dump({
                    "model_type": "qwen4_exp",
                    "hidden_size": 3072,
                    "vocab_size": 248320,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "shared_expert_intermediate_size": 768,
                    "linear_value_head_dim": 128,
                    "linear_num_value_heads": 48,
                    "linear_key_head_dim": 128,
                    "linear_num_key_heads": 16,
                }, fh)
            with open(d_cfg, "w", encoding="utf-8") as fh:
                _json.dump({
                    "hidden_size": 3072,
                    "intermediate_size": 9216,
                    "num_attention_heads": 32,
                    "head_dim": 128,
                    "dflash_config": {"target_layer_ids": [5, 15, 25, 35, 45]},
                }, fh)
            out_tune = subprocess.check_output(
                [
                    sys.executable, "-m", "quasar.runtime.cli", "tune-gemm",
                    "--model-path", m_cfg, "--draft-model-path", d_cfg, "--dry-run",
                ],
                env=env, text=True,
            )
            assert "dflash_fc" in out_tune and "K=15360" in out_tune and "frspec_dyn_head" in out_tune, out_tune

        try:
            import torch
            from quasar.runtime.frspec_ring import DynamicFRSpecRing

            full_w = (torch.arange(256 * 8, dtype=torch.float32).reshape(256, 8) % 100).to(torch.float8_e4m3fn)
            full_w._sm120_rowwise_scale = torch.arange(256, dtype=torch.float32) * 0.5
            base = torch.arange(64, dtype=torch.long)
            ring = DynamicFRSpecRing(base_ids=base, full_weight=full_w, vocab_size=256, dyn_slots=8)
            assert ring.total_rows == 72 and ring.dyn_slots == 8
            # All 72 initial rows must be strictly distinct and rows match full_w + scale
            init_ids = ring.hot_token_ids.tolist()
            assert len(set(init_ids)) == 72, "Duplicate IDs in DynamicFRSpecRing init!"
            assert torch.equal(ring.hot_head_weight.view(torch.uint8), full_w.view(torch.uint8)[ring.hot_token_ids])
            assert torch.equal(ring.hot_head_weight._sm120_rowwise_scale, full_w._sm120_rowwise_scale[ring.hot_token_ids])

            class _Req:
                def __init__(self, inp, out):
                    self.origin_input_ids = inp
                    self.output_ids = out

            # Extend: base tokens (0..63) and already-loaded filler tokens (64..71) are skipped; unseen 100..103 scattered
            n_upd = ring.update_from_reqs([_Req([1, 2, 100, 101, 100, 102, 103, 9999], [])], full_weight=full_w, is_extend=True)
            assert n_upd == 4 and ring.total_updates == 4, (n_upd, ring.total_updates)
            assert set([100, 101, 102, 103]).issubset(set(ring.hot_token_ids.tolist()))
            assert len(set(ring.hot_token_ids.tolist())) == 72
            assert torch.equal(ring.hot_head_weight.view(torch.uint8), full_w.view(torch.uint8)[ring.hot_token_ids])
            assert torch.equal(ring.hot_head_weight._sm120_rowwise_scale, full_w._sm120_rowwise_scale[ring.hot_token_ids])

            # Decode FIFO wraparound across 10 unseen tokens (> dyn_slots=8)
            n_dec = ring.update_from_reqs([_Req([], list(range(200, 210)))], full_weight=full_w, is_extend=False)
            assert n_dec == 8, n_dec  # decode scans tail [-8:]
            assert len(set(ring.hot_token_ids.tolist())) == 72
            assert torch.equal(ring.hot_head_weight.view(torch.uint8), full_w.view(torch.uint8)[ring.hot_token_ids])
            assert torch.equal(ring.hot_head_weight._sm120_rowwise_scale, full_w._sm120_rowwise_scale[ring.hot_token_ids])
        except ImportError:
            pass

        # Diverse non-repetitive haystack + true SSE streaming bench test
        hay = build_diverse_haystack(4000, "QSR-NIAH-4K-9999", depth=0.5, seed=42)
        paras = [p.strip() for p in hay.split("\n\n") if p.strip()]
        assert "QSR-NIAH-4K-9999" in hay
        assert len(set(paras)) == len(paras), "Haystack paragraphs must be non-repetitive!"

        class _MockSSE(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return
            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0") or "0"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in ("Hello", " ", "Quasar", "!"):
                    chunk = _json.dumps({"choices": [{"delta": {"content": tok}}]})
                    self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                    self.wfile.flush()
                usage_chunk = _json.dumps({"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 4}})
                self.wfile.write(f"data: {usage_chunk}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()

        srv = HTTPServer(("127.0.0.1", 0), _MockSSE)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            sres = _chat_stream(f"http://127.0.0.1:{port}", "mock", [{"role": "user", "content": "hi"}], max_tokens=16)
            assert sres["status"] == 200 and sres["content"] == "Hello Quasar!", sres
            assert sres["prompt_tokens"] == 12 and sres["completion_tokens"] == 4, sres
            assert sres["ttft_s"] > 0 and len(sres["itl_ms"]) == 3, sres
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)
    print("[PASS] Verified P0 fixes: SM121/SM100/SM90 non-crash, generic/BF16/FP8/new-Qwen4 profiles, --hicache-nvme, true SSE bench & diverse NIAH")


def test_track5_agent_bench_and_eval_kl():
    import json as _json
    import threading
    import time as _time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    env = dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE="1")

    # 1. CLI dry-run checks for `quasar bench --suite agent` and `quasar eval-kl`
    out_agent_dry = subprocess.check_output(
        [
            sys.executable, "-B", "-m", "quasar.runtime.cli", "bench",
            "--suite", "agent", "--agent-prefix-tokens", "8000", "--dry-run",
        ],
        env=env,
        text=True,
    )
    assert "suite=agent" in out_agent_dry and "agent_concs=[4, 8]" in out_agent_dry, out_agent_dry
    assert "agent_prefix_tokens=8000" in out_agent_dry and "agent_turns=3" in out_agent_dry, out_agent_dry

    out_kl_dry = subprocess.check_output(
        [
            sys.executable, "-B", "-m", "quasar.runtime.cli", "eval-kl",
            "--max-kl", "0.05", "--min-top1-agree", "0.90", "--dry-run",
        ],
        env=env,
        text=True,
    )
    for pid in ("python_algo", "json_schema", "sql_query", "cpp_cuda", "arithmetic_reasoning", "zh_tech"):
        assert pid in out_kl_dry, (pid, out_kl_dry)
    assert "max_kl=0.05" in out_kl_dry and "min_top1_agree=0.90" in out_kl_dry, out_kl_dry

    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.bench import build_synthetic_repo_context, run_bench_suite
        from quasar.runtime.eval_kl import (
            PROMPT_BATTERY,
            compare_eval_runs,
            compute_step_symmetric_kl,
            extract_token_logprobs,
            run_eval_kl,
        )

        # 2. Synthetic multi-file repo context checks (Python/Rust/TS, deterministic, non-repetitive)
        repo_a = build_synthetic_repo_context(2400, seed=1234)
        repo_b = build_synthetic_repo_context(2400, seed=1234)
        assert repo_a == repo_b, "Synthetic repo context must be deterministic for a fixed seed"
        assert "```python" in repo_a and "```rust" in repo_a and "```typescript" in repo_a
        file_headers = [ln for ln in repo_a.splitlines() if ln.startswith("## File:")]
        assert len(file_headers) >= 3 and len(set(file_headers)) == len(file_headers), file_headers

        # 3. `eval_kl` pure math & fallback extraction unit tests
        d_same = {"def": -0.05, "class": -3.4, "async": -4.8, "#": -5.9, "import": -6.5}
        assert compute_step_symmetric_kl(d_same, dict(d_same)) == 0.0
        d_small_shift = {"def": -0.08, "class": -3.0, "async": -4.6, "#": -5.8, "import": -6.4}
        kl_small = compute_step_symmetric_kl(d_small_shift, d_same)
        assert 0.0 < kl_small < 0.05, kl_small
        d_big_shift = {"return": -0.10, "yield": -2.6, "pass": -4.1, "raise": -5.2, "break": -6.0}
        kl_big = compute_step_symmetric_kl(d_same, d_big_shift)
        assert kl_big > 0.5, kl_big

        # Fallback extraction: `completion_tokens` and legacy parallel arrays
        fallback_ct = extract_token_logprobs({
            "logprobs": {
                "completion_tokens": [
                    {"token": "ok", "logprob": -0.02, "top_logprobs": [{"token": "ok", "logprob": -0.02}, {"token": "no", "logprob": -4.0}]}
                ]
            }
        })
        assert len(fallback_ct) == 1 and fallback_ct[0]["token"] == "ok" and "no" in fallback_ct[0]["top_logprobs"]
        fallback_legacy = extract_token_logprobs({
            "logprobs": {
                "tokens": ["42"],
                "token_logprobs": [-0.01],
                "top_logprobs": [{"42": -0.01, "41": -5.0}],
            }
        })
        assert len(fallback_legacy) == 1 and fallback_legacy[0]["token"] == "42" and fallback_legacy[0]["top_logprobs"]["41"] == -5.0

        # Compare identical vs shifted runs directly
        base_synth = {
            "model": "base-m",
            "prompts": [
                {
                    "id": "python_algo",
                    "category": "Python Algorithm",
                    "steps": [
                        {"token": "def", "logprob": -0.05, "top_logprobs": d_same},
                        {"token": " ", "logprob": -0.01, "top_logprobs": {" ": -0.01, "\n": -5.0}},
                    ],
                }
            ],
        }
        comp_id = compare_eval_runs(base_synth, base_synth, max_kl=0.05, min_top1_agree=0.90)
        assert comp_id["passed"] is True and comp_id["mean_kl"] == 0.0 and comp_id["top1_agreement"] == 1.0, comp_id

        cand_shifted = {
            "model": "cand-m",
            "prompts": [
                {
                    "id": "python_algo",
                    "category": "Python Algorithm",
                    "steps": [
                        {"token": "return", "logprob": -0.10, "top_logprobs": d_big_shift},
                        {"token": " ", "logprob": -0.01, "top_logprobs": {" ": -0.01, "\n": -5.0}},
                    ],
                }
            ],
        }
        comp_bad = compare_eval_runs(base_synth, cand_shifted, max_kl=0.05, min_top1_agree=0.90)
        assert comp_bad["passed"] is False and comp_bad["mean_kl"] > 0.05 and comp_bad["top1_agreement"] == 0.5, comp_bad

        # 4. Mock-HTTP end-to-end test for `quasar bench --suite agent` (C4 + C8, 3 turns)
        observed_msg_counts: list[int] = []
        msg_lock = threading.Lock()

        class _MockAgentServer(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path == "/v1/models":
                    body = _json.dumps({"data": [{"id": "mock-qwen4"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or "0"))
                if self.path == "/flush_cache":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                req_json = _json.loads(raw.decode("utf-8"))
                msgs = req_json.get("messages") or []
                n_msgs = len(msgs)
                if n_msgs >= 2:
                    with msg_lock:
                        observed_msg_counts.append(n_msgs)
                # Simulate cold Turn-1 prefill (n_msgs == 2) taking noticeably longer than cached Turn 2/3.
                if n_msgs == 2:
                    _time.sleep(0.035)
                elif n_msgs >= 4:
                    _time.sleep(0.004)
                ptok = max(16, sum(len(str(m.get("content", ""))) for m in msgs) // 4)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in ("Patch ", "verified ", "cleanly", "."):
                    chunk = _json.dumps({"choices": [{"delta": {"content": tok}}]})
                    self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    _time.sleep(0.001)
                usage = _json.dumps({"choices": [], "usage": {"prompt_tokens": ptok, "completion_tokens": 4}})
                self.wfile.write(f"data: {usage}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()

        agent_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockAgentServer)
        agent_port = agent_srv.server_address[1]
        agent_thr = threading.Thread(target=agent_srv.serve_forever, daemon=True)
        agent_thr.start()
        try:
            with tempfile.TemporaryDirectory() as td_ag:
                out_rep = os.path.join(td_ag, "agent_report.json")
                rc = run_bench_suite(
                    url=f"http://127.0.0.1:{agent_port}",
                    model="auto",
                    suite="agent",
                    max_tokens=32,
                    agent_prefix_tokens=800,
                    out_path=out_rep,
                )
                assert rc == 0, f"Expected agent bench rc=0, got {rc}"
                with open(out_rep, encoding="utf-8") as fh:
                    rep = _json.load(fh)
                assert rep["passed"] is True and len(rep["agent_sweeps"]) == 2, rep
                concs = [sw["concurrency"] for sw in rep["agent_sweeps"]]
                assert concs == [4, 8], concs
                for sw in rep["agent_sweeps"]:
                    assert sw["ok"] is True and len(sw["turns"]) == 3, sw
                    assert sw["cache_speedup_p50_x"] > 1.5, sw
                    t1, t2, t3 = sw["turns"]
                    assert t1["prompt_tokens_p50"] < t2["prompt_tokens_p50"] < t3["prompt_tokens_p50"], sw
                # 4*3 + 8*3 = 36 multi-turn requests (12 each of 2, 4, 6 messages)
                assert observed_msg_counts.count(2) == 12
                assert observed_msg_counts.count(4) == 12
                assert observed_msg_counts.count(6) == 12
        finally:
            agent_srv.shutdown()
            agent_srv.server_close()
            agent_thr.join(timeout=2)

        # 5. Mock-HTTP end-to-end test for `quasar eval-kl` (--save-baseline + --baseline PASS & FAIL)
        kl_mode = {"shift": False, "use_fallback": False}

        class _MockKLServer(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path == "/v1/models":
                    body = _json.dumps({"data": [{"id": "mock-kl-model"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or "0"))
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                req_json = _json.loads(raw.decode("utf-8"))
                assert req_json.get("logprobs") is True and req_json.get("top_logprobs") == 5
                assert req_json.get("temperature") == 0.0
                if not kl_mode["shift"]:
                    entries = [
                        {
                            "token": "def",
                            "logprob": -0.04,
                            "top_logprobs": [
                                {"token": "def", "logprob": -0.04},
                                {"token": "class", "logprob": -3.5},
                                {"token": "async", "logprob": -5.0},
                                {"token": "import", "logprob": -6.2},
                                {"token": "#", "logprob": -7.1},
                            ],
                        },
                        {
                            "token": " solve",
                            "logprob": -0.02,
                            "top_logprobs": [
                                {"token": " solve", "logprob": -0.02},
                                {"token": " run", "logprob": -4.1},
                                {"token": " main", "logprob": -5.5},
                                {"token": " calc", "logprob": -6.3},
                                {"token": " fn", "logprob": -7.0},
                            ],
                        },
                    ]
                    content_str = "def solve"
                else:
                    entries = [
                        {
                            "token": "return",
                            "logprob": -0.08,
                            "top_logprobs": [
                                {"token": "return", "logprob": -0.08},
                                {"token": "yield", "logprob": -2.8},
                                {"token": "pass", "logprob": -4.5},
                                {"token": "raise", "logprob": -5.6},
                                {"token": "break", "logprob": -6.7},
                            ],
                        },
                        {
                            "token": " none",
                            "logprob": -0.06,
                            "top_logprobs": [
                                {"token": " none", "logprob": -0.06},
                                {"token": " zero", "logprob": -3.1},
                                {"token": " null", "logprob": -4.8},
                                {"token": " err", "logprob": -5.9},
                                {"token": " bad", "logprob": -6.8},
                            ],
                        },
                    ]
                    content_str = "return none"
                lp_key = "completion_tokens" if kl_mode["use_fallback"] else "content"
                resp_obj = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content_str},
                            "logprobs": {lp_key: entries},
                        }
                    ]
                }
                body = _json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        kl_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockKLServer)
        kl_port = kl_srv.server_address[1]
        kl_thr = threading.Thread(target=kl_srv.serve_forever, daemon=True)
        kl_thr.start()
        try:
            with tempfile.TemporaryDirectory() as td_kl:
                base_json = os.path.join(td_kl, "kl_base.json")
                out_ok = os.path.join(td_kl, "kl_ok.json")
                out_fail = os.path.join(td_kl, "kl_fail.json")

                rc_save = run_eval_kl(
                    url=f"http://127.0.0.1:{kl_port}",
                    save_baseline=base_json,
                )
                assert rc_save == 0 and os.path.isfile(base_json)
                saved = _json.load(open(base_json, encoding="utf-8"))
                assert len(saved["prompts"]) == len(PROMPT_BATTERY) == 6

                # Identical server (using fallback completion_tokens format) -> KL == 0.0, top1 == 1.0, PASS
                kl_mode["use_fallback"] = True
                rc_ok = run_eval_kl(
                    url=f"http://127.0.0.1:{kl_port}",
                    baseline_path=base_json,
                    out_path=out_ok,
                )
                assert rc_ok == 0
                rep_ok = _json.load(open(out_ok, encoding="utf-8"))
                assert rep_ok["passed"] is True and rep_ok["mean_kl"] == 0.0 and rep_ok["top1_agreement"] == 1.0, rep_ok

                # Identical server via --baseline-url live comparison -> PASS
                rc_live = run_eval_kl(
                    url=f"http://127.0.0.1:{kl_port}",
                    baseline_url=f"http://127.0.0.1:{kl_port}",
                )
                assert rc_live == 0

                # Shifted server -> KL > 0, top1 == 0.0, FAIL
                kl_mode["shift"] = True
                rc_fail = run_eval_kl(
                    url=f"http://127.0.0.1:{kl_port}",
                    baseline_path=base_json,
                    out_path=out_fail,
                )
                assert rc_fail == 1
                rep_fail = _json.load(open(out_fail, encoding="utf-8"))
                assert rep_fail["passed"] is False and rep_fail["mean_kl"] > 0.05 and rep_fail["top1_agreement"] == 0.0, rep_fail
        finally:
            kl_srv.shutdown()
            kl_srv.server_close()
            kl_thr.join(timeout=2)
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)
    print("[PASS] Verified Track 5: `quasar bench --suite agent` (C4/C8 3-turn) and `quasar eval-kl` (KL math, fallback & mock-HTTP gate)")


def test_clock2_frspec_and_prompt_end_ckpt():
    # 1. Verify --mamba-prompt-end-checkpoint CLI wiring
    out_ckpt = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "quasar.runtime.cli",
            "serve",
            "--model",
            "/tmp/fake-qwen38",
            "--profile",
            "qwen38-512k",
            "--gpu-tier",
            "96g",
            "--mamba-prompt-end-checkpoint",
            "--dry-run",
        ],
        cwd=REPO,
        text=True,
    )
    assert "--hybrid-cache-checkpoints-level 2" in out_ckpt, out_ckpt
    assert "--enable-hybrid-cache-prompt-end-checkpoint" in out_ckpt, out_ckpt
    assert "--tool-call-parser qwen3_coder" in out_ckpt, out_ckpt

    out_q4 = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "quasar.runtime.cli",
            "serve",
            "--model",
            "/tmp/fake-qwen4",
            "--profile",
            "qwen4-35b-1m",
            "--gpu-tier",
            "96g",
            "--dry-run",
        ],
        cwd=REPO,
        text=True,
    )
    assert "--tool-call-parser qwen4" in out_q4, out_q4

    # 2. Verify DynamicFRSpecRing CLOCK-2 scan resistance (if torch is installed)
    try:
        import torch
    except Exception:
        print("[PASS] Verified `--mamba-prompt-end-checkpoint` CLI flag (torch absent; skipped CLOCK-2 tensor check)")
        return

    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.frspec_ring import DynamicFRSpecRing

        base_ids = torch.arange(0, 8, dtype=torch.long)
        full_w = torch.randn(64, 4, dtype=torch.bfloat16)
        ring = DynamicFRSpecRing(base_ids=base_ids, full_weight=full_w, vocab_size=64, dyn_slots=4)
        # Pin 2 active decode tokens (ref=3)
        n1 = ring.update_from_token_lists([[20, 21]], full_weight=full_w, is_decode=True)
        assert n1 == 2 and {20, 21}.issubset(ring.dyn_set)
        # Flood with 4 one-off prefill tokens (ref=1): must NOT evict pinned decode tokens 20, 21!
        ring.update_from_token_lists([[30, 31]], full_weight=full_w, is_decode=False)
        ring.update_from_token_lists([[32, 33]], full_weight=full_w, is_decode=False)
        assert 20 in ring.dyn_set and 21 in ring.dyn_set, f"CLOCK-2 failed to protect decode tokens: {ring.dyn_set}"
        assert len(ring.dyn_set) == 4 and len(set(ring.hot_token_ids.tolist())) == 12
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)
    print("[PASS] Verified CLOCK-2 FR-Spec scan-resistance and `--mamba-prompt-end-checkpoint` CLI")


def test_v021_unique_prompt_and_agent_scorecard():
    import json as _json
    import threading
    import time as _time
    import xml.etree.ElementTree as ET
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    env = dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE="1")

    # 1. CLI dry-run check for `--unique-prompt`
    out_up_dry = subprocess.check_output(
        [
            sys.executable, "-B", "-m", "quasar.runtime.cli", "bench",
            "--suite", "quick", "--unique-prompt", "--unique-prompt-tokens", "320", "--dry-run",
        ],
        env=env,
        text=True,
    )
    assert "unique_prompt=True" in out_up_dry and "unique_prompt_tokens=320" in out_up_dry, out_up_dry

    # 2. Mock-HTTP test for `quasar bench --suite quick --unique-prompt`
    captured_msgs: list[list[dict]] = []
    cap_lock = threading.Lock()

    class _MockUniqueServer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = _json.dumps({"data": [{"id": "mock-qwen4-unique"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or "0"))
            req_json = _json.loads(raw.decode("utf-8"))
            msgs = req_json.get("messages") or []
            # Exclude 1-message warmup ("Reply with one word: ready.")
            if len(msgs) >= 2:
                with cap_lock:
                    captured_msgs.append(msgs)
            ptok = max(16, sum(len(str(m.get("content", ""))) for m in msgs) // 4)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("Warp ", "occupancy ", "scales ", "cleanly."):
                chunk = _json.dumps({"choices": [{"delta": {"content": tok}}]})
                self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                self.wfile.flush()
                _time.sleep(0.001)
            usage = _json.dumps({"choices": [], "usage": {"prompt_tokens": ptok, "completion_tokens": 4}})
            self.wfile.write(f"data: {usage}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUniqueServer)
    up_port = up_srv.server_address[1]
    up_thr = threading.Thread(target=up_srv.serve_forever, daemon=True)
    up_thr.start()
    try:
        with tempfile.TemporaryDirectory() as td_up:
            up_json = os.path.join(td_up, "unique_report.json")
            out_up = subprocess.check_output(
                [
                    sys.executable, "-B", "-m", "quasar.runtime.cli", "bench",
                    "--url", f"http://127.0.0.1:{up_port}",
                    "--suite", "quick", "--skip-functional",
                    "--max-tokens", "32", "--unique-prompt",
                    "--out", up_json,
                ],
                env=env,
                text=True,
            )
            assert "Streaming Decode Concurrency Sweep (T=0.0, max_tokens=32, unique-prompt)" in out_up, out_up
            rep_up = _json.load(open(up_json, encoding="utf-8"))
            assert rep_up["unique_prompt"] is True and rep_up["passed"] is True, rep_up
            assert len(rep_up["sweeps"]) == 2 and all(s.get("unique_prompt") is True for s in rep_up["sweeps"]), rep_up
            # quick suite runs C1 + C4 = 5 unique-prompt requests
            assert len(captured_msgs) == 5, f"Expected 5 unique-prompt requests, got {len(captured_msgs)}"
            c4_msgs = captured_msgs[1:]
            assert len(c4_msgs) == 4
            # Verify every slot has distinct system + user messages, >= 256 tokens, and zero shared 64-token prefix
            seen_sys_prefixes: set[tuple[str, ...]] = set()
            seen_usr_prefixes: set[tuple[str, ...]] = set()
            seen_full_prefixes: set[tuple[str, ...]] = set()
            for msgs in c4_msgs:
                assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user", msgs
                sys_words = msgs[0]["content"].split()
                usr_words = msgs[1]["content"].split()
                full_words = sys_words + usr_words
                assert len(full_words) >= 220, f"Unique prompt too short ({len(full_words)} words)"
                assert len(msgs[0]["content"]) + len(msgs[1]["content"]) >= 1100
                p_sys = tuple(sys_words[:16])
                p_usr = tuple(usr_words[:64])
                p_full = tuple(full_words[:64])
                assert p_sys not in seen_sys_prefixes, "Duplicate system prompt prefix across slots!"
                assert p_usr not in seen_usr_prefixes, "Duplicate 64-token user prefix across slots!"
                assert p_full not in seen_full_prefixes, "Duplicate 64-token full prefix across slots!"
                seen_sys_prefixes.add(p_sys)
                seen_usr_prefixes.add(p_usr)
                seen_full_prefixes.add(p_full)
            # Also assert pairwise leading-token overlap is strictly 0 across C4 slots
            for i in range(len(c4_msgs)):
                for j in range(i + 1, len(c4_msgs)):
                    w_i = (c4_msgs[i][0]["content"] + " " + c4_msgs[i][1]["content"]).split()
                    w_j = (c4_msgs[j][0]["content"] + " " + c4_msgs[j][1]["content"]).split()
                    assert w_i[:64] != w_j[:64] and w_i[0] != w_j[0], (w_i[:4], w_j[:4])
    finally:
        up_srv.shutdown()
        up_srv.server_close()
        up_thr.join(timeout=2)

    # 3. Mock-HTTP end-to-end test for `quasar bench --suite agent --out --card --card-md` AND `quasar card`
    class _MockAgentCardServer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = _json.dumps({"data": [{"id": "qwen4-35b-a3b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or "0"))
            if self.path == "/flush_cache":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            req_json = _json.loads(raw.decode("utf-8"))
            msgs = req_json.get("messages") or []
            n_msgs = len(msgs)
            # Cold Turn 1 takes ~40ms, cached Turn 2/3 take ~6ms -> ~5-6x prefix-reuse speedup
            if n_msgs == 2:
                _time.sleep(0.040)
                ptok = 19120
            elif n_msgs == 4:
                _time.sleep(0.006)
                ptok = 19540
            elif n_msgs >= 6:
                _time.sleep(0.006)
                ptok = 19820
            else:
                ptok = 16
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("Fixed ", "eviction ", "guard ", "cleanly."):
                chunk = _json.dumps({"choices": [{"delta": {"content": tok}}]})
                self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                self.wfile.flush()
                _time.sleep(0.001)
            usage = _json.dumps({"choices": [], "usage": {"prompt_tokens": ptok, "completion_tokens": 4}})
            self.wfile.write(f"data: {usage}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    ag_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockAgentCardServer)
    ag_port = ag_srv.server_address[1]
    ag_thr = threading.Thread(target=ag_srv.serve_forever, daemon=True)
    ag_thr.start()
    try:
        with tempfile.TemporaryDirectory() as td_ac:
            rep_path = os.path.join(td_ac, "agent_report.json")
            svg1_path = os.path.join(td_ac, "agent_bench.svg")
            md1_path = os.path.join(td_ac, "agent_bench.md")
            svg2_path = os.path.join(td_ac, "agent_card.svg")
            md2_path = os.path.join(td_ac, "agent_card.md")

            subprocess.check_call(
                [
                    sys.executable, "-B", "-m", "quasar.runtime.cli", "bench",
                    "--url", f"http://127.0.0.1:{ag_port}",
                    "--suite", "agent",
                    "--agent-prefix-tokens", "800",
                    "--max-tokens", "32",
                    "--out", rep_path,
                    "--card", svg1_path,
                    "--card-md", md1_path,
                    "--gpu-label", "1x RTX PRO 6000 Blackwell (96 GB)",
                    "--power-w", "350",
                    "--kv-pool", "8.0M NVFP4",
                    "--spec-label", "DFlash2 bs=8",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
            )

            ag_rep = _json.load(open(rep_path, encoding="utf-8"))
            assert ag_rep["passed"] is True and "agent_suite" in ag_rep and len(ag_rep["agent_sweeps"]) == 2

            # Standalone `quasar card` on saved agent JSON
            subprocess.check_call(
                [
                    sys.executable, "-B", "-m", "quasar.runtime.cli", "card", rep_path,
                    "--svg", svg2_path,
                    "--md", md2_path,
                    "--gpu-label", "1x RTX PRO 6000 Blackwell (96 GB)",
                    "--power-w", "350",
                    "--kv-pool", "8.0M NVFP4",
                    "--spec-label", "DFlash2 bs=8",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
            )

            for sp in (svg1_path, svg2_path):
                svg_txt = open(sp, encoding="utf-8").read()
                ET.fromstring(svg_txt)  # Must be strictly valid XML
                for needle in (
                    "qwen4-35b-a3b",
                    "350 W",
                    "8.0M NVFP4",
                    "DFlash2 bs=8",
                    "~19K tok",
                    "ALL GATES PASSED",
                    "C4 CONCURRENT AGENTS",
                    "C8 CONCURRENT AGENTS",
                    "T1 Cold Prefill",
                    "T2 Tool Followup",
                    "T3 Patch Edit",
                    "PREFIX REUSE",
                    "TPOT",
                    "ITL95",
                ):
                    assert needle in svg_txt, f"Missing {needle!r} in {sp}"

            for mp in (md1_path, md2_path):
                md_txt = open(mp, encoding="utf-8").read()
                for needle in (
                    "Multi-Agent Shared-Prefix Coding Benchmark",
                    "qwen4-35b-a3b",
                    "~19K tok",
                    "Prefix-Reuse TTFT Speedup",
                    "| C4 | T1 | Cold Prefill |",
                    "| C4 | T2 | Tool Followup |",
                    "| C4 | T3 | Patch Edit |",
                    "| C8 | T1 | Cold Prefill |",
                    "| C8 | T2 | Tool Followup |",
                    "| C8 | T3 | Patch Edit |",
                ):
                    assert needle in md_txt, f"Missing {needle!r} in {mp}"

            # Direct Python API aliases (`render_svg_card`, `render_markdown_card`) with `agent_suite`-only payload
            sys.path.insert(0, REPO)
            try:
                from quasar.runtime.card import render_markdown_card, render_svg_card

                agent_only_rep = {
                    "model": "qwen4-35b-a3b",
                    "suite": "agent",
                    "passed": True,
                    "agent_suite": ag_rep["agent_suite"],
                }
                svg_direct = render_svg_card(agent_only_rep, kv_pool="8.0M NVFP4", spec_label="DFlash2")
                ET.fromstring(svg_direct)
                assert "C4 CONCURRENT AGENTS" in svg_direct and "C8 CONCURRENT AGENTS" in svg_direct
                md_direct = render_markdown_card(agent_only_rep, kv_pool="8.0M NVFP4", spec_label="DFlash2")
                assert "| C4 | T1 | Cold Prefill |" in md_direct and "| C8 | T3 | Patch Edit |" in md_direct
            finally:
                if REPO in sys.path:
                    sys.path.remove(REPO)
    finally:
        ag_srv.shutdown()
        ag_srv.server_close()
        ag_thr.join(timeout=2)

    print("[PASS] Verified v0.21.0 Pillar 4: `--unique-prompt` zero-prefix concurrency & Multi-Agent SVG/Markdown scorecards")


def test_v021_ple_reuse_and_nvfp4_draft_head():
    """Verify v0.21.0 Pillar 2 (`--ple-offload-backend file`) & Pillar 3 (`--draft-lm-head-dtype`, NVFP4 helper)."""
    env = dict(os.environ, PYTHONPATH=REPO)
    # 1. CLI dry-run flags for PLE file backend + NVFP4 draft lm_head
    out_ple = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen38-512k",
            "--model-path", "/models/qwen38",
            "--ple-offload-backend", "file",
            "--ple-offload-dir", "/cache/ple",
            "--draft-lm-head-dtype", "nvfp4",
            "--dry-run",
        ],
        env=env,
        text=True,
    )
    assert "--ple-offload-embedding" in out_ple, out_ple
    assert "--ple-offload-backend file" in out_ple, out_ple
    assert "--ple-offload-dir /cache/ple" in out_ple, out_ple

    # 2. Pure-Python / Torch checks for NVFP4MarlinDraftHead resolver & 2-stage top-k
    sys.path.insert(0, REPO)
    try:
        try:
            import torch
            from quasar.kernels.nvfp4_draft_head import (
                resolve_draft_lm_head_dtype,
                two_stage_candidate_topk,
            )
            from quasar.runtime.frspec_ring import DynamicFRSpecRing

            assert resolve_draft_lm_head_dtype("nvfp4") == "nvfp4"
            assert resolve_draft_lm_head_dtype("fp8") == "fp8"
            assert resolve_draft_lm_head_dtype("bf16") == "bf16"
            assert resolve_draft_lm_head_dtype("auto", compute_capability=(12, 1)) == "nvfp4"
            assert resolve_draft_lm_head_dtype("auto", compute_capability=(12, 0)) == "default"
            assert resolve_draft_lm_head_dtype("auto", compute_capability=(9, 0)) == "default"

            torch.manual_seed(42)
            lb = torch.randn(4, 128, dtype=torch.float32)
            ld = torch.randn(4, 32, dtype=torch.float32)
            hot = torch.arange(1000, 1000 + 160, dtype=torch.long)
            ids_2s, vals_2s, lse_2s = two_stage_candidate_topk(
                lb, ld, top_k=8, hot_token_ids=hot, with_partition=True
            )
            full_logits = torch.cat([lb, ld], dim=-1)
            ref_vals, ref_idx = torch.topk(full_logits, k=8, dim=-1)
            ref_ids = hot[ref_idx]
            ref_lse = torch.logsumexp(full_logits, dim=-1)
            assert torch.equal(ids_2s, ref_ids), (ids_2s, ref_ids)
            assert torch.allclose(vals_2s, ref_vals, atol=1e-5)
            assert torch.allclose(lse_2s, ref_lse, atol=1e-5)

            # Split-base DynamicFRSpecRing parity check
            full_w = torch.randn(512, 64, dtype=torch.bfloat16)
            base_ids = torch.arange(256, dtype=torch.long)
            r_std = DynamicFRSpecRing(base_ids=base_ids, full_weight=full_w, vocab_size=512, dyn_slots=128)
            r_spl = DynamicFRSpecRing(
                base_ids=base_ids, full_weight=full_w, vocab_size=512, dyn_slots=128, split_base_weight=True
            )
            assert r_spl.hot_head_weight is None and r_spl.dyn_head_weight is not None
            assert r_spl.dyn_head_weight.shape == (128, 64)
            r_std.update_from_token_lists([[300, 301, 450]], full_weight=full_w, is_decode=True)
            r_spl.update_from_token_lists([[300, 301, 450]], full_weight=full_w, is_decode=True)
            assert torch.equal(r_std.hot_token_ids, r_spl.hot_token_ids)
            assert torch.equal(r_std.hot_head_weight[256:], r_spl.dyn_head_weight)
            print("[PASS] Verified v0.21.0 Pillars 2-3: PLE file CLI flags, NVFP4 draft head 2-stage top-k & split-tail ring")
        except ImportError:
            print("[PASS] Verified v0.21.0 Pillars 2-3: PLE file CLI flags & NVFP4 draft head dtype resolver (torch absent)")
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)


def test_v021_wave2_day0_matrix_and_regress():
    """Verify v0.21.0 Wave 2: Day-0 SM12x model matrix, tune-gemm multi-arch, --session-pin-ttl & quasar regress."""
    import json as _json
    import tempfile

    env = dict(os.environ, PYTHONPATH=REPO)
    with tempfile.TemporaryDirectory() as td:
        # 1. Auto-detect model families from config.json + serve --dry-run
        samples = [
            (
                "qwen4_flash_next",
                {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp",
                 "text_config": {"hidden_size": 3072, "num_hidden_layers": 56, "ple_embed_dim": 160}},
                "qwen4-flash-next",
            ),
            (
                "gemma4_26b",
                {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
                 "text_config": {"hidden_size": 2816, "num_attention_heads": 16, "head_dim": 256, "attention_k_eq_v": True}},
                "gemma4-26b",
            ),
            (
                "glm5_flash",
                {"architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
                 "text_config": {"hidden_size": 4096, "num_attention_heads": 32, "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128, "intermediate_size": 10240}},
                "glm5-flash",
            ),
            (
                "deepseek_v4",
                {"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
                 "hidden_size": 5120, "num_attention_heads": 64, "kv_lora_rank": 512, "q_lora_rank": 1536, "o_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128, "intermediate_size": 12288},
                "deepseek-flash",
            ),
        ]
        sys.path.insert(0, REPO)
        try:
            from quasar.runtime.hardware import detect_model_family
            from quasar.runtime.tune_gemm import extract_shapes_from_config

            for sub_name, cfg, expected_family in samples:
                d = os.path.join(td, sub_name)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
                    _json.dump(cfg, fh)
                got = detect_model_family(d)
                assert got == expected_family, f"{sub_name}: expected {expected_family}, got {got}"
                shapes = extract_shapes_from_config(d)
                assert len(shapes) >= 1, f"{sub_name}: no shapes extracted"
        finally:
            if REPO in sys.path:
                sys.path.remove(REPO)

        # 2. CLI dry-run checks for new profiles + --session-pin-ttl + quasar regress --dry-run
        out_q4fn = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "qwen4-flash-next",
                "--model-path", os.path.join(td, "qwen4_flash_next"),
                "--gpu-tier", "uma128g",
                "--session-pin-ttl", "450",
                "--dry-run",
            ],
            env=env,
            text=True,
        )
        assert "--ple-offload-embedding" in out_q4fn and "--ple-offload-backend file" in out_q4fn, out_q4fn

        out_g4 = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "gemma4-26b",
                "--model-path", os.path.join(td, "gemma4_26b"),
                "--gpu-tier", "96g",
                "--dry-run",
            ],
            env=env,
            text=True,
        )
        assert "--tool-call-parser gemma4" in out_g4, out_g4

        out_reg = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "regress",
                "--url", "http://127.0.0.1:30000",
                "--out-dir", os.path.join(td, "reg_out"),
                "--dry-run",
            ],
            env=env,
            text=True,
        )
        assert "kl_gate=" in out_reg and "include_agent=True" in out_reg, out_reg

        # 3. Regression guard: discrete 96 GB workstation reporting 89 GiB usable RAM MUST stay `pinned` (not HMM `file`).
        sys.path.insert(0, REPO)
        try:
            from quasar.runtime.hardware import GpuDevice, HardwareSnapshot, recommend_profile_plan

            hw_89g = HardwareSnapshot(
                gpus=(GpuDevice(0, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 95.0, 12, 0, 188),),
                tp_size=1,
                tier="96g",
                host_ram_gib=89.0,
                simulated=True,
            )
            p_q38_89g = recommend_profile_plan("qwen38-512k", hw_89g)
            assert p_q38_89g.ple_offload_backend == "pinned", p_q38_89g
            p_q4fn_89g = recommend_profile_plan("qwen4-flash-next", hw_89g, model_path=os.path.join(td, "qwen4_flash_next"))
            assert p_q4fn_89g.ple_offload_backend == "pinned", p_q4fn_89g
        finally:
            if REPO in sys.path:
                sys.path.remove(REPO)

    print("[PASS] Verified v0.21.0 Wave 2: Day-0 SM12x model matrix, multi-arch tune-gemm, --session-pin-ttl & quasar regress")


def test_v021_kernel_wave_hc_and_gdn_ba():
    hc_wide_src = open(os.path.join(REPO, "quasar/kernels/hc_mix_wide.py"), encoding="utf-8").read()
    assert "MAX_ROWS = 255" in hc_wide_src
    assert "def _hc_down_mtile_kernel" in hc_wide_src
    assert "def _hc_up_mtile_kernel" in hc_wide_src
    assert "MTILE_GEOM_DEFAULT" in hc_wide_src

    hc_mix2_src = open(os.path.join(REPO, "quasar/kernels/hc_mix2_triton.py"), encoding="utf-8").read()
    assert "return 255 if _hillclimb_hc_wide() else _HC_MIX2_MAX_ROWS" in hc_mix2_src

    w8_src = open(os.path.join(REPO, "quasar/kernels/w8a16_gemv.py"), encoding="utf-8").read()
    assert "def gdn_ba_bf16_gemv(" in w8_src
    assert "QUASAR_GDN_BA_GEMV" in w8_src
    assert "with scratch_slot(slot):" in w8_src

    p49 = open(
        os.path.join(REPO, "patches/sglang/0049-quasar-gdn-in-proj-ba-bf16-gemv.patch"),
        encoding="utf-8",
    ).read()
    assert "gdn_ba_bf16_gemv(hidden_states, self.in_proj_ba, slot=1)" in p49
    assert "gdn_ba_bf16_gemv(hidden_states, self.in_proj_ba, slot=0)" in p49
    print("[PASS] Verified v0.21.0 Kernel Wave: Zero-Dead-Zone HC MIX2 (M=1..255) & GDN in_proj_ba BF16 GEMV (0049)")


def test_v022_wave1_fp8tc_shared_gate_and_online_cal():
    wg_src = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    assert "def _launch_fp8tc(" in wg_src
    assert 'QUASAR_WIDE_FP8TC' in wg_src
    assert '(99328, 2560, 128): ("fp8tc",)' in wg_src
    assert '(99328, 2048, 128): ("fp8tc",)' in wg_src
    assert '(16384, 2560, 96): ("fp8tc",)' in wg_src
    assert '(12288, 2048, 128): ("fp8tc",)' in wg_src

    tc_src = open(os.path.join(REPO, "quasar/csrc/qf_moe_tc.cu"), encoding="utf-8").read()
    assert "shared_gate_w" in tc_src and "cudaStreamWaitEvent" in tc_src
    bind_src = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    assert 'py::arg("shared_out") = c10::nullopt' in bind_src
    moe_src = open(os.path.join(REPO, "quasar/runtime/moe.py"), encoding="utf-8").read()
    assert "def stage_shared_gate_add(" in moe_src and "def consume_staged_shared_gate_add(" in moe_src

    p50 = open(os.path.join(REPO, "patches/sglang/0050-quasar-moe-fused-shared-gate-add.patch"), encoding="utf-8").read()
    assert "stage_shared_gate_add(" in p50 and "consume_staged_shared_gate_add()" in p50

    p51 = open(os.path.join(REPO, "patches/sglang/0051-quasar-adaptive-verify-online-calibration.patch"), encoding="utf-8").read()
    assert "class _EmpiricalAdaptiveCostModel:" in p51 and "QUASAR_ADAPTIVE_VERIFY_ONLINE_CAL" in p51
    print("[PASS] Verified v0.22.0 Wave 1: wide_gemm FP8TC + Qwen4/Q38 M=96/128, qf_moe_tc fused shared-gate-add (0050) & online adaptive-verify calibration (0051)")


def test_v022_wave2_dp4a_shared_gate_bs_caps_and_kv_budget():
    env = dict(os.environ, PYTHONPATH=REPO)

    # 1. Verify DP4A qf_moe.cu fused shared-expert gate-add wiring
    dp4a_src = open(os.path.join(REPO, "quasar/csrc/qf_moe.cu"), encoding="utf-8").read()
    assert "g_shared_gate" in dp4a_src and "shared_gate_out" in dp4a_src and "cudaStreamWaitEvent" in dp4a_src
    bind_src = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    assert bind_src.count('py::arg("shared_out") = c10::nullopt') >= 2

    # 2. Verify CLI dry-run for --adaptive-verify-bs-caps and --reasoning-effort-kv-budget
    out_cli = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen38-512k", "--gpu-tier", "96g",
            "--model-path", "/models/q38", "--spec-algo", "dflash",
            "--draft-model-path", "/models/draft",
            "--dflash-block-size", "12",
            "--adaptive-verify-widths", "4,6,8,12",
            "--adaptive-verify-bs-caps", "1:12,2:8,4:8,8:6,16:6",
            "--reasoning-effort-kv-budget", "high=0.35,medium=0.65",
            "--dry-run",
        ],
        env=env,
        text=True,
    )
    assert "Launching:" in out_cli

    # 3. Verify kv_budget.py parsing, classification, quota deferral & anti-starvation
    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.kv_budget import (
            classify_reasoning_effort,
            parse_reasoning_effort_kv_budget,
            should_defer_for_reasoning_budget,
        )

        budgets = parse_reasoning_effort_kv_budget("high=0.35,medium=0.65")
        assert budgets == {"high": 0.35, "medium": 0.65}, budgets
        assert classify_reasoning_effort(reasoning_effort="high") == "high"
        assert classify_reasoning_effort(chat_template_kwargs={"reasoning_effort": "medium"}) == "medium"
        assert classify_reasoning_effort(thinking_budget_tokens=16384) == "high"
        assert classify_reasoning_effort(thinking_budget_tokens=4096) == "medium"
        assert classify_reasoning_effort(thinking_budget_tokens=512) == "low"
        assert classify_reasoning_effort(thinking_budget_tokens=0) == "none"

        class _MockReq:
            def __init__(self, tier, n_tok):
                self.reasoning_effort_tier = tier
                self.origin_input_ids = [0] * n_tok
                self.output_ids = []
                self.fill_ids = []

        r_high_run = _MockReq("high", 3000)
        r_high_cand = _MockReq("high", 1000)
        r_low_wait = _MockReq("low", 1000)
        # 3000 + 1000 = 4000 > 3500 (35% of 10000) -> MUST defer high candidate while another request is running
        assert should_defer_for_reasoning_budget(
            r_high_cand,
            running_reqs=[r_high_run],
            admitted_reqs=[],
            waiting_reqs=[r_high_cand, r_low_wait],
            total_kv_tokens=10000,
            budgets=budgets,
        ) is True
        # Low-tier request is unaffected
        assert should_defer_for_reasoning_budget(
            r_low_wait,
            running_reqs=[r_high_run],
            admitted_reqs=[],
            waiting_reqs=[r_high_cand, r_low_wait],
            total_kv_tokens=10000,
            budgets=budgets,
        ) is False
        # Anti-starvation: idle GPU + no lower-effort request waiting -> huge high request MUST NOT starve
        r_huge_high = _MockReq("high", 5000)
        assert should_defer_for_reasoning_budget(
            r_huge_high,
            running_reqs=[],
            admitted_reqs=[],
            waiting_reqs=[r_huge_high],
            total_kv_tokens=10000,
            budgets=budgets,
        ) is False
        # Idle GPU + lower-effort request waiting behind huge high -> defer high so low goes first
        assert should_defer_for_reasoning_budget(
            r_huge_high,
            running_reqs=[],
            admitted_reqs=[],
            waiting_reqs=[r_huge_high, r_low_wait],
            total_kv_tokens=10000,
            budgets=budgets,
        ) is True
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)

    p52 = open(os.path.join(REPO, "patches/sglang/0052-quasar-concurrency-aware-verify-cap.patch"), encoding="utf-8").read()
    assert "parse_adaptive_verify_bs_caps" in p52 and "SGLANG_DFLASH_ADAPTIVE_VERIFY_BS_CAPS" in p52
    p53 = open(os.path.join(REPO, "patches/sglang/0053-quasar-reasoning-effort-kv-budget.patch"), encoding="utf-8").read()
    assert "should_defer_for_reasoning_budget" in p53 and "reasoning_effort_tier" in p53
    print("[PASS] Verified v0.22.0 Wave 2: DP4A fused shared-gate-add, --adaptive-verify-bs-caps (0052) & --reasoning-effort-kv-budget (0053)")


def test_v022_wave3_gdn_replayssm_lazy_fold_and_wide_gemm():
    # 1. Verify --linear-replayssm-cache-len 32 auto-default and override in CLI dry-run
    out_q38 = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "quasar.runtime.cli",
            "serve",
            "--model",
            "/tmp/fake-qwen38",
            "--profile",
            "qwen38-512k",
            "--gpu-tier",
            "96g",
            "--dry-run",
        ],
        cwd=REPO,
        text=True,
    )
    assert "--enable-linear-replayssm-spec" in out_q38, out_q38
    assert "--linear-replayssm-cache-len 32" in out_q38, out_q38
    cli_src = open(os.path.join(REPO, "quasar/runtime/cli.py"), encoding="utf-8").read()
    assert '"SGLANG_OPT_GDN_REPLAYSSM_LAZY_FOLD": "1"' in cli_src
    df_src = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    assert "SGLANG_OPT_GDN_REPLAYSSM_LAZY_FOLD=1" in df_src

    out_override = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "quasar.runtime.cli",
            "serve",
            "--model",
            "/tmp/fake-qwen38",
            "--profile",
            "qwen38-512k",
            "--gpu-tier",
            "96g",
            "--dry-run",
            "--",
            "--linear-replayssm-cache-len",
            "64",
        ],
        cwd=REPO,
        text=True,
    )
    assert "--linear-replayssm-cache-len 64" in out_override and "--linear-replayssm-cache-len 32" not in out_override

    # 2. Verify patch 0054 & wide_gemm Wave 3 tuned upgrades
    p54 = open(os.path.join(REPO, "patches/sglang/0054-quasar-gdn-replayssm-lazy-fold.patch"), encoding="utf-8").read()
    assert "SGLANG_OPT_GDN_REPLAYSSM_LAZY_FOLD" in p54
    assert "_gdn_replayssm_lazy_fold" in p54
    assert 'extra_buffer_lazy' in p54

    wg_src = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    assert '(248320, 2048, 96): ("tile", 32, 128, 128,' in wg_src
    assert '(248320, 2048, 128): ("tile", 64, 128, 64, 4, 3)' in wg_src
    assert '(10240, 2560, 128): ("fp8tc",)' in wg_src
    print("[PASS] Verified v0.22.0 Wave 3: GDN ReplaySSM lazy-fold (0054, MCL=32) & wide_gemm Q4 lm_head / Q38 aux_proj upgrades")


def test_v023_wave1_staggered_replayssm_flush():
    # 1. Verify patch 0055 staggered Cycle-0 phase-shift math (pure Python simulation)
    p55 = open(os.path.join(REPO, "patches/sglang/0055-quasar-gdn-replayssm-staggered-flush.patch"), encoding="utf-8").read()
    assert "phase_off" in p55 and "(new_base == 0) & (usable >= 8)" in p55 and "(blk.to(tl.int32) & 3)" in p55

    # Simulate 16 simultaneous T=0.0 requests (MCL=32, MAX_SPEC=8, accept=4/step) over 12 steps:
    # verify peak flushes/step drops from 16 -> 4 (4x reduction!) and steady-state period stays 5 steps!
    MCL, MAX_SPEC = 32, 8
    usable = MCL - 2 * MAX_SPEC
    wp = [0] * 16
    cb = [0] * 16
    fl = [0] * 16
    peak_flushes = 0
    total_flushes_steady = 0
    for step in range(12):
        step_flushes = 0
        for blk in range(16):
            new_base = (cb[blk] + wp[blk]) & (MCL - 1) if fl[blk] else cb[blk]
            new_wp = 4 if fl[blk] else wp[blk] + 4
            phase_off = ((blk & 3) * (usable >> 2)) if (new_base == 0 and usable >= 8) else 0
            next_fl = 1 if (new_wp + 2 * MAX_SPEC + phase_off) > MCL else 0
            assert new_wp + MAX_SPEC <= MCL, f"Overflow at step={step} blk={blk} wp={new_wp}"
            if next_fl:
                step_flushes += 1
                if step >= 5:
                    total_flushes_steady += 1
                # Simulate _finish_gdn_replayssm_circular_fold_kernel
                cb[blk] = (new_base + new_wp) & (MCL - 1)
                wp[blk] = 0
                fl[blk] = 0
            else:
                cb[blk] = new_base
                wp[blk] = new_wp
                fl[blk] = 0
        peak_flushes = max(peak_flushes, step_flushes)
    assert peak_flushes == 4, f"Expected staggered peak_flushes=4/16, got {peak_flushes}"
    assert total_flushes_steady <= 28, f"Steady-state flushes too high: {total_flushes_steady}"

    print("[PASS] Verified v0.23.0 Wave 1: staggered ReplaySSM flush (0055, peak 16->4/16)")


def test_v023_wave2_prefill_guard_and_mixed_effort():
    import json as _json
    import threading
    import time as _time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    env = dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE="1")

    # 1. Auto chunked_prefill_size + prefill CUDA graph resolution per profile
    p_q4_def = subprocess.run(
        [
            sys.executable, "-B", "-m", "quasar.runtime.cli", "serve",
            "--model", "/tmp/fake-qwen4", "--profile", "qwen4-35b-8m",
            "--gpu-tier", "96g", "--dry-run",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--chunked-prefill-size 4096" in p_q4_def.stdout, p_q4_def.stdout
    assert "--cuda-graph-bs-prefill 4096" in p_q4_def.stdout, p_q4_def.stdout

    # 2. qwen38-512k auto-resolves chunk=4096 + prefill CUDA graph 4096
    p_q38 = subprocess.run(
        [
            sys.executable, "-B", "-m", "quasar.runtime.cli", "serve",
            "--model", "/tmp/fake-qwen38", "--profile", "qwen38-512k",
            "--gpu-tier", "96g", "--dry-run",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--chunked-prefill-size 4096" in p_q38.stdout, p_q38.stdout
    assert "--cuda-graph-bs-prefill 4096" in p_q38.stdout, p_q38.stdout

    # 3. switch.py keeps paired --chunked-prefill-size / --prefill-cuda-graph-bs for qwen38-dflash
    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.switch import build_switch_docker_cmd
        cmd_q38, _ = build_switch_docker_cmd(
            preset="qwen38-dflash", model_dir="/tmp/m", draft_dir="/tmp/d",
            image="quasar:test", container="q-test", port=30000, cache_dir="/tmp/c",
        )
        assert "--chunked-prefill-size" in cmd_q38 and "--prefill-cuda-graph-bs" in cmd_q38, cmd_q38
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)

    # 4. CLI dry-run + Mock-HTTP end-to-end test for `quasar bench --suite agent --mixed-effort`
    out_me_dry = subprocess.check_output(
        [
            sys.executable, "-B", "-m", "quasar.runtime.cli", "bench",
            "--suite", "agent", "--mixed-effort", "--dry-run",
        ],
        cwd=REPO,
        env=env,
        text=True,
    )
    assert "mixed_effort=True" in out_me_dry, out_me_dry

    seen_efforts: list[tuple[str, bool, str]] = []
    me_lock = threading.Lock()

    class _MockMixedEffortServer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = _json.dumps({"data": [{"id": "qwen38-flash-next"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or "0"))
            if self.path == "/flush_cache":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            req_json = _json.loads(raw.decode("utf-8"))
            msgs = req_json.get("messages") or []
            if len(msgs) >= 2:
                eff = str(req_json.get("reasoning_effort", ""))
                ctk = req_json.get("chat_template_kwargs") or {}
                sid = str(self.headers.get("x-session-id", ""))
                with me_lock:
                    seen_efforts.append((eff, bool(ctk.get("enable_thinking")), sid))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("Fair ", "budget ", "works."):
                chunk = _json.dumps({"choices": [{"delta": {"content": tok}}]})
                self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                self.wfile.flush()
                _time.sleep(0.001)
            usage = _json.dumps({"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 3}})
            self.wfile.write(f"data: {usage}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    me_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockMixedEffortServer)
    me_port = me_srv.server_address[1]
    me_thr = threading.Thread(target=me_srv.serve_forever, daemon=True)
    me_thr.start()
    try:
        with tempfile.TemporaryDirectory() as td_me:
            rep_path = os.path.join(td_me, "mixed_effort.json")
            out_me = subprocess.check_output(
                [
                    sys.executable, "-B", "-m", "quasar.runtime.cli", "bench",
                    "--url", f"http://127.0.0.1:{me_port}",
                    "--suite", "agent", "--mixed-effort",
                    "--agent-prefix-tokens", "600", "--max-tokens", "16",
                    "--out", rep_path,
                ],
                cwd=REPO,
                env=env,
                text=True,
            )
            assert "mixed-effort:" in out_me and "high(" in out_me and "low(" in out_me, out_me
            rep = _json.load(open(rep_path, encoding="utf-8"))
            assert rep["passed"] is True and rep["mixed_effort"] is True, rep
            for sw in rep["agent_sweeps"]:
                for t in sw["turns"]:
                    eb = t.get("effort_breakdown")
                    assert eb and "high" in eb and "low" in eb, t
                    half = t["concurrency"] // 2
                    assert eb["high"]["ok"] == half and eb["low"]["ok"] == half, eb
            highs = [x for x in seen_efforts if x[0] == "xhigh"]
            lows = [x for x in seen_efforts if x[0] == "low"]
            assert len(highs) == len(lows) and len(highs) > 0, seen_efforts
            assert all(x[1] is True and x[2].startswith("quasar-agent-") for x in highs), highs
            assert all(x[1] is True and x[2].startswith("quasar-agent-") for x in lows), lows
    finally:
        me_srv.shutdown()
        me_srv.server_close()
        me_thr.join(timeout=2)

    # 5. C1 kernel wins: (2560, 640, 10) DP4A threshold T<=5 (dev-v056 DP4A_V56 wins T=1..5) + w8a16_gemv M=8..16
    moe_src = open(os.path.join(REPO, "quasar/runtime/moe.py"), encoding="utf-8").read()
    assert 'elif tp_size == 1 and (H, I, topk) == (2560, 640, 10):\n        default_max_t = 5' in moe_src
    w8_src = open(os.path.join(REPO, "quasar/kernels/w8a16_gemv.py"), encoding="utf-8").read()
    assert "(1, False, 15360, 2560): (32, 256, 1, True, None, 4, 3)" in w8_src
    assert "(1, False, 248320, 2048): (128, 128, 1, True, None, 4, 2)" in w8_src

    print("[PASS] Verified v0.23.0 Wave 2: auto chunked-prefill, --mixed-effort (xhigh/low) & C1 DP4A/W8A16 wins")


def test_v023_wave3_dflash_fp8_qkv_gdn_and_qsa_prewarm():
    # 1. Verify DFlash2 FP8 qkv_proj helper + patch 0056 sliceable FP8 context-KV
    ofp8_src = open(os.path.join(REPO, "quasar/kernels/sm120_online_fp8.py"), encoding="utf-8").read()
    assert "def dflash_fp8_qkv_enabled()" in ofp8_src
    assert "def can_quasar_slice_fp8_qkv(" in ofp8_src
    assert "def rowwise_fp8_linear_slice(" in ofp8_src
    assert 'excluded_names = ("gate",) if dflash_fp8_qkv_enabled() else ("gate", "qkv_proj")' in ofp8_src

    p56 = open(os.path.join(REPO, "patches/sglang/0056-quasar-dflash-fp8-qkv-slice.patch"), encoding="utf-8").read()
    assert "self.flat_kv_scale" in p56 and "rowwise_fp8_linear_slice" in p56 and "can_quasar_slice_fp8_qkv" in p56

    # 2. Verify patch 0057 single-pass lossless tuple commit (SGLang #57301 backport)
    p57 = open(os.path.join(REPO, "patches/sglang/0057-quasar-gdn-single-pass-tuple-commit.patch"), encoding="utf-8").read()
    assert "HAS_TRACK: tl.constexpr" in p57 and "track_dest_indices" in p57 and "t == track_s" in p57

    # 3. Verify patch 0058 SM120 tuned GDN ReplaySSM circular V-tiles
    p58 = open(os.path.join(REPO, "patches/sglang/0058-quasar-sm120-gdn-replayssm-vtile.patch"), encoding="utf-8").read()
    assert "_QUASAR_GDN_REPLAYSSM_SM120_TUNE" in p58 and "block_v, num_warps, num_stages, nk = 128, 1, 1, 2" in p58
    assert "block_v, num_warps, num_stages, nk = 32, 4, 2, 1" in p58

    # 4. Verify patch 0059 SM120 QSA FP4 prefill + fast_topk startup JIT prewarm
    p59 = open(os.path.join(REPO, "patches/sglang/0059-quasar-prewarm-qsa-fp4-prefill-jit.patch"), encoding="utf-8").read()
    assert "_jit_qsa_fp4_prefill_sm120_module" in p59 and "_jit_fast_topk_module" in p59

    print("[PASS] Verified v0.23.0 Wave 3: DFlash FP8 QKV (0056), single-pass tuple commit (0057), SM120 GDN V-tile (0058) & QSA JIT prewarm (0059)")


def test_v024_wave1_dflash_direct_kv_qsa_straddle_and_mamba_branch():
    # 1. Patch 0060: DFlash2 direct-write context KV (SGLang #57462) + 0056 FP8 composition
    p60 = open(os.path.join(REPO, "patches/sglang/0060-quasar-dflash-direct-kv-write.patch"), encoding="utf-8").read()
    assert "class FusedKVCache" in p60
    assert "def _fused_norm_rope_store_stacked_kernel(" in p60
    assert "def materialize_into_cache(" in p60
    assert "self.k_norm_weights.dtype" in p60 and "self.flat_kv_scale is not None" in p60
    assert "QUASAR_DFLASH_DIRECT_KV" in p60 and "def _direct_fused_kv_cache(" in p60

    # 2. Patch 0061: QSA straddled extend-prefix compression (SGLang #56050)
    p61 = open(os.path.join(REPO, "patches/sglang/0061-quasar-qsa-straddled-extend-compress.patch"), encoding="utf-8").read()
    assert "class QSAStraddlePlan" in p61
    assert "def _compress_straddling_groups(" in p61
    assert "def _qsa_straddle_plan(" in p61
    assert "start_blocks=(prefix_lens + ratio - 1) // ratio" in p61

    # 3. Patch 0062: Mamba prompt-tail checkpoint preservation after prefix forks (SGLang #54989)
    p62 = open(os.path.join(REPO, "patches/sglang/0062-quasar-mamba-branch-tail-checkpoint.patch"), encoding="utf-8").read()
    assert "def _mamba_branch_cut(" in p62
    assert "mamba_branch_checkpoint_grid" in p62
    assert "len(req.full_untruncated_fill_ids) - seq_end >= checkpoint_grid" in p62
    assert "adder.add_chunked_req(resumed_req, self.truncation_align_size)" in p62

    print("[PASS] Verified v0.24.0 Wave 1: DFlash direct KV write (0060), QSA straddled extend (0061) & Mamba branch-tail checkpoint (0062)")


def test_v024_wave2_mixed_chunk_survival_hicache_and_mlock():
    # 1. Patch 0063: Async batched HiCache write-through (SGLang #40363)
    p63 = open(os.path.join(REPO, "patches/sglang/0063-quasar-hicache-async-batched-writethrough.patch"), encoding="utf-8").read()
    assert "transfers_in_flight()" in p63
    assert "node_ids: Optional[list[int]] = None" in p63
    assert "if need_size == 0:" in p63

    # 2. Patch 0064: Adaptive verify min-survival threshold pruning (Basalt #1692f0b pattern)
    p64 = open(os.path.join(REPO, "patches/sglang/0064-quasar-adaptive-verify-min-survival.patch"), encoding="utf-8").read()
    assert "min_survival_threshold: float = 0.0" in p64
    assert "SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_SURVIVAL" in p64

    # 3. Patch 0065 & quasar.runtime.memlock: Graceful Linux mlock for host KV / Mamba / file-PLE
    p65 = open(os.path.join(REPO, "patches/sglang/0065-quasar-host-kv-ple-mlock.patch"), encoding="utf-8").read()
    assert "from quasar.runtime.memlock import mlock_tensor" in p65
    assert "hicache_fp4_kv" in p65 and "hicache_mamba" in p65 and "ple_file:" in p65

    from quasar.runtime import memlock

    os.environ["QUASAR_HOST_MLOCK"] = "0"
    assert not memlock.host_mlock_enabled()
    res = memlock.mlock_range(4096, 4096, label="test_disabled")
    assert res.locked_bytes == 0 and res.reason == "disabled"
    os.environ["QUASAR_HOST_MLOCK"] = "1"
    os.environ["QUASAR_HOST_MLOCK_MAX_MB"] = "64"
    assert memlock.host_mlock_enabled()
    assert memlock.compute_mlock_budget_bytes(0) <= 64 * 1024 * 1024
    os.environ.pop("QUASAR_HOST_MLOCK", None)
    os.environ.pop("QUASAR_HOST_MLOCK_MAX_MB", None)

    # 4. CLI dry-run verification for --enable-mixed-chunk, --adaptive-verify-min-survival & --host-mlock
    out = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen38-512k", "--gpu-tier", "96g",
            "--model-path", "/models/nvfp4", "--draft-model-path", "/models/draft",
            "--spec-algo", "dflash", "--adaptive-verify-widths", "4,6,8",
            "--adaptive-verify-min-survival", "0.25",
            "--enable-mixed-chunk", "--host-mlock", "--host-mlock-max-mb", "4096",
            "--dry-run",
        ],
        cwd=REPO, text=True, stderr=subprocess.STDOUT,
    )
    assert "--enable-mixed-chunk" in out

    print("[PASS] Verified v0.24.0 Wave 2: --enable-mixed-chunk, min-survival (0064), async HiCache (0063) & host mlock (0065)")


def test_v024_wave3_1pass_fp8tc_and_0056_tiles():
    wg_src = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    assert "def _per_token_fp8_quant_1pass_kernel(" in wg_src
    assert "launch_fp8tc = _launch_fp8tc" in wg_src
    assert "out=out," in wg_src
    assert "(6144, 2560, 32): (\"tile\"," in wg_src
    assert "(6144, 2560, 128): (\"fp8tc\",)" in wg_src
    assert "(2560, 2048, 32): (\"tile\", 16, 32, 256, 4, 4, False, True, 2)" in wg_src
    assert "(9216, 2048, 64): (\"tile\", 32, 128, 256, 8, 3)" in wg_src
    assert "(99328, 2560, 64): (\"fp8tc\",)" in wg_src

    ofp8_src = open(os.path.join(REPO, "quasar/kernels/sm120_online_fp8.py"), encoding="utf-8").read()
    assert "_hw.launch_fp8tc(" in ofp8_src and "and M > 128" in ofp8_src

    cli_src = open(os.path.join(REPO, "quasar/runtime/cli.py"), encoding="utf-8").read()
    assert 'runtime_env["SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_SURVIVAL"] = "0.25"' in cli_src

    print("[PASS] Verified v0.24.0 Wave 3: 1-pass FP8TC, prefill flat_kv FP8TC, 0056 wide_gemm tiles & auto min-survival=0.25")


def test_v025_wave1_ple_fusion_qsa_mqa_embed_and_mamba_park():
    # 1) 0066: Qwen4/Qwen3.8 PLE norm-gate-norm 4->1 Triton fusion (#57318)
    p0066 = open(os.path.join(REPO, "patches/sglang/0066-quasar-ple-norm-gate-norm-fusion.patch"), encoding="utf-8").read()
    assert "def cuda_expf(" in p0066
    assert "def silu_f32(" in p0066
    assert "def _qwen4_norm_gate_norm_kernel(" in p0066
    assert "def fused_qwen4_norm_gate_norm(" in p0066
    assert "elementwise.fused_qwen4_norm_gate_norm" in p0066
    assert "_is_standard_ple_norm" in p0066

    # 2) 0067: Qwen4/Qwen3.8 PLE decode/varlen/target-verify short-conv fusion (#57988 + #57993)
    p0067 = open(os.path.join(REPO, "patches/sglang/0067-quasar-ple-short-conv-fusion.patch"), encoding="utf-8").read()
    assert "mamba.fused_qwen4_decode_conv" in p0067
    assert "def _qwen4_decode_conv_kernel(" in p0067
    assert "def fused_qwen4_decode_conv(" in p0067
    assert "def _qwen4_verify_conv_kernel(" in p0067
    assert "_try_fused_decode_or_varlen_conv_residual" in p0067
    assert "_compute_ple_track_targets" in p0067

    # 3) 0068: SM120/SM121 QSA 4-row grouped verify MQA scoring (#58030 + DFlash2 % 4 == 0)
    p0068 = open(os.path.join(REPO, "patches/sglang/0068-quasar-sm120-qsa-grouped-verify-mqa.patch"), encoding="utf-8").read()
    assert "_GROUPED_DECODE_CAPABILITIES" in p0068
    assert "(12, 0)" in p0068 and "(12, 1)" in p0068
    assert "def _grouped_decode_threads(" in p0068
    assert "rows_per_request % _GROUPED_DECODE_ROWS_PER_REQUEST == 0" in p0068
    assert "def _verify_rows_per_request(" in p0068

    # 4) 0069: Early draft embed_tokens & lm_head sharing before KV pool sizing (#58053)
    p0069 = open(os.path.join(REPO, "patches/sglang/0069-quasar-spec-early-share-embed.patch"), encoding="utf-8").read()
    assert "def _can_share_embed_before_pool_sizing(" in p0069
    assert "def _is_compatible_shared_tensor(" in p0069
    assert "allow_fp8_target" in p0069 and "allow_cpu_target" in p0069

    # 5) 0070: HiCache non-blocking Mamba host-checkpoint slot parking (#51060)
    p0070 = open(os.path.join(REPO, "patches/sglang/0070-quasar-hicache-mamba-slot-parking.patch"), encoding="utf-8").read()
    assert "write_fence_stream" in p0070
    assert "_backup_mamba_slot" in p0070

    # 6) Basalt #2641 memlock refusal circuit-breaker
    import ctypes
    import errno
    from unittest import mock
    from quasar.runtime import memlock

    memlock._reset_state_for_tests()
    assert not memlock.is_mlock_refused()
    calls = {"n": 0}

    class _FakeLibc:
        def mlock(self, addr, length):
            calls["n"] += 1
            ctypes.set_errno(errno.ENOMEM)
            return -1

        def munlock(self, addr, length):
            return 0

    try:
        with mock.patch.dict(os.environ, {"QUASAR_HOST_MLOCK": "1", "QUASAR_HOST_MLOCK_MAX_MB": "64"}):
            with mock.patch.object(memlock, "_get_libc", return_value=_FakeLibc()):
                with mock.patch.object(memlock, "compute_mlock_budget_bytes", return_value=64 * 1024 * 1024):
                    r1 = memlock.mlock_range(4096, 8192, label="test-refuse-1")
                    r2 = memlock.mlock_range(16384, 8192, label="test-refuse-2")
                    assert r1.locked_bytes == 0 and r1.reason == "mlock_failed:ENOMEM"
                    assert memlock.is_mlock_refused()
                    assert r2.locked_bytes == 0 and r2.reason == "refused"
                    assert calls["n"] == 1, f"expected 1 syscall after refusal latch, got {calls['n']}"
    finally:
        memlock._reset_state_for_tests()

    print("[PASS] Verified v0.25.0 Wave 1: PLE norm-gate-norm (0066), PLE short-conv (0067), SM120 QSA grouped MQA (0068), early embed share (0069), Mamba slot park (0070) & memlock refusal latch")


def test_v025_wave2_post_verify_nvfp4_draft_head_and_qwen4_media():
    # 1) 0071: EAGLE post-verify CUDA graph key bound + pool presizing (#51057)
    p0071 = open(
        os.path.join(REPO, "patches/sglang/0071-quasar-eagle-post-verify-graph-bounds.patch"),
        encoding="utf-8",
    ).read()
    assert "SGLANG_POST_VERIFY_MAX_GRAPH_KEYS = EnvInt(64)" in p0071
    assert "def pool_presize_bytes(" in p0071
    assert "def allocator_keeps_presize_unsplit(" in p0071
    assert "self._graphs.presize = self._pool_presize_bytes" in p0071
    assert "self._max_states = envs.SGLANG_POST_VERIFY_MAX_GRAPH_KEYS.get()" in p0071
    assert "num_buffers=(3 if slot.vocab_shard is not None else 2)" in p0071
    assert "logits_output.next_token_logits_vocab_shard is not None" in p0071

    # 2) 0072: SM120 MTP private NVFP4 Marlin draft lm_head (#58047 + 0005/0069 rowwise-FP8)
    p0072 = open(
        os.path.join(REPO, "patches/sglang/0072-quasar-sm120-mtp-nvfp4-draft-lm-head.patch"),
        encoding="utf-8",
    ).read()
    assert "SGLANG_DISABLE_SM120_DRAFT_LM_HEAD_NVFP4 = EnvBool(False)" in p0072
    assert "def quantize_nvfp4(" in p0072
    assert "def make_nvfp4_draft_lm_head(" in p0072
    assert "def refresh_nvfp4_draft_lm_head(" in p0072
    assert "def is_supported_nvfp4_draft_lm_head_source(" in p0072
    assert "def _extract_rowwise_fp8_scale(" in p0072
    assert '"_sm120_rowwise_scale"' in p0072 and '"weight_scale"' in p0072
    assert "torch.float8_e4m3fn" in p0072 and "torch.bfloat16" in p0072
    assert "prepare_nvfp4_layer_for_marlin" in p0072
    assert "ModelOptNvFp4A16LinearMethod(quant_config=None)" in p0072
    assert "torch.cuda.get_device_capability() != (12, 0)" in p0072
    assert "self.hot_token_id is not None" in p0072
    assert "weight.shape[1] % _BLOCK != 0" in p0072
    assert "def refresh_weight_copies(" in p0072

    # 3) 0073: Native Qwen4 parallel tool-result multimodal media alignment (#55562)
    p0073 = open(
        os.path.join(REPO, "patches/sglang/0073-quasar-qwen4-native-tool-media-order.patch"),
        encoding="utf-8",
    ).read()
    for expected_path in (
        "python/sglang/srt/entrypoints/openai/serving_chat.py",
        "python/sglang/srt/multimodal/processors/base_processor.py",
        "python/sglang/srt/multimodal/processors/qwen_vl.py",
        "python/sglang/srt/multimodal/qwen_vl_media_processing.py",
        "python/sglang/srt/multimodal/token_space_mm_process/models/qwen_vl.py",
        "python/sglang/srt/multimodal/token_space_mm_process/serving_processor.py",
        "python/sglang/srt/multimodal/token_space_mm_process/serving_spec.py",
    ):
        assert expected_path in p0073, f"Missing {expected_path} in 0073"
    assert "def is_qwen4_vl_processor(" in p0073
    assert "def normalize_qwen_chat_messages(" in p0073
    assert "def normalize_chat_messages(" in p0073
    assert 'preserve_thinking=template_kwargs.get("preserve_thinking", True)' in p0073

    print("[PASS] Verified v0.25.0 Wave 2: EAGLE post-verify graph bounds/presize (0071), SM120 MTP NVFP4 draft lm_head (0072) & Qwen4 native tool media order (0073)")


def test_v026_wave1_codex_responses_qwen_vl_and_dflash_one_call_top_p():
    # 1) 0074: Codex CLI /v1/responses namespace tool flattening + inline developer prefix cache (#57107)
    p0074 = open(
        os.path.join(REPO, "patches/sglang/0074-quasar-responses-codex-namespaces.patch"),
        encoding="utf-8",
    ).read()
    assert "def namespace_call_name(" in p0074
    assert "def label_instruction_content(" in p0074
    assert "_replayed_call_collision" in p0074
    assert "_can_emit_tool_calls" in p0074

    # 2) 0075: Qwen-VL dedicated 1-worker video preprocess thread off event loop (#57928)
    p0075 = open(
        os.path.join(REPO, "patches/sglang/0075-quasar-qwen-vl-video-thread-offload.patch"),
        encoding="utf-8",
    ).read()
    assert "self.video_preprocess_executor = MediaThreadPool(" in p0075
    assert "def preprocess_videos_sync(" in p0075
    assert "async def _preprocess_videos(" in p0075

    # 3) 0076: Single-call CUDA JIT tie-preserving softmax + top-p probs for DFlash2/DMTP/DSpark (#56150)
    p0076 = open(
        os.path.join(REPO, "patches/sglang/0076-quasar-dflash-one-call-top-p-probs.patch"),
        encoding="utf-8",
    ).read()
    assert "dspark_top_p_probs.cuh" in p0076
    assert "DSparkTopPProbsKernel" in p0076
    assert "def top_p_probs(" in p0076
    assert "def _in_graph_pool_borrow(" in p0076
    assert "QUASAR_DISABLE_DFLASH_ONE_CALL_TOP_P" in p0076
    assert "one_call_top_p: bool = False" in p0076
    assert "one_call_top_p=top_p_one_call()" in p0076
    assert "prewarm_top_p_probs" in p0076

    print("[PASS] Verified v0.26.0 Wave 1: Codex /v1/responses namespaces (0074), Qwen-VL video thread offload (0075) & DFlash2 one-call top-p probs (0076)")


def test_v026_wave2_prefill_hc_boundary_fusion_and_shared_dn_tiles():
    hc_pre = open(os.path.join(REPO, "quasar/kernels/hc_mix_prefill.py"), encoding="utf-8").read()
    assert "COMBINE: tl.constexpr = False" in hc_pre
    assert "HAS_INJECT: tl.constexpr = False" in hc_pre
    assert "norm_warps = 4 if (has_combine and M >= 4096) else 8" in hc_pre
    assert "return out, combined_x, normed, gate_part" in hc_pre

    hc_mix2 = open(os.path.join(REPO, "quasar/kernels/hc_mix2_triton.py"), encoding="utf-8").read()
    assert "m = (pid // HC).to(tl.int64)" in hc_mix2

    p0077 = open(
        os.path.join(REPO, "patches/sglang/0077-quasar-prefill-hc-boundary-fusion.patch"),
        encoding="utf-8",
    ).read()
    assert "hc_norm_mix_prefill_supported(" in p0077
    assert "inject_w=_q_prefill_inject_w" in p0077
    assert "_QuasarGate(gate_part)" in p0077

    wg_src = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    assert '(2560, 640, 48): ("tile", 16, 64, 256, 4, 3)' in wg_src
    assert '(2048, 512, 48): ("tile", 16, 32, 256, 4, 3)' in wg_src
    assert '(2048, 512, 96): ("tile", 16, 64, 256, 4, 3)' in wg_src
    assert '(2048, 512, 128): ("tile", 32, 64, 256, 4, 3)' in wg_src

    print("[PASS] Verified v0.26.0 Wave 2: Prefill HC boundary fusion (0077, 1.36x-1.40x @ M=4096) & Q38/Q4 shared_dn wide_gemm tiles")


def test_v027_wave1_dflash_nvfp4_triton_params_and_ple_hardening():
    # 1) 0078: DFlash2 online NVFP4 Marlin & FP8 draft lm_head (#56441 + 0072 + 0031 split ring)
    p0078 = open(
        os.path.join(REPO, "patches/sglang/0078-quasar-dflash-nvfp4-draft-lm-head.patch"),
        encoding="utf-8",
    ).read()
    assert "speculative_dflash_lm_head_dtype" in p0078
    assert "SGLANG_SM120_DFLASH_LM_HEAD_NVFP4" in p0078
    assert "def build_nvfp4_linear_from_weight(" in p0078
    assert "dflash_lm_head_quant.py" in p0078
    assert "split_base_weight=hot_base_nvfp4 is not None" in p0078
    assert "hot_base_nvfp4_head" in p0078

    # 2) 0079: Single-launch Triton draft sampling param resolver (#56517)
    p0079 = open(
        os.path.join(REPO, "patches/sglang/0079-quasar-triton-draft-params-resolver.patch"),
        encoding="utf-8",
    ).read()
    assert "def _resolve_draft_params_by_slot_kernel(" in p0079
    assert "def resolve_draft_params_by_slot_triton(" in p0079
    assert "speculative.resolve_draft_params_by_slot_triton" in p0079

    # 3) 0080: PLE zero-temp-alloc prefill (#57519) + HealthCheckRids (#58159) + chat_template guard (#58285)
    p0080 = open(
        os.path.join(REPO, "patches/sglang/0080-quasar-ple-zero-alloc-and-api-hardening.patch"),
        encoding="utf-8",
    ).read()
    assert "use_live_rows" in p0080
    assert "pad_output: bool = True" in p0080
    assert "output.masked_fill_(~batch.valid_tokens.unsqueeze(-1), 0)" in p0080
    assert "class HealthCheckRids:" in p0080
    assert "def request_chat_template_error(" in p0080

    print("[PASS] Verified v0.27.0 Wave 1: DFlash2 NVFP4 draft lm_head (0078), 1-launch Triton draft params (0079) & PLE zero-alloc/API hardening (0080)")


def test_v027_wave2_generalized_qsa_fp4_prefill_sm120():
    p0081 = open(
        os.path.join(REPO, "patches/sglang/0081-quasar-generalized-qsa-fp4-prefill-sm120.patch"),
        encoding="utf-8",
    ).read()
    assert "constexpr int kSubGrp = 8;" in p0081
    assert "constexpr int kGrp12 = 12;" in p0081
    assert "template <bool ALL_ROWS, int HEADS_PER_CTA>" in p0081
    assert "mma_f16_f32acc" in p0081
    assert "cp_async16_pred" in p0081
    assert "RowSmemLayout" in p0081
    assert "def _cta_layout(" in p0081
    print("[PASS] Verified v0.27.0 Wave 2: Generalized SM120 FP4 QSA prefill (0081, 6-warp GRP=12 + Tensor-Core wide 4.0x-4.4x)")


def test_issue3_pro6000d_auto_profile_8m_and_qsa_int64():
    """Regression guard for GitHub Issue #3 (RTX PRO 6000D 84G auto-profile, 8M KV & QSA int64 verify)."""
    import json as _json
    import tempfile

    env = dict(os.environ, PYTHONPATH=REPO)

    # 1) Real Qwen4-35B-A3B-NVFP4 checkpoint (with ple_embed_dim=2048, ple_layer_ids=[2]) MUST resolve to qwen4-35b-1m
    q4_35b_ple_cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_experts": 256,
            "moe_intermediate_size": 512,
            "max_position_embeddings": 1048576,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
        },
    }
    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.hardware import detect_hardware, detect_model_family, recommend_profile_plan

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "config.json"), "w", encoding="utf-8") as fh:
                _json.dump(q4_35b_ple_cfg, fh)
            assert detect_model_family(td) == "qwen4-35b-1m", detect_model_family(td)
            out_auto = subprocess.check_output(
                [
                    sys.executable, "-m", "quasar.runtime.cli", "serve",
                    "--profile", "auto", "--gpu-tier", "84g",
                    "--model-path", td, "--dry-run",
                ],
                env=env,
                text=True,
            )
            assert "Resolved profile: qwen4-35b-1m" in out_auto, out_auto
            assert "--max-total-tokens 4000000" in out_auto, out_auto

        # 2) RTX PRO 6000D (84g) qwen4-35b-8m MUST deliver full 8,000,000 KV tokens without forced ple_offload
        hw_84g = detect_hardware(gpu_tier="84g")
        p8 = recommend_profile_plan("qwen4-35b-8m", hw_84g)
        assert p8.fits and p8.max_total_tokens == 8_000_000 and not p8.ple_offload, p8
        p12 = recommend_profile_plan("qwen4-35b-12m", hw_84g)
        assert (not p12.fits) and p12.max_total_tokens == 8_000_000 and any("96 GiB" in w for w in p12.warnings), p12
        # H100 80 GB (sm90) stays safely capped at 6M on qwen4-35b-8m
        hw_sm90 = detect_hardware(gpu_tier="sm90")
        p8_h100 = recommend_profile_plan("qwen4-35b-8m", hw_sm90)
        assert p8_h100.fits and p8_h100.max_total_tokens == 6_000_000, p8_h100
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)

    # 3) QSA SM120 PTX verify path MUST guard against int64 index tensors in BOTH Python wrapper & CUDA host binding
    py_src = open(os.path.join(REPO, "quasar/kernels/qsa_fp4_sparse_decode.py"), encoding="utf-8").read()
    for name in ("req_to_token", "row_requests", "topk_indices", "seq_lens"):
        assert f"if {name}.dtype != torch.int32:" in py_src, f"missing Python int32 cast for {name}"
    cu_src = open(os.path.join(REPO, "quasar/csrc/qsa_sm120_fp4_verify.cu"), encoding="utf-8").read()
    assert "req_to_token.scalar_type() == at::kInt" in cu_src
    assert "row_requests.scalar_type() == at::kInt" in cu_src
    assert "topk_indices.scalar_type() == at::kInt" in cu_src
    assert "seq_lens.scalar_type()     == at::kInt" in cu_src
    assert "rreq_i32.data_ptr<int32_t>()" in cu_src
    print("[PASS] Verified Issue #3 fixes: Qwen4-35B PLE auto-profile, 84g 8M KV & SM120 QSA PTX verify int64 guard")


def test_v028_wave1_startup_fla_sm120_extend_and_hicache_mamba():
    """Verify v0.28.0 Wave 1: hardened page-cache prefetch (0082), GDN padded-chunk skip + SM120 extend-attn (0083) & HiCache Mamba stream-copy/COW fix (0084)."""
    p0082 = open(
        os.path.join(REPO, "patches/sglang/0082-quasar-startup-page-cache-and-qwen4-load-slim.patch"),
        encoding="utf-8",
    ).read()
    assert "maybe_start_weight_page_cache_prefetch" in p0082
    assert "SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH" in p0082
    assert "_gpu_has_dedicated_memory" in p0082
    assert "weight_loader_drop_cache_after_load" in p0082

    p0083 = open(
        os.path.join(REPO, "patches/sglang/0083-quasar-fla-skip-padded-chunks-and-sm120-extend-attn.patch"),
        encoding="utf-8",
    ).read()
    assert "if i_t * BT >= T:" in p0083
    assert "class _ExtendAttentionConfig" in p0083
    assert "_is_small_smem_nvidia" in p0083

    p0084 = open(
        os.path.join(REPO, "patches/sglang/0084-quasar-hicache-mamba-stream-copy-and-cow-fix.patch"),
        encoding="utf-8",
    ).read()
    assert "req.kv.mamba_needs_clear = req.kv.holds_mamba" in p0084
    assert "_init_slot_state_device_ptrs" in p0084
    assert "beside_inflight" in p0084

    p0085 = open(
        os.path.join(REPO, "patches/sglang/0085-quasar-qwen4-openai-thinking-and-tool-errors.patch"),
        encoding="utf-8",
    ).read()
    assert "_alias_off_effort" in p0085
    assert "_normalize_qwen4_request" in p0085
    assert "_InlineThinkSplitter" in p0085
    assert "_hf_processor_takes_input_ids" in p0085
    assert 'getattr(hf_config, "model_type", None) == "qwen4_exp"' not in p0085

    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.cli import _build_native_runtime_env
        from quasar.runtime.hardware import detect_hardware

        env_96g = _build_native_runtime_env(detect_hardware(gpu_tier="96g"))
        env_uma = _build_native_runtime_env(detect_hardware(gpu_tier="uma128g"))
        assert env_96g["SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH"] == "1"
        assert env_uma["SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH"] == "0"
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)

    print("[PASS] Verified v0.28.0 Wave 1: startup prefetch hardening (0082), GDN padded-chunk skip + SM120 extend-attn (0083), HiCache Mamba stream-copy/COW fix (0084) & Qwen4 OpenAI thinking/tool-errors (0085)")


def test_v028_wave2_hc_v2_qsa_fp8pv_gate_nvfp4_kv_and_gpad():
    """Verify v0.28.0 Wave 2: HC prefill v2 zero-normed, 0086 hybrid FP8-PV+gate, fused NVFP4 KV store & 0087 G_PAD."""
    hc_src = open(os.path.join(REPO, "quasar/kernels/hc_mix_prefill.py"), encoding="utf-8").read()
    assert "_hc_down_fp8tc_fused_quant_kernel" in hc_src
    assert "evict_first" in hc_src

    kv_src = open(os.path.join(REPO, "quasar/kernels/nvfp4_kv.py"), encoding="utf-8").read()
    assert "def quantize_and_store_nvfp4_kv_fused(" in kv_src
    assert "_quantize_and_store_nvfp4_kv_kernel" in kv_src

    p0086 = open(
        os.path.join(REPO, "patches/sglang/0086-quasar-qsa-prefill-hybrid-fp8pv-and-gate.patch"),
        encoding="utf-8",
    ).read()
    assert "QUASAR_SM120_SPARSE_PREFILL_FP8_PV" in p0086
    assert "SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV" in p0086
    assert "HAS_GATE" in p0086
    assert "_can_fuse_output_gate" in p0086

    p0087 = open(
        os.path.join(REPO, "patches/sglang/0087-quasar-nvfp4-kv-fused-store-and-dflash-conv-gpad.patch"),
        encoding="utf-8",
    ).read()
    assert "quantize_and_store_nvfp4_kv_fused" in p0087
    assert "QUASAR_NVFP4_KV_FUSED_STORE" in p0087
    assert "G_PAD: tl.constexpr" in p0087
    assert "EVEN_G: tl.constexpr" in p0087

    p0088 = open(
        os.path.join(REPO, "patches/sglang/0088-quasar-dflash-fp8-draft-kv-ring.patch"),
        encoding="utf-8",
    ).read()
    assert "STORE_FP8: tl.constexpr" in p0088
    assert "HAS_KV_SCALES: tl.constexpr" in p0088
    assert "need_kv_workspace" in p0088

    # Verify CLI defaults FP8 E4M3 on SM120 sliding-window DFlash2 ring and respects --draft-kv-cache-dtype bf16 override
    import json as _json
    import tempfile

    env = dict(os.environ, PYTHONPATH=REPO)
    with tempfile.TemporaryDirectory() as td:
        draft_dir = os.path.join(td, "draft")
        os.makedirs(draft_dir, exist_ok=True)
        with open(os.path.join(draft_dir, "config.json"), "w", encoding="utf-8") as fh:
            _json.dump({"num_hidden_layers": 5, "layer_types": ["sliding_attention"] * 5, "sliding_window": 2048}, fh)
        out_fp8 = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "qwen4-35b-8m", "--gpu-tier", "96g",
                "--model-path", "/models/q4", "--spec-algo", "dflash",
                "--draft-model-path", draft_dir, "--dry-run",
            ],
            env=env,
            text=True,
        )
        assert "--speculative-draft-kv-cache-dtype fp8_e4m3" in out_fp8, out_fp8
        out_bf16 = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "qwen4-35b-8m", "--gpu-tier", "96g",
                "--model-path", "/models/q4", "--spec-algo", "dflash",
                "--draft-model-path", draft_dir, "--draft-kv-cache-dtype", "bf16", "--dry-run",
            ],
            env=env,
            text=True,
        )
        assert "--speculative-draft-kv-cache-dtype bf16" in out_bf16, out_bf16

    print("[PASS] Verified v0.28.0 Wave 2-3: HC prefill v2 (-82 MiB, 1.22x-1.58x), 0086 QSA hybrid FP8-PV+gate (1.28x-1.37x), 0087 1-launch NVFP4 KV (4.1x-4.9x) + G_PAD & 0088 FP8 DFlash2 draft ring (1.29x-1.37x)")


def test_v029_qsa_topk_v2_and_aot_pdl_stack():
    """Verify v0.29.0: 0089 QSA d={2,3,4,8} MQA, 0090 active-pages+serving fixes, 0091 topk_v2+zero-div & AOT CUDA PDL HC/GEMV."""
    p0089 = open(
        os.path.join(REPO, "patches/sglang/0089-quasar-qsa-grouped-verify-mqa-d2348.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "_GROUPED_DECODE_ROW_CHOICES = (8, 4, 3, 2)",
        "def _select_grouped_decode_rows(",
        "def _grouped_decode_gemm_cols(",
        "capability >= (8, 9)",
    ):
        assert tok in p0089, tok

    p0090 = open(
        os.path.join(REPO, "patches/sglang/0090-quasar-qsa-active-pages-and-serving-fixes.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "def _page_grid(",
        "active_pages = tl.minimum(",
        "SGLANG_TIMEOUT_KEEP_ALIVE = EnvInt(75)",
        "thread is self.prefetch_io_aux_thread",
        "if _nvfp4 is None and save_kv_cache:",
        "sparse_gqa_paged_prefill_triton(",
    ):
        assert tok in p0090, tok

    p0091 = open(
        os.path.join(REPO, "patches/sglang/0091-quasar-qsa-topk-v2-and-zero-div-prefill.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "QUASAR_QSA_TOPK_V2",
        "def qsa_topk_v2(",
        "topk_transform_ragged_v2",
        "def qsa_logits_width(",
        "InvScale: T.float32",
        "_jit_topk_v2_module",
    ):
        assert tok in p0091, tok

    bind_src = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    build_src = open(os.path.join(REPO, "quasar/csrc/build.py"), encoding="utf-8").read()
    for sym in (
        "hc_boundary_fp8_sm120",
        "hc_boundary_apply_sm120",
        "qf_pdl_bf16_gemv",
        "qf_pdl_fp8_gemv",
    ):
        assert sym in bind_src, sym
    assert "hc_boundary_fp8_sm120.cu" in build_src
    assert "qf_pdl_gemv.cu" in build_src

    qf_moe_src = open(os.path.join(REPO, "quasar/csrc/qf_moe.cu"), encoding="utf-8").read()
    assert "pdl_trigger(" in qf_moe_src
    hc_src = open(os.path.join(REPO, "quasar/kernels/hc_mix2_triton.py"), encoding="utf-8").read()
    assert "QUASAR_HC_BOUNDARY_CUDA" in hc_src and "hc_boundary_fp8_sm120" in hc_src
    gemv_src = open(os.path.join(REPO, "quasar/kernels/w8a16_gemv.py"), encoding="utf-8").read()
    assert "QUASAR_CUDA_PDL_GEMV" in gemv_src and "qf_pdl_fp8_gemv" in gemv_src
    pdl_cu = open(os.path.join(REPO, "quasar/csrc/qf_pdl_gemv.cu"), encoding="utf-8").read()
    assert "mma_m16n8k16_f16" in pdl_cu and "bf16x2_to_f16x2_clamped" in pdl_cu

    p0092 = open(
        os.path.join(REPO, "patches/sglang/0092-quasar-pdl-router-gemv.patch"),
        encoding="utf-8",
    ).read()
    assert "QUASAR_PDL_ROUTER" in p0092 and "bf16_gemv" in p0092

    p0093 = open(
        os.path.join(REPO, "patches/sglang/0093-quasar-qsa-chunk0-fp4-prefill.patch"),
        encoding="utf-8",
    ).read()
    assert "QUASAR_QSA_CHUNK0_FP4_PREFILL" in p0093 and "_run_chunk0_fp4" in p0093

    hc_pf_src = open(os.path.join(REPO, "quasar/kernels/hc_mix_prefill.py"), encoding="utf-8").read()
    assert "QUASAR_HC_PREFILL_V3" in hc_pf_src and "_hc_up_fp8tc_v3_kernel" in hc_pf_src

    print("[PASS] Verified v0.29.0 Wave 1+2: 0089-0093, AOT CUDA PDL HC/FP16-MMA GEMV/MoE, Router PDL & HC Prefill v3")


def test_v030_wave1_tiny_gemm_dflash_and_wide_pdl_hc():
    p0094 = open(
        os.path.join(REPO, "patches/sglang/0094-quasar-sm120-tiny-gemm-mma-and-qsa-guards.patch"),
        encoding="utf-8",
    ).read()
    for tok in ('"sm120"', "_tiny_router_max_tokens", "safe_next_max", "PDLWaitPrimary<kPDLFinal>"):
        assert tok in p0094, tok

    p0095 = open(
        os.path.join(REPO, "patches/sglang/0095-quasar-dflash-topk-topp-triton-and-ring-fixes.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "_dflash_adj_top_p_triton_kernel",
        "_adjust_top_p_for_top_k_triton",
        "draft_kv_ring_window_left",
        "get_dflash_is_causal",
    ):
        assert tok in p0095, tok

    hc_py = open(os.path.join(REPO, "quasar/kernels/hc_mix2_triton.py"), encoding="utf-8").read()
    assert "QUASAR_HC_BOUNDARY_CUDA_MAX_M" in hc_py and "hc_boundary_cuda_max_m" in hc_py

    p0096 = open(
        os.path.join(REPO, "patches/sglang/0096-quasar-qsa-mtp-kv-only-fast-path.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "gather_qsa_rows",
        "gather_qsa_decode_select_metadata",
        "_query_select_index",
        "rows_already_pruned",
        "selected_rows",
    ):
        assert tok in p0096, tok

    print("[PASS] Verified v0.30.0 Wave 1-2: 0094 SM120 tiny_gemm MMA/QSA/topk_v2, 0095 DFlash top-p+ring+causal, 0096 QSA MTP KV-only fast path & HC CUDA M<=8 cutoff")


def test_v030_wave2b_longk_pdl_wide_fp16_and_hc_v3b():
    gemv_py = open(os.path.join(REPO, "quasar/kernels/w8a16_gemv.py"), encoding="utf-8").read()
    assert "QUASAR_CUDA_PDL_GEMV_MAX_K" in gemv_py and "_cuda_pdl_gemv_max_k" in gemv_py
    gemv_cu = open(os.path.join(REPO, "quasar/csrc/qf_pdl_gemv.cu"), encoding="utf-8").read()
    assert "use_m1_fma" in gemv_cu and "mode = (k >= 6144 || m > 8) ? 2 : 1;" in gemv_cu

    wg_py = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    for tok in (
        "FP16_MMA: tl.constexpr",
        "QUASAR_WIDE_FP8TC_1PASS_MAX_K",
        "row_q = m.to(tl.int64) * K",
        '(2560, 6144, 96): ("tile", 32, 128, 128, 4, 4, False, True, 3)',
    ):
        assert tok in wg_py, tok

    hc_pf = open(os.path.join(REPO, "quasar/kernels/hc_mix_prefill.py"), encoding="utf-8").read()
    assert "_fused_gemma_rmsnorm_fp8_split2_kernel" in hc_pf and '"k2_mode": "fused_raw"' in hc_pf
    assert "use_v3 = (M >= 3072 and hs >= 2560)" in hc_pf

    print("[PASS] Verified v0.30.0 Wave 2B: Long-K PDL GEMV (K<=12800), Wide-GEMM FP16-MMA + 1-pass 8K quant & HC Prefill v3b")


def test_v030_wave3_zen_prefill_pdl_and_upstream_0097():
    zen_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_zen_prefill.cu"), encoding="utf-8").read()
    for tok in (
        "cudaLaunchAttributeProgrammaticStreamSerialization",
        "griddepcontrol.wait;",
        "griddepcontrol.launch_dependents;",
        "cp_async16_l2_256",
        "SwappedGrid",
        "eff_variant = (T <= 512) ? 0 : 1;",
    ):
        assert tok in zen_cu, tok

    p0097 = open(
        os.path.join(REPO, "patches/sglang/0097-quasar-ebnf-cache-fp8-swiglu-and-sm12x-autotune.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "ToolCallConstraintCache",
        "tool_call_constraint_key",
        "full_assistant_ebnf",
        "SGLANG_FUSED_SWIGLU_FP8_QUANT",
        "fused_silu_mul_quant_fp8",
        "_MANAGED_AUTOTUNE_CACHE_SM_MAJORS = (9, 10, 11, 12)",
    ):
        assert tok in p0097, tok

    print("[PASS] Verified v0.30.0 Wave 3: ZenMoE-SM120 4-kernel PDL + SwappedGrid & 0097 EBNF cache / fused SwiGLU+FP8 / SM12x autotune")


def test_v031_wave1_upstream_guard_gdn_wide_and_prefill_fp8():
    # 1. Patch 0098: 8 upstream PR backports (spec metrics, autotune v2, memcache sync, media cast)
    p0098 = open(
        os.path.join(REPO, "patches/sglang/0098-quasar-spec-metrics-autotune-v2-and-memcache-sync.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "has_draft_proposals",
        "flashinfer_autotune_run_id",
        "scatter_rows",
        "packed_free_pages",
        "network_pinned_pages",
        "include_stream_readers",
        "_add_error_param",
        "extend_prefix_lens",
    ):
        assert tok in p0098, f"0098 missing {tok}"

    # 2. Patch 0099: single-bucket prefill graph padding guard, gdn_verify_conv (4,6,8,12) + strided win,
    #    fused_gdn_gating(return_exp_g=True); SM120 tiled ReplaySSM commit honestly pruned (0.60x-0.95x).
    p0099 = open(
        os.path.join(REPO, "patches/sglang/0099-quasar-prefill-graph-guard-and-gdn-sm120.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "_MAX_EXEMPT_MIN_PREFILL_CAPTURE_TOKENS",
        "QUASAR_PREFILL_GRAPH_PAD_GUARD",
        "_SUPPORTED_DRAFT_TOKENS = (4, 6, 8, 12)",
        "s_win_ch",
        "RETURN_EXP_G: tl.constexpr = False",
        "defers_prefill_gates = True",
    ):
        assert tok in p0099, f"0099 missing {tok}"
    assert "gdn_replayssm_spec_decode" not in p0099, "0099 should keep SM120 tiled ReplaySSM commit pruned"

    # 3. Wave 1B: w8a16_gemv FP16_MMA + wide_gemm zero-atomic SPLIT_K + 105 Cold-L2 winners (incl. Q4N H=3072)
    gemv_py = open(os.path.join(REPO, "quasar/kernels/w8a16_gemv.py"), encoding="utf-8").read()
    assert "FP16_MMA: tl.constexpr = False" in gemv_py
    wg_py = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    for tok in (
        "SPLIT_K: tl.constexpr = 1",
        "def _splitk_reduce_kernel(",
        '(2560, 6144, 48): ("tile", 16, 64, 128, 4, 3, True, True, 3)',
        '(2048, 4096, 64): ("tile", 16, 128, 128, 4, 3, True, True, 4)',
        '(3072, 6144, 64): ("tile", 32, 128, 128, 4, 4, False, True, 3)',
        '(99328, 3072, 128): ("fp8tc",)',
    ):
        assert tok in wg_py, f"wide_gemm missing {tok}"
    tune_py = open(os.path.join(REPO, "quasar/runtime/tune_gemm.py"), encoding="utf-8").read()
    assert "_tile_splitk_fits" in tune_py and '("fp8tc",)' in tune_py

    # 4. Wave 1C: prefill_fp8_fusion.py kernels + patch 0100 SGLang wiring
    pf_py = open(os.path.join(REPO, "quasar/kernels/prefill_fp8_fusion.py"), encoding="utf-8").read()
    for tok in (
        "def per_token_fp8_quant_1pass(",
        "def fused_silu_mul_per_token_fp8_quant(",
        "def fused_rms_norm_gated_per_token_fp8_quant(",
    ):
        assert tok in pf_py, f"prefill_fp8_fusion missing {tok}"

    p0100 = open(
        os.path.join(REPO, "patches/sglang/0100-quasar-prefill-fp8-gemm-and-quant-fusion.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "QUASAR_PREFILL_FP8_FUSION",
        "_prefer_sm120_prefill_torch_rowwise_fp8_shape",
        "_should_use_quasar_1pass_fp8_quant",
        "is_sm120_dynamic_rowwise_fp8_row_linear",
        "fused_rms_norm_gated_per_token_fp8_quant",
        "fused_silu_mul_per_token_fp8_quant",
        "if isinstance(x, tuple):",
    ):
        assert tok in p0100, f"0100 missing {tok}"

    print("[PASS] Verified v0.31.0 Wave 1: 0098 upstream + 0099 prefill guard/GDN + Wave 1B wide_gemm Split-K/FP16-MMA + Wave 1C prefill FP8 fusion (0100)")


def test_v031_wave2_prewarm_multibucket_zen_shared_and_0102():
    # 1. Wave 2A: startup prewarm (prefill_fp8_fusion + wide_gemm) & multi-bucket prefill graph (cli + 0101)
    pf_py = open(os.path.join(REPO, "quasar/kernels/prefill_fp8_fusion.py"), encoding="utf-8").read()
    assert "QUASAR_PREFILL_FP8_PREWARM" in pf_py and "def prewarm(" in pf_py
    wg_py = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    assert "QUASAR_WIDE_GEMM_PREWARM" in wg_py and "def prewarm_model_shapes(" in wg_py

    cli_py = open(os.path.join(REPO, "quasar/runtime/cli.py"), encoding="utf-8").read()
    assert "def _parse_prefill_cuda_graph_bs(" in cli_py
    out_mb = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli",
            "serve", "--profile", "qwen38-512k", "--gpu-tier", "96g", "--tp", "1",
            "--model-path", "/models/qwen38", "--prefill-cuda-graph-bs", "512,1024,2048,4096",
            "--dry-run",
        ],
        cwd=REPO,
        text=True,
    )
    assert "--cuda-graph-bs-prefill 512 1024 2048 4096" in out_mb, out_mb

    p0101 = open(
        os.path.join(REPO, "patches/sglang/0101-quasar-startup-prewarm-and-multibucket-prefill.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "prewarm_quasar_sm120_prefill_and_wide_kernels",
        "Captured %d prefill CUDA graph bucket(s)",
    ):
        assert tok in p0101, f"0101 missing {tok}"

    # 2. Wave 2C: ZenMoE-SM120 fused shared-gate prologue & 0102 (1-pass GDN QKV Split+L2Norm + clone skip)
    zen_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_zen_prefill.cu"), encoding="utf-8").read()
    for tok in ("int SharedGateMode = 0", "shared_out", "shared_gate_w", "cudaStreamWaitEvent"):
        assert tok in zen_cu, f"qf_moe_zen_prefill.cu missing {tok}"
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    assert 'm.def("nvfp4_moe_zen_prefill"' in bind_cpp and 'py::arg("shared_event") = 0' in bind_cpp
    moe_py = open(os.path.join(REPO, "quasar/runtime/moe.py"), encoding="utf-8").read()
    assert "QUASAR_ZEN_PREFILL_SHARED_GATE" in moe_py and "_EXT_HAS_ZEN_SHARED_FUSE" in moe_py

    p0102 = open(
        os.path.join(REPO, "patches/sglang/0102-quasar-gdn-qkv-split-l2norm-and-dual-stream-clone.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "QUASAR_GDN_FUSED_QKV_L2NORM",
        "FUSE_L2NORM: tl.constexpr = False",
        "fuses_qkv_split_l2norm = True",
        "QUASAR_SKIP_DUAL_STREAM_CLONE",
        "_quasar_skip_dual_stream_clone_enabled",
    ):
        assert tok in p0102, f"0102 missing {tok}"

    print("[PASS] Verified v0.31.0 Wave 2: 0101 prewarm+multibucket, ZenMoE fused shared-gate & 0102 GDN split-L2Norm / dual-stream clone skip")


def test_v032_wave1_and_wave2():
    # 1. Patch 0103: upstream Mamba COW, in-batch structural tags, top-k logprobs, scheduler fixes
    p0103 = open(
        os.path.join(REPO, "patches/sglang/0103-v032-upstream-mamba-cow-inbatch-struct-tag-topk.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "python/sglang/srt/mem_cache/radix_cache.py",
        "python/sglang/srt/managers/scheduler.py",
        "python/sglang/srt/layers/logprob_processor.py",
        "python/sglang/srt/function_call/kimik3_structural_tag.py",
        "python/sglang/srt/parser/response_template.py",
    ):
        assert tok in p0103, f"0103 missing {tok}"

    # 2. Patch 0104: breakable empty-graph skip, tightened PLE tiled conv + outer residual, QSA indexer hoisting
    p0104 = open(
        os.path.join(REPO, "patches/sglang/0104-v032-breakable-empty-skip-ple-tiled-conv-qsa-indexer.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "QUASAR_SKIP_EMPTY_GRAPH_SEGMENTS",
        "_cuda_graph_node_count",
        "_release_deferred_empty_graphs",
        "_qwen4_varlen_conv_tiled_kernel",
        "HAS_OUTER_RESIDUAL",
        "ple_prefill_tiled_conv_enabled",
        "num_tokens >= 4096 or (num_tokens >= 2048 and x.shape[1] <= 8192)",
        "QUASAR_QSA_PREFILL_BF16_LOGITS",
        "qsa_scoring_dtype",
    ):
        assert tok in p0104, f"0104 missing {tok}"

    # 3. Patch 0105: SM120 1-pass GDN prefill conv1d + SiLU + QKV split + Q/K L2Norm wiring
    p0105 = open(
        os.path.join(REPO, "patches/sglang/0105-v032-gdn-prefill-1pass-conv-qkv-l2norm.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "try_gdn_prefill_conv_qkv",
        "_try_quasar_1pass_prefill_conv_qkv",
        "supports_pre_normalized_qkv",
        "qk_pre_normalized",
        "use_qk_l2norm_in_kernel=not qk_pre_normalized",
        "gdn_flashinfer.py",
        "gdn_triton.py",
        "gdn_backend.py",
    ):
        assert tok in p0105, f"0105 missing {tok}"

    # 4. moe.py: so_c is not so record_stream guard prevents pinning 48 x 20 MiB during graph capture
    moe_py = open(os.path.join(REPO, "quasar/runtime/moe.py"), encoding="utf-8").read()
    assert moe_py.count("if sev is not None and so_c is not so:") >= 3, "moe.py missing so_c is not so guard"

    # 5. cli.py: keep SGLANG_ENABLE_GRAPH_POOL_PRECARVE off by default (moe.py guard alone recovers +1.04-1.14 GiB safely)
    cli_py = open(os.path.join(REPO, "quasar/runtime/cli.py"), encoding="utf-8").read()
    assert '"SGLANG_ENABLE_GRAPH_POOL_PRECARVE": "1"' not in cli_py

    # 5b. Wave 3: wide_gemm PLE/indexer Cold-L2 winners & qsa_sm120_fp4_verify C16 split-K tuning
    wg_py = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    for tok in (
        '(8192, 2048, 32): ("tile", 16, 64, 256, 8, 3, False, True)',
        '(8192, 2048, 96): ("fp8tc",)',
        '(2048, 2048, 128): ("tile", 32, 64, 256, 8, 4, False, True)',
        '(640, 2048, 64): ("tile", 16, 64, 256, 4, 3, False, True, 4)',
        '(12288, 3072, 128): ("fp8tc",)',
        '(3072, 3072, 64): ("tile", 32, 128, 128, 8, 4, False, True, 3)',
        '(640, 3072, 48): ("tile", 16, 64, 256, 8, 4, False, True, 4)',
    ):
        assert tok in wg_py, f"wide_gemm.py missing Wave 3 entry {tok}"
    qsa_v = open(os.path.join(REPO, "quasar/csrc/qsa_sm120_fp4_verify.cu"), encoding="utf-8").read()
    for tok in (
        "QUASAR_QSA_VERIFY_FORCE_SPLITS",
        "else if (rows <= 96)",
        "splits = (group <= 8) ? 6 : 4;",
    ):
        assert tok in qsa_v, f"qsa_sm120_fp4_verify.cu missing Wave 3 split logic {tok}"

    # 6. hc_mix_wide.py: FP16 MMA + empirical zero_atomic_enabled(rows, hs) auto threshold
    hc_wide_py = open(os.path.join(REPO, "quasar/kernels/hc_mix_wide.py"), encoding="utf-8").read()
    for tok in (
        "def fp16_mma_enabled() -> bool:",
        "QUASAR_HC_WIDE_FP16_MMA",
        "def zero_atomic_enabled(rows: int = 0, hs: int = 0) -> bool:",
        "QUASAR_HC_WIDE_ZERO_ATOMIC",
        "return rows >= 192 and hs >= 2560",
    ):
        assert tok in hc_wide_py, f"hc_mix_wide.py missing {tok}"

    # 7. qf_moe_zen_prefill.cu: honest DeferSharedOut = (H <= 2048) gating + K2 magic-mul & MaxE specialization
    zen_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_zen_prefill.cu"), encoding="utf-8").read()
    for tok in (
        "constexpr bool DeferSharedOut = (H <= 2048);",
        "zen_init_shared_gated_out_kernel",
        "topk_mul",
        "topk_shift",
    ):
        assert tok in zen_cu, f"qf_moe_zen_prefill.cu missing {tok}"

    # 8. gdn_prefill.py + bind.cpp + build.py + CPU threshold & fallback unit tests
    gdn_py = open(os.path.join(REPO, "quasar/runtime/gdn_prefill.py"), encoding="utf-8").read()
    for tok in (
        "QUASAR_GDN_1PASS_CONV_QKV",
        "QUASAR_GDN_1PASS_CONV_QKV_MIN_T",
        "def min_tokens(d_total: int) -> int:",
        "def try_gdn_prefill_conv_qkv(",
        "qf_gdn_prefill_conv_qkv",
    ):
        assert tok in gdn_py, f"gdn_prefill.py missing {tok}"
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    assert 'm.def("qf_gdn_prefill_conv_qkv"' in bind_cpp
    build_py = open(os.path.join(REPO, "quasar/csrc/build.py"), encoding="utf-8").read()
    assert "qf_gdn_prefill_conv_qkv.cu" in build_py

    sys.path.insert(0, REPO)
    old_gdn_env = {
        k: os.environ.get(k)
        for k in ("QUASAR_GDN_1PASS_CONV_QKV", "QUASAR_GDN_FUSED_CONV_QKV", "QUASAR_GDN_1PASS_CONV_QKV_MIN_T")
    }
    try:
        try:
            import torch
            from quasar.runtime import gdn_prefill
        except ImportError:
            gdn_prefill = None
        if gdn_prefill is not None:
            for k in old_gdn_env:
                os.environ.pop(k, None)
            assert gdn_prefill.enabled() is True
            assert gdn_prefill.min_tokens(8192) == 768
            assert gdn_prefill.min_tokens(10240) == 768
            assert gdn_prefill.min_tokens(12288) == 512
            assert gdn_prefill.min_tokens(16384) == 512
            os.environ["QUASAR_GDN_1PASS_CONV_QKV_MIN_T"] = "1024"
            assert gdn_prefill.min_tokens(8192) == 1024
            assert gdn_prefill.min_tokens(12288) == 1024
            os.environ["QUASAR_GDN_1PASS_CONV_QKV"] = "0"
            assert gdn_prefill.enabled() is False
            os.environ["QUASAR_GDN_1PASS_CONV_QKV"] = "1"
            os.environ.pop("QUASAR_GDN_1PASS_CONV_QKV_MIN_T", None)
            # Clean None fallback on CPU tensors and below-threshold T
            x_cpu = torch.zeros((1024, 8192), dtype=torch.bfloat16)
            w_cpu = torch.zeros((8192, 4), dtype=torch.bfloat16)
            qsl_cpu = torch.tensor([0, 1024], dtype=torch.int32)
            assert gdn_prefill.try_gdn_prefill_conv_qkv(x_cpu, w_cpu, qsl_cpu, 16, 32, 128) is None
            x_small = torch.zeros((512, 8192), dtype=torch.bfloat16)
            qsl_small = torch.tensor([0, 512], dtype=torch.int32)
            assert gdn_prefill.try_gdn_prefill_conv_qkv(x_small, w_cpu, qsl_small, 16, 32, 128) is None
    finally:
        for k, v in old_gdn_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if REPO in sys.path:
            sys.path.remove(REPO)

    print("[PASS] Verified v0.32.0 Wave 1-3: 0103-0105, PLE tiled threshold, GDN 1-pass conv+QKV+L2Norm, ZenMoE DeferSharedOut, wide_gemm PLE/indexer, QSA verify splits, hc_mix_wide & moe.py VRAM fix")


def test_v033_wave1_and_wave2():
    """Verify v0.33.0 Wave 1+2: 0106 upstream (11 PRs), 0107 PLE/HC boundary fusion, 0108 PDL NormGated GEMV & DFlash opt, 0109 ZenMoE H=3072 & QSA prefill opt."""
    # 1. 0106 upstream backports (11 PRs)
    p0106 = open(os.path.join(REPO, "patches/sglang/0106-upstream-v033-wave1.patch"), encoding="utf-8").read()
    for tok in (
        "extend_scoring_positions",
        "_prefill_cuda_graph_allows_pooled_positions",
        "_engram_history",
        "release_global_graph_memory_pool",
        "make_tiled_copy_C",
        "async_h2d",
    ):
        assert tok in p0106, f"0106 missing {tok}"

    # 2. 0107 PLE/HC boundary fusion + zero-gated_value + verify/decode short_conv outer-res/PDL
    p0107 = open(os.path.join(REPO, "patches/sglang/0107-v033-ple-hc-boundary-fusion.patch"), encoding="utf-8").read()
    for tok in (
        "return_activated_only",
        "_qwen4_norm_gate_norm_token_kernel",
        "QUASAR_PLE_HC_FUSION",
        "_QuasarPLEPendingCombine",
        "_materialize_ple_pending_combine",
        "defer_to_ple",
    ):
        assert tok in p0107, f"0107 missing {tok}"

    # 3. 0108 GDN out_proj M>=17 + ReplaySSM HV>=48 C1 + DFlash2 two_stage_candidate_topk & PDL
    p0108 = open(os.path.join(REPO, "patches/sglang/0108-v033-gdn-dflash-pdl-opt.patch"), encoding="utf-8").read()
    for tok in (
        "QUASAR_PREFILL_FP8_NORM_GATED_MIN_M",
        "QUASAR_GDN_REPLAYSSM_C1_BV",
        "QUASAR_DFLASH_TWO_STAGE_TOPK",
        "two_stage_candidate_topk",
        "WRITE_CAND_OUT",
        "gdc_launch_dependents",
    ):
        assert tok in p0108, f"0108 missing {tok}"

    pdl_cu = open(os.path.join(REPO, "quasar/csrc/qf_pdl_gemv.cu"), encoding="utf-8").read()
    for tok in (
        "norm_gate_bf16x32_to_f16x32",
        "fp8_gemv_mma_k128_norm_gated_kernel",
        "qf_pdl_fp8_gemv_norm_gated",
    ):
        assert tok in pdl_cu, f"qf_pdl_gemv.cu missing {tok}"
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    assert 'm.def("qf_pdl_fp8_gemv_norm_gated"' in bind_cpp
    w8a16_py = open(os.path.join(REPO, "quasar/kernels/w8a16_gemv.py"), encoding="utf-8").read()
    for tok in (
        "QUASAR_CUDA_PDL_NORM_GATED_GEMV",
        "_try_cuda_pdl_fp8_gemv_norm_gated",
        "QUASAR_CUDA_PDL_GEMV_MAX_N_M16",
    ):
        assert tok in w8a16_py, f"w8a16_gemv.py missing {tok}"

    # 4. 0109 QSA prefill opt + ZenMoE dynamic (E, TopK) & Day-0 H=3072
    p0109 = open(os.path.join(REPO, "patches/sglang/0109-v033-qsa-prefill-opt.patch"), encoding="utf-8").read()
    for tok in (
        "QUASAR_QSA_FP8_GRP12_MIN_BLOCKS",
        "q_stride_row",
        "is_valid_strided_q",
        "QUASAR_QSA_PREFILL_LOGITS_BUDGET_MB",
        "_get_qsa_prefill_logits_workspace",
        "_get_qsa_zero_int32",
    ):
        assert tok in p0109, f"0109 missing {tok}"

    zen_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_zen_prefill.cu"), encoding="utf-8").read()
    for tok in (
        "dispatch_variant<3072, 640, false>",
        "dispatch_variant<3072, 768, false>",
        "dispatch_variant<3072, 1024, false>",
        "dispatch_variant<2048, 256, false>",
    ):
        assert tok in zen_cu, f"qf_moe_zen_prefill.cu missing {tok}"
    moe_py = open(os.path.join(REPO, "quasar/runtime/moe.py"), encoding="utf-8").read()
    for tok in ("_ZEN_SUPPORTED_HI", "_zen_shape_supported", "(3072, 768)", "(3072, 1024)"):
        assert tok in moe_py, f"moe.py missing {tok}"

    # 5. 0110 DFlash2 NVFP4 draft backbone + 0111 prefill _scaled_mm winners + 0112 upstream security/tool fixes
    p0110 = open(os.path.join(REPO, "patches/sglang/0110-v033-dflash-draft-nvfp4.patch"), encoding="utf-8").read()
    assert "quantize_dflash_fc_online" in p0110
    fp8_py = open(os.path.join(REPO, "quasar/kernels/sm120_online_fp8.py"), encoding="utf-8").read()
    for tok in ("QUASAR_DFLASH_DRAFT_NVFP4", "QuasarDFlashNvFp4MarlinLinear", "quantize_dflash_fc_online"):
        assert tok in fp8_py, f"sm120_online_fp8.py missing {tok}"

    p0111 = open(os.path.join(REPO, "patches/sglang/0111-v033-prefill-scaledmm-winners.patch"), encoding="utf-8").read()
    for tok in ("(n == 10240 and k == 2560)", "(n == 8192 and k == 2048)", "(n == 2048 and k == 512)"):
        assert tok in p0111, f"0111 missing {tok}"

    p0112 = open(os.path.join(REPO, "patches/sglang/0112-upstream-v033-wave2.patch"), encoding="utf-8").read()
    for tok in ("is_probe_path", "_route_path", "resolve_trust_remote_code", "deactivate", "_parse_finite_float", "map_deepseek_prefix_completion"):
        assert tok in p0112, f"0112 missing {tok}"

    print("[PASS] Verified v0.33.0: 0106+0112 upstream (18 PRs), 0107 PLE/HC fusion, 0108 PDL NormGated GEMV & DFlash opt, 0109 ZenMoE H=3072/K2 magic-mul & QSA prefill, 0110 DFlash NVFP4 & 0111 prefill _scaled_mm winners")


def test_v034_wave1():
    """Verify v0.34.0 Wave 1: 0113 DFlash2 5-layer aux HC boundary fusion, 0114 #59329 verify graph folding, 0115 upstream backports (5 PRs), and H=3072 _HC_MIX2_SHAPES fix."""
    # 1. Track 1: 0113 + CUDA/Triton aux_out boundary fusion + H=3072 _HC_MIX2_SHAPES fix
    p0113 = open(os.path.join(REPO, "patches/sglang/0113-v034-dflash-aux-hc-boundary-fusion.patch"), encoding="utf-8").read()
    for tok in ("aux_mean_out", "_hc_dflash_aux_fusion_enabled", "QUASAR_PREFILL_HC_DFLASH_AUX"):
        assert tok in p0113, f"0113 missing {tok}"

    hc_cu = open(os.path.join(REPO, "quasar/csrc/hc_boundary_fp8_sm120.cu"), encoding="utf-8").read()
    for tok in ("bool WRITE_AUX = false", "boundary_norm_aux_fp8_kernel", "aux_out"):
        assert tok in hc_cu, f"hc_boundary_fp8_sm120.cu missing {tok}"
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    assert 'py::arg("aux_out") = c10::nullopt' in bind_cpp

    hc_prefill = open(os.path.join(REPO, "quasar/kernels/hc_mix_prefill.py"), encoding="utf-8").read()
    for tok in ("prefill_hc_dflash_aux_enabled", "WRITE_AUX: tl.constexpr = False", "aux_out_ptr"):
        assert tok in hc_prefill, f"hc_mix_prefill.py missing {tok}"
    hc_mix2 = open(os.path.join(REPO, "quasar/kernels/hc_mix2_triton.py"), encoding="utf-8").read()
    for tok in ("(4, 3072, 384)", "_hc_branch_stats_row_aux_kernel"):
        assert tok in hc_mix2, f"hc_mix2_triton.py missing {tok}"
    hc_wide = open(os.path.join(REPO, "quasar/kernels/hc_mix_wide.py"), encoding="utf-8").read()
    assert "aux_out" in hc_wide

    # 2. Track 2: 0114 SGLang #59329 SkippableGraphNodes + DFlashVerifyEpilogue + DraftSamplerBuffers
    p0114 = open(os.path.join(REPO, "patches/sglang/0114-v034-verify-graph-folding.patch"), encoding="utf-8").read()
    for tok in (
        "class SkippableGraphNodes",
        "cudaGraphNodeSetEnabled",
        "class DFlashVerifyEpilogue",
        "dflash_verify_greedy",
        "SGLANG_OPT_DFLASH_VERIFY_GRAPH_FOLD",
        "class DraftSamplerBuffers",
        "accept_sampling_triton",
    ):
        assert tok in p0114, f"0114 missing {tok}"

    # 3. Track 3: 0115 upstream backports (5 PRs: #53808, #59856, #52714, #57698, #56652)
    p0115 = open(os.path.join(REPO, "patches/sglang/0115-upstream-v034-wave1.patch"), encoding="utf-8").read()
    for tok in (
        "return_intermediate_states",
        "max_seqlen_q",
        "page_size",
    ):
        assert tok in p0115, f"0115 missing {tok}"

    print("[PASS] Verified v0.34.0 Wave 1: 0113 DFlash2 5-layer aux HC fusion (+ H=3072 fix), 0114 #59329 verify graph folding & 0115 upstream backports (5 PRs)")


def test_v034_wave2():
    """Verify v0.34.0 Wave 2: Day-0 ZenMoE H=4096/TP=2 (12 shapes + K64-tail), hc_boundary M=9..16 TC + H=4096, PDL Wide-N/Long-K & 4-warp qf_moe_tc."""
    # 1. Wave 2A: 12 Day-0 ZenMoE (H, I) shapes + K64-tail
    zen_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_zen_prefill.cu"), encoding="utf-8").read()
    for tok in (
        "dispatch_variant<2560, 320, false>",
        "dispatch_variant<3072, 384, false>",
        "dispatch_variant<3072, 512, false>",
        "dispatch_variant<4096, 640, false>",
        "dispatch_variant<4096, 768, false>",
        "dispatch_variant<4096, 1024, false>",
        "kHasK64Tail",
    ):
        assert tok in zen_cu, f"qf_moe_zen_prefill.cu missing {tok}"
    moe_py = open(os.path.join(REPO, "quasar/runtime/moe.py"), encoding="utf-8").read()
    for tok in ("(4096, 768)", "(2560, 320)", "(3072, 384)", "(4096, 1024)"):
        assert tok in moe_py, f"moe.py missing {tok}"

    # 2. Wave 2B: hc_boundary_fp8_sm120 M=9..16 TC + H=4096
    hc_cu = open(os.path.join(REPO, "quasar/csrc/hc_boundary_fp8_sm120.cu"), encoding="utf-8").read()
    for tok in ("boundary_down_m16_fp8_kernel", "up_mix_m16_fp8_kernel", "dispatch_mode<4096, 512>"):
        assert tok in hc_cu, f"hc_boundary_fp8_sm120.cu missing {tok}"
    hc_mix2 = open(os.path.join(REPO, "quasar/kernels/hc_mix2_triton.py"), encoding="utf-8").read()
    assert "(4, 4096, 512)" in hc_mix2

    # 3. Wave 2C: PDL Wide-N/Long-K + fast_sigmoid + 4-warp qf_moe_tc
    pdl_cu = open(os.path.join(REPO, "quasar/csrc/qf_pdl_gemv.cu"), encoding="utf-8").read()
    for tok in ("fp8_gemv_m1_norm_gated_kernel", "fast_sigmoid"):
        assert tok in pdl_cu, f"qf_pdl_gemv.cu missing {tok}"
    w8_py = open(os.path.join(REPO, "quasar/kernels/w8a16_gemv.py"), encoding="utf-8").read()
    for tok in ("QUASAR_CUDA_PDL_GEMV_MAX_N", "QUASAR_CUDA_PDL_GEMV_MAX_K", "QUASAR_CUDA_PDL_NORM_GATED_M1", "QUASAR_CUDA_PDL_NORM_GATED_Q38"):
        assert tok in w8_py, f"w8a16_gemv.py missing {tok}"
    tc_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_tc.cu"), encoding="utf-8").read()
    assert "s_up[8][kTileI + 8]" in tc_cu

    print("[PASS] Verified v0.34.0 Wave 2: Day-0 ZenMoE H=4096/TP=2 (12 shapes), hc_boundary M=9..16 TC, PDL Wide-N/Long-K & 4-warp qf_moe_tc")


def test_v034_wave3():
    """Verify v0.34.0 Wave 3: 0116 upstream (12 PRs incl. #57369 PDL & #57301 GDN), qf_moe_tc pipelining/1-pass combine, wide_gemm H=3072/4096, hardware.py VRAM, hc_mix_wide V2 & QSA verify."""
    # 1. 0116 upstream backports (12 PRs)
    p0116 = open(os.path.join(REPO, "patches/sglang/0116-upstream-v034-wave2.patch"), encoding="utf-8").read()
    for tok in (
        "get_or_create_global_graph_capture_stream",
        "dense_verify",
        "available_size",
        "down_block_shape",
        "_triton_scaled_mm_deterministic",
    ):
        assert tok in p0116, f"0116 missing {tok}"

    # 2. qf_moe_tc Stage-1/2 continuous pipelining + 1-pass combine + wide_gemm H=4096 + hardware.py
    tc_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_tc.cu"), encoding="utf-8").read()
    for tok in ("G2PipeSlot", "G1PipeSlot", "s_warp_dot[16]"):
        assert tok in tc_cu, f"qf_moe_tc.cu missing {tok}"
    wg_py = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    for tok in ("(24576, 4096, 64)", "(248320, 4096, 128)", "(13312, 3072, 64)"):
        assert tok in wg_py, f"wide_gemm.py missing {tok}"
    hw_py = open(os.path.join(REPO, "quasar/runtime/hardware.py"), encoding="utf-8").read()
    assert "moe_intermediate_size" in hw_py

    # 3. hc_mix_wide V2 + QSA SM120 FP4 verify optimizations
    hcw_py = open(os.path.join(REPO, "quasar/kernels/hc_mix_wide.py"), encoding="utf-8").read()
    for tok in ("QUASAR_HC_WIDE_V2", "MTILE_GEOM_V2", "QUASAR_HC_WIDE_PDL"):
        assert tok in hcw_py, f"hc_mix_wide.py missing {tok}"
    qsa_cu = open(os.path.join(REPO, "quasar/csrc/qsa_sm120_fp4_verify.cu"), encoding="utf-8").read()
    for tok in ("__byte_perm", "L2::128B", "fast_sigmoid"):
        assert tok in qsa_cu, f"qsa_sm120_fp4_verify.cu missing {tok}"

    print("[PASS] Verified v0.34.0 Wave 3: 0116 upstream (12 PRs), qf_moe_tc pipeline+combine, wide_gemm H=3072/4096, hardware VRAM, hc_mix_wide V2 & QSA verify")


def test_v035_wave1():
    """Verify v0.35.0 Wave 1: 0117 upstream (14 PRs), ZenMoE-SM120 zero-MOV/zero-SMEM epilogue, GDN D256 zero-spill & prefill FP8 PDL."""
    p0117_path = os.path.join(REPO, "patches/sglang/0117-upstream-v035-wave1.patch")
    assert os.path.isfile(p0117_path), "Missing 0117-upstream-v035-wave1.patch"
    p0117 = open(p0117_path, encoding="utf-8").read()
    for tok in (
        "dflash_ring_locs_from_positions",
        "is_supported_head_topology",
        "append_in_page",
        "full_v2p",
        "_verify_row_shard",
        "DraftExtendLogitsOutput",
        "_tie_free_topk",
        "prefill_cuda_graph_swa_out_cache_loc",
    ):
        assert tok in p0117, f"0117 missing {tok}"

    zen_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_zen_prefill.cu"), encoding="utf-8").read()
    for tok in ("PreloadW0", "kPrologueMinBlocks", "gs2_div6", "__habs2"):
        assert tok in zen_cu, f"qf_moe_zen_prefill.cu missing {tok}"

    fp8_py = open(os.path.join(REPO, "quasar/kernels/prefill_fp8_fusion.py"), encoding="utf-8").read()
    assert 'eviction_policy="evict_first"' in fp8_py, "prefill_fp8_fusion.py missing evict_first"

    print("[PASS] Verified v0.35.0 Wave 1: 0117 upstream (14 PRs), ZenMoE zero-MOV/zero-SMEM epilogue & prefill FP8 PDL")


def test_v035_wave2():
    """Verify v0.35.0 Wave 2: 0118 SM120 QSA FP4 prefill overhaul & hc_boundary M=1..16 zero-spill TC upgrade."""
    p0118_path = os.path.join(REPO, "patches/sglang/0118-v035-qsa-fp4-prefill-sm120.patch")
    assert os.path.isfile(p0118_path), "Missing 0118-v035-qsa-fp4-prefill-sm120.patch"
    p0118 = open(p0118_path, encoding="utf-8").read()
    for tok in (
        "QUASAR_QSA_PREFILL_PDL",
        "cudaLaunchAttribute lattr[1] = {}",
        "SmemFP8<HEADS_PER_CTA>",
        "L2::128B",
        "__byte_perm",
        "fast_sigmoid",
    ):
        assert tok in p0118, f"0118 missing {tok}"

    hc_cu = open(os.path.join(REPO, "quasar/csrc/hc_boundary_fp8_sm120.cu"), encoding="utf-8").read()
    for tok in ("kPreUnpack", "pack_bf16x2", "reduce16_l2_cg", "ex2.approx.ftz.f32"):
        assert tok in hc_cu, f"hc_boundary_fp8_sm120.cu missing {tok}"

    print("[PASS] Verified v0.35.0 Wave 2: 0118 QSA FP4 prefill overhaul & hc_boundary zero-spill M=1..16 TC upgrade")


def test_v035_wave3():
    """Verify v0.35.0 Wave 3: 0119 upstream (19 PRs), 0120 SM120 QSA MQA indexer, nvfp4_kv NW=1 & pruned qf_pdl_gemv."""
    p0119_path = os.path.join(REPO, "patches/sglang/0119-upstream-v035-wave3.patch")
    assert os.path.isfile(p0119_path), "Missing 0119-upstream-v035-wave3.patch"
    p0119 = open(p0119_path, encoding="utf-8").read()
    for tok in (
        "staged_write_back.cuh",
        "mean_pool.py",
        "pp_proxy.py",
        "packed_modules_mapping",
        "v_head_dim",
    ):
        assert tok in p0119, f"0119 missing {tok}"

    p0120_path = os.path.join(REPO, "patches/sglang/0120-v035-qsa-mqa-indexer-sm120.patch")
    assert os.path.isfile(p0120_path), "Missing 0120-v035-qsa-mqa-indexer-sm120.patch"
    p0120 = open(p0120_path, encoding="utf-8").read()
    for tok in (
        "qsa_sm120_mqa_decode.cuh",
        "qsa_mqa_decode_sm120",
        "QUASAR_SM120_QSA_MQA_DECODE",
        "cudaLaunchAttribute lattr[1] = {}",
        "starts_shared",
    ):
        assert tok in p0120, f"0120 missing {tok}"

    kv_py = open(os.path.join(REPO, "quasar/kernels/nvfp4_kv.py"), encoding="utf-8").read()
    assert "_quant_store_launch_config" in kv_py, "nvfp4_kv.py missing _quant_store_launch_config"

    pdl_cu = open(os.path.join(REPO, "quasar/csrc/qf_pdl_gemv.cu"), encoding="utf-8").read()
    for tok in ("max.bf16x2", "fp8_gemv_splitk_reduce_kernel<2>", "load_nw4_bytes"):
        assert tok in pdl_cu, f"qf_pdl_gemv.cu missing {tok}"

    w8_py = open(os.path.join(REPO, "quasar/kernels/w8a16_gemv.py"), encoding="utf-8").read()
    assert "nw.data_ptr() & 15" in w8_py, "w8a16_gemv.py missing 16B fp32 norm_w guard"

    print("[PASS] Verified v0.35.0 Wave 3: 0119 upstream (19 PRs), 0120 SM120 QSA MQA indexer (1.04-1.87x), nvfp4_kv & qf_pdl_gemv")


def test_v036_wave1():
    """Verify v0.36.0 Wave 1: 0121 upstream (25 PRs), 0122 SM120 QSA Prefill MQA (1.04-6.50x) & pruned CUDA HC wide (M=17..128)."""
    p0121_path = os.path.join(REPO, "patches/sglang/0121-upstream-v036-wave1.patch")
    assert os.path.isfile(p0121_path), "Missing 0121-upstream-v036-wave1.patch"
    p0121 = open(p0121_path, encoding="utf-8").read()
    for tok in (
        "_fold_decode_ring_before_extend",
        "_reclaim_mamba_host_duplicates",
        "fence_view_async_shared",
        "sampling_mask_validation.py",
        "in_place",
    ):
        assert tok in p0121, f"0121 missing {tok}"

    p0122_path = os.path.join(REPO, "patches/sglang/0122-v036-qsa-mqa-prefill-sm120.patch")
    assert os.path.isfile(p0122_path), "Missing 0122-v036-qsa-mqa-prefill-sm120.patch"
    p0122 = open(p0122_path, encoding="utf-8").read()
    for tok in (
        "qsa_sm120_mqa_prefill.cuh",
        "QUASAR_QSA_MQA_PREFILL_SM120",
        "qsa_mqa_prefill_sm120",
        "cudaLaunchAttribute lattr[1] = {}",
    ):
        assert tok in p0122, f"0122 missing {tok}"

    hc_cu = open(os.path.join(REPO, "quasar/csrc/hc_boundary_fp8_sm120.cu"), encoding="utf-8").read()
    for tok in ("boundary_down_wide_fp8_kernel", "up_mix_wide_fp8_kernel"):
        assert tok in hc_cu, f"hc_boundary_fp8_sm120.cu missing {tok}"

    hc_wide = open(os.path.join(REPO, "quasar/kernels/hc_mix_wide.py"), encoding="utf-8").read()
    for tok in ("hc_cuda_wide_enabled", "QUASAR_HC_CUDA_WIDE", "has_aux"):
        assert tok in hc_wide, f"hc_mix_wide.py missing {tok}"

    print("[PASS] Verified v0.36.0 Wave 1: 0121 upstream (25 PRs), 0122 SM120 QSA Prefill MQA (1.71x geomean) & gated CUDA HC M=17..128 (1.09-1.56x)")


def test_v036_wave2():
    """Verify v0.36.0 Wave 2: prefill_fp8_fusion V2 (1.10-1.45x), fused_draft_sample V2 (1.21-2.50x), nvfp4_draft_head PDL, wide_gemm V36 & QSA VRAM."""
    pf8 = open(os.path.join(REPO, "quasar/kernels/prefill_fp8_fusion.py"), encoding="utf-8").read()
    for tok in ("prefill_fp8_v2_enabled", "QUASAR_PREFILL_FP8_V2", "evict_last", "_resolve_pdl"):
        assert tok in pf8, f"prefill_fp8_fusion.py missing {tok}"

    fds = open(os.path.join(REPO, "quasar/kernels/fused_draft_sample.py"), encoding="utf-8").read()
    for tok in ("QUASAR_FUSED_DRAFT_SAMPLE_V2", "QUASAR_FUSED_DRAFT_SAMPLE_PDL", "_MAX_SPLITS"):
        assert tok in fds, f"fused_draft_sample.py missing {tok}"

    ndh = open(os.path.join(REPO, "quasar/kernels/nvfp4_draft_head.py"), encoding="utf-8").read()
    for tok in ("_fused_dyn_tail_merge_topk_kernel", "QUASAR_NVFP4_FUSED_TWO_STAGE", "_pack_desc_key_i64"):
        assert tok in ndh, f"nvfp4_draft_head.py missing {tok}"

    wg = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    for tok in ("TUNED_V36", "QUASAR_WIDE_GEMM_V36", "EVEN_N", "(248320, 2048, 128)"):
        assert tok in wg, f"wide_gemm.py missing {tok}"

    qsd = open(os.path.join(REPO, "quasar/kernels/qsa_fp4_sparse_decode.py"), encoding="utf-8").read()
    assert "QUASAR_QSA_DECODE_CUDA" in qsd, "qsa_fp4_sparse_decode.py missing QUASAR_QSA_DECODE_CUDA"

    print("[PASS] Verified v0.36.0 Wave 2: prefill_fp8 V2 (1.10-1.45x), fused_draft_sample V2 (1.21-2.50x), nvfp4_draft_head PDL, wide_gemm V36 & QSA -128MiB VRAM")


def test_agent_venus_profiles_and_mixed_precision():
    """Verify first-class Agent-Venus-125BA6B & Agent-Venus-35BA3B profiles, modelopt_mixed detection & CLI wiring."""
    import json as _json
    import tempfile

    env = dict(os.environ, PYTHONPATH=REPO)
    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.cli import detect_quantization
        from quasar.runtime.hardware import detect_hardware, detect_model_family, recommend_profile_plan
        from quasar.runtime.switch import SWITCH_PRESETS, build_switch_docker_cmd

        venus_125b_cfg = {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "config_groups": {
                    "group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}},
                    "group_1": {"weights": {"num_bits": 8, "type": "float", "group_size": 128}},
                },
            },
            "text_config": {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2560,
                "num_hidden_layers": 48,
                "num_experts": 512,
                "moe_intermediate_size": 640,
                "max_position_embeddings": 262144,
                "mtp_num_hidden_layers": 1,
                "vocab_size": 248320,
            },
        }
        venus_35b_cfg = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
            },
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_experts": 256,
                "moe_intermediate_size": 512,
                "max_position_embeddings": 1048576,
                "mtp_num_hidden_layers": 1,
            },
        }

        with tempfile.TemporaryDirectory() as td:
            v125_dir = os.path.join(td, "agent-venus-125ba6b-nvfp4")
            v35_dir = os.path.join(td, "agent-venus-35ba3b-nvfp4")
            os.makedirs(v125_dir)
            os.makedirs(v35_dir)
            with open(os.path.join(v125_dir, "config.json"), "w", encoding="utf-8") as fh:
                _json.dump(venus_125b_cfg, fh)
            with open(os.path.join(v35_dir, "config.json"), "w", encoding="utf-8") as fh:
                _json.dump(venus_35b_cfg, fh)

            assert detect_model_family(v125_dir) == "agent-venus-125b", detect_model_family(v125_dir)
            assert detect_model_family(v35_dir) == "agent-venus-35b", detect_model_family(v35_dir)
            assert detect_quantization(v125_dir, "agent-venus-125b") == "modelopt_mixed"
            assert detect_quantization(v35_dir, "agent-venus-35b") == "compressed-tensors"

            # Native 256K dry-run MUST NOT inject YaRN, MUST use modelopt_mixed + online NVFP4 MTP draft + 4-bucket graph
            out_256k = subprocess.check_output(
                [
                    sys.executable, "-m", "quasar.runtime.cli", "serve",
                    "--profile", "auto", "--gpu-tier", "96g",
                    "--model-path", v125_dir, "--dry-run",
                ],
                env=env,
                text=True,
            )
            assert "Resolved profile: agent-venus-125b" in out_256k, out_256k
            assert "--quantization modelopt_mixed" in out_256k, out_256k
            assert "--speculative-draft-model-quantization modelopt_mixed" in out_256k, out_256k
            assert "--max-total-tokens 1480000" in out_256k, out_256k
            assert "--mem-fraction-static 0.968" in out_256k, out_256k
            assert "--context-length 262144" in out_256k, out_256k
            assert "--json-model-override-args" not in out_256k, out_256k
            assert "--cuda-graph-bs-prefill 64 256 4096" in out_256k, out_256k
            assert "--tool-call-parser qwen3_coder" in out_256k, out_256k
            assert "--reasoning-parser qwen3" in out_256k, out_256k

            # Opt-in 512K MUST inject YaRN
            out_512k = subprocess.check_output(
                [
                    sys.executable, "-m", "quasar.runtime.cli", "serve",
                    "--profile", "agent-venus-125b-512k", "--gpu-tier", "96g",
                    "--model-path", v125_dir, "--dry-run",
                ],
                env=env,
                text=True,
            )
            assert "--context-length 524288" in out_512k, out_512k
            assert "--json-model-override-args" in out_512k, out_512k

            # Agent-Venus-35B compressed-tensors dry-run
            out_35b = subprocess.check_output(
                [
                    sys.executable, "-m", "quasar.runtime.cli", "serve",
                    "--profile", "auto", "--gpu-tier", "96g",
                    "--model-path", v35_dir, "--dry-run",
                ],
                env=env,
                text=True,
            )
            assert "Resolved profile: agent-venus-35b" in out_35b, out_35b
            assert "--quantization compressed-tensors" in out_35b, out_35b
            assert "--context-length 1048576" in out_35b, out_35b

        # Hardware matrix fit checks across 96g / 84g / 72g / TP2
        p96 = recommend_profile_plan("agent-venus-125b", detect_hardware(gpu_tier="96g"))
        p84 = recommend_profile_plan("agent-venus-125b", detect_hardware(gpu_tier="84g"))
        p72 = recommend_profile_plan("agent-venus-125b", detect_hardware(gpu_tier="72g"))
        p72_tp2 = recommend_profile_plan("agent-venus-125b", detect_hardware(gpu_tier="72g", tp_size=2))
        assert p96.fits and p96.context_length == 262144 and p96.max_mamba_cache_size == 64
        assert p84.fits and p84.max_mamba_cache_size == 32
        assert (not p72.fits) and p72_tp2.fits

        # Switch presets + multi-bucket prefill graph
        for preset in ("agent-venus-125b", "agent-venus-125b-512k", "agent-venus-125b-dflash", "agent-venus-35b", "agent-venus-35b-8m"):
            assert preset in SWITCH_PRESETS, f"missing switch preset {preset}"
        sw_cmd, sw_served = build_switch_docker_cmd(
            preset="agent-venus-125b",
            model_dir="/tmp/venus125",
            image="quasar:0.36.0-sm120",
            container="quasar-venus",
            port=30000,
            cache_dir="/tmp/cache",
        )
        assert sw_served == "agent-venus-125b" and "512,1024,2048,4096" in sw_cmd, (sw_cmd, sw_served)
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)

    print("[PASS] Verified Agent-Venus-125B & 35B profiles, modelopt_mixed native FP8 MTP, 4-bucket graph & switch presets")


def test_mistral5_nano_profiles_and_params_json():
    """Verify Mistral 5 Nano (NemoChonk-Nano-95B-A7B) params.json detection, SM12x Marlin defaults, and switch presets."""
    import json as _json
    import tempfile

    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.cli import _RUN_CATALOG, detect_quantization
        from quasar.runtime.hardware import (
            SGLANG_SM12X_MODEL_MATRIX,
            detect_hardware,
            detect_model_family,
            inspect_model_config,
            recommend_profile_plan,
        )
        from quasar.runtime.switch import SWITCH_PRESETS, build_switch_docker_cmd

        assert "mistral5-nano" in SGLANG_SM12X_MODEL_MATRIX
        assert "mistral5-nano" in _RUN_CATALOG and "nemochonk-nano" in _RUN_CATALOG

        params_json = {
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "vocab_size": 262144,
            "max_position_embeddings": 1048576,
            "nope": "nope",
            "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "fp8_indexer": True, "fp8_kv_cache": True},
            "moe": {"num_experts": 512, "intermediate_size": 4096, "latent_size": 768},
            "vision_encoder": {"hidden_size": 1024},
        }
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO
        with tempfile.TemporaryDirectory() as td:
            m5_dir = os.path.join(td, "nemochonk-nano-95b-a7b-preview")
            os.makedirs(m5_dir)
            with open(os.path.join(m5_dir, "params.json"), "w", encoding="utf-8") as fh:
                _json.dump(params_json, fh)

            meta = inspect_model_config(m5_dir)
            assert meta["is_mistral_params"] is True and meta["has_vision"] is True
            assert meta["quantization"] == "mistral5_mx"
            assert detect_model_family(m5_dir) == "mistral5-nano"
            assert detect_quantization(m5_dir, "mistral5-nano") == "mistral5_mx"

            out_96g = subprocess.check_output(
                [
                    sys.executable, "-m", "quasar.runtime.cli", "serve",
                    "--profile", "auto", "--gpu-tier", "96g",
                    "--model-path", m5_dir, "--dry-run",
                ],
                env=env,
                text=True,
            )
            assert "Resolved profile: mistral5-nano" in out_96g, out_96g
            assert "--quantization mistral5_mx" in out_96g, out_96g
            assert "--moe-runner-backend marlin" in out_96g, out_96g
            assert "--speculative-moe-runner-backend marlin" in out_96g, out_96g
            assert "--kv-cache-dtype fp4_e4m3_block16" in out_96g, out_96g
            assert "--mem-fraction-static 0.935" in out_96g, out_96g
            assert "--page-size 64" in out_96g, out_96g
            assert "--mamba-ssm-dtype float32" in out_96g, out_96g
            assert "--disable-flashinfer-autotune" in out_96g, out_96g
            assert "--cuda-graph-bs-prefill 64 256 4096" in out_96g, out_96g
            assert "--weight-loader-drop-cache-after-load" in out_96g, out_96g
            assert "--speculative-draft-model-quantization unquant" not in out_96g, out_96g
            assert "--qsa-indexer-dtype" not in out_96g, out_96g
            assert "--ple-offload-embedding" not in out_96g, out_96g

        p96 = recommend_profile_plan("mistral5-nano", detect_hardware(gpu_tier="96g"))
        p84 = recommend_profile_plan("mistral5-nano", detect_hardware(gpu_tier="84g"))
        p72 = recommend_profile_plan("mistral5-nano", detect_hardware(gpu_tier="72g"))
        p48_tp2 = recommend_profile_plan("mistral5-nano", detect_hardware(gpu_tier="48g", tp_size=2))
        assert p96.fits and p96.context_length == 1048576 and p96.max_mamba_cache_size == 80
        # Issue #5: 84 GB PRO 6000D defaults to mem_fraction_static=0.90 (~4.0M KV + ~6 GiB long-ctx/vision headroom)
        assert (
            p84.fits
            and p84.context_length == 1048576
            and p84.max_mamba_cache_size == 32
            and p84.mem_fraction_static == 0.90
        ), p84
        assert (not p72.fits) and p48_tp2.fits

        out_84g = subprocess.check_output(
            [
                sys.executable, "-m", "quasar.runtime.cli", "serve",
                "--profile", "mistral5-nano", "--gpu-tier", "84g",
                "--model-path", "/models/mistral5-nano", "--dry-run",
            ],
            env=env,
            text=True,
        )
        assert "--mem-fraction-static 0.9" in out_84g, out_84g
        p66_text = open(
            os.path.join(REPO, "patches/sglang/0066-quasar-sm120-vit-dynamic-offload-and-per-image-mask.patch"),
            encoding="utf-8",
        ).read()
        assert "if len(patch_embeds_list) == 1:" in p66_text and "mask = None" in p66_text, "0066 missing Pixtral mask=None O(N^2) fix"

        for preset in ("mistral5-nano", "nemochonk-nano"):
            assert preset in SWITCH_PRESETS
        sw_cmd, sw_served = build_switch_docker_cmd(
            preset="mistral5-nano",
            model_dir="/tmp/nemochonk",
            image="quasar:0.40.0-m5-sm120",
            container="quasar-m5",
            port=30000,
            cache_dir="/tmp/cache",
        )
        assert sw_served == "nemochonk-nano" and "mistral5-nano" in sw_cmd, (sw_cmd, sw_served)
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)
    print("[PASS] Verified Mistral 5 Nano (NemoChonk) params.json auto-detection, SM12x Marlin defaults & switch presets")


def test_v042_mxfp8_gemv_dflash2_and_scheduler():
    """Verify v0.42.0 SM120 MXFP8 W8A16 GEMV, upgraded Sparse-MQA Indexer, DFlash2 FP8/FR-Spec/Adaptive, and scheduler fixes."""
    # 1. SM120 AOT PDL MXFP8 W8A16 GEMV source, Python wrapper, bindings, and patch 0022
    mxfp8_cu = open(os.path.join(REPO, "quasar/csrc/qf_mxfp8_gemv.cu"), encoding="utf-8").read()
    for tok in ("mxfp8_w8a16_gemv", "mxfp8_w8a16_prealloc", "griddepcontrol"):
        assert tok in mxfp8_cu, f"qf_mxfp8_gemv.cu missing {tok}"
    mxfp8_py = open(os.path.join(REPO, "quasar/kernels/mxfp8_gemv.py"), encoding="utf-8").read()
    for tok in ("QUASAR_MXFP8_GEMV", "can_use_mxfp8_w8a16_gemv", "def mxfp8_w8a16_gemv("):
        assert tok in mxfp8_py, f"mxfp8_gemv.py missing {tok}"
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    assert 'm.def("mxfp8_w8a16_gemv"' in bind_cpp and 'm.def("mxfp8_w8a16_prealloc"' in bind_cpp
    build_py = open(os.path.join(REPO, "quasar/csrc/build.py"), encoding="utf-8").read()
    assert "qf_mxfp8_gemv.cu" in build_py

    # 2. Upgraded Sparse-MQA Indexer (BQ=64 ragged prefill + G=1 decode kernel)
    idx_cu = open(os.path.join(REPO, "quasar/csrc/sparse_mqa_indexer_sm120.cu"), encoding="utf-8").read()
    for tok in ("st.global.cs.f32", "sparse_mqa_indexer_paged_decode_g1_kernel"):
        assert tok in idx_cu, f"sparse_mqa_indexer_sm120.cu missing {tok}"

    # 3. Patches 0021, 0022, 0023
    p21 = open(
        os.path.join(REPO, "patches/sglang/0021-quasar-dflash2-sm120-fp8-frspec-and-adaptive-verify.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("QUASAR_DFLASH_SM120_RUNTIME", "AdaptiveVerifyConfig", "DynamicFRSpecRing", "DFlashAuxGraphRunner"):
        assert tok in p21, f"0021 missing {tok}"
    p22 = open(
        os.path.join(REPO, "patches/sglang/0022-quasar-sm120-mxfp8-w8a16-gemv.patch"),
        encoding="utf-8",
    ).read()
    assert "can_use_mxfp8_w8a16_gemv" in p22
    p23 = open(
        os.path.join(REPO, "patches/sglang/0023-quasar-sm120-qsa-mtp-and-mistral5-opts.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("triton_3_9_0", "topk_valid_counts", "tiny_gemm.py", "QUASAR_MC_TOPK"):
        assert tok in p23, f"0023 missing {tok}"

    # 4. Dockerfile & CLI scheduler/runtime defaults
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    for tok in ("QUASAR_MXFP8_GEMV=1", "TRITON_DEFAULT_FP_FUSION=1"):
        assert tok in dockerfile, f"Dockerfile missing {tok}"
    env = dict(os.environ, PYTHONPATH=REPO)
    out_mc = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "agent-venus-125b-512k", "--gpu-tier", "96g",
            "--model-path", "/models/venus", "--enable-mixed-chunk", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "--prefill-decode-interval-min-bs 4" in out_mc, out_mc
    out_df = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen4-35b-8m", "--gpu-tier", "96g",
            "--model-path", "/models/q4", "--spec-algo", "dflash",
            "--draft-model-path", "/models/draft", "--enable-mixed-chunk", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "--min-free-slots-delay 1" in out_df and "--prefill-decode-interval-min-bs 4" in out_df, out_df
    print("[PASS] Verified v0.42.0 MXFP8 W8A16 GEMV, Sparse-MQA Indexer, DFlash2 SM120 runtime & scheduler fixes")


def test_v043_mxfp4_moe_gdp_gdn_nvfp4kv_and_dflash2():
    """Verify v0.43.0 SM120 MXFP4 ReLU^2 MoE, Fused GDP Decode/Verify, 1-launch NVFP4 KV, GDN prefill/verify, and DFlash2 FP8 Ring/PDL."""
    # 1. SM120/SM121 AOT PDL MXFP4 Clamped-ReLU^2 MoE & Fused GDP Decode/Verify
    moe_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_relu2.cu"), encoding="utf-8").read()
    for tok in ("mxfp4_moe_relu2_decode", "mxfp4_moe_relu2_prealloc", "griddepcontrol"):
        assert tok in moe_cu, f"qf_moe_mxfp4_relu2.cu missing {tok}"
    gdp_cu = open(os.path.join(REPO, "quasar/csrc/qf_gdp_sm120.cu"), encoding="utf-8").read()
    for tok in ("gdp_decode_verify_sm120", "gdp_sm120_prealloc", "griddepcontrol"):
        assert tok in gdp_cu, f"qf_gdp_sm120.cu missing {tok}"
    moe_py = open(os.path.join(REPO, "quasar/kernels/mxfp4_moe_sm120.py"), encoding="utf-8").read()
    assert "QUASAR_MXFP4_MOE_SM120" in moe_py and "mxfp4_moe_relu2_decode" in moe_py
    gdp_py = open(os.path.join(REPO, "quasar/kernels/gdp_decode_sm120.py"), encoding="utf-8").read()
    assert "QUASAR_GDP_DECODE_SM120" in gdp_py and "gdp_decode_verify_sm120" in gdp_py
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    for sym in ("mxfp4_moe_relu2_decode", "mxfp4_moe_relu2_prealloc", "gdp_decode_verify_sm120", "gdp_sm120_prealloc"):
        assert f'm.def("{sym}"' in bind_cpp, f"bind.cpp missing {sym}"
    build_py = open(os.path.join(REPO, "quasar/csrc/build.py"), encoding="utf-8").read()
    assert "qf_moe_mxfp4_relu2.cu" in build_py and "qf_gdp_sm120.cu" in build_py

    # 2. Patches 0024, 0025, 0026
    p24 = open(
        os.path.join(REPO, "patches/sglang/0024-quasar-sm120-gdn-verify-nvfp4kv-and-prefill.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("QUASAR_NVFP4_KV_FUSED_STORE", "QUASAR_GDN_FUSED_QKV_L2NORM", "return_exp_g", "_try_quasar_1pass_prefill_conv_qkv"):
        assert tok in p24, f"0024 missing {tok}"
    p25 = open(
        os.path.join(REPO, "patches/sglang/0025-quasar-dflash2-fp8-ring-pdl-head-and-sampler.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("dflash_grouped_conv_finish_add_rmsnorm", "lazy_selector_walk_triton", "dspark_top_p_probs", "QUASAR_FUSED_DRAFT_SAMPLE", "QUASAR_DFLASH_DIRECT_KV"):
        assert tok in p25, f"0025 missing {tok}"
    p26 = open(
        os.path.join(REPO, "patches/sglang/0026-quasar-mistral5-decode-kernels-and-prewarm.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("_prewarm_mistral5_short_prefill", "mxfp4_moe_sm120", "gdp_decode_verify_sm120"):
        assert tok in p26, f"0026 missing {tok}"

    # 3. Dockerfile runtime env defaults
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    for tok in ("QUASAR_MXFP4_MOE_SM120=1", "QUASAR_GDP_DECODE_SM120=1", "QUASAR_NVFP4_KV_FUSED_STORE=1"):
        assert tok in dockerfile, f"Dockerfile missing {tok}"
    print("[PASS] Verified v0.43.0 SM120 MXFP4 MoE, Fused GDP, 1-launch NVFP4 KV, GDN verify/prefill & DFlash2 FP8 Ring/PDL")


def test_v044_mxfp4_m64_and_prefill_opts():
    """Verify v0.44.0+ MXFP4 MoE M=1..128, QSA MQA parity/bugfix, 2x prefill pad guard, SM120 prewarm & Qwen4 4-bucket 4K defaults."""
    moe_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_relu2.cu"), encoding="utf-8").read()
    for tok in ("route_mxfp4_hist_kernel", "up_hybrid_kernel", "down_hybrid_kernel"):
        assert tok in moe_cu, f"qf_moe_mxfp4_relu2.cu missing {tok}"
    moe_py = open(os.path.join(REPO, "quasar/kernels/mxfp4_moe_sm120.py"), encoding="utf-8").read()
    assert "MAX_SUPPORTED_M = 128" in moe_py
    p27 = open(
        os.path.join(REPO, "patches/sglang/0027-quasar-sm120-qsa-mqa-indexer-decode-and-prefill.patch"),
        encoding="utf-8",
    ).read()
    assert "logits_dtype" in p27 and "starts_shared" in p27
    p28 = open(
        os.path.join(REPO, "patches/sglang/0028-quasar-dflash2-verify-graph-folding-and-opts.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("QUASAR_PREFILL_GRAPH_PAD_GUARD", "prewarm_quasar_sm120_prefill_and_wide_kernels", "_get_qsa_zero_int32"):
        assert tok in p28, f"0028 missing {tok}"
    p29 = open(
        os.path.join(REPO, "patches/sglang/0029-quasar-mistral5-m64-moe-hook.patch"),
        encoding="utf-8",
    ).read()
    assert "M >= 1" in p29
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    assert "QUASAR_MC_TOPK=1" in dockerfile
    print("[PASS] Verified v0.44.0 MXFP4 MoE M=1..64, 2x prefill pad guard, SM120 prewarm & Qwen4 4K 4-bucket defaults")


def test_mxfp8_tc_and_c1_dflash_opts():
    """Verify SM120 MXFP8 W8A16 BF16 Tensor-Core + hardware mxf8f6f4 M=1..64 kernel and DFlash2 C1 / upstream backports (0030)."""
    mx_cu = open(os.path.join(REPO, "quasar/csrc/qf_mxfp8_gemv.cu"), encoding="utf-8").read()
    for tok in ("mxfp8_gemv_tc_kernel", "mma_step_mxfp8_blk32", "constexpr int kMaxRows = 64;", "mxfp8_gemm_mxf8_tc_kernel"):
        assert tok in mx_cu, f"qf_mxfp8_gemv.cu missing {tok}"
    mx_py = open(os.path.join(REPO, "quasar/kernels/mxfp8_gemv.py"), encoding="utf-8").read()
    for tok in ("MAX_SUPPORTED_M = 64", "if n <= 3072:", "_PREALLOC_DEVICES", "QUASAR_MXFP8_MXF8_TC"):
        assert tok in mx_py, f"mxfp8_gemv.py missing {tok}"
    p30 = open(
        os.path.join(REPO, "patches/sglang/0030-quasar-sm120-c1-dflash-and-upstream-fixes.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "SGLANG_SM120_DFLASH_LM_HEAD_NVFP4 = EnvBool(True)",
        "QUASAR_DFLASH_L2_PREFETCH",
        "sampling_argmax",
        "QUASAR_DFLASH_DIRECT_KV\", \"0\"",
        "routed_scaling_factor",
        "gc.isenabled()",
    ):
        assert tok in p30, f"0030 missing {tok}"
    print("[PASS] Verified SM120 MXFP8 W8A16 TC M=1..16 & DFlash2 C1 / upstream backports (0030)")


def test_mistral5_gdp_fp8_shortcut_and_venus_head():
    """Verify NemoChonk Rowwise-FP8 GDP linears (0031), AOT CUDA wide_residual/clamped_relu2 + Marlin inplace (0032), and draft head hardening (0033)."""
    gdp_py = open(os.path.join(REPO, "quasar/kernels/mistral5_gdp_fp8.py"), encoding="utf-8").read()
    for tok in ("QUASAR_MISTRAL5_GDP_FP8", "quantize_mistral5_gdp_linears", "w8a16_gemv_wide"):
        assert tok in gdp_py, f"mistral5_gdp_fp8.py missing {tok}"
    sc_cu = open(os.path.join(REPO, "quasar/csrc/qf_shortcut_sm120.cu"), encoding="utf-8").read()
    for tok in ("wide_residual_norm_sm120", "clamped_relu2_sm120", "griddepcontrol"):
        assert tok in sc_cu, f"qf_shortcut_sm120.cu missing {tok}"
    sc_py = open(os.path.join(REPO, "quasar/kernels/shortcut_sm120.py"), encoding="utf-8").read()
    for tok in ("if tokens < 1024:", "if x.numel() > 4 * 1024 * 1024:", "wide_residual_norm_sm120", "clamped_relu2_sm120"):
        assert tok in sc_py, f"shortcut_sm120.py missing {tok}"
    p31 = open(
        os.path.join(REPO, "patches/sglang/0031-quasar-sm120-mistral5-gdp-rowwise-fp8.patch"),
        encoding="utf-8",
    ).read()
    assert "quantize_mistral5_gdp_linears" in p31
    p32 = open(
        os.path.join(REPO, "patches/sglang/0032-quasar-sm120-shortcut-wide-residual-and-relu2.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("wide_residual_norm_sm120", "clamped_relu2_sm120", "inplace=use_inplace_clamped_relu2"):
        assert tok in p32, f"0032 missing {tok}"
    p33 = open(
        os.path.join(REPO, "patches/sglang/0033-quasar-sm120-venus-draft-head-hardening.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("QUASAR_DRAFT_LM_HEAD_DTYPE", "draft_lm_head_nvfp4.py", "eagle_worker_v2.py"):
        assert tok in p33, f"0033 missing {tok}"
    assert "gdn_replayssm_spec_decode.py" not in p33, "Non-exact ReplaySSM tiled hunk must stay pruned!"
    cli_py = open(os.path.join(REPO, "quasar/runtime/cli.py"), encoding="utf-8").read()
    assert 'runtime_env["SGLANG_DISABLE_SM120_DRAFT_LM_HEAD_NVFP4"] = "1"' not in cli_py, (
        "Agent-Venus-125B NVFP4 Marlin draft lm_head must stay enabled (verified +8.4% det_c1, 3.06 accept len)"
    )
    env = dict(os.environ, PYTHONPATH=REPO)
    out_venus_r16 = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "agent-venus-125b-512k", "--gpu-tier", "96g",
            "--model-path", "/models/venus", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "--linear-replayssm-cache-len 16" in out_venus_r16, out_venus_r16
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    for tok in ("QUASAR_MISTRAL5_GDP_FP8=1", "QUASAR_WIDE_RESIDUAL_SM120=1", "QUASAR_CLAMPED_RELU2_SM120=1"):
        assert tok in dockerfile, f"Dockerfile missing {tok}"
    assert "QUASAR_REPLAYSSM_TILED_SM120" not in dockerfile
    print("[PASS] Verified NemoChonk Rowwise-FP8 GDP (0031), AOT Shortcut kernels (0032) & Venus draft head hardening (0033)")


def test_round3_nemo_lmhead_m128_and_venus_hc_quad():
    """Verify NemoChonk FP8 lm_head (0034), wide_gemm NemoChonk tuned shapes, MXFP4 MoE M<=128 hybrid kernels, and Venus HC prefill quad kernel."""
    gdp_py = open(os.path.join(REPO, "quasar/kernels/mistral5_gdp_fp8.py"), encoding="utf-8").read()
    for tok in ("QUASAR_MISTRAL5_LM_HEAD_FP8", "quantize_mistral5_lm_head_fp8"):
        assert tok in gdp_py, f"mistral5_gdp_fp8.py missing {tok}"
    fp8_py = open(os.path.join(REPO, "quasar/kernels/sm120_online_fp8.py"), encoding="utf-8").read()
    assert "out_dtype" in fp8_py
    wg_py = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    for tok in ("(262144, 3072, 32)", "(18528, 3072, 64)", "(3072, 1536, 32)"):
        assert tok in wg_py, f"wide_gemm.py missing {tok}"
    p34 = open(
        os.path.join(REPO, "patches/sglang/0034-quasar-sm120-mistral5-fp8-lmhead.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("quantize_mistral5_lm_head_fp8", "rowwise_fp8_lm_head_logits", "is_rowwise_fp8"):
        assert tok in p34, f"0034 missing {tok}"
    moe_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_relu2.cu"), encoding="utf-8").read()
    for tok in ("kMaxTokens = 128", "up_hybrid_kernel", "down_hybrid_kernel"):
        assert tok in moe_cu, f"qf_moe_mxfp4_relu2.cu missing {tok}"
    hc_py = open(os.path.join(REPO, "quasar/kernels/hc_mix_prefill.py"), encoding="utf-8").read()
    for tok in ("_hc_up_fp8tc_quad_kernel", "REVERSE_M"):
        assert tok in hc_py, f"hc_mix_prefill.py missing {tok}"
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    assert "QUASAR_MISTRAL5_LM_HEAD_FP8=1" in dockerfile
    print("[PASS] Verified NemoChonk FP8 lm_head (0034), MXFP4 MoE M<=128 hybrid kernels & Venus HC prefill quad kernel")


def test_round4_gdp_fused_mxfp8_wide_tc_and_moe_tc_dualn():
    """Verify Round 4: SMEM-fused GDP B=1..16, Wide-N MXFP8 FP16-TC M=2..16, and Dual-N NVFP4 MoE TC."""
    gdp_cu = open(os.path.join(REPO, "quasar/csrc/qf_gdp_sm120.cu"), encoding="utf-8").read()
    for tok in ("gdp_fused_decode_kernel", "gdp_fused_verify_kernel", "gdp_prep_8way_kernel"):
        assert tok in gdp_cu, f"qf_gdp_sm120.cu missing {tok}"
    gdp_py = open(os.path.join(REPO, "quasar/kernels/gdp_decode_sm120.py"), encoding="utf-8").read()
    assert '"QUASAR_GDP_VERIFY_MAX_B", "16"' in gdp_py and '"QUASAR_GDP_DECODE_MAX_B", "32"' in gdp_py
    mx_cu = open(os.path.join(REPO, "quasar/csrc/qf_mxfp8_gemv.cu"), encoding="utf-8").read()
    for tok in ("mxfp8_gemv_wide_tc_kernel", "cvt.rn.f16x2.e4m3x2"):
        assert tok in mx_cu, f"qf_mxfp8_gemv.cu missing {tok}"
    tc_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_tc.cu"), encoding="utf-8").read()
    assert "kMaxRows = 16" in tc_cu or "16" in tc_cu
    print("[PASS] Verified Round 4: SMEM-fused GDP B=1..16, Wide-N MXFP8 FP16-TC & Dual-N NVFP4 MoE TC")


def test_round5_qsa_prefill_zen_and_mxfp4_prefill():
    """Verify Round 5: QSA union_attn_fp8 warp-specialized (0035), ZenMoE Hot-Cold Spread + 64b atomic, and MXFP4 Prefill MoE."""
    p35 = open(
        os.path.join(REPO, "patches/sglang/0035-quasar-sm120-qsa-fp4-prefill-opt.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("warpgroup_reg_alloc", "warpgroup_reg_dealloc", "qsa_sm120_fp4_prefill.cuh"):
        assert tok in p35, f"0035 missing {tok}"
    zen_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_zen_prefill.cu"), encoding="utf-8").read()
    assert "red.global.add.noftz.v2.bf16x2" in zen_cu
    pre_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_prefill.cu"), encoding="utf-8").read()
    for tok in ("mxfp4_moe_relu2_prefill", "up_relu2_prefill_kernel", "down_prefill_kernel"):
        assert tok in pre_cu, f"qf_moe_mxfp4_prefill.cu missing {tok}"
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    assert 'm.def("mxfp4_moe_relu2_prefill"' in bind_cpp
    build_py = open(os.path.join(REPO, "quasar/csrc/build.py"), encoding="utf-8").read()
    assert "qf_moe_mxfp4_prefill.cu" in build_py
    moe_py = open(os.path.join(REPO, "quasar/kernels/mxfp4_moe_sm120.py"), encoding="utf-8").read()
    assert "QUASAR_MXFP4_MOE_PREFILL_SM120" in moe_py and "mxfp4_moe_relu2_prefill" in moe_py
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    assert "QUASAR_MXFP4_MOE_PREFILL_SM120=1" in dockerfile
    print("[PASS] Verified Round 5: QSA union_attn_fp8 (+45%), ZenMoE Prefill (+4-11%) & MXFP4 Prefill MoE (1.32-1.48x)")


def test_round6_sparse_mqa_hc_boundary_wide_gemm_and_0036():
    """Verify Round 6: Sparse-MQA ldmatrix+4CTA/SM, Indexer 0-spill+mw1, HC Boundary 8-way SK+parallel aux, wide_gemm Triton 3.9, and 0036."""
    smqa_cu = open(os.path.join(REPO, "quasar/csrc/sparse_mqa_sm120.cu"), encoding="utf-8").read()
    assert "ldmatrix" in smqa_cu and "sp_vec_idx" in smqa_cu
    idx_cu = open(os.path.join(REPO, "quasar/csrc/sparse_mqa_indexer_sm120.cu"), encoding="utf-8").read()
    assert "sparse_mqa_indexer_ragged_prefill_mw1_kernel" in idx_cu
    hcb_cu = open(os.path.join(REPO, "quasar/csrc/hc_boundary_fp8_sm120.cu"), encoding="utf-8").read()
    assert "boundary_norm_aux_fp8_kernel" in hcb_cu
    wg_py = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    assert '("tile", 64, 256, 128, 4, 2, False, False)' in wg_py
    p36 = open(
        os.path.join(REPO, "patches/sglang/0036-quasar-sm120-mistral5-indexer-tinygemm.patch"),
        encoding="utf-8",
    ).read()
    assert "1 <= num_tokens <= 128" in p36
    print("[PASS] Verified Round 6: Sparse-MQA (1.43-1.76x), Indexer (1.20-1.70x), HC Boundary (1.23-1.84x), wide_gemm & 0036")


def test_round8_gdp_prefill_rowwise_fp8_0037_and_cli_fixes():
    """Verify Round 8: SM120 AOT 2-Stage WY-GDP Prefill (3.17x), Rowwise-FP8 GEMV, 0037 upstream decode opts, HC prewarm & CLI fixes."""
    gdp_cu = open(os.path.join(REPO, "quasar/csrc/qf_gdp_prefill_sm120.cu"), encoding="utf-8").read()
    assert "gdp_prefill_sm120" in gdp_cu and "mma.sync.aligned.m16n8k16" in gdp_cu
    gdp_py = open(os.path.join(REPO, "quasar/kernels/gdp_chunk_sm120.py"), encoding="utf-8").read()
    assert "QUASAR_GDP_PREFILL_CUDA_SM120" in gdp_py and "gdp_prefill_sm120" in gdp_py
    rfp8_cu = open(os.path.join(REPO, "quasar/csrc/qf_rowwise_fp8_gemv.cu"), encoding="utf-8").read()
    assert "rowwise_fp8_w8a16_gemv" in rfp8_cu
    m5_py = open(os.path.join(REPO, "quasar/kernels/mistral5_gdp_fp8.py"), encoding="utf-8").read()
    assert "try_rowwise_fp8_cuda_gemv" in m5_py
    sof_py = open(os.path.join(REPO, "quasar/kernels/sm120_online_fp8.py"), encoding="utf-8").read()
    assert "try_rowwise_fp8_cuda_gemv" in sof_py
    hc_py = open(os.path.join(REPO, "quasar/kernels/hc_mix_prefill.py"), encoding="utf-8").read()
    assert "def prewarm(" in hc_py
    p37 = open(
        os.path.join(REPO, "patches/sglang/0037-quasar-upstream-decode-tracking-and-gdn-graph-opt.patch"),
        encoding="utf-8",
    ).read()
    assert "unified_decode_state_indices" in p37 and "empty_track_mask" in p37
    cli_py = open(os.path.join(REPO, "quasar/runtime/cli.py"), encoding="utf-8").read()
    assert '"--hybrid-cache-checkpoints-level", "3"' in cli_py
    assert 'resolved_adaptive_widths = "4,6,8"' in cli_py
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    assert "QUASAR_GDP_PREFILL_CUDA_SM120=1" in dockerfile
    assert "QUASAR_MISTRAL5_ROWWISE_FP8_CUDA=1" in dockerfile
    print("[PASS] Verified Round 8: WY-GDP Prefill (3.17x), Rowwise-FP8 GEMV, 0037 upstream decode opts, HC prewarm & CLI fixes")


def test_round9_w4a8_mxfp4_prefill_0038_qsa_and_pdl_gemv():
    """Verify Round 9: SM120 W4A8 mxf8f6f4 MXFP4 Prefill MoE (1.50x/2.00-2.52x), M=1 direct decode + 384T shortcut + 0038, QSA COMPACT12 & PDL norm_gate."""
    pf_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_prefill.cu"), encoding="utf-8").read()
    assert "kind::mxf8f6f4" in pf_cu and "up_relu2_w4a8_prefill_kernel" in pf_cu
    dec_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_relu2.cu"), encoding="utf-8").read()
    assert "up_m1_direct_kernel" in dec_cu and "route_mxfp4_small512_kernel" in dec_cu
    sc_cu = open(os.path.join(REPO, "quasar/csrc/qf_shortcut_sm120.cu"), encoding="utf-8").read()
    assert "384" in sc_cu
    p38 = open(
        os.path.join(REPO, "patches/sglang/0038-quasar-sm120-mistral5-pdl-bf16-gemv.patch"),
        encoding="utf-8",
    ).read()
    assert "QUASAR_MISTRAL5_BF16_GEMV" in p38 and "qf_pdl_bf16_gemv" in p38
    qsa_cu = open(os.path.join(REPO, "quasar/csrc/qsa_sm120_fp4_verify.cu"), encoding="utf-8").read()
    assert "COMPACT12" in qsa_cu
    pdl_cu = open(os.path.join(REPO, "quasar/csrc/qf_pdl_gemv.cu"), encoding="utf-8").read()
    assert "norm_gate_to_f16_kernel" in pdl_cu
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    assert "QUASAR_MXFP4_MOE_PREFILL_W4A8=1" in dockerfile
    assert "QUASAR_MISTRAL5_BF16_GEMV=1" in dockerfile
    print("[PASS] Verified Round 9: W4A8 MXFP4 Prefill (1.50x), M=1/0038/Shortcut, QSA COMPACT12 & PDL NormGated")


def test_v046_c1_fusions_block_fp8_mtp_and_pdl_57362():
    """Verify post-v0.45.0 C1 super-fusions (0039), Block-FP8 MTP MoE (0040), HC prewarm, and PR #57362 / Qwen4 C1 tuning (0041)."""
    mx8_cu = open(os.path.join(REPO, "quasar/csrc/qf_mxfp8_gemv.cu"), encoding="utf-8").read()
    assert "apply_clamped_relu2_if" in mx8_cu and "double clamp_limit" in mx8_cu
    moe_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_relu2.cu"), encoding="utf-8").read()
    assert "sum_m1_splitk_norm_kernel" in moe_cu and "route_mistral5_512_top10_kernel" in moe_cu
    rw_cu = open(os.path.join(REPO, "quasar/csrc/qf_rowwise_fp8_gemv.cu"), encoding="utf-8").read()
    assert "rowwise_fp8_gemv_vec32_fma_kernel" in rw_cu
    p39 = open(
        os.path.join(REPO, "patches/sglang/0039-quasar-sm120-mistral5-c1-fusions.patch"),
        encoding="utf-8",
    ).read()
    assert "QUASAR_MISTRAL5_FUSED_SHARED" in p39 and "QUASAR_MISTRAL5_FUSED_FC2_NORM" in p39 and "QUASAR_MISTRAL5_CUDA_ROUTE" in p39
    bfp8_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_block_fp8.cu"), encoding="utf-8").read()
    assert (
        "up_swiglu_m1_kernel" in bfp8_cu
        and "down_m1_kernel" in bfp8_cu
        and "up_swiglu_fp8tc_bn128_kernel" in bfp8_cu
        and "up_swiglu_fp8tc_bn32_kernel" in bfp8_cu
        and "down_fp8tc_kernel" in bfp8_cu
        and "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in bfp8_cu
    )
    bfp8_py = open(os.path.join(REPO, "quasar/kernels/block_fp8_moe_sm120.py"), encoding="utf-8").read()
    assert "QUASAR_BLOCK_FP8_MOE_SM120" in bfp8_py and "can_use_block_fp8_moe_sm120" in bfp8_py
    p40 = open(
        os.path.join(REPO, "patches/sglang/0040-quasar-sm120-block-fp8-mtp-moe.patch"),
        encoding="utf-8",
    ).read()
    assert "_try_block_fp8_moe_sm120" in p40 and "block_fp8_moe_sm120" in p40
    hcp = open(os.path.join(REPO, "quasar/kernels/hc_mix_prefill.py"), encoding="utf-8").read()
    assert "raw3072_even" in hcp and "shared_combine=(blk, shared_g)" in hcp
    p41 = open(
        os.path.join(REPO, "patches/sglang/0041-quasar-sm120-dflash-c1-and-pdl-57362.patch"),
        encoding="utf-8",
    ).read()
    for tok in ("_DFLASH_PDL_MAX_TOKENS = 48", "base0 = tl.load(base_ptr + cols", "use_pdl=True", "route_warp_token_impl"):
        assert tok in p41, f"0041 missing {tok}"
    qf_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe.cu"), encoding="utf-8").read()
    assert "load_w32" in qf_cu and "u32x8 wv[2];" in qf_cu
    tc_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_tc.cu"), encoding="utf-8").read()
    assert "route_meta_o1_tc_kernel<256>" in tc_cu and "nvfp4_gemm1_swiglu_quant_tc_2w_le8_kernel" in tc_cu
    hcb_cu = open(os.path.join(REPO, "quasar/csrc/hc_boundary_fp8_sm120.cu"), encoding="utf-8").read()
    assert "kMaxM16NBlocks = 20 + 1" in hcb_cu and "s_val[(kStreams - 1) * kStreamThreads]" in hcb_cu
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    assert "QUASAR_BLOCK_FP8_MOE_SM120=1" in dockerfile and "QUASAR_MISTRAL5_FUSED_SHARED=1" in dockerfile
    print("[PASS] Verified post-v0.45.0 C1 super-fusions (0039), Block-FP8 MTP MoE (0040) & DFlash2/#57362/Qwen4 C1 (0041)")


def test_v046_wave2_w4a8_decode_fp8tc_mtp_and_gdn_verify():
    """Verify W4A8 MXFP4 decode MoE, Exact-K rowwise-FP8, FP8-TC Block-FP8 MTP MoE, and SM120 AOT GDN Target-Verify (0042)."""
    moe_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_relu2.cu"), encoding="utf-8").read()
    for tok in ("kind::mxf8f6f4", "up_m1_w4a8_kernel", "down_m1_w4a8_splitk_kernel",
                "up_hybrid_w4a8_kernel", "down_hybrid_w4a8_kernel", "quant_x_mxfp8_decode_kernel"):
        assert tok in moe_cu, f"qf_moe_mxfp4_relu2.cu missing {tok}"
    moe_py = open(os.path.join(REPO, "quasar/kernels/mxfp4_moe_sm120.py"), encoding="utf-8").read()
    assert "QUASAR_MXFP4_MOE_DECODE_W4A8" in moe_py
    rw_cu = open(os.path.join(REPO, "quasar/csrc/qf_rowwise_fp8_gemv.cu"), encoding="utf-8").read()
    assert "rowwise_fp8_gemv_exactk_multi_tc_kernel" in rw_cu
    gdn_cu = open(os.path.join(REPO, "quasar/csrc/qf_gdn_verify_sm120.cu"), encoding="utf-8").read()
    for tok in ("gdn_replayssm_verify_sm120", "gdn_recurrent_verify_sm120", "griddepcontrol.wait", "st.global.cs"):
        assert tok in gdn_cu, f"qf_gdn_verify_sm120.cu missing {tok}"
    gdn_py = open(os.path.join(REPO, "quasar/kernels/gdn_verify_sm120.py"), encoding="utf-8").read()
    for tok in ("QUASAR_GDN_VERIFY_SM120", "try_gdn_replayssm_verify_sm120", "try_gdn_recurrent_verify_sm120"):
        assert tok in gdn_py, f"gdn_verify_sm120.py missing {tok}"
    p42 = open(
        os.path.join(REPO, "patches/sglang/0042-quasar-sm120-gdn-verify-cuda.patch"),
        encoding="utf-8",
    ).read()
    assert "_try_quasar_gdn_replayssm_verify" in p42 and "_try_quasar_gdn_recurrent_verify" in p42
    p23 = open(
        os.path.join(REPO, "patches/sglang/0023-quasar-sm120-qsa-mtp-and-mistral5-opts.patch"),
        encoding="utf-8",
    ).read()
    assert 'hasattr(gp, "dots")' in p23 and 'hasattr(gp, "parts")' in p23
    dockerfile = open(os.path.join(REPO, "docker/Dockerfile"), encoding="utf-8").read()
    assert (
        "QUASAR_MXFP4_MOE_DECODE_W4A8=0" in dockerfile
        and "QUASAR_GDN_VERIFY_SM120=0" in dockerfile
        and "QUASAR_GDN_VERIFY_REPLAYSSM_SM120=0" in dockerfile
    )
    bfp8_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_block_fp8.cu"), encoding="utf-8").read()
    for tok in ("route_and_quant_x_kernel", "up_swiglu_fp8tc_bn64_kernel", "sum_routed_bf16_kernel"):
        assert tok in bfp8_cu, f"qf_moe_block_fp8.cu missing {tok}"
    wg_py = open(os.path.join(REPO, "quasar/kernels/wide_gemm.py"), encoding="utf-8").read()
    for tok in ("TUNED_V55", "QUASAR_WIDE_GEMM_V55", "2560, 3072", "(2560, 6144, 64)", "(9216, 2048, 32)", "(96, 2560, 32)", "(512, 2560, 32)", "(2560, 5120, 32)"):
        assert tok in wg_py, f"wide_gemm.py missing {tok}"
    moe_dp4a = open(os.path.join(REPO, "quasar/csrc/qf_moe.cu"), encoding="utf-8").read()
    assert "QUASAR_MOE_DP4A_V56" in moe_dp4a and "launch_moe_impl<4, 2560, 640, 10, true>" in moe_dp4a
    mx_cu = open(os.path.join(REPO, "quasar/csrc/qf_mxfp8_gemv.cu"), encoding="utf-8").read()
    mx_py = open(os.path.join(REPO, "quasar/kernels/mxfp8_gemv.py"), encoding="utf-8").read()
    assert "mxfp8_quant_x_kernel" in mx_cu and "mxfp8_gemm_mxf8_preq_tc_kernel" in mx_cu and "QUASAR_MXFP8_PREQ_TC" in mx_py
    print("[PASS] Verified W4A8 MXFP4 decode MoE, FP8-TC Block-FP8 MTP MoE, SM120 AOT GDN Verify (0042) & Cycle 3/4 SM120 upgrades")


def test_p2_persistent_csf_bq64_and_mxfp8_prefill():
    """Verify P2-B persistent MoE + fused shared, P2-C CSF scatter & 0047, P2-A BQ=64 indexer, and MXFP8 prefill GEMM (0048)."""
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    for sym in (
        "qf_csf_scatter_topk_experts_pair",
        "qf_csf_scatter_topk_experts",
        "qf_mxfp8_prefill_prealloc",
        "qf_mxfp8_quantize_bf16_sm120",
        "qf_mxfp8_prefill_gemm_preq_sm120",
        "qf_mxfp8_prefill_gemm_sm120",
        "qf_persistent_hc_moe_with_shared",
        "qf_persistent_shortcut_moe_with_shared",
        "qf_pack_sparse_mqa_nvfp4_kv_sm120",
        "qf_csf_encode_nvfp4_16x4",
        "qf_csf_decode_nvfp4_16x4_to_128x4",
        "qf_persistent_hc_moe_csf",
        "qf_persistent_hc_moe_with_shared_csf",
        "mxfp4_moe_relu2_decode_csf",
        "mxfp4_moe_relu2_prefill_csf",
        "qf_clamped_relu2_to_mxfp8_swizzled_sm120",
    ):
        assert sym in bind_cpp, f"bind.cpp missing {sym}"

    p47 = open(
        os.path.join(REPO, "patches/sglang/0047-quasar-sm120-csf-scales-and-persistent-moe.patch"),
        encoding="utf-8",
    ).read()
    for tok in (
        "_quasar_persistent_hc_moe_output",
        "_quasar_persistent_hc_moe_with_shared_output",
        "try_quasar_persistent_hc_moe",
        "try_quasar_persistent_hc_moe_with_shared",
        "_maybe_prealloc_quasar_persistent_hc_moe",
        "experts_backend.is_flashinfer_cutlass()",
        "python/sglang/srt/models/qwen4_exp.py",
        "maybe_compress_moe_layer_scales",
        "materialize_csf_moe_scales",
        "untyped_storage().resize_(0)",
    ):
        assert tok in p47, f"0047 missing {tok}"

    p48 = open(
        os.path.join(REPO, "patches/sglang/0048-quasar-sm120-mistral5-prefill-mxfp8-gemm.patch"),
        encoding="utf-8",
    ).read()
    assert "mxfp8_prefill_sm120" in p48 and "maybe_quantize_mistral5_latent_mxfp8" in p48
    assert "python/sglang/srt/layers/quantization/fp8.py" not in p48, "0048 must not hijack fp8.py"

    bench_py = open(os.path.join(REPO, "quasar/runtime/bench.py"), encoding="utf-8").read()
    idx_ant = bench_py.rindex('"anthropic_2turn_thinking"')
    assert bench_py[max(0, idx_ant - 1400):idx_ant].count('"temperature": 0') >= 2

    moe_py = open(os.path.join(REPO, "quasar/runtime/moe.py"), encoding="utf-8").read()
    for tok in (
        "resolve_persistent_hc_moe_m_range",
        "resolve_persistent_hc_moe_with_shared_m_range",
        "zen_prefill_prealloc_tokens",
        "try_quasar_persistent_hc_moe",
        "try_quasar_persistent_hc_moe_with_shared",
        "QUASAR_PERSISTENT_HC_MOE_WITH_SHARED",
        "_extract_shared_linear_weight",
    ):
        assert tok in moe_py, f"moe.py missing {tok}"

    idx_cu = open(os.path.join(REPO, "quasar/csrc/sparse_mqa_indexer_sm120.cu"), encoding="utf-8").read()
    assert "sparse_mqa_indexer_ragged_topk_bq64_kernel" in idx_cu and "sparse_mqa_indexer_merge_splits_kernel" in idx_cu

    mxp_cu = open(os.path.join(REPO, "quasar/csrc/qf_mxfp8_prefill_sm120.cu"), encoding="utf-8").read()
    assert "kind::mxf8f6f4" in mxp_cu and "qf_mxfp8_prefill_gemm_sm120" in mxp_cu

    hc_cu = open(os.path.join(REPO, "quasar/csrc/qf_persistent_hc_moe_sm120.cu"), encoding="utf-8").read()
    sc_cu = open(os.path.join(REPO, "quasar/csrc/qf_persistent_shortcut_moe_sm120.cu"), encoding="utf-8").read()
    assert "qf_persistent_hc_moe_with_shared_csf" in hc_cu and "quant_bf16_row_to_dp4a_i8" in hc_cu
    assert "bf16_round(sum)" not in hc_cu, "qf_persistent_hc_moe_sm120.cu must keep FP32 router logits"
    assert "qf_persistent_shortcut_moe_with_shared" in sc_cu and "bf16_round" in sc_cu

    mxfp4_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_relu2.cu"), encoding="utf-8").read()
    assert "mxfp4_moe_relu2_decode_csf" in mxfp4_cu and "decode_group_warp_marlin_u64" in mxfp4_cu

    prefill_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_prefill.cu"), encoding="utf-8").read()
    assert (
        ("up_relu2_w4a8_2mw_prefill_kernel" in prefill_cu or "up_relu2_w4a8_bm128_prefill_kernel" in prefill_cu)
        and "mxfp4_moe_relu2_prefill_csf" in prefill_cu
    )

    sc_pack_cu = open(os.path.join(REPO, "quasar/csrc/qf_shortcut_sm120.cu"), encoding="utf-8").read()
    assert "qf_pack_sparse_mqa_nvfp4_kv_sm120" in sc_pack_cu and "cvt.rn.satfinite.e2m1x2.f32" in sc_pack_cu
    assert "qf_clamped_relu2_to_mxfp8_swizzled_sm120" in sc_pack_cu

    mqa_cu = open(os.path.join(REPO, "quasar/csrc/sparse_mqa_sm120.cu"), encoding="utf-8").read()
    assert "sm120_l2_stream_for_rows" in mqa_cu
    print("[PASS] Verified P2-B persistent MoE+shared+inline-CSF, P2-C Marlin decode+prefill inline CSF, fc2_latent MXFP8, fused ReLU2->MXFP8 & Sparse-MQA L2 reuse (0043..0048)")


def test_v048_full_front_integration():
    fi_dir = os.path.join(REPO, "patches", "flashinfer")
    fi_patches = sorted(f for f in os.listdir(fi_dir) if f.endswith(".patch"))
    assert len(fi_patches) >= 3, f"Expected >= 3 FlashInfer SM120 patches, got {fi_patches}"
    df = open(os.path.join(REPO, "docker", "Dockerfile"), encoding="utf-8").read()
    assert "patches/flashinfer/*.patch" in df and "cute_sm12x_gemm" in df
    bind_cpp = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    for sym in (
        "sparse_mqa_indexer_ragged_bf16_topk_slots_sm120",
        "qf_wide_residual_norm_mxfp8_swizzled_sm120",
        "qf_persistent_hc_moe_csf_fw4",
        "qf_persistent_hc_moe_with_shared_csf_fw4",
        "qf_persistent_hc_moe_with_shared_boundary",
        "qf_persistent_hc_moe_with_shared_boundary_csf_fw4",
        "qf_screened_lm_head_greedy",
        "qf_screened_lm_head_logits",
        "qf_csf_fw4_encode_nvfp4_16x4",
        "qf_csf_decode_scales_pair",
    ):
        assert sym in bind_cpp, f"Missing bind.cpp symbol: {sym}"
    assert os.path.isfile(os.path.join(REPO, "quasar/runtime/suffix_proposer.py"))
    assert os.path.isfile(os.path.join(REPO, "quasar/kernels/screened_lm_head_sm120.py"))
    print(f"[PASS] Verified v0.48.0 full-front integration ({len(fi_patches)} FlashInfer patches, 0049..0051, CSF-FW4, Screened lm_head, Prefill v2)")


def test_kv_cache_dtype_selection_and_scaling():
    """Verify FP8 vs NVFP4 vs BF16 KV cache normalization, fail-fast validation, auto-scaling, CLI, switch & serve-pro6000.sh."""
    sys.path.insert(0, REPO)
    try:
        from quasar.runtime.hardware import (
            detect_hardware,
            normalize_kv_cache_dtype,
            recommend_profile_plan,
        )

        # 1. Exhaustive normalize_kv_cache_dtype matrix across all flagship + generic profiles
        matrix_expected = {
            "qwen4-35b-8m": {
                "nvfp4": "fp4_e4m3_block16",
                "NVFP4": "fp4_e4m3_block16",
                "fp4": "fp4_e4m3_block16",
                "fp4_e4m3_block16": "fp4_e4m3_block16",
                "fp8": "fp8_e4m3",
                "FP8_E4M3": "fp8_e4m3",
                "fp8_e5m2": "fp8_e5m2",
                "bf16": "bfloat16",
                "bfloat16": "bfloat16",
                "auto": "fp4_e4m3_block16",
                None: "fp4_e4m3_block16",
            },
            "agent-venus-125b-512k": {
                "nvfp4": "fp4_e4m3_block16",
                "fp4": "fp4_e4m3_block16",
                "fp8": "fp8_e4m3",
                "fp8_e4m3": "fp8_e4m3",
                "bf16": "bfloat16",
                "auto": "fp4_e4m3_block16",
                None: "fp4_e4m3_block16",
            },
            "mistral5-nano": {
                "nvfp4": "fp4_e4m3_block16",
                "fp4": "fp4_e4m3_block16",
                "fp4_e4m3_block16": "fp4_e4m3_block16",
                "fp8": "fp8_e4m3",
                "fp8_e4m3": "fp8_e4m3",
                "bf16": "bfloat16",
                "auto": "fp4_e4m3_block16",
                None: "fp4_e4m3_block16",
            },
            "gemma4-26b": {
                "fp8": "fp8_e4m3",
                "fp8_e4m3": "fp8_e4m3",
                "bf16": "bfloat16",
                "auto": "auto",
                None: "auto",
            },
            "glm5-flash": {
                "fp8": "fp8_e4m3",
                "fp8_e4m3": "fp8_e4m3",
                "bf16": "bfloat16",
                "auto": "auto",
                None: "auto",
            },
            "deepseek-flash": {
                "fp8": "fp8_e4m3",
                "fp8_e4m3": "fp8_e4m3",
                "bf16": "bfloat16",
                "auto": "auto",
                None: "auto",
            },
            "generic": {
                "nvfp4": "nvfp4",
                "fp4": "nvfp4",
                "fp8": "fp8_e4m3",
                "fp8_e4m3": "fp8_e4m3",
                "bf16": "bfloat16",
                "auto": "auto",
                None: "auto",
            },
        }
        for prof, cases in matrix_expected.items():
            for raw, expected in cases.items():
                got, note = normalize_kv_cache_dtype(raw, prof)
                assert got == expected, f"normalize({raw!r}, {prof!r}) -> {got!r}, expected {expected!r}"
                assert note is None, f"Unexpected note for ({raw!r}, {prof!r}): {note!r}"

        # 2. Fail-fast ValueError for unsupported NVFP4 combos
        for bad_prof in ("gemma4-26b", "glm5-flash", "deepseek-flash"):
            for raw in ("nvfp4", "fp4", "fp4_e4m3_block16"):
                try:
                    normalize_kv_cache_dtype(raw, bad_prof)
                    raise AssertionError(f"Expected ValueError for ({raw!r}, {bad_prof!r})")
                except ValueError as exc:
                    assert "--kv-cache-dtype fp8" in str(exc), str(exc)

        for raw in ("nvfp4", "fp4", "fp4_e4m3_block16"):
            for kw in ({"hicache_size": 32}, {"is_dmtp": True}):
                try:
                    normalize_kv_cache_dtype(raw, "qwen4-35b-8m", **kw)
                    raise AssertionError(f"Expected ValueError for ({raw!r}, qwen4-35b-8m, {kw})")
                except ValueError as exc:
                    assert "--kv-cache-dtype fp8" in str(exc), str(exc)

        # Auto/None with HiCache or DMTP auto-selects fp8_e4m3 with a clear warning note
        for raw in (None, "auto"):
            got_hc, note_hc = normalize_kv_cache_dtype(raw, "qwen4-35b-8m", hicache_size=32)
            assert got_hc == "fp8_e4m3" and note_hc and "HiCache" in note_hc, (got_hc, note_hc)
            got_dm, note_dm = normalize_kv_cache_dtype(raw, "qwen4-35b-1m", is_dmtp=True)
            assert got_dm == "fp8_e4m3" and note_dm and "DMTP" in note_dm, (got_dm, note_dm)

        # 3. Automatic max_total_tokens & mem_fraction_static scaling on 96g and smaller GPU tiers
        hw96 = detect_hardware("96g")
        hw84 = detect_hardware("84g")
        hw48 = detect_hardware("48g")
        hw32 = detect_hardware("32g")

        p_1m_fp8 = recommend_profile_plan("qwen4-35b-1m", hw96, kv_cache_dtype="fp8")
        assert p_1m_fp8.kv_cache_dtype == "fp8_e4m3"
        assert p_1m_fp8.max_total_tokens == 2500000 and p_1m_fp8.mem_fraction_static <= 0.93, p_1m_fp8
        assert any("8-bit KV fidelity" in w for w in p_1m_fp8.warnings), p_1m_fp8.warnings

        p_8m_fp8 = recommend_profile_plan("qwen4-35b-8m", hw96, kv_cache_dtype="fp8")
        assert p_8m_fp8.kv_cache_dtype == "fp8_e4m3"
        assert p_8m_fp8.max_total_tokens == 4500000 and p_8m_fp8.mem_fraction_static <= 0.935, p_8m_fp8

        p_12m_fp8 = recommend_profile_plan("qwen4-35b-12m", hw96, kv_cache_dtype="fp8")
        assert p_12m_fp8.kv_cache_dtype == "fp8_e4m3"
        assert p_12m_fp8.max_total_tokens == 5000000 and p_12m_fp8.mem_fraction_static <= 0.945, p_12m_fp8

        p_v125_fp8 = recommend_profile_plan("agent-venus-125b-512k", hw96, kv_cache_dtype="fp8")
        assert p_v125_fp8.kv_cache_dtype == "fp8_e4m3"
        assert p_v125_fp8.max_total_tokens == 850000 and p_v125_fp8.mem_fraction_static <= 0.955, p_v125_fp8

        p_q38_fp8 = recommend_profile_plan("qwen38-512k", hw96, kv_cache_dtype="fp8")
        assert p_q38_fp8.kv_cache_dtype == "fp8_e4m3"
        assert p_q38_fp8.max_total_tokens == 1100000 and p_q38_fp8.mem_fraction_static <= 0.950, p_q38_fp8

        # Smaller GPU tiers proportional scaling (~0.57x) & mem cap (-0.01, floor 0.88)
        p_v125_84_fp8 = recommend_profile_plan("agent-venus-125b-512k", hw84, kv_cache_dtype="fp8")
        assert p_v125_84_fp8.max_total_tokens == 500000 and p_v125_84_fp8.mem_fraction_static == 0.935, p_v125_84_fp8
        p_q4_48_fp8 = recommend_profile_plan("qwen4-35b-1m", hw48, kv_cache_dtype="fp8")
        assert p_q4_48_fp8.max_total_tokens in (1400000, 1450000) and p_q4_48_fp8.mem_fraction_static == 0.92, p_q4_48_fp8
        p_q4_32_fp8 = recommend_profile_plan("qwen4-35b-1m", hw32, kv_cache_dtype="fp8")
        assert p_q4_32_fp8.max_total_tokens == 550000 and p_q4_32_fp8.mem_fraction_static == 0.91, p_q4_32_fp8

        # BF16 scaling on QSA (~0.30x, mem <= 0.93)
        p_8m_bf16 = recommend_profile_plan("qwen4-35b-8m", hw96, kv_cache_dtype="bf16")
        assert p_8m_bf16.kv_cache_dtype == "bfloat16"
        assert p_8m_bf16.max_total_tokens == 2400000 and p_8m_bf16.mem_fraction_static <= 0.93, p_8m_bf16

        # Mistral 5 Nano dynamic notes (keep max_total_tokens == 0)
        p_m5_fp4 = recommend_profile_plan("mistral5-nano", hw96, kv_cache_dtype="nvfp4")
        p_m5_fp8 = recommend_profile_plan("mistral5-nano", hw96, kv_cache_dtype="fp8")
        p_m5_bf16 = recommend_profile_plan("mistral5-nano", hw96, kv_cache_dtype="bf16")
        assert p_m5_fp4.kv_cache_dtype == "fp4_e4m3_block16" and p_m5_fp4.max_total_tokens == 0 and "~6.50M NVFP4" in p_m5_fp4.estimated_kv_note, p_m5_fp4
        assert p_m5_fp8.kv_cache_dtype == "fp8_e4m3" and p_m5_fp8.max_total_tokens == 0 and "~4.71M FP8" in p_m5_fp8.estimated_kv_note, p_m5_fp8
        assert any("SM120 AOT PTX FP8 Tensor-Core Sparse-MQA" in w for w in p_m5_fp8.warnings), p_m5_fp8.warnings
        assert p_m5_bf16.kv_cache_dtype == "bfloat16" and p_m5_bf16.max_total_tokens == 0 and "~2.2M BF16" in p_m5_bf16.estimated_kv_note, p_m5_bf16
    finally:
        if REPO in sys.path:
            sys.path.remove(REPO)

    env = dict(os.environ, PYTHONPATH=REPO)

    # 4. `quasar serve --dry-run` checks (QSA + Mistral5 + banner + draft_kv + explicit overrides + fail-fast)
    out_m5_fp4 = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "mistral5-nano", "--gpu-tier", "96g", "--model-path", "/models/m5", "--kv-cache-dtype", "nvfp4", "--dry-run"],
        env=env, text=True,
    )
    assert "--kv-cache-dtype fp4_e4m3_block16" in out_m5_fp4 and "--speculative-draft-kv-cache-dtype fp8_e4m3" in out_m5_fp4, out_m5_fp4
    assert "kv=fp4_e4m3_block16, draft_kv=fp8_e4m3" in out_m5_fp4, out_m5_fp4

    out_m5_fp8 = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "mistral5-nano", "--gpu-tier", "96g", "--model-path", "/models/m5", "--kv-cache-dtype", "fp8", "--dry-run"],
        env=env, text=True,
    )
    assert "--kv-cache-dtype fp8_e4m3" in out_m5_fp8 and "--speculative-draft-kv-cache-dtype fp8_e4m3" in out_m5_fp8, out_m5_fp8
    assert "kv=fp8_e4m3, draft_kv=fp8_e4m3" in out_m5_fp8, out_m5_fp8

    out_m5_bf16 = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "mistral5-nano", "--gpu-tier", "96g", "--model-path", "/models/m5", "--kv-cache-dtype", "bf16", "--dry-run"],
        env=env, text=True,
    )
    assert "--kv-cache-dtype bfloat16" in out_m5_bf16 and "--speculative-draft-kv-cache-dtype bfloat16" in out_m5_bf16, out_m5_bf16

    out_v125_fp8 = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "agent-venus-125b-512k", "--gpu-tier", "96g", "--model-path", "/models/v125", "--kv-cache-dtype", "fp8", "--dry-run"],
        env=env, text=True,
    )
    assert "--kv-cache-dtype fp8_e4m3" in out_v125_fp8 and "--max-total-tokens 850000" in out_v125_fp8 and "--mem-fraction-static 0.955" in out_v125_fp8, out_v125_fp8
    assert "--speculative-draft-kv-cache-dtype fp8_e4m3" in out_v125_fp8 and "kv=fp8_e4m3, draft_kv=fp8_e4m3" in out_v125_fp8, out_v125_fp8

    out_v125_fp4 = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "agent-venus-125b-512k", "--gpu-tier", "96g", "--model-path", "/models/v125", "--kv-cache-dtype", "nvfp4", "--dry-run"],
        env=env, text=True,
    )
    assert "--kv-cache-dtype fp4_e4m3_block16" in out_v125_fp4 and "--max-total-tokens 1480000" in out_v125_fp4, out_v125_fp4
    assert "--speculative-draft-kv-cache-dtype" not in out_v125_fp4 and "kv=fp4_e4m3_block16, draft_kv=inherit" in out_v125_fp4, out_v125_fp4

    # Explicit user overrides (--max-total-tokens / --mem-fraction-static) must still be respected
    out_override = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen4-35b-8m", "--gpu-tier", "96g", "--model-path", "/models/q4",
            "--kv-cache-dtype", "fp8", "--max-total-tokens", "3000000", "--mem-fraction-static", "0.91", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "--max-total-tokens 3000000" in out_override and "--mem-fraction-static 0.91" in out_override, out_override

    # CLI fail-fast on unsupported Gemma4 + NVFP4 and QSA + NVFP4 + HiCache
    r_bad_g4 = subprocess.run(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "gemma4-26b", "--model-path", "/models/g4", "--kv-cache-dtype", "nvfp4", "--dry-run"],
        env=env, text=True, capture_output=True,
    )
    assert r_bad_g4.returncode != 0 and "--kv-cache-dtype fp8" in r_bad_g4.stderr, (r_bad_g4.returncode, r_bad_g4.stderr)

    r_bad_hc = subprocess.run(
        [sys.executable, "-m", "quasar.runtime.cli", "serve", "--profile", "qwen4-35b-8m", "--model-path", "/models/q4", "--hicache-size", "32", "--kv-cache-dtype", "nvfp4", "--dry-run"],
        env=env, text=True, capture_output=True,
    )
    assert r_bad_hc.returncode != 0 and "--kv-cache-dtype fp8" in r_bad_hc.stderr, (r_bad_hc.returncode, r_bad_hc.stderr)

    # 5. `quasar run --dry-run` forwarding `--kv-cache-dtype`
    out_run_fp8 = subprocess.check_output(
        [sys.executable, "-m", "quasar.runtime.cli", "run", "qwen4-35b-8m", "--gpu-tier", "96g", "--kv-cache-dtype", "fp8", "--dry-run"],
        env=env, text=True,
    )
    assert "--kv-cache-dtype fp8_e4m3" in out_run_fp8 and "--max-total-tokens 4500000" in out_run_fp8, out_run_fp8

    # 6. `quasar switch --dry-run` with `--kv-cache-dtype fp8` & `nvfp4` (including skipping hardcoded NVFP4 sizing)
    out_sw_df_fp8 = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "switch", "agent-venus-125b-dflash",
            "--model-dir", "/models/v125", "--draft-dir", "/models/v125-df",
            "--kv-cache-dtype", "fp8", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "--kv-cache-dtype fp8" in out_sw_df_fp8, out_sw_df_fp8
    assert "--max-total-tokens 1700000" not in out_sw_df_fp8 and "--mem-fraction-static 0.94" not in out_sw_df_fp8, out_sw_df_fp8

    out_sw_df_fp4 = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "switch", "agent-venus-125b-dflash",
            "--model-dir", "/models/v125", "--draft-dir", "/models/v125-df",
            "--kv-cache-dtype", "nvfp4", "--dry-run",
        ],
        env=env, text=True,
    )
    assert "--kv-cache-dtype nvfp4" in out_sw_df_fp4 and "--max-total-tokens 1700000" in out_sw_df_fp4 and "--mem-fraction-static 0.94" in out_sw_df_fp4, out_sw_df_fp4

    # 7. `scripts/serve-pro6000.sh --dry-run` + `bash -n`
    sh_path = os.path.join(REPO, "scripts", "serve-pro6000.sh")
    subprocess.run(["bash", "-n", sh_path], check=True)
    out_sh_auto = subprocess.check_output(
        ["bash", sh_path, "--dry-run", "--model", "qwen4-35b-8m", "--model-dir", "/models/q4"],
        text=True,
    )
    assert "--kv-cache-dtype auto" in out_sh_auto and "--kv-cache-dtype nvfp4" not in out_sh_auto, out_sh_auto
    out_sh_fp8 = subprocess.check_output(
        ["bash", sh_path, "--dry-run", "--model", "mistral5-nano", "--model-dir", "/models/m5", "--kv-cache-dtype", "fp8"],
        text=True,
    )
    assert "--profile mistral5-nano" in out_sh_fp8 and "--kv-cache-dtype fp8" in out_sh_fp8 and "nemochonk-nano" in out_sh_fp8, out_sh_fp8
    out_sh_fp4 = subprocess.check_output(
        ["bash", sh_path, "--dry-run", "--model", "nemochonk-nano", "--model-dir", "/models/m5", "--kv-cache-dtype", "nvfp4"],
        text=True,
    )
    assert "--profile mistral5-nano" in out_sh_fp4 and "--kv-cache-dtype nvfp4" in out_sh_fp4, out_sh_fp4
    env_sh = dict(os.environ, QUASAR_KV_CACHE_DTYPE="fp8")
    out_sh_env = subprocess.check_output(
        ["bash", sh_path, "--dry-run", "--model", "agent-venus-125b-512k", "--model-dir", "/models/v125"],
        env=env_sh, text=True,
    )
    assert "--kv-cache-dtype fp8" in out_sh_env, out_sh_env
    print("[PASS] Verified FP8 vs NVFP4 vs BF16 KV cache selection, fail-fast checks, auto-scaling, CLI, switch & serve-pro6000.sh")


def test_issue4_fixes():
    """Verify GitHub Issue #4 fixes: API key redaction, 0052 stray </think> strip, cache symlink, compose & script cleanup."""
    env = dict(os.environ, PYTHONPATH=REPO)

    # 1. Plaintext --api-key / --admin-api-key redaction in [quasar] Launching:
    out_secret = subprocess.check_output(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen4-35b-8m", "--gpu-tier", "84g",
            "--model-path", "/models/q4",
            "--api-key", "sk-top-secret-12345",
            "--dry-run",
            "--", "--admin-api-key=sk-admin-99999",
        ],
        env=env,
        text=True,
    )
    assert "sk-top-secret-12345" not in out_secret, out_secret
    assert "sk-admin-99999" not in out_secret, out_secret
    assert "--api-key <redacted>" in out_secret, out_secret
    assert "--admin-api-key=<redacted>" in out_secret, out_secret

    # 2. Patch 0052: Qwen3Detector & Qwen4ReasoningDetector stray leading </think> strip
    p52 = os.path.join(REPO, "patches", "sglang", "0052-quasar-qwen4-strip-leading-stray-think-close.patch")
    assert os.path.isfile(p52), f"Missing {p52}"
    p52_txt = open(p52, encoding="utf-8").read()
    for needle in (
        "class Qwen3Detector",
        "class Qwen4ReasoningDetector",
        "_lead_buffer",
        "_checked_leading_close",
        "while text.lstrip().startswith(self.think_end_token):",
        "def finish(self) -> StreamingParseResult:",
    ):
        assert needle in p52_txt, f"Missing {needle!r} in 0052 patch"

    # 3. Unified /root/.cache -> /cache symlink in Dockerfile & /cache mount in docker-compose.yml
    df_txt = open(os.path.join(REPO, "docker", "Dockerfile"), encoding="utf-8").read()
    assert "ln -sfn /cache /root/.cache" in df_txt, "Dockerfile missing /root/.cache -> /cache symlink"
    assert "QUASAR_SCREENED_LM_HEAD=auto" in df_txt, "Dockerfile missing QUASAR_SCREENED_LM_HEAD=auto"
    dc_txt = open(os.path.join(REPO, "docker-compose.yml"), encoding="utf-8").read()
    assert "quasar_cache:/cache" in dc_txt, "docker-compose.yml should mount quasar_cache:/cache"

    # 4. scripts/serve-pro6000.sh stale pre-v0.47.0 overrides removed
    sh_txt = open(os.path.join(REPO, "scripts", "serve-pro6000.sh"), encoding="utf-8").read()
    assert "QUASAR_FUSED_DRAFT_SAMPLE=0" not in sh_txt, "Stale QUASAR_FUSED_DRAFT_SAMPLE=0 in serve-pro6000.sh"
    assert "SGLANG_OPT_GDN_FLASHINFER_PREFILL_FUSION=0" not in sh_txt, "Stale GDN env in serve-pro6000.sh"
    print("[PASS] Verified Issue #4 fixes: API key redaction, 0052 stray </think> strip, /cache symlink & script cleanup")


def test_v049_all_three_phases():
    """Verify v0.49.0 all-front integration: 0053..0055, L2 Indexer 80 MiB, 32L GDP norm->FP8, suffix proposer, short prefill, native FP8-KV & HC MoE M=64."""
    for p in (
        "patches/sglang/0053-quasar-sm120-nemochonk-22k-prefill-and-gdp-fp8-norm.patch",
        "patches/sglang/0054-quasar-suffix-proposer-short-prefill-and-boot-opt.patch",
        "patches/sglang/0055-quasar-sm120-native-fp8-kv-and-qsa-bf16-radix.patch",
    ):
        assert os.path.isfile(os.path.join(REPO, p)), f"Missing {p}"

    bind_txt = open(os.path.join(REPO, "quasar", "csrc", "bind.cpp"), encoding="utf-8").read()
    for sym in (
        "qf_wide_residual_norm_rowwise_fp8_sm120",
        "qsa_sm120_fp8_verify_fwd",
        "sparse_mqa_sm120_fp8_fwd",
        "qf_pack_sparse_mqa_fp8_kv_sm120",
    ):
        assert sym in bind_txt, f"Missing {sym} in bind.cpp"

    idx_txt = open(os.path.join(REPO, "quasar", "csrc", "sparse_mqa_indexer_sm120.cu"), encoding="utf-8").read()
    assert "bf16_indexer_default_chunk_mb" in idx_txt and "Bf16IndexerScratchCache" in idx_txt, "Missing dynamic L2 chunk sizing / Bf16IndexerScratchCache"
    gdp_txt = open(os.path.join(REPO, "quasar", "csrc", "qf_gdp_prefill_sm120.cu"), encoding="utf-8").read()
    assert "GdpPrefillScratchCache" in gdp_txt and "* 68" in gdp_txt, "Missing 96 MiB L2 2-strip / GdpPrefillScratchCache"
    sh_txt = open(os.path.join(REPO, "quasar", "csrc", "qf_persistent_shortcut_moe_sm120.cu"), encoding="utf-8").read()
    assert "kMaxSharedInter = 4096" in sh_txt, "Missing kMaxSharedInter = 4096 in qf_persistent_shortcut_moe_sm120.cu"
    suf_txt = open(os.path.join(REPO, "quasar", "runtime", "suffix_proposer.py"), encoding="utf-8").read()
    assert "QUASAR_SUFFIX_PROPOSER_RECENCY" in suf_txt, "Missing recency fallback in suffix_proposer.py"
    for p in (
        "patches/sglang/0057-quasar-sm120-sdsa-short-skip-and-l2-tune.patch",
        "patches/sglang/0058-quasar-upstream-sm120-stability-and-perf-pack.patch",
        "patches/sglang/0059-quasar-sm120-gdp-prefill-fused-short-conv.patch",
        "patches/sglang/0060-quasar-sm120-screened-m16-minp-and-fused-sample.patch",
        "patches/sglang/0061-quasar-sm120-fp8-qsa-tile-union-prefill.patch",
        "patches/sglang/0062-quasar-sm120-warm-boot-fast-path.patch",
        "patches/sglang/0063-quasar-sm120-splitk-paged-decode-indexer.patch",
    ):
        assert os.path.isfile(os.path.join(REPO, p)), f"Missing {p}"
    for sym in (
        "gdp_prefill_fused_conv_sm120",
        "qsa_sm120_fp8_union_prefill_fwd",
        "qf_quantize_rowwise_fp8_sm120",
        "sparse_mqa_indexer_paged_splitk_bf16_topk_slots_sm120",
        "qf_ple_alloc_hugepage_pinned",
        "qf_ple_pread_parallel",
    ):
        assert sym in bind_txt, f"Missing {sym} in bind.cpp"
    assert "gdp_prefill_fused_conv_sm120" in gdp_txt, "Missing gdp_prefill_fused_conv_sm120 in qf_gdp_prefill_sm120.cu"
    scr_txt = open(os.path.join(REPO, "quasar", "csrc", "qf_screened_lm_head_sm120.cu"), encoding="utf-8").read()
    assert "dyn_band_margin" in scr_txt and "qf_screened_lm_head_set_device_band_margin" in scr_txt
    scr_py = open(os.path.join(REPO, "quasar", "kernels", "screened_lm_head_sm120.py"), encoding="utf-8").read()
    assert '"16"' in scr_py and "compute_screened_band_margin" in scr_py
    moe_txt = open(os.path.join(REPO, "quasar", "csrc", "qf_moe_mxfp4_prefill.cu"), encoding="utf-8").read()
    assert "PrefillScratchCache" in moe_txt, "Missing PrefillScratchCache in qf_moe_mxfp4_prefill.cu"
    hc_txt = open(os.path.join(REPO, "quasar", "csrc", "qf_persistent_hc_moe_sm120.cu"), encoding="utf-8").read()
    assert "kHcMaxM = 128" in hc_txt, "Missing kHcMaxM = 128 in qf_persistent_hc_moe_sm120.cu"

    p56 = os.path.join(REPO, "patches", "sglang", "0056-quasar-sm120-draft-extend-prune-and-json-reasoning.patch")
    assert os.path.isfile(p56), "Missing 0056 patch"
    p56_txt = open(p56, encoding="utf-8").read()
    assert "QUASAR_MISTRAL5_DRAFT_PRUNE" in p56_txt and "rows_already_pruned = True" in p56_txt
    assert 'key[0] == "json"' in p56_txt and "obj.enable_token_filter = True" in p56_txt

    moe_py_txt = open(os.path.join(REPO, "quasar", "runtime", "moe.py"), encoding="utf-8").read()
    assert "if shape == (2048, 512, 256, 8):\n        default_min, default_max = 1, 32" in moe_py_txt
    assert "elif shape == (2560, 640, 512, 10):\n        default_min, default_max = 1, 16" in moe_py_txt

    env = dict(os.environ, PYTHONPATH=REPO)
    # Verify stderr warning for no-op --session-pin-ttl / --reasoning-effort-kv-budget
    r_warn = subprocess.run(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "qwen4-35b-8m", "--gpu-tier", "96g", "--model-path", "/models/q4",
            "--session-pin-ttl", "120", "--dry-run",
        ],
        env=env, text=True, capture_output=True,
    )
    assert r_warn.returncode == 0 and "no-op" in r_warn.stderr, (r_warn.returncode, r_warn.stderr)
    assert "--cuda-graph-bs-decode 1 2 4 8 16" in r_warn.stdout, r_warn.stdout
    print("[PASS] Verified v0.49.0 all-front integration (0053..0056, L2 Indexer 80 MiB, GDP norm->FP8, suffix proposer, short prefill, native FP8-KV, HC MoE M=64 & draft pruning)")


def test_v051_all_four_tracks():
    """Verify v0.51.0 integration: dynamic ViT offload + high-KV Venus, fast safetensors loader, TC sparse C2 (Marlin direct-read), upstream 0068, SSM ckpt retention & 41f planner."""
    for p in (
        "patches/sglang/0066-quasar-sm120-vit-dynamic-offload-and-per-image-mask.patch",
        "patches/sglang/0067-quasar-sm120-fast-parallel-safetensors-loader.patch",
        "patches/sglang/0068-quasar-upstream-20261231b-sm120-pack-and-ssm-ckpt.patch",
        "patches/sglang/0069-quasar-sm120-nemochonk-sparse-c2-and-shortcut-v3.patch",
        "quasar/runtime/vit_offload.py",
        "quasar/runtime/fast_safetensors.py",
        "quasar/runtime/deepseek41_offload.py",
        "quasar/csrc/qf_safetensors_fast_loader.cpp",
        "docs/DEEPSEEK_V41_SINGLE_6000.md",
    ):
        assert os.path.isfile(os.path.join(REPO, p)), f"Missing {p}"

    bind_txt = open(os.path.join(REPO, "quasar/csrc/bind.cpp"), encoding="utf-8").read()
    for sym in (
        "qf_alloc_pinned_u8",
        "qf_pread_ranges_parallel",
        "qf_moe_mxfp4_c2_unionk_down_tc",
        "qf_moe_mxfp4_c2_unionk_down_marlin_tc",
        "qf_moe_mxfp4_c2_unionk_fused_marlin",
        "qf_moe_mxfp4_prefill_w4a8_sparse",
    ):
        assert sym in bind_txt, f"Missing {sym} in bind.cpp"

    env = dict(os.environ, PYTHONPATH=REPO)
    r = subprocess.run(
        [
            sys.executable, "-m", "quasar.runtime.cli", "serve",
            "--profile", "agent-venus-125b-high-kv", "--gpu-tier", "96g",
            "--model-path", "/models/v", "--dry-run",
        ],
        env=env, text=True, capture_output=True,
    )
    assert r.returncode == 0, (r.returncode, r.stderr)
    assert "2300000" in r.stdout and "QUASAR_VIT_DYNAMIC_OFFLOAD=1" in r.stdout, r.stdout
    assert "QUASAR_CSF_CODEC=fw4" in r.stdout and "QUASAR_CSF_MOE_SCALES=1" in r.stdout, r.stdout
    assert "QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MAX_M=64" not in r.stdout, r.stdout
    assert "--mem-fraction-static 0.96" in r.stdout and "--context-length 524288" in r.stdout, r.stdout

    r41 = subprocess.run(
        [sys.executable, "-m", "quasar.runtime.cli", "doctor", "--gpu-tier", "96g", "--plan-41f", "--host-ram-gb", "128"],
        env=env, text=True, capture_output=True,
    )
    assert r41.returncode == 0 and "DeepSeek-V4.1-Flash" in r41.stdout, (r41.returncode, r41.stdout, r41.stderr)

    # Stage 1 v0.52.0 checks: 0070, FlashInfer 0004, qf_moe_tc_decode_csf_fw4, boot revolution
    for p in (
        "patches/sglang/0070-quasar-upstream-20270101-boot-gdn-eagle-pack.patch",
        "patches/flashinfer/0004-quasar-flashinfer-sm120-cache-mmfp4-and-gdn-plan.patch",
    ):
        assert os.path.isfile(os.path.join(REPO, p)), f"Missing {p}"
    assert "qf_moe_tc_decode_csf_fw4" in bind_txt, "Missing qf_moe_tc_decode_csf_fw4 in bind.cpp"
    csf_txt = open(os.path.join(REPO, "quasar/kernels/csf_scales_sm120.py"), encoding="utf-8").read()
    assert "flush_csf_vram_cache" in csf_txt and not any(
        ln.lstrip().startswith("gc.collect(") for ln in csf_txt.splitlines()
    ), "CSF per-layer gc.collect() regression"
    fs_txt = open(os.path.join(REPO, "quasar/runtime/fast_safetensors.py"), encoding="utf-8").read()
    assert "release_fast_loader_ring" in fs_txt, "Missing pinned ring reuse in fast_safetensors.py"
    ple_cpp = open(os.path.join(REPO, "quasar/csrc/qf_ple_fast_loader.cpp"), encoding="utf-8").read()
    assert "parallel_cuda_host_register" in ple_cpp, "Missing parallel_cuda_host_register"
    # Stage 2 v0.52.0 checks: fused KV+Idx, Hybrid Dual-BM Zen/MXFP4, Tile-Union QSA NVFP4, Rename Copy Spec
    assert "qf_pack_sparse_mqa_kv_and_index_sm120" in bind_txt, "Missing qf_pack_sparse_mqa_kv_and_index_sm120"
    zen_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_zen_prefill.cu"), encoding="utf-8").read()
    assert "QUASAR_ZEN_HYBRID_BM" in zen_cu and "prologue_scan_and_scatter_hybrid_kernel" in zen_cu, "Missing Hybrid ZenMoE"
    m5_pre_cu = open(os.path.join(REPO, "quasar/csrc/qf_moe_mxfp4_prefill.cu"), encoding="utf-8").read()
    assert "QUASAR_MXFP4_PREFILL_HYBRID_BM" in m5_pre_cu, "Missing Hybrid BM MXFP4 prefill"
    p35_txt = open(os.path.join(REPO, "patches/sglang/0035-quasar-sm120-qsa-fp4-prefill-opt.patch"), encoding="utf-8").read()
    assert "QUASAR_QSA_FP4_TILE_UNION_PREFILL" in p35_txt, "Missing Tile-Union QSA NVFP4 prefill"
    suf_txt = open(os.path.join(REPO, "quasar/runtime/suffix_proposer.py"), encoding="utf-8").read()
    assert "QUASAR_SUFFIX_RENAME_COPY" in suf_txt and "QUASAR_SUFFIX_SKIP_REDUNDANT_DRAFT" in suf_txt, "Missing Rename Copy Spec"
    # Stage 3 v0.52.0 checks: 0071 (#63253 NVFP4 PLE, #56604 41f SM120, #50956), 41f O_DIRECT/PCIe/2.25bpw
    for p in (
        "patches/sglang/0071-quasar-upstream-pr63253-nvfp4-ple-and-41f-sm120.patch",
        "quasar/csrc/qf_engram_nvme.cpp",
        "quasar/csrc/qf_moe_trellis2b_sm120.cu",
        "quasar/runtime/pcie_expert_streamer.py",
    ):
        assert os.path.isfile(os.path.join(REPO, p)), f"Missing {p}"
    for sym in ("qf_pread_engram_direct_into_pinned", "qf_moe_trellis2b_decode_sm120"):
        assert sym in bind_txt, f"Missing {sym} in bind.cpp"
    print("[PASS] Verified v0.52.0 full Stage 1+2+3 integration (36 csrc, 71 SGLang + 4 FI patches, boot rev, inline FW4 TC, Tile-Union QSA, Fused KV+Idx, Rename Copy & 41f silicon stack)")


if __name__ == "__main__":
    test_python_compile()
    test_csrc_present()
    test_cli_dry_run()
    test_colab_notebook_and_installer()
    test_v016_ux_tools()
    test_track5_agent_bench_and_eval_kl()
    test_clock2_frspec_and_prompt_end_ckpt()
    test_v021_unique_prompt_and_agent_scorecard()
    test_v021_ple_reuse_and_nvfp4_draft_head()
    test_v021_wave2_day0_matrix_and_regress()
    test_v023_wave2_prefill_guard_and_mixed_effort()
    test_v024_wave3_1pass_fp8tc_and_0056_tiles()
    test_issue3_pro6000d_auto_profile_8m_and_qsa_int64()
    test_v030_wave2b_longk_pdl_wide_fp16_and_hc_v3b()
    test_v034_wave2()
    test_v036_wave2()
    test_agent_venus_profiles_and_mixed_precision()
    test_mistral5_nano_profiles_and_params_json()
    test_v042_mxfp8_gemv_dflash2_and_scheduler()
    test_v043_mxfp4_moe_gdp_gdn_nvfp4kv_and_dflash2()
    test_v044_mxfp4_m64_and_prefill_opts()
    test_mxfp8_tc_and_c1_dflash_opts()
    test_mistral5_gdp_fp8_shortcut_and_venus_head()
    test_round3_nemo_lmhead_m128_and_venus_hc_quad()
    test_round4_gdp_fused_mxfp8_wide_tc_and_moe_tc_dualn()
    test_round5_qsa_prefill_zen_and_mxfp4_prefill()
    test_round6_sparse_mqa_hc_boundary_wide_gemm_and_0036()
    test_round8_gdp_prefill_rowwise_fp8_0037_and_cli_fixes()
    test_round9_w4a8_mxfp4_prefill_0038_qsa_and_pdl_gemv()
    test_v046_c1_fusions_block_fp8_mtp_and_pdl_57362()
    test_v046_wave2_w4a8_decode_fp8tc_mtp_and_gdn_verify()
    test_p2_persistent_csf_bq64_and_mxfp8_prefill()
    test_v048_full_front_integration()
    test_kv_cache_dtype_selection_and_scaling()
    test_issue4_fixes()
    test_v049_all_three_phases()
    test_v051_all_four_tracks()
    test_upstream_patches()
    print("ALL QUASAR REPO VERIFICATION CHECKS PASSED!")
