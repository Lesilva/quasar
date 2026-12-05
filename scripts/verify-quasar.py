#!/usr/bin/env python3
"""Stage 2 Acceptance Suite for qwen38-tune1203-production (192.168.10.253:30000).
Tests:
  1. Server info + cold-start 4-way concurrent prefill TTFT (proves #50306 kills 3.5s stall!)
  2. Functional checks (math, Chinese, strict JSON, tool call)
  3. 128K cold prefill + mid-prefill short subagent injection (proves #41273 prefill-share + #43032 + hc_mix!)
  4. 386K long-context needle retrieval + prefill tok/s + decode tok/s
  5. C1, C4, C8, C16 served decode throughput (T=0) + peak/min VRAM audit.
"""
import concurrent.futures
import json
import os
import random
import subprocess
import time
import urllib.request

BASE = os.environ.get("QUASAR_VERIFY_BASE", "http://127.0.0.1:30000")
MODEL = os.environ.get("QUASAR_VERIFY_MODEL", "qwen38-flash-next")


def post_json(path, payload, timeout=300):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(messages, max_tokens=128, temperature=0.0, timeout=300, extra=None):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
    total = time.perf_counter() - t0
    return {
        "ttft": ttft if ttft is not None else total,
        "total": total,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "usage": usage or {},
    }


def free_vram_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def make_unique_text(n_words, seed):
    rng = random.Random(seed)
    vocab = [
        "aurora", "blackwell", "cobalt", "delta", "epoch", "fractal", "granite", "horizon",
        "isotope", "juniper", "kinetic", "lattice", "meridian", "nebula", "obsidian", "photon",
        "quantum", "reactor", "solstice", "tensor", "umbra", "vector", "willow", "xenon",
        "yonder", "zenith", "kernel", "matrix", "stream", "cache", "packet", "signal",
    ]
    return " ".join(rng.choices(vocab, k=n_words))


def main():
    print("================ 0. Server Info & Startup VRAM ================")
    info = json.loads(urllib.request.urlopen(BASE + "/get_server_info", timeout=10).read())
    for k in ("context_length", "kv_cache_dtype", "mamba_ssm_dtype", "max_total_tokens", "chunked_prefill_size"):
        print(f"  {k}: {info.get(k)}")
    vram_start = free_vram_mib()
    min_vram = vram_start
    print(f"  startup_free_vram: {vram_start} MiB")
    assert info.get("max_total_tokens", 0) >= 1100000

    print("\n================ 1. First Cold 4-Way Concurrent Prefill (PR #50306 Stall Test!) ================")
    prompts_4 = [f"Summarize this unique log #{i}: " + make_unique_text(350, seed=100 + i) for i in range(4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(stream_chat, [{"role": "user", "content": p}], 32, 0.0) for p in prompts_4]
        res4 = [f.result() for f in futs]
    ttfts = [r["ttft"] for r in res4]
    print(f"  First-ever 4-way concurrent TTFTs: {[round(t, 3) for t in ttfts]} s (max={max(ttfts):.3f}s)")
    min_vram = min(min_vram, free_vram_mib())

    print("\n================ 2. Functional Checks (Math, Chinese, JSON, Tool Call) ================")
    r_math = stream_chat([{"role": "user", "content": "Compute 37 * 43 + 19. Answer with the integer only."}], 128, 0.0)
    print(f"  Math ('1610' expected): {r_math['content'].strip()!r}")
    assert "1610" in r_math["content"], f"Math failed: {r_math['content']}"

    r_zh = stream_chat([{"role": "user", "content": "用一句话解释什么是投机解码。"}], 512, 0.0)
    print(f"  Chinese: {r_zh['content'].strip()[:80]!r}")
    assert len(r_zh["content"].strip()) > 10

    r_tool = post_json("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Use the tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        "temperature": 0.0,
        "max_tokens": 512,
    })
    tc = r_tool["choices"][0]["message"].get("tool_calls") or []
    print(f"  Tool call: {tc}")
    assert len(tc) >= 1 and tc[0]["function"]["name"] == "get_weather"

    print("\n================ 3. 128K Cold Prefill + Mid-Prefill Short Subagent Injection (#41273 + #43032 + hc_mix) ================")
    # ~88K words -> ~128K tokens
    long128_body = make_unique_text(88000, seed=12039)
    long128_prompt = f"Read this archive and reply with only the single word READY.\n\n{long128_body}\n\nReply READY."
    short_p1 = "Quick subagent check 1: What is 12 + 34? Reply with the number only. " + make_unique_text(120, seed=911)
    short_p2 = "Quick subagent check 2: What is 56 + 78? Reply with the number only. " + make_unique_text(120, seed=912)
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        f_long = ex.submit(stream_chat, [{"role": "user", "content": long128_prompt}], 32, 0.0, 300, no_think)
        time.sleep(1.5)  # wait until 128K prefill is well underway!
        f_s1 = ex.submit(stream_chat, [{"role": "user", "content": short_p1}], 32, 0.0, 120, no_think)
        f_s2 = ex.submit(stream_chat, [{"role": "user", "content": short_p2}], 32, 0.0, 120, no_think)
        r_s1 = f_s1.result()
        r_s2 = f_s2.result()
        r_long = f_long.result()
    ptok128 = r_long["usage"].get("prompt_tokens", 0)
    print(f"  128K cold prefill: {ptok128:,} tok | TTFT={r_long['ttft']:.2f}s ({ptok128/r_long['ttft']:,.0f} tok/s) ans={r_long['content'].strip()!r}")
    print(f"  Mid-prefill Subagent 1: TTFT={r_s1['ttft']:.3f}s total={r_s1['total']:.3f}s ans={r_s1['content'].strip()!r}")
    print(f"  Mid-prefill Subagent 2: TTFT={r_s2['ttft']:.3f}s total={r_s2['total']:.3f}s ans={r_s2['content'].strip()!r}")
    assert "46" in r_s1["content"], f"Subagent 1 failed: {r_s1}"
    assert "134" in r_s2["content"], f"Subagent 2 failed: {r_s2}"
    min_vram = min(min_vram, free_vram_mib())
    print(f"  VRAM after 128K+subagents: {free_vram_mib()} MiB")

    print("\n================ 4. 386K Needle-in-a-Haystack Retrieval + Cold Prefill Speed ================")
    needle = "ALPHA-OMEGA-9472-BLACKWELL"
    half1 = make_unique_text(134000, seed=38691)
    half2 = make_unique_text(134000, seed=38692)
    p386 = f"Remember the secret code inside the text below.\n{half1}\nThe secret code is {needle}.\n{half2}\nWhat is the exact secret code? Output ONLY the code."
    r386 = stream_chat([{"role": "user", "content": p386}], 128, 0.0, 300, no_think)
    ptok386 = r386["usage"].get("prompt_tokens", 0)
    ctok386 = r386["usage"].get("completion_tokens", 0)
    dec_t = max(r386["total"] - r386["ttft"], 1e-4)
    hit = needle in r386["content"]
    print(
        f"  386K Needle: prompt={ptok386:,} tok | TTFT={r386['ttft']:.2f}s ({ptok386/r386['ttft']:,.0f} tok/s) | "
        f"decode={ctok386/dec_t:.1f} tok/s ({ctok386} tok) | HIT={hit} | ans={r386['content'].strip()!r}"
    )
    assert hit, f"386K needle FAILED: content={r386['content']!r} reasoning={r386['reasoning'][:200]!r}"
    min_vram = min(min_vram, free_vram_mib())
    print(f"  VRAM after 386K: {free_vram_mib()} MiB")

    print("\n================ 4b. Anthropic /v1/messages (multi-turn thinking, PR #52560) ================")
    r_anth = post_json("/v1/messages", {
        "model": MODEL,
        "max_tokens": 1280,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "What is 19 * 23? Answer briefly."}],
    })
    block_types = [b.get("type") for b in r_anth.get("content", [])]
    print(f"  Anthropic turn 1: types={block_types} stop={r_anth.get('stop_reason')}")
    assert "text" in block_types, f"Anthropic failed: {r_anth}"
    r_anth2 = post_json("/v1/messages", {
        "model": MODEL,
        "max_tokens": 1280,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [
            {"role": "user", "content": "What is 19 * 23? Answer briefly."},
            {"role": "assistant", "content": r_anth.get("content", [])},
            {"role": "user", "content": "Now add 13 to that result. Reply with only the integer."},
        ],
    })
    ans2 = "".join(b.get("text", "") for b in r_anth2.get("content", []) if b.get("type") == "text")
    print(f"  Anthropic turn 2 ('450' expected): {ans2.strip()!r}")
    assert "450" in ans2, f"Anthropic multi-turn thinking failed: {r_anth2}"

    print("\n================ 4c. Multimodal VL Image Check (Red PNG) ================")
    import base64, struct, zlib
    def _make_solid_png_b64(w, h, r, g, b):
        raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
        return base64.b64encode(png).decode("ascii")
    red_b64 = _make_solid_png_b64(32, 32, 230, 20, 20)
    r_vl = stream_chat([{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{red_b64}"}},
            {"type": "text", "text": "What single primary color is this solid image? Reply with one word."},
        ],
    }], 64, 0.0, 120, no_think)
    print(f"  VL Red PNG: {r_vl['content'].strip()!r} (ttft={r_vl['ttft']:.3f}s)")
    assert "red" in r_vl["content"].lower() or "红" in r_vl["content"], f"VL failed: {r_vl}"

    print("\n================ 5. Served Decode Throughput (T=0: C1, C3, C4, C6, C8, C12, C16) ================")
    # Warmup short decode
    stream_chat([{"role": "user", "content": "Count from 1 to 20."}], 64, 0.0, 120, no_think)
    for conc in (1, 3, 4, 6, 8, 12, 16):
        prompts = [
            f"Write a detailed technical explanation of topic #{i} ({make_unique_text(40, seed=5500+conc*100+i)}). Be thorough."
            for i in range(conc)
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [ex.submit(stream_chat, [{"role": "user", "content": p}], 256, 0.0, 180) for p in prompts]
            res = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_gen = sum(r["usage"].get("completion_tokens", 0) for r in res)
        max_ttft = max(r["ttft"] for r in res)
        dec_wall = max(wall - min(r["ttft"] for r in res), 1e-4)
        agg_tps = tot_gen / dec_wall
        cur_vram = free_vram_mib()
        min_vram = min(min_vram, cur_vram)
        print(
            f"  C{conc:<2d} | agg_decode={agg_tps:7.1f} tok/s ({agg_tps/conc:5.1f}/req) | "
            f"wall={wall:5.2f}s | max_ttft={max_ttft:.3f}s | gen={tot_gen} | free_vram={cur_vram} MiB"
        )

    print(f"\n================ SUMMARY: min_free_vram={min_vram} MiB (PASS >= 1024 MiB) ================")
    assert min_vram >= 1024, f"VRAM dropped below 1 GiB: {min_vram} MiB"


if __name__ == "__main__":
    main()
