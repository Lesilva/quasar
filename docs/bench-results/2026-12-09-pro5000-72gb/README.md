# RTX PRO 5000 Blackwell 72GB: v0.19.6 native-install baseline

Community hardware submission, measured 2026-12-09. Results-only; no runtime changes proposed. Collected and audited with AI-agent assistance; raw responses and a recomputation script are included.

**Scope:** a native, non-Docker **v0.19.6 baseline**, not a claim about the latest/optimal Quasar. The actual FlashInfer package is **0.7.5.post1**, downgraded by upstream SGLang dependency resolution during installation; this does **not** match Quasar's recommended 0.7.6.post1. We preserved the tested environment rather than silently changing it during comparison. AOT `qfuse_ext` and `flashinfer-jit-cache` were not installed. Please treat these as qualified baseline data, not an optimal-config leaderboard replacement.

## Hardware and deployment

- 2× RTX PRO 5000 Blackwell 72GB installed; **one GPU per deployment**, no TP. 73,415MiB visible per GPU, 300W power limit. Host RAM 249.4GiB visible, Ubuntu 24.04, driver 595.99.02.
- Quasar v0.19.6, upstream SGLang pinned to `3f85a4d36a7c8ba06847b25a3ed042e4479e9699` plus all 29 v0.19.6 patches; torch 2.14.1+cu130; sglang-kernel 0.4.11; transformers 5.19.0.
- Quasar `qwen4-35b-1m`, tier `72g`, `mem_fraction_static=0.93`, `max_running_requests=16`, `mamba=64`, **3,000,000 NVFP4 KV tokens**, context length 1,048,576.
- Target `RadixArk/Qwen4-35B-A3B-NVFP4`, draft `RadixArk/Qwen4-35B-A3B-Dflash2` (ModelScope mirror); DFlash2 fixed block size **8**, draft KV ring enabled. No adaptive-width setting supplied. PLE tensor placement was not independently audited.
- Comparator: existing Strata 0.1.75.2 community build, Qwen4 UD-Q6_K_XL GGUF, int8 KV, two serving slots, context 1,048,576. Production configuration was not changed.
- Running Quasar GPU use approximately 47,500MiB (snapshot, **not** a sampled peak).

## A. Built-in `quasar bench --suite long --max-tokens 256`

Earlier run on the same installed environment. `5/5` built-in functional gates passed (math, Chinese thinking, tool call, two-color vision, Anthropic two-turn). Complete aggregate JSON: [bench-long.json](bench-long.json). These are suite checks, not a comprehensive quality evaluation.

| Metric | Result |
|---|---:|
| C1 T=0 aggregate | 327.8 tok/s |
| C1 T=0 client decode estimate, excluding TTFT | 356.4 tok/s |
| C16 T=0 aggregate | 1,170.4 tok/s |
| C16 T=0.7 aggregate | 1,327.6 tok/s |
| Needle 128,095 tokens | HIT; TTFT 6.069s; input/TTFT 21,107.3 tok/s |
| Needle 388,464 tokens | HIT; TTFT 19.250s; input/TTFT 20,179.8 tok/s |

`input/TTFT` is a client-observed apparent input rate, **not** an engine-internal prefill timer. Concurrency sweep and long-context needle methodologies differ: the latter uses diverse synthetic haystacks. No claim that this concurrency sweep has stricter cache handling than another community card.

## B. Paired deployment comparison, three rounds (audit-revised second run)

**Published-file mapping:** `raw/`, `summary.json` and `summary.csv` in this directory are the audit-revised **second run** (locally named `raw-v2/`, `summary-v2.json/csv`). First-run historical A/B data are not included here. `bench-long.json` is explicitly the earlier standalone built-in suite, not a paired-run file.

120 requests, 60 exact prompt pairs, 60 batches. Every pair has identical input tokens and JSON request parameters except `model`. Order per round S→Q / Q→S / S→Q; each batch completed before measuring the other deployment. Different prompts across rounds and slots. Same-host stdlib HTTP client using true SSE. Thinking disabled (`reasoning_effort=none`, `enable_thinking=false`), temperature 0.

This is a **deployment comparison, not an isolated engine benchmark**: quantization, KV format, draft implementation, slot limit, GPU index and output text differ. Fixed cards were not swapped. A mid-run clock/temperature snapshot was GPU0 2355MHz/57°C, GPU1 2557MHz/52°C, so not every difference can be attributed to engine software. Services share CPU/RAM; unrelated production traffic was not forcibly blocked.

### Fixed-512-token short output throughput

Aggregate = total reported completion tokens divided by batch wall time, including thread-pool scheduling, network, first-token latency, queueing and stream completion; result serialization/writes occur after timing. No simultaneous-arrival barrier. Median and min–max across three batches. All 84 short outputs end at `finish_reason=length`; these are deliberately truncated speed probes, **not accepted complete programs/stories**.

| Workload | C | Strata aggregate tok/s (median; range) | Quasar aggregate tok/s (median; range) | Q/S median ratio |
|---|---:|---:|---:|---:|
| Code | 1 | 441.4; 417.8–457.8 | 680.4; 590.0–692.4 | 1.54× |
| Code | 2 | 418.9; 409.5–427.8 | 1052.5; 1025.2–1132.8 | 2.51× |
| Code | 4 | 433.6; 431.7–443.3 | 1683.2; 1662.0–1723.3 | 3.88× |
| Chinese prose | 1 | 221.1; 216.8–233.3 | 201.5; 190.9–204.7 | 0.91× |
| Chinese prose | 2 | 269.5; 253.4–274.5 | 360.1; 346.5–376.6 | 1.34× |
| Chinese prose | 4 | 260.1; 256.1–268.7 | 614.3; 589.6–616.7 | 2.36× |

### Long-context retrieval and client first-nonempty-text-event latency

Reuses v0.19.6 `build_diverse_haystack` with deterministic seeds and unique needle strings. These are **synthetic** engineering records, not natural-document corpus measurements. All 36 retrieval responses were exact matches and ended at `finish_reason=stop` (18/18 per deployment). C2 TTFT median is across six requests, including queueing; it is not bare kernel prefill time.

| Input tokens | C | Strata TTFT median (s) | Quasar TTFT median (s) | Exact HITs per deployment |
|---|---:|---:|---:|---|
| 31,764–31,889 | 1 | 3.137 | 1.292 | 3/3 |
| 31,808–31,871 | 2 | 4.752 | 1.946 | 6/6 |
| 127,957–128,092 | 1 | 12.690 | 5.518 | 3/3 |
| 127,909–128,165 | 2 | 19.478 | 8.329 | 6/6 |

### Recompute / audit

```sh
tar -xzf raw.tar.gz
python3 summarize.py raw recomputed.json
```

- [summary.json](summary.json), [summary.csv](summary.csv): all groups, aggregate throughput ranges, and first-text-event latency summaries.
- [raw.tar.gz](raw.tar.gz): all 120 per-request payloads, text, SSE events/timestamps, usage, finish reasons and Strata timings; 60 batch records; hardware/package snapshots. No credentials included.
- [run_ab.py](run_ab.py): harness, imports the fixed v0.19.6 haystack builder; endpoint/model paths are deployment-specific and must be adapted when reproducing elsewhere.
- [summarize.py](summarize.py): checks exact paired payloads (except model), prompt SHA-256/token counts, SSE timing arithmetic, output caps and exact needle strings. [validation.json](validation.json) records negative controls rejecting wrong hashes, wrong needles and missing batches.
- [server-excerpt.txt](server-excerpt.txt): Quasar load/prefill excerpts. All 743 recorded prefill batches show `#cached-token: 0`. Quasar SSE usage does **not** expose per-request cached tokens; Strata reports zero for all 60 requests. No request-ID correlation is available for those log lines, so this only means no nonzero cache count was observed in the saved log range, not per-request proof of a controlled cold-cache run.
- No client decode comparison is used for the paired suite: speculative SSE chunks can contain multiple tokens. A raw debug estimate is not a per-token timing measurement. The original built-in suite retains its own labeled client estimate; do not mix it with aggregate throughput.
- The audit-revised harness records `[DONE]` as `done_seen` and valid finish reasons. Recompute rebuilds content/reasoning/usage/timings/finish from SSE events, checks monotonic timestamps and batch membership, then validates pairing and exact retrieval.
- Ratios in the table are ratios of medians, not medians of paired ratios; all three paired ratios per cell are in `summary.json`.

## Limits / not run

- Quantized target equivalence and complete-output task quality **not established**; different output text may have different speculative acceptance.
- No full 1M retrieval/concurrency qualification, 24h soak, two-GPU TP, HiCache L2/L3, AOT-kernel or optimal-config tuning. Configured 1M is not proof of tested 1M.
- Built-in suite was a separate earlier run; paired custom suite used 512-token short outputs and ≤128K long inputs. Do not merge these as one benchmark score.
- Three repetitions only; min–max is descriptive, not a confidence interval. In this revised run Strata was faster on all three single-stream Chinese-prose batches; this does not establish a stable general writing-performance advantage.
- GPU1 service was stopped and its lease released after the run; existing GPU0 production remained running. No deployment change is proposed.
