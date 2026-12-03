# Quasar Architecture

**Quasar** (**Q**wen **S**parse **A**ttention + **R**untime) is an independent, Apache-2.0 inference distribution built directly on upstream **SGLang** (`main`) and **FlashInfer 0.7.5+**, engineered specifically to maximize single-GPU **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, SM120, 350 W)** efficiency for hybrid long-context + multi-subagent workloads.

## Why Leave Downstream Wrappers?

Previously, our RTX PRO 6000 production stack ran 38 bind-mounted overlay files on top of Pennyroyal (`0.5.19` + `FlashInfer 0.7.0.post1`). By December 2026, upstream `sgl-project/sglang` (`79bc8ce8`) had already merged most foundational fixes:

- `torch==2.14.1` + `flashinfer_python[cu13]==0.7.5.post1` (including FlashInfer `#9357` persistent SM12x GDN prefill disk cache)
- `#50306` (zero host-sync GDN prefill + 4-variant startup prewarm)
- `#43032` (packed varlen PLE Layer-2 short conv)
- `#50622` & `#53163` (zero-sync QSA extend & CUDA-graph FA2 scratch lifetime pin)
- `#54463` (`causal_conv1d_triton` 8-token prefetch ring)
- `#50449` (`qwen3_coder` strict JSON parser guard)
- `shortest_prefill_chunk_limit` (native multi-agent prefill sharing) + `block_verify`

Quasar replaces 38 fragile bind mounts with a clean, first-class Python + SM120 CUDA package (`quasar/`) plus minimal surgical patches (`patches/sglang/`) against pinned upstream SGLang.

## Core Subsystems

```text
quasar/
├── csrc/                    # AOT-compiled SM120 (sm_120a) native CUDA kernels
│   ├── qf_moe.cu            # T=1..8 single-kernel W4A4 decode MoE
│   ├── qf_moe_tc.cu         # T=9..64 hardware block-scaled FP4 TC MoE (100% bit-exact to CUTLASS)
│   ├── mc_topk.cuh          # Multi-CTA QSA decode Top-512
│   └── bind.cpp / build.py  # PyTorch C++ extension builder
├── kernels/                 # Triton / Python SM120 kernels
│   ├── nvfp4_kv.py          # QSA NVFP4 KV cache (storage-only FP4, fused K+V gather-dequant to FP8)
│   ├── sm120_online_fp8.py  # Online FP8 dense quantization (fits 71 GiB model + 1.58M KV in 96 GB)
│   ├── w8a16_gemv.py        # SM120 W8A16 GEMV (1..16 rows)
│   ├── wide_gemm.py         # Wide W8A16 GEMM (17..64 rows, PDL + L2-cold SM120 tuned)
│   ├── hc_mix_prefill.py    # Prefill fused RMSNorm + FP8-TC hc_mix (+5.21 ms/chunk @ M=2048)
│   ├── hc_mix_wide.py       # 1..64 row wide decode HC mix
│   ├── block_verify.py      # FR-Spec 96K Split-V exact Block Verification (float64 L1=1.32e-16)
│   ├── fused_draft_sample.py# 2-kernel Split-V fused draft sampler (~5x faster on 96K vocab)
│   └── gdn_prep.py          # 6-in-1 GDN prefill prep fusing in-register l2norm(q/k)
└── runtime/
    ├── moe.py               # Native gated SiLU FP4 MoE dispatch hook for SGLang
    ├── cli.py               # `quasar info | build-kernels | serve` CLI
    └── qfuse/               # Startup 49/49 self-verification & contract harness
```

## Design Principles

1. **Bit-exact where possible, strictly measured where quantized**: Every kernel ships with parity checks (`torch.equal` for `qf_moe_tc`, `nvfp4_kv` gather, `qwen4_short_conv`, `causal_conv1d`, `gdn_prep`; cosine/KLD measurements for `hc_mix_prefill` FP8-TC).
2. **L2-cold HBM truth**: All SM120 decode microbenchmarks flush 192 MB (>2× PRO 6000's 96 MB L2) before every CUDA-graph replay so memory-bound kernels are never judged by L2-warm artifacts.
3. **Single-GPU 96 GB / 350 W first**: Every default in `quasar serve` is tuned for 1× RTX PRO 6000 (96 GB VRAM, 350 W power cap, 89 GiB host RAM, 524K context + 1.58M KV pool + 16 concurrent agents).
