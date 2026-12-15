# Quasar Architecture

**Quasar** (**Q**wen **S**parse **A**ttention + **R**untime) is an independent, Apache-2.0 inference distribution built directly on upstream **SGLang** (`3f85a4d3`) and **FlashInfer `0.7.6.post1`**, engineered for maximum efficiency on **NVIDIA Blackwell SM12x GPUs** (**RTX PRO 6000 96 GB**, **RTX PRO 6000D 84 GB**, **RTX PRO 5000 72/48 GB**, **RTX 5090 32 GB**, **DGX Spark / GB10 128 GB UMA**, and **multi-GPU `--tp N`**) with graceful fallback on SM90/SM100.

## Why Leave Downstream Wrappers?

Previously, our RTX PRO 6000 production stack ran 38 bind-mounted overlay files on top of a downstream fork. Upstream `sgl-project/sglang` (`3f85a4d3`) already includes the foundational stack:

- `torch==2.14.1+cu130` + `flashinfer-python[cu13]==0.7.6.post1` + matched `flashinfer-jit-cache==0.7.6.post1` + `tilelang==0.1.12`
- `#50306` (zero host-sync GDN prefill + 4-variant startup prewarm), `#43032` (packed varlen PLE Layer-2 short conv), `#50622` & `#53163` (zero-sync QSA extend & FA2 scratch lifetime pin), `#54463` (`causal_conv1d_triton` prefetch ring), `#50449` (`qwen3_coder` strict JSON guard), `#52560` (Anthropic multi-turn thinking), and `shortest_prefill_chunk_limit`.

Quasar replaces fragile overlays with a clean Python + SM12x CUDA package (`quasar/`) plus **17 sequential, CI-verified surgical patches** (`patches/sglang/0001`–`0017`) against pinned upstream SGLang.

## Core Subsystems

```text
quasar/
├── csrc/                        # AOT-compiled SM12x (QUASAR_CUDA_ARCHS=12.0a / 12.0a;12.1a) CUDA kernels
│   ├── qf_moe.cu                # Dual-shape (<2560,640,10> & <2048,512,8>) T=1..8 W4A4 decode MoE
│   ├── qf_moe_tc.cu             # Dual-shape T=9..64 hardware block-scaled FP4 TC MoE (bit-exact to CUTLASS)
│   ├── qf_gemv.cu               # Low-M SM120 GEMV support
│   ├── mc_topk.cuh              # Multi-CTA QSA decode Top-512
│   └── bind.cpp / build.py      # Multi-arch SM12x PyTorch C++ extension builder
├── kernels/                     # Triton / Python SM12x kernels
│   ├── qsa_fp4_sparse_decode.py # In-place NVFP4 QSA sparse decode (zero KV scratch, PDL, empty-split skip)
│   ├── nvfp4_kv.py              # Storage-only QSA NVFP4 KV cache + vectorized tl.interleave PDL gather
│   ├── hc_mix2_triton.py        # Rowwise-FP8 HC mix + layer-boundary fusion (K0 registers, cos=1.000000)
│   ├── hc_mix_wide.py           # 1..64 row wide decode HC mix + boundary apply
│   ├── hc_mix_prefill.py        # Prefill fused RMSNorm + FP8-TC hc_mix (hs=2560 & hs=2048)
│   ├── sm120_online_fp8.py      # Online rowwise-FP8 dense quantization + FR-Spec row selector
│   ├── w8a16_gemv.py            # SM120 W8A16 GEMV (1..16 rows, dynamic multi_processor_count planning)
│   ├── wide_gemm.py             # Wide W8A16 GEMM (17..128 rows, PDL + L2-cold SM120 tuned)
│   └── block_verify.py / fused_draft_sample.py / gdn_prep.py
└── runtime/
    ├── hardware.py              # Live CUDA / nvidia-smi probe, GPU-tier auto-sizing, `quasar doctor`
    ├── moe.py                   # SM12x + TP=1 gated SiLU FP4 MoE dispatch hook (auto-fallback on TP>1/SM90/SM100)
    ├── bench.py                 # Zero-dependency benchmark + dual-color VL gate + `--compare` A/B gate
    ├── cli.py                   # `quasar info | doctor | build-kernels | serve | bench`
    └── qfuse/                   # Startup self-verification & contract harness
```

## Design Principles

1. **Bit-exact where possible, strictly measured where quantized**: Every kernel is verified against reference (`max_diff=0` for `qf_moe_tc`, `nvfp4_kv`, `sparse_gqa_prefill_sm120`; `cos=1.000000` for rowwise-FP8 HC boundary fusion; dual-color `vl_red_blue_png` + multi-turn Anthropic + needle gates in `quasar bench`).
2. **Honest L2-cold & end-to-end A/B pruning**: Features that fail to improve live SM120 end-to-end throughput or headroom are disabled by default (e.g., `QUASAR_FUSED_DRAFT_SAMPLE=0`, `SGLANG_OPT_GDN_FLASHINFER_PREFILL_FUSION=0`).
3. **Hardware-aware by default**: `quasar serve` and `scripts/serve.sh` auto-detect your GPU tier (96 GB PRO 6000 → 1.71M KV on Qwen3.8 / 4M–12M on Qwen4-35B; 84 GB PRO 6000D → ~750K–1.0M KV on Qwen3.8 / 4M–8M on Qwen4-35B; 48/32 GB → auto PLE/embed offload; multi-GPU `--tp N`). See [HARDWARE.md](HARDWARE.md).
