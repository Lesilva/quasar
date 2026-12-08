<p align="center">
  <img src="assets/quasar-logo-set/quasar-github-banner-16x9.png" alt="Quasar — Blackwell SM12x 高性能开源推理引擎" width="840" />
</p>

<h1 align="center">Quasar</h1>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <strong>专为 NVIDIA Blackwell SM12x 打造的独立开源大模型推理发行版（单卡 & 多卡）</strong><br/>
  NVFP4 KV 池 (1.71M–8M) · 原生 SM120 FP4 Tensor Core MoE · DFlash2 & NEXTN · QSA 524K–1M · 内存 L2 NVFP4 HiCache
</p>

<p align="center">
  直接构建于上游 <a href="https://github.com/sgl-project/sglang">SGLang</a> + <a href="https://github.com/flashinfer-ai/flashinfer">FlashInfer 0.7.6+</a> 之上，无第三方下游分支绑定。
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Lesilva/quasar/blob/main/notebooks/Quasar_Colab_G4.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="一键在 Google Colab G4 (RTX PRO 6000 96 GB) 部署 Quasar" />
  </a>
  <a href="https://github.com/Lesilva/quasar/pkgs/container/quasar">
    <img src="https://img.shields.io/badge/GHCR-ghcr.io%2Flesilva%2Fquasar%3Alatest-2563eb?logo=docker&logoColor=white" alt="GHCR 预构建镜像" />
  </a>
  <a href="docs/CLOUD_DEPLOY.md">
    <img src="https://img.shields.io/badge/云端部署-RunPod_%7C_Vast.ai-7c3aed" alt="RunPod & Vast.ai 零构建模板" />
  </a>
  <a href="docs/BENCHMARKS.md">
    <img src="https://img.shields.io/badge/天梯榜-SM12x_实测榜单-10b981" alt="社区硬件实测天梯榜" />
  </a>
</p>

---

## 为什么选择 Quasar？

**Quasar**（*Qwen Sparse Attention Runtime*）是一个 Apache-2.0 独立开源推理栈，基于上游 SGLang + FlashInfer，专门针对新一代混合稀疏注意力 + 线性注意力 MoE 模型（**Qwen3.8 Flash-Next 524K**、**Qwen4-35B-A3B Native 1M** 及后续新尺寸 Qwen4）在 **Blackwell SM12x 显卡**上的多 Agent 并发吞吐与长上下文显存效率打造；同时也通过 `--profile generic` 自动识别量化格式，开箱兼容 **Llama / DeepSeek / Gemma / Qwen3（BF16 / FP8 / NVFP4）** 等通用模型。

内置 `quasar doctor` 硬件自动探测与显存自适应规划，开箱支持：
- **RTX PRO 6000 Blackwell (96 GB)** & **Google Colab G4 (AI Pro / AI Ultra)**
- **RTX PRO 6000D (84 GB, 156 SM)**（单卡直接跑 524K Qwen3.8 + 4M–6M KV Qwen4-35B）
- **RTX PRO 5000 (72 GB / 48 GB)**、**RTX 5090 / 5090D (32 GB)**（已全面解锁 `0.18 GB` DFlash2 Ring）
- **DGX Spark / GB10 (128 GB UMA, SM121)**、**多卡 `--tp 2 / 4 / 8`**，并在 **SM121 / SM100 (B200) / SM90 (H100)** 上严格按算力门控、安全回退不崩溃。

---

## 30 秒极速上手

### 方式一：Google Colab G4 一键白嫖/消费计算点（RTX PRO 6000 96 GB，零本地显卡）

开通了 **Google AI Pro** 或 **Google AI Ultra**（每月赠送 1000–2000 Colab 计算点）？点击顶部 **Open in Colab** 徽章（详见 [docs/COLAB.md](docs/COLAB.md)），约 3 分钟即可在 **96 GB RTX PRO 6000 + ~177 GB 内存** 上拉起 Quasar，自动生成带 `sk-quasar-...` 密钥的公网 OpenAI & Anthropic API，**直接接入 Claude Code / Cursor / Open WebUI**！

### 方式二：零 Docker 一键原生安装 + Ollama 式一条命令起服

```bash
# 1. 自动安装独立 Python 3.12 环境 + 0.5 秒下载预编译 SM120 内核（无需 nvcc 漫长编译）
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash

# 2. 硬件自检（自动识别 6000 / 6000D / 5090 / GB10 并给出最佳显存配置）
quasar doctor

# 3. Ollama 式一条命令自动下载权重、匹配显存参数并启动服务
quasar run qwen4-35b-8m-dflash  # 8.0M NVFP4 KV + 0.18 GB DFlash2 Ring（多并发最高 2,310+ tok/s）
# 或：
quasar run qwen4-35b-dmtp       # DMTP (原生 MTP T1 + 双锚点 DFlash2, 556-584 tok/s 单路)
quasar run qwen4-35b-8m         # 单卡 96GB 解锁 8,000,000 NVFP4 KV 池！
quasar run qwen38               # Qwen3.8-524K (qwen38-flash-next, 单卡 1.71M KV)
```

### 方式三：一条命令接入 Claude Code / Cursor / Open WebUI

```bash
# 自动生成（或 --exec 直接拉起）Claude Code 接入 Quasar（支持本地与 Colab 隧道！）
quasar connect claude-code --url http://127.0.0.1:30000
quasar connect claude-code --url https://xxxx.trycloudflare.com --api-key sk-quasar-... --exec

# 一键获取 Cursor / Cline / Open WebUI / Python SDK 配置
quasar connect cursor
quasar connect open-webui
```

### 方式四：零编译直接拉取 GHCR 镜像 (`Docker Compose` + `quasar switch`)

```bash
# 直接拉取官方预构建 ghcr.io/lesilva/quasar:latest（无需本地构建！）+ Open WebUI
QUASAR_MODEL_DIR=/path/to/qwen4-35b-a3b-nvfp4 docker compose up -d
# Open WebUI: http://localhost:8080  |  Quasar API: http://localhost:30000/v1

# 一条命令热切换生产容器模型（自动等 /health 就绪并输出接入命令）
quasar switch qwen4-35b-dflash --model-dir /models/qwen4-35b-a3b-nvfp4 --draft-dir /models/qwen4-35b-a3b-dflash2
quasar switch qwen38           --model-dir /models/qwen38-nvfp4
```

### 方式五：实时终端监控 + 一键生成暗黑风跑分晒卡 SVG

```bash
# 实时终端监控面板（tok/s 波形、Spec Accept Length、NVFP4 KV 占用、GPU 功耗/温度/显存）
# 实时终端监控仪表盘
quasar top

# 一行开启 L3 NVMe fast_file 前缀持久化（跨重启 0.898 秒冷恢复 146K 上下文！）
quasar run qwen4-35b-dflash --hicache-nvme /mnt/nvme/quasar-hicache

# 运行内置真 SSE 流式并发扫描（实测 TTFT/TPOT/ITL）+ 多样化非重复长文本大海捞针测试
quasar bench --suite long --out bench.json --card bench.svg --power-w 350 --kv-pool "8.0M NVFP4"
```

---

## 实测生产性能（`Quasar v0.19.9`，1× RTX PRO 6000 Blackwell 96 GB，350 W 功耗墙，0 报错）

<p align="center">
  <img src="assets/bench-card-qwen4-pro6000.svg" alt="Quasar v0.19.9 Qwen4-35B-A3B RTX PRO 6000 实测跑分卡" width="49%" />
  <img src="assets/bench-card-qwen38-pro6000.svg" alt="Quasar v0.19.9 Qwen3.8-Flash-Next RTX PRO 6000 实测跑分卡" width="49%" />
</p>

### 同机四方最新满配真流式对比（`2026-12-08`，`Qwen4-35B-A3B` NVFP4，RTX PRO 6000 350 W）

同一张显卡、同一套真 SSE 流式 `quasar bench --suite full --max-tokens 256 --needle-tokens 435000` + 确定性 3-prompt C1（各引擎均使用 `2026-12-08` 最新版本及 96 GB 最佳 1M 上下文 `max_running=16` 配置；完整拆解见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)）：

| 指标（真 SSE 流式） | 原生 SGLang `main` (`51d9f3de`, `fp8`+`NEXTN`) | Basalt `main` `b22da87` (`int8` / `nvfp4`, `1M`, `ple-io=ram`) | **Quasar `v0.19.8`** (`8.0M` NVFP4 KV + 动态 FR-Spec + 融合 TC MoE) | Quasar vs 原生 SGLang | Quasar vs Basalt `main` |
|---|---:|---:|---:|---:|---|
| **热启动 / GPU KV 池** | `140 s` / `2.34M`（`4/5` 门禁） | **`13–15 s`** / `7.89M`–**`13.22M`**（内存 PLE） | `24.2 s` 引擎（`36 s` 容器）/ `8.0M`（余 `20.2 GB`，可选 `12M`） | **启动快 `3.9×` · KV `3.4×`** | Basalt 启动快 `2.4–2.8×` 且内存 PLE 弹性 KV 更大 |
| **确定性 C1 均速 / JSON** | `262.4` / `315` | **`821.4`** (`int8`) · `693.5` (`nvfp4`) | **`661–693`** / **`1,025.0 tok/s`**（`0.98 ms` TPOT!） | **`2.6×–3.3×`** | **追平 Basalt `nvfp4`**；Basalt `int8` 单路领先 `+18%` |
| **C4 / C8 / C16 `T=0.0` 聚合** | `582 / 1,105 / 1,422` | `958 / 1,303 / 1,737` (`int8`) | **`1,004 / 1,507 / 2,443 tok/s`** | **`+36%–+72%`** | **`+5%–+41%`**（TTFT 低 `2.1×–4.7×`） |
| **C4 / C8 / C16 `T=0.7` 聚合** | `659 / 1,074 / 1,433` | `889 / 1,276 / 1,706` (`int8`) | **`931 / 1,526 / 2,265 tok/s`** | **`+41%–+58%`** | **`+5%–+35%`**（TTFT 低 `2.5×–4.6×`） |
| **128K / 438K 非重复 Prefill** | `7.9K / 17.6K tok/s` | `29.5K / 24.5K` (`int8`) · **`31.7K / 26.4K`** (`nvfp4`) | `28.9K / 25.2K`（438K TPOT 仅 `1.69 ms`!） | 438K **`+43%–+46%`** | Basalt `nvfp4` 快 `+4.8%–+9.5%`；438K 胜 `int8` |

> **客观小结**：**Basalt `main`（`b22da87`）** 在单路 C1 `--kv int8`（`821` vs `661–693 tok/s`）、冷启动（`13–15 s`）、内存 PLE 弹性 KV 上限（`13.2M` `nvfp4`）及 `--kv nvfp4` 长文本 Prefill 占优；**Quasar `v0.19.8`** 单路已追平 Basalt `nvfp4`（结构化 JSON 突破 **`1,025.0 tok/s`**），全面碾压最新原生 SGLang `main`（单路 `2.6×`、C16 `+58%–+72%`、KV `3.4×`、启动 `3.9×` 且修复 SM120 4 项崩溃），并在 **多 Agent 并发（C2–C16 吞吐领先 Basalt `main` `+9%–+42%`、TTFT 低 `2.1×–4.7×`、C16 TPOT 更低）**、原生 HF safetensors、多卡 `TP > 1` 泛化 MoE 及 **`0.18 GB` Ring + L2/L3 NVMe 持久化**上持续扩大护城河。

### A. `Qwen4-35B-A3B-NVFP4`（原生 1M 上下文，GPU 常驻 FP8 PLE + 96K FR-Spec）

| 指标 | 实测成绩 | 核心引擎技术 |
|---|---:|---|
| **单路解码 (`T=0`, C1)** | **1,028.3 tok/s** 数学（**首破千 token/s！**）/ **649.3 tok/s** 代码 (Adaptive DFlash2 + `0028` CUDA 融合 + Ring) · **556–584 tok/s** (DMTP) · **439.3 tok/s** (NEXTN) | 双形状 SM120 `qf_moe` + FP8 HC 融合 + Adaptive DFlash2 + `0028` CUDA conv-norm/lazy selector (`#55399`) + `0.18 GB` Ring |
| **多 Agent 并发 (`T=0`, C4 / C8 / C16)** | **1,246 / 1,719 / 2,646 tok/s** (NEXTN) · **Adaptive DFlash2 Ring C16 `2,621.9–2,626.2 tok/s`**（8M KV!） | SM120 FP4 TC `qf_moe_tc` + GDN `BV=8` + 原地 NVFP4 QSA 解码 + 自适应验证宽度 (`D-cut`) |
| **多模态视觉 & Anthropic 思考** | **5/5 PASS**（双色 `vl_red_blue_png: R=red B=blue`，`0.103–0.200 s`） | 自动挂载 `tokenizer-compat/chat_template.jinja` + 原生 Anthropic `/v1/messages` |
| **采样并发 (`T=0.7`, C4 / C8 / C16 / C32)** | **1,139 / 1,712 / 2,339 tok/s** (DFlash2+B12x) · **C32 `2,054 tok/s`** · NEXTN C16 **2,499 tok/s** | 上游 `3f85a4d3` + FlashInfer `0.7.6.post1` + 默认开启 SM12x B12x MoE (`0023`) |
| **36K / 146K / 246K / 386K / 1.01M 大海捞针** | **31,071**（FP8-PV `31,456`，**`+36%`**）/ **27,809–29,015** / **27,980–28,358** / **29,114** / **18,405 tok/s**（**1.01M 命中**） | SM120 原位 FP4-pool Tile-Union QSA Prefill (`0029`, `#55960`) + 默认 B12x (`0023`) + `0025` UAF 修复 |
| **L2 内存 & 纯 L3 NVMe `fast_file` 跨重启恢复 (146K)** | **L2 DRAM `0.431 s` (`338.9K tok/s`, `12.1×`)** · **容器完全重启后纯 L3 NVMe `0.898 s` (`162.6K tok/s`, `99.97%` 命中)** | `MHATokenToKVPoolFP4Host` (`0017`) + `HiCacheFastFile` Mamba 回退 (`0026`) + `libssl-dev` |
| **KV 池 & 显存余量 (单卡 96 GB)** | **8.0M GPU NVFP4 KV + DFlash2（仍余 `19.4 GiB`！）**（Draft KV 仅 `0.18 GB`，省 `38 GB`！） | Storage-only NVFP4 KV + 自动 `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` (`trtllm_mha`) |

### B. `Qwen3.8 Flash-Next 524K NVFP4`（模型 ID `qwen38-flash-next`，YaRN ×2，PLE 内存卸载）

| 指标 | 实测成绩 | 核心引擎技术 |
|---|---:|---|
| **单路解码 (`T=0`, C1)** | **534.9 tok/s** 代码（**`+27.7%`**）/ **671.6 tok/s** JSON（**85B 仅 `1.49 ms` TPOT!**）· **343.1 tok/s** (NEXTN) | 48 层融合 `G1+SwiGLU+Quant2` `qf_moe_tc` + `0030`/`0031` 25 层+`fc` 在线 FP8 + 动态 FR-Spec + 冷 L2 `H=2560` `wide_gemm` |
| **多 Agent 并发 (`T=0` / `T=0.7`, C4 / C8 / C16)** | **DFlash2 Ring 满血 C16 (`v0.19.9`)：C4 `546.4`（`+15%`）· C8 `778.9`（`T=0.7` `766.9`）· C16 `1,177.4`（`ITL95 31.5 ms`!）/ `1,096.5 tok/s`** · NEXTN C16 **1,770 tok/s**（长输出） | 单卡 96 GB 默认满血 `mamba=64 + C16`（`quasar switch qwen38-dflash`）+ `M=96/128` 调优分桶 + `quasar tune-gemm` |
| **128K / 438K / 480K 大海捞针** | **128K `11,937–12,247`**（**`2.64 ms` TPOT**）/ **438K `11,373`**（**`2.66 ms` TPOT = 376 tok/s!**）/ **480K `11,898 tok/s`**（NEXTN） | 泛化 SM12x B12x (`E=512, top_k=10, H=2560, I=640`, `0023`) + SM120 FP8 QSA 索引器 + 524K YaRN ×2 |
| **多模态视觉 & Anthropic 思考链** | **5/5 PASS**（双色 `vl_red_blue_png: R=Red B=Blue`，`0.114–0.197 s`） | 严格双色 VL 门禁 + 原生 Anthropic Messages API |
| **GPU NVFP4 KV 池 (单卡 96 GB)** | **1,700,000 tokens**（`C16` DFlash2 Ring，`mamba=64`，余 **`3.09 GiB`**）· **2,000,000–2,147,200**（`C8` Ring，`mamba=32`，余 **`4.19 GB`**） | `--ple-offload-token-embedding` (`#48252`) + `0.38–0.71 GB` DFlash2 Ring (`0027`) + `0030`/`0031` Draft FP8 |

---

## 更多文档

- [英文主文档 (README.md)](README.md)
- [Google Colab G4 一键部署指南 (docs/COLAB.md)](docs/COLAB.md)
- [多云一键部署模板：Colab / RunPod / Vast.ai (docs/CLOUD_DEPLOY.md)](docs/CLOUD_DEPLOY.md)
- [社区硬件跑分天梯榜 (docs/BENCHMARKS.md)](docs/BENCHMARKS.md)
- [多显卡硬件支持矩阵 (docs/HARDWARE.md)](docs/HARDWARE.md) — PRO 6000 / 6000D / PRO 5000 / 5090 / GB10 / `--tp N`
- [架构与内核设计 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)
- [版本路线图 (docs/ROADMAP.md)](docs/ROADMAP.md)
- [上游 SGLang 补丁对照表 (docs/PORTING_MATRIX.md)](docs/PORTING_MATRIX.md)

## 开源协议

Apache-2.0 — 详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
