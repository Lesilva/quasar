<p align="center">
  <img src="assets/quasar-logo-set/quasar-github-banner-16x9.png" alt="Quasar — Blackwell SM12x 高性能开源推理引擎" width="840" />
</p>

<h1 align="center">Quasar</h1>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <strong>专为 NVIDIA Blackwell SM12x 打造的独立开源大模型推理发行版（单卡 & 多卡）</strong><br/>
  NVFP4 KV 池 (1.48M–8M) · 原生 SM120 FP4 Tensor Core MoE · NemoChonk-Nano 6.5M KV · DFlash2 & NEXTN · QSA 524K–1M · 内存 HiCache
</p>

<p align="center">
  直接构建于上游 <a href="https://github.com/sgl-project/sglang">SGLang</a> + <a href="https://github.com/flashinfer-ai/flashinfer">FlashInfer 0.7.8+</a> + PyTorch 2.15.0 (CUDA 13.2) 之上，无第三方下游分支绑定。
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

**Quasar**（*Qwen Sparse Attention Runtime*）是一个 Apache-2.0 独立开源推理栈，基于上游 SGLang + FlashInfer，专门针对新一代混合稀疏注意力 + 线性注意力 MoE 模型（**NemoChonk-Nano-95B-A7B / Mistral 5 Nano**、**Agent-Venus-125BA6B & 35BA3B**、**Qwen3.8 Flash-Next 524K**、**Qwen4-35B-A3B Native 1M** 及后续新尺寸 Qwen4）在 **Blackwell SM12x 显卡**上的多 Agent 并发吞吐与长上下文显存效率打造；同时也通过 `--profile generic` 自动识别量化格式，开箱兼容 **Llama / DeepSeek / Gemma / Qwen3（BF16 / FP8 / NVFP4）** 等通用模型。

内置 `quasar doctor` 硬件自动探测与显存自适应规划，开箱支持：
- **RTX PRO 6000 Blackwell (96 GB)** & **Google Colab G4 (AI Pro / AI Ultra)**
- **RTX PRO 6000D (84 GB, 156 SM)**（单卡直接跑 524K Qwen3.8 + 4M–8M KV Qwen4-35B）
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
quasar run nemochonk-nano       # NemoChonk-Nano-95B-A7B (6.50M NVFP4 Sparse-MQA KV, C16 1,648 tok/s!)
quasar run agent-venus-125b     # Agent-Venus-125BA6B-NVFP4 (原生 256K / 512K YaRN + 原生 FP8 MTP, 1.48M KV)
quasar run qwen4-35b-8m-dflash  # 8.0M NVFP4 KV + 0.08 GB DFlash2 Ring（多并发最高 2,649 tok/s）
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
quasar switch mistral5-nano    --model-dir /models/nemochonk-nano-95b-a7b-preview
quasar switch agent-venus-125b --model-dir /models/agent-venus-125ba6b-nvfp4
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

## 实测生产性能（`Quasar v0.44.1`，1× RTX PRO 6000 Blackwell 96 GB，350 W 功耗墙，0 报错）

<p align="center">
  <img src="assets/bench-card-qwen4-pro6000.svg" alt="Quasar Qwen4-35B-A3B RTX PRO 6000 实测跑分卡" width="49%" />
  <img src="assets/bench-card-qwen38-pro6000.svg" alt="Quasar Qwen3.8-Flash-Next RTX PRO 6000 实测跑分卡" width="49%" />
</p>

### 同机四方最新横向实测（`2026-12-28`，`Qwen4-35B-A3B` NVFP4，RTX PRO 6000 350 W）

同一张显卡、同一套真 SSE 流式压测（`5/5` 功能/视觉/Anthropic 门禁全通且 `0` 报错，各引擎均为 `2026-12-28` 当日最新 `main`；完整 `C1–C16` 与 `128K` 明细见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)）：

| 核心指标（真 SSE 流式） | 纯净原生 SGLang `main` (`c39c2304`, `fp8`+`NEXTN`) | Basalt `main` `4e57c772` (`nvfp4` / `int8`, `1M`) | **Quasar `v0.44.1`** (`8.0M` NVFP4 + DFlash2 + `4K`) | Quasar vs 原生 SGLang | Quasar vs Basalt `4e57c772` |
|---|---:|---:|---:|---:|---|
| **GPU KV 池 / 压测后空闲显存** | `3.75M` / `3.10 GB` | `13.26M` / `7.92M` 弹性（**`2–3 s` API 就绪**） | **`8.00M` / 余 `19.26 GB`**（`121 s` 温启） | **KV `2.13×` · 空闲显存 `6.21×`** | 原生 HF + GPU PLE · Basalt 冷启极快 |
| **128K 非重复大海捞针预填充** (`TTFT`) | `8,144 tok/s`（`15.72 s`） | `33,675`（`3.80 s`）/ `30,670`（`4.18 s`） | **`36,930 tok/s`（`3.46 s`）** 🏆 | **预填充快 `4.53×`（省 `12.25 s`！）** | **反超 `nvfp4` `+9.7%` · 超 `int8` `+20.4%`！** |
| **C4 · T1 / T2 / T3 Agent TTFT** | `2,391 / 127 / 384 ms` | `737 / 256 / 134 ms`（最优） | **`631 / 116 / 110 ms`**（`5.58×` 复用） | **快 `3.79× / 1.09× / 3.50×`** | **TTFT 低 `-14% / 2.21× / 1.22×`** |
| **C8 · T1 / T2 / T3 Agent TTFT** | `2,404 / 218 / 66 ms` | `863 / 507 / 302 ms`（最优） | **`648 / 151 / 123 ms`**（`4.73×` 复用） | **T1 快 `3.71×` · T2 快 `1.44×`** | **TTFT 低 `-25% / 3.35× / 2.45×`** |
| **C8 · T1 / T2 / T3 Agent 聚合** | `314 / 960 / 1,095 tok/s` | `689 / 959 / 1,214 tok/s`（最优） | **`841 / 1,584 / 1,487 tok/s`** 🏆 | **`2.68× / +65% / +36%`** | **全 3 轮横扫 `+22% / +65% / +23%`！** |
| **C16 `T=0.0` 聚合 / TTFT / TPOT** | `1,219.8`（`1,022 / 8.69 ms`） | `1,919–1,938`（`457–459 / 6.18 ms`） | **`2,544.1 tok/s`（`127 / 5.43 ms`）** 🏆 | **`2.09×`（TTFT 快 `8.03×`）** | **`+31.3%`（TTFT 快 `3.60×`）** |
| **C16 `T=0.7` 聚合 / TTFT / ITL95** | `1,717.8`（`86 / 18.9 ms`） | `1,905–1,924`（`458–464 / 14.9 ms`） | **`2,523.1 tok/s`（`125 / 13.2 ms`）** 🏆 | **`+46.9%`（ITL95 `-30%`）** | **`+31.1%`（TTFT 快 `3.67×` · 最低尾延迟！）** |

> **客观小结**：面对当日最新 **Basalt `main`（`4e57c772`, `v0.11.0+`, 新增 2,353 个提交含 `#4057` Qwen4Exp 大融合）** 与 **纯净未打补丁原生 SGLang `main`（`c39c2304`）**，**`Quasar v0.44.1`** 如今在 **`128K` 长上下文预填充反超 Basalt 夺冠（`36,930 tok/s` / `3.46 s`，领先 Basalt `nvfp4` `+9.7%`、`int8` `+20.4%`、领先原生 SGLang `4.53×`！）**，在 **`C4–C16` 双温度全线领先**（`T=0.0` `+6.1%–+31.3%`、`T=0.7` `+1.3%–+31.1%`、`C16 T=0.7` 达 **`2,523.1 tok/s` / `ITL95 13.24 ms`**），并在 **`16K` 多轮 Coding Agent 全部 6 轮 TTFT 与尾延迟完胜 Basalt**（`C8 T2` 突破 **`1,584.3 tok/s`**，领先 Basalt `+65.3%`、TTFT 快 `3.35×`）。**Basalt `4e57c772`** 则在**极速冷启（`2–3 s` API / `6.6–9.3 s` 首请求）**、**单路 C1（`871` `nvfp4` / `829` `int8` vs `682 tok/s`）**与**弹性 `13.26M` KV 上限（内存 PLE）**保持优势。完整实测与版本日志见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 与 [CHANGELOG.md](CHANGELOG.md)。

### A. `Qwen4-35B-A3B-NVFP4`（原生 1M 上下文，96K FR-Spec + NVFP4 草稿头 + FP8 Draft Ring）

| 指标 | 实测成绩（`v0.35.0`，1× RTX PRO 6000 · 350 W） | 核心引擎特性 |
|---|---:|---|
| **单路与小并发 (`T=0`, C1 / C2)** | **C1 `643–687 tok/s`**（**`1.55 ms` TPOT 新低！**，**`1,034.0 tok/s`** JSON，**`ITL95 5.45–5.60 ms`**）· **C2 `793.5 tok/s`（`5.85 ms` ITL95）** · **439.3 tok/s** (NEXTN) | Adaptive DFlash2 (`4,6,8`) + 原生 SM120 3 级 `cp.async` QSA MQA（`1.87×`）+ 零溢出 TC HC + 全面重构 QSA Verify |
| **多 Agent 并发 (`T=0`, C4 / C8 / C16)** | **`1,199–1,206`（`41 ms` TTFT！）/ `1,795–1,843`（`3.75 ms` TPOT！）/ `2,609–2,649 tok/s`（`5.25 ms` TPOT、`ITL95 12.94 ms`！）**（`8M` KV）· **16K Agent `C4 T2 1,134.4`（`100.5 ms`、`6.00×`！）/ `C4 T3 1,048.7` / `C8 T1 584.0 ms` / `C8 T2 1,634.1`（`ITL95 9.10 ms`）/ `C8 T3 1,625.6 tok/s`（`97.4 ms` TTFT！）** | 零溢出 SM120 TC HC + 原生 SM120 QSA MQA + 流水线 `qf_moe_tc` + 模板化 Split-K PDL GEMV + 5 层 Aux 融合 |
| **采样并发 (`T=0.7`, C4 / C8 / C16)** | **`1,108–1,255`（`2.91 ms`！）/ `1,664–1,725`（`9.86 ms`）/ `2,471–2,523 tok/s`**（**`ITL95 7.2 / 9.5 / 13.05–13.61 ms`**）· `top_p=0.95` **`2,853.9 tok/s`** | `accept_sampling_triton` + 单调用 CUDA 保序 Softmax + 零溢出 TC HC + 全局捕获流 Draft PDL |
| **多模态、精度门禁 & Anthropic / Codex** | **`eval-kl` `96.88%–97.14%` Top-1（`Mean Sym-KL 0.0159–0.0201`，PASS）** · **5/5 PASS**（双色 VL `0.151 s` + Anthropic `0.168 s`）+ Codex `/v1/responses` | 同时支持 `tools` + `json_schema`、鉴权与 HTTPS 抗 SSRF 加固、原生 `/v1/messages` 与 `/v1/responses` |
| **长上下文大海捞针 (128K – 1.01M)** | **128K `36,424–36,710 tok/s`**（**`3.48–3.52 s`**，**领先 Basalt `main` `+13%`！**）· **386K `32,836.4 tok/s`**（**`11.83 s` 首次 `<12 s`！`2.04 ms` TPOT = `490 tok/s`！**）· **1.01M 命中 (`18,405 tok/s`)** | 零溢出 SM120 QSA FP4 Prefill（`1.29×`）+ 原生 SM120 QSA MQA（`1.87×`）+ 零 MOV `ZenMoE-SM120` + 单遍 CUDA GDN |
| **L2 内存 & 纯 L3 NVMe 跨重启恢复** | **L2 DRAM `0.431 s` (`338.9K tok/s`)** · **纯 L3 NVMe 重启恢复 `0.898 s` (`162.6K tok/s`, `99.97%` 命中)** | 内存 L2 NVFP4 HiCache（CUDA 12/13 ABI + 差额回收）+ 流有序 Mamba 侧状态拷贝 + `--host-mlock` |
| **KV 池 & 显存余量 (96 GB / 84 GB 6000D)** | **8.0M GPU NVFP4 KV**（96 GB 余 **`18.8–19.3 GiB` NVML** · **84 GB 6000D 余 `7.3–9.1 GiB`**） | Storage-only NVFP4 KV + FP8 E4M3 Draft Ring + 可选 `QUASAR_DFLASH_DRAFT_NVFP4`（`-79..-224 MiB`） |

### B. `Qwen3.8 Flash-Next 524K NVFP4`（模型 ID `qwen38-flash-next`，YaRN ×2，PLE 内存卸载）

| 指标 | 实测成绩（`v0.35.0`，1× RTX PRO 6000 · 350 W） | 核心引擎特性 |
|---|---:|---|
| **单路与小并发解码** | **C1 `261–300.0`（`TPOT 3.33–3.83 ms`）** · **C2 `464–487 tok/s`** · **C4 `691.5–701.6 tok/s`（`51.9 ms` TTFT）** | 零溢出 SM120 TC HC（`1.32×` `M=1 Aux`）+ 原生 SM120 QSA MQA（`1.87×`）+ 全面重构 QSA Verify + 模板化 PDL GEMV |
| **多 Agent 并发 (`T=0` / `T=0.7`)** | **C8 `959.9`（`77.1 ms` TTFT）/ `913.3`（`20.57 ms` ITL95）** · **C16 `1,325.0 tok/s`（`10.64 ms` TPOT 新低！）/ `1,276.5 tok/s`（`28.57 ms` ITL95 历史最低！）** · **16K Agent `C4 T3 647.7 tok/s`（`9.89×` 缓存！）/ `C8 T2 837.9`（`20.41 ms` ITL95！）/ `C8 T3 151–164 ms`** | 零溢出 TC HC + 原生 SM120 QSA MQA + 流水线 `qf_moe_tc` + 零 SMEM `nvfp4_kv` + 融合 Draft KV Ring 准备 |
| **长上下文大海捞针 (128K / 184K / 386K / 474K)** | **128K `18,320.0 tok/s`（`6.988 s` 首次 `<7 s`！`2.47 ms` TPOT）** · **184K `17,607–17,789 tok/s`（`10.38–10.48 s`）** · **386K `17,041.8 tok/s`（`22.816 s` 首次破 17K！`2.14–2.58 ms` TPOT）** · **474K 命中 (`13,647 tok/s`)** | 零溢出 SM120 QSA FP4 Prefill（`1.29×`）+ 零 MOV `ZenMoE-SM120`（`-1.77 ms/48L`）+ 原生 SM120 QSA MQA（`1.87×`） |
| **精度门禁、多模态 & Anthropic** | **`eval-kl` `94.79%–97.14%` Top-1（PASS）** · **5/5 PASS**（双色 VL `0.165 s` + Anthropic 思考） | 每版本全量 KL 精度门禁与 `0` 报错实机验收 |
| **GPU NVFP4 KV 池 (单卡 96 GB)** | **1,700,000 tokens**（**启动余 `2,385 MiB` / `386K` 后余 `2,213 MiB` — 再多 `+40 MiB` 余量！** `C16`，`mamba=64`，4 桶 Graph，`0` 报错） | 多桶 `record_stream` 显存回收 + FP8 E4M3 Draft Ring（`0.36 GB`）+ Zero-`normed` HC v2/v3b |

### C. `Agent-Venus-125BA6B-NVFP4`（原生 256K / 实测无损 512K YaRN，调优块量化 FP8 MTP 或跨模型 `DFlash2`）

| 指标 | 实测成绩（`v0.43.0`，1× RTX PRO 6000 · 350 W） | 核心引擎特性 |
|---|---:|---|
| **单路与并发解码 (`T=0` / `T=0.7`)** | **SM120 调优 FP8 MTP (`triton_3_9_0`)**：**C1 `253–296`（解码 `265.3`、`50.0 ms` TTFT、`ITL95 8.38–9.52 ms`）**、**C2 `394–433`**、**C4 `558–571`**、**C8 `771–782`**、**C16 `1,125.3 tok/s` (`T=0`、`30.73 ms` ITL95 历史新高!) / `1,055.4 tok/s` (`T=0.7`)** · **跨模型 `DFlash2`**：**C1 `281.7`**、**C8 `796`**、**C16 `1,001–1,012 tok/s`** | 单发射零 SMEM NVFP4 KV 写入（`3.08×`）+ SM120 `ReplaySSM` `192-CTA` + 自适应 CUDA `gdn_verify_conv` + Triton 3.9 调优 FP8 MTP + 混合分块调度优化 |
| **16K 多轮 Coding Agent (`C4 / C8`)** | **C4 T3 `586.5 tok/s`**（**`11.23×` 缓存**，**`123–129 ms` TTFT**）· **C8 T3 `866–888 tok/s`**（**`10.50×` 缓存**，**`136.6 ms` TTFT 新低!**） | 4 桶 `[512..4096]` Prefill CUDA Graph + `FlashInferGDNKernel` 单遍 CUDA GDN 预填充 + `qwen3_coder` / `qwen3` 解析 |
| **超长上下文检索 (`128K` / `240K` / `386K` / `474K` YaRN)** | **128K `17,267–17,937 tok/s`（`7.15–7.42 s`，`2.47 ms` TPOT）** · **240K `16,940–17,743 tok/s`** · **386K `16,316 tok/s`（`2.04 ms` TPOT）** · **474K (`477K`) `15,848 tok/s`（`30.12 s`，全部 HIT，领先 Qwen3.8 `+16%`！）** | 单遍 CUDA GDN 预填充（`1.59×`）+ 零溢出原地 NVFP4 QSA Prefill（`fused_gate=True`）+ `ZenMoE-SM120` |
| **精度门禁、多模态 & 显存余量** | **`eval-kl 98.44%` Top-1（`Mean Sym-KL 0.0139`，512K YaRN vs 256K PASS）** · **5/5 PASS** · **`1.48M` KV（mixed-chunk 余 `2,089 → 1,641 MiB`）** 或 **`DFlash2` `1.70M` KV（余 `2,719–2,945 MiB`）** | QSA 解码工作区优化省 `-128 MiB` + 跨块压缩 + `0` Triton 3.9 回退警告 |

### D. `NemoChonk-Nano-95B-A7B-Preview`（`--profile auto | mistral5-nano`，原生 1M 上下文，SM120 NVFP4 `288B` Sparse-MQA + `M=1..64` MXFP4 MoE + Fused GDP + MXFP8 GEMV）

| 指标 | 实测成绩（`v0.44.0`，1× RTX PRO 6000 · 350 W） | 核心引擎特性 |
|---|---:|---|
| **GPU NVFP4 KV 池 (`mamba=80`, `C16`)** | **`6.50M` (`mem=0.935`) / `6.75M` (`0.945`) GPU KV**（较 FP8 `4.57M` 扩容 **`+42%–+48%`**！）· **余 `2,811 → 2,173 MiB` 显存（压测后）** | 原生 SM120 AOT PTX Tensor-Core NVFP4 Sparse-MQA（`288 B/tok`，0 溢出）+ 原地复用 Marlin 权重（0 额外显存）+ 4 桶 `[512..4096]` Prefill Graph |
| **流式并发解码 (`T=0.0`, C1 / C4 / C8 / C16)** | **C1 `274.7–310.9 tok/s`（解码 `310.9`、`TPOT 3.22 ms`、`ITL95 8.66–8.70 ms` — 首次破 310!）** · **C2 `436.9`** · **C4 `664.1–718`** · **C8 `934.8–1,037.8`** · **C16 `1,242.7–1,476.3 tok/s`** | SM120 AOT PDL MXFP4 Clamped-ReLU² MoE（`M=1..64` 10/10 Cold-L2 全胜 `1.04×–1.20×`，单步最高省 `+1.30 ms/31L`，5/5 CUDA Graph 逐 bit 一致）+ 融合 GDP（`B=1` `1.30×`）+ MXFP8 GEMV（`1.18×`） |
| **冷启 TTFT、`16K` Agent 与超长预填充 (`32K`–`327K`)** | **冷启 `C1/C2/C4` TTFT `111.0 / 99.7 / 142.9 ms`（快 `5.5×–7.3×`！）** · **`16K` Agent `C4 T3 653.0`（`131.6 ms`、`28.2×`!）/ `C8 T3 843.2 tok/s`** · **纯 GPU 预填充 `32K 13,637–14,360` / `102K 13,301–13,810` / `327K 12,159–12,243 tok/s`** | 启动短 Prefill 预热 + SM120 `H=4` `BQ=64` FP8 TC Sparse-MQA Indexer（`327K` 8 层 `35.0 ms`、`312 TFLOP/s`）+ 精确 SM120 分块 WY-GDP（`cos 0.999989`） |
| **精度门禁、视觉、工具与 Anthropic** | **`eval-kl 99.48%` Top-1（`382/384`，4/6 全中 `100%`，`Mean Sym-KL 0.001388`，PASS — 优于阈值 `36×`）** · **5/5 PASS**（双色 VL `0.36s` + Anthropic `200`） | 自动识别 `mistral` 工具/思考解析器 + Pixtral 视觉兼容 |

---

## 更多文档

- [版本更新日志 (CHANGELOG.md)](CHANGELOG.md)
- [英文主文档 (README.md)](README.md)
- [Google Colab G4 一键部署指南 (docs/COLAB.md)](docs/COLAB.md)
- [多云一键部署模板：Colab / RunPod / Vast.ai (docs/CLOUD_DEPLOY.md)](docs/CLOUD_DEPLOY.md)
- [社区硬件跑分天梯榜 (docs/BENCHMARKS.md)](docs/BENCHMARKS.md)
- [多显卡硬件支持矩阵 (docs/HARDWARE.md)](docs/HARDWARE.md) — PRO 6000 / 6000D / PRO 5000 / 5090 / GB10 / `--tp N`
- [架构与内核设计 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)
- [版本路线图 (docs/ROADMAP.md)](docs/ROADMAP.md)
- [发布规范与检查清单 (docs/RELEASING.md)](docs/RELEASING.md)
- [上游 SGLang 补丁对照表 (docs/PORTING_MATRIX.md)](docs/PORTING_MATRIX.md)

## 开源协议

Apache-2.0 — 详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
