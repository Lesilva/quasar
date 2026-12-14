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

## 实测生产性能（`Quasar v0.25.0`，1× RTX PRO 6000 Blackwell 96 GB，350 W 功耗墙，0 报错）

<p align="center">
  <img src="assets/bench-card-qwen4-pro6000.svg" alt="Quasar Qwen4-35B-A3B RTX PRO 6000 实测跑分卡" width="49%" />
  <img src="assets/bench-card-qwen38-pro6000.svg" alt="Quasar Qwen3.8-Flash-Next RTX PRO 6000 实测跑分卡" width="49%" />
</p>

### 同机四方最新多 Agent 实测对比（`2026-12-09`，`Qwen4-35B-A3B` NVFP4，RTX PRO 6000 350 W）

同一张显卡、同一套真 SSE 流式 `quasar bench --suite agent --agent-prefix-tokens 16000 --max-tokens 128`（~19K 共享代码仓前缀，3 轮多并发 `T1 Cold → T2 Tool → T3 Patch`）+ `C16` 并发突发（各引擎均为 `2026-12-09` 当日最新 `main`；完整四方明细及单路 C1 / 438K 大海捞针见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)）：

| 多 Agent 核心指标（真 SSE 流式） | 原生 SGLang `main` (`3517ced1`, `fp8`+`NEXTN`) | Basalt `main` `cc674b3` (`nvfp4` / `int8`, `1M`) | **Quasar `v0.19.11`** (`8.0M` NVFP4 + AOT `ZenMoE` + `0032/0033`) | Quasar vs 原生 SGLang | Quasar vs Basalt `cc674b3` |
|---|---:|---:|---:|---:|---|
| **GPU KV 池 / 就绪空闲显存** | `4.76M` / `3.3 GB` | `1.05M`（按需分配；**`~1 s` API 就绪**） | **`8.00M` / 余 `19.6 GB`**（`113 s` 温启） | **KV `1.68×` · 空闲显存 `5.9×`** | 预分配 KV `7.6×` · Basalt 冷启极快 |
| **C4 · T1 / T2 / T3 TTFT (p50)** | `4,236 / 3,477 / 3,699 ms` | `735 / 289 / 146 ms`（最优） | **`654 / 126 / 114 ms`**（`5.46×` 复用） | **快 `6.5× / 27.6× / 32.5×`** | **TTFT 低 `1.12× / 2.30× / 1.28×`** |
| **C4 · T2 Tool / T3 Patch 聚合** | `121.0 / 115.5 tok/s` | `701.3` / **`860.5 tok/s`** | **`876.1`** / `803.1 tok/s` | **`7.24× / 6.95×`** | **T2 `+24.9%`** · Basalt T3 `+7.1%` |
| **C8 · T1 / T2 / T3 TTFT (p50)** | `1,582 / 246 / 285 ms` | `889 / 507 / 284 ms`（最优） | **`725 / 136 / 120 ms`**（`5.68×` 复用） | **快 `2.18× / 1.81× / 2.38×`** | **TTFT 低 `1.23× / 3.74× / 2.37×`** |
| **C8 · T1 / T2 / T3 聚合吞吐** | `416 / 914 / 895 tok/s` | `651 / 911 / 1,143 tok/s`（最优） | **`774 / 1,252 / 1,354 tok/s`** | **`+37%–+86%`** | **全 3 轮横扫 `+18.5%–+37.4%`！** |
| **C16 `T=0.0` 突发吞吐 / TTFT** | `1,725.8`（`428 ms`） | `2,223–2,320`（`310–317 ms`） | **`2,888.3 tok/s`（`110.5 ms`）** 🏆 | **`+67.4%`（TTFT 快 `3.87×`）** | **`+24.5%–+30.0%`（TTFT 快 `2.80×`）** |
| **C16 `T=0.7` 突发吞吐 / TTFT** | `452.3`（`6,924 ms`） | **`2,285–2,288`（`190–195 ms`）** | `1,766.4`（背靠背 `552 ms`；独立测 `2,265`） | **`3.91×`（TTFT 快 `12.6×`）** | Basalt 背靠背 `T=0.7` 突发占优 |

> **客观小结**：面对 **Basalt `main`（`cc674b3`）** 与 **原生 SGLang `main`（`3517ced1`）**，**`Quasar v0.25.0`**（73/73 顺序补丁 — 新增 **Qwen4/Qwen3.8 PLE 全链路 Triton 融合三部曲 `0066–0067`**（`#57318` 4→1 `norm-gate-norm` 冷 L2 **`6.10×–8.26×`** + `#57988/#57993` decode/varlen/verify 单核 `short-conv` **`1.35×–2.67×`**，`cos=1.000000`，动态 `H<=8192` Day-0 兼容 `Qwen4 Flash-Next`）、**SM120/SM121 QSA 4-row 分组 `[16, 128]` MMA Verify MQA `0068`**（`#58030` + Quasar `rows_per_request % 4 == 0` 同时覆盖 NEXTN `W=4` 与 DFlash2 `B=4/8/12/16`，`max_err=0.00000` 比特精确，128K 提速 **`2.33×–5.15×`**！）、**KV 池定容前提前共享 Draft Embed/LM-Head `0069`**（`#58053`，实测回收 **`+1.60 GB`** 显存）、**HiCache 非阻塞 Mamba 槽位停放 `0070`**（`#51060`）+ **`memlock` 零字节拒绝熔断**（Basalt `#2641`）、**EAGLE Post-Verify Graph Key 上限与池预分配 `0071`**（`#51057`）、**SM120 MTP 私有 NVFP4 Marlin Draft `lm_head` `0072`**（`#58047` + `0005` 行级 FP8 协同，**缩小 `3.56×`，比 BF16 快 `3.08×–3.38×` / 比 FP8 快 `1.57×–1.64×`**）以及 **原生 Qwen4 并行多模态工具顺序对齐 `0073`**（`#55562`））在双旗舰上再破全套纪录：**`Qwen3.8 Flash-Next`** 达到 **`eval-kl 97.66%` Top-1（375/384，`Mean Sym-KL 0.01491`，6/6 PASS 历史最高一致性！）**、**`+322 MiB` 额外空闲显存（`1,537 MiB`）**、**`C1 +15.2%`（`TPOT 3.93 ms`）**、**`C2 418.4 tok/s`（`+27.2%` 历史新高！）**、**`C8 TPOT 7.25 ms`（`932.4 tok/s`）**、**`C16 T=0.0 1,201.7 tok/s`（`TPOT 10.79 ms`, `ITL95 29.12 ms`）**、16K Agent **`C4 T2/T3 447.9/482.6`**、**`C8 T2/T3 653.8/670.3`**、`5/5` PASS 与 `128K HIT`；**`Qwen4-35B-A3B`** 16K Multi-Agent 横扫历史纪录：**`C4 T1 477.8`**、**`C4 T2 986.3`（`TPOT 2.93 ms` 首次破 3 ms！）**、**`C8 T1 804.5`（首次 Cold 破 800！）**、**`C8 T2 1,407.9`（`TPOT 3.95 ms` 首次破 4 ms！）**、**`C8 T3 1,496.9 tok/s`（全站新纪录！）**、`C4 T=0.7 1,086.2`、`C8 ITL95 9.99 ms`、`C16 T=0.0 ITL95 14.49 ms`、`C16 T=0.7 2,342.3 (13.82 ms)` 与 **`128K HIT 29,337.0 tok/s`（`4.356 s`）**。**Basalt `cc674b3`** 则在**极速冷启（`~1 s` API / `~13 s` 冷启）**与**单路 C1 `--kv int8`（`821 tok/s`）**保持优势。完整明细见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### A. `Qwen4-35B-A3B-NVFP4`（原生 1M 上下文，GPU 常驻 FP8 PLE + 96K FR-Spec）

| 指标 | 实测成绩 | 核心引擎技术 |
|---|---:|---|
| **单路解码 (`T=0`, C1)** | **1,028.3 tok/s** 数学（**首破千 token/s！**）/ **649.3 tok/s** 代码 (Adaptive DFlash2 + `0028` CUDA 融合 + Ring) · **556–584 tok/s** (DMTP) · **439.3 tok/s** (NEXTN) | 双形状 SM120 `qf_moe` + FP8 HC 融合 + Adaptive DFlash2 + `0028` CUDA conv-norm/lazy selector (`#55399`) + `0.18 GB` Ring |
| **多 Agent 并发 (`T=0`, C4 / C8 / C16)** | **Adaptive DFlash2 Ring C16 `2,888.3 tok/s`**（`v0.19.11` 单卡新纪录，`110.5 ms` TTFT，8M KV!）· **NEXTN `1,246 / 1,719 / 2,646 tok/s`** | AOT `ZenMoE-SM120` + SM120 FP4 TC `qf_moe_tc` + `0032` Mamba 末段检查点 + `0033` Fused QSA Gate + CLOCK-2 FR-Spec |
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
| **184K / 471K / 480K 大海捞针** | **`v0.19.11`：184K `15,392 tok/s`（`11.95 s`, `+28.3%`!）/ 471K `14,686 tok/s`（`32.11 s`, `+28.8%`!）** · Agent `C4` T1 `-32.7%`（`1,518 ms`） | AOT `ZenMoE-SM120` 原地 NVFP4 SwiGLU（`E=512, K=10, H=2560, I=640`）+ `chunk=4096` + `0032` + `0033` + 524K YaRN ×2 |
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
