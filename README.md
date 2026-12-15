# Linux-Driver-Agent

[![CI](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Linux 6.12](https://img.shields.io/badge/Linux-6.12%20KUnit-orange.svg)](https://www.kernel.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v1.0.0%20(Phase%201)-brightgreen.svg)](https://github.com/WangWenjie99/linux-driver-agent/releases)

> **An autonomous AI Agent closed-loop system for real Linux 6.12 kernel drivers** — generating KUnit unit tests with fake hardware mocks, running incremental x86_64 kernel builds in QEMU, extracting real `gcov/lcov` line & branch coverage via virtio-9p, iteratively self-repairing from GCC/KTAP/Panic diagnostics, and verifying real bug-catching power via automated driver **Mutation Testing**.
>
> **面向真实开源 Linux 6.12 内核驱动的自主 AI Agent 闭环系统**：自动理解驱动源码与头文件 → 编写 KUnit 单元测试与假硬件 Mock → 增量编译内核并在 QEMU 中真机运行 → 通过 virtio-9p 导出精准 `gcov/lcov` 覆盖率 → 基于 GCC/KTAP/Panic 诊断与未覆盖源码多轮自修复 → 通过 **9 算子内核驱动变异测试（Mutation Testing）** 验证测试集的真实抓 Bug 能力。

---

## 核心成绩单（Linux 6.12 全 16 题基准评测）

在跨 9 大 Linux 驱动子系统（`lib` / `rtc` / `usb` / `drm` / `clk` / `swnode` / `regmap` / `iio` / `thermal`）的 16 道考题上（使用 DeepSeek API `deepseek-chat` → `deepseek-flash`，零泄露上游参考测试）：

| 核心指标（全 16 题） | Baseline（单次裸生成） | Agent v2（基础 ReAct, 10 轮） | **Agent v3（内核深度优化, 12 轮）** | v3 相对 Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **编译通过率（Compile Rate）** | 31.25% (5/16) | 81.25% (13/16) | **100.00% (16/16)** | **+68.75%** |
| **KUnit 全绿通过率（Pass Rate）** | 12.50% (2/16) | 50.00% (8/16) | **93.75% (15/16)** | **+81.25%** |
| **平均行覆盖率（Line Coverage）** | 29.38% | 63.33% | **87.10%** | **+57.72%** |
| **平均分支覆盖率（Branch Coverage）** | 27.43% | 56.81% | **81.68%** | **+54.25%** |
| **端到端抓 Bug 率（72 个内核 Bug 变异体）** | 13.89% (10/72) | 36.11% (26/72) | **73.61% (53/72)** | **5.30×** |
| **通过题条件抓 Bug 率（Mutation Score）** | 100.0%（仅 2 题） | 74.29% (26/35) | **79.10% (53/67)** | — |

### 分难度档表现（Easy / Medium / Hard）

| 难度档 | 驱动类型与难点 | Baseline（通过 / 行覆盖） | Agent v2（通过 / 行覆盖） | **Agent v3（编译 / 通过 / 行覆盖 / 分支覆盖）** |
| :--- | :--- | :---: | :---: | :---: |
| **Easy（5 题）** | 纯算法与数据结构辅助库（`rational`, `rtc/lib`, `linear_ranges`, `usb/common`, `drm_rect`） | 40.0% (2/5) · 79.51% | 100.0% (5/5) · 90.03% | **100% · 100% (5/5) · 98.93% · 99.05%** |
| **Medium（6 题）** | 时钟子系统与假 MMIO 寄存器 Mock（`clk-gate`, `clk-mux`, `clk-fixed-rate`, `clk-fixed-factor`, `clk-divider`, `clk-fd`） | 0.0% (0/6) · 12.09% | 33.3% (2/6) · 70.24% | **100% · 100% (6/6) · 96.70% · 87.77%** |
| **Hard（5 题）** | 复杂内核框架与不透明结构体（`swnode`, `regmap`, `iio-gts`, `drm_format_helper`, `thermal_helpers`） | 0.0% (0/5) · 0.00% | 20.0% (1/5) · 28.35% | **100% · 80% (4/5) · 63.74% · 57.00%** |

> 完整逐题战报、9 类 Bug 变异算子抓出率分析与工程复盘请见：[experiments/PHASE1_FINAL_REPORT.md](experiments/PHASE1_FINAL_REPORT.md)

---

## 系统架构

```mermaid
flowchart LR
    Task["Linux 6.12 Driver Task<br/>(C Source + Headers + Target Funcs)"] --> Prompt["Agent v3 Brain<br/>(ReAct Loop + Driver Field Guide)"]
    Prompt --> Tools["Anti-Leak Kernel ToolBox<br/>read_file / search_code / write_and_run_test"]
    Tools --> Build["Incremental Kbuild (~25s)<br/>drivers/kunit_agent_slot/agent_test.c"]
    Build -->|"GCC / Macro-Note Errors"| Feedback["Structured Diagnostics<br/>+ Failing Code Snippets<br/>+ Uncovered Source Preview"]
    Build -->|"bzImage OK"| QEMU["QEMU x86_64 (~4s)<br/>KUnit KTAP + BusyBox 9p gcov"]
    QEMU --> Feedback
    Feedback -->|"Self-Repair & Coverage Boost"| Prompt
    QEMU -->|"100% PASS Candidate"| Mut["Mutation Testing Engine<br/>(9 Kernel Bug Operators)"]
    Mut --> Report["Final Scorecard<br/>Compile / Pass / Cov / Mutation Score"]
```

---

## 核心工程亮点

1. **秒级增量 KUnit + 真机 `gcov/lcov` 评测闭环（`src/benchmark/evaluate_kunit.py`）**
   * 在内核源码树植入固定测试插槽 `drivers/kunit_agent_slot/agent_test.c`，仅对 16 个目标驱动精准开启 `GCOV_PROFILE_<obj> := y`；
   * 首次编好 x86_64 基座内核并缓存为 ~78 MB `.tar.zst` 后，每轮验证只需 **~25 秒增量编译 + ~4 秒 QEMU 跑测**；
   * 内置 ~1 MB BusyBox `initramfs`，启动完 KUnit 后自动挂载 `debugfs` 与 `virtio-9p` 导出 `.gcda`，并扣除**开机基线覆盖行**去水分，杜绝虚高覆盖率。
2. **严格防泄题工具箱与结构化诊断（`src/tools/kernel_tools.py`, `src/benchmark/parsers.py`）**
   * 严格拦截所有上游参考测试文件（`*_test.c`、`*-kunit.c`、`*/tests/*.c`、`lib/kunit/*.c`）和路径逃逸，同时允许 Agent 回读自己生成的 `agent_test.c`；
   * 完整提取 Linux 6.12 KTAP 多行 `Expected ...` 实际值、内核 Panic `RIP:` / `Call Trace:` 崩溃函数栈、以及 GCC 头文件宏展开（`<kunit/test.h>`）映射到 `agent_test.c` 的精确出错行与前后代码片段；
   * 单轮 `write_and_run_test` 合并写码与评测，平均评估迭代次数从 v2 的 `1.62` 次提升至 `4.81` 次。
3. **内核驱动测试实战指南与覆盖率引导补漏（`src/prompts/kunit_driver_guide.md`, `src/agent/loop.py`）**
   * 沉淀不透明结构体（如 `struct thermal_zone_device` 必须走注册 API）、CCF 未注册 `clk_hw` 空指针陷阱、假 MMIO 内存寄存器、`devm_*` 清理与 KUnit 宏类型安全规范；
   * 通过 `uncovered_source_preview` 与低覆盖率一次性补漏护栏，把 `clk-divider`、`usb/common` 等任务的行覆盖率推升至 **94% ~ 98%+**。
4. **9 算子内核驱动变异测试验错器（`src/benchmark/mutation_eval.py`）**
   * 覆盖 `IF_BITMASK_NEGATE`（100% 抓出）、`BITWISE_ASSIGN_FLIP`（100%）、`ERRNO_TO_ZERO`（90.9%）、`EQUALITY_FLIP`（80%）、`LOGICAL_FLIP`（80%）、`RELATIONAL_BOUNDARY`（50%）等 9 类真实驱动缺陷，全 72 个有效变异体零编译失败，`finally` 强制安全回滚原驱动源码与 `.o`。
5. **纯 Python 标准库零依赖 + 多后端支持（`src/agent/llm_client.py`）**
   * 支持 `deepseek` / `openai_compat`（兼容本地 vLLM/Ollama 开源代码模型）/ `colab_ai` / `gemini_api` 无缝切换，内置按题断点续跑（`resume=True`）与异常隔离重试。

---

## 目录结构

```text
linux-driver-agent/
├── configs/
│   └── phase1_base.kunitconfig            # Linux 6.12 x86_64 KUnit + gcov + 9p 基础配置
├── datasets/
│   └── tasks/phase1_kunit_tasks.jsonl     # 16 道三档难度 Linux 6.12 驱动测试考题集
├── experiments/
│   ├── PHASE1_FINAL_REPORT.md             # Phase 1 完整消融对比与变异测试终结报告
│   ├── step0_kunit_verify_report.txt      # Step 0 官方 KUnit 环境验收日志
│   ├── step1_evaluator_smoke_report.json  # Step 1 评估器冒烟与正反例校验报告
│   ├── step2_easy_colab_ai_v2/report.md   # Step 2 Easy 档 Gemini 对比成绩单
│   ├── step3_deepseek_v2_full/report.md   # Step 3 全 16 题 Baseline vs Agent v2 成绩单
│   ├── step3_deepseek_v3_full/report.md   # Step 3 全 16 题 Agent v3 最终成绩单
│   └── step3_mutation_eval/mutation_report.md  # 全 16 题变异测试验错对比表
├── notebooks/
│   ├── 01_step1_evaluator_smoke_test.ipynb
│   ├── 02_step2_agent_vs_baseline.ipynb
│   ├── 03_step3_deepseek_full_benchmark.ipynb
│   └── 04_step3_agent_v3_and_mutation.ipynb    # 一键复现 Agent v3 + 变异测试流水线
├── src/
│   ├── cli.py                             # 统一 CLI 入口 (linux-driver-agent)
│   ├── agent/
│   │   ├── llm_client.py                  # 多后端 LLM 客户端 (DeepSeek/OpenAI-compat/Colab/Gemini)
│   │   ├── loop.py                        # Baseline & ReAct 自修复主循环 + 覆盖率补漏护栏
│   │   └── protocol.py                    # 混合 JSON + C 代码围栏解析器与截断/幻觉防护
│   ├── benchmark/
│   │   ├── evaluate_kunit.py              # 增量 Kbuild + QEMU + 9p gcov/lcov 自动打分器
│   │   ├── mutation_eval.py               # 9 算子内核驱动变异测试引擎
│   │   ├── parsers.py                     # GCC 宏展开 / KTAP 多行断言 / Panic / lcov 解析器
│   │   ├── run_experiment.py              # 断点续跑批量跑分器与分档 Markdown 报告生成器
│   │   └── tasks.py                       # 考题集加载与校验
│   ├── prompts/
│   │   ├── kunit_driver_guide.md          # Linux 6.12 驱动 KUnit 实战与防坑指南
│   │   └── kunit_prompts.py               # 系统提示词与大文件目标函数行索引构造器
│   └── tools/
│       └── kernel_tools.py                # 防泄题源码阅读/检索/单轮写码评测工具箱
└── tests/                                 # 全套本地离线单元测试（25 项，纯 Python 毫秒级运行）
```

---

## 快速开始（Quick Start）

### 1. 本地安装与离线单元测试（macOS / Linux，零内核依赖）

```bash
git clone https://github.com/WangWenjie99/linux-driver-agent.git
cd linux-driver-agent

# 运行全套 25 项单元测试（无需编译内核或配置 API Key）
python3 -m unittest discover -s tests -v

# 可选：以可编辑模式安装统一 CLI
pip install -e .
linux-driver-agent list-tasks
```

### 2. 在 Linux 或 Google Colab（免费 CPU 运行时）复现完整实验

推荐使用 [notebooks/04_step3_agent_v3_and_mutation.ipynb](notebooks/04_step3_agent_v3_and_mutation.ipynb) 在 Google Colab 一键复现；或在任意已安装 `gcc`、`qemu-system-x86_64`、`lcov`、`busybox-static`、`cpio` 的 Linux 机器上通过 CLI 运行：

```bash
# Step 1: 一次性准备 Linux 6.12 增量基座（首次 ~15 分钟，之后每轮验证仅 ~25 秒）
linux-driver-agent prepare \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_p1

# Step 2: 运行 Agent v3 全 16 题（支持按题断点续跑，需设置 DEEPSEEK_API_KEY）
export DEEPSEEK_API_KEY="your-key"
linux-driver-agent run \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_p1 \
    --output-dir ./experiments/my_v3_run \
    --backend deepseek --model deepseek-chat \
    --mode agent --tier all --max-turns 12

# Step 3: 运行变异测试验错（验证生成测试集的真实抓 Bug 能力）
linux-driver-agent mutate \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_p1 \
    --output-dir ./experiments/my_mutation_run \
    --suite agent_v3=./experiments/my_v3_run/agent_tests \
    --max-mutants 5
```

---

## 演进路线图（Roadmap）

本项目规划为同仓递进的两阶段闭环架构：

* **Phase 1（`v1.0.0` ✅ 已完成）：Linux 驱动 KUnit 单元测试自动生成与变异验错 Agent**
  * [x] Step 0–1：Linux 6.12 增量 KUnit + QEMU + virtio-9p gcov 评测基础设施与 16 题三档基准
  * [x] Step 2–3：Agent v2 → Agent v3 深度工程迭代（100% 编译 / 93.75% 全绿 / 87.1% 行覆盖）+ 9 算子驱动变异测试验错（73.61% 端到端抓 Bug 率）
* **Phase 2（`v2.0.0` 🚧 即将基于本仓库迭代）：Linux 驱动跨版本补丁自动回移 + 自动 KUnit 回归验收合体**
  * [ ] Step 4：复用 `src/agent/` 控制底座，新增 Git 历史符号演变检索（`git_log_symbol` / `git_blame`）、补丁应用与局部驱动编译（`make M=drivers/xxx`）工具
  * [ ] Step 5：基于开源 Linux `stable` LTS 分支构建真实驱动跨版本回移基准集
  * [ ] Step 6：**Phase 1 + Phase 2 终极合体**——完成补丁自动回移与编译修复后，自动调用 Phase 1 KUnit Agent 针对改动函数生成并执行回归测试，彻底解决“编译通过 ≠ 逻辑没改歪”的内核工程痛点（可选结合开源代码模型 LoRA 微调）

---

## 合规与安全声明

* 本项目全部实验仅使用公开开源的 [kernel.org](https://www.kernel.org/) Linux 6.12 官方源码，不含任何非公开或专有代码。
* 所有大模型 API Key 仅通过环境变量或 Colab Secrets 在运行时注入，仓库中绝不保存任何密钥或个人隐私信息。
* 项目 Python 框架采用 [MIT License](LICENSE)；生成的 Linux 内核 KUnit C 测试文件遵循 Linux 内核惯例标注 `SPDX-License-Identifier: GPL-2.0`。
