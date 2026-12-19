# Linux-Driver-Agent

[![CI](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Linux 6.12](https://img.shields.io/badge/Linux-6.12-orange.svg)](https://www.kernel.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) · [简体中文](README_CN.md)

Linux-Driver-Agent 为 Linux 驱动生成 KUnit 测试。它把每份候选测试编进 Linux 6.12，用 QEMU 启动内核，再把编译错误、测试失败和覆盖率反馈给模型。

在 40 道评测题中，模型单次生成的测试有 **2 套通过**，使用 Agent 后有 **30 套通过**。为了检验测试能否发现错误，评测器还会故意改动驱动，观察哪些改动能触发测试失败。

## 功能

- **分析驱动。** Agent 可以读取驱动源码、头文件和构建配置。文件工具会限制对内核已有测试的访问。
- **测试私有函数。** 为调用 `static` 函数，评测器会临时在驱动里引入测试代码。评测结束后恢复原文件，编译失败时也会回滚。
- **根据变异测试改进断言。** 每个故意改错的驱动版本叫作一个变异体。Agent 可在预算内用开发集变异体改进测试，最终评分使用单独的盲测集。
- **支持复验和续跑。** 评测器记录启动覆盖率，标记不完整的运行，检查断点与配置是否匹配，并为共享构建目录加锁。
- **支持多种模型。** 离线核心仅依赖 Python 3.10+ 标准库，可接入 DeepSeek、Gemini、Colab AI 或本地 OpenAI 兼容服务。

## 实测结果

以下数据来自 S7 重构前的 [v1.2 实验](experiments/V1_2_BENCH2_AGENT_V4_REPORT.md)。实验使用 DeepSeek（请求模型 `deepseek-chat`，报告记录 `deepseek-flash`），每题最多 14 轮，共 40 道 Linux 6.12 驱动任务。其中 16 题有上游 KUnit 测试可作对照。

| 指标 | 模型单次生成 | 上游 KUnit 测试 | Linux-Driver-Agent |
| :--- | :---: | :---: | :---: |
| 编译通过率 | 27.5% (11/40) | 87.5% (14/16) | **97.5% (39/40)** |
| KUnit 通过率 | 5.0% (2/40) | 87.5% (14/16) | **75.0% (30/40)** |
| 目标函数行覆盖率 | 20.8% | 58.1%（14 道通过题） | **81.9%** |
| 盲测变异体检出率（仅通过题） | 60.0% (3/5) | 37.3% (22/59) | **72.1% (93/129)** |
| 盲测变异体检出率（全部 40 题） | 1.7% (3/176) | 12.5% (22/176) | **52.8% (93/176)** |

[逐题明细](experiments/v1_2_bench2_heldout_mutation/mutation_report.md)共列出 177 个盲测变异体。按 v1.2 计分规则，`v2_hard_hid_uclogic_params` 的 5 个变异体中有 4 个计入分母，因此全量评分使用 176 个。某题没有对应测试或测试未通过时，该题检出数为零。

在双方都通过的 11 题中，Agent 检出 **30/45** 个变异体，上游测试检出 **20/45** 个。逐题比较，Agent 有 7 题检出更多，4 题持平。

另一次真实缺陷回归实验中，Agent 在已修复的 `drivers/pwm/core.c` 上生成测试，再到 Linux 6.12.0 上运行，检出了补丁 [d526e11ab274](datasets/regressions_6_12/v2_hard_pwm_core_d526e11ab274.patch) 修复的问题。

<details>
<summary>查看按难度、测试集成方式和留出子系统划分的明细</summary>

| 子集 | 单次生成通过率 | Agent 编译率 / 通过率 / 文件行覆盖率 | 子集全量盲测变异体检出率 |
| :--- | :---: | :---: | :---: |
| 简单（8 题） | 25.0% (2/8) | 100% / 100% / 98.8% | 82.8% (24/29) |
| 中等（14 题） | 0.0% (0/14) | 92.9% / 78.6% / 79.6% | 56.9% (33/58) |
| 困难（18 题） | 0.0% (0/18) | 100% / 61.1% / 54.3% | 40.4% (36/89) |
| 内嵌测试（16 题） | 6.3% (1/16) | 93.8% / 81.3% / 58.3% | 58.3% (42/72) |
| 留出子系统 `pwm` 和 `hid`（6 题） | 0.0% (0/6) | 100% / 83.3% / 64.2% | 57.1% (16/28) |

最后两行与难度分组有重叠。按[题库](datasets/tasks/driver_kunit_bench_v2.jsonl)中的 `integration_mode=in_file_include` 筛选后，只统计测试通过的 13 题，Agent 检出 **42/59（71.2%）** 个有效变异体。这里依据逐题明细更正了历史汇总中的 45/62。

[逐题覆盖率](experiments/v1_2_bench2_deepseek_agent_v4/report.md) · [上游测试结果](experiments/v1_2_human_upstream_ref/human_baseline_report.md) · [早期实验报告](experiments/PHASE1_FINAL_REPORT.md)

</details>

## 安装

macOS 和 Linux 都能运行离线测试和驱动分析。编译运行内核需要 Linux 环境、[Linux 6.12 源码](https://www.kernel.org/)、内核构建依赖、`qemu-system-x86_64`、`lcov`、`busybox-static` 和 `cpio`。下方 DeepSeek 示例会调用模型 API，可能产生费用。

```bash
git clone https://github.com/WangWenjie99/linux-driver-agent.git
cd linux-driver-agent

# 运行全部 187 项离线单测（无需内核源码或 API Key）
python3 -m unittest discover -s tests -p "test_*.py"

# 安装核心命令行工具。如需 Gemini 后端，改用 python3 -m pip install -e ".[gemini]"
python3 -m pip install -e .
```

## 使用

查看内置的 40 个驱动任务，或者分析任意 Linux 驱动文件：

```bash
linux-driver-agent list-tasks --tasks datasets/tasks/driver_kunit_bench_v2.jsonl
linux-driver-agent analyze drivers/hwmon/tmp102.c --kernel-dir /path/to/linux-6.12
```

以下命令在 Linux 上执行。请在生成测试前设置环境变量 `DEEPSEEK_API_KEY`。如使用 Colab，[Notebook 06](notebooks/06_v1_2_bench2_agent_v4_full.ipynb) 需要先在 Google Drive 中准备项目文件和内核缓存，并在 Colab Secrets 中配置密钥。直接使用 Linux 命令行则可以从源码构建，无需预编译缓存。

```bash
# 1. 一次性编译可复用的 Linux 6.12 基础内核镜像
linux-driver-agent prepare \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --base-config configs/v1_1_bench2.kunitconfig

# 2. 运行 Agent 自动生成并加固测试
: "${DEEPSEEK_API_KEY:?Set DEEPSEEK_API_KEY before running the agent}"
linux-driver-agent run \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --output-dir ./experiments/my_v4_run \
    --backend deepseek --model deepseek-chat \
    --mode agent --tier all --max-turns 14 \
    --mutation-guided --max-mutation-probes 2 --mutation-probe-mutants 3

# 3. 用留出的盲测变异体评估测试的检错能力
linux-driver-agent mutate \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --output-dir ./experiments/my_heldout_mutation \
    --partition heldout --max-mutants 5 \
    --suite agent_v4=./experiments/my_v4_run/agent_tests
```

## 命令一览

| 命令 | 说明 |
| :--- | :--- |
| `list-tasks` | 查看内置评测驱动列表（16 题 v1.0 / 40 题 Bench 2.0） |
| `analyze` | 分析任意驱动 `.c` 文件的 Kconfig、Makefile、头文件和函数列表 |
| `prepare` | 构建基础 Linux 6.12 内核、覆盖率镜像和开机基线 |
| `evaluate` | 在 QEMU 中增量编译并运行单个候选测试文件 |
| `smoke-test` | 用内置 RTC 测试验证内核环境是否正常 |
| `run` | 运行单次裸写与 Agent 循环评测，支持安全断点续跑 |
| `mutate` | 往驱动注入 Bug 并统计各套测试的真实抓错率 |
| `regress` | 用 11 个真实 Linux `6.12.y` 历史 Bug 修复补丁做回归验证 |
| `upstream-eval` | 运行 Linux 内核原厂人工 KUnit 测试作为参照基线 |

<details>
<summary>项目结构</summary>

```text
linux-driver-agent/
├── src/
│   ├── cli.py          # 统一命令行入口（9 个子命令）
│   ├── resources.py    # 内置题库、配置与补丁资源加载器
│   ├── core/           # 共享核心数据类型与窄接口
│   ├── llm/            # DeepSeek、OpenAI 兼容（vLLM/Ollama）、Gemini、Colab AI、Mock
│   ├── agent/          # Agent 执行器、状态、探测预算策略、上下文压缩、轨迹与协议
│   ├── tools/          # 防泄露文件/搜索/运行工具箱与驱动静态分析器
│   ├── prompts/        # 提示词模板与 Linux 驱动测试指南
│   ├── kernel/         # 工作区回滚与并发锁、C 函数分析、日志解析、编译、QEMU 与覆盖率
│   ├── evaluation/     # 评分规则与 13 类驱动变异算子
│   └── benchmark/      # 版本化断点、统一统计与报告、各类评测编排器
├── datasets/           # 16 题 / 40 题评测集 + 11 个真实 Linux 6.12.y 修复补丁
├── configs/            # Linux 6.12 x86_64 KUnit + 覆盖率配置
├── notebooks/          # Google Colab 复现笔记本（01–06）
├── experiments/        # 实验报告与成绩明细
└── tests/              # 19 个测试模块，187 项离线单元测试（Python 3.10–3.12）
```

</details>

## 后续计划

- **v1.0 – v1.2（已完成）：** 真内核自修复闭环、私有 `static` 函数测试、40 题评测集、变异反馈加固、真实历史 Bug 回归验证，以及工程化模块化重构（`refactor-s7-baseline`，187 项单测）。
- **v1.3（下一步）：** 开源小模型（`Qwen2.5-Coder` 7B/14B/32B、`DeepSeek-Coder-V2-Lite`，基于 vLLM）与 DeepSeek、Gemini 的横向对比。
- **v1.4：** 在 60~80 个独立驱动上微调专用 7B 驱动测试模型（`DriverKUnit-Coder-7B`）。
- **v1.5：** 一键命令 `linux-driver-agent generate drivers/xxx/foo.c`，自动过 `checkpatch.pl` 并输出可直接提交社区的 `.patch`。
- **v2.0：** Linux 驱动跨版本补丁回移 Agent，直接挂载 KUnit 自动回归验证。

## 协议与合规

全部源码与实验仅使用 [kernel.org](https://www.kernel.org/) 公开开源 Linux 6.12 代码。API Key 仅通过运行时环境变量传入，不写入仓库。

框架源码采用 [MIT](LICENSE) 协议；生成的内核 KUnit 测试文件遵循内核社区规范使用 `SPDX-License-Identifier: GPL-2.0`。
