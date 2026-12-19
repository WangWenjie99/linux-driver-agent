# Linux-Driver-Agent

[![CI](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Linux 6.12](https://img.shields.io/badge/Linux-6.12-orange.svg)](https://www.kernel.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) · [简体中文](README_CN.md)

让 AI 直接写 Linux 驱动测试，大多数连编译都过不了。就算勉强跑通了，往往也只是走个过场，真出 Bug 根本拦不住。

测试跑绿不等于代码测到位了。Linux-Driver-Agent 直接把模型放进真实的 Linux 6.12 内核和 QEMU 里跑：看报错自己修、看覆盖率自己补，跑通之后再故意往驱动里埋 Bug 反向考它。但凡有 Bug 蒙混过关，就继续补强断言，直到真能抓虫为止。

## 功能

- **只看驱动，不抄答案。** 自动读取驱动源码、头文件和构建配置，同时屏蔽内核自带的参考测试文件，防止模型直接照搬现成代码。
- **私有 `static` 函数照测不误，不留痕迹。** 真实外设驱动的核心逻辑大多藏在外部调不到的 `static` 函数里。工具在测试期间临时挂载，跑完后按字节无损还原原文件，就算编译中途报错也不会弄脏源码树。
- **跑在真正的 Linux 6.12 内核里。** 首次打好基础镜像后（约 15 分钟，可缓存为 79.5 MB 压缩包复用），后面每轮大约 25 秒增量编译、4 秒 QEMU 启动出结果。普通 Linux 机器或者免费 Google Colab CPU 就能跑。
- **故意埋 Bug 来考验测试质量。** 测试全绿且覆盖率达标后，系统会往驱动里注入常见驱动错误（位判断写反、漏返错误码、边界差一等）。只要有假 Bug 逃逸，Agent 就会补强断言；最终打分用的是另一批模型完全没见过的盲测 Bug。
- **结果扎实、可复现。** 覆盖率会自动扣掉内核开机自己走过的代码；超时且没有明确失败证据的测试不会算成“抓到 Bug”；断点带配置指纹，换模型或改参数不会静默混用旧结果；多进程并行自带文件锁防冲突。
- **零外部依赖，模型随便换。** 纯 Python 3.10+ 标准库实现，自带 187 项离线单元测试。支持 DeepSeek、Gemini、Colab AI，以及任何本地 OpenAI 兼容服务（`vLLM`、Ollama）。

## 实测结果

在 **40 个真实 Linux 6.12 驱动**上实测（覆盖 `rtc`、`clk`、`drm`、`usb`、`regmap`、`iio`、`thermal`、`input`、`gpio`、`hwmon`、`power`、`i2c`、`spi`、`pwm`、`hid`、`net/phy`、`lib` 等 16+ 子系统），使用 DeepSeek（`deepseek-chat`，最多 14 轮），在 **176 个未见过的盲测 Bug** 上验收：

| 指标 | 大模型单次裸写 | Linux 原厂人工测试 *(16 个驱动)* | Linux-Driver-Agent |
| :--- | :---: | :---: | :---: |
| 编译通过 | 27.5% (11/40) | 87.5% (14/16) | **97.5% (39/40)** |
| 全部测试通过 | 5.0% (2/40) | 87.5% (14/16) | **75.0% (30/40)** |
| 目标函数行覆盖率 | 20.8% | 58.1% *(通过题)* | **81.9%** |
| 盲测抓 Bug 率（通过驱动） | 60.0% (3/5) | 37.3% (22/59) | **72.1% (93/129)** |
| 盲测抓 Bug 率（全部 40 驱动） | 1.7% (3/176) | 12.5% (22/176) | **52.8% (93/176)** |

在双方都通过的 11 个驱动（45 个盲测 Bug）上，Linux-Driver-Agent 抓出 **66.7% (30/45)**，原厂维护者手写测试为 **44.4% (20/45)**，7 胜 4 平 0 负。其中既超过了 Linux 官方 396 条用例的 `regmap-kunit.c`（60% vs 40%），也在 `hid-uclogic-core` 上达到原厂 3 倍的抓错率（60% vs 20%）。

在开发期间从未接触过的 `drivers/pwm/core.c` 上，Agent 基于修复版 `6.12.y` 用 10 轮生成了测试套件，放到有缺陷的 Linux `6.12.0` 上运行，直接抓出了上游真实 Bug `d526e11ab274`（*"pwm: Fix invalid state detection"*）。

<details>
<summary>查看分难度明细与完整实验报告</summary>

| 子集（40 题评测集） | 裸写通过率 | Agent 编译 / 通过 / 目标函数覆盖率 | 盲测抓 Bug 率 |
| :--- | :---: | :---: | :---: |
| Easy（8 个驱动） | 25.0% (2/8) | 100% / 100% / 98.8% | 82.8% (24/29) |
| Medium（14 个驱动） | 0.0% (0/14) | 92.9% / 78.6% / 84.3% | 56.9% (33/58) |
| Hard（18 个驱动） | 0.0% (0/18) | 100% / 61.1% / 72.5% | 40.5% (36/89) |
| 私有 `static` 驱动（16 个） | 6.3% (1/16) | 93.8% / 81.3% / 64.1% | 72.6% (45/62，通过题) |
| 未见子系统 `pwm` + `hid`（6 个） | 0.0% (0/6) | 100% / 83.3% / 76.8% | 57.1% (16/28；PWM 86.7%) |

完整实验报告：[V1_2_BENCH2_AGENT_V4_REPORT.md](experiments/V1_2_BENCH2_AGENT_V4_REPORT.md) · [PHASE1_FINAL_REPORT.md](experiments/PHASE1_FINAL_REPORT.md)

</details>

## 安装

macOS 和 Linux 均可直接跑离线测试与静态驱动分析。真实内核运行需要 Linux 环境（或免费 Google Colab CPU），安装 `gcc`、`qemu-system-x86_64`、`lcov`、`busybox-static` 和 `cpio`。

```bash
git clone https://github.com/WangWenjie99/linux-driver-agent.git
cd linux-driver-agent

# 运行全部 187 项离线单测（无需内核源码或 API Key）
python3 -m unittest discover -s tests -p "test_*.py"

# 安装命令行工具（零第三方依赖）
pip install -e .
```

## 使用

查看内置的 40 个驱动任务，或者分析任意 Linux 驱动文件：

```bash
linux-driver-agent list-tasks --tasks datasets/tasks/driver_kunit_bench_v2.jsonl
linux-driver-agent analyze drivers/hwmon/tmp102.c --kernel-dir /path/to/linux-6.12
```

在真实 Linux 6.12 内核上跑完整流程（也可以直接用 Google Colab 打开 [notebooks/06_v1_2_bench2_agent_v4_full.ipynb](notebooks/06_v1_2_bench2_agent_v4_full.ipynb)）：

```bash
# 1. 一次性编译可复用的 Linux 6.12 基础内核镜像
linux-driver-agent prepare \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --base-config configs/v1_1_bench2.kunitconfig

# 2. 运行 Agent 自动生成并加固测试
export DEEPSEEK_API_KEY="your-api-key"
linux-driver-agent run \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --output-dir ./experiments/my_v4_run \
    --backend deepseek --model deepseek-chat \
    --mode agent --tier all --max-turns 14 \
    --mutation-guided --max-mutation-probes 2 --mutation-probe-mutants 3

# 3. 用未见过的盲测 Bug 验收抓错能力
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
