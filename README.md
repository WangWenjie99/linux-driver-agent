# Linux-Driver-Agent

[![CI](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Linux 6.12](https://img.shields.io/badge/Linux-6.12-orange.svg)](https://www.kernel.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) · [简体中文](README_CN.md)

Linux-Driver-Agent generates KUnit tests for Linux drivers. It builds each candidate against Linux 6.12, boots it in QEMU, and feeds compiler errors, test failures and coverage back to the model.

In a 40-task benchmark, **30 generated suites passed** with the agent, compared with **2** using a single model response. To check whether those tests detect faults, the evaluator also runs them against deliberately modified drivers.

## What it does

- **Driver analysis.** The agent reads driver source, headers and build configuration. Its file tools restrict access to existing kernel tests.
- **Testing private functions.** For `static` functions, the runner temporarily includes test code in the driver and restores the original files after evaluation, including failed builds.
- **Mutation feedback.** The agent uses a limited number of development mutants to improve assertions. A separate set of held-out mutants is reserved for grading.
- **Reproducible runs.** The evaluator tracks boot coverage, flags incomplete results, checks checkpoint compatibility and locks shared build workspaces.
- **Model support.** The offline core uses the Python 3.10+ standard library. Model options include DeepSeek, Gemini, Colab AI and local OpenAI-compatible servers.

## Results

The [v1.2 experiment](experiments/V1_2_BENCH2_AGENT_V4_REPORT.md) used DeepSeek (`deepseek-chat`, reported as `deepseek-flash`) with up to 14 agent turns on 40 Linux 6.12 tasks. These historical results predate the S7 refactor. The upstream comparison covers 16 tasks with available KUnit suites.

| Metric | Single-shot LLM | Upstream KUnit | Linux-Driver-Agent |
| :--- | :---: | :---: | :---: |
| Compiles | 27.5% (11/40) | 87.5% (14/16) | **97.5% (39/40)** |
| Passes KUnit | 5.0% (2/40) | 87.5% (14/16) | **75.0% (30/40)** |
| Target function line coverage | 20.8% | 58.1% *(14 passing)* | **81.9%** |
| Held-out mutants detected on passing tasks | 60.0% (3/5) | 37.3% (22/59) | **72.1% (93/129)** |
| Held-out mutants detected across all 40 tasks | 1.7% (3/176) | 12.5% (22/176) | **52.8% (93/176)** |

The [per-task results](experiments/v1_2_bench2_heldout_mutation/mutation_report.md) list 177 generated held-out mutants. The v1.2 scoring rule counted 176 because only 4 of 5 mutants counted for `v2_hard_hid_uclogic_params`. The all-task score gives no credit for tasks with missing or failing suites.

On the 11 tasks where both the agent and upstream suites passed, the agent detected **30/45** mutants and upstream tests detected **20/45**. The agent scored higher on seven tasks and tied on four.

In a separate historical regression check, tests generated on the fixed `drivers/pwm/core.c` detected the defect addressed by [d526e11ab274](datasets/regressions_6_12/v2_hard_pwm_core_d526e11ab274.patch) when run on Linux 6.12.0.

<details>
<summary>Breakdown by difficulty, integration mode and held-out subsystem</summary>

| Subset | Single-shot pass | Agent compile / pass / file line coverage | Held-out mutants detected across the subset |
| :--- | :---: | :---: | :---: |
| Easy (8 tasks) | 25.0% (2/8) | 100% / 100% / 98.8% | 82.8% (24/29) |
| Medium (14 tasks) | 0.0% (0/14) | 92.9% / 78.6% / 79.6% | 56.9% (33/58) |
| Hard (18 tasks) | 0.0% (0/18) | 100% / 61.1% / 54.3% | 40.4% (36/89) |
| In-file tests (16 tasks) | 6.3% (1/16) | 93.8% / 81.3% / 58.3% | 58.3% (42/72) |
| Held-out `pwm` and `hid` (6 tasks) | 0.0% (0/6) | 100% / 83.3% / 64.2% | 57.1% (16/28) |

The last two rows overlap the difficulty tiers. Using `integration_mode=in_file_include` from the [task list](datasets/tasks/driver_kunit_bench_v2.jsonl), the agent detected **42/59 (71.2%)** valid mutants on the 13 passing in-file tasks. This calculation uses the per-task rows and corrects the 45/62 figure in the archived summary.

[Per-task coverage](experiments/v1_2_bench2_deepseek_agent_v4/report.md) · [Upstream KUnit results](experiments/v1_2_human_upstream_ref/human_baseline_report.md) · [Earlier benchmark](experiments/PHASE1_FINAL_REPORT.md)

</details>

## Install

Offline tests and driver analysis run on macOS and Linux. Kernel runs require Linux, the [Linux 6.12 source](https://www.kernel.org/), kernel build dependencies, `qemu-system-x86_64`, `lcov`, `busybox-static` and `cpio`. The DeepSeek example uses a model API and may incur charges.

```bash
git clone https://github.com/WangWenjie99/linux-driver-agent.git
cd linux-driver-agent

# Run all 187 offline tests (no kernel or API key needed)
python3 -m unittest discover -s tests -p "test_*.py"

# Install the core CLI. For the Gemini backend, use python3 -m pip install -e ".[gemini]"
python3 -m pip install -e .
```

## Usage

Inspect the built-in 40-driver benchmark or analyze any Linux driver file:

```bash
linux-driver-agent list-tasks --tasks datasets/tasks/driver_kunit_bench_v2.jsonl
linux-driver-agent analyze drivers/hwmon/tmp102.c --kernel-dir /path/to/linux-6.12
```

Run the following commands on Linux. Set `DEEPSEEK_API_KEY` in your environment before the generation step. For Colab, [Notebook 06](notebooks/06_v1_2_bench2_agent_v4_full.ipynb) expects the project in Google Drive, prebuilt kernel caches and a Colab secret. The Linux CLI can build from source without those caches.

```bash
# 1. Build the reusable Linux 6.12 base image once
linux-driver-agent prepare \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --base-config configs/v1_1_bench2.kunitconfig

# 2. Generate and harden tests with mutation feedback
: "${DEEPSEEK_API_KEY:?Set DEEPSEEK_API_KEY before running the agent}"
linux-driver-agent run \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --output-dir ./experiments/my_v4_run \
    --backend deepseek --model deepseek-chat \
    --mode agent --tier all --max-turns 14 \
    --mutation-guided --max-mutation-probes 2 --mutation-probe-mutants 3

# 3. Evaluate the generated tests on held-out mutants
linux-driver-agent mutate \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --output-dir ./experiments/my_heldout_mutation \
    --partition heldout --max-mutants 5 \
    --suite agent_v4=./experiments/my_v4_run/agent_tests
```

## Commands

| Command | Purpose |
| :--- | :--- |
| `list-tasks` | List benchmark drivers (16-driver v1.0 or 40-driver Bench 2.0) |
| `analyze` | Inspect a driver `.c` file for Kconfig, Makefile, headers, and static/exported functions |
| `prepare` | Build the base Linux 6.12 kernel, coverage initramfs, and boot baseline |
| `evaluate` | Compile and run a single candidate test file in QEMU |
| `smoke-test` | Sanity-check the kernel environment with a known-good RTC test |
| `run` | Run single-shot baseline and/or agent loop with checkpoint resume |
| `mutate` | Inject driver bugs and score how many each test suite catches |
| `regress` | Test suites against 11 real upstream Linux `6.12.y` bugfix patches |
| `upstream-eval` | Run Linux maintainers' own KUnit tests as a reference baseline |

<details>
<summary>Repository layout</summary>

```text
linux-driver-agent/
├── src/
│   ├── cli.py          # Unified CLI (9 commands)
│   ├── resources.py    # Packaged dataset, config, and patch loader
│   ├── core/           # Shared data types and narrow interfaces
│   ├── llm/            # DeepSeek, OpenAI-compat (vLLM/Ollama), Gemini, Colab AI, Mock
│   ├── agent/          # Agent runner, state, probe budget policy, context, trajectory, protocol
│   ├── tools/          # Anti-leak file/search/run toolbox and static driver analyzer
│   ├── prompts/        # Prompt templates and kernel driver testing guide
│   ├── kernel/         # Workspace rollback & locks, C analysis, parsers, Kbuild, QEMU, coverage
│   ├── evaluation/     # Pure scoring rules and 13 driver bug mutation operators
│   └── benchmark/      # Versioned checkpoints, metrics, reports, and benchmark runners
├── datasets/           # 16-task & 40-task benchmarks + 11 real Linux 6.12.y bugfix patches
├── configs/            # Linux 6.12 x86_64 KUnit + coverage configs
├── notebooks/          # Google Colab notebooks (01–06)
├── experiments/        # Benchmark reports and scorecards
└── tests/              # 19 test modules, 187 offline unit tests (Python 3.10–3.12)
```

</details>

## Roadmap

- **v1.0 – v1.2 (done):** Real Linux 6.12 loop, private `static` function testing, 40-driver benchmark, mutation-guided hardening, real bug regression verification, and full modular refactor (`refactor-s7-baseline`, 187 tests).
- **v1.3 (next):** Compare small open-weight code models (`Qwen2.5-Coder` 7B/14B/32B, `DeepSeek-Coder-V2-Lite` on vLLM) against DeepSeek and Gemini.
- **v1.4:** Fine-tune a dedicated 7B driver-testing model (`DriverKUnit-Coder-7B`) on 60–80 separate training drivers.
- **v1.5:** One-command `linux-driver-agent generate drivers/xxx/foo.c` outputting a `checkpatch.pl`-clean upstream `.patch`.
- **v2.0:** Automated cross-version Linux driver patch backporting verified by generated KUnit tests.

## License & Compliance

Only public open-source Linux 6.12 code from [kernel.org](https://www.kernel.org/) is used. API keys are passed via environment variables at runtime and never committed.

Framework: [MIT](LICENSE). Generated kernel test files: `SPDX-License-Identifier: GPL-2.0`.
