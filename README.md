# Linux-Driver-Agent

[![CI](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Linux 6.12](https://img.shields.io/badge/Linux-6.12-orange.svg)](https://www.kernel.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) · [简体中文](README_CN.md)

Most AI-generated Linux driver tests don't compile. The few that do usually pass without catching a single bug.

A green test run is not the same as a good test. Linux-Driver-Agent puts the model inside a real Linux 6.12 kernel build and QEMU loop, feeds back real compiler errors, crashes, and line coverage, and then breaks the driver on purpose to test the tests. If an injected bug slips through, the agent keeps going until it catches it.

## What it does

- **Reads the driver, not the answers.** Inspects the driver source, headers, and build config while blocking Linux's own existing test files so the model can't copy them.
- **Tests private functions without editing your code.** Real peripheral drivers keep most of their logic in `static` functions. The runner mounts tests temporarily at build time and restores every file byte-for-byte afterward, even if a build fails midway.
- **Runs against a real Linux 6.12 kernel.** After a one-time base build (~15 min, reusable as a 79.5 MB cache), each test cycle takes about 25 seconds to compile and 4 seconds to boot in QEMU. Works on Linux or a free Google Colab CPU.
- **Breaks the driver to test the test.** Once tests pass and hit the coverage target, the agent injects realistic driver bugs (flipped bit checks, dropped error codes, off-by-one boundaries) and strengthens assertions whenever a bug survives. Final grading uses a separate, unseen set of bugs.
- **Keeps runs honest and reproducible.** Strips kernel startup noise out of coverage, treats timeouts without failure proof as inconclusive instead of fake passes or fake bug kills, fingerprints checkpoints so models and configs never mix, and locks workspaces for safe parallel runs.
- **Zero external dependencies.** Pure Python 3.10+ standard library core with 187 offline unit tests. Plugs into DeepSeek, Gemini, Colab AI, or any local OpenAI-compatible server (`vLLM`, Ollama).

## Results

Tested on **40 real Linux 6.12 drivers** across 16+ subsystems (`rtc`, `clk`, `drm`, `usb`, `regmap`, `iio`, `thermal`, `input`, `gpio`, `hwmon`, `power`, `i2c`, `spi`, `pwm`, `hid`, `net/phy`, `lib`) using DeepSeek (`deepseek-chat`, 14 turns max) against **176 unseen bugs**.

| Metric | Single-shot LLM | Linux maintainers *(16 drivers)* | Linux-Driver-Agent |
| :--- | :---: | :---: | :---: |
| Compiles | 27.5% (11/40) | 87.5% (14/16) | **97.5% (39/40)** |
| Passes all tests | 5.0% (2/40) | 87.5% (14/16) | **75.0% (30/40)** |
| Target function line coverage | 20.8% | 58.1% *(passing)* | **81.9%** |
| Unseen bugs caught (passing drivers) | 60.0% (3/5) | 37.3% (22/59) | **72.1% (93/129)** |
| Unseen bugs caught (all 40 drivers) | 1.7% (3/176) | 12.5% (22/176) | **52.8% (93/176)** |

On the 11 drivers where both our agent and Linux maintainers' own tests pass (45 unseen bugs), Linux-Driver-Agent caught **66.7% (30/45)** vs. **44.4% (20/45)** — 7 wins, 4 ties, 0 losses, including beating Linux's 396-test `regmap-kunit.c` (60% vs. 40%) and tripling `hid-uclogic-core` (60% vs. 20%).

On `drivers/pwm/core.c` (a subsystem never used during development), tests generated against fixed Linux `6.12.y` in 10 turns caught real upstream bug `d526e11ab274` (*"pwm: Fix invalid state detection"*) when run against buggy Linux `6.12.0`.

<details>
<summary>Full benchmark breakdown and v1.0.0 baseline numbers</summary>

| Subset (40-driver benchmark) | Single-shot pass | Agent compile / pass / target cov | Unseen bugs caught |
| :--- | :---: | :---: | :---: |
| Easy (8 drivers) | 25.0% (2/8) | 100% / 100% / 98.8% | 82.8% (24/29) |
| Medium (14 drivers) | 0.0% (0/14) | 92.9% / 78.6% / 84.3% | 56.9% (33/58) |
| Hard (18 drivers) | 0.0% (0/18) | 100% / 61.1% / 72.5% | 40.5% (36/89) |
| Private `static` drivers (16) | 6.3% (1/16) | 93.8% / 81.3% / 64.1% | 72.6% (45/62, passing) |
| Unseen subsystems `pwm` + `hid` (6) | 0.0% (0/6) | 100% / 83.3% / 76.8% | 57.1% (16/28; 86.7% on PWM) |

Full experiment reports: [V1_2_BENCH2_AGENT_V4_REPORT.md](experiments/V1_2_BENCH2_AGENT_V4_REPORT.md) · [PHASE1_FINAL_REPORT.md](experiments/PHASE1_FINAL_REPORT.md)

</details>

## Install

Works on macOS and Linux for offline tests and driver analysis. Full kernel runs need Linux (or a free Google Colab CPU) with `gcc`, `qemu-system-x86_64`, `lcov`, `busybox-static`, and `cpio`.

```bash
git clone https://github.com/WangWenjie99/linux-driver-agent.git
cd linux-driver-agent

# Run all 187 offline tests (no kernel or API key needed)
python3 -m unittest discover -s tests -p "test_*.py"

# Install CLI (no external dependencies)
pip install -e .
```

## Usage

Inspect the built-in 40-driver benchmark or analyze any Linux driver file:

```bash
linux-driver-agent list-tasks --tasks datasets/tasks/driver_kunit_bench_v2.jsonl
linux-driver-agent analyze drivers/hwmon/tmp102.c --kernel-dir /path/to/linux-6.12
```

Run the full Linux 6.12 pipeline (or open [notebooks/06_v1_2_bench2_agent_v4_full.ipynb](notebooks/06_v1_2_bench2_agent_v4_full.ipynb) in Google Colab):

```bash
# 1. Build the reusable Linux 6.12 base image once
linux-driver-agent prepare \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --base-config configs/v1_1_bench2.kunitconfig

# 2. Generate and harden tests with mutation feedback
export DEEPSEEK_API_KEY="your-api-key"
linux-driver-agent run \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --output-dir ./experiments/my_v4_run \
    --backend deepseek --model deepseek-chat \
    --mode agent --tier all --max-turns 14 \
    --mutation-guided --max-mutation-probes 2 --mutation-probe-mutants 3

# 3. Grade bug-catching power against unseen bugs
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
