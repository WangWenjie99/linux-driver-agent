# Linux-Driver-Agent

[![CI](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Linux 6.12](https://img.shields.io/badge/Linux-6.12%20KUnit-orange.svg)](https://www.kernel.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v1.2.0%20(Agent%20v4%20%2B%20Bench%202.0)-brightgreen.svg)](https://github.com/WangWenjie99/linux-driver-agent/releases)

> **An autonomous AI Agent closed-loop system for real Linux 6.12 kernel drivers** — statically analyzing arbitrary driver C sources/Kconfig/Makefiles, synthesizing KUnit tests (both `standalone` and `in_file_include` for `static` private driver functions), running incremental x86_64 QEMU builds with optional **KASAN/UBSAN** sanitizers, extracting file-wide & **function-scoped** `gcov/lcov` coverage via virtio-9p, driving **two-stage mutation-guided assertion hardening (Agent v4)** using strictly isolated Dev-partition mutants, and verifying real bug-catching power via **Blind Held-Out Mutation Testing** and **real upstream Linux `6.12.y` `Fixes:` bug regressions**.

### What's New in `v1.2.0`
* **Agent v4 — Two-Stage Mutation-Guided Self-Refinement (`--mutation-guided`)**: Upgrades the mutation engine from 9 to **13 Linux-driver mutation operators** (adding `ERR_PTR_CORRUPT`, `IS_ERR_NEGATE`, `BIT_LITERAL_SHIFT`, `BOUNDARY_CONST_SHIFT`) with **covered-line filtering** and **SHA-256 deterministic line-level `Dev` vs. `Held-Out` partitioning (0% line overlap)**. Stage 1 enforces coverage-first completion (`STAGE 1 FIRST` guardrail); Stage 2 invokes `probe_mutants` on `Dev` mutants to harden assertions without ever regressing passing tests.
* **Full 40-Task DriverKUnit-Bench 2.0 Evaluation (16+ Subsystems, 16 `in_file_include` Static Drivers, 6 OOD Drivers)**: Agent v4 achieves **97.5% (39/40) compile rate**, **75.0% (30/40) full KUnit pass rate (15× single-shot Baseline's 5.0%)**, **72.04% file / 81.88% target-function line coverage**, and **52.84% (93/176) end-to-end Blind Held-Out bug-catch rate (31× Baseline's 1.70%)**.
* **Head-to-Head vs. Upstream Linux 6.12 Human Maintainer KUnit Tests (`linux-driver-agent upstream-eval`)**: On the **11 shared passing drivers** (45 unseen Held-Out mutants), Agent v4 catches **66.67% (30/45)** vs. Linux kernel maintainers' **44.44% (20/45)** — **+22.23% higher with a 7–4–0 win–tie–loss record** (including beating Linux's 396-test `regmap-kunit.c` 60% vs. 40% and tripling `hid-uclogic-core` 60% vs. 20% on an unseen OOD subsystem).
* **Strong Zero-Shot OOD & Static-Driver Generalization**: On the **6 unseen OOD tasks** (`drivers/pwm` + `drivers/hid`), Agent v4 achieves **100% compile / 83.3% (5/6) pass** (Baseline `0/6`) and **86.7% (13/15)** Blind Held-Out bug-catch rate across all 3 OOD PWM drivers (`pwm-lpss`, `pwm-pca9685`, `drivers/pwm/core.c`).
* **Real Historical `linux-6.12.y` Bug Regression Catch & Engineering Hardening**: Evaluates all 4 suites against 11 verified single-file `6.12.y` `Fixes:` patches (`v2_med_gpio_swnode` and OOD `v2_hard_pwm_core` directly flag behavioral deltas on real upstream bug paths where human KUnit coverage is 0%), and proves forward regression catching end-to-end — Agent v4 running on fixed `6.12.y` OOD `drivers/pwm/core.c` **officially catches real upstream bug `d526e11ab274` (*"pwm: Fix invalid state detection"*) on `6.12.0`** (`agent_kunit_test_state_valid`, `agent_kunit_test_apply_basic`, `agent_kunit_test_apply_invalid_to_invalid`). Plus hardened `LC_ALL=C` + `errors="replace"` subprocess decoding for Latin-1 bytes in real Linux kernel headers (`56/56` offline unit tests passing).

---

## Headline Results — DriverKUnit-Bench 2.0 (All 40 Real Linux 6.12 Drivers)

Evaluated across **40 real Linux 6.12 driver files spanning 16+ subsystems** (`lib`, `rtc`, `usb`, `drm`, `clk`, `swnode`, `regmap`, `iio`, `thermal`, `input`, `gpio`, `hwmon`, `power`, `i2c`, `spi`, `pwm`, `hid`, `net/phy`) with DeepSeek (`deepseek-chat` → `deepseek-flash`, `max_turns=14`), strict anti-leakage guardrails blocking all upstream KUnit files, and **strictly unseen Held-Out (`partition="heldout"`) mutants**:

| Metric (All 40 Tasks · 176 Unseen Held-Out Mutants) | Baseline (Single-Shot) | Upstream Linux 6.12 Human Tests *(16 ref tasks)* | **Agent v4 (Two-Stage + Mutation-Guided)** | Agent v4 vs. Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Compile Rate** | 27.5% (11/40) | 87.5% (14/16 ref) | **97.5% (39/40)** | **+70.0%** |
| **KUnit Pass Rate** | 5.0% (2/40) | 87.5% (14/16 ref) | **75.0% (30/40)** | **+70.0% (15×)** |
| **Avg File Line Coverage** | 19.34% | 51.82% *(14 passing)* | **72.04%** | **+52.70%** |
| **Avg Target-Function Line Coverage** | 20.82% | 58.12% *(14 passing)* | **81.88%** | **+61.06%** |
| **Conditional Held-Out Mutation Score (Passing Tasks)** | 60.00% (3/5) | 37.29% (22/59) | **72.09% (93/129)** | **+12.09%** |
| **End-to-End Held-Out Bug-Catch Rate (All 40 Tasks)** | 1.70% (3/176) | 12.50% (22/176) | **52.84% (93/176)** | **31.1×** |

### Breakdown by Difficulty Tier & Challenging Subsets (Bench 2.0)

| Subset | Baseline (Pass / Target Line Cov) | **Agent v4 (Compile / Pass / File Line / Target Line)** | Agent v4 Held-Out Bug-Catch |
| :--- | :---: | :---: | :---: |
| **Easy (8 tasks)** | 25.0% (2/8) · 69.5% | **100% (8/8) · 100% (8/8) · 98.77% · 98.77%** | **82.8% (24/29)** |
| **Medium (14 tasks)** | 0.0% (0/14) · 5.5% | **92.9% (13/14) · 78.6% (11/14) · 79.63% · 84.3%** | **56.9% (33/58)** *(71.7% on passing)* |
| **Hard (18 tasks)** | 0.0% (0/18) · 7.8% | **100% (18/18) · 61.1% (11/18) · 54.25% · 72.5%** | **40.5% (36/89)** *(66.7% on passing)* |
| **`in_file_include` Static Drivers (16 tasks)** | 6.3% (1/16) | **93.8% (15/16) · 81.3% (13/16) · 58.34% · 64.06%** | **72.6% (45/62)** *(on passing)* |
| **OOD Unseen Subsystems (`pwm` + `hid`, 6 tasks)** | 0.0% (0/6) | **100% (6/6) · 83.3% (5/6) · 64.22% · 76.77%** | **57.1% (16/28)** *(86.7% on PWM!)* |
| **Shared Passing Head-to-Head vs. Human (11 tasks)** | — | **Agent v4 66.67% (30/45)** vs. **Human 44.44% (20/45)** | **7 Wins · 4 Ties · 0 Losses** |

> Full 40-task Bench 2.0 analysis, blind held-out operator breakdown, human comparison & real `6.12.y` regression study: [experiments/V1_2_BENCH2_AGENT_V4_REPORT.md](experiments/V1_2_BENCH2_AGENT_V4_REPORT.md)

### Historical Progression on Original 16-Task Benchmark (`v1.0.0`)

| Metric (Original 16 Tasks · 72 All-Partition Mutants) | Baseline (Single-Shot) | Agent v2 (ReAct, 10t) | **Agent v3 (Kernel-Optimized, 12t)** |
| :--- | :---: | :---: | :---: |
| **Compile / KUnit Pass Rate** | 31.25% / 12.50% | 81.25% / 50.00% | **100.00% (16/16) / 93.75% (15/16)** |
| **Avg Line / Branch Coverage** | 29.38% / 27.43% | 63.33% / 56.81% | **87.10% / 81.68%** |
| **End-to-End Bug-Catch Rate (72 Mutants)** | 13.89% (10/72) | 36.11% (26/72) | **73.61% (53/72)** *(79.10% on passing)* |

> Original `v1.0.0` 16-task ablation report: [experiments/PHASE1_FINAL_REPORT.md](experiments/PHASE1_FINAL_REPORT.md)

---

## System Architecture

```mermaid
flowchart LR
    Task["Linux 6.12 Driver Task<br/>(C Source + Headers + Target Funcs)"] --> Prompt["Agent v4 Brain<br/>(Two-Stage ReAct + Field Guide)"]
    Prompt --> Tools["Anti-Leak Kernel ToolBox<br/>read_file / search_code / write_and_run_test / probe_mutants"]
    Tools --> Build["Dual-Mode Incremental Kbuild (~25s)<br/>standalone OR in_file_include (static fns)"]
    Build -->|"GCC / Macro-Note Errors"| Feedback["Structured Diagnostics<br/>+ Failing Code Snippets<br/>+ Uncovered Source Preview"]
    Build -->|"bzImage OK"| QEMU["QEMU x86_64 (~4s)<br/>KUnit KTAP + BusyBox 9p gcov + Optional KASAN"]
    QEMU --> Feedback
    Feedback -->|"Stage 1: Self-Repair & Coverage Boost"| Prompt
    QEMU -->|"Stage 2: Dev-Partition Mutant Probe"| DevMut["Isolated Dev Mutants<br/>(0% overlap with Held-Out)"]
    DevMut -->|"Surviving Dev Mutants -> Harden Assertions"| Prompt
    QEMU -->|"Final Hardened Suite"| Blind["Blind Held-Out Mutation (13 Ops)<br/>+ 11 Real Linux 6.12.y Regressions"]
    Blind --> Report["Final Scorecard<br/>Compile / Pass / Target Cov / Blind Bug-Catch"]
```

---

## Key Engineering Highlights

1. **Fast Incremental KUnit + Real `gcov/lcov` Evaluation Loop (`src/benchmark/evaluate_kunit.py`)**
   * Installs a permanent evaluation slot at `drivers/kunit_agent_slot/agent_test.c` and enables targeted `GCOV_PROFILE_<obj> := y` strictly on the 16 benchmark targets.
   * After a one-time base x86_64 kernel build (cacheable as a ~78 MB `.tar.zst` archive), every candidate evaluation takes only **~25s incremental Kbuild + ~4s QEMU execution**.
   * Boots a ~1 MB BusyBox `initramfs` that mounts `debugfs` and `virtio-9p` to export `.gcda` profiles back to the host, subtracting **boot-only baseline coverage** to eliminate inflated metrics.
2. **Anti-Leakage Kernel ToolBox & Rich Structured Diagnostics (`src/tools/kernel_tools.py`, `src/benchmark/parsers.py`)**
   * Strictly blocks reading or searching upstream KUnit reference tests (`*_test.c`, `*-kunit.c`, `*/tests/*.c`, `lib/kunit/*.c`) and path traversal while allowing the Agent to inspect its own `agent_test.c`.
   * Captures Linux 6.12 multi-line KTAP `Expected ...` diagnostics, kernel Panic `RIP:` / `Call Trace:` frames, and GCC header macro expansion traces (`include/kunit/test.h` → `agent_test.c:LINE`) with ±3-line failing code snippets.
   * Combines write + compile + QEMU run into a single-turn `write_and_run_test` action, boosting average evaluation iterations per task from `1.62` (v2) to `4.81` (v3).
3. **Linux Driver Testing Field Guide & Coverage-Guided Loop (`src/prompts/kunit_driver_guide.md`, `src/agent/loop.py`)**
   * Codifies general kernel testing principles: opaque struct registration APIs (`thermal_zone_device`), registered `clk_hw` lifecycle safety, fake RAM MMIO registers (`(void __iomem *)`), `kunit_device_register` + `devm_*` cleanup, and KUnit assertion macro type safety.
   * Automatically attaches `uncovered_source_preview` chunks and applies a one-time coverage-boost guardrail when passing tests fall below target coverage.
4. **9-Operator Driver Mutation Testing Engine (`src/benchmark/mutation_eval.py`)**
   * Evaluates real bug-catching power across 9 realistic kernel driver bug classes (`IF_BITMASK_NEGATE` 100% killed, `BITWISE_ASSIGN_FLIP` 100%, `ERRNO_TO_ZERO` 90.9%, `EQUALITY_FLIP` 80%, `LOGICAL_FLIP` 80%, `RELATIONAL_BOUNDARY` 50%).
   * All 72 generated mutants across the 16 drivers compiled cleanly (0 uncompilable mutants), with `finally`-enforced byte-for-byte source restoration and `.o` cleanup.
5. **Zero-Dependency Python Stdlib Core & Multi-Backend LLM Support (`src/agent/llm_client.py`)**
   * Supports `deepseek`, `openai_compat` (local vLLM/Ollama open-weight code models), `colab_ai`, and `gemini_api`, with per-task checkpointing/resume (`resume=True`) and transient error isolation.

---

## Repository Structure

```text
linux-driver-agent/
├── .github/workflows/ci.yml               # Multi-version Python CI (3.10 / 3.11 / 3.12)
├── configs/
│   ├── phase1_base.kunitconfig            # v1.0 16-task base Linux 6.12 x86_64 KUnit + gcov config
│   └── v1_1_bench2.kunitconfig            # v1.1 40-task DriverKUnit-Bench 2.0 base config (16+ subsystems)
├── datasets/
│   ├── regressions_6_12/                  # 11 zero-fuzz verified upstream linux-6.12.y Fixes patches
│   └── tasks/
│       ├── phase1_kunit_tasks.jsonl       # Original 16-task v1.0 benchmark (Easy / Medium / Hard)
│       ├── driver_kunit_bench_v2.jsonl    # Expanded 40-task DriverKUnit-Bench 2.0 (16 upstream-ref, 6 OOD)
│       └── real_bug_regressions_6_12.jsonl # Manifest for 11 real historical Linux 6.12.y bug regressions
├── experiments/
│   ├── PHASE1_FINAL_REPORT.md             # Full Phase 1 v1.0 16-task ablation & mutation report
│   ├── V1_2_BENCH2_AGENT_V4_REPORT.md     # Full v1.2 40-task Bench 2.0, Agent v4 vs. Human & real regression report
│   ├── v1_2_bench2_deepseek_agent_v4/report.md         # 40-task Baseline vs. Agent v4 scorecard
│   ├── v1_2_bench2_heldout_mutation/mutation_report.md # 40-task Blind Held-Out mutation scorecard (4 suites)
│   ├── v1_2_human_upstream_ref/human_baseline_report.md # 16-task Linux 6.12 human maintainer KUnit reference
│   ├── step0_kunit_verify_report.txt      # Step 0 official upstream KUnit environment verification
│   ├── step1_evaluator_smoke_report.json  # Step 1 evaluator positive & negative smoke tests
│   ├── step2_easy_colab_ai_v2/report.md   # Step 2 Easy-tier Gemini verification scorecard
│   ├── step3_deepseek_v2_full/report.md   # Step 3 All-16 Baseline vs Agent v2 scorecard
│   ├── step3_deepseek_v3_full/report.md   # Step 3 All-16 Agent v3 final scorecard
│   └── step3_mutation_eval/mutation_report.md  # All-16 Baseline vs v2 vs v3 mutation report
├── notebooks/
│   ├── 01_step1_evaluator_smoke_test.ipynb
│   ├── 02_step2_agent_vs_baseline.ipynb
│   ├── 03_step3_deepseek_full_benchmark.ipynb
│   ├── 04_step3_agent_v3_and_mutation.ipynb    # Reproducible Colab pipeline for v3 + mutation eval
│   ├── 05_v1_1_mini_loop_and_bench2.ipynb      # v1.1 analyzer, in_file_include, and 3-driver mini-loop
│   └── 06_v1_2_bench2_agent_v4_full.ipynb      # v1.2 full 40-task Agent v4 + Human + Held-out + 11 Regressions
├── src/
│   ├── cli.py                             # Unified CLI (`list-tasks`, `analyze`, `prepare`, `evaluate`, `run`, `mutate`, `regress`, `upstream-eval`)
│   ├── agent/
│   │   ├── llm_client.py                  # Multi-backend LLM client (DeepSeek/OpenAI-compat/Colab/Gemini)
│   │   ├── loop.py                        # Two-stage ReAct + mutation-guided loop, lossless trajectories & compaction
│   │   └── protocol.py                    # Hybrid JSON + fenced C parser with `<think>` & truncation guards
│   ├── benchmark/
│   │   ├── evaluate_kunit.py              # Dual-mode (standalone + in_file_include) QEMU + gcov + KASAN evaluator
│   │   ├── mutation_eval.py               # 13-operator mutation engine with Dev vs. Held-Out partition isolation
│   │   ├── parsers.py                     # GCC macro-note / KTAP / Panic / KASAN-UBSAN / function-scoped lcov parsers
│   │   ├── regression_eval.py             # Real upstream linux-6.12.y historical bug regression evaluator
│   │   ├── run_experiment.py              # Checkpoint-resumable benchmark runner & tier report renderer
│   │   ├── tasks.py                       # Benchmark task loader & schema
│   │   └── upstream_eval.py               # Linux 6.12 human maintainer KUnit reference evaluator
│   ├── prompts/
│   │   ├── kunit_driver_guide.md          # General Linux 6.12 driver KUnit & Mock patterns field guide
│   │   └── kunit_prompts.py               # Mode-aware two-stage system/task prompts & target function line index
│   └── tools/
│       ├── driver_analyzer.py             # Static Makefile / Kconfig / C function-span driver analyzer
│       └── kernel_tools.py                # Anti-leak read/search/write_and_run/probe_mutants kernel toolbox
└── tests/                                 # 56 offline unit tests (runs in <0.1s on macOS/Linux)
```

---

## Quick Start

### 1. Local Installation & Offline Unit Tests (macOS / Linux, no kernel required)

```bash
git clone https://github.com/WangWenjie99/linux-driver-agent.git
cd linux-driver-agent

# Run all 56 offline unit tests (no kernel build or API key needed)
python3 -m unittest discover -s tests -v

# Optional: install editable unified CLI
pip install -e .
linux-driver-agent list-tasks --tasks datasets/tasks/driver_kunit_bench_v2.jsonl
linux-driver-agent analyze drivers/hwmon/tmp102.c --kernel-dir /path/to/linux-6.12
```

### 2. Reproducing Full Linux 6.12 Experiments (Linux or Google Colab CPU Runtime)

Use [notebooks/06_v1_2_bench2_agent_v4_full.ipynb](notebooks/06_v1_2_bench2_agent_v4_full.ipynb) on Google Colab, or run directly on any Linux host with `gcc`, `qemu-system-x86_64`, `lcov`, `busybox-static`, and `cpio`:

```bash
# Step 1: One-time Linux 6.12 40-task base kernel + gcov + initramfs setup (~15 min once, ~25s incremental after)
linux-driver-agent prepare \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kunitconfig configs/v1_1_bench2.kunitconfig

# Step 2: Run Agent v4 (--mutation-guided) across DriverKUnit-Bench 2.0 (checkpoint-resumable)
export DEEPSEEK_API_KEY="your-api-key"
linux-driver-agent run \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --output-dir ./experiments/my_v4_run \
    --backend deepseek --model deepseek-chat \
    --mode agent --tier all --max-turns 14 \
    --mutation-guided --max-mutation-probes 2 --mutation-probe-mutants 3

# Step 3: Run Blind Held-Out Mutation Testing (0% line overlap with Dev probes)
linux-driver-agent mutate \
    --tasks datasets/tasks/driver_kunit_bench_v2.jsonl \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_v2 \
    --output-dir ./experiments/my_heldout_mutation \
    --partition heldout --max-mutants 5 \
    --suite agent_v4=./experiments/my_v4_run/agent_tests
```

---

## Roadmap

This repository deepens **Phase 1 (`v1.0 → v1.5`)** into both a conference-grade research benchmark and an engineering-ready driver test generator before extending to **Phase 2**:

* **Phase 1 Core (`v1.0.0` — Released)**: 16-task Linux 6.12 KUnit benchmark, Agent v3 (100% compile / 93.75% pass / 87.10% line coverage), and 9-operator Mutation Testing (73.61% end-to-end bug-catch rate).
* **Phase 1 Deep Upgrade (`v1.1` → `v1.5` — Active)**
  * [x] **`v1.1.0` — Universal Driver Engine & DriverKUnit-Bench 2.0**: Static Makefile/Kconfig/function analyzer, dual-mode `standalone` + `in_file_include` for `static` driver functions, function-scoped coverage, KASAN/UBSAN verification, 40-task benchmark (16+ subsystems, 16 upstream-ref, 6 OOD), and 11 real upstream `linux-6.12.y` `Fixes:` bug regressions (`47/47` unit tests).
  * [x] **`v1.2.0` — Agent v4 (Mutation-Guided Self-Refinement)**: 13 kernel-driver mutation operators, covered-line filtering, strict Dev vs. Held-out mutant isolation, two-stage assertion hardening loop, and full 40-task comparison vs. upstream Linux 6.12 maintainer KUnit tests (7–4–0 head-to-head win record, 66.67% vs. 44.44% blind bug-catch) & 11 real `6.12.y` regressions (`56/56` unit tests).
  * [ ] **`v1.3.0` — Multi-Model & Open-Weight Code LLM Evaluation**: Cross-model scaling study comparing API models (DeepSeek, Gemini) vs. local open-weight models (`Qwen2.5-Coder` 7B/14B/32B, `DeepSeek-Coder-V2-Lite`, `Qwen3-Coder-30B-A3B`) via vLLM.
  * [ ] **`v1.4.0` — Golden Trajectory Curation & LoRA Fine-Tuning**: Rejection sampling over 60–80 strictly disjoint training drivers + Unsloth LoRA fine-tuning (`DriverKUnit-Coder-7B`) evaluated on held-out + OOD subsystems.
  * [ ] **`v1.5.0` — Engineering Productization (`linux-driver-agent generate`)**: Arbitrary unseen driver `.c` onboarding, dynamic incremental sandbox build, automated `scripts/checkpatch.pl --strict` repair loop, and upstream-ready `.patch` + verification report export.
* **Phase 2 (`v2.0.0` — Future)**: Cross-Version Linux Driver Patch Backporting Agent chained directly into Phase 1's automated KUnit regression generator.

---

## Compliance & Security

* All experiments exclusively use public open-source upstream Linux 6.12 source code from [kernel.org](https://www.kernel.org/). No proprietary or non-public code is used or stored.
* LLM API keys are injected solely at runtime via environment variables or Colab Secrets; no secrets or personal credentials are committed to this repository.
* The Python framework is licensed under the [MIT License](LICENSE). Generated Linux kernel KUnit C test files carry `SPDX-License-Identifier: GPL-2.0` per Linux kernel convention.
