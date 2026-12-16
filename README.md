# Linux-Driver-Agent

[![CI](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/WangWenjie99/linux-driver-agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Linux 6.12](https://img.shields.io/badge/Linux-6.12%20KUnit-orange.svg)](https://www.kernel.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v1.0.0%20(Phase%201)-brightgreen.svg)](https://github.com/WangWenjie99/linux-driver-agent/releases)

> **An autonomous AI Agent closed-loop system for real Linux 6.12 kernel drivers** — reading driver C sources and headers, synthesizing KUnit unit tests with fake hardware mocks, running incremental x86_64 kernel builds in QEMU, extracting boot-baseline-adjusted `gcov/lcov` line & branch coverage via virtio-9p, iteratively self-repairing from GCC/KTAP/Panic diagnostics, and verifying real bug-catching power via automated 9-operator driver **Mutation Testing**.

---

## Headline Results (Linux 6.12 · All 16 Driver Benchmark Tasks)

Evaluated across **16 real Linux 6.12 driver files spanning 9 subsystems** (`lib`, `rtc`, `usb`, `drm`, `clk`, `swnode`, `regmap`, `iio`, `thermal`) using DeepSeek (`deepseek-chat` → `deepseek-flash`), with strict anti-leakage guardrails blocking all upstream kernel KUnit test files:

| Metric (All 16 Tasks) | Baseline (Single-Shot) | Agent v2 (ReAct, 10 turns) | **Agent v3 (Kernel-Optimized, 12 turns)** | v3 vs Baseline | v3 vs v2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Compile Rate** | 31.25% (5/16) | 81.25% (13/16) | **100.00% (16/16)** | **+68.75%** | **+18.75%** |
| **KUnit Pass Rate** | 12.50% (2/16) | 50.00% (8/16) | **93.75% (15/16)** | **+81.25%** | **+43.75%** |
| **Avg Line Coverage** | 29.38% | 63.33% | **87.10%** | **+57.72%** | **+23.77%** |
| **Avg Branch Coverage** | 27.43% | 56.81% | **81.68%** | **+54.25%** | **+24.87%** |
| **End-to-End Bug-Catch Rate (72 Mutants)** | 13.89% (10/72) | 36.11% (26/72) | **73.61% (53/72)** | **5.30×** | **2.04×** |
| **Conditional Mutation Score (Passing Tasks)** | 100.0% (2 Easy tasks) | 74.29% (26/35) | **79.10% (53/67)** | — | **+4.81%** |

### Breakdown by Difficulty Tier

| Tier | Driver Scope & Challenges | Baseline (Pass / Line Cov) | Agent v2 (Pass / Line Cov) | **Agent v3 (Compile / Pass / Line Cov / Branch Cov)** |
| :--- | :--- | :---: | :---: | :---: |
| **Easy (5 tasks)** | Pure math & driver utility libraries (`rational`, `rtc/lib`, `linear_ranges`, `usb/common`, `drm_rect`) | 40.0% (2/5) · 79.51% | 100.0% (5/5) · 90.03% | **100% · 100% (5/5) · 98.93% · 99.05%** |
| **Medium (6 tasks)** | Common Clock Framework & fake MMIO register mocks (`clk-gate`, `clk-mux`, `clk-fixed-rate`, `clk-fixed-factor`, `clk-divider`, `clk-fd`) | 0.0% (0/6) · 12.09% | 33.3% (2/6) · 70.24% | **100% · 100% (6/6) · 96.70% · 87.77%** |
| **Hard (5 tasks)** | Complex kernel frameworks & opaque structs (`swnode`, `regmap`, `iio-gts`, `drm_format_helper`, `thermal_helpers`) | 0.0% (0/5) · 0.00% | 20.0% (1/5) · 28.35% | **100% · 80% (4/5) · 63.74% · 57.00%** |

> Full per-task breakdown, 9-operator mutation analysis, and engineering postmortem: [experiments/PHASE1_FINAL_REPORT.md](experiments/PHASE1_FINAL_REPORT.md)

---

## System Architecture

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
│   └── phase1_base.kunitconfig            # Linux 6.12 x86_64 KUnit + gcov + virtio-9p config
├── datasets/
│   └── tasks/phase1_kunit_tasks.jsonl     # 16-task Linux 6.12 driver benchmark (Easy / Medium / Hard)
├── experiments/
│   ├── PHASE1_FINAL_REPORT.md             # Full Phase 1 ablation & mutation testing report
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
│   └── 04_step3_agent_v3_and_mutation.ipynb    # Reproducible Colab pipeline for v3 + mutation eval
├── src/
│   ├── cli.py                             # Unified CLI entrypoint (`linux-driver-agent`)
│   ├── agent/
│   │   ├── llm_client.py                  # Multi-backend LLM client (DeepSeek/OpenAI-compat/Colab/Gemini)
│   │   ├── loop.py                        # Baseline & ReAct self-repair loop + coverage guardrail
│   │   └── protocol.py                    # Hybrid JSON + fenced C parser with truncation/hallucination guards
│   ├── benchmark/
│   │   ├── evaluate_kunit.py              # Incremental Kbuild + QEMU + 9p gcov/lcov evaluator
│   │   ├── mutation_eval.py               # 9-operator Linux driver mutation testing engine
│   │   ├── parsers.py                     # GCC macro-note / multi-line KTAP / Panic / lcov parsers
│   │   ├── run_experiment.py              # Checkpoint-resumable benchmark runner & tier report renderer
│   │   └── tasks.py                       # Benchmark task loader & schema
│   ├── prompts/
│   │   ├── kunit_driver_guide.md          # Linux 6.12 driver KUnit testing field guide
│   │   └── kunit_prompts.py               # System/task prompts & large-file target function index
│   └── tools/
│       └── kernel_tools.py                # Anti-leak read/search/write_and_run kernel toolbox
└── tests/                                 # 25 offline unit tests (runs in <0.1s on macOS/Linux)
```

---

## Quick Start

### 1. Local Installation & Offline Unit Tests (macOS / Linux, no kernel required)

```bash
git clone https://github.com/WangWenjie99/linux-driver-agent.git
cd linux-driver-agent

# Run all 25 offline unit tests (no kernel build or API key needed)
python3 -m unittest discover -s tests -v

# Optional: install editable unified CLI
pip install -e .
linux-driver-agent list-tasks
```

### 2. Reproducing Full Linux 6.12 Experiments (Linux or Google Colab CPU Runtime)

Use [notebooks/04_step3_agent_v3_and_mutation.ipynb](notebooks/04_step3_agent_v3_and_mutation.ipynb) on Google Colab, or run directly on any Linux host with `gcc`, `qemu-system-x86_64`, `lcov`, `busybox-static`, and `cpio`:

```bash
# Step 1: One-time Linux 6.12 base kernel + gcov + initramfs setup (~15 min once, ~25s incremental after)
linux-driver-agent prepare \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_p1

# Step 2: Run Agent v3 across all 16 driver tasks (checkpoint-resumable)
export DEEPSEEK_API_KEY="your-api-key"
linux-driver-agent run \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_p1 \
    --output-dir ./experiments/my_v3_run \
    --backend deepseek --model deepseek-chat \
    --mode agent --tier all --max-turns 12

# Step 3: Run 9-operator Mutation Testing to verify real bug-catching power
linux-driver-agent mutate \
    --kernel-dir /path/to/linux-6.12 \
    --build-dir /path/to/.kunit_p1 \
    --output-dir ./experiments/my_mutation_run \
    --suite agent_v3=./experiments/my_v3_run/agent_tests \
    --max-mutants 5
```

---

## Roadmap

This repository evolves in two integrated phases:

* **Phase 1 (`v1.0.0` — Completed)**: Autonomous Linux 6.12 Driver KUnit Test-Generation & Mutation-Testing Agent
  * [x] Step 0–1: Incremental Linux 6.12 KUnit + QEMU + virtio-9p `gcov/lcov` evaluator and 16-task benchmark
  * [x] Step 2–3: Agent v2 → Agent v3 kernel optimization (100% compile / 93.75% pass / 87.10% line coverage) + 9-operator Mutation Testing (73.61% end-to-end bug-catch rate)
* **Phase 2 (`v2.0.0` — Upcoming on this repo)**: Cross-Version Linux Driver Patch Backporting Agent + Integrated KUnit Regression Verification
  * [ ] Step 4: Reuse the `src/agent/` core loop and add Git history symbol search (`git_log_symbol`, `git_blame`), patch application, and localized driver build (`make M=drivers/xxx`) tools
  * [ ] Step 5: Construct/integrate real upstream Linux LTS driver backport benchmarks
  * [ ] Step 6: **End-to-End Integration** — chain Phase 1's KUnit Agent right after Phase 2's backporting Agent to automatically verify behavioral correctness beyond mere compilation, with optional open-weight code model LoRA fine-tuning

---

## Compliance & Security

* All experiments exclusively use public open-source upstream Linux 6.12 source code from [kernel.org](https://www.kernel.org/). No proprietary or non-public code is used or stored.
* LLM API keys are injected solely at runtime via environment variables or Colab Secrets; no secrets or personal credentials are committed to this repository.
* The Python framework is licensed under the [MIT License](LICENSE). Generated Linux kernel KUnit C test files carry `SPDX-License-Identifier: GPL-2.0` per Linux kernel convention.
