# Phase 1 Step 2 — Baseline vs Agent KUnit Benchmark Report

- **Generated at**: `2026-12-14T16:22:12.976618+00:00`
- **Backend / Model**: `colab_ai` / `colab_ai_default`
- **Tasks**: `5` (`tier=easy (5 tasks)`)
- **Max Agent Turns**: `8`

## Overall Summary

| Metric | Baseline (Single-Shot) | Agent (ReAct Self-Repair) | Delta |
| :--- | :---: | :---: | :---: |
| Compile Rate | 100.0% (5/5) | **100.0%** (5/5) | +0.00% |
| KUnit Pass Rate | 40.0% (2/5) | **80.0%** (4/5) | +40.00% |
| Avg Line Coverage | 98.76% | **98.76%** | +0.00% |
| Avg Branch Coverage | 98.75% | **97.5%** | -1.25% |
| Avg Turns / Eval Calls | 1.0 / 1.0 | 5.6 / 1.2 | — |

## Per-Task Breakdown

| Task ID | Target File | Baseline (Comp / Pass / Line% / Branch%) | Agent (Comp / Pass / Line% / Branch% / Turns) |
| :--- | :--- | :---: | :---: |
| `p1_easy_rational` | `lib/math/rational.c` | OK / FAIL(11/12) / 100.0% / 100.0% | OK / PASS(10/10) / 100.0% / 93.75% / 4t |
| `p1_easy_rtc_lib` | `drivers/rtc/lib.c` | OK / FAIL(4/6) / 100.0% / 100.0% | OK / PASS(6/6) / 100.0% / 100.0% / 5t |
| `p1_easy_linear_ranges` | `lib/linear_ranges.c` | OK / PASS(9/9) / 100.0% / 97.62% | OK / PASS(9/9) / 100.0% / 97.62% / 4t |
| `p1_easy_usb_common` | `drivers/usb/common/common.c` | OK / PASS(9/9) / 94.64% / 100.0% | OK / FAIL(5/6) / 94.64% / 100.0% / 8t |
| `p1_easy_drm_rect` | `drivers/gpu/drm/drm_rect.c` | OK / FAIL(7/8) / 99.18% / 96.15% | OK / PASS(11/11) / 99.18% / 96.15% / 7t |
