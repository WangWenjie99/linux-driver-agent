# Phase 1 Step 2 — Baseline vs Agent KUnit Benchmark Report

- **Generated at**: `2026-12-14T15:40:52.022077+00:00`
- **Backend / Model**: `colab_ai` / `colab_ai_default`
- **Tasks**: `5` (`tier=easy (5 tasks)`)
- **Max Agent Turns**: `8`

## Overall Summary

| Metric | Baseline (Single-Shot) | Agent (ReAct Self-Repair) | Delta |
| :--- | :---: | :---: | :---: |
| Compile Rate | 100.0% (5/5) | **40.0%** (2/5) | -60.00% |
| KUnit Pass Rate | 100.0% (5/5) | **40.0%** (2/5) | -60.00% |
| Avg Line Coverage | 90.19% | **40.0%** | -50.19% |
| Avg Branch Coverage | 93.11% | **39.52%** | -53.59% |
| Avg Turns / Eval Calls | 1.0 / 1.0 | 4.0 / 0.6 | — |

## Per-Task Breakdown

| Task ID | Target File | Baseline (Comp / Pass / Line% / Branch%) | Agent (Comp / Pass / Line% / Branch% / Turns) |
| :--- | :--- | :---: | :---: |
| `p1_easy_rational` | `lib/math/rational.c` | OK / PASS(10/10) / 100.0% / 100.0% | OK / PASS(12/12) / 100.0% / 100.0% / 6t |
| `p1_easy_rtc_lib` | `drivers/rtc/lib.c` | OK / PASS(6/6) / 100.0% / 100.0% | FAIL / FAIL(0/0) / 0.0% / 0.0% / 3t |
| `p1_easy_linear_ranges` | `lib/linear_ranges.c` | OK / PASS(9/9) / 100.0% / 95.24% | OK / PASS(9/9) / 100.0% / 97.62% / 4t |
| `p1_easy_usb_common` | `drivers/usb/common/common.c` | OK / PASS(8/8) / 51.79% / 72.22% | FAIL / FAIL(0/0) / 0.0% / 0.0% / 4t |
| `p1_easy_drm_rect` | `drivers/gpu/drm/drm_rect.c` | OK / PASS(7/7) / 99.18% / 98.08% | FAIL / FAIL(0/0) / 0.0% / 0.0% / 3t |
