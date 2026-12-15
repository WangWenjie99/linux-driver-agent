# Phase 1 — Baseline vs Agent KUnit Benchmark Report

- **Generated at**: `2026-12-15T15:34:53.027906+00:00`
- **Backend / Model**: `deepseek` / `deepseek-flash`
- **Tasks**: `16` (`tier=all (16 tasks)`)
- **Max Agent Turns**: `10`

## Overall Summary

| Metric | Baseline (Single-Shot) | Agent (ReAct Self-Repair) | Delta |
| :--- | :---: | :---: | :---: |
| Compile Rate | 31.25% (5/16) | **81.25%** (13/16) | +50.00% |
| KUnit Pass Rate | 12.5% (2/16) | **50.0%** (8/16) | +37.50% |
| Avg Line Coverage | 29.38% | **63.33%** | +33.95% |
| Avg Branch Coverage | 27.43% | **56.81%** | +29.38% |
| Avg Turns / Eval Calls | 1.0 / 1.0 | 9.12 / 1.62 | — |
| Total Tokens | 155,179 | 1,565,154 | — |
| Total Wall Time | 397.1s | 1084.8s | — |

## By Difficulty Tier

| Tier | Baseline (Single-Shot) | Agent (ReAct Self-Repair) |
| :--- | :---: | :---: |
| `easy` | Comp 80.0% (4/5) · Pass 40.0% (2/5) · Line 79.51% · Branch 74.93% | Comp 100.0% (5/5) · Pass 100.0% (5/5) · Line 90.03% · Branch 91.09% · 7.2t |
| `medium` | Comp 16.67% (1/6) · Pass 0.0% (0/6) · Line 12.09% · Branch 10.72% | Comp 83.33% (5/6) · Pass 33.33% (2/6) · Line 70.24% · Branch 57.13% · 10.0t |
| `hard` | Comp 0.0% (0/5) · Pass 0.0% (0/5) · Line 0.0% · Branch 0.0% | Comp 60.0% (3/5) · Pass 20.0% (1/5) · Line 28.35% · Branch 22.16% · 10.0t |

## Per-Task Breakdown

| Tier | Task ID | Target File | Baseline (Comp / Pass / Line% / Branch%) | Agent (Comp / Pass / Line% / Branch% / Turns) |
| :--- | :--- | :--- | :---: | :---: |
| `easy` | `p1_easy_rational` | `lib/math/rational.c` | OK / FAIL(10/16) / 100.0% / 93.75% | OK / PASS(11/11) / 100.0% / 93.75% / 8t |
| `easy` | `p1_easy_rtc_lib` | `drivers/rtc/lib.c` | OK / PASS(14/14) / 100.0% / 93.33% | OK / PASS(10/10) / 100.0% / 100.0% / 4t |
| `easy` | `p1_easy_linear_ranges` | `lib/linear_ranges.c` | OK / PASS(9/9) / 100.0% / 95.24% | OK / PASS(9/9) / 100.0% / 95.24% / 4t |
| `easy` | `p1_easy_usb_common` | `drivers/usb/common/common.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(12/12) / 51.79% / 72.22% / 10t |
| `easy` | `p1_easy_drm_rect` | `drivers/gpu/drm/drm_rect.c` | OK / FAIL(16/41) / 97.54% / 92.31% | OK / PASS(33/33) / 98.36% / 94.23% / 10t |
| `medium` | `p1_med_clk_gate` | `drivers/clk/clk-gate.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | FAIL / FAIL(0/0) / 0.0% / 0.0% / 10t |
| `medium` | `p1_med_clk_mux` | `drivers/clk/clk-mux.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(9/18) / 77.14% / 50.0% / 10t |
| `medium` | `p1_med_clk_fixed_rate` | `drivers/clk/clk-fixed-rate.c` | OK / FAIL(2/11) / 72.55% / 64.29% | OK / PASS(8/8) / 96.08% / 75.0% / 10t |
| `medium` | `p1_med_clk_fixed_factor` | `drivers/clk/clk-fixed-factor.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(15/17) / 88.64% / 76.92% / 10t |
| `medium` | `p1_med_clk_divider` | `drivers/clk/clk-divider.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(19/22) / 70.7% / 58.23% / 10t |
| `medium` | `p1_med_clk_fd` | `drivers/clk/clk-fractional-divider.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(13/13) / 88.89% / 82.61% / 10t |
| `hard` | `p1_hard_swnode` | `drivers/base/swnode.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(13/14) / 63.28% / 51.33% / 10t |
| `hard` | `p1_hard_regmap_ram` | `drivers/base/regmap/regmap.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | FAIL / FAIL(0/0) / 0.0% / 0.0% / 10t |
| `hard` | `p1_hard_iio_gts` | `drivers/iio/industrialio-gts-helper.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(5/17) / 51.67% / 37.37% / 10t |
| `hard` | `p1_hard_drm_format_helper` | `drivers/gpu/drm/drm_format_helper.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(15/15) / 26.8% / 22.11% / 10t |
| `hard` | `p1_hard_thermal_helpers` | `drivers/thermal/thermal_helpers.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | FAIL / FAIL(0/0) / 0.0% / 0.0% / 10t |
