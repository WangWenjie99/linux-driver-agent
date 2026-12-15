# Phase 1 — Baseline vs Agent KUnit Benchmark Report

- **Generated at**: `2026-12-15T17:13:28.770983+00:00`
- **Backend / Model**: `deepseek` / `deepseek-flash`
- **Tasks**: `16` (`tier=all`)
- **Max Agent Turns**: `12`

## Overall Summary

| Metric | Baseline (Single-Shot) | Agent (ReAct Self-Repair) | Delta |
| :--- | :---: | :---: | :---: |
| Compile Rate | — | **100.0%** (16/16) | — |
| KUnit Pass Rate | — | **93.75%** (15/16) | — |
| Avg Line Coverage | — | **87.1%** | — |
| Avg Branch Coverage | — | **81.68%** | — |
| Avg Turns / Eval Calls | — | 10.12 / 4.81 | — |
| Total Tokens | — | 3,060,770 | — |

## By Difficulty Tier

| Tier | Baseline (Single-Shot) | Agent (ReAct Self-Repair) |
| :--- | :---: | :---: |
| `easy` | — | Comp 100.0% (5/5) · Pass 100.0% (5/5) · Line 98.93% · Branch 99.05% · 6.4t |
| `medium` | — | Comp 100.0% (6/6) · Pass 100.0% (6/6) · Line 96.7% · Branch 87.77% · 11.67t |
| `hard` | — | Comp 100.0% (5/5) · Pass 80.0% (4/5) · Line 63.74% · Branch 57.0% · 12.0t |

## Per-Task Breakdown

| Tier | Task ID | Target File | Baseline (Comp / Pass / Line% / Branch%) | Agent (Comp / Pass / Line% / Branch% / Turns) |
| :--- | :--- | :--- | :---: | :---: |
| `easy` | `p1_easy_rational` | `lib/math/rational.c` | — | OK / PASS(10/10) / 100.0% / 100.0% / 5t |
| `easy` | `p1_easy_rtc_lib` | `drivers/rtc/lib.c` | — | OK / PASS(14/14) / 100.0% / 100.0% / 4t |
| `easy` | `p1_easy_linear_ranges` | `lib/linear_ranges.c` | — | OK / PASS(9/9) / 100.0% / 95.24% / 6t |
| `easy` | `p1_easy_usb_common` | `drivers/usb/common/common.c` | — | OK / PASS(20/20) / 94.64% / 100.0% / 11t |
| `easy` | `p1_easy_drm_rect` | `drivers/gpu/drm/drm_rect.c` | — | OK / PASS(6/6) / 100.0% / 100.0% / 6t |
| `medium` | `p1_med_clk_gate` | `drivers/clk/clk-gate.c` | — | OK / PASS(15/15) / 98.89% / 88.64% / 12t |
| `medium` | `p1_med_clk_mux` | `drivers/clk/clk-mux.c` | — | OK / PASS(21/21) / 94.29% / 83.93% / 12t |
| `medium` | `p1_med_clk_fixed_rate` | `drivers/clk/clk-fixed-rate.c` | — | OK / PASS(13/13) / 100.0% / 92.86% / 10t |
| `medium` | `p1_med_clk_fixed_factor` | `drivers/clk/clk-fixed-factor.c` | — | OK / PASS(22/22) / 98.86% / 88.46% / 12t |
| `medium` | `p1_med_clk_divider` | `drivers/clk/clk-divider.c` | — | OK / PASS(53/53) / 98.44% / 87.97% / 12t |
| `medium` | `p1_med_clk_fd` | `drivers/clk/clk-fractional-divider.c` | — | OK / PASS(13/13) / 89.74% / 84.78% / 12t |
| `hard` | `p1_hard_swnode` | `drivers/base/swnode.c` | — | OK / PASS(25/25) / 92.66% / 73.94% / 12t |
| `hard` | `p1_hard_regmap_ram` | `drivers/base/regmap/regmap.c` | — | OK / PASS(12/12) / 19.82% / 17.89% / 12t |
| `hard` | `p1_hard_iio_gts` | `drivers/iio/industrialio-gts-helper.c` | — | OK / FAIL(16/18) / 82.53% / 76.32% / 12t |
| `hard` | `p1_hard_drm_format_helper` | `drivers/gpu/drm/drm_format_helper.c` | — | OK / PASS(14/14) / 29.56% / 24.74% / 12t |
| `hard` | `p1_hard_thermal_helpers` | `drivers/thermal/thermal_helpers.c` | — | OK / PASS(17/17) / 94.12% / 92.11% / 12t |
