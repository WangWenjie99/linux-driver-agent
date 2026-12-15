# Phase 1 Step 3 — Driver Mutation Testing Report (Bug-Catching Verification)

- **Generated at**: `2026-12-15T18:17:43.584667+00:00`
- **Tasks evaluated**: `16`
- **Max mutants per task**: `5`

## Overall Bug-Catching Summary

| Suite | Unmutated Pass | Mutants Killed / Valid (Passing Tasks) | Mutation Score (Passing Tasks) | End-to-End Bug Catch Rate (All Tasks) |
| :--- | :---: | :---: | :---: | :---: |
| **baseline** | 2/16 | 10/10 | **100.0%** | **13.89%** (10/72) |
| **agent_v2** | 8/16 | 26/35 | **74.29%** | **36.11%** (26/72) |
| **agent_v3** | 15/16 | 53/67 | **79.1%** | **73.61%** (53/72) |

## Per-Task Mutation Breakdown

| Tier | Task ID | Mutants | baseline | agent_v2 | agent_v3 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `easy` | `p1_easy_rational` | 3 | FAIL(unmutated) | 66.67% (2/3) | 66.67% (2/3) |
| `easy` | `p1_easy_rtc_lib` | 5 | 100.0% (5/5) | 100.0% (5/5) | 100.0% (5/5) |
| `easy` | `p1_easy_linear_ranges` | 5 | 100.0% (5/5) | 100.0% (5/5) | 100.0% (5/5) |
| `easy` | `p1_easy_usb_common` | 5 | FAIL(unmutated) | 60.0% (3/5) | 60.0% (3/5) |
| `easy` | `p1_easy_drm_rect` | 5 | FAIL(unmutated) | 60.0% (3/5) | 60.0% (3/5) |
| `medium` | `p1_med_clk_gate` | 5 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (5/5) |
| `medium` | `p1_med_clk_mux` | 5 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (5/5) |
| `medium` | `p1_med_clk_fixed_rate` | 2 | FAIL(unmutated) | 100.0% (2/2) | 100.0% (2/2) |
| `medium` | `p1_med_clk_fixed_factor` | 2 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (2/2) |
| `medium` | `p1_med_clk_divider` | 5 | FAIL(unmutated) | FAIL(unmutated) | 80.0% (4/5) |
| `medium` | `p1_med_clk_fd` | 5 | FAIL(unmutated) | 40.0% (2/5) | 20.0% (1/5) |
| `hard` | `p1_hard_swnode` | 5 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (5/5) |
| `hard` | `p1_hard_regmap_ram` | 5 | FAIL(unmutated) | FAIL(unmutated) | 60.0% (3/5) |
| `hard` | `p1_hard_iio_gts` | 5 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) |
| `hard` | `p1_hard_drm_format_helper` | 5 | FAIL(unmutated) | 80.0% (4/5) | 100.0% (5/5) |
| `hard` | `p1_hard_thermal_helpers` | 5 | FAIL(unmutated) | FAIL(unmutated) | 60.0% (3/5) |
