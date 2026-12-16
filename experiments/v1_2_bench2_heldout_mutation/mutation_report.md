# Phase 1 Step 3 — Driver Mutation Testing Report (Bug-Catching Verification)

- **Generated at**: `2026-12-16T17:04:58.430079+00:00`
- **Tasks evaluated**: `40`
- **Max mutants per task**: `5`

## Overall Bug-Catching Summary

| Suite | Unmutated Pass | Mutants Killed / Valid (Passing Tasks) | Mutation Score (Passing Tasks) | End-to-End Bug Catch Rate (All Tasks) |
| :--- | :---: | :---: | :---: | :---: |
| **baseline** | 2/40 | 3/5 | **60.0%** | **1.7%** (3/176) |
| **agent_v3** | 15/40 | 44/63 | **69.84%** | **25.0%** (44/176) |
| **agent_v4** | 30/40 | 93/129 | **72.09%** | **52.84%** (93/176) |
| **human_upstream** | 14/40 | 22/59 | **37.29%** | **12.5%** (22/176) |

## Per-Task Mutation Breakdown

| Tier | Task ID | Mutants | baseline | agent_v3 | agent_v4 | human_upstream |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `easy` | `p1_easy_rational` | 2 | FAIL(unmutated) | 50.0% (1/2) | 100.0% (2/2) | 50.0% (1/2) |
| `easy` | `p1_easy_rtc_lib` | 2 | 50.0% (1/2) | 100.0% (2/2) | 100.0% (2/2) | 0.0% (0/2) |
| `easy` | `p1_easy_linear_ranges` | 5 | FAIL(unmutated) | 80.0% (4/5) | 80.0% (4/5) | 60.0% (3/5) |
| `easy` | `p1_easy_usb_common` | 5 | FAIL(unmutated) | 60.0% (3/5) | 60.0% (3/5) | FAIL(unmutated) |
| `easy` | `p1_easy_drm_rect` | 5 | FAIL(unmutated) | 80.0% (4/5) | 80.0% (4/5) | 80.0% (4/5) |
| `medium` | `p1_med_clk_gate` | 5 | FAIL(unmutated) | 100.0% (5/5) | 100.0% (5/5) | 100.0% (5/5) |
| `medium` | `p1_med_clk_mux` | 5 | FAIL(unmutated) | 100.0% (5/5) | 100.0% (5/5) | FAIL(unmutated) |
| `medium` | `p1_med_clk_fixed_rate` | 2 | FAIL(unmutated) | 0.0% (0/2) | 0.0% (0/2) | 0.0% (0/2) |
| `medium` | `p1_med_clk_fixed_factor` | 2 | FAIL(unmutated) | 0.0% (0/2) | 0.0% (0/2) | FAIL(unmutated) |
| `medium` | `p1_med_clk_divider` | 5 | FAIL(unmutated) | 100.0% (5/5) | 60.0% (3/5) | FAIL(unmutated) |
| `medium` | `p1_med_clk_fd` | 5 | FAIL(unmutated) | 40.0% (2/5) | 80.0% (4/5) | 40.0% (2/5) |
| `hard` | `p1_hard_swnode` | 5 | FAIL(unmutated) | 80.0% (4/5) | 80.0% (4/5) | FAIL(unmutated) |
| `hard` | `p1_hard_regmap_ram` | 5 | FAIL(unmutated) | 60.0% (3/5) | 60.0% (3/5) | 40.0% (2/5) |
| `hard` | `p1_hard_iio_gts` | 5 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | 20.0% (1/5) |
| `hard` | `p1_hard_drm_format_helper` | 5 | FAIL(unmutated) | 60.0% (3/5) | 20.0% (1/5) | FAIL(unmutated) |
| `hard` | `p1_hard_thermal_helpers` | 5 | FAIL(unmutated) | 60.0% (3/5) | FAIL(unmutated) | FAIL(unmutated) |
| `easy` | `v2_easy_bcd` | 2 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (2/2) | FAIL(unmutated) |
| `easy` | `v2_easy_regcache_flat` | 3 | 66.67% (2/3) | FAIL(unmutated) | 66.67% (2/3) | FAIL(unmutated) |
| `easy` | `v2_easy_matrix_keymap` | 5 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (5/5) | FAIL(unmutated) |
| `medium` | `v2_med_sparse_keymap` | 5 | FAIL(unmutated) | FAIL(unmutated) | 80.0% (4/5) | FAIL(unmutated) |
| `medium` | `v2_med_gpio_swnode` | 2 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (2/2) | FAIL(unmutated) |
| `medium` | `v2_med_gpio_regmap` | 3 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) |
| `medium` | `v2_med_hwmon_tmp102` | 5 | FAIL(unmutated) | FAIL(unmutated) | 60.0% (3/5) | FAIL(unmutated) |
| `medium` | `v2_med_regcache_rbtree` | 5 | FAIL(unmutated) | FAIL(unmutated) | 80.0% (4/5) | FAIL(unmutated) |
| `medium` | `v2_med_pm_qos` | 5 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | 0.0% (0/5) |
| `medium` | `v2_med_iio_rescale` | 5 | FAIL(unmutated) | FAIL(unmutated) | 60.0% (3/5) | 40.0% (2/5) |
| `medium` | `v2_med_hid_uclogic_rdesc` | 4 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | 25.0% (1/4) |
| `hard` | `v2_hard_hwmon_lm75` | 5 | FAIL(unmutated) | FAIL(unmutated) | 80.0% (4/5) | FAIL(unmutated) |
| `hard` | `v2_hard_hwmon_ina2xx` | 5 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (5/5) | FAIL(unmutated) |
| `hard` | `v2_hard_i2c_smbus` | 5 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) |
| `hard` | `v2_hard_spi_mem` | 5 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) |
| `hard` | `v2_hard_iio_ad7476` | 5 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) |
| `hard` | `v2_hard_pwm_lpss` | 5 | FAIL(unmutated) | FAIL(unmutated) | 80.0% (4/5) | FAIL(unmutated) |
| `hard` | `v2_hard_pwm_pca9685` | 5 | FAIL(unmutated) | FAIL(unmutated) | 100.0% (5/5) | FAIL(unmutated) |
| `hard` | `v2_hard_pwm_core` | 5 | FAIL(unmutated) | FAIL(unmutated) | 80.0% (4/5) | FAIL(unmutated) |
| `hard` | `v2_hard_hid_uclogic_params` | 5 | FAIL(unmutated) | FAIL(unmutated) | 0.0% (0/4) | 0.0% (0/4) |
| `hard` | `v2_hard_hid_uclogic_core` | 5 | FAIL(unmutated) | FAIL(unmutated) | 60.0% (3/5) | 20.0% (1/5) |
| `hard` | `v2_hard_input_ff_memless` | 5 | FAIL(unmutated) | FAIL(unmutated) | 60.0% (3/5) | FAIL(unmutated) |
| `hard` | `v2_hard_net_phy_core` | 5 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) |
| `hard` | `v2_hard_drm_buddy` | 5 | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) | FAIL(unmutated) |
