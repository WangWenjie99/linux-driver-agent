# Phase 1 — Baseline vs Agent KUnit Benchmark Report

- **Generated at**: `2026-12-16T13:36:33.266940+00:00`
- **Backend / Model**: `deepseek` / `deepseek-flash`
- **Tasks**: `40` (`tier=all`)
- **Max Agent Turns**: `14`

## Overall Summary

| Metric | Baseline (Single-Shot) | Agent (ReAct Self-Repair) | Delta |
| :--- | :---: | :---: | :---: |
| Compile Rate | 27.5% (11/40) | **97.5%** (39/40) | +70.00% |
| KUnit Pass Rate | 5.0% (2/40) | **75.0%** (30/40) | +70.00% |
| Avg Line Coverage | 19.34% | **72.04%** | +52.70% |
| Avg Branch Coverage | 15.39% | **59.23%** | +43.84% |
| Avg Turns / Eval Calls | 1.0 / 1.0 | 11.88 / 3.95 | — |
| Total Tokens | 456,063 | 10,087,992 | — |
| Total Wall Time | 1222.2s | 10020.9s | — |

## By Difficulty Tier

| Tier | Baseline (Single-Shot) | Agent (ReAct Self-Repair) |
| :--- | :---: | :---: |
| `easy` | Comp 75.0% (6/8) · Pass 25.0% (2/8) · Line 69.47% · Branch 53.39% | Comp 100.0% (8/8) · Pass 100.0% (8/8) · Line 98.77% · Branch 76.4% · 7.62t |
| `medium` | Comp 7.14% (1/14) · Pass 0.0% (0/14) · Line 5.52% · Branch 5.22% | Comp 92.86% (13/14) · Pass 78.57% (11/14) · Line 79.63% · Branch 69.17% · 12.29t |
| `hard` | Comp 22.22% (4/18) · Pass 0.0% (0/18) · Line 7.8% · Branch 6.4% | Comp 100.0% (18/18) · Pass 61.11% (11/18) · Line 54.25% · Branch 43.88% · 13.44t |

## Per-Task Breakdown

| Tier | Task ID | Target File | Baseline (Comp / Pass / Line% / Branch%) | Agent (Comp / Pass / Line% / Branch% / Turns) |
| :--- | :--- | :--- | :---: | :---: |
| `easy` | `p1_easy_rational` | `lib/math/rational.c` | OK / FAIL(20/23) / 100.0% / 100.0% | OK / PASS(12/12) / 100.0% / 100.0% / 6t |
| `easy` | `p1_easy_rtc_lib` | `drivers/rtc/lib.c` | OK / PASS(8/8) / 100.0% / 93.33% | OK / PASS(20/20) / 100.0% / 100.0% / 5t |
| `easy` | `p1_easy_linear_ranges` | `lib/linear_ranges.c` | OK / FAIL(8/9) / 100.0% / 92.86% | OK / PASS(9/9) / 100.0% / 92.86% / 4t |
| `easy` | `p1_easy_usb_common` | `drivers/usb/common/common.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(18/18) / 94.64% / 100.0% / 13t |
| `easy` | `p1_easy_drm_rect` | `drivers/gpu/drm/drm_rect.c` | OK / FAIL(27/39) / 92.62% / 86.54% | OK / PASS(31/31) / 99.18% / 96.15% / 11t |
| `medium` | `p1_med_clk_gate` | `drivers/clk/clk-gate.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(10/10) / 83.33% / 68.18% / 11t |
| `medium` | `p1_med_clk_mux` | `drivers/clk/clk-mux.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(14/14) / 78.1% / 73.21% / 6t |
| `medium` | `p1_med_clk_fixed_rate` | `drivers/clk/clk-fixed-rate.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(21/21) / 98.04% / 85.71% / 7t |
| `medium` | `p1_med_clk_fixed_factor` | `drivers/clk/clk-fixed-factor.c` | OK / FAIL(14/18) / 77.27% / 73.08% | OK / PASS(22/22) / 95.45% / 84.62% / 14t |
| `medium` | `p1_med_clk_divider` | `drivers/clk/clk-divider.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(27/27) / 67.58% / 67.72% / 12t |
| `medium` | `p1_med_clk_fd` | `drivers/clk/clk-fractional-divider.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(18/18) / 90.6% / 91.3% / 14t |
| `hard` | `p1_hard_swnode` | `drivers/base/swnode.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(28/28) / 78.47% / 63.03% / 14t |
| `hard` | `p1_hard_regmap_ram` | `drivers/base/regmap/regmap.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(11/11) / 19.36% / 16.31% / 14t |
| `hard` | `p1_hard_iio_gts` | `drivers/iio/industrialio-gts-helper.c` | OK / FAIL(9/12) / 69.89% / 56.84% | OK / FAIL(1/11) / 50.56% / 37.89% / 14t |
| `hard` | `p1_hard_drm_format_helper` | `drivers/gpu/drm/drm_format_helper.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(20/20) / 48.34% / 40.53% / 12t |
| `hard` | `p1_hard_thermal_helpers` | `drivers/thermal/thermal_helpers.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(18/19) / 27.45% / 39.47% / 14t |
| `easy` | `v2_easy_bcd` | `lib/bcd.c` | OK / FAIL(6/8) / 100.0% / 0.0% | OK / PASS(8/8) / 100.0% / 0.0% / 4t |
| `easy` | `v2_easy_regcache_flat` | `drivers/base/regmap/regcache-flat.c` | OK / PASS(13/13) / 63.16% / 54.41% | OK / PASS(6/6) / 100.0% / 57.89% / 10t |
| `easy` | `v2_easy_matrix_keymap` | `drivers/input/matrix-keymap.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(18/18) / 96.36% / 64.29% / 8t |
| `medium` | `v2_med_sparse_keymap` | `drivers/input/sparse-keymap.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(15/15) / 98.9% / 60.0% / 10t |
| `medium` | `v2_med_gpio_swnode` | `drivers/gpio/gpiolib-swnode.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(18/18) / 100.0% / 96.15% / 14t |
| `medium` | `v2_med_gpio_regmap` | `drivers/gpio/gpio-regmap.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | FAIL / FAIL(0/0) / 0.0% / 0.0% / 14t |
| `medium` | `v2_med_hwmon_tmp102` | `drivers/hwmon/tmp102.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(8/8) / 43.48% / 26.83% / 14t |
| `medium` | `v2_med_regcache_rbtree` | `drivers/base/regmap/regcache-rbtree.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(18/18) / 95.0% / 78.68% / 14t |
| `medium` | `v2_med_pm_qos` | `drivers/base/power/qos.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(7/11) / 89.05% / 81.25% / 14t |
| `medium` | `v2_med_iio_rescale` | `drivers/iio/afe/iio-rescale.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(34/34) / 75.33% / 61.87% / 14t |
| `medium` | `v2_med_hid_uclogic_rdesc` | `drivers/hid/hid-uclogic-rdesc.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(15/17) / 100.0% / 92.86% / 14t |
| `hard` | `v2_hard_hwmon_lm75` | `drivers/hwmon/lm75.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(23/23) / 69.57% / 54.61% / 14t |
| `hard` | `v2_hard_hwmon_ina2xx` | `drivers/hwmon/ina2xx.c` | OK / FAIL(13/21) / 52.61% / 40.0% | OK / PASS(25/25) / 66.55% / 51.41% / 8t |
| `hard` | `v2_hard_i2c_smbus` | `drivers/i2c/i2c-core-smbus.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(39/45) / 99.15% / 92.0% / 14t |
| `hard` | `v2_hard_spi_mem` | `drivers/spi/spi-mem.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(19/22) / 64.92% / 53.87% / 14t |
| `hard` | `v2_hard_iio_ad7476` | `drivers/iio/adc/ad7476.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(5/12) / 0.0% / 0.0% / 14t |
| `hard` | `v2_hard_pwm_lpss` | `drivers/pwm/pwm-lpss.c` | OK / FAIL(0/17) / 17.86% / 18.42% | OK / PASS(17/17) / 95.24% / 84.21% / 12t |
| `hard` | `v2_hard_pwm_pca9685` | `drivers/pwm/pwm-pca9685.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(19/19) / 77.0% / 67.42% / 14t |
| `hard` | `v2_hard_pwm_core` | `drivers/pwm/core.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(14/14) / 41.53% / 35.65% / 14t |
| `hard` | `v2_hard_hid_uclogic_params` | `drivers/hid/hid-uclogic-params.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(6/6) / 0.0% / 0.0% / 14t |
| `hard` | `v2_hard_hid_uclogic_core` | `drivers/hid/hid-uclogic-core.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(33/33) / 71.53% / 57.23% / 14t |
| `hard` | `v2_hard_input_ff_memless` | `drivers/input/ff-memless.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / PASS(30/30) / 98.18% / 46.39% / 14t |
| `hard` | `v2_hard_net_phy_core` | `drivers/net/phy/phy-core.c` | FAIL / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(14/15) / 68.7% / 49.78% / 14t |
| `hard` | `v2_hard_drm_buddy` | `drivers/gpu/drm/drm_buddy.c` | OK / FAIL(0/0) / 0.0% / 0.0% | OK / FAIL(0/0) / 0.0% / 0.0% / 14t |
