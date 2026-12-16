# Upstream Linux 6.12 Human Maintainer KUnit Reference Report

- **Evaluated**: `16` upstream-reference tasks (`14/16` compiled & passed in unified harness)
- **Avg File Line Coverage (passing)**: `51.82%`
- **Avg Target-Function Line Coverage (passing)**: `58.12%`

| Tier | Task ID | Upstream Test | Mode | Status | File Line% | Target Line% | Branch% |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `easy` | `p1_easy_rational` | `lib/math/rational-test.c` | `standalone` | PASS(8/8) | 100.0% | 100.0% | 93.75% |
| `easy` | `p1_easy_rtc_lib` | `drivers/rtc/lib_test.c` | `standalone` | PASS(2/2) | 60.38% | 60.38% | 40.0% |
| `easy` | `p1_easy_linear_ranges` | `lib/test_linear_ranges.c` | `standalone` | PASS(4/4) | 65.45% | 61.22% | 54.76% |
| `easy` | `p1_easy_drm_rect` | `drivers/gpu/drm/tests/drm_rect_test.c` | `standalone` | PASS(43/43) | 94.26% | 100.0% | 94.23% |
| `medium` | `p1_med_clk_gate` | `drivers/clk/clk-gate_test.c` | `standalone` | PASS(17/17) | 71.11% | 100.0% | 65.91% |
| `medium` | `p1_med_clk_fixed_rate` | `drivers/clk/clk-fixed-rate_test.c` | `standalone` | PASS(5/7) | 62.75% | 100.0% | 46.43% |
| `medium` | `p1_med_clk_fd` | `drivers/clk/clk-fractional-divider_test.c` | `standalone` | PASS(4/4) | 7.69% | 23.68% | 6.52% |
| `hard` | `p1_hard_regmap_ram` | `drivers/base/regmap/regmap-kunit.c` | `standalone` | PASS(396/396) | 41.45% | 65.28% | 33.18% |
| `hard` | `p1_hard_iio_gts` | `drivers/iio/test/iio-test-gts.c` | `standalone` | PASS(6/6) | 86.25% | 63.33% | 64.74% |
| `hard` | `p1_hard_drm_format_helper` | `drivers/gpu/drm/tests/drm_format_helper_test.c` | `standalone` | COMPILE_FAIL | 0.0% | 0.0% | 0.0% |
| `medium` | `v2_med_pm_qos` | `drivers/base/power/qos-test.c` | `standalone` | PASS(3/3) | 0.0% | 0.0% | 11.36% |
| `medium` | `v2_med_iio_rescale` | `drivers/iio/test/iio-test-rescale.c` | `standalone` | PASS(58/58) | 26.87% | 26.87% | 28.46% |
| `medium` | `v2_med_hid_uclogic_rdesc` | `drivers/hid/hid-uclogic-rdesc-test.c` | `standalone` | PASS(10/10) | 100.0% | 100.0% | 92.86% |
| `hard` | `v2_hard_hid_uclogic_params` | `drivers/hid/hid-uclogic-params-test.c` | `in_file_include` | PASS(6/6) | 5.05% | 8.79% | 3.81% |
| `hard` | `v2_hard_hid_uclogic_core` | `drivers/hid/hid-uclogic-core-test.c` | `in_file_include` | PASS(1/1) | 4.17% | 4.17% | 4.64% |
| `hard` | `v2_hard_drm_buddy` | `drivers/gpu/drm/tests/drm_buddy_test.c` | `standalone` | COMPILE_FAIL | 0.0% | 0.0% | 0.0% |
