# Linux 6.12 Driver KUnit Testing Field Guide

Follow these kernel-specific engineering rules to avoid common compilation errors, linker failures, and kernel panics when writing KUnit tests for Linux 6.12 drivers:

## 1. Headers, Opaque Structs, and Exported Symbols
- **Never `sizeof()` or dereference opaque structs**: Many kernel subsystems (such as `thermal`, `clk`, `regulator`, `iio`) only forward-declare internal structs (e.g., `struct thermal_zone_device`) in `include/linux/*.h` while hiding their full definition in private driver headers. Never `kunit_kzalloc(test, sizeof(*opaque))` or write `opaque->field` directly; always create them through the subsystem's public registration APIs and destroy them with the matching unregister/exit API.
- **Only call verified public/exported symbols**: Never guess internal helper names (such as `devres_release_all`, `regmap_writeable`, `regmap_readable`, or `clk_hw_recalc_rate`). Verify the exact function signature and header with `read_file` or `search_code` before calling it.
- **Subsystem internal headers**: Only include a driver-local header (e.g., `../base/regmap/internal.h` when testing `regmap_init_ram`) if the target API is explicitly declared there and NOT in `include/linux/`. Still only call functions that are non-static and exported/linked into the built-in kernel.
- **Module boilerplate**: Always include `<kunit/test.h>`, register with `kunit_test_suite(<suite>);`, add any required `MODULE_IMPORT_NS(<NS>);`, and end with `MODULE_LICENSE("GPL");`.
- **KUnit assertion type safety**: NEVER pass C arrays, string literals, or structs to `KUNIT_EXPECT_EQ` (it expands `const typeof(left) __left = (left);` and fails with `invalid initializer` in `include/kunit/test.h`). Use `KUNIT_EXPECT_STREQ`, `KUNIT_EXPECT_MEMEQ`, or `KUNIT_EXPECT_PTR_EQ` instead.
- **Keep test files concise & fix failures before expanding**: Keep your C test file crisp and focused (~150–450 lines). Fix ALL compile errors and failing assertions until `kunit_passed: true` FIRST before adding new coverage tests.

## 2. Fake Hardware & Lifecycle Management (Zero Leaks, Zero Panics)
- **Fake MMIO registers (`void __iomem *`)**: Allocate a 32-bit word in RAM with `u32 *reg = kunit_kzalloc(test, sizeof(*reg), GFP_KERNEL);` (initialized to known value) and pass `(void __iomem *)reg` to drivers like `clk-gate`, `clk-mux`, `clk-divider`, or `clk-fractional-divider`. Always initialize a `spinlock_t lock; spin_lock_init(&lock);` if passing a lock pointer.
- **Managed devices (`devm_*`)**: Include `<kunit/device.h>` and allocate a fake device via `struct device *dev = kunit_device_register(test, "test_dev");` (check `KUNIT_ASSERT_NOT_ERR_OR_NULL(test, dev)`). KUnit automatically releases all `devm_*` resources when the test exits — do NOT call internal `devres_release_all()`.
- **Cleanup of non-devm registrations**: Always unregister any clocks, software nodes, regmaps, or thermal zones you register (or attach `kunit_add_action_or_reset()`), in reverse dependency order (children before parents).

## 3. Subsystem-Specific Pitfalls
- **Common Clock Framework (`drivers/clk`)**:
  - `hw->core` is **NULL** until a clock is registered with the CCF (`clk_hw_register*()`). Calling helpers like `clk_hw_get_num_parents(hw)`, `clk_hw_get_name(hw)`, `clk_hw_get_flags(hw)`, or `clk_hw_get_rate(hw)` on an **unregistered** stack `struct clk_hw` causes a **kernel NULL pointer dereference (Oops/Panic)**! Always register the clock (and any needed fixed-rate parent clock) via `clk_hw_register_*()` before calling CCF query/ops APIs.
  - `hw->init` is `const struct clk_init_data *`; initialize a `struct clk_init_data init = { ... };` variable and assign `hw->init = &init;` rather than mutating `hw->init->name`.
  - To inspect clock rates/parents after registration, use `clk_hw_get_rate(hw)`, `clk_hw_get_parent(hw)`, `clk_hw_round_rate(hw, rate)`, or `clk_hw_get_clk(hw, ...)` + `clk_put()`.
- **Software Nodes (`drivers/base/swnode.c`)**:
  - Match exact macro arity in `<linux/property.h>` (`PROPERTY_ENTRY_U32`, `PROPERTY_ENTRY_STRING`, `PROPERTY_ENTRY_STRING_ARRAY_LEN`, `PROPERTY_ENTRY_REF`).
  - Verify parent/child registration order (`software_node_register` parent first; `software_node_unregister` child first).
- **Regmap RAM (`drivers/base/regmap`)**:
  - Include `<linux/regmap.h>` and `"../base/regmap/internal.h"` for `struct regmap_ram_data` and `regmap_init_ram()`.
  - Allocate `ram->vals = kunit_kcalloc(...)`, `ram->read`, `ram->written` arrays sized to `max_register + 1` (or `num_regs`) matching `regmap_ram_data` fields in `drivers/base/regmap/regmap-ram.c`, and call `regmap_exit(map)` when done.
- **IIO GTS Helper (`drivers/iio/industrialio-gts-helper.c`)**:
  - Include `MODULE_IMPORT_NS(IIO_GTS_HELPER);`, `<linux/iio/iio-gts-helper.h>`, and `<kunit/device.h>`.
  - Read `devm_iio_init_iio_gts()` carefully before constructing gain/itime tables: `max_scale_int`/`max_scale_nano` must match valid non-zero gain/time entries and `itime_table` entries must have valid positive `time_us` and `mul` values, otherwise init returns `-EINVAL` and subsequent calls on an uninitialized `struct iio_gts` will crash.
- **DRM Format Helpers (`drivers/gpu/drm/drm_format_helper.c`)**:
  - Set `fb.format = drm_format_info(DRM_FORMAT_XRGB8888);` (never leave `fb.format` NULL) and set `fb.pitches[0]` accurately in bytes.
  - Wrap buffers with `struct iosys_map map = IOSYS_MAP_INIT_VADDR(buf);` (note: APIs take `struct iosys_map *dst` array pointer and `const struct iosys_map *src` array pointer).
  - Always call `drm_format_conv_state_init(&state)` before conversion and `drm_format_conv_state_release(&state)` afterward.
- **Thermal Helpers (`drivers/thermal/thermal_helpers.c`)**:
  - `struct thermal_zone_device` is opaque in `<linux/thermal.h>`. Create a real virtual zone using `thermal_zone_device_register_with_trips("kunit_tz", trips, num_trips, devdata, &ops, &tzp, 0, 0)` where `ops.get_temp` is your fake callback, test `thermal_zone_get_slope(tz)`, `thermal_zone_get_offset(tz)`, `thermal_zone_get_temp(tz, &temp)` (plus NULL / error-returning `get_temp` cases), and ALWAYS call `thermal_zone_device_unregister(tz)`.

## 4. High-Value Test Design (Coverage + Bug Catching)
- Get a compiling, 100%-passing suite quickly with `write_and_run_test`, then iterate on uncovered lines/branches shown in `uncovered_source_preview`.
- Assert **exact return values, error codes (`-EINVAL`, `-ERANGE`, `-ENOENT`), modified register bits, and output struct fields** (`KUNIT_EXPECT_EQ`, `KUNIT_EXPECT_STREQ`, `KUNIT_EXPECT_MEMEQ`) rather than weak non-zero checks — strong assertions catch real off-by-one, condition-inversion, and error-handling driver bugs.
