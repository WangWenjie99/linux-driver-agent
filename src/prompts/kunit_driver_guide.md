# Linux 6.12 Driver KUnit Testing Field Guide

Follow these kernel-wide engineering patterns to avoid compilation errors, linker failures, kernel panics, and KASAN/UBSAN memory-safety violations when writing KUnit tests for Linux 6.12 drivers.

## 1. Integration Modes, Headers & Type Safety
- **Standalone vs. `in_file_include` mode**:
  - In **`standalone`** mode (`agent_test.c`), include public kernel headers and call only verified exported/non-static symbols. Add `MODULE_IMPORT_NS(<NS>);` when required and `MODULE_LICENSE("GPL");` at the bottom.
  - In **`in_file_include`** mode (`agent_kunit_inline.c` `#include`d at the end of the target driver `.c`), you can directly invoke `static` helper functions and instantiate file-private structs without changing signatures. Prefix all test helper functions/globals with `agent_kunit_` to avoid symbol collisions, and omit duplicate `MODULE_LICENSE(...)` if the target file already defines one.
- **Never `sizeof()` or dereference opaque structs**: Many subsystems (e.g., `struct thermal_zone_device`, `clk_core`, `regulator_dev`) only forward-declare structs in public headers. Create them via public registration APIs and always destroy them with matching unregister/exit APIs.
- **Verify symbols before calling**: Never guess internal helper names. Confirm exact function signatures, macro arity, and struct fields with `read_file` or `search_code` first.
- **KUnit macro type safety**: NEVER pass C arrays, string literals, or structs to `KUNIT_EXPECT_EQ` (its `const typeof(left)` expansion triggers `invalid initializer`). Use `KUNIT_EXPECT_STREQ`, `KUNIT_EXPECT_MEMEQ`, or `KUNIT_EXPECT_PTR_EQ`.
- **Keep test suites focused (~150–450 lines)**: Fix compile errors, panics, and KASAN/UBSAN violations to achieve `kunit_passed: true` BEFORE expanding coverage.

## 2. General Hardware Mock & Resource Lifecycle Patterns
- **Fake MMIO registers (`void __iomem *`)**: Allocate aligned RAM words via `kunit_kzalloc(test, size, GFP_KERNEL)` and cast `(void __iomem *)reg` for register-based drivers (clock, GPIO, PWM, platform controllers). Always initialize `spinlock_t` / `mutex` before passing lock pointers.
- **Fake Register Maps (`regmap_init_ram`)**: For regmap-backed drivers, allocate `struct regmap_ram_data` arrays (`vals`, `read`, `written`) sized to `max_register + 1` (check `drivers/base/regmap/internal.h`), or supply a custom `struct regmap_bus` with in-memory `reg_read`/`reg_write` callbacks; always call `regmap_exit(map)` (or `kunit_add_action_or_reset()`).
- **Managed Devices (`devm_*`)**: Include `<kunit/device.h>` and allocate a virtual device via `struct device *dev = kunit_device_register(test, "kunit_dev");` (assert with `KUNIT_ASSERT_NOT_ERR_OR_NULL(test, dev)`). KUnit automatically releases `devm_*` allocations on teardown — never call internal `devres_release_all()`.
- **Virtual Firmware Properties (`software_node`)**: Build `PROPERTY_ENTRY_U32`/`STRING`/`BOOL` arrays and parent-child `struct software_node` trees via `<linux/property.h>`, and unregister children before parents.
- **Bus & Protocol Mocks (I2C / SPI / HID / Input / Net / DMA)**:
  - For I2C/SPI drivers, mock `struct i2c_adapter` + `i2c_algorithm.master_xfer` (or `regmap` bus callbacks) backed by an in-memory register array, or construct a minimal `struct i2c_client` / `struct spi_device` bound to a KUnit device when testing `static` conversion/parsing helpers in `in_file_include` mode.
  - For HID / Input / DRM / Net parsers, construct well-sized byte buffers on stack or `kunit_kzalloc`, verify header/descriptor lengths explicitly, and populate required format metadata (e.g., `drm_format_info(...)` + `IOSYS_MAP_INIT_VADDR(...)`, `drm_format_conv_state_init`/`release`).
  - For Common Clock Framework (`drivers/clk`), remember `hw->core` is NULL until registered via `clk_hw_register_*()`; register parents before children and unregister in reverse order.
  - For KUnit Static Stubs (`<kunit/static_stub.h>`), use `kunit_activate_static_stub()` only when the target driver explicitly invokes `KUNIT_STATIC_STUB_REDIRECT()`.
- **Memory Safety (KASAN / UBSAN)**: Always allocate exact buffer sizes including NUL terminators and trailing structs, never shift by negative or >= bit-width counts, and clean up every non-`devm` registration in reverse dependency order (`kunit_add_action_or_reset` is ideal).

## 3. High-Value Assertions (Coverage + Fault Detection)
- Inspect `function_coverage` and `uncovered_source_preview` to hit all error paths, flag combinations, and early returns inside the target functions.
- Assert **exact return values, exact negative errnos (`-EINVAL`, `-ERANGE`, `-ENOENT`, `-EIO`), exact register bits, and boundary off-by-one inputs (`min - 1`, `min`, `min + 1`, `max - 1`, `max`, `max + 1`)** — exact boundary assertions catch real driver bugs that loose non-zero checks miss.
