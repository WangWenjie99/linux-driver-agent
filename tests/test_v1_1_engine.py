"""Offline unit tests for Milestone v1.1 core engine upgrades:

1. Static Linux driver analyzer (`src/tools/driver_analyzer.py`)
2. Dual-mode `in_file_include` mounting, sanitization & atomic rollback
3. Function-scoped line/branch coverage & KASAN/UBSAN diagnostics
4. Lossless multi-turn trajectory storage, SFT ChatML export, `<think>` stripping & context compaction
5. `linux-driver-agent analyze` CLI command
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import cli
from src.agent.llm_client import MockLLMClient
from src.agent.loop import (
    TaskRunResult,
    TurnRecord,
    compact_old_tool_observations,
    run_agent_on_task,
)
from src.agent.protocol import parse_agent_output, strip_reasoning_tags
from src.benchmark.evaluate_kunit import (
    IDLE_SLOT_TEST_C,
    INLINE_HOOK_MARKER,
    INLINE_TEST_FILENAME,
    SLOT_REL_DIR,
    STUB_AGENT_TEST_C,
    EvalResult,
    build_effective_kunitconfig,
    evaluate_candidate,
    install_agent_slot,
    mount_inline_kunit_test,
    sanitize_inline_test_code,
    unmount_inline_kunit_test,
)
from src.benchmark.parsers import (
    parse_gcc_errors,
    parse_gcov_file,
    parse_ktap_output,
    parse_lcov_info,
)
from src.benchmark.tasks import KUnitTask
from src.prompts.kunit_prompts import build_agent_initial_prompt, build_baseline_prompt
from src.tools.driver_analyzer import (
    analyze_driver_file,
    extract_c_functions,
    parse_kconfig_file,
    resolve_makefile_kconfig,
)
from src.tools.kernel_tools import KernelToolBox, eval_rank_key, format_eval_for_agent


SAMPLE_I2C_DRIVER = """// SPDX-License-Identifier: GPL-2.0
#include <linux/i2c.h>
#include <linux/hwmon.h>
#include <linux/module.h>
#include <linux/regmap.h>

struct tmp_fake_data {
\tstruct regmap *regmap;
\tint scale;
};

/* Comment with fake { braces } and fake_fn(int x) { return 0; } */
static int tmp_fake_reg_to_mC(u16 reg)
{
\tconst char *msg = "brace { inside string }";
\t(void)msg;
\treturn ((s16)reg >> 4) * 625 / 10;
}

static int
tmp_fake_mC_to_reg(long val)
{
\tif (val < -40000 || val > 125000)
\t\treturn -EINVAL;
\treturn (val * 10 / 625) << 4;
}

static int tmp_fake_probe(struct i2c_client *client)
{
\tstruct tmp_fake_data *data;
\tdata = devm_kzalloc(&client->dev, sizeof(*data), GFP_KERNEL);
\tif (!data)
\t\treturn -ENOMEM;
\treturn 0;
}

module_i2c_driver(tmp_fake_driver);
MODULE_AUTHOR("Test");
MODULE_LICENSE("GPL");
"""

SAMPLE_EXPORTED_LIB = """// SPDX-License-Identifier: GPL-2.0
#include <linux/module.h>
#include <linux/rational.h>

static int helper_clamp(int x) { return x < 0 ? 0 : x; }

int public_calc_a(int x)
{
\treturn helper_clamp(x) + 1;
}
EXPORT_SYMBOL_GPL(public_calc_a);

int public_calc_b(int x)
{
\treturn x * 2;
}
EXPORT_SYMBOL_NS_GPL(public_calc_b, MY_TEST_NS);

MODULE_LICENSE("GPL");
"""


class TestDriverAnalyzer(unittest.TestCase):
    def test_extract_c_functions_handles_comments_strings_multiline_and_exports(self):
        fns = extract_c_functions(SAMPLE_I2C_DRIVER)
        names = [f.name for f in fns]
        self.assertEqual(names, ["tmp_fake_reg_to_mC", "tmp_fake_mC_to_reg", "tmp_fake_probe"])
        self.assertTrue(all(f.is_static for f in fns))
        self.assertEqual(fns[0].start_line, 13)
        self.assertEqual(fns[0].end_line, 18)
        self.assertEqual(fns[1].start_line, 20)
        self.assertEqual(fns[1].end_line, 26)

        lib_fns = extract_c_functions(SAMPLE_EXPORTED_LIB)
        by_name = {f.name: f for f in lib_fns}
        self.assertTrue(by_name["helper_clamp"].is_static)
        self.assertEqual(by_name["helper_clamp"].start_line, by_name["helper_clamp"].end_line)
        self.assertTrue(by_name["public_calc_a"].is_exported)
        self.assertEqual(by_name["public_calc_a"].export_macro, "EXPORT_SYMBOL_GPL")
        self.assertTrue(by_name["public_calc_b"].is_exported)
        self.assertEqual(by_name["public_calc_b"].export_ns, "MY_TEST_NS")

    def test_resolve_makefile_direct_continuation_and_composite_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            mk = Path(tmp) / "Makefile"
            mk.write_text(
                "obj-$(CONFIG_SENSORS_TMP_FAKE) += tmp_fake.o\n"
                "obj-$(CONFIG_FOO_COMP) += foo-mod.o\n"
                "foo-mod-y := foo_core.o \\\n"
                "             foo_hw.o\n"
                "foo-mod-$(CONFIG_FOO_EXTRA) += foo_extra.o\n"
                "lib-$(CONFIG_MY_LIB) += mylib.o\n",
                encoding="utf-8",
            )
            cfgs, parent = resolve_makefile_kconfig(mk, "tmp_fake.o")
            self.assertEqual(cfgs, ["CONFIG_SENSORS_TMP_FAKE"])
            self.assertIsNone(parent)

            cfgs2, parent2 = resolve_makefile_kconfig(mk, "foo_hw.o")
            self.assertEqual(cfgs2, ["CONFIG_FOO_COMP"])
            self.assertEqual(parent2, "foo-mod.o")

            cfgs3, parent3 = resolve_makefile_kconfig(mk, "foo_extra.o")
            self.assertIn("CONFIG_FOO_EXTRA", cfgs3)
            self.assertIn("CONFIG_FOO_COMP", cfgs3)
            self.assertEqual(parent3, "foo-mod.o")

            cfgs4, _ = resolve_makefile_kconfig(mk, "mylib.o")
            self.assertEqual(cfgs4, ["CONFIG_MY_LIB"])

    def test_parse_kconfig_and_full_driver_analysis_for_static_and_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            (kdir / "drivers" / "Kconfig").write_text(
                "config HWMON\n"
                '\ttristate "Hardware Monitoring"\n'
                "\tdepends on I2C || SPI\n"
                "\thelp\n"
                "\t  depends on FAKE_HELP_SYM\n"
                "config I2C\n"
                '\ttristate "I2C support"\n',
                encoding="utf-8",
            )
            (kdir / "drivers" / "hwmon" / "Kconfig").write_text(
                "config SENSORS_TMP_FAKE\n"
                '\ttristate "Fake TMP sensor"\n'
                "\tdepends on HWMON && I2C && !BROKEN\n"
                "\tselect REGMAP_I2C\n",
                encoding="utf-8",
            )
            (kdir / "drivers" / "hwmon" / "Makefile").write_text(
                "obj-$(CONFIG_SENSORS_TMP_FAKE) += tmp_fake.o\n",
                encoding="utf-8",
            )
            (kdir / "drivers" / "hwmon" / "tmp_fake.c").write_text(
                SAMPLE_I2C_DRIVER, encoding="utf-8"
            )

            # Verify help block does not pollute depends_on_symbols
            parsed_kc = parse_kconfig_file(kdir / "drivers" / "Kconfig", kdir)
            self.assertNotIn("CONFIG_FAKE_HELP_SYM", parsed_kc["CONFIG_HWMON"].depends_on_symbols)

            ana = analyze_driver_file(kdir, "drivers/hwmon/tmp_fake.c")
            self.assertEqual(ana.subsystem, "drivers/hwmon")
            self.assertEqual(ana.target_obj, "drivers/hwmon/tmp_fake.o")
            self.assertEqual(ana.kconfig_symbols, ["CONFIG_SENSORS_TMP_FAKE"])
            self.assertIn("CONFIG_I2C", ana.kconfig_deps)
            self.assertIn("CONFIG_HWMON", ana.kconfig_deps)
            self.assertIn("CONFIG_SENSORS_TMP_FAKE", ana.kconfig_deps)
            self.assertNotIn("CONFIG_BROKEN", ana.kconfig_deps)
            self.assertEqual(ana.recommended_integration_mode, "in_file_include")
            self.assertIn("i2c", ana.subsystem_hints)
            self.assertIn("regmap", ana.subsystem_hints)
            self.assertIn("devres", ana.subsystem_hints)
            self.assertTrue(ana.has_module_license)

            task = ana.to_kunit_task()
            self.assertEqual(task.integration_mode, "in_file_include")
            self.assertTrue(task.requires_static_access)
            self.assertIn("tmp_fake_reg_to_mC", task.target_functions)
            self.assertIn("CONFIG_SENSORS_TMP_FAKE=y", task.kconfig_deps)

            # Exported library should recommend standalone
            (kdir / "lib").mkdir(parents=True)
            (kdir / "lib" / "Makefile").write_text("lib-$(CONFIG_PUB_LIB) += pub.o\n", encoding="utf-8")
            (kdir / "lib" / "pub.c").write_text(SAMPLE_EXPORTED_LIB, encoding="utf-8")
            ana_lib = analyze_driver_file(kdir, "lib/pub.c")
            self.assertEqual(ana_lib.recommended_integration_mode, "standalone")
            self.assertEqual(ana_lib.module_namespaces, ["MY_TEST_NS"])

            with self.assertRaises(ValueError):
                analyze_driver_file(kdir, "../../etc/passwd")

    def test_explicit_static_target_overrides_standalone_recommendation(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            (kdir / "lib").mkdir(parents=True)
            (kdir / "lib" / "Makefile").write_text("obj-y += pub.o\n", encoding="utf-8")
            (kdir / "lib" / "pub.c").write_text(SAMPLE_EXPORTED_LIB, encoding="utf-8")

            ana_pub = analyze_driver_file(kdir, "lib/pub.c", target_functions=["public_calc_a"])
            self.assertEqual(ana_pub.recommended_integration_mode, "standalone")

            ana_static = analyze_driver_file(kdir, "lib/pub.c", target_functions=["helper_clamp"])
            self.assertEqual(ana_static.recommended_integration_mode, "in_file_include")

    def test_kconfig_cycles_and_multiline_depends_and_missing_makefile(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            (kdir / "drivers" / "pwm").mkdir(parents=True)
            (kdir / "drivers" / "pwm" / "Kconfig").write_text(
                "config PWM_A\n"
                '\ttristate "PWM A"\n'
                "\tdepends on PWM_B && \\\n"
                "\t\tCOMMON_CLK\n"
                "config PWM_B\n"
                '\ttristate "PWM B"\n'
                "\tdepends on PWM_A\n",
                encoding="utf-8",
            )
            (kdir / "drivers" / "pwm" / "Makefile").write_text(
                "obj-$(CONFIG_PWM_A) += pwm-a.o\n", encoding="utf-8"
            )
            (kdir / "drivers" / "pwm" / "pwm-a.c").write_text(
                "#include <linux/pwm.h>\n"
                "#define WRAP(x) \\\n"
                "    do { (x)++; } while (0)\n"
                "static int pwm_a_apply(int v) { WRAP(v); return v; }\n",
                encoding="utf-8",
            )
            ana = analyze_driver_file(kdir, "drivers/pwm/pwm-a.c")
            self.assertIn("CONFIG_PWM_A", ana.kconfig_deps)
            self.assertIn("CONFIG_PWM_B", ana.kconfig_deps)
            self.assertIn("CONFIG_COMMON_CLK", ana.kconfig_deps)
            self.assertEqual([f.name for f in ana.functions], ["pwm_a_apply"])
            self.assertIn("pwm", ana.subsystem_hints)

            # Missing Makefile should degrade gracefully without crashing
            (kdir / "drivers" / "pwm" / "Makefile").unlink()
            ana_nomk = analyze_driver_file(kdir, "drivers/pwm/pwm-a.c")
            self.assertEqual(ana_nomk.kconfig_symbols, [])


class TestInFileIncludeSanitizersAndCoverage(unittest.TestCase):
    def test_sanitize_inline_test_preserves_line_numbers(self):
        test_code = (
            "#include <kunit/test.h>\n"
            "static void t1(struct kunit *test) { KUNIT_EXPECT_EQ(test, 1, 1); }\n"
            'MODULE_AUTHOR("Agent");\n'
            'MODULE_LICENSE("GPL");\n'
        )
        sanitized = sanitize_inline_test_code(test_code, SAMPLE_I2C_DRIVER)
        self.assertEqual(len(sanitized.splitlines()), len(test_code.splitlines()))
        self.assertNotIn('MODULE_LICENSE("GPL")', sanitized)
        self.assertNotIn('MODULE_AUTHOR("Agent")', sanitized)
        self.assertIn("stripped duplicate MODULE_LICENSE", sanitized)

    def test_mount_and_unmount_inline_kunit_restores_exact_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drv = root / "tmp_fake.c"
            drv.write_text(SAMPLE_I2C_DRIVER, encoding="utf-8")
            fake_obj = root / "tmp_fake.o"
            fake_obj.write_bytes(b"ELF-FAKE")
            orig_lines = SAMPLE_I2C_DRIVER.splitlines()

            orig_bytes, inline_path = mount_inline_kunit_test(
                drv, '#include <kunit/test.h>\nMODULE_LICENSE("GPL");\n'
            )
            self.assertTrue(inline_path.exists())
            self.assertEqual(inline_path.name, INLINE_TEST_FILENAME)
            mounted_lines = drv.read_text(encoding="utf-8").splitlines()
            # Original lines 1..N must be 100% untouched (no line shift!)
            self.assertEqual(mounted_lines[: len(orig_lines)], orig_lines)
            self.assertIn(INLINE_HOOK_MARKER, "\n".join(mounted_lines))

            unmount_inline_kunit_test(drv, orig_bytes, inline_path, target_obj_path=fake_obj)
            self.assertEqual(drv.read_bytes(), orig_bytes)
            self.assertFalse(inline_path.exists())
            self.assertFalse(fake_obj.exists())

    def test_build_effective_kunitconfig_merges_kasan_ubsan_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "base.kunitconfig"
            cfg.write_text("CONFIG_KUNIT=y\nCONFIG_KASAN=y\n", encoding="utf-8")
            merged = build_effective_kunitconfig(
                cfg,
                extra_kconfig=["CONFIG_I2C=y", "CONFIG_KUNIT=y"],
                enable_kasan=True,
                enable_ubsan=True,
            )
            self.assertEqual(merged.count("CONFIG_KUNIT="), 1)
            self.assertEqual(merged.count("CONFIG_KASAN="), 1)
            self.assertIn("CONFIG_KASAN_GENERIC=y", merged)
            self.assertIn("CONFIG_UBSAN_BOUNDS=y", merged)
            self.assertIn("CONFIG_I2C=y", merged)

    def test_ktap_kasan_and_ubsan_invalidate_all_passed(self):
        kasan_log = """
[    0.500] KTAP version 1
[    0.501]     # Subtest: fake_suite
[    0.502]     1..1
[    0.503] [  BUG: KASAN: slab-out-of-bounds in tmp_fake_probe+0x12/0x40
[    0.504] Read of size 4 at addr ffff888001234567 by task kunit_try_catch/12
[    0.505]         ok 1 test_oob
"""
        res = parse_ktap_output(kasan_log)
        self.assertTrue(res.has_sanitizer_error)
        self.assertFalse(res.all_passed)
        self.assertTrue(any("KASAN" in line for line in res.sanitizer_lines))

        ubsan_log = """
[    0.500] KTAP version 1
[    0.501]     # Subtest: ubsan_suite
[    0.502]     1..1
[    0.503] UBSAN: shift-out-of-bounds in drivers/hwmon/tmp_fake.c:25:12
[    0.504] shift exponent 40 is too large for 32-bit type 'int'
[    0.505]         ok 1 test_shift
"""
        ures = parse_ktap_output(ubsan_log)
        self.assertTrue(ures.has_sanitizer_error)
        self.assertFalse(ures.kernel_panic)
        self.assertFalse(ures.all_passed)
        self.assertTrue(any("UBSAN:" in line for line in ures.sanitizer_lines))

        # Benign KASAN boot initialization message must NEVER trigger sanitizer_error!
        clean_kasan_boot = """
[    0.050] kasan: KernelAddressSanitizer initialized (generic)
[    0.500] KTAP version 1
[    0.501]     # Subtest: kasan_clean_suite
[    0.502]     1..1
[    0.503]         ok 1 kasan_clean_test
[    0.504]     # Totals: pass:1 fail:0 skip:0 total:1
"""
        cres = parse_ktap_output(clean_kasan_boot)
        self.assertFalse(cres.has_sanitizer_error)
        self.assertFalse(cres.kernel_panic)
        self.assertTrue(cres.all_passed)

    def test_parse_gcc_errors_traces_inline_macro_expansion(self):
        gcc_log = """
/content/work/linux-6.12/include/kunit/test.h:773:37: error: invalid initializer
  773 |         const typeof(left) __left = (left); \\
/content/work/linux-6.12/drivers/hwmon/agent_kunit_inline.c:48:9: note: in expansion of macro 'KUNIT_EXPECT_EQ'
   48 |         KUNIT_EXPECT_EQ(test, buf, "abc");
"""
        errs = parse_gcc_errors(gcc_log)
        self.assertEqual(len(errs), 1)
        self.assertIn("agent_kunit_inline.c:48:9", errs[0])

    def test_function_scoped_coverage_for_lcov_and_gcov(self):
        lcov_sample = """TN:
SF:/content/work/linux-6.12/drivers/base/regmap/regmap.c
DA:10,1
DA:11,1
DA:12,0
DA:13,1
DA:200,0
DA:201,0
DA:202,0
DA:203,0
DA:204,0
DA:205,0
BRDA:11,0,0,1
BRDA:11,0,1,0
BRDA:201,0,0,0
BRDA:201,0,1,0
end_of_record
"""
        spans = {"target_fn": (10, 15)}
        cov = parse_lcov_info(lcov_sample, "drivers/base/regmap/regmap.c", target_function_spans=spans)
        # File-wide is 3/10 = 30.0%, while target_fn is 3/4 = 75.0%
        self.assertEqual(cov.line_coverage_pct, 30.0)
        self.assertEqual(cov.target_lines_total, 4)
        self.assertEqual(cov.target_lines_covered, 3)
        self.assertEqual(cov.target_line_coverage_pct, 75.0)
        self.assertEqual(cov.target_branches_total, 2)
        self.assertEqual(cov.target_branches_covered, 1)
        self.assertEqual(cov.target_branch_coverage_pct, 50.0)
        self.assertEqual(cov.target_uncovered_lines, [12])
        self.assertEqual(cov.function_coverage["target_fn"]["line_coverage_pct"], 75.0)

        gcov_sample = """        -:    0:Source:../drivers/base/regmap/regmap.c
        1:   10:int target_fn(int x)
        1:   11:    if (x > 0) return 1;
branch  0 taken 1
branch  1 taken 0
    #####:   12:    return -1;
    #####:  200:int unrelated_fn(void) { return 0; }
"""
        gcov = parse_gcov_file(gcov_sample, "drivers/base/regmap/regmap.c", target_function_spans=spans)
        self.assertEqual(gcov.target_lines_total, 3)
        self.assertEqual(gcov.target_lines_covered, 2)
        self.assertEqual(gcov.target_uncovered_lines, [12])

    def test_evaluate_candidate_inline_mode_restores_on_compile_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            (kdir / "drivers" / "Kconfig").write_text('menu "Drivers"\nendmenu\n', encoding="utf-8")
            (kdir / "drivers" / "Makefile").write_text("obj-y += hwmon/\n", encoding="utf-8")
            install_agent_slot(kdir)
            bdir.mkdir(parents=True)
            (bdir / "gcov_initramfs.cpio.gz").write_bytes(b"FAKE-INITRAMFS")

            drv = kdir / "drivers" / "hwmon" / "tmp_fake.c"
            drv.write_text(SAMPLE_I2C_DRIVER, encoding="utf-8")
            orig_bytes = drv.read_bytes()

            task = KUnitTask(
                task_id="inline_fail_test",
                tier="hard",
                subsystem="drivers/hwmon",
                target_file="drivers/hwmon/tmp_fake.c",
                target_obj="drivers/hwmon/tmp_fake.o",
                source_lines=39,
                headers=["linux/i2c.h"],
                target_functions=["tmp_fake_reg_to_mC"],
                integration_mode="in_file_include",
            )

            observed_during_build = {}

            def fake_run_cmd(cmd, cwd=None, timeout=None, env=None):
                observed_during_build["slot_content"] = (kdir / SLOT_REL_DIR / "agent_test.c").read_text(encoding="utf-8")
                observed_during_build["inline_exists"] = (drv.parent / INLINE_TEST_FILENAME).exists()
                observed_during_build["hook_present"] = INLINE_HOOK_MARKER in drv.read_text(encoding="utf-8")
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=2,
                    stdout="drivers/hwmon/agent_kunit_inline.c:4:5: error: 'bad_sym' undeclared\n",
                )

            with mock.patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_run_cmd):
                res = evaluate_candidate(
                    task=task,
                    test_code='#include <kunit/test.h>\nMODULE_LICENSE("GPL");\n',
                    kernel_dir=kdir,
                    build_dir=bdir,
                    jobs=2,
                )

            self.assertFalse(res.compiled)
            self.assertEqual(observed_during_build["slot_content"], IDLE_SLOT_TEST_C)
            self.assertTrue(observed_during_build["inline_exists"])
            self.assertTrue(observed_during_build["hook_present"])
            # Everything MUST be atomically restored after compile failure!
            self.assertEqual(drv.read_bytes(), orig_bytes)
            self.assertFalse((drv.parent / INLINE_TEST_FILENAME).exists())
            self.assertEqual((kdir / SLOT_REL_DIR / "agent_test.c").read_text(encoding="utf-8"), STUB_AGENT_TEST_C)

    def test_evaluate_candidate_inline_mode_end_to_end_with_mocked_qemu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            (kdir / "drivers" / "Kconfig").write_text('menu "Drivers"\nendmenu\n', encoding="utf-8")
            (kdir / "drivers" / "Makefile").write_text("obj-y += hwmon/\n", encoding="utf-8")
            install_agent_slot(kdir)
            (bdir / "drivers" / "hwmon").mkdir(parents=True)
            (bdir / "gcov_initramfs.cpio.gz").write_bytes(b"FAKE-INITRAMFS")
            (bdir / ".config").write_text("CONFIG_KASAN=y\n", encoding="utf-8")
            (bdir / "drivers" / "hwmon" / "tmp_fake.o").write_bytes(b"OBJ")

            drv = kdir / "drivers" / "hwmon" / "tmp_fake.c"
            drv.write_text(SAMPLE_I2C_DRIVER, encoding="utf-8")
            orig_bytes = drv.read_bytes()

            task = KUnitTask(
                task_id="inline_ok_test",
                tier="hard",
                subsystem="drivers/hwmon",
                target_file="drivers/hwmon/tmp_fake.c",
                target_obj="drivers/hwmon/tmp_fake.o",
                source_lines=39,
                headers=["linux/i2c.h"],
                target_functions=["tmp_fake_reg_to_mC"],
                integration_mode="in_file_include",
            )

            seen_mem = {}

            def fake_run_cmd(cmd, cwd=None, timeout=None, env=None):
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="BUILD OK\n")

            def fake_qemu(bzimage, initramfs, gcov_export_dir, filter_glob=None, timeout_sec=90, mem_mb=1024):
                seen_mem["mem_mb"] = mem_mb
                ktap = (
                    "KTAP version 1\n1..1\n    # Subtest: tmp_fake_kunit\n    1..1\n"
                    "        ok 1 agent_kunit_reg_conv\n    # Totals: pass:1 fail:0 skip:0 total:1\n"
                    "=== GCOV_EXPORT_DONE count=1 ===\n"
                )
                return ktap, 2.5, True

            with (
                mock.patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_run_cmd),
                mock.patch("src.benchmark.evaluate_kunit.run_qemu_with_gcov", side_effect=fake_qemu),
            ):
                res = evaluate_candidate(
                    task=task,
                    test_code="#include <kunit/test.h>\nkunit_test_suite(s);\n",
                    kernel_dir=kdir,
                    build_dir=bdir,
                    collect_coverage=False,
                )

            self.assertTrue(res.compiled)
            self.assertTrue(res.kunit_passed)
            self.assertEqual(res.tests_passed, 1)
            # Auto-bumped QEMU RAM to 2048MB when CONFIG_KASAN=y is detected!
            self.assertEqual(seen_mem["mem_mb"], 2048)
            self.assertEqual(drv.read_bytes(), orig_bytes)
            self.assertFalse((drv.parent / INLINE_TEST_FILENAME).exists())
            # Inline-compiled .o must be unlinked so clean kernel never retains inline test
            self.assertFalse((bdir / "drivers" / "hwmon" / "tmp_fake.o").exists())


class TestInlineToolsProtocolLosslessAndCompaction(unittest.TestCase):
    def test_toolbox_inline_read_rank_and_format(self):
        task = KUnitTask(
            task_id="test_inline_tmp",
            tier="hard",
            subsystem="drivers/hwmon",
            target_file="drivers/hwmon/tmp_fake.c",
            target_obj="drivers/hwmon/tmp_fake.o",
            source_lines=40,
            headers=["linux/i2c.h"],
            target_functions=["tmp_fake_reg_to_mC"],
            integration_mode="in_file_include",
            module_import_ns=["SOME_NS"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            (kdir / "drivers" / "hwmon" / "tmp_fake.c").write_text(SAMPLE_I2C_DRIVER, encoding="utf-8")

            tb = KernelToolBox(
                task=task,
                kernel_dir=kdir,
                build_dir=root / "build",
                candidate_test_path=root / "cand.c",
            )
            save_msg = tb.write_test_file("#include <kunit/test.h>\nkunit_test_suite(s);\n")
            # No MODULE_IMPORT_NS warning in in_file_include mode
            self.assertNotIn("MODULE_IMPORT_NS", save_msg)

            read_back = tb.read_file("drivers/hwmon/agent_kunit_inline.c", 1, 10)
            self.assertIn("kunit_test_suite", read_back)

            prompt = build_agent_initial_prompt(task, kdir, max_turns=10)
            self.assertIn("in_file_include", prompt)
            self.assertIn("agent_kunit_", prompt)
            bprompt = build_baseline_prompt(task, kdir)
            self.assertIn("in_file_include", bprompt)

        clean_ev = EvalResult(
            task_id="x",
            target_file="drivers/hwmon/tmp_fake.c",
            compiled=True,
            kunit_passed=True,
            tests_run=2,
            tests_passed=2,
            line_coverage_pct=20.0,
            target_lines_total=10,
            target_lines_covered=9,
            target_line_coverage_pct=90.0,
            target_branches_total=4,
            target_branches_covered=3,
            target_branch_coverage_pct=75.0,
            target_uncovered_lines=[23],
            function_coverage={"tmp_fake_reg_to_mC": {"lines_covered": 9, "lines_total": 10, "line_coverage_pct": 90.0}},
        )
        bad_san_ev = EvalResult(
            task_id="x",
            target_file="drivers/hwmon/tmp_fake.c",
            compiled=True,
            kunit_passed=False,
            sanitizer_error=True,
            sanitizer_lines=["BUG: KASAN: slab-out-of-bounds"],
            line_coverage_pct=100.0,
        )
        self.assertGreater(eval_rank_key(clean_ev), eval_rank_key(bad_san_ev))

        formatted = json.loads(format_eval_for_agent(clean_ev))
        self.assertEqual(formatted["target_line_coverage_pct"], 90.0)
        self.assertIn("function_coverage", formatted)
        formatted_bad = json.loads(format_eval_for_agent(bad_san_ev))
        self.assertTrue(formatted_bad["sanitizer_error"])
        self.assertIn("sanitizer_lines", formatted_bad)

    def test_strip_reasoning_tags_ignores_decoy_json_inside_think(self):
        qwen3_out = (
            "<think>\n"
            'Maybe I should call {"action": "finish", "args": {"summary": "wrong"}} first?\n'
            "No, let's actually read the header first!\n"
            "</think>\n"
            '```json\n{"thought": "Read header", "action": "read_file", "args": {"path": "include/linux/i2c.h"}}\n```'
        )
        clean, think = strip_reasoning_tags(qwen3_out)
        self.assertIn("wrong", think)
        self.assertNotIn("<think>", clean)
        parsed = parse_agent_output(qwen3_out)
        self.assertIsNone(parsed.parse_error)
        self.assertEqual(parsed.action, "read_file")
        self.assertEqual(parsed.args["path"], "include/linux/i2c.h")

    def test_multiple_and_trailing_unclosed_think_blocks(self):
        text = (
            "<think>step 1</think>\n"
            '```json\n{"thought": "ok", "action": "finish", "args": {"summary": "done"}}\n```\n'
            "<think>stray trailing thought"
        )
        clean, think = strip_reasoning_tags(text)
        self.assertIn("step 1", think)
        self.assertIn("stray trailing thought", think)
        self.assertNotIn("<think>", clean)
        parsed = parse_agent_output(text)
        self.assertEqual(parsed.action, "finish")

    def test_to_chat_messages_excludes_parse_errors_and_keeps_self_repair(self):
        ev = EvalResult(task_id="t", target_file="drivers/x.c", compiled=True, kunit_passed=True)
        tr = TaskRunResult(
            mode="agent",
            task_id="t",
            tier="easy",
            target_file="drivers/x.c",
            backend="mock",
            model="m",
            turns_used=3,
            eval_calls=2,
            wall_seconds=1.0,
            total_tokens=100,
            eval_result=ev,
            system_prompt="SYS",
            initial_user_prompt="INIT",
            trajectory=[
                TurnRecord(turn=1, thought="", action="parse_error", args_summary={}, observation="FORMAT ERROR", parse_error="bad json", raw_output="garbage"),
                TurnRecord(turn=2, thought="fix", action="write_and_run_test", args_summary={}, observation='{"compiled": true, "kunit_passed": true}', raw_output="GOOD_CODE_TURN"),
                TurnRecord(turn=3, thought="done", action="finish", args_summary={}, observation="Finished.", raw_output="FINISH_TURN"),
            ],
        )
        msgs = tr.to_chat_messages(include_parse_errors=False)
        roles = [m["role"] for m in msgs]
        self.assertEqual(roles, ["system", "user", "assistant", "user", "assistant"])
        self.assertEqual(msgs[2]["content"], "GOOD_CODE_TURN")
        self.assertEqual(msgs[4]["content"], "FINISH_TURN")
        msgs_all = tr.to_chat_messages(include_parse_errors=True)
        self.assertEqual(len(msgs_all), 7)

    def test_lossless_trajectory_roundtrip_and_no_false_coverage_nudge(self):
        task = KUnitTask(
            task_id="large_target_fn",
            tier="hard",
            subsystem="drivers/base/regmap",
            target_file="drivers/base/regmap/regmap.c",
            target_obj="drivers/base/regmap/regmap.o",
            source_lines=3000,
            headers=["linux/regmap.h"],
            target_functions=["regmap_read"],
        )
        long_comment = "/* " + ("A" * 700) + " */\n"
        c_code = (
            "#include <kunit/test.h>\n"
            + long_comment
            + "static void t1(struct kunit *test) { KUNIT_EXPECT_TRUE(test, true); }\n"
            + "static struct kunit_case cases[] = { KUNIT_CASE(t1), {} };\n"
            + 'static struct kunit_suite suite = { .name = "s", .test_cases = cases };\n'
            + "kunit_test_suite(suite);\nMODULE_LICENSE(\"GPL\");\n"
        )
        responses = [
            f'<think>Plan test</think>\n```json\n{{"thought": "Run test", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{c_code}\n```',
            '```json\n{"thought": "Done", "action": "finish", "args": {"summary": "Target function covered 92%"}}\n```',
        ]

        # File-wide coverage is only 22%, but target-function coverage is 92% -> MUST NOT nudge!
        def mock_eval(t, code: str) -> EvalResult:
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                line_coverage_pct=22.0,
                lines_covered=22,
                lines_total=100,
                uncovered_lines=list(range(30, 100)),
                target_line_coverage_pct=92.0,
                target_lines_covered=23,
                target_lines_total=25,
                target_uncovered_lines=[14, 18],
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            (kdir / "drivers" / "base" / "regmap").mkdir(parents=True)
            (kdir / "drivers" / "base" / "regmap" / "regmap.c").write_text("int regmap_read(void) { return 0; }\n")

            res = run_agent_on_task(
                task=task,
                llm=MockLLMClient(responses),
                kernel_dir=kdir,
                build_dir=root / "build",
                output_test_path=root / "out.c",
                max_turns=8,
                evaluator_fn=mock_eval,
                verbose=False,
                coverage_target_pct=75.0,
            )
            # Must accept finish immediately (no false low-coverage nudge!)
            self.assertEqual(res.turns_used, 2)
            self.assertEqual(res.trajectory[1].action, "finish")
            # Lossless raw_output must exceed 500-char preview limit
            self.assertGreater(len(res.trajectory[0].raw_output), 700)
            self.assertEqual(res.trajectory[0].reasoning_text, "Plan test")

            # JSON roundtrip + SFT ChatML export
            reloaded = TaskRunResult.from_dict(res.to_dict())
            self.assertEqual(reloaded.trajectory[0].raw_output, res.trajectory[0].raw_output)
            chat = reloaded.to_chat_messages()
            self.assertEqual(chat[0]["role"], "system")
            self.assertEqual(chat[1]["role"], "user")
            self.assertEqual(chat[2]["role"], "assistant")
            self.assertIn("AAAA", chat[2]["content"])

    def test_context_compaction_folds_old_bulky_reads_only(self):
        big_header_read = "Tool result (read_file):\n=== include/linux/input.h (lines 1-300 of 900) ===\n" + "\n".join(
            f"{i:4d}: int header_field_{i} = {i};" for i in range(1, 300)
        )
        big_target_read = "Tool result (read_file):\n=== drivers/input/ff-memless.c (lines 448-553 of 553) ===\n" + "\n".join(
            f"{i:4d}: int target_line_{i} = {i};" for i in range(1, 300)
        )
        msgs = [
            {"role": "user", "content": "INITIAL TASK PROMPT " + ("Z" * 3000)},
            {"role": "assistant", "content": "turn1"},
            {"role": "user", "content": big_header_read},
            {"role": "assistant", "content": "turn2"},
            {"role": "user", "content": big_target_read},  # exempt target_file -> never compacted!
            {"role": "assistant", "content": "turn3"},
            {"role": "user", "content": "Tool result (write_and_run_test):\n" + ("E" * 7000)},
            {"role": "assistant", "content": "turn4"},
            {"role": "user", "content": big_header_read},  # recent -> must stay untouched
        ]
        n = compact_old_tool_observations(
            msgs,
            keep_recent_messages=2,
            min_chars=6000,
            exempt_path="drivers/input/ff-memless.c",
        )
        self.assertEqual(n, 1)
        # Initial prompt untouched
        self.assertIn("ZZZZ", msgs[0]["content"])
        # Old bulky header read compacted
        self.assertIn("[compacted earlier tool output", msgs[2]["content"])
        self.assertLess(len(msgs[2]["content"]), 800)
        # Target driver file read MUST NOT be compacted
        self.assertNotIn("[compacted earlier tool output", msgs[4]["content"])
        # write_and_run_test untouched
        self.assertIn("EEEE", msgs[6]["content"])
        # Recent read_file untouched
        self.assertNotIn("[compacted earlier tool output", msgs[8]["content"])


class TestAnalyzeCLI(unittest.TestCase):
    def test_cli_analyze_text_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            (kdir / "drivers" / "hwmon" / "Makefile").write_text(
                "obj-$(CONFIG_SENSORS_TMP_FAKE) += tmp_fake.o\n", encoding="utf-8"
            )
            (kdir / "drivers" / "hwmon" / "tmp_fake.c").write_text(
                SAMPLE_I2C_DRIVER, encoding="utf-8"
            )
            with contextlib.redirect_stdout(io.StringIO()) as buf_txt:
                self.assertEqual(
                    cli.main(["analyze", "drivers/hwmon/tmp_fake.c", "--kernel-dir", str(kdir)]),
                    0,
                )
            self.assertIn("in_file_include", buf_txt.getvalue())

            with contextlib.redirect_stdout(io.StringIO()) as buf_json:
                self.assertEqual(
                    cli.main(["analyze", "drivers/hwmon/tmp_fake.c", "--kernel-dir", str(kdir), "--json"]),
                    0,
                )
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["recommended_integration_mode"], "in_file_include")


class TestBench2AndRealBugRegressions(unittest.TestCase):
    def test_bench2_40_tasks_integrity_tiers_modes_and_ood_split(self):
        from src.benchmark.regression_eval import DEFAULT_BENCH2_PATH, DEFAULT_REGRESSIONS_PATH, load_regression_cases
        from src.benchmark.tasks import DEFAULT_TASKS_PATH, load_tasks

        v1 = load_tasks(DEFAULT_TASKS_PATH)
        v2 = load_tasks(DEFAULT_BENCH2_PATH)
        self.assertEqual(len(v2), 40)
        v2_ids = [t.task_id for t in v2]
        self.assertEqual(len(v2_ids), len(set(v2_ids)))
        # All 16 v1.0 task IDs must be preserved for exact continuity
        for t in v1:
            self.assertIn(t.task_id, v2_ids)

        tiers = {"easy": 0, "medium": 0, "hard": 0}
        modes = {"standalone": 0, "in_file_include": 0}
        ood_subsystems = set()
        upstream_cnt = 0
        for t in v2:
            tiers[t.tier] += 1
            modes[t.integration_mode] += 1
            self.assertNotIn(".c", t.subsystem)
            if t.split == "ood_test":
                ood_subsystems.add(t.subsystem)
            if t.has_upstream_kunit:
                upstream_cnt += 1

        self.assertEqual(tiers, {"easy": 8, "medium": 14, "hard": 18})
        self.assertGreaterEqual(modes["in_file_include"], 15)
        self.assertGreaterEqual(upstream_cnt, 14)
        self.assertEqual(ood_subsystems, {"drivers/pwm", "drivers/hid"})

        regs = load_regression_cases(DEFAULT_REGRESSIONS_PATH)
        self.assertGreaterEqual(len(regs), 10)
        for r in regs:
            self.assertIn(r.task_id, v2_ids)
            patch_path = Path(__file__).resolve().parents[1] / r.patch_file
            self.assertTrue(patch_path.exists(), f"Missing regression patch: {patch_path}")
            self.assertIn("diff --git", patch_path.read_text(encoding="utf-8", errors="ignore"))

    def test_regression_evaluator_catches_real_bug_and_restores_bytes(self):
        from src.benchmark.regression_eval import RegressionCase, evaluate_real_bug_regression

        buggy_src = "int foo(int x)\n{\n\tif (x > 10)\n\t\treturn 0;\n\treturn x;\n}\n"
        patch_txt = (
            "diff --git a/drivers/foo.c b/drivers/foo.c\n"
            "--- a/drivers/foo.c\n"
            "+++ b/drivers/foo.c\n"
            "@@ -1,6 +1,6 @@\n"
            " int foo(int x)\n"
            " {\n"
            " \tif (x > 10)\n"
            "-\t\treturn 0;\n"
            "+\t\treturn -EINVAL;\n"
            " \treturn x;\n"
            " }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers").mkdir(parents=True)
            bdir.mkdir(parents=True)
            drv = kdir / "drivers" / "foo.c"
            drv.write_text(buggy_src, encoding="utf-8")
            patch_path = root / "fix.patch"
            patch_path.write_text(patch_txt, encoding="utf-8")

            task = KUnitTask(
                task_id="foo_task",
                tier="easy",
                subsystem="drivers",
                target_file="drivers/foo.c",
                target_obj="drivers/foo.o",
                source_lines=6,
                headers=[],
                target_functions=["foo"],
            )
            case = RegressionCase(
                regression_id="reg_foo",
                task_id="foo_task",
                tier="easy",
                subsystem="drivers",
                target_file="drivers/foo.c",
                integration_mode="standalone",
                commit_sha="deadbeef1234",
                full_commit_sha="deadbeef1234",
                subject="drivers/foo: return -EINVAL on invalid x",
                fixes_tag="Fixes: 1234567890ab",
                patch_file=str(patch_path),
            )

            def fake_eval(t, code, target_path: Path) -> EvalResult:
                cur = target_path.read_text(encoding="utf-8")
                if "-EINVAL" in cur:
                    return EvalResult(task_id=t.task_id, target_file=t.target_file, compiled=True, kunit_passed=True, tests_run=2, tests_passed=2)
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=True,
                    kunit_passed=False,
                    tests_run=2,
                    tests_passed=1,
                    tests_failed=1,
                    failed_cases=["test_invalid_x"],
                )

            res = evaluate_real_bug_regression(
                case=case,
                task=task,
                test_code="/* test */",
                kernel_dir=kdir,
                build_dir=bdir,
                evaluator_fn=fake_eval,
            )
            self.assertTrue(res["patch_applied"])
            self.assertTrue(res["fixed_passed"])
            self.assertTrue(res["buggy_caught"])
            self.assertEqual(res["status"], "caught")
            # Original buggy 6.12.0 source MUST be restored byte-for-byte!
            self.assertEqual(drv.read_text(encoding="utf-8"), buggy_src)


if __name__ == "__main__":
    unittest.main()
