"""Offline unit tests for S4A pre-write kernel workspace rollback, nesting, and conflict safety."""

from __future__ import annotations

import ast
import difflib
import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

from src.benchmark.evaluate_kunit import (
    IDLE_SLOT_TEST_C,
    INLINE_HOOK_MARKER,
    INLINE_TEST_FILENAME,
    SLOT_REL_DIR,
    STUB_AGENT_TEST_C,
    EvalResult,
    _extract_coverage_for_target,
    evaluate_candidate,
    install_agent_slot,
    mount_inline_kunit_test,
)
from src.benchmark.mutation_eval import (
    evaluate_task_mutations,
    probe_dev_mutants,
)
from src.benchmark.regression_eval import RegressionCase, evaluate_real_bug_regression
from src.benchmark.tasks import KUnitTask
from src.kernel.workspace import (
    WORKSPACE_JOURNAL_FILENAME,
    KernelWorkspace,
    WorkspaceCleanupError,
    WorkspaceConflictError,
    WorkspaceContaminatedError,
    WorkspaceDirtyError,
    inspect_workspace_health,
)


SAMPLE_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
#include <linux/err.h>
#include <linux/bits.h>

static void *drv_alloc_check(void *p, int val, u32 *reg)
{
\tif (IS_ERR(p))
\t\treturn ERR_PTR(-EINVAL);
\tif (val >= 100)
\t\treturn ERR_PTR(-ERANGE);
\tif (val < 10)
\t\treturn ERR_PTR(-EDOM);
\t*reg |= BIT(3);
\t*reg |= BIT(31);
\tif (val == 42 && *reg != 0)
\t\treturn p;
\tif (val <= 50)
\t\t*reg &= ~BIT(2);
\treturn p;
}

static int drv_validate_range(int x)
{
\tif (x > 255)
\t\treturn -EINVAL;
\tif (x < 5)
\t\treturn -ERANGE;
\tif (x == 128)
\t\treturn 1;
\treturn 0;
}
"""

PASSING_KTAP = (
    "KTAP version 1\n1..1\n    # Subtest: s4a_suite\n    1..1\n"
    "        ok 1 case_ok\n    # Totals: pass:1 fail:0 skip:0 total:1\n"
    "=== GCOV_EXPORT_DONE count=1 ===\n"
)

FAILING_KTAP = (
    "KTAP version 1\n1..1\n    # Subtest: s4a_suite\n    1..1\n"
    "        not ok 1 case_fail\n    # Totals: pass:0 fail:1 skip:0 total:1\n"
    "=== GCOV_EXPORT_DONE count=1 ===\n"
)


def _make_task(mode: str = "in_file_include") -> KUnitTask:
    return KUnitTask(
        task_id="s4a_test_drv",
        tier="hard",
        subsystem="drivers/hwmon",
        target_file="drivers/hwmon/rich_drv.c",
        target_obj="drivers/hwmon/rich_drv.o",
        source_lines=len(SAMPLE_DRIVER_C.splitlines()),
        headers=["linux/err.h"],
        target_functions=["drv_alloc_check", "drv_validate_range"],
        integration_mode=mode,
    )


class TestS4AKernelWorkspaceRollback(unittest.TestCase):
    """Comprehensive S4A tests: R07, 6-point fault injection, nesting, conflicts, contamination."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir(parents=True)
        (self.kernel_dir / "drivers" / "hwmon").mkdir(parents=True)
        (self.kernel_dir / "drivers" / "Kconfig").write_text('menu "Drivers"\nendmenu\n', encoding="utf-8")
        (self.kernel_dir / "drivers" / "Makefile").write_text("obj-y += hwmon/\n", encoding="utf-8")
        install_agent_slot(self.kernel_dir)
        (self.build_dir / "gcov_initramfs.cpio.gz").write_bytes(b"FAKE-INITRAMFS")
        (self.build_dir / "effective.kunitconfig").write_text("CONFIG_KUNIT=y\n", encoding="utf-8")
        (self.build_dir / "boot_baseline_coverage.json").write_text('{"s4a_test_drv": [1]}', encoding="utf-8")
        (self.build_dir / "drivers" / "hwmon").mkdir(parents=True)
        (self.build_dir / SLOT_REL_DIR).mkdir(parents=True)
        self.task = _make_task("in_file_include")
        self.driver = self.kernel_dir / self.task.target_file
        self.driver.write_text(SAMPLE_DRIVER_C, encoding="utf-8")
        os.chmod(self.driver, 0o640)
        self.slot = self.kernel_dir / SLOT_REL_DIR / "agent_test.c"
        self.target_obj = self.build_dir / self.task.target_obj
        self.slot_obj = self.build_dir / SLOT_REL_DIR / "agent_test.o"
        self.journal = self.kernel_dir / WORKSPACE_JOURNAL_FILENAME

    def _assert_persistent_prepare_artifacts_intact(self) -> None:
        self.assertTrue((self.kernel_dir / SLOT_REL_DIR / "Kconfig").exists())
        self.assertTrue((self.kernel_dir / SLOT_REL_DIR / "Makefile").exists())
        self.assertEqual(
            (self.build_dir / "gcov_initramfs.cpio.gz").read_bytes(), b"FAKE-INITRAMFS"
        )
        self.assertEqual(
            (self.build_dir / "effective.kunitconfig").read_text(encoding="utf-8"),
            "CONFIG_KUNIT=y\n",
        )
        self.assertEqual(
            (self.build_dir / "boot_baseline_coverage.json").read_text(encoding="utf-8"),
            '{"s4a_test_drv": [1]}',
        )

    def test_workspace_module_has_no_upward_imports(self) -> None:
        ws_path = Path(__file__).resolve().parents[1] / "src" / "kernel" / "workspace.py"
        tree = ast.parse(ws_path.read_text(encoding="utf-8"))
        forbidden = ("src.agent", "src.tools", "src.benchmark", "src.evaluation", "src.prompts")
        for node in ast.walk(tree):
            mods: List[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                for bad in forbidden:
                    self.assertFalse(
                        mod == bad or mod.startswith(bad + "."),
                        f"src/kernel/workspace.py must not import '{mod}'",
                    )

    def test_r07_partial_mount_utime_failure_rolls_back_driver_inline_slot_and_mode(self) -> None:
        self.target_obj.write_bytes(b"PRE_OBJ")
        real_utime = os.utime
        failed = False

        def fail_once(path, *args, **kwargs):
            nonlocal failed
            if Path(path).resolve() == self.driver and not failed:
                failed = True
                raise OSError("simulated mtime failure")
            return real_utime(path, *args, **kwargs)

        with patch("src.benchmark.evaluate_kunit.os.utime", side_effect=fail_once), \
             patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=AssertionError("unexpected build")):
            with self.assertRaisesRegex(OSError, "simulated mtime failure"):
                evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)

        inline = self.driver.parent / INLINE_TEST_FILENAME
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertFalse(self.journal.exists())
        self._assert_persistent_prepare_artifacts_intact()

        # Standalone mount_inline_kunit_test ALSO rolls back atomically on utime failure
        failed = False
        with patch("src.kernel.workspace.os.utime", side_effect=fail_once):
            with self.assertRaisesRegex(OSError, "simulated mtime failure"):
                mount_inline_kunit_test(self.driver, "/* standalone mount */")
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse(inline.exists())

    def test_fault_injection_across_inline_write_driver_write_compile_qemu_and_coverage(self) -> None:
        inline = self.driver.parent / INLINE_TEST_FILENAME
        real_replace = os.replace

        # 1. Fault while writing temporary inline C file
        def fail_inline_replace(src, dst):
            if Path(dst).resolve() == inline:
                raise OSError("disk full writing inline test")
            return real_replace(src, dst)

        with patch("src.kernel.workspace.os.replace", side_effect=fail_inline_replace), \
             patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=AssertionError("unexpected build")):
            with self.assertRaisesRegex(OSError, "disk full writing inline test"):
                evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))
        self.assertFalse(inline.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertEqual(list(self.driver.parent.glob("*.lda.tmp")), [])
        self.assertFalse(self.journal.exists())

        # 2. Fault while modifying target driver AFTER inline file was already created
        failed_drv = False

        def fail_driver_replace_once(src, dst):
            nonlocal failed_drv
            if Path(dst).resolve() == self.driver and not failed_drv:
                failed_drv = True
                raise OSError("simulated driver replace failure")
            return real_replace(src, dst)

        with patch("src.kernel.workspace.os.replace", side_effect=fail_driver_replace_once), \
             patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=AssertionError("unexpected build")):
            with self.assertRaisesRegex(OSError, "simulated driver replace failure"):
                evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse(inline.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertEqual(list(self.driver.parent.glob("*.lda.tmp")), [])
        self.assertFalse(self.journal.exists())

        # 3a. Normal compile failure (returncode != 0) in BOTH standalone and inline modes
        self.target_obj.write_bytes(b"KEEP_IN_STANDALONE")
        self.slot_obj.write_bytes(b"SLOT_OBJ")
        standalone_task = _make_task("standalone")
        with patch(
            "src.benchmark.evaluate_kunit._run_cmd",
            return_value=subprocess.CompletedProcess(["make"], 2, stdout="agent_test.c:1:1: error: boom\n"),
        ):
            r_std = evaluate_candidate(standalone_task, "/* bad std */", self.kernel_dir, self.build_dir)
        self.assertFalse(r_std.compiled)
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertFalse(self.slot_obj.exists())
        # Standalone mode MUST preserve pre-compiled target_obj!
        self.assertTrue(self.target_obj.exists())
        self.assertEqual(self.target_obj.read_bytes(), b"KEEP_IN_STANDALONE")

        # 3b. Compile command raises exception in inline mode
        with patch(
            "src.benchmark.evaluate_kunit._run_cmd",
            side_effect=OSError("make binary vanished"),
        ):
            with self.assertRaisesRegex(OSError, "make binary vanished"):
                evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)

        # 4. QEMU launch raises exception
        self.target_obj.write_bytes(b"INLINE_TAINTED_OBJ")

        def fail_qemu(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                return subprocess.CompletedProcess(cmd, 0, stdout="ok")
            raise RuntimeError("qemu binary segfaulted")

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fail_qemu):
            with self.assertRaisesRegex(RuntimeError, "qemu binary segfaulted"):
                evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)

        # 5. Coverage collection raises exception (and cleans placed .gcda + newly created .gcov only)
        def ok_make_and_qemu(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                self.target_obj.write_bytes(b"INLINE_OBJ")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok")
            return subprocess.CompletedProcess(cmd, 0, stdout=PASSING_KTAP)

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=ok_make_and_qemu), \
             patch(
                 "src.benchmark.evaluate_kunit._extract_coverage_for_target",
                 side_effect=RuntimeError("lcov crashed during capture"),
             ):
            with self.assertRaisesRegex(RuntimeError, "lcov crashed during capture"):
                evaluate_candidate(
                    self.task, "/* test */", self.kernel_dir, self.build_dir, collect_coverage=True
                )
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertFalse(self.journal.exists())
        self._assert_persistent_prepare_artifacts_intact()

    def test_non_utf8_driver_bytes_and_coverage_temp_cleanup_preserve_preexisting_files(self) -> None:
        # Driver with raw Latin-1 byte 0x9a in comment MUST survive inline mount/unmount byte-for-byte
        latin1_bytes = b"/* Author: J\x9a */\n" + SAMPLE_DRIVER_C.encode("utf-8")
        self.driver.write_bytes(latin1_bytes)
        os.chmod(self.driver, 0o640)

        def ok_cmd(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                return subprocess.CompletedProcess(cmd, 0, stdout="ok")
            return subprocess.CompletedProcess(cmd, 0, stdout=PASSING_KTAP)

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=ok_cmd):
            res = evaluate_candidate(
                self.task,
                "#include <kunit/test.h>\nkunit_test_suite(s);\n",
                self.kernel_dir,
                self.build_dir,
                collect_coverage=False,
            )
        self.assertTrue(res.kunit_passed)
        self.assertEqual(self.driver.read_bytes(), latin1_bytes)
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)

        # Coverage extraction cleans staged .gcda & newly created .gcov on error, keeping pre-existing .gcov
        gcno = self.build_dir / Path(self.task.target_obj).with_suffix(".gcno")
        gcno.write_bytes(b"GCNO")
        placed_gcda = gcno.with_suffix(".gcda")
        export_dir = self.root / "gcov_exp"
        (export_dir / "drivers" / "hwmon").mkdir(parents=True)
        (export_dir / "drivers" / "hwmon" / "rich_drv.gcda").write_bytes(b"GCDA_DATA")
        preexisting_gcov = self.build_dir / "keep_me.gcov"
        preexisting_gcov.write_text("KEEP", encoding="utf-8")

        def fake_gcov_fail(cmd, cwd=None, **kwargs):
            del cwd, kwargs
            if cmd[0] == "lcov":
                return subprocess.CompletedProcess(cmd, 1, stdout="")
            (self.build_dir / "rich_drv.c.gcov").write_text("TEMP", encoding="utf-8")
            raise RuntimeError("gcov aborted mid-run")

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_gcov_fail):
            with self.assertRaisesRegex(RuntimeError, "gcov aborted mid-run"):
                _extract_coverage_for_target(
                    self.kernel_dir, self.build_dir, export_dir, self.task
                )
        self.assertFalse(placed_gcda.exists())
        self.assertFalse((self.build_dir / "rich_drv.c.gcov").exists())
        self.assertTrue(preexisting_gcov.exists())

        # Pre-existing placed .gcda raises WorkspaceConflictError and is NEVER deleted
        placed_gcda.write_bytes(b"PREEXISTING_GCDA")
        with self.assertRaises(WorkspaceConflictError):
            _extract_coverage_for_target(
                self.kernel_dir, self.build_dir, export_dir, self.task
            )
        self.assertTrue(placed_gcda.exists())
        self.assertEqual(placed_gcda.read_bytes(), b"PREEXISTING_GCDA")

    def test_nested_original_to_mutant_to_inline_restores_in_reverse_order_on_success_and_failure(
        self,
    ) -> None:
        orig_bytes = SAMPLE_DRIVER_C.encode("utf-8")
        inline = self.driver.parent / INLINE_TEST_FILENAME
        observed_in_build: List[bytes] = []
        observed_between_suites: List[bytes] = []

        def fake_cmd(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                observed_in_build.append(self.driver.read_bytes())
                self.target_obj.write_bytes(b"NESTED_OBJ")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok")
            # Mutant kills strong suite, survives weak suite
            cur_inline = inline.read_text(encoding="utf-8") if inline.exists() else ""
            if "STRONG" in cur_inline and observed_in_build and observed_in_build[-1] != orig_bytes:
                # Check if mutated line is present (different from orig prefix)
                cur_body = observed_in_build[-1].split(INLINE_HOOK_MARKER.encode("utf-8"))[0]
                if cur_body.strip() != orig_bytes.strip():
                    return subprocess.CompletedProcess(cmd, 0, stdout=FAILING_KTAP)
            return subprocess.CompletedProcess(cmd, 0, stdout=PASSING_KTAP)

        def nested_eval(t: KUnitTask, code: str, drv_path: Path) -> EvalResult:
            before_inner = drv_path.read_bytes()
            res = evaluate_candidate(
                t, code, self.kernel_dir, self.build_dir, collect_coverage=False
            )
            after_inner = drv_path.read_bytes()
            # Inner exit MUST restore driver to exact outer state (A for control, B for mutant!)
            self.assertEqual(after_inner, before_inner)
            self.assertFalse(inline.exists())
            self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
            if before_inner != orig_bytes:
                observed_between_suites.append(after_inner)
            return res

        # 1. Nested batch mutation (evaluate_task_mutations) with 2 suites sharing mutant B
        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_cmd):
            mut_res = evaluate_task_mutations(
                task=self.task,
                suite_codes={"weak": "/* WEAK */\n", "strong": "/* STRONG */\n"},
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                max_mutants=2,
                evaluator_fn=nested_eval,
                partition="heldout",
            )
        self.assertEqual(mut_res.suite_results["weak"]["killed"], 0)
        self.assertEqual(mut_res.suite_results["strong"]["killed"], 2)
        # Between suite 1 and suite 2 on mutant B, inner exit restored to B (NOT A!)
        self.assertEqual(len(observed_between_suites), 4)
        for snap_b in observed_between_suites:
            self.assertNotEqual(snap_b, orig_bytes)
            self.assertNotIn(INLINE_HOOK_MARKER.encode("utf-8"), snap_b)
        # After outer exits, driver is restored to exact A + 0o640 + clean obj/inline/slot/journal
        self.assertEqual(self.driver.read_bytes(), orig_bytes)
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertFalse(self.journal.exists())

        # 2. Nested dev probe (probe_dev_mutants) with R07 failure INSIDE inner inline mount!
        real_utime = os.utime
        fail_inner_utime = True

        def fail_on_inner_mount_utime(path, *args, **kwargs):
            nonlocal fail_inner_utime
            if (
                fail_inner_utime
                and Path(path).resolve() == self.driver
                and INLINE_HOOK_MARKER.encode("utf-8") in self.driver.read_bytes()
            ):
                fail_inner_utime = False
                raise OSError("R07 inside nested mutant")
            return real_utime(path, *args, **kwargs)

        with patch("src.kernel.workspace.os.utime", side_effect=fail_on_inner_mount_utime), \
             patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_cmd):
            with self.assertRaisesRegex(OSError, "R07 inside nested mutant"):
                probe_dev_mutants(
                    task=self.task,
                    test_code="/* STRONG */\n",
                    kernel_dir=self.kernel_dir,
                    build_dir=self.build_dir,
                    max_mutants=2,
                )
        # Inner restored C -> B, then outer restored B -> A!
        self.assertEqual(self.driver.read_bytes(), orig_bytes)
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertFalse(self.journal.exists())

    def test_regression_patch_nested_inline_success_failure_and_residue_isolation(self) -> None:
        orig_bytes = SAMPLE_DRIVER_C.encode("utf-8")
        inline = self.driver.parent / INLINE_TEST_FILENAME
        preexisting_orig = self.driver.parent / "preexisting.c.orig"
        preexisting_orig.write_text("/* KEEP ME */\n", encoding="utf-8")

        # 1. Valid patch with nested in_file_include evaluation (fixed passes, buggy fails -> caught!)
        good_patch = self.root / "fix.patch"
        fixed_driver_c = SAMPLE_DRIVER_C.replace("if (x < 5)", "if (x < 0)")
        good_patch_text = "diff --git a/drivers/hwmon/rich_drv.c b/drivers/hwmon/rich_drv.c\n" + "".join(
            difflib.unified_diff(
                SAMPLE_DRIVER_C.splitlines(keepends=True),
                fixed_driver_c.splitlines(keepends=True),
                fromfile="a/drivers/hwmon/rich_drv.c",
                tofile="b/drivers/hwmon/rich_drv.c",
            )
        )
        good_patch.write_text(good_patch_text, encoding="utf-8")
        case = RegressionCase(
            regression_id="reg_ok",
            task_id=self.task.task_id,
            tier=self.task.tier,
            subsystem=self.task.subsystem,
            target_file=self.task.target_file,
            integration_mode="in_file_include",
            commit_sha="111122223333",
            full_commit_sha="111122223333",
            subject="fix lower range bound",
            fixes_tag="Fixes: 000000000000",
            patch_file=str(good_patch),
        )
        seen_builds: List[bytes] = []

        def reg_cmd(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                seen_builds.append(self.driver.read_bytes())
                self.target_obj.write_bytes(b"REG_OBJ")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok")
            # Pass when fixed (`x < 0`), fail when buggy (`x < 5`)
            if b"if (x < 0)" in seen_builds[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout=PASSING_KTAP)
            return subprocess.CompletedProcess(cmd, 0, stdout=FAILING_KTAP)

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=reg_cmd):
            res = evaluate_real_bug_regression(
                case=case,
                task=self.task,
                test_code="/* reg inline test */\n",
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
            )
        self.assertEqual(res["status"], "caught")
        self.assertTrue(res["fixed_passed"])
        self.assertTrue(res["buggy_caught"])
        self.assertEqual(len(seen_builds), 2)
        self.assertIn(b"if (x < 0)", seen_builds[0])
        self.assertIn(b"if (x < 5)", seen_builds[1])
        self.assertEqual(self.driver.read_bytes(), orig_bytes)
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertTrue(preexisting_orig.exists())
        self.assertFalse(self.journal.exists())

        # 1b. Exception raised during fixed-phase nested inline eval MUST restore buggy A cleanly!
        def reg_cmd_boom(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                self.target_obj.write_bytes(b"FIXED_OBJ")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok")
            raise RuntimeError("qemu crashed on fixed driver")

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=reg_cmd_boom):
            with self.assertRaisesRegex(RuntimeError, "qemu crashed on fixed driver"):
                evaluate_real_bug_regression(
                    case=case,
                    task=self.task,
                    test_code="/* reg inline test */\n",
                    kernel_dir=self.kernel_dir,
                    build_dir=self.build_dir,
                )
        self.assertEqual(self.driver.read_bytes(), orig_bytes)
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertTrue(preexisting_orig.exists())
        self.assertFalse(self.journal.exists())

        # 2. Failed partial patch cleans ONLY newly created .rej/.orig and restores exact original bytes
        bad_patch = self.root / "partial_fail.patch"
        bad_patch.write_text(
            "diff --git a/drivers/hwmon/rich_drv.c b/drivers/hwmon/rich_drv.c\n"
            "--- a/drivers/hwmon/rich_drv.c\n"
            "+++ b/drivers/hwmon/rich_drv.c\n"
            "@@ -6,3 +6,3 @@ static void *drv_alloc_check(void *p, int val, u32 *reg)\n"
            " {\n"
            "-\tif (IS_ERR(p))\n"
            "+\tif (IS_ERR_OR_NULL(p))\n"
            " \t\treturn ERR_PTR(-EINVAL);\n"
            "@@ -23,3 +23,3 @@ static int drv_validate_range(int x)\n"
            " {\n"
            "-\tif (x > 999999)\n"
            "+\tif (x > 888888)\n"
            " \t\treturn -EINVAL;\n",
            encoding="utf-8",
        )
        bad_case = RegressionCase(**{**case.__dict__, "regression_id": "reg_bad", "patch_file": str(bad_patch)})
        res_bad = evaluate_real_bug_regression(
            case=bad_case,
            task=self.task,
            test_code="/* test */",
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=lambda t, c, p: EvalResult(t.task_id, t.target_file, True, True),
        )
        self.assertEqual(res_bad["status"], "patch_failed")
        self.assertEqual(self.driver.read_bytes(), orig_bytes)
        self.assertEqual(stat.S_IMODE(self.driver.stat().st_mode), 0o640)
        self.assertFalse((self.driver.parent / "rich_drv.c.rej").exists())
        self.assertFalse((self.driver.parent / "rich_drv.c.orig").exists())
        self.assertTrue(preexisting_orig.exists())
        self.assertEqual(preexisting_orig.read_text(encoding="utf-8"), "/* KEEP ME */\n")
        self.assertFalse(self.journal.exists())

    def test_ownership_conflicts_dirty_journal_and_corrupt_journal_preserve_scene(self) -> None:
        inline = self.driver.parent / INLINE_TEST_FILENAME

        # 1. Pre-existing agent_kunit_inline.c -> WorkspaceConflictError, file preserved untouched
        sentinel = b"/* USER OWNED FILE - DO NOT DELETE */\n"
        inline.write_bytes(sentinel)
        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=AssertionError("unexpected build")):
            with self.assertRaises(WorkspaceConflictError) as ctx:
                evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)
        self.assertEqual(ctx.exception.ownership, "unowned_preexisting")
        self.assertTrue(inline.exists())
        self.assertEqual(inline.read_bytes(), sentinel)
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertFalse(self.journal.exists())
        inline.unlink()

        # 2. Pre-existing stray INLINE_HOOK_MARKER in driver -> WorkspaceConflictError, driver preserved
        stray_bytes = SAMPLE_DRIVER_C.encode("utf-8") + f"\n{INLINE_HOOK_MARKER}\n".encode("utf-8")
        self.driver.write_bytes(stray_bytes)
        with self.assertRaises(WorkspaceConflictError) as ctx_hook:
            evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)
        self.assertEqual(ctx_hook.exception.ownership, "unexpected_hook")
        self.assertEqual(self.driver.read_bytes(), stray_bytes)
        with self.assertRaises(WorkspaceConflictError):
            probe_dev_mutants(self.task, "/* test */", self.kernel_dir, self.build_dir)
        self.assertEqual(self.driver.read_bytes(), stray_bytes)
        self.driver.write_text(SAMPLE_DRIVER_C, encoding="utf-8")

        # 3. Simulated SIGKILL leftover active journal (foreign pid/tx_id) -> WorkspaceDirtyError
        stale_journal = {
            "journal_version": 1,
            "status": "active",
            "pid": 999999,
            "root_tx_id": "killed-process-tx-id",
            "operation": "evaluate_in_file_include",
        }
        self.journal.write_text(json.dumps(stale_journal), encoding="utf-8")
        health = inspect_workspace_health(self.kernel_dir, self.build_dir)
        self.assertFalse(health.clean)
        self.assertEqual(health.status, "dirty_unowned_journal")
        with self.assertRaises(WorkspaceDirtyError):
            evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)
        # Journal and driver MUST remain untouched for operator inspection
        self.assertTrue(self.journal.exists())
        self.assertEqual(self.driver.read_bytes(), SAMPLE_DRIVER_C.encode("utf-8"))

        # 4. Corrupt/truncated journal -> WorkspaceDirtyError
        self.journal.write_text("{truncated json", encoding="utf-8")
        health_corrupt = inspect_workspace_health(self.kernel_dir, self.build_dir)
        self.assertFalse(health_corrupt.clean)
        self.assertEqual(health_corrupt.status, "corrupt_journal")
        with self.assertRaises(WorkspaceDirtyError):
            evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)
        self.assertTrue(self.journal.exists())

    def test_cleanup_failure_runs_other_cleanups_records_both_errors_and_blocks_reuse(self) -> None:
        inline = self.driver.parent / INLINE_TEST_FILENAME
        self.target_obj.write_bytes(b"OBJ_TO_CLEAN")
        real_replace = os.replace
        driver_writes = 0

        def fail_second_driver_replace(src, dst):
            nonlocal driver_writes
            if Path(dst).resolve() == self.driver:
                driver_writes += 1
                if driver_writes == 2:
                    # Fail specifically during rollback restore of driver!
                    raise PermissionError("simulated EACCES during driver restore")
            return real_replace(src, dst)

        with patch("src.kernel.workspace.os.replace", side_effect=fail_second_driver_replace), \
             patch(
                 "src.benchmark.evaluate_kunit._run_cmd",
                 side_effect=RuntimeError("original build explosion"),
             ):
            with self.assertRaises(WorkspaceCleanupError) as ctx:
                evaluate_candidate(self.task, "/* test */", self.kernel_dir, self.build_dir)

        err = ctx.exception
        # BOTH original error AND cleanup error MUST be preserved!
        self.assertIsInstance(err.original_error, RuntimeError)
        self.assertIn("original build explosion", str(err.original_error))
        self.assertIs(err.__cause__, err.original_error)
        self.assertEqual(len(err.cleanup_errors), 1)
        self.assertIsInstance(err.cleanup_errors[0][1], PermissionError)
        self.assertIn(str(self.driver), err.contaminated_paths)

        # Independent cleanups MUST STILL HAVE EXECUTED despite driver restore failing!
        self.assertFalse(inline.exists())
        self.assertFalse(self.target_obj.exists())
        self.assertEqual(self.slot.read_text(encoding="utf-8"), STUB_AGENT_TEST_C)

        # Workspace journal marks directory CONTAMINATED and blocks ALL subsequent reuse!
        self.assertTrue(self.journal.exists())
        jdata = json.loads(self.journal.read_text(encoding="utf-8"))
        self.assertEqual(jdata["status"], "contaminated")
        self.assertIn("original build explosion", jdata["original_error"])
        self.assertEqual(len(jdata["cleanup_errors"]), 1)

        health = inspect_workspace_health(self.kernel_dir, self.build_dir)
        self.assertFalse(health.clean)
        self.assertEqual(health.status, "contaminated")

        # Reusing the same kernel_dir (even with a fresh build_dir) is strictly forbidden!
        fresh_build = self.root / "fresh_build"
        fresh_build.mkdir()
        (fresh_build / "gcov_initramfs.cpio.gz").write_bytes(b"FAKE")
        with self.assertRaises(WorkspaceContaminatedError):
            evaluate_candidate(self.task, "/* retry */", self.kernel_dir, fresh_build)

        # Reusing the same contaminated build_dir (even with a fresh kernel_dir) is ALSO forbidden!
        fresh_kernel = self.root / "fresh_kernel"
        (fresh_kernel / "drivers" / "hwmon").mkdir(parents=True)
        (fresh_kernel / "drivers" / "Kconfig").write_text('menu "Drivers"\nendmenu\n', encoding="utf-8")
        (fresh_kernel / "drivers" / "Makefile").write_text("obj-y += hwmon/\n", encoding="utf-8")
        install_agent_slot(fresh_kernel)
        (fresh_kernel / self.task.target_file).write_text(SAMPLE_DRIVER_C, encoding="utf-8")
        with self.assertRaises(WorkspaceContaminatedError):
            evaluate_candidate(self.task, "/* retry2 */", fresh_kernel, self.build_dir)

        # A completely fresh disposable workspace works cleanly!
        ws_clean = KernelWorkspace(fresh_kernel, fresh_build)
        self.assertTrue(ws_clean.inspect_health().clean)


if __name__ == "__main__":
    unittest.main()
