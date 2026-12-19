"""Offline unit tests for S2A execution status, hierarchical KTAP parsing, and coverage status."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmark import evaluate_kunit
from src.benchmark.evaluate_kunit import (
    EvalResult,
    QemuExecutionResult,
    evaluate_candidate,
    prepare_environment,
    run_qemu_execution,
    run_qemu_with_gcov,
)
from src.benchmark.parsers import CoverageResult, parse_ktap_output
from src.benchmark.tasks import KUnitTask


TRUNCATED_KTAP_STR = (
    "KTAP version 1\n"
    "1..1\n"
    "    # Subtest: sample\n"
    "    1..2\n"
    "    ok 1 first\n"
)

COMPLETE_2_OF_2_KTAP = (
    "[    0.500000] KTAP version 1\n"
    "[    0.500100] 1..1\n"
    "[    0.500200]     KTAP version 1\n"
    "[    0.500300]     # Subtest: sample\n"
    "[    0.500400]     1..2\n"
    "[    0.500500]         ok 1 first\n"
    "[    0.500600]         ok 2 second\n"
    "[    0.500700]     # sample: pass:2 fail:0 skip:0 total:2\n"
    "[    0.500800]     # Totals: pass:2 fail:0 skip:0 total:2\n"
    "[    0.500900] ok 1 sample\n"
)


def _make_sample_task(mode: str = "standalone") -> KUnitTask:
    return KUnitTask(
        task_id="s2a_sample",
        tier="easy",
        subsystem="drivers/misc",
        target_file="drivers/misc/sample.c",
        target_obj="drivers/misc/sample.o",
        source_lines=20,
        headers=["linux/err.h"],
        target_functions=["sample_fn"],
        integration_mode=mode,
    )


class TestS2AHierarchicalKTAPParser(unittest.TestCase):
    def test_parameterized_subtests_and_timestamps_preserve_hierarchy(self) -> None:
        log = (
            "[    0.400000] KTAP version 1\n"
            "[    0.400100] 1..1\n"
            "[    0.400200]     KTAP version 1\n"
            "[    0.400300]     # Subtest: my_suite\n"
            "[    0.400400]     1..2\n"
            "[    0.400500]         KTAP version 1\n"
            "[    0.400600]         # Subtest: my_param_test\n"
            "[    0.400700]         1..3\n"
            "[    0.400800]             ok 1 param_case_a\n"
            "[    0.400900]             ok 2 param_case_b\n"
            "[    0.401000]             ok 3 param_case_c\n"
            "[    0.401100]         # my_param_test: pass:3 fail:0 skip:0 total:3\n"
            "[    0.401200]         ok 1 my_param_test\n"
            "[    0.401300]         ok 2 regular_test\n"
            "[    0.401400]     # my_suite: pass:2 fail:0 skip:0 total:2\n"
            "[    0.401500]     # Totals: pass:4 fail:0 skip:0 total:4\n"
            "[    0.401600] ok 1 my_suite\n"
        )
        res = parse_ktap_output(log)
        self.assertEqual(res.suites_planned, 1)
        self.assertEqual(res.suites_completed, 1)
        # Must NOT naively add 1 + 2 + 3 = 6; actual hierarchical leaf plan is 3 + 1 = 4!
        self.assertEqual(res.tests_planned, 4)
        self.assertEqual(res.tests_run, 4)
        self.assertEqual(res.tests_passed, 4)
        self.assertEqual(res.tests_failed, 0)
        self.assertTrue(res.completed)
        self.assertEqual(res.plan_mismatches, [])
        self.assertTrue(res.all_passed)

        # Truncated parameterized subtest (only 2 of 3 sub-cases) must NOT pass
        truncated_param = "\n".join(log.splitlines()[:10]) + "\n"
        tres = parse_ktap_output(truncated_param)
        self.assertFalse(tres.completed)
        self.assertFalse(tres.all_passed)
        self.assertIn("my_param_test", tres.incomplete_suites)

    def test_unfinished_multi_suite_detected(self) -> None:
        # Outer plans 1..2 suites, but suite 2 never finishes (or never starts)
        missing_second_suite = (
            "KTAP version 1\n"
            "1..2\n"
            "    # Subtest: suite_a\n"
            "    1..2\n"
            "        ok 1 a_one\n"
            "        ok 2 a_two\n"
            "    # Totals: pass:2 fail:0 skip:0 total:2\n"
            "ok 1 suite_a\n"
        )
        res1 = parse_ktap_output(missing_second_suite)
        self.assertEqual(res1.suites_planned, 2)
        self.assertEqual(res1.suites_completed, 1)
        self.assertFalse(res1.completed)
        self.assertFalse(res1.all_passed)
        self.assertTrue(len(res1.plan_mismatches) >= 1)

        half_second_suite = (
            missing_second_suite
            + "    # Subtest: suite_b\n"
            + "    1..2\n"
            + "        ok 1 b_one\n"
        )
        res2 = parse_ktap_output(half_second_suite)
        self.assertEqual(res2.suites_planned, 2)
        self.assertEqual(res2.suites_completed, 1)
        self.assertFalse(res2.completed)
        self.assertFalse(res2.all_passed)
        self.assertIn("suite_b", res2.incomplete_suites)

        # Complete multi-suite passes cleanly
        complete_two = (
            half_second_suite
            + "        ok 2 b_two\n"
            + "    # Totals: pass:2 fail:0 skip:0 total:2\n"
            + "ok 2 suite_b\n"
        )
        res3 = parse_ktap_output(complete_two)
        self.assertEqual(res3.suites_planned, 2)
        self.assertEqual(res3.suites_completed, 2)
        self.assertEqual(res3.tests_planned, 4)
        self.assertEqual(res3.tests_run, 4)
        self.assertTrue(res3.completed)
        self.assertTrue(res3.all_passed)

    def test_plan_mismatch_duplicate_summaries_and_legacy_kunit_summary(self) -> None:
        # 1. Extra case beyond plan 1..2
        over_plan = (
            "KTAP version 1\n1..1\n    # Subtest: extra\n    1..2\n"
            "        ok 1 a\n        ok 2 b\n        ok 3 c\n"
            "ok 1 extra\n"
        )
        res_over = parse_ktap_output(over_plan)
        self.assertFalse(res_over.completed)
        self.assertFalse(res_over.all_passed)
        self.assertTrue(len(res_over.plan_mismatches) >= 1)

        # 2. Duplicate identical summary lines are deduplicated cleanly
        dup_ok = COMPLETE_2_OF_2_KTAP + "[    0.500850] # Totals: pass:2 fail:0 skip:0 total:2\n"
        res_dup = parse_ktap_output(dup_ok)
        self.assertEqual(res_dup.tests_run, 2)
        self.assertTrue(res_dup.completed)
        self.assertTrue(res_dup.all_passed)

        dup_same_scope = (
            "KTAP version 1\n1..1\n    # Subtest: s\n    1..2\n"
            "        ok 1 a\n        ok 2 b\n"
            "    # Totals: pass:2 fail:0 skip:0 total:2\n"
            "    # Totals: pass:2 fail:0 skip:0 total:2\n"
            "ok 1 s\n"
        )
        res_dup2 = parse_ktap_output(dup_same_scope)
        self.assertEqual(res_dup2.duplicate_summary_count, 1)
        self.assertTrue(res_dup2.all_passed)

        # 3. Conflicting duplicate # Totals lines fail completion check
        conflict_totals = (
            "KTAP version 1\n1..1\n    # Subtest: s\n    1..2\n"
            "        ok 1 a\n        ok 2 b\n"
            "    # Totals: pass:2 fail:0 skip:0 total:2\n"
            "    # Totals: pass:1 fail:1 skip:0 total:2\n"
            "ok 1 s\n"
        )
        res_conf = parse_ktap_output(conflict_totals)
        self.assertFalse(res_conf.completed)
        self.assertFalse(res_conf.all_passed)

        # 4. Legacy kunit.py summary format (pass & error)
        legacy_pass = "[13:09:38] Testing complete. Ran 9 tests: passed: 9, skipped: 4\n"
        res_leg_ok = parse_ktap_output(legacy_pass)
        self.assertEqual((res_leg_ok.tests_run, res_leg_ok.tests_passed, res_leg_ok.tests_skipped), (9, 9, 4))
        self.assertTrue(res_leg_ok.completed)
        self.assertTrue(res_leg_ok.all_passed)

        legacy_err = "[13:09:38] Testing complete. Ran 3 tests: passed: 2, failed: 0, errors: 1\n"
        res_leg_err = parse_ktap_output(legacy_err)
        self.assertEqual(res_leg_err.tests_failed, 1)
        self.assertFalse(res_leg_err.all_passed)

    def test_all_skipped_and_zero_plan_cannot_pass(self) -> None:
        all_skip = (
            "KTAP version 1\n1..1\n    # Subtest: sk\n    1..2\n"
            "        ok 1 t1 # SKIP not applicable\n"
            "        ok 2 t2 # SKIP disabled\n"
            "    # Totals: pass:0 fail:0 skip:2 total:2\n"
            "ok 1 sk\n"
        )
        res = parse_ktap_output(all_skip)
        self.assertTrue(res.completed)
        self.assertEqual(res.tests_run, 2)
        self.assertEqual(res.tests_passed, 0)
        self.assertEqual(res.tests_skipped, 2)
        self.assertFalse(res.all_passed)

        zero_plan = (
            "KTAP version 1\n1..1\n    # Subtest: empty_suite\n    1..0 # SKIP no hardware\n"
            "ok 1 empty_suite # SKIP no hardware\n"
        )
        res_zero = parse_ktap_output(zero_plan)
        self.assertEqual(res_zero.tests_planned, 0)
        self.assertEqual(res_zero.tests_run, 0)
        self.assertTrue(res_zero.completed)
        self.assertFalse(res_zero.all_passed)


class TestS2AEvaluationStatusesAndCompatibility(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir()
        (self.build_dir / "gcov_initramfs.cpio.gz").write_bytes(b"fake-initramfs")
        self.task = _make_sample_task("standalone")
        drv = self.kernel_dir / self.task.target_file
        drv.parent.mkdir(parents=True)
        drv.write_text("int sample_fn(int x) { return x; }\n", encoding="utf-8")
        slot = self.kernel_dir / "drivers" / "kunit_agent_slot" / "agent_test.c"
        slot.parent.mkdir(parents=True)
        slot.write_text("/* stub */\n", encoding="utf-8")

    def _patch_cmd(self, qemu_behavior):
        def fake_cmd(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                return subprocess.CompletedProcess(cmd, 0, stdout="")
            return qemu_behavior(cmd)

        return patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_cmd)

    def test_r05_truncated_timeout_bytes_and_str_recorded_cleanly(self) -> None:
        for label, payload in (("bytes", TRUNCATED_KTAP_STR.encode("utf-8")), ("str", TRUNCATED_KTAP_STR)):
            with self.subTest(payload_type=label):
                def raise_timeout(cmd):
                    raise subprocess.TimeoutExpired(cmd, 90, output=payload)

                with self._patch_cmd(raise_timeout):
                    res = evaluate_candidate(
                        self.task, "/* test */", self.kernel_dir, self.build_dir,
                        collect_coverage=True,
                    )
                self.assertTrue(res.compiled)
                self.assertFalse(res.kunit_passed)
                self.assertTrue(res.qemu_timed_out)
                self.assertIsNone(res.qemu_returncode)
                self.assertEqual(res.execution_status, "timed_out")
                self.assertEqual(res.outcome_reason, "timed_out")
                self.assertEqual(res.test_status, "incomplete")
                self.assertEqual(res.coverage_status, "unavailable")
                self.assertEqual(res.tests_planned, 2)
                self.assertEqual(res.tests_run, 1)
                self.assertEqual(res.tests_passed, 1)
                self.assertFalse(res.ktap_completed)
                self.assertEqual(res.incomplete_suites, ["sample"])
                self.assertFalse(res.is_verified_pass)

    def test_zero_case_timeout_and_nonzero_qemu_exit(self) -> None:
        def timeout_zero(cmd):
            raise subprocess.TimeoutExpired(cmd, 90, output=b"Booting Linux...\n")

        with self._patch_cmd(timeout_zero):
            res0 = evaluate_candidate(
                self.task, "/* test */", self.kernel_dir, self.build_dir, collect_coverage=False
            )
        self.assertFalse(res0.kunit_passed)
        self.assertTrue(res0.qemu_timed_out)
        self.assertEqual(res0.execution_status, "timed_out")
        self.assertEqual(res0.test_status, "timed_out")
        self.assertEqual(res0.outcome_reason, "timed_out")
        self.assertEqual(res0.coverage_status, "not_requested")
        self.assertFalse(any("gcov" in n.lower() or "gcda" in n.lower() for n in res0.notes))

        # Non-zero QEMU exit cannot pass even if output had KTAP text
        def nonzero_exit(cmd):
            return subprocess.CompletedProcess(cmd, 137, stdout=COMPLETE_2_OF_2_KTAP)

        with self._patch_cmd(nonzero_exit):
            res_nz = evaluate_candidate(
                self.task, "/* test */", self.kernel_dir, self.build_dir, collect_coverage=False
            )
        self.assertFalse(res_nz.kunit_passed)
        self.assertEqual(res_nz.execution_status, "nonzero_exit")
        self.assertEqual(res_nz.qemu_returncode, 137)
        self.assertEqual(res_nz.outcome_reason, "nonzero_exit")

    def test_complete_2_of_2_pass_with_and_without_coverage_and_smoke_test_gate(self) -> None:
        # 1. Complete 2/2 pass, collect_coverage=True, but NO gcov export -> test PASSES, coverage UNAVAILABLE
        def pass_no_gcov(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout=COMPLETE_2_OF_2_KTAP)

        with self._patch_cmd(pass_no_gcov):
            res_nocov = evaluate_candidate(
                self.task, "/* test */", self.kernel_dir, self.build_dir, collect_coverage=True
            )
        self.assertTrue(res_nocov.compiled)
        self.assertTrue(res_nocov.kunit_passed)
        self.assertTrue(res_nocov.is_verified_pass)
        self.assertEqual(res_nocov.execution_status, "completed")
        self.assertEqual(res_nocov.test_status, "passed")
        self.assertEqual(res_nocov.outcome_reason, "passed")
        self.assertEqual(res_nocov.coverage_status, "unavailable")
        self.assertFalse(res_nocov.gcov_exported)
        self.assertEqual(res_nocov.tests_run, 2)
        self.assertEqual(res_nocov.tests_passed, 2)

        # 2. Complete 2/2 pass, collect_coverage=False -> coverage_status="not_requested", NO gcov failure note!
        with self._patch_cmd(pass_no_gcov):
            res_notreq = evaluate_candidate(
                self.task, "/* test */", self.kernel_dir, self.build_dir, collect_coverage=False
            )
        self.assertTrue(res_notreq.kunit_passed)
        self.assertEqual(res_notreq.coverage_status, "not_requested")
        self.assertFalse(any("gcov" in n.lower() or "gcda" in n.lower() for n in res_notreq.notes))

        # 3. Complete 2/2 pass WITH available coverage -> coverage_status="available"
        def pass_with_gcov(cmd):
            return subprocess.CompletedProcess(
                cmd, 0, stdout=COMPLETE_2_OF_2_KTAP + "=== GCOV_EXPORT_DONE count=1 ===\n"
            )

        fake_cov = CoverageResult(
            target_file=self.task.target_file,
            lines_total=10,
            lines_covered=8,
            line_coverage_pct=80.0,
            covered_lines=[1, 2, 3, 4, 5, 6, 7, 8],
            uncovered_lines=[9, 10],
            source_tool="lcov",
        )
        with self._patch_cmd(pass_with_gcov), \
             patch("src.benchmark.evaluate_kunit._extract_coverage_for_target", return_value=(fake_cov, True)):
            res_cov = evaluate_candidate(
                self.task, "/* test */", self.kernel_dir, self.build_dir, collect_coverage=True
            )
        self.assertTrue(res_cov.kunit_passed)
        self.assertTrue(res_cov.is_verified_pass)
        self.assertEqual(res_cov.coverage_status, "available")
        self.assertTrue(res_cov.gcov_exported)
        self.assertEqual(res_cov.line_coverage_pct, 80.0)

        # 4. smoke-test CLI still requires line_coverage_pct > 0 (fails when coverage unavailable, passes when available)
        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", return_value=res_nocov), \
             contextlib.redirect_stdout(io.StringIO()):
            rc_fail = evaluate_kunit.main(
                ["smoke-test", "--kernel-dir", str(self.kernel_dir), "--build-dir", str(self.build_dir)]
            )
        self.assertEqual(rc_fail, 1)

        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", return_value=res_cov), \
             contextlib.redirect_stdout(io.StringIO()):
            rc_ok = evaluate_kunit.main(
                ["smoke-test", "--kernel-dir", str(self.kernel_dir), "--build-dir", str(self.build_dir)]
            )
        self.assertEqual(rc_ok, 0)

    def test_distinct_queryable_reasons_for_compile_assert_skip_panic_and_sanitizer(self) -> None:
        # 1. Compile failure
        def fail_make(cmd, **kwargs):
            del kwargs
            return subprocess.CompletedProcess(cmd, 2, stdout="agent_test.c:1:1: error: boom\n")

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fail_make):
            r_comp = evaluate_candidate(self.task, "/* bad */", self.kernel_dir, self.build_dir)
        self.assertEqual(r_comp.execution_status, "not_run")
        self.assertEqual(r_comp.test_status, "not_run")
        self.assertEqual(r_comp.outcome_reason, "compile_failed")
        self.assertEqual(r_comp.coverage_status, "not_run")

        # 2. Explicit 1/2 assertion failure
        fail_1_of_2 = (
            "KTAP version 1\n1..1\n    # Subtest: s\n    1..2\n"
            "        ok 1 first\n"
            "    # second: EXPECTATION FAILED at agent_test.c:10\n"
            "        not ok 2 second\n"
            "    # Totals: pass:1 fail:1 skip:0 total:2\n"
            "not ok 1 s\n"
        )
        with self._patch_cmd(lambda cmd: subprocess.CompletedProcess(cmd, 0, stdout=fail_1_of_2)):
            r_assert = evaluate_candidate(
                self.task, "/* t */", self.kernel_dir, self.build_dir, collect_coverage=False
            )
        self.assertEqual(r_assert.execution_status, "completed")
        self.assertEqual(r_assert.test_status, "assertion_failed")
        self.assertEqual(r_assert.outcome_reason, "assertion_failed")
        self.assertTrue(r_assert.ktap_completed)
        self.assertFalse(r_assert.kunit_passed)

        # 3. All skipped
        all_skip = (
            "KTAP version 1\n1..1\n    # Subtest: s\n    1..2\n"
            "        ok 1 a # SKIP demo\n        ok 2 b # SKIP demo\n"
            "ok 1 s\n"
        )
        with self._patch_cmd(lambda cmd: subprocess.CompletedProcess(cmd, 0, stdout=all_skip)):
            r_skip = evaluate_candidate(
                self.task, "/* t */", self.kernel_dir, self.build_dir, collect_coverage=False
            )
        self.assertEqual(r_skip.test_status, "all_skipped")
        self.assertEqual(r_skip.outcome_reason, "all_skipped")
        self.assertFalse(r_skip.kunit_passed)

        # 4. Kernel panic
        panic_out = (
            "KTAP version 1\n1..1\n    # Subtest: s\n    1..1\n"
            "BUG: kernel NULL pointer dereference, address: 0000000000000000\n"
            "Kernel panic - not syncing: Fatal exception\n"
        )
        with self._patch_cmd(lambda cmd: subprocess.CompletedProcess(cmd, 0, stdout=panic_out)):
            r_panic = evaluate_candidate(
                self.task, "/* t */", self.kernel_dir, self.build_dir, collect_coverage=False
            )
        self.assertTrue(r_panic.kernel_panic)
        self.assertFalse(r_panic.sanitizer_error)
        self.assertEqual(r_panic.test_status, "kernel_panic")
        self.assertEqual(r_panic.outcome_reason, "kernel_panic")
        self.assertFalse(r_panic.kunit_passed)

        # 5. KASAN / UBSAN sanitizer error (vs benign init banner)
        kasan_out = (
            "[    0.050] kasan: KernelAddressSanitizer initialized (generic)\n"
            "KTAP version 1\n1..1\n    # Subtest: s\n    1..1\n"
            "[    0.500] BUG: KASAN: slab-out-of-bounds in sample_fn+0x10/0x20\n"
            "        ok 1 test_oob\nok 1 s\n"
        )
        with self._patch_cmd(lambda cmd: subprocess.CompletedProcess(cmd, 0, stdout=kasan_out)):
            r_san = evaluate_candidate(
                self.task, "/* t */", self.kernel_dir, self.build_dir, collect_coverage=False
            )
        self.assertTrue(r_san.sanitizer_error)
        self.assertEqual(r_san.test_status, "sanitizer_error")
        self.assertEqual(r_san.outcome_reason, "sanitizer_error")
        self.assertFalse(r_san.kunit_passed)

        benign_kasan = (
            "[    0.050] kasan: KernelAddressSanitizer initialized (generic)\n"
            "[    0.051] KASAN: KernelAddressSanitizer initialized\n"
            + COMPLETE_2_OF_2_KTAP
        )
        with self._patch_cmd(lambda cmd: subprocess.CompletedProcess(cmd, 0, stdout=benign_kasan)):
            r_clean = evaluate_candidate(
                self.task, "/* t */", self.kernel_dir, self.build_dir, collect_coverage=False
            )
        self.assertFalse(r_clean.sanitizer_error)
        self.assertFalse(r_clean.kernel_panic)
        self.assertTrue(r_clean.kunit_passed)
        self.assertEqual(r_clean.outcome_reason, "passed")

    def test_legacy_3tuple_wrapper_and_prepare_boot_baseline_without_candidate_tests(self) -> None:
        # 1. Legacy run_qemu_with_gcov still returns 3-tuple and run_qemu_execution returns structured result
        with patch(
            "src.benchmark.evaluate_kunit._run_cmd",
            return_value=subprocess.CompletedProcess(["qemu"], 0, stdout="ok\n=== GCOV_EXPORT_DONE count=1 ===\n"),
        ):
            structured = run_qemu_execution(
                self.build_dir / "bzImage", self.build_dir / "gcov_initramfs.cpio.gz", self.root
            )
            legacy_tuple = run_qemu_with_gcov(
                self.build_dir / "bzImage", self.build_dir / "gcov_initramfs.cpio.gz", self.root
            )
        self.assertIsInstance(structured, QemuExecutionResult)
        self.assertEqual(structured.returncode, 0)
        self.assertFalse(structured.timed_out)
        self.assertTrue(structured.gcov_export_marker_seen)
        self.assertEqual(len(legacy_tuple), 3)
        self.assertTrue(legacy_tuple[2])

        # 2. prepare_environment boot baseline allows zero target KUnit tests
        (self.kernel_dir / "Makefile").write_text("VERSION = 6\nPATCHLEVEL = 12\nSUBLEVEL = 0\n", encoding="utf-8")
        (self.kernel_dir / "drivers" / "Kconfig").write_text('menu "Drivers"\nendmenu\n', encoding="utf-8")
        (self.kernel_dir / "drivers" / "Makefile").write_text("obj-y += misc/\n", encoding="utf-8")
        (self.kernel_dir / "drivers" / "misc" / "Makefile").write_text("obj-y += sample.o\n", encoding="utf-8")
        base_cfg = self.root / "base.kunitconfig"
        base_cfg.write_text("CONFIG_KUNIT=y\n", encoding="utf-8")
        tasks_file = self.root / "tasks.jsonl"
        tasks_file.write_text(
            json.dumps(
                {
                    "task_id": self.task.task_id,
                    "tier": self.task.tier,
                    "subsystem": self.task.subsystem,
                    "target_file": self.task.target_file,
                    "target_obj": self.task.target_obj,
                    "source_lines": self.task.source_lines,
                    "headers": self.task.headers,
                    "target_functions": self.task.target_functions,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        def fake_prep_cmd(cmd, **kwargs):
            del kwargs
            if cmd[0] == "qemu-system-x86_64":
                # Boot log with ZERO KUnit tests, only gcov export marker
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="[    0.200] Boot done\n=== GCOV_EXPORT_DONE count=1 ===\n"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n")

        boot_cov = CoverageResult(
            target_file=self.task.target_file,
            lines_total=10,
            lines_covered=2,
            line_coverage_pct=20.0,
            covered_lines=[1, 2],
            uncovered_lines=[3, 4, 5, 6, 7, 8, 9, 10],
            source_tool="lcov",
        )
        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_prep_cmd), \
             patch("src.benchmark.evaluate_kunit.build_gcov_initramfs", side_effect=lambda p: p.write_bytes(b"bb")), \
             patch("src.benchmark.evaluate_kunit._extract_coverage_for_target", return_value=(boot_cov, True)), \
             contextlib.redirect_stdout(io.StringIO()):
            summary = prepare_environment(
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                base_config=base_cfg,
                tasks_path=tasks_file,
                jobs=2,
                capture_baseline=True,
            )
        self.assertEqual(summary["boot_baseline_exit_status"], "completed")
        self.assertFalse(summary["boot_baseline_timed_out"])
        self.assertTrue(summary["boot_baseline_gcov_ok"])
        self.assertEqual(summary["boot_baseline_targets"], [self.task.task_id])
        self.assertTrue((self.build_dir / "prepare_manifest.json").exists())

    def test_eval_result_from_dict_legacy_and_unknown_status_guard(self) -> None:
        # 1. Legacy v1.2 JSON without S2A fields loads cleanly and keeps statuses "unknown" (not verified pass)
        legacy_json = {
            "task_id": "p1_easy_rtc_lib",
            "target_file": "drivers/rtc/lib.c",
            "compiled": True,
            "kunit_passed": True,
            "tests_run": 3,
            "tests_passed": 3,
            "line_coverage_pct": 100.0,
        }
        old_res = EvalResult.from_dict(legacy_json)
        self.assertTrue(old_res.compiled)
        self.assertTrue(old_res.kunit_passed)
        self.assertEqual(old_res.execution_status, "unknown")
        self.assertEqual(old_res.test_status, "unknown")
        self.assertEqual(old_res.outcome_reason, "unknown")
        self.assertEqual(old_res.coverage_status, "unknown")
        self.assertFalse(old_res.ktap_completed)
        self.assertFalse(old_res.is_verified_pass)

        # 2. Unrecognized status string must NEVER deserialize as confirmed pass
        bad_status = {
            **legacy_json,
            "execution_status": "mystery_future_state",
            "outcome_reason": "unrecognized_reason",
            "coverage_status": "weird_cov",
        }
        bad_res = EvalResult.from_dict(bad_status)
        self.assertEqual(bad_res.execution_status, "unknown")
        self.assertEqual(bad_res.outcome_reason, "unknown")
        self.assertEqual(bad_res.coverage_status, "unknown")
        self.assertFalse(bad_res.kunit_passed)
        self.assertFalse(bad_res.is_verified_pass)

        # 3. Contradicting timeout/failure status forces kunit_passed=False
        timed_out_contradict = {
            **legacy_json,
            "execution_status": "timed_out",
            "qemu_timed_out": True,
            "kunit_passed": True,
        }
        to_res = EvalResult.from_dict(timed_out_contradict)
        self.assertFalse(to_res.kunit_passed)
        self.assertFalse(to_res.is_verified_pass)

        # 4. New verified-pass EvalResult roundtrips with is_verified_pass=True
        new_pass = EvalResult(
            task_id="p1_easy_rtc_lib",
            target_file="drivers/rtc/lib.c",
            compiled=True,
            kunit_passed=True,
            tests_run=2,
            tests_passed=2,
            execution_status="completed",
            test_status="passed",
            outcome_reason="passed",
            coverage_status="available",
            ktap_completed=True,
        )
        reloaded = EvalResult.from_dict(new_pass.to_dict())
        self.assertTrue(reloaded.kunit_passed)
        self.assertTrue(reloaded.is_verified_pass)


if __name__ == "__main__":
    unittest.main()
