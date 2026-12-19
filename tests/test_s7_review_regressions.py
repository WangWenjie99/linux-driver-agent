"""Formal offline regression tests for the three S7 review defect classes.

Covers:
1. KTAP log integrity: per-scope explicit 1..N slot coverage (duplicate, missing,
   out-of-range), arithmetic & cross-check consistency for `# Totals:`, `# <suite>:`,
   and `Testing complete.`, evaluator `is_verified_pass` gating, and scoring
   `inconclusive` classification when no explicit failure evidence exists.
2. gcov fallback coverage attribution & isolation: per-run isolated output dir,
   `Source:` header verification for relative and absolute Kbuild paths, rejection
   of unrelated headers, stale build-dir `.gcov` files, and same-basename `.gcda`/`.gcov`
   files from other directories, while preserving exported-vs-parsed distinction and
   pre-existing files.
3. Boot baseline validation in `prepare_kernel_environment`: requiring clean QEMU
   exit (returncode 0, exit_status == "completed", not timed out) plus gcov export
   marker, preserving pre-existing valid baseline files on failure without overwriting
   them with `{}`, refusing to silently apply stale/mismatched baselines in evaluation
   and checkpoint identity, and distinguishing valid empty-hit boots from failed captures.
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

from src.benchmark import evaluate_kunit
from src.benchmark.checkpoints import build_generation_checkpoint_config
from src.benchmark.tasks import get_task_by_id
from src.core import EvalResult, KUnitTask
from src.evaluation.scoring import classify_fault_detection
from src.kernel.coverage import extract_coverage_for_target
from src.kernel.evaluator import evaluate_kernel_candidate, prepare_kernel_environment
from src.kernel.parsers import CoverageResult, parse_gcov_file, parse_ktap_output
from src.kernel.qemu import parse_gcov_export_marker
from src.llm import MockLLMClient


REPO_ROOT = Path(__file__).resolve().parents[1]
RTC_TASK = get_task_by_id(
    "p1_easy_rtc_lib", REPO_ROOT / "datasets/tasks/driver_kunit_bench_v2.jsonl"
)
CLK_GATE_TASK = get_task_by_id(
    "p1_med_clk_gate", REPO_ROOT / "datasets/tasks/driver_kunit_bench_v2.jsonl"
)


def _setup_minimal_eval_workspace(root: Path, task: KUnitTask) -> tuple[Path, Path]:
    kernel_dir = root / "linux-6.12"
    build_dir = root / "build"
    drv = kernel_dir / task.target_file
    drv.parent.mkdir(parents=True, exist_ok=True)
    drv.write_text("int rtc_demo(int x)\n{\n\treturn x;\n}\n", encoding="utf-8")
    (kernel_dir / "Makefile").write_text(
        "VERSION = 6\nPATCHLEVEL = 12\nSUBLEVEL = 0\nEXTRAVERSION =\n",
        encoding="utf-8",
    )
    (kernel_dir / "drivers" / "Kconfig").write_text(
        'menu "Drivers"\nendmenu\n', encoding="utf-8"
    )
    (kernel_dir / "drivers" / "Makefile").write_text(
        "obj-y += rtc/\n", encoding="utf-8"
    )
    (kernel_dir / "drivers" / "rtc" / "Makefile").write_text(
        "obj-y += lib.o\n", encoding="utf-8"
    )
    slot = kernel_dir / "drivers" / "kunit_agent_slot" / "agent_test.c"
    slot.parent.mkdir(parents=True, exist_ok=True)
    slot.write_text("/* stub */\n", encoding="utf-8")
    (build_dir / "arch" / "x86" / "boot").mkdir(parents=True, exist_ok=True)
    (build_dir / "arch" / "x86" / "boot" / "bzImage").write_bytes(b"bzimage")
    (build_dir / "gcov_initramfs.cpio.gz").write_bytes(b"initramfs")
    (build_dir / ".config").write_text("CONFIG_KUNIT=y\n", encoding="utf-8")
    return kernel_dir, build_dir


class TestS7KTAPLogIntegrityAndVerdict(unittest.TestCase):
    def test_valid_flat_nested_parameterized_skip_and_legacy_logs_still_pass(self) -> None:
        # 1. Flat 1..2 plan
        flat = parse_ktap_output("KTAP version 1\n1..2\nok 1 first\nok 2 second\n")
        self.assertTrue(flat.all_passed)
        self.assertEqual(flat.tests_passed, 2)
        self.assertEqual(flat.plan_mismatches, [])

        # 2. Parameterized nested suite with parent direct slots (1..2) vs child leaves (1..3)
        nested = parse_ktap_output(
            "KTAP version 1\n"
            "1..1\n"
            "    KTAP version 1\n"
            "    # Subtest: outer_suite\n"
            "    1..2\n"
            "        KTAP version 1\n"
            "        # Subtest: param_case\n"
            "        1..3\n"
            "            ok 1 p_one\n"
            "            ok 2 p_two\n"
            "            ok 3 p_three # SKIP optional\n"
            "        # param_case: pass:2 fail:0 skip:1 total:3\n"
            "        ok 1 param_case\n"
            "        ok 2 plain_case\n"
            "    # outer_suite: pass:2 fail:0 skip:0 total:2\n"
            "    # Totals: pass:3 fail:0 skip:1 total:4\n"
            "    # Totals: pass:3 fail:0 skip:1 total:4\n"
            "ok 1 outer_suite\n"
            "Testing complete. Ran 4 tests: passed: 3, skipped: 1\n"
        )
        self.assertTrue(nested.all_passed)
        self.assertEqual(nested.tests_passed, 3)
        self.assertEqual(nested.tests_skipped, 1)
        self.assertEqual(nested.duplicate_summary_count, 1)
        self.assertEqual(nested.plan_mismatches, [])

        # 3. Legacy kunit.py summary without leaf lines (Ran excludes skipped)
        legacy_no_leaf = parse_ktap_output(
            "[13:09:38] Testing complete. Ran 9 tests: passed: 9, skipped: 4\n"
        )
        self.assertTrue(legacy_no_leaf.all_passed)
        self.assertEqual(legacy_no_leaf.plan_mismatches, [])

    def test_duplicate_missing_and_out_of_range_slots_rejected(self) -> None:
        cases = {
            "duplicate_flat_slot": "KTAP version 1\n1..2\nok 1 first\nok 1 first\n",
            "out_of_range_high": "KTAP version 1\n1..2\nok 1 first\nok 3 third\n",
            "out_of_range_zero": "KTAP version 1\n1..2\nok 0 zero\nok 1 first\n",
            "duplicate_parent_suite_slot": (
                "KTAP version 1\n"
                "1..2\n"
                "    # Subtest: s1\n"
                "    1..1\n"
                "        ok 1 a\n"
                "    ok 1 s1\n"
                "    # Subtest: s2\n"
                "    1..1\n"
                "        ok 1 b\n"
                "    ok 1 s2\n"
            ),
            "duplicate_nested_case_slot": (
                "KTAP version 1\n"
                "1..1\n"
                "    # Subtest: s\n"
                "    1..2\n"
                "        ok 1 a\n"
                "        ok 1 b\n"
                "ok 1 s\n"
            ),
        }
        for label, log in cases.items():
            with self.subTest(case=label):
                res = parse_ktap_output(log)
                self.assertFalse(res.all_passed, f"{label} should not pass")
                self.assertFalse(res.completed, f"{label} should not be completed")
                self.assertTrue(
                    len(res.plan_mismatches) >= 1,
                    f"{label} must record a traceable mismatch",
                )

    def test_totals_suite_and_kunit_summary_contradictions_rejected(self) -> None:
        cases = {
            "totals_arithmetic_only": (
                "KTAP version 1\n# Totals: pass:1 fail:0 skip:0 total:3\n"
            ),
            "totals_arithmetic_with_leaf": (
                "KTAP version 1\n1..1\nok 1 first\n"
                "# Totals: pass:1 fail:0 skip:0 total:3\n"
            ),
            "suite_summary_conflicts_with_leaf": (
                "KTAP version 1\n1..1\n    # Subtest: s\n    1..1\n"
                "    ok 1 first\n    # s: pass:0 fail:1 skip:0 total:1\nok 1 s\n"
            ),
            "suite_summary_arithmetic_bad": (
                "KTAP version 1\n1..1\n    # Subtest: s\n    1..1\n"
                "    ok 1 first\n    # s: pass:1 fail:0 skip:0 total:3\nok 1 s\n"
            ),
            "param_parent_suite_summary_conflicts": (
                "KTAP version 1\n1..1\n"
                "    # Subtest: outer\n    1..2\n"
                "        # Subtest: p\n        1..2\n"
                "            ok 1 p1\n            ok 2 p2\n"
                "        # p: pass:2 fail:0 skip:0 total:2\n"
                "        ok 1 p\n"
                "        ok 2 plain\n"
                "    # outer: pass:1 fail:1 skip:0 total:2\n"
                "    # Totals: pass:3 fail:0 skip:0 total:3\n"
                "ok 1 outer\n"
            ),
            "kunit_summary_conflicts_with_leaf": (
                "KTAP version 1\n1..1\nok 1 valid\n"
                "Testing complete. Ran 1 tests: passed:0, failed:1\n"
            ),
            "kunit_summary_arithmetic_only": (
                "KTAP version 1\nTesting complete. Ran 3 tests: passed:1, failed:0\n"
            ),
        }
        for label, log in cases.items():
            with self.subTest(case=label):
                res = parse_ktap_output(log)
                self.assertFalse(res.all_passed, f"{label} must reject pass")
                self.assertFalse(res.completed, f"{label} must not mark completed")
                self.assertTrue(
                    len(res.plan_mismatches) >= 1,
                    f"{label} must record a traceable mismatch",
                )

    def test_evaluator_blocks_verified_pass_and_scoring_marks_conflicts_inconclusive(
        self,
    ) -> None:
        anomalous_logs = {
            "duplicate_slot": "KTAP version 1\n1..2\nok 1 first\nok 1 first\n",
            "totals_arithmetic": "KTAP version 1\n# Totals: pass:1 fail:0 skip:0 total:3\n",
            "suite_conflict": (
                "KTAP version 1\n1..1\n    # Subtest: s\n    1..1\n"
                "    ok 1 first\n    # s: pass:0 fail:1 skip:0 total:1\nok 1 s\n"
            ),
            "kunit_summary_conflict": (
                "KTAP version 1\n1..1\nok 1 valid\n"
                "Testing complete. Ran 1 tests: passed:0, failed:1\n"
            ),
        }
        clean_control = EvalResult(
            task_id=RTC_TASK.task_id,
            target_file=RTC_TASK.target_file,
            compiled=True,
            kunit_passed=True,
            tests_run=2,
            tests_passed=2,
            execution_status="completed",
            test_status="passed",
            outcome_reason="passed",
            coverage_status="not_requested",
            ktap_completed=True,
            qemu_returncode=0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            kernel_dir, build_dir = _setup_minimal_eval_workspace(Path(tmp), RTC_TASK)

            for label, log in anomalous_logs.items():
                with self.subTest(anomalous=label):
                    def fake_cmd(cmd, **kwargs):
                        del kwargs
                        if cmd[0] == "make":
                            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n")
                        return subprocess.CompletedProcess(cmd, 0, stdout=log)

                    ev = evaluate_kernel_candidate(
                        RTC_TASK,
                        "/* test */",
                        kernel_dir,
                        build_dir,
                        collect_coverage=False,
                        run_cmd=fake_cmd,
                    )
                    self.assertTrue(ev.compiled)
                    self.assertFalse(ev.kunit_passed)
                    self.assertFalse(ev.is_verified_pass)
                    self.assertFalse(EvalResult.from_dict(ev.to_dict()).is_verified_pass)
                    self.assertEqual(ev.outcome_reason, "incomplete_test_run")
                    self.assertEqual(ev.test_status, "incomplete")
                    self.assertTrue(len(ev.plan_mismatches) >= 1)

                    verdict = classify_fault_detection(clean_control, ev)
                    self.assertEqual(verdict.status, "inconclusive")
                    self.assertFalse(verdict.counts_as_valid)

            # Real assertion failure retains explicit evidence even if plan is incomplete
            real_fail_log = (
                "KTAP version 1\n1..2\n"
                "# first: EXPECTATION FAILED at agent_test.c:12\n"
                "not ok 1 first\n"
            )

            def fake_real_fail(cmd, **kwargs):
                del kwargs
                if cmd[0] == "make":
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok\n")
                return subprocess.CompletedProcess(cmd, 0, stdout=real_fail_log)

            ev_fail = evaluate_kernel_candidate(
                RTC_TASK,
                "/* test */",
                kernel_dir,
                build_dir,
                collect_coverage=False,
                run_cmd=fake_real_fail,
            )
            self.assertFalse(ev_fail.is_verified_pass)
            self.assertEqual(ev_fail.outcome_reason, "assertion_failed")
            self.assertEqual(ev_fail.failed_cases, ["first"])
            self.assertTrue(len(ev_fail.plan_mismatches) >= 1)
            verdict_fail = classify_fault_detection(clean_control, ev_fail)
            self.assertEqual(verdict_fail.status, "killed")
            self.assertIn("assertion_failed", verdict_fail.evidence_types)
            self.assertIn("plan_mismatch", verdict_fail.anomalies)


class TestS7CoverageAttributionAndIsolation(unittest.TestCase):
    def _run_extract(
        self,
        *,
        gcda_rel: str = "drivers/rtc/lib.gcda",
        generate_sources: list[str] | None = None,
        stale_in_build: bool = False,
        create_source_symlink: bool = False,
    ) -> tuple[CoverageResult, bool, bool]:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            kernel = base / "linux-6.12"
            build = base / "build"
            export = base / "export"
            (kernel / "drivers/rtc").mkdir(parents=True)
            (kernel / "drivers/other").mkdir(parents=True)
            (kernel / RTC_TASK.target_file).write_text("int value;\n", encoding="utf-8")
            (kernel / "drivers/other/lib.c").write_text("int other;\n", encoding="utf-8")
            (build / "drivers/rtc").mkdir(parents=True)
            (build / "drivers/rtc/lib.gcno").write_bytes(b"gcno")
            if create_source_symlink:
                (build / "source").symlink_to(kernel)

            gcda_path = export / gcda_rel
            gcda_path.parent.mkdir(parents=True, exist_ok=True)
            gcda_path.write_bytes(b"gcda")

            stale_file = build / "lib.c.gcov"
            stale_content = (
                "        -:    0:Source:drivers/rtc/lib.c\n"
                "        8:    1:int value;\n"
            )
            if stale_in_build:
                stale_file.write_text(stale_content, encoding="utf-8")

            def run(cmd, **kwargs):
                if cmd[0] == "lcov":
                    return subprocess.CompletedProcess(cmd, 1, stdout="")
                self.assertEqual(cmd[0], "gcov")
                cwd = Path(kwargs["cwd"])
                self.assertNotEqual(
                    cwd.resolve(),
                    build.resolve(),
                    "gcov output must be isolated from build_dir",
                )
                for idx, src in enumerate(generate_sources or []):
                    resolved_src = src.replace("{KERNEL}", str(kernel.resolve()))
                    name = f"{idx}_{Path(resolved_src).name}.gcov"
                    (cwd / name).write_text(
                        f"        -:    0:Source:{resolved_src}\n"
                        "        2:    1:int value;\n",
                        encoding="utf-8",
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="")

            cov, exported = extract_coverage_for_target(
                kernel, build, export, RTC_TASK, run_cmd=run
            )
            stale_intact = (
                (stale_file.exists() and stale_file.read_text(encoding="utf-8") == stale_content)
                if stale_in_build
                else True
            )
            return cov, exported, stale_intact

    def test_valid_relative_absolute_and_kbuild_symlink_sources_match(self) -> None:
        for label, src, symlink in (
            ("repo_relative", "drivers/rtc/lib.c", False),
            ("kbuild_parent_relative", "../linux-6.12/drivers/rtc/lib.c", False),
            ("kbuild_source_symlink", "source/drivers/rtc/lib.c", True),
            ("absolute_kernel_path", "{KERNEL}/drivers/rtc/lib.c", False),
        ):
            with self.subTest(source_kind=label):
                cov, exported, _ = self._run_extract(
                    generate_sources=["include/linux/unrelated.h", src],
                    create_source_symlink=symlink,
                )
                self.assertTrue(exported)
                self.assertEqual(cov.source_tool, "gcov")
                self.assertEqual(cov.lines_total, 1)
                self.assertEqual(cov.line_coverage_pct, 100.0)

    def test_unrelated_header_stale_file_and_same_basename_other_dir_rejected(self) -> None:
        # 1. Only unrelated header generated
        cov_hdr, exp_hdr, _ = self._run_extract(
            generate_sources=["include/linux/unrelated.h"]
        )
        self.assertTrue(exp_hdr)
        self.assertEqual(cov_hdr.lines_total, 0)
        self.assertEqual(cov_hdr.line_coverage_pct, 0.0)
        self.assertEqual(cov_hdr.source_tool, "none")

        # 2. Stale lib.c.gcov in build_dir must NOT be read and must remain untouched
        cov_stale, exp_stale, stale_intact = self._run_extract(
            generate_sources=[], stale_in_build=True
        )
        self.assertTrue(exp_stale)
        self.assertTrue(stale_intact)
        self.assertEqual(cov_stale.lines_total, 0)
        self.assertEqual(cov_stale.line_coverage_pct, 0.0)

        # 3. Same basename lib.c in another directory must NOT match drivers/rtc/lib.c
        cov_other_src, exp_other_src, _ = self._run_extract(
            generate_sources=["drivers/other/lib.c"]
        )
        self.assertTrue(exp_other_src)
        self.assertEqual(cov_other_src.lines_total, 0)
        self.assertEqual(cov_other_src.line_coverage_pct, 0.0)

        # 4. Same basename lib.gcda exported from another directory must NOT be matched
        cov_other_gcda, exp_other_gcda, _ = self._run_extract(
            gcda_rel="drivers/other/lib.gcda",
            generate_sources=["drivers/rtc/lib.c"],
        )
        self.assertFalse(exp_other_gcda)
        self.assertEqual(cov_other_gcda.lines_total, 0)
        self.assertEqual(cov_other_gcda.line_coverage_pct, 0.0)

        # 5. Direct parse_gcov_file also rejects mismatched Source metadata
        wrong_gcov = (
            "        -:    0:Source:include/linux/unrelated.h\n"
            "        5:    1:int x;\n"
        )
        parsed = parse_gcov_file(wrong_gcov, RTC_TASK.target_file)
        self.assertEqual(parsed.lines_total, 0)
        self.assertEqual(parsed.source_tool, "none")

    def test_evaluator_reports_coverage_unavailable_while_keeping_verified_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kernel_dir, build_dir = _setup_minimal_eval_workspace(Path(tmp), RTC_TASK)
            (build_dir / "drivers/rtc").mkdir(parents=True, exist_ok=True)
            (build_dir / "drivers/rtc/lib.gcno").write_bytes(b"gcno")

            ktap = (
                "KTAP version 1\n1..1\n    # Subtest: rtc\n    1..1\n"
                "        ok 1 case1\n    # Totals: pass:1 fail:0 skip:0 total:1\n"
                "ok 1 rtc\n=== GCOV_EXPORT_DONE count=1 ===\n"
            )

            def fake_cmd(cmd, **kwargs):
                if cmd[0] == "make":
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok\n")
                if cmd[0] == "qemu-system-x86_64":
                    # Simulate QEMU exporting the target .gcda into hostgcov dir
                    fsdev_arg = next(a for a in cmd if "path=" in a)
                    export_dir = Path(fsdev_arg.split("path=", 1)[1].split(",", 1)[0])
                    out_gcda = export_dir / "drivers/rtc/lib.gcda"
                    out_gcda.parent.mkdir(parents=True, exist_ok=True)
                    out_gcda.write_bytes(b"gcda")
                    return subprocess.CompletedProcess(cmd, 0, stdout=ktap)
                if cmd[0] == "lcov":
                    return subprocess.CompletedProcess(cmd, 1, stdout="")
                if cmd[0] == "gcov":
                    # Emit only unrelated header .gcov
                    cwd = Path(kwargs["cwd"])
                    (cwd / "unrelated.h.gcov").write_text(
                        "        -:    0:Source:include/linux/unrelated.h\n"
                        "        3:    1:int h;\n",
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            ev = evaluate_kernel_candidate(
                RTC_TASK,
                "/* test */",
                kernel_dir,
                build_dir,
                collect_coverage=True,
                run_cmd=fake_cmd,
            )
            self.assertTrue(ev.kunit_passed)
            self.assertTrue(ev.is_verified_pass)
            self.assertTrue(ev.gcov_exported)
            self.assertEqual(ev.coverage_status, "unavailable")
            self.assertEqual(ev.lines_total, 0)
            self.assertTrue(any("No executable coverage lines parsed" in n for n in ev.notes))


class TestS7BootBaselineValidation(unittest.TestCase):
    def _run_prepare(
        self,
        root: Path,
        *,
        qemu_exit_code: int = 0,
        qemu_stdout: str = "=== GCOV_EXPORT_DONE count=1 ===\n",
        qemu_timeout: bool = False,
        boot_covered_lines: list[int] | None = None,
        capture_baseline: bool = True,
    ) -> tuple[dict, Path, Path]:
        kernel_dir, build_dir = _setup_minimal_eval_workspace(root, RTC_TASK)
        base_cfg = root / "base.kunitconfig"
        base_cfg.write_text("CONFIG_KUNIT=y\n", encoding="utf-8")

        lines = list(boot_covered_lines or [])
        cov = CoverageResult(
            target_file=RTC_TASK.target_file,
            lines_total=max(1, len(lines)),
            lines_covered=len(lines),
            covered_lines=lines,
            source_tool="lcov",
        )

        def run(cmd, **kwargs):
            del kwargs
            if cmd[0] == "qemu-system-x86_64":
                if qemu_timeout:
                    raise subprocess.TimeoutExpired(cmd, 90, output=qemu_stdout)
                return subprocess.CompletedProcess(cmd, qemu_exit_code, stdout=qemu_stdout)
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n")

        def initramfs(path: Path) -> Path:
            path.write_bytes(b"initramfs")
            return path

        with contextlib.redirect_stdout(io.StringIO()):
            summary = prepare_kernel_environment(
                kernel_dir,
                build_dir,
                base_cfg,
                [RTC_TASK],
                jobs=1,
                capture_baseline=capture_baseline,
                run_cmd=run,
                build_initramfs_fn=initramfs,
                extract_coverage_fn=lambda *a, **kw: (cov, True),
            )
        return summary, kernel_dir, build_dir

    def test_first_capture_failure_does_not_write_baseline(self) -> None:
        for label, kwargs in (
            ("nonzero_with_marker", {"qemu_exit_code": 1}),
            ("missing_marker", {"qemu_exit_code": 0, "qemu_stdout": "Boot done\n"}),
            ("timeout_with_marker", {"qemu_timeout": True}),
        ):
            with self.subTest(failure=label):
                with tempfile.TemporaryDirectory() as tmp:
                    summary, _kdir, build_dir = self._run_prepare(
                        Path(tmp), boot_covered_lines=[1], **kwargs
                    )
                    baseline_path = build_dir / "boot_baseline_coverage.json"
                    self.assertFalse(summary["boot_baseline_gcov_ok"])
                    self.assertFalse(summary["boot_baseline_valid"])
                    self.assertEqual(summary["boot_baseline_status"], "capture_failed")
                    self.assertEqual(summary["boot_baseline_targets"], [])
                    self.assertTrue(bool(summary["boot_baseline_error"]))
                    self.assertFalse(baseline_path.exists())

                    manifest = json.loads(
                        (build_dir / "prepare_manifest.json").read_text(encoding="utf-8")
                    )
                    self.assertFalse(manifest["boot_baseline_valid"])
                    self.assertEqual(manifest["boot_baseline_status"], "capture_failed")
                    self.assertIsNone(manifest["boot_baseline_sha256"])

    def test_failure_preserves_preexisting_baseline_and_blocks_silent_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Initial successful prepare writes a valid baseline
            ok_summary, kernel_dir, build_dir = self._run_prepare(
                root, qemu_exit_code=0, boot_covered_lines=[1, 2]
            )
            self.assertTrue(ok_summary["boot_baseline_valid"])
            baseline_path = build_dir / "boot_baseline_coverage.json"
            original_bytes = baseline_path.read_bytes()
            self.assertEqual(json.loads(original_bytes.decode("utf-8")), {RTC_TASK.task_id: [1, 2]})

            # 2. Subsequent prepare fails QEMU boot -> original baseline file MUST stay intact
            fail_summary, _, _ = self._run_prepare(
                root, qemu_exit_code=1, boot_covered_lines=[99]
            )
            self.assertEqual(fail_summary["boot_baseline_exit_status"], "nonzero_exit")
            self.assertFalse(fail_summary["boot_baseline_gcov_ok"])
            self.assertFalse(fail_summary["boot_baseline_valid"])
            self.assertEqual(fail_summary["boot_baseline_status"], "capture_failed")
            self.assertTrue(fail_summary["boot_baseline_preserved_existing"])
            self.assertEqual(baseline_path.read_bytes(), original_bytes)

            # 3. Subsequent evaluation MUST NOT silently subtract the stale baseline
            seen_baselines: list[object] = []

            def spy_cov(kernel_dir, build_dir, gcov_export_dir, task, baseline_lines=None, target_function_spans=None):
                del kernel_dir, build_dir, gcov_export_dir, target_function_spans
                seen_baselines.append(baseline_lines)
                return (
                    CoverageResult(
                        target_file=task.target_file,
                        lines_total=2,
                        lines_covered=2,
                        line_coverage_pct=100.0,
                        covered_lines=[1, 2],
                        source_tool="lcov",
                    ),
                    True,
                )

            ktap = (
                "KTAP version 1\n1..1\n    # Subtest: rtc\n    1..1\n"
                "        ok 1 case1\n    # Totals: pass:1 fail:0 skip:0 total:1\n"
                "ok 1 rtc\n=== GCOV_EXPORT_DONE count=1 ===\n"
            )

            def fake_eval_cmd(cmd, **kwargs):
                del kwargs
                if cmd[0] == "make":
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok\n")
                return subprocess.CompletedProcess(cmd, 0, stdout=ktap)

            ev = evaluate_kernel_candidate(
                RTC_TASK,
                "/* test */",
                kernel_dir,
                build_dir,
                subtract_boot_baseline=True,
                collect_coverage=True,
                run_cmd=fake_eval_cmd,
                extract_coverage_fn=spy_cov,
            )
            self.assertEqual(seen_baselines, [None])
            self.assertTrue(any("boot_baseline_coverage.json" in n for n in ev.notes))

            # 4. Production checkpoint config also refuses to reuse an invalid baseline state
            cfg = build_generation_checkpoint_config(
                mode="baseline",
                task=RTC_TASK,
                llm=MockLLMClient(["/* code */"]),
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                evaluator_fn=None,
            )
            self.assertFalse(cfg.reusable)
            self.assertTrue(
                any("boot baseline" in r.lower() for r in cfg.non_reusable_reasons)
            )

    def test_valid_empty_hit_and_valid_hit_boots_and_cli_exit_code(self) -> None:
        # 1. Valid boot with zero target hits writes `{}` and marks status="captured"
        with tempfile.TemporaryDirectory() as tmp:
            summary_empty, kernel_dir, build_dir = self._run_prepare(
                Path(tmp), qemu_exit_code=0, boot_covered_lines=[]
            )
            self.assertEqual(summary_empty["boot_baseline_exit_status"], "completed")
            self.assertTrue(summary_empty["boot_baseline_gcov_ok"])
            self.assertTrue(summary_empty["boot_baseline_valid"])
            self.assertEqual(summary_empty["boot_baseline_status"], "captured")
            self.assertEqual(summary_empty["boot_baseline_targets"], [])
            baseline_path = build_dir / "boot_baseline_coverage.json"
            self.assertTrue(baseline_path.exists())
            self.assertEqual(json.loads(baseline_path.read_text(encoding="utf-8")), {})
            manifest = json.loads(
                (build_dir / "prepare_manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["boot_baseline_valid"])
            self.assertEqual(manifest["boot_baseline_status"], "captured")
            self.assertIsNotNone(manifest["boot_baseline_sha256"])

        # 2. Valid boot with hits writes `{task_id: [1]}` and evaluation applies `[1]`
        with tempfile.TemporaryDirectory() as tmp:
            summary_hits, kernel_dir, build_dir = self._run_prepare(
                Path(tmp), qemu_exit_code=0, boot_covered_lines=[1]
            )
            self.assertEqual(summary_hits["boot_baseline_exit_status"], "completed")
            self.assertTrue(summary_hits["boot_baseline_gcov_ok"])
            self.assertTrue(summary_hits["boot_baseline_valid"])
            self.assertEqual(summary_hits["boot_baseline_targets"], [RTC_TASK.task_id])
            seen_baselines: list[object] = []

            def spy_cov(kernel_dir, build_dir, gcov_export_dir, task, baseline_lines=None, target_function_spans=None):
                del kernel_dir, build_dir, gcov_export_dir, target_function_spans
                seen_baselines.append(baseline_lines)
                return (
                    CoverageResult(
                        target_file=task.target_file,
                        lines_total=1,
                        lines_covered=1,
                        line_coverage_pct=100.0,
                        covered_lines=[2],
                        source_tool="lcov",
                    ),
                    True,
                )

            ktap = (
                "KTAP version 1\n1..1\n    # Subtest: rtc\n    1..1\n"
                "        ok 1 case1\n    # Totals: pass:1 fail:0 skip:0 total:1\n"
                "ok 1 rtc\n=== GCOV_EXPORT_DONE count=1 ===\n"
            )
            ev = evaluate_kernel_candidate(
                RTC_TASK,
                "/* test */",
                kernel_dir,
                build_dir,
                subtract_boot_baseline=True,
                collect_coverage=True,
                run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(
                    cmd, 0, stdout="ok\n" if cmd[0] == "make" else ktap
                ),
                extract_coverage_fn=spy_cov,
            )
            self.assertTrue(ev.is_verified_pass)
            self.assertEqual(seen_baselines, [[1]])

            # 3. CLI prepare returns exit code 1 when baseline capture fails, 0 on success
            with mock.patch(
                "src.benchmark.evaluate_kunit.prepare_environment",
                return_value={
                    "boot_baseline_valid": False,
                    "boot_baseline_status": "capture_failed",
                },
            ), contextlib.redirect_stdout(io.StringIO()):
                rc_fail = evaluate_kunit.main(
                    ["prepare", "--kernel-dir", str(kernel_dir), "--build-dir", str(build_dir)]
                )
            self.assertEqual(rc_fail, 1)

            with mock.patch(
                "src.benchmark.evaluate_kunit.prepare_environment",
                return_value={
                    "boot_baseline_valid": True,
                    "boot_baseline_status": "captured",
                },
            ), contextlib.redirect_stdout(io.StringIO()):
                rc_ok = evaluate_kunit.main(
                    ["prepare", "--kernel-dir", str(kernel_dir), "--build-dir", str(build_dir)]
                )
            self.assertEqual(rc_ok, 0)

    def test_bench2_kunitconfig_excludes_linux_6_12_unresolvable_symbols(self) -> None:
        cfg_lines = {
            line.strip()
            for line in (REPO_ROOT / "configs/v1_1_bench2.kunitconfig")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        self.assertIn("CONFIG_KUNIT=y", cfg_lines)
        self.assertIn("CONFIG_KUNIT_ALL_TESTS=n", cfg_lines)
        self.assertIn("CONFIG_I2C=y", cfg_lines)
        # Caught on real Linux 6.12 `kunit.py config`: non-existent/unvisible or promptless symbols
        self.assertNotIn("CONFIG_HID_KUNIT_TEST=n", cfg_lines)
        self.assertNotIn("CONFIG_IIO_KUNIT_TEST=n", cfg_lines)
        self.assertNotIn("CONFIG_I2C_SMBUS=y", cfg_lines)


class TestS7RecheckRegressions(unittest.TestCase):
    """Formal regression tests for the two Codex S7_RECHECK.md P1 defects & multi-suite Totals."""

    def _eval_with_log(self, log: str) -> EvalResult:
        def fake_cmd(cmd, **kwargs):
            del kwargs
            stdout = log if cmd[0] == "qemu-system-x86_64" else "ok\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout)

        with tempfile.TemporaryDirectory() as tmp:
            kernel_dir, build_dir = _setup_minimal_eval_workspace(Path(tmp), RTC_TASK)
            return evaluate_kernel_candidate(
                RTC_TASK,
                "/* fixture */",
                kernel_dir,
                build_dir,
                collect_coverage=False,
                run_cmd=fake_cmd,
            )

    def test_summary_only_cross_consistency_evaluator_and_scoring(self) -> None:
        clean_control = EvalResult(
            task_id=RTC_TASK.task_id,
            target_file=RTC_TASK.target_file,
            compiled=True,
            kunit_passed=True,
            tests_run=1,
            tests_passed=1,
            execution_status="completed",
            test_status="passed",
            outcome_reason="passed",
            coverage_status="not_requested",
            ktap_completed=True,
            qemu_returncode=0,
        )

        # 1. Consistent summary-only logs (including identical duplicates & legal skip Ran forms)
        consistent_logs = {
            "matching_pass": (
                "KTAP version 1\n"
                "# Totals: pass:1 fail:0 skip:0 total:1\n"
                "Testing complete. Ran 1 tests: passed:1, failed:0\n"
            ),
            "duplicate_identical_totals_matching_legacy": (
                "KTAP version 1\n"
                "# Totals: pass:1 fail:0 skip:0 total:1\n"
                "# Totals: pass:1 fail:0 skip:0 total:1\n"
                "Testing complete. Ran 1 tests: passed:1, failed:0\n"
            ),
            "legal_skip_ran_excludes_skip": (
                "KTAP version 1\n"
                "# Totals: pass:2 fail:0 skip:1 total:3\n"
                "Testing complete. Ran 2 tests: passed: 2, skipped: 1\n"
            ),
            "legal_skip_ran_includes_skip": (
                "KTAP version 1\n"
                "# Totals: pass:2 fail:0 skip:1 total:3\n"
                "Testing complete. Ran 3 tests: passed: 2, skipped: 1\n"
            ),
            "legacy_single_summary_only": (
                "[13:09:38] Testing complete. Ran 9 tests: passed: 9, skipped: 4\n"
            ),
        }
        for label, log in consistent_logs.items():
            with self.subTest(consistent=label):
                ev = self._eval_with_log(log)
                self.assertTrue(ev.is_verified_pass, f"{label} became {ev.outcome_reason}")
                self.assertEqual(ev.outcome_reason, "passed")
                self.assertEqual(ev.plan_mismatches, [])

        # 2. Contradictory or arithmetically impossible summary-only logs must NEVER pass
        #    AND must be classified as `inconclusive` (never fabricating a mutation kill).
        conflicting_logs = {
            "totals_fail_vs_legacy_pass": (
                "KTAP version 1\n"
                "# Totals: pass:0 fail:1 skip:0 total:1\n"
                "Testing complete. Ran 1 tests: passed:1, failed:0\n"
            ),
            "totals_impossible_total_vs_legacy_pass": (
                "KTAP version 1\n"
                "# Totals: pass:1 fail:0 skip:0 total:3\n"
                "Testing complete. Ran 1 tests: passed:1, failed:0\n"
            ),
            "totals_pass_vs_legacy_fail": (
                "KTAP version 1\n"
                "# Totals: pass:1 fail:0 skip:0 total:1\n"
                "Testing complete. Ran 1 tests: passed:0, failed:1\n"
            ),
            "conflicting_duplicate_totals_with_legacy_pass": (
                "KTAP version 1\n"
                "# Totals: pass:1 fail:0 skip:0 total:1\n"
                "# Totals: pass:0 fail:1 skip:0 total:1\n"
                "Testing complete. Ran 1 tests: passed:1, failed:0\n"
            ),
            "suite_summary_fail_vs_legacy_pass": (
                "KTAP version 1\n"
                "# demo_suite: pass:0 fail:1 skip:0 total:1\n"
                "Testing complete. Ran 1 tests: passed:1, failed:0\n"
            ),
            "totals_vs_suite_summary_conflict": (
                "KTAP version 1\n"
                "# demo_suite: pass:0 fail:1 skip:0 total:1\n"
                "# Totals: pass:1 fail:0 skip:0 total:1\n"
            ),
        }
        for label, log in conflicting_logs.items():
            with self.subTest(conflicting=label):
                ev = self._eval_with_log(log)
                self.assertFalse(ev.kunit_passed, f"{label} should not pass")
                self.assertFalse(ev.is_verified_pass, f"{label} should not verify pass")
                self.assertEqual(ev.outcome_reason, "incomplete_test_run")
                self.assertEqual(ev.test_status, "incomplete")
                self.assertEqual(ev.tests_failed, 0)
                self.assertTrue(
                    len(ev.plan_mismatches) >= 1,
                    f"{label} must preserve a traceable conflict reason",
                )
                verdict = classify_fault_detection(clean_control, ev)
                self.assertEqual(verdict.status, "inconclusive")
                self.assertFalse(verdict.counts_as_valid)

        # 3. Consistent summary-only failure (no contradiction) still fails explicitly
        consistent_fail = self._eval_with_log(
            "KTAP version 1\n"
            "# Totals: pass:0 fail:1 skip:0 total:1\n"
            "Testing complete. Ran 1 tests: passed:0, failed:1\n"
        )
        self.assertFalse(consistent_fail.is_verified_pass)
        self.assertEqual(consistent_fail.tests_failed, 1)
        self.assertEqual(consistent_fail.outcome_reason, "assertion_failed")

    def test_real_linux_6_12_multi_suite_unindented_totals_attribution(self) -> None:
        # Mirrors upstream Linux 6.12 `lib/kunit/test.c` `kunit_print_suite_stats()`:
        # suites with >1 tests emit `# <suite>:` and `# Totals:` at indent 0 right BEFORE
        # `ok <N> <suite>`, while 1-test suites omit stats when stats_enabled=1.
        rtc_plus_clk = (
            "KTAP version 1\n"
            "1..2\n"
            "    KTAP version 1\n"
            "    # Subtest: agent_rtc_smoke\n"
            "    # module: agent_test\n"
            "    1..3\n"
            "    ok 1 agent_rtc_month_and_year_days_test\n"
            "    ok 2 agent_rtc_valid_tm_test\n"
            "    ok 3 agent_rtc_time64_roundtrip_test\n"
            "# agent_rtc_smoke: pass:3 fail:0 skip:0 total:3\n"
            "# Totals: pass:3 fail:0 skip:0 total:3\n"
            "ok 1 agent_rtc_smoke\n"
            "    KTAP version 1\n"
            "    # Subtest: agent_kunit_clk_gate_inline\n"
            "    # module: clk_gate\n"
            "    1..1\n"
            "    ok 1 agent_kunit_static_clk_gate_endisable_test\n"
            "ok 2 agent_kunit_clk_gate_inline\n"
        )
        ev_rtc_clk = self._eval_with_log(rtc_plus_clk)
        self.assertTrue(ev_rtc_clk.is_verified_pass, f"mismatches={ev_rtc_clk.plan_mismatches}")
        self.assertEqual(ev_rtc_clk.suites_planned, 2)
        self.assertEqual(ev_rtc_clk.suites_completed, 2)
        self.assertEqual(ev_rtc_clk.tests_planned, 4)
        self.assertEqual(ev_rtc_clk.tests_run, 4)
        self.assertEqual(ev_rtc_clk.tests_passed, 4)
        self.assertEqual(ev_rtc_clk.plan_mismatches, [])

        # Two multi-case suites each emitting unindented per-suite `# Totals:` before `ok N`
        two_multi_suites = (
            "KTAP version 1\n"
            "1..2\n"
            "    KTAP version 1\n"
            "    # Subtest: suite_a\n"
            "    1..3\n"
            "    ok 1 a1\n"
            "    ok 2 a2\n"
            "    ok 3 a3\n"
            "# suite_a: pass:3 fail:0 skip:0 total:3\n"
            "# Totals: pass:3 fail:0 skip:0 total:3\n"
            "ok 1 suite_a\n"
            "    KTAP version 1\n"
            "    # Subtest: suite_b\n"
            "    1..2\n"
            "    ok 1 b1\n"
            "    ok 2 b2\n"
            "# suite_b: pass:2 fail:0 skip:0 total:2\n"
            "# Totals: pass:2 fail:0 skip:0 total:2\n"
            "ok 2 suite_b\n"
        )
        ev_two = self._eval_with_log(two_multi_suites)
        self.assertTrue(ev_two.is_verified_pass, f"mismatches={ev_two.plan_mismatches}")
        self.assertEqual(ev_two.tests_run, 5)
        self.assertEqual(ev_two.tests_passed, 5)

        # Corrupted per-suite unindented `# Totals:` inside suite_a must STILL be rejected!
        bad_suite_totals = rtc_plus_clk.replace(
            "# Totals: pass:3 fail:0 skip:0 total:3",
            "# Totals: pass:2 fail:1 skip:0 total:3",
        )
        ev_bad = self._eval_with_log(bad_suite_totals)
        self.assertFalse(ev_bad.is_verified_pass)
        self.assertIn("agent_rtc_smoke", ev_bad.incomplete_suites)
        self.assertTrue(len(ev_bad.plan_mismatches) >= 1)

    def test_boot_baseline_rejects_missing_or_unparseable_exports_and_preserves_old(self) -> None:
        self.assertEqual(
            parse_gcov_export_marker("boot\n=== GCOV_EXPORT_DONE count=0 ===\n"),
            (True, 0),
        )
        self.assertEqual(
            parse_gcov_export_marker("boot\n=== GCOV_EXPORT_DONE count=40 ===\n"),
            (True, 40),
        )
        self.assertEqual(parse_gcov_export_marker("no marker\n"), (False, None))

        # 1. Both count=0 and count=1 with NO .gcda files reaching gcov_dir must fail,
        #    preserve preexisting baseline bytes, invalidate manifest, block silent reuse,
        #    and make CLI `prepare` exit with code 1.
        for reported_count in (0, 1):
            with self.subTest(reported_count=reported_count):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    initial, kernel_dir, build_dir = TestS7BootBaselineValidation()._run_prepare(
                        root, boot_covered_lines=[1]
                    )
                    baseline_path = build_dir / "boot_baseline_coverage.json"
                    original_bytes = baseline_path.read_bytes()
                    self.assertTrue(initial["boot_baseline_valid"])
                    self.assertEqual(json.loads(original_bytes), {RTC_TASK.task_id: [1]})

                    def run_no_files(cmd, **kwargs):
                        del kwargs
                        stdout = (
                            f"=== GCOV_EXPORT_DONE count={reported_count} ===\n"
                            if cmd[0] == "qemu-system-x86_64"
                            else "ok\n"
                        )
                        return subprocess.CompletedProcess(cmd, 0, stdout=stdout)

                    def fake_initramfs(path: Path) -> Path:
                        path.write_bytes(b"fixture")
                        return path

                    with contextlib.redirect_stdout(io.StringIO()):
                        summary = prepare_kernel_environment(
                            kernel_dir,
                            build_dir,
                            root / "base.kunitconfig",
                            [RTC_TASK],
                            jobs=1,
                            capture_baseline=True,
                            run_cmd=run_no_files,
                            build_initramfs_fn=fake_initramfs,
                        )
                    self.assertFalse(summary["boot_baseline_valid"])
                    self.assertFalse(summary["boot_baseline_gcov_ok"])
                    self.assertEqual(summary["boot_baseline_status"], "capture_failed")
                    self.assertTrue(summary["boot_baseline_preserved_existing"])
                    self.assertEqual(summary["boot_baseline_verified_targets"], [])
                    self.assertEqual(summary["boot_baseline_missing_targets"], [RTC_TASK.task_id])
                    self.assertEqual(summary["boot_baseline_exported_gcda_count"], 0)
                    self.assertEqual(summary["boot_baseline_reported_export_count"], reported_count)
                    self.assertEqual(baseline_path.read_bytes(), original_bytes)

                    manifest = json.loads(
                        (build_dir / "prepare_manifest.json").read_text(encoding="utf-8")
                    )
                    self.assertFalse(manifest["boot_baseline_valid"])
                    self.assertEqual(manifest["boot_baseline_status"], "capture_failed")
                    self.assertIsNone(manifest["boot_baseline_sha256"])
                    self.assertEqual(manifest["boot_baseline_missing_targets"], [RTC_TASK.task_id])

                    # Production checkpoint refuses silent reuse of invalidated baseline
                    cfg = build_generation_checkpoint_config(
                        mode="baseline",
                        task=RTC_TASK,
                        llm=MockLLMClient(["/* code */"]),
                        kernel_dir=kernel_dir,
                        build_dir=build_dir,
                        evaluator_fn=None,
                    )
                    self.assertFalse(cfg.reusable)

                    # End-to-end CLI `prepare` returns exit code 1 when no target coverage arrives
                    tasks_jsonl = root / "one_task.jsonl"
                    tasks_jsonl.write_text(
                        json.dumps(
                            {
                                "task_id": RTC_TASK.task_id,
                                "tier": RTC_TASK.tier,
                                "subsystem": RTC_TASK.subsystem,
                                "target_file": RTC_TASK.target_file,
                                "target_obj": RTC_TASK.target_obj,
                                "source_lines": RTC_TASK.source_lines,
                                "headers": RTC_TASK.headers,
                                "target_functions": RTC_TASK.target_functions,
                            }
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    with mock.patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=run_no_files), \
                         mock.patch("src.benchmark.evaluate_kunit.build_gcov_initramfs", side_effect=fake_initramfs), \
                         contextlib.redirect_stdout(io.StringIO()):
                        cli_rc = evaluate_kunit.main(
                            [
                                "prepare",
                                "--kernel-dir",
                                str(kernel_dir),
                                "--build-dir",
                                str(build_dir),
                                "--base-config",
                                str(root / "base.kunitconfig"),
                                "--tasks",
                                str(tasks_jsonl),
                                "--jobs",
                                "1",
                            ]
                        )
                    self.assertEqual(cli_rc, 1)
                    self.assertEqual(baseline_path.read_bytes(), original_bytes)

        # 2. Exported .gcda present but unparseable (lines_total=0) also fails capture
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, kernel_dir, build_dir = TestS7BootBaselineValidation()._run_prepare(
                root, boot_covered_lines=[1]
            )
            baseline_path = build_dir / "boot_baseline_coverage.json"
            original_bytes = baseline_path.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                summary_unparsed = prepare_kernel_environment(
                    kernel_dir,
                    build_dir,
                    root / "base.kunitconfig",
                    [RTC_TASK],
                    jobs=1,
                    capture_baseline=True,
                    run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="=== GCOV_EXPORT_DONE count=1 ===\n"
                        if cmd[0] == "qemu-system-x86_64"
                        else "ok\n",
                    ),
                    build_initramfs_fn=lambda p: (p.write_bytes(b"fixture") or p),
                    extract_coverage_fn=lambda *a, **kw: (
                        CoverageResult(target_file=RTC_TASK.target_file, lines_total=0),
                        True,
                    ),
                )
            self.assertFalse(summary_unparsed["boot_baseline_valid"])
            self.assertEqual(summary_unparsed["boot_baseline_status"], "capture_failed")
            self.assertEqual(baseline_path.read_bytes(), original_bytes)

        # 3. Partial target coverage records missing targets and refuses to treat unknown as zero hits
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kernel_dir, build_dir = _setup_minimal_eval_workspace(root, RTC_TASK)
            clk_drv = kernel_dir / CLK_GATE_TASK.target_file
            clk_drv.parent.mkdir(parents=True, exist_ok=True)
            clk_drv.write_text("int clk_gate_demo(void) { return 0; }\n", encoding="utf-8")
            (clk_drv.parent / "Makefile").write_text("obj-y += clk-gate.o\n", encoding="utf-8")
            base_cfg = root / "base.kunitconfig"
            base_cfg.write_text("CONFIG_KUNIT=y\n", encoding="utf-8")

            def partial_extract(kdir, bdir, gdir, task, baseline_lines=None, target_function_spans=None):
                del kdir, bdir, gdir, baseline_lines, target_function_spans
                if task.task_id == RTC_TASK.task_id:
                    return (
                        CoverageResult(
                            target_file=task.target_file,
                            lines_total=5,
                            lines_covered=1,
                            covered_lines=[1],
                            source_tool="lcov",
                        ),
                        True,
                    )
                return CoverageResult(target_file=task.target_file), False

            with contextlib.redirect_stdout(io.StringIO()):
                part_summary = prepare_kernel_environment(
                    kernel_dir,
                    build_dir,
                    base_cfg,
                    [RTC_TASK, CLK_GATE_TASK],
                    jobs=1,
                    capture_baseline=True,
                    run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="=== GCOV_EXPORT_DONE count=1 ===\n"
                        if cmd[0] == "qemu-system-x86_64"
                        else "ok\n",
                    ),
                    build_initramfs_fn=lambda p: (p.write_bytes(b"fixture") or p),
                    extract_coverage_fn=partial_extract,
                )
            self.assertTrue(part_summary["boot_baseline_valid"])
            self.assertEqual(part_summary["boot_baseline_status"], "captured_partial")
            self.assertEqual(part_summary["boot_baseline_verified_targets"], [RTC_TASK.task_id])
            self.assertEqual(part_summary["boot_baseline_missing_targets"], [CLK_GATE_TASK.task_id])

            # Evaluating the missing target notes unknown baseline rather than silently assuming 0 hits
            ktap = (
                "KTAP version 1\n1..1\n    # Subtest: clk\n    1..1\n"
                "        ok 1 case1\n    # Totals: pass:1 fail:0 skip:0 total:1\n"
                "ok 1 clk\n=== GCOV_EXPORT_DONE count=1 ===\n"
            )
            seen_baselines: list[object] = []

            def spy_cov(
                kernel_dir,
                build_dir,
                gcov_export_dir,
                task,
                baseline_lines=None,
                target_function_spans=None,
            ):
                del kernel_dir, build_dir, gcov_export_dir, target_function_spans
                seen_baselines.append(baseline_lines)
                return (
                    CoverageResult(
                        target_file=task.target_file,
                        lines_total=1,
                        lines_covered=1,
                        line_coverage_pct=100.0,
                        covered_lines=[1],
                        source_tool="lcov",
                    ),
                    True,
                )

            ev_missing = evaluate_kernel_candidate(
                CLK_GATE_TASK,
                "/* test */",
                kernel_dir,
                build_dir,
                subtract_boot_baseline=True,
                collect_coverage=True,
                run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(
                    cmd, 0, stdout="ok\n" if cmd[0] == "make" else ktap
                ),
                extract_coverage_fn=spy_cov,
            )
            self.assertEqual(seen_baselines, [None])
            self.assertTrue(any("not verified zero hits" in n for n in ev_missing.notes))

            # Checkpoint config treats missing target as non-reusable while verified target stays reusable
            cfg_missing = build_generation_checkpoint_config(
                mode="baseline",
                task=CLK_GATE_TASK,
                llm=MockLLMClient(["/* code */"]),
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                evaluator_fn=None,
            )
            self.assertFalse(cfg_missing.reusable)
            self.assertTrue(
                any(CLK_GATE_TASK.task_id in r for r in cfg_missing.non_reusable_reasons)
            )

            cfg_verified = build_generation_checkpoint_config(
                mode="baseline",
                task=RTC_TASK,
                llm=MockLLMClient(["/* code */"]),
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                evaluator_fn=None,
            )
            self.assertTrue(cfg_verified.reusable)


if __name__ == "__main__":
    unittest.main()
