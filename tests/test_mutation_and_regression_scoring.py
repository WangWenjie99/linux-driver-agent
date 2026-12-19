"""Offline unit tests for S2B unified fault-detection evidence and scoring rules."""

from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

from src.agent.llm_client import MockLLMClient
from src.agent.loop import TaskRunResult, run_agent_on_task
from src.benchmark.checkpoints import (
    SCORING_PROTOCOL_VERSION,
    CheckpointConflictError,
    build_generation_checkpoint_config,
    build_mutation_checkpoint_config,
    read_and_verify_suite_file,
    read_mutation_report_readonly,
)
from src.benchmark.evaluate_kunit import EvalResult, evaluate_candidate
from src.benchmark.mutation_eval import (
    TaskMutationResult,
    _aggregate_mutation_summary,
    evaluate_task_mutations,
    probe_dev_mutants,
    render_mutation_markdown,
    run_mutation_benchmark,
)
from src.benchmark.regression_eval import (
    RegressionCase,
    evaluate_real_bug_regression,
    run_regression_benchmark,
)
from src.benchmark.tasks import KUnitTask
from src.evaluation.scoring import (
    SCORING_RULES_VERSION,
    aggregate_mutation_benchmark,
    assess_control_eval,
    classify_fault_detection,
    compute_score_pct,
    format_score_pct,
    inspect_legacy_mutation_report,
    mean_optional_scores,
    score_sort_key,
)
from src.tools.kernel_tools import KernelToolBox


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

UNMUTABLE_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
static int noop_helper(void)
{
\t/* No mutable operators or errno returns */
\treturn 0;
}
"""

# Frozen read-only legacy v1.0/v1.2 mutation_report.json sample (must never be recalculated in place)
LEGACY_MUTATION_REPORT_SAMPLE: Dict[str, Any] = {
    "meta": {
        "timestamp": "2026-12-15T18:17:43.584667+00:00",
        "suites": ["baseline", "agent_v3"],
        "max_mutants": 5,
    },
    "summary": {
        "baseline": {
            "tasks_evaluated": 2,
            "unmutated_passing_tasks": 1,
            "mutants_killed": 0,
            "mutants_survived": 0,
            "valid_mutants_on_passing_tasks": 0,
            "total_benchmark_mutants": 5,
            "mutation_score_on_passing_pct": 0.0,
            "avg_task_mutation_score_pct": 0.0,
            "end_to_end_bug_catch_rate_pct": 0.0,
        },
        "agent_v3": {
            "tasks_evaluated": 2,
            "unmutated_passing_tasks": 2,
            "mutants_killed": 4,
            "mutants_survived": 1,
            "valid_mutants_on_passing_tasks": 5,
            "total_benchmark_mutants": 5,
            "mutation_score_on_passing_pct": 80.0,
            "avg_task_mutation_score_pct": 80.0,
            "end_to_end_bug_catch_rate_pct": 80.0,
        },
    },
    "task_results": [
        {
            "task_id": "p1_easy_rational",
            "tier": "easy",
            "target_file": "lib/math/rational.c",
            "mutants_generated": [
                {
                    "mutant_id": "p1_easy_rational_L60_equality_flip",
                    "task_id": "p1_easy_rational",
                    "target_file": "lib/math/rational.c",
                    "line_no": 60,
                    "operator": "EQUALITY_FLIP",
                    "enclosing_function": "rational_best_approximation",
                    "original_line": "if (d == 0)",
                    "mutated_line": "if (d != 0)",
                    "in_target_function": True,
                }
            ],
            "suite_results": {
                "baseline": {
                    "unmutated_passed": True,
                    "unmutated_tests_passed": 1,
                    "unmutated_tests_run": 1,
                    "killed": 0,
                    "survived": 0,
                    "uncompilable": 1,
                    "valid_mutants": 0,
                    "mutation_score_pct": 0.0,
                    "outcomes": [
                        {
                            "mutant_id": "p1_easy_rational_L60_equality_flip",
                            "operator": "EQUALITY_FLIP",
                            "line_no": 60,
                            "enclosing_function": "rational_best_approximation",
                            "status": "uncompilable",
                            "detail": "compile error",
                            "elapsed_seconds": 1.0,
                        }
                    ],
                },
                "agent_v3": {
                    "unmutated_passed": True,
                    "unmutated_tests_passed": 3,
                    "unmutated_tests_run": 3,
                    "killed": 1,
                    "survived": 0,
                    "uncompilable": 0,
                    "valid_mutants": 1,
                    "mutation_score_pct": 100.0,
                    "outcomes": [
                        {
                            "mutant_id": "p1_easy_rational_L60_equality_flip",
                            "operator": "EQUALITY_FLIP",
                            "line_no": 60,
                            "enclosing_function": "rational_best_approximation",
                            "status": "killed",
                            "detail": "killed by failed cases: rational_exact_fit",
                            "elapsed_seconds": 1.2,
                        }
                    ],
                },
            },
        }
    ],
}


def _make_sample_task(
    task_id: str = "v12_test_drv",
    target_file: str = "drivers/hwmon/rich_drv.c",
    target_obj: str = "drivers/hwmon/rich_drv.o",
    mode: str = "in_file_include",
) -> KUnitTask:
    return KUnitTask(
        task_id=task_id,
        tier="hard",
        subsystem="drivers/hwmon",
        target_file=target_file,
        target_obj=target_obj,
        source_lines=len(SAMPLE_DRIVER_C.splitlines()),
        headers=["linux/err.h"],
        target_functions=["drv_alloc_check", "drv_validate_range"],
        integration_mode=mode,
    )


def _verified_pass(task: KUnitTask) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=True,
        tests_run=2,
        tests_passed=2,
        tests_failed=0,
        line_coverage_pct=90.0,
        lines_covered=18,
        lines_total=20,
        target_line_coverage_pct=90.0,
        target_lines_covered=18,
        target_lines_total=20,
        execution_status="completed",
        test_status="passed",
        outcome_reason="passed",
        coverage_status="available",
        ktap_completed=True,
    )


def _eval_uncompilable(task: KUnitTask) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=False,
        kunit_passed=False,
        gcc_errors=["drivers/hwmon/rich_drv.c:11:2: error: syntax error"],
        execution_status="not_run",
        test_status="not_run",
        outcome_reason="compile_failed",
        coverage_status="not_requested",
    )


def _eval_assertion_failed(task: KUnitTask) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=False,
        tests_run=2,
        tests_passed=1,
        tests_failed=1,
        failed_cases=["test_boundary_limit"],
        execution_status="completed",
        test_status="assertion_failed",
        outcome_reason="assertion_failed",
        coverage_status="not_requested",
        ktap_completed=True,
    )


def _eval_kernel_panic(task: KUnitTask, *, timed_out: bool = False) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=False,
        tests_run=0,
        tests_passed=0,
        tests_failed=0,
        kernel_panic=True,
        panic_lines=["BUG: kernel NULL pointer dereference, address: 0000000000000000"],
        execution_status="timed_out" if timed_out else "completed",
        test_status="kernel_panic",
        outcome_reason="kernel_panic",
        coverage_status="not_requested",
        qemu_timed_out=timed_out,
        ktap_completed=False,
    )


def _eval_sanitizer_error(task: KUnitTask) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=False,
        tests_run=1,
        tests_passed=1,
        tests_failed=0,
        kernel_panic=False,
        sanitizer_error=True,
        sanitizer_lines=["BUG: KASAN: slab-out-of-bounds in drv_alloc_check+0x12/0x40"],
        execution_status="completed",
        test_status="sanitizer_error",
        outcome_reason="sanitizer_error",
        coverage_status="not_requested",
        ktap_completed=True,
    )


def _eval_timeout_no_evidence(task: KUnitTask) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=False,
        tests_run=0,
        tests_passed=0,
        tests_failed=0,
        kernel_panic=False,
        sanitizer_error=False,
        execution_status="timed_out",
        test_status="timed_out",
        outcome_reason="timed_out",
        coverage_status="not_requested",
        qemu_timed_out=True,
        ktap_completed=False,
    )


class TestS2BPureScoringModule(unittest.TestCase):
    def test_scoring_module_is_pure_stdlib_without_io_or_upper_imports(self) -> None:
        scoring_path = Path(__file__).resolve().parents[1] / "src" / "evaluation" / "scoring.py"
        tree = ast.parse(scoring_path.read_text(encoding="utf-8"))
        forbidden = {
            "os",
            "pathlib",
            "subprocess",
            "io",
            "shutil",
            "tempfile",
            "src.benchmark",
            "src.agent",
            "src.tools",
        }
        imported: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        for mod in imported:
            for bad in forbidden:
                self.assertFalse(
                    mod == bad or mod.startswith(bad + "."),
                    f"src/evaluation/scoring.py must stay pure and I/O-free; unexpected import '{mod}'",
                )

    def test_evidence_classification_table_and_combined_anomaly_preservation(self) -> None:
        task = _make_sample_task()
        ctrl_ok = _verified_pass(task)

        # 1. Invalid control runs (compile fail, timeout, incomplete, all skipped, 0 tests, panic, sanitizer)
        bad_controls = [
            ("compile_failed", _eval_uncompilable(task)),
            ("timed_out", _eval_timeout_no_evidence(task)),
            ("kernel_panic", _eval_kernel_panic(task)),
            ("sanitizer_error", _eval_sanitizer_error(task)),
            ("assertion_failed", _eval_assertion_failed(task)),
            (
                "incomplete_test_run",
                EvalResult(
                    task.task_id,
                    task.target_file,
                    True,
                    False,
                    tests_run=1,
                    tests_passed=1,
                    tests_planned=2,
                    execution_status="completed",
                    test_status="incomplete",
                    outcome_reason="incomplete_test_run",
                    ktap_completed=False,
                    incomplete_suites=["s"],
                ),
            ),
            (
                "all_skipped",
                EvalResult(
                    task.task_id,
                    task.target_file,
                    True,
                    False,
                    tests_run=2,
                    tests_passed=0,
                    tests_skipped=2,
                    execution_status="completed",
                    test_status="all_skipped",
                    outcome_reason="all_skipped",
                    ktap_completed=True,
                ),
            ),
            (
                "no_tests_run",
                EvalResult(
                    task.task_id,
                    task.target_file,
                    True,
                    False,
                    tests_run=0,
                    tests_passed=0,
                    execution_status="completed",
                    test_status="no_tests_run",
                    outcome_reason="no_tests_run",
                    ktap_completed=True,
                ),
            ),
        ]
        for expected_code, bad_ctrl in bad_controls:
            with self.subTest(bad_control=expected_code):
                ca = assess_control_eval(bad_ctrl)
                self.assertFalse(ca.valid)
                self.assertEqual(ca.reason_code, expected_code)
                v = classify_fault_detection(bad_ctrl, _eval_assertion_failed(task))
                self.assertEqual(v.status, "control_failed")
                self.assertEqual(v.to_regression_status(), "failed_on_fixed")
                self.assertFalse(v.counts_as_valid)
                self.assertFalse(v.control_passed)

        # 2. Missing control without explicit assumption is rejected
        v_missing = classify_fault_detection(None, _eval_assertion_failed(task))
        self.assertEqual(v_missing.status, "control_failed")
        self.assertFalse(v_missing.counts_as_valid)

        # 3. Uncompilable variant
        v_uncomp = classify_fault_detection(ctrl_ok, _eval_uncompilable(task))
        self.assertEqual(v_uncomp.status, "uncompilable")
        self.assertEqual(v_uncomp.to_regression_status(), "buggy_uncompilable")
        self.assertFalse(v_uncomp.counts_as_valid)
        self.assertEqual(v_uncomp.exclusion_reason, "uncompilable")

        # 4. Inconclusive variants without explicit failure evidence
        inconclusive_cases = [
            ("timed_out", _eval_timeout_no_evidence(task)),
            (
                "nonzero_exit",
                EvalResult(
                    task.task_id,
                    task.target_file,
                    True,
                    False,
                    tests_run=2,
                    tests_passed=2,
                    execution_status="nonzero_exit",
                    test_status="nonzero_exit",
                    outcome_reason="nonzero_exit",
                    qemu_returncode=137,
                    ktap_completed=True,
                ),
            ),
            (
                "incomplete_ktap",
                EvalResult(
                    task.task_id,
                    task.target_file,
                    True,
                    False,
                    tests_run=1,
                    tests_passed=1,
                    tests_planned=2,
                    execution_status="completed",
                    test_status="incomplete",
                    outcome_reason="incomplete_test_run",
                    ktap_completed=False,
                    incomplete_suites=["s"],
                ),
            ),
            (
                "all_skipped",
                EvalResult(
                    task.task_id,
                    task.target_file,
                    True,
                    False,
                    tests_run=2,
                    tests_passed=0,
                    tests_skipped=2,
                    execution_status="completed",
                    test_status="all_skipped",
                    outcome_reason="all_skipped",
                    ktap_completed=True,
                ),
            ),
            (
                "no_tests_run",
                EvalResult(
                    task.task_id,
                    task.target_file,
                    True,
                    False,
                    tests_run=0,
                    tests_passed=0,
                    execution_status="completed",
                    test_status="no_tests_run",
                    outcome_reason="no_tests_run",
                    ktap_completed=True,
                ),
            ),
        ]
        for expected_excl, inc_ev in inconclusive_cases:
            with self.subTest(inconclusive_kind=expected_excl):
                v = classify_fault_detection(ctrl_ok, inc_ev)
                self.assertEqual(v.status, "inconclusive")
                self.assertEqual(v.to_regression_status(), "inconclusive")
                self.assertFalse(v.counts_as_valid)
                self.assertEqual(v.exclusion_reason, expected_excl)
                self.assertIsNone(v.evidence_type)

        # 5. Distinct explicit fault evidence types (assertion, panic, sanitizer)
        v_assert = classify_fault_detection(ctrl_ok, _eval_assertion_failed(task))
        self.assertEqual(v_assert.status, "killed")
        self.assertEqual(v_assert.to_regression_status(), "caught")
        self.assertTrue(v_assert.counts_as_valid)
        self.assertEqual(v_assert.evidence_type, "assertion_failed")
        self.assertEqual(v_assert.evidence_types, ("assertion_failed",))
        self.assertEqual(v_assert.anomalies, ())

        v_panic = classify_fault_detection(ctrl_ok, _eval_kernel_panic(task, timed_out=True))
        self.assertEqual(v_panic.status, "killed")
        self.assertEqual(v_panic.to_regression_status(), "caught")
        self.assertTrue(v_panic.counts_as_valid)
        self.assertEqual(v_panic.evidence_type, "kernel_panic")
        self.assertIn("timed_out", v_panic.anomalies)
        self.assertIn("timed_out", v_panic.reason)

        v_san = classify_fault_detection(ctrl_ok, _eval_sanitizer_error(task))
        self.assertEqual(v_san.status, "killed")
        self.assertEqual(v_san.evidence_type, "sanitizer_error")
        self.assertTrue(v_san.counts_as_valid)

        # 6. Anomaly + explicit assertion failure simultaneously: BOTH preserved
        assert_and_timeout = EvalResult(
            task.task_id,
            task.target_file,
            True,
            False,
            tests_run=1,
            tests_passed=0,
            tests_failed=1,
            failed_cases=["test_overflow"],
            execution_status="timed_out",
            test_status="assertion_failed",
            outcome_reason="timed_out",
            qemu_timed_out=True,
            ktap_completed=False,
        )
        v_both = classify_fault_detection(ctrl_ok, assert_and_timeout)
        self.assertEqual(v_both.status, "killed")
        self.assertTrue(v_both.counts_as_valid)
        self.assertEqual(v_both.evidence_type, "assertion_failed")
        self.assertIn("timed_out", v_both.anomalies)
        self.assertIn("incomplete_ktap", v_both.anomalies)

        # 7. Clean pass -> survived / missed
        v_surv = classify_fault_detection(ctrl_ok, _verified_pass(task))
        self.assertEqual(v_surv.status, "survived")
        self.assertEqual(v_surv.to_regression_status(), "missed")
        self.assertTrue(v_surv.counts_as_valid)
        self.assertIsNone(v_surv.evidence_type)
        self.assertEqual(v_surv.anomalies, ())

    def test_none_safe_formatting_sorting_and_averaging(self) -> None:
        self.assertIsNone(compute_score_pct(0, 0))
        self.assertEqual(compute_score_pct(2, 3), 66.67)
        self.assertEqual(compute_score_pct(2, 5), 40.0)
        self.assertEqual(format_score_pct(None), "N/A")
        self.assertEqual(format_score_pct(66.67), "66.67%")
        self.assertEqual(
            sorted([None, 50.0, None, 100.0, 0.0], key=score_sort_key),
            [None, None, 0.0, 50.0, 100.0],
        )
        self.assertIsNone(mean_optional_scores([None, None]))
        self.assertEqual(mean_optional_scores([None, 50.0, 100.0]), 75.0)


class TestS2BConsistencyHandCalcAndLegacyCompat(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir()
        (self.build_dir / "gcov_initramfs.cpio.gz").write_bytes(b"fake-initramfs")
        self.task = _make_sample_task()
        self.driver = self.kernel_dir / self.task.target_file
        self.driver.parent.mkdir(parents=True)
        self.driver.write_text(SAMPLE_DRIVER_C, encoding="utf-8")
        slot = self.kernel_dir / "drivers" / "kunit_agent_slot" / "agent_test.c"
        slot.parent.mkdir(parents=True)
        slot.write_text("/* stub */\n", encoding="utf-8")

    def _patch_timeout(self, log: bytes):
        def fake_cmd(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                return subprocess.CompletedProcess(cmd, 0, stdout="")
            raise subprocess.TimeoutExpired(cmd, 90, output=log)

        return patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_cmd)

    def _make_regression_case(self) -> RegressionCase:
        patch_file = self.root / "fix.patch"
        patch_file.write_text(
            "--- a/drivers/hwmon/rich_drv.c\n+++ b/drivers/hwmon/rich_drv.c\n",
            encoding="utf-8",
        )
        return RegressionCase(
            regression_id="reg_s2b",
            task_id=self.task.task_id,
            tier="hard",
            subsystem="drivers/hwmon",
            target_file=self.task.target_file,
            integration_mode="in_file_include",
            commit_sha="deadbeef1234",
            full_commit_sha="deadbeef1234567890",
            subject="Simulated real bug fix",
            fixes_tag="Fixes: 1234567890ab",
            patch_file=str(patch_file),
        )

    def test_r04_zero_valid_mutants_score_is_none_and_never_claims_all_caught(self) -> None:
        def uncompilable(t: KUnitTask, code: str, p: Path) -> EvalResult:
            del code, p
            return _eval_uncompilable(t)

        # 1. All uncompilable dev probe -> score None (JSON null)
        res = probe_dev_mutants(
            self.task,
            "/* suite */",
            self.kernel_dir,
            self.build_dir,
            max_mutants=3,
            evaluator_fn=uncompilable,
        )
        self.assertGreater(res.mutants_tested, 0)
        self.assertEqual(res.mutants_tested, res.mutants_uncompilable)
        self.assertEqual(res.mutants_valid, 0)
        self.assertIsNone(res.dev_mutation_score_pct)
        self.assertEqual(res.score_status, "no_valid_mutants")
        serialized = json.loads(json.dumps(res.to_dict()))
        self.assertIsNone(serialized["dev_mutation_score_pct"])

        # 2. All three zero-valid scenarios inside Agent loop (0 generated, all uncompilable, all inconclusive)
        code = "#include <kunit/test.h>\nkunit_test_suite(s);\n"
        responses = [
            f'```json\n{{"thought": "write", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{code}\n```',
            '```json\n{"thought": "done", "action": "finish", "args": {"summary": "done"}}\n```',
        ]
        scenarios = [
            ("all_uncompilable", SAMPLE_DRIVER_C, uncompilable),
            (
                "all_inconclusive",
                SAMPLE_DRIVER_C,
                lambda t, c, p: _eval_timeout_no_evidence(t),
            ),
            ("zero_generated", UNMUTABLE_DRIVER_C, uncompilable),
        ]
        for label, drv_src, mut_fn in scenarios:
            with self.subTest(zero_valid_case=label):
                self.driver.write_text(drv_src, encoding="utf-8")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    run_res = run_agent_on_task(
                        task=self.task,
                        llm=MockLLMClient(list(responses)),
                        kernel_dir=self.kernel_dir,
                        build_dir=self.build_dir,
                        output_test_path=self.root / f"out_{label}.c",
                        max_turns=6,
                        evaluator_fn=lambda t, c: _verified_pass(t),
                        mutant_evaluator_fn=mut_fn,
                        verbose=True,
                        mutation_guided=True,
                        max_mutation_probes=1,
                        mutation_probe_mutants=3,
                    )
                out_txt = buf.getvalue()
                self.assertIsNone(run_res.dev_mutation_score_pct)
                self.assertNotIn("100% killed", out_txt)
                self.assertNotIn("all caught", out_txt.lower())
                self.assertIn("N/A", out_txt)
                # Roundtrip JSON preserves null -> None
                reloaded = TaskRunResult.from_dict(json.loads(json.dumps(run_res.to_dict())))
                self.assertIsNone(reloaded.dev_mutation_score_pct)

        # Tool probe_mutants also returns JSON null and never crashes
        self.driver.write_text(SAMPLE_DRIVER_C, encoding="utf-8")
        tb = KernelToolBox(
            self.task,
            self.kernel_dir,
            self.build_dir,
            self.root / "cand.c",
            enable_mutation_probe=True,
            mutant_evaluator_fn=uncompilable,
        )
        tb.best_code = code
        tb.best_eval = _verified_pass(self.task)
        tool_json = json.loads(tb.dispatch("probe_mutants", {"max_mutants": 3}))
        self.assertIsNone(tool_json["dev_mutation_score_pct"])
        self.assertEqual(tool_json["mutants_valid"], 0)
        self.assertEqual(tool_json["mutants_uncompilable"], 3)

    def test_r06_timeout_and_truncated_logs_are_inconclusive_across_all_three_paths(self) -> None:
        truncated_log = (
            b"KTAP version 1\n1..1\n    # Subtest: s\n    1..2\n    ok 1 first\n"
        )
        case = self._make_regression_case()

        def fake_patch_run(cmd, **kwargs):
            del kwargs
            self.driver.write_text(SAMPLE_DRIVER_C + "\n/* FIXED */\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="patching ok\n")

        for log_name, raw_log in (("boot_only_timeout", b"Booting Linux...\n"), ("truncated_1_of_2", truncated_log)):
            with self.subTest(log=log_name):
                def real_eval_on_variant(t: KUnitTask, code: str, path: Path) -> EvalResult:
                    cur = path.read_text(encoding="utf-8")
                    if cur == SAMPLE_DRIVER_C or "/* FIXED */" in cur:
                        return _verified_pass(t)
                    return evaluate_candidate(
                        t, code, self.kernel_dir, self.build_dir, collect_coverage=False
                    )

                with self._patch_timeout(raw_log):
                    # 1. Dev probe
                    dev_res = probe_dev_mutants(
                        self.task,
                        "/* suite */",
                        self.kernel_dir,
                        self.build_dir,
                        max_mutants=1,
                        evaluator_fn=lambda t, c, p: evaluate_candidate(
                            t, c, self.kernel_dir, self.build_dir, collect_coverage=False
                        ),
                        control_eval=_verified_pass(self.task),
                    )
                    # 2. Blind held-out mutation eval
                    mut_res = evaluate_task_mutations(
                        self.task,
                        {"s": "/* suite */"},
                        self.kernel_dir,
                        self.build_dir,
                        max_mutants=1,
                        evaluator_fn=real_eval_on_variant,
                        partition="heldout",
                    )
                    # 3. Real historical bug regression eval
                    with patch("src.benchmark.regression_eval.subprocess.run", side_effect=fake_patch_run):
                        def reg_eval(t: KUnitTask, code: str, path: Path) -> EvalResult:
                            if "/* FIXED */" in path.read_text(encoding="utf-8"):
                                return _verified_pass(t)
                            return evaluate_candidate(
                                t, code, self.kernel_dir, self.build_dir, collect_coverage=False
                            )

                        reg_res = evaluate_real_bug_regression(
                            case=case,
                            task=self.task,
                            test_code="/* suite */",
                            kernel_dir=self.kernel_dir,
                            build_dir=self.build_dir,
                            evaluator_fn=reg_eval,
                        )

                # All three paths produce identical factual classification: inconclusive!
                self.assertEqual((dev_res.mutants_killed, dev_res.mutants_survived, dev_res.mutants_inconclusive), (0, 0, 1))
                self.assertIsNone(dev_res.dev_mutation_score_pct)
                self.assertEqual(dev_res.outcomes[0]["status"], "inconclusive")

                sr = mut_res.suite_results["s"]
                self.assertEqual((sr["killed"], sr["survived"], sr["inconclusive"]), (0, 0, 1))
                self.assertIsNone(sr["mutation_score_pct"])
                self.assertEqual(sr["outcomes"][0]["status"], "inconclusive")

                self.assertTrue(reg_res["fixed_passed"])
                self.assertFalse(reg_res["buggy_caught"])
                self.assertEqual(reg_res["status"], "inconclusive")
                self.assertEqual(reg_res["canonical_status"], "inconclusive")
                self.assertFalse(reg_res["counts_as_valid"])

    def test_same_evidence_produces_identical_classification_across_dev_heldout_and_regression(
        self,
    ) -> None:
        case = self._make_regression_case()
        ctrl = _verified_pass(self.task)

        def fake_patch_run(cmd, **kwargs):
            del kwargs
            self.driver.write_text(SAMPLE_DRIVER_C + "\n/* FIXED */\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="patching ok\n")

        matrix = [
            ("assertion_failed", _eval_assertion_failed(self.task), "killed", "caught", "assertion_failed"),
            ("kernel_panic", _eval_kernel_panic(self.task, timed_out=True), "killed", "caught", "kernel_panic"),
            ("sanitizer_error", _eval_sanitizer_error(self.task), "killed", "caught", "sanitizer_error"),
            ("survived", _verified_pass(self.task), "survived", "missed", None),
            ("uncompilable", _eval_uncompilable(self.task), "uncompilable", "buggy_uncompilable", None),
            ("inconclusive", _eval_timeout_no_evidence(self.task), "inconclusive", "inconclusive", None),
        ]

        for label, variant_ev, exp_canonical, exp_reg, exp_ev_type in matrix:
            with self.subTest(case=label):
                dev_res = probe_dev_mutants(
                    self.task,
                    "/* suite */",
                    self.kernel_dir,
                    self.build_dir,
                    max_mutants=1,
                    evaluator_fn=lambda t, c, p, v=variant_ev: v,
                    control_eval=ctrl,
                )
                mut_res = evaluate_task_mutations(
                    self.task,
                    {"s": "/* suite */"},
                    self.kernel_dir,
                    self.build_dir,
                    max_mutants=1,
                    evaluator_fn=lambda t, c, p, v=variant_ev: (
                        ctrl if p.read_text(encoding="utf-8") == SAMPLE_DRIVER_C else v
                    ),
                    partition="heldout",
                )
                with patch("src.benchmark.regression_eval.subprocess.run", side_effect=fake_patch_run):
                    reg_res = evaluate_real_bug_regression(
                        case=case,
                        task=self.task,
                        test_code="/* suite */",
                        kernel_dir=self.kernel_dir,
                        build_dir=self.build_dir,
                        evaluator_fn=lambda t, c, p, v=variant_ev: (
                            ctrl if "/* FIXED */" in p.read_text(encoding="utf-8") else v
                        ),
                    )

                self.assertEqual(dev_res.outcomes[0]["status"], exp_canonical)
                self.assertEqual(mut_res.suite_results["s"]["outcomes"][0]["status"], exp_canonical)
                self.assertEqual(reg_res["canonical_status"], exp_canonical)
                self.assertEqual(reg_res["status"], exp_reg)
                self.assertEqual(dev_res.outcomes[0]["evidence_type"], exp_ev_type)
                self.assertEqual(mut_res.suite_results["s"]["outcomes"][0]["evidence_type"], exp_ev_type)
                self.assertEqual(reg_res["evidence_type"], exp_ev_type)

    def test_hand_calculated_5_mutants_conditional_66_67_and_pre_agreed_e2e_40_0(self) -> None:
        # 5 mutants: 2 killed (1 assertion + 1 sanitizer), 1 survived, 1 uncompilable, 1 inconclusive
        # Expected conditional score = 2 / 3 = 66.67%
        # Expected end-to-end score with pre-agreed common denominator 5 = 2 / 5 = 40.0%
        suite_dir = self.root / "suite_hand"
        suite_dir.mkdir()
        (suite_dir / f"{self.task.task_id}_test.c").write_text("/* hand calc */\n", encoding="utf-8")

        variant_sequence = [
            _eval_assertion_failed(self.task),
            _eval_sanitizer_error(self.task),
            _verified_pass(self.task),
            _eval_uncompilable(self.task),
            _eval_timeout_no_evidence(self.task),
        ]
        mut_idx = 0

        def hand_eval(t: KUnitTask, code: str, path: Path) -> EvalResult:
            nonlocal mut_idx
            del code
            if path.read_text(encoding="utf-8") == SAMPLE_DRIVER_C:
                return _verified_pass(t)
            ev = variant_sequence[mut_idx]
            mut_idx += 1
            return ev

        out_dir = self.root / "mut_hand"
        with contextlib.redirect_stdout(io.StringIO()):
            rep = run_mutation_benchmark(
                tasks=[self.task],
                suite_dirs={"agent": suite_dir},
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_dir=out_dir,
                max_mutants=5,
                evaluator_fn=hand_eval,
                partition="heldout",
                resume=False,
                common_denominators={self.task.task_id: 5},
            )

        sr = rep["task_results"][0]["suite_results"]["agent"]
        self.assertEqual(sr["candidates_total"], 5)
        self.assertEqual(sr["killed"], 2)
        self.assertEqual(sr["survived"], 1)
        self.assertEqual(sr["uncompilable"], 1)
        self.assertEqual(sr["inconclusive"], 1)
        self.assertEqual(sr["valid_mutants"], 3)
        self.assertEqual(sr["excluded_mutants"], 2)
        self.assertEqual(sr["mutation_score_pct"], 66.67)
        self.assertEqual(sr["exclusion_reasons"], {"timed_out": 1, "uncompilable": 1})
        self.assertEqual(sr["evidence_breakdown"], {"assertion_failed": 1, "sanitizer_error": 1})

        s = rep["summary"]["agent"]
        self.assertEqual(s["mutation_score_on_passing_pct"], 66.67)
        self.assertEqual(s["avg_task_mutation_score_pct"], 66.67)
        self.assertEqual(s["shared_benchmark_denominator"], 5)
        self.assertEqual(s["total_benchmark_mutants"], 5)
        self.assertEqual(s["shared_denominator_policy"], "pre_agreed")
        self.assertTrue(s["end_to_end_comparable"])
        self.assertEqual(s["end_to_end_bug_catch_rate_pct"], 40.0)
        self.assertEqual(s["end_to_end_catch_vs_generated_pct"], 40.0)
        self.assertEqual(s["mutants_uncompilable_on_passing_tasks"], 1)
        self.assertEqual(s["mutants_inconclusive_on_passing_tasks"], 1)
        self.assertEqual(s["scoring_rules_version"], SCORING_RULES_VERSION)

        # Per-task denominator metadata records mutant IDs, candidates, valid, and exclusion reasons
        td = rep["task_denominators"][0]
        self.assertEqual(td["task_id"], self.task.task_id)
        self.assertEqual(len(td["mutant_ids"]), 5)
        self.assertEqual(td["candidates_total"], 5)
        self.assertEqual(td["per_suite_valid"]["agent"], 3)
        self.assertEqual(td["per_suite_excluded"]["agent"], 2)
        self.assertEqual(td["per_suite_exclusion_reasons"]["agent"], {"timed_out": 1, "uncompilable": 1})

        # Markdown renders version, sample counts, 66.67%, 40.0% (2/5), and uncomp/inconc cleanly
        md = (out_dir / "mutation_report.md").read_text(encoding="utf-8")
        self.assertIn(f"**Scoring rules version**: `{SCORING_RULES_VERSION}`", md)
        self.assertIn("66.67%", md)
        self.assertIn("**40.0%** (2/5)", md)
        self.assertIn("uncomp=1, inconc=1", md)
        self.assertNotIn("None%", md)

        # Without pre-agreed common_denominators, historical max-valid denominator (3) is preserved
        # while end_to_end_catch_vs_generated_pct explicitly reports 40.0% (2/5)
        tr_obj = TaskMutationResult(
            task_id=rep["task_results"][0]["task_id"],
            tier=rep["task_results"][0]["tier"],
            target_file=rep["task_results"][0]["target_file"],
            mutants_generated=rep["task_results"][0]["mutants_generated"],
            suite_results=rep["task_results"][0]["suite_results"],
        )
        default_sum = _aggregate_mutation_summary(["agent"], [tr_obj])
        self.assertEqual(default_sum["agent"]["total_benchmark_mutants"], 3)
        self.assertEqual(default_sum["agent"]["mutation_score_on_passing_pct"], 66.67)
        self.assertEqual(default_sum["agent"]["end_to_end_catch_vs_generated_pct"], 40.0)

    def test_incomparable_common_denominators_and_zero_valid_markdown_na(self) -> None:
        # 1. All candidates uncompilable/inconclusive -> cannot determine common denominator -> not comparable
        suite_dir = self.root / "suite_zero"
        suite_dir.mkdir()
        (suite_dir / f"{self.task.task_id}_test.c").write_text("/* s */\n", encoding="utf-8")

        def all_bad(t: KUnitTask, code: str, path: Path) -> EvalResult:
            del code
            if path.read_text(encoding="utf-8") == SAMPLE_DRIVER_C:
                return _verified_pass(t)
            return _eval_timeout_no_evidence(t)

        out_dir = self.root / "mut_incomp"
        with contextlib.redirect_stdout(io.StringIO()):
            rep = run_mutation_benchmark(
                tasks=[self.task],
                suite_dirs={"agent": suite_dir},
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_dir=out_dir,
                max_mutants=3,
                evaluator_fn=all_bad,
                partition="heldout",
                resume=False,
            )
        s = rep["summary"]["agent"]
        self.assertIsNone(s["mutation_score_on_passing_pct"])
        self.assertIsNone(s["avg_task_mutation_score_pct"])
        self.assertIsNone(s["end_to_end_bug_catch_rate_pct"])
        self.assertFalse(s["end_to_end_comparable"])
        self.assertIsNone(s["shared_benchmark_denominator"])
        self.assertIn("no valid mutants", s["end_to_end_incomparable_reason"])
        md = (out_dir / "mutation_report.md").read_text(encoding="utf-8")
        self.assertIn("**N/A**", md)
        self.assertIn("not comparable", md)
        self.assertNotIn("None%", md)
        self.assertNotIn("100.0%", md)

        # 2. Foreign mutant ID mismatch across suites -> marked not comparable
        mismatched_records = [
            {
                "task_id": "t1",
                "mutants_generated": [{"mutant_id": "m1"}, {"mutant_id": "m2"}],
                "suite_results": {
                    "a": {
                        "unmutated_passed": True,
                        "killed": 1,
                        "survived": 1,
                        "valid_mutants": 2,
                        "mutation_score_pct": 50.0,
                        "outcomes": [{"mutant_id": "m1"}, {"mutant_id": "m2"}],
                    },
                    "b": {
                        "unmutated_passed": True,
                        "killed": 1,
                        "survived": 0,
                        "valid_mutants": 1,
                        "mutation_score_pct": 100.0,
                        "outcomes": [{"mutant_id": "foreign_mutant_99"}],
                    },
                },
            }
        ]
        agg_sum, _, bench_meta = aggregate_mutation_benchmark(["a", "b"], mismatched_records)
        self.assertFalse(bench_meta["end_to_end_comparable"])
        self.assertIsNone(agg_sum["a"]["end_to_end_bug_catch_rate_pct"])
        self.assertIsNone(agg_sum["b"]["end_to_end_bug_catch_rate_pct"])
        self.assertIn("foreign_mutant_99", bench_meta["end_to_end_incomparable_reason"])

        # 3. Missing task in pre-agreed common_denominators -> marked not comparable
        agg_missing, _, meta_missing = aggregate_mutation_benchmark(
            ["a"],
            [
                {
                    "task_id": "t1",
                    "mutants_generated": [{"mutant_id": "m1"}],
                    "suite_results": {
                        "a": {
                            "unmutated_passed": True,
                            "killed": 1,
                            "survived": 0,
                            "valid_mutants": 1,
                            "mutation_score_pct": 100.0,
                            "outcomes": [{"mutant_id": "m1"}],
                        }
                    },
                }
            ],
            common_denominators={"other_task": 5},
        )
        self.assertFalse(meta_missing["end_to_end_comparable"])
        self.assertIsNone(agg_missing["a"]["end_to_end_bug_catch_rate_pct"])

    def test_scoring_rules_version_wired_into_s1_checkpoints_and_regression_summary(self) -> None:
        self.assertEqual(SCORING_PROTOCOL_VERSION, SCORING_RULES_VERSION)

        # 1. Generation & mutation checkpoint configs embed scoring_rules_version
        suite_dir = self.root / "suite_ver"
        suite_dir.mkdir()
        (suite_dir / f"{self.task.task_id}_test.c").write_text("/* v2 */\n", encoding="utf-8")

        gen_cfg = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=MockLLMClient([]),
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=lambda t, c: _verified_pass(t),
        )
        self.assertEqual(gen_cfg.identity["scoring_rules_version"], SCORING_RULES_VERSION)
        self.assertEqual(gen_cfg.identity["scoring_protocol_version"], SCORING_RULES_VERSION)

        rec = read_and_verify_suite_file("s", suite_dir, self.task.task_id)
        mut_cfg = build_mutation_checkpoint_config(
            task=self.task,
            suite_records={"s": rec},
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            partition="heldout",
            max_mutants=2,
            evaluator_fn=lambda t, c, p: _verified_pass(t),
        )
        self.assertEqual(mut_cfg.identity["scoring_rules_version"], SCORING_RULES_VERSION)

        # 2. A cached mutation run from older scoring_protocol_version="1" MUST conflict on resume
        out_dir = self.root / "mut_v1_conflict"
        with contextlib.redirect_stdout(io.StringIO()):
            run_mutation_benchmark(
                [self.task],
                {"s": suite_dir},
                self.kernel_dir,
                self.build_dir,
                out_dir,
                max_mutants=2,
                evaluator_fn=lambda t, c, p: _verified_pass(t),
                partition="heldout",
                resume=True,
            )
        # Simulate an older v1 checkpoint with matching digest for v1 identity
        cache_path = out_dir / "per_task" / f"{self.task.task_id}.json"
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        from src.benchmark.checkpoints import canonical_sha256

        old_id = copy.deepcopy(cached["checkpoint"]["identity"])
        old_id["scoring_protocol_version"] = "1"
        old_id.pop("scoring_rules_version", None)
        old_id["workspace"]["evaluator"]["scoring_protocol_version"] = "1"
        old_id["workspace"]["evaluator"].pop("scoring_rules_version", None)
        cached["checkpoint"]["identity"] = old_id
        cached["checkpoint"]["config_digest"] = canonical_sha256(old_id)
        cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx:
                run_mutation_benchmark(
                    [self.task],
                    {"s": suite_dir},
                    self.kernel_dir,
                    self.build_dir,
                    out_dir,
                    max_mutants=2,
                    evaluator_fn=lambda t, c, p: _verified_pass(t),
                    partition="heldout",
                    resume=True,
                )
        self.assertEqual(ctx.exception.reason, "config_mismatch")
        self.assertIn("scoring_protocol_version", ctx.exception.conflicting_fields)

        # 3. Regression benchmark summary records scoring_rules_version, inconclusive, and null conditional rate when 0 valid
        case = self._make_regression_case()
        out_reg = self.root / "reg_v2"

        def fake_patch_run(cmd, **kwargs):
            del kwargs
            self.driver.write_text(SAMPLE_DRIVER_C + "\n/* FIXED */\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n")

        with patch("src.benchmark.regression_eval.subprocess.run", side_effect=fake_patch_run):
            reg_rep = run_regression_benchmark(
                cases=[case],
                tasks_by_id={self.task.task_id: self.task},
                suite_dirs={"s": suite_dir},
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_dir=out_reg,
                evaluator_fn=lambda t, c, p: (
                    _verified_pass(t)
                    if "/* FIXED */" in p.read_text(encoding="utf-8")
                    else _eval_timeout_no_evidence(t)
                ),
            )
        self.assertEqual(reg_rep["meta"]["scoring_rules_version"], SCORING_RULES_VERSION)
        self.assertEqual(reg_rep["summary"]["s"]["inconclusive"], 1)
        self.assertEqual(reg_rep["summary"]["s"]["valid_comparisons"], 0)
        self.assertIsNone(reg_rep["summary"]["s"]["conditional_catch_rate_pct"])
        self.assertEqual(reg_rep["summary"]["s"]["real_bugs_caught"], 0)

    def test_legacy_mutation_report_readonly_preserved_without_recalculation(self) -> None:
        legacy_dir = self.root / "legacy_mut"
        legacy_dir.mkdir()
        legacy_path = legacy_dir / "mutation_report.json"
        legacy_bytes = json.dumps(LEGACY_MUTATION_REPORT_SAMPLE, indent=2).encode("utf-8")
        legacy_path.write_bytes(legacy_bytes)

        # 1. Read-only inspection preserves historical scores verbatim and leaves file untouched
        loaded = read_mutation_report_readonly(legacy_path)
        inspected = inspect_legacy_mutation_report(loaded)
        self.assertTrue(inspected["is_legacy"])
        self.assertIsNone(inspected["scoring_rules_version"])
        self.assertEqual(
            inspected["preserved_summary"]["baseline"]["mutation_score_on_passing_pct"], 0.0
        )
        self.assertEqual(
            inspected["preserved_summary"]["agent_v3"]["mutation_score_on_passing_pct"], 80.0
        )
        self.assertEqual(len(inspected["legacy_zero_valid_entries"]), 1)
        self.assertEqual(legacy_path.read_bytes(), legacy_bytes)

        # 2. Markdown renderer handles legacy reports safely without crashing
        legacy_trs = [
            TaskMutationResult(
                task_id=tr["task_id"],
                tier=tr["tier"],
                target_file=tr["target_file"],
                mutants_generated=tr["mutants_generated"],
                suite_results=tr["suite_results"],
            )
            for tr in loaded["task_results"]
        ]
        md = render_mutation_markdown(
            loaded["meta"], loaded["meta"]["suites"], loaded["summary"], legacy_trs
        )
        self.assertIn("80.0%", md)
        self.assertNotIn("None%", md)

        # 3. Resuming a new run into the legacy report directory is refused and preserves bytes
        suite_dir = self.root / "suite_leg"
        suite_dir.mkdir()
        (suite_dir / f"{self.task.task_id}_test.c").write_text("/* leg */\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_leg:
                run_mutation_benchmark(
                    [self.task],
                    {"agent_v3": suite_dir},
                    self.kernel_dir,
                    self.build_dir,
                    legacy_dir,
                    max_mutants=5,
                    evaluator_fn=lambda t, c, p: _verified_pass(t),
                    partition="heldout",
                    resume=True,
                )
        self.assertEqual(ctx_leg.exception.reason, "legacy_unversioned")
        self.assertEqual(legacy_path.read_bytes(), legacy_bytes)


if __name__ == "__main__":
    unittest.main()
