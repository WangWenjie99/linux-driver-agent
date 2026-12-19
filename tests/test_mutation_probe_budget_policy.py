"""Offline unit tests for S3A unified mutation probe budget, gating, and score binding."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Tuple
from unittest.mock import patch

from src import cli
from src.agent.llm_client import MockLLMClient
from src.agent.loop import TaskRunResult, run_agent_on_task
from src.agent.policy import (
    TOOL_MAX_MUTANTS_HARD_CAP,
    UNSET,
    MutationProbeBudgetConfig,
    MutationProbeController,
    code_sha256,
    should_replace_best_candidate,
)
from src.benchmark.evaluate_kunit import EvalResult
from src.benchmark.mutation_eval import classify_line_partition
from src.benchmark.tasks import KUnitTask
from src.tools.kernel_tools import KernelToolBox


RICH_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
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


def _make_task(mode: str = "in_file_include") -> KUnitTask:
    return KUnitTask(
        task_id="v12_test_drv",
        tier="hard",
        subsystem="drivers/hwmon",
        target_file="drivers/hwmon/rich_drv.c",
        target_obj="drivers/hwmon/rich_drv.o",
        source_lines=len(RICH_DRIVER_C.splitlines()),
        headers=["linux/err.h"],
        target_functions=["drv_alloc_check", "drv_validate_range"],
        integration_mode=mode,
    )


def _passing_eval(
    task: KUnitTask,
    *,
    line_cov: float = 90.0,
    target_cov: float = 90.0,
    target_total: int = 20,
    file_uncovered: List[int] | None = None,
    target_uncovered: List[int] | None = None,
) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=True,
        tests_run=2,
        tests_passed=2,
        tests_failed=0,
        line_coverage_pct=line_cov,
        lines_covered=18,
        lines_total=20,
        target_line_coverage_pct=target_cov,
        target_lines_covered=18,
        target_lines_total=target_total,
        covered_lines=list(range(6, 30)),
        uncovered_lines=list(file_uncovered or []),
        target_uncovered_lines=list(target_uncovered if target_uncovered is not None else (file_uncovered or [])),
        execution_status="completed",
        test_status="passed",
        outcome_reason="passed",
        coverage_status="available",
        ktap_completed=True,
    )


def _killed_eval(task: KUnitTask) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=False,
        tests_run=2,
        tests_passed=1,
        tests_failed=1,
        failed_cases=["t1"],
        execution_status="completed",
        test_status="assertion_failed",
        outcome_reason="assertion_failed",
        coverage_status="not_requested",
        ktap_completed=True,
    )


def _uncompilable_eval(task: KUnitTask) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=False,
        kunit_passed=False,
        gcc_errors=["agent_test.c:1:1: error: syntax error"],
        execution_status="not_run",
        test_status="not_run",
        outcome_reason="compile_failed",
        coverage_status="not_requested",
    )


class TestS3APolicyModulePurityAndRules(unittest.TestCase):
    def test_policy_module_has_no_io_or_benchmark_imports(self) -> None:
        policy_path = Path(__file__).resolve().parents[1] / "src" / "agent" / "policy.py"
        tree = ast.parse(policy_path.read_text(encoding="utf-8"))
        forbidden = {
            "os",
            "pathlib",
            "subprocess",
            "io",
            "tempfile",
            "shutil",
            "src.benchmark",
            "src.tools",
            "src.agent.llm_client",
        }
        for node in ast.walk(tree):
            mods: List[str] = []
            if isinstance(node, ast.Import):
                mods = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                for bad in forbidden:
                    self.assertFalse(
                        mod == bad or mod.startswith(bad + "."),
                        f"src/agent/policy.py must stay pure; unexpected import '{mod}'",
                    )

    def test_budget_limits_zero_vs_omitted_invalid_inputs_and_hard_cap(self) -> None:
        task = _make_task()
        ok_eval = _passing_eval(task)
        ok_code = "#include <kunit/test.h>\n/* ok */\n"

        # 1. Explicit disable
        ctrl_off = MutationProbeController(
            MutationProbeBudgetConfig(enabled=False, max_probes=2, max_mutants_per_probe=3)
        )
        dec = ctrl_off.evaluate_request(
            trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code, requested_max_mutants=2
        )
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.reason_code, "disabled")

        # 2. Explicit zero total probes and zero per-probe mutants (never replaced by defaults!)
        ctrl_z_probes = MutationProbeController(
            MutationProbeBudgetConfig(enabled=True, max_probes=0, max_mutants_per_probe=3)
        )
        d_zp = ctrl_z_probes.evaluate_request(
            trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code
        )
        self.assertFalse(d_zp.allowed)
        self.assertEqual(d_zp.reason_code, "zero_probe_budget")

        ctrl_z_muts = MutationProbeController(
            MutationProbeBudgetConfig(enabled=True, max_probes=2, max_mutants_per_probe=0)
        )
        d_zm = ctrl_z_muts.evaluate_request(
            trigger="auto_finish", best_eval=ok_eval, best_code=ok_code, remaining_turns=5
        )
        self.assertFalse(d_zm.allowed)
        self.assertEqual(d_zm.reason_code, "zero_mutant_budget")

        # 3. Negative config rejected
        ctrl_neg = MutationProbeController(
            MutationProbeBudgetConfig(enabled=True, max_probes=-1, max_mutants_per_probe=3)
        )
        self.assertEqual(
            ctrl_neg.evaluate_request(
                trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code
            ).reason_code,
            "invalid_config",
        )

        # 4. Omitted/None vs explicit 0 vs invalid model request vs min(user, hard_cap, requested)
        ctrl = MutationProbeController(
            MutationProbeBudgetConfig(enabled=True, max_probes=2, max_mutants_per_probe=3)
        )
        d_unset = ctrl.evaluate_request(
            trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code, requested_max_mutants=UNSET
        )
        self.assertTrue(d_unset.allowed)
        self.assertEqual(d_unset.effective_max_mutants, 3)

        d_none = ctrl.evaluate_request(
            trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code, requested_max_mutants=None
        )
        self.assertTrue(d_none.allowed)
        self.assertEqual(d_none.effective_max_mutants, 3)

        d_zero = ctrl.evaluate_request(
            trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code, requested_max_mutants=0
        )
        self.assertFalse(d_zero.allowed)
        self.assertEqual(d_zero.reason_code, "zero_requested_mutants")

        for bad_val in (-1, -5, "3", "abc", True, False, 1.5, [1], {"a": 1}):
            with self.subTest(bad_requested=bad_val):
                d_bad = ctrl.evaluate_request(
                    trigger="explicit_tool",
                    best_eval=ok_eval,
                    best_code=ok_code,
                    requested_max_mutants=bad_val,
                )
                self.assertFalse(d_bad.allowed)
                self.assertEqual(d_bad.reason_code, "invalid_requested_mutants")

        # min(user=3, hard_cap=5, requested=2) == 2; min(user=3, hard_cap=5, requested=9) == 3
        self.assertEqual(
            ctrl.evaluate_request(
                trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code, requested_max_mutants=2
            ).effective_max_mutants,
            2,
        )
        self.assertEqual(
            ctrl.evaluate_request(
                trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code, requested_max_mutants=9
            ).effective_max_mutants,
            3,
        )

        # Tool hard cap clamps even when user sets a larger limit
        ctrl_big = MutationProbeController(
            MutationProbeBudgetConfig(enabled=True, max_probes=2, max_mutants_per_probe=10)
        )
        self.assertEqual(
            ctrl_big.evaluate_request(
                trigger="explicit_tool", best_eval=ok_eval, best_code=ok_code, requested_max_mutants=8
            ).effective_max_mutants,
            TOOL_MAX_MUTANTS_HARD_CAP,
        )

    def test_coverage_priority_target_vs_file_and_auto_only_remaining_turns(self) -> None:
        task = _make_task()
        ok_code = "#include <kunit/test.h>\n/* cov */\n"
        ctrl = MutationProbeController(
            MutationProbeBudgetConfig(
                enabled=True, max_probes=2, max_mutants_per_probe=2, coverage_target_pct=75.0
            )
        )

        # Target-function cov >= 75% allows probing even when file-wide cov is 20%
        ev_high_target = _passing_eval(
            task, line_cov=20.0, target_cov=85.0, target_total=20, file_uncovered=[1, 2], target_uncovered=[12]
        )
        self.assertTrue(
            ctrl.evaluate_request(
                trigger="explicit_tool", best_eval=ev_high_target, best_code=ok_code
            ).allowed
        )

        # Target-function cov < 75% with target uncovered lines blocks BOTH explicit & auto even if file cov is 95%
        ev_low_target = _passing_eval(
            task, line_cov=95.0, target_cov=40.0, target_total=20, file_uncovered=[], target_uncovered=[10, 11]
        )
        for trig in ("explicit_tool", "auto_finish"):
            d_low = ctrl.evaluate_request(
                trigger=trig, best_eval=ev_low_target, best_code=ok_code, remaining_turns=5
            )
            self.assertFalse(d_low.allowed)
            self.assertEqual(d_low.reason_code, "low_coverage")
            self.assertEqual(d_low.coverage_scope, "target_function")

        # When target_lines_total == 0, falls back to file-wide coverage
        ev_low_file = _passing_eval(
            task, line_cov=50.0, target_cov=0.0, target_total=0, file_uncovered=[7, 8], target_uncovered=[]
        )
        d_file = ctrl.evaluate_request(
            trigger="explicit_tool", best_eval=ev_low_file, best_code=ok_code
        )
        self.assertFalse(d_file.allowed)
        self.assertEqual(d_file.reason_code, "low_coverage")
        self.assertEqual(d_file.coverage_scope, "file")

        # Remaining-turns guard applies ONLY to auto_finish, NOT explicit_tool
        d_auto_low_turns = ctrl.evaluate_request(
            trigger="auto_finish", best_eval=ev_high_target, best_code=ok_code, remaining_turns=1
        )
        self.assertFalse(d_auto_low_turns.allowed)
        self.assertEqual(d_auto_low_turns.reason_code, "insufficient_remaining_turns")

        d_explicit_low_turns = ctrl.evaluate_request(
            trigger="explicit_tool", best_eval=ev_high_target, best_code=ok_code, remaining_turns=1
        )
        self.assertTrue(d_explicit_low_turns.allowed)

    def test_candidate_replacement_tie_breaks_for_later_pass_and_never_regresses(self) -> None:
        task = _make_task()
        pass_a = _passing_eval(task, line_cov=90.0, target_cov=90.0)
        pass_b_tied = _passing_eval(task, line_cov=90.0, target_cov=90.0)
        fail_higher_cov = EvalResult(
            task.task_id, task.target_file, True, False, tests_run=2, tests_passed=1, tests_failed=1,
            line_coverage_pct=98.0, target_line_coverage_pct=98.0, target_lines_total=20,
        )
        san_fail = EvalResult(
            task.task_id, task.target_file, True, False, tests_run=2, tests_passed=2,
            sanitizer_error=True, line_coverage_pct=100.0, target_line_coverage_pct=100.0, target_lines_total=20,
        )
        self.assertTrue(should_replace_best_candidate(pass_a, pass_b_tied))
        self.assertFalse(should_replace_best_candidate(pass_a, _uncompilable_eval(task)))
        self.assertFalse(should_replace_best_candidate(pass_a, fail_higher_cov))
        self.assertFalse(should_replace_best_candidate(pass_a, san_fail))


class TestS3ABudgetIntegrationAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir()
        self.task = _make_task()
        self.driver = self.kernel_dir / self.task.target_file
        self.driver.parent.mkdir(parents=True)
        self.driver.write_text(RICH_DRIVER_C, encoding="utf-8")

    def test_r03_explicit_probes_respect_total_and_per_probe_limits(self) -> None:
        probe = '{"action":"probe_mutants","args":{"max_mutants":3}}'
        responses = [
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* cand_a */"}}',
            probe,
            probe,
            '{"action":"finish","args":{"summary":"done"}}',
        ]
        calls: List[Tuple[str, str, int]] = []

        def count_mut(t: KUnitTask, code: str, p: Path) -> EvalResult:
            # Verify ONLY dev-partition lines are ever mutated!
            cur_lines = p.read_text(encoding="utf-8").splitlines()
            orig_lines = RICH_DRIVER_C.splitlines()
            diffs = [i + 1 for i, (a, b) in enumerate(zip(orig_lines, cur_lines)) if a != b]
            self.assertEqual(len(diffs), 1)
            self.assertEqual(classify_line_partition(t.task_id, diffs[0]), "dev")
            calls.append((t.task_id, code_sha256(code) or "", diffs[0]))
            return _passing_eval(t)

        res = run_agent_on_task(
            self.task,
            MockLLMClient(responses),
            self.kernel_dir,
            self.build_dir,
            self.root / "out.c",
            max_turns=4,
            verbose=False,
            mutation_guided=True,
            max_mutation_probes=1,
            mutation_probe_mutants=1,
            evaluator_fn=lambda t, c: _passing_eval(t),
            mutant_evaluator_fn=count_mut,
        )
        self.assertEqual((res.mutation_probes_used, len(calls)), (1, 1))
        self.assertIn("budget_exhausted", res.trajectory[2].observation)
        self.assertEqual(res.dev_mutation_score_pct, 0.0)
        self.assertEqual(res.dev_mutation_score_code_sha256, res.final_code_sha256)
        # Audit history records requested=3, effective=1, actual=1, and rejected 2nd probe
        self.assertEqual(res.mutation_probe_history[0]["requested_max_mutants"], 3)
        self.assertEqual(res.mutation_probe_history[0]["effective_max_mutants"], 1)
        self.assertEqual(res.mutation_probe_history[0]["actual_mutants_tested"], 1)
        self.assertEqual(res.mutation_probe_history[1]["reason_code"], "budget_exhausted")
        self.assertFalse(res.mutation_probe_history[1]["budget_consumed"])

    def test_mixed_explicit_then_finish_and_auto_then_explicit_share_budget(self) -> None:
        # 1. Explicit probe uses 1/1 on v1 -> v2 replaces v1 (tied passing) -> finish does NOT auto-probe
        #    and v2's dev_mutation_score_pct MUST be None (unknown, not v1's stale score!)
        calls_1: List[Tuple[str, str]] = []

        def count_1(t: KUnitTask, code: str, p: Path) -> EvalResult:
            del p
            calls_1.append((t.task_id, code.strip()))
            return _killed_eval(t)  # v1 gets 100.0%

        responses_1 = [
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* v1 */"}}',
            '{"action":"probe_mutants","args":{"max_mutants":2}}',
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* v2 */"}}',
            '{"action":"finish","args":{"summary":"done"}}',
        ]
        res_1 = run_agent_on_task(
            self.task,
            MockLLMClient(responses_1),
            self.kernel_dir,
            self.build_dir,
            self.root / "out1.c",
            max_turns=8,
            verbose=False,
            mutation_guided=True,
            max_mutation_probes=1,
            mutation_probe_mutants=1,
            evaluator_fn=lambda t, c: _passing_eval(t),
            mutant_evaluator_fn=count_1,
        )
        self.assertEqual((res_1.mutation_probes_used, len(calls_1)), (1, 1))
        self.assertIn("/* v2 */", res_1.final_code)
        self.assertIsNone(res_1.dev_mutation_score_pct)
        self.assertIsNone(res_1.dev_mutation_score_code_sha256)

        # 2. Auto probe on finish uses 1/1 -> explicit probe_mutants is rejected by shared budget!
        calls_2: List[Tuple[str, str]] = []

        def count_2(t: KUnitTask, code: str, p: Path) -> EvalResult:
            del p
            calls_2.append((t.task_id, code.strip()))
            return _passing_eval(t)

        responses_2 = [
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* v1 */"}}',
            '{"action":"finish","args":{"summary":"first"}}',
            '{"action":"probe_mutants","args":{"max_mutants":3}}',
            '{"action":"finish","args":{"summary":"done"}}',
        ]
        res_2 = run_agent_on_task(
            self.task,
            MockLLMClient(responses_2),
            self.kernel_dir,
            self.build_dir,
            self.root / "out2.c",
            max_turns=8,
            verbose=False,
            mutation_guided=True,
            max_mutation_probes=1,
            mutation_probe_mutants=1,
            evaluator_fn=lambda t, c: _passing_eval(t),
            mutant_evaluator_fn=count_2,
        )
        self.assertEqual((res_2.mutation_probes_used, len(calls_2)), (1, 1))
        self.assertEqual(res_2.trajectory[1].action, "finish_rejected_surviving_mutants")
        self.assertIn("budget_exhausted", res_2.trajectory[2].observation)
        self.assertEqual(res_2.dev_mutation_score_pct, 0.0)
        self.assertEqual(res_2.dev_mutation_score_code_sha256, res_2.final_code_sha256)

    def test_unchanged_candidate_dedup_pre_rejection_no_cost_and_exception_spends_budget(
        self,
    ) -> None:
        # 1. Pre-execution rejections (no clean candidate, invalid arg, explicit 0, low cov, unchanged code)
        #    NEVER consume budget; only actual probe executions consume budget.
        calls: List[str] = []

        def count_mut(t: KUnitTask, code: str, p: Path) -> EvalResult:
            del p
            calls.append(code.strip())
            return _killed_eval(t)

        tb = KernelToolBox(
            self.task,
            self.kernel_dir,
            self.build_dir,
            self.root / "cand.c",
            enable_mutation_probe=True,
            max_mutation_probes=2,
            mutation_probe_mutants=1,
            coverage_target_pct=75.0,
            evaluator_fn=lambda t, c: (
                _passing_eval(t, line_cov=30.0, target_cov=30.0, file_uncovered=[8, 9])
                if "LOW" in c
                else _passing_eval(t)
            ),
            mutant_evaluator_fn=count_mut,
        )
        # Reject before any code -> 0 budget used
        self.assertIn("no_clean_candidate", tb.dispatch("probe_mutants", {}))
        self.assertEqual(tb.mutation_probe_count, 0)

        # Write low-coverage code -> rejected by Stage 1 coverage, 0 budget used
        tb.dispatch("write_and_run_test", {"code": "#include <kunit/test.h>\n/* LOW */\n"})
        self.assertIn("STAGE 1 FIRST", tb.dispatch("probe_mutants", {}))
        self.assertEqual(tb.mutation_probe_count, 0)

        # Write high-coverage code A
        tb.dispatch("write_and_run_test", {"code": "#include <kunit/test.h>\n/* HIGH_A */\n"})
        # Invalid & explicit-0 requests -> rejected, 0 budget used
        self.assertIn("zero_requested_mutants", tb.dispatch("probe_mutants", {"max_mutants": 0}))
        self.assertIn("invalid_requested_mutants", tb.dispatch("probe_mutants", {"max_mutants": -2}))
        self.assertIn("invalid_requested_mutants", tb.dispatch("probe_mutants", {"max_mutants": True}))
        self.assertEqual((tb.mutation_probe_count, len(calls)), (0, 0))

        # Valid probe on A -> consumes 1/2, runs 1 mutant
        p1 = json.loads(tb.dispatch("probe_mutants", {"max_mutants": 3}))
        self.assertEqual((tb.mutation_probe_count, len(calls)), (1, 1))
        self.assertEqual(p1["probe_budget"]["effective_max_mutants"], 1)
        self.assertEqual(p1["dev_mutation_score_pct"], 100.0)

        # Re-probing unchanged A -> rejected (already_probed_candidate), does NOT consume 2nd slot!
        self.assertIn("already_probed_candidate", tb.dispatch("probe_mutants", {}))
        self.assertEqual((tb.mutation_probe_count, len(calls)), (1, 1))

        # 2. Mid-probe exception consumes budget slot (NO free retry!)
        exc_calls = 0

        def crashing_mut(t: KUnitTask, code: str, p: Path) -> EvalResult:
            nonlocal exc_calls
            del t, code, p
            exc_calls += 1
            raise RuntimeError("simulated qemu crash mid-probe")

        tb_exc = KernelToolBox(
            self.task,
            self.kernel_dir,
            self.build_dir,
            self.root / "cand_exc.c",
            enable_mutation_probe=True,
            max_mutation_probes=1,
            mutation_probe_mutants=2,
            evaluator_fn=lambda t, c: _passing_eval(t),
            mutant_evaluator_fn=crashing_mut,
        )
        tb_exc.dispatch("write_and_run_test", {"code": "#include <kunit/test.h>\n/* A */\n"})
        with self.assertRaises(RuntimeError):
            tb_exc.dispatch("probe_mutants", {"max_mutants": 2})
        self.assertEqual((tb_exc.mutation_probe_count, exc_calls), (1, 1))
        self.assertEqual(tb_exc.get_bound_dev_mutation_score(), (None, None))
        # Second attempt MUST be blocked as budget_exhausted (no free retry!)
        rej = tb_exc.dispatch("probe_mutants", {"max_mutants": 2})
        self.assertIn("budget_exhausted", rej)
        self.assertEqual(exc_calls, 1)

    def test_failed_b_preserves_a_and_score_while_unvalid_mutants_bind_none(self) -> None:
        # 1. A is probed (100% killed), then B fails to compile -> A AND A's 100% score remain!
        responses = [
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* GOOD_A */"}}',
            '{"action":"probe_mutants","args":{"max_mutants":1}}',
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* BROKEN_B */"}}',
            '{"action":"finish","args":{"summary":"done"}}',
        ]
        res = run_agent_on_task(
            self.task,
            MockLLMClient(responses),
            self.kernel_dir,
            self.build_dir,
            self.root / "out_keep_a.c",
            max_turns=8,
            verbose=False,
            mutation_guided=True,
            max_mutation_probes=2,
            mutation_probe_mutants=1,
            evaluator_fn=lambda t, c: (
                _uncompilable_eval(t) if "BROKEN_B" in c else _passing_eval(t)
            ),
            mutant_evaluator_fn=lambda t, c, p: _killed_eval(t),
        )
        self.assertIn("GOOD_A", res.final_code)
        self.assertTrue(res.eval_result.kunit_passed)
        self.assertEqual(res.mutation_probes_used, 1)
        self.assertEqual(res.dev_mutation_score_pct, 100.0)
        self.assertEqual(res.dev_mutation_score_code_sha256, res.final_code_sha256)

        # 2. No valid mutants on A -> probe consumes 1, score is None bound to A's digest,
        #    and JSON roundtrip preserves all new S3A fields
        responses_nv = [
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* GOOD_NV */"}}',
            '{"action":"probe_mutants","args":{"max_mutants":2}}',
            '{"action":"finish","args":{"summary":"done"}}',
        ]
        res_nv = run_agent_on_task(
            self.task,
            MockLLMClient(responses_nv),
            self.kernel_dir,
            self.build_dir,
            self.root / "out_nv.c",
            max_turns=6,
            verbose=False,
            mutation_guided=True,
            max_mutation_probes=2,
            mutation_probe_mutants=2,
            evaluator_fn=lambda t, c: _passing_eval(t),
            mutant_evaluator_fn=lambda t, c, p: _uncompilable_eval(t),
        )
        self.assertEqual(res_nv.mutation_probes_used, 1)
        self.assertIsNone(res_nv.dev_mutation_score_pct)
        self.assertEqual(res_nv.dev_mutation_score_code_sha256, res_nv.final_code_sha256)
        reloaded = TaskRunResult.from_dict(json.loads(json.dumps(res_nv.to_dict())))
        self.assertIsNone(reloaded.dev_mutation_score_pct)
        self.assertEqual(reloaded.dev_mutation_score_code_sha256, res_nv.final_code_sha256)

    def test_repeated_finish_cannot_bypass_low_coverage_gate_to_trigger_probe(self) -> None:
        calls: List[int] = []
        responses = [
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* low */"}}',
            '{"action":"finish","args":{"summary":"first"}}',
            '{"action":"finish","args":{"summary":"second"}}',
        ]
        res = run_agent_on_task(
            self.task,
            MockLLMClient(responses),
            self.kernel_dir,
            self.build_dir,
            self.root / "out_cov.c",
            max_turns=8,
            verbose=False,
            coverage_target_pct=75.0,
            mutation_guided=True,
            max_mutation_probes=2,
            mutation_probe_mutants=2,
            evaluator_fn=lambda t, c: _passing_eval(
                t, line_cov=30.0, target_cov=30.0, target_total=20, file_uncovered=[10, 11]
            ),
            mutant_evaluator_fn=lambda t, c, p: (calls.append(1) or _killed_eval(t)),
        )
        self.assertEqual(res.trajectory[1].action, "finish_rejected_low_coverage")
        self.assertEqual(res.trajectory[2].action, "finish")
        self.assertEqual(res.mutation_probes_used, 0)
        self.assertEqual(len(calls), 0)
        self.assertEqual(res.mutation_probe_history[-1]["reason_code"], "low_coverage")

    def test_cli_run_propagates_mutation_budget_flags_end_to_end_to_toolbox(self) -> None:
        tasks_path = self.root / "tasks.jsonl"
        tasks_path.write_text(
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
                    "integration_mode": self.task.integration_mode,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        probe_cmd = '{"action":"probe_mutants","args":{"max_mutants":3}}'
        base_responses = [
            '{"action":"write_and_run_test","args":{"code":"#include <kunit/test.h>\\n/* cli */"}}',
            probe_cmd,
            probe_cmd,
            '{"action":"finish","args":{"summary":"done"}}',
        ]

        cases = [
            ("limit_1x1", ["--mutation-guided", "--max-mutation-probes", "1", "--mutation-probe-mutants", "1"], (1, 1)),
            ("zero_probes", ["--mutation-guided", "--max-mutation-probes", "0", "--mutation-probe-mutants", "3"], (0, 0)),
            ("zero_mutants", ["--mutation-guided", "--max-mutation-probes", "2", "--mutation-probe-mutants", "0"], (0, 0)),
            ("disabled_flag", ["--max-mutation-probes", "2", "--mutation-probe-mutants", "2"], (0, 0)),
        ]

        for label, extra_flags, expected_counts in cases:
            with self.subTest(cli_case=label):
                out_dir = self.root / f"cli_exp_{label}"
                mut_calls: List[int] = []

                def fake_normal_eval(**kwargs: Any) -> EvalResult:
                    self.assertTrue(kwargs.get("collect_coverage", True))
                    self.assertTrue(kwargs.get("subtract_boot_baseline", True))
                    return _passing_eval(kwargs["task"])

                def fake_mut_eval(**kwargs: Any) -> EvalResult:
                    self.assertFalse(kwargs.get("collect_coverage", True))
                    self.assertFalse(kwargs.get("subtract_boot_baseline", True))
                    mut_calls.append(1)
                    return _passing_eval(kwargs["task"])

                argv = [
                    "run",
                    "--kernel-dir", str(self.kernel_dir),
                    "--build-dir", str(self.build_dir),
                    "--output-dir", str(out_dir),
                    "--tasks", str(tasks_path),
                    "--task-ids", self.task.task_id,
                    "--mode", "agent",
                    "--backend", "deepseek",
                    "--model", "cli-test-model",
                    "--max-turns", "4",
                    "--no-resume",
                    *extra_flags,
                ]
                with patch(
                    "src.benchmark.run_experiment.create_llm_client",
                    return_value=MockLLMClient(list(base_responses)),
                ), patch(
                    "src.benchmark.evaluate_kunit.evaluate_candidate",
                    side_effect=fake_normal_eval,
                ), patch(
                    "src.benchmark.mutation_eval.evaluate_candidate",
                    side_effect=fake_mut_eval,
                ), contextlib.redirect_stdout(io.StringIO()):
                    rc = cli.main(argv)

                self.assertEqual(rc, 0)
                report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
                agent_row = report["agent_results"][0]
                self.assertEqual(
                    (agent_row["mutation_probes_used"], len(mut_calls)),
                    expected_counts,
                )


if __name__ == "__main__":
    unittest.main()
