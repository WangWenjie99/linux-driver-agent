"""Offline unit tests for S6A: unified per-task orchestration, single-source metrics & reports.

Covers:
- `baseline`, `agent`, and `both` modes with actual Baseline `avg_turns`/`avg_eval_calls` (not hardcoded 1.0/1.0)
- Single-tier subset scope warnings vs multi-tier breakdowns
- Zero valid samples, runtime errors, anomalies, unknown vs 0 tokens, and coverage unavailable vs collected 0%
- Target-function coverage preferred with explicit file fallback and legacy record handling
- Unified orchestration loop in `run_experiment.py` (resume, failure isolation, live report updates)
- Crash-safe report reconstruction from per-task checkpoints (generation, mutation, upstream) skipping corrupt files
- Strict JSON == Markdown numerical consistency & preserved canonical report filenames
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.agent.trajectory import TaskRunResult
from src.benchmark.checkpoints import (
    build_generation_checkpoint_config,
    publish_generation_artifacts,
)
from src.benchmark.metrics import (
    compute_generation_metrics,
    compute_generation_summary,
    compute_regression_metrics,
    compute_upstream_metrics,
)
from src.benchmark.reports import (
    build_generation_report,
    reconstruct_generation_report_from_checkpoints,
    reconstruct_mutation_report_from_checkpoints,
    reconstruct_upstream_report_from_checkpoints,
    write_generation_reports,
    write_mutation_reports,
    write_regression_report,
    write_upstream_reports,
)
from src.benchmark.run_experiment import run_benchmark_experiment
from src.core import EvalResult, KUnitTask
from src.llm import MockLLMClient


def _make_task(task_id: str, tier: str = "easy") -> KUnitTask:
    return KUnitTask(
        task_id=task_id,
        tier=tier,
        subsystem="drivers/rtc",
        target_file="drivers/rtc/lib.c",
        target_obj="drivers/rtc/lib.o",
        source_lines=40,
        headers=["linux/rtc.h"],
        target_functions=["rtc_month_days"],
    )


def _make_run_result(
    *,
    mode: str,
    task_id: str,
    tier: str = "easy",
    compiled: bool = True,
    kunit_passed: bool = True,
    line_cov: float = 80.0,
    branch_cov: float = 70.0,
    lines_total: int = 20,
    target_line_cov: float = 0.0,
    target_lines_total: int = 0,
    coverage_status: str = "available",
    turns_used: int = 1,
    eval_calls: int = 1,
    total_tokens: int = 100,
    token_usage_known: bool = True,
    finish_reason: str = "agent_finished",
    execution_status: str = "completed",
    test_status: str = "passed",
    backend: str = "mock",
    model: str = "mock-llm",
) -> TaskRunResult:
    ev = EvalResult(
        task_id=task_id,
        target_file="drivers/rtc/lib.c",
        compiled=compiled,
        kunit_passed=kunit_passed,
        tests_run=2 if compiled else 0,
        tests_passed=2 if kunit_passed else 0,
        tests_failed=0 if kunit_passed else (2 if compiled else 0),
        line_coverage_pct=line_cov,
        lines_covered=int(round(lines_total * line_cov / 100.0)),
        lines_total=lines_total,
        branch_coverage_pct=branch_cov,
        target_line_coverage_pct=target_line_cov,
        target_lines_total=target_lines_total,
        gcov_exported=(coverage_status == "available"),
        execution_status=execution_status,
        test_status=test_status,
        outcome_reason="passed" if kunit_passed else "assertion_failed",
        coverage_status=coverage_status,
        ktap_completed=(execution_status == "completed" and compiled),
    )
    return TaskRunResult(
        mode=mode,
        task_id=task_id,
        tier=tier,
        target_file="drivers/rtc/lib.c",
        backend=backend,
        model=model,
        requested_model=model,
        turns_used=turns_used,
        eval_calls=eval_calls,
        wall_seconds=1.5,
        total_tokens=total_tokens,
        token_usage_known=token_usage_known,
        eval_result=ev,
        final_code="/* c */" if finish_reason != "runtime_error" else "",
        finish_reason=finish_reason,
    )


class TestS6AMetricsAndUnifiedReports(unittest.TestCase):
    def test_generation_metrics_distinguish_unavailable_vs_zero_coverage_tokens_and_actual_baseline_calls(self) -> None:
        # 1. Unavailable coverage vs genuinely collected 0.0% coverage
        r_unavail = _make_run_result(
            mode="baseline",
            task_id="t1",
            line_cov=0.0,
            lines_total=0,
            coverage_status="unavailable",
            turns_used=1,
            eval_calls=1,
            total_tokens=0,
            token_usage_known=False,
        )
        m_unavail = compute_generation_metrics([r_unavail])
        self.assertIsNone(m_unavail["avg_collected_line_coverage_pct"])
        self.assertIsNone(m_unavail["avg_collected_target_line_coverage_pct"])
        self.assertEqual(m_unavail["coverage_available_tasks"], 0)
        self.assertEqual(m_unavail["coverage_unavailable_tasks"], 1)
        self.assertEqual(m_unavail["coverage_source_counts"]["unavailable"], 1)
        self.assertFalse(m_unavail["token_usage_known"])
        self.assertIsNone(m_unavail["reported_total_tokens"])

        r_zero_cov = _make_run_result(
            mode="baseline",
            task_id="t2",
            line_cov=0.0,
            branch_cov=0.0,
            lines_total=25,
            coverage_status="available",
            turns_used=1,
            eval_calls=1,
            total_tokens=0,
            token_usage_known=True,
        )
        m_zero = compute_generation_metrics([r_zero_cov])
        self.assertEqual(m_zero["avg_collected_line_coverage_pct"], 0.0)
        self.assertEqual(m_zero["avg_collected_target_line_coverage_pct"], 0.0)
        self.assertEqual(m_zero["coverage_available_tasks"], 1)
        self.assertEqual(m_zero["coverage_source_counts"]["file_fallback"], 1)
        self.assertTrue(m_zero["token_usage_known"])
        self.assertEqual(m_zero["reported_total_tokens"], 0)

        # 2. Target-function coverage preferred when target_lines_total > 0, else file fallback
        r_target = _make_run_result(
            mode="agent",
            task_id="t3",
            line_cov=50.0,
            lines_total=100,
            target_line_cov=90.0,
            target_lines_total=20,
            coverage_status="available",
            turns_used=4,
            eval_calls=2,
        )
        r_fallback = _make_run_result(
            mode="agent",
            task_id="t4",
            line_cov=60.0,
            lines_total=30,
            target_line_cov=0.0,
            target_lines_total=0,
            coverage_status="available",
            turns_used=2,
            eval_calls=1,
        )
        m_mix = compute_generation_metrics([r_target, r_fallback])
        self.assertEqual(m_mix["coverage_source_counts"]["target_function"], 1)
        self.assertEqual(m_mix["coverage_source_counts"]["file_fallback"], 1)
        self.assertEqual(m_mix["avg_collected_target_line_coverage_pct"], 75.0)
        self.assertEqual(m_mix["avg_collected_line_coverage_pct"], 55.0)

        # 3. Actual Baseline turns/eval_calls computed from results (e.g. 1 ok + 1 runtime_error -> 0.5 / 0.5)
        r_err = _make_run_result(
            mode="baseline",
            task_id="t_err",
            compiled=False,
            kunit_passed=False,
            line_cov=0.0,
            lines_total=0,
            coverage_status="not_run",
            turns_used=0,
            eval_calls=0,
            finish_reason="runtime_error",
            execution_status="not_run",
            test_status="not_run",
        )
        rep, md = build_generation_report(
            backend="mock",
            model="mock-llm",
            selection_label="tier=easy",
            max_turns=6,
            modes=["baseline", "agent"],
            baseline_results=[r_zero_cov, r_err],
            agent_results=[r_target, r_fallback],
        )
        self.assertEqual(rep["summary"]["baseline"]["avg_turns"], 0.5)
        self.assertEqual(rep["summary"]["baseline"]["avg_eval_calls"], 0.5)
        self.assertEqual(rep["summary"]["baseline"]["valid_tasks"], 1)
        self.assertEqual(rep["summary"]["baseline"]["runtime_error_count"], 1)
        self.assertIn("| Avg Turns / Eval Calls | 0.5 / 0.5 | 3.0 / 1.5 | — |", md)
        self.assertNotIn("| Avg Turns / Eval Calls | 1.0 / 1.0 |", md)
        # Single-tier subset warning present so it cannot masquerade as full multi-tier run
        self.assertTrue(rep["meta"]["selection_scope"]["is_partial_tier_subset"])
        self.assertIn("Subset selection (tier=easy", md)

    def test_modes_empty_legacy_and_multi_tier_json_markdown_consistency(self) -> None:
        # Zero valid samples / empty report
        rep_empty, md_empty = build_generation_report(
            backend="mock",
            model="mock-llm",
            selection_label="empty",
            max_turns=4,
            modes=["both"],
            baseline_results=[],
            agent_results=[],
        )
        self.assertEqual(rep_empty["summary"]["baseline"]["tasks"], 0)
        self.assertIsNone(rep_empty["summary"]["baseline"]["avg_collected_line_coverage_pct"])
        self.assertIn("No completed tasks (0/0)", md_empty)

        # Legacy record (coverage_status='unknown', lines_total=10) still treated as collected
        r_legacy = _make_run_result(
            mode="baseline",
            task_id="legacy_1",
            tier="easy",
            line_cov=72.5,
            lines_total=10,
            coverage_status="unknown",
        )
        r_med = _make_run_result(
            mode="agent",
            task_id="med_1",
            tier="medium",
            line_cov=84.0,
            lines_total=20,
            target_line_cov=92.0,
            target_lines_total=12,
            coverage_status="available",
            turns_used=3,
            eval_calls=2,
        )
        # baseline-only
        rep_b, md_b = build_generation_report(
            backend="mock",
            model="mock-llm",
            selection_label="tier=easy",
            max_turns=4,
            modes=["baseline"],
            baseline_results=[r_legacy],
            agent_results=[],
        )
        self.assertEqual(rep_b["summary"]["baseline"]["avg_collected_line_coverage_pct"], 72.5)
        self.assertIn("72.5% (1/1)", md_b)
        self.assertIn("1.0 / 1.0", md_b)

        # agent-only
        rep_a, md_a = build_generation_report(
            backend="mock",
            model="mock-llm",
            selection_label="tier=medium",
            max_turns=4,
            modes=["agent"],
            baseline_results=[],
            agent_results=[r_med],
        )
        self.assertIn("92.0% (1/1)", md_a)
        self.assertIn("3.0 / 2.0", md_a)

        # multi-tier both -> JSON and Markdown match exact numbers
        rep_multi, md_multi = build_generation_report(
            backend="mock",
            model="mock-llm",
            selection_label="tier=all",
            max_turns=8,
            modes=["baseline", "agent"],
            baseline_results=[r_legacy],
            agent_results=[r_med],
        )
        self.assertIn("## By Difficulty Tier", md_multi)
        self.assertIn("`easy`", md_multi)
        self.assertIn("`medium`", md_multi)
        self.assertEqual(
            rep_multi["summary"]["by_tier"]["baseline"]["easy"]["compile_rate_pct"], 100.0
        )
        self.assertEqual(
            rep_multi["summary"]["by_tier"]["agent"]["medium"]["avg_turns"], 3.0
        )

    def test_unified_orchestration_and_crash_safe_checkpoint_reconstruction(self) -> None:
        t1 = _make_task("s6a_t1", tier="easy")
        t2 = _make_task("s6a_t2", tier="medium")
        valid_c = "#include <kunit/test.h>\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            out = root / "exp"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            (kdir / "drivers" / "rtc" / "lib.c").write_text("int rtc_month_days(int m, int y) { return 31; }\n")
            bdir.mkdir()

            call_idx = {"n": 0}

            def flaky_eval(task: KUnitTask, code: str) -> EvalResult:
                call_idx["n"] += 1
                if task.task_id == "s6a_t2" and call_idx["n"] == 2:
                    raise RuntimeError("Simulated evaluator crash on t2 baseline")
                return EvalResult(
                    task_id=task.task_id,
                    target_file=task.target_file,
                    compiled=True,
                    kunit_passed=True,
                    tests_run=1,
                    tests_passed=1,
                    line_coverage_pct=85.0,
                    lines_covered=17,
                    lines_total=20,
                    target_line_coverage_pct=90.0,
                    target_lines_covered=9,
                    target_lines_total=10,
                    gcov_exported=True,
                    execution_status="completed",
                    test_status="passed",
                    outcome_reason="passed",
                    coverage_status="available",
                    ktap_completed=True,
                )

            llm = MockLLMClient(
                [
                    f"```c\n{valid_c}\n```",
                    f"```c\n{valid_c}\n```",
                ]
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rep = run_benchmark_experiment(
                    tasks=[t1, t2],
                    llm=llm,
                    kernel_dir=kdir,
                    build_dir=bdir,
                    output_dir=out,
                    modes=["baseline"],
                    max_turns=4,
                    selection_label="tier=all",
                    evaluator_fn=flaky_eval,
                )

            # Task 1 succeeded, Task 2 isolated as runtime_error, actual avg_turns = 0.5 / 0.5
            self.assertEqual(rep["summary"]["baseline"]["tasks"], 2)
            self.assertEqual(rep["summary"]["baseline"]["valid_tasks"], 1)
            self.assertEqual(rep["summary"]["baseline"]["runtime_error_count"], 1)
            self.assertEqual(rep["summary"]["baseline"]["avg_turns"], 0.5)
            self.assertTrue((out / "report.json").exists())
            self.assertTrue((out / "report.md").exists())

            # Simulate disconnect: delete summary reports and leave a corrupted trajectory file
            (out / "report.json").unlink()
            (out / "report.md").unlink()
            (out / "trajectories" / "corrupted_partial_agent.json").write_text("{broken json", encoding="utf-8")

            rec_rep, rec_md = reconstruct_generation_report_from_checkpoints(
                out,
                task_order=["s6a_t1", "s6a_t2"],
                selection_label="tier=all",
                expected_task_count=2,
            )
            self.assertTrue(rec_rep["meta"]["reconstructed_from_checkpoints"])
            self.assertEqual(rec_rep["meta"]["reconstructed_skipped_files"], ["corrupted_partial_agent.json"])
            self.assertEqual(rec_rep["summary"]["baseline"]["passed_count"], 1)
            self.assertEqual(rec_rep["summary"]["baseline"]["runtime_error_count"], 1)
            self.assertTrue((out / "report.json").exists())
            self.assertTrue((out / "report.md").exists())
            self.assertIn("Reconstructed from checkpoints", rec_md)

    def test_mutation_upstream_and_regression_reports_paths_reconstruct_and_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Mutation report + reconstruction from per_task
            m_dir = root / "mut"
            (m_dir / "per_task").mkdir(parents=True)
            tr_rec = {
                "task_id": "t1",
                "tier": "easy",
                "target_file": "drivers/rtc/lib.c",
                "mutants_generated": [{"mutant_id": "m1"}, {"mutant_id": "m2"}],
                "suite_results": {
                    "agent_v4": {
                        "unmutated_passed": True,
                        "killed": 1,
                        "survived": 1,
                        "uncompilable": 0,
                        "inconclusive": 0,
                        "valid_mutants": 2,
                        "mutation_score_pct": 50.0,
                        "outcomes": [],
                    }
                },
                "checkpoint_config": {"partition": "heldout", "max_mutants": 5},
            }
            (m_dir / "per_task" / "t1.json").write_text(json.dumps(tr_rec), encoding="utf-8")
            (m_dir / "per_task" / "broken.json").write_text("not-json", encoding="utf-8")

            m_rep, m_md = reconstruct_mutation_report_from_checkpoints(m_dir)
            self.assertTrue((m_dir / "mutation_report.json").exists())
            self.assertTrue((m_dir / "mutation_report.md").exists())
            self.assertEqual(m_rep["meta"]["partition"], "heldout")
            self.assertEqual(m_rep["meta"]["reconstructed_skipped_files"], ["broken.json"])
            self.assertEqual(m_rep["summary"]["agent_v4"]["mutation_score_on_passing_pct"], 50.0)
            self.assertIn("**50.0%**", m_md)

            # 2. Upstream human report + unavailable vs collected coverage + reconstruction
            u_dir = root / "up"
            (u_dir / "per_task").mkdir(parents=True)
            u_row_ok = {
                "task_id": "u1",
                "tier": "easy",
                "subsystem": "drivers/rtc",
                "target_file": "drivers/rtc/lib.c",
                "upstream_test_file": "drivers/rtc/lib_test.c",
                "used_integration_mode": "standalone",
                "compiled": True,
                "kunit_passed": True,
                "tests_run": 3,
                "tests_passed": 3,
                "tests_failed": 0,
                "line_coverage_pct": 60.0,
                "lines_total": 30,
                "branch_coverage_pct": 50.0,
                "target_line_coverage_pct": 80.0,
                "target_lines_total": 10,
                "coverage_status": "available",
            }
            u_row_unavail = {
                "task_id": "u2",
                "tier": "medium",
                "subsystem": "drivers/clk",
                "target_file": "drivers/clk/clk-gate.c",
                "upstream_test_file": "drivers/clk/clk-gate_kunit_test.c",
                "used_integration_mode": "standalone",
                "compiled": True,
                "kunit_passed": True,
                "tests_run": 2,
                "tests_passed": 2,
                "tests_failed": 0,
                "line_coverage_pct": 0.0,
                "lines_total": 0,
                "branch_coverage_pct": 0.0,
                "target_line_coverage_pct": 0.0,
                "target_lines_total": 0,
                "coverage_status": "unavailable",
            }
            (u_dir / "per_task" / "u1.json").write_text(json.dumps(u_row_ok), encoding="utf-8")
            (u_dir / "per_task" / "u2.json").write_text(json.dumps(u_row_unavail), encoding="utf-8")
            (u_dir / "per_task" / "bad.json").write_text("{", encoding="utf-8")

            u_rep, u_md = reconstruct_upstream_report_from_checkpoints(u_dir)
            self.assertTrue((u_dir / "human_baseline_report.json").exists())
            self.assertTrue((u_dir / "human_baseline_report.md").exists())
            self.assertEqual(u_rep["summary"]["coverage_available_on_passing"], 1)
            self.assertEqual(u_rep["summary"]["coverage_unavailable_on_passing"], 1)
            self.assertEqual(u_rep["summary"]["avg_collected_target_line_coverage_on_passing_pct"], 80.0)
            self.assertIn("80.0% (1/2)", u_md)
            self.assertIn("N/A(unavailable)", u_md)
            self.assertEqual(u_rep["meta"]["reconstructed_skipped_files"], ["bad.json"])

            # 3. Regression report canonical path & explicit denominators
            r_dir = root / "reg"
            reg_rows = [
                {
                    "regression_id": "reg1",
                    "task_id": "t1",
                    "commit_sha": "abc123",
                    "subject": "fix bug",
                    "suites": {
                        "agent_v4": {
                            "fixed_passed": True,
                            "buggy_caught": True,
                            "status": "caught",
                            "evidence_type": "assertion_failed",
                            "anomalies": [],
                            "counts_as_valid": True,
                        }
                    },
                },
                {
                    "regression_id": "reg2",
                    "task_id": "t2",
                    "commit_sha": "def456",
                    "subject": "fix bug 2",
                    "suites": {
                        "agent_v4": {
                            "fixed_passed": True,
                            "buggy_caught": False,
                            "status": "inconclusive",
                            "exclusion_reason": "timed_out",
                            "anomalies": ["qemu_timed_out"],
                            "counts_as_valid": False,
                        }
                    },
                },
            ]
            r_rep = write_regression_report(r_dir, ["agent_v4"], 2, reg_rows)
            self.assertTrue((r_dir / "regression_report.json").exists())
            s = r_rep["summary"]["agent_v4"]
            self.assertEqual(s["denominators"]["end_to_end_catch_rate"], 2)
            self.assertEqual(s["denominators"]["conditional_catch_rate"], 1)
            self.assertEqual(s["catch_rate_pct"], 50.0)
            self.assertEqual(s["conditional_catch_rate_pct"], 100.0)
            self.assertEqual(s["anomaly_count"], 1)


if __name__ == "__main__":
    unittest.main()
