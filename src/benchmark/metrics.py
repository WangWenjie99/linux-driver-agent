"""Single-source-of-truth benchmark metrics calculation across all evaluation scenarios (S6A).

Pure calculation module (zero file I/O):
- Generation experiments (`compute_generation_metrics`, `compute_generation_by_tier`,
  `compute_generation_by_backend_model`, `compute_selection_scope`)
- Upstream Linux maintainer reference evaluation (`compute_upstream_metrics`)
- Mutation testing (`compute_mutation_metrics` delegating to `src.evaluation.scoring`)
- Real historical bug regression evaluation (`compute_regression_metrics`)

Key invariants:
- `src/benchmark/reports.py` consumes these pre-computed structures directly with zero
  secondary recomputation, guaranteeing numerical consistency between JSON and Markdown.
- Target-function coverage is preferred when `target_lines_total > 0`, falling back to
  whole-file coverage while explicitly recording the coverage source per task.
- Distinguishes "coverage not collected / unavailable" (`None` / `N/A`) from "collected 0.0%".
- Distinguishes "token usage unknown" (`None` / `Unknown`) from genuine `0` tokens.
- Computes Baseline `avg_turns` and `avg_eval_calls` from actual task results (never hardcoded).
- Records explicit denominators, valid/error/anomaly counts, selection scope, and scoring version.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.agent.trajectory import TaskRunResult
from src.core import EvalResult
from src.evaluation.scoring import (
    SCORING_RULES_VERSION,
    aggregate_mutation_benchmark,
    compute_score_pct,
)


TIER_ORDER: Tuple[str, ...] = ("easy", "medium", "hard")


def is_eval_coverage_collected(ev: EvalResult) -> bool:
    """Return True if coverage was actually collected for `ev` (distinguishes unavailable vs 0%)."""
    status = getattr(ev, "coverage_status", "unknown")
    if status == "available":
        return True
    if status in ("not_requested", "unavailable", "not_run"):
        return False
    # Legacy records without explicit coverage_status
    return bool(ev.lines_total > 0 or ev.gcov_exported or ev.line_coverage_pct > 0.0)


def get_eval_coverage_source(ev: EvalResult) -> str:
    """Classify the effective coverage source for a single EvalResult."""
    status = getattr(ev, "coverage_status", "unknown")
    if status == "not_requested":
        return "not_requested"
    if not is_eval_coverage_collected(ev):
        return "unavailable"
    if ev.target_lines_total > 0:
        return "target_function"
    return "file_fallback"


def get_effective_line_coverage(ev: EvalResult) -> Optional[float]:
    """Return target-function line coverage when available, else file fallback, else None if uncollected."""
    if not is_eval_coverage_collected(ev):
        return None
    if ev.target_lines_total > 0:
        return float(ev.target_line_coverage_pct)
    return float(ev.line_coverage_pct)


def get_effective_branch_coverage(ev: EvalResult) -> Optional[float]:
    """Return target-function branch coverage when available, else file fallback, else None if uncollected."""
    if not is_eval_coverage_collected(ev):
        return None
    if ev.target_branches_total > 0:
        return float(ev.target_branch_coverage_pct)
    return float(ev.branch_coverage_pct)


def is_task_run_anomaly(res: TaskRunResult) -> bool:
    """Return True when a task run hit a runtime error or abnormal execution condition."""
    if res.finish_reason == "runtime_error":
        return True
    ev = res.eval_result
    if ev.qemu_timed_out or ev.kernel_panic or ev.sanitizer_error:
        return True
    if ev.execution_status in ("timed_out", "nonzero_exit"):
        return True
    if ev.test_status in ("incomplete", "timed_out", "nonzero_exit", "kernel_panic", "sanitizer_error"):
        return True
    return False


def ordered_tiers(results: Sequence[TaskRunResult]) -> List[str]:
    present = {r.tier for r in results}
    ordered = [t for t in TIER_ORDER if t in present]
    for t in sorted(present):
        if t not in ordered:
            ordered.append(t)
    return ordered


def compute_generation_metrics(results: Sequence[TaskRunResult]) -> Dict[str, Any]:
    """Compute unified summary metrics for a list of Baseline or Agent TaskRunResults."""
    n = len(results)
    if n == 0:
        return {
            "tasks": 0,
            "valid_tasks": 0,
            "runtime_error_count": 0,
            "anomaly_count": 0,
            "compiled_count": 0,
            "passed_count": 0,
            "compile_rate_pct": 0.0,
            "pass_rate_pct": 0.0,
            "avg_line_coverage_pct": 0.0,
            "avg_branch_coverage_pct": 0.0,
            "avg_target_line_coverage_pct": 0.0,
            "avg_target_branch_coverage_pct": 0.0,
            "avg_collected_line_coverage_pct": None,
            "avg_collected_branch_coverage_pct": None,
            "avg_collected_target_line_coverage_pct": None,
            "avg_collected_target_branch_coverage_pct": None,
            "coverage_available_tasks": 0,
            "coverage_unavailable_tasks": 0,
            "coverage_not_requested_tasks": 0,
            "coverage_source_counts": {
                "target_function": 0,
                "file_fallback": 0,
                "unavailable": 0,
                "not_requested": 0,
            },
            "sanitizer_error_count": 0,
            "avg_turns": 0.0,
            "avg_eval_calls": 0.0,
            "total_tokens": 0,
            "reported_total_tokens": 0,
            "token_usage_known": True,
            "token_usage_known_tasks": 0,
            "token_usage_unknown_tasks": 0,
            "total_wall_seconds": 0.0,
            "denominators": {
                "compile_rate": 0,
                "pass_rate": 0,
                "all_task_coverage": 0,
                "collected_coverage": 0,
                "turns_and_evals": 0,
            },
            "scoring_rules_version": SCORING_RULES_VERSION,
        }

    runtime_errors = sum(1 for r in results if r.finish_reason == "runtime_error")
    valid_tasks = n - runtime_errors
    anomalies = sum(1 for r in results if is_task_run_anomaly(r))
    compiled = sum(1 for r in results if r.eval_result.compiled)
    passed = sum(1 for r in results if r.eval_result.kunit_passed)

    # All-task averages preserved for backwards compatibility with v1.0-v1.2 reports
    avg_line = round(sum(r.eval_result.line_coverage_pct for r in results) / n, 2)
    avg_branch = round(sum(r.eval_result.branch_coverage_pct for r in results) / n, 2)
    avg_target_line = round(
        sum(
            (
                r.eval_result.target_line_coverage_pct
                if r.eval_result.target_lines_total > 0
                else r.eval_result.line_coverage_pct
            )
            for r in results
        )
        / n,
        2,
    )
    avg_target_branch = round(
        sum(
            (
                r.eval_result.target_branch_coverage_pct
                if r.eval_result.target_branches_total > 0
                else r.eval_result.branch_coverage_pct
            )
            for r in results
        )
        / n,
        2,
    )

    # Explicit collected-only coverage separating unavailable/not_requested from real 0.0%
    source_counts = {
        "target_function": 0,
        "file_fallback": 0,
        "unavailable": 0,
        "not_requested": 0,
    }
    collected_line_vals: List[float] = []
    collected_branch_vals: List[float] = []
    collected_eff_line_vals: List[float] = []
    collected_eff_branch_vals: List[float] = []
    for r in results:
        ev = r.eval_result
        src = get_eval_coverage_source(ev)
        source_counts[src] = source_counts.get(src, 0) + 1
        if src in ("target_function", "file_fallback"):
            collected_line_vals.append(float(ev.line_coverage_pct))
            collected_branch_vals.append(float(ev.branch_coverage_pct))
            eff_l = get_effective_line_coverage(ev)
            eff_b = get_effective_branch_coverage(ev)
            if eff_l is not None:
                collected_eff_line_vals.append(eff_l)
            if eff_b is not None:
                collected_eff_branch_vals.append(eff_b)

    cov_avail = len(collected_line_vals)
    avg_collected_line = (
        round(sum(collected_line_vals) / cov_avail, 2) if cov_avail > 0 else None
    )
    avg_collected_branch = (
        round(sum(collected_branch_vals) / cov_avail, 2) if cov_avail > 0 else None
    )
    avg_collected_target_line = (
        round(sum(collected_eff_line_vals) / len(collected_eff_line_vals), 2)
        if collected_eff_line_vals
        else None
    )
    avg_collected_target_branch = (
        round(sum(collected_eff_branch_vals) / len(collected_eff_branch_vals), 2)
        if collected_eff_branch_vals
        else None
    )

    sanitizer_errors = sum(1 for r in results if r.eval_result.sanitizer_error)
    avg_turns = round(sum(r.turns_used for r in results) / n, 2)
    avg_evals = round(sum(r.eval_calls for r in results) / n, 2)
    known_token_tasks = sum(1 for r in results if bool(getattr(r, "token_usage_known", True)))
    unknown_token_tasks = n - known_token_tasks
    token_usage_known = unknown_token_tasks == 0
    total_tokens = sum(
        r.total_tokens for r in results if bool(getattr(r, "token_usage_known", True))
    )
    reported_total_tokens: Optional[int] = total_tokens if token_usage_known else None
    total_wall = round(sum(r.wall_seconds for r in results), 2)

    return {
        "tasks": n,
        "valid_tasks": valid_tasks,
        "runtime_error_count": runtime_errors,
        "anomaly_count": anomalies,
        "compiled_count": compiled,
        "passed_count": passed,
        "compile_rate_pct": round((compiled / n) * 100.0, 2),
        "pass_rate_pct": round((passed / n) * 100.0, 2),
        "avg_line_coverage_pct": avg_line,
        "avg_branch_coverage_pct": avg_branch,
        "avg_target_line_coverage_pct": avg_target_line,
        "avg_target_branch_coverage_pct": avg_target_branch,
        "avg_collected_line_coverage_pct": avg_collected_line,
        "avg_collected_branch_coverage_pct": avg_collected_branch,
        "avg_collected_target_line_coverage_pct": avg_collected_target_line,
        "avg_collected_target_branch_coverage_pct": avg_collected_target_branch,
        "coverage_available_tasks": cov_avail,
        "coverage_unavailable_tasks": source_counts["unavailable"],
        "coverage_not_requested_tasks": source_counts["not_requested"],
        "coverage_source_counts": source_counts,
        "sanitizer_error_count": sanitizer_errors,
        "avg_turns": avg_turns,
        "avg_eval_calls": avg_evals,
        "total_tokens": total_tokens,
        "reported_total_tokens": reported_total_tokens,
        "token_usage_known": token_usage_known,
        "token_usage_known_tasks": known_token_tasks,
        "token_usage_unknown_tasks": unknown_token_tasks,
        "total_wall_seconds": total_wall,
        "denominators": {
            "compile_rate": n,
            "pass_rate": n,
            "all_task_coverage": n,
            "collected_coverage": cov_avail,
            "turns_and_evals": n,
        },
        "scoring_rules_version": SCORING_RULES_VERSION,
    }


def compute_generation_by_tier(results: Sequence[TaskRunResult]) -> Dict[str, Dict[str, Any]]:
    tiers = ordered_tiers(results)
    return {t: compute_generation_metrics([r for r in results if r.tier == t]) for t in tiers}


def compute_generation_by_backend_model(
    baseline_results: Sequence[TaskRunResult],
    agent_results: Sequence[TaskRunResult],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    all_res = list(baseline_results) + list(agent_results)
    keys = list(dict.fromkeys(f"{r.backend}/{r.model}" for r in all_res))
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for key in keys:
        b_sub = [r for r in baseline_results if f"{r.backend}/{r.model}" == key]
        a_sub = [r for r in agent_results if f"{r.backend}/{r.model}" == key]
        grouped[key] = {
            "baseline": compute_generation_metrics(b_sub),
            "agent": compute_generation_metrics(a_sub),
        }
    return grouped


def compute_selection_scope(
    selection_label: str,
    baseline_results: Sequence[TaskRunResult],
    agent_results: Sequence[TaskRunResult],
    *,
    expected_task_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Describe the exact tier/task scope of a generation report so subsets never masquerade as full runs."""
    all_res = list(baseline_results) + list(agent_results)
    task_ids = list(dict.fromkeys(r.task_id for r in all_res))
    tiers = ordered_tiers(all_res)
    is_partial_tier_subset = (
        selection_label != "tier=all"
        and (
            selection_label.startswith("tier=")
            or selection_label.startswith("task_ids=")
            or (len(tiers) == 1 and tiers[0] in TIER_ORDER)
        )
    )
    completed_count = len(task_ids)
    is_partial_completion = (
        expected_task_count is not None and completed_count < expected_task_count
    )
    if is_partial_tier_subset:
        scope_note = (
            f"Subset selection ({selection_label}; tiers={', '.join(tiers) or 'none'}); "
            "do not compare directly against full multi-tier benchmark scores."
        )
    elif is_partial_completion:
        scope_note = (
            f"Partial completion ({completed_count}/{expected_task_count} tasks recorded so far)."
        )
    else:
        scope_note = f"Selection: {selection_label} ({completed_count} tasks; tiers={', '.join(tiers) or 'none'})."

    return {
        "selection_label": selection_label,
        "selected_tiers": tiers,
        "tasks_in_report": completed_count,
        "expected_task_count": expected_task_count,
        "is_partial_tier_subset": is_partial_tier_subset,
        "is_partial_completion": is_partial_completion,
        "scope_note": scope_note,
    }


def compute_generation_summary(
    baseline_results: Sequence[TaskRunResult],
    agent_results: Sequence[TaskRunResult],
    *,
    include_backend_model_groups: bool = False,
) -> Dict[str, Any]:
    """Compute the full structured `summary` section for a generation report."""
    b_metrics = compute_generation_metrics(baseline_results)
    a_metrics = compute_generation_metrics(agent_results)
    summary: Dict[str, Any] = {
        "baseline": b_metrics,
        "agent": a_metrics,
        "by_tier": {
            "baseline": compute_generation_by_tier(baseline_results),
            "agent": compute_generation_by_tier(agent_results),
        },
        "denominators": {
            "baseline": dict(b_metrics["denominators"]),
            "agent": dict(a_metrics["denominators"]),
        },
        "scoring_rules_version": SCORING_RULES_VERSION,
    }
    if include_backend_model_groups:
        summary["by_backend_model"] = compute_generation_by_backend_model(
            baseline_results, agent_results
        )
    return summary


def _upstream_row_coverage_collected(row: Dict[str, Any]) -> bool:
    status = row.get("coverage_status")
    if status == "available":
        return True
    if status in ("not_requested", "unavailable", "not_run"):
        return False
    # Legacy upstream rows without explicit coverage_status
    return bool(
        (row.get("target_lines_total", 0) or 0) > 0
        or (row.get("lines_total", 0) or 0) > 0
        or float(row.get("line_coverage_pct", 0.0) or 0.0) > 0.0
    )


def compute_upstream_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute unified summary metrics for upstream Linux maintainer KUnit reference rows."""
    n = len(rows)
    compiled_cnt = sum(1 for r in rows if r.get("compiled"))
    passed_cnt = sum(1 for r in rows if r.get("kunit_passed"))
    passing_rows = [r for r in rows if r.get("kunit_passed")]
    pn = len(passing_rows)

    anomalies = sum(
        1
        for r in rows
        if r.get("execution_status") in ("timed_out", "nonzero_exit")
        or r.get("test_status") in ("incomplete", "timed_out", "nonzero_exit", "kernel_panic", "sanitizer_error")
    )

    source_counts = {
        "target_function": 0,
        "file_fallback": 0,
        "unavailable": 0,
        "not_requested": 0,
    }
    collected_file_vals: List[float] = []
    collected_target_vals: List[float] = []
    for r in passing_rows:
        cov_st = r.get("coverage_status")
        if cov_st == "not_requested":
            source_counts["not_requested"] += 1
        elif not _upstream_row_coverage_collected(r):
            source_counts["unavailable"] += 1
        else:
            collected_file_vals.append(float(r.get("line_coverage_pct", 0.0) or 0.0))
            if (r.get("target_lines_total", 0) or 0) > 0:
                source_counts["target_function"] += 1
                collected_target_vals.append(float(r.get("target_line_coverage_pct", 0.0) or 0.0))
            else:
                source_counts["file_fallback"] += 1
                collected_target_vals.append(float(r.get("line_coverage_pct", 0.0) or 0.0))

    cov_avail_passing = len(collected_file_vals)

    return {
        "tasks_total": n,
        "compiled_count": compiled_cnt,
        "passed_count": passed_cnt,
        "anomaly_count": anomalies,
        "compile_rate_pct": round((compiled_cnt / n) * 100.0, 2) if n else 0.0,
        "pass_rate_pct": round((passed_cnt / n) * 100.0, 2) if n else 0.0,
        "avg_line_coverage_on_passing_pct": (
            round(sum(float(r.get("line_coverage_pct", 0.0) or 0.0) for r in passing_rows) / pn, 2)
            if pn
            else 0.0
        ),
        "avg_target_line_coverage_on_passing_pct": (
            round(
                sum(
                    (
                        float(r.get("target_line_coverage_pct", 0.0) or 0.0)
                        if (r.get("target_lines_total", 0) or 0) > 0
                        else float(r.get("line_coverage_pct", 0.0) or 0.0)
                    )
                    for r in passing_rows
                )
                / pn,
                2,
            )
            if pn
            else 0.0
        ),
        "avg_collected_line_coverage_on_passing_pct": (
            round(sum(collected_file_vals) / cov_avail_passing, 2)
            if cov_avail_passing > 0
            else None
        ),
        "avg_collected_target_line_coverage_on_passing_pct": (
            round(sum(collected_target_vals) / cov_avail_passing, 2)
            if cov_avail_passing > 0
            else None
        ),
        "coverage_available_on_passing": cov_avail_passing,
        "coverage_unavailable_on_passing": source_counts["unavailable"],
        "coverage_source_counts_on_passing": source_counts,
        "denominators": {
            "compile_rate": n,
            "pass_rate": n,
            "passing_coverage": pn,
            "collected_passing_coverage": cov_avail_passing,
        },
        "scoring_rules_version": SCORING_RULES_VERSION,
    }


def compute_mutation_metrics(
    suite_names: Sequence[str],
    task_records: Sequence[Dict[str, Any]],
    *,
    common_denominators: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Compute unified mutation testing summary via `src.evaluation.scoring`."""
    return aggregate_mutation_benchmark(
        suite_names=list(suite_names),
        task_records=list(task_records),
        common_denominators=common_denominators,
    )


def compute_regression_metrics(
    suite_names: Sequence[str],
    total_regressions: int,
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Compute unified per-suite summary metrics for real historical bug regressions."""
    summary: Dict[str, Dict[str, Any]] = {}
    for sname in suite_names:
        suite_rows = [r["suites"][sname] for r in results if sname in r.get("suites", {})]
        fixed_ok = sum(1 for sr in suite_rows if sr.get("fixed_passed"))
        caught = sum(1 for sr in suite_rows if sr.get("buggy_caught"))
        missed = sum(1 for sr in suite_rows if sr.get("status") == "missed")
        uncomp_cnt = sum(1 for sr in suite_rows if sr.get("status") == "buggy_uncompilable")
        inconc_cnt = sum(1 for sr in suite_rows if sr.get("status") == "inconclusive")
        patch_fail_cnt = sum(1 for sr in suite_rows if sr.get("status") == "patch_failed")
        missing_cnt = sum(1 for sr in suite_rows if sr.get("status") == "missing_test_file")
        empty_cnt = sum(1 for sr in suite_rows if sr.get("status") == "empty_test_file")
        src_fail_cnt = sum(1 for sr in suite_rows if sr.get("status") == "source_test_not_passed")
        fixed_fail_cnt = sum(1 for sr in suite_rows if sr.get("status") == "failed_on_fixed")
        valid_cmp = caught + missed
        anomaly_cnt = sum(1 for sr in suite_rows if bool(sr.get("anomalies")))

        evidence_breakdown: Dict[str, int] = {}
        exclusion_reasons: Dict[str, int] = {}
        for sr in suite_rows:
            if sr.get("buggy_caught"):
                ev_t = str(sr.get("evidence_type") or "unknown")
                evidence_breakdown[ev_t] = evidence_breakdown.get(ev_t, 0) + 1
            elif not sr.get("counts_as_valid", False):
                ex_r = str(sr.get("exclusion_reason") or sr.get("status") or "unknown")
                exclusion_reasons[ex_r] = exclusion_reasons.get(ex_r, 0) + 1

        summary[sname] = {
            "total_regressions": total_regressions,
            "fixed_passed": fixed_ok,
            "real_bugs_caught": caught,
            "missed": missed,
            "buggy_uncompilable": uncomp_cnt,
            "inconclusive": inconc_cnt,
            "patch_failed": patch_fail_cnt,
            "valid_comparisons": valid_cmp,
            "anomaly_count": anomaly_cnt,
            "catch_rate_pct": compute_score_pct(caught, total_regressions),
            "conditional_catch_rate_pct": compute_score_pct(caught, valid_cmp),
            "missing_test_files": missing_cnt,
            "empty_test_files": empty_cnt,
            "source_test_not_passed": src_fail_cnt,
            "failed_on_fixed": fixed_fail_cnt,
            "evidence_breakdown": dict(sorted(evidence_breakdown.items())),
            "exclusion_reasons": dict(sorted(exclusion_reasons.items())),
            "denominators": {
                "end_to_end_catch_rate": total_regressions,
                "conditional_catch_rate": valid_cmp,
                "fixed_passed_total": total_regressions,
            },
            "scoring_rules_version": SCORING_RULES_VERSION,
        }
    return summary
