"""Unified benchmark report building, Markdown rendering, atomic writing & crash-safe reconstruction (S6A).

Every report writer consumes pre-computed metrics from `src/benchmark/metrics.py`
so JSON and Markdown outputs are guaranteed numerically identical with zero
secondary recalculation.

Preserves all canonical output paths and legacy top-level fields:
- `report.json` / `report.md` (generation experiments)
- `mutation_report.json` / `mutation_report.md` (mutation testing)
- `human_baseline_report.json` / `human_baseline_report.md` (upstream Linux KUnit reference)
- `regression_report.json` (real historical Linux 6.12.y bug regressions)

All summary writes acquire `SingleWriterReportLock` and perform same-directory
atomic temp-file replacement so concurrent workers or Colab disconnects never
leave truncated or mixed summary reports.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.agent.trajectory import TaskRunResult
from src.benchmark.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    GENERATION_PROTOCOL_VERSION,
    MUTATION_GENERATOR_VERSION,
    SCORING_PROTOCOL_VERSION,
    MixedExperimentError,
    atomic_write_json,
    atomic_write_text,
    read_checkpoint_readonly,
)
from src.benchmark.metrics import (
    TIER_ORDER,
    compute_generation_summary,
    compute_mutation_metrics,
    compute_regression_metrics,
    compute_selection_scope,
    compute_upstream_metrics,
    get_eval_coverage_source,
    is_eval_coverage_collected,
)
from src.evaluation.scoring import SCORING_RULES_VERSION, format_score_pct
from src.kernel.workspace import SingleWriterReportLock


def _fmt_tokens(agg: Dict[str, Any]) -> str:
    if agg.get("token_usage_known", True):
        return f"{int(agg.get('total_tokens', 0)):,}"
    unknown_n = int(agg.get("token_usage_unknown_tasks", 0))
    known_n = int(agg.get("token_usage_known_tasks", 0))
    if known_n > 0:
        return f"Unknown (partial: {int(agg.get('total_tokens', 0)):,}; {unknown_n} unknown)"
    return "Unknown"


def _fmt_collected_cov(
    avg_val: Optional[float],
    avail_count: int,
    total_count: int,
) -> str:
    if avg_val is None or avail_count == 0:
        return f"N/A (0/{total_count} collected)"
    return f"{avg_val}% ({avail_count}/{total_count})"


def _fmt_delta_pct(a_val: Optional[float], b_val: Optional[float]) -> str:
    if a_val is None or b_val is None:
        return "—"
    return f"{a_val - b_val:+.2f}%"


def _ordered_tier_keys(by_tier: Dict[str, Dict[str, Any]]) -> List[str]:
    present = set(by_tier.get("baseline", {}).keys()) | set(by_tier.get("agent", {}).keys())
    ordered = [t for t in TIER_ORDER if t in present]
    for t in sorted(present):
        if t not in ordered:
            ordered.append(t)
    return ordered


def build_generation_report(
    *,
    backend: str,
    model: str,
    selection_label: str,
    max_turns: int,
    modes: List[str],
    baseline_results: Sequence[TaskRunResult],
    agent_results: Sequence[TaskRunResult],
    requested_model: Optional[str] = None,
    allow_mixed_models: bool = False,
    expected_task_count: Optional[int] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Build generation report JSON dict and matching Markdown text from a single metric pass."""
    b_list = list(baseline_results)
    a_list = list(agent_results)
    all_results = b_list + a_list
    completed_results = [r for r in all_results if r.finish_reason != "runtime_error"]
    model_source = completed_results if completed_results else all_results

    observed_backends = list(dict.fromkeys(r.backend for r in all_results if r.backend))
    non_unknown_models = list(
        dict.fromkeys(r.model for r in model_source if r.model and r.model != "unknown")
    )
    observed_models = non_unknown_models or list(
        dict.fromkeys(r.model for r in model_source if r.model)
    )
    observed_requested_models = list(
        dict.fromkeys(r.requested_model for r in all_results if r.requested_model)
    )

    mixed_backends = len(observed_backends) > 1
    mixed_requested = len(observed_requested_models) > 1
    mixed_observed_models = len(observed_models) > 1
    incompatible_mix = mixed_backends or mixed_requested or (
        mixed_observed_models and len(observed_requested_models) != 1
    )
    if incompatible_mix and not allow_mixed_models:
        raise MixedExperimentError(
            "Refusing to merge mixed backends/models into a single report "
            f"(backends={observed_backends}, requested_models={observed_requested_models}, "
            f"observed_models={observed_models}). Use separate output directories per model, "
            "or pass allow_mixed_models=True for grouped reporting.",
            observed_backends=observed_backends,
            observed_requested_models=observed_requested_models,
            observed_models=observed_models,
        )

    if len(observed_backends) == 1:
        report_backend = observed_backends[0]
    elif len(observed_backends) > 1:
        report_backend = f"mixed ({', '.join(observed_backends)})"
    else:
        report_backend = backend

    if len(observed_models) == 1:
        report_model = observed_models[0]
    elif len(observed_models) > 1:
        report_model = f"mixed ({', '.join(observed_models)})"
    else:
        report_model = model

    if len(observed_requested_models) == 1:
        report_requested_model: Optional[str] = observed_requested_models[0]
    elif len(observed_requested_models) > 1:
        report_requested_model = f"mixed ({', '.join(observed_requested_models)})"
    else:
        report_requested_model = requested_model

    selection_scope = compute_selection_scope(
        selection_label=selection_label,
        baseline_results=b_list,
        agent_results=a_list,
        expected_task_count=expected_task_count,
    )
    summary = compute_generation_summary(
        b_list,
        a_list,
        include_backend_model_groups=(mixed_backends or mixed_observed_models),
    )

    meta: Dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "backend": report_backend,
        "model": report_model,
        "requested_model": report_requested_model,
        "observed_backends": observed_backends,
        "observed_models": observed_models,
        "observed_requested_models": observed_requested_models,
        "mixed_backends": mixed_backends,
        "mixed_models": mixed_observed_models,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "scoring_rules_version": SCORING_RULES_VERSION,
        "selection": selection_label,
        "selection_scope": selection_scope,
        "max_turns": max_turns,
        "modes": list(modes),
    }
    if extra_meta:
        meta.update(extra_meta)

    report = {
        "meta": meta,
        "summary": summary,
        "baseline_results": [r.to_dict() for r in b_list],
        "agent_results": [r.to_dict() for r in a_list],
    }
    md_text = render_generation_markdown(meta, summary, b_list, a_list)
    return report, md_text


def render_generation_markdown(
    meta: Dict[str, Any],
    summary: Dict[str, Any],
    baseline_results: Sequence[TaskRunResult],
    agent_results: Sequence[TaskRunResult],
) -> str:
    """Render generation Markdown strictly from pre-computed `summary` (zero recomputation)."""
    b_map = {r.task_id: r for r in baseline_results}
    a_map = {r.task_id: r for r in agent_results}
    task_ids = list(
        dict.fromkeys([r.task_id for r in baseline_results] + [r.task_id for r in agent_results])
    )

    b_agg = summary["baseline"]
    a_agg = summary["agent"]
    scoring_ver = meta.get("scoring_rules_version") or summary.get("scoring_rules_version") or SCORING_RULES_VERSION
    scope = meta.get("selection_scope") or {}

    lines: List[str] = [
        "# Phase 1 — Baseline vs Agent KUnit Benchmark Report",
        "",
        f"- **Generated at**: `{meta['timestamp']}`",
        f"- **Backend / Model**: `{meta['backend']}` / `{meta['model']}`",
    ]
    if meta.get("requested_model") and meta.get("requested_model") != meta.get("model"):
        lines.append(f"- **Requested Model**: `{meta['requested_model']}`")
    if meta.get("mixed_backends") or meta.get("mixed_models"):
        lines.append(
            f"- **Observed Backends / Models**: `{', '.join(meta.get('observed_backends', []))}` / "
            f"`{', '.join(meta.get('observed_models', []))}`"
        )
    lines.extend(
        [
            f"- **Tasks**: `{len(task_ids)}` (`{meta['selection']}`)",
            f"- **Max Agent Turns**: `{meta['max_turns']}`",
            f"- **Scoring Rules Version**: `{scoring_ver}`",
        ]
    )
    if scope.get("scope_note"):
        lines.append(f"- **Selection Scope**: {scope['scope_note']}")
    if meta.get("reconstructed_from_checkpoints"):
        skipped = meta.get("reconstructed_skipped_files") or []
        lines.append(
            f"- **Reconstructed from checkpoints**: `true` (skipped unreadable/incomplete files: `{len(skipped)}`)"
        )

    lines.extend(
        [
            "",
            "## Overall Summary",
            "",
            "| Metric | Baseline (Single-Shot) | Agent (ReAct Self-Repair) | Delta |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )

    has_b = b_agg["tasks"] > 0
    has_a = a_agg["tasks"] > 0

    if has_b and has_a:
        lines.extend(
            [
                f"| Compile Rate | {b_agg['compile_rate_pct']}% ({b_agg['compiled_count']}/{b_agg['tasks']}) | **{a_agg['compile_rate_pct']}%** ({a_agg['compiled_count']}/{a_agg['tasks']}) | {_fmt_delta_pct(a_agg['compile_rate_pct'], b_agg['compile_rate_pct'])} |",
                f"| KUnit Pass Rate | {b_agg['pass_rate_pct']}% ({b_agg['passed_count']}/{b_agg['tasks']}) | **{a_agg['pass_rate_pct']}%** ({a_agg['passed_count']}/{a_agg['tasks']}) | {_fmt_delta_pct(a_agg['pass_rate_pct'], b_agg['pass_rate_pct'])} |",
                f"| Valid / Runtime Errors / Anomalies | {b_agg['valid_tasks']}/{b_agg['tasks']} · err={b_agg['runtime_error_count']} · anom={b_agg['anomaly_count']} | {a_agg['valid_tasks']}/{a_agg['tasks']} · err={a_agg['runtime_error_count']} · anom={a_agg['anomaly_count']} | — |",
                f"| Avg Line Coverage (All Tasks) | {b_agg['avg_line_coverage_pct']}% (denom={b_agg['tasks']}) | **{a_agg['avg_line_coverage_pct']}%** (denom={a_agg['tasks']}) | {_fmt_delta_pct(a_agg['avg_line_coverage_pct'], b_agg['avg_line_coverage_pct'])} |",
                f"| Avg Branch Coverage (All Tasks) | {b_agg['avg_branch_coverage_pct']}% (denom={b_agg['tasks']}) | **{a_agg['avg_branch_coverage_pct']}%** (denom={a_agg['tasks']}) | {_fmt_delta_pct(a_agg['avg_branch_coverage_pct'], b_agg['avg_branch_coverage_pct'])} |",
                f"| Avg Target-Fn Line Coverage (Collected) | {_fmt_collected_cov(b_agg['avg_collected_target_line_coverage_pct'], b_agg['coverage_available_tasks'], b_agg['tasks'])} | **{_fmt_collected_cov(a_agg['avg_collected_target_line_coverage_pct'], a_agg['coverage_available_tasks'], a_agg['tasks'])}** | {_fmt_delta_pct(a_agg['avg_collected_target_line_coverage_pct'], b_agg['avg_collected_target_line_coverage_pct'])} |",
                f"| Avg Turns / Eval Calls | {b_agg['avg_turns']} / {b_agg['avg_eval_calls']} | {a_agg['avg_turns']} / {a_agg['avg_eval_calls']} | — |",
                f"| Total Tokens | {_fmt_tokens(b_agg)} | {_fmt_tokens(a_agg)} | — |",
                f"| Total Wall Time | {b_agg['total_wall_seconds']:.1f}s | {a_agg['total_wall_seconds']:.1f}s | — |",
            ]
        )
    elif has_a:
        lines.extend(
            [
                f"| Compile Rate | — | **{a_agg['compile_rate_pct']}%** ({a_agg['compiled_count']}/{a_agg['tasks']}) | — |",
                f"| KUnit Pass Rate | — | **{a_agg['pass_rate_pct']}%** ({a_agg['passed_count']}/{a_agg['tasks']}) | — |",
                f"| Valid / Runtime Errors / Anomalies | — | {a_agg['valid_tasks']}/{a_agg['tasks']} · err={a_agg['runtime_error_count']} · anom={a_agg['anomaly_count']} | — |",
                f"| Avg Line Coverage (All Tasks) | — | **{a_agg['avg_line_coverage_pct']}%** (denom={a_agg['tasks']}) | — |",
                f"| Avg Branch Coverage (All Tasks) | — | **{a_agg['avg_branch_coverage_pct']}%** (denom={a_agg['tasks']}) | — |",
                f"| Avg Target-Fn Line Coverage (Collected) | — | **{_fmt_collected_cov(a_agg['avg_collected_target_line_coverage_pct'], a_agg['coverage_available_tasks'], a_agg['tasks'])}** | — |",
                f"| Avg Turns / Eval Calls | — | {a_agg['avg_turns']} / {a_agg['avg_eval_calls']} | — |",
                f"| Total Tokens | — | {_fmt_tokens(a_agg)} | — |",
            ]
        )
    elif has_b:
        lines.extend(
            [
                f"| Compile Rate | **{b_agg['compile_rate_pct']}%** ({b_agg['compiled_count']}/{b_agg['tasks']}) | — | — |",
                f"| KUnit Pass Rate | **{b_agg['pass_rate_pct']}%** ({b_agg['passed_count']}/{b_agg['tasks']}) | — | — |",
                f"| Valid / Runtime Errors / Anomalies | {b_agg['valid_tasks']}/{b_agg['tasks']} · err={b_agg['runtime_error_count']} · anom={b_agg['anomaly_count']} | — | — |",
                f"| Avg Line Coverage (All Tasks) | **{b_agg['avg_line_coverage_pct']}%** (denom={b_agg['tasks']}) | — | — |",
                f"| Avg Branch Coverage (All Tasks) | **{b_agg['avg_branch_coverage_pct']}%** (denom={b_agg['tasks']}) | — | — |",
                f"| Avg Target-Fn Line Coverage (Collected) | **{_fmt_collected_cov(b_agg['avg_collected_target_line_coverage_pct'], b_agg['coverage_available_tasks'], b_agg['tasks'])}** | — | — |",
                f"| Avg Turns / Eval Calls | {b_agg['avg_turns']} / {b_agg['avg_eval_calls']} | — | — |",
                f"| Total Tokens | {_fmt_tokens(b_agg)} | — | — |",
            ]
        )
    else:
        lines.append("| Status | No completed tasks (0/0) | No completed tasks (0/0) | — |")

    # Render per-tier breakdown when spanning multiple difficulty tiers
    by_tier = summary.get("by_tier") or {}
    all_tiers = _ordered_tier_keys(by_tier)
    if len(all_tiers) >= 2:
        b_tiers = by_tier.get("baseline") or {}
        a_tiers = by_tier.get("agent") or {}

        def _tier_cell(agg: Optional[Dict[str, Any]], show_turns: bool = False) -> str:
            if not agg or agg["tasks"] == 0:
                return "—"
            base = (
                f"Comp {agg['compile_rate_pct']}% ({agg['compiled_count']}/{agg['tasks']}) · "
                f"Pass {agg['pass_rate_pct']}% ({agg['passed_count']}/{agg['tasks']}) · "
                f"Line {agg['avg_line_coverage_pct']}% · Branch {agg['avg_branch_coverage_pct']}%"
            )
            return f"{base} · {agg['avg_turns']}t" if show_turns else base

        lines.extend(
            [
                "",
                "## By Difficulty Tier",
                "",
                "| Tier | Baseline (Single-Shot) | Agent (ReAct Self-Repair) |",
                "| :--- | :---: | :---: |",
            ]
        )
        for tier in all_tiers:
            lines.append(
                f"| `{tier}` | {_tier_cell(b_tiers.get(tier))} | {_tier_cell(a_tiers.get(tier), show_turns=True)} |"
            )

    lines.extend(
        [
            "",
            "## Per-Task Breakdown",
            "",
            "| Tier | Task ID | Target File | Baseline (Comp / Pass / Line% / Branch%) | Agent (Comp / Pass / Line% / Branch% / Turns) |",
            "| :--- | :--- | :--- | :---: | :---: |",
        ]
    )

    def _fmt_task(r: Optional[TaskRunResult], show_turns: bool = False) -> str:
        if r is None:
            return "—"
        if r.finish_reason == "runtime_error":
            return "ERR"
        e = r.eval_result
        c = "OK" if e.compiled else "FAIL"
        p = (
            f"PASS({e.tests_passed}/{e.tests_run})"
            if e.kunit_passed
            else f"FAIL({e.tests_passed}/{e.tests_run})"
        )
        if not is_eval_coverage_collected(e):
            cov_src = get_eval_coverage_source(e)
            cov_txt = f"N/A({cov_src}) / N/A"
        else:
            cov_txt = f"{e.line_coverage_pct}% / {e.branch_coverage_pct}%"
        base = f"{c} / {p} / {cov_txt}"
        return f"{base} / {r.turns_used}t" if show_turns else base

    for tid in task_ids:
        ref = a_map.get(tid) or b_map[tid]
        lines.append(
            f"| `{ref.tier}` | `{tid}` | `{ref.target_file}` | {_fmt_task(b_map.get(tid))} | {_fmt_task(a_map.get(tid), show_turns=True)} |"
        )

    by_bm = summary.get("by_backend_model")
    if (meta.get("mixed_backends") or meta.get("mixed_models")) and by_bm:
        lines.extend(
            [
                "",
                "## By Backend / Model",
                "",
                "| Backend / Model | Baseline (Comp / Pass / Line%) | Agent (Comp / Pass / Line%) |",
                "| :--- | :---: | :---: |",
            ]
        )
        for label, grp in by_bm.items():
            b_g = grp["baseline"]
            a_g = grp["agent"]
            b_txt = (
                f"{b_g['compile_rate_pct']}% / {b_g['pass_rate_pct']}% / {b_g['avg_line_coverage_pct']}% ({b_g['tasks']})"
                if b_g["tasks"] > 0
                else "—"
            )
            a_txt = (
                f"{a_g['compile_rate_pct']}% / {a_g['pass_rate_pct']}% / {a_g['avg_line_coverage_pct']}% ({a_g['tasks']})"
                if a_g["tasks"] > 0
                else "—"
            )
            lines.append(f"| `{label}` | {b_txt} | {a_txt} |")

    return "\n".join(lines) + "\n"


def write_generation_reports(
    *,
    output_dir: Path,
    backend: str,
    model: str,
    selection_label: str,
    max_turns: int,
    modes: List[str],
    baseline_results: Sequence[TaskRunResult],
    agent_results: Sequence[TaskRunResult],
    requested_model: Optional[str] = None,
    allow_mixed_models: bool = False,
    expected_task_count: Optional[int] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Build and atomically write `report.json` and `report.md` under `SingleWriterReportLock`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report, md_text = build_generation_report(
        backend=backend,
        model=model,
        selection_label=selection_label,
        max_turns=max_turns,
        modes=modes,
        baseline_results=baseline_results,
        agent_results=agent_results,
        requested_model=requested_model,
        allow_mixed_models=allow_mixed_models,
        expected_task_count=expected_task_count,
        extra_meta=extra_meta,
    )
    with SingleWriterReportLock(output_dir, operation="write_experiment_report"):
        atomic_write_json(output_dir / "report.json", report, indent=2)
        atomic_write_text(output_dir / "report.md", md_text, encoding="utf-8")
    return report, md_text


def reconstruct_generation_report_from_checkpoints(
    output_dir: Path,
    *,
    task_order: Optional[Sequence[str]] = None,
    selection_label: str = "reconstructed",
    max_turns: Optional[int] = None,
    modes: Optional[List[str]] = None,
    allow_mixed_models: bool = False,
    expected_task_count: Optional[int] = None,
    write_files: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Crash-safely rebuild `report.json`/`report.md` from verified per-task trajectory files."""
    out_dir = Path(output_dir)
    traj_dir = out_dir / "trajectories"
    baseline_by_id: Dict[str, TaskRunResult] = {}
    agent_by_id: Dict[str, TaskRunResult] = {}
    skipped_files: List[str] = []
    inferred_max_turns: Optional[int] = max_turns

    if traj_dir.is_dir():
        for p in sorted(traj_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                ro = read_checkpoint_readonly(p)
                res = ro.result
            except Exception:
                skipped_files.append(p.name)
                continue
            if not res.task_id or res.mode not in ("baseline", "agent"):
                skipped_files.append(p.name)
                continue
            if inferred_max_turns is None and isinstance(ro.identity, dict):
                agent_cfg = ro.identity.get("agent")
                if isinstance(agent_cfg, dict) and agent_cfg.get("max_turns") is not None:
                    inferred_max_turns = int(agent_cfg["max_turns"])
            if res.mode == "baseline":
                baseline_by_id[res.task_id] = res
            else:
                agent_by_id[res.task_id] = res

    ordered_ids = (
        list(task_order)
        if task_order is not None
        else sorted(set(baseline_by_id.keys()) | set(agent_by_id.keys()))
    )
    b_results = [baseline_by_id[tid] for tid in ordered_ids if tid in baseline_by_id]
    a_results = [agent_by_id[tid] for tid in ordered_ids if tid in agent_by_id]

    eff_modes = list(modes) if modes is not None else (
        (["baseline"] if b_results else []) + (["agent"] if a_results else [])
    )
    all_res = b_results + a_results
    fallback_backend = all_res[0].backend if all_res else "unknown"
    fallback_model = all_res[0].model if all_res else "unknown"
    fallback_req = all_res[0].requested_model if all_res else None

    extra_meta = {
        "reconstructed_from_checkpoints": True,
        "reconstructed_skipped_files": skipped_files,
    }
    if write_files:
        return write_generation_reports(
            output_dir=out_dir,
            backend=fallback_backend,
            model=fallback_model,
            requested_model=fallback_req,
            selection_label=selection_label,
            max_turns=inferred_max_turns if inferred_max_turns is not None else 0,
            modes=eff_modes,
            baseline_results=b_results,
            agent_results=a_results,
            allow_mixed_models=allow_mixed_models,
            expected_task_count=expected_task_count,
            extra_meta=extra_meta,
        )
    return build_generation_report(
        backend=fallback_backend,
        model=fallback_model,
        requested_model=fallback_req,
        selection_label=selection_label,
        max_turns=inferred_max_turns if inferred_max_turns is not None else 0,
        modes=eff_modes,
        baseline_results=b_results,
        agent_results=a_results,
        allow_mixed_models=allow_mixed_models,
        expected_task_count=expected_task_count,
        extra_meta=extra_meta,
    )


# ---------------------------------------------------------------------------
# Mutation Testing Reports
# ---------------------------------------------------------------------------


def render_mutation_markdown(
    meta: Dict[str, Any],
    suite_names: Sequence[str],
    summary: Dict[str, Dict[str, Any]],
    task_records: Sequence[Dict[str, Any]],
) -> str:
    """Render mutation Markdown strictly from pre-computed `summary` & `task_records`."""
    scoring_ver = meta.get("scoring_rules_version") or meta.get("scoring_protocol_version")
    lines = [
        "# Phase 1 Step 3 — Driver Mutation Testing Report (Bug-Catching Verification)",
        "",
        f"- **Generated at**: `{meta.get('timestamp', 'unknown')}`",
        f"- **Tasks evaluated**: `{len(task_records)}`",
        f"- **Max mutants per task**: `{meta.get('max_mutants', 'unknown')}`",
    ]
    if meta.get("partition"):
        lines.append(f"- **Partition**: `{meta['partition']}`")
    if scoring_ver is not None:
        lines.append(f"- **Scoring rules version**: `{scoring_ver}`")
    if meta.get("shared_denominator_policy"):
        denom_val = meta.get("shared_benchmark_denominator")
        denom_txt = str(denom_val) if denom_val is not None else "N/A (not comparable)"
        lines.append(
            f"- **Shared end-to-end denominator**: `{denom_txt}` "
            f"(policy: `{meta['shared_denominator_policy']}`, "
            f"generated candidates: `{meta.get('mutants_generated_total', 'N/A')}`)"
        )
    if meta.get("end_to_end_comparable") is False and meta.get("end_to_end_incomparable_reason"):
        lines.append(
            f"- **Comparability note**: `not comparable` — {meta['end_to_end_incomparable_reason']}"
        )
    lines.extend(
        [
            "",
            "## Overall Bug-Catching Summary",
            "",
            "| Suite | Unmutated Pass | Killed / Valid (Uncomp / Inconc) | Mutation Score (Passing Tasks) | End-to-End Bug Catch Rate (All Tasks) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for sname in suite_names:
        s = summary[sname]
        uncomp = int(s.get("mutants_uncompilable_on_passing_tasks", 0) or 0)
        inconc = int(s.get("mutants_inconclusive_on_passing_tasks", 0) or 0)
        cond_score = format_score_pct(s.get("mutation_score_on_passing_pct"))
        comparable = s.get("end_to_end_comparable", True)
        denom = s.get("shared_benchmark_denominator", s.get("total_benchmark_mutants"))
        e2e_score = format_score_pct(s.get("end_to_end_bug_catch_rate_pct"))
        if comparable and denom is not None:
            e2e_cell = f"**{e2e_score}** ({s['mutants_killed']}/{denom})"
        else:
            e2e_cell = "**N/A** (not comparable)"
        lines.append(
            f"| **{sname}** | {s['unmutated_passing_tasks']}/{s['tasks_evaluated']} "
            f"| {s['mutants_killed']}/{s['valid_mutants_on_passing_tasks']} ({uncomp} / {inconc}) "
            f"| **{cond_score}** "
            f"| {e2e_cell} |"
        )

    lines.extend(
        [
            "",
            "## Per-Task Mutation Breakdown",
            "",
            "| Tier | Task ID | Mutants | " + " | ".join(suite_names) + " |",
            "| :--- | :--- | :---: | " + " | ".join([":---:"] * len(suite_names)) + " |",
        ]
    )
    for tr in task_records:
        cells = []
        suite_map = tr.get("suite_results") or {}
        for sname in suite_names:
            sr = suite_map.get(sname)
            if not sr or not sr.get("unmutated_passed"):
                cells.append("FAIL(unmutated)")
            else:
                sc_str = format_score_pct(sr.get("mutation_score_pct"))
                uncomp = int(sr.get("uncompilable", 0) or 0)
                inconc = int(sr.get("inconclusive", 0) or 0)
                if uncomp > 0 or inconc > 0:
                    cells.append(
                        f"{sc_str} ({sr['killed']}/{sr['valid_mutants']}; uncomp={uncomp}, inconc={inconc})"
                    )
                else:
                    cells.append(f"{sc_str} ({sr['killed']}/{sr['valid_mutants']})")
        lines.append(
            f"| `{tr['tier']}` | `{tr['task_id']}` | {len(tr.get('mutants_generated', []))} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines) + "\n"


def write_mutation_reports(
    output_dir: Path,
    suite_names: Sequence[str],
    max_mutants: int,
    task_records: Sequence[Dict[str, Any]],
    *,
    partition: str = "all",
    common_denominators: Optional[Dict[str, int]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Compute metrics once and atomically write `mutation_report.json` & `mutation_report.md`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suites = list(suite_names)
    records = list(task_records)
    summary, task_denominators, bench_meta = compute_mutation_metrics(
        suites, records, common_denominators=common_denominators
    )
    meta: Dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "suites": suites,
        "max_mutants": max_mutants,
        "partition": partition,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "mutation_generator_version": MUTATION_GENERATOR_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "scoring_rules_version": SCORING_RULES_VERSION,
        "mutants_generated_total": bench_meta["mutants_generated_total"],
        "shared_benchmark_denominator": bench_meta["shared_benchmark_denominator"],
        "shared_denominator_policy": bench_meta["shared_denominator_policy"],
        "end_to_end_comparable": bench_meta["end_to_end_comparable"],
        "end_to_end_incomparable_reason": bench_meta["end_to_end_incomparable_reason"],
    }
    if extra_meta:
        meta.update(extra_meta)
    report = {
        "meta": meta,
        "summary": summary,
        "task_denominators": task_denominators,
        "task_results": records,
    }
    md_text = render_mutation_markdown(meta, suites, summary, records)
    with SingleWriterReportLock(output_dir, operation="write_mutation_report"):
        atomic_write_json(output_dir / "mutation_report.json", report, indent=2)
        atomic_write_text(output_dir / "mutation_report.md", md_text, encoding="utf-8")
    return report, md_text


def reconstruct_mutation_report_from_checkpoints(
    output_dir: Path,
    *,
    suite_names: Optional[Sequence[str]] = None,
    partition: Optional[str] = None,
    max_mutants: Optional[int] = None,
    common_denominators: Optional[Dict[str, int]] = None,
    write_files: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Crash-safely rebuild `mutation_report.json`/`mutation_report.md` from `per_task/*.json`."""
    out_dir = Path(output_dir)
    per_task_dir = out_dir / "per_task"
    records: List[Dict[str, Any]] = []
    skipped_files: List[str] = []
    inferred_suites: List[str] = list(suite_names) if suite_names is not None else []
    inferred_partition = partition
    inferred_max = max_mutants

    if per_task_dir.is_dir():
        for p in sorted(per_task_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                skipped_files.append(p.name)
                continue
            if not isinstance(raw, dict) or not raw.get("task_id") or not isinstance(raw.get("suite_results"), dict):
                skipped_files.append(p.name)
                continue
            cp = raw.get("checkpoint_config")
            if isinstance(cp, dict):
                if inferred_partition is None and cp.get("partition"):
                    inferred_partition = str(cp["partition"])
                if inferred_max is None and cp.get("max_mutants") is not None:
                    inferred_max = int(cp["max_mutants"])
            if suite_names is None:
                for s in raw["suite_results"].keys():
                    if s not in inferred_suites:
                        inferred_suites.append(s)
            records.append(
                {
                    "task_id": raw["task_id"],
                    "tier": raw.get("tier", "unknown"),
                    "target_file": raw.get("target_file", ""),
                    "mutants_generated": raw.get("mutants_generated", []),
                    "suite_results": raw["suite_results"],
                }
            )

    extra_meta = {
        "reconstructed_from_checkpoints": True,
        "reconstructed_skipped_files": skipped_files,
    }
    if write_files:
        return write_mutation_reports(
            output_dir=out_dir,
            suite_names=inferred_suites,
            max_mutants=inferred_max if inferred_max is not None else 0,
            task_records=records,
            partition=inferred_partition or "all",
            common_denominators=common_denominators,
            extra_meta=extra_meta,
        )
    summary, task_denominators, bench_meta = compute_mutation_metrics(
        inferred_suites, records, common_denominators=common_denominators
    )
    meta = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "suites": inferred_suites,
        "max_mutants": inferred_max if inferred_max is not None else 0,
        "partition": inferred_partition or "all",
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "mutation_generator_version": MUTATION_GENERATOR_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "scoring_rules_version": SCORING_RULES_VERSION,
        "mutants_generated_total": bench_meta["mutants_generated_total"],
        "shared_benchmark_denominator": bench_meta["shared_benchmark_denominator"],
        "shared_denominator_policy": bench_meta["shared_denominator_policy"],
        "end_to_end_comparable": bench_meta["end_to_end_comparable"],
        "end_to_end_incomparable_reason": bench_meta["end_to_end_incomparable_reason"],
        **extra_meta,
    }
    report = {
        "meta": meta,
        "summary": summary,
        "task_denominators": task_denominators,
        "task_results": records,
    }
    return report, render_mutation_markdown(meta, inferred_suites, summary, records)


# ---------------------------------------------------------------------------
# Upstream Human Reference Reports
# ---------------------------------------------------------------------------


def render_upstream_markdown(
    meta: Dict[str, Any],
    summary: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
) -> str:
    """Render upstream reference Markdown strictly from pre-computed `summary` & `rows`."""
    n = int(summary["tasks_total"])
    passed_cnt = int(summary["passed_count"])
    scoring_ver = meta.get("scoring_rules_version") or summary.get("scoring_rules_version") or SCORING_RULES_VERSION
    cov_avail = int(summary.get("coverage_available_on_passing", passed_cnt))

    lines = [
        "# Upstream Linux 6.12 Human Maintainer KUnit Reference Report",
        "",
        f"- **Evaluated**: `{n}` upstream-reference tasks (`{passed_cnt}/{n}` compiled & passed in unified harness)",
        f"- **Scoring Rules Version**: `{scoring_ver}`",
        f"- **Avg File Line Coverage (passing, denom={passed_cnt})**: `{summary['avg_line_coverage_on_passing_pct']}%`",
        f"- **Avg Target-Function Line Coverage (passing, denom={passed_cnt})**: `{summary['avg_target_line_coverage_on_passing_pct']}%`",
        f"- **Avg Collected Target-Function Line Coverage**: `{_fmt_collected_cov(summary.get('avg_collected_target_line_coverage_on_passing_pct'), cov_avail, passed_cnt)}`",
        "",
        "| Tier | Task ID | Upstream Test | Mode | Status | File Line% | Target Line% | Branch% |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        st = (
            f"PASS({r['tests_passed']}/{r['tests_run']})"
            if r.get("kunit_passed")
            else (
                "COMPILE_FAIL"
                if not r.get("compiled")
                else f"FAIL({r.get('tests_passed', 0)}/{r.get('tests_run', 0)})"
            )
        )
        cov_st = r.get("coverage_status")
        if cov_st in ("unavailable", "not_requested", "not_run"):
            f_cov = f"N/A({cov_st})"
            t_cov = f"N/A({cov_st})"
            b_cov = "N/A"
        else:
            f_cov = f"{r['line_coverage_pct']}%"
            t_cov = (
                f"{r['target_line_coverage_pct']}%"
                if (r.get("target_lines_total", 0) or 0) > 0
                else f"{r['line_coverage_pct']}%"
            )
            b_cov = f"{r['branch_coverage_pct']}%"
        lines.append(
            f"| `{r['tier']}` | `{r['task_id']}` | `{r['upstream_test_file']}` | `{r['used_integration_mode']}` | "
            f"{st} | {f_cov} | {t_cov} | {b_cov} |"
        )
    return "\n".join(lines) + "\n"


def write_upstream_reports(
    output_dir: Path,
    rows: Sequence[Dict[str, Any]],
    *,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Compute upstream metrics once and atomically write `human_baseline_report.json` & `.md`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    summary = compute_upstream_metrics(row_list)
    meta: Dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tasks_evaluated": len(row_list),
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "scoring_rules_version": SCORING_RULES_VERSION,
    }
    if extra_meta:
        meta.update(extra_meta)
    report = {
        "meta": meta,
        "summary": summary,
        "results": row_list,
    }
    md_text = render_upstream_markdown(meta, summary, row_list)
    with SingleWriterReportLock(output_dir, operation="write_upstream_report"):
        atomic_write_json(output_dir / "human_baseline_report.json", report, indent=2)
        atomic_write_text(output_dir / "human_baseline_report.md", md_text, encoding="utf-8")
    return report, md_text


def reconstruct_upstream_report_from_checkpoints(
    output_dir: Path,
    *,
    write_files: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Crash-safely rebuild `human_baseline_report.json`/`.md` from `per_task/*.json`."""
    out_dir = Path(output_dir)
    per_task_dir = out_dir / "per_task"
    rows: List[Dict[str, Any]] = []
    skipped_files: List[str] = []

    if per_task_dir.is_dir():
        for p in sorted(per_task_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                skipped_files.append(p.name)
                continue
            if not isinstance(raw, dict) or not raw.get("task_id") or "compiled" not in raw:
                skipped_files.append(p.name)
                continue
            rows.append(raw)

    extra_meta = {
        "reconstructed_from_checkpoints": True,
        "reconstructed_skipped_files": skipped_files,
    }
    if write_files:
        return write_upstream_reports(out_dir, rows, extra_meta=extra_meta)
    summary = compute_upstream_metrics(rows)
    meta = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tasks_evaluated": len(rows),
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "scoring_rules_version": SCORING_RULES_VERSION,
        **extra_meta,
    }
    return {"meta": meta, "summary": summary, "results": rows}, render_upstream_markdown(meta, summary, rows)


# ---------------------------------------------------------------------------
# Historical Bug Regression Report
# ---------------------------------------------------------------------------


def write_regression_report(
    output_dir: Path,
    suite_names: Sequence[str],
    total_regressions: int,
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute regression metrics once and atomically write `regression_report.json`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suites = list(suite_names)
    res_list = list(results)
    summary = compute_regression_metrics(suites, total_regressions, res_list)
    report = {
        "meta": {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "suites": suites,
            "total_regressions": total_regressions,
            "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
            "scoring_rules_version": SCORING_RULES_VERSION,
        },
        "summary": summary,
        "results": res_list,
    }
    with SingleWriterReportLock(output_dir, operation="write_regression_report"):
        atomic_write_json(output_dir / "regression_report.json", report, indent=2)
    return report
