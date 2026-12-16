"""Run Baseline vs Agent KUnit experiments and generate JSON + Markdown scorecards.

Examples:
  # Default on Colab (uses existing Gemini subscription via google.colab.ai, zero API key):
  python3 -m src.benchmark.run_experiment \
      --kernel-dir /content/work/linux-6.12 \
      --build-dir /content/work/.kunit_p1 \
      --output-dir /content/drive/MyDrive/Linux-Driver-Agent/experiments/step2_easy_gemini \
      --backend colab_ai \
      --tier easy \
      --max-turns 8

  # Later large-scale benchmark with DeepSeek API:
  DEEPSEEK_API_KEY=... python3 -m src.benchmark.run_experiment \
      --kernel-dir /content/work/linux-6.12 \
      --build-dir /content/work/.kunit_p1 \
      --output-dir /content/drive/MyDrive/Linux-Driver-Agent/experiments/step2_all_deepseek \
      --backend deepseek --model deepseek-chat \
      --tier all \
      --max-turns 8
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.agent.llm_client import BaseLLMClient, create_llm_client
from src.agent.loop import TaskRunResult, run_agent_on_task, run_baseline_on_task
from src.benchmark.evaluate_kunit import EvalResult
from src.benchmark.tasks import DEFAULT_TASKS_PATH, KUnitTask, load_tasks
from src.tools.kernel_tools import EvaluatorFn


TIER_ORDER = ("easy", "medium", "hard")


def _aggregate_metrics(results: List[TaskRunResult]) -> Dict[str, Any]:
    n = len(results)
    if n == 0:
        return {
            "tasks": 0,
            "compiled_count": 0,
            "passed_count": 0,
            "compile_rate_pct": 0.0,
            "pass_rate_pct": 0.0,
            "avg_line_coverage_pct": 0.0,
            "avg_branch_coverage_pct": 0.0,
            "avg_target_line_coverage_pct": 0.0,
            "avg_target_branch_coverage_pct": 0.0,
            "sanitizer_error_count": 0,
            "avg_turns": 0.0,
            "avg_eval_calls": 0.0,
            "total_tokens": 0,
            "total_wall_seconds": 0.0,
        }
    compiled = sum(1 for r in results if r.eval_result.compiled)
    passed = sum(1 for r in results if r.eval_result.kunit_passed)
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
    sanitizer_errors = sum(1 for r in results if r.eval_result.sanitizer_error)
    avg_turns = round(sum(r.turns_used for r in results) / n, 2)
    avg_evals = round(sum(r.eval_calls for r in results) / n, 2)
    total_tokens = sum(r.total_tokens for r in results)
    total_wall = round(sum(r.wall_seconds for r in results), 2)
    return {
        "tasks": n,
        "compiled_count": compiled,
        "passed_count": passed,
        "compile_rate_pct": round((compiled / n) * 100.0, 2),
        "pass_rate_pct": round((passed / n) * 100.0, 2),
        "avg_line_coverage_pct": avg_line,
        "avg_branch_coverage_pct": avg_branch,
        "avg_target_line_coverage_pct": avg_target_line,
        "avg_target_branch_coverage_pct": avg_target_branch,
        "sanitizer_error_count": sanitizer_errors,
        "avg_turns": avg_turns,
        "avg_eval_calls": avg_evals,
        "total_tokens": total_tokens,
        "total_wall_seconds": total_wall,
    }


def _ordered_tiers(results: List[TaskRunResult]) -> List[str]:
    present = {r.tier for r in results}
    ordered = [t for t in TIER_ORDER if t in present]
    for t in sorted(present):
        if t not in ordered:
            ordered.append(t)
    return ordered


def _aggregate_by_tier(results: List[TaskRunResult]) -> Dict[str, Dict[str, Any]]:
    tiers = _ordered_tiers(results)
    return {t: _aggregate_metrics([r for r in results if r.tier == t]) for t in tiers}


def _try_load_cached_result(traj_path: Path, test_path: Path) -> Optional[TaskRunResult]:
    """Load an existing per-task trajectory JSON when resuming; return None if missing/errored."""
    if not traj_path.exists():
        return None
    try:
        data = json.loads(traj_path.read_text(encoding="utf-8"))
        res = TaskRunResult.from_dict(data)
    except Exception:
        return None
    if res.finish_reason == "runtime_error":
        return None
    if res.final_code and not test_path.exists():
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(res.final_code, encoding="utf-8")
    return res


def _make_runtime_error_result(
    mode: str,
    task: KUnitTask,
    llm: BaseLLMClient,
    exc: Exception,
    elapsed_sec: float,
) -> TaskRunResult:
    return TaskRunResult(
        mode=mode,
        task_id=task.task_id,
        tier=task.tier,
        target_file=task.target_file,
        backend=llm.backend_name,
        model=getattr(llm, "model", None) or "unknown",
        turns_used=0,
        eval_calls=0,
        wall_seconds=round(elapsed_sec, 2),
        total_tokens=0,
        eval_result=EvalResult(
            task_id=task.task_id,
            target_file=task.target_file,
            compiled=False,
            kunit_passed=False,
            notes=[f"Runtime error ({type(exc).__name__}): {exc}"],
        ),
        final_code="",
        finish_reason="runtime_error",
        trajectory=[],
    )


def render_markdown_report(
    meta: Dict[str, Any],
    baseline_results: List[TaskRunResult],
    agent_results: List[TaskRunResult],
) -> str:
    b_map = {r.task_id: r for r in baseline_results}
    a_map = {r.task_id: r for r in agent_results}
    task_ids = list(dict.fromkeys([r.task_id for r in baseline_results] + [r.task_id for r in agent_results]))

    b_agg = _aggregate_metrics(baseline_results)
    a_agg = _aggregate_metrics(agent_results)

    lines: List[str] = [
        "# Phase 1 — Baseline vs Agent KUnit Benchmark Report",
        "",
        f"- **Generated at**: `{meta['timestamp']}`",
        f"- **Backend / Model**: `{meta['backend']}` / `{meta['model']}`",
        f"- **Tasks**: `{len(task_ids)}` (`{meta['selection']}`)",
        f"- **Max Agent Turns**: `{meta['max_turns']}`",
        "",
        "## Overall Summary",
        "",
        "| Metric | Baseline (Single-Shot) | Agent (ReAct Self-Repair) | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]

    if baseline_results and agent_results:
        lines.extend(
            [
                f"| Compile Rate | {b_agg['compile_rate_pct']}% ({b_agg['compiled_count']}/{b_agg['tasks']}) | **{a_agg['compile_rate_pct']}%** ({a_agg['compiled_count']}/{a_agg['tasks']}) | {a_agg['compile_rate_pct'] - b_agg['compile_rate_pct']:+.2f}% |",
                f"| KUnit Pass Rate | {b_agg['pass_rate_pct']}% ({b_agg['passed_count']}/{b_agg['tasks']}) | **{a_agg['pass_rate_pct']}%** ({a_agg['passed_count']}/{a_agg['tasks']}) | {a_agg['pass_rate_pct'] - b_agg['pass_rate_pct']:+.2f}% |",
                f"| Avg Line Coverage | {b_agg['avg_line_coverage_pct']}% | **{a_agg['avg_line_coverage_pct']}%** | {a_agg['avg_line_coverage_pct'] - b_agg['avg_line_coverage_pct']:+.2f}% |",
                f"| Avg Branch Coverage | {b_agg['avg_branch_coverage_pct']}% | **{a_agg['avg_branch_coverage_pct']}%** | {a_agg['avg_branch_coverage_pct'] - b_agg['avg_branch_coverage_pct']:+.2f}% |",
                f"| Avg Turns / Eval Calls | 1.0 / 1.0 | {a_agg['avg_turns']} / {a_agg['avg_eval_calls']} | — |",
                f"| Total Tokens | {b_agg['total_tokens']:,} | {a_agg['total_tokens']:,} | — |",
                f"| Total Wall Time | {b_agg['total_wall_seconds']:.1f}s | {a_agg['total_wall_seconds']:.1f}s | — |",
            ]
        )
    elif agent_results:
        lines.extend(
            [
                f"| Compile Rate | — | **{a_agg['compile_rate_pct']}%** ({a_agg['compiled_count']}/{a_agg['tasks']}) | — |",
                f"| KUnit Pass Rate | — | **{a_agg['pass_rate_pct']}%** ({a_agg['passed_count']}/{a_agg['tasks']}) | — |",
                f"| Avg Line Coverage | — | **{a_agg['avg_line_coverage_pct']}%** | — |",
                f"| Avg Branch Coverage | — | **{a_agg['avg_branch_coverage_pct']}%** | — |",
                f"| Avg Turns / Eval Calls | — | {a_agg['avg_turns']} / {a_agg['avg_eval_calls']} | — |",
                f"| Total Tokens | — | {a_agg['total_tokens']:,} | — |",
            ]
        )
    elif baseline_results:
        lines.extend(
            [
                f"| Compile Rate | **{b_agg['compile_rate_pct']}%** ({b_agg['compiled_count']}/{b_agg['tasks']}) | — | — |",
                f"| KUnit Pass Rate | **{b_agg['pass_rate_pct']}%** ({b_agg['passed_count']}/{b_agg['tasks']}) | — | — |",
                f"| Avg Line Coverage | **{b_agg['avg_line_coverage_pct']}%** | — | — |",
                f"| Avg Branch Coverage | **{b_agg['avg_branch_coverage_pct']}%** | — | — |",
                f"| Total Tokens | {b_agg['total_tokens']:,} | — | — |",
            ]
        )

    # Render per-tier breakdown when spanning multiple difficulty tiers
    all_tiers = _ordered_tiers(baseline_results + agent_results)
    if len(all_tiers) >= 2:
        b_tiers = _aggregate_by_tier(baseline_results)
        a_tiers = _aggregate_by_tier(agent_results)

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

    def _fmt(r: Optional[TaskRunResult], show_turns: bool = False) -> str:
        if r is None:
            return "—"
        if r.finish_reason == "runtime_error":
            return "ERR"
        e = r.eval_result
        c = "OK" if e.compiled else "FAIL"
        p = f"PASS({e.tests_passed}/{e.tests_run})" if e.kunit_passed else f"FAIL({e.tests_passed}/{e.tests_run})"
        base = f"{c} / {p} / {e.line_coverage_pct}% / {e.branch_coverage_pct}%"
        return f"{base} / {r.turns_used}t" if show_turns else base

    for tid in task_ids:
        ref = a_map.get(tid) or b_map[tid]
        lines.append(
            f"| `{ref.tier}` | `{tid}` | `{ref.target_file}` | {_fmt(b_map.get(tid))} | {_fmt(a_map.get(tid), show_turns=True)} |"
        )

    return "\n".join(lines) + "\n"


def _write_reports(
    output_dir: Path,
    backend: str,
    model: str,
    selection_label: str,
    max_turns: int,
    modes: List[str],
    baseline_results: List[TaskRunResult],
    agent_results: List[TaskRunResult],
) -> Tuple[Dict[str, Any], str]:
    meta = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "backend": backend,
        "model": model,
        "selection": selection_label,
        "max_turns": max_turns,
        "modes": modes,
    }
    report = {
        "meta": meta,
        "summary": {
            "baseline": _aggregate_metrics(baseline_results),
            "agent": _aggregate_metrics(agent_results),
            "by_tier": {
                "baseline": _aggregate_by_tier(baseline_results),
                "agent": _aggregate_by_tier(agent_results),
            },
        },
        "baseline_results": [r.to_dict() for r in baseline_results],
        "agent_results": [r.to_dict() for r in agent_results],
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_text = render_markdown_report(meta, baseline_results, agent_results)
    (output_dir / "report.md").write_text(md_text, encoding="utf-8")
    return report, md_text


def run_benchmark_experiment(
    tasks: List[KUnitTask],
    llm: BaseLLMClient,
    kernel_dir: Path,
    build_dir: Path,
    output_dir: Path,
    modes: List[str],
    max_turns: int = 12,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    selection_label: str = "custom",
    evaluator_fn: Optional[EvaluatorFn] = None,
    resume: bool = True,
    include_driver_guide: bool = True,
    coverage_target_pct: float = 75.0,
    mutation_guided: bool = False,
    max_mutation_probes: int = 2,
    mutation_probe_mutants: int = 3,
) -> Dict[str, Any]:
    """Run Baseline and/or Agent across selected tasks with per-task checkpointing & resume."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "baseline_tests").mkdir(exist_ok=True)
    (output_dir / "agent_tests").mkdir(exist_ok=True)
    (output_dir / "trajectories").mkdir(exist_ok=True)

    baseline_results: List[TaskRunResult] = []
    agent_results: List[TaskRunResult] = []
    detected_model = getattr(llm, "model", None) or "auto"

    for idx, task in enumerate(tasks, start=1):
        print(f"\n==================== [{idx}/{len(tasks)}] {task.task_id} ({task.tier} | {task.target_file}) ====================")
        if "baseline" in modes:
            b_test_path = output_dir / "baseline_tests" / f"{task.task_id}_test.c"
            b_traj_path = output_dir / "trajectories" / f"{task.task_id}_baseline.json"
            cached = _try_load_cached_result(b_traj_path, b_test_path) if resume else None
            if cached is not None:
                b_res = cached
                ev = b_res.eval_result
                print(
                    f"[Baseline] ⏭️ Resumed cached result for {task.task_id}: "
                    f"compiled={ev.compiled}, passed={ev.kunit_passed} ({ev.tests_passed}/{ev.tests_run}), "
                    f"line={ev.line_coverage_pct}%, branch={ev.branch_coverage_pct}%"
                )
            else:
                print(f"[Baseline] Running single-shot generation for {task.task_id} ...")
                t0 = time.monotonic()
                try:
                    b_res = run_baseline_on_task(
                        task=task,
                        llm=llm,
                        kernel_dir=kernel_dir,
                        build_dir=build_dir,
                        output_test_path=b_test_path,
                        jobs=jobs,
                        timeout_sec=timeout_sec,
                        evaluator_fn=evaluator_fn,
                    )
                except Exception as exc:
                    print(f"  ⚠️ Baseline runtime error on {task.task_id}: {exc}")
                    b_res = _make_runtime_error_result("baseline", task, llm, exc, time.monotonic() - t0)
                b_traj_path.write_text(
                    json.dumps(b_res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
                )
                ev = b_res.eval_result
                print(
                    f"  -> Baseline: compiled={ev.compiled}, passed={ev.kunit_passed} "
                    f"({ev.tests_passed}/{ev.tests_run}), line={ev.line_coverage_pct}%, branch={ev.branch_coverage_pct}%"
                )
            if b_res.model and b_res.model != "unknown":
                detected_model = b_res.model
            baseline_results.append(b_res)

        if "agent" in modes:
            a_test_path = output_dir / "agent_tests" / f"{task.task_id}_test.c"
            a_traj_path = output_dir / "trajectories" / f"{task.task_id}_agent.json"
            cached = _try_load_cached_result(a_traj_path, a_test_path) if resume else None
            if cached is not None:
                a_res = cached
                ev = a_res.eval_result
                print(
                    f"[Agent] ⏭️ Resumed cached result for {task.task_id}: "
                    f"compiled={ev.compiled}, passed={ev.kunit_passed} ({ev.tests_passed}/{ev.tests_run}), "
                    f"line={ev.line_coverage_pct}%, branch={ev.branch_coverage_pct}% (turns={a_res.turns_used})"
                )
            else:
                print(f"[Agent] Running up to {max_turns} turns for {task.task_id} ...")
                t0 = time.monotonic()
                try:
                    a_res = run_agent_on_task(
                        task=task,
                        llm=llm,
                        kernel_dir=kernel_dir,
                        build_dir=build_dir,
                        output_test_path=a_test_path,
                        max_turns=max_turns,
                        jobs=jobs,
                        timeout_sec=timeout_sec,
                        evaluator_fn=evaluator_fn,
                        verbose=True,
                        include_driver_guide=include_driver_guide,
                        coverage_target_pct=coverage_target_pct,
                        mutation_guided=mutation_guided,
                        max_mutation_probes=max_mutation_probes,
                        mutation_probe_mutants=mutation_probe_mutants,
                    )
                except Exception as exc:
                    print(f"  ⚠️ Agent runtime error on {task.task_id}: {exc}")
                    a_res = _make_runtime_error_result("agent", task, llm, exc, time.monotonic() - t0)
                a_traj_path.write_text(
                    json.dumps(a_res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
                )
                ev = a_res.eval_result
                print(
                    f"  -> Agent BEST: compiled={ev.compiled}, passed={ev.kunit_passed} "
                    f"({ev.tests_passed}/{ev.tests_run}), line={ev.line_coverage_pct}%, "
                    f"branch={ev.branch_coverage_pct}% (turns={a_res.turns_used}, evals={a_res.eval_calls})"
                )
            if a_res.model and a_res.model != "unknown":
                detected_model = a_res.model
            agent_results.append(a_res)

        # Save live partial report after EVERY task so Colab disconnects never lose progress!
        _write_reports(
            output_dir=output_dir,
            backend=llm.backend_name,
            model=detected_model,
            selection_label=selection_label,
            max_turns=max_turns,
            modes=modes,
            baseline_results=baseline_results,
            agent_results=agent_results,
        )

    report, md_text = _write_reports(
        output_dir=output_dir,
        backend=llm.backend_name,
        model=detected_model,
        selection_label=selection_label,
        max_turns=max_turns,
        modes=modes,
        baseline_results=baseline_results,
        agent_results=agent_results,
    )
    print("\n" + md_text)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 Baseline vs Agent KUnit experiments."
    )
    parser.add_argument("--kernel-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    parser.add_argument(
        "--tier",
        choices=["easy", "medium", "hard", "medium_hard", "all"],
        default="easy",
        help="Filter tasks by difficulty tier (ignored if --task-ids is set).",
    )
    parser.add_argument(
        "--task-ids",
        default=None,
        help="Comma-separated list of specific task IDs to run (e.g. p1_easy_rational,p1_easy_usb_common).",
    )
    parser.add_argument(
        "--mode",
        choices=["both", "baseline", "agent"],
        default="both",
    )
    parser.add_argument(
        "--backend",
        choices=["colab_ai", "deepseek", "openai_compat", "gemini_api"],
        default="colab_ai",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run all selected tasks from scratch instead of skipping cached trajectories.",
    )
    parser.add_argument(
        "--no-driver-guide",
        action="store_true",
        help="Disable kunit_driver_guide.md injection (for ablation).",
    )
    parser.add_argument(
        "--coverage-target",
        type=float,
        default=75.0,
        help="Minimum line coverage threshold for one-time coverage-guided finish nudge (0 to disable).",
    )
    parser.add_argument(
        "--mutation-guided",
        action="store_true",
        help="Enable Agent v4 Stage 2 mutation-guided assertion hardening (strictly Dev-partition mutants).",
    )
    parser.add_argument(
        "--max-mutation-probes",
        type=int,
        default=2,
        help="Maximum Stage 2 Dev-mutant probes per task when --mutation-guided is enabled.",
    )
    parser.add_argument(
        "--mutation-probe-mutants",
        type=int,
        default=3,
        help="Maximum Dev-partition mutants tested per Stage 2 probe.",
    )

    args = parser.parse_args(argv)

    all_tasks = load_tasks(args.tasks)
    if args.task_ids:
        wanted = [t.strip() for t in args.task_ids.split(",") if t.strip()]
        by_id = {t.task_id: t for t in all_tasks}
        selected = [by_id[tid] for tid in wanted]
        selection_label = f"task_ids={','.join(wanted)}"
    elif args.tier == "all":
        selected = all_tasks
        selection_label = "tier=all"
    elif args.tier == "medium_hard":
        selected = [t for t in all_tasks if t.tier in ("medium", "hard")]
        selection_label = "tier=medium+hard"
    else:
        selected = [t for t in all_tasks if t.tier == args.tier]
        selection_label = f"tier={args.tier}"

    modes = ["baseline", "agent"] if args.mode == "both" else [args.mode]
    llm = create_llm_client(
        backend=args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )

    run_benchmark_experiment(
        tasks=selected,
        llm=llm,
        kernel_dir=Path(args.kernel_dir),
        build_dir=Path(args.build_dir),
        output_dir=Path(args.output_dir),
        modes=modes,
        max_turns=args.max_turns,
        jobs=args.jobs,
        timeout_sec=args.timeout,
        selection_label=selection_label,
        resume=not args.no_resume,
        include_driver_guide=not args.no_driver_guide,
        coverage_target_pct=args.coverage_target,
        mutation_guided=args.mutation_guided,
        max_mutation_probes=args.max_mutation_probes,
        mutation_probe_mutants=args.mutation_probe_mutants,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
