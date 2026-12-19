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
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.agent.runner import run_agent_task, run_baseline_task
from src.agent.trajectory import TaskRunResult
from src.benchmark.adapters import (
    bind_candidate_evaluator,
    bind_dev_mutation_prober,
)
from src.benchmark.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    GENERATION_PROTOCOL_VERSION,
    SCORING_PROTOCOL_VERSION,
    CheckpointConflictError,
    GenerationCheckpointConfig,
    MixedExperimentError,
    atomic_write_json,
    atomic_write_text,
    build_generation_checkpoint_config,
    check_existing_report_compatibility,
    load_generation_checkpoint,
    publish_generation_artifacts,
)
from src.benchmark.metrics import (
    TIER_ORDER,
    compute_generation_by_backend_model as _group_results_by_backend_model,
    compute_generation_by_tier as _aggregate_by_tier,
    compute_generation_metrics as _aggregate_metrics,
    compute_generation_summary,
    ordered_tiers as _ordered_tiers,
)
from src.benchmark.reports import (
    reconstruct_generation_report_from_checkpoints,
    render_generation_markdown,
    write_generation_reports,
)
from src.benchmark.tasks import DEFAULT_TASKS_PATH, load_tasks
from src.core import EvalResult, EvaluatorFn, KUnitTask, MutantEvalFn, MutationProbeFn
from src.llm import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    BaseLLMClient,
    GenerationConfig,
    create_llm_client,
    get_requested_model,
)


def _try_load_cached_result(
    traj_path: Path,
    test_path: Path,
    expected_config: Optional[GenerationCheckpointConfig] = None,
    *,
    on_conflict: str = "error",
) -> Optional[TaskRunResult]:
    """Load and verify a per-task checkpoint against expected_config.

    Returns a verified TaskRunResult only on an exact identity and C-file match.
    Returns None when missing, retryable (runtime_error), or invalidated under
    on_conflict='rerun'. Raises CheckpointConflictError on conflict when
    on_conflict='error'. Never reuses unverified/legacy checkpoints.
    """
    if on_conflict not in ("error", "rerun"):
        raise ValueError(f"Unsupported on_conflict policy: {on_conflict!r}")
    if expected_config is None:
        return None

    outcome = load_generation_checkpoint(
        traj_path=traj_path,
        test_path=test_path,
        expected_config=expected_config,
    )
    if outcome.status == "hit":
        return outcome.result
    if outcome.status in ("missing", "retryable_error"):
        return None
    if on_conflict == "error":
        raise outcome.to_conflict_error(expected_config.task_id, expected_config.mode)
    return None


def _make_runtime_error_result(
    mode: str,
    task: KUnitTask,
    llm: BaseLLMClient,
    exc: Exception,
    elapsed_sec: float,
) -> TaskRunResult:
    req_model = get_requested_model(llm)
    return TaskRunResult(
        mode=mode,
        task_id=task.task_id,
        tier=task.tier,
        target_file=task.target_file,
        backend=llm.backend_name,
        model=req_model or "unknown",
        requested_model=req_model,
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
    *,
    summary: Optional[Dict[str, Any]] = None,
) -> str:
    """Render generation report Markdown via `src.benchmark.reports` using pre-computed metrics."""
    eff_summary = (
        summary
        if summary is not None
        else compute_generation_summary(
            baseline_results,
            agent_results,
            include_backend_model_groups=bool(
                meta.get("mixed_backends") or meta.get("mixed_models")
            ),
        )
    )
    return render_generation_markdown(meta, eff_summary, baseline_results, agent_results)


def _write_reports(
    output_dir: Path,
    backend: str,
    model: str,
    selection_label: str,
    max_turns: int,
    modes: List[str],
    baseline_results: List[TaskRunResult],
    agent_results: List[TaskRunResult],
    *,
    requested_model: Optional[str] = None,
    allow_mixed_models: bool = False,
    expected_task_count: Optional[int] = None,
) -> Tuple[Dict[str, Any], str]:
    return write_generation_reports(
        output_dir=output_dir,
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
    )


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
    on_conflict: str = "error",
    mutant_evaluator_fn: Optional[MutantEvalFn] = None,
    mutation_probe_fn: Optional[MutationProbeFn] = None,
    generation_config: Optional[GenerationConfig] = None,
) -> Dict[str, Any]:
    """Run Baseline and/or Agent across selected tasks with config-verified checkpointing & resume."""
    if on_conflict not in ("error", "rerun"):
        raise ValueError(f"Unsupported on_conflict policy: {on_conflict!r}")

    effective_gen_cfg = generation_config if generation_config is not None else GenerationConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "baseline_tests").mkdir(exist_ok=True)
    (output_dir / "agent_tests").mkdir(exist_ok=True)
    (output_dir / "trajectories").mkdir(exist_ok=True)

    # Bind real kernel executors in the outer benchmark layer before calling pure Agent runners.
    effective_evaluator_fn: EvaluatorFn = (
        evaluator_fn
        if evaluator_fn is not None
        else bind_candidate_evaluator(
            kernel_dir=Path(kernel_dir),
            build_dir=Path(build_dir),
            jobs=jobs,
            timeout_sec=timeout_sec,
            subtract_boot_baseline=True,
            collect_coverage=True,
        )
    )
    effective_mutation_probe_fn: MutationProbeFn = (
        mutation_probe_fn
        if mutation_probe_fn is not None
        else bind_dev_mutation_prober(
            kernel_dir=Path(kernel_dir),
            build_dir=Path(build_dir),
            jobs=jobs,
            timeout_sec=timeout_sec,
            mutant_evaluator_fn=mutant_evaluator_fn,
        )
    )

    baseline_results: List[TaskRunResult] = []
    agent_results: List[TaskRunResult] = []
    requested_model = get_requested_model(llm)
    fallback_model_label = requested_model or "auto"
    report_compat_checked = False

    def _check_resume_slot(
        mode_name: str,
        task: KUnitTask,
        traj_path: Path,
        test_path: Path,
    ) -> Tuple[GenerationCheckpointConfig, Optional[TaskRunResult]]:
        nonlocal report_compat_checked
        expected_cfg = build_generation_checkpoint_config(
            mode=mode_name,
            task=task,
            llm=llm,
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            timeout_sec=timeout_sec,
            evaluator_fn=evaluator_fn,
            max_turns=max_turns,
            include_driver_guide=include_driver_guide,
            coverage_target_pct=coverage_target_pct,
            mutation_guided=mutation_guided,
            max_mutation_probes=max_mutation_probes,
            mutation_probe_mutants=mutation_probe_mutants,
            generation_config=effective_gen_cfg,
        )
        if not resume:
            return expected_cfg, None

        outcome = load_generation_checkpoint(
            traj_path=traj_path,
            test_path=test_path,
            expected_config=expected_cfg,
        )
        if outcome.status == "hit":
            if outcome.restored_test_file:
                print(
                    f"[{mode_name.capitalize()}] Restored missing {test_path.name} from verified checkpoint."
                )
            return expected_cfg, outcome.result

        if outcome.status == "missing":
            if on_conflict == "error" and not report_compat_checked:
                report_err = check_existing_report_compatibility(output_dir, expected_cfg)
                if report_err is not None:
                    raise report_err
                report_compat_checked = True
            return expected_cfg, None

        if outcome.status == "retryable_error":
            return expected_cfg, None

        if on_conflict == "error":
            raise outcome.to_conflict_error(task.task_id, mode_name)

        print(
            f"[{mode_name.capitalize()}] Invalidating cached checkpoint for {task.task_id} "
            f"({outcome.status}: {outcome.reason}); re-running."
        )
        return expected_cfg, None

    def _run_mode_for_task(
        mode_name: str,
        task: KUnitTask,
        test_path: Path,
        traj_path: Path,
        start_banner: str,
        runner_call: Any,
    ) -> TaskRunResult:
        """Single unified per-task flow: resume check -> execute -> isolate error -> atomic publish."""
        mode_label = mode_name.capitalize()
        expected_cfg, cached = _check_resume_slot(mode_name, task, traj_path, test_path)
        if cached is not None:
            ev = cached.eval_result
            extra = f" (turns={cached.turns_used})" if mode_name == "agent" else ""
            print(
                f"[{mode_label}] ⏭️ Resumed cached result for {task.task_id}: "
                f"compiled={ev.compiled}, passed={ev.kunit_passed} ({ev.tests_passed}/{ev.tests_run}), "
                f"line={ev.line_coverage_pct}%, branch={ev.branch_coverage_pct}%{extra}"
            )
            return cached

        print(start_banner)
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(
            prefix=f".staging_{task.task_id}_", dir=str(test_path.parent)
        ) as staging_dir:
            staging_test_path = Path(staging_dir) / test_path.name
            try:
                result = runner_call(staging_test_path)
            except Exception as exc:
                print(f"  ⚠️ {mode_label} runtime error on {task.task_id}: {exc}")
                result = _make_runtime_error_result(
                    mode_name, task, llm, exc, time.monotonic() - t0
                )
            publish_generation_artifacts(
                result=result,
                config=expected_cfg,
                traj_path=traj_path,
                test_path=test_path,
            )
        ev = result.eval_result
        if mode_name == "agent":
            print(
                f"  -> Agent BEST: compiled={ev.compiled}, passed={ev.kunit_passed} "
                f"({ev.tests_passed}/{ev.tests_run}), line={ev.line_coverage_pct}%, "
                f"branch={ev.branch_coverage_pct}% (turns={result.turns_used}, evals={result.eval_calls})"
            )
        else:
            print(
                f"  -> Baseline: compiled={ev.compiled}, passed={ev.kunit_passed} "
                f"({ev.tests_passed}/{ev.tests_run}), line={ev.line_coverage_pct}%, branch={ev.branch_coverage_pct}%"
            )
        return result

    for idx, task in enumerate(tasks, start=1):
        print(f"\n==================== [{idx}/{len(tasks)}] {task.task_id} ({task.tier} | {task.target_file}) ====================")
        if "baseline" in modes:
            b_res = _run_mode_for_task(
                mode_name="baseline",
                task=task,
                test_path=output_dir / "baseline_tests" / f"{task.task_id}_test.c",
                traj_path=output_dir / "trajectories" / f"{task.task_id}_baseline.json",
                start_banner=f"[Baseline] Running single-shot generation for {task.task_id} ...",
                runner_call=lambda staging_p, t=task: run_baseline_task(
                    task=t,
                    llm=llm,
                    kernel_dir=Path(kernel_dir),
                    output_test_path=staging_p,
                    evaluator_fn=effective_evaluator_fn,
                    generation_config=effective_gen_cfg,
                ),
            )
            baseline_results.append(b_res)

        if "agent" in modes:
            a_res = _run_mode_for_task(
                mode_name="agent",
                task=task,
                test_path=output_dir / "agent_tests" / f"{task.task_id}_test.c",
                traj_path=output_dir / "trajectories" / f"{task.task_id}_agent.json",
                start_banner=f"[Agent] Running up to {max_turns} turns for {task.task_id} ...",
                runner_call=lambda staging_p, t=task: run_agent_task(
                    task=t,
                    llm=llm,
                    kernel_dir=Path(kernel_dir),
                    build_dir=Path(build_dir),
                    output_test_path=staging_p,
                    evaluator_fn=effective_evaluator_fn,
                    max_turns=max_turns,
                    verbose=True,
                    include_driver_guide=include_driver_guide,
                    coverage_target_pct=coverage_target_pct,
                    mutation_guided=mutation_guided,
                    max_mutation_probes=max_mutation_probes,
                    mutation_probe_mutants=mutation_probe_mutants,
                    mutation_probe_fn=effective_mutation_probe_fn,
                    generation_config=effective_gen_cfg,
                ),
            )
            agent_results.append(a_res)

        # Save live partial report after EVERY task so Colab disconnects never lose progress!
        _write_reports(
            output_dir=output_dir,
            backend=llm.backend_name,
            model=fallback_model_label,
            requested_model=requested_model,
            selection_label=selection_label,
            max_turns=max_turns,
            modes=modes,
            baseline_results=baseline_results,
            agent_results=agent_results,
            expected_task_count=len(tasks),
        )

    report, md_text = _write_reports(
        output_dir=output_dir,
        backend=llm.backend_name,
        model=fallback_model_label,
        requested_model=requested_model,
        selection_label=selection_label,
        max_turns=max_turns,
        modes=modes,
        baseline_results=baseline_results,
        agent_results=agent_results,
        expected_task_count=len(tasks),
    )
    print("\n" + md_text)
    return report


def build_parser() -> argparse.ArgumentParser:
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
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature passed to GenerationConfig (default: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum generation tokens passed to GenerationConfig (default: {DEFAULT_MAX_TOKENS}).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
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

    kdir = Path(args.kernel_dir)
    bdir = Path(args.build_dir)
    real_evaluator = bind_candidate_evaluator(
        kernel_dir=kdir,
        build_dir=bdir,
        jobs=args.jobs,
        timeout_sec=args.timeout,
        subtract_boot_baseline=True,
        collect_coverage=True,
    )
    real_prober = bind_dev_mutation_prober(
        kernel_dir=kdir,
        build_dir=bdir,
        jobs=args.jobs,
        timeout_sec=args.timeout,
    )

    try:
        run_benchmark_experiment(
            tasks=selected,
            llm=llm,
            kernel_dir=kdir,
            build_dir=bdir,
            output_dir=Path(args.output_dir),
            modes=modes,
            max_turns=args.max_turns,
            jobs=args.jobs,
            timeout_sec=args.timeout,
            selection_label=selection_label,
            evaluator_fn=real_evaluator,
            resume=not args.no_resume,
            include_driver_guide=not args.no_driver_guide,
            coverage_target_pct=args.coverage_target,
            mutation_guided=args.mutation_guided,
            max_mutation_probes=args.max_mutation_probes,
            mutation_probe_mutants=args.mutation_probe_mutants,
            mutation_probe_fn=real_prober,
            generation_config=GenerationConfig(
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            ),
        )
    except (CheckpointConflictError, MixedExperimentError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
