"""Legacy compatibility shell for Baseline and ReAct Agent entrypoints (S5A).

Pure injected execution lives in `src.agent.runner` (`run_baseline_task`, `run_agent_task`,
`AgentTurnExecutor`), which has zero dependency on `src.benchmark`. This module preserves
existing import paths (`TurnRecord`, `TaskRunResult`, `compact_old_tool_observations`,
`run_baseline_on_task`, `run_agent_on_task`) and assembles default bound executors via
`src.benchmark.adapters` only when direct legacy callers omit `evaluator_fn` or
`mutation_probe_fn`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.agent.context import AgentContext, compact_old_tool_observations
from src.agent.runner import (
    AgentTurnExecutor,
    _log_turn_event,
    run_agent_task,
    run_baseline_task,
)
from src.agent.trajectory import (
    TaskRunResult,
    TrajectoryRecorder,
    TurnRecord,
    summarize_action_args,
)
from src.benchmark.adapters import (
    bind_candidate_evaluator,
    bind_dev_mutation_prober,
)
from src.core import (
    EvalResult,
    EvaluatorFn,
    KUnitTask,
    MutantEvalFn,
    MutationProbeFn,
)
from src.llm.base import BaseLLMClient, GenerationConfig


# Backward-compatible helper alias
_summarize_args = summarize_action_args


def run_baseline_on_task(
    task: KUnitTask,
    llm: BaseLLMClient,
    kernel_dir: Path,
    build_dir: Path,
    output_test_path: Path,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    evaluator_fn: Optional[EvaluatorFn] = None,
    generation_config: Optional[GenerationConfig] = None,
) -> TaskRunResult:
    """Single-shot Baseline (legacy signature; binds real KUnit evaluator when omitted)."""
    effective_evaluator: EvaluatorFn = (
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
    return run_baseline_task(
        task=task,
        llm=llm,
        kernel_dir=Path(kernel_dir),
        output_test_path=output_test_path,
        evaluator_fn=effective_evaluator,
        generation_config=generation_config,
    )


def run_agent_on_task(
    task: KUnitTask,
    llm: BaseLLMClient,
    kernel_dir: Path,
    build_dir: Path,
    output_test_path: Path,
    max_turns: int = 12,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    evaluator_fn: Optional[EvaluatorFn] = None,
    verbose: bool = True,
    include_driver_guide: bool = True,
    coverage_target_pct: float = 75.0,
    compact_context: bool = True,
    mutation_guided: bool = False,
    max_mutation_probes: int = 2,
    mutation_probe_mutants: int = 3,
    mutant_evaluator_fn: Optional[MutantEvalFn] = None,
    mutation_probe_fn: Optional[MutationProbeFn] = None,
    generation_config: Optional[GenerationConfig] = None,
) -> TaskRunResult:
    """Multi-turn ReAct KUnit Agent (legacy signature; binds default executors when omitted)."""
    kdir = Path(kernel_dir)
    bdir = Path(build_dir)
    effective_evaluator: EvaluatorFn = (
        evaluator_fn
        if evaluator_fn is not None
        else bind_candidate_evaluator(
            kernel_dir=kdir,
            build_dir=bdir,
            jobs=jobs,
            timeout_sec=timeout_sec,
            subtract_boot_baseline=True,
            collect_coverage=True,
        )
    )
    effective_prober: MutationProbeFn = (
        mutation_probe_fn
        if mutation_probe_fn is not None
        else bind_dev_mutation_prober(
            kernel_dir=kdir,
            build_dir=bdir,
            jobs=jobs,
            timeout_sec=timeout_sec,
            mutant_evaluator_fn=mutant_evaluator_fn,
        )
    )
    return run_agent_task(
        task=task,
        llm=llm,
        kernel_dir=kdir,
        build_dir=bdir,
        output_test_path=output_test_path,
        evaluator_fn=effective_evaluator,
        max_turns=max_turns,
        verbose=verbose,
        include_driver_guide=include_driver_guide,
        coverage_target_pct=coverage_target_pct,
        compact_context=compact_context,
        mutation_guided=mutation_guided,
        max_mutation_probes=max_mutation_probes,
        mutation_probe_mutants=mutation_probe_mutants,
        mutation_probe_fn=effective_prober,
        generation_config=generation_config,
    )


__all__ = [
    "AgentContext",
    "AgentTurnExecutor",
    "EvalResult",
    "EvaluatorFn",
    "KUnitTask",
    "MutantEvalFn",
    "MutationProbeFn",
    "TaskRunResult",
    "TrajectoryRecorder",
    "TurnRecord",
    "_log_turn_event",
    "_summarize_args",
    "compact_old_tool_observations",
    "run_agent_on_task",
    "run_agent_task",
    "run_baseline_on_task",
    "run_baseline_task",
    "summarize_action_args",
]
