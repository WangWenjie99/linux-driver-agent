"""Legacy compatibility adapter for `KernelToolBox` and workspace tool helpers (S5A).

All pure workspace tool logic now lives in `src.tools.toolbox` (`WorkspaceToolBox`),
which has zero dependency on `src.benchmark`. This module preserves backward compatibility
for callers importing from `src.tools.kernel_tools` or instantiating `KernelToolBox`
directly without injecting `evaluator_fn` / `mutation_probe_fn` by assembling default
bound executors via `src.benchmark.adapters`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.agent.policy import TOOL_MAX_MUTANTS_HARD_CAP
from src.agent.state import AgentState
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
    MutationProbeResult,
)
from src.tools.toolbox import (
    AGENT_TEST_LINE_RE,
    BLOCKED_TEST_DIR_RE,
    BLOCKED_TEST_FILE_RE,
    WorkspaceToolBox,
    _extract_failing_code_snippets,
    build_uncovered_source_preview,
    eval_rank_key,
    format_eval_for_agent,
    is_blocked_test_path,
)


class KernelToolBox(WorkspaceToolBox):
    """Backward-compatible WorkspaceToolBox that assembles default bound executors when omitted."""

    def __init__(
        self,
        task: KUnitTask,
        kernel_dir: Path,
        build_dir: Path,
        candidate_test_path: Path,
        jobs: Optional[int] = None,
        timeout_sec: int = 90,
        evaluator_fn: Optional[EvaluatorFn] = None,
        enable_mutation_probe: bool = False,
        mutant_evaluator_fn: Optional[MutantEvalFn] = None,
        coverage_target_pct: float = 75.0,
        max_mutation_probes: int = 2,
        mutation_probe_mutants: int = 3,
        mutation_probe_hard_cap: int = TOOL_MAX_MUTANTS_HARD_CAP,
        state: Optional[AgentState] = None,
        mutation_probe_fn: Optional[MutationProbeFn] = None,
    ) -> None:
        resolved_kernel_dir = Path(kernel_dir).resolve()
        resolved_build_dir = Path(build_dir).resolve()
        self.jobs = jobs
        self.timeout_sec = timeout_sec
        self._mutant_evaluator_fn = mutant_evaluator_fn

        effective_evaluator: EvaluatorFn = (
            evaluator_fn
            if evaluator_fn is not None
            else bind_candidate_evaluator(
                kernel_dir=resolved_kernel_dir,
                build_dir=resolved_build_dir,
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
                kernel_dir=resolved_kernel_dir,
                build_dir=resolved_build_dir,
                jobs=jobs,
                timeout_sec=timeout_sec,
                mutant_evaluator_fn=mutant_evaluator_fn,
            )
        )

        super().__init__(
            task=task,
            kernel_dir=resolved_kernel_dir,
            build_dir=resolved_build_dir,
            candidate_test_path=candidate_test_path,
            evaluator_fn=effective_evaluator,
            enable_mutation_probe=enable_mutation_probe,
            mutation_probe_fn=effective_prober,
            coverage_target_pct=coverage_target_pct,
            max_mutation_probes=max_mutation_probes,
            mutation_probe_mutants=mutation_probe_mutants,
            mutation_probe_hard_cap=mutation_probe_hard_cap,
            state=state,
        )


__all__ = [
    "AGENT_TEST_LINE_RE",
    "BLOCKED_TEST_DIR_RE",
    "BLOCKED_TEST_FILE_RE",
    "EvalResult",
    "EvaluatorFn",
    "KUnitTask",
    "KernelToolBox",
    "MutantEvalFn",
    "MutationProbeFn",
    "MutationProbeResult",
    "WorkspaceToolBox",
    "_extract_failing_code_snippets",
    "build_uncovered_source_preview",
    "eval_rank_key",
    "format_eval_for_agent",
    "is_blocked_test_path",
]
