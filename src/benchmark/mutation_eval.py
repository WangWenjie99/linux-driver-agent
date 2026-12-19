"""Phase 1 Step 3 — Driver Mutation Testing Evaluator (Bug-Catching Verification).

Why Mutation Testing?
High line coverage alone does not prove that generated KUnit tests actually catch bugs
(a test that runs code without strong assertions can get 90% coverage while missing bugs).
Mutation testing injects realistic single-line bugs ("mutants") into the Linux driver C source:
  - ERRNO_TO_ZERO:        `return -EINVAL;` -> `return 0;`
  - EQUALITY_FLIP:        `==` <-> `!=`
  - RELATIONAL_BOUNDARY:  `<` <-> `<=`, `>` <-> `>=`
  - LOGICAL_FLIP:         `&&` <-> `||`
  - BOOL_RETURN_FLIP:     `return true;` <-> `return false;`
  - BITWISE_ARITH_FLIP:   `<<` <-> `>>`, `+ 1` <-> `- 1`

A passing test suite is then executed against each mutant in QEMU:
  - KILLED:       Mutant compiles, and explicit failure evidence is observed (failing KUnit
                  assertion, kernel panic/oops/BUG, or KASAN/UBSAN sanitizer violation).
  - SURVIVED:     Mutant compiles, and the test suite completes cleanly and STILL PASSES.
  - UNCOMPILABLE: Mutant failed to compile (excluded from valid mutant denominator).
  - INCONCLUSIVE: Execution anomaly (timeout, non-zero QEMU exit, truncated/incomplete KTAP,
                  all skipped, or 0 tests run) without explicit failure evidence (excluded).

Mutation Score = killed / (killed + survived) * 100%, or None (JSON null / Markdown N/A)
when valid = killed + survived == 0.

Safety guarantee:
Every mutation is wrapped in `try ... finally` that restores the exact original driver C bytes
with a refreshed mtime so Kbuild always recompiles the clean original driver afterward.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from src.benchmark import evaluate_kunit as _evaluate_kunit_mod
from src.benchmark.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    MUTATION_GENERATOR_VERSION,
    SCORING_PROTOCOL_VERSION,
    CheckpointConflictError,
    SuiteFileRecord,
    atomic_write_json,
    atomic_write_text,
    build_mutation_checkpoint_config,
    check_existing_mutation_report_compatibility,
    load_mutation_checkpoint,
    publish_mutation_checkpoint,
    read_and_verify_suite_file,
)
from src.benchmark.evaluate_kunit import evaluate_candidate
from src.benchmark.executors import bind_target_path_evaluator
from src.benchmark.metrics import compute_mutation_metrics
from src.benchmark.reports import (
    reconstruct_mutation_report_from_checkpoints,
    render_mutation_markdown as _render_mutation_markdown_records,
    write_mutation_reports as _write_mutation_reports_records,
)
from src.benchmark.tasks import DEFAULT_TASKS_PATH, load_tasks
from src.core import (
    EvalResult,
    KUnitTask,
    MutantEvalFn,
    MutationProbeResult,
    TargetPathEvaluatorFn,
)
from src.evaluation.mutations import (
    AND_ASSIGN_RE,
    AND_OP_RE,
    BIT_LITERAL_RE,
    BOOL_FALSE_RE,
    BOOL_TRUE_RE,
    BOUNDARY_CONST_RE,
    DEV_PROBE_OP_PRIORITY,
    EQ_OP_RE,
    ERR_PTR_RET_RE,
    ERRNO_RET_RE,
    FUNC_DEF_RE,
    GE_OP_RE,
    GT_OP_RE,
    IF_BITMASK_RE,
    IF_IS_ERR_RE,
    LE_OP_RE,
    LT_OP_RE,
    MINUS1_RE,
    MUTATION_FUNCTION_INDEXER_LEGACY,
    MUTATION_FUNCTION_INDEXER_SPANS_V2,
    NE_OP_RE,
    OPERATOR_HINTS,
    OR_ASSIGN_RE,
    OR_OP_RE,
    PLUS1_RE,
    RET_FIELD_RE,
    SHL_OP_RE,
    SHR_OP_RE,
    SKIP_LINE_RE,
    Mutant,
    _has_string_literal_containing_op,
    _strip_inline_comment,
    _try_mutate_line,
    apply_mutant_to_text,
    classify_line_partition,
    generate_mutants,
)
from src.evaluation.scoring import (
    SCORING_RULES_VERSION,
    ControlAssessment,
    FaultDetectionVerdict,
    aggregate_mutation_benchmark,
    assess_control_eval,
    classify_fault_detection,
    format_score_pct,
    summarize_verdict_counts,
)
from src.kernel.workspace import KernelWorkspace, SingleWriterReportLock


_ORIG_EVALUATE_CANDIDATE = evaluate_candidate


def _dispatch_mutation_evaluate_candidate(**kwargs: Any) -> EvalResult:
    """Invoke evaluate_candidate while honoring patches on either mutation_eval or evaluate_kunit."""
    if evaluate_candidate is not _ORIG_EVALUATE_CANDIDATE:
        return evaluate_candidate(**kwargs)
    return _evaluate_kunit_mod.evaluate_candidate(**kwargs)


@dataclasses.dataclass
class SuiteMutantOutcome:
    mutant_id: str
    operator: str
    line_no: int
    enclosing_function: str
    status: str  # "killed", "survived", "uncompilable", "inconclusive"
    detail: str = ""
    elapsed_seconds: float = 0.0
    evidence_type: Optional[str] = None
    evidence_types: List[str] = dataclasses.field(default_factory=list)
    anomalies: List[str] = dataclasses.field(default_factory=list)
    exclusion_reason: Optional[str] = None
    counts_as_valid: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class TaskMutationResult:
    task_id: str
    tier: str
    target_file: str
    mutants_generated: List[Dict[str, Any]]
    suite_results: Dict[str, Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def probe_dev_mutants(
    task: KUnitTask,
    test_code: str,
    kernel_dir: Path,
    build_dir: Path,
    covered_lines: Optional[Iterable[int]] = None,
    max_mutants: int = 3,
    jobs: Optional[int] = None,
    timeout_sec: int = 45,
    evaluator_fn: Optional[MutantEvalFn] = None,
    control_eval: Optional[EvalResult] = None,
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
) -> MutationProbeResult:
    """Probe a passing candidate test against strictly isolated `dev` partition mutants.

    Never touches `heldout` partition lines so final blind evaluation remains 100% leak-free.
    Always holds cross-process workspace locks from initial source read through final rollback.
    """
    t0 = time.monotonic()
    kernel_dir = Path(kernel_dir).resolve()
    build_dir = Path(build_dir).resolve()
    target_path = kernel_dir / task.target_file

    ctrl_assessment: Optional[ControlAssessment] = None
    if control_eval is not None:
        ctrl_assessment = assess_control_eval(control_eval)
        if not ctrl_assessment.valid:
            return MutationProbeResult(
                task_id=task.task_id,
                partition="dev",
                mutants_generated=0,
                mutants_tested=0,
                mutants_valid=0,
                dev_mutation_score_pct=None,
                control_passed=False,
                control_reason=ctrl_assessment.reason,
                score_status="control_failed",
                score_reason=(
                    f"Control run did not pass ({ctrl_assessment.reason_code}): "
                    f"{ctrl_assessment.reason}"
                ),
                elapsed_seconds=round(time.monotonic() - t0, 2),
            )

    workspace = KernelWorkspace(
        kernel_dir=kernel_dir,
        build_dir=build_dir,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
    )
    with workspace.acquire_lock(operation="probe_dev_mutants"):
        if not target_path.exists():
            raise FileNotFoundError(f"Target driver source not found: {target_path}")

        original_bytes = target_path.read_bytes()
        original_text = original_bytes.decode("utf-8", errors="replace")

        mutants = generate_mutants(
            original_text,
            task,
            max_mutants=max_mutants,
            partition="dev",
            covered_lines=covered_lines,
            prioritize_hard_ops=True,
        )
        # Fallback: if covered_lines yielded 0 dev mutants (e.g. tiny file), try all dev-partition lines
        if not mutants and covered_lines is not None:
            mutants = generate_mutants(
                original_text,
                task,
                max_mutants=max_mutants,
                partition="dev",
                covered_lines=None,
                prioritize_hard_ops=True,
            )

        ctrl_reason = ctrl_assessment.reason if ctrl_assessment is not None else "assumed_passed"
        if not mutants:
            return MutationProbeResult(
                task_id=task.task_id,
                partition="dev",
                mutants_generated=0,
                mutants_tested=0,
                mutants_valid=0,
                dev_mutation_score_pct=None,
                control_passed=True,
                control_reason=ctrl_reason,
                score_status="no_mutants_generated",
                score_reason="No eligible dev-partition mutants were generated for this driver.",
                elapsed_seconds=round(time.monotonic() - t0, 2),
            )

        bound_eval: TargetPathEvaluatorFn = (
            evaluator_fn
            if evaluator_fn is not None
            else bind_target_path_evaluator(
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                jobs=jobs,
                timeout_sec=timeout_sec,
                subtract_boot_baseline=False,
                collect_coverage=False,
                lock_mode=lock_mode,
                lock_timeout_sec=lock_timeout_sec,
                runner=_dispatch_mutation_evaluate_candidate,
            )
        )

        def _run_eval() -> EvalResult:
            return bound_eval(task, test_code, target_path)

        verdicts: List[FaultDetectionVerdict] = []
        surviving_details: List[Dict[str, Any]] = []
        killed_ids: List[str] = []
        inconclusive_details: List[Dict[str, Any]] = []
        uncompilable_details: List[Dict[str, Any]] = []
        outcome_dicts: List[Dict[str, Any]] = []

        with workspace.mutate_file_session(
            target_path=target_path,
            target_obj_path=build_dir / task.target_obj,
            operation="probe_dev_mutants",
        ) as mut_session:
            for m in mutants:
                mutated_text = apply_mutant_to_text(original_text, m)
                mut_session.write_variant(mutated_text.encode("utf-8"))

                t_mut = time.monotonic()
                ev = _run_eval()
                mut_elapsed = round(time.monotonic() - t_mut, 2)
                verdict = classify_fault_detection(
                    control_eval,
                    ev,
                    assume_control_passed=(control_eval is None),
                )
                verdicts.append(verdict)
                outcome_dicts.append(
                    SuiteMutantOutcome(
                        mutant_id=m.mutant_id,
                        operator=m.operator,
                        line_no=m.line_no,
                        enclosing_function=m.enclosing_function,
                        status=verdict.status,
                        detail=verdict.reason,
                        elapsed_seconds=mut_elapsed,
                        evidence_type=verdict.evidence_type,
                        evidence_types=list(verdict.evidence_types),
                        anomalies=list(verdict.anomalies),
                        exclusion_reason=verdict.exclusion_reason,
                        counts_as_valid=verdict.counts_as_valid,
                    ).to_dict()
                )
                if verdict.status == "uncompilable":
                    uncompilable_details.append(
                        {
                            "mutant_id": m.mutant_id,
                            "operator": m.operator,
                            "line_no": m.line_no,
                            "reason": verdict.reason,
                        }
                    )
                elif verdict.status == "killed":
                    killed_ids.append(m.mutant_id)
                elif verdict.status == "survived":
                    surviving_details.append(
                        {
                            "mutant_id": m.mutant_id,
                            "operator": m.operator,
                            "line_no": m.line_no,
                            "enclosing_function": m.enclosing_function,
                            "original_line": m.original_line,
                            "mutated_line": m.mutated_line,
                            "assertion_hint": OPERATOR_HINTS.get(
                                m.operator,
                                "Add an exact assertion distinguishing the original and mutated driver behavior.",
                            ),
                        }
                    )
                else:
                    inconclusive_details.append(
                        {
                            "mutant_id": m.mutant_id,
                            "operator": m.operator,
                            "line_no": m.line_no,
                            "exclusion_reason": verdict.exclusion_reason or verdict.status,
                            "anomalies": list(verdict.anomalies),
                            "reason": verdict.reason,
                        }
                    )

        counts = summarize_verdict_counts(
            verdicts,
            candidates_total=len(mutants),
            control_assessment=ctrl_assessment,
        )
        return MutationProbeResult(
            task_id=task.task_id,
            partition="dev",
            mutants_generated=len(mutants),
            mutants_tested=len(mutants),
            mutants_killed=counts["killed"],
            mutants_survived=counts["survived"],
            mutants_uncompilable=counts["uncompilable"],
            mutants_inconclusive=counts["inconclusive"],
            mutants_valid=counts["valid_mutants"],
            dev_mutation_score_pct=counts["mutation_score_pct"],
            surviving_mutants=surviving_details,
            killed_mutants=killed_ids,
            inconclusive_mutants=inconclusive_details,
            uncompilable_mutants=uncompilable_details,
            exclusion_reasons=counts["exclusion_reasons"],
            evidence_breakdown=counts["evidence_breakdown"],
            control_passed=True,
            control_reason=ctrl_reason,
            score_status=counts["score_status"],
            score_reason=counts["score_reason"],
            scoring_rules_version=SCORING_RULES_VERSION,
            outcomes=outcome_dicts,
            elapsed_seconds=round(time.monotonic() - t0, 2),
        )


@dataclasses.dataclass(frozen=True)
class BoundDevMutationProber:
    """Narrow `MutationProbeFn` adapter binding workspace settings around `probe_dev_mutants`."""

    kernel_dir: Path
    build_dir: Path
    jobs: Optional[int] = None
    timeout_sec: int = 60
    mutant_evaluator_fn: Optional[TargetPathEvaluatorFn] = None
    lock_mode: str = "wait"
    lock_timeout_sec: Optional[float] = None

    def __call__(
        self,
        task: KUnitTask,
        test_code: str,
        *,
        covered_lines: Optional[Iterable[int]] = None,
        max_mutants: int = 3,
        control_eval: Optional[EvalResult] = None,
    ) -> MutationProbeResult:
        return probe_dev_mutants(
            task=task,
            test_code=test_code,
            kernel_dir=Path(self.kernel_dir),
            build_dir=Path(self.build_dir),
            covered_lines=covered_lines,
            max_mutants=max_mutants,
            jobs=self.jobs,
            timeout_sec=self.timeout_sec,
            evaluator_fn=self.mutant_evaluator_fn,
            control_eval=control_eval,
            lock_mode=self.lock_mode,
            lock_timeout_sec=self.lock_timeout_sec,
        )


def bind_dev_mutation_prober(
    kernel_dir: Path,
    build_dir: Path,
    *,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    mutant_evaluator_fn: Optional[TargetPathEvaluatorFn] = None,
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
) -> BoundDevMutationProber:
    """Bind workspace settings into a narrow `MutationProbeFn` callable for Agent/tools."""
    return BoundDevMutationProber(
        kernel_dir=Path(kernel_dir).resolve(),
        build_dir=Path(build_dir).resolve(),
        jobs=jobs,
        timeout_sec=min(int(timeout_sec), 60),
        mutant_evaluator_fn=mutant_evaluator_fn,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
    )


def evaluate_task_mutations(
    task: KUnitTask,
    suite_codes: Dict[str, str],
    kernel_dir: Path,
    build_dir: Path,
    max_mutants: int = 5,
    jobs: Optional[int] = None,
    timeout_sec: int = 40,
    evaluator_fn: Optional[MutantEvalFn] = None,
    partition: str = "all",
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
) -> TaskMutationResult:
    """Evaluate one or more named test suites on identical deterministic mutants for one task."""
    kernel_dir = Path(kernel_dir).resolve()
    build_dir = Path(build_dir).resolve()
    target_path = kernel_dir / task.target_file

    workspace = KernelWorkspace(
        kernel_dir=kernel_dir,
        build_dir=build_dir,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
    )
    with workspace.acquire_lock(operation="evaluate_task_mutations"):
        if not target_path.exists():
            raise FileNotFoundError(f"Target driver source not found: {target_path}")

        original_bytes = target_path.read_bytes()
        original_text = original_bytes.decode("utf-8", errors="replace")
        mutants = generate_mutants(original_text, task, max_mutants=max_mutants, partition=partition)

        bound_eval: TargetPathEvaluatorFn = (
            evaluator_fn
            if evaluator_fn is not None
            else bind_target_path_evaluator(
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                jobs=jobs,
                timeout_sec=timeout_sec,
                subtract_boot_baseline=False,
                collect_coverage=False,
                lock_mode=lock_mode,
                lock_timeout_sec=lock_timeout_sec,
                runner=_dispatch_mutation_evaluate_candidate,
            )
        )

        def _run_eval(code: str) -> EvalResult:
            return bound_eval(task, code, target_path)

        # 1. Verify which suites pass cleanly on the unmutated driver via unified control assessment
        suite_results: Dict[str, Dict[str, Any]] = {}
        clean_evals: Dict[str, EvalResult] = {}
        clean_assessments: Dict[str, ControlAssessment] = {}
        suite_verdicts: Dict[str, List[FaultDetectionVerdict]] = {}
        eligible_suites: List[str] = []
        for sname, code in suite_codes.items():
            if not code.strip():
                suite_results[sname] = {
                    "unmutated_passed": False,
                    "unmutated_reason_code": "empty_test_suite",
                    "unmutated_reason": "Empty candidate test suite.",
                    "candidates_total": len(mutants),
                    "killed": 0,
                    "survived": 0,
                    "uncompilable": 0,
                    "inconclusive": 0,
                    "valid_mutants": 0,
                    "excluded_mutants": 0,
                    "mutation_score_pct": None,
                    "score_status": "control_failed",
                    "score_reason": "Empty candidate test suite.",
                    "exclusion_reasons": {},
                    "evidence_breakdown": {},
                    "scoring_rules_version": SCORING_RULES_VERSION,
                    "outcomes": [],
                }
                continue
            clean_ev = _run_eval(code)
            ctrl = assess_control_eval(clean_ev)
            clean_evals[sname] = clean_ev
            clean_assessments[sname] = ctrl
            passed_clean = ctrl.valid
            suite_results[sname] = {
                "unmutated_passed": passed_clean,
                "unmutated_reason_code": ctrl.reason_code,
                "unmutated_reason": ctrl.reason,
                "unmutated_tests_passed": clean_ev.tests_passed,
                "unmutated_tests_run": clean_ev.tests_run,
                "candidates_total": len(mutants),
                "killed": 0,
                "survived": 0,
                "uncompilable": 0,
                "inconclusive": 0,
                "valid_mutants": 0,
                "excluded_mutants": 0,
                "mutation_score_pct": None,
                "score_status": (
                    "no_mutants_generated"
                    if (passed_clean and not mutants)
                    else ("pending" if passed_clean else "control_failed")
                ),
                "score_reason": (
                    "No candidate mutants were generated for this driver."
                    if (passed_clean and not mutants)
                    else ("" if passed_clean else f"Control run did not pass ({ctrl.reason_code}): {ctrl.reason}")
                ),
                "exclusion_reasons": {},
                "evidence_breakdown": {},
                "scoring_rules_version": SCORING_RULES_VERSION,
                "outcomes": [],
            }
            if passed_clean:
                eligible_suites.append(sname)
                suite_verdicts[sname] = []

        if not eligible_suites or not mutants:
            return TaskMutationResult(
                task_id=task.task_id,
                tier=task.tier,
                target_file=task.target_file,
                mutants_generated=[m.to_dict() for m in mutants],
                suite_results=suite_results,
            )

        # 2. Inject one mutant at a time, test all eligible suites, ALWAYS restore original source!
        with workspace.mutate_file_session(
            target_path=target_path,
            target_obj_path=build_dir / task.target_obj,
            operation="evaluate_task_mutations",
        ) as mut_session:
            for m in mutants:
                mutated_text = apply_mutant_to_text(original_text, m)
                mut_session.write_variant(mutated_text.encode("utf-8"))

                for sname in eligible_suites:
                    t0 = time.monotonic()
                    ev = _run_eval(suite_codes[sname])
                    elapsed = round(time.monotonic() - t0, 2)
                    verdict = classify_fault_detection(clean_evals[sname], ev)
                    suite_verdicts[sname].append(verdict)
                    suite_results[sname]["outcomes"].append(
                        SuiteMutantOutcome(
                            mutant_id=m.mutant_id,
                            operator=m.operator,
                            line_no=m.line_no,
                            enclosing_function=m.enclosing_function,
                            status=verdict.status,
                            detail=verdict.reason,
                            elapsed_seconds=elapsed,
                            evidence_type=verdict.evidence_type,
                            evidence_types=list(verdict.evidence_types),
                            anomalies=list(verdict.anomalies),
                            exclusion_reason=verdict.exclusion_reason,
                            counts_as_valid=verdict.counts_as_valid,
                        ).to_dict()
                    )

        # Finalize per-suite mutation scores using unified verdict summary
        for sname in eligible_suites:
            sr = suite_results[sname]
            counts = summarize_verdict_counts(
                suite_verdicts[sname],
                candidates_total=len(mutants),
                control_assessment=clean_assessments[sname],
            )
            sr.update(counts)

        return TaskMutationResult(
            task_id=task.task_id,
            tier=task.tier,
            target_file=task.target_file,
            mutants_generated=[m.to_dict() for m in mutants],
            suite_results=suite_results,
        )


def _aggregate_mutation_details(
    suite_names: List[str],
    task_results: List[TaskMutationResult],
    *,
    common_denominators: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    return compute_mutation_metrics(
        suite_names=suite_names,
        task_records=[tr.to_dict() for tr in task_results],
        common_denominators=common_denominators,
    )


def _aggregate_mutation_summary(
    suite_names: List[str],
    task_results: List[TaskMutationResult],
    *,
    common_denominators: Optional[Dict[str, int]] = None,
) -> Dict[str, Dict[str, Any]]:
    summary, _, _ = _aggregate_mutation_details(
        suite_names, task_results, common_denominators=common_denominators
    )
    return summary


def render_mutation_markdown(
    meta: Dict[str, Any],
    suite_names: List[str],
    summary: Dict[str, Dict[str, Any]],
    task_results: List[TaskMutationResult],
) -> str:
    return _render_mutation_markdown_records(
        meta=meta,
        suite_names=suite_names,
        summary=summary,
        task_records=[
            tr.to_dict() if hasattr(tr, "to_dict") else tr for tr in task_results
        ],
    )


def run_mutation_benchmark(
    tasks: List[KUnitTask],
    suite_dirs: Dict[str, Path],
    kernel_dir: Path,
    build_dir: Path,
    output_dir: Path,
    max_mutants: int = 5,
    jobs: Optional[int] = None,
    timeout_sec: int = 40,
    resume: bool = True,
    evaluator_fn: Optional[MutantEvalFn] = None,
    partition: str = "all",
    on_conflict: str = "error",
    common_denominators: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Run mutation testing across tasks comparing multiple named test-suite directories."""
    if on_conflict not in ("error", "rerun"):
        raise ValueError(f"Unsupported on_conflict policy: {on_conflict!r}")

    output_dir = Path(output_dir)
    per_task_dir = output_dir / "per_task"
    per_task_dir.mkdir(parents=True, exist_ok=True)
    suite_names = list(suite_dirs.keys())
    task_results: List[TaskMutationResult] = []
    report_compat_checked = False

    for idx, task in enumerate(tasks, start=1):
        cache_path = per_task_dir / f"{task.task_id}.json"

        # Read and verify ALL suite C files + content hashes BEFORE deciding cache hit
        suite_records: Dict[str, SuiteFileRecord] = {
            sname: read_and_verify_suite_file(sname, Path(sdir), task.task_id)
            for sname, sdir in suite_dirs.items()
        }
        expected_cfg = build_mutation_checkpoint_config(
            task=task,
            suite_records=suite_records,
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            partition=partition,
            max_mutants=max_mutants,
            timeout_sec=timeout_sec,
            evaluator_fn=evaluator_fn,
        )

        if resume:
            outcome = load_mutation_checkpoint(
                cache_path=cache_path,
                expected_config=expected_cfg,
                classify_partition_fn=classify_line_partition,
            )
            if outcome.status == "hit" and outcome.payload is not None:
                raw = outcome.payload
                tr = TaskMutationResult(
                    task_id=raw["task_id"],
                    tier=raw["tier"],
                    target_file=raw["target_file"],
                    mutants_generated=raw["mutants_generated"],
                    suite_results=raw["suite_results"],
                )
                task_results.append(tr)
                print(f"[Mutation {idx}/{len(tasks)}] Resumed {task.task_id}")
                continue
            if outcome.status == "missing":
                if on_conflict == "error" and not report_compat_checked:
                    report_err = check_existing_mutation_report_compatibility(
                        output_dir, expected_cfg
                    )
                    if report_err is not None:
                        raise report_err
                    report_compat_checked = True
            else:
                if on_conflict == "error":
                    raise outcome.to_conflict_error(task.task_id, "mutation")
                print(
                    f"[Mutation {idx}/{len(tasks)}] Invalidating cached {task.task_id} "
                    f"({outcome.status}: {outcome.reason}); re-running."
                )

        print(f"\n[Mutation {idx}/{len(tasks)}] {task.task_id} ({task.target_file}) ...")
        suite_codes: Dict[str, str] = {
            sname: rec.code for sname, rec in suite_records.items()
        }

        tr = evaluate_task_mutations(
            task=task,
            suite_codes=suite_codes,
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            max_mutants=max_mutants,
            jobs=jobs,
            timeout_sec=timeout_sec,
            evaluator_fn=evaluator_fn,
            partition=partition,
        )
        publish_mutation_checkpoint(
            result_dict=tr.to_dict(),
            config=expected_cfg,
            cache_path=cache_path,
        )
        task_results.append(tr)

        for sname in suite_names:
            sr = tr.suite_results[sname]
            if sr["unmutated_passed"]:
                score_str = format_score_pct(sr.get("mutation_score_pct"))
                print(
                    f"  -> {sname}: killed {sr['killed']}/{sr['valid_mutants']} "
                    f"({score_str}, uncompilable={sr.get('uncompilable', 0)}, "
                    f"inconclusive={sr.get('inconclusive', 0)})"
                )
            else:
                print(
                    f"  -> {sname}: skipped ({sr.get('unmutated_reason_code', 'failed_unmutated')})"
                )

        # Live-save report after every task
        _write_mutation_reports(
            output_dir,
            suite_names,
            max_mutants,
            task_results,
            partition=partition,
            common_denominators=common_denominators,
        )

    report, md_text = _write_mutation_reports(
        output_dir,
        suite_names,
        max_mutants,
        task_results,
        partition=partition,
        common_denominators=common_denominators,
    )
    print("\n" + md_text)
    return report


def _write_mutation_reports(
    output_dir: Path,
    suite_names: List[str],
    max_mutants: int,
    task_results: List[TaskMutationResult],
    *,
    partition: str = "all",
    common_denominators: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Any], str]:
    return _write_mutation_reports_records(
        output_dir=output_dir,
        suite_names=suite_names,
        max_mutants=max_mutants,
        task_records=[tr.to_dict() for tr in task_results],
        partition=partition,
        common_denominators=common_denominators,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Linux driver mutation testing on KUnit suites.")
    parser.add_argument("--kernel-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    parser.add_argument(
        "--suite",
        action="append",
        required=True,
        help="Named test directory in `name=/path/to/tests` format (repeatable).",
    )
    parser.add_argument("--max-mutants", type=int, default=5)
    parser.add_argument(
        "--partition",
        choices=["all", "dev", "heldout"],
        default="all",
        help="Mutant line partition: 'all' (v1.0 default), 'dev' (in-loop), or 'heldout' (blind eval).",
    )
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=40)
    parser.add_argument("--task-ids", default=None)
    parser.add_argument("--no-resume", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    all_tasks = load_tasks(args.tasks)
    if args.task_ids:
        wanted = [t.strip() for t in args.task_ids.split(",") if t.strip()]
        by_id = {t.task_id: t for t in all_tasks}
        selected = [by_id[tid] for tid in wanted]
    else:
        selected = all_tasks

    suite_dirs: Dict[str, Path] = {}
    for spec in args.suite:
        if "=" not in spec:
            raise ValueError(f"--suite must be name=path, got: {spec}")
        name, p = spec.split("=", 1)
        suite_dirs[name.strip()] = Path(p.strip())

    bound_eval = bind_target_path_evaluator(
        kernel_dir=Path(args.kernel_dir),
        build_dir=Path(args.build_dir),
        jobs=args.jobs,
        timeout_sec=args.timeout,
        subtract_boot_baseline=False,
        collect_coverage=False,
        runner=_dispatch_mutation_evaluate_candidate,
    )
    try:
        run_mutation_benchmark(
            tasks=selected,
            suite_dirs=suite_dirs,
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            output_dir=Path(args.output_dir),
            max_mutants=args.max_mutants,
            jobs=args.jobs,
            timeout_sec=args.timeout,
            evaluator_fn=bound_eval,
            resume=not args.no_resume,
            partition=args.partition,
        )
    except CheckpointConflictError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
