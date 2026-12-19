"""Real Historical Linux 6.12.y Bug Regression Evaluator.

Complements synthetic mutation testing with genuine upstream kernel bugs:
For each verified post-v6.12.0 `Fixes:` patch in `datasets/tasks/real_bug_regressions_6_12.jsonl`:
  1. Temporarily applies the upstream fix patch onto `linux-6.12.0` (fixed version) and verifies
     that the candidate KUnit suite compiles and passes cleanly (`fixed_passed=True`).
  2. Restores the unpatched `linux-6.12.0` driver (buggy version) and runs the exact same KUnit
     suite. If the suite FAILS or triggers a kernel panic / KASAN / UBSAN error on the buggy
     driver while passing on the fixed driver, the real kernel bug is classified as CAUGHT!

Safety guarantee:
Original driver bytes are always restored in `try ... finally` and mutated `.o` files are removed.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.benchmark import evaluate_kunit as _evaluate_kunit_mod
from src.benchmark.checkpoints import (
    SCORING_PROTOCOL_VERSION,
    CheckpointConflictError,
    atomic_write_json,
    read_and_verify_suite_file,
)
from src.benchmark.evaluate_kunit import evaluate_candidate
from src.benchmark.executors import bind_target_path_evaluator
from src.benchmark.reports import write_regression_report
from src.benchmark.tasks import load_tasks
from src.core import EvalResult, KUnitTask, RegressionEvalFn, TargetPathEvaluatorFn
from src.evaluation.scoring import (
    SCORING_RULES_VERSION,
    assess_control_eval,
    classify_fault_detection,
    compute_score_pct,
)
from src.kernel.workspace import KernelWorkspace
from src.resources import (
    default_bench2_tasks_path,
    default_regressions_path,
    open_resource_path,
    resolve_resource_path,
)


_ORIG_EVALUATE_CANDIDATE = evaluate_candidate


def _dispatch_regression_evaluate_candidate(**kwargs: Any) -> EvalResult:
    """Invoke evaluate_candidate while honoring patches on either regression_eval or evaluate_kunit."""
    if evaluate_candidate is not _ORIG_EVALUATE_CANDIDATE:
        return evaluate_candidate(**kwargs)
    return _evaluate_kunit_mod.evaluate_candidate(**kwargs)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH2_PATH = default_bench2_tasks_path()
DEFAULT_REGRESSIONS_PATH = default_regressions_path()


@dataclasses.dataclass
class RegressionCase:
    regression_id: str
    task_id: str
    tier: str
    subsystem: str
    target_file: str
    integration_mode: str
    commit_sha: str
    full_commit_sha: str
    subject: str
    fixes_tag: str
    patch_file: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RegressionCase":
        return cls(**{f.name: data[f.name] for f in dataclasses.fields(cls)})


def load_regression_cases(path: Path | str = DEFAULT_REGRESSIONS_PATH) -> List[RegressionCase]:
    cases: List[RegressionCase] = []
    with open_resource_path(path) as p:
        with p.open("r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if raw:
                    cases.append(RegressionCase.from_dict(json.loads(raw)))
    return cases


def evaluate_real_bug_regression(
    case: RegressionCase,
    task: KUnitTask,
    test_code: str,
    kernel_dir: Path,
    build_dir: Path,
    repo_root: Path = REPO_ROOT,
    jobs: Optional[int] = None,
    timeout_sec: int = 60,
    evaluator_fn: Optional[RegressionEvalFn] = None,
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate whether a KUnit suite passes on the upstream-fixed driver and fails on buggy 6.12.0."""
    kernel_dir = Path(kernel_dir).resolve()
    build_dir = Path(build_dir).resolve()
    target_path = kernel_dir / task.target_file

    patch_path = Path(case.patch_file)
    if not patch_path.is_absolute():
        candidate = (Path(repo_root) / patch_path).resolve()
        patch_path = (
            candidate
            if candidate.exists()
            else resolve_resource_path(case.patch_file, repo_root=repo_root)
        )
    if not patch_path.exists():
        raise FileNotFoundError(f"Regression patch not found: {patch_path}")

    if not test_code.strip():
        return {
            "regression_id": case.regression_id,
            "task_id": case.task_id,
            "commit_sha": case.commit_sha,
            "subject": case.subject,
            "patch_applied": False,
            "fixed_passed": False,
            "buggy_caught": False,
            "status": "no_test_code",
            "canonical_status": "control_failed",
            "evidence_type": None,
            "evidence_types": [],
            "anomalies": [],
            "exclusion_reason": "no_test_code",
            "counts_as_valid": False,
            "scoring_rules_version": SCORING_RULES_VERSION,
            "detail": "Empty candidate test suite.",
        }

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
            runner=_dispatch_regression_evaluate_candidate,
        )
    )

    def _run_eval() -> EvalResult:
        return bound_eval(task, test_code, target_path)

    workspace = KernelWorkspace(
        kernel_dir=kernel_dir,
        build_dir=build_dir,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
    )
    target_obj_path = build_dir / task.target_obj

    # Hold cross-process workspace locks from initial source check through patched (fixed)
    # evaluation, atomic restore, AND unpatched (buggy) evaluation!
    with workspace.acquire_lock(operation="evaluate_real_bug_regression"):
        if not target_path.exists():
            raise FileNotFoundError(f"Target driver source not found: {target_path}")

        # 1. Apply upstream fix patch onto linux-6.12.0 -> test on FIXED driver inside a
        #    transactional workspace session so original bytes, permissions, mtime, target .o,
        #    and any newly created .rej/.orig residues are ALWAYS cleaned in reverse order.
        with workspace.apply_patch_session(
            target_path=target_path,
            patch_path=patch_path,
            target_obj_path=target_obj_path,
            operation="evaluate_real_bug_regression",
        ) as patch_session:
            if not patch_session.applied:
                return {
                    "regression_id": case.regression_id,
                    "task_id": case.task_id,
                    "commit_sha": case.commit_sha,
                    "subject": case.subject,
                    "patch_applied": False,
                    "fixed_passed": False,
                    "buggy_caught": False,
                    "status": "patch_failed",
                    "canonical_status": "control_failed",
                    "evidence_type": None,
                    "evidence_types": [],
                    "anomalies": [],
                    "exclusion_reason": "patch_failed",
                    "counts_as_valid": False,
                    "scoring_rules_version": SCORING_RULES_VERSION,
                    "detail": patch_session.stdout[:240],
                }

            ev_fixed = _run_eval()
            ctrl = assess_control_eval(ev_fixed)
            fixed_passed = ctrl.valid

        # 2. Original unpatched 6.12.0 driver has now been atomically restored with fresh mtime
        #    and stale fixed `.o` removed -> check control and evaluate on BUGGY driver.
        if not fixed_passed:
            return {
                "regression_id": case.regression_id,
                "task_id": case.task_id,
                "commit_sha": case.commit_sha,
                "subject": case.subject,
                "patch_applied": True,
                "fixed_passed": False,
                "buggy_caught": False,
                "status": "failed_on_fixed",
                "canonical_status": "control_failed",
                "control_reason_code": ctrl.reason_code,
                "evidence_type": None,
                "evidence_types": [],
                "anomalies": list(ctrl.anomalies),
                "exclusion_reason": ctrl.reason_code,
                "counts_as_valid": False,
                "scoring_rules_version": SCORING_RULES_VERSION,
                "detail": (
                    f"Control (fixed driver) invalid ({ctrl.reason_code}): {ctrl.reason} "
                    f"[compiled={ev_fixed.compiled}, passed={ev_fixed.tests_passed}/{ev_fixed.tests_run}, "
                    f"panic={ev_fixed.kernel_panic}, san={ev_fixed.sanitizer_error}]"
                ),
            }

        ev_buggy = _run_eval()
        verdict = classify_fault_detection(ev_fixed, ev_buggy)
        status = verdict.to_regression_status()
        buggy_caught = verdict.status == "killed"

        return {
            "regression_id": case.regression_id,
            "task_id": case.task_id,
            "commit_sha": case.commit_sha,
            "subject": case.subject,
            "patch_applied": True,
            "fixed_passed": True,
            "buggy_caught": buggy_caught,
            "status": status,
            "canonical_status": verdict.status,
            "evidence_type": verdict.evidence_type,
            "evidence_types": list(verdict.evidence_types),
            "anomalies": list(verdict.anomalies),
            "exclusion_reason": verdict.exclusion_reason,
            "counts_as_valid": verdict.counts_as_valid,
            "scoring_rules_version": SCORING_RULES_VERSION,
            "detail": verdict.reason,
        }


def run_regression_benchmark(
    cases: List[RegressionCase],
    tasks_by_id: Dict[str, KUnitTask],
    suite_dirs: Dict[str, Path],
    kernel_dir: Path,
    build_dir: Path,
    output_dir: Path,
    repo_root: Path = REPO_ROOT,
    jobs: Optional[int] = None,
    timeout_sec: int = 60,
    evaluator_fn: Optional[RegressionEvalFn] = None,
) -> Dict[str, Any]:
    """Run real linux-6.12.y historical bug regression evaluation across named test suites."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    suite_names = list(suite_dirs.keys())

    for case in cases:
        task = tasks_by_id[case.task_id]
        row: Dict[str, Any] = {
            "regression_id": case.regression_id,
            "task_id": case.task_id,
            "commit_sha": case.commit_sha,
            "subject": case.subject,
            "suites": {},
        }
        for sname, sdir in suite_dirs.items():
            suite_rec = read_and_verify_suite_file(sname, Path(sdir), case.task_id)
            if suite_rec.status == "source_not_passed":
                row["suites"][sname] = {
                    "regression_id": case.regression_id,
                    "task_id": case.task_id,
                    "commit_sha": case.commit_sha,
                    "subject": case.subject,
                    "patch_applied": False,
                    "fixed_passed": False,
                    "buggy_caught": False,
                    "suite_code_status": "source_not_passed",
                    "status": "source_test_not_passed",
                    "canonical_status": "control_failed",
                    "evidence_type": None,
                    "evidence_types": [],
                    "anomalies": [],
                    "exclusion_reason": "source_test_not_passed",
                    "counts_as_valid": False,
                    "scoring_rules_version": SCORING_RULES_VERSION,
                    "detail": (
                        f"Source evaluation did not pass ({suite_rec.source_detail}); "
                        "no passing test was exported."
                    ),
                }
                continue
            if suite_rec.status == "missing":
                row["suites"][sname] = {
                    "regression_id": case.regression_id,
                    "task_id": case.task_id,
                    "commit_sha": case.commit_sha,
                    "subject": case.subject,
                    "patch_applied": False,
                    "fixed_passed": False,
                    "buggy_caught": False,
                    "suite_code_status": "missing",
                    "status": "missing_test_file",
                    "canonical_status": "control_failed",
                    "evidence_type": None,
                    "evidence_types": [],
                    "anomalies": [],
                    "exclusion_reason": "missing_test_file",
                    "counts_as_valid": False,
                    "scoring_rules_version": SCORING_RULES_VERSION,
                    "detail": f"Candidate test file not found: {suite_rec.path.name}",
                }
                continue
            if suite_rec.status == "empty":
                row["suites"][sname] = {
                    "regression_id": case.regression_id,
                    "task_id": case.task_id,
                    "commit_sha": case.commit_sha,
                    "subject": case.subject,
                    "patch_applied": False,
                    "fixed_passed": False,
                    "buggy_caught": False,
                    "suite_code_status": "empty",
                    "status": "empty_test_file",
                    "canonical_status": "control_failed",
                    "evidence_type": None,
                    "evidence_types": [],
                    "anomalies": [],
                    "exclusion_reason": "empty_test_file",
                    "counts_as_valid": False,
                    "scoring_rules_version": SCORING_RULES_VERSION,
                    "detail": f"Candidate test file is empty: {suite_rec.path.name}",
                }
                continue

            ev_row = evaluate_real_bug_regression(
                case=case,
                task=task,
                test_code=suite_rec.code,
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                repo_root=repo_root,
                jobs=jobs,
                timeout_sec=timeout_sec,
                evaluator_fn=evaluator_fn,
            )
            ev_row["suite_code_status"] = "present"
            ev_row["suite_code_sha256"] = suite_rec.content_sha256
            row["suites"][sname] = ev_row
        results.append(row)

    return write_regression_report(
        output_dir=output_dir,
        suite_names=suite_names,
        total_regressions=len(cases),
        results=results,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate KUnit suites on real upstream Linux 6.12.y historical bug regressions."
    )
    parser.add_argument("--kernel-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks", default=str(DEFAULT_BENCH2_PATH))
    parser.add_argument("--regressions", default=str(DEFAULT_REGRESSIONS_PATH))
    parser.add_argument(
        "--suite",
        action="append",
        required=True,
        help="Named test directory in `name=/path/to/tests` format (repeatable).",
    )
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=60)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    tasks_by_id = {t.task_id: t for t in load_tasks(args.tasks)}
    cases = load_regression_cases(args.regressions)
    suite_dirs: Dict[str, Path] = {}
    for spec in args.suite:
        name, p = spec.split("=", 1)
        suite_dirs[name.strip()] = Path(p.strip())

    bound_eval = bind_target_path_evaluator(
        kernel_dir=Path(args.kernel_dir),
        build_dir=Path(args.build_dir),
        jobs=args.jobs,
        timeout_sec=args.timeout,
        subtract_boot_baseline=False,
        collect_coverage=False,
        runner=_dispatch_regression_evaluate_candidate,
    )
    try:
        rep = run_regression_benchmark(
            cases=cases,
            tasks_by_id=tasks_by_id,
            suite_dirs=suite_dirs,
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            output_dir=Path(args.output_dir),
            jobs=args.jobs,
            timeout_sec=args.timeout,
            evaluator_fn=bound_eval,
        )
    except CheckpointConflictError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rep["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
