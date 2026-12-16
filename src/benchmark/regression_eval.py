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
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.benchmark.evaluate_kunit import EvalResult, evaluate_candidate
from src.benchmark.tasks import KUnitTask, load_tasks


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH2_PATH = REPO_ROOT / "datasets" / "tasks" / "driver_kunit_bench_v2.jsonl"
DEFAULT_REGRESSIONS_PATH = REPO_ROOT / "datasets" / "tasks" / "real_bug_regressions_6_12.jsonl"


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
    p = Path(path)
    cases: List[RegressionCase] = []
    with p.open("r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if raw:
                cases.append(RegressionCase.from_dict(json.loads(raw)))
    return cases


RegressionEvalFn = Callable[[KUnitTask, str, Path], EvalResult]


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
) -> Dict[str, Any]:
    """Evaluate whether a KUnit suite passes on the upstream-fixed driver and fails on buggy 6.12.0."""
    kernel_dir = Path(kernel_dir).resolve()
    build_dir = Path(build_dir).resolve()
    target_path = kernel_dir / task.target_file
    if not target_path.exists():
        raise FileNotFoundError(f"Target driver source not found: {target_path}")

    patch_path = Path(case.patch_file)
    if not patch_path.is_absolute():
        patch_path = (Path(repo_root) / patch_path).resolve()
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
            "detail": "Empty candidate test suite.",
        }

    def _run_eval() -> EvalResult:
        if evaluator_fn is not None:
            return evaluator_fn(task, test_code, target_path)
        return evaluate_candidate(
            task=task,
            test_code=test_code,
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            jobs=jobs,
            timeout_sec=timeout_sec,
            subtract_boot_baseline=False,
            collect_coverage=False,
        )

    original_buggy_bytes = target_path.read_bytes()
    patch_applied = False

    try:
        # 1. Apply upstream fix patch onto linux-6.12.0 -> test on FIXED driver
        ap = subprocess.run(
            ["patch", "-p1", "--batch", "--fuzz=0", "-i", str(patch_path)],
            cwd=str(kernel_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if ap.returncode != 0:
            return {
                "regression_id": case.regression_id,
                "task_id": case.task_id,
                "commit_sha": case.commit_sha,
                "subject": case.subject,
                "patch_applied": False,
                "fixed_passed": False,
                "buggy_caught": False,
                "status": "patch_failed",
                "detail": ap.stdout[:240],
            }
        patch_applied = True
        now = time.time() + 1.0
        os.utime(target_path, (now, now))

        ev_fixed = _run_eval()
        fixed_passed = bool(
            ev_fixed.compiled and ev_fixed.kunit_passed and not ev_fixed.sanitizer_error
        )

        # 2. Restore original unpatched 6.12.0 driver -> test on BUGGY driver
        target_path.write_bytes(original_buggy_bytes)
        now2 = time.time() + 2.0
        os.utime(target_path, (now2, now2))
        (build_dir / task.target_obj).unlink(missing_ok=True)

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
                "detail": f"compiled={ev_fixed.compiled}, passed={ev_fixed.tests_passed}/{ev_fixed.tests_run}, panic={ev_fixed.kernel_panic}, san={ev_fixed.sanitizer_error}",
            }

        ev_buggy = _run_eval()
        buggy_caught = bool(
            ev_buggy.compiled
            and (not ev_buggy.kunit_passed or ev_buggy.kernel_panic or ev_buggy.sanitizer_error)
        )
        if not ev_buggy.compiled:
            status = "buggy_uncompilable"
            detail = (ev_buggy.gcc_errors[0] if ev_buggy.gcc_errors else "compile error")[:160]
        elif buggy_caught:
            status = "caught"
            if ev_buggy.sanitizer_error:
                detail = "caught via KASAN/UBSAN sanitizer"
            elif ev_buggy.kernel_panic:
                detail = "caught via kernel panic/BUG_ON"
            else:
                detail = f"caught by failed KUnit cases: {', '.join(ev_buggy.failed_cases[:3])}"
        else:
            status = "missed"
            detail = f"missed ({ev_buggy.tests_passed}/{ev_buggy.tests_run} still passed on buggy 6.12.0)"

        return {
            "regression_id": case.regression_id,
            "task_id": case.task_id,
            "commit_sha": case.commit_sha,
            "subject": case.subject,
            "patch_applied": True,
            "fixed_passed": True,
            "buggy_caught": buggy_caught,
            "status": status,
            "detail": detail,
        }
    finally:
        if patch_applied or target_path.read_bytes() != original_buggy_bytes:
            target_path.write_bytes(original_buggy_bytes)
            now3 = time.time() + 3.0
            os.utime(target_path, (now3, now3))
            (build_dir / task.target_obj).unlink(missing_ok=True)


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
            cand = Path(sdir) / f"{case.task_id}_test.c"
            code = cand.read_text(encoding="utf-8") if cand.exists() else ""
            row["suites"][sname] = evaluate_real_bug_regression(
                case=case,
                task=task,
                test_code=code,
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                repo_root=repo_root,
                jobs=jobs,
                timeout_sec=timeout_sec,
                evaluator_fn=evaluator_fn,
            )
        results.append(row)

    summary: Dict[str, Dict[str, Any]] = {}
    total = len(cases)
    for sname in suite_names:
        fixed_ok = sum(1 for r in results if r["suites"][sname]["fixed_passed"])
        caught = sum(1 for r in results if r["suites"][sname]["buggy_caught"])
        summary[sname] = {
            "total_regressions": total,
            "fixed_passed": fixed_ok,
            "real_bugs_caught": caught,
            "catch_rate_pct": round((caught / total) * 100.0, 2) if total > 0 else 0.0,
        }

    report = {
        "meta": {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "suites": suite_names,
            "total_regressions": total,
        },
        "summary": summary,
        "results": results,
    }
    (output_dir / "regression_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main(argv: Optional[List[str]] = None) -> int:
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
    args = parser.parse_args(argv)

    tasks_by_id = {t.task_id: t for t in load_tasks(args.tasks)}
    cases = load_regression_cases(args.regressions)
    suite_dirs: Dict[str, Path] = {}
    for spec in args.suite:
        name, p = spec.split("=", 1)
        suite_dirs[name.strip()] = Path(p.strip())

    rep = run_regression_benchmark(
        cases=cases,
        tasks_by_id=tasks_by_id,
        suite_dirs=suite_dirs,
        kernel_dir=Path(args.kernel_dir),
        build_dir=Path(args.build_dir),
        output_dir=Path(args.output_dir),
        jobs=args.jobs,
        timeout_sec=args.timeout,
    )
    print(json.dumps(rep["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
