"""Upstream Linux Kernel Maintainer KUnit Reference Evaluator.

Evaluates Linux 6.12's official human-written KUnit tests on the exact same
incremental QEMU + gcov/lcov + function-scoped coverage + blind Held-out
mutation harness used for our AI Agents, enabling an apples-to-apples
Head-to-Head comparison (Baseline vs. Agent v3 vs. Agent v4 vs. Human Maintainer).

Note: Upstream test files remain STRICTLY blocked inside `KernelToolBox` so the
Agent can never read or search them during test generation.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.benchmark import evaluate_kunit as _evaluate_kunit_mod
from src.benchmark.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    SCORING_PROTOCOL_VERSION,
    CheckpointConflictError,
    atomic_write_json,
    atomic_write_text,
    build_upstream_checkpoint_config,
    load_upstream_checkpoint,
    publish_upstream_artifacts,
    sha256_bytes,
    sha256_file,
    sha256_text,
)
from src.benchmark.evaluate_kunit import evaluate_candidate
from src.benchmark.executors import bind_candidate_evaluator
from src.benchmark.reports import (
    reconstruct_upstream_report_from_checkpoints,
    write_upstream_reports,
)
from src.benchmark.tasks import load_tasks
from src.core import EvalResult, EvaluatorFn, KUnitTask, UpstreamEvalFn
from src.resources import default_bench2_tasks_path


_ORIG_EVALUATE_CANDIDATE = evaluate_candidate


def _dispatch_upstream_evaluate_candidate(**kwargs: Any) -> EvalResult:
    """Invoke evaluate_candidate while honoring patches on either upstream_eval or evaluate_kunit."""
    if evaluate_candidate is not _ORIG_EVALUATE_CANDIDATE:
        return evaluate_candidate(**kwargs)
    return _evaluate_kunit_mod.evaluate_candidate(**kwargs)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH2_PATH = default_bench2_tasks_path()
LOCAL_INCLUDE_RE = re.compile(r'^(\s*#\s*include\s*)"([^"]+)"(.*)$')


def inspect_upstream_test_source(
    kernel_dir: Path,
    upstream_test_file: str,
) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Read upstream KUnit C source, rewrite local `#include "..."`, and return source/header digests."""
    kdir = Path(kernel_dir).resolve()
    up_path = (kdir / upstream_test_file).resolve()
    if not up_path.exists():
        raise FileNotFoundError(f"Upstream KUnit test not found: {up_path}")

    raw_bytes = up_path.read_bytes()
    upstream_source_sha = sha256_bytes(raw_bytes)
    raw_text = raw_bytes.decode("utf-8", errors="replace")

    out_lines: List[str] = []
    rewritten_includes: List[Dict[str, Any]] = []
    for line in raw_text.splitlines():
        m = LOCAL_INCLUDE_RE.match(line)
        if m:
            prefix, rel_hdr, suffix = m.group(1), m.group(2), m.group(3)
            cand = (up_path.parent / rel_hdr).resolve()
            exists = cand.exists() and cand.is_file()
            try:
                resolved_rel = str(cand.relative_to(kdir)).replace("\\", "/")
            except ValueError:
                resolved_rel = cand.name
            rewritten_includes.append(
                {
                    "include": rel_hdr,
                    "resolved_path": resolved_rel if exists else None,
                    "exists": exists,
                    "sha256": sha256_file(cand) if exists else None,
                }
            )
            if exists:
                out_lines.append(f'{prefix}"{cand}"{suffix}')
                continue
        out_lines.append(line)
    prepared_code = "\n".join(out_lines) + "\n"
    return prepared_code, upstream_source_sha, rewritten_includes


def prepare_upstream_test_source(kernel_dir: Path, upstream_test_file: str) -> str:
    """Read an upstream Linux KUnit test file and rewrite relative `#include "..."` paths.

    Rewriting local includes to resolved absolute paths lets the upstream test compile cleanly
    inside our unified evaluator slot without mutating the kernel's Kconfig or Makefiles.
    """
    prepared_code, _, _ = inspect_upstream_test_source(kernel_dir, upstream_test_file)
    return prepared_code


def evaluate_upstream_human_baseline(
    tasks: List[KUnitTask],
    kernel_dir: Path,
    build_dir: Path,
    output_dir: Path,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    resume: bool = True,
    evaluator_fn: Optional[UpstreamEvalFn] = None,
    on_conflict: str = "error",
) -> Dict[str, Any]:
    """Evaluate all tasks that have an upstream Linux KUnit reference test and export suites."""
    if on_conflict not in ("error", "rerun"):
        raise ValueError(f"Unsupported on_conflict policy: {on_conflict!r}")

    kdir = Path(kernel_dir).resolve()
    bdir = Path(build_dir).resolve()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suites_dir = out_dir / "human_tests"
    suites_dir.mkdir(exist_ok=True)
    per_task_dir = out_dir / "per_task"
    per_task_dir.mkdir(exist_ok=True)

    up_tasks = [t for t in tasks if t.has_upstream_kunit and t.upstream_test_file]
    rows: List[Dict[str, Any]] = []

    bound_eval: EvaluatorFn = (
        evaluator_fn
        if evaluator_fn is not None
        else bind_candidate_evaluator(
            kernel_dir=kdir,
            build_dir=bdir,
            jobs=jobs,
            timeout_sec=timeout_sec,
            subtract_boot_baseline=True,
            collect_coverage=True,
            runner=_dispatch_upstream_evaluate_candidate,
        )
    )

    def _run_eval(task_obj: KUnitTask, code: str) -> EvalResult:
        return bound_eval(task_obj, code)

    for idx, task in enumerate(up_tasks, start=1):
        assert task.upstream_test_file is not None
        cache_path = per_task_dir / f"{task.task_id}.json"
        test_out = suites_dir / f"{task.task_id}_test.c"

        # Inspect upstream source + rewritten local headers BEFORE checking cache
        code, upstream_src_sha, rewritten_includes = inspect_upstream_test_source(
            kdir, task.upstream_test_file
        )
        expected_cfg = build_upstream_checkpoint_config(
            task=task,
            kernel_dir=kdir,
            build_dir=bdir,
            upstream_source_sha256=upstream_src_sha,
            prepared_code_sha256=sha256_text(code),
            rewritten_local_includes=rewritten_includes,
            timeout_sec=timeout_sec,
            evaluator_fn=evaluator_fn,
        )

        if resume:
            outcome = load_upstream_checkpoint(
                cache_path=cache_path,
                test_out_path=test_out,
                prepared_code=code,
                expected_config=expected_cfg,
                restore_missing_test=True,
            )
            if outcome.status == "hit" and outcome.payload is not None:
                rec = outcome.payload
                rows.append(rec)
                if outcome.restored_test_file:
                    print(
                        f"[Human {idx}/{len(up_tasks)}] Regenerated missing {test_out.name} "
                        f"from verified upstream source."
                    )
                print(
                    f"[Human {idx}/{len(up_tasks)}] Resumed {task.task_id}: "
                    f"compiled={rec['compiled']}, passed={rec['kunit_passed']}, "
                    f"line={rec['line_coverage_pct']}%, target_line={rec['target_line_coverage_pct']}%"
                )
                continue
            if outcome.status != "missing":
                if on_conflict == "error":
                    raise outcome.to_conflict_error(task.task_id, "upstream_human")
                print(
                    f"[Human {idx}/{len(up_tasks)}] Invalidating cached {task.task_id} "
                    f"({outcome.status}: {outcome.reason}); re-evaluating."
                )

        # Upstream tests are almost always standalone KUnit C files; try standalone first,
        # falling back to in_file_include if standalone fails to compile.
        primary_mode = "standalone"
        t_primary = dataclasses.replace(task, integration_mode=primary_mode)
        ev = _run_eval(t_primary, code)
        used_mode = primary_mode
        if not ev.compiled and task.integration_mode == "in_file_include":
            t_alt = dataclasses.replace(task, integration_mode="in_file_include")
            ev_alt = _run_eval(t_alt, code)
            if ev_alt.compiled:
                ev = ev_alt
                used_mode = "in_file_include"

        rec = {
            "task_id": task.task_id,
            "tier": task.tier,
            "subsystem": task.subsystem,
            "target_file": task.target_file,
            "upstream_test_file": task.upstream_test_file,
            "used_integration_mode": used_mode,
            "compiled": ev.compiled,
            "kunit_passed": ev.kunit_passed,
            "tests_run": ev.tests_run,
            "tests_passed": ev.tests_passed,
            "tests_failed": ev.tests_failed,
            "line_coverage_pct": ev.line_coverage_pct,
            "lines_total": ev.lines_total,
            "branch_coverage_pct": ev.branch_coverage_pct,
            "target_line_coverage_pct": ev.target_line_coverage_pct,
            "target_branch_coverage_pct": ev.target_branch_coverage_pct,
            "target_lines_total": ev.target_lines_total,
            "coverage_status": ev.coverage_status,
            "execution_status": ev.execution_status,
            "test_status": ev.test_status,
            "gcc_errors": ev.gcc_errors[:5],
            "notes": ev.notes,
        }
        publish_upstream_artifacts(
            rec=rec,
            prepared_code=code,
            config=expected_cfg,
            cache_path=cache_path,
            test_out_path=test_out,
        )
        rows.append(rec)
        print(
            f"[Human {idx}/{len(up_tasks)}] {task.task_id} ({used_mode}): "
            f"compiled={ev.compiled}, passed={ev.kunit_passed} ({ev.tests_passed}/{ev.tests_run}), "
            f"line={ev.line_coverage_pct}%, target_line={ev.target_line_coverage_pct}%"
        )

    report, _ = write_upstream_reports(out_dir, rows)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate upstream Linux 6.12 human-written KUnit tests as a reference upper bound."
    )
    parser.add_argument("--kernel-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks", default=str(DEFAULT_BENCH2_PATH))
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--no-resume", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    tasks = load_tasks(args.tasks)
    bound_eval = bind_candidate_evaluator(
        kernel_dir=Path(args.kernel_dir),
        build_dir=Path(args.build_dir),
        jobs=args.jobs,
        timeout_sec=args.timeout,
        subtract_boot_baseline=True,
        collect_coverage=True,
        runner=_dispatch_upstream_evaluate_candidate,
    )
    try:
        rep = evaluate_upstream_human_baseline(
            tasks=tasks,
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            output_dir=Path(args.output_dir),
            jobs=args.jobs,
            timeout_sec=args.timeout,
            resume=not args.no_resume,
            evaluator_fn=bound_eval,
        )
    except CheckpointConflictError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rep["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
