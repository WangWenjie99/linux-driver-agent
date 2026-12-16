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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.benchmark.evaluate_kunit import EvalResult, evaluate_candidate
from src.benchmark.tasks import KUnitTask, load_tasks


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH2_PATH = REPO_ROOT / "datasets" / "tasks" / "driver_kunit_bench_v2.jsonl"
LOCAL_INCLUDE_RE = re.compile(r'^(\s*#\s*include\s*)"([^"]+)"(.*)$')


def prepare_upstream_test_source(kernel_dir: Path, upstream_test_file: str) -> str:
    """Read an upstream Linux KUnit test file and rewrite relative `#include "..."` paths.

    Rewriting local includes to resolved absolute paths lets the upstream test compile cleanly
    inside our unified evaluator slot without mutating the kernel's Kconfig or Makefiles.
    """
    kdir = Path(kernel_dir).resolve()
    up_path = (kdir / upstream_test_file).resolve()
    if not up_path.exists():
        raise FileNotFoundError(f"Upstream KUnit test not found: {up_path}")

    raw_text = up_path.read_text(encoding="utf-8", errors="replace")
    out_lines: List[str] = []
    for line in raw_text.splitlines():
        m = LOCAL_INCLUDE_RE.match(line)
        if m:
            prefix, rel_hdr, suffix = m.group(1), m.group(2), m.group(3)
            cand = (up_path.parent / rel_hdr).resolve()
            if cand.exists():
                out_lines.append(f'{prefix}"{cand}"{suffix}')
                continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


UpstreamEvalFn = Callable[[KUnitTask, str], EvalResult]


def evaluate_upstream_human_baseline(
    tasks: List[KUnitTask],
    kernel_dir: Path,
    build_dir: Path,
    output_dir: Path,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    resume: bool = True,
    evaluator_fn: Optional[UpstreamEvalFn] = None,
) -> Dict[str, Any]:
    """Evaluate all tasks that have an upstream Linux KUnit reference test and export suites."""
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

    def _run_eval(task_obj: KUnitTask, code: str) -> EvalResult:
        if evaluator_fn is not None:
            return evaluator_fn(task_obj, code)
        return evaluate_candidate(
            task=task_obj,
            test_code=code,
            kernel_dir=kdir,
            build_dir=bdir,
            jobs=jobs,
            timeout_sec=timeout_sec,
        )

    for idx, task in enumerate(up_tasks, start=1):
        assert task.upstream_test_file is not None
        cache_path = per_task_dir / f"{task.task_id}.json"
        test_out = suites_dir / f"{task.task_id}_test.c"

        if resume and cache_path.exists():
            rec = json.loads(cache_path.read_text(encoding="utf-8"))
            rows.append(rec)
            print(
                f"[Human {idx}/{len(up_tasks)}] Resumed {task.task_id}: "
                f"compiled={rec['compiled']}, passed={rec['kunit_passed']}, "
                f"line={rec['line_coverage_pct']}%, target_line={rec['target_line_coverage_pct']}%"
            )
            continue

        code = prepare_upstream_test_source(kdir, task.upstream_test_file)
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

        if ev.compiled and ev.kunit_passed:
            test_out.write_text(code, encoding="utf-8")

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
            "branch_coverage_pct": ev.branch_coverage_pct,
            "target_line_coverage_pct": ev.target_line_coverage_pct,
            "target_branch_coverage_pct": ev.target_branch_coverage_pct,
            "target_lines_total": ev.target_lines_total,
            "gcc_errors": ev.gcc_errors[:5],
            "notes": ev.notes,
        }
        cache_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append(rec)
        print(
            f"[Human {idx}/{len(up_tasks)}] {task.task_id} ({used_mode}): "
            f"compiled={ev.compiled}, passed={ev.kunit_passed} ({ev.tests_passed}/{ev.tests_run}), "
            f"line={ev.line_coverage_pct}%, target_line={ev.target_line_coverage_pct}%"
        )

    n = len(rows)
    compiled_cnt = sum(1 for r in rows if r["compiled"])
    passed_cnt = sum(1 for r in rows if r["kunit_passed"])
    passing_rows = [r for r in rows if r["kunit_passed"]]
    pn = len(passing_rows)

    summary = {
        "tasks_total": n,
        "compiled_count": compiled_cnt,
        "passed_count": passed_cnt,
        "compile_rate_pct": round((compiled_cnt / n) * 100.0, 2) if n else 0.0,
        "pass_rate_pct": round((passed_cnt / n) * 100.0, 2) if n else 0.0,
        "avg_line_coverage_on_passing_pct": (
            round(sum(r["line_coverage_pct"] for r in passing_rows) / pn, 2) if pn else 0.0
        ),
        "avg_target_line_coverage_on_passing_pct": (
            round(
                sum(
                    (
                        r["target_line_coverage_pct"]
                        if r.get("target_lines_total", 0) > 0
                        else r["line_coverage_pct"]
                    )
                    for r in passing_rows
                )
                / pn,
                2,
            )
            if pn
            else 0.0
        ),
    }

    report = {
        "meta": {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tasks_evaluated": n,
        },
        "summary": summary,
        "results": rows,
    }
    (out_dir / "human_baseline_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_lines = [
        "# Upstream Linux 6.12 Human Maintainer KUnit Reference Report",
        "",
        f"- **Evaluated**: `{n}` upstream-reference tasks (`{passed_cnt}/{n}` compiled & passed in unified harness)",
        f"- **Avg File Line Coverage (passing)**: `{summary['avg_line_coverage_on_passing_pct']}%`",
        f"- **Avg Target-Function Line Coverage (passing)**: `{summary['avg_target_line_coverage_on_passing_pct']}%`",
        "",
        "| Tier | Task ID | Upstream Test | Mode | Status | File Line% | Target Line% | Branch% |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        st = (
            f"PASS({r['tests_passed']}/{r['tests_run']})"
            if r["kunit_passed"]
            else ("COMPILE_FAIL" if not r["compiled"] else f"FAIL({r['tests_passed']}/{r['tests_run']})")
        )
        t_cov = (
            f"{r['target_line_coverage_pct']}%"
            if r.get("target_lines_total", 0) > 0
            else f"{r['line_coverage_pct']}%"
        )
        md_lines.append(
            f"| `{r['tier']}` | `{r['task_id']}` | `{r['upstream_test_file']}` | `{r['used_integration_mode']}` | "
            f"{st} | {r['line_coverage_pct']}% | {t_cov} | {r['branch_coverage_pct']}% |"
        )
    (out_dir / "human_baseline_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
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
    args = parser.parse_args(argv)

    tasks = load_tasks(args.tasks)
    rep = evaluate_upstream_human_baseline(
        tasks=tasks,
        kernel_dir=Path(args.kernel_dir),
        build_dir=Path(args.build_dir),
        output_dir=Path(args.output_dir),
        jobs=args.jobs,
        timeout_sec=args.timeout,
        resume=not args.no_resume,
    )
    print(json.dumps(rep["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
