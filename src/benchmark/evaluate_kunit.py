"""Phase 1 automated KUnit + gcov/lcov benchmark evaluator & CLI adapter.

Delegates core kernel preparation, build, QEMU execution, coverage extraction,
and inline/standalone test integration to focused modules under `src/kernel/`:
- `src/kernel/workspace.py` (single write/rollback/lock entry)
- `src/kernel/integration.py` (slot install, targeted gcov, inline mounting)
- `src/kernel/builder.py` (kunitconfig merge, initramfs, bzImage build)
- `src/kernel/qemu.py` (QEMU execution with 9p gcov export)
- `src/kernel/coverage.py` (function-scoped lcov/gcov extraction)
- `src/kernel/evaluator.py` (environment preparation & candidate evaluation)

Preserves all legacy module-level symbols, signatures, CLI subcommands, and
`unittest.mock.patch` interception points (`_run_cmd`, `build_gcov_initramfs`,
`run_qemu_with_gcov`, `run_qemu_execution`, `_extract_coverage_for_target`,
`evaluate_candidate`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.core import (
    VALID_COVERAGE_STATUSES,
    VALID_EXECUTION_STATUSES,
    VALID_OUTCOME_REASONS,
    VALID_TEST_STATUSES,
    EvalResult,
    KUnitTask,
)
from src.kernel.builder import (
    KASAN_KCONFIG_LINES,
    UBSAN_KCONFIG_LINES,
    build_effective_kunitconfig,
    build_gcov_initramfs as _kernel_build_gcov_initramfs,
    detect_kasan_in_build_dir as _detect_kasan_in_build_dir,
    run_cmd_subprocess as _kernel_run_cmd,
)
from src.kernel.coverage import (
    detect_lcov_major_version as _kernel_detect_lcov_major_version,
    extract_coverage_for_target as _kernel_extract_coverage_for_target,
    extract_target_function_spans as _extract_target_function_spans,
)
from src.kernel.evaluator import (
    evaluate_kernel_candidate,
    prepare_kernel_environment,
)
from src.kernel.integration import (
    GCOV_MARKER,
    IDLE_SLOT_TEST_C,
    INLINE_HOOK_MARKER,
    INLINE_TEST_FILENAME,
    SLOT_KCONFIG,
    SLOT_MAKEFILE,
    SLOT_REL_DIR,
    SMOKE_TEST_RTC_LIB_C,
    STUB_AGENT_TEST_C,
    enable_targeted_gcov,
    install_agent_slot,
    mount_inline_kunit_test,
    sanitize_inline_test_code,
    unmount_inline_kunit_test,
)
from src.kernel.parsers import (
    CoverageResult,
    KUnitParseResult,
    parse_gcc_errors,
    parse_gcov_file,
    parse_ktap_output,
    parse_lcov_info,
)
from src.kernel.qemu import (
    QemuExecutionResult,
    parse_gcov_export_marker,
    run_qemu_execution as _kernel_run_qemu_execution,
)

from src.resources import (
    default_phase1_base_config_path,
    resolve_resource_path,
)

from .tasks import DEFAULT_TASKS_PATH, get_task_by_id, load_tasks


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CONFIG = default_phase1_base_config_path()


def _run_cmd(
    cmd: List[str],
    cwd: Optional[Path] = None,
    timeout: Optional[int] = None,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    return _kernel_run_cmd(cmd, cwd=cwd, timeout=timeout, env=env)


def _dispatch_run_cmd(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """Always resolve `_run_cmd` on this module so legacy `mock.patch` targets intercept calls."""
    return _run_cmd(*args, **kwargs)


def build_gcov_initramfs(output_path: Path, busybox_bin: Optional[Path] = None) -> Path:
    """Create a tiny BusyBox initramfs that exports /sys/kernel/debug/gcov via virtio-9p."""
    return _kernel_build_gcov_initramfs(
        output_path=output_path,
        busybox_bin=busybox_bin,
        run_cmd=_dispatch_run_cmd,
    )


def _detect_lcov_major_version() -> int:
    return _kernel_detect_lcov_major_version(run_cmd=_dispatch_run_cmd)


def _extract_coverage_for_target(
    kernel_dir: Path,
    build_dir: Path,
    gcov_export_dir: Path,
    task: KUnitTask,
    baseline_lines: Optional[List[int]] = None,
    target_function_spans: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Tuple[CoverageResult, bool]:
    """Pair exported `.gcda` with build-dir `.gcno` and compute line/branch coverage."""
    return _kernel_extract_coverage_for_target(
        kernel_dir=kernel_dir,
        build_dir=build_dir,
        gcov_export_dir=gcov_export_dir,
        task=task,
        baseline_lines=baseline_lines,
        target_function_spans=target_function_spans,
        run_cmd=_dispatch_run_cmd,
    )


def run_qemu_execution(
    bzimage: Path,
    initramfs: Path,
    gcov_export_dir: Path,
    filter_glob: Optional[str] = None,
    timeout_sec: int = 90,
    mem_mb: int = 1024,
) -> QemuExecutionResult:
    """Boot compiled x86_64 KUnit bzImage in QEMU and return structured execution telemetry."""
    return _kernel_run_qemu_execution(
        bzimage=bzimage,
        initramfs=initramfs,
        gcov_export_dir=gcov_export_dir,
        filter_glob=filter_glob,
        timeout_sec=timeout_sec,
        mem_mb=mem_mb,
        run_cmd=_dispatch_run_cmd,
    )


def run_qemu_with_gcov(
    bzimage: Path,
    initramfs: Path,
    gcov_export_dir: Path,
    filter_glob: Optional[str] = None,
    timeout_sec: int = 90,
    mem_mb: int = 1024,
) -> Tuple[str, float, bool]:
    """Legacy 3-tuple wrapper around run_qemu_execution for backwards compatibility."""
    res = run_qemu_execution(
        bzimage=bzimage,
        initramfs=initramfs,
        gcov_export_dir=gcov_export_dir,
        filter_glob=filter_glob,
        timeout_sec=timeout_sec,
        mem_mb=mem_mb,
    )
    return res.output, res.elapsed_seconds, res.gcov_export_marker_seen


_ORIGINAL_RUN_QEMU_WITH_GCOV = run_qemu_with_gcov


def _execute_qemu(
    bzimage: Path,
    initramfs: Path,
    gcov_export_dir: Path,
    filter_glob: Optional[str] = None,
    timeout_sec: int = 90,
    mem_mb: int = 1024,
) -> QemuExecutionResult:
    """Invoke structured run_qemu_execution directly, or adapt legacy mocks of run_qemu_with_gcov."""
    if run_qemu_with_gcov is not _ORIGINAL_RUN_QEMU_WITH_GCOV:
        ret = run_qemu_with_gcov(
            bzimage=bzimage,
            initramfs=initramfs,
            gcov_export_dir=gcov_export_dir,
            filter_glob=filter_glob,
            timeout_sec=timeout_sec,
            mem_mb=mem_mb,
        )
        if isinstance(ret, QemuExecutionResult):
            return ret
        serial_out, run_sec, gcov_ok = ret
        timed_out = "[EVALUATOR ERROR] QEMU timed out" in serial_out
        _, reported_count = parse_gcov_export_marker(serial_out)
        return QemuExecutionResult(
            output=serial_out,
            returncode=None if timed_out else 0,
            timed_out=timed_out,
            elapsed_seconds=float(run_sec),
            gcov_export_marker_seen=bool(gcov_ok) and not timed_out,
            exit_status="timed_out" if timed_out else "completed",
            error_detail="QEMU timed out (adapted from legacy wrapper)" if timed_out else "",
            gcov_export_reported_count=None if timed_out else reported_count,
        )
    return run_qemu_execution(
        bzimage=bzimage,
        initramfs=initramfs,
        gcov_export_dir=gcov_export_dir,
        filter_glob=filter_glob,
        timeout_sec=timeout_sec,
        mem_mb=mem_mb,
    )


def prepare_environment(
    kernel_dir: Path,
    build_dir: Path,
    base_config: Path = DEFAULT_BASE_CONFIG,
    tasks_path: Path = DEFAULT_TASKS_PATH,
    jobs: Optional[int] = None,
    capture_baseline: bool = True,
    enable_kasan: bool = False,
    enable_ubsan: bool = False,
    extra_kconfig: Optional[List[str]] = None,
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """One-time base setup: slot install, targeted gcov, BusyBox initramfs, base bzImage."""
    tasks = load_tasks(tasks_path)
    resolved_base_cfg = resolve_resource_path(base_config)
    return prepare_kernel_environment(
        kernel_dir=kernel_dir,
        build_dir=build_dir,
        base_config=resolved_base_cfg,
        tasks=tasks,
        jobs=jobs,
        capture_baseline=capture_baseline,
        enable_kasan=enable_kasan,
        enable_ubsan=enable_ubsan,
        extra_kconfig=extra_kconfig,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
        run_cmd=_dispatch_run_cmd,
        build_initramfs_fn=lambda out_p: build_gcov_initramfs(out_p),
        execute_qemu_fn=lambda *a, **kw: _execute_qemu(*a, **kw),
        extract_coverage_fn=lambda *a, **kw: _extract_coverage_for_target(*a, **kw),
    )


def evaluate_candidate(
    task: KUnitTask,
    test_code: str,
    kernel_dir: Path,
    build_dir: Path,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    subtract_boot_baseline: bool = True,
    filter_glob: Optional[str] = None,
    collect_coverage: bool = True,
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
) -> EvalResult:
    """Incrementally compile candidate test, boot QEMU, parse KTAP + extract gcov/lcov coverage."""
    return evaluate_kernel_candidate(
        task=task,
        test_code=test_code,
        kernel_dir=kernel_dir,
        build_dir=build_dir,
        jobs=jobs,
        timeout_sec=timeout_sec,
        subtract_boot_baseline=subtract_boot_baseline,
        filter_glob=filter_glob,
        collect_coverage=collect_coverage,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
        run_cmd=_dispatch_run_cmd,
        execute_qemu_fn=lambda *a, **kw: _execute_qemu(*a, **kw),
        extract_coverage_fn=lambda *a, **kw: _extract_coverage_for_target(*a, **kw),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Linux-Driver-Agent Phase 1 KUnit + gcov/lcov evaluator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-tasks
    p_list = sub.add_parser("list-tasks", help="List all tasks in the Phase 1 benchmark")
    p_list.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p_list.add_argument("--tier", choices=["easy", "medium", "hard"], default=None)

    # prepare
    p_prep = sub.add_parser("prepare", help="One-time base kernel + initramfs + gcov setup")
    p_prep.add_argument("--kernel-dir", required=True, help="Path to unpacked linux-6.12")
    p_prep.add_argument("--build-dir", required=True, help="Output build dir (e.g. /content/work/.kunit_p1)")
    p_prep.add_argument("--base-config", default=str(DEFAULT_BASE_CONFIG))
    p_prep.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p_prep.add_argument("--jobs", type=int, default=None)
    p_prep.add_argument("--no-baseline", action="store_true")
    p_prep.add_argument("--kasan", action="store_true", help="Enable KASAN generic inline memory sanitizer")
    p_prep.add_argument("--ubsan", action="store_true", help="Enable UBSAN bounds/shift sanitizer")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a candidate KUnit test file on a task")
    p_eval.add_argument("--task-id", required=True)
    p_eval.add_argument("--test-file", required=True)
    p_eval.add_argument("--kernel-dir", required=True)
    p_eval.add_argument("--build-dir", required=True)
    p_eval.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p_eval.add_argument("--jobs", type=int, default=None)
    p_eval.add_argument("--timeout", type=int, default=90)
    p_eval.add_argument("--filter-glob", default=None)
    p_eval.add_argument("--keep-boot-baseline", action="store_true")
    p_eval.add_argument("--output-json", default=None)

    # smoke-test
    p_smoke = sub.add_parser("smoke-test", help="Run built-in golden test on p1_easy_rtc_lib")
    p_smoke.add_argument("--kernel-dir", required=True)
    p_smoke.add_argument("--build-dir", required=True)
    p_smoke.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p_smoke.add_argument("--jobs", type=int, default=None)
    p_smoke.add_argument("--output-json", default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-tasks":
        tasks = load_tasks(args.tasks, tier=args.tier)
        print(f"Total tasks: {len(tasks)}")
        for t in tasks:
            up = "upstream-ref" if t.has_upstream_kunit else "no-upstream-test"
            print(
                f"  [{t.tier:6s}] {t.task_id:26s} | {t.target_file:38s} | "
                f"{t.source_lines:4d} lines | {up}"
            )
        return 0

    if args.command == "prepare":
        summary = prepare_environment(
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            base_config=Path(args.base_config),
            tasks_path=Path(args.tasks),
            jobs=args.jobs,
            capture_baseline=not args.no_baseline,
            enable_kasan=args.kasan,
            enable_ubsan=args.ubsan,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if not args.no_baseline and not summary.get("boot_baseline_valid", False):
            return 1
        return 0

    if args.command == "evaluate":
        task = get_task_by_id(args.task_id, args.tasks)
        test_code = Path(args.test_file).read_text(encoding="utf-8")
        res = evaluate_candidate(
            task=task,
            test_code=test_code,
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            jobs=args.jobs,
            timeout_sec=args.timeout,
            subtract_boot_baseline=not args.keep_boot_baseline,
            filter_glob=args.filter_glob,
        )
        payload = json.dumps(res.to_dict(), indent=2, ensure_ascii=False)
        print(payload)
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(payload, encoding="utf-8")
        return 0 if res.kunit_passed else 1

    if args.command == "smoke-test":
        task = get_task_by_id("p1_easy_rtc_lib", args.tasks)
        res = evaluate_candidate(
            task=task,
            test_code=SMOKE_TEST_RTC_LIB_C,
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            jobs=args.jobs,
        )
        payload = json.dumps(res.to_dict(), indent=2, ensure_ascii=False)
        print(payload)
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(payload, encoding="utf-8")
        return (
            0
            if (
                res.kunit_passed
                and res.coverage_status != "unavailable"
                and res.line_coverage_pct > 0
            )
            else 1
        )

    return 2


if __name__ == "__main__":
    sys.exit(main())
