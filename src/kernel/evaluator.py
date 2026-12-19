"""Kernel-layer KUnit environment preparation and candidate test execution orchestration.

Composes:
- `src/kernel/workspace.py` (single write/rollback/lock manager)
- `src/kernel/integration.py` (slot setup, targeted gcov, inline sanitization)
- `src/kernel/builder.py` (kunitconfig merge, initramfs, bzImage compilation)
- `src/kernel/qemu.py` (QEMU execution with 9p gcov export)
- `src/kernel/coverage.py` (function-scoped lcov/gcov coverage extraction)
- `src/kernel/parsers.py` (GCC diagnostics & hierarchical KTAP verdict parsing)
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.core import EvalResult, KUnitTask
from src.kernel.builder import (
    CommandRunner,
    build_bzimage,
    build_effective_kunitconfig,
    build_gcov_initramfs,
    detect_kasan_in_build_dir,
    run_cmd_subprocess,
    run_kunit_config,
    write_prepare_manifest,
)
from src.kernel.coverage import (
    extract_coverage_for_target,
    extract_target_function_spans,
)
from src.kernel.integration import (
    IDLE_SLOT_TEST_C,
    INLINE_HOOK_MARKER,
    INLINE_TEST_FILENAME,
    SLOT_REL_DIR,
    STUB_AGENT_TEST_C,
    enable_targeted_gcov,
    install_agent_slot,
    sanitize_inline_test_code,
)
from src.kernel.parsers import (
    CoverageResult,
    KUnitParseResult,
    parse_gcc_errors,
    parse_ktap_output,
)
from src.kernel.qemu import QemuExecutionResult, run_qemu_execution
from src.kernel.workspace import KernelWorkspace, atomic_write_text


def _sha256_file_optional(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_validated_boot_baseline(
    build_dir: Path,
    task_id: str,
) -> Tuple[Optional[List[int]], Optional[str]]:
    """Load boot baseline lines for task_id only when consistent with prepare_manifest.json.

    Returns `(baseline_lines, warning_note)`. Legacy build directories without
    `prepare_manifest.json` retain backwards-compatible direct loading of
    `boot_baseline_coverage.json`.
    """
    baseline_path = build_dir / "boot_baseline_coverage.json"
    manifest_path = build_dir / "prepare_manifest.json"

    if manifest_path.exists() and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return (
                None,
                "prepare_manifest.json is unreadable; refusing to apply unverified boot_baseline_coverage.json.",
            )
        if isinstance(manifest, dict):
            status = manifest.get("boot_baseline_status")
            valid_flag = manifest.get("boot_baseline_valid")
            expected_sha = manifest.get("boot_baseline_sha256")
            missing_targets = manifest.get("boot_baseline_missing_targets")

            if status == "capture_failed" or (valid_flag is False and status != "not_requested"):
                return (
                    None,
                    "Boot baseline capture failed during prepare; refusing to apply stale or unverified boot_baseline_coverage.json.",
                )
            if status == "not_requested" or (
                valid_flag is False and status == "not_requested"
            ):
                if baseline_path.exists():
                    return (
                        None,
                        "Boot baseline was not captured in latest prepare; ignoring stale boot_baseline_coverage.json.",
                    )
                return None, None
            if expected_sha is None:
                if baseline_path.exists():
                    return (
                        None,
                        "prepare_manifest.json has no valid boot_baseline_sha256; ignoring stale boot_baseline_coverage.json.",
                    )
                return None, None
            if not baseline_path.exists():
                return (
                    None,
                    "boot_baseline_coverage.json is missing despite prepare_manifest.json recording a captured baseline.",
                )
            actual_sha = _sha256_file_optional(baseline_path)
            if actual_sha != expected_sha:
                return (
                    None,
                    "boot_baseline_coverage.json SHA-256 does not match prepare_manifest.json; ignoring mismatched boot baseline.",
                )
            if isinstance(missing_targets, list) and task_id in missing_targets:
                return (
                    None,
                    f"Boot baseline coverage was unavailable for {task_id} during prepare "
                    "(unknown baseline, not verified zero hits); skipping boot baseline subtraction.",
                )

    if not baseline_path.exists():
        return None, None

    try:
        all_base = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return (
            None,
            "boot_baseline_coverage.json is corrupted or unreadable; skipping boot baseline subtraction.",
        )
    if not isinstance(all_base, dict):
        return (
            None,
            "boot_baseline_coverage.json has invalid structure; skipping boot baseline subtraction.",
        )
    raw_lines = all_base.get(task_id)
    if raw_lines is None:
        return None, None
    if not isinstance(raw_lines, list) or not all(
        isinstance(x, int) and not isinstance(x, bool) for x in raw_lines
    ):
        return (
            None,
            f"boot_baseline_coverage.json entry for {task_id} is malformed; skipping boot baseline subtraction.",
        )
    return list(raw_lines), None


def prepare_kernel_environment(
    kernel_dir: Path,
    build_dir: Path,
    base_config: Path,
    tasks: List[KUnitTask],
    jobs: Optional[int] = None,
    capture_baseline: bool = True,
    enable_kasan: bool = False,
    enable_ubsan: bool = False,
    extra_kconfig: Optional[List[str]] = None,
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
    *,
    run_cmd: Optional[CommandRunner] = None,
    build_initramfs_fn: Optional[Callable[[Path], Path]] = None,
    execute_qemu_fn: Optional[Callable[..., QemuExecutionResult]] = None,
    extract_coverage_fn: Optional[Callable[..., Tuple[CoverageResult, bool]]] = None,
) -> Dict[str, Any]:
    """One-time base setup: slot install, targeted gcov, BusyBox initramfs, base bzImage."""
    cmd_runner = run_cmd or run_cmd_subprocess
    initramfs_builder = (
        build_initramfs_fn
        if build_initramfs_fn is not None
        else (lambda out_p: build_gcov_initramfs(out_p, run_cmd=cmd_runner))
    )
    qemu_executor = (
        execute_qemu_fn
        if execute_qemu_fn is not None
        else (lambda *a, **kw: run_qemu_execution(*a, run_cmd=cmd_runner, **kw))
    )
    cov_extractor = (
        extract_coverage_fn
        if extract_coverage_fn is not None
        else (lambda *a, **kw: extract_coverage_for_target(*a, run_cmd=cmd_runner, **kw))
    )

    kernel_dir = kernel_dir.resolve()
    build_dir = build_dir.resolve()
    jobs = jobs or (os.cpu_count() or 2)
    build_dir.mkdir(parents=True, exist_ok=True)
    workspace = KernelWorkspace(
        kernel_dir=kernel_dir,
        build_dir=build_dir,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
    )

    with workspace.acquire_lock(operation="prepare_environment"):
        print(f"[prepare] 1/5 Installing permanent KUnit slot at {SLOT_REL_DIR} ...")
        agent_c = install_agent_slot(kernel_dir)
        agent_c.write_text(STUB_AGENT_TEST_C, encoding="utf-8")

        print(f"[prepare] 2/5 Enabling targeted gcov for {len(tasks)} benchmark targets ...")
        modified_mks = enable_targeted_gcov(kernel_dir, tasks)
        print(f"          Updated Makefiles: {modified_mks or '(already configured)'}")

        initramfs_path = build_dir / "gcov_initramfs.cpio.gz"
        print(f"[prepare] 3/5 Building BusyBox 9p initramfs -> {initramfs_path} ...")
        initramfs_builder(initramfs_path)

        effective_cfg_path = build_dir / "effective.kunitconfig"
        effective_cfg_text = build_effective_kunitconfig(
            base_config=base_config.resolve(),
            extra_kconfig=extra_kconfig,
            enable_kasan=enable_kasan,
            enable_ubsan=enable_ubsan,
        )
        effective_cfg_path.write_text(effective_cfg_text, encoding="utf-8")

        san_label = []
        if enable_kasan:
            san_label.append("KASAN")
        if enable_ubsan:
            san_label.append("UBSAN")
        san_suffix = f" [{'+'.join(san_label)}]" if san_label else ""
        print(
            f"[prepare] 4/5 Running kunit.py config (--arch=x86_64) with "
            f"{base_config.name}{san_suffix} ..."
        )
        cfg_proc = run_kunit_config(
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            effective_cfg_path=effective_cfg_path,
            run_cmd=cmd_runner,
        )
        if cfg_proc.returncode != 0:
            raise RuntimeError(f"kunit.py config failed:\n{cfg_proc.stdout}")

        print(f"[prepare] 5/5 Building base x86_64 kernel once (jobs={jobs}) ...")
        bld_proc, build_sec = build_bzimage(
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            jobs=jobs,
            run_cmd=cmd_runner,
        )
        if bld_proc.returncode != 0:
            errs = parse_gcc_errors(bld_proc.stdout)
            raise RuntimeError(
                f"Base kernel build failed after {build_sec}s.\nTop errors:\n"
                + "\n".join(errs or bld_proc.stdout.splitlines()[-30:])
            )

        qemu_mem_mb = 2048 if enable_kasan else 1024
        baseline_path = build_dir / "boot_baseline_coverage.json"
        preexisting_baseline = baseline_path.exists()
        baseline_data: Dict[str, List[int]] = {}
        boot_exec_status = "not_run"
        boot_returncode: Optional[int] = None
        boot_timed_out = False
        boot_gcov_ok = False
        boot_baseline_valid = False
        boot_baseline_status = "not_requested"
        boot_baseline_error: Optional[str] = None
        boot_baseline_preserved_existing = preexisting_baseline
        boot_verified_targets: List[str] = []
        boot_missing_targets: List[str] = []
        boot_exported_gcda_count: Optional[int] = None
        boot_reported_export_count: Optional[int] = None
        if capture_baseline:
            print("[prepare] Capturing boot-only gcov baseline (no-op test) ...")
            bzimage = build_dir / "arch" / "x86" / "boot" / "bzImage"
            with tempfile.TemporaryDirectory(prefix="gcov_boot_") as gdir:
                gcov_dir = Path(gdir)
                # Boot baseline legitimately executes without target candidate tests;
                # require clean QEMU completion (exit_status == "completed", returncode == 0,
                # not timed out), explicit gcov export marker, AND valid parsed target coverage
                # before trusting or publishing the baseline.
                boot_exec = qemu_executor(
                    bzimage, initramfs_path, gcov_dir, mem_mb=qemu_mem_mb
                )
                boot_exec_status = boot_exec.exit_status
                boot_returncode = boot_exec.returncode
                boot_timed_out = boot_exec.timed_out
                boot_reported_export_count = getattr(
                    boot_exec, "gcov_export_reported_count", None
                )
                boot_exported_gcda_count = sum(
                    1
                    for p in gcov_dir.rglob("*.gcda")
                    if p.is_file() and p.stat().st_size > 0
                )
                boot_clean_exit = (
                    boot_exec.exit_status == "completed"
                    and boot_exec.returncode == 0
                    and not boot_exec.timed_out
                )
                boot_marker_ok = bool(boot_clean_exit and boot_exec.gcov_export_marker_seen)
                if boot_marker_ok:
                    for task in tasks:
                        cov, cov_exported = cov_extractor(
                            kernel_dir, build_dir, gcov_dir, task, baseline_lines=None
                        )
                        if cov_exported and cov.lines_total > 0:
                            boot_verified_targets.append(task.task_id)
                            if cov.covered_lines:
                                baseline_data[task.task_id] = list(cov.covered_lines)
                        else:
                            boot_missing_targets.append(task.task_id)

                    if tasks and not boot_verified_targets:
                        boot_gcov_ok = False
                        boot_baseline_valid = False
                        boot_baseline_status = "capture_failed"
                        boot_baseline_preserved_existing = preexisting_baseline
                        boot_baseline_error = (
                            "Boot baseline capture produced no valid target coverage data "
                            f"(targets_total={len(tasks)}, targets_verified=0, "
                            f"missing_targets={len(boot_missing_targets)}, "
                            f"exported_gcda_files={boot_exported_gcda_count}, "
                            f"reported_export_count={boot_reported_export_count})"
                        )
                    else:
                        atomic_write_text(
                            baseline_path, json.dumps(baseline_data, indent=2)
                        )
                        boot_gcov_ok = True
                        boot_baseline_valid = True
                        boot_baseline_status = (
                            "captured_partial" if boot_missing_targets else "captured"
                        )
                        boot_baseline_preserved_existing = False
                else:
                    boot_gcov_ok = False
                    boot_baseline_valid = False
                    boot_baseline_status = "capture_failed"
                    boot_baseline_preserved_existing = preexisting_baseline
                    boot_baseline_error = (
                        f"Boot baseline capture failed "
                        f"(exit_status={boot_exec_status}, returncode={boot_returncode}, "
                        f"timed_out={boot_timed_out}, "
                        f"gcov_export_marker_seen={boot_exec.gcov_export_marker_seen}, "
                        f"reported_export_count={boot_reported_export_count})"
                    )
                print(
                    f"          Boot baseline done in {boot_exec.elapsed_seconds}s "
                    f"(status={boot_baseline_status}, exit_status={boot_exec_status}, "
                    f"returncode={boot_returncode}, gcov_ok={boot_gcov_ok}, "
                    f"targets_verified={len(boot_verified_targets)}/{len(tasks)}, "
                    f"targets_touched_by_boot={len(baseline_data)})"
                )

        manifest_path, kernel_release = write_prepare_manifest(
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            base_config=base_config,
            effective_cfg_path=effective_cfg_path,
            initramfs_path=initramfs_path,
            baseline_path=baseline_path,
            capture_baseline=capture_baseline,
            enable_kasan=enable_kasan,
            enable_ubsan=enable_ubsan,
            targets_instrumented=len(tasks),
            boot_baseline_valid=boot_baseline_valid,
            boot_baseline_status=boot_baseline_status,
            boot_baseline_exit_status=boot_exec_status,
            boot_baseline_returncode=boot_returncode,
            boot_baseline_timed_out=boot_timed_out,
            boot_baseline_gcov_ok=boot_gcov_ok,
            boot_baseline_error=boot_baseline_error,
            boot_baseline_preserved_existing=boot_baseline_preserved_existing,
            boot_baseline_verified_targets=boot_verified_targets,
            boot_baseline_missing_targets=boot_missing_targets,
            boot_baseline_exported_gcda_count=boot_exported_gcda_count,
            boot_baseline_reported_export_count=boot_reported_export_count,
        )

        summary = {
            "kernel_dir": str(kernel_dir),
            "build_dir": str(build_dir),
            "initramfs": str(initramfs_path),
            "prepare_manifest": str(manifest_path),
            "kernel_release": kernel_release,
            "base_build_seconds": build_sec,
            "targets_instrumented": len(tasks),
            "kasan_enabled": enable_kasan,
            "ubsan_enabled": enable_ubsan,
            "boot_baseline_targets": list(baseline_data.keys()),
            "boot_baseline_verified_targets": list(boot_verified_targets),
            "boot_baseline_missing_targets": list(boot_missing_targets),
            "boot_baseline_exported_gcda_count": boot_exported_gcda_count,
            "boot_baseline_reported_export_count": boot_reported_export_count,
            "boot_baseline_exit_status": boot_exec_status,
            "boot_baseline_returncode": boot_returncode,
            "boot_baseline_timed_out": boot_timed_out,
            "boot_baseline_gcov_ok": boot_gcov_ok,
            "boot_baseline_valid": boot_baseline_valid,
            "boot_baseline_status": boot_baseline_status,
            "boot_baseline_error": boot_baseline_error,
            "boot_baseline_preserved_existing": boot_baseline_preserved_existing,
        }
        print(f"[prepare] DONE! Base kernel ready in {build_sec}s.")
        return summary


def evaluate_kernel_candidate(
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
    *,
    run_cmd: Optional[CommandRunner] = None,
    execute_qemu_fn: Optional[Callable[..., QemuExecutionResult]] = None,
    extract_coverage_fn: Optional[Callable[..., Tuple[CoverageResult, bool]]] = None,
) -> EvalResult:
    """Incrementally compile candidate test, boot QEMU, parse KTAP + extract gcov/lcov coverage."""
    cmd_runner = run_cmd or run_cmd_subprocess
    qemu_executor = (
        execute_qemu_fn
        if execute_qemu_fn is not None
        else (lambda *a, **kw: run_qemu_execution(*a, run_cmd=cmd_runner, **kw))
    )
    cov_extractor = (
        extract_coverage_fn
        if extract_coverage_fn is not None
        else (lambda *a, **kw: extract_coverage_for_target(*a, run_cmd=cmd_runner, **kw))
    )

    kernel_dir = kernel_dir.resolve()
    build_dir = build_dir.resolve()
    jobs = jobs or (os.cpu_count() or 2)

    if not kernel_dir.exists() or not build_dir.exists():
        raise RuntimeError(
            "Environment not prepared yet! Run `evaluate_kunit.py prepare` first."
        )

    agent_c = kernel_dir / SLOT_REL_DIR / "agent_test.c"
    bzimage = build_dir / "arch" / "x86" / "boot" / "bzImage"
    initramfs = build_dir / "gcov_initramfs.cpio.gz"
    baseline_path = build_dir / "boot_baseline_coverage.json"

    is_inline = task.integration_mode == "in_file_include"
    target_path = kernel_dir / task.target_file
    slot_obj_path = build_dir / SLOT_REL_DIR / "agent_test.o"
    workspace = KernelWorkspace(
        kernel_dir=kernel_dir,
        build_dir=build_dir,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
    )

    # Hold cross-process locks across the ENTIRE lifecycle:
    # pre-check -> reading original source & baseline -> rewrite -> compile -> QEMU -> coverage -> rollback!
    with workspace.acquire_lock(operation="evaluate_candidate", create_missing_build_dir=False):
        if not agent_c.parent.exists() or not initramfs.exists():
            raise RuntimeError(
                "Environment not prepared yet! Run `evaluate_kunit.py prepare` first."
            )

        baseline_lines: Optional[List[int]] = None
        baseline_warning: Optional[str] = None
        if subtract_boot_baseline:
            baseline_lines, baseline_warning = _load_validated_boot_baseline(
                build_dir, task.task_id
            )

        # Extract function line spans BEFORE any inline mounting so line numbers match original source
        fn_spans = (
            extract_target_function_spans(kernel_dir, task) if collect_coverage else None
        )
        qemu_mem_mb = 2048 if detect_kasan_in_build_dir(build_dir) else 1024

        if is_inline:
            if not target_path.exists():
                raise FileNotFoundError(f"Target driver source not found: {target_path}")
            target_text = target_path.read_bytes().decode("utf-8", errors="replace")
            sanitized_test = sanitize_inline_test_code(test_code, target_text)
            session_cm = workspace.inline_eval_session(
                slot_path=agent_c,
                stub_code=STUB_AGENT_TEST_C,
                idle_slot_code=IDLE_SLOT_TEST_C,
                target_path=target_path,
                sanitized_test_code=sanitized_test,
                inline_filename=INLINE_TEST_FILENAME,
                hook_marker=INLINE_HOOK_MARKER,
                target_obj_path=build_dir / task.target_obj,
                slot_obj_path=slot_obj_path,
            )
        else:
            session_cm = workspace.standalone_eval_session(
                slot_path=agent_c,
                stub_code=STUB_AGENT_TEST_C,
                test_code=test_code,
                slot_obj_path=slot_obj_path,
            )

        with session_cm:
            # 1. Incremental build (only recompiles agent_test.c or target_file.c + relinks bzImage)
            bld_proc, build_sec = build_bzimage(
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                jobs=jobs,
                run_cmd=cmd_runner,
            )

            if bld_proc.returncode != 0:
                return EvalResult(
                    task_id=task.task_id,
                    target_file=task.target_file,
                    compiled=False,
                    kunit_passed=False,
                    build_seconds=build_sec,
                    gcc_errors=parse_gcc_errors(bld_proc.stdout),
                    notes=["Compilation failed; fix GCC/linker errors before running KUnit."],
                    execution_status="not_run",
                    test_status="not_run",
                    outcome_reason="compile_failed",
                    coverage_status="not_run" if collect_coverage else "not_requested",
                )

            # 2. Boot QEMU + run KUnit + optional gcov extraction via 9p
            with tempfile.TemporaryDirectory(prefix="gcov_run_") as gdir:
                gcov_dir = Path(gdir)
                exec_res = qemu_executor(
                    bzimage=bzimage,
                    initramfs=initramfs,
                    gcov_export_dir=gcov_dir,
                    filter_glob=filter_glob,
                    timeout_sec=timeout_sec,
                    mem_mb=qemu_mem_mb,
                )

                ktap: KUnitParseResult = parse_ktap_output(exec_res.output)
                cov = CoverageResult(target_file=task.target_file)
                cov_exported = False
                if not collect_coverage:
                    coverage_status = "not_requested"
                else:
                    qemu_clean_for_gcov = (
                        exec_res.exit_status == "completed"
                        and exec_res.returncode == 0
                        and not exec_res.timed_out
                        and exec_res.gcov_export_marker_seen
                    )
                    if qemu_clean_for_gcov:
                        cov, cov_exported = cov_extractor(
                            kernel_dir=kernel_dir,
                            build_dir=build_dir,
                            gcov_export_dir=gcov_dir,
                            task=task,
                            baseline_lines=baseline_lines,
                            target_function_spans=fn_spans,
                        )
                    coverage_status = (
                        "available" if (cov_exported and cov.lines_total > 0) else "unavailable"
                    )

            # Classify execution, test verdict, and primary queryable reason independently of coverage
            execution_status = exec_res.exit_status
            if ktap.has_sanitizer_error:
                outcome_reason = "sanitizer_error"
                test_status = "sanitizer_error"
                kunit_passed = False
            elif ktap.kernel_panic:
                outcome_reason = "kernel_panic"
                test_status = "kernel_panic"
                kunit_passed = False
            elif exec_res.timed_out:
                outcome_reason = "timed_out"
                if ktap.tests_failed > 0:
                    test_status = "assertion_failed"
                elif ktap.ktap_detected and not ktap.completed:
                    test_status = "incomplete"
                else:
                    test_status = "timed_out"
                kunit_passed = False
            elif execution_status == "nonzero_exit":
                outcome_reason = "nonzero_exit"
                if ktap.tests_failed > 0:
                    test_status = "assertion_failed"
                elif ktap.ktap_detected and not ktap.completed:
                    test_status = "incomplete"
                else:
                    test_status = "nonzero_exit"
                kunit_passed = False
            elif ktap.tests_failed > 0:
                outcome_reason = "assertion_failed"
                test_status = "assertion_failed"
                kunit_passed = False
            elif ktap.ktap_detected and (not ktap.completed or bool(ktap.plan_mismatches)):
                outcome_reason = "incomplete_test_run"
                test_status = "incomplete"
                kunit_passed = False
            elif ktap.tests_run == 0:
                outcome_reason = "no_tests_run"
                test_status = "no_tests_run"
                kunit_passed = False
            elif ktap.tests_passed == 0 and ktap.tests_skipped > 0:
                outcome_reason = "all_skipped"
                test_status = "all_skipped"
                kunit_passed = False
            elif ktap.all_passed and execution_status == "completed":
                outcome_reason = "passed"
                test_status = "passed"
                kunit_passed = True
            else:
                outcome_reason = "incomplete_test_run"
                test_status = "incomplete"
                kunit_passed = False

            notes: List[str] = []
            if baseline_warning:
                notes.append(baseline_warning)
            if exec_res.timed_out:
                notes.append(
                    f"QEMU timed out after {timeout_sec}s; test execution did not finish."
                )
            elif execution_status == "nonzero_exit":
                notes.append(
                    f"QEMU exited abnormally with return code {exec_res.returncode}."
                )
            if ktap.tests_run == 0:
                notes.append(
                    "No KUnit test cases executed! Check kunit_test_suite(...) registration."
                )
            elif test_status == "all_skipped":
                notes.append("All KUnit test cases were skipped (0 passed).")
            if ktap.plan_mismatches:
                notes.append(
                    f"Incomplete KTAP output / plan mismatch: {'; '.join(ktap.plan_mismatches[:3])}."
                )
            if ktap.has_sanitizer_error:
                notes.append(
                    "KASAN/UBSAN memory or undefined-behavior violation detected! Fix memory safety before finishing."
                )
            if collect_coverage and coverage_status == "unavailable":
                if exec_res.timed_out or execution_status == "nonzero_exit":
                    notes.append("QEMU did not exit cleanly (coverage unavailable).")
                elif not exec_res.gcov_export_marker_seen:
                    notes.append("gcov 9p export marker not seen (coverage unavailable).")
                elif not cov_exported:
                    notes.append(
                        f"No .gcda exported for {task.target_obj} (coverage unavailable)."
                    )
                else:
                    notes.append(
                        f"No executable coverage lines parsed for {task.target_file} (coverage unavailable)."
                    )

            return EvalResult(
                task_id=task.task_id,
                target_file=task.target_file,
                compiled=True,
                kunit_passed=kunit_passed,
                tests_run=ktap.tests_run,
                tests_passed=ktap.tests_passed,
                tests_failed=ktap.tests_failed,
                tests_skipped=ktap.tests_skipped,
                kernel_panic=ktap.kernel_panic,
                sanitizer_error=ktap.has_sanitizer_error,
                line_coverage_pct=cov.line_coverage_pct,
                lines_covered=cov.lines_covered,
                lines_total=cov.lines_total,
                branch_coverage_pct=cov.branch_coverage_pct,
                branches_covered=cov.branches_covered,
                branches_total=cov.branches_total,
                target_line_coverage_pct=cov.target_line_coverage_pct,
                target_lines_covered=cov.target_lines_covered,
                target_lines_total=cov.target_lines_total,
                target_branch_coverage_pct=cov.target_branch_coverage_pct,
                target_branches_covered=cov.target_branches_covered,
                target_branches_total=cov.target_branches_total,
                coverage_tool=cov.source_tool,
                gcov_exported=cov_exported,
                build_seconds=build_sec,
                run_seconds=exec_res.elapsed_seconds,
                failed_cases=ktap.failed_cases,
                failure_diagnostics=ktap.failure_diagnostics,
                panic_lines=ktap.panic_lines,
                sanitizer_lines=ktap.sanitizer_lines,
                covered_lines=cov.covered_lines,
                uncovered_lines=cov.uncovered_lines,
                target_uncovered_lines=cov.target_uncovered_lines,
                function_coverage=cov.function_coverage,
                notes=notes,
                execution_status=execution_status,
                test_status=test_status,
                outcome_reason=outcome_reason,
                coverage_status=coverage_status,
                qemu_timed_out=exec_res.timed_out,
                qemu_returncode=exec_res.returncode,
                tests_planned=ktap.tests_planned,
                suites_planned=ktap.suites_planned,
                suites_completed=ktap.suites_completed,
                ktap_completed=ktap.completed,
                incomplete_suites=ktap.incomplete_suites,
                plan_mismatches=ktap.plan_mismatches,
            )
