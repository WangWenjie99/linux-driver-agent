"""Target-driver gcov/lcov coverage extraction and function-span matching.

Shares canonical C function span parsing from `src/kernel/analysis.py` and
uses `src/kernel/workspace.py` (`staged_temp_file`) so temporary `.gcda` placement
is always rolled back cleanly.
"""

from __future__ import annotations

import contextlib
import posixpath
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.core import KUnitTask
from src.kernel.analysis import match_target_function_spans
from src.kernel.builder import CommandRunner, run_cmd_subprocess
from src.kernel.parsers import (
    CoverageResult,
    extract_gcov_source_path,
    gcov_source_matches_target,
    parse_gcov_file,
    parse_lcov_info,
)
from src.kernel.workspace import staged_temp_file


def detect_lcov_major_version(*, run_cmd: Optional[CommandRunner] = None) -> int:
    """Return detected lcov major version (e.g. 1 or 2), or 0 if lcov is unavailable."""
    cmd_runner = run_cmd or run_cmd_subprocess
    proc = cmd_runner(["lcov", "--version"])
    if proc.returncode != 0:
        return 0
    for token in proc.stdout.replace(".", " ").split():
        if token.isdigit():
            return int(token)
    return 1


def extract_target_function_spans(
    kernel_dir: Path,
    task: KUnitTask,
) -> Optional[Dict[str, Tuple[int, int]]]:
    """Compute exact 1-based [start_line, end_line] ranges for task.target_functions."""
    if not task.target_functions:
        return None
    target_path = kernel_dir / task.target_file
    if not target_path.exists():
        return None
    source_text = target_path.read_text(encoding="utf-8", errors="replace")
    mapping = match_target_function_spans(source_text, task.target_functions)
    return mapping or None


def extract_coverage_for_target(
    kernel_dir: Path,
    build_dir: Path,
    gcov_export_dir: Path,
    task: KUnitTask,
    baseline_lines: Optional[List[int]] = None,
    target_function_spans: Optional[Dict[str, Tuple[int, int]]] = None,
    *,
    run_cmd: Optional[CommandRunner] = None,
) -> Tuple[CoverageResult, bool]:
    """Pair exported `.gcda` with build-dir `.gcno` and compute line/branch coverage."""
    cmd_runner = run_cmd or run_cmd_subprocess
    obj_rel = Path(task.target_obj)
    stem = obj_rel.stem
    gcda_name = f"{stem}.gcda"
    gcno_path = build_dir / obj_rel.with_suffix(".gcno")

    # Find exported .gcda matching the target's full relative directory + stem.
    # Never fall back to a same-basename `.gcda` from another directory.
    expected_suffix = posixpath.normpath(
        str(obj_rel.with_suffix(".gcda")).replace("\\", "/")
    ).lstrip("./")
    build_dir_prefix = posixpath.normpath(str(build_dir.resolve()).replace("\\", "/")).lstrip("/")
    exact_build_suffix = f"{build_dir_prefix}/{expected_suffix}" if build_dir_prefix else expected_suffix

    exact_matches: List[Path] = []
    suffix_matches: List[Path] = []
    for cand in sorted(gcov_export_dir.rglob(gcda_name)):
        if not cand.is_file():
            continue
        rel_posix = cand.relative_to(gcov_export_dir).as_posix()
        if rel_posix == exact_build_suffix or rel_posix.endswith("/" + exact_build_suffix):
            exact_matches.append(cand)
        elif rel_posix == expected_suffix or rel_posix.endswith("/" + expected_suffix):
            suffix_matches.append(cand)

    exported_gcda: Optional[Path] = (
        exact_matches[0]
        if exact_matches
        else (suffix_matches[0] if suffix_matches else None)
    )

    if exported_gcda is None or not exported_gcda.exists() or exported_gcda.stat().st_size == 0:
        return CoverageResult(target_file=task.target_file), False

    if not gcno_path.exists():
        return CoverageResult(target_file=task.target_file), False

    # Place .gcda temporarily next to .gcno inside build_dir via pre-write ExitStack cleanup
    # so subsequent evaluations never inherit stale counts and pre-existing files are never blind-deleted.
    placed_gcda = gcno_path.with_suffix(".gcda")
    with staged_temp_file(placed_gcda, src_path=exported_gcda):
        # Strategy 1: lcov (preferred, handles headers & paths cleanly)
        lcov_ver = detect_lcov_major_version(run_cmd=cmd_runner)
        if lcov_ver > 0:
            with contextlib.ExitStack() as lcov_stack:
                with tempfile.NamedTemporaryFile(suffix=".info", delete=False) as tf:
                    info_path = Path(tf.name)
                lcov_stack.callback(lambda p=info_path: p.unlink(missing_ok=True))
                cmd = [
                    "lcov",
                    "--capture",
                    "--directory",
                    str(gcno_path.parent),
                    "--base-directory",
                    str(kernel_dir),
                    "--output-file",
                    str(info_path),
                ]
                if lcov_ver >= 2:
                    cmd.extend(
                        [
                            "--branch-coverage",
                            "--ignore-errors",
                            "inconsistent,gcov,source,empty,unused,format,negative",
                        ]
                    )
                else:
                    cmd.extend(["--rc", "lcov_branch_coverage=1"])

                proc = cmd_runner(cmd, cwd=build_dir)
                if proc.returncode == 0 and info_path.exists() and info_path.stat().st_size > 0:
                    cov = parse_lcov_info(
                        info_path.read_text(encoding="utf-8", errors="ignore"),
                        task.target_file,
                        baseline_covered_lines=baseline_lines,
                        target_function_spans=target_function_spans,
                    )
                    if cov.lines_total > 0:
                        return cov, True

        # Strategy 2: pure `gcov -b -c` fallback isolated in a per-run temp directory.
        # Pre-existing `.gcov` files in build_dir are never read and never deleted;
        # any unexpected new `.gcov` dropped in build_dir is still cleaned on exit.
        preexisting_gcov = {p.resolve() for p in build_dir.glob("*.gcov")}
        with contextlib.ExitStack() as gcov_stack:
            def _cleanup_new_build_gcov() -> None:
                for gf in build_dir.glob("*.gcov"):
                    if gf.resolve() not in preexisting_gcov:
                        gf.unlink(missing_ok=True)

            gcov_stack.callback(_cleanup_new_build_gcov)
            gcov_out_dir = Path(
                gcov_stack.enter_context(tempfile.TemporaryDirectory(prefix="gcov_out_"))
            )
            gcmd = ["gcov", "-b", "-c", "-p", "-o", str(gcno_path.parent), str(placed_gcda)]
            gproc = cmd_runner(gcmd, cwd=gcov_out_dir)
            if gproc.returncode == 0:
                for gcov_file in sorted(gcov_out_dir.glob("*.gcov")):
                    if not gcov_file.is_file():
                        continue
                    gcov_text = gcov_file.read_text(encoding="utf-8", errors="ignore")
                    source_path = extract_gcov_source_path(gcov_text)
                    if not gcov_source_matches_target(
                        source_path,
                        task.target_file,
                        kernel_dir=kernel_dir,
                        build_dir=build_dir,
                    ):
                        continue
                    cov = parse_gcov_file(
                        gcov_text,
                        task.target_file,
                        baseline_covered_lines=baseline_lines,
                        target_function_spans=target_function_spans,
                        kernel_dir=kernel_dir,
                        build_dir=build_dir,
                        require_source=True,
                    )
                    if cov.lines_total > 0:
                        return cov, True

        return CoverageResult(target_file=task.target_file), True
