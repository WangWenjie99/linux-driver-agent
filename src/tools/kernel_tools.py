"""Four core tools exposed to the Phase 1 KUnit-generation Agent.

Tools:
1. read_file(path, start_line=1, end_line=200)
2. search_code(query, path_prefix="include", max_results=20)
3. write_test_file(code)
4. run_kunit_and_parse()

Security & benchmark integrity:
- Prevents path traversal outside kernel_dir.
- Strictly blocks reading or searching upstream Linux KUnit test files (*_test.c,
  test_*.c, *-kunit.c, */tests/*.c, task.upstream_test_file) so the Agent cannot
  peek at human-written reference tests, while STILL allowing `include/kunit/*.h`
  headers so the Agent can inspect KUnit APIs.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.benchmark.evaluate_kunit import EvalResult, evaluate_candidate
from src.benchmark.mutation_eval import (
    MutantEvalFn,
    MutationProbeResult,
    probe_dev_mutants,
)
from src.benchmark.tasks import KUnitTask


BLOCKED_TEST_FILE_RE = re.compile(
    r"(^|/)("
    r".*[_-]test\.c$|"
    r"test[_-].*\.c$|"
    r".*[_-]kunit\.c$|"
    r"kunit[_-].*\.c$|"
    r".*[_-]kunit[_-]test\.c$"
    r")",
    re.IGNORECASE,
)

BLOCKED_TEST_DIR_RE = re.compile(r"(^|/)(tests?|kunit_agent_slot)/.*\.c$", re.IGNORECASE)


def is_blocked_test_path(rel_path: str, task: Optional[KUnitTask] = None) -> bool:
    """Return True if rel_path is an upstream KUnit test file that must be hidden from the Agent."""
    norm = rel_path.replace("\\", "/").lstrip("./")

    # Always allow KUnit public API headers (e.g., include/kunit/test.h, include/kunit/device.h)
    if norm.startswith("include/kunit/") and norm.endswith(".h"):
        return False

    if task and task.upstream_test_file:
        up = task.upstream_test_file.replace("\\", "/").lstrip("./")
        if norm == up:
            return True

    if norm.startswith("lib/kunit/") and norm.endswith(".c"):
        return True

    if BLOCKED_TEST_FILE_RE.search(norm):
        return True

    if BLOCKED_TEST_DIR_RE.search(norm):
        return True

    return False


def eval_rank_key(res: EvalResult) -> Tuple[int, int, int, float, int]:
    """Ranking tuple for selecting the best candidate across Agent turns."""
    effective_cov = (
        float(res.target_line_coverage_pct)
        if res.target_lines_total > 0
        else float(res.line_coverage_pct)
    )
    return (
        1 if (res.kunit_passed and not res.sanitizer_error) else 0,
        1 if (res.compiled and not res.kernel_panic and not res.sanitizer_error) else 0,
        1 if res.compiled else 0,
        effective_cov,
        int(res.tests_passed),
    )


AGENT_TEST_LINE_RE = re.compile(r"(?:agent_test|agent_kunit_inline)\.c:(\d+)")


def _extract_failing_code_snippets(
    candidate_code: Optional[str],
    diagnostic_lines: List[str],
    max_locations: int = 6,
    radius: int = 3,
) -> List[str]:
    """Attach ±radius numbered lines from the candidate test around failing/error lines."""
    if not candidate_code or not diagnostic_lines:
        return []
    code_lines = candidate_code.splitlines()
    total = len(code_lines)
    if total == 0:
        return []

    seen: List[int] = []
    for line in diagnostic_lines:
        for m in AGENT_TEST_LINE_RE.finditer(line):
            ln = int(m.group(1))
            if 1 <= ln <= total and ln not in seen:
                seen.append(ln)
                if len(seen) >= max_locations:
                    break
        if len(seen) >= max_locations:
            break

    snippets: List[str] = []
    for ln in seen:
        lo = max(1, ln - radius)
        hi = min(total, ln + radius)
        body = []
        for i in range(lo, hi + 1):
            marker = ">>" if i == ln else "  "
            body.append(f"{marker}{i:4d}: {code_lines[i - 1]}")
        snippets.append(f"[candidate_test around line {ln}]\n" + "\n".join(body))
    return snippets


def build_uncovered_source_preview(
    kernel_dir: Optional[Path],
    target_file: str,
    uncovered_lines: List[int],
    max_preview_lines: int = 40,
) -> List[str]:
    """Render concise numbered source chunks for uncovered lines to guide coverage expansion."""
    if not kernel_dir or not uncovered_lines:
        return []
    full = Path(kernel_dir) / target_file
    if not full.exists():
        return []
    src_lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(src_lines)
    if total == 0:
        return []

    # Group contiguous/nearby uncovered lines (gap <= 2) into readable chunks
    sorted_lines = sorted(ln for ln in set(uncovered_lines) if 1 <= ln <= total)
    if not sorted_lines:
        return []
    ranges: List[Tuple[int, int]] = []
    start = prev = sorted_lines[0]
    for ln in sorted_lines[1:]:
        if ln <= prev + 2:
            prev = ln
        else:
            ranges.append((start, prev))
            start = prev = ln
    ranges.append((start, prev))

    uncovered_set = set(sorted_lines)
    chunks: List[str] = []
    used_lines = 0
    for lo, hi in ranges:
        if used_lines >= max_preview_lines:
            break
        ctx_lo = max(1, lo - 1)
        ctx_hi = min(total, hi + 1)
        chunk_lines: List[str] = []
        for i in range(ctx_lo, ctx_hi + 1):
            if used_lines >= max_preview_lines:
                break
            mark = "!!" if i in uncovered_set else "  "
            chunk_lines.append(f"{mark}{i:4d}: {src_lines[i - 1]}")
            used_lines += 1
        if chunk_lines:
            chunks.append(f"[{target_file}:{lo}-{hi}]\n" + "\n".join(chunk_lines))
    return chunks


def format_eval_for_agent(
    res: EvalResult,
    candidate_code: Optional[str] = None,
    kernel_dir: Optional[Path] = None,
) -> str:
    """Format an EvalResult into a compact, actionable feedback block for the LLM."""
    payload: Dict[str, Any] = {
        "compiled": res.compiled,
        "kunit_passed": res.kunit_passed,
        "tests_run": res.tests_run,
        "tests_passed": res.tests_passed,
        "tests_failed": res.tests_failed,
        "tests_skipped": res.tests_skipped,
        "kernel_panic": res.kernel_panic,
        "sanitizer_error": res.sanitizer_error,
        "build_seconds": res.build_seconds,
        "run_seconds": res.run_seconds,
    }
    if not res.compiled:
        payload["gcc_errors"] = res.gcc_errors[:12]
        snippets = _extract_failing_code_snippets(candidate_code, res.gcc_errors)
        if snippets:
            payload["failing_test_code_snippets"] = snippets
    else:
        payload["line_coverage_pct"] = res.line_coverage_pct
        payload["lines_covered"] = f"{res.lines_covered}/{res.lines_total}"
        payload["branch_coverage_pct"] = res.branch_coverage_pct
        payload["branches_covered"] = f"{res.branches_covered}/{res.branches_total}"
        if res.target_lines_total > 0:
            payload["target_line_coverage_pct"] = res.target_line_coverage_pct
            payload["target_lines_covered"] = f"{res.target_lines_covered}/{res.target_lines_total}"
            payload["target_branch_coverage_pct"] = res.target_branch_coverage_pct
            payload["target_branches_covered"] = (
                f"{res.target_branches_covered}/{res.target_branches_total}"
            )
            if res.function_coverage:
                payload["function_coverage"] = {
                    fn: f"{info['line_coverage_pct']}% ({info['lines_covered']}/{info['lines_total']})"
                    for fn, info in res.function_coverage.items()
                }
        if res.failed_cases:
            payload["failed_cases"] = res.failed_cases[:12]
        if res.failure_diagnostics:
            payload["failure_diagnostics"] = res.failure_diagnostics[:30]
            snippets = _extract_failing_code_snippets(candidate_code, res.failure_diagnostics)
            if snippets:
                payload["failing_test_code_snippets"] = snippets
        if res.panic_lines:
            payload["panic_lines"] = res.panic_lines[:14]
        if res.sanitizer_lines:
            payload["sanitizer_lines"] = res.sanitizer_lines[:14]

        effective_cov = (
            res.target_line_coverage_pct if res.target_lines_total > 0 else res.line_coverage_pct
        )
        effective_uncovered = (
            res.target_uncovered_lines if res.target_lines_total > 0 else res.uncovered_lines
        )
        if effective_uncovered:
            payload["uncovered_lines_sample"] = effective_uncovered[:40]
            if len(effective_uncovered) > 40:
                payload["uncovered_lines_total_count"] = len(effective_uncovered)
            if res.kunit_passed and effective_cov < 85.0:
                preview = build_uncovered_source_preview(
                    kernel_dir=kernel_dir,
                    target_file=res.target_file,
                    uncovered_lines=effective_uncovered,
                )
                if preview:
                    payload["uncovered_source_preview"] = preview
    if res.notes:
        payload["notes"] = res.notes
    return json.dumps(payload, indent=2, ensure_ascii=False)


EvaluatorFn = Callable[[KUnitTask, str], EvalResult]


class KernelToolBox:
    """Stateful toolbox bound to one benchmark task and kernel workspace."""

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
    ) -> None:
        self.task = task
        self.kernel_dir = Path(kernel_dir).resolve()
        self.build_dir = Path(build_dir).resolve()
        self.candidate_test_path = Path(candidate_test_path).resolve()
        self.candidate_test_path.parent.mkdir(parents=True, exist_ok=True)
        self.jobs = jobs
        self.timeout_sec = timeout_sec
        self._evaluator_fn = evaluator_fn
        self.enable_mutation_probe = enable_mutation_probe
        self._mutant_evaluator_fn = mutant_evaluator_fn
        self.coverage_target_pct = coverage_target_pct

        self.latest_code: Optional[str] = None
        self.latest_eval: Optional[EvalResult] = None
        self.best_code: Optional[str] = None
        self.best_eval: Optional[EvalResult] = None
        self.eval_count: int = 0
        self.mutation_probe_count: int = 0
        self.latest_mutation_probe: Optional[MutationProbeResult] = None
        self.last_probed_code: Optional[str] = None

    def _safe_kernel_path(self, rel_path: str) -> Tuple[Optional[Path], Optional[str]]:
        clean = rel_path.strip().lstrip("/")
        target = (self.kernel_dir / clean).resolve()
        try:
            rel_norm = str(target.relative_to(self.kernel_dir)).replace("\\", "/")
        except ValueError:
            return None, f"ERROR: path '{rel_path}' escapes kernel source directory."
        if is_blocked_test_path(rel_norm, self.task):
            return None, (
                f"ERROR: access to '{rel_norm}' is blocked to prevent data leakage "
                "(existing upstream KUnit tests cannot be read)."
            )
        return target, None

    def read_file(self, path: str, start_line: int = 1, end_line: int = 350) -> str:
        """Read numbered lines from a Linux kernel source/header file or the Agent's own candidate test."""
        clean_req = (path or "").strip().replace("\\", "/").lstrip("./").lstrip("/")
        # Allow the Agent to inspect its OWN generated candidate test file reported in GCC/KTAP logs!
        inline_rel = str(Path(self.task.target_file).parent / "agent_kunit_inline.c").replace("\\", "/")
        if clean_req in (
            "drivers/kunit_agent_slot/agent_test.c",
            "agent_test.c",
            "agent_kunit_inline.c",
            inline_rel,
            self.candidate_test_path.name,
        ):
            if not self.latest_code:
                return "ERROR: you have not written a candidate test file yet."
            lines = self.latest_code.splitlines()
            display_name = f"{clean_req} (your candidate test)"
        else:
            target, err = self._safe_kernel_path(path)
            if err:
                return err
            assert target is not None
            if not target.exists() or not target.is_file():
                return f"ERROR: file not found: {path}"
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            display_name = path

        try:
            start = max(1, int(start_line))
            end = max(start, int(end_line))
        except (TypeError, ValueError):
            start, end = 1, 350

        # Cap single read to 450 lines (generous enough for complex headers/drivers while focused)
        if end - start + 1 > 450:
            end = start + 449

        total = len(lines)
        if start > total:
            return f"File '{display_name}' has only {total} lines (requested start_line={start})."

        slice_end = min(end, total)
        numbered = [f"{ln:4d}: {lines[ln - 1]}" for ln in range(start, slice_end + 1)]
        header = f"=== {display_name} (lines {start}-{slice_end} of {total}) ==="
        return header + "\n" + "\n".join(numbered)

    def search_code(
        self, query: str, path_prefix: str = "include", max_results: int = 20
    ) -> str:
        """Search fixed-string matches in .h/.c files under kernel_dir/path_prefix."""
        q = (query or "").strip()
        if not q:
            return "ERROR: query must be a non-empty string."

        prefix_clean = (path_prefix or "include").strip().lstrip("/")
        search_root = (self.kernel_dir / prefix_clean).resolve()
        try:
            search_root.relative_to(self.kernel_dir)
        except ValueError:
            return f"ERROR: path_prefix '{path_prefix}' escapes kernel source directory."
        if not search_root.exists():
            return f"ERROR: search path not found: {path_prefix}"

        limit = max(1, min(int(max_results or 20), 40))

        # Prefer fast fixed-string grep with -H (ALWAYS print filename, even on single files!);
        # fall back to pure Python if grep is unavailable.
        matches: List[str] = []
        try:
            if search_root.is_file():
                grep_cmd = ["grep", "-nIFH", "--", q, str(search_root)]
            else:
                grep_cmd = [
                    "grep",
                    "-rnIFH",
                    "--include=*.h",
                    "--include=*.c",
                    "--",
                    q,
                    str(search_root),
                ]
            grep_env = os.environ.copy()
            grep_env["LC_ALL"] = "C"
            proc = subprocess.run(
                grep_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=grep_env,
                timeout=20,
                check=False,
            )
            raw_lines = proc.stdout.splitlines()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            raw_lines = self._python_search_fallback(search_root, q, limit * 3)

        for raw in raw_lines:
            # Format: /abs/path/to/file.h:123:line content
            parts = raw.split(":", 2)
            if len(parts) < 3:
                continue
            abs_file = Path(parts[0])
            try:
                rel_file = str(abs_file.relative_to(self.kernel_dir)).replace("\\", "/")
            except ValueError:
                continue
            if is_blocked_test_path(rel_file, self.task):
                continue
            snippet = parts[2].strip()
            if len(snippet) > 160:
                snippet = snippet[:157] + "..."
            matches.append(f"{rel_file}:{parts[1]}: {snippet}")
            if len(matches) >= limit:
                break

        if not matches:
            return f"No matches found for '{q}' under '{prefix_clean}'."
        return f"=== search_code('{q}' in '{prefix_clean}', showing {len(matches)}) ===\n" + "\n".join(
            matches
        )

    def _python_search_fallback(
        self, search_root: Path, query: str, cap: int
    ) -> List[str]:
        out: List[str] = []
        files = [search_root] if search_root.is_file() else sorted(search_root.rglob("*"))
        for p in files:
            if not p.is_file() or p.suffix not in (".h", ".c"):
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    out.append(f"{p}:{idx}:{line}")
                    if len(out) >= cap:
                        return out
        return out

    def write_test_file(self, code: str) -> str:
        """Save candidate C KUnit test code and return lightweight static sanity feedback."""
        cleaned = (code or "").strip()
        if not cleaned:
            return "ERROR: test code is empty."

        self.latest_code = cleaned + "\n"
        self.candidate_test_path.write_text(self.latest_code, encoding="utf-8")

        warnings: List[str] = []
        if "<kunit/test.h>" not in cleaned:
            warnings.append("Missing `#include <kunit/test.h>`.")
        if "kunit_test_suite" not in cleaned:
            warnings.append("Missing `kunit_test_suite(...)` registration macro.")
        if self.task.integration_mode != "in_file_include":
            for ns in self.task.module_import_ns:
                if f"MODULE_IMPORT_NS({ns})" not in cleaned:
                    warnings.append(
                        f"Target requires `MODULE_IMPORT_NS({ns});` to link exported symbols."
                    )

        line_count = len(self.latest_code.splitlines())
        msg = f"Saved candidate test ({line_count} lines) to {self.candidate_test_path.name}."
        if warnings:
            msg += " Warnings: " + " ".join(warnings)
        else:
            msg += " Call run_kunit_and_parse next to compile, run in QEMU, and check coverage."
        return msg

    def run_kunit_and_parse(self) -> str:
        """Compile and run the latest written candidate test via Step 1's evaluator."""
        if not self.latest_code:
            return "ERROR: no test file has been written yet. Call write_test_file first."

        self.eval_count += 1
        if self._evaluator_fn is not None:
            res = self._evaluator_fn(self.task, self.latest_code)
        else:
            res = evaluate_candidate(
                task=self.task,
                test_code=self.latest_code,
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                jobs=self.jobs,
                timeout_sec=self.timeout_sec,
            )

        self.latest_eval = res
        # Use `>=` on passing candidates so Stage 2 assertion-hardening edits (same coverage & pass
        # count, stronger assertions) always replace older weaker passing suites without allowing regressions.
        if (
            self.best_eval is None
            or eval_rank_key(res) > eval_rank_key(self.best_eval)
            or (res.kunit_passed and eval_rank_key(res) >= eval_rank_key(self.best_eval))
        ):
            self.best_eval = res
            self.best_code = self.latest_code

        return format_eval_for_agent(
            res,
            candidate_code=self.latest_code,
            kernel_dir=self.kernel_dir,
        )

    def run_dev_mutation_probe(self, max_mutants: int = 3) -> Optional[MutationProbeResult]:
        """Run isolated `dev`-partition mutation probing on the best passing candidate test."""
        if (
            self.best_eval is None
            or not self.best_eval.kunit_passed
            or self.best_eval.sanitizer_error
            or not self.best_code
        ):
            return None

        self.mutation_probe_count += 1
        covered = self.best_eval.covered_lines or None
        probe_res = probe_dev_mutants(
            task=self.task,
            test_code=self.best_code,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            covered_lines=covered,
            max_mutants=max(1, min(int(max_mutants or 3), 5)),
            jobs=self.jobs,
            timeout_sec=min(self.timeout_sec, 60),
            evaluator_fn=self._mutant_evaluator_fn,
        )
        self.latest_mutation_probe = probe_res
        self.last_probed_code = self.best_code
        return probe_res

    def probe_mutants(self, max_mutants: int = 3) -> str:
        """Tool wrapper: probe surviving dev-partition mutants and format actionable feedback."""
        if not self.enable_mutation_probe:
            return "ERROR: `probe_mutants` is disabled in this run (enable with --mutation-guided)."
        if (
            self.best_eval is None
            or not self.best_eval.kunit_passed
            or self.best_eval.sanitizer_error
            or not self.best_code
        ):
            return (
                "ERROR: You must first produce a compiling, 100%-passing, sanitizer-clean KUnit suite "
                "via `write_and_run_test` before calling `probe_mutants`."
            )
        # Stage 1 -> Stage 2 discipline: avoid wasting turns probing mutants when coverage is still low!
        effective_cov = (
            self.best_eval.target_line_coverage_pct
            if self.best_eval.target_lines_total > 0
            else self.best_eval.line_coverage_pct
        )
        effective_uncov = (
            self.best_eval.target_uncovered_lines
            if self.best_eval.target_lines_total > 0
            else self.best_eval.uncovered_lines
        )
        if self.coverage_target_pct > 0 and effective_cov < self.coverage_target_pct and effective_uncov:
            preview = build_uncovered_source_preview(
                kernel_dir=self.kernel_dir,
                target_file=self.task.target_file,
                uncovered_lines=effective_uncov,
            )
            preview_txt = ("\n\nUncovered source preview:\n" + "\n\n".join(preview)) if preview else ""
            return (
                f"STAGE 1 FIRST: Your coverage is only {effective_cov}% (below {self.coverage_target_pct}%). "
                "Expand test cases to cover the remaining target branches via `write_and_run_test` BEFORE "
                f"running Stage 2 `probe_mutants`.{preview_txt}"
            )
        probe_res = self.run_dev_mutation_probe(max_mutants=max_mutants)
        assert probe_res is not None
        return json.dumps(probe_res.to_dict(), indent=2, ensure_ascii=False)

    def write_and_run_test(self, code: str) -> str:
        """Single-turn combined action: save candidate C test, compile, run QEMU KUnit, and return feedback."""
        save_msg = self.write_test_file(code)
        if save_msg.startswith("ERROR:"):
            return save_msg
        eval_msg = self.run_kunit_and_parse()
        return f"{save_msg}\n{eval_msg}"

    def dispatch(self, action: str, args: Dict[str, Any]) -> str:
        """Execute a named tool call from the Agent loop."""
        if action == "read_file":
            return self.read_file(
                path=str(args.get("path", "")),
                start_line=args.get("start_line", 1),
                end_line=args.get("end_line", 350),
            )
        if action == "search_code":
            return self.search_code(
                query=str(args.get("query", "")),
                path_prefix=str(args.get("path_prefix", "include")),
                max_results=args.get("max_results", 20),
            )
        if action == "write_and_run_test":
            return self.write_and_run_test(code=str(args.get("code", "")))
        if action == "write_test_file":
            return self.write_test_file(code=str(args.get("code", "")))
        if action == "run_kunit_and_parse":
            return self.run_kunit_and_parse()
        if action == "probe_mutants":
            return self.probe_mutants(max_mutants=args.get("max_mutants", 3))
        valid = "read_file, search_code, write_and_run_test, write_test_file, run_kunit_and_parse, finish"
        if self.enable_mutation_probe:
            valid = "read_file, search_code, write_and_run_test, probe_mutants, write_test_file, run_kunit_and_parse, finish"
        return f"ERROR: unknown action '{action}'. Valid actions: {valid}."
