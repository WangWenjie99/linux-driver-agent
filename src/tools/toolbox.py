"""Pure workspace tools and injected executor dispatch for the KUnit Agent (S5A).

Tools:
1. read_file(path, start_line=1, end_line=350)
2. search_code(query, path_prefix="include", max_results=20)
3. write_test_file(code)
4. run_kunit_and_parse()
5. write_and_run_test(code)
6. probe_mutants(max_mutants=...)

Design invariants:
- ZERO imports from `src.benchmark`, `src.kernel`, `src.agent.loop`, `src.agent.runner`,
  or `src.agent.llm_client`.
- Evaluation and dev-partition mutation probing are injected via narrow callables
  (`EvaluatorFn`, `MutationProbeFn`) from `src.core`.
- Prevents path traversal outside `kernel_dir` and strictly blocks reading/searching
  upstream Linux KUnit reference tests while allowing `include/kunit/*.h`.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.agent.policy import (
    TOOL_MAX_MUTANTS_HARD_CAP,
    UNSET,
    MutationProbeBudgetConfig,
    MutationProbeController,
    MutationProbeDecision,
    candidate_rank_key,
    should_replace_best_candidate,
)
from src.agent.state import (
    AgentState,
    ProbeBudgetState,
    ToolExecutionResult,
    reduce_tool_result,
)
from src.core import (
    EvalResult,
    EvaluatorFn,
    KUnitTask,
    MutationProbeFn,
    MutationProbeResult,
)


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
    return candidate_rank_key(res)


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


class WorkspaceToolBox:
    """Pure workspace tool executor backed by injected narrow evaluator & prober callables.

    All mutable candidate, evaluation, and mutation-probe budget state lives in `self.state`
    (single writable source of truth); legacy attributes (`latest_code`, `best_eval`, etc.)
    delegate directly to `self.state` for backward compatibility.
    """

    def __init__(
        self,
        task: KUnitTask,
        kernel_dir: Path,
        candidate_test_path: Path,
        *,
        evaluator_fn: Optional[EvaluatorFn] = None,
        enable_mutation_probe: bool = False,
        mutation_probe_fn: Optional[MutationProbeFn] = None,
        coverage_target_pct: float = 75.0,
        max_mutation_probes: int = 2,
        mutation_probe_mutants: int = 3,
        mutation_probe_hard_cap: int = TOOL_MAX_MUTANTS_HARD_CAP,
        state: Optional[AgentState] = None,
        build_dir: Optional[Path] = None,
    ) -> None:
        self.task = task
        self.kernel_dir = Path(kernel_dir).resolve()
        self.build_dir = Path(build_dir).resolve() if build_dir is not None else None
        self.candidate_test_path = Path(candidate_test_path).resolve()
        self.candidate_test_path.parent.mkdir(parents=True, exist_ok=True)
        self._evaluator_fn = evaluator_fn
        self._mutation_probe_fn = mutation_probe_fn

        if state is not None:
            self.state = state
            budget_cfg = state.probe_state.config
        else:
            budget_cfg = MutationProbeBudgetConfig(
                enabled=bool(enable_mutation_probe),
                max_probes=max_mutation_probes,
                max_mutants_per_probe=mutation_probe_mutants,
                tool_hard_cap=mutation_probe_hard_cap,
                coverage_target_pct=coverage_target_pct,
            )
            self.state = AgentState(probe_state=ProbeBudgetState(config=budget_cfg))

        self.probe_controller = MutationProbeController(
            budget_cfg,
            state=self.state.probe_state,
        )

    @property
    def latest_code(self) -> Optional[str]:
        return self.state.latest_code

    @latest_code.setter
    def latest_code(self, value: Optional[str]) -> None:
        self.state.latest_code = value

    @property
    def latest_eval(self) -> Optional[EvalResult]:
        return self.state.latest_eval

    @latest_eval.setter
    def latest_eval(self, value: Optional[EvalResult]) -> None:
        self.state.latest_eval = value

    @property
    def best_code(self) -> Optional[str]:
        return self.state.best_code

    @best_code.setter
    def best_code(self, value: Optional[str]) -> None:
        self.state.best_code = value

    @property
    def best_eval(self) -> Optional[EvalResult]:
        return self.state.best_eval

    @best_eval.setter
    def best_eval(self, value: Optional[EvalResult]) -> None:
        self.state.best_eval = value

    @property
    def eval_count(self) -> int:
        return self.state.eval_count

    @eval_count.setter
    def eval_count(self, value: int) -> None:
        self.state.eval_count = value

    @property
    def last_probed_code(self) -> Optional[str]:
        return self.state.last_probed_code

    @last_probed_code.setter
    def last_probed_code(self, value: Optional[str]) -> None:
        self.state.last_probed_code = value

    @property
    def enable_mutation_probe(self) -> bool:
        return self.probe_controller.config.enabled

    @enable_mutation_probe.setter
    def enable_mutation_probe(self, value: bool) -> None:
        self.probe_controller.config = dataclasses.replace(
            self.probe_controller.config, enabled=bool(value)
        )

    @property
    def coverage_target_pct(self) -> float:
        return self.probe_controller.config.coverage_target_pct

    @coverage_target_pct.setter
    def coverage_target_pct(self, value: float) -> None:
        self.probe_controller.config = dataclasses.replace(
            self.probe_controller.config, coverage_target_pct=float(value)
        )

    @property
    def max_mutation_probes(self) -> int:
        return self.probe_controller.config.max_probes

    @max_mutation_probes.setter
    def max_mutation_probes(self, value: int) -> None:
        self.probe_controller.config = dataclasses.replace(
            self.probe_controller.config, max_probes=value
        )

    @property
    def mutation_probe_mutants(self) -> int:
        return self.probe_controller.config.max_mutants_per_probe

    @mutation_probe_mutants.setter
    def mutation_probe_mutants(self, value: int) -> None:
        self.probe_controller.config = dataclasses.replace(
            self.probe_controller.config, max_mutants_per_probe=value
        )

    @property
    def mutation_probe_count(self) -> int:
        return self.probe_controller.probes_used

    @property
    def latest_mutation_probe(self) -> Optional[MutationProbeResult]:
        return self.probe_controller.latest_probe_result

    @property
    def last_probed_code_sha256(self) -> Optional[str]:
        return self.probe_controller.latest_probed_code_sha256

    def build_uncovered_preview(self, uncovered_lines: List[int]) -> List[str]:
        """Render numbered target-file snippets for uncovered lines using this workspace's kernel_dir."""
        return build_uncovered_source_preview(
            kernel_dir=self.kernel_dir,
            target_file=self.task.target_file,
            uncovered_lines=uncovered_lines,
        )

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

    def perform_read_file(
        self, path: str, start_line: int = 1, end_line: int = 350
    ) -> ToolExecutionResult:
        """Read numbered lines from a kernel file or the Agent's candidate test (structured result)."""
        clean_req = (path or "").strip().replace("\\", "/").lstrip("./").lstrip("/")
        inline_rel = str(Path(self.task.target_file).parent / "agent_kunit_inline.c").replace("\\", "/")
        if clean_req in (
            "drivers/kunit_agent_slot/agent_test.c",
            "agent_test.c",
            "agent_kunit_inline.c",
            inline_rel,
            self.candidate_test_path.name,
        ):
            if not self.latest_code:
                return ToolExecutionResult(
                    action="read_file",
                    ok=False,
                    observation="ERROR: you have not written a candidate test file yet.",
                    error_code="no_candidate_written",
                )
            lines = self.latest_code.splitlines()
            display_name = f"{clean_req} (your candidate test)"
        else:
            target, err = self._safe_kernel_path(path)
            if err:
                return ToolExecutionResult(
                    action="read_file",
                    ok=False,
                    observation=err,
                    error_code="path_blocked_or_invalid",
                )
            assert target is not None
            if not target.exists() or not target.is_file():
                return ToolExecutionResult(
                    action="read_file",
                    ok=False,
                    observation=f"ERROR: file not found: {path}",
                    error_code="file_not_found",
                )
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            display_name = path

        try:
            start = max(1, int(start_line))
            end = max(start, int(end_line))
        except (TypeError, ValueError):
            start, end = 1, 350

        if end - start + 1 > 450:
            end = start + 449

        total = len(lines)
        if start > total:
            return ToolExecutionResult(
                action="read_file",
                ok=True,
                observation=f"File '{display_name}' has only {total} lines (requested start_line={start}).",
            )

        slice_end = min(end, total)
        numbered = [f"{ln:4d}: {lines[ln - 1]}" for ln in range(start, slice_end + 1)]
        header = f"=== {display_name} (lines {start}-{slice_end} of {total}) ==="
        return ToolExecutionResult(
            action="read_file",
            ok=True,
            observation=header + "\n" + "\n".join(numbered),
        )

    def read_file(self, path: str, start_line: int = 1, end_line: int = 350) -> str:
        """Read numbered lines from a Linux kernel source/header file or the Agent's own candidate test."""
        return self.perform_read_file(path, start_line=start_line, end_line=end_line).observation

    def perform_search_code(
        self, query: str, path_prefix: str = "include", max_results: int = 20
    ) -> ToolExecutionResult:
        """Search fixed-string matches in .h/.c files under kernel_dir/path_prefix (structured result)."""
        q = (query or "").strip()
        if not q:
            return ToolExecutionResult(
                action="search_code",
                ok=False,
                observation="ERROR: query must be a non-empty string.",
                error_code="empty_query",
            )

        prefix_clean = (path_prefix or "include").strip().lstrip("/")
        search_root = (self.kernel_dir / prefix_clean).resolve()
        try:
            search_root.relative_to(self.kernel_dir)
        except ValueError:
            return ToolExecutionResult(
                action="search_code",
                ok=False,
                observation=f"ERROR: path_prefix '{path_prefix}' escapes kernel source directory.",
                error_code="path_escapes_kernel",
            )
        if not search_root.exists():
            return ToolExecutionResult(
                action="search_code",
                ok=False,
                observation=f"ERROR: search path not found: {path_prefix}",
                error_code="search_path_not_found",
            )

        limit = max(1, min(int(max_results or 20), 40))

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
            return ToolExecutionResult(
                action="search_code",
                ok=True,
                observation=f"No matches found for '{q}' under '{prefix_clean}'.",
            )
        return ToolExecutionResult(
            action="search_code",
            ok=True,
            observation=(
                f"=== search_code('{q}' in '{prefix_clean}', showing {len(matches)}) ===\n"
                + "\n".join(matches)
            ),
        )

    def search_code(
        self, query: str, path_prefix: str = "include", max_results: int = 20
    ) -> str:
        """Search fixed-string matches in .h/.c files under kernel_dir/path_prefix."""
        return self.perform_search_code(
            query=query, path_prefix=path_prefix, max_results=max_results
        ).observation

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

    def perform_write_test_file(self, code: str) -> ToolExecutionResult:
        """Write candidate C test code to disk without mutating AgentState (structured result)."""
        cleaned = (code or "").strip()
        if not cleaned:
            return ToolExecutionResult(
                action="write_test_file",
                ok=False,
                observation="ERROR: test code is empty.",
                wrote_candidate=False,
                error_code="empty_code",
            )

        formatted_code = cleaned + "\n"
        self.candidate_test_path.write_text(formatted_code, encoding="utf-8")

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

        line_count = len(formatted_code.splitlines())
        msg = f"Saved candidate test ({line_count} lines) to {self.candidate_test_path.name}."
        if warnings:
            msg += " Warnings: " + " ".join(warnings)
        else:
            msg += " Call run_kunit_and_parse next to compile, run in QEMU, and check coverage."
        return ToolExecutionResult(
            action="write_test_file",
            ok=True,
            observation=msg,
            wrote_candidate=True,
            candidate_code=formatted_code,
        )

    def write_test_file(self, code: str) -> str:
        """Save candidate C KUnit test code and return lightweight static sanity feedback."""
        res = self.perform_write_test_file(code)
        reduce_tool_result(self.state, res, should_replace_best=should_replace_best_candidate)
        return res.observation

    def perform_run_kunit_and_parse(
        self, candidate_code: Optional[str] = None
    ) -> ToolExecutionResult:
        """Compile and run candidate test via injected evaluator without mutating AgentState."""
        code_to_eval = self.latest_code if candidate_code is None else candidate_code
        if not code_to_eval:
            return ToolExecutionResult(
                action="run_kunit_and_parse",
                ok=False,
                observation="ERROR: no test file has been written yet. Call write_test_file first.",
                ran_evaluation=False,
                error_code="no_test_written",
            )
        if self._evaluator_fn is None:
            raise RuntimeError(
                "WorkspaceToolBox requires an injected evaluator_fn (bind one in the outer "
                "benchmark/CLI layer or use KernelToolBox compatibility adapter)."
            )

        res = self._evaluator_fn(self.task, code_to_eval)
        obs = format_eval_for_agent(
            res,
            candidate_code=code_to_eval,
            kernel_dir=self.kernel_dir,
        )
        return ToolExecutionResult(
            action="run_kunit_and_parse",
            ok=True,
            observation=obs,
            ran_evaluation=True,
            eval_result=res,
            candidate_code=code_to_eval,
        )

    def run_kunit_and_parse(self) -> str:
        """Compile and run the latest written candidate test via the injected evaluator."""
        res = self.perform_run_kunit_and_parse(self.latest_code)
        reduce_tool_result(self.state, res, should_replace_best=should_replace_best_candidate)
        return res.observation

    def get_bound_dev_mutation_score(
        self,
        code: Optional[str] = None,
    ) -> Tuple[Optional[float], Optional[str]]:
        """Return (score_pct, code_sha256) strictly bound to `code` (defaults to best_code)."""
        target = self.best_code if code is None else code
        return self.probe_controller.get_bound_score(target)

    def execute_dev_mutation_probe(
        self,
        *,
        trigger: str = "auto_finish",
        requested_max_mutants: Any = UNSET,
        remaining_turns: Optional[int] = None,
    ) -> Tuple[MutationProbeDecision, Optional[MutationProbeResult]]:
        """Single unified gated entry point for both explicit `probe_mutants` and auto probing."""
        decision = self.probe_controller.evaluate_request(
            trigger=trigger,
            best_eval=self.best_eval,
            best_code=self.best_code,
            requested_max_mutants=requested_max_mutants,
            remaining_turns=remaining_turns,
        )
        if not decision.allowed:
            self.probe_controller.record_rejection(decision)
            return decision, None

        if self._mutation_probe_fn is None:
            raise RuntimeError(
                "WorkspaceToolBox requires an injected mutation_probe_fn when mutation probing "
                "is enabled (bind one in the outer benchmark/CLI layer or use KernelToolBox)."
            )

        assert self.best_eval is not None and self.best_code is not None
        probed_code = self.best_code
        probed_eval = self.best_eval
        covered = probed_eval.covered_lines or None

        # Consume 1 probe slot only once execution actually starts (exceptions cannot retry free).
        self.probe_controller.begin_probe(decision)
        try:
            probe_res = self._mutation_probe_fn(
                self.task,
                probed_code,
                covered_lines=covered,
                max_mutants=decision.effective_max_mutants,
                control_eval=probed_eval,
            )
        except BaseException as exc:
            self.probe_controller.record_probe_error(decision, exc)
            raise

        self.probe_controller.record_probe_success(decision, probe_res)
        self.last_probed_code = probed_code
        return decision, probe_res

    def run_dev_mutation_probe(
        self,
        max_mutants: Any = UNSET,
        *,
        trigger: str = "auto_finish",
        remaining_turns: Optional[int] = None,
    ) -> Optional[MutationProbeResult]:
        """Run isolated `dev`-partition mutation probing via the unified budget controller."""
        _, probe_res = self.execute_dev_mutation_probe(
            trigger=trigger,
            requested_max_mutants=max_mutants,
            remaining_turns=remaining_turns,
        )
        return probe_res

    def perform_probe_mutants(self, max_mutants: Any = UNSET) -> ToolExecutionResult:
        """Probe surviving dev-partition mutants via the unified budget policy (structured result)."""
        decision, probe_res = self.execute_dev_mutation_probe(
            trigger="explicit_tool",
            requested_max_mutants=max_mutants,
        )
        if not decision.allowed:
            if decision.reason_code == "low_coverage":
                preview = self.build_uncovered_preview(list(decision.uncovered_lines))
                preview_txt = (
                    "\n\nUncovered source preview:\n" + "\n\n".join(preview)
                    if preview
                    else ""
                )
                obs = f"STAGE 1 FIRST: {decision.reason}{preview_txt}"
            else:
                obs = f"ERROR: [{decision.reason_code}] {decision.reason}"
            return ToolExecutionResult(
                action="probe_mutants",
                ok=False,
                observation=obs,
                ran_mutation_probe=False,
                probe_decision=decision,
                probe_result=None,
                error_code=decision.reason_code,
            )

        assert probe_res is not None
        payload = probe_res.to_dict()
        payload["probe_budget"] = {
            "trigger": decision.trigger,
            "probes_used": self.probe_controller.probes_used,
            "max_probes": self.probe_controller.config.max_probes,
            "requested_max_mutants": decision.requested_max_mutants,
            "effective_max_mutants": decision.effective_max_mutants,
            "candidate_code_sha256": decision.candidate_code_sha256,
        }
        return ToolExecutionResult(
            action="probe_mutants",
            ok=True,
            observation=json.dumps(payload, indent=2, ensure_ascii=False),
            ran_mutation_probe=True,
            probe_decision=decision,
            probe_result=probe_res,
        )

    def probe_mutants(self, max_mutants: Any = UNSET) -> str:
        """Tool wrapper: probe surviving dev-partition mutants through the unified budget policy."""
        return self.perform_probe_mutants(max_mutants=max_mutants).observation

    def perform_write_and_run_test(self, code: str) -> ToolExecutionResult:
        """Single-turn write + evaluate without mutating candidate/eval state (structured result)."""
        write_res = self.perform_write_test_file(code)
        if not write_res.ok:
            return ToolExecutionResult(
                action="write_and_run_test",
                ok=False,
                observation=write_res.observation,
                wrote_candidate=False,
                ran_evaluation=False,
                error_code=write_res.error_code,
            )
        eval_res = self.perform_run_kunit_and_parse(write_res.candidate_code)
        return ToolExecutionResult(
            action="write_and_run_test",
            ok=eval_res.ok,
            observation=f"{write_res.observation}\n{eval_res.observation}",
            wrote_candidate=True,
            ran_evaluation=eval_res.ran_evaluation,
            eval_result=eval_res.eval_result,
            candidate_code=write_res.candidate_code,
            error_code=eval_res.error_code,
        )

    def write_and_run_test(self, code: str) -> str:
        """Single-turn combined action: save candidate C test, compile, run QEMU KUnit, and return feedback."""
        res = self.perform_write_and_run_test(code)
        reduce_tool_result(self.state, res, should_replace_best=should_replace_best_candidate)
        return res.observation

    def perform_action(self, action: str, args: Dict[str, Any]) -> ToolExecutionResult:
        """Execute a named workspace tool action and return a structured ToolExecutionResult."""
        if action == "read_file":
            return self.perform_read_file(
                path=str(args.get("path", "")),
                start_line=args.get("start_line", 1),
                end_line=args.get("end_line", 350),
            )
        if action == "search_code":
            return self.perform_search_code(
                query=str(args.get("query", "")),
                path_prefix=str(args.get("path_prefix", "include")),
                max_results=args.get("max_results", 20),
            )
        if action == "write_and_run_test":
            return self.perform_write_and_run_test(code=str(args.get("code", "")))
        if action == "write_test_file":
            return self.perform_write_test_file(code=str(args.get("code", "")))
        if action == "run_kunit_and_parse":
            return self.perform_run_kunit_and_parse(self.latest_code)
        if action == "probe_mutants":
            req = args["max_mutants"] if "max_mutants" in args else UNSET
            return self.perform_probe_mutants(max_mutants=req)
        valid = "read_file, search_code, write_and_run_test, write_test_file, run_kunit_and_parse, finish"
        if self.enable_mutation_probe:
            valid = "read_file, search_code, write_and_run_test, probe_mutants, write_test_file, run_kunit_and_parse, finish"
        return ToolExecutionResult(
            action=action,
            ok=False,
            observation=f"ERROR: unknown action '{action}'. Valid actions: {valid}.",
            error_code="unknown_action",
        )

    def execute(self, action: str, args: Dict[str, Any]) -> ToolExecutionResult:
        """Execute a named tool action, reduce its outcome into `self.state`, and return structured result."""
        res = self.perform_action(action, args)
        reduce_tool_result(self.state, res, should_replace_best=should_replace_best_candidate)
        return res

    def dispatch(self, action: str, args: Dict[str, Any]) -> str:
        """Execute a named tool call from the Agent loop (legacy string protocol adapter)."""
        return self.execute(action, args).observation
