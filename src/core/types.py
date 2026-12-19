"""Pure shared datatypes and narrow callable interfaces for Linux-Driver-Agent (S5A).

Design invariants:
- Pure Python stdlib only: ZERO imports from any upper `src.*` package, ZERO filesystem I/O,
  ZERO subprocess invocations, and ZERO optional cloud SDK imports.
- Single canonical definitions for shared cross-package dataclasses (`KUnitTask`, `EvalResult`,
  `MutationProbeResult`) and narrow evaluator callables (`EvaluatorFn`, `TargetPathEvaluatorFn`,
  `MutationProbeFn`), re-exported by legacy modules with exact object identity (`is`).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Tuple


DEFAULT_SCORING_RULES_VERSION = "2"


VALID_EXECUTION_STATUSES: Tuple[str, ...] = (
    "not_run",
    "completed",
    "timed_out",
    "nonzero_exit",
    "unknown",
)
VALID_TEST_STATUSES: Tuple[str, ...] = (
    "not_run",
    "passed",
    "assertion_failed",
    "kernel_panic",
    "sanitizer_error",
    "incomplete",
    "no_tests_run",
    "all_skipped",
    "timed_out",
    "nonzero_exit",
    "unknown",
)
VALID_OUTCOME_REASONS: Tuple[str, ...] = (
    "compile_failed",
    "timed_out",
    "nonzero_exit",
    "kernel_panic",
    "sanitizer_error",
    "assertion_failed",
    "incomplete_test_run",
    "all_skipped",
    "no_tests_run",
    "passed",
    "unknown",
)
VALID_COVERAGE_STATUSES: Tuple[str, ...] = (
    "available",
    "unavailable",
    "not_requested",
    "not_run",
    "unknown",
)


@dataclasses.dataclass
class KUnitTask:
    task_id: str
    tier: str
    subsystem: str
    target_file: str
    target_obj: str
    source_lines: int
    headers: List[str]
    target_functions: List[str]
    integration_mode: str = "standalone"  # "standalone" | "in_file_include"
    kconfig_deps: List[str] = dataclasses.field(default_factory=list)
    module_import_ns: List[str] = dataclasses.field(default_factory=list)
    has_upstream_kunit: bool = False
    upstream_test_file: Optional[str] = None
    description: str = ""
    mock_hint: str = ""
    split: str = "test"  # "test" | "train" | "ood_test"
    regression_fix_commit: Optional[str] = None
    requires_static_access: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "KUnitTask":
        mode = data.get("integration_mode", "standalone")
        return cls(
            task_id=data["task_id"],
            tier=data["tier"],
            subsystem=data["subsystem"],
            target_file=data["target_file"],
            target_obj=data["target_obj"],
            source_lines=int(data.get("source_lines", 0)),
            headers=list(data.get("headers", [])),
            target_functions=list(data.get("target_functions", [])),
            integration_mode=mode,
            kconfig_deps=list(data.get("kconfig_deps", [])),
            module_import_ns=list(data.get("module_import_ns", [])),
            has_upstream_kunit=bool(data.get("has_upstream_kunit", False)),
            upstream_test_file=data.get("upstream_test_file"),
            description=data.get("description") or data.get("description_zh", ""),
            mock_hint=data.get("mock_hint") or data.get("mock_hint_zh", ""),
            split=data.get("split", "test"),
            regression_fix_commit=data.get("regression_fix_commit"),
            requires_static_access=bool(
                data.get("requires_static_access", mode == "in_file_include")
            ),
        )


@dataclasses.dataclass
class EvalResult:
    task_id: str
    target_file: str
    compiled: bool
    kunit_passed: bool
    tests_run: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    tests_skipped: int = 0
    kernel_panic: bool = False
    sanitizer_error: bool = False
    line_coverage_pct: float = 0.0
    lines_covered: int = 0
    lines_total: int = 0
    branch_coverage_pct: float = 0.0
    branches_covered: int = 0
    branches_total: int = 0
    target_line_coverage_pct: float = 0.0
    target_lines_covered: int = 0
    target_lines_total: int = 0
    target_branch_coverage_pct: float = 0.0
    target_branches_covered: int = 0
    target_branches_total: int = 0
    coverage_tool: str = "none"
    gcov_exported: bool = False
    build_seconds: float = 0.0
    run_seconds: float = 0.0
    gcc_errors: List[str] = dataclasses.field(default_factory=list)
    failed_cases: List[str] = dataclasses.field(default_factory=list)
    failure_diagnostics: List[str] = dataclasses.field(default_factory=list)
    panic_lines: List[str] = dataclasses.field(default_factory=list)
    sanitizer_lines: List[str] = dataclasses.field(default_factory=list)
    covered_lines: List[int] = dataclasses.field(default_factory=list)
    uncovered_lines: List[int] = dataclasses.field(default_factory=list)
    target_uncovered_lines: List[int] = dataclasses.field(default_factory=list)
    function_coverage: Dict[str, Dict[str, Any]] = dataclasses.field(default_factory=dict)
    notes: List[str] = dataclasses.field(default_factory=list)
    # S2A structured execution, test completion, and coverage statuses
    execution_status: str = "unknown"
    test_status: str = "unknown"
    outcome_reason: str = "unknown"
    coverage_status: str = "unknown"
    qemu_timed_out: bool = False
    qemu_returncode: Optional[int] = None
    tests_planned: Optional[int] = None
    suites_planned: Optional[int] = None
    suites_completed: int = 0
    ktap_completed: bool = False
    incomplete_suites: List[str] = dataclasses.field(default_factory=list)
    plan_mismatches: List[str] = dataclasses.field(default_factory=list)

    @property
    def is_verified_pass(self) -> bool:
        """True only when execution, KTAP completion, and test verdict are all verified clean."""
        return bool(
            self.compiled
            and self.kunit_passed
            and self.execution_status == "completed"
            and self.test_status == "passed"
            and self.outcome_reason == "passed"
            and self.ktap_completed
            and self.tests_run > 0
            and self.tests_passed > 0
            and self.tests_failed == 0
            and not self.plan_mismatches
            and not self.incomplete_suites
            and not self.qemu_timed_out
            and not self.kernel_panic
            and not self.sanitizer_error
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalResult":
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}

        # Normalize and guard status fields so unrecognized or failing statuses never
        # deserialize as confirmed success.
        force_not_passed = False

        if "execution_status" in filtered:
            val = filtered["execution_status"]
            if not isinstance(val, str) or val not in VALID_EXECUTION_STATUSES:
                filtered["execution_status"] = "unknown"
                force_not_passed = True
            elif val in ("not_run", "timed_out", "nonzero_exit"):
                force_not_passed = True

        if "test_status" in filtered:
            val = filtered["test_status"]
            if not isinstance(val, str) or val not in VALID_TEST_STATUSES:
                filtered["test_status"] = "unknown"
                force_not_passed = True
            elif val not in ("passed", "unknown"):
                force_not_passed = True

        if "outcome_reason" in filtered:
            val = filtered["outcome_reason"]
            if not isinstance(val, str) or val not in VALID_OUTCOME_REASONS:
                filtered["outcome_reason"] = "unknown"
                force_not_passed = True
            elif val not in ("passed", "unknown"):
                force_not_passed = True

        if "coverage_status" in filtered:
            val = filtered["coverage_status"]
            if not isinstance(val, str) or val not in VALID_COVERAGE_STATUSES:
                filtered["coverage_status"] = "unknown"

        if (
            filtered.get("qemu_timed_out") is True
            or filtered.get("kernel_panic") is True
            or filtered.get("sanitizer_error") is True
        ):
            force_not_passed = True

        if force_not_passed:
            filtered["kunit_passed"] = False

        return cls(**filtered)


@dataclasses.dataclass
class MutationProbeResult:
    """In-loop Stage 2 mutation feedback strictly using `dev` partition mutants."""

    task_id: str
    partition: str = "dev"
    mutants_tested: int = 0
    mutants_killed: int = 0
    mutants_survived: int = 0
    mutants_uncompilable: int = 0
    dev_mutation_score_pct: Optional[float] = None
    surviving_mutants: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    killed_mutants: List[str] = dataclasses.field(default_factory=list)
    elapsed_seconds: float = 0.0
    # S2B unified evidence & sample-size metadata
    mutants_generated: int = 0
    mutants_valid: int = 0
    mutants_inconclusive: int = 0
    inconclusive_mutants: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    uncompilable_mutants: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    exclusion_reasons: Dict[str, int] = dataclasses.field(default_factory=dict)
    evidence_breakdown: Dict[str, int] = dataclasses.field(default_factory=dict)
    control_passed: bool = True
    control_reason: str = "passed"
    score_status: str = "no_valid_mutants"
    score_reason: str = ""
    scoring_rules_version: str = DEFAULT_SCORING_RULES_VERSION
    outcomes: List[Dict[str, Any]] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# Narrow callable execution interfaces shared across Agent, tools, and benchmark runners:
# - Normal candidate evaluation (Baseline, Agent, Upstream Human): (task, code) -> EvalResult
EvaluatorFn = Callable[[KUnitTask, str], EvalResult]
UpstreamEvalFn = EvaluatorFn

# - Target-mutating evaluation (Mutation, Historical Bug Regression): (task, code, target_path) -> EvalResult
TargetPathEvaluatorFn = Callable[[KUnitTask, str, Path], EvalResult]
MutantEvalFn = TargetPathEvaluatorFn
RegressionEvalFn = TargetPathEvaluatorFn


class MutationProbeFn(Protocol):
    """Narrow callable interface for in-loop dev-partition mutation probing."""

    def __call__(
        self,
        task: KUnitTask,
        test_code: str,
        *,
        covered_lines: Optional[Iterable[int]] = None,
        max_mutants: int = 3,
        control_eval: Optional[EvalResult] = None,
    ) -> MutationProbeResult: ...
