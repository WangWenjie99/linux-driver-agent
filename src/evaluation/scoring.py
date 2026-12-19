"""Pure, I/O-free fault-detection evidence classification and scoring rules (S2B).

This module provides a single source of truth shared by:
- In-loop Stage 2 dev mutation probing (`probe_dev_mutants`)
- Blind / batch mutation benchmarking (`evaluate_task_mutations`, `_aggregate_mutation_summary`)
- Real historical Linux 6.12.y bug regression evaluation (`evaluate_real_bug_regression`)

Design invariants:
- Pure Python standard library only; zero filesystem, subprocess, or benchmark-entry imports.
- Control runs (unmutated driver or upstream-fixed driver) must pass cleanly before any
  fault-detection comparison is accepted.
- Only explicit failure evidence (KUnit assertion failure, kernel panic/oops/BUG, or
  KASAN/UBSAN sanitizer violation) can classify a mutant as `killed` (or a historical bug
  as `caught`).
- Execution anomalies (QEMU timeout, non-zero exit, truncated/incomplete KTAP, plan
  mismatch, 0 tests executed, or all-skipped suites) without explicit failure evidence are
  classified as `inconclusive` and excluded from the valid denominator (`valid = killed + survived`).
- When explicit failure evidence and execution anomalies occur together (e.g., a test
  assertion fails or the kernel panics and QEMU subsequently times out), BOTH are preserved.
- Zero valid samples never produce a 100.0% score: numeric scores return `None` (JSON `null`)
  and format as `"N/A"` in Markdown/text.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterable, List, Optional, Tuple


SCORING_RULES_VERSION = "2"

CANONICAL_VERDICT_STATUSES: Tuple[str, ...] = (
    "control_failed",
    "uncompilable",
    "inconclusive",
    "killed",
    "survived",
)

FAULT_EVIDENCE_TYPES: Tuple[str, ...] = (
    "sanitizer_error",
    "kernel_panic",
    "assertion_failed",
)

REGRESSION_STATUS_MAP: Dict[str, str] = {
    "control_failed": "failed_on_fixed",
    "uncompilable": "buggy_uncompilable",
    "inconclusive": "inconclusive",
    "killed": "caught",
    "survived": "missed",
}


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _has_structured_s2a_status(ev: Any) -> bool:
    exec_st = getattr(ev, "execution_status", "unknown")
    test_st = getattr(ev, "test_status", "unknown")
    reason = getattr(ev, "outcome_reason", "unknown")
    return any(v != "unknown" for v in (exec_st, test_st, reason))


def _collect_execution_anomalies(ev: Any, *, has_explicit_evidence: bool = False) -> Tuple[str, ...]:
    """Extract all execution/completion anomalies present on an EvalResult-like object."""
    anomalies: List[str] = []

    exec_st = str(getattr(ev, "execution_status", "unknown") or "unknown")
    test_st = str(getattr(ev, "test_status", "unknown") or "unknown")
    reason = str(getattr(ev, "outcome_reason", "unknown") or "unknown")
    timed_out = bool(getattr(ev, "qemu_timed_out", False))
    returncode = getattr(ev, "qemu_returncode", None)
    ktap_completed = bool(getattr(ev, "ktap_completed", False))
    tests_run = int(getattr(ev, "tests_run", 0) or 0)
    tests_passed = int(getattr(ev, "tests_passed", 0) or 0)
    tests_failed = int(getattr(ev, "tests_failed", 0) or 0)
    tests_skipped = int(getattr(ev, "tests_skipped", 0) or 0)
    tests_planned = getattr(ev, "tests_planned", None)
    suites_planned = getattr(ev, "suites_planned", None)
    suites_completed = int(getattr(ev, "suites_completed", 0) or 0)
    incomplete_suites = list(getattr(ev, "incomplete_suites", None) or [])
    plan_mismatches = list(getattr(ev, "plan_mismatches", None) or [])

    if timed_out or exec_st == "timed_out" or reason == "timed_out" or test_st == "timed_out":
        anomalies.append("timed_out")

    if (
        exec_st == "nonzero_exit"
        or reason == "nonzero_exit"
        or test_st == "nonzero_exit"
        or (_is_strict_int(returncode) and returncode != 0)
    ):
        anomalies.append("nonzero_exit")

    if exec_st == "not_run" or test_st == "not_run":
        anomalies.append("not_run")

    if plan_mismatches:
        anomalies.append("plan_mismatch")

    is_incomplete_ktap = (
        test_st == "incomplete"
        or reason == "incomplete_test_run"
        or bool(incomplete_suites)
        or (_is_strict_int(tests_planned) and tests_run < tests_planned)
        or (_is_strict_int(suites_planned) and suites_completed < suites_planned)
        or (_has_structured_s2a_status(ev) and not ktap_completed)
    )
    if is_incomplete_ktap:
        anomalies.append("incomplete_ktap")

    if (
        test_st == "all_skipped"
        or reason == "all_skipped"
        or (tests_run > 0 and tests_passed == 0 and tests_failed == 0 and tests_skipped >= tests_run)
    ):
        anomalies.append("all_skipped")

    if (
        test_st == "no_tests_run"
        or reason == "no_tests_run"
        or (tests_run <= 0 and not has_explicit_evidence)
    ):
        anomalies.append("no_tests_run")

    # Preserve order while deduplicating
    return tuple(dict.fromkeys(anomalies))


def _collect_explicit_failure_evidence(ev: Any) -> Tuple[str, ...]:
    """Extract all explicit fault-detection evidence types present on an EvalResult-like object."""
    evidence: List[str] = []

    test_st = str(getattr(ev, "test_status", "unknown") or "unknown")
    reason = str(getattr(ev, "outcome_reason", "unknown") or "unknown")
    sanitizer_error = bool(getattr(ev, "sanitizer_error", False))
    kernel_panic = bool(getattr(ev, "kernel_panic", False))
    tests_failed = int(getattr(ev, "tests_failed", 0) or 0)
    failed_cases = list(getattr(ev, "failed_cases", None) or [])

    if sanitizer_error or test_st == "sanitizer_error" or reason == "sanitizer_error":
        evidence.append("sanitizer_error")
    if kernel_panic or test_st == "kernel_panic" or reason == "kernel_panic":
        evidence.append("kernel_panic")
    if (
        tests_failed > 0
        or bool(failed_cases)
        or test_st == "assertion_failed"
        or reason == "assertion_failed"
    ):
        evidence.append("assertion_failed")

    return tuple(dict.fromkeys(evidence))


@dataclasses.dataclass(frozen=True)
class ControlAssessment:
    """Assessment of whether a control run (unmutated / fixed driver) is a valid baseline."""

    valid: bool
    reason_code: str
    reason: str
    anomalies: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "anomalies": list(self.anomalies),
        }


@dataclasses.dataclass(frozen=True)
class FaultDetectionVerdict:
    """Unified classification for a single mutant or real-bug comparison run."""

    status: str  # "control_failed" | "uncompilable" | "inconclusive" | "killed" | "survived"
    counts_as_valid: bool
    reason: str
    evidence_type: Optional[str] = None
    evidence_types: Tuple[str, ...] = ()
    anomalies: Tuple[str, ...] = ()
    exclusion_reason: Optional[str] = None
    control_passed: bool = True
    control_reason_code: str = "passed"
    scoring_rules_version: str = SCORING_RULES_VERSION

    def to_regression_status(self) -> str:
        return REGRESSION_STATUS_MAP.get(self.status, self.status)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "counts_as_valid": self.counts_as_valid,
            "reason": self.reason,
            "evidence_type": self.evidence_type,
            "evidence_types": list(self.evidence_types),
            "anomalies": list(self.anomalies),
            "exclusion_reason": self.exclusion_reason,
            "control_passed": self.control_passed,
            "control_reason_code": self.control_reason_code,
            "scoring_rules_version": self.scoring_rules_version,
        }


def assess_control_eval(control_eval: Any) -> ControlAssessment:
    """Determine whether an unmutated / fixed-driver EvalResult is a clean passing baseline."""
    if control_eval is None:
        return ControlAssessment(
            valid=False,
            reason_code="missing_control",
            reason="Control evaluation result is missing; skipping comparison.",
        )

    compiled = bool(getattr(control_eval, "compiled", False))
    if not compiled:
        gcc_errs = list(getattr(control_eval, "gcc_errors", None) or [])
        detail = gcc_errs[0][:140] if gcc_errs else "compilation failed"
        return ControlAssessment(
            valid=False,
            reason_code="compile_failed",
            reason=f"Control run failed to compile ({detail}).",
        )

    evidence = _collect_explicit_failure_evidence(control_eval)
    anomalies = _collect_execution_anomalies(
        control_eval, has_explicit_evidence=bool(evidence)
    )

    if "sanitizer_error" in evidence:
        return ControlAssessment(
            valid=False,
            reason_code="sanitizer_error",
            reason="Control run triggered a KASAN/UBSAN sanitizer violation.",
            anomalies=anomalies,
        )
    if "kernel_panic" in evidence:
        return ControlAssessment(
            valid=False,
            reason_code="kernel_panic",
            reason="Control run triggered a kernel panic/oops.",
            anomalies=anomalies,
        )
    if "timed_out" in anomalies:
        return ControlAssessment(
            valid=False,
            reason_code="timed_out",
            reason="Control run timed out in QEMU before completing cleanly.",
            anomalies=anomalies,
        )
    if "nonzero_exit" in anomalies:
        rc = getattr(control_eval, "qemu_returncode", None)
        return ControlAssessment(
            valid=False,
            reason_code="nonzero_exit",
            reason=f"Control run exited abnormally from QEMU (returncode={rc}).",
            anomalies=anomalies,
        )
    if "not_run" in anomalies:
        return ControlAssessment(
            valid=False,
            reason_code="not_run",
            reason="Control run did not execute tests.",
            anomalies=anomalies,
        )
    if "assertion_failed" in evidence:
        failed_cases = list(getattr(control_eval, "failed_cases", None) or [])
        suffix = f": {', '.join(failed_cases[:3])}" if failed_cases else ""
        return ControlAssessment(
            valid=False,
            reason_code="assertion_failed",
            reason=f"Control run failed KUnit assertions{suffix}.",
            anomalies=anomalies,
        )
    if "all_skipped" in anomalies:
        return ControlAssessment(
            valid=False,
            reason_code="all_skipped",
            reason="Control run skipped all KUnit test cases (0 passed).",
            anomalies=anomalies,
        )
    if "plan_mismatch" in anomalies or "incomplete_ktap" in anomalies:
        return ControlAssessment(
            valid=False,
            reason_code="incomplete_test_run",
            reason="Control run produced incomplete KTAP output or a plan mismatch.",
            anomalies=anomalies,
        )

    tests_run = int(getattr(control_eval, "tests_run", 0) or 0)
    tests_passed = int(getattr(control_eval, "tests_passed", 0) or 0)
    if tests_run <= 0 or tests_passed <= 0 or "no_tests_run" in anomalies:
        return ControlAssessment(
            valid=False,
            reason_code="no_tests_run",
            reason="Control run executed no passing KUnit test cases.",
            anomalies=anomalies,
        )

    if _has_structured_s2a_status(control_eval):
        exec_st = str(getattr(control_eval, "execution_status", "unknown"))
        test_st = str(getattr(control_eval, "test_status", "unknown"))
        reason = str(getattr(control_eval, "outcome_reason", "unknown"))
        if exec_st != "completed" or test_st != "passed" or reason != "passed":
            code = reason if reason != "unknown" else (test_st if test_st != "unknown" else exec_st)
            return ControlAssessment(
                valid=False,
                reason_code=code,
                reason=(
                    f"Control run did not reach verified pass "
                    f"(execution_status={exec_st}, test_status={test_st}, outcome_reason={reason})."
                ),
                anomalies=anomalies,
            )

    if not bool(getattr(control_eval, "kunit_passed", False)):
        return ControlAssessment(
            valid=False,
            reason_code="control_not_passed",
            reason="Control run did not pass KUnit verification.",
            anomalies=anomalies,
        )

    return ControlAssessment(
        valid=True,
        reason_code="passed",
        reason=f"Control run passed cleanly ({tests_passed}/{tests_run} passed).",
        anomalies=(),
    )


def classify_fault_detection(
    control_eval: Any,
    variant_eval: Any,
    *,
    assume_control_passed: bool = False,
) -> FaultDetectionVerdict:
    """Classify a mutant or buggy-driver evaluation against a control run.

    Args:
        control_eval: EvalResult from the unmutated (or upstream-fixed) driver.
        variant_eval: EvalResult from the mutated (or unpatched buggy) driver.
        assume_control_passed: Only for legacy direct dev-probe callers that do not pass
            a control EvalResult object. If control_eval is provided, it is always verified.
    """
    if control_eval is not None:
        ctrl = assess_control_eval(control_eval)
        if not ctrl.valid:
            return FaultDetectionVerdict(
                status="control_failed",
                counts_as_valid=False,
                reason=f"Control invalid ({ctrl.reason_code}): {ctrl.reason}",
                anomalies=ctrl.anomalies,
                exclusion_reason=ctrl.reason_code,
                control_passed=False,
                control_reason_code=ctrl.reason_code,
            )
        ctrl_code = ctrl.reason_code
    elif assume_control_passed:
        ctrl_code = "assumed_passed"
    else:
        return FaultDetectionVerdict(
            status="control_failed",
            counts_as_valid=False,
            reason="Control evaluation result is missing; skipping comparison.",
            exclusion_reason="missing_control",
            control_passed=False,
            control_reason_code="missing_control",
        )

    if variant_eval is None:
        return FaultDetectionVerdict(
            status="inconclusive",
            counts_as_valid=False,
            reason="Variant evaluation result is missing (inconclusive).",
            anomalies=("missing_variant_eval",),
            exclusion_reason="missing_variant_eval",
            control_passed=True,
            control_reason_code=ctrl_code,
        )

    if not bool(getattr(variant_eval, "compiled", False)):
        gcc_errs = list(getattr(variant_eval, "gcc_errors", None) or [])
        err_head = gcc_errs[0][:160] if gcc_errs else "compile error"
        return FaultDetectionVerdict(
            status="uncompilable",
            counts_as_valid=False,
            reason=f"uncompilable: {err_head}",
            exclusion_reason="uncompilable",
            control_passed=True,
            control_reason_code=ctrl_code,
        )

    evidence = _collect_explicit_failure_evidence(variant_eval)
    anomalies = _collect_execution_anomalies(
        variant_eval, has_explicit_evidence=bool(evidence)
    )

    if evidence:
        primary_evidence = evidence[0]
        parts: List[str] = []
        if "sanitizer_error" in evidence:
            san_lines = list(getattr(variant_eval, "sanitizer_lines", None) or [])
            if san_lines:
                parts.append(f"KASAN/UBSAN sanitizer violation ({san_lines[0][:100]})")
            else:
                parts.append("KASAN/UBSAN sanitizer violation")
        if "kernel_panic" in evidence:
            panic_lines = list(getattr(variant_eval, "panic_lines", None) or [])
            if panic_lines:
                parts.append(f"kernel panic/oops ({panic_lines[0][:100]})")
            else:
                parts.append("kernel panic/oops")
        if "assertion_failed" in evidence:
            failed_cases = list(getattr(variant_eval, "failed_cases", None) or [])
            tests_failed = int(getattr(variant_eval, "tests_failed", 0) or 0)
            tests_run = int(getattr(variant_eval, "tests_run", 0) or 0)
            if failed_cases:
                parts.append(f"failed KUnit cases: {', '.join(failed_cases[:3])}")
            else:
                parts.append(f"KUnit assertion failure (failed={tests_failed}/{tests_run})")

        reason = f"killed via {'; '.join(parts)}"
        if anomalies:
            reason += f" [with execution anomalies: {', '.join(anomalies)}]"
        return FaultDetectionVerdict(
            status="killed",
            counts_as_valid=True,
            reason=reason,
            evidence_type=primary_evidence,
            evidence_types=evidence,
            anomalies=anomalies,
            exclusion_reason=None,
            control_passed=True,
            control_reason_code=ctrl_code,
        )

    # No explicit failure evidence: any execution/KTAP anomaly or non-passing status is INCONCLUSIVE.
    if anomalies:
        primary_anomaly = anomalies[0]
        return FaultDetectionVerdict(
            status="inconclusive",
            counts_as_valid=False,
            reason=(
                f"inconclusive ({', '.join(anomalies)}): no explicit test assertion failure, "
                "kernel panic, or sanitizer error observed."
            ),
            anomalies=anomalies,
            exclusion_reason=primary_anomaly,
            control_passed=True,
            control_reason_code=ctrl_code,
        )

    tests_run = int(getattr(variant_eval, "tests_run", 0) or 0)
    tests_passed = int(getattr(variant_eval, "tests_passed", 0) or 0)

    if _has_structured_s2a_status(variant_eval):
        exec_st = str(getattr(variant_eval, "execution_status", "unknown"))
        test_st = str(getattr(variant_eval, "test_status", "unknown"))
        outcome_reason = str(getattr(variant_eval, "outcome_reason", "unknown"))
        if exec_st != "completed" or test_st != "passed" or outcome_reason != "passed":
            excl = (
                outcome_reason
                if outcome_reason != "unknown"
                else (test_st if test_st != "unknown" else exec_st)
            )
            return FaultDetectionVerdict(
                status="inconclusive",
                counts_as_valid=False,
                reason=(
                    f"inconclusive ({excl}): run did not complete cleanly as passed and lacked "
                    "explicit fault-detection evidence."
                ),
                anomalies=(excl,),
                exclusion_reason=excl,
                control_passed=True,
                control_reason_code=ctrl_code,
            )

    if not bool(getattr(variant_eval, "kunit_passed", False)):
        return FaultDetectionVerdict(
            status="inconclusive",
            counts_as_valid=False,
            reason=(
                "inconclusive (no_failure_evidence): kunit_passed=False without explicit "
                "assertion failure, kernel panic, or sanitizer error."
            ),
            anomalies=("no_failure_evidence",),
            exclusion_reason="no_failure_evidence",
            control_passed=True,
            control_reason_code=ctrl_code,
        )

    if tests_run <= 0 or tests_passed <= 0:
        return FaultDetectionVerdict(
            status="inconclusive",
            counts_as_valid=False,
            reason="inconclusive (no_tests_run): 0 passing test cases executed on variant.",
            anomalies=("no_tests_run",),
            exclusion_reason="no_tests_run",
            control_passed=True,
            control_reason_code=ctrl_code,
        )

    return FaultDetectionVerdict(
        status="survived",
        counts_as_valid=True,
        reason=f"survived ({tests_passed}/{tests_run} passed cleanly)",
        evidence_type=None,
        evidence_types=(),
        anomalies=(),
        exclusion_reason=None,
        control_passed=True,
        control_reason_code=ctrl_code,
    )


def compute_score_pct(numerator: int, denominator: int) -> Optional[float]:
    """Compute percentage score rounded to 2 decimals, or None when denominator <= 0."""
    if denominator <= 0:
        return None
    return round((numerator / denominator) * 100.0, 2)


def format_score_pct(score: Optional[float], na_label: str = "N/A") -> str:
    """Safely format an optional percentage score without applying float formatting to None."""
    if score is None:
        return na_label
    return f"{score}%"


def score_sort_key(score: Optional[float]) -> Tuple[int, float]:
    """Total-order sort key placing None scores below all numeric scores."""
    if score is None:
        return (0, float("-inf"))
    return (1, float(score))


def mean_optional_scores(scores: Iterable[Optional[float]]) -> Optional[float]:
    """Compute mean of non-None scores rounded to 2 decimals, or None when empty."""
    vals = [float(s) for s in scores if s is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def summarize_verdict_counts(
    verdicts: Iterable[FaultDetectionVerdict],
    *,
    candidates_total: Optional[int] = None,
    control_assessment: Optional[ControlAssessment] = None,
) -> Dict[str, Any]:
    """Summarize counts, score, evidence breakdown, and exclusion reasons from verdicts."""
    verdict_list = list(verdicts)
    killed = 0
    survived = 0
    uncompilable = 0
    inconclusive = 0
    exclusion_reasons: Dict[str, int] = {}
    evidence_breakdown: Dict[str, int] = {}

    for v in verdict_list:
        if v.status == "killed":
            killed += 1
            ev_key = v.evidence_type or "unknown"
            evidence_breakdown[ev_key] = evidence_breakdown.get(ev_key, 0) + 1
        elif v.status == "survived":
            survived += 1
        elif v.status == "uncompilable":
            uncompilable += 1
            ex_key = v.exclusion_reason or "uncompilable"
            exclusion_reasons[ex_key] = exclusion_reasons.get(ex_key, 0) + 1
        else:
            inconclusive += 1
            ex_key = v.exclusion_reason or v.status
            exclusion_reasons[ex_key] = exclusion_reasons.get(ex_key, 0) + 1

    valid = killed + survived
    excluded = uncompilable + inconclusive
    total_cand = candidates_total if candidates_total is not None else len(verdict_list)
    score = compute_score_pct(killed, valid)

    if control_assessment is not None and not control_assessment.valid:
        score_status = "control_failed"
        score_reason = f"Control run did not pass ({control_assessment.reason_code}): {control_assessment.reason}"
    elif total_cand == 0:
        score_status = "no_mutants_generated"
        score_reason = "No candidate mutants were generated for this driver."
    elif valid == 0:
        score_status = "no_valid_mutants"
        score_reason = (
            f"No valid mutants evaluated (0/{total_cand} valid: "
            f"{uncompilable} uncompilable, {inconclusive} inconclusive)."
        )
    else:
        score_status = "available"
        score_reason = (
            f"{killed}/{valid} valid mutants killed ({format_score_pct(score)}); "
            f"{uncompilable} uncompilable, {inconclusive} inconclusive."
        )

    return {
        "candidates_total": total_cand,
        "killed": killed,
        "survived": survived,
        "uncompilable": uncompilable,
        "inconclusive": inconclusive,
        "valid_mutants": valid,
        "excluded_mutants": excluded,
        "mutation_score_pct": score,
        "score_status": score_status,
        "score_reason": score_reason,
        "exclusion_reasons": dict(sorted(exclusion_reasons.items())),
        "evidence_breakdown": dict(sorted(evidence_breakdown.items())),
        "scoring_rules_version": SCORING_RULES_VERSION,
    }


def _merge_count_dicts(target: Dict[str, int], source: Dict[str, Any]) -> None:
    for key, val in source.items():
        if _is_strict_int(val) and val > 0:
            target[str(key)] = target.get(str(key), 0) + val


def aggregate_mutation_benchmark(
    suite_names: List[str],
    task_records: List[Dict[str, Any]],
    *,
    common_denominators: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Aggregate conditional (passing-task) and end-to-end (shared-denominator) mutation scores.

    Preserves historical field names (`mutation_score_on_passing_pct`,
    `avg_task_mutation_score_pct`, `total_benchmark_mutants`,
    `end_to_end_bug_catch_rate_pct`) while explicitly separating:
    - Conditional score on each suite's passing tasks (`killed / (killed + survived)`,
      `None` when `valid == 0`).
    - End-to-end score against a shared benchmark denominator across all compared suites
      (either explicitly pre-agreed via `common_denominators`, or the historical
      per-task max-valid denominator when determinable), plus `end_to_end_catch_vs_generated_pct`
      against total generated candidates.
    - Explicit non-comparability flags whenever a shared denominator cannot be determined.
    """
    task_denominators: List[Dict[str, Any]] = []
    incomparable_reasons: List[str] = []
    total_candidates = 0
    shared_denom_sum = 0
    all_tasks_comparable = True

    for tr in task_records:
        tid = str(tr.get("task_id", "<unknown>"))
        muts_raw = tr.get("mutants_generated") or []
        mutant_ids = [
            str(m["mutant_id"])
            for m in muts_raw
            if isinstance(m, dict) and isinstance(m.get("mutant_id"), str)
        ]
        mutant_id_set = set(mutant_ids)
        candidates_total = len(muts_raw)
        total_candidates += candidates_total

        suite_results = tr.get("suite_results") or {}
        per_suite_valid: Dict[str, int] = {}
        per_suite_excluded: Dict[str, int] = {}
        per_suite_exclusion_reasons: Dict[str, Dict[str, int]] = {}
        task_comparable = True
        task_incomparable_reason: Optional[str] = None

        passing_srs: List[Dict[str, Any]] = []
        max_killed_on_task = 0
        for sname in suite_names:
            sr = suite_results.get(sname)
            if not isinstance(sr, dict):
                continue
            killed = int(sr.get("killed", 0) or 0)
            survived = int(sr.get("survived", 0) or 0)
            uncomp = int(sr.get("uncompilable", 0) or 0)
            inconc = int(sr.get("inconclusive", 0) or 0)
            valid = int(sr.get("valid_mutants", killed + survived))
            per_suite_valid[sname] = valid
            per_suite_excluded[sname] = uncomp + inconc
            excl_map: Dict[str, int] = {}
            if isinstance(sr.get("exclusion_reasons"), dict):
                _merge_count_dicts(excl_map, sr["exclusion_reasons"])
            else:
                if uncomp > 0:
                    excl_map["uncompilable"] = uncomp
                if inconc > 0:
                    excl_map["inconclusive"] = inconc
            per_suite_exclusion_reasons[sname] = excl_map

            if sr.get("unmutated_passed"):
                passing_srs.append(sr)
                max_killed_on_task = max(max_killed_on_task, killed)
                if mutant_id_set:
                    for out_item in sr.get("outcomes") or []:
                        if isinstance(out_item, dict):
                            oid = out_item.get("mutant_id")
                            if isinstance(oid, str) and oid not in mutant_id_set:
                                task_comparable = False
                                task_incomparable_reason = (
                                    f"task '{tid}' suite '{sname}' contains mutant_id '{oid}' "
                                    "not present in shared task mutants_generated"
                                )
                                break
            if not task_comparable:
                break

        task_shared_denom: Optional[int] = None
        task_denom_policy = "uncomparable"

        if not task_comparable:
            pass
        elif common_denominators is not None:
            if tid not in common_denominators:
                task_comparable = False
                task_incomparable_reason = (
                    f"missing pre-agreed common denominator for task '{tid}'"
                )
            else:
                raw_d = common_denominators[tid]
                if not _is_strict_int(raw_d) or raw_d < 0:
                    task_comparable = False
                    task_incomparable_reason = (
                        f"invalid pre-agreed common denominator {raw_d!r} for task '{tid}'"
                    )
                elif raw_d < max_killed_on_task:
                    task_comparable = False
                    task_incomparable_reason = (
                        f"pre-agreed common denominator ({raw_d}) for task '{tid}' "
                        f"is smaller than observed killed mutants ({max_killed_on_task})"
                    )
                else:
                    task_shared_denom = raw_d
                    task_denom_policy = "pre_agreed"
        else:
            best_valid = max(
                (
                    int(sr.get("valid_mutants", int(sr.get("killed", 0) or 0) + int(sr.get("survived", 0) or 0)))
                    for sr in passing_srs
                ),
                default=0,
            )
            if candidates_total == 0:
                task_shared_denom = 0
                task_denom_policy = "no_mutants_generated"
            elif passing_srs and best_valid == 0:
                task_comparable = False
                task_incomparable_reason = (
                    f"no valid mutants observed for any passing suite on task '{tid}' "
                    f"(0/{candidates_total} candidates valid)"
                )
            elif best_valid > 0:
                task_shared_denom = best_valid
                task_denom_policy = "max_valid_across_passing_suites"
            else:
                task_shared_denom = candidates_total
                task_denom_policy = "fallback_generated_no_passing_suite"

        if not task_comparable or task_shared_denom is None:
            all_tasks_comparable = False
            if task_incomparable_reason:
                incomparable_reasons.append(task_incomparable_reason)
        else:
            shared_denom_sum += task_shared_denom

        task_denominators.append(
            {
                "task_id": tid,
                "mutant_ids": mutant_ids,
                "candidates_total": candidates_total,
                "shared_denominator": task_shared_denom,
                "denominator_policy": task_denom_policy,
                "comparable": task_comparable,
                "incomparable_reason": task_incomparable_reason,
                "per_suite_valid": per_suite_valid,
                "per_suite_excluded": per_suite_excluded,
                "per_suite_exclusion_reasons": per_suite_exclusion_reasons,
            }
        )

    if not task_records:
        overall_comparable = False
        overall_denom: Optional[int] = None
        overall_policy = "no_tasks"
        overall_incomparable_reason: Optional[str] = "no tasks evaluated"
    elif not all_tasks_comparable:
        overall_comparable = False
        overall_denom = None
        overall_policy = "uncomparable"
        overall_incomparable_reason = "; ".join(incomparable_reasons) or "common denominator could not be determined"
    elif shared_denom_sum <= 0:
        overall_comparable = False
        overall_denom = None
        overall_policy = "no_mutants_generated" if total_candidates == 0 else "uncomparable"
        overall_incomparable_reason = (
            "no candidate mutants generated across evaluated tasks"
            if total_candidates == 0
            else "shared benchmark denominator is 0"
        )
    else:
        overall_comparable = True
        overall_denom = shared_denom_sum
        overall_policy = (
            "pre_agreed"
            if common_denominators is not None
            else "max_valid_across_passing_suites"
        )
        overall_incomparable_reason = None

    summary: Dict[str, Dict[str, Any]] = {}
    for sname in suite_names:
        passing_tasks = 0
        total_killed = 0
        total_survived = 0
        total_uncomp = 0
        total_inconc = 0
        total_valid_on_passing = 0
        per_task_scores: List[Optional[float]] = []
        merged_exclusions: Dict[str, int] = {}
        merged_evidence: Dict[str, int] = {}

        for tr in task_records:
            sr = (tr.get("suite_results") or {}).get(sname)
            if not isinstance(sr, dict):
                continue
            if sr.get("unmutated_passed"):
                passing_tasks += 1
                killed = int(sr.get("killed", 0) or 0)
                survived = int(sr.get("survived", 0) or 0)
                uncomp = int(sr.get("uncompilable", 0) or 0)
                inconc = int(sr.get("inconclusive", 0) or 0)
                valid = int(sr.get("valid_mutants", killed + survived))

                total_killed += killed
                total_survived += survived
                total_uncomp += uncomp
                total_inconc += inconc
                total_valid_on_passing += valid

                if valid > 0:
                    raw_score = sr.get("mutation_score_pct")
                    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
                        per_task_scores.append(float(raw_score))
                    else:
                        per_task_scores.append(compute_score_pct(killed, valid))

                if isinstance(sr.get("exclusion_reasons"), dict):
                    _merge_count_dicts(merged_exclusions, sr["exclusion_reasons"])
                else:
                    if uncomp > 0:
                        merged_exclusions["uncompilable"] = merged_exclusions.get("uncompilable", 0) + uncomp
                    if inconc > 0:
                        merged_exclusions["inconclusive"] = merged_exclusions.get("inconclusive", 0) + inconc

                if isinstance(sr.get("evidence_breakdown"), dict):
                    _merge_count_dicts(merged_evidence, sr["evidence_breakdown"])

        passing_mut_score = compute_score_pct(total_killed, total_valid_on_passing)
        avg_task_score = mean_optional_scores(per_task_scores)
        end_to_end_catch = (
            compute_score_pct(total_killed, overall_denom)
            if (overall_comparable and overall_denom is not None)
            else None
        )
        end_to_end_vs_gen = compute_score_pct(total_killed, total_candidates)

        if total_valid_on_passing > 0:
            score_status = "available"
        elif total_candidates == 0:
            score_status = "no_mutants_generated"
        elif passing_tasks == 0:
            score_status = "no_passing_tasks"
        else:
            score_status = "no_valid_mutants"

        summary[sname] = {
            "tasks_evaluated": len(task_records),
            "unmutated_passing_tasks": passing_tasks,
            "mutants_generated_total": total_candidates,
            "mutants_killed": total_killed,
            "mutants_survived": total_survived,
            "mutants_uncompilable_on_passing_tasks": total_uncomp,
            "mutants_inconclusive_on_passing_tasks": total_inconc,
            "excluded_mutants_on_passing_tasks": total_uncomp + total_inconc,
            "valid_mutants_on_passing_tasks": total_valid_on_passing,
            "exclusion_reasons_on_passing_tasks": dict(sorted(merged_exclusions.items())),
            "evidence_breakdown_on_passing_tasks": dict(sorted(merged_evidence.items())),
            "total_benchmark_mutants": overall_denom,
            "shared_benchmark_denominator": overall_denom,
            "shared_denominator_policy": overall_policy,
            "end_to_end_comparable": overall_comparable,
            "end_to_end_incomparable_reason": overall_incomparable_reason,
            "mutation_score_on_passing_pct": passing_mut_score,
            "avg_task_mutation_score_pct": avg_task_score,
            "end_to_end_bug_catch_rate_pct": end_to_end_catch,
            "end_to_end_catch_vs_generated_pct": end_to_end_vs_gen,
            "score_status": score_status,
            "scoring_rules_version": SCORING_RULES_VERSION,
        }

    benchmark_meta = {
        "scoring_rules_version": SCORING_RULES_VERSION,
        "mutants_generated_total": total_candidates,
        "shared_benchmark_denominator": overall_denom,
        "shared_denominator_policy": overall_policy,
        "end_to_end_comparable": overall_comparable,
        "end_to_end_incomparable_reason": overall_incomparable_reason,
    }
    return summary, task_denominators, benchmark_meta


def inspect_legacy_mutation_report(report_data: Dict[str, Any]) -> Dict[str, Any]:
    """Inspect a historical or versioned mutation_report.json payload read-only without recalculating.

    Preserves all historical scores verbatim and reports format/version metadata so callers
    can distinguish legacy (unversioned v1.0/v1.2) reports from S2B v2 reports.
    """
    if not isinstance(report_data, dict):
        raise ValueError("Mutation report root must be a JSON object.")

    meta = report_data.get("meta") if isinstance(report_data.get("meta"), dict) else {}
    summary = report_data.get("summary") if isinstance(report_data.get("summary"), dict) else {}
    task_results = (
        report_data.get("task_results")
        if isinstance(report_data.get("task_results"), list)
        else []
    )

    rules_ver = meta.get("scoring_rules_version") or meta.get("scoring_protocol_version")
    is_legacy = (
        meta.get("scoring_rules_version") is None
        and meta.get("checkpoint_schema_version") is None
    )

    legacy_zero_valid_entries: List[Dict[str, Any]] = []
    for tr in task_results:
        if not isinstance(tr, dict):
            continue
        tid = str(tr.get("task_id", ""))
        srs = tr.get("suite_results")
        if not isinstance(srs, dict):
            continue
        for sname, sr in srs.items():
            if not isinstance(sr, dict):
                continue
            if sr.get("unmutated_passed") and int(sr.get("valid_mutants", 0) or 0) == 0:
                legacy_zero_valid_entries.append(
                    {
                        "task_id": tid,
                        "suite": str(sname),
                        "recorded_mutation_score_pct": sr.get("mutation_score_pct"),
                    }
                )

    preserved_summary: Dict[str, Dict[str, Any]] = {}
    for sname, sdata in summary.items():
        if isinstance(sdata, dict):
            preserved_summary[str(sname)] = dict(sdata)

    return {
        "is_legacy": is_legacy,
        "scoring_rules_version": rules_ver,
        "checkpoint_schema_version": meta.get("checkpoint_schema_version"),
        "partition": meta.get("partition"),
        "suites": list(meta.get("suites") or list(summary.keys())),
        "tasks_count": len(task_results),
        "preserved_summary": preserved_summary,
        "legacy_zero_valid_entries": legacy_zero_valid_entries,
    }
