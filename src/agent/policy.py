"""Unified Agent policy for candidate selection, coverage gating, and mutation probe budgets (S3A).

Design invariants:
- Pure Python logic (no filesystem writes, no subprocesses, no LLM or QEMU calls).
- Single source of truth shared by BOTH explicit model tool calls (`probe_mutants`) and
  automatic Stage 2 probing on `finish` (`auto_finish`).
- Explicit 0 budgets or requested limits are strictly distinct from omitted values and are
  never silently replaced by defaults (no `value or 3` bugs).
- Total probe budget is consumed ONLY when a probe actually begins executing: pre-execution
  rejections never spend quota, while exceptions raised after execution starts do spend the
  quota so mid-probe failures cannot be retried for free.
- Dev mutation scores are strictly bound to the SHA-256 digest of the tested candidate code.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, List, Optional, Set, Tuple

from src.agent.protocol import ParsedAction
from src.agent.state import (
    AUTO_PROBE_MIN_REMAINING_TURNS,
    TOOL_MAX_MUTANTS_HARD_CAP,
    UNSET,
    VALID_PROBE_TRIGGERS,
    AgentState,
    MutationProbeAttempt,
    MutationProbeBudgetConfig,
    MutationProbeDecision,
    ProbeBudgetState,
    ToolExecutionResult,
    code_sha256,
)
from src.evaluation.scoring import assess_control_eval, format_score_pct


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def resolve_effective_coverage(eval_result: Any) -> Tuple[float, List[int], str]:
    """Select target-function coverage when target lines exist, otherwise file-wide coverage."""
    if eval_result is None:
        return 0.0, [], "file"
    target_total = int(getattr(eval_result, "target_lines_total", 0) or 0)
    if target_total > 0:
        cov = float(getattr(eval_result, "target_line_coverage_pct", 0.0) or 0.0)
        uncov = list(getattr(eval_result, "target_uncovered_lines", None) or [])
        return cov, uncov, "target_function"
    cov = float(getattr(eval_result, "line_coverage_pct", 0.0) or 0.0)
    uncov = list(getattr(eval_result, "uncovered_lines", None) or [])
    return cov, uncov, "file"


def needs_stage1_coverage_boost(
    eval_result: Any,
    coverage_target_pct: float,
) -> Tuple[bool, float, List[int], str]:
    """Return whether Stage 1 coverage expansion is required before Stage 2 mutation probing."""
    eff_cov, eff_uncov, scope = resolve_effective_coverage(eval_result)
    needs_boost = bool(
        eval_result is not None
        and coverage_target_pct > 0
        and eff_cov < coverage_target_pct
        and bool(eff_uncov)
    )
    return needs_boost, eff_cov, eff_uncov, scope


def candidate_rank_key(eval_result: Any) -> Tuple[int, int, int, float, int]:
    """Ranking tuple for selecting the best candidate across Agent turns."""
    effective_cov, _, _ = resolve_effective_coverage(eval_result)
    compiled = bool(getattr(eval_result, "compiled", False))
    kunit_passed = bool(getattr(eval_result, "kunit_passed", False))
    kernel_panic = bool(getattr(eval_result, "kernel_panic", False))
    sanitizer_error = bool(getattr(eval_result, "sanitizer_error", False))
    tests_passed = int(getattr(eval_result, "tests_passed", 0) or 0)
    return (
        1 if (kunit_passed and not sanitizer_error and not kernel_panic) else 0,
        1 if (compiled and not kernel_panic and not sanitizer_error) else 0,
        1 if compiled else 0,
        effective_cov,
        tests_passed,
    )


def should_replace_best_candidate(current_best: Any, candidate: Any) -> bool:
    """Decide whether `candidate` should replace `current_best`.

    Preserves the Agent v4 rule:
    - Strictly higher rank always wins.
    - On equal rank, accept the later candidate ONLY when it cleanly passes (so Stage 2
      assertion-hardening edits with identical coverage and pass count upgrade the suite),
      while failing/uncompilable/sanitizer-violating candidates can NEVER overwrite a passing suite.
    """
    if current_best is None:
        return True
    cand_key = candidate_rank_key(candidate)
    best_key = candidate_rank_key(current_best)
    if cand_key > best_key:
        return True
    is_clean_pass = bool(
        getattr(candidate, "compiled", False)
        and getattr(candidate, "kunit_passed", False)
        and not getattr(candidate, "sanitizer_error", False)
        and not getattr(candidate, "kernel_panic", False)
    )
    return bool(is_clean_pass and cand_key >= best_key)


class MutationProbeController:
    """Single shared budget, gating, and code-bound score tracker for Dev mutation probing."""

    def __init__(
        self,
        config: MutationProbeBudgetConfig,
        *,
        state: Optional[ProbeBudgetState] = None,
    ) -> None:
        if state is not None:
            self._state = state
            self._state.config = config
        else:
            self._state = ProbeBudgetState(config=config)

    @property
    def state(self) -> ProbeBudgetState:
        return self._state

    @property
    def config(self) -> MutationProbeBudgetConfig:
        return self._state.config

    @config.setter
    def config(self, value: MutationProbeBudgetConfig) -> None:
        self._state.config = value

    @property
    def probes_used(self) -> int:
        return self._state.probes_used

    @probes_used.setter
    def probes_used(self, value: int) -> None:
        self._state.probes_used = value

    @property
    def latest_probe_result(self) -> Optional[Any]:
        return self._state.latest_probe_result

    @latest_probe_result.setter
    def latest_probe_result(self, value: Optional[Any]) -> None:
        self._state.latest_probe_result = value

    @property
    def latest_probed_code_sha256(self) -> Optional[str]:
        return self._state.latest_probed_code_sha256

    @latest_probed_code_sha256.setter
    def latest_probed_code_sha256(self, value: Optional[str]) -> None:
        self._state.latest_probed_code_sha256 = value

    @property
    def _probed_code_digests(self) -> Set[str]:
        return self._state.probed_code_digests

    @property
    def _probe_results_by_sha(self) -> Dict[str, Any]:
        return self._state.probe_results_by_sha

    @property
    def attempts(self) -> List[MutationProbeAttempt]:
        return self._state.attempts

    def evaluate_request(
        self,
        *,
        trigger: str,
        best_eval: Any,
        best_code: Optional[str],
        requested_max_mutants: Any = UNSET,
        remaining_turns: Optional[int] = None,
    ) -> MutationProbeDecision:
        """Pure gating check for a mutation probe request (never mutates state or budget)."""
        if trigger not in VALID_PROBE_TRIGGERS:
            raise ValueError(
                f"Unsupported probe trigger {trigger!r}; expected one of {VALID_PROBE_TRIGGERS}."
            )

        cfg = self.config
        req_specified = requested_max_mutants is not UNSET and requested_max_mutants is not None
        raw_req = requested_max_mutants if req_specified else None
        max_probes_safe = cfg.max_probes if _is_strict_int(cfg.max_probes) else 0

        def _reject(
            reason_code: str,
            reason: str,
            *,
            cand_sha: Optional[str] = None,
            eff_cov: Optional[float] = None,
            uncov: Tuple[int, ...] = (),
            scope: str = "file",
        ) -> MutationProbeDecision:
            return MutationProbeDecision(
                allowed=False,
                trigger=trigger,
                reason_code=reason_code,
                reason=reason,
                requested_max_mutants=raw_req,
                requested_was_specified=req_specified,
                effective_max_mutants=0,
                candidate_code_sha256=cand_sha,
                effective_coverage_pct=eff_cov,
                uncovered_lines=uncov,
                coverage_scope=scope,
                probes_used=self.probes_used,
                max_probes=max_probes_safe,
            )

        # 1. Explicit disable switch
        if not cfg.enabled:
            return _reject(
                "disabled",
                "Mutation probing is disabled in this run (enable with --mutation-guided).",
            )

        # 2. Validate configured budgets (explicit 0 is strictly 0, never replaced by default)
        if not _is_strict_int(cfg.max_probes) or cfg.max_probes < 0:
            return _reject(
                "invalid_config",
                f"Invalid max_mutation_probes configuration: {cfg.max_probes!r} (must be >= 0 integer).",
            )
        if cfg.max_probes == 0:
            return _reject(
                "zero_probe_budget",
                "Mutation probe budget is 0 (max_mutation_probes=0); probing is not permitted.",
            )
        if not _is_strict_int(cfg.max_mutants_per_probe) or cfg.max_mutants_per_probe < 0:
            return _reject(
                "invalid_config",
                f"Invalid mutation_probe_mutants configuration: {cfg.max_mutants_per_probe!r} (must be >= 0 integer).",
            )
        if cfg.max_mutants_per_probe == 0:
            return _reject(
                "zero_mutant_budget",
                "Per-probe mutant limit is 0 (mutation_probe_mutants=0); probing cannot execute any mutants.",
            )
        if not _is_strict_int(cfg.tool_hard_cap) or cfg.tool_hard_cap <= 0:
            return _reject(
                "invalid_config",
                f"Invalid tool hard cap configuration: {cfg.tool_hard_cap!r}.",
            )

        # 3. Validate caller/model requested_max_mutants (omitted/None vs explicit 0 vs invalid)
        user_and_tool_cap = min(cfg.max_mutants_per_probe, cfg.tool_hard_cap)
        if not req_specified:
            effective_limit = user_and_tool_cap
        else:
            if not _is_strict_int(requested_max_mutants):
                return _reject(
                    "invalid_requested_mutants",
                    f"Invalid max_mutants argument {requested_max_mutants!r}: must be a positive integer.",
                )
            if requested_max_mutants < 0:
                return _reject(
                    "invalid_requested_mutants",
                    f"Invalid max_mutants argument {requested_max_mutants!r}: must be a positive integer.",
                )
            if requested_max_mutants == 0:
                return _reject(
                    "zero_requested_mutants",
                    "Requested max_mutants=0; no mutants will be probed (explicit 0 is never replaced with a default).",
                )
            effective_limit = min(user_and_tool_cap, requested_max_mutants)

        # 4. Require a verified clean passing candidate test
        cand_sha = code_sha256(best_code)
        if (
            best_eval is None
            or not best_code
            or not best_code.strip()
            or cand_sha is None
            or not assess_control_eval(best_eval).valid
        ):
            return _reject(
                "no_clean_candidate",
                "You must first produce a compiling, 100%-passing, sanitizer-clean KUnit suite "
                "via `write_and_run_test` before calling `probe_mutants`.",
                cand_sha=cand_sha,
            )

        # 5. Total shared probe budget check (applies equally to explicit & auto triggers)
        if self.probes_used >= cfg.max_probes:
            return _reject(
                "budget_exhausted",
                f"Mutation probe budget exhausted ({self.probes_used}/{cfg.max_probes} probes used). "
                "Improve assertions from previous feedback or call `finish`.",
                cand_sha=cand_sha,
            )

        # 6. Avoid repeatedly probing identical unchanged best candidate
        if cand_sha in self._probed_code_digests:
            return _reject(
                "already_probed_candidate",
                "Best candidate test code has not changed since the last mutation probe; "
                "update and evaluate your test via `write_and_run_test` before probing again.",
                cand_sha=cand_sha,
            )

        # 7. Stage 1 coverage-first gate (shared by BOTH explicit and auto triggers;
        #    never bypassed by repeated `finish` calls after a one-time coverage nudge!)
        needs_boost, eff_cov, eff_uncov, scope = needs_stage1_coverage_boost(
            best_eval, cfg.coverage_target_pct
        )
        if needs_boost:
            cov_label = "target-function line coverage" if scope == "target_function" else "line coverage"
            return _reject(
                "low_coverage",
                f"Your {cov_label} is only {eff_cov}% (below {cfg.coverage_target_pct}%). "
                "Expand test cases to cover the remaining target branches via `write_and_run_test` "
                "BEFORE running Stage 2 `probe_mutants`.",
                cand_sha=cand_sha,
                eff_cov=eff_cov,
                uncov=tuple(eff_uncov),
                scope=scope,
            )

        # 8. Auto-trigger-only guard: require enough remaining turns to act on feedback
        if (
            trigger == "auto_finish"
            and remaining_turns is not None
            and remaining_turns < cfg.min_remaining_turns_for_auto
        ):
            return _reject(
                "insufficient_remaining_turns",
                f"Auto mutation probe skipped with only {remaining_turns} turn(s) remaining "
                f"(requires at least {cfg.min_remaining_turns_for_auto}).",
                cand_sha=cand_sha,
                eff_cov=eff_cov,
                uncov=tuple(eff_uncov),
                scope=scope,
            )

        return MutationProbeDecision(
            allowed=True,
            trigger=trigger,
            reason_code="allowed",
            reason="Probe admitted.",
            requested_max_mutants=raw_req,
            requested_was_specified=req_specified,
            effective_max_mutants=effective_limit,
            candidate_code_sha256=cand_sha,
            effective_coverage_pct=eff_cov,
            uncovered_lines=tuple(eff_uncov),
            coverage_scope=scope,
            probes_used=self.probes_used,
            max_probes=cfg.max_probes,
        )

    def record_rejection(self, decision: MutationProbeDecision) -> MutationProbeAttempt:
        """Log a pre-execution rejection without consuming any probe budget."""
        attempt = MutationProbeAttempt(
            trigger=decision.trigger,
            allowed=False,
            executed=False,
            budget_consumed=False,
            reason_code=decision.reason_code,
            reason=decision.reason,
            requested_max_mutants=decision.requested_max_mutants,
            effective_max_mutants=0,
            actual_mutants_tested=0,
            candidate_code_sha256=decision.candidate_code_sha256,
        )
        self.attempts.append(attempt)
        return attempt

    def begin_probe(self, decision: MutationProbeDecision) -> None:
        """Consume 1 probe from total budget right before executing probe_dev_mutants."""
        if not decision.allowed:
            raise ValueError(
                f"Cannot begin probe for rejected decision ({decision.reason_code})."
            )
        self.probes_used += 1

    def record_probe_success(
        self,
        decision: MutationProbeDecision,
        probe_result: Any,
    ) -> MutationProbeAttempt:
        """Bind completed probe result and score strictly to decision.candidate_code_sha256."""
        cand_sha = decision.candidate_code_sha256
        self.latest_probe_result = probe_result
        self.latest_probed_code_sha256 = cand_sha
        if cand_sha is not None:
            self._probed_code_digests.add(cand_sha)
            self._probe_results_by_sha[cand_sha] = probe_result

        actual_tested = int(getattr(probe_result, "mutants_tested", 0) or 0)
        score_pct = getattr(probe_result, "dev_mutation_score_pct", None)
        score_status = getattr(probe_result, "score_status", None)

        attempt = MutationProbeAttempt(
            trigger=decision.trigger,
            allowed=True,
            executed=True,
            budget_consumed=True,
            reason_code="executed",
            reason="Probe executed.",
            requested_max_mutants=decision.requested_max_mutants,
            effective_max_mutants=decision.effective_max_mutants,
            actual_mutants_tested=actual_tested,
            candidate_code_sha256=cand_sha,
            score_pct=score_pct,
            score_status=score_status,
        )
        self.attempts.append(attempt)
        return attempt

    def record_probe_error(
        self,
        decision: MutationProbeDecision,
        exc: BaseException,
    ) -> MutationProbeAttempt:
        """Record a mid-probe exception while keeping the consumed budget slot spent."""
        err_msg = f"{type(exc).__name__}: {exc}"
        attempt = MutationProbeAttempt(
            trigger=decision.trigger,
            allowed=True,
            executed=True,
            budget_consumed=True,
            reason_code="probe_error",
            reason=f"Probe failed during execution ({err_msg}); budget slot remains consumed.",
            requested_max_mutants=decision.requested_max_mutants,
            effective_max_mutants=decision.effective_max_mutants,
            actual_mutants_tested=0,
            candidate_code_sha256=decision.candidate_code_sha256,
            score_pct=None,
            score_status="error",
            error=err_msg,
        )
        self.attempts.append(attempt)
        return attempt

    def get_bound_probe_result(
        self,
        code: Optional[str],
    ) -> Tuple[Optional[Any], Optional[str]]:
        """Return (probe_result, sha256) strictly bound to `code`, or (None, None) if unprobed."""
        sha = code_sha256(code)
        if sha is None or sha not in self._probe_results_by_sha:
            return None, None
        return self._probe_results_by_sha[sha], sha

    def get_bound_score(
        self,
        code: Optional[str],
    ) -> Tuple[Optional[float], Optional[str]]:
        """Return (dev_mutation_score_pct, sha256) strictly bound to `code`, else (None, None)."""
        res, sha = self.get_bound_probe_result(code)
        if res is None:
            return None, None
        return getattr(res, "dev_mutation_score_pct", None), sha

    def has_probed_code(self, code: Optional[str]) -> bool:
        sha = code_sha256(code)
        return sha is not None and sha in self._probed_code_digests

    def history_dicts(self) -> List[Dict[str, Any]]:
        return [a.to_dict() for a in self.attempts]


@dataclasses.dataclass(frozen=True)
class TurnDecision:
    """Pure turn-level control decision produced by AgentPolicy (no I/O or model calls)."""

    kind: str
    recorded_action: str = ""
    observation: str = ""
    args_summary: Dict[str, Any] = dataclasses.field(default_factory=dict)
    parse_error: Optional[str] = None
    tool_action: str = ""
    tool_args: Dict[str, Any] = dataclasses.field(default_factory=dict)
    uncovered_lines: Tuple[int, ...] = ()
    coverage_pct: Optional[float] = None
    coverage_scope: str = "file"
    coverage_target_pct: Optional[float] = None
    finish_reason: Optional[str] = None
    finish_summary: str = ""
    probe_decision: Optional[MutationProbeDecision] = None
    probe_result: Optional[Any] = None


class AgentPolicy:
    """Pure turn-level decision engine for the ReAct KUnit Agent loop (S3B).

    Responsible for:
    - Handling protocol parse errors
    - Enforcing all finish guardrails (auto-eval pending code, zero-eval rejection,
      one-time Stage 1 coverage nudge, and unified Stage 2 mutation probe gate)
    - Routing normal tool calls and post-loop final safeguard checks
    Never calls an LLM, filesystem, subprocess, or QEMU directly.
    """

    def decide_turn(self, state: AgentState, parsed: ParsedAction) -> TurnDecision:
        """Choose the immediate next action for one parsed LLM turn."""
        if parsed.parse_error:
            return TurnDecision(
                kind="parse_error",
                recorded_action="parse_error",
                observation=f"FORMAT ERROR: {parsed.parse_error}",
                args_summary={},
                parse_error=parsed.parse_error,
            )

        if parsed.action == "finish":
            # Guardrail 1: evaluate pending written code before evaluating finish eligibility
            if state.unevaluated_code_pending and state.latest_code:
                return TurnDecision(kind="auto_eval_before_finish")
            return self.decide_finish(state, parsed)

        return TurnDecision(
            kind="tool_call",
            recorded_action=parsed.action,
            tool_action=parsed.action,
            tool_args=dict(parsed.args),
        )

    def decide_after_auto_eval(
        self,
        state: AgentState,
        parsed: ParsedAction,
        eval_res: ToolExecutionResult,
    ) -> TurnDecision:
        """Decide whether to reject or continue finish checks after Guardrail 1 auto-eval."""
        if (
            eval_res.eval_result is not None
            and not eval_res.eval_result.kunit_passed
            and state.remaining_turns > 0
        ):
            obs = (
                "FINISH REJECTED: Your latest test was automatically evaluated and FAILED. "
                f"Fix the errors before calling finish.\n{eval_res.observation}"
            )
            return TurnDecision(
                kind="reject_finish",
                recorded_action="finish_rejected_auto_eval",
                args_summary={},
                observation=obs,
            )
        return self.decide_finish(state, parsed)

    def decide_finish(self, state: AgentState, parsed: ParsedAction) -> TurnDecision:
        """Evaluate Guardrails 2, 3, and 4 when the Agent requests `finish`."""
        # Guardrail 2: NEVER allow finish when zero tests have been evaluated
        if state.eval_count == 0:
            obs = (
                "FINISH REJECTED: You have NOT evaluated any KUnit test yet (eval_count=0). "
                "Do NOT hallucinate or assume tests were already run! "
                "You MUST output ONLY ONE action now: call `write_and_run_test` with `\"args\": {}` "
                "followed immediately by your complete ```c ... ``` KUnit test code."
            )
            return TurnDecision(
                kind="reject_finish",
                recorded_action="finish_rejected_no_eval",
                args_summary=dict(parsed.args),
                observation=obs,
            )

        # Guardrail 3: One-time Stage 1 coverage boost nudge (function-scoped when available)
        best_so_far = state.best_eval
        remaining = state.remaining_turns
        needs_cov_boost, best_cov_pct, best_uncovered, cov_scope = needs_stage1_coverage_boost(
            best_so_far, state.coverage_target_pct
        )
        if (
            state.coverage_nudge_count < 1
            and remaining >= 2
            and best_so_far is not None
            and assess_control_eval(best_so_far).valid
            and needs_cov_boost
        ):
            return TurnDecision(
                kind="reject_finish_low_coverage",
                recorded_action="finish_rejected_low_coverage",
                args_summary={"line_coverage_pct": best_cov_pct},
                uncovered_lines=tuple(best_uncovered),
                coverage_pct=best_cov_pct,
                coverage_scope=cov_scope,
                coverage_target_pct=state.coverage_target_pct,
            )

        # Guardrail 4: Delegate to the unified Stage 2 Dev mutation probe entry point
        return TurnDecision(kind="auto_probe_before_finish")

    def decide_after_auto_probe(
        self,
        state: AgentState,
        parsed: ParsedAction,
        probe_decision: MutationProbeDecision,
        probe_res: Optional[Any],
    ) -> TurnDecision:
        """Decide whether surviving Dev mutants reject finish or whether to accept finish."""
        if probe_decision.allowed and probe_res is not None and probe_res.mutants_survived > 0:
            best_so_far = state.best_eval
            assert best_so_far is not None
            valid_cnt = probe_res.mutants_killed + probe_res.mutants_survived
            score_str = format_score_pct(probe_res.dev_mutation_score_pct)
            excluded_note = ""
            if probe_res.mutants_uncompilable or probe_res.mutants_inconclusive:
                excluded_note = (
                    f" (excluded: {probe_res.mutants_uncompilable} uncompilable, "
                    f"{probe_res.mutants_inconclusive} inconclusive)"
                )
            survivors_json = json.dumps(
                probe_res.surviving_mutants, indent=2, ensure_ascii=False
            )
            obs = (
                f"MUTATION HARDENING OPPORTUNITY (Stage 2, probe {state.mutation_probes_used}/{state.max_mutation_probes}): "
                f"Your suite passed ({best_so_far.tests_passed}/{best_so_far.tests_run}), "
                f"killing {probe_res.mutants_killed}/{valid_cnt} "
                f"valid dev-partition mutants ({score_str}){excluded_note}, "
                f"but {probe_res.mutants_survived} realistic driver fault(s) SURVIVED undetected!\n"
                "Keep ALL existing passing tests and add strong, exact assertions (especially boundary values "
                "`limit - 1 / limit / limit + 1`, exact negative errnos, and exact register bits) via "
                f"`write_and_run_test` so these faults fail the test suite while the real driver still passes 100%:\n"
                f"{survivors_json}"
            )
            return TurnDecision(
                kind="reject_finish",
                recorded_action="finish_rejected_surviving_mutants",
                args_summary={
                    "dev_mutation_score_pct": probe_res.dev_mutation_score_pct,
                    "survived": probe_res.mutants_survived,
                    "killed": probe_res.mutants_killed,
                    "valid": valid_cnt,
                    "uncompilable": probe_res.mutants_uncompilable,
                    "inconclusive": probe_res.mutants_inconclusive,
                },
                observation=obs,
                probe_decision=probe_decision,
                probe_result=probe_res,
            )

        summary = str(parsed.args.get("summary", "Agent finished."))
        return TurnDecision(
            kind="accept_finish",
            recorded_action="finish",
            args_summary={"summary": summary},
            observation="Finished.",
            finish_reason="agent_finished",
            finish_summary=summary,
            probe_decision=probe_decision,
            probe_result=probe_res,
        )

    def format_low_coverage_observation(
        self,
        state: AgentState,
        decision: TurnDecision,
        preview_chunks: List[str],
    ) -> str:
        """Format the Guardrail 3 coverage boost prompt using workspace-provided source chunks."""
        best_so_far = state.best_eval
        assert best_so_far is not None
        best_uncovered = list(decision.uncovered_lines)
        preview_block = (
            "\n\nUncovered source preview:\n" + "\n\n".join(preview_chunks)
            if preview_chunks
            else f"\nUncovered lines sample: {best_uncovered[:40]}"
        )
        cov_label = (
            "target-function line coverage"
            if decision.coverage_scope == "target_function"
            else "line coverage"
        )
        target_pct = (
            decision.coverage_target_pct
            if decision.coverage_target_pct is not None
            else state.coverage_target_pct
        )
        return (
            f"COVERAGE BOOST OPPORTUNITY: Your current suite passes ({best_so_far.tests_passed}/{best_so_far.tests_run}), "
            f"but {cov_label} is {decision.coverage_pct}% (below {target_pct}%) and you still have "
            f"{state.remaining_turns} turns remaining. Keep all existing passing tests and add targeted test cases covering the "
            f"uncovered branches/error paths below using `write_and_run_test`.{preview_block}"
        )

    def should_run_final_safeguard(self, state: AgentState) -> bool:
        """Return True if the loop ended with written candidate code never evaluated yet."""
        return bool(state.unevaluated_code_pending and state.latest_code)
