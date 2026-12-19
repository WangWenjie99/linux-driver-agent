"""Pure Agent runtime state, structured tool/turn events, and state reducers (S3B).

Design invariants:
- Pure Python stdlib only: no filesystem I/O, no subprocesses, no LLM or QEMU calls.
- Single writable source of truth for per-run Agent state: turn counters, pending-evaluation
  flag, latest/best candidates, shared mutation-probe budget state, token accounting, and
  termination status.
- Tool actions report structured outcomes (`ToolExecutionResult`) instead of forcing callers
  to inspect English observation prefixes.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


TOOL_MAX_MUTANTS_HARD_CAP = 5
AUTO_PROBE_MIN_REMAINING_TURNS = 2
VALID_PROBE_TRIGGERS: Tuple[str, ...] = ("explicit_tool", "auto_finish")

# Sentinel distinguishing an omitted argument from explicit None or 0
UNSET: Any = object()


def code_sha256(code: Optional[str]) -> Optional[str]:
    """Return canonical SHA-256 hex digest for non-empty candidate C code, else None."""
    if not code:
        return None
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class MutationProbeBudgetConfig:
    """Immutable configuration governing both explicit and automatic Dev mutation probing."""

    enabled: bool = False
    max_probes: int = 2
    max_mutants_per_probe: int = 3
    tool_hard_cap: int = TOOL_MAX_MUTANTS_HARD_CAP
    coverage_target_pct: float = 75.0
    min_remaining_turns_for_auto: int = AUTO_PROBE_MIN_REMAINING_TURNS


@dataclasses.dataclass(frozen=True)
class MutationProbeDecision:
    """Structured gating decision returned by MutationProbeController.evaluate_request."""

    allowed: bool
    trigger: str
    reason_code: str
    reason: str
    requested_max_mutants: Any = None
    requested_was_specified: bool = False
    effective_max_mutants: int = 0
    candidate_code_sha256: Optional[str] = None
    effective_coverage_pct: Optional[float] = None
    uncovered_lines: Tuple[int, ...] = ()
    coverage_scope: str = "file"
    probes_used: int = 0
    max_probes: int = 0


@dataclasses.dataclass(frozen=True)
class MutationProbeAttempt:
    """Audit record for every mutation probe request (both rejected and executed)."""

    trigger: str
    allowed: bool
    executed: bool
    budget_consumed: bool
    reason_code: str
    reason: str
    requested_max_mutants: Any
    effective_max_mutants: int
    actual_mutants_tested: int = 0
    candidate_code_sha256: Optional[str] = None
    score_pct: Optional[float] = None
    score_status: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ProbeBudgetState:
    """Single writable holder for Dev mutation probe budget, dedup, and audit history."""

    config: MutationProbeBudgetConfig = dataclasses.field(
        default_factory=MutationProbeBudgetConfig
    )
    probes_used: int = 0
    latest_probe_result: Optional[Any] = None
    latest_probed_code_sha256: Optional[str] = None
    last_probed_code: Optional[str] = None
    probed_code_digests: Set[str] = dataclasses.field(default_factory=set)
    probe_results_by_sha: Dict[str, Any] = dataclasses.field(default_factory=dict)
    attempts: List[MutationProbeAttempt] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class ToolExecutionResult:
    """Structured outcome of executing one workspace tool action."""

    action: str
    ok: bool
    observation: str
    wrote_candidate: bool = False
    ran_evaluation: bool = False
    eval_result: Optional[Any] = None
    candidate_code: Optional[str] = None
    ran_mutation_probe: bool = False
    probe_decision: Optional[MutationProbeDecision] = None
    probe_result: Optional[Any] = None
    error_code: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class TurnEvent:
    """Structured outcome of applying one turn decision in the Agent loop."""

    kind: str  # "parse_error" | "reject_finish" | "reject_finish_low_coverage" | "accept_finish" | "tool_call"
    recorded_action: str
    observation: str
    args_summary: Dict[str, Any] = dataclasses.field(default_factory=dict)
    parse_error: Optional[str] = None
    tool_result: Optional[ToolExecutionResult] = None
    probe_decision: Optional[MutationProbeDecision] = None
    probe_result: Optional[Any] = None
    increment_coverage_nudge: bool = False
    finish_reason: Optional[str] = None
    finish_summary: str = ""
    coverage_pct: Optional[float] = None
    coverage_target_pct: Optional[float] = None


@dataclasses.dataclass
class AgentState:
    """Single writable source of truth for one multi-turn Agent task execution."""

    max_turns: int = 12
    turn: int = 0
    unevaluated_code_pending: bool = False
    coverage_nudge_count: int = 0
    latest_code: Optional[str] = None
    latest_eval: Optional[Any] = None
    best_code: Optional[str] = None
    best_eval: Optional[Any] = None
    eval_count: int = 0
    total_tokens: int = 0
    token_usage_known: bool = True
    unknown_token_turns: int = 0
    used_model: str = "unknown"
    used_backend: str = ""
    finished: bool = False
    finish_reason: str = "max_turns_reached"
    probe_state: ProbeBudgetState = dataclasses.field(default_factory=ProbeBudgetState)

    @property
    def remaining_turns(self) -> int:
        return max(0, self.max_turns - self.turn)

    @property
    def coverage_target_pct(self) -> float:
        return self.probe_state.config.coverage_target_pct

    @coverage_target_pct.setter
    def coverage_target_pct(self, value: float) -> None:
        self.probe_state.config = dataclasses.replace(
            self.probe_state.config, coverage_target_pct=float(value)
        )

    @property
    def mutation_probes_used(self) -> int:
        return self.probe_state.probes_used

    @property
    def max_mutation_probes(self) -> int:
        return self.probe_state.config.max_probes

    @property
    def last_probed_code(self) -> Optional[str]:
        return self.probe_state.last_probed_code

    @last_probed_code.setter
    def last_probed_code(self, value: Optional[str]) -> None:
        self.probe_state.last_probed_code = value

    @property
    def latest_mutation_probe(self) -> Optional[Any]:
        return self.probe_state.latest_probe_result

    @property
    def last_probed_code_sha256(self) -> Optional[str]:
        return self.probe_state.latest_probed_code_sha256


def begin_turn(state: AgentState, turn: int) -> AgentState:
    """Advance turn counter at the start of a loop iteration."""
    state.turn = int(turn)
    return state


def record_llm_reply(
    state: AgentState,
    *,
    model: str,
    backend: str,
    total_tokens: int,
    usage_known: bool = True,
) -> AgentState:
    """Update token accounting and observed model/backend metadata after an LLM call."""
    if usage_known:
        state.total_tokens += int(total_tokens or 0)
    else:
        state.token_usage_known = False
        state.unknown_token_turns += 1
    state.used_model = model
    state.used_backend = backend
    return state


def reduce_tool_result(
    state: AgentState,
    tool_result: ToolExecutionResult,
    *,
    should_replace_best: Callable[[Any, Any], bool],
) -> AgentState:
    """Apply a structured ToolExecutionResult to the single writable AgentState."""
    if tool_result.wrote_candidate and tool_result.candidate_code is not None:
        state.latest_code = tool_result.candidate_code
        if not tool_result.ran_evaluation:
            state.unevaluated_code_pending = True

    if tool_result.ran_evaluation:
        state.eval_count += 1
        state.latest_eval = tool_result.eval_result
        state.unevaluated_code_pending = False
        if tool_result.eval_result is not None and should_replace_best(
            state.best_eval, tool_result.eval_result
        ):
            state.best_eval = tool_result.eval_result
            state.best_code = (
                tool_result.candidate_code
                if tool_result.candidate_code is not None
                else state.latest_code
            )

    return state


def reduce_event(
    state: AgentState,
    event: TurnEvent,
    *,
    should_replace_best: Callable[[Any, Any], bool],
) -> AgentState:
    """Reduce a structured TurnEvent into the single writable AgentState."""
    if event.tool_result is not None:
        reduce_tool_result(
            state,
            event.tool_result,
            should_replace_best=should_replace_best,
        )

    if event.increment_coverage_nudge:
        state.coverage_nudge_count += 1

    if event.kind == "accept_finish":
        state.finished = True
        state.finish_reason = event.finish_reason or "agent_finished"

    return state
