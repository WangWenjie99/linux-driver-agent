"""Unified Agent trajectory recording, serialization, and training-sample export (S3B).

Design invariants:
- Single unified constructor (`TrajectoryRecorder.append`) for every LLM turn record
  (one TurnRecord per model invocation).
- Preserves legacy `to_dict`, `from_dict`, and `to_chat_messages` contracts while cleanly
  separating:
    1. original raw model output (`model_raw_output`)
    2. protocol-cleaned output (`cleaned_output`, mirrored to legacy `raw_output`)
    3. actual model-facing context messages (`final_context_messages` & `user_feedback_sent`)
    4. training-filtered export (`to_chat_messages` & `export_training_sample`, explicitly
       flagging when training export is NOT an exact per-request replay).
- NEVER infers or recomputes candidate scores; records only values already decided by state/policy.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

from src.agent.protocol import ParsedAction
from src.agent.state import AgentState, TurnEvent
from src.core import EvalResult


def summarize_action_args(action: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize tool arguments for compact trajectory logging without duplicating full C source."""
    if action in ("write_test_file", "write_and_run_test"):
        code = str(args.get("code", ""))
        return {"code_lines": len(code.splitlines()), "code_chars": len(code)}
    return dict(args)


@dataclasses.dataclass
class TurnRecord:
    turn: int
    thought: str
    action: str
    args_summary: Dict[str, Any]
    observation: str
    llm_latency_seconds: float = 0.0
    total_tokens: int = 0
    token_usage_known: bool = True
    parse_error: Optional[str] = None
    raw_output_preview: str = ""
    raw_output: str = ""
    reasoning_text: str = ""
    model_raw_output: str = ""
    cleaned_output: str = ""
    user_feedback_sent: str = ""
    sent_message_count: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TurnRecord":
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclasses.dataclass
class TaskRunResult:
    mode: str  # "baseline" or "agent"
    task_id: str
    tier: str
    target_file: str
    backend: str
    model: str
    turns_used: int
    eval_calls: int
    wall_seconds: float
    total_tokens: int
    eval_result: EvalResult
    final_code: str = ""
    finish_reason: str = ""
    trajectory: List[TurnRecord] = dataclasses.field(default_factory=list)
    system_prompt: str = ""
    initial_user_prompt: str = ""
    mutation_probes_used: int = 0
    dev_mutation_score_pct: Optional[float] = None
    requested_model: Optional[str] = None
    dev_mutation_score_code_sha256: Optional[str] = None
    final_code_sha256: Optional[str] = None
    mutation_probe_history: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    final_context_messages: List[Dict[str, str]] = dataclasses.field(default_factory=list)
    context_compaction_count: int = 0
    context_superseded_code_count: int = 0
    token_usage_known: bool = True

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["eval_result"] = self.eval_result.to_dict()
        return d

    def to_chat_messages(self, include_parse_errors: bool = False) -> List[Dict[str, str]]:
        """Reconstruct lossless ChatML message list for SFT/DPO trajectory curation.

        Note: This training-oriented export is NOT guaranteed to be an exact replay of the
        per-turn messages sent to the model (e.g., parse errors may be filtered, historical
        context compaction/superseding is excluded, turn hints are omitted, and observations
        are normalized). Call `export_training_sample()` when explicit replay-divergence
        metadata is required.
        """
        msgs: List[Dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        if self.initial_user_prompt:
            msgs.append({"role": "user", "content": self.initial_user_prompt})
        for tr in self.trajectory:
            if not include_parse_errors and tr.parse_error:
                continue
            assistant_text = tr.cleaned_output or tr.raw_output or tr.raw_output_preview
            if assistant_text:
                msgs.append({"role": "assistant", "content": assistant_text})
            if tr.action != "finish" and tr.observation:
                msgs.append(
                    {"role": "user", "content": f"Tool result ({tr.action}):\n{tr.observation}"}
                )
        return msgs

    def export_training_sample(self, include_parse_errors: bool = False) -> Dict[str, Any]:
        """Export filtered SFT/DPO training messages with explicit replay-divergence flags."""
        messages = self.to_chat_messages(include_parse_errors=include_parse_errors)
        differences: List[str] = []

        def _add_diff(code: str) -> None:
            if code not in differences:
                differences.append(code)

        parse_errors_excluded = 0
        turns_included = 0
        has_request_provenance = bool(self.final_context_messages) or any(
            bool(tr.model_raw_output or tr.user_feedback_sent or tr.sent_message_count)
            for tr in self.trajectory
        )

        if self.trajectory and not has_request_provenance:
            _add_diff("model_request_history_unrecorded")

        if self.context_compaction_count > 0:
            _add_diff("context_compacted_during_run")
        if self.context_superseded_code_count > 0:
            _add_diff("earlier_code_superseded_during_run")

        for tr in self.trajectory:
            if not include_parse_errors and tr.parse_error:
                parse_errors_excluded += 1
                _add_diff("parse_errors_filtered")
                continue

            turns_included += 1
            assistant_text = tr.cleaned_output or tr.raw_output or tr.raw_output_preview
            if tr.model_raw_output and tr.model_raw_output != assistant_text:
                _add_diff("raw_output_cleaned_for_training")

            if tr.action != "finish" and tr.observation:
                exported_user = f"Tool result ({tr.action}):\n{tr.observation}"
                if self.mode == "baseline" and not tr.user_feedback_sent:
                    _add_diff("synthetic_post_eval_observation_appended")
                elif tr.user_feedback_sent and tr.user_feedback_sent != exported_user:
                    if "[Turns remaining:" in tr.user_feedback_sent:
                        _add_diff("turn_hints_omitted")
                    if not tr.user_feedback_sent.startswith(f"Tool result ({tr.action}):"):
                        _add_diff("observation_wrapper_normalized")
                    elif "[Turns remaining:" not in tr.user_feedback_sent:
                        _add_diff("user_feedback_reformatted")

        return {
            "messages": messages,
            "exact_request_replay": len(differences) == 0,
            "differences_from_model_requests": differences,
            "include_parse_errors": include_parse_errors,
            "turns_total": len(self.trajectory),
            "turns_included": turns_included,
            "parse_error_turns_excluded": parse_errors_excluded,
            "context_compaction_count": self.context_compaction_count,
            "context_superseded_code_count": self.context_superseded_code_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskRunResult":
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        raw_eval = filtered.get("eval_result")
        if isinstance(raw_eval, dict):
            filtered["eval_result"] = EvalResult.from_dict(raw_eval)
        raw_traj = filtered.get("trajectory") or []
        filtered["trajectory"] = [
            TurnRecord.from_dict(item) if isinstance(item, dict) else item
            for item in raw_traj
        ]
        raw_ctx = filtered.get("final_context_messages")
        if isinstance(raw_ctx, list):
            filtered["final_context_messages"] = [
                dict(item) for item in raw_ctx if isinstance(item, dict)
            ]
        return cls(**filtered)


class TrajectoryRecorder:
    """Unified builder for TurnRecords and final TaskRunResult without score inference."""

    def __init__(self, *, system_prompt: str, initial_user_prompt: str) -> None:
        self.system_prompt = system_prompt
        self.initial_user_prompt = initial_user_prompt
        self.records: List[TurnRecord] = []

    def append(
        self,
        *,
        turn: int,
        reply: Any,
        parsed: ParsedAction,
        clean_turn_text: str,
        reasoning_text: str,
        event: TurnEvent,
        user_feedback_sent: str = "",
        sent_message_count: int = 0,
    ) -> TurnRecord:
        """Create and store one TurnRecord corresponding to a single LLM invocation."""
        raw_text = str(getattr(reply, "text", "") or "")
        usage_known = bool(getattr(reply, "usage_known", True))
        record = TurnRecord(
            turn=turn,
            thought=parsed.thought,
            action=event.recorded_action,
            args_summary=dict(event.args_summary),
            observation=event.observation,
            llm_latency_seconds=float(getattr(reply, "latency_seconds", 0.0) or 0.0),
            total_tokens=int(getattr(reply, "total_tokens", 0) or 0) if usage_known else 0,
            token_usage_known=usage_known,
            parse_error=event.parse_error,
            raw_output_preview=raw_text[:500],
            raw_output=clean_turn_text,
            reasoning_text=reasoning_text,
            model_raw_output=raw_text,
            cleaned_output=clean_turn_text,
            user_feedback_sent=user_feedback_sent,
            sent_message_count=sent_message_count,
        )
        self.records.append(record)
        return record

    def build_result(
        self,
        *,
        mode: str,
        task_id: str,
        tier: str,
        target_file: str,
        state: AgentState,
        eval_result: EvalResult,
        final_code: str,
        final_code_sha256: Optional[str],
        wall_seconds: float,
        requested_model: Optional[str],
        dev_mutation_score_pct: Optional[float],
        dev_mutation_score_code_sha256: Optional[str],
        mutation_probe_history: List[Dict[str, Any]],
        final_context_messages: List[Dict[str, str]],
        context_compaction_count: int = 0,
        context_superseded_code_count: int = 0,
    ) -> TaskRunResult:
        """Assemble the final TaskRunResult using pre-selected state/policy outputs."""
        return TaskRunResult(
            mode=mode,
            task_id=task_id,
            tier=tier,
            target_file=target_file,
            backend=state.used_backend,
            model=state.used_model,
            requested_model=requested_model,
            turns_used=len(self.records),
            eval_calls=state.eval_count,
            wall_seconds=wall_seconds,
            total_tokens=state.total_tokens,
            eval_result=eval_result,
            final_code=final_code,
            finish_reason=state.finish_reason,
            trajectory=list(self.records),
            system_prompt=self.system_prompt,
            initial_user_prompt=self.initial_user_prompt,
            mutation_probes_used=state.mutation_probes_used,
            dev_mutation_score_pct=dev_mutation_score_pct,
            dev_mutation_score_code_sha256=dev_mutation_score_code_sha256,
            final_code_sha256=final_code_sha256,
            mutation_probe_history=list(mutation_probe_history),
            final_context_messages=[dict(m) for m in final_context_messages],
            context_compaction_count=context_compaction_count,
            context_superseded_code_count=context_superseded_code_count,
            token_usage_known=state.token_usage_known,
        )
