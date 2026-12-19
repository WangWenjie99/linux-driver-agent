"""Model-facing conversation context management, turn hints, and history compaction (S3B).

Design invariants:
- Pure Python logic (no filesystem I/O, no subprocesses, no LLM or QEMU calls).
- Manages ONLY the live model-facing `messages` list (superseding earlier C drafts,
  attaching turn-budget hints, and folding bulky historical read_file/search_code outputs
  while preserving message[0], the target driver file, and recent turns).
- NEVER mutates or pollutes `TurnRecord` or `TrajectoryRecorder` history.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

from src.agent.state import AgentState, TurnEvent


SUPERSEDED_CODE_PLACEHOLDER = "(Earlier candidate C code superseded by a newer test version.)"


def compact_old_tool_observations(
    messages: List[Dict[str, str]],
    keep_recent_messages: int = 4,
    min_chars: int = 6000,
    exempt_path: Optional[str] = None,
) -> int:
    """Fold bulky historical read_file/search_code observations so 7B/14B models stay within VRAM/context.

    Always preserves message[0] (the initial task prompt), any read of `exempt_path`
    (typically `task.target_file`), and the most recent turns untouched.
    Returns the number of compacted messages.
    """
    compacted = 0
    cutoff = len(messages) - keep_recent_messages
    for idx in range(1, max(1, cutoff)):
        msg = messages[idx]
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if len(content) < min_chars:
            continue
        if not (
            content.startswith("Tool result (read_file):")
            or content.startswith("Tool result (search_code):")
        ):
            continue
        if exempt_path and f"=== {exempt_path} " in content[:220]:
            continue
        if "[compacted earlier tool output" in content:
            continue
        lines = content.splitlines()
        head = "\n".join(lines[:4])
        tail = "\n".join(lines[-2:]) if len(lines) > 8 else ""
        msg["content"] = (
            f"{head}\n... [compacted earlier tool output: {len(lines)} lines, {len(content)} chars — "
            f"re-read if needed] ...\n{tail}"
        ).strip()
        compacted += 1
    return compacted


def supersede_earlier_write_turns(messages: List[Dict[str, str]]) -> int:
    """Replace earlier assistant C drafts in `messages` so only the latest candidate stays in full."""
    replaced = 0
    for prev in messages:
        content = prev.get("content", "")
        if (
            prev.get("role") == "assistant"
            and ('"write_test_file"' in content or '"write_and_run_test"' in content)
            and "```c" in content
        ):
            prev["content"] = SUPERSEDED_CODE_PLACEHOLDER
            replaced += 1
    return replaced


def build_turn_hint(state: AgentState, action: str) -> str:
    """Build the turn-remaining hint appended to model-facing tool observations."""
    remaining = state.remaining_turns
    turn_hint = f"\n\n[Turns remaining: {remaining}]"
    if remaining == 1 and state.unevaluated_code_pending:
        turn_hint += " You have 1 turn left — call `run_kunit_and_parse` now to evaluate your code!"
    elif (
        state.eval_count == 0
        and remaining <= max(3, state.max_turns // 2)
        and action in ("read_file", "search_code")
    ):
        turn_hint += (
            " Reminder: you have not written a test yet — call `write_and_run_test` on your next turn "
            "so you have turns left to repair any errors and boost coverage!"
        )
    return turn_hint


@dataclasses.dataclass(frozen=True)
class ContextUpdateResult:
    """Structured summary of how one turn updated the model-facing conversation context."""

    user_feedback_sent: str
    compacted_now: int = 0
    superseded_now: int = 0
    message_count_after: int = 0


class AgentContext:
    """Manages model-facing request assembly, turn hints, and history compaction."""

    def __init__(
        self,
        *,
        system_prompt: str,
        initial_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 16384,
        compact_context: bool = True,
        exempt_path: Optional[str] = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.initial_prompt = initial_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.compact_context = compact_context
        self.exempt_path = exempt_path
        self._messages: List[Dict[str, str]] = [{"role": "user", "content": initial_prompt}]
        self.compacted_count: int = 0
        self.superseded_code_count: int = 0
        self.request_history: List[List[Dict[str, str]]] = []

    @property
    def messages(self) -> List[Dict[str, str]]:
        return self._messages

    def snapshot_messages(self) -> List[Dict[str, str]]:
        """Return an isolated copy of the current model-facing messages list."""
        return [dict(m) for m in self._messages]

    def request(self, state: Optional[AgentState] = None) -> Dict[str, Any]:
        """Build kwargs for `llm.generate(...)` and record an immutable snapshot of sent messages."""
        del state  # Reserved for future state-conditioned request parameters
        snap = self.snapshot_messages()
        self.request_history.append([dict(m) for m in snap])
        return {
            "system_prompt": self.system_prompt,
            "messages": snap,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def update(
        self,
        state: AgentState,
        event: TurnEvent,
        *,
        clean_turn_text: str,
    ) -> ContextUpdateResult:
        """Append one turn's assistant + user messages and apply compaction/superseding in context only."""
        if event.kind == "accept_finish":
            return ContextUpdateResult(
                user_feedback_sent="",
                compacted_now=0,
                superseded_now=0,
                message_count_after=len(self._messages),
            )

        if event.kind == "parse_error":
            self._messages.append({"role": "assistant", "content": clean_turn_text})
            self._messages.append({"role": "user", "content": event.observation})
            return ContextUpdateResult(
                user_feedback_sent=event.observation,
                compacted_now=0,
                superseded_now=0,
                message_count_after=len(self._messages),
            )

        if event.kind in ("reject_finish", "reject_finish_low_coverage"):
            user_msg = f"{event.observation}\n\n[Turns remaining: {state.remaining_turns}]"
            self._messages.append({"role": "assistant", "content": clean_turn_text})
            self._messages.append({"role": "user", "content": user_msg})
            return ContextUpdateResult(
                user_feedback_sent=user_msg,
                compacted_now=0,
                superseded_now=0,
                message_count_after=len(self._messages),
            )

        if event.kind == "tool_call":
            superseded_now = 0
            if event.recorded_action in ("write_test_file", "write_and_run_test"):
                superseded_now = supersede_earlier_write_turns(self._messages)
                self.superseded_code_count += superseded_now

            self._messages.append({"role": "assistant", "content": clean_turn_text})
            turn_hint = build_turn_hint(state, event.recorded_action)
            user_msg = f"Tool result ({event.recorded_action}):\n{event.observation}{turn_hint}"
            self._messages.append({"role": "user", "content": user_msg})

            compacted_now = 0
            if self.compact_context:
                compacted_now = compact_old_tool_observations(
                    self._messages,
                    exempt_path=self.exempt_path,
                )
                self.compacted_count += compacted_now

            return ContextUpdateResult(
                user_feedback_sent=user_msg,
                compacted_now=compacted_now,
                superseded_now=superseded_now,
                message_count_after=len(self._messages),
            )

        raise ValueError(f"Unsupported TurnEvent kind: {event.kind!r}")
