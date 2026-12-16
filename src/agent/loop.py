"""Core Baseline (single-shot) and ReAct Agent (multi-turn self-repair) runners."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.agent.llm_client import BaseLLMClient, LLMResponse
from src.agent.protocol import (
    extract_c_code_block,
    parse_agent_output,
    strip_hallucinated_continuation,
    strip_reasoning_tags,
)
from src.benchmark.evaluate_kunit import EvalResult, evaluate_candidate
from src.benchmark.mutation_eval import MutantEvalFn
from src.benchmark.tasks import KUnitTask
from src.prompts.kunit_prompts import (
    BASELINE_SYSTEM_PROMPT,
    build_agent_initial_prompt,
    build_baseline_prompt,
    get_agent_system_prompt,
)
from src.tools.kernel_tools import (
    EvaluatorFn,
    KernelToolBox,
    build_uncovered_source_preview,
)


@dataclasses.dataclass
class TurnRecord:
    turn: int
    thought: str
    action: str
    args_summary: Dict[str, Any]
    observation: str
    llm_latency_seconds: float = 0.0
    total_tokens: int = 0
    parse_error: Optional[str] = None
    raw_output_preview: str = ""
    raw_output: str = ""
    reasoning_text: str = ""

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

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["eval_result"] = self.eval_result.to_dict()
        return d

    def to_chat_messages(self, include_parse_errors: bool = False) -> List[Dict[str, str]]:
        """Reconstruct lossless ChatML message list for SFT/DPO trajectory curation."""
        msgs: List[Dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        if self.initial_user_prompt:
            msgs.append({"role": "user", "content": self.initial_user_prompt})
        for tr in self.trajectory:
            if not include_parse_errors and tr.parse_error:
                continue
            assistant_text = tr.raw_output or tr.raw_output_preview
            if assistant_text:
                msgs.append({"role": "assistant", "content": assistant_text})
            if tr.action != "finish" and tr.observation:
                msgs.append(
                    {"role": "user", "content": f"Tool result ({tr.action}):\n{tr.observation}"}
                )
        return msgs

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
        return cls(**filtered)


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


def _summarize_args(action: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if action in ("write_test_file", "write_and_run_test"):
        code = str(args.get("code", ""))
        return {"code_lines": len(code.splitlines()), "code_chars": len(code)}
    return dict(args)


def run_baseline_on_task(
    task: KUnitTask,
    llm: BaseLLMClient,
    kernel_dir: Path,
    build_dir: Path,
    output_test_path: Path,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    evaluator_fn: Optional[EvaluatorFn] = None,
) -> TaskRunResult:
    """Single-shot Baseline: give LLM source once, extract C code, evaluate with zero retries."""
    t0 = time.monotonic()
    prompt = build_baseline_prompt(task, Path(kernel_dir))
    resp: LLMResponse = llm.generate(
        system_prompt=BASELINE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=16384,
    )
    code = extract_c_code_block(resp.text) or ""

    output_test_path.parent.mkdir(parents=True, exist_ok=True)
    output_test_path.write_text(code, encoding="utf-8")

    if not code.strip():
        eval_res = EvalResult(
            task_id=task.task_id,
            target_file=task.target_file,
            compiled=False,
            kunit_passed=False,
            notes=["Baseline LLM response did not contain a valid C code block."],
        )
        finish_reason = "no_code_extracted"
    else:
        if evaluator_fn is not None:
            eval_res = evaluator_fn(task, code)
        else:
            eval_res = evaluate_candidate(
                task=task,
                test_code=code,
                kernel_dir=Path(kernel_dir),
                build_dir=Path(build_dir),
                jobs=jobs,
                timeout_sec=timeout_sec,
            )
        finish_reason = "completed"

    return TaskRunResult(
        mode="baseline",
        task_id=task.task_id,
        tier=task.tier,
        target_file=task.target_file,
        backend=resp.backend,
        model=resp.model,
        turns_used=1,
        eval_calls=1 if code.strip() else 0,
        wall_seconds=round(time.monotonic() - t0, 2),
        total_tokens=resp.total_tokens,
        eval_result=eval_res,
        final_code=code,
        finish_reason=finish_reason,
        system_prompt=BASELINE_SYSTEM_PROMPT,
        initial_user_prompt=prompt,
        trajectory=[
            TurnRecord(
                turn=1,
                thought="Single-shot baseline generation",
                action="write_and_eval",
                args_summary={"code_lines": len(code.splitlines())},
                observation=f"compiled={eval_res.compiled}, passed={eval_res.kunit_passed}, line_cov={eval_res.line_coverage_pct}%",
                llm_latency_seconds=resp.latency_seconds,
                total_tokens=resp.total_tokens,
                raw_output_preview=resp.text[:500],
                raw_output=resp.text,
                reasoning_text=resp.reasoning_text,
            )
        ],
    )


def run_agent_on_task(
    task: KUnitTask,
    llm: BaseLLMClient,
    kernel_dir: Path,
    build_dir: Path,
    output_test_path: Path,
    max_turns: int = 12,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    evaluator_fn: Optional[EvaluatorFn] = None,
    verbose: bool = True,
    include_driver_guide: bool = True,
    coverage_target_pct: float = 75.0,
    compact_context: bool = True,
    mutation_guided: bool = False,
    max_mutation_probes: int = 2,
    mutation_probe_mutants: int = 3,
    mutant_evaluator_fn: Optional[MutantEvalFn] = None,
) -> TaskRunResult:
    """Multi-turn ReAct KUnit Agent (v3 coverage-guided; v4 adds Stage 2 mutation-guided refinement)."""
    t0 = time.monotonic()
    toolbox = KernelToolBox(
        task=task,
        kernel_dir=Path(kernel_dir),
        build_dir=Path(build_dir),
        candidate_test_path=output_test_path,
        jobs=jobs,
        timeout_sec=timeout_sec,
        evaluator_fn=evaluator_fn,
        enable_mutation_probe=mutation_guided,
        mutant_evaluator_fn=mutant_evaluator_fn,
        coverage_target_pct=coverage_target_pct,
    )

    system_prompt = get_agent_system_prompt(
        include_driver_guide=include_driver_guide,
        mutation_guided=mutation_guided,
    )
    initial_prompt = build_agent_initial_prompt(task, Path(kernel_dir), max_turns=max_turns)
    messages: List[Dict[str, str]] = [{"role": "user", "content": initial_prompt}]
    trajectory: List[TurnRecord] = []

    total_tokens = 0
    used_model = "unknown"
    used_backend = llm.backend_name
    finish_reason = "max_turns_reached"
    unevaluated_code_pending = False
    coverage_nudge_count = 0

    for turn in range(1, max_turns + 1):
        resp = llm.generate(
            system_prompt=system_prompt,
            messages=messages,
            temperature=0.2,
            max_tokens=16384,
        )
        total_tokens += resp.total_tokens
        used_model = resp.model
        used_backend = resp.backend

        _, inline_think = strip_reasoning_tags(resp.text)
        reasoning_text = resp.reasoning_text or inline_think
        clean_turn_text = strip_hallucinated_continuation(resp.text)
        parsed = parse_agent_output(clean_turn_text)
        raw_preview = resp.text[:500]

        if parsed.parse_error:
            obs = f"FORMAT ERROR: {parsed.parse_error}"
            trajectory.append(
                TurnRecord(
                    turn=turn,
                    thought=parsed.thought,
                    action="parse_error",
                    args_summary={},
                    observation=obs,
                    llm_latency_seconds=resp.latency_seconds,
                    total_tokens=resp.total_tokens,
                    parse_error=parsed.parse_error,
                    raw_output_preview=raw_preview,
                    raw_output=clean_turn_text,
                    reasoning_text=reasoning_text,
                )
            )
            messages.append({"role": "assistant", "content": clean_turn_text})
            messages.append({"role": "user", "content": obs})
            if verbose:
                print(f"  [{task.task_id}] Turn {turn}/{max_turns}: FORMAT ERROR")
            continue

        if parsed.action == "finish":
            # Guardrail 1: If code was written but never evaluated yet, evaluate it now!
            if unevaluated_code_pending and toolbox.latest_code:
                eval_obs = toolbox.run_kunit_and_parse()
                unevaluated_code_pending = False
                if toolbox.latest_eval and not toolbox.latest_eval.kunit_passed and turn < max_turns:
                    obs = (
                        "FINISH REJECTED: Your latest test was automatically evaluated and FAILED. "
                        f"Fix the errors before calling finish.\n{eval_obs}"
                    )
                    trajectory.append(
                        TurnRecord(
                            turn=turn,
                            thought=parsed.thought,
                            action="finish_rejected_auto_eval",
                            args_summary={},
                            observation=obs,
                            llm_latency_seconds=resp.latency_seconds,
                            total_tokens=resp.total_tokens,
                            raw_output_preview=raw_preview,
                            raw_output=clean_turn_text,
                            reasoning_text=reasoning_text,
                        )
                    )
                    messages.append({"role": "assistant", "content": clean_turn_text})
                    messages.append({"role": "user", "content": f"{obs}\n\n[Turns remaining: {max_turns - turn}]"})
                    if verbose:
                        print(f"  [{task.task_id}] Turn {turn}/{max_turns}: finish rejected (auto-eval failed)")
                    continue

            # Guardrail 2: NEVER allow finish when zero tests have been written/evaluated!
            if toolbox.eval_count == 0:
                obs = (
                    "FINISH REJECTED: You have NOT evaluated any KUnit test yet (eval_count=0). "
                    "Do NOT hallucinate or assume tests were already run! "
                    "You MUST output ONLY ONE action now: call `write_and_run_test` with `\"args\": {}` "
                    "followed immediately by your complete ```c ... ``` KUnit test code."
                )
                trajectory.append(
                    TurnRecord(
                        turn=turn,
                        thought=parsed.thought,
                        action="finish_rejected_no_eval",
                        args_summary=dict(parsed.args),
                        observation=obs,
                        llm_latency_seconds=resp.latency_seconds,
                        total_tokens=resp.total_tokens,
                        raw_output_preview=raw_preview,
                        raw_output=clean_turn_text,
                        reasoning_text=reasoning_text,
                    )
                )
                messages.append({"role": "assistant", "content": clean_turn_text})
                messages.append({"role": "user", "content": f"{obs}\n\n[Turns remaining: {max_turns - turn}]"})
                if verbose:
                    print(f"  [{task.task_id}] Turn {turn}/{max_turns}: finish REJECTED (eval_count=0)")
                continue

            # Guardrail 3: Coverage-Guided Finish Nudge (function-scoped when available; at most once)
            best_so_far = toolbox.best_eval
            remaining = max_turns - turn
            best_cov_pct = (
                best_so_far.target_line_coverage_pct
                if (best_so_far is not None and best_so_far.target_lines_total > 0)
                else (best_so_far.line_coverage_pct if best_so_far is not None else 0.0)
            )
            best_uncovered = (
                best_so_far.target_uncovered_lines
                if (best_so_far is not None and best_so_far.target_lines_total > 0)
                else (best_so_far.uncovered_lines if best_so_far is not None else [])
            )
            if (
                coverage_target_pct > 0
                and coverage_nudge_count < 1
                and remaining >= 2
                and best_so_far is not None
                and best_so_far.kunit_passed
                and best_cov_pct < coverage_target_pct
                and best_uncovered
            ):
                coverage_nudge_count += 1
                preview_chunks = build_uncovered_source_preview(
                    kernel_dir=Path(kernel_dir),
                    target_file=task.target_file,
                    uncovered_lines=best_uncovered,
                )
                preview_block = (
                    "\n\nUncovered source preview:\n" + "\n\n".join(preview_chunks)
                    if preview_chunks
                    else f"\nUncovered lines sample: {best_uncovered[:40]}"
                )
                cov_label = (
                    "target-function line coverage"
                    if best_so_far.target_lines_total > 0
                    else "line coverage"
                )
                obs = (
                    f"COVERAGE BOOST OPPORTUNITY: Your current suite passes ({best_so_far.tests_passed}/{best_so_far.tests_run}), "
                    f"but {cov_label} is {best_cov_pct}% (below {coverage_target_pct}%) and you still have "
                    f"{remaining} turns remaining. Keep all existing passing tests and add targeted test cases covering the "
                    f"uncovered branches/error paths below using `write_and_run_test`.{preview_block}"
                )
                trajectory.append(
                    TurnRecord(
                        turn=turn,
                        thought=parsed.thought,
                        action="finish_rejected_low_coverage",
                        args_summary={"line_coverage_pct": best_cov_pct},
                        observation=obs,
                        llm_latency_seconds=resp.latency_seconds,
                        total_tokens=resp.total_tokens,
                        raw_output_preview=raw_preview,
                        raw_output=clean_turn_text,
                        reasoning_text=reasoning_text,
                    )
                )
                messages.append({"role": "assistant", "content": clean_turn_text})
                messages.append({"role": "user", "content": f"{obs}\n\n[Turns remaining: {remaining}]"})
                if verbose:
                    print(
                        f"  [{task.task_id}] Turn {turn}/{max_turns}: finish nudged for coverage "
                        f"({best_cov_pct}% < {coverage_target_pct}%)"
                    )
                continue

            # Guardrail 4 (Agent v4): Stage 2 Mutation-Guided Assertion Hardening (strictly Dev Mutants!)
            if (
                mutation_guided
                and max_mutation_probes > 0
                and toolbox.mutation_probe_count < max_mutation_probes
                and remaining >= 2
                and best_so_far is not None
                and best_so_far.kunit_passed
                and not best_so_far.sanitizer_error
                and toolbox.best_code
                and toolbox.last_probed_code != toolbox.best_code
            ):
                if verbose:
                    print(
                        f"  [{task.task_id}] Turn {turn}/{max_turns}: Stage 2 probing up to "
                        f"{mutation_probe_mutants} dev-partition mutants..."
                    )
                probe_res = toolbox.run_dev_mutation_probe(max_mutants=mutation_probe_mutants)
                if probe_res is not None and probe_res.mutants_survived > 0:
                    survivors_json = json.dumps(
                        probe_res.surviving_mutants, indent=2, ensure_ascii=False
                    )
                    obs = (
                        f"MUTATION HARDENING OPPORTUNITY (Stage 2, probe {toolbox.mutation_probe_count}/{max_mutation_probes}): "
                        f"Your suite passed ({best_so_far.tests_passed}/{best_so_far.tests_run}), "
                        f"killing {probe_res.mutants_killed}/{probe_res.mutants_killed + probe_res.mutants_survived} "
                        f"dev-partition mutants ({probe_res.dev_mutation_score_pct}%), "
                        f"but {probe_res.mutants_survived} realistic driver fault(s) SURVIVED undetected!\n"
                        "Keep ALL existing passing tests and add strong, exact assertions (especially boundary values "
                        "`limit - 1 / limit / limit + 1`, exact negative errnos, and exact register bits) via "
                        f"`write_and_run_test` so these faults fail the test suite while the real driver still passes 100%:\n"
                        f"{survivors_json}"
                    )
                    trajectory.append(
                        TurnRecord(
                            turn=turn,
                            thought=parsed.thought,
                            action="finish_rejected_surviving_mutants",
                            args_summary={
                                "dev_mutation_score_pct": probe_res.dev_mutation_score_pct,
                                "survived": probe_res.mutants_survived,
                                "killed": probe_res.mutants_killed,
                            },
                            observation=obs,
                            llm_latency_seconds=resp.latency_seconds,
                            total_tokens=resp.total_tokens,
                            raw_output_preview=raw_preview,
                            raw_output=clean_turn_text,
                            reasoning_text=reasoning_text,
                        )
                    )
                    messages.append({"role": "assistant", "content": clean_turn_text})
                    messages.append({"role": "user", "content": f"{obs}\n\n[Turns remaining: {remaining}]"})
                    if verbose:
                        print(
                            f"  [{task.task_id}] Turn {turn}/{max_turns}: finish nudged by mutation probe "
                            f"(killed {probe_res.mutants_killed}/{probe_res.mutants_killed + probe_res.mutants_survived}, "
                            f"{probe_res.mutants_survived} survived)"
                        )
                    continue
                elif probe_res is not None and verbose:
                    print(
                        f"  [{task.task_id}] Turn {turn}/{max_turns}: Stage 2 dev mutants 100% killed "
                        f"({probe_res.mutants_killed}/{probe_res.mutants_tested}) — accepting finish!"
                    )

            summary = str(parsed.args.get("summary", "Agent finished."))
            trajectory.append(
                TurnRecord(
                    turn=turn,
                    thought=parsed.thought,
                    action="finish",
                    args_summary={"summary": summary},
                    observation="Finished.",
                    llm_latency_seconds=resp.latency_seconds,
                    total_tokens=resp.total_tokens,
                    raw_output_preview=raw_preview,
                    raw_output=clean_turn_text,
                    reasoning_text=reasoning_text,
                )
            )
            finish_reason = "agent_finished"
            if verbose:
                print(f"  [{task.task_id}] Turn {turn}/{max_turns}: finish ({summary[:80]})")
            break

        obs = toolbox.dispatch(parsed.action, parsed.args)
        if parsed.action == "write_test_file" and not obs.startswith("ERROR:"):
            unevaluated_code_pending = True
        elif parsed.action in ("run_kunit_and_parse", "write_and_run_test"):
            unevaluated_code_pending = False

        trajectory.append(
            TurnRecord(
                turn=turn,
                thought=parsed.thought,
                action=parsed.action,
                args_summary=_summarize_args(parsed.action, parsed.args),
                observation=obs,
                llm_latency_seconds=resp.latency_seconds,
                total_tokens=resp.total_tokens,
                raw_output_preview=raw_preview,
                raw_output=clean_turn_text,
                reasoning_text=reasoning_text,
            )
        )

        if verbose:
            extra = ""
            if (
                parsed.action in ("run_kunit_and_parse", "write_and_run_test")
                and toolbox.latest_eval is not None
            ):
                ev = toolbox.latest_eval
                extra = (
                    f" -> compiled={ev.compiled}, passed={ev.kunit_passed} "
                    f"({ev.tests_passed}/{ev.tests_run}), line_cov={ev.line_coverage_pct}%"
                )
            print(f"  [{task.task_id}] Turn {turn}/{max_turns}: {parsed.action}{extra}")

        # Retain the latest candidate C code in full so the Agent can inspect exact lines
        # when fixing GCC or KUnit errors; compact only superseded earlier write turns.
        if parsed.action in ("write_test_file", "write_and_run_test"):
            for prev in messages:
                content = prev.get("content", "")
                if (
                    prev.get("role") == "assistant"
                    and ('"write_test_file"' in content or '"write_and_run_test"' in content)
                    and "```c" in content
                ):
                    prev["content"] = "(Earlier candidate C code superseded by a newer test version.)"
        messages.append({"role": "assistant", "content": clean_turn_text})

        remaining = max_turns - turn
        turn_hint = f"\n\n[Turns remaining: {remaining}]"
        if remaining == 1 and unevaluated_code_pending:
            turn_hint += " You have 1 turn left — call `run_kunit_and_parse` now to evaluate your code!"
        elif (
            toolbox.eval_count == 0
            and remaining <= max(3, max_turns // 2)
            and parsed.action in ("read_file", "search_code")
        ):
            turn_hint += (
                " Reminder: you have not written a test yet — call `write_and_run_test` on your next turn "
                "so you have turns left to repair any errors and boost coverage!"
            )
        messages.append({"role": "user", "content": f"Tool result ({parsed.action}):\n{obs}{turn_hint}"})
        if compact_context:
            compact_old_tool_observations(messages, exempt_path=task.target_file)

    # Safeguard: if Agent wrote code on the very last turn without running it, evaluate now
    if unevaluated_code_pending and toolbox.latest_code:
        toolbox.run_kunit_and_parse()

    best_eval = toolbox.best_eval or EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=False,
        kunit_passed=False,
        notes=["Agent did not produce an evaluated KUnit test within turn budget."],
    )
    best_code = toolbox.best_code or toolbox.latest_code or ""
    output_test_path.write_text(best_code, encoding="utf-8")

    return TaskRunResult(
        mode="agent",
        task_id=task.task_id,
        tier=task.tier,
        target_file=task.target_file,
        backend=used_backend,
        model=used_model,
        turns_used=len(trajectory),
        eval_calls=toolbox.eval_count,
        wall_seconds=round(time.monotonic() - t0, 2),
        total_tokens=total_tokens,
        eval_result=best_eval,
        final_code=best_code,
        finish_reason=finish_reason,
        trajectory=trajectory,
        system_prompt=system_prompt,
        initial_user_prompt=initial_prompt,
        mutation_probes_used=toolbox.mutation_probe_count,
        dev_mutation_score_pct=(
            toolbox.latest_mutation_probe.dev_mutation_score_pct
            if toolbox.latest_mutation_probe is not None
            else None
        ),
    )
