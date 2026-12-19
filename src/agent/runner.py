"""Pure injected Baseline and ReAct Agent runners (S5A).

Design invariants:
- ZERO imports from `src.benchmark`, `src.kernel`, `src.cli`, `src.agent.loop`, or
  `src.tools.kernel_tools`.
- All kernel compilation, QEMU execution, and dev-partition mutation probing are supplied
  explicitly through narrow callable interfaces (`EvaluatorFn`, `MutationProbeFn`) from
  `src.core`. Outer CLI/experiment entrypoints bind concrete workspace parameters before
  invoking these runners.
- Legacy direct-call convenience wrappers live in `src.agent.loop`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from src.agent.context import AgentContext
from src.agent.policy import (
    AgentPolicy,
    MutationProbeBudgetConfig,
    code_sha256,
    should_replace_best_candidate,
)
from src.agent.protocol import (
    ParsedAction,
    extract_c_code_block,
    parse_agent_output,
    strip_hallucinated_continuation,
    strip_reasoning_tags,
)
from src.agent.state import (
    AgentState,
    ProbeBudgetState,
    TurnEvent,
    begin_turn,
    record_llm_reply,
    reduce_event,
    reduce_tool_result,
)
from src.agent.trajectory import (
    TaskRunResult,
    TrajectoryRecorder,
    TurnRecord,
    summarize_action_args,
)
from src.core import EvalResult, EvaluatorFn, KUnitTask, MutationProbeFn
from src.llm.base import BaseLLMClient, GenerationConfig, LLMResponse, get_requested_model
from src.prompts.kunit_prompts import (
    BASELINE_SYSTEM_PROMPT,
    build_agent_initial_prompt,
    build_baseline_prompt,
    get_agent_system_prompt,
)
from src.tools.toolbox import WorkspaceToolBox


class AgentTurnExecutor:
    """Applies pure AgentPolicy turn decisions against WorkspaceToolBox without duplicating rules."""

    def __init__(
        self,
        *,
        policy: AgentPolicy,
        toolbox: WorkspaceToolBox,
        task_id: str,
        max_turns: int,
        verbose: bool = True,
    ) -> None:
        self.policy = policy
        self.toolbox = toolbox
        self.task_id = task_id
        self.max_turns = max_turns
        self.verbose = verbose

    def execute_turn(self, state: AgentState, parsed: ParsedAction) -> TurnEvent:
        """Resolve one parsed LLM turn through policy + workspace execution into a TurnEvent."""
        decision = self.policy.decide_turn(state, parsed)

        if decision.kind == "auto_eval_before_finish":
            auto_eval_res = self.toolbox.perform_run_kunit_and_parse(state.latest_code)
            reduce_tool_result(
                state,
                auto_eval_res,
                should_replace_best=should_replace_best_candidate,
            )
            decision = self.policy.decide_after_auto_eval(state, parsed, auto_eval_res)

        if decision.kind == "auto_probe_before_finish":
            probe_decision, probe_res = self.toolbox.execute_dev_mutation_probe(
                trigger="auto_finish",
                remaining_turns=state.remaining_turns,
            )
            if self.verbose and probe_decision.allowed and probe_res is not None:
                print(
                    f"  [{self.task_id}] Turn {state.turn}/{self.max_turns}: Stage 2 probed up to "
                    f"{probe_decision.effective_max_mutants} dev-partition mutant(s)..."
                )
            decision = self.policy.decide_after_auto_probe(
                state, parsed, probe_decision, probe_res
            )

        if decision.kind == "parse_error":
            return TurnEvent(
                kind="parse_error",
                recorded_action=decision.recorded_action,
                observation=decision.observation,
                args_summary=dict(decision.args_summary),
                parse_error=decision.parse_error,
            )

        if decision.kind == "reject_finish":
            return TurnEvent(
                kind="reject_finish",
                recorded_action=decision.recorded_action,
                observation=decision.observation,
                args_summary=dict(decision.args_summary),
                probe_decision=decision.probe_decision,
                probe_result=decision.probe_result,
            )

        if decision.kind == "reject_finish_low_coverage":
            preview_chunks = self.toolbox.build_uncovered_preview(list(decision.uncovered_lines))
            obs = self.policy.format_low_coverage_observation(state, decision, preview_chunks)
            return TurnEvent(
                kind="reject_finish_low_coverage",
                recorded_action=decision.recorded_action,
                observation=obs,
                args_summary=dict(decision.args_summary),
                increment_coverage_nudge=True,
                coverage_pct=decision.coverage_pct,
                coverage_target_pct=decision.coverage_target_pct,
            )

        if decision.kind == "accept_finish":
            return TurnEvent(
                kind="accept_finish",
                recorded_action=decision.recorded_action,
                observation=decision.observation,
                args_summary=dict(decision.args_summary),
                finish_reason=decision.finish_reason,
                finish_summary=decision.finish_summary,
                probe_decision=decision.probe_decision,
                probe_result=decision.probe_result,
            )

        if decision.kind == "tool_call":
            tool_res = self.toolbox.perform_action(decision.tool_action, decision.tool_args)
            return TurnEvent(
                kind="tool_call",
                recorded_action=decision.tool_action,
                observation=tool_res.observation,
                args_summary=summarize_action_args(decision.tool_action, decision.tool_args),
                tool_result=tool_res,
                probe_decision=tool_res.probe_decision,
                probe_result=tool_res.probe_result,
            )

        raise ValueError(f"Unsupported TurnDecision kind: {decision.kind!r}")


def _log_turn_event(
    task_id: str,
    turn: int,
    max_turns: int,
    state: AgentState,
    event: TurnEvent,
) -> None:
    """Emit concise progress log lines matching pre-refactor verbose output."""
    if event.kind == "parse_error":
        print(f"  [{task_id}] Turn {turn}/{max_turns}: FORMAT ERROR")
        return

    if event.recorded_action == "finish_rejected_auto_eval":
        print(f"  [{task_id}] Turn {turn}/{max_turns}: finish rejected (auto-eval failed)")
        return

    if event.recorded_action == "finish_rejected_no_eval":
        print(f"  [{task_id}] Turn {turn}/{max_turns}: finish REJECTED (eval_count=0)")
        return

    if event.recorded_action == "finish_rejected_low_coverage":
        print(
            f"  [{task_id}] Turn {turn}/{max_turns}: finish nudged for coverage "
            f"({event.coverage_pct}% < {event.coverage_target_pct}%)"
        )
        return

    if event.recorded_action == "finish_rejected_surviving_mutants" and event.probe_result is not None:
        pr = event.probe_result
        valid_cnt = pr.mutants_killed + pr.mutants_survived
        print(
            f"  [{task_id}] Turn {turn}/{max_turns}: finish nudged by mutation probe "
            f"(killed {pr.mutants_killed}/{valid_cnt}, "
            f"{pr.mutants_survived} survived, "
            f"uncompilable={pr.mutants_uncompilable}, "
            f"inconclusive={pr.mutants_inconclusive})"
        )
        return

    if event.kind == "accept_finish":
        if event.probe_decision is not None and event.probe_decision.allowed and event.probe_result is not None:
            pr = event.probe_result
            valid_cnt = pr.mutants_killed + pr.mutants_survived
            if valid_cnt > 0 and pr.mutants_killed == valid_cnt:
                print(
                    f"  [{task_id}] Turn {turn}/{max_turns}: Stage 2 dev mutants 100% killed "
                    f"({pr.mutants_killed}/{valid_cnt} valid; "
                    f"uncompilable={pr.mutants_uncompilable}, "
                    f"inconclusive={pr.mutants_inconclusive}) — accepting finish!"
                )
            else:
                print(
                    f"  [{task_id}] Turn {turn}/{max_turns}: Stage 2 dev mutation score N/A "
                    f"(0/{pr.mutants_tested} valid; "
                    f"uncompilable={pr.mutants_uncompilable}, "
                    f"inconclusive={pr.mutants_inconclusive}; "
                    f"{pr.score_reason}) — accepting finish!"
                )
        print(f"  [{task_id}] Turn {turn}/{max_turns}: finish ({event.finish_summary[:80]})")
        return

    extra = ""
    if (
        event.recorded_action in ("run_kunit_and_parse", "write_and_run_test")
        and state.latest_eval is not None
    ):
        ev = state.latest_eval
        extra = (
            f" -> compiled={ev.compiled}, passed={ev.kunit_passed} "
            f"({ev.tests_passed}/{ev.tests_run}), line_cov={ev.line_coverage_pct}%"
        )
    print(f"  [{task_id}] Turn {turn}/{max_turns}: {event.recorded_action}{extra}")


def run_baseline_task(
    task: KUnitTask,
    llm: BaseLLMClient,
    kernel_dir: Path,
    output_test_path: Path,
    *,
    evaluator_fn: EvaluatorFn,
    generation_config: Optional[GenerationConfig] = None,
) -> TaskRunResult:
    """Single-shot Baseline using an explicitly injected `(task, code) -> EvalResult` callable."""
    if evaluator_fn is None:
        raise ValueError("evaluator_fn is required for run_baseline_task")

    gen_cfg = generation_config if generation_config is not None else GenerationConfig()
    t0 = time.monotonic()
    prompt = build_baseline_prompt(task, Path(kernel_dir))
    messages = [{"role": "user", "content": prompt}]
    resp: LLMResponse = llm.generate(
        system_prompt=BASELINE_SYSTEM_PROMPT,
        messages=messages,
        temperature=gen_cfg.temperature,
        max_tokens=gen_cfg.max_tokens,
    )
    usage_known = bool(getattr(resp, "usage_known", True))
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
        eval_res = evaluator_fn(task, code)
        finish_reason = "completed"

    return TaskRunResult(
        mode="baseline",
        task_id=task.task_id,
        tier=task.tier,
        target_file=task.target_file,
        backend=resp.backend,
        model=resp.model,
        requested_model=get_requested_model(llm),
        turns_used=1,
        eval_calls=1 if code.strip() else 0,
        wall_seconds=round(time.monotonic() - t0, 2),
        total_tokens=resp.total_tokens if usage_known else 0,
        token_usage_known=usage_known,
        eval_result=eval_res,
        final_code=code,
        final_code_sha256=code_sha256(code),
        finish_reason=finish_reason,
        system_prompt=BASELINE_SYSTEM_PROMPT,
        initial_user_prompt=prompt,
        final_context_messages=[dict(m) for m in messages],
        trajectory=[
            TurnRecord(
                turn=1,
                thought="Single-shot baseline generation",
                action="write_and_eval",
                args_summary={"code_lines": len(code.splitlines())},
                observation=(
                    f"compiled={eval_res.compiled}, passed={eval_res.kunit_passed}, "
                    f"line_cov={eval_res.line_coverage_pct}%"
                ),
                llm_latency_seconds=resp.latency_seconds,
                total_tokens=resp.total_tokens if usage_known else 0,
                token_usage_known=usage_known,
                raw_output_preview=resp.text[:500],
                raw_output=resp.text,
                reasoning_text=resp.reasoning_text,
                model_raw_output=resp.text,
                cleaned_output=resp.text,
                user_feedback_sent="",
                sent_message_count=len(messages),
            )
        ],
    )


def run_agent_task(
    task: KUnitTask,
    llm: BaseLLMClient,
    kernel_dir: Path,
    output_test_path: Path,
    *,
    evaluator_fn: EvaluatorFn,
    max_turns: int = 12,
    verbose: bool = True,
    include_driver_guide: bool = True,
    coverage_target_pct: float = 75.0,
    compact_context: bool = True,
    mutation_guided: bool = False,
    max_mutation_probes: int = 2,
    mutation_probe_mutants: int = 3,
    mutation_probe_fn: Optional[MutationProbeFn] = None,
    build_dir: Optional[Path] = None,
    generation_config: Optional[GenerationConfig] = None,
) -> TaskRunResult:
    """Multi-turn ReAct KUnit Agent driven purely by injected evaluator & mutation-probe callables."""
    if evaluator_fn is None:
        raise ValueError("evaluator_fn is required for run_agent_task")

    gen_cfg = generation_config if generation_config is not None else GenerationConfig()
    t0 = time.monotonic()

    budget_cfg = MutationProbeBudgetConfig(
        enabled=bool(mutation_guided),
        max_probes=max_mutation_probes,
        max_mutants_per_probe=mutation_probe_mutants,
        coverage_target_pct=coverage_target_pct,
    )
    state = AgentState(
        max_turns=max_turns,
        used_backend=llm.backend_name,
        probe_state=ProbeBudgetState(config=budget_cfg),
    )
    toolbox = WorkspaceToolBox(
        task=task,
        kernel_dir=Path(kernel_dir),
        build_dir=Path(build_dir) if build_dir is not None else None,
        candidate_test_path=output_test_path,
        evaluator_fn=evaluator_fn,
        enable_mutation_probe=mutation_guided,
        mutation_probe_fn=mutation_probe_fn,
        coverage_target_pct=coverage_target_pct,
        max_mutation_probes=max_mutation_probes,
        mutation_probe_mutants=mutation_probe_mutants,
        state=state,
    )

    system_prompt = get_agent_system_prompt(
        include_driver_guide=include_driver_guide,
        mutation_guided=mutation_guided,
    )
    initial_prompt = build_agent_initial_prompt(task, Path(kernel_dir), max_turns=max_turns)

    context = AgentContext(
        system_prompt=system_prompt,
        initial_prompt=initial_prompt,
        temperature=gen_cfg.temperature,
        max_tokens=gen_cfg.max_tokens,
        compact_context=compact_context,
        exempt_path=task.target_file,
    )
    policy = AgentPolicy()
    executor = AgentTurnExecutor(
        policy=policy,
        toolbox=toolbox,
        task_id=task.task_id,
        max_turns=max_turns,
        verbose=verbose,
    )
    recorder = TrajectoryRecorder(
        system_prompt=system_prompt,
        initial_user_prompt=initial_prompt,
    )

    for turn in range(1, max_turns + 1):
        begin_turn(state, turn)
        req_kwargs = context.request(state)
        sent_msg_count = len(req_kwargs["messages"])
        reply = llm.generate(**req_kwargs)
        record_llm_reply(
            state,
            model=reply.model,
            backend=reply.backend,
            total_tokens=reply.total_tokens,
            usage_known=bool(getattr(reply, "usage_known", True)),
        )

        _, inline_think = strip_reasoning_tags(reply.text)
        reasoning_text = reply.reasoning_text or inline_think
        clean_turn_text = strip_hallucinated_continuation(reply.text)
        parsed = parse_agent_output(clean_turn_text)

        event = executor.execute_turn(state, parsed)
        reduce_event(
            state,
            event,
            should_replace_best=should_replace_best_candidate,
        )
        ctx_update = context.update(
            state,
            event,
            clean_turn_text=clean_turn_text,
        )
        recorder.append(
            turn=turn,
            reply=reply,
            parsed=parsed,
            clean_turn_text=clean_turn_text,
            reasoning_text=reasoning_text,
            event=event,
            user_feedback_sent=ctx_update.user_feedback_sent,
            sent_message_count=sent_msg_count,
        )
        if verbose:
            _log_turn_event(task.task_id, turn, max_turns, state, event)
        if state.finished:
            break

    # Safeguard: if Agent wrote code on the very last turn without running it, evaluate now
    if policy.should_run_final_safeguard(state):
        safeguard_res = toolbox.perform_run_kunit_and_parse(state.latest_code)
        reduce_tool_result(
            state,
            safeguard_res,
            should_replace_best=should_replace_best_candidate,
        )

    best_eval = state.best_eval or EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=False,
        kunit_passed=False,
        notes=["Agent did not produce an evaluated KUnit test within turn budget."],
    )
    best_code = state.best_code or state.latest_code or ""
    output_test_path.write_text(best_code, encoding="utf-8")
    final_code_digest = code_sha256(best_code)
    bound_dev_score, bound_dev_sha = toolbox.get_bound_dev_mutation_score(best_code)

    return recorder.build_result(
        mode="agent",
        task_id=task.task_id,
        tier=task.tier,
        target_file=task.target_file,
        state=state,
        eval_result=best_eval,
        final_code=best_code,
        final_code_sha256=final_code_digest,
        wall_seconds=round(time.monotonic() - t0, 2),
        requested_model=get_requested_model(llm),
        dev_mutation_score_pct=bound_dev_score,
        dev_mutation_score_code_sha256=bound_dev_sha,
        mutation_probe_history=toolbox.probe_controller.history_dicts(),
        final_context_messages=context.snapshot_messages(),
        context_compaction_count=context.compacted_count,
        context_superseded_code_count=context.superseded_code_count,
    )
