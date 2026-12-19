"""Offline unit tests for S3B Agent loop, state, policy, context, trajectory, and tool decomposition.

These tests lock turn-by-turn behavioral equivalence across all core ReAct flows
(including S0 deterministic Mock snapshots), anti-leakage access rules, prompt-vs-runtime
threshold documentation, context compaction isolation, and decomposed module invariants.
"""

from __future__ import annotations

import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.agent.context import (
    AgentContext,
    SUPERSEDED_CODE_PLACEHOLDER,
    build_turn_hint,
    compact_old_tool_observations as context_compact_old_tool_observations,
)
from src.agent.llm_client import BaseLLMClient, LLMResponse, MockLLMClient
from src.agent.loop import (
    TaskRunResult,
    TurnRecord,
    compact_old_tool_observations,
    run_agent_on_task,
    run_baseline_on_task,
)
from src.agent.policy import (
    AgentPolicy,
    MutationProbeBudgetConfig as PolicyBudgetConfig,
    MutationProbeDecision as PolicyProbeDecision,
    code_sha256 as policy_code_sha256,
    should_replace_best_candidate,
)
from src.agent.protocol import ParsedAction
from src.agent.state import (
    AgentState,
    MutationProbeBudgetConfig,
    MutationProbeDecision,
    ProbeBudgetState,
    ToolExecutionResult,
    TurnEvent,
    begin_turn,
    code_sha256,
    reduce_event,
)
from src.agent.trajectory import (
    TaskRunResult as TrajectoryTaskRunResult,
    TurnRecord as TrajectoryTurnRecord,
)
from src.benchmark.evaluate_kunit import EvalResult
from src.benchmark.run_experiment import run_benchmark_experiment
from src.benchmark.tasks import KUnitTask, get_task_by_id
from src.prompts.kunit_prompts import (
    AGENT_BASE_SYSTEM_PROMPT,
    MUTATION_GUIDED_ADDENDUM,
    build_agent_initial_prompt,
)
from src.tools.kernel_tools import KernelToolBox, format_eval_for_agent, is_blocked_test_path


RICH_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
#include <linux/err.h>
#include <linux/bits.h>

static void *drv_alloc_check(void *p, int val, u32 *reg)
{
\tif (IS_ERR(p))
\t\treturn ERR_PTR(-EINVAL);
\tif (val >= 100)
\t\treturn ERR_PTR(-ERANGE);
\tif (val < 10)
\t\treturn ERR_PTR(-EDOM);
\t*reg |= BIT(3);
\t*reg |= BIT(31);
\tif (val == 42 && *reg != 0)
\t\treturn p;
\tif (val <= 50)
\t\t*reg &= ~BIT(2);
\treturn p;
}

static int drv_validate_range(int x)
{
\tif (x > 255)
\t\treturn -EINVAL;
\tif (x < 5)
\t\treturn -ERANGE;
\tif (x == 128)
\t\treturn 1;
\treturn 0;
}
"""


def _make_rich_task(mode: str = "in_file_include") -> KUnitTask:
    return KUnitTask(
        task_id="v12_test_drv",
        tier="hard",
        subsystem="drivers/hwmon",
        target_file="drivers/hwmon/rich_drv.c",
        target_obj="drivers/hwmon/rich_drv.o",
        source_lines=len(RICH_DRIVER_C.splitlines()),
        headers=["linux/err.h"],
        target_functions=["drv_alloc_check", "drv_validate_range"],
        integration_mode=mode,
    )


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class _RecordingMockLLM(BaseLLMClient):
    """Deterministic Mock LLM that snapshots exact messages sent on every call."""

    backend_name = "mock"

    def __init__(self, responses: List[str], model: str = "mock-llm") -> None:
        self._responses = list(responses)
        self.model = model
        self.call_count = 0
        self.captured_requests: List[Dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        idx = self.call_count
        self.call_count += 1
        self.captured_requests.append(
            {
                "system_prompt": system_prompt,
                "messages": [dict(m) for m in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        text = self._responses[min(idx, len(self._responses) - 1)]
        return LLMResponse(
            text=text,
            model=self.model,
            backend=self.backend_name,
            latency_seconds=0.01,
            total_tokens=10,
        )


def _passing_eval(
    task: KUnitTask,
    *,
    line_cov: float = 90.0,
    branch_cov: float = 80.0,
    target_cov: float = 0.0,
    target_total: int = 0,
    uncovered: List[int] | None = None,
    covered: List[int] | None = None,
) -> EvalResult:
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=True,
        tests_run=1,
        tests_passed=1,
        tests_failed=0,
        line_coverage_pct=line_cov,
        lines_covered=int(round(line_cov / 10)),
        lines_total=10,
        branch_coverage_pct=branch_cov,
        branches_covered=8,
        branches_total=10,
        target_line_coverage_pct=target_cov,
        target_lines_covered=int(round(target_cov / 10)) if target_total else 0,
        target_lines_total=target_total,
        uncovered_lines=list(uncovered or []),
        target_uncovered_lines=list(uncovered or []) if target_total else [],
        covered_lines=list(covered or []),
        execution_status="completed",
        test_status="passed",
        outcome_reason="passed",
        coverage_status="available",
        ktap_completed=True,
    )


class TestS3BTurnByTurnEquivalence(unittest.TestCase):
    """Turn-by-turn equivalence suite covering all 8 S3B scenarios and S0 Mock baselines."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir(parents=True)

        (self.kernel_dir / "drivers" / "rtc").mkdir(parents=True)
        (self.kernel_dir / "include" / "linux").mkdir(parents=True)
        (self.kernel_dir / "include" / "kunit").mkdir(parents=True)
        (self.kernel_dir / "drivers" / "hwmon").mkdir(parents=True)

        (self.kernel_dir / "drivers" / "rtc" / "lib.c").write_text(
            "int rtc_month_days(unsigned m, unsigned y) {\n"
            "    if (m > 11)\n"
            "        return -22;\n"
            "    return 29;\n"
            "}\n",
            encoding="utf-8",
        )
        (self.kernel_dir / "drivers" / "rtc" / "lib_test.c").write_text(
            "/* SECRET UPSTREAM RTC TEST */\n", encoding="utf-8"
        )
        (self.kernel_dir / "include" / "linux" / "rtc.h").write_text(
            "int rtc_month_days(unsigned m, unsigned y);\n", encoding="utf-8"
        )
        (self.kernel_dir / "include" / "kunit" / "test.h").write_text(
            "#define KUNIT_EXPECT_EQ(test, a, b) ((void)0)\n", encoding="utf-8"
        )
        (self.kernel_dir / "drivers" / "hwmon" / "rich_drv.c").write_text(
            RICH_DRIVER_C, encoding="utf-8"
        )

    def test_scenario_1_s0_premature_finish_turn1_rejected(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        valid_c = """#include <kunit/test.h>
#include <linux/rtc.h>
static void t1(struct kunit *test) { KUNIT_EXPECT_EQ(test, rtc_month_days(1, 2024), 29); }
static struct kunit_case cases[] = { KUNIT_CASE(t1), {} };
static struct kunit_suite suite = { .name = "s", .test_cases = cases };
kunit_test_suite(suite);
MODULE_LICENSE("GPL");
"""
        responses = [
            '```json\n{"thought": "Hallucinated finish", "action": "finish", "args": {"summary": "Fake"}}\n```',
            f'```json\n{{"thought": "Write code", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{valid_c}\n```',
            '```json\n{"thought": "Run eval", "action": "run_kunit_and_parse", "args": {}}\n```',
            '```json\n{"thought": "Verified", "action": "finish", "args": {"summary": "Real pass"}}\n```',
        ]
        llm = _RecordingMockLLM(responses)
        res = run_agent_on_task(
            task=task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_s1.c",
            max_turns=6,
            evaluator_fn=lambda t, c: _passing_eval(t, line_cov=92.0, branch_cov=80.0),
            verbose=False,
        )
        self.assertEqual(llm.call_count, 4)
        self.assertEqual(res.turns_used, 4)
        self.assertEqual(len(res.trajectory), 4)
        self.assertEqual(
            [tr.action for tr in res.trajectory],
            ["finish_rejected_no_eval", "write_test_file", "run_kunit_and_parse", "finish"],
        )
        self.assertEqual(res.eval_calls, 1)
        self.assertEqual(res.finish_reason, "agent_finished")
        self.assertEqual(_sha16(res.final_code), "a21a90c363722aa8")
        # Turn 2 request must contain exact rejection text with turns-remaining suffix
        turn2_user = llm.captured_requests[1]["messages"][-1]["content"]
        self.assertIn("FINISH REJECTED", turn2_user)
        self.assertIn("[Turns remaining: 5]", turn2_user)

    def test_scenario_2_parse_error_recovers_and_is_recorded(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        good_c = "#include <kunit/test.h>\n/* RECOVERED */\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"
        responses = [
            "Sorry, I forgot the JSON block completely!",
            f'```json\n{{"thought": "Write valid test", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{good_c}\n```',
            '```json\n{"thought": "Done", "action": "finish", "args": {"summary": "Recovered"}}\n```',
        ]
        llm = _RecordingMockLLM(responses)
        res = run_agent_on_task(
            task=task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_s2.c",
            max_turns=6,
            evaluator_fn=lambda t, c: _passing_eval(t, line_cov=90.0),
            verbose=False,
        )
        self.assertEqual(llm.call_count, 3)
        self.assertEqual(res.turns_used, 3)
        self.assertEqual([tr.action for tr in res.trajectory], ["parse_error", "write_and_run_test", "finish"])
        self.assertIsNotNone(res.trajectory[0].parse_error)
        self.assertTrue(res.trajectory[0].observation.startswith("FORMAT ERROR:"))
        self.assertEqual(res.eval_calls, 1)
        self.assertEqual(res.finish_reason, "agent_finished")
        self.assertIn("RECOVERED", res.final_code)
        # Parse error feedback sent to model has NO [Turns remaining] wrapper
        self.assertTrue(llm.captured_requests[1]["messages"][-1]["content"].startswith("FORMAT ERROR:"))
        self.assertNotIn("[Turns remaining:", llm.captured_requests[1]["messages"][-1]["content"])
        # Training export filters out parse_error by default
        msgs_filtered = res.to_chat_messages(include_parse_errors=False)
        msgs_all = res.to_chat_messages(include_parse_errors=True)
        self.assertEqual(len(msgs_all), len(msgs_filtered) + 2)

    def test_scenario_3_last_turn_write_without_eval_triggers_final_safeguard(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        last_turn_c = "#include <kunit/test.h>\n/* LAST_TURN_CODE */\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"
        responses = [
            '```json\n{"thought": "Read header", "action": "read_file", "args": {"path": "include/linux/rtc.h", "start_line": 1, "end_line": 20}}\n```',
            f'```json\n{{"thought": "Write on final turn", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{last_turn_c}\n```',
        ]
        eval_seen: List[str] = []

        def mock_eval(t: KUnitTask, code: str) -> EvalResult:
            eval_seen.append(code)
            return _passing_eval(t, line_cov=85.0)

        llm = _RecordingMockLLM(responses)
        out_path = self.root / "out_s3.c"
        res = run_agent_on_task(
            task=task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=out_path,
            max_turns=2,
            evaluator_fn=mock_eval,
            verbose=False,
        )
        # 1 TurnRecord per LLM call (2), plus 1 safeguard eval after the loop
        self.assertEqual(llm.call_count, 2)
        self.assertEqual(res.turns_used, 2)
        self.assertEqual(len(res.trajectory), 2)
        self.assertEqual([tr.action for tr in res.trajectory], ["read_file", "write_test_file"])
        self.assertEqual(res.eval_calls, 1)
        self.assertEqual(len(eval_seen), 1)
        self.assertEqual(res.finish_reason, "max_turns_reached")
        self.assertTrue(res.eval_result.kunit_passed)
        self.assertIn("LAST_TURN_CODE", res.final_code)
        self.assertEqual(out_path.read_text(encoding="utf-8"), res.final_code)

    def test_scenario_4_write_then_finish_auto_eval_fail_and_pass(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        bad_c = "#include <kunit/test.h>\n/* BAD_PENDING */\nkunit_test_suite(s);\n"
        good_c = "#include <kunit/test.h>\n/* GOOD_FIXED */\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"

        # Case A: write_test_file -> finish -> auto-eval fails -> rejected -> fix -> finish
        responses_fail = [
            f'```json\n{{"thought": "Write draft", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{bad_c}\n```',
            '```json\n{"thought": "Try finish before running", "action": "finish", "args": {"summary": "early"}}\n```',
            f'```json\n{{"thought": "Fix and run", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{good_c}\n```',
            '```json\n{"thought": "Now finish", "action": "finish", "args": {"summary": "done"}}\n```',
        ]

        def mock_eval(t: KUnitTask, code: str) -> EvalResult:
            if "BAD_PENDING" in code:
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=False,
                    kunit_passed=False,
                    gcc_errors=["agent_test.c:2:1: error: bad pending"],
                )
            return _passing_eval(t, line_cov=90.0)

        llm_a = _RecordingMockLLM(responses_fail)
        res_a = run_agent_on_task(
            task=task,
            llm=llm_a,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_s4a.c",
            max_turns=6,
            evaluator_fn=mock_eval,
            verbose=False,
        )
        self.assertEqual(
            [tr.action for tr in res_a.trajectory],
            ["write_test_file", "finish_rejected_auto_eval", "write_and_run_test", "finish"],
        )
        self.assertEqual(res_a.eval_calls, 2)
        self.assertEqual(res_a.finish_reason, "agent_finished")
        self.assertIn("GOOD_FIXED", res_a.final_code)

        # Case B: write_test_file (passing) -> finish -> auto-eval passes -> accepted immediately
        responses_pass = [
            f'```json\n{{"thought": "Write good", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{good_c}\n```',
            '```json\n{"thought": "Finish", "action": "finish", "args": {"summary": "ok"}}\n```',
        ]
        llm_b = _RecordingMockLLM(responses_pass)
        res_b = run_agent_on_task(
            task=task,
            llm=llm_b,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_s4b.c",
            max_turns=6,
            evaluator_fn=mock_eval,
            verbose=False,
        )
        self.assertEqual([tr.action for tr in res_b.trajectory], ["write_test_file", "finish"])
        self.assertEqual(res_b.eval_calls, 1)
        self.assertEqual(res_b.finish_reason, "agent_finished")
        self.assertTrue(res_b.eval_result.kunit_passed)
        self.assertIn("GOOD_FIXED", res_b.final_code)

    def test_scenario_5_s0_compile_fail_then_self_repair(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        buggy_c = """#include <kunit/test.h>
static void t1(struct kunit *test) { KUNIT_EXPECT_EQ(test, missing_fn(), 0); }
static struct kunit_case cases[] = { KUNIT_CASE(t1), {} };
static struct kunit_suite suite = { .name = "s", .test_cases = cases };
kunit_test_suite(suite);
"""
        fixed_c = """#include <kunit/test.h>
#include <linux/rtc.h>
static void t1(struct kunit *test) { KUNIT_EXPECT_EQ(test, rtc_month_days(1, 2024), 29); }
static struct kunit_case cases[] = { KUNIT_CASE(t1), {} };
static struct kunit_suite suite = { .name = "s", .test_cases = cases };
kunit_test_suite(suite);
MODULE_LICENSE("GPL");
"""
        responses = [
            '```json\n{"thought": "Inspect rtc.h", "action": "read_file", "args": {"path": "include/linux/rtc.h", "start_line": 1, "end_line": 20}}\n```',
            f'```json\n{{"thought": "Write draft test", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{buggy_c}\n```',
            '```json\n{"thought": "Run KUnit", "action": "run_kunit_and_parse", "args": {}}\n```',
            f'```json\n{{"thought": "Fix missing_fn", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{fixed_c}\n```',
            '```json\n{"thought": "Verify fixed test", "action": "run_kunit_and_parse", "args": {}}\n```',
            '```json\n{"thought": "All pass", "action": "finish", "args": {"summary": "Passed with 88.5% coverage"}}\n```',
        ]

        def mock_eval(t: KUnitTask, code: str) -> EvalResult:
            if "missing_fn" in code:
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=False,
                    kunit_passed=False,
                    gcc_errors=["agent_test.c:2:60: error: implicit declaration of function 'missing_fn'"],
                )
            return _passing_eval(t, line_cov=88.5, branch_cov=70.0)

        llm = _RecordingMockLLM(responses)
        res = run_agent_on_task(
            task=task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_s5.c",
            max_turns=8,
            evaluator_fn=mock_eval,
            verbose=False,
        )
        self.assertEqual(llm.call_count, 6)
        self.assertEqual(res.turns_used, 6)
        self.assertEqual(res.eval_calls, 2)
        self.assertEqual(
            [tr.action for tr in res.trajectory],
            [
                "read_file",
                "write_test_file",
                "run_kunit_and_parse",
                "write_test_file",
                "run_kunit_and_parse",
                "finish",
            ],
        )
        self.assertEqual(res.finish_reason, "agent_finished")
        self.assertEqual(_sha16(res.final_code), "a21a90c363722aa8")
        # Earlier write_test_file turn must be superseded in model context on turn 5,
        # while trajectory[1].raw_output remains completely intact!
        turn5_msgs = llm.captured_requests[4]["messages"]
        self.assertTrue(
            any("Earlier candidate C code superseded" in m["content"] for m in turn5_msgs)
        )
        self.assertIn("missing_fn", res.trajectory[1].raw_output)

    def test_scenario_6_low_coverage_nudge_fires_at_most_once(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        low_c = "#include <kunit/test.h>\n/* LOW_COV */\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"
        responses = [
            f'```json\n{{"thought": "Write initial", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{low_c}\n```',
            '```json\n{"thought": "Finish 1", "action": "finish", "args": {"summary": "first"}}\n```',
            '```json\n{"thought": "Finish 2", "action": "finish", "args": {"summary": "second"}}\n```',
        ]
        llm = _RecordingMockLLM(responses)
        res = run_agent_on_task(
            task=task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_s6.c",
            max_turns=8,
            evaluator_fn=lambda t, c: _passing_eval(t, line_cov=40.0, uncovered=[2, 3]),
            verbose=False,
            coverage_target_pct=75.0,
        )
        self.assertEqual(res.turns_used, 3)
        self.assertEqual(res.eval_calls, 1)
        self.assertEqual(
            [tr.action for tr in res.trajectory],
            ["write_and_run_test", "finish_rejected_low_coverage", "finish"],
        )
        self.assertEqual(res.finish_reason, "agent_finished")
        self.assertIn("COVERAGE BOOST OPPORTUNITY", res.trajectory[1].observation)
        self.assertIn("if (m > 11)", res.trajectory[1].observation)

    def test_scenario_7_s0_dev_mutation_feedback_hardens_and_upgrades(self) -> None:
        task = _make_rich_task()
        weak_c = (
            "#include <kunit/test.h>\n"
            "static void t1(struct kunit *test) { KUNIT_EXPECT_TRUE(test, true); }\n"
            "static struct kunit_case cases[] = { KUNIT_CASE(t1), {} };\n"
            'static struct kunit_suite suite = { .name = "s", .test_cases = cases };\n'
            "kunit_test_suite(suite);\n"
        )
        hardened_c = weak_c.replace("true", "1 == 1 /* HARDENED_BOUNDARY */")
        responses = [
            f'```json\n{{"thought": "initial test", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{weak_c}\n```',
            '```json\n{"thought": "looks green", "action": "finish", "args": {"summary": "initial"}}\n```',
            f'```json\n{{"thought": "harden assertions", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{hardened_c}\n```',
            '```json\n{"thought": "hardened", "action": "finish", "args": {"summary": "hardened"}}\n```',
        ]
        mut_calls = 0

        def mock_mut_eval(t: KUnitTask, code: str, target_path: Path) -> EvalResult:
            nonlocal mut_calls
            del target_path
            mut_calls += 1
            if "HARDENED_BOUNDARY" in code:
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=True,
                    kunit_passed=False,
                    tests_run=1,
                    tests_passed=0,
                    tests_failed=1,
                    failed_cases=["t1"],
                    execution_status="completed",
                    test_status="assertion_failed",
                    outcome_reason="assertion_failed",
                    ktap_completed=True,
                )
            return _passing_eval(t, line_cov=90.0, target_cov=90.0, target_total=20)

        llm = _RecordingMockLLM(responses)
        res = run_agent_on_task(
            task=task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_s7.c",
            max_turns=10,
            evaluator_fn=lambda t, c: _passing_eval(
                t, line_cov=90.0, target_cov=90.0, target_total=20, covered=list(range(6, 30))
            ),
            mutant_evaluator_fn=mock_mut_eval,
            verbose=False,
            coverage_target_pct=75.0,
            mutation_guided=True,
            max_mutation_probes=2,
            mutation_probe_mutants=3,
        )
        self.assertEqual(llm.call_count, 4)
        self.assertEqual(res.turns_used, 4)
        self.assertEqual(res.eval_calls, 2)
        self.assertEqual(mut_calls, 6)
        self.assertEqual(res.mutation_probes_used, 2)
        self.assertEqual(
            [tr.action for tr in res.trajectory],
            ["write_and_run_test", "finish_rejected_surviving_mutants", "write_and_run_test", "finish"],
        )
        self.assertEqual(res.finish_reason, "agent_finished")
        self.assertEqual(res.dev_mutation_score_pct, 100.0)
        self.assertEqual(_sha16(res.final_code), "66c875f61d884cdb")

    def test_scenario_8_later_failing_candidate_preserves_best(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        good_c = "#include <kunit/test.h>\n/* GOOD_V1 */\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"
        broken_c = "#include <kunit/test.h>\n/* BROKEN_V2 */\nkunit_test_suite(s);\n"
        responses = [
            f'```json\n{{"thought": "good v1", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{good_c}\n```',
            f'```json\n{{"thought": "risky edit", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{broken_c}\n```',
            '```json\n{"thought": "stop", "action": "finish", "args": {"summary": "keep best"}}\n```',
        ]

        def mock_eval(t: KUnitTask, code: str) -> EvalResult:
            if "BROKEN_V2" in code:
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=True,
                    kunit_passed=False,
                    tests_run=2,
                    tests_passed=1,
                    tests_failed=1,
                    line_coverage_pct=99.0,
                )
            return _passing_eval(t, line_cov=82.0)

        res = run_agent_on_task(
            task=task,
            llm=_RecordingMockLLM(responses),
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_s8.c",
            max_turns=6,
            evaluator_fn=mock_eval,
            verbose=False,
        )
        self.assertEqual(res.turns_used, 3)
        self.assertEqual(res.eval_calls, 2)
        self.assertEqual([tr.action for tr in res.trajectory], ["write_and_run_test", "write_and_run_test", "finish"])
        self.assertTrue(res.eval_result.kunit_passed)
        self.assertEqual(res.eval_result.line_coverage_pct, 82.0)
        self.assertIn("GOOD_V1", res.final_code)
        self.assertNotIn("BROKEN_V2", res.final_code)

    def test_context_compaction_does_not_pollute_trajectory_records(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        # Create a large header file (>6000 chars) so compaction triggers on older read_file
        big_header = "\n".join(f"int rtc_extra_symbol_{i:04d}(int arg_{i}); /* {'X' * 30} */" for i in range(1, 220))
        (self.kernel_dir / "include" / "linux" / "big_rtc.h").write_text(big_header, encoding="utf-8")

        good_c = "#include <kunit/test.h>\n/* COMPACT_OK */\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"
        responses = [
            '```json\n{"thought": "Read big header", "action": "read_file", "args": {"path": "include/linux/big_rtc.h", "start_line": 1, "end_line": 220}}\n```',
            '```json\n{"thought": "Read rtc.h", "action": "read_file", "args": {"path": "include/linux/rtc.h", "start_line": 1, "end_line": 20}}\n```',
            '```json\n{"thought": "Read lib.c", "action": "read_file", "args": {"path": "drivers/rtc/lib.c", "start_line": 1, "end_line": 20}}\n```',
            f'```json\n{{"thought": "Write test", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{good_c}\n```',
            '```json\n{"thought": "Done", "action": "finish", "args": {"summary": "done"}}\n```',
        ]
        llm = _RecordingMockLLM(responses)
        res = run_agent_on_task(
            task=task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_compact.c",
            max_turns=8,
            evaluator_fn=lambda t, c: _passing_eval(t, line_cov=90.0),
            verbose=False,
            compact_context=True,
        )
        # By Turn 5, the old bulky read_file in model-facing context MUST be compacted
        turn5_msgs = llm.captured_requests[4]["messages"]
        self.assertTrue(
            any("[compacted earlier tool output" in m["content"] for m in turn5_msgs),
            "Expected bulky historical read_file to be compacted in model-facing context.",
        )
        # Trajectory TurnRecord observation MUST stay full & uncompacted!
        self.assertNotIn("[compacted earlier tool output", res.trajectory[0].observation)
        self.assertIn("rtc_extra_symbol_0150", res.trajectory[0].observation)
        # Legacy to_chat_messages also preserves uncompacted observation
        chat = res.to_chat_messages()
        self.assertTrue(any("rtc_extra_symbol_0150" in m["content"] for m in chat))

    def test_anti_leakage_rules_preserved_for_upstream_headers_and_self_candidate(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        self.assertTrue(is_blocked_test_path("drivers/rtc/lib_test.c", task))
        self.assertFalse(is_blocked_test_path("include/kunit/test.h", task))
        tb = KernelToolBox(
            task=task,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            candidate_test_path=self.root / "cand.c",
        )
        self.assertIn("blocked", tb.read_file("drivers/rtc/lib_test.c").lower())
        self.assertIn("KUNIT_EXPECT_EQ", tb.read_file("include/kunit/test.h", 1, 10))
        self.assertNotIn("lib_test.c", tb.search_code("RTC", "drivers/rtc"))

        tb.write_test_file("#include <kunit/test.h>\n/* MY_CAND */\nkunit_test_suite(s);\n")
        self.assertIn("MY_CAND", tb.read_file("drivers/kunit_agent_slot/agent_test.c", 1, 10))
        self.assertIn("MY_CAND", tb.read_file("drivers/rtc/agent_kunit_inline.c", 1, 10))

    def test_prompt_vs_runtime_threshold_discrepancies_documented_without_altering_prompts(self) -> None:
        """Pin current prompt thresholds vs runtime defaults for future explicit prompt-version bump.

        S3B deliberately preserves existing prompt wording and temperature/max_tokens so
        normal-path behavior stays equivalent; any future harmonization must bump prompt version.
        """
        # 1. System prompt advises < 80% line / < 70% branch, while runtime default coverage_target_pct=75.0
        #    (line-only) and format_eval_for_agent preview triggers at < 85.0%.
        self.assertIn("line_coverage_pct < 80%", AGENT_BASE_SYSTEM_PROMPT)
        self.assertIn("branch_coverage_pct < 70%", AGENT_BASE_SYSTEM_PROMPT)

        ev_80 = _passing_eval(get_task_by_id("p1_easy_rtc_lib"), line_cov=80.0, uncovered=[2])
        fb_80 = json.loads(format_eval_for_agent(ev_80, kernel_dir=self.kernel_dir))
        self.assertIn("uncovered_source_preview", fb_80)  # < 85.0% still gets preview

        # 2. Mutation-guided prompt hardcodes example {"max_mutants": 3} independent of CLI override
        self.assertIn('{"max_mutants": 3}', MUTATION_GUIDED_ADDENDUM)

        # 3. build_agent_initial_prompt uses preview_cap=700 for source preview vs preview_cap=450
        #    for _build_target_function_index (files between 451 and 700 lines show both index and full source).
        big_driver_lines = [f"/* filler {i} */" for i in range(1, 501)] + [
            "int rtc_month_days(unsigned m, unsigned y) { return 29; }"
        ]
        (self.kernel_dir / "drivers" / "rtc" / "lib.c").write_text(
            "\n".join(big_driver_lines) + "\n", encoding="utf-8"
        )
        init_prompt = build_agent_initial_prompt(
            get_task_by_id("p1_easy_rtc_lib"), self.kernel_dir, max_turns=12
        )
        self.assertIn("Showing all 501 lines.", init_prompt)
        self.assertIn("Target Function Line Index", init_prompt)


class TestS3BDecomposedArchitectureAndInvariants(unittest.TestCase):
    """Tests for module boundaries, single writable state, structured tools, and 4 message views."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir(parents=True)
        (self.kernel_dir / "drivers" / "rtc").mkdir(parents=True)
        (self.kernel_dir / "include" / "linux").mkdir(parents=True)
        (self.kernel_dir / "drivers" / "rtc" / "lib.c").write_text(
            "int rtc_month_days(unsigned m, unsigned y) { return 29; }\n",
            encoding="utf-8",
        )
        (self.kernel_dir / "include" / "linux" / "rtc.h").write_text(
            "int rtc_month_days(unsigned m, unsigned y);\n",
            encoding="utf-8",
        )

    def _imported_modules(self, rel_path: str) -> List[str]:
        src_path = Path(__file__).resolve().parents[1] / rel_path
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        mods: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.append(node.module)
        return mods

    def test_module_purity_boundaries_and_no_prefix_flow_checks(self) -> None:
        io_forbidden = {
            "os",
            "pathlib",
            "subprocess",
            "io",
            "tempfile",
            "shutil",
            "src.tools",
            "src.agent.llm_client",
            "src.agent.loop",
        }
        # state.py: stdlib-only pure state & reducer
        state_mods = self._imported_modules("src/agent/state.py")
        for mod in state_mods:
            for bad in io_forbidden | {"src.benchmark", "src.agent.policy", "src.evaluation"}:
                self.assertFalse(
                    mod == bad or mod.startswith(bad + "."),
                    f"src/agent/state.py must stay pure; unexpected import '{mod}'",
                )

        # policy.py: pure decision logic (no I/O, no benchmark, no tools, no LLM)
        policy_mods = self._imported_modules("src/agent/policy.py")
        for mod in policy_mods:
            for bad in io_forbidden | {"src.benchmark"}:
                self.assertFalse(
                    mod == bad or mod.startswith(bad + "."),
                    f"src/agent/policy.py must stay pure; unexpected import '{mod}'",
                )

        # context.py: pure message management (no I/O, no benchmark, no trajectory mutation)
        ctx_mods = self._imported_modules("src/agent/context.py")
        for mod in ctx_mods:
            for bad in io_forbidden | {"src.benchmark", "src.agent.trajectory"}:
                self.assertFalse(
                    mod == bad or mod.startswith(bad + "."),
                    f"src/agent/context.py must stay pure; unexpected import '{mod}'",
                )

        # trajectory.py: no I/O, no tools, no policy/scoring inference
        traj_mods = self._imported_modules("src/agent/trajectory.py")
        for mod in traj_mods:
            for bad in io_forbidden | {"src.agent.policy", "src.evaluation"}:
                self.assertFalse(
                    mod == bad or mod.startswith(bad + "."),
                    f"src/agent/trajectory.py must not infer scores or run I/O; unexpected import '{mod}'",
                )

        # loop.py & kernel_tools.py must NOT branch on English "ERROR:" prefixes
        root = Path(__file__).resolve().parents[1]
        for rel in ("src/agent/loop.py", "src/tools/kernel_tools.py"):
            text = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn(
                'startswith("ERROR:")',
                text,
                f"{rel} should use structured ToolExecutionResult instead of startswith('ERROR:')",
            )
            self.assertNotIn(
                "startswith('ERROR:')",
                text,
                f"{rel} should use structured ToolExecutionResult instead of startswith('ERROR:')",
            )

        # run_agent_on_task must NOT duplicate TurnRecord construction (uses TrajectoryRecorder.append)
        loop_tree = ast.parse((root / "src/agent/loop.py").read_text(encoding="utf-8"))
        run_agent_fn = next(
            node
            for node in loop_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run_agent_on_task"
        )
        turn_record_calls = [
            node
            for node in ast.walk(run_agent_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "TurnRecord"
        ]
        self.assertEqual(
            len(turn_record_calls),
            0,
            "run_agent_on_task must delegate TurnRecord creation to TrajectoryRecorder.append",
        )

    def test_legacy_reexports_preserve_object_identity(self) -> None:
        self.assertIs(TurnRecord, TrajectoryTurnRecord)
        self.assertIs(TaskRunResult, TrajectoryTaskRunResult)
        self.assertIs(compact_old_tool_observations, context_compact_old_tool_observations)
        self.assertIs(PolicyBudgetConfig, MutationProbeBudgetConfig)
        self.assertIs(PolicyProbeDecision, MutationProbeDecision)
        self.assertIs(policy_code_sha256, code_sha256)

    def test_single_writable_state_delegation_and_structured_tool_results(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        cfg = MutationProbeBudgetConfig(
            enabled=True, max_probes=2, max_mutants_per_probe=1, coverage_target_pct=75.0
        )
        state = AgentState(max_turns=8, probe_state=ProbeBudgetState(config=cfg))
        tb = KernelToolBox(
            task=task,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            candidate_test_path=self.root / "cand.c",
            evaluator_fn=lambda t, c: _passing_eval(t, line_cov=88.0),
            state=state,
        )
        self.assertIs(tb.state, state)
        self.assertIs(tb.probe_controller.state, state.probe_state)

        # Mutating legacy properties on KernelToolBox mutates the single AgentState directly
        tb.coverage_target_pct = 82.0
        self.assertEqual(state.coverage_target_pct, 82.0)
        tb.max_mutation_probes = 3
        self.assertEqual(state.max_mutation_probes, 3)

        # Structured errors without mutating state
        empty_write = tb.execute("write_test_file", {"code": "   "})
        self.assertFalse(empty_write.ok)
        self.assertFalse(empty_write.wrote_candidate)
        self.assertEqual(empty_write.error_code, "empty_code")
        self.assertFalse(state.unevaluated_code_pending)
        self.assertIsNone(state.latest_code)

        no_eval = tb.execute("run_kunit_and_parse", {})
        self.assertFalse(no_eval.ok)
        self.assertFalse(no_eval.ran_evaluation)
        self.assertEqual(no_eval.error_code, "no_test_written")
        self.assertEqual(state.eval_count, 0)

        unknown = tb.execute("not_a_real_tool", {})
        self.assertFalse(unknown.ok)
        self.assertEqual(unknown.error_code, "unknown_action")

        # Structured write sets pending flag; structured run evaluates and clears pending flag
        good_c = "#include <kunit/test.h>\n/* STRUCTURED */\nkunit_test_suite(s);\n"
        w_res = tb.execute("write_test_file", {"code": good_c})
        self.assertTrue(w_res.ok)
        self.assertTrue(w_res.wrote_candidate)
        self.assertFalse(w_res.ran_evaluation)
        self.assertTrue(state.unevaluated_code_pending)
        self.assertEqual(tb.latest_code, state.latest_code)

        r_res = tb.execute("run_kunit_and_parse", {})
        self.assertTrue(r_res.ok)
        self.assertTrue(r_res.ran_evaluation)
        self.assertFalse(state.unevaluated_code_pending)
        self.assertEqual(state.eval_count, 1)
        self.assertIs(tb.best_eval, state.best_eval)
        self.assertEqual(tb.best_code, state.best_code)

        # Direct legacy assignment on toolbox updates state (backward compatibility with old tests)
        tb.best_code = "/* OVERRIDDEN */"
        self.assertEqual(state.best_code, "/* OVERRIDDEN */")

    def test_distinguishes_raw_cleaned_sent_and_training_export_views(self) -> None:
        task = get_task_by_id("p1_easy_rtc_lib")
        big_header = "\n".join(
            f"int rtc_sym_{i:04d}(int x); /* {'Y' * 30} */" for i in range(1, 220)
        )
        (self.kernel_dir / "include" / "linux" / "huge.h").write_text(big_header, encoding="utf-8")

        v1_c = "#include <kunit/test.h>\n/* DRAFT_V1 */\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"
        v2_c = "#include <kunit/test.h>\n/* FINAL_V2 */\nkunit_test_suite(s);\nMODULE_LICENSE(\"GPL\");\n"

        # Turn 1: <think> + hallucinated continuation + bulky read_file
        raw_t1 = (
            "<think>Private chain of thought</think>\n"
            '```json\n{"thought": "Read huge header", "action": "read_file", '
            '"args": {"path": "include/linux/huge.h", "start_line": 1, "end_line": 220}}\n```\n'
            "### USER\nTool result (read_file): HALLUCINATED FAKE CONTINUATION"
        )
        responses = [
            raw_t1,
            "Completely unformatted chat text with no JSON!",
            f'```json\n{{"thought": "Write v1", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{v1_c}\n```',
            f'```json\n{{"thought": "Write v2", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{v2_c}\n```',
            '```json\n{"thought": "Done", "action": "finish", "args": {"summary": "v2 ready"}}\n```',
        ]
        llm = _RecordingMockLLM(responses)
        res = run_agent_on_task(
            task=task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "out_views.c",
            max_turns=8,
            evaluator_fn=lambda t, c: _passing_eval(t, line_cov=90.0),
            verbose=False,
            compact_context=True,
        )

        # Every LLM call produced exactly one TurnRecord
        self.assertEqual(len(res.trajectory), llm.call_count)
        self.assertEqual(res.turns_used, 5)

        # 1. Original raw model output vs 2. Protocol-cleaned output
        tr0 = res.trajectory[0]
        self.assertEqual(tr0.model_raw_output, raw_t1)
        self.assertIn("<think>Private chain of thought</think>", tr0.model_raw_output)
        self.assertIn("HALLUCINATED FAKE CONTINUATION", tr0.model_raw_output)
        self.assertNotIn("<think>", tr0.cleaned_output)
        self.assertNotIn("HALLUCINATED FAKE CONTINUATION", tr0.cleaned_output)
        self.assertEqual(tr0.cleaned_output, tr0.raw_output)
        self.assertEqual(tr0.reasoning_text, "Private chain of thought")

        # 3. Actual model-facing context messages (compacted + superseded + turn hints + raw FORMAT ERROR)
        self.assertGreaterEqual(res.context_compaction_count, 1)
        self.assertGreaterEqual(res.context_superseded_code_count, 1)
        self.assertTrue(
            any("[compacted earlier tool output" in m["content"] for m in res.final_context_messages)
        )
        self.assertTrue(
            any(SUPERSEDED_CODE_PLACEHOLDER in m["content"] for m in res.final_context_messages)
        )
        self.assertTrue(
            any(m["content"].startswith("FORMAT ERROR:") for m in res.final_context_messages)
        )
        self.assertIn("[Turns remaining: 7]", tr0.user_feedback_sent)

        # Compaction & superseding MUST NOT pollute trajectory TurnRecords!
        self.assertIn("rtc_sym_0180", tr0.observation)
        self.assertNotIn("[compacted earlier tool output", tr0.observation)
        self.assertIn("DRAFT_V1", res.trajectory[2].cleaned_output)

        # 4. Training-filtered export explicitly flags all divergences from exact request replay
        sample = res.export_training_sample(include_parse_errors=False)
        self.assertEqual(sample["messages"], res.to_chat_messages(include_parse_errors=False))
        self.assertFalse(sample["exact_request_replay"])
        self.assertEqual(sample["parse_error_turns_excluded"], 1)
        diffs = set(sample["differences_from_model_requests"])
        self.assertIn("parse_errors_filtered", diffs)
        self.assertIn("context_compacted_during_run", diffs)
        self.assertIn("earlier_code_superseded_during_run", diffs)
        self.assertIn("raw_output_cleaned_for_training", diffs)
        self.assertIn("turn_hints_omitted", diffs)

        # Including parse errors still notes normalized wrapper & other divergences
        sample_all = res.export_training_sample(include_parse_errors=True)
        self.assertFalse(sample_all["exact_request_replay"])
        self.assertNotIn("parse_errors_filtered", sample_all["differences_from_model_requests"])
        self.assertIn("observation_wrapper_normalized", sample_all["differences_from_model_requests"])

        # JSON roundtrip preserves all 4 views & legacy dict loads cleanly with unrecorded-history flag
        reloaded = TaskRunResult.from_dict(json.loads(json.dumps(res.to_dict())))
        self.assertEqual(reloaded.trajectory[0].model_raw_output, raw_t1)
        self.assertEqual(reloaded.trajectory[0].cleaned_output, tr0.cleaned_output)
        self.assertEqual(reloaded.final_context_messages, res.final_context_messages)
        self.assertEqual(reloaded.context_compaction_count, res.context_compaction_count)

        legacy_dict = {
            "mode": "agent",
            "task_id": task.task_id,
            "tier": task.tier,
            "target_file": task.target_file,
            "backend": "mock",
            "model": "legacy-model",
            "turns_used": 1,
            "eval_calls": 1,
            "wall_seconds": 0.5,
            "total_tokens": 20,
            "eval_result": _passing_eval(task).to_dict(),
            "final_code": v2_c,
            "finish_reason": "agent_finished",
            "system_prompt": "SYS",
            "initial_user_prompt": "INIT",
            "trajectory": [
                {
                    "turn": 1,
                    "thought": "done",
                    "action": "finish",
                    "args_summary": {},
                    "observation": "Finished.",
                    "raw_output": "LEGACY_FINISH",
                }
            ],
        }
        legacy_loaded = TaskRunResult.from_dict(legacy_dict)
        legacy_sample = legacy_loaded.export_training_sample()
        self.assertFalse(legacy_sample["exact_request_replay"])
        self.assertIn("model_request_history_unrecorded", legacy_sample["differences_from_model_requests"])

        # Exact single-turn finish with full provenance reports exact_request_replay=True
        exact_res = TaskRunResult(
            mode="agent",
            task_id=task.task_id,
            tier=task.tier,
            target_file=task.target_file,
            backend="mock",
            model="m",
            turns_used=1,
            eval_calls=1,
            wall_seconds=0.1,
            total_tokens=5,
            eval_result=_passing_eval(task),
            system_prompt="SYS",
            initial_user_prompt="INIT",
            final_context_messages=[{"role": "user", "content": "INIT"}],
            trajectory=[
                TurnRecord(
                    turn=1,
                    thought="done",
                    action="finish",
                    args_summary={"summary": "ok"},
                    observation="Finished.",
                    raw_output="CLEAN_FINISH",
                    cleaned_output="CLEAN_FINISH",
                    model_raw_output="CLEAN_FINISH",
                    user_feedback_sent="",
                    sent_message_count=1,
                )
            ],
        )
        exact_sample = exact_res.export_training_sample()
        self.assertTrue(exact_sample["exact_request_replay"])
        self.assertEqual(exact_sample["differences_from_model_requests"], [])

    def test_pure_policy_context_and_llm_error_handling(self) -> None:
        policy = AgentPolicy()
        state = AgentState(max_turns=4)
        begin_turn(state, 1)

        # Parse error decision
        d_err = policy.decide_turn(state, ParsedAction(thought="", action="", parse_error="bad json"))
        self.assertEqual(d_err.kind, "parse_error")

        # Finish with zero evals -> rejected
        d_no_eval = policy.decide_turn(state, ParsedAction(thought="stop", action="finish"))
        self.assertEqual(d_no_eval.kind, "reject_finish")
        self.assertEqual(d_no_eval.recorded_action, "finish_rejected_no_eval")

        # Pending code triggers auto_eval_before_finish and final safeguard
        state.latest_code = "/* code */"
        state.unevaluated_code_pending = True
        self.assertTrue(policy.should_run_final_safeguard(state))
        d_auto = policy.decide_turn(state, ParsedAction(thought="stop", action="finish"))
        self.assertEqual(d_auto.kind, "auto_eval_before_finish")

        # Context request returns isolated snapshots & emits turn hints accurately
        ctx = AgentContext(
            system_prompt="SYS",
            initial_prompt="INIT",
            compact_context=True,
            exempt_path="drivers/rtc/lib.c",
        )
        req1 = ctx.request(state)
        req1["messages"].append({"role": "user", "content": "EXTERNAL_MUTATION"})
        self.assertEqual(len(ctx.messages), 1)

        begin_turn(state, 3)  # remaining == 1 with pending code
        hint_last = build_turn_hint(state, "write_test_file")
        self.assertIn("call `run_kunit_and_parse` now", hint_last)

        state.unevaluated_code_pending = False
        state.eval_count = 0
        hint_read = build_turn_hint(state, "read_file")
        self.assertIn("call `write_and_run_test` on your next turn", hint_read)

        # LLM exception propagates from run_agent_on_task and is handled as runtime_error by experiment runner
        task = get_task_by_id("p1_easy_rtc_lib")

        def failing_llm(idx: int, messages: List[Dict[str, str]]) -> str:
            del messages
            if idx == 0:
                return '```json\n{"thought": "read", "action": "read_file", "args": {"path": "include/linux/rtc.h"}}\n```'
            raise RuntimeError("Simulated LLM 503 outage")

        with self.assertRaisesRegex(RuntimeError, "Simulated LLM 503 outage"):
            run_agent_on_task(
                task=task,
                llm=MockLLMClient(failing_llm),
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_test_path=self.root / "err.c",
                max_turns=4,
                evaluator_fn=lambda t, c: _passing_eval(t),
                verbose=False,
            )

        out_dir = self.root / "exp_llm_err"
        rep = run_benchmark_experiment(
            tasks=[task],
            llm=MockLLMClient(failing_llm),
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_dir=out_dir,
            modes=["agent"],
            max_turns=4,
            evaluator_fn=lambda t, c: _passing_eval(t),
            resume=False,
        )
        self.assertEqual(rep["agent_results"][0]["finish_reason"], "runtime_error")

        # Baseline also populates model_raw_output, final_code_sha256, and replay metadata
        b_res = run_baseline_on_task(
            task=task,
            llm=MockLLMClient(["```c\n#include <kunit/test.h>\nkunit_test_suite(s);\n```"]),
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            output_test_path=self.root / "base.c",
            evaluator_fn=lambda t, c: _passing_eval(t),
        )
        self.assertEqual(b_res.final_code_sha256, code_sha256(b_res.final_code))
        self.assertEqual(b_res.trajectory[0].model_raw_output, b_res.trajectory[0].raw_output)
        b_sample = b_res.export_training_sample()
        self.assertFalse(b_sample["exact_request_replay"])
        self.assertIn("synthetic_post_eval_observation_appended", b_sample["differences_from_model_requests"])


if __name__ == "__main__":
    unittest.main()
