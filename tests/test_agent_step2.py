"""Local macOS unit tests for Step 2 Agent tools, protocol parser, LLM clients, and ReAct loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.agent.llm_client import MockLLMClient, create_llm_client
from src.agent.protocol import extract_c_code_block, parse_agent_output
from src.benchmark.evaluate_kunit import EvalResult
from src.benchmark.run_experiment import run_benchmark_experiment
from src.benchmark.tasks import get_task_by_id
from src.tools.kernel_tools import KernelToolBox, is_blocked_test_path


class TestAntiLeakTools(unittest.TestCase):
    def test_blocked_paths_and_allowed_headers(self):
        task = get_task_by_id("p1_easy_rtc_lib")
        self.assertTrue(is_blocked_test_path("drivers/rtc/lib_test.c", task))
        self.assertTrue(is_blocked_test_path("lib/math/rational-test.c", task))
        self.assertTrue(is_blocked_test_path("drivers/base/regmap/regmap-kunit.c", task))
        self.assertTrue(is_blocked_test_path("drivers/gpu/drm/tests/drm_rect_test.c", task))
        self.assertTrue(is_blocked_test_path("lib/kunit/test.c", task))

        # Must allow public KUnit headers and target driver source
        self.assertFalse(is_blocked_test_path("include/kunit/test.h", task))
        self.assertFalse(is_blocked_test_path("include/kunit/device.h", task))
        self.assertFalse(is_blocked_test_path("include/linux/rtc.h", task))
        self.assertFalse(is_blocked_test_path("drivers/rtc/lib.c", task))

    def test_read_and_search_block_leakage_and_traversal(self):
        task = get_task_by_id("p1_easy_rtc_lib")
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp) / "linux"
            bdir = Path(tmp) / "build"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            (kdir / "include" / "linux").mkdir(parents=True)
            (kdir / "drivers" / "rtc" / "lib.c").write_text(
                "int rtc_month_days(unsigned int month, unsigned int year) { return 30; }\n",
                encoding="utf-8",
            )
            (kdir / "drivers" / "rtc" / "lib_test.c").write_text(
                "/* SECRET UPSTREAM REFERENCE TEST rtc_month_days */\n",
                encoding="utf-8",
            )
            (kdir / "include" / "linux" / "rtc.h").write_text(
                "int rtc_month_days(unsigned int month, unsigned int year);\n",
                encoding="utf-8",
            )

            tb = KernelToolBox(
                task=task,
                kernel_dir=kdir,
                build_dir=bdir,
                candidate_test_path=Path(tmp) / "cand.c",
            )
            # Blocked upstream test
            blocked = tb.read_file("drivers/rtc/lib_test.c")
            self.assertIn("blocked", blocked.lower())
            # Blocked path traversal
            escape = tb.read_file("../../etc/passwd")
            self.assertIn("escapes", escape.lower())
            # Allowed read
            ok_read = tb.read_file("include/linux/rtc.h", 1, 10)
            self.assertIn("rtc_month_days", ok_read)
            # Search must return lib.c but NEVER lib_test.c
            srch = tb.search_code("rtc_month_days", "drivers/rtc")
            self.assertIn("drivers/rtc/lib.c", srch)
            self.assertNotIn("lib_test.c", srch)


class TestProtocolParser(unittest.TestCase):
    def test_hybrid_write_test_file_with_fenced_c(self):
        output = """I will write the KUnit test now.
```json
{
  "thought": "Write initial RTC unit tests.",
  "action": "write_test_file",
  "args": {}
}
```
```c
#include <kunit/test.h>
#include <linux/rtc.h>
static void t1(struct kunit *test) {
    KUNIT_EXPECT_STREQ(test, "quoted \\"str\\"", "quoted \\"str\\"");
}
kunit_test_suite(s);
```
"""
        parsed = parse_agent_output(output)
        self.assertIsNone(parsed.parse_error)
        self.assertEqual(parsed.action, "write_test_file")
        self.assertIn("KUNIT_EXPECT_STREQ", parsed.args["code"])

    def test_recover_bare_c_block_without_json(self):
        output = "Here is the fixed code:\n```c\n#include <kunit/test.h>\nkunit_test_suite(x);\n```"
        parsed = parse_agent_output(output)
        self.assertIsNone(parsed.parse_error)
        self.assertEqual(parsed.action, "write_test_file")
        self.assertIn("kunit_test_suite", parsed.args["code"])

    def test_invalid_output_returns_parse_error(self):
        parsed = parse_agent_output("Just chatting with no JSON and no code.")
        self.assertIsNotNone(parsed.parse_error)
        self.assertIsNone(extract_c_code_block("no fenced blocks"))

    def test_hallucinated_multiturn_continuation_is_truncated(self):
        hallucinated = """```json
{"thought": "Write tests", "action": "write_test_file", "args": {"code": "broken json
}
```
```c
#include <kunit/test.h>
kunit_test_suite(real_suite);
```

### USER
Tool result (write_test_file): Saved.

### ASSISTANT
```json
{"thought": "All tests passed!", "action": "finish", "args": {"summary": "Fake 100%"}}
```
"""
        parsed = parse_agent_output(hallucinated)
        self.assertIsNone(parsed.parse_error)
        # Must NEVER jump to the hallucinated finish block after ### USER!
        self.assertEqual(parsed.action, "write_test_file")
        self.assertIn("real_suite", parsed.args["code"])


class TestLLMClientFactory(unittest.TestCase):
    def test_backends_configuration(self):
        c1 = create_llm_client("colab_ai")
        self.assertEqual(c1.backend_name, "colab_ai")

        c2 = create_llm_client("deepseek", api_key="sk-test-placeholder")
        self.assertEqual(c2.backend_name, "deepseek")
        self.assertEqual(c2.model, "deepseek-chat")
        self.assertEqual(c2.base_url, "https://api.deepseek.com/v1")

        c3 = create_llm_client(
            "openai_compat",
            model="Qwen/Qwen2.5-Coder-14B-Instruct",
            base_url="http://127.0.0.1:8000/v1",
        )
        self.assertEqual(c3.backend_name, "openai_compat")
        self.assertEqual(c3.model, "Qwen/Qwen2.5-Coder-14B-Instruct")


class TestEndToEndSelfRepairExperiment(unittest.TestCase):
    def test_baseline_fails_and_agent_self_repairs_to_pass(self):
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

        # Scripted responses:
        # Call 0: Baseline -> emits buggy_c (fails to compile)
        # Call 1: Agent Turn 1 -> reads header include/linux/rtc.h
        # Call 2: Agent Turn 2 -> writes buggy_c
        # Call 3: Agent Turn 3 -> runs KUnit (gets compile error)
        # Call 4: Agent Turn 4 -> writes fixed_c
        # Call 5: Agent Turn 5 -> runs KUnit (passes with 88.5% line coverage)
        # Call 6: Agent Turn 6 -> finish
        responses = [
            f"```c\n{buggy_c}\n```",
            '```json\n{"thought": "Inspect rtc.h", "action": "read_file", "args": {"path": "include/linux/rtc.h", "start_line": 1, "end_line": 20}}\n```',
            f'```json\n{{"thought": "Write draft test", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{buggy_c}\n```',
            '```json\n{"thought": "Run KUnit", "action": "run_kunit_and_parse", "args": {}}\n```',
            f'```json\n{{"thought": "Fix missing_fn with rtc_month_days", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{fixed_c}\n```',
            '```json\n{"thought": "Verify fixed test", "action": "run_kunit_and_parse", "args": {}}\n```',
            '```json\n{"thought": "All tests pass with high coverage", "action": "finish", "args": {"summary": "Passed with 88.5% coverage"}}\n```',
        ]
        mock_llm = MockLLMClient(responses)

        def mock_eval(t, code: str) -> EvalResult:
            if "missing_fn" in code:
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=False,
                    kunit_passed=False,
                    build_seconds=8.0,
                    gcc_errors=["agent_test.c:2:60: error: implicit declaration of function 'missing_fn'"],
                )
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                tests_failed=0,
                line_coverage_pct=88.5,
                lines_covered=46,
                lines_total=52,
                branch_coverage_pct=70.0,
                branches_covered=21,
                branches_total=30,
                coverage_tool="lcov",
                gcov_exported=True,
                build_seconds=22.0,
                run_seconds=3.5,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            outdir = root / "exp"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            (kdir / "include" / "linux").mkdir(parents=True)
            (kdir / "drivers" / "rtc" / "lib.c").write_text("int rtc_month_days(unsigned m, unsigned y) { return 29; }\n")
            (kdir / "include" / "linux" / "rtc.h").write_text("int rtc_month_days(unsigned m, unsigned y);\n")

            report = run_benchmark_experiment(
                tasks=[task],
                llm=mock_llm,
                kernel_dir=kdir,
                build_dir=bdir,
                output_dir=outdir,
                modes=["both"][:0] + ["baseline", "agent"],
                max_turns=8,
                selection_label="unit-test",
                evaluator_fn=mock_eval,
            )

            self.assertEqual(report["summary"]["baseline"]["compile_rate_pct"], 0.0)
            self.assertEqual(report["summary"]["agent"]["compile_rate_pct"], 100.0)
            self.assertEqual(report["summary"]["agent"]["pass_rate_pct"], 100.0)
            self.assertEqual(report["summary"]["agent"]["avg_line_coverage_pct"], 88.5)
            self.assertTrue((outdir / "report.json").exists())
            self.assertTrue((outdir / "report.md").exists())
            self.assertTrue((outdir / "trajectories" / "p1_easy_rtc_lib_agent.json").exists())

            traj = json.loads((outdir / "trajectories" / "p1_easy_rtc_lib_agent.json").read_text())
            self.assertEqual(traj["eval_calls"], 2)
            self.assertEqual(traj["finish_reason"], "agent_finished")

    def test_premature_finish_with_zero_evals_is_rejected(self):
        from src.agent.loop import run_agent_on_task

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
            '```json\n{"thought": "Hallucinated finish before writing code!", "action": "finish", "args": {"summary": "Fake 100%"}}\n```',
            f'```json\n{{"thought": "Okay, actually write tests now", "action": "write_test_file", "args": {{}}}}\n```\n```c\n{valid_c}\n```',
            '```json\n{"thought": "Run real eval", "action": "run_kunit_and_parse", "args": {}}\n```',
            '```json\n{"thought": "Verified!", "action": "finish", "args": {"summary": "Real pass"}}\n```',
        ]
        mock_llm = MockLLMClient(responses)

        def mock_eval(t, code: str) -> EvalResult:
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                line_coverage_pct=92.0,
                lines_covered=48,
                lines_total=52,
                branch_coverage_pct=80.0,
                branches_covered=24,
                branches_total=30,
                coverage_tool="lcov",
                gcov_exported=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            (kdir / "drivers" / "rtc" / "lib.c").write_text("int rtc_month_days(unsigned m, unsigned y) { return 29; }\n")

            res = run_agent_on_task(
                task=task,
                llm=mock_llm,
                kernel_dir=kdir,
                build_dir=bdir,
                output_test_path=root / "out.c",
                max_turns=6,
                evaluator_fn=mock_eval,
                verbose=False,
            )
            self.assertEqual(res.trajectory[0].action, "finish_rejected_no_eval")
            self.assertEqual(res.eval_calls, 1)
            self.assertTrue(res.eval_result.kunit_passed)
            self.assertEqual(res.eval_result.line_coverage_pct, 92.0)

    def test_checkpoint_resume_retries_runtime_error_and_renders_tier_summary(self):
        t_easy = get_task_by_id("p1_easy_rtc_lib")
        t_med = get_task_by_id("p1_med_clk_gate")
        valid_c = """#include <kunit/test.h>
static void t1(struct kunit *test) { KUNIT_EXPECT_TRUE(test, true); }
static struct kunit_case cases[] = { KUNIT_CASE(t1), {} };
static struct kunit_suite suite = { .name = "s", .test_cases = cases };
kunit_test_suite(suite);
MODULE_LICENSE("GPL");
"""

        # Run 1: t_easy baseline succeeds, t_med baseline raises transient error
        run1_calls = {"count": 0}

        def flaky_llm(idx, messages):
            run1_calls["count"] += 1
            if run1_calls["count"] == 2:
                raise RuntimeError("Simulated transient API timeout")
            return f"```c\n{valid_c}\n```"

        def mock_eval(t, code: str) -> EvalResult:
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                line_coverage_pct=80.0,
                lines_covered=8,
                lines_total=10,
                branch_coverage_pct=50.0,
                branches_covered=2,
                branches_total=4,
                coverage_tool="lcov",
                gcov_exported=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            outdir = root / "exp_resume"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            (kdir / "drivers" / "clk").mkdir(parents=True)
            (kdir / "drivers" / "rtc" / "lib.c").write_text("int f(void) { return 0; }\n")
            (kdir / "drivers" / "clk" / "clk-gate.c").write_text("int g(void) { return 0; }\n")

            rep1 = run_benchmark_experiment(
                tasks=[t_easy, t_med],
                llm=MockLLMClient(flaky_llm),
                kernel_dir=kdir,
                build_dir=bdir,
                output_dir=outdir,
                modes=["baseline"],
                max_turns=10,
                selection_label="easy+medium",
                evaluator_fn=mock_eval,
                resume=True,
            )
            self.assertEqual(rep1["baseline_results"][0]["finish_reason"], "completed")
            self.assertEqual(rep1["baseline_results"][1]["finish_reason"], "runtime_error")
            self.assertEqual(rep1["summary"]["baseline"]["passed_count"], 1)

            # Run 2 with resume=True: MUST skip cached t_easy (0 calls) and ONLY retry t_med (1 call)
            run2_llm = MockLLMClient([f"```c\n{valid_c}\n```"])
            rep2 = run_benchmark_experiment(
                tasks=[t_easy, t_med],
                llm=run2_llm,
                kernel_dir=kdir,
                build_dir=bdir,
                output_dir=outdir,
                modes=["baseline"],
                max_turns=10,
                selection_label="easy+medium",
                evaluator_fn=mock_eval,
                resume=True,
            )
            self.assertEqual(run2_llm.call_count, 1)
            self.assertEqual(rep2["summary"]["baseline"]["passed_count"], 2)
            self.assertIn("easy", rep2["summary"]["by_tier"]["baseline"])
            self.assertIn("medium", rep2["summary"]["by_tier"]["baseline"])

            md = (outdir / "report.md").read_text(encoding="utf-8")
            self.assertIn("## By Difficulty Tier", md)
            self.assertIn("`easy`", md)
            self.assertIn("`medium`", md)


if __name__ == "__main__":
    unittest.main()
