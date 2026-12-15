"""Local macOS unit tests for Phase 1 Step 3 (Agent v3 fixes + Mutation Testing)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.agent.llm_client import MockLLMClient
from src.agent.loop import run_agent_on_task
from src.agent.protocol import parse_agent_output
from src.benchmark.evaluate_kunit import EvalResult
from src.benchmark.mutation_eval import (
    apply_mutant_to_text,
    generate_mutants,
    run_mutation_benchmark,
)
from src.benchmark.parsers import parse_ktap_output
from src.benchmark.tasks import get_task_by_id
from src.prompts.kunit_prompts import build_agent_initial_prompt, get_agent_system_prompt
from src.tools.kernel_tools import KernelToolBox, format_eval_for_agent


class TestStep3AgentV3Fixes(unittest.TestCase):
    def test_ktap_parser_captures_multiline_expected_and_panic_rip(self):
        log = """
[    0.500] KTAP version 1
[    0.501] 1..1
[    0.502]     KTAP version 1
[    0.503]     # Subtest: clk_div_suite
[    0.504]     1..2
[    0.505]     # test_get_val_pow2: EXPECTATION FAILED at drivers/kunit_agent_slot/agent_test.c:294
[    0.506]     Expected divider_get_val(100, 50, NULL, 4, CLK_DIVIDER_POWER_OF_TWO) == 2, but
[    0.507]         divider_get_val(...) == 1 (0x1)
[    0.508]         2 == 2 (0x2)
[    0.509]         not ok 1 test_get_val_pow2
[    0.510]         ok 2 test_ok_case
[    0.511]     # Totals: pass:1 fail:1 skip:0 total:2
[    0.520] BUG: kernel NULL pointer dereference, address: 0000000000000050
[    0.521] Oops: 0000 [#1] PREEMPT NOPTI
[    0.522] RIP: 0010:clk_hw_get_num_parents+0x5/0x20
[    0.523] Call Trace:
[    0.524]  clk_mux_val_to_index+0x34/0x110
"""
        res = parse_ktap_output(log)
        self.assertEqual(res.tests_run, 2)
        self.assertEqual(res.tests_passed, 1)
        self.assertEqual(res.tests_failed, 1)
        diag_text = "\n".join(res.failure_diagnostics)
        self.assertIn("EXPECTATION FAILED at drivers/kunit_agent_slot/agent_test.c:294", diag_text)
        self.assertIn("Expected divider_get_val", diag_text)
        self.assertIn("divider_get_val(...) == 1 (0x1)", diag_text)
        panic_text = "\n".join(res.panic_lines)
        self.assertTrue(res.kernel_panic)
        self.assertIn("RIP: 0010:clk_hw_get_num_parents+0x5/0x20", panic_text)
        self.assertIn("clk_mux_val_to_index+0x34/0x110", panic_text)

    def test_single_file_search_and_self_test_read_and_snippets(self):
        task = get_task_by_id("p1_easy_rtc_lib")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            (kdir / "drivers" / "rtc" / "lib.c").write_text(
                "int rtc_month_days(unsigned m, unsigned y) {\n"
                "    if (m > 11)\n"
                "        return -22;\n"
                "    return 30;\n"
                "}\n",
                encoding="utf-8",
            )
            (kdir / "drivers" / "rtc" / "lib_test.c").write_text(
                "/* upstream test */\n", encoding="utf-8"
            )

            tb = KernelToolBox(
                task=task,
                kernel_dir=kdir,
                build_dir=bdir,
                candidate_test_path=root / "cand_test.c",
            )
            # Single-file search_code MUST work (previously silently returned No matches without -H!)
            single_hit = tb.search_code("rtc_month_days", "drivers/rtc/lib.c")
            self.assertIn("drivers/rtc/lib.c:1:", single_hit)

            # Upstream test remains strictly blocked
            self.assertIn("blocked", tb.read_file("drivers/rtc/lib_test.c").lower())

            # Agent MUST be allowed to read back its OWN candidate test via agent_test.c
            cand_code = "line1\nline2\nKUNIT_EXPECT_EQ(test, rtc_month_days(1, 2024), 99);\nline4\n"
            tb.write_test_file(cand_code)
            self_read = tb.read_file("drivers/kunit_agent_slot/agent_test.c", 1, 10)
            self.assertIn("KUNIT_EXPECT_EQ", self_read)
            self.assertNotIn("blocked", self_read.lower())

            # format_eval_for_agent attaches failing code snippets AND uncovered source preview
            fail_ev = EvalResult(
                task_id=task.task_id,
                target_file=task.target_file,
                compiled=True,
                kunit_passed=False,
                tests_run=1,
                tests_passed=0,
                tests_failed=1,
                failure_diagnostics=["# t1: EXPECTATION FAILED at drivers/kunit_agent_slot/agent_test.c:3"],
            )
            fb_fail = json.loads(format_eval_for_agent(fail_ev, candidate_code=cand_code, kernel_dir=kdir))
            self.assertIn("failing_test_code_snippets", fb_fail)
            self.assertIn(">>   3: KUNIT_EXPECT_EQ", fb_fail["failing_test_code_snippets"][0])

            pass_low_ev = EvalResult(
                task_id=task.task_id,
                target_file=task.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                line_coverage_pct=50.0,
                lines_covered=2,
                lines_total=4,
                uncovered_lines=[2, 3],
            )
            fb_cov = json.loads(format_eval_for_agent(pass_low_ev, candidate_code=cand_code, kernel_dir=kdir))
            self.assertIn("uncovered_source_preview", fb_cov)
            self.assertIn("if (m > 11)", fb_cov["uncovered_source_preview"][0])

    def test_write_and_run_test_protocol_and_coverage_nudge(self):
        task = get_task_by_id("p1_easy_rtc_lib")
        c_low = """#include <kunit/test.h>
static void t1(struct kunit *test) { KUNIT_EXPECT_TRUE(test, true); }
static struct kunit_case cases[] = { KUNIT_CASE(t1), {} };
static struct kunit_suite suite = { .name = "s", .test_cases = cases };
kunit_test_suite(suite);
MODULE_LICENSE("GPL");
"""
        c_high = c_low.replace("true", "1 == 1 /* high_cov */")

        parsed = parse_agent_output(
            f'```json\n{{"thought": "write & run", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{c_low}\n```'
        )
        self.assertIsNone(parsed.parse_error)
        self.assertEqual(parsed.action, "write_and_run_test")
        self.assertIn("kunit_test_suite", parsed.args["code"])

        # Turn 1: write_and_run_test (passes with 50% line cov)
        # Turn 2: finish -> REJECTED ONCE by coverage nudge (<75%)
        # Turn 3: write_and_run_test (passes with 95% line cov)
        # Turn 4: finish -> ACCEPTED
        responses = [
            f'```json\n{{"thought": "initial test", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{c_low}\n```',
            '```json\n{"thought": "done early", "action": "finish", "args": {"summary": "early"}}\n```',
            f'```json\n{{"thought": "cover remaining lines", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{c_high}\n```',
            '```json\n{"thought": "high cov done", "action": "finish", "args": {"summary": "95% cov"}}\n```',
        ]

        def mock_eval(t, code: str) -> EvalResult:
            if "high_cov" in code:
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=True,
                    kunit_passed=True,
                    tests_run=2,
                    tests_passed=2,
                    line_coverage_pct=95.0,
                    lines_covered=19,
                    lines_total=20,
                    uncovered_lines=[20],
                )
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                line_coverage_pct=50.0,
                lines_covered=10,
                lines_total=20,
                uncovered_lines=[2, 3],
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            (kdir / "drivers" / "rtc" / "lib.c").write_text(
                "int rtc_month_days(unsigned m, unsigned y) {\n"
                "    if (m > 11)\n"
                "        return -22;\n"
                "    return 30;\n"
                "}\n"
            )
            res = run_agent_on_task(
                task=task,
                llm=MockLLMClient(responses),
                kernel_dir=kdir,
                build_dir=bdir,
                output_test_path=root / "out.c",
                max_turns=8,
                evaluator_fn=mock_eval,
                verbose=False,
                include_driver_guide=True,
                coverage_target_pct=75.0,
            )
            self.assertEqual(res.trajectory[0].action, "write_and_run_test")
            self.assertEqual(res.trajectory[1].action, "finish_rejected_low_coverage")
            self.assertEqual(res.trajectory[2].action, "write_and_run_test")
            self.assertEqual(res.trajectory[3].action, "finish")
            self.assertEqual(res.eval_calls, 2)
            self.assertEqual(res.eval_result.line_coverage_pct, 95.0)

    def test_driver_guide_and_large_file_function_index(self):
        sys_prompt = get_agent_system_prompt(include_driver_guide=True)
        self.assertIn("Linux 6.12 Driver KUnit Testing Field Guide", sys_prompt)
        self.assertIn("thermal_zone_device", sys_prompt)

        task = get_task_by_id("p1_hard_swnode")
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp) / "linux"
            (kdir / "drivers" / "base").mkdir(parents=True)
            filler = "\n".join(f"/* pad line {i} */" for i in range(1, 501))
            src = filler + "\nint software_node_register(const struct software_node *node)\n{\n    return 0;\n}\n"
            (kdir / "drivers" / "base" / "swnode.c").write_text(src, encoding="utf-8")

            prompt = build_agent_initial_prompt(task, kdir, max_turns=12)
            self.assertIn("Target Function Line Index", prompt)
            self.assertIn("`software_node_register` -> line 501", prompt)

    def test_v31_macro_expansion_gcc_trace_and_truncated_c_detection(self):
        from src.benchmark.parsers import parse_gcc_errors

        gcc_log = """
/content/work/linux-6.12/include/kunit/test.h:773:37: error: invalid initializer
  773 |         const typeof(left) __left = (left); \\
/content/work/linux-6.12/include/kunit/test.h:810:9: note: in expansion of macro 'KUNIT_BINARY_EQ_ASSERTION'
/content/work/linux-6.12/drivers/kunit_agent_slot/agent_test.c:312:9: note: in expansion of macro 'KUNIT_EXPECT_EQ'
  312 |         KUNIT_EXPECT_EQ(test, name_buf, "hello");
"""
        errs = parse_gcc_errors(gcc_log)
        self.assertEqual(len(errs), 1)
        self.assertIn("agent_test.c:312:9", errs[0])
        self.assertIn("KUNIT_EXPECT_EQ(test, name_buf", errs[0])

        truncated = '```json\n{"thought": "fix", "action": "write_and_run_test", "args": {}}\n```\n```c\n#include <kunit/test.h>\nint x = 1;'
        parsed = parse_agent_output(truncated)
        self.assertIsNotNone(parsed.parse_error)
        self.assertIn("OUTPUT TRUNCATED", parsed.parse_error)


class TestStep3MutationEvaluator(unittest.TestCase):
    def test_generate_diverse_mutants_and_safe_restore(self):
        task = get_task_by_id("p1_easy_rtc_lib")
        driver_c = """// comment with == and return -EINVAL;
#include <linux/rtc.h>

int rtc_valid_tm(struct rtc_time *tm)
{
\tif (tm->tm_year < 70 || tm->tm_mon >= 12)
\t\treturn -EINVAL;
\tif (tm->tm_mday == 0)
\t\treturn -EINVAL;
\tfor (int i = 0; i < 10; i++)
\t\tcontinue;
\treturn 0;
}

bool rtc_check_flag(unsigned int v)
{
\tunsigned int shifted = v << 1;
\tif (shifted > 0)
\t\treturn true;
\treturn false;
}
"""
        mutants = generate_mutants(driver_c, task, max_mutants=5)
        self.assertGreaterEqual(len(mutants), 4)
        ops = {m.operator for m in mutants}
        self.assertIn("ERRNO_TO_ZERO", ops)
        # Never mutate comment lines or for-loop headers
        for m in mutants:
            self.assertNotIn("for (", m.original_line)
            self.assertNotIn("// comment", m.original_line)
            mutated_full = apply_mutant_to_text(driver_c, m)
            self.assertNotEqual(mutated_full, driver_c)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            target_file = kdir / "drivers" / "rtc" / "lib.c"
            target_file.write_text(driver_c, encoding="utf-8")

            # Fake suites: weak_suite passes everything (0% killed); strong_suite kills ERRNO_TO_ZERO & EQUALITY_FLIP
            weak_dir = root / "weak"
            strong_dir = root / "strong"
            weak_dir.mkdir()
            strong_dir.mkdir()
            (weak_dir / f"{task.task_id}_test.c").write_text("/* weak */", encoding="utf-8")
            (strong_dir / f"{task.task_id}_test.c").write_text("/* strong */", encoding="utf-8")

            def fake_mut_eval(t, test_code: str, drv_path: Path) -> EvalResult:
                cur_drv = drv_path.read_text(encoding="utf-8")
                is_mutated = cur_drv != driver_c
                if not is_mutated:
                    return EvalResult(
                        task_id=t.task_id, target_file=t.target_file,
                        compiled=True, kunit_passed=True, tests_run=3, tests_passed=3,
                    )
                if "strong" in test_code and ("return 0;\n\tif (tm->tm_mday" in cur_drv or "!=" in cur_drv or "&&" in cur_drv):
                    return EvalResult(
                        task_id=t.task_id, target_file=t.target_file,
                        compiled=True, kunit_passed=False, tests_run=3, tests_passed=2,
                        tests_failed=1, failed_cases=["test_invalid_tm"],
                    )
                return EvalResult(
                    task_id=t.task_id, target_file=t.target_file,
                    compiled=True, kunit_passed=True, tests_run=3, tests_passed=3,
                )

            out_dir = root / "mut_out"
            rep = run_mutation_benchmark(
                tasks=[task],
                suite_dirs={"weak": weak_dir, "strong": strong_dir},
                kernel_dir=kdir,
                build_dir=bdir,
                output_dir=out_dir,
                max_mutants=5,
                resume=True,
                evaluator_fn=fake_mut_eval,
            )
            # Original driver file MUST be restored byte-for-byte!
            self.assertEqual(target_file.read_text(encoding="utf-8"), driver_c)
            self.assertEqual(rep["summary"]["weak"]["mutants_killed"], 0)
            self.assertGreater(rep["summary"]["strong"]["mutants_killed"], 0)
            self.assertTrue((out_dir / "mutation_report.md").exists())
            self.assertTrue((out_dir / "mutation_report.json").exists())

    def test_hardware_register_mutation_operators_for_clk_gate_style_code(self):
        task = get_task_by_id("p1_med_clk_gate")
        clk_gate_like = """#include <linux/clk-provider.h>
static void clk_gate_endisable(struct clk_hw *hw, int enable)
{
\tu32 reg = 0;
\tif (gate->flags & CLK_GATE_SET_TO_DISABLE)
\t\tset ^= 1;
\tif (set)
\t\treg |= BIT(gate->bit_idx);
\telse
\t\treg &= ~BIT(gate->bit_idx);
}
unsigned long clk_fixed_recalc(struct clk_hw *hw)
{
\treturn fixed->fixed_rate;
}
"""
        muts = generate_mutants(clk_gate_like, task, max_mutants=5)
        ops = {m.operator for m in muts}
        self.assertIn("IF_BITMASK_NEGATE", ops)
        self.assertIn("BITWISE_ASSIGN_FLIP", ops)
        self.assertIn("RETURN_FIELD_ZERO", ops)


class TestUnifiedCLI(unittest.TestCase):
    def test_cli_help_and_list_tasks(self):
        from src import cli

        self.assertEqual(cli.main(["--help"]), 0)
        self.assertEqual(cli.main(["list-tasks", "--tier", "easy"]), 0)
        self.assertEqual(cli.main(["unknown-cmd"]), 2)


if __name__ == "__main__":
    unittest.main()
