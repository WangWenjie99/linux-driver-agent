"""Offline unit tests for Milestone v1.2 (13-operator Mutation Engine + Agent v4 Loop)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.agent.llm_client import MockLLMClient
from src.agent.loop import run_agent_on_task
from src.benchmark.evaluate_kunit import (
    INLINE_TEST_FILENAME,
    EvalResult,
    mount_inline_kunit_test,
    unmount_inline_kunit_test,
)
from src.benchmark.mutation_eval import (
    classify_line_partition,
    generate_mutants,
    probe_dev_mutants,
    run_mutation_benchmark,
)
from src.benchmark.tasks import KUnitTask
from src.prompts.kunit_prompts import get_agent_system_prompt
from src.tools.kernel_tools import KernelToolBox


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


class TestV12MutationEngine(unittest.TestCase):
    def test_new_4_driver_operators_all_generate_valid_mutants(self):
        task = _make_rich_task()
        mutants = generate_mutants(RICH_DRIVER_C, task, max_mutants=25, partition="all")
        ops = {m.operator for m in mutants}
        self.assertIn("ERR_PTR_CORRUPT", ops)
        self.assertIn("IS_ERR_NEGATE", ops)
        self.assertIn("BIT_LITERAL_SHIFT", ops)
        self.assertIn("BOUNDARY_CONST_SHIFT", ops)
        self.assertIn("RELATIONAL_BOUNDARY", ops)

        # Verify BIT(31) shifts safely down to BIT(30) rather than undefined BIT(32)!
        bit_muts = [m for m in mutants if m.operator == "BIT_LITERAL_SHIFT"]
        for bm in bit_muts:
            self.assertNotIn("BIT(32)", bm.mutated_line)

    def test_strict_dev_vs_heldout_zero_line_overlap(self):
        task = _make_rich_task()
        dev_muts = generate_mutants(RICH_DRIVER_C, task, max_mutants=30, partition="dev")
        held_muts = generate_mutants(RICH_DRIVER_C, task, max_mutants=30, partition="heldout")
        self.assertGreater(len(dev_muts), 0)
        self.assertGreater(len(held_muts), 0)

        dev_lines = {m.line_no for m in dev_muts}
        held_lines = {m.line_no for m in held_muts}
        self.assertEqual(dev_lines & held_lines, set(), "Dev and Held-out partitions MUST NOT share lines!")
        for ln in dev_lines:
            self.assertEqual(classify_line_partition(task.task_id, ln), "dev")
        for ln in held_lines:
            self.assertEqual(classify_line_partition(task.task_id, ln), "heldout")

    def test_covered_lines_filtering_restricts_mutants_to_executed_lines(self):
        task = _make_rich_task()
        only_second_fn_lines = list(range(22, 32))
        muts = generate_mutants(
            RICH_DRIVER_C, task, max_mutants=20, partition="all", covered_lines=only_second_fn_lines
        )
        self.assertGreater(len(muts), 0)
        for m in muts:
            self.assertIn(m.line_no, only_second_fn_lines)
            self.assertEqual(m.enclosing_function, "drv_validate_range")

    def test_probe_dev_mutants_only_uses_dev_partition_and_restores_driver(self):
        task = _make_rich_task(mode="in_file_include")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            bdir.mkdir(parents=True)
            drv = kdir / task.target_file
            drv.write_text(RICH_DRIVER_C, encoding="utf-8")

            seen_lines = []

            def fake_inline_eval(t: KUnitTask, code: str, target_path: Path) -> EvalResult:
                # Simulate composing with in_file_include mount/unmount!
                mut_bytes, inline_p = mount_inline_kunit_test(target_path, code)
                try:
                    cur_lines = mut_bytes.decode("utf-8").splitlines()
                    orig_lines = RICH_DRIVER_C.splitlines()
                    diffs = [i + 1 for i, (a, b) in enumerate(zip(orig_lines, cur_lines)) if a != b]
                    seen_lines.extend(diffs)
                    # Pretend weak suite kills ERRNO_TO_ZERO / ERR_PTR_CORRUPT but lets boundary survive
                    mut_text = mut_bytes.decode("utf-8")
                    if "return 0;" in mut_text and "return -EINVAL;" not in mut_text:
                        return EvalResult(task_id=t.task_id, target_file=t.target_file, compiled=True, kunit_passed=False, tests_run=2, tests_passed=1, tests_failed=1)
                    if "HARDENED_BOUNDARY" in code and cur_lines != orig_lines:
                        return EvalResult(task_id=t.task_id, target_file=t.target_file, compiled=True, kunit_passed=False, tests_run=2, tests_passed=1, tests_failed=1)
                    return EvalResult(task_id=t.task_id, target_file=t.target_file, compiled=True, kunit_passed=True, tests_run=2, tests_passed=2)
                finally:
                    unmount_inline_kunit_test(target_path, mut_bytes, inline_p)

            res = probe_dev_mutants(
                task=task,
                test_code="#include <kunit/test.h>\n/* weak */\n",
                kernel_dir=kdir,
                build_dir=bdir,
                max_mutants=3,
                evaluator_fn=fake_inline_eval,
            )
            self.assertGreater(res.mutants_tested, 0)
            self.assertGreater(res.mutants_survived, 0)
            # Every probed line MUST be strictly in the 'dev' partition!
            for ln in seen_lines:
                self.assertEqual(classify_line_partition(task.task_id, ln), "dev")
            # Original driver bytes restored & inline file deleted!
            self.assertEqual(drv.read_text(encoding="utf-8"), RICH_DRIVER_C)
            self.assertFalse((drv.parent / INLINE_TEST_FILENAME).exists())

            # Hardened suite should achieve 100% dev kill score!
            res2 = probe_dev_mutants(
                task=task,
                test_code="#include <kunit/test.h>\n/* HARDENED_BOUNDARY */\n",
                kernel_dir=kdir,
                build_dir=bdir,
                max_mutants=3,
                evaluator_fn=fake_inline_eval,
            )
            self.assertEqual(res2.mutants_survived, 0)
            self.assertEqual(res2.dev_mutation_score_pct, 100.0)


class TestV12AgentV4Loop(unittest.TestCase):
    def test_agent_v4_two_stage_hardens_assertions_and_upgrades_best_code(self):
        task = _make_rich_task()
        sys_prompt = get_agent_system_prompt(include_driver_guide=True, mutation_guided=True)
        self.assertIn("Mutation-Guided Assertion Hardening (Agent v4)", sys_prompt)
        self.assertIn("probe_mutants", sys_prompt)

        weak_c = (
            "#include <kunit/test.h>\n"
            "static void t1(struct kunit *test) { KUNIT_EXPECT_TRUE(test, true); }\n"
            "static struct kunit_case cases[] = { KUNIT_CASE(t1), {} };\n"
            'static struct kunit_suite suite = { .name = "s", .test_cases = cases };\n'
            "kunit_test_suite(suite);\n"
        )
        hardened_c = weak_c.replace("true", "1 == 1 /* HARDENED_BOUNDARY */")

        # Turn 1: write weak_c (passes 100%, 90% cov)
        # Turn 2: finish -> REJECTED by Guardrail 4 (surviving Dev Mutants!)
        # Turn 3: write hardened_c (SAME 90% cov, SAME 1/1 pass count, STRONGER assertions!)
        # Turn 4: finish -> Guardrail 4 probes again -> 100% Dev Mutants killed -> ACCEPTED!
        responses = [
            f'```json\n{{"thought": "initial test", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{weak_c}\n```',
            '```json\n{"thought": "looks green", "action": "finish", "args": {"summary": "initial"}}\n```',
            f'```json\n{{"thought": "add exact boundary assertions", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{hardened_c}\n```',
            '```json\n{"thought": "now hardened", "action": "finish", "args": {"summary": "hardened"}}\n```',
        ]

        def mock_unmutated_eval(t: KUnitTask, code: str) -> EvalResult:
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                line_coverage_pct=90.0,
                lines_covered=18,
                lines_total=20,
                covered_lines=list(range(6, 30)),
                target_lines_total=20,
                target_lines_covered=18,
                target_line_coverage_pct=90.0,
            )

        def mock_mut_eval(t: KUnitTask, code: str, target_path: Path) -> EvalResult:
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
                )
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            bdir.mkdir(parents=True)
            (kdir / task.target_file).write_text(RICH_DRIVER_C, encoding="utf-8")

            res = run_agent_on_task(
                task=task,
                llm=MockLLMClient(responses),
                kernel_dir=kdir,
                build_dir=bdir,
                output_test_path=root / "out.c",
                max_turns=10,
                evaluator_fn=mock_unmutated_eval,
                mutant_evaluator_fn=mock_mut_eval,
                verbose=False,
                coverage_target_pct=75.0,
                mutation_guided=True,
                max_mutation_probes=2,
                mutation_probe_mutants=3,
            )
            self.assertEqual(res.trajectory[1].action, "finish_rejected_surviving_mutants")
            self.assertEqual(res.trajectory[3].action, "finish")
            self.assertEqual(res.mutation_probes_used, 2)
            self.assertEqual(res.dev_mutation_score_pct, 100.0)
            # CRITICAL: final_code MUST be the hardened_c version even though cov & test count were tied!
            self.assertIn("HARDENED_BOUNDARY", res.final_code)

    def test_agent_v4_never_regresses_best_code_if_stage2_edit_fails(self):
        task = _make_rich_task()
        good_c = "#include <kunit/test.h>\n/* GOOD_STAGE1 */\nkunit_test_suite(s);\n"
        broken_c = "#include <kunit/test.h>\n/* BROKEN_STAGE2 */\nkunit_test_suite(s);\n"

        responses = [
            f'```json\n{{"thought": "stage1", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{good_c}\n```',
            '```json\n{"thought": "finish", "action": "finish", "args": {"summary": "done"}}\n```',
            f'```json\n{{"thought": "broken hardening", "action": "write_and_run_test", "args": {{}}}}\n```\n```c\n{broken_c}\n```',
            '```json\n{"thought": "stop", "action": "finish", "args": {"summary": "stop"}}\n```',
        ]

        def mock_eval(t: KUnitTask, code: str) -> EvalResult:
            if "BROKEN_STAGE2" in code:
                return EvalResult(task_id=t.task_id, target_file=t.target_file, compiled=True, kunit_passed=False, tests_run=1, tests_passed=0, tests_failed=1)
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                line_coverage_pct=88.0,
                covered_lines=list(range(6, 30)),
            )

        def mock_mut_always_survive(t: KUnitTask, code: str, p: Path) -> EvalResult:
            return EvalResult(task_id=t.task_id, target_file=t.target_file, compiled=True, kunit_passed=True, tests_run=1, tests_passed=1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            bdir.mkdir(parents=True)
            (kdir / task.target_file).write_text(RICH_DRIVER_C, encoding="utf-8")

            res = run_agent_on_task(
                task=task,
                llm=MockLLMClient(responses),
                kernel_dir=kdir,
                build_dir=bdir,
                output_test_path=root / "out.c",
                max_turns=8,
                evaluator_fn=mock_eval,
                mutant_evaluator_fn=mock_mut_always_survive,
                verbose=False,
                mutation_guided=True,
                max_mutation_probes=1,
            )
            self.assertTrue(res.eval_result.kunit_passed)
            self.assertIn("GOOD_STAGE1", res.final_code)

    def test_toolbox_probe_mutants_guard_and_heldout_benchmark_partition(self):
        task = _make_rich_task()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "hwmon").mkdir(parents=True)
            bdir.mkdir(parents=True)
            (kdir / task.target_file).write_text(RICH_DRIVER_C, encoding="utf-8")

            tb_off = KernelToolBox(task, kdir, bdir, root / "cand.c", enable_mutation_probe=False)
            self.assertIn("disabled", tb_off.dispatch("probe_mutants", {}).lower())

            tb_on = KernelToolBox(task, kdir, bdir, root / "cand.c", enable_mutation_probe=True, coverage_target_pct=75.0)
            self.assertIn("first produce", tb_on.dispatch("probe_mutants", {}).lower())

            # Stage 1 discipline: reject premature probe_mutants when coverage < 75%!
            tb_on.best_code = "/* low cov */"
            tb_on.best_eval = EvalResult(
                task_id=task.task_id,
                target_file=task.target_file,
                compiled=True,
                kunit_passed=True,
                tests_run=1,
                tests_passed=1,
                line_coverage_pct=30.0,
                uncovered_lines=[7, 8, 9],
            )
            self.assertIn("STAGE 1 FIRST", tb_on.dispatch("probe_mutants", {}))

            # Held-out benchmark partition runs strictly on heldout lines
            sdir = root / "suite"
            sdir.mkdir()
            (sdir / f"{task.task_id}_test.c").write_text("/* suite */", encoding="utf-8")

            def fake_eval(t: KUnitTask, code: str, p: Path) -> EvalResult:
                is_mut = p.read_text(encoding="utf-8") != RICH_DRIVER_C
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=True,
                    kunit_passed=(not is_mut),
                    tests_run=1,
                    tests_passed=(0 if is_mut else 1),
                    tests_failed=(1 if is_mut else 0),
                )

            rep = run_mutation_benchmark(
                tasks=[task],
                suite_dirs={"v4": sdir},
                kernel_dir=kdir,
                build_dir=bdir,
                output_dir=root / "out_heldout",
                max_mutants=5,
                evaluator_fn=fake_eval,
                partition="heldout",
            )
            mut_lines = [m["line_no"] for m in rep["task_results"][0]["mutants_generated"]]
            self.assertGreater(len(mut_lines), 0)
            for ln in mut_lines:
                self.assertEqual(classify_line_partition(task.task_id, ln), "heldout")
            self.assertEqual(rep["summary"]["v4"]["mutation_score_on_passing_pct"], 100.0)


class TestUpstreamHumanEvaluator(unittest.TestCase):
    def test_prepare_upstream_rewrites_local_includes_and_evaluates_with_fallback(self):
        from src.benchmark.upstream_eval import (
            evaluate_upstream_human_baseline,
            prepare_upstream_test_source,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "hid").mkdir(parents=True)
            bdir.mkdir(parents=True)
            (kdir / "drivers" / "hid" / "local_hdr.h").write_text("#define X 1\n", encoding="utf-8")
            (kdir / "drivers" / "hid" / "drv_test.c").write_text(
                '#include <kunit/test.h>\n#include "./local_hdr.h"\n#include "missing.h"\n',
                encoding="utf-8",
            )

            rewritten = prepare_upstream_test_source(kdir, "drivers/hid/drv_test.c")
            self.assertIn(str((kdir / "drivers" / "hid" / "local_hdr.h").resolve()), rewritten)
            self.assertIn('#include "missing.h"', rewritten)

            task = KUnitTask(
                task_id="up_hid_test",
                tier="hard",
                subsystem="drivers/hid",
                target_file="drivers/hid/drv.c",
                target_obj="drivers/hid/drv.o",
                source_lines=50,
                headers=[],
                target_functions=["fn"],
                integration_mode="in_file_include",
                has_upstream_kunit=True,
                upstream_test_file="drivers/hid/drv_test.c",
            )

            seen_modes = []

            def fake_eval(t: KUnitTask, code: str) -> EvalResult:
                seen_modes.append(t.integration_mode)
                if t.integration_mode == "standalone":
                    return EvalResult(task_id=t.task_id, target_file=t.target_file, compiled=False, kunit_passed=False)
                return EvalResult(
                    task_id=t.task_id,
                    target_file=t.target_file,
                    compiled=True,
                    kunit_passed=True,
                    tests_run=4,
                    tests_passed=4,
                    line_coverage_pct=82.0,
                    target_lines_total=10,
                    target_line_coverage_pct=90.0,
                )

            out_dir = root / "human_out"
            rep = evaluate_upstream_human_baseline(
                tasks=[task],
                kernel_dir=kdir,
                build_dir=bdir,
                output_dir=out_dir,
                evaluator_fn=fake_eval,
            )
            self.assertEqual(seen_modes, ["standalone", "in_file_include"])
            self.assertEqual(rep["summary"]["passed_count"], 1)
            self.assertEqual(rep["summary"]["avg_target_line_coverage_on_passing_pct"], 90.0)
            self.assertTrue((out_dir / "human_tests" / "up_hid_test_test.c").exists())
            self.assertTrue((out_dir / "human_baseline_report.md").exists())

    def test_search_code_handles_non_utf8_kernel_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "include" / "linux").mkdir(parents=True)
            bdir.mkdir(parents=True)
            # Simulate a real Linux kernel header containing a Latin-1 byte (0x9a)
            (kdir / "include" / "linux" / "latin1_demo.h").write_bytes(
                b"/* Author: J\x9a Demo */\nint swnode_latin1_helper(int x);\n"
            )
            task = KUnitTask(
                task_id="latin1_test",
                tier="hard",
                subsystem="drivers/base",
                target_file="drivers/base/swnode.c",
                target_obj="drivers/base/swnode.o",
                source_lines=10,
                headers=[],
                target_functions=["swnode_latin1_helper"],
            )
            tb = KernelToolBox(
                task=task,
                kernel_dir=kdir,
                build_dir=bdir,
                candidate_test_path=root / "cand.c",
            )
            out = tb.search_code("Demo", path_prefix="include/linux")
            self.assertIn("include/linux/latin1_demo.h:1:", out)


if __name__ == "__main__":
    unittest.main()
