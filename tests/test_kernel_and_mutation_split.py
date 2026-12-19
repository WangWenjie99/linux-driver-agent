"""Offline unit tests for S5C: kernel module split, shared C function analysis, and pure mutation extraction.

Verifies:
1. Direct imports and exact object identity between new (`src.kernel.*`, `src.evaluation.mutations`)
   and legacy (`src.benchmark.evaluate_kunit`, `src.benchmark.parsers`, `src.benchmark.mutation_eval`,
   `src.tools.driver_analyzer`) modules.
2. Shared pure C function extractor (`src.kernel.analysis`) used by both driver analysis and
   function-scoped coverage: multi-line signatures, shared prefixes (`foo` vs `foo_bar`), forward
   declarations before definitions, comments/strings, static & exported functions.
3. Kernel split orchestration (`builder`, `qemu`, `coverage`, `integration`, `evaluator`) keeps
   `src.kernel.workspace` as single write/rollback entry and honors legacy `mock.patch` targets on
   `src.benchmark.evaluate_kunit` so offline tests NEVER run real `make` or `qemu-system-x86_64`.
4. Pure mutation generation (`src.evaluation.mutations`) matches pre-refactor frozen manifests
   (IDs, line numbers, operators, enclosing functions, partitions) by default (`legacy_v1_2`),
   and requires explicit opt-in (`spans_v2`) for exact C-function span indexing.
5. `driver_analyzer.py` preserves Makefile, Kconfig, header analysis, and `to_kunit_task()`.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.benchmark import evaluate_kunit as legacy_eval
from src.benchmark import mutation_eval as legacy_mut
from src.benchmark import parsers as legacy_parsers
from src.core import KUnitTask
from src.evaluation import mutations as new_mut
from src.kernel import (
    analysis as kernel_analysis,
    builder as kernel_builder,
    coverage as kernel_coverage,
    evaluator as kernel_evaluator,
    integration as kernel_integration,
    parsers as kernel_parsers,
    qemu as kernel_qemu,
)
from src.tools import driver_analyzer as tools_analyzer


FROZEN_RICH_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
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


EDGE_C_SOURCE = """// SPDX-License-Identifier: GPL-2.0
#include <linux/module.h>

/* Forward declaration before real definition must be ignored */
static int foo(int a);
int foo_bar(int x,
            int y);

/* Comment with fake definition: int fake_comment_fn(int z) { return z; } */
int
foo_bar(int x,
        int y)
{
\tconst char *msg = "int fake_string_fn(int q) { return q; }";
\t(void)msg;
\tif (x >= 10)
\t\treturn x + y;
\treturn y;
}
EXPORT_SYMBOL_NS_GPL(foo_bar, SAMPLE_NS);

static int
foo(int a)
{
\tif (a == 0)
\t\treturn -EINVAL;
\treturn a + 1;
}
"""


def _make_rich_task() -> KUnitTask:
    return KUnitTask(
        task_id="v12_test_drv",
        tier="hard",
        subsystem="drivers/hwmon",
        target_file="drivers/hwmon/rich_drv.c",
        target_obj="drivers/hwmon/rich_drv.o",
        source_lines=len(FROZEN_RICH_DRIVER_C.splitlines()),
        headers=["linux/err.h"],
        target_functions=["drv_alloc_check", "drv_validate_range"],
        integration_mode="in_file_include",
    )


def _setup_fake_kernel_env(root: Path, *, kasan: bool = False) -> tuple[Path, Path]:
    kdir = root / "linux-6.12"
    bdir = root / "build"
    (kdir / "drivers" / "sample").mkdir(parents=True)
    (kdir / "drivers" / "Kconfig").write_text('menu "Device Drivers"\nendmenu\n', encoding="utf-8")
    (kdir / "drivers" / "Makefile").write_text("obj-y += sample/\n", encoding="utf-8")
    (kdir / "drivers" / "sample" / "Makefile").write_text(
        "obj-$(CONFIG_SAMPLE_DRV) += sample_drv.o\n", encoding="utf-8"
    )
    (kdir / "drivers" / "sample" / "sample_drv.c").write_text(EDGE_C_SOURCE, encoding="utf-8")
    (kdir / "Makefile").write_text(
        "VERSION = 6\nPATCHLEVEL = 12\nSUBLEVEL = 0\nEXTRAVERSION =\n", encoding="utf-8"
    )

    kernel_integration.install_agent_slot(kdir)
    (bdir / "arch" / "x86" / "boot").mkdir(parents=True)
    (bdir / "arch" / "x86" / "boot" / "bzImage").write_bytes(b"fake-bzimage")
    (bdir / "gcov_initramfs.cpio.gz").write_bytes(b"fake-initramfs")
    (bdir / "drivers" / "sample").mkdir(parents=True)
    (bdir / "drivers" / "sample" / "sample_drv.gcno").write_bytes(b"fake-gcno")
    (bdir / ".config").write_text(
        "CONFIG_KUNIT=y\n" + ("CONFIG_KASAN=y\n" if kasan else ""),
        encoding="utf-8",
    )
    return kdir, bdir


class TestS5CKernelAndMutationSplit(unittest.TestCase):
    def test_new_and_legacy_imports_preserve_identity(self) -> None:
        # Shared C function analysis identity across kernel.analysis & tools.driver_analyzer
        self.assertIs(kernel_analysis.FunctionSpan, tools_analyzer.FunctionSpan)
        self.assertIs(kernel_analysis.extract_c_functions, tools_analyzer.extract_c_functions)
        self.assertIs(
            kernel_analysis._strip_comments_and_strings_preserve_lines,
            tools_analyzer._strip_comments_and_strings_preserve_lines,
        )

        # Parsers identity across kernel.parsers & benchmark.parsers
        self.assertIs(kernel_parsers.CoverageResult, legacy_parsers.CoverageResult)
        self.assertIs(kernel_parsers.KUnitParseResult, legacy_parsers.KUnitParseResult)
        self.assertIs(kernel_parsers.parse_ktap_output, legacy_parsers.parse_ktap_output)
        self.assertIs(kernel_parsers.parse_gcc_errors, legacy_parsers.parse_gcc_errors)
        self.assertIs(kernel_parsers.parse_lcov_info, legacy_parsers.parse_lcov_info)
        self.assertIs(kernel_parsers.parse_gcov_file, legacy_parsers.parse_gcov_file)

        # Kernel integration/builder/qemu/coverage identity in evaluate_kunit
        self.assertIs(kernel_qemu.QemuExecutionResult, legacy_eval.QemuExecutionResult)
        self.assertIs(kernel_builder.build_effective_kunitconfig, legacy_eval.build_effective_kunitconfig)
        self.assertIs(kernel_builder.KASAN_KCONFIG_LINES, legacy_eval.KASAN_KCONFIG_LINES)
        self.assertIs(kernel_builder.UBSAN_KCONFIG_LINES, legacy_eval.UBSAN_KCONFIG_LINES)
        self.assertIs(kernel_integration.install_agent_slot, legacy_eval.install_agent_slot)
        self.assertIs(kernel_integration.enable_targeted_gcov, legacy_eval.enable_targeted_gcov)
        self.assertIs(kernel_integration.sanitize_inline_test_code, legacy_eval.sanitize_inline_test_code)
        self.assertIs(kernel_integration.mount_inline_kunit_test, legacy_eval.mount_inline_kunit_test)
        self.assertIs(kernel_integration.unmount_inline_kunit_test, legacy_eval.unmount_inline_kunit_test)
        self.assertIs(kernel_coverage.extract_target_function_spans, legacy_eval._extract_target_function_spans)
        self.assertIs(kernel_builder.detect_kasan_in_build_dir, legacy_eval._detect_kasan_in_build_dir)
        self.assertTrue(callable(kernel_evaluator.prepare_kernel_environment))
        self.assertTrue(callable(kernel_evaluator.evaluate_kernel_candidate))

        # Mutation identity across evaluation.mutations & benchmark.mutation_eval
        self.assertIs(new_mut.Mutant, legacy_mut.Mutant)
        self.assertIs(new_mut.OPERATOR_HINTS, legacy_mut.OPERATOR_HINTS)
        self.assertIs(new_mut.DEV_PROBE_OP_PRIORITY, legacy_mut.DEV_PROBE_OP_PRIORITY)
        self.assertIs(new_mut.classify_line_partition, legacy_mut.classify_line_partition)
        self.assertIs(new_mut.generate_mutants, legacy_mut.generate_mutants)
        self.assertIs(new_mut.apply_mutant_to_text, legacy_mut.apply_mutant_to_text)

    def test_shared_c_function_extractor_handles_edge_cases_and_coverage_matching(self) -> None:
        fns = kernel_analysis.extract_c_functions(EDGE_C_SOURCE)
        by_name = {f.name: f for f in fns}
        self.assertEqual(list(by_name.keys()), ["foo_bar", "foo"])

        # Multi-line signature + exported with namespace
        fb = by_name["foo_bar"]
        self.assertEqual((fb.start_line, fb.end_line), (10, 19))
        self.assertFalse(fb.is_static)
        self.assertTrue(fb.is_exported)
        self.assertEqual(fb.export_macro, "EXPORT_SYMBOL_NS_GPL")
        self.assertEqual(fb.export_ns, "SAMPLE_NS")

        # Forward declaration on line 5 ignored; real definition starts on line 22
        foo = by_name["foo"]
        self.assertEqual((foo.start_line, foo.end_line), (22, 28))
        self.assertTrue(foo.is_static)
        self.assertFalse(foo.is_exported)

        # Exact name matching never conflates shared prefix `foo` with `foo_bar`
        spans_foo_only = kernel_analysis.match_target_function_spans(EDGE_C_SOURCE, ["foo"])
        self.assertEqual(spans_foo_only, {"foo": (22, 28)})

        # Coverage parser uses shared spans cleanly and falls back to whole-file when target absent
        lcov_text = (
            "SF:drivers/sample/sample_drv.c\n"
            "DA:16,1\n"
            "DA:17,0\n"
            "DA:25,1\n"
            "DA:26,1\n"
            "DA:27,0\n"
            "end_of_record\n"
        )
        cov_targeted = kernel_parsers.parse_lcov_info(
            lcov_text,
            "drivers/sample/sample_drv.c",
            target_function_spans=spans_foo_only,
        )
        self.assertEqual(cov_targeted.lines_total, 5)
        self.assertEqual(cov_targeted.lines_covered, 3)
        self.assertEqual(cov_targeted.target_lines_total, 3)
        self.assertEqual(cov_targeted.target_lines_covered, 2)
        self.assertEqual(cov_targeted.target_line_coverage_pct, 66.67)
        self.assertEqual(cov_targeted.target_uncovered_lines, [27])

        # Boot baseline subtraction removes boot-only line 25 from covered count
        cov_sub = kernel_parsers.parse_lcov_info(
            lcov_text,
            "drivers/sample/sample_drv.c",
            baseline_covered_lines=[25],
            target_function_spans=spans_foo_only,
        )
        self.assertEqual(cov_sub.lines_covered, 2)
        self.assertEqual(cov_sub.target_lines_covered, 1)

        # Whole-file fallback when no target function matches
        cov_fallback = kernel_parsers.parse_lcov_info(
            lcov_text,
            "drivers/sample/sample_drv.c",
            target_function_spans=None,
        )
        self.assertEqual(cov_fallback.target_lines_total, 0)
        self.assertEqual(cov_fallback.line_coverage_pct, 60.0)

    def test_kernel_split_orchestration_honors_legacy_mocks_and_never_runs_real_subprocess(self) -> None:
        ktap_pass = (
            "KTAP version 1\n"
            "1..1\n"
            "    KTAP version 1\n"
            "    # Subtest: sample_suite\n"
            "    1..1\n"
            "    ok 1 test_foo\n"
            "    # sample_suite: pass:1 fail:0 skip:0 total:1\n"
            "ok 1 sample_suite\n"
            "# Totals: pass:1 fail:0 skip:0 total:1\n"
            "=== GCOV_EXPORT_DONE count=1 ===\n"
        )
        task_standalone = KUnitTask(
            task_id="s5c_sample_standalone",
            tier="easy",
            subsystem="drivers/sample",
            target_file="drivers/sample/sample_drv.c",
            target_obj="drivers/sample/sample_drv.o",
            source_lines=len(EDGE_C_SOURCE.splitlines()),
            headers=[],
            target_functions=["foo"],
            integration_mode="standalone",
        )
        task_inline = KUnitTask(
            task_id="s5c_sample_inline",
            tier="medium",
            subsystem="drivers/sample",
            target_file="drivers/sample/sample_drv.c",
            target_obj="drivers/sample/sample_drv.o",
            source_lines=len(EDGE_C_SOURCE.splitlines()),
            headers=[],
            target_functions=["foo"],
            integration_mode="in_file_include",
        )

        # Guard real subprocess.run so any accidental escape into real make/qemu fails immediately
        with mock.patch("subprocess.run", side_effect=AssertionError("Real subprocess.run must NOT execute!")):
            with tempfile.TemporaryDirectory() as tmp:
                kdir, bdir = _setup_fake_kernel_env(Path(tmp), kasan=True)
                (bdir / "boot_baseline_coverage.json").write_text(
                    json.dumps({task_standalone.task_id: [16]}), encoding="utf-8"
                )
                seen_cmds: list[list[str]] = []

                def fake_run_cmd(cmd, cwd=None, timeout=None, env=None):
                    seen_cmds.append(list(cmd))
                    if cmd[0] == "make":
                        return subprocess.CompletedProcess(cmd, 0, stdout="BUILD OK\n")
                    if cmd[0] == "qemu-system-x86_64":
                        return subprocess.CompletedProcess(cmd, 0, stdout=ktap_pass)
                    raise AssertionError(f"Unexpected cmd: {cmd}")

                captured_cov_args: list[dict] = []

                def fake_extract_cov(kernel_dir, build_dir, gcov_export_dir, task, baseline_lines=None, target_function_spans=None):
                    captured_cov_args.append(
                        {
                            "task_id": task.task_id,
                            "baseline_lines": baseline_lines,
                            "spans": target_function_spans,
                        }
                    )
                    return (
                        kernel_parsers.CoverageResult(
                            target_file=task.target_file,
                            lines_total=5,
                            lines_covered=3,
                            line_coverage_pct=60.0,
                            target_lines_total=3,
                            target_lines_covered=2,
                            target_line_coverage_pct=66.67,
                            covered_lines=[25, 26],
                        ),
                        True,
                    )

                # 1. Standalone pass with KASAN -> QEMU receives -m 2048 & spans={foo: (22, 28)} & baseline=[16]
                with mock.patch.object(legacy_eval, "_run_cmd", side_effect=fake_run_cmd), \
                        mock.patch.object(legacy_eval, "_extract_coverage_for_target", side_effect=fake_extract_cov):
                    res = legacy_eval.evaluate_candidate(
                        task=task_standalone,
                        test_code="/* test */",
                        kernel_dir=kdir,
                        build_dir=bdir,
                    )
                self.assertTrue(res.compiled)
                self.assertTrue(res.kunit_passed)
                self.assertEqual(res.coverage_status, "available")
                self.assertEqual(res.target_line_coverage_pct, 66.67)
                qemu_cmd = [c for c in seen_cmds if c[0] == "qemu-system-x86_64"][0]
                self.assertEqual(qemu_cmd[qemu_cmd.index("-m") + 1], "2048")
                self.assertEqual(captured_cov_args[0]["baseline_lines"], [16])
                self.assertEqual(captured_cov_args[0]["spans"], {"foo": (22, 28)})

                # 2. Inline mode with legacy run_qemu_with_gcov mock + exact byte restore
                orig_bytes = (kdir / task_inline.target_file).read_bytes()
                with mock.patch.object(legacy_eval, "_run_cmd", side_effect=fake_run_cmd), \
                        mock.patch.object(legacy_eval, "run_qemu_with_gcov", return_value=(ktap_pass, 1.2, True)) as m_qemu, \
                        mock.patch.object(legacy_eval, "_extract_coverage_for_target", side_effect=fake_extract_cov):
                    res_in = legacy_eval.evaluate_candidate(
                        task=task_inline,
                        test_code='MODULE_LICENSE("GPL");\nstatic void t(void) {}\n',
                        kernel_dir=kdir,
                        build_dir=bdir,
                    )
                self.assertTrue(res_in.kunit_passed)
                self.assertEqual(m_qemu.call_count, 1)
                self.assertEqual((kdir / task_inline.target_file).read_bytes(), orig_bytes)
                self.assertFalse((kdir / "drivers" / "sample" / kernel_integration.INLINE_TEST_FILENAME).exists())

                # 3. Compile failure path preserves GCC diagnostics and does not boot QEMU
                def fake_fail_make(cmd, cwd=None, timeout=None, env=None):
                    return subprocess.CompletedProcess(
                        cmd,
                        2,
                        stdout="../drivers/kunit_agent_slot/agent_test.c:10:5: error: 'x' undeclared\n",
                    )

                with mock.patch.object(legacy_eval, "_run_cmd", side_effect=fake_fail_make):
                    res_fail = legacy_eval.evaluate_candidate(
                        task=task_standalone,
                        test_code="bad code",
                        kernel_dir=kdir,
                        build_dir=bdir,
                    )
                self.assertFalse(res_fail.compiled)
                self.assertEqual(res_fail.outcome_reason, "compile_failed")
                self.assertTrue(any("'x' undeclared" in e for e in res_fail.gcc_errors))

                # 4. prepare_environment honors legacy build_gcov_initramfs & _run_cmd mocks + KASAN/UBSAN config
                base_cfg = Path(tmp) / "base.kunitconfig"
                base_cfg.write_text("CONFIG_KUNIT=y\n", encoding="utf-8")
                tasks_jsonl = Path(tmp) / "tasks.jsonl"
                tasks_jsonl.write_text(json.dumps(dataclasses.asdict(task_standalone)) + "\n", encoding="utf-8")
                prep_bdir = Path(tmp) / "prep_build"

                def fake_prep_cmd(cmd, cwd=None, timeout=None, env=None):
                    if cmd[0].endswith("kunit.py"):
                        (prep_bdir / ".config").write_text("CONFIG_KUNIT=y\nCONFIG_KASAN=y\n", encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0, stdout="config ok")
                    if cmd[0] == "make":
                        (prep_bdir / "arch" / "x86" / "boot").mkdir(parents=True, exist_ok=True)
                        (prep_bdir / "arch" / "x86" / "boot" / "bzImage").write_bytes(b"bz")
                        return subprocess.CompletedProcess(cmd, 0, stdout="make ok")
                    if cmd[0] == "qemu-system-x86_64":
                        self.assertEqual(cmd[cmd.index("-m") + 1], "2048")
                        return subprocess.CompletedProcess(cmd, 0, stdout="=== GCOV_EXPORT_DONE count=1 ===\n")
                    raise AssertionError(f"Unexpected prep cmd: {cmd}")

                with mock.patch.object(legacy_eval, "_run_cmd", side_effect=fake_prep_cmd), \
                        mock.patch.object(legacy_eval, "build_gcov_initramfs", side_effect=lambda p: p.write_bytes(b"gz") or p) as m_initrd, \
                        mock.patch.object(legacy_eval, "_extract_coverage_for_target", side_effect=fake_extract_cov):
                    summary = legacy_eval.prepare_environment(
                        kernel_dir=kdir,
                        build_dir=prep_bdir,
                        base_config=base_cfg,
                        tasks_path=tasks_jsonl,
                        enable_kasan=True,
                        enable_ubsan=True,
                    )
                self.assertEqual(m_initrd.call_count, 1)
                self.assertTrue(summary["kasan_enabled"])
                self.assertTrue(summary["ubsan_enabled"])
                eff_cfg = (prep_bdir / "effective.kunitconfig").read_text(encoding="utf-8")
                self.assertIn("CONFIG_KASAN=y", eff_cfg)
                self.assertIn("CONFIG_UBSAN=y", eff_cfg)
                self.assertTrue((prep_bdir / "prepare_manifest.json").exists())

    def test_pure_mutation_generation_matches_frozen_v1_2_manifests_and_explicit_v2_opt_in(self) -> None:
        task = _make_rich_task()

        # Pre-refactor frozen manifests (ID, line_no, operator, enclosing_function, in_target, partition)
        expected_dev = [
            ("v12_test_drv_L9_relational_boundary", 9, "RELATIONAL_BOUNDARY", "drv_alloc_check", True, "dev"),
            ("v12_test_drv_L24_boundary_const_shift", 24, "BOUNDARY_CONST_SHIFT", "drv_validate_range", True, "dev"),
            ("v12_test_drv_L12_err_ptr_corrupt", 12, "ERR_PTR_CORRUPT", "drv_alloc_check", True, "dev"),
            ("v12_test_drv_L27_errno_to_zero", 27, "ERRNO_TO_ZERO", "drv_validate_range", True, "dev"),
            ("v12_test_drv_L13_bitwise_assign_flip", 13, "BITWISE_ASSIGN_FLIP", "drv_alloc_check", True, "dev"),
            ("v12_test_drv_L28_equality_flip", 28, "EQUALITY_FLIP", "drv_validate_range", True, "dev"),
            ("v12_test_drv_L15_logical_flip", 15, "LOGICAL_FLIP", "drv_alloc_check", True, "dev"),
            ("v12_test_drv_L26_relational_boundary", 26, "RELATIONAL_BOUNDARY", "drv_validate_range", True, "dev"),
        ]
        expected_heldout = [
            ("v12_test_drv_L7_is_err_negate", 7, "IS_ERR_NEGATE", "drv_alloc_check", True, "heldout"),
            ("v12_test_drv_L25_errno_to_zero", 25, "ERRNO_TO_ZERO", "drv_validate_range", True, "heldout"),
            ("v12_test_drv_L8_err_ptr_corrupt", 8, "ERR_PTR_CORRUPT", "drv_alloc_check", True, "heldout"),
            ("v12_test_drv_L11_relational_boundary", 11, "RELATIONAL_BOUNDARY", "drv_alloc_check", True, "heldout"),
            ("v12_test_drv_L14_bitwise_assign_flip", 14, "BITWISE_ASSIGN_FLIP", "drv_alloc_check", True, "heldout"),
            ("v12_test_drv_L18_bit_literal_shift", 18, "BIT_LITERAL_SHIFT", "drv_alloc_check", True, "heldout"),
            ("v12_test_drv_L10_err_ptr_corrupt", 10, "ERR_PTR_CORRUPT", "drv_alloc_check", True, "heldout"),
            ("v12_test_drv_L17_relational_boundary", 17, "RELATIONAL_BOUNDARY", "drv_alloc_check", True, "heldout"),
        ]
        expected_dev_prio5 = [
            ("v12_test_drv_L9_relational_boundary", 9, "RELATIONAL_BOUNDARY"),
            ("v12_test_drv_L24_boundary_const_shift", 24, "BOUNDARY_CONST_SHIFT"),
            ("v12_test_drv_L27_errno_to_zero", 27, "ERRNO_TO_ZERO"),
            ("v12_test_drv_L12_err_ptr_corrupt", 12, "ERR_PTR_CORRUPT"),
            ("v12_test_drv_L15_equality_flip", 15, "EQUALITY_FLIP"),
        ]

        got_dev = [
            (m.mutant_id, m.line_no, m.operator, m.enclosing_function, m.in_target_function, new_mut.classify_line_partition(task.task_id, m.line_no))
            for m in new_mut.generate_mutants(FROZEN_RICH_DRIVER_C, task, max_mutants=25, partition="dev")
        ]
        got_heldout = [
            (m.mutant_id, m.line_no, m.operator, m.enclosing_function, m.in_target_function, new_mut.classify_line_partition(task.task_id, m.line_no))
            for m in new_mut.generate_mutants(FROZEN_RICH_DRIVER_C, task, max_mutants=25, partition="heldout")
        ]
        got_prio5 = [
            (m.mutant_id, m.line_no, m.operator)
            for m in new_mut.generate_mutants(FROZEN_RICH_DRIVER_C, task, max_mutants=5, partition="dev", prioritize_hard_ops=True)
        ]

        self.assertEqual(got_dev, expected_dev)
        self.assertEqual(got_heldout, expected_heldout)
        self.assertEqual(got_prio5, expected_dev_prio5)

        # Zero overlap between dev and heldout
        self.assertEqual({x[1] for x in got_dev} & {x[1] for x in got_heldout}, set())

        # apply_mutant_to_text preserves indentation and CRLF endings
        crlf_src = FROZEN_RICH_DRIVER_C.replace("\n", "\r\n")
        first_mut = new_mut.generate_mutants(FROZEN_RICH_DRIVER_C, task, max_mutants=1, partition="dev")[0]
        patched = new_mut.apply_mutant_to_text(crlf_src, first_mut)
        self.assertIn(first_mut.mutated_line + "\r\n", patched)

        # Explicit spans_v2 opt-in distinguishes exact prefix match `foo` vs `foo_bar`,
        # while default legacy_v1_2 keeps historical behavior and never silently shifts manifests
        edge_task = KUnitTask(
            task_id="s5c_edge_prefix",
            tier="easy",
            subsystem="drivers/sample",
            target_file="drivers/sample/sample_drv.c",
            target_obj="drivers/sample/sample_drv.o",
            source_lines=len(EDGE_C_SOURCE.splitlines()),
            headers=[],
            target_functions=["foo"],
        )
        all_spans = kernel_analysis.match_target_function_spans(EDGE_C_SOURCE)
        v2_muts = new_mut.generate_mutants(
            EDGE_C_SOURCE,
            edge_task,
            max_mutants=10,
            partition="all",
            function_indexer_version=new_mut.MUTATION_FUNCTION_INDEXER_SPANS_V2,
            function_spans=all_spans,
        )
        by_fn = {m.enclosing_function: m.in_target_function for m in v2_muts}
        self.assertTrue(by_fn["foo"])
        self.assertFalse(by_fn["foo_bar"])

        with self.assertRaises(ValueError):
            new_mut.generate_mutants(
                EDGE_C_SOURCE,
                edge_task,
                function_indexer_version=new_mut.MUTATION_FUNCTION_INDEXER_SPANS_V2,
            )

    def test_driver_analyzer_makefile_kconfig_and_to_kunit_task_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            (kdir / "drivers" / "sample").mkdir(parents=True)
            (kdir / "drivers" / "sample" / "sample_drv.c").write_text(EDGE_C_SOURCE, encoding="utf-8")
            (kdir / "drivers" / "sample" / "Makefile").write_text(
                "obj-$(CONFIG_SAMPLE_DRV) += sample_drv.o\n", encoding="utf-8"
            )
            (kdir / "drivers" / "sample" / "Kconfig").write_text(
                'config SAMPLE_DRV\n\ttristate "Sample driver"\n\tdepends on I2C\n\thelp\n\t  Demo.\n',
                encoding="utf-8",
            )
            analysis = tools_analyzer.analyze_driver_file(kdir, "drivers/sample/sample_drv.c")
            self.assertEqual(analysis.kconfig_symbols, ["CONFIG_SAMPLE_DRV"])
            self.assertIn("CONFIG_I2C", analysis.kconfig_deps)
            self.assertEqual(analysis.exported_functions, ["foo_bar"])
            self.assertEqual(analysis.static_functions, ["foo"])
            task = analysis.to_kunit_task()
            self.assertIsInstance(task, KUnitTask)
            self.assertEqual(task.target_file, "drivers/sample/sample_drv.c")
            self.assertIn("CONFIG_SAMPLE_DRV=y", task.kconfig_deps)


if __name__ == "__main__":
    unittest.main()
