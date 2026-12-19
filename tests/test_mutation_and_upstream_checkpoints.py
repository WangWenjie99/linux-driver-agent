"""Offline unit tests for S1B mutation, upstream reference, and regression suite verification."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from src.benchmark.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    MUTATION_GENERATOR_VERSION,
    CheckpointConflictError,
    build_mutation_checkpoint_config,
    load_mutation_checkpoint,
    read_and_verify_suite_file,
    read_mutation_checkpoint_readonly,
    read_upstream_checkpoint_readonly,
)
from src.benchmark.evaluate_kunit import EvalResult
from src.benchmark.mutation_eval import (
    classify_line_partition,
    run_mutation_benchmark,
)
from src.benchmark.regression_eval import RegressionCase, run_regression_benchmark
from src.benchmark.tasks import KUnitTask
from src.benchmark.upstream_eval import evaluate_upstream_human_baseline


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

SECOND_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
#include <linux/err.h>

static int second_fn(int x)
{
\tif (x < 0)
\t\treturn -EINVAL;
\tif (x > 10)
\t\treturn -ERANGE;
\treturn x;
}
"""


def _make_rich_task(
    task_id: str = "v12_test_drv",
    target_file: str = "drivers/hwmon/rich_drv.c",
    target_obj: str = "drivers/hwmon/rich_drv.o",
    mode: str = "in_file_include",
    has_upstream_kunit: bool = False,
    upstream_test_file: Optional[str] = None,
) -> KUnitTask:
    return KUnitTask(
        task_id=task_id,
        tier="hard",
        subsystem="drivers/hwmon",
        target_file=target_file,
        target_obj=target_obj,
        source_lines=len(RICH_DRIVER_C.splitlines()),
        headers=["linux/err.h"],
        target_functions=["drv_alloc_check", "drv_validate_range"],
        integration_mode=mode,
        has_upstream_kunit=has_upstream_kunit,
        upstream_test_file=upstream_test_file,
    )


def _passing_eval(task: KUnitTask, code: str, *args: Any) -> EvalResult:
    del code, args
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=True,
        tests_run=2,
        tests_passed=2,
        line_coverage_pct=88.0,
        lines_covered=22,
        lines_total=25,
        target_line_coverage_pct=90.0,
        target_lines_covered=18,
        target_lines_total=20,
    )


class TestS1BMutationCheckpoints(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir()
        self.task = _make_rich_task()
        self.task2 = _make_rich_task(
            task_id="v12_second_drv",
            target_file="drivers/hwmon/second_drv.c",
            target_obj="drivers/hwmon/second_drv.o",
        )
        for rel, content in (
            (self.task.target_file, RICH_DRIVER_C),
            (self.task2.target_file, SECOND_DRIVER_C),
        ):
            p = self.kernel_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        self.dir_a = self.root / "suite_a"
        self.dir_b = self.root / "suite_b"
        self.dir_a.mkdir()
        self.dir_b.mkdir()
        (self.dir_a / f"{self.task.task_id}_test.c").write_text("/* suite A */\n", encoding="utf-8")
        (self.dir_b / f"{self.task.task_id}_test.c").write_text("/* suite B */\n", encoding="utf-8")

    def test_r02_dev_to_heldout_and_heldout_to_dev_cannot_reuse_cross_partition(self) -> None:
        out_dev = self.root / "mut_dev"
        out_held = self.root / "mut_held"

        with contextlib.redirect_stdout(io.StringIO()):
            rep_dev = run_mutation_benchmark(
                [self.task], {"agent": self.dir_a}, self.kernel_dir, self.build_dir,
                out_dev, max_mutants=3, evaluator_fn=_passing_eval,
                partition="dev", resume=True,
            )
        self.assertEqual(rep_dev["meta"]["partition"], "dev")
        self.assertEqual(rep_dev["meta"]["checkpoint_schema_version"], CHECKPOINT_SCHEMA_VERSION)
        self.assertEqual(rep_dev["meta"]["mutation_generator_version"], MUTATION_GENERATOR_VERSION)

        cache_path = out_dev / "per_task" / f"{self.task.task_id}.json"
        report_path = out_dev / "mutation_report.json"
        orig_cache = cache_path.read_bytes()
        orig_report = report_path.read_bytes()

        # dev -> heldout in same dir MUST raise CheckpointConflictError and preserve dev artifacts
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx:
                run_mutation_benchmark(
                    [self.task], {"agent": self.dir_a}, self.kernel_dir, self.build_dir,
                    out_dev, max_mutants=3, evaluator_fn=_passing_eval,
                    partition="heldout", resume=True,
                )
        self.assertEqual(ctx.exception.reason, "config_mismatch")
        self.assertEqual(ctx.exception.conflicting_fields.get("partition"), ("dev", "heldout"))
        self.assertEqual(cache_path.read_bytes(), orig_cache)
        self.assertEqual(report_path.read_bytes(), orig_report)

        # Fresh dir for heldout runs cleanly and every mutant belongs strictly to heldout
        with contextlib.redirect_stdout(io.StringIO()):
            rep_held = run_mutation_benchmark(
                [self.task], {"agent": self.dir_a}, self.kernel_dir, self.build_dir,
                out_held, max_mutants=3, evaluator_fn=_passing_eval,
                partition="heldout", resume=True,
            )
        self.assertEqual(rep_held["meta"]["partition"], "heldout")
        held_mutants = rep_held["task_results"][0]["mutants_generated"]
        self.assertEqual(
            {classify_line_partition(self.task.task_id, m["line_no"]) for m in held_mutants},
            {"heldout"},
        )

        # Reverse direction: heldout -> dev also conflicts
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_rev:
                run_mutation_benchmark(
                    [self.task], {"agent": self.dir_a}, self.kernel_dir, self.build_dir,
                    out_held, max_mutants=3, evaluator_fn=_passing_eval,
                    partition="dev", resume=True,
                )
        self.assertEqual(ctx_rev.exception.conflicting_fields.get("partition"), ("heldout", "dev"))

        # Explicit on_conflict="rerun" switches out_dev to heldout and yields strictly heldout lines
        with contextlib.redirect_stdout(io.StringIO()):
            rep_rerun = run_mutation_benchmark(
                [self.task], {"agent": self.dir_a}, self.kernel_dir, self.build_dir,
                out_dev, max_mutants=3, evaluator_fn=_passing_eval,
                partition="heldout", resume=True, on_conflict="rerun",
            )
        rerun_mutants = rep_rerun["task_results"][0]["mutants_generated"]
        self.assertEqual(
            {classify_line_partition(self.task.task_id, m["line_no"]) for m in rerun_mutants},
            {"heldout"},
        )
        self.assertEqual(rep_rerun["meta"]["partition"], "heldout")

    def test_baseline_heldout_mutant_points_unchanged_and_all_partition_supported(self) -> None:
        out_held = self.root / "mut_baseline_held"
        with contextlib.redirect_stdout(io.StringIO()):
            rep = run_mutation_benchmark(
                [self.task], {"weak": self.dir_a}, self.kernel_dir, self.build_dir,
                out_held, max_mutants=5, evaluator_fn=_passing_eval,
                partition="heldout", resume=True,
            )
        muts = rep["task_results"][0]["mutants_generated"]
        observed = [(m["mutant_id"], m["line_no"], m["operator"]) for m in muts]
        # Exact frozen S0 baseline Sample 4 blind held-out points
        expected = [
            ("v12_test_drv_L7_is_err_negate", 7, "IS_ERR_NEGATE"),
            ("v12_test_drv_L25_errno_to_zero", 25, "ERRNO_TO_ZERO"),
            ("v12_test_drv_L8_err_ptr_corrupt", 8, "ERR_PTR_CORRUPT"),
            ("v12_test_drv_L11_relational_boundary", 11, "RELATIONAL_BOUNDARY"),
            ("v12_test_drv_L14_bitwise_assign_flip", 14, "BITWISE_ASSIGN_FLIP"),
        ]
        self.assertEqual(observed, expected)
        self.assertEqual(rep["meta"]["partition"], "heldout")
        md = (out_held / "mutation_report.md").read_text(encoding="utf-8")
        self.assertIn("`heldout`", md)

        # Historical partition="all" remains supported
        out_all = self.root / "mut_all"
        with contextlib.redirect_stdout(io.StringIO()):
            rep_all = run_mutation_benchmark(
                [self.task], {"weak": self.dir_a}, self.kernel_dir, self.build_dir,
                out_all, max_mutants=5, evaluator_fn=_passing_eval,
                partition="all", resume=True,
            )
        self.assertEqual(rep_all["meta"]["partition"], "all")
        self.assertEqual(len(rep_all["task_results"][0]["mutants_generated"]), 5)

    def test_same_params_reordered_suites_hit_while_content_add_remove_max_mutants_invalidate(self) -> None:
        out_dir = self.root / "mut_suites"
        eval_calls = 0

        def counting_eval(t: KUnitTask, code: str, p: Path) -> EvalResult:
            nonlocal eval_calls
            eval_calls += 1
            return _passing_eval(t, code, p)

        with contextlib.redirect_stdout(io.StringIO()):
            run_mutation_benchmark(
                [self.task], {"a": self.dir_a, "b": self.dir_b}, self.kernel_dir, self.build_dir,
                out_dir, max_mutants=2, evaluator_fn=counting_eval,
                partition="heldout", resume=True,
            )
        calls_1 = eval_calls
        self.assertGreater(calls_1, 0)

        # 1. Reorder suite dictionary keys -> MUST hit cache with 0 eval calls
        with contextlib.redirect_stdout(io.StringIO()):
            rep_reordered = run_mutation_benchmark(
                [self.task], {"b": self.dir_b, "a": self.dir_a}, self.kernel_dir, self.build_dir,
                out_dir, max_mutants=2, evaluator_fn=counting_eval,
                partition="heldout", resume=True,
            )
        self.assertEqual(eval_calls, calls_1)
        self.assertEqual(rep_reordered["meta"]["suites"], ["b", "a"])

        # 2. Remove a suite (subset only: {"a"} vs cached {"a", "b"}) -> MUST conflict
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_rm:
                run_mutation_benchmark(
                    [self.task], {"a": self.dir_a}, self.kernel_dir, self.build_dir,
                    out_dir, max_mutants=2, evaluator_fn=counting_eval,
                    partition="heldout", resume=True,
                )
        self.assertEqual(ctx_rm.exception.reason, "config_mismatch")
        self.assertIn("suites", ctx_rm.exception.conflicting_fields)

        # 3. Add a third suite -> MUST conflict
        dir_c = self.root / "suite_c"
        dir_c.mkdir()
        (dir_c / f"{self.task.task_id}_test.c").write_text("/* suite C */\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_add:
                run_mutation_benchmark(
                    [self.task], {"a": self.dir_a, "b": self.dir_b, "c": dir_c},
                    self.kernel_dir, self.build_dir, out_dir, max_mutants=2,
                    evaluator_fn=counting_eval, partition="heldout", resume=True,
                )
        self.assertIn("suites", ctx_add.exception.conflicting_fields)

        # 4. Change max_mutants -> MUST conflict
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_max:
                run_mutation_benchmark(
                    [self.task], {"a": self.dir_a, "b": self.dir_b},
                    self.kernel_dir, self.build_dir, out_dir, max_mutants=4,
                    evaluator_fn=counting_eval, partition="heldout", resume=True,
                )
        self.assertEqual(ctx_max.exception.conflicting_fields.get("max_mutants"), (2, 4))

        # 5. Edit same-name suite content -> MUST conflict
        (self.dir_a / f"{self.task.task_id}_test.c").write_text("/* suite A v2 */\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_edit:
                run_mutation_benchmark(
                    [self.task], {"a": self.dir_a, "b": self.dir_b},
                    self.kernel_dir, self.build_dir, out_dir, max_mutants=2,
                    evaluator_fn=counting_eval, partition="heldout", resume=True,
                )
        self.assertIn("suites", ctx_edit.exception.conflicting_fields)
        self.assertEqual(eval_calls, calls_1)

    def test_missing_empty_and_present_suite_files_have_distinct_identities(self) -> None:
        sdir = self.root / "suite_states"
        sdir.mkdir()
        cand = sdir / f"{self.task.task_id}_test.c"

        # Missing file
        rec_missing = read_and_verify_suite_file("s", sdir, self.task.task_id)
        self.assertEqual(rec_missing.status, "missing")
        self.assertIsNone(rec_missing.content_sha256)

        # Empty file (0 bytes)
        cand.write_text("", encoding="utf-8")
        rec_empty = read_and_verify_suite_file("s", sdir, self.task.task_id)
        self.assertEqual(rec_empty.status, "empty")
        self.assertIsNotNone(rec_empty.content_sha256)

        # Present non-empty file
        cand.write_text("/* valid */\n", encoding="utf-8")
        rec_present = read_and_verify_suite_file("s", sdir, self.task.task_id)
        self.assertEqual(rec_present.status, "present")

        digests = set()
        for rec in (rec_missing, rec_empty, rec_present):
            cfg = build_mutation_checkpoint_config(
                task=self.task,
                suite_records={"s": rec},
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                partition="heldout",
                max_mutants=3,
                evaluator_fn=_passing_eval,
            )
            digests.add(cfg.config_digest)
        self.assertEqual(len(digests), 3, "missing, empty, and present suite files must hash distinctly")

    def test_post_load_partition_violation_legacy_and_report_conflict_detected(self) -> None:
        out_dir = self.root / "mut_integrity"
        with contextlib.redirect_stdout(io.StringIO()):
            run_mutation_benchmark(
                [self.task], {"a": self.dir_a}, self.kernel_dir, self.build_dir,
                out_dir, max_mutants=3, evaluator_fn=_passing_eval,
                partition="heldout", resume=True,
            )

        # 1. Disjoint task with different partition in same output_dir hits report_conflict
        (self.dir_a / f"{self.task2.task_id}_test.c").write_text("/* t2 */\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_rep:
                run_mutation_benchmark(
                    [self.task2], {"a": self.dir_a}, self.kernel_dir, self.build_dir,
                    out_dir, max_mutants=3, evaluator_fn=_passing_eval,
                    partition="dev", resume=True,
                )
        self.assertEqual(ctx_rep.exception.reason, "report_conflict")
        self.assertEqual(ctx_rep.exception.conflicting_fields.get("partition"), ("heldout", "dev"))

        # 2. Tamper cached mutants_generated to sneak a dev line into a heldout checkpoint
        cache_path = out_dir / "per_task" / f"{self.task.task_id}.json"
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        dev_line = next(
            ln for ln in range(1, 40) if classify_line_partition(self.task.task_id, ln) == "dev"
        )
        data["mutants_generated"][0]["line_no"] = dev_line
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        suite_rec = read_and_verify_suite_file("a", self.dir_a, self.task.task_id)
        expected_cfg = build_mutation_checkpoint_config(
            task=self.task,
            suite_records={"a": suite_rec},
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            partition="heldout",
            max_mutants=3,
            evaluator_fn=_passing_eval,
        )
        outcome = load_mutation_checkpoint(
            cache_path=cache_path,
            expected_config=expected_cfg,
            classify_partition_fn=classify_line_partition,
        )
        self.assertEqual(outcome.status, "partition_violation")

        # 3. Legacy unversioned mutation checkpoint -> read-only works, resume rejects
        legacy_data = {k: v for k, v in data.items() if k != "checkpoint"}
        legacy_bytes = json.dumps(legacy_data, indent=2).encode("utf-8")
        cache_path.write_bytes(legacy_bytes)
        ro = read_mutation_checkpoint_readonly(cache_path)
        self.assertEqual(ro["task_id"], self.task.task_id)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_leg:
                run_mutation_benchmark(
                    [self.task], {"a": self.dir_a}, self.kernel_dir, self.build_dir,
                    out_dir, max_mutants=3, evaluator_fn=_passing_eval,
                    partition="heldout", resume=True,
                )
        self.assertEqual(ctx_leg.exception.reason, "legacy_unversioned")
        self.assertEqual(cache_path.read_bytes(), legacy_bytes)


class TestS1BUpstreamAndRegressionChecks(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir()
        (self.kernel_dir / "drivers" / "hwmon").mkdir(parents=True)
        (self.kernel_dir / "drivers" / "hwmon" / "rich_drv.c").write_text(
            RICH_DRIVER_C, encoding="utf-8"
        )
        self.local_hdr = self.kernel_dir / "drivers" / "hwmon" / "local_helper.h"
        self.local_hdr.write_text("#define HELPER_VAL 42\n", encoding="utf-8")
        self.up_rel = "drivers/hwmon/rich_drv_test.c"
        self.up_file = self.kernel_dir / self.up_rel
        self.up_file.write_text(
            '#include <kunit/test.h>\n#include "./local_helper.h"\nstatic void t1(struct kunit *t) {}\n',
            encoding="utf-8",
        )
        self.up_task = _make_rich_task(
            mode="standalone",
            has_upstream_kunit=True,
            upstream_test_file=self.up_rel,
        )

    def test_upstream_cache_checks_source_local_header_mode_restores_missing_and_cleans_failure(self) -> None:
        out_dir = self.root / "up_out"
        eval_calls = 0
        should_pass = True

        def fake_eval(t: KUnitTask, code: str) -> EvalResult:
            nonlocal eval_calls
            del code
            eval_calls += 1
            return EvalResult(
                task_id=t.task_id,
                target_file=t.target_file,
                compiled=should_pass,
                kunit_passed=should_pass,
                tests_run=1 if should_pass else 0,
                tests_passed=1 if should_pass else 0,
                line_coverage_pct=85.0 if should_pass else 0.0,
                target_lines_total=10,
                target_line_coverage_pct=90.0 if should_pass else 0.0,
            )

        # 1. Initial run passes and exports human_tests/<id>_test.c
        with contextlib.redirect_stdout(io.StringIO()):
            rep1 = evaluate_upstream_human_baseline(
                [self.up_task], self.kernel_dir, self.build_dir, out_dir,
                resume=True, evaluator_fn=fake_eval,
            )
        self.assertEqual(eval_calls, 1)
        self.assertEqual(rep1["meta"]["checkpoint_schema_version"], CHECKPOINT_SCHEMA_VERSION)
        exported = out_dir / "human_tests" / f"{self.up_task.task_id}_test.c"
        self.assertTrue(exported.exists())
        orig_exported = exported.read_text(encoding="utf-8")

        # 2. Same config resumes with 0 eval calls
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_upstream_human_baseline(
                [self.up_task], self.kernel_dir, self.build_dir, out_dir,
                resume=True, evaluator_fn=fake_eval,
            )
        self.assertEqual(eval_calls, 1)

        # 3. Missing exported C file when cache says passed:
        #    - Downstream mutation/regression MUST NOT interpret it as an empty suite!
        exported.unlink()
        self.assertFalse(exported.exists())
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_mut:
                run_mutation_benchmark(
                    [self.up_task], {"human": out_dir / "human_tests"},
                    self.kernel_dir, self.build_dir, self.root / "mut_missing_up",
                    max_mutants=2, evaluator_fn=_passing_eval, partition="heldout",
                )
        self.assertEqual(ctx_mut.exception.reason, "missing_exported_test")

        #    - Re-running upstream_eval with resume=True regenerates missing C file from verified source
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_upstream_human_baseline(
                [self.up_task], self.kernel_dir, self.build_dir, out_dir,
                resume=True, evaluator_fn=fake_eval,
            )
        self.assertEqual(eval_calls, 1)
        self.assertTrue(exported.exists())
        self.assertEqual(exported.read_text(encoding="utf-8"), orig_exported)

        # 4. Modifying integration_mode invalidates upstream cache
        alt_mode_task = _make_rich_task(
            mode="in_file_include",
            has_upstream_kunit=True,
            upstream_test_file=self.up_rel,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_mode:
                evaluate_upstream_human_baseline(
                    [alt_mode_task], self.kernel_dir, self.build_dir, out_dir,
                    resume=True, evaluator_fn=fake_eval,
                )
        self.assertEqual(
            ctx_mode.exception.conflicting_fields.get("task.integration_mode"),
            ("standalone", "in_file_include"),
        )

        # 5. Editing a rewritten local header invalidates upstream cache
        self.local_hdr.write_text("#define HELPER_VAL 999\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_hdr:
                evaluate_upstream_human_baseline(
                    [self.up_task], self.kernel_dir, self.build_dir, out_dir,
                    resume=True, evaluator_fn=fake_eval,
                )
        self.assertIn("upstream.rewritten_local_includes", ctx_hdr.exception.conflicting_fields)

        # 6. Editing upstream test source invalidates upstream cache
        self.local_hdr.write_text("#define HELPER_VAL 42\n", encoding="utf-8")
        self.up_file.write_text(
            '#include <kunit/test.h>\n#include "./local_helper.h"\n/* edited */\n',
            encoding="utf-8",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_src:
                evaluate_upstream_human_baseline(
                    [self.up_task], self.kernel_dir, self.build_dir, out_dir,
                    resume=True, evaluator_fn=fake_eval,
                )
        self.assertIn("upstream.upstream_source_sha256", ctx_src.exception.conflicting_fields)

        # 7. Failed rerun removes stale passing C file so downstream cannot see old passing code
        should_pass = False
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_upstream_human_baseline(
                [self.up_task], self.kernel_dir, self.build_dir, out_dir,
                resume=True, evaluator_fn=fake_eval, on_conflict="rerun",
            )
        self.assertFalse(exported.exists())
        ro = read_upstream_checkpoint_readonly(out_dir / "per_task" / f"{self.up_task.task_id}.json")
        self.assertFalse(ro["kunit_passed"])

    def test_regression_distinguishes_missing_empty_source_failed_and_failed_on_fixed(self) -> None:
        patch_file = self.root / "fix.patch"
        patch_file.write_text("--- a/drivers/hwmon/rich_drv.c\n+++ b/drivers/hwmon/rich_drv.c\n", encoding="utf-8")
        case = RegressionCase(
            regression_id="reg_01",
            task_id=self.up_task.task_id,
            tier="hard",
            subsystem="drivers/hwmon",
            target_file=self.up_task.target_file,
            integration_mode="standalone",
            commit_sha="deadbeef1234",
            full_commit_sha="deadbeef1234567890",
            subject="Fix boundary check",
            fixes_tag="Fixes: 1234567890ab",
            patch_file=str(patch_file),
        )

        # Prepare four distinct suite directories:
        # 1. plain_missing: file does not exist
        dir_missing = self.root / "plain_missing"
        dir_missing.mkdir()
        # 2. plain_empty: 0-byte empty file
        dir_empty = self.root / "plain_empty"
        dir_empty.mkdir()
        (dir_empty / f"{self.up_task.task_id}_test.c").write_text("", encoding="utf-8")
        # 3. failed_upstream/human_tests: upstream_eval ran and failed (no C file exported)
        up_fail_dir = self.root / "up_fail"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_upstream_human_baseline(
                [self.up_task], self.kernel_dir, self.build_dir, up_fail_dir,
                resume=False,
                evaluator_fn=lambda t, c: EvalResult(t.task_id, t.target_file, False, False),
            )
        # 4. plain_failing_suite: valid C code that fails on the fixed driver
        dir_fail_fixed = self.root / "plain_fail_fixed"
        dir_fail_fixed.mkdir()
        (dir_fail_fixed / f"{self.up_task.task_id}_test.c").write_text("/* fails on fixed */\n", encoding="utf-8")
        # 5. plain_catching_suite: passes on fixed, fails on buggy -> caught!
        dir_catch = self.root / "plain_catch"
        dir_catch.mkdir()
        (dir_catch / f"{self.up_task.task_id}_test.c").write_text("/* catches bug */\n", encoding="utf-8")

        eval_calls = 0

        def fake_patch_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            del kwargs
            # Simulate patch modifying driver slightly so fixed vs buggy is distinguishable
            drv = self.kernel_dir / self.up_task.target_file
            drv.write_text(RICH_DRIVER_C + "\n/* FIXED */\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="patching file ok\n")

        def fake_reg_eval(t: KUnitTask, code: str, drv_path: Path) -> EvalResult:
            nonlocal eval_calls
            eval_calls += 1
            is_fixed = "/* FIXED */" in drv_path.read_text(encoding="utf-8")
            if "fails on fixed" in code:
                return EvalResult(t.task_id, t.target_file, True, False, tests_run=1, tests_passed=0, tests_failed=1)
            return EvalResult(
                t.task_id, t.target_file, True, is_fixed,
                tests_run=1, tests_passed=(1 if is_fixed else 0),
                tests_failed=(0 if is_fixed else 1),
                failed_cases=([] if is_fixed else ["test_bug"]),
            )

        out_reg = self.root / "reg_out"
        with patch("src.benchmark.regression_eval.subprocess.run", side_effect=fake_patch_run):
            rep1 = run_regression_benchmark(
                cases=[case],
                tasks_by_id={self.up_task.task_id: self.up_task},
                suite_dirs={
                    "missing": dir_missing,
                    "empty": dir_empty,
                    "up_failed": up_fail_dir / "human_tests",
                    "fail_fixed": dir_fail_fixed,
                    "catcher": dir_catch,
                },
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_dir=out_reg,
                evaluator_fn=fake_reg_eval,
            )
            calls_after_1 = eval_calls
            # Running again into same dir executes fresh (no forced cache on regression_eval)
            run_regression_benchmark(
                cases=[case],
                tasks_by_id={self.up_task.task_id: self.up_task},
                suite_dirs={"catcher": dir_catch},
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_dir=out_reg,
                evaluator_fn=fake_reg_eval,
            )

        suites = rep1["results"][0]["suites"]
        self.assertEqual(suites["missing"]["status"], "missing_test_file")
        self.assertEqual(suites["missing"]["suite_code_status"], "missing")
        self.assertEqual(suites["empty"]["status"], "empty_test_file")
        self.assertEqual(suites["empty"]["suite_code_status"], "empty")
        self.assertEqual(suites["up_failed"]["status"], "source_test_not_passed")
        self.assertEqual(suites["up_failed"]["suite_code_status"], "source_not_passed")
        self.assertEqual(suites["fail_fixed"]["status"], "failed_on_fixed")
        self.assertEqual(suites["fail_fixed"]["suite_code_status"], "present")
        self.assertEqual(suites["catcher"]["status"], "caught")
        self.assertEqual(suites["catcher"]["suite_code_status"], "present")
        self.assertTrue(suites["catcher"]["suite_code_sha256"])
        self.assertEqual(rep1["summary"]["missing"]["missing_test_files"], 1)
        self.assertEqual(rep1["summary"]["empty"]["empty_test_files"], 1)
        self.assertEqual(rep1["summary"]["up_failed"]["source_test_not_passed"], 1)
        self.assertEqual(rep1["summary"]["fail_fixed"]["failed_on_fixed"], 1)
        self.assertEqual(rep1["summary"]["catcher"]["real_bugs_caught"], 1)
        self.assertGreater(eval_calls, calls_after_1)

        # Missing exported C file for a passing upstream record MUST raise CheckpointConflictError
        up_pass_dir = self.root / "up_pass"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_upstream_human_baseline(
                [self.up_task], self.kernel_dir, self.build_dir, up_pass_dir,
                resume=False, evaluator_fn=_passing_eval,
            )
        exported_c = up_pass_dir / "human_tests" / f"{self.up_task.task_id}_test.c"
        exported_c.unlink()
        with self.assertRaises(CheckpointConflictError) as ctx_missing_up:
            run_regression_benchmark(
                cases=[case],
                tasks_by_id={self.up_task.task_id: self.up_task},
                suite_dirs={"human": up_pass_dir / "human_tests"},
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_dir=out_reg,
                evaluator_fn=fake_reg_eval,
            )
        self.assertEqual(ctx_missing_up.exception.reason, "missing_exported_test")

    def test_upstream_tampered_legacy_and_mutation_cli_conflict_exit_code(self) -> None:
        from src.benchmark import mutation_eval

        out_up = self.root / "up_tamper"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_upstream_human_baseline(
                [self.up_task], self.kernel_dir, self.build_dir, out_up,
                resume=False, evaluator_fn=_passing_eval,
            )
        exported_c = out_up / "human_tests" / f"{self.up_task.task_id}_test.c"
        exported_c.write_text("/* manually altered */\n", encoding="utf-8")

        # Upstream resume catches tampered C file
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_up:
                evaluate_upstream_human_baseline(
                    [self.up_task], self.kernel_dir, self.build_dir, out_up,
                    resume=True, evaluator_fn=_passing_eval,
                )
        self.assertEqual(ctx_up.exception.reason, "code_mismatch")

        # Downstream suite verification catches tampered exported file
        with self.assertRaises(CheckpointConflictError) as ctx_down:
            read_and_verify_suite_file("human", out_up / "human_tests", self.up_task.task_id)
        self.assertEqual(ctx_down.exception.reason, "exported_code_mismatch")

        # Legacy unversioned upstream checkpoint rejected on resume while readable read-only
        cache_path = out_up / "per_task" / f"{self.up_task.task_id}.json"
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        legacy_raw = {k: v for k, v in raw.items() if k != "checkpoint"}
        cache_path.write_text(json.dumps(legacy_raw, indent=2), encoding="utf-8")
        ro = read_upstream_checkpoint_readonly(cache_path)
        self.assertTrue(ro["kunit_passed"])
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_leg:
                evaluate_upstream_human_baseline(
                    [self.up_task], self.kernel_dir, self.build_dir, out_up,
                    resume=True, evaluator_fn=_passing_eval,
                )
        self.assertEqual(ctx_leg.exception.reason, "legacy_unversioned")

        # CLI mutation_eval.main returns exit code 2 on partition conflict
        tasks_file = self.root / "tasks.jsonl"
        tasks_file.write_text(
            json.dumps(
                {
                    "task_id": self.up_task.task_id,
                    "tier": self.up_task.tier,
                    "subsystem": self.up_task.subsystem,
                    "target_file": self.up_task.target_file,
                    "target_obj": self.up_task.target_obj,
                    "source_lines": self.up_task.source_lines,
                    "headers": self.up_task.headers,
                    "target_functions": self.up_task.target_functions,
                    "integration_mode": self.up_task.integration_mode,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sdir = self.root / "cli_suite"
        sdir.mkdir()
        (sdir / f"{self.up_task.task_id}_test.c").write_text("/* cli */\n", encoding="utf-8")
        mut_dir = self.root / "cli_mut_out"
        with contextlib.redirect_stdout(io.StringIO()):
            run_mutation_benchmark(
                [self.up_task], {"s": sdir}, self.kernel_dir, self.build_dir,
                mut_dir, max_mutants=2, evaluator_fn=_passing_eval,
                partition="dev", resume=True,
            )
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_buf):
            rc = mutation_eval.main(
                [
                    "--kernel-dir", str(self.kernel_dir),
                    "--build-dir", str(self.build_dir),
                    "--output-dir", str(mut_dir),
                    "--tasks", str(tasks_file),
                    "--suite", f"s={sdir}",
                    "--max-mutants", "2",
                    "--partition", "heldout",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("Checkpoint conflict", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
