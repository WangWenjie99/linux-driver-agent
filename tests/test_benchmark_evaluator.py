"""Local unit tests for Phase 1 benchmark dataset, parsers, and slot/gcov installers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.benchmark.evaluate_kunit import enable_targeted_gcov, install_agent_slot
from src.benchmark.parsers import (
    parse_gcc_errors,
    parse_gcov_file,
    parse_ktap_output,
    parse_lcov_info,
)
from src.benchmark.tasks import DEFAULT_TASKS_PATH, get_task_by_id, load_tasks


class TestPhase1TasksDataset(unittest.TestCase):
    def test_load_all_16_tasks_and_tiers(self):
        tasks = load_tasks(DEFAULT_TASKS_PATH)
        self.assertEqual(len(tasks), 16)
        ids = [t.task_id for t in tasks]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task_id detected")

        tiers = {"easy": 0, "medium": 0, "hard": 0}
        for t in tasks:
            self.assertIn(t.tier, tiers)
            tiers[t.tier] += 1
            self.assertTrue(t.target_file.endswith(".c"))
            self.assertTrue(t.target_obj.endswith(".o"))
            self.assertGreater(len(t.target_functions), 0)
            self.assertGreater(len(t.headers), 0)

        self.assertEqual(tiers, {"easy": 5, "medium": 6, "hard": 5})

    def test_get_task_by_id(self):
        task = get_task_by_id("p1_easy_rtc_lib")
        self.assertEqual(task.target_file, "drivers/rtc/lib.c")
        self.assertEqual(task.target_obj, "drivers/rtc/lib.o")
        with self.assertRaises(KeyError):
            get_task_by_id("nonexistent_task")


class TestParsers(unittest.TestCase):
    def test_parse_gcc_errors(self):
        sample = """
  CC      drivers/kunit_agent_slot/agent_test.o
../drivers/kunit_agent_slot/agent_test.c:12:5: error: implicit declaration of function 'rtc_bad_fn' [-Wimplicit-function-declaration]
   12 |     rtc_bad_fn();
      |     ^~~~~~~~~~
../drivers/kunit_agent_slot/agent_test.c:15:10: fatal error: linux/nope.h: No such file or directory
ld: drivers/kunit_agent_slot/agent_test.o: in function `foo': undefined reference to `missing_sym'
"""
        errs = parse_gcc_errors(sample)
        self.assertEqual(len(errs), 3)
        self.assertIn("implicit declaration of function 'rtc_bad_fn'", errs[0])
        self.assertIn("rtc_bad_fn();", errs[0])
        self.assertIn("fatal error: linux/nope.h", errs[1])
        self.assertIn("undefined reference to `missing_sym'", errs[2])

    def test_parse_ktap_pass_fail_skip_and_panic(self):
        sample = """
[    0.510000] KTAP version 1
[    0.510100] 1..1
[    0.510200]     KTAP version 1
[    0.510300]     # Subtest: agent_rtc_smoke
[    0.510400]     # module: agent_test
[    0.510500]     1..3
[    0.510600]         ok 1 agent_rtc_month_and_year_days_test
[    0.510700]     # agent_rtc_valid_tm_test: EXPECTATION FAILED at drivers/kunit_agent_slot/agent_test.c:25
[    0.510800]     # Expected rtc_valid_tm(&tm) == 0, but got -22
[    0.510900]         not ok 2 agent_rtc_valid_tm_test
[    0.511000]         ok 3 agent_rtc_skip_test # SKIP not applicable
[    0.511100]     # agent_rtc_smoke: pass:1 fail:1 skip:1 total:3
[    0.511200]     # Totals: pass:1 fail:1 skip:1 total:3
[    0.511300]     not ok 1 agent_rtc_smoke
"""
        res = parse_ktap_output(sample)
        self.assertEqual(res.tests_run, 3)
        self.assertEqual(res.tests_passed, 1)
        self.assertEqual(res.tests_failed, 1)
        self.assertEqual(res.tests_skipped, 1)
        self.assertFalse(res.all_passed)
        self.assertEqual(res.failed_cases, ["agent_rtc_valid_tm_test"])
        self.assertTrue(any("EXPECTATION FAILED" in d for d in res.failure_diagnostics))

        panic_log = sample + "\n[    0.600000] Kernel panic - not syncing: Attempted to kill init!\n"
        pres = parse_ktap_output(panic_log)
        self.assertTrue(pres.kernel_panic)
        self.assertFalse(pres.all_passed)

    def test_parse_lcov_info_and_baseline(self):
        lcov_sample = """TN:
SF:/content/work/linux-6.12/drivers/rtc/lib.c
DA:10,2
DA:11,1
DA:12,0
DA:13,1
BRDA:11,0,0,1
BRDA:11,0,1,0
end_of_record
SF:/content/work/linux-6.12/include/linux/rtc.h
DA:50,9
end_of_record
"""
        cov = parse_lcov_info(lcov_sample, "drivers/rtc/lib.c")
        self.assertEqual(cov.lines_total, 4)
        self.assertEqual(cov.lines_covered, 3)
        self.assertEqual(cov.line_coverage_pct, 75.0)
        self.assertEqual(cov.covered_lines, [10, 11, 13])
        self.assertEqual(cov.uncovered_lines, [12])
        self.assertEqual(cov.branches_total, 2)
        self.assertEqual(cov.branches_covered, 1)
        self.assertEqual(cov.branch_coverage_pct, 50.0)

        # With line 10 as boot-only baseline, remaining 3 lines have 2 covered (11, 13) and 1 uncovered (12)
        cov_sub = parse_lcov_info(
            lcov_sample, "drivers/rtc/lib.c", baseline_covered_lines=[10]
        )
        self.assertEqual(cov_sub.lines_total, 3)
        self.assertEqual(cov_sub.lines_covered, 2)
        self.assertEqual(cov_sub.covered_lines, [11, 13])

    def test_parse_gcov_fallback(self):
        gcov_sample = """        -:    0:Source:../drivers/rtc/lib.c
        -:    1:/* comment */
        2:   29:int rtc_month_days(unsigned int month, unsigned int year)
        -:   30:{
        2:   31:    return rtc_days_in_month[month] + (is_leap_year(year) && month == 1);
branch  0 taken 1
branch  1 taken 1
    #####:   39:int rtc_year_days(unsigned int day, unsigned int month, unsigned int year)
branch  0 never executed
"""
        cov = parse_gcov_file(gcov_sample, "drivers/rtc/lib.c")
        self.assertEqual(cov.source_tool, "gcov")
        self.assertEqual(cov.lines_total, 3)
        self.assertEqual(cov.lines_covered, 2)
        self.assertEqual(cov.uncovered_lines, [39])
        self.assertEqual(cov.branches_total, 3)
        self.assertEqual(cov.branches_covered, 2)


class TestKernelTreePatchers(unittest.TestCase):
    def test_install_slot_and_targeted_gcov_idempotent(self):
        tasks = load_tasks(DEFAULT_TASKS_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            kdir = Path(tmp)
            (kdir / "drivers").mkdir(parents=True)
            (kdir / "drivers" / "Kconfig").write_text('menu "Device Drivers"\nendmenu\n', encoding="utf-8")
            (kdir / "drivers" / "Makefile").write_text("obj-y += base/\n", encoding="utf-8")

            # Create placeholder Makefiles for all task target directories
            for t in tasks:
                mk = kdir / Path(t.target_obj).parent / "Makefile"
                mk.parent.mkdir(parents=True, exist_ok=True)
                if not mk.exists():
                    mk.write_text("# mock makefile\n", encoding="utf-8")

            # Run twice to verify idempotency
            install_agent_slot(kdir)
            install_agent_slot(kdir)
            kcfg = (kdir / "drivers" / "Kconfig").read_text(encoding="utf-8")
            self.assertEqual(kcfg.count('source "drivers/kunit_agent_slot/Kconfig"'), 1)
            self.assertLess(
                kcfg.index('source "drivers/kunit_agent_slot/Kconfig"'),
                kcfg.index("endmenu"),
            )

            mod1 = enable_targeted_gcov(kdir, tasks)
            self.assertGreater(len(mod1), 0)
            mod2 = enable_targeted_gcov(kdir, tasks)
            self.assertEqual(mod2, [])
            rtc_mk = (kdir / "drivers" / "rtc" / "Makefile").read_text(encoding="utf-8")
            self.assertEqual(rtc_mk.count("GCOV_PROFILE_lib.o := y"), 1)


if __name__ == "__main__":
    unittest.main()
