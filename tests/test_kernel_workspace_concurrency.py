"""Offline multi-process concurrency, locking, and isolation tests for S4B (R08)."""

from __future__ import annotations

import collections
import difflib
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

from src.benchmark.evaluate_kunit import (
    INLINE_HOOK_MARKER,
    INLINE_TEST_FILENAME,
    SLOT_REL_DIR,
    STUB_AGENT_TEST_C,
    EvalResult,
    evaluate_candidate,
    install_agent_slot,
)
from src.benchmark.mutation_eval import evaluate_task_mutations, probe_dev_mutants
from src.benchmark.regression_eval import RegressionCase, evaluate_real_bug_regression
from src.benchmark.tasks import KUnitTask
from src.kernel.workspace import (
    WORKSPACE_JOURNAL_FILENAME,
    WORKSPACE_LOCK_FILENAME,
    WORKSPACE_QUARANTINE_FILENAME,
    KernelWorkspace,
    SingleWriterReportLock,
    WorkspaceCleanupError,
    WorkspaceContaminatedError,
    WorkspaceDirtyError,
    WorkspaceInsufficientResourcesError,
    WorkspaceIsolationError,
    WorkspaceLockTimeoutError,
    WorkspaceReentrantEvalError,
    WorkspaceStaleBuildPathError,
    acquire_workspace_locks,
    assert_not_on_google_drive_mount,
    detect_stale_build_paths,
    inspect_workspace_health,
    plan_parallel_execution,
    prepare_worker_output_dir,
    provision_isolated_workspace,
    quarantine_workspace,
    verify_workspace_isolation,
)


REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
#include <linux/err.h>

static int sample_check(int x)
{
\tif (x > 10)
\t\treturn -EINVAL;
\tif (x < 0)
\t\treturn -ERANGE;
\tif (x == 5)
\t\treturn 1;
\treturn x + 1;
}
"""

PASSING_KTAP = (
    "KTAP version 1\n1..1\n    # Subtest: s4b_suite\n    1..1\n"
    "        ok 1 case_ok\n    # Totals: pass:1 fail:0 skip:0 total:1\n"
    "=== GCOV_EXPORT_DONE count=1 ===\n"
)

WORKER_SCRIPT = r"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

repo_root = sys.argv[1]
cfg = json.loads(sys.argv[2])
sys.path.insert(0, repo_root)

from src.benchmark.evaluate_kunit import (
    INLINE_TEST_FILENAME,
    SLOT_REL_DIR,
    evaluate_candidate,
)
from src.benchmark.tasks import KUnitTask
from src.kernel.workspace import (
    SingleWriterReportLock,
    acquire_workspace_locks,
)

action = cfg.get("action", "evaluate")
events = {}

try:
    if action == "evaluate":
        kernel_dir = Path(cfg["kernel_dir"])
        build_dir = Path(cfg["build_dir"])
        task = KUnitTask(
            task_id=cfg.get("task_id", "s4b_r08_task"),
            tier="easy",
            subsystem="drivers/hwmon",
            target_file=cfg.get("target_file", "drivers/hwmon/sample_drv.c"),
            target_obj=cfg.get("target_obj", "drivers/hwmon/sample_drv.o"),
            source_lines=14,
            headers=["linux/err.h"],
            target_functions=["sample_check"],
            integration_mode=cfg.get("integration_mode", "standalone"),
        )
        slot_path = kernel_dir / SLOT_REL_DIR / "agent_test.c"
        driver_path = kernel_dir / task.target_file
        inline_path = driver_path.parent / INLINE_TEST_FILENAME
        marker_path = build_dir / "active_builder.txt"

        def fake_run_cmd(cmd, **kwargs):
            del kwargs
            events["entered_at"] = time.monotonic()
            events["slot_before_pause"] = slot_path.read_text(encoding="utf-8") if slot_path.exists() else None
            events["inline_before_pause"] = inline_path.read_text(encoding="utf-8") if inline_path.exists() else None
            if cfg.get("write_build_marker"):
                marker_path.write_text(cfg["worker_label"], encoding="utf-8")
            sys.stdout.write(
                json.dumps({"event": "IN_BUILD", "worker": cfg["worker_label"], "pid": os.getpid()}) + "\n"
            )
            sys.stdout.flush()
            if cfg.get("pause_for_go"):
                line = sys.stdin.readline()
                if not line:
                    raise RuntimeError("parent closed stdin before GO")
            if cfg.get("raise_in_build"):
                raise RuntimeError(cfg["raise_in_build"])
            events["slot_after_pause"] = slot_path.read_text(encoding="utf-8") if slot_path.exists() else None
            events["inline_after_pause"] = inline_path.read_text(encoding="utf-8") if inline_path.exists() else None
            if cfg.get("write_build_marker") and marker_path.exists():
                events["build_marker_after_pause"] = marker_path.read_text(encoding="utf-8")
            events["exited_at"] = time.monotonic()
            return subprocess.CompletedProcess(cmd, 1, stdout="simulated compile fail\n")

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_run_cmd):
            res = evaluate_candidate(
                task=task,
                test_code=cfg["test_code"],
                kernel_dir=kernel_dir,
                build_dir=build_dir,
                collect_coverage=False,
                lock_mode=cfg.get("lock_mode", "wait"),
                lock_timeout_sec=cfg.get("lock_timeout_sec", 15.0),
            )
        out = {
            "ok": True,
            "worker": cfg["worker_label"],
            "pid": os.getpid(),
            "compiled": res.compiled,
            "events": events,
        }
    elif action == "lock_order_hammer":
        raw_paths = [Path(p) for p in cfg["paths"]]
        iterations = int(cfg.get("iterations", 15))
        for i in range(iterations):
            with acquire_workspace_locks(
                raw_paths,
                operation=f"hammer_{cfg['worker_label']}_{i}",
                lock_mode="wait",
                lock_timeout_sec=10.0,
            ) as ordered:
                events["last_ordered"] = [str(p) for p in ordered]
                time.sleep(0.005)
        out = {"ok": True, "worker": cfg["worker_label"], "pid": os.getpid(), "events": events}
    elif action == "report_writer":
        summary_dir = Path(cfg["summary_dir"])
        report_file = summary_dir / "summary.txt"
        with SingleWriterReportLock(
            summary_dir,
            operation=f"report_{cfg['worker_label']}",
            lock_mode=cfg.get("lock_mode", "wait"),
            lock_timeout_sec=cfg.get("lock_timeout_sec", 10.0),
        ):
            report_file.write_text(cfg["worker_label"], encoding="utf-8")
            sys.stdout.write(
                json.dumps({"event": "IN_REPORT", "worker": cfg["worker_label"], "pid": os.getpid()}) + "\n"
            )
            sys.stdout.flush()
            if cfg.get("pause_for_go"):
                line = sys.stdin.readline()
                if not line:
                    raise RuntimeError("parent closed stdin before GO")
            events["report_after_pause"] = report_file.read_text(encoding="utf-8")
        out = {"ok": True, "worker": cfg["worker_label"], "pid": os.getpid(), "events": events}
    else:
        raise ValueError(f"Unknown action: {action}")
except BaseException as exc:
    out = {
        "ok": False,
        "worker": cfg.get("worker_label"),
        "pid": os.getpid(),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "blocking_path": str(getattr(exc, "blocking_path", "")) or None,
        "holder_info": getattr(exc, "holder_info", None),
        "holder_pid": getattr(exc, "holder_pid", None),
        "holder_alive": getattr(exc, "holder_alive", None),
        "events": events,
    }

sys.stdout.write(json.dumps({"event": "DONE", "result": out}) + "\n")
sys.stdout.flush()
"""


def _read_json_line(proc: subprocess.Popen[str], timeout_sec: float) -> Optional[Dict[str, Any]]:
    """Read one JSON line from proc.stdout within timeout_sec without blocking indefinitely."""
    assert proc.stdout is not None
    deadline = time.monotonic() + timeout_sec
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        ready, _, _ = select.select([proc.stdout], [], [], remaining)
        if not ready:
            return None
        line = proc.stdout.readline()
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            continue
        return json.loads(stripped)


def _setup_fake_workspace(root: Path, name: str) -> Tuple[Path, Path]:
    kdir = root / f"kernel_{name}"
    bdir = root / f"build_{name}"
    (kdir / "drivers" / "hwmon").mkdir(parents=True)
    (kdir / "drivers" / "Kconfig").write_text('menu "Drivers"\nendmenu\n', encoding="utf-8")
    (kdir / "drivers" / "Makefile").write_text("obj-y += hwmon/\n", encoding="utf-8")
    install_agent_slot(kdir)
    (kdir / "drivers" / "hwmon" / "sample_drv.c").write_text(SAMPLE_DRIVER_C, encoding="utf-8")
    (bdir / "drivers" / "hwmon").mkdir(parents=True)
    (bdir / SLOT_REL_DIR).mkdir(parents=True)
    (bdir / "gcov_initramfs.cpio.gz").write_bytes(b"FAKE-INITRAMFS")
    (bdir / "effective.kunitconfig").write_text("CONFIG_KUNIT=y\n", encoding="utf-8")
    return kdir.resolve(), bdir.resolve()


def _make_task(mode: str = "in_file_include") -> KUnitTask:
    return KUnitTask(
        task_id="s4b_task",
        tier="easy",
        subsystem="drivers/hwmon",
        target_file="drivers/hwmon/sample_drv.c",
        target_obj="drivers/hwmon/sample_drv.o",
        source_lines=len(SAMPLE_DRIVER_C.splitlines()),
        headers=["linux/err.h"],
        target_functions=["sample_check"],
        integration_mode=mode,
    )


class TestS4BMultiProcessConcurrency(unittest.TestCase):
    """Comprehensive S4B tests: R08 multi-process locking, crash handling, and isolated workspaces."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.procs: List[subprocess.Popen[str]] = []

    def tearDown(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def _spawn_worker(self, cfg: Dict[str, Any]) -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", WORKER_SCRIPT, str(REPO_ROOT), json.dumps(cfg)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.procs.append(proc)
        return proc

    def _send_go(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdin is not None
        proc.stdin.write("GO\n")
        proc.stdin.flush()

    def test_r08_shared_kernel_and_build_serializes_and_fail_fast_rejects(self) -> None:
        kdir, bdir = _setup_fake_workspace(self.root, "shared")

        # --- Part 1: Wait mode across two independent OS processes (in_file_include) ---
        proc_a = self._spawn_worker(
            {
                "worker_label": "A",
                "kernel_dir": str(kdir),
                "build_dir": str(bdir),
                "integration_mode": "in_file_include",
                "test_code": "/* A_INLINE */",
                "pause_for_go": True,
                "write_build_marker": True,
            }
        )
        ev_a = _read_json_line(proc_a, timeout_sec=10.0)
        self.assertIsNotNone(ev_a)
        assert ev_a is not None
        self.assertEqual(ev_a["event"], "IN_BUILD")

        # Fail-fast process C MUST immediately reject with WorkspaceLockTimeoutError showing A's PID
        proc_c = self._spawn_worker(
            {
                "worker_label": "C_FAST",
                "kernel_dir": str(kdir),
                "build_dir": str(bdir),
                "integration_mode": "in_file_include",
                "test_code": "/* C */",
                "lock_mode": "fail_fast",
            }
        )
        done_c = _read_json_line(proc_c, timeout_sec=5.0)
        self.assertIsNotNone(done_c)
        assert done_c is not None
        self.assertEqual(done_c["event"], "DONE")
        res_c = done_c["result"]
        self.assertFalse(res_c["ok"])
        self.assertEqual(res_c["error_type"], "WorkspaceLockTimeoutError")
        self.assertEqual(res_c["holder_info"].get("pid"), proc_a.pid)
        proc_c.wait(timeout=5)

        # Short-timeout process D MUST time out promptly without hanging
        t_start = time.monotonic()
        proc_d = self._spawn_worker(
            {
                "worker_label": "D_TIMEOUT",
                "kernel_dir": str(kdir),
                "build_dir": str(bdir),
                "integration_mode": "standalone",
                "test_code": "/* D */",
                "lock_mode": "wait",
                "lock_timeout_sec": 0.25,
            }
        )
        done_d = _read_json_line(proc_d, timeout_sec=5.0)
        elapsed_d = time.monotonic() - t_start
        self.assertIsNotNone(done_d)
        assert done_d is not None
        self.assertFalse(done_d["result"]["ok"])
        self.assertEqual(done_d["result"]["error_type"], "WorkspaceLockTimeoutError")
        self.assertLess(elapsed_d, 4.0)
        proc_d.wait(timeout=5)

        # Wait-mode process B MUST block while A holds the lock
        proc_b = self._spawn_worker(
            {
                "worker_label": "B",
                "kernel_dir": str(kdir),
                "build_dir": str(bdir),
                "integration_mode": "in_file_include",
                "test_code": "/* B_INLINE */",
                "pause_for_go": False,
                "write_build_marker": True,
                "lock_mode": "wait",
                "lock_timeout_sec": 10.0,
            }
        )
        premature = _read_json_line(proc_b, timeout_sec=0.35)
        self.assertIsNone(premature, f"Worker B entered or failed while A held lock: {premature}")

        # Main process releases A (never waiting on B first!)
        self._send_go(proc_a)
        done_a = _read_json_line(proc_a, timeout_sec=10.0)
        self.assertIsNotNone(done_a)
        assert done_a is not None
        res_a = done_a["result"]
        self.assertTrue(res_a["ok"], f"Worker A failed: {res_a}")
        self.assertIn("/* A_INLINE */", res_a["events"]["inline_after_pause"])
        self.assertEqual(res_a["events"]["build_marker_after_pause"], "A")

        # Now B enters and finishes cleanly
        ev_b = _read_json_line(proc_b, timeout_sec=10.0)
        self.assertIsNotNone(ev_b)
        assert ev_b is not None
        self.assertEqual(ev_b["event"], "IN_BUILD")
        done_b = _read_json_line(proc_b, timeout_sec=10.0)
        self.assertIsNotNone(done_b)
        assert done_b is not None
        res_b = done_b["result"]
        self.assertTrue(res_b["ok"], f"Worker B failed: {res_b}")
        self.assertIn("/* B_INLINE */", res_b["events"]["inline_after_pause"])
        self.assertEqual(res_b["events"]["build_marker_after_pause"], "B")

        proc_a.wait(timeout=5)
        proc_b.wait(timeout=5)

        # Original driver, inline file, slot, and journals must all be clean!
        drv = kdir / "drivers" / "hwmon" / "sample_drv.c"
        self.assertEqual(drv.read_text(encoding="utf-8"), SAMPLE_DRIVER_C)
        self.assertFalse((drv.parent / INLINE_TEST_FILENAME).exists())
        self.assertEqual((kdir / SLOT_REL_DIR / "agent_test.c").read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertFalse((kdir / WORKSPACE_JOURNAL_FILENAME).exists())
        self.assertFalse((bdir / WORKSPACE_JOURNAL_FILENAME).exists())

    def test_r08_independent_kernel_and_build_run_truly_concurrently(self) -> None:
        kdir_a, bdir_a = _setup_fake_workspace(self.root, "indep_a")
        kdir_b, bdir_b = _setup_fake_workspace(self.root, "indep_b")

        proc_a = self._spawn_worker(
            {
                "worker_label": "A",
                "kernel_dir": str(kdir_a),
                "build_dir": str(bdir_a),
                "integration_mode": "standalone",
                "test_code": "/* A */",
                "pause_for_go": True,
                "write_build_marker": True,
            }
        )
        ev_a = _read_json_line(proc_a, timeout_sec=10.0)
        assert ev_a is not None
        self.assertEqual(ev_a["event"], "IN_BUILD")

        # While A is STILL paused, start B on independent kernel_b + build_b!
        proc_b = self._spawn_worker(
            {
                "worker_label": "B",
                "kernel_dir": str(kdir_b),
                "build_dir": str(bdir_b),
                "integration_mode": "standalone",
                "test_code": "/* B */",
                "pause_for_go": True,
                "write_build_marker": True,
            }
        )
        # B MUST enter build concurrently BEFORE A is released!
        ev_b = _read_json_line(proc_b, timeout_sec=10.0)
        self.assertIsNotNone(ev_b, "Independent worker B was unexpectedly blocked by A")
        assert ev_b is not None
        self.assertEqual(ev_b["event"], "IN_BUILD")

        # Release both and verify each read its own slot and build marker
        self._send_go(proc_a)
        self._send_go(proc_b)
        done_a = _read_json_line(proc_a, timeout_sec=10.0)
        done_b = _read_json_line(proc_b, timeout_sec=10.0)
        assert done_a is not None and done_b is not None
        self.assertTrue(done_a["result"]["ok"])
        self.assertTrue(done_b["result"]["ok"])
        self.assertEqual(done_a["result"]["events"]["slot_after_pause"], "/* A */")
        self.assertEqual(done_b["result"]["events"]["slot_after_pause"], "/* B */")
        self.assertEqual(done_a["result"]["events"]["build_marker_after_pause"], "A")
        self.assertEqual(done_b["result"]["events"]["build_marker_after_pause"], "B")

        proc_a.wait(timeout=5)
        proc_b.wait(timeout=5)
        self.assertEqual((kdir_a / SLOT_REL_DIR / "agent_test.c").read_text(encoding="utf-8"), STUB_AGENT_TEST_C)
        self.assertEqual((kdir_b / SLOT_REL_DIR / "agent_test.c").read_text(encoding="utf-8"), STUB_AGENT_TEST_C)

    def test_r08_same_kernel_different_build_and_different_kernel_same_build(self) -> None:
        # Case 1: Same kernel_dir, DIFFERENT build_dir
        shared_k, bdir_a = _setup_fake_workspace(self.root, "sk_ba")
        _, bdir_b = _setup_fake_workspace(self.root, "sk_bb")

        proc_a = self._spawn_worker(
            {
                "worker_label": "A",
                "kernel_dir": str(shared_k),
                "build_dir": str(bdir_a),
                "integration_mode": "standalone",
                "test_code": "/* A */",
                "pause_for_go": True,
            }
        )
        ev_a = _read_json_line(proc_a, timeout_sec=10.0)
        assert ev_a is not None and ev_a["event"] == "IN_BUILD"

        # Fail-fast on shared_k + bdir_b MUST report blocking_path == shared_k
        proc_ff = self._spawn_worker(
            {
                "worker_label": "FF",
                "kernel_dir": str(shared_k),
                "build_dir": str(bdir_b),
                "integration_mode": "standalone",
                "test_code": "/* FF */",
                "lock_mode": "fail_fast",
            }
        )
        done_ff = _read_json_line(proc_ff, timeout_sec=5.0)
        assert done_ff is not None
        self.assertFalse(done_ff["result"]["ok"])
        self.assertEqual(done_ff["result"]["error_type"], "WorkspaceLockTimeoutError")
        self.assertEqual(Path(done_ff["result"]["blocking_path"]).resolve(), shared_k)
        proc_ff.wait(timeout=5)

        # Wait-mode B on shared_k + bdir_b MUST wait until A finishes, then read /* B */
        proc_b = self._spawn_worker(
            {
                "worker_label": "B",
                "kernel_dir": str(shared_k),
                "build_dir": str(bdir_b),
                "integration_mode": "standalone",
                "test_code": "/* B */",
                "pause_for_go": False,
            }
        )
        self.assertIsNone(_read_json_line(proc_b, timeout_sec=0.35))
        self._send_go(proc_a)

        done_a = _read_json_line(proc_a, timeout_sec=10.0)
        assert done_a is not None and done_a["result"]["ok"]
        self.assertEqual(done_a["result"]["events"]["slot_after_pause"], "/* A */")

        ev_b = _read_json_line(proc_b, timeout_sec=10.0)
        assert ev_b is not None and ev_b["event"] == "IN_BUILD"
        done_b = _read_json_line(proc_b, timeout_sec=10.0)
        assert done_b is not None and done_b["result"]["ok"]
        self.assertEqual(done_b["result"]["events"]["slot_after_pause"], "/* B */")
        proc_a.wait(timeout=5)
        proc_b.wait(timeout=5)

        # Case 2: DIFFERENT kernel_dir, SAME build_dir
        kdir_1, shared_b = _setup_fake_workspace(self.root, "dk_sb_1")
        kdir_2, _ = _setup_fake_workspace(self.root, "dk_sb_2")

        proc_1 = self._spawn_worker(
            {
                "worker_label": "A",
                "kernel_dir": str(kdir_1),
                "build_dir": str(shared_b),
                "integration_mode": "standalone",
                "test_code": "/* A */",
                "pause_for_go": True,
                "write_build_marker": True,
            }
        )
        ev_1 = _read_json_line(proc_1, timeout_sec=10.0)
        assert ev_1 is not None and ev_1["event"] == "IN_BUILD"

        # Fail-fast on kdir_2 + shared_b MUST report blocking_path == shared_b
        proc_ff2 = self._spawn_worker(
            {
                "worker_label": "FF2",
                "kernel_dir": str(kdir_2),
                "build_dir": str(shared_b),
                "integration_mode": "standalone",
                "test_code": "/* FF2 */",
                "lock_mode": "fail_fast",
            }
        )
        done_ff2 = _read_json_line(proc_ff2, timeout_sec=5.0)
        assert done_ff2 is not None
        self.assertFalse(done_ff2["result"]["ok"])
        self.assertEqual(done_ff2["result"]["error_type"], "WorkspaceLockTimeoutError")
        self.assertEqual(Path(done_ff2["result"]["blocking_path"]).resolve(), shared_b)
        proc_ff2.wait(timeout=5)

        # Wait-mode worker 2 on kdir_2 + shared_b MUST serialize cleanly after worker 1
        proc_2 = self._spawn_worker(
            {
                "worker_label": "B",
                "kernel_dir": str(kdir_2),
                "build_dir": str(shared_b),
                "integration_mode": "standalone",
                "test_code": "/* B */",
                "pause_for_go": False,
                "write_build_marker": True,
            }
        )
        self.assertIsNone(_read_json_line(proc_2, timeout_sec=0.35))
        self._send_go(proc_1)

        done_1 = _read_json_line(proc_1, timeout_sec=10.0)
        assert done_1 is not None and done_1["result"]["ok"]
        self.assertEqual(done_1["result"]["events"]["build_marker_after_pause"], "A")

        ev_2 = _read_json_line(proc_2, timeout_sec=10.0)
        assert ev_2 is not None and ev_2["event"] == "IN_BUILD"
        done_2 = _read_json_line(proc_2, timeout_sec=10.0)
        assert done_2 is not None and done_2["result"]["ok"]
        self.assertEqual(done_2["result"]["events"]["build_marker_after_pause"], "B")
        proc_1.wait(timeout=5)
        proc_2.wait(timeout=5)

    def test_symlink_aliasing_and_deterministic_lock_ordering_prevent_deadlock(self) -> None:
        kdir, bdir = _setup_fake_workspace(self.root, "canon")
        klink = self.root / "kernel_alias_symlink"
        blink = self.root / "build_alias_symlink"
        klink.symlink_to(kdir)
        blink.symlink_to(bdir)

        # Worker A uses canonical real paths; Worker B uses symlinks -> MUST contend on same locks!
        proc_a = self._spawn_worker(
            {
                "worker_label": "A",
                "kernel_dir": str(kdir),
                "build_dir": str(bdir),
                "integration_mode": "standalone",
                "test_code": "/* A */",
                "pause_for_go": True,
            }
        )
        ev_a = _read_json_line(proc_a, timeout_sec=10.0)
        assert ev_a is not None and ev_a["event"] == "IN_BUILD"

        proc_b = self._spawn_worker(
            {
                "worker_label": "B_LINK",
                "kernel_dir": str(klink),
                "build_dir": str(blink),
                "integration_mode": "standalone",
                "test_code": "/* B */",
                "lock_mode": "fail_fast",
            }
        )
        done_b = _read_json_line(proc_b, timeout_sec=5.0)
        assert done_b is not None
        self.assertFalse(done_b["result"]["ok"])
        self.assertEqual(done_b["result"]["error_type"], "WorkspaceLockTimeoutError")
        self._send_go(proc_a)
        done_a = _read_json_line(proc_a, timeout_sec=10.0)
        assert done_a is not None and done_a["result"]["ok"]
        proc_a.wait(timeout=5)
        proc_b.wait(timeout=5)

        # AB / BA multi-lock stress across 2 independent processes MUST NEVER deadlock!
        dir_x = self.root / "lock_dir_x"
        dir_y = self.root / "lock_dir_y"
        dir_x.mkdir()
        dir_y.mkdir()
        p1 = self._spawn_worker(
            {
                "action": "lock_order_hammer",
                "worker_label": "H1",
                "paths": [str(dir_x), str(dir_y)],
                "iterations": 20,
            }
        )
        p2 = self._spawn_worker(
            {
                "action": "lock_order_hammer",
                "worker_label": "H2",
                "paths": [str(dir_y), str(dir_x)],
                "iterations": 20,
            }
        )
        d1 = _read_json_line(p1, timeout_sec=10.0)
        d2 = _read_json_line(p2, timeout_sec=10.0)
        self.assertIsNotNone(d1)
        self.assertIsNotNone(d2)
        assert d1 is not None and d2 is not None
        self.assertTrue(d1["result"]["ok"], f"H1 failed: {d1}")
        self.assertTrue(d2["result"]["ok"], f"H2 failed: {d2}")
        self.assertEqual(
            d1["result"]["events"]["last_ordered"],
            d2["result"]["events"]["last_ordered"],
        )
        p1.wait(timeout=5)
        p2.wait(timeout=5)

    def test_holder_abnormal_exit_exception_recovers_and_sigkill_detects_dirty_scene(self) -> None:
        # Sub-case 1: Holder raises Python exception -> cleans up & releases lock -> waiter succeeds!
        kdir1, bdir1 = _setup_fake_workspace(self.root, "crash_exc")
        proc_a = self._spawn_worker(
            {
                "worker_label": "A_EXC",
                "kernel_dir": str(kdir1),
                "build_dir": str(bdir1),
                "integration_mode": "in_file_include",
                "test_code": "/* A_EXC */",
                "pause_for_go": True,
                "raise_in_build": "simulated build crash",
            }
        )
        ev_a = _read_json_line(proc_a, timeout_sec=10.0)
        assert ev_a is not None and ev_a["event"] == "IN_BUILD"

        proc_b = self._spawn_worker(
            {
                "worker_label": "B_AFTER_EXC",
                "kernel_dir": str(kdir1),
                "build_dir": str(bdir1),
                "integration_mode": "in_file_include",
                "test_code": "/* B_OK */",
                "pause_for_go": False,
            }
        )
        self.assertIsNone(_read_json_line(proc_b, timeout_sec=0.3))
        self._send_go(proc_a)

        done_a = _read_json_line(proc_a, timeout_sec=10.0)
        assert done_a is not None
        self.assertFalse(done_a["result"]["ok"])
        self.assertEqual(done_a["result"]["error_type"], "RuntimeError")

        ev_b = _read_json_line(proc_b, timeout_sec=10.0)
        assert ev_b is not None and ev_b["event"] == "IN_BUILD"
        done_b = _read_json_line(proc_b, timeout_sec=10.0)
        assert done_b is not None and done_b["result"]["ok"]
        self.assertIn("/* B_OK */", done_b["result"]["events"]["inline_after_pause"])
        proc_a.wait(timeout=5)
        proc_b.wait(timeout=5)
        self.assertEqual(
            (kdir1 / "drivers" / "hwmon" / "sample_drv.c").read_text(encoding="utf-8"),
            SAMPLE_DRIVER_C,
        )

        # Sub-case 2: Holder is hard-killed (SIGKILL) mid-write -> OS releases flock ->
        # waiting process MUST NOT hang and MUST detect dead holder's journal cleanly!
        kdir2, shared_b2 = _setup_fake_workspace(self.root, "crash_sigkill_a")
        kdir2_other, _ = _setup_fake_workspace(self.root, "crash_sigkill_b")
        proc_kill = self._spawn_worker(
            {
                "worker_label": "A_KILL",
                "kernel_dir": str(kdir2),
                "build_dir": str(shared_b2),
                "integration_mode": "in_file_include",
                "test_code": "/* A_KILLED */",
                "pause_for_go": True,
            }
        )
        ev_k = _read_json_line(proc_kill, timeout_sec=10.0)
        assert ev_k is not None and ev_k["event"] == "IN_BUILD"

        proc_waiter = self._spawn_worker(
            {
                "worker_label": "B_AFTER_KILL",
                "kernel_dir": str(kdir2),
                "build_dir": str(shared_b2),
                "integration_mode": "in_file_include",
                "test_code": "/* B_WAIT */",
                "lock_mode": "wait",
                "lock_timeout_sec": 10.0,
            }
        )
        self.assertIsNone(_read_json_line(proc_waiter, timeout_sec=0.3))

        # SIGKILL holder immediately (finally cannot execute!)
        killed_pid = proc_kill.pid
        proc_kill.kill()
        proc_kill.wait(timeout=5)

        # Waiting worker B wakes promptly, sees dead holder's journal, and refuses to clobber scene!
        done_w = _read_json_line(proc_waiter, timeout_sec=10.0)
        self.assertIsNotNone(done_w, "Waiter hung after holder SIGKILL")
        assert done_w is not None
        res_w = done_w["result"]
        self.assertFalse(res_w["ok"])
        self.assertEqual(res_w["error_type"], "WorkspaceDirtyError")
        self.assertEqual(res_w["holder_pid"], killed_pid)
        self.assertFalse(res_w["holder_alive"])
        proc_waiter.wait(timeout=5)

        # Scene left by SIGKILLed holder MUST remain intact for forensic inspection (never blindly deleted!)
        self.assertTrue((kdir2 / "drivers" / "hwmon" / INLINE_TEST_FILENAME).exists())
        self.assertTrue((kdir2 / WORKSPACE_JOURNAL_FILENAME).exists())
        self.assertTrue((shared_b2 / WORKSPACE_JOURNAL_FILENAME).exists())

        # Sub-case 3: A DIFFERENT kernel_dir trying to reuse the SAME shared_b2 after SIGKILL
        # MUST ALSO detect shared_b2's unfinished journal and refuse reuse!
        proc_other = self._spawn_worker(
            {
                "worker_label": "C_SHARED_BUILD",
                "kernel_dir": str(kdir2_other),
                "build_dir": str(shared_b2),
                "integration_mode": "standalone",
                "test_code": "/* C */",
                "lock_mode": "wait",
                "lock_timeout_sec": 5.0,
            }
        )
        done_other = _read_json_line(proc_other, timeout_sec=10.0)
        assert done_other is not None
        self.assertFalse(done_other["result"]["ok"])
        self.assertEqual(done_other["result"]["error_type"], "WorkspaceDirtyError")
        self.assertEqual(done_other["result"]["holder_pid"], killed_pid)
        self.assertFalse(done_other["result"]["holder_alive"])
        proc_other.wait(timeout=5)

    def test_outer_mutation_and_regression_hold_lock_through_nested_eval_and_block_reentrant_eval(
        self,
    ) -> None:
        kdir, bdir = _setup_fake_workspace(self.root, "nested_lock")
        task = _make_task("in_file_include")
        drv = kdir / task.target_file

        # 1. Nested evaluate_task_mutations: outer holds lock across control eval, mutant evals,
        #    and nested evaluate_candidate without deadlocking itself, while blocking external procs!
        external_checks: List[Tuple[str, str]] = []

        def fake_cmd(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                # Verify another OS process is rejected while we are inside nested build!
                if len(external_checks) < 2:
                    probe_proc = self._spawn_worker(
                        {
                            "worker_label": f"EXT_{len(external_checks)}",
                            "kernel_dir": str(kdir),
                            "build_dir": str(bdir),
                            "integration_mode": "standalone",
                            "test_code": "/* EXT */",
                            "lock_mode": "fail_fast",
                        }
                    )
                    done_ext = _read_json_line(probe_proc, timeout_sec=5.0)
                    assert done_ext is not None
                    external_checks.append(
                        (
                            "blocked" if not done_ext["result"]["ok"] else "entered",
                            str(done_ext["result"].get("error_type")),
                        )
                    )
                    probe_proc.wait(timeout=5)
                return subprocess.CompletedProcess(cmd, 0, stdout="ok")
            return subprocess.CompletedProcess(cmd, 0, stdout=PASSING_KTAP)

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=fake_cmd):
            mut_res = evaluate_task_mutations(
                task,
                {"s1": "/* suite */"},
                kdir,
                bdir,
                max_mutants=1,
            )
            probe_res = probe_dev_mutants(task, "/* suite */", kdir, bdir, max_mutants=1)

        self.assertGreaterEqual(len(mut_res.mutants_generated), 1)
        self.assertEqual(probe_res.task_id, task.task_id)
        self.assertEqual(
            external_checks,
            [("blocked", "WorkspaceLockTimeoutError"), ("blocked", "WorkspaceLockTimeoutError")],
        )
        self.assertEqual(drv.read_text(encoding="utf-8"), SAMPLE_DRIVER_C)

        # 2. Nested evaluate_real_bug_regression holds lock across BOTH patched fixed eval AND buggy eval!
        fixed_src = SAMPLE_DRIVER_C.replace("return x + 1;", "return x + 2;")
        patch_text = "".join(
            difflib.unified_diff(
                SAMPLE_DRIVER_C.splitlines(keepends=True),
                fixed_src.splitlines(keepends=True),
                fromfile=f"a/{task.target_file}",
                tofile=f"b/{task.target_file}",
            )
        )
        patch_path = self.root / "fix.patch"
        patch_path.write_text(patch_text, encoding="utf-8")
        case = RegressionCase(
            regression_id="reg_s4b",
            task_id=task.task_id,
            tier="easy",
            subsystem="drivers/hwmon",
            target_file=task.target_file,
            integration_mode="in_file_include",
            commit_sha="12345678",
            full_commit_sha="1234567890abcdef",
            subject="Fix return offset",
            fixes_tag="Fixes: 000000000000",
            patch_file=str(patch_path),
        )
        reg_ext_checks: List[str] = []

        def reg_fake_cmd(cmd, **kwargs):
            del kwargs
            if cmd[0] == "make":
                p_ext = self._spawn_worker(
                    {
                        "worker_label": "REG_EXT",
                        "kernel_dir": str(kdir),
                        "build_dir": str(bdir),
                        "integration_mode": "standalone",
                        "test_code": "/* EXT */",
                        "lock_mode": "fail_fast",
                    }
                )
                d_ext = _read_json_line(p_ext, timeout_sec=5.0)
                assert d_ext is not None
                reg_ext_checks.append(str(d_ext["result"].get("error_type")))
                p_ext.wait(timeout=5)
                return subprocess.CompletedProcess(cmd, 0, stdout="ok")
            return subprocess.CompletedProcess(cmd, 0, stdout=PASSING_KTAP)

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=reg_fake_cmd):
            reg_res = evaluate_real_bug_regression(case, task, "/* suite */", kdir, bdir)
        self.assertTrue(reg_res["patch_applied"])
        self.assertTrue(reg_res["fixed_passed"])
        # External process was blocked during BOTH fixed-driver build and buggy-driver build!
        self.assertEqual(reg_ext_checks, ["WorkspaceLockTimeoutError", "WorkspaceLockTimeoutError"])
        self.assertEqual(drv.read_text(encoding="utf-8"), SAMPLE_DRIVER_C)

        # 3. Accidental same-thread reentrant evaluate_candidate inside evaluate_candidate is blocked!
        standalone_task = _make_task("standalone")
        nested_err: List[BaseException] = []

        def recursive_cmd(cmd, **kwargs):
            del kwargs
            try:
                evaluate_candidate(standalone_task, "/* B */", kdir, bdir, collect_coverage=False)
            except BaseException as exc:
                nested_err.append(exc)
            # Slot must STILL contain /* A */ untouched!
            self.assertEqual(
                (kdir / SLOT_REL_DIR / "agent_test.c").read_text(encoding="utf-8"),
                "/* A */",
            )
            return subprocess.CompletedProcess(cmd, 1, stdout="compile fail\n")

        with patch("src.benchmark.evaluate_kunit._run_cmd", side_effect=recursive_cmd):
            evaluate_candidate(standalone_task, "/* A */", kdir, bdir, collect_coverage=False)
        self.assertEqual(len(nested_err), 1)
        self.assertIsInstance(nested_err[0], WorkspaceReentrantEvalError)
        self.assertEqual((kdir / SLOT_REL_DIR / "agent_test.c").read_text(encoding="utf-8"), STUB_AGENT_TEST_C)

    def test_pre_release_cleanliness_verification_quarantines_residue_before_unlock(self) -> None:
        kdir2, bdir2 = _setup_fake_workspace(self.root, "residue_exact")
        ws2 = KernelWorkspace(kdir2, bdir2)
        ghost2 = kdir2 / "drivers" / "hwmon" / "ghost_residue.c"
        with self.assertRaises(WorkspaceCleanupError) as ctx2:
            with ws2.transaction("simulate_silent_residue") as tx:
                # Registered BEFORE unlink_on_exit so in LIFO order it runs AFTER unlink,
                # simulating a silent residue left behind before lock release!
                tx.register_rollback(
                    "simulate_recreated_residue",
                    lambda: ghost2.write_text("still here!", encoding="utf-8"),
                )
                tx.unlink_on_exit(ghost2, label="unlink_ghost2")
                ghost2.write_text("initial", encoding="utf-8")

        self.assertTrue(any("verify_clean" in label for label, _ in ctx2.exception.cleanup_errors))
        self.assertIn(str(ghost2), ctx2.exception.contaminated_paths)
        self.assertTrue((kdir2 / WORKSPACE_JOURNAL_FILENAME).exists())
        self.assertTrue((bdir2 / WORKSPACE_JOURNAL_FILENAME).exists())
        jdata = json.loads((kdir2 / WORKSPACE_JOURNAL_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(jdata["status"], "contaminated")
        self.assertTrue(jdata["quarantined"])

        # Another independent OS process trying to use kdir2 MUST immediately fail with WorkspaceContaminatedError!
        proc_next = self._spawn_worker(
            {
                "worker_label": "NEXT",
                "kernel_dir": str(kdir2),
                "build_dir": str(bdir2),
                "integration_mode": "standalone",
                "test_code": "/* NEXT */",
            }
        )
        done_next = _read_json_line(proc_next, timeout_sec=5.0)
        assert done_next is not None
        self.assertFalse(done_next["result"]["ok"])
        self.assertEqual(done_next["result"]["error_type"], "WorkspaceContaminatedError")
        proc_next.wait(timeout=5)

    def test_layer2_isolated_workspaces_stale_paths_aliasing_fallback_and_report_lock(self) -> None:
        tpl_k, tpl_b = _setup_fake_workspace(self.root, "template")
        work_root = self.root / "work"
        out_root = self.root / "outputs"

        # 1. Colab /content/work/ guardrail rejects /content/drive/
        with self.assertRaises(WorkspaceIsolationError):
            assert_not_on_google_drive_mount(Path("/content/drive/MyDrive/Linux-Driver-Agent/work"))
        with self.assertRaises(WorkspaceIsolationError):
            provision_isolated_workspace(
                source_kernel_dir=tpl_k,
                source_build_dir=tpl_b,
                work_root=Path("/content/drive/MyDrive/Linux-Driver-Agent/workers"),
                experiment_id="exp_drive",
                worker_id="w1",
            )

        # 2. Provision two clean isolated workers (with lock file present in template to confirm exclusion)
        (tpl_k / WORKSPACE_LOCK_FILENAME).write_text("{}", encoding="utf-8")
        ws1 = provision_isolated_workspace(
            source_kernel_dir=tpl_k,
            source_build_dir=tpl_b,
            work_root=work_root,
            output_root=out_root,
            experiment_id="exp_01",
            worker_id="w1",
        )
        ws2 = provision_isolated_workspace(
            source_kernel_dir=tpl_k,
            source_build_dir=tpl_b,
            work_root=work_root,
            output_root=out_root,
            experiment_id="exp_01",
            worker_id="w2",
        )

        # Control files must NOT leak into worker copies
        self.assertFalse((ws1.kernel_dir / WORKSPACE_LOCK_FILENAME).exists())
        self.assertFalse((ws2.kernel_dir / WORKSPACE_LOCK_FILENAME).exists())

        # True file independence verified (zero shared dirs, symlinks, or hardlinks)
        audit_12 = verify_workspace_isolation(ws1, ws2)
        self.assertTrue(audit_12.isolated, f"Unexpected isolation issues: {audit_12.issues}")
        self.assertTrue(ws1.verify_independent_from((tpl_k, tpl_b)).isolated)

        # Output directories strictly isolated per experiment & worker
        assert ws1.output_layout is not None and ws2.output_layout is not None
        self.assertNotEqual(ws1.output_layout.worker_dir, ws2.output_layout.worker_dir)
        self.assertEqual(ws1.output_layout.summary_dir, ws2.output_layout.summary_dir)
        extra_layout = prepare_worker_output_dir(out_root, "exp_02", "w1")
        self.assertNotEqual(extra_layout.worker_dir, ws1.output_layout.worker_dir)

        # Run two independent OS processes concurrently on ws1 and ws2 -> BOTH run simultaneously!
        p1 = self._spawn_worker(
            {
                "worker_label": "W1",
                "kernel_dir": str(ws1.kernel_dir),
                "build_dir": str(ws1.build_dir),
                "integration_mode": "in_file_include",
                "test_code": "/* W1_TEST */",
                "pause_for_go": True,
                "write_build_marker": True,
            }
        )
        ev1 = _read_json_line(p1, timeout_sec=10.0)
        assert ev1 is not None and ev1["event"] == "IN_BUILD"
        p2 = self._spawn_worker(
            {
                "worker_label": "W2",
                "kernel_dir": str(ws2.kernel_dir),
                "build_dir": str(ws2.build_dir),
                "integration_mode": "in_file_include",
                "test_code": "/* W2_TEST */",
                "pause_for_go": True,
                "write_build_marker": True,
            }
        )
        ev2 = _read_json_line(p2, timeout_sec=10.0)
        assert ev2 is not None and ev2["event"] == "IN_BUILD"
        self._send_go(p1)
        self._send_go(p2)
        d1 = _read_json_line(p1, timeout_sec=10.0)
        d2 = _read_json_line(p2, timeout_sec=10.0)
        assert d1 is not None and d2 is not None
        self.assertTrue(d1["result"]["ok"])
        self.assertTrue(d2["result"]["ok"])
        self.assertIn("/* W1_TEST */", d1["result"]["events"]["inline_after_pause"])
        self.assertIn("/* W2_TEST */", d2["result"]["events"]["inline_after_pause"])
        p1.wait(timeout=5)
        p2.wait(timeout=5)

        # 3. Hardlink & symlink aliasing MUST be rejected by verify_workspace_isolation!
        fake_k_hard = self.root / "fake_hard_k"
        (fake_k_hard / "drivers" / "hwmon").mkdir(parents=True)
        os.link(
            ws1.kernel_dir / "drivers" / "hwmon" / "sample_drv.c",
            fake_k_hard / "drivers" / "hwmon" / "sample_drv.c",
        )
        hard_audit = verify_workspace_isolation((ws1.kernel_dir, None), (fake_k_hard, None))
        self.assertFalse(hard_audit.isolated)
        self.assertTrue(any("Hardlink aliasing" in issue for issue in hard_audit.issues))

        fake_k_sym = self.root / "fake_sym_k"
        (fake_k_sym / "drivers" / "hwmon").mkdir(parents=True)
        (fake_k_sym / "drivers" / "hwmon" / "sample_drv.c").symlink_to(
            ws1.kernel_dir / "drivers" / "hwmon" / "sample_drv.c"
        )
        sym_audit = verify_workspace_isolation((ws1.kernel_dir, None), (fake_k_sym, None))
        self.assertFalse(sym_audit.isolated)
        self.assertTrue(any("symlink" in issue.lower() for issue in sym_audit.issues))

        # 4. Stale absolute Kbuild paths MUST be detected when restoring/copying cached build dir!
        stale_b = self.root / "cached_build_with_stale_paths"
        shutil.copytree(tpl_b, stale_b)
        (stale_b / "source").symlink_to(tpl_k)
        (stale_b / "Makefile").write_text(
            f"MAKEARGS := -C {tpl_k} O={stale_b}\ninclude {tpl_k}/Makefile\n",
            encoding="utf-8",
        )
        (stale_b / "drivers" / "hwmon" / ".sample_drv.o.cmd").write_text(
            f"cmd_drivers/hwmon/sample_drv.o := gcc -I{tpl_k}/include -c {tpl_k}/drivers/hwmon/sample_drv.c\n",
            encoding="utf-8",
        )
        (stale_b / "prepare_manifest.json").write_text(
            json.dumps({"kernel_dir": str(tpl_k), "build_dir": str(stale_b)}),
            encoding="utf-8",
        )
        findings = detect_stale_build_paths(
            stale_b,
            expected_kernel_dir=ws1.kernel_dir,
            expected_build_dir=ws1.build_dir,
            forbidden_roots=[tpl_k, stale_b],
        )
        kinds = {f.kind for f in findings}
        self.assertEqual(kinds, {"symlink", "makefile", "manifest", "build_metadata"})

        with self.assertRaises(WorkspaceStaleBuildPathError) as stale_ctx:
            provision_isolated_workspace(
                source_kernel_dir=tpl_k,
                source_build_dir=stale_b,
                work_root=work_root,
                experiment_id="exp_stale",
                worker_id="w_bad",
                copy_build_dir=True,
            )
        self.assertGreaterEqual(len(stale_ctx.exception.findings), 4)
        # Failed staging directory MUST be cleaned up automatically
        self.assertFalse((work_root / "exp_stale" / "worker_w_bad").exists())

        # copy_build_dir=False provisions a fresh empty build dir cleanly even when cached build has stale paths!
        ws_fresh = provision_isolated_workspace(
            source_kernel_dir=tpl_k,
            source_build_dir=stale_b,
            work_root=work_root,
            experiment_id="exp_stale",
            worker_id="w_fresh",
            copy_build_dir=False,
        )
        self.assertTrue(ws_fresh.build_dir.is_dir())
        self.assertEqual(list(ws_fresh.build_dir.iterdir()), [])

        # 5. Insufficient disk space -> plan_parallel_execution falls back to serial & provision raises!
        _DiskUsage = collections.namedtuple("DiskUsage", ["total", "used", "free"])
        tiny_usage = _DiskUsage(total=100 * 1024 * 1024, used=99 * 1024 * 1024, free=1024 * 1024)
        with patch("src.kernel.workspace.shutil.disk_usage", return_value=tiny_usage):
            plan = plan_parallel_execution(
                4,
                kernel_dir=tpl_k,
                build_dir=tpl_b,
                work_root=work_root,
                estimated_worker_bytes=50 * 1024 * 1024,
            )
            self.assertEqual(plan.mode, "serial")
            self.assertEqual(plan.effective_workers, 1)
            self.assertTrue(plan.fallback_to_serial)
            self.assertIn("insufficient_disk_space", plan.fallback_reason or "")

            with self.assertRaises(WorkspaceInsufficientResourcesError):
                provision_isolated_workspace(
                    source_kernel_dir=tpl_k,
                    source_build_dir=tpl_b,
                    work_root=work_root,
                    experiment_id="exp_low_disk",
                    worker_id="w1",
                    min_free_bytes=10 * 1024 * 1024,
                )

        # 6. IsolatedWorkspace auto-quarantines dirty workspace on context exit instead of deleting!
        ws_dirty = provision_isolated_workspace(
            source_kernel_dir=tpl_k,
            source_build_dir=tpl_b,
            work_root=work_root,
            experiment_id="exp_quarantine",
            worker_id="w_dirty",
        )
        with ws_dirty:
            (ws_dirty.kernel_dir / WORKSPACE_JOURNAL_FILENAME).write_text(
                json.dumps({"status": "active", "pid": 999999, "root_tx_id": "dead"}),
                encoding="utf-8",
            )
        self.assertIsNotNone(ws_dirty.quarantined_path)
        assert ws_dirty.quarantined_path is not None
        self.assertTrue(ws_dirty.quarantined_path.exists())
        self.assertTrue((ws_dirty.quarantined_path / WORKSPACE_QUARANTINE_FILENAME).exists())
        self.assertFalse(ws_dirty.root_dir.exists())

        # In-place quarantine on shared directory blocks reuse without moving/deleting files
        shared_q = self.root / "shared_to_quarantine"
        shared_q.mkdir()
        (shared_q / "keep_me.c").write_text("evidence", encoding="utf-8")
        q_in_place = quarantine_workspace(shared_q, reason="manual contamination test")
        self.assertEqual(q_in_place, shared_q.resolve())
        self.assertTrue((shared_q / "keep_me.c").exists())
        q_health = inspect_workspace_health(shared_q)
        self.assertFalse(q_health.clean)
        self.assertEqual(q_health.status, "contaminated")

        # 7. SingleWriterReportLock enforces single-writer summary generation across processes!
        summary_dir = ws1.output_layout.summary_dir
        rw_a = self._spawn_worker(
            {
                "action": "report_writer",
                "worker_label": "REPORT_A",
                "summary_dir": str(summary_dir),
                "pause_for_go": True,
            }
        )
        ev_rwa = _read_json_line(rw_a, timeout_sec=10.0)
        assert ev_rwa is not None and ev_rwa["event"] == "IN_REPORT"

        # Fail-fast writer B is rejected immediately while A holds report lock
        rw_ff = self._spawn_worker(
            {
                "action": "report_writer",
                "worker_label": "REPORT_FF",
                "summary_dir": str(summary_dir),
                "lock_mode": "fail_fast",
            }
        )
        done_rwff = _read_json_line(rw_ff, timeout_sec=5.0)
        assert done_rwff is not None
        self.assertFalse(done_rwff["result"]["ok"])
        self.assertEqual(done_rwff["result"]["error_type"], "WorkspaceLockTimeoutError")
        rw_ff.wait(timeout=5)

        # Wait-mode writer B blocks until A finishes, then writes cleanly
        rw_b = self._spawn_worker(
            {
                "action": "report_writer",
                "worker_label": "REPORT_B",
                "summary_dir": str(summary_dir),
                "pause_for_go": False,
            }
        )
        self.assertIsNone(_read_json_line(rw_b, timeout_sec=0.3))
        self._send_go(rw_a)

        done_rwa = _read_json_line(rw_a, timeout_sec=10.0)
        assert done_rwa is not None and done_rwa["result"]["ok"]
        self.assertEqual(done_rwa["result"]["events"]["report_after_pause"], "REPORT_A")

        ev_rwb = _read_json_line(rw_b, timeout_sec=10.0)
        assert ev_rwb is not None and ev_rwb["event"] == "IN_REPORT"
        done_rwb = _read_json_line(rw_b, timeout_sec=10.0)
        assert done_rwb is not None and done_rwb["result"]["ok"]
        self.assertEqual(done_rwb["result"]["events"]["report_after_pause"], "REPORT_B")
        rw_a.wait(timeout=5)
        rw_b.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
