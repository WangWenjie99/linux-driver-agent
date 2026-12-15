"""Phase 1 automated KUnit + gcov/lcov benchmark evaluator (QEMU x86_64 + 9p).

Workflow (designed for Colab Linux with cached linux-6.12 in /content/work):
1. `prepare` (run ONCE per Colab session):
   - Installs a permanent KUnit evaluation slot at `drivers/kunit_agent_slot/`.
   - Adds targeted `GCOV_PROFILE_<obj> := y` ONLY for the 16 benchmark target files.
   - Builds a tiny ~1MB BusyBox initramfs that mounts debugfs + virtio-9p and exports `.gcda` files.
   - Configures & builds the base x86_64 kernel ONCE (`configs/phase1_base.kunitconfig`).
   - Captures optional boot-baseline gcov lines (lines hit purely during kernel boot, before tests).

2. `evaluate` (run on EVERY Agent candidate test — fast incremental loop!):
   - Writes the candidate test C file into `drivers/kunit_agent_slot/agent_test.c`.
   - Runs incremental `make ARCH=x86_64 O=<build_dir> -j<jobs> bzImage`.
   - Boots QEMU with `-initrd <initramfs>` and virtio-9p shared host folder to execute KUnit tests
     and automatically copy `/sys/kernel/debug/gcov/**/*.gcda` back to the host.
   - Parses KTAP pass/fail/skip + panic diagnostics, and runs `lcov` (with pure `gcov` fallback)
     to compute exact line & branch coverage and uncovered line numbers on `task.target_file`.

3. `smoke-test`:
   - Runs a built-in golden KUnit test on `p1_easy_rtc_lib` (`drivers/rtc/lib.c`) to verify the
     entire incremental-build + QEMU + KTAP + gcov/lcov pipeline end-to-end.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .parsers import (
    CoverageResult,
    KUnitParseResult,
    parse_gcc_errors,
    parse_gcov_file,
    parse_ktap_output,
    parse_lcov_info,
)
from .tasks import DEFAULT_TASKS_PATH, KUnitTask, get_task_by_id, load_tasks


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CONFIG = REPO_ROOT / "configs" / "phase1_base.kunitconfig"

SLOT_REL_DIR = Path("drivers/kunit_agent_slot")
GCOV_MARKER = "# LINUX_DRIVER_AGENT_GCOV"

SLOT_KCONFIG = """# SPDX-License-Identifier: GPL-2.0
config KUNIT_AGENT_SLOT
\tbool "Linux-Driver-Agent KUnit evaluation slot"
\tdepends on KUNIT
\tselect RATIONAL
\tselect LINEAR_RANGES
\tselect RTC_LIB
\tselect REGMAP
\tselect REGMAP_RAM
\tselect USB_COMMON
\tselect DRM_KMS_HELPER if DRM
\tselect IIO_GTS_HELPER if IIO
\thelp
\t  Permanent evaluation slot used by Linux-Driver-Agent to compile
\t  and execute candidate KUnit driver tests incrementally.
"""

SLOT_MAKEFILE = """# SPDX-License-Identifier: GPL-2.0
obj-$(CONFIG_KUNIT_AGENT_SLOT) += agent_test.o
"""

STUB_AGENT_TEST_C = """// SPDX-License-Identifier: GPL-2.0
#include <kunit/test.h>

static void agent_slot_noop_test(struct kunit *test)
{
\tKUNIT_EXPECT_TRUE(test, true);
}

static struct kunit_case agent_slot_noop_cases[] = {
\tKUNIT_CASE(agent_slot_noop_test),
\t{}
};

static struct kunit_suite agent_slot_noop_suite = {
\t.name = "agent_slot_noop",
\t.test_cases = agent_slot_noop_cases,
};

kunit_test_suite(agent_slot_noop_suite);
"""

SMOKE_TEST_RTC_LIB_C = """// SPDX-License-Identifier: GPL-2.0
#include <kunit/test.h>
#include <linux/rtc.h>

static void agent_rtc_month_and_year_days_test(struct kunit *test)
{
\t/* Leap year 2024 vs non-leap year 2023 (month is 0-based: 1 == Feb) */
\tKUNIT_EXPECT_EQ(test, rtc_month_days(1, 2024), 29);
\tKUNIT_EXPECT_EQ(test, rtc_month_days(1, 2023), 28);
\tKUNIT_EXPECT_EQ(test, rtc_month_days(0, 2024), 31);
\tKUNIT_EXPECT_EQ(test, rtc_year_days(1, 2, 2024), 60);
\tKUNIT_EXPECT_EQ(test, rtc_year_days(1, 2, 2023), 59);
}

static void agent_rtc_valid_tm_test(struct kunit *test)
{
\tstruct rtc_time tm = {
\t\t.tm_year = 124, /* 2024 */
\t\t.tm_mon = 1,    /* Feb */
\t\t.tm_mday = 29,
\t\t.tm_hour = 12,
\t\t.tm_min = 30,
\t\t.tm_sec = 45,
\t};

\tKUNIT_EXPECT_EQ(test, rtc_valid_tm(&tm), 0);

\ttm.tm_year = 123; /* 2023 is not a leap year */
\tKUNIT_EXPECT_NE(test, rtc_valid_tm(&tm), 0);

\ttm.tm_year = 124;
\ttm.tm_mon = 12; /* invalid month */
\tKUNIT_EXPECT_NE(test, rtc_valid_tm(&tm), 0);
}

static void agent_rtc_time64_roundtrip_test(struct kunit *test)
{
\tstruct rtc_time tm;
\ttime64_t ts = 1735689600LL; /* 2025-01-01 00:00:00 UTC */

\trtc_time64_to_tm(ts, &tm);
\tKUNIT_EXPECT_EQ(test, tm.tm_year, 125);
\tKUNIT_EXPECT_EQ(test, tm.tm_mon, 0);
\tKUNIT_EXPECT_EQ(test, tm.tm_mday, 1);
\tKUNIT_EXPECT_EQ(test, tm.tm_hour, 0);
\tKUNIT_EXPECT_EQ(test, tm.tm_min, 0);
\tKUNIT_EXPECT_EQ(test, tm.tm_sec, 0);
\tKUNIT_EXPECT_EQ(test, rtc_tm_to_time64(&tm), ts);
\tKUNIT_EXPECT_EQ(test, ktime_to_ns(rtc_tm_to_ktime(tm)), ts * NSEC_PER_SEC);
\t{
\t\tstruct rtc_time tm2 = rtc_ktime_to_tm(ktime_set(ts, 500));
\t\tKUNIT_EXPECT_EQ(test, tm2.tm_sec, 1);
\t}
}

static struct kunit_case agent_rtc_smoke_cases[] = {
\tKUNIT_CASE(agent_rtc_month_and_year_days_test),
\tKUNIT_CASE(agent_rtc_valid_tm_test),
\tKUNIT_CASE(agent_rtc_time64_roundtrip_test),
\t{}
};

static struct kunit_suite agent_rtc_smoke_suite = {
\t.name = "agent_rtc_smoke",
\t.test_cases = agent_rtc_smoke_cases,
};

kunit_test_suite(agent_rtc_smoke_suite);
"""


@dataclasses.dataclass
class EvalResult:
    task_id: str
    target_file: str
    compiled: bool
    kunit_passed: bool
    tests_run: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    tests_skipped: int = 0
    kernel_panic: bool = False
    line_coverage_pct: float = 0.0
    lines_covered: int = 0
    lines_total: int = 0
    branch_coverage_pct: float = 0.0
    branches_covered: int = 0
    branches_total: int = 0
    coverage_tool: str = "none"
    gcov_exported: bool = False
    build_seconds: float = 0.0
    run_seconds: float = 0.0
    gcc_errors: List[str] = dataclasses.field(default_factory=list)
    failed_cases: List[str] = dataclasses.field(default_factory=list)
    failure_diagnostics: List[str] = dataclasses.field(default_factory=list)
    panic_lines: List[str] = dataclasses.field(default_factory=list)
    covered_lines: List[int] = dataclasses.field(default_factory=list)
    uncovered_lines: List[int] = dataclasses.field(default_factory=list)
    notes: List[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalResult":
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


def _run_cmd(
    cmd: List[str],
    cwd: Optional[Path] = None,
    timeout: Optional[int] = None,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def install_agent_slot(kernel_dir: Path) -> Path:
    """Idempotently install drivers/kunit_agent_slot/ into the Linux source tree."""
    slot_dir = kernel_dir / SLOT_REL_DIR
    slot_dir.mkdir(parents=True, exist_ok=True)
    (slot_dir / "Kconfig").write_text(SLOT_KCONFIG, encoding="utf-8")
    (slot_dir / "Makefile").write_text(SLOT_MAKEFILE, encoding="utf-8")
    agent_c = slot_dir / "agent_test.c"
    if not agent_c.exists():
        agent_c.write_text(STUB_AGENT_TEST_C, encoding="utf-8")

    # Hook into drivers/Kconfig right before final endmenu
    drivers_kconfig = kernel_dir / "drivers" / "Kconfig"
    kconfig_line = 'source "drivers/kunit_agent_slot/Kconfig"'
    text = drivers_kconfig.read_text(encoding="utf-8")
    if kconfig_line not in text:
        idx = text.rfind("endmenu")
        if idx == -1:
            text = text.rstrip() + f"\n{kconfig_line}\n"
        else:
            text = text[:idx] + f"{kconfig_line}\n\n" + text[idx:]
        drivers_kconfig.write_text(text, encoding="utf-8")

    # Hook into drivers/Makefile
    drivers_makefile = kernel_dir / "drivers" / "Makefile"
    mk_line = "obj-$(CONFIG_KUNIT_AGENT_SLOT) += kunit_agent_slot/"
    mk_text = drivers_makefile.read_text(encoding="utf-8")
    if mk_line not in mk_text:
        mk_text = mk_text.rstrip() + f"\n{mk_line}\n"
        drivers_makefile.write_text(mk_text, encoding="utf-8")

    return agent_c


def enable_targeted_gcov(kernel_dir: Path, tasks: List[KUnitTask]) -> List[str]:
    """Add `GCOV_PROFILE_<obj> := y` to each benchmark target's Makefile (idempotent)."""
    modified: List[str] = []
    by_makefile: Dict[Path, List[str]] = {}
    for task in tasks:
        obj_path = Path(task.target_obj)
        mk_path = kernel_dir / obj_path.parent / "Makefile"
        by_makefile.setdefault(mk_path, []).append(obj_path.name)

    for mk_path, obj_names in sorted(by_makefile.items()):
        if not mk_path.exists():
            raise FileNotFoundError(f"Expected Makefile not found: {mk_path}")
        content = mk_path.read_text(encoding="utf-8")
        additions = []
        for obj_name in sorted(set(obj_names)):
            directive = f"GCOV_PROFILE_{obj_name} := y"
            if directive not in content:
                additions.append(directive)
        if additions:
            block = f"\n{GCOV_MARKER}\n" + "\n".join(additions) + "\n"
            mk_path.write_text(content.rstrip() + block, encoding="utf-8")
            modified.append(str(mk_path.relative_to(kernel_dir)))
    return modified


def build_gcov_initramfs(output_path: Path, busybox_bin: Optional[Path] = None) -> Path:
    """Create a tiny BusyBox initramfs that exports /sys/kernel/debug/gcov via virtio-9p."""
    if busybox_bin is None:
        found = shutil.which("busybox")
        if not found:
            raise RuntimeError(
                "busybox not found! On Ubuntu/Colab run: apt-get install -y busybox-static cpio"
            )
        busybox_bin = Path(found)

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    applets = [
        "sh",
        "mount",
        "mkdir",
        "find",
        "dirname",
        "cat",
        "sync",
        "reboot",
        "poweroff",
        "echo",
        "ls",
    ]

    init_script = """#!/bin/sh
export PATH=/bin
mount -t proc none /proc
mount -t sysfs none /sys
mount -t debugfs none /sys/kernel/debug
mkdir -p /mnt/gcov
if mount -t 9p -o trans=virtio,version=9p2000.L hostgcov /mnt/gcov; then
    if [ -d /sys/kernel/debug/gcov ]; then
        CNT=0
        cd /sys/kernel/debug/gcov
        for f in $(find . -name '*.gcda'); do
            d=$(dirname "$f")
            mkdir -p "/mnt/gcov/$d"
            cat "$f" > "/mnt/gcov/$f"
            CNT=$((CNT + 1))
        done
        sync
        echo "=== GCOV_EXPORT_DONE count=${CNT} ==="
    else
        echo "=== GCOV_DIR_MISSING ==="
    fi
else
    echo "=== GCOV_9P_MOUNT_FAILED ==="
fi
reboot -f
"""

    with tempfile.TemporaryDirectory(prefix="kunit_initramfs_") as tmp:
        root = Path(tmp)
        for d in ("bin", "proc", "sys", "dev", "mnt/gcov", "tmp"):
            (root / d).mkdir(parents=True, exist_ok=True)

        dest_bb = root / "bin" / "busybox"
        shutil.copy2(busybox_bin, dest_bb)
        dest_bb.chmod(0o755)
        for app in applets:
            os.symlink("busybox", root / "bin" / app)

        init_file = root / "init"
        init_file.write_text(init_script, encoding="utf-8")
        init_file.chmod(
            stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
        )

        # Pack with cpio newc + gzip
        shell_cmd = f"find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -9 > '{output_path}'"
        proc = _run_cmd(["bash", "-c", shell_cmd], cwd=root)
        if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Failed to build initramfs:\n{proc.stdout}")

    return output_path


def _detect_lcov_major_version() -> int:
    proc = _run_cmd(["lcov", "--version"])
    if proc.returncode != 0:
        return 0
    for token in proc.stdout.replace(".", " ").split():
        if token.isdigit():
            return int(token)
    return 1


def _extract_coverage_for_target(
    kernel_dir: Path,
    build_dir: Path,
    gcov_export_dir: Path,
    task: KUnitTask,
    baseline_lines: Optional[List[int]] = None,
) -> Tuple[CoverageResult, bool]:
    """Pair exported `.gcda` with build-dir `.gcno` and compute line/branch coverage."""
    obj_rel = Path(task.target_obj)
    stem = obj_rel.stem
    gcda_name = f"{stem}.gcda"
    gcno_path = build_dir / obj_rel.with_suffix(".gcno")

    # Find exported .gcda matching the target's directory/stem
    expected_suffix = str(obj_rel.with_suffix(".gcda")).replace("\\", "/")
    exported_gcda: Optional[Path] = None
    for cand in gcov_export_dir.rglob(gcda_name):
        if str(cand).replace("\\", "/").endswith(expected_suffix):
            exported_gcda = cand
            break
    if exported_gcda is None:
        matches = list(gcov_export_dir.rglob(gcda_name))
        if matches:
            exported_gcda = matches[0]

    if exported_gcda is None or not exported_gcda.exists() or exported_gcda.stat().st_size == 0:
        return CoverageResult(target_file=task.target_file), False

    if not gcno_path.exists():
        return CoverageResult(target_file=task.target_file), False

    # Place .gcda temporarily next to .gcno inside build_dir, run lcov/gcov, then ALWAYS clean up
    # so subsequent evaluations never inherit stale counts.
    placed_gcda = gcno_path.with_suffix(".gcda")
    shutil.copy2(exported_gcda, placed_gcda)
    try:
        # Strategy 1: lcov (preferred, handles headers & paths cleanly)
        lcov_ver = _detect_lcov_major_version()
        if lcov_ver > 0:
            with tempfile.NamedTemporaryFile(suffix=".info", delete=False) as tf:
                info_path = Path(tf.name)
            try:
                cmd = [
                    "lcov",
                    "--capture",
                    "--directory",
                    str(gcno_path.parent),
                    "--base-directory",
                    str(kernel_dir),
                    "--output-file",
                    str(info_path),
                ]
                if lcov_ver >= 2:
                    cmd.extend(
                        [
                            "--branch-coverage",
                            "--ignore-errors",
                            "inconsistent,gcov,source,empty,unused,format,negative",
                        ]
                    )
                else:
                    cmd.extend(["--rc", "lcov_branch_coverage=1"])

                proc = _run_cmd(cmd, cwd=build_dir)
                if proc.returncode == 0 and info_path.exists() and info_path.stat().st_size > 0:
                    cov = parse_lcov_info(
                        info_path.read_text(encoding="utf-8", errors="ignore"),
                        task.target_file,
                        baseline_covered_lines=baseline_lines,
                    )
                    if cov.lines_total > 0:
                        return cov, True
            finally:
                info_path.unlink(missing_ok=True)

        # Strategy 2: pure `gcov -b -c` fallback (run in build_dir so relative source paths resolve)
        gcmd = ["gcov", "-b", "-c", "-o", str(gcno_path.parent), str(placed_gcda)]
        gproc = _run_cmd(gcmd, cwd=build_dir)
        if gproc.returncode == 0:
            target_base = Path(task.target_file).name + ".gcov"
            generated = list(build_dir.glob("*.gcov"))
            try:
                gcov_file = build_dir / target_base
                if not gcov_file.exists() and generated:
                    gcov_file = generated[0]
                if gcov_file.exists():
                    cov = parse_gcov_file(
                        gcov_file.read_text(encoding="utf-8", errors="ignore"),
                        task.target_file,
                        baseline_covered_lines=baseline_lines,
                    )
                    if cov.lines_total > 0:
                        return cov, True
            finally:
                for gf in generated:
                    gf.unlink(missing_ok=True)

        return CoverageResult(target_file=task.target_file), True
    finally:
        placed_gcda.unlink(missing_ok=True)


def run_qemu_with_gcov(
    bzimage: Path,
    initramfs: Path,
    gcov_export_dir: Path,
    filter_glob: Optional[str] = None,
    timeout_sec: int = 90,
) -> Tuple[str, float, bool]:
    """Boot compiled x86_64 KUnit bzImage in QEMU with virtio-9p gcov extraction."""
    append_parts = ["console=ttyS0", "kunit.enable=1", "rdinit=/init"]
    if filter_glob:
        append_parts.append(f"kunit.filter_glob={filter_glob}")

    cmd = [
        "qemu-system-x86_64",
        "-nodefaults",
        "-m",
        "1024",
        "-kernel",
        str(bzimage),
        "-initrd",
        str(initramfs),
        "-fsdev",
        f"local,id=gcovfs,path={gcov_export_dir},security_model=none",
        "-device",
        "virtio-9p-pci,fsdev=gcovfs,mount_tag=hostgcov",
        "-append",
        " ".join(append_parts),
        "-no-reboot",
        "-nographic",
        "-serial",
        "stdio",
    ]
    t0 = time.monotonic()
    timed_out = False
    try:
        proc = _run_cmd(cmd, timeout=timeout_sec)
        output = proc.stdout
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        raw_out = exc.stdout or ""
        output = raw_out.decode("utf-8", errors="ignore") if isinstance(raw_out, bytes) else raw_out
        output += f"\n[EVALUATOR ERROR] QEMU timed out after {timeout_sec}s\n"
    elapsed = round(time.monotonic() - t0, 2)
    gcov_ok = "=== GCOV_EXPORT_DONE" in output and not timed_out
    return output, elapsed, gcov_ok


def prepare_environment(
    kernel_dir: Path,
    build_dir: Path,
    base_config: Path = DEFAULT_BASE_CONFIG,
    tasks_path: Path = DEFAULT_TASKS_PATH,
    jobs: Optional[int] = None,
    capture_baseline: bool = True,
) -> Dict[str, Any]:
    """One-time base setup: slot install, targeted gcov, BusyBox initramfs, base bzImage."""
    kernel_dir = kernel_dir.resolve()
    build_dir = build_dir.resolve()
    jobs = jobs or (os.cpu_count() or 2)
    tasks = load_tasks(tasks_path)

    print(f"[prepare] 1/5 Installing permanent KUnit slot at {SLOT_REL_DIR} ...")
    agent_c = install_agent_slot(kernel_dir)
    agent_c.write_text(STUB_AGENT_TEST_C, encoding="utf-8")

    print(f"[prepare] 2/5 Enabling targeted gcov for {len(tasks)} benchmark targets ...")
    modified_mks = enable_targeted_gcov(kernel_dir, tasks)
    print(f"          Updated Makefiles: {modified_mks or '(already configured)'}")

    initramfs_path = build_dir / "gcov_initramfs.cpio.gz"
    build_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prepare] 3/5 Building BusyBox 9p initramfs -> {initramfs_path} ...")
    build_gcov_initramfs(initramfs_path)

    print(f"[prepare] 4/5 Running kunit.py config (--arch=x86_64) with {base_config.name} ...")
    cfg_cmd = [
        "./tools/testing/kunit/kunit.py",
        "config",
        "--arch=x86_64",
        f"--build_dir={build_dir}",
        f"--kunitconfig={base_config.resolve()}",
    ]
    cfg_proc = _run_cmd(cfg_cmd, cwd=kernel_dir)
    if cfg_proc.returncode != 0:
        raise RuntimeError(f"kunit.py config failed:\n{cfg_proc.stdout}")

    print(f"[prepare] 5/5 Building base x86_64 kernel once (jobs={jobs}) ...")
    t0 = time.monotonic()
    bld_cmd = ["make", "ARCH=x86_64", f"O={build_dir}", f"-j{jobs}", "bzImage"]
    bld_proc = _run_cmd(bld_cmd, cwd=kernel_dir)
    build_sec = round(time.monotonic() - t0, 2)
    if bld_proc.returncode != 0:
        errs = parse_gcc_errors(bld_proc.stdout)
        raise RuntimeError(
            f"Base kernel build failed after {build_sec}s.\nTop errors:\n"
            + "\n".join(errs or bld_proc.stdout.splitlines()[-30:])
        )

    baseline_path = build_dir / "boot_baseline_coverage.json"
    baseline_data: Dict[str, List[int]] = {}
    if capture_baseline:
        print("[prepare] Capturing boot-only gcov baseline (no-op test) ...")
        bzimage = build_dir / "arch" / "x86" / "boot" / "bzImage"
        with tempfile.TemporaryDirectory(prefix="gcov_boot_") as gdir:
            out, run_sec, gcov_ok = run_qemu_with_gcov(bzimage, initramfs_path, Path(gdir))
            if gcov_ok:
                for task in tasks:
                    cov, _ = _extract_coverage_for_target(
                        kernel_dir, build_dir, Path(gdir), task, baseline_lines=None
                    )
                    if cov.covered_lines:
                        baseline_data[task.task_id] = cov.covered_lines
            print(
                f"          Boot baseline done in {run_sec}s (gcov_ok={gcov_ok}, "
                f"targets_touched_by_boot={len(baseline_data)})"
            )
        baseline_path.write_text(json.dumps(baseline_data, indent=2), encoding="utf-8")

    summary = {
        "kernel_dir": str(kernel_dir),
        "build_dir": str(build_dir),
        "initramfs": str(initramfs_path),
        "base_build_seconds": build_sec,
        "targets_instrumented": len(tasks),
        "boot_baseline_targets": list(baseline_data.keys()),
    }
    print(f"[prepare] DONE! Base kernel ready in {build_sec}s.")
    return summary


def evaluate_candidate(
    task: KUnitTask,
    test_code: str,
    kernel_dir: Path,
    build_dir: Path,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    subtract_boot_baseline: bool = True,
    filter_glob: Optional[str] = None,
    collect_coverage: bool = True,
) -> EvalResult:
    """Incrementally compile candidate test, boot QEMU, parse KTAP + extract gcov/lcov coverage."""
    kernel_dir = kernel_dir.resolve()
    build_dir = build_dir.resolve()
    jobs = jobs or (os.cpu_count() or 2)

    agent_c = kernel_dir / SLOT_REL_DIR / "agent_test.c"
    bzimage = build_dir / "arch" / "x86" / "boot" / "bzImage"
    initramfs = build_dir / "gcov_initramfs.cpio.gz"
    baseline_path = build_dir / "boot_baseline_coverage.json"

    if not agent_c.parent.exists() or not initramfs.exists():
        raise RuntimeError(
            "Environment not prepared yet! Run `evaluate_kunit.py prepare` first."
        )

    baseline_lines: Optional[List[int]] = None
    if subtract_boot_baseline and baseline_path.exists():
        all_base = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_lines = all_base.get(task.task_id)

    # Write candidate test into the permanent evaluation slot
    agent_c.write_text(test_code, encoding="utf-8")

    try:
        # 1. Incremental build (only recompiles agent_test.c + relinks bzImage)
        t0 = time.monotonic()
        bld_cmd = ["make", "ARCH=x86_64", f"O={build_dir}", f"-j{jobs}", "bzImage"]
        bld_proc = _run_cmd(bld_cmd, cwd=kernel_dir)
        build_sec = round(time.monotonic() - t0, 2)

        if bld_proc.returncode != 0:
            return EvalResult(
                task_id=task.task_id,
                target_file=task.target_file,
                compiled=False,
                kunit_passed=False,
                build_seconds=build_sec,
                gcc_errors=parse_gcc_errors(bld_proc.stdout),
                notes=["Compilation failed; fix GCC/linker errors before running KUnit."],
            )

        # 2. Boot QEMU + run KUnit + export gcov via 9p
        with tempfile.TemporaryDirectory(prefix="gcov_run_") as gdir:
            gcov_dir = Path(gdir)
            serial_out, run_sec, gcov_ok = run_qemu_with_gcov(
                bzimage=bzimage,
                initramfs=initramfs,
                gcov_export_dir=gcov_dir,
                filter_glob=filter_glob,
                timeout_sec=timeout_sec,
            )

            ktap: KUnitParseResult = parse_ktap_output(serial_out)
            cov = CoverageResult(target_file=task.target_file)
            cov_exported = False
            if collect_coverage and gcov_ok:
                cov, cov_exported = _extract_coverage_for_target(
                    kernel_dir=kernel_dir,
                    build_dir=build_dir,
                    gcov_export_dir=gcov_dir,
                    task=task,
                    baseline_lines=baseline_lines,
                )

        notes: List[str] = []
        if ktap.tests_run == 0:
            notes.append("No KUnit test cases executed! Check kunit_test_suite(...) registration.")
        if not gcov_ok:
            notes.append("gcov 9p export marker not seen (check kernel panic or timeout).")
        elif not cov_exported:
            notes.append(f"No .gcda exported for {task.target_obj}.")

        return EvalResult(
            task_id=task.task_id,
            target_file=task.target_file,
            compiled=True,
            kunit_passed=ktap.all_passed,
            tests_run=ktap.tests_run,
            tests_passed=ktap.tests_passed,
            tests_failed=ktap.tests_failed,
            tests_skipped=ktap.tests_skipped,
            kernel_panic=ktap.kernel_panic,
            line_coverage_pct=cov.line_coverage_pct,
            lines_covered=cov.lines_covered,
            lines_total=cov.lines_total,
            branch_coverage_pct=cov.branch_coverage_pct,
            branches_covered=cov.branches_covered,
            branches_total=cov.branches_total,
            coverage_tool=cov.source_tool,
            gcov_exported=cov_exported,
            build_seconds=build_sec,
            run_seconds=run_sec,
            failed_cases=ktap.failed_cases,
            failure_diagnostics=ktap.failure_diagnostics,
            panic_lines=ktap.panic_lines,
            covered_lines=cov.covered_lines,
            uncovered_lines=cov.uncovered_lines,
            notes=notes,
        )
    finally:
        # Reset slot to clean stub so kernel tree always stays buildable
        agent_c.write_text(STUB_AGENT_TEST_C, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Linux-Driver-Agent Phase 1 KUnit + gcov/lcov evaluator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-tasks
    p_list = sub.add_parser("list-tasks", help="List all tasks in the Phase 1 benchmark")
    p_list.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p_list.add_argument("--tier", choices=["easy", "medium", "hard"], default=None)

    # prepare
    p_prep = sub.add_parser("prepare", help="One-time base kernel + initramfs + gcov setup")
    p_prep.add_argument("--kernel-dir", required=True, help="Path to unpacked linux-6.12")
    p_prep.add_argument("--build-dir", required=True, help="Output build dir (e.g. /content/work/.kunit_p1)")
    p_prep.add_argument("--base-config", default=str(DEFAULT_BASE_CONFIG))
    p_prep.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p_prep.add_argument("--jobs", type=int, default=None)
    p_prep.add_argument("--no-baseline", action="store_true")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a candidate KUnit test file on a task")
    p_eval.add_argument("--task-id", required=True)
    p_eval.add_argument("--test-file", required=True)
    p_eval.add_argument("--kernel-dir", required=True)
    p_eval.add_argument("--build-dir", required=True)
    p_eval.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p_eval.add_argument("--jobs", type=int, default=None)
    p_eval.add_argument("--timeout", type=int, default=90)
    p_eval.add_argument("--filter-glob", default=None)
    p_eval.add_argument("--keep-boot-baseline", action="store_true")
    p_eval.add_argument("--output-json", default=None)

    # smoke-test
    p_smoke = sub.add_parser("smoke-test", help="Run built-in golden test on p1_easy_rtc_lib")
    p_smoke.add_argument("--kernel-dir", required=True)
    p_smoke.add_argument("--build-dir", required=True)
    p_smoke.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    p_smoke.add_argument("--jobs", type=int, default=None)
    p_smoke.add_argument("--output-json", default=None)

    args = parser.parse_args(argv)

    if args.command == "list-tasks":
        tasks = load_tasks(args.tasks, tier=args.tier)
        print(f"Total tasks: {len(tasks)}")
        for t in tasks:
            up = "upstream-ref" if t.has_upstream_kunit else "no-upstream-test"
            print(
                f"  [{t.tier:6s}] {t.task_id:26s} | {t.target_file:38s} | "
                f"{t.source_lines:4d} lines | {up}"
            )
        return 0

    if args.command == "prepare":
        summary = prepare_environment(
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            base_config=Path(args.base_config),
            tasks_path=Path(args.tasks),
            jobs=args.jobs,
            capture_baseline=not args.no_baseline,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "evaluate":
        task = get_task_by_id(args.task_id, args.tasks)
        test_code = Path(args.test_file).read_text(encoding="utf-8")
        res = evaluate_candidate(
            task=task,
            test_code=test_code,
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            jobs=args.jobs,
            timeout_sec=args.timeout,
            subtract_boot_baseline=not args.keep_boot_baseline,
            filter_glob=args.filter_glob,
        )
        payload = json.dumps(res.to_dict(), indent=2, ensure_ascii=False)
        print(payload)
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(payload, encoding="utf-8")
        return 0 if res.kunit_passed else 1

    if args.command == "smoke-test":
        task = get_task_by_id("p1_easy_rtc_lib", args.tasks)
        res = evaluate_candidate(
            task=task,
            test_code=SMOKE_TEST_RTC_LIB_C,
            kernel_dir=Path(args.kernel_dir),
            build_dir=Path(args.build_dir),
            jobs=args.jobs,
        )
        payload = json.dumps(res.to_dict(), indent=2, ensure_ascii=False)
        print(payload)
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(payload, encoding="utf-8")
        return 0 if (res.kunit_passed and res.line_coverage_pct > 0) else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
