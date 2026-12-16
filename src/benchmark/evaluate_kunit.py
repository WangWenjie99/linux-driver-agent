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
import re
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
INLINE_TEST_FILENAME = "agent_kunit_inline.c"
INLINE_HOOK_MARKER = "/* LINUX_DRIVER_AGENT_INLINE_KUNIT_HOOK */"

KASAN_KCONFIG_LINES = [
    "CONFIG_KASAN=y",
    "CONFIG_KASAN_GENERIC=y",
    "CONFIG_KASAN_INLINE=y",
]

UBSAN_KCONFIG_LINES = [
    "CONFIG_UBSAN=y",
    "CONFIG_UBSAN_BOUNDS=y",
    "CONFIG_UBSAN_SHIFT=y",
]

IDLE_SLOT_TEST_C = """// SPDX-License-Identifier: GPL-2.0
/* Idle placeholder while an in_file_include KUnit test is active. */
#include <linux/compiler_attributes.h>

static int __maybe_unused agent_slot_idle_placeholder;
"""

SLOT_KCONFIG = """# SPDX-License-Identifier: GPL-2.0
config KUNIT_AGENT_SLOT
\tbool "Linux-Driver-Agent KUnit evaluation slot"
\tdepends on KUNIT
\tselect RATIONAL
\tselect LINEAR_RANGES
\tselect RTC_LIB
\tselect REGMAP
\tselect REGMAP_RAM
\tselect REGMAP_I2C if I2C
\tselect USB_COMMON
\tselect DRM_KMS_HELPER if DRM
\tselect DRM_BUDDY if DRM
\tselect IIO_GTS_HELPER if IIO
\tselect GPIO_REGMAP if GPIOLIB
\tselect INPUT_MATRIXKMAP if INPUT
\tselect INPUT_SPARSEKMAP if INPUT
\tselect INPUT_FF_MEMLESS if INPUT
\tselect SPI_MEM if SPI
\tselect PHYLIB if NETDEVICES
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
    sanitizer_error: bool = False
    line_coverage_pct: float = 0.0
    lines_covered: int = 0
    lines_total: int = 0
    branch_coverage_pct: float = 0.0
    branches_covered: int = 0
    branches_total: int = 0
    target_line_coverage_pct: float = 0.0
    target_lines_covered: int = 0
    target_lines_total: int = 0
    target_branch_coverage_pct: float = 0.0
    target_branches_covered: int = 0
    target_branches_total: int = 0
    coverage_tool: str = "none"
    gcov_exported: bool = False
    build_seconds: float = 0.0
    run_seconds: float = 0.0
    gcc_errors: List[str] = dataclasses.field(default_factory=list)
    failed_cases: List[str] = dataclasses.field(default_factory=list)
    failure_diagnostics: List[str] = dataclasses.field(default_factory=list)
    panic_lines: List[str] = dataclasses.field(default_factory=list)
    sanitizer_lines: List[str] = dataclasses.field(default_factory=list)
    covered_lines: List[int] = dataclasses.field(default_factory=list)
    uncovered_lines: List[int] = dataclasses.field(default_factory=list)
    target_uncovered_lines: List[int] = dataclasses.field(default_factory=list)
    function_coverage: Dict[str, Dict[str, Any]] = dataclasses.field(default_factory=dict)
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
        encoding="utf-8",
        errors="replace",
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


def sanitize_inline_test_code(test_code: str, target_source: str) -> str:
    """Prevent duplicate MODULE_* macro conflicts when #include-ing tests into target_file.

    Preserves exact 1-to-1 line numbering so GCC/KUnit diagnostics map directly back to lines.
    """
    existing_macros = set()
    for macro in ("MODULE_LICENSE", "MODULE_AUTHOR", "MODULE_DESCRIPTION"):
        if re.search(rf"\b{macro}\s*\(", target_source):
            existing_macros.add(macro)

    existing_ns = set(
        re.findall(r'\bMODULE_IMPORT_NS\s*\(\s*"?([a-zA-Z0-9_]+)"?\s*\)', target_source)
    )

    out_lines: List[str] = []
    for line in test_code.splitlines():
        replaced = False
        for macro in existing_macros:
            if re.match(rf"^\s*{macro}\s*\(", line):
                out_lines.append(
                    f"/* stripped duplicate {macro} (already present in target driver) */"
                )
                replaced = True
                break
        if replaced:
            continue
        ns_m = re.match(r'^\s*MODULE_IMPORT_NS\s*\(\s*"?([a-zA-Z0-9_]+)"?\s*\)\s*;?', line)
        if ns_m and ns_m.group(1) in existing_ns:
            out_lines.append(
                f"/* stripped duplicate MODULE_IMPORT_NS({ns_m.group(1)}) */"
            )
            continue
        out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if test_code.endswith("\n") or out_lines else "")


def mount_inline_kunit_test(target_path: Path, test_code: str) -> Tuple[bytes, Path]:
    """Attach an in-file #include KUnit test at the very end of target_path without shifting line numbers."""
    original_bytes = target_path.read_bytes()
    original_text = original_bytes.decode("utf-8", errors="replace")

    sanitized_test = sanitize_inline_test_code(test_code, original_text)
    inline_path = target_path.parent / INLINE_TEST_FILENAME
    inline_path.write_text(sanitized_test, encoding="utf-8")

    trailer = f'\n{INLINE_HOOK_MARKER}\n#include "{INLINE_TEST_FILENAME}"\n'
    sep = "" if original_text.endswith("\n") else "\n"
    target_path.write_text(original_text + sep + trailer, encoding="utf-8")
    now = time.time() + 1.0
    os.utime(target_path, (now, now))
    return original_bytes, inline_path


def unmount_inline_kunit_test(
    target_path: Path,
    original_bytes: bytes,
    inline_path: Path,
    target_obj_path: Optional[Path] = None,
) -> None:
    """Atomically restore target_path byte-for-byte and remove inline test + compiled object."""
    target_path.write_bytes(original_bytes)
    now = time.time() + 2.0
    os.utime(target_path, (now, now))
    inline_path.unlink(missing_ok=True)
    if target_obj_path is not None:
        target_obj_path.unlink(missing_ok=True)


def build_effective_kunitconfig(
    base_config: Path,
    extra_kconfig: Optional[List[str]] = None,
    enable_kasan: bool = False,
    enable_ubsan: bool = False,
) -> str:
    """Merge base kunitconfig with extra CONFIG_* entries and optional KASAN/UBSAN flags."""
    base_text = base_config.read_text(encoding="utf-8")
    existing_keys = set()
    for raw in base_text.splitlines():
        s = raw.strip()
        if s.startswith("CONFIG_") and "=" in s:
            existing_keys.add(s.split("=", 1)[0].strip())

    additions: List[str] = []
    extra_pool: List[str] = list(extra_kconfig or [])
    if enable_kasan:
        extra_pool.extend(KASAN_KCONFIG_LINES)
    if enable_ubsan:
        extra_pool.extend(UBSAN_KCONFIG_LINES)

    for entry in extra_pool:
        clean = entry.strip()
        if not clean or clean.startswith("#"):
            continue
        key = clean.split("=", 1)[0].strip() if "=" in clean else clean
        if key not in existing_keys:
            additions.append(clean)
            existing_keys.add(key)

    if not additions:
        return base_text
    return base_text.rstrip() + "\n\n# Dynamically added options (v1.1+)\n" + "\n".join(additions) + "\n"


def _extract_target_function_spans(
    kernel_dir: Path, task: KUnitTask
) -> Optional[Dict[str, Tuple[int, int]]]:
    """Compute exact 1-based [start_line, end_line] ranges for task.target_functions."""
    if not task.target_functions:
        return None
    target_path = kernel_dir / task.target_file
    if not target_path.exists():
        return None
    from src.tools.driver_analyzer import extract_c_functions

    spans = extract_c_functions(target_path.read_text(encoding="utf-8", errors="replace"))
    wanted = set(task.target_functions)
    mapping = {fn.name: (fn.start_line, fn.end_line) for fn in spans if fn.name in wanted}
    return mapping or None


def _extract_coverage_for_target(
    kernel_dir: Path,
    build_dir: Path,
    gcov_export_dir: Path,
    task: KUnitTask,
    baseline_lines: Optional[List[int]] = None,
    target_function_spans: Optional[Dict[str, Tuple[int, int]]] = None,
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
                        target_function_spans=target_function_spans,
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
                        target_function_spans=target_function_spans,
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
    mem_mb: int = 1024,
) -> Tuple[str, float, bool]:
    """Boot compiled x86_64 KUnit bzImage in QEMU with virtio-9p gcov extraction."""
    append_parts = ["console=ttyS0", "kunit.enable=1", "rdinit=/init"]
    if filter_glob:
        append_parts.append(f"kunit.filter_glob={filter_glob}")

    cmd = [
        "qemu-system-x86_64",
        "-nodefaults",
        "-m",
        str(mem_mb),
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
    enable_kasan: bool = False,
    enable_ubsan: bool = False,
    extra_kconfig: Optional[List[str]] = None,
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

    effective_cfg_path = build_dir / "effective.kunitconfig"
    effective_cfg_text = build_effective_kunitconfig(
        base_config=base_config.resolve(),
        extra_kconfig=extra_kconfig,
        enable_kasan=enable_kasan,
        enable_ubsan=enable_ubsan,
    )
    effective_cfg_path.write_text(effective_cfg_text, encoding="utf-8")

    san_label = []
    if enable_kasan:
        san_label.append("KASAN")
    if enable_ubsan:
        san_label.append("UBSAN")
    san_suffix = f" [{'+'.join(san_label)}]" if san_label else ""
    print(f"[prepare] 4/5 Running kunit.py config (--arch=x86_64) with {base_config.name}{san_suffix} ...")
    cfg_cmd = [
        "./tools/testing/kunit/kunit.py",
        "config",
        "--arch=x86_64",
        f"--build_dir={build_dir}",
        f"--kunitconfig={effective_cfg_path}",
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

    qemu_mem_mb = 2048 if enable_kasan else 1024
    baseline_path = build_dir / "boot_baseline_coverage.json"
    baseline_data: Dict[str, List[int]] = {}
    if capture_baseline:
        print("[prepare] Capturing boot-only gcov baseline (no-op test) ...")
        bzimage = build_dir / "arch" / "x86" / "boot" / "bzImage"
        with tempfile.TemporaryDirectory(prefix="gcov_boot_") as gdir:
            out, run_sec, gcov_ok = run_qemu_with_gcov(
                bzimage, initramfs_path, Path(gdir), mem_mb=qemu_mem_mb
            )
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
        "kasan_enabled": enable_kasan,
        "ubsan_enabled": enable_ubsan,
        "boot_baseline_targets": list(baseline_data.keys()),
    }
    print(f"[prepare] DONE! Base kernel ready in {build_sec}s.")
    return summary


def _detect_kasan_in_build_dir(build_dir: Path) -> bool:
    cfg = build_dir / ".config"
    if not cfg.exists():
        return False
    try:
        return "CONFIG_KASAN=y" in cfg.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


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
    """Incrementally compile candidate test, boot QEMU, parse KTAP + extract gcov/lcov coverage.

    Supports both:
    - `standalone`: compiles candidate in `drivers/kunit_agent_slot/agent_test.c`
    - `in_file_include`: temporarily mounts `#include "agent_kunit_inline.c"` at the end of
      `task.target_file` (granting direct access to static functions & private structs) and
      atomically restores the original driver source byte-for-byte in `finally`.
    """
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

    # Extract function line spans BEFORE any inline mounting so line numbers match original source
    fn_spans = _extract_target_function_spans(kernel_dir, task) if collect_coverage else None

    is_inline = task.integration_mode == "in_file_include"
    target_path = kernel_dir / task.target_file
    original_target_bytes: Optional[bytes] = None
    inline_test_path: Optional[Path] = None

    if is_inline:
        if not target_path.exists():
            raise FileNotFoundError(f"Target driver source not found: {target_path}")
        # Silence the standalone noop slot so QEMU runs ONLY the inline driver test suite
        agent_c.write_text(IDLE_SLOT_TEST_C, encoding="utf-8")
        original_target_bytes, inline_test_path = mount_inline_kunit_test(target_path, test_code)
    else:
        # Write candidate test into the permanent standalone evaluation slot
        agent_c.write_text(test_code, encoding="utf-8")

    qemu_mem_mb = 2048 if _detect_kasan_in_build_dir(build_dir) else 1024

    try:
        # 1. Incremental build (only recompiles agent_test.c or target_file.c + relinks bzImage)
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
                mem_mb=qemu_mem_mb,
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
                    target_function_spans=fn_spans,
                )

        notes: List[str] = []
        if ktap.tests_run == 0:
            notes.append("No KUnit test cases executed! Check kunit_test_suite(...) registration.")
        if ktap.has_sanitizer_error:
            notes.append("KASAN/UBSAN memory or undefined-behavior violation detected! Fix memory safety before finishing.")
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
            sanitizer_error=ktap.has_sanitizer_error,
            line_coverage_pct=cov.line_coverage_pct,
            lines_covered=cov.lines_covered,
            lines_total=cov.lines_total,
            branch_coverage_pct=cov.branch_coverage_pct,
            branches_covered=cov.branches_covered,
            branches_total=cov.branches_total,
            target_line_coverage_pct=cov.target_line_coverage_pct,
            target_lines_covered=cov.target_lines_covered,
            target_lines_total=cov.target_lines_total,
            target_branch_coverage_pct=cov.target_branch_coverage_pct,
            target_branches_covered=cov.target_branches_covered,
            target_branches_total=cov.target_branches_total,
            coverage_tool=cov.source_tool,
            gcov_exported=cov_exported,
            build_seconds=build_sec,
            run_seconds=run_sec,
            failed_cases=ktap.failed_cases,
            failure_diagnostics=ktap.failure_diagnostics,
            panic_lines=ktap.panic_lines,
            sanitizer_lines=ktap.sanitizer_lines,
            covered_lines=cov.covered_lines,
            uncovered_lines=cov.uncovered_lines,
            target_uncovered_lines=cov.target_uncovered_lines,
            function_coverage=cov.function_coverage,
            notes=notes,
        )
    finally:
        # ALWAYS restore original target driver source (if inline) and clean standalone slot
        if is_inline and original_target_bytes is not None and inline_test_path is not None:
            unmount_inline_kunit_test(
                target_path=target_path,
                original_bytes=original_target_bytes,
                inline_path=inline_test_path,
                target_obj_path=build_dir / task.target_obj,
            )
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
    p_prep.add_argument("--kasan", action="store_true", help="Enable KASAN generic inline memory sanitizer")
    p_prep.add_argument("--ubsan", action="store_true", help="Enable UBSAN bounds/shift sanitizer")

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
            enable_kasan=args.kasan,
            enable_ubsan=args.ubsan,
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
