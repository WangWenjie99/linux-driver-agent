"""Kernel test-slot installation, targeted GCOV Makefile enablement, and inline test mounting.

Uses `src/kernel/workspace.py` as the single write/rollback entry for temporary
in-file KUnit mounting and restoration.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.core import KUnitTask
from src.kernel.workspace import mount_inline_files, unmount_inline_files


SLOT_REL_DIR = Path("drivers/kunit_agent_slot")
GCOV_MARKER = "# LINUX_DRIVER_AGENT_GCOV"
INLINE_TEST_FILENAME = "agent_kunit_inline.c"
INLINE_HOOK_MARKER = "/* LINUX_DRIVER_AGENT_INLINE_KUNIT_HOOK */"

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
            out_lines.append(f"/* stripped duplicate MODULE_IMPORT_NS({ns_m.group(1)}) */")
            continue
        out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if test_code.endswith("\n") or out_lines else "")


def mount_inline_kunit_test(target_path: Path, test_code: str) -> Tuple[bytes, Path]:
    """Attach an in-file #include KUnit test at the very end of target_path without shifting line numbers."""
    target_p = Path(target_path)
    original_bytes = target_p.read_bytes()
    original_text = original_bytes.decode("utf-8", errors="replace")
    sanitized_test = sanitize_inline_test_code(test_code, original_text)
    return mount_inline_files(
        target_path=target_p,
        sanitized_test_code=sanitized_test,
        inline_filename=INLINE_TEST_FILENAME,
        hook_marker=INLINE_HOOK_MARKER,
    )


def unmount_inline_kunit_test(
    target_path: Path,
    original_bytes: bytes,
    inline_path: Path,
    target_obj_path: Optional[Path] = None,
) -> None:
    """Atomically restore target_path byte-for-byte and remove inline test + compiled object."""
    unmount_inline_files(
        target_path=target_path,
        original_bytes=original_bytes,
        inline_path=inline_path,
        target_obj_path=target_obj_path,
    )
