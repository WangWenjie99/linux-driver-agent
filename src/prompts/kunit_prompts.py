"""System and task prompts for Phase 1 Baseline and ReAct KUnit Agent (v3)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from src.benchmark.tasks import KUnitTask

DRIVER_GUIDE_PATH = Path(__file__).with_name("kunit_driver_guide.md")


def load_driver_guide() -> str:
    if DRIVER_GUIDE_PATH.exists():
        return DRIVER_GUIDE_PATH.read_text(encoding="utf-8").strip()
    return ""


BASELINE_SYSTEM_PROMPT = """You are an expert Linux kernel driver engineer writing KUnit unit tests for Linux 6.12.

Rules:
1. Output ONE complete, self-contained C source file inside a single ```c ... ``` fenced code block.
2. You MUST `#include <kunit/test.h>` and register your test suite with `kunit_test_suite(<suite_name>);`.
3. Only include real Linux 6.12 headers and call real exported/non-static functions declared in headers.
4. Use KUnit assertions (`KUNIT_EXPECT_EQ`, `KUNIT_EXPECT_NE`, `KUNIT_EXPECT_TRUE`, `KUNIT_EXPECT_FALSE`, `KUNIT_EXPECT_STREQ`, `KUNIT_ASSERT_NOT_ERR_OR_NULL`, etc.).
5. Cover normal behavior, edge cases, boundary values, and error paths. Never trigger a kernel panic or memory leak (clean up any registered clocks, devices, software nodes, or regmaps).
6. If the target requires a module symbol namespace, include `MODULE_IMPORT_NS(<NS>);`.
7. Add `MODULE_LICENSE("GPL");` at the bottom of the file.
"""


AGENT_BASE_SYSTEM_PROMPT = """You are an autonomous Linux 6.12 kernel KUnit test-generation Agent.
Your goal is to write a high-quality, compiling, 100%-passing, high-coverage, bug-catching C KUnit unit test file for the assigned Linux driver source file.

## Available Tools
You interact with the kernel workspace using ONE action per turn:

1. `read_file` — Read numbered lines (up to 450 lines per call) of a kernel source/header file, OR your own candidate test (`drivers/kunit_agent_slot/agent_test.c`). Existing upstream KUnit tests are blocked.
   Args: `{"path": "include/linux/rtc.h", "start_line": 1, "end_line": 220}`
2. `search_code` — Exact-string search in `.h`/`.c` files under a file or directory prefix (default `"include"`).
   Args: `{"query": "struct rtc_time", "path_prefix": "include/linux", "max_results": 20}`
3. `write_and_run_test` — **(PREFERRED, 1-turn fast loop!)** Save your complete candidate C KUnit test file, incrementally compile it into Linux 6.12, boot QEMU, run KUnit, and immediately return structured GCC errors (with failing code snippets), full KTAP pass/fail `Expected ...` diagnostics, panic RIP/Call Trace, line/branch coverage, and `uncovered_source_preview`.
   IMPORTANT: Put `"args": {}` in the JSON header and place the complete C source in a ```c ... ``` fenced code block IMMEDIATELY AFTER the JSON block (NEVER put C code inside JSON strings).
4. `write_test_file` / `run_kunit_and_parse` — Legacy 2-step equivalents; prefer `write_and_run_test` to save turns!
5. `finish` — Stop once you have a compiling, 100%-passing, high-coverage KUnit suite.
   Args: `{"summary": "short summary of tests and coverage"}`

## Strict Output Format (FOLLOW EXACTLY)
CRITICAL RULES:
- Output **ONLY ONE single action** for THIS turn and STOP immediately.
- NEVER fabricate or simulate `### USER`, `### ASSISTANT`, `Tool result`, or future turns!
- For `write_and_run_test` (or `write_test_file`), ALWAYS keep `"args": {}` empty and place the C source in a separate ```c ... ``` fenced block right below the JSON block (NEVER put C code inside JSON strings).

Example (reading a header):
```json
{
  "thought": "Check exact signature of rtc_valid_tm in include/linux/rtc.h.",
  "action": "read_file",
  "args": {"path": "include/linux/rtc.h", "start_line": 1, "end_line": 180}
}
```

Example (writing AND running candidate C test code in ONE turn):
```json
{
  "thought": "Write comprehensive KUnit test cases and immediately compile + run in QEMU.",
  "action": "write_and_run_test",
  "args": {}
}
```
```c
// SPDX-License-Identifier: GPL-2.0
#include <kunit/test.h>
...
MODULE_LICENSE("GPL");
```

## Strategy & Turn-Budget Discipline
- **Do NOT spend more than 2–4 turns reading before your first `write_and_run_test`!** Get real compiler + QEMU feedback early so you have multiple turns to repair errors and expand coverage.
- Always `#include <kunit/test.h>`, register with `kunit_test_suite(<suite>);`, add any required `MODULE_IMPORT_NS(<NS>);`, and end with `MODULE_LICENSE("GPL");`.
- Never guess struct fields, opaque types, or helper names — verify in `include/` first using `search_code` / `read_file`.
- If compilation fails, fix EVERY error reported in `gcc_errors` / `failing_test_code_snippets` and re-run via `write_and_run_test`.
- If a KUnit expectation fails or panics, inspect the exact `Expected ...` lines in `failure_diagnostics` (or `RIP:`/`Call Trace:` in `panic_lines`), verify the real driver behavior, fix the test, and re-run.
- **Coverage-Guided Iteration**: Once `compiled: true` and `kunit_passed: true`, if `line_coverage_pct < 80%` (or `branch_coverage_pct < 70%`) and you have >= 2 turns left, inspect `uncovered_source_preview` and add targeted edge/error/flag tests using `write_and_run_test` before calling `finish`!
- Write **strong, exact assertions** (`KUNIT_EXPECT_EQ`, `KUNIT_EXPECT_STREQ`, exact error codes, exact register bits) so tests catch subtle off-by-one and error-path bugs.
"""


MUTATION_GUIDED_ADDENDUM = """## Stage 2: Mutation-Guided Assertion Hardening (Agent v4)
- You also have `probe_mutants` (Args: `{"max_mutants": 3}`), and the harness may automatically probe your passing suite against realistic simulated driver bugs (off-by-one boundary shifts, suppressed errnos, flipped bitmasks) when you call `finish`.
- When surviving mutants are reported, DO NOT weaken or delete existing passing tests. Instead, inspect the exact `original_line` vs `mutated_line` and `assertion_hint`, add targeted boundary inputs (`limit - 1`, `limit`, `limit + 1`, exact negative errnos, exact register bits), and re-verify with `write_and_run_test` so the test suite passes 100% on the real driver while catching those faults!
"""


def get_agent_system_prompt(
    include_driver_guide: bool = True,
    mutation_guided: bool = False,
) -> str:
    parts = [AGENT_BASE_SYSTEM_PROMPT]
    if mutation_guided:
        parts.append(MUTATION_GUIDED_ADDENDUM.strip())
    if include_driver_guide:
        guide = load_driver_guide()
        if guide:
            parts.append(guide)
    return "\n\n---\n\n".join(parts) + "\n"


AGENT_SYSTEM_PROMPT = get_agent_system_prompt(include_driver_guide=True)


def _read_numbered_preview(kernel_dir: Path, rel_path: str, max_lines: int) -> str:
    full = kernel_dir / rel_path
    if not full.exists():
        return f"(File not found on disk: {rel_path})"
    lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    shown = min(total, max_lines)
    body = "\n".join(f"{i:4d}: {lines[i - 1]}" for i in range(1, shown + 1))
    note = (
        f"Showing all {total} lines."
        if shown == total
        else f"Showing lines 1-{shown} of {total}. Use `read_file` to inspect remaining lines."
    )
    return f"### Target Source: `{rel_path}` ({note})\n```c\n{body}\n```"


def _build_target_function_index(
    kernel_dir: Path, rel_path: str, target_functions: List[str], preview_cap: int = 700
) -> str:
    """Locate approximate definition lines of target functions in large driver C files."""
    full = kernel_dir / rel_path
    if not full.exists():
        return ""
    lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) <= preview_cap:
        return ""
    hits: List[str] = []
    for fn in target_functions:
        pat = re.compile(rf"\b{re.escape(fn)}\s*\(")
        found_line = None
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if (
                stripped.startswith("*")
                or stripped.startswith("//")
                or stripped.startswith("EXPORT_SYMBOL")
            ):
                continue
            if pat.search(line) and not stripped.endswith(";"):
                found_line = idx
                break
        if found_line is not None:
            hits.append(f"- `{fn}` -> line {found_line} (`{lines[found_line - 1].strip()[:90]}`)")
    if not hits:
        return ""
    return "### Target Function Line Index (jump directly with `read_file`)\n" + "\n".join(hits) + "\n\n"


def _build_integration_mode_instructions(task: KUnitTask) -> str:
    if task.integration_mode == "in_file_include":
        return (
            "- **Integration mode**: `in_file_include` — your test file will be `#include`d at the very end "
            f"of `{task.target_file}` (as `agent_kunit_inline.c`). You have **direct access to `static` functions, "
            "file-private structs, macros, and already-included headers** inside the target driver!\n"
            "  - Prefix your helper functions/globals with `agent_kunit_` to avoid symbol name collisions.\n"
            "  - Still `#include <kunit/test.h>` and register `kunit_test_suite(<suite>);`, but omit duplicate "
            "`MODULE_LICENSE(...)` if the target file already declares it."
        )
    return (
        "- **Integration mode**: `standalone` — compiled separately in `drivers/kunit_agent_slot/agent_test.c`. "
        "Include public headers and call only exported/non-static symbols."
    )


def build_baseline_prompt(task: KUnitTask, kernel_dir: Path, max_source_lines: int = 450) -> str:
    """Build single-shot prompt for the Baseline (no tools, no retries)."""
    headers_str = ", ".join(f"`<{h}>`" for h in task.headers)
    funcs_str = ", ".join(f"`{fn}`" for fn in task.target_functions)
    ns_note = (
        f"\n- Required module namespaces: "
        + ", ".join(f"`MODULE_IMPORT_NS({ns});`" for ns in task.module_import_ns)
        if task.module_import_ns and task.integration_mode != "in_file_include"
        else ""
    )
    mode_note = _build_integration_mode_instructions(task)
    source_block = _read_numbered_preview(kernel_dir, task.target_file, max_source_lines)

    # Also include tiny public headers if they are short (<= 90 lines) so baseline is fair
    extra_headers: List[str] = []
    for h in task.headers:
        hpath = kernel_dir / "include" / h
        if hpath.exists():
            hlines = hpath.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(hlines) <= 90:
                extra_headers.append(
                    f"### Header `include/{h}`\n```c\n" + "\n".join(hlines) + "\n```"
                )
    header_section = ("\n\n" + "\n\n".join(extra_headers)) if extra_headers else ""

    return f"""Write a complete Linux 6.12 KUnit C unit test file for `{task.target_file}`.

### Task Specification
- Task ID: `{task.task_id}` (tier: `{task.tier}`, subsystem: `{task.subsystem}`)
- Target source file: `{task.target_file}` ({task.source_lines} lines)
{mode_note}
- Key headers: {headers_str}
- Target functions to test: {funcs_str}{ns_note}
- Goal: Maximize line & branch coverage on `{task.target_file}` (especially the target functions) with accurate assertions covering normal cases, edge cases, and error paths.

{source_block}{header_section}

Output ONLY ONE complete C file inside a ```c ... ``` code block."""


def build_agent_initial_prompt(task: KUnitTask, kernel_dir: Path, max_turns: int) -> str:
    """Build the initial task prompt for the multi-turn ReAct KUnit Agent."""
    headers_str = ", ".join(f"`include/{h}`" for h in task.headers)
    funcs_str = ", ".join(f"`{fn}`" for fn in task.target_functions)
    ns_note = (
        "\n- **Required module namespaces**: "
        + ", ".join(f"`MODULE_IMPORT_NS({ns});`" for ns in task.module_import_ns)
        if task.module_import_ns and task.integration_mode != "in_file_include"
        else ""
    )
    mode_note = _build_integration_mode_instructions(task)

    # Inline up to 700 lines (covers Easy, Medium, and most real peripheral drivers completely on Turn 0);
    # for larger files, also attach a Target Function Line Index so Agent jumps straight to functions.
    preview_cap = 700
    source_block = _read_numbered_preview(kernel_dir, task.target_file, preview_cap)
    fn_index = _build_target_function_index(
        kernel_dir, task.target_file, task.target_functions, preview_cap=450
    )

    return f"""## Assigned KUnit Task
- **Task ID**: `{task.task_id}` (tier: `{task.tier}`, subsystem: `{task.subsystem}`)
- **Target file**: `{task.target_file}` ({task.source_lines} lines)
{mode_note}
- **Relevant headers**: {headers_str}
- **Target functions to test**: {funcs_str}{ns_note}
- **Turn budget**: `{max_turns}` turns total. Prefer 1-turn `write_and_run_test` so you can write your first test by Turn 3–4 and iterate to 100% pass + high coverage!

{fn_index}{source_block}

Begin! Quickly inspect any needed headers/functions, then call `write_and_run_test` to compile, execute in QEMU, and iterate until all tests pass with strong coverage."""
