"""Pure-Python parsers for GCC build errors, Linux KUnit KTAP logs, and gcov/lcov output.

Keeping parsers pure Python (no kernel/QEMU dependency) lets us run unit tests locally on macOS
and also reuse the exact same concise feedback formatters inside the Phase 1 Agent tools (Step 2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# Matches GCC/Clang error lines such as:
#   ../drivers/kunit_agent_slot/agent_test.c:42:15: error: 'foo' undeclared
GCC_DIAG_RE = re.compile(
    r"^(?P<file>[^:\s][^:]*):(?P<line>\d+):(?P<col>\d+):\s*(?P<kind>fatal error|error):\s*(?P<msg>.+)$"
)
# Matches linker / modpost errors such as:
#   ld: drivers/kunit_agent_slot/agent_test.o: undefined reference to `foo'
#   ERROR: modpost: "foo" [...] undefined!
LINKER_ERR_RE = re.compile(
    r"(undefined reference to\s+.+|multiple definition of\s+.+|ERROR:\s+modpost:.+|ld:\s+.+error.+)",
    re.IGNORECASE,
)

# Kernel serial prefix like "[    0.412345] " or kunit.py prefix "[13:09:38] "
TIMESTAMP_PREFIX_RE = re.compile(r"^\s*\[\s*\d+(?:[:.]\d+)*\s*\]\s*")

# KTAP test result line (possibly indented for subtests):
#   ok 1 test_rtc_valid
#   not ok 2 test_rtc_leap # reason
#   ok 3 test_skip # SKIP skipped for demo
KTAP_CASE_RE = re.compile(
    r"^(?P<indent>\s*)(?P<status>not ok|ok)\s+(?P<num>\d+)\s+(?P<name>[^#\r\n]+?)(?:\s*#\s*(?P<directive>.*))?$"
)
KTAP_PLAN_RE = re.compile(r"^(?P<indent>\s*)1\.\.(?P<count>\d+)\s*$")
KTAP_SUITE_HEADER_RE = re.compile(r"^\s*#\s*Subtest:\s*(?P<name>.+?)\s*$")
KTAP_TOTALS_RE = re.compile(
    r"#\s*Totals:\s*pass:(?P<pass>\d+)\s+fail:(?P<fail>\d+)\s+skip:(?P<skip>\d+)\s+total:(?P<total>\d+)"
)
KUNIT_PY_SUMMARY_RE = re.compile(
    r"Testing complete\.\s*Ran\s+(?P<total>\d+)\s+tests:"
    r"(?:\s*passed:\s*(?P<pass>\d+),?)?"
    r"(?:\s*failed:\s*(?P<fail>\d+),?)?"
    r"(?:\s*crashed:\s*(?P<crash>\d+),?)?"
    r"(?:\s*skipped:\s*(?P<skip>\d+),?)?"
    r"(?:\s*errors:\s*(?P<err>\d+),?)?"
)

PANIC_PATTERNS = [
    re.compile(r"Kernel panic\s*-", re.IGNORECASE),
    re.compile(r"\bBUG:\s+"),
    re.compile(r"Unable to handle kernel\s+", re.IGNORECASE),
    re.compile(r"general protection fault", re.IGNORECASE),
    re.compile(r"Oops:\s+\d+"),
    re.compile(r"KASAN:\s+"),
]

SANITIZER_PATTERNS = [
    re.compile(r"\bBUG:\s+KASAN:"),
    re.compile(r"\bKASAN:\s+(?!KernelAddressSanitizer)"),
    re.compile(r"\bUBSAN:\s+"),
    re.compile(r"\bBUG:\s+KFENCE:"),
    re.compile(r"\bKFENCE:\s+"),
]

AGENT_TEST_FILENAMES = ("agent_test.c", "agent_kunit_inline.c")


@dataclass
class KUnitParseResult:
    tests_run: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    tests_skipped: int = 0
    suites: List[str] = field(default_factory=list)
    passed_cases: List[str] = field(default_factory=list)
    failed_cases: List[str] = field(default_factory=list)
    skipped_cases: List[str] = field(default_factory=list)
    failure_diagnostics: List[str] = field(default_factory=list)
    kernel_panic: bool = False
    panic_lines: List[str] = field(default_factory=list)
    has_sanitizer_error: bool = False
    sanitizer_lines: List[str] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return (
            not self.kernel_panic
            and not self.has_sanitizer_error
            and self.tests_run > 0
            and self.tests_failed == 0
            and self.tests_passed > 0
        )


@dataclass
class CoverageResult:
    target_file: str
    lines_total: int = 0
    lines_covered: int = 0
    line_coverage_pct: float = 0.0
    covered_lines: List[int] = field(default_factory=list)
    uncovered_lines: List[int] = field(default_factory=list)
    branches_total: int = 0
    branches_covered: int = 0
    branch_coverage_pct: float = 0.0
    source_tool: str = "none"
    target_lines_total: int = 0
    target_lines_covered: int = 0
    target_line_coverage_pct: float = 0.0
    target_branches_total: int = 0
    target_branches_covered: int = 0
    target_branch_coverage_pct: float = 0.0
    target_uncovered_lines: List[int] = field(default_factory=list)
    function_coverage: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def parse_gcc_errors(build_output: str, max_errors: int = 15) -> List[str]:
    """Extract concise, deduplicated GCC/linker error diagnostics for human & Agent feedback."""
    errors: List[str] = []
    seen = set()
    lines = build_output.splitlines()

    for idx, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue

        m = GCC_DIAG_RE.match(line)
        if m:
            entry = f"{m.group('file')}:{m.group('line')}:{m.group('col')}: {m.group('kind')}: {m.group('msg')}"
            # Include the source snippet line right beneath GCC errors when available
            if idx + 1 < len(lines) and "|" in lines[idx + 1]:
                snippet = lines[idx + 1].strip()
                if snippet:
                    entry = f"{entry}  [{snippet}]"
            # When an error originates inside a header macro (e.g. include/kunit/test.h:773),
            # trace forward for the `agent_test.c:LINE:COL:` or `agent_kunit_inline.c:LINE:COL:` expansion site!
            if not any(fname in m.group("file") for fname in AGENT_TEST_FILENAMES):
                for look in range(idx + 1, min(len(lines), idx + 22)):
                    ltxt = lines[look].strip()
                    if any(f"{fname}:" in ltxt for fname in AGENT_TEST_FILENAMES) and "note:" in ltxt:
                        macro_ctx = ltxt
                        if look + 1 < len(lines) and "|" in lines[look + 1]:
                            msnip = lines[look + 1].strip()
                            if msnip:
                                macro_ctx = f"{macro_ctx} [{msnip}]"
                        entry = f"{entry}  --> at {macro_ctx}"
                        break
            if entry not in seen:
                seen.add(entry)
                errors.append(entry)
                if len(errors) >= max_errors:
                    break
            continue

        lm = LINKER_ERR_RE.search(line)
        if lm:
            entry = line
            if entry not in seen:
                seen.add(entry)
                errors.append(entry)
                if len(errors) >= max_errors:
                    break

    # Fallback: if build failed without matching standard patterns, grab last make error lines
    if not errors:
        for raw in lines:
            if "make[" in raw and ("Error" in raw or "***" in raw):
                entry = raw.strip()
                if entry not in seen:
                    seen.add(entry)
                    errors.append(entry)
                    if len(errors) >= max_errors:
                        break

    return errors


def _strip_prefix(line: str) -> str:
    return TIMESTAMP_PREFIX_RE.sub("", line.rstrip("\r\n"))


def parse_ktap_output(raw_log: str) -> KUnitParseResult:
    """Parse raw QEMU serial dmesg or kunit.py output containing KTAP v1 test results."""
    res = KUnitParseResult()
    lines = raw_log.splitlines()

    # Track panic/oops lines + KASAN/UBSAN sanitizer reports + RIP/Call Trace context
    panic_context_left = 0
    sanitizer_context_left = 0
    for raw in lines:
        cleaned = _strip_prefix(raw).strip()
        if not cleaned:
            continue

        matched_sanitizer = False
        for spat in SANITIZER_PATTERNS:
            if spat.search(cleaned):
                res.has_sanitizer_error = True
                matched_sanitizer = True
                sanitizer_context_left = 8
                if len(res.sanitizer_lines) < 20 and cleaned not in res.sanitizer_lines:
                    res.sanitizer_lines.append(cleaned)
                break
        if not matched_sanitizer and sanitizer_context_left > 0 and len(res.sanitizer_lines) < 20:
            if any(
                tok in cleaned
                for tok in (
                    "Read of size",
                    "Write of size",
                    "Call Trace:",
                    "+0x",
                    "Allocated by",
                    "Freed by",
                    "shift exponent",
                    "array-index-out-of-bounds",
                    "signed-integer-overflow",
                )
            ):
                if cleaned not in res.sanitizer_lines:
                    res.sanitizer_lines.append(cleaned)
            sanitizer_context_left -= 1

        matched_panic = False
        for pat in PANIC_PATTERNS:
            if pat.search(cleaned):
                res.kernel_panic = True
                matched_panic = True
                panic_context_left = 8
                if len(res.panic_lines) < 16 and cleaned not in res.panic_lines:
                    res.panic_lines.append(cleaned)
                break
        if matched_panic:
            continue
        if panic_context_left > 0 and len(res.panic_lines) < 16:
            if any(
                tok in cleaned
                for tok in ("RIP:", "Call Trace:", "+0x", "Code:", "CR2:")
            ):
                if cleaned not in res.panic_lines:
                    res.panic_lines.append(cleaned)
            panic_context_left -= 1

    # First pass: collect KTAP suite headers, leaf test cases, and full failure diagnostic blocks.
    # In Linux 6.12 KUnit, `# test: EXPECTATION FAILED at file.c:123` is followed by indented
    # non-# continuation lines like `Expected ret == 0, but` / `ret == -22`. Capture them all!
    current_suite: Optional[str] = None
    leaf_cases: List[Tuple[str, str, str]] = []  # (status, full_name, directive)
    all_case_lines: List[Tuple[int, str, str, str]] = []
    in_failure_block = False
    failure_block_lines = 0

    for raw in lines:
        cleaned = _strip_prefix(raw)
        stripped = cleaned.strip()

        sm = KTAP_SUITE_HEADER_RE.match(cleaned)
        if sm:
            in_failure_block = False
            name = sm.group("name").strip()
            current_suite = name
            if name not in res.suites:
                res.suites.append(name)
            continue

        cm = KTAP_CASE_RE.match(cleaned)
        if cm:
            in_failure_block = False
            indent_len = len(cm.group("indent"))
            status = cm.group("status")
            name = cm.group("name").strip()
            directive = (cm.group("directive") or "").strip()
            all_case_lines.append((indent_len, status, name, directive))
            continue

        if KTAP_PLAN_RE.match(cleaned) or KTAP_TOTALS_RE.search(cleaned):
            in_failure_block = False
            continue

        # Start of a KUnit expectation / assertion failure block
        if stripped.startswith("#") and any(
            kw in stripped
            for kw in (
                "EXPECTATION FAILED",
                "ASSERTION FAILED",
                "Expected ",
                "not ok",
                "kunit_try_catch",
            )
        ):
            if len(res.failure_diagnostics) < 60:
                res.failure_diagnostics.append(stripped)
            in_failure_block = True
            failure_block_lines = 0
            continue

        # Capture indented continuation lines (`Expected X == Y, but`, `X == 0`, etc.)
        if in_failure_block:
            if not stripped or (
                stripped.startswith("#")
                and ("pass:" in stripped or "Subtest:" in stripped or "module:" in stripped)
            ):
                in_failure_block = False
            elif failure_block_lines < 10 and len(res.failure_diagnostics) < 60:
                res.failure_diagnostics.append(stripped)
                failure_block_lines += 1
            else:
                in_failure_block = False

    # Determine leaf indent depth: in Linux KTAP, suites appear at indent 4 and leaf tests at indent 8
    # (or parametrized subtests at indent 12). Exclude suite summary lines that match known suite names.
    suite_set = set(res.suites)
    for indent_len, status, name, directive in all_case_lines:
        # Skip top-level suite summary lines when we saw subtest headers for them
        if name in suite_set and indent_len <= 4:
            continue
        # Skip parameterized parent summary if deeper lines exist; keep all non-suite cases
        leaf_cases.append((status, name, directive))

    for status, name, directive in leaf_cases:
        if "SKIP" in directive.upper():
            res.tests_skipped += 1
            res.skipped_cases.append(name)
        elif status == "ok":
            res.tests_passed += 1
            res.passed_cases.append(name)
        else:
            res.tests_failed += 1
            res.failed_cases.append(name)

    res.tests_run = res.tests_passed + res.tests_failed + res.tests_skipped

    # Cross-check against KTAP "# Totals:" or kunit.py summary if leaf parsing found 0 cases
    if res.tests_run == 0:
        for raw in reversed(lines):
            cleaned = _strip_prefix(raw)
            tm = KTAP_TOTALS_RE.search(cleaned)
            if tm:
                res.tests_passed = int(tm.group("pass"))
                res.tests_failed = int(tm.group("fail"))
                res.tests_skipped = int(tm.group("skip"))
                res.tests_run = int(tm.group("total"))
                break
            km = KUNIT_PY_SUMMARY_RE.search(cleaned)
            if km:
                res.tests_run = int(km.group("total") or 0)
                res.tests_passed = int(km.group("pass") or 0)
                res.tests_failed = int(km.group("fail") or 0) + int(km.group("crash") or 0)
                res.tests_skipped = int(km.group("skip") or 0)
                break

    return res


def parse_lcov_info(
    lcov_text: str,
    target_file: str,
    baseline_covered_lines: Optional[List[int]] = None,
    target_function_spans: Optional[Dict[str, Tuple[int, int]]] = None,
) -> CoverageResult:
    """Parse an lcov .info tracefile and extract line & branch coverage for target_file."""
    norm_target = target_file.replace("\\", "/").lstrip("./")
    line_hits: Dict[int, int] = {}
    branch_hits: Dict[Tuple[int, str, str], int] = {}

    in_target = False
    for raw in lcov_text.splitlines():
        line = raw.strip()
        if line.startswith("SF:"):
            sf = line[3:].strip().replace("\\", "/")
            in_target = sf.endswith("/" + norm_target) or sf == norm_target
        elif line == "end_of_record":
            in_target = False
        elif in_target and line.startswith("DA:"):
            parts = line[3:].split(",")
            if len(parts) >= 2:
                try:
                    ln = int(parts[0])
                    hits = int(parts[1])
                except ValueError:
                    continue
                line_hits[ln] = max(line_hits.get(ln, 0), hits)
        elif in_target and line.startswith("BRDA:"):
            parts = line[5:].split(",")
            if len(parts) >= 4:
                try:
                    ln = int(parts[0])
                except ValueError:
                    continue
                key = (ln, parts[1], parts[2])
                taken = 0 if parts[3] == "-" else int(parts[3])
                branch_hits[key] = max(branch_hits.get(key, 0), taken)

    return _build_coverage_result(
        target_file=norm_target,
        line_hits=line_hits,
        branch_hits=branch_hits,
        source_tool="lcov",
        baseline_covered_lines=baseline_covered_lines,
        target_function_spans=target_function_spans,
    )


def parse_gcov_file(
    gcov_text: str,
    target_file: str,
    baseline_covered_lines: Optional[List[int]] = None,
    target_function_spans: Optional[Dict[str, Tuple[int, int]]] = None,
) -> CoverageResult:
    """Pure-Python fallback parser for `gcov -b` `.c.gcov` files (immune to lcov version quirks)."""
    norm_target = target_file.replace("\\", "/").lstrip("./")
    line_hits: Dict[int, int] = {}
    branch_hits: Dict[Tuple[int, str, str], int] = {}
    last_line_no = 0
    branch_idx = 0

    for raw in gcov_text.splitlines():
        if raw.startswith("branch "):
            # Example: "branch  0 taken 5" or "branch  1 taken 0" or "branch  0 never executed"
            parts = raw.split()
            if len(parts) >= 4 and parts[2] == "taken":
                val_str = parts[3].rstrip("%")
                try:
                    taken = int(val_str)
                except ValueError:
                    taken = 0
                branch_hits[(last_line_no, "0", str(branch_idx))] = taken
                branch_idx += 1
            elif "never executed" in raw:
                branch_hits[(last_line_no, "0", str(branch_idx))] = 0
                branch_idx += 1
            continue

        # Standard gcov line format: "    hits: line_no:source"
        parts = raw.split(":", 2)
        if len(parts) < 3:
            continue
        count_str = parts[0].strip()
        line_str = parts[1].strip()
        try:
            ln = int(line_str)
        except ValueError:
            continue
        if ln <= 0:
            continue

        last_line_no = ln
        branch_idx = 0
        if count_str == "-":
            continue  # Non-executable line (comment, blank, declaration)
        if count_str.startswith("#") or count_str.startswith("="):
            line_hits[ln] = max(line_hits.get(ln, 0), 0)
        else:
            cleaned_count = count_str.rstrip("*")
            try:
                hits = int(cleaned_count)
            except ValueError:
                continue
            line_hits[ln] = max(line_hits.get(ln, 0), hits)

    return _build_coverage_result(
        target_file=norm_target,
        line_hits=line_hits,
        branch_hits=branch_hits,
        source_tool="gcov",
        baseline_covered_lines=baseline_covered_lines,
        target_function_spans=target_function_spans,
    )


def _build_coverage_result(
    target_file: str,
    line_hits: Dict[int, int],
    branch_hits: Dict[Tuple[int, str, str], int],
    source_tool: str,
    baseline_covered_lines: Optional[List[int]] = None,
    target_function_spans: Optional[Dict[str, Tuple[int, int]]] = None,
) -> CoverageResult:
    baseline_set = set(baseline_covered_lines or [])
    # Note: if baseline_covered_lines is provided, exclude boot-only lines from both
    # numerator and denominator so reported coverage reflects test-driven execution.
    if baseline_set:
        effective_lines = {ln: h for ln, h in line_hits.items() if ln not in baseline_set}
    else:
        effective_lines = line_hits

    covered = sorted(ln for ln, h in effective_lines.items() if h > 0)
    uncovered = sorted(ln for ln, h in effective_lines.items() if h == 0)
    total_lines = len(effective_lines)
    line_pct = round((len(covered) / total_lines) * 100.0, 2) if total_lines > 0 else 0.0

    branches_total = len(branch_hits)
    branches_covered = sum(1 for h in branch_hits.values() if h > 0)
    branch_pct = (
        round((branches_covered / branches_total) * 100.0, 2) if branches_total > 0 else 0.0
    )

    # Optional function-scoped coverage breakdown (crucial for large multi-bus drivers)
    target_lines_total = 0
    target_lines_covered = 0
    target_line_pct = 0.0
    target_branches_total = 0
    target_branches_covered = 0
    target_branch_pct = 0.0
    target_uncovered: List[int] = []
    func_cov: Dict[str, Dict[str, Any]] = {}

    if target_function_spans:
        scoped_line_set: set[int] = set()
        for fn_name, (lo, hi) in target_function_spans.items():
            fn_lines = {ln: h for ln, h in effective_lines.items() if lo <= ln <= hi}
            fn_br = {k: h for k, h in branch_hits.items() if lo <= k[0] <= hi}
            fn_ltot = len(fn_lines)
            fn_lcov = sum(1 for h in fn_lines.values() if h > 0)
            fn_btot = len(fn_br)
            fn_bcov = sum(1 for h in fn_br.values() if h > 0)
            scoped_line_set.update(fn_lines.keys())
            func_cov[fn_name] = {
                "start_line": lo,
                "end_line": hi,
                "lines_covered": fn_lcov,
                "lines_total": fn_ltot,
                "line_coverage_pct": round((fn_lcov / fn_ltot) * 100.0, 2) if fn_ltot > 0 else 0.0,
                "branches_covered": fn_bcov,
                "branches_total": fn_btot,
                "branch_coverage_pct": round((fn_bcov / fn_btot) * 100.0, 2) if fn_btot > 0 else 0.0,
            }

        target_lines_total = len(scoped_line_set)
        target_lines_covered = sum(1 for ln in scoped_line_set if effective_lines[ln] > 0)
        target_uncovered = sorted(ln for ln in scoped_line_set if effective_lines[ln] == 0)
        target_line_pct = (
            round((target_lines_covered / target_lines_total) * 100.0, 2)
            if target_lines_total > 0
            else 0.0
        )

        scoped_br = [
            h
            for (ln, _blk, _br), h in branch_hits.items()
            if any(lo <= ln <= hi for lo, hi in target_function_spans.values())
        ]
        target_branches_total = len(scoped_br)
        target_branches_covered = sum(1 for h in scoped_br if h > 0)
        target_branch_pct = (
            round((target_branches_covered / target_branches_total) * 100.0, 2)
            if target_branches_total > 0
            else 0.0
        )

    return CoverageResult(
        target_file=target_file,
        lines_total=total_lines,
        lines_covered=len(covered),
        line_coverage_pct=line_pct,
        covered_lines=covered,
        uncovered_lines=uncovered,
        branches_total=branches_total,
        branches_covered=branches_covered,
        branch_coverage_pct=branch_pct,
        source_tool=source_tool if total_lines > 0 else "none",
        target_lines_total=target_lines_total,
        target_lines_covered=target_lines_covered,
        target_line_coverage_pct=target_line_pct,
        target_branches_total=target_branches_total,
        target_branches_covered=target_branches_covered,
        target_branch_coverage_pct=target_branch_pct,
        target_uncovered_lines=target_uncovered,
        function_coverage=func_cov,
    )
