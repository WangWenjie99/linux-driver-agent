"""Pure-Python parsers for GCC build errors, Linux KUnit KTAP logs, and gcov/lcov output.

Keeping parsers pure Python (no kernel/QEMU dependency) lets us run unit tests locally on macOS
and also reuse the exact same concise feedback formatters inside the Phase 1 Agent tools (Step 2).
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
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
# Strip at most one separator space after ']' so KTAP indentation is preserved!
TIMESTAMP_PREFIX_RE = re.compile(r"^\s*\[\s*\d+(?:[:.]\d+)*\s*\] ?")

# KTAP test result line (possibly indented for subtests):
#   ok 1 test_rtc_valid
#   not ok 2 test_rtc_leap # reason
#   ok 3 test_skip # SKIP skipped for demo
KTAP_VERSION_RE = re.compile(r"^(?P<indent>\s*)KTAP\s+version\s+\d+\s*$")
KTAP_CASE_RE = re.compile(
    r"^(?P<indent>\s*)(?P<status>not ok|ok)\s+(?P<num>\d+)\s+(?P<name>[^#\r\n]+?)(?:\s*#\s*(?P<directive>.*))?$"
)
KTAP_PLAN_RE = re.compile(r"^(?P<indent>\s*)1\.\.(?P<count>\d+)(?:\s*#.*)?\s*$")
KTAP_SUITE_HEADER_RE = re.compile(r"^(?P<indent>\s*)#\s*Subtest:\s*(?P<name>.+?)\s*$")
KTAP_TOTALS_RE = re.compile(
    r"^(?P<indent>\s*)#\s*Totals:\s*pass:(?P<pass>\d+)\s+fail:(?P<fail>\d+)\s+skip:(?P<skip>\d+)\s+total:(?P<total>\d+)\s*$"
)
KTAP_SUITE_SUMMARY_RE = re.compile(
    r"^(?P<indent>\s*)#\s*(?P<name>[^:#\r\n]+?):\s*pass:(?P<pass>\d+)\s+fail:(?P<fail>\d+)\s+skip:(?P<skip>\d+)\s+total:(?P<total>\d+)\s*$"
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
    re.compile(r"\bKASAN:\s+(?!KernelAddressSanitizer)"),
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
    # Hierarchical KTAP plan & completion evidence (S2A)
    suites_planned: Optional[int] = None
    suites_completed: int = 0
    tests_planned: Optional[int] = None
    ktap_detected: bool = False
    completed: bool = False
    has_completion_evidence: bool = False
    incomplete_suites: List[str] = field(default_factory=list)
    plan_mismatches: List[str] = field(default_factory=list)
    duplicate_summary_count: int = 0

    @property
    def all_passed(self) -> bool:
        return (
            not self.kernel_panic
            and not self.has_sanitizer_error
            and self.completed
            and not self.plan_mismatches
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


@dataclass
class _KTAPCaseItem:
    status: str
    num: int
    name: str
    directive: str
    is_scope_summary: bool = False


@dataclass
class _KTAPScope:
    name: str
    level: int
    indent: int
    planned: Optional[int] = None
    direct_results: List[_KTAPCaseItem] = field(default_factory=list)
    children: List["_KTAPScope"] = field(default_factory=list)
    totals_seen: List[Tuple[int, int, int, int]] = field(default_factory=list)
    suite_summaries_seen: List[Tuple[int, int, int, int]] = field(default_factory=list)
    closed_by_summary: bool = False
    summary_status: Optional[str] = None
    plan_conflicts: List[str] = field(default_factory=list)


def _indent_width(indent_str: str) -> int:
    return len(indent_str.expandtabs(4))


def _scope_leaf_counts(scope: _KTAPScope) -> Tuple[int, int, int, int]:
    """Return (passed, failed, skipped, total) leaf counts across scope and its descendants."""
    passed = failed = skipped = 0
    for item in scope.direct_results:
        if item.is_scope_summary:
            continue
        if "SKIP" in item.directive.upper():
            skipped += 1
        elif item.status == "ok":
            passed += 1
        else:
            failed += 1
    for child in scope.children:
        cp, cf, cs, _ = _scope_leaf_counts(child)
        passed += cp
        failed += cf
        skipped += cs
    return passed, failed, skipped, passed + failed + skipped


def _scope_observed_slots(scope: _KTAPScope) -> int:
    """Direct slots occupied in this scope: child subtests + direct non-summary leaf cases."""
    direct_leaves = sum(1 for item in scope.direct_results if not item.is_scope_summary)
    return len(scope.children) + direct_leaves


def _scope_direct_counts(scope: _KTAPScope) -> Tuple[int, int, int, int]:
    """Return (passed, failed, skipped, total) for direct child slots of this scope."""
    passed = failed = skipped = 0
    for item in scope.direct_results:
        if "SKIP" in item.directive.upper():
            skipped += 1
        elif item.status == "ok":
            passed += 1
        else:
            failed += 1
    for child in scope.children:
        if child.closed_by_summary:
            continue
        cp, cf, cs, _ = _scope_leaf_counts(child)
        if cf > 0:
            failed += 1
        elif cp > 0:
            passed += 1
        elif cs > 0 or child.planned == 0:
            skipped += 1
        else:
            failed += 1
    return passed, failed, skipped, passed + failed + skipped


def _validate_scope_slot_numbers(
    scope: _KTAPScope,
    plan_mismatches: List[str],
) -> bool:
    """Verify explicit KTAP result slot numbers within a single scope (no duplicates/gaps/OOR)."""
    label = (
        "top-level suites"
        if (scope.level == 0 and scope.children)
        else f"scope '{scope.name}'"
    )
    ok = True
    explicit_nums = [item.num for item in scope.direct_results]
    if not explicit_nums:
        return True

    # Detect out-of-range numbers (< 1 or > planned)
    oor: List[int] = []
    for num in explicit_nums:
        if num < 1 or (scope.planned is not None and num > scope.planned):
            oor.append(num)
    if oor:
        plan_desc = f"1..{scope.planned}" if scope.planned is not None else ">=1"
        plan_mismatches.append(
            f"{label} emitted out-of-range result slot number(s) {sorted(set(oor))} for plan {plan_desc}"
        )
        ok = False

    # Detect duplicate slot numbers within this scope
    seen: set[int] = set()
    dups: List[int] = []
    for num in explicit_nums:
        if num in seen and num not in dups:
            dups.append(num)
        seen.add(num)
    if dups:
        plan_mismatches.append(
            f"{label} emitted duplicate result slot number(s): {sorted(dups)}"
        )
        ok = False

    # When a 1..N plan exists and all children were explicitly closed, explicit numbers must cover 1..N
    if scope.planned is not None and scope.planned > 0:
        unclosed_children = sum(1 for c in scope.children if not c.closed_by_summary)
        if unclosed_children == 0:
            missing = sorted(set(range(1, scope.planned + 1)) - seen)
            if missing:
                plan_mismatches.append(
                    f"{label} missing planned slot number(s) for 1..{scope.planned}: {missing}"
                )
                ok = False

    return ok


def _kunit_py_summary_arithmetic_valid(
    total: int,
    passed: int,
    failed: int,
    crashed: int,
    skipped: int,
    errs: int,
) -> bool:
    """Check internal count arithmetic for kunit.py `Testing complete.` summaries.

    Upstream Linux `kunit.py` prints `Ran <total> tests: passed: P, skipped: S` where
    `total` may either include `skipped` or count only executed non-skipped cases.
    """
    non_skip_sum = passed + failed + crashed + errs
    full_sum = non_skip_sum + skipped
    if total == full_sum:
        return True
    if skipped > 0 and total == non_skip_sum:
        return True
    return False


def _scope_expected_leaves(scope: _KTAPScope) -> Optional[int]:
    """Estimate planned leaf test count hierarchically without double-counting suite/param levels."""
    if scope.level == 0:
        if scope.children:
            total = 0
            known_any = False
            for child in scope.children:
                child_exp = _scope_expected_leaves(child)
                if child_exp is not None:
                    total += child_exp
                    known_any = True
            direct_leaves = sum(1 for item in scope.direct_results if not item.is_scope_summary)
            if direct_leaves:
                total += direct_leaves
                known_any = True
            return total if known_any else None
        return scope.planned

    if not scope.children:
        return scope.planned

    child_sum = 0
    for child in scope.children:
        c_exp = _scope_expected_leaves(child)
        if c_exp is None:
            return None
        child_sum += c_exp
    if scope.planned is None:
        direct_leaves = sum(1 for item in scope.direct_results if not item.is_scope_summary)
        return child_sum + direct_leaves
    remaining_direct = max(0, scope.planned - len(scope.children))
    return child_sum + remaining_direct


def _evaluate_scope_completion(
    scope: _KTAPScope,
    incomplete_suites: List[str],
    plan_mismatches: List[str],
) -> bool:
    """Recursively verify hierarchical plan completion and summary consistency for a scope."""
    all_children_complete = True
    for child in scope.children:
        if not _evaluate_scope_completion(child, incomplete_suites, plan_mismatches):
            all_children_complete = False

    scope_ok = all_children_complete
    if scope.plan_conflicts:
        plan_mismatches.extend(scope.plan_conflicts)
        scope_ok = False

    observed_slots = _scope_observed_slots(scope)
    if scope.planned is not None:
        if observed_slots != scope.planned:
            label = "top-level suites" if (scope.level == 0 and scope.children) else f"scope '{scope.name}'"
            plan_mismatches.append(
                f"{label} planned {scope.planned} item(s), observed {observed_slots}"
            )
            scope_ok = False
    elif scope.level > 0:
        # Subtest without explicit 1..N plan needs summary/close evidence to count as complete
        if not (scope.closed_by_summary or scope.totals_seen or scope.suite_summaries_seen):
            plan_mismatches.append(
                f"scope '{scope.name}' has no plan and no completion summary"
            )
            scope_ok = False

    if not _validate_scope_slot_numbers(scope, plan_mismatches):
        scope_ok = False

    leaf_counts = _scope_leaf_counts(scope)
    lp, lf, ls, lt = leaf_counts
    direct_counts = _scope_direct_counts(scope)
    dp, df, ds, dt = direct_counts

    # Validate # Totals: internal arithmetic and leaf-count consistency within this scope
    for tp, tf, ts, tt in scope.totals_seen:
        if tp + tf + ts != tt:
            plan_mismatches.append(
                f"scope '{scope.name}' # Totals arithmetic mismatch: "
                f"pass:{tp} + fail:{tf} + skip:{ts} != total:{tt}"
            )
            scope_ok = False
    if len(scope.totals_seen) > 1:
        plan_mismatches.append(
            f"scope '{scope.name}' emitted conflicting # Totals summaries: {scope.totals_seen}"
        )
        scope_ok = False
    elif len(scope.totals_seen) == 1:
        tp, tf, ts, tt = scope.totals_seen[0]
        if (lt > 0 or scope.planned == 0) and (tp, tf, ts, tt) != leaf_counts:
            plan_mismatches.append(
                f"scope '{scope.name}' # Totals ({tp}/{tf}/{ts}/{tt}) disagrees with "
                f"parsed leaf results ({lp}/{lf}/{ls}/{lt})"
            )
            scope_ok = False

    # Validate # <suite_name>: pass:... internal arithmetic and direct/leaf consistency
    for sp, sf, ss, st in scope.suite_summaries_seen:
        if sp + sf + ss != st:
            plan_mismatches.append(
                f"scope '{scope.name}' suite summary arithmetic mismatch: "
                f"pass:{sp} + fail:{sf} + skip:{ss} != total:{st}"
            )
            scope_ok = False
    if len(scope.suite_summaries_seen) > 1:
        plan_mismatches.append(
            f"scope '{scope.name}' emitted conflicting suite summaries: {scope.suite_summaries_seen}"
        )
        scope_ok = False
    elif len(scope.suite_summaries_seen) == 1:
        sp, sf, ss, st = scope.suite_summaries_seen[0]
        if lt > 0 or dt > 0 or scope.planned == 0:
            allowed_counts = (direct_counts, leaf_counts) if scope.children else (leaf_counts,)
            if (sp, sf, ss, st) not in allowed_counts:
                plan_mismatches.append(
                    f"scope '{scope.name}' suite summary (pass:{sp} fail:{sf} skip:{ss} total:{st}) "
                    f"disagrees with direct slots ({dp}/{df}/{ds}/{dt}) and leaf counts ({lp}/{lf}/{ls}/{lt})"
                )
                scope_ok = False

    # Suite closing status must not contradict leaf results
    if scope.summary_status == "not ok":
        if lf == 0:
            plan_mismatches.append(
                f"scope '{scope.name}' reported 'not ok' at suite level with 0 failed leaf cases"
            )
            scope_ok = False
    elif scope.summary_status == "ok":
        if lf > 0:
            plan_mismatches.append(
                f"scope '{scope.name}' reported 'ok' at suite level despite {lf} failed leaf case(s)"
            )
            scope_ok = False

    if not scope_ok and scope.level > 0 and scope.name not in incomplete_suites:
        incomplete_suites.append(scope.name)
    return scope_ok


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

    # Hierarchical KTAP pass: track nested suite/parameterized scopes while preserving indentation
    # and capturing multi-line failure diagnostic blocks.
    root = _KTAPScope(name="<root>", level=0, indent=-1)
    stack: List[_KTAPScope] = [root]
    ordered_leaves: List[_KTAPCaseItem] = []
    all_totals_seen: List[Tuple[int, int, int, int]] = []
    kunit_py_summaries: List[Tuple[int, int, int, int, int, int]] = []
    in_failure_block = False
    failure_block_lines = 0

    for raw in lines:
        cleaned = _strip_prefix(raw)
        stripped = cleaned.strip()

        vm = KTAP_VERSION_RE.match(cleaned)
        if vm:
            in_failure_block = False
            res.ktap_detected = True
            v_indent = _indent_width(vm.group("indent"))
            if v_indent == 0:
                while len(stack) > 1:
                    stack.pop()
            continue

        sm = KTAP_SUITE_HEADER_RE.match(cleaned)
        if sm:
            in_failure_block = False
            res.ktap_detected = True
            s_indent = _indent_width(sm.group("indent"))
            name = sm.group("name").strip()
            while len(stack) > 1 and stack[-1].indent >= s_indent:
                stack.pop()
            parent = stack[-1]
            child = _KTAPScope(name=name, level=parent.level + 1, indent=s_indent)
            parent.children.append(child)
            stack.append(child)
            if name not in res.suites:
                res.suites.append(name)
            continue

        pm = KTAP_PLAN_RE.match(cleaned)
        if pm:
            in_failure_block = False
            res.ktap_detected = True
            p_indent = _indent_width(pm.group("indent"))
            count = int(pm.group("count"))
            while len(stack) > 1 and stack[-1].indent > p_indent:
                stack.pop()
            target_scope = stack[-1]
            if target_scope.planned is not None and target_scope.planned != count:
                target_scope.plan_conflicts.append(
                    f"scope '{target_scope.name}' declared conflicting plans 1..{target_scope.planned} and 1..{count}"
                )
            else:
                target_scope.planned = count
            continue

        tm = KTAP_TOTALS_RE.match(cleaned)
        if tm:
            in_failure_block = False
            res.ktap_detected = True
            t_indent = _indent_width(tm.group("indent"))
            tup = (
                int(tm.group("pass")),
                int(tm.group("fail")),
                int(tm.group("skip")),
                int(tm.group("total")),
            )
            # Upstream Linux 6.12 `kunit_print_suite_stats()` emits `# Totals:` at indent 0
            # right BEFORE `ok <N> <suite>` closes the active top-level suite. Attribute an
            # unindented `# Totals:` to that open top-level suite (`stack[1]`) rather than
            # `<root>`, while keeping post-suite / flat / summary-only `# Totals:` on `<root>`.
            if t_indent == 0 and len(stack) > 1:
                cur = stack[1]
            else:
                cur = next((s for s in reversed(stack) if s.indent <= t_indent), root)
            if tup in cur.totals_seen:
                res.duplicate_summary_count += 1
            else:
                cur.totals_seen.append(tup)
            if tup not in all_totals_seen:
                all_totals_seen.append(tup)
            continue

        ssm = KTAP_SUITE_SUMMARY_RE.match(cleaned)
        if ssm and ssm.group("name").strip() != "Totals":
            in_failure_block = False
            res.ktap_detected = True
            ss_indent = _indent_width(ssm.group("indent"))
            ss_name = ssm.group("name").strip()
            tup = (
                int(ssm.group("pass")),
                int(ssm.group("fail")),
                int(ssm.group("skip")),
                int(ssm.group("total")),
            )
            # Attach to matching open scope, recently closed sibling child, or deepest scope at <= indent
            target = next(
                (s for s in reversed(stack) if s.name == ss_name),
                next(
                    (c for c in reversed(stack[-1].children) if c.name == ss_name),
                    next((s for s in reversed(stack) if s.indent <= ss_indent), root),
                ),
            )
            if tup in target.suite_summaries_seen:
                res.duplicate_summary_count += 1
            else:
                target.suite_summaries_seen.append(tup)
            continue

        km = KUNIT_PY_SUMMARY_RE.search(cleaned)
        if km:
            in_failure_block = False
            res.ktap_detected = True
            ktup = (
                int(km.group("total") or 0),
                int(km.group("pass") or 0),
                int(km.group("fail") or 0),
                int(km.group("crash") or 0),
                int(km.group("skip") or 0),
                int(km.group("err") or 0),
            )
            if ktup in kunit_py_summaries:
                res.duplicate_summary_count += 1
            else:
                kunit_py_summaries.append(ktup)
            continue

        cm = KTAP_CASE_RE.match(cleaned)
        if cm:
            in_failure_block = False
            res.ktap_detected = True
            c_indent = _indent_width(cm.group("indent"))
            status = cm.group("status")
            num = int(cm.group("num"))
            name = cm.group("name").strip()
            directive = (cm.group("directive") or "").strip()

            # Check if this result line closes an active child scope (suite or parameterized test)
            matched_idx: Optional[int] = None
            for idx in range(len(stack) - 1, 0, -1):
                if stack[idx].name == name and c_indent <= stack[idx].indent:
                    matched_idx = idx
                    break

            if matched_idx is not None:
                closed_scope = stack[matched_idx]
                closed_scope.closed_by_summary = True
                closed_scope.summary_status = status
                del stack[matched_idx:]
                stack[-1].direct_results.append(
                    _KTAPCaseItem(
                        status=status,
                        num=num,
                        name=name,
                        directive=directive,
                        is_scope_summary=True,
                    )
                )
            else:
                while len(stack) > 1 and stack[-1].indent > c_indent:
                    stack.pop()
                item = _KTAPCaseItem(
                    status=status,
                    num=num,
                    name=name,
                    directive=directive,
                    is_scope_summary=False,
                )
                stack[-1].direct_results.append(item)
                ordered_leaves.append(item)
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

    # Tally leaf cases
    for item in ordered_leaves:
        if "SKIP" in item.directive.upper():
            res.tests_skipped += 1
            res.skipped_cases.append(item.name)
        elif item.status == "ok":
            res.tests_passed += 1
            res.passed_cases.append(item.name)
        else:
            res.tests_failed += 1
            res.failed_cases.append(item.name)

    res.tests_run = res.tests_passed + res.tests_failed + res.tests_skipped

    # Hierarchical plan & completion verification
    if root.children:
        res.suites_planned = root.planned
        res.tests_planned = _scope_expected_leaves(root)
    elif root.planned is not None:
        res.tests_planned = root.planned

    has_structured_tree = bool(ordered_leaves or root.children or root.planned is not None)
    has_any_plan_or_summary = (
        root.planned is not None
        or bool(root.totals_seen)
        or bool(root.suite_summaries_seen)
        or bool(all_totals_seen)
        or bool(kunit_py_summaries)
        or any(
            c.planned is not None or c.closed_by_summary or c.totals_seen or c.suite_summaries_seen
            for c in root.children
        )
    )

    if has_structured_tree:
        root_ok = _evaluate_scope_completion(root, res.incomplete_suites, res.plan_mismatches)
        res.suites_completed = sum(
            1 for c in root.children if c.name not in res.incomplete_suites
        )
        res.has_completion_evidence = has_any_plan_or_summary
        res.completed = bool(root_ok and has_any_plan_or_summary)
    elif root.totals_seen or root.suite_summaries_seen:
        # Validate root-level summary arithmetic & duplicate conflicts even when
        # no leaf cases, subtests, or 1..N plans were emitted.
        for tp, tf, ts, tt in root.totals_seen:
            if tp + tf + ts != tt:
                res.plan_mismatches.append(
                    f"scope '<root>' # Totals arithmetic mismatch: "
                    f"pass:{tp} + fail:{tf} + skip:{ts} != total:{tt}"
                )
        if len(root.totals_seen) > 1:
            res.plan_mismatches.append(
                f"scope '<root>' emitted conflicting # Totals summaries: {root.totals_seen}"
            )
        for sp, sf, ss, st in root.suite_summaries_seen:
            if sp + sf + ss != st:
                res.plan_mismatches.append(
                    f"scope '<root>' suite summary arithmetic mismatch: "
                    f"pass:{sp} + fail:{sf} + skip:{ss} != total:{st}"
                )
        if len(root.suite_summaries_seen) > 1:
            res.plan_mismatches.append(
                f"scope '<root>' emitted conflicting suite summaries: {root.suite_summaries_seen}"
            )

    # Check legacy kunit.py summary consistency (both arithmetic and cross-check against leaves)
    for total, k_pass, k_fail, k_crash, k_skip, k_err in kunit_py_summaries:
        if not _kunit_py_summary_arithmetic_valid(
            total, k_pass, k_fail, k_crash, k_skip, k_err
        ):
            res.plan_mismatches.append(
                f"kunit.py Testing complete arithmetic mismatch: "
                f"total={total}, pass={k_pass}, fail={k_fail}, crash={k_crash}, "
                f"skip={k_skip}, err={k_err}"
            )
            res.completed = False

    if len(kunit_py_summaries) > 1:
        res.plan_mismatches.append(
            f"conflicting kunit.py Testing complete summaries: {kunit_py_summaries}"
        )
        res.completed = False
    elif len(kunit_py_summaries) == 1 and has_structured_tree:
        total, k_pass, k_fail, k_crash, k_skip, k_err = kunit_py_summaries[0]
        k_bad = k_fail + k_crash + k_err
        allowed_totals = (
            (res.tests_run, res.tests_passed + res.tests_failed)
            if res.tests_skipped > 0
            else (res.tests_run,)
        )
        if (
            (k_pass, k_bad, k_skip) != (res.tests_passed, res.tests_failed, res.tests_skipped)
            or total not in allowed_totals
        ):
            res.plan_mismatches.append(
                f"kunit.py Testing complete summary (total={total}, pass={k_pass}, "
                f"fail={k_bad}, skip={k_skip}) disagrees with parsed leaf results "
                f"(run={res.tests_run}, pass={res.tests_passed}, fail={res.tests_failed}, "
                f"skip={res.tests_skipped})"
            )
            res.completed = False

    # Summary-only fallback: only when no leaf cases, subtest scopes, or 1..N plans exist.
    # Cross-check all root-level summaries (# Totals, # <suite>, Testing complete.) before
    # trusting any count; conflicting or arithmetically invalid summaries stay incomplete
    # with tests_failed=0 so they neither pass nor fabricate a mutation kill.
    if not has_structured_tree and (
        root.totals_seen or root.suite_summaries_seen or kunit_py_summaries
    ):
        res.has_completion_evidence = True

        if len(root.totals_seen) == 1 and len(root.suite_summaries_seen) == 1:
            if root.totals_seen[0] != root.suite_summaries_seen[0]:
                tp, tf, ts, tt = root.totals_seen[0]
                sp, sf, ss, st = root.suite_summaries_seen[0]
                res.plan_mismatches.append(
                    f"conflicting summaries at '<root>': # Totals "
                    f"(pass:{tp} fail:{tf} skip:{ts} total:{tt}) disagrees with "
                    f"suite summary (pass:{sp} fail:{sf} skip:{ss} total:{st})"
                )

        if len(kunit_py_summaries) == 1:
            k_total, k_pass, k_fail, k_crash, k_skip, k_err = kunit_py_summaries[0]
            k_bad = k_fail + k_crash + k_err
            for label, summaries in (
                ("# Totals", root.totals_seen),
                ("suite summary", root.suite_summaries_seen),
            ):
                if len(summaries) == 1:
                    sp, sf, ss, st = summaries[0]
                    allowed_k_totals = (st, sp + sf) if ss > 0 else (st,)
                    if (
                        (k_pass, k_bad, k_skip) != (sp, sf, ss)
                        or k_total not in allowed_k_totals
                    ):
                        res.plan_mismatches.append(
                            f"conflicting summaries at '<root>': {label} "
                            f"(pass:{sp} fail:{sf} skip:{ss} total:{st}) disagrees with "
                            f"kunit.py Testing complete (total={k_total}, pass={k_pass}, "
                            f"fail={k_bad}, skip={k_skip})"
                        )

        if res.plan_mismatches:
            res.completed = False
        elif len(kunit_py_summaries) == 1:
            k_total, k_pass, k_fail, k_crash, k_skip, k_err = kunit_py_summaries[0]
            res.tests_run = k_total
            res.tests_passed = k_pass
            res.tests_failed = k_fail + k_crash + k_err
            res.tests_skipped = k_skip
            res.completed = True
        elif len(root.totals_seen) == 1:
            tp, tf, ts, tt = root.totals_seen[0]
            res.tests_passed = tp
            res.tests_failed = tf
            res.tests_skipped = ts
            res.tests_run = tt
            res.completed = True
        elif len(root.suite_summaries_seen) == 1:
            sp, sf, ss, st = root.suite_summaries_seen[0]
            res.tests_passed = sp
            res.tests_failed = sf
            res.tests_skipped = ss
            res.tests_run = st
            res.completed = True

    return res


def _normalize_rel_posix(path_str: str) -> str:
    """Normalize a POSIX-like relative path without losing leading absolute slash."""
    cleaned = path_str.strip().replace("\\", "/")
    if not cleaned:
        return ""
    norm = posixpath.normpath(cleaned)
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def extract_gcov_source_path(gcov_text: str) -> Optional[str]:
    """Extract the `0:Source:<path>` metadata value from a `.gcov` file, if present."""
    for raw in gcov_text.splitlines():
        parts = raw.split(":", 2)
        if len(parts) < 3:
            continue
        line_str = parts[1].strip()
        try:
            ln = int(line_str)
        except ValueError:
            continue
        if ln > 0:
            break
        if ln == 0:
            meta = parts[2]
            if meta.startswith("Source:"):
                src = meta[len("Source:") :].strip()
                return src or None
    return None


def gcov_source_matches_target(
    source_path: Optional[str],
    target_file: str,
    *,
    kernel_dir: Optional[Path] = None,
    build_dir: Optional[Path] = None,
) -> bool:
    """Return True only when a `.gcov` `Source:` header reliably identifies `target_file`."""
    if not source_path or not source_path.strip():
        return False

    norm_target = _normalize_rel_posix(target_file).lstrip("/")
    if not norm_target:
        return False
    raw_src = source_path.strip().replace("\\", "/")
    norm_src = _normalize_rel_posix(raw_src)

    target_resolved: Optional[Path] = None
    if kernel_dir is not None:
        try:
            target_resolved = (Path(kernel_dir) / norm_target).resolve()
        except OSError:
            target_resolved = None

    # 1. Absolute Source path: verify canonical identity when filesystem path exists
    if raw_src.startswith("/") or Path(raw_src).is_absolute():
        src_p = Path(raw_src)
        if target_resolved is not None:
            try:
                src_resolved = src_p.resolve()
                if src_resolved == target_resolved:
                    return True
                if src_p.exists():
                    return False
            except OSError:
                pass
        return norm_src == "/" + norm_target or norm_src.endswith("/" + norm_target)

    # 2. Relative Source path: resolve against Kbuild build_dir (and its `source` symlink)
    #    and against kernel_dir when available.
    if target_resolved is not None:
        resolved_existing_mismatch = False
        for base in (build_dir, kernel_dir):
            if base is None:
                continue
            cand = Path(base) / raw_src
            try:
                cand_resolved = cand.resolve()
            except OSError:
                continue
            if cand_resolved == target_resolved:
                return True
            if cand.exists():
                resolved_existing_mismatch = True
        if resolved_existing_mismatch:
            return False

    # 3. Lexical fallback for standalone parsing or synthetic relative Kbuild paths
    #    (e.g. `../drivers/rtc/lib.c`, `../linux-6.12/drivers/rtc/lib.c`, `drivers/rtc/lib.c`).
    stripped = norm_src
    had_parent_prefix = False
    while stripped.startswith("../"):
        stripped = stripped[3:]
        had_parent_prefix = True
    if stripped == norm_target:
        return True
    if had_parent_prefix and stripped.endswith("/" + norm_target):
        return True
    return False


def parse_lcov_info(
    lcov_text: str,
    target_file: str,
    baseline_covered_lines: Optional[List[int]] = None,
    target_function_spans: Optional[Dict[str, Tuple[int, int]]] = None,
) -> CoverageResult:
    """Parse an lcov .info tracefile and extract line & branch coverage for target_file."""
    norm_target = _normalize_rel_posix(target_file).lstrip("/")
    line_hits: Dict[int, int] = {}
    branch_hits: Dict[Tuple[int, str, str], int] = {}

    in_target = False
    for raw in lcov_text.splitlines():
        line = raw.strip()
        if line.startswith("SF:"):
            sf = _normalize_rel_posix(line[3:])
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
    *,
    kernel_dir: Optional[Path] = None,
    build_dir: Optional[Path] = None,
    require_source: bool = False,
) -> CoverageResult:
    """Pure-Python fallback parser for `gcov -b` `.c.gcov` files (immune to lcov version quirks)."""
    norm_target = _normalize_rel_posix(target_file).lstrip("/")
    source_path = extract_gcov_source_path(gcov_text)
    if source_path is None:
        if require_source:
            return CoverageResult(target_file=norm_target)
    elif not gcov_source_matches_target(
        source_path, norm_target, kernel_dir=kernel_dir, build_dir=build_dir
    ):
        return CoverageResult(target_file=norm_target)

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
