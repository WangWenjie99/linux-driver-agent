"""Phase 1 Step 3 — Driver Mutation Testing Evaluator (Bug-Catching Verification).

Why Mutation Testing?
High line coverage alone does not prove that generated KUnit tests actually catch bugs
(a test that runs code without strong assertions can get 90% coverage while missing bugs).
Mutation testing injects realistic single-line bugs ("mutants") into the Linux driver C source:
  - ERRNO_TO_ZERO:        `return -EINVAL;` -> `return 0;`
  - EQUALITY_FLIP:        `==` <-> `!=`
  - RELATIONAL_BOUNDARY:  `<` <-> `<=`, `>` <-> `>=`
  - LOGICAL_FLIP:         `&&` <-> `||`
  - BOOL_RETURN_FLIP:     `return true;` <-> `return false;`
  - BITWISE_ARITH_FLIP:   `<<` <-> `>>`, `+ 1` <-> `- 1`

A passing test suite is then executed against each mutant in QEMU:
  - KILLED:       Mutant compiles, and the test suite FAILS or triggers panic/timeout (bug caught!).
  - SURVIVED:     Mutant compiles, and the test suite STILL PASSES (bug missed!).
  - UNCOMPILABLE: Mutant failed to compile (excluded from valid mutant denominator).

Mutation Score = killed / (killed + survived) * 100%.

Safety guarantee:
Every mutation is wrapped in `try ... finally` that restores the exact original driver C bytes
with a refreshed mtime so Kbuild always recompiles the clean original driver afterward.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from src.benchmark.evaluate_kunit import EvalResult, evaluate_candidate
from src.benchmark.tasks import DEFAULT_TASKS_PATH, KUnitTask, load_tasks


SKIP_LINE_RE = re.compile(
    r"^\s*("
    r"#|"
    r"//|"
    r"/\*|"
    r"\*(?:\s|/|$)|"
    r"EXPORT_SYMBOL|"
    r"MODULE_|"
    r"pr_|dev_|printk|WARN|BUG_ON|DRM_|kunit_|"
    r"for\s*\(|while\s*\(|switch\s*\(|case\s+|default:|goto\s+|"
    r"static\s+const\s+|struct\s+\w+\s*=|enum\s+"
    r")"
)

FUNC_DEF_RE = re.compile(
    r"^[a-zA-Z_][\w\s\*]*?\b([a-zA-Z_]\w*)\s*\([^;]*$"
)
ERRNO_RET_RE = re.compile(r"\breturn\s+-E[A-Z0-9_]+\s*;")
BOOL_TRUE_RE = re.compile(r"\breturn\s+true\s*;")
BOOL_FALSE_RE = re.compile(r"\breturn\s+false\s*;")
EQ_OP_RE = re.compile(r"(?<![=!<>])==(?!=)")
NE_OP_RE = re.compile(r"!=")
LE_OP_RE = re.compile(r"(?<!<)<=(?!=)")
GE_OP_RE = re.compile(r"(?<!>)>=(?!=)")
LT_OP_RE = re.compile(r"(?<![<=-]) < (?![<=])")
GT_OP_RE = re.compile(r"(?<![>=-]) > (?![>=])")
AND_OP_RE = re.compile(r" && ")
OR_OP_RE = re.compile(r" \|\| ")
SHL_OP_RE = re.compile(r" << ")
SHR_OP_RE = re.compile(r" >> ")
PLUS1_RE = re.compile(r" \+ 1\b")
MINUS1_RE = re.compile(r" - 1\b")
OR_ASSIGN_RE = re.compile(r" \|= ")
AND_ASSIGN_RE = re.compile(r" &= ")
IF_BITMASK_RE = re.compile(r"^(\s*if\s*)\(([^()]*&[^()]*)\)(\s*\{?\s*)$")
RET_FIELD_RE = re.compile(r"\breturn\s+([a-zA-Z_]\w*(?:->|\.)[a-zA-Z_]\w*)\s*;")
# 4 new Linux-driver-specific operators (v1.2)
ERR_PTR_RET_RE = re.compile(r"\breturn\s+ERR_PTR\s*\([^;]+\)\s*;")
IF_IS_ERR_RE = re.compile(r"^(\s*if\s*)\((IS_ERR(?:_OR_NULL)?\s*\([^()]+\))\)(\s*\{?\s*)$")
BIT_LITERAL_RE = re.compile(r"\bBIT\s*\(\s*(\d+)\s*\)")
BOUNDARY_CONST_RE = re.compile(r"(<=|>=| < | > )(\d+)\b")

OPERATOR_HINTS: Dict[str, str] = {
    "RELATIONAL_BOUNDARY": (
        "An off-by-one boundary mutation (`<` <-> `<=` or `>` <-> `>=`) survived! "
        "Add exact boundary test inputs right at the threshold (limit - 1, limit, limit + 1) and assert exact outputs."
    ),
    "BOUNDARY_CONST_SHIFT": (
        "A numeric threshold constant mutation survived! "
        "Test inputs immediately below, at, and above the constant boundary and assert exact return/errno values."
    ),
    "ERRNO_TO_ZERO": (
        "A suppressed negative errno (`return -E...` -> `return 0`) survived! "
        "Add a test triggering this error path and assert the exact negative errno with `KUNIT_EXPECT_EQ`."
    ),
    "ERR_PTR_CORRUPT": (
        "Corrupting `ERR_PTR(-E...)` to `NULL` survived! "
        "Assert `KUNIT_EXPECT_TRUE(test, IS_ERR(ptr))` and `KUNIT_EXPECT_EQ(test, PTR_ERR(ptr), -E...)`."
    ),
    "IS_ERR_NEGATE": (
        "Inverting an `IS_ERR()` guard survived! "
        "Test both valid and error-returning dependency paths and verify cleanup / propagated error codes."
    ),
    "EQUALITY_FLIP": (
        "Inverting `==` <-> `!=` survived! "
        "Add distinct test cases exercising both the matching and non-matching branches with exact assertions."
    ),
    "LOGICAL_FLIP": (
        "Inverting `&&` <-> `||` survived! "
        "Add asymmetric test cases where only ONE sub-condition is true and the other is false."
    ),
    "BITWISE_ARITH_FLIP": (
        "Corrupting a bit shift or +/-1 offset survived! "
        "Assert exact non-zero bit patterns / numerical outputs rather than loose non-zero checks."
    ),
    "BITWISE_ASSIGN_FLIP": (
        "Flipping register bit set/clear (`|=` <-> `&=`) survived! "
        "Read back the exact fake register word and assert the expected bitmask."
    ),
    "BIT_LITERAL_SHIFT": (
        "Shifting a hardware register `BIT(n)` index survived! "
        "Assert the exact bit position written to or read from the fake register."
    ),
    "IF_BITMASK_NEGATE": (
        "Inverting a hardware flag bitmask check survived! "
        "Test both flag-set and flag-clear configurations and assert distinct expected behavior."
    ),
    "BOOL_RETURN_FLIP": (
        "Flipping `return true/false` survived! "
        "Assert both `KUNIT_EXPECT_TRUE` and `KUNIT_EXPECT_FALSE` across normal and invalid cases."
    ),
    "RETURN_FIELD_ZERO": (
        "Zeroing a returned struct field survived! "
        "Populate a non-zero value in the fixture and assert the exact returned field value."
    ),
}

# Operator priority for in-loop Dev Mutant probing (prioritizes historically hardest-to-kill bugs)
DEV_PROBE_OP_PRIORITY: Dict[str, int] = {
    "RELATIONAL_BOUNDARY": 0,
    "BOUNDARY_CONST_SHIFT": 1,
    "ERRNO_TO_ZERO": 2,
    "ERR_PTR_CORRUPT": 3,
    "EQUALITY_FLIP": 4,
    "LOGICAL_FLIP": 5,
    "BITWISE_ARITH_FLIP": 6,
    "BIT_LITERAL_SHIFT": 7,
    "IF_BITMASK_NEGATE": 8,
    "BITWISE_ASSIGN_FLIP": 9,
    "IS_ERR_NEGATE": 10,
    "BOOL_RETURN_FLIP": 11,
    "RETURN_FIELD_ZERO": 12,
}


@dataclasses.dataclass
class Mutant:
    mutant_id: str
    task_id: str
    target_file: str
    line_no: int  # 1-based
    operator: str
    enclosing_function: str
    original_line: str
    mutated_line: str
    in_target_function: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class SuiteMutantOutcome:
    mutant_id: str
    operator: str
    line_no: int
    enclosing_function: str
    status: str  # "killed", "survived", "uncompilable"
    detail: str = ""
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class TaskMutationResult:
    task_id: str
    tier: str
    target_file: str
    mutants_generated: List[Dict[str, Any]]
    suite_results: Dict[str, Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _strip_inline_comment(line: str) -> str:
    """Return code portion of a line before any // or /* comment (best-effort)."""
    out = line
    idx = out.find("//")
    if idx != -1:
        out = out[:idx]
    idx2 = out.find("/*")
    if idx2 != -1:
        out = out[:idx2]
    return out


def _has_string_literal_containing_op(line: str) -> bool:
    return '"' in line


def _try_mutate_line(line: str) -> List[Tuple[str, str]]:
    """Return list of (operator, mutated_line) candidates for a single executable C source line."""
    code = _strip_inline_comment(line)
    stripped = code.strip()
    if not stripped or SKIP_LINE_RE.match(stripped) or _has_string_literal_containing_op(code):
        return []
    # Skip pointer arrows `->` confusion, pure declarations, or labels
    if stripped.endswith(":"):
        return []

    candidates: List[Tuple[str, str]] = []

    # 1. Error return suppression (highest signal for driver error-handling tests)
    m = ERRNO_RET_RE.search(code)
    if m:
        mut = line[: m.start()] + "return 0;" + line[m.end() :]
        candidates.append(("ERRNO_TO_ZERO", mut))

    # 2. Boolean return flip
    m = BOOL_TRUE_RE.search(code)
    if m:
        mut = line[: m.start()] + "return false;" + line[m.end() :]
        candidates.append(("BOOL_RETURN_FLIP", mut))
    else:
        m = BOOL_FALSE_RE.search(code)
        if m:
            mut = line[: m.start()] + "return true;" + line[m.end() :]
            candidates.append(("BOOL_RETURN_FLIP", mut))

    # 3. Equality flip inside conditions or returns
    if stripped.startswith("if ") or stripped.startswith("if(") or stripped.startswith("return "):
        m = EQ_OP_RE.search(code)
        if m:
            mut = line[: m.start()] + "!=" + line[m.end() :]
            candidates.append(("EQUALITY_FLIP", mut))
        else:
            m = NE_OP_RE.search(code)
            if m:
                mut = line[: m.start()] + "==" + line[m.end() :]
                candidates.append(("EQUALITY_FLIP", mut))

    # 4. Relational boundary off-by-one (< <-> <=, > <-> >=)
    if "->" not in stripped or stripped.startswith("if"):
        for pat, repl in (
            (LE_OP_RE, "<"),
            (GE_OP_RE, ">"),
            (LT_OP_RE, " <= "),
            (GT_OP_RE, " >= "),
        ):
            m = pat.search(code)
            if m:
                mut = line[: m.start()] + repl + line[m.end() :]
                candidates.append(("RELATIONAL_BOUNDARY", mut))
                break

    # 5. Logical operator flip (&& <-> ||)
    m = AND_OP_RE.search(code)
    if m:
        mut = line[: m.start()] + " || " + line[m.end() :]
        candidates.append(("LOGICAL_FLIP", mut))
    else:
        m = OR_OP_RE.search(code)
        if m:
            mut = line[: m.start()] + " && " + line[m.end() :]
            candidates.append(("LOGICAL_FLIP", mut))

    # 6. Bitwise shift or +-1 arithmetic corruption
    for pat, repl in (
        (SHL_OP_RE, " >> "),
        (SHR_OP_RE, " << "),
        (PLUS1_RE, " - 1"),
        (MINUS1_RE, " + 1"),
    ):
        m = pat.search(code)
        if m:
            mut = line[: m.start()] + repl + line[m.end() :]
            candidates.append(("BITWISE_ARITH_FLIP", mut))
            break

    # 7. Hardware register bit set/clear flip (`|=` <-> `&=`)
    m = OR_ASSIGN_RE.search(code)
    if m:
        mut = line[: m.start()] + " &= " + line[m.end() :]
        candidates.append(("BITWISE_ASSIGN_FLIP", mut))
    else:
        m = AND_ASSIGN_RE.search(code)
        if m:
            mut = line[: m.start()] + " |= " + line[m.end() :]
            candidates.append(("BITWISE_ASSIGN_FLIP", mut))

    # 8. Hardware flag bitmask guard inversion (`if (flags & MASK)` -> `if (!(flags & MASK))`)
    m = IF_BITMASK_RE.match(code)
    if m and "&&" not in m.group(2) and "||" not in m.group(2):
        mut = f"{m.group(1)}(!({m.group(2)})){m.group(3)}"
        candidates.append(("IF_BITMASK_NEGATE", mut))

    # 9. Struct field return zeroing (e.g. `return fixed->fixed_rate;` -> `return 0;`)
    m = RET_FIELD_RE.search(code)
    if m and not candidates:
        mut = line[: m.start()] + "return 0;" + line[m.end() :]
        candidates.append(("RETURN_FIELD_ZERO", mut))

    # 10. Driver ERR_PTR corruption (`return ERR_PTR(-EINVAL);` -> `return NULL;`)
    m = ERR_PTR_RET_RE.search(code)
    if m:
        mut = line[: m.start()] + "return NULL;" + line[m.end() :]
        candidates.append(("ERR_PTR_CORRUPT", mut))

    # 11. Driver IS_ERR / IS_ERR_OR_NULL guard negation
    m = IF_IS_ERR_RE.match(code)
    if m:
        mut = f"{m.group(1)}(!{m.group(2)}){m.group(3)}"
        candidates.append(("IS_ERR_NEGATE", mut))

    # 12. Hardware register BIT(n) literal bit-index shift (0..30 -> n+1, 31 -> 30)
    m = BIT_LITERAL_RE.search(code)
    if m:
        bit_n = int(m.group(1))
        if 0 <= bit_n <= 31:
            new_n = bit_n + 1 if bit_n < 31 else 30
            mut = line[: m.start()] + f"BIT({new_n})" + line[m.end() :]
            candidates.append(("BIT_LITERAL_SHIFT", mut))

    # 13. Numeric boundary constant shift inside `if (...)` range check
    if stripped.startswith("if ") or stripped.startswith("if("):
        m = BOUNDARY_CONST_RE.search(code)
        if m:
            val = int(m.group(2))
            if 2 <= val <= 65534:
                mut = line[: m.start(2)] + str(val + 1) + line[m.end(2) :]
                candidates.append(("BOUNDARY_CONST_SHIFT", mut))

    return candidates


def classify_line_partition(task_id: str, line_no: int) -> str:
    """Deterministically map (task_id, line_no) to 'dev' or 'heldout' with zero line overlap."""
    digest = hashlib.sha256(f"{task_id}:L{line_no}".encode("utf-8")).digest()
    return "dev" if (digest[0] % 2 == 0) else "heldout"


def generate_mutants(
    source_text: str,
    task: KUnitTask,
    max_mutants: int = 5,
    partition: str = "all",
    covered_lines: Optional[Iterable[int]] = None,
    prioritize_hard_ops: bool = False,
) -> List[Mutant]:
    """Deterministically generate diverse, realistic single-line C mutants for a driver task.

    Args:
        partition:
            - "all": all eligible lines (v1.0 default behavior).
            - "dev": strictly the in-loop Dev Mutant line half (used by Agent v4 Stage 2).
            - "heldout": strictly the blind Held-out Test Mutant line half (zero overlap with "dev").
        covered_lines:
            When provided, restrict candidate mutants to lines actually executed by the suite.
        prioritize_hard_ops:
            When True (e.g. Dev probing), break ties toward high-value boundary/errno operators.
    """
    if partition not in ("all", "dev", "heldout"):
        raise ValueError(f"Unsupported partition '{partition}'; choose all, dev, or heldout.")

    covered_set = set(covered_lines) if covered_lines is not None else None
    lines = source_text.splitlines()
    target_fn_set = set(task.target_functions)

    in_block_comment = False
    brace_depth = 0
    current_fn = "<global>"
    pending_fn: Optional[str] = None

    pool: List[Mutant] = []

    for idx, raw_line in enumerate(lines, start=1):
        line = raw_line

        # Track multi-line /* ... */ comments
        if in_block_comment:
            if "*/" in line:
                in_block_comment = False
            continue
        if "/*" in line and "*/" not in line:
            in_block_comment = True
            continue

        code = _strip_inline_comment(line)
        stripped = code.strip()

        # Lightweight enclosing-function tracker
        if brace_depth == 0:
            if stripped and not stripped.startswith(("#", "static const", "const ", "struct ", "enum ", "typedef ")):
                fm = FUNC_DEF_RE.match(stripped)
                if fm and fm.group(1) not in ("if", "for", "while", "switch", "return"):
                    pending_fn = fm.group(1)
            if "{" in code:
                if pending_fn:
                    current_fn = pending_fn
                    pending_fn = None

        open_braces = code.count("{")
        close_braces = code.count("}")

        if brace_depth >= 1 and current_fn != "<global>":
            if covered_set is None or idx in covered_set:
                if partition == "all" or classify_line_partition(task.task_id, idx) == partition:
                    is_target = current_fn in target_fn_set or any(
                        tf in current_fn or current_fn in tf for tf in target_fn_set
                    )
                    for op, mut_line in _try_mutate_line(line):
                        if mut_line != line:
                            pool.append(
                                Mutant(
                                    mutant_id=f"{task.task_id}_L{idx}_{op.lower()}",
                                    task_id=task.task_id,
                                    target_file=task.target_file,
                                    line_no=idx,
                                    operator=op,
                                    enclosing_function=current_fn,
                                    original_line=line.strip(),
                                    mutated_line=mut_line.strip(),
                                    in_target_function=is_target,
                                )
                            )

        brace_depth = max(0, brace_depth + open_braces - close_braces)
        if brace_depth == 0:
            current_fn = "<global>"
            if ";" in code:
                pending_fn = None

    if not pool:
        return []

    # Stratified selection: prioritize target functions + diverse operators + distinct lines
    target_pool = [m for m in pool if m.in_target_function]
    other_pool = [m for m in pool if not m.in_target_function]
    ordered = target_pool + other_pool

    selected: List[Mutant] = []
    used_lines = set()
    used_ops_count: Dict[str, int] = {}
    used_fns_count: Dict[str, int] = {}

    # Greedy diversity rounds
    while len(selected) < max_mutants:
        best_cand: Optional[Mutant] = None
        best_score: Tuple[int, int, int, int, int] = (999, 999, 999, 999, 999999)
        for m in ordered:
            if m.line_no in used_lines:
                continue
            op_prio = DEV_PROBE_OP_PRIORITY.get(m.operator, 50) if prioritize_hard_ops else 0
            score = (
                0 if m.in_target_function else 1,
                used_ops_count.get(m.operator, 0),
                used_fns_count.get(m.enclosing_function, 0),
                op_prio,
                m.line_no,
            )
            if score < best_score:
                best_score = score
                best_cand = m
        if best_cand is None:
            break
        selected.append(best_cand)
        used_lines.add(best_cand.line_no)
        used_ops_count[best_cand.operator] = used_ops_count.get(best_cand.operator, 0) + 1
        used_fns_count[best_cand.enclosing_function] = (
            used_fns_count.get(best_cand.enclosing_function, 0) + 1
        )

    return selected


def apply_mutant_to_text(source_text: str, mutant: Mutant) -> str:
    lines = source_text.splitlines(keepends=True)
    idx = mutant.line_no - 1
    if idx < 0 or idx >= len(lines):
        raise IndexError(f"Mutant line {mutant.line_no} out of range (1..{len(lines)})")
    orig_full = lines[idx]
    ending = ""
    if orig_full.endswith("\r\n"):
        ending = "\r\n"
    elif orig_full.endswith("\n"):
        ending = "\n"
    # Preserve leading indentation from original line
    raw_no_eol = orig_full[: len(orig_full) - len(ending)] if ending else orig_full
    indent = raw_no_eol[: len(raw_no_eol) - len(raw_no_eol.lstrip(" \t"))]
    lines[idx] = indent + mutant.mutated_line + ending
    return "".join(lines)


MutantEvalFn = Callable[[KUnitTask, str, Path], EvalResult]


@dataclasses.dataclass
class MutationProbeResult:
    """In-loop Stage 2 mutation feedback strictly using `dev` partition mutants."""

    task_id: str
    partition: str = "dev"
    mutants_tested: int = 0
    mutants_killed: int = 0
    mutants_survived: int = 0
    mutants_uncompilable: int = 0
    dev_mutation_score_pct: float = 0.0
    surviving_mutants: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    killed_mutants: List[str] = dataclasses.field(default_factory=list)
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def probe_dev_mutants(
    task: KUnitTask,
    test_code: str,
    kernel_dir: Path,
    build_dir: Path,
    covered_lines: Optional[Iterable[int]] = None,
    max_mutants: int = 3,
    jobs: Optional[int] = None,
    timeout_sec: int = 45,
    evaluator_fn: Optional[MutantEvalFn] = None,
) -> MutationProbeResult:
    """Probe a passing candidate test against strictly isolated `dev` partition mutants.

    Never touches `heldout` partition lines so final blind evaluation remains 100% leak-free.
    Always restores original driver bytes and cleans mutated `.o` in `finally`.
    """
    t0 = time.monotonic()
    kernel_dir = Path(kernel_dir).resolve()
    build_dir = Path(build_dir).resolve()
    target_path = kernel_dir / task.target_file
    if not target_path.exists():
        raise FileNotFoundError(f"Target driver source not found: {target_path}")

    original_bytes = target_path.read_bytes()
    original_text = original_bytes.decode("utf-8", errors="replace")

    mutants = generate_mutants(
        original_text,
        task,
        max_mutants=max_mutants,
        partition="dev",
        covered_lines=covered_lines,
        prioritize_hard_ops=True,
    )
    # Fallback: if covered_lines yielded 0 dev mutants (e.g. tiny file), try all dev-partition lines
    if not mutants and covered_lines is not None:
        mutants = generate_mutants(
            original_text,
            task,
            max_mutants=max_mutants,
            partition="dev",
            covered_lines=None,
            prioritize_hard_ops=True,
        )

    if not mutants:
        return MutationProbeResult(
            task_id=task.task_id,
            partition="dev",
            elapsed_seconds=round(time.monotonic() - t0, 2),
        )

    def _run_eval() -> EvalResult:
        if evaluator_fn is not None:
            return evaluator_fn(task, test_code, target_path)
        return evaluate_candidate(
            task=task,
            test_code=test_code,
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            jobs=jobs,
            timeout_sec=timeout_sec,
            subtract_boot_baseline=False,
            collect_coverage=False,
        )

    killed = 0
    survived = 0
    uncompilable = 0
    surviving_details: List[Dict[str, Any]] = []
    killed_ids: List[str] = []

    try:
        for m in mutants:
            mutated_text = apply_mutant_to_text(original_text, m)
            target_path.write_text(mutated_text, encoding="utf-8")
            now = time.time() + 1.0
            os.utime(target_path, (now, now))

            ev = _run_eval()
            if not ev.compiled:
                uncompilable += 1
            elif not ev.kunit_passed or ev.kernel_panic or ev.sanitizer_error:
                killed += 1
                killed_ids.append(m.mutant_id)
            else:
                survived += 1
                surviving_details.append(
                    {
                        "mutant_id": m.mutant_id,
                        "operator": m.operator,
                        "line_no": m.line_no,
                        "enclosing_function": m.enclosing_function,
                        "original_line": m.original_line,
                        "mutated_line": m.mutated_line,
                        "assertion_hint": OPERATOR_HINTS.get(
                            m.operator,
                            "Add an exact assertion distinguishing the original and mutated driver behavior.",
                        ),
                    }
                )
    finally:
        target_path.write_bytes(original_bytes)
        now = time.time() + 2.0
        os.utime(target_path, (now, now))
        (build_dir / task.target_obj).unlink(missing_ok=True)

    valid = killed + survived
    score = round((killed / valid) * 100.0, 2) if valid > 0 else 100.0
    return MutationProbeResult(
        task_id=task.task_id,
        partition="dev",
        mutants_tested=len(mutants),
        mutants_killed=killed,
        mutants_survived=survived,
        mutants_uncompilable=uncompilable,
        dev_mutation_score_pct=score,
        surviving_mutants=surviving_details,
        killed_mutants=killed_ids,
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )


def evaluate_task_mutations(
    task: KUnitTask,
    suite_codes: Dict[str, str],
    kernel_dir: Path,
    build_dir: Path,
    max_mutants: int = 5,
    jobs: Optional[int] = None,
    timeout_sec: int = 40,
    evaluator_fn: Optional[MutantEvalFn] = None,
    partition: str = "all",
) -> TaskMutationResult:
    """Evaluate one or more named test suites on identical deterministic mutants for one task."""
    kernel_dir = Path(kernel_dir).resolve()
    build_dir = Path(build_dir).resolve()
    target_path = kernel_dir / task.target_file
    if not target_path.exists():
        raise FileNotFoundError(f"Target driver source not found: {target_path}")

    original_bytes = target_path.read_bytes()
    original_text = original_bytes.decode("utf-8", errors="replace")
    mutants = generate_mutants(original_text, task, max_mutants=max_mutants, partition=partition)

    def _run_eval(code: str) -> EvalResult:
        if evaluator_fn is not None:
            return evaluator_fn(task, code, target_path)
        return evaluate_candidate(
            task=task,
            test_code=code,
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            jobs=jobs,
            timeout_sec=timeout_sec,
            subtract_boot_baseline=False,
            collect_coverage=False,
        )

    # 1. Verify which suites pass on the clean unmutated driver
    suite_results: Dict[str, Dict[str, Any]] = {}
    eligible_suites: List[str] = []
    for sname, code in suite_codes.items():
        if not code.strip():
            suite_results[sname] = {
                "unmutated_passed": False,
                "killed": 0,
                "survived": 0,
                "uncompilable": 0,
                "valid_mutants": 0,
                "mutation_score_pct": 0.0,
                "outcomes": [],
            }
            continue
        clean_ev = _run_eval(code)
        passed_clean = bool(clean_ev.compiled and clean_ev.kunit_passed)
        suite_results[sname] = {
            "unmutated_passed": passed_clean,
            "unmutated_tests_passed": clean_ev.tests_passed,
            "unmutated_tests_run": clean_ev.tests_run,
            "killed": 0,
            "survived": 0,
            "uncompilable": 0,
            "valid_mutants": 0,
            "mutation_score_pct": 0.0,
            "outcomes": [],
        }
        if passed_clean:
            eligible_suites.append(sname)

    if not eligible_suites or not mutants:
        return TaskMutationResult(
            task_id=task.task_id,
            tier=task.tier,
            target_file=task.target_file,
            mutants_generated=[m.to_dict() for m in mutants],
            suite_results=suite_results,
        )

    # 2. Inject one mutant at a time, test all eligible suites, ALWAYS restore original source!
    try:
        for m in mutants:
            mutated_text = apply_mutant_to_text(original_text, m)
            target_path.write_text(mutated_text, encoding="utf-8")
            # Ensure mtime strictly advances so Kbuild always recompiles target_obj
            now = time.time() + 1.0
            os.utime(target_path, (now, now))

            for sname in eligible_suites:
                t0 = time.monotonic()
                ev = _run_eval(suite_codes[sname])
                elapsed = round(time.monotonic() - t0, 2)
                if not ev.compiled:
                    status = "uncompilable"
                    detail = (ev.gcc_errors[0] if ev.gcc_errors else "compile error")[:160]
                    suite_results[sname]["uncompilable"] += 1
                elif not ev.kunit_passed or ev.kernel_panic:
                    status = "killed"
                    if ev.kernel_panic:
                        detail = "killed via kernel panic/oops"
                    elif ev.failed_cases:
                        detail = f"killed by failed cases: {', '.join(ev.failed_cases[:3])}"
                    else:
                        detail = f"killed (tests_passed={ev.tests_passed}/{ev.tests_run})"
                    suite_results[sname]["killed"] += 1
                else:
                    status = "survived"
                    detail = f"survived ({ev.tests_passed}/{ev.tests_run} passed)"
                    suite_results[sname]["survived"] += 1

                suite_results[sname]["outcomes"].append(
                    SuiteMutantOutcome(
                        mutant_id=m.mutant_id,
                        operator=m.operator,
                        line_no=m.line_no,
                        enclosing_function=m.enclosing_function,
                        status=status,
                        detail=detail,
                        elapsed_seconds=elapsed,
                    ).to_dict()
                )
    finally:
        # ALWAYS restore exact original driver source with fresh mtime & remove mutated .o
        target_path.write_bytes(original_bytes)
        now = time.time() + 2.0
        os.utime(target_path, (now, now))
        mutated_obj = build_dir / task.target_obj
        if mutated_obj.exists():
            mutated_obj.unlink(missing_ok=True)

    # Finalize per-suite mutation scores
    for sname in eligible_suites:
        sr = suite_results[sname]
        valid = sr["killed"] + sr["survived"]
        sr["valid_mutants"] = valid
        sr["mutation_score_pct"] = round((sr["killed"] / valid) * 100.0, 2) if valid > 0 else 0.0

    return TaskMutationResult(
        task_id=task.task_id,
        tier=task.tier,
        target_file=task.target_file,
        mutants_generated=[m.to_dict() for m in mutants],
        suite_results=suite_results,
    )


def _aggregate_mutation_summary(
    suite_names: List[str],
    task_results: List[TaskMutationResult],
) -> Dict[str, Dict[str, Any]]:
    # Compute shared valid mutant denominator per task (max valid mutants across passing suites)
    task_valid_mutants: Dict[str, int] = {}
    for tr in task_results:
        best_valid = max(
            (sr.get("valid_mutants", 0) for sr in tr.suite_results.values()),
            default=len(tr.mutants_generated),
        )
        task_valid_mutants[tr.task_id] = best_valid if best_valid > 0 else len(tr.mutants_generated)
    total_benchmark_mutants = sum(task_valid_mutants.values())

    summary: Dict[str, Dict[str, Any]] = {}
    for sname in suite_names:
        passing_tasks = 0
        total_killed = 0
        total_survived = 0
        total_valid_on_passing = 0
        per_task_scores: List[float] = []
        for tr in task_results:
            sr = tr.suite_results.get(sname)
            if not sr:
                continue
            if sr.get("unmutated_passed"):
                passing_tasks += 1
                total_killed += sr.get("killed", 0)
                total_survived += sr.get("survived", 0)
                total_valid_on_passing += sr.get("valid_mutants", 0)
                if sr.get("valid_mutants", 0) > 0:
                    per_task_scores.append(sr["mutation_score_pct"])
        passing_mut_score = (
            round((total_killed / total_valid_on_passing) * 100.0, 2)
            if total_valid_on_passing > 0
            else 0.0
        )
        end_to_end_catch = (
            round((total_killed / total_benchmark_mutants) * 100.0, 2)
            if total_benchmark_mutants > 0
            else 0.0
        )
        summary[sname] = {
            "tasks_evaluated": len(task_results),
            "unmutated_passing_tasks": passing_tasks,
            "mutants_killed": total_killed,
            "mutants_survived": total_survived,
            "valid_mutants_on_passing_tasks": total_valid_on_passing,
            "total_benchmark_mutants": total_benchmark_mutants,
            "mutation_score_on_passing_pct": passing_mut_score,
            "avg_task_mutation_score_pct": (
                round(sum(per_task_scores) / len(per_task_scores), 2) if per_task_scores else 0.0
            ),
            "end_to_end_bug_catch_rate_pct": end_to_end_catch,
        }
    return summary


def render_mutation_markdown(
    meta: Dict[str, Any],
    suite_names: List[str],
    summary: Dict[str, Dict[str, Any]],
    task_results: List[TaskMutationResult],
) -> str:
    lines = [
        "# Phase 1 Step 3 — Driver Mutation Testing Report (Bug-Catching Verification)",
        "",
        f"- **Generated at**: `{meta['timestamp']}`",
        f"- **Tasks evaluated**: `{len(task_results)}`",
        f"- **Max mutants per task**: `{meta['max_mutants']}`",
        "",
        "## Overall Bug-Catching Summary",
        "",
        "| Suite | Unmutated Pass | Mutants Killed / Valid (Passing Tasks) | Mutation Score (Passing Tasks) | End-to-End Bug Catch Rate (All Tasks) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sname in suite_names:
        s = summary[sname]
        lines.append(
            f"| **{sname}** | {s['unmutated_passing_tasks']}/{s['tasks_evaluated']} "
            f"| {s['mutants_killed']}/{s['valid_mutants_on_passing_tasks']} "
            f"| **{s['mutation_score_on_passing_pct']}%** "
            f"| **{s['end_to_end_bug_catch_rate_pct']}%** ({s['mutants_killed']}/{s['total_benchmark_mutants']}) |"
        )

    lines.extend(
        [
            "",
            "## Per-Task Mutation Breakdown",
            "",
            "| Tier | Task ID | Mutants | " + " | ".join(suite_names) + " |",
            "| :--- | :--- | :---: | " + " | ".join([":---:"] * len(suite_names)) + " |",
        ]
    )
    for tr in task_results:
        cells = []
        for sname in suite_names:
            sr = tr.suite_results.get(sname)
            if not sr or not sr.get("unmutated_passed"):
                cells.append("FAIL(unmutated)")
            else:
                cells.append(
                    f"{sr['mutation_score_pct']}% ({sr['killed']}/{sr['valid_mutants']})"
                )
        lines.append(
            f"| `{tr.tier}` | `{tr.task_id}` | {len(tr.mutants_generated)} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines) + "\n"


def run_mutation_benchmark(
    tasks: List[KUnitTask],
    suite_dirs: Dict[str, Path],
    kernel_dir: Path,
    build_dir: Path,
    output_dir: Path,
    max_mutants: int = 5,
    jobs: Optional[int] = None,
    timeout_sec: int = 40,
    resume: bool = True,
    evaluator_fn: Optional[MutantEvalFn] = None,
    partition: str = "all",
) -> Dict[str, Any]:
    """Run mutation testing across tasks comparing multiple named test-suite directories."""
    output_dir = Path(output_dir)
    per_task_dir = output_dir / "per_task"
    per_task_dir.mkdir(parents=True, exist_ok=True)
    suite_names = list(suite_dirs.keys())
    task_results: List[TaskMutationResult] = []

    for idx, task in enumerate(tasks, start=1):
        cache_path = per_task_dir / f"{task.task_id}.json"
        if resume and cache_path.exists():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if all(s in raw.get("suite_results", {}) for s in suite_names):
                    tr = TaskMutationResult(
                        task_id=raw["task_id"],
                        tier=raw["tier"],
                        target_file=raw["target_file"],
                        mutants_generated=raw["mutants_generated"],
                        suite_results=raw["suite_results"],
                    )
                    task_results.append(tr)
                    print(f"[Mutation {idx}/{len(tasks)}] ⏭️ Resumed {task.task_id}")
                    continue
            except Exception:
                pass

        print(f"\n[Mutation {idx}/{len(tasks)}] {task.task_id} ({task.target_file}) ...")
        suite_codes: Dict[str, str] = {}
        for sname, sdir in suite_dirs.items():
            cand = Path(sdir) / f"{task.task_id}_test.c"
            suite_codes[sname] = cand.read_text(encoding="utf-8") if cand.exists() else ""

        tr = evaluate_task_mutations(
            task=task,
            suite_codes=suite_codes,
            kernel_dir=kernel_dir,
            build_dir=build_dir,
            max_mutants=max_mutants,
            jobs=jobs,
            timeout_sec=timeout_sec,
            evaluator_fn=evaluator_fn,
            partition=partition,
        )
        cache_path.write_text(
            json.dumps(tr.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        task_results.append(tr)

        for sname in suite_names:
            sr = tr.suite_results[sname]
            if sr["unmutated_passed"]:
                print(
                    f"  -> {sname}: killed {sr['killed']}/{sr['valid_mutants']} "
                    f"({sr['mutation_score_pct']}%)"
                )
            else:
                print(f"  -> {sname}: skipped (failed unmutated)")

        # Live-save report after every task
        _write_mutation_reports(output_dir, suite_names, max_mutants, task_results)

    report, md_text = _write_mutation_reports(output_dir, suite_names, max_mutants, task_results)
    print("\n" + md_text)
    return report


def _write_mutation_reports(
    output_dir: Path,
    suite_names: List[str],
    max_mutants: int,
    task_results: List[TaskMutationResult],
) -> Tuple[Dict[str, Any], str]:
    meta = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "suites": suite_names,
        "max_mutants": max_mutants,
    }
    summary = _aggregate_mutation_summary(suite_names, task_results)
    report = {
        "meta": meta,
        "summary": summary,
        "task_results": [t.to_dict() for t in task_results],
    }
    (output_dir / "mutation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_text = render_mutation_markdown(meta, suite_names, summary, task_results)
    (output_dir / "mutation_report.md").write_text(md_text, encoding="utf-8")
    return report, md_text


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Linux driver mutation testing on KUnit suites.")
    parser.add_argument("--kernel-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH))
    parser.add_argument(
        "--suite",
        action="append",
        required=True,
        help="Named test directory in `name=/path/to/tests` format (repeatable).",
    )
    parser.add_argument("--max-mutants", type=int, default=5)
    parser.add_argument(
        "--partition",
        choices=["all", "dev", "heldout"],
        default="all",
        help="Mutant line partition: 'all' (v1.0 default), 'dev' (in-loop), or 'heldout' (blind eval).",
    )
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=40)
    parser.add_argument("--task-ids", default=None)
    parser.add_argument("--no-resume", action="store_true")

    args = parser.parse_args(argv)
    all_tasks = load_tasks(args.tasks)
    if args.task_ids:
        wanted = [t.strip() for t in args.task_ids.split(",") if t.strip()]
        by_id = {t.task_id: t for t in all_tasks}
        selected = [by_id[tid] for tid in wanted]
    else:
        selected = all_tasks

    suite_dirs: Dict[str, Path] = {}
    for spec in args.suite:
        if "=" not in spec:
            raise ValueError(f"--suite must be name=path, got: {spec}")
        name, p = spec.split("=", 1)
        suite_dirs[name.strip()] = Path(p.strip())

    run_mutation_benchmark(
        tasks=selected,
        suite_dirs=suite_dirs,
        kernel_dir=Path(args.kernel_dir),
        build_dir=Path(args.build_dir),
        output_dir=Path(args.output_dir),
        max_mutants=args.max_mutants,
        jobs=args.jobs,
        timeout_sec=args.timeout,
        resume=not args.no_resume,
        partition=args.partition,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
