"""Pure Linux driver C mutation operators, deterministic partitioning, and candidate selection.

Extracted from `src/benchmark/mutation_eval.py` so mutation generation has zero
dependencies on kernel compilation, QEMU execution, workspaces, or Agent loops.

Compatibility & Versioning:
- Keeps all 13 Linux-driver mutation operators, line-level SHA-256 `dev`/`heldout`
  partitioning, covered-line filtering, and greedy diversity selection identical to
  v1.2 by default (`function_indexer_version="legacy_v1_2"`).
- Callers that wish to use unified C-function span indexing (`function_spans`) must
  opt in explicitly via `function_indexer_version="spans_v2"` so historical blind
  held-out mutant manifests are never silently altered.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.core import KUnitTask


MUTATION_GENERATOR_VERSION = "v1.2-13ops"
MUTATION_FUNCTION_INDEXER_LEGACY = "legacy_v1_2"
MUTATION_FUNCTION_INDEXER_SPANS_V2 = "spans_v2"
VALID_FUNCTION_INDEXER_VERSIONS = (
    MUTATION_FUNCTION_INDEXER_LEGACY,
    MUTATION_FUNCTION_INDEXER_SPANS_V2,
)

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

FUNC_DEF_RE = re.compile(r"^[a-zA-Z_][\w\s\*]*?\b([a-zA-Z_]\w*)\s*\([^;]*$")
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
# 4 Linux-driver-specific operators (v1.2)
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


def _find_enclosing_span(
    line_no: int,
    function_spans: Dict[str, Tuple[int, int]],
) -> Optional[str]:
    for fn_name, (start_line, end_line) in function_spans.items():
        if start_line <= line_no <= end_line:
            return fn_name
    return None


def generate_mutants(
    source_text: str,
    task: KUnitTask,
    max_mutants: int = 5,
    partition: str = "all",
    covered_lines: Optional[Iterable[int]] = None,
    prioritize_hard_ops: bool = False,
    *,
    function_indexer_version: str = MUTATION_FUNCTION_INDEXER_LEGACY,
    function_spans: Optional[Dict[str, Tuple[int, int]]] = None,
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
        function_indexer_version:
            - "legacy_v1_2" (default): preserves historical v1.2 enclosing-function detection and
              target-function matching so blind held-out manifests never shift silently.
            - "spans_v2": explicitly opts into caller-provided exact C function spans
              (`function_spans`) and exact function-name matching.
    """
    if partition not in ("all", "dev", "heldout"):
        raise ValueError(f"Unsupported partition '{partition}'; choose all, dev, or heldout.")
    if function_indexer_version not in VALID_FUNCTION_INDEXER_VERSIONS:
        raise ValueError(
            f"Unsupported function_indexer_version '{function_indexer_version}'; "
            f"choose one of {VALID_FUNCTION_INDEXER_VERSIONS}."
        )
    if function_indexer_version == MUTATION_FUNCTION_INDEXER_SPANS_V2 and function_spans is None:
        raise ValueError("function_spans must be provided when function_indexer_version='spans_v2'.")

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

        if function_indexer_version == MUTATION_FUNCTION_INDEXER_SPANS_V2:
            assert function_spans is not None
            span_fn = _find_enclosing_span(idx, function_spans)
            if span_fn is not None:
                if covered_set is None or idx in covered_set:
                    if partition == "all" or classify_line_partition(task.task_id, idx) == partition:
                        is_target = span_fn in target_fn_set
                        for op, mut_line in _try_mutate_line(line):
                            if mut_line != line:
                                pool.append(
                                    Mutant(
                                        mutant_id=f"{task.task_id}_L{idx}_{op.lower()}",
                                        task_id=task.task_id,
                                        target_file=task.target_file,
                                        line_no=idx,
                                        operator=op,
                                        enclosing_function=span_fn,
                                        original_line=line.strip(),
                                        mutated_line=mut_line.strip(),
                                        in_target_function=is_target,
                                    )
                                )
            continue

        # Historical v1.2 enclosing-function tracker (preserved by default)
        if brace_depth == 0:
            if stripped and not stripped.startswith(
                ("#", "static const", "const ", "struct ", "enum ", "typedef ")
            ):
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
    """Apply a single-line Mutant to source_text while preserving indentation and line ending."""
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
