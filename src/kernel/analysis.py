"""Pure-Python C function span extraction for Linux kernel drivers.

Shared by static driver analysis (`src/tools/driver_analyzer.py`) and
function-scoped gcov/lcov coverage calculation (`src/kernel/coverage.py`).
Depends only on the Python standard library so it works cleanly on macOS,
Linux, and Colab without any kernel toolchain or upper-layer imports.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


EXPORT_SYMBOL_RE = re.compile(
    r"\b(EXPORT_SYMBOL(?:_GPL|_NS|_NS_GPL|_IF_KUNIT)?)\s*\(\s*([a-zA-Z_]\w*)(?:\s*,\s*\"?([a-zA-Z0-9_]+)\"?)?\s*\)"
)

C_CONTROL_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "else",
    "do",
    "return",
    "sizeof",
    "typeof",
    "__attribute__",
    "__aligned",
    "__section",
    "DEFINE_MUTEX",
    "DEFINE_SPINLOCK",
    "DECLARE_WAIT_QUEUE_HEAD",
}


@dataclasses.dataclass
class FunctionSpan:
    """Exact 1-based inclusive line span of a top-level C function definition."""

    name: str
    start_line: int  # 1-based inclusive
    end_line: int  # 1-based inclusive
    is_static: bool = False
    is_exported: bool = False
    export_macro: Optional[str] = None
    export_ns: Optional[str] = None
    signature: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _strip_comments_and_strings_preserve_lines(source_text: str) -> List[str]:
    """Strip C comments and string/char contents while preserving exact line count and braces."""
    out_chars: List[str] = []
    n = len(source_text)
    i = 0
    in_block = False
    in_line = False
    in_str = False
    in_char = False

    while i < n:
        ch = source_text[i]
        nxt = source_text[i + 1] if i + 1 < n else ""

        if in_block:
            if ch == "*" and nxt == "/":
                out_chars.extend((" ", " "))
                in_block = False
                i += 2
            elif ch == "\n":
                out_chars.append("\n")
                i += 1
            else:
                out_chars.append(" ")
                i += 1
            continue

        if in_line:
            if ch == "\n":
                out_chars.append("\n")
                in_line = False
            else:
                out_chars.append(" ")
            i += 1
            continue

        if in_str:
            if ch == "\\" and nxt:
                out_chars.extend((" ", "\n" if nxt == "\n" else " "))
                i += 2
            elif ch == '"':
                out_chars.append('"')
                in_str = False
                i += 1
            elif ch == "\n":
                out_chars.append("\n")
                in_str = False
                i += 1
            else:
                out_chars.append(" ")
                i += 1
            continue

        if in_char:
            if ch == "\\" and nxt:
                out_chars.extend((" ", " "))
                i += 2
            elif ch == "'":
                out_chars.append("'")
                in_char = False
                i += 1
            elif ch == "\n":
                out_chars.append("\n")
                in_char = False
                i += 1
            else:
                out_chars.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "*":
            out_chars.extend((" ", " "))
            in_block = True
            i += 2
            continue
        if ch == "/" and nxt == "/":
            out_chars.extend((" ", " "))
            in_line = True
            i += 2
            continue
        if ch == '"':
            out_chars.append('"')
            in_str = True
            i += 1
            continue
        if ch == "'":
            out_chars.append("'")
            in_char = True
            i += 1
            continue

        out_chars.append(ch)
        i += 1

    return "".join(out_chars).splitlines()


def _parse_func_header_from_buffer(
    buf_lines: List[Tuple[int, str]],
) -> Optional[Tuple[str, int, bool, str]]:
    """Inspect candidate top-level declaration lines preceding `{` and detect a C function definition."""
    if not buf_lines:
        return None
    joined = " ".join(text.strip() for _, text in buf_lines if text.strip())
    if not joined:
        return None
    # Reject struct/enum/union/typedef/array/variable initializers and extern/prototype statements
    if "=" in joined or ";" in joined:
        return None
    if re.match(r"^(?:typedef|struct|union|enum)\s+\w*\s*$", joined):
        return None
    if re.match(r"^(?:static\s+)?(?:const\s+)?(?:struct|union|enum)\s+\w+\s*$", joined):
        return None

    # Must contain a balanced parameter list `(...)` near the end
    close_paren = joined.rfind(")")
    if close_paren == -1:
        return None
    # Walk backwards to find the matching `(`
    depth = 0
    open_paren = -1
    for pos in range(close_paren, -1, -1):
        if joined[pos] == ")":
            depth += 1
        elif joined[pos] == "(":
            depth -= 1
            if depth == 0:
                open_paren = pos
                break
    if open_paren <= 0:
        return None

    # Check tail after `)` (only allow qualifiers/attributes like `__acquires(...)`, `__releases(...)`)
    tail = joined[close_paren + 1 :].strip()
    if tail and not re.match(r"^(?:__\w+(?:\([^)]*\))?\s*)+$", tail):
        return None

    prefix = joined[:open_paren].strip()
    # Skip macro invocations like MODULE_DEVICE_TABLE(...) or DEFINE_SHOW_ATTRIBUTE(...)
    if not prefix or prefix.isupper():
        return None

    # Extract function identifier immediately preceding `(`
    m = re.search(r"([a-zA-Z_]\w*)\s*$", prefix)
    if not m:
        return None
    fn_name = m.group(1)
    if fn_name in C_CONTROL_KEYWORDS:
        return None
    # Function definitions must have a return type (or macro qualifier) before fn_name
    before_name = prefix[: m.start()].strip()
    if not before_name:
        return None
    if re.match(r"^(?:struct|union|enum)\s*$", before_name):
        return None

    is_static = bool(re.search(r"\bstatic\b", before_name))
    start_line = buf_lines[0][0]
    compact_sig = re.sub(r"\s+", " ", joined).strip()
    if len(compact_sig) > 160:
        compact_sig = compact_sig[:157] + "..."
    return fn_name, start_line, is_static, compact_sig


def extract_c_functions(source_text: str) -> List[FunctionSpan]:
    """Extract top-level C function definitions with 1-based [start_line, end_line] spans."""
    clean_lines = _strip_comments_and_strings_preserve_lines(source_text)

    # First collect all EXPORT_SYMBOL* declarations in the file
    exports: Dict[str, Tuple[str, Optional[str]]] = {}
    for line in clean_lines:
        for m in EXPORT_SYMBOL_RE.finditer(line):
            macro, sym, ns = m.group(1), m.group(2), m.group(3)
            exports[sym] = (macro, ns)

    functions: List[FunctionSpan] = []
    brace_depth = 0
    in_preproc = False
    header_buf: List[Tuple[int, str]] = []
    active_fn: Optional[Tuple[str, int, bool, str]] = None

    for line_no, raw_line in enumerate(clean_lines, start=1):
        stripped = raw_line.strip()

        # Skip preprocessor directives (including multi-line backslash continuations)
        if in_preproc:
            if not stripped.endswith("\\"):
                in_preproc = False
            continue
        if stripped.startswith("#"):
            if stripped.endswith("\\"):
                in_preproc = True
            if brace_depth == 0:
                header_buf.clear()
            continue

        if not stripped:
            continue

        if brace_depth == 0:
            if "{" in stripped:
                before_brace, after_brace = stripped.split("{", 1)
                if before_brace.strip():
                    header_buf.append((line_no, before_brace.strip()))
                parsed = _parse_func_header_from_buffer(header_buf)
                header_buf.clear()
                open_cnt = stripped.count("{")
                close_cnt = stripped.count("}")
                new_depth = max(0, open_cnt - close_cnt)
                if parsed is not None:
                    fn_name, fn_start, is_static, sig = parsed
                    if new_depth == 0:
                        # Single-line function body `{ return 0; }`
                        exp_macro, exp_ns = exports.get(fn_name, (None, None))
                        functions.append(
                            FunctionSpan(
                                name=fn_name,
                                start_line=fn_start,
                                end_line=line_no,
                                is_static=is_static,
                                is_exported=exp_macro is not None,
                                export_macro=exp_macro,
                                export_ns=exp_ns,
                                signature=sig,
                            )
                        )
                    else:
                        active_fn = parsed
                brace_depth = new_depth
                del after_brace
            else:
                if ";" in stripped:
                    header_buf.clear()
                else:
                    header_buf.append((line_no, stripped))
                    # Keep buffer bounded to avoid unbounded accumulation on malformed syntax
                    if len(header_buf) > 12:
                        header_buf = header_buf[-12:]
        else:
            open_cnt = stripped.count("{")
            close_cnt = stripped.count("}")
            brace_depth = max(0, brace_depth + open_cnt - close_cnt)
            if brace_depth == 0 and active_fn is not None:
                fn_name, fn_start, is_static, sig = active_fn
                exp_macro, exp_ns = exports.get(fn_name, (None, None))
                functions.append(
                    FunctionSpan(
                        name=fn_name,
                        start_line=fn_start,
                        end_line=line_no,
                        is_static=is_static,
                        is_exported=exp_macro is not None,
                        export_macro=exp_macro,
                        export_ns=exp_ns,
                        signature=sig,
                    )
                )
                active_fn = None

    return functions


def match_target_function_spans(
    source_text: str,
    target_functions: Optional[Iterable[str]] = None,
) -> Dict[str, Tuple[int, int]]:
    """Return exact `{fn_name: (start_line, end_line)}` spans matching `target_functions`.

    Uses exact function-name equality so shared prefixes (e.g. `foo` vs `foo_bar`)
    and forward declarations preceding definitions are never conflated.
    """
    spans = extract_c_functions(source_text)
    wanted = set(target_functions) if target_functions is not None else None
    mapping: Dict[str, Tuple[int, int]] = {}
    for fn in spans:
        if wanted is None or fn.name in wanted:
            mapping[fn.name] = (fn.start_line, fn.end_line)
    return mapping
