"""Static Linux kernel driver analyzer (Makefile, Kconfig, headers, and C function spans).

Powers both:
1. Milestone v1.1 Benchmark Expansion & Disjoint Train-Set Discovery (detecting Kconfig
   dependencies, static vs. exported functions, and optimal KUnit integration mode).
2. Milestone v1.5 Productization (`linux-driver-agent generate drivers/xxx/foo.c`),
   eliminating any requirement for pre-authored JSONL task manifests.

Pure Python stdlib implementation so it runs cleanly on macOS, Linux, and Colab.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from src.benchmark.tasks import KUnitTask


INCLUDE_SYS_RE = re.compile(r"^\s*#\s*include\s*<([^>]+)>")
INCLUDE_LOC_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"')

EXPORT_SYMBOL_RE = re.compile(
    r"\b(EXPORT_SYMBOL(?:_GPL|_NS|_NS_GPL|_IF_KUNIT)?)\s*\(\s*([a-zA-Z_]\w*)(?:\s*,\s*\"?([a-zA-Z0-9_]+)\"?)?\s*\)"
)
MODULE_IMPORT_NS_RE = re.compile(r'\bMODULE_IMPORT_NS\s*\(\s*"?([a-zA-Z0-9_]+)"?\s*\)')
MODULE_LICENSE_RE = re.compile(r"\bMODULE_LICENSE\s*\(")
MODULE_DRIVER_MACRO_RE = re.compile(
    r"\b(module_(?:init|exit|platform_driver|i2c_driver|spi_driver|pci_driver|usb_driver|hid_driver|aux_driver)|"
    r"builtin_(?:platform_driver|i2c_driver|spi_driver)|subsys_initcall|device_initcall)\s*\("
)

# Makefile target assignment patterns (after line-continuation joining)
MK_OBJ_CONFIG_RE = re.compile(
    r"^(?:obj|lib)-\$\((CONFIG_[A-Z0-9_]+)\)\s*[:+?]?=\s*(.+)$"
)
MK_OBJ_BUILTIN_RE = re.compile(r"^(?:obj|lib)-y\s*[:+?]?=\s*(.+)$")
MK_COMPOSITE_CONFIG_RE = re.compile(
    r"^([a-zA-Z0-9_.-]+)-\$\((CONFIG_[A-Z0-9_]+)\)\s*[:+?]?=\s*(.+)$"
)
MK_COMPOSITE_Y_RE = re.compile(r"^([a-zA-Z0-9_.-]+)-(?:y|objs)\s*[:+?]?=\s*(.+)$")

# Kconfig patterns
KCONFIG_ENTRY_RE = re.compile(r"^(?:menu)?config\s+([A-Z0-9_]+)\s*$")
KCONFIG_TYPE_RE = re.compile(r"^\s+(tristate|bool|int|hex|string)(?:\s+\"(.*)\")?")
KCONFIG_DEPENDS_RE = re.compile(r"^\s+depends\s+on\s+(.+)$")
KCONFIG_SELECT_RE = re.compile(r"^\s+select\s+([A-Z0-9_]+)(?:\s+if\s+.+)?$")
KCONFIG_TOKEN_RE = re.compile(r"(!\s*)?\b([A-Z][A-Z0-9_]{1,})\b")

# Tokens in Kconfig expressions that should not be blindly forced on x86_64 QEMU
KCONFIG_SKIP_DEP_TOKENS = {
    "EXPERT",
    "COMPILE_TEST",
    "BROKEN",
    "STAGING",
    "OF",
    "ACPI",
    "ARM",
    "ARM64",
    "RISCV",
    "MIPS",
    "PPC",
    "POWERPC",
    "S390",
    "SPARC",
    "X86",
    "X86_64",
    "HAS_IOMEM",
    "HAS_IOPORT",
    "HAS_DMA",
    "MMU",
    "SMP",
    "MODULES",
    "SYSFS",
    "PROC_FS",
    "DEBUG_FS",
    "KUNIT",
}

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

SUBSYSTEM_HEADER_HINTS: List[Tuple[str, str]] = [
    ("linux/i2c.h", "i2c"),
    ("linux/spi/", "spi"),
    ("linux/regmap.h", "regmap"),
    ("linux/clk", "clk"),
    ("linux/gpio/", "gpio"),
    ("linux/pwm.h", "pwm"),
    ("linux/hid.h", "hid"),
    ("linux/input.h", "input"),
    ("linux/iio/", "iio"),
    ("drm/", "drm"),
    ("linux/thermal.h", "thermal"),
    ("linux/platform_device.h", "platform"),
    ("linux/netdevice.h", "net"),
    ("linux/phy.h", "net"),
    ("linux/ethtool.h", "net"),
    ("linux/dma-", "dma"),
    ("linux/scatterlist.h", "dma"),
    ("linux/interrupt.h", "irq"),
    ("linux/io.h", "mmio"),
    ("linux/property.h", "swnode"),
    ("linux/rtc.h", "rtc"),
    ("linux/usb/", "usb"),
    ("linux/hwmon", "hwmon"),
    ("linux/regulator/", "regulator"),
]


@dataclasses.dataclass
class FunctionSpan:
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


@dataclasses.dataclass
class KconfigSymbolInfo:
    symbol: str  # With CONFIG_ prefix
    config_type: str = ""
    prompt: str = ""
    depends_on_raw: List[str] = dataclasses.field(default_factory=list)
    depends_on_symbols: List[str] = dataclasses.field(default_factory=list)
    selects: List[str] = dataclasses.field(default_factory=list)
    source_kconfig: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class DriverAnalysis:
    target_file: str
    target_obj: str
    subsystem: str
    source_lines: int
    module_obj: Optional[str] = None
    kconfig_symbols: List[str] = dataclasses.field(default_factory=list)
    kconfig_deps: List[str] = dataclasses.field(default_factory=list)
    kconfig_details: List[KconfigSymbolInfo] = dataclasses.field(default_factory=list)
    includes_system: List[str] = dataclasses.field(default_factory=list)
    includes_local: List[str] = dataclasses.field(default_factory=list)
    module_namespaces: List[str] = dataclasses.field(default_factory=list)
    has_module_license: bool = False
    has_module_macros: bool = False
    functions: List[FunctionSpan] = dataclasses.field(default_factory=list)
    exported_functions: List[str] = dataclasses.field(default_factory=list)
    static_functions: List[str] = dataclasses.field(default_factory=list)
    recommended_integration_mode: str = "standalone"
    recommended_reason: str = ""
    subsystem_hints: List[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["kconfig_details"] = [k.to_dict() for k in self.kconfig_details]
        d["functions"] = [f.to_dict() for f in self.functions]
        return d

    def get_function_line_ranges(
        self, target_functions: Optional[List[str]] = None
    ) -> Dict[str, Tuple[int, int]]:
        """Return {fn_name: (start_line, end_line)} for requested (or all) functions."""
        wanted = set(target_functions) if target_functions else None
        out: Dict[str, Tuple[int, int]] = {}
        for fn in self.functions:
            if wanted is None or fn.name in wanted:
                out[fn.name] = (fn.start_line, fn.end_line)
        return out

    def to_kunit_task(
        self,
        task_id: Optional[str] = None,
        tier: str = "custom",
        integration_mode: Optional[str] = None,
        target_functions: Optional[List[str]] = None,
        description: str = "",
    ) -> KUnitTask:
        """Convert a static DriverAnalysis into an executable KUnitTask without a JSONL entry."""
        mode = integration_mode or self.recommended_integration_mode
        if target_functions is not None:
            chosen_fns = list(target_functions)
        elif mode == "standalone" and self.exported_functions:
            chosen_fns = list(self.exported_functions)
        else:
            # Prefer non-trivial functions (skip pure boilerplate init/exit if other logic exists)
            non_trivial = [
                f.name
                for f in self.functions
                if not f.name.endswith(("_init", "_exit", "_module_init", "_module_exit"))
            ]
            chosen_fns = non_trivial or [f.name for f in self.functions]

        norm_stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(self.target_file).with_suffix("").as_posix()).strip("_")
        tid = task_id or f"gen_{norm_stem}"

        kconfig_lines = [f"{sym}=y" for sym in self.kconfig_deps]
        if mode == "standalone" and "CONFIG_KUNIT_AGENT_SLOT=y" not in kconfig_lines:
            kconfig_lines.append("CONFIG_KUNIT_AGENT_SLOT=y")

        return KUnitTask(
            task_id=tid,
            tier=tier,
            subsystem=self.subsystem,
            target_file=self.target_file,
            target_obj=self.target_obj,
            source_lines=self.source_lines,
            headers=list(self.includes_system[:12]),
            target_functions=chosen_fns[:20],
            integration_mode=mode,
            kconfig_deps=kconfig_lines,
            module_import_ns=list(self.module_namespaces),
            has_upstream_kunit=False,
            upstream_test_file=None,
            description=description or f"Auto-analyzed Linux driver target `{self.target_file}` ({mode} mode).",
            mock_hint=", ".join(self.subsystem_hints) if self.subsystem_hints else "",
            requires_static_access=(mode == "in_file_include"),
        )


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


def _parse_func_header_from_buffer(buf_lines: List[Tuple[int, str]]) -> Optional[Tuple[str, int, bool, str]]:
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

    # Check tail after `)` (only allow qualifiers/attributes like `__acquires(...)`, `__releases(...)`, `noinline`)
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


def _join_makefile_continuations(text: str) -> List[str]:
    """Join backslash-continued lines in a Linux Kbuild Makefile."""
    logical: List[str] = []
    buf = ""
    for raw in text.splitlines():
        # Strip `#` comments
        if "#" in raw:
            raw = raw.split("#", 1)[0]
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            buf += stripped
            if buf.strip():
                logical.append(buf.strip())
            buf = ""
    if buf.strip():
        logical.append(buf.strip())
    return logical


def resolve_makefile_kconfig(
    makefile_path: Path, target_obj_name: str
) -> Tuple[List[str], Optional[str]]:
    """Find CONFIG_* symbols and optional parent composite module object for `target_obj_name`."""
    if not makefile_path.exists():
        return [], None

    lines = _join_makefile_continuations(
        makefile_path.read_text(encoding="utf-8", errors="replace")
    )

    direct_configs: List[str] = []
    composite_parents: Dict[str, List[Tuple[str, Optional[str]]]] = {}
    # map: member_obj -> [(parent_mod_obj, optional_extra_config)]
    obj_to_configs: Dict[str, List[str]] = {}

    for line in lines:
        m = MK_OBJ_CONFIG_RE.match(line)
        if m:
            cfg, rhs = m.group(1), m.group(2)
            for tok in rhs.split():
                if tok.endswith(".o"):
                    obj_to_configs.setdefault(tok, []).append(cfg)
            continue

        m = MK_OBJ_BUILTIN_RE.match(line)
        if m:
            for tok in m.group(1).split():
                if tok.endswith(".o"):
                    obj_to_configs.setdefault(tok, [])
            continue

        m = MK_COMPOSITE_CONFIG_RE.match(line)
        if m:
            mod_stem, cfg, rhs = m.group(1), m.group(2), m.group(3)
            if mod_stem in ("obj", "lib", "ccflags", "cflags", "asflags", "ldflags"):
                continue
            mod_obj = f"{mod_stem}.o"
            for tok in rhs.split():
                if tok.endswith(".o"):
                    composite_parents.setdefault(tok, []).append((mod_obj, cfg))
            continue

        m = MK_COMPOSITE_Y_RE.match(line)
        if m:
            mod_stem, rhs = m.group(1), m.group(2)
            if mod_stem in ("obj", "lib", "ccflags", "cflags", "asflags", "ldflags"):
                continue
            mod_obj = f"{mod_stem}.o"
            for tok in rhs.split():
                if tok.endswith(".o"):
                    composite_parents.setdefault(tok, []).append((mod_obj, None))

    if target_obj_name in obj_to_configs:
        direct_configs.extend(obj_to_configs[target_obj_name])

    parent_mod: Optional[str] = None
    if target_obj_name in composite_parents:
        for mod_obj, extra_cfg in composite_parents[target_obj_name]:
            if parent_mod is None:
                parent_mod = mod_obj
            if extra_cfg and extra_cfg not in direct_configs:
                direct_configs.append(extra_cfg)
            for p_cfg in obj_to_configs.get(mod_obj, []):
                if p_cfg not in direct_configs:
                    direct_configs.append(p_cfg)

    deduped = list(dict.fromkeys(direct_configs))
    return deduped, parent_mod


def _extract_positive_kconfig_symbols(expr: str) -> List[str]:
    """Extract positive Kconfig dependency symbols from a `depends on` expression.

    For OR expressions (`A || B`), picks the first non-skipped positive branch to avoid
    over-constraining unrelated options; skips negated tokens (`!FOO`) and arch guards.
    """
    out: List[str] = []
    # Split top-level `&&` clauses
    for clause in expr.split("&&"):
        clause = clause.strip()
        if not clause:
            continue
        # For `A || B`, choose only the first usable positive token if any
        if "||" in clause:
            for branch in clause.split("||"):
                b_tokens = [
                    m.group(2)
                    for m in KCONFIG_TOKEN_RE.finditer(branch)
                    if not m.group(1) and m.group(2) not in KCONFIG_SKIP_DEP_TOKENS
                ]
                if b_tokens:
                    for tok in b_tokens:
                        sym = f"CONFIG_{tok}" if not tok.startswith("CONFIG_") else tok
                        if sym not in out:
                            out.append(sym)
                    break
            continue

        for m in KCONFIG_TOKEN_RE.finditer(clause):
            neg, tok = m.group(1), m.group(2)
            if neg or tok in KCONFIG_SKIP_DEP_TOKENS:
                continue
            sym = f"CONFIG_{tok}" if not tok.startswith("CONFIG_") else tok
            if sym not in out:
                out.append(sym)
    return out


def parse_kconfig_file(kconfig_path: Path, kernel_dir: Path) -> Dict[str, KconfigSymbolInfo]:
    """Parse `config`/`menuconfig` entries from a single Kconfig file."""
    if not kconfig_path.exists():
        return {}
    rel_kconfig = str(kconfig_path.resolve().relative_to(kernel_dir.resolve())).replace("\\", "/")
    entries: Dict[str, KconfigSymbolInfo] = {}
    current: Optional[KconfigSymbolInfo] = None
    in_help = False
    help_indent = 0

    lines = kconfig_path.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        # Join backslash continuation lines inside Kconfig expressions
        while raw.rstrip().endswith("\\") and i + 1 < len(lines):
            i += 1
            raw = raw.rstrip()[:-1] + " " + lines[i].strip()
        i += 1

        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if in_help:
            indent = len(raw.expandtabs(8)) - len(raw.expandtabs(8).lstrip(" "))
            if indent > help_indent:
                continue
            in_help = False

        m = KCONFIG_ENTRY_RE.match(raw)
        if m:
            sym = f"CONFIG_{m.group(1)}"
            current = KconfigSymbolInfo(symbol=sym, source_kconfig=rel_kconfig)
            entries[sym] = current
            continue

        if current is None:
            continue

        if re.match(r"^\s+help\s*$", raw) or re.match(r"^\s+---help---\s*$", raw):
            in_help = True
            help_indent = len(raw.expandtabs(8)) - len(raw.expandtabs(8).lstrip(" "))
            continue

        if not raw[0].isspace():
            # Top-level keyword (e.g., endmenu, endif, source) ends current symbol
            current = None
            continue

        tm = KCONFIG_TYPE_RE.match(raw)
        if tm and not current.config_type:
            current.config_type = tm.group(1)
            current.prompt = (tm.group(2) or "").strip()
            continue

        dm = KCONFIG_DEPENDS_RE.match(raw)
        if dm:
            expr = dm.group(1).strip()
            current.depends_on_raw.append(expr)
            for dep in _extract_positive_kconfig_symbols(expr):
                if dep not in current.depends_on_symbols:
                    current.depends_on_symbols.append(dep)
            continue

        sm = KCONFIG_SELECT_RE.match(raw)
        if sm:
            sel = f"CONFIG_{sm.group(1)}"
            if sel not in current.selects:
                current.selects.append(sel)

    return entries


def _collect_nearby_kconfigs(kernel_dir: Path, target_dir: Path) -> Dict[str, KconfigSymbolInfo]:
    """Parse Kconfig files from target_dir walking up to kernel_dir (capped cleanly)."""
    merged: Dict[str, KconfigSymbolInfo] = {}
    cur = target_dir.resolve()
    root = kernel_dir.resolve()
    visited: Set[Path] = set()
    while True:
        kc = cur / "Kconfig"
        if kc.exists() and kc not in visited:
            visited.add(kc)
            for sym, info in parse_kconfig_file(kc, root).items():
                merged.setdefault(sym, info)
        if cur == root or cur.parent == cur:
            break
        cur = cur.parent
    return merged


def _resolve_kconfig_chain(
    root_symbols: List[str],
    catalog: Dict[str, KconfigSymbolInfo],
    max_depth: int = 4,
) -> Tuple[List[str], List[KconfigSymbolInfo]]:
    """Topologically resolve Kconfig dependency chain (parents before children)."""
    ordered_deps: List[str] = []
    details: List[KconfigSymbolInfo] = []
    visited: Set[str] = set()

    def _visit(sym: str, depth: int) -> None:
        if sym in visited or depth > max_depth:
            return
        visited.add(sym)
        info = catalog.get(sym)
        if info is not None:
            for dep in info.depends_on_symbols:
                _visit(dep, depth + 1)
            details.append(info)
        if sym not in ordered_deps:
            ordered_deps.append(sym)

    for sym in root_symbols:
        _visit(sym, 0)

    return ordered_deps, details


def _infer_subsystem_label(rel_target: str) -> str:
    parts = Path(rel_target).parts
    if len(parts) >= 4 and parts[0] == "drivers" and parts[1] in ("gpu", "base", "media", "net", "usb"):
        return "/".join(parts[:3])
    if len(parts) >= 3:
        return "/".join(parts[:2])
    if len(parts) == 2:
        return parts[0] if parts[1].endswith(".c") else "/".join(parts[:2])
    return parts[0] if parts else "kernel"


def _detect_subsystem_hints(includes_system: Iterable[str], source_text: str) -> List[str]:
    hints: List[str] = []
    for inc in includes_system:
        for pat, hint in SUBSYSTEM_HEADER_HINTS:
            if pat in inc and hint not in hints:
                hints.append(hint)
    if ("readl(" in source_text or "writel(" in source_text or "ioread" in source_text) and "mmio" not in hints:
        hints.append("mmio")
    if ("devm_" in source_text) and "devres" not in hints:
        hints.append("devres")
    return hints


def analyze_driver_file(
    kernel_dir: Path | str,
    target_file: str,
    target_functions: Optional[List[str]] = None,
) -> DriverAnalysis:
    """Statically analyze any Linux kernel driver C file under `kernel_dir`."""
    kdir = Path(kernel_dir).resolve()
    rel = target_file.strip().replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    rel = rel.lstrip("/")
    full_path = (kdir / rel).resolve()
    try:
        full_path.relative_to(kdir)
    except ValueError as exc:
        raise ValueError(f"Target file '{target_file}' escapes kernel_dir '{kdir}'.") from exc
    if not full_path.exists() or not full_path.is_file():
        raise FileNotFoundError(f"Driver source file not found: {full_path}")

    source_text = full_path.read_text(encoding="utf-8", errors="replace")
    lines = source_text.splitlines()
    obj_rel = str(Path(rel).with_suffix(".o")).replace("\\", "/")

    includes_system: List[str] = []
    includes_local: List[str] = []
    for line in lines:
        ms = INCLUDE_SYS_RE.match(line)
        if ms:
            hdr = ms.group(1).strip()
            if hdr not in includes_system:
                includes_system.append(hdr)
            continue
        ml = INCLUDE_LOC_RE.match(line)
        if ml:
            hdr = ml.group(1).strip()
            if hdr not in includes_local:
                includes_local.append(hdr)

    functions = extract_c_functions(source_text)
    exported_fns = [f.name for f in functions if f.is_exported]
    static_fns = [f.name for f in functions if f.is_static]

    namespaces: List[str] = []
    for f in functions:
        if f.export_ns and f.export_ns not in namespaces:
            namespaces.append(f.export_ns)
    for m in MODULE_IMPORT_NS_RE.finditer(source_text):
        ns = m.group(1)
        if ns not in namespaces:
            namespaces.append(ns)

    has_license = bool(MODULE_LICENSE_RE.search(source_text))
    has_mod_macros = bool(MODULE_DRIVER_MACRO_RE.search(source_text))

    # Makefile & Kconfig resolution
    makefile_path = full_path.parent / "Makefile"
    kconfig_syms, parent_mod_obj = resolve_makefile_kconfig(makefile_path, Path(obj_rel).name)
    kconfig_catalog = _collect_nearby_kconfigs(kdir, full_path.parent)
    kconfig_deps, kconfig_details = _resolve_kconfig_chain(kconfig_syms, kconfig_catalog)

    # Integration mode recommendation:
    # - standalone when all targeted (or majority of) functions are exported;
    # - in_file_include when driver logic is predominantly static (or targeted functions are static).
    fn_by_name = {f.name: f for f in functions}
    if target_functions:
        has_static_target = any(
            (fn_by_name[t].is_static if t in fn_by_name else False) for t in target_functions
        )
        all_exported_target = all(
            (fn_by_name[t].is_exported or not fn_by_name[t].is_static)
            for t in target_functions
            if t in fn_by_name
        )
        if has_static_target or not all_exported_target:
            rec_mode = "in_file_include"
            rec_reason = (
                "Target function list includes static/internal driver functions; "
                "in_file_include grants direct access without modifying function signatures."
            )
        else:
            rec_mode = "standalone"
            rec_reason = "All requested target functions are non-static/exported."
    else:
        non_static_fns = [f for f in functions if not f.is_static]
        if exported_fns and len(exported_fns) >= max(1, len(functions) // 2):
            rec_mode = "standalone"
            rec_reason = (
                f"Driver exports {len(exported_fns)}/{len(functions)} functions; "
                "standalone KUnit slot tests public APIs cleanly."
            )
        elif non_static_fns and not static_fns:
            rec_mode = "standalone"
            rec_reason = "All functions are non-static; standalone slot can link directly."
        else:
            rec_mode = "in_file_include"
            rec_reason = (
                f"Driver contains {len(static_fns)} static functions ({len(exported_fns)} exported); "
                "in_file_include enables testing internal probe/register/state-machine logic."
            )

    module_obj_rel = (
        str(Path(rel).parent / parent_mod_obj).replace("\\", "/") if parent_mod_obj else None
    )

    return DriverAnalysis(
        target_file=rel,
        target_obj=obj_rel,
        subsystem=_infer_subsystem_label(rel),
        source_lines=len(lines),
        module_obj=module_obj_rel,
        kconfig_symbols=kconfig_syms,
        kconfig_deps=kconfig_deps,
        kconfig_details=kconfig_details,
        includes_system=includes_system,
        includes_local=includes_local,
        module_namespaces=namespaces,
        has_module_license=has_license,
        has_module_macros=has_mod_macros,
        functions=functions,
        exported_functions=exported_fns,
        static_functions=static_fns,
        recommended_integration_mode=rec_mode,
        recommended_reason=rec_reason,
        subsystem_hints=_detect_subsystem_hints(includes_system, source_text),
    )
