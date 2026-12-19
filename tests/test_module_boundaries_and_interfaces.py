"""Unit tests for S5A: shared core datatypes, narrow execution interfaces, and module boundaries.

Verifies:
1. Exact object identity (`is`), field order, defaults, and serialization roundtrips
   between canonical `src.core` types and legacy re-export paths.
2. AST-level import boundary enforcement across all `src/**/*.py` (covering top-level,
   function-body/nested, TYPE_CHECKING, and relative imports), with zero undocumented
   reverse dependencies, zero hidden lazy imports, and an acyclic module graph.
3. Standalone subprocess importability for every `src` module, plus pure Mock runs
   through `src.agent.runner` / `src.tools.toolbox` without loading `src.benchmark`,
   cloud SDKs, network, or compiler subprocesses.
4. Outer-layer executor binding for `(task, code) -> EvalResult` (normal / upstream,
   with `collect_coverage=True, subtract_boot_baseline=True`) vs
   `(task, code, target_path) -> EvalResult` (mutation / regression, with
   `collect_coverage=False, subtract_boot_baseline=False`), plus checkpoint identity parity.
5. Backward compatibility for direct legacy calls to `run_baseline_on_task`,
   `run_agent_on_task`, `KernelToolBox`, and CLI subcommands.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]


def _module_name_for_path(py_path: Path, repo_root: Path = REPO_ROOT) -> str:
    rel = py_path.relative_to(repo_root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative_import(current_module: str, is_pkg_init: bool, level: int, module: Optional[str]) -> str:
    """Resolve a relative Python import (`from .x import y`) to an absolute dotted module."""
    pkg_parts = current_module.split(".") if is_pkg_init else current_module.split(".")[:-1]
    up = level - 1
    if up > len(pkg_parts):
        base: List[str] = []
    else:
        base = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
    if module:
        return ".".join(base + module.split("."))
    return ".".join(base)


def _collect_all_src_imports(
    py_path: Path, repo_root: Path = REPO_ROOT
) -> List[Tuple[int, str, str]]:
    """Return all `src.*` imports (line_no, scope, target_module) across top-level and nested code."""
    cur_mod = _module_name_for_path(py_path, repo_root=repo_root)
    is_pkg_init = py_path.name == "__init__.py"
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=py_path.as_posix())
    found: List[Tuple[int, str, str]] = []

    def _visit(node: ast.AST, scope: str = "top") -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nxt_scope = f"{scope}.{node.name}" if scope != "top" else node.name
            for child in ast.iter_child_nodes(node):
                _visit(child, nxt_scope)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "src" or alias.name.startswith("src."):
                    found.append((node.lineno, scope, alias.name))
            return
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                resolved = _resolve_relative_import(cur_mod, is_pkg_init, node.level, node.module)
                if resolved == "src" or resolved.startswith("src."):
                    if not node.module:
                        for alias in node.names:
                            sub = f"{resolved}.{alias.name}" if resolved else alias.name
                            found.append((node.lineno, scope, sub))
                    else:
                        found.append((node.lineno, scope, resolved))
            elif node.module and (node.module == "src" or node.module.startswith("src.")):
                if node.module in ("src", "src.benchmark", "src.agent", "src.tools", "src.core", "src.kernel", "src.evaluation", "src.prompts", "src.llm"):
                    for alias in node.names:
                        if alias.name == "*":
                            found.append((node.lineno, scope, node.module))
                        else:
                            cand_file = repo_root / Path(*node.module.split(".")) / f"{alias.name}.py"
                            cand_pkg = repo_root / Path(*node.module.split(".")) / alias.name / "__init__.py"
                            if cand_file.exists() or cand_pkg.exists():
                                found.append((node.lineno, scope, f"{node.module}.{alias.name}"))
                            else:
                                found.append((node.lineno, scope, node.module))
                else:
                    found.append((node.lineno, scope, node.module))
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, scope)

    for stmt in tree.body:
        _visit(stmt, "top")
    return found


def _matches_prefix(mod: str, prefixes: Set[str]) -> bool:
    return any(mod == p or mod.startswith(p + ".") for p in prefixes)


SAMPLE_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
#include <linux/errno.h>

static int sample_check_val(int x)
{
\tif (x < 0)
\t\treturn -EINVAL;
\tif (x <= 10)
\t\treturn 0;
\tif (x == 42)
\t\treturn 1;
\treturn 2;
}
"""


class TestS5ASharedCoreTypesAndIdentity(unittest.TestCase):
    def test_shared_types_preserve_identity_fields_defaults_and_roundtrip(self) -> None:
        import src.core as core_pkg
        from src.core import (
            EvalResult as CoreEvalResult,
            EvaluatorFn as CoreEvaluatorFn,
            KUnitTask as CoreKUnitTask,
            MutantEvalFn as CoreMutantEvalFn,
            MutationProbeFn,
            MutationProbeResult as CoreMutationProbeResult,
            RegressionEvalFn as CoreRegressionEvalFn,
            TargetPathEvaluatorFn as CoreTargetPathEvaluatorFn,
            UpstreamEvalFn as CoreUpstreamEvalFn,
            VALID_COVERAGE_STATUSES as CoreCovStatuses,
            VALID_EXECUTION_STATUSES as CoreExecStatuses,
            VALID_OUTCOME_REASONS as CoreReasons,
            VALID_TEST_STATUSES as CoreTestStatuses,
        )
        from src.benchmark.evaluate_kunit import (
            EvalResult as BenchEvalResult,
            VALID_COVERAGE_STATUSES as BenchCovStatuses,
            VALID_EXECUTION_STATUSES as BenchExecStatuses,
            VALID_OUTCOME_REASONS as BenchReasons,
            VALID_TEST_STATUSES as BenchTestStatuses,
        )
        from src.benchmark.mutation_eval import (
            MutantEvalFn as BenchMutantEvalFn,
            MutationProbeResult as BenchMutationProbeResult,
        )
        from src.benchmark.regression_eval import RegressionEvalFn as BenchRegressionEvalFn
        from src.benchmark.tasks import KUnitTask as BenchKUnitTask
        from src.benchmark.upstream_eval import UpstreamEvalFn as BenchUpstreamEvalFn
        from src.evaluation.scoring import SCORING_RULES_VERSION
        from src.tools.kernel_tools import EvaluatorFn as ToolsEvaluatorFn
        from src.tools.toolbox import EvaluatorFn as ToolboxEvaluatorFn

        # Exact object identity across all new and legacy import paths
        self.assertIs(CoreKUnitTask, BenchKUnitTask)
        self.assertIs(CoreEvalResult, BenchEvalResult)
        self.assertIs(CoreMutationProbeResult, BenchMutationProbeResult)
        self.assertIs(CoreExecStatuses, BenchExecStatuses)
        self.assertIs(CoreTestStatuses, BenchTestStatuses)
        self.assertIs(CoreReasons, BenchReasons)
        self.assertIs(CoreCovStatuses, BenchCovStatuses)
        self.assertIs(CoreEvaluatorFn, ToolsEvaluatorFn)
        self.assertIs(CoreEvaluatorFn, ToolboxEvaluatorFn)
        self.assertIs(CoreEvaluatorFn, CoreUpstreamEvalFn)
        self.assertIs(CoreUpstreamEvalFn, BenchUpstreamEvalFn)
        self.assertIs(CoreTargetPathEvaluatorFn, CoreMutantEvalFn)
        self.assertIs(CoreMutantEvalFn, BenchMutantEvalFn)
        self.assertIs(CoreTargetPathEvaluatorFn, CoreRegressionEvalFn)
        self.assertIs(CoreRegressionEvalFn, BenchRegressionEvalFn)
        self.assertIsNotNone(MutationProbeFn)
        self.assertTrue(hasattr(core_pkg, "KUnitTask"))

        # Exact field ordering for KUnitTask and EvalResult
        self.assertEqual(
            [f.name for f in dataclasses.fields(CoreKUnitTask)],
            [
                "task_id",
                "tier",
                "subsystem",
                "target_file",
                "target_obj",
                "source_lines",
                "headers",
                "target_functions",
                "integration_mode",
                "kconfig_deps",
                "module_import_ns",
                "has_upstream_kunit",
                "upstream_test_file",
                "description",
                "mock_hint",
                "split",
                "regression_fix_commit",
                "requires_static_access",
            ],
        )
        eval_fields = [f.name for f in dataclasses.fields(CoreEvalResult)]
        self.assertEqual(
            eval_fields[:10],
            [
                "task_id",
                "target_file",
                "compiled",
                "kunit_passed",
                "tests_run",
                "tests_passed",
                "tests_failed",
                "tests_skipped",
                "kernel_panic",
                "sanitizer_error",
            ],
        )
        self.assertEqual(
            eval_fields[-12:],
            [
                "execution_status",
                "test_status",
                "outcome_reason",
                "coverage_status",
                "qemu_timed_out",
                "qemu_returncode",
                "tests_planned",
                "suites_planned",
                "suites_completed",
                "ktap_completed",
                "incomplete_suites",
                "plan_mismatches",
            ],
        )

        # Serialization & guardrail roundtrip
        task = CoreKUnitTask.from_dict(
            {
                "task_id": "s5a_sample",
                "tier": "easy",
                "subsystem": "drivers/sample",
                "target_file": "drivers/sample/drv.c",
                "target_obj": "drivers/sample/drv.o",
                "source_lines": 15,
                "headers": ["linux/errno.h"],
                "target_functions": ["sample_check_val"],
                "integration_mode": "in_file_include",
            }
        )
        self.assertTrue(task.requires_static_access)
        self.assertEqual(task.split, "test")

        ev = CoreEvalResult(
            task_id=task.task_id,
            target_file=task.target_file,
            compiled=True,
            kunit_passed=True,
            tests_run=2,
            tests_passed=2,
            execution_status="completed",
            test_status="passed",
            outcome_reason="passed",
            coverage_status="available",
            ktap_completed=True,
        )
        self.assertTrue(ev.is_verified_pass)
        reloaded = CoreEvalResult.from_dict(json.loads(json.dumps(ev.to_dict())))
        self.assertEqual(reloaded, ev)
        self.assertTrue(reloaded.is_verified_pass)

        # Unrecognized status still blocked from deserializing as passing
        bad_loaded = CoreEvalResult.from_dict(
            {
                "task_id": "t",
                "target_file": "drivers/x.c",
                "compiled": True,
                "kunit_passed": True,
                "execution_status": "corrupted_status",
            }
        )
        self.assertFalse(bad_loaded.kunit_passed)
        self.assertFalse(bad_loaded.is_verified_pass)

        # MutationProbeResult default scoring version matches scoring module
        probe = CoreMutationProbeResult(task_id="t")
        self.assertEqual(probe.scoring_rules_version, SCORING_RULES_VERSION)
        self.assertEqual(probe.to_dict()["task_id"], "t")


class TestS5AASTImportBoundariesAndSubprocessImports(unittest.TestCase):
    def test_ast_import_boundaries_and_acyclic_module_graph(self) -> None:
        src_files = sorted((REPO_ROOT / "src").rglob("*.py"))
        self.assertTrue(
            (REPO_ROOT / "src" / "core" / "types.py").exists(),
            "src/core/types.py must exist for shared core datatypes",
        )
        self.assertTrue(
            (REPO_ROOT / "src" / "agent" / "runner.py").exists(),
            "src/agent/runner.py must exist as pure injected Agent runner",
        )
        self.assertTrue(
            (REPO_ROOT / "src" / "tools" / "toolbox.py").exists(),
            "src/tools/toolbox.py must exist as pure injected WorkspaceToolBox",
        )
        self.assertTrue(
            (REPO_ROOT / "src" / "benchmark" / "executors.py").exists(),
            "src/benchmark/executors.py must exist for outer executor binding",
        )

        # Explicitly documented exceptions (must NOT hide undocumented lazy imports)
        documented_legacy_shell_exceptions: Dict[str, Set[str]] = {
            # Legacy compatibility shells assemble default real executors when omitted by direct callers
            "src/agent/loop.py": {"src.benchmark.adapters"},
            "src/tools/kernel_tools.py": {"src.benchmark.adapters"},
        }

        all_graph: Dict[str, Set[str]] = {}
        known_modules: Set[str] = {_module_name_for_path(p) for p in src_files}

        for py_path in src_files:
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            cur_mod = _module_name_for_path(py_path)
            imports = _collect_all_src_imports(py_path)
            all_graph[cur_mod] = set()
            for _, _, target in imports:
                if target in known_modules and target != cur_mod:
                    all_graph[cur_mod].add(target)

            # 1. src/core/* must import ZERO internal src.* modules (except relative re-export in __init__)
            if rel.startswith("src/core/"):
                for lineno, scope, target in imports:
                    if rel == "src/core/__init__.py" and target == "src.core.types":
                        continue
                    self.fail(f"{rel}:{lineno} ({scope}) must not import upper/internal module '{target}'")

            # 2. src/llm/* must not import upper layers (benchmark, agent, tools, kernel, evaluation, prompts, cli)
            if rel.startswith("src/llm/"):
                forbidden = {"src.benchmark", "src.agent", "src.tools", "src.kernel", "src.evaluation", "src.prompts", "src.cli"}
                for lineno, scope, target in imports:
                    self.assertFalse(
                        _matches_prefix(target, forbidden),
                        f"{rel}:{lineno} ({scope}) violates llm boundary: '{target}'",
                    )

            # 2b. src/kernel/* must not import upper layers
            if rel.startswith("src/kernel/"):
                forbidden = {"src.agent", "src.tools", "src.prompts", "src.evaluation", "src.benchmark", "src.cli"}
                for lineno, scope, target in imports:
                    self.assertFalse(
                        _matches_prefix(target, forbidden),
                        f"{rel}:{lineno} ({scope}) violates kernel boundary: '{target}'",
                    )

            # 3. src/evaluation/* must not import upper layers or benchmark entrypoints
            if rel.startswith("src/evaluation/"):
                forbidden = {"src.agent", "src.tools", "src.prompts", "src.kernel", "src.benchmark", "src.cli"}
                for lineno, scope, target in imports:
                    self.assertFalse(
                        _matches_prefix(target, forbidden),
                        f"{rel}:{lineno} ({scope}) violates evaluation boundary: '{target}'",
                    )

            # 4. src/prompts/* must not import benchmark, agent, tools, kernel, evaluation, cli
            if rel.startswith("src/prompts/"):
                forbidden = {"src.benchmark", "src.agent", "src.tools", "src.kernel", "src.evaluation", "src.cli"}
                for lineno, scope, target in imports:
                    self.assertFalse(
                        _matches_prefix(target, forbidden),
                        f"{rel}:{lineno} ({scope}) violates prompts boundary: '{target}'",
                    )

            # 5. src/tools/driver_analyzer.py depends only on src.core and pure src.kernel.analysis
            if rel == "src/tools/driver_analyzer.py":
                forbidden = {"src.benchmark", "src.agent", "src.evaluation", "src.prompts", "src.cli"}
                for lineno, scope, target in imports:
                    if target == "src.kernel.analysis":
                        continue
                    self.assertFalse(
                        _matches_prefix(target, forbidden | {"src.kernel"}),
                        f"{rel}:{lineno} ({scope}) violates driver_analyzer boundary: '{target}'",
                    )

            # 6. src/tools/toolbox.py (new pure toolbox) must NEVER import benchmark, kernel, cli, or legacy loop
            if rel == "src/tools/toolbox.py":
                forbidden = {
                    "src.benchmark",
                    "src.kernel",
                    "src.cli",
                    "src.agent.loop",
                    "src.agent.runner",
                    "src.agent.llm_client",
                    "src.tools.kernel_tools",
                }
                for lineno, scope, target in imports:
                    self.assertFalse(
                        _matches_prefix(target, forbidden),
                        f"{rel}:{lineno} ({scope}) violates pure toolbox boundary: '{target}'",
                    )

            # 7. Pure src/agent/* modules (everything except documented legacy shell loop.py)
            if rel.startswith("src/agent/") and rel != "src/agent/loop.py":
                forbidden = {"src.benchmark", "src.kernel", "src.cli", "src.agent.loop", "src.tools.kernel_tools"}
                if rel not in ("src/agent/runner.py", "src/agent/llm_client.py"):
                    forbidden |= {"src.tools", "src.prompts", "src.agent.runner", "src.llm"}
                for lineno, scope, target in imports:
                    self.assertFalse(
                        _matches_prefix(target, forbidden),
                        f"{rel}:{lineno} ({scope}) violates agent boundary: '{target}'",
                    )

            # 8. Legacy shells: ONLY explicitly documented adapter exception allowed from benchmark
            if rel in ("src/agent/loop.py", "src/tools/kernel_tools.py"):
                allowed = documented_legacy_shell_exceptions[rel]
                for lineno, scope, target in imports:
                    if target == "src.benchmark" or target.startswith("src.benchmark."):
                        self.assertIn(
                            target,
                            allowed,
                            f"Legacy shell {rel}:{lineno} ({scope}) imported unexpected benchmark module '{target}'",
                        )
                    self.assertFalse(
                        target.startswith("src.kernel") or target == "src.cli",
                        f"Legacy shell {rel}:{lineno} ({scope}) must not import '{target}'",
                    )

            # 9. New/outer benchmark modules must NOT depend on legacy shells or hide lazy agent imports
            if rel.startswith("src/benchmark/"):
                legacy_shells = {"src.agent.loop", "src.tools.kernel_tools", "src.agent.llm_client"}
                for lineno, scope, target in imports:
                    self.assertFalse(
                        _matches_prefix(target, legacy_shells),
                        f"{rel}:{lineno} ({scope}) must not depend on legacy shell '{target}'",
                    )
                    if scope != "top":
                        allowed = documented_legacy_shell_exceptions.get(rel, set())
                        self.assertIn(
                            target,
                            allowed,
                            f"Undocumented function-local lazy import in {rel}:{lineno} ({scope}): '{target}'",
                        )

        # 10. Verify zero circular imports across the entire src module graph (DFS cycle detection)
        visiting: Set[str] = set()
        visited: Set[str] = set()
        cycles: List[List[str]] = []

        def _dfs(mod: str, path: List[str]) -> None:
            visiting.add(mod)
            for dep in sorted(all_graph.get(mod, ())):
                if dep in visiting:
                    idx = path.index(dep)
                    cycles.append(path[idx:] + [dep])
                elif dep not in visited:
                    _dfs(dep, path + [dep])
            visiting.remove(mod)
            visited.add(mod)

        for mod in sorted(all_graph):
            if mod not in visited:
                _dfs(mod, [mod])
        self.assertEqual(cycles, [], f"Circular module imports detected: {cycles}")

    def test_every_src_module_imports_standalone_in_fresh_subprocess(self) -> None:
        src_files = sorted((REPO_ROOT / "src").rglob("*.py"))
        modules = sorted({_module_name_for_path(p) for p in src_files})
        self.assertIn("src.core.types", modules)
        self.assertIn("src.agent.runner", modules)
        self.assertIn("src.tools.toolbox", modules)
        self.assertIn("src.benchmark.executors", modules)
        self.assertIn("src.benchmark.adapters", modules)

        for mod in modules:
            with self.subTest(module=mod):
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", f"import {mod}"],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=20,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Standalone import of '{mod}' failed (rc={proc.returncode}): {proc.stderr}",
                )

    def test_pure_mock_agent_and_baseline_do_not_load_benchmark_cloud_sdks_or_compile(self) -> None:
        code = r"""
import sys, tempfile
from pathlib import Path
from unittest.mock import patch

baseline_modules = set(sys.modules)

from src.core import EvalResult, KUnitTask, MutationProbeResult
from src.agent.llm_client import MockLLMClient
from src.agent.runner import run_agent_task, run_baseline_task

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    kdir = root / "linux"
    (kdir / "drivers" / "sample").mkdir(parents=True)
    (kdir / "drivers" / "sample" / "drv.c").write_text("int sample_fn(int x) { return x > 0 ? 1 : -1; }\n", encoding="utf-8")
    task = KUnitTask(
        task_id="pure_mock_task",
        tier="easy",
        subsystem="drivers/sample",
        target_file="drivers/sample/drv.c",
        target_obj="drivers/sample/drv.o",
        source_lines=1,
        headers=[],
        target_functions=["sample_fn"],
    )

    def fake_eval(t: KUnitTask, c: str) -> EvalResult:
        return EvalResult(
            task_id=t.task_id,
            target_file=t.target_file,
            compiled=True,
            kunit_passed=True,
            tests_run=1,
            tests_passed=1,
            line_coverage_pct=100.0,
            lines_covered=1,
            lines_total=1,
            execution_status="completed",
            test_status="passed",
            outcome_reason="passed",
            coverage_status="available",
            ktap_completed=True,
        )

    probe_calls = []
    def fake_probe(t: KUnitTask, c: str, *, covered_lines=None, max_mutants=3, control_eval=None) -> MutationProbeResult:
        probe_calls.append((t.task_id, max_mutants))
        return MutationProbeResult(
            task_id=t.task_id,
            mutants_generated=1,
            mutants_tested=1,
            mutants_killed=1,
            mutants_survived=0,
            mutants_valid=1,
            dev_mutation_score_pct=100.0,
            score_status="ok",
        )

    with patch("subprocess.run", side_effect=AssertionError("subprocess.run must not be called")), \
            patch("urllib.request.urlopen", side_effect=AssertionError("network must not be accessed")), \
            patch("socket.create_connection", side_effect=AssertionError("socket must not be opened")):
        b_res = run_baseline_task(
            task=task,
            llm=MockLLMClient(["```c\n#include <kunit/test.h>\nkunit_test_suite(s);\n```"]),
            kernel_dir=kdir,
            output_test_path=root / "base.c",
            evaluator_fn=fake_eval,
        )
        assert b_res.eval_result.kunit_passed

        a_res = run_agent_task(
            task=task,
            llm=MockLLMClient([
                '{"action":"write_and_run_test","args":{}}\n```c\n#include <kunit/test.h>\nkunit_test_suite(s);\n```',
                '{"action":"probe_mutants","args":{"max_mutants":2}}',
                '{"action":"finish","args":{"summary":"ok"}}',
            ]),
            kernel_dir=kdir,
            output_test_path=root / "agent.c",
            evaluator_fn=fake_eval,
            mutation_guided=True,
            max_mutation_probes=1,
            mutation_probe_mutants=2,
            mutation_probe_fn=fake_probe,
            verbose=False,
        )
        assert a_res.eval_result.kunit_passed
        assert a_res.mutation_probes_used == 1
        assert probe_calls == [("pure_mock_task", 2)]

    newly_loaded = set(sys.modules) - baseline_modules
    forbidden_loaded = sorted(
        m for m in newly_loaded
        if m == "src.benchmark"
        or m.startswith("src.benchmark.")
        or m == "src.kernel"
        or m.startswith("src.kernel.")
        or m == "google.genai"
        or m.startswith("google.genai.")
        or m == "google.colab"
        or m.startswith("google.colab.")
        or m in ("openai", "anthropic", "httpx", "requests")
    )
    assert not forbidden_loaded, f"Unexpected modules loaded during pure Mock run: {forbidden_loaded}"
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Pure mock isolation failed: {proc.stderr}")

    def test_ast_import_scanner_catches_relative_and_nested_imports(self) -> None:
        # Verify our relative-import resolver and nested-body walker work accurately
        self.assertEqual(
            _resolve_relative_import("src.agent.policy", False, 2, "benchmark.tasks"),
            "src.benchmark.tasks",
        )
        self.assertEqual(
            _resolve_relative_import("src.benchmark.evaluate_kunit", False, 1, "tasks"),
            "src.benchmark.tasks",
        )
        self.assertEqual(
            _resolve_relative_import("src.core", True, 1, "types"),
            "src.core.types",
        )

        # Synthetic source with nested function-body and relative imports
        sample = (
            "def hidden():\n"
            "    from ..benchmark.evaluate_kunit import evaluate_candidate\n"
            "    if True:\n"
            "        from . import loop\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            fake_mod = fake_root / "src" / "agent" / "synthetic_check.py"
            fake_mod.parent.mkdir(parents=True)
            fake_mod.write_text(sample, encoding="utf-8")
            imps = _collect_all_src_imports(fake_mod, repo_root=fake_root)
        targets = {(scope, target) for _, scope, target in imps}
        self.assertIn(("hidden", "src.benchmark.evaluate_kunit"), targets)
        self.assertIn(("hidden", "src.agent.loop"), targets)


class TestS5ABoundExecutorsCoverageFlagsAndLegacyCompat(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        (self.kernel_dir / "drivers" / "sample").mkdir(parents=True)
        (self.kernel_dir / "include" / "linux").mkdir(parents=True)
        self.build_dir.mkdir(parents=True)
        (self.kernel_dir / "drivers" / "sample" / "drv.c").write_text(
            SAMPLE_DRIVER_C, encoding="utf-8"
        )
        (self.kernel_dir / "drivers" / "sample" / "drv_test.c").write_text(
            "#include <kunit/test.h>\n/* upstream */\nkunit_test_suite(s);\n",
            encoding="utf-8",
        )
        self.task = self._make_task()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_task(self):
        from src.core import KUnitTask

        return KUnitTask(
            task_id="s5a_drv",
            tier="easy",
            subsystem="drivers/sample",
            target_file="drivers/sample/drv.c",
            target_obj="drivers/sample/drv.o",
            source_lines=len(SAMPLE_DRIVER_C.splitlines()),
            headers=[],
            target_functions=["sample_check_val"],
            integration_mode="in_file_include",
            has_upstream_kunit=True,
            upstream_test_file="drivers/sample/drv_test.c",
        )

    def _ok_eval(self, task_id: str = "s5a_drv", target_file: str = "drivers/sample/drv.c"):
        from src.core import EvalResult

        return EvalResult(
            task_id=task_id,
            target_file=target_file,
            compiled=True,
            kunit_passed=True,
            tests_run=2,
            tests_passed=2,
            line_coverage_pct=92.0,
            lines_covered=11,
            lines_total=12,
            covered_lines=[5, 6, 7, 8, 9, 10, 11],
            execution_status="completed",
            test_status="passed",
            outcome_reason="passed",
            coverage_status="available",
            ktap_completed=True,
        )

    def test_outer_bound_executors_enforce_scenario_coverage_and_baseline_flags(self) -> None:
        from src.benchmark.checkpoints import extract_workspace_identity
        from src.benchmark.executors import (
            BoundCandidateEvaluator,
            BoundTargetPathEvaluator,
            bind_candidate_evaluator,
            bind_target_path_evaluator,
        )
        from src.benchmark.mutation_eval import evaluate_task_mutations, probe_dev_mutants
        from src.benchmark.regression_eval import RegressionCase, evaluate_real_bug_regression
        from src.benchmark.run_experiment import run_benchmark_experiment
        from src.benchmark.upstream_eval import evaluate_upstream_human_baseline
        from src.agent.llm_client import MockLLMClient

        recorded: List[Dict[str, Any]] = []

        def fake_evaluate_candidate(**kwargs: Any):
            recorded.append(dict(kwargs))
            return self._ok_eval(kwargs["task"].task_id, kwargs["task"].target_file)

        # 1. BoundCandidateEvaluator: 2-arg (task, code), collect_coverage=True, subtract_boot_baseline=True
        cand_eval = bind_candidate_evaluator(
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            jobs=3,
            timeout_sec=77,
        )
        self.assertIsInstance(cand_eval, BoundCandidateEvaluator)
        self.assertTrue(cand_eval.is_real_kunit_executor)
        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", side_effect=fake_evaluate_candidate):
            ev = cand_eval(self.task, "/* c */")
        self.assertTrue(ev.kunit_passed)
        self.assertEqual(recorded[-1]["jobs"], 3)
        self.assertEqual(recorded[-1]["timeout_sec"], 77)
        self.assertTrue(recorded[-1]["collect_coverage"])
        self.assertTrue(recorded[-1]["subtract_boot_baseline"])

        # Checkpoint identity treats real bound executor identically to evaluator_fn=None
        id_none, nr_none = extract_workspace_identity(
            self.task, self.kernel_dir, self.build_dir, evaluator_fn=None, timeout_sec=77
        )
        id_bound, nr_bound = extract_workspace_identity(
            self.task, self.kernel_dir, self.build_dir, evaluator_fn=cand_eval, timeout_sec=77
        )
        self.assertEqual(id_none, id_bound)
        self.assertEqual(nr_none, nr_bound)
        self.assertEqual(id_bound["environment_mode"], "production")
        self.assertEqual(id_bound["evaluator"]["kind"], "real_kunit")

        # 2. BoundTargetPathEvaluator: 3-arg (task, code, target_path), collect_coverage=False, subtract_boot_baseline=False
        tp_eval = bind_target_path_evaluator(
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            jobs=2,
            timeout_sec=44,
        )
        self.assertIsInstance(tp_eval, BoundTargetPathEvaluator)
        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", side_effect=fake_evaluate_candidate):
            tp_eval(self.task, "/* m */", self.kernel_dir / self.task.target_file)
        self.assertEqual(recorded[-1]["jobs"], 2)
        self.assertEqual(recorded[-1]["timeout_sec"], 44)
        self.assertFalse(recorded[-1]["collect_coverage"])
        self.assertFalse(recorded[-1]["subtract_boot_baseline"])

        # 3. Verify Baseline + Agent + Dev Mutation Probe via run_benchmark_experiment
        recorded.clear()
        llm = MockLLMClient(
            [
                "```c\n#include <kunit/test.h>\nkunit_test_suite(b);\n```",
                '{"action":"write_and_run_test","args":{}}\n```c\n#include <kunit/test.h>\nkunit_test_suite(a);\n```',
                '{"action":"probe_mutants","args":{"max_mutants":1}}',
                '{"action":"finish","args":{"summary":"done"}}',
            ]
        )
        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", side_effect=fake_evaluate_candidate), \
                contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                tasks=[self.task],
                llm=llm,
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_dir=self.root / "exp_flags",
                modes=["baseline", "agent"],
                max_turns=4,
                jobs=4,
                timeout_sec=85,
                resume=False,
                mutation_guided=True,
                max_mutation_probes=1,
                mutation_probe_mutants=1,
            )
        # Call 0 = baseline (cov=True, sub=True), Call 1 = agent (cov=True, sub=True), Call 2 = dev mutant probe (cov=False, sub=False, timeout=min(85,60)=60)
        self.assertEqual(len(recorded), 3)
        for idx in (0, 1):
            self.assertTrue(recorded[idx]["collect_coverage"])
            self.assertTrue(recorded[idx]["subtract_boot_baseline"])
            self.assertEqual(recorded[idx]["jobs"], 4)
            self.assertEqual(recorded[idx]["timeout_sec"], 85)
        self.assertFalse(recorded[2]["collect_coverage"])
        self.assertFalse(recorded[2]["subtract_boot_baseline"])
        self.assertEqual(recorded[2]["jobs"], 4)
        self.assertEqual(recorded[2]["timeout_sec"], 60)

        # 4. Verify Upstream Human reference evaluation binds cov=True, sub=True
        recorded.clear()
        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", side_effect=fake_evaluate_candidate), \
                contextlib.redirect_stdout(io.StringIO()):
            evaluate_upstream_human_baseline(
                tasks=[self.task],
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_dir=self.root / "up_flags",
                jobs=5,
                timeout_sec=88,
                resume=False,
            )
        self.assertEqual(len(recorded), 1)
        self.assertTrue(recorded[0]["collect_coverage"])
        self.assertTrue(recorded[0]["subtract_boot_baseline"])
        self.assertEqual(recorded[0]["jobs"], 5)
        self.assertEqual(recorded[0]["timeout_sec"], 88)

        # 5. Verify Mutation (probe_dev_mutants + evaluate_task_mutations) bind cov=False, sub=False
        recorded.clear()
        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", side_effect=fake_evaluate_candidate):
            probe_dev_mutants(
                task=self.task,
                test_code="/* test */",
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                max_mutants=1,
                jobs=3,
                timeout_sec=45,
            )
            evaluate_task_mutations(
                task=self.task,
                suite_codes={"s": "/* test */"},
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                max_mutants=1,
                jobs=3,
                timeout_sec=40,
                partition="heldout",
            )
        self.assertGreaterEqual(len(recorded), 2)
        for call in recorded:
            self.assertFalse(call["collect_coverage"])
            self.assertFalse(call["subtract_boot_baseline"])

        # 6. Verify Regression binds cov=False, sub=False
        recorded.clear()
        patch_file = self.root / "fix.patch"
        patch_file.write_text("--- a/drivers/sample/drv.c\n+++ b/drivers/sample/drv.c\n", encoding="utf-8")
        reg_case = RegressionCase(
            regression_id="reg_1",
            task_id=self.task.task_id,
            tier="easy",
            subsystem="drivers/sample",
            target_file=self.task.target_file,
            integration_mode=self.task.integration_mode,
            commit_sha="deadbeef",
            full_commit_sha="deadbeef" * 5,
            subject="sample fix",
            fixes_tag="Fixes: 1234",
            patch_file=str(patch_file),
        )
        fake_patch_ok = subprocess.CompletedProcess(args=["patch"], returncode=0, stdout="patching file drv.c\n")
        with patch("src.benchmark.regression_eval.subprocess.run", return_value=fake_patch_ok), \
                patch("src.benchmark.evaluate_kunit.evaluate_candidate", side_effect=fake_evaluate_candidate):
            evaluate_real_bug_regression(
                case=reg_case,
                task=self.task,
                test_code="/* test */",
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                jobs=2,
                timeout_sec=55,
            )
        self.assertEqual(len(recorded), 2)
        for call in recorded:
            self.assertFalse(call["collect_coverage"])
            self.assertFalse(call["subtract_boot_baseline"])
            self.assertEqual(call["jobs"], 2)
            self.assertEqual(call["timeout_sec"], 55)

    def test_legacy_direct_calls_assemble_default_executors_via_adapter(self) -> None:
        from src.agent.llm_client import MockLLMClient
        from src.agent.loop import run_agent_on_task, run_baseline_on_task
        from src.tools.kernel_tools import KernelToolBox
        from src.tools.toolbox import WorkspaceToolBox

        recorded: List[Dict[str, Any]] = []

        def fake_eval_cand(**kwargs: Any):
            recorded.append(dict(kwargs))
            return self._ok_eval(kwargs["task"].task_id, kwargs["task"].target_file)

        # Direct KernelToolBox (subclass of WorkspaceToolBox) without explicit evaluator_fn / mutation_probe_fn
        tb = KernelToolBox(
            task=self.task,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            candidate_test_path=self.root / "tb_cand.c",
            jobs=2,
            timeout_sec=70,
            enable_mutation_probe=True,
            max_mutation_probes=1,
            mutation_probe_mutants=1,
        )
        self.assertIsInstance(tb, WorkspaceToolBox)
        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", side_effect=fake_eval_cand):
            tb.dispatch("write_and_run_test", {"code": "#include <kunit/test.h>\nkunit_test_suite(s);"})
            tb.dispatch("probe_mutants", {"max_mutants": 1})
        self.assertEqual(len(recorded), 2)
        self.assertTrue(recorded[0]["collect_coverage"])
        self.assertTrue(recorded[0]["subtract_boot_baseline"])
        self.assertFalse(recorded[1]["collect_coverage"])
        self.assertFalse(recorded[1]["subtract_boot_baseline"])

        # Direct run_baseline_on_task & run_agent_on_task without evaluator_fn
        recorded.clear()
        with patch("src.benchmark.evaluate_kunit.evaluate_candidate", side_effect=fake_eval_cand):
            b_res = run_baseline_on_task(
                task=self.task,
                llm=MockLLMClient(["```c\n#include <kunit/test.h>\nkunit_test_suite(b);\n```"]),
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_test_path=self.root / "legacy_base.c",
                jobs=2,
                timeout_sec=65,
            )
            a_res = run_agent_on_task(
                task=self.task,
                llm=MockLLMClient([
                    '{"action":"write_and_run_test","args":{}}\n```c\n#include <kunit/test.h>\nkunit_test_suite(a);\n```',
                    '{"action":"finish","args":{"summary":"ok"}}',
                ]),
                kernel_dir=self.kernel_dir,
                build_dir=self.build_dir,
                output_test_path=self.root / "legacy_agent.c",
                max_turns=3,
                jobs=2,
                timeout_sec=65,
                verbose=False,
            )
        self.assertTrue(b_res.eval_result.kunit_passed)
        self.assertTrue(a_res.eval_result.kunit_passed)
        self.assertEqual(len(recorded), 2)
        for call in recorded:
            self.assertTrue(call["collect_coverage"])
            self.assertTrue(call["subtract_boot_baseline"])
            self.assertEqual(call["timeout_sec"], 65)

    def test_pure_runner_and_toolbox_require_injected_executors_without_benchmark_fallback(self) -> None:
        from src.agent.llm_client import MockLLMClient
        from src.agent.runner import run_agent_task, run_baseline_task
        from src.tools.toolbox import WorkspaceToolBox

        tb = WorkspaceToolBox(
            task=self.task,
            kernel_dir=self.kernel_dir,
            candidate_test_path=self.root / "pure_tb.c",
            evaluator_fn=None,
            enable_mutation_probe=True,
            mutation_probe_fn=None,
        )
        tb.write_test_file("#include <kunit/test.h>\nkunit_test_suite(s);")
        with self.assertRaisesRegex(RuntimeError, "injected evaluator_fn"):
            tb.run_kunit_and_parse()

        tb_no_prober = WorkspaceToolBox(
            task=self.task,
            kernel_dir=self.kernel_dir,
            candidate_test_path=self.root / "pure_tb2.c",
            evaluator_fn=lambda t, c: self._ok_eval(t.task_id, t.target_file),
            enable_mutation_probe=True,
            max_mutation_probes=1,
            mutation_probe_mutants=1,
            mutation_probe_fn=None,
        )
        tb_no_prober.dispatch("write_and_run_test", {"code": "#include <kunit/test.h>\nkunit_test_suite(s);"})
        with self.assertRaisesRegex(RuntimeError, "injected mutation_probe_fn"):
            tb_no_prober.dispatch("probe_mutants", {"max_mutants": 1})
        self.assertEqual(tb_no_prober.mutation_probe_count, 0)

        with self.assertRaisesRegex(ValueError, "evaluator_fn is required"):
            run_baseline_task(
                task=self.task,
                llm=MockLLMClient(["```c\n/* x */\n```"]),
                kernel_dir=self.kernel_dir,
                output_test_path=self.root / "b.c",
                evaluator_fn=None,  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "evaluator_fn is required"):
            run_agent_task(
                task=self.task,
                llm=MockLLMClient([]),
                kernel_dir=self.kernel_dir,
                output_test_path=self.root / "a.c",
                evaluator_fn=None,  # type: ignore[arg-type]
            )

    def test_cli_entrypoints_bind_and_inject_executors_per_scenario(self) -> None:
        from src import cli
        from src.agent.llm_client import MockLLMClient
        from src.benchmark.adapters import (
            BoundCandidateEvaluator,
            BoundDevMutationProber,
            BoundTargetPathEvaluator,
        )

        tasks_path = self.root / "tasks.jsonl"
        tasks_path.write_text(
            json.dumps(
                {
                    "task_id": self.task.task_id,
                    "tier": self.task.tier,
                    "subsystem": self.task.subsystem,
                    "target_file": self.task.target_file,
                    "target_obj": self.task.target_obj,
                    "source_lines": self.task.source_lines,
                    "headers": self.task.headers,
                    "target_functions": self.task.target_functions,
                    "integration_mode": self.task.integration_mode,
                    "has_upstream_kunit": True,
                    "upstream_test_file": self.task.upstream_test_file,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        suite_dir = self.root / "suite_a"
        suite_dir.mkdir()
        (suite_dir / f"{self.task.task_id}_test.c").write_text("/* t */\n", encoding="utf-8")
        reg_path = self.root / "regs.jsonl"
        reg_path.write_text(
            json.dumps(
                {
                    "regression_id": "reg_cli",
                    "task_id": self.task.task_id,
                    "tier": self.task.tier,
                    "subsystem": self.task.subsystem,
                    "target_file": self.task.target_file,
                    "integration_mode": self.task.integration_mode,
                    "commit_sha": "abc1234",
                    "full_commit_sha": "abc1234" * 5,
                    "subject": "fix",
                    "fixes_tag": "Fixes: 0000",
                    "patch_file": "dummy.patch",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        # 1. `cli run` binds BoundCandidateEvaluator (cov=True, sub=True) + BoundDevMutationProber
        seen_run: Dict[str, Any] = {}

        def fake_run_exp(**kwargs: Any) -> Dict[str, Any]:
            seen_run.update(kwargs)
            return {}

        with patch("src.benchmark.run_experiment.create_llm_client", return_value=MockLLMClient([])), \
                patch("src.benchmark.run_experiment.run_benchmark_experiment", side_effect=fake_run_exp):
            rc = cli.main(
                [
                    "run",
                    "--kernel-dir", str(self.kernel_dir),
                    "--build-dir", str(self.build_dir),
                    "--output-dir", str(self.root / "out_run"),
                    "--tasks", str(tasks_path),
                    "--task-ids", self.task.task_id,
                    "--jobs", "3",
                    "--timeout", "82",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIsInstance(seen_run["evaluator_fn"], BoundCandidateEvaluator)
        self.assertTrue(seen_run["evaluator_fn"].collect_coverage)
        self.assertTrue(seen_run["evaluator_fn"].subtract_boot_baseline)
        self.assertEqual(seen_run["evaluator_fn"].jobs, 3)
        self.assertEqual(seen_run["evaluator_fn"].timeout_sec, 82)
        self.assertIsInstance(seen_run["mutation_probe_fn"], BoundDevMutationProber)
        self.assertEqual(seen_run["mutation_probe_fn"].timeout_sec, 60)

        # 2. `cli upstream-eval` binds BoundCandidateEvaluator (cov=True, sub=True)
        seen_up: Dict[str, Any] = {}

        def fake_up(**kwargs: Any) -> Dict[str, Any]:
            seen_up.update(kwargs)
            return {"summary": {}}

        with patch("src.benchmark.upstream_eval.evaluate_upstream_human_baseline", side_effect=fake_up), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = cli.main(
                [
                    "upstream-eval",
                    "--kernel-dir", str(self.kernel_dir),
                    "--build-dir", str(self.build_dir),
                    "--output-dir", str(self.root / "out_up"),
                    "--tasks", str(tasks_path),
                    "--jobs", "2",
                    "--timeout", "75",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIsInstance(seen_up["evaluator_fn"], BoundCandidateEvaluator)
        self.assertTrue(seen_up["evaluator_fn"].collect_coverage)
        self.assertTrue(seen_up["evaluator_fn"].subtract_boot_baseline)

        # 3. `cli mutate` binds BoundTargetPathEvaluator (cov=False, sub=False)
        seen_mut: Dict[str, Any] = {}

        def fake_mut(**kwargs: Any) -> Dict[str, Any]:
            seen_mut.update(kwargs)
            return {}

        with patch("src.benchmark.mutation_eval.run_mutation_benchmark", side_effect=fake_mut):
            rc = cli.main(
                [
                    "mutate",
                    "--kernel-dir", str(self.kernel_dir),
                    "--build-dir", str(self.build_dir),
                    "--output-dir", str(self.root / "out_mut"),
                    "--tasks", str(tasks_path),
                    "--suite", f"s={suite_dir}",
                    "--partition", "heldout",
                    "--timeout", "42",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIsInstance(seen_mut["evaluator_fn"], BoundTargetPathEvaluator)
        self.assertFalse(seen_mut["evaluator_fn"].collect_coverage)
        self.assertFalse(seen_mut["evaluator_fn"].subtract_boot_baseline)
        self.assertEqual(seen_mut["evaluator_fn"].timeout_sec, 42)

        # 4. `cli regress` binds BoundTargetPathEvaluator (cov=False, sub=False)
        seen_reg: Dict[str, Any] = {}

        def fake_reg(**kwargs: Any) -> Dict[str, Any]:
            seen_reg.update(kwargs)
            return {"summary": {}}

        with patch("src.benchmark.regression_eval.run_regression_benchmark", side_effect=fake_reg), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = cli.main(
                [
                    "regress",
                    "--kernel-dir", str(self.kernel_dir),
                    "--build-dir", str(self.build_dir),
                    "--output-dir", str(self.root / "out_reg"),
                    "--tasks", str(tasks_path),
                    "--regressions", str(reg_path),
                    "--suite", f"s={suite_dir}",
                    "--timeout", "51",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIsInstance(seen_reg["evaluator_fn"], BoundTargetPathEvaluator)
        self.assertFalse(seen_reg["evaluator_fn"].collect_coverage)
        self.assertFalse(seen_reg["evaluator_fn"].subtract_boot_baseline)
        self.assertEqual(seen_reg["evaluator_fn"].timeout_sec, 51)


if __name__ == "__main__":
    unittest.main()
