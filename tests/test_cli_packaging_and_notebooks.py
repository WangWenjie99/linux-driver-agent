"""Offline unit tests for S6B: CLI argument parsing, Notebook command integrity, bundled resources & packaging.

Covers:
1. README CLI examples (fixing `prepare --kunitconfig` -> `--base-config`, preserving internal `kunit.py --kunitconfig`).
2. All 6 Colab Notebooks JSON/cell validity + parsing all 4 subprocess commands in
   `notebooks/06_v1_2_bench2_agent_v4_full.ipynb` through real argument parsers without executing.
3. Bundled single-source public resources (16 Phase-1 tasks, 40 Bench-2.0 tasks, 2 kunitconfigs,
   11 real Linux 6.12.y regression cases + 11 patches) and explicit external user path overrides.
4. Legacy `src.benchmark.*` module entrypoints, `--help`, invalid command exit codes, and
   `pyproject.toml` metadata (`name = "linux-driver-agent"`, `src.cli:main`).
"""

from __future__ import annotations

import ast
import json
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src import cli
from src.benchmark import (
    evaluate_kunit,
    mutation_eval,
    regression_eval,
    run_experiment,
    upstream_eval,
)
from src.benchmark.tasks import DEFAULT_TASKS_PATH, load_tasks
from src.resources import (
    default_bench2_config_path,
    default_bench2_tasks_path,
    default_phase1_base_config_path,
    default_phase1_tasks_path,
    default_regressions_path,
    resolve_resource_path,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_readme_cli_invocations(readme_text: str) -> list[list[str]]:
    """Extract all `linux-driver-agent ...` commands from bash blocks in README.md."""
    commands: list[list[str]] = []
    in_bash = False
    buf = ""
    for raw in readme_text.splitlines():
        s = raw.strip()
        if s.startswith("```bash"):
            in_bash = True
            buf = ""
            continue
        if s.startswith("```") and in_bash:
            in_bash = False
            buf = ""
            continue
        if not in_bash:
            continue
        if not buf and not s.startswith("linux-driver-agent "):
            continue
        if s.endswith("\\"):
            buf += s[:-1] + " "
        else:
            buf += s
            tokens = shlex.split(buf)
            if tokens and tokens[0] == "linux-driver-agent":
                commands.append(tokens[1:])
            buf = ""
    return commands


def _extract_notebook_cmd_lists(cell_source: str) -> list[list[str]]:
    """Statically parse `cmd = [...]` string lists from a Notebook cell via AST (never executes!)."""
    tree = ast.parse(cell_source)
    # Resolve simple string constants like TIER_TO_RUN = 'all'
    str_vars: dict[str, str] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            str_vars[node.targets[0].id] = node.value.value

    cmds: list[list[str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "cmd"
            and isinstance(node.value, ast.List)
        ):
            parts: list[str] = []
            for elt in node.value.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    parts.append(elt.value)
                elif isinstance(elt, ast.Name) and elt.id in str_vars:
                    parts.append(str_vars[elt.id])
                else:
                    raise AssertionError(f"Unsupported AST element in cmd list: {ast.dump(elt)}")
            cmds.append(parts)
    return cmds


class TestS6BCLIPackagingAndNotebooks(unittest.TestCase):
    def test_readme_cli_examples_parse_and_prepare_uses_base_config(self) -> None:
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn(
            "--kunitconfig configs/v1_1_bench2.kunitconfig",
            readme_text,
            "README prepare example must use --base-config, not --kunitconfig",
        )
        self.assertIn("--base-config configs/v1_1_bench2.kunitconfig", readme_text)

        # Internal Linux kunit.py invocation still uses --kunitconfig=
        builder_text = (REPO_ROOT / "src" / "kernel" / "builder.py").read_text(encoding="utf-8")
        self.assertIn("--kunitconfig={effective_cfg_path}", builder_text)

        invocations = _extract_readme_cli_invocations(readme_text)
        self.assertGreaterEqual(len(invocations), 5)
        chinese_readme = (REPO_ROOT / "README_CN.md").read_text(encoding="utf-8")
        self.assertEqual(
            _extract_readme_cli_invocations(chinese_readme),
            invocations,
            "Both READMEs should demonstrate the same CLI commands and arguments",
        )

        seen_cmds: set[str] = set()
        for argv in invocations:
            cmd, ns = cli.parse_cli_args(argv)
            seen_cmds.add(cmd)
            if cmd == "prepare":
                self.assertEqual(ns.base_config, "configs/v1_1_bench2.kunitconfig")
                self.assertEqual(ns.tasks, "datasets/tasks/driver_kunit_bench_v2.jsonl")
            elif cmd == "run":
                self.assertEqual(ns.tasks, "datasets/tasks/driver_kunit_bench_v2.jsonl")
                self.assertTrue(ns.mutation_guided)
            elif cmd == "mutate":
                self.assertEqual(ns.tasks, "datasets/tasks/driver_kunit_bench_v2.jsonl")
                self.assertEqual(ns.partition, "heldout")

        self.assertTrue({"list-tasks", "analyze", "prepare", "run", "mutate"}.issubset(seen_cmds))

        # Verify invalid --kunitconfig on prepare is rejected by parser
        with self.assertRaises(SystemExit) as ctx:
            evaluate_kunit.build_parser().parse_args(
                ["prepare", "--kernel-dir", "/tmp/k", "--build-dir", "/tmp/b", "--kunitconfig", "x"]
            )
        self.assertEqual(ctx.exception.code, 2)

        # Verify default task/config paths for each CLI command
        self.assertEqual(len(load_tasks(evaluate_kunit.DEFAULT_TASKS_PATH)), 16)
        self.assertEqual(len(load_tasks(upstream_eval.DEFAULT_BENCH2_PATH)), 40)
        self.assertEqual(len(load_tasks(regression_eval.DEFAULT_BENCH2_PATH)), 40)
        self.assertEqual(len(regression_eval.load_regression_cases(regression_eval.DEFAULT_REGRESSIONS_PATH)), 11)

    def test_all_six_notebooks_and_v1_2_subprocess_commands_parse_cleanly(self) -> None:
        nb_files = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(nb_files), 6, f"Expected 6 notebooks, got {[p.name for p in nb_files]}")

        all_imported_src_modules: set[str] = set()
        for nb_path in nb_files:
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertIn("cells", data)
            self.assertGreater(len(data["cells"]), 0)
            for cell in data["cells"]:
                if cell.get("cell_type") == "code":
                    src_text = "".join(cell.get("source", []))
                    for m in re.finditer(r"\b(?:from|import)\s+(src(?:\.[a-zA-Z0-9_]+)+)", src_text):
                        all_imported_src_modules.add(m.group(1))

        # Confirm every src.* module imported by historical notebooks still imports cleanly
        self.assertGreater(len(all_imported_src_modules), 0)
        for mod_name in sorted(all_imported_src_modules):
            __import__(mod_name)

        # Specifically audit v1.2 full notebook (Cell 1 copy folders + Cells 2-5 subprocess commands)
        nb6 = json.loads(
            (REPO_ROOT / "notebooks" / "06_v1_2_bench2_agent_v4_full.ipynb").read_text(encoding="utf-8")
        )
        code_cells = ["".join(c.get("source", [])) for c in nb6["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 5)

        # Cell 1 copies entire `src`, `datasets`, `configs` trees into /content/work/repo
        self.assertIn("for folder in ['src', 'datasets', 'configs']:", code_cells[0])
        self.assertIn("/content/work/linux-6.12", code_cells[0])

        # Cells 2-5 define the 4 subprocess commands: upstream_eval, run_experiment, mutation_eval, regression_eval
        module_parsers = {
            "src.benchmark.upstream_eval": upstream_eval.build_parser(),
            "src.benchmark.run_experiment": run_experiment.build_parser(),
            "src.benchmark.mutation_eval": mutation_eval.build_parser(),
            "src.benchmark.regression_eval": regression_eval.build_parser(),
        }
        parsed_modules: list[str] = []
        for cell_src in code_cells[1:]:
            cmds = _extract_notebook_cmd_lists(cell_src)
            self.assertEqual(len(cmds), 1)
            cmd = cmds[0]
            self.assertEqual(cmd[:2], ["python3", "-m"])
            mod = cmd[2]
            argv = cmd[3:]
            self.assertIn(mod, module_parsers)
            ns = module_parsers[mod].parse_args(argv)
            parsed_modules.append(mod)
            if mod == "src.benchmark.run_experiment":
                self.assertEqual(ns.backend, "deepseek")
                self.assertEqual(ns.model, "deepseek-chat")
                self.assertEqual(ns.mode, "agent")
                self.assertEqual(ns.max_turns, 14)
                self.assertTrue(ns.mutation_guided)
            elif mod == "src.benchmark.mutation_eval":
                self.assertEqual(ns.partition, "heldout")
                self.assertEqual(ns.max_mutants, 5)
                self.assertEqual(len(ns.suite), 2)
            elif mod == "src.benchmark.regression_eval":
                self.assertTrue(ns.regressions.endswith("real_bug_regressions_6_12.jsonl"))
                self.assertEqual(len(ns.suite), 2)

        self.assertEqual(
            parsed_modules,
            [
                "src.benchmark.upstream_eval",
                "src.benchmark.run_experiment",
                "src.benchmark.mutation_eval",
                "src.benchmark.regression_eval",
            ],
        )

    def test_bundled_default_resources_external_overrides_and_pyproject_metadata(self) -> None:
        # 1. Default public resources readable with exact counts
        self.assertEqual(len(load_tasks(default_phase1_tasks_path())), 16)
        self.assertEqual(len(load_tasks(default_bench2_tasks_path())), 40)
        self.assertEqual(len(load_tasks("datasets/tasks/driver_kunit_bench_v2.jsonl")), 40)

        p1_cfg = default_phase1_base_config_path()
        v2_cfg = default_bench2_config_path()
        self.assertTrue(p1_cfg.is_file())
        self.assertIn("CONFIG_KUNIT=y", p1_cfg.read_text(encoding="utf-8"))
        self.assertTrue(v2_cfg.is_file())
        self.assertIn("CONFIG_KUNIT=y", v2_cfg.read_text(encoding="utf-8"))

        cases = regression_eval.load_regression_cases(default_regressions_path())
        self.assertEqual(len(cases), 11)
        for c in cases:
            pp = resolve_resource_path(c.patch_file)
            self.assertTrue(pp.is_file(), f"Missing patch: {c.patch_file}")
            self.assertIn("diff --git", pp.read_text(encoding="utf-8"))

        # 2. User-provided external paths override defaults cleanly
        with tempfile.TemporaryDirectory() as tmp:
            custom_tasks = Path(tmp) / "custom_tasks.jsonl"
            sample_line = default_phase1_tasks_path().read_text(encoding="utf-8").splitlines()[0]
            custom_tasks.write_text(sample_line + "\n", encoding="utf-8")
            loaded = load_tasks(custom_tasks)
            self.assertEqual(len(loaded), 1)

            custom_cfg = Path(tmp) / "custom.kunitconfig"
            custom_cfg.write_text("CONFIG_KUNIT=y\nCONFIG_CUSTOM_DEMO=y\n", encoding="utf-8")
            self.assertEqual(resolve_resource_path(custom_cfg), custom_cfg)

            nonexistent = Path(tmp) / "does_not_exist.jsonl"
            with self.assertRaises(FileNotFoundError):
                load_tasks(nonexistent)

        # 3. pyproject.toml preserves package identity and never bundles private paths
        pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('name = "linux-driver-agent"', pyproj)
        self.assertIn('linux-driver-agent = "src.cli:main"', pyproj)
        self.assertIn('"src._bundled_tasks" = "datasets/tasks"', pyproj)
        self.assertIn('"src._bundled_configs" = "configs"', pyproj)
        self.assertIn('"src._bundled_regressions" = "datasets/regressions_6_12"', pyproj)
        for forbidden in ("kernel_cache", "refactor-handoff", "experiments", "00_RESUME_HERE"):
            self.assertNotIn(forbidden, pyproj)

    def test_cli_help_invalid_command_and_legacy_module_entrypoints(self) -> None:
        # --help exits 0
        proc_help = subprocess.run(
            [sys.executable, "-B", "-m", "src.cli", "--help"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc_help.returncode, 0)
        self.assertIn("linux-driver-agent", proc_help.stdout)

        # Invalid command exits 2
        proc_bad = subprocess.run(
            [sys.executable, "-B", "-m", "src.cli", "definitely-unknown-cmd"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc_bad.returncode, 2)

        # Default 16 tasks & explicit 40 tasks via CLI
        proc_16 = subprocess.run(
            [sys.executable, "-B", "-m", "src.cli", "list-tasks"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc_16.returncode, 0)
        self.assertIn("Total tasks: 16", proc_16.stdout)

        proc_40 = subprocess.run(
            [sys.executable, "-B", "-m", "src.cli", "list-tasks", "--tasks", "datasets/tasks/driver_kunit_bench_v2.jsonl"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc_40.returncode, 0)
        self.assertIn("Total tasks: 40", proc_40.stdout)

        # All 5 legacy module entrypoints exit 0 on --help
        for mod in (
            "src.benchmark.evaluate_kunit",
            "src.benchmark.run_experiment",
            "src.benchmark.mutation_eval",
            "src.benchmark.upstream_eval",
            "src.benchmark.regression_eval",
        ):
            proc = subprocess.run(
                [sys.executable, "-B", "-m", mod, "--help"],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )
            self.assertEqual(proc.returncode, 0, f"{mod} --help failed: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
