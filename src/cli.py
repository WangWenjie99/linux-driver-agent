"""Unified CLI entrypoint for Linux-Driver-Agent.

Examples:
  linux-driver-agent list-tasks
  linux-driver-agent prepare --kernel-dir /content/work/linux-6.12 --build-dir /content/work/.kunit_p1
  linux-driver-agent evaluate --task-id p1_easy_rtc_lib --test-file my_test.c --kernel-dir ... --build-dir ...
  linux-driver-agent run --backend deepseek --tier all --kernel-dir ... --build-dir ... --output-dir ...
  linux-driver-agent mutate --kernel-dir ... --build-dir ... --output-dir ... --suite v3=...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from src.benchmark import (
    evaluate_kunit,
    mutation_eval,
    regression_eval,
    run_experiment,
    upstream_eval,
)
from src.tools.driver_analyzer import analyze_driver_file

HELP_TEXT = """usage: linux-driver-agent <command> [args...]

Autonomous Linux 6.12 kernel driver KUnit test-generation & mutation-testing Agent.

commands:
  list-tasks     List benchmark driver tasks (Easy / Medium / Hard)
  analyze        Statically analyze any Linux driver .c file (Kconfig, Makefile, static/exported fns)
  prepare        One-time Linux 6.12 x86_64 KUnit + gcov + BusyBox initramfs (+ optional KASAN/UBSAN)
  evaluate       Incrementally compile & run one candidate KUnit C test in QEMU
  smoke-test     Run built-in golden KUnit smoke test on drivers/rtc/lib.c
  run            Run Baseline vs ReAct Agent KUnit benchmark (with checkpoint resume)
  mutate         Run driver Mutation Testing to measure real bug-catch rate
  regress        Verify KUnit suites against real upstream Linux 6.12.y Fixes bug regressions
  upstream-eval  Evaluate Linux 6.12 human-written upstream KUnit tests as reference upper bound

Run `linux-driver-agent <command> --help` for command-specific flags.
"""


def build_analyze_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="linux-driver-agent analyze",
        description="Statically analyze any Linux driver .c file for KUnit integration.",
    )
    parser.add_argument("target_file", help="Relative driver path inside kernel-dir (e.g. drivers/hwmon/tmp102.c)")
    parser.add_argument("--kernel-dir", required=True, help="Path to unpacked Linux kernel source tree")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit full JSON analysis")
    return parser


def parse_cli_args(argv: List[str]) -> tuple[str, argparse.Namespace]:
    """Independently parse any `linux-driver-agent <command> [args...]` invocation without executing it."""
    if not argv:
        raise ValueError("Empty CLI arguments")
    cmd, rest = argv[0], argv[1:]
    if cmd == "analyze":
        return cmd, build_analyze_parser().parse_args(rest)
    if cmd in ("list-tasks", "prepare", "evaluate", "smoke-test"):
        return cmd, evaluate_kunit.build_parser().parse_args([cmd] + rest)
    if cmd == "run":
        return cmd, run_experiment.build_parser().parse_args(rest)
    if cmd == "mutate":
        return cmd, mutation_eval.build_parser().parse_args(rest)
    if cmd == "regress":
        return cmd, regression_eval.build_parser().parse_args(rest)
    if cmd == "upstream-eval":
        return cmd, upstream_eval.build_parser().parse_args(rest)
    raise ValueError(f"Unknown command: '{cmd}'")


def _run_analyze_cli(argv: List[str]) -> int:
    parser = build_analyze_parser()
    args = parser.parse_args(argv)

    analysis = analyze_driver_file(Path(args.kernel_dir), args.target_file)
    if args.as_json:
        print(json.dumps(analysis.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print(f"Driver:           {analysis.target_file} ({analysis.source_lines} lines)")
    print(f"Subsystem:        {analysis.subsystem}")
    print(f"Target object:    {analysis.target_obj}" + (f" (module: {analysis.module_obj})" if analysis.module_obj else ""))
    print(f"Kconfig symbols:  {', '.join(analysis.kconfig_symbols) or '(none/built-in)'}")
    print(f"Kconfig deps:     {', '.join(analysis.kconfig_deps) or '(none)'}")
    print(f"Namespaces:       {', '.join(analysis.module_namespaces) or '(none)'}")
    print(f"Functions:        {len(analysis.functions)} total ({len(analysis.exported_functions)} exported, {len(analysis.static_functions)} static)")
    print(f"Subsystem hints:  {', '.join(analysis.subsystem_hints) or '(generic)'}")
    print(f"Recommended mode: {analysis.recommended_integration_mode} — {analysis.recommended_reason}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(HELP_TEXT.strip())
        return 0

    cmd, rest = args[0], args[1:]
    if cmd == "analyze":
        return _run_analyze_cli(rest)
    if cmd in ("list-tasks", "prepare", "evaluate", "smoke-test"):
        return evaluate_kunit.main([cmd] + rest)
    if cmd == "run":
        return run_experiment.main(rest)
    if cmd == "mutate":
        return mutation_eval.main(rest)
    if cmd == "regress":
        return regression_eval.main(rest)
    if cmd == "upstream-eval":
        return upstream_eval.main(rest)

    print(f"Unknown command: '{cmd}'\n", file=sys.stderr)
    print(HELP_TEXT.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
