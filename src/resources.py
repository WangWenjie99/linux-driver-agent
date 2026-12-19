"""Packaged public resource resolution via `importlib.resources` (S6B).

Provides a single source of truth for default public datasets, kunitconfig
files, and upstream Linux 6.12.y regression patches:
- In a source repository checkout (or Colab copytree), resolves directly to the
  repository files under `datasets/` and `configs/`.
- In an installed wheel outside the repository, resolves to the packaged files
  bundled via `setuptools` `package-dir` mapping (`src._bundled_tasks`,
  `src._bundled_configs`, `src._bundled_regressions`) using `importlib.resources`
  without maintaining duplicate copies of truth.
- Explicit user-provided external paths are always respected as-is.
"""

from __future__ import annotations

import atexit
import contextlib
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]

_RESOURCE_EXIT_STACK = contextlib.ExitStack()
atexit.register(_RESOURCE_EXIT_STACK.close)

_EXACT_RESOURCE_MAP: Dict[str, Tuple[str, str]] = {
    "datasets/tasks/phase1_kunit_tasks.jsonl": (
        "src._bundled_tasks",
        "phase1_kunit_tasks.jsonl",
    ),
    "datasets/tasks/driver_kunit_bench_v2.jsonl": (
        "src._bundled_tasks",
        "driver_kunit_bench_v2.jsonl",
    ),
    "datasets/tasks/real_bug_regressions_6_12.jsonl": (
        "src._bundled_tasks",
        "real_bug_regressions_6_12.jsonl",
    ),
    "configs/phase1_base.kunitconfig": (
        "src._bundled_configs",
        "phase1_base.kunitconfig",
    ),
    "configs/v1_1_bench2.kunitconfig": (
        "src._bundled_configs",
        "v1_1_bench2.kunitconfig",
    ),
}

_PREFIX_RESOURCE_MAP: Tuple[Tuple[str, str], ...] = (
    ("datasets/tasks/", "src._bundled_tasks"),
    ("configs/", "src._bundled_configs"),
    ("datasets/regressions_6_12/", "src._bundled_regressions"),
)


def _lookup_package_target(rel_path: str) -> Optional[Tuple[str, str]]:
    norm = rel_path.replace("\\", "/").lstrip("./")
    if norm in _EXACT_RESOURCE_MAP:
        return _EXACT_RESOURCE_MAP[norm]
    for prefix, pkg_name in _PREFIX_RESOURCE_MAP:
        if norm.startswith(prefix):
            tail = norm[len(prefix) :]
            if tail and "/" not in tail:
                return pkg_name, tail
    return None


def _materialize_package_resource(pkg_name: str, filename: str) -> Optional[Path]:
    try:
        traversable = importlib_resources.files(pkg_name).joinpath(filename)
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        return None
    if not traversable.is_file():
        return None
    # Keep extracted path alive for the duration of the process if loaded from a zip archive.
    real_path = _RESOURCE_EXIT_STACK.enter_context(importlib_resources.as_file(traversable))
    return Path(real_path)


def resolve_default_resource(rel_path: str, *, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve a default public resource from repo checkout or installed package resources."""
    repo_candidate = Path(repo_root) / rel_path
    if repo_candidate.is_file():
        return repo_candidate

    target = _lookup_package_target(rel_path)
    if target is not None:
        bundled = _materialize_package_resource(*target)
        if bundled is not None and bundled.is_file():
            return bundled

    return repo_candidate


def resolve_resource_path(
    path: Path | str,
    *,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Resolve an explicit user path or fall back to bundled default resources when relative."""
    p = Path(path)
    if p.exists():
        return p
    if not p.is_absolute():
        candidate = resolve_default_resource(p.as_posix(), repo_root=repo_root)
        if candidate.is_file():
            return candidate
    return p


@contextlib.contextmanager
def open_resource_path(
    path: Path | str,
    *,
    repo_root: Path = REPO_ROOT,
) -> Iterator[Path]:
    """Context manager yielding a valid filesystem Path for a user or packaged resource."""
    p = Path(path)
    if p.exists():
        yield p
        return
    if not p.is_absolute():
        repo_candidate = Path(repo_root) / p
        if repo_candidate.is_file():
            yield repo_candidate
            return
        target = _lookup_package_target(p.as_posix())
        if target is not None:
            try:
                traversable = importlib_resources.files(target[0]).joinpath(target[1])
            except (ModuleNotFoundError, FileNotFoundError, TypeError):
                traversable = None
            if traversable is not None and traversable.is_file():
                with importlib_resources.as_file(traversable) as extracted:
                    yield Path(extracted)
                    return
    yield p


def default_phase1_tasks_path() -> Path:
    return resolve_default_resource("datasets/tasks/phase1_kunit_tasks.jsonl")


def default_bench2_tasks_path() -> Path:
    return resolve_default_resource("datasets/tasks/driver_kunit_bench_v2.jsonl")


def default_regressions_path() -> Path:
    return resolve_default_resource("datasets/tasks/real_bug_regressions_6_12.jsonl")


def default_phase1_base_config_path() -> Path:
    return resolve_default_resource("configs/phase1_base.kunitconfig")


def default_bench2_config_path() -> Path:
    return resolve_default_resource("configs/v1_1_bench2.kunitconfig")
