"""Loader and schema helper for Phase 1 KUnit benchmark tasks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


DEFAULT_TASKS_PATH = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "tasks"
    / "phase1_kunit_tasks.jsonl"
)


@dataclass
class KUnitTask:
    task_id: str
    tier: str
    subsystem: str
    target_file: str
    target_obj: str
    source_lines: int
    headers: List[str]
    target_functions: List[str]
    integration_mode: str = "standalone"  # "standalone" | "in_file_include"
    kconfig_deps: List[str] = field(default_factory=list)
    module_import_ns: List[str] = field(default_factory=list)
    has_upstream_kunit: bool = False
    upstream_test_file: Optional[str] = None
    description: str = ""
    mock_hint: str = ""
    split: str = "test"  # "test" | "train" | "ood_test"
    regression_fix_commit: Optional[str] = None
    requires_static_access: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "KUnitTask":
        mode = data.get("integration_mode", "standalone")
        return cls(
            task_id=data["task_id"],
            tier=data["tier"],
            subsystem=data["subsystem"],
            target_file=data["target_file"],
            target_obj=data["target_obj"],
            source_lines=int(data.get("source_lines", 0)),
            headers=list(data.get("headers", [])),
            target_functions=list(data.get("target_functions", [])),
            integration_mode=mode,
            kconfig_deps=list(data.get("kconfig_deps", [])),
            module_import_ns=list(data.get("module_import_ns", [])),
            has_upstream_kunit=bool(data.get("has_upstream_kunit", False)),
            upstream_test_file=data.get("upstream_test_file"),
            description=data.get("description") or data.get("description_zh", ""),
            mock_hint=data.get("mock_hint") or data.get("mock_hint_zh", ""),
            split=data.get("split", "test"),
            regression_fix_commit=data.get("regression_fix_commit"),
            requires_static_access=bool(
                data.get("requires_static_access", mode == "in_file_include")
            ),
        )


def load_tasks(
    path: Path | str = DEFAULT_TASKS_PATH,
    tier: Optional[str] = None,
    subsystem: Optional[str] = None,
) -> List[KUnitTask]:
    """Load Phase 1 benchmark tasks from a JSONL file."""
    tasks_path = Path(path)
    tasks: List[KUnitTask] = []
    with tasks_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {tasks_path}:{line_no}: {exc}") from exc
            task = KUnitTask.from_dict(obj)
            if tier and task.tier != tier:
                continue
            if subsystem and task.subsystem != subsystem:
                continue
            tasks.append(task)
    return tasks


def get_task_by_id(task_id: str, path: Path | str = DEFAULT_TASKS_PATH) -> KUnitTask:
    """Return a single task matching task_id or raise KeyError."""
    for task in load_tasks(path):
        if task.task_id == task_id:
            return task
    raise KeyError(f"Task not found: {task_id}")
