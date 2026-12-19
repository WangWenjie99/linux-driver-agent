"""Loader and schema helper for Phase 1 KUnit benchmark tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from src.core import KUnitTask
from src.resources import default_phase1_tasks_path, open_resource_path


DEFAULT_TASKS_PATH = default_phase1_tasks_path()


def load_tasks(
    path: Path | str = DEFAULT_TASKS_PATH,
    tier: Optional[str] = None,
    subsystem: Optional[str] = None,
) -> List[KUnitTask]:
    """Load Phase 1 benchmark tasks from a JSONL file or bundled default resource."""
    tasks: List[KUnitTask] = []
    with open_resource_path(path) as tasks_path:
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
