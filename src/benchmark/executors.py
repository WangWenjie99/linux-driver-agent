"""Outer-layer bound kernel KUnit execution adapters (S5A).

Binds workspace/build/concurrency/timeout/coverage configuration at the outer
benchmark/CLI boundary into narrow callable interfaces from `src.core`:
- `BoundCandidateEvaluator`: `(task, test_code) -> EvalResult`
  Used by Baseline, Agent, and Upstream Human evaluation (`collect_coverage=True`,
  `subtract_boot_baseline=True` by default).
- `BoundTargetPathEvaluator`: `(task, test_code, target_path) -> EvalResult`
  Used by Mutation Testing and Historical Bug Regression (`collect_coverage=False`,
  `subtract_boot_baseline=False` by default), preserving the 3rd `target_path`
  parameter contract without collapsing all operations into one large interface.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Optional

from src.benchmark import evaluate_kunit as _evaluate_kunit_mod
from src.core import EvalResult, KUnitTask


@dataclasses.dataclass(frozen=True)
class BoundCandidateEvaluator:
    """Narrow `(task, code) -> EvalResult` executor bound to a kernel workspace."""

    kernel_dir: Path
    build_dir: Path
    jobs: Optional[int] = None
    timeout_sec: int = 90
    subtract_boot_baseline: bool = True
    filter_glob: Optional[str] = None
    collect_coverage: bool = True
    lock_mode: str = "wait"
    lock_timeout_sec: Optional[float] = None
    is_real_kunit_executor: bool = True
    _runner: Optional[Callable[..., EvalResult]] = dataclasses.field(
        default=None, repr=False, compare=False
    )

    def __call__(self, task: KUnitTask, test_code: str) -> EvalResult:
        runner = self._runner if self._runner is not None else _evaluate_kunit_mod.evaluate_candidate
        return runner(
            task=task,
            test_code=test_code,
            kernel_dir=Path(self.kernel_dir),
            build_dir=Path(self.build_dir),
            jobs=self.jobs,
            timeout_sec=self.timeout_sec,
            subtract_boot_baseline=self.subtract_boot_baseline,
            filter_glob=self.filter_glob,
            collect_coverage=self.collect_coverage,
            lock_mode=self.lock_mode,
            lock_timeout_sec=self.lock_timeout_sec,
        )


def bind_candidate_evaluator(
    kernel_dir: Path,
    build_dir: Path,
    *,
    jobs: Optional[int] = None,
    timeout_sec: int = 90,
    subtract_boot_baseline: bool = True,
    filter_glob: Optional[str] = None,
    collect_coverage: bool = True,
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
    is_real_kunit_executor: bool = True,
    runner: Optional[Callable[..., EvalResult]] = None,
) -> BoundCandidateEvaluator:
    """Bind workspace parameters into a 2-arg `(task, code) -> EvalResult` callable."""
    return BoundCandidateEvaluator(
        kernel_dir=Path(kernel_dir).resolve(),
        build_dir=Path(build_dir).resolve(),
        jobs=jobs,
        timeout_sec=timeout_sec,
        subtract_boot_baseline=subtract_boot_baseline,
        filter_glob=filter_glob,
        collect_coverage=collect_coverage,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
        is_real_kunit_executor=is_real_kunit_executor,
        _runner=runner,
    )


@dataclasses.dataclass(frozen=True)
class BoundTargetPathEvaluator:
    """Narrow `(task, code, target_path) -> EvalResult` executor for mutation & regression."""

    kernel_dir: Path
    build_dir: Path
    jobs: Optional[int] = None
    timeout_sec: int = 60
    subtract_boot_baseline: bool = False
    filter_glob: Optional[str] = None
    collect_coverage: bool = False
    lock_mode: str = "wait"
    lock_timeout_sec: Optional[float] = None
    is_real_kunit_executor: bool = True
    _runner: Optional[Callable[..., EvalResult]] = dataclasses.field(
        default=None, repr=False, compare=False
    )

    def __call__(self, task: KUnitTask, test_code: str, target_path: Path) -> EvalResult:
        # Preserve explicit 3-arg target_path contract used by mutation & regression evaluators.
        if target_path is None:
            raise ValueError("target_path must be provided for TargetPathEvaluatorFn")
        runner = self._runner if self._runner is not None else _evaluate_kunit_mod.evaluate_candidate
        return runner(
            task=task,
            test_code=test_code,
            kernel_dir=Path(self.kernel_dir),
            build_dir=Path(self.build_dir),
            jobs=self.jobs,
            timeout_sec=self.timeout_sec,
            subtract_boot_baseline=self.subtract_boot_baseline,
            filter_glob=self.filter_glob,
            collect_coverage=self.collect_coverage,
            lock_mode=self.lock_mode,
            lock_timeout_sec=self.lock_timeout_sec,
        )


def bind_target_path_evaluator(
    kernel_dir: Path,
    build_dir: Path,
    *,
    jobs: Optional[int] = None,
    timeout_sec: int = 60,
    subtract_boot_baseline: bool = False,
    filter_glob: Optional[str] = None,
    collect_coverage: bool = False,
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
    is_real_kunit_executor: bool = True,
    runner: Optional[Callable[..., EvalResult]] = None,
) -> BoundTargetPathEvaluator:
    """Bind workspace parameters into a 3-arg `(task, code, target_path) -> EvalResult` callable."""
    return BoundTargetPathEvaluator(
        kernel_dir=Path(kernel_dir).resolve(),
        build_dir=Path(build_dir).resolve(),
        jobs=jobs,
        timeout_sec=timeout_sec,
        subtract_boot_baseline=subtract_boot_baseline,
        filter_glob=filter_glob,
        collect_coverage=collect_coverage,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
        is_real_kunit_executor=is_real_kunit_executor,
        _runner=runner,
    )
