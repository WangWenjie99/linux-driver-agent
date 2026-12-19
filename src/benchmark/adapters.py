"""Outer-layer executor assembly facade for benchmark entrypoints and legacy adapters (S5A).

Centralizes real kernel executor & dev-mutation-prober assembly so that:
- Outer benchmark entrypoints (`run_experiment.py`, CLI) inject narrow bound callables into
  pure `src.agent.runner` / `src.tools.toolbox` without low-level modules importing benchmark code.
- Legacy compatibility shells (`src.agent.loop`, `src.tools.kernel_tools`) assemble default
  executors via this single adapter module only when external callers omit injected functions.
"""

from __future__ import annotations

from src.benchmark.executors import (
    BoundCandidateEvaluator,
    BoundTargetPathEvaluator,
    bind_candidate_evaluator,
    bind_target_path_evaluator,
)
from src.benchmark.mutation_eval import (
    BoundDevMutationProber,
    bind_dev_mutation_prober,
)

__all__ = [
    "BoundCandidateEvaluator",
    "BoundDevMutationProber",
    "BoundTargetPathEvaluator",
    "bind_candidate_evaluator",
    "bind_dev_mutation_prober",
    "bind_target_path_evaluator",
]
