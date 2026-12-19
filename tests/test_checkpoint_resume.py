"""Offline unit tests for S1A generation checkpoints, config identity, and resume isolation."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from src.agent.llm_client import (
    BaseLLMClient,
    ColabAIClient,
    LLMResponse,
    OpenAICompatClient,
)
from src.agent.loop import TaskRunResult
from src.benchmark.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointConflictError,
    MixedExperimentError,
    build_generation_checkpoint_config,
    load_generation_checkpoint,
    publish_generation_artifacts,
    read_checkpoint_readonly,
    sanitize_endpoint_url,
)
from src.benchmark.evaluate_kunit import EvalResult
from src.benchmark.run_experiment import _write_reports, run_benchmark_experiment
from src.benchmark.tasks import KUnitTask


SAMPLE_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
#include <linux/err.h>

static int sample_check(int val)
{
\tif (val < 0)
\t\treturn -EINVAL;
\treturn val + 1;
}
"""

SECOND_DRIVER_C = """// SPDX-License-Identifier: GPL-2.0
#include <linux/err.h>

static int second_check(int val)
{
\tif (val > 100)
\t\treturn -ERANGE;
\treturn val * 2;
}
"""


def _make_task(
    task_id: str = "s1a_sample_drv",
    target_file: str = "drivers/misc/sample_drv.c",
    target_obj: str = "drivers/misc/sample_drv.o",
    target_functions: Optional[List[str]] = None,
    headers: Optional[List[str]] = None,
    mode: str = "standalone",
    tier: str = "easy",
) -> KUnitTask:
    return KUnitTask(
        task_id=task_id,
        tier=tier,
        subsystem="drivers/misc",
        target_file=target_file,
        target_obj=target_obj,
        source_lines=len(SAMPLE_DRIVER_C.splitlines()),
        headers=list(headers if headers is not None else ["linux/err.h"]),
        target_functions=list(
            target_functions if target_functions is not None else ["sample_check"]
        ),
        integration_mode=mode,
    )


class _ScriptedModelClient(BaseLLMClient):
    """Deterministic offline LLM client supporting requested vs response model names."""

    def __init__(
        self,
        model: Optional[str],
        backend_name: str = "offline",
        mode: str = "baseline",
        response_model: Optional[str] = None,
        response_models_by_call: Optional[List[str]] = None,
        fail_on_call: Optional[int] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.model = model
        self.backend_name = backend_name
        self._mode = mode
        self._response_model = response_model
        self._response_models_by_call = response_models_by_call
        self._fail_on_call = fail_on_call
        if base_url is not None:
            self.base_url = base_url
        self.calls = 0

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        del system_prompt, messages, temperature, max_tokens
        self.calls += 1
        if self._fail_on_call is not None and self.calls == self._fail_on_call:
            raise RuntimeError(f"Simulated transient failure on call {self.calls}")
        if self._response_models_by_call:
            idx = min(self.calls - 1, len(self._response_models_by_call) - 1)
            ret_model = self._response_models_by_call[idx]
        elif self._response_model is not None:
            ret_model = self._response_model
        else:
            ret_model = self.model or "auto-resolved-model"
        code = f"#include <kunit/test.h>\n/* model={ret_model} backend={self.backend_name} call={self.calls} */\n"
        if self._mode == "baseline":
            return LLMResponse(f"```c\n{code}```", ret_model, self.backend_name)
        if self.calls % 2 == 1:
            text = (
                '```json\n{"thought": "write test", "action": "write_and_run_test", "args": {}}\n```\n'
                f"```c\n{code}```"
            )
        else:
            text = '```json\n{"thought": "done", "action": "finish", "args": {"summary": "ok"}}\n```'
        return LLMResponse(text, ret_model, self.backend_name)


def _passing_eval(task: KUnitTask, code: str) -> EvalResult:
    del code
    return EvalResult(
        task_id=task.task_id,
        target_file=task.target_file,
        compiled=True,
        kunit_passed=True,
        tests_run=1,
        tests_passed=1,
        line_coverage_pct=90.0,
        lines_covered=9,
        lines_total=10,
        branch_coverage_pct=80.0,
        branches_covered=4,
        branches_total=5,
        coverage_tool="lcov",
        gcov_exported=True,
    )


class TestGenerationCheckpointResume(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.kernel_dir = self.root / "linux"
        self.build_dir = self.root / "build"
        self.build_dir.mkdir()
        self.task = _make_task()
        self.task2 = _make_task(
            task_id="s1a_second_drv",
            target_file="drivers/misc/second_drv.c",
            target_obj="drivers/misc/second_drv.o",
            target_functions=["second_check"],
            tier="medium",
        )
        for rel, content in (
            (self.task.target_file, SAMPLE_DRIVER_C),
            (self.task2.target_file, SECOND_DRIVER_C),
            ("include/linux/err.h", "static inline long PTR_ERR(const void *p) { return 0; }\n"),
        ):
            p = self.kernel_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

    def test_same_config_resumes_with_zero_calls_baseline_and_agent(self) -> None:
        for mode, expected_first_calls in (("baseline", 1), ("agent", 2)):
            with self.subTest(mode=mode):
                exp_dir = self.root / f"exp_same_{mode}"
                eval_calls = 0

                def counting_eval(t: KUnitTask, c: str) -> EvalResult:
                    nonlocal eval_calls
                    eval_calls += 1
                    return _passing_eval(t, c)

                llm1 = _ScriptedModelClient("model-A", backend_name="deepseek", mode=mode)
                llm2 = _ScriptedModelClient("model-A", backend_name="deepseek", mode=mode)
                with contextlib.redirect_stdout(io.StringIO()):
                    rep1 = run_benchmark_experiment(
                        [self.task], llm1, self.kernel_dir, self.build_dir, exp_dir,
                        [mode], evaluator_fn=counting_eval, resume=True,
                    )
                    evals_after_run1 = eval_calls
                    rep2 = run_benchmark_experiment(
                        [self.task], llm2, self.kernel_dir, self.build_dir, exp_dir,
                        [mode], evaluator_fn=counting_eval, resume=True,
                    )
                self.assertEqual(llm1.calls, expected_first_calls)
                self.assertEqual(llm2.calls, 0)
                self.assertEqual(eval_calls, evals_after_run1)
                key = f"{mode}_results"
                self.assertEqual(rep1[key][0]["model"], "model-A")
                self.assertEqual(rep2[key][0]["model"], "model-A")
                self.assertEqual(rep2["meta"]["checkpoint_schema_version"], CHECKPOINT_SCHEMA_VERSION)

    def test_excluded_fields_do_not_invalidate_cache(self) -> None:
        exp_one = self.root / "exp_orig"
        exp_two = self.root / "exp_relocated"
        llm1 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task, self.task2], llm1, self.kernel_dir, self.build_dir, exp_one,
                ["baseline"], jobs=2, selection_label="batch-1", evaluator_fn=_passing_eval,
                resume=True,
            )
        self.assertEqual(llm1.calls, 2)

        # Relocate output_dir, reverse task order, change display label and jobs -> MUST still hit
        shutil.copytree(exp_one, exp_two)
        llm2 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            rep2 = run_benchmark_experiment(
                [self.task2, self.task], llm2, self.kernel_dir, self.build_dir, exp_two,
                ["baseline"], jobs=8, selection_label="reordered-label", evaluator_fn=_passing_eval,
                resume=True,
            )
        self.assertEqual(llm2.calls, 0)
        self.assertEqual([r["task_id"] for r in rep2["baseline_results"]], [self.task2.task_id, self.task.task_id])

    def test_r01_model_change_rejects_conflict_preserves_original_and_runs_in_new_dir(self) -> None:
        for mode, expected_b_calls in (("baseline", 1), ("agent", 2)):
            with self.subTest(mode=mode):
                exp_dir = self.root / f"exp_r01_{mode}"
                exp_dir_b = self.root / f"exp_r01_{mode}_b"
                llm_a = _ScriptedModelClient("model-A", backend_name="deepseek", mode=mode)
                llm_b = _ScriptedModelClient("model-B", backend_name="deepseek", mode=mode)

                with contextlib.redirect_stdout(io.StringIO()):
                    run_benchmark_experiment(
                        [self.task], llm_a, self.kernel_dir, self.build_dir, exp_dir,
                        [mode], evaluator_fn=_passing_eval, resume=True,
                    )

                traj_path = exp_dir / "trajectories" / f"{self.task.task_id}_{mode}.json"
                test_dir = "baseline_tests" if mode == "baseline" else "agent_tests"
                test_path = exp_dir / test_dir / f"{self.task.task_id}_test.c"
                report_path = exp_dir / "report.json"

                orig_traj_bytes = traj_path.read_bytes()
                orig_test_bytes = test_path.read_bytes()
                orig_report_bytes = report_path.read_bytes()

                # Same directory + resume=True MUST raise CheckpointConflictError and preserve Model A
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(CheckpointConflictError) as ctx:
                        run_benchmark_experiment(
                            [self.task], llm_b, self.kernel_dir, self.build_dir, exp_dir,
                            [mode], evaluator_fn=_passing_eval, resume=True,
                        )
                self.assertEqual(ctx.exception.reason, "config_mismatch")
                self.assertEqual(ctx.exception.task_id, self.task.task_id)
                self.assertEqual(ctx.exception.mode, mode)
                self.assertEqual(
                    ctx.exception.conflicting_fields.get("llm.requested_model"),
                    ("model-A", "model-B"),
                )
                self.assertEqual(llm_b.calls, 0)
                self.assertEqual(traj_path.read_bytes(), orig_traj_bytes)
                self.assertEqual(test_path.read_bytes(), orig_test_bytes)
                self.assertEqual(report_path.read_bytes(), orig_report_bytes)

                # Positive control: switching to a fresh output_dir genuinely runs Model B
                with contextlib.redirect_stdout(io.StringIO()):
                    rep_b = run_benchmark_experiment(
                        [self.task], llm_b, self.kernel_dir, self.build_dir, exp_dir_b,
                        [mode], evaluator_fn=_passing_eval, resume=True,
                    )
                key = f"{mode}_results"
                self.assertEqual(llm_b.calls, expected_b_calls)
                self.assertEqual(rep_b[key][0]["model"], "model-B")
                self.assertEqual(rep_b["meta"]["model"], "model-B")
                self.assertEqual(rep_b["meta"]["requested_model"], "model-B")

                # Explicit on_conflict="rerun" also re-runs Model B in place
                llm_b2 = _ScriptedModelClient("model-B", backend_name="deepseek", mode=mode)
                with contextlib.redirect_stdout(io.StringIO()):
                    rep_b2 = run_benchmark_experiment(
                        [self.task], llm_b2, self.kernel_dir, self.build_dir, exp_dir,
                        [mode], evaluator_fn=_passing_eval, resume=True, on_conflict="rerun",
                    )
                self.assertEqual(llm_b2.calls, expected_b_calls)
                self.assertEqual(rep_b2[key][0]["model"], "model-B")

    def test_same_model_different_backend_conflicts(self) -> None:
        exp_dir = self.root / "exp_backend_switch"
        llm_ds = _ScriptedModelClient("deepseek-chat", backend_name="deepseek", mode="baseline")
        llm_oc = _ScriptedModelClient("deepseek-chat", backend_name="openai_compat", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], llm_ds, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )
            with self.assertRaises(CheckpointConflictError) as ctx:
                run_benchmark_experiment(
                    [self.task], llm_oc, self.kernel_dir, self.build_dir, exp_dir,
                    ["baseline"], evaluator_fn=_passing_eval, resume=True,
                )
        self.assertEqual(ctx.exception.reason, "config_mismatch")
        self.assertEqual(
            ctx.exception.conflicting_fields.get("llm.backend"),
            ("deepseek", "openai_compat"),
        )
        self.assertEqual(llm_oc.calls, 0)

    def test_requested_model_vs_server_returned_model_alias(self) -> None:
        exp_dir = self.root / "exp_alias"
        llm1 = _ScriptedModelClient(
            model="deepseek-chat",
            response_model="deepseek-chat-20261201",
            backend_name="deepseek",
            mode="baseline",
        )
        llm2 = _ScriptedModelClient(
            model="deepseek-chat",
            response_model="deepseek-chat-20261201",
            backend_name="deepseek",
            mode="baseline",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            rep1 = run_benchmark_experiment(
                [self.task], llm1, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )
            rep2 = run_benchmark_experiment(
                [self.task], llm2, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )
        self.assertEqual(llm1.calls, 1)
        self.assertEqual(llm2.calls, 0)
        # Report displays server-returned model while keeping requested_model separate
        self.assertEqual(rep1["meta"]["model"], "deepseek-chat-20261201")
        self.assertEqual(rep1["meta"]["requested_model"], "deepseek-chat")
        self.assertEqual(rep2["meta"]["model"], "deepseek-chat-20261201")
        self.assertEqual(rep2["meta"]["requested_model"], "deepseek-chat")

    def test_auto_model_marked_non_reusable_and_not_silently_reused(self) -> None:
        exp_dir = self.root / "exp_auto_model"
        auto_client_1 = _ScriptedModelClient(
            model="auto",
            response_model="colab_ai_default",
            backend_name="colab_ai",
            mode="baseline",
        )
        auto_client_2 = _ScriptedModelClient(
            model=None,
            response_model="colab_ai_default",
            backend_name="colab_ai",
            mode="baseline",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], auto_client_1, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )
        traj = json.loads((exp_dir / "trajectories" / f"{self.task.task_id}_baseline.json").read_text())
        self.assertFalse(traj["checkpoint"]["reusable"])
        self.assertIsNone(traj["checkpoint"]["requested_model"])

        # Second resume with auto/unspecified model MUST NOT silently reuse
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx:
                run_benchmark_experiment(
                    [self.task], auto_client_2, self.kernel_dir, self.build_dir, exp_dir,
                    ["baseline"], evaluator_fn=_passing_eval, resume=True,
                )
        self.assertEqual(ctx.exception.reason, "non_reusable_config")
        self.assertEqual(auto_client_2.calls, 0)

        # With explicit on_conflict="rerun", auto model safely re-executes
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], auto_client_2, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True, on_conflict="rerun",
            )
        self.assertEqual(auto_client_2.calls, 1)

        # Real ColabAIClient(model=None) also reports reusable=False and effective sampling None
        colab_cfg = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=ColabAIClient(model=None),
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=_passing_eval,
        )
        self.assertFalse(colab_cfg.reusable)
        self.assertIsNone(colab_cfg.identity["llm"]["effective_temperature"])
        self.assertIsNone(colab_cfg.identity["llm"]["effective_max_tokens"])

    def test_agent_parameter_and_guide_changes_affect_only_agent_not_baseline(self) -> None:
        exp_dir = self.root / "exp_selective_mode"

        class _DualClient(BaseLLMClient):
            backend_name = "deepseek"

            def __init__(self) -> None:
                self.model = "model-A"
                self.baseline_calls = 0
                self.agent_calls = 0

            def generate(
                self,
                system_prompt: str,
                messages: List[Dict[str, str]],
                temperature: float = 0.2,
                max_tokens: int = 16384,
            ) -> LLMResponse:
                del messages, temperature, max_tokens
                code = "#include <kunit/test.h>\n/* dual */\n"
                if "Available Tools" not in system_prompt:
                    self.baseline_calls += 1
                    return LLMResponse(f"```c\n{code}```", self.model, self.backend_name)
                self.agent_calls += 1
                if self.agent_calls % 2 == 1:
                    txt = (
                        '```json\n{"thought": "w", "action": "write_and_run_test", "args": {}}\n```\n'
                        f"```c\n{code}```"
                    )
                else:
                    txt = '```json\n{"thought": "f", "action": "finish", "args": {"summary": "ok"}}\n```'
                return LLMResponse(txt, self.model, self.backend_name)

        c1 = _DualClient()
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], c1, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline", "agent"], max_turns=8, include_driver_guide=True,
                coverage_target_pct=75.0, mutation_guided=True,
                max_mutation_probes=2, mutation_probe_mutants=3,
                evaluator_fn=_passing_eval, resume=True,
            )
        self.assertEqual((c1.baseline_calls, c1.agent_calls), (1, 2))

        # 1. Change max_turns -> Baseline hits cache (0 calls), ONLY Agent conflicts
        c2 = _DualClient()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_turns:
                run_benchmark_experiment(
                    [self.task], c2, self.kernel_dir, self.build_dir, exp_dir,
                    ["baseline", "agent"], max_turns=12, include_driver_guide=True,
                    coverage_target_pct=75.0, mutation_guided=True,
                    max_mutation_probes=2, mutation_probe_mutants=3,
                    evaluator_fn=_passing_eval, resume=True,
                )
        self.assertEqual(ctx_turns.exception.mode, "agent")
        self.assertIn("agent.max_turns", ctx_turns.exception.conflicting_fields)
        self.assertEqual(c2.baseline_calls, 0)

        # 2. Change mutation probe budget with on_conflict="rerun" -> Baseline 0 calls, Agent reruns
        c3 = _DualClient()
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], c3, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline", "agent"], max_turns=8, include_driver_guide=True,
                coverage_target_pct=75.0, mutation_guided=True,
                max_mutation_probes=4, mutation_probe_mutants=3,
                evaluator_fn=_passing_eval, resume=True, on_conflict="rerun",
            )
        self.assertEqual(c3.baseline_calls, 0)
        self.assertEqual(c3.agent_calls, 2)

        # 3. Change driver guide content -> Baseline unaffected, Agent invalidated
        with patch("src.benchmark.checkpoints.load_driver_guide", return_value="MODIFIED GUIDE V2"), \
             patch("src.prompts.kunit_prompts.load_driver_guide", return_value="MODIFIED GUIDE V2"):
            c4 = _DualClient()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(CheckpointConflictError) as ctx_guide:
                    run_benchmark_experiment(
                        [self.task], c4, self.kernel_dir, self.build_dir, exp_dir,
                        ["baseline", "agent"], max_turns=8, include_driver_guide=True,
                        coverage_target_pct=75.0, mutation_guided=True,
                        max_mutation_probes=4, mutation_probe_mutants=3,
                        evaluator_fn=_passing_eval, resume=True,
                    )
        self.assertEqual(ctx_guide.exception.mode, "agent")
        self.assertIn("prompt.driver_guide_sha256", ctx_guide.exception.conflicting_fields)
        self.assertEqual(c4.baseline_calls, 0)

    def test_task_content_list_order_and_source_changes_invalidate_both_modes(self) -> None:
        exp_dir = self.root / "exp_source_change"
        task_multi = _make_task(target_functions=["sample_check", "helper_fn"])
        llm1 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [task_multi], llm1, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )

        # Reordering target_functions preserves meaningful list order -> invalidates cache
        task_reordered = _make_task(target_functions=["helper_fn", "sample_check"])
        llm2 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_order:
                run_benchmark_experiment(
                    [task_reordered], llm2, self.kernel_dir, self.build_dir, exp_dir,
                    ["baseline"], evaluator_fn=_passing_eval, resume=True,
                )
        self.assertIn("task.target_functions", ctx_order.exception.conflicting_fields)

        # Changing driver source file bytes invalidates cache
        (self.kernel_dir / task_multi.target_file).write_text(
            SAMPLE_DRIVER_C + "\n/* patched */\n", encoding="utf-8"
        )
        llm3 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_src:
                run_benchmark_experiment(
                    [task_multi], llm3, self.kernel_dir, self.build_dir, exp_dir,
                    ["baseline"], evaluator_fn=_passing_eval, resume=True,
                )
        self.assertIn("workspace.target_source_sha256", ctx_src.exception.conflicting_fields)

    def test_credentials_and_url_secrets_excluded_from_checkpoint(self) -> None:
        self.assertEqual(
            sanitize_endpoint_url("https://alice:topsecret@api.Example.COM:8443/v1/?api_key=sk-xyz#frag"),
            "https://api.example.com:8443/v1",
        )
        self.assertEqual(
            sanitize_endpoint_url("https://api.deepseek.com:443/v1/"),
            "https://api.deepseek.com/v1",
        )

        client = OpenAICompatClient(
            model="deepseek-reasoner",
            base_url="https://user:supersecret@api.deepseek.com/v1?token=leakme#s",
            api_key="sk-never-store-this-key",
            timeout_sec=120,
        )
        client.backend_name = "deepseek"
        cfg = build_generation_checkpoint_config(
            mode="agent",
            task=self.task,
            llm=client,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=_passing_eval,
        )
        serialized = json.dumps(cfg.identity)
        for secret in ("sk-never-store-this-key", "supersecret", "leakme", "user:"):
            self.assertNotIn(secret, serialized)
        self.assertEqual(cfg.identity["llm"]["deployment_id"], "https://api.deepseek.com/v1")
        # DeepSeek reasoner does not send temperature
        self.assertIsNone(cfg.identity["llm"]["effective_temperature"])
        self.assertEqual(cfg.identity["llm"]["effective_max_tokens"], 16384)
        self.assertEqual(cfg.identity["llm"]["timeout_sec"], 120)

    def test_partial_batch_runtime_error_retries_only_failed_task_and_stages_cleanly(self) -> None:
        exp_dir = self.root / "exp_partial_agent"
        # Call 1 & 2 succeed for task 1; Call 3 writes code in task 2; Call 4 raises runtime error
        flaky_agent = _ScriptedModelClient(
            "model-A",
            backend_name="deepseek",
            mode="agent",
            fail_on_call=4,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            rep1 = run_benchmark_experiment(
                [self.task, self.task2], flaky_agent, self.kernel_dir, self.build_dir, exp_dir,
                ["agent"], max_turns=4, evaluator_fn=_passing_eval, resume=True,
            )
        self.assertEqual(rep1["agent_results"][0]["finish_reason"], "agent_finished")
        self.assertEqual(rep1["agent_results"][1]["finish_reason"], "runtime_error")
        # Staging prevented half-finished task 2 code from polluting agent_tests/
        self.assertTrue((exp_dir / "agent_tests" / f"{self.task.task_id}_test.c").exists())
        self.assertFalse((exp_dir / "agent_tests" / f"{self.task2.task_id}_test.c").exists())
        # No leftover staging directories
        leftovers = list((exp_dir / "agent_tests").glob(".staging_*"))
        self.assertEqual(leftovers, [])

        # Resume MUST skip task 1 (0 calls) and ONLY retry task 2 (2 calls)
        healthy_agent = _ScriptedModelClient("model-A", backend_name="deepseek", mode="agent")
        with contextlib.redirect_stdout(io.StringIO()):
            rep2 = run_benchmark_experiment(
                [self.task, self.task2], healthy_agent, self.kernel_dir, self.build_dir, exp_dir,
                ["agent"], max_turns=4, evaluator_fn=_passing_eval, resume=True,
            )
        self.assertEqual(healthy_agent.calls, 2)
        self.assertEqual(rep2["summary"]["agent"]["passed_count"], 2)
        self.assertTrue((exp_dir / "agent_tests" / f"{self.task2.task_id}_test.c").exists())

    def test_missing_c_file_restored_and_tampered_c_file_conflicts(self) -> None:
        exp_dir = self.root / "exp_c_binding"
        llm1 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], llm1, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )

        test_path = exp_dir / "baseline_tests" / f"{self.task.task_id}_test.c"
        original_code = test_path.read_text(encoding="utf-8")

        # Case 1: Delete C file -> resume verifies final_code_sha256 and restores it with 0 LLM calls
        test_path.unlink()
        self.assertFalse(test_path.exists())
        llm2 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], llm2, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )
        self.assertEqual(llm2.calls, 0)
        self.assertTrue(test_path.exists())
        self.assertEqual(test_path.read_text(encoding="utf-8"), original_code)

        # Case 2: Tamper with C file on disk -> resume MUST report code_mismatch conflict
        test_path.write_text("/* stale foreign code */\n", encoding="utf-8")
        llm3 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx:
                run_benchmark_experiment(
                    [self.task], llm3, self.kernel_dir, self.build_dir, exp_dir,
                    ["baseline"], evaluator_fn=_passing_eval, resume=True,
                )
        self.assertEqual(ctx.exception.reason, "code_mismatch")
        self.assertIn("final_code_sha256", ctx.exception.conflicting_fields)
        self.assertEqual(llm3.calls, 0)

    def test_corrupted_json_tampered_checkpoint_and_legacy_records(self) -> None:
        exp_dir = self.root / "exp_corrupt"
        traj_path = exp_dir / "trajectories" / f"{self.task.task_id}_baseline.json"
        test_path = exp_dir / "baseline_tests" / f"{self.task.task_id}_test.c"
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.parent.mkdir(parents=True, exist_ok=True)

        llm = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        cfg = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=_passing_eval,
        )

        # 1. Truncated / corrupted JSON
        traj_path.write_text('{"mode": "baseline", "task_id":', encoding="utf-8")
        out_corrupt = load_generation_checkpoint(
            traj_path=traj_path, test_path=test_path, expected_config=cfg
        )
        self.assertEqual(out_corrupt.status, "corrupted")
        self.assertIsNone(out_corrupt.result)

        # 2. Legacy v1.2 unversioned record -> readable read-only, NEVER reused or silently overwritten
        legacy_res = TaskRunResult(
            mode="baseline",
            task_id=self.task.task_id,
            tier=self.task.tier,
            target_file=self.task.target_file,
            backend="deepseek",
            model="model-A",
            turns_used=1,
            eval_calls=1,
            wall_seconds=1.2,
            total_tokens=100,
            eval_result=_passing_eval(self.task, "/* legacy */"),
            final_code="/* legacy */\n",
            finish_reason="completed",
            trajectory=[],
        )
        legacy_bytes = json.dumps(legacy_res.to_dict(), indent=2).encode("utf-8")
        traj_path.write_bytes(legacy_bytes)

        ro = read_checkpoint_readonly(traj_path)
        self.assertTrue(ro.is_legacy)
        self.assertIsNone(ro.schema_version)
        self.assertEqual(ro.result.final_code, "/* legacy */\n")
        self.assertFalse(test_path.exists(), "read_checkpoint_readonly must never write disk")

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx_legacy:
                run_benchmark_experiment(
                    [self.task], llm, self.kernel_dir, self.build_dir, exp_dir,
                    ["baseline"], evaluator_fn=_passing_eval, resume=True,
                )
        self.assertEqual(ctx_legacy.exception.reason, "legacy_unversioned")
        self.assertEqual(traj_path.read_bytes(), legacy_bytes)
        self.assertEqual(llm.calls, 0)

        # 3. Valid checkpoint with tampered final_code inside JSON -> corrupted
        publish_generation_artifacts(
            result=legacy_res, config=cfg, traj_path=traj_path, test_path=test_path
        )
        tampered = json.loads(traj_path.read_text(encoding="utf-8"))
        tampered["final_code"] = "/* altered inside json */\n"
        traj_path.write_text(json.dumps(tampered), encoding="utf-8")
        out_tampered = load_generation_checkpoint(
            traj_path=traj_path, test_path=test_path, expected_config=cfg
        )
        self.assertEqual(out_tampered.status, "corrupted")

        # 4. Valid checkpoint with mismatched task_id inside JSON -> identity_mismatch
        wrong_id = json.loads(traj_path.read_text(encoding="utf-8"))
        wrong_id["task_id"] = "other_task"
        traj_path.write_text(json.dumps(wrong_id), encoding="utf-8")
        out_wrong = load_generation_checkpoint(
            traj_path=traj_path, test_path=test_path, expected_config=cfg
        )
        self.assertEqual(out_wrong.status, "identity_mismatch")

    def test_simulated_publish_interruption_detected_on_next_read(self) -> None:
        exp_dir = self.root / "exp_interrupt"
        traj_path = exp_dir / "trajectories" / f"{self.task.task_id}_baseline.json"
        test_path = exp_dir / "baseline_tests" / f"{self.task.task_id}_test.c"
        llm = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        cfg = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=_passing_eval,
        )
        res_v1 = TaskRunResult(
            mode="baseline",
            task_id=self.task.task_id,
            tier=self.task.tier,
            target_file=self.task.target_file,
            backend="deepseek",
            model="model-A",
            requested_model="model-A",
            turns_used=1,
            eval_calls=1,
            wall_seconds=1.0,
            total_tokens=10,
            eval_result=_passing_eval(self.task, "/* v1 */"),
            final_code="/* v1 */\n",
            finish_reason="completed",
            trajectory=[],
        )

        # Interruption A: crash after publishing C file and before committing checkpoint JSON
        real_replace = os.replace
        replace_calls = 0

        def crash_on_second_replace(src: Any, dst: Any) -> None:
            nonlocal replace_calls
            replace_calls += 1
            if replace_calls == 2:
                raise OSError("simulated crash before checkpoint commit")
            real_replace(src, dst)

        with patch("src.benchmark.checkpoints.os.replace", side_effect=crash_on_second_replace):
            with self.assertRaises(OSError):
                publish_generation_artifacts(
                    result=res_v1, config=cfg, traj_path=traj_path, test_path=test_path
                )

        # Temp file cleaned up; orphan C file exists without checkpoint -> detected as incomplete_artifact
        self.assertEqual(list(traj_path.parent.glob("*.tmp")), [])
        self.assertTrue(test_path.exists())
        self.assertFalse(traj_path.exists())
        out_half = load_generation_checkpoint(
            traj_path=traj_path, test_path=test_path, expected_config=cfg
        )
        self.assertEqual(out_half.status, "incomplete_artifact")
        self.assertIsNone(out_half.result)

        # Complete v1 cleanly, then simulate crash while overwriting with v2
        publish_generation_artifacts(
            result=res_v1, config=cfg, traj_path=traj_path, test_path=test_path
        )
        res_v2 = TaskRunResult.from_dict({**res_v1.to_dict(), "final_code": "/* v2 */\n"})
        replace_calls = 0
        with patch("src.benchmark.checkpoints.os.replace", side_effect=crash_on_second_replace):
            with self.assertRaises(OSError):
                publish_generation_artifacts(
                    result=res_v2, config=cfg, traj_path=traj_path, test_path=test_path
                )
        # Old checkpoint JSON is intact (not truncated), while disk C file has v2 -> code_mismatch!
        out_mismatch = load_generation_checkpoint(
            traj_path=traj_path, test_path=test_path, expected_config=cfg
        )
        self.assertEqual(out_mismatch.status, "code_mismatch")

    def test_no_resume_forces_rerun_even_when_matching(self) -> None:
        exp_dir = self.root / "exp_no_resume"
        llm1 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        llm2 = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], llm1, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )
            run_benchmark_experiment(
                [self.task], llm2, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=False,
            )
        self.assertEqual(llm1.calls, 1)
        self.assertEqual(llm2.calls, 1)

    def test_production_unknown_inputs_non_reusable_and_build_config_changes_invalidate(self) -> None:
        llm = _ScriptedModelClient("deepseek-chat", backend_name="deepseek", mode="baseline")

        # Production mode (evaluator_fn=None) with incomplete build/kernel dirs -> NOT reusable
        cfg_incomplete = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=None,
        )
        self.assertFalse(cfg_incomplete.reusable)
        self.assertEqual(cfg_incomplete.identity["workspace"]["environment_mode"], "production")
        self.assertTrue(len(cfg_incomplete.non_reusable_reasons) >= 1)

        # Populate minimal real-kernel metadata -> now reusable
        (self.kernel_dir / "Makefile").write_text(
            "VERSION = 6\nPATCHLEVEL = 12\nSUBLEVEL = 0\nEXTRAVERSION =\n", encoding="utf-8"
        )
        (self.build_dir / ".config").write_text("CONFIG_KUNIT=y\n", encoding="utf-8")
        (self.build_dir / "gcov_initramfs.cpio.gz").write_bytes(b"fake-initramfs")
        (self.build_dir / "boot_baseline_coverage.json").write_text(
            json.dumps({self.task.task_id: [4, 5], "other_task": [99]}), encoding="utf-8"
        )

        cfg_prod_1 = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=None,
        )
        self.assertTrue(cfg_prod_1.reusable)
        self.assertEqual(cfg_prod_1.identity["workspace"]["kernel_release"], "6.12.0")

        # Simulated config has a distinct digest from production config
        cfg_sim = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=_passing_eval,
        )
        self.assertNotEqual(cfg_prod_1.config_digest, cfg_sim.config_digest)

        # Changing another unrelated task's boot baseline does NOT change this task's digest
        (self.build_dir / "boot_baseline_coverage.json").write_text(
            json.dumps({self.task.task_id: [4, 5], "other_task": [1, 2, 3]}), encoding="utf-8"
        )
        cfg_prod_same = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=None,
        )
        self.assertEqual(cfg_prod_1.config_digest, cfg_prod_same.config_digest)

        # Changing THIS task's boot baseline OR .config DOES change digest
        (self.build_dir / "boot_baseline_coverage.json").write_text(
            json.dumps({self.task.task_id: [4, 5, 6]}), encoding="utf-8"
        )
        cfg_prod_base_chg = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=None,
        )
        self.assertNotEqual(cfg_prod_1.config_digest, cfg_prod_base_chg.config_digest)

        (self.build_dir / ".config").write_text("CONFIG_KUNIT=y\nCONFIG_KASAN=y\n", encoding="utf-8")
        cfg_prod_kasan = build_generation_checkpoint_config(
            mode="baseline",
            task=self.task,
            llm=llm,
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            evaluator_fn=None,
        )
        self.assertNotEqual(cfg_prod_base_chg.config_digest, cfg_prod_kasan.config_digest)

    def test_mixed_models_rejected_by_default_and_grouped_without_last_task_overwrite(self) -> None:
        res_a = TaskRunResult(
            mode="baseline",
            task_id=self.task.task_id,
            tier=self.task.tier,
            target_file=self.task.target_file,
            backend="deepseek",
            model="model-A",
            requested_model="model-A",
            turns_used=1,
            eval_calls=1,
            wall_seconds=1.0,
            total_tokens=10,
            eval_result=_passing_eval(self.task, "/* a */"),
            final_code="/* a */\n",
            finish_reason="completed",
        )
        res_b = TaskRunResult(
            mode="baseline",
            task_id=self.task2.task_id,
            tier=self.task2.tier,
            target_file=self.task2.target_file,
            backend="deepseek",
            model="model-B",
            requested_model="model-B",
            turns_used=1,
            eval_calls=1,
            wall_seconds=1.0,
            total_tokens=20,
            eval_result=_passing_eval(self.task2, "/* b */"),
            final_code="/* b */\n",
            finish_reason="completed",
        )

        out_dir = self.root / "exp_mixed"
        out_dir.mkdir()
        # Default rejects merging two different requested models
        with self.assertRaises(MixedExperimentError):
            _write_reports(
                output_dir=out_dir,
                backend="deepseek",
                model="model-B",
                selection_label="mixed",
                max_turns=12,
                modes=["baseline"],
                baseline_results=[res_a, res_b],
                agent_results=[],
            )

        # Explicit allow_mixed_models=True groups cleanly and NEVER lets last task overwrite meta.model
        report, md = _write_reports(
            output_dir=out_dir,
            backend="deepseek",
            model="model-B",
            selection_label="mixed",
            max_turns=12,
            modes=["baseline"],
            baseline_results=[res_a, res_b],
            agent_results=[],
            allow_mixed_models=True,
        )
        self.assertTrue(report["meta"]["mixed_models"])
        self.assertEqual(report["meta"]["observed_models"], ["model-A", "model-B"])
        self.assertIn("mixed", report["meta"]["model"])
        self.assertIn("deepseek/model-A", report["summary"]["by_backend_model"])
        self.assertIn("deepseek/model-B", report["summary"]["by_backend_model"])
        self.assertIn("## By Backend / Model", md)

        # Server-side snapshot drift under the SAME requested_model groups automatically
        exp_drift = self.root / "exp_drift"
        drift_client = _ScriptedModelClient(
            model="deepseek-chat",
            response_models_by_call=["deepseek-chat-snap1", "deepseek-chat-snap2"],
            backend_name="deepseek",
            mode="baseline",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            rep_drift = run_benchmark_experiment(
                [self.task, self.task2], drift_client, self.kernel_dir, self.build_dir, exp_drift,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )
        self.assertTrue(rep_drift["meta"]["mixed_models"])
        self.assertEqual(rep_drift["meta"]["requested_model"], "deepseek-chat")
        self.assertEqual(
            rep_drift["meta"]["observed_models"],
            ["deepseek-chat-snap1", "deepseek-chat-snap2"],
        )
        self.assertNotEqual(rep_drift["meta"]["model"], "deepseek-chat-snap2")

    def test_existing_report_blocks_disjoint_task_from_different_model(self) -> None:
        exp_dir = self.root / "exp_disjoint"
        llm_a = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        llm_b = _ScriptedModelClient("model-B", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], llm_a, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )
        orig_report = (exp_dir / "report.json").read_bytes()

        # Running a DIFFERENT task with Model B into Model A's directory must conflict before running
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CheckpointConflictError) as ctx:
                run_benchmark_experiment(
                    [self.task2], llm_b, self.kernel_dir, self.build_dir, exp_dir,
                    ["baseline"], evaluator_fn=_passing_eval, resume=True,
                )
        self.assertEqual(ctx.exception.reason, "report_conflict")
        self.assertEqual(
            ctx.exception.conflicting_fields.get("llm.requested_model"),
            ("model-A", "model-B"),
        )
        self.assertEqual(llm_b.calls, 0)
        self.assertEqual((exp_dir / "report.json").read_bytes(), orig_report)

    def test_cli_run_returns_nonzero_on_checkpoint_conflict(self) -> None:
        from src.benchmark import run_experiment

        exp_dir = self.root / "exp_cli_conflict"
        tasks_file = self.root / "tasks.jsonl"
        tasks_file.write_text(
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
                }
            )
            + "\n",
            encoding="utf-8",
        )
        llm_a = _ScriptedModelClient("model-A", backend_name="deepseek", mode="baseline")
        with contextlib.redirect_stdout(io.StringIO()):
            run_benchmark_experiment(
                [self.task], llm_a, self.kernel_dir, self.build_dir, exp_dir,
                ["baseline"], evaluator_fn=_passing_eval, resume=True,
            )

        # Read-only inspection of versioned checkpoint succeeds without touching disk
        ro = read_checkpoint_readonly(exp_dir / "trajectories" / f"{self.task.task_id}_baseline.json")
        self.assertFalse(ro.is_legacy)
        self.assertEqual(ro.schema_version, CHECKPOINT_SCHEMA_VERSION)
        self.assertIsNotNone(ro.config_digest)
        self.assertIsNotNone(ro.final_code_sha256)

        llm_b = _ScriptedModelClient("model-B", backend_name="deepseek", mode="baseline")
        err_buf = io.StringIO()
        with patch.object(run_experiment, "create_llm_client", return_value=llm_b), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(err_buf):
            rc = run_experiment.main(
                [
                    "--kernel-dir", str(self.kernel_dir),
                    "--build-dir", str(self.build_dir),
                    "--output-dir", str(exp_dir),
                    "--tasks", str(tasks_file),
                    "--task-ids", self.task.task_id,
                    "--mode", "baseline",
                    "--backend", "deepseek",
                    "--model", "model-B",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("Checkpoint conflict", err_buf.getvalue())
        self.assertEqual(llm_b.calls, 0)


if __name__ == "__main__":
    unittest.main()
