"""Unit tests for S5B: multi-backend LLM adapters, generation config, retries, and usage accounting.

Covers:
1. Object identity between `src.llm` and legacy `src.agent.llm_client` re-exports.
2. `GenerationConfig` defaults (0.2, 16384), validation, requested vs actually forwarded
   parameter separation across backends, and S1A checkpoint cache integration.
3. All four real backends (`colab_ai`, `deepseek`, `openai_compat`, `gemini_api`):
   - factory products, backend labels, default & explicit models, server response model aliases
   - empty / None output handling
   - missing optional SDK clear errors (lazy loading verified)
   - retryable transient errors vs immediate permanent errors (with mocked sleep — zero real sleep)
   - secret & URL credential redaction in errors/logs
4. Token usage unknown (`usage_known=False`) vs genuine 0 in `LLMResponse`, `TaskRunResult`,
   `_aggregate_metrics`, and Markdown reports.
5. `MockLLMClient` request-count and turn-by-turn input/config inspection with zero network or SDKs.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import tempfile
import types
import unittest
import urllib.error
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

from src.agent import llm_client as legacy_llm
from src.agent.runner import run_agent_task, run_baseline_task
from src.benchmark.checkpoints import (
    CheckpointConflictError,
    build_generation_checkpoint_config,
    extract_llm_identity,
)
from src.benchmark.run_experiment import (
    _aggregate_metrics,
    render_markdown_report,
    run_benchmark_experiment,
)
from src.core import EvalResult, KUnitTask
from src.llm import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    BaseLLMClient,
    ColabAIClient,
    GeminiAPIClient,
    GenerationConfig,
    LLMResponse,
    MockLLMClient,
    OpenAICompatClient,
    create_llm_client,
    get_requested_model,
    redact_secret_text,
    sanitize_url_for_log,
)


class _FakeHTTPResponse:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False


def _sample_task() -> KUnitTask:
    return KUnitTask(
        task_id="s5b_rtc",
        tier="easy",
        subsystem="drivers/rtc",
        target_file="drivers/rtc/lib.c",
        target_obj="drivers/rtc/lib.o",
        source_lines=10,
        headers=[],
        target_functions=["rtc_month_days"],
    )


def _ok_eval(task: KUnitTask) -> EvalResult:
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
        execution_status="completed",
        test_status="passed",
        outcome_reason="passed",
        coverage_status="available",
        ktap_completed=True,
    )


class TestS5BLLMAdaptersAndGenerationConfig(unittest.TestCase):
    def test_legacy_llm_client_reexports_preserve_exact_identity(self) -> None:
        self.assertIs(legacy_llm.BaseLLMClient, BaseLLMClient)
        self.assertIs(legacy_llm.LLMResponse, LLMResponse)
        self.assertIs(legacy_llm.GenerationConfig, GenerationConfig)
        self.assertIs(legacy_llm.ColabAIClient, ColabAIClient)
        self.assertIs(legacy_llm.OpenAICompatClient, OpenAICompatClient)
        self.assertIs(legacy_llm.GeminiAPIClient, GeminiAPIClient)
        self.assertIs(legacy_llm.MockLLMClient, MockLLMClient)
        self.assertIs(legacy_llm.create_llm_client, create_llm_client)
        self.assertIs(legacy_llm.get_requested_model, get_requested_model)
        self.assertEqual(DEFAULT_TEMPERATURE, 0.2)
        self.assertEqual(DEFAULT_MAX_TOKENS, 16384)

    def test_generation_config_validation_and_requested_vs_forwarded_separation(self) -> None:
        default_cfg = GenerationConfig()
        self.assertEqual(default_cfg.temperature, 0.2)
        self.assertEqual(default_cfg.max_tokens, 16384)

        with self.assertRaises(ValueError):
            GenerationConfig(temperature=-0.1)
        with self.assertRaises(ValueError):
            GenerationConfig(temperature=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            GenerationConfig(max_tokens=0)
        with self.assertRaises(ValueError):
            GenerationConfig(max_tokens=False)  # type: ignore[arg-type]

        custom = GenerationConfig(temperature=0.7, max_tokens=4096)

        # colab_ai omits both temperature and max_tokens
        colab = create_llm_client("colab_ai", model="google/gemini-2.5-flash")
        p_colab = colab.resolve_generation_params(custom)
        self.assertEqual(p_colab.requested_temperature, 0.7)
        self.assertEqual(p_colab.requested_max_tokens, 4096)
        self.assertIsNone(p_colab.forwarded_temperature)
        self.assertIsNone(p_colab.forwarded_max_tokens)
        self.assertIn("temperature", p_colab.omitted_reasons)
        self.assertIn("max_tokens", p_colab.omitted_reasons)

        # deepseek-reasoner omits temperature, forwards max_tokens
        ds_r = create_llm_client("deepseek", model="deepseek-reasoner", api_key="sk-test-reasoner")
        p_r = ds_r.resolve_generation_params(custom)
        self.assertEqual(p_r.requested_temperature, 0.7)
        self.assertIsNone(p_r.forwarded_temperature)
        self.assertEqual(p_r.forwarded_max_tokens, 4096)
        self.assertIn("temperature", p_r.omitted_reasons)

        # deepseek-chat & gemini_api forward both
        ds_c = create_llm_client("deepseek", model="deepseek-chat", api_key="sk-test-chat")
        p_c = ds_c.resolve_generation_params(custom)
        self.assertEqual(p_c.forwarded_temperature, 0.7)
        self.assertEqual(p_c.forwarded_max_tokens, 4096)
        self.assertEqual(p_c.omitted_reasons, {})

        gem = create_llm_client("gemini_api", model="gemini-2.5-pro", api_key="gem-test-key")
        p_g = gem.resolve_generation_params(custom)
        self.assertEqual(p_g.forwarded_temperature, 0.7)
        self.assertEqual(p_g.forwarded_max_tokens, 4096)

        # S1A checkpoint identity records requested vs effective params and never leaks secrets
        id_ds, nr = extract_llm_identity(ds_r, generation_config=custom)
        self.assertEqual(nr, [])
        self.assertEqual(id_ds["requested_temperature"], 0.7)
        self.assertEqual(id_ds["requested_max_tokens"], 4096)
        self.assertIsNone(id_ds["effective_temperature"])
        self.assertEqual(id_ds["effective_max_tokens"], 4096)
        self.assertNotIn("sk-test-reasoner", json.dumps(id_ds))

    def test_factory_products_defaults_and_missing_required_config(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            c_colab = create_llm_client("colab_ai")
            self.assertIsInstance(c_colab, ColabAIClient)
            self.assertEqual(c_colab.backend_name, "colab_ai")
            self.assertIsNone(c_colab.model)

            c_ds = create_llm_client("deepseek", api_key="sk-fake")
            self.assertIsInstance(c_ds, OpenAICompatClient)
            self.assertEqual(c_ds.backend_name, "deepseek")
            self.assertEqual(c_ds.model, "deepseek-chat")
            self.assertEqual(c_ds.base_url, "https://api.deepseek.com/v1")

            c_oai = create_llm_client("openai_compat", base_url="http://127.0.0.1:8000/v1/")
            self.assertIsInstance(c_oai, OpenAICompatClient)
            self.assertEqual(c_oai.backend_name, "openai_compat")
            self.assertEqual(c_oai.model, "Qwen/Qwen2.5-Coder-14B-Instruct")
            self.assertEqual(c_oai.base_url, "http://127.0.0.1:8000/v1")

            c_gem = create_llm_client("gemini_api", api_key="gem-fake")
            self.assertIsInstance(c_gem, GeminiAPIClient)
            self.assertEqual(c_gem.backend_name, "gemini_api")
            self.assertEqual(c_gem.model, "gemini-2.5-flash")

            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                create_llm_client("deepseek")
            with self.assertRaisesRegex(ValueError, "--base-url"):
                create_llm_client("openai_compat")
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                create_llm_client("gemini_api")
            with self.assertRaisesRegex(ValueError, "Unsupported backend"):
                create_llm_client("unknown_provider")

    def test_deepseek_and_openai_compat_requests_aliases_empty_retries_and_redaction(self) -> None:
        sleeps: List[float] = []
        captured: List[Dict[str, Any]] = []
        secret_key = "sk-super-secret-value-999"

        # 1. Success with server model alias, reasoning_content, usage, and explicit generation config
        def ok_urlopen(req: Any, timeout: Any = None) -> _FakeHTTPResponse:
            captured.append(
                {
                    "url": req.full_url,
                    "auth": req.get_header("Authorization"),
                    "body": json.loads(req.data.decode("utf-8")),
                    "timeout": timeout,
                }
            )
            return _FakeHTTPResponse(
                {
                    "model": "deepseek-chat-20260601",
                    "choices": [{"message": {"content": "hello", "reasoning_content": "step1"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                }
            )

        ds = create_llm_client("deepseek", model="deepseek-chat", api_key=secret_key)
        assert isinstance(ds, OpenAICompatClient)
        ds._sleep_fn = sleeps.append
        with patch("urllib.request.urlopen", side_effect=ok_urlopen):
            resp = ds.generate(
                "SYS",
                [{"role": "user", "content": "hi"}],
                generation_config=GenerationConfig(temperature=0.35, max_tokens=2048),
            )
        self.assertEqual(resp.backend, "deepseek")
        self.assertEqual(resp.model, "deepseek-chat-20260601")
        self.assertEqual(resp.text, "hello")
        self.assertEqual(resp.reasoning_text, "step1")
        self.assertTrue(resp.usage_known)
        self.assertEqual(resp.total_tokens, 20)
        self.assertEqual(captured[-1]["body"]["temperature"], 0.35)
        self.assertEqual(captured[-1]["body"]["max_tokens"], 2048)

        # 2. Empty/null content & missing usage -> text="", usage_known=False (NOT confused with real 0!)
        oai = create_llm_client(
            "openai_compat",
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            base_url="http://127.0.0.1:8000/v1",
            api_key="EMPTY",
        )
        assert isinstance(oai, OpenAICompatClient)
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                {"model": "qwen-7b-served", "choices": [{"message": {"content": None}}]}
            ),
        ):
            r_empty = oai.generate("SYS", [{"role": "user", "content": "hi"}])
        self.assertEqual(r_empty.text, "")
        self.assertEqual(r_empty.model, "qwen-7b-served")
        self.assertFalse(r_empty.usage_known)
        self.assertEqual(r_empty.total_tokens, 0)

        # 3. Retryable HTTP 429 succeeds on attempt 2 without real sleeping
        attempts = [0]

        def flaky_urlopen(req: Any, timeout: Any = None) -> _FakeHTTPResponse:
            attempts[0] += 1
            if attempts[0] == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", hdrs={}, fp=io.BytesIO(b"rate limit")
                )
            return _FakeHTTPResponse(
                {"choices": [{"message": {"content": "recovered"}}], "usage": {"total_tokens": 0}}
            )

        ds.retry_base_sec = 2.0
        with patch("urllib.request.urlopen", side_effect=flaky_urlopen):
            r_rec = ds.generate("SYS", [{"role": "user", "content": "retry"}])
        self.assertEqual(r_rec.text, "recovered")
        self.assertTrue(r_rec.usage_known)
        self.assertEqual(r_rec.total_tokens, 0)
        self.assertEqual(attempts[0], 2)
        self.assertEqual(sleeps, [2.0])

        # 4. Permanent HTTP 401 fails immediately (0 retries) and redacts URL credentials + API key!
        sleeps.clear()
        perm_attempts = [0]
        leaky_client = OpenAICompatClient(
            model="deepseek-chat",
            base_url="https://user:pass123@api.example.com/v1?token=querysecret",
            api_key=secret_key,
            max_retries=3,
            sleep_fn=sleeps.append,
        )

        def perm_401(req: Any, timeout: Any = None) -> Any:
            perm_attempts[0] += 1
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                hdrs={},
                fp=io.BytesIO(f"Invalid key {secret_key}".encode("utf-8")),
            )

        with patch("urllib.request.urlopen", side_effect=perm_401):
            with self.assertRaises(RuntimeError) as ctx:
                leaky_client.generate("SYS", [{"role": "user", "content": "hi"}])
        err_text = str(ctx.exception)
        self.assertEqual(perm_attempts[0], 1)
        self.assertEqual(sleeps, [])
        self.assertNotIn(secret_key, err_text)
        self.assertNotIn("pass123", err_text)
        self.assertNotIn("querysecret", err_text)
        self.assertIn("[REDACTED]", err_text)
        self.assertEqual(
            sanitize_url_for_log("https://u:p@host.local:8443/v1?k=secret#frag"),
            "https://host.local:8443/v1",
        )
        self.assertEqual(redact_secret_text("bad sk-1234", "sk-1234"), "bad [REDACTED]")

    def test_colab_ai_missing_sdk_default_explicit_empty_retryable_and_permanent(self) -> None:
        sleeps: List[float] = []

        # 1. Missing SDK raises clear actionable RuntimeError immediately without retrying
        c_missing = ColabAIClient(max_retries=3, sleep_fn=sleeps.append)
        real_import = builtins.__import__

        def block_colab(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "google.colab" or name.startswith("google.colab."):
                raise ImportError("No module named 'google.colab'")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=block_colab):
            with self.assertRaisesRegex(RuntimeError, "only available inside Google Colab"):
                c_missing.generate("SYS", [{"role": "user", "content": "hi"}])
        self.assertEqual(sleeps, [])

        # 2. Default vs explicit model, empty output, usage_known=False, retryable & permanent errors
        calls: List[Dict[str, Any]] = []
        mode = ["default_ok"]

        def fake_gen_text(prompt: str, **kwargs: Any) -> Any:
            calls.append({"prompt": prompt, "kwargs": kwargs})
            if mode[0] == "default_ok":
                return "colab response"
            if mode[0] == "empty":
                return None
            if mode[0] == "flaky":
                if len(calls) == 1:
                    raise RuntimeError("transient colab 503")
                return "ok after retry"
            if mode[0] == "permanent":
                raise ValueError("invalid model argument")
            return ""

        fake_ai = types.SimpleNamespace(generate_text=fake_gen_text, list_models=lambda: ["m1"])
        fake_colab = types.ModuleType("google.colab")
        fake_colab.ai = fake_ai
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab

        with patch.dict("sys.modules", {"google": fake_google, "google.colab": fake_colab}):
            c_def = ColabAIClient(model=None, sleep_fn=sleeps.append)
            r1 = c_def.generate("SYS", [{"role": "user", "content": "q"}])
            self.assertEqual(r1.model, "colab_ai_default")
            self.assertEqual(r1.text, "colab response")
            self.assertFalse(r1.usage_known)
            self.assertEqual(calls[-1]["kwargs"], {})

            c_exp = ColabAIClient(model="google/gemini-2.5-flash", sleep_fn=sleeps.append)
            mode[0] = "empty"
            r2 = c_exp.generate("SYS", [{"role": "user", "content": "q"}])
            self.assertEqual(r2.model, "google/gemini-2.5-flash")
            self.assertEqual(r2.text, "")
            self.assertFalse(r2.usage_known)
            self.assertEqual(calls[-1]["kwargs"], {"model_name": "google/gemini-2.5-flash"})

            calls.clear()
            sleeps.clear()
            mode[0] = "flaky"
            r3 = c_exp.generate("SYS", [{"role": "user", "content": "q"}])
            self.assertEqual(r3.text, "ok after retry")
            self.assertEqual(len(calls), 2)
            self.assertEqual(sleeps, [6.0])

            calls.clear()
            sleeps.clear()
            mode[0] = "permanent"
            with self.assertRaisesRegex(ValueError, "invalid model argument"):
                c_exp.generate("SYS", [{"role": "user", "content": "q"}])
            self.assertEqual(len(calls), 1)
            self.assertEqual(sleeps, [])

    def test_gemini_api_missing_sdk_alias_empty_usage_retryable_and_permanent(self) -> None:
        sleeps: List[float] = []

        # 1. Missing SDK raises clear RuntimeError immediately (0 retries)
        c_gem = GeminiAPIClient(api_key="gem-secret-abc", max_retries=3, sleep_fn=sleeps.append)
        real_import = builtins.__import__

        def block_genai(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "google.genai" or name.startswith("google.genai.") or name == "google":
                raise ImportError("No module named 'google.genai'")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=block_genai):
            with self.assertRaisesRegex(RuntimeError, "pip install google-genai"):
                c_gem.generate("SYS", [{"role": "user", "content": "hi"}])
        self.assertEqual(sleeps, [])

        # 2. Response model alias, missing usage -> usage_known=False, empty output, retryable vs permanent
        gem_calls: List[Dict[str, Any]] = []
        mode = ["ok_alias"]

        class _FakeStatusErr(RuntimeError):
            def __init__(self, msg: str, status_code: int) -> None:
                super().__init__(msg)
                self.status_code = status_code

        class _FakeGenAIClient:
            def __init__(self, api_key: str) -> None:
                self.api_key = api_key
                self.models = self

            def generate_content(self, model: str, contents: str, config: Any) -> Any:
                gem_calls.append({"model": model, "contents": contents, "config": config})
                if mode[0] == "ok_alias":
                    return types.SimpleNamespace(
                        text="gemini reply",
                        model_version="gemini-2.5-flash-001",
                        usage_metadata=types.SimpleNamespace(
                            prompt_token_count=11,
                            candidates_token_count=4,
                            total_token_count=15,
                        ),
                    )
                if mode[0] == "empty_no_usage":
                    return types.SimpleNamespace(text=None, usage_metadata=None)
                if mode[0] == "retry_503":
                    if len(gem_calls) == 1:
                        raise _FakeStatusErr("backend overloaded", 503)
                    return types.SimpleNamespace(
                        text="ok retry",
                        usage_metadata=types.SimpleNamespace(total_token_count=0),
                    )
                if mode[0] == "perm_403":
                    raise _FakeStatusErr("forbidden for key gem-secret-abc", 403)
                raise RuntimeError("unexpected")

        fake_types = types.SimpleNamespace(GenerateContentConfig=lambda **kw: dict(kw))
        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = _FakeGenAIClient
        fake_genai.types = fake_types
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai

        with patch.dict(
            "sys.modules",
            {"google": fake_google, "google.genai": fake_genai, "google.genai.types": fake_types},
        ):
            r1 = c_gem.generate(
                "SYS",
                [{"role": "user", "content": "hi"}],
                generation_config=GenerationConfig(temperature=0.4, max_tokens=2048),
            )
            self.assertEqual(r1.model, "gemini-2.5-flash-001")
            self.assertTrue(r1.usage_known)
            self.assertEqual(r1.total_tokens, 15)
            self.assertEqual(gem_calls[-1]["config"], {"temperature": 0.4, "max_output_tokens": 2048})

            mode[0] = "empty_no_usage"
            r2 = c_gem.generate("SYS", [{"role": "user", "content": "hi"}])
            self.assertEqual(r2.text, "")
            self.assertEqual(r2.model, "gemini-2.5-flash")
            self.assertFalse(r2.usage_known)

            gem_calls.clear()
            sleeps.clear()
            mode[0] = "retry_503"
            r3 = c_gem.generate("SYS", [{"role": "user", "content": "hi"}])
            self.assertEqual(r3.text, "ok retry")
            self.assertTrue(r3.usage_known)
            self.assertEqual(r3.total_tokens, 0)
            self.assertEqual(len(gem_calls), 2)
            self.assertEqual(sleeps, [6.0])

            gem_calls.clear()
            sleeps.clear()
            mode[0] = "perm_403"
            with self.assertRaises(RuntimeError) as ctx:
                c_gem.generate("SYS", [{"role": "user", "content": "hi"}])
            self.assertEqual(len(gem_calls), 1)
            self.assertEqual(sleeps, [])
            self.assertNotIn("gem-secret-abc", str(ctx.exception))
            self.assertIn("[REDACTED]", str(ctx.exception))

    def test_mock_records_turn_inputs_and_reports_distinguish_unknown_tokens_from_zero(self) -> None:
        task = _sample_task()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "linux"
            bdir = root / "build"
            (kdir / "drivers" / "rtc").mkdir(parents=True)
            bdir.mkdir(parents=True)
            (kdir / "drivers" / "rtc" / "lib.c").write_text(
                "int rtc_month_days(unsigned int m, unsigned int y) { return 31; }\n",
                encoding="utf-8",
            )

            gen_cfg = GenerationConfig(temperature=0.55, max_tokens=4096)

            # 1. MockLLMClient records turn-by-turn inputs + generation config for Baseline & Agent
            mock_zero = MockLLMClient(
                [
                    "```c\n#include <kunit/test.h>\nkunit_test_suite(b);\n```",
                    '{"action":"write_and_run_test","args":{}}\n```c\n#include <kunit/test.h>\nkunit_test_suite(a);\n```',
                    '{"action":"finish","args":{"summary":"done"}}',
                ],
                model="mock-zero-tokens",
                usage_known=True,
                total_tokens=0,
            )
            b_zero = run_baseline_task(
                task=task,
                llm=mock_zero,
                kernel_dir=kdir,
                output_test_path=root / "b_zero.c",
                evaluator_fn=lambda t, c: _ok_eval(t),
                generation_config=gen_cfg,
            )
            a_zero = run_agent_task(
                task=task,
                llm=mock_zero,
                kernel_dir=kdir,
                output_test_path=root / "a_zero.c",
                evaluator_fn=lambda t, c: _ok_eval(t),
                max_turns=4,
                verbose=False,
                generation_config=gen_cfg,
            )
            self.assertEqual(mock_zero.call_count, 3)
            self.assertEqual(len(mock_zero.recorded_requests), 3)
            for req in mock_zero.recorded_requests:
                self.assertEqual(req["temperature"], 0.55)
                self.assertEqual(req["max_tokens"], 4096)
            self.assertEqual(len(mock_zero.recorded_requests[1]["messages"]), 1)
            self.assertEqual(len(mock_zero.recorded_requests[2]["messages"]), 3)

            # Known 0 tokens vs Unknown tokens in metrics & Markdown report
            agg_zero = _aggregate_metrics([a_zero])
            self.assertTrue(agg_zero["token_usage_known"])
            self.assertEqual(agg_zero["reported_total_tokens"], 0)
            self.assertEqual(agg_zero["total_tokens"], 0)

            mock_unknown = MockLLMClient(
                ["```c\n#include <kunit/test.h>\nkunit_test_suite(u);\n```"],
                model="mock-unknown-tokens",
                usage_known=False,
            )
            b_unk = run_baseline_task(
                task=task,
                llm=mock_unknown,
                kernel_dir=kdir,
                output_test_path=root / "b_unk.c",
                evaluator_fn=lambda t, c: _ok_eval(t),
                generation_config=gen_cfg,
            )
            self.assertFalse(b_unk.token_usage_known)
            agg_unk = _aggregate_metrics([b_unk])
            self.assertFalse(agg_unk["token_usage_known"])
            self.assertIsNone(agg_unk["reported_total_tokens"])
            self.assertEqual(agg_unk["token_usage_unknown_tasks"], 1)

            meta = {
                "timestamp": "2026-12-18T00:00:00Z",
                "backend": "mock",
                "model": "mock-unknown-tokens",
                "selection": "custom",
                "max_turns": 4,
            }
            md_unknown = render_markdown_report(meta, [b_unk], [a_zero])
            self.assertIn("| Total Tokens | Unknown | 0 | — |", md_unknown)

            # 2. Changing GenerationConfig invalidates S1A checkpoint cache under on_conflict="error"
            out_dir = root / "exp_gen_cfg"
            llm_1 = MockLLMClient(
                ["```c\n#include <kunit/test.h>\nkunit_test_suite(s);\n```"],
                model="deepseek-chat",
            )
            llm_1.backend_name = "deepseek"
            with contextlib.redirect_stdout(io.StringIO()):
                run_benchmark_experiment(
                    tasks=[task],
                    llm=llm_1,
                    kernel_dir=kdir,
                    build_dir=bdir,
                    output_dir=out_dir,
                    modes=["baseline"],
                    evaluator_fn=lambda t, c: _ok_eval(t),
                    resume=True,
                    generation_config=GenerationConfig(temperature=0.2, max_tokens=16384),
                )
            with self.assertRaises(CheckpointConflictError) as cp_ctx:
                run_benchmark_experiment(
                    tasks=[task],
                    llm=llm_1,
                    kernel_dir=kdir,
                    build_dir=bdir,
                    output_dir=out_dir,
                    modes=["baseline"],
                    evaluator_fn=lambda t, c: _ok_eval(t),
                    resume=True,
                    generation_config=GenerationConfig(temperature=0.6, max_tokens=16384),
                )
            self.assertIn("llm.requested_temperature", cp_ctx.exception.conflicting_fields)


if __name__ == "__main__":
    unittest.main()
