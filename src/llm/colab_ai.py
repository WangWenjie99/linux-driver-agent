"""Google Colab built-in `google.colab.ai` adapter (S5B)."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

from src.llm.base import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    BaseLLMClient,
    EffectiveGenerationParams,
    GenerationConfig,
    LLMResponse,
    _format_transcript_prompt,
    resolve_call_generation_config,
    run_with_retries,
)


class _MissingColabSDKError(RuntimeError):
    """Raised immediately when google.colab.ai is unavailable outside Colab."""


def _is_colab_error_retryable(exc: Exception) -> bool:
    if isinstance(exc, (_MissingColabSDKError, ValueError, TypeError, PermissionError, KeyError)):
        return False
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in (400, 401, 403, 404):
        return False
    return True


class ColabAIClient(BaseLLMClient):
    """Zero-API-key client powered by Google Colab's built-in `google.colab.ai`."""

    backend_name = "colab_ai"

    def __init__(
        self,
        model: Optional[str] = None,
        max_retries: int = 3,
        retry_base_sec: float = 6.0,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.model = None if (not model or model == "auto") else model
        self.max_retries = max_retries
        self.retry_base_sec = retry_base_sec
        self._sleep_fn = sleep_fn

    def resolve_generation_params(
        self,
        config: Optional[GenerationConfig] = None,
    ) -> EffectiveGenerationParams:
        cfg = config if config is not None else GenerationConfig()
        return EffectiveGenerationParams(
            requested_temperature=float(cfg.temperature),
            requested_max_tokens=int(cfg.max_tokens),
            forwarded_temperature=None,
            forwarded_max_tokens=None,
            omitted_reasons={
                "temperature": "google.colab.ai.generate_text does not accept temperature",
                "max_tokens": "google.colab.ai.generate_text does not accept max_tokens",
            },
        )

    def _import_colab_ai(self):
        try:
            from google.colab import ai  # type: ignore
        except ImportError as exc:
            raise _MissingColabSDKError(
                "google.colab.ai is only available inside Google Colab! "
                "For local or DeepSeek runs, pass `--backend deepseek` or `--backend openai_compat`."
            ) from exc
        return ai

    def list_available_models(self) -> List[str]:
        ai = self._import_colab_ai()
        return list(ai.list_models())

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        *,
        generation_config: Optional[GenerationConfig] = None,
    ) -> LLMResponse:
        cfg = resolve_call_generation_config(temperature, max_tokens, generation_config)
        params = self.resolve_generation_params(cfg)
        ai = self._import_colab_ai()
        prompt = _format_transcript_prompt(system_prompt, messages)

        def _single_call() -> LLMResponse:
            t0 = time.monotonic()
            if self.model:
                text = ai.generate_text(prompt, model_name=self.model)
                used_model = self.model
            else:
                text = ai.generate_text(prompt)
                used_model = "colab_ai_default"
            elapsed = round(time.monotonic() - t0, 2)
            return LLMResponse(
                text=str(text or ""),
                model=used_model,
                backend=self.backend_name,
                latency_seconds=elapsed,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                usage_known=False,
                generation_params=params.to_dict(),
                raw_meta={"usage_known": False},
            )

        return run_with_retries(
            _single_call,
            max_retries=self.max_retries,
            retry_base_sec=self.retry_base_sec,
            is_retryable=_is_colab_error_retryable,
            error_prefix="colab_ai call failed after retries",
            sleep_fn=self._sleep_fn,
        )
