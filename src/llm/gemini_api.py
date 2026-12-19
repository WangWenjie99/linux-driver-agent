"""Optional Google AI Studio (`google-genai` SDK) adapter (S5B)."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional

from src.llm.base import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    BaseLLMClient,
    EffectiveGenerationParams,
    GenerationConfig,
    LLMResponse,
    _format_transcript_prompt,
    redact_secret_text,
    resolve_call_generation_config,
    run_with_retries,
)


class _MissingGeminiSDKError(RuntimeError):
    """Raised immediately when google-genai is not installed."""


class _PermanentGeminiError(RuntimeError):
    """Non-retryable Gemini API error (e.g., 400/401/403/404)."""


def _parse_optional_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _is_gemini_error_retryable(exc: Exception) -> bool:
    if isinstance(
        exc,
        (_MissingGeminiSDKError, _PermanentGeminiError, ValueError, TypeError, PermissionError),
    ):
        return False
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in (400, 401, 403, 404):
        return False
    return True


class GeminiAPIClient(BaseLLMClient):
    """Optional Google AI Studio client via official `google-genai` SDK."""

    backend_name = "gemini_api"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        max_retries: int = 3,
        retry_base_sec: float = 6.0,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.max_retries = max_retries
        self.retry_base_sec = retry_base_sec
        self._sleep_fn = sleep_fn
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for backend='gemini_api'.")

    def resolve_generation_params(
        self,
        config: Optional[GenerationConfig] = None,
    ) -> EffectiveGenerationParams:
        cfg = config if config is not None else GenerationConfig()
        return EffectiveGenerationParams(
            requested_temperature=float(cfg.temperature),
            requested_max_tokens=int(cfg.max_tokens),
            forwarded_temperature=float(cfg.temperature),
            forwarded_max_tokens=int(cfg.max_tokens),
        )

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

        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore
        except ImportError as exc:
            raise _MissingGeminiSDKError(
                "Install official SDK first: pip install google-genai"
            ) from exc

        client = genai.Client(api_key=self.api_key)
        prompt = _format_transcript_prompt(system_prompt, messages)
        gen_cfg = types.GenerateContentConfig(
            temperature=params.forwarded_temperature,
            max_output_tokens=params.forwarded_max_tokens,
        )

        def _single_call() -> LLMResponse:
            t0 = time.monotonic()
            try:
                resp = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=gen_cfg,
                )
            except Exception as exc:
                status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                safe_msg = redact_secret_text(str(exc), self.api_key)
                if isinstance(status, int) and status in (400, 401, 403, 404):
                    raise _PermanentGeminiError(f"gemini_api HTTP {status}: {safe_msg}") from exc
                if safe_msg != str(exc):
                    raise RuntimeError(safe_msg) from exc
                raise

            elapsed = round(time.monotonic() - t0, 2)
            usage = getattr(resp, "usage_metadata", None)
            p_tok = _parse_optional_int(getattr(usage, "prompt_token_count", None))
            c_tok = _parse_optional_int(getattr(usage, "candidates_token_count", None))
            t_tok = _parse_optional_int(getattr(usage, "total_token_count", None))
            if t_tok is None and p_tok is not None and c_tok is not None:
                t_tok = p_tok + c_tok
            usage_known = t_tok is not None
            resp_model = getattr(resp, "model_version", None) or self.model
            return LLMResponse(
                text=str(getattr(resp, "text", None) or ""),
                model=str(resp_model),
                backend=self.backend_name,
                latency_seconds=elapsed,
                prompt_tokens=p_tok or 0,
                completion_tokens=c_tok or 0,
                total_tokens=t_tok or 0,
                usage_known=usage_known,
                generation_params=params.to_dict(),
                raw_meta={
                    "requested_model": self.model,
                    "usage_known": usage_known,
                },
            )

        return run_with_retries(
            _single_call,
            max_retries=self.max_retries,
            retry_base_sec=self.retry_base_sec,
            is_retryable=_is_gemini_error_retryable,
            error_prefix="gemini_api call failed",
            sleep_fn=self._sleep_fn,
        )
