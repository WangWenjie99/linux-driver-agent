"""OpenAI-compatible `/v1/chat/completions` adapter shared by DeepSeek & vLLM/Ollama (S5B)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from src.llm.base import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    BaseLLMClient,
    EffectiveGenerationParams,
    GenerationConfig,
    LLMResponse,
    redact_secret_text,
    resolve_call_generation_config,
    run_with_retries,
    sanitize_url_for_log,
)


RETRYABLE_HTTP_STATUS_CODES = (429, 500, 502, 503, 504)


class _PermanentHTTPError(RuntimeError):
    """Non-retryable HTTP error (e.g., 400/401/403/404) raised immediately without retry."""


class _RetryableHTTPError(RuntimeError):
    """Transient HTTP error (429/5xx) eligible for exponential backoff retry."""


def _parse_int_or_none(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


class OpenAICompatClient(BaseLLMClient):
    """Stdlib HTTP client for DeepSeek API and any OpenAI-compatible server (vLLM/Ollama)."""

    backend_name = "openai_compat"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: Optional[str] = None,
        timeout_sec: int = 180,
        max_retries: int = 3,
        retry_base_sec: float = 4.0,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.retry_base_sec = retry_base_sec
        self._sleep_fn = sleep_fn

    def resolve_generation_params(
        self,
        config: Optional[GenerationConfig] = None,
    ) -> EffectiveGenerationParams:
        cfg = config if config is not None else GenerationConfig()
        is_reasoner = "reasoner" in (self.model or "").lower()
        if is_reasoner:
            return EffectiveGenerationParams(
                requested_temperature=float(cfg.temperature),
                requested_max_tokens=int(cfg.max_tokens),
                forwarded_temperature=None,
                forwarded_max_tokens=int(cfg.max_tokens),
                omitted_reasons={
                    "temperature": "omitted for reasoner model variants that ignore/reject temperature"
                },
            )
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
        url = f"{self.base_url}/chat/completions"
        safe_url = sanitize_url_for_log(url)

        chat_messages = [{"role": "system", "content": system_prompt}] + [
            {"role": m["role"], "content": m["content"]} for m in messages
        ]
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages,
            "max_tokens": params.forwarded_max_tokens,
        }
        if params.forwarded_temperature is not None:
            body["temperature"] = params.forwarded_temperature

        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        def _single_call() -> LLMResponse:
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                err_body = redact_secret_text(
                    exc.read().decode("utf-8", errors="ignore")[:500], self.api_key
                )
                msg = f"HTTP {exc.code} from {safe_url}: {err_body}"
                if exc.code in RETRYABLE_HTTP_STATUS_CODES:
                    raise _RetryableHTTPError(msg) from exc
                raise _PermanentHTTPError(msg) from exc
            except urllib.error.URLError as exc:
                reason = redact_secret_text(str(exc.reason), self.api_key)
                raise _RetryableHTTPError(f"Network error from {safe_url}: {reason}") from exc

            elapsed = round(time.monotonic() - t0, 2)
            parsed = json.loads(raw)
            choices = parsed.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"OpenAI-compatible response from {safe_url} missing choices")
            choice_msg = choices[0].get("message") or {}
            content = choice_msg.get("content")
            text = str(content) if content is not None else ""
            reasoning = str(choice_msg.get("reasoning_content") or "")

            usage = parsed.get("usage")
            if isinstance(usage, dict) and usage:
                p_tok = _parse_int_or_none(usage.get("prompt_tokens"))
                c_tok = _parse_int_or_none(usage.get("completion_tokens"))
                t_tok = _parse_int_or_none(usage.get("total_tokens"))
                if t_tok is None and p_tok is not None and c_tok is not None:
                    t_tok = p_tok + c_tok
                usage_known = t_tok is not None
                prompt_tokens = p_tok or 0
                completion_tokens = c_tok or 0
                total_tokens = t_tok or 0
            else:
                usage_known = False
                prompt_tokens = 0
                completion_tokens = 0
                total_tokens = 0

            resp_model = parsed.get("model") or self.model
            return LLMResponse(
                text=text,
                model=str(resp_model),
                backend=self.backend_name,
                latency_seconds=elapsed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                reasoning_text=reasoning,
                usage_known=usage_known,
                generation_params=params.to_dict(),
                raw_meta={
                    "endpoint": safe_url,
                    "requested_model": self.model,
                    "usage_known": usage_known,
                },
            )

        def _is_retryable(exc: Exception) -> bool:
            if isinstance(exc, (_PermanentHTTPError, ValueError, KeyError, TypeError)):
                return False
            return isinstance(exc, (_RetryableHTTPError, TimeoutError, OSError))

        return run_with_retries(
            _single_call,
            max_retries=self.max_retries,
            retry_base_sec=self.retry_base_sec,
            is_retryable=_is_retryable,
            error_prefix="OpenAI-compatible API call failed",
            sleep_fn=self._sleep_fn,
        )
