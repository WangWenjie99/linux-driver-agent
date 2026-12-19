"""Deterministic scripted Mock LLM client with request-history recording (S5B)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from src.llm.base import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    BaseLLMClient,
    EffectiveGenerationParams,
    GenerationConfig,
    LLMResponse,
    resolve_call_generation_config,
)


class MockLLMClient(BaseLLMClient):
    """Scripted mock LLM client for local macOS unit tests.

    Records every call's system prompt, turn messages, and generation config in
    `recorded_requests` so tests can inspect request counts and turn-by-turn inputs.
    """

    backend_name = "mock"

    def __init__(
        self,
        responses: List[str] | Callable[[int, List[Dict[str, str]]], str],
        model: str = "mock-llm",
        *,
        usage_known: bool = True,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        self._responses = responses
        self.model = model
        self.call_count = 0
        self.usage_known = bool(usage_known)
        self._prompt_tokens = int(prompt_tokens)
        self._completion_tokens = int(completion_tokens)
        self._total_tokens = int(total_tokens)
        self.recorded_requests: List[Dict[str, Any]] = []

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
                "temperature": "mock backend returns scripted responses",
                "max_tokens": "mock backend returns scripted responses",
            },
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
        idx = self.call_count
        self.call_count += 1
        self.recorded_requests.append(
            {
                "call_index": idx,
                "system_prompt": system_prompt,
                "messages": [dict(m) for m in messages],
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
                "generation_params": params.to_dict(),
            }
        )
        if callable(self._responses):
            text = self._responses(idx, messages)
        else:
            text = self._responses[min(idx, len(self._responses) - 1)]
        return LLMResponse(
            text=text,
            model=self.model,
            backend=self.backend_name,
            latency_seconds=0.01,
            prompt_tokens=self._prompt_tokens if self.usage_known else 0,
            completion_tokens=self._completion_tokens if self.usage_known else 0,
            total_tokens=self._total_tokens if self.usage_known else 0,
            usage_known=self.usage_known,
            generation_params=params.to_dict(),
        )
