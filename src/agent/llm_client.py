"""Backward-compatible re-export shell for multi-backend LLM clients (S5B).

All LLM abstractions, generation configs, and provider adapters now live in `src.llm`.
This module re-exports the exact same classes and factory functions so existing imports
(`from src.agent.llm_client import ...`) continue working without change.
"""

from __future__ import annotations

from src.llm import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    BaseLLMClient,
    ColabAIClient,
    EffectiveGenerationParams,
    GeminiAPIClient,
    GenerationConfig,
    LLMResponse,
    MockLLMClient,
    OpenAICompatClient,
    _format_transcript_prompt,
    create_llm_client,
    get_requested_model,
    redact_secret_text,
    resolve_call_generation_config,
    run_with_retries,
    sanitize_url_for_log,
)

__all__ = [
    "BaseLLMClient",
    "ColabAIClient",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TEMPERATURE",
    "EffectiveGenerationParams",
    "GeminiAPIClient",
    "GenerationConfig",
    "LLMResponse",
    "MockLLMClient",
    "OpenAICompatClient",
    "_format_transcript_prompt",
    "create_llm_client",
    "get_requested_model",
    "redact_secret_text",
    "resolve_call_generation_config",
    "run_with_retries",
    "sanitize_url_for_log",
]
