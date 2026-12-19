"""Factory for constructing configured multi-backend LLM clients (S5B)."""

from __future__ import annotations

import os
from typing import Optional

from src.llm.base import BaseLLMClient
from src.llm.colab_ai import ColabAIClient
from src.llm.gemini_api import GeminiAPIClient
from src.llm.openai_compat import OpenAICompatClient


def create_llm_client(
    backend: str = "colab_ai",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> BaseLLMClient:
    """Factory for creating a configured LLM client."""
    b = backend.lower().strip()
    if b == "colab_ai":
        return ColabAIClient(model=model)
    if b == "deepseek":
        key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not key:
            raise ValueError(
                "DEEPSEEK_API_KEY not found! Set it in Colab Secrets or pass --api-key."
            )
        client = OpenAICompatClient(
            model=model or "deepseek-chat",
            base_url=base_url or "https://api.deepseek.com/v1",
            api_key=key,
        )
        client.backend_name = "deepseek"
        return client
    if b == "openai_compat":
        if not base_url:
            raise ValueError("--base-url is required for backend='openai_compat'.")
        return OpenAICompatClient(
            model=model or "Qwen/Qwen2.5-Coder-14B-Instruct",
            base_url=base_url,
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
        )
    if b == "gemini_api":
        return GeminiAPIClient(model=model or "gemini-2.5-flash", api_key=api_key)
    raise ValueError(
        f"Unsupported backend '{backend}'. Choose from: colab_ai, deepseek, openai_compat, gemini_api."
    )
