"""Unified multi-backend LLM client for Linux-Driver-Agent.

Supported backends (switchable with a single `--backend` flag):
1. `colab_ai` (DEFAULT for Step 2):
   Uses Google Colab's built-in `google.colab.ai` library — zero API key required,
   directly uses the logged-in Google/Colab subscription Gemini quota.
2. `deepseek` / `openai_compat`:
   Pure stdlib HTTP client for OpenAI-compatible `/v1/chat/completions` endpoints:
   - DeepSeek API: `base_url="https://api.deepseek.com/v1"`, `model="deepseek-chat"` (or `deepseek-reasoner`),
     `api_key=$DEEPSEEK_API_KEY`
   - Colab local open-weight models (Step 3 vLLM / Ollama): `base_url="http://127.0.0.1:8000/v1"`
3. `gemini_api`:
   Optional Google AI Studio backend via `google-genai` SDK + `GEMINI_API_KEY`.
4. `mock`:
   Deterministic scripted responses for fast local unit tests on macOS.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class LLMResponse:
    text: str
    model: str
    backend: str
    latency_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_text: str = ""
    raw_meta: Dict[str, Any] = field(default_factory=dict)


class BaseLLMClient:
    backend_name: str = "base"

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        raise NotImplementedError


def _format_transcript_prompt(system_prompt: str, messages: List[Dict[str, str]]) -> str:
    """Flatten system + multi-turn chat messages into a clean prompt for text-only backends."""
    parts = [f"### SYSTEM INSTRUCTIONS\n{system_prompt.strip()}"]
    for msg in messages:
        role = msg.get("role", "user").upper()
        content = msg.get("content", "").strip()
        parts.append(f"### {role}\n{content}")
    parts.append(
        "### ASSISTANT\n"
        "(Respond with ONLY ONE action for this single turn, then STOP. "
        "Do NOT generate any '### USER' or 'Tool result' lines.)"
    )
    return "\n\n".join(parts)


class ColabAIClient(BaseLLMClient):
    """Zero-API-key client powered by Google Colab's built-in `google.colab.ai`."""

    backend_name = "colab_ai"

    def __init__(
        self,
        model: Optional[str] = None,
        max_retries: int = 3,
        retry_base_sec: float = 6.0,
    ) -> None:
        self.model = None if (not model or model == "auto") else model
        self.max_retries = max_retries
        self.retry_base_sec = retry_base_sec

    def _import_colab_ai(self):
        try:
            from google.colab import ai  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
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
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        del temperature, max_tokens  # google.colab.ai exposes generate_text(prompt, model_name=...)
        ai = self._import_colab_ai()
        prompt = _format_transcript_prompt(system_prompt, messages)

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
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
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    sleep_s = self.retry_base_sec * (2**attempt)
                    time.sleep(sleep_s)
                else:
                    break
        raise RuntimeError(f"colab_ai call failed after retries: {last_err}") from last_err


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
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.retry_base_sec = retry_base_sec

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        chat_messages = [{"role": "system", "content": system_prompt}] + [
            {"role": m["role"], "content": m["content"]} for m in messages
        ]
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages,
            "max_tokens": max_tokens,
        }
        # DeepSeek reasoner ignores/rejects temperature in some versions; only send if non-reasoner
        if "reasoner" not in self.model.lower():
            body["temperature"] = temperature

        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                elapsed = round(time.monotonic() - t0, 2)
                parsed = json.loads(raw)
                choice_msg = parsed["choices"][0]["message"]
                content = choice_msg.get("content") or ""
                reasoning = choice_msg.get("reasoning_content") or ""
                usage = parsed.get("usage") or {}
                return LLMResponse(
                    text=content,
                    model=parsed.get("model", self.model),
                    backend=self.backend_name,
                    latency_seconds=elapsed,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    total_tokens=int(usage.get("total_tokens", 0)),
                    reasoning_text=reasoning,
                )
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")[:500]
                last_err = RuntimeError(f"HTTP {exc.code} from {url}: {err_body}")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(self.retry_base_sec * (2**attempt))
                    continue
                raise last_err from exc
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_base_sec * (2**attempt))
                    continue
                break
        raise RuntimeError(f"OpenAI-compatible API call failed: {last_err}") from last_err


class GeminiAPIClient(BaseLLMClient):
    """Optional Google AI Studio client via official `google-genai` SDK."""

    backend_name = "gemini_api"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        max_retries: int = 3,
        retry_base_sec: float = 6.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.max_retries = max_retries
        self.retry_base_sec = retry_base_sec
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for backend='gemini_api'.")

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install official SDK first: pip install google-genai") from exc

        client = genai.Client(api_key=self.api_key)
        prompt = _format_transcript_prompt(system_prompt, messages)
        cfg = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                resp = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=cfg,
                )
                elapsed = round(time.monotonic() - t0, 2)
                usage = getattr(resp, "usage_metadata", None)
                return LLMResponse(
                    text=getattr(resp, "text", "") or "",
                    model=self.model,
                    backend=self.backend_name,
                    latency_seconds=elapsed,
                    prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                    completion_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                    total_tokens=int(getattr(usage, "total_token_count", 0) or 0),
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_base_sec * (2**attempt))
                else:
                    break
        raise RuntimeError(f"gemini_api call failed: {last_err}") from last_err


class MockLLMClient(BaseLLMClient):
    """Scripted mock LLM client for local macOS unit tests."""

    backend_name = "mock"

    def __init__(self, responses: List[str] | Callable[[int, List[Dict[str, str]]], str]) -> None:
        self._responses = responses
        self.call_count = 0

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        del system_prompt, temperature, max_tokens
        idx = self.call_count
        self.call_count += 1
        if callable(self._responses):
            text = self._responses(idx, messages)
        else:
            text = self._responses[min(idx, len(self._responses) - 1)]
        return LLMResponse(text=text, model="mock-llm", backend=self.backend_name, latency_seconds=0.01)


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
