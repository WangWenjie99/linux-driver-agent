"""Core LLM abstractions, generation config, retry helper, and secret sanitization (S5B).

Design invariants:
- Pure Python stdlib only: ZERO imports from `src.benchmark`, `src.agent`, `src.tools`,
  `src.kernel`, `src.evaluation`, `src.prompts`, or optional cloud SDKs.
- Explicit `GenerationConfig` distinguishes requested parameters from parameters
  actually forwarded to each backend (`EffectiveGenerationParams`).
- Token usage distinguishes unknown/unreported usage (`usage_known=False`) from real 0.
- Error messages and logs sanitize endpoint URLs (stripping userinfo/query/fragment)
  and scrub API keys so secrets never leak into logs or checkpoints.
"""

from __future__ import annotations

import dataclasses
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TypeVar


DEFAULT_TEMPERATURE: float = 0.2
DEFAULT_MAX_TOKENS: int = 16384

_T = TypeVar("_T")


@dataclass(frozen=True)
class GenerationConfig:
    """Explicit generation sampling configuration shared by single-shot and multi-turn paths."""

    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS

    def __post_init__(self) -> None:
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise ValueError(f"temperature must be a finite number, got {self.temperature!r}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature!r}")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise ValueError(f"max_tokens must be a positive integer, got {self.max_tokens!r}")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be > 0, got {self.max_tokens!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperature": float(self.temperature),
            "max_tokens": int(self.max_tokens),
        }


@dataclass(frozen=True)
class EffectiveGenerationParams:
    """Distinguishes requested generation parameters from what a backend actually sends."""

    requested_temperature: float
    requested_max_tokens: int
    forwarded_temperature: Optional[float]
    forwarded_max_tokens: Optional[int]
    omitted_reasons: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested_temperature": float(self.requested_temperature),
            "requested_max_tokens": int(self.requested_max_tokens),
            "forwarded_temperature": (
                float(self.forwarded_temperature) if self.forwarded_temperature is not None else None
            ),
            "forwarded_max_tokens": (
                int(self.forwarded_max_tokens) if self.forwarded_max_tokens is not None else None
            ),
            "omitted_reasons": dict(self.omitted_reasons),
        }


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
    usage_known: bool = True
    generation_params: Dict[str, Any] = field(default_factory=dict)


class BaseLLMClient:
    backend_name: str = "base"

    def resolve_generation_params(
        self,
        config: Optional[GenerationConfig] = None,
    ) -> EffectiveGenerationParams:
        """Return requested vs actually forwarded generation parameters for this backend."""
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
        raise NotImplementedError


def resolve_call_generation_config(
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    generation_config: Optional[GenerationConfig] = None,
) -> GenerationConfig:
    """Resolve an explicit GenerationConfig from either the object or legacy kwargs."""
    if generation_config is not None:
        return generation_config
    return GenerationConfig(temperature=float(temperature), max_tokens=int(max_tokens))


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


def sanitize_url_for_log(url: str) -> str:
    """Strip credentials, query strings, and fragments from a URL before logging or errors."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlsplit(raw)
    if not parsed.scheme or not parsed.netloc:
        return raw.split("?", 1)[0].split("#", 1)[0]
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    path = parsed.path or ""
    return f"{parsed.scheme.lower()}://{host}{port}{path}"


def redact_secret_text(text: str, secret: Optional[str]) -> str:
    """Scrub any literal occurrence of a configured API key from diagnostic strings."""
    if not text or not secret:
        return text
    cleaned = secret.strip()
    if not cleaned or cleaned.upper() == "EMPTY":
        return text
    return text.replace(cleaned, "[REDACTED]")


def run_with_retries(
    fn: Callable[[], _T],
    *,
    max_retries: int,
    retry_base_sec: float,
    is_retryable: Callable[[Exception], bool],
    error_prefix: str,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> _T:
    """Execute `fn` with exponential backoff ONLY for exceptions classified as retryable."""
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    last_err: Optional[Exception] = None
    attempts = max(0, int(max_retries)) + 1
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if is_retryable(exc) and attempt < attempts - 1:
                sleeper(float(retry_base_sec) * (2**attempt))
                continue
            if not is_retryable(exc):
                raise
            break
    assert last_err is not None
    raise RuntimeError(f"{error_prefix}: {last_err}") from last_err


def get_requested_model(llm: BaseLLMClient) -> Optional[str]:
    """Return the explicitly requested model name for an LLM client, or None if auto/unspecified."""
    raw = getattr(llm, "model", None)
    if raw is None:
        if getattr(llm, "backend_name", "") == "mock":
            return "mock-llm"
        return None
    cleaned = str(raw).strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    return cleaned
