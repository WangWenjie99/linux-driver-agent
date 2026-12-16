"""Robust parser for hybrid JSON action + fenced C code block Agent outputs.

Why hybrid format?
Embedding 150+ lines of C code (with quotes, tabs, backslashes, and newlines) inside a JSON
string frequently causes LLMs to break JSON escaping. Putting the action header in a tiny
```json``` block and the C test source in a following ```c``` fenced block is 100% immune
to escaping errors across Gemini, DeepSeek, and open-weight Qwen-Coder models.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
C_FENCE_RE = re.compile(r"```(?:c|cpp|C)\s*\n(.*?)```", re.DOTALL)
ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
HALLUCINATED_TURN_RE = re.compile(
    r"(?m)^\s*(?:###\s*(?:USER|SYSTEM|ASSISTANT)\b|Tool result\s*\()",
    re.IGNORECASE,
)


def strip_reasoning_tags(text: str) -> Tuple[str, str]:
    """Strip <think>...</think> reasoning tags (Qwen3 / DeepSeek-R1) and return (clean, reasoning)."""
    raw = text or ""
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            thoughts.append(inner)
        return ""

    cleaned = THINK_BLOCK_RE.sub(_collect, raw)
    # If an unclosed <think> appeared BEFORE any json/c code fence, drop only the leading unclosed tag
    if "<think>" in cleaned.lower():
        m = UNCLOSED_THINK_RE.search(cleaned)
        if m:
            before = cleaned[: m.start()].strip()
            if before:
                thoughts.append(m.group(0)[7:].strip())
                cleaned = before
    return cleaned.strip(), "\n\n".join(thoughts).strip()


def strip_hallucinated_continuation(text: str) -> str:
    """Truncate text if a text-only LLM hallucinated subsequent turns (e.g. '### USER')."""
    raw, _ = strip_reasoning_tags(text)
    m = HALLUCINATED_TURN_RE.search(raw)
    if m and m.start() > 0:
        return raw[: m.start()].strip()
    return raw


@dataclass
class ParsedAction:
    thought: str
    action: str
    args: Dict[str, Any] = field(default_factory=dict)
    parse_error: Optional[str] = None


def extract_c_code_block(text: str) -> Optional[str]:
    """Extract the largest C fenced code block (used by both Baseline and write_test_file)."""
    c_blocks = [m.group(1).strip() for m in C_FENCE_RE.finditer(text) if m.group(1).strip()]
    if c_blocks:
        # Prefer the block that looks like a KUnit C file, or the longest C block
        kunit_blocks = [b for b in c_blocks if "kunit" in b.lower() or "#include" in b]
        return max(kunit_blocks or c_blocks, key=len)

    # Fallback: any non-json fenced block containing `#include`
    for m in ANY_FENCE_RE.finditer(text):
        body = m.group(1).strip()
        if "#include" in body and not body.startswith("{"):
            return body
    return None


def _try_parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    raw = raw.strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Try locating balanced first JSON object containing `"action"`
    start = raw.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = raw[start : i + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict) and "action" in obj:
                                return obj
                        except json.JSONDecodeError:
                            break
                        break
        start = raw.find("{", start + 1)
    return None


def parse_agent_output(text: str) -> ParsedAction:
    """Parse an LLM turn into a structured ParsedAction (truncated to a single turn)."""
    raw = strip_hallucinated_continuation(text)
    c_code = extract_c_code_block(raw)

    # 1. Try fenced ```json ... ``` blocks first (only take the FIRST valid action block)
    action_obj: Optional[Dict[str, Any]] = None
    for m in JSON_FENCE_RE.finditer(raw):
        obj = _try_parse_json_object(m.group(1))
        if obj and "action" in obj:
            action_obj = obj
            break

    # 2. Try raw inline JSON object
    if action_obj is None:
        action_obj = _try_parse_json_object(raw)

    if action_obj is not None:
        action = str(action_obj.get("action", "")).strip()
        thought = str(action_obj.get("thought", "")).strip()
        args = action_obj.get("args")
        if not isinstance(args, dict):
            args = {}

        # Attach fenced C block for write_test_file / write_and_run_test when code wasn't embedded in JSON
        if action in ("write_test_file", "write_and_run_test"):
            if not str(args.get("code", "")).strip() and c_code:
                args = dict(args)
                args["code"] = c_code
            if not str(args.get("code", "")).strip():
                has_unclosed_c = bool(re.search(r"```(?:c|cpp|C)\s*\n", raw))
                err_msg = (
                    f"OUTPUT TRUNCATED: Your ```c block for '{action}' was cut off before the closing ``` fence. "
                    "Make your test file more concise (under 450 lines) and include the closing ``` fence."
                    if has_unclosed_c
                    else (
                        f"Action '{action}' requires a ```c ... ``` code block immediately "
                        "after the JSON block."
                    )
                )
                return ParsedAction(
                    thought=thought,
                    action="",
                    args={},
                    parse_error=err_msg,
                )
        return ParsedAction(thought=thought, action=action, args=args)

    # 3. Graceful fallback: model emitted a KUnit ```c``` block (even if JSON header failed)
    if c_code and ("<kunit/test.h>" in c_code or "kunit_test_suite" in c_code):
        return ParsedAction(
            thought="(Recovered fenced C test block directly)",
            action="write_test_file",
            args={"code": c_code},
        )

    return ParsedAction(
        thought="",
        action="",
        args={},
        parse_error=(
            "Could not parse a valid JSON action block. Please respond with a ```json block "
            'containing {"thought": "...", "action": "...", "args": {...}}.'
        ),
    )
