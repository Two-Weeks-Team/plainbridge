"""Extract the `record_plainbridge_result` call from raw Gemma 4 output.

A 2B-class model will sometimes wrap the JSON in a ```json or ```tool_code
fence, sometimes emit it bare, sometimes add a stray sentence. We try, in order:

1. fenced code blocks (```json / ```tool_code / ```), newest-style first;
2. the first balanced `{ ... }` span in the text.

Then we accept either the call envelope `{"name": ..., "arguments": {...}}` or a
bare arguments object (some templates drop the envelope). The result is handed to
schema.validate_call, which is the real gate.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .schema import PLAINBRIDGE_TOOL, PlainBridgeResult, ValidationError, validate_call


_FENCE_RE = re.compile(
    r"```(?:json|tool_code|python|tool_call)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_NAME = PLAINBRIDGE_TOOL["name"]


class ExtractionError(ValueError):
    """Raised when no parseable function call can be found in model output."""


def _iter_balanced_objects(text: str):
    """Yield substrings that are balanced `{...}` spans (ignoring braces in strings)."""

    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    yield text[start : i + 1]


def _candidate_json_strings(text: str) -> list[str]:
    candidates: list[str] = []
    for match in _FENCE_RE.finditer(text):
        body = match.group(1).strip()
        if body:
            candidates.append(body)
    candidates.extend(_iter_balanced_objects(text))
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def _arguments_from_obj(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    # Envelope form: {"name": ..., "arguments": {...}} (also tolerate "parameters").
    name = obj.get("name")
    if isinstance(name, str) and name == _TOOL_NAME:
        args = obj.get("arguments")
        if args is None:
            args = obj.get("parameters")
        if isinstance(args, dict):
            return args
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    # Bare arguments form: looks like the schema's top-level keys.
    if "document_summary" in obj and "next_steps" in obj:
        return obj
    # OpenAI-ish tool_calls list nested inside.
    tool_calls = obj.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if isinstance(fn, dict):
                inner = _arguments_from_obj(fn)
                if inner is not None:
                    return inner
    return None


def extract_arguments(model_output: str) -> dict[str, Any]:
    """Return the raw arguments dict for record_plainbridge_result, unvalidated."""

    if not isinstance(model_output, str) or not model_output.strip():
        raise ExtractionError("empty model output")
    last_error: str | None = None
    for candidate in _candidate_json_strings(model_output):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = str(exc)
            continue
        args = _arguments_from_obj(obj)
        if args is not None:
            return args
    if last_error:
        raise ExtractionError(f"no valid record_plainbridge_result call (last JSON error: {last_error})")
    raise ExtractionError("no record_plainbridge_result call found in model output")


def parse_result(model_output: str) -> PlainBridgeResult:
    """Extract and validate in one step. Raises ExtractionError or ValidationError."""

    return validate_call(extract_arguments(model_output))


__all__ = ["ExtractionError", "extract_arguments", "parse_result", "ValidationError"]
