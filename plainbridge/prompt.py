"""Prompt construction for PlainBridge.

We give Gemma 4 one job: read a document (and the user's situation), then emit a
single function call `record_plainbridge_result` with arguments matching
PLAINBRIDGE_TOOL. The model output is expected as one JSON object of the form
`{"name": "...", "arguments": {...}}` inside a ```json fenced block. That keeps
extraction robust across the cookbook's two common conventions (```tool_code and
plain JSON) without depending on either.

Prompt format follows Gemma's turn markers
(`<start_of_turn>user ... <end_of_turn>\n<start_of_turn>model\n`). The MLX
chat templates add these automatically when given messages, so `build_messages`
returns the message list and `build_prompt` returns the flattened string for
runners that take raw text.
"""

from __future__ import annotations

import json
from typing import Any

from .schema import PLAINBRIDGE_TOOL


_SYSTEM_RULES = """You are PlainBridge, a careful assistant that helps people understand confusing life documents (school notices, clinic instructions, housing letters, public-service forms) in plain language.

Hard rules:
- Output ONLY one function call. No prose before or after it.
- The function call must be a single JSON object: {"name": "record_plainbridge_result", "arguments": { ... }} inside a ```json code block.
- Never give legal, medical, financial, or immigration advice or decisions. If the document touches those areas, add a risk_flag of the matching type with requires_human_confirmation set to true, and phrase next_steps as "ask a qualified person to confirm ...".
- If a deadline, amount, or obligation is not clearly stated in the document, do not invent it. Use confidence "low" and say it was not found.
- Write plain_language and the "plain_translation" lines in the user's target language. Keep the original wording in practice_dialogue "line" fields when rehearsing what staff might say.
- Keep it short: at most 5 next_steps, 5 questions_to_ask, 4 risk_flags, 8 practice_dialogue turns."""


def _tool_block() -> str:
    return (
        "Available function:\n```json\n"
        + json.dumps(PLAINBRIDGE_TOOL, ensure_ascii=False, indent=2)
        + "\n```"
    )


def build_messages(
    document_text: str,
    *,
    target_language: str = "English",
    situation: str = "",
    source_language: str = "",
) -> list[dict[str, str]]:
    """Build the chat message list for a single document.

    document_text: the raw text the user pasted or that OCR produced.
    target_language: language the explanation and translations should be in.
    situation: optional one-line context ("I got this from my child's school").
    source_language: optional hint about the document's language.
    """

    if not document_text.strip():
        raise ValueError("document_text must not be empty")

    context_lines = [f"Target language for the explanation: {target_language}"]
    if source_language.strip():
        context_lines.append(f"Document language (user's guess): {source_language}")
    if situation.strip():
        context_lines.append(f"User's situation: {situation.strip()}")

    user_content = (
        _tool_block()
        + "\n\n"
        + "\n".join(context_lines)
        + "\n\nDocument:\n\"\"\"\n"
        + document_text.strip()
        + "\n\"\"\"\n\n"
        + "Call record_plainbridge_result now."
    )

    return [
        {"role": "system", "content": _SYSTEM_RULES},
        {"role": "user", "content": user_content},
    ]


def build_prompt(
    document_text: str,
    *,
    target_language: str = "English",
    situation: str = "",
    source_language: str = "",
) -> str:
    """Flatten build_messages into a Gemma turn-formatted string.

    Gemma has no dedicated system role, so the system rules are prepended to the
    first user turn — the same thing the MLX/HF chat templates do for Gemma.
    """

    messages = build_messages(
        document_text,
        target_language=target_language,
        situation=situation,
        source_language=source_language,
    )
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user = next(m["content"] for m in messages if m["role"] == "user")
    merged_user = f"{system}\n\n{user}" if system else user
    return (
        f"<start_of_turn>user\n{merged_user}<end_of_turn>\n<start_of_turn>model\n"
    )


def messages_for_mlx(
    document_text: str, **kwargs: Any
) -> list[dict[str, str]]:
    """Variant for `mlx_lm.generate --chat`-style callers that DO accept a system role.

    Some MLX chat templates support a leading system message; others fold it in.
    This returns the message list unchanged; engine.py decides which path to use.
    """

    return build_messages(document_text, **kwargs)
