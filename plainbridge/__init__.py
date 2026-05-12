"""PlainBridge — local-first document understanding and dialogue rehearsal.

This package converts a hard-to-understand life document (text now, photo later)
into a validated, plain-language structure: summary, next steps, questions to ask,
risk flags, and roleplay practice lines. Gemma 4 produces a single function call;
this package is the schema, validator, prompt builder, and model runner around it.

The design constraint from the ideation record: Gemma 4 must be technically
necessary (structured multilingual reasoning + function calling), not decorative,
and the app must never frame output as legal, medical, or financial advice.
"""

from __future__ import annotations

__all__ = [
    "PlainBridgeResult",
    "ValidationError",
    "validate_call",
    "build_prompt",
    "PLAINBRIDGE_TOOL",
]

from .schema import PlainBridgeResult, ValidationError, validate_call, PLAINBRIDGE_TOOL
from .prompt import build_prompt
