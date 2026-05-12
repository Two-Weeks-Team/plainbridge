"""PlainBridge output schema and validator.

Gemma 4 is asked to emit exactly one `record_plainbridge_result` function call.
The arguments of that call must match the structure defined here. We validate
application-side because a 2B-class local model will occasionally drift on
enum values, required keys, or types — the demo and the writeup both depend on
the output being trustworthy, so nothing reaches the UI unvalidated.

No third-party dependencies: this mirrors the stdlib-only style of ../../tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


CONFIDENCE_VALUES = ("low", "medium", "high")
RISK_TYPES = (
    "legal",
    "medical",
    "financial",
    "identity",
    "deadline",
    "translation_uncertainty",
)
ROLEPLAY_ROLES = ("user", "staff")

# The function/tool schema handed to Gemma 4. Kept close to the cookbook's
# function-calling-gemma4 notebook shape: a name, a description, and a JSON-schema
# `parameters` object. The model sees this verbatim in the prompt.
PLAINBRIDGE_TOOL: dict[str, Any] = {
    "name": "record_plainbridge_result",
    "description": (
        "Record a structured, plain-language understanding of one life document "
        "or situation: what it is, what the person must do next, what to ask, "
        "what is uncertain or out of scope, and short practice dialogue. "
        "Never give legal, medical, or financial advice; flag those for human "
        "confirmation instead."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "document_summary": {
                "type": "object",
                "properties": {
                    "plain_language": {"type": "string"},
                    "document_type": {"type": "string"},
                    "source_language": {"type": "string"},
                    "confidence": {"type": "string", "enum": list(CONFIDENCE_VALUES)},
                },
                "required": ["plain_language", "document_type", "confidence"],
            },
            "next_steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string"},
                        "deadline": {"type": "string"},
                        "required_materials": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "confidence": {
                            "type": "string",
                            "enum": list(CONFIDENCE_VALUES),
                        },
                    },
                    "required": ["action", "confidence"],
                },
            },
            "questions_to_ask": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "ask_to": {"type": "string"},
                        "why": {"type": "string"},
                    },
                    "required": ["question", "ask_to"],
                },
            },
            "risk_flags": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": list(RISK_TYPES)},
                        "message": {"type": "string"},
                        "requires_human_confirmation": {"type": "boolean"},
                    },
                    "required": ["type", "message", "requires_human_confirmation"],
                },
            },
            "practice_dialogue": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "role": {"type": "string", "enum": list(ROLEPLAY_ROLES)},
                        "line": {"type": "string"},
                        "plain_translation": {"type": "string"},
                    },
                    "required": ["role", "line"],
                },
            },
        },
        "required": [
            "document_summary",
            "next_steps",
            "questions_to_ask",
            "risk_flags",
            "practice_dialogue",
        ],
    },
}


class ValidationError(ValueError):
    """Raised when a model-produced call does not satisfy the PlainBridge schema."""

    def __init__(self, message: str, path: str = "$") -> None:
        super().__init__(f"{path}: {message}")
        self.path = path
        self.reason = message


@dataclass
class DocumentSummary:
    plain_language: str
    document_type: str
    confidence: str
    source_language: str = ""


@dataclass
class NextStep:
    action: str
    confidence: str
    deadline: str = ""
    required_materials: list[str] = field(default_factory=list)


@dataclass
class QuestionToAsk:
    question: str
    ask_to: str
    why: str = ""


@dataclass
class RiskFlag:
    type: str
    message: str
    requires_human_confirmation: bool


@dataclass
class RoleplayTurn:
    role: str
    line: str
    plain_translation: str = ""


@dataclass
class PlainBridgeResult:
    document_summary: DocumentSummary
    next_steps: list[NextStep]
    questions_to_ask: list[QuestionToAsk]
    risk_flags: list[RiskFlag]
    practice_dialogue: list[RoleplayTurn]

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_summary": {
                "plain_language": self.document_summary.plain_language,
                "document_type": self.document_summary.document_type,
                "source_language": self.document_summary.source_language,
                "confidence": self.document_summary.confidence,
            },
            "next_steps": [
                {
                    "action": s.action,
                    "deadline": s.deadline,
                    "required_materials": list(s.required_materials),
                    "confidence": s.confidence,
                }
                for s in self.next_steps
            ],
            "questions_to_ask": [
                {"question": q.question, "ask_to": q.ask_to, "why": q.why}
                for q in self.questions_to_ask
            ],
            "risk_flags": [
                {
                    "type": r.type,
                    "message": r.message,
                    "requires_human_confirmation": r.requires_human_confirmation,
                }
                for r in self.risk_flags
            ],
            "practice_dialogue": [
                {"role": t.role, "line": t.line, "plain_translation": t.plain_translation}
                for t in self.practice_dialogue
            ],
        }


# --- validation helpers -------------------------------------------------------

def _require_dict(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"expected object, got {type(value).__name__}", path)
    return value


def _require_list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValidationError(f"expected array, got {type(value).__name__}", path)
    return value


def _require_str(value: Any, path: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"expected string, got {type(value).__name__}", path)
    if not allow_empty and not value.strip():
        raise ValidationError("string must not be empty", path)
    return value


def _require_enum(value: Any, allowed: tuple[str, ...], path: str) -> str:
    text = _require_str(value, path)
    if text not in allowed:
        raise ValidationError(f"must be one of {list(allowed)}, got {text!r}", path)
    return text


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"expected boolean, got {type(value).__name__}", path)
    return value


def _str_list(value: Any, path: str) -> list[str]:
    items = _require_list(value, path)
    return [_require_str(item, f"{path}[{i}]") for i, item in enumerate(items)]


def validate_call(arguments: dict[str, Any]) -> PlainBridgeResult:
    """Validate the arguments object of a `record_plainbridge_result` call.

    Raises ValidationError with a JSON-path-ish location on the first problem.
    Returns a typed PlainBridgeResult on success.
    """

    args = _require_dict(arguments, "$")

    summary_raw = _require_dict(args.get("document_summary"), "$.document_summary")
    summary = DocumentSummary(
        plain_language=_require_str(
            summary_raw.get("plain_language"), "$.document_summary.plain_language"
        ),
        document_type=_require_str(
            summary_raw.get("document_type"), "$.document_summary.document_type"
        ),
        confidence=_require_enum(
            summary_raw.get("confidence"),
            CONFIDENCE_VALUES,
            "$.document_summary.confidence",
        ),
        source_language=_require_str(
            summary_raw.get("source_language", ""),
            "$.document_summary.source_language",
            allow_empty=True,
        ),
    )

    next_steps: list[NextStep] = []
    for i, raw in enumerate(_require_list(args.get("next_steps"), "$.next_steps")):
        p = f"$.next_steps[{i}]"
        step_raw = _require_dict(raw, p)
        next_steps.append(
            NextStep(
                action=_require_str(step_raw.get("action"), f"{p}.action"),
                confidence=_require_enum(
                    step_raw.get("confidence"), CONFIDENCE_VALUES, f"{p}.confidence"
                ),
                deadline=_require_str(
                    step_raw.get("deadline", ""), f"{p}.deadline", allow_empty=True
                ),
                required_materials=_str_list(
                    step_raw.get("required_materials", []), f"{p}.required_materials"
                ),
            )
        )

    questions: list[QuestionToAsk] = []
    for i, raw in enumerate(
        _require_list(args.get("questions_to_ask"), "$.questions_to_ask")
    ):
        p = f"$.questions_to_ask[{i}]"
        q_raw = _require_dict(raw, p)
        questions.append(
            QuestionToAsk(
                question=_require_str(q_raw.get("question"), f"{p}.question"),
                ask_to=_require_str(q_raw.get("ask_to"), f"{p}.ask_to"),
                why=_require_str(q_raw.get("why", ""), f"{p}.why", allow_empty=True),
            )
        )

    risks: list[RiskFlag] = []
    for i, raw in enumerate(_require_list(args.get("risk_flags"), "$.risk_flags")):
        p = f"$.risk_flags[{i}]"
        r_raw = _require_dict(raw, p)
        risks.append(
            RiskFlag(
                type=_require_enum(r_raw.get("type"), RISK_TYPES, f"{p}.type"),
                message=_require_str(r_raw.get("message"), f"{p}.message"),
                requires_human_confirmation=_require_bool(
                    r_raw.get("requires_human_confirmation"),
                    f"{p}.requires_human_confirmation",
                ),
            )
        )

    dialogue: list[RoleplayTurn] = []
    for i, raw in enumerate(
        _require_list(args.get("practice_dialogue"), "$.practice_dialogue")
    ):
        p = f"$.practice_dialogue[{i}]"
        t_raw = _require_dict(raw, p)
        dialogue.append(
            RoleplayTurn(
                role=_require_enum(t_raw.get("role"), ROLEPLAY_ROLES, f"{p}.role"),
                line=_require_str(t_raw.get("line"), f"{p}.line"),
                plain_translation=_require_str(
                    t_raw.get("plain_translation", ""),
                    f"{p}.plain_translation",
                    allow_empty=True,
                ),
            )
        )

    # Cross-field invariants the demo relies on.
    if not next_steps:
        raise ValidationError("at least one next step is required", "$.next_steps")
    for i, r in enumerate(risks):
        if r.type in ("legal", "medical", "financial") and not r.requires_human_confirmation:
            raise ValidationError(
                f"{r.type} risk must set requires_human_confirmation=true",
                f"$.risk_flags[{i}].requires_human_confirmation",
            )

    return PlainBridgeResult(
        document_summary=summary,
        next_steps=next_steps,
        questions_to_ask=questions,
        risk_flags=risks,
        practice_dialogue=dialogue,
    )
