"""Tests for the PlainBridge schema, extractor, and engine stub path.

Run from the plainbridge/ directory:

    python -m unittest discover -s tests -v

No model and no network are touched: the engine is exercised through its
echo-stub runner against the hand-authored reference output in
examples/school-notice-ko.json.
"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plainbridge.schema import ValidationError, validate_call  # noqa: E402
from plainbridge.extract import ExtractionError, extract_arguments, parse_result  # noqa: E402
from plainbridge.engine import run_document  # noqa: E402
from plainbridge.prompt import build_prompt  # noqa: E402


EXAMPLE_PATH = ROOT / "examples" / "school-notice-ko.json"


def load_example() -> dict:
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


class SchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.args = copy.deepcopy(load_example()["reference_output"]["arguments"])

    def test_reference_output_validates(self) -> None:
        result = validate_call(self.args)
        self.assertEqual(result.document_summary.confidence, "high")
        self.assertGreaterEqual(len(result.next_steps), 1)
        self.assertTrue(any(r.type == "medical" for r in result.risk_flags))
        # round-trip is stable
        validate_call(result.to_dict())

    def test_missing_required_section(self) -> None:
        del self.args["next_steps"]
        with self.assertRaises(ValidationError):
            validate_call(self.args)

    def test_empty_next_steps_rejected(self) -> None:
        self.args["next_steps"] = []
        with self.assertRaises(ValidationError):
            validate_call(self.args)

    def test_bad_confidence_enum(self) -> None:
        self.args["document_summary"]["confidence"] = "very-high"
        with self.assertRaises(ValidationError) as ctx:
            validate_call(self.args)
        self.assertIn("document_summary.confidence", str(ctx.exception))

    def test_bad_risk_type(self) -> None:
        self.args["risk_flags"][0]["type"] = "vibes"
        with self.assertRaises(ValidationError):
            validate_call(self.args)

    def test_regulated_risk_must_require_human_confirmation(self) -> None:
        for flag in self.args["risk_flags"]:
            if flag["type"] == "medical":
                flag["requires_human_confirmation"] = False
        with self.assertRaises(ValidationError) as ctx:
            validate_call(self.args)
        self.assertIn("requires_human_confirmation", str(ctx.exception))

    def test_wrong_type_for_required_materials(self) -> None:
        self.args["next_steps"][0]["required_materials"] = "the form"
        with self.assertRaises(ValidationError):
            validate_call(self.args)


class ExtractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.envelope = load_example()["reference_output"]
        self.args = self.envelope["arguments"]

    def test_fenced_json_envelope(self) -> None:
        text = "Here you go:\n```json\n" + json.dumps(self.envelope) + "\n```\nDone."
        self.assertEqual(extract_arguments(text)["document_summary"]["confidence"], "high")

    def test_tool_code_fence(self) -> None:
        text = "```tool_code\n" + json.dumps(self.envelope) + "\n```"
        parse_result(text)  # should not raise

    def test_bare_arguments_object(self) -> None:
        text = json.dumps(self.args)
        self.assertIn("next_steps", extract_arguments(text))

    def test_envelope_with_stringified_arguments(self) -> None:
        weird = {"name": "record_plainbridge_result", "arguments": json.dumps(self.args)}
        self.assertIn("risk_flags", extract_arguments(json.dumps(weird)))

    def test_no_call_found(self) -> None:
        with self.assertRaises(ExtractionError):
            extract_arguments("I'm not sure how to help with that.")

    def test_malformed_json(self) -> None:
        with self.assertRaises(ExtractionError):
            extract_arguments("```json\n{ this is not json }\n```")


class EngineStubTests(unittest.TestCase):
    def test_stub_run_produces_validated_result(self) -> None:
        example = load_example()
        stub = "```json\n" + json.dumps(example["reference_output"]) + "\n```"
        run = run_document(
            example["input"]["document_text"],
            target_language="English",
            runner="echo-stub",
            stub_output=stub,
        )
        self.assertTrue(run.ok, msg=run.error)
        self.assertIsNotNone(run.result)
        self.assertEqual(run.meta["runner"], "echo-stub")
        self.assertIn("<start_of_turn>user", run.prompt)

    def test_stub_run_surfaces_validation_error(self) -> None:
        bad = {"name": "record_plainbridge_result", "arguments": {"document_summary": {}}}
        run = run_document("some document", runner="echo-stub", stub_output=json.dumps(bad))
        self.assertFalse(run.ok)
        self.assertEqual(run.error_kind, "validation")

    def test_stub_run_surfaces_extraction_error(self) -> None:
        run = run_document("doc", runner="echo-stub", stub_output="no json here")
        self.assertFalse(run.ok)
        self.assertEqual(run.error_kind, "extraction")


class PromptTests(unittest.TestCase):
    def test_prompt_includes_tool_schema_and_document(self) -> None:
        prompt = build_prompt("PAY RENT BY MAY 1", target_language="Spanish", situation="landlord letter")
        self.assertIn("record_plainbridge_result", prompt)
        self.assertIn("PAY RENT BY MAY 1", prompt)
        self.assertIn("Spanish", prompt)
        self.assertIn("landlord letter", prompt)
        self.assertTrue(prompt.endswith("<start_of_turn>model\n"))

    def test_empty_document_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_prompt("   ")


if __name__ == "__main__":
    unittest.main()
