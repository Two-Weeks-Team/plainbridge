"""PlainBridge CLI: turn one document into a validated PlainBridgeResult.

Examples
--------
Run a pasted document through local Gemma 4 (requires `uvx` + MLX on macOS):

    python -m plainbridge --file notice.txt --target-language English

Run an example scenario's input:

    python -m plainbridge --example examples/school-notice-ko.json

Verify the extract/validate chain offline against an example's reference output
(no model needed):

    python -m plainbridge --example examples/school-notice-ko.json --use-reference

Exit code is 0 on a validated result, 1 otherwise. Full JSON (result, raw
output, timing, error) is printed to stdout so demo logs are reproducible.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import DEFAULT_MODEL, run_document


def _load_example(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "input" not in data or "document_text" not in data["input"]:
        raise SystemExit(f"{path}: not a PlainBridge example (missing input.document_text)")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="plainbridge", description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path, help="Path to a text file with the document.")
    src.add_argument("--text", help="The document text directly on the command line.")
    src.add_argument("--example", type=Path, help="Path to an examples/*.json scenario.")
    src.add_argument("--stdin", action="store_true", help="Read the document from stdin.")

    parser.add_argument("--target-language", default="English")
    parser.add_argument("--source-language", default="")
    parser.add_argument("--situation", default="")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--runner",
        choices=["mlx", "echo-stub"],
        default=None,
        help="mlx (default) runs Gemma 4 locally; echo-stub feeds --stub-output through extract/validate only.",
    )
    parser.add_argument("--stub-output", help="For --runner echo-stub: the text to parse as if it were model output.")
    parser.add_argument(
        "--use-reference",
        action="store_true",
        help="With --example: run the example's reference_output through extract/validate (implies --runner echo-stub).",
    )
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--quiet", action="store_true", help="Print only the result/error, not raw output or prompt.")
    args = parser.parse_args(argv)

    target_language = args.target_language
    source_language = args.source_language
    situation = args.situation
    stub_output = args.stub_output
    runner = args.runner

    if args.file is not None:
        document_text = args.file.read_text(encoding="utf-8")
    elif args.text is not None:
        document_text = args.text
    elif args.stdin:
        document_text = sys.stdin.read()
    else:  # --example
        example = _load_example(args.example)
        inp = example["input"]
        document_text = inp["document_text"]
        target_language = args.target_language if args.target_language != "English" else inp.get("target_language", "English")
        source_language = source_language or inp.get("source_language", "")
        situation = situation or inp.get("situation", "")
        if args.use_reference:
            runner = "echo-stub"
            stub_output = "```json\n" + json.dumps(example["reference_output"], ensure_ascii=False) + "\n```"

    run = run_document(
        document_text,
        target_language=target_language,
        situation=situation,
        source_language=source_language,
        model=args.model,
        runner=runner,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout_seconds=args.timeout,
        stub_output=stub_output,
    )

    payload = run.to_dict()
    if args.quiet:
        payload.pop("raw_output", None)
        payload.pop("meta", None)
    else:
        payload["prompt"] = run.prompt
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0 if run.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
