# PlainBridge

Local-first document understanding and dialogue rehearsal with **Gemma 4**.
PlainBridge turns a confusing life document — a school notice, a clinic
instruction sheet, a housing letter, a public-service form — into a **validated**
plain-language structure: summary, next steps, questions to ask, risk flags, and
short practice dialogue. It runs Gemma 4 on your device, so sensitive documents
never leave it.

Originally built for the Gemma 4 Good Hackathon (that submission was dropped on
2026-05-12 over its video-quality bar; this repo is retained and may be
repurposed — see `HANDOFF.md`). This repository is the engine + CLI + tests.

## What's here

```
plainbridge/
├── plainbridge/
│   ├── schema.py      # PLAINBRIDGE_TOOL function schema + strict validator → PlainBridgeResult
│   ├── prompt.py      # Gemma 4 turn-formatted prompt with the tool schema + document
│   ├── extract.py     # pull the record_plainbridge_result call out of messy model text
│   ├── engine.py      # run Gemma 4 via uvx + MLX (or echo-stub offline), return a PlainBridgeRun
│   └── __main__.py    # `python -m plainbridge` CLI
├── examples/
│   └── school-notice-ko.json   # first demo scenario (Korean school notice → English) + hand-authored reference output
├── tests/
│   └── test_plainbridge.py     # 18 tests, stdlib unittest, no model/network needed
└── HANDOFF.md                  # session handoff: status, repro commands, next work, resume prompt
```

Stdlib only — no `pip install` is required to run the schema, validator,
extractor, or CLI. The model path needs `uvx` (from [`uv`](https://docs.astral.sh/uv/))
and pulls `mlx-vlm` on first run.

## Why Gemma 4 is load-bearing here (not decorative)

- **Function calling** — the whole product is the validated `record_plainbridge_result`
  call: `document_summary`, `next_steps`, `questions_to_ask`, `risk_flags`,
  `practice_dialogue`. Free-form chat would not give the UI a structure to render
  or the writeup something to validate.
- **Multilingual reasoning in a 2B-class model** — the demo reads a Korean notice
  and explains it in English while keeping the original phrasing for rehearsal.
- **Local-first / privacy** — sensitive documents (a child's school form, a clinic
  sheet) never leave the device. `mlx-community/gemma-4-e2b-it-4bit` runs in ~4 GB
  on a MacBook Air M4.
- **Safety boundary** — `risk_flags` of type `legal` / `medical` / `financial`
  are *forced* to set `requires_human_confirmation=true` by the validator, so the
  app structurally cannot present regulated advice as settled.

PlainBridge never gives legal, medical, financial, or immigration advice; it
flags those areas for human confirmation. Image input (photographed documents)
and audio rehearsal are expansion paths, not MVP dependencies.

## Run it

Verify the extract → validate chain offline against the example's reference
output (no model, no network):

```bash
python3 -m plainbridge --example examples/school-notice-ko.json --use-reference --quiet
echo "exit: $?"   # 0 = validated
```

Run the example's *input* through local Gemma 4 (macOS + `uvx`; first run downloads the model):

```bash
python3 -m plainbridge --example examples/school-notice-ko.json
```

Run an arbitrary document:

```bash
python3 -m plainbridge --file my-notice.txt --target-language English --source-language Korean \
  --situation "I got this from my child's school"
```

Tests:

```bash
python3 -m unittest discover -s tests -v
```

## Output shape

The validated `arguments` of `record_plainbridge_result`:

```jsonc
{
  "document_summary": { "plain_language": "...", "document_type": "...", "source_language": "", "confidence": "low|medium|high" },
  "next_steps":       [ { "action": "...", "deadline": "", "required_materials": [], "confidence": "low|medium|high" } ],   // ≥1 required
  "questions_to_ask": [ { "question": "...", "ask_to": "...", "why": "" } ],
  "risk_flags":       [ { "type": "legal|medical|financial|identity|deadline|translation_uncertainty", "message": "...", "requires_human_confirmation": true } ],
  "practice_dialogue":[ { "role": "user|staff", "line": "...", "plain_translation": "" } ]
}
```

`engine.run_document()` never raises — it returns a `PlainBridgeRun` with `ok`,
`result`, `raw_output`, `prompt`, `elapsed_ms`, and (`error`, `error_kind`) where
`error_kind ∈ {model, extraction, validation}`. The hosted UI and CLI both
consume `PlainBridgeRun.to_dict()`.

## Status

Core engine + first scenario + 18 passing tests. The `reference_output` in
`examples/school-notice-ko.json` is hand-authored (a fixture, not a claim about
Gemma 4's output) — capturing a real local-model run is the next step. See
[`HANDOFF.md`](HANDOFF.md) for the full status, repro commands, and next-work
priorities (real Gemma 4 run, web surface, second scenario, video script, writeup).

## License

[Apache License 2.0](LICENSE).
