# PlainBridge — Session Handoff

> New session: `cd ~/Documents/GitHub/plainbridge` then `/handon` (this file is at repo root).

Last updated: 2026-05-12 KST.

> **⚠️ Target event status (2026-05-12): the Gemma 4 Good Hackathon submission was DROPPED** — video-quality bar too high relative to capacity, per analysis of Gemma 3n winning entries. **This repo is kept and is currently unassigned.** Repurpose candidates: Google for Startups AI Agents Challenge (deadline 2026-06-06, D-25) or Google Cloud Rapid Agent Hackathon (deadline 2026-06-12, D-31) — decision pending. The engine is local-model + structured function-call output, which fits an "AI agent" framing with light reframing. Until a target is chosen, treat §4 items 1–3 (real model run, 2nd scenario, web surface) as the productive direction; §4 items 4–5 (video script, Kaggle writeup) are on hold / event-specific.

---

## §0 — Two-line summary

PlainBridge: local Gemma 4 turns a hard-to-understand life document (school notice, clinic sheet, housing letter, public-service form) into a validated structure: plain-language summary + next steps + questions to ask + risk flags + practice dialogue — all on-device. **The core engine (schema, validator, prompt builder, extractor, MLX runner, CLI, 18 tests) is implemented and passing in this repo.** Originally built for the Gemma 4 Good Hackathon (now dropped — see banner above); repo retained for possible repurpose. Next productive step: capture a real Gemma 4 run on the example input and tune the prompt.

---

## §1 — Repo state

- Repo: `Two-Weeks-Team/plainbridge` (public, Apache-2.0). Local clone: `~/Documents/GitHub/plainbridge/`.
- This code was first developed inside `hackathon-submissions` on branch `feature/plainbridge-core` (commit `072bbce`) and split out here. The tracking repo still has that branch; treat **this repo as the source of truth for the code** going forward.
- Stdlib-only. macOS model path needs `uvx` (`brew install uv`).

## §2 — What's implemented (core engine, done)

```
plainbridge/
├── plainbridge/
│   ├── __init__.py    # public API: PlainBridgeResult, ValidationError, validate_call, build_prompt, PLAINBRIDGE_TOOL
│   ├── schema.py      # PLAINBRIDGE_TOOL function schema + strict validator → typed PlainBridgeResult (dataclasses)
│   ├── prompt.py      # Gemma turn-format prompt (<start_of_turn>user … model\n): system rules + tool schema + document + target language + situation
│   ├── extract.py     # extract record_plainbridge_result from messy model output (```json / ```tool_code fences, bare args, stringified args, nested tool_calls)
│   ├── engine.py      # run_document() → uvx --from mlx-vlm mlx_vlm.generate (default mlx-community/gemma-4-e2b-it-4bit) OR echo-stub. Never raises → PlainBridgeRun
│   └── __main__.py    # python -m plainbridge CLI
├── examples/
│   └── school-notice-ko.json   # demo scenario 1: synthetic Korean elementary-school field-trip consent notice → English. reference_output is HAND-AUTHORED — a fixture, not a model-output claim
├── tests/
│   └── test_plainbridge.py     # 18 stdlib unittest (schema valid/reject, extraction variants, engine stub, prompt shape) — all pass, no model/network
├── README.md
├── LICENSE                     # Apache-2.0
└── .gitignore                  # __pycache__/, *.pyc
```

### Output schema (arguments of record_plainbridge_result)
```jsonc
{
  "document_summary": { "plain_language": "...", "document_type": "...", "source_language": "", "confidence": "low|medium|high" },
  "next_steps":       [ { "action": "...", "deadline": "", "required_materials": [], "confidence": "low|medium|high" } ],   // ≥1 required
  "questions_to_ask": [ { "question": "...", "ask_to": "...", "why": "" } ],
  "risk_flags":       [ { "type": "legal|medical|financial|identity|deadline|translation_uncertainty", "message": "...", "requires_human_confirmation": true } ],  // legal/medical/financial forced to true
  "practice_dialogue":[ { "role": "user|staff", "line": "...", "plain_translation": "" } ]
}
```
`engine.run_document()` → `PlainBridgeRun{ok, result, raw_output, prompt, elapsed_ms, error, error_kind}`, `error_kind ∈ {model, extraction, validation}`. Web/CLI consume `PlainBridgeRun.to_dict()`. **Output shape is frozen** — the UI just renders it.

### Why Gemma 4 is load-bearing (for the writeup/video)
- function calling — the product *is* the validated `record_plainbridge_result` call; free-form chat has nothing to render or validate.
- multilingual reasoning in a 2B-class model — reads a Korean notice, explains in English, keeps original phrasing for rehearsal.
- local-first / privacy — sensitive documents (a child's school form, a clinic sheet) never leave the device. `mlx-community/gemma-4-e2b-it-4bit` ≈ 4 GB on an M4 16 GB. Ideation benchmark: function-call validity 12/12, TTFT ≈ 6 s, ≈ 60 tok/s, peak ≈ 4 GB.
- safety boundary — `legal`/`medical`/`financial` risk flags are forced to `requires_human_confirmation=true` by the validator; the app structurally cannot present regulated advice as settled.

---

## §3 — Repro commands (from repo root)

```bash
cd ~/Documents/GitHub/plainbridge

# 1) extract → validate chain, offline (no model/network)
python3 -m plainbridge --example examples/school-notice-ko.json --use-reference --quiet
echo "exit: $?"   # 0 = validated

# 2) 18 tests
python3 -m unittest discover -s tests -v

# 3) real Gemma 4 on the example input (macOS + uvx; first run downloads several GB)
python3 -m plainbridge --example examples/school-notice-ko.json

# 4) arbitrary document
python3 -m plainbridge --file my-notice.txt --target-language English --source-language Korean \
  --situation "I got this from my child's school"

# uvx not installed?  brew install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)
```

---

## §4 — Next work (priority order, D-6)

1. **Capture a real Gemma 4 run** — `python3 -m plainbridge --example examples/school-notice-ko.json`, save the output to `examples/school-notice-ko.run-<date>.json`. The current `reference_output` is hand-authored; see how well the real 2B model hits the schema and tune `prompt.py` if needed.
2. **Second demo scenario** — clinic instruction sheet (e.g. pre-procedure fasting/medication notice). Same JSON shape as `examples/school-notice-ko.json`. Good for showing the forced `medical` risk flag.
3. **Web surface** — upload (paste text now → photo/OCR later) → structured output cards (summary / next steps / questions / risk flags) → Practice mode (dialogue turn by turn). Engine output is frozen; the UI consumes `PlainBridgeRun.to_dict()` JSON. Keep the local-first story clear (static site + local backend, clearly separated).
4. **3-minute video script** — per ideation §"Example Demo Story": person gets a notice they don't understand → uploads to PlainBridge → what it is / what to do / what to prepare / what to ask / what a human must confirm → Practice mode rehearsal → end on the architecture (Gemma 4 local inference, function-call schema, validators, safety flags, reproducible logs). Avoid claiming PlainBridge gives legal/medical/financial advice.
5. **Kaggle writeup outline** — ≤ 1,500 words. Rubric: Impact & Vision 40 / Video Pitch & Storytelling 30 / Technical Depth & Execution 30. Map each section to a rubric component.
6. **(decision) GitHub** — this repo is created (public). Decide whether to also push the tracking-repo `feature/plainbridge-core` branch or just point it here. Decide whether to make a release/tag for submission.
7. **(optional) vision expansion** — photographed-document input. Not an MVP dependency; do it after the text path is solid.

---

## §5 — Constraints / risks

- Deadline D-6 — implementation through submission (video + writeup + public code repo + live demo + media gallery) is tight. Write the video script before over-investing in UI.
- Looking like a generic translation app = weak — product language must emphasize actions / questions / roleplay / safety flags (differentiator vs ChatGPT free tier: local privacy + structured validation + domain workflow).
- Hallucinated deadlines/obligations — extracted fields carry `confidence` and "not found" markers (schema enforces `confidence`; prompt forbids inventing values not stated in the document).
- `reference_output` is hand-authored — never present it as model output in the writeup/video. Do §4-1 first.

---

## §6 — Resume prompt (copy-paste for a new session)

> Working dir: `~/Documents/GitHub/plainbridge/` (loaded via `/handon` from `HANDOFF.md`). PlainBridge core engine is already implemented and tested (18 tests pass). Pick one of §4: [capture a real Gemma 4 run on `examples/school-notice-ko.json` / build the web surface / add a 2nd scenario (clinic sheet) / write the 3-minute video script / draft the Kaggle writeup outline]. Output schema is frozen — only consume `PlainBridgeRun.to_dict()`. Keep the stdlib-only style. Don't push/tag/create releases until I say so.

---
Prior context: core engine 1 commit (`072bbce`, mirrored from `hackathon-submissions@feature/plainbridge-core`), 18 tests pass, real model not yet run.
