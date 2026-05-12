"""Run Gemma 4 locally and turn one document into a validated PlainBridgeResult.

This mirrors ../../tools/gemma4_bitmap_benchmark.py: the model is invoked as a
subprocess through `uvx --from mlx-vlm mlx_vlm.generate` so it works on a
MacBook Air M4 with no global install. The default model is
`mlx-community/gemma-4-e2b-it-4bit`, the route the ideation record verified.

`run_document()` is the one call the web demo and CLI both use. It returns a
PlainBridgeRun: the validated result (or the validation error), the raw model
text, the prompt, and timing — everything the writeup and demo logs need.

If MLX is not available (CI, Linux), pass `runner="echo-stub"` or set
PLAINBRIDGE_RUNNER=echo-stub to get a deterministic offline path that just
parses whatever JSON is on stdin — useful for tests of the extract/validate
chain without a model.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

from .extract import ExtractionError, parse_result
from .prompt import build_prompt
from .schema import PlainBridgeResult, ValidationError


DEFAULT_MODEL = "mlx-community/gemma-4-e2b-it-4bit"
DEFAULT_RUNNER_FROM = "mlx-vlm"
DEFAULT_MAX_TOKENS = 1200
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TIMEOUT_SECONDS = 240


@dataclass
class PlainBridgeRun:
    ok: bool
    prompt: str
    model: str
    raw_output: str
    elapsed_ms: float
    result: PlainBridgeResult | None = None
    error: str | None = None
    error_kind: str | None = None  # "extraction" | "validation" | "model" | None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "model": self.model,
            "elapsed_ms": self.elapsed_ms,
            "result": self.result.to_dict() if self.result else None,
            "error": self.error,
            "error_kind": self.error_kind,
            "raw_output": self.raw_output,
            "meta": self.meta,
        }


def _invoke_mlx(
    prompt: str,
    *,
    model: str,
    runner_from: str,
    max_tokens: int,
    temperature: float,
    timeout_seconds: int,
) -> tuple[str, dict[str, Any]]:
    command = [
        "uvx",
        "--python",
        "3.11",
        "--from",
        runner_from,
        "mlx_vlm.generate",
        "--model",
        model,
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        str(temperature),
        "--prompt",
        prompt,
    ]
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"mlx runner exited {proc.returncode}: {proc.stderr.strip()[-2000:]}"
        )
    return proc.stdout, {"runner": "mlx-vlm", "stderr_tail": proc.stderr.strip()[-2000:]}


def _invoke_stub(prompt: str, *, stub_stdin: str | None) -> tuple[str, dict[str, Any]]:
    """Offline stub: returns the provided text as if it were the model output."""

    if stub_stdin is None:
        raise RuntimeError(
            "echo-stub runner needs stub_output= (or PLAINBRIDGE_STUB_OUTPUT)"
        )
    return stub_stdin, {"runner": "echo-stub"}


def run_document(
    document_text: str,
    *,
    target_language: str = "English",
    situation: str = "",
    source_language: str = "",
    model: str = DEFAULT_MODEL,
    runner: str | None = None,
    runner_from: str = DEFAULT_RUNNER_FROM,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    stub_output: str | None = None,
) -> PlainBridgeRun:
    """Build the prompt, run the model, extract + validate. Never raises; see PlainBridgeRun."""

    runner = runner or os.environ.get("PLAINBRIDGE_RUNNER", "mlx")
    if stub_output is None:
        stub_output = os.environ.get("PLAINBRIDGE_STUB_OUTPUT")

    prompt = build_prompt(
        document_text,
        target_language=target_language,
        situation=situation,
        source_language=source_language,
    )

    started = time.perf_counter()
    try:
        if runner == "echo-stub":
            raw, meta = _invoke_stub(prompt, stub_stdin=stub_output)
        elif runner == "mlx":
            raw, meta = _invoke_mlx(
                prompt,
                model=model,
                runner_from=runner_from,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
            )
        else:
            raise RuntimeError(f"unknown runner {runner!r} (use 'mlx' or 'echo-stub')")
    except (subprocess.TimeoutExpired, RuntimeError, FileNotFoundError) as exc:
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        return PlainBridgeRun(
            ok=False,
            prompt=prompt,
            model=model,
            raw_output="",
            elapsed_ms=elapsed,
            error=str(exc),
            error_kind="model",
        )

    elapsed = round((time.perf_counter() - started) * 1000, 3)

    try:
        result = parse_result(raw)
    except ExtractionError as exc:
        return PlainBridgeRun(
            ok=False, prompt=prompt, model=model, raw_output=raw,
            elapsed_ms=elapsed, error=str(exc), error_kind="extraction", meta=meta,
        )
    except ValidationError as exc:
        return PlainBridgeRun(
            ok=False, prompt=prompt, model=model, raw_output=raw,
            elapsed_ms=elapsed, error=str(exc), error_kind="validation", meta=meta,
        )

    return PlainBridgeRun(
        ok=True, prompt=prompt, model=model, raw_output=raw,
        elapsed_ms=elapsed, result=result, meta=meta,
    )


__all__ = ["PlainBridgeRun", "run_document", "DEFAULT_MODEL"]
