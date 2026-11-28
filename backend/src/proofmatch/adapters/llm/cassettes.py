"""Recorded model answers kept as files, keyed by the request that produced them.

The key is the SHA-256 of the request's canonical JSON: purpose, prompt id, model, system text,
instructions, untrusted blocks and answer schema. The run, the token limit and the timeout are
left out, so a key is the same in every run. A cassette holds redacted synthetic text only.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from proofmatch.application.ports import LLMUnavailable, StructuredRequest, StructuredResult

__all__ = [
    "CassetteConflict",
    "CassetteMiss",
    "read_cassette",
    "request_key",
    "write_cassette",
]


class CassetteMiss(LLMUnavailable):
    """No recorded answer matches the request."""

    def __init__(self, key: str) -> None:
        super().__init__(f"no cassette for request {key}", retryable=False)
        self.key = key


class CassetteConflict(LLMUnavailable):
    """A different answer is already recorded for the request."""

    def __init__(self, key: str) -> None:
        super().__init__(f"a different answer is recorded for request {key}", retryable=False)
        self.key = key


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _keyed_fields(request: StructuredRequest) -> dict[str, Any]:
    return {
        "purpose": request.purpose,
        "prompt_id": request.prompt_id,
        "model": request.model,
        "system": request.system,
        "instructions": request.instructions,
        "untrusted": [[block.label, block.text] for block in request.untrusted],
        "schema": request.schema,
    }


def request_key(request: StructuredRequest) -> str:
    """SHA-256 hex of the canonical JSON of the keyed fields of ``request``."""
    return hashlib.sha256(_canonical(_keyed_fields(request)).encode("utf-8")).hexdigest()


def _result_fields(result: StructuredResult) -> dict[str, Any]:
    return {
        "data": result.data,
        "model": result.model,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }


def read_cassette(directory: Path, request: StructuredRequest) -> StructuredResult:
    """The recorded answer to ``request``.

    Raises ``CassetteMiss`` when there is none, and ``LLMUnavailable`` (not retryable) when the
    file is damaged.
    """
    key = request_key(request)
    try:
        raw = (directory / f"{key}.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CassetteMiss(key) from None
    try:
        stored = json.loads(raw)["result"]
        return StructuredResult(
            data=stored["data"],
            model=str(stored["model"]),
            input_tokens=int(stored["input_tokens"]),
            output_tokens=int(stored["output_tokens"]),
            latency_ms=0,
            stop_reason="complete",
        )
    except (ValueError, KeyError, TypeError) as error:
        raise LLMUnavailable(
            f"the cassette for request {key} is damaged", retryable=False
        ) from error


def write_cassette(directory: Path, request: StructuredRequest, result: StructuredResult) -> None:
    """Record ``result`` for ``request``.

    An identical record is left alone; a different one raises ``CassetteConflict``.
    """
    key = request_key(request)
    path = directory / f"{key}.json"
    # Round-trip through JSON so the comparison sees what a file would hold.
    answer = json.loads(_canonical(_result_fields(result)))
    if path.exists():
        try:
            recorded = json.loads(path.read_text(encoding="utf-8")).get("result")
        except ValueError:
            recorded = None
        if recorded == answer:
            return
        raise CassetteConflict(key)
    directory.mkdir(parents=True, exist_ok=True)
    # Named so secret scanners do not take the request hash for a credential.
    stored = {"request_sha256": key, "request": _keyed_fields(request), "result": answer}
    text = json.dumps(stored, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_bytes(text.encode("utf-8"))
    os.replace(temporary, path)
