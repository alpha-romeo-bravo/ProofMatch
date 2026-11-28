"""A model provider for tests and offline runs: answers come from rules the caller supplies.

Nothing here calls a model. Token counts are a fixed share of the text length, so they repeat
exactly between runs.
"""

import json
from collections.abc import Callable, Mapping
from typing import Any, Final, Literal, get_args

from proofmatch.application.ports import (
    LLMPurpose,
    LLMRefused,
    LLMUnavailable,
    StructuredRequest,
    StructuredResult,
)

__all__ = ["FakeFault", "FakeLLMProvider", "Responder", "parse_fake_faults"]

FakeFault = Literal["unavailable", "timeout", "refused"]
Responder = Callable[[StructuredRequest], Mapping[str, Any]]

#: Name this provider reports as the model.
FAKE_MODEL: Final = "fake"
_PURPOSES: Final = frozenset(get_args(LLMPurpose))
_FAULTS: Final = frozenset(get_args(FakeFault))


def _tokens(text: str) -> int:
    return len(text) // 4


def parse_fake_faults(raw: str) -> dict[LLMPurpose, FakeFault]:
    """Parse the ``LLM_FAKE_FAULTS`` setting: a JSON object of purpose to fault.

    An empty setting means no faults. An unknown purpose or fault raises ``ValueError`` naming it.
    """
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"the fake faults are not valid JSON: {error.msg}") from error
    if not isinstance(parsed, dict):
        raise ValueError("the fake faults must be a JSON object of purpose to fault")
    faults: dict[LLMPurpose, FakeFault] = {}
    for purpose, fault in parsed.items():
        if purpose not in _PURPOSES:
            raise ValueError(f"unknown purpose in the fake faults: {purpose!r}")
        if fault not in _FAULTS:
            raise ValueError(f"unknown fault in the fake faults: {fault!r}")
        faults[purpose] = fault
    return faults


class FakeLLMProvider:
    """Answers each purpose with its responder, or fails as the fault for that purpose says.

    A purpose with no responder is unavailable (not retryable). The ``timeout`` fault fails at
    once instead of waiting.
    """

    def __init__(
        self,
        responders: Mapping[LLMPurpose, Responder],
        faults: Mapping[LLMPurpose, FakeFault] | None = None,
    ) -> None:
        self._responders = dict(responders)
        self._faults = dict(faults or {})

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        fault = self._faults.get(request.purpose)
        if fault == "refused":
            raise LLMRefused("the fake model refused")
        if fault is not None:
            raise LLMUnavailable(f"the fake model is {fault}", retryable=True)
        responder = self._responders.get(request.purpose)
        if responder is None:
            raise LLMUnavailable(
                f"the fake model has no answer for {request.purpose}", retryable=False
            )
        data = responder(request)
        sent = request.system + request.instructions + "".join(b.text for b in request.untrusted)
        answer = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return StructuredResult(
            data=data,
            model=FAKE_MODEL,
            input_tokens=_tokens(sent),
            output_tokens=_tokens(answer),
            latency_ms=0,
            stop_reason="complete",
        )
