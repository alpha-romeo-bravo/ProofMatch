"""Fault injection for the partner simulator, configured by ``PARTNER_SIM_FAULTS``.

The variable holds a JSON object keyed by partner key, for example
``{"saltmarrow": {"latency_ms": 3000}, "cindergale": {"down": true}}``. Every decision that
looks random is a pure function of the request id, so a given request always behaves the same.
"""

import hashlib
import json
from collections.abc import Collection, Mapping
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError

__all__ = [
    "ENV_VAR",
    "Fault",
    "FaultConfigError",
    "jitter_factor",
    "latency_seconds",
    "parse_faults",
    "should_fail",
]

ENV_VAR: Final = "PARTNER_SIM_FAULTS"
_JITTER: Final = 0.1


class FaultConfigError(ValueError):
    """``PARTNER_SIM_FAULTS`` is not a valid fault configuration."""


class Fault(BaseModel):
    """What goes wrong for one partner. Every field defaults to behaving normally."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    latency_ms: StrictInt = Field(default=0, ge=0)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    malformed: StrictBool = False
    down: StrictBool = False


def _fraction(request_id: str, salt: str) -> float:
    """A repeatable number in [0, 1) derived from the request id."""
    digest = hashlib.sha256(f"{salt}:{request_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def jitter_factor(request_id: str) -> float:
    """A multiplier between 0.9 and 1.1 for this request's latency."""
    return 1.0 - _JITTER + 2 * _JITTER * _fraction(request_id, "jitter")


def latency_seconds(fault: Fault, request_id: str) -> float:
    return fault.latency_ms / 1000 * jitter_factor(request_id)


def should_fail(error_rate: float, request_id: str) -> bool:
    return _fraction(request_id, "error") < error_rate


def parse_faults(raw: str | None, known_partners: Collection[str]) -> dict[str, Fault]:
    """Parse the environment value; raise ``FaultConfigError`` with a clear message if invalid."""
    if raw is None or not raw.strip():
        return {}
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError as error:
        raise FaultConfigError(f"{ENV_VAR} is not valid JSON: {error}") from error
    if not isinstance(data, Mapping):
        raise FaultConfigError(f"{ENV_VAR} must be a JSON object keyed by partner key")
    faults: dict[str, Fault] = {}
    for partner_key, config in data.items():
        if partner_key not in known_partners:
            raise FaultConfigError(
                f"{ENV_VAR} names an unknown partner {partner_key!r}; "
                f"known partners: {', '.join(sorted(known_partners))}"
            )
        try:
            faults[partner_key] = Fault.model_validate(config)
        except ValidationError as error:
            raise FaultConfigError(
                f"{ENV_VAR} entry for {partner_key!r} is invalid: {error}"
            ) from error
    return faults
