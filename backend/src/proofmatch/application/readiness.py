"""Readiness checks: what the API needs in order to serve traffic."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import structlog

PROBE_TIMEOUT_S = 1.0

CheckStatus = Literal["ok", "degraded", "down"]

_log = structlog.get_logger(__name__)


class ReadinessProbe(Protocol):
    async def check(self) -> bool:
        """Return True when the dependency answers in time."""
        ...


@dataclass(frozen=True, slots=True)
class NamedProbe:
    """A probe plus its name and whether the service needs it to be ready.

    A failing critical probe makes the service not ready. A failing
    non-critical probe only marks the service degraded.
    """

    name: str
    probe: ReadinessProbe
    critical: bool = True


@dataclass(frozen=True, slots=True)
class ReadinessReport:
    ready: bool
    checks: dict[str, CheckStatus]


async def _run_one(named: NamedProbe) -> bool:
    try:
        async with asyncio.timeout(PROBE_TIMEOUT_S):
            return await named.probe.check()
    except TimeoutError:
        _log.warning("readiness.probe.timeout", probe=named.name)
    except Exception as exc:  # a probe must never crash the endpoint
        _log.warning("readiness.probe.error", probe=named.name, error=type(exc).__name__)
    return False


async def check_readiness(probes: Sequence[NamedProbe]) -> ReadinessReport:
    """Run all probes concurrently, each bounded by ``PROBE_TIMEOUT_S``."""
    results = await asyncio.gather(*(_run_one(p) for p in probes))
    checks: dict[str, CheckStatus] = {}
    ready = True
    for named, healthy in zip(probes, results, strict=True):
        if healthy:
            checks[named.name] = "ok"
        elif named.critical:
            checks[named.name] = "down"
            ready = False
        else:
            checks[named.name] = "degraded"
    return ReadinessReport(ready=ready, checks=checks)
