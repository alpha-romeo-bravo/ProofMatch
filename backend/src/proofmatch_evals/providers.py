"""Where the model answers of an eval come from.

Replay reads recorded answers. The production services turn any model failure into a fallback,
so a missing recording would pass without anyone noticing; ``MissTracker`` keeps a note of
every miss (which case, which purpose, never the request) for the suite to count.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol
from uuid import UUID, uuid5

from proofmatch.adapters.llm import GeminiProvider
from proofmatch.adapters.llm.cassettes import CassetteMiss
from proofmatch.adapters.llm.replay import RecordingLLMProvider, ReplayLLMProvider
from proofmatch.application.ports import (
    LLMProvider,
    LLMPurpose,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.config.settings import Settings
from proofmatch_evals.meta import Mode

__all__ = [
    "LiveProvider",
    "Miss",
    "MissTracker",
    "ModeNotSupported",
    "ModelIds",
    "Scoped",
    "build",
    "model_ids",
    "run_id",
]

NEEDS_MODEL: Final = "needs replay or live mode"
_RUN_NAMESPACE: Final = UUID("0b6f3a52-7c1e-4d8a-9e24-5f1c8d7a3b60")


class ModeNotSupported(RuntimeError):
    """The run mode cannot give a suite its model answers."""


@dataclass(frozen=True, slots=True)
class Miss:
    """One request that had no recording: where it came from, never what it said."""

    scope: str
    purpose: LLMPurpose


class LiveProvider(LLMProvider, Protocol):
    """A provider that calls the real service, and holds a client to close afterwards."""

    async def aclose(self) -> None: ...


class Scoped(LLMProvider, Protocol):
    """A provider that is told what its requests are for, and can say which had no recording."""

    def enter(self, scope: str) -> None: ...

    def missed(self, scope: str) -> bool: ...


class MissTracker:
    """Passes requests to ``inner`` and notes each one it has no recording for."""

    def __init__(
        self, inner: LLMProvider, *, closer: Callable[[], Awaitable[None]] | None = None
    ) -> None:
        self._inner = inner
        self._closer = closer
        self._scope = ""
        self.misses: list[Miss] = []

    def enter(self, scope: str) -> None:
        """Name what the next requests are for, so a miss says which case it belongs to."""
        self._scope = scope

    def missed(self, scope: str) -> bool:
        return any(miss.scope == scope for miss in self.misses)

    async def aclose(self) -> None:
        """Let go of what the provider holds, such as the client of a live service."""
        if self._closer is not None:
            await self._closer()

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        try:
            return await self._inner.generate(request)
        except CassetteMiss:
            self.misses.append(Miss(self._scope, request.purpose))
            raise


def _gemini(settings: Settings) -> LiveProvider:
    return GeminiProvider(settings)


def build(
    mode: Mode,
    cassette_dir: Path,
    *,
    repeat: int = 0,
    settings: Settings | None = None,
    live_factory: Callable[[Settings], LiveProvider] = _gemini,
) -> MissTracker:
    """The provider for ``mode``.

    Replay reads ``cassette_dir``, or ``cassette_dir/r<repeat>`` for a suite that sends the same
    request more than once and records each pass apart. Offline has no model answers. Live calls
    the service and records each answer in that same folder; its spend is the caller's to limit,
    by putting a ``SpendGuard`` around the result. ``live_factory`` makes the service provider,
    so a test never reaches it.
    """
    if repeat < 0:
        raise ValueError("repeat cannot be negative")
    if mode == "offline":
        raise ModeNotSupported(NEEDS_MODEL)
    folder = cassette_dir / f"r{repeat}" if repeat else cassette_dir
    if mode == "live":
        service = live_factory(settings or Settings())
        return MissTracker(RecordingLLMProvider(service, folder), closer=service.aclose)
    return MissTracker(ReplayLLMProvider(folder))


@dataclass(frozen=True, slots=True)
class ModelIds:
    llm: str
    judge: str


def model_ids() -> ModelIds:
    """The model ids in settings; the defaults when settings cannot be read."""
    try:
        settings = Settings()
        return ModelIds(llm=settings.llm_model, judge=settings.judge_model)
    except Exception:
        fields = Settings.model_fields
        return ModelIds(
            llm=str(fields["llm_model"].default), judge=str(fields["judge_model"].default)
        )


def run_id(suite: str, case_id: str) -> UUID:
    """The run id a case's requests carry. It is fixed, so nothing random enters a request."""
    return uuid5(_RUN_NAMESPACE, f"{suite}:{case_id}")
