"""Where the model answers of an eval come from.

Replay reads recorded answers. The production services turn any model failure into a fallback,
so a missing recording would pass without anyone noticing; ``MissTracker`` keeps a note of
every miss (which case, which purpose, never the request) for the suite to count. In replay a
recording that is damaged counts as a miss too.

A live run draws every call from one ``CallBudget``: the call after the last one it agreed to
is refused before it reaches the service. The same budget holds the run's ``CallPace``, so the
calls of every provider of the run stay within the allowance of calls a minute. The services
cancel a call that takes longer than their own timeout, and that includes a wait for the pace, so
the wait must come first: ``reserve`` waits, outside any such timeout, until the window has room
for all the calls a unit of work (a case, a message, a batch) may make, and the wait inside
``admit`` is then only a safety net. A call that is refused, fails or is cancelled is not
recorded; the budget notes it in ``lost``, so a run that ends with a hole can say so.

A fill run is a live run that asks the recordings first. A request that has a recording is
answered from it: no call, no budget, no pace and no spend. Only a request without one goes to
the service, and its answer is recorded. The budget notes, for each scope, which requests had a
recording, which is how the calls a fill run still needs are counted before it starts.
"""

import asyncio
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol
from uuid import UUID, uuid5

from proofmatch.adapters.llm import GeminiProvider
from proofmatch.adapters.llm.cassettes import CassetteMiss, read_cassette
from proofmatch.adapters.llm.replay import RecordingLLMProvider, ReplayLLMProvider
from proofmatch.application.ports import (
    LLMError,
    LLMProvider,
    LLMPurpose,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.config.settings import Settings
from proofmatch_evals.meta import Mode

__all__ = [
    "DEFAULT_CALLS_PER_MINUTE",
    "MAX_CALLS_PER_MINUTE",
    "Budgeted",
    "CallBudget",
    "CallBudgetReached",
    "CallPace",
    "LiveProvider",
    "Miss",
    "MissTracker",
    "ModeNotSupported",
    "ModelIds",
    "Scoped",
    "answered",
    "answered_from_recording",
    "build",
    "model_ids",
    "run_id",
]

NEEDS_MODEL: Final = "needs replay or live mode"
_RUN_NAMESPACE: Final = UUID("0b6f3a52-7c1e-4d8a-9e24-5f1c8d7a3b60")
#: The calls a minute a live run makes unless told otherwise, and the most the service allows.
DEFAULT_CALLS_PER_MINUTE: Final = 12
MAX_CALLS_PER_MINUTE: Final = 15
_WINDOW_S: Final = 60.0


class ModeNotSupported(RuntimeError):
    """The run mode cannot give a suite its model answers."""


@dataclass(frozen=True, slots=True)
class Miss:
    """One request that had no recording: where it came from, never what it said."""

    scope: str
    purpose: LLMPurpose


class CallBudgetReached(LLMError):
    """The calls a run agreed to are used up; this one was not sent."""

    code = "budget_reached"


class CallPace:
    """Holds calls to ``per_minute`` in any rolling 60 seconds, by waiting rather than refusing.

    ``wait`` returns when the call may be sent. The clock and the sleep are given so a test never
    waits. There is no lock: nothing yields between looking at the window and noting the call.
    """

    def __init__(
        self,
        per_minute: int = DEFAULT_CALLS_PER_MINUTE,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if per_minute < 1:
            raise ValueError("a pace needs at least one call per minute")
        self.per_minute = per_minute
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[float] = deque()

    async def wait(self) -> None:
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0] >= _WINDOW_S:
                self._sent.popleft()
            if len(self._sent) < self.per_minute:
                self._sent.append(now)
                return
            await self._sleep(self._sent[0] + _WINDOW_S - now)

    async def reserve(self, calls: int) -> None:
        """Wait until the window has room for ``calls`` more calls, without taking the room.

        More calls than the allowance are asked for the whole allowance. The calls that follow
        are noted by ``wait`` one at a time and, with nothing else drawing on the pace, never
        have to wait.
        """
        room = min(max(calls, 0), self.per_minute)
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0] >= _WINDOW_S:
                self._sent.popleft()
            if self.per_minute - len(self._sent) >= room:
                return
            # The call that has to leave the window for there to be room is the one at this
            # position; the window is oldest first.
            leaving = self._sent[len(self._sent) + room - self.per_minute - 1]
            await self._sleep(leaving + _WINDOW_S - now)


class CallBudget:
    """The model calls a live run may make, shared by every provider of the run.

    ``take`` is asked before each call. The call after the ``limit``-th raises
    ``CallBudgetReached``; every refusal is counted so the run can say it stopped. ``admit`` is
    what a provider awaits: ``take``, then the wait that ``pace`` asks for, when there is one.
    """

    def __init__(self, limit: int, pace: CallPace | None = None) -> None:
        if limit < 0:
            raise ValueError("the limit of a call budget cannot be negative")
        self.limit = limit
        self.pace = pace
        self.used = 0
        self.refused = 0
        #: By scope, the requests of a fill run that had a recording and that had none.
        self.recorded: Counter[str] = Counter()
        self.unrecorded: Counter[str] = Counter()
        #: The calls that were not refused by this budget but never got an answer, each as
        #: ``scope: purpose``. A call like that leaves no recording, and the service it was
        #: made for treats it as a fallback, so nothing else shows it.
        self.lost: list[str] = []

    @property
    def exhausted(self) -> bool:
        return self.refused > 0

    def take(self) -> None:
        if self.used >= self.limit:
            self.refused += 1
            raise CallBudgetReached("the planned model calls are used up")
        self.used += 1

    async def admit(self) -> None:
        """Count the call, and wait until the pace lets it go; a refused call does not wait."""
        self.take()
        if self.pace is not None:
            await self.pace.wait()

    async def reserve(self, calls: int) -> None:
        """Wait, before a unit of work that may make ``calls`` calls starts, until the pace has
        room for all of them. Nothing is taken from the budget."""
        if self.pace is not None:
            await self.pace.reserve(calls)

    def note_lost(self, scope: str, purpose: LLMPurpose) -> None:
        """Note a call of ``purpose`` made in ``scope`` that failed or was cancelled."""
        self.lost.append(f"{scope}: {purpose}" if scope else str(purpose))

    def note(self, scope: str, *, recorded: bool) -> None:
        """Note that a request made in ``scope`` had a recording, or had none."""
        (self.recorded if recorded else self.unrecorded)[scope] += 1

    def missing(self, calls_in: Callable[[str], int] | None = None) -> int:
        """The most calls the requests noted without a recording may need.

        Each such request is a call. Where a scope's later requests depend on its earlier answers,
        ``calls_in`` gives the most calls the scope can make: a scope that lacked a recording may
        then need all of them but the ones it found recorded, and never fewer than the missing
        requests it met.
        """
        if calls_in is None:
            return sum(self.unrecorded.values())
        return sum(
            max(met, calls_in(scope) - self.recorded[scope])
            for scope, met in self.unrecorded.items()
        )


class Budgeted:
    """A provider that asks a ``CallBudget`` before each call, and is not reached when refused.

    With a ``tracker`` that fills, a request that has a recording is answered from it first.
    """

    def __init__(
        self,
        inner: LLMProvider,
        budget: CallBudget | None,
        tracker: "MissTracker | None" = None,
    ) -> None:
        self._inner = inner
        self._budget = budget
        self._tracker = tracker

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        return await answered(self._tracker, self._budget, request, self._inner)


class LiveProvider(LLMProvider, Protocol):
    """A provider that calls the real service, and holds a client to close afterwards."""

    async def aclose(self) -> None: ...


class Scoped(LLMProvider, Protocol):
    """A provider that is told what its requests are for, and can say which had no recording."""

    def enter(self, scope: str) -> None: ...

    def missed(self, scope: str) -> bool: ...

    async def reserve(self, calls: int = 1) -> None:
        """Wait, outside any timeout, until the pace has room for ``calls`` calls."""
        ...


class MissTracker:
    """Passes requests to ``inner`` and notes each one it has no recording for."""

    def __init__(
        self,
        inner: LLMProvider,
        *,
        closer: Callable[[], Awaitable[None]] | None = None,
        misses_on: tuple[type[LLMError], ...] = (CassetteMiss,),
        recordings: Path | None = None,
    ) -> None:
        self._inner = inner
        self._closer = closer
        self._misses_on = misses_on
        self._recordings = recordings
        self._scope = ""
        self._budget: CallBudget | None = None
        self.misses: list[Miss] = []

    @property
    def scope(self) -> str:
        return self._scope

    @property
    def fills(self) -> bool:
        """Whether a request that has a recording is answered from it before anything else."""
        return self._recordings is not None

    def enter(self, scope: str) -> None:
        """Name what the next requests are for, so a miss says which case it belongs to."""
        self._scope = scope

    def attach(self, budget: CallBudget | None) -> None:
        """Let ``reserve`` wait on the pace of ``budget``."""
        self._budget = budget

    async def reserve(self, calls: int = 1) -> None:
        if self._budget is not None:
            await self._budget.reserve(calls)

    async def recorded(self, request: StructuredRequest) -> StructuredResult | None:
        """The recorded answer to ``request``; ``None`` when there is none, when the file is
        damaged or when the tracker does not fill. Nothing is written or changed here."""
        if self._recordings is None:
            return None
        try:
            return await asyncio.to_thread(read_cassette, self._recordings, request)
        except LLMError:
            return None

    def missed(self, scope: str) -> bool:
        return any(miss.scope == scope for miss in self.misses)

    async def aclose(self) -> None:
        """Let go of what the provider holds, such as the client of a live service."""
        if self._closer is not None:
            await self._closer()

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        try:
            return await self._inner.generate(request)
        except self._misses_on:
            self.misses.append(Miss(self._scope, request.purpose))
            raise


async def answered_from_recording(
    tracker: MissTracker | None, budget: CallBudget | None, request: StructuredRequest
) -> StructuredResult | None:
    """The recorded answer to ``request`` when ``tracker`` fills and holds one; else ``None``,
    after ``budget`` has agreed to the call (it raises ``CallBudgetReached`` when it will not).

    A request answered from a recording takes nothing from the budget and waits for no pace.
    """
    if tracker is not None and tracker.fills:
        found = await tracker.recorded(request)
        if budget is not None:
            budget.note(tracker.scope, recorded=found is not None)
        if found is not None:
            return found
    if budget is not None:
        await budget.admit()
    return None


async def answered(
    tracker: MissTracker | None,
    budget: CallBudget | None,
    request: StructuredRequest,
    inner: LLMProvider,
) -> StructuredResult:
    """The answer to ``request``: from a recording when ``tracker`` fills and holds one, else
    from ``inner`` once ``budget`` agrees to the call.

    A call the budget agreed to that then fails, or is cancelled (by a timeout of the service
    that made it, even while it waited for the pace), is noted in ``budget.lost``. A call the
    budget refused is not: the budget already says so.
    """
    try:
        found = await answered_from_recording(tracker, budget, request)
        if found is not None:
            return found
        return await inner.generate(request)
    except CallBudgetReached:
        raise
    except (LLMError, asyncio.CancelledError):
        if budget is not None:
            budget.note_lost("" if tracker is None else tracker.scope, request.purpose)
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
    by putting a ``SpendGuard`` around the result. Fill is live that answers a request which has
    a recording from it (see ``answered_from_recording``). ``live_factory`` makes the service
    provider, so a test never reaches it.
    """
    if repeat < 0:
        raise ValueError("repeat cannot be negative")
    if mode == "offline":
        raise ModeNotSupported(NEEDS_MODEL)
    folder = cassette_dir / f"r{repeat}" if repeat else cassette_dir
    if mode in ("live", "fill"):
        service = live_factory(settings or Settings())
        return MissTracker(
            RecordingLLMProvider(service, folder),
            closer=service.aclose,
            recordings=folder if mode == "fill" else None,
        )
    # In replay, whatever the recordings fail to give is a miss, a damaged file included.
    return MissTracker(ReplayLLMProvider(folder), misses_on=(LLMError,))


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
