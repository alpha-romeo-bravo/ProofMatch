"""The lease sweeper: counting, waking readers, and surviving failures, with fakes."""

import asyncio
import uuid
from datetime import datetime

import pytest

from proofmatch.application.ports import RunNotFound
from proofmatch.application.sweeper import UNLEASED_GRACE_S, Sweeper
from proofmatch.domain.run_state import RunStatus
from tests.conftest import LogCapture
from tests.fakes import InMemoryRunRepository, ManualClock, RecordingBus

pytestmark = pytest.mark.anyio

INTERVAL_S = 15.0


class CountingClock(ManualClock):
    """Sleeps return at once; after ``limit`` sleeps the loop is cancelled."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if len(self.sleeps) >= self._limit:
            raise asyncio.CancelledError
        await asyncio.sleep(0)


class FlakyRepository(InMemoryRunRepository):
    """Fails the first listing, then behaves normally."""

    def __init__(self, clock: ManualClock, error: Exception) -> None:
        super().__init__(clock)
        self._error = error
        self.listings = 0

    async def expired_runs(
        self, now: datetime, *, unleased_grace_s: float, limit: int
    ) -> list[uuid.UUID]:
        self.listings += 1
        if self.listings == 1:
            raise self._error
        return await super().expired_runs(now, unleased_grace_s=unleased_grace_s, limit=limit)


class FaultyRepository(InMemoryRunRepository):
    """Raises the error set for a run when it is to be failed."""

    def __init__(self, clock: ManualClock) -> None:
        super().__init__(clock)
        self.faults: dict[uuid.UUID, Exception] = {}

    async def fail_interrupted(
        self, run_id: uuid.UUID, now: datetime, *, unleased_grace_s: float
    ) -> bool:
        if run_id in self.faults:
            raise self.faults[run_id]
        return await super().fail_interrupted(run_id, now, unleased_grace_s=unleased_grace_s)


async def stranded_run(
    repository: InMemoryRunRepository, clock: ManualClock, key: str = "key-00001"
) -> uuid.UUID:
    """A run that took a lease and whose owner died; the lease is already past."""
    created = await repository.create_run(uuid.uuid4(), key, "h" * 64)
    run_id = created.run.run_id
    await repository.acquire_lease(run_id, "api-dead", 30.0)
    await clock.advance(31)
    return run_id


def test_unleased_grace_is_one_minute() -> None:
    assert UNLEASED_GRACE_S == 60.0


async def test_sweep_fails_expired_runs_and_wakes_their_readers() -> None:
    clock = ManualClock()
    repository = InMemoryRunRepository(clock)
    bus = RecordingBus()
    dead = await stranded_run(repository, clock)
    live = (await repository.create_run(uuid.uuid4(), "key-00002", "h" * 64)).run.run_id
    await repository.acquire_lease(live, "api-alive", 30.0)
    sweeper = Sweeper(repository=repository, bus=bus, clock=clock, interval_s=INTERVAL_S)

    assert await sweeper.sweep_once() == 1

    assert repository.status_of(dead) is RunStatus.FAILED
    assert repository.error_code_of(dead) == "interrupted"
    assert repository.types_of(dead) == ["run.status", "run.failed"]
    assert repository.events_of(dead)[-1].data == {"code": "interrupted", "retryable": True}
    assert repository.status_of(live) is RunStatus.RECEIVED
    assert bus.published == [dead]
    assert await sweeper.sweep_once() == 0
    assert bus.published == [dead]


async def test_sweep_does_not_count_a_run_that_stopped_qualifying() -> None:
    clock = ManualClock()
    repository = InMemoryRunRepository(clock)
    bus = RecordingBus()
    run_id = await stranded_run(repository, clock)

    listed = await repository.expired_runs(clock.now(), unleased_grace_s=UNLEASED_GRACE_S, limit=10)
    assert listed == [run_id]
    await repository.acquire_lease(run_id, "api-new", 30.0)
    assert not await repository.fail_interrupted(
        run_id, clock.now(), unleased_grace_s=UNLEASED_GRACE_S
    )
    sweeper = Sweeper(repository=repository, bus=bus, clock=clock, interval_s=INTERVAL_S)

    assert await sweeper.sweep_once() == 0
    assert bus.published == []


async def test_sweep_logs_run_ids_and_a_summary_only_when_something_failed(
    log_capture: LogCapture,
) -> None:
    clock = ManualClock()
    repository = InMemoryRunRepository(clock)
    sweeper = Sweeper(repository=repository, bus=RecordingBus(), clock=clock, interval_s=INTERVAL_S)

    await sweeper.sweep_once()
    assert log_capture.records == []

    run_id = await stranded_run(repository, clock)
    await sweeper.sweep_once()

    swept = [r for r in log_capture.records if r["event"] == "run.swept"]
    assert [r["run_id"] for r in swept] == [str(run_id)]
    summary = [r for r in log_capture.records if r["event"] == "sweep.finished"]
    assert [r["failed"] for r in summary] == [1]


async def test_run_forever_sleeps_with_bounded_jitter_and_sweeps_each_round() -> None:
    clock = CountingClock(limit=4)
    repository = InMemoryRunRepository(clock)
    draws = iter([0.0, 0.5, 0.999, 0.25])
    sweeper = Sweeper(
        repository=repository,
        bus=RecordingBus(),
        clock=clock,
        interval_s=INTERVAL_S,
        rng=lambda: next(draws),
    )

    with pytest.raises(asyncio.CancelledError):
        await sweeper.run_forever()

    assert len(clock.sleeps) == 4
    assert clock.sleeps[0] == pytest.approx(INTERVAL_S * 0.8)
    assert clock.sleeps[1] == pytest.approx(INTERVAL_S)
    assert clock.sleeps[2] == pytest.approx(INTERVAL_S * 1.2, rel=1e-2)
    assert all(INTERVAL_S * 0.8 <= pause <= INTERVAL_S * 1.2 for pause in clock.sleeps)


async def test_run_forever_survives_an_error_and_logs_only_its_class(
    log_capture: LogCapture,
) -> None:
    clock = CountingClock(limit=3)
    repository = FlakyRepository(clock, RuntimeError("private text 123-45-6789"))
    sweeper = Sweeper(repository=repository, bus=RecordingBus(), clock=clock, interval_s=INTERVAL_S)
    dead = await stranded_run(repository, clock)

    with pytest.raises(asyncio.CancelledError):
        await sweeper.run_forever()

    assert repository.listings == 2
    assert repository.status_of(dead) is RunStatus.FAILED
    failures = [r for r in log_capture.records if r["event"] == "sweep.failed"]
    assert [r["error_type"] for r in failures] == ["RuntimeError"]
    assert "123-45-6789" not in log_capture.text
    assert "private text" not in log_capture.text


async def test_sweep_skips_a_run_that_vanished_and_a_run_that_cannot_be_failed(
    log_capture: LogCapture,
) -> None:
    clock = ManualClock()
    repository = FaultyRepository(clock)
    bus = RecordingBus()
    gone = await stranded_run(repository, clock, "key-00001")
    broken = await stranded_run(repository, clock, "key-00002")
    fine = await stranded_run(repository, clock, "key-00003")
    repository.faults[gone] = RunNotFound()
    repository.faults[broken] = RuntimeError("private text 123-45-6789")
    sweeper = Sweeper(repository=repository, bus=bus, clock=clock, interval_s=INTERVAL_S)

    assert await sweeper.sweep_once() == 1

    assert bus.published == [fine]
    assert repository.status_of(fine) is RunStatus.FAILED
    assert repository.status_of(broken) is RunStatus.RECEIVED
    failures = [r for r in log_capture.records if r["event"] == "run.sweep_failed"]
    assert [(r["run_id"], r["error_type"]) for r in failures] == [(str(broken), "RuntimeError")]
    assert "123-45-6789" not in log_capture.text
