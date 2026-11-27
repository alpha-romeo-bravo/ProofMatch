"""Run execution: orchestrator, in-process executor and cancellation, with a manual clock."""

import asyncio
import uuid
from collections.abc import Callable

import pytest

from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.ports import (
    MatchPipeline,
    NewEvent,
    RunContext,
    RunNotFound,
)
from proofmatch.application.runs import RunAlreadyFinished, RunService
from proofmatch.domain.run_state import RunStatus
from tests.conftest import LogCapture
from tests.fake_pipeline import FakeMatchPipeline
from tests.fakes import (
    InMemoryRunRepository,
    ManualClock,
    RecordingBus,
    RecordingExecutor,
    settle,
)

pytestmark = pytest.mark.anyio

INSTANCE = "api-test"
SECRET = "s" * 32


class World:
    def __init__(self, pipeline_factory: Callable[[ManualClock], MatchPipeline]) -> None:
        self.clock = ManualClock()
        self.repository = InMemoryRunRepository(self.clock)
        self.bus = RecordingBus()
        self.orchestrator = RunOrchestrator(
            repository=self.repository,
            bus=self.bus,
            clock=self.clock,
            pipeline=pipeline_factory(self.clock),
            instance_id=INSTANCE,
        )
        self.executor = InProcessRunExecutor(self.orchestrator)
        self.session_id = uuid.uuid4()

    async def new_run(self, key: str = "key-00001") -> uuid.UUID:
        result = await self.repository.create_run(self.session_id, key, "h" * 64)
        return result.run.run_id


def fake_pipeline(scale: float) -> Callable[[ManualClock], MatchPipeline]:
    return lambda clock: FakeMatchPipeline(clock=clock, latency_scale=scale)


class ExplodingPipeline:
    async def run(self, ctx: RunContext) -> None:
        await ctx.advance(
            RunStatus.PARSING, [NewEvent(type="run.status", data={"status": "PARSING"})]
        )
        raise ValueError("private text 123-45-6789")


class MessageEchoingPipeline:
    """Fails with the stored message in the exception text, as a careless parser might."""

    def __init__(self, repository: InMemoryRunRepository) -> None:
        self._repository = repository

    async def run(self, ctx: RunContext) -> None:
        redaction = self._repository.redaction_of(ctx.run_id)
        assert redaction is not None
        raise ValueError(redaction.text)


class PausedPipeline:
    """Moves to QUOTING and then waits until the test releases it."""

    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def run(self, ctx: RunContext) -> None:
        await ctx.advance(
            RunStatus.PARSING, [NewEvent(type="run.status", data={"status": "PARSING"})]
        )
        await ctx.advance(
            RunStatus.QUOTING, [NewEvent(type="run.status", data={"status": "QUOTING"})]
        )
        await self.release.wait()
        await ctx.advance(
            RunStatus.COMPLETED,
            [NewEvent(type="run.completed", data={"status": "COMPLETED", "degraded_reasons": []})],
        )


async def test_fake_run_reaches_completed_degraded_with_expected_event_order() -> None:
    world = World(fake_pipeline(0))
    run_id = await world.new_run()

    await world.orchestrator.execute(run_id)

    assert world.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    events = world.repository.events_of(run_id)
    assert [event.seq for event in events] == list(range(1, len(events) + 1))
    labels = [
        f"{event.type}:{event.data['status']}"
        if event.type == "run.status"
        else f"{event.type}:{event.data.get('partner_key', '')}"
        for event in events
    ]
    assert labels == [
        "run.status:RECEIVED",
        "run.status:PARSING",
        "intent.parsed:",
        "run.status:QUOTING",
        "partner.responded:demo-a",
        "partner.responded:demo-b",
        "partner.responded:demo-c",
        "partner.responded:demo-d",
        "partner.responded:demo-e",
        "partner.failed:demo-f",
        "run.status:RANKING",
        "offers.ranked:",
        "run.completed:",
    ]
    completed = events[-1].data
    assert completed["status"] == "COMPLETED_DEGRADED"
    assert completed["degraded_reasons"] == ["partner_unavailable"]
    assert world.repository.degraded_reasons_of(run_id) == ("partner_unavailable",)
    assert events[-2].data["offers"]


async def test_bus_is_published_after_each_commit_and_lease_is_released() -> None:
    world = World(fake_pipeline(0))
    run_id = await world.new_run()

    await world.orchestrator.execute(run_id)

    # parsing, quoting, six partners, ranking, completion
    assert world.bus.published == [run_id] * 10
    assert world.repository.lease_owner_of(run_id) is None


async def test_partner_latencies_are_scaled_and_slept_on_the_clock() -> None:
    world = World(fake_pipeline(1.0))
    run_id = await world.new_run()
    task = asyncio.create_task(world.orchestrator.execute(run_id))
    await settle()
    assert "partner.responded" not in world.repository.types_of(run_id)

    await world.clock.advance(0.2)
    assert world.repository.types_of(run_id).count("partner.responded") == 1
    await world.clock.advance(1)
    await task

    assert world.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    partner_sleeps = [seconds for seconds in world.clock.sleeps if seconds < 5]
    assert len(partner_sleeps) == 6
    assert sum(partner_sleeps) == pytest.approx(0.9)


async def test_pipeline_exception_marks_failed_retryable(log_capture: LogCapture) -> None:
    world = World(lambda _clock: ExplodingPipeline())
    run_id = await world.new_run()

    await world.orchestrator.execute(run_id)

    assert world.repository.status_of(run_id) is RunStatus.FAILED
    assert world.repository.error_code_of(run_id) == "internal_error"
    last = world.repository.events_of(run_id)[-1]
    assert last.type == "run.failed"
    assert dict(last.data) == {"code": "internal_error", "retryable": True}
    assert world.repository.lease_owner_of(run_id) is None
    failures = [r for r in log_capture.records if r["event"] == "run.execution_failed"]
    assert len(failures) == 1
    assert failures[0]["run_id"] == str(run_id)
    assert failures[0]["level"] == "error"
    assert "123-45-6789" not in log_capture.text
    assert "private text" not in log_capture.text


async def test_a_failure_carrying_the_message_logs_no_message_text(
    log_capture: LogCapture,
) -> None:
    message = "My name is Ana Diaz and I need 8k, zq-marker-4417, call 512-555-0100"
    world = World(lambda _clock: ExplodingPipeline())
    world.orchestrator._pipeline = MessageEchoingPipeline(world.repository)
    service = RunService(world.repository, SECRET, RecordingExecutor(), world.bus)
    created = await service.create(world.session_id, "idem-key-01", message)

    await world.orchestrator.execute(created.run.run_id)

    assert world.repository.status_of(created.run.run_id) is RunStatus.FAILED
    failures = [r for r in log_capture.records if r["event"] == "run.execution_failed"]
    assert [f["error_type"] for f in failures] == ["ValueError"]
    for needle in ("zq-marker-4417", "Ana", "Diaz", "512-555-0100", "I need 8k", "[NAME]"):
        assert needle not in log_capture.text


async def test_lease_is_taken_renewed_and_released() -> None:
    pipeline = PausedPipeline()
    world = World(lambda _clock: pipeline)
    run_id = await world.new_run()

    task = asyncio.create_task(world.orchestrator.execute(run_id))
    await settle()
    assert world.repository.lease_owner_of(run_id) == INSTANCE
    assert world.repository.renewals == []

    await world.clock.advance(10)
    await world.clock.advance(10)
    assert world.repository.renewals == [run_id, run_id]

    pipeline.release.set()
    await task
    assert world.repository.lease_owner_of(run_id) is None
    await world.clock.advance(30)
    assert len(world.repository.renewals) == 2


async def test_run_held_by_another_owner_is_not_executed() -> None:
    world = World(fake_pipeline(0))
    run_id = await world.new_run()
    await world.repository.acquire_lease(run_id, "api-other", 30)

    await world.orchestrator.execute(run_id)

    assert world.repository.status_of(run_id) is RunStatus.RECEIVED
    assert world.repository.types_of(run_id) == ["run.status"]


async def test_finished_run_is_not_executed_again() -> None:
    world = World(fake_pipeline(0))
    run_id = await world.new_run()
    await world.orchestrator.execute(run_id)
    count = len(world.repository.events_of(run_id))

    await world.orchestrator.execute(run_id)

    assert len(world.repository.events_of(run_id)) == count


async def test_cancel_mid_quoting_yields_cancelled_and_stops_events() -> None:
    world = World(fake_pipeline(1.0))
    run_id = await world.new_run()
    world.executor.submit(run_id)
    await settle()
    await world.clock.advance(0.2)
    assert world.repository.types_of(run_id).count("partner.responded") == 1

    assert await world.executor.cancel(run_id) is True

    assert world.repository.status_of(run_id) is RunStatus.CANCELLED
    events = world.repository.events_of(run_id)
    assert events[-1].type == "run.status"
    assert dict(events[-1].data) == {"status": "CANCELLED"}
    count = len(events)
    await world.clock.advance(5)
    assert len(world.repository.events_of(run_id)) == count
    assert world.repository.lease_owner_of(run_id) is None


async def test_cancel_unknown_run_returns_false() -> None:
    world = World(fake_pipeline(0))
    assert await world.executor.cancel(uuid.uuid4()) is False


async def test_finished_tasks_are_forgotten() -> None:
    world = World(fake_pipeline(0))
    run_id = await world.new_run()
    world.executor.submit(run_id)
    await settle()
    assert world.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    assert await world.executor.cancel(run_id) is False


async def test_submitting_the_same_run_twice_runs_it_once() -> None:
    world = World(fake_pipeline(1.0))
    run_id = await world.new_run()
    world.executor.submit(run_id)
    world.executor.submit(run_id)
    await settle()
    await world.clock.advance(1)
    assert world.repository.types_of(run_id).count("intent.parsed") == 1


async def test_shutdown_drains_then_marks_unfinished_runs_failed_retryable() -> None:
    pipeline = PausedPipeline()
    world = World(lambda _clock: pipeline)
    run_id = await world.new_run()
    world.executor.submit(run_id)
    await settle()
    assert world.repository.status_of(run_id) is RunStatus.QUOTING

    await world.executor.shutdown(0.1)

    assert world.repository.status_of(run_id) is RunStatus.FAILED
    assert world.repository.error_code_of(run_id) == "interrupted"
    last = world.repository.events_of(run_id)[-1]
    assert last.type == "run.failed"
    assert dict(last.data) == {"code": "interrupted", "retryable": True}
    assert world.repository.lease_owner_of(run_id) is None


async def test_shutdown_lets_runs_that_finish_in_time_complete() -> None:
    pipeline = PausedPipeline()
    world = World(lambda _clock: pipeline)
    run_id = await world.new_run()
    world.executor.submit(run_id)
    await settle()

    asyncio.get_running_loop().call_later(0.02, pipeline.release.set)
    await world.executor.shutdown(1.0)

    assert world.repository.status_of(run_id) is RunStatus.COMPLETED


async def test_submit_after_shutdown_is_ignored() -> None:
    world = World(fake_pipeline(0))
    await world.executor.shutdown(0.01)
    run_id = await world.new_run()
    world.executor.submit(run_id)
    await settle()
    assert world.repository.status_of(run_id) is RunStatus.RECEIVED


# --- RunService: submission and cancellation -------------------------------------------


def make_service(
    clock: ManualClock | None = None,
) -> tuple[RunService, InMemoryRunRepository, RecordingExecutor, RecordingBus]:
    clock = clock or ManualClock()
    repository = InMemoryRunRepository(clock)
    executor = RecordingExecutor()
    bus = RecordingBus()
    return RunService(repository, SECRET, executor, bus), repository, executor, bus


async def test_create_submits_only_newly_created_runs() -> None:
    service, _repository, executor, _bus = make_service()
    session_id = uuid.uuid4()

    first = await service.create(session_id, "idem-key-01", "I need a loan")
    replay = await service.create(session_id, "idem-key-01", "I need a loan")

    assert first.created is True
    assert replay.created is False
    assert executor.submitted == [first.run.run_id]


async def test_cancel_uses_the_local_task_when_there_is_one() -> None:
    service, repository, executor, _bus = make_service()
    session_id = uuid.uuid4()
    created = await service.create(session_id, "idem-key-01", "I need a loan")
    executor.cancel_result = True

    await service.cancel(session_id, created.run.run_id)

    assert executor.cancelled == [created.run.run_id]
    assert repository.status_of(created.run.run_id) is RunStatus.RECEIVED


async def test_cancel_without_a_local_task_applies_cancelled_directly() -> None:
    service, repository, executor, bus = make_service()
    session_id = uuid.uuid4()
    created = await service.create(session_id, "idem-key-01", "I need a loan")
    run_id = created.run.run_id
    await repository.apply(
        run_id,
        RunStatus.RECEIVED,
        RunStatus.PARSING,
        [NewEvent(type="run.status", data={"status": "PARSING"})],
    )

    await service.cancel(session_id, run_id)

    assert executor.cancelled == [run_id]
    assert repository.status_of(run_id) is RunStatus.CANCELLED
    assert dict(repository.events_of(run_id)[-1].data) == {"status": "CANCELLED"}
    assert bus.published == [run_id]


async def test_cancel_after_completion_is_rejected() -> None:
    world = World(fake_pipeline(0))
    run_id = await world.new_run()
    await world.orchestrator.execute(run_id)
    service = RunService(world.repository, SECRET, world.executor, world.bus)

    with pytest.raises(RunAlreadyFinished):
        await service.cancel(world.session_id, run_id)


async def test_cancel_of_another_sessions_run_is_not_found() -> None:
    service, _repository, executor, _bus = make_service()
    created = await service.create(uuid.uuid4(), "idem-key-01", "I need a loan")

    with pytest.raises(RunNotFound):
        await service.cancel(uuid.uuid4(), created.run.run_id)
    assert executor.cancelled == []


async def test_cancel_of_unknown_run_is_not_found() -> None:
    service, _repository, _executor, _bus = make_service()
    with pytest.raises(RunNotFound):
        await service.cancel(uuid.uuid4(), uuid.uuid4())
