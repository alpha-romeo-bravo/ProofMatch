"""The in-process executor: one task per run, and a resubmit that arrives while it finishes."""

import asyncio
import uuid
from typing import cast

import pytest

from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.application.orchestrator import RunOrchestrator
from tests.fakes import settle

pytestmark = pytest.mark.anyio

RUN = uuid.uuid4()


class GatedOrchestrator:
    """Every ``execute`` waits until the test lets that call finish."""

    def __init__(self) -> None:
        self.started: list[uuid.UUID] = []
        self.finished: list[uuid.UUID] = []
        self.running = 0
        self.most_running = 0
        self.gates: list[asyncio.Event] = []

    async def execute(self, run_id: uuid.UUID) -> None:
        gate = asyncio.Event()
        self.gates.append(gate)
        self.started.append(run_id)
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            await gate.wait()
        finally:
            self.running -= 1
            self.finished.append(run_id)

    async def finish(self, index: int) -> None:
        self.gates[index].set()
        await settle()


def build() -> tuple[InProcessRunExecutor, GatedOrchestrator]:
    orchestrator = GatedOrchestrator()
    return InProcessRunExecutor(cast(RunOrchestrator, orchestrator)), orchestrator


async def test_a_resubmit_while_the_first_task_finishes_starts_a_second_one_after_it() -> None:
    executor, orchestrator = build()
    executor.submit(RUN)
    await settle()
    executor.submit(RUN)
    await settle()

    assert orchestrator.started == [RUN]

    await orchestrator.finish(0)

    assert orchestrator.started == [RUN, RUN]
    assert orchestrator.finished == [RUN]
    assert orchestrator.most_running == 1
    await orchestrator.finish(1)
    assert orchestrator.finished == [RUN, RUN]


async def test_several_resubmits_while_one_task_runs_come_to_one_more_task() -> None:
    executor, orchestrator = build()
    executor.submit(RUN)
    for _ in range(3):
        executor.submit(RUN)
    await settle()

    await orchestrator.finish(0)
    await orchestrator.finish(1)

    assert orchestrator.started == [RUN, RUN]


async def test_without_a_resubmit_nothing_runs_again() -> None:
    executor, orchestrator = build()
    executor.submit(RUN)
    await settle()
    await orchestrator.finish(0)

    assert orchestrator.started == [RUN]
    executor.submit(RUN)
    await settle()
    assert orchestrator.started == [RUN, RUN]


async def test_a_resubmit_of_one_run_does_not_touch_another() -> None:
    executor, orchestrator = build()
    other = uuid.uuid4()
    executor.submit(RUN)
    executor.submit(other)
    await settle()
    executor.submit(RUN)
    await settle()

    await orchestrator.finish(1)

    assert orchestrator.started == [RUN, other]
    await orchestrator.finish(0)
    assert orchestrator.started == [RUN, other, RUN]


async def test_a_cancel_drops_the_resubmit() -> None:
    executor, orchestrator = build()
    executor.submit(RUN)
    await settle()
    executor.submit(RUN)

    assert await executor.cancel(RUN)
    await settle()

    assert orchestrator.started == [RUN]


async def test_a_resubmit_waiting_when_shutdown_begins_is_not_started() -> None:
    executor, orchestrator = build()
    executor.submit(RUN)
    await settle()
    executor.submit(RUN)

    shutting_down = asyncio.create_task(executor.shutdown(0.01))
    await shutting_down

    assert orchestrator.started == [RUN]
    executor.submit(RUN)
    await settle()
    assert orchestrator.started == [RUN]
