"""The in-process wake-up bus."""

import asyncio
import uuid

import pytest

from proofmatch.adapters.events.inprocess_bus import InProcessEventBus

pytestmark = pytest.mark.anyio


async def test_wait_times_out_without_a_publish() -> None:
    bus = InProcessEventBus()
    assert await bus.wait(uuid.uuid4(), 0.02) is False


async def test_publish_wakes_every_waiter_of_that_run_only() -> None:
    bus = InProcessEventBus()
    run_id, other = uuid.uuid4(), uuid.uuid4()
    first = asyncio.create_task(bus.wait(run_id, 1.0))
    second = asyncio.create_task(bus.wait(run_id, 1.0))
    unrelated = asyncio.create_task(bus.wait(other, 0.05))
    await asyncio.sleep(0)

    bus.publish(run_id)

    assert await first is True
    assert await second is True
    assert await unrelated is False


async def test_publish_between_read_and_wait_is_not_lost() -> None:
    bus = InProcessEventBus()
    run_id = uuid.uuid4()
    cursor = bus.cursor(run_id)

    bus.publish(run_id)

    assert await bus.wait(run_id, 1.0, after=cursor) is True
    assert await bus.wait(run_id, 0.02, after=bus.cursor(run_id)) is False


async def test_timed_out_waiters_are_removed() -> None:
    bus = InProcessEventBus()
    run_id = uuid.uuid4()
    await bus.wait(run_id, 0.01)
    assert bus.waiter_count(run_id) == 0


async def test_cancelled_waiters_are_removed() -> None:
    bus = InProcessEventBus()
    run_id = uuid.uuid4()
    task = asyncio.create_task(bus.wait(run_id, 5.0))
    await asyncio.sleep(0)
    assert bus.waiter_count(run_id) == 1
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert bus.waiter_count(run_id) == 0


async def test_idle_runs_are_evicted_beyond_the_limit() -> None:
    bus = InProcessEventBus(max_tracked_runs=3)
    runs = [uuid.uuid4() for _ in range(6)]
    for run_id in runs:
        bus.publish(run_id)
    assert bus.tracked_runs() <= 3
