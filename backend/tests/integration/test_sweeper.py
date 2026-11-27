"""Failing runs left behind by a dead process, against a real PostgreSQL."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.clock import SystemClock
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.events.inprocess_bus import InProcessEventBus
from proofmatch.application.sweeper import UNLEASED_GRACE_S, Sweeper

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

GRACE_S = 60.0


class World:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine
        self.repository = SqlRunRepository(engine)
        self.session_id = uuid.uuid4()
        self._count = 0

    async def new_run(
        self,
        *,
        status: str = "QUOTING",
        lease_owner: str | None = None,
        lease_expires_in_s: float | None = None,
        idle_s: float = 0.0,
    ) -> uuid.UUID:
        """A run with its columns set directly: no waiting is needed to age it."""
        await self.repository.ensure_session(self.session_id)
        self._count += 1
        created = await self.repository.create_run(
            self.session_id, f"key-{self._count:08d}", "h" * 64
        )
        run_id = created.run.run_id
        now = datetime.now(UTC)
        expires = (
            None if lease_expires_in_s is None else now + timedelta(seconds=lease_expires_in_s)
        )
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "UPDATE runs SET status = :status, lease_owner = :owner, "
                    "lease_expires_at = :expires, updated_at = :updated WHERE id = :id"
                ),
                {
                    "status": status,
                    "owner": lease_owner,
                    "expires": expires,
                    "updated": now - timedelta(seconds=idle_s),
                    "id": run_id,
                },
            )
        return run_id

    async def row(self, run_id: uuid.UUID) -> dict[str, object]:
        async with self.engine.connect() as connection:
            result = await connection.execute(
                text(
                    "SELECT status, error_code, lease_owner, lease_expires_at, completed_at "
                    "FROM runs WHERE id = :id"
                ),
                {"id": run_id},
            )
            return dict(result.one()._mapping)

    async def event_types(self, run_id: uuid.UUID) -> list[str]:
        return [event.type for event in await self.repository.events_after(run_id, 0)]


@pytest.fixture
async def world(migrated_engine: AsyncEngine, db_session: AsyncSession) -> World:
    # ``db_session`` empties every table after the test.
    return World(migrated_engine)


async def expired(world: World) -> list[uuid.UUID]:
    return await world.repository.expired_runs(
        datetime.now(UTC), unleased_grace_s=GRACE_S, limit=100
    )


async def test_expired_lease_run_fails_as_interrupted(world: World) -> None:
    run_id = await world.new_run(lease_owner="api-dead", lease_expires_in_s=-5)
    before = len(await world.event_types(run_id))

    assert await world.repository.fail_interrupted(
        run_id, datetime.now(UTC), unleased_grace_s=GRACE_S
    )

    row = await world.row(run_id)
    assert row["status"] == "FAILED"
    assert row["error_code"] == "interrupted"
    assert row["lease_owner"] is None
    assert row["lease_expires_at"] is None
    assert row["completed_at"] is not None
    events = await world.repository.events_after(run_id, 0)
    assert len(events) == before + 1
    assert [event.seq for event in events] == list(range(1, len(events) + 1))
    assert events[-1].type == "run.failed"
    assert events[-1].data == {"code": "interrupted", "retryable": True}


async def test_live_lease_is_untouched(world: World) -> None:
    run_id = await world.new_run(lease_owner="api-alive", lease_expires_in_s=20, idle_s=600)

    assert await expired(world) == []
    assert not await world.repository.fail_interrupted(
        run_id, datetime.now(UTC), unleased_grace_s=GRACE_S
    )

    row = await world.row(run_id)
    assert row["status"] == "QUOTING"
    assert row["lease_owner"] == "api-alive"


@pytest.mark.parametrize("status", ["COMPLETED", "COMPLETED_DEGRADED", "FAILED", "CANCELLED"])
async def test_terminal_run_is_untouched(world: World, status: str) -> None:
    run_id = await world.new_run(status=status, lease_owner="api-dead", lease_expires_in_s=-5)

    assert await expired(world) == []
    assert not await world.repository.fail_interrupted(
        run_id, datetime.now(UTC), unleased_grace_s=GRACE_S
    )

    assert (await world.row(run_id))["status"] == status
    assert await world.event_types(run_id) == ["run.status"]


async def test_run_waiting_for_input_is_untouched(world: World) -> None:
    leased = await world.new_run(
        status="NEEDS_INPUT", lease_owner="api-dead", lease_expires_in_s=-5, idle_s=600
    )
    unleased = await world.new_run(status="NEEDS_INPUT", idle_s=600)

    assert await expired(world) == []
    for run_id in (leased, unleased):
        assert not await world.repository.fail_interrupted(
            run_id, datetime.now(UTC), unleased_grace_s=GRACE_S
        )
        assert (await world.row(run_id))["status"] == "NEEDS_INPUT"


async def test_unleased_run_idle_past_the_grace_fails(world: World) -> None:
    run_id = await world.new_run(status="RECEIVED", idle_s=GRACE_S + 5)

    assert await expired(world) == [run_id]
    assert await world.repository.fail_interrupted(
        run_id, datetime.now(UTC), unleased_grace_s=GRACE_S
    )

    row = await world.row(run_id)
    assert row["status"] == "FAILED"
    assert row["error_code"] == "interrupted"


async def test_recent_unleased_run_is_untouched(world: World) -> None:
    run_id = await world.new_run(status="RECEIVED", idle_s=GRACE_S - 30)

    assert await expired(world) == []
    assert not await world.repository.fail_interrupted(
        run_id, datetime.now(UTC), unleased_grace_s=GRACE_S
    )

    assert (await world.row(run_id))["status"] == "RECEIVED"


async def test_expired_runs_lists_oldest_first_up_to_the_limit(world: World) -> None:
    newest = await world.new_run(lease_owner="a", lease_expires_in_s=-1, idle_s=10)
    oldest = await world.new_run(lease_owner="a", lease_expires_in_s=-1, idle_s=300)
    middle = await world.new_run(lease_owner="a", lease_expires_in_s=-1, idle_s=100)

    listed = await world.repository.expired_runs(
        datetime.now(UTC), unleased_grace_s=GRACE_S, limit=2
    )

    assert listed == [oldest, middle]
    assert newest not in listed


async def test_concurrent_sweeps_fail_a_run_exactly_once(world: World) -> None:
    run_id = await world.new_run(lease_owner="api-dead", lease_expires_in_s=-5)
    now = datetime.now(UTC)

    results = await asyncio.gather(
        world.repository.fail_interrupted(run_id, now, unleased_grace_s=GRACE_S),
        world.repository.fail_interrupted(run_id, now, unleased_grace_s=GRACE_S),
    )

    assert sorted(results) == [False, True]
    assert await world.event_types(run_id) == ["run.status", "run.failed"]


async def test_run_released_back_to_a_live_lease_is_not_failed(world: World) -> None:
    run_id = await world.new_run(lease_owner="api-dead", lease_expires_in_s=-5)
    assert await expired(world) == [run_id]

    # Another process takes the run over between the listing and the failure.
    assert await world.repository.acquire_lease(run_id, "api-new", 30.0) is not None

    assert not await world.repository.fail_interrupted(
        run_id, datetime.now(UTC), unleased_grace_s=GRACE_S
    )
    row = await world.row(run_id)
    assert row["status"] == "QUOTING"
    assert row["lease_owner"] == "api-new"
    assert await world.event_types(run_id) == ["run.status"]


async def test_sweeper_fails_every_expired_run_and_wakes_readers(world: World) -> None:
    dead = await world.new_run(lease_owner="api-dead", lease_expires_in_s=-5)
    idle = await world.new_run(status="RECEIVED", idle_s=UNLEASED_GRACE_S + 5)
    live = await world.new_run(lease_owner="api-alive", lease_expires_in_s=20)
    bus = InProcessEventBus()
    sweeper = Sweeper(repository=world.repository, bus=bus, clock=SystemClock(), interval_s=15.0)
    cursors = {run_id: bus.cursor(run_id) for run_id in (dead, idle, live)}

    assert await sweeper.sweep_once() == 2
    assert await sweeper.sweep_once() == 0

    assert (await world.row(dead))["status"] == "FAILED"
    assert (await world.row(idle))["status"] == "FAILED"
    assert (await world.row(live))["status"] == "QUOTING"
    assert await bus.wait(dead, 0.01, after=cursors[dead])
    assert await bus.wait(idle, 0.01, after=cursors[idle])
    assert not await bus.wait(live, 0.01, after=cursors[live])
