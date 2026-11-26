"""Run persistence against a real PostgreSQL."""

import asyncio
import re
import uuid
from collections.abc import AsyncIterator

import pytest
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.db.tables import metadata
from proofmatch.application.events import SCHEMA_VERSION
from proofmatch.application.ports import (
    IdempotencyConflict,
    NewEvent,
    RunNotFound,
    StaleStatus,
)
from proofmatch.domain.run_state import IllegalTransition, RunStatus

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

HASH_A = "a" * 64
HASH_B = "b" * 64


@pytest.fixture
async def repository(migrated_engine: AsyncEngine, db_session: AsyncSession) -> SqlRunRepository:
    # ``db_session`` empties every table after the test.
    return SqlRunRepository(migrated_engine)


@pytest.fixture
async def session_id(repository: SqlRunRepository) -> AsyncIterator[uuid.UUID]:
    value = uuid.uuid4()
    await repository.ensure_session(value)
    yield value


def _status_event(status: RunStatus) -> NewEvent:
    return NewEvent(type="run.status", data={"status": status.value})


async def _new_run(
    repository: SqlRunRepository, session_id: uuid.UUID, key: str = "key-00001"
) -> uuid.UUID:
    return (await repository.create_run(session_id, key, HASH_A)).run.run_id


async def test_ensure_session_is_idempotent_and_refreshes_last_seen(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> None:
    session_id = uuid.uuid4()
    await repository.ensure_session(session_id)
    async with migrated_engine.connect() as connection:
        first = (
            await connection.execute(
                text("SELECT created_at, last_seen_at FROM sessions WHERE id = :id"),
                {"id": session_id},
            )
        ).one()
    await asyncio.sleep(0.01)
    await repository.ensure_session(session_id)
    async with migrated_engine.connect() as connection:
        rows = (
            await connection.execute(
                text("SELECT created_at, last_seen_at FROM sessions WHERE id = :id"),
                {"id": session_id},
            )
        ).all()
    assert len(rows) == 1
    assert rows[0].created_at == first.created_at
    assert rows[0].last_seen_at > first.last_seen_at


async def test_create_run_stores_received_run_and_first_event(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    result = await repository.create_run(session_id, "key-00001", HASH_A)
    assert result.created is True
    assert result.run.status is RunStatus.RECEIVED
    assert result.run.session_id == session_id
    assert result.run.degraded_reasons == ()
    assert result.run.completed_at is None

    events = await repository.events_after(result.run.run_id, 0)
    assert len(events) == 1
    first = events[0]
    assert (first.seq, first.type, first.schema_version) == (1, "run.status", SCHEMA_VERSION)
    assert first.data == {"status": "RECEIVED"}
    assert first.run_id == result.run.run_id


async def test_run_id_is_a_uuid_version_7(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    assert (await _new_run(repository, session_id)).version == 7


async def test_same_key_same_hash_returns_existing_run(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    first = await repository.create_run(session_id, "key-00001", HASH_A)
    second = await repository.create_run(session_id, "key-00001", HASH_A)
    assert first.created is True
    assert second.created is False
    assert second.run.run_id == first.run.run_id
    assert len(await repository.events_after(first.run.run_id, 0)) == 1


async def test_same_key_different_hash_is_a_conflict(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    await repository.create_run(session_id, "key-00001", HASH_A)
    with pytest.raises(IdempotencyConflict):
        await repository.create_run(session_id, "key-00001", HASH_B)


async def test_same_key_in_another_session_creates_another_run(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    other = uuid.uuid4()
    await repository.ensure_session(other)
    first = await repository.create_run(session_id, "key-00001", HASH_A)
    second = await repository.create_run(other, "key-00001", HASH_A)
    assert second.created is True
    assert second.run.run_id != first.run.run_id


async def test_concurrent_creation_with_one_key_makes_one_run(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    results = await asyncio.gather(
        *(repository.create_run(session_id, "key-00001", HASH_A) for _ in range(8))
    )
    assert sum(1 for r in results if r.created) == 1
    assert len({r.run.run_id for r in results}) == 1
    async with migrated_engine.connect() as connection:
        count = (await connection.execute(text("SELECT count(*) FROM runs"))).scalar_one()
    assert count == 1


async def test_get_run_returns_none_for_another_session(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    other = uuid.uuid4()
    await repository.ensure_session(other)
    assert await repository.get_run(other, run_id) is None
    assert await repository.get_run(session_id, uuid.uuid4()) is None
    found = await repository.get_run(session_id, run_id)
    assert found is not None
    assert found.run_id == run_id


async def test_apply_moves_status_and_appends_events(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    stored = await repository.apply(
        run_id,
        RunStatus.RECEIVED,
        RunStatus.PARSING,
        [_status_event(RunStatus.PARSING)],
    )
    assert [e.seq for e in stored] == [2]
    assert stored[0].data == {"status": "PARSING"}
    run = await repository.get_run(session_id, run_id)
    assert run is not None
    assert run.status is RunStatus.PARSING
    assert run.completed_at is None
    assert run.updated_at >= run.created_at
    assert [e.seq for e in await repository.events_after(run_id, 1)] == [2]
    assert await repository.events_after(run_id, 2) == []


async def test_apply_allocates_contiguous_seq_for_several_events(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.apply(
        run_id, RunStatus.RECEIVED, RunStatus.PARSING, [_status_event(RunStatus.PARSING)]
    )
    stored = await repository.apply(
        run_id,
        RunStatus.PARSING,
        RunStatus.QUOTING,
        [
            NewEvent(
                type="intent.parsed",
                data={"fields": [{"field": "amount", "label": "Amount", "value": "$8,000"}]},
            ),
            _status_event(RunStatus.QUOTING),
        ],
    )
    assert [e.seq for e in stored] == [3, 4]
    assert [e.seq for e in await repository.events_after(run_id, 0)] == [1, 2, 3, 4]


async def test_apply_to_terminal_status_sets_completion_and_reasons(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.apply(
        run_id,
        RunStatus.RECEIVED,
        RunStatus.FAILED,
        [NewEvent(type="run.failed", data={"code": "internal_error", "retryable": True})],
        degraded_reasons=["partner_unavailable"],
        error_code="internal_error",
    )
    run = await repository.get_run(session_id, run_id)
    assert run is not None
    assert run.status is RunStatus.FAILED
    assert run.completed_at is not None
    assert run.degraded_reasons == ("partner_unavailable",)
    assert run.error_code == "internal_error"


async def test_apply_rejects_illegal_transition(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    with pytest.raises(IllegalTransition):
        await repository.apply(
            run_id, RunStatus.RECEIVED, RunStatus.COMPLETED, [_status_event(RunStatus.COMPLETED)]
        )
    run = await repository.get_run(session_id, run_id)
    assert run is not None
    assert run.status is RunStatus.RECEIVED
    assert len(await repository.events_after(run_id, 0)) == 1


async def test_apply_refuses_to_leave_a_terminal_status(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.apply(
        run_id,
        RunStatus.RECEIVED,
        RunStatus.CANCELLED,
        [_status_event(RunStatus.CANCELLED)],
    )
    with pytest.raises(IllegalTransition):
        await repository.apply(
            run_id,
            RunStatus.CANCELLED,
            RunStatus.PARSING,
            [_status_event(RunStatus.PARSING)],
        )


async def test_apply_raises_stale_status_when_expectation_is_wrong(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    with pytest.raises(StaleStatus) as caught:
        await repository.apply(
            run_id, RunStatus.PARSING, RunStatus.QUOTING, [_status_event(RunStatus.QUOTING)]
        )
    assert caught.value.actual is RunStatus.RECEIVED


async def test_apply_unknown_run_raises_not_found(repository: SqlRunRepository) -> None:
    with pytest.raises(RunNotFound):
        await repository.apply(
            uuid.uuid4(), RunStatus.RECEIVED, RunStatus.PARSING, [_status_event(RunStatus.PARSING)]
        )


async def test_apply_rejects_events_that_break_the_contract_and_rolls_back(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    with pytest.raises(ValidationError):
        await repository.apply(
            run_id,
            RunStatus.RECEIVED,
            RunStatus.PARSING,
            [_status_event(RunStatus.PARSING), NewEvent(type="run.status", data={"status": "x"})],
        )
    run = await repository.get_run(session_id, run_id)
    assert run is not None
    assert run.status is RunStatus.RECEIVED
    assert len(await repository.events_after(run_id, 0)) == 1


async def _warm_pool(engine: AsyncEngine, size: int = 12) -> None:
    """Open several connections first, so competing tasks start together."""

    async def hold() -> None:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT pg_sleep(0.2)"))

    await asyncio.gather(*(hold() for _ in range(size)))


async def test_apply_is_atomic_and_seq_contiguous(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository, session_id)
    await _warm_pool(migrated_engine)

    async def attempt() -> object:
        try:
            return await repository.apply(
                run_id,
                RunStatus.RECEIVED,
                RunStatus.PARSING,
                [_status_event(RunStatus.PARSING)],
            )
        except StaleStatus as error:
            return error

    outcomes = await asyncio.gather(*(attempt() for _ in range(20)))
    winners = [o for o in outcomes if isinstance(o, list)]
    losers = [o for o in outcomes if isinstance(o, StaleStatus)]
    assert len(winners) == 1
    assert len(losers) == 19
    assert all(error.actual is RunStatus.PARSING for error in losers)
    assert [e.seq for e in await repository.events_after(run_id, 0)] == [1, 2]


async def test_concurrent_applies_in_sequence_leave_no_seq_gaps(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    """Different runs advancing at once keep their own contiguous numbering."""
    run_ids = [await _new_run(repository, session_id, f"key-{n:05d}") for n in range(6)]
    await asyncio.gather(
        *(
            repository.apply(
                run_id,
                RunStatus.RECEIVED,
                RunStatus.PARSING,
                [_status_event(RunStatus.PARSING)],
            )
            for run_id in run_ids
        )
    )
    for run_id in run_ids:
        assert [e.seq for e in await repository.events_after(run_id, 0)] == [1, 2]


# --- append_events and leases ------------------------------------------------


async def test_append_events_adds_events_without_changing_status(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.apply(
        run_id, RunStatus.RECEIVED, RunStatus.PARSING, [_status_event(RunStatus.PARSING)]
    )
    await repository.apply(
        run_id, RunStatus.PARSING, RunStatus.QUOTING, [_status_event(RunStatus.QUOTING)]
    )
    stored = await repository.append_events(
        run_id,
        RunStatus.QUOTING,
        [
            NewEvent(
                type="partner.responded",
                data={"partner_key": "demo-a", "display_name": "Demo lender A", "latency_ms": 150},
            ),
            NewEvent(
                type="partner.failed",
                data={
                    "partner_key": "demo-f",
                    "display_name": "Demo lender F",
                    "reason_code": "timeout",
                },
            ),
        ],
    )
    assert [e.seq for e in stored] == [4, 5]
    run = await repository.get_run(session_id, run_id)
    assert run is not None
    assert run.status is RunStatus.QUOTING
    assert run.completed_at is None
    assert [e.seq for e in await repository.events_after(run_id, 0)] == [1, 2, 3, 4, 5]


async def test_append_events_raises_stale_status_when_status_moved(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.apply(
        run_id, RunStatus.RECEIVED, RunStatus.CANCELLED, [_status_event(RunStatus.CANCELLED)]
    )
    with pytest.raises(StaleStatus) as caught:
        await repository.append_events(
            run_id,
            RunStatus.RECEIVED,
            [_status_event(RunStatus.RECEIVED)],
        )
    assert caught.value.actual is RunStatus.CANCELLED
    assert len(await repository.events_after(run_id, 0)) == 2


async def test_append_events_unknown_run_and_contract_violation(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    with pytest.raises(RunNotFound):
        await repository.append_events(uuid.uuid4(), RunStatus.RECEIVED, [])
    run_id = await _new_run(repository, session_id)
    with pytest.raises(ValidationError):
        await repository.append_events(
            run_id, RunStatus.RECEIVED, [NewEvent(type="run.status", data={"status": "x"})]
        )
    assert len(await repository.events_after(run_id, 0)) == 1


async def test_append_events_keeps_seq_contiguous_under_concurrency(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository, session_id)
    await _warm_pool(migrated_engine)
    await asyncio.gather(
        *(
            repository.append_events(
                run_id, RunStatus.RECEIVED, [_status_event(RunStatus.RECEIVED)]
            )
            for _ in range(15)
        )
    )
    assert [e.seq for e in await repository.events_after(run_id, 0)] == list(range(1, 17))


async def _lease_of(engine: AsyncEngine, run_id: uuid.UUID) -> tuple[str | None, object]:
    async with engine.connect() as connection:
        row = (
            await connection.execute(
                text("SELECT lease_owner, lease_expires_at FROM runs WHERE id = :id"),
                {"id": run_id},
            )
        ).one()
    return row.lease_owner, row.lease_expires_at


async def test_acquire_lease_sets_owner_and_expiry_and_returns_status(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository, session_id)
    assert await repository.acquire_lease(run_id, "api-1", 30) is RunStatus.RECEIVED
    owner, expires = await _lease_of(migrated_engine, run_id)
    assert owner == "api-1"
    assert expires is not None


async def test_acquire_lease_refused_while_held_by_another_owner(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.acquire_lease(run_id, "api-1", 30)
    assert await repository.acquire_lease(run_id, "api-2", 30) is None
    assert (await _lease_of(migrated_engine, run_id))[0] == "api-1"
    # The same owner may take it again.
    assert await repository.acquire_lease(run_id, "api-1", 30) is RunStatus.RECEIVED


async def test_acquire_lease_succeeds_when_the_old_lease_expired(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.acquire_lease(run_id, "api-1", 0.01)
    await asyncio.sleep(0.05)
    assert await repository.acquire_lease(run_id, "api-2", 30) is RunStatus.RECEIVED
    assert (await _lease_of(migrated_engine, run_id))[0] == "api-2"


async def test_acquire_lease_refused_for_terminal_run_and_raises_for_unknown(
    repository: SqlRunRepository, session_id: uuid.UUID
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.apply(
        run_id, RunStatus.RECEIVED, RunStatus.CANCELLED, [_status_event(RunStatus.CANCELLED)]
    )
    assert await repository.acquire_lease(run_id, "api-1", 30) is None
    with pytest.raises(RunNotFound):
        await repository.acquire_lease(uuid.uuid4(), "api-1", 30)


async def test_renew_lease_extends_expiry_for_the_owner_only(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.acquire_lease(run_id, "api-1", 30)
    _, first = await _lease_of(migrated_engine, run_id)
    await asyncio.sleep(0.02)
    assert await repository.renew_lease(run_id, "api-1", 30) is True
    _, second = await _lease_of(migrated_engine, run_id)
    assert second > first  # type: ignore[operator]
    assert await repository.renew_lease(run_id, "api-2", 30) is False
    assert await repository.renew_lease(uuid.uuid4(), "api-1", 30) is False


async def test_release_lease_clears_only_the_owners_lease(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository, session_id)
    await repository.acquire_lease(run_id, "api-1", 30)
    await repository.release_lease(run_id, "api-2")
    assert (await _lease_of(migrated_engine, run_id))[0] == "api-1"
    await repository.release_lease(run_id, "api-1")
    assert await _lease_of(migrated_engine, run_id) == (None, None)


# --- schema ---------------------------------------------------------------


async def test_status_check_constraint_matches_run_status(migrated_engine: AsyncEngine) -> None:
    async with migrated_engine.connect() as connection:
        definition = (
            await connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conrelid = 'runs'::regclass AND contype = 'c' "
                    "AND pg_get_constraintdef(oid) LIKE '%status%'"
                )
            )
        ).scalar_one()
    assert set(re.findall(r"'([A-Z_]+)'", definition)) == {s.value for s in RunStatus}


async def test_invalid_status_is_rejected_by_the_database(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    with pytest.raises(IntegrityError):
        async with migrated_engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO runs (session_id, status, idempotency_key, request_hash) "
                    "VALUES (:s, 'SOMETHING', 'key-00001', 'h')"
                ),
                {"s": session_id},
            )


async def test_indexes_exist(migrated_engine: AsyncEngine) -> None:
    async with migrated_engine.connect() as connection:
        rows = (
            await connection.execute(
                text("SELECT indexdef FROM pg_indexes WHERE tablename = 'runs'")
            )
        ).scalars()
        definitions = [d.lower() for d in rows]
    joined = "\n".join(definitions)
    assert any("unique" in d and "(session_id, idempotency_key)" in d for d in definitions)
    assert any(
        "(lease_expires_at)" in d and "where" in d and "'completed'" in d for d in definitions
    )
    assert "(session_id, created_at desc)" in joined
    assert any(d.endswith("(created_at)") for d in definitions)
    assert any(d.endswith("(parent_run_id)") for d in definitions)


async def test_every_foreign_key_is_indexed(migrated_engine: AsyncEngine) -> None:
    query = text(
        """
        SELECT c.conrelid::regclass::text AS table_name, a.attname AS column_name
        FROM pg_constraint c
        JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = c.conkey[1]
        WHERE c.contype = 'f' AND c.connamespace = 'public'::regnamespace
          AND NOT EXISTS (
            SELECT 1 FROM pg_index i
            WHERE i.indrelid = c.conrelid AND i.indkey[0] = c.conkey[1]
          )
        """
    )
    async with migrated_engine.connect() as connection:
        unindexed = (await connection.execute(query)).all()
    assert unindexed == []


async def test_deleting_a_session_cascades_to_runs_and_events(
    repository: SqlRunRepository, session_id: uuid.UUID, migrated_engine: AsyncEngine
) -> None:
    await _new_run(repository, session_id)
    async with migrated_engine.begin() as connection:
        await connection.execute(text("DELETE FROM sessions WHERE id = :id"), {"id": session_id})
    async with migrated_engine.connect() as connection:
        runs = (await connection.execute(text("SELECT count(*) FROM runs"))).scalar_one()
        events = (await connection.execute(text("SELECT count(*) FROM run_events"))).scalar_one()
    assert (runs, events) == (0, 0)


async def test_table_definitions_match_the_database(migrated_engine: AsyncEngine) -> None:
    async with migrated_engine.connect() as connection:
        for table in metadata.tables.values():
            rows = await connection.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = :t"
                ),
                {"t": table.name},
            )
            assert {r[0] for r in rows} == {c.name for c in table.columns}, table.name
