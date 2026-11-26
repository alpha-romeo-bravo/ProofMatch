"""PostgreSQL implementation of the run repository (SQLAlchemy Core)."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import Row, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from proofmatch.adapters.db.tables import run_events, runs, sessions
from proofmatch.application.ports import (
    CreateResult,
    IdempotencyConflict,
    NewEvent,
    RunNotFound,
    RunSnapshot,
    StaleStatus,
    StoredEvent,
)
from proofmatch.application.runs import normalise_event
from proofmatch.domain.run_state import RunStatus, is_terminal, transition

_TERMINAL_STATUSES = [status.value for status in RunStatus if is_terminal(status)]

_SNAPSHOT_COLUMNS = (
    runs.c.id,
    runs.c.session_id,
    runs.c.status,
    runs.c.request_hash,
    runs.c.degraded_reasons,
    runs.c.error_code,
    runs.c.created_at,
    runs.c.updated_at,
    runs.c.completed_at,
)


def _snapshot(row: Row[*tuple[Any, ...]]) -> RunSnapshot:
    return RunSnapshot(
        run_id=row.id,
        session_id=row.session_id,
        status=RunStatus(row.status),
        degraded_reasons=tuple(row.degraded_reasons),
        error_code=row.error_code,
        created_at=row.created_at,
        updated_at=row.updated_at,
        completed_at=row.completed_at,
    )


def _stored(row: Row[*tuple[Any, ...]]) -> StoredEvent:
    return StoredEvent(
        seq=row.seq,
        run_id=row.run_id,
        type=row.type,
        schema_version=row.schema_version,
        data=row.payload,
        at=row.created_at,
    )


async def _insert_events(connection: AsyncConnection, events: Sequence[StoredEvent]) -> None:
    if not events:
        return
    await connection.execute(
        insert(run_events),
        [
            {
                "run_id": event.run_id,
                "seq": event.seq,
                "type": event.type,
                "schema_version": event.schema_version,
                "payload": dict(event.data),
                "created_at": event.at,
            }
            for event in events
        ],
    )


async def _lock_status(connection: AsyncConnection, run_id: UUID) -> RunStatus:
    """Lock the run row and return its status.

    The row lock serialises writers, so seq allocation cannot race.
    """
    locked = (
        await connection.execute(select(runs.c.status).where(runs.c.id == run_id).with_for_update())
    ).first()
    if locked is None:
        raise RunNotFound
    return RunStatus(locked.status)


async def _append(
    connection: AsyncConnection, run_id: UUID, events: Sequence[NewEvent], now: datetime
) -> list[StoredEvent]:
    """Validate and insert ``events`` after the run's last ``seq``. The row must be locked."""
    last_seq = (
        await connection.execute(
            select(func.coalesce(func.max(run_events.c.seq), 0)).where(
                run_events.c.run_id == run_id
            )
        )
    ).scalar_one()
    stored = [
        normalise_event(run_id, last_seq + offset, now, event)
        for offset, event in enumerate(events, start=1)
    ]
    await _insert_events(connection, stored)
    return stored


class SqlRunRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def ensure_session(self, session_id: UUID) -> None:
        statement = (
            insert(sessions)
            .values(id=session_id)
            .on_conflict_do_update(
                index_elements=[sessions.c.id], set_={"last_seen_at": func.now()}
            )
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def create_run(
        self, session_id: UUID, idempotency_key: str, request_hash: str
    ) -> CreateResult:
        now = datetime.now(UTC)
        async with self._engine.begin() as connection:
            inserted = (
                await connection.execute(
                    insert(runs)
                    .values(
                        session_id=session_id,
                        status=RunStatus.RECEIVED.value,
                        idempotency_key=idempotency_key,
                        request_hash=request_hash,
                        created_at=now,
                        updated_at=now,
                    )
                    .on_conflict_do_nothing(
                        index_elements=[runs.c.session_id, runs.c.idempotency_key]
                    )
                    .returning(*_SNAPSHOT_COLUMNS)
                )
            ).first()
            if inserted is not None:
                first = normalise_event(
                    inserted.id,
                    1,
                    now,
                    NewEvent(type="run.status", data={"status": RunStatus.RECEIVED.value}),
                )
                await _insert_events(connection, [first])
                return CreateResult(created=True, run=_snapshot(inserted))

            existing = (
                await connection.execute(
                    select(*_SNAPSHOT_COLUMNS).where(
                        runs.c.session_id == session_id,
                        runs.c.idempotency_key == idempotency_key,
                    )
                )
            ).one()
            if existing.request_hash != request_hash:
                raise IdempotencyConflict
            return CreateResult(created=False, run=_snapshot(existing))

    async def get_run(self, session_id: UUID, run_id: UUID) -> RunSnapshot | None:
        async with self._engine.connect() as connection:
            row = (
                await connection.execute(
                    select(*_SNAPSHOT_COLUMNS).where(
                        runs.c.id == run_id, runs.c.session_id == session_id
                    )
                )
            ).first()
        return None if row is None else _snapshot(row)

    async def apply(
        self,
        run_id: UUID,
        expected: RunStatus,
        target: RunStatus,
        events: Sequence[NewEvent],
        *,
        degraded_reasons: Sequence[str] = (),
        error_code: str | None = None,
    ) -> list[StoredEvent]:
        now = datetime.now(UTC)
        async with self._engine.begin() as connection:
            actual = await _lock_status(connection, run_id)
            if actual is not expected:
                raise StaleStatus(expected, actual)
            transition(actual, target)
            stored = await _append(connection, run_id, events, now)

            changes: dict[str, Any] = {"status": target.value, "updated_at": now}
            if is_terminal(target):
                changes["completed_at"] = now
            if degraded_reasons:
                changes["degraded_reasons"] = list(degraded_reasons)
            if error_code is not None:
                changes["error_code"] = error_code
            await connection.execute(update(runs).where(runs.c.id == run_id).values(**changes))
        return stored

    async def append_events(
        self, run_id: UUID, expected: RunStatus, events: Sequence[NewEvent]
    ) -> list[StoredEvent]:
        now = datetime.now(UTC)
        async with self._engine.begin() as connection:
            actual = await _lock_status(connection, run_id)
            if actual is not expected:
                raise StaleStatus(expected, actual)
            stored = await _append(connection, run_id, events, now)
            await connection.execute(update(runs).where(runs.c.id == run_id).values(updated_at=now))
        return stored

    async def events_after(self, run_id: UUID, after_seq: int) -> list[StoredEvent]:
        async with self._engine.connect() as connection:
            rows = await connection.execute(
                select(run_events)
                .where(run_events.c.run_id == run_id, run_events.c.seq > after_seq)
                .order_by(run_events.c.seq)
            )
            return [_stored(row) for row in rows]

    async def acquire_lease(self, run_id: UUID, owner: str, ttl_s: float) -> RunStatus | None:
        now = datetime.now(UTC)
        async with self._engine.begin() as connection:
            claimed = (
                await connection.execute(
                    update(runs)
                    .where(
                        runs.c.id == run_id,
                        runs.c.status.not_in(_TERMINAL_STATUSES),
                        or_(
                            runs.c.lease_owner.is_(None),
                            runs.c.lease_owner == owner,
                            runs.c.lease_expires_at < now,
                        ),
                    )
                    .values(lease_owner=owner, lease_expires_at=now + timedelta(seconds=ttl_s))
                    .returning(runs.c.status)
                )
            ).first()
            if claimed is not None:
                return RunStatus(claimed.status)
            exists = (
                await connection.execute(select(runs.c.id).where(runs.c.id == run_id))
            ).first()
        if exists is None:
            raise RunNotFound
        return None

    async def renew_lease(self, run_id: UUID, owner: str, ttl_s: float) -> bool:
        expires = datetime.now(UTC) + timedelta(seconds=ttl_s)
        async with self._engine.begin() as connection:
            renewed = (
                await connection.execute(
                    update(runs)
                    .where(
                        runs.c.id == run_id,
                        runs.c.lease_owner == owner,
                        runs.c.status.not_in(_TERMINAL_STATUSES),
                    )
                    .values(lease_expires_at=expires)
                    .returning(runs.c.id)
                )
            ).first()
        return renewed is not None

    async def release_lease(self, run_id: UUID, owner: str) -> None:
        async with self._engine.begin() as connection:
            await connection.execute(
                update(runs)
                .where(runs.c.id == run_id, runs.c.lease_owner == owner)
                .values(lease_owner=None, lease_expires_at=None)
            )
