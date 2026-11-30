"""PostgreSQL implementation of the run repository (SQLAlchemy Core)."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, Row, and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from proofmatch.adapters.db.tables import (
    claims,
    exclusions,
    partner_calls,
    quotes,
    rankings,
    run_answers,
    run_events,
    runs,
    sessions,
)
from proofmatch.application.ports import (
    AnswerBasis,
    ClaimRecord,
    CreateResult,
    IdempotencyConflict,
    NewEvent,
    RunNotFound,
    RunRecords,
    RunSnapshot,
    StaleStatus,
    StoredEvent,
)
from proofmatch.application.runs import normalise_event
from proofmatch.domain.intent import Intent, intent_from_plain, intent_to_plain
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.redaction import Redaction
from proofmatch.domain.run_state import RunStatus, is_terminal, transition

_TERMINAL_STATUSES = [status.value for status in RunStatus if is_terminal(status)]
#: Finished runs that can be edited into a child run.
_EDITABLE_STATUSES = frozenset({RunStatus.COMPLETED, RunStatus.COMPLETED_DEGRADED})
#: A run waiting for the user has no work in progress, so it is never swept.
_NOT_SWEPT_STATUSES = [*_TERMINAL_STATUSES, RunStatus.NEEDS_INPUT.value]

_SNAPSHOT_COLUMNS = (
    runs.c.id,
    runs.c.session_id,
    runs.c.parent_run_id,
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
        parent_run_id=row.parent_run_id,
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


def _summary(redaction: Redaction) -> dict[str, int]:
    """Counts by type value; empty when nothing was masked."""
    return {kind.value: count for kind, count in redaction.counts.items()}


def _redaction_events(
    run_id: UUID, now: datetime, redaction: Redaction | None
) -> list[StoredEvent]:
    """The ``redaction.applied`` event (seq 2) when anything was masked, else nothing."""
    if redaction is None or not redaction.counts:
        return []
    types = [
        {"type": kind.value, "count": redaction.counts[kind]} for kind in sorted(redaction.counts)
    ]
    return [
        normalise_event(run_id, 2, now, NewEvent(type="redaction.applied", data={"types": types}))
    ]


def _abandoned(now: datetime, unleased_grace_s: float) -> ColumnElement[bool]:
    """Runs that are in progress on paper but that no process is working on."""
    return and_(
        runs.c.status.not_in(_NOT_SWEPT_STATUSES),
        or_(
            and_(runs.c.lease_expires_at.is_not(None), runs.c.lease_expires_at < now),
            and_(
                runs.c.lease_owner.is_(None),
                runs.c.updated_at < now - timedelta(seconds=unleased_grace_s),
            ),
        ),
    )


async def _lock_run(connection: AsyncConnection, run_id: UUID) -> Row[*tuple[Any, ...]]:
    """Lock the run row and return what writers decide on: status, session and reasons.

    The row lock serialises writers, so seq allocation cannot race.
    """
    locked = (
        await connection.execute(
            select(runs.c.status, runs.c.session_id, runs.c.degraded_reasons)
            .where(runs.c.id == run_id)
            .with_for_update()
        )
    ).first()
    if locked is None:
        raise RunNotFound
    return locked


async def _lock_status(connection: AsyncConnection, run_id: UUID) -> RunStatus:
    """Lock the run row and return its status."""
    return RunStatus((await _lock_run(connection, run_id)).status)


async def _last_seq(connection: AsyncConnection, run_id: UUID) -> int:
    last: int = (
        await connection.execute(
            select(func.coalesce(func.max(run_events.c.seq), 0)).where(
                run_events.c.run_id == run_id
            )
        )
    ).scalar_one()
    return last


async def _stored_answer(
    connection: AsyncConnection, run_id: UUID, idempotency_key: str, request_hash: str
) -> UUID | None:
    """The run an earlier answer with this key led to; a different request raises."""
    found = (
        await connection.execute(
            select(run_answers.c.request_hash, run_answers.c.result_run_id).where(
                run_answers.c.run_id == run_id, run_answers.c.idempotency_key == idempotency_key
            )
        )
    ).first()
    if found is None:
        return None
    if found.request_hash != request_hash:
        raise IdempotencyConflict
    result: UUID = found.result_run_id
    return result


async def _append(
    connection: AsyncConnection, run_id: UUID, events: Sequence[NewEvent], now: datetime
) -> list[StoredEvent]:
    """Validate and insert ``events`` after the run's last ``seq``. The row must be locked."""
    last_seq = await _last_seq(connection, run_id)
    stored = [
        normalise_event(run_id, last_seq + offset, now, event)
        for offset, event in enumerate(events, start=1)
    ]
    await _insert_events(connection, stored)
    return stored


def claim_rows(
    run_id: UUID, records: Sequence[ClaimRecord], follow_up_id: UUID | None = None
) -> list[dict[str, Any]]:
    """The rows of ``claims`` for ``records``; ``follow_up_id`` names the question they answer."""
    return [
        {
            "id": item.claim_id,
            "run_id": run_id,
            "quote_id": item.quote_id,
            "ordinal": item.ordinal,
            "kind": item.kind,
            "text": item.text,
            "field_ref": item.field_ref,
            "chunk_id": item.chunk_id,
            "evidence_start": item.evidence_start,
            "evidence_end": item.evidence_end,
            "verdict": item.verdict,
            "block_reason": item.block_reason,
            "verifier_version": item.verifier_version,
            "follow_up_id": follow_up_id,
            "simulation": None if item.simulation is None else dict(item.simulation),
        }
        for item in records
    ]


async def _insert_records(
    connection: AsyncConnection, run_id: UUID, records: RunRecords | None
) -> dict[str, Any]:
    """Write the rows of ``records``; return the columns they change on the run itself."""
    changes: dict[str, Any] = {}
    if records is None:
        return changes
    if records.catalog_version is not None:
        changes["catalog_version"] = records.catalog_version
    if records.intent is not None:
        changes["intent"] = intent_to_plain(records.intent)
    if records.partial_intent is not None:
        changes["partial_intent"] = records.partial_intent.to_plain()
    if records.prompt_version is not None:
        changes["prompt_version"] = records.prompt_version
    if records.exclusions:
        await connection.execute(
            insert(exclusions),
            [
                {
                    "run_id": run_id,
                    "product_version_id": item.product_version_id,
                    "reason_codes": list(item.reason_codes),
                }
                for item in records.exclusions
            ],
        )
    if records.partner_calls:
        await connection.execute(
            insert(partner_calls),
            [
                {
                    "run_id": run_id,
                    "partner_id": item.partner_id,
                    "outcome": item.outcome,
                    "latency_ms": item.latency_ms,
                    "attempts": item.attempts,
                    "error_code": item.error_code,
                }
                for item in records.partner_calls
            ],
        )
    if records.quotes:
        await connection.execute(
            insert(quotes),
            [
                {
                    "id": item.quote_id,
                    "run_id": run_id,
                    "partner_id": item.partner_id,
                    "product_version_id": item.product_version_id,
                    "amount_cents": item.figures.amount_cents,
                    "term_months": item.figures.term_months,
                    "interest_rate": item.figures.interest_rate,
                    "apr": item.figures.apr,
                    "monthly_payment_cents": item.figures.monthly_payment_cents,
                    "total_cost_cents": item.figures.total_cost_cents,
                    "fee_cents": item.figures.fee_cents,
                    "net_received_cents": item.figures.net_received_cents,
                    "prepayment_penalty": item.prepayment_penalty,
                    "late_fee_cents": item.late_fee_cents,
                    "match_status": item.match_status,
                    "sponsored": item.sponsored,
                    "raw": dict(item.raw),
                }
                for item in records.quotes
            ],
        )
    if records.rankings:
        await connection.execute(
            insert(rankings),
            [
                {
                    "quote_id": item.quote_id,
                    "run_id": run_id,
                    "rank": item.rank,
                    "score": item.score,
                    "components": {
                        name: format(value, "f") for name, value in item.components.items()
                    },
                    "ranker_version": item.ranker_version,
                }
                for item in records.rankings
            ],
        )
    if records.claims:
        await connection.execute(insert(claims), claim_rows(run_id, records.claims))
    return changes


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
        self,
        session_id: UUID,
        idempotency_key: str,
        request_hash: str,
        intent: Intent | None = None,
        redaction: Redaction | None = None,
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
                        intent=None if intent is None else intent_to_plain(intent),
                        redacted_message=None if redaction is None else redaction.text,
                        redaction_summary=None if redaction is None else _summary(redaction),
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
                await _insert_events(
                    connection, [first, *_redaction_events(inserted.id, now, redaction)]
                )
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
        records: RunRecords | None = None,
    ) -> list[StoredEvent]:
        now = datetime.now(UTC)
        async with self._engine.begin() as connection:
            locked = await _lock_run(connection, run_id)
            actual = RunStatus(locked.status)
            if actual is not expected:
                raise StaleStatus(expected, actual)
            transition(actual, target)
            stored = await _append(connection, run_id, events, now)
            changes = await _insert_records(connection, run_id, records)
            changes.update(status=target.value, updated_at=now)
            if is_terminal(target):
                changes["completed_at"] = now
            if degraded_reasons:
                # Reasons already on the run stay, in the order they were found.
                changes["degraded_reasons"] = list(
                    dict.fromkeys([*locked.degraded_reasons, *degraded_reasons])
                )
            if error_code is not None:
                changes["error_code"] = error_code
            await connection.execute(update(runs).where(runs.c.id == run_id).values(**changes))
        return stored

    async def append_events(
        self,
        run_id: UUID,
        expected: RunStatus,
        events: Sequence[NewEvent],
        *,
        records: RunRecords | None = None,
    ) -> list[StoredEvent]:
        now = datetime.now(UTC)
        async with self._engine.begin() as connection:
            actual = await _lock_status(connection, run_id)
            if actual is not expected:
                raise StaleStatus(expected, actual)
            stored = await _append(connection, run_id, events, now)
            changes = await _insert_records(connection, run_id, records)
            changes.update(updated_at=now)
            await connection.execute(update(runs).where(runs.c.id == run_id).values(**changes))
        return stored

    async def stored_intent(self, run_id: UUID) -> Intent | None:
        async with self._engine.connect() as connection:
            row = (
                await connection.execute(select(runs.c.intent).where(runs.c.id == run_id))
            ).first()
        if row is None:
            raise RunNotFound
        return None if row.intent is None else intent_from_plain(row.intent)

    async def redacted_message(self, run_id: UUID) -> str | None:
        async with self._engine.connect() as connection:
            row = (
                await connection.execute(select(runs.c.redacted_message).where(runs.c.id == run_id))
            ).first()
        if row is None:
            raise RunNotFound
        message: str | None = row.redacted_message
        return message

    async def waiting_state(self, run_id: UUID) -> tuple[IntentDraft | None, tuple[str, ...]]:
        async with self._engine.connect() as connection:
            row = (
                await connection.execute(
                    select(runs.c.partial_intent, runs.c.degraded_reasons).where(
                        runs.c.id == run_id
                    )
                )
            ).first()
        if row is None:
            raise RunNotFound
        partial = None if row.partial_intent is None else IntentDraft.from_plain(row.partial_intent)
        return partial, tuple(row.degraded_reasons)

    async def answer_basis(self, session_id: UUID, run_id: UUID) -> AnswerBasis | None:
        last_seq = (
            select(func.coalesce(func.max(run_events.c.seq), 0))
            .where(run_events.c.run_id == runs.c.id)
            .scalar_subquery()
        )
        # One statement, so the status, the stored intents and the version agree.
        async with self._engine.connect() as connection:
            row = (
                await connection.execute(
                    select(
                        runs.c.status,
                        runs.c.intent,
                        runs.c.partial_intent,
                        last_seq.label("last_seq"),
                    ).where(runs.c.id == run_id, runs.c.session_id == session_id)
                )
            ).first()
        if row is None:
            return None
        return AnswerBasis(
            status=RunStatus(row.status),
            last_seq=row.last_seq,
            partial_intent=None
            if row.partial_intent is None
            else IntentDraft.from_plain(row.partial_intent),
            intent=None if row.intent is None else intent_from_plain(row.intent),
        )

    async def answer_replay(
        self, run_id: UUID, idempotency_key: str, request_hash: str
    ) -> UUID | None:
        async with self._engine.connect() as connection:
            return await _stored_answer(connection, run_id, idempotency_key, request_hash)

    async def resume_with_answers(
        self,
        run_id: UUID,
        idempotency_key: str,
        request_hash: str,
        expected_seq: int,
        merged: IntentDraft,
    ) -> tuple[UUID, bool]:
        now = datetime.now(UTC)
        async with self._engine.begin() as connection:
            actual = await _lock_status(connection, run_id)
            earlier = await _stored_answer(connection, run_id, idempotency_key, request_hash)
            if earlier is not None:
                return earlier, False
            if actual is not RunStatus.NEEDS_INPUT or await _last_seq(connection, run_id) != (
                expected_seq
            ):
                raise StaleStatus(RunStatus.NEEDS_INPUT, actual)
            transition(actual, RunStatus.PARSING)
            await _append(
                connection,
                run_id,
                [NewEvent(type="run.status", data={"status": RunStatus.PARSING.value})],
                now,
            )
            await connection.execute(
                update(runs)
                .where(runs.c.id == run_id)
                .values(
                    status=RunStatus.PARSING.value,
                    partial_intent=merged.to_plain(),
                    updated_at=now,
                )
            )
            await connection.execute(
                insert(run_answers).values(
                    run_id=run_id,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                    result_run_id=run_id,
                    created_at=now,
                )
            )
        return run_id, True

    async def create_child_run(
        self,
        parent_id: UUID,
        session_id: UUID,
        idempotency_key: str,
        request_hash: str,
        intent_hash: str,
        expected_seq: int,
        intent: Intent,
    ) -> tuple[UUID, bool]:
        now = datetime.now(UTC)
        async with self._engine.begin() as connection:
            locked = await _lock_run(connection, parent_id)
            if locked.session_id != session_id:
                raise RunNotFound
            actual = RunStatus(locked.status)
            earlier = await _stored_answer(connection, parent_id, idempotency_key, request_hash)
            if earlier is not None:
                return earlier, False
            if actual not in _EDITABLE_STATUSES or await _last_seq(connection, parent_id) != (
                expected_seq
            ):
                raise StaleStatus(RunStatus.COMPLETED, actual)
            child = (
                await connection.execute(
                    insert(runs)
                    .values(
                        session_id=session_id,
                        parent_run_id=parent_id,
                        status=RunStatus.RECEIVED.value,
                        idempotency_key=idempotency_key,
                        request_hash=intent_hash,
                        intent=intent_to_plain(intent),
                        created_at=now,
                        updated_at=now,
                    )
                    .on_conflict_do_nothing(
                        index_elements=[runs.c.session_id, runs.c.idempotency_key]
                    )
                    .returning(runs.c.id)
                )
            ).first()
            if child is None:
                # The session already used this key for another run.
                raise IdempotencyConflict
            await _append(
                connection,
                child.id,
                [NewEvent(type="run.status", data={"status": RunStatus.RECEIVED.value})],
                now,
            )
            await connection.execute(
                insert(run_answers).values(
                    run_id=parent_id,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                    result_run_id=child.id,
                    created_at=now,
                )
            )
        result: UUID = child.id
        return result, True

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

    async def expired_runs(
        self, now: datetime, *, unleased_grace_s: float, limit: int
    ) -> list[UUID]:
        async with self._engine.connect() as connection:
            rows = await connection.execute(
                select(runs.c.id)
                .where(_abandoned(now, unleased_grace_s))
                .order_by(runs.c.updated_at, runs.c.id)
                .limit(limit)
            )
            return [row.id for row in rows]

    async def fail_interrupted(
        self, run_id: UUID, now: datetime, *, unleased_grace_s: float
    ) -> bool:
        async with self._engine.begin() as connection:
            actual = await _lock_status(connection, run_id)
            # The row is locked: what is read now cannot change before this commits.
            still_abandoned = (
                await connection.execute(
                    select(runs.c.id).where(runs.c.id == run_id, _abandoned(now, unleased_grace_s))
                )
            ).first()
            if still_abandoned is None:
                return False
            transition(actual, RunStatus.FAILED)
            await _append(
                connection,
                run_id,
                [NewEvent(type="run.failed", data={"code": "interrupted", "retryable": True})],
                now,
            )
            await connection.execute(
                update(runs)
                .where(runs.c.id == run_id)
                .values(
                    status=RunStatus.FAILED.value,
                    error_code="interrupted",
                    completed_at=now,
                    updated_at=now,
                    lease_owner=None,
                    lease_expires_at=None,
                )
            )
        return True
