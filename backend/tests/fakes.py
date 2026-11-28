"""Test doubles shared by unit tests: an in-memory repository, a manual clock and a bus."""

import asyncio
import heapq
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from proofmatch.application.ports import (
    AnswerBasis,
    CreateResult,
    IdempotencyConflict,
    LlmCallRecord,
    NewEvent,
    RunNotFound,
    RunRecords,
    RunSnapshot,
    StaleStatus,
    StoredEvent,
    StructuredRequest,
    UntrustedBlock,
)
from proofmatch.application.runs import normalise_event
from proofmatch.domain.intent import Intent
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.redaction import Redaction
from proofmatch.domain.run_state import RunStatus, is_terminal, transition

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


async def settle(rounds: int = 25) -> None:
    """Let every ready task run until the loop is idle (no I/O is involved)."""
    for _ in range(rounds):
        await asyncio.sleep(0)


class ManualClock:
    """Time moves only when the test says so."""

    def __init__(self) -> None:
        self._now = EPOCH
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []
        self._elapsed = 0.0
        self._counter = 0
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self._now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._counter += 1
        heapq.heappush(self._waiters, (self._elapsed + seconds, self._counter, future))
        await future

    async def advance(self, seconds: float) -> None:
        target = self._elapsed + seconds
        while self._waiters and self._waiters[0][0] <= target:
            due, _, future = heapq.heappop(self._waiters)
            self._elapsed = due
            self._now = EPOCH + timedelta(seconds=due)
            if not future.done():
                future.set_result(None)
            await settle()
        self._elapsed = target
        self._now = EPOCH + timedelta(seconds=target)
        await settle()


class RecordingBus:
    def __init__(self) -> None:
        self.published: list[uuid.UUID] = []

    def publish(self, run_id: uuid.UUID) -> None:
        self.published.append(run_id)

    def cursor(self, run_id: uuid.UUID) -> int:
        return len(self.published)

    async def wait(self, run_id: uuid.UUID, timeout_s: float, *, after: int | None = None) -> bool:
        return False


class RecordingExecutor:
    def __init__(self) -> None:
        self.submitted: list[uuid.UUID] = []
        self.cancel_result = False
        self.cancelled: list[uuid.UUID] = []

    def submit(self, run_id: uuid.UUID) -> None:
        self.submitted.append(run_id)

    async def cancel(self, run_id: uuid.UUID) -> bool:
        self.cancelled.append(run_id)
        return self.cancel_result

    async def shutdown(self, grace_s: float) -> None:
        return None


@dataclass(slots=True)
class _Row:
    run_id: uuid.UUID
    session_id: uuid.UUID
    key: str
    request_hash: str
    status: RunStatus = RunStatus.RECEIVED
    degraded_reasons: tuple[str, ...] = ()
    error_code: str | None = None
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    updated_at: datetime = EPOCH
    intent: Intent | None = None
    redaction: Redaction | None = None
    partial_intent: IntentDraft | None = None
    parent_run_id: uuid.UUID | None = None
    answers: dict[str, tuple[str, uuid.UUID]] = field(default_factory=dict)
    events: list[StoredEvent] = field(default_factory=list)
    records: list[RunRecords] = field(default_factory=list)


class InMemoryRunRepository:
    """Behaves like the SQL repository for what the orchestrator needs."""

    def __init__(self, clock: ManualClock) -> None:
        self._clock = clock
        self._rows: dict[uuid.UUID, _Row] = {}
        self.renewals: list[uuid.UUID] = []

    async def ensure_session(self, session_id: uuid.UUID) -> None:
        return None

    async def create_run(
        self,
        session_id: uuid.UUID,
        idempotency_key: str,
        request_hash: str,
        intent: Intent | None = None,
        redaction: Redaction | None = None,
    ) -> CreateResult:
        for row in self._rows.values():
            if row.session_id == session_id and row.key == idempotency_key:
                if row.request_hash != request_hash:
                    raise IdempotencyConflict
                return CreateResult(created=False, run=self._snapshot(row))
        row = _Row(
            uuid.uuid4(),
            session_id,
            idempotency_key,
            request_hash,
            intent=intent,
            redaction=redaction,
            updated_at=self._clock.now(),
        )
        row.events.append(
            normalise_event(
                row.run_id,
                1,
                self._clock.now(),
                NewEvent(type="run.status", data={"status": "RECEIVED"}),
            )
        )
        if redaction is not None and redaction.counts:
            types = [
                {"type": kind.value, "count": redaction.counts[kind]}
                for kind in sorted(redaction.counts)
            ]
            self._append(row, [NewEvent(type="redaction.applied", data={"types": types})])
        self._rows[row.run_id] = row
        return CreateResult(created=True, run=self._snapshot(row))

    async def get_run(self, session_id: uuid.UUID, run_id: uuid.UUID) -> RunSnapshot | None:
        row = self._rows.get(run_id)
        if row is None or row.session_id != session_id:
            return None
        return self._snapshot(row)

    async def apply(
        self,
        run_id: uuid.UUID,
        expected: RunStatus,
        target: RunStatus,
        events: Sequence[NewEvent],
        *,
        degraded_reasons: Sequence[str] = (),
        error_code: str | None = None,
        records: RunRecords | None = None,
    ) -> list[StoredEvent]:
        row = self._row(run_id)
        if row.status is not expected:
            raise StaleStatus(expected, row.status)
        transition(row.status, target)
        stored = self._append(row, events)
        if records is not None:
            row.records.append(records)
            if records.partial_intent is not None:
                row.partial_intent = records.partial_intent
        row.status = target
        row.updated_at = self._clock.now()
        row.degraded_reasons = tuple(dict.fromkeys([*row.degraded_reasons, *degraded_reasons]))
        if error_code is not None:
            row.error_code = error_code
        return stored

    async def append_events(
        self,
        run_id: uuid.UUID,
        expected: RunStatus,
        events: Sequence[NewEvent],
        *,
        records: RunRecords | None = None,
    ) -> list[StoredEvent]:
        row = self._row(run_id)
        if row.status is not expected:
            raise StaleStatus(expected, row.status)
        stored = self._append(row, events)
        if records is not None:
            row.records.append(records)
        row.updated_at = self._clock.now()
        return stored

    async def stored_intent(self, run_id: uuid.UUID) -> Intent | None:
        return self._row(run_id).intent

    async def redacted_message(self, run_id: uuid.UUID) -> str | None:
        redaction = self._row(run_id).redaction
        return None if redaction is None else redaction.text

    async def waiting_state(self, run_id: uuid.UUID) -> tuple[IntentDraft | None, tuple[str, ...]]:
        row = self._row(run_id)
        return row.partial_intent, row.degraded_reasons

    async def answer_basis(self, session_id: uuid.UUID, run_id: uuid.UUID) -> AnswerBasis | None:
        row = self._rows.get(run_id)
        if row is None or row.session_id != session_id:
            return None
        return AnswerBasis(row.status, len(row.events), row.partial_intent, row.intent)

    async def answer_replay(
        self, run_id: uuid.UUID, idempotency_key: str, request_hash: str
    ) -> uuid.UUID | None:
        earlier = self._row(run_id).answers.get(idempotency_key)
        if earlier is None:
            return None
        if earlier[0] != request_hash:
            raise IdempotencyConflict
        return earlier[1]

    async def resume_with_answers(
        self,
        run_id: uuid.UUID,
        idempotency_key: str,
        request_hash: str,
        expected_seq: int,
        merged: IntentDraft,
    ) -> tuple[uuid.UUID, bool]:
        row = self._row(run_id)
        earlier = await self.answer_replay(run_id, idempotency_key, request_hash)
        if earlier is not None:
            return earlier, False
        if row.status is not RunStatus.NEEDS_INPUT or len(row.events) != expected_seq:
            raise StaleStatus(RunStatus.NEEDS_INPUT, row.status)
        transition(row.status, RunStatus.PARSING)
        self._append(row, [NewEvent(type="run.status", data={"status": "PARSING"})])
        row.status = RunStatus.PARSING
        row.partial_intent = merged
        row.updated_at = self._clock.now()
        row.answers[idempotency_key] = (request_hash, run_id)
        return run_id, True

    async def create_child_run(
        self,
        parent_id: uuid.UUID,
        session_id: uuid.UUID,
        idempotency_key: str,
        request_hash: str,
        intent_hash: str,
        expected_seq: int,
        intent: Intent,
    ) -> tuple[uuid.UUID, bool]:
        parent = self._row(parent_id)
        if parent.session_id != session_id:
            raise RunNotFound
        earlier = await self.answer_replay(parent_id, idempotency_key, request_hash)
        if earlier is not None:
            return earlier, False
        if (
            parent.status not in (RunStatus.COMPLETED, RunStatus.COMPLETED_DEGRADED)
            or len(parent.events) != expected_seq
        ):
            raise StaleStatus(RunStatus.COMPLETED, parent.status)
        if any(
            r.session_id == session_id and r.key == idempotency_key for r in self._rows.values()
        ):
            raise IdempotencyConflict
        child = _Row(
            uuid.uuid4(),
            session_id,
            idempotency_key,
            intent_hash,
            intent=intent,
            parent_run_id=parent_id,
            updated_at=self._clock.now(),
        )
        self._append(child, [NewEvent(type="run.status", data={"status": "RECEIVED"})])
        self._rows[child.run_id] = child
        parent.answers[idempotency_key] = (request_hash, child.run_id)
        return child.run_id, True

    async def events_after(self, run_id: uuid.UUID, after_seq: int) -> list[StoredEvent]:
        return [event for event in self._row(run_id).events if event.seq > after_seq]

    async def acquire_lease(self, run_id: uuid.UUID, owner: str, ttl_s: float) -> RunStatus | None:
        row = self._row(run_id)
        now = self._clock.now()
        held = row.lease_owner not in (None, owner) and (
            row.lease_expires_at is None or row.lease_expires_at >= now
        )
        if is_terminal(row.status) or held:
            return None
        row.lease_owner = owner
        row.lease_expires_at = now + timedelta(seconds=ttl_s)
        return row.status

    async def renew_lease(self, run_id: uuid.UUID, owner: str, ttl_s: float) -> bool:
        row = self._row(run_id)
        if row.lease_owner != owner or is_terminal(row.status):
            return False
        row.lease_expires_at = self._clock.now() + timedelta(seconds=ttl_s)
        self.renewals.append(run_id)
        return True

    async def release_lease(self, run_id: uuid.UUID, owner: str) -> None:
        row = self._row(run_id)
        if row.lease_owner == owner:
            row.lease_owner = None
            row.lease_expires_at = None

    async def expired_runs(
        self, now: datetime, *, unleased_grace_s: float, limit: int
    ) -> list[uuid.UUID]:
        found = [row for row in self._rows.values() if self._abandoned(row, now, unleased_grace_s)]
        found.sort(key=lambda row: row.updated_at)
        return [row.run_id for row in found[:limit]]

    async def fail_interrupted(
        self, run_id: uuid.UUID, now: datetime, *, unleased_grace_s: float
    ) -> bool:
        row = self._row(run_id)
        if not self._abandoned(row, now, unleased_grace_s):
            return False
        transition(row.status, RunStatus.FAILED)
        self._append(
            row, [NewEvent(type="run.failed", data={"code": "interrupted", "retryable": True})]
        )
        row.status = RunStatus.FAILED
        row.error_code = "interrupted"
        row.lease_owner = None
        row.lease_expires_at = None
        row.updated_at = now
        return True

    # Inspection helpers for tests.
    def redaction_of(self, run_id: uuid.UUID) -> Redaction | None:
        return self._row(run_id).redaction

    def partial_intent_of(self, run_id: uuid.UUID) -> IntentDraft | None:
        return self._row(run_id).partial_intent

    def status_of(self, run_id: uuid.UUID) -> RunStatus:
        return self._row(run_id).status

    def lease_owner_of(self, run_id: uuid.UUID) -> str | None:
        return self._row(run_id).lease_owner

    def error_code_of(self, run_id: uuid.UUID) -> str | None:
        return self._row(run_id).error_code

    def degraded_reasons_of(self, run_id: uuid.UUID) -> tuple[str, ...]:
        return self._row(run_id).degraded_reasons

    def types_of(self, run_id: uuid.UUID) -> list[str]:
        return [event.type for event in self._row(run_id).events]

    def request_hash_of(self, session_id: uuid.UUID, key: str) -> str:
        return next(
            row.request_hash
            for row in self._rows.values()
            if row.session_id == session_id and row.key == key
        )

    def events_of(self, run_id: uuid.UUID) -> list[StoredEvent]:
        return list(self._row(run_id).events)

    def records_of(self, run_id: uuid.UUID) -> list[RunRecords]:
        return list(self._row(run_id).records)

    @staticmethod
    def _abandoned(row: _Row, now: datetime, unleased_grace_s: float) -> bool:
        if is_terminal(row.status) or row.status is RunStatus.NEEDS_INPUT:
            return False
        if row.lease_expires_at is not None and row.lease_expires_at < now:
            return True
        idle_since = now - timedelta(seconds=unleased_grace_s)
        return row.lease_owner is None and row.updated_at < idle_since

    def _row(self, run_id: uuid.UUID) -> _Row:
        row = self._rows.get(run_id)
        if row is None:
            raise RunNotFound
        return row

    def _append(self, row: _Row, events: Sequence[NewEvent]) -> list[StoredEvent]:
        stored = [
            normalise_event(row.run_id, len(row.events) + offset, self._clock.now(), event)
            for offset, event in enumerate(events, start=1)
        ]
        row.events.extend(stored)
        return stored

    def _snapshot(self, row: _Row) -> RunSnapshot:
        now = self._clock.now()
        return RunSnapshot(
            run_id=row.run_id,
            session_id=row.session_id,
            status=row.status,
            degraded_reasons=row.degraded_reasons,
            error_code=row.error_code,
            created_at=now,
            updated_at=now,
            completed_at=now if is_terminal(row.status) else None,
            parent_run_id=row.parent_run_id,
        )


class InMemoryLlmCallLog:
    """Keeps the model-call rows in a list, counting them like the SQL log does."""

    def __init__(self) -> None:
        self.rows: list[LlmCallRecord] = []
        self.fail_record: Exception | None = None
        self.fail_totals: Exception | None = None

    async def totals_since(self, start: datetime, provider: str) -> tuple[int, int]:
        if self.fail_totals is not None:
            raise self.fail_totals
        sent = [
            row
            for row in self.rows
            if row.created_at >= start
            and row.provider == provider
            and row.error_code != "daily_cap_reached"
        ]
        return len(sent), sum(row.input_tokens + row.output_tokens for row in sent)

    async def record(self, call: LlmCallRecord) -> None:
        if self.fail_record is not None:
            raise self.fail_record
        self.rows.append(call)


def make_llm_request(**overrides: Any) -> StructuredRequest:
    """A model request with synthetic text; override any field."""
    values: dict[str, Any] = {
        "purpose": "extract",
        "prompt_id": "extract.v1",
        "model": "test-model",
        "system": "Answer with JSON only.",
        "instructions": "Read the message between the markers.",
        "untrusted": (UntrustedBlock(label="message", text="I need $12,000 for a car."),),
        "schema": {"type": "object", "properties": {"amount": {"type": "string"}}},
        "max_output_tokens": 256,
        "timeout_s": 5.0,
        "run_id": None,
    }
    values.update(overrides)
    return StructuredRequest(**values)
