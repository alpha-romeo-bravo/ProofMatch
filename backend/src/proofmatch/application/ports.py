"""Ports: what the application needs from the outside world.

Adapters implement these. Nothing here knows about SQL, HTTP or any SDK.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

from proofmatch.domain.run_state import RunStatus

__all__ = [
    "CreateResult",
    "IdempotencyConflict",
    "NewEvent",
    "RunNotFound",
    "RunRepository",
    "RunSnapshot",
    "StaleStatus",
    "StoredEvent",
]


class IdempotencyConflict(Exception):
    """The same idempotency key was reused with a different request."""


class RunNotFound(Exception):
    """No such run, or it belongs to another session."""


class StaleStatus(Exception):
    """The run is no longer in the status the caller expected."""

    def __init__(self, expected: RunStatus, actual: RunStatus) -> None:
        super().__init__(f"expected {expected.value}, found {actual.value}")
        self.expected = expected
        self.actual = actual


@dataclass(frozen=True, slots=True)
class NewEvent:
    """An event to append. ``data`` is validated against the event contract."""

    type: str
    data: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class StoredEvent:
    seq: int
    run_id: UUID
    type: str
    schema_version: int
    data: Mapping[str, Any]
    at: datetime


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    run_id: UUID
    session_id: UUID
    status: RunStatus
    degraded_reasons: tuple[str, ...]
    error_code: str | None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None


@dataclass(frozen=True, slots=True)
class CreateResult:
    created: bool
    run: RunSnapshot


class RunRepository(Protocol):
    async def ensure_session(self, session_id: UUID) -> None:
        """Create the session row if needed and refresh its ``last_seen_at``."""
        ...

    async def create_run(
        self, session_id: UUID, idempotency_key: str, request_hash: str
    ) -> CreateResult:
        """Create a run in ``RECEIVED`` with its first event, or return the existing one.

        The same key with the same hash returns the existing run with
        ``created=False``. The same key with a different hash raises
        ``IdempotencyConflict``.
        """
        ...

    async def get_run(self, session_id: UUID, run_id: UUID) -> RunSnapshot | None:
        """The run, or ``None`` when it does not exist or belongs to another session."""
        ...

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
        """Move a run to ``target`` and append ``events``, atomically.

        Raises ``RunNotFound``, ``StaleStatus`` when the status is not
        ``expected``, or ``IllegalTransition`` when the move is not allowed.
        """
        ...

    async def events_after(self, run_id: UUID, after_seq: int) -> list[StoredEvent]:
        """Events with ``seq`` greater than ``after_seq``, in order."""
        ...
