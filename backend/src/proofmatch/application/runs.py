"""Creating and reading runs: input rules, request hashing and event handling."""

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import TypeAdapter

from proofmatch.application.events import SCHEMA_VERSION, RunEvent
from proofmatch.application.ports import (
    CreateResult,
    EventBus,
    NewEvent,
    RunExecutor,
    RunNotFound,
    RunRepository,
    RunSnapshot,
    StaleStatus,
    StoredEvent,
)
from proofmatch.domain.intent import Intent, intent_to_plain
from proofmatch.domain.redaction import Redaction, redact
from proofmatch.domain.run_state import RunStatus, is_terminal

__all__ = [
    "MAX_MESSAGE_CODE_POINTS",
    "IdempotencyKeyInvalid",
    "IdempotencyKeyMissing",
    "InvalidMessage",
    "InvalidRunRequest",
    "RunAlreadyFinished",
    "RunDetail",
    "RunService",
    "compute_intent_hash",
    "compute_request_hash",
    "normalise_event",
    "to_run_event",
    "validate_idempotency_key",
    "validate_message",
]

MAX_MESSAGE_CODE_POINTS = 2000

_IDEMPOTENCY_KEY = re.compile(r"[\x21-\x7e]{8,128}")
_REQUEST_HASH_DOMAIN = b"proofmatch:request-hash:v1\x00"
_EVENT_ADAPTER: TypeAdapter[RunEvent] = TypeAdapter(RunEvent)


class InvalidMessage(Exception):
    """The message is empty, whitespace only, too long or not valid text."""


class InvalidRunRequest(Exception):
    """A run needs exactly one of a message and a structured intent."""


class RunAlreadyFinished(Exception):
    """The run is already in a terminal status, so it cannot be cancelled."""


class IdempotencyKeyMissing(Exception):
    pass


class IdempotencyKeyInvalid(Exception):
    pass


def validate_message(message: str) -> str:
    """Return the message unchanged if it is acceptable.

    Length is counted in Unicode code points, as a browser's code-point
    iterator does, so an emoji counts once.
    """
    if not message or message.isspace():
        raise InvalidMessage
    if len(message) > MAX_MESSAGE_CODE_POINTS:
        raise InvalidMessage
    try:
        message.encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate cannot be represented in UTF-8.
        raise InvalidMessage from None
    return message


def validate_idempotency_key(value: str | None) -> str:
    if value is None or value == "":
        raise IdempotencyKeyMissing
    if not _IDEMPOTENCY_KEY.fullmatch(value):
        raise IdempotencyKeyInvalid
    return value


def _keyed_hash(secret: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hmac.new(secret.encode(), _REQUEST_HASH_DOMAIN + canonical, hashlib.sha256).hexdigest()


def compute_request_hash(secret: str, message: str) -> str:
    """Keyed hash of the request, so a replay can be told from a different request.

    The raw message is hashed and then discarded; only its redacted text is stored.
    """
    return _keyed_hash(secret, {"message": message})


def compute_intent_hash(secret: str, intent: Intent) -> str:
    """Keyed hash of a structured request: the same intent always hashes the same."""
    return _keyed_hash(secret, {"intent": intent_to_plain(intent)})


def normalise_event(run_id: UUID, seq: int, at: datetime, event: NewEvent) -> StoredEvent:
    """Validate ``event`` against the contract and return it in stored form.

    Raises ``pydantic.ValidationError`` when the type or data do not match.
    """
    validated = _EVENT_ADAPTER.validate_python(
        {"seq": seq, "type": event.type, "run_id": run_id, "at": at, "data": dict(event.data)}
    )
    return StoredEvent(
        seq=seq,
        run_id=run_id,
        type=validated.type,
        schema_version=SCHEMA_VERSION,
        data=validated.data.model_dump(mode="json", exclude_none=True),
        at=validated.at,
    )


def to_run_event(stored: StoredEvent) -> RunEvent:
    """Rebuild the contract model for a stored event."""
    return _EVENT_ADAPTER.validate_python(
        {
            "seq": stored.seq,
            "type": stored.type,
            "run_id": stored.run_id,
            "at": stored.at,
            "data": dict(stored.data),
        }
    )


@dataclass(frozen=True, slots=True)
class RunDetail:
    run: RunSnapshot
    events: list[RunEvent]


class RunService:
    def __init__(
        self, repository: RunRepository, secret: str, executor: RunExecutor, bus: EventBus
    ) -> None:
        self._repository = repository
        self._secret = secret
        self._executor = executor
        self._bus = bus

    async def create(
        self,
        session_id: UUID,
        idempotency_key: str | None,
        message: str | None = None,
        *,
        intent: Intent | None = None,
    ) -> CreateResult:
        """Create a run from a message or from a structured intent; exactly one is required."""
        if (message is None) == (intent is None):
            raise InvalidRunRequest
        key = validate_idempotency_key(idempotency_key)
        redaction: Redaction | None = None
        if intent is not None:
            request_hash = compute_intent_hash(self._secret, intent)
        else:
            assert message is not None  # noqa: S101
            request_hash = compute_request_hash(self._secret, validate_message(message))
            # What is stored and read later is the redacted text; the raw message stays here.
            redaction = redact(message)
        await self._repository.ensure_session(session_id)
        result = await self._repository.create_run(session_id, key, request_hash, intent, redaction)
        if result.created:
            # A replay of an earlier request must not start the work a second time.
            self._executor.submit(result.run.run_id)
        return result

    async def get(self, session_id: UUID, run_id: UUID) -> RunDetail:
        await self._repository.ensure_session(session_id)
        run = await self._repository.get_run(session_id, run_id)
        if run is None:
            raise RunNotFound
        stored = await self._repository.events_after(run_id, 0)
        return RunDetail(run=run, events=[to_run_event(item) for item in stored])

    async def cancel(self, session_id: UUID, run_id: UUID) -> None:
        """Cancel a run of this session.

        Raises ``RunNotFound`` for an unknown run or another session's run, and
        ``RunAlreadyFinished`` when the run is already in a terminal status.
        """
        await self._repository.ensure_session(session_id)
        run = await self._repository.get_run(session_id, run_id)
        if run is None:
            raise RunNotFound
        if is_terminal(run.status):
            raise RunAlreadyFinished
        if await self._executor.cancel(run_id):
            # The task records CANCELLED itself.
            return
        await self._cancel_directly(run_id, run.status)

    async def _cancel_directly(self, run_id: UUID, status: RunStatus) -> None:
        """No task runs here: apply ``CANCELLED`` from the current status."""
        event = NewEvent(type="run.status", data={"status": RunStatus.CANCELLED.value})
        while True:
            try:
                await self._repository.apply(run_id, status, RunStatus.CANCELLED, [event])
            except StaleStatus as stale:
                if is_terminal(stale.actual):
                    raise RunAlreadyFinished from None
                # The run moved on between the read and the write; try from where it is now.
                status = stale.actual
            else:
                self._bus.publish(run_id)
                return
