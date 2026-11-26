"""Creating and reading runs: input rules, request hashing and event handling."""

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from pydantic import TypeAdapter

from proofmatch.application.events import SCHEMA_VERSION, RunEvent
from proofmatch.application.ports import (
    CreateResult,
    NewEvent,
    RunNotFound,
    RunRepository,
    RunSnapshot,
    StoredEvent,
)

__all__ = [
    "MAX_MESSAGE_CODE_POINTS",
    "IdempotencyKeyInvalid",
    "IdempotencyKeyMissing",
    "InvalidMessage",
    "RunDetail",
    "RunService",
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


def compute_request_hash(secret: str, message: str) -> str:
    """Keyed hash of the request, so a replay can be told from a different request.

    The message is hashed and then discarded; it is never stored.
    """
    canonical = json.dumps(
        {"message": message}, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hmac.new(secret.encode(), _REQUEST_HASH_DOMAIN + canonical, hashlib.sha256).hexdigest()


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
        data=validated.data.model_dump(mode="json"),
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
    def __init__(self, repository: RunRepository, secret: str) -> None:
        self._repository = repository
        self._secret = secret

    async def create(
        self, session_id: UUID, idempotency_key: str | None, message: str
    ) -> CreateResult:
        key = validate_idempotency_key(idempotency_key)
        valid = validate_message(message)
        request_hash = compute_request_hash(self._secret, valid)
        await self._repository.ensure_session(session_id)
        return await self._repository.create_run(session_id, key, request_hash)

    async def get(self, session_id: UUID, run_id: UUID) -> RunDetail:
        await self._repository.ensure_session(session_id)
        run = await self._repository.get_run(session_id, run_id)
        if run is None:
            raise RunNotFound
        stored = await self._repository.events_after(run_id, 0)
        return RunDetail(run=run, events=[to_run_event(item) for item in stored])
