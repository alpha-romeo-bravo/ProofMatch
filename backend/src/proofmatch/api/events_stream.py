"""Server-sent stream of a run's events, resumable from the last event seen.

Every event is sent as ``id: <seq>`` and ``data: <event JSON>``, with no
``event:`` field, so a browser's ``EventSource`` reconnects with
``Last-Event-ID`` and receives only what it missed. While a run is idle the
stream sends a comment line (``: heartbeat``) so proxies keep the connection
open. The stream ends after the run's final event.
"""

import re
from collections.abc import AsyncIterable, AsyncIterator
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent

from proofmatch.api.errors import AppError
from proofmatch.api.openapi import COMPONENT_REF_TEMPLATE
from proofmatch.api.runs import get_event_bus, get_run_repository
from proofmatch.api.session import CurrentSession, SessionId
from proofmatch.application.events import RunEvent, RunStatusEvent
from proofmatch.application.ports import EventBus, RunRepository
from proofmatch.application.runs import to_run_event
from proofmatch.config.settings import Settings
from proofmatch.domain.run_state import is_terminal

__all__ = ["build_events_router", "parse_resume_point"]

# ``run_events.seq`` is a 32-bit integer: anything larger cannot be a real event id.
_MAX_SEQ = 2**31 - 1
_DIGITS = re.compile(r"[0-9]+", re.ASCII)


def parse_resume_point(header: str | None, query: str | None) -> int:
    """The sequence number after which to send events.

    The ``Last-Event-ID`` header wins over the ``after`` query value. A value
    that is not a plain non-negative integer in range is ignored: the stream
    then starts from the beginning, which is always safe because clients drop
    events they already have.
    """
    raw = header if header is not None else query
    if raw is None:
        return 0
    text = raw.strip()
    if not _DIGITS.fullmatch(text):
        return 0
    value = int(text)
    return value if value <= _MAX_SEQ else 0


def _is_final(event: RunEvent) -> bool:
    if isinstance(event, RunStatusEvent):
        return is_terminal(event.data.status)
    return event.type in ("run.completed", "run.failed")


async def _stream(
    repository: RunRepository,
    bus: EventBus,
    session_id: SessionId,
    run_id: UUID,
    after: int,
    heartbeat_s: float,
) -> AsyncIterator[ServerSentEvent]:
    last_seq = after
    while True:
        # Take the cursor before reading so an event committed while this
        # iteration is reading wakes the wait below instead of being missed.
        cursor = bus.cursor(run_id)
        # The status is read before the events: a run seen as finished has all
        # of its events stored already, so reading them next cannot miss any.
        run = await repository.get_run(session_id, run_id)
        if run is None:
            return
        stored = await repository.events_after(run_id, last_seq)
        events = [to_run_event(item) for item in stored]
        for event in events:
            yield ServerSentEvent(data=event, id=str(event.seq))
            last_seq = event.seq
        if is_terminal(run.status) or any(_is_final(event) for event in events):
            return
        if not await bus.wait(run_id, heartbeat_s, after=cursor):
            yield ServerSentEvent(comment="heartbeat")


def build_events_router() -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["runs"])

    async def owned_run(
        run_id: UUID,
        session_id: CurrentSession,
        repository: Annotated[RunRepository, Depends(get_run_repository)],
        response: Response,
    ) -> None:
        """Reject, before any byte is streamed, a run this session does not own.

        Also adds ``no-transform`` to the response. FastAPI sets ``Cache-Control:
        no-cache`` and ``X-Accel-Buffering: no`` on a stream itself and appends
        the headers set here as further lines, so a client reads
        ``Cache-Control: no-cache, no-transform``. It has to happen here: the
        body of a streaming route only runs after the headers have been sent.
        """
        response.headers["Cache-Control"] = "no-transform"
        await repository.ensure_session(session_id)
        if await repository.get_run(session_id, run_id) is None:
            raise AppError("run_not_found", 404, "Run not found")

    stream_responses: dict[int | str, dict[str, Any]] = {
        200: {
            "description": "Server-sent events; each `data` is a RunEvent and each `id` its seq.",
            "content": {
                "text/event-stream": {
                    "itemSchema": {
                        "type": "object",
                        "required": ["data"],
                        "properties": {
                            "id": {"type": "string"},
                            "data": {
                                "type": "string",
                                "contentMediaType": "application/json",
                                "contentSchema": {
                                    "$ref": COMPONENT_REF_TEMPLATE.format(model="RunEvent")
                                },
                            },
                        },
                    }
                }
            },
        },
        404: {
            "description": "Run not found",
            "content": {
                "application/problem+json": {
                    "schema": {"$ref": COMPONENT_REF_TEMPLATE.format(model="ProblemDetails")}
                }
            },
        },
    }

    @router.get(
        "/runs/{run_id}/events",
        response_class=EventSourceResponse,
        responses=stream_responses,
    )
    async def stream_run_events(
        request: Request,
        run_id: UUID,
        _owned: Annotated[None, Depends(owned_run)],
        session_id: CurrentSession,
        repository: Annotated[RunRepository, Depends(get_run_repository)],
        bus: Annotated[EventBus, Depends(get_event_bus)],
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
        after: Annotated[str | None, Query()] = None,
    ) -> AsyncIterable[ServerSentEvent]:
        settings: Settings = request.app.state.settings
        start = parse_resume_point(last_event_id, after)
        async for item in _stream(repository, bus, session_id, run_id, start, settings.heartbeat_s):
            yield item

    return router
