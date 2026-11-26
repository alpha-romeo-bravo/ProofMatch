"""The run event stream: resume, heartbeat and close, against a real PostgreSQL.

``httpx.ASGITransport`` returns a response only once the application has
finished, so it can only exercise streams that end. Streams that stay open
(heartbeats, waking on a new event, a client leaving) run against a real
uvicorn server on a free localhost port instead.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.events.inprocess_bus import InProcessEventBus
from proofmatch.config.settings import Settings
from tests.integration.test_run_execution import (
    GatedPipeline,
    Stack,
    build_stack,
    client_for,
    create,
    wait_for_status,
)

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

SettingsFactory = Callable[..., Settings]
TERMINAL_TIMEOUT_S = 5.0


@dataclass
class Frame:
    """One blank-line-terminated block of an event stream."""

    id: str | None = None
    event: str | None = None
    data: list[str] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)

    @property
    def payload(self) -> dict[str, object]:
        loaded: dict[str, object] = json.loads("\n".join(self.data))
        return loaded


def parse_stream(text: str) -> list[Frame]:
    frames: list[Frame] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        frame = Frame()
        for line in block.split("\n"):
            name, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if name == "":
                frame.comments.append(value)
            elif name == "id":
                frame.id = value
            elif name == "event":
                frame.event = value
            elif name == "data":
                frame.data.append(value)
        frames.append(frame)
    return frames


def events_of(frames: list[Frame]) -> list[Frame]:
    return [frame for frame in frames if frame.data]


@pytest.fixture
async def stack(
    make_settings: SettingsFactory, migrated_engine: AsyncEngine, db_session: AsyncSession
) -> AsyncIterator[Stack]:
    # ``db_session`` empties every table after the test.
    built = build_stack(make_settings, migrated_engine)
    try:
        yield built
    finally:
        await built.executor.shutdown(0.5)


@asynccontextmanager
async def serve(app: FastAPI) -> AsyncIterator[str]:
    """Run ``app`` on a free localhost port and yield its base URL."""
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        lifespan="off",
        http="h11",
        ws="none",
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(TERMINAL_TIMEOUT_S):
            while not server.started:
                if task.done():
                    task.result()
                await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, TERMINAL_TIMEOUT_S)


@dataclass
class Live:
    stack: Stack
    pipeline: GatedPipeline
    client: httpx.AsyncClient

    @property
    def bus(self) -> InProcessEventBus:
        bus: InProcessEventBus = self.stack.app.state.event_bus
        return bus


@asynccontextmanager
async def live(
    make_settings: SettingsFactory, engine: AsyncEngine, heartbeat_s: float
) -> AsyncIterator[Live]:
    """A real server whose runs stop in QUOTING until the test opens the gate."""
    pipeline = GatedPipeline()

    def settings(**overrides: object) -> Settings:
        return make_settings(heartbeat_s=heartbeat_s, **overrides)

    stack = build_stack(settings, engine, pipeline)
    try:
        async with (
            serve(stack.app) as base_url,
            httpx.AsyncClient(base_url=base_url) as client,
        ):
            yield Live(stack, pipeline, client)
    finally:
        pipeline.gate.set()
        await stack.executor.shutdown(1.0)


async def eventually(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(TERMINAL_TIMEOUT_S):
        while True:
            if condition():
                return
            await asyncio.sleep(0.01)


async def get_stream(client: httpx.AsyncClient, run_id: str, **kwargs: object) -> httpx.Response:
    async with asyncio.timeout(TERMINAL_TIMEOUT_S):
        return await client.get(f"/v1/runs/{run_id}/events", **kwargs)  # type: ignore[arg-type]


async def finished_run(client: httpx.AsyncClient) -> tuple[str, list[dict[str, object]]]:
    run_id = await create(client)
    body = await wait_for_status(client, run_id, {"COMPLETED_DEGRADED"})
    events = body["events"]
    assert isinstance(events, list)
    return run_id, events


async def test_stream_delivers_all_events_then_closes_after_terminal(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        # Opened right after creation: the run is still executing, so the
        # stream must wait for the rest and end by itself.
        run_id = await create(client)
        response = await get_stream(client, run_id)
        snapshot = (await client.get(f"/v1/runs/{run_id}")).json()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = parse_stream(response.text)
    assert all(not frame.comments for frame in frames)
    assert all(frame.event is None for frame in frames)
    assert [frame.id for frame in frames] == [str(n) for n in range(1, len(frames) + 1)]
    assert [frame.payload for frame in frames] == snapshot["events"]
    assert frames[-1].payload["type"] == "run.completed"


async def test_stream_headers_discourage_buffering_and_transformation(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        run_id, _ = await finished_run(client)
        response = await get_stream(client, run_id)

    # FastAPI adds ``no-cache`` and this route adds ``no-transform``: two header
    # lines that a client reads as one list.
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers.get_list("x-accel-buffering") == ["no"]
    assert response.headers["content-type"].startswith("text/event-stream")


async def test_resume_from_last_event_id_sends_only_later_events(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        run_id, events = await finished_run(client)
        assert len(events) > 3
        response = await get_stream(client, run_id, headers={"Last-Event-ID": "3"})
        via_query = await get_stream(client, run_id, params={"after": "3"})
        header_wins = await get_stream(
            client, run_id, headers={"Last-Event-ID": "3"}, params={"after": "1"}
        )

    expected = [str(event["seq"]) for event in events if int(str(event["seq"])) > 3]
    for received in (response, via_query, header_wins):
        assert received.status_code == 200
        assert [frame.id for frame in parse_stream(received.text)] == expected


async def test_stream_of_finished_run_replays_and_closes_immediately(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        run_id, events = await finished_run(client)
        response = await get_stream(client, run_id)

    frames = parse_stream(response.text)
    assert [frame.payload for frame in frames] == events


async def test_resume_after_the_final_event_closes_without_events(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        run_id, events = await finished_run(client)
        last = str(events[-1]["seq"])
        at_end = await get_stream(client, run_id, headers={"Last-Event-ID": last})
        beyond = await get_stream(client, run_id, headers={"Last-Event-ID": "9999"})

    assert at_end.status_code == beyond.status_code == 200
    assert at_end.text == ""
    assert beyond.text == ""


@pytest.mark.parametrize("value", ["abc", "-5", "", "1.5", " ", "99999999999999999999", "١٢"])
async def test_invalid_last_event_id_treated_as_zero(stack: Stack, value: str) -> None:
    async with client_for(stack.app) as client:
        run_id, events = await finished_run(client)
        # Header values travel as ASCII; the non-ASCII digits can only arrive in the query.
        headers = {"Last-Event-ID": value} if value.isascii() else {}
        from_header = await get_stream(client, run_id, headers=headers)
        from_query = await get_stream(client, run_id, params={"after": value})

    for response in (from_header, from_query):
        assert response.status_code == 200
        assert [frame.payload for frame in parse_stream(response.text)] == events


async def test_other_session_stream_is_404(stack: Stack) -> None:
    async with client_for(stack.app) as owner, client_for(stack.app) as other:
        run_id, _ = await finished_run(owner)
        response = await get_stream(other, run_id)

    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "run_not_found"


async def test_unknown_run_stream_is_404(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        response = await get_stream(client, str(uuid.uuid4()))
        malformed = await get_stream(client, "not-a-uuid")

    assert response.status_code == 404
    assert response.json()["code"] == "run_not_found"
    assert malformed.status_code == 422


async def test_heartbeat_comment_when_idle(
    make_settings: SettingsFactory, migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    async with live(make_settings, migrated_engine, heartbeat_s=0.05) as server:
        run_id = await create(server.client)
        await wait_for_status(server.client, run_id, {"QUOTING"})

        lines: list[str] = []
        async with (
            asyncio.timeout(TERMINAL_TIMEOUT_S),
            server.client.stream("GET", f"/v1/runs/{run_id}/events") as response,
        ):
            assert response.status_code == 200
            async for line in response.aiter_lines():
                lines.append(line)
                if lines.count(": heartbeat") >= 3:
                    break

    heartbeats = [line for line in lines if line.startswith(":")]
    assert heartbeats == [": heartbeat"] * 3
    # The events that already exist arrive first, then only heartbeats.
    ids = [line for line in lines if line.startswith("id:")]
    assert ids == [f"id: {n}" for n in range(1, len(ids) + 1)]
    assert len(ids) >= 3


async def test_idle_stream_wakes_on_new_event_and_closes(
    make_settings: SettingsFactory, migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    # A long heartbeat shows the stream is woken by the event, not by the timeout.
    async with live(make_settings, migrated_engine, heartbeat_s=30.0) as server:
        run_id = await create(server.client)
        await wait_for_status(server.client, run_id, {"QUOTING"})

        seen: list[str] = []
        async with (
            asyncio.timeout(TERMINAL_TIMEOUT_S),
            server.client.stream("GET", f"/v1/runs/{run_id}/events") as response,
        ):
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    seen.append(json.loads(line.removeprefix("data: "))["type"])
                    if len(seen) == 3:
                        # Caught up and now idle: let the run finish.
                        server.pipeline.gate.set()
            # The loop ends only because the server closed the stream.

    assert len(seen) > 3
    assert seen[-1] == "run.completed"


async def test_client_disconnect_releases_the_waiter(
    make_settings: SettingsFactory, migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    async with live(make_settings, migrated_engine, heartbeat_s=30.0) as server:
        run_id = await create(server.client)
        await wait_for_status(server.client, run_id, {"QUOTING"})
        run_uuid = uuid.UUID(run_id)

        async with server.client.stream("GET", f"/v1/runs/{run_id}/events") as response:
            await eventually(lambda: server.bus.waiter_count(run_uuid) == 1)
            assert response.status_code == 200
        # Leaving the block closed the connection; the idle wait must end with it.
        await eventually(lambda: server.bus.waiter_count(run_uuid) == 0)
