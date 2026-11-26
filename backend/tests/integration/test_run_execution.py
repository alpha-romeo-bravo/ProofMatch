"""Running and cancelling runs end to end against a real PostgreSQL."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.clock import SystemClock
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.events.inprocess_bus import InProcessEventBus
from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.adapters.fake_pipeline import FakeMatchPipeline
from proofmatch.api.app import create_app
from proofmatch.api.session import SessionId, sign_session
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.ports import MatchPipeline, NewEvent, RunContext
from proofmatch.config.settings import Settings
from proofmatch.domain.run_state import RunStatus
from tests.conftest import VALID_SECRET

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

SettingsFactory = Callable[..., Settings]


class GatedPipeline:
    """Moves to QUOTING, then waits until the test opens the gate."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()

    async def run(self, ctx: RunContext) -> None:
        await ctx.advance(
            RunStatus.PARSING, [NewEvent(type="run.status", data={"status": "PARSING"})]
        )
        await ctx.advance(
            RunStatus.QUOTING, [NewEvent(type="run.status", data={"status": "QUOTING"})]
        )
        await self.gate.wait()
        await ctx.advance(
            RunStatus.COMPLETED,
            [NewEvent(type="run.completed", data={"status": "COMPLETED", "degraded_reasons": []})],
        )


@dataclass
class Stack:
    app: FastAPI
    repository: SqlRunRepository
    executor: InProcessRunExecutor
    engine: AsyncEngine


def build_stack(
    make_settings: SettingsFactory,
    engine: AsyncEngine,
    pipeline: MatchPipeline | None = None,
    lease_renew_s: float = 10.0,
) -> Stack:
    settings = make_settings(instance_id="api-it")
    clock = SystemClock()
    repository = SqlRunRepository(engine)
    bus = InProcessEventBus()
    orchestrator = RunOrchestrator(
        repository=repository,
        bus=bus,
        clock=clock,
        pipeline=pipeline or FakeMatchPipeline(clock=clock, latency_scale=0),
        instance_id=settings.instance_id,
        lease_renew_s=lease_renew_s,
    )
    executor = InProcessRunExecutor(orchestrator)
    app = create_app(settings, [])
    app.state.run_repository = repository
    app.state.run_executor = executor
    app.state.event_bus = bus
    return Stack(app=app, repository=repository, executor=executor, engine=engine)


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


def client_for(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def create(client: httpx.AsyncClient, key: str = "idem-key-0001") -> str:
    response = await client.post(
        "/v1/runs", json={"message": "I need a loan"}, headers={"Idempotency-Key": key}
    )
    assert response.status_code in (200, 202)
    return str(response.json()["run_id"])


async def snapshot(client: httpx.AsyncClient, run_id: str) -> dict[str, object]:
    response = await client.get(f"/v1/runs/{run_id}")
    assert response.status_code == 200
    body: dict[str, object] = response.json()
    return body


async def wait_for_status(
    client: httpx.AsyncClient, run_id: str, wanted: set[str], timeout_s: float = 3.0
) -> dict[str, object]:
    async with asyncio.timeout(timeout_s):
        while True:
            body = await snapshot(client, run_id)
            if body["status"] in wanted:
                return body
            await asyncio.sleep(0.01)


async def test_created_run_executes_to_completed_degraded(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        run_id = await create(client)
        body = await wait_for_status(client, run_id, {"COMPLETED_DEGRADED"})

    assert body["degraded_reasons"] == ["partner_unavailable"]
    events = body["events"]
    assert isinstance(events, list)
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert events[0]["data"] == {"status": "RECEIVED"}
    assert events[-1]["type"] == "run.completed"
    assert events[-1]["data"]["degraded_reasons"] == ["partner_unavailable"]
    ranked = next(event for event in events if event["type"] == "offers.ranked")
    assert [offer["rank"] for offer in ranked["data"]["offers"]] == [1, 2, 3]
    assert all(offer["sponsored"] is False for offer in ranked["data"]["offers"])
    # The lease is released just after the final state is written, so wait briefly.
    async with asyncio.timeout(3.0):
        while True:
            async with stack.engine.connect() as connection:
                lease = (
                    await connection.execute(
                        text("SELECT lease_owner FROM runs WHERE id = :id"),
                        {"id": uuid.UUID(run_id)},
                    )
                ).scalar_one()
            if lease is None:
                break
            await asyncio.sleep(0.01)


async def test_idempotent_replay_does_not_run_the_pipeline_twice(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        run_id = await create(client)
        await wait_for_status(client, run_id, {"COMPLETED_DEGRADED"})
        before = await snapshot(client, run_id)
        assert await create(client) == run_id
        await asyncio.sleep(0.05)
        after = await snapshot(client, run_id)
    assert after == before


async def test_lease_renewed_while_running(
    make_settings: SettingsFactory, migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    pipeline = GatedPipeline()
    stack = build_stack(make_settings, migrated_engine, pipeline, lease_renew_s=0.03)
    run_id = uuid.UUID("00000000-0000-0000-0000-000000000000")
    try:
        async with client_for(stack.app) as client:
            run_id = uuid.UUID(await create(client))
            await wait_for_status(client, str(run_id), {"QUOTING"})

            async def lease() -> object:
                async with migrated_engine.connect() as connection:
                    return (
                        await connection.execute(
                            text("SELECT lease_owner, lease_expires_at FROM runs WHERE id = :id"),
                            {"id": run_id},
                        )
                    ).one()

            first = await lease()
            await asyncio.sleep(0.15)
            second = await lease()
        assert first.lease_owner == "api-it"  # type: ignore[attr-defined]
        assert second.lease_expires_at > first.lease_expires_at  # type: ignore[attr-defined]
    finally:
        pipeline.gate.set()
        await stack.executor.shutdown(1.0)


async def test_cancel_mid_run_yields_cancelled(
    make_settings: SettingsFactory, migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    pipeline = GatedPipeline()
    stack = build_stack(make_settings, migrated_engine, pipeline)
    try:
        async with client_for(stack.app) as client:
            run_id = await create(client)
            await wait_for_status(client, run_id, {"QUOTING"})

            response = await client.post(f"/v1/runs/{run_id}/cancel")
            assert response.status_code == 202
            assert response.json() == {"run_id": run_id}

            body = await snapshot(client, run_id)
            assert body["status"] == "CANCELLED"
            events = body["events"]
            assert isinstance(events, list)
            assert events[-1]["type"] == "run.status"
            assert events[-1]["data"] == {"status": "CANCELLED"}

            pipeline.gate.set()
            await asyncio.sleep(0.05)
            assert await snapshot(client, run_id) == body
    finally:
        pipeline.gate.set()
        await stack.executor.shutdown(1.0)


async def test_cancel_without_a_local_task_cancels_directly(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        # Created straight in the database, so no task exists in this process.
        session_id = uuid.uuid4()
        client.cookies.set("pm_session", sign_session(VALID_SECRET, SessionId(session_id)))
        await stack.repository.ensure_session(session_id)
        result = await stack.repository.create_run(session_id, "idem-key-0002", "h" * 64)

        response = await client.post(f"/v1/runs/{result.run.run_id}/cancel")
        assert response.status_code == 202
        body = await snapshot(client, str(result.run.run_id))
    assert body["status"] == "CANCELLED"


async def test_cancel_after_completion_is_409(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        run_id = await create(client)
        await wait_for_status(client, run_id, {"COMPLETED_DEGRADED"})

        response = await client.post(f"/v1/runs/{run_id}/cancel")

    assert response.status_code == 409
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "run_already_finished"


async def test_cancel_of_another_sessions_run_is_404(stack: Stack) -> None:
    async with client_for(stack.app) as owner, client_for(stack.app) as other:
        run_id = await create(owner)
        await wait_for_status(owner, run_id, {"COMPLETED_DEGRADED"})

        response = await other.post(f"/v1/runs/{run_id}/cancel")

    assert response.status_code == 404
    assert response.json()["code"] == "run_not_found"


async def test_cancel_of_unknown_run_is_404(stack: Stack) -> None:
    async with client_for(stack.app) as client:
        response = await client.post(f"/v1/runs/{uuid.uuid4()}/cancel")
    assert response.status_code == 404
    assert response.json()["code"] == "run_not_found"


async def test_shutdown_marks_unfinished_run_failed_retryable(
    make_settings: SettingsFactory, migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    pipeline = GatedPipeline()
    stack = build_stack(make_settings, migrated_engine, pipeline)
    async with client_for(stack.app) as client:
        run_id = await create(client)
        await wait_for_status(client, run_id, {"QUOTING"})

        await stack.executor.shutdown(0.1)

        body = await snapshot(client, run_id)
    assert body["status"] == "FAILED"
    events = body["events"]
    assert isinstance(events, list)
    assert events[-1]["type"] == "run.failed"
    assert events[-1]["data"] == {"code": "interrupted", "retryable": True}
