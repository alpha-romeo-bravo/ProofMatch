"""The run creation API against a real PostgreSQL."""

import uuid
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.api.app import create_app
from proofmatch.api.session import COOKIE_NAME
from proofmatch.config.settings import Settings
from tests.conftest import LogCapture
from tests.fakes import RecordingBus, RecordingExecutor

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

SettingsFactory = Callable[..., Settings]
EMOJI = "\N{GRINNING FACE}"
KEY = "idem-key-0001"


@pytest.fixture
def app(
    make_settings: SettingsFactory, migrated_engine: AsyncEngine, db_session: AsyncSession
) -> FastAPI:
    # ``db_session`` empties every table after the test.
    application = create_app(make_settings(), [])
    application.state.run_repository = SqlRunRepository(migrated_engine)
    application.state.run_executor = RecordingExecutor()
    application.state.event_bus = RecordingBus()
    return application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest.fixture
async def other_client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


async def _post(
    client: httpx.AsyncClient, message: object, key: str | None = KEY
) -> httpx.Response:
    headers = {"Idempotency-Key": key} if key is not None else {}
    return await client.post("/v1/runs", json={"message": message}, headers=headers)


async def test_create_run_returns_202_and_a_run_id(client: httpx.AsyncClient) -> None:
    response = await _post(client, "I need a loan to consolidate debt")
    assert response.status_code == 202
    body = response.json()
    assert set(body) == {"run_id"}
    uuid.UUID(body["run_id"])
    assert COOKIE_NAME in response.headers["set-cookie"]


async def test_same_key_same_body_returns_same_run(client: httpx.AsyncClient) -> None:
    first = await _post(client, "I need a loan")
    second = await _post(client, "I need a loan")
    assert first.status_code == 202
    assert second.status_code == 200
    assert second.json() == first.json()
    snapshot = await client.get(f"/v1/runs/{first.json()['run_id']}")
    assert len(snapshot.json()["events"]) == 1


async def test_same_key_different_body_is_422(client: httpx.AsyncClient) -> None:
    await _post(client, "I need a loan")
    response = await _post(client, "I need a different loan")
    assert response.status_code == 422
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "idempotency_key_reused"


async def test_same_key_from_another_session_is_a_separate_run(
    client: httpx.AsyncClient, other_client: httpx.AsyncClient
) -> None:
    first = await _post(client, "I need a loan")
    second = await _post(other_client, "I need a loan")
    assert second.status_code == 202
    assert second.json()["run_id"] != first.json()["run_id"]


async def test_missing_idempotency_key_is_400(client: httpx.AsyncClient) -> None:
    response = await _post(client, "I need a loan", key=None)
    assert response.status_code == 400
    assert response.json()["code"] == "idempotency_key_required"


@pytest.mark.parametrize("key", ["short", "x" * 129, "has space inside"])
async def test_malformed_idempotency_key_is_400(client: httpx.AsyncClient, key: str) -> None:
    response = await client.post(
        "/v1/runs",
        json={"message": "I need a loan"},
        headers={"Idempotency-Key": key},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "invalid_idempotency_key"


async def test_message_length_counts_code_points(client: httpx.AsyncClient) -> None:
    assert (await _post(client, EMOJI * 2000, key="key-length-ok")).status_code == 202
    too_long = await _post(client, EMOJI * 2001, key="key-length-bad")
    assert too_long.status_code == 422
    assert too_long.json()["code"] == "invalid_message"
    assert (await _post(client, "   ", key="key-blank-01")).status_code == 422
    assert (await _post(client, "", key="key-empty-01")).json()["code"] == "invalid_message"


async def test_lone_surrogate_message_is_422_not_500(client: httpx.AsyncClient) -> None:
    body = r'{"message": "hello \ud83d"}'
    response = await client.post(
        "/v1/runs",
        content=body,
        headers={"Idempotency-Key": KEY, "Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_message"


async def test_body_over_16_kib_is_413(client: httpx.AsyncClient) -> None:
    response = await _post(client, "a" * (16 * 1024 + 1))
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"


async def test_get_run_returns_snapshot_with_events(client: httpx.AsyncClient) -> None:
    created = await _post(client, "I need a loan")
    run_id = created.json()["run_id"]
    response = await client.get(f"/v1/runs/{run_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["run_id"] == run_id
    assert body["status"] == "RECEIVED"
    assert body["degraded_reasons"] == []
    assert len(body["events"]) == 1
    event = body["events"][0]
    assert (event["seq"], event["type"], event["run_id"]) == (1, "run.status", run_id)
    assert event["data"] == {"status": "RECEIVED"}
    assert event["at"]


async def test_other_session_gets_404(
    client: httpx.AsyncClient, other_client: httpx.AsyncClient
) -> None:
    run_id = (await _post(client, "I need a loan")).json()["run_id"]
    response = await other_client.get(f"/v1/runs/{run_id}")
    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "run_not_found"


async def test_unknown_run_gets_404(client: httpx.AsyncClient) -> None:
    response = await client.get(f"/v1/runs/{uuid.uuid4()}")
    assert response.status_code == 404
    assert response.json()["code"] == "run_not_found"


async def test_tampered_cookie_gets_a_fresh_session_not_an_error(
    client: httpx.AsyncClient, app: FastAPI
) -> None:
    run_id = (await _post(client, "I need a loan")).json()["run_id"]
    transport = httpx.ASGITransport(app=app)
    forged = f"{uuid.uuid4()}.AAAAAAAAAAAA"
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", headers={"Cookie": f"{COOKIE_NAME}={forged}"}
    ) as stranger:
        response = await stranger.get(f"/v1/runs/{run_id}")
    assert response.status_code == 404


async def test_sessions_are_recorded(
    client: httpx.AsyncClient, migrated_engine: AsyncEngine
) -> None:
    await _post(client, "I need a loan")
    async with migrated_engine.connect() as connection:
        count = (await connection.execute(text("SELECT count(*) FROM sessions"))).scalar_one()
    assert count == 1


async def test_raw_identifiers_never_persisted_or_logged(
    client: httpx.AsyncClient, migrated_engine: AsyncEngine, log_capture: LogCapture
) -> None:
    identifiers = ("512-555-0100", "ana@example.com", "4111 1111 1111 1111")
    message = f"I need a loan. Call {identifiers[0]}, mail {identifiers[1]}, card {identifiers[2]}"
    created = await _post(client, message)
    assert created.status_code == 202
    await _post(client, message)  # replay
    await _post(client, message + " changed")  # conflict
    await client.get(f"/v1/runs/{created.json()['run_id']}")

    async with migrated_engine.connect() as connection:
        rows: list[str] = []
        for table in ("runs", "run_events", "sessions"):
            # Row-to-text covers every column, whatever its type.
            result = await connection.execute(text(f"SELECT t::text FROM {table} t"))  # noqa: S608
            rows.extend(r[0] for r in result)
        redacted = (
            (await connection.execute(text("SELECT redacted_message FROM runs"))).scalars().all()
        )
    assert rows
    for needle in (*identifiers, "555-0100", "4111"):
        assert not any(needle in row for row in rows)
        assert needle not in log_capture.text
    assert redacted == ["I need a loan. Call [PHONE], mail [EMAIL], card [CARD]"]


async def test_streamed_oversize_body_is_413_through_the_api(client: httpx.AsyncClient) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield b'{"message": "'
        for _ in range(20):
            yield b"x" * 1024
        yield b'"}'

    response = await client.post(
        "/v1/runs",
        content=chunks(),
        headers={"Idempotency-Key": KEY, "Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"
