"""Messages are redacted before anything is stored: columns, events and logs hold no raw value."""

import uuid
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.api.app import create_app
from proofmatch.config.settings import Settings
from tests.conftest import LogCapture
from tests.fakes import RecordingBus, RecordingExecutor

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

SettingsFactory = Callable[..., Settings]
KEY = "idem-key-0001"
PHONE = "(512) 555-0100"
EMAIL = "ana@example.com"
CARD = "4111 1111 1111 1111"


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


async def _post(client: httpx.AsyncClient, message: str, key: str = KEY) -> httpx.Response:
    return await client.post(
        "/v1/runs", json={"message": message}, headers={"Idempotency-Key": key}
    )


async def _stored(engine: AsyncEngine, run_id: str) -> tuple[str | None, object]:
    async with engine.connect() as connection:
        row = (
            await connection.execute(
                text("SELECT redacted_message, redaction_summary FROM runs WHERE id = :id"),
                {"id": uuid.UUID(run_id)},
            )
        ).one()
    return row.redacted_message, row.redaction_summary


async def test_phone_number_is_stored_as_a_placeholder(
    client: httpx.AsyncClient, migrated_engine: AsyncEngine
) -> None:
    created = await _post(client, f"I need $8,000 over 36 months, call {PHONE}")
    assert created.status_code == 202
    message, summary = await _stored(migrated_engine, created.json()["run_id"])
    assert message == "I need $8,000 over 36 months, call [PHONE]"
    assert summary == {"phone": 1}


async def test_no_column_holds_a_raw_identifier(
    client: httpx.AsyncClient, migrated_engine: AsyncEngine
) -> None:
    created = await _post(client, f"call {PHONE} or write {EMAIL}, card {CARD}")
    run_id = created.json()["run_id"]
    await client.get(f"/v1/runs/{run_id}")

    async with migrated_engine.connect() as connection:
        rows: list[str] = []
        for table in ("runs", "run_events", "sessions"):
            # Row-to-text covers every column, whatever its type.
            result = await connection.execute(text(f"SELECT t::text FROM {table} t"))  # noqa: S608
            rows.extend(r[0] for r in result)
    assert any("[PHONE]" in row for row in rows)
    for needle in (PHONE, "555-0100", EMAIL, CARD, "4111"):
        assert not any(needle in row for row in rows)


async def test_redaction_applied_event_follows_received_and_holds_no_values(
    client: httpx.AsyncClient,
) -> None:
    created = await _post(client, f"call {PHONE} or write {EMAIL}, again {PHONE}")
    run_id = created.json()["run_id"]
    body = (await client.get(f"/v1/runs/{run_id}")).json()
    events = body["events"]
    assert [(e["seq"], e["type"]) for e in events] == [(1, "run.status"), (2, "redaction.applied")]
    assert events[0]["data"] == {"status": "RECEIVED"}
    assert events[1]["data"] == {
        "types": [{"type": "email", "count": 1}, {"type": "phone", "count": 2}]
    }
    assert PHONE not in str(events)
    assert EMAIL not in str(events)


async def test_message_without_identifiers_stores_itself_and_adds_no_event(
    client: httpx.AsyncClient, migrated_engine: AsyncEngine
) -> None:
    created = await _post(client, "I need $8,000 over 36 months")
    run_id = created.json()["run_id"]
    message, summary = await _stored(migrated_engine, run_id)
    assert message == "I need $8,000 over 36 months"
    assert summary == {}
    events = (await client.get(f"/v1/runs/{run_id}")).json()["events"]
    assert [e["type"] for e in events] == ["run.status"]


async def test_replay_writes_nothing_more(
    client: httpx.AsyncClient, migrated_engine: AsyncEngine
) -> None:
    message = f"call {PHONE}"
    first = await _post(client, message)
    second = await _post(client, message)
    assert (first.status_code, second.status_code) == (202, 200)
    events = (await client.get(f"/v1/runs/{first.json()['run_id']}")).json()["events"]
    assert [e["type"] for e in events] == ["run.status", "redaction.applied"]
    async with migrated_engine.connect() as connection:
        count = (await connection.execute(text("SELECT count(*) FROM runs"))).scalar_one()
    assert count == 1


async def test_messages_that_differ_only_in_a_masked_value_are_different_requests(
    client: httpx.AsyncClient,
) -> None:
    await _post(client, "call 512-555-0100")
    response = await _post(client, "call 512-555-0101")
    assert response.status_code == 422
    assert response.json()["code"] == "idempotency_key_reused"


async def test_structured_intent_stores_no_message(
    client: httpx.AsyncClient, migrated_engine: AsyncEngine
) -> None:
    response = await client.post(
        "/v1/runs",
        json={
            "intent": {
                "amount_cents": 800_000,
                "purpose": "debt_consolidation",
                "credit_band": "fair",
                "annual_income_cents": 4_800_000,
                "employment": "employed",
                "state": "TX",
            }
        },
        headers={"Idempotency-Key": KEY},
    )
    assert response.status_code == 202
    message, summary = await _stored(migrated_engine, response.json()["run_id"])
    assert (message, summary) == (None, None)


async def test_identifiers_are_not_logged(
    client: httpx.AsyncClient, log_capture: LogCapture
) -> None:
    message = f"call {PHONE}, mail {EMAIL}, card {CARD}"
    created = await _post(client, message)
    await _post(client, message)  # replay
    await _post(client, message + " changed")  # conflict
    await client.get(f"/v1/runs/{created.json()['run_id']}")
    assert log_capture.text
    for needle in (PHONE, "555-0100", EMAIL, CARD, "4111"):
        assert needle not in log_capture.text
