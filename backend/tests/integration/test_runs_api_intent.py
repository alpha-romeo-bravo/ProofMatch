"""Posting a structured intent to the run creation API, against a real PostgreSQL."""

import uuid
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.api.app import create_app
from proofmatch.config.settings import Settings
from tests.fakes import RecordingBus, RecordingExecutor

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

SettingsFactory = Callable[..., Settings]
KEY = "idem-key-0001"

INTENT_BODY: dict[str, object] = {
    "amount_cents": 1_200_000,
    "purpose": "home_improvement",
    "credit_band": "good",
    "annual_income_cents": 7_200_000,
    "employment": "self_employed",
    "state": "ca",
}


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
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http:
        yield http


async def _post(
    client: httpx.AsyncClient, body: dict[str, object], key: str = KEY
) -> httpx.Response:
    return await client.post("/v1/runs", json=body, headers={"Idempotency-Key": key})


async def test_a_structured_intent_creates_a_run_and_is_stored(
    client: httpx.AsyncClient, app: FastAPI
) -> None:
    response = await _post(client, {"intent": INTENT_BODY})
    assert response.status_code == 202
    run_id = uuid.UUID(response.json()["run_id"])
    stored = await app.state.run_repository.stored_intent(run_id)
    assert stored is not None
    assert (stored.amount_cents, stored.state, stored.credit_band.value) == (
        1_200_000,
        "CA",
        "good",
    )
    assert app.state.run_executor.submitted == [run_id]


async def test_a_structured_intent_replays_by_its_content(client: httpx.AsyncClient) -> None:
    first = await _post(client, {"intent": INTENT_BODY})
    same = await _post(client, {"intent": {**INTENT_BODY, "state": "CA"}})
    other = await _post(client, {"intent": {**INTENT_BODY, "amount_cents": 1_300_000}})
    assert same.status_code == 200
    assert same.json() == first.json()
    assert other.status_code == 422
    assert other.json()["code"] == "idempotency_key_reused"


async def test_a_message_and_an_intent_cannot_share_a_key(client: httpx.AsyncClient) -> None:
    await _post(client, {"message": "I need a loan"})
    response = await _post(client, {"intent": INTENT_BODY})
    assert response.status_code == 422
    assert response.json()["code"] == "idempotency_key_reused"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": None, "intent": None},
        {"message": "I need a loan", "intent": INTENT_BODY},
    ],
    ids=["neither", "both_null", "both"],
)
async def test_exactly_one_of_message_and_intent_is_required(
    client: httpx.AsyncClient, body: dict[str, object]
) -> None:
    response = await _post(client, body)
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


@pytest.mark.parametrize(
    "change",
    [
        {"amount_cents": 0},
        {"amount_cents": 12.5},
        {"amount_cents": "1200000"},
        {"amount_cents": 10**15},
        {"purpose": "vacation"},
        {"credit_band": "stellar"},
        {"employment": "astronaut"},
        {"state": "ZZ"},
        {"state": "T"},
        {"annual_income_cents": -1},
        {"monthly_debt_cents": -5},
        {"preferred_term_months": 0},
        {"preferred_term_months": 100_000},
        {"current_debt_apr": 22.5},
        {"current_debt_apr": "-3"},
        {"surprise": "field"},
    ],
)
async def test_an_invalid_structured_intent_is_422(
    client: httpx.AsyncClient, change: dict[str, object]
) -> None:
    response = await _post(client, {"intent": {**INTENT_BODY, **change}})
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


@pytest.mark.parametrize("field", list(INTENT_BODY))
async def test_each_required_field_is_required(client: httpx.AsyncClient, field: str) -> None:
    body = {k: v for k, v in INTENT_BODY.items() if k != field}
    response = await _post(client, {"intent": body})
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


async def test_optional_intent_fields_are_accepted_and_stored(
    client: httpx.AsyncClient, app: FastAPI
) -> None:
    body = {
        **INTENT_BODY,
        "monthly_debt_cents": 40_000,
        "preferred_term_months": 48,
        "max_monthly_payment_cents": 50_000,
        "current_debt_apr": "21.5",
    }
    response = await _post(client, {"intent": body})
    assert response.status_code == 202
    stored = await app.state.run_repository.stored_intent(uuid.UUID(response.json()["run_id"]))
    assert stored is not None
    assert str(stored.current_debt_apr) == "21.5"
    assert stored.max_monthly_payment_cents == 50_000
    assert stored.monthly_debt_cents == 40_000
    assert stored.preferred_term_months == 48
