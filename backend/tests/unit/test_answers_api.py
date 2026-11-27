"""The answers endpoint: what it accepts, what it refuses and how it says so."""

import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from proofmatch.api.app import create_app
from proofmatch.api.session import COOKIE_NAME, SessionId, session_hash, sign_session
from proofmatch.application.ports import NewEvent, RunRecords
from proofmatch.config.settings import Settings
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.run_state import RunStatus
from tests.conftest import VALID_SECRET, LogCapture
from tests.fakes import InMemoryRunRepository, ManualClock, RecordingBus, RecordingExecutor

pytestmark = pytest.mark.anyio

SessionFactory = Callable[..., Settings]
SESSION = uuid.uuid4()
KEY = "answer-key-01"
HEADERS = {"Idempotency-Key": KEY}
FINISHED = Intent(
    amount_cents=800_000,
    purpose=Purpose.DEBT_CONSOLIDATION,
    credit_band=CreditBand.FAIR,
    annual_income_cents=4_800_000,
    employment=Employment.EMPLOYED,
    state="TX",
)


class Stack:
    def __init__(self, client: httpx.AsyncClient, repository: InMemoryRunRepository) -> None:
        self.client = client
        self.repository = repository

    async def move(self, run_id: uuid.UUID, current: RunStatus, target: RunStatus) -> None:
        event = NewEvent("run.status", {"status": target.value})
        await self.repository.apply(run_id, current, target, [event])

    async def waiting_run(self) -> uuid.UUID:
        created = await self.repository.create_run(SESSION, "create-key-1", "h" * 64)
        run_id = created.run.run_id
        await self.move(run_id, RunStatus.RECEIVED, RunStatus.PARSING)
        await self.repository.apply(
            run_id,
            RunStatus.PARSING,
            RunStatus.NEEDS_INPUT,
            [NewEvent("run.status", {"status": "NEEDS_INPUT"})],
            records=RunRecords(partial_intent=IntentDraft(amount_cents=800_000)),
        )
        return run_id

    async def post(
        self,
        run_id: uuid.UUID | str,
        body: Any,
        headers: dict[str, str] | None = HEADERS,
    ) -> httpx.Response:
        return await self.client.post(
            f"/v1/runs/{run_id}/answers", json=body, headers=headers or {}
        )


@pytest.fixture
async def stack(make_settings: SessionFactory) -> AsyncIterator[Stack]:
    app = create_app(make_settings(), [])
    repository = InMemoryRunRepository(ManualClock())
    app.state.run_repository = repository
    app.state.run_executor = RecordingExecutor()
    app.state.event_bus = RecordingBus()
    cookie = sign_session(VALID_SECRET, SessionId(SESSION))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={COOKIE_NAME: cookie},
    ) as client:
        yield Stack(client, repository)


async def test_valid_answers_resume_the_run_and_answer_202(stack: Stack) -> None:
    run_id = await stack.waiting_run()

    response = await stack.post(run_id, {"answers": {"state": "tx", "purpose": "medical"}})

    assert response.status_code == 202
    assert response.json() == {"run_id": str(run_id)}
    assert stack.repository.status_of(run_id) is RunStatus.PARSING


async def test_every_answerable_field_is_accepted(stack: Stack) -> None:
    run_id = await stack.waiting_run()
    answers = {
        "amount": 500_000,
        "purpose": "home_improvement",
        "credit_band": "good",
        "annual_income": 6_000_000,
        "employment": "retired",
        "state": "DC",
        "monthly_debt": 10_000,
        "preferred_term": 36,
        "max_monthly_payment": 40_000,
        "current_debt_apr": "19.9",
    }

    response = await stack.post(run_id, {"answers": answers})

    assert response.status_code == 202
    stored = stack.repository.partial_intent_of(run_id)
    assert stored is not None
    assert stored.complete().state == "DC"
    assert stored.complete().current_debt_apr is not None


async def test_the_same_request_again_is_a_200_replay(stack: Stack) -> None:
    run_id = await stack.waiting_run()
    first = await stack.post(run_id, {"answers": {"state": "TX"}})

    again = await stack.post(run_id, {"answers": {"state": "tx"}})

    assert (first.status_code, again.status_code) == (202, 200)
    assert again.json() == first.json()


async def test_the_same_key_with_other_answers_is_422_key_reused(stack: Stack) -> None:
    run_id = await stack.waiting_run()
    await stack.post(run_id, {"answers": {"state": "TX"}})

    response = await stack.post(run_id, {"answers": {"state": "CA"}})

    assert response.status_code == 422
    assert response.json()["code"] == "idempotency_key_reused"


async def test_a_run_that_is_working_is_409_run_busy(stack: Stack) -> None:
    run_id = await stack.waiting_run()
    await stack.move(run_id, RunStatus.NEEDS_INPUT, RunStatus.PARSING)

    response = await stack.post(run_id, {"answers": {"state": "TX"}})

    assert response.status_code == 409
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["code"] == "run_busy"
    assert body["title"] == "The run cannot take answers now"


async def test_an_unknown_run_and_another_sessions_run_are_404(stack: Stack) -> None:
    other = (await stack.repository.create_run(uuid.uuid4(), "other-key-1", "h" * 64)).run.run_id

    for run_id in (uuid.uuid4(), other):
        response = await stack.post(run_id, {"answers": {"state": "TX"}})
        assert response.status_code == 404
        assert response.json()["code"] == "run_not_found"


async def test_a_run_id_that_is_not_a_uuid_is_422(stack: Stack) -> None:
    response = await stack.post("not-a-uuid", {"answers": {"state": "TX"}})

    assert response.status_code == 422
    assert response.json()["errors"][0]["loc"] == ["path", "run_id"]


async def test_a_missing_idempotency_key_is_400(stack: Stack) -> None:
    run_id = await stack.waiting_run()

    response = await stack.post(run_id, {"answers": {"state": "TX"}}, headers={"X-Other": "1"})

    assert response.status_code == 400
    assert response.json()["code"] == "idempotency_key_required"


@pytest.mark.parametrize("key", ["short", "has space1", "x" * 129])
async def test_a_malformed_idempotency_key_is_400(stack: Stack, key: str) -> None:
    run_id = await stack.waiting_run()

    response = await stack.post(run_id, {"answers": {"state": "TX"}}, {"Idempotency-Key": key})

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_idempotency_key"


@pytest.mark.parametrize(
    ("answers", "field"),
    [
        ({"amount": 0}, "amount"),
        ({"amount": -5}, "amount"),
        ({"amount": 10**12 + 1}, "amount"),
        ({"amount": 100.5}, "amount"),
        ({"amount": "5000"}, "amount"),
        ({"amount": True}, "amount"),
        ({"purpose": "yacht"}, "purpose"),
        ({"purpose": 3}, "purpose"),
        ({"credit_band": "stellar"}, "credit_band"),
        ({"annual_income": -1}, "annual_income"),
        ({"annual_income": 1.5}, "annual_income"),
        ({"employment": "astronaut"}, "employment"),
        ({"state": "ZZ"}, "state"),
        ({"state": "Texas"}, "state"),
        ({"state": "T"}, "state"),
        ({"state": 12}, "state"),
        ({"monthly_debt": -1}, "monthly_debt"),
        ({"preferred_term": 0}, "preferred_term"),
        ({"preferred_term": 601}, "preferred_term"),
        ({"max_monthly_payment": 0}, "max_monthly_payment"),
        ({"current_debt_apr": "-0.1"}, "current_debt_apr"),
        ({"current_debt_apr": "1000.01"}, "current_debt_apr"),
        ({"current_debt_apr": 19.9}, "current_debt_apr"),
        ({"current_debt_apr": "abc"}, "current_debt_apr"),
    ],
)
async def test_an_invalid_value_is_422_naming_the_field(
    stack: Stack, answers: dict[str, Any], field: str
) -> None:
    run_id = await stack.waiting_run()

    response = await stack.post(run_id, {"answers": answers})

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "invalid_request"
    assert ["body", "answers", field] in [e["loc"] for e in body["errors"]]
    assert stack.repository.status_of(run_id) is RunStatus.NEEDS_INPUT


async def test_the_edge_values_are_accepted(stack: Stack) -> None:
    run_id = await stack.waiting_run()
    answers = {
        "amount": 1,
        "annual_income": 0,
        "monthly_debt": 0,
        "preferred_term": 600,
        "current_debt_apr": "1000",
    }

    response = await stack.post(run_id, {"answers": answers})

    assert response.status_code == 202


@pytest.mark.parametrize(
    ("body", "loc", "kind"),
    [
        ({"answers": {"state": "TX", "zip": "78701"}}, ["body", "answers"], "extra_forbidden"),
        ({"answers": {"state": "TX"}, "note": "x"}, ["body"], "extra_forbidden"),
        ({"answers": {}}, ["body", "answers"], "value_error"),
        ({"answers": {"state": None, "amount": None}}, ["body", "answers"], "value_error"),
        ({}, ["body", "answers"], "missing"),
        ({"answers": None}, ["body", "answers"], "model_attributes_type"),
    ],
)
async def test_the_shape_of_the_body_is_enforced(
    stack: Stack, body: dict[str, Any], loc: list[str], kind: str
) -> None:
    run_id = await stack.waiting_run()

    response = await stack.post(run_id, body)

    assert response.status_code == 422
    assert {"loc": loc, "type": kind} in response.json()["errors"]


async def test_null_means_not_given(stack: Stack) -> None:
    run_id = await stack.waiting_run()

    response = await stack.post(run_id, {"answers": {"state": "TX", "purpose": None}})

    assert response.status_code == 202
    stored = stack.repository.partial_intent_of(run_id)
    assert stored is not None and stored.purpose is None and stored.state == "TX"


async def test_accepted_answers_are_logged_without_their_values(
    stack: Stack, log_capture: LogCapture
) -> None:
    run_id = await stack.waiting_run()
    await stack.post(run_id, {"answers": {"amount": 7_314_159, "state": "TX"}})
    await stack.post(run_id, {"answers": {"amount": 7_314_159, "state": "TX"}})

    records = [r for r in log_capture.records if r.get("event") == "run.answers.accepted"]
    assert [(r["outcome"], r["fields"]) for r in records] == [("resumed", 2), ("replay", 2)]
    assert {r["session_hash"] for r in records} == {session_hash(SessionId(SESSION))}
    assert "7314159" not in log_capture.text
