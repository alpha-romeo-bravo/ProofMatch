"""Rate limits on the routes that start work: runs, answers and questions."""

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from proofmatch.api.app import create_app
from proofmatch.api.session import COOKIE_NAME, SessionId, sign_session
from proofmatch.application.ports import Decision, NewEvent, RunRecords
from proofmatch.application.questions import QuestionAnswerResult
from proofmatch.config.settings import Settings
from proofmatch.domain.followup import FollowUpStatus
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.run_state import RunStatus
from tests.conftest import VALID_SECRET, LogCapture
from tests.fakes import InMemoryRunRepository, ManualClock, RecordingBus, RecordingExecutor

pytestmark = pytest.mark.anyio

SettingsFactory = Callable[..., Settings]
MESSAGE = {"message": "I want $8,000 to pay off two cards."}
RUN = uuid.uuid4()
BIG = 1_000


class FakeQuestions:
    def __init__(self) -> None:
        self.asked = 0

    async def ask(
        self, session_id: uuid.UUID, run_id: uuid.UUID, key: str | None, question: str
    ) -> QuestionAnswerResult:
        self.asked += 1
        return QuestionAnswerResult(
            question_id=uuid.uuid4(),
            question=question,
            status=FollowUpStatus.NOT_FOUND,
            offers=[],
            removed=0,
            redaction=[],
        )


@dataclass
class Stub:
    """A limiter that answers as told and remembers what it was asked."""

    decision: Decision = field(default_factory=lambda: Decision(True, 0))
    hits: list[tuple[str, str]] = field(default_factory=list)

    async def hit(self, scope: str, subject: str) -> Decision:
        self.hits.append((scope, subject))
        return self.decision


class Stack:
    def __init__(self, app: FastAPI) -> None:
        self.app = app
        self.repository = InMemoryRunRepository(ManualClock())
        self.executor = RecordingExecutor()
        self.questions = FakeQuestions()
        app.state.run_repository = self.repository
        app.state.run_executor = self.executor
        app.state.event_bus = RecordingBus()
        app.state.question_service = self.questions
        self.counter = 0

    def client(
        self, session: uuid.UUID | None = None, address: str = "127.0.0.1"
    ) -> httpx.AsyncClient:
        cookies = {}
        if session is not None:
            cookies[COOKIE_NAME] = sign_session(VALID_SECRET, SessionId(session))
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app, client=(address, 4000)),
            base_url="http://test",
            cookies=cookies,
        )

    def headers(self) -> dict[str, str]:
        self.counter += 1
        return {"Idempotency-Key": f"key-{self.counter:08d}"}

    async def start(self, client: httpx.AsyncClient) -> httpx.Response:
        return await client.post("/v1/runs", json=MESSAGE, headers=self.headers())

    async def ask(self, client: httpx.AsyncClient) -> httpx.Response:
        return await client.post(
            f"/v1/runs/{RUN}/questions", json={"question": "Is it fixed?"}, headers=self.headers()
        )

    async def waiting_run(self, session: uuid.UUID) -> uuid.UUID:
        created = await self.repository.create_run(session, "make-0001", "h" * 64)
        run_id = created.run.run_id
        await self.repository.apply(
            run_id,
            RunStatus.RECEIVED,
            RunStatus.PARSING,
            [NewEvent("run.status", {"status": "PARSING"})],
        )
        await self.repository.apply(
            run_id,
            RunStatus.PARSING,
            RunStatus.NEEDS_INPUT,
            [NewEvent("run.status", {"status": "NEEDS_INPUT"})],
            records=RunRecords(partial_intent=IntentDraft(amount_cents=800_000)),
        )
        return run_id


@pytest.fixture
def make_stack(make_settings: SettingsFactory) -> Callable[..., Stack]:
    def build(**overrides: Any) -> Stack:
        values = {
            "run_rate_per_session": BIG,
            "run_rate_per_ip": BIG,
            "question_rate_per_session": BIG,
            "question_rate_per_ip": BIG,
        }
        values.update(overrides)
        return Stack(create_app(make_settings(**values), []))

    return build


async def test_runs_over_the_session_limit_are_refused_with_a_wait(
    make_stack: Callable[..., Stack],
) -> None:
    stack = make_stack(run_rate_per_session=2)
    async with stack.client(uuid.uuid4()) as client:
        statuses = [(await stack.start(client)).status_code for _ in range(2)]
        refused = await stack.start(client)

    assert statuses == [202, 202]
    assert refused.status_code == 429
    assert refused.headers["content-type"].startswith("application/problem+json")
    assert 1 <= int(refused.headers["retry-after"]) <= 60
    body = refused.json()
    assert body["code"] == "rate_limited"
    assert body["status"] == 429
    assert body["retryable"] is True
    assert set(body) == {"type", "title", "status", "code", "request_id", "retryable"}


async def test_a_refused_run_is_never_created(make_stack: Callable[..., Stack]) -> None:
    stack = make_stack(run_rate_per_session=1)
    async with stack.client(uuid.uuid4()) as client:
        await stack.start(client)
        await stack.start(client)

    assert len(stack.executor.submitted) == 1


async def test_sessions_are_counted_apart(make_stack: Callable[..., Stack]) -> None:
    stack = make_stack(run_rate_per_session=1)
    async with stack.client(uuid.uuid4()) as first, stack.client(uuid.uuid4()) as second:
        await stack.start(first)
        refused = await stack.start(first)
        other = await stack.start(second)

    assert refused.status_code == 429
    assert other.status_code == 202


async def test_one_address_is_limited_across_sessions(make_stack: Callable[..., Stack]) -> None:
    stack = make_stack(run_rate_per_ip=2)
    results = []
    for _ in range(3):
        async with stack.client(uuid.uuid4(), "203.0.113.7") as client:
            results.append((await stack.start(client)).status_code)
    async with stack.client(uuid.uuid4(), "203.0.113.8") as elsewhere:
        other = await stack.start(elsewhere)

    assert results == [202, 202, 429]
    assert other.status_code == 202


async def test_a_forwarded_address_is_not_believed(make_stack: Callable[..., Stack]) -> None:
    stack = make_stack(run_rate_per_ip=1)
    async with stack.client(uuid.uuid4(), "203.0.113.7") as client:
        first = await client.post(
            "/v1/runs", json=MESSAGE, headers={**stack.headers(), "X-Forwarded-For": "198.51.100.1"}
        )
        second = await client.post(
            "/v1/runs", json=MESSAGE, headers={**stack.headers(), "X-Forwarded-For": "198.51.100.2"}
        )

    assert (first.status_code, second.status_code) == (202, 429)


async def test_the_session_is_checked_before_the_address(
    make_stack: Callable[..., Stack],
) -> None:
    stack = make_stack()
    stub = Stub()
    stack.app.state.rate_limiter = stub
    session = uuid.uuid4()
    async with stack.client(session, "203.0.113.7") as client:
        await stack.start(client)

    assert [scope for scope, _ in stub.hits] == ["run.session", "run.ip"]
    assert stub.hits[0][1] == f"session:{session}"
    assert stub.hits[1][1] == "ip:203.0.113.7"


async def test_the_wait_comes_from_the_limiter(make_stack: Callable[..., Stack]) -> None:
    stack = make_stack()
    stack.app.state.rate_limiter = Stub(Decision(False, 17))
    async with stack.client(uuid.uuid4()) as client:
        refused = await stack.start(client)

    assert refused.status_code == 429
    assert refused.headers["retry-after"] == "17"


async def test_nothing_personal_is_logged_when_a_request_is_refused(
    make_stack: Callable[..., Stack], log_capture: LogCapture
) -> None:
    stack = make_stack(run_rate_per_session=1)
    session = uuid.uuid4()
    async with stack.client(session, "203.0.113.7") as client:
        await stack.start(client)
        await stack.start(client)

    refused = [r for r in log_capture.records if r["event"] == "rate_limit.refused"]
    assert len(refused) == 1
    assert refused[0]["scope"] == "run.session"
    assert str(session) not in log_capture.text
    assert "203.0.113.7" not in log_capture.text


async def test_answers_count_with_runs(make_stack: Callable[..., Stack]) -> None:
    stack = make_stack(run_rate_per_session=2)
    session = uuid.uuid4()
    run_id = await stack.waiting_run(session)
    async with stack.client(session) as client:
        await stack.start(client)
        answered = await client.post(
            f"/v1/runs/{run_id}/answers",
            json={"answers": {"state": "TX"}},
            headers=stack.headers(),
        )
        refused = await client.post(
            f"/v1/runs/{run_id}/answers",
            json={"answers": {"state": "OH"}},
            headers=stack.headers(),
        )

    assert answered.status_code == 202
    assert refused.status_code == 429
    assert refused.json()["code"] == "rate_limited"


async def test_questions_are_limited_by_session_and_by_address(
    make_stack: Callable[..., Stack],
) -> None:
    stack = make_stack(question_rate_per_session=2, question_rate_per_ip=3)
    async with stack.client(uuid.uuid4(), "203.0.113.7") as first:
        results = [(await stack.ask(first)).status_code for _ in range(3)]
    async with stack.client(uuid.uuid4(), "203.0.113.7") as second:
        again = [(await stack.ask(second)).status_code for _ in range(2)]

    assert results == [200, 200, 429]
    assert again == [200, 429]
    assert stack.questions.asked == 3


async def test_questions_and_runs_have_their_own_counts(
    make_stack: Callable[..., Stack],
) -> None:
    stack = make_stack(run_rate_per_session=1, question_rate_per_session=1)
    async with stack.client(uuid.uuid4()) as client:
        await stack.start(client)
        asked = await stack.ask(client)
        refused = await stack.ask(client)

    assert asked.status_code == 200
    assert refused.status_code == 429


async def test_reading_and_cancelling_are_not_counted(make_stack: Callable[..., Stack]) -> None:
    stack = make_stack()
    stub = Stub()
    stack.app.state.rate_limiter = stub
    async with stack.client(uuid.uuid4()) as client:
        await client.get(f"/v1/runs/{RUN}")
        await client.post(f"/v1/runs/{RUN}/cancel")
        await client.get(f"/v1/runs/{RUN}/questions")

    assert stub.hits == []


async def test_the_live_model_halves_the_defaults(make_settings: SettingsFactory) -> None:
    stack = Stack(create_app(make_settings(llm_provider="gemini", gemini_api_key="k" * 8), []))
    async with stack.client(uuid.uuid4()) as client:
        statuses = [(await stack.start(client)).status_code for _ in range(6)]

    assert statuses == [202] * 5 + [429]


async def test_the_default_limits_allow_a_normal_amount(make_settings: SettingsFactory) -> None:
    stack = Stack(create_app(make_settings(), []))
    async with stack.client(uuid.uuid4()) as client:
        statuses = [(await stack.start(client)).status_code for _ in range(11)]

    assert statuses == [202] * 10 + [429]


def test_the_refusal_is_in_the_api_description(make_settings: SettingsFactory) -> None:
    document = create_app(make_settings(), []).openapi()

    for path in ("/v1/runs", "/v1/runs/{run_id}/answers", "/v1/runs/{run_id}/questions"):
        assert "429" in document["paths"][path]["post"]["responses"], path
