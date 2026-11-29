"""The questions endpoints: what they accept, what they refuse and how they say so."""

import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpx
import pytest

from proofmatch.api.app import create_app
from proofmatch.api.session import COOKIE_NAME, SessionId, session_hash, sign_session
from proofmatch.application.events import VerifiedClaimOut
from proofmatch.application.ports import (
    IdempotencyConflict,
    QuestionBusy,
    QuestionLimitReached,
    RunNotAnswerable,
    RunNotFound,
)
from proofmatch.application.questions import (
    FollowUpOfferClaims,
    InvalidQuestion,
    QuestionAnswerResult,
)
from proofmatch.application.runs import IdempotencyKeyInvalid, IdempotencyKeyMissing
from proofmatch.config.settings import Settings
from proofmatch.domain.followup import (
    DECLINE_NOT_FOUND,
    DECLINE_UNVERIFIED,
    FollowUpStatus,
)
from proofmatch.domain.redaction import RedactionType
from tests.conftest import VALID_SECRET, LogCapture

pytestmark = pytest.mark.anyio

SESSION = uuid.uuid4()
RUN = uuid.uuid4()
FIRST_ASK = "ask-0001"
HEADERS = {"Idempotency-Key": FIRST_ASK}
URL = f"/v1/runs/{RUN}/questions"
CLAIM_ID = uuid.uuid4()
QUOTE_ID = uuid.uuid4()


def result(
    status: FollowUpStatus = FollowUpStatus.ANSWERED,
    *,
    offers: list[FollowUpOfferClaims] | None = None,
    removed: int = 0,
    redaction: list[RedactionType] | None = None,
    question: str = "Is there a penalty?",
) -> QuestionAnswerResult:
    return QuestionAnswerResult(
        question_id=uuid.UUID(int=5),
        question=question,
        status=status,
        offers=[
            FollowUpOfferClaims(
                quote_id=QUOTE_ID,
                claims=[VerifiedClaimOut(claim_id=str(CLAIM_ID), kind="fact", text="A sentence.")],
            )
        ]
        if offers is None
        else offers,
        removed=removed,
        redaction=redaction or [],
    )


class FakeService:
    def __init__(self) -> None:
        self.outcome: QuestionAnswerResult | Exception = result()
        self.listed: list[QuestionAnswerResult] | Exception = []
        self.asked: list[tuple[uuid.UUID, uuid.UUID, str | None, str]] = []
        self.lists: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def ask(
        self, session_id: uuid.UUID, run_id: uuid.UUID, key: str | None, question: str
    ) -> QuestionAnswerResult:
        self.asked.append((session_id, run_id, key, question))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    async def list(
        self, session_id: uuid.UUID, run_id: uuid.UUID
    ) -> Sequence[QuestionAnswerResult]:
        self.lists.append((session_id, run_id))
        if isinstance(self.listed, Exception):
            raise self.listed
        return self.listed


class Stack:
    def __init__(self, client: httpx.AsyncClient, service: FakeService) -> None:
        self.client = client
        self.service = service

    async def post(
        self, body: Any, headers: dict[str, str] | None = HEADERS, url: str = URL
    ) -> httpx.Response:
        return await self.client.post(url, json=body, headers=headers or {})


@pytest.fixture
async def stack(make_settings: Callable[..., Settings]) -> AsyncIterator[Stack]:
    app = create_app(make_settings(), [])
    service = FakeService()
    app.state.question_service = service
    cookie = sign_session(VALID_SECRET, SessionId(SESSION))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        cookies={COOKIE_NAME: cookie},
    ) as client:
        yield Stack(client, service)


async def test_an_answered_question_is_a_200_with_its_claims(stack: Stack) -> None:
    response = await stack.post({"question": "Is there a penalty?"})

    assert response.status_code == 200
    assert response.json() == {
        "question_id": str(uuid.UUID(int=5)),
        "question": "Is there a penalty?",
        "status": "answered",
        "message": None,
        "offers": [
            {
                "quote_id": str(QUOTE_ID),
                "claims": [
                    {
                        "claim_id": str(CLAIM_ID),
                        "kind": "fact",
                        "text": "A sentence.",
                        "field_ref": None,
                        "chunk_id": None,
                    }
                ],
            }
        ],
        "removed": 0,
        "redaction": [],
    }
    assert stack.service.asked == [(SESSION, RUN, FIRST_ASK, "Is there a penalty?")]


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (FollowUpStatus.NOT_FOUND, DECLINE_NOT_FOUND),
        (FollowUpStatus.UNVERIFIED, DECLINE_UNVERIFIED),
        (FollowUpStatus.ANSWERED, None),
    ],
)
async def test_the_message_is_the_fixed_decline_for_the_status(
    stack: Stack, status: FollowUpStatus, message: str | None
) -> None:
    stack.service.outcome = result(status, offers=[])

    body = (await stack.post({"question": "Anything?"})).json()

    assert body["status"] == status.value
    assert body["message"] == message


async def test_removed_and_redaction_types_are_reported(stack: Stack) -> None:
    stack.service.outcome = result(removed=2, redaction=[RedactionType.EMAIL, RedactionType.PHONE])

    body = (await stack.post({"question": "Anything?"})).json()

    assert body["removed"] == 2
    assert body["redaction"] == ["email", "phone"]


@pytest.mark.parametrize(
    ("fault", "status", "code"),
    [
        (RunNotFound(), 404, "run_not_found"),
        (RunNotAnswerable(), 409, "run_not_answerable"),
        (QuestionBusy(), 409, "question_busy"),
        (QuestionLimitReached(), 409, "question_limit"),
        (InvalidQuestion(), 422, "question_invalid"),
        (IdempotencyConflict(), 422, "idempotency_key_reused"),
        (IdempotencyKeyMissing(), 400, "idempotency_key_required"),
        (IdempotencyKeyInvalid(), 400, "invalid_idempotency_key"),
    ],
)
async def test_every_refusal_has_its_status_and_code(
    stack: Stack, fault: Exception, status: int, code: str
) -> None:
    stack.service.outcome = fault

    response = await stack.post({"question": "Anything?"})

    assert response.status_code == status
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == code


async def test_a_missing_header_reaches_the_service_as_no_key(stack: Stack) -> None:
    await stack.post({"question": "Anything?"}, headers=None)

    assert stack.service.asked[0][2] is None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": 5},
        {"question": None},
        {"question": "ok", "extra": 1},
        ["question"],
    ],
)
async def test_a_malformed_body_is_422(stack: Stack, body: Any) -> None:
    response = await stack.post(body)

    assert response.status_code == 422
    assert stack.service.asked == []


async def test_a_run_id_that_is_not_a_uuid_is_422(stack: Stack) -> None:
    response = await stack.post({"question": "x?"}, url="/v1/runs/nope/questions")

    assert response.status_code == 422


async def test_the_list_is_returned_oldest_first_as_given(stack: Stack) -> None:
    stack.service.listed = [
        result(question="one?", offers=[]),
        result(FollowUpStatus.NOT_FOUND, question="two?", offers=[]),
    ]

    response = await stack.client.get(URL)

    assert response.status_code == 200
    body = response.json()
    assert [q["question"] for q in body["questions"]] == ["one?", "two?"]
    assert body["questions"][1]["message"] == DECLINE_NOT_FOUND
    assert stack.service.lists == [(SESSION, RUN)]


async def test_an_empty_list_is_a_200(stack: Stack) -> None:
    response = await stack.client.get(URL)

    assert response.json() == {"questions": []}


async def test_listing_another_sessions_run_is_a_404(stack: Stack) -> None:
    stack.service.listed = RunNotFound()

    response = await stack.client.get(URL)

    assert response.status_code == 404
    assert response.json()["code"] == "run_not_found"


async def test_other_methods_are_not_allowed(stack: Stack) -> None:
    assert (await stack.client.put(URL, json={"question": "x?"})).status_code == 405
    assert (await stack.client.delete(URL)).status_code == 405


async def test_asking_is_logged_without_the_question(stack: Stack, log_capture: LogCapture) -> None:
    stack.service.outcome = result(redaction=[RedactionType.PHONE], question="[PHONE] secret?")

    await stack.post({"question": "415-555-0134 secret?"})

    assert "secret" not in log_capture.text
    assert "415-555-0134" not in log_capture.text
    asked = [r for r in log_capture.records if r["event"] == "followup.asked"]
    assert len(asked) == 1
    assert asked[0]["session_hash"] == session_hash(SessionId(SESSION))
    assert asked[0]["status"] == "answered"
    assert asked[0]["redaction"] == ["phone"]
    assert str(SESSION) not in log_capture.text
