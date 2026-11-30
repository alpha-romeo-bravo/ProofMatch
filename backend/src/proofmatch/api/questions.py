"""Questions about a finished run: ask one, and read what was asked.

A question is answered with the claims that passed verification, or with one of two fixed
sentences. The text of the question is the person's own, with personal details masked.
"""

from typing import Annotated, Literal
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, ConfigDict

from proofmatch.api.errors import AppError, ProblemDetails
from proofmatch.api.rate_limits import LimitQuestions
from proofmatch.api.runs import PROBLEMS
from proofmatch.api.session import CurrentSession, session_hash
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
    QuestionService,
)
from proofmatch.application.runs import IdempotencyKeyInvalid, IdempotencyKeyMissing
from proofmatch.domain.followup import DECLINE_NOT_FOUND, DECLINE_UNVERIFIED, FollowUpStatus
from proofmatch.domain.redaction import RedactionType
from proofmatch.observability.context import bind_run

__all__ = [
    "QuestionAnswer",
    "QuestionList",
    "QuestionRequest",
    "build_questions_router",
    "get_question_service",
]

_log = structlog.get_logger(__name__)

_DECLINES = {
    FollowUpStatus.NOT_FOUND: DECLINE_NOT_FOUND,
    FollowUpStatus.UNVERIFIED: DECLINE_UNVERIFIED,
}


class QuestionRequest(BaseModel):
    """The question, 1 to 500 characters. The service checks its length, so that a refusal has
    a code of its own."""

    model_config = ConfigDict(extra="forbid")

    question: str


class QuestionAnswer(BaseModel):
    """How a question ended.

    ``question`` is what the person wrote with personal details masked; ``message`` is a fixed
    sentence for a question that was not answered; ``offers`` hold only claims that passed
    verification, grouped by offer in rank order; ``removed`` counts the claims that did not.
    """

    question_id: UUID
    question: str
    status: Literal["answered", "not_found", "unverified"]
    message: str | None
    offers: list[FollowUpOfferClaims]
    removed: int
    redaction: list[RedactionType]


class QuestionList(BaseModel):
    questions: list[QuestionAnswer]


def _answer(result: QuestionAnswerResult) -> QuestionAnswer:
    return QuestionAnswer(
        question_id=result.question_id,
        question=result.question,
        status=result.status.value,
        message=_DECLINES.get(result.status),
        offers=result.offers,
        removed=result.removed,
        redaction=result.redaction,
    )


def get_question_service(request: Request) -> QuestionService:
    service: QuestionService = request.app.state.question_service
    return service


QuestionServiceDep = Annotated[QuestionService, Depends(get_question_service)]


def build_questions_router() -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["runs"])

    @router.post(
        "/runs/{run_id}/questions",
        response_model=QuestionAnswer,
        dependencies=[LimitQuestions],
        responses={
            400: PROBLEMS[400],
            404: PROBLEMS[404],
            409: {
                "model": ProblemDetails,
                "description": (
                    "The run has no offers to ask about, a question is still being "
                    "answered, or the run has had all the questions it may have"
                ),
            },
            413: PROBLEMS[413],
            422: PROBLEMS[422],
            429: PROBLEMS[429],
        },
    )
    async def ask_question(
        run_id: UUID,
        body: QuestionRequest,
        session_id: CurrentSession,
        service: QuestionServiceDep,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> QuestionAnswer:
        """Ask a question about a run that finished with offers. It is answered with verified
        claims or a fixed sentence; the same key and question again returns the same answer."""
        try:
            result = await service.ask(session_id, run_id, idempotency_key, body.question)
        except IdempotencyKeyMissing:
            raise AppError(
                "idempotency_key_required", 400, "An Idempotency-Key header is required"
            ) from None
        except IdempotencyKeyInvalid:
            raise AppError(
                "invalid_idempotency_key", 400, "The Idempotency-Key header is not valid"
            ) from None
        except InvalidQuestion:
            raise AppError(
                "question_invalid", 422, "The question must be 1 to 500 characters of text"
            ) from None
        except RunNotFound:
            raise AppError("run_not_found", 404, "Run not found") from None
        except RunNotAnswerable:
            raise AppError(
                "run_not_answerable", 409, "The run has no offers to ask about"
            ) from None
        except QuestionBusy:
            raise AppError("question_busy", 409, "A question is still being answered") from None
        except QuestionLimitReached:
            raise AppError(
                "question_limit", 409, "This run has had all the questions it may have"
            ) from None
        except IdempotencyConflict:
            raise AppError(
                "idempotency_key_reused",
                422,
                "This Idempotency-Key was already used for a different request",
            ) from None

        bind_run(run_id)
        _log.info(
            "followup.asked",
            status=result.status.value,
            redaction=[kind.value for kind in result.redaction],
            session_hash=session_hash(session_id),
        )
        return _answer(result)

    @router.get(
        "/runs/{run_id}/questions",
        response_model=QuestionList,
        responses={404: PROBLEMS[404]},
    )
    async def list_questions(
        run_id: UUID, session_id: CurrentSession, service: QuestionServiceDep
    ) -> QuestionList:
        """The questions of the run that were answered, oldest first."""
        try:
            results = await service.list(session_id, run_id)
        except RunNotFound:
            raise AppError("run_not_found", 404, "Run not found") from None
        return QuestionList(questions=[_answer(result) for result in results])

    return router
