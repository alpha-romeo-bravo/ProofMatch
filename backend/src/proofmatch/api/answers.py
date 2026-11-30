"""Answers: give a waiting run what it asked for, or change a finished run's request."""

from decimal import Decimal
from typing import Annotated, Self
from uuid import UUID

import structlog
from fastapi import APIRouter, Header, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from proofmatch.api.errors import AppError
from proofmatch.api.rate_limits import LimitRuns
from proofmatch.api.runs import (
    MAX_RATE_PCT,
    PROBLEMS,
    Cents,
    CreateRunResponse,
    Months,
    PositiveCents,
    RunServiceDep,
)
from proofmatch.api.session import CurrentSession, session_hash
from proofmatch.application.events import DecimalStr
from proofmatch.application.ports import IdempotencyConflict, RunNotFound
from proofmatch.application.runs import IdempotencyKeyInvalid, IdempotencyKeyMissing, RunBusy
from proofmatch.domain.intent import US_STATES, CreditBand, Employment, Purpose
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.observability.context import bind_run

__all__ = ["AnswersBody", "AnswersRequest", "build_answers_router"]

_log = structlog.get_logger(__name__)


class AnswersBody(BaseModel):
    """What a person answered. Keys are the names the questions use; money is whole cents.

    Every field may be left out or ``null``, meaning not given, but at least one must be given.
    The bounds are those of a request that gives the whole intent at once.
    """

    model_config = ConfigDict(extra="forbid")

    amount: PositiveCents | None = None
    purpose: Purpose | None = None
    credit_band: CreditBand | None = None
    annual_income: Cents | None = None
    employment: Employment | None = None
    state: Annotated[str, Field(min_length=2, max_length=2)] | None = None
    monthly_debt: Cents | None = None
    preferred_term: Months | None = None
    max_monthly_payment: PositiveCents | None = None
    current_debt_apr: DecimalStr | None = None

    @field_validator("state")
    @classmethod
    def _a_known_state(cls, value: str | None) -> str | None:
        if value is None:
            return None
        code = value.strip().upper()
        if code not in US_STATES:
            raise ValueError("state must be a two-letter US state or DC code")
        return code

    @field_validator("current_debt_apr")
    @classmethod
    def _a_plausible_rate(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and not 0 <= value <= MAX_RATE_PCT:
            raise ValueError("current_debt_apr out of range")
        return value

    @model_validator(mode="after")
    def _something_is_given(self) -> Self:
        if self.given() == 0:
            raise ValueError("give at least one answer")
        return self

    def to_draft(self) -> IntentDraft:
        """The answers as an intent draft holding only the fields that were given."""
        return IntentDraft(
            amount_cents=self.amount,
            purpose=self.purpose,
            credit_band=self.credit_band,
            annual_income_cents=self.annual_income,
            employment=self.employment,
            state=self.state,
            monthly_debt_cents=self.monthly_debt,
            preferred_term_months=self.preferred_term,
            max_monthly_payment_cents=self.max_monthly_payment,
            current_debt_apr=self.current_debt_apr,
        )

    def given(self) -> int:
        """How many fields carry an answer."""
        return sum(getattr(self, name) is not None for name in type(self).model_fields)


class AnswersRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: AnswersBody


def build_answers_router() -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["runs"])

    @router.post(
        "/runs/{run_id}/answers",
        status_code=202,
        response_model=CreateRunResponse,
        dependencies=[LimitRuns],
        responses={
            200: {"model": CreateRunResponse, "description": "Replay of an earlier request"},
            400: PROBLEMS[400],
            404: PROBLEMS[404],
            409: PROBLEMS[409],
            413: PROBLEMS[413],
            422: PROBLEMS[422],
            429: PROBLEMS[429],
        },
    )
    async def answer_run(
        run_id: UUID,
        body: AnswersRequest,
        response: Response,
        session_id: CurrentSession,
        service: RunServiceDep,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> CreateRunResponse:
        """Answer a run waiting for input (same run id back), or change the request of a run
        that finished (a new child run id back). No model is called."""
        try:
            result = await service.answer(
                session_id, run_id, idempotency_key, body.answers.to_draft()
            )
        except IdempotencyKeyMissing:
            raise AppError(
                "idempotency_key_required", 400, "An Idempotency-Key header is required"
            ) from None
        except IdempotencyKeyInvalid:
            raise AppError(
                "invalid_idempotency_key", 400, "The Idempotency-Key header is not valid"
            ) from None
        except RunNotFound:
            raise AppError("run_not_found", 404, "Run not found") from None
        except RunBusy:
            raise AppError("run_busy", 409, "The run cannot take answers now") from None
        except IdempotencyConflict:
            raise AppError(
                "idempotency_key_reused",
                422,
                "This Idempotency-Key was already used for a different request",
            ) from None

        bind_run(result.run_id)
        _log.info(
            "run.answers.accepted",
            outcome=result.outcome,
            fields=body.answers.given(),
            session_hash=session_hash(session_id),
        )
        if not result.created:
            response.status_code = 200
        return CreateRunResponse(run_id=result.run_id)

    return router
