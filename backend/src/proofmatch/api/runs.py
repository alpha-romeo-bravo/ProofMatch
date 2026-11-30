"""Run endpoints: create a run and read its snapshot."""

from typing import Annotated, Self
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Header, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from proofmatch.api.errors import AppError, ProblemDetails
from proofmatch.api.rate_limits import RATE_LIMITED, LimitRuns
from proofmatch.api.session import CurrentSession, session_hash
from proofmatch.application.events import DecimalStr, RunEvent
from proofmatch.application.ports import (
    EventBus,
    IdempotencyConflict,
    RunExecutor,
    RunNotFound,
    RunRepository,
)
from proofmatch.application.runs import (
    IdempotencyKeyInvalid,
    IdempotencyKeyMissing,
    InvalidMessage,
    InvalidRunRequest,
    RunAlreadyFinished,
    RunService,
)
from proofmatch.config.settings import Settings
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.run_state import RunStatus
from proofmatch.observability.context import bind_run

__all__ = [
    "MAX_CENTS",
    "MAX_RATE_PCT",
    "MAX_TERM_MONTHS",
    "PROBLEMS",
    "CancelRunResponse",
    "Cents",
    "CreateRunRequest",
    "CreateRunResponse",
    "IntentRequest",
    "Months",
    "PositiveCents",
    "RunServiceDep",
    "RunSnapshotResponse",
    "build_runs_router",
]

_log = structlog.get_logger(__name__)


# Generous ceilings that keep every value inside the database column types.
MAX_CENTS = 10**12
MAX_TERM_MONTHS = 600
MAX_RATE_PCT = 1000

Cents = Annotated[int, Field(strict=True, ge=0, le=MAX_CENTS)]
PositiveCents = Annotated[int, Field(strict=True, ge=1, le=MAX_CENTS)]
Months = Annotated[int, Field(strict=True, ge=1, le=MAX_TERM_MONTHS)]


class IntentRequest(BaseModel):
    """A loan request with every required field given. Amounts are whole cents."""

    model_config = ConfigDict(extra="forbid")

    amount_cents: PositiveCents
    purpose: Purpose
    credit_band: CreditBand
    annual_income_cents: Cents
    employment: Employment
    state: str = Field(min_length=2, max_length=2)
    monthly_debt_cents: Cents | None = None
    preferred_term_months: Months | None = None
    max_monthly_payment_cents: PositiveCents | None = None
    current_debt_apr: DecimalStr | None = None

    def to_intent(self) -> Intent:
        """The domain intent; raises ``ValueError`` for a value the domain rejects."""
        if self.current_debt_apr is not None and not 0 <= self.current_debt_apr <= MAX_RATE_PCT:
            raise ValueError("current_debt_apr out of range")
        return Intent(
            amount_cents=self.amount_cents,
            purpose=self.purpose,
            credit_band=self.credit_band,
            annual_income_cents=self.annual_income_cents,
            employment=self.employment,
            state=self.state,
            monthly_debt_cents=self.monthly_debt_cents,
            preferred_term_months=self.preferred_term_months,
            max_monthly_payment_cents=self.max_monthly_payment_cents,
            current_debt_apr=self.current_debt_apr,
        )


class CreateRunRequest(BaseModel):
    """Exactly one of ``message`` (free text) and ``intent`` (already structured)."""

    model_config = ConfigDict(extra="forbid")

    message: str | None = None
    intent: IntentRequest | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if (self.message is None) == (self.intent is None):
            raise ValueError("send exactly one of message and intent")
        return self


class CreateRunResponse(BaseModel):
    run_id: UUID


class CancelRunResponse(BaseModel):
    run_id: UUID


class RunSnapshotResponse(BaseModel):
    run_id: UUID
    status: RunStatus
    events: list[RunEvent]
    degraded_reasons: list[str]
    #: Set for a run started by editing an earlier one.
    parent_run_id: UUID | None = None


def get_run_repository(request: Request) -> RunRepository:
    repository: RunRepository = request.app.state.run_repository
    return repository


def get_run_executor(request: Request) -> RunExecutor:
    executor: RunExecutor = request.app.state.run_executor
    return executor


def get_event_bus(request: Request) -> EventBus:
    bus: EventBus = request.app.state.event_bus
    return bus


def get_run_service(
    request: Request,
    repository: Annotated[RunRepository, Depends(get_run_repository)],
    executor: Annotated[RunExecutor, Depends(get_run_executor)],
    bus: Annotated[EventBus, Depends(get_event_bus)],
) -> RunService:
    settings: Settings = request.app.state.settings
    return RunService(repository, settings.session_secret.get_secret_value(), executor, bus)


RunServiceDep = Annotated[RunService, Depends(get_run_service)]

PROBLEMS: dict[int | str, dict[str, object]] = {
    400: {"model": ProblemDetails, "description": "Missing or malformed Idempotency-Key"},
    404: {"model": ProblemDetails, "description": "Run not found"},
    409: {"model": ProblemDetails, "description": "Run already finished or busy"},
    413: {"model": ProblemDetails, "description": "Request body too large"},
    422: {"model": ProblemDetails, "description": "Invalid message or reused Idempotency-Key"},
    429: RATE_LIMITED[429],
}


def build_runs_router() -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["runs"])

    @router.post(
        "/runs",
        status_code=202,
        response_model=CreateRunResponse,
        dependencies=[LimitRuns],
        responses={
            200: {"model": CreateRunResponse, "description": "Replay of an earlier request"},
            400: PROBLEMS[400],
            413: PROBLEMS[413],
            422: PROBLEMS[422],
            429: PROBLEMS[429],
        },
    )
    async def create_run(
        body: CreateRunRequest,
        response: Response,
        session_id: CurrentSession,
        service: RunServiceDep,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> CreateRunResponse:
        try:
            intent = None if body.intent is None else body.intent.to_intent()
        except ValueError:
            raise AppError("invalid_request", 422, "The request could not be processed") from None
        try:
            result = await service.create(session_id, idempotency_key, body.message, intent=intent)
        except InvalidRunRequest:
            raise AppError("invalid_request", 422, "The request could not be processed") from None
        except IdempotencyKeyMissing:
            raise AppError(
                "idempotency_key_required", 400, "An Idempotency-Key header is required"
            ) from None
        except IdempotencyKeyInvalid:
            raise AppError(
                "invalid_idempotency_key", 400, "The Idempotency-Key header is not valid"
            ) from None
        except InvalidMessage:
            raise AppError(
                "invalid_message", 422, "The message must be 1 to 2,000 characters of text"
            ) from None
        except IdempotencyConflict:
            raise AppError(
                "idempotency_key_reused",
                422,
                "This Idempotency-Key was already used for a different request",
            ) from None

        bind_run(result.run.run_id)
        _log.info(
            "run.create.accepted",
            created=result.created,
            session_hash=session_hash(session_id),
        )
        if not result.created:
            response.status_code = 200
        return CreateRunResponse(run_id=result.run.run_id)

    @router.get(
        "/runs/{run_id}",
        response_model=RunSnapshotResponse,
        responses={404: PROBLEMS[404]},
    )
    async def get_run(
        run_id: UUID, session_id: CurrentSession, service: RunServiceDep
    ) -> RunSnapshotResponse:
        try:
            detail = await service.get(session_id, run_id)
        except RunNotFound:
            raise AppError("run_not_found", 404, "Run not found") from None
        return RunSnapshotResponse(
            run_id=detail.run.run_id,
            status=detail.run.status,
            events=detail.events,
            degraded_reasons=list(detail.run.degraded_reasons),
            parent_run_id=detail.run.parent_run_id,
        )

    @router.post(
        "/runs/{run_id}/cancel",
        status_code=202,
        response_model=CancelRunResponse,
        responses={404: PROBLEMS[404], 409: PROBLEMS[409]},
    )
    async def cancel_run(
        run_id: UUID, session_id: CurrentSession, service: RunServiceDep
    ) -> CancelRunResponse:
        try:
            await service.cancel(session_id, run_id)
        except RunNotFound:
            raise AppError("run_not_found", 404, "Run not found") from None
        except RunAlreadyFinished:
            raise AppError("run_already_finished", 409, "The run has already finished") from None
        bind_run(run_id)
        _log.info("run.cancel.accepted", session_hash=session_hash(session_id))
        return CancelRunResponse(run_id=run_id)

    return router
