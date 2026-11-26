"""Run endpoints: create a run and read its snapshot."""

from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Header, Request, Response
from pydantic import BaseModel

from proofmatch.api.errors import AppError, ProblemDetails
from proofmatch.api.session import CurrentSession, session_hash
from proofmatch.application.events import RunEvent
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
    RunAlreadyFinished,
    RunService,
)
from proofmatch.config.settings import Settings
from proofmatch.domain.run_state import RunStatus
from proofmatch.observability.context import bind_run

__all__ = [
    "CancelRunResponse",
    "CreateRunRequest",
    "CreateRunResponse",
    "RunSnapshotResponse",
    "build_runs_router",
]

_log = structlog.get_logger(__name__)


class CreateRunRequest(BaseModel):
    message: str


class CreateRunResponse(BaseModel):
    run_id: UUID


class CancelRunResponse(BaseModel):
    run_id: UUID


class RunSnapshotResponse(BaseModel):
    run_id: UUID
    status: RunStatus
    events: list[RunEvent]
    degraded_reasons: list[str]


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


_Service = Annotated[RunService, Depends(get_run_service)]

_PROBLEMS: dict[int | str, dict[str, object]] = {
    400: {"model": ProblemDetails, "description": "Missing or malformed Idempotency-Key"},
    404: {"model": ProblemDetails, "description": "Run not found"},
    409: {"model": ProblemDetails, "description": "Run already finished"},
    413: {"model": ProblemDetails, "description": "Request body too large"},
    422: {"model": ProblemDetails, "description": "Invalid message or reused Idempotency-Key"},
}


def build_runs_router() -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["runs"])

    @router.post(
        "/runs",
        status_code=202,
        response_model=CreateRunResponse,
        responses={
            200: {"model": CreateRunResponse, "description": "Replay of an earlier request"},
            400: _PROBLEMS[400],
            413: _PROBLEMS[413],
            422: _PROBLEMS[422],
        },
    )
    async def create_run(
        body: CreateRunRequest,
        response: Response,
        session_id: CurrentSession,
        service: _Service,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> CreateRunResponse:
        try:
            result = await service.create(session_id, idempotency_key, body.message)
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
        responses={404: _PROBLEMS[404]},
    )
    async def get_run(
        run_id: UUID, session_id: CurrentSession, service: _Service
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
        )

    @router.post(
        "/runs/{run_id}/cancel",
        status_code=202,
        response_model=CancelRunResponse,
        responses={404: _PROBLEMS[404], 409: _PROBLEMS[409]},
    )
    async def cancel_run(
        run_id: UUID, session_id: CurrentSession, service: _Service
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
