"""Liveness and readiness endpoints."""

from collections.abc import Sequence
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from proofmatch.application.readiness import CheckStatus, NamedProbe, check_readiness

_NO_STORE = {"Cache-Control": "no-store"}


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, CheckStatus]


def build_health_router(probes: Sequence[NamedProbe]) -> APIRouter:
    router = APIRouter(tags=["health"])
    registered = tuple(probes)

    @router.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        return HealthResponse(status="ok")

    @router.get(
        "/readyz",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse}},
    )
    async def readyz() -> JSONResponse:
        report = await check_readiness(registered)
        body = ReadinessResponse(
            status="ready" if report.ready else "not_ready",
            checks=report.checks,
        )
        return JSONResponse(
            body.model_dump(),
            status_code=200 if report.ready else 503,
            headers=_NO_STORE,
        )

    return router
