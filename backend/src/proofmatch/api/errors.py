"""Error responses as RFC 9457 problem details (``application/problem+json``).

Bodies carry ``type``, ``title``, ``status``, ``code`` and ``request_id``.
Nothing from the request, and no exception text, is ever echoed back.
"""

from collections.abc import Mapping, Sequence
from http import HTTPStatus
from typing import cast

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from proofmatch.observability.context import new_request_id

PROBLEM_MEDIA_TYPE = "application/problem+json"

_log = structlog.get_logger(__name__)

_STATUS_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    406: "not_acceptable",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "invalid_request",
    429: "too_many_requests",
    500: "internal_error",
    503: "service_unavailable",
}


class FieldProblem(BaseModel):
    """Where a request value was refused and why, never the value itself."""

    loc: list[str | int]
    type: str


class ProblemDetails(BaseModel):
    """Shape of every error body, for the OpenAPI document."""

    type: str = "about:blank"
    title: str
    status: int
    code: str
    request_id: str
    retryable: bool | None = None
    errors: list[FieldProblem] | None = None


class AppError(Exception):
    """An expected failure with a stable machine-readable ``code``."""

    def __init__(
        self,
        code: str,
        status: int,
        title: str,
        retryable: bool = False,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
        self.title = title
        self.retryable = retryable
        self.headers = headers


def request_id_of(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else new_request_id()


def problem_response(
    *,
    status: int,
    code: str,
    title: str,
    request_id: str,
    retryable: bool = False,
    errors: Sequence[Mapping[str, object]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body: dict[str, object] = {
        "type": "about:blank",
        "title": title,
        "status": status,
        "code": code,
        "request_id": request_id,
    }
    if retryable:
        body["retryable"] = True
    if errors:
        body["errors"] = [dict(problem) for problem in errors]
    return JSONResponse(
        body,
        status_code=status,
        media_type=PROBLEM_MEDIA_TYPE,
        headers=dict(headers) if headers else None,
    )


def internal_error_response(request_id: str) -> JSONResponse:
    return problem_response(
        status=500,
        code="internal_error",
        title="Something went wrong",
        request_id=request_id,
    )


def _phrase(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


async def _handle_app_error(request: Request, exc: Exception) -> JSONResponse:
    error = cast(AppError, exc)
    request_id = request_id_of(request)
    if error.status >= 500:
        _log.error(
            "http.request.failed", code=error.code, status=error.status, request_id=request_id
        )
    return problem_response(
        status=error.status,
        code=error.code,
        title=error.title,
        request_id=request_id,
        retryable=error.retryable,
        headers=error.headers,
    )


async def _handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    error = cast(StarletteHTTPException, exc)
    request_id = request_id_of(request)
    if error.status_code >= 500:
        _log.error("http.request.failed", status=error.status_code, request_id=request_id)
    return problem_response(
        status=error.status_code,
        code=_STATUS_CODES.get(error.status_code, f"http_{error.status_code}"),
        title=_phrase(error.status_code),
        request_id=request_id,
        headers=error.headers,
    )


async def _handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    error = cast(RequestValidationError, exc)
    request_id = request_id_of(request)
    # Locations and error kinds only: submitted values must not reach the logs or the reply.
    # The name of an unexpected key is submitted text too, so that location stops at its parent.
    problems = [
        {
            "loc": list(e["loc"][:-1] if e["type"] == "extra_forbidden" else e["loc"]),
            "type": e["type"],
        }
        for e in error.errors()
    ]
    _log.info("http.request.invalid", request_id=request_id, problems=problems)
    return problem_response(
        status=422,
        code="invalid_request",
        title="The request could not be processed",
        request_id=request_id,
        errors=problems,
    )


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _handle_app_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
