from collections.abc import Callable

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from proofmatch.api.app import create_app
from proofmatch.api.errors import AppError
from proofmatch.config.settings import Settings
from tests.conftest import VALID_SECRET, LogCapture

pytestmark = pytest.mark.anyio

SettingsFactory = Callable[..., Settings]
PROBLEM_KEYS = {"type", "title", "status", "code", "request_id"}


class Payload(BaseModel):
    message: str
    count: int


def _app(make_settings: SettingsFactory) -> FastAPI:
    app = create_app(make_settings(), [])

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError(f"internal detail {VALID_SECRET}")

    @app.get("/app-error")
    async def app_error() -> None:
        raise AppError("run_not_found", 404, "Run not found")

    @app.get("/app-error-5xx")
    async def app_error_5xx() -> None:
        raise AppError("upstream_failed", 502, "Upstream failed", retryable=True)

    @app.get("/http-error")
    async def http_error() -> None:
        raise HTTPException(status_code=409, detail="private detail", headers={"X-Extra": "1"})

    @app.post("/payload")
    async def payload(body: Payload) -> Payload:
        return body

    return app


async def _request(app: FastAPI, method: str, path: str, **kwargs: object) -> httpx.Response:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, path, **kwargs)  # type: ignore[arg-type]


def _error_lines(log_capture: LogCapture) -> list[dict[str, object]]:
    return [r for r in log_capture.records if r["level"] == "error"]


async def test_unhandled_error_is_problem_json_without_trace(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    response = await _request(_app(make_settings), "GET", "/boom")
    assert response.status_code == 500
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["code"] == "internal_error"
    assert body["request_id"] == response.headers["x-request-id"]
    assert set(body) == PROBLEM_KEYS
    for leaked in ("Traceback", "RuntimeError", "internal detail", VALID_SECRET, "boom"):
        assert leaked not in response.text
    errors = _error_lines(log_capture)
    assert len(errors) == 1
    assert errors[0]["request_id"] == body["request_id"]
    assert VALID_SECRET not in log_capture.text


async def test_unhandled_error_does_not_break_following_requests(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    app = _app(make_settings)
    assert (await _request(app, "GET", "/boom")).status_code == 500
    assert (await _request(app, "GET", "/healthz")).status_code == 200


async def test_app_error_mapped(make_settings: SettingsFactory, log_capture: LogCapture) -> None:
    response = await _request(_app(make_settings), "GET", "/app-error")
    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body == {
        "type": "about:blank",
        "title": "Run not found",
        "status": 404,
        "code": "run_not_found",
        "request_id": response.headers["x-request-id"],
    }
    assert _error_lines(log_capture) == []


async def test_server_side_app_error_is_logged_once_and_marks_retryable(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    response = await _request(_app(make_settings), "GET", "/app-error-5xx")
    assert response.status_code == 502
    body = response.json()
    assert body["code"] == "upstream_failed"
    assert body["retryable"] is True
    assert len(_error_lines(log_capture)) == 1


async def test_http_exception_is_problem_json(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    response = await _request(_app(make_settings), "GET", "/http-error")
    assert response.status_code == 409
    assert response.headers["content-type"] == "application/problem+json"
    assert response.headers["x-extra"] == "1"
    body = response.json()
    assert set(body) == PROBLEM_KEYS
    assert body["code"] == "conflict"
    assert body["status"] == 409
    assert "private detail" not in response.text


async def test_unknown_route_is_problem_json(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    response = await _request(_app(make_settings), "GET", "/nowhere")
    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "not_found"


async def test_wrong_method_keeps_allow_header(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    response = await _request(_app(make_settings), "DELETE", "/healthz")
    assert response.status_code == 405
    assert response.headers["content-type"] == "application/problem+json"
    assert "GET" in response.headers["allow"]
    assert response.json()["code"] == "method_not_allowed"


async def test_validation_error_is_422_problem_without_echo(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    marker = "unique-submitted-marker-7731"
    response = await _request(
        _app(make_settings), "POST", "/payload", json={"message": marker, "count": marker}
    )
    assert response.status_code == 422
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert set(body) == PROBLEM_KEYS | {"errors"}
    assert body["code"] == "invalid_request"
    assert body["status"] == 422
    assert body["errors"] == [{"loc": ["body", "count"], "type": "int_parsing"}]
    assert marker not in response.text
    assert marker not in log_capture.text


async def test_an_unexpected_key_is_reported_without_its_name(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    app = _app(make_settings)

    class Strict(BaseModel):
        model_config = {"extra": "forbid"}
        count: int

    @app.post("/strict")
    async def strict(body: Strict) -> Strict:
        return body

    marker = "unique-key-marker-4410"
    response = await _request(app, "POST", "/strict", json={"count": 1, marker: 2})

    assert response.status_code == 422
    assert response.json()["errors"] == [{"loc": ["body"], "type": "extra_forbidden"}]
    assert marker not in response.text
    assert marker not in log_capture.text


async def test_malformed_json_is_422_problem(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    response = await _request(
        _app(make_settings),
        "POST",
        "/payload",
        content=b'{"message": "private-text',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"
    assert "private-text" not in response.text
    assert "private-text" not in log_capture.text


def test_app_error_carries_its_fields() -> None:
    error = AppError("run_not_found", 404, "Run not found")
    assert (error.code, error.status, error.title, error.retryable) == (
        "run_not_found",
        404,
        "Run not found",
        False,
    )
