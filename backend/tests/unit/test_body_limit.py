"""The request body limit is enforced from the header and while streaming."""

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from proofmatch.api.errors import install_error_handlers
from proofmatch.api.middleware import MAX_BODY_BYTES, BodySizeLimitMiddleware

pytestmark = pytest.mark.anyio


async def _echo_length(request: Request) -> JSONResponse:
    return JSONResponse({"length": len(await request.body())})


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.router.routes.append(Route("/", _echo_length, methods=["POST"]))
    install_error_handlers(app)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_BODY_BYTES)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def test_limit_is_16_kib() -> None:
    assert MAX_BODY_BYTES == 16 * 1024


async def test_body_at_the_limit_is_accepted() -> None:
    async with _client() as client:
        response = await client.post("/", content=b"x" * MAX_BODY_BYTES)
    assert response.status_code == 200
    assert response.json() == {"length": MAX_BODY_BYTES}


async def test_declared_oversize_body_is_413() -> None:
    async with _client() as client:
        response = await client.post("/", content=b"x" * (MAX_BODY_BYTES + 1))
    assert response.status_code == 413
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "payload_too_large"


async def test_streamed_oversize_body_is_413() -> None:
    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(MAX_BODY_BYTES // 1024 + 2):
            yield b"x" * 1024

    async with _client() as client:
        response = await client.post("/", content=chunks())
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"


async def test_bogus_content_length_is_not_a_server_error() -> None:
    async with _client() as client:
        response = await client.post("/", content=b"x", headers={"Content-Length": "abc"})
    assert response.status_code in (200, 400)
