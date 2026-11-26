import asyncio
import re
import time
import uuid
from collections.abc import Callable

import httpx
import pytest
import structlog
from fastapi import FastAPI

from proofmatch.api.app import create_app
from proofmatch.api.middleware import REQUEST_ID_PATTERN
from proofmatch.config.settings import Settings
from proofmatch.observability import context
from tests.conftest import LogCapture

pytestmark = pytest.mark.anyio

SettingsFactory = Callable[..., Settings]
VALID_ID = "client-supplied.id_01"


def _app(make_settings: SettingsFactory) -> FastAPI:
    app = create_app(make_settings(), [])

    @app.get("/echo-log")
    async def echo_log() -> dict[str, str]:
        structlog.get_logger().info("probe.ran.ok")
        return {"ok": "yes"}

    return app


async def _get(app: FastAPI, headers: dict[str, str] | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get("/echo-log", headers=headers)


async def test_request_id_echoed(make_settings: SettingsFactory) -> None:
    response = await _get(_app(make_settings), {"X-Request-ID": VALID_ID})
    assert response.headers["x-request-id"] == VALID_ID


async def test_request_id_on_every_response(make_settings: SettingsFactory) -> None:
    app = _app(make_settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for path in ("/healthz", "/missing"):
            response = await client.get(path)
            assert REQUEST_ID_PATTERN.fullmatch(response.headers["x-request-id"]), path


@pytest.mark.parametrize(
    "supplied",
    [
        None,
        "short",
        "x" * 65,
        "bad\nid-with-newline",
        "has space in it",
        "semi;colon;inside",
        "trailing-newline-id\n",
    ],
)
async def test_request_id_generated_when_missing_or_invalid(
    make_settings: SettingsFactory, log_capture: LogCapture, supplied: str | None
) -> None:
    headers = {} if supplied is None else {"X-Request-ID": supplied}
    response = await _get(_app(make_settings), headers)
    issued = response.headers["x-request-id"]
    assert issued != supplied
    assert REQUEST_ID_PATTERN.fullmatch(issued)
    assert uuid.UUID(issued).version == 7
    if supplied:
        assert supplied not in log_capture.text
        assert supplied.strip() not in log_capture.text
    assert log_capture.records[0]["request_id"] == issued


async def test_request_id_bound_to_logs_and_cleared_after(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    await _get(_app(make_settings), {"X-Request-ID": VALID_ID})
    assert log_capture.records[0]["request_id"] == VALID_ID
    structlog.get_logger().info("after.request.done")
    assert "request_id" not in log_capture.records[-1]


async def test_concurrent_requests_keep_their_own_ids(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    app = _app(make_settings)
    ids = [f"concurrent-id-{n:02d}" for n in range(8)]
    responses = await asyncio.gather(*(_get(app, {"X-Request-ID": i}) for i in ids))
    assert [r.headers["x-request-id"] for r in responses] == ids
    probes = [r for r in log_capture.records if r["event"] == "probe.ran.ok"]
    assert sorted(r["request_id"] for r in probes) == sorted(ids)


def test_new_request_id_is_uuid_version_7() -> None:
    parsed = uuid.UUID(context.new_request_id())
    assert parsed.version == 7
    assert parsed.variant == uuid.RFC_4122


def test_new_request_id_embeds_millisecond_timestamp() -> None:
    before = time.time_ns() // 1_000_000
    value = uuid.UUID(context.new_request_id()).int
    after = time.time_ns() // 1_000_000
    assert before <= value >> 80 <= after


def test_new_request_id_is_time_ordered(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter(range(1_700_000_000_000, 1_700_000_000_050))
    monkeypatch.setattr(time, "time_ns", lambda: next(clock) * 1_000_000)
    ids = [context.new_request_id() for _ in range(50)]
    assert ids == sorted(ids)


def test_new_request_id_is_unique_and_matches_accepted_shape() -> None:
    ids = {context.new_request_id() for _ in range(2000)}
    assert len(ids) == 2000
    assert all(re.fullmatch(r"[A-Za-z0-9._-]{8,64}", i) for i in ids)
