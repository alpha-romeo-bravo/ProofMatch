import asyncio
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI

from partner_sim.app import app as partner_sim_app
from proofmatch.api.app import create_app
from proofmatch.application.readiness import NamedProbe, ReadinessProbe
from proofmatch.config.settings import Settings

pytestmark = pytest.mark.anyio

SettingsFactory = Callable[..., Settings]


class StaticProbe:
    def __init__(self, healthy: bool) -> None:
        self._healthy = healthy

    async def check(self) -> bool:
        return self._healthy


class SlowProbe:
    async def check(self) -> bool:
        await asyncio.sleep(2)
        return True


class FailingProbe:
    async def check(self) -> bool:
        raise ConnectionError("boom")


async def _get(settings: Settings, probes: Sequence[NamedProbe], path: str) -> httpx.Response:
    app = create_app(settings, probes)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(path)


def _probes(database: ReadinessProbe, redis: ReadinessProbe) -> list[NamedProbe]:
    return [
        NamedProbe(name="database", probe=database, critical=True),
        NamedProbe(name="redis", probe=redis, critical=False),
    ]


async def test_healthz_ok(make_settings: SettingsFactory) -> None:
    response = await _get(make_settings(), [], "/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_healthz_does_not_run_probes(make_settings: SettingsFactory) -> None:
    probes = _probes(FailingProbe(), FailingProbe())
    response = await _get(make_settings(), probes, "/healthz")
    assert response.status_code == 200


async def test_readyz_ok_when_database_ready(make_settings: SettingsFactory) -> None:
    probes = _probes(StaticProbe(True), StaticProbe(True))
    response = await _get(make_settings(), probes, "/readyz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"database": "ok", "redis": "ok"},
    }


async def test_readyz_503_when_database_down(make_settings: SettingsFactory) -> None:
    probes = _probes(StaticProbe(False), StaticProbe(True))
    response = await _get(make_settings(), probes, "/readyz")
    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"database": "down", "redis": "ok"},
    }


async def test_readyz_ready_when_only_redis_down(make_settings: SettingsFactory) -> None:
    probes = _probes(StaticProbe(True), StaticProbe(False))
    response = await _get(make_settings(), probes, "/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"database": "ok", "redis": "degraded"}


async def test_probe_timeout_counts_as_down(make_settings: SettingsFactory) -> None:
    probes = _probes(SlowProbe(), StaticProbe(True))
    started = time.monotonic()
    response = await _get(make_settings(), probes, "/readyz")
    elapsed = time.monotonic() - started
    assert response.status_code == 503
    assert response.json()["checks"]["database"] == "down"
    assert elapsed < 1.2


async def test_probes_run_concurrently(make_settings: SettingsFactory) -> None:
    probes = _probes(SlowProbe(), SlowProbe())
    started = time.monotonic()
    await _get(make_settings(), probes, "/readyz")
    assert time.monotonic() - started < 1.2


async def test_probe_exception_counts_as_down(make_settings: SettingsFactory) -> None:
    probes = _probes(FailingProbe(), StaticProbe(True))
    response = await _get(make_settings(), probes, "/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["database"] == "down"


async def test_readyz_not_cached(make_settings: SettingsFactory) -> None:
    response = await _get(make_settings(), _probes(StaticProbe(True), StaticProbe(True)), "/readyz")
    assert "no-store" in response.headers["cache-control"]


async def test_partner_sim_healthz() -> None:
    transport = httpx.ASGITransport(app=partner_sim_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_lifespan_runs_on_startup_and_shutdown(make_settings: SettingsFactory) -> None:
    events: list[str] = []

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        events.append("start")
        yield
        events.append("stop")

    app = create_app(make_settings(), [], lifespan=lifespan)
    async with app.router.lifespan_context(app):
        assert events == ["start"]
    assert events == ["start", "stop"]
