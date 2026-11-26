"""Composition root: the only place concrete adapters are wired to the API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from proofmatch.adapters.db.engine import PostgresProbe, create_engine
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.redis_client import RedisProbe, create_redis
from proofmatch.api.app import create_app
from proofmatch.application.readiness import NamedProbe
from proofmatch.config.settings import get_settings
from proofmatch.observability.logging import configure_logging

_settings = get_settings()
configure_logging(_settings, service="api")
_engine = create_engine(_settings)
_redis = create_redis(_settings)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        await _redis.aclose()
        await _engine.dispose()


app = create_app(
    _settings,
    [
        NamedProbe(name="database", probe=PostgresProbe(_engine), critical=True),
        NamedProbe(name="redis", probe=RedisProbe(_redis), critical=False),
    ],
    lifespan=_lifespan,
)
app.state.run_repository = SqlRunRepository(_engine)
