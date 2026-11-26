"""Composition root: the only place concrete adapters are wired to the API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from proofmatch.adapters.clock import SystemClock
from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.adapters.db.engine import PostgresProbe, create_engine
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.events.inprocess_bus import InProcessEventBus
from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.adapters.partners.gateway import HttpPartnerGateway
from proofmatch.adapters.redis_client import RedisProbe, create_redis
from proofmatch.adapters.stub_intent import StubIntentSource
from proofmatch.api.app import create_app
from proofmatch.application.matching import MatchingPipeline
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.readiness import NamedProbe
from proofmatch.config.settings import get_settings
from proofmatch.observability.logging import configure_logging

_settings = get_settings()
configure_logging(_settings, service="api")
_engine = create_engine(_settings)
_redis = create_redis(_settings)
_clock = SystemClock()
_repository = SqlRunRepository(_engine)
_gateway = HttpPartnerGateway(_settings)
_bus = InProcessEventBus()
_executor = InProcessRunExecutor(
    RunOrchestrator(
        repository=_repository,
        bus=_bus,
        clock=_clock,
        pipeline=MatchingPipeline(
            intents=StubIntentSource(_repository),
            catalog=SqlCatalogRepository(_engine),
            gateway=_gateway,
            partner_deadline_s=_settings.partner_deadline_s,
        ),
        instance_id=_settings.instance_id,
    )
)

#: How long shutdown waits for running work before interrupting it.
_SHUTDOWN_GRACE_S = 5.0


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        await _executor.shutdown(_SHUTDOWN_GRACE_S)
        await _gateway.aclose()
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
app.state.run_repository = _repository
app.state.run_executor = _executor
app.state.event_bus = _bus
