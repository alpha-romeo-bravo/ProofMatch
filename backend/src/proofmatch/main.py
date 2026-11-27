"""Composition root: the only place concrete adapters are wired to the API."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from proofmatch.adapters.clock import SystemClock
from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.adapters.db.engine import PostgresProbe, create_engine
from proofmatch.adapters.db.llm_calls_repository import SqlLlmCallLog
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.events.inprocess_bus import InProcessEventBus
from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.adapters.llm import build_provider
from proofmatch.adapters.partners.gateway import HttpPartnerGateway
from proofmatch.adapters.redis_client import RedisProbe, create_redis
from proofmatch.adapters.stub_intent import StubIntentSource
from proofmatch.api.app import create_app
from proofmatch.application.matching import MatchingPipeline
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.readiness import NamedProbe
from proofmatch.application.spend import SpendGuard
from proofmatch.application.sweeper import Sweeper
from proofmatch.config.settings import get_settings
from proofmatch.observability.logging import configure_logging

_settings = get_settings()
configure_logging(_settings, service="api")
_engine = create_engine(_settings)
_redis = create_redis(_settings)
_clock = SystemClock()
_repository = SqlRunRepository(_engine)
_gateway = HttpPartnerGateway(_settings)
_llm = SpendGuard(
    build_provider(_settings),
    SqlLlmCallLog(_engine),
    _clock,
    call_cap=_settings.llm_daily_call_cap,
    token_cap=_settings.llm_daily_token_cap,
)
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
_sweeper = Sweeper(
    repository=_repository, bus=_bus, clock=_clock, interval_s=_settings.sweep_interval_s
)

#: How long shutdown waits for running work before interrupting it.
_SHUTDOWN_GRACE_S = 5.0


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    sweeping = asyncio.create_task(_sweeper.run_forever())
    try:
        yield
    finally:
        sweeping.cancel()
        with suppress(asyncio.CancelledError):
            await sweeping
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
app.state.llm = _llm
