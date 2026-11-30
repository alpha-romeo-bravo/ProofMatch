"""Composition root: the only place concrete adapters are wired to the API."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import structlog
from fastapi import FastAPI

from proofmatch.adapters.clock import SystemClock
from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.adapters.db.chunk_search import SqlChunkSearch
from proofmatch.adapters.db.engine import PostgresProbe, create_engine
from proofmatch.adapters.db.evidence_repository import SqlEvidenceReader
from proofmatch.adapters.db.follow_up_repository import SqlFollowUpRepository
from proofmatch.adapters.db.llm_calls_repository import SqlLlmCallLog
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.embeddings import build_embedder
from proofmatch.adapters.events.inprocess_bus import InProcessEventBus
from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.adapters.llm import GeminiProvider, build_provider
from proofmatch.adapters.partners.gateway import HttpPartnerGateway
from proofmatch.adapters.rate_limits import FallbackRateLimiter, RedisRateLimiter
from proofmatch.adapters.redis_client import RedisProbe, create_redis
from proofmatch.api.app import create_app
from proofmatch.api.rate_limits import rate_rules
from proofmatch.application.explaining import Explainer
from proofmatch.application.extraction import Extractor
from proofmatch.application.followup import FollowUpAgent
from proofmatch.application.intent_source import RunIntentSource
from proofmatch.application.matching import MatchingPipeline
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.ports import EmbedderUnavailable
from proofmatch.application.questions import QuestionService
from proofmatch.application.rate_limits import InProcessRateLimiter
from proofmatch.application.readiness import NamedProbe
from proofmatch.application.retrieval import Retriever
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
_embedder = build_embedder(_settings)
_log = structlog.get_logger(__name__)
_provider = build_provider(_settings)
_llm = SpendGuard(
    _provider,
    SqlLlmCallLog(_engine),
    _clock,
    call_cap=_settings.llm_daily_call_cap,
    token_cap=_settings.llm_daily_token_cap,
    provider_name=_settings.llm_provider,
    metered=_settings.llm_provider == "gemini",
)
_retriever = Retriever(SqlChunkSearch(_engine), _embedder)
_bus = InProcessEventBus()
_executor = InProcessRunExecutor(
    RunOrchestrator(
        repository=_repository,
        bus=_bus,
        clock=_clock,
        pipeline=MatchingPipeline(
            intents=RunIntentSource(_repository, Extractor(_llm, model=_settings.llm_model)),
            catalog=SqlCatalogRepository(_engine),
            gateway=_gateway,
            partner_deadline_s=_settings.partner_deadline_s,
            explainer=Explainer(
                _llm,
                _retriever,
                model=_settings.llm_model,
                judge_model=_settings.judge_model,
            ),
        ),
        instance_id=_settings.instance_id,
    )
)
_rate_rules = rate_rules(_settings)
_rate_limiter = FallbackRateLimiter(
    RedisRateLimiter(_redis, _rate_rules), InProcessRateLimiter(_rate_rules)
)
_sweeper = Sweeper(
    repository=_repository, bus=_bus, clock=_clock, interval_s=_settings.sweep_interval_s
)

#: How long shutdown waits for running work before interrupting it.
_SHUTDOWN_GRACE_S = 5.0


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        await _embedder.load()
    except EmbedderUnavailable:
        # Not fatal: the model is loaded again on first use, and readiness shows degraded.
        _log.warning("embedder.load_failed")
    sweeping = asyncio.create_task(_sweeper.run_forever())
    try:
        yield
    finally:
        sweeping.cancel()
        with suppress(asyncio.CancelledError):
            await sweeping
        await _executor.shutdown(_SHUTDOWN_GRACE_S)
        await _gateway.aclose()
        if isinstance(_provider, GeminiProvider):
            await _provider.aclose()
        await _redis.aclose()
        await _engine.dispose()


app = create_app(
    _settings,
    [
        NamedProbe(name="database", probe=PostgresProbe(_engine), critical=True),
        NamedProbe(name="redis", probe=RedisProbe(_redis), critical=False),
        NamedProbe(name="embedder", probe=_embedder, critical=False),
    ],
    lifespan=_lifespan,
    rate_limiter=_rate_limiter,
)
app.state.run_repository = _repository
app.state.run_executor = _executor
app.state.event_bus = _bus
app.state.evidence_reader = SqlEvidenceReader(_engine)
app.state.llm = _llm
app.state.embedder = _embedder
app.state.retriever = _retriever
app.state.question_service = QuestionService(
    SqlFollowUpRepository(_engine),
    FollowUpAgent(
        _llm,
        _retriever,
        model=_settings.llm_model,
        judge_model=_settings.judge_model,
    ),
    _settings.session_secret.get_secret_value(),
    _clock,
)
