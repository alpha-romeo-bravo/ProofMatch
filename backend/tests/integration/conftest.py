"""Fixtures for tests that need the Compose Postgres.

``TEST_DATABASE_URL`` selects the database. The default is the ``proofmatch_test``
database of the local Compose stack.
"""

import os
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config
from anyio import to_thread
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from partner_sim.app import create_app as create_simulator
from partner_sim.faults import Fault
from proofmatch.adapters.clock import SystemClock
from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.adapters.db.chunk_search import SqlChunkSearch
from proofmatch.adapters.db.engine import create_engine
from proofmatch.adapters.db.evidence_repository import SqlEvidenceReader
from proofmatch.adapters.db.follow_up_repository import SqlFollowUpRepository
from proofmatch.adapters.db.llm_calls_repository import SqlLlmCallLog
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.embeddings.fake_embedder import FakeEmbedder
from proofmatch.adapters.events.inprocess_bus import InProcessEventBus
from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.adapters.llm import build_provider
from proofmatch.adapters.partners.gateway import HttpPartnerGateway
from proofmatch.api.app import create_app
from proofmatch.application.explaining import Explainer
from proofmatch.application.extraction import Extractor
from proofmatch.application.followup import FollowUpAgent
from proofmatch.application.intent_source import RunIntentSource
from proofmatch.application.matching import MatchingPipeline
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.ports import LLMProvider
from proofmatch.application.questions import QuestionService
from proofmatch.application.retrieval import Retriever
from proofmatch.application.spend import SpendGuard
from proofmatch.config.settings import Settings
from proofmatch.seed.chunks import ingest_chunks
from proofmatch.seed.generator import generate_catalog
from proofmatch.seed.loader import load_catalog
from tests.integration.flow import SpyProvider, Stack

DEFAULT_TEST_DATABASE_URL = (
    "postgresql+asyncpg://proofmatch:proofmatch_local@localhost:5432/proofmatch_test"
)
_ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"
_VERSION_TABLE = "alembic_version"


def resolve_test_database_url() -> str:
    return os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)


@pytest.fixture(scope="session")
def alembic_config() -> Config:
    config = Config(str(_ALEMBIC_INI))
    config.attributes["database_url"] = resolve_test_database_url()
    config.attributes["configure_logger"] = False
    return config


@pytest.fixture(scope="session")
def run_alembic(alembic_config: Config) -> Callable[..., Any]:
    """Run an Alembic command in a worker thread.

    The migration environment starts its own event loop, which cannot happen
    inside a running one.
    """

    async def run(action: Callable[..., Any], revision: str) -> None:
        await to_thread.run_sync(action, alembic_config, revision)

    return run


@pytest.fixture(scope="session")
async def migrated_engine(
    anyio_backend: str, run_alembic: Callable[..., Any]
) -> AsyncIterator[AsyncEngine]:
    """The test database, upgraded to the newest revision once per session."""
    await run_alembic(command.upgrade, "head")
    settings = Settings(
        _env_file=None,
        env="test",
        database_url=resolve_test_database_url(),
        redis_url="redis://localhost:6379/0",
        partner_sim_url="http://localhost:8100",
        session_secret="s" * 32,
    )
    engine = create_engine(settings)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def db_session(migrated_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """A session on the migrated database; every table is emptied after the test."""
    factory = async_sessionmaker(migrated_engine, expire_on_commit=False)
    try:
        async with factory() as session:
            yield session
    finally:
        async with migrated_engine.begin() as connection:
            result = await connection.execute(
                text(
                    "SELECT quote_ident(tablename) FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename <> :version_table"
                ),
                {"version_table": _VERSION_TABLE},
            )
            tables = [row[0] for row in result]
            if tables:
                joined = ", ".join(f"public.{table}" for table in tables)
                await connection.execute(text(f"TRUNCATE {joined} RESTART IDENTITY CASCADE"))


@pytest.fixture
def make_settings(make_settings: Callable[..., Settings]) -> Callable[..., Settings]:
    """Settings whose request limits are out of the way: these tests send many requests from one
    session and one address. A test that is about the limits passes its own."""

    def build(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "run_rate_per_session": 1_000_000,
            "run_rate_per_ip": 1_000_000,
            "question_rate_per_session": 1_000_000,
            "question_rate_per_ip": 1_000_000,
        }
        values.update(overrides)
        return make_settings(**values)

    return build


@pytest.fixture
async def build_stack(
    make_settings: Callable[..., Settings], migrated_engine: AsyncEngine, db_session: AsyncSession
) -> AsyncIterator[Callable[..., Awaitable[Stack]]]:
    """Builds the API with the real database, the in-process partner simulator and a fake model.

    ``db_session`` empties every table after the test.
    """
    catalog = generate_catalog()
    await load_catalog(migrated_engine, catalog)
    await ingest_chunks(migrated_engine, catalog, FakeEmbedder())
    built: list[Stack] = []

    async def build(
        faults: Mapping[str, Fault] | None = None,
        *,
        timeout_s: float = 2.5,
        deadline_s: float = 4.0,
        model_faults: str = "",
        model_call_cap: int = 50,
        provider: LLMProvider | None = None,
        provider_name: str = "fake",
        metered: bool = True,
        model_name: str = "fake",
    ) -> Stack:
        """``provider`` replaces the fake model; ``provider_name`` and ``metered`` tell the spend
        guard what it wraps, and ``model_name`` is the model both model steps ask for."""
        settings = make_settings(
            instance_id="api-flow",
            partner_timeout_s=timeout_s,
            partner_deadline_s=deadline_s,
            partner_retries=0,
            llm_fake_faults=model_faults,
            llm_daily_call_cap=model_call_cap,
            llm_model=model_name,
            judge_model=model_name,
        )
        simulator = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_simulator(faults or {})),
            base_url="http://partner-sim",
        )
        gateway = HttpPartnerGateway(settings, client=simulator)
        repository = SqlRunRepository(migrated_engine)
        bus = InProcessEventBus()
        clock = SystemClock()
        model = SpyProvider(provider if provider is not None else build_provider(settings))
        llm = SpendGuard(
            model,
            SqlLlmCallLog(migrated_engine),
            clock,
            call_cap=settings.llm_daily_call_cap,
            token_cap=settings.llm_daily_token_cap,
            provider_name=provider_name,
            metered=metered,
        )
        retriever = Retriever(SqlChunkSearch(migrated_engine), FakeEmbedder())
        orchestrator = RunOrchestrator(
            repository=repository,
            bus=bus,
            clock=clock,
            pipeline=MatchingPipeline(
                intents=RunIntentSource(repository, Extractor(llm, model=settings.llm_model)),
                catalog=SqlCatalogRepository(migrated_engine),
                gateway=gateway,
                partner_deadline_s=settings.partner_deadline_s,
                explainer=Explainer(
                    llm,
                    retriever,
                    model=settings.llm_model,
                    judge_model=settings.judge_model,
                ),
            ),
            instance_id=settings.instance_id,
        )
        executor = InProcessRunExecutor(orchestrator)
        app = create_app(settings, [])
        app.state.run_repository = repository
        app.state.run_executor = executor
        app.state.event_bus = bus
        app.state.evidence_reader = SqlEvidenceReader(migrated_engine)
        app.state.question_service = QuestionService(
            SqlFollowUpRepository(migrated_engine),
            FollowUpAgent(
                llm, retriever, model=settings.llm_model, judge_model=settings.judge_model
            ),
            settings.session_secret.get_secret_value(),
            clock,
        )
        stack = Stack(app, executor, migrated_engine, gateway, simulator, model)
        built.append(stack)
        return stack

    try:
        yield build
    finally:
        for stack in built:
            await stack.executor.shutdown(0.5)
            await stack.simulator_client.aclose()
