"""The production wiring over a database of its own, so evals can run whole requests.

``open`` builds the same services the API runs (real repositories, the matching pipeline, the
explainer, the spend guard) against the database ``proofmatch_eval`` on the server the settings
name, with the partner simulator in the same process. The database is created, migrated and
seeded when it is missing; the application's own database is never touched.

Runs are driven through the API's application layer, in process, one session per request, and
read back from the run's snapshot and the call log: only counts, codes and timings.
"""

import asyncio
import logging
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final
from uuid import UUID, uuid4

import httpx
import structlog
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from sqlalchemy import bindparam, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from partner_sim.app import create_app as create_simulator
from proofmatch.adapters.clock import SystemClock
from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.adapters.db.chunk_search import SqlChunkSearch
from proofmatch.adapters.db.engine import create_engine
from proofmatch.adapters.db.evidence_repository import SqlEvidenceReader
from proofmatch.adapters.db.follow_up_repository import SqlFollowUpRepository
from proofmatch.adapters.db.llm_calls_repository import SqlLlmCallLog
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.adapters.embeddings import ProbedEmbedder, build_embedder
from proofmatch.adapters.events.inprocess_bus import InProcessEventBus
from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.adapters.partners.gateway import HttpPartnerGateway
from proofmatch.api.app import create_app
from proofmatch.application.explaining import Explainer
from proofmatch.application.extraction import Extractor
from proofmatch.application.followup import FollowUpAgent
from proofmatch.application.intent_source import RunIntentSource
from proofmatch.application.matching import MatchingPipeline
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.ports import EmbedderUnavailable
from proofmatch.application.questions import QuestionService
from proofmatch.application.retrieval import Retriever
from proofmatch.application.spend import SpendGuard
from proofmatch.config.settings import Settings
from proofmatch.seed.chunks import ingest_chunks
from proofmatch.seed.generator import Catalog, generate_catalog
from proofmatch.seed.loader import load_catalog
from proofmatch_evals import providers
from proofmatch_evals.meta import Mode
from proofmatch_evals.providers import MissTracker

__all__ = [
    "EVAL_DATABASE",
    "RunFacts",
    "RunOutcome",
    "StackUnavailable",
    "calls_left_today",
    "database_url",
    "default_wait_s",
    "open",
    "prepare_database",
    "read_snapshot",
]

EVAL_DATABASE: Final = "proofmatch_eval"
UNREACHABLE: Final = "the eval database is not reachable"
EMBEDDER_MISSING: Final = "the embedding model is not available"
TIMED_OUT: Final = "TIMED_OUT"

_MAINTENANCE_DATABASE: Final = "postgres"
_NAME: Final = re.compile(r"proofmatch_eval[a-z0-9_]*")
_ALEMBIC_INI: Final = Path(__file__).resolve().parents[2] / "alembic.ini"
_CONNECT_TIMEOUT_S: Final = 5
_POLL_S: Final = 0.1
_SHUTDOWN_GRACE_S: Final = 2.0
_LIVE_WAIT_S: Final = 120.0
_REPLAY_WAIT_S: Final = 30.0
_TERMINAL: Final = frozenset({"COMPLETED", "COMPLETED_DEGRADED", "FAILED", "CANCELLED"})
_SETTLED: Final = frozenset({*_TERMINAL, "NEEDS_INPUT"})
_REFUSED: Final = "daily_cap_reached"
#: The name the call log gives the live service, and the one the daily cap counts.
_LIVE_PROVIDER: Final = "gemini"


class StackUnavailable(RuntimeError):
    """The eval stack cannot be built. The message is one plain line, never a secret."""


def default_wait_s(mode: Mode) -> float:
    """How long one run may take before it counts as timed out."""
    return _LIVE_WAIT_S if mode == "live" else _REPLAY_WAIT_S


def _swapped(base_url: str, name: str) -> str:
    return make_url(base_url).set(database=name).render_as_string(hide_password=False)


def database_url(base_url: str, name: str) -> str:
    """``base_url`` with its database replaced by ``name``, which must be an eval database."""
    if _NAME.fullmatch(name) is None:
        raise ValueError(f"{name!r} is not an eval database name")
    return _swapped(base_url, name)


async def _ensure_database(base_url: str, name: str) -> None:
    admin = create_async_engine(
        _swapped(base_url, _MAINTENANCE_DATABASE),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
        connect_args={"timeout": _CONNECT_TIMEOUT_S},
    )
    try:
        try:
            connection = await admin.connect()
        except (OSError, SQLAlchemyError, TimeoutError):
            raise StackUnavailable(UNREACHABLE) from None
        try:
            found = await connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
            )
            if found.first() is None:
                quoted = admin.dialect.identifier_preparer.quote(name)
                await connection.execute(text(f"CREATE DATABASE {quoted}"))
        finally:
            await connection.close()
    finally:
        await admin.dispose()


async def prepare_database(base_url: str, name: str) -> str:
    """Create the eval database when missing and bring it to the newest schema.

    Returns its url. Raises ``StackUnavailable`` when the server cannot be reached.
    """
    url = database_url(base_url, name)
    await _ensure_database(base_url, name)
    config = Config(str(_ALEMBIC_INI))
    config.attributes["database_url"] = url
    config.attributes["configure_logger"] = False
    await asyncio.to_thread(command.upgrade, config, "head")
    return url


async def _needs_seed(engine: AsyncEngine, model_id: str) -> bool:
    async with engine.connect() as connection:
        products = (await connection.execute(text("SELECT count(*) FROM loan_products"))).scalar()
        chunks = (
            await connection.execute(
                text("SELECT count(*) FROM document_chunks WHERE embedding_model = :model"),
                {"model": model_id},
            )
        ).scalar()
    return not products or not chunks


async def _seed(engine: AsyncEngine, catalog: Catalog, embedder: ProbedEmbedder) -> None:
    if await _needs_seed(engine, embedder.model_id):
        await load_catalog(engine, catalog)
        await ingest_chunks(engine, catalog, embedder)


async def _calls_left(settings: Settings, database: str) -> int:
    url = await prepare_database(settings.database_url, database)
    engine = create_async_engine(url, poolclass=NullPool, connect_args={"timeout": 5})
    try:
        day = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        used, _tokens = await SqlLlmCallLog(engine).totals_since(day, _LIVE_PROVIDER)
    finally:
        await engine.dispose()
    return max(0, settings.llm_daily_call_cap - used)


def calls_left_today(settings: Settings | None = None, *, database: str = EVAL_DATABASE) -> int:
    """The model calls the daily cap still allows, counting the live calls of the eval database."""
    return asyncio.run(_calls_left(settings or Settings(), database))


@dataclass(frozen=True, slots=True)
class RunFacts:
    """What a run's snapshot says. Counts and codes only."""

    status: str
    degraded_reasons: tuple[str, ...]
    #: The quotes of the ranked offers, best first.
    quote_ids: tuple[str, ...]
    no_match: bool
    #: Claims shown to the person, facts included.
    shown: int
    #: Claims held back, by the reason they were held back.
    blocked: dict[str, int]
    #: How many times the run asked the person for input.
    input_requests: int


def read_snapshot(snapshot: Mapping[str, Any]) -> RunFacts:
    """The facts of a run snapshot, as the API serves it."""
    events: list[Mapping[str, Any]] = list(snapshot["events"])

    def data_of(event_type: str) -> list[Mapping[str, Any]]:
        return [event["data"] for event in events if event["type"] == event_type]

    ranked = data_of("offers.ranked")
    quote_ids = tuple(str(offer["quote_id"]) for offer in ranked[0]["offers"]) if ranked else ()
    return RunFacts(
        status=str(snapshot["status"]),
        degraded_reasons=tuple(str(code) for code in snapshot["degraded_reasons"]),
        quote_ids=quote_ids,
        no_match=any(data.get("no_match") is not None for data in data_of("run.completed")),
        shown=sum(len(data["claims"]) for data in data_of("explanation.verified")),
        blocked=dict(Counter(str(data["reason"]) for data in data_of("claim.blocked"))),
        input_requests=len(data_of("input.requested")),
    )


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """One request, from the person's message to where the run ended."""

    #: The run's status, or ``TIMED_OUT`` when it did not settle in time.
    status: str
    degraded_reasons: tuple[str, ...]
    offers: int
    no_match: bool
    shown: int
    blocked: dict[str, int]
    #: Whether a ranked offer is for a product whose late fee has a condition.
    conditional_fee: bool
    latency_ms: int
    model_calls: int
    input_tokens: int
    output_tokens: int


class EvalStack:
    """The services of a run over the eval database. Close it with ``aclose``."""

    def __init__(
        self,
        *,
        engine: AsyncEngine,
        retriever: Retriever,
        catalog: Catalog,
        provider: MissTracker | None,
        app: FastAPI | None,
        executor: InProcessRunExecutor | None,
        wait_s: float,
        closers: tuple[httpx.AsyncClient, ...] = (),
    ) -> None:
        self.engine = engine
        self.retriever = retriever
        self.catalog = catalog
        #: The model behind the stack; ``None`` offline. It notes the requests with no recording.
        self.provider = provider
        self._app = app
        self._executor = executor
        self._wait_s = wait_s
        self._closers = closers

    def _client(self) -> httpx.AsyncClient:
        if self._app is None:
            raise RuntimeError("an offline stack cannot run requests")
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self._app), base_url="http://eval"
        )

    async def run(self, message: str, answers: Mapping[str, Any] | None = None) -> RunOutcome:
        """Send ``message`` as a new person and wait for the run to end.

        When the run asks for input and ``answers`` is given, they are sent once.
        """
        started = time.monotonic()
        async with self._client() as client:
            created = await client.post(
                "/v1/runs",
                json={"message": message},
                headers={"Idempotency-Key": f"eval-{uuid4().hex}"},
            )
            created.raise_for_status()
            run_id = str(created.json()["run_id"])
            facts: RunFacts | None = None
            try:
                async with asyncio.timeout(self._wait_s):
                    facts = await self._settle(client, run_id, -1)
                    if facts.status == "NEEDS_INPUT" and answers:
                        posted = await client.post(
                            f"/v1/runs/{run_id}/answers",
                            json={"answers": dict(answers)},
                            headers={"Idempotency-Key": f"eval-{uuid4().hex}"},
                        )
                        posted.raise_for_status()
                        facts = await self._settle(client, run_id, facts.input_requests)
            except TimeoutError:
                facts = None
        latency_ms = round((time.monotonic() - started) * 1000)
        return await self._outcome(run_id, facts, latency_ms)

    @staticmethod
    async def _settle(client: httpx.AsyncClient, run_id: str, asked_before: int) -> RunFacts:
        """Poll until the run has ended or is waiting for input it has not asked for before."""
        while True:
            response = await client.get(f"/v1/runs/{run_id}")
            response.raise_for_status()
            facts = read_snapshot(response.json())
            waiting = facts.status == "NEEDS_INPUT"
            if facts.status in _SETTLED and (not waiting or facts.input_requests > asked_before):
                return facts
            await asyncio.sleep(_POLL_S)

    async def _outcome(self, run_id: str, facts: RunFacts | None, latency_ms: int) -> RunOutcome:
        calls, input_tokens, output_tokens = await self._spend(run_id)
        conditional = False
        if facts is not None and facts.quote_ids:
            conditional = await self._has_conditional_fee(facts.quote_ids)
        if facts is None:
            return RunOutcome(
                TIMED_OUT,
                (),
                0,
                False,
                0,
                {},
                False,
                latency_ms,
                calls,
                input_tokens,
                output_tokens,
            )
        return RunOutcome(
            status=facts.status,
            degraded_reasons=facts.degraded_reasons,
            offers=len(facts.quote_ids),
            no_match=facts.no_match,
            shown=facts.shown,
            blocked=facts.blocked,
            conditional_fee=conditional,
            latency_ms=latency_ms,
            model_calls=calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    async def _spend(self, run_id: str) -> tuple[int, int, int]:
        statement = text(
            "SELECT count(*), coalesce(sum(input_tokens), 0), coalesce(sum(output_tokens), 0) "
            "FROM llm_calls WHERE run_id = :id AND error_code IS DISTINCT FROM :refused"
        )
        async with self.engine.connect() as connection:
            row = (
                await connection.execute(statement, {"id": UUID(run_id), "refused": _REFUSED})
            ).one()
        return int(row[0]), int(row[1]), int(row[2])

    async def _has_conditional_fee(self, quote_ids: tuple[str, ...]) -> bool:
        statement = text(
            "SELECT EXISTS (SELECT 1 FROM quotes q JOIN product_documents d "
            "ON d.product_version_id = q.product_version_id "
            "WHERE q.id IN :ids AND 'conditional_fee' = ANY(d.tags))"
        ).bindparams(bindparam("ids", expanding=True))
        async with self.engine.connect() as connection:
            found = await connection.execute(statement, {"ids": [UUID(q) for q in quote_ids]})
            return bool(found.scalar())

    async def aclose(self) -> None:
        if self._executor is not None:
            await self._executor.shutdown(_SHUTDOWN_GRACE_S)
        for client in self._closers:
            await client.aclose()
        if self.provider is not None:
            await self.provider.aclose()
        await self.engine.dispose()


def _wired(
    settings: Settings,
    engine: AsyncEngine,
    retriever: Retriever,
    embedder: ProbedEmbedder,
    provider: MissTracker,
    *,
    live: bool,
    provider_name: str,
) -> tuple[FastAPI, InProcessRunExecutor, httpx.AsyncClient]:
    simulator = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_simulator({})), base_url="http://partner-sim"
    )
    gateway = HttpPartnerGateway(settings, client=simulator)
    repository = SqlRunRepository(engine)
    bus = InProcessEventBus()
    clock = SystemClock()
    llm = SpendGuard(
        provider,
        SqlLlmCallLog(engine),
        clock,
        call_cap=settings.llm_daily_call_cap,
        token_cap=settings.llm_daily_token_cap,
        provider_name=provider_name,
        metered=live,
    )
    executor = InProcessRunExecutor(
        RunOrchestrator(
            repository=repository,
            bus=bus,
            clock=clock,
            pipeline=MatchingPipeline(
                intents=RunIntentSource(repository, Extractor(llm, model=settings.llm_model)),
                catalog=SqlCatalogRepository(engine),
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
    )
    app = create_app(settings, [])
    app.state.run_repository = repository
    app.state.run_executor = executor
    app.state.event_bus = bus
    app.state.evidence_reader = SqlEvidenceReader(engine)
    app.state.llm = llm
    app.state.embedder = embedder
    app.state.retriever = retriever
    app.state.question_service = QuestionService(
        SqlFollowUpRepository(engine),
        FollowUpAgent(llm, retriever, model=settings.llm_model, judge_model=settings.judge_model),
        settings.session_secret.get_secret_value(),
        clock,
    )
    return app, executor, simulator


@asynccontextmanager
async def open(
    mode: Mode,
    *,
    cassettes: Path | None = None,
    provider: MissTracker | None = None,
    settings: Settings | None = None,
    database: str = EVAL_DATABASE,
    wait_s: float | None = None,
) -> AsyncIterator[EvalStack]:
    """The stack for ``mode``, over ``database`` (the eval database unless a test names one).

    Offline builds only retrieval; replay and live also build the whole request path, with the
    model from ``provider`` or else from ``providers.build`` over ``cassettes``, and closing the
    stack closes it. A live pass is metered against the daily cap. Raises ``StackUnavailable``
    for a database or an embedding model that cannot be used.
    """
    base = settings or Settings()
    url = await prepare_database(base.database_url, database)
    settings = base.model_copy(update={"database_url": url})
    engine = create_engine(settings)
    embedder = build_embedder(settings)
    catalog = generate_catalog()
    model: MissTracker | None = None
    stack: EvalStack | None = None
    # The services log each step; only their errors belong in an eval's output.
    logging_before = structlog.get_config()
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
    try:
        try:
            await embedder.load()
        except EmbedderUnavailable:
            raise StackUnavailable(EMBEDDER_MISSING) from None
        await _seed(engine, catalog, embedder)
        retriever = Retriever(SqlChunkSearch(engine), embedder)
        app: FastAPI | None = None
        executor: InProcessRunExecutor | None = None
        closers: tuple[httpx.AsyncClient, ...] = ()
        if mode != "offline":
            if provider is not None:
                model = provider
            else:
                if cassettes is None:
                    raise ValueError("a replay or live stack needs a folder of recordings")
                model = providers.build(mode, cassettes, settings=settings)
            app, executor, simulator = _wired(
                settings,
                engine,
                retriever,
                embedder,
                model,
                live=mode == "live",
                provider_name=_LIVE_PROVIDER if mode == "live" else mode,
            )
            closers = (simulator,)
        stack = EvalStack(
            engine=engine,
            retriever=retriever,
            catalog=catalog,
            provider=model,
            app=app,
            executor=executor,
            wait_s=default_wait_s(mode) if wait_s is None else wait_s,
            closers=closers,
        )
        yield stack
    finally:
        try:
            if stack is not None:
                await stack.aclose()
            else:
                if model is not None:
                    await model.aclose()
                await engine.dispose()
        finally:
            structlog.configure(**logging_before)
