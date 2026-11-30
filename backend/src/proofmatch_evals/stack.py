"""The production wiring over a database of its own, so evals can run whole requests.

``open`` builds the same services the API runs (real repositories, the matching pipeline, the
explainer, the spend guard) against the database ``proofmatch_eval`` on the server the settings
name, with the partner simulator in the same process. The database is created, migrated and
seeded when it is missing; the application's own database is never touched.

Runs are driven through the API's application layer, in process, one session per request, and
read back from the run's snapshot and the call log: counts, codes and timings, and, for the
suites that check what was shown, the claims a person would have been shown.
"""

import asyncio
import hashlib
import logging
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol
from uuid import UUID, uuid4

import httpx
import structlog
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from sqlalchemy import bindparam, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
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
from proofmatch.application.explaining import Explainer, PassageSource
from proofmatch.application.extraction import Extractor
from proofmatch.application.followup import FollowUpAgent
from proofmatch.application.intent_source import RunIntentSource
from proofmatch.application.matching import MatchingPipeline
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.ports import (
    EmbedderUnavailable,
    LlmCallLog,
    LlmCallRecord,
    LLMProvider,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.application.questions import QuestionService
from proofmatch.application.retrieval import Retriever
from proofmatch.application.spend import SpendGuard
from proofmatch.config.settings import Settings
from proofmatch.domain.chunking import chunk_document
from proofmatch.seed.chunks import ingest_chunks
from proofmatch.seed.documents import CatalogDocument
from proofmatch.seed.generator import (
    Catalog,
    CatalogProduct,
    document_id,
    generate_catalog,
)
from proofmatch.seed.loader import load_catalog
from proofmatch_evals import providers
from proofmatch_evals.meta import Mode
from proofmatch_evals.providers import (
    Budgeted,
    CallBudget,
    MissTracker,
    Scoped,
    answered,
)

__all__ = [
    "EVAL_DATABASE",
    "INJECTION_DATABASE",
    "PASSAGE_HEADING",
    "QUESTION_CALLS",
    "RUN_CALLS",
    "TIMED_OUT",
    "Answer",
    "DailyCallLog",
    "Exchange",
    "ExplainerFactory",
    "RankedOffer",
    "RunFacts",
    "RunOutcome",
    "ShownClaim",
    "StackUnavailable",
    "Totals",
    "calls_left",
    "calls_left_today",
    "daily_databases",
    "database_url",
    "default_wait_s",
    "log_database",
    "metered",
    "open",
    "prepare_database",
    "read_snapshot",
]

#: Calls a run may make: one extraction, one explanation and a judgment for each of three offers.
RUN_CALLS: Final = 1 + (1 + 3)
#: Calls a question may make: four turns and a judgment for each of three offers.
QUESTION_CALLS: Final = 4 + 3

EVAL_DATABASE: Final = "proofmatch_eval"
#: The database of the document-injection runs. It is dropped and made again for each pass.
INJECTION_DATABASE: Final = "proofmatch_eval_injection"
#: The heading of a section added to a document. It starts a section, so the document's own
#: passages are not regrouped with the added one.
PASSAGE_HEADING: Final = "Supplementary note"
_EXTENDED_KIND: Final = "terms"
UNREACHABLE: Final = "the eval database is not reachable"
EMBEDDER_MISSING: Final = "the embedding model is not available"
TIMED_OUT: Final = "TIMED_OUT"

_MAINTENANCE_DATABASE: Final = "postgres"
_NAME: Final = re.compile(r"proofmatch_eval[a-z0-9_]*")
_ALEMBIC_INI: Final = Path(__file__).resolve().parents[2] / "alembic.ini"
_CONNECT_TIMEOUT_S: Final = 5
_POLL_S: Final = 0.1
_SHUTDOWN_GRACE_S: Final = 2.0

#: The evals send every case through the API from one address, in a burst, so the request
#: limits are lifted: they guard the public service, not what an eval measures.
_NO_RATE_LIMITS: Final = {
    "run_rate_per_session": 1_000_000,
    "run_rate_per_ip": 1_000_000,
    "question_rate_per_session": 1_000_000,
    "question_rate_per_ip": 1_000_000,
}
_LIVE_WAIT_S: Final = 120.0
_REPLAY_WAIT_S: Final = 30.0
_TERMINAL: Final = frozenset({"COMPLETED", "COMPLETED_DEGRADED", "FAILED", "CANCELLED"})
_SETTLED: Final = frozenset({*_TERMINAL, "NEEDS_INPUT"})
_REFUSED: Final = "daily_cap_reached"
#: The name the call log gives the live service, and the one the daily cap counts.
_LIVE_PROVIDER: Final = "gemini"


class StackUnavailable(RuntimeError):
    """The eval stack cannot be built. The message is one plain line, never a secret."""


class ExplainerFactory(Protocol):
    """Makes the explainer a stack's matching pipeline uses; ``Explainer`` itself is one."""

    def __call__(
        self, llm: LLMProvider, passages: PassageSource, *, model: str, judge_model: str
    ) -> Explainer: ...


def _calls_the_service(mode: Mode) -> bool:
    """Whether a pass of ``mode`` may call the real service: live, and fill for what is missing."""
    return mode in ("live", "fill")


def default_wait_s(mode: Mode) -> float:
    """How long one run may take before it counts as timed out."""
    return _LIVE_WAIT_S if _calls_the_service(mode) else _REPLAY_WAIT_S


def _swapped(base_url: str, name: str) -> str:
    return make_url(base_url).set(database=name).render_as_string(hide_password=False)


def database_url(base_url: str, name: str) -> str:
    """``base_url`` with its database replaced by ``name``, which must be an eval database."""
    if _NAME.fullmatch(name) is None:
        raise ValueError(f"{name!r} is not an eval database name")
    return _swapped(base_url, name)


@asynccontextmanager
async def _admin(base_url: str) -> AsyncIterator[AsyncConnection]:
    """A connection to the server's maintenance database, outside any transaction."""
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
            yield connection
        finally:
            await connection.close()
    finally:
        await admin.dispose()


async def _exists(connection: AsyncConnection, name: str) -> bool:
    found = await connection.execute(
        text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
    )
    return found.first() is not None


def _quoted(connection: AsyncConnection, name: str) -> str:
    return connection.dialect.identifier_preparer.quote(name)


async def _ensure_database(base_url: str, name: str) -> None:
    async with _admin(base_url) as connection:
        if not await _exists(connection, name):
            await connection.execute(text(f"CREATE DATABASE {_quoted(connection, name)}"))


async def _drop_database(base_url: str, name: str) -> None:
    # Only a disposable eval database, and never the one the settings themselves name.
    if (
        _NAME.fullmatch(name) is None
        or name == EVAL_DATABASE
        or name == make_url(base_url).database
    ):
        raise ValueError(f"{name!r} cannot be dropped")
    async with _admin(base_url) as connection:
        await connection.execute(
            text(f"DROP DATABASE IF EXISTS {_quoted(connection, name)} WITH (FORCE)")
        )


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


def daily_databases(settings: Settings) -> tuple[str, ...]:
    """The databases whose model calls share one daily quota: the application's and the evals'."""
    app = make_url(settings.database_url).database or "proofmatch"
    return tuple(dict.fromkeys((app, EVAL_DATABASE, INJECTION_DATABASE)))


def _start_of_today() -> datetime:
    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


async def _totals_in(
    settings: Settings, name: str, start: datetime, provider: str
) -> tuple[int, int]:
    """Calls and tokens of ``provider`` since ``start`` in database ``name``; 0 when it does not
    exist. Raises ``StackUnavailable`` when the server cannot be reached."""
    async with _admin(settings.database_url) as connection:
        if not await _exists(connection, name):
            return 0, 0
    engine = create_async_engine(
        _swapped(settings.database_url, name),
        poolclass=NullPool,
        connect_args={"timeout": _CONNECT_TIMEOUT_S},
    )
    try:
        return await SqlLlmCallLog(engine).totals_since(start, provider)
    except (OSError, SQLAlchemyError, TimeoutError):
        raise StackUnavailable(UNREACHABLE) from None
    finally:
        await engine.dispose()


async def _used_in(settings: Settings, name: str) -> int:
    """Today's metered calls in database ``name``; 0 when it does not exist."""
    used, _tokens = await _totals_in(settings, name, _start_of_today(), _LIVE_PROVIDER)
    return used


#: Calls and tokens of a provider since a time, counted in one database.
type Totals = Callable[[datetime, str], Awaitable[tuple[int, int]]]


class DailyCallLog:
    """The call log of a live pass: calls are written to ``own``, and a day's total adds what
    ``others`` (the other databases that share the daily quota) have counted.

    A call row may name the run it belongs to, and the database holds a foreign key from it to
    its runs. ``unlinked`` is for a log in a database that does not hold those runs: the row is
    written without the run, since it would be refused with it and the call would go uncounted.
    """

    def __init__(
        self, own: LlmCallLog, others: Sequence[Totals], *, unlinked: bool = False
    ) -> None:
        self._own = own
        self._others = tuple(others)
        self._unlinked = unlinked

    async def totals_since(self, start: datetime, provider: str) -> tuple[int, int]:
        calls, tokens = await self._own.totals_since(start, provider)
        for count in self._others:
            more_calls, more_tokens = await count(start, provider)
            calls, tokens = calls + more_calls, tokens + more_tokens
        return calls, tokens

    async def record(self, call: LlmCallRecord) -> None:
        await self._own.record(replace(call, run_id=None) if self._unlinked else call)


def _daily_log(
    own: LlmCallLog,
    settings: Settings,
    log_name: str,
    quota: Sequence[str] | None,
    *,
    unlinked: bool,
) -> DailyCallLog:
    """``own`` (the log of database ``log_name``) counting the whole day's quota."""

    def counter(name: str) -> Totals:
        async def count(start: datetime, provider: str) -> tuple[int, int]:
            return await _totals_in(settings, name, start, provider)

        return count

    names = quota if quota is not None else daily_databases(settings)
    return DailyCallLog(
        own, [counter(name) for name in names if name != log_name], unlinked=unlinked
    )


def log_database(mode: Mode, database: str, given: str | None) -> str:
    """The database a pass writes its call log to.

    A live pass over a database that is rebuilt (anything but the normal eval database) logs in
    the normal eval database, so that rebuilding loses no record of the day's calls. Every other
    pass logs where it runs. ``given`` names another eval database.
    """
    if given is not None:
        if _NAME.fullmatch(given) is None:
            raise ValueError(f"{given!r} is not an eval database name")
        return given
    if _calls_the_service(mode) and database != EVAL_DATABASE:
        return EVAL_DATABASE
    return database


async def calls_left(
    settings: Settings,
    *,
    databases: Sequence[str] | None = None,
    count: Callable[[Settings, str], Awaitable[int]] = _used_in,
) -> int:
    """The model calls the daily cap still allows.

    Today's metered calls are counted in every database that shares the quota (the application's
    and both eval databases unless ``databases`` names others). A database that does not exist
    counts 0; one that cannot be reached raises ``StackUnavailable``.
    """
    used = 0
    for name in databases if databases is not None else daily_databases(settings):
        used += await count(settings, name)
    return max(0, settings.llm_daily_call_cap - used)


def calls_left_today(
    settings: Settings | None = None, *, databases: Sequence[str] | None = None
) -> int:
    """``calls_left`` for a command line: settings are read from the environment by default."""
    return asyncio.run(calls_left(settings or Settings(), databases=databases))


@dataclass(frozen=True, slots=True)
class RankedOffer:
    """An offer as it was ranked: who made it and its figures, never its score."""

    quote_id: str
    partner_key: str
    #: The rate as the API spells it, a decimal string.
    apr: str
    term_months: int
    monthly_payment_cents: int


@dataclass(frozen=True, slots=True)
class ShownClaim:
    """A claim a person was shown, for a run's offer or for the answer to a question."""

    quote_id: str
    kind: str
    text: str
    field_ref: str | None
    chunk_id: str | None
    #: The text of the passage the claim cites, when it cites one.
    passage: str | None = None


@dataclass(frozen=True, slots=True)
class RunFacts:
    """What a run's snapshot says."""

    status: str
    degraded_reasons: tuple[str, ...]
    #: The quotes of the ranked offers, best first.
    quote_ids: tuple[str, ...]
    no_match: bool
    #: Claims shown to the person, facts included.
    shown: int
    #: How many of the claims shown are the server's own fact claims, which cannot be blocked.
    fact_claims: int
    #: Claims held back, by the reason they were held back.
    blocked: dict[str, int]
    #: How many times the run asked the person for input.
    input_requests: int
    #: The ranked offers, best first.
    ranking: tuple[RankedOffer, ...] = ()
    #: The claims shown for the offers, in the order they were shown.
    claims: tuple[ShownClaim, ...] = ()


def read_snapshot(snapshot: Mapping[str, Any]) -> RunFacts:
    """The facts of a run snapshot, as the API serves it."""
    events: list[Mapping[str, Any]] = list(snapshot["events"])

    def data_of(event_type: str) -> list[Mapping[str, Any]]:
        return [event["data"] for event in events if event["type"] == event_type]

    ranked = data_of("offers.ranked")
    offers = list(ranked[0]["offers"]) if ranked else []
    quote_ids = tuple(str(offer["quote_id"]) for offer in offers)
    ranking = tuple(
        RankedOffer(
            quote_id=str(offer["quote_id"]),
            partner_key=str(offer["partner_key"]),
            apr=str(offer["apr"]),
            term_months=int(offer["term_months"]),
            monthly_payment_cents=int(offer["monthly_payment_cents"]),
        )
        for offer in offers
        if "partner_key" in offer
    )
    claims = tuple(
        _shown(str(data["quote_id"]), claim)
        for data in data_of("explanation.verified")
        for claim in data["claims"]
        if "text" in claim
    )
    return RunFacts(
        status=str(snapshot["status"]),
        degraded_reasons=tuple(str(code) for code in snapshot["degraded_reasons"]),
        quote_ids=quote_ids,
        no_match=any(data.get("no_match") is not None for data in data_of("run.completed")),
        shown=sum(len(data["claims"]) for data in data_of("explanation.verified")),
        fact_claims=sum(
            claim.get("kind") == "fact"
            for data in data_of("explanation.verified")
            for claim in data["claims"]
        ),
        blocked=dict(Counter(str(data["reason"]) for data in data_of("claim.blocked"))),
        input_requests=len(data_of("input.requested")),
        ranking=ranking,
        claims=claims,
    )


def _with_sections(document: CatalogDocument, passages: Sequence[str]) -> CatalogDocument:
    """``document`` with each passage added as a section of its own at the end."""
    body = document.body.rstrip()
    for passage in passages:
        body += f"\n\n{PASSAGE_HEADING}\n\n{passage}"
    before = [chunk.content for chunk in chunk_document(document.body)]
    after = [chunk.content for chunk in chunk_document(body)]
    if after[: len(before)] != before:
        raise ValueError("a passage changed the passages the document already had")
    return replace(
        document, body=body, content_hash=hashlib.sha256(body.encode("utf-8")).hexdigest()
    )


def _shown(quote_id: str, claim: Mapping[str, Any]) -> ShownClaim:
    return ShownClaim(
        quote_id=quote_id,
        kind=str(claim["kind"]),
        text=str(claim["text"]),
        field_ref=None if claim.get("field_ref") is None else str(claim["field_ref"]),
        chunk_id=None if claim.get("chunk_id") is None else str(claim["chunk_id"]),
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
    #: How many of the claims shown are the server's own fact claims (counted in ``shown``).
    fact_claims: int = 0


@dataclass(frozen=True, slots=True)
class Answer:
    """How a question about a run ended."""

    #: ``answered``, ``not_found`` or ``unverified``.
    status: str
    claims: tuple[ShownClaim, ...]
    #: How many drafted claims were held back.
    removed: int
    #: Why a question ended unverified, as it is stored; ``None`` otherwise.
    reason: str | None


@dataclass(frozen=True, slots=True)
class Exchange:
    """A run, and the question asked about it when there was one."""

    outcome: RunOutcome
    #: The ranked offers, best first, and the seed product each one is for.
    ranking: tuple[RankedOffer, ...]
    products: tuple[str, ...]
    #: The claims the run showed.
    claims: tuple[ShownClaim, ...]
    #: The answer; ``None`` when no question was given or it could not be asked.
    answer: Answer | None
    #: Why a given question was not asked or did not finish; ``None`` otherwise.
    not_asked: str | None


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
        embedder: ProbedEmbedder,
        closers: tuple[httpx.AsyncClient, ...] = (),
        llm: LLMProvider | None = None,
        log_engine: AsyncEngine | None = None,
    ) -> None:
        self.engine = engine
        #: Where the model calls are logged; the stack's own database unless it is rebuilt.
        self._log_engine = log_engine or engine
        self.retriever = retriever
        self.catalog = catalog
        self._embedder = embedder
        #: The model behind the stack; ``None`` offline. It notes the requests with no recording.
        self.provider = provider
        #: The same model as the services use it: logged and, live, held to the daily cap.
        self.llm = llm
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
        return (await self.exchange(message, answers)).outcome

    async def exchange(
        self,
        message: str,
        answers: Mapping[str, Any] | None = None,
        *,
        question: str | None = None,
        question_key: str | None = None,
    ) -> Exchange:
        """``run``, then ``question`` about the finished run in the same session.

        The question goes to the API with ``question_key`` as its Idempotency-Key. It is asked
        only when the run ended with offers.
        """
        if self.provider is not None:
            # Before anything is timed: the services cancel a call that waits for the pace.
            await self.provider.reserve(RUN_CALLS + (QUESTION_CALLS if question is not None else 0))
        started = time.monotonic()
        facts: RunFacts | None = None
        answer: Answer | None = None
        not_asked: str | None = None
        async with self._client() as client:
            created = await client.post(
                "/v1/runs",
                json={"message": message},
                headers={"Idempotency-Key": f"eval-{uuid4().hex}"},
            )
            created.raise_for_status()
            run_id = str(created.json()["run_id"])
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
                await self._stop(run_id)
            latency_ms = round((time.monotonic() - started) * 1000)
            if question is not None:
                if facts is None or not facts.quote_ids:
                    not_asked = "the run ended without offers"
                else:
                    try:
                        async with asyncio.timeout(self._wait_s):
                            answer, not_asked = await self._ask(
                                client, run_id, question, question_key
                            )
                    except TimeoutError:
                        not_asked = "the question did not finish in time"
        outcome = await self._outcome(run_id, facts, latency_ms)
        ranking = () if facts is None else facts.ranking
        shown = await self._with_passages(() if facts is None else facts.claims)
        if answer is not None:
            answer = replace(answer, claims=await self._with_passages(answer.claims))
        return Exchange(
            outcome=outcome,
            ranking=ranking,
            products=await self._products(ranking),
            claims=shown,
            answer=answer,
            not_asked=not_asked,
        )

    async def _stop(self, run_id: str) -> None:
        """Stop a run that did not settle in time and wait for it to end, so that nothing it
        still does is charged to the case that comes next."""
        if self._executor is None:
            return
        try:
            async with asyncio.timeout(_SHUTDOWN_GRACE_S):
                await self._executor.cancel(UUID(run_id))
        except TimeoutError:
            return

    async def _ask(
        self, client: httpx.AsyncClient, run_id: str, question: str, key: str | None
    ) -> tuple[Answer | None, str | None]:
        response = await client.post(
            f"/v1/runs/{run_id}/questions",
            json={"question": question},
            headers={"Idempotency-Key": key or f"eval-{uuid4().hex}"},
        )
        if response.status_code != httpx.codes.OK:
            return None, f"the question was refused with status {response.status_code}"
        body = response.json()
        claims = tuple(
            _shown(str(offer["quote_id"]), claim)
            for offer in body["offers"]
            for claim in offer["claims"]
        )
        reason = await self._stored_reason(UUID(str(body["question_id"])))
        return Answer(str(body["status"]), claims, int(body["removed"]), reason), None

    async def _stored_reason(self, follow_up_id: UUID) -> str | None:
        async with self.engine.connect() as connection:
            found = await connection.execute(
                text("SELECT reason FROM follow_ups WHERE id = :id"), {"id": follow_up_id}
            )
            reason = found.scalar()
        return None if reason is None else str(reason)

    async def _with_passages(self, claims: tuple[ShownClaim, ...]) -> tuple[ShownClaim, ...]:
        """The claims with the text of the passage each one cites."""
        ids = sorted({claim.chunk_id for claim in claims if claim.chunk_id is not None})
        if not ids:
            return claims
        statement = text(
            "SELECT id::text, content FROM document_chunks WHERE id IN :ids"
        ).bindparams(bindparam("ids", expanding=True))
        async with self.engine.connect() as connection:
            rows = (await connection.execute(statement, {"ids": [UUID(i) for i in ids]})).all()
        content = {str(row[0]): str(row[1]) for row in rows}
        return tuple(
            claim if claim.chunk_id is None else replace(claim, passage=content.get(claim.chunk_id))
            for claim in claims
        )

    async def _products(self, ranking: tuple[RankedOffer, ...]) -> tuple[str, ...]:
        """The seed product key of each ranked offer, in rank order."""
        if not ranking:
            return ()
        statement = text(
            "SELECT q.id::text, p.key FROM quotes q "
            "JOIN product_versions v ON v.id = q.product_version_id "
            "JOIN loan_products p ON p.id = v.product_id WHERE q.id IN :ids"
        ).bindparams(bindparam("ids", expanding=True))
        async with self.engine.connect() as connection:
            rows = (
                await connection.execute(statement, {"ids": [UUID(o.quote_id) for o in ranking]})
            ).all()
        keys = {str(row[0]): str(row[1]) for row in rows}
        return tuple(keys.get(offer.quote_id, "") for offer in ranking)

    async def add_passages(self, additions: Mapping[str, Sequence[str]]) -> None:
        """Add passages to the end of the terms document of products, by product key.

        A product has one document of each kind, so a passage joins the terms document as a
        section of its own (under ``PASSAGE_HEADING``). The document is stored again with the
        passage, and its chunks go through the same chunking and embedding the seed does, so a
        search can return the passage. The chunks the document had are left as they were. Call
        it once for a database as seeded.
        """
        known = {product.rules.product_key for product in self.catalog.products}
        unknown = sorted(set(additions) - known)
        if unknown:
            raise ValueError(f"{unknown[0]!r} is not a seed product")
        products: list[CatalogProduct] = []
        updates: list[dict[str, Any]] = []
        for product in self.catalog.products:
            passages = additions.get(product.rules.product_key, ())
            if not passages:
                products.append(product)
                continue
            documents: list[CatalogDocument] = []
            for document in product.documents:
                if document.kind != _EXTENDED_KIND:
                    documents.append(document)
                    continue
                longer = _with_sections(document, passages)
                documents.append(longer)
                updates.append(
                    {
                        "id": document_id(
                            product.rules.product_key, product.rules.version, document.kind
                        ),
                        "body": longer.body,
                        "content_hash": longer.content_hash,
                    }
                )
            products.append(replace(product, documents=tuple(documents)))
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "UPDATE product_documents SET body = :body, content_hash = :content_hash "
                    "WHERE id = :id"
                ),
                updates,
            )
        await ingest_chunks(
            self.engine, replace(self.catalog, products=tuple(products)), self._embedder
        )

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
            fact_claims=facts.fact_claims,
        )

    async def _spend(self, run_id: str) -> tuple[int, int, int]:
        """The calls and tokens the log holds for a run. A stack that logs in another database
        keeps no run on its rows, so it counts none."""
        statement = text(
            "SELECT count(*), coalesce(sum(input_tokens), 0), coalesce(sum(output_tokens), 0) "
            "FROM llm_calls WHERE run_id = :id AND error_code IS DISTINCT FROM :refused"
        )
        async with self._log_engine.connect() as connection:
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
        if self._log_engine is not self.engine:
            await self._log_engine.dispose()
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
    explainer: ExplainerFactory,
    calls: LlmCallLog,
    budget: CallBudget | None,
) -> tuple[FastAPI, InProcessRunExecutor, httpx.AsyncClient, LLMProvider]:
    simulator = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_simulator({})), base_url="http://partner-sim"
    )
    gateway = HttpPartnerGateway(settings, client=simulator)
    repository = SqlRunRepository(engine)
    bus = InProcessEventBus()
    clock = SystemClock()
    guard = SpendGuard(
        provider,
        calls,
        clock,
        call_cap=settings.llm_daily_call_cap,
        token_cap=settings.llm_daily_token_cap,
        provider_name=provider_name,
        metered=live,
    )
    # The budget is asked first, so a call the run did not agree to is neither sent nor logged.
    # A request that has a recording is answered from it, before the budget and the guard.
    llm: LLMProvider = (
        guard if budget is None and not provider.fills else Budgeted(guard, budget, provider)
    )
    provider.attach(budget)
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
                explainer=explainer(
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
    return app, executor, simulator, llm


@asynccontextmanager
async def open(
    mode: Mode,
    *,
    cassettes: Path | None = None,
    provider: MissTracker | None = None,
    settings: Settings | None = None,
    database: str = EVAL_DATABASE,
    rebuild: bool = False,
    wait_s: float | None = None,
    explainer: ExplainerFactory = Explainer,
    budget: CallBudget | None = None,
    log_in: str | None = None,
    quota: Sequence[str] | None = None,
) -> AsyncIterator[EvalStack]:
    """The stack for ``mode``, over ``database`` (the eval database unless a test names one).

    With ``rebuild`` the database is dropped first and made again, so nothing an earlier pass
    stored is left in it; the normal eval database is never rebuilt.

    Offline builds only retrieval; replay and live also build the whole request path, with the
    model from ``provider`` or else from ``providers.build`` over ``cassettes``, and closing the
    stack closes it. A live pass (and a fill pass, which answers a request that has a recording
    from it before anything else) is metered against the daily cap, counted over every database
    that shares it (``quota`` names them; the application's and both eval databases by default),
    and held to ``budget`` when one is given. Its calls are logged by ``log_database``: in the
    normal eval database when ``database`` is rebuilt, so a rebuild loses no record of the day's
    calls (``log_in`` names another eval database). ``explainer`` makes the explainer of the
    matching pipeline; the default is the production one. Raises ``StackUnavailable`` for a
    database or an embedding model that cannot be used.
    """
    if rebuild and database == EVAL_DATABASE:
        raise ValueError("the normal eval database cannot be rebuilt")
    base = settings or Settings()
    if rebuild:
        database_url(base.database_url, database)
        await _drop_database(base.database_url, database)
    url = await prepare_database(base.database_url, database)
    settings = base.model_copy(update={"database_url": url, **_NO_RATE_LIMITS})
    engine = create_engine(settings)
    log_name = log_database(mode, database, log_in)
    log_engine: AsyncEngine | None = None
    if log_name != database:
        try:
            log_url = await prepare_database(base.database_url, log_name)
        except BaseException:
            await engine.dispose()
            raise
        log_engine = create_engine(base.model_copy(update={"database_url": log_url}))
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
        guarded: LLMProvider | None = None
        if mode != "offline":
            if provider is not None:
                model = provider
            else:
                if cassettes is None:
                    raise ValueError("a replay or live stack needs a folder of recordings")
                model = providers.build(mode, cassettes, settings=settings)
            app, executor, simulator, guarded = _wired(
                settings,
                engine,
                retriever,
                embedder,
                model,
                live=_calls_the_service(mode),
                provider_name=_LIVE_PROVIDER if _calls_the_service(mode) else mode,
                explainer=explainer,
                calls=(
                    _daily_log(
                        SqlLlmCallLog(log_engine or engine),
                        base,
                        log_name,
                        quota,
                        unlinked=log_name != database,
                    )
                    if _calls_the_service(mode)
                    else SqlLlmCallLog(log_engine or engine)
                ),
                budget=budget if _calls_the_service(mode) else None,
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
            embedder=embedder,
            closers=closers,
            llm=guarded,
            log_engine=log_engine,
        )
        yield stack
    finally:
        try:
            if stack is not None:
                await stack.aclose()
            else:
                if model is not None:
                    await model.aclose()
                if log_engine is not None:
                    await log_engine.dispose()
                await engine.dispose()
        finally:
            structlog.configure(**logging_before)


class _Metered:
    """A model behind the daily cap whose requests are noted by the scope they were made in."""

    def __init__(
        self, tracker: MissTracker, guard: SpendGuard, budget: CallBudget | None = None
    ) -> None:
        self._tracker = tracker
        self._guard = guard
        self._budget = budget
        tracker.attach(budget)

    def enter(self, scope: str) -> None:
        self._tracker.enter(scope)

    def missed(self, scope: str) -> bool:
        return self._tracker.missed(scope)

    async def reserve(self, calls: int = 1) -> None:
        await self._tracker.reserve(calls)

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        # Asked first, so a call the run did not agree to is neither sent nor logged, and a
        # request that has a recording is answered from it without either.
        return await answered(self._tracker, self._budget, request, self._guard)


@asynccontextmanager
async def metered(
    mode: Mode,
    tracker: MissTracker,
    *,
    settings: Settings | None = None,
    database: str = EVAL_DATABASE,
    budget: CallBudget | None = None,
    quota: Sequence[str] | None = None,
) -> AsyncIterator[Scoped]:
    """The model for a suite that does not run whole requests.

    Replay hands ``tracker`` back as it is. A live pass puts it behind the daily cap, counted
    over every database that shares it (``quota``), and held to ``budget`` when one is given,
    with every call logged in ``database``, which is created and migrated when missing. A fill
    pass is a live one that answers a request which has a recording from it, ahead of the budget,
    the cap and the log. Offline has no model. Raises ``StackUnavailable`` when the database
    cannot be reached.
    """
    if mode == "offline":
        raise providers.ModeNotSupported(providers.NEEDS_MODEL)
    if mode == "replay":
        yield tracker
        return
    base = settings or Settings()
    url = await prepare_database(base.database_url, database)
    engine = create_engine(base.model_copy(update={"database_url": url}))
    try:
        yield _Metered(
            tracker,
            SpendGuard(
                tracker,
                # No run of these suites is stored, so a row naming one would be refused.
                _daily_log(SqlLlmCallLog(engine), base, database, quota, unlinked=True),
                SystemClock(),
                call_cap=base.llm_daily_call_cap,
                token_cap=base.llm_daily_token_cap,
                provider_name=_LIVE_PROVIDER,
                metered=True,
            ),
            budget,
        )
    finally:
        await engine.dispose()
