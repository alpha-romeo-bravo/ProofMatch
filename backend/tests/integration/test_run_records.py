"""Quote, ranking, exclusion and partner call rows are written with their events."""

import uuid
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.application.events import SCHEMA_VERSION
from proofmatch.application.ports import (
    ClaimRecord,
    ExclusionRecord,
    NewEvent,
    PartnerCallRecord,
    QuoteRecord,
    RankingRecord,
    RunRecords,
)
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.loan_math import price_loan
from proofmatch.domain.run_state import RunStatus
from proofmatch.seed.generator import generate_catalog
from proofmatch.seed.loader import load_catalog

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

INTENT = Intent(
    amount_cents=800_000,
    purpose=Purpose.DEBT_CONSOLIDATION,
    credit_band=CreditBand.FAIR,
    annual_income_cents=4_800_000,
    employment=Employment.EMPLOYED,
    state="TX",
    monthly_debt_cents=30_000,
    current_debt_apr=Decimal("22.5"),
)


@pytest.fixture
async def repository(migrated_engine: AsyncEngine, db_session: AsyncSession) -> SqlRunRepository:
    # ``db_session`` empties every table after the test.
    await load_catalog(migrated_engine, generate_catalog())
    return SqlRunRepository(migrated_engine)


async def _new_run(repository: SqlRunRepository, intent: Intent | None = None) -> uuid.UUID:
    session_id = uuid.uuid4()
    await repository.ensure_session(session_id)
    return (await repository.create_run(session_id, "key-00001", "h" * 64, intent)).run.run_id


def _status(status: RunStatus) -> NewEvent:
    return NewEvent("run.status", {"status": status.value})


async def _count(engine: AsyncEngine, table: str) -> int:
    async with engine.connect() as connection:
        return int((await connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one())  # noqa: S608


async def test_a_posted_intent_is_stored_and_a_message_run_has_none(
    repository: SqlRunRepository,
) -> None:
    posted = await _new_run(repository, INTENT)
    assert await repository.stored_intent(posted) == INTENT
    session_id = uuid.uuid4()
    await repository.ensure_session(session_id)
    message_run = (await repository.create_run(session_id, "key-00002", "h" * 64)).run.run_id
    assert await repository.stored_intent(message_run) is None


async def test_parsing_records_set_catalog_version_and_intent(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository)
    await repository.apply(
        run_id,
        RunStatus.RECEIVED,
        RunStatus.PARSING,
        [_status(RunStatus.PARSING)],
        records=RunRecords(catalog_version="abc123def456", intent=INTENT),
    )
    async with migrated_engine.connect() as connection:
        row = (
            await connection.execute(
                text("SELECT catalog_version, intent FROM runs WHERE id = :id"), {"id": run_id}
            )
        ).one()
    assert row.catalog_version == "abc123def456"
    assert row.intent["amount_cents"] == 800_000
    assert row.intent["current_debt_apr"] == "22.5"
    assert await repository.stored_intent(run_id) == INTENT


async def test_exclusions_calls_quotes_and_rankings_are_written_with_their_events(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> None:
    catalog = await SqlCatalogRepository(migrated_engine).current_products()
    partners = await SqlCatalogRepository(migrated_engine).partners()
    version_a, version_b = catalog[0], catalog[1]
    partner = next(p for p in partners if p.key == version_a.partner_key)
    run_id = await _new_run(repository)
    await repository.apply(
        run_id, RunStatus.RECEIVED, RunStatus.PARSING, [_status(RunStatus.PARSING)]
    )
    await repository.apply(
        run_id,
        RunStatus.PARSING,
        RunStatus.QUOTING,
        [_status(RunStatus.QUOTING)],
        records=RunRecords(
            exclusions=[ExclusionRecord(version_b.product_version_id, ("state", "amount"))]
        ),
    )
    await repository.append_events(
        run_id,
        RunStatus.QUOTING,
        [
            NewEvent(
                "partner.responded",
                {"partner_key": partner.key, "display_name": partner.name, "latency_ms": 12},
            )
        ],
        records=RunRecords(
            partner_calls=[PartnerCallRecord(partner.partner_id, "responded", 12, 1, None)]
        ),
    )
    figures = price_loan(800_000, Decimal("12"), Decimal("3"), 36)
    quote_id = uuid.uuid4()
    await repository.apply(
        run_id,
        RunStatus.QUOTING,
        RunStatus.RANKING,
        [_status(RunStatus.RANKING)],
        records=RunRecords(
            quotes=[
                QuoteRecord(
                    quote_id=quote_id,
                    partner_id=partner.partner_id,
                    product_version_id=version_a.product_version_id,
                    figures=figures,
                    prepayment_penalty=False,
                    late_fee_cents=2500,
                    match_status="likely",
                    sponsored=True,
                    raw={"product_key": version_a.product_key, "interest_rate": "12"},
                )
            ],
            rankings=[
                RankingRecord(
                    quote_id,
                    1,
                    Decimal("0.9123"),
                    {"cost": Decimal("1.0000"), "certainty": Decimal("1.0000")},
                    "ranker.v1",
                )
            ],
        ),
    )
    async with migrated_engine.connect() as connection:
        exclusion = (await connection.execute(text("SELECT * FROM exclusions"))).one()
        call = (await connection.execute(text("SELECT * FROM partner_calls"))).one()
        quote = (await connection.execute(text("SELECT * FROM quotes"))).one()
        ranking = (await connection.execute(text("SELECT * FROM rankings"))).one()
    assert exclusion.run_id == run_id
    assert sorted(exclusion.reason_codes) == ["amount", "state"]
    assert (call.outcome, call.latency_ms, call.attempts, call.error_code) == (
        "responded",
        12,
        1,
        None,
    )
    assert quote.id == quote_id
    assert quote.monthly_payment_cents == figures.monthly_payment_cents
    assert quote.total_cost_cents == figures.total_cost_cents
    assert quote.apr == figures.apr
    assert quote.sponsored is True
    assert quote.raw == {"product_key": version_a.product_key, "interest_rate": "12"}
    assert (ranking.quote_id, ranking.rank, ranking.score, ranking.ranker_version) == (
        quote_id,
        1,
        Decimal("0.9123"),
        "ranker.v1",
    )
    assert ranking.components == {"cost": "1.0000", "certainty": "1.0000"}
    events = await repository.events_after(run_id, 0)
    assert [e.seq for e in events] == [1, 2, 3, 4, 5]
    assert all(e.schema_version == SCHEMA_VERSION for e in events)


async def test_a_failing_record_rolls_back_the_events_and_the_status(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> None:
    run_id = await _new_run(repository)
    await repository.apply(
        run_id, RunStatus.RECEIVED, RunStatus.PARSING, [_status(RunStatus.PARSING)]
    )
    unknown_quote = uuid.uuid4()
    with pytest.raises(IntegrityError):
        await repository.apply(
            run_id,
            RunStatus.PARSING,
            RunStatus.QUOTING,
            [_status(RunStatus.QUOTING)],
            records=RunRecords(
                rankings=[RankingRecord(unknown_quote, 1, Decimal("0.5"), {}, "ranker.v1")]
            ),
        )
    assert [e.seq for e in await repository.events_after(run_id, 0)] == [1, 2]
    assert await _count(migrated_engine, "rankings") == 0
    async with migrated_engine.connect() as connection:
        status = (
            await connection.execute(text("SELECT status FROM runs WHERE id = :id"), {"id": run_id})
        ).scalar_one()
    assert status == "PARSING"


VERIFIER_VERSION = "verifier.v1"


async def _run_with_quote(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> tuple[uuid.UUID, uuid.UUID]:
    """A run in ``EXPLAINING`` with one quote; returns the run and the quote."""
    catalog = SqlCatalogRepository(migrated_engine)
    product = (await catalog.current_products())[0]
    partner = next(p for p in await catalog.partners() if p.key == product.partner_key)
    run_id = await _new_run(repository)
    quote_id = uuid.uuid4()
    await repository.apply(
        run_id, RunStatus.RECEIVED, RunStatus.PARSING, [_status(RunStatus.PARSING)]
    )
    await repository.apply(
        run_id, RunStatus.PARSING, RunStatus.QUOTING, [_status(RunStatus.QUOTING)]
    )
    await repository.apply(
        run_id,
        RunStatus.QUOTING,
        RunStatus.RANKING,
        [_status(RunStatus.RANKING)],
        records=RunRecords(
            quotes=[
                QuoteRecord(
                    quote_id=quote_id,
                    partner_id=partner.partner_id,
                    product_version_id=product.product_version_id,
                    figures=price_loan(800_000, Decimal("12"), Decimal("3"), 36),
                    prepayment_penalty=False,
                    late_fee_cents=2500,
                    match_status="likely",
                    sponsored=False,
                    raw={},
                )
            ]
        ),
    )
    await repository.apply(
        run_id,
        RunStatus.RANKING,
        RunStatus.EXPLAINING,
        [_status(RunStatus.EXPLAINING)],
        records=RunRecords(prompt_version="extract.v1+explain.v1+judge.v1"),
    )
    return run_id, quote_id


def _verified(quote_id: uuid.UUID, ordinal: int, **overrides: Any) -> ClaimRecord:
    values: dict[str, Any] = {
        "claim_id": uuid.uuid4(),
        "quote_id": quote_id,
        "ordinal": ordinal,
        "kind": "fact",
        "verdict": "verified",
        "text": "The APR is 15.61%.",
        "field_ref": "quote.apr",
        "chunk_id": None,
        "evidence_start": None,
        "evidence_end": None,
        "block_reason": None,
        "verifier_version": VERIFIER_VERSION,
    }
    values.update(overrides)
    return ClaimRecord(**values)


def _blocked(quote_id: uuid.UUID, ordinal: int, **overrides: Any) -> ClaimRecord:
    values: dict[str, Any] = {
        "kind": "term",
        "verdict": "blocked",
        "text": None,
        "field_ref": None,
        "block_reason": "not_grounded",
    }
    values.update(overrides)
    return _verified(quote_id, ordinal, **values)


async def test_claims_and_the_prompt_version_are_written_with_their_events(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> None:
    run_id, quote_id = await _run_with_quote(repository, migrated_engine)
    fact = _verified(quote_id, 0)
    blocked = _blocked(quote_id, 1)
    blocked_event = NewEvent(
        "claim.blocked", {"quote_id": str(quote_id), "kind": "term", "reason": "not_grounded"}
    )
    await repository.apply(
        run_id,
        RunStatus.EXPLAINING,
        RunStatus.COMPLETED_DEGRADED,
        [blocked_event],
        degraded_reasons=["judge_unavailable"],
        records=RunRecords(claims=[fact, blocked]),
    )
    async with migrated_engine.connect() as connection:
        rows = (await connection.execute(text("SELECT * FROM claims ORDER BY ordinal"))).all()
        prompt_version = (
            await connection.execute(
                text("SELECT prompt_version FROM runs WHERE id = :id"), {"id": run_id}
            )
        ).scalar_one()
    assert prompt_version == "extract.v1+explain.v1+judge.v1"
    assert [(r.id, r.run_id, r.quote_id, r.ordinal) for r in rows] == [
        (fact.claim_id, run_id, quote_id, 0),
        (blocked.claim_id, run_id, quote_id, 1),
    ]
    assert (rows[0].kind, rows[0].verdict, rows[0].text, rows[0].field_ref) == (
        "fact",
        "verified",
        "The APR is 15.61%.",
        "quote.apr",
    )
    assert rows[0].verifier_version == VERIFIER_VERSION
    assert rows[0].block_reason is None
    assert (rows[1].kind, rows[1].verdict, rows[1].text, rows[1].block_reason) == (
        "term",
        "blocked",
        None,
        "not_grounded",
    )
    assert rows[1].created_at is not None
    assert [e.type for e in await repository.events_after(run_id, 0)][-1] == "claim.blocked"


async def test_a_term_claim_keeps_its_evidence_span(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> None:
    run_id, quote_id = await _run_with_quote(repository, migrated_engine)
    async with migrated_engine.begin() as connection:
        document_id = (
            await connection.execute(text("SELECT id FROM product_documents LIMIT 1"))
        ).scalar_one()
        version_id = (
            await connection.execute(text("SELECT id FROM product_versions LIMIT 1"))
        ).scalar_one()
        chunk_id = uuid.uuid4()
        await connection.execute(
            text(
                "INSERT INTO document_chunks (id, document_id, product_version_id, ordinal, "
                "content, char_start, char_end, content_hash, embedding, embedding_model) "
                "VALUES (:id, :document, :version, 0, 'Late fees apply.', 0, 16, 'h', "
                "array_fill(0.0::real, ARRAY[384])::vector, 'm')"
            ),
            {"id": chunk_id, "document": document_id, "version": version_id},
        )
    term = _verified(
        quote_id,
        0,
        kind="term",
        text="Late fees apply.",
        field_ref=None,
        chunk_id=chunk_id,
        evidence_start=0,
        evidence_end=16,
    )
    await repository.append_events(
        run_id,
        RunStatus.EXPLAINING,
        [_status(RunStatus.EXPLAINING)],
        records=RunRecords(claims=[term]),
    )
    async with migrated_engine.connect() as connection:
        row = (await connection.execute(text("SELECT * FROM claims"))).one()
    assert (row.chunk_id, row.evidence_start, row.evidence_end) == (chunk_id, 0, 16)


@pytest.mark.parametrize(
    "bad",
    [
        {"text": None},
        {"block_reason": "not_grounded"},
        {"kind": "summary"},
        {"verdict": "maybe"},
    ],
    ids=["no_text", "reason_on_verified", "unknown_kind", "unknown_verdict"],
)
async def test_the_claims_table_refuses_inconsistent_rows(
    repository: SqlRunRepository, migrated_engine: AsyncEngine, bad: dict[str, Any]
) -> None:
    run_id, quote_id = await _run_with_quote(repository, migrated_engine)
    with pytest.raises(IntegrityError):
        await repository.append_events(
            run_id,
            RunStatus.EXPLAINING,
            [_status(RunStatus.EXPLAINING)],
            records=RunRecords(claims=[_verified(quote_id, 0, **bad)]),
        )
    assert await _count(migrated_engine, "claims") == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"text": "a statement that must never be stored"},
        {"block_reason": None},
        {"block_reason": "because"},
    ],
    ids=["text_on_blocked", "no_reason", "unknown_reason"],
)
async def test_a_blocked_claim_cannot_store_text_or_lack_a_reason(
    repository: SqlRunRepository, migrated_engine: AsyncEngine, bad: dict[str, Any]
) -> None:
    run_id, quote_id = await _run_with_quote(repository, migrated_engine)
    with pytest.raises(IntegrityError):
        await repository.append_events(
            run_id,
            RunStatus.EXPLAINING,
            [_status(RunStatus.EXPLAINING)],
            records=RunRecords(claims=[_blocked(quote_id, 0, **bad)]),
        )
    assert await _count(migrated_engine, "claims") == 0


async def test_a_claim_of_an_unknown_quote_rolls_back_its_events(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> None:
    run_id, _quote_id = await _run_with_quote(repository, migrated_engine)
    before = len(await repository.events_after(run_id, 0))
    with pytest.raises(IntegrityError):
        await repository.append_events(
            run_id,
            RunStatus.EXPLAINING,
            [_status(RunStatus.EXPLAINING)],
            records=RunRecords(claims=[_verified(uuid.uuid4(), 0)]),
        )
    assert len(await repository.events_after(run_id, 0)) == before


async def test_claims_are_removed_with_their_run(
    repository: SqlRunRepository, migrated_engine: AsyncEngine
) -> None:
    run_id, quote_id = await _run_with_quote(repository, migrated_engine)
    await repository.append_events(
        run_id,
        RunStatus.EXPLAINING,
        [_status(RunStatus.EXPLAINING)],
        records=RunRecords(claims=[_verified(quote_id, 0)]),
    )
    async with migrated_engine.begin() as connection:
        await connection.execute(text("DELETE FROM runs WHERE id = :id"), {"id": run_id})
    assert await _count(migrated_engine, "claims") == 0
