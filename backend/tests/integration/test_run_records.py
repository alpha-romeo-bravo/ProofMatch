"""Quote, ranking, exclusion and partner call rows are written with their events."""

import uuid
from decimal import Decimal

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.application.events import SCHEMA_VERSION
from proofmatch.application.ports import (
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
