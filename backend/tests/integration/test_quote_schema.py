"""The quote tables: constraints, cascades and the migration round trip."""

import uuid
from collections.abc import Callable
from typing import Any

import pytest
from alembic import command
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

QUOTE_TABLES = ("partner_calls", "quotes", "rankings", "exclusions")

_VERSION_SQL = (
    "INSERT INTO product_versions (product_id, version, min_amount_cents, max_amount_cents, "
    "terms_months, min_credit_band, min_annual_income_cents, max_dti, allowed_states, "
    "allowed_purposes, allowed_employment, rate_min, rate_max, fee_pct_min, fee_pct_max, "
    "prepayment_penalty, late_fee_cents, sponsored) VALUES (:p, 1, 100000, 5000000, '{36}', "
    "'fair', 0, 0.43, '{CA}', '{other}', '{employed}', 5, 10, 0, 2, false, 0, false) "
    "RETURNING id"
)
_QUOTE_SQL = (
    "INSERT INTO quotes (run_id, partner_id, product_version_id, amount_cents, term_months, "
    "interest_rate, apr, monthly_payment_cents, total_cost_cents, fee_cents, "
    "net_received_cents, prepayment_penalty, late_fee_cents, match_status, sponsored, raw) "
    "VALUES (:run, :partner, :version, 1000000, 36, 7.5, 8.123, 31100, 119600, 20000, "
    "980000, false, 0, :status, false, CAST(:raw AS jsonb)) RETURNING id"
)
_RANKING_SQL = (
    "INSERT INTO rankings (quote_id, run_id, rank, score, components, ranker_version) "
    "VALUES (:q, :r, :rank, 0.8123, CAST(:components AS jsonb), 'ranker.v1')"
)


async def _scalar(session: AsyncSession, sql: str, **params: Any) -> uuid.UUID:
    return (await session.execute(text(sql), params)).scalar_one()  # type: ignore[no-any-return]


async def _graph(session: AsyncSession) -> dict[str, uuid.UUID]:
    """A session, run, partner and product version to hang quote rows on."""
    ids: dict[str, uuid.UUID] = {}
    ids["session"] = await _scalar(session, "INSERT INTO sessions DEFAULT VALUES RETURNING id")
    ids["run"] = await _scalar(
        session,
        "INSERT INTO runs (session_id, status, idempotency_key, request_hash) "
        "VALUES (:s, 'RECEIVED', 'k', 'h') RETURNING id",
        s=ids["session"],
    )
    ids["partner"] = await _scalar(
        session, "INSERT INTO partners (key, name) VALUES ('p', 'P') RETURNING id"
    )
    ids["product"] = await _scalar(
        session,
        "INSERT INTO loan_products (partner_id, key, name) VALUES (:p, 'prod', 'Prod') "
        "RETURNING id",
        p=ids["partner"],
    )
    ids["version"] = await _scalar(session, _VERSION_SQL, p=ids["product"])
    return ids


async def _quote(
    session: AsyncSession, ids: dict[str, uuid.UUID], status: str = "likely"
) -> uuid.UUID:
    return await _scalar(
        session,
        _QUOTE_SQL,
        run=ids["run"],
        partner=ids["partner"],
        version=ids["version"],
        status=status,
        raw='{"decision": "quoted"}',
    )


async def test_rows_cascade_when_the_run_is_deleted(db_session: AsyncSession) -> None:
    ids = await _graph(db_session)
    quote_id = await _quote(db_session, ids)
    await db_session.execute(
        text(_RANKING_SQL),
        {"q": quote_id, "r": ids["run"], "rank": 1, "components": '{"cost": "0.9"}'},
    )
    await db_session.execute(
        text(
            "INSERT INTO partner_calls (run_id, partner_id, outcome, latency_ms, attempts) "
            "VALUES (:r, :p, 'responded', 120, 1)"
        ),
        {"r": ids["run"], "p": ids["partner"]},
    )
    await db_session.execute(
        text(
            "INSERT INTO exclusions (run_id, product_version_id, reason_codes) "
            "VALUES (:r, :v, '{state,amount}')"
        ),
        {"r": ids["run"], "v": ids["version"]},
    )

    await db_session.execute(text("DELETE FROM runs WHERE id = :r"), {"r": ids["run"]})

    for table in QUOTE_TABLES:
        count = (await db_session.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()  # noqa: S608
        assert count == 0, table


async def test_ranks_are_unique_within_a_run(db_session: AsyncSession) -> None:
    ids = await _graph(db_session)
    first = await _quote(db_session, ids)
    second = await _quote(db_session, ids)
    params = {"r": ids["run"], "rank": 1, "components": "{}"}
    await db_session.execute(text(_RANKING_SQL), {"q": first, **params})
    with pytest.raises(IntegrityError):
        await db_session.execute(text(_RANKING_SQL), {"q": second, **params})


async def test_a_quote_has_at_most_one_ranking(db_session: AsyncSession) -> None:
    ids = await _graph(db_session)
    quote_id = await _quote(db_session, ids)
    await db_session.execute(
        text(_RANKING_SQL), {"q": quote_id, "r": ids["run"], "rank": 1, "components": "{}"}
    )
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(_RANKING_SQL), {"q": quote_id, "r": ids["run"], "rank": 2, "components": "{}"}
        )


async def test_unknown_match_status_is_rejected(db_session: AsyncSession) -> None:
    ids = await _graph(db_session)
    with pytest.raises(IntegrityError):
        await _quote(db_session, ids, status="certain")


async def test_unknown_call_outcome_is_rejected(db_session: AsyncSession) -> None:
    ids = await _graph(db_session)
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(
                "INSERT INTO partner_calls (run_id, partner_id, outcome, latency_ms, attempts) "
                "VALUES (:r, :p, 'exploded', 1, 1)"
            ),
            {"r": ids["run"], "p": ids["partner"]},
        )


@pytest.mark.parametrize(
    "outcome", ["responded", "timeout", "unavailable", "malformed_response", "circuit_open"]
)
async def test_known_call_outcomes_are_accepted(db_session: AsyncSession, outcome: str) -> None:
    ids = await _graph(db_session)
    await db_session.execute(
        text(
            "INSERT INTO partner_calls (run_id, partner_id, outcome, latency_ms, attempts) "
            "VALUES (:r, :p, :o, 1, 1)"
        ),
        {"r": ids["run"], "p": ids["partner"], "o": outcome},
    )


async def test_unknown_reason_code_is_rejected(db_session: AsyncSession) -> None:
    ids = await _graph(db_session)
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(
                "INSERT INTO exclusions (run_id, product_version_id, reason_codes) "
                "VALUES (:r, :v, '{state,whim}')"
            ),
            {"r": ids["run"], "v": ids["version"]},
        )


async def test_every_foreign_key_of_the_quote_tables_has_an_index(
    migrated_engine: AsyncEngine,
) -> None:
    """Each foreign key's columns lead at least one index on the same table."""
    query = text(
        """
        SELECT c.conrelid::regclass::text AS table_name, c.conname
        FROM pg_constraint c
        WHERE c.contype = 'f'
          AND c.conrelid::regclass::text = ANY(:tables)
          AND NOT EXISTS (
            SELECT 1 FROM pg_index i
            WHERE i.indrelid = c.conrelid
              AND (i.indkey::int2[])[0:cardinality(c.conkey) - 1] = c.conkey
          )
        """
    )
    async with migrated_engine.connect() as connection:
        rows = (await connection.execute(query, {"tables": list(QUOTE_TABLES)})).all()
    assert rows == []


async def test_every_foreign_key_cascades(migrated_engine: AsyncEngine) -> None:
    query = text(
        """
        SELECT conname FROM pg_constraint
        WHERE contype = 'f' AND conrelid::regclass::text = ANY(:tables) AND confdeltype <> 'c'
        """
    )
    async with migrated_engine.connect() as connection:
        rows = (await connection.execute(query, {"tables": list(QUOTE_TABLES)})).all()
    assert rows == []


async def test_quote_migration_round_trips(
    migrated_engine: AsyncEngine, run_alembic: Callable[..., Any]
) -> None:
    async def tables() -> set[str]:
        async with migrated_engine.connect() as connection:
            result = await connection.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            )
            return {row[0] for row in result}

    assert set(QUOTE_TABLES) <= await tables()

    await run_alembic(command.downgrade, "0003")
    assert not set(QUOTE_TABLES) & await tables()
    assert "product_versions" in await tables()

    await run_alembic(command.upgrade, "head")
    assert set(QUOTE_TABLES) <= await tables()
