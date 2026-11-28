"""The ``llm_calls`` table and its SQL log: schema, constraints and spend totals."""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from alembic import command
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.llm_calls_repository import SqlLlmCallLog
from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application.ports import DailyCapReached, LlmCallRecord, LLMUnavailable
from proofmatch.application.spend import SpendGuard
from tests.fakes import ManualClock, make_llm_request

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

EXPECTED_COLUMNS = {
    "id": "uuid",
    "run_id": "uuid",
    "purpose": "text",
    "model": "text",
    "prompt_version": "text",
    "input_tokens": "integer",
    "output_tokens": "integer",
    "cache_read_tokens": "integer",
    "cache_write_tokens": "integer",
    "latency_ms": "integer",
    "stop_reason": "text",
    "cost_usd": "numeric",
    "error_code": "text",
    "provider": "text",
    "created_at": "timestamp with time zone",
}
#: Short fixed vocabularies, never free text: nothing here may hold a prompt or an answer.
SHORT_TEXT_COLUMNS = {
    "purpose",
    "model",
    "prompt_version",
    "stop_reason",
    "error_code",
    "provider",
}
DAY = datetime(2026, 3, 5, tzinfo=UTC)


def _call(**overrides: object) -> LlmCallRecord:
    values: dict[str, object] = {
        "purpose": "extract",
        "model": "fake",
        "prompt_version": "extract.v1",
        "input_tokens": 10,
        "output_tokens": 5,
        "latency_ms": 3,
        "stop_reason": "complete",
        "error_code": None,
        "provider": "fake",
        "run_id": None,
        "created_at": DAY + timedelta(hours=1),
    }
    values.update(overrides)
    return LlmCallRecord(**values)  # type: ignore[arg-type]


async def _rows(session: AsyncSession) -> list[dict[str, object]]:
    result = await session.execute(text("SELECT * FROM llm_calls ORDER BY created_at, id"))
    return [dict(row._mapping) for row in result]


async def _run_id(session: AsyncSession) -> uuid.UUID:
    session_id = (
        await session.execute(text("INSERT INTO sessions DEFAULT VALUES RETURNING id"))
    ).scalar_one()
    run = await session.execute(
        text(
            "INSERT INTO runs (session_id, status, idempotency_key, request_hash) "
            "VALUES (:s, 'RECEIVED', 'k', 'h') RETURNING id"
        ),
        {"s": session_id},
    )
    run_id: uuid.UUID = run.scalar_one()
    await session.commit()
    return run_id


async def test_the_table_has_exactly_the_agreed_columns_and_no_text_body(
    migrated_engine: AsyncEngine,
) -> None:
    async with migrated_engine.connect() as connection:
        result = await connection.execute(
            text(
                "SELECT column_name, data_type, character_maximum_length FROM "
                "information_schema.columns WHERE table_name = 'llm_calls'"
            )
        )
        columns = {row[0]: row[1] for row in result}

    assert columns == EXPECTED_COLUMNS
    assert {name for name, kind in columns.items() if kind == "text"} == SHORT_TEXT_COLUMNS
    assert not {"prompt", "response", "message", "content", "body", "payload"} & set(columns)


async def test_indexes_exist_on_run_and_time(migrated_engine: AsyncEngine) -> None:
    async with migrated_engine.connect() as connection:
        result = await connection.execute(
            text("SELECT indexname FROM pg_indexes WHERE tablename = 'llm_calls'")
        )
        names = {row[0] for row in result}

    assert {"ix_llm_calls_run_id", "ix_llm_calls_created_at"} <= names


async def test_a_purpose_outside_the_list_is_refused(db_session: AsyncSession) -> None:
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(
                "INSERT INTO llm_calls (purpose, model, prompt_version, latency_ms) "
                "VALUES ('chat', 'm', 'p.v1', 1)"
            )
        )


async def test_a_call_row_gets_defaults(db_session: AsyncSession) -> None:
    await db_session.execute(
        text(
            "INSERT INTO llm_calls (purpose, model, prompt_version, latency_ms) "
            "VALUES ('judge', 'm', 'judge.v1', 1)"
        )
    )
    [row] = await _rows(db_session)

    assert row["id"].version == 7  # type: ignore[attr-defined]
    assert row["input_tokens"] == 0
    assert row["output_tokens"] == 0
    assert row["cache_read_tokens"] == 0
    assert row["cache_write_tokens"] == 0
    assert row["cost_usd"] == 0
    assert row["run_id"] is None
    assert row["provider"] is None
    assert row["created_at"] is not None


async def test_rows_are_removed_with_their_run(db_session: AsyncSession) -> None:
    run_id = await _run_id(db_session)
    await db_session.execute(
        text(
            "INSERT INTO llm_calls (run_id, purpose, model, prompt_version, latency_ms) "
            "VALUES (:r, 'explain', 'm', 'explain.v1', 1)"
        ),
        {"r": run_id},
    )
    await db_session.commit()

    await db_session.execute(text("DELETE FROM runs WHERE id = :r"), {"r": run_id})
    await db_session.commit()

    assert await _rows(db_session) == []


async def test_record_writes_every_field(
    migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    run_id = await _run_id(db_session)
    log = SqlLlmCallLog(migrated_engine)

    await log.record(_call(run_id=run_id, error_code="truncated", stop_reason=None))

    [row] = await _rows(db_session)
    assert row["run_id"] == run_id
    assert (row["purpose"], row["model"], row["prompt_version"]) == (
        "extract",
        "fake",
        "extract.v1",
    )
    assert (row["input_tokens"], row["output_tokens"], row["latency_ms"]) == (10, 5, 3)
    assert row["stop_reason"] is None
    assert row["error_code"] == "truncated"
    assert row["provider"] == "fake"
    assert row["created_at"] == DAY + timedelta(hours=1)


async def test_totals_count_calls_and_tokens_since_the_start(
    migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    log = SqlLlmCallLog(migrated_engine)
    assert await log.totals_since(DAY, "fake") == (0, 0)

    await log.record(_call(created_at=DAY - timedelta(seconds=1), input_tokens=1000))
    await log.record(_call(created_at=DAY))
    await log.record(_call(created_at=DAY + timedelta(hours=5), input_tokens=20, output_tokens=2))
    await log.record(
        _call(error_code="unavailable", stop_reason=None, input_tokens=0, output_tokens=0)
    )

    assert await log.totals_since(DAY, "fake") == (3, 15 + 22 + 0)


async def test_refused_attempts_are_recorded_but_not_counted(
    migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    log = SqlLlmCallLog(migrated_engine)
    await log.record(_call())
    await log.record(
        _call(
            error_code="daily_cap_reached",
            stop_reason=None,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
        )
    )

    assert await log.totals_since(DAY, "fake") == (1, 15)
    assert len(await _rows(db_session)) == 2


async def test_totals_count_only_the_rows_of_the_provider_and_rows_of_unknown_origin(
    migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    log = SqlLlmCallLog(migrated_engine)
    for _ in range(3):
        await log.record(_call(provider="fake"))
    await log.record(_call(provider="gemini"))
    await db_session.execute(
        text(
            "INSERT INTO llm_calls (purpose, model, prompt_version, latency_ms, created_at) "
            "VALUES ('extract', 'old', 'extract.v1', 1, :at)"
        ),
        {"at": DAY + timedelta(hours=2)},
    )
    await db_session.commit()

    assert await log.totals_since(DAY, "gemini") == (2, 15)
    assert await log.totals_since(DAY, "fake") == (4, 45)


async def test_a_refused_row_is_not_counted_for_its_provider(
    migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    log = SqlLlmCallLog(migrated_engine)
    await log.record(_call(provider="gemini"))
    await log.record(
        _call(
            provider="gemini",
            error_code="daily_cap_reached",
            stop_reason=None,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
        )
    )

    assert await log.totals_since(DAY, "gemini") == (1, 15)


async def test_the_provider_column_is_added_and_dropped_by_its_migration(
    migrated_engine: AsyncEngine, run_alembic: Callable[..., Any]
) -> None:
    async def columns() -> set[str]:
        async with migrated_engine.connect() as connection:
            result = await connection.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'llm_calls'"
                )
            )
            return {row[0] for row in result}

    assert "provider" in await columns()

    await run_alembic(command.downgrade, "0009")
    assert "provider" not in await columns()

    await run_alembic(command.upgrade, "head")
    assert "provider" in await columns()


async def test_the_guard_writes_rows_for_success_and_failure(
    migrated_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    run_id = await _run_id(db_session)
    clock = ManualClock()
    log = SqlLlmCallLog(migrated_engine)
    healthy = SpendGuard(
        FakeLLMProvider({"extract": lambda _r: {"ok": 1}}),
        log,
        clock,
        call_cap=2,
        token_cap=1_000,
        provider_name="fake",
    )
    broken = SpendGuard(
        FakeLLMProvider({"extract": lambda _r: {"ok": 1}}, {"extract": "unavailable"}),
        log,
        clock,
        call_cap=5,
        token_cap=1_000,
        provider_name="fake",
    )

    await healthy.generate(make_llm_request(run_id=run_id))
    with pytest.raises(LLMUnavailable):
        await broken.generate(make_llm_request(run_id=run_id))
    with pytest.raises(DailyCapReached):
        await healthy.generate(make_llm_request(run_id=run_id))

    rows = await _rows(db_session)
    assert [(r["error_code"], r["stop_reason"]) for r in rows] == [
        (None, "complete"),
        ("unavailable", None),
        ("daily_cap_reached", None),
    ]
    assert {r["run_id"] for r in rows} == {run_id}
    assert {r["model"] for r in rows} == {"fake", "test-model"}
    assert {r["provider"] for r in rows} == {"fake"}
    assert all(r["prompt_version"] == "extract.v1" for r in rows)
