"""The follow-up tables: what the database refuses, whatever the application does."""

import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

COLUMNS = {
    "id": "uuid",
    "run_id": "uuid",
    "idempotency_key": "text",
    "request_hash": "text",
    "question_redacted": "text",
    "redaction_summary": "jsonb",
    "status": "text",
    "reason": "text",
    "answer": "jsonb",
    "tool_trace": "jsonb",
    "prompt_version": "text",
    "created_at": "timestamp with time zone",
    "completed_at": "timestamp with time zone",
}
EMPTY_ANSWER = '{"claims": [], "removed": 0}'


async def make_run(session: AsyncSession) -> uuid.UUID:
    session_id = (
        await session.execute(text("INSERT INTO sessions DEFAULT VALUES RETURNING id"))
    ).scalar_one()
    created = await session.execute(
        text(
            "INSERT INTO runs (session_id, status, idempotency_key, request_hash) "
            "VALUES (:s, 'COMPLETED', 'k', 'h') RETURNING id"
        ),
        {"s": session_id},
    )
    run_id: uuid.UUID = created.scalar_one()
    return run_id


async def put(session: AsyncSession, run_id: uuid.UUID, **values: Any) -> None:
    row: dict[str, Any] = {
        "run": run_id,
        "key": f"key-{uuid.uuid4().hex}",
        "status": "answered",
        "reason": None,
        "answer": EMPTY_ANSWER,
        "done": True,
    }
    row.update(values)
    await session.execute(
        text(
            "INSERT INTO follow_ups (run_id, idempotency_key, request_hash, question_redacted, "
            "status, reason, answer, tool_trace, prompt_version, completed_at) "
            "VALUES (:run, :key, 'h', 'q', :status, :reason, CAST(:answer AS jsonb), "
            "CAST('[]' AS jsonb), 'v', CASE WHEN :done THEN now() END)"
        ),
        row,
    )


async def test_the_table_has_exactly_the_agreed_columns(db_session: AsyncSession) -> None:
    result = await db_session.execute(
        text(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = 'follow_ups'"
        )
    )

    assert {row[0]: row[1] for row in result} == COLUMNS


async def test_an_id_and_a_creation_time_are_filled_in(db_session: AsyncSession) -> None:
    run_id = await make_run(db_session)
    await put(db_session, run_id)

    row = (await db_session.execute(text("SELECT id, created_at FROM follow_ups"))).one()

    assert isinstance(row.id, uuid.UUID)
    assert row.id.version == 7
    assert row.created_at is not None


@pytest.mark.parametrize(
    "values",
    [
        {"status": "done"},
        {"status": "answered", "answer": None},
        {"status": "pending", "done": True, "answer": None},
        {"status": "not_found", "done": False},
        {"status": "unverified", "reason": "made_up"},
        {"status": "not_found", "reason": "deadline"},
    ],
)
async def test_the_database_refuses_inconsistent_rows(
    db_session: AsyncSession, values: dict[str, Any]
) -> None:
    run_id = await make_run(db_session)

    with pytest.raises(IntegrityError):
        await put(db_session, run_id, **values)


async def test_every_reason_of_an_unverified_question_is_accepted(
    db_session: AsyncSession,
) -> None:
    run_id = await make_run(db_session)

    for reason in (
        "turn_limit",
        "deadline",
        "token_cap",
        "invalid_action",
        "all_blocked",
        "model_unavailable",
        "judge_unavailable",
        "daily_cap_reached",
    ):
        await put(db_session, run_id, status="unverified", reason=reason)


async def test_a_key_is_used_once_for_a_run_but_may_repeat_across_runs(
    db_session: AsyncSession,
) -> None:
    first, second = await make_run(db_session), await make_run(db_session)
    await put(db_session, first, key="shared-key-001")
    await put(db_session, second, key="shared-key-001")

    with pytest.raises(IntegrityError):
        await put(db_session, first, key="shared-key-001")


async def test_a_run_has_at_most_one_pending_question(db_session: AsyncSession) -> None:
    run_id = await make_run(db_session)
    other = await make_run(db_session)
    await put(db_session, run_id, status="pending", answer=None, done=False)
    await put(db_session, other, status="pending", answer=None, done=False)
    await put(db_session, run_id)

    with pytest.raises(IntegrityError):
        await put(db_session, run_id, status="pending", answer=None, done=False)


async def test_questions_go_with_their_run(db_session: AsyncSession) -> None:
    run_id = await make_run(db_session)
    await put(db_session, run_id)

    await db_session.execute(text("DELETE FROM runs WHERE id = :id"), {"id": run_id})

    assert (await db_session.execute(text("SELECT count(*) FROM follow_ups"))).scalar_one() == 0


async def test_follow_up_claims_go_with_their_question_and_run_claims_stay_without_one(
    db_session: AsyncSession,
) -> None:
    run_id = await make_run(db_session)
    await put(db_session, run_id)
    follow_up = (await db_session.execute(text("SELECT id FROM follow_ups"))).scalar_one()
    quote = await _quote(db_session, run_id)
    for follow_up_id in (follow_up, None):
        await db_session.execute(
            text(
                "INSERT INTO claims (id, run_id, quote_id, ordinal, kind, text, verdict, "
                "verifier_version, follow_up_id) VALUES (:id, :run, :quote, 0, 'fact', 't', "
                "'verified', 'v', :follow)"
            ),
            {"id": uuid.uuid4(), "run": run_id, "quote": quote, "follow": follow_up_id},
        )

    await db_session.execute(text("DELETE FROM follow_ups"))

    left = (await db_session.execute(text("SELECT follow_up_id FROM claims"))).all()
    assert [row.follow_up_id for row in left] == [None]


async def test_a_simulation_belongs_only_to_a_simulation_claim(db_session: AsyncSession) -> None:
    run_id = await make_run(db_session)
    quote = await _quote(db_session, run_id)
    insert = text(
        "INSERT INTO claims (id, run_id, quote_id, ordinal, kind, text, verdict, "
        "verifier_version, field_ref, simulation) VALUES (:id, :run, :quote, 0, 'fact', 't', "
        "'verified', 'v', :ref, CAST(:sim AS jsonb))"
    )
    values = {"id": uuid.uuid4(), "run": run_id, "quote": quote, "sim": '{"term_months": 24}'}

    await db_session.execute(insert, {**values, "ref": "simulation"})
    with pytest.raises(IntegrityError):
        await db_session.execute(insert, {**values, "id": uuid.uuid4(), "ref": "quote.apr"})


async def test_a_model_call_for_a_follow_up_can_be_recorded(db_session: AsyncSession) -> None:
    await db_session.execute(
        text(
            "INSERT INTO llm_calls (purpose, model, prompt_version, latency_ms) "
            "VALUES ('followup', 'm', 'followup.v1', 1)"
        )
    )

    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(
                "INSERT INTO llm_calls (purpose, model, prompt_version, latency_ms) "
                "VALUES ('other', 'm', 'x', 1)"
            )
        )


async def _quote(session: AsyncSession, run_id: uuid.UUID) -> uuid.UUID:
    partner = (
        await session.execute(
            text("INSERT INTO partners (key, name) VALUES (:k, 'P') RETURNING id"),
            {"k": f"p-{uuid.uuid4().hex}"},
        )
    ).scalar_one()
    product = (
        await session.execute(
            text(
                "INSERT INTO loan_products (partner_id, key, name) VALUES (:p, 'k', 'N') "
                "RETURNING id"
            ),
            {"p": partner},
        )
    ).scalar_one()
    version = (
        await session.execute(
            text(
                "INSERT INTO product_versions (product_id, version, is_current, effective_from, "
                "min_amount_cents, max_amount_cents, terms_months, min_credit_band, "
                "min_annual_income_cents, max_dti, allowed_states, allowed_purposes, "
                "allowed_employment, rate_min, rate_max, fee_pct_min, fee_pct_max, "
                "prepayment_penalty, late_fee_cents, sponsored) VALUES (:p, 1, true, now(), 1, 2, "
                "ARRAY[12], 'fair', 0, 0.5, ARRAY['TX'], ARRAY['medical'], ARRAY['employed'], "
                "1, 2, 0, 1, false, 0, false) RETURNING id"
            ),
            {"p": product},
        )
    ).scalar_one()
    quote = await session.execute(
        text(
            "INSERT INTO quotes (run_id, partner_id, product_version_id, amount_cents, "
            "term_months, interest_rate, apr, monthly_payment_cents, total_cost_cents, "
            "fee_cents, net_received_cents, prepayment_penalty, late_fee_cents, match_status, "
            "sponsored, raw) VALUES (:r, :pa, :pv, 1, 12, 1, 1, 1, 1, 0, 1, false, 0, "
            "'likely', false, CAST('{}' AS jsonb)) RETURNING id"
        ),
        {"r": run_id, "pa": partner, "pv": version},
    )
    quote_id: uuid.UUID = quote.scalar_one()
    return quote_id
