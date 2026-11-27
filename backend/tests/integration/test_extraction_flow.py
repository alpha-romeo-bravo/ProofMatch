"""Message runs through the API: read by the (fake) model, checked, and matched or asked."""

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.application.ports import RunNotFound
from tests.integration.flow import SETTLED, Stack, events_of, run_to_end, scalar

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

FULL = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair, I live in Texas."
)
NO_STATE = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair."
)
POSTED: dict[str, object] = {
    "amount_cents": 800_000,
    "purpose": "debt_consolidation",
    "credit_band": "fair",
    "annual_income_cents": 4_800_000,
    "employment": "employed",
    "state": "TX",
}
SIX_FIELDS = ["amount", "purpose", "credit_band", "annual_income", "employment", "state"]


async def released(stack: Stack, run_id: str) -> None:
    """Wait for the executor to let go of the run's lease."""
    async with asyncio.timeout(5):
        while True:
            held = await scalar(
                stack.engine, "SELECT lease_owner IS NOT NULL FROM runs WHERE id = :id", id=run_id
            )
            if not held:
                return
            await asyncio.sleep(0.02)


async def waiting_run(stack: Stack, message: str) -> dict[str, Any]:
    snapshot = await run_to_end(stack, {"message": message}, stop_at=SETTLED)
    await released(stack, snapshot["run_id"])
    return snapshot


async def test_a_complete_message_is_read_and_matched(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack()
    snapshot = await run_to_end(stack, {"message": FULL})

    assert snapshot["status"] == "COMPLETED"
    chips = events_of(snapshot, "intent.parsed")[0]["fields"]
    assert {c["field"]: c["value"] for c in chips} == {
        "amount": "$8,000",
        "purpose": "Debt consolidation",
        "annual_income": "$48,000 per year",
        "credit_band": "Fair credit",
        "employment": "Employed",
        "state": "TX",
    }
    types = [e["type"] for e in snapshot["events"]]
    assert types[:5] == [
        "run.status",
        "run.status",
        "intent.parsed",
        "run.status",
        "partners.contacted",
    ]
    assert len(events_of(snapshot, "offers.ranked")[0]["offers"]) == 3
    assert await scalar(stack.engine, "SELECT intent->>'amount_cents' FROM runs") == "800000"
    assert await scalar(stack.engine, "SELECT intent->>'annual_income_cents' FROM runs") == (
        "4800000"
    )
    assert await scalar(stack.engine, "SELECT partial_intent IS NULL FROM runs")
    assert len(stack.model.requests) == 1
    assert (
        await scalar(
            stack.engine,
            "SELECT count(*) FROM llm_calls WHERE purpose = 'extract' AND error_code IS NULL",
        )
        == 1
    )


async def test_a_posted_intent_never_reaches_the_model(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack()
    snapshot = await run_to_end(stack, {"intent": POSTED})

    assert snapshot["status"] == "COMPLETED"
    assert stack.model.requests == []
    assert await scalar(stack.engine, "SELECT count(*) FROM llm_calls") == 0


async def test_a_message_without_a_state_waits_for_one_answer(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    snapshot = await waiting_run(stack, NO_STATE)

    assert snapshot["status"] == "NEEDS_INPUT"
    types = [e["type"] for e in snapshot["events"]]
    assert types == ["run.status", "run.status", "intent.parsed", "run.status", "input.requested"]
    assert [e["data"]["status"] for e in snapshot["events"] if e["type"] == "run.status"] == [
        "RECEIVED",
        "PARSING",
        "NEEDS_INPUT",
    ]
    chips = events_of(snapshot, "intent.parsed")[0]["fields"]
    assert [c["field"] for c in chips] == [
        "amount",
        "purpose",
        "annual_income",
        "credit_band",
        "employment",
    ]
    assert events_of(snapshot, "input.requested") == [
        {
            "questions": [
                {
                    "field": "state",
                    "prompt": "Which state do you live in?",
                    "kind": "state",
                    "choices": [],
                }
            ]
        }
    ]
    engine = stack.engine
    assert await scalar(engine, "SELECT partial_intent FROM runs") == {
        "amount_cents": 800_000,
        "purpose": "debt_consolidation",
        "credit_band": "fair",
        "annual_income_cents": 4_800_000,
        "employment": "employed",
        "state": None,
        "monthly_debt_cents": None,
        "preferred_term_months": None,
        "max_monthly_payment_cents": None,
        "current_debt_apr": None,
    }
    assert await scalar(engine, "SELECT jsonb_typeof(intent) = 'null' FROM runs")
    assert await scalar(engine, "SELECT lease_owner IS NULL AND lease_expires_at IS NULL FROM runs")
    assert await scalar(engine, "SELECT degraded_reasons = '{}' FROM runs")
    assert await scalar(engine, "SELECT count(*) FROM partner_calls") == 0


async def test_the_sweeper_leaves_a_run_that_waits_for_answers(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    snapshot = await waiting_run(stack, NO_STATE)
    repository = SqlRunRepository(stack.engine)
    much_later = datetime.now(UTC) + timedelta(days=1)

    assert await repository.expired_runs(much_later, unleased_grace_s=0, limit=10) == []
    run_id = snapshot["run_id"]
    assert await scalar(stack.engine, "SELECT status FROM runs WHERE id = :id", id=run_id) == (
        "NEEDS_INPUT"
    )


async def test_an_unavailable_model_asks_all_six_questions(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_faults='{"extract": "unavailable"}')
    snapshot = await waiting_run(stack, FULL)

    assert snapshot["status"] == "NEEDS_INPUT"
    questions = events_of(snapshot, "input.requested")[0]["questions"]
    assert [q["field"] for q in questions] == SIX_FIELDS
    assert [q["kind"] for q in questions] == [
        "money",
        "choice",
        "choice",
        "money",
        "choice",
        "state",
    ]
    assert events_of(snapshot, "intent.parsed") == []
    assert await scalar(stack.engine, "SELECT degraded_reasons FROM runs") == ["model_unavailable"]
    assert await scalar(stack.engine, "SELECT partial_intent->>'amount_cents' IS NULL FROM runs")
    assert (
        await scalar(
            stack.engine, "SELECT count(*) FROM llm_calls WHERE error_code = 'unavailable'"
        )
        == 1
    )


async def test_a_reached_daily_cap_asks_all_six_questions(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_call_cap=0)
    snapshot = await waiting_run(stack, FULL)

    assert snapshot["status"] == "NEEDS_INPUT"
    assert len(events_of(snapshot, "input.requested")[0]["questions"]) == 6
    assert await scalar(stack.engine, "SELECT degraded_reasons FROM runs") == ["daily_cap_reached"]
    assert stack.model.requests == []


async def test_the_model_only_sees_the_redacted_message(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack()
    message = FULL + " Email me at ann.smith@example.com."
    snapshot = await run_to_end(stack, {"message": message})

    assert snapshot["status"] == "COMPLETED"
    (request,) = stack.model.requests
    (block,) = request.untrusted
    assert "ann.smith@example.com" not in block.text
    assert "[EMAIL]" in block.text
    assert "ann.smith" not in str(snapshot)


async def test_the_repository_returns_the_redacted_message(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    snapshot = await run_to_end(stack, {"message": FULL + " Call me at 415-555-0100."})
    repository = SqlRunRepository(stack.engine)
    run_id = uuid.UUID(snapshot["run_id"])

    stored = await repository.redacted_message(run_id)

    assert stored is not None
    assert "[PHONE]" in stored
    assert "415-555-0100" not in stored

    structured = await run_to_end(stack, {"intent": POSTED}, key="idem-key-0002")
    assert await repository.redacted_message(uuid.UUID(structured["run_id"])) is None
    with pytest.raises(RunNotFound):
        await repository.redacted_message(uuid.uuid4())
