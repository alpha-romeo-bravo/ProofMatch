"""Whole runs through the API: real database, real gateway, in-process partner simulator."""

from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy import text

from partner_sim.faults import Fault
from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.seed.generator import UNSERVED_STATES, generate_catalog
from tests.integration.flow import Stack, events_of, run_to_end, scalar

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

PARTNER_KEYS = [partner.key for partner in generate_catalog().partners]

MESSAGE = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair, I live in Texas."
)
INTENT_BODY: dict[str, object] = {
    "amount_cents": 800_000,
    "purpose": "debt_consolidation",
    "credit_band": "fair",
    "annual_income_cents": 4_800_000,
    "employment": "employed",
    "state": "TX",
}


def shape(offers: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (o["rank"], o["partner_key"], o["total_cost_cents"], o["monthly_payment_cents"])
        for o in offers
    ]


async def test_a_message_run_matches_against_the_catalog_end_to_end(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    snapshot = await run_to_end(stack, {"message": MESSAGE})

    assert snapshot["status"] == "COMPLETED"
    assert snapshot["degraded_reasons"] == []
    types = [e["type"] for e in snapshot["events"]]
    assert types[:5] == [
        "run.status",
        "run.status",
        "intent.parsed",
        "run.status",
        "partners.contacted",
    ]
    assert types[-8:] == [
        "run.status",
        "offers.ranked",
        "run.status",
        "run.status",
        "explanation.verified",
        "explanation.verified",
        "explanation.verified",
        "run.completed",
    ]
    contacted = events_of(snapshot, "partners.contacted")[0]["partners"]
    responded = events_of(snapshot, "partner.responded")
    assert len(contacted) >= 3
    assert sorted(p["partner_key"] for p in responded) == sorted(
        p["partner_key"] for p in contacted
    )
    assert events_of(snapshot, "partner.failed") == []

    offers = events_of(snapshot, "offers.ranked")[0]["offers"]
    assert [o["rank"] for o in offers] == [1, 2, 3]
    for offer in offers:
        assert offer["score_components"]
        assert offer["partner_display_name"]
        assert offer["net_received_cents"] <= 800_000
        assert offer["total_cost_cents"] > 0

    engine = stack.engine
    assert await scalar(engine, "SELECT count(*) FROM partner_calls") == len(contacted)
    assert await scalar(engine, "SELECT count(*) FROM exclusions") > 0
    quotes = await scalar(engine, "SELECT count(*) FROM quotes")
    assert quotes >= 3
    assert await scalar(engine, "SELECT count(*) FROM rankings") == quotes
    assert await scalar(engine, "SELECT catalog_version FROM runs") == (
        await SqlCatalogRepository(engine).catalog_version()
    )
    raw_keys = await scalar(
        engine, "SELECT array_agg(DISTINCT k) FROM quotes, jsonb_object_keys(raw) k"
    )
    assert sorted(raw_keys) == [
        "decision",
        "fee_pct",
        "interest_rate",
        "product_key",
        "term_months",
        "version",
    ]


async def test_one_slow_partner_gives_a_partial_degraded_run(
    build_stack: Callable[..., Any],
) -> None:
    slow = PARTNER_KEYS[1]
    stack: Stack = await build_stack({slow: Fault(latency_ms=3000)}, timeout_s=0.4, deadline_s=0.6)
    snapshot = await run_to_end(stack, {"intent": INTENT_BODY})

    assert snapshot["status"] == "COMPLETED_DEGRADED"
    assert snapshot["degraded_reasons"] == ["partner_unavailable"]
    failed = events_of(snapshot, "partner.failed")
    assert [(f["partner_key"], f["reason_code"]) for f in failed] == [(slow, "timeout")]
    assert len(events_of(snapshot, "partner.responded")) >= 2
    assert len(events_of(snapshot, "offers.ranked")[0]["offers"]) == 3
    outcomes = await scalar(
        stack.engine, "SELECT count(*) FROM partner_calls WHERE outcome = 'timeout'"
    )
    assert outcomes == 1


async def test_a_malformed_partner_is_excluded_and_the_run_goes_on(
    build_stack: Callable[..., Any],
) -> None:
    bad = PARTNER_KEYS[2]
    stack: Stack = await build_stack({bad: Fault(malformed=True)})
    snapshot = await run_to_end(stack, {"intent": INTENT_BODY})

    failed = events_of(snapshot, "partner.failed")
    assert [(f["partner_key"], f["reason_code"]) for f in failed] == [(bad, "malformed_response")]
    assert snapshot["status"] == "COMPLETED_DEGRADED"
    offers = events_of(snapshot, "offers.ranked")[0]["offers"]
    assert bad not in {o["partner_key"] for o in offers}
    async with stack.engine.connect() as connection:
        quoted = (
            (
                await connection.execute(
                    text(
                        "SELECT DISTINCT p.key FROM quotes q JOIN partners p ON p.id = q.partner_id"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert bad not in quoted
    assert quoted
    assert "unexpected field" not in str(snapshot)


async def test_every_partner_down_fails_the_run_as_retryable(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack({key: Fault(down=True) for key in PARTNER_KEYS})
    snapshot = await run_to_end(stack, {"intent": INTENT_BODY})

    assert snapshot["status"] == "FAILED"
    assert events_of(snapshot, "run.failed") == [
        {"code": "partners_unavailable", "retryable": True}
    ]
    assert {f["reason_code"] for f in events_of(snapshot, "partner.failed")} == {"unavailable"}
    assert events_of(snapshot, "offers.ranked") == []
    assert await scalar(stack.engine, "SELECT error_code FROM runs") == "partners_unavailable"
    assert await scalar(stack.engine, "SELECT count(*) FROM quotes") == 0


async def test_an_unserved_state_completes_with_reasons_not_failure(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    state = sorted(UNSERVED_STATES)[0]
    snapshot = await run_to_end(stack, {"intent": {**INTENT_BODY, "state": state}})

    assert snapshot["status"] == "COMPLETED"
    assert events_of(snapshot, "partners.contacted") == [{"partners": []}]
    completed = events_of(snapshot, "run.completed")[0]
    reasons = {c["reason_code"]: c["count"] for c in completed["no_match"]["reason_counts"]}
    assert reasons["state"] == len(generate_catalog().products)
    assert events_of(snapshot, "offers.ranked") == []
    assert await scalar(stack.engine, "SELECT count(*) FROM partner_calls") == 0
    assert await scalar(stack.engine, "SELECT count(*) FROM exclusions") == len(
        generate_catalog().products
    )


async def test_flipping_sponsorship_in_the_catalog_does_not_change_the_order(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    before = await run_to_end(stack, {"intent": INTENT_BODY}, key="idem-key-0001")
    async with stack.engine.begin() as connection:
        await connection.execute(text("UPDATE product_versions SET sponsored = NOT sponsored"))
    after = await run_to_end(stack, {"intent": INTENT_BODY}, key="idem-key-0002")

    offers_before = events_of(before, "offers.ranked")[0]["offers"]
    offers_after = events_of(after, "offers.ranked")[0]["offers"]
    assert shape(offers_before) == shape(offers_after)
    assert [o["sponsored"] for o in offers_before] != [o["sponsored"] for o in offers_after]
