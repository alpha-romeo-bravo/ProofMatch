"""Evidence through the API against a real PostgreSQL: what stands behind every shown claim."""

import asyncio
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from sqlalchemy import text

from tests.conftest import LogCapture
from tests.integration.flow import TERMINAL, Stack, events_of

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

POSTED: dict[str, object] = {
    "amount_cents": 800_000,
    "purpose": "debt_consolidation",
    "credit_band": "fair",
    "annual_income_cents": 4_800_000,
    "employment": "employed",
    "state": "TX",
}
OTHER: dict[str, object] = {**POSTED, "amount_cents": 500_000, "state": "CA"}
RANKER_ORDER = ["cost", "affordability", "term_fit", "certainty"]


async def finished_run(
    client: httpx.AsyncClient, body: dict[str, object], key: str = "evidence-key-0001"
) -> dict[str, Any]:
    created = await client.post("/v1/runs", json={"intent": body}, headers={"Idempotency-Key": key})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    async with asyncio.timeout(15):
        while True:
            snapshot: dict[str, Any] = (await client.get(f"/v1/runs/{run_id}")).json()
            if snapshot["status"] in TERMINAL:
                return snapshot
            await asyncio.sleep(0.02)


async def rows(stack: Stack, sql: str, **params: Any) -> list[Any]:
    async with stack.engine.connect() as connection:
        return list((await connection.execute(text(sql), params)).all())


def claims_of(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for data in events_of(snapshot, "explanation.verified") for c in data["claims"]]


def evidence_url(run_id: str, claim_id: str) -> str:
    return f"/v1/runs/{run_id}/claims/{claim_id}/evidence"


def first_of(snapshot: dict[str, Any], kind: str) -> dict[str, Any]:
    return next(c for c in claims_of(snapshot) if c["kind"] == kind)


async def test_a_term_claim_shows_the_passage_with_the_supporting_span_highlighted(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        snapshot = await finished_run(client, POSTED)
        terms = [c for c in claims_of(snapshot) if c["kind"] == "term"]
        assert terms
        for claim in terms:
            response = await client.get(evidence_url(snapshot["run_id"], claim["claim_id"]))

            assert response.status_code == 200
            body = response.json()
            assert body["kind"] == "passage"
            span = body["content"][body["evidence_start"] : body["evidence_end"]]
            assert " ".join(span.split()) == " ".join(claim["text"].split())
            assert 0 <= body["evidence_start"] < body["evidence_end"] <= len(body["content"])

            stored = (
                await rows(
                    stack,
                    "SELECT ch.content, ch.heading, d.title, v.version "
                    "FROM claims c JOIN document_chunks ch ON ch.id = c.chunk_id "
                    "JOIN product_documents d ON d.id = ch.document_id "
                    "JOIN product_versions v ON v.id = ch.product_version_id WHERE c.id = :id",
                    id=claim["claim_id"],
                )
            )[0]
            assert body["content"] == stored.content
            assert body["heading"] == stored.heading
            assert body["document_title"] == stored.title
            assert body["product_version"] == stored.version


async def test_every_fact_shows_a_label_and_a_value_that_is_in_its_sentence(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        snapshot = await finished_run(client, POSTED)
        facts = [c for c in claims_of(snapshot) if c["kind"] == "fact"]
        assert len(facts) == 24
        for claim in facts:
            response = await client.get(evidence_url(snapshot["run_id"], claim["claim_id"]))

            assert response.status_code == 200
            body = response.json()
            assert body["kind"] == "field"
            assert body["field_ref"] == claim["field_ref"]
            assert body["label"]
            if claim["field_ref"] == "product.prepayment_penalty":
                assert body["value_text"] in {"Yes", "No"}
            elif not claim["text"].startswith("There is no"):
                assert body["value_text"].removesuffix("%") in claim["text"]


async def test_a_fact_is_read_from_the_quote_it_was_stated_for(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        snapshot = await finished_run(client, POSTED)
        offer = events_of(snapshot, "offers.ranked")[0]["offers"][0]
        explained = next(
            d
            for d in events_of(snapshot, "explanation.verified")
            if d["quote_id"] == offer["quote_id"]
        )
        payment = next(
            c for c in explained["claims"] if c["field_ref"] == "quote.monthly_payment_cents"
        )

        response = await client.get(evidence_url(snapshot["run_id"], payment["claim_id"]))

    cents = offer["monthly_payment_cents"]
    assert response.json()["value_text"] == f"${cents // 100:,}.{cents % 100:02d}"
    assert response.json()["label"] == "Monthly payment"


async def test_a_rationale_shows_the_ranking_components_of_its_offer(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        snapshot = await finished_run(client, POSTED)
        for data in events_of(snapshot, "explanation.verified"):
            rationale = data["claims"][-1]
            assert rationale["kind"] == "rationale"

            response = await client.get(evidence_url(snapshot["run_id"], rationale["claim_id"]))

            assert response.status_code == 200
            body = response.json()
            assert body["kind"] == "ranking"
            stored = (
                await rows(
                    stack,
                    "SELECT components FROM rankings WHERE quote_id = :id",
                    id=data["quote_id"],
                )
            )[0].components
            assert [c["name"] for c in body["components"]] == [
                name for name in RANKER_ORDER if name in stored
            ]
            assert {c["name"]: c["value"] for c in body["components"]} == stored


async def test_the_same_evidence_is_served_with_a_validator_that_gives_a_304(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        snapshot = await finished_run(client, POSTED)
        url = evidence_url(snapshot["run_id"], first_of(snapshot, "term")["claim_id"])

        first = await client.get(url)
        etag = first.headers["etag"]
        again = await client.get(url, headers={"If-None-Match": etag})
        listed = await client.get(url, headers={"If-None-Match": '"other", ' + etag})
        stale = await client.get(url, headers={"If-None-Match": '"other"'})

    assert first.status_code == 200
    assert first.headers["cache-control"] == "private, max-age=3600"
    assert first.headers["vary"] == "Cookie"
    assert (again.status_code, again.content) == (304, b"")
    assert again.headers["etag"] == etag
    assert again.headers["cache-control"] == "private, max-age=3600"
    assert listed.status_code == 304
    assert stale.status_code == 200
    assert stale.json() == first.json()


async def test_another_session_gets_the_same_404_as_an_unknown_claim(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as owner, stack.client() as stranger:
        snapshot = await finished_run(owner, POSTED)
        run_id = snapshot["run_id"]
        claim_id = first_of(snapshot, "fact")["claim_id"]
        assert (await owner.get(evidence_url(run_id, claim_id))).status_code == 200

        theirs = await stranger.get(evidence_url(run_id, claim_id))
        unknown_claim = await owner.get(evidence_url(run_id, str(uuid.uuid4())))
        unknown_run = await owner.get(evidence_url(str(uuid.uuid4()), claim_id))

    for response in (theirs, unknown_claim, unknown_run):
        assert response.status_code == 404
        body = response.json()
        assert (body["code"], body["title"], body["status"]) == (
            "evidence_not_found",
            "Evidence not found",
            404,
        )
        assert "etag" not in response.headers
        assert "private" not in response.headers.get("cache-control", "")


async def test_a_claim_of_another_run_of_the_same_session_is_a_404(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        first = await finished_run(client, POSTED, key="evidence-key-0001")
        second = await finished_run(client, OTHER, key="evidence-key-0002")
        claim_of_second = first_of(second, "fact")["claim_id"]

        crossed = await client.get(evidence_url(first["run_id"], claim_of_second))
        own = await client.get(evidence_url(second["run_id"], claim_of_second))

    assert crossed.status_code == 404
    assert crossed.json()["code"] == "evidence_not_found"
    assert own.status_code == 200


async def test_a_claim_that_was_blocked_has_no_evidence_to_serve(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_faults='{"judge": "unavailable"}')
    async with stack.client() as client:
        snapshot = await finished_run(client, POSTED)
        blocked = await rows(
            stack,
            "SELECT id FROM claims WHERE run_id = :id AND verdict = 'blocked'",
            id=snapshot["run_id"],
        )
        assert blocked

        for row in blocked:
            response = await client.get(evidence_url(snapshot["run_id"], str(row.id)))

            assert response.status_code == 404
            assert response.json()["code"] == "evidence_not_found"
        shown = await client.get(
            evidence_url(snapshot["run_id"], first_of(snapshot, "fact")["claim_id"])
        )
        assert shown.status_code == 200


async def test_a_term_claim_whose_passage_is_gone_is_a_404_and_is_logged_by_kind(
    build_stack: Callable[..., Any], log_capture: LogCapture
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        snapshot = await finished_run(client, POSTED)
        claim_id = first_of(snapshot, "term")["claim_id"]
        async with stack.engine.begin() as connection:
            await connection.execute(
                text("UPDATE claims SET chunk_id = NULL WHERE id = :id"), {"id": claim_id}
            )

        response = await client.get(evidence_url(snapshot["run_id"], claim_id))

    assert response.status_code == 404
    assert response.json()["code"] == "evidence_not_found"
    inconsistent = [r for r in log_capture.records if r["event"] == "evidence.inconsistent"]
    assert [r["kind"] for r in inconsistent] == ["term"]
