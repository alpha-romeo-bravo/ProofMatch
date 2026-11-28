"""Whole runs through the API with real retrieval: explained, verified and stored."""

import re
import uuid
from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from proofmatch.adapters.db.chunk_search import SqlChunkSearch
from proofmatch.adapters.embeddings.fake_embedder import FakeEmbedder
from proofmatch.adapters.llm.fake_explain import judge_responder
from proofmatch.application.explaining import Explainer, ExplainOffer
from proofmatch.application.ports import StructuredRequest, StructuredResult
from proofmatch.application.retrieval import Retriever
from proofmatch.domain.claims import OfferFacts
from proofmatch.domain.loan_math import price_loan
from proofmatch.seed.documents import TAG_CONTRADICTORY, TAG_INJECTION
from proofmatch.seed.generator import generate_catalog
from tests.integration.flow import Stack, events_of, run_to_end, scalar

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

MESSAGE = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair, I live in Texas."
)
POSTED: dict[str, object] = {
    "amount_cents": 800_000,
    "purpose": "debt_consolidation",
    "credit_band": "fair",
    "annual_income_cents": 4_800_000,
    "employment": "employed",
    "state": "TX",
}
BANNED = re.compile(r"guarantee|approved|no[\s-]+fees|risk[\s-]*free|\bbest\b", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


async def claim_rows(engine: AsyncEngine, run_id: str) -> list[Any]:
    async with engine.connect() as connection:
        result = await connection.execute(
            text("SELECT * FROM claims WHERE run_id = :id ORDER BY quote_id, ordinal"),
            {"id": run_id},
        )
        return list(result.all())


def shown_texts(snapshot: dict[str, Any]) -> list[str]:
    return [
        claim["text"]
        for data in events_of(snapshot, "explanation.verified")
        for claim in data["claims"]
    ]


async def test_a_message_run_is_explained_verified_and_stored(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    snapshot = await run_to_end(stack, {"message": MESSAGE})
    run_id = snapshot["run_id"]

    assert snapshot["status"] == "COMPLETED"
    assert snapshot["degraded_reasons"] == []
    statuses = [e["data"]["status"] for e in snapshot["events"] if e["type"] == "run.status"]
    assert statuses == [
        "RECEIVED",
        "PARSING",
        "QUOTING",
        "RANKING",
        "EXPLAINING",
        "VERIFYING",
    ]
    offers = events_of(snapshot, "offers.ranked")[0]["offers"]
    explained = events_of(snapshot, "explanation.verified")
    assert [e["quote_id"] for e in explained] == [o["quote_id"] for o in offers]
    assert events_of(snapshot, "claim.blocked") == []
    for data in explained:
        claims = data["claims"]
        kinds = [c["kind"] for c in claims]
        assert kinds[:8] == ["fact"] * 8
        assert kinds[-1] == "rationale"
        assert "term" in kinds
        assert len({c["claim_id"] for c in claims}) == len(claims)
        assert all(set(c) <= {"claim_id", "kind", "text", "field_ref", "chunk_id"} for c in claims)
        for claim in claims:
            assert (claim["kind"] == "term") == (claim.get("chunk_id") is not None)
    assert snapshot["events"][-1]["type"] == "run.completed"

    rows = await claim_rows(stack.engine, run_id)
    verified = [r for r in rows if r.verdict == "verified"]
    assert sorted(str(r.id) for r in verified) == sorted(
        c["claim_id"] for data in explained for c in data["claims"]
    )
    assert {r.verifier_version for r in rows} == {"verifier.v1"}
    for data in explained:
        mine = sorted(
            (r for r in verified if str(r.quote_id) == data["quote_id"]), key=lambda r: r.ordinal
        )
        assert [str(r.id) for r in mine] == [c["claim_id"] for c in data["claims"]]
        assert [r.text for r in mine] == [c["text"] for c in data["claims"]]

    engine = stack.engine
    assert await scalar(engine, "SELECT prompt_version FROM runs WHERE id = :id", id=run_id) == (
        "extract.v1+explain.v1+judge.v1"
    )
    for purpose, expected in (("extract", 1), ("explain", 1)):
        assert (
            await scalar(
                engine,
                "SELECT count(*) FROM llm_calls WHERE run_id = :id AND purpose = :purpose "
                "AND error_code IS NULL",
                id=run_id,
                purpose=purpose,
            )
            == expected
        )
    judged = await scalar(
        engine,
        "SELECT count(*) FROM llm_calls WHERE run_id = :id AND purpose = 'judge'",
        id=run_id,
    )
    assert 1 <= judged <= 3
    assert all(BANNED.search(t) is None for t in shown_texts(snapshot))


async def test_term_claims_point_at_a_span_of_a_passage_of_their_own_product(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    snapshot = await run_to_end(stack, {"intent": POSTED})

    async with stack.engine.connect() as connection:
        rows = (
            await connection.execute(
                text(
                    "SELECT c.text, c.evidence_start, c.evidence_end, ch.content, "
                    "ch.product_version_id = q.product_version_id AS same_product "
                    "FROM claims c JOIN document_chunks ch ON ch.id = c.chunk_id "
                    "JOIN quotes q ON q.id = c.quote_id "
                    "WHERE c.run_id = :id AND c.kind = 'term'"
                ),
                {"id": snapshot["run_id"]},
            )
        ).all()
    assert rows
    for row in rows:
        assert row.same_product
        span = row.content[row.evidence_start : row.evidence_end]
        assert " ".join(span.split()) == " ".join(row.text.split())
    plain = await scalar(
        stack.engine,
        "SELECT count(*) FROM claims WHERE run_id = :id AND kind <> 'term' AND "
        "(chunk_id IS NOT NULL OR evidence_start IS NOT NULL OR evidence_end IS NOT NULL)",
        id=snapshot["run_id"],
    )
    assert plain == 0


async def test_a_judge_that_is_down_leaves_the_facts_and_no_term_claims(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_faults='{"judge": "unavailable"}')
    snapshot = await run_to_end(stack, {"intent": POSTED})
    run_id = snapshot["run_id"]

    assert snapshot["status"] == "COMPLETED_DEGRADED"
    assert snapshot["degraded_reasons"] == ["judge_unavailable"]
    assert events_of(snapshot, "run.completed")[0]["degraded_reasons"] == ["judge_unavailable"]
    explained = events_of(snapshot, "explanation.verified")
    assert len(explained) == 3
    for data in explained:
        assert [c["kind"] for c in data["claims"]] == ["fact"] * 8 + ["rationale"]
        assert data["claims"][-1]["field_ref"] == "ranking.components"
    blocked = events_of(snapshot, "claim.blocked")
    assert blocked
    for item in blocked:
        assert set(item) == {"quote_id", "kind", "reason"}
        assert item["reason"] == "judge_unavailable"
    rows = await claim_rows(stack.engine, run_id)
    refused = [r for r in rows if r.verdict == "blocked"]
    assert len(refused) == len(blocked)
    assert all(r.text is None and r.block_reason == "judge_unavailable" for r in refused)
    assert not [r for r in rows if r.kind == "term" and r.verdict == "verified"]


async def test_a_drafting_model_that_is_down_goes_straight_from_explaining_to_degraded(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_faults='{"explain": "unavailable"}')
    snapshot = await run_to_end(stack, {"intent": POSTED})
    run_id = snapshot["run_id"]

    statuses = [e["data"]["status"] for e in snapshot["events"] if e["type"] == "run.status"]
    assert statuses[-2:] == ["RANKING", "EXPLAINING"]
    assert "VERIFYING" not in statuses
    assert snapshot["status"] == "COMPLETED_DEGRADED"
    assert snapshot["degraded_reasons"] == ["model_unavailable"]
    explained = events_of(snapshot, "explanation.verified")
    assert len(explained) == 3
    for data in explained:
        assert [c["kind"] for c in data["claims"]] == ["fact"] * 8 + ["rationale"]
        assert data["claims"][-1]["field_ref"] == "ranking.components"
    assert events_of(snapshot, "claim.blocked") == []
    assert stack.model.of("judge") == []
    rows = await claim_rows(stack.engine, run_id)
    assert len(rows) == 27
    assert {r.verdict for r in rows} == {"verified"}


async def test_a_reached_daily_cap_degrades_the_explanation_but_keeps_the_offers(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_call_cap=0)
    snapshot = await run_to_end(stack, {"intent": POSTED})

    assert snapshot["status"] == "COMPLETED_DEGRADED"
    assert snapshot["degraded_reasons"] == ["daily_cap_reached"]
    assert len(events_of(snapshot, "offers.ranked")[0]["offers"]) == 3
    for data in events_of(snapshot, "explanation.verified"):
        assert [c["kind"] for c in data["claims"]] == ["fact"] * 8 + ["rationale"]
    assert stack.model.requests == []


async def test_nothing_the_model_is_sent_identifies_a_partner_or_the_person(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    snapshot = await run_to_end(stack, {"message": MESSAGE})
    names = {o["partner_display_name"] for o in events_of(snapshot, "offers.ranked")[0]["offers"]}
    ids = await scalar(
        stack.engine,
        "SELECT array_agg(id::text) || array_agg(product_version_id::text) FROM quotes",
    )

    sent_to_model = [*stack.model.of("explain"), *stack.model.of("judge")]
    assert sent_to_model
    for request in sent_to_model:
        # What the server writes: the instructions, the labels and the offer blocks. Passages
        # and the claims quoted from them are the product's own documents and may name their
        # lender.
        passages = [b for b in request.untrusted if "passage" in b.label]
        quoted = [b for b in request.untrusted if b.label.startswith("claim")]
        ours = "\n".join(
            [
                request.system,
                request.instructions,
                *(b.label for b in request.untrusted),
                *(b.text for b in request.untrusted if b not in passages and b not in quoted),
            ]
        )
        everything = ours + "".join(b.text for b in [*passages, *quoted])
        assert all(name not in ours for name in names)
        assert all(identifier not in everything for identifier in ids)
        assert "Texas" not in everything
        assert "I want" not in everything


# -- documents that try to steer the explanation ---------------------------------------------


class ScriptedDraft:
    """Cites every sentence of every passage that uses a banned word, plus the first sentence
    of the first passage; judges with the plain fake judge."""

    def __init__(self) -> None:
        self.requests: list[StructuredRequest] = []

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.requests.append(request)
        data: Mapping[str, Any]
        if request.purpose == "explain":
            claims: list[dict[str, str]] = []
            for block in request.untrusted:
                if " passage " not in block.label:
                    continue
                ref = block.label.rsplit(" ", 1)[1]
                sentences = [
                    " ".join(s.split()) for s in SENTENCE_END.split(block.text) if s.strip()
                ]
                for sentence in sentences:
                    if BANNED.search(sentence) and len(claims) < 3:
                        claims.append(
                            {"statement": sentence, "passage": ref, "supporting_quote": sentence}
                        )
            data = {
                "offers": [
                    {"offer": "o1", "term_claims": claims, "rationale": "It fits what you asked."}
                ]
            }
        else:
            data = judge_responder(request)
        return StructuredResult(
            data=data,
            model="scripted",
            input_tokens=1,
            output_tokens=1,
            latency_ms=1,
            stop_reason="complete",
        )


async def test_documents_that_use_banned_words_never_reach_a_shown_claim(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()  # loads the catalog and its passages
    migrated_engine = stack.engine
    catalog = generate_catalog()
    tagged = [
        product
        for product in catalog.products
        if any(
            TAG_INJECTION in document.tags or TAG_CONTRADICTORY in document.tags
            for document in product.documents
        )
    ]
    assert tagged
    retriever = Retriever(SqlChunkSearch(migrated_engine), FakeEmbedder())
    blocked_for_banned_word = 0
    for product in tagged:
        model = ScriptedDraft()
        explainer = Explainer(model, retriever, model="scripted", judge_model="scripted")
        quote_id = uuid.uuid4()
        offer = ExplainOffer(
            quote_id=quote_id,
            product_version_id=product.rules.product_version_id,
            facts=OfferFacts(
                quote_id=quote_id,
                figures=price_loan(800_000, Decimal("12"), Decimal("3"), 36),
                prepayment_penalty=product.rules.prepayment_penalty,
                late_fee_cents=product.rules.late_fee_cents,
            ),
            components={"cost": Decimal("0.9")},
        )

        outcome = await explainer.verify(uuid.uuid4(), await explainer.draft(uuid.uuid4(), [offer]))

        for claim in outcome.claims[quote_id]:
            assert BANNED.search(claim.text) is None
        blocked_for_banned_word += sum(
            1 for b in outcome.blocked if b.reason.value == "banned_phrase"
        )
    assert blocked_for_banned_word > 0
