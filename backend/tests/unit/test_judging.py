"""The judge request and its strict verdict parsing, shared by every caller that checks claims."""

import uuid
from decimal import Decimal
from typing import Any

import pytest

from proofmatch.adapters.llm.cassettes import request_key
from proofmatch.adapters.llm.fake_explain import explain_responder, judge_responder
from proofmatch.application.explaining import Explainer, ExplainOffer
from proofmatch.application.judging import (
    JUDGE_PROMPT_ID,
    JUDGE_SCHEMA,
    JudgePassage,
    judge_request,
    parse_verdicts,
)
from proofmatch.application.ports import (
    ChunkHit,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.application.retrieval import RetrievalResult
from proofmatch.domain.claims import OfferFacts
from proofmatch.domain.loan_math import price_loan
from proofmatch.domain.verifier import (
    ChunkRef,
    DraftTermClaim,
    PendingClaim,
    VerificationContext,
    verify_deterministic,
)
from proofmatch.prompts import load_prompt, split_sections

pytestmark = pytest.mark.anyio

RUN_ID = uuid.UUID(int=1)
QUOTE_ID = uuid.UUID(int=5)
VERSION_ID = uuid.UUID(int=105)

#: The SHA-256 of the judge request that the fixed inputs below produce. It was taken before the
#: request was built by the shared module; every recorded answer depends on it staying equal.
JUDGE_REQUEST_SHA256 = "ef47e8757186379435e3ddb9748f3eb87d334a87f39069b460777b0f8401ee3c"


def chunk(number: int, content: str) -> ChunkHit:
    return ChunkHit(
        chunk_id=uuid.UUID(int=1000 + number),
        product_version_id=VERSION_ID,
        document_title="Fees",
        heading="",
        content=content,
        score=Decimal(0),
    )


class OnePassageSet:
    async def for_offer(self, product_version_id: uuid.UUID) -> RetrievalResult:
        return RetrievalResult(
            hits=[
                chunk(
                    1, "A late fee applies after ten days. Fees are listed in the fees document."
                ),
                chunk(2, "Early repayment is allowed at any time."),
            ],
            degraded=None,
        )


class Recording:
    def __init__(self) -> None:
        self.requests: list[StructuredRequest] = []

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.requests.append(request)
        responder = explain_responder if request.purpose == "explain" else judge_responder
        return StructuredResult(
            data=responder(request),
            model="m",
            input_tokens=1,
            output_tokens=1,
            latency_ms=1,
            stop_reason="complete",
        )


async def test_the_explanation_judge_request_is_byte_for_byte_the_recorded_one() -> None:
    model = Recording()
    explainer = Explainer(model, OnePassageSet(), model="draft-model", judge_model="judge-model")
    offer = ExplainOffer(
        quote_id=QUOTE_ID,
        product_version_id=VERSION_ID,
        facts=OfferFacts(
            quote_id=QUOTE_ID,
            figures=price_loan(800_000, Decimal("12"), Decimal("3"), 36),
            prepayment_penalty=False,
            late_fee_cents=2500,
        ),
        components={"cost": Decimal("0.9")},
    )

    await explainer.verify(RUN_ID, await explainer.draft(RUN_ID, [offer]))

    (judge,) = [r for r in model.requests if r.purpose == "judge"]
    assert request_key(judge) == JUDGE_REQUEST_SHA256


# -- the builder ----------------------------------------------------------------------------

CONTENT = {
    1: "A late fee applies after ten days. Fees are listed in the fees document.",
    2: "Early repayment is allowed at any time.",
}


def pending(*quotes: tuple[int, str]) -> list[PendingClaim]:
    context = VerificationContext(
        quotes={QUOTE_ID: VERSION_ID},
        chunks={chunk(n, text).chunk_id: ChunkRef(VERSION_ID, text) for n, text in CONTENT.items()},
    )
    made = [
        verify_deterministic(DraftTermClaim(QUOTE_ID, quote, chunk(n, "").chunk_id, quote), context)
        for n, quote in quotes
    ]
    assert all(isinstance(claim, PendingClaim) for claim in made)
    return [claim for claim in made if isinstance(claim, PendingClaim)]


def passages() -> list[JudgePassage]:
    return [JudgePassage(chunk(n, "").chunk_id, text) for n, text in CONTENT.items()]


def test_the_request_numbers_claims_and_passages_locally() -> None:
    claims = pending((2, "Early repayment is allowed at any time."), (1, "A late fee applies"))

    request = judge_request(RUN_ID, claims, passages(), model="judge-model", timeout_s=7.0)

    assert request.purpose == "judge"
    assert request.prompt_id == JUDGE_PROMPT_ID == "judge.v1"
    assert request.model == "judge-model"
    assert request.timeout_s == 7.0
    assert request.max_output_tokens == 1024
    assert request.run_id == RUN_ID
    assert request.schema is JUDGE_SCHEMA
    assert [(b.label, b.text) for b in request.untrusted] == [
        (
            "claim t1 cites c2",
            "Statement: Early repayment is allowed at any time.\n"
            "Quote: Early repayment is allowed at any time.",
        ),
        ("claim t2 cites c1", "Statement: A late fee applies\nQuote: A late fee applies"),
        ("passage c1", CONTENT[1]),
        ("passage c2", CONTENT[2]),
    ]


def test_the_prompt_sections_are_the_judge_prompt() -> None:
    sections = split_sections(load_prompt("judge.v1").text)

    request = judge_request(RUN_ID, pending((1, "A late fee")), passages(), model="m", timeout_s=1)

    assert request.system == sections["system"]
    assert request.instructions == sections["instructions"]


# -- the verdict parser ---------------------------------------------------------------------


def verdict(claim: str, verdict: str, conflict: str | None = None) -> dict[str, Any]:
    return {"claim": claim, "verdict": verdict, "conflicting_passage": conflict}


def test_verdicts_come_back_in_claim_order() -> None:
    data = {"verdicts": [verdict("t2", "unsupported"), verdict("t1", "supported")]}

    assert parse_verdicts(data, claim_count=2, passage_count=2) == ["supported", "unsupported"]


@pytest.mark.parametrize("claim", ["claim t1", "Claim_T1", "claim t1 cites c2", "t1"])
def test_a_claim_may_carry_its_label_prefix(claim: str) -> None:
    assert parse_verdicts({"verdicts": [verdict(claim, "supported")]}, 1, 2) == ["supported"]


@pytest.mark.parametrize("conflict", ["c2", "passage c2", "Passage_C2"])
def test_a_contradicting_passage_may_carry_its_label_prefix(conflict: str) -> None:
    data = {"verdicts": [verdict("t1", "contradicted", conflict)]}

    assert parse_verdicts(data, 1, 2) == ["contradicted"]


@pytest.mark.parametrize(
    ("data", "claims"),
    [
        ({"verdicts": []}, 1),
        ({"verdicts": [verdict("t1", "supported")]}, 2),
        ({"verdicts": [verdict("t1", "supported"), verdict("t1", "supported")]}, 2),
        ({"verdicts": [verdict("t1", "supported"), verdict("t3", "supported")]}, 2),
        ({"verdicts": [verdict("t1", "supported"), verdict("claim t1", "unsupported")]}, 2),
        ({"verdicts": [verdict("t1", "supported", "c1")]}, 1),
        ({"verdicts": [verdict("t1", "contradicted")]}, 1),
        ({"verdicts": [verdict("t1", "contradicted", "c9")]}, 1),
        ({"verdicts": [verdict("t1", "contradicted", "the first one")]}, 1),
        ({"verdicts": [verdict("t1", "maybe")]}, 1),
        ({"verdicts": [{**verdict("t1", "supported"), "note": "x"}]}, 1),
        ({"verdicts": "supported"}, 1),
        ({}, 1),
    ],
)
def test_an_answer_that_breaks_the_rules_is_refused_whole(
    data: dict[str, Any], claims: int
) -> None:
    assert parse_verdicts(data, claim_count=claims, passage_count=2) is None
