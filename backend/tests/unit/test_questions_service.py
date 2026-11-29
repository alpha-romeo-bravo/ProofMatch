"""The questions service: input rules, redaction, replay, and what is stored for an answer."""

import hashlib
import hmac
import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any

import pytest

from proofmatch.application.followup import FollowUpOffer, FollowUpOutcome, ToolTraceEntry
from proofmatch.application.ports import (
    ClaimRecord,
    IdempotencyConflict,
    OfferBasis,
    QuestionBusy,
    Replayed,
    RunNotAnswerable,
    RunNotFound,
    Started,
    StoredFollowUp,
)
from proofmatch.application.questions import (
    MAX_QUESTION_CODE_POINTS,
    InvalidQuestion,
    QuestionService,
    compute_question_hash,
)
from proofmatch.application.runs import (
    IdempotencyKeyInvalid,
    IdempotencyKeyMissing,
    compute_request_hash,
)
from proofmatch.domain.claims import OfferFacts, fact_claims, simulation_claim
from proofmatch.domain.followup import (
    FollowUpStatus,
    Simulation,
    ToolName,
    UnverifiedReason,
)
from proofmatch.domain.loan_math import price_loan
from proofmatch.domain.redaction import RedactionType
from proofmatch.domain.verifier import BlockedClaim, BlockReason
from tests.conftest import LogCapture
from tests.fakes import ManualClock

pytestmark = pytest.mark.anyio

SECRET = "s" * 32
SESSION = uuid.uuid4()
RUN = uuid.uuid4()
FIRST_ASK = "ask-0001"
FIGURES = price_loan(800_000, Decimal("12"), Decimal("3"), 36)
PHONE = "415-555-0134"


def basis(n: int) -> OfferBasis:
    return OfferBasis(
        quote_id=uuid.UUID(int=n),
        product_version_id=uuid.UUID(int=100 + n),
        partner_name=f"Partner {n}",
        product_name=f"Product {n}",
        figures=FIGURES,
        prepayment_penalty=False,
        late_fee_cents=2500,
        offered_terms=(24, 36, 60),
    )


def stored(
    status: FollowUpStatus = FollowUpStatus.NOT_FOUND,
    reason: UnverifiedReason | None = None,
    *,
    offers: Sequence[Mapping[str, Any]] = (),
    removed: int = 0,
    question: str = "an earlier question",
    redaction: Mapping[str, int] | None = None,
) -> StoredFollowUp:
    return StoredFollowUp(
        follow_up_id=uuid.UUID(int=77),
        question=question,
        status=status,
        reason=reason,
        answer={"offers": list(offers), "removed": removed},
        redaction=dict(redaction or {}),
    )


class FakeRepository:
    def __init__(self, began: Replayed | Started | Exception | None = None) -> None:
        self.began = began or Started(follow_up_id=uuid.UUID(int=77), offers=(basis(1), basis(2)))
        self.begun: list[dict[str, Any]] = []
        self.completed: list[dict[str, Any]] = []
        self.complete_returns: StoredFollowUp | None = None
        self.listed: list[StoredFollowUp] = []

    async def begin(self, **arguments: Any) -> Replayed | Started:
        self.begun.append(arguments)
        if isinstance(self.began, Exception):
            raise self.began
        return self.began

    async def complete(self, **arguments: Any) -> StoredFollowUp:
        self.completed.append(arguments)
        if self.complete_returns is not None:
            return self.complete_returns
        return StoredFollowUp(
            follow_up_id=arguments["follow_up_id"],
            question=self.begun[-1]["question_redacted"],
            status=arguments["status"],
            reason=arguments["reason"],
            answer=arguments["answer"],
            redaction=dict(self.begun[-1]["redaction_summary"]),
        )

    async def list(self, session_id: uuid.UUID, run_id: uuid.UUID) -> Sequence[StoredFollowUp]:
        return self.listed


class FakeAgent:
    def __init__(self, outcome: FollowUpOutcome | Exception) -> None:
        self.outcome = outcome
        self.calls: list[tuple[uuid.UUID, str, Sequence[FollowUpOffer]]] = []

    async def answer(
        self, run_id: uuid.UUID, question_redacted: str, offers: Sequence[FollowUpOffer]
    ) -> FollowUpOutcome:
        self.calls.append((run_id, question_redacted, offers))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def not_found_outcome() -> FollowUpOutcome:
    return FollowUpOutcome(
        status=FollowUpStatus.NOT_FOUND,
        reason=None,
        claims=[],
        blocked=[],
        simulations={},
        trace=[ToolTraceEntry(ToolName.SEARCH_PRODUCT_TERMS, "o1", True, 0)],
    )


def build(
    repository: FakeRepository, agent: FakeAgent, clock: ManualClock | None = None
) -> QuestionService:
    return QuestionService(repository, agent, SECRET, clock or ManualClock())


async def ask(service: QuestionService, question: str, key: str | None = FIRST_ASK) -> Any:
    return await service.ask(SESSION, RUN, key, question)


async def test_an_answer_is_stored_after_the_agent_ran_and_returned() -> None:
    repository = FakeRepository()
    agent = FakeAgent(not_found_outcome())
    service = build(repository, agent)

    result = await ask(service, "Is there a penalty for paying early?")

    assert result.status is FollowUpStatus.NOT_FOUND
    assert result.offers == []
    assert result.removed == 0
    assert result.question == "Is there a penalty for paying early?"
    assert result.question_id == uuid.UUID(int=77)
    assert len(repository.begun) == 1
    assert len(repository.completed) == 1
    assert repository.completed[0]["trace"] == [
        {"tool": "search_product_terms", "offer": "o1", "ok": True, "hits": 0}
    ]


@pytest.mark.parametrize("key", [None, ""])
async def test_a_missing_key_is_refused_before_anything_else(key: str | None) -> None:
    repository, agent = FakeRepository(), FakeAgent(not_found_outcome())

    with pytest.raises(IdempotencyKeyMissing):
        await ask(build(repository, agent), "Is there a fee?", key)

    assert repository.begun == []
    assert agent.calls == []


async def test_a_malformed_key_is_refused() -> None:
    with pytest.raises(IdempotencyKeyInvalid):
        await ask(build(FakeRepository(), FakeAgent(not_found_outcome())), "Is there a fee?", "x y")


@pytest.mark.parametrize(
    "question", ["", "   \n\t", "a" * (MAX_QUESTION_CODE_POINTS + 1), "bad \ud800 text"]
)
async def test_an_empty_too_long_or_unencodable_question_is_refused(question: str) -> None:
    repository, agent = FakeRepository(), FakeAgent(not_found_outcome())

    with pytest.raises(InvalidQuestion):
        await ask(build(repository, agent), question)

    assert repository.begun == []
    assert agent.calls == []


async def test_a_question_of_exactly_the_limit_is_taken_and_counted_in_code_points() -> None:
    repository, agent = FakeRepository(), FakeAgent(not_found_outcome())

    await ask(build(repository, agent), "\U0001f600" * MAX_QUESTION_CODE_POINTS)

    assert len(agent.calls) == 1


async def test_surrounding_whitespace_is_dropped() -> None:
    agent = FakeAgent(not_found_outcome())

    await ask(build(FakeRepository(), agent), "  Is there a fee?  \n")

    assert agent.calls[0][1] == "Is there a fee?"


async def test_what_is_stored_and_sent_to_the_model_is_redacted() -> None:
    repository, agent = FakeRepository(), FakeAgent(not_found_outcome())
    raw = f"Call me on {PHONE} if there is a penalty."

    result = await ask(build(repository, agent), raw)

    assert PHONE not in repr(repository.begun) + repr(repository.completed) + repr(agent.calls)
    assert agent.calls[0][1] == repository.begun[0]["question_redacted"] == result.question
    assert "[PHONE]" in result.question
    assert repository.begun[0]["redaction_summary"] == {"phone": 1}
    assert result.redaction == [RedactionType.PHONE]


async def test_the_request_hash_is_a_keyed_hash_of_the_raw_question() -> None:
    repository = FakeRepository()
    raw = f"Call me on {PHONE}"

    await ask(build(repository, FakeAgent(not_found_outcome())), raw)

    canonical = json.dumps({"question": raw}, sort_keys=True, separators=(",", ":")).encode()
    expected = hmac.new(
        SECRET.encode(), b"proofmatch:question-hash:v1\x00" + canonical, hashlib.sha256
    ).hexdigest()
    assert repository.begun[0]["request_hash"] == expected == compute_question_hash(SECRET, raw)


def test_a_question_hash_is_not_a_run_hash_and_depends_on_the_secret() -> None:
    text = "Is there a fee?"

    assert compute_question_hash(SECRET, text) != compute_request_hash(SECRET, text)
    assert compute_question_hash(SECRET, text) != compute_question_hash("t" * 32, text)
    assert compute_question_hash(SECRET, text) != compute_question_hash(SECRET, text + "?")


async def test_the_repository_is_given_the_key_the_run_and_the_time() -> None:
    repository, clock = FakeRepository(), ManualClock()

    await ask(build(repository, FakeAgent(not_found_outcome()), clock), "Is there a fee?")

    begun = repository.begun[0]
    assert begun["session_id"] == SESSION
    assert begun["run_id"] == RUN
    assert begun["idempotency_key"] == FIRST_ASK
    assert begun["now"] == clock.now()
    assert isinstance(begun["now"], datetime)


async def test_a_replay_returns_the_stored_answer_without_asking_the_agent() -> None:
    offers = [
        {
            "quote_id": str(uuid.UUID(int=2)),
            "claims": [
                {
                    "claim_id": str(uuid.uuid4()),
                    "kind": "fact",
                    "text": "The APR is 15.00%.",
                    "field_ref": "quote.apr",
                }
            ],
        }
    ]
    repository = FakeRepository(
        Replayed(stored(FollowUpStatus.ANSWERED, offers=offers, removed=2, question="Was?"))
    )
    agent = FakeAgent(not_found_outcome())

    result = await ask(build(repository, agent), "Is there a fee?")

    assert agent.calls == []
    assert repository.completed == []
    assert result.status is FollowUpStatus.ANSWERED
    assert [o.quote_id for o in result.offers] == [uuid.UUID(int=2)]
    assert [c.text for o in result.offers for c in o.claims] == ["The APR is 15.00%."]
    assert result.removed == 2
    assert result.question == "Was?"


@pytest.mark.parametrize("fault", [RunNotFound(), RunNotAnswerable(), QuestionBusy()])
async def test_a_refusal_of_the_repository_passes_through_and_nothing_runs(
    fault: Exception,
) -> None:
    agent = FakeAgent(not_found_outcome())

    with pytest.raises(type(fault)):
        await ask(build(FakeRepository(fault), agent), "Is there a fee?")

    assert agent.calls == []


async def test_a_reused_key_is_a_conflict() -> None:
    with pytest.raises(IdempotencyConflict):
        await ask(
            build(FakeRepository(IdempotencyConflict()), FakeAgent(not_found_outcome())), "Fee?"
        )


async def test_offers_are_named_in_rank_order_and_hold_no_sponsorship_or_score() -> None:
    repository, agent = FakeRepository(), FakeAgent(not_found_outcome())

    await ask(build(repository, agent), "Is there a fee?")

    run_id, _, offers = agent.calls[0]
    assert run_id == RUN
    assert [o.ref for o in offers] == ["o1", "o2"]
    assert [o.quote_id for o in offers] == [uuid.UUID(int=1), uuid.UUID(int=2)]
    assert offers[0].product_name == "Product 1"
    assert offers[0].partner_name == "Partner 1"
    assert offers[0].offered_terms == (24, 36, 60)
    assert offers[0].facts.figures == FIGURES
    assert offers[0].facts.late_fee_cents == 2500
    assert not hasattr(offers[0], "sponsored")


async def test_an_exception_from_the_agent_is_an_unverified_answer_not_an_error() -> None:
    repository = FakeRepository()

    result = await ask(build(repository, FakeAgent(RuntimeError("boom"))), "Is there a fee?")

    assert result.status is FollowUpStatus.UNVERIFIED
    assert result.offers == []
    completed = repository.completed[0]
    assert completed["status"] is FollowUpStatus.UNVERIFIED
    assert completed["reason"] is UnverifiedReason.MODEL_UNAVAILABLE
    assert completed["claims"] == []
    assert completed["trace"] == []
    assert completed["answer"] == {"offers": [], "removed": 0}


async def test_a_failed_completion_is_logged_with_the_id_and_the_error_class_only(
    log_capture: LogCapture,
) -> None:
    class Failing(FakeRepository):
        async def complete(self, **arguments: Any) -> StoredFollowUp:
            raise ConnectionError("the database said: phone 415-555-0134")

    repository = Failing()

    with pytest.raises(ConnectionError):
        await ask(build(repository, FakeAgent(not_found_outcome())), "Is there a fee?")

    (record,) = [r for r in log_capture.records if r["event"] == "followup.complete_failed"]
    assert record["follow_up_id"] == str(uuid.UUID(int=77))
    assert record["error"] == "ConnectionError"
    assert "Is there a fee?" not in log_capture.text
    assert "415-555-0134" not in log_capture.text


async def test_shown_claims_are_stored_with_their_text_and_blocked_ones_without() -> None:
    quote_id = uuid.UUID(int=1)
    facts = OfferFacts(
        quote_id=quote_id, figures=FIGURES, prepayment_penalty=False, late_fee_cents=2500
    )
    fact = fact_claims(facts)[0]
    sim = Simulation(
        term_months=24,
        extra_monthly_cents=0,
        monthly_payment_cents=37_700,
        months_to_payoff=24,
        total_interest_cents=104_800,
        term_changed=True,
    )
    simulated = simulation_claim(quote_id, sim)
    outcome = FollowUpOutcome(
        status=FollowUpStatus.ANSWERED,
        reason=None,
        claims=[fact, simulated],
        blocked=[BlockedClaim(quote_id, "term", BlockReason.NOT_GROUNDED)],
        simulations={simulated.claim_id: sim},
        trace=[],
    )
    repository = FakeRepository()

    result = await ask(build(repository, FakeAgent(outcome)), "Over 24 months?")

    records: Sequence[ClaimRecord] = repository.completed[0]["claims"]
    assert [(r.verdict, r.kind, r.ordinal) for r in records] == [
        ("verified", "fact", 0),
        ("verified", "fact", 1),
        ("blocked", "term", 2),
    ]
    assert records[0].text == fact.text
    assert records[0].field_ref == "quote.apr"
    assert records[0].simulation is None
    assert records[1].field_ref == "simulation"
    assert records[1].simulation == {
        "term_months": 24,
        "extra_monthly_cents": 0,
        "monthly_payment_cents": 37_700,
        "months_to_payoff": 24,
        "total_interest_cents": 104_800,
        "term_changed": True,
    }
    assert records[2].text is None
    assert records[2].block_reason == "not_grounded"
    assert records[2].field_ref is None
    assert result.removed == 1
    assert [o.quote_id for o in result.offers] == [quote_id]
    assert [c.claim_id for o in result.offers for c in o.claims] == [
        str(fact.claim_id),
        str(simulated.claim_id),
    ]
    stored_answer = repository.completed[0]["answer"]
    assert stored_answer["removed"] == 1
    assert [o["quote_id"] for o in stored_answer["offers"]] == [str(quote_id)]
    assert [c["text"] for o in stored_answer["offers"] for c in o["claims"]] == [
        fact.text,
        simulated.text,
    ]


async def test_claims_are_grouped_by_offer_in_the_order_the_offers_were_given() -> None:
    def facts_of(n: int) -> OfferFacts:
        return OfferFacts(
            quote_id=uuid.UUID(int=n),
            figures=FIGURES,
            prepayment_penalty=False,
            late_fee_cents=2500,
        )

    first, second = fact_claims(facts_of(1)), fact_claims(facts_of(2))
    # Shown out of rank order: the second offer's claim comes first, and the first offer has two.
    shown = [second[0], first[1], first[0]]
    outcome = FollowUpOutcome(
        status=FollowUpStatus.ANSWERED,
        reason=None,
        claims=shown,
        blocked=[],
        simulations={},
        trace=[],
    )
    repository = FakeRepository()

    result = await ask(build(repository, FakeAgent(outcome)), "Any fees?")

    assert [o.quote_id for o in result.offers] == [uuid.UUID(int=1), uuid.UUID(int=2)]
    assert [[c.claim_id for c in o.claims] for o in result.offers] == [
        [str(first[1].claim_id), str(first[0].claim_id)],
        [str(second[0].claim_id)],
    ]
    assert [o["quote_id"] for o in repository.completed[0]["answer"]["offers"]] == [
        str(uuid.UUID(int=1)),
        str(uuid.UUID(int=2)),
    ]


async def test_what_the_repository_finally_holds_is_what_is_returned() -> None:
    repository = FakeRepository()
    repository.complete_returns = stored(
        FollowUpStatus.UNVERIFIED, UnverifiedReason.DEADLINE, question="held"
    )

    result = await ask(build(repository, FakeAgent(not_found_outcome())), "Is there a fee?")

    assert result.status is FollowUpStatus.UNVERIFIED
    assert result.question == "held"


async def test_listing_returns_the_stored_answers_in_the_order_given() -> None:
    repository = FakeRepository()
    repository.listed = [
        stored(question="first"),
        stored(FollowUpStatus.UNVERIFIED, UnverifiedReason.DEADLINE, question="second"),
    ]

    results = await build(repository, FakeAgent(not_found_outcome())).list(SESSION, RUN)

    assert [r.question for r in results] == ["first", "second"]
    assert [r.status for r in results] == [FollowUpStatus.NOT_FOUND, FollowUpStatus.UNVERIFIED]
