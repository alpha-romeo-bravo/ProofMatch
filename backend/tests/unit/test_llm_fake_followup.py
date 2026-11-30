"""The fake model's answers to follow-up requests: plain rules, no understanding."""

from typing import Any

import pytest

from proofmatch.adapters.llm import build_provider
from proofmatch.adapters.llm.fake_followup import followup_responder
from proofmatch.application.followup import FollowUpAction
from proofmatch.application.ports import StructuredRequest, UntrustedBlock
from proofmatch.config.settings import Settings
from tests.fakes import make_llm_request

pytestmark = pytest.mark.anyio


def block(label: str, text: str) -> UntrustedBlock:
    return UntrustedBlock(label=label, text=text)


def request(question: str, *blocks: UntrustedBlock) -> StructuredRequest:
    return make_llm_request(
        purpose="followup",
        prompt_id="followup.v1",
        untrusted=(
            block("question", question),
            block("offer o1", "Partner: Northwind Lending\nProduct: Flexible Loan"),
            *blocks,
        ),
    )


def first_turn(question: str) -> dict[str, Any]:
    return dict(followup_responder(request(question)))


def second_turn(question: str, *blocks: UntrustedBlock) -> dict[str, Any]:
    return dict(
        followup_responder(request(question, block("turn 1 action", '{"action":"x"}'), *blocks))
    )


def test_a_question_about_a_penalty_or_a_fee_searches_the_first_offer() -> None:
    for question in ("Is there a penalty for paying early?", "What is the late FEE?"):
        answer = first_turn(question)

        assert answer["action"] == "search_product_terms"
        assert answer["offer"] == "o1"
        assert answer["query"] == question
        assert answer["facts"] == [] and answer["term_claims"] == [] and answer["simulations"] == []
        assert answer["term_months"] is None and answer["extra_monthly_dollars"] is None
        assert answer["not_found"] is False


def test_a_long_question_is_cut_to_the_query_limit() -> None:
    answer = first_turn("penalty " * 100)

    assert answer["query"] == ("penalty " * 100)[:200]


def test_after_a_search_the_first_sentence_of_the_first_passage_is_submitted() -> None:
    answer = second_turn(
        "Is there a penalty?",
        block("turn 1 result", "2 passages found."),
        block("passage c1 offer o1", "Paying early costs nothing.\nIt is  allowed.  More."),
        block("passage c2 offer o1", "Another passage."),
    )

    assert answer["action"] == "submit_answer"
    assert answer["offer"] is None and answer["query"] is None
    assert answer["term_claims"] == [
        {
            "offer": "o1",
            "statement": "Paying early costs nothing.",
            "passage": "c1",
            "supporting_quote": "Paying early costs nothing.",
        }
    ]
    assert answer["not_found"] is False


def test_after_a_search_with_no_passage_the_answer_is_not_found() -> None:
    answer = second_turn("Is there a penalty?", block("turn 1 result", "No passages found."))

    assert answer["action"] == "submit_answer"
    assert answer["not_found"] is True
    assert answer["term_claims"] == []


def test_a_long_first_sentence_is_cut_so_the_statement_fits() -> None:
    answer = second_turn(
        "Is there a penalty?",
        block("turn 1 result", "1 passages found."),
        block("passage c1 offer o1", " ".join(["word"] * 100) + ". Next."),
    )

    claim = answer["term_claims"][0]
    assert len(claim["statement"]) <= 280
    assert claim["statement"] == claim["supporting_quote"]


@pytest.mark.parametrize(
    ("question", "term", "extra"),
    [
        ("What if I paid $100 more each month?", None, 100),
        ("What would 48 months look like?", 48, None),
        ("Could I pay $1,200 more a month?", None, 1200),
        ("I could do 60 months or $50 extra", 60, None),
        ("$100 more over 48 months?", None, 100),
        ("What about 24  months?", 24, None),
    ],
)
def test_a_question_with_a_number_simulates_with_the_first_one(
    question: str, term: int | None, extra: int | None
) -> None:
    answer = first_turn(question)

    assert answer["action"] == "simulate_payment"
    assert answer["offer"] == "o1"
    assert answer["term_months"] == term
    assert answer["extra_monthly_dollars"] == extra
    assert answer["query"] is None


def test_after_a_simulation_it_is_submitted() -> None:
    answer = second_turn(
        "What if I paid $100 more?",
        block("turn 1 result", "simulation s1: At the same rate, paying $100.00 more."),
    )

    assert answer["action"] == "submit_answer"
    assert answer["simulations"] == ["s1"]
    assert answer["not_found"] is False


def test_after_a_tool_error_the_answer_is_not_found() -> None:
    answer = second_turn(
        "What if I paid $100 more?", block("turn 1 result", "tool error: number_not_in_question")
    )

    assert answer["action"] == "submit_answer"
    assert answer["not_found"] is True
    assert answer["simulations"] == []


@pytest.mark.parametrize("question", ["Tell me about the lender", "money", "$"])
def test_anything_else_is_not_found(question: str) -> None:
    answer = first_turn(question)

    assert answer["action"] == "submit_answer"
    assert answer["not_found"] is True


def test_every_answer_has_the_shape_of_an_action() -> None:
    questions = ("Is there a penalty?", "What if I paid $100 more?", "Hello")
    for question in questions:
        FollowUpAction.model_validate(first_turn(question))
    FollowUpAction.model_validate(
        second_turn(
            "Is there a penalty?",
            block("turn 1 result", "1 passages found."),
            block("passage c1 offer o1", "Paying early costs nothing."),
        )
    )


def test_the_answer_is_the_same_every_time() -> None:
    assert first_turn("Is there a penalty?") == first_turn("Is there a penalty?")


async def test_the_fake_provider_answers_follow_up_requests(
    make_settings: Any,
) -> None:
    settings: Settings = make_settings()

    result = await build_provider(settings).generate(request("Is there a penalty?"))

    assert result.data["action"] == "search_product_terms"
