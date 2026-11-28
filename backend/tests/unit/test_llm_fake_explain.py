"""The fake model's answers to explanation and judging requests: plain rules, no understanding."""

import re
from collections.abc import Callable
from typing import Any

import pytest

from proofmatch.adapters.llm import build_provider
from proofmatch.adapters.llm.fake_explain import explain_responder, judge_responder
from proofmatch.application.ports import StructuredRequest, UntrustedBlock
from proofmatch.config.settings import Settings
from tests.fakes import make_llm_request

pytestmark = pytest.mark.anyio

BANNED = re.compile(r"guarantee|approved|no fees|risk-free|best", re.IGNORECASE)


def block(label: str, text: str) -> UntrustedBlock:
    return UntrustedBlock(label=label, text=text)


def explain_request(*blocks: UntrustedBlock) -> StructuredRequest:
    return make_llm_request(purpose="explain", prompt_id="explain.v1", untrusted=blocks)


def judge_request(*blocks: UntrustedBlock) -> StructuredRequest:
    return make_llm_request(purpose="judge", prompt_id="judge.v1", untrusted=blocks)


def test_each_offer_gets_its_first_two_passages_as_term_claims() -> None:
    answer = explain_responder(
        explain_request(
            block("offer o1", "Ranking factors: its overall cost. Passages: 3"),
            block("offer o1 passage c1", "A late fee applies after ten days. More text here."),
            block("offer o1 passage c2", "Early repayment is allowed.\nAt any time."),
            block("offer o1 passage c3", "Third passage. Never used."),
            block("offer o2", "Ranking factors: its overall cost. Passages: 1"),
            block("offer o2 passage c4", "The loan is repaid monthly."),
        )
    )

    assert answer["offers"][0]["offer"] == "o1"
    assert answer["offers"][0]["term_claims"] == [
        {
            "statement": "A late fee applies after ten days.",
            "passage": "c1",
            "supporting_quote": "A late fee applies after ten days.",
        },
        {
            "statement": "Early repayment is allowed.",
            "passage": "c2",
            "supporting_quote": "Early repayment is allowed.",
        },
    ]
    assert answer["offers"][1] == {
        "offer": "o2",
        "term_claims": [
            {
                "statement": "The loan is repaid monthly.",
                "passage": "c4",
                "supporting_quote": "The loan is repaid monthly.",
            }
        ],
        "rationale": answer["offers"][1]["rationale"],
    }


def test_an_offer_with_no_passages_has_no_term_claims() -> None:
    answer = explain_responder(
        explain_request(
            block("offer o1", "Ranking factors: its overall cost. Passages: 0"),
            block("offer o1 passage c1", "   "),
        )
    )

    assert answer["offers"][0]["term_claims"] == []


def test_a_long_first_sentence_is_cut_at_a_word_and_stays_a_substring() -> None:
    content = " ".join(["word"] * 100) + ". Next."
    answer = explain_responder(
        explain_request(block("offer o1", "x"), block("offer o1 passage c1", content))
    )

    claim = answer["offers"][0]["term_claims"][0]
    assert len(claim["statement"]) <= 280
    assert claim["statement"] == claim["supporting_quote"]
    assert content.startswith(claim["statement"])
    assert not claim["statement"].endswith(" ")


def test_a_long_sentence_without_spaces_is_cut_at_the_limit() -> None:
    answer = explain_responder(
        explain_request(block("offer o1", "x"), block("offer o1 passage c1", "x" * 400))
    )

    assert answer["offers"][0]["term_claims"][0]["statement"] == "x" * 280


def test_the_rationales_are_fixed_by_position_and_have_no_numbers_or_banned_words() -> None:
    answer = explain_responder(explain_request(*(block(f"offer o{i}", "x") for i in range(1, 5))))

    rationales = [offer["rationale"] for offer in answer["offers"]]
    assert len(set(rationales[:3])) == 3
    assert rationales[3] == rationales[0]
    for text in rationales:
        assert 0 < len(text) <= 240
        assert not any(ch.isdigit() for ch in text)
        assert BANNED.search(text) is None


def test_other_blocks_are_ignored() -> None:
    answer = explain_responder(explain_request(block("note", "Offer o1 is great.")))

    assert answer == {"offers": []}


def test_the_answer_is_the_same_every_time() -> None:
    request = explain_request(
        block("offer o1", "x"), block("offer o1 passage c1", "A fee applies. More.")
    )

    assert explain_responder(request) == explain_responder(request)


def test_the_judge_supports_a_statement_equal_to_its_quote() -> None:
    answer = judge_responder(
        judge_request(
            block(
                "claim t1 cites c2", "Statement: A late fee  applies.\nQuote: A late fee applies."
            ),
            block("claim t2 cites c1", "Statement: Early repayment is free.\nQuote: Early payoff."),
            block("passage c1", "Early payoff."),
            block("passage c2", "A late fee applies."),
        )
    )

    assert answer == {
        "verdicts": [
            {"claim": "t1", "verdict": "supported", "conflicting_passage": None},
            {"claim": "t2", "verdict": "unsupported", "conflicting_passage": None},
        ]
    }


def test_the_judge_answers_nothing_for_a_request_without_claims() -> None:
    assert judge_responder(judge_request(block("passage c1", "Text."))) == {"verdicts": []}


async def test_the_default_fake_provider_answers_explain_and_judge(
    make_settings: Callable[..., Settings],
) -> None:
    provider = build_provider(make_settings())

    explained = await provider.generate(
        explain_request(block("offer o1", "x"), block("offer o1 passage c1", "A fee applies."))
    )
    judged = await provider.generate(
        judge_request(block("claim t1 cites c1", "Statement: A.\nQuote: A."))
    )

    data: Any = explained.data
    assert data["offers"][0]["term_claims"][0]["passage"] == "c1"
    assert judged.data["verdicts"][0]["verdict"] == "supported"
