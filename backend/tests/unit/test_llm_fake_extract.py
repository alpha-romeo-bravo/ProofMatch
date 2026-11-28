"""The fake model's extraction rules: predictable, with the message's own words as evidence."""

from typing import Any

import pytest

from proofmatch.adapters.llm.fake_extract import extract_responder
from proofmatch.application.extraction import FIELD_NAMES, ExtractionOutput
from proofmatch.application.ports import UntrustedBlock
from proofmatch.domain.intent import CreditBand, Employment, Purpose
from proofmatch.domain.intent_draft import FieldReading, IntentDraft, normalise_extraction
from tests.fakes import make_llm_request

JOURNEY = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair, I live in Texas."
)


def respond(message: str) -> dict[str, Any]:
    request = make_llm_request(untrusted=(UntrustedBlock(label="message", text=message),))
    return dict(extract_responder(request))


def draft_of(message: str) -> IntentDraft:
    answer = respond(message)
    fields = {name: FieldReading(**answer[name]) for name in FIELD_NAMES}
    return normalise_extraction(fields, message, income_period=answer["income_period"])


def test_the_journey_message_is_read_completely() -> None:
    draft = draft_of(JOURNEY)

    assert draft == IntentDraft(
        amount_cents=800_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.FAIR,
        annual_income_cents=4_800_000,
        employment=Employment.EMPLOYED,
        state="TX",
    )


def test_the_answer_matches_the_schema_and_evidence_is_in_the_message() -> None:
    answer = respond(JOURNEY)

    ExtractionOutput.model_validate(answer)
    for name in FIELD_NAMES:
        evidence = answer[name]["evidence"]
        assert evidence is None or evidence in JOURNEY
    assert answer["income"] == {"value": "4k a month", "evidence": "4k a month"}
    assert answer["income_period"] == "monthly"
    assert answer["amount"]["evidence"] == "$8,000"


def test_an_empty_or_unrelated_message_yields_nothing() -> None:
    for message in ("", "hello there"):
        answer = respond(message)
        assert all(answer[name] == {"value": None, "evidence": None} for name in FIELD_NAMES)
        assert answer["income_period"] is None


def test_a_message_without_the_labelled_block_yields_nothing() -> None:
    request = make_llm_request(untrusted=(UntrustedBlock(label="other", text=JOURNEY),))

    assert extract_responder(request)["amount"] == {"value": None, "evidence": None}


@pytest.mark.parametrize(
    ("message", "amount", "income", "period"),
    [
        ("I need $12,000 and earn $5,500 a month.", 1_200_000, 6_600_000, "monthly"),
        ("I earn $60,000 per year and need 5k.", 500_000, 6_000_000, "annual"),
        ("I need $5,000.50 and make 3 thousand monthly.", 500_050, 3_600_000, "monthly"),
        ("I earn 70K annually, loan of 9 thousand.", 900_000, 7_000_000, "annual"),
    ],
)
def test_money_rules(message: str, amount: int, income: int, period: str) -> None:
    draft = draft_of(message)

    assert draft.amount_cents == amount
    assert draft.annual_income_cents == income
    assert respond(message)["income_period"] == period


def test_plain_digits_without_a_dollar_sign_or_k_are_not_money() -> None:
    assert respond("I need 8000 for a car")["amount"]["evidence"] is None


@pytest.mark.parametrize(
    ("message", "band"),
    [
        ("My credit score is 700.", CreditBand.GOOD),
        ("I have a 760 credit score.", CreditBand.EXCELLENT),
        ("Credit: poor.", CreditBand.POOR),
        ("My credit is Excellent", CreditBand.EXCELLENT),
    ],
)
def test_credit_rules(message: str, band: CreditBand) -> None:
    assert draft_of(message).credit_band is band


def test_no_credit_words_means_no_credit() -> None:
    assert draft_of("I owe money.").credit_band is None


@pytest.mark.parametrize(
    ("message", "state"),
    [
        ("I live in Ohio.", "OH"),
        ("I live in New Mexico.", "NM"),
        ("Based in Austin, TX.", "TX"),
        ("I live in CA.", "CA"),
    ],
)
def test_state_rules(message: str, state: str) -> None:
    assert draft_of(message).state == state


def test_a_city_is_never_turned_into_a_state() -> None:
    assert draft_of("I live in Austin.").state is None
    assert draft_of("I live in NYC.").state is None


@pytest.mark.parametrize(
    ("message", "purpose"),
    [
        ("pay off my debt", Purpose.DEBT_CONSOLIDATION),
        ("redo the kitchen", Purpose.HOME_IMPROVEMENT),
        ("fix the roof", Purpose.HOME_IMPROVEMENT),
        ("buy a car", Purpose.MAJOR_PURCHASE),
        ("pay for the wedding", Purpose.MAJOR_PURCHASE),
        ("dental work", Purpose.MEDICAL),
        ("hospital bills", Purpose.MEDICAL),
        ("a trip to the coast", None),
    ],
)
def test_purpose_rules(message: str, purpose: Purpose | None) -> None:
    assert draft_of(message).purpose is purpose


def test_debt_wins_over_later_purpose_groups() -> None:
    assert draft_of("cards and a car").purpose is Purpose.DEBT_CONSOLIDATION


@pytest.mark.parametrize(
    ("message", "employment"),
    [
        ("I'm employed.", Employment.EMPLOYED),
        ("I have a job.", Employment.EMPLOYED),
        ("I work in a shop.", Employment.EMPLOYED),
        ("I am self-employed.", Employment.SELF_EMPLOYED),
        ("I do freelance work.", Employment.SELF_EMPLOYED),
        ("I'm retired.", Employment.RETIRED),
        ("I'm unemployed.", Employment.UNEMPLOYED),
        ("I am not working.", Employment.UNEMPLOYED),
        ("I'm a student.", Employment.STUDENT),
        ("I enjoy sailing.", None),
    ],
)
def test_employment_rules(message: str, employment: Employment | None) -> None:
    assert draft_of(message).employment is employment
