"""Reading a message into an intent: every value must come from evidence in the message."""

from decimal import Decimal
from typing import Any

import pytest

from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.intent_draft import (
    FieldReading,
    IntentDraft,
    band_for_score,
    dropped_fields,
    missing_required,
    normalise_extraction,
    parse_money_cents,
    parse_months,
    parse_percent,
    parse_score,
)

MESSAGE = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair, I live in Texas."
)


def reading(value: str | None, evidence: str | None) -> FieldReading:
    return FieldReading(value, evidence)


def full_fields() -> dict[str, FieldReading]:
    return {
        "amount": reading("8000", "$8,000"),
        "purpose": reading("debt_consolidation", "pay off two cards"),
        "credit": reading("fair", "credit is fair"),
        "income": reading("4000", "4k a month"),
        "employment": reading("employed", "employed full time"),
        "state": reading("TX", "Texas"),
    }


def normalise(
    fields: dict[str, FieldReading], message: str = MESSAGE, period: str | None = "monthly"
) -> IntentDraft:
    return normalise_extraction(fields, message, income_period=period)


def one(name: str, value: str | None, evidence: str | None, message: str, **kw: Any) -> IntentDraft:
    return normalise({name: reading(value, evidence)}, message, kw.get("period"))


# --- the worked example ---------------------------------------------------------------


def test_the_worked_example_reads_every_required_field() -> None:
    draft = normalise(full_fields())

    assert draft == IntentDraft(
        amount_cents=800_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.FAIR,
        annual_income_cents=4_800_000,
        employment=Employment.EMPLOYED,
        state="TX",
    )
    assert missing_required(draft) == []
    assert draft.complete() == Intent(
        amount_cents=800_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.FAIR,
        annual_income_cents=4_800_000,
        employment=Employment.EMPLOYED,
        state="TX",
    )


def test_a_field_the_model_left_out_or_left_empty_is_just_missing() -> None:
    fields = full_fields()
    del fields["state"]
    fields["employment"] = reading(None, None)

    draft = normalise(fields)

    assert missing_required(draft) == ["employment", "state"]
    assert dropped_fields(fields, draft) == []


def test_missing_fields_come_back_in_question_order() -> None:
    assert missing_required(IntentDraft()) == [
        "amount",
        "purpose",
        "credit_band",
        "annual_income",
        "employment",
        "state",
    ]


def test_an_incomplete_draft_cannot_be_completed() -> None:
    with pytest.raises(ValueError, match="state"):
        IntentDraft(amount_cents=1).complete()


# --- evidence ---------------------------------------------------------------------------


def test_evidence_that_is_not_in_the_message_drops_the_field() -> None:
    fields = full_fields()
    fields["amount"] = reading("9000", "$9,000")

    draft = normalise(fields)

    assert draft.amount_cents is None
    assert dropped_fields(fields, draft) == ["amount"]


def test_evidence_is_matched_after_collapsing_whitespace_and_case() -> None:
    message = "I need  $5,000\nfor a   CAR."
    draft = one("amount", "5000", "$5,000 FOR a car", message)

    assert draft.amount_cents == 500_000


def test_a_field_with_a_value_but_no_evidence_is_dropped() -> None:
    fields = {"amount": reading("8000", None), "purpose": reading("medical", "   ")}

    draft = normalise(fields)

    assert draft.amount_cents is None
    assert draft.purpose is None
    assert dropped_fields(fields, draft) == ["amount", "purpose"]


def test_evidence_with_a_redaction_placeholder_is_dropped() -> None:
    message = "Call me on [PHONE], I need $3,000 for dental work."
    draft = one("amount", "3000", "[PHONE], I need $3,000", message)

    assert draft.amount_cents is None


# --- money ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "cents"),
    [
        ("$8,000", 800_000),
        ("8000", 800_000),
        ("8k", 800_000),
        ("8K", 800_000),
        ("8.5k", 850_000),
        ("8 thousand", 800_000),
        ("3 grand", 300_000),
        ("2.5 grand", 250_000),
        ("3 Grand", 300_000),
        ("$3 grand", 300_000),
        ("$4,000.50", 400_050),
        ("about $12,500 or so.", 1_250_000),
        ("$0", 0),
    ],
)
def test_money_forms(text: str, cents: int) -> None:
    assert parse_money_cents(text) == cents


@pytest.mark.parametrize(
    "text",
    [
        "",
        "a lot",
        "$8,000 and $9,000",
        "8,000 over 36 months",
        "$1.005",
        "$99,999,999,999",
    ],
)
def test_money_that_is_not_exactly_one_number_is_refused(text: str) -> None:
    assert parse_money_cents(text) is None


def test_a_k_inside_a_word_is_not_thousands() -> None:
    assert parse_money_cents("4 kids") == 400


def test_grand_inside_a_word_is_not_thousands() -> None:
    assert parse_money_cents("4 grandchildren") == 400
    assert parse_money_cents("2 grandma") == 200


def test_the_value_comes_from_the_evidence_not_from_the_model() -> None:
    message = "I need $8,000 for a roof."

    draft = one("amount", "80000", "$8,000", message)

    assert draft.amount_cents == 800_000


def test_a_zero_amount_is_out_of_range() -> None:
    assert one("amount", "0", "$0", "I need $0 for a roof.").amount_cents is None


def test_monthly_income_becomes_annual() -> None:
    draft = one("income", "4000", "4k a month", "I make 4k a month.", period="monthly")

    assert draft.annual_income_cents == 4_800_000


def test_annual_income_is_kept_as_it_is() -> None:
    draft = one("income", "48000", "$48,000 a year", "I earn $48,000 a year.", period="annual")

    assert draft.annual_income_cents == 4_800_000


def test_the_evidence_decides_the_period_when_it_names_one() -> None:
    draft = one("income", "48000", "$4,000 per month", "I get $4,000 per month.", period="annual")

    assert draft.annual_income_cents == 4_800_000


def test_the_evidence_can_say_a_year_when_the_model_said_month() -> None:
    draft = one("income", "4000", "48k annually", "I earn 48k annually.", period="monthly")

    assert draft.annual_income_cents == 4_800_000


def test_the_model_period_is_used_when_the_evidence_names_none() -> None:
    message = "My income is 4k."

    assert one("income", "4k", "4k", message, period="monthly").annual_income_cents == 4_800_000
    assert one("income", "4k", "4k", message, period="annual").annual_income_cents == 400_000


def test_income_with_no_period_anywhere_is_dropped() -> None:
    assert one("income", "4k", "4k", "My income is 4k.", period=None).annual_income_cents is None


@pytest.mark.parametrize("evidence", ["$20 an hour", "$900 weekly"])
def test_hourly_and_weekly_income_is_dropped(evidence: str) -> None:
    assert (
        one("income", "x", evidence, f"I make {evidence}.", period="monthly").annual_income_cents
        is None
    )


def test_annual_income_out_of_range_is_dropped() -> None:
    evidence = "90,000,000 a month"

    assert (
        one("income", "x", evidence, f"I make {evidence}.", period="monthly").annual_income_cents
        is None
    )


def test_optional_money_fields_are_read_from_their_evidence() -> None:
    message = "Debts cost me $300 a month and I can pay at most $450.50 monthly."
    fields = {
        "monthly_debt": reading("999", "$300 a month"),
        "max_monthly_payment": reading("1", "$450.50 monthly"),
    }

    draft = normalise(fields, message)

    assert draft.monthly_debt_cents == 30_000
    assert draft.max_monthly_payment_cents == 45_050


def test_a_zero_monthly_payment_limit_is_out_of_range() -> None:
    draft = one("max_monthly_payment", "0", "$0", "I can pay $0.", period=None)

    assert draft.max_monthly_payment_cents is None


# --- term, rate, score --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "months"),
    [
        ("36 months", 36),
        ("3 years", 36),
        ("1 year", 12),
        ("5 yrs", 60),
        ("24", 24),
        ("2.5 years", 30),
        ("18 mos", 18),
    ],
)
def test_term_forms(text: str, months: int) -> None:
    assert parse_months(text) == months


@pytest.mark.parametrize(
    "text", ["", "soon", "0 months", "3 or 4 years", "1000 months", "2.3 months"]
)
def test_terms_that_cannot_be_read_are_refused(text: str) -> None:
    assert parse_months(text) is None


@pytest.mark.parametrize(
    ("text", "percent"),
    [("22.5%", Decimal("22.5")), ("19 percent", Decimal("19")), ("a 0% rate", Decimal(0))],
)
def test_percent_forms(text: str, percent: Decimal) -> None:
    assert parse_percent(text) == percent


@pytest.mark.parametrize("text", ["", "high", "5% and 6%", "250%"])
def test_percent_that_cannot_be_read_is_refused(text: str) -> None:
    assert parse_percent(text) is None


def test_term_and_current_rate_fields_are_read_from_evidence() -> None:
    message = "Over 3 years please. My cards charge 24.9% now."
    fields = {
        "preferred_term": reading("60", "3 years"),
        "current_debt_apr": reading("1", "24.9%"),
    }

    draft = normalise(fields, message)

    assert draft.preferred_term_months == 36
    assert draft.current_debt_apr == Decimal("24.9")


@pytest.mark.parametrize(
    ("score", "band"),
    [
        (850, CreditBand.EXCELLENT),
        (720, CreditBand.EXCELLENT),
        (719, CreditBand.GOOD),
        (690, CreditBand.GOOD),
        (689, CreditBand.FAIR),
        (630, CreditBand.FAIR),
        (629, CreditBand.POOR),
        (300, CreditBand.POOR),
    ],
)
def test_score_boundaries(score: int, band: CreditBand) -> None:
    assert band_for_score(score) is band


@pytest.mark.parametrize(
    ("text", "score"),
    [("score 700", 700), ("700", 700), ("300", 300), ("850", 850)],
)
def test_scores(text: str, score: int) -> None:
    assert parse_score(text) == score


@pytest.mark.parametrize("text", ["", "299", "851", "700 or 710", "70.5", "good"])
def test_scores_out_of_range_or_unclear_are_refused(text: str) -> None:
    assert parse_score(text) is None


def test_a_score_becomes_a_band() -> None:
    assert one("credit", "700", "score 700", "My credit score 700.").credit_band is CreditBand.GOOD


def test_a_score_that_is_not_a_score_drops_the_field() -> None:
    assert one("credit", "fair", "fair, 2 cards", "Credit is fair, 2 cards.").credit_band is None


def test_a_band_word_must_appear_in_the_evidence() -> None:
    message = "My credit is fine."

    assert one("credit", "good", "credit is fine", message).credit_band is None
    assert one("credit", "fair", "credit is fine", message).credit_band is None


def test_a_band_word_in_the_evidence_is_accepted() -> None:
    assert one("credit", "good", "Credit: good", "Credit: good.").credit_band is CreditBand.GOOD


def test_evidence_naming_two_bands_is_dropped() -> None:
    assert one("credit", "fair", "fair to good", "Credit is fair to good.").credit_band is None


def test_a_score_that_disagrees_with_a_band_word_is_dropped() -> None:
    assert (
        one("credit", "excellent", "excellent, 600", "Credit excellent, 600.").credit_band is None
    )


def test_a_score_that_agrees_with_a_band_word_is_kept() -> None:
    assert one("credit", "fair", "fair, 650", "Credit fair, 650.").credit_band is CreditBand.FAIR


def test_not_sure_about_credit_is_unsure() -> None:
    message = "I am not sure about my credit."

    assert (
        one("credit", "unsure", "not sure about my credit", message).credit_band
        is CreditBand.UNSURE
    )


def test_an_unknown_band_word_is_dropped() -> None:
    assert one("credit", "stellar", "stellar", "My credit is stellar.").credit_band is None


# --- state --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "evidence", "code"),
    [
        ("TX", "Texas", "TX"),
        ("Texas", "Texas", "TX"),
        ("tx", "tx", "TX"),
        ("TX", "TX", "TX"),
        ("TX", "Austin, TX", "TX"),
        ("TX", "live in TEXAS", "TX"),
        ("VA", "Virginia", "VA"),
        ("WV", "West Virginia", "WV"),
        ("DC", "District of Columbia", "DC"),
        ("NY", "New York", "NY"),
    ],
)
def test_states_are_read_as_codes(value: str, evidence: str, code: str) -> None:
    assert one("state", value, evidence, f"I live in {evidence}.").state == code


def test_west_virginia_is_not_virginia() -> None:
    assert one("state", "VA", "West Virginia", "I live in West Virginia.").state is None


def test_a_city_is_not_a_state() -> None:
    assert one("state", "TX", "Austin", "I live in Austin.").state is None


def test_a_state_name_the_evidence_does_not_hold_is_dropped() -> None:
    assert one("state", "OH", "Texas", "I live in Texas.").state is None


def test_two_states_in_the_evidence_are_ambiguous() -> None:
    assert one("state", "TX", "Texas or Ohio", "Texas or Ohio.").state is None


def test_an_unknown_state_word_is_dropped() -> None:
    assert one("state", "Narnia", "Narnia", "I live in Narnia.").state is None
    assert one("state", None, "Texas", "I live in Texas.").state is None


def test_a_common_word_is_not_a_state_code_unless_written_in_capitals() -> None:
    message = "I live in Ohio and work in sales."

    assert one("state", "IN", "live in Ohio", message).state is None
    assert one("state", "OH", "live in Ohio", message).state == "OH"
    assert one("state", "IN", "in IN", "I live in IN.").state == "IN"
    assert one("state", "OR", "Portland, or", "Portland, or so.").state is None


# --- purpose and employment -------------------------------------------------------------


def test_purpose_and_employment_need_a_known_value_and_evidence() -> None:
    message = "I need money for the roof. I work at a shop."
    fields = {
        "purpose": reading("home_improvement", "for the roof"),
        "employment": reading("employed", "I work at a shop"),
    }

    draft = normalise(fields, message)

    assert draft.purpose is Purpose.HOME_IMPROVEMENT
    assert draft.employment is Employment.EMPLOYED


def test_an_unknown_purpose_or_employment_is_dropped() -> None:
    message = "I need money for a boat. I do odd jobs."
    fields = {"purpose": reading("boat", "for a boat"), "employment": reading(None, "odd jobs")}

    draft = normalise(fields, message)

    assert draft.purpose is None
    assert draft.employment is None
    assert dropped_fields(fields, draft) == ["purpose", "employment"]


def test_a_non_text_value_is_treated_as_unknown() -> None:
    message = "I need a roof."
    draft = normalise({"purpose": FieldReading(5, "a roof")}, message)  # type: ignore[arg-type]

    assert draft.purpose is None


# --- storage ----------------------------------------------------------------------------


def test_a_draft_round_trips_through_plain_values() -> None:
    draft = IntentDraft(
        amount_cents=800_000,
        purpose=Purpose.MEDICAL,
        credit_band=CreditBand.GOOD,
        employment=Employment.RETIRED,
        monthly_debt_cents=1,
        preferred_term_months=36,
        max_monthly_payment_cents=2,
        current_debt_apr=Decimal("22.50"),
    )

    plain = draft.to_plain()

    assert plain["current_debt_apr"] == "22.5"
    assert plain["purpose"] == "medical"
    assert plain["state"] is None
    assert IntentDraft.from_plain(plain) == draft


def test_an_empty_plain_draft_is_an_empty_draft() -> None:
    assert IntentDraft.from_plain({}) == IntentDraft()
    assert IntentDraft.from_plain(IntentDraft().to_plain()) == IntentDraft()


@pytest.mark.parametrize(
    "plain",
    [
        {"amount_cents": 0},
        {"amount_cents": True},
        {"amount_cents": "5"},
        {"annual_income_cents": -1},
        {"purpose": "boat"},
        {"credit_band": 3},
        {"state": "ZZ"},
        {"state": 7},
        {"current_debt_apr": "abc"},
        {"current_debt_apr": "-1"},
        {"current_debt_apr": "NaN"},
        {"current_debt_apr": 5},
    ],
)
def test_a_malformed_stored_draft_is_refused(plain: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        IntentDraft.from_plain(plain)


def test_a_state_in_a_stored_draft_is_normalised() -> None:
    assert IntentDraft.from_plain({"state": " tx "}).state == "TX"


def test_answers_replace_the_fields_they_give_and_leave_the_rest() -> None:
    known = IntentDraft(
        amount_cents=800_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.FAIR,
        monthly_debt_cents=20_000,
    )
    answers = IntentDraft(
        purpose=Purpose.MEDICAL,
        state="tx",
        employment=Employment.RETIRED,
        current_debt_apr=Decimal("19.5"),
    )

    merged = known.with_answers(answers)

    assert merged == IntentDraft(
        amount_cents=800_000,
        purpose=Purpose.MEDICAL,
        credit_band=CreditBand.FAIR,
        employment=Employment.RETIRED,
        state="TX",
        monthly_debt_cents=20_000,
        current_debt_apr=Decimal("19.5"),
    )
    assert known.purpose is Purpose.DEBT_CONSOLIDATION and known.state is None


def test_every_field_of_the_answers_can_replace_its_counterpart() -> None:
    known = IntentDraft(
        amount_cents=1,
        purpose=Purpose.OTHER,
        credit_band=CreditBand.POOR,
        annual_income_cents=0,
        employment=Employment.STUDENT,
        state="AK",
        monthly_debt_cents=0,
        preferred_term_months=1,
        max_monthly_payment_cents=1,
        current_debt_apr=Decimal(0),
    )
    answers = IntentDraft(
        amount_cents=2,
        purpose=Purpose.MEDICAL,
        credit_band=CreditBand.GOOD,
        annual_income_cents=3,
        employment=Employment.EMPLOYED,
        state="TX",
        monthly_debt_cents=4,
        preferred_term_months=5,
        max_monthly_payment_cents=6,
        current_debt_apr=Decimal(7),
    )

    assert known.with_answers(answers) == answers


def test_empty_answers_keep_everything() -> None:
    known = IntentDraft(amount_cents=800_000, state="TX")

    assert known.with_answers(IntentDraft()) == known
