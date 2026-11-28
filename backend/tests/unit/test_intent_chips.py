"""Chips are written by the server from the validated intent, never from model text."""

from decimal import Decimal

from proofmatch.application.chips import format_dollars, intent_chips
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.intent_draft import IntentDraft


def _intent(**overrides: object) -> Intent:
    values: dict[str, object] = {
        "amount_cents": 800_000,
        "purpose": Purpose.DEBT_CONSOLIDATION,
        "credit_band": CreditBand.FAIR,
        "annual_income_cents": 4_800_000,
        "employment": Employment.EMPLOYED,
        "state": "TX",
    }
    values.update(overrides)
    return Intent(**values)  # type: ignore[arg-type]


def test_required_fields_become_chips_in_a_stable_order() -> None:
    assert intent_chips(_intent()) == [
        {"field": "amount", "label": "Amount", "value": "$8,000"},
        {"field": "purpose", "label": "Purpose", "value": "Debt consolidation"},
        {"field": "annual_income", "label": "Income", "value": "$48,000 per year"},
        {"field": "credit_band", "label": "Credit", "value": "Fair credit"},
        {"field": "employment", "label": "Employment", "value": "Employed"},
        {"field": "state", "label": "State", "value": "TX"},
    ]


def test_optional_fields_appear_only_when_present() -> None:
    chips = intent_chips(
        _intent(
            monthly_debt_cents=30_000,
            preferred_term_months=36,
            max_monthly_payment_cents=40_050,
            current_debt_apr=Decimal("22.50"),
        )
    )
    assert [chip["field"] for chip in chips][6:] == [
        "monthly_debt",
        "preferred_term",
        "max_monthly_payment",
        "current_debt_apr",
    ]
    values = {chip["field"]: chip["value"] for chip in chips}
    assert values["monthly_debt"] == "$300 per month in debt payments"
    assert values["preferred_term"] == "36 months"
    assert values["max_monthly_payment"] == "Up to $400.50 per month"
    assert values["current_debt_apr"] == "22.5% on current debt"


def test_every_credit_band_and_employment_has_plain_wording() -> None:
    credit = {band: intent_chips(_intent(credit_band=band))[3]["value"] for band in CreditBand}
    assert credit[CreditBand.UNSURE] == "Credit not sure"
    assert credit[CreditBand.EXCELLENT] == "Excellent credit"
    employment = {e: intent_chips(_intent(employment=e))[4]["value"] for e in Employment}
    assert employment[Employment.SELF_EMPLOYED] == "Self-employed"
    assert len(set(employment.values())) == len(Employment)


def test_format_dollars_groups_thousands_and_shows_cents_only_when_needed() -> None:
    assert format_dollars(0) == "$0"
    assert format_dollars(800_000) == "$8,000"
    assert format_dollars(123_456_789) == "$1,234,567.89"
    assert format_dollars(5) == "$0.05"


def test_a_draft_gets_chips_only_for_the_fields_it_has() -> None:
    draft = IntentDraft(
        amount_cents=800_000,
        credit_band=CreditBand.FAIR,
        state="TX",
        preferred_term_months=36,
    )

    assert intent_chips(draft) == [
        {"field": "amount", "label": "Amount", "value": "$8,000"},
        {"field": "credit_band", "label": "Credit", "value": "Fair credit"},
        {"field": "state", "label": "State", "value": "TX"},
        {"field": "preferred_term", "label": "Term", "value": "36 months"},
    ]
    assert intent_chips(IntentDraft()) == []
