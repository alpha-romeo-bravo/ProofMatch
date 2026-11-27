"""Eligibility prefilter: reason codes, credit band order, DTI and the quote term policy."""

from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest

from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.eligibility import (
    Eligible,
    Excluded,
    check_eligibility,
    quote_term,
)
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.loan_math import monthly_payment_cents

D = Decimal

ALL_STATES = frozenset({"CA", "NY", "TX", "WA"})
ALL_PURPOSES = frozenset(Purpose)
ALL_EMPLOYMENT = frozenset(Employment)


def make_rules(**overrides: Any) -> ProductRules:
    base: dict[str, Any] = {
        "partner_key": "partner-a",
        "product_key": "standard",
        "product_version_id": UUID(int=1),
        "version": 1,
        "name": "Standard Loan",
        "min_amount_cents": 100_000,
        "max_amount_cents": 5_000_000,
        "terms_months": (12, 24, 36, 48, 60),
        "min_credit_band": CreditBand.FAIR,
        "min_annual_income_cents": 2_400_000,
        "max_dti": D("0.43"),
        "allowed_states": ALL_STATES,
        "allowed_purposes": ALL_PURPOSES,
        "allowed_employment": ALL_EMPLOYMENT,
        "rate_min": D("8"),
        "rate_max": D("24"),
        "fee_pct_min": D("0"),
        "fee_pct_max": D("5"),
        "prepayment_penalty": False,
        "late_fee_cents": 2_500,
        "sponsored": False,
    }
    base.update(overrides)
    return ProductRules(**base)


def make_intent(**overrides: Any) -> Intent:
    base: dict[str, Any] = {
        "amount_cents": 1_000_000,
        "purpose": Purpose.DEBT_CONSOLIDATION,
        "credit_band": CreditBand.GOOD,
        "annual_income_cents": 7_200_000,
        "employment": Employment.EMPLOYED,
        "state": "CA",
        "monthly_debt_cents": 50_000,
    }
    base.update(overrides)
    return Intent(**base)


def reasons(result: Eligible | Excluded) -> frozenset[str]:
    assert isinstance(result, Excluded)
    return result.reason_codes


# --- the happy path -------------------------------------------------------------------------


def test_fully_matching_intent_is_a_likely_match_at_the_quote_term() -> None:
    result = check_eligibility(make_intent(preferred_term_months=48), make_rules())
    assert result == Eligible(match_status="likely", term_months=48)


def test_term_defaults_to_36_when_no_preference_is_given() -> None:
    result = check_eligibility(make_intent(), make_rules())
    assert result == Eligible(match_status="likely", term_months=36)


# --- one test per reason code ---------------------------------------------------------------


@pytest.mark.parametrize("amount", [99_999, 5_000_001])
def test_amount_outside_the_range_is_excluded(amount: int) -> None:
    result = check_eligibility(make_intent(amount_cents=amount, monthly_debt_cents=0), make_rules())
    assert reasons(result) == {"amount"}


@pytest.mark.parametrize("amount", [100_000, 5_000_000])
def test_amount_at_either_bound_is_eligible(amount: int) -> None:
    result = check_eligibility(make_intent(amount_cents=amount, monthly_debt_cents=0), make_rules())
    assert isinstance(result, Eligible)


@pytest.mark.parametrize("preferred", [6, 72, 84])
def test_preferred_term_outside_the_offered_range_is_excluded(preferred: int) -> None:
    result = check_eligibility(make_intent(preferred_term_months=preferred), make_rules())
    assert reasons(result) == {"term"}


@pytest.mark.parametrize("preferred", [12, 60, 30, 13])
def test_preferred_term_inside_the_offered_range_is_not_excluded(preferred: int) -> None:
    result = check_eligibility(make_intent(preferred_term_months=preferred), make_rules())
    assert isinstance(result, Eligible)


def test_credit_band_below_the_minimum_is_excluded() -> None:
    result = check_eligibility(make_intent(credit_band=CreditBand.POOR), make_rules())
    assert reasons(result) == {"credit_band"}


@pytest.mark.parametrize(
    ("band", "minimum", "eligible"),
    [
        (CreditBand.EXCELLENT, CreditBand.EXCELLENT, True),
        (CreditBand.GOOD, CreditBand.EXCELLENT, False),
        (CreditBand.EXCELLENT, CreditBand.GOOD, True),
        (CreditBand.GOOD, CreditBand.GOOD, True),
        (CreditBand.FAIR, CreditBand.GOOD, False),
        (CreditBand.FAIR, CreditBand.FAIR, True),
        (CreditBand.POOR, CreditBand.FAIR, False),
        (CreditBand.POOR, CreditBand.POOR, True),
        (CreditBand.EXCELLENT, CreditBand.POOR, True),
    ],
)
def test_credit_band_order_is_excellent_good_fair_poor(
    band: CreditBand, minimum: CreditBand, eligible: bool
) -> None:
    result = check_eligibility(make_intent(credit_band=band), make_rules(min_credit_band=minimum))
    assert isinstance(result, Eligible) is eligible
    if not eligible:
        assert reasons(result) == {"credit_band"}


def test_income_below_the_minimum_is_excluded() -> None:
    result = check_eligibility(
        make_intent(annual_income_cents=2_399_999, monthly_debt_cents=0), make_rules()
    )
    assert reasons(result) == {"income"}


def test_income_exactly_at_the_minimum_is_eligible() -> None:
    result = check_eligibility(
        make_intent(annual_income_cents=2_400_000, monthly_debt_cents=0), make_rules()
    )
    assert isinstance(result, Eligible)


def test_zero_income_is_an_income_exclusion_even_when_the_minimum_is_zero() -> None:
    rules = make_rules(min_annual_income_cents=0)
    result = check_eligibility(make_intent(annual_income_cents=0), rules)
    assert reasons(result) == {"income"}


def test_income_too_small_for_a_whole_monthly_amount_is_an_income_exclusion() -> None:
    rules = make_rules(min_annual_income_cents=0)
    result = check_eligibility(make_intent(annual_income_cents=11), rules)
    assert reasons(result) == {"income"}


def test_zero_income_skips_dti_instead_of_dividing_by_zero() -> None:
    rules = make_rules(min_annual_income_cents=0)
    result = check_eligibility(make_intent(annual_income_cents=0, monthly_debt_cents=10), rules)
    assert reasons(result) == {"income"}


def test_state_not_served_is_excluded() -> None:
    rules = make_rules(allowed_states=frozenset({"TX"}))
    assert reasons(check_eligibility(make_intent(state="CA"), rules)) == {"state"}


def test_purpose_not_allowed_is_excluded() -> None:
    rules = make_rules(allowed_purposes=frozenset({Purpose.MEDICAL}))
    assert reasons(check_eligibility(make_intent(), rules)) == {"purpose"}


def test_employment_not_allowed_is_excluded() -> None:
    rules = make_rules(allowed_employment=frozenset({Employment.RETIRED}))
    assert reasons(check_eligibility(make_intent(), rules)) == {"employment"}


# --- debt to income -------------------------------------------------------------------------


def _intent_with_dti_exactly_half(debt: int) -> tuple[Intent, ProductRules]:
    """An intent whose DTI at the product's highest rate and 36 months is exactly 0.5."""
    rules = make_rules(max_dti=D("0.5"), min_annual_income_cents=0)
    payment = monthly_payment_cents(1_000_000, rules.rate_max, 36)
    monthly_income = (debt + payment) * 2
    intent = make_intent(annual_income_cents=monthly_income * 12, monthly_debt_cents=debt)
    assert intent.monthly_income_cents == monthly_income
    return intent, rules


def test_dti_exactly_at_the_maximum_passes() -> None:
    intent, rules = _intent_with_dti_exactly_half(100_000)
    assert check_eligibility(intent, rules) == Eligible(match_status="likely", term_months=36)


def test_dti_one_cent_above_the_maximum_fails() -> None:
    intent, rules = _intent_with_dti_exactly_half(100_000)
    over = make_intent(annual_income_cents=intent.annual_income_cents, monthly_debt_cents=100_001)
    assert reasons(check_eligibility(over, rules)) == {"dti"}


def test_dti_one_cent_below_the_maximum_passes() -> None:
    intent, rules = _intent_with_dti_exactly_half(100_000)
    under = make_intent(annual_income_cents=intent.annual_income_cents, monthly_debt_cents=99_999)
    assert isinstance(check_eligibility(under, rules), Eligible)


def test_dti_uses_the_payment_at_the_highest_rate_and_the_quote_term() -> None:
    # A long term lowers the payment enough to pass; a short one does not.
    rules = make_rules(max_dti=D("0.15"), terms_months=(12, 84))
    base: dict[str, Any] = {"monthly_debt_cents": 0, "annual_income_cents": 6_000_000}
    long_term = check_eligibility(make_intent(preferred_term_months=84, **base), rules)
    short_term = check_eligibility(make_intent(preferred_term_months=12, **base), rules)
    assert isinstance(long_term, Eligible)
    assert reasons(short_term) == {"dti"}


def test_unknown_debt_skips_the_dti_check_and_marks_the_match_possible() -> None:
    intent = make_intent(monthly_debt_cents=None)
    result = check_eligibility(intent, make_rules(max_dti=D("0.0001")))
    assert result == Eligible(match_status="possible", term_months=36)


def test_zero_debt_is_known_and_checked() -> None:
    result = check_eligibility(make_intent(monthly_debt_cents=0), make_rules())
    assert result == Eligible(match_status="likely", term_months=36)


# --- unsure credit band ---------------------------------------------------------------------


def test_unsure_credit_band_is_treated_as_fair_and_is_only_possible() -> None:
    result = check_eligibility(make_intent(credit_band=CreditBand.UNSURE), make_rules())
    assert result == Eligible(match_status="possible", term_months=36)


def test_unsure_credit_band_is_excluded_where_fair_would_be() -> None:
    rules = make_rules(min_credit_band=CreditBand.GOOD)
    result = check_eligibility(make_intent(credit_band=CreditBand.UNSURE), rules)
    assert reasons(result) == {"credit_band"}


# --- collecting every reason ----------------------------------------------------------------


def test_all_failing_reasons_are_collected() -> None:
    rules = make_rules(
        allowed_states=frozenset({"TX"}),
        allowed_purposes=frozenset({Purpose.MEDICAL}),
        allowed_employment=frozenset({Employment.RETIRED}),
        min_credit_band=CreditBand.EXCELLENT,
        min_annual_income_cents=99_999_999,
        max_dti=D("0.01"),
    )
    intent = make_intent(
        amount_cents=9_999_999,
        preferred_term_months=84,
        credit_band=CreditBand.POOR,
    )
    assert reasons(check_eligibility(intent, rules)) == {
        "amount",
        "term",
        "credit_band",
        "income",
        "state",
        "purpose",
        "employment",
        "dti",
    }


def test_two_reasons_at_once() -> None:
    rules = make_rules(allowed_states=frozenset({"TX"}), min_credit_band=CreditBand.GOOD)
    result = check_eligibility(make_intent(credit_band=CreditBand.FAIR), rules)
    assert reasons(result) == {"state", "credit_band"}


# --- quote term policy ----------------------------------------------------------------------


def test_preferred_term_is_used_when_offered() -> None:
    assert quote_term(make_rules(), 24) == 24


def test_nearest_offered_term_is_used_when_the_preferred_is_not_offered() -> None:
    rules = make_rules(terms_months=(12, 36, 60))
    assert quote_term(rules, 30) == 36
    assert quote_term(rules, 50) == 60
    assert quote_term(rules, 5) == 12
    assert quote_term(rules, 84) == 60


def test_a_tie_between_two_offered_terms_picks_the_shorter() -> None:
    rules = make_rules(terms_months=(12, 36, 60))
    assert quote_term(rules, 24) == 12
    assert quote_term(rules, 48) == 36


def test_default_is_36_when_no_preference_and_36_is_offered() -> None:
    assert quote_term(make_rules(terms_months=(12, 36, 60)), None) == 36


def test_without_36_and_without_a_preference_the_middle_term_is_used() -> None:
    assert quote_term(make_rules(terms_months=(12, 24, 48, 60, 72)), None) == 48
    assert quote_term(make_rules(terms_months=(24,)), None) == 24
    # Even count: the lower of the two middle terms, consistent with the shorter-wins tie rule
    assert quote_term(make_rules(terms_months=(12, 24, 48, 60)), None) == 24


def test_check_eligibility_returns_the_quote_term() -> None:
    rules = make_rules(terms_months=(12, 36, 60))
    result = check_eligibility(make_intent(preferred_term_months=50), rules)
    assert result == Eligible(match_status="likely", term_months=60)
