"""Loan math: exact figures, edge cases and properties."""

import dataclasses
import decimal
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proofmatch.domain.loan_math import (
    LoanFigures,
    Payoff,
    apr_pct,
    fee_cents,
    monthly_payment_cents,
    payoff_with_extra,
    price_loan,
)
from proofmatch.domain.money import round_half_up_cents
from tests.fake_pipeline import DEMO_OFFERS, DEMO_PRINCIPAL_CENTS, DemoOffer

DOMAIN_DIR = Path(__file__).resolve().parents[3] / "src" / "proofmatch" / "domain"

D = Decimal


# --- rounding -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (D("0"), 0),
        (D("0.49"), 0),
        (D("0.5"), 1),
        (D("1.5"), 2),
        (D("2.5"), 3),
        (D("2.4999999999"), 2),
        (D("1234.5"), 1235),
        (D("-0.5"), -1),
    ],
)
def test_round_half_up_cents(value: Decimal, expected: int) -> None:
    assert round_half_up_cents(value) == expected
    assert type(round_half_up_cents(value)) is int


# --- payment and fee ----------------------------------------------------------------------


def test_payment_for_the_documented_vector() -> None:
    assert monthly_payment_cents(1_000_000, D("12"), 36) == 33_214


def test_zero_rate_payment_is_principal_over_months_half_up() -> None:
    assert monthly_payment_cents(1_200_000, D("0"), 12) == 100_000
    # 100_000 / 12 = 8333.33...
    assert monthly_payment_cents(100_000, D("0"), 12) == 8_333
    # 100_005 / 10 = 10000.5 exactly: half up
    assert monthly_payment_cents(100_005, D("0"), 10) == 10_001
    # 100_004 / 10 = 10000.4
    assert monthly_payment_cents(100_004, D("0"), 10) == 10_000


def test_payment_rounds_exactly_at_half_a_cent_upwards() -> None:
    # 25 cents over 2 months at 0% is exactly 12.5 cents.
    assert monthly_payment_cents(25, D("0"), 2) == 13
    assert monthly_payment_cents(24, D("0"), 2) == 12


@pytest.mark.parametrize("months", [1, 84])
def test_payment_at_term_extremes(months: int) -> None:
    payment = monthly_payment_cents(10_000_000, D("36"), months)
    assert payment * months >= 10_000_000


def test_payment_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="principal_cents"):
        monthly_payment_cents(0, D("12"), 36)
    with pytest.raises(ValueError, match="months"):
        monthly_payment_cents(100_000, D("12"), 0)
    with pytest.raises(ValueError, match="annual_rate_pct"):
        monthly_payment_cents(100_000, D("-1"), 12)


def test_fee_is_a_percentage_of_principal_half_up() -> None:
    assert fee_cents(1_000_000, D("5")) == 50_000
    assert fee_cents(1_000_000, D("0")) == 0
    # 5% of 10 cents = 0.5 cents: half up
    assert fee_cents(10, D("5")) == 1
    # 4.9% of 10 cents = 0.49 cents
    assert fee_cents(10, D("4.9")) == 0
    assert fee_cents(800_000, D("3")) == 24_000


def test_fee_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="fee_pct"):
        fee_cents(100_000, D("-0.1"))
    with pytest.raises(ValueError, match="principal_cents"):
        fee_cents(-1, D("1"))


# --- apr ----------------------------------------------------------------------------------


def test_apr_for_the_documented_vector() -> None:
    assert apr_pct(950_000, 33_214, 36) == D("15.605")


def test_apr_is_zero_when_payments_just_repay_the_net() -> None:
    assert apr_pct(1_200_000, 100_000, 12) == D("0.000")


def test_apr_is_zero_when_rounding_leaves_payments_short_of_the_net() -> None:
    # 100_004 over 10 months rounds to 10_000: 4 cents short; the rate cannot be negative.
    assert apr_pct(100_004, 10_000, 10) == D("0.000")


def test_apr_result_has_three_decimal_places() -> None:
    result = apr_pct(950_000, 33_214, 36)
    assert result.as_tuple().exponent == -3


def test_apr_at_the_upper_search_bound() -> None:
    # Payments so large relative to the net that the answer is beyond the 200% ceiling.
    assert apr_pct(1_000, 10_000, 12) == D("200.000")


def test_apr_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="net_received_cents"):
        apr_pct(0, 100, 12)
    with pytest.raises(ValueError, match="monthly_payment_cents"):
        apr_pct(1_000, 0, 12)
    with pytest.raises(ValueError, match="months"):
        apr_pct(1_000, 100, 0)


# --- price_loan ---------------------------------------------------------------------------


def test_price_loan_documented_vector() -> None:
    figures = price_loan(1_000_000, D("12"), D("5"), 36)
    assert figures == LoanFigures(
        amount_cents=1_000_000,
        term_months=36,
        interest_rate=D("12"),
        fee_cents=50_000,
        net_received_cents=950_000,
        monthly_payment_cents=33_214,
        total_paid_cents=1_195_704,
        total_cost_cents=245_704,
        apr=D("15.605"),
    )


def test_loan_figures_are_frozen() -> None:
    figures = price_loan(1_000_000, D("12"), D("5"), 36)
    with pytest.raises(dataclasses.FrozenInstanceError):
        figures.fee_cents = 0  # type: ignore[misc]


@pytest.mark.parametrize("offer", DEMO_OFFERS, ids=lambda offer: offer.partner_key)
def test_price_loan_reproduces_the_demo_offers(offer: DemoOffer) -> None:
    fee_pct = D(offer.fee_cents) * 100 / D(DEMO_PRINCIPAL_CENTS)
    figures = price_loan(DEMO_PRINCIPAL_CENTS, offer.rate_percent, fee_pct, offer.term_months)
    assert figures.fee_cents == offer.fee_cents
    assert figures.net_received_cents == offer.net_received_cents
    assert figures.monthly_payment_cents == offer.monthly_payment_cents
    assert figures.total_cost_cents == offer.total_cost_cents
    assert figures.apr == offer.apr


def test_zero_rate_zero_fee_has_zero_apr() -> None:
    figures = price_loan(1_200_000, D("0"), D("0"), 12)
    assert figures.monthly_payment_cents == 100_000
    assert figures.fee_cents == 0
    assert figures.total_cost_cents == 0
    assert figures.apr == D("0.000")


def test_zero_rate_with_a_fee_has_a_positive_apr() -> None:
    figures = price_loan(1_200_000, D("0"), D("5"), 12)
    assert figures.fee_cents == 60_000
    assert figures.total_cost_cents == 60_000
    assert figures.apr > 0


def test_fee_at_the_cap_and_maximum_amount_and_longest_term() -> None:
    figures = price_loan(10_000_000, D("36"), D("10"), 84)
    assert figures.fee_cents == 1_000_000
    assert figures.net_received_cents == 9_000_000
    assert figures.total_cost_cents == figures.total_paid_cents - 9_000_000
    assert figures.apr > D("36")


def test_minimum_amount_and_shortest_term() -> None:
    figures = price_loan(100_000, D("0"), D("0"), 12)
    assert figures.monthly_payment_cents == 8_333
    assert figures.total_paid_cents == 99_996
    assert figures.apr == D("0.000")


def test_price_loan_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="fee_pct"):
        price_loan(100_000, D("12"), D("100"), 12)
    with pytest.raises(ValueError, match="principal_cents"):
        price_loan(0, D("12"), D("1"), 12)


def test_price_loan_does_not_touch_the_global_decimal_context() -> None:
    before = decimal.getcontext().prec
    price_loan(1_000_000, D("12"), D("5"), 36)
    assert decimal.getcontext().prec == before


# --- properties ---------------------------------------------------------------------------

amounts = st.integers(min_value=100_000, max_value=10_000_000)
rates = st.decimals(min_value=D("0"), max_value=D("36"), places=3)
fees = st.decimals(min_value=D("0"), max_value=D("10"), places=2)
terms = st.integers(min_value=12, max_value=84)


@settings(max_examples=300, deadline=None)
@given(amounts, rates, fees, terms)
def test_figures_are_consistent(amount: int, rate: Decimal, fee: Decimal, months: int) -> None:
    figures = price_loan(amount, rate, fee, months)
    assert figures.net_received_cents == amount - figures.fee_cents
    assert figures.total_paid_cents == figures.monthly_payment_cents * months
    assert figures.total_cost_cents == figures.total_paid_cents - figures.net_received_cents
    assert figures.amount_cents == amount
    assert figures.term_months == months
    assert figures.interest_rate == rate
    assert type(figures.fee_cents) is int
    assert type(figures.monthly_payment_cents) is int
    assert type(figures.total_cost_cents) is int
    assert isinstance(figures.apr, Decimal)
    assert figures.apr.as_tuple().exponent == -3


@settings(max_examples=300, deadline=None)
@given(amounts, rates, terms)
def test_payments_cover_the_principal_up_to_rounding(
    amount: int, rate: Decimal, months: int
) -> None:
    payment = monthly_payment_cents(amount, rate, months)
    # Each payment is rounded to the nearest cent, so the total can fall short of the principal
    # by at most half a cent per month; with a positive rate the shortfall never occurs
    # because the interest dwarfs it.
    assert payment * months >= amount - (months + 1) // 2
    if rate >= D("1"):
        assert payment * months >= amount


@settings(max_examples=300, deadline=None)
@given(amounts, rates, st.decimals(min_value=D("0.5"), max_value=D("10"), places=2), terms)
def test_apr_is_at_least_the_rate_when_there_is_a_fee(
    amount: int, rate: Decimal, fee: Decimal, months: int
) -> None:
    figures = price_loan(amount, rate, fee, months)
    assert figures.fee_cents > 0
    assert figures.apr >= rate


@settings(max_examples=300, deadline=None)
@given(st.integers(min_value=1_000_000, max_value=10_000_000), rates, terms)
def test_apr_equals_the_rate_when_there_is_no_fee(amount: int, rate: Decimal, months: int) -> None:
    figures = price_loan(amount, rate, D("0"), months)
    assert figures.fee_cents == 0
    assert abs(figures.apr - rate) <= D("0.001")


@settings(max_examples=300, deadline=None)
@given(amounts, rates, terms)
def test_apr_without_a_fee_is_close_to_the_rate_even_for_small_loans(
    amount: int, rate: Decimal, months: int
) -> None:
    # The payment is a whole number of cents, so on the smallest loans the solved rate can drift
    # from the nominal one by a little more than the third decimal (about 0.011 at worst).
    figures = price_loan(amount, rate, D("0"), months)
    assert abs(figures.apr - rate) <= D("0.02")


@settings(max_examples=100, deadline=None)
@given(amounts, rates, fees, terms)
def test_higher_fee_never_lowers_the_apr_for_the_same_terms(
    amount: int, rate: Decimal, fee: Decimal, months: int
) -> None:
    low = price_loan(amount, rate, fee, months)
    high = price_loan(amount, rate, fee + D("1"), months)
    assert high.apr >= low.apr
    assert high.net_received_cents <= low.net_received_cents


# --- payoff with extra payments -----------------------------------------------------------


def test_payoff_without_extra_takes_the_scheduled_term() -> None:
    payoff = payoff_with_extra(1_000_000, D("12"), 36, 0)

    assert payoff.months_to_payoff == 36
    quote_interest = monthly_payment_cents(1_000_000, D("12"), 36) * 36 - 1_000_000
    assert abs(payoff.total_interest_cents - quote_interest) <= 36


def test_payoff_with_extra_documented_vector() -> None:
    payoff = payoff_with_extra(1_000_000, D("12"), 36, 10_000)

    assert payoff.months_to_payoff == 27
    assert payoff.total_interest_cents == 143_093
    assert type(payoff.months_to_payoff) is int
    assert type(payoff.total_interest_cents) is int


def test_payoff_at_a_zero_rate_has_no_interest() -> None:
    assert payoff_with_extra(1_200_000, D("0"), 12, 0) == Payoff(12, 0)
    assert payoff_with_extra(1_200_000, D("0"), 12, 100_000) == Payoff(6, 0)


def test_extra_larger_than_the_balance_pays_off_in_one_month() -> None:
    payoff = payoff_with_extra(100_000, D("12"), 24, 10_000_000)

    assert payoff.months_to_payoff == 1
    assert payoff.total_interest_cents == 1_000


def test_payoff_figures_are_frozen() -> None:
    payoff = payoff_with_extra(100_000, D("12"), 24, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        payoff.months_to_payoff = 1  # type: ignore[misc]


def test_payoff_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="principal_cents"):
        payoff_with_extra(0, D("12"), 36, 0)
    with pytest.raises(ValueError, match="months"):
        payoff_with_extra(100_000, D("12"), 0, 0)
    with pytest.raises(ValueError, match="extra_monthly_cents"):
        payoff_with_extra(100_000, D("12"), 36, -1)
    with pytest.raises(ValueError, match="annual_rate_pct"):
        payoff_with_extra(100_000, D("-1"), 36, 0)


@settings(max_examples=200, deadline=None)
@given(amounts, rates, terms)
def test_payoff_without_extra_matches_the_quote(amount: int, rate: Decimal, months: int) -> None:
    payoff = payoff_with_extra(amount, rate, months, 0)
    quote_interest = monthly_payment_cents(amount, rate, months) * months - amount

    assert payoff.months_to_payoff == months
    # Each month's rounding, up to a cent between the payment and the interest, carries
    # forward at the monthly rate, so the gap is at most the future value of one cent a month.
    monthly_rate = rate / 1200
    growth = sum((1 + monthly_rate) ** k for k in range(months))
    assert abs(payoff.total_interest_cents - quote_interest) <= growth


@settings(max_examples=200, deadline=None)
@given(amounts, rates, terms, st.integers(min_value=0, max_value=200_000), st.integers(1, 100_000))
def test_more_extra_never_takes_longer_or_costs_more(
    amount: int, rate: Decimal, months: int, extra: int, more: int
) -> None:
    base = payoff_with_extra(amount, rate, months, extra)
    faster = payoff_with_extra(amount, rate, months, extra + more)

    assert faster.months_to_payoff <= base.months_to_payoff <= months
    assert faster.total_interest_cents <= base.total_interest_cents


@settings(max_examples=100, deadline=None)
@given(amounts, rates, terms, st.integers(min_value=1, max_value=200_000))
def test_extra_payments_shorten_the_loan_and_never_add_interest(
    amount: int, rate: Decimal, months: int, extra: int
) -> None:
    scheduled = payoff_with_extra(amount, rate, months, 0)
    quicker = payoff_with_extra(amount, rate, months, extra)

    assert quicker.months_to_payoff <= scheduled.months_to_payoff
    assert quicker.total_interest_cents <= scheduled.total_interest_cents


# --- no floats in the domain --------------------------------------------------------------


def test_domain_source_never_calls_float() -> None:
    offenders = [
        path.name
        for path in sorted(DOMAIN_DIR.glob("*.py"))
        if "float(" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []
