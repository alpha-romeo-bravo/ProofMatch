"""Follow-up vocabulary, the number check and the payment simulation."""

import dataclasses
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proofmatch.domain.followup import (
    DECLINE_NOT_FOUND,
    DECLINE_UNVERIFIED,
    FollowUpStatus,
    Simulation,
    SimulationRefused,
    ToolName,
    UnverifiedReason,
    numbers_in,
    simulate,
)
from proofmatch.domain.loan_math import LoanFigures, monthly_payment_cents, price_loan

D = Decimal

DOMAIN_DIR = Path(__file__).resolve().parents[3] / "src" / "proofmatch" / "domain"
OFFERED = (12, 24, 36, 48, 60)


def quote(*, amount: int = 1_000_000, term: int = 36, rate: str = "12") -> LoanFigures:
    return price_loan(amount, D(rate), D("2.5"), term)


# --- vocabulary ---------------------------------------------------------------------------


def test_decline_copy_is_exact() -> None:
    assert DECLINE_UNVERIFIED == "I couldn't verify an answer to that."
    assert DECLINE_NOT_FOUND == "The documents don't say."


def test_statuses_reasons_and_tools_carry_their_wire_names() -> None:
    assert [status.value for status in FollowUpStatus] == ["answered", "not_found", "unverified"]
    assert [reason.value for reason in UnverifiedReason] == [
        "turn_limit",
        "deadline",
        "token_cap",
        "invalid_action",
        "all_blocked",
        "model_unavailable",
        "judge_unavailable",
        "daily_cap_reached",
    ]
    assert [tool.value for tool in ToolName] == [
        "get_offer_facts",
        "search_product_terms",
        "simulate_payment",
        "submit_answer",
    ]
    assert str(FollowUpStatus.ANSWERED) == "answered"
    assert str(UnverifiedReason.TURN_LIMIT) == "turn_limit"
    assert str(ToolName.SUBMIT_ANSWER) == "submit_answer"


# --- numbers in a question ----------------------------------------------------------------


def test_numbers_in_reads_money_and_months() -> None:
    assert numbers_in("I could pay $1,200 more, maybe 48 months") == frozenset({1200, 48})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("8000", {8000}),
        ("8,000", {8000}),
        ("$8,000", {8000}),
        ("$8,000.00", {8000}),
        ("1,200,000 dollars", {1_200_000}),
        ("about 4k", {4000}),
        ("about 4K a year", {4000}),
        ("1.5k", {1500}),
        ("1.250k", {1250}),
        ("2.5", set()),
        ("$8,000.50", set()),
        ("1.2345k", set()),
        ("a 3.5% rate", set()),
        ("twelve months or 3 years", {3}),
        ("4 kids", {4}),
        ("4kids", {4}),
        ("1234,567", {1234, 567}),
        ("12, 24 and 36", {12, 24, 36}),
        ("ends with $9.", {9}),
    ],
)
def test_numbers_in_reads_whole_numbers_only(text: str, expected: set[int]) -> None:
    assert numbers_in(text) == frozenset(expected)


def test_numbers_in_a_question_without_digits_is_empty() -> None:
    assert numbers_in("What happens if I pay early?") == frozenset()
    assert numbers_in("") == frozenset()


def test_numbers_in_ignores_numbers_too_long_to_mean_anything() -> None:
    assert numbers_in("1" * 40 + " and 5") == frozenset({5})


@settings(max_examples=200, deadline=None)
@given(st.integers(min_value=0, max_value=10**15))
def test_numbers_in_reads_every_way_of_writing_an_integer(value: int) -> None:
    assert numbers_in(str(value)) == {value}
    assert numbers_in(f"${value:,}") == {value}
    assert numbers_in(f"${value:,}.00") == {value}


# --- simulate -----------------------------------------------------------------------------


def test_simulate_with_extra_uses_the_quote_rate_and_term() -> None:
    figures = quote()

    sim = simulate(figures, term_months=None, extra_monthly_cents=10_000, offered_terms=OFFERED)

    assert isinstance(sim, Simulation)
    assert sim.term_months == 36
    assert sim.extra_monthly_cents == 10_000
    assert sim.monthly_payment_cents == figures.monthly_payment_cents
    assert sim.months_to_payoff < 36
    assert sim.total_interest_cents < figures.total_paid_cents - figures.amount_cents
    assert sim.term_changed is False


def test_simulate_a_different_term_without_extra() -> None:
    figures = quote()

    sim = simulate(figures, term_months=48, extra_monthly_cents=None, offered_terms=OFFERED)

    assert isinstance(sim, Simulation)
    assert sim.term_months == 48
    assert sim.extra_monthly_cents == 0
    assert sim.monthly_payment_cents == monthly_payment_cents(1_000_000, D("12"), 48)
    assert sim.months_to_payoff == 48
    assert sim.term_changed is True


def test_simulate_a_different_term_with_extra() -> None:
    sim = simulate(quote(), term_months=60, extra_monthly_cents=5_000, offered_terms=OFFERED)

    assert isinstance(sim, Simulation)
    assert (sim.term_months, sim.extra_monthly_cents, sim.term_changed) == (60, 5_000, True)
    assert sim.months_to_payoff < 60


def test_simulate_the_quote_term_given_explicitly_is_not_a_change() -> None:
    sim = simulate(quote(), term_months=36, extra_monthly_cents=2_000, offered_terms=OFFERED)

    assert isinstance(sim, Simulation)
    assert sim.term_changed is False


def test_simulate_refuses_a_term_that_is_not_offered() -> None:
    assert simulate(
        quote(), term_months=40, extra_monthly_cents=None, offered_terms=OFFERED
    ) == SimulationRefused("term_not_offered")
    assert simulate(
        quote(), term_months=40, extra_monthly_cents=5_000, offered_terms=OFFERED
    ) == SimulationRefused("term_not_offered")


@pytest.mark.parametrize("term", [None, 36])
@pytest.mark.parametrize("extra", [None, 0])
def test_simulate_with_nothing_to_change_is_refused(term: int | None, extra: int | None) -> None:
    result = simulate(quote(), term_months=term, extra_monthly_cents=extra, offered_terms=OFFERED)

    assert result == SimulationRefused("nothing_to_simulate")


def test_simulate_rejects_a_negative_extra() -> None:
    with pytest.raises(ValueError, match="extra_monthly_cents"):
        simulate(quote(), term_months=None, extra_monthly_cents=-1, offered_terms=OFFERED)


def test_simulation_is_frozen() -> None:
    sim = simulate(quote(), term_months=48, extra_monthly_cents=None, offered_terms=OFFERED)
    assert isinstance(sim, Simulation)
    with pytest.raises(dataclasses.FrozenInstanceError):
        sim.term_months = 12  # type: ignore[misc]


@settings(max_examples=100, deadline=None)
@given(st.integers(min_value=1, max_value=200_000))
def test_more_extra_never_costs_more_interest(extra: int) -> None:
    figures = quote()
    base = simulate(figures, term_months=None, extra_monthly_cents=extra, offered_terms=OFFERED)
    more = simulate(
        figures, term_months=None, extra_monthly_cents=extra + 1_000, offered_terms=OFFERED
    )

    assert isinstance(base, Simulation)
    assert isinstance(more, Simulation)
    assert more.total_interest_cents <= base.total_interest_cents
    assert more.months_to_payoff <= base.months_to_payoff


# --- source -------------------------------------------------------------------------------


def test_followup_does_not_import_claims() -> None:
    source = (DOMAIN_DIR / "followup.py").read_text(encoding="utf-8")
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert not [line for line in imports if "claims" in line]
