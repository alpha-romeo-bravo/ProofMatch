"""Follow-up questions: the vocabulary, the decline copy, the number check and the simulation.

A follow-up answer is either a set of verified claims or one of two fixed decline messages. The
simulation re-prices a quote with a different term, an extra monthly payment, or both, using
the quote's own rate and principal.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

from proofmatch.domain.loan_math import LoanFigures, monthly_payment_cents, payoff_with_extra

__all__ = [
    "DECLINE_NOT_FOUND",
    "DECLINE_UNVERIFIED",
    "FollowUpStatus",
    "Simulation",
    "SimulationRefused",
    "ToolName",
    "UnverifiedReason",
    "numbers_in",
    "simulate",
]

DECLINE_UNVERIFIED: Final = "I couldn't verify an answer to that."
DECLINE_NOT_FOUND: Final = "The documents don't say."


class FollowUpStatus(StrEnum):
    """How a follow-up question ended."""

    ANSWERED = "answered"
    NOT_FOUND = "not_found"
    UNVERIFIED = "unverified"


class UnverifiedReason(StrEnum):
    """Why a follow-up question ended without a verified answer."""

    TURN_LIMIT = "turn_limit"
    DEADLINE = "deadline"
    TOKEN_CAP = "token_cap"  # noqa: S105 - a reason code, not a credential
    INVALID_ACTION = "invalid_action"
    ALL_BLOCKED = "all_blocked"
    MODEL_UNAVAILABLE = "model_unavailable"
    JUDGE_UNAVAILABLE = "judge_unavailable"
    DAILY_CAP_REACHED = "daily_cap_reached"


class ToolName(StrEnum):
    """The actions a follow-up answer may be built from."""

    GET_OFFER_FACTS = "get_offer_facts"
    SEARCH_PRODUCT_TERMS = "search_product_terms"
    SIMULATE_PAYMENT = "simulate_payment"
    SUBMIT_ANSWER = "submit_answer"


# A whole number longer than this is not a loan amount or a term; it is skipped, not read.
_MAX_DIGITS: Final = 18
_THOUSAND: Final = 1_000

_NUMBER: Final = re.compile(
    r"(?<![\d.])(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<fraction>\d+))?(?P<thousands>[kK](?![A-Za-z]))?"
)


def numbers_in(text: str) -> frozenset[int]:
    """The whole numbers written in ``text``.

    Commas and a dollar sign are ignored (``$8,000.00`` is 8000) and ``4k`` is 4000. A decimal
    that is not a whole number (``2.5``) and number words contribute nothing.
    """
    found: set[int] = set()
    for match in _NUMBER.finditer(text):
        digits = match["whole"].replace(",", "")
        if len(digits) > _MAX_DIGITS:
            continue
        fraction = (match["fraction"] or "").rstrip("0")
        if match["thousands"] is None:
            if not fraction:
                found.add(int(digits))
        elif len(fraction) <= 3:
            found.add(int(digits) * _THOUSAND + int(fraction.ljust(3, "0")))
    return frozenset(found)


@dataclass(frozen=True, slots=True)
class Simulation:
    """A quote re-priced at the same rate and principal, with the figures the server computed."""

    term_months: int
    extra_monthly_cents: int
    monthly_payment_cents: int
    months_to_payoff: int
    total_interest_cents: int
    term_changed: bool


@dataclass(frozen=True, slots=True)
class SimulationRefused:
    """Why a simulation was not run."""

    reason: Literal["term_not_offered", "nothing_to_simulate"]


def simulate(
    figures: LoanFigures,
    *,
    term_months: int | None,
    extra_monthly_cents: int | None,
    offered_terms: Sequence[int],
) -> Simulation | SimulationRefused:
    """Re-price a quote with another offered term, an extra monthly payment, or both."""
    extra = 0 if extra_monthly_cents is None else extra_monthly_cents
    if extra < 0:
        raise ValueError("extra_monthly_cents must not be negative")
    term = figures.term_months if term_months is None else term_months
    if term not in offered_terms:
        return SimulationRefused("term_not_offered")
    term_changed = term != figures.term_months
    if not term_changed and extra == 0:
        return SimulationRefused("nothing_to_simulate")
    payoff = payoff_with_extra(figures.amount_cents, figures.interest_rate, term, extra)
    return Simulation(
        term_months=term,
        extra_monthly_cents=extra,
        monthly_payment_cents=monthly_payment_cents(
            figures.amount_cents, figures.interest_rate, term
        ),
        months_to_payoff=payoff.months_to_payoff,
        total_interest_cents=payoff.total_interest_cents,
        term_changed=term_changed,
    )
