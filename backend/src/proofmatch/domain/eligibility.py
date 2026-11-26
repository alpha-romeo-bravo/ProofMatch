"""Eligibility prefilter: does an intent satisfy a product version's published rules.

Pure and deterministic. Every failing rule is reported, not just the first, so a person can be
told everything that stands between them and a product.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Final, Literal

from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.intent import CreditBand, Intent
from proofmatch.domain.loan_math import monthly_payment_cents
from proofmatch.domain.money import MATH_CONTEXT

__all__ = [
    "DEFAULT_TERM_MONTHS",
    "Eligible",
    "Excluded",
    "MatchStatus",
    "check_eligibility",
    "quote_term",
]

MatchStatus = Literal["likely", "possible"]

DEFAULT_TERM_MONTHS: Final = 36

_CREDIT_BAND_ORDER: Final[dict[CreditBand, int]] = {
    CreditBand.EXCELLENT: 3,
    CreditBand.GOOD: 2,
    CreditBand.FAIR: 1,
    CreditBand.POOR: 0,
    CreditBand.UNSURE: 1,  # treated as fair
}


@dataclass(frozen=True, slots=True)
class Eligible:
    """The intent satisfies every rule that could be checked."""

    match_status: MatchStatus
    term_months: int


@dataclass(frozen=True, slots=True)
class Excluded:
    """The intent fails at least one rule; ``reason_codes`` lists every failing rule."""

    reason_codes: frozenset[str]


def quote_term(rules: ProductRules, preferred: int | None) -> int:
    """The term a product is quoted at.

    The offered term nearest the preferred one (the shorter when two are equally near). With no
    preference: 36 months when offered, otherwise the middle offered term (the lower of the two
    middle terms when the count is even).
    """
    terms = rules.terms_months
    if preferred is not None:
        return min(terms, key=lambda term: (abs(term - preferred), term))
    if DEFAULT_TERM_MONTHS in terms:
        return DEFAULT_TERM_MONTHS
    return terms[(len(terms) - 1) // 2]


def _dti_exceeds(intent: Intent, rules: ProductRules, term: int, monthly_debt_cents: int) -> bool:
    payment = monthly_payment_cents(intent.amount_cents, rules.rate_max, term)
    obligations = Decimal(monthly_debt_cents + payment)
    ceiling = MATH_CONTEXT.multiply(rules.max_dti, Decimal(intent.monthly_income_cents))
    return obligations > ceiling


def check_eligibility(intent: Intent, rules: ProductRules) -> Eligible | Excluded:
    """Check an intent against one product version.

    Unknown monthly debt skips the debt-to-income check, and an ``unsure`` credit band is
    treated as ``fair``; either makes an otherwise eligible match only ``possible``.
    """
    term = quote_term(rules, intent.preferred_term_months)
    failed: set[str] = set()

    if not rules.min_amount_cents <= intent.amount_cents <= rules.max_amount_cents:
        failed.add("amount")

    preferred = intent.preferred_term_months
    if preferred is not None and not rules.terms_months[0] <= preferred <= rules.terms_months[-1]:
        failed.add("term")

    if _CREDIT_BAND_ORDER[intent.credit_band] < _CREDIT_BAND_ORDER[rules.min_credit_band]:
        failed.add("credit_band")

    income_known = intent.monthly_income_cents > 0
    if not income_known or intent.annual_income_cents < rules.min_annual_income_cents:
        failed.add("income")

    if intent.state not in rules.allowed_states:
        failed.add("state")
    if intent.purpose not in rules.allowed_purposes:
        failed.add("purpose")
    if intent.employment not in rules.allowed_employment:
        failed.add("employment")

    debt = intent.monthly_debt_cents
    if debt is not None and income_known and _dti_exceeds(intent, rules, term, debt):
        failed.add("dti")

    if failed:
        return Excluded(reason_codes=frozenset(failed))
    uncertain = debt is None or intent.credit_band is CreditBand.UNSURE
    return Eligible(match_status="possible" if uncertain else "likely", term_months=term)
