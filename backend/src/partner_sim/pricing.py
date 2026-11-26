"""Deterministic partner pricing: terms only, never money amounts."""

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Final

from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.eligibility import quote_term
from proofmatch.domain.intent import CreditBand

__all__ = ["PricedTerms", "price_terms"]

_THREE_PLACES: Final = Decimal("0.001")
_THIRDS: Final = Decimal(3)

# Position within a product's published range, in thirds: excellent pays the minimum, poor the
# maximum. An ``unsure`` applicant is priced as ``fair``.
_THIRDS_ABOVE_MINIMUM: Final[dict[CreditBand, int]] = {
    CreditBand.EXCELLENT: 0,
    CreditBand.GOOD: 1,
    CreditBand.FAIR: 2,
    CreditBand.POOR: 3,
    CreditBand.UNSURE: 2,
}

# Higher is better. A product accepts a band that ranks at least as high as its minimum.
_STANDING: Final[dict[CreditBand, int]] = {
    CreditBand.EXCELLENT: 3,
    CreditBand.GOOD: 2,
    CreditBand.FAIR: 1,
    CreditBand.POOR: 0,
    CreditBand.UNSURE: 1,
}


@dataclass(frozen=True, slots=True)
class PricedTerms:
    interest_rate: Decimal
    fee_pct: Decimal
    term_months: int


def _interpolate(low: Decimal, high: Decimal, thirds: int) -> Decimal:
    value = low + (high - low) * thirds / _THIRDS
    return value.quantize(_THREE_PLACES, rounding=ROUND_HALF_UP)


def price_terms(
    rules: ProductRules, credit_band: CreditBand, preferred_term_months: int | None
) -> PricedTerms | None:
    """The terms a partner quotes for one product, or ``None`` when it declines.

    A product declines an applicant whose credit band is below the product's minimum.
    """
    if _STANDING[credit_band] < _STANDING[rules.min_credit_band]:
        return None
    thirds = _THIRDS_ABOVE_MINIMUM[credit_band]
    return PricedTerms(
        interest_rate=_interpolate(rules.rate_min, rules.rate_max, thirds),
        fee_pct=_interpolate(rules.fee_pct_min, rules.fee_pct_max, thirds),
        term_months=quote_term(rules, preferred_term_months),
    )
