"""Deterministic ranker: orders priced quotes by cost, affordability, term fit and certainty.

``RankableQuote`` is the ranker's whole view of the world. It deliberately has no field for
sponsorship, partner payout, partner or product names, ZIP codes, user identity or free text,
so none of them can influence the order. Weights are a product choice, not learned.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from types import MappingProxyType
from typing import Final
from uuid import UUID

from proofmatch.domain.eligibility import MatchStatus
from proofmatch.domain.money import MATH_CONTEXT

__all__ = [
    "RANKER_VERSION",
    "RankableQuote",
    "RankedQuote",
    "RankingPreferences",
    "rank_quotes",
]

RANKER_VERSION: Final = "ranker.v1"

_ZERO = Decimal(0)
_ONE = Decimal(1)
_PLACES = Decimal("0.0001")
_TERM_SPAN_MONTHS = Decimal(60)
_POSSIBLE_CERTAINTY = Decimal("0.5")

_WEIGHT_COST: Final = Decimal("0.55")
_WEIGHT_AFFORDABILITY: Final = Decimal("0.25")
_WEIGHT_TERM_FIT: Final = Decimal("0.10")
_WEIGHT_CERTAINTY: Final = Decimal("0.10")


@dataclass(frozen=True, slots=True)
class RankableQuote:
    """The only fields the ranker may see about a quote."""

    quote_id: UUID
    product_key: str
    total_cost_cents: int
    monthly_payment_cents: int
    term_months: int
    apr: Decimal
    match_status: MatchStatus


@dataclass(frozen=True, slots=True)
class RankingPreferences:
    """Optional stated preferences; an absent one drops its component."""

    max_monthly_payment_cents: int | None
    preferred_term_months: int | None


@dataclass(frozen=True, slots=True)
class RankedQuote:
    """A quote's position, its score in [0, 1] and each component that produced it."""

    quote_id: UUID
    rank: int
    score: Decimal
    components: Mapping[str, Decimal]


def _quantise(value: Decimal) -> Decimal:
    return value.quantize(_PLACES, rounding=ROUND_HALF_UP, context=MATH_CONTEXT)


def _cost_score(total_cost: int, cheapest: int) -> Decimal:
    if total_cost <= 0:
        return _ONE
    return MATH_CONTEXT.divide(Decimal(cheapest), Decimal(total_cost))


def _affordability_score(payment: int, maximum: int) -> Decimal:
    if payment <= maximum:
        return _ONE
    return MATH_CONTEXT.divide(Decimal(maximum), Decimal(payment))


def _term_fit_score(term: int, preferred: int) -> Decimal:
    gap = MATH_CONTEXT.divide(Decimal(abs(term - preferred)), _TERM_SPAN_MONTHS)
    return max(_ZERO, MATH_CONTEXT.subtract(_ONE, gap))


def _score(
    quote: RankableQuote, cheapest: int, prefs: RankingPreferences
) -> tuple[Decimal, dict[str, Decimal]]:
    parts: list[tuple[str, Decimal, Decimal]] = [
        ("cost", _WEIGHT_COST, _cost_score(quote.total_cost_cents, cheapest))
    ]
    if prefs.max_monthly_payment_cents is not None:
        affordability = _affordability_score(
            quote.monthly_payment_cents, prefs.max_monthly_payment_cents
        )
        parts.append(("affordability", _WEIGHT_AFFORDABILITY, affordability))
    if prefs.preferred_term_months is not None:
        term_fit = _term_fit_score(quote.term_months, prefs.preferred_term_months)
        parts.append(("term_fit", _WEIGHT_TERM_FIT, term_fit))
    certainty = _ONE if quote.match_status == "likely" else _POSSIBLE_CERTAINTY
    parts.append(("certainty", _WEIGHT_CERTAINTY, certainty))

    total_weight = sum((weight for _, weight, _ in parts), _ZERO)
    weighted = sum((weight * value for _, weight, value in parts), _ZERO)
    score = MATH_CONTEXT.divide(weighted, total_weight)
    return _quantise(score), {name: _quantise(value) for name, _, value in parts}


def rank_quotes(quotes: Sequence[RankableQuote], prefs: RankingPreferences) -> list[RankedQuote]:
    """Rank quotes best first.

    Ties on the displayed (four decimal place) score break by lower APR, then product key, then
    quote id, so the result never depends on input order. A total cost at or below zero (including
    the few cents of rounding residue a zero-rate, zero-fee loan can show) scores 1 on cost.
    """
    if not quotes:
        return []
    cheapest = max(0, min(q.total_cost_cents for q in quotes))
    scored = [(quote, *_score(quote, cheapest, prefs)) for quote in quotes]
    scored.sort(key=lambda row: (-row[1], row[0].apr, row[0].product_key, row[0].quote_id.int))
    return [
        RankedQuote(
            quote_id=quote.quote_id,
            rank=position,
            score=score,
            components=MappingProxyType(components),
        )
        for position, (quote, score, components) in enumerate(scored, start=1)
    ]
