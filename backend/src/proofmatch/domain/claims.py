"""Claims: the statements a client may be shown, and the only way to make one.

A ``VerifiedClaim`` can be built only inside this package: its constructor demands a private
seal. Fact claims are written by the server from priced figures; term and rationale claims are
issued by the verifier once a draft has passed every check. Nothing else can produce one.
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Final, Literal, Never, Self
from uuid import UUID, uuid4

from proofmatch.domain.followup import Simulation
from proofmatch.domain.loan_math import LoanFigures
from proofmatch.domain.money import MATH_CONTEXT

__all__ = [
    "RANKING_COMPONENT_NAMES",
    "ClaimKind",
    "FactKind",
    "OfferFacts",
    "SimulationEvidenceText",
    "VerifiedClaim",
    "fact_claims",
    "fact_claims_for",
    "field_evidence",
    "ranking_factors",
    "simulation_claim",
    "simulation_evidence",
    "template_rationale",
]

type ClaimKind = Literal["fact", "term", "rationale"]

_SEAL: Final = object()

_APR_PLACES = Decimal("0.01")


class FactKind(StrEnum):
    """The facts the server always states about an offer, in display order."""

    APR = "apr"
    MONTHLY_PAYMENT = "monthly_payment"
    TERM = "term"
    TOTAL_COST = "total_cost"
    FEE = "fee"
    NET_RECEIVED = "net_received"
    PREPAYMENT_PENALTY = "prepayment_penalty"
    LATE_FEE = "late_fee"


@dataclass(frozen=True, slots=True)
class OfferFacts:
    """What the server states about one offer: its priced figures and two product terms."""

    quote_id: UUID
    figures: LoanFigures
    prepayment_penalty: bool
    late_fee_cents: int


@dataclass(slots=True, init=False, unsafe_hash=True)
class VerifiedClaim:
    """A claim that is safe to show. Immutable, and constructible only through this package."""

    claim_id: UUID
    quote_id: UUID
    kind: ClaimKind
    text: str
    field_ref: str | None
    chunk_id: UUID | None
    evidence_start: int | None
    evidence_end: int | None

    def __init__(
        self,
        *,
        _seal: object,
        claim_id: UUID,
        quote_id: UUID,
        kind: ClaimKind,
        text: str,
        field_ref: str | None,
        chunk_id: UUID | None,
        evidence_start: int | None,
        evidence_end: int | None,
    ) -> None:
        if _seal is not _SEAL:
            raise TypeError("VerifiedClaim can only be issued by the verifier")
        values = {
            "claim_id": claim_id,
            "quote_id": quote_id,
            "kind": kind,
            "text": text,
            "field_ref": field_ref,
            "chunk_id": chunk_id,
            "evidence_start": evidence_start,
            "evidence_end": evidence_end,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> Never:
        raise TypeError("VerifiedClaim is immutable")

    def __delattr__(self, name: str) -> Never:
        raise TypeError("VerifiedClaim is immutable")

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: object) -> Self:
        return self


def _issue(
    *,
    quote_id: UUID,
    kind: ClaimKind,
    text: str,
    field_ref: str | None = None,
    chunk_id: UUID | None = None,
    evidence_start: int | None = None,
    evidence_end: int | None = None,
    claim_id: UUID | None = None,
) -> VerifiedClaim:
    return VerifiedClaim(
        _seal=_SEAL,
        claim_id=claim_id if claim_id is not None else uuid4(),
        quote_id=quote_id,
        kind=kind,
        text=text,
        field_ref=field_ref,
        chunk_id=chunk_id,
        evidence_start=evidence_start,
        evidence_end=evidence_end,
    )


def _dollars(cents: int) -> str:
    whole, remainder = divmod(abs(cents), 100)
    return f"{'-' if cents < 0 else ''}${whole:,}.{remainder:02d}"


def _percent(rate: Decimal) -> str:
    rounded = rate.quantize(_APR_PLACES, rounding=ROUND_HALF_UP, context=MATH_CONTEXT)
    return format(rounded, "f")


def fact_claims(facts: OfferFacts) -> list[VerifiedClaim]:
    """The eight fact claims for an offer, always all of them, worded by the server."""
    figures = facts.figures
    fee = (
        f"An origination fee of {_dollars(figures.fee_cents)} is taken out of the loan."
        if figures.fee_cents > 0
        else "There is no origination fee."
    )
    penalty = (
        "Paying the loan off early has a penalty."
        if facts.prepayment_penalty
        else "There is no penalty for paying the loan off early."
    )
    late_fee = (
        f"A late fee of {_dollars(facts.late_fee_cents)} can apply."
        if facts.late_fee_cents > 0
        else "There is no late payment fee."
    )
    rows = (
        (f"The APR is {_percent(figures.apr)}%.", "quote.apr"),
        (
            f"The monthly payment is {_dollars(figures.monthly_payment_cents)}.",
            "quote.monthly_payment_cents",
        ),
        (f"The loan runs for {figures.term_months} months.", "quote.term_months"),
        (
            f"Interest and fees come to {_dollars(figures.total_cost_cents)} over the whole loan.",
            "quote.total_cost_cents",
        ),
        (fee, "quote.fee_cents"),
        (f"You would receive {_dollars(figures.net_received_cents)}.", "quote.net_received_cents"),
        (penalty, "product.prepayment_penalty"),
        (late_fee, "product.late_fee_cents"),
    )
    return [
        _issue(quote_id=facts.quote_id, kind="fact", text=text, field_ref=field_ref)
        for text, field_ref in rows
    ]


def fact_claims_for(facts: OfferFacts, kinds: Collection[FactKind]) -> list[VerifiedClaim]:
    """The fact claims of the chosen kinds, in display order and once each, worded by the server."""
    return [
        claim for kind, claim in zip(FactKind, fact_claims(facts), strict=True) if kind in kinds
    ]


def _months(count: int) -> str:
    return f"{count} month" if count == 1 else f"{count} months"


def simulation_claim(quote_id: UUID, sim: Simulation) -> VerifiedClaim:
    """The sentence for a payment simulation, worded by the server from the computed figures."""
    interest = _dollars(sim.total_interest_cents)
    if sim.extra_monthly_cents == 0:
        text = (
            f"At the same rate over {_months(sim.term_months)}, the monthly payment would be "
            f"{_dollars(sim.monthly_payment_cents)} and interest would come to {interest}."
        )
    else:
        scope = f" over {_months(sim.term_months)}" if sim.term_changed else ""
        text = (
            f"At the same rate{scope}, paying {_dollars(sim.extra_monthly_cents)} more each "
            f"month would pay the loan off in {_months(sim.months_to_payoff)}, "
            f"with interest of {interest}."
        )
    return _issue(quote_id=quote_id, kind="fact", text=text, field_ref="simulation")


@dataclass(frozen=True, slots=True)
class SimulationEvidenceText:
    """The figures behind a simulation sentence, worded as the sentence words them."""

    term_months: int
    extra_monthly_text: str
    monthly_payment_text: str
    months_to_payoff: int
    total_interest_text: str


def simulation_evidence(sim: Simulation) -> SimulationEvidenceText:
    """What stands behind a simulation claim: the server's figures, money worded with the same
    helper as the sentence, so the two cannot disagree."""
    return SimulationEvidenceText(
        term_months=sim.term_months,
        extra_monthly_text=_dollars(sim.extra_monthly_cents),
        monthly_payment_text=_dollars(sim.monthly_payment_cents),
        months_to_payoff=sim.months_to_payoff,
        total_interest_text=_dollars(sim.total_interest_cents),
    )


def field_evidence(field_ref: str, facts: OfferFacts) -> tuple[str, str] | None:
    """The label and value shown as the evidence for a fact claim, or ``None`` for any other ref.

    Values are worded with the same helpers as the fact sentences, so a fact and its evidence
    cannot disagree.
    """
    figures = facts.figures
    match field_ref:
        case "quote.apr":
            return "APR", f"{_percent(figures.apr)}%"
        case "quote.monthly_payment_cents":
            return "Monthly payment", _dollars(figures.monthly_payment_cents)
        case "quote.term_months":
            return "Term", f"{figures.term_months} months"
        case "quote.total_cost_cents":
            return "Interest and fees", _dollars(figures.total_cost_cents)
        case "quote.fee_cents":
            return "Origination fee", _dollars(figures.fee_cents)
        case "quote.net_received_cents":
            return "Amount received", _dollars(figures.net_received_cents)
        case "product.prepayment_penalty":
            return "Prepayment penalty", "Yes" if facts.prepayment_penalty else "No"
        case "product.late_fee_cents":
            return "Late fee", _dollars(facts.late_fee_cents)
        case _:
            return None


_COMPONENT_PHRASES: Final = {
    "cost": "its overall cost",
    "affordability": "how its payment fits your budget",
    "term_fit": "how close its term is to the one you asked for",
    "certainty": "how well you match its published criteria",
}
_COMPONENT_ORDER: Final = tuple(_COMPONENT_PHRASES)
#: The names of the ranker's score components, in the fixed order used to break ties.
RANKING_COMPONENT_NAMES: Final = _COMPONENT_ORDER


def ranking_factors(components: Mapping[str, Decimal]) -> list[str]:
    """The phrases for the two largest ranker components, largest first, without numbers."""
    known = [name for name in _COMPONENT_ORDER if name in components]
    # ``sorted`` is stable, so equal components keep the fixed order.
    top = sorted(known, key=lambda name: components[name], reverse=True)[:2]
    return [_COMPONENT_PHRASES[name] for name in top]


def template_rationale(
    quote_id: UUID, components: Mapping[str, Decimal], *, claim_id: UUID | None = None
) -> VerifiedClaim:
    """A fixed-wording reason built from the two largest ranker components, with no numbers."""
    factors = ranking_factors(components)
    if factors:
        text = "Ranked here mainly on " + " and ".join(factors) + "."
    else:
        text = "Ranked here on its overall cost and terms."
    return _issue(
        quote_id=quote_id,
        kind="rationale",
        text=text,
        field_ref="ranking.components",
        claim_id=claim_id,
    )
