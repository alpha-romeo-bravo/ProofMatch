"""The demo pipeline: its figures must be consistent with the documented loan math."""

from decimal import ROUND_HALF_UP, Decimal, getcontext

import pytest

from proofmatch.adapters.fake_pipeline import (
    DEMO_OFFERS,
    DEMO_PARTNERS,
    DEMO_PRINCIPAL_CENTS,
    DemoOffer,
)
from proofmatch.application.events import OfferSummary

CENT = Decimal(1)


def _payment_cents(principal_cents: int, annual_rate_percent: Decimal, months: int) -> int:
    getcontext().prec = 50
    principal = Decimal(principal_cents) / 100
    if annual_rate_percent == 0:
        exact = principal / months
    else:
        monthly = annual_rate_percent / 100 / 12
        exact = principal * monthly / (1 - (1 + monthly) ** -months)
    return int((exact * 100).quantize(CENT, rounding=ROUND_HALF_UP))


def _apr(net_cents: int, payment_cents: int, months: int) -> Decimal:
    """Annual rate in percent, by bisection, to three decimals."""
    getcontext().prec = 50
    net = Decimal(net_cents) / 100
    payment = Decimal(payment_cents) / 100
    low, high = Decimal(0), Decimal(200)
    for _ in range(200):
        mid = (low + high) / 2
        monthly = mid / 100 / 12
        present_value = payment * (1 - (1 + monthly) ** -months) / monthly
        if present_value > net:
            low = mid
        else:
            high = mid
    return ((low + high) / 2).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


@pytest.mark.parametrize("offer", DEMO_OFFERS, ids=lambda offer: offer.partner_key)
def test_demo_offer_matches_the_documented_loan_math(offer: DemoOffer) -> None:
    payment = _payment_cents(DEMO_PRINCIPAL_CENTS, offer.rate_percent, offer.term_months)
    net_received = DEMO_PRINCIPAL_CENTS - offer.fee_cents
    assert offer.monthly_payment_cents == payment
    assert offer.net_received_cents == net_received
    assert offer.total_cost_cents == payment * offer.term_months - net_received
    assert offer.apr == _apr(net_received, payment, offer.term_months)


def test_demo_principal_is_eight_thousand_dollars() -> None:
    assert DEMO_PRINCIPAL_CENTS == 800_000


def test_demo_offers_are_ranked_by_total_cost_ascending() -> None:
    costs = [offer.total_cost_cents for offer in DEMO_OFFERS]
    assert costs == sorted(costs)
    assert [offer.rank for offer in DEMO_OFFERS] == [1, 2, 3]
    assert len({offer.quote_id for offer in DEMO_OFFERS}) == 3


def test_demo_offers_are_never_sponsored_and_fit_the_event_contract() -> None:
    for offer in DEMO_OFFERS:
        summary = OfferSummary.model_validate(offer.summary())
        assert summary.sponsored is False
        assert summary.match_status in {"likely", "possible"}
        assert summary.partner_display_name.startswith("Demo lender ")


def test_demo_partners_are_six_named_lenders_and_only_the_last_fails() -> None:
    assert [partner.display_name for partner in DEMO_PARTNERS] == [
        f"Demo lender {letter}" for letter in "ABCDEF"
    ]
    assert [partner.partner_key for partner in DEMO_PARTNERS] == [
        f"demo-{letter}" for letter in "abcdef"
    ]
    assert [partner.latency_ms for partner in DEMO_PARTNERS] == [150, 300, 420, 600, 900, 900]
    assert [partner.fails for partner in DEMO_PARTNERS] == [False] * 5 + [True]
    offer_partners = {offer.partner_key for offer in DEMO_OFFERS}
    assert offer_partners <= {p.partner_key for p in DEMO_PARTNERS if not p.fails}
