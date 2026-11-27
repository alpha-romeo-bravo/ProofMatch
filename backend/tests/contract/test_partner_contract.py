"""The gateway's strict schema accepts what the partner simulator really sends."""

import json
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from partner_sim.app import create_app
from partner_sim.faults import parse_faults
from proofmatch.adapters.partners.gateway import HttpPartnerGateway
from proofmatch.application.ports import PartnerFailed, PartnerQuoted
from proofmatch.config.settings import Settings
from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.seed.generator import generate_catalog

pytestmark = pytest.mark.anyio

CATALOG = generate_catalog()
PARTNER_KEYS = [partner.key for partner in CATALOG.partners]
SettingsFactory = Callable[..., Settings]
GatewayFactory = Callable[..., HttpPartnerGateway]


async def _no_sleep(_: float) -> None:
    """Retry pauses are skipped so the contract run stays fast."""


def _products(partner_key: str) -> list[ProductRules]:
    return [p.rules for p in CATALOG.products if p.rules.partner_key == partner_key]


def _intent(band: CreditBand, preferred: int | None = None) -> Intent:
    return Intent(
        amount_cents=1_000_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=band,
        annual_income_cents=7_200_000,
        employment=Employment.EMPLOYED,
        state="CA",
        preferred_term_months=preferred,
    )


@pytest.fixture
async def gateway(make_settings: SettingsFactory) -> AsyncIterator[GatewayFactory]:
    made: list[HttpPartnerGateway] = []

    def build(faults: dict[str, dict[str, object]] | None = None) -> HttpPartnerGateway:
        raw = json.dumps(faults) if faults is not None else None
        app = create_app(faults=parse_faults(raw, set(PARTNER_KEYS)), catalog=CATALOG)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sim")
        made.append(HttpPartnerGateway(make_settings(), client=client, sleep=_no_sleep))
        return made[-1]

    try:
        yield build
    finally:
        for item in made:
            await item.aclose()


@pytest.mark.parametrize("partner_key", PARTNER_KEYS)
@pytest.mark.parametrize("band", list(CreditBand))
@pytest.mark.parametrize("preferred", [None, 36, 60])
async def test_every_seeded_product_is_accepted(
    gateway: GatewayFactory, partner_key: str, band: CreditBand, preferred: int | None
) -> None:
    products = _products(partner_key)
    result = await gateway().request_quotes(
        partner_key, products, _intent(band, preferred), request_id="req-contract-01", deadline=4.0
    )

    assert isinstance(result, PartnerQuoted), result
    assert [(t.product_key, t.version) for t in result.terms] == [
        (p.product_key, p.version) for p in products
    ]
    assert result.attempts == 1
    for term, rules in zip(result.terms, products, strict=True):
        if term.decision == "quoted":
            assert term.interest_rate is not None
            assert rules.rate_min <= term.interest_rate <= rules.rate_max
            assert term.term_months in rules.terms_months


async def test_both_decisions_come_through(gateway: GatewayFactory) -> None:
    decisions: set[str] = set()
    for band in (CreditBand.EXCELLENT, CreditBand.POOR):
        for partner_key in PARTNER_KEYS:
            result = await gateway().request_quotes(
                partner_key, _products(partner_key), _intent(band),
                request_id="req-contract-02", deadline=4.0,
            )  # fmt: skip
            assert isinstance(result, PartnerQuoted)
            decisions.update(t.decision for t in result.terms)

    assert decisions == {"quoted", "declined"}


async def test_the_simulators_malformed_fault_is_rejected(gateway: GatewayFactory) -> None:
    partner_key = PARTNER_KEYS[0]
    result = await gateway({partner_key: {"malformed": True}}).request_quotes(
        partner_key, _products(partner_key), _intent(CreditBand.GOOD),
        request_id="req-contract-03", deadline=4.0,
    )  # fmt: skip

    assert isinstance(result, PartnerFailed)
    assert result.reason == "malformed_response"


async def test_the_simulators_down_fault_is_unavailable(gateway: GatewayFactory) -> None:
    partner_key = PARTNER_KEYS[0]
    result = await gateway({partner_key: {"down": True}}).request_quotes(
        partner_key, _products(partner_key), _intent(CreditBand.GOOD),
        request_id="req-contract-04", deadline=4.0,
    )  # fmt: skip

    assert isinstance(result, PartnerFailed)
    assert result.reason == "unavailable"
    assert result.attempts == 2
