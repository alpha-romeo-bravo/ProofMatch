import json
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

import httpx
import pytest

from partner_sim.app import create_app
from partner_sim.faults import (
    FaultConfigError,
    jitter_factor,
    parse_faults,
    should_fail,
)
from partner_sim.pricing import price_terms
from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.eligibility import quote_term
from proofmatch.domain.intent import CreditBand
from proofmatch.seed.generator import generate_catalog

pytestmark = pytest.mark.anyio

CATALOG = generate_catalog()
PARTNER = "brindlewick"
PRODUCTS = [p.rules for p in CATALOG.products if p.rules.partner_key == PARTNER]
GOOD_PRODUCT = next(r for r in PRODUCTS if r.min_credit_band is CreditBand.FAIR)
EXCLUDING_PRODUCT = next(r for r in PRODUCTS if r.min_credit_band is CreditBand.GOOD)


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def _client(
    faults: Mapping[str, Mapping[str, Any]] | None = None, sleeps: Sleeps | None = None
) -> httpx.AsyncClient:
    raw = json.dumps(faults) if faults is not None else None
    app = create_app(faults=parse_faults(raw, {p.key for p in CATALOG.partners}), sleep=sleeps)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sim")


def _body(
    products: list[ProductRules],
    *,
    request_id: str = "req-0000001",
    band: str = "good",
    preferred: int | None = None,
    amount_cents: int = 1_000_000,
) -> dict[str, Any]:
    intent: dict[str, Any] = {"amount_cents": amount_cents, "credit_band": band}
    if preferred is not None:
        intent["preferred_term_months"] = preferred
    return {
        "request_id": request_id,
        "products": [{"product_key": p.product_key, "version": p.version} for p in products],
        "intent": intent,
    }


async def _post(
    client: httpx.AsyncClient, body: dict[str, Any], partner: str = PARTNER
) -> httpx.Response:
    async with client:
        return await client.post(f"/partners/{partner}/quotes", json=body)


def _expected_rate(rules: ProductRules, position: Decimal) -> str:
    raw = rules.rate_min + (rules.rate_max - rules.rate_min) * position
    return str(raw.quantize(Decimal("0.001")))


# ---- pricing ---------------------------------------------------------------------------------


def test_excellent_pays_minimum_and_poor_pays_maximum() -> None:
    rules = next(r for r in PRODUCTS if r.min_credit_band is CreditBand.POOR)
    best = price_terms(rules, CreditBand.EXCELLENT, None)
    worst = price_terms(rules, CreditBand.POOR, None)
    assert best is not None
    assert worst is not None
    assert (best.interest_rate, best.fee_pct) == (rules.rate_min, rules.fee_pct_min)
    assert (worst.interest_rate, worst.fee_pct) == (rules.rate_max, rules.fee_pct_max)


def test_good_and_fair_interpolate_by_thirds_to_three_places() -> None:
    rules = GOOD_PRODUCT
    good = price_terms(rules, CreditBand.GOOD, None)
    fair = price_terms(rules, CreditBand.FAIR, None)
    assert good is not None
    assert fair is not None
    span = rules.rate_max - rules.rate_min
    assert good.interest_rate == (rules.rate_min + span / 3).quantize(Decimal("0.001"))
    assert fair.interest_rate == (rules.rate_min + span * 2 / 3).quantize(Decimal("0.001"))
    fee_span = rules.fee_pct_max - rules.fee_pct_min
    assert fair.fee_pct == (rules.fee_pct_min + fee_span * 2 / 3).quantize(Decimal("0.001"))


def test_unsure_is_priced_as_fair() -> None:
    assert price_terms(GOOD_PRODUCT, CreditBand.UNSURE, 24) == price_terms(
        GOOD_PRODUCT, CreditBand.FAIR, 24
    )


def test_rounding_is_half_up() -> None:
    # A span of 0.001 at 1/3 is 0.000333; at 2/3 0.000667 rounds up to 0.001.
    rules = next(r for r in PRODUCTS if r.rate_max > r.rate_min)
    priced = price_terms(rules, CreditBand.FAIR, None)
    assert priced is not None
    assert priced.interest_rate.as_tuple().exponent == -3


def test_priced_terms_stay_within_published_bounds_for_every_product_and_band() -> None:
    for product in CATALOG.products:
        rules = product.rules
        for band in CreditBand:
            priced = price_terms(rules, band, None)
            if priced is None:
                continue
            assert rules.rate_min <= priced.interest_rate <= rules.rate_max
            assert rules.fee_pct_min <= priced.fee_pct <= rules.fee_pct_max
            assert priced.term_months in rules.terms_months


def test_term_follows_the_catalog_term_policy() -> None:
    rules = GOOD_PRODUCT
    for preferred in (None, 6, 24, 37, 120):
        priced = price_terms(rules, CreditBand.GOOD, preferred)
        assert priced is not None
        assert priced.term_months == quote_term(rules, preferred)


def test_band_below_the_minimum_is_declined() -> None:
    assert price_terms(EXCLUDING_PRODUCT, CreditBand.FAIR, None) is None
    assert price_terms(EXCLUDING_PRODUCT, CreditBand.POOR, None) is None
    assert price_terms(EXCLUDING_PRODUCT, CreditBand.UNSURE, None) is None
    assert price_terms(EXCLUDING_PRODUCT, CreditBand.GOOD, None) is not None


# ---- endpoint --------------------------------------------------------------------------------


async def test_quotes_carry_terms_as_decimal_strings_and_no_money() -> None:
    response = await _post(_client(), _body([GOOD_PRODUCT], band="fair", preferred=24))
    assert response.status_code == 200
    body = response.json()
    assert body["partner_key"] == PARTNER
    (quote,) = body["quotes"]
    assert quote == {
        "product_key": GOOD_PRODUCT.product_key,
        "version": GOOD_PRODUCT.version,
        "decision": "quoted",
        "interest_rate": _expected_rate(GOOD_PRODUCT, Decimal(2) / Decimal(3)),
        "fee_pct": str(
            (
                GOOD_PRODUCT.fee_pct_min
                + (GOOD_PRODUCT.fee_pct_max - GOOD_PRODUCT.fee_pct_min) * Decimal(2) / Decimal(3)
            ).quantize(Decimal("0.001"))
        ),
        "term_months": quote_term(GOOD_PRODUCT, 24),
    }
    assert isinstance(quote["interest_rate"], str)
    assert isinstance(quote["fee_pct"], str)


async def test_declined_quote_has_null_terms() -> None:
    response = await _post(_client(), _body([EXCLUDING_PRODUCT], band="poor"))
    assert response.status_code == 200
    (quote,) = response.json()["quotes"]
    assert quote == {
        "product_key": EXCLUDING_PRODUCT.product_key,
        "version": EXCLUDING_PRODUCT.version,
        "decision": "declined",
        "interest_rate": None,
        "fee_pct": None,
        "term_months": None,
    }


async def test_quotes_follow_request_order_and_mix_decisions() -> None:
    response = await _post(_client(), _body([EXCLUDING_PRODUCT, GOOD_PRODUCT], band="fair"))
    decisions = [(q["product_key"], q["decision"]) for q in response.json()["quotes"]]
    assert decisions == [
        (EXCLUDING_PRODUCT.product_key, "declined"),
        (GOOD_PRODUCT.product_key, "quoted"),
    ]


async def test_same_request_gives_the_same_response() -> None:
    body = _body(PRODUCTS, band="good", preferred=36)
    first = await _post(_client(), body)
    second = await _post(_client(), body)
    assert first.status_code == 200
    assert first.json() == second.json()


async def test_every_seeded_product_can_be_quoted_for_every_band() -> None:
    for partner in CATALOG.partners:
        rules = [p.rules for p in CATALOG.products if p.rules.partner_key == partner.key]
        for band in CreditBand:
            response = await _post(_client(), _body(rules, band=band.value), partner.key)
            assert response.status_code == 200
            assert len(response.json()["quotes"]) == len(rules)


async def test_request_id_header_is_echoed() -> None:
    client = _client()
    async with client:
        response = await client.post(
            f"/partners/{PARTNER}/quotes",
            json=_body([GOOD_PRODUCT]),
            headers={"X-Request-ID": "trace-abcdef12"},
        )
    assert response.headers["x-request-id"] == "trace-abcdef12"


async def test_unknown_partner_is_404() -> None:
    response = await _post(_client(), _body([GOOD_PRODUCT]), "nobody")
    assert response.status_code == 404


async def test_product_of_another_partner_is_422() -> None:
    other = next(p.rules for p in CATALOG.products if p.rules.partner_key != PARTNER)
    response = await _post(_client(), _body([other]))
    assert response.status_code == 422


async def test_unknown_product_or_version_is_422() -> None:
    body = _body([GOOD_PRODUCT])
    body["products"][0]["version"] = GOOD_PRODUCT.version + 1
    assert (await _post(_client(), body)).status_code == 422
    body["products"][0] = {"product_key": "no-such-product", "version": 1}
    assert (await _post(_client(), body)).status_code == 422


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.pop("request_id"),
        lambda b: b.update(request_id=""),
        lambda b: b.update(products=[]),
        lambda b: b["intent"].update(credit_band="stellar"),
        lambda b: b["intent"].update(amount_cents=0),
        lambda b: b["intent"].update(amount_cents=1.5),
        lambda b: b["intent"].update(preferred_term_months=0),
        lambda b: b["intent"].update(surprise="x"),
        lambda b: b.update(surprise="x"),
        lambda b: b["products"][0].update(version=0),
    ],
)
async def test_invalid_bodies_are_422(mutate: Any) -> None:
    body = _body([GOOD_PRODUCT])
    mutate(body)
    assert (await _post(_client(), body)).status_code == 422


async def test_healthz_is_unchanged() -> None:
    async with _client({PARTNER: {"down": True}}) as client:
        response = await client.get("/healthz")
    assert response.json() == {"status": "ok"}


# ---- faults ----------------------------------------------------------------------------------


async def test_down_partner_answers_503_and_others_are_unaffected() -> None:
    client = _client({PARTNER: {"down": True}})
    assert (await _post(client, _body([GOOD_PRODUCT]))).status_code == 503
    other = next(p.rules for p in CATALOG.products if p.rules.partner_key != PARTNER)
    response = await _post(_client({PARTNER: {"down": True}}), _body([other]), other.partner_key)
    assert response.status_code == 200


async def test_error_rate_one_always_fails_and_zero_never_does() -> None:
    always = await _post(_client({PARTNER: {"error_rate": 1.0}}), _body([GOOD_PRODUCT]))
    never = await _post(_client({PARTNER: {"error_rate": 0}}), _body([GOOD_PRODUCT]))
    assert always.status_code == 500
    assert never.status_code == 200


def test_error_rate_is_deterministic_per_request_id_and_roughly_proportional() -> None:
    ids = [f"request-{n:05d}" for n in range(2000)]
    first = [should_fail(0.3, request_id) for request_id in ids]
    assert first == [should_fail(0.3, request_id) for request_id in ids]
    assert 0.2 < sum(first) / len(ids) < 0.4
    assert not any(should_fail(0.0, request_id) for request_id in ids)
    assert all(should_fail(1.0, request_id) for request_id in ids)


async def test_latency_sleeps_with_bounded_deterministic_jitter() -> None:
    sleeps = Sleeps()
    fault = {PARTNER: {"latency_ms": 3000}}
    response = await _post(_client(fault, sleeps), _body([GOOD_PRODUCT], request_id="slow-000001"))
    assert response.status_code == 200
    (seconds,) = sleeps.calls
    assert 2.7 <= seconds <= 3.3
    assert seconds == pytest.approx(3.0 * jitter_factor("slow-000001"))
    again = Sleeps()
    await _post(_client(fault, again), _body([GOOD_PRODUCT], request_id="slow-000001"))
    assert again.calls == sleeps.calls


def test_jitter_factor_is_within_ten_percent_and_varies() -> None:
    factors = {jitter_factor(f"request-{n:05d}") for n in range(200)}
    assert all(0.9 <= f <= 1.1 for f in factors)
    assert len(factors) > 50


async def test_no_latency_means_no_sleep() -> None:
    sleeps = Sleeps()
    await _post(_client(sleeps=sleeps), _body([GOOD_PRODUCT]))
    assert sleeps.calls == []


async def test_malformed_partner_returns_out_of_bounds_rates_and_an_extra_field() -> None:
    response = await _post(_client({PARTNER: {"malformed": True}}), _body([GOOD_PRODUCT]))
    assert response.status_code == 200
    (quote,) = response.json()["quotes"]
    assert Decimal(quote["interest_rate"]) > GOOD_PRODUCT.rate_max
    assert set(quote) - {
        "product_key",
        "version",
        "decision",
        "interest_rate",
        "fee_pct",
        "term_months",
    }


async def test_faults_apply_only_to_the_named_partner() -> None:
    other = next(p.rules for p in CATALOG.products if p.rules.partner_key != PARTNER)
    client = _client({PARTNER: {"malformed": True}})
    response = await _post(client, _body([other]), other.partner_key)
    (quote,) = response.json()["quotes"]
    assert set(quote) == {
        "product_key",
        "version",
        "decision",
        "interest_rate",
        "fee_pct",
        "term_months",
    }


# ---- fault configuration ---------------------------------------------------------------------

KNOWN = {p.key for p in CATALOG.partners}


def test_no_configuration_means_no_faults() -> None:
    assert parse_faults(None, KNOWN) == {}
    assert parse_faults("", KNOWN) == {}
    assert parse_faults("  {} ", KNOWN) == {}


def test_valid_configuration_is_parsed() -> None:
    faults = parse_faults(
        json.dumps({PARTNER: {"latency_ms": 250, "error_rate": 0.5, "malformed": True}}), KNOWN
    )
    fault = faults[PARTNER]
    assert (fault.latency_ms, fault.error_rate, fault.malformed, fault.down) == (
        250,
        0.5,
        True,
        False,
    )


@pytest.mark.parametrize(
    "raw",
    [
        "{not json",
        "[]",
        '"text"',
        '{"nobody": {"down": true}}',
        '{"brindlewick": {"down": "yes"}}',
        '{"brindlewick": {"latency_ms": -1}}',
        '{"brindlewick": {"latency_ms": 1.5}}',
        '{"brindlewick": {"error_rate": 1.5}}',
        '{"brindlewick": {"error_rate": -0.1}}',
        '{"brindlewick": {"unknown_fault": 1}}',
        '{"brindlewick": 3}',
    ],
)
def test_invalid_configuration_fails_with_a_clear_error(raw: str) -> None:
    with pytest.raises(FaultConfigError, match="PARTNER_SIM_FAULTS"):
        parse_faults(raw, KNOWN)


def test_module_app_fails_fast_on_invalid_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    import partner_sim.app as module

    monkeypatch.setenv("PARTNER_SIM_FAULTS", "{broken")
    with pytest.raises(FaultConfigError):
        importlib.reload(module)
    monkeypatch.delenv("PARTNER_SIM_FAULTS")
    importlib.reload(module)
