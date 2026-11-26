"""Product rules: construction validates internal consistency."""

import dataclasses
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest

from proofmatch.domain.catalog import ProductRules, catalog_version
from proofmatch.domain.intent import CreditBand, Employment, Purpose

D = Decimal


def make_rules(**overrides: Any) -> ProductRules:
    base: dict[str, Any] = {
        "partner_key": "partner-a",
        "product_key": "standard",
        "product_version_id": UUID(int=1),
        "version": 1,
        "name": "Standard Loan",
        "min_amount_cents": 100_000,
        "max_amount_cents": 5_000_000,
        "terms_months": (12, 24, 36),
        "min_credit_band": CreditBand.FAIR,
        "min_annual_income_cents": 2_400_000,
        "max_dti": D("0.43"),
        "allowed_states": frozenset({"CA", "NY"}),
        "allowed_purposes": frozenset(Purpose),
        "allowed_employment": frozenset(Employment),
        "rate_min": D("8"),
        "rate_max": D("24"),
        "fee_pct_min": D("0"),
        "fee_pct_max": D("5"),
        "prepayment_penalty": False,
        "late_fee_cents": 2_500,
        "sponsored": False,
    }
    base.update(overrides)
    return ProductRules(**base)


def test_valid_rules_are_frozen() -> None:
    rules = make_rules()
    with pytest.raises(dataclasses.FrozenInstanceError):
        rules.version = 2  # type: ignore[misc]


def test_equal_bounds_are_allowed() -> None:
    rules = make_rules(
        min_amount_cents=500_000,
        max_amount_cents=500_000,
        rate_min=D("10"),
        rate_max=D("10"),
        fee_pct_min=D("2"),
        fee_pct_max=D("2"),
        terms_months=(36,),
    )
    assert rules.terms_months == (36,)


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_amount_cents": 0},
        {"min_amount_cents": 6_000_000},
        {"max_amount_cents": 99_999},
        {"terms_months": ()},
        {"terms_months": (24, 12)},
        {"terms_months": (12, 12, 24)},
        {"terms_months": (0, 12)},
        {"terms_months": (12.0, 24)},
        {"terms_months": [12, 24]},
        {"rate_min": D("-0.1")},
        {"rate_min": D("30")},
        {"rate_max": D("NaN")},
        {"rate_min": 8},
        {"fee_pct_min": D("-1")},
        {"fee_pct_min": D("6")},
        {"max_dti": D("0")},
        {"max_dti": D("-0.1")},
        {"min_annual_income_cents": -1},
        {"late_fee_cents": -1},
        {"version": 0},
        {"min_credit_band": CreditBand.UNSURE},
        {"min_credit_band": "platinum"},
        {"allowed_states": frozenset({"ZZ"})},
        {"allowed_purposes": frozenset({"gambling"})},
        {"allowed_employment": frozenset({"astronaut"})},
        {"allowed_states": ["CA"]},
        {"partner_key": ""},
        {"product_key": ""},
        {"name": ""},
    ],
)
def test_inconsistent_rules_raise(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_rules(**overrides)


def test_catalog_version_is_twelve_hex_characters() -> None:
    version = catalog_version([("partner-a", "Partner A")], [make_rules()], [])
    assert len(version) == 12
    assert int(version, 16) >= 0


def test_catalog_version_ignores_input_order() -> None:
    first = make_rules(product_key="one", product_version_id=UUID(int=1))
    second = make_rules(product_key="two", product_version_id=UUID(int=2))
    documents = [(UUID(int=1), "terms", "a" * 64), (UUID(int=2), "fees", "b" * 64)]
    partners = [("partner-a", "Partner A"), ("partner-b", "Partner B")]
    forward = catalog_version(partners, [first, second], documents)
    backward = catalog_version(partners[::-1], [second, first], documents[::-1])
    assert forward == backward


def test_catalog_version_ignores_trailing_zeros_in_decimals() -> None:
    a = catalog_version([], [make_rules(rate_min=D("8"), max_dti=D("0.43"))], [])
    b = catalog_version([], [make_rules(rate_min=D("8.000"), max_dti=D("0.430"))], [])
    assert a == b


@pytest.mark.parametrize(
    "overrides",
    [
        {"rate_max": D("25")},
        {"allowed_states": frozenset({"CA"})},
        {"min_credit_band": CreditBand.GOOD},
        {"terms_months": (12, 24)},
        {"sponsored": True},
    ],
)
def test_catalog_version_changes_when_a_rule_changes(overrides: dict[str, Any]) -> None:
    assert catalog_version([], [make_rules()], []) != catalog_version(
        [], [make_rules(**overrides)], []
    )


def test_catalog_version_changes_when_a_document_changes() -> None:
    rules = make_rules()
    first = catalog_version([], [rules], [(rules.product_version_id, "terms", "a" * 64)])
    second = catalog_version([], [rules], [(rules.product_version_id, "terms", "b" * 64)])
    assert first != second
