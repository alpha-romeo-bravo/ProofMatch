"""Product rules: construction validates internal consistency."""

import dataclasses
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest

from proofmatch.domain.catalog import ProductRules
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
