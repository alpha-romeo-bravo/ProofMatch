"""The intent model: required fields, enums and validation."""

import dataclasses
from decimal import Decimal
from typing import Any

import pytest

from proofmatch.domain.intent import (
    US_STATES,
    CreditBand,
    Employment,
    Intent,
    Purpose,
    intent_from_plain,
    intent_to_plain,
)


def make_intent(**overrides: Any) -> Intent:
    fields: dict[str, Any] = {
        "amount_cents": 800_000,
        "purpose": Purpose.DEBT_CONSOLIDATION,
        "credit_band": CreditBand.FAIR,
        "annual_income_cents": 4_800_000,
        "employment": Employment.EMPLOYED,
        "state": "TX",
    }
    fields.update(overrides)
    return Intent(**fields)


def test_enum_values_are_the_documented_wire_values() -> None:
    assert [m.value for m in CreditBand] == ["excellent", "good", "fair", "poor", "unsure"]
    assert [m.value for m in Purpose] == [
        "debt_consolidation",
        "home_improvement",
        "major_purchase",
        "medical",
        "other",
    ]
    assert [m.value for m in Employment] == [
        "employed",
        "self_employed",
        "retired",
        "unemployed",
        "student",
    ]


def test_us_states_are_fifty_states_and_dc() -> None:
    assert len(US_STATES) == 51
    assert {"DC", "TX", "CA", "NY", "AK", "HI"} <= US_STATES
    assert "PR" not in US_STATES


def test_minimal_intent_has_no_optional_fields() -> None:
    intent = make_intent()
    assert intent.monthly_debt_cents is None
    assert intent.preferred_term_months is None
    assert intent.max_monthly_payment_cents is None
    assert intent.current_debt_apr is None


def test_full_intent_keeps_every_field() -> None:
    intent = make_intent(
        monthly_debt_cents=30_000,
        preferred_term_months=48,
        max_monthly_payment_cents=25_000,
        current_debt_apr=Decimal("22.5"),
    )
    assert intent.monthly_debt_cents == 30_000
    assert intent.preferred_term_months == 48
    assert intent.max_monthly_payment_cents == 25_000
    assert intent.current_debt_apr == Decimal("22.5")


def test_monthly_income_is_annual_floor_divided_by_twelve() -> None:
    assert make_intent(annual_income_cents=4_800_000).monthly_income_cents == 400_000
    assert make_intent(annual_income_cents=4_800_011).monthly_income_cents == 400_000
    assert make_intent(annual_income_cents=0).monthly_income_cents == 0


def test_strings_are_coerced_to_enums() -> None:
    intent = make_intent(purpose="medical", credit_band="good", employment="retired")
    assert intent.purpose is Purpose.MEDICAL
    assert intent.credit_band is CreditBand.GOOD
    assert intent.employment is Employment.RETIRED


def test_state_is_normalised_to_upper_case() -> None:
    assert make_intent(state=" tx ").state == "TX"


def test_intent_is_frozen() -> None:
    intent = make_intent()
    with pytest.raises(dataclasses.FrozenInstanceError):
        intent.amount_cents = 1  # type: ignore[misc]


@pytest.mark.parametrize("state", ["ZZ", "T", "TEXAS", "", "PR", "1A"])
def test_invalid_state_raises(state: str) -> None:
    with pytest.raises(ValueError, match="state"):
        make_intent(state=state)


def test_non_string_state_raises() -> None:
    with pytest.raises(ValueError, match="state"):
        make_intent(state=12)


@pytest.mark.parametrize("amount", [0, -1, -800_000])
def test_non_positive_amount_raises(amount: int) -> None:
    with pytest.raises(ValueError, match="amount_cents"):
        make_intent(amount_cents=amount)


def test_negative_income_raises_and_zero_is_allowed() -> None:
    with pytest.raises(ValueError, match="annual_income_cents"):
        make_intent(annual_income_cents=-1)
    assert make_intent(annual_income_cents=0).annual_income_cents == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("monthly_debt_cents", -1),
        ("preferred_term_months", 0),
        ("preferred_term_months", -12),
        ("max_monthly_payment_cents", 0),
        ("max_monthly_payment_cents", -5),
        ("current_debt_apr", Decimal("-0.1")),
        ("current_debt_apr", Decimal("NaN")),
        ("current_debt_apr", Decimal("Infinity")),
    ],
)
def test_invalid_optional_fields_raise(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        make_intent(**{field: value})


def test_zero_monthly_debt_is_allowed() -> None:
    assert make_intent(monthly_debt_cents=0).monthly_debt_cents == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("purpose", "vacation"),
        ("credit_band", "stellar"),
        ("employment", "astronaut"),
        ("purpose", None),
        ("credit_band", 3),
    ],
)
def test_unknown_enum_values_raise_value_error(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        make_intent(**{field: value})


@pytest.mark.parametrize(
    "field",
    ["amount_cents", "annual_income_cents", "monthly_debt_cents", "preferred_term_months"],
)
@pytest.mark.parametrize("value", [True, 1.5, "100"])
def test_money_and_count_fields_must_be_integers(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        make_intent(**{field: value})


@pytest.mark.parametrize("value", [22.5, "22.5", 22])
def test_current_debt_apr_must_be_decimal(value: Any) -> None:
    with pytest.raises(ValueError, match="current_debt_apr"):
        make_intent(current_debt_apr=value)


def test_plain_form_is_json_safe_and_round_trips() -> None:
    intent = make_intent(
        monthly_debt_cents=30_000,
        preferred_term_months=36,
        max_monthly_payment_cents=40_000,
        current_debt_apr=Decimal("22.50"),
    )
    plain = intent_to_plain(intent)
    assert plain == {
        "amount_cents": 800_000,
        "purpose": "debt_consolidation",
        "credit_band": "fair",
        "annual_income_cents": 4_800_000,
        "employment": "employed",
        "state": "TX",
        "monthly_debt_cents": 30_000,
        "preferred_term_months": 36,
        "max_monthly_payment_cents": 40_000,
        "current_debt_apr": "22.5",
    }
    assert intent_from_plain(plain) == intent


def test_plain_form_of_a_minimal_intent_has_null_optionals() -> None:
    plain = intent_to_plain(make_intent())
    assert plain["monthly_debt_cents"] is None
    assert plain["current_debt_apr"] is None
    assert intent_from_plain(plain) == make_intent()


def test_plain_form_does_not_depend_on_decimal_spelling() -> None:
    assert intent_to_plain(make_intent(current_debt_apr=Decimal("6.0"))) == intent_to_plain(
        make_intent(current_debt_apr=Decimal("6.00"))
    )
    assert (
        intent_to_plain(make_intent(current_debt_apr=Decimal("100")))["current_debt_apr"] == "100"
    )


def test_intent_from_plain_validates() -> None:
    plain = intent_to_plain(make_intent())
    with pytest.raises(ValueError, match="state"):
        intent_from_plain({**plain, "state": "ZZ"})
    with pytest.raises(ValueError):
        intent_from_plain({k: v for k, v in plain.items() if k != "amount_cents"})
