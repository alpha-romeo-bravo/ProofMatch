"""What a person wants: a validated loan intent.

All money is integer cents. ``current_debt_apr`` is a ``Decimal`` percentage.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum, StrEnum
from typing import Any

__all__ = [
    "US_STATES",
    "CreditBand",
    "Employment",
    "Intent",
    "Purpose",
    "intent_from_plain",
    "intent_to_plain",
]


class CreditBand(StrEnum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    UNSURE = "unsure"


class Purpose(StrEnum):
    DEBT_CONSOLIDATION = "debt_consolidation"
    HOME_IMPROVEMENT = "home_improvement"
    MAJOR_PURCHASE = "major_purchase"
    MEDICAL = "medical"
    OTHER = "other"


class Employment(StrEnum):
    EMPLOYED = "employed"
    SELF_EMPLOYED = "self_employed"
    RETIRED = "retired"
    UNEMPLOYED = "unemployed"
    STUDENT = "student"


US_STATES: frozenset[str] = frozenset(
    {
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
        "DC",
    }
)


def _int_field(name: str, value: Any, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _optional_int_field(name: str, value: Any, *, minimum: int) -> None:
    if value is not None:
        _int_field(name, value, minimum=minimum)


def _enum_field[E: Enum](name: str, enum_type: type[E], value: Any) -> E:
    try:
        return enum_type(value)
    except (ValueError, TypeError):
        allowed = ", ".join(member.value for member in enum_type)
        raise ValueError(f"{name} must be one of: {allowed}") from None


@dataclass(frozen=True, slots=True)
class Intent:
    """A loan request. Construction validates; an ``Intent`` that exists is well-formed."""

    amount_cents: int
    purpose: Purpose
    credit_band: CreditBand
    annual_income_cents: int
    employment: Employment
    state: str
    monthly_debt_cents: int | None = None
    preferred_term_months: int | None = None
    max_monthly_payment_cents: int | None = None
    current_debt_apr: Decimal | None = None

    def __post_init__(self) -> None:
        _int_field("amount_cents", self.amount_cents, minimum=1)
        _int_field("annual_income_cents", self.annual_income_cents, minimum=0)
        _optional_int_field("monthly_debt_cents", self.monthly_debt_cents, minimum=0)
        _optional_int_field("preferred_term_months", self.preferred_term_months, minimum=1)
        _optional_int_field("max_monthly_payment_cents", self.max_monthly_payment_cents, minimum=1)
        apr = self.current_debt_apr
        if apr is not None and (
            not isinstance(apr, Decimal) or not apr.is_finite() or apr < Decimal(0)
        ):
            raise ValueError("current_debt_apr must be a finite non-negative Decimal")
        object.__setattr__(self, "purpose", _enum_field("purpose", Purpose, self.purpose))
        object.__setattr__(
            self, "credit_band", _enum_field("credit_band", CreditBand, self.credit_band)
        )
        object.__setattr__(
            self, "employment", _enum_field("employment", Employment, self.employment)
        )
        state: Any = self.state
        normalised = state.strip().upper() if isinstance(state, str) else None
        if normalised not in US_STATES:
            raise ValueError("state must be a two-letter US state or DC code")
        object.__setattr__(self, "state", normalised)

    @property
    def monthly_income_cents(self) -> int:
        return self.annual_income_cents // 12


def intent_to_plain(intent: Intent) -> dict[str, Any]:
    """The intent as JSON-safe values in one canonical spelling (decimals as plain strings)."""
    apr = intent.current_debt_apr
    return {
        "amount_cents": intent.amount_cents,
        "purpose": intent.purpose.value,
        "credit_band": intent.credit_band.value,
        "annual_income_cents": intent.annual_income_cents,
        "employment": intent.employment.value,
        "state": intent.state,
        "monthly_debt_cents": intent.monthly_debt_cents,
        "preferred_term_months": intent.preferred_term_months,
        "max_monthly_payment_cents": intent.max_monthly_payment_cents,
        "current_debt_apr": None if apr is None else format(apr.normalize(), "f"),
    }


def intent_from_plain(plain: Mapping[str, Any]) -> Intent:
    """Rebuild an intent from ``intent_to_plain`` output; raises ``ValueError`` if invalid."""
    apr = plain.get("current_debt_apr")
    try:
        return Intent(
            amount_cents=plain["amount_cents"],
            purpose=plain["purpose"],
            credit_band=plain["credit_band"],
            annual_income_cents=plain["annual_income_cents"],
            employment=plain["employment"],
            state=plain["state"],
            monthly_debt_cents=plain.get("monthly_debt_cents"),
            preferred_term_months=plain.get("preferred_term_months"),
            max_monthly_payment_cents=plain.get("max_monthly_payment_cents"),
            current_debt_apr=None if apr is None else Decimal(apr),
        )
    except (KeyError, ArithmeticError) as error:
        raise ValueError("not a valid stored intent") from error
