"""Published product rules: what one version of a loan product accepts and may charge.

Amounts are integer cents. Rates and fees are ``Decimal`` percentages (``12`` means 12%).
``max_dti`` is a ratio of monthly obligations to monthly income (``0.43`` means 43%).
"""

from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise
from typing import Any
from uuid import UUID

from proofmatch.domain.intent import US_STATES, CreditBand, Employment, Purpose

__all__ = ["ProductRules"]

_ZERO = Decimal(0)


def _text(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _int(name: str, value: Any, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _decimal(name: str, value: Any, *, positive: bool = False) -> None:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")
    if value < _ZERO or (positive and value == _ZERO):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")


def _members(name: str, value: Any, allowed: frozenset[Any]) -> None:
    if not isinstance(value, frozenset) or not value <= allowed:
        raise ValueError(f"{name} must be a frozenset of known values")


@dataclass(frozen=True, slots=True)
class ProductRules:
    """One immutable product version. Construction validates internal consistency."""

    partner_key: str
    product_key: str
    product_version_id: UUID
    version: int
    name: str
    min_amount_cents: int
    max_amount_cents: int
    terms_months: tuple[int, ...]
    min_credit_band: CreditBand
    min_annual_income_cents: int
    max_dti: Decimal
    allowed_states: frozenset[str]
    allowed_purposes: frozenset[Purpose]
    allowed_employment: frozenset[Employment]
    rate_min: Decimal
    rate_max: Decimal
    fee_pct_min: Decimal
    fee_pct_max: Decimal
    prepayment_penalty: bool
    late_fee_cents: int
    sponsored: bool

    def __post_init__(self) -> None:
        _text("partner_key", self.partner_key)
        _text("product_key", self.product_key)
        _text("name", self.name)
        _int("version", self.version, minimum=1)
        _int("min_amount_cents", self.min_amount_cents, minimum=1)
        _int("max_amount_cents", self.max_amount_cents, minimum=self.min_amount_cents)
        _int("min_annual_income_cents", self.min_annual_income_cents, minimum=0)
        _int("late_fee_cents", self.late_fee_cents, minimum=0)
        _decimal("max_dti", self.max_dti, positive=True)
        _decimal("rate_min", self.rate_min)
        _decimal("rate_max", self.rate_max)
        _decimal("fee_pct_min", self.fee_pct_min)
        _decimal("fee_pct_max", self.fee_pct_max)
        if self.rate_min > self.rate_max:
            raise ValueError("rate_min must not exceed rate_max")
        if self.fee_pct_min > self.fee_pct_max:
            raise ValueError("fee_pct_min must not exceed fee_pct_max")
        terms: Any = self.terms_months
        if (
            not isinstance(terms, tuple)
            or not terms
            or any(isinstance(t, bool) or not isinstance(t, int) or t < 1 for t in terms)
            or any(a >= b for a, b in pairwise(terms))
        ):
            raise ValueError("terms_months must be a non-empty tuple of ascending positive ints")
        band: Any = self.min_credit_band
        if band not in (
            CreditBand.EXCELLENT,
            CreditBand.GOOD,
            CreditBand.FAIR,
            CreditBand.POOR,
        ):
            raise ValueError("min_credit_band must be excellent, good, fair or poor")
        _members("allowed_states", self.allowed_states, US_STATES)
        _members("allowed_purposes", self.allowed_purposes, frozenset(Purpose))
        _members("allowed_employment", self.allowed_employment, frozenset(Employment))
