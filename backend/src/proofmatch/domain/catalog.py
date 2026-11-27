"""Published product rules: what one version of a loan product accepts and may charge.

Amounts are integer cents. Rates and fees are ``Decimal`` percentages (``12`` means 12%).
``max_dti`` is a ratio of monthly obligations to monthly income (``0.43`` means 43%).
"""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, fields
from decimal import Decimal
from itertools import pairwise
from typing import Any
from uuid import UUID

from proofmatch.domain.intent import US_STATES, CreditBand, Employment, Purpose

__all__ = ["ProductRules", "catalog_version", "rules_as_plain"]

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


def _plain(value: Any) -> Any:
    """A JSON-serialisable form of a rule value, independent of how it was stored."""
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, frozenset):
        return sorted(_plain(item) for item in value)
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, str):  # includes the string enums
        return str(value)
    return value


def rules_as_plain(rules: ProductRules) -> dict[str, Any]:
    """Every rule of a product version as JSON-serialisable values, in a stable form."""
    return {field.name: _plain(getattr(rules, field.name)) for field in fields(rules)}


def catalog_version(
    partners: Iterable[tuple[str, str]],
    products: Iterable[ProductRules],
    documents: Iterable[tuple[UUID, str, str]],
) -> str:
    """A short fingerprint of a catalog: 12 hex characters of a SHA-256 digest.

    ``partners`` are ``(key, name)`` pairs, ``documents`` are ``(product_version_id, kind,
    content_hash)`` triples. The digest covers every product rule, so any change to a published
    rule or document gives a new version. The order of the inputs does not matter.
    """
    payload = {
        "partners": sorted([key, name] for key, name in partners),
        "products": [
            rules_as_plain(rules)
            for rules in sorted(products, key=lambda rules: (rules.partner_key, rules.product_key))
        ],
        "documents": sorted(
            [str(version_id), kind, digest] for version_id, kind, digest in documents
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
