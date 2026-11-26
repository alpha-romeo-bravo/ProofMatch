"""Strict parsing of a partner's quote response.

A partner answer is untrusted data. It is parsed with a schema that forbids unknown fields, then
checked against the product versions that were requested: partner, product, version, decision,
rate, fee and term. Any violation rejects the whole response; no part of a rejected answer
survives, and no part of it appears in an error message.
"""

import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from proofmatch.application.ports import PartnerTerms
from proofmatch.domain.catalog import ProductRules

__all__ = ["MAX_BODY_BYTES", "MalformedResponse", "parse_quote_response"]

MAX_BODY_BYTES: Final = 64 * 1024

# Plain decimal notation, ASCII digits only, at most three decimals (the stored precision): no
# sign, exponent, whitespace, NaN or infinity.
_PLAIN_DECIMAL: Final = re.compile(r"[0-9]{1,3}(?:\.[0-9]{1,3})?")


class MalformedResponse(Exception):
    """The response broke the contract. Carries a fixed reason, never partner text."""


class _WireQuote(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    product_key: str = Field(max_length=128)
    version: int
    decision: Literal["quoted", "declined"]
    interest_rate: str | None = Field(max_length=16)
    fee_pct: str | None = Field(max_length=16)
    term_months: int | None


class _WireResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    partner_key: str = Field(max_length=128)
    quotes: list[_WireQuote] = Field(max_length=100)


def _decimal_within(text: str, low: Decimal, high: Decimal) -> Decimal:
    if _PLAIN_DECIMAL.fullmatch(text) is None:
        raise MalformedResponse("not a plain decimal")
    value = Decimal(text)
    if not low <= value <= high:
        raise MalformedResponse("outside the published range")
    return value


def _terms(quote: _WireQuote, rules: ProductRules) -> PartnerTerms:
    if quote.decision == "declined":
        if (quote.interest_rate, quote.fee_pct, quote.term_months) != (None, None, None):
            raise MalformedResponse("declined quote carries terms")
        return PartnerTerms(rules.product_key, rules.version, "declined", None, None, None)
    if quote.interest_rate is None or quote.fee_pct is None or quote.term_months is None:
        raise MalformedResponse("quoted quote lacks terms")
    rate = _decimal_within(quote.interest_rate, rules.rate_min, rules.rate_max)
    fee = _decimal_within(quote.fee_pct, rules.fee_pct_min, rules.fee_pct_max)
    if quote.term_months not in rules.terms_months:
        raise MalformedResponse("term not offered")
    return PartnerTerms(rules.product_key, rules.version, "quoted", rate, fee, quote.term_months)


def parse_quote_response(
    body: bytes, partner_key: str, requested: Mapping[tuple[str, int], ProductRules]
) -> list[PartnerTerms]:
    """The validated terms, in the order of ``requested``, or ``MalformedResponse``.

    Every requested product must appear exactly once and nothing else may appear.
    """
    try:
        wire = _WireResponse.model_validate_json(body)
    except ValidationError:
        raise MalformedResponse("does not match the schema") from None
    if wire.partner_key != partner_key:
        raise MalformedResponse("wrong partner")

    answered: dict[tuple[str, int], _WireQuote] = {}
    for quote in wire.quotes:
        key = (quote.product_key, quote.version)
        if key not in requested or key in answered:
            raise MalformedResponse("unrequested or repeated product")
        answered[key] = quote
    if len(answered) != len(requested):
        raise MalformedResponse("requested product missing")
    return [_terms(answered[key], rules) for key, rules in requested.items()]
