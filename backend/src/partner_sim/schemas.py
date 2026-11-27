"""Wire shapes of the partner simulator.

A quoted product carries ``interest_rate`` and ``fee_pct`` as decimal strings and a
``term_months``. A declined product carries the same keys with ``null`` for those three values,
so every quote has one shape. No response carries a money amount.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from proofmatch.domain.intent import CreditBand

__all__ = ["IntentIn", "ProductRef", "Quote", "QuoteRequest", "QuoteResponse"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProductRef(_Strict):
    product_key: str = Field(min_length=1, max_length=128)
    version: int = Field(ge=1, strict=True)


class IntentIn(_Strict):
    amount_cents: int = Field(gt=0, strict=True)
    credit_band: CreditBand
    preferred_term_months: int | None = Field(default=None, gt=0, strict=True)


class QuoteRequest(_Strict):
    request_id: str = Field(min_length=1, max_length=128)
    products: list[ProductRef] = Field(min_length=1, max_length=100)
    intent: IntentIn


class Quote(_Strict):
    product_key: str
    version: int
    decision: Literal["quoted", "declined"]
    interest_rate: str | None
    fee_pct: str | None
    term_months: int | None


class QuoteResponse(_Strict):
    partner_key: str
    quotes: list[Quote]
