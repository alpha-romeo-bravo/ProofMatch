"""Simulated lending partners used for local development and demos.

The catalog is generated in memory and the service never touches the database. Faults are read
once, when the module is imported, from ``PARTNER_SIM_FAULTS`` (see ``partner_sim.faults``); an
invalid value stops the process with a clear error.
"""

import asyncio
import os
from collections.abc import Awaitable, Callable, Mapping
from decimal import Decimal
from typing import Any, Literal

import structlog
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from partner_sim.faults import ENV_VAR, Fault, latency_seconds, parse_faults, should_fail
from partner_sim.pricing import price_terms
from partner_sim.schemas import Quote, QuoteRequest, QuoteResponse
from proofmatch.api.middleware import RequestIdMiddleware
from proofmatch.domain.catalog import ProductRules
from proofmatch.seed.generator import Catalog, generate_catalog

__all__ = ["app", "create_app"]

Sleep = Callable[[float], Awaitable[None]]

_log = structlog.get_logger("partner_sim")
_BEYOND_BOUNDS = Decimal(10)


class HealthResponse(BaseModel):
    status: Literal["ok"]


def _quote(rules: ProductRules, request: QuoteRequest) -> Quote:
    priced = price_terms(rules, request.intent.credit_band, request.intent.preferred_term_months)
    if priced is None:
        return Quote(
            product_key=rules.product_key,
            version=rules.version,
            decision="declined",
            interest_rate=None,
            fee_pct=None,
            term_months=None,
        )
    return Quote(
        product_key=rules.product_key,
        version=rules.version,
        decision="quoted",
        interest_rate=str(priced.interest_rate),
        fee_pct=str(priced.fee_pct),
        term_months=priced.term_months,
    )


def _malformed(rules: ProductRules, request: QuoteRequest) -> dict[str, Any]:
    """A structurally wrong quote: a rate beyond the product bounds and an unexpected field."""
    quote = _quote(rules, request).model_dump()
    quote["decision"] = "quoted"
    quote["interest_rate"] = str(rules.rate_max + _BEYOND_BOUNDS)
    quote["fee_pct"] = str(rules.fee_pct_max)
    quote["term_months"] = rules.terms_months[0]
    quote["internal_note"] = "unexpected field"
    return quote


def create_app(
    faults: Mapping[str, Fault] | None = None,
    catalog: Catalog | None = None,
    sleep: Sleep | None = None,
) -> FastAPI:
    """Build the simulator. ``faults`` default to none; ``sleep`` can be replaced in tests."""
    catalog = catalog or generate_catalog()
    faults = faults or {}
    pause: Sleep = sleep or asyncio.sleep
    products: dict[str, dict[tuple[str, int], ProductRules]] = {p.key: {} for p in catalog.partners}
    for product in catalog.products:
        rules = product.rules
        products[rules.partner_key][(rules.product_key, rules.version)] = rules

    for partner_key, fault in faults.items():
        _log.warning("partner_sim.fault_enabled", partner=partner_key, **fault.model_dump())

    application = FastAPI(title="ProofMatch partner simulator", version="0.1.0")

    @application.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.post("/partners/{partner_key}/quotes", response_model=QuoteResponse)
    async def quotes(partner_key: str, body: QuoteRequest) -> Response:
        offered = products.get(partner_key)
        if offered is None:
            raise HTTPException(status_code=404, detail="unknown partner")
        fault = faults.get(partner_key, Fault())
        if fault.down:
            raise HTTPException(status_code=503, detail="partner unavailable")
        if fault.latency_ms:
            await pause(latency_seconds(fault, body.request_id))
        if fault.error_rate and should_fail(fault.error_rate, body.request_id):
            raise HTTPException(status_code=500, detail="partner error")

        selected: list[ProductRules] = []
        for ref in body.products:
            rules = offered.get((ref.product_key, ref.version))
            if rules is None:
                raise HTTPException(status_code=422, detail="unknown product or version")
            selected.append(rules)

        if fault.malformed:
            return JSONResponse(
                {
                    "partner_key": partner_key,
                    "quotes": [_malformed(rules, body) for rules in selected],
                }
            )
        result = QuoteResponse(
            partner_key=partner_key, quotes=[_quote(rules, body) for rules in selected]
        )
        return JSONResponse(result.model_dump())

    application.add_middleware(RequestIdMiddleware)
    return application


def _app_from_environment() -> FastAPI:
    catalog = generate_catalog()
    faults = parse_faults(os.environ.get(ENV_VAR), {p.key for p in catalog.partners})
    return create_app(faults, catalog)


app = _app_from_environment()
