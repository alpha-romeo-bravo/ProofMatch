"""HTTP gateway to partner quote services.

Protections, in the order they apply to one call:

* a per-partner circuit breaker refuses the call at once while the partner is known to be down;
* a per-partner limit bounds how many requests are in flight to that partner;
* each attempt has a timeout, never longer than what is left of the call's deadline;
* one retry (configurable) on a connection error, timeout or HTTP 5xx, after a short random
  pause, and only when what is left of the deadline still fits a full timeout;
* the body must arrive unencoded, is read with a size cap and is parsed strictly (see
  ``schemas``).

A partner fault never raises. Nothing from a rejected answer is logged: only the partner key,
the reason, the latency and the number of attempts.
"""

import asyncio
import secrets
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from time import monotonic as _monotonic
from typing import Any, Final
from urllib.parse import quote as url_quote

import httpx
import structlog

from proofmatch.adapters.partners.breaker import CircuitBreaker
from proofmatch.adapters.partners.schemas import (
    MAX_BODY_BYTES,
    MalformedResponse,
    parse_quote_response,
)
from proofmatch.application.ports import (
    PartnerFailed,
    PartnerFailureReason,
    PartnerQuoted,
    PartnerResult,
    PartnerTerms,
)
from proofmatch.config.settings import Settings
from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.intent import Intent

__all__ = ["HttpPartnerGateway"]

_REQUEST_ID_HEADER: Final = "X-Request-ID"
_NO_ENCODING: Final = "identity"
_JITTER_MIN_S: Final = 0.05
_JITTER_MAX_S: Final = 0.25

_log = structlog.get_logger(__name__)

Sleep = Callable[[float], Awaitable[None]]


def _random_draw() -> float:
    """A uniform draw in [0, 1) for retry jitter."""
    return secrets.randbelow(1_000_000) / 1_000_000


@dataclass(frozen=True, slots=True)
class _Failure:
    reason: PartnerFailureReason
    transient: bool


def _wire_request(
    products: Sequence[ProductRules], intent: Intent, request_id: str
) -> dict[str, Any]:
    """The only intent fields a partner sees: the amount, the credit band, the preferred term."""
    wire_intent: dict[str, Any] = {
        "amount_cents": intent.amount_cents,
        "credit_band": intent.credit_band.value,
    }
    if intent.preferred_term_months is not None:
        wire_intent["preferred_term_months"] = intent.preferred_term_months
    return {
        "request_id": request_id,
        "products": [{"product_key": p.product_key, "version": p.version} for p in products],
        "intent": wire_intent,
    }


class HttpPartnerGateway:
    """Implements the ``PartnerGateway`` port over HTTP.

    ``client``, ``sleep``, ``rng`` (a draw in ``[0, 1)``) and ``monotonic`` can be replaced in
    tests. A client the gateway creates itself is closed by ``aclose``; one passed in is not.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
        rng: Callable[[], float] = _random_draw,
        monotonic: Callable[[], float] = _monotonic,
    ) -> None:
        self._timeout_s = settings.partner_timeout_s
        self._retries = settings.partner_retries
        self._breaker_failures = settings.breaker_failures
        self._breaker_open_s = settings.breaker_open_s
        self._concurrency = settings.partner_concurrency
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.partner_sim_url,
            timeout=httpx.Timeout(settings.partner_timeout_s),
            follow_redirects=False,
        )
        self._sleep = sleep
        self._rng = rng
        self._monotonic = monotonic
        self._breakers: dict[str, CircuitBreaker] = {}
        self._slots: dict[str, asyncio.Semaphore] = {}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _breaker(self, partner_key: str) -> CircuitBreaker:
        breaker = self._breakers.get(partner_key)
        if breaker is None:
            breaker = CircuitBreaker(
                failures=self._breaker_failures,
                open_s=self._breaker_open_s,
                monotonic=self._monotonic,
            )
            self._breakers[partner_key] = breaker
        return breaker

    def _slots_for(self, partner_key: str) -> asyncio.Semaphore:
        slots = self._slots.get(partner_key)
        if slots is None:
            slots = asyncio.Semaphore(self._concurrency)
            self._slots[partner_key] = slots
        return slots

    async def request_quotes(
        self,
        partner_key: str,
        products: Sequence[ProductRules],
        intent: Intent,
        *,
        request_id: str,
        deadline: float,
    ) -> PartnerResult:
        requested = self._requested(partner_key, products)
        started = self._monotonic()
        breaker = self._breaker(partner_key)
        if not breaker.allow():
            return self._fail(partner_key, "circuit_open", started, 0, level="info")

        settled = False
        try:
            result = await self._call(
                partner_key, requested, intent, request_id, started, started + deadline
            )
            if isinstance(result, PartnerQuoted):
                breaker.record_success()
            elif result.attempts > 0:
                breaker.record_failure()
            else:
                breaker.abandon()
            settled = True
            return result
        finally:
            if not settled:  # cancelled or crashed: free a half-open probe slot
                breaker.abandon()

    @staticmethod
    def _requested(
        partner_key: str, products: Sequence[ProductRules]
    ) -> dict[tuple[str, int], ProductRules]:
        if not products:
            raise ValueError("products must not be empty")
        requested: dict[tuple[str, int], ProductRules] = {}
        for rules in products:
            if rules.partner_key != partner_key:
                raise ValueError("every product must belong to the partner being called")
            key = (rules.product_key, rules.version)
            if key in requested:
                raise ValueError("duplicate product in the request")
            requested[key] = rules
        return requested

    async def _call(
        self,
        partner_key: str,
        requested: dict[tuple[str, int], ProductRules],
        intent: Intent,
        request_id: str,
        started: float,
        deadline_at: float,
    ) -> PartnerResult:
        slots = self._slots_for(partner_key)
        try:
            async with asyncio.timeout(max(deadline_at - self._monotonic(), 0.0)):
                await slots.acquire()
        except TimeoutError:
            return self._fail(partner_key, "timeout", started, 0)

        attempts = 0
        try:
            url = f"/partners/{url_quote(partner_key, safe='')}/quotes"
            payload = _wire_request(list(requested.values()), intent, request_id)
            while True:
                remaining = deadline_at - self._monotonic()
                if remaining <= 0:
                    return self._fail(partner_key, "timeout", started, attempts)
                attempts += 1
                outcome = await self._attempt(
                    url,
                    payload,
                    request_id,
                    partner_key,
                    requested,
                    min(self._timeout_s, remaining),
                )
                if not isinstance(outcome, _Failure):
                    return PartnerQuoted(
                        terms=outcome,
                        latency_ms=self._elapsed_ms(started),
                        attempts=attempts,
                    )
                if outcome.transient and attempts <= self._retries:
                    pause = _JITTER_MIN_S + self._rng() * (_JITTER_MAX_S - _JITTER_MIN_S)
                    if deadline_at - self._monotonic() - pause >= self._timeout_s:
                        _log.warning(
                            "partner.quote.retry", partner=partner_key, reason=outcome.reason
                        )
                        await self._sleep(pause)
                        continue
                return self._fail(partner_key, outcome.reason, started, attempts)
        finally:
            slots.release()

    async def _attempt(
        self,
        url: str,
        payload: dict[str, Any],
        request_id: str,
        partner_key: str,
        requested: dict[tuple[str, int], ProductRules],
        timeout_s: float,
    ) -> list[PartnerTerms] | _Failure:
        try:
            async with (
                asyncio.timeout(timeout_s),
                self._client.stream(
                    "POST",
                    url,
                    json=payload,
                    headers={_REQUEST_ID_HEADER: request_id, "Accept-Encoding": _NO_ENCODING},
                ) as response,
            ):
                status = response.status_code
                if status >= 500:
                    return _Failure("unavailable", transient=True)
                if status != 200:
                    return _Failure("unavailable", transient=False)
                encoding = response.headers.get("content-encoding")
                if encoding is not None and encoding.strip().lower() != _NO_ENCODING:
                    return _Failure("malformed_response", transient=False)
                body = await self._read_capped(response)
        except (TimeoutError, httpx.TimeoutException):
            return _Failure("timeout", transient=True)
        except httpx.TransportError:
            return _Failure("unavailable", transient=True)
        except httpx.DecodingError:
            return _Failure("malformed_response", transient=False)
        except httpx.HTTPError:
            return _Failure("unavailable", transient=False)

        if body is None:
            return _Failure("malformed_response", transient=False)
        try:
            return parse_quote_response(body, partner_key, requested)
        except MalformedResponse:
            return _Failure("malformed_response", transient=False)

    @staticmethod
    async def _read_capped(response: httpx.Response) -> bytes | None:
        """The body, or ``None`` when it is larger than the cap (reading stops at the cap)."""
        declared = response.headers.get("content-length", "")
        if declared.isascii() and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return None
        chunks: list[bytes] = []
        size = 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                return None
            chunks.append(chunk)
        return b"".join(chunks)

    def _elapsed_ms(self, started: float) -> int:
        return max(0, round((self._monotonic() - started) * 1000))

    def _fail(
        self,
        partner_key: str,
        reason: PartnerFailureReason,
        started: float,
        attempts: int,
        *,
        level: str = "warning",
    ) -> PartnerFailed:
        latency_ms = self._elapsed_ms(started)
        getattr(_log, level)(
            f"partner.quote.{reason}",
            partner=partner_key,
            reason=reason,
            latency_ms=latency_ms,
            attempts=attempts,
        )
        return PartnerFailed(reason=reason, latency_ms=latency_ms, attempts=attempts)
