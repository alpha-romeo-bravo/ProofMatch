"""The daily allowance for model calls.

``SpendGuard`` wraps any provider. Before each call it reads what today (a UTC day) has used so
far; at or above either cap the call is refused without reaching the provider. Every attempt is
written to the call log, success or failure, as counts and codes only: never any text.

Only a provider that spends real quota is metered. Its allowance counts the rows of that
provider and rows of unknown origin; the fake and replay providers spend nothing, so their guard
is unmetered: it still writes every row but never reads the totals and never refuses.
"""

from datetime import UTC, datetime

import structlog

from proofmatch.application.ports import (
    Clock,
    DailyCapReached,
    LlmCallLog,
    LlmCallRecord,
    LLMError,
    LLMProvider,
    LLMUnavailable,
    StructuredRequest,
    StructuredResult,
)

__all__ = ["SpendGuard"]

_log = structlog.get_logger(__name__)


def _elapsed_ms(start: datetime, end: datetime) -> int:
    return max(0, round((end - start).total_seconds() * 1000))


class SpendGuard:
    """A provider that stops calling the model once today's call or token cap is reached.

    The caps are checked before a call, against the calls of ``provider_name`` already recorded
    today (and rows whose provider is unknown), so concurrent calls can overshoot a cap by the
    number that were in flight together. A refused attempt is recorded with
    ``error_code="daily_cap_reached"`` and does not count toward the caps. When the log cannot be
    read the guard fails closed (the call is refused as unavailable); when it cannot be written
    the call's outcome is still returned and the loss is logged.

    With ``metered=False`` the caps do not apply: the totals are not read and no call is refused,
    but every attempt is still recorded with ``provider_name``.
    """

    def __init__(
        self,
        provider: LLMProvider,
        calls: LlmCallLog,
        clock: Clock,
        *,
        call_cap: int,
        token_cap: int,
        provider_name: str,
        metered: bool = True,
    ) -> None:
        self._provider = provider
        self._calls = calls
        self._clock = clock
        self._call_cap = call_cap
        self._token_cap = token_cap
        self._provider_name = provider_name
        self._metered = metered

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        started = self._clock.now()
        if self._metered:
            await self._check_allowance(request, started)

        try:
            result = await self._provider.generate(request)
        except LLMError as error:
            latency_ms = _elapsed_ms(started, self._clock.now())
            await self._record(request, started, request.model, 0, 0, latency_ms, None, error.code)
            _log.warning(
                f"llm.call.{error.code}",
                purpose=request.purpose,
                model=request.model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=latency_ms,
            )
            raise
        await self._record(
            request,
            started,
            result.model,
            result.input_tokens,
            result.output_tokens,
            result.latency_ms,
            result.stop_reason,
            None,
        )
        _log.info(
            "llm.call.ok",
            purpose=request.purpose,
            model=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=result.latency_ms,
        )
        return result

    async def _check_allowance(self, request: StructuredRequest, started: datetime) -> None:
        day_start = started.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            calls, tokens = await self._calls.totals_since(day_start, self._provider_name)
        except Exception as error:
            _log.warning(
                "llm.call.totals_failed", purpose=request.purpose, error=type(error).__name__
            )
            raise LLMUnavailable("the daily totals could not be read", retryable=True) from error

        if calls >= self._call_cap or tokens >= self._token_cap:
            await self._record(request, started, request.model, 0, 0, 0, None, DailyCapReached.code)
            _log.warning(
                "llm.call.daily_cap_reached",
                purpose=request.purpose,
                model=request.model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
            )
            raise DailyCapReached("the daily model allowance is used up")

    async def _record(
        self,
        request: StructuredRequest,
        at: datetime,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        stop_reason: str | None,
        error_code: str | None,
    ) -> None:
        try:
            await self._calls.record(
                LlmCallRecord(
                    purpose=request.purpose,
                    model=model,
                    prompt_version=request.prompt_id,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=latency_ms,
                    stop_reason=stop_reason,
                    error_code=error_code,
                    provider=self._provider_name,
                    run_id=request.run_id,
                    created_at=at,
                )
            )
        except Exception as error:
            _log.warning(
                "llm.call.record_failed", purpose=request.purpose, error=type(error).__name__
            )
