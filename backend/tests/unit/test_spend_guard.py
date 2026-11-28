"""The daily spend guard: caps, refusals that are recorded, and UTC-day totals."""

import uuid
from datetime import UTC, datetime, timedelta, timezone

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application.ports import (
    DailyCapReached,
    LLMError,
    LLMProvider,
    LLMRefused,
    LLMTruncated,
    LLMUnavailable,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.application.spend import SpendGuard
from tests.conftest import LogCapture
from tests.fakes import InMemoryLlmCallLog, ManualClock, make_llm_request

pytestmark = pytest.mark.anyio

# One call to CountingProvider uses 20 input and 2 output tokens.
TOKENS_PER_CALL = 22


class CountingProvider:
    def __init__(self, error: LLMError | None = None) -> None:
        self.calls: list[StructuredRequest] = []
        self.error = error

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return StructuredResult(
            data={"ok": 1},
            model="counted",
            input_tokens=20,
            output_tokens=2,
            latency_ms=7,
            stop_reason="complete",
        )


def _guard(
    inner: LLMProvider,
    log: InMemoryLlmCallLog,
    clock: ManualClock,
    *,
    call_cap: int = 3,
    token_cap: int = 1_000,
    provider_name: str = "gemini",
    metered: bool = True,
) -> SpendGuard:
    return SpendGuard(
        inner,
        log,
        clock,
        call_cap=call_cap,
        token_cap=token_cap,
        provider_name=provider_name,
        metered=metered,
    )


async def test_calls_under_the_cap_pass_and_are_recorded() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    run_id = uuid.uuid4()

    result = await _guard(inner, log, clock).generate(make_llm_request(run_id=run_id))

    assert result.data == {"ok": 1}
    assert len(inner.calls) == 1
    [row] = log.rows
    assert row.purpose == "extract"
    assert row.model == "counted"
    assert row.prompt_version == "extract.v1"
    assert (row.input_tokens, row.output_tokens, row.latency_ms) == (20, 2, 7)
    assert row.stop_reason == "complete"
    assert row.error_code is None
    assert row.run_id == run_id
    assert row.created_at == clock.now()


async def test_refuses_at_exactly_the_call_cap_without_calling_the_inner_provider() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, call_cap=2)
    run_id = uuid.uuid4()

    await guard.generate(make_llm_request())
    await guard.generate(make_llm_request())
    with pytest.raises(DailyCapReached):
        await guard.generate(make_llm_request(run_id=run_id))

    assert len(inner.calls) == 2
    refused = log.rows[-1]
    assert refused.error_code == "daily_cap_reached"
    assert refused.latency_ms == 0
    assert refused.stop_reason is None
    assert (refused.input_tokens, refused.output_tokens) == (0, 0)
    assert refused.run_id == run_id


async def test_refused_attempts_do_not_count_toward_the_cap() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, call_cap=1)
    await guard.generate(make_llm_request())

    for _ in range(3):
        with pytest.raises(DailyCapReached):
            await guard.generate(make_llm_request())

    assert await log.totals_since(datetime(2026, 1, 1, tzinfo=UTC), "gemini") == (
        1,
        TOKENS_PER_CALL,
    )
    assert len(log.rows) == 4


async def test_refuses_at_exactly_the_token_cap() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, call_cap=100, token_cap=2 * TOKENS_PER_CALL)

    await guard.generate(make_llm_request())
    await guard.generate(make_llm_request())
    with pytest.raises(DailyCapReached):
        await guard.generate(make_llm_request())

    assert len(inner.calls) == 2


async def test_one_token_under_the_cap_still_passes() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, call_cap=100, token_cap=TOKENS_PER_CALL + 1)

    await guard.generate(make_llm_request())
    await guard.generate(make_llm_request())

    with pytest.raises(DailyCapReached):
        await guard.generate(make_llm_request())
    assert len(inner.calls) == 2


async def test_a_cap_of_zero_refuses_everything() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()

    with pytest.raises(DailyCapReached):
        await _guard(inner, log, clock, call_cap=0).generate(make_llm_request())

    assert inner.calls == []


async def test_totals_reset_at_utc_midnight() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, call_cap=1)
    await clock.advance(23 * 3600 + 59 * 60)  # 23:59 on the first day
    await guard.generate(make_llm_request())
    with pytest.raises(DailyCapReached):
        await guard.generate(make_llm_request())

    await clock.advance(61)  # 00:00:01 the next day
    await guard.generate(make_llm_request())

    assert len(inner.calls) == 2


async def test_the_day_is_utc_even_when_the_clock_reports_another_zone() -> None:
    class OffsetClock(ManualClock):
        def now(self) -> datetime:
            return super().now().astimezone(timezone(timedelta(hours=10)))

    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), OffsetClock()
    guard = _guard(inner, log, clock, call_cap=1)
    await clock.advance(23 * 3600)  # 23:00 UTC, already the next day at +10:00
    await guard.generate(make_llm_request())

    with pytest.raises(DailyCapReached):
        await guard.generate(make_llm_request())
    await clock.advance(3600)  # 00:00 UTC on the next day
    await guard.generate(make_llm_request())

    assert len(inner.calls) == 2


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (LLMUnavailable(retryable=True), "unavailable"),
        (LLMUnavailable(retryable=False), "unavailable"),
        (LLMRefused(), "refused"),
        (LLMTruncated(), "truncated"),
    ],
)
async def test_failures_are_recorded_and_reraised(error: LLMError, code: str) -> None:
    inner, log, clock = CountingProvider(error), InMemoryLlmCallLog(), ManualClock()
    run_id = uuid.uuid4()

    with pytest.raises(type(error)) as excinfo:
        await _guard(inner, log, clock).generate(make_llm_request(run_id=run_id))

    assert excinfo.value is error
    [row] = log.rows
    assert row.error_code == code
    assert row.stop_reason is None
    assert row.model == "test-model"
    assert (row.input_tokens, row.output_tokens) == (0, 0)
    assert row.run_id == run_id


async def test_a_failed_call_counts_toward_the_call_cap() -> None:
    inner = CountingProvider(LLMUnavailable(retryable=True))
    log, clock = InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, call_cap=1)

    with pytest.raises(LLMUnavailable):
        await guard.generate(make_llm_request())
    with pytest.raises(DailyCapReached):
        await guard.generate(make_llm_request())


async def test_latency_of_a_failed_call_is_what_the_clock_measured() -> None:
    class SlowFailure:
        def __init__(self, clock: ManualClock) -> None:
            self._clock = clock

        async def generate(self, request: StructuredRequest) -> StructuredResult:
            await self._clock.advance(1.5)
            raise LLMUnavailable(retryable=True)

    log, clock = InMemoryLlmCallLog(), ManualClock()
    guard = _guard(SlowFailure(clock), log, clock, call_cap=5)

    with pytest.raises(LLMUnavailable):
        await guard.generate(make_llm_request())

    assert log.rows[0].latency_ms == 1500


async def test_a_log_that_cannot_record_does_not_break_the_call(
    log_capture: LogCapture,
) -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    log.fail_record = OSError("disk full")

    result = await _guard(inner, log, clock).generate(make_llm_request())

    assert result.data == {"ok": 1}
    assert any(r["event"] == "llm.call.record_failed" for r in log_capture.records)


async def test_when_the_totals_cannot_be_read_the_guard_fails_closed() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    log.fail_totals = OSError("db down")

    with pytest.raises(LLMUnavailable) as excinfo:
        await _guard(inner, log, clock).generate(make_llm_request())

    assert excinfo.value.retryable is True
    assert inner.calls == []


async def test_logs_carry_counts_and_never_text(log_capture: LogCapture) -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, call_cap=1)
    await guard.generate(make_llm_request())
    with pytest.raises(DailyCapReached):
        await guard.generate(make_llm_request())

    events = {r["event"]: r for r in log_capture.records if r["event"].startswith("llm.call.")}

    assert set(events) == {"llm.call.ok", "llm.call.daily_cap_reached"}
    ok = events["llm.call.ok"]
    assert (ok["purpose"], ok["model"], ok["input_tokens"], ok["output_tokens"]) == (
        "extract",
        "counted",
        20,
        2,
    )
    assert ok["latency_ms"] == 7
    assert "I need" not in log_capture.text
    assert "Answer with JSON" not in log_capture.text


async def test_wraps_the_fake_provider_end_to_end() -> None:
    log, clock = InMemoryLlmCallLog(), ManualClock()
    guard = SpendGuard(
        FakeLLMProvider({"extract": lambda _r: {"ok": 1}}, {"extract": "unavailable"}),
        log,
        clock,
        call_cap=5,
        token_cap=1_000,
        provider_name="fake",
    )

    with pytest.raises(LLMUnavailable):
        await guard.generate(make_llm_request())

    assert log.rows[0].error_code == "unavailable"
    assert log.rows[0].model == "test-model"


async def test_every_recorded_row_carries_the_provider_name() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    failing = CountingProvider(LLMUnavailable(retryable=True))
    guard = _guard(inner, log, clock, call_cap=2, provider_name="gemini")
    failed = _guard(failing, log, clock, call_cap=100, provider_name="gemini")

    await guard.generate(make_llm_request())
    with pytest.raises(LLMUnavailable):
        await failed.generate(make_llm_request())
    with pytest.raises(DailyCapReached):
        await guard.generate(make_llm_request())

    assert [row.provider for row in log.rows] == ["gemini", "gemini", "gemini"]
    assert [row.error_code for row in log.rows] == [None, "unavailable", "daily_cap_reached"]


async def test_a_metered_guard_asks_for_the_totals_of_its_own_provider() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    other = _guard(inner, log, clock, call_cap=100, provider_name="fake")
    for _ in range(3):
        await other.generate(make_llm_request())

    # Three calls of another provider are not counted against this provider's cap of one.
    await _guard(inner, log, clock, call_cap=1, provider_name="gemini").generate(make_llm_request())

    assert [row.provider for row in log.rows] == ["fake", "fake", "fake", "gemini"]
    assert len(inner.calls) == 4


async def test_an_unmetered_guard_above_the_cap_still_calls_and_records_the_row() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, call_cap=0, token_cap=0, provider_name="fake", metered=False)

    for _ in range(3):
        result = await guard.generate(make_llm_request())

    assert result.data == {"ok": 1}
    assert len(inner.calls) == 3
    assert [(row.provider, row.error_code) for row in log.rows] == [("fake", None)] * 3
    assert (log.rows[0].input_tokens, log.rows[0].output_tokens) == (20, 2)


async def test_an_unmetered_guard_never_reads_the_totals() -> None:
    inner, log, clock = CountingProvider(), InMemoryLlmCallLog(), ManualClock()
    log.fail_totals = OSError("db down")
    guard = _guard(inner, log, clock, call_cap=0, provider_name="fake", metered=False)

    result = await guard.generate(make_llm_request())

    assert result.data == {"ok": 1}
    assert len(log.rows) == 1


async def test_an_unmetered_guard_records_a_failed_call_like_a_metered_one() -> None:
    inner = CountingProvider(LLMRefused())
    log, clock = InMemoryLlmCallLog(), ManualClock()
    guard = _guard(inner, log, clock, provider_name="fake", metered=False)

    with pytest.raises(LLMRefused):
        await guard.generate(make_llm_request())

    [row] = log.rows
    assert (row.provider, row.error_code) == ("fake", "refused")
