"""The shared-store rate limiter and its fall back to the in-process one."""

import asyncio
import hashlib
from typing import Any, cast

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from proofmatch.adapters.rate_limits import FallbackRateLimiter, RedisRateLimiter
from proofmatch.application.ports import Decision, RateLimiter, RateLimiterUnavailable
from proofmatch.application.rate_limits import InProcessRateLimiter, RateRule
from tests.conftest import LogCapture

pytestmark = pytest.mark.anyio

RUN = "run.ip"
RULES = {RUN: RateRule(limit=2, window_s=60)}
SUBJECT = "ip:203.0.113.7"


class FakeNow:
    def __init__(self) -> None:
        self.value = 500.0

    def __call__(self) -> float:
        return self.value


class FakeRedis:
    """Runs the counting script the way the server would: one atomic step per call."""

    def __init__(self, now: FakeNow) -> None:
        self._now = now
        self.counts: dict[str, tuple[int, float]] = {}
        self.calls: list[tuple[Any, ...]] = []
        self.error: Exception | None = None
        self.hang = False

    async def eval(self, script: str, numkeys: int, *args: Any) -> list[int]:
        self.calls.append((script, numkeys, *args))
        if self.error is not None:
            raise self.error
        if self.hang:
            await asyncio.sleep(10)
        bucket, window_s = str(args[0]), int(args[1])
        count, expires = self.counts.get(bucket, (0, 0.0))
        if expires <= self._now():
            count, expires = 0, self._now() + window_s
        self.counts[bucket] = (count + 1, expires)
        return [count + 1, int((expires - self._now()) * 1000)]


def redis_limiter(fake: FakeRedis, timeout_s: float = 0.5) -> RedisRateLimiter:
    return RedisRateLimiter(cast(Redis, fake), RULES, timeout_s=timeout_s)


async def test_the_count_lives_in_the_store_until_the_limit() -> None:
    now = FakeNow()
    rate = redis_limiter(FakeRedis(now))

    first, second, third = [await rate.hit(RUN, SUBJECT) for _ in range(3)]

    assert (first, second) == (Decision(True, 0), Decision(True, 0))
    assert third == Decision(False, 60)


async def test_the_wait_is_what_the_store_says_is_left() -> None:
    now = FakeNow()
    rate = redis_limiter(FakeRedis(now))
    for _ in range(2):
        await rate.hit(RUN, SUBJECT)
    now.value += 12.4

    assert await rate.hit(RUN, SUBJECT) == Decision(False, 48)


async def test_the_bucket_name_never_holds_the_subject() -> None:
    fake = FakeRedis(FakeNow())
    await redis_limiter(fake).hit(RUN, SUBJECT)

    (call,) = fake.calls
    bucket = str(call[2])
    assert "203.0.113.7" not in bucket
    assert bucket.startswith("rate:run.ip:")
    assert bucket.endswith(hashlib.sha256(SUBJECT.encode()).hexdigest()[:32])


async def test_a_store_error_is_unavailable() -> None:
    fake = FakeRedis(FakeNow())
    fake.error = RedisConnectionError("down")

    with pytest.raises(RateLimiterUnavailable):
        await redis_limiter(fake).hit(RUN, SUBJECT)


async def test_a_store_that_does_not_answer_in_time_is_unavailable() -> None:
    fake = FakeRedis(FakeNow())
    fake.hang = True

    with pytest.raises(RateLimiterUnavailable):
        await redis_limiter(fake, timeout_s=0.01).hit(RUN, SUBJECT)


async def test_the_script_sets_the_expiry_whenever_the_bucket_has_none() -> None:
    fake = FakeRedis(FakeNow())
    await redis_limiter(fake).hit(RUN, SUBJECT)

    script = str(fake.calls[0][0])
    assert "INCR" in script
    assert "PTTL" in script
    assert "EXPIRE" in script


def fallback(
    fake: FakeRedis, now: FakeNow, *, cooldown_s: float = 10.0
) -> tuple[FallbackRateLimiter, InProcessRateLimiter]:
    local = InProcessRateLimiter(RULES, now=now)
    return (
        FallbackRateLimiter(redis_limiter(fake), local, now=now, retry_after_s=cooldown_s),
        local,
    )


async def test_the_store_decides_while_it_answers() -> None:
    now = FakeNow()
    fake = FakeRedis(now)
    rate, local = fallback(fake, now)

    for _ in range(3):
        await rate.hit(RUN, SUBJECT)

    assert len(fake.calls) == 3
    assert local.tracked == 0


async def test_an_error_falls_back_to_the_same_limit_in_process() -> None:
    now = FakeNow()
    fake = FakeRedis(now)
    fake.error = RedisConnectionError("down")
    rate, _ = fallback(fake, now)

    decisions = [await rate.hit(RUN, SUBJECT) for _ in range(3)]

    assert [d.allowed for d in decisions] == [True, True, False]
    assert decisions[2].retry_after_s == 60


async def test_the_store_is_left_alone_for_a_while_after_an_error() -> None:
    now = FakeNow()
    fake = FakeRedis(now)
    fake.error = RedisConnectionError("down")
    rate, _ = fallback(fake, now, cooldown_s=10)

    await rate.hit(RUN, "a")
    now.value += 5
    await rate.hit(RUN, "b")

    assert len(fake.calls) == 1


async def test_the_store_is_tried_again_after_the_wait_and_used_once_it_answers() -> None:
    now = FakeNow()
    fake = FakeRedis(now)
    fake.error = RedisConnectionError("down")
    rate, _ = fallback(fake, now, cooldown_s=10)
    await rate.hit(RUN, "a")
    fake.error = None
    now.value += 11

    await rate.hit(RUN, "a")

    assert len(fake.calls) == 2
    assert len(fake.counts) == 1


async def test_one_warning_per_outage_and_none_of_the_subject(log_capture: LogCapture) -> None:
    now = FakeNow()
    fake = FakeRedis(now)
    fake.error = RedisConnectionError("down at 203.0.113.7")
    rate, _ = fallback(fake, now, cooldown_s=10)

    await rate.hit(RUN, SUBJECT)
    now.value += 11
    await rate.hit(RUN, SUBJECT)
    now.value += 11
    await rate.hit(RUN, SUBJECT)

    warnings = [r for r in log_capture.records if r["level"] == "warning"]
    assert [r["event"] for r in warnings] == ["rate_limit.store_unavailable"]
    assert "203.0.113.7" not in log_capture.text


async def test_a_new_outage_after_a_recovery_is_warned_about_again(
    log_capture: LogCapture,
) -> None:
    now = FakeNow()
    fake = FakeRedis(now)
    rate, _ = fallback(fake, now, cooldown_s=10)

    fake.error = RedisConnectionError("down")
    await rate.hit(RUN, "a")
    fake.error = None
    now.value += 11
    await rate.hit(RUN, "a")
    fake.error = RedisConnectionError("down")
    now.value += 1
    await rate.hit(RUN, "a")

    events = [r["event"] for r in log_capture.records]
    assert events == [
        "rate_limit.store_unavailable",
        "rate_limit.store_recovered",
        "rate_limit.store_unavailable",
    ]


def test_both_limiters_are_rate_limiters() -> None:
    now = FakeNow()
    candidates: list[RateLimiter] = [
        redis_limiter(FakeRedis(now)),
        InProcessRateLimiter(RULES, now=now),
    ]
    assert len(candidates) == 2
