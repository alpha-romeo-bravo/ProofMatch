"""The Redis rate limiter against a real Redis, and its fall back when Redis is out of reach.

``TEST_REDIS_URL`` selects the server. The default is database 15 of the local Compose Redis,
which these tests empty before and after each test.
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator

import pytest
from redis.asyncio import Redis

from proofmatch.adapters.rate_limits import FallbackRateLimiter, RedisRateLimiter
from proofmatch.application.rate_limits import InProcessRateLimiter, RateRule

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

DEFAULT_TEST_REDIS_URL = "redis://localhost:6379/15"
SCOPE = "run.session"
WINDOW_S = 30


def rules(window_s: int = WINDOW_S) -> dict[str, RateRule]:
    return {SCOPE: RateRule(limit=2, window_s=window_s)}


def subject() -> str:
    return f"session:{uuid.uuid4()}"


@pytest.fixture
async def redis() -> AsyncIterator[Redis]:
    client = Redis.from_url(
        os.environ.get("TEST_REDIS_URL", DEFAULT_TEST_REDIS_URL),
        socket_timeout=1.0,
        socket_connect_timeout=1.0,
    )
    await client.flushdb()
    try:
        yield client
    finally:
        await client.flushdb()
        await client.aclose()


async def buckets(redis: Redis) -> list[bytes]:
    return [name async for name in redis.scan_iter("rate:*")]


async def test_requests_count_up_to_the_limit_then_are_refused(redis: Redis) -> None:
    limiter = RedisRateLimiter(redis, rules())
    who = subject()

    first = await limiter.hit(SCOPE, who)
    second = await limiter.hit(SCOPE, who)
    third = await limiter.hit(SCOPE, who)

    assert (first.allowed, second.allowed, third.allowed) == (True, True, False)
    assert 1 <= third.retry_after_s <= WINDOW_S


async def test_each_subject_has_its_own_count(redis: Redis) -> None:
    limiter = RedisRateLimiter(redis, rules())
    busy = subject()
    for _ in range(3):
        await limiter.hit(SCOPE, busy)

    assert (await limiter.hit(SCOPE, subject())).allowed is True
    assert len(await buckets(redis)) == 2


async def test_the_bucket_expires_with_the_window(redis: Redis) -> None:
    limiter = RedisRateLimiter(redis, rules())
    await limiter.hit(SCOPE, subject())

    (bucket,) = await buckets(redis)

    assert 0 < await redis.pttl(bucket) <= WINDOW_S * 1000


async def test_the_count_starts_again_when_the_bucket_expires(redis: Redis) -> None:
    limiter = RedisRateLimiter(redis, rules(window_s=1))
    who = subject()
    for _ in range(3):
        await limiter.hit(SCOPE, who)

    await asyncio.sleep(1.2)

    assert (await limiter.hit(SCOPE, who)).allowed is True


async def test_a_bucket_left_without_an_expiry_is_given_one(redis: Redis) -> None:
    limiter = RedisRateLimiter(redis, rules())
    who = subject()
    await limiter.hit(SCOPE, who)
    (bucket,) = await buckets(redis)
    await redis.persist(bucket)
    assert await redis.pttl(bucket) == -1

    await limiter.hit(SCOPE, who)

    assert 0 < await redis.pttl(bucket) <= WINDOW_S * 1000


async def test_a_closed_port_falls_back_to_the_same_limit_in_process() -> None:
    unreachable = Redis.from_url(
        "redis://127.0.0.1:1/0", socket_timeout=1.0, socket_connect_timeout=1.0
    )
    try:
        limiter = FallbackRateLimiter(
            RedisRateLimiter(unreachable, rules(), timeout_s=1.0),
            InProcessRateLimiter(rules()),
        )
        who = subject()

        decisions = [await limiter.hit(SCOPE, who) for _ in range(3)]

        assert [d.allowed for d in decisions] == [True, True, False]
        assert decisions[2].retry_after_s >= 1
    finally:
        await unreachable.aclose()
