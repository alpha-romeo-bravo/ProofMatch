"""Rate limits kept in Redis, with the in-process limiter as the fall back.

The Redis limiter is a fixed window per bucket. One script counts the request and makes sure the
bucket has an expiry, in a single step, so a crash between the two can never leave a bucket that
counts for ever. Every call has a short timeout. When Redis fails, ``FallbackRateLimiter`` uses
the in-process limiter, with the same limits, and leaves Redis alone for a short while so that a
dead store costs one timeout, not one per request.
"""

import asyncio
import hashlib
import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import cast

import structlog
from redis.asyncio import Redis

from proofmatch.application.ports import Decision, RateLimiter, RateLimiterUnavailable
from proofmatch.application.rate_limits import RateRule

__all__ = ["FallbackRateLimiter", "RedisRateLimiter"]

_log = structlog.get_logger(__name__)

_COUNT_AND_EXPIRE = """
local count = redis.call('INCR', KEYS[1])
local left = redis.call('PTTL', KEYS[1])
if left < 0 then
  redis.call('EXPIRE', KEYS[1], ARGV[1])
  left = tonumber(ARGV[1]) * 1000
end
return {count, left}
"""

_DEFAULT_TIMEOUT_S = 0.25
_DEFAULT_RETRY_AFTER_S = 10.0


class RedisRateLimiter:
    def __init__(
        self,
        client: Redis,
        rules: Mapping[str, RateRule],
        *,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self._client = client
        self._rules = dict(rules)
        self._timeout_s = timeout_s

    async def hit(self, scope: str, subject: str) -> Decision:
        rule = self._rules[scope]
        digest = hashlib.sha256(subject.encode()).hexdigest()[:32]
        bucket = f"rate:{scope}:{digest}"
        try:
            async with asyncio.timeout(self._timeout_s):
                reply = cast(
                    "Awaitable[Sequence[int]]",
                    self._client.eval(_COUNT_AND_EXPIRE, 1, bucket, rule.window_s),
                )
                count, left_ms = await reply
        except Exception as error:
            raise RateLimiterUnavailable from error
        if count <= rule.limit:
            return Decision(True, 0)
        return Decision(False, max(1, math.ceil(left_ms / 1000)))


class FallbackRateLimiter:
    def __init__(
        self,
        primary: RateLimiter,
        fallback: RateLimiter,
        *,
        now: Callable[[], float] = time.monotonic,
        retry_after_s: float = _DEFAULT_RETRY_AFTER_S,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._now = now
        self._retry_after_s = retry_after_s
        self._down = False
        self._skip_until = 0.0

    async def hit(self, scope: str, subject: str) -> Decision:
        if self._now() < self._skip_until:
            return await self._fallback.hit(scope, subject)
        try:
            decision = await self._primary.hit(scope, subject)
        except RateLimiterUnavailable:
            self._skip_until = self._now() + self._retry_after_s
            if not self._down:
                self._down = True
                _log.warning("rate_limit.store_unavailable")
            return await self._fallback.hit(scope, subject)
        if self._down:
            self._down = False
            _log.info("rate_limit.store_recovered")
        return decision
