"""Redis client and its readiness probe."""

import asyncio

from redis.asyncio import Redis

from proofmatch.application.readiness import PROBE_TIMEOUT_S
from proofmatch.config.settings import Settings

_SOCKET_TIMEOUT_S = 1.0


def create_redis(settings: Settings) -> Redis:
    return Redis.from_url(
        settings.redis_url,
        socket_timeout=_SOCKET_TIMEOUT_S,
        socket_connect_timeout=_SOCKET_TIMEOUT_S,
    )


class RedisProbe:
    def __init__(self, client: Redis, timeout_s: float = PROBE_TIMEOUT_S) -> None:
        self._client = client
        self._timeout_s = timeout_s

    async def check(self) -> bool:
        try:
            async with asyncio.timeout(self._timeout_s):
                return bool(await self._client.ping())
        except Exception:
            return False
