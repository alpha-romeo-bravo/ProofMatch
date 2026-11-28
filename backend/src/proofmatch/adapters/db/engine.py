"""Database engine and its readiness probe."""

import asyncio

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from proofmatch.application.readiness import PROBE_TIMEOUT_S
from proofmatch.config.settings import Settings

_CONNECT_TIMEOUT_S = 5
_STATEMENT_TIMEOUT_MS = 5000


def create_engine(settings: Settings) -> AsyncEngine:
    return create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        # Parameters can carry request text, and error messages end up in logs.
        hide_parameters=True,
        connect_args={
            "timeout": _CONNECT_TIMEOUT_S,
            "server_settings": {"statement_timeout": str(_STATEMENT_TIMEOUT_MS)},
        },
    )


class PostgresProbe:
    def __init__(self, engine: AsyncEngine, timeout_s: float = PROBE_TIMEOUT_S) -> None:
        self._engine = engine
        self._timeout_s = timeout_s

    async def check(self) -> bool:
        try:
            async with asyncio.timeout(self._timeout_s):
                async with self._engine.connect() as connection:
                    await connection.execute(text("SELECT 1"))
        except Exception:
            return False
        return True
