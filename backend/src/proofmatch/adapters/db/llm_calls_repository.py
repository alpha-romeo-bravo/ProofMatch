"""PostgreSQL log of model calls: counts, codes and timings, never any text."""

from datetime import datetime

from sqlalchemy import func, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from proofmatch.adapters.db.tables import llm_calls
from proofmatch.application.ports import LlmCallRecord

__all__ = ["SqlLlmCallLog"]

#: Attempts refused for a reached cap were never sent to the model.
_REFUSED = "daily_cap_reached"


class SqlLlmCallLog:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def totals_since(self, start: datetime, provider: str) -> tuple[int, int]:
        statement = select(
            func.count(),
            func.coalesce(func.sum(llm_calls.c.input_tokens + llm_calls.c.output_tokens), 0),
        ).where(
            llm_calls.c.created_at >= start,
            or_(llm_calls.c.provider.is_(None), llm_calls.c.provider == provider),
            or_(llm_calls.c.error_code.is_(None), llm_calls.c.error_code != _REFUSED),
        )
        async with self._engine.connect() as connection:
            calls, tokens = (await connection.execute(statement)).one()
        return int(calls), int(tokens)

    async def record(self, call: LlmCallRecord) -> None:
        async with self._engine.begin() as connection:
            await connection.execute(
                insert(llm_calls).values(
                    run_id=call.run_id,
                    purpose=call.purpose,
                    model=call.model,
                    prompt_version=call.prompt_version,
                    input_tokens=call.input_tokens,
                    output_tokens=call.output_tokens,
                    latency_ms=call.latency_ms,
                    stop_reason=call.stop_reason,
                    error_code=call.error_code,
                    provider=call.provider,
                    created_at=call.created_at,
                )
            )
