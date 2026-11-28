"""Schema migrations applied to a real PostgreSQL."""

import uuid
from collections.abc import Callable
from typing import Any

import pytest
from alembic import command
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

pytestmark = [pytest.mark.integration, pytest.mark.anyio]


async def _extension_names(engine: AsyncEngine) -> set[str]:
    async with engine.connect() as connection:
        result = await connection.execute(text("SELECT extname FROM pg_extension"))
        return {row[0] for row in result}


async def test_vector_extension_installed(migrated_engine: AsyncEngine) -> None:
    assert "vector" in await _extension_names(migrated_engine)


async def test_uuidv7_available(db_session: AsyncSession) -> None:
    value = (await db_session.execute(text("SELECT uuidv7()"))).scalar_one()
    assert isinstance(value, uuid.UUID)
    assert value.version == 7


async def test_downgrade_then_upgrade_is_clean(
    migrated_engine: AsyncEngine, run_alembic: Callable[..., Any]
) -> None:
    await run_alembic(command.downgrade, "base")
    assert "vector" not in await _extension_names(migrated_engine)

    await run_alembic(command.upgrade, "head")
    # The extension is new, so the types that open connections remember are out of date.
    await migrated_engine.dispose()
    assert "vector" in await _extension_names(migrated_engine)
