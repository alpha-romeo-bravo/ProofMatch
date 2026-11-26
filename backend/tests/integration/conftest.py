"""Fixtures for tests that need the Compose Postgres.

``TEST_DATABASE_URL`` selects the database. The default is the ``proofmatch_test``
database of the local Compose stack.
"""

import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from anyio import to_thread
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from proofmatch.adapters.db.engine import create_engine
from proofmatch.config.settings import Settings

DEFAULT_TEST_DATABASE_URL = (
    "postgresql+asyncpg://proofmatch:proofmatch_local@localhost:5432/proofmatch_test"
)
_ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"
_VERSION_TABLE = "alembic_version"


def resolve_test_database_url() -> str:
    return os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)


@pytest.fixture(scope="session")
def alembic_config() -> Config:
    config = Config(str(_ALEMBIC_INI))
    config.attributes["database_url"] = resolve_test_database_url()
    config.attributes["configure_logger"] = False
    return config


@pytest.fixture(scope="session")
def run_alembic(alembic_config: Config) -> Callable[..., Any]:
    """Run an Alembic command in a worker thread.

    The migration environment starts its own event loop, which cannot happen
    inside a running one.
    """

    async def run(action: Callable[..., Any], revision: str) -> None:
        await to_thread.run_sync(action, alembic_config, revision)

    return run


@pytest.fixture(scope="session")
async def migrated_engine(
    anyio_backend: str, run_alembic: Callable[..., Any]
) -> AsyncIterator[AsyncEngine]:
    """The test database, upgraded to the newest revision once per session."""
    await run_alembic(command.upgrade, "head")
    settings = Settings(
        _env_file=None,
        env="test",
        database_url=resolve_test_database_url(),
        redis_url="redis://localhost:6379/0",
        partner_sim_url="http://localhost:8100",
        session_secret="s" * 32,
    )
    engine = create_engine(settings)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def db_session(migrated_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """A session on the migrated database; every table is emptied after the test."""
    factory = async_sessionmaker(migrated_engine, expire_on_commit=False)
    try:
        async with factory() as session:
            yield session
    finally:
        async with migrated_engine.begin() as connection:
            result = await connection.execute(
                text(
                    "SELECT quote_ident(tablename) FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename <> :version_table"
                ),
                {"version_table": _VERSION_TABLE},
            )
            tables = [row[0] for row in result]
            if tables:
                joined = ", ".join(f"public.{table}" for table in tables)
                await connection.execute(text(f"TRUNCATE {joined} RESTART IDENTITY CASCADE"))
