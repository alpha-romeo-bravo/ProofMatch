"""Alembic environment: asynchronous, with the URL taken from the settings.

The database URL is resolved in this order:

1. ``config.attributes["database_url"]``, set by code that drives Alembic
   programmatically (the integration tests do this).
2. The command-line option ``-x url=<sqlalchemy url>``, for example
   ``alembic -x url=postgresql+asyncpg://user:pw@host/db upgrade head``.
3. ``Settings.database_url`` (``DATABASE_URL`` in the environment or ``.env``).

Set ``config.attributes["configure_logger"] = False`` to leave the process's
logging configuration untouched.
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from proofmatch.config.settings import get_settings

_CONNECT_TIMEOUT_S = 10

config = context.config

if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Tables are written as explicit migrations, so there is no model metadata.
target_metadata = None


def database_url() -> str:
    override = config.attributes.get("database_url") or context.get_x_argument(
        as_dictionary=True
    ).get("url")
    if override:
        return str(override)
    return get_settings().database_url


def run_migrations_offline() -> None:
    """Emit SQL for the target revision without connecting."""
    context.configure(
        url=database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    engine = create_async_engine(
        database_url(),
        poolclass=pool.NullPool,
        connect_args={"timeout": _CONNECT_TIMEOUT_S},
    )
    try:
        async with engine.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_async_migrations())
