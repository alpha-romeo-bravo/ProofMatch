"""Shared test fixtures."""

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from proofmatch.config.settings import Settings

_SETTINGS_ENV_VARS = (
    "PROOFMATCH_ENV",
    "PROOFMATCH_ENV_FILE",
    "DATABASE_URL",
    "REDIS_URL",
    "PARTNER_SIM_URL",
    "SESSION_SECRET",
    "LOG_LEVEL",
    "LOG_FORMAT",
)

VALID_SECRET = "s" * 32


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the developer's real environment out of every test."""
    for name in _SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture
def make_settings() -> Callable[..., Settings]:
    """Build Settings from explicit values only, never from a `.env` file."""

    def build(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "env": "test",
            "database_url": "postgresql+asyncpg://user:pw@localhost:5432/test",
            "redis_url": "redis://localhost:6379/0",
            "partner_sim_url": "http://localhost:8100",
            "session_secret": VALID_SECRET,
        }
        values.update(overrides)
        return Settings(_env_file=None, **values)

    return build
