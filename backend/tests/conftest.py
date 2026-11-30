"""Shared test fixtures."""

import io
import json
import logging
import re
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import structlog

from proofmatch.config.settings import Settings
from proofmatch.observability.logging import configure_logging

_SETTINGS_ENV_VARS = (
    "PROOFMATCH_ENV",
    "PROOFMATCH_ENV_FILE",
    "DATABASE_URL",
    "REDIS_URL",
    "PARTNER_SIM_URL",
    "SESSION_SECRET",
    "LOG_LEVEL",
    "LOG_FORMAT",
    "INSTANCE_ID",
    "HEARTBEAT_S",
    "PARTNER_TIMEOUT_S",
    "PARTNER_DEADLINE_S",
    "PARTNER_RETRIES",
    "BREAKER_FAILURES",
    "BREAKER_OPEN_S",
    "PARTNER_CONCURRENCY",
    "SWEEP_INTERVAL_S",
    "PROOFMATCH_LLM_PROVIDER",
    "PROOFMATCH_LLM_MODEL",
    "PROOFMATCH_JUDGE_MODEL",
    "GEMINI_API_KEY",
    "LLM_DAILY_CALL_CAP",
    "LLM_DAILY_TOKEN_CAP",
    "LLM_CASSETTE_DIR",
    "LLM_FAKE_FAULTS",
    "PROOFMATCH_EMBEDDER",
    "FASTEMBED_CACHE_PATH",
    "RATE_WINDOW_S",
    "RUN_RATE_PER_SESSION",
    "RUN_RATE_PER_IP",
    "QUESTION_RATE_PER_SESSION",
    "QUESTION_RATE_PER_IP",
)

VALID_SECRET = "s" * 32


def live_tests_selected(expression: str) -> bool:
    """Whether a ``-m`` expression asks for tests that call the real model service.

    Only an expression that names ``live`` without ``not`` in front of it does, so a run selected
    by any other marker (``-m integration``, say) never reaches the model.
    """
    words = re.findall(r"\w+", expression)
    return any(
        word == "live" and (index == 0 or words[index - 1] != "not")
        for index, word in enumerate(words)
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if live_tests_selected(str(config.getoption("markexpr") or "")):
        return
    skip = pytest.mark.skip(reason="calls the real model service; select it with -m live")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(skip)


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


class LogCapture:
    """Parsed view of what the configured JSON logger wrote."""

    def __init__(self, stream: io.StringIO) -> None:
        self._stream = stream

    @property
    def text(self) -> str:
        return self._stream.getvalue()

    @property
    def records(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.text.splitlines() if line.strip()]


@pytest.fixture
def log_capture(make_settings: Callable[..., Settings]) -> Iterator[LogCapture]:
    """Route application logs to a buffer as JSON, then restore global logging."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    stream = io.StringIO()
    configure_logging(make_settings(log_format="json"), stream=stream)
    try:
        yield LogCapture(stream)
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        structlog.reset_defaults()
        structlog.contextvars.clear_contextvars()
