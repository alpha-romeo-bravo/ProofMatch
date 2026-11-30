"""Application settings.

This is the only module that reads the process environment. Values come from
the process environment first, then from a ``.env`` file at the repository
root (or the file named by ``PROOFMATCH_ENV_FILE``).
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE_VARIABLE = "PROOFMATCH_ENV_FILE"


def _default_env_file() -> Path:
    """Locate the ``.env`` file.

    ``PROOFMATCH_ENV_FILE`` wins when set. Otherwise the repository root is
    derived from this file's location (``backend/src/proofmatch/config``). The
    file is optional: a missing file is not an error.
    """
    override = os.environ.get(_ENV_FILE_VARIABLE)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[4] / ".env"


def _default_cassette_dir() -> Path:
    """Recorded model answers live with the backend tests, found from this file's location."""
    return Path(__file__).resolve().parents[4] / "backend" / "tests" / "cassettes"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_default_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    env: Literal["dev", "test", "prod"] = Field(
        validation_alias=AliasChoices("PROOFMATCH_ENV", "env"),
    )
    database_url: str
    redis_url: str
    partner_sim_url: str
    session_secret: SecretStr = Field(min_length=32)
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
    #: Names this process as the owner of the run leases it takes.
    instance_id: str = Field(default_factory=lambda: f"api-{uuid4().hex[:12]}", min_length=1)
    #: Seconds an idle event stream waits before sending a keep-alive comment.
    heartbeat_s: float = Field(default=15.0, gt=0)
    #: Longest one request to a partner may take, in seconds.
    partner_timeout_s: float = Field(default=2.5, gt=0)
    #: Longest the whole fan-out to partners may take, retries included, in seconds.
    partner_deadline_s: float = Field(default=4.0, gt=0)
    #: Extra attempts after a transient failure (connection error, timeout, HTTP 5xx).
    partner_retries: int = Field(default=1, ge=0, le=3)
    #: Consecutive failed calls to one partner before its breaker opens.
    breaker_failures: int = Field(default=5, ge=1)
    #: Seconds a partner's breaker stays open before one probe call is allowed.
    breaker_open_s: float = Field(default=30.0, gt=0)
    #: Most requests in flight to one partner at once (each partner has its own limit).
    partner_concurrency: int = Field(default=8, ge=1)
    #: Seconds between sweeps that fail runs a dead process left in progress.
    sweep_interval_s: float = Field(default=15.0, gt=0)
    #: Which model provider answers: canned rules, recorded answers or the live service.
    llm_provider: Literal["fake", "replay", "gemini"] = Field(
        default="fake", validation_alias=AliasChoices("PROOFMATCH_LLM_PROVIDER", "llm_provider")
    )
    #: Model that extracts intents and drafts explanations.
    llm_model: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias=AliasChoices("PROOFMATCH_LLM_MODEL", "llm_model"),
    )
    #: Model that judges drafted explanations.
    judge_model: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias=AliasChoices("PROOFMATCH_JUDGE_MODEL", "judge_model"),
    )
    #: Key for the live provider. Never logged or shown.
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "gemini_api_key")
    )
    #: Most model calls sent per UTC day.
    llm_daily_call_cap: int = Field(default=50, ge=0)
    #: Most model tokens (input plus output) sent per UTC day.
    llm_daily_token_cap: int = Field(default=1_000_000, ge=0)
    #: Where recorded model answers are kept.
    llm_cassette_dir: Path = Field(default_factory=lambda: _default_cassette_dir())
    #: Faults the fake provider injects, as JSON of purpose to fault. Empty means none.
    llm_fake_faults: str = ""

    #: Which embedder turns text into vectors: the local model or a hash-based stand-in.
    embedder: Literal["fastembed", "fake"] = Field(
        default="fastembed", validation_alias=AliasChoices("PROOFMATCH_EMBEDDER", "embedder")
    )
    #: Where the embedding model files are kept. Unset means the library's own default.
    embedder_cache_dir: Path | None = Field(
        default=None, validation_alias=AliasChoices("FASTEMBED_CACHE_PATH", "embedder_cache_dir")
    )

    #: Seconds in the window each rate limit counts over.
    rate_window_s: int = Field(default=60, ge=1)
    #: Most runs one session may start per window (a run is started by a message or by answers).
    #: Unset means the default for the model in use: halved when it is the live service.
    run_rate_per_session: int | None = Field(default=None, ge=1)
    #: Most runs one client address may start per window. Unset means the default.
    run_rate_per_ip: int | None = Field(default=None, ge=1)
    #: Most questions one session may ask per window. Unset means the default.
    question_rate_per_session: int | None = Field(default=None, ge=1)
    #: Most questions one client address may ask per window. Unset means the default.
    question_rate_per_ip: int | None = Field(default=None, ge=1)

    @field_validator(
        "run_rate_per_session",
        "run_rate_per_ip",
        "question_rate_per_session",
        "question_rate_per_ip",
        mode="before",
    )
    @classmethod
    def _empty_is_not_set(cls, value: object) -> object:
        """A variable passed through as an empty string (as Compose does for an unset
        one) means the default."""
        return None if isinstance(value, str) and value.strip() == "" else value

    def rate_limits(self) -> dict[str, int]:
        """The most requests per window for each rate-limit scope.

        A figure that is set is used as it is. One that is not set takes its default, and the
        live model service halves the defaults because each of its calls costs something.
        """
        divisor = 2 if self.llm_provider == "gemini" else 1
        return {
            scope: given if given is not None else max(1, base // divisor)
            for scope, given, base in (
                ("run.session", self.run_rate_per_session, 10),
                ("run.ip", self.run_rate_per_ip, 30),
                ("question.session", self.question_rate_per_session, 20),
                ("question.ip", self.question_rate_per_ip, 60),
            )
        }

    @model_validator(mode="after")
    def _deadline_covers_one_timeout(self) -> "Settings":
        if self.partner_deadline_s < self.partner_timeout_s:
            raise ValueError("partner_deadline_s must be at least partner_timeout_s")
        return self

    @model_validator(mode="after")
    def _live_provider_needs_a_key(self) -> "Settings":
        if self.llm_provider == "gemini" and not (
            self.gemini_api_key and self.gemini_api_key.get_secret_value()
        ):
            raise ValueError("gemini_api_key is required when llm_provider is gemini")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
