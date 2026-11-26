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

from pydantic import AliasChoices, Field, SecretStr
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
    #: Multiplies the demo partner latencies: 1.0 in development, 0 for instant runs.
    fake_latency_scale: float = Field(default=1.0, ge=0)
    #: Names this process as the owner of the run leases it takes.
    instance_id: str = Field(default_factory=lambda: f"api-{uuid4().hex[:12]}", min_length=1)
    #: Seconds an idle event stream waits before sending a keep-alive comment.
    heartbeat_s: float = Field(default=15.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
