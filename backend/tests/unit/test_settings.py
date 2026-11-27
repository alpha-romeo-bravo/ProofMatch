from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from proofmatch.config.settings import Settings, get_settings

SettingsFactory = Callable[..., Settings]


def test_missing_session_secret_fails_fast() -> None:
    with pytest.raises(ValidationError) as excinfo:
        Settings(
            _env_file=None,
            env="test",
            database_url="postgresql+asyncpg://u:p@localhost/db",
            redis_url="redis://localhost:6379/0",
            partner_sim_url="http://localhost:8100",
        )
    assert "session_secret" in str(excinfo.value)


def test_short_session_secret_rejected(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError):
        make_settings(session_secret="x" * 31)


def test_minimum_length_session_secret_accepted(make_settings: SettingsFactory) -> None:
    settings = make_settings(session_secret="x" * 32)
    assert settings.session_secret.get_secret_value() == "x" * 32


def test_session_secret_not_exposed_in_repr(make_settings: SettingsFactory) -> None:
    settings = make_settings(session_secret="topsecret" * 4)
    assert "topsecret" not in repr(settings)
    assert "topsecret" not in str(settings)


def test_defaults(make_settings: SettingsFactory) -> None:
    settings = make_settings()
    assert settings.log_level == "INFO"
    assert settings.log_format == "json"


@pytest.mark.parametrize("env", ["dev", "test", "prod"])
def test_environment_names_accepted(make_settings: SettingsFactory, env: str) -> None:
    assert make_settings(env=env).env == env


def test_unknown_environment_rejected(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError):
        make_settings(env="staging")


def test_unknown_log_format_rejected(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError):
        make_settings(log_format="xml")


def test_reads_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROOFMATCH_ENV", "dev")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@db/x")
    monkeypatch.setenv("REDIS_URL", "redis://cache:6379/1")
    monkeypatch.setenv("PARTNER_SIM_URL", "http://sim:8100")
    monkeypatch.setenv("SESSION_SECRET", "e" * 40)
    monkeypatch.setenv("LOG_FORMAT", "console")
    settings = Settings(_env_file=None)
    assert settings.env == "dev"
    assert settings.database_url == "postgresql+asyncpg://u:p@db/x"
    assert settings.redis_url == "redis://cache:6379/1"
    assert settings.partner_sim_url == "http://sim:8100"
    assert settings.log_format == "console"


def test_reads_env_file_and_ignores_unrelated_keys(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "PROOFMATCH_ENV=dev",
                "DATABASE_URL=postgresql+asyncpg://u:p@db/x",
                "REDIS_URL=redis://cache:6379/1",
                "PARTNER_SIM_URL=http://sim:8100",
                "SESSION_SECRET=" + "f" * 32,
                "ANTHROPIC_API_KEY=",
                "DAILY_LLM_BUDGET_USD=5",
            ]
        ),
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)
    assert settings.env == "dev"
    assert settings.session_secret.get_secret_value() == "f" * 32


def test_process_environment_overrides_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "PROOFMATCH_ENV=dev\n"
        "DATABASE_URL=postgresql+asyncpg://u:p@db/x\n"
        "REDIS_URL=redis://cache:6379/1\n"
        "PARTNER_SIM_URL=http://sim:8100\n"
        "SESSION_SECRET=" + "f" * 32 + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REDIS_URL", "redis://override:6379/2")
    assert Settings(_env_file=env_file).redis_url == "redis://override:6379/2"


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROOFMATCH_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@db/x")
    monkeypatch.setenv("REDIS_URL", "redis://cache:6379/1")
    monkeypatch.setenv("PARTNER_SIM_URL", "http://sim:8100")
    monkeypatch.setenv("SESSION_SECRET", "g" * 32)
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()


def test_sweep_interval_defaults_to_fifteen_seconds(make_settings: SettingsFactory) -> None:
    assert make_settings().sweep_interval_s == 15.0


def test_sweep_interval_must_be_positive(make_settings: SettingsFactory) -> None:
    assert make_settings(sweep_interval_s=0.5).sweep_interval_s == 0.5
    for bad in (0, -1):
        with pytest.raises(ValidationError):
            make_settings(sweep_interval_s=bad)


def test_instance_id_is_generated_and_differs_between_instances(
    make_settings: SettingsFactory,
) -> None:
    first, second = make_settings().instance_id, make_settings().instance_id
    assert first
    assert first != second


def test_instance_id_can_be_set(make_settings: SettingsFactory) -> None:
    assert make_settings(instance_id="api-1").instance_id == "api-1"


def test_heartbeat_defaults_to_fifteen_seconds(make_settings: SettingsFactory) -> None:
    assert make_settings().heartbeat_s == 15.0


def test_heartbeat_must_be_positive(make_settings: SettingsFactory) -> None:
    assert make_settings(heartbeat_s=0.1).heartbeat_s == 0.1
    for value in (0, -1):
        with pytest.raises(ValidationError):
            make_settings(heartbeat_s=value)


def test_partner_protection_defaults(make_settings: SettingsFactory) -> None:
    settings = make_settings()
    assert settings.partner_timeout_s == 2.5
    assert settings.partner_deadline_s == 4.0
    assert settings.partner_retries == 1
    assert settings.breaker_failures == 5
    assert settings.breaker_open_s == 30.0
    assert settings.partner_concurrency == 6


@pytest.mark.parametrize(
    "override",
    [
        {"partner_timeout_s": 0},
        {"partner_timeout_s": -1},
        {"partner_deadline_s": 0},
        {"partner_retries": -1},
        {"partner_retries": 4},
        {"breaker_failures": 0},
        {"breaker_open_s": 0},
        {"partner_concurrency": 0},
        {"partner_timeout_s": 5.0, "partner_deadline_s": 4.0},
    ],
)
def test_partner_protection_values_are_validated(
    make_settings: SettingsFactory, override: dict[str, float]
) -> None:
    with pytest.raises(ValidationError):
        make_settings(**override)
