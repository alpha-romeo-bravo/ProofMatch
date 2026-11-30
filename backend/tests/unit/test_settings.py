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
    assert settings.partner_concurrency == 8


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


def test_model_provider_defaults(make_settings: SettingsFactory) -> None:
    settings = make_settings()
    assert settings.llm_provider == "fake"
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.judge_model == "gemini-3.5-flash-lite"
    assert settings.gemini_api_key is None
    assert settings.llm_daily_call_cap == 50
    assert settings.llm_daily_token_cap == 1_000_000
    assert settings.llm_fake_faults == ""
    assert settings.llm_cassette_dir.is_absolute()
    assert settings.llm_cassette_dir.parts[-3:] == ("backend", "tests", "cassettes")


def test_model_settings_read_their_environment_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROOFMATCH_ENV", "dev")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@db/x")
    monkeypatch.setenv("REDIS_URL", "redis://cache:6379/1")
    monkeypatch.setenv("PARTNER_SIM_URL", "http://sim:8100")
    monkeypatch.setenv("SESSION_SECRET", "e" * 40)
    monkeypatch.setenv("PROOFMATCH_LLM_PROVIDER", "replay")
    monkeypatch.setenv("PROOFMATCH_LLM_MODEL", "model-a")
    monkeypatch.setenv("PROOFMATCH_JUDGE_MODEL", "model-b")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("LLM_DAILY_CALL_CAP", "7")
    monkeypatch.setenv("LLM_DAILY_TOKEN_CAP", "900")
    monkeypatch.setenv("LLM_CASSETTE_DIR", "/tmp/cassettes")  # noqa: S108
    monkeypatch.setenv("LLM_FAKE_FAULTS", '{"judge": "refused"}')

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "replay"
    assert settings.llm_model == "model-a"
    assert settings.judge_model == "model-b"
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "test-key-not-real"
    assert settings.llm_daily_call_cap == 7
    assert settings.llm_daily_token_cap == 900
    assert settings.llm_cassette_dir == Path("/tmp/cassettes")  # noqa: S108
    assert settings.llm_fake_faults == '{"judge": "refused"}'


def test_embedder_defaults_to_the_local_model(make_settings: SettingsFactory) -> None:
    settings = make_settings()
    assert settings.embedder == "fastembed"
    assert settings.embedder_cache_dir is None


def test_embedder_settings_read_their_environment_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROOFMATCH_ENV", "dev")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@db/x")
    monkeypatch.setenv("REDIS_URL", "redis://cache:6379/1")
    monkeypatch.setenv("PARTNER_SIM_URL", "http://sim:8100")
    monkeypatch.setenv("SESSION_SECRET", "e" * 40)
    monkeypatch.setenv("PROOFMATCH_EMBEDDER", "fake")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/opt/models")

    settings = Settings(_env_file=None)

    assert settings.embedder == "fake"
    assert settings.embedder_cache_dir == Path("/opt/models")


def test_an_unknown_embedder_is_rejected(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError):
        make_settings(embedder="other")


def test_an_unknown_provider_is_rejected(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError):
        make_settings(llm_provider="anthropic")


@pytest.mark.parametrize("name", ["llm_daily_call_cap", "llm_daily_token_cap"])
def test_caps_may_be_zero_but_not_negative(make_settings: SettingsFactory, name: str) -> None:
    assert getattr(make_settings(**{name: 0}), name) == 0
    with pytest.raises(ValidationError):
        make_settings(**{name: -1})


@pytest.mark.parametrize("key", [None, ""])
def test_the_live_provider_needs_a_key(make_settings: SettingsFactory, key: str | None) -> None:
    with pytest.raises(ValidationError) as excinfo:
        make_settings(llm_provider="gemini", gemini_api_key=key)
    assert "gemini_api_key" in str(excinfo.value)


def test_the_live_provider_accepts_a_key(make_settings: SettingsFactory) -> None:
    settings = make_settings(llm_provider="gemini", gemini_api_key="test-key-not-real")
    assert settings.llm_provider == "gemini"


def test_the_model_key_is_never_shown(make_settings: SettingsFactory) -> None:
    settings = make_settings(gemini_api_key="test-key-not-real")

    assert "test-key-not-real" not in repr(settings)
    assert "test-key-not-real" not in str(settings)
    assert "test-key-not-real" not in settings.model_dump_json()


def test_rate_limits_default_to_the_normal_figures(make_settings: SettingsFactory) -> None:
    settings = make_settings()

    assert settings.rate_window_s == 60
    assert settings.rate_limits() == {
        "run.session": 10,
        "run.ip": 30,
        "question.session": 20,
        "question.ip": 60,
    }


def test_rate_limits_are_halved_when_the_model_is_live(make_settings: SettingsFactory) -> None:
    settings = make_settings(llm_provider="gemini", gemini_api_key="k" * 8)

    assert settings.rate_limits() == {
        "run.session": 5,
        "run.ip": 15,
        "question.session": 10,
        "question.ip": 30,
    }


def test_a_rate_limit_that_is_set_wins_in_every_mode(make_settings: SettingsFactory) -> None:
    live = make_settings(llm_provider="gemini", gemini_api_key="k" * 8, run_rate_per_session=7)
    fake = make_settings(question_rate_per_ip=100)

    assert live.rate_limits()["run.session"] == 7
    assert live.rate_limits()["run.ip"] == 15
    assert fake.rate_limits()["question.ip"] == 100


def test_a_rate_limit_below_one_is_refused(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValidationError):
        make_settings(run_rate_per_ip=0)
    with pytest.raises(ValidationError):
        make_settings(rate_window_s=0)


def test_rate_limits_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROOFMATCH_ENV", "dev")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@db/x")
    monkeypatch.setenv("REDIS_URL", "redis://cache:6379/1")
    monkeypatch.setenv("PARTNER_SIM_URL", "http://sim:8100")
    monkeypatch.setenv("SESSION_SECRET", "e" * 40)
    monkeypatch.setenv("RUN_RATE_PER_SESSION", "3")
    monkeypatch.setenv("RATE_WINDOW_S", "30")

    settings = Settings(_env_file=None)

    assert settings.rate_limits()["run.session"] == 3
    assert settings.rate_window_s == 30


def test_an_empty_rate_limit_variable_means_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROOFMATCH_ENV", "dev")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@db/x")
    monkeypatch.setenv("REDIS_URL", "redis://cache:6379/1")
    monkeypatch.setenv("PARTNER_SIM_URL", "http://sim:8100")
    monkeypatch.setenv("SESSION_SECRET", "e" * 40)
    for name in (
        "RUN_RATE_PER_SESSION",
        "RUN_RATE_PER_IP",
        "QUESTION_RATE_PER_SESSION",
        "QUESTION_RATE_PER_IP",
    ):
        monkeypatch.setenv(name, "")

    settings = Settings(_env_file=None)

    assert settings.rate_limits()["run.session"] == 10
    assert settings.rate_limits()["question.ip"] == 60
