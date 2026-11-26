import io
import json
import logging
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import structlog

import proofmatch
from proofmatch.config.settings import Settings
from proofmatch.observability.context import bind_request, bind_run
from proofmatch.observability.logging import (
    REDACTED,
    build_redactor,
    configure_logging,
    redact_sensitive,
)
from tests.conftest import VALID_SECRET, LogCapture

SettingsFactory = Callable[..., Settings]

# Synthetic values that only have the shape of real credentials.
FAKE_OPENAI_KEY = "sk-" + "a1B2c3D4" * 3
FAKE_GOOGLE_KEY = "AIza" + "x" * 35
FAKE_OAUTH_TOKEN = "AQ." + "Z9y8" * 11


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    yield
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()


def _call(processor: Any, event_dict: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = processor(None, "info", event_dict)
    return result


def test_redaction_processor_masks_secrets() -> None:
    redact = build_redactor([VALID_SECRET])
    event = {
        "event": "something.happened",
        "authorization": "Bearer abc",
        "cookie": "pm_session=1",
        "message": "I need a loan",
        "prompt": "system prompt text",
        "api_key": "not-a-real-key",
        "by_openai_shape": FAKE_OPENAI_KEY,
        "by_google_shape": FAKE_GOOGLE_KEY,
        "by_oauth_shape": FAKE_OAUTH_TOKEN,
        "by_configured_secret": f"prefix {VALID_SECRET} suffix",
    }
    result = _call(redact, event)
    assert result["event"] == "something.happened"
    for key in event:
        if key != "event":
            assert result[key] == REDACTED, key


@pytest.mark.parametrize(
    "key",
    [
        "Authorization",
        "COOKIE",
        "Set-Cookie",
        "set_cookie",
        "X-Api-Key",
        "x_api_key",
        "session_secret",
        "password",
        "Token",
        "access_token",
        "db_password",
    ],
)
def test_sensitive_keys_matched_case_insensitively(key: str) -> None:
    assert _call(redact_sensitive, {"event": "e", key: "value"})[key] == REDACTED


def test_redaction_reaches_nested_structures() -> None:
    redact = build_redactor([VALID_SECRET])
    event = {
        "event": "nested",
        "headers": {"Authorization": "Bearer abc", "accept": "text/html"},
        "items": [
            {"cookie": "a=b"},
            "ok",
            FAKE_OPENAI_KEY,
            ("tuple", {"password": "p"}),
        ],
        "deep": {"a": {"b": {"c": [f"x{VALID_SECRET}"]}}},
    }
    result = _call(redact, event)
    assert result["headers"] == {"Authorization": REDACTED, "accept": "text/html"}
    assert result["items"][0] == {"cookie": REDACTED}
    assert result["items"][1] == "ok"
    assert result["items"][2] == REDACTED
    assert result["items"][3][1] == {"password": REDACTED}
    assert result["deep"]["a"]["b"]["c"] == [REDACTED]


def test_redaction_leaves_harmless_values_alone() -> None:
    event = {
        "event": "run.completed",
        "run_id": "0192f3c0-aaaa-7bbb-8ccc-0123456789ab",
        "count": 3,
        "ratio": 0.5,
        "ok": True,
        "nothing": None,
        "short": "sk-short",
        "tags": ["a", "b"],
    }
    assert _call(build_redactor([VALID_SECRET]), dict(event)) == event


def test_redaction_does_not_mutate_its_input() -> None:
    event = {"event": "e", "cookie": "a=b", "nested": {"token": "t"}}
    _call(redact_sensitive, event)
    assert event == {"event": "e", "cookie": "a=b", "nested": {"token": "t"}}


def test_redaction_survives_self_referencing_data() -> None:
    loop: dict[str, Any] = {"name": "loop"}
    loop["self"] = loop
    result = _call(redact_sensitive, {"event": "e", "loop": loop})
    assert "loop" in result


def test_redaction_checks_text_of_unknown_objects() -> None:
    class Carrier:
        def __str__(self) -> str:
            return f"carrying {FAKE_GOOGLE_KEY}"

    result = _call(redact_sensitive, {"event": "e", "obj": Carrier()})
    assert result["obj"] == REDACTED


def test_redaction_is_last_processor_before_rendering(
    make_settings: SettingsFactory, restore_logging: None
) -> None:
    configure_logging(make_settings(), stream=io.StringIO())
    processors = structlog.get_config()["processors"]
    assert processors[-1] is structlog.stdlib.ProcessorFormatter.wrap_for_formatter
    assert getattr(processors[-2], "__name__", "") == "redact_sensitive"


def test_log_has_required_fields(log_capture: LogCapture) -> None:
    bind_request("req-12345678")
    structlog.get_logger().info("probe.ran.ok", detail="x")
    (record,) = log_capture.records
    for field in ("timestamp", "level", "event", "service", "env", "version", "request_id"):
        assert field in record, field
    assert record["event"] == "probe.ran.ok"
    assert record["level"] == "info"
    assert record["service"] == "api"
    assert record["env"] == "test"
    assert record["version"] == proofmatch.__version__
    assert record["request_id"] == "req-12345678"
    assert record["detail"] == "x"


def test_context_helpers_bind_and_clear(log_capture: LogCapture) -> None:
    bind_request("req-aaaaaaaa")
    bind_run("0192f3c0-aaaa-7bbb-8ccc-0123456789ab")
    structlog.get_logger().info("a.b.c")
    structlog.contextvars.clear_contextvars()
    structlog.get_logger().info("d.e.f")
    first, second = log_capture.records
    assert first["request_id"] == "req-aaaaaaaa"
    assert first["run_id"] == "0192f3c0-aaaa-7bbb-8ccc-0123456789ab"
    assert "request_id" not in second
    assert "run_id" not in second


def test_session_secret_never_reaches_output(log_capture: LogCapture) -> None:
    log = structlog.get_logger()
    log.info("config.loaded", detail=f"secret={VALID_SECRET}")
    try:
        raise ValueError(f"bad value {VALID_SECRET}")
    except ValueError:
        log.exception("boom.happened.here")
    assert VALID_SECRET not in log_capture.text
    assert "boom.happened.here" in log_capture.text


def test_standard_library_logs_are_rendered_and_redacted(log_capture: LogCapture) -> None:
    logging.getLogger("uvicorn.error").error("started with %s", FAKE_OPENAI_KEY)
    logging.getLogger("some.library").warning("plain message")
    first, second = log_capture.records
    assert first["event"] == REDACTED
    assert first["level"] == "error"
    assert first["service"] == "api"
    assert second["event"] == "plain message"
    assert second["level"] == "warning"
    assert FAKE_OPENAI_KEY not in log_capture.text


def test_log_level_filters_records(make_settings: SettingsFactory, restore_logging: None) -> None:
    stream = io.StringIO()
    configure_logging(make_settings(log_level="WARNING"), stream=stream)
    log = structlog.get_logger()
    log.info("dropped.event.here")
    log.warning("kept.event.here")
    events = [json.loads(line)["event"] for line in stream.getvalue().splitlines()]
    assert events == ["kept.event.here"]


def test_unknown_log_level_rejected(make_settings: SettingsFactory, restore_logging: None) -> None:
    with pytest.raises(ValueError, match="log level"):
        configure_logging(make_settings(log_level="LOUD"), stream=io.StringIO())


def test_console_format_is_not_json(make_settings: SettingsFactory, restore_logging: None) -> None:
    stream = io.StringIO()
    configure_logging(make_settings(log_format="console"), stream=stream)
    structlog.get_logger().info("probe.ran.ok", detail="x")
    output = stream.getvalue()
    assert "probe.ran.ok" in output
    assert "detail" in output
    with pytest.raises(json.JSONDecodeError):
        json.loads(output)


def test_console_format_also_redacts(make_settings: SettingsFactory, restore_logging: None) -> None:
    stream = io.StringIO()
    configure_logging(make_settings(log_format="console"), stream=stream)
    structlog.get_logger().info("x.y.z", cookie="pm_session=abc", note=FAKE_GOOGLE_KEY)
    assert "pm_session=abc" not in stream.getvalue()
    assert FAKE_GOOGLE_KEY not in stream.getvalue()


def test_configure_logging_is_idempotent(
    make_settings: SettingsFactory, restore_logging: None
) -> None:
    first, second = io.StringIO(), io.StringIO()
    configure_logging(make_settings(), stream=first)
    configure_logging(make_settings(), stream=second)
    structlog.get_logger().info("only.once.here")
    assert first.getvalue() == ""
    assert len(second.getvalue().splitlines()) == 1


def test_server_loggers_are_routed_through_the_same_handler(
    make_settings: SettingsFactory, restore_logging: None
) -> None:
    uvicorn_logger = logging.getLogger("uvicorn.error")
    uvicorn_logger.addHandler(logging.NullHandler())
    uvicorn_logger.propagate = False
    stream = io.StringIO()
    configure_logging(make_settings(), stream=stream)
    uvicorn_logger.warning("from the server")
    assert json.loads(stream.getvalue())["event"] == "from the server"
