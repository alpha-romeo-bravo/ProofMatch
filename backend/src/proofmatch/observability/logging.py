"""Structured logging with redaction of sensitive data.

Every record, whether written through structlog or the standard library
(uvicorn, SQLAlchemy and so on), passes through the same processors and ends
in the same renderer. The redaction processor runs last, so nothing reaches
the output without being checked.
"""

import logging
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any, TextIO

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

from proofmatch import __version__
from proofmatch.config.settings import Settings

__all__ = ["REDACTED", "build_redactor", "configure_logging", "redact_sensitive"]

REDACTED = "[REDACTED]"

_MAX_DEPTH = 12
_HANDLER_MARKER = "_proofmatch_handler"

# Keys are compared after lower-casing and turning "-" into "_".
_SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "cookie",
        "set_cookie",
        "message",
        "prompt",
        "api_key",
        "x_api_key",
        "session_secret",
        "password",
        "token",
    }
)
_SENSITIVE_KEY_SUFFIXES = ("_token", "_password", "_secret", "_api_key")

_SENSITIVE_VALUE_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"AQ\.[A-Za-z0-9_-]{40,}"),
)

_PASSTHROUGH_TYPES = (int, float, bool, type(None))


def _is_sensitive_key(key: object) -> bool:
    normalised = str(key).lower().replace("-", "_")
    return normalised in _SENSITIVE_KEYS or normalised.endswith(_SENSITIVE_KEY_SUFFIXES)


def build_redactor(secrets: Sequence[str] = ()) -> Processor:
    """Create the processor that masks sensitive keys and values.

    ``secrets`` are literal values (such as the session secret) that must never
    appear in the output, whatever key they are logged under. A masked value is
    replaced as a whole.
    """
    literals = tuple(s for s in secrets if s)

    def contains_secret(text: str) -> bool:
        if any(pattern.search(text) for pattern in _SENSITIVE_VALUE_PATTERNS):
            return True
        return any(literal in text for literal in literals)

    def clean(value: Any, depth: int) -> Any:
        if depth > _MAX_DEPTH:
            return REDACTED
        if isinstance(value, _PASSTHROUGH_TYPES):
            return value
        if isinstance(value, str):
            return REDACTED if contains_secret(value) else value
        if isinstance(value, Mapping):
            return {
                key: REDACTED if _is_sensitive_key(key) else clean(item, depth + 1)
                for key, item in value.items()
            }
        if isinstance(value, list | tuple | set | frozenset):
            cleaned = [clean(item, depth + 1) for item in value]
            return tuple(cleaned) if isinstance(value, tuple) else cleaned
        return REDACTED if contains_secret(str(value)) else value

    def redact_sensitive(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
        result: EventDict = {}
        for key, value in event_dict.items():
            result[key] = REDACTED if _is_sensitive_key(key) else clean(value, 1)
        return result

    return redact_sensitive


#: Redaction by key and value shape only, without any configured secret.
redact_sensitive = build_redactor()


def _static_fields(service: str, settings: Settings) -> Processor:
    fields = {"service": service, "env": settings.env, "version": __version__}

    def add_static_fields(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
        for key, value in fields.items():
            event_dict.setdefault(key, value)
        return event_dict

    return add_static_fields


def _resolve_level(name: str) -> int:
    level = logging.getLevelNamesMapping().get(name.upper())
    if level is None:
        raise ValueError(f"Unknown log level: {name!r}")
    return level


def configure_logging(
    settings: Settings,
    *,
    service: str = "api",
    stream: TextIO | None = None,
) -> None:
    """Configure structlog and the standard library root logger.

    Safe to call more than once: the handler installed by an earlier call is
    replaced. ``stream`` defaults to standard output.
    """
    level = _resolve_level(settings.log_level)
    target = stream if stream is not None else sys.stdout

    redactor = build_redactor([settings.session_secret.get_secret_value()])
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        _static_fields(service, settings),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        redactor,
    ]

    renderer: Processor
    if settings.log_format == "json":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=target.isatty())

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    handler = logging.StreamHandler(target)
    setattr(handler, _HANDLER_MARKER, True)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
            foreign_pre_chain=shared,
        )
    )

    root = logging.getLogger()
    for existing in root.handlers[:]:
        if getattr(existing, _HANDLER_MARKER, False):
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)

    # The server installs its own handlers; send its records through ours.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        server_logger = logging.getLogger(name)
        server_logger.handlers.clear()
        server_logger.propagate = True
