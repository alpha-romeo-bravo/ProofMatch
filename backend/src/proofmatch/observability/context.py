"""Per-request logging context and request identifiers."""

import secrets
import time
import uuid

from structlog.contextvars import bind_contextvars, clear_contextvars

__all__ = ["bind_request", "bind_run", "clear_context", "new_request_id"]


def bind_request(request_id: str) -> None:
    """Attach the request id to every log line emitted in this context."""
    bind_contextvars(request_id=request_id)


def bind_run(run_id: uuid.UUID | str) -> None:
    """Attach the run id to every log line emitted in this context."""
    bind_contextvars(run_id=str(run_id))


def clear_context() -> None:
    clear_contextvars()


def new_request_id() -> str:
    """Return a time-ordered UUID (RFC 9562 version 7) as a string.

    Layout: 48-bit Unix time in milliseconds, 4-bit version, 12 random bits,
    2-bit variant, 62 random bits. The standard library only gains a
    generator for this in a later Python release.
    """
    unix_ms = (time.time_ns() // 1_000_000) & ((1 << 48) - 1)
    value = (
        (unix_ms << 80)
        | (0x7 << 76)
        | (secrets.randbits(12) << 64)
        | (0b10 << 62)
        | secrets.randbits(62)
    )
    return str(uuid.UUID(int=value))
