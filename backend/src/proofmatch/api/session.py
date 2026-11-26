"""Anonymous signed sessions.

The ``pm_session`` cookie is ``<session uuid>.<base64url HMAC-SHA256>`` and
owns the runs a visitor creates. A missing, malformed, tampered or foreign
cookie is never an error: the visitor silently gets a fresh session.

The dependency does not touch the database. Persisting a new session is the
repository's job, on first use.
"""

import base64
import binascii
import hashlib
import hmac
import uuid
from typing import Annotated, NewType

import structlog
from fastapi import Depends, Request, Response

from proofmatch.config.settings import Settings

__all__ = [
    "COOKIE_NAME",
    "CurrentSession",
    "SessionId",
    "current_session",
    "session_hash",
    "sign_session",
    "verify_session_cookie",
]

COOKIE_NAME = "pm_session"
COOKIE_MAX_AGE_SECONDS = 30 * 24 * 60 * 60
# The session secret also keys other signatures; each use has its own prefix.
_SIGNATURE_DOMAIN = b"proofmatch:session:v1\x00"

SessionId = NewType("SessionId", uuid.UUID)

_log = structlog.get_logger(__name__)


def _signature(secret: str, session_id: SessionId) -> str:
    digest = hmac.new(
        secret.encode(), _SIGNATURE_DOMAIN + str(session_id).encode(), hashlib.sha256
    ).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def sign_session(secret: str, session_id: SessionId) -> str:
    """Return the cookie value for ``session_id``."""
    return f"{session_id}.{_signature(secret, session_id)}"


def verify_session_cookie(secret: str, value: str) -> SessionId | None:
    """Return the session id if ``value`` is a cookie signed with ``secret``."""
    head, dot, signature = value.partition(".")
    if not dot or "." in signature:
        return None
    try:
        parsed = uuid.UUID(head)
    except ValueError:
        return None
    # Only the canonical form is ever issued; refuse alternative spellings.
    if str(parsed) != head:
        return None
    session_id = SessionId(parsed)
    expected = _signature(secret, session_id)
    try:
        matches = hmac.compare_digest(expected.encode("ascii"), signature.encode("ascii"))
    except (UnicodeEncodeError, binascii.Error):
        return None
    return session_id if matches else None


def session_hash(session_id: SessionId) -> str:
    """Short, non-reversible label for logs: the raw id is never logged."""
    return hashlib.sha256(str(session_id).encode()).hexdigest()[:12]


def _settings_of(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


async def current_session(request: Request, response: Response) -> SessionId:
    """Return the caller's session, issuing a new one when needed."""
    settings = _settings_of(request)
    secret = settings.session_secret.get_secret_value()

    supplied = request.cookies.get(COOKIE_NAME)
    if supplied is not None:
        verified = verify_session_cookie(secret, supplied)
        if verified is not None:
            return verified
        # Nothing from the cookie is logged: it is attacker-controlled input.
        _log.info("session.cookie_rejected")

    session_id = SessionId(uuid.uuid4())
    response.set_cookie(
        COOKIE_NAME,
        sign_session(secret, session_id),
        max_age=COOKIE_MAX_AGE_SECONDS,
        path="/",
        httponly=True,
        samesite="lax",
        secure=settings.env == "prod",
    )
    _log.info("session.issued", session_hash=session_hash(session_id))
    return session_id


CurrentSession = Annotated[SessionId, Depends(current_session)]
