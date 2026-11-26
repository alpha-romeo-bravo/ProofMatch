import base64
import hashlib
import hmac
import uuid
from collections.abc import Callable
from http.cookies import SimpleCookie

import httpx
import pytest
from fastapi import FastAPI

from proofmatch.api.app import create_app
from proofmatch.api.session import (
    COOKIE_NAME,
    CurrentSession,
    SessionId,
    session_hash,
    sign_session,
    verify_session_cookie,
)
from proofmatch.config.settings import Settings
from tests.conftest import VALID_SECRET, LogCapture

pytestmark = pytest.mark.anyio

SettingsFactory = Callable[..., Settings]
OTHER_SECRET = "o" * 32
THIRTY_DAYS = 30 * 24 * 60 * 60


def _app(settings: Settings) -> FastAPI:
    app = create_app(settings, [])

    @app.get("/whoami")
    async def whoami(session_id: CurrentSession) -> dict[str, str]:
        return {"session_id": str(session_id)}

    return app


async def _get(app: FastAPI, cookie: str | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    headers: dict[bytes, bytes] | None = None
    if cookie is not None:
        # Raw bytes, so that non-ASCII cookie values can be sent.
        headers = {b"Cookie": f"{COOKIE_NAME}={cookie}".encode()}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get("/whoami", headers=headers)


def _set_cookie(response: httpx.Response) -> SimpleCookie:
    jar: SimpleCookie = SimpleCookie()
    jar.load(response.headers["set-cookie"])
    return jar


def _issued_value(response: httpx.Response) -> str:
    return _set_cookie(response)[COOKIE_NAME].value


async def test_new_cookie_issued_when_missing(make_settings: SettingsFactory) -> None:
    response = await _get(_app(make_settings()))
    assert response.status_code == 200
    value = _issued_value(response)
    session_id = uuid.UUID(response.json()["session_id"])
    assert verify_session_cookie(VALID_SECRET, value) == session_id


async def test_valid_cookie_is_accepted_and_not_reissued(make_settings: SettingsFactory) -> None:
    session_id = uuid.uuid4()
    cookie = sign_session(VALID_SECRET, SessionId(session_id))
    response = await _get(_app(make_settings()), cookie)
    assert response.status_code == 200
    assert response.json()["session_id"] == str(session_id)
    assert "set-cookie" not in response.headers


def test_cookie_format_is_uuid_dot_base64url_hmac() -> None:
    session_id = SessionId(uuid.uuid4())
    value = sign_session(VALID_SECRET, session_id)
    left, dot, right = value.partition(".")
    assert (left, dot) == (str(session_id), ".")
    assert right
    assert "=" not in right
    assert set(right) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


async def test_tampered_cookie_replaced_silently(make_settings: SettingsFactory) -> None:
    original = uuid.uuid4()
    value = sign_session(VALID_SECRET, SessionId(original))
    head, _, signature = value.partition(".")
    flipped = ("A" if signature[0] != "A" else "B") + signature[1:]
    response = await _get(_app(make_settings()), f"{head}.{flipped}")
    assert response.status_code == 200
    assert response.json()["session_id"] != str(original)
    assert COOKIE_NAME in _set_cookie(response)


async def test_swapped_session_id_is_rejected(make_settings: SettingsFactory) -> None:
    victim = uuid.uuid4()
    attacker_value = sign_session(VALID_SECRET, SessionId(uuid.uuid4()))
    forged = f"{victim}.{attacker_value.partition('.')[2]}"
    response = await _get(_app(make_settings()), forged)
    assert response.status_code == 200
    assert response.json()["session_id"] != str(victim)


async def test_cookie_signed_with_other_secret_rejected(make_settings: SettingsFactory) -> None:
    session_id = uuid.uuid4()
    foreign = sign_session(OTHER_SECRET, SessionId(session_id))
    assert verify_session_cookie(VALID_SECRET, foreign) is None
    response = await _get(_app(make_settings()), foreign)
    assert response.status_code == 200
    assert response.json()["session_id"] != str(session_id)


@pytest.mark.parametrize(
    "garbage",
    [
        "",
        "x",
        ".",
        "a.b.c",
        "not-a-uuid.sig",
        f"{uuid.uuid4()}.",
        f"{uuid.uuid4()}.éé",
        f"{uuid.uuid4().hex}.AAAA",
        f"{str(uuid.uuid4()).upper()}.AAAA",
        "\u0000.\u0000",
    ],
)
async def test_garbage_cookie_never_causes_an_error(
    make_settings: SettingsFactory, garbage: str
) -> None:
    assert verify_session_cookie(VALID_SECRET, garbage) is None
    response = await _get(_app(make_settings()), garbage)
    assert response.status_code == 200
    assert COOKIE_NAME in _set_cookie(response)


def test_uppercase_uuid_with_valid_signature_is_not_accepted() -> None:
    # Only the canonical lower-case form is ever issued.
    session_id = SessionId(uuid.uuid4())
    value = sign_session(VALID_SECRET, session_id)
    _, _, signature = value.partition(".")
    assert verify_session_cookie(VALID_SECRET, f"{str(session_id).upper()}.{signature}") is None


async def test_cookie_flags_outside_prod(make_settings: SettingsFactory) -> None:
    response = await _get(_app(make_settings(env="dev")))
    morsel = _set_cookie(response)[COOKIE_NAME]
    assert morsel["httponly"] is True
    assert morsel["samesite"].lower() == "lax"
    assert morsel["path"] == "/"
    assert int(morsel["max-age"]) == THIRTY_DAYS
    assert not morsel["secure"]


async def test_cookie_secure_only_in_prod(make_settings: SettingsFactory) -> None:
    response = await _get(_app(make_settings(env="prod")))
    morsel = _set_cookie(response)[COOKIE_NAME]
    assert morsel["secure"] is True
    assert morsel["httponly"] is True
    assert morsel["samesite"].lower() == "lax"


async def test_session_id_never_logged_raw(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    response = await _get(_app(make_settings()))
    session_id = response.json()["session_id"]
    value = _issued_value(response)
    # Present a tampered cookie as well, to exercise the rejection log.
    await _get(_app(make_settings()), value[:-1] + ("A" if value[-1] != "A" else "B"))

    assert session_id not in log_capture.text
    assert value not in log_capture.text
    expected = hashlib.sha256(session_id.encode()).hexdigest()[:12]
    assert session_hash(SessionId(uuid.UUID(session_id))) == expected
    assert any(r.get("session_hash") == expected for r in log_capture.records)


async def test_rejected_cookie_content_is_never_logged(
    make_settings: SettingsFactory, log_capture: LogCapture
) -> None:
    marker = "tamper-marker-value"
    await _get(_app(make_settings()), f"{uuid.uuid4()}.{marker}")
    assert marker not in log_capture.text
    assert any(r.get("event") == "session.cookie_rejected" for r in log_capture.records)


def test_session_hash_is_twelve_hex_characters() -> None:
    value = session_hash(SessionId(uuid.uuid4()))
    assert len(value) == 12
    int(value, 16)


def test_signature_depends_on_the_secret() -> None:
    session_id = SessionId(uuid.uuid4())
    assert sign_session(VALID_SECRET, session_id) != sign_session(OTHER_SECRET, session_id)
    assert sign_session(VALID_SECRET, session_id) == sign_session(VALID_SECRET, session_id)


def test_signature_is_domain_separated() -> None:
    session_id = SessionId(uuid.uuid4())
    digest = hmac.new(
        VALID_SECRET.encode(),
        b"proofmatch:session:v1\x00" + str(session_id).encode(),
        hashlib.sha256,
    ).digest()
    expected = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    assert sign_session(VALID_SECRET, session_id) == f"{session_id}.{expected}"


def test_cookie_without_domain_prefix_is_rejected() -> None:
    session_id = SessionId(uuid.uuid4())
    bare = hmac.new(VALID_SECRET.encode(), str(session_id).encode(), hashlib.sha256).digest()
    legacy = base64.urlsafe_b64encode(bare).rstrip(b"=").decode("ascii")
    assert verify_session_cookie(VALID_SECRET, f"{session_id}.{legacy}") is None
