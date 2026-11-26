"""Pure rules of run creation: message, idempotency key and request hash."""

import hashlib
import hmac
import json

import pytest

from proofmatch.application.runs import (
    IdempotencyKeyInvalid,
    IdempotencyKeyMissing,
    InvalidMessage,
    compute_request_hash,
    validate_idempotency_key,
    validate_message,
)
from tests.conftest import VALID_SECRET

EMOJI = "\N{GRINNING FACE}"


def test_message_of_2000_code_points_is_accepted() -> None:
    message = EMOJI * 2000
    assert len(message.encode("utf-16-le")) // 2 == 4000  # JavaScript would count 4000
    assert validate_message(message) == message


def test_message_of_2001_code_points_is_rejected() -> None:
    with pytest.raises(InvalidMessage):
        validate_message(EMOJI * 2001)


@pytest.mark.parametrize("message", ["", " ", "   ", "\n\t \u00a0\u3000"])
def test_empty_or_whitespace_only_message_is_rejected(message: str) -> None:
    with pytest.raises(InvalidMessage):
        validate_message(message)


def test_message_with_lone_surrogate_is_rejected() -> None:
    with pytest.raises(InvalidMessage):
        validate_message("hello \ud83d")


def test_message_keeps_its_surrounding_whitespace() -> None:
    assert validate_message("  I need a loan  ") == "  I need a loan  "


@pytest.mark.parametrize("key", ["abcdefgh", "a" * 128, "key-0123_456.789~!@#"])
def test_valid_idempotency_keys(key: str) -> None:
    assert validate_idempotency_key(key) == key


def test_missing_idempotency_key() -> None:
    with pytest.raises(IdempotencyKeyMissing):
        validate_idempotency_key(None)
    with pytest.raises(IdempotencyKeyMissing):
        validate_idempotency_key("")


@pytest.mark.parametrize(
    "key",
    ["short", "a" * 7, "a" * 129, "has space1", "tab\tchars1", "newline\n123", "café-key-1"],
)
def test_malformed_idempotency_keys(key: str) -> None:
    with pytest.raises(IdempotencyKeyInvalid):
        validate_idempotency_key(key)


def test_request_hash_is_domain_separated_hmac_of_canonical_json() -> None:
    message = "I need é loan"
    canonical = json.dumps(
        {"message": message}, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    expected = hmac.new(
        VALID_SECRET.encode(), b"proofmatch:request-hash:v1\x00" + canonical, hashlib.sha256
    ).hexdigest()
    assert compute_request_hash(VALID_SECRET, message) == expected


def test_request_hash_depends_on_message_and_secret() -> None:
    base = compute_request_hash(VALID_SECRET, "one")
    assert base == compute_request_hash(VALID_SECRET, "one")
    assert base != compute_request_hash(VALID_SECRET, "two")
    assert base != compute_request_hash("o" * 32, "one")
