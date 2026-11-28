"""Replay and recording providers: stable keys, loud misses, round trips."""

import json
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from proofmatch.adapters.llm.cassettes import CassetteConflict, CassetteMiss, request_key
from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.adapters.llm.replay import RecordingLLMProvider, ReplayLLMProvider
from proofmatch.application.ports import (
    LLMRefused,
    LLMUnavailable,
    StructuredRequest,
    UntrustedBlock,
)
from tests.fakes import make_llm_request

pytestmark = pytest.mark.anyio


def _answer(request: StructuredRequest) -> Mapping[str, Any]:
    return {"amount": request.untrusted[0].text[-12:]}


def _files(directory: Path) -> list[Path]:
    return list(directory.iterdir())


def _recorder(tmp_path: Path) -> RecordingLLMProvider:
    return RecordingLLMProvider(FakeLLMProvider({"extract": _answer}), tmp_path)


def test_the_key_is_a_sha256_of_the_canonical_request() -> None:
    key = request_key(make_llm_request())

    assert len(key) == 64
    assert all(character in "0123456789abcdef" for character in key)
    assert key == request_key(make_llm_request())


def test_the_run_and_the_limits_are_not_part_of_the_key() -> None:
    base = request_key(make_llm_request())

    assert request_key(make_llm_request(run_id=uuid.uuid4())) == base
    assert request_key(make_llm_request(timeout_s=1.0, max_output_tokens=9)) == base


@pytest.mark.parametrize(
    "change",
    [
        {"purpose": "explain"},
        {"prompt_id": "extract.v2"},
        {"model": "other-model"},
        {"system": "Answer with JSON only!"},
        {"instructions": "Read the message between the markers"},
        {"untrusted": (UntrustedBlock(label="message", text="I need $12,000 for a car"),)},
        {"untrusted": (UntrustedBlock(label="note", text="I need $12,000 for a car."),)},
        {"schema": {"type": "object"}},
    ],
)
def test_changing_any_keyed_field_changes_the_key(change: dict[str, Any]) -> None:
    assert request_key(make_llm_request(**change)) != request_key(make_llm_request())


async def test_recording_then_replaying_round_trips(tmp_path: Path) -> None:
    request = make_llm_request()
    recorded = await _recorder(tmp_path).generate(request)

    replayed = await ReplayLLMProvider(tmp_path).generate(request)

    assert replayed.data == recorded.data
    assert replayed.model == recorded.model
    assert replayed.input_tokens == recorded.input_tokens
    assert replayed.output_tokens == recorded.output_tokens
    assert replayed.latency_ms == 0
    assert replayed.stop_reason == "complete"


async def test_a_replay_hit_ignores_the_run(tmp_path: Path) -> None:
    await _recorder(tmp_path).generate(make_llm_request())

    result = await ReplayLLMProvider(tmp_path).generate(make_llm_request(run_id=uuid.uuid4()))

    assert result.data == {"amount": "0 for a car."}


async def test_a_one_character_change_misses_loudly_and_names_the_key(tmp_path: Path) -> None:
    await _recorder(tmp_path).generate(make_llm_request())
    changed = make_llm_request(instructions="Read the message between the markers!")

    with pytest.raises(CassetteMiss) as excinfo:
        await ReplayLLMProvider(tmp_path).generate(changed)

    assert request_key(changed) in str(excinfo.value)
    assert isinstance(excinfo.value, LLMUnavailable)
    assert excinfo.value.retryable is False


async def test_a_missing_cassette_directory_misses(tmp_path: Path) -> None:
    with pytest.raises(CassetteMiss):
        await ReplayLLMProvider(tmp_path / "nowhere").generate(make_llm_request())


async def test_the_cassette_file_layout(tmp_path: Path) -> None:
    request = make_llm_request(untrusted=(UntrustedBlock(label="message", text="café $5"),))
    await _recorder(tmp_path).generate(request)

    raw = (tmp_path / f"{request_key(request)}.json").read_bytes()

    assert raw.endswith(b"\n")
    assert b"\r" not in raw
    stored = json.loads(raw)
    assert stored["request_sha256"] == request_key(request)
    assert "key" not in stored
    assert set(stored["request"]) == {
        "purpose",
        "prompt_id",
        "model",
        "system",
        "instructions",
        "untrusted",
        "schema",
    }
    assert stored["request"]["untrusted"] == [["message", "café $5"]]
    assert set(stored["result"]) == {"data", "model", "input_tokens", "output_tokens"}
    assert "café".encode() in raw


async def test_nothing_is_written_when_the_inner_call_fails(tmp_path: Path) -> None:
    provider = RecordingLLMProvider(
        FakeLLMProvider({"extract": _answer}, {"extract": "refused"}), tmp_path
    )

    with pytest.raises(LLMRefused):
        await provider.generate(make_llm_request())

    assert _files(tmp_path) == []


async def test_recording_the_same_answer_twice_is_fine(tmp_path: Path) -> None:
    request = make_llm_request()
    await _recorder(tmp_path).generate(request)
    await _recorder(tmp_path).generate(request)

    assert len(_files(tmp_path)) == 1


async def test_a_different_answer_for_a_recorded_key_is_refused(tmp_path: Path) -> None:
    request = make_llm_request()
    await _recorder(tmp_path).generate(request)
    path = tmp_path / f"{request_key(request)}.json"
    before = path.read_bytes()
    other = RecordingLLMProvider(FakeLLMProvider({"extract": lambda _r: {"amount": "9"}}), tmp_path)

    with pytest.raises(CassetteConflict) as excinfo:
        await other.generate(request)

    assert request_key(request) in str(excinfo.value)
    assert path.read_bytes() == before


async def test_recording_creates_the_directory(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "cassettes"

    await RecordingLLMProvider(FakeLLMProvider({"extract": _answer}), target).generate(
        make_llm_request()
    )

    assert len(_files(target)) == 1


async def test_a_damaged_cassette_is_unavailable_not_a_crash(tmp_path: Path) -> None:
    request = make_llm_request()
    (tmp_path / f"{request_key(request)}.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(LLMUnavailable) as excinfo:
        await ReplayLLMProvider(tmp_path).generate(request)

    assert excinfo.value.retryable is False
