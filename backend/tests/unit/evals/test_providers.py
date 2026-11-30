"""Where the model answers of an eval come from, and how a missing recording is noticed."""

from pathlib import Path

import pytest

from proofmatch.adapters.llm.cassettes import CassetteMiss, write_cassette
from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application.ports import LLMRefused, StructuredResult
from proofmatch_evals import providers
from proofmatch_evals.providers import MissTracker, ModeNotSupported
from tests.fakes import make_llm_request

pytestmark = pytest.mark.anyio


def _result() -> StructuredResult:
    return StructuredResult(
        data={"amount": "8000"},
        model="test-model",
        input_tokens=10,
        output_tokens=5,
        latency_ms=0,
        stop_reason="complete",
    )


async def test_replay_gives_a_recorded_answer_and_notes_no_miss(tmp_path: Path) -> None:
    request = make_llm_request()
    write_cassette(tmp_path, request, _result())
    provider = providers.build("replay", tmp_path)

    answer = await provider.generate(request)

    assert answer.data == {"amount": "8000"}
    assert provider.misses == []


async def test_replay_notes_a_missing_recording_with_its_scope_and_purpose(tmp_path: Path) -> None:
    provider = providers.build("replay", tmp_path)
    provider.enter("intent-04")

    with pytest.raises(CassetteMiss):
        await provider.generate(make_llm_request(purpose="judge"))

    assert [(miss.scope, miss.purpose) for miss in provider.misses] == [("intent-04", "judge")]
    assert provider.missed("intent-04")
    assert not provider.missed("intent-05")


async def test_a_miss_names_no_request_text(tmp_path: Path) -> None:
    provider = providers.build("replay", tmp_path)
    provider.enter("case-1")

    with pytest.raises(CassetteMiss):
        await provider.generate(make_llm_request())

    recorded = repr(provider.misses)
    assert "12,000" not in recorded
    assert "Answer with JSON only" not in recorded


async def test_replay_over_a_folder_that_does_not_exist_is_a_miss(tmp_path: Path) -> None:
    provider = providers.build("replay", tmp_path / "absent")
    provider.enter("case-1")

    with pytest.raises(CassetteMiss):
        await provider.generate(make_llm_request())

    assert provider.missed("case-1")


async def test_other_model_failures_are_not_misses() -> None:
    inner = FakeLLMProvider({}, faults={"extract": "refused"})
    provider = MissTracker(inner)
    provider.enter("case-1")

    with pytest.raises(LLMRefused):
        await provider.generate(make_llm_request())

    assert provider.misses == []


async def test_each_miss_is_noted_even_when_a_scope_repeats(tmp_path: Path) -> None:
    provider = providers.build("replay", tmp_path)
    provider.enter("case-1")

    for _ in range(2):
        with pytest.raises(CassetteMiss):
            await provider.generate(make_llm_request())

    assert len(provider.misses) == 2


async def test_a_repeat_reads_from_its_own_folder(tmp_path: Path) -> None:
    request = make_llm_request()
    write_cassette(tmp_path / "r2", request, _result())

    first = providers.build("replay", tmp_path)
    second = providers.build("replay", tmp_path, repeat=2)

    with pytest.raises(CassetteMiss):
        await first.generate(request)
    assert (await second.generate(request)).data == {"amount": "8000"}


async def test_repeat_zero_is_the_folder_itself(tmp_path: Path) -> None:
    request = make_llm_request()
    write_cassette(tmp_path, request, _result())

    assert (await providers.build("replay", tmp_path, repeat=0).generate(request)).data


def test_a_negative_repeat_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="repeat"):
        providers.build("replay", tmp_path, repeat=-1)


def test_offline_needs_replay_or_live(tmp_path: Path) -> None:
    with pytest.raises(ModeNotSupported, match="needs replay or live"):
        providers.build("offline", tmp_path)


def test_live_is_not_available_here(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="live runs need the eval database"):
        providers.build("live", tmp_path)


def test_the_configured_model_ids_are_the_settings_ones() -> None:
    models = providers.model_ids()

    assert models.llm
    assert models.judge


def test_a_run_id_is_the_same_every_time_and_differs_by_suite_and_case() -> None:
    assert providers.run_id("intent", "intent-01") == providers.run_id("intent", "intent-01")
    assert providers.run_id("intent", "intent-01") != providers.run_id("intent", "intent-02")
    assert providers.run_id("intent", "intent-01") != providers.run_id("judge", "intent-01")
