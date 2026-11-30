"""Where the model answers of an eval come from, and how a missing recording is noticed."""

from pathlib import Path

import pytest

from proofmatch.adapters.llm.cassettes import CassetteMiss, write_cassette
from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application.ports import LLMRefused, StructuredRequest, StructuredResult
from proofmatch.config.settings import Settings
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


class _Closable:
    """Stands in for the live provider: answers every request and notes that it was closed."""

    def __init__(self) -> None:
        self.closed = False
        self.requests = 0

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.requests += 1
        return _result()

    async def aclose(self) -> None:
        self.closed = True


def _live(tmp_path: Path, repeat: int = 0) -> tuple[MissTracker, list[Settings], _Closable]:
    seen: list[Settings] = []
    inner = _Closable()

    def factory(settings: Settings) -> _Closable:
        seen.append(settings)
        return inner

    settings = Settings(
        _env_file=None,
        env="test",
        database_url="postgresql+asyncpg://u:p@localhost:5432/d",
        redis_url="redis://localhost:6379/0",
        partner_sim_url="http://localhost:8100",
        session_secret="s" * 32,
    )
    provider = providers.build(
        "live", tmp_path, repeat=repeat, settings=settings, live_factory=factory
    )
    assert seen == [settings]
    return provider, seen, inner


async def test_live_asks_the_service_and_records_each_answer(tmp_path: Path) -> None:
    provider, _, inner = _live(tmp_path)
    request = make_llm_request()

    answer = await provider.generate(request)

    assert answer.data == {"amount": "8000"}
    assert inner.requests == 1
    # What was recorded is what a later replay reads.
    assert (await providers.build("replay", tmp_path).generate(request)).data == answer.data


async def test_live_records_a_repeat_in_its_own_folder(tmp_path: Path) -> None:
    provider, _, _ = _live(tmp_path, repeat=3)
    request = make_llm_request()
    await provider.generate(request)

    assert (await providers.build("replay", tmp_path, repeat=3).generate(request)).data


async def test_closing_a_live_provider_closes_the_service_client(tmp_path: Path) -> None:
    provider, _, inner = _live(tmp_path)

    await provider.aclose()

    assert inner.closed


async def test_closing_a_replay_provider_does_nothing(tmp_path: Path) -> None:
    await providers.build("replay", tmp_path).aclose()


def test_the_configured_model_ids_are_the_settings_ones() -> None:
    models = providers.model_ids()

    assert models.llm
    assert models.judge


def test_a_run_id_is_the_same_every_time_and_differs_by_suite_and_case() -> None:
    assert providers.run_id("intent", "intent-01") == providers.run_id("intent", "intent-01")
    assert providers.run_id("intent", "intent-01") != providers.run_id("intent", "intent-02")
    assert providers.run_id("intent", "intent-01") != providers.run_id("judge", "intent-01")
