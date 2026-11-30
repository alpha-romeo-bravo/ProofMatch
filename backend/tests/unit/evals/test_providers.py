"""Where the model answers of an eval come from, and how a missing recording is noticed."""

from collections.abc import Callable
from pathlib import Path

import pytest

from proofmatch.adapters.llm.cassettes import CassetteMiss, request_key, write_cassette
from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application.ports import (
    LLMError,
    LLMRefused,
    LLMUnavailable,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.config.settings import Settings
from proofmatch_evals import providers
from proofmatch_evals.providers import (
    Budgeted,
    CallBudget,
    CallBudgetReached,
    MissTracker,
    ModeNotSupported,
)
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


# ---- a damaged recording is a miss in replay ----


async def test_a_damaged_recording_is_noted_as_a_miss_in_replay(tmp_path: Path) -> None:
    request = make_llm_request()
    (tmp_path / f"{request_key(request)}.json").write_text("{not json", encoding="utf-8")
    provider = providers.build("replay", tmp_path)
    provider.enter("case-1")

    with pytest.raises(LLMUnavailable):
        await provider.generate(request)

    assert provider.missed("case-1")
    assert [(miss.scope, miss.purpose) for miss in provider.misses] == [("case-1", "extract")]


async def test_a_model_failure_of_the_live_service_is_still_not_a_miss(
    tmp_path: Path, make_settings: Callable[..., Settings]
) -> None:
    class _Failing:
        async def generate(self, request: StructuredRequest) -> StructuredResult:
            raise LLMUnavailable("down", retryable=True)

        async def aclose(self) -> None:
            return None

    provider = providers.build(
        "live", tmp_path, settings=make_settings(), live_factory=lambda settings: _Failing()
    )
    provider.enter("case-1")

    with pytest.raises(LLMUnavailable):
        await provider.generate(make_llm_request())

    assert provider.misses == []


# ---- the call budget of a live run ----


def test_a_budget_lets_through_as_many_calls_as_its_limit_and_refuses_the_next() -> None:
    budget = CallBudget(2)

    budget.take()
    budget.take()
    with pytest.raises(CallBudgetReached):
        budget.take()

    assert (budget.limit, budget.used, budget.refused) == (2, 2, 1)
    assert budget.exhausted


def test_a_refused_call_is_not_counted_as_used_and_every_refusal_is_counted() -> None:
    budget = CallBudget(1)
    budget.take()

    for _ in range(3):
        with pytest.raises(CallBudgetReached):
            budget.take()

    assert (budget.used, budget.refused) == (1, 3)


def test_a_budget_of_nothing_refuses_the_first_call_and_a_negative_one_is_refused() -> None:
    with pytest.raises(CallBudgetReached):
        CallBudget(0).take()
    with pytest.raises(ValueError, match="limit"):
        CallBudget(-1)


def test_running_out_of_budget_is_a_model_failure_the_services_already_handle() -> None:
    assert issubclass(CallBudgetReached, LLMError)
    assert CallBudgetReached.code == "budget_reached"


async def test_a_provider_under_a_budget_is_not_reached_by_the_call_after_the_limit() -> None:
    inner = _Closable()
    budget = CallBudget(2)
    provider = Budgeted(inner, budget)

    await provider.generate(make_llm_request())
    await provider.generate(make_llm_request())
    with pytest.raises(CallBudgetReached):
        await provider.generate(make_llm_request())

    assert inner.requests == 2


async def test_two_providers_draw_on_one_budget() -> None:
    first, second = _Closable(), _Closable()
    budget = CallBudget(3)
    a, b = Budgeted(first, budget), Budgeted(second, budget)

    await a.generate(make_llm_request())
    await b.generate(make_llm_request())
    await a.generate(make_llm_request())
    with pytest.raises(CallBudgetReached):
        await b.generate(make_llm_request())

    assert (first.requests, second.requests) == (2, 1)


# ---- fill: recorded requests are answered from their recording, the rest go to the service ----


def _fill(tmp_path: Path, repeat: int = 0) -> tuple[MissTracker, _Closable]:
    inner = _Closable()
    settings = Settings(
        _env_file=None,
        env="test",
        database_url="postgresql+asyncpg://u:p@localhost:5432/d",
        redis_url="redis://localhost:6379/0",
        partner_sim_url="http://localhost:8100",
        session_secret="s" * 32,
    )
    provider = providers.build(
        "fill", tmp_path, repeat=repeat, settings=settings, live_factory=lambda _: inner
    )
    return provider, inner


async def test_fill_gives_a_recorded_answer_without_asking_the_service(tmp_path: Path) -> None:
    request = make_llm_request()
    write_cassette(tmp_path, request, _result())
    provider, inner = _fill(tmp_path)

    found = await provider.recorded(request)

    assert found is not None
    assert found.data == {"amount": "8000"}
    assert inner.requests == 0


async def test_fill_has_no_answer_for_a_request_with_no_recording(tmp_path: Path) -> None:
    provider, _ = _fill(tmp_path)

    assert await provider.recorded(make_llm_request()) is None


async def test_fill_has_no_answer_for_a_damaged_recording_and_leaves_the_file(
    tmp_path: Path,
) -> None:
    request = make_llm_request()
    path = tmp_path / f"{request_key(request)}.json"
    path.write_text("{not json", encoding="utf-8")
    provider, _ = _fill(tmp_path)

    assert await provider.recorded(request) is None
    assert path.read_text(encoding="utf-8") == "{not json"


async def test_fill_records_what_the_service_answers_for_a_missing_request(
    tmp_path: Path,
) -> None:
    provider, inner = _fill(tmp_path)
    request = make_llm_request()

    await provider.generate(request)

    assert inner.requests == 1
    assert (await providers.build("replay", tmp_path).generate(request)).data == {"amount": "8000"}


async def test_fill_reads_a_repeat_from_its_own_folder(tmp_path: Path) -> None:
    request = make_llm_request()
    write_cassette(tmp_path / "r2", request, _result())

    first, _ = _fill(tmp_path)
    second, _ = _fill(tmp_path, repeat=2)

    assert await first.recorded(request) is None
    assert await second.recorded(request) is not None


async def test_live_and_replay_answer_nothing_from_recordings_first(tmp_path: Path) -> None:
    request = make_llm_request()
    write_cassette(tmp_path, request, _result())
    provider, _, _ = _live(tmp_path)

    assert await provider.recorded(request) is None
    assert await providers.build("replay", tmp_path).recorded(request) is None


async def test_a_recorded_request_under_a_fill_budget_takes_no_call_and_no_pace(
    tmp_path: Path,
) -> None:
    request = make_llm_request()
    write_cassette(tmp_path, request, _result())
    tracker, inner = _fill(tmp_path)
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    budget = CallBudget(1, providers.CallPace(1, clock=lambda: 0.0, sleep=sleep))
    provider = Budgeted(inner, budget, tracker)

    for _ in range(3):
        assert (await provider.generate(request)).data == {"amount": "8000"}

    assert (budget.used, budget.refused, inner.requests, waits) == (0, 0, 0, [])


async def test_a_request_with_no_recording_goes_to_the_service_and_takes_a_call(
    tmp_path: Path,
) -> None:
    tracker, inner = _fill(tmp_path)
    budget = CallBudget(1)
    provider = Budgeted(inner, budget, tracker)

    await provider.generate(make_llm_request())
    with pytest.raises(CallBudgetReached):
        await provider.generate(make_llm_request(purpose="judge"))

    assert (budget.used, budget.refused, inner.requests) == (1, 1, 1)


async def test_a_budget_notes_by_scope_which_requests_had_a_recording(tmp_path: Path) -> None:
    known = make_llm_request()
    write_cassette(tmp_path, known, _result())
    tracker, inner = _fill(tmp_path)
    budget = CallBudget(0)
    provider = Budgeted(inner, budget, tracker)

    tracker.enter("case-1")
    await provider.generate(known)
    with pytest.raises(CallBudgetReached):
        await provider.generate(make_llm_request(purpose="judge"))
    tracker.enter("case-2")
    with pytest.raises(CallBudgetReached):
        await provider.generate(make_llm_request(purpose="judge"))

    assert dict(budget.recorded) == {"case-1": 1}
    assert dict(budget.unrecorded) == {"case-1": 1, "case-2": 1}


def test_the_calls_a_fill_still_needs_are_the_requests_with_no_recording() -> None:
    budget = CallBudget(0)
    budget.note("a", recorded=True)
    budget.note("a", recorded=False)
    budget.note("b", recorded=False)
    budget.note("b", recorded=False)

    assert budget.missing() == 3


def test_a_case_that_lacks_a_recording_may_need_the_rest_of_its_calls() -> None:
    budget = CallBudget(0)
    for _ in range(2):
        budget.note("a", recorded=True)
    budget.note("a", recorded=False)
    budget.note("b", recorded=False)
    budget.note("c", recorded=True)

    # a: 7 at most, 2 recorded, so up to 5; b: up to 7; c lacks nothing.
    assert budget.missing(lambda scope: 7) == 12


def test_a_case_never_needs_fewer_calls_than_the_requests_seen_missing() -> None:
    budget = CallBudget(0)
    for _ in range(3):
        budget.note("a", recorded=False)

    assert budget.missing(lambda scope: 1) == 3
