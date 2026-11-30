"""The pace of live calls: no more than a few a minute, shared by the whole run, never in replay."""

import asyncio
from pathlib import Path

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application.ports import StructuredRequest, StructuredResult
from proofmatch_evals import cli, providers, stack
from proofmatch_evals.providers import (
    Budgeted,
    CallBudget,
    CallBudgetReached,
    CallPace,
    MissTracker,
)
from proofmatch_evals.report import MetricRow, Section
from proofmatch_evals.stats import Rate
from tests.fakes import make_llm_request

pytestmark = pytest.mark.anyio


class _Time:
    """A clock that moves only when something sleeps, so a test never waits."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


class _Stamping:
    """A provider that notes the time of each request it receives."""

    def __init__(self, time: _Time) -> None:
        self._time = time
        self.at: list[float] = []

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.at.append(self._time.now)
        return StructuredResult(
            data={},
            model="m",
            input_tokens=1,
            output_tokens=1,
            latency_ms=0,
            stop_reason="complete",
        )


def _pace(time: _Time, per_minute: int = 12) -> CallPace:
    return CallPace(per_minute, clock=time, sleep=time.sleep)


def _busiest_minute(stamps: list[float]) -> int:
    """The most requests that fell in any 60 seconds."""
    ordered = sorted(stamps)
    return max(sum(1 for other in ordered if first <= other < first + 60.0) for first in ordered)


def test_a_pace_defaults_to_twelve_calls_a_minute() -> None:
    assert CallPace().per_minute == providers.DEFAULT_CALLS_PER_MINUTE == 12
    assert providers.MAX_CALLS_PER_MINUTE == 15


@pytest.mark.parametrize("value", [0, -3])
def test_a_pace_needs_at_least_one_call_a_minute(value: int) -> None:
    with pytest.raises(ValueError, match="per minute"):
        CallPace(value)


async def test_calls_within_the_allowance_do_not_wait() -> None:
    time = _Time()
    pace = _pace(time, 3)

    for _ in range(3):
        await pace.wait()

    assert time.sleeps == []


async def test_the_call_after_the_allowance_waits_until_a_minute_after_the_first() -> None:
    time = _Time()
    pace = _pace(time, 2)
    start = time.now

    await pace.wait()
    time.now += 10
    await pace.wait()
    await pace.wait()

    assert time.sleeps == [50.0]
    assert time.now == start + 60.0


async def test_calls_a_minute_apart_never_wait() -> None:
    time = _Time()
    pace = _pace(time, 1)

    for _ in range(4):
        await pace.wait()
        time.now += 60.0

    assert time.sleeps == []


async def test_a_burst_never_puts_more_than_the_allowance_in_any_minute() -> None:
    time = _Time()
    inner = _Stamping(time)
    provider = Budgeted(inner, CallBudget(40, _pace(time, 12)))

    for _ in range(40):
        await provider.generate(make_llm_request())

    assert len(inner.at) == 40
    assert _busiest_minute(inner.at) == 12
    # Twelve at once, twelve a minute later, and so on: forty calls take three full minutes.
    assert time.now - inner.at[0] >= 180.0


async def test_calls_made_at_once_are_held_to_the_allowance_too() -> None:
    time = _Time()
    inner = _Stamping(time)
    provider = Budgeted(inner, CallBudget(30, _pace(time, 5)))

    await asyncio.gather(*(provider.generate(make_llm_request()) for _ in range(30)))

    assert len(inner.at) == 30
    assert _busiest_minute(inner.at) <= 5


async def test_two_providers_of_one_run_share_one_pace() -> None:
    time = _Time()
    first, second = _Stamping(time), _Stamping(time)
    budget = CallBudget(20, _pace(time, 4))
    a, b = Budgeted(first, budget), Budgeted(second, budget)

    for _ in range(10):
        await a.generate(make_llm_request())
        await b.generate(make_llm_request())

    assert _busiest_minute([*first.at, *second.at]) == 4


async def test_a_budget_without_a_pace_never_waits() -> None:
    time = _Time()
    inner = _Stamping(time)
    provider = Budgeted(inner, CallBudget(50))

    for _ in range(50):
        await provider.generate(make_llm_request())

    assert time.sleeps == []
    assert len(set(inner.at)) == 1


async def test_a_call_the_budget_refuses_is_not_waited_for() -> None:
    time = _Time()
    inner = _Stamping(time)
    provider = Budgeted(inner, CallBudget(1, _pace(time, 1)))

    await provider.generate(make_llm_request())
    with pytest.raises(CallBudgetReached):
        await provider.generate(make_llm_request())

    assert time.sleeps == []
    assert len(inner.at) == 1


async def test_a_metered_model_waits_for_the_pace_before_the_guard_sees_the_call() -> None:
    time = _Time()
    tracker = MissTracker(FakeLLMProvider({"extract": lambda request: {"ok": True}}))
    seen = _Stamping(time)

    class _Guard:
        async def generate(self, request: StructuredRequest) -> StructuredResult:
            return await seen.generate(request)

    model = stack._Metered(tracker, _Guard(), CallBudget(6, _pace(time, 3)))  # type: ignore[arg-type]

    for _ in range(6):
        await model.generate(make_llm_request())

    assert _busiest_minute(seen.at) == 3
    assert time.sleeps == [60.0]


async def test_a_replay_is_handed_the_tracker_as_it_is_so_nothing_paces_it(tmp_path: Path) -> None:
    time = _Time()
    tracker = providers.build("replay", tmp_path)
    budget = CallBudget(5, _pace(time, 1))

    async with stack.metered("replay", tracker, budget=budget) as provider:
        assert provider is tracker

    assert time.sleeps == []
    assert budget.used == 0


def test_the_calls_per_minute_option_is_twelve_unless_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_live_suite(monkeypatch, estimate=3)

    assert cli.main(_live_argv(tmp_path, 3)) == 0

    budget = seen[0].budget
    assert budget is not None
    assert budget.pace is not None
    assert budget.pace.per_minute == 12


@pytest.mark.parametrize("value", ["1", "7", "15"])
def test_the_calls_per_minute_option_sets_the_pace_of_the_run(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_live_suite(monkeypatch, estimate=3)

    assert cli.main([*_live_argv(tmp_path, 3), "--calls-per-minute", value]) == 0

    budget = seen[0].budget
    assert budget is not None
    assert budget.pace is not None
    assert budget.pace.per_minute == int(value)


def test_every_suite_of_a_live_run_shares_the_one_pace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_live_suite(monkeypatch, estimate=2, names=("one", "two"))

    assert cli.main(_live_argv(tmp_path, 4)) == 0

    assert seen[0].budget is not None
    assert seen[0].budget is seen[1].budget
    assert seen[0].budget.pace is seen[1].budget.pace


@pytest.mark.parametrize("value", ["0", "-2", "16", "100", "fast", "1.5"])
def test_a_calls_per_minute_that_is_not_between_one_and_fifteen_is_a_usage_error(
    value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = _install_live_suite(monkeypatch, estimate=3)

    code = cli.main([*_live_argv(tmp_path, 3), "--calls-per-minute", value])

    assert code == 2
    assert "--calls-per-minute" in capsys.readouterr().err
    assert seen == []


def test_the_message_for_too_many_calls_a_minute_names_the_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["run", "--calls-per-minute", "16", "--out", str(tmp_path)])

    assert "at most 15" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["offline", "replay"])
def test_a_run_that_is_not_live_has_no_budget_and_so_no_pace(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install_live_suite(monkeypatch, estimate=3)

    cli.main(["run", "--mode", mode, "--calls-per-minute", "5", "--out", str(tmp_path)])

    assert [request.budget for request in seen] == [None]


def _live_argv(tmp_path: Path, planned: int) -> list[str]:
    return ["run", "--mode", "live", "--planned-calls", str(planned), "--out", str(tmp_path)]


def _install_live_suite(
    monkeypatch: pytest.MonkeyPatch, *, estimate: int, names: tuple[str, ...] = ("one",)
) -> list[cli.RunRequest]:
    seen: list[cli.RunRequest] = []

    def run(request: cli.RunRequest) -> Section:
        seen.append(request)
        return Section(title="Suite", rows=[MetricRow("amount", Rate(3, 4))])

    monkeypatch.setattr(
        cli,
        "SUITES",
        {name: cli.Suite(name, run, live=True, estimate=lambda _, __: estimate) for name in names},
    )
    monkeypatch.setattr(cli, "calls_left_today", lambda: 1000)
    return seen
