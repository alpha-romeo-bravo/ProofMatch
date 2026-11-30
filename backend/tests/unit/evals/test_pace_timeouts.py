"""A wait for the pace never sits inside a model timeout, and a call that is lost says so."""

import asyncio
from typing import Any
from uuid import UUID

import pytest

from proofmatch.application import extraction
from proofmatch.application.extraction import Extractor
from proofmatch.application.ports import LLMUnavailable, StructuredRequest, StructuredResult
from proofmatch_evals import cli, stack
from proofmatch_evals.cli import RunRequest, Suite
from proofmatch_evals.providers import (
    Budgeted,
    CallBudget,
    CallBudgetReached,
    CallPace,
    MissTracker,
)
from proofmatch_evals.report import Section
from proofmatch_evals.suites import reading
from tests.fakes import make_llm_request
from tests.unit.evals.test_pace import _pace, _Stamping, _Time

pytestmark = pytest.mark.anyio

RUN = UUID(int=1)


class _Slow:
    """A pace whose window is full and whose wait takes real time, longer than any timeout."""

    def __init__(self) -> None:
        self.waited: list[float] = []

    def pace(self) -> CallPace:
        time = _Time()

        async def sleep(seconds: float) -> None:
            self.waited.append(seconds)
            time.now += seconds
            await asyncio.sleep(0.3)

        pace = CallPace(1, clock=time, sleep=sleep)
        pace._sent.append(time.now)
        return pace


@pytest.fixture(autouse=True)
def _no_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extraction, "_STUCK_GRACE_S", 0.0)


async def test_a_call_that_waits_for_the_pace_longer_than_its_timeout_is_lost() -> None:
    inner = _Stamping(_Time())
    tracker = MissTracker(inner)
    tracker.enter("case-1")
    budget = CallBudget(5, _Slow().pace())
    model = Budgeted(inner, budget, tracker)

    result = await Extractor(model, model="m", timeout_s=0.05).read(RUN, "a message")

    assert isinstance(result, extraction.ExtractionUnavailable)
    assert inner.at == []
    assert budget.lost == ["case-1: extract"]
    assert budget.used == 1


async def test_a_call_that_the_service_cancels_while_it_is_sent_is_lost_too() -> None:
    class _Hangs:
        async def generate(self, request: StructuredRequest) -> StructuredResult:
            await asyncio.sleep(5)
            raise AssertionError("unreachable")

    budget = CallBudget(5)
    model = Budgeted(_Hangs(), budget, MissTracker(_Hangs()))

    await Extractor(model, model="m", timeout_s=0.05).read(RUN, "a message")

    assert budget.lost == ["extract"]


async def test_a_call_that_fails_is_lost_and_one_the_budget_refuses_is_not() -> None:
    class _Fails:
        async def generate(self, request: StructuredRequest) -> StructuredResult:
            raise LLMUnavailable("down", retryable=False)

    budget = CallBudget(1)
    tracker = MissTracker(_Fails())
    tracker.enter("c")
    model = Budgeted(_Fails(), budget, tracker)

    with pytest.raises(LLMUnavailable):
        await model.generate(make_llm_request(purpose="judge"))
    with pytest.raises(CallBudgetReached):
        await model.generate(make_llm_request())

    assert budget.lost == ["c: judge"]
    assert budget.refused == 1


async def test_a_reservation_waits_until_the_window_has_room_and_takes_nothing() -> None:
    time = _Time()
    pace = _pace(time, 4)
    for _ in range(4):
        await pace.wait()
        time.now += 10
    first_call = time.now - 40

    await pace.reserve(3)

    # Room for three needs the three oldest calls to have left the window.
    assert time.now == first_call + 60 + 20
    assert len(pace._sent) == 1


async def test_a_reservation_with_room_does_not_wait() -> None:
    time = _Time()
    pace = _pace(time, 5)
    await pace.wait()

    await pace.reserve(4)
    await pace.reserve(0)

    assert time.sleeps == []


async def test_a_reservation_of_more_than_the_allowance_asks_for_all_of_it() -> None:
    time = _Time()
    pace = _pace(time, 3)
    await pace.wait()

    await pace.reserve(50)

    assert time.sleeps == [60.0]
    assert len(pace._sent) == 0


async def test_calls_after_a_reservation_never_wait() -> None:
    time = _Time()
    inner = _Stamping(time)
    budget = CallBudget(20, _pace(time, 5))
    model = Budgeted(inner, budget)
    for _ in range(5):
        await model.generate(make_llm_request())

    await budget.reserve(5)
    slept = len(time.sleeps)
    for _ in range(5):
        await model.generate(make_llm_request())

    assert slept > 0
    assert len(time.sleeps) == slept


async def test_a_reserved_call_is_sent_though_its_wait_is_longer_than_the_timeout() -> None:
    inner = _Stamping(_Time())
    slow = _Slow()
    budget = CallBudget(5, slow.pace())
    tracker = MissTracker(inner)
    tracker.attach(budget)
    model = Budgeted(inner, budget, tracker)

    # The wait that lost the call above, taken first, outside the timeout.
    tracker.enter("case-1")
    await tracker.reserve(1)
    await Extractor(model, model="m", timeout_s=0.05).read(RUN, "a message")

    assert slow.waited == [60.0]
    assert len(inner.at) == 1
    assert budget.lost == []


async def test_reading_a_message_reserves_room_first() -> None:
    reserved: list[int] = []
    tracker = MissTracker(_Stamping(_Time()))

    async def reserve(calls: int = 1) -> None:
        reserved.append(calls)

    tracker.reserve = reserve  # type: ignore[method-assign]

    await reading.read_messages_async("suite", [("a", "one"), ("b", "two")], tracker, "m")

    assert reserved == [1, 1]


async def test_an_exchange_reserves_the_calls_of_a_run_and_of_its_question() -> None:
    reserved: list[int] = []
    tracker = MissTracker(_Stamping(_Time()))

    async def reserve(calls: int = 1) -> None:
        reserved.append(calls)

    tracker.reserve = reserve  # type: ignore[method-assign]
    eval_stack: Any = stack.EvalStack(
        engine=None,  # type: ignore[arg-type]
        retriever=None,  # type: ignore[arg-type]
        catalog=None,  # type: ignore[arg-type]
        provider=tracker,
        app=None,
        executor=None,
        wait_s=1.0,
        embedder=None,  # type: ignore[arg-type]
    )

    for question in (None, "How much?"):
        with pytest.raises(RuntimeError, match="offline"):
            await eval_stack.exchange("a message", question=question)

    assert reserved == [stack.RUN_CALLS, stack.RUN_CALLS + stack.QUESTION_CALLS]


def _suite_that_loses(*lost: tuple[str, Any]) -> Suite:
    def run(request: RunRequest) -> Section:
        assert request.budget is not None
        for scope, purpose in lost:
            request.budget.note_lost(scope, purpose)
        return Section(title="demo", rows=[])

    return Suite("demo", run)


def _request(budget: CallBudget) -> RunRequest:
    return RunRequest(
        mode="fill",
        planned_calls=1,
        datasets_dir=cli.DATASETS_DIR,
        cassettes_dir=cli.CASSETTES_DIR,
        budget=budget,
    )


def test_a_suite_that_lost_a_call_fails_and_names_the_case() -> None:
    suite = _suite_that_loses(("followup-09", "extract"))

    section = cli._measured(suite, _request(CallBudget(5)))

    assert section.failures == ["followup-09: extract not recorded (call failed)"]


def test_the_calls_lost_in_an_earlier_suite_are_not_charged_to_the_next() -> None:
    budget = CallBudget(5)
    budget.note_lost("earlier", "judge")

    section = cli._measured(_suite_that_loses(), _request(budget))

    assert section.failures == []


def test_many_lost_calls_are_counted_after_the_first_few_are_named() -> None:
    suite = _suite_that_loses(*((f"case-{index}", "judge") for index in range(8)))

    section = cli._measured(suite, _request(CallBudget(5)))

    assert len(section.failures) == 6
    assert section.failures[-1] == "3 more calls not recorded (call failed)"
