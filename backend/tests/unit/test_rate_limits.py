"""The in-process rate limiter: fixed windows, one count per scope and subject."""

import pytest

from proofmatch.application.ports import Decision
from proofmatch.application.rate_limits import InProcessRateLimiter, RateRule

pytestmark = pytest.mark.anyio

RUN = "run.session"
ASK = "question.session"


class FakeNow:
    def __init__(self) -> None:
        self.value = 1_000.0

    def __call__(self) -> float:
        return self.value


def limiter(now: FakeNow, **kwargs: int) -> InProcessRateLimiter:
    rules = {RUN: RateRule(limit=3, window_s=60), ASK: RateRule(limit=1, window_s=10)}
    return InProcessRateLimiter(rules, now=now, **kwargs)


async def test_requests_up_to_the_limit_are_allowed() -> None:
    now = FakeNow()
    rate = limiter(now)

    decisions = [await rate.hit(RUN, "a") for _ in range(3)]

    assert decisions == [Decision(True, 0)] * 3


async def test_the_request_over_the_limit_is_refused_with_the_time_left() -> None:
    now = FakeNow()
    rate = limiter(now)
    for _ in range(3):
        await rate.hit(RUN, "a")
    now.value += 20

    decision = await rate.hit(RUN, "a")

    assert decision == Decision(False, 40)


async def test_the_wait_is_rounded_up_to_whole_seconds() -> None:
    now = FakeNow()
    rate = limiter(now)
    for _ in range(3):
        await rate.hit(RUN, "a")
    now.value += 59.2

    assert (await rate.hit(RUN, "a")).retry_after_s == 1


async def test_the_count_starts_again_when_the_window_ends() -> None:
    now = FakeNow()
    rate = limiter(now)
    for _ in range(4):
        await rate.hit(RUN, "a")
    now.value += 60

    assert (await rate.hit(RUN, "a")).allowed is True


async def test_a_refused_request_does_not_move_the_window() -> None:
    now = FakeNow()
    rate = limiter(now)
    for _ in range(3):
        await rate.hit(RUN, "a")
    now.value += 30
    await rate.hit(RUN, "a")
    now.value += 30

    assert (await rate.hit(RUN, "a")).allowed is True


async def test_subjects_are_counted_apart() -> None:
    now = FakeNow()
    rate = limiter(now)
    for _ in range(3):
        await rate.hit(RUN, "a")

    assert (await rate.hit(RUN, "a")).allowed is False
    assert (await rate.hit(RUN, "b")).allowed is True


async def test_scopes_are_counted_apart() -> None:
    now = FakeNow()
    rate = limiter(now)
    await rate.hit(ASK, "a")

    assert (await rate.hit(ASK, "a")).allowed is False
    assert (await rate.hit(RUN, "a")).allowed is True


async def test_an_unknown_scope_is_a_mistake_not_a_pass() -> None:
    with pytest.raises(KeyError):
        await limiter(FakeNow()).hit("nothing", "a")


async def test_finished_windows_are_forgotten() -> None:
    now = FakeNow()
    rate = limiter(now, max_tracked=4)
    for index in range(4):
        await rate.hit(RUN, f"s{index}")
    now.value += 61

    await rate.hit(RUN, "fresh")

    assert rate.tracked == 1


async def test_the_oldest_count_is_dropped_past_the_cap() -> None:
    now = FakeNow()
    rate = limiter(now, max_tracked=2)
    for subject in ("a", "b", "c"):
        await rate.hit(ASK, subject)

    assert rate.tracked == 2
    # "a" was forgotten, so it may ask again; "c" is still counted.
    assert (await rate.hit(ASK, "a")).allowed is True
    assert (await rate.hit(ASK, "c")).allowed is False
