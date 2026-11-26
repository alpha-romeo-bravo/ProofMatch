import pytest

from proofmatch.adapters.partners.breaker import CircuitBreaker


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _breaker(clock: FakeClock, failures: int = 3, open_s: float = 30.0) -> CircuitBreaker:
    return CircuitBreaker(failures=failures, open_s=open_s, monotonic=clock)


def test_starts_closed_and_allows() -> None:
    assert _breaker(FakeClock()).allow() is True


def test_opens_after_consecutive_failures() -> None:
    breaker = _breaker(FakeClock())
    for _ in range(2):
        assert breaker.allow()
        breaker.record_failure()
    still_closed: str = breaker.state
    assert still_closed == "closed"
    assert breaker.allow()
    breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow() is False


def test_a_success_resets_the_count() -> None:
    breaker = _breaker(FakeClock())
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state == "closed"


def test_stays_open_until_the_window_passes() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure()
    clock.now += 29.9
    assert breaker.allow() is False
    clock.now += 0.1
    assert breaker.allow() is True
    assert breaker.state == "half_open"


def test_half_open_admits_a_single_probe() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure()
    clock.now += 30
    assert breaker.allow() is True
    assert breaker.allow() is False
    assert breaker.allow() is False


def test_probe_success_closes() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure()
    clock.now += 30
    assert breaker.allow()
    breaker.record_success()
    assert breaker.state == "closed"
    assert breaker.allow() is True
    assert breaker.allow() is True


def test_probe_failure_reopens_for_a_full_window() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure()
    clock.now += 30
    assert breaker.allow()
    breaker.record_failure()
    assert breaker.state == "open"
    clock.now += 29
    assert breaker.allow() is False
    clock.now += 1
    assert breaker.allow() is True


def test_abandoned_probe_lets_the_next_caller_probe() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(3):
        breaker.record_failure()
    clock.now += 30
    assert breaker.allow()
    breaker.abandon()
    assert breaker.allow() is True


def test_abandon_when_closed_changes_nothing() -> None:
    breaker = _breaker(FakeClock())
    breaker.abandon()
    assert breaker.state == "closed"


@pytest.mark.parametrize(("failures", "open_s"), [(0, 1.0), (1, 0.0), (1, -1.0)])
def test_rejects_invalid_configuration(failures: int, open_s: float) -> None:
    with pytest.raises(ValueError, match="breaker"):
        CircuitBreaker(failures=failures, open_s=open_s, monotonic=FakeClock())
