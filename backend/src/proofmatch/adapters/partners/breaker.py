"""A per-partner circuit breaker.

Closed until ``failures`` calls in a row fail, then open for ``open_s`` seconds, during which
every call is refused without touching the network. After that one probe is admitted
(half-open): its success closes the breaker, its failure opens it for another full window. The
state lives in this process only.
"""

from collections.abc import Callable
from typing import Literal

__all__ = ["BreakerState", "CircuitBreaker"]

BreakerState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    def __init__(self, *, failures: int, open_s: float, monotonic: Callable[[], float]) -> None:
        if failures < 1:
            raise ValueError("breaker failures must be at least 1")
        if open_s <= 0:
            raise ValueError("breaker open_s must be positive")
        self._threshold = failures
        self._open_s = open_s
        self._monotonic = monotonic
        self._state: BreakerState = "closed"
        self._consecutive = 0
        self._opened_at = 0.0

    @property
    def state(self) -> BreakerState:
        return self._state

    def allow(self) -> bool:
        """Whether a call may go out now. Admits a single probe once the open window has passed."""
        if self._state == "closed":
            return True
        if self._state == "open" and self._monotonic() - self._opened_at >= self._open_s:
            self._state = "half_open"
            return True
        return False

    def record_success(self) -> None:
        self._state = "closed"
        self._consecutive = 0

    def record_failure(self) -> None:
        if self._state == "half_open":
            self._open()
            return
        self._consecutive += 1
        if self._consecutive >= self._threshold:
            self._open()

    def abandon(self) -> None:
        """A call that was admitted ended without an outcome (for example it was cancelled).

        An unanswered probe goes back to open, keeping its original window, so the next caller
        may probe.
        """
        if self._state == "half_open":
            self._state = "open"

    def _open(self) -> None:
        self._state = "open"
        self._opened_at = self._monotonic()
