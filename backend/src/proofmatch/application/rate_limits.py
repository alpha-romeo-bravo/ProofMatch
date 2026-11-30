"""Rate limits kept inside one process.

Each ``(scope, subject)`` has a fixed window that opens with its first request: up to ``limit``
requests are allowed until the window ends, then the count starts again. The limiter is the
whole story when no shared store is available, and the fallback when it is not answering.
"""

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from proofmatch.application.ports import Decision

__all__ = ["InProcessRateLimiter", "RateRule"]

_DEFAULT_MAX_TRACKED = 50_000


@dataclass(frozen=True, slots=True)
class RateRule:
    """At most ``limit`` requests in each window of ``window_s`` seconds."""

    limit: int
    window_s: int


class InProcessRateLimiter:
    """Counts per instance, so with several instances the real limit is one per instance.

    Memory is bounded: finished windows are dropped when the table passes ``max_tracked``, and
    if it is still over, the oldest counts go. A forgotten count only ever lets a request
    through, never refuses one.
    """

    def __init__(
        self,
        rules: Mapping[str, RateRule],
        *,
        now: Callable[[], float] = time.monotonic,
        max_tracked: int = _DEFAULT_MAX_TRACKED,
    ) -> None:
        self._rules = dict(rules)
        self._now = now
        self._max_tracked = max_tracked
        # (scope, subject) -> [window end, count]; the first entry is the oldest.
        self._windows: OrderedDict[tuple[str, str], list[float]] = OrderedDict()

    @property
    def tracked(self) -> int:
        return len(self._windows)

    async def hit(self, scope: str, subject: str) -> Decision:
        rule = self._rules[scope]
        now = self._now()
        slot = (scope, subject)
        window = self._windows.get(slot)
        if window is None or window[0] <= now:
            self._windows.pop(slot, None)
            window = [now + rule.window_s, 0.0]
            self._windows[slot] = window
            self._trim(now)
        window[1] += 1
        if window[1] <= rule.limit:
            return Decision(True, 0)
        return Decision(False, max(1, math.ceil(window[0] - now)))

    def _trim(self, now: float) -> None:
        if len(self._windows) <= self._max_tracked:
            return
        for slot in [slot for slot, window in self._windows.items() if window[0] <= now]:
            del self._windows[slot]
        while len(self._windows) > self._max_tracked:
            self._windows.popitem(last=False)
