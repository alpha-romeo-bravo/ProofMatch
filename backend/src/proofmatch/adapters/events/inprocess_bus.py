"""Wake-ups for readers of a run's events, within one process.

The bus carries no event data: it only tells a waiting reader to look at the
database again. Each run has a counter that grows on every publish, so a
reader that remembers the counter before reading cannot miss a publish that
happens while it is reading.
"""

import asyncio
from collections import OrderedDict
from uuid import UUID

__all__ = ["InProcessEventBus"]

_DEFAULT_MAX_TRACKED_RUNS = 4096


class _RunState:
    __slots__ = ("counter", "waiters")

    def __init__(self) -> None:
        self.counter = 0
        self.waiters: set[asyncio.Future[None]] = set()


class InProcessEventBus:
    def __init__(self, max_tracked_runs: int = _DEFAULT_MAX_TRACKED_RUNS) -> None:
        self._max_tracked_runs = max_tracked_runs
        self._runs: OrderedDict[UUID, _RunState] = OrderedDict()

    def publish(self, run_id: UUID) -> None:
        state = self._runs.get(run_id)
        if state is None:
            state = self._runs[run_id] = _RunState()
        else:
            self._runs.move_to_end(run_id)
        state.counter += 1
        for waiter in state.waiters:
            if not waiter.done():
                waiter.set_result(None)
        state.waiters.clear()
        self._evict()

    def cursor(self, run_id: UUID) -> int:
        state = self._runs.get(run_id)
        return 0 if state is None else state.counter

    async def wait(self, run_id: UUID, timeout_s: float, *, after: int | None = None) -> bool:
        state = self._runs.get(run_id)
        if state is None:
            state = self._runs[run_id] = _RunState()
        if after is not None and state.counter > after:
            return True
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        state.waiters.add(waiter)
        try:
            async with asyncio.timeout(timeout_s):
                await waiter
        except TimeoutError:
            return False
        finally:
            state.waiters.discard(waiter)
        return True

    def waiter_count(self, run_id: UUID) -> int:
        state = self._runs.get(run_id)
        return 0 if state is None else len(state.waiters)

    def tracked_runs(self) -> int:
        return len(self._runs)

    def _evict(self) -> None:
        """Forget the least recently used runs that nobody waits on."""
        if len(self._runs) <= self._max_tracked_runs:
            return
        for run_id in list(self._runs):
            if len(self._runs) <= self._max_tracked_runs:
                return
            if not self._runs[run_id].waiters:
                del self._runs[run_id]
