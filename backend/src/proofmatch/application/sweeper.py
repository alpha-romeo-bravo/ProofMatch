"""Failing runs whose process died.

A run executes under a lease its owner keeps renewing. When the process dies the
lease runs out and nobody finishes the run, so it would stay in progress forever.
The sweeper finds such runs and fails them as ``interrupted`` (retryable).
"""

import secrets
from collections.abc import Callable

import structlog

from proofmatch.application.ports import Clock, EventBus, RunNotFound, RunRepository

__all__ = ["SWEEP_BATCH_SIZE", "UNLEASED_GRACE_S", "Sweeper"]

#: Seconds a run without a lease may sit idle before it counts as abandoned.
UNLEASED_GRACE_S = 60.0
#: Most runs one sweep looks at; the rest wait for the next round.
SWEEP_BATCH_SIZE = 100
#: How far each pause may stray from the interval, as a fraction of it.
_JITTER = 0.2

_log = structlog.get_logger(__name__)


def _random_draw() -> float:
    """A uniform draw in [0, 1) for the pause jitter."""
    return secrets.randbelow(1_000_000) / 1_000_000


class Sweeper:
    """Fails runs that an earlier process left in progress.

    ``rng`` is a draw in ``[0, 1)`` and can be replaced in tests.
    """

    def __init__(
        self,
        *,
        repository: RunRepository,
        bus: EventBus,
        clock: Clock,
        interval_s: float,
        rng: Callable[[], float] = _random_draw,
    ) -> None:
        self._repository = repository
        self._bus = bus
        self._clock = clock
        self._interval_s = interval_s
        self._rng = rng

    async def sweep_once(self) -> int:
        """Fail every run whose lease ran out; return how many were failed.

        A run that was taken over or finished since it was listed is left alone and not counted.
        """
        now = self._clock.now()
        candidates = await self._repository.expired_runs(
            now, unleased_grace_s=UNLEASED_GRACE_S, limit=SWEEP_BATCH_SIZE
        )
        failed = 0
        for run_id in candidates:
            try:
                wrote = await self._repository.fail_interrupted(
                    run_id, self._clock.now(), unleased_grace_s=UNLEASED_GRACE_S
                )
            except RunNotFound:
                continue
            except Exception as error:
                # Only the class name is logged: messages may carry user text.
                _log.warning(
                    "run.sweep_failed", run_id=str(run_id), error_type=type(error).__name__
                )
                continue
            if not wrote:
                continue
            failed += 1
            self._bus.publish(run_id)
            _log.info("run.swept", run_id=str(run_id))
        if failed:
            _log.info("sweep.finished", failed=failed)
        return failed

    async def run_forever(self) -> None:
        """Sweep every interval, give or take jitter, until cancelled.

        Any error is logged by class name and the loop carries on.
        """
        while True:
            spread = (self._rng() * 2 - 1) * _JITTER
            await self._clock.sleep(self._interval_s * (1 + spread))
            try:
                await self.sweep_once()
            except Exception as error:
                _log.error("sweep.failed", error_type=type(error).__name__)
