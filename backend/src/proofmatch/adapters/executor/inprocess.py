"""Run tasks supervised inside the API process."""

import asyncio
from uuid import UUID

import structlog
from structlog.contextvars import bound_contextvars

from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.ports import CancelReason

__all__ = ["InProcessRunExecutor"]

_log = structlog.get_logger(__name__)

# Writing the final state of an interrupted run must not hold shutdown up for long.
_INTERRUPT_SETTLE_S = 5.0


class InProcessRunExecutor:
    def __init__(self, orchestrator: RunOrchestrator) -> None:
        self._orchestrator = orchestrator
        self._tasks: dict[UUID, asyncio.Task[None]] = {}
        # Runs submitted again while their earlier task was still finishing.
        self._resubmit: set[UUID] = set()
        self._closing = False

    def submit(self, run_id: UUID) -> None:
        if self._closing:
            # The run stays as it is; the user can retry it once the service is back.
            _log.warning("run.submit_refused", run_id=str(run_id))
            return
        if run_id in self._tasks:
            # The earlier task may have just committed a state this request depends on (a run
            # that began waiting for answers) and not yet let go of the run. It starts again
            # when that task is done, so the request is neither dropped nor run concurrently.
            self._resubmit.add(run_id)
            return
        # Eager start: the task reaches its first await before ``submit`` returns, so a
        # cancel can never land before the orchestrator is ready to record it.
        task = asyncio.Task(
            self._supervise(run_id), loop=asyncio.get_running_loop(), eager_start=True
        )
        if not task.done():
            self._tasks[run_id] = task
            task.add_done_callback(lambda _done: self._forget(run_id, task))

    async def cancel(self, run_id: UUID) -> bool:
        self._resubmit.discard(run_id)
        task = self._tasks.get(run_id)
        if task is None:
            return False
        task.cancel(CancelReason.USER.value)
        await asyncio.wait({task})
        return True

    async def shutdown(self, grace_s: float) -> None:
        self._closing = True
        self._resubmit.clear()
        pending = set(self._tasks.values())
        if not pending:
            return
        _, unfinished = await asyncio.wait(pending, timeout=grace_s)
        if not unfinished:
            return
        for task in unfinished:
            task.cancel(CancelReason.SHUTDOWN.value)
        await asyncio.wait(unfinished, timeout=_INTERRUPT_SETTLE_S)

    def _forget(self, run_id: UUID, task: asyncio.Task[None]) -> None:
        if self._tasks.get(run_id) is task:
            del self._tasks[run_id]
        if run_id in self._resubmit:
            self._resubmit.discard(run_id)
            self.submit(run_id)

    async def _supervise(self, run_id: UUID) -> None:
        with bound_contextvars(run_id=str(run_id)):
            try:
                await self._orchestrator.execute(run_id)
            except Exception as error:
                # The orchestrator settles runs itself; this is storage failing under it.
                _log.error("run.supervision_failed", error_type=type(error).__name__)
