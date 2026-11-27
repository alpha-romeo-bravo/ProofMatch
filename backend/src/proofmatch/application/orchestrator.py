"""Executing one run: lease, pipeline, and mapping of failure or cancellation.

The orchestrator owns the lifecycle around a pipeline. Pipelines only say how
a run moves forward; they never write the failure or cancellation states.
"""

import asyncio
from collections.abc import Sequence
from uuid import UUID

import structlog
from structlog.contextvars import bound_contextvars

from proofmatch.application.ports import (
    CancelReason,
    Clock,
    EventBus,
    MatchPipeline,
    NewEvent,
    RunRecords,
    RunRepository,
    StaleStatus,
)
from proofmatch.domain.run_state import IllegalTransition, RunStatus, is_terminal

__all__ = [
    "DEFAULT_LEASE_RENEW_S",
    "DEFAULT_LEASE_TTL_S",
    "RunOrchestrator",
    "status_event",
]

DEFAULT_LEASE_TTL_S = 30.0
DEFAULT_LEASE_RENEW_S = 10.0

_log = structlog.get_logger(__name__)


def status_event(status: RunStatus) -> NewEvent:
    """The ``run.status`` event announcing ``status``."""
    return NewEvent(type="run.status", data={"status": status.value})


class _Context:
    def __init__(
        self, run_id: UUID, status: RunStatus, repository: RunRepository, bus: EventBus
    ) -> None:
        self._run_id = run_id
        self._status = status
        self._repository = repository
        self._bus = bus

    @property
    def run_id(self) -> UUID:
        return self._run_id

    @property
    def status(self) -> RunStatus:
        return self._status

    async def advance(
        self,
        target: RunStatus,
        events: Sequence[NewEvent],
        *,
        degraded_reasons: Sequence[str] = (),
        error_code: str | None = None,
        records: RunRecords | None = None,
    ) -> None:
        await self._repository.apply(
            self._run_id,
            self._status,
            target,
            events,
            degraded_reasons=degraded_reasons,
            error_code=error_code,
            records=records,
        )
        self._status = target
        self._bus.publish(self._run_id)

    async def append(
        self, events: Sequence[NewEvent], *, records: RunRecords | None = None
    ) -> None:
        await self._repository.append_events(self._run_id, self._status, events, records=records)
        self._bus.publish(self._run_id)

    def known(self, status: RunStatus) -> None:
        self._status = status


class RunOrchestrator:
    def __init__(
        self,
        *,
        repository: RunRepository,
        bus: EventBus,
        clock: Clock,
        pipeline: MatchPipeline,
        instance_id: str,
        lease_ttl_s: float = DEFAULT_LEASE_TTL_S,
        lease_renew_s: float = DEFAULT_LEASE_RENEW_S,
    ) -> None:
        self._repository = repository
        self._bus = bus
        self._clock = clock
        self._pipeline = pipeline
        self._instance_id = instance_id
        self._lease_ttl_s = lease_ttl_s
        self._lease_renew_s = lease_renew_s

    async def execute(self, run_id: UUID) -> None:
        """Run the pipeline for ``run_id`` under a lease; always end in a settled state.

        A cancelled task records ``CANCELLED`` (or ``FAILED`` when the process is
        shutting down) and then re-raises the cancellation.
        """
        with bound_contextvars(run_id=str(run_id)):
            context = _Context(run_id, RunStatus.RECEIVED, self._repository, self._bus)
            renewer: asyncio.Task[None] | None = None
            try:
                status = await self._repository.acquire_lease(
                    run_id, self._instance_id, self._lease_ttl_s
                )
                if status is None:
                    _log.info("run.execution_skipped")
                    return
                context.known(status)
                renewer = asyncio.create_task(self._renew_lease(run_id))
                await self._pipeline.run(context)
            except asyncio.CancelledError as cancelled:
                if _reason(cancelled) is CancelReason.SHUTDOWN:
                    await self._settle(
                        run_id,
                        context.status,
                        RunStatus.FAILED,
                        NewEvent(
                            type="run.failed", data={"code": "interrupted", "retryable": True}
                        ),
                        error_code="interrupted",
                    )
                else:
                    await self._settle(
                        run_id,
                        context.status,
                        RunStatus.CANCELLED,
                        status_event(RunStatus.CANCELLED),
                    )
                raise
            except StaleStatus:
                # Something else moved the run (for example a cancel handled elsewhere).
                _log.info("run.execution_stopped")
            except Exception as error:
                # Only the class name is logged: messages may carry user text.
                _log.error("run.execution_failed", error_type=type(error).__name__)
                await self._settle(
                    run_id,
                    context.status,
                    RunStatus.FAILED,
                    NewEvent(type="run.failed", data={"code": "internal_error", "retryable": True}),
                    error_code="internal_error",
                )
            finally:
                if renewer is not None:
                    renewer.cancel()
                    await asyncio.gather(renewer, return_exceptions=True)
                await self._release_lease(run_id)

    async def _settle(
        self,
        run_id: UUID,
        last_known: RunStatus,
        target: RunStatus,
        event: NewEvent,
        *,
        error_code: str | None = None,
    ) -> None:
        """Move to a final state from wherever the run is now.

        ``last_known`` may be one step behind if cancellation hit just after a
        commit; the repository reports the real status and the move is retried.
        A run that is already finished is left alone.
        """
        status = last_known
        for _ in range(2):
            try:
                await self._repository.apply(run_id, status, target, [event], error_code=error_code)
            except StaleStatus as stale:
                if is_terminal(stale.actual):
                    return
                status = stale.actual
            except IllegalTransition:
                return
            else:
                self._bus.publish(run_id)
                return

    async def _renew_lease(self, run_id: UUID) -> None:
        while True:
            await self._clock.sleep(self._lease_renew_s)
            try:
                renewed = await self._repository.renew_lease(
                    run_id, self._instance_id, self._lease_ttl_s
                )
            except Exception:
                _log.warning("run.lease_renew_failed")
                continue
            if not renewed:
                _log.warning("run.lease_lost")
                return

    async def _release_lease(self, run_id: UUID) -> None:
        try:
            await self._repository.release_lease(run_id, self._instance_id)
        except Exception:
            # The lease expires on its own; there is nothing more to do here.
            _log.warning("run.lease_release_failed")


def _reason(cancelled: asyncio.CancelledError) -> CancelReason:
    if cancelled.args and cancelled.args[0] == CancelReason.SHUTDOWN.value:
        return CancelReason.SHUTDOWN
    return CancelReason.USER
