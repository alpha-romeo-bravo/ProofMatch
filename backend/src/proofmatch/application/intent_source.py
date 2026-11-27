"""Where a run's intent comes from: what was posted with it, or what its message says."""

from uuid import UUID

from proofmatch.application.extraction import ExtractionUnavailable, Extractor
from proofmatch.application.ports import IntentResolution, RunRepository
from proofmatch.domain.intent import intent_to_plain
from proofmatch.domain.intent_draft import IntentDraft

__all__ = ["RunIntentSource"]


class RunIntentSource:
    """Implements ``IntentSource``.

    A structured intent posted with the run is used as it is and the model is never called.
    A run that waited for answers goes on from what it stored, which already holds the
    answers; the model is not called again. Any other message run is read by the extractor.
    When the model cannot be used, or the run has nothing to read, the draft is empty and
    every question is asked.
    """

    def __init__(self, repository: RunRepository, extractor: Extractor) -> None:
        self._repository = repository
        self._extractor = extractor

    async def resolve(self, run_id: UUID) -> IntentResolution:
        posted = await self._repository.stored_intent(run_id)
        if posted is not None:
            return IntentResolution("posted", IntentDraft.from_plain(intent_to_plain(posted)))
        stored, reasons = await self._repository.waiting_state(run_id)
        if stored is not None:
            return IntentResolution("answered", stored, degraded_reasons=reasons)
        message = await self._repository.redacted_message(run_id)
        if message is None:
            return IntentResolution("guided", IntentDraft())
        outcome = await self._extractor.read(run_id, message)
        if isinstance(outcome, ExtractionUnavailable):
            return IntentResolution("guided", IntentDraft(), degraded_reasons=(outcome.reason,))
        return IntentResolution("extracted", outcome.draft, dropped=outcome.dropped)
