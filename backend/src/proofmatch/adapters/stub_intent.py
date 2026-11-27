"""Stand-in intent source for runs created from a message.

Reading a message into an intent is not built yet. Until it is, a message run is matched on one
fixed example intent and every such run is logged as ``intent_source=stub``, so nobody mistakes
the result for an interpretation of what was typed. A run created with a structured intent
uses that intent unchanged.
"""

from typing import Final
from uuid import UUID

from proofmatch.application.ports import IntentResolution, RunRepository
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose

__all__ = ["STUB_INTENT", "StubIntentSource"]

STUB_INTENT: Final = Intent(
    amount_cents=800_000,
    purpose=Purpose.DEBT_CONSOLIDATION,
    credit_band=CreditBand.FAIR,
    annual_income_cents=4_800_000,
    employment=Employment.EMPLOYED,
    state="TX",
)


class StubIntentSource:
    """Implements ``IntentSource``: the posted intent if there is one, else ``STUB_INTENT``."""

    def __init__(self, repository: RunRepository) -> None:
        self._repository = repository

    async def resolve(self, run_id: UUID) -> IntentResolution:
        posted = await self._repository.stored_intent(run_id)
        if posted is not None:
            return IntentResolution(intent=posted, source="posted")
        return IntentResolution(intent=STUB_INTENT, source="stub")
