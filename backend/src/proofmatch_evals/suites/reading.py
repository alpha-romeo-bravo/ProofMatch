"""Reading messages the way a run does: redaction, then extraction checked against the message."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from proofmatch.application.extraction import Extraction, Extractor
from proofmatch.domain.intent_draft import IntentDraft, missing_required
from proofmatch.domain.redaction import redact
from proofmatch_evals import providers
from proofmatch_evals.providers import MissTracker

__all__ = ["FIELDS", "REQUIRED", "Reading", "read_messages"]

#: The fields of a stored intent, in the order a report lists them.
FIELDS: Final = tuple(IntentDraft().to_plain())
#: The required fields, spelled as the questions name them.
REQUIRED: Final = tuple(missing_required(IntentDraft()))


@dataclass(frozen=True, slots=True)
class Reading:
    """What one message came to."""

    #: The draft in its stored form, or ``None`` when extraction gave nothing usable.
    plain: dict[str, Any] | None
    #: The required fields still missing; all of them when extraction gave nothing.
    missing: frozenset[str]


async def _read(
    suite: str, messages: Sequence[tuple[str, str]], provider: MissTracker, model: str
) -> dict[str, Reading]:
    extractor = Extractor(provider, model=model)
    readings: dict[str, Reading] = {}
    for case_id, text in messages:
        provider.enter(case_id)
        outcome = await extractor.read(providers.run_id(suite, case_id), redact(text).text)
        if isinstance(outcome, Extraction):
            draft = outcome.draft
            readings[case_id] = Reading(draft.to_plain(), frozenset(missing_required(draft)))
        else:
            # The run asks every question when extraction is unavailable.
            readings[case_id] = Reading(None, frozenset(REQUIRED))
    return readings


def read_messages(
    suite: str, messages: Sequence[tuple[str, str]], provider: MissTracker, model: str
) -> dict[str, Reading]:
    """Read each ``(case id, text)``. A message with no recording is noted on ``provider``."""
    return asyncio.run(_read(suite, messages, provider, model))
