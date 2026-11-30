"""What the production explainer was given and what it made of it, kept for the variants.

``CapturingExplainer`` is the production explainer with a memory: it forwards ``draft`` and
``verify`` unchanged and notes, for each run, the offers, the draft and the outcome. The pipeline
that uses it makes the same requests as one that uses the plain explainer.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from proofmatch.application.explaining import (
    Drafted,
    Explainer,
    ExplainOffer,
    ExplanationOutcome,
    PassageSource,
)
from proofmatch.application.ports import LLMProvider
from proofmatch_evals.stack import ExplainerFactory

__all__ = ["Capture", "CaptureLog", "CapturingExplainer", "capturing"]


@dataclass(slots=True)
class Capture:
    """One run's explanation: what went in, the model's draft and what was shown."""

    run_id: UUID
    offers: tuple[ExplainOffer, ...]
    drafted: Drafted
    #: ``None`` until the draft has been verified.
    outcome: ExplanationOutcome | None = None


class CaptureLog:
    """The captures of the runs made since the log was last cleared, oldest first."""

    def __init__(self) -> None:
        self._captures: list[Capture] = []

    def clear(self) -> None:
        self._captures.clear()

    def add(self, capture: Capture) -> None:
        self._captures.append(capture)

    @property
    def last(self) -> Capture | None:
        return self._captures[-1] if self._captures else None

    def of(self, drafted: Drafted) -> Capture | None:
        """The capture made for ``drafted``."""
        return next((item for item in self._captures if item.drafted is drafted), None)


class CapturingExplainer(Explainer):
    """The production explainer, noting each run's offers, draft and outcome in ``log``."""

    def __init__(
        self,
        llm: LLMProvider,
        passages: PassageSource,
        *,
        model: str,
        judge_model: str,
        log: CaptureLog,
    ) -> None:
        super().__init__(llm, passages, model=model, judge_model=judge_model)
        self._log = log

    async def draft(self, run_id: UUID, offers: Sequence[ExplainOffer]) -> Drafted:
        drafted = await super().draft(run_id, offers)
        self._log.add(Capture(run_id, tuple(offers), drafted))
        return drafted

    async def verify(self, run_id: UUID, drafted: Drafted) -> ExplanationOutcome:
        outcome = await super().verify(run_id, drafted)
        capture = self._log.of(drafted)
        if capture is not None:
            capture.outcome = outcome
        return outcome


def capturing(log: CaptureLog) -> ExplainerFactory:
    """The explainer factory of a stack whose explanations are noted in ``log``."""

    def make(
        llm: LLMProvider, passages: PassageSource, *, model: str, judge_model: str
    ) -> Explainer:
        return CapturingExplainer(llm, passages, model=model, judge_model=judge_model, log=log)

    return make
