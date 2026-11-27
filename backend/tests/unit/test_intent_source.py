"""Where a run's intent comes from: a posted intent never reaches the model."""

import uuid
from decimal import Decimal
from typing import Any

import pytest

from proofmatch.application.extraction import Extractor
from proofmatch.application.intent_source import RunIntentSource
from proofmatch.application.ports import (
    LLMUnavailable,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.redaction import redact
from tests.fakes import InMemoryRunRepository, ManualClock

pytestmark = pytest.mark.anyio

SESSION = uuid.uuid4()


class SpyProvider:
    def __init__(self, data: dict[str, Any] | Exception) -> None:
        self.requests: list[StructuredRequest] = []
        self._data = data

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.requests.append(request)
        if isinstance(self._data, Exception):
            raise self._data
        return StructuredResult(self._data, "spy", 1, 1, 1, "complete")


def field(value: str | None = None, evidence: str | None = None) -> dict[str, str | None]:
    return {"value": value, "evidence": evidence}


ANSWER: dict[str, Any] = {
    "amount": field("5000", "$5,000"),
    "purpose": field("medical", "dental"),
    "credit": field("fair", "fair"),
    "income": field("x", "$50,000 a year"),
    "employment": field(),
    "state": field("TX", "Austin"),
    "monthly_debt": field(),
    "preferred_term": field(),
    "max_monthly_payment": field(),
    "current_debt_apr": field(),
    "income_period": "annual",
}
MESSAGE = "I need $5,000 for dental work. Credit is fair. I earn $50,000 a year, near Austin."


async def new_run(
    repository: InMemoryRunRepository, *, message: str | None = None, intent: Intent | None = None
) -> uuid.UUID:
    redaction = None if message is None else redact(message)
    result = await repository.create_run(SESSION, "key-00001", "h" * 64, intent, redaction)
    return result.run.run_id


def source(repository: InMemoryRunRepository, provider: SpyProvider) -> RunIntentSource:
    return RunIntentSource(repository, Extractor(provider, model="spy"))


async def test_a_posted_intent_is_used_whole_and_the_model_is_never_called() -> None:
    repository = InMemoryRunRepository(ManualClock())
    posted = Intent(
        amount_cents=1_500_000,
        purpose=Purpose.MEDICAL,
        credit_band=CreditBand.GOOD,
        annual_income_cents=9_000_000,
        employment=Employment.RETIRED,
        state="CA",
        monthly_debt_cents=20_000,
        current_debt_apr=Decimal("19.9"),
    )
    provider = SpyProvider(ANSWER)

    resolution = await source(repository, provider).resolve(
        await new_run(repository, intent=posted)
    )

    assert resolution.source == "posted"
    assert resolution.draft.complete() == posted
    assert resolution.dropped == 0
    assert provider.requests == []


async def test_a_message_run_is_read_from_its_redacted_message() -> None:
    repository = InMemoryRunRepository(ManualClock())
    provider = SpyProvider(ANSWER)
    run_id = await new_run(repository, message=MESSAGE)

    resolution = await source(repository, provider).resolve(run_id)

    assert resolution.source == "extracted"
    assert resolution.dropped == 1
    assert resolution.degraded_reasons == ()
    assert resolution.draft == IntentDraft(
        amount_cents=500_000,
        purpose=Purpose.MEDICAL,
        credit_band=CreditBand.FAIR,
        annual_income_cents=5_000_000,
    )
    (request,) = provider.requests
    assert [b.text for b in request.untrusted] == [MESSAGE]
    assert request.run_id == run_id


async def test_the_model_sees_the_redacted_message_not_the_original() -> None:
    repository = InMemoryRunRepository(ManualClock())
    provider = SpyProvider(ANSWER)
    run_id = await new_run(repository, message="Email me at ann@example.com. I need $5,000.")

    await source(repository, provider).resolve(run_id)

    (request,) = provider.requests
    assert "ann@example.com" not in request.untrusted[0].text
    assert "[EMAIL]" in request.untrusted[0].text


async def test_an_unusable_model_means_guided_with_the_reason() -> None:
    repository = InMemoryRunRepository(ManualClock())
    provider = SpyProvider(LLMUnavailable("down", retryable=True))

    resolution = await source(repository, provider).resolve(
        await new_run(repository, message=MESSAGE)
    )

    assert resolution.source == "guided"
    assert resolution.draft == IntentDraft()
    assert resolution.degraded_reasons == ("model_unavailable",)


async def test_a_run_with_neither_intent_nor_message_is_guided_without_a_model_call() -> None:
    repository = InMemoryRunRepository(ManualClock())
    provider = SpyProvider(ANSWER)

    resolution = await source(repository, provider).resolve(await new_run(repository))

    assert resolution.source == "guided"
    assert resolution.draft == IntentDraft()
    assert resolution.degraded_reasons == ()
    assert provider.requests == []
