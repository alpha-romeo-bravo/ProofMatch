"""The stand-in intent source: a posted intent wins, a message run gets the labelled example."""

import uuid
from decimal import Decimal

import pytest

from proofmatch.adapters.stub_intent import STUB_INTENT, StubIntentSource
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from tests.fakes import InMemoryRunRepository, ManualClock

pytestmark = pytest.mark.anyio


async def test_a_message_run_gets_the_documented_example_intent() -> None:
    repository = InMemoryRunRepository(ManualClock())
    run = (await repository.create_run(uuid.uuid4(), "key-00001", "h" * 64)).run
    resolution = await StubIntentSource(repository).resolve(run.run_id)
    assert resolution.source == "stub"
    assert resolution.intent == STUB_INTENT
    documented = Intent(
        amount_cents=800_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.FAIR,
        annual_income_cents=4_800_000,
        employment=Employment.EMPLOYED,
        state="TX",
    )
    assert documented == STUB_INTENT


async def test_a_posted_intent_is_used_as_it_is() -> None:
    repository = InMemoryRunRepository(ManualClock())
    posted = Intent(
        amount_cents=1_500_000,
        purpose=Purpose.MEDICAL,
        credit_band=CreditBand.GOOD,
        annual_income_cents=9_000_000,
        employment=Employment.RETIRED,
        state="CA",
        current_debt_apr=Decimal("19.9"),
    )
    run = (await repository.create_run(uuid.uuid4(), "key-00001", "h" * 64, posted)).run
    resolution = await StubIntentSource(repository).resolve(run.run_id)
    assert resolution.source == "posted"
    assert resolution.intent == posted
