"""Creating a run from a structured intent: hashing and the one-of rule."""

import dataclasses
import uuid
from decimal import Decimal

import pytest

from proofmatch.application.runs import (
    InvalidRunRequest,
    RunService,
    compute_intent_hash,
    compute_request_hash,
)
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from tests.conftest import VALID_SECRET
from tests.fakes import InMemoryRunRepository, ManualClock, RecordingBus, RecordingExecutor

INTENT = Intent(
    amount_cents=800_000,
    purpose=Purpose.DEBT_CONSOLIDATION,
    credit_band=CreditBand.FAIR,
    annual_income_cents=4_800_000,
    employment=Employment.EMPLOYED,
    state="TX",
)


def test_intent_hash_covers_the_canonical_intent_and_the_secret() -> None:
    base = compute_intent_hash(VALID_SECRET, INTENT)
    assert base == compute_intent_hash(VALID_SECRET, dataclasses.replace(INTENT))
    assert base != compute_intent_hash(VALID_SECRET, dataclasses.replace(INTENT, amount_cents=1))
    assert base != compute_intent_hash("o" * 32, INTENT)


def test_intent_hash_differs_from_a_message_hash() -> None:
    assert compute_intent_hash(VALID_SECRET, INTENT) != compute_request_hash(VALID_SECRET, "x")


def test_equal_decimals_hash_alike() -> None:
    one = dataclasses.replace(INTENT, current_debt_apr=Decimal("6.0"))
    two = dataclasses.replace(INTENT, current_debt_apr=Decimal("6.00"))
    assert compute_intent_hash(VALID_SECRET, one) == compute_intent_hash(VALID_SECRET, two)


def _service() -> tuple[RunService, InMemoryRunRepository, RecordingExecutor]:
    repository = InMemoryRunRepository(ManualClock())
    executor = RecordingExecutor()
    return RunService(repository, VALID_SECRET, executor, RecordingBus()), repository, executor


@pytest.mark.anyio
async def test_create_stores_a_posted_intent_and_starts_the_run_once() -> None:
    service, repository, executor = _service()
    session_id = uuid.uuid4()
    created = await service.create(session_id, "idem-key-01", intent=INTENT)
    assert created.created
    assert await repository.stored_intent(created.run.run_id) == INTENT
    assert executor.submitted == [created.run.run_id]
    replay = await service.create(session_id, "idem-key-01", intent=INTENT)
    assert not replay.created
    assert executor.submitted == [created.run.run_id]


@pytest.mark.anyio
async def test_create_needs_exactly_one_of_message_and_intent() -> None:
    service, _, executor = _service()
    with pytest.raises(InvalidRunRequest):
        await service.create(uuid.uuid4(), "idem-key-01")
    with pytest.raises(InvalidRunRequest):
        await service.create(uuid.uuid4(), "idem-key-01", "hello", intent=INTENT)
    assert executor.submitted == []
