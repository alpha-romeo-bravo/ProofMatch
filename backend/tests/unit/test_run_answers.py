"""Answering a waiting run and editing a finished one: hashing, rules and the service."""

import hashlib
import hmac
import itertools
import json
import uuid
from decimal import Decimal

import pytest

from proofmatch.application.ports import (
    AnswerBasis,
    IdempotencyConflict,
    NewEvent,
    RunNotFound,
    RunRecords,
    StaleStatus,
)
from proofmatch.application.runs import (
    AnswerResult,
    IdempotencyKeyInvalid,
    IdempotencyKeyMissing,
    RunBusy,
    RunService,
    compute_answers_hash,
    compute_intent_hash,
    compute_request_hash,
)
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose, intent_to_plain
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.run_state import RunStatus
from tests.conftest import VALID_SECRET
from tests.fakes import InMemoryRunRepository, ManualClock, RecordingBus, RecordingExecutor

pytestmark = pytest.mark.anyio

SESSION = uuid.uuid4()
KEY = "answer-key-01"
KNOWN = IntentDraft(
    amount_cents=800_000,
    purpose=Purpose.DEBT_CONSOLIDATION,
    credit_band=CreditBand.FAIR,
    annual_income_cents=4_800_000,
    employment=Employment.EMPLOYED,
)
FINISHED = Intent(
    amount_cents=800_000,
    purpose=Purpose.DEBT_CONSOLIDATION,
    credit_band=CreditBand.FAIR,
    annual_income_cents=4_800_000,
    employment=Employment.EMPLOYED,
    state="TX",
)


class Harness:
    def __init__(self) -> None:
        self.repository = InMemoryRunRepository(ManualClock())
        self.executor = RecordingExecutor()
        self.service = RunService(self.repository, VALID_SECRET, self.executor, RecordingBus())

    async def waiting_run(
        self, draft: IntentDraft = KNOWN, *, reasons: tuple[str, ...] = ()
    ) -> uuid.UUID:
        run_id = (await self.repository.create_run(SESSION, "create-key-1", "h" * 64)).run.run_id
        await self.move(run_id, RunStatus.RECEIVED, RunStatus.PARSING)
        await self.move(
            run_id,
            RunStatus.PARSING,
            RunStatus.NEEDS_INPUT,
            degraded_reasons=reasons,
            records=RunRecords(partial_intent=draft),
        )
        return run_id

    async def finished_run(
        self, status: RunStatus = RunStatus.COMPLETED, intent: Intent = FINISHED
    ) -> uuid.UUID:
        run_id = (
            await self.repository.create_run(SESSION, "create-key-2", "h" * 64, intent)
        ).run.run_id
        await self.move(run_id, RunStatus.RECEIVED, RunStatus.PARSING)
        await self.move(run_id, RunStatus.PARSING, RunStatus.QUOTING)
        await self.move(run_id, RunStatus.QUOTING, status)
        return run_id

    async def move(
        self,
        run_id: uuid.UUID,
        expected: RunStatus,
        target: RunStatus,
        **options: object,
    ) -> None:
        event = NewEvent("run.status", {"status": target.value})
        await self.repository.apply(run_id, expected, target, [event], **options)  # type: ignore[arg-type]

    async def answer(
        self, run_id: uuid.UUID, answers: IntentDraft, key: str = KEY, session: uuid.UUID = SESSION
    ) -> AnswerResult:
        return await self.service.answer(session, run_id, key, answers)


def test_the_answers_hash_is_a_keyed_hash_of_the_answers_and_the_run() -> None:
    run_id = uuid.uuid4()
    answers = IntentDraft(state="TX", current_debt_apr=Decimal("19.50"))
    canonical = json.dumps(
        {"answers": answers.to_plain(), "run_id": str(run_id)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    expected = hmac.new(
        VALID_SECRET.encode(), b"proofmatch:request-hash:v1\x00" + canonical, hashlib.sha256
    ).hexdigest()

    assert compute_answers_hash(VALID_SECRET, run_id, answers) == expected


def test_the_answers_hash_depends_on_the_answers_the_run_and_the_secret() -> None:
    run_id = uuid.uuid4()
    base = compute_answers_hash(VALID_SECRET, run_id, IntentDraft(state="TX"))
    assert base == compute_answers_hash(VALID_SECRET, run_id, IntentDraft(state="tx"))
    assert base != compute_answers_hash(VALID_SECRET, run_id, IntentDraft(state="CA"))
    assert base != compute_answers_hash(VALID_SECRET, uuid.uuid4(), IntentDraft(state="TX"))
    assert base != compute_answers_hash("o" * 32, run_id, IntentDraft(state="TX"))


def test_an_answers_hash_can_never_equal_a_run_creation_hash() -> None:
    plain = intent_to_plain(FINISHED)
    hashed = compute_answers_hash(VALID_SECRET, uuid.uuid4(), IntentDraft.from_plain(plain))
    assert hashed != compute_intent_hash(VALID_SECRET, FINISHED)
    assert hashed != compute_request_hash(VALID_SECRET, "x")


async def test_answers_resume_the_waiting_run_with_the_merged_intent() -> None:
    harness = Harness()
    run_id = await harness.waiting_run()

    result = await harness.answer(run_id, IntentDraft(state="tx"))

    assert result == AnswerResult(run_id, created=True, outcome="resumed")
    assert harness.repository.status_of(run_id) is RunStatus.PARSING
    assert harness.repository.partial_intent_of(run_id) == IntentDraft(
        amount_cents=800_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.FAIR,
        annual_income_cents=4_800_000,
        employment=Employment.EMPLOYED,
        state="TX",
    )
    assert harness.repository.events_of(run_id)[-1].data == {"status": "PARSING"}
    assert harness.executor.submitted == [run_id]


async def test_an_answer_replaces_what_was_read_before() -> None:
    harness = Harness()
    run_id = await harness.waiting_run()

    await harness.answer(run_id, IntentDraft(purpose=Purpose.MEDICAL, state="CA"))

    stored = harness.repository.partial_intent_of(run_id)
    assert stored is not None
    assert (stored.purpose, stored.state, stored.amount_cents) == (Purpose.MEDICAL, "CA", 800_000)


async def test_the_same_key_and_answers_again_is_a_replay_that_starts_nothing() -> None:
    harness = Harness()
    run_id = await harness.waiting_run()
    await harness.answer(run_id, IntentDraft(state="TX"))
    events = len(harness.repository.events_of(run_id))

    again = await harness.answer(run_id, IntentDraft(state="TX"))

    assert again == AnswerResult(run_id, created=False, outcome="replay")
    assert len(harness.repository.events_of(run_id)) == events
    assert harness.executor.submitted == [run_id]


async def test_a_replay_is_answered_even_after_the_run_moved_on() -> None:
    harness = Harness()
    run_id = await harness.waiting_run()
    await harness.answer(run_id, IntentDraft(state="TX"))
    await harness.move(run_id, RunStatus.PARSING, RunStatus.QUOTING)

    again = await harness.answer(run_id, IntentDraft(state="TX"))

    assert again.created is False and again.run_id == run_id
    assert harness.repository.status_of(run_id) is RunStatus.QUOTING


async def test_the_same_key_with_other_answers_is_refused() -> None:
    harness = Harness()
    run_id = await harness.waiting_run()
    await harness.answer(run_id, IntentDraft(state="TX"))

    with pytest.raises(IdempotencyConflict):
        await harness.answer(run_id, IntentDraft(state="CA"))
    assert harness.executor.submitted == [run_id]


@pytest.mark.parametrize("steps", [0, 1, 2, 3])
async def test_a_run_that_is_working_cannot_take_answers(steps: int) -> None:
    harness = Harness()
    run_id = (await harness.repository.create_run(SESSION, "create-key-1", "h" * 64)).run.run_id
    path = [RunStatus.RECEIVED, RunStatus.PARSING, RunStatus.QUOTING, RunStatus.RANKING]
    for previous, step in itertools.pairwise(path[: steps + 1]):
        await harness.move(run_id, previous, step)

    with pytest.raises(RunBusy):
        await harness.answer(run_id, IntentDraft(state="TX"))
    assert harness.executor.submitted == []


@pytest.mark.parametrize("status", [RunStatus.FAILED, RunStatus.CANCELLED])
async def test_a_failed_or_cancelled_run_cannot_take_answers(status: RunStatus) -> None:
    harness = Harness()
    run_id = await harness.waiting_run()
    await harness.move(run_id, RunStatus.NEEDS_INPUT, status)

    with pytest.raises(RunBusy):
        await harness.answer(run_id, IntentDraft(state="TX"))
    assert harness.executor.submitted == []


async def test_another_sessions_run_and_an_unknown_run_are_not_found() -> None:
    harness = Harness()
    run_id = await harness.waiting_run()

    with pytest.raises(RunNotFound):
        await harness.answer(run_id, IntentDraft(state="TX"), session=uuid.uuid4())
    with pytest.raises(RunNotFound):
        await harness.answer(uuid.uuid4(), IntentDraft(state="TX"))
    assert harness.repository.status_of(run_id) is RunStatus.NEEDS_INPUT


async def test_the_idempotency_key_is_checked_first() -> None:
    harness = Harness()
    run_id = await harness.waiting_run()

    with pytest.raises(IdempotencyKeyMissing):
        await harness.service.answer(SESSION, run_id, None, IntentDraft(state="TX"))
    with pytest.raises(IdempotencyKeyInvalid):
        await harness.service.answer(SESSION, run_id, "short", IntentDraft(state="TX"))


async def test_a_run_that_changed_after_it_was_read_is_busy() -> None:
    class Racing(InMemoryRunRepository):
        async def answer_basis(
            self, session_id: uuid.UUID, run_id: uuid.UUID
        ) -> AnswerBasis | None:
            basis = await super().answer_basis(session_id, run_id)
            # Anything that touches the run after it was read changes its version.
            await self.append_events(
                run_id, RunStatus.NEEDS_INPUT, [NewEvent("run.status", {"status": "NEEDS_INPUT"})]
            )
            return basis

    harness = Harness()
    harness.repository = Racing(ManualClock())
    harness.service = RunService(harness.repository, VALID_SECRET, harness.executor, RecordingBus())
    run_id = await harness.waiting_run()

    with pytest.raises(RunBusy):
        await harness.answer(run_id, IntentDraft(state="TX"))
    assert harness.repository.status_of(run_id) is RunStatus.NEEDS_INPUT
    assert harness.executor.submitted == []


@pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.COMPLETED_DEGRADED])
async def test_an_edit_after_offers_starts_a_child_run_from_the_merged_intent(
    status: RunStatus,
) -> None:
    harness = Harness()
    parent = await harness.finished_run(status)

    result = await harness.answer(parent, IntentDraft(amount_cents=500_000, state="ca"))

    assert result.created and result.outcome == "child"
    assert result.run_id != parent
    child = result.run_id
    assert harness.executor.submitted == [child]
    assert harness.repository.status_of(child) is RunStatus.RECEIVED
    assert [e.data for e in harness.repository.events_of(child)] == [{"status": "RECEIVED"}]
    stored = await harness.repository.stored_intent(child)
    assert stored == Intent(
        amount_cents=500_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.FAIR,
        annual_income_cents=4_800_000,
        employment=Employment.EMPLOYED,
        state="CA",
    )
    assert harness.repository.status_of(parent) is status
    snapshot = await harness.repository.get_run(SESSION, child)
    assert snapshot is not None and snapshot.parent_run_id == parent
    parent_snapshot = await harness.repository.get_run(SESSION, parent)
    assert parent_snapshot is not None and parent_snapshot.parent_run_id is None
    assert stored is not None
    assert harness.repository.request_hash_of(SESSION, KEY) == compute_intent_hash(
        VALID_SECRET, stored
    )


async def test_the_same_edit_twice_gives_the_same_child() -> None:
    harness = Harness()
    parent = await harness.finished_run()
    first = await harness.answer(parent, IntentDraft(state="CA"))

    again = await harness.answer(parent, IntentDraft(state="CA"))

    assert again == AnswerResult(first.run_id, created=False, outcome="replay")
    assert harness.executor.submitted == [first.run_id]


async def test_an_edit_key_that_another_run_of_the_session_used_is_refused() -> None:
    harness = Harness()
    parent = await harness.finished_run()
    await harness.repository.create_run(SESSION, KEY, "h" * 64, FINISHED)

    with pytest.raises(IdempotencyConflict):
        await harness.answer(parent, IntentDraft(state="CA"))
    assert harness.executor.submitted == []


async def test_a_finished_run_without_a_stored_intent_cannot_be_edited() -> None:
    harness = Harness()
    parent = (await harness.repository.create_run(SESSION, "create-key-3", "h" * 64)).run.run_id
    await harness.move(parent, RunStatus.RECEIVED, RunStatus.PARSING)
    await harness.move(parent, RunStatus.PARSING, RunStatus.QUOTING)
    await harness.move(parent, RunStatus.QUOTING, RunStatus.COMPLETED)

    with pytest.raises(RunBusy):
        await harness.answer(parent, IntentDraft(state="CA"))


async def test_the_repository_refuses_a_stale_version() -> None:
    harness = Harness()
    run_id = await harness.waiting_run()
    seq = len(harness.repository.events_of(run_id))

    with pytest.raises(StaleStatus):
        await harness.repository.resume_with_answers(
            run_id, KEY, "a" * 64, seq - 1, IntentDraft(state="TX")
        )
    assert harness.repository.status_of(run_id) is RunStatus.NEEDS_INPUT
    finished = await harness.finished_run()
    with pytest.raises(StaleStatus):
        await harness.repository.create_child_run(
            finished, SESSION, KEY, "a" * 64, "b" * 64, 1, FINISHED
        )
