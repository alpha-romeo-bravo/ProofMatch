"""Answers and edits through the API against a real PostgreSQL: resume, replay, child runs."""

import asyncio
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from sqlalchemy import text

from proofmatch.adapters.db.run_repository import SqlRunRepository
from proofmatch.application.ports import (
    IdempotencyConflict,
    NewEvent,
    RunNotFound,
    RunRecords,
    StaleStatus,
)
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.run_state import RunStatus
from tests.integration.flow import (
    SETTLED,
    TERMINAL,
    Stack,
    events_of,
    released,
    scalar,
)

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

FULL = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair, I live in Texas."
)
NO_STATE = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair."
)
SIX_FIELDS = ["amount", "purpose", "credit_band", "annual_income", "employment", "state"]
ALL_ANSWERS: dict[str, Any] = {
    "amount": 800_000,
    "purpose": "debt_consolidation",
    "credit_band": "fair",
    "annual_income": 4_800_000,
    "employment": "employed",
    "state": "TX",
}
KEY = "answer-key-0001"


async def post_answers(
    client: httpx.AsyncClient, run_id: str, answers: dict[str, Any], key: str | None = KEY
) -> httpx.Response:
    headers = {} if key is None else {"Idempotency-Key": key}
    return await client.post(
        f"/v1/runs/{run_id}/answers", json={"answers": answers}, headers=headers
    )


async def snapshot_when(
    client: httpx.AsyncClient, run_id: str, stop_at: set[str]
) -> dict[str, Any]:
    async with asyncio.timeout(15):
        while True:
            snapshot: dict[str, Any] = (await client.get(f"/v1/runs/{run_id}")).json()
            if snapshot["status"] in stop_at:
                return snapshot
            await asyncio.sleep(0.02)


def statuses(snapshot: dict[str, Any]) -> list[str]:
    return [e["data"]["status"] for e in snapshot["events"] if e["type"] == "run.status"]


async def waiting_run_in(stack: Stack, client: httpx.AsyncClient, message: str) -> str:
    """Create a message run through ``client`` (so its session owns it) and wait for input."""
    created = await client.post(
        "/v1/runs", json={"message": message}, headers={"Idempotency-Key": "create-key-0001"}
    )
    run_id: str = created.json()["run_id"]
    await snapshot_when(client, run_id, SETTLED)
    await released(stack, run_id)
    return run_id


async def test_one_answer_resumes_the_same_run_to_offers_without_the_model(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, NO_STATE)
        assert len(stack.model.of("extract")) == 1

        response = await post_answers(client, run_id, {"state": "tx"})
        assert response.status_code == 202
        assert response.json() == {"run_id": run_id}
        snapshot = await snapshot_when(client, run_id, TERMINAL)

    assert snapshot["status"] == "COMPLETED"
    assert statuses(snapshot) == [
        "RECEIVED",
        "PARSING",
        "NEEDS_INPUT",
        "PARSING",
        "QUOTING",
        "RANKING",
        "EXPLAINING",
        "VERIFYING",
    ]
    first, second = events_of(snapshot, "intent.parsed")
    assert [c["field"] for c in first["fields"]] == [
        "amount",
        "purpose",
        "annual_income",
        "credit_band",
        "employment",
    ]
    assert {c["field"]: c["value"] for c in second["fields"]} == {
        "amount": "$8,000",
        "purpose": "Debt consolidation",
        "annual_income": "$48,000 per year",
        "credit_band": "Fair credit",
        "employment": "Employed",
        "state": "TX",
    }
    assert len(events_of(snapshot, "offers.ranked")[0]["offers"]) == 3
    assert len(stack.model.of("extract")) == 1
    assert await scalar(stack.engine, "SELECT intent->>'state' FROM runs") == "TX"
    assert await scalar(stack.engine, "SELECT count(*) FROM runs") == 1
    assert (
        await scalar(stack.engine, "SELECT count(*) FROM llm_calls WHERE purpose = 'extract'") == 1
    )


async def test_an_answer_given_the_moment_input_is_requested_is_not_lost(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs", json={"message": NO_STATE}, headers={"Idempotency-Key": "create-key-0001"}
        )
        run_id = created.json()["run_id"]
        await snapshot_when(client, run_id, {"NEEDS_INPUT"})

        # No wait for the first task to let go of the run.
        response = await post_answers(client, run_id, {"state": "TX"})
        snapshot = await snapshot_when(client, run_id, TERMINAL)

    assert response.status_code == 202
    assert snapshot["status"] == "COMPLETED"


async def test_the_same_key_twice_is_one_transition_and_one_stored_answer(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, NO_STATE)

        first = await post_answers(client, run_id, {"state": "TX"})
        again = await post_answers(client, run_id, {"state": "TX"})
        snapshot = await snapshot_when(client, run_id, TERMINAL)
        after = await post_answers(client, run_id, {"state": "TX"})

    assert (first.status_code, again.status_code, after.status_code) == (202, 200, 200)
    assert again.json() == first.json() == after.json() == {"run_id": run_id}
    assert statuses(snapshot).count("PARSING") == 2
    assert len(events_of(snapshot, "offers.ranked")) == 1
    assert await scalar(stack.engine, "SELECT count(*) FROM run_answers") == 1
    assert await scalar(stack.engine, "SELECT count(*) FROM runs") == 1


async def test_two_identical_submissions_at_once_make_one_transition(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, NO_STATE)

        responses = await asyncio.gather(
            *(post_answers(client, run_id, {"state": "TX"}) for _ in range(4))
        )
        snapshot = await snapshot_when(client, run_id, TERMINAL)

    assert sorted(r.status_code for r in responses) == [200, 200, 200, 202]
    assert statuses(snapshot).count("PARSING") == 2
    assert await scalar(stack.engine, "SELECT count(*) FROM run_answers") == 1


async def test_the_same_key_with_other_answers_is_refused(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, NO_STATE)
        await post_answers(client, run_id, {"state": "TX"})

        response = await post_answers(client, run_id, {"state": "CA"})

    assert response.status_code == 422
    assert response.json()["code"] == "idempotency_key_reused"
    assert await scalar(stack.engine, "SELECT count(*) FROM run_answers") == 1


async def test_a_run_that_is_quoting_answers_409_run_busy(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    repository = SqlRunRepository(stack.engine)
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs", json={"message": FULL}, headers={"Idempotency-Key": "create-key-0001"}
        )
        run_id = created.json()["run_id"]
        await snapshot_when(client, run_id, TERMINAL)
        # A run of the same session that is mid-flight with nobody working on it.
        session_id = await scalar(
            stack.engine, "SELECT session_id FROM runs WHERE id = :id", id=run_id
        )
        busy = (await repository.create_run(session_id, "busy-key-0001", "h" * 64)).run.run_id
        for current, target in (
            (RunStatus.RECEIVED, RunStatus.PARSING),
            (RunStatus.PARSING, RunStatus.QUOTING),
        ):
            await repository.apply(
                busy, current, target, [NewEvent("run.status", {"status": target.value})]
            )

        response = await post_answers(client, str(busy), {"state": "TX"})

    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "run_busy"
    assert body["title"] == "The run cannot take answers now"
    assert await scalar(stack.engine, "SELECT count(*) FROM run_answers") == 0


async def test_another_sessions_run_is_404(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as owner, stack.client() as stranger:
        run_id = await waiting_run_in(stack, owner, NO_STATE)

        response = await post_answers(stranger, run_id, {"state": "TX"})
        unknown = await post_answers(owner, str(uuid.uuid4()), {"state": "TX"})

    assert response.status_code == 404
    assert response.json()["code"] == "run_not_found"
    assert unknown.status_code == 404
    assert await scalar(stack.engine, "SELECT status FROM runs") == "NEEDS_INPUT"


async def test_a_missing_or_malformed_key_is_400_and_an_invalid_value_is_422(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, NO_STATE)

        missing = await post_answers(client, run_id, {"state": "TX"}, key=None)
        malformed = await post_answers(client, run_id, {"state": "TX"}, key="short")
        invalid = await post_answers(client, run_id, {"state": "ZZ"})

    assert missing.status_code == 400
    assert malformed.status_code == 400
    assert invalid.status_code == 422
    assert ["body", "answers", "state"] in [e["loc"] for e in invalid.json()["errors"]]
    assert await scalar(stack.engine, "SELECT status FROM runs") == "NEEDS_INPUT"


async def test_with_the_model_off_all_six_are_asked_and_the_reason_survives_to_the_end(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_faults='{"extract": "unavailable"}')
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, FULL)
        waiting = (await client.get(f"/v1/runs/{run_id}")).json()
        questions = events_of(waiting, "input.requested")[0]["questions"]
        assert [q["field"] for q in questions] == SIX_FIELDS

        response = await post_answers(client, run_id, ALL_ANSWERS)
        snapshot = await snapshot_when(client, run_id, TERMINAL)

    assert response.status_code == 202
    assert snapshot["status"] == "COMPLETED_DEGRADED"
    assert snapshot["degraded_reasons"] == ["model_unavailable"]
    assert events_of(snapshot, "run.completed")[0]["degraded_reasons"] == ["model_unavailable"]
    assert await scalar(stack.engine, "SELECT degraded_reasons FROM runs") == ["model_unavailable"]
    assert len(events_of(snapshot, "offers.ranked")[0]["offers"]) == 3
    assert len(stack.model.of("extract")) == 1  # the one attempt that found the model unavailable


async def test_a_partial_answer_asks_again_for_what_is_still_missing(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_faults='{"extract": "unavailable"}')
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, FULL)

        first = await post_answers(
            client, run_id, {"amount": 800_000, "purpose": "medical", "state": "TX"}
        )
        waiting = await snapshot_when(client, run_id, {"NEEDS_INPUT"})
        # The second wait is the one after the answer: wait for the new request for input.
        async with asyncio.timeout(10):
            while len(events_of(waiting, "input.requested")) < 2:
                await asyncio.sleep(0.02)
                waiting = (await client.get(f"/v1/runs/{run_id}")).json()
            await released(stack, run_id)
        second = await post_answers(
            client,
            run_id,
            {"credit_band": "good", "annual_income": 5_000_000, "employment": "retired"},
            key="answer-key-0002",
        )
        snapshot = await snapshot_when(client, run_id, TERMINAL)

    assert (first.status_code, second.status_code) == (202, 202)
    requests = events_of(waiting, "input.requested")
    assert [q["field"] for q in requests[1]["questions"]] == [
        "credit_band",
        "annual_income",
        "employment",
    ]
    assert await scalar(stack.engine, "SELECT degraded_reasons FROM runs") == ["model_unavailable"]
    assert snapshot["status"] == "COMPLETED_DEGRADED"
    assert snapshot["degraded_reasons"] == ["model_unavailable"]
    assert await scalar(stack.engine, "SELECT intent->>'purpose' FROM runs") == "medical"
    assert await scalar(stack.engine, "SELECT intent->>'employment' FROM runs") == "retired"
    assert await scalar(stack.engine, "SELECT count(*) FROM run_answers") == 2


async def test_an_edit_after_offers_starts_a_child_run_without_the_model(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs", json={"message": FULL}, headers={"Idempotency-Key": "create-key-0001"}
        )
        parent = created.json()["run_id"]
        parent_snapshot = await snapshot_when(client, parent, TERMINAL)
        assert parent_snapshot["status"] == "COMPLETED"
        assert parent_snapshot["parent_run_id"] is None
        assert len(stack.model.of("extract")) == 1

        response = await post_answers(client, parent, {"amount": 500_000, "state": "ca"})
        child = response.json()["run_id"]
        child_snapshot = await snapshot_when(client, child, TERMINAL)
        parent_after = (await client.get(f"/v1/runs/{parent}")).json()

    assert response.status_code == 202
    assert child != parent
    assert child_snapshot["parent_run_id"] == parent
    assert child_snapshot["status"] == "COMPLETED"
    assert statuses(child_snapshot)[:2] == ["RECEIVED", "PARSING"]
    chips = {
        c["field"]: c["value"] for c in events_of(child_snapshot, "intent.parsed")[0]["fields"]
    }
    assert (chips["amount"], chips["state"]) == ("$5,000", "CA")
    assert events_of(child_snapshot, "offers.ranked")
    assert parent_after == parent_snapshot
    assert len(stack.model.of("extract")) == 1
    assert (
        await scalar(
            stack.engine,
            "SELECT count(*) FROM runs c JOIN runs p ON c.parent_run_id = p.id "
            "WHERE c.session_id = p.session_id",
        )
        == 1
    )
    assert (
        await scalar(
            stack.engine, "SELECT intent->>'amount_cents' FROM runs WHERE id = :id", id=child
        )
        == "500000"
    )


async def test_the_same_edit_twice_gives_the_same_child(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs", json={"message": FULL}, headers={"Idempotency-Key": "create-key-0001"}
        )
        parent = created.json()["run_id"]
        await snapshot_when(client, parent, TERMINAL)

        first = await post_answers(client, parent, {"state": "CA"})
        again = await post_answers(client, parent, {"state": "CA"})
        await snapshot_when(client, first.json()["run_id"], TERMINAL)

    assert (first.status_code, again.status_code) == (202, 200)
    assert again.json() == first.json()
    assert await scalar(stack.engine, "SELECT count(*) FROM runs") == 2
    assert await scalar(stack.engine, "SELECT count(*) FROM run_answers") == 1


async def test_an_edit_that_leaves_no_match_still_makes_a_child_run(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs", json={"message": FULL}, headers={"Idempotency-Key": "create-key-0001"}
        )
        parent = created.json()["run_id"]
        await snapshot_when(client, parent, TERMINAL)

        response = await post_answers(client, parent, {"amount": 90_000_000})
        child = await snapshot_when(client, response.json()["run_id"], TERMINAL)

    assert response.status_code == 202
    assert child["parent_run_id"] == parent
    assert events_of(child, "run.completed")[0].get("no_match") is not None


async def test_a_failed_run_cannot_take_answers(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack()
    repository = SqlRunRepository(stack.engine)
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs", json={"message": FULL}, headers={"Idempotency-Key": "create-key-0001"}
        )
        await snapshot_when(client, created.json()["run_id"], TERMINAL)
        session_id = await scalar(stack.engine, "SELECT session_id FROM runs")
        failed = (await repository.create_run(session_id, "failed-key-01", "h" * 64)).run.run_id
        await repository.apply(
            failed,
            RunStatus.RECEIVED,
            RunStatus.FAILED,
            [NewEvent("run.failed", {"code": "internal_error", "retryable": True})],
            error_code="internal_error",
        )

        response = await post_answers(client, str(failed), {"state": "TX"})

    assert response.status_code == 409
    assert response.json()["code"] == "run_busy"


async def test_the_answers_table_holds_no_answer_values(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, NO_STATE)
        await post_answers(client, run_id, {"state": "TX"})
        await snapshot_when(client, run_id, TERMINAL)

    columns = await scalar(
        stack.engine,
        "SELECT array_agg(column_name::text ORDER BY column_name) FROM information_schema.columns "
        "WHERE table_name = 'run_answers'",
    )
    assert columns == ["created_at", "idempotency_key", "request_hash", "result_run_id", "run_id"]
    assert await scalar(stack.engine, "SELECT request_hash FROM run_answers") != "TX"


async def test_deleting_a_run_deletes_its_answer_rows(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await waiting_run_in(stack, client, NO_STATE)
        await post_answers(client, run_id, {"state": "TX"})
        await snapshot_when(client, run_id, TERMINAL)

    async with stack.engine.begin() as connection:
        await connection.execute(text("DELETE FROM runs"))
    assert await scalar(stack.engine, "SELECT count(*) FROM run_answers") == 0


# --- the repository on its own ---------------------------------------------------------------


async def make_waiting(stack: Stack) -> tuple[SqlRunRepository, uuid.UUID, uuid.UUID, int]:
    """A run in NEEDS_INPUT created straight through the repository: (repo, session, run, seq)."""
    repository = SqlRunRepository(stack.engine)
    session_id = uuid.uuid4()
    await repository.ensure_session(session_id)
    run_id = (await repository.create_run(session_id, "create-key-01", "h" * 64)).run.run_id
    await repository.apply(
        run_id,
        RunStatus.RECEIVED,
        RunStatus.PARSING,
        [NewEvent("run.status", {"status": "PARSING"})],
    )
    await repository.apply(
        run_id,
        RunStatus.PARSING,
        RunStatus.NEEDS_INPUT,
        [NewEvent("run.status", {"status": "NEEDS_INPUT"})],
        degraded_reasons=("model_unavailable",),
        records=RunRecords(partial_intent=IntentDraft(amount_cents=800_000)),
    )
    basis = await repository.answer_basis(session_id, run_id)
    assert basis is not None
    return repository, session_id, run_id, basis.last_seq


async def test_the_basis_is_one_read_of_status_version_and_intent(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    repository, session_id, run_id, seq = await make_waiting(stack)

    basis = await repository.answer_basis(session_id, run_id)

    assert basis is not None
    assert (basis.status, basis.last_seq, basis.intent) == (RunStatus.NEEDS_INPUT, 3, None)
    assert basis.partial_intent == IntentDraft(amount_cents=800_000)
    assert seq == 3
    assert await repository.answer_basis(uuid.uuid4(), run_id) is None
    assert await repository.answer_basis(session_id, uuid.uuid4()) is None
    assert await repository.waiting_state(run_id) == (
        IntentDraft(amount_cents=800_000),
        ("model_unavailable",),
    )
    with pytest.raises(RunNotFound):
        await repository.waiting_state(uuid.uuid4())


async def test_a_stale_version_or_status_is_refused_and_changes_nothing(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    repository, _, run_id, seq = await make_waiting(stack)

    with pytest.raises(StaleStatus):
        await repository.resume_with_answers(
            run_id, KEY, "a" * 64, seq - 1, IntentDraft(state="TX")
        )
    with pytest.raises(StaleStatus):
        await repository.resume_with_answers(
            run_id, KEY, "a" * 64, seq + 1, IntentDraft(state="TX")
        )
    assert await scalar(stack.engine, "SELECT status FROM runs") == "NEEDS_INPUT"
    assert await scalar(stack.engine, "SELECT count(*) FROM run_answers") == 0
    assert await scalar(stack.engine, "SELECT count(*) FROM run_events") == seq

    result = await repository.resume_with_answers(
        run_id, KEY, "a" * 64, seq, IntentDraft(amount_cents=1, state="TX")
    )
    assert result == (run_id, True)
    assert await scalar(stack.engine, "SELECT partial_intent->>'state' FROM runs") == "TX"
    assert await scalar(stack.engine, "SELECT status FROM runs") == "PARSING"
    # The key is remembered before anything else is looked at.
    assert await repository.resume_with_answers(
        run_id, KEY, "a" * 64, seq, IntentDraft(state="TX")
    ) == (run_id, False)
    with pytest.raises(IdempotencyConflict):
        await repository.resume_with_answers(run_id, KEY, "b" * 64, seq, IntentDraft(state="TX"))
    with pytest.raises(StaleStatus):
        await repository.resume_with_answers(
            run_id, "other-key-001", "c" * 64, seq + 1, IntentDraft(state="TX")
        )
    assert await repository.answer_replay(run_id, KEY, "a" * 64) == run_id
    assert await repository.answer_replay(run_id, "unused-key-01", "a" * 64) is None
    with pytest.raises(IdempotencyConflict):
        await repository.answer_replay(run_id, KEY, "b" * 64)


async def test_a_child_run_is_refused_for_a_run_that_is_not_finished(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    repository, session_id, run_id, seq = await make_waiting(stack)
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs", json={"message": FULL}, headers={"Idempotency-Key": "create-key-0001"}
        )
        finished = uuid.UUID(created.json()["run_id"])
        await snapshot_when(client, str(finished), TERMINAL)
    other_session = await scalar(
        stack.engine, "SELECT session_id FROM runs WHERE id = :id", id=finished
    )
    basis = await repository.answer_basis(other_session, finished)
    assert basis is not None and basis.intent is not None

    with pytest.raises(StaleStatus):
        await repository.create_child_run(
            run_id, session_id, KEY, "a" * 64, "b" * 64, seq, basis.intent
        )
    with pytest.raises(StaleStatus):
        await repository.create_child_run(
            finished, other_session, KEY, "a" * 64, "b" * 64, basis.last_seq + 1, basis.intent
        )
    with pytest.raises(RunNotFound):
        await repository.create_child_run(
            finished, session_id, KEY, "a" * 64, "b" * 64, basis.last_seq, basis.intent
        )
    assert await scalar(stack.engine, "SELECT count(*) FROM runs") == 2


async def test_apply_adds_degraded_reasons_to_the_stored_ones(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    repository, _, run_id, _ = await make_waiting(stack)
    await repository.apply(
        run_id,
        RunStatus.NEEDS_INPUT,
        RunStatus.PARSING,
        [NewEvent("run.status", {"status": "PARSING"})],
    )
    assert await scalar(stack.engine, "SELECT degraded_reasons FROM runs") == ["model_unavailable"]

    await repository.apply(
        run_id,
        RunStatus.PARSING,
        RunStatus.QUOTING,
        [NewEvent("run.status", {"status": "QUOTING"})],
        degraded_reasons=("partner_unavailable", "model_unavailable"),
    )

    assert await scalar(stack.engine, "SELECT degraded_reasons FROM runs") == [
        "model_unavailable",
        "partner_unavailable",
    ]


async def test_a_run_started_by_an_edit_is_an_ordinary_structured_run(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs", json={"message": FULL}, headers={"Idempotency-Key": "create-key-0001"}
        )
        parent = created.json()["run_id"]
        await snapshot_when(client, parent, TERMINAL)
        response = await post_answers(client, parent, {"state": "CA"}, key="edit-key-00001")
        child = response.json()["run_id"]
        await snapshot_when(client, child, TERMINAL)

    assert (
        await scalar(stack.engine, "SELECT idempotency_key FROM runs WHERE id = :id", id=child)
        == "edit-key-00001"
    )
    assert await scalar(
        stack.engine, "SELECT redacted_message IS NULL FROM runs WHERE id = :id", id=child
    )
