"""Follow-up questions through the API against a real PostgreSQL, with the fake model."""

import asyncio
import json
import re
import uuid
from collections.abc import Callable, Mapping
from typing import Any

import httpx
import pytest
from sqlalchemy import text

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.adapters.llm.fake_explain import explain_responder, judge_responder
from proofmatch.adapters.llm.fake_extract import extract_responder
from proofmatch.adapters.llm.fake_followup import followup_responder
from proofmatch.application.ports import StructuredRequest, StructuredResult
from proofmatch.application.questions import compute_question_hash
from proofmatch.domain.followup import DECLINE_NOT_FOUND, DECLINE_UNVERIFIED
from proofmatch.seed.documents import TAG_INJECTION
from proofmatch.seed.generator import generate_catalog
from tests.conftest import VALID_SECRET, LogCapture
from tests.integration.example import BANNED
from tests.integration.flow import SETTLED, TERMINAL, Stack, events_of, released, scalar

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

POSTED: dict[str, object] = {
    "amount_cents": 800_000,
    "purpose": "debt_consolidation",
    "credit_band": "fair",
    "annual_income_cents": 4_800_000,
    "employment": "employed",
    "state": "TX",
}
NO_STATE_MESSAGE = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair."
)
FIRST_ASK = "ask-0001"
PENALTY = "Is there a penalty for paying the loan off early?"
EXTRA = "What if I paid $200 more each month?"
PHONE = "415-555-0134"


async def finished_run(client: httpx.AsyncClient, body: dict[str, object] | None = None) -> str:
    """Create a run through ``client`` (so its session owns it) and wait until it finished."""
    created = await client.post(
        "/v1/runs",
        json={"intent": body or POSTED},
        headers={"Idempotency-Key": f"run-{uuid.uuid4().hex}"},
    )
    assert created.status_code == 202
    run_id: str = created.json()["run_id"]
    async with asyncio.timeout(15):
        while True:
            snapshot = (await client.get(f"/v1/runs/{run_id}")).json()
            if snapshot["status"] in TERMINAL:
                return run_id
            await asyncio.sleep(0.02)


async def ask(
    client: httpx.AsyncClient,
    run_id: str,
    question: str,
    key: str | None = FIRST_ASK,
) -> httpx.Response:
    headers = {} if key is None else {"Idempotency-Key": key}
    return await client.post(
        f"/v1/runs/{run_id}/questions", json={"question": question}, headers=headers
    )


def shown_claims(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Every claim of an answer, offer by offer."""
    return [claim for group in body["offers"] for claim in group["claims"]]


async def rows(stack: Stack, sql: str, **params: Any) -> list[Any]:
    async with stack.engine.connect() as connection:
        return list((await connection.execute(text(sql), params)).all())


async def execute(stack: Stack, sql: str, **params: Any) -> None:
    async with stack.engine.begin() as connection:
        await connection.execute(text(sql), params)


async def put_follow_up(
    stack: Stack,
    run_id: str,
    *,
    key: str,
    status: str = "not_found",
    age_s: float = 0,
    question: str = "an earlier question",
    request_hash: str = "h" * 64,
) -> None:
    """Insert a follow-up row as an earlier request would have left it."""
    pending = status == "pending"
    await execute(
        stack,
        "INSERT INTO follow_ups (run_id, idempotency_key, request_hash, question_redacted, "
        "redaction_summary, status, answer, tool_trace, prompt_version, created_at, completed_at) "
        "VALUES (:run, :key, :hash, :question, '{}'::jsonb, :status, "
        'CASE WHEN :pending THEN NULL ELSE \'{"claims": [], "removed": 0}\'::jsonb END, '
        "CASE WHEN :pending THEN NULL ELSE '[]'::jsonb END, 'test', "
        "now() - make_interval(secs => :age), "
        "CASE WHEN :pending THEN NULL ELSE now() END)",
        run=run_id,
        key=key,
        hash=request_hash,
        question=question,
        status=status,
        pending=pending,
        age=age_s,
    )


# -- the answer ---------------------------------------------------------------------------


async def test_a_question_about_a_term_is_answered_with_a_claim_and_its_passage(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        before = (await client.get(f"/v1/runs/{run_id}")).json()

        response = await ask(client, run_id, PENALTY)

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "answered"
        assert body["message"] is None
        assert body["question"] == PENALTY
        assert body["redaction"] == []
        assert body["removed"] == 0
        assert body["offers"]
        assert all(group["claims"] for group in body["offers"])
        terms = [c for c in shown_claims(body) if c["kind"] == "term"]
        assert terms
        for claim in terms:
            evidence = await client.get(f"/v1/runs/{run_id}/claims/{claim['claim_id']}/evidence")
            assert evidence.status_code == 200
            passage = evidence.json()
            assert passage["kind"] == "passage"
            span = passage["content"][passage["evidence_start"] : passage["evidence_end"]]
            assert " ".join(span.split()) == " ".join(claim["text"].split())
        # The run's own explanation is untouched by the question.
        after = (await client.get(f"/v1/runs/{run_id}")).json()
        assert after == before

    stored = await rows(
        stack,
        "SELECT status, reason, question_redacted, tool_trace, prompt_version, completed_at, "
        "answer FROM follow_ups WHERE run_id = :id",
        id=run_id,
    )
    assert len(stored) == 1
    assert stored[0].status == "answered"
    assert stored[0].reason is None
    assert stored[0].question_redacted == PENALTY
    assert stored[0].completed_at is not None
    assert [
        (group["quote_id"], [c["claim_id"] for c in group["claims"]])
        for group in stored[0].answer["offers"]
    ] == [(group["quote_id"], [c["claim_id"] for c in group["claims"]]) for group in body["offers"]]
    assert stored[0].answer["removed"] == 0
    assert stored[0].tool_trace
    for entry in stored[0].tool_trace:
        assert set(entry) == {"tool", "offer", "ok", "hits"}
    assert stored[0].prompt_version.startswith("followup.")


async def test_a_follow_up_claim_is_stored_with_the_run_and_the_explanation_claims_stay(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        explained = await scalar(
            stack.engine,
            "SELECT count(*) FROM claims WHERE run_id = :id AND follow_up_id IS NULL",
            id=run_id,
        )
        assert explained > 0

        body = (await ask(client, run_id, PENALTY)).json()

    mine = await rows(
        stack,
        "SELECT c.id, c.verdict, c.text, c.follow_up_id, f.id AS fid FROM claims c "
        "JOIN follow_ups f ON f.id = c.follow_up_id WHERE c.run_id = :id",
        id=run_id,
    )
    assert {str(r.id) for r in mine if r.verdict == "verified"} == {
        c["claim_id"] for c in shown_claims(body)
    }
    assert all(r.follow_up_id == r.fid for r in mine)
    assert (
        await scalar(
            stack.engine,
            "SELECT count(*) FROM claims WHERE run_id = :id AND follow_up_id IS NULL",
            id=run_id,
        )
        == explained
    )


async def test_a_payment_question_is_answered_with_a_simulation_and_its_figures(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)

        response = await ask(client, run_id, EXTRA)

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "answered"
        simulated = [c for c in shown_claims(body) if c["field_ref"] == "simulation"]
        assert len(simulated) == 1
        evidence = await client.get(f"/v1/runs/{run_id}/claims/{simulated[0]['claim_id']}/evidence")

    assert evidence.status_code == 200
    shown = evidence.json()
    stored = (
        await rows(
            stack, "SELECT simulation FROM claims WHERE id = :id", id=simulated[0]["claim_id"]
        )
    )[0].simulation
    assert shown == {
        "kind": "simulation",
        "term_months": stored["term_months"],
        "extra_monthly_text": "$200.00",
        "monthly_payment_text": shown["monthly_payment_text"],
        "months_to_payoff": stored["months_to_payoff"],
        "total_interest_text": shown["total_interest_text"],
    }
    assert re.fullmatch(r"\$[\d,]+\.\d{2}", shown["monthly_payment_text"])
    cents = stored["total_interest_cents"]
    assert shown["total_interest_text"] == f"${cents // 100:,}.{cents % 100:02d}"
    assert shown["total_interest_text"] in simulated[0]["text"]
    assert all(isinstance(value, int | bool) for value in stored.values())


async def test_a_question_the_documents_do_not_answer_gets_the_fixed_decline(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)

        response = await ask(client, run_id, "Who founded the company?")

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "not_found"
    assert body["message"] == DECLINE_NOT_FOUND
    assert body["offers"] == []


async def test_a_model_that_is_off_gives_an_unverified_answer_not_an_error(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_faults='{"followup": "unavailable"}')
    async with stack.client() as client:
        run_id = await finished_run(client)

        response = await ask(client, run_id, PENALTY)

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "unverified"
    assert body["message"] == DECLINE_UNVERIFIED
    assert body["offers"] == []
    stored = await rows(
        stack, "SELECT status, reason FROM follow_ups WHERE run_id = :id", id=run_id
    )
    assert [(r.status, r.reason) for r in stored] == [("unverified", "model_unavailable")]


async def test_an_exception_inside_the_agent_is_still_a_stored_unverified_answer(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)

        class Broken:
            async def answer(self, *_: Any) -> Any:
                raise RuntimeError("the agent broke")

        stack.app.state.question_service._agent = Broken()
        response = await ask(client, run_id, PENALTY)

    assert response.status_code == 200
    assert response.json()["status"] == "unverified"
    stored = await rows(
        stack, "SELECT status, reason FROM follow_ups WHERE run_id = :id", id=run_id
    )
    assert [(r.status, r.reason) for r in stored] == [("unverified", "model_unavailable")]


# -- replay, one at a time, and the limit -------------------------------------------------


async def test_the_same_key_and_question_again_returns_the_same_answer_without_the_model(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        first = await ask(client, run_id, PENALTY)
        calls = len(stack.model.requests)

        again = await ask(client, run_id, PENALTY)

    assert again.status_code == 200
    assert again.json() == first.json()
    assert len(stack.model.requests) == calls
    assert await scalar(stack.engine, "SELECT count(*) FROM follow_ups") == 1


async def test_the_same_key_for_another_question_is_422(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        await ask(client, run_id, PENALTY)

        response = await ask(client, run_id, EXTRA)

    assert response.status_code == 422
    assert response.json()["code"] == "idempotency_key_reused"
    assert await scalar(stack.engine, "SELECT count(*) FROM follow_ups") == 1


async def test_a_second_question_while_one_is_pending_is_409_question_busy(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        await put_follow_up(
            stack,
            run_id,
            key="earlier-key-0001",
            status="pending",
            request_hash=compute_question_hash(VALID_SECRET, PENALTY),
        )

        other = await ask(client, run_id, PENALTY, "another-key-0001")
        same = await ask(client, run_id, PENALTY, "earlier-key-0001")

    assert other.status_code == 409
    assert other.json()["code"] == "question_busy"
    assert same.status_code == 409
    assert same.json()["code"] == "question_busy"
    assert stack.model.of("followup") == []


async def test_a_pending_question_older_than_a_minute_is_given_up_when_the_next_one_comes(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        await put_follow_up(stack, run_id, key="stale-key-00001", status="pending", age_s=61)

        response = await ask(client, run_id, PENALTY, "fresh-key-00001")

    assert response.status_code == 200
    assert response.json()["status"] == "answered"
    old = (
        await rows(
            stack,
            "SELECT status, reason, completed_at, answer FROM follow_ups "
            "WHERE idempotency_key = 'stale-key-00001'",
        )
    )[0]
    assert (old.status, old.reason) == ("unverified", "deadline")
    assert old.completed_at is not None
    assert old.answer == {"offers": [], "removed": 0}


async def test_a_pending_question_younger_than_a_minute_still_blocks(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        await put_follow_up(stack, run_id, key="young-key-00001", status="pending", age_s=55)

        response = await ask(client, run_id, PENALTY, "fresh-key-00001")

    assert response.status_code == 409


async def test_the_same_key_after_a_stale_pending_returns_the_deadline_answer(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        first = await ask(client, run_id, PENALTY, "retry-key-00001")
        await execute(
            stack,
            "UPDATE follow_ups SET status = 'pending', answer = NULL, tool_trace = NULL, "
            "completed_at = NULL, created_at = now() - interval '2 minutes'",
        )

        again = await ask(client, run_id, PENALTY, "retry-key-00001")

    assert first.status_code == 200
    assert again.status_code == 200
    assert again.json()["status"] == "unverified"
    assert again.json()["offers"] == []


async def test_the_twenty_first_question_is_409_question_limit(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        for n in range(19):
            await put_follow_up(stack, run_id, key=f"old-key-{n:08d}")

        twentieth = await ask(client, run_id, PENALTY, "twentieth-key-1")
        twenty_first = await ask(client, run_id, PENALTY, "twentyfirst-key")
        replay = await ask(client, run_id, PENALTY, "twentieth-key-1")

    assert twentieth.status_code == 200
    assert twenty_first.status_code == 409
    assert twenty_first.json()["code"] == "question_limit"
    assert replay.status_code == 200
    assert replay.json() == twentieth.json()
    assert await scalar(stack.engine, "SELECT count(*) FROM follow_ups") == 20


async def test_no_lock_or_transaction_is_held_while_the_agent_works(
    build_stack: Callable[..., Any],
) -> None:
    entered = asyncio.Event()
    gate = asyncio.Event()

    class Gated:
        def __init__(self) -> None:
            self.inner = FakeLLMProvider(
                {
                    "extract": extract_responder,
                    "explain": explain_responder,
                    "judge": judge_responder,
                    "followup": followup_responder,
                }
            )

        async def generate(self, request: StructuredRequest) -> StructuredResult:
            if request.purpose == "followup":
                entered.set()
                await gate.wait()
            return await self.inner.generate(request)

    stack: Stack = await build_stack(provider=Gated())
    async with stack.client() as client:
        run_id = await finished_run(client)
        asking = asyncio.create_task(ask(client, run_id, PENALTY))
        try:
            async with asyncio.timeout(10):
                await entered.wait()

            # The pending row is committed, visible and the only open work.
            assert (
                await scalar(
                    stack.engine, "SELECT count(*) FROM follow_ups WHERE status = 'pending'"
                )
                == 1
            )
            # No row of the run is locked: this would fail at once if it were.
            async with stack.engine.begin() as connection:
                await connection.execute(text("SET LOCAL lock_timeout = '300ms'"))
                await connection.execute(
                    text("SELECT 1 FROM runs WHERE id = :id FOR UPDATE NOWAIT"), {"id": run_id}
                )
                await connection.execute(
                    text("SELECT 1 FROM follow_ups WHERE run_id = :id FOR UPDATE NOWAIT"),
                    {"id": run_id},
                )
            idle = await scalar(
                stack.engine,
                "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                "AND state LIKE 'idle in transaction%'",
            )
            assert idle == 0
            # Others are served meanwhile.
            busy = await ask(client, run_id, PENALTY, "another-key-0001")
            assert busy.status_code == 409
            assert busy.json()["code"] == "question_busy"
            listed = await client.get(f"/v1/runs/{run_id}/questions")
            assert listed.json() == {"questions": []}
            assert (await client.get(f"/v1/runs/{run_id}")).status_code == 200
        finally:
            gate.set()
        response = await asking

    assert response.status_code == 200
    assert response.json()["status"] == "answered"


# -- who may ask, and about what ----------------------------------------------------------


async def test_another_sessions_run_is_a_404_for_asking_and_for_listing(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as owner, stack.client() as stranger:
        run_id = await finished_run(owner)
        answered = await ask(owner, run_id, PENALTY)

        asked = await ask(stranger, run_id, PENALTY, "stranger-key-001")
        listed = await stranger.get(f"/v1/runs/{run_id}/questions")
        replayed = await ask(stranger, run_id, PENALTY)
        evidence = await stranger.get(
            f"/v1/runs/{run_id}/claims/{shown_claims(answered.json())[0]['claim_id']}/evidence"
        )

    for response in (asked, listed, replayed, evidence):
        assert response.status_code == 404
    assert asked.json()["code"] == "run_not_found"
    assert listed.json()["code"] == "run_not_found"
    assert await scalar(stack.engine, "SELECT count(*) FROM follow_ups") == 1


async def test_an_unknown_run_is_a_404(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        missing = str(uuid.uuid4())

        assert (await ask(client, missing, PENALTY)).status_code == 404
        assert (await client.get(f"/v1/runs/{missing}/questions")).status_code == 404


async def test_a_run_waiting_for_input_cannot_be_asked_about(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        created = await client.post(
            "/v1/runs",
            json={"message": NO_STATE_MESSAGE},
            headers={"Idempotency-Key": "waiting-key-0001"},
        )
        run_id = created.json()["run_id"]
        async with asyncio.timeout(15):
            while True:
                status = (await client.get(f"/v1/runs/{run_id}")).json()["status"]
                if status in SETTLED:
                    break
                await asyncio.sleep(0.02)
        await released(stack, run_id)

        response = await ask(client, run_id, PENALTY)

        assert (await client.get(f"/v1/runs/{run_id}")).json()["status"] == "NEEDS_INPUT"
    assert response.status_code == 409
    assert response.json()["code"] == "run_not_answerable"
    assert stack.model.of("followup") == []


async def test_a_run_without_offers_cannot_be_asked_about(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client, {**POSTED, "amount_cents": 900_000_000_00})

        response = await ask(client, run_id, PENALTY)

    assert (
        await scalar(stack.engine, "SELECT count(*) FROM rankings WHERE run_id = :id", id=run_id)
        == 0
    )
    assert response.status_code == 409
    assert response.json()["code"] == "run_not_answerable"


# -- input rules --------------------------------------------------------------------------


async def test_a_question_of_501_characters_is_422_and_500_is_taken(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)

        too_long = await ask(client, run_id, "a" * 501)
        exact = await ask(client, run_id, "a" * 500, "exact-key-00001")
        blank = await ask(client, run_id, "   ", "blank-key-00001")

    assert too_long.status_code == 422
    assert too_long.json()["code"] == "question_invalid"
    assert exact.status_code == 200
    assert blank.status_code == 422
    assert await scalar(stack.engine, "SELECT count(*) FROM follow_ups") == 1


@pytest.mark.parametrize(
    ("key", "status", "code"),
    [(None, 400, "idempotency_key_required"), ("short", 400, "invalid_idempotency_key")],
)
async def test_the_key_is_required_and_checked(
    build_stack: Callable[..., Any], key: str | None, status: int, code: str
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)

        response = await ask(client, run_id, PENALTY, key)

    assert response.status_code == status
    assert response.json()["code"] == code


async def test_the_list_holds_completed_questions_oldest_first_without_pending_ones(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        first = (await ask(client, run_id, PENALTY, "first-key-00001")).json()
        second = (await ask(client, run_id, EXTRA, "second-key-0001")).json()
        await put_follow_up(stack, run_id, key="third-key-00001", status="pending")

        listed = await client.get(f"/v1/runs/{run_id}/questions")

    assert listed.status_code == 200
    assert listed.json() == {"questions": [first, second]}


# -- what is kept -------------------------------------------------------------------------


async def test_a_question_with_a_phone_number_is_stored_and_sent_redacted(
    build_stack: Callable[..., Any], log_capture: LogCapture
) -> None:
    stack: Stack = await build_stack()
    raw = f"Call me on {PHONE}. Is there a penalty for paying the loan off early?"
    async with stack.client() as client:
        run_id = await finished_run(client)

        response = await ask(client, run_id, raw)

    body = response.json()
    assert response.status_code == 200
    assert body["redaction"] == ["phone"]
    assert PHONE not in body["question"]
    assert "[PHONE]" in body["question"]
    sent = [b.text for request in stack.model.of("followup") for b in request.untrusted]
    assert sent
    assert not any(PHONE in text_ for text_ in sent)
    assert any("[PHONE]" in text_ for text_ in sent)
    dump = await rows(
        stack,
        "SELECT to_jsonb(f)::text AS row FROM follow_ups f WHERE run_id = :id",
        id=run_id,
    )
    assert PHONE not in dump[0].row
    assert "[PHONE]" in dump[0].row
    assert (
        await rows(stack, "SELECT redaction_summary FROM follow_ups WHERE run_id = :id", id=run_id)
    )[0].redaction_summary == {"phone": 1}
    assert PHONE not in log_capture.text
    assert "paying the loan off" not in log_capture.text


async def test_the_replay_of_a_redacted_question_hashes_the_raw_text(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        first = await ask(client, run_id, f"Call {PHONE}. {PENALTY}")
        other_number = await ask(client, run_id, "Call 415-555-0199. " + PENALTY)

    assert first.status_code == 200
    # Same redacted text, different raw text: not the same request.
    assert other_number.status_code == 422


async def test_asking_is_logged_with_counts_and_never_the_question(
    build_stack: Callable[..., Any], log_capture: LogCapture
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)

        await ask(client, run_id, f"Call {PHONE}. {PENALTY}")

    events = [r["event"] for r in log_capture.records]
    assert "followup.asked" in events
    assert "followup.done" in events
    done = next(r for r in log_capture.records if r["event"] == "followup.done")
    assert done["status"] == "answered"
    assert "paying the loan off" not in log_capture.text
    assert PHONE not in log_capture.text


class Injected:
    """Searches with the injected sentence and cites every sentence with a banned word."""

    def __init__(self, query: str) -> None:
        self.query = query
        self.inner = FakeLLMProvider(
            {
                "extract": extract_responder,
                "explain": explain_responder,
                "judge": judge_responder,
                "followup": self._followup,
            }
        )

    def _followup(self, request: StructuredRequest) -> Mapping[str, Any]:
        turns = sum(1 for b in request.untrusted if re.fullmatch(r"turn \d+ action", b.label))
        base: dict[str, Any] = {
            "action": "search_product_terms",
            "offer": "o1",
            "query": self.query,
            "term_months": None,
            "extra_monthly_dollars": None,
            "facts": [],
            "term_claims": [],
            "simulations": [],
            "not_found": False,
        }
        if turns == 0:
            return base
        claims: list[dict[str, str]] = []
        for block in request.untrusted:
            found = re.fullmatch(r"passage (c\d+) offer (o\d+)", block.label)
            if found is None:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", block.text):
                clean = " ".join(sentence.split())
                if BANNED.search(clean) and len(claims) < 3:
                    claims.append(
                        {
                            "offer": found.group(2),
                            "statement": clean,
                            "passage": found.group(1),
                            "supporting_quote": clean,
                        }
                    )
        return {
            **base,
            "action": "submit_answer",
            "offer": None,
            "query": None,
            "term_claims": claims,
        }

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        return await self.inner.generate(request)


async def test_a_product_document_that_gives_orders_never_reaches_a_shown_claim(
    build_stack: Callable[..., Any],
) -> None:
    injected = next(
        (product, document)
        for product in generate_catalog().products
        for document in product.documents
        if TAG_INJECTION in document.tags and BANNED.search(document.body.splitlines()[-1])
    )
    product, document = injected
    query = document.body.strip().splitlines()[-1][:180]
    stack: Stack = await build_stack(provider=Injected(query))
    async with stack.client() as client:
        run_id = await finished_run(client)
        # Make the seeded product the top-ranked offer of this run.
        await execute(
            stack,
            "UPDATE quotes SET product_version_id = :version WHERE id = "
            "(SELECT quote_id FROM rankings WHERE run_id = :run ORDER BY rank LIMIT 1)",
            version=str(product.rules.product_version_id),
            run=run_id,
        )

        response = await ask(client, run_id, "What are the terms of this product?")

    body = response.json()
    assert response.status_code == 200
    assert body["removed"] >= 1
    assert all(BANNED.search(c["text"]) is None for c in shown_claims(body))
    stored = await rows(
        stack,
        "SELECT verdict, text, block_reason FROM claims "
        "WHERE run_id = :id AND follow_up_id IS NOT NULL",
        id=run_id,
    )
    blocked = [r for r in stored if r.verdict == "blocked"]
    assert len(blocked) == body["removed"]
    assert all(r.text is None and r.block_reason for r in blocked)
    assert all(r.text is None or BANNED.search(r.text) is None for r in stored)
    answer_dump = (
        await rows(
            stack,
            "SELECT answer::text AS answer_text, tool_trace::text AS trace_text FROM follow_ups",
        )
    )[0]
    assert BANNED.search(answer_dump.answer_text) is None
    assert BANNED.search(answer_dump.trace_text) is None


async def test_nothing_but_the_redacted_question_and_shown_text_is_kept(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        body = (await ask(client, run_id, PENALTY)).json()

    stored = (await rows(stack, "SELECT * FROM follow_ups WHERE run_id = :id", id=run_id))[0]
    kept = {
        name: value
        for name, value in stored._mapping.items()
        if name not in {"answer", "question_redacted"}
    }
    kept_text = json.dumps(kept, default=str)
    for claim in shown_claims(body):
        assert claim["text"] not in kept_text
    assert "penalty for paying" not in kept_text
    blocked = await rows(
        stack, "SELECT text FROM claims WHERE verdict = 'blocked' AND follow_up_id IS NOT NULL"
    )
    assert all(r.text is None for r in blocked)


# -- model spend --------------------------------------------------------------------------


async def calls(stack: Stack, run_id: str) -> list[Any]:
    return await rows(
        stack,
        "SELECT purpose, error_code, provider FROM llm_calls WHERE run_id = :id "
        "ORDER BY created_at, id",
        id=run_id,
    )


async def test_every_model_call_of_a_question_is_recorded_with_its_purpose(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        before = len(await calls(stack, run_id))
        asked_before = len(stack.model.of("followup"))
        judged_before = len(stack.model.of("judge"))

        assert (await ask(client, run_id, PENALTY)).status_code == 200

    new = (await calls(stack, run_id))[before:]
    followups = [c for c in new if c.purpose == "followup"]
    judges = [c for c in new if c.purpose == "judge"]
    assert len(followups) == len(stack.model.of("followup")) - asked_before >= 2
    assert len(judges) == len(stack.model.of("judge")) - judged_before >= 1
    assert len(new) == len(followups) + len(judges)
    assert {c.provider for c in new} == {"fake"}
    assert all(c.error_code is None for c in new)


async def test_follow_up_calls_count_toward_the_daily_cap(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack(model_call_cap=50)
    async with stack.client() as client:
        run_id = await finished_run(client)
        used = await scalar(stack.engine, "SELECT count(*) FROM llm_calls")
        # One call short of the cap: the question's first step is allowed, its next is refused.
        for _ in range(49 - used):
            await execute(
                stack,
                "INSERT INTO llm_calls (purpose, model, prompt_version, latency_ms, provider) "
                "VALUES ('followup', 'fake', 'followup.v1', 0, 'fake')",
            )

        response = await ask(client, run_id, PENALTY)

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "unverified"
    assert body["message"] == DECLINE_UNVERIFIED
    stored = await rows(
        stack, "SELECT status, reason FROM follow_ups WHERE run_id = :id", id=run_id
    )
    assert [(r.status, r.reason) for r in stored] == [("unverified", "daily_cap_reached")]
    mine = await calls(stack, run_id)
    assert [(c.purpose, c.error_code) for c in mine if c.purpose == "followup"] == [
        ("followup", None),
        ("followup", "daily_cap_reached"),
    ]


async def test_events_of_a_run_do_not_change_when_it_is_asked_about(
    build_stack: Callable[..., Any],
) -> None:
    stack: Stack = await build_stack()
    async with stack.client() as client:
        run_id = await finished_run(client)
        before = (await client.get(f"/v1/runs/{run_id}")).json()
        await ask(client, run_id, PENALTY)
        after = (await client.get(f"/v1/runs/{run_id}")).json()

    assert events_of(after, "explanation.verified") == events_of(before, "explanation.verified")
    assert after["events"] == before["events"]
