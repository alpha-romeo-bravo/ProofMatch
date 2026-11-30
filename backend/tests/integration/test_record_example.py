"""Records the example request against the live model into the cassette folder.

Excluded from every normal run: use ``-m live``. It makes at most nineteen real calls: five for
the run (one to read the message, one to draft, up to three to judge) and at most seven for each
of two follow-up questions (up to four turns, up to three judges). It prints only counts. The key
is read from the settings and is never printed, and no prompt, passage or answer is ever printed.
"""

import inspect
from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy import text

from proofmatch.adapters.llm.gemini import GeminiProvider
from proofmatch.adapters.llm.replay import RecordingLLMProvider
from proofmatch.application.explaining import MAX_OFFERS
from proofmatch.application.followup import FollowUpAgent
from proofmatch.config.settings import Settings
from tests.integration.example import (
    ANSWERABLE,
    CASSETTE_DIR,
    EXAMPLE_MODEL,
    FIRST_ASK,
    MESSAGE,
    SECOND_ASK,
    UNANSWERABLE,
)
from tests.integration.flow import TERMINAL, Stack, events_of, run_to_end

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.anyio]

RUN_CALLS = 5
QUESTIONS = ((ANSWERABLE, FIRST_ASK), (UNANSWERABLE, SECOND_ASK))
#: A question takes at most the agent's turns, then one judge call for each offer it explains.
QUESTION_CALLS = inspect.signature(FollowUpAgent).parameters["max_turns"].default + MAX_OFFERS
PLANNED_CALLS = RUN_CALLS + len(QUESTIONS) * QUESTION_CALLS
RUN_WAIT_S = 120


async def test_the_example_request_is_recorded(build_stack: Callable[..., Any]) -> None:
    live_settings = Settings()
    if live_settings.gemini_api_key is None or not live_settings.gemini_api_key.get_secret_value():
        pytest.skip("no model key is configured")
    if live_settings.llm_model != EXAMPLE_MODEL or live_settings.judge_model != EXAMPLE_MODEL:
        pytest.skip(f"both models must be {EXAMPLE_MODEL}")

    assert PLANNED_CALLS <= 19, f"{PLANNED_CALLS} calls are planned"

    live = GeminiProvider(live_settings)
    try:
        stack: Stack = await build_stack(
            provider=RecordingLLMProvider(live, CASSETTE_DIR),
            provider_name="gemini",
            metered=True,
            # The daily allowance is the plan: one call more is refused, not made.
            model_call_cap=PLANNED_CALLS,
            model_name=EXAMPLE_MODEL,
        )
        print(f"planned model calls: at most {PLANNED_CALLS}")
        async with stack.client() as client:
            snapshot = await run_to_end(
                stack, {"message": MESSAGE}, wait_s=RUN_WAIT_S, client=client
            )
            run_calls = Counter(request.purpose for request in stack.model.requests)
            answers = []
            for question, key in QUESTIONS:
                before = len(stack.model.requests)
                response = await client.post(
                    f"/v1/runs/{snapshot['run_id']}/questions",
                    json={"question": question},
                    headers={"Idempotency-Key": key},
                )
                answers.append(response)
                made = Counter(request.purpose for request in stack.model.requests[before:])
                print(f"question {len(answers)}: status {response.status_code}, calls {dict(made)}")
    finally:
        await live.aclose()

    explained = events_of(snapshot, "explanation.verified")
    blocked = events_of(snapshot, "claim.blocked")
    kinds = Counter(claim["kind"] for data in explained for claim in data["claims"])
    reasons = Counter(item["reason"] for item in blocked)
    print(f"model calls made: {len(stack.model.requests)}")
    print(f"model calls for the run, by purpose: {dict(run_calls)}")
    print(
        "model calls by purpose: "
        f"{dict(Counter(request.purpose for request in stack.model.requests))}"
    )
    print(f"question statuses: {[answer.json().get('status') for answer in answers]}")
    print(f"status: {snapshot['status']}")
    print(f"offers: {len(events_of(snapshot, 'offers.ranked')[0]['offers'])}")
    print(f"verified claims by kind: {dict(kinds)}")
    print(f"blocked claims by kind: {dict(Counter(item['kind'] for item in blocked))}")
    print(f"block reasons: {dict(reasons)}")

    assert snapshot["status"] in TERMINAL
    assert sum(run_calls.values()) <= RUN_CALLS
    assert len(stack.model.requests) <= PLANNED_CALLS
    assert all(answer.status_code == 200 for answer in answers)
    for item in blocked:
        assert set(item) == {"quote_id", "kind", "reason"}
    async with stack.engine.connect() as connection:
        rows = (
            await connection.execute(
                text("SELECT text FROM claims WHERE run_id = :id AND verdict = 'blocked'"),
                {"id": snapshot["run_id"]},
            )
        ).all()
    assert all(row.text is None for row in rows)
