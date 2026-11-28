"""Records the example request against the live model into the cassette folder.

Excluded from every normal run: use ``-m live``. It makes at most five real calls (one to read
the message, one to draft, up to three to judge) and prints only counts. The key is read from the
settings and is never printed, and no prompt, passage or answer is ever printed.
"""

from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy import text

from proofmatch.adapters.llm.gemini import GeminiProvider
from proofmatch.adapters.llm.replay import RecordingLLMProvider
from proofmatch.config.settings import Settings
from tests.integration.example import CASSETTE_DIR, EXAMPLE_MODEL, MESSAGE
from tests.integration.flow import TERMINAL, Stack, events_of, run_to_end

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.anyio]

PLANNED_CALLS = 5
RUN_WAIT_S = 120


async def test_the_example_request_is_recorded(build_stack: Callable[..., Any]) -> None:
    live_settings = Settings()
    if live_settings.gemini_api_key is None or not live_settings.gemini_api_key.get_secret_value():
        pytest.skip("no model key is configured")
    if live_settings.llm_model != EXAMPLE_MODEL or live_settings.judge_model != EXAMPLE_MODEL:
        pytest.skip(f"both models must be {EXAMPLE_MODEL}")

    live = GeminiProvider(live_settings)
    try:
        stack: Stack = await build_stack(
            provider=RecordingLLMProvider(live, CASSETTE_DIR),
            provider_name="gemini",
            metered=True,
            model_name=EXAMPLE_MODEL,
        )
        print(f"planned model calls: at most {PLANNED_CALLS}")
        snapshot = await run_to_end(stack, {"message": MESSAGE}, wait_s=RUN_WAIT_S)
    finally:
        await live.aclose()

    explained = events_of(snapshot, "explanation.verified")
    blocked = events_of(snapshot, "claim.blocked")
    kinds = Counter(claim["kind"] for data in explained for claim in data["claims"])
    reasons = Counter(item["reason"] for item in blocked)
    print(f"model calls made: {len(stack.model.requests)}")
    print(f"status: {snapshot['status']}")
    print(f"offers: {len(events_of(snapshot, 'offers.ranked')[0]['offers'])}")
    print(f"verified claims by kind: {dict(kinds)}")
    print(f"blocked claims by kind: {dict(Counter(item['kind'] for item in blocked))}")
    print(f"block reasons: {dict(reasons)}")

    assert snapshot["status"] in TERMINAL
    assert len(stack.model.requests) <= PLANNED_CALLS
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
