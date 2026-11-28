"""The example request, answered offline from the recorded cassettes."""

from collections.abc import Callable
from typing import Any

import pytest

from proofmatch.adapters.llm.cassettes import request_key
from proofmatch.adapters.llm.replay import ReplayLLMProvider
from tests.integration.example import BANNED, CASSETTE_DIR, EXAMPLE_MODEL, MESSAGE
from tests.integration.flow import SETTLED, Stack, events_of, run_to_end, scalar

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

STALE = "cassette missing or stale: re-record"


async def test_the_recorded_example_run_replays_offline(build_stack: Callable[..., Any]) -> None:
    stack: Stack = await build_stack(
        provider=ReplayLLMProvider(CASSETTE_DIR),
        provider_name="replay",
        metered=False,
        model_name=EXAMPLE_MODEL,
    )
    snapshot = await run_to_end(stack, {"message": MESSAGE}, stop_at=SETTLED)
    run_id = snapshot["run_id"]

    # A request with no cassette makes the model unavailable: the run would ask questions or
    # finish degraded.
    assert snapshot["status"] == "COMPLETED", STALE
    assert snapshot["degraded_reasons"] == [], STALE
    assert events_of(snapshot, "input.requested") == []

    explained = events_of(snapshot, "explanation.verified")
    assert len(explained) == len(events_of(snapshot, "offers.ranked")[0]["offers"]) > 0
    for data in explained:
        kinds = [claim["kind"] for claim in data["claims"]]
        assert kinds[:8] == ["fact"] * 8
        assert kinds.count("rationale") == 1
        assert kinds[-1] == "rationale"
        for claim in data["claims"]:
            if claim["kind"] == "term":
                assert BANNED.search(claim["text"]) is None
    for item in events_of(snapshot, "claim.blocked"):
        assert set(item) == {"quote_id", "kind", "reason"}

    # The replay provider has no client and no network access; every call it made was
    # answered by one file of the folder, and every file of the folder was used.
    assert type(stack.model.inner) is ReplayLLMProvider
    used = {f"{request_key(request)}.json" for request in stack.model.requests}
    assert used == {path.name for path in CASSETTE_DIR.glob("*.json")}, STALE
    assert await scalar(
        stack.engine, "SELECT count(*) FROM llm_calls WHERE run_id = :id", id=run_id
    ) == len(used)
