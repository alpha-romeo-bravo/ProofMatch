"""The eval stack's parts that need no database: names, urls, snapshots and the unreachable case."""

from typing import Any

import pytest

from proofmatch_evals import stack
from proofmatch_evals.stack import StackUnavailable

pytestmark = pytest.mark.anyio

BASE = "postgresql+asyncpg://proofmatch:pw-123@127.0.0.1:5432/proofmatch"


def test_the_eval_database_is_not_the_one_the_application_uses() -> None:
    assert stack.EVAL_DATABASE == "proofmatch_eval"


def test_the_url_swaps_only_the_database_name_and_keeps_the_login() -> None:
    url = stack.database_url(BASE, "proofmatch_eval")

    assert url == "postgresql+asyncpg://proofmatch:pw-123@127.0.0.1:5432/proofmatch_eval"


@pytest.mark.parametrize(
    "name", ["proofmatch", "proofmatch_test", "postgres", "", "proofmatch_eval; DROP", "Eval"]
)
def test_a_database_name_that_is_not_an_eval_one_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="eval database"):
        stack.database_url(BASE, name)


@pytest.mark.parametrize("name", ["proofmatch_eval", "proofmatch_eval_test", "proofmatch_eval_2"])
def test_the_eval_database_names_are_accepted(name: str) -> None:
    assert stack.database_url(BASE, name).endswith(f"/{name}")


async def test_a_database_that_cannot_be_reached_is_one_plain_line() -> None:
    unreachable = "postgresql+asyncpg://proofmatch:pw-123@127.0.0.1:1/proofmatch"

    with pytest.raises(StackUnavailable) as caught:
        await stack.prepare_database(unreachable, "proofmatch_eval")

    assert str(caught.value) == "the eval database is not reachable"
    assert "pw-123" not in repr(caught.value)


def _event(event_type: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"type": event_type, "data": data}


def _snapshot(*events: dict[str, Any], status: str = "COMPLETED") -> dict[str, Any]:
    return {"run_id": "r-1", "status": status, "degraded_reasons": [], "events": list(events)}


def test_a_matched_run_counts_its_offers_and_the_claims_shown_and_blocked() -> None:
    snapshot = _snapshot(
        _event("offers.ranked", {"offers": [{"quote_id": "q1"}, {"quote_id": "q2"}]}),
        _event("explanation.verified", {"quote_id": "q1", "claims": [{}, {}, {}]}),
        _event("explanation.verified", {"quote_id": "q2", "claims": [{}, {}]}),
        _event("claim.blocked", {"quote_id": "q1", "kind": "term", "reason": "not_grounded"}),
        _event("claim.blocked", {"quote_id": "q2", "kind": "term", "reason": "not_grounded"}),
        _event("claim.blocked", {"quote_id": "q2", "kind": "rationale", "reason": "banned_phrase"}),
        _event("run.completed", {"status": "COMPLETED", "degraded_reasons": []}),
    )

    facts = stack.read_snapshot(snapshot)

    assert facts.status == "COMPLETED"
    assert facts.quote_ids == ("q1", "q2")
    assert facts.no_match is False
    assert facts.shown == 5
    assert facts.blocked == {"not_grounded": 2, "banned_phrase": 1}
    assert facts.degraded_reasons == ()
    assert facts.input_requests == 0


def test_a_run_that_matched_nothing_says_so() -> None:
    snapshot = _snapshot(
        _event(
            "run.completed",
            {
                "status": "COMPLETED",
                "degraded_reasons": [],
                "no_match": {"reason_counts": [{"reason_code": "state", "count": 51}]},
            },
        )
    )

    facts = stack.read_snapshot(snapshot)

    assert facts.no_match is True
    assert facts.quote_ids == ()
    assert facts.shown == 0
    assert facts.blocked == {}


def test_a_run_that_asked_questions_counts_each_ask() -> None:
    snapshot = _snapshot(
        _event("input.requested", {"questions": []}),
        _event("input.requested", {"questions": []}),
        status="NEEDS_INPUT",
    )

    facts = stack.read_snapshot(snapshot)

    assert facts.status == "NEEDS_INPUT"
    assert facts.input_requests == 2


def test_the_degraded_reasons_of_a_snapshot_are_kept() -> None:
    snapshot = _snapshot(status="COMPLETED_DEGRADED")
    snapshot["degraded_reasons"] = ["judge_unavailable"]

    assert stack.read_snapshot(snapshot).degraded_reasons == ("judge_unavailable",)


def test_the_default_wait_is_longer_for_a_live_run_than_for_a_replay() -> None:
    assert stack.default_wait_s("live") == 120
    assert stack.default_wait_s("replay") == 30
    assert stack.default_wait_s("offline") == 30
