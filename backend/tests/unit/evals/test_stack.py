"""The eval stack's parts that need no database: names, urls, snapshots and the unreachable case."""

from typing import Any

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.config.settings import Settings
from proofmatch_evals import stack
from proofmatch_evals.providers import MissTracker, ModeNotSupported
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


def test_a_snapshot_keeps_the_ranking_and_the_text_of_every_shown_claim() -> None:
    offer = {
        "quote_id": "q1",
        "partner_key": "brindlewick",
        "apr": "12.500",
        "term_months": 36,
        "monthly_payment_cents": 30000,
    }
    snapshot = _snapshot(
        _event("offers.ranked", {"offers": [offer]}),
        _event(
            "explanation.verified",
            {
                "quote_id": "q1",
                "claims": [
                    {"kind": "fact", "text": "The APR is 12.500%.", "field_ref": "quote.apr"},
                    {"kind": "term", "text": "Funds arrive fast.", "chunk_id": "c-1"},
                ],
            },
        ),
    )

    facts = stack.read_snapshot(snapshot)

    assert facts.ranking == (stack.RankedOffer("q1", "brindlewick", "12.500", 36, 30000),)
    assert facts.claims == (
        stack.ShownClaim("q1", "fact", "The APR is 12.500%.", "quote.apr", None),
        stack.ShownClaim("q1", "term", "Funds arrive fast.", None, "c-1"),
    )


def test_the_injection_database_is_an_eval_database_of_its_own() -> None:
    assert stack.INJECTION_DATABASE == "proofmatch_eval_injection"
    assert len({stack.INJECTION_DATABASE, stack.EVAL_DATABASE}) == 2
    assert stack.database_url(BASE, stack.INJECTION_DATABASE).endswith("/proofmatch_eval_injection")


async def test_the_normal_eval_database_is_never_rebuilt() -> None:
    with pytest.raises(ValueError, match="rebuilt"):
        async with stack.open("offline", database=stack.EVAL_DATABASE, rebuild=True):
            pytest.fail("the stack must not open")


def _settings(cap: int = 100) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        database_url=BASE,
        redis_url="redis://localhost:6379/0",
        partner_sim_url="http://localhost:8100",
        session_secret="s" * 32,
        llm_daily_call_cap=cap,
    )


def test_the_daily_quota_is_shared_by_the_app_and_both_eval_databases() -> None:
    assert stack.daily_databases(_settings()) == (
        "proofmatch",
        "proofmatch_eval",
        "proofmatch_eval_injection",
    )


async def test_the_calls_left_are_the_cap_less_the_calls_of_every_database() -> None:
    used = {"proofmatch": 10, "proofmatch_eval": 5, "proofmatch_eval_injection": 3}
    asked: list[str] = []

    async def count(settings: Settings, name: str) -> int:
        asked.append(name)
        return used[name]

    assert await stack.calls_left(_settings(100), count=count) == 82
    assert asked == list(used)


async def test_the_calls_left_never_go_below_zero() -> None:
    async def count(settings: Settings, name: str) -> int:
        return 40

    assert await stack.calls_left(_settings(100), count=count) == 0


async def test_a_database_that_cannot_be_read_refuses_the_count() -> None:
    async def count(settings: Settings, name: str) -> int:
        if name == "proofmatch_eval_injection":
            raise StackUnavailable("the eval database is not reachable")
        return 0

    with pytest.raises(StackUnavailable):
        await stack.calls_left(_settings(100), count=count)


async def test_a_replay_pass_hands_the_provider_back_as_it_is() -> None:
    tracker = MissTracker(FakeLLMProvider({}))

    async with stack.metered("replay", tracker) as provider:
        assert provider is tracker


async def test_an_offline_pass_has_no_model_to_meter() -> None:
    with pytest.raises(ModeNotSupported, match="needs replay or live"):
        async with stack.metered("offline", MissTracker(FakeLLMProvider({}))):
            pytest.fail("nothing to meter")


@pytest.mark.parametrize("name", ["proofmatch", "proofmatch_test", "postgres", "proofmatch_eval"])
async def test_only_a_disposable_eval_database_can_be_dropped(name: str) -> None:
    with pytest.raises(ValueError, match="cannot be dropped"):
        await stack._drop_database("postgresql+asyncpg://user@127.0.0.1:1/x", name)
