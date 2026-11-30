"""The eval stack's parts that need no database: names, urls, snapshots and the unreachable case."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from proofmatch.adapters.clock import SystemClock
from proofmatch.adapters.llm.cassettes import write_cassette
from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application.ports import LlmCallRecord, StructuredResult
from proofmatch.application.spend import SpendGuard
from proofmatch.config.settings import Settings
from proofmatch_evals import stack
from proofmatch_evals.providers import CallBudget, CallBudgetReached, MissTracker, ModeNotSupported
from proofmatch_evals.stack import StackUnavailable
from tests.fakes import make_llm_request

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


async def test_the_database_of_the_settings_cannot_be_dropped_even_when_it_looks_disposable() -> (
    None
):
    url = "postgresql+asyncpg://user@127.0.0.1:1/proofmatch_eval_scratch"

    with pytest.raises(ValueError, match="cannot be dropped"):
        await stack._drop_database(url, "proofmatch_eval_scratch")


# ---- where a live pass writes its calls, and what it counts ----


def test_a_live_pass_over_a_rebuilt_database_logs_its_calls_in_the_normal_eval_database() -> None:
    assert stack.log_database("live", stack.INJECTION_DATABASE, None) == stack.EVAL_DATABASE


@pytest.mark.parametrize(
    ("mode", "database", "given", "expected"),
    [
        ("live", "proofmatch_eval", None, "proofmatch_eval"),
        ("live", "proofmatch_eval_x", "proofmatch_eval_log", "proofmatch_eval_log"),
        ("replay", "proofmatch_eval_injection", None, "proofmatch_eval_injection"),
        ("offline", "proofmatch_eval_injection", None, "proofmatch_eval_injection"),
    ],
)
def test_the_other_passes_log_in_the_database_they_run_in(
    mode: Any, database: str, given: str | None, expected: str
) -> None:
    assert stack.log_database(mode, database, given) == expected


def test_a_log_database_must_be_an_eval_database() -> None:
    with pytest.raises(ValueError, match="eval database"):
        stack.log_database("live", "proofmatch_eval_injection", "proofmatch")


class _Log:
    """A call log that holds what it is given and says what others have used."""

    def __init__(self, used: tuple[int, int] = (0, 0)) -> None:
        self.records: list[LlmCallRecord] = []
        self._used = used

    async def totals_since(self, start: datetime, provider: str) -> tuple[int, int]:
        return self._used

    async def record(self, call: LlmCallRecord) -> None:
        self.records.append(call)


async def test_the_daily_log_counts_the_calls_of_every_database_and_writes_to_its_own() -> None:
    own = _Log((2, 20))
    asked: list[tuple[str, str]] = []

    async def other(name: str, used: tuple[int, int]) -> stack.Totals:
        async def count(start: datetime, provider: str) -> tuple[int, int]:
            asked.append((name, provider))
            return used

        return count

    log = stack.DailyCallLog(own, [await other("a", (3, 30)), await other("b", (4, 40))])

    assert await log.totals_since(datetime(2026, 3, 4, tzinfo=UTC), "gemini") == (9, 90)
    assert asked == [("a", "gemini"), ("b", "gemini")]

    record = LlmCallRecord(
        purpose="judge",
        model="m",
        prompt_version="judge.v1",
        input_tokens=1,
        output_tokens=1,
        latency_ms=1,
        stop_reason=None,
        error_code=None,
        provider="gemini",
        run_id=None,
        created_at=datetime(2026, 3, 4, tzinfo=UTC),
    )
    await log.record(record)
    assert own.records == [record]


async def test_a_guard_over_the_daily_log_refuses_when_other_databases_used_the_quota() -> None:
    async def used_elsewhere(start: datetime, provider: str) -> tuple[int, int]:
        return 5, 0

    own = _Log()
    guard = SpendGuard(
        FakeLLMProvider({"extract": lambda request: {"ok": True}}),
        stack.DailyCallLog(own, [used_elsewhere]),
        SystemClock(),
        call_cap=5,
        token_cap=1_000_000,
        provider_name="gemini",
        metered=True,
    )

    with pytest.raises(Exception, match="allowance"):
        await guard.generate(make_llm_request())

    assert own.records[0].error_code == "daily_cap_reached"


async def test_a_metered_model_stops_at_the_planned_calls_before_the_guard_logs_anything() -> None:
    own = _Log()
    tracker = MissTracker(FakeLLMProvider({"extract": lambda request: {"ok": True}}))
    guard = SpendGuard(
        tracker,
        own,
        SystemClock(),
        call_cap=100,
        token_cap=1_000_000,
        provider_name="gemini",
        metered=True,
    )
    budget = CallBudget(2)
    model = stack._Metered(tracker, guard, budget)

    await model.generate(make_llm_request())
    await model.generate(make_llm_request())
    with pytest.raises(CallBudgetReached):
        await model.generate(make_llm_request())

    assert len(own.records) == 2
    assert budget.refused == 1


def test_the_fact_claims_of_a_run_are_counted_apart_from_the_drafted_ones() -> None:
    snapshot = _snapshot(
        _event("offers.ranked", {"offers": [{"quote_id": "q1"}]}),
        _event(
            "explanation.verified",
            {
                "quote_id": "q1",
                "claims": [
                    {"kind": "fact", "text": "a"},
                    {"kind": "fact", "text": "b"},
                    {"kind": "term", "text": "c"},
                ],
            },
        ),
    )

    facts = stack.read_snapshot(snapshot)

    assert (facts.shown, facts.fact_claims) == (3, 2)


async def test_a_log_in_a_database_without_the_runs_writes_its_rows_without_the_run() -> None:
    own = _Log()
    log = stack.DailyCallLog(own, [], unlinked=True)
    from uuid import uuid4

    record = LlmCallRecord(
        purpose="judge",
        model="m",
        prompt_version="judge.v1",
        input_tokens=1,
        output_tokens=1,
        latency_ms=1,
        stop_reason=None,
        error_code=None,
        provider="gemini",
        run_id=uuid4(),
        created_at=datetime(2026, 3, 4, tzinfo=UTC),
    )

    await log.record(record)

    assert own.records[0].run_id is None
    assert own.records[0].purpose == "judge"


async def test_a_log_over_the_stack_database_keeps_the_run_of_each_row() -> None:
    from uuid import uuid4

    own = _Log()
    run = uuid4()
    record = LlmCallRecord(
        purpose="judge",
        model="m",
        prompt_version="judge.v1",
        input_tokens=1,
        output_tokens=1,
        latency_ms=1,
        stop_reason=None,
        error_code=None,
        provider="gemini",
        run_id=run,
        created_at=datetime(2026, 3, 4, tzinfo=UTC),
    )

    await stack.DailyCallLog(own, []).record(record)

    assert own.records[0].run_id == run


# ---- fill: recorded requests never reach the guard, the budget or the log ----


def test_a_fill_waits_as_long_as_a_live_run_and_logs_as_one() -> None:
    assert stack.default_wait_s("fill") == 120
    assert stack.log_database("fill", stack.INJECTION_DATABASE, None) == stack.EVAL_DATABASE
    assert stack.log_database("fill", stack.EVAL_DATABASE, None) == stack.EVAL_DATABASE


async def test_a_metered_fill_answers_a_recorded_request_before_the_budget_and_the_guard(
    tmp_path: Path,
) -> None:
    known = make_llm_request()
    write_cassette(
        tmp_path,
        known,
        StructuredResult(
            data={"ok": 1},
            model="m",
            input_tokens=1,
            output_tokens=1,
            latency_ms=0,
            stop_reason="complete",
        ),
    )
    own = _Log()
    tracker = MissTracker(
        FakeLLMProvider({"judge": lambda request: {"ok": True}}), recordings=tmp_path
    )
    guard = SpendGuard(
        tracker,
        own,
        SystemClock(),
        call_cap=100,
        token_cap=1_000_000,
        provider_name="gemini",
        metered=True,
    )
    budget = CallBudget(1)
    model = stack._Metered(tracker, guard, budget)

    assert (await model.generate(known)).data == {"ok": 1}
    assert own.records == []
    assert budget.used == 0

    await model.generate(make_llm_request(purpose="judge"))
    with pytest.raises(CallBudgetReached):
        await model.generate(make_llm_request(purpose="judge", instructions="another"))

    assert len(own.records) == 1
    assert (budget.used, budget.refused) == (1, 1)
