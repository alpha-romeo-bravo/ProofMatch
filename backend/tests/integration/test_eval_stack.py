"""The eval stack against the real server, in a throwaway database of its own."""

import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from anyio import to_thread
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from proofmatch.adapters.llm import build_provider
from proofmatch.config.settings import Settings
from proofmatch_evals import stack
from proofmatch_evals.cases import Dataset, EvalCase
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.meta import Mode, collect_meta
from proofmatch_evals.providers import MissTracker
from proofmatch_evals.report import Report, write_report
from proofmatch_evals.suites import retrieval, scenarios
from tests.integration.conftest import resolve_test_database_url
from tests.integration.example import MESSAGE

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

#: Never the eval database itself.
DATABASE = "proofmatch_eval_test"
NOW = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)
DATASETS = REPO_ROOT / "evals" / "datasets"


async def _drop(settings: Settings) -> None:
    url = stack.database_url(settings.database_url, DATABASE)
    admin = create_async_engine(
        url.rsplit("/", 1)[0] + "/postgres", isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    try:
        async with admin.connect() as connection:
            await connection.execute(text(f'DROP DATABASE IF EXISTS "{DATABASE}" WITH (FORCE)'))
    finally:
        await admin.dispose()


@pytest.fixture(scope="module")
async def settings(anyio_backend: str) -> AsyncIterator[Settings]:
    """Settings for a stack over the throwaway database, with the hash-based embedder.

    The database is dropped before and after the module, so it is seeded once for all tests.
    """
    values = Settings(
        _env_file=None,
        env="test",
        database_url=resolve_test_database_url(),
        redis_url="redis://localhost:6379/0",
        partner_sim_url="http://localhost:8100",
        session_secret="s" * 32,
        embedder="fake",
        llm_daily_call_cap=500,
    )
    await _drop(values)
    try:
        yield values
    finally:
        await _drop(values)


def _case(case_id: str, message: str = MESSAGE, **expected: object) -> EvalCase:
    base: dict[str, object] = {
        "status": "COMPLETED",
        "no_match": False,
        "min_offers": 3,
        "conditional_fee": True,
    }
    base.update(expected)
    return EvalCase(
        id=case_id,
        split="dev",
        tags=["test"],
        input={"message": message},
        expected=base,
        author="drafted",
        reviewed_by="",
    )


def _fake(settings: Settings) -> MissTracker:
    return MissTracker(build_provider(settings))


async def test_one_scenario_runs_end_to_end_on_the_fake_provider_and_writes_a_section(
    settings: Settings, tmp_path: Path
) -> None:
    dataset = Dataset("scenarios", (_case("s1"),), "0" * 64)

    async with stack.open(
        "replay", provider=_fake(settings), settings=settings, database=DATABASE
    ) as eval_stack:
        assert eval_stack.provider is not None
        section = await scenarios.measure(
            dataset, eval_stack, eval_stack.provider, models={"llm": "fake", "judge": "fake"}
        )

    rows = {row.name: row.rate for row in section.rows}
    assert (rows["scenario expectations held"].k, rows["scenario expectations held"].n) == (1, 1)
    assert rows["claims shown"].k > 0
    assert section.failures == []
    assert any("model calls:" in note for note in section.notes)

    report = Report(meta=collect_meta("replay", [dataset], section.models), sections=[section])
    write_report(report, tmp_path, NOW)
    assert "scenario expectations held" in (tmp_path / "latest.md").read_text(encoding="utf-8")


async def test_a_run_reports_what_it_cost_from_the_call_log(settings: Settings) -> None:
    async with stack.open(
        "replay", provider=_fake(settings), settings=settings, database=DATABASE
    ) as eval_stack:
        outcome = await eval_stack.run(MESSAGE)

    assert outcome.status == "COMPLETED"
    assert outcome.offers == 3
    assert outcome.model_calls >= 3
    assert outcome.input_tokens > 0
    assert outcome.latency_ms > 0


async def test_a_message_that_needs_an_answer_is_answered_and_finishes(
    settings: Settings,
) -> None:
    no_state = MESSAGE.replace(", I live in Texas", "")
    assert no_state != MESSAGE

    async with stack.open(
        "replay", provider=_fake(settings), settings=settings, database=DATABASE
    ) as eval_stack:
        asked = await eval_stack.run(no_state)
        answered = await eval_stack.run(no_state, {"state": "TX"})

    assert asked.status == "NEEDS_INPUT"
    assert answered.status == "COMPLETED"
    assert answered.offers == 3


async def test_an_unserved_state_is_a_run_with_no_match(settings: Settings) -> None:
    alaska = MESSAGE.replace("Texas", "Alaska")

    async with stack.open(
        "replay", provider=_fake(settings), settings=settings, database=DATABASE
    ) as eval_stack:
        outcome = await eval_stack.run(alaska)

    assert (outcome.status, outcome.no_match, outcome.offers) == ("COMPLETED", True, 0)


async def test_a_run_that_does_not_settle_in_time_is_timed_out(settings: Settings) -> None:
    async with stack.open(
        "replay",
        provider=_fake(settings),
        settings=settings,
        database=DATABASE,
        wait_s=0.001,
    ) as eval_stack:
        outcome = await eval_stack.run(MESSAGE)

    assert outcome.status == "TIMED_OUT"


async def test_replay_without_recordings_fails_loudly(settings: Settings, tmp_path: Path) -> None:
    dataset = Dataset("scenarios", (_case("s1"), _case("s2")), "0" * 64)

    async with stack.open(
        "replay", cassettes=tmp_path, settings=settings, database=DATABASE
    ) as eval_stack:
        assert eval_stack.provider is not None
        section = await scenarios.measure(
            dataset, eval_stack, eval_stack.provider, models={"llm": "m", "judge": "m"}
        )

    assert section.failures == ["scenarios: 2 of 2 cases not recorded"]


async def test_the_database_is_seeded_once_and_a_second_open_adds_nothing(
    settings: Settings,
) -> None:
    counts: list[tuple[int, int]] = []
    for _ in range(2):
        async with stack.open("offline", settings=settings, database=DATABASE) as eval_stack:
            async with eval_stack.engine.connect() as connection:
                products = (
                    await connection.execute(text("SELECT count(*) FROM loan_products"))
                ).scalar()
                chunks = (
                    await connection.execute(text("SELECT count(*) FROM document_chunks"))
                ).scalar()
            counts.append((int(products or 0), int(chunks or 0)))

    assert counts[0] == counts[1]
    assert counts[0][0] == 51
    assert counts[0][1] > 0


async def test_retrieval_measures_two_inline_cases_over_the_seeded_chunks(
    settings: Settings,
) -> None:
    cases = (
        EvalCase(
            id="r1",
            split="dev",
            tags=["t"],
            input={
                "product": "brindlewick-first-step",
                "query": "Is there a penalty for paying the loan off early?",
            },
            expected={"passage": "There is no prepayment penalty on Brindlewick First Step"},
            author="drafted",
            reviewed_by="",
        ),
        EvalCase(
            id="r2",
            split="dev",
            tags=["t"],
            input={
                "product": "brindlewick-card-clearer",
                "query": "Am I charged if I miss a payment soon after the money arrives?",
            },
            expected={
                "passage": "No late fee is charged if a payment is missed during the first 30"
            },
            author="drafted",
            reviewed_by="",
        ),
    )
    dataset = Dataset("retrieval", cases, "0" * 64)

    async with stack.open("offline", settings=settings, database=DATABASE) as eval_stack:
        parsed, problems = retrieval.parse_dataset(dataset, eval_stack.catalog)
        assert problems == []
        section = await retrieval.measure(dataset, parsed, eval_stack.retriever)

    recall = {row.name: row.rate for row in section.rows}["recall@4"]
    assert (recall.k, recall.n) == (2, 2)


async def test_an_offline_stack_cannot_run_requests(settings: Settings) -> None:
    async with stack.open("offline", settings=settings, database=DATABASE) as eval_stack:
        with pytest.raises(RuntimeError, match="offline"):
            await eval_stack.run(MESSAGE)


async def test_a_live_stack_is_metered_and_logs_its_calls_as_the_service(
    settings: Settings,
) -> None:
    capped = settings.model_copy(update={"llm_daily_call_cap": 2})

    async with stack.open(
        "live", provider=_fake(capped), settings=capped, database=DATABASE
    ) as eval_stack:
        outcome = await eval_stack.run(MESSAGE)
        async with eval_stack.engine.connect() as connection:
            providers_seen = (
                (await connection.execute(text("SELECT DISTINCT provider FROM llm_calls")))
                .scalars()
                .all()
            )
            refused = (
                await connection.execute(
                    text("SELECT count(*) FROM llm_calls WHERE error_code = 'daily_cap_reached'")
                )
            ).scalar()

    assert "gemini" in providers_seen
    assert (refused or 0) > 0
    assert outcome.model_calls == 2
    assert await to_thread.run_sync(partial(stack.calls_left_today, capped, database=DATABASE)) == 0


async def test_a_replay_stack_is_not_metered(settings: Settings) -> None:
    capped = settings.model_copy(update={"llm_daily_call_cap": 1})

    async with stack.open(
        "replay", provider=_fake(capped), settings=capped, database=DATABASE
    ) as eval_stack:
        outcome = await eval_stack.run(MESSAGE)

    assert outcome.model_calls >= 3


def test_the_default_database_is_not_the_one_these_tests_use() -> None:
    assert DATABASE != stack.EVAL_DATABASE


async def test_the_scenarios_suite_over_an_empty_recordings_folder_reports_not_recorded(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through ``run``, with the stack opened over the throwaway database."""
    real_open = stack.open

    def open_here(mode: Mode, **kwargs: Any) -> Any:
        return real_open(mode, settings=settings, database=DATABASE, **kwargs)

    monkeypatch.setattr(stack, "open", open_here)

    section = await to_thread.run_sync(
        scenarios.run, RunRequest("replay", None, DATASETS, tmp_path)
    )

    assert len(section.failures) == 1
    assert re.fullmatch(r"scenarios: \d+ of \d+ cases not recorded", section.failures[0])


async def test_the_services_stay_quiet_while_the_stack_is_open(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    async with stack.open(
        "replay", provider=_fake(settings), settings=settings, database=DATABASE
    ) as eval_stack:
        await eval_stack.run(MESSAGE)

    assert capsys.readouterr().out == ""
