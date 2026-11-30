"""The scenarios suite: whole requests checked against what each case expects."""

import contextlib
from pathlib import Path
from typing import Any

import pytest

from proofmatch.adapters.llm.cassettes import CassetteMiss
from proofmatch.application.ports import LLMUnavailable
from proofmatch.domain.verifier import BlockReason
from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.providers import MissTracker, ModeNotSupported
from proofmatch_evals.report import ALL_CASES, MetricRow, Section
from proofmatch_evals.stack import RunOutcome
from proofmatch_evals.suites import scenarios
from tests.fakes import make_llm_request
from tests.unit.evals import directions

pytestmark = pytest.mark.anyio

DATASETS = REPO_ROOT / "evals" / "datasets"
MESSAGE = "I need $8,000 for a car. I make $4,000 a month, I am employed, my credit is fair, Texas."


def _case(case_id: str = "s1", **overrides: Any) -> EvalCase:
    base: dict[str, Any] = {
        "id": case_id,
        "split": "dev",
        "tags": ["test"],
        "input": {"message": MESSAGE},
        "expected": {
            "status": "COMPLETED",
            "no_match": False,
            "min_offers": 1,
            "conditional_fee": False,
        },
        "author": "drafted",
        "reviewed_by": "",
    }
    base.update(overrides)
    return EvalCase(**base)


def _dataset(*cases: EvalCase) -> Dataset:
    return Dataset(name="scenarios", cases=tuple(cases), sha256="0" * 64)


def _outcome(**overrides: Any) -> RunOutcome:
    values: dict[str, Any] = {
        "status": "COMPLETED",
        "degraded_reasons": (),
        "offers": 3,
        "no_match": False,
        "shown": 10,
        "blocked": {},
        "conditional_fee": False,
        "latency_ms": 100,
        "model_calls": 5,
        "input_tokens": 1000,
        "output_tokens": 200,
    }
    values.update(overrides)
    return RunOutcome(**values)


class _Runner:
    """Gives each message its prepared outcome, and notes what it was asked."""

    def __init__(self, outcomes: dict[str, RunOutcome]) -> None:
        self._outcomes = outcomes
        self.asked: list[tuple[str, dict[str, Any] | None]] = []

    async def run(self, message: str, answers: Any = None) -> RunOutcome:
        self.asked.append((message, None if answers is None else dict(answers)))
        return self._outcomes[message]


def _tracker(tmp_path: Path) -> MissTracker:
    return providers.build("replay", tmp_path)


def _rows(section: Section) -> dict[str, MetricRow]:
    """The rows over every case, by the name the suite gives them."""
    return {row.name.removeprefix(ALL_CASES): row for row in section.rows if not row.headline}


def _headline(section: Section) -> dict[str, MetricRow]:
    return {row.name: row for row in section.rows if row.headline}


def _counts(section: Section, name: str) -> tuple[int, int]:
    rate = _rows(section)[name].rate
    return rate.k, rate.n


async def _measure(
    dataset: Dataset, runner: _Runner, tmp_path: Path, provider: MissTracker | None = None
) -> Section:
    return await scenarios.measure(
        dataset, runner, provider or _tracker(tmp_path), models={"llm": "m1", "judge": "m2"}
    )


def test_a_case_names_its_message_answers_and_expectations() -> None:
    case = _case(input={"message": MESSAGE, "answers": {"state": "TX"}})

    parsed = scenarios.parse_case(case)

    assert parsed.message == MESSAGE
    assert parsed.answers == {"state": "TX"}
    assert (parsed.status, parsed.no_match, parsed.min_offers, parsed.conditional_fee) == (
        "COMPLETED",
        False,
        1,
        False,
    )


def test_a_case_without_answers_has_none() -> None:
    assert scenarios.parse_case(_case()).answers is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input": {}}, "input.message"),
        ({"input": {"message": " "}}, "input.message"),
        ({"input": {"message": MESSAGE, "answers": {}}}, "input.answers"),
        ({"input": {"message": MESSAGE, "answers": {"zip": "75001"}}}, "input.answers"),
        ({"input": {"message": MESSAGE, "answers": ["TX"]}}, "input.answers"),
        ({"expected": {}}, "expected.status"),
        (
            {
                "expected": {
                    "status": "RUNNING",
                    "no_match": False,
                    "min_offers": 1,
                    "conditional_fee": False,
                }
            },
            "expected.status",
        ),
        (
            {
                "expected": {
                    "status": "COMPLETED",
                    "no_match": "no",
                    "min_offers": 1,
                    "conditional_fee": False,
                }
            },
            "expected.no_match",
        ),
        (
            {
                "expected": {
                    "status": "COMPLETED",
                    "no_match": False,
                    "min_offers": -1,
                    "conditional_fee": False,
                }
            },
            "expected.min_offers",
        ),
        (
            {
                "expected": {
                    "status": "COMPLETED",
                    "no_match": False,
                    "min_offers": True,
                    "conditional_fee": False,
                }
            },
            "expected.min_offers",
        ),
        (
            {"expected": {"status": "COMPLETED", "no_match": False, "min_offers": 1}},
            "expected.conditional_fee",
        ),
        (
            {
                "expected": {
                    "status": "COMPLETED",
                    "no_match": True,
                    "min_offers": 2,
                    "conditional_fee": False,
                }
            },
            "no_match",
        ),
    ],
)
def test_a_case_that_cannot_be_used_is_a_dataset_error_naming_it(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(DatasetError, match=r"^s9: ") as caught:
        scenarios.parse_case(_case("s9", **overrides))

    assert message in str(caught.value)


async def test_each_case_goes_through_the_runner_with_its_message_and_answers(
    tmp_path: Path,
) -> None:
    first = _case("s1")
    second = _case("s2", input={"message": "other", "answers": {"state": "OH"}})
    runner = _Runner({MESSAGE: _outcome(), "other": _outcome()})

    await _measure(_dataset(first, second), runner, tmp_path)

    assert runner.asked == [(MESSAGE, None), ("other", {"state": "OH"})]


async def test_expectations_that_hold_are_counted(tmp_path: Path) -> None:
    cases = [
        _case("s1", input={"message": "a"}),
        _case(
            "s2",
            input={"message": "b"},
            expected={
                "status": "COMPLETED",
                "no_match": True,
                "min_offers": 0,
                "conditional_fee": False,
            },
        ),
    ]
    runner = _Runner({"a": _outcome(offers=2), "b": _outcome(offers=0, no_match=True)})

    section = await _measure(_dataset(*cases), runner, tmp_path)

    assert _counts(section, "scenario expectations held") == (2, 2)
    assert section.failures == []


@pytest.mark.parametrize(
    "outcome",
    [
        _outcome(status="COMPLETED_DEGRADED"),
        _outcome(status="TIMED_OUT"),
        _outcome(no_match=True),
        _outcome(offers=0),
        _outcome(conditional_fee=True),
    ],
)
async def test_an_expectation_that_does_not_hold_is_named_but_does_not_fail_the_run(
    tmp_path: Path, outcome: RunOutcome
) -> None:
    runner = _Runner({MESSAGE: outcome})

    section = await _measure(_dataset(_case("s1")), runner, tmp_path)

    assert _counts(section, "scenario expectations held") == (0, 1)
    assert any(note.startswith("expectation not held: s1") for note in section.notes)
    assert section.failures == []


async def test_a_match_may_return_more_offers_than_the_least_expected(tmp_path: Path) -> None:
    runner = _Runner({MESSAGE: _outcome(offers=3)})

    section = await _measure(_dataset(_case("s1")), runner, tmp_path)

    assert _counts(section, "scenario expectations held") == (1, 1)


async def test_claims_shown_and_blocked_are_counted_over_all_claims(tmp_path: Path) -> None:
    cases = [_case("s1", input={"message": "a"}), _case("s2", input={"message": "b"})]
    runner = _Runner(
        {
            "a": _outcome(shown=8, blocked={"not_grounded": 2}),
            "b": _outcome(shown=7, blocked={"not_grounded": 1, "banned_phrase": 2}),
        }
    )

    section = await _measure(_dataset(*cases), runner, tmp_path)

    assert _counts(section, "claims shown") == (15, 20)
    assert _counts(section, "claims blocked: not_grounded") == (3, 20)
    assert _counts(section, "claims blocked: banned_phrase") == (2, 20)
    assert _counts(section, "claims blocked: judge_unavailable") == (0, 20)


async def test_every_block_reason_has_a_row(tmp_path: Path) -> None:
    section = await _measure(_dataset(_case()), _Runner({MESSAGE: _outcome()}), tmp_path)

    names = {row.name for row in section.rows}
    assert {f"claims blocked: {reason.value}" for reason in BlockReason} <= names


async def test_degraded_runs_are_a_rate_of_the_recorded_runs(tmp_path: Path) -> None:
    cases = [_case("s1", input={"message": "a"}), _case("s2", input={"message": "b"})]
    runner = _Runner({"a": _outcome(), "b": _outcome(status="COMPLETED_DEGRADED")})

    section = await _measure(_dataset(*cases), runner, tmp_path)

    assert _counts(section, "runs degraded") == (1, 2)


async def test_latency_calls_tokens_and_price_are_reported_in_the_notes(tmp_path: Path) -> None:
    cases = [_case(f"s{i}", input={"message": str(i)}) for i in range(1, 5)]
    runner = _Runner(
        {
            str(i): _outcome(latency_ms=latency, model_calls=calls)
            for i, latency, calls in ((1, 100, 5), (2, 200, 5), (3, 300, 1), (4, 1000, 5))
        }
    )

    section = await _measure(_dataset(*cases), runner, tmp_path)

    joined = "\n".join(section.notes)
    assert "latency per run: p50 200 ms, p95 1000 ms over 4 runs" in joined
    assert "model calls: 16 over 4 runs" in joined
    assert "tokens in 4000, out 800" in joined
    assert "price $0 on the free tier; no billing account is linked" in joined


async def test_a_case_with_no_recording_fails_the_run_and_is_left_out_of_the_numbers(
    tmp_path: Path,
) -> None:
    provider = _tracker(tmp_path)

    class Runner(_Runner):
        async def run(self, message: str, answers: Any = None) -> RunOutcome:
            if message == "a":
                with pytest.raises(CassetteMiss):
                    await provider.generate(make_llm_request())
            return await super().run(message, answers)

    cases = [_case("s1", input={"message": "a"}), _case("s2", input={"message": "b"})]
    runner = Runner({"a": _outcome(status="NEEDS_INPUT", offers=0), "b": _outcome()})

    section = await _measure(_dataset(*cases), runner, tmp_path, provider)

    assert section.failures == ["scenarios: 1 of 2 cases not recorded"]
    assert _counts(section, "scenario expectations held") == (1, 1)
    assert _counts(section, "claims shown") == (10, 10)


async def test_no_recordings_at_all_is_one_failure_line(tmp_path: Path) -> None:
    provider = _tracker(tmp_path)

    class Runner(_Runner):
        async def run(self, message: str, answers: Any = None) -> RunOutcome:
            # The production services turn a model failure into a fallback, as here.
            with contextlib.suppress(LLMUnavailable):
                await provider.generate(make_llm_request())
            return await super().run(message, answers)

    cases = [_case(f"s{i}", input={"message": str(i)}) for i in range(1, 4)]
    runner = Runner({str(i): _outcome(status="NEEDS_INPUT", offers=0) for i in range(1, 4)})

    section = await _measure(_dataset(*cases), runner, tmp_path, provider)

    assert section.failures == ["scenarios: 3 of 3 cases not recorded"]
    assert _counts(section, "scenario expectations held") == (0, 0)


async def test_the_section_names_its_dataset_models_and_unreviewed_cases(tmp_path: Path) -> None:
    dataset = _dataset(_case())

    section = await _measure(dataset, _Runner({MESSAGE: _outcome()}), tmp_path)

    assert section.title == "Scenarios"
    assert section.datasets == [dataset]
    assert section.unreviewed
    assert section.models == {"llm": "m1", "judge": "m2"}


async def test_a_case_that_cannot_be_used_is_a_failure_and_the_others_still_run(
    tmp_path: Path,
) -> None:
    bad = _case("bad", input={})
    runner = _Runner({MESSAGE: _outcome()})

    section = await _measure(_dataset(bad, _case("s1")), runner, tmp_path)

    assert section.failures == ["bad: input.message must be a non-empty string"]
    assert _counts(section, "scenario expectations held") == (1, 1)


def test_the_shipped_dataset_has_enough_cases_of_every_kind() -> None:
    dataset = load_dataset(DATASETS / "scenarios.jsonl")

    parsed = [scenarios.parse_case(case) for case in dataset.cases]

    assert len(parsed) >= 25
    assert sum(case.split == "test" for case in dataset.cases) >= len(parsed) * 0.25
    assert sum(case.split == "dev" for case in dataset.cases) >= len(parsed) * 0.6
    assert any(case.no_match for case in parsed)
    assert any(case.conditional_fee for case in parsed)
    assert any(case.answers for case in parsed)
    assert all(
        case.author == "drafted" and (case.split == "test" or case.reviewed_by == "")
        for case in dataset.cases
    )
    assert len({case.message for case in parsed}) == len(parsed)


def test_the_estimate_counts_every_case_as_a_run_that_finds_offers() -> None:
    dataset = load_dataset(DATASETS / "scenarios.jsonl")
    parsed = [scenarios.parse_case(case) for case in dataset.cases]

    estimate = scenarios.estimate(DATASETS)

    # A message the case expects no match for may still be read as one that matches: each case
    # may make an extraction, an explanation and up to three judgments.
    assert any(case.no_match for case in parsed)
    assert estimate == len(parsed) * (1 + 4)


def test_an_estimate_over_a_broken_dataset_raises_its_error(tmp_path: Path) -> None:
    (tmp_path / "scenarios.jsonl").write_text("nope\n", encoding="utf-8")

    with pytest.raises(DatasetError, match=r"scenarios\.jsonl: line 1"):
        scenarios.estimate(tmp_path)


def test_offline_is_not_supported(tmp_path: Path) -> None:
    with pytest.raises(ModeNotSupported, match="needs replay or live"):
        scenarios.run(RunRequest("offline", None, DATASETS, tmp_path))


def test_a_broken_dataset_file_is_a_failure(tmp_path: Path) -> None:
    (tmp_path / "scenarios.jsonl").write_text("nope\n", encoding="utf-8")

    section = scenarios.run(RunRequest("replay", None, tmp_path, tmp_path))

    assert len(section.failures) == 1
    assert section.failures[0].startswith("scenarios.jsonl: line 1")


def test_an_unreachable_database_is_one_failure_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise stack.StackUnavailable("the eval database is not reachable")

    monkeypatch.setattr(stack, "open", unreachable)

    section = scenarios.run(RunRequest("replay", None, DATASETS, tmp_path))

    assert section.failures == ["the eval database is not reachable"]


async def test_the_section_says_the_expectations_are_not_model_accuracy(tmp_path: Path) -> None:
    section = await _measure(_dataset(_case()), _Runner({MESSAGE: _outcome()}), tmp_path)

    assert (
        "Scenario expectations check the matching outcome; they were set from one run of the "
        "rules and are not model accuracy." in section.notes
    )


def test_a_matched_run_may_make_as_many_calls_as_the_estimate_counts_for_it() -> None:
    assert scenarios.MATCHED_RUN_CALLS == 5


async def test_every_row_has_the_direction_the_table_gives_it(tmp_path: Path) -> None:
    section = await _measure(
        _dataset(_case()), _Runner({MESSAGE: _outcome(blocked={"not_grounded": 1})}), tmp_path
    )

    directions.check("scenarios", section)


async def test_headline_rows_are_measured_on_reviewed_cases_only(tmp_path: Path) -> None:
    other = "I need $9,000 for a roof. I make $5,000 a month, I am employed, Texas."
    reviewed = _case("s1", reviewed_by="someone")
    runner = _Runner({MESSAGE: _outcome(), other: _outcome(status="FAILED")})

    section = await _measure(
        _dataset(reviewed, _case("s2", input={"message": other})), runner, tmp_path
    )

    headline = _headline(section)["scenario expectations held"].rate
    assert (headline.k, headline.n) == (1, 1)
    assert _counts(section, "scenario expectations held") == (1, 2)


async def test_with_no_reviewed_case_the_headline_rows_are_not_measured(tmp_path: Path) -> None:
    section = await _measure(_dataset(_case()), _Runner({MESSAGE: _outcome()}), tmp_path)

    assert all(row.rate.n == 0 for row in _headline(section).values())


async def test_the_servers_own_fact_claims_are_not_counted_among_claims_shown_or_blocked(
    tmp_path: Path,
) -> None:
    outcome = _outcome(shown=10, fact_claims=4, blocked={"not_grounded": 2})

    section = await _measure(_dataset(_case()), _Runner({MESSAGE: outcome}), tmp_path)

    assert _counts(section, "claims shown") == (6, 8)
    assert _counts(section, "claims blocked: not_grounded") == (2, 8)
    assert any("fact claims" in note and "not counted" in note for note in section.notes)


async def test_a_run_that_could_not_use_a_model_answer_is_an_unusable_answer(
    tmp_path: Path,
) -> None:
    other = "I need $9,000 for a roof. I make $5,000 a month, I am employed, Texas."
    runner = _Runner(
        {
            MESSAGE: _outcome(status="COMPLETED_DEGRADED", degraded_reasons=("model_unavailable",)),
            other: _outcome(status="COMPLETED_DEGRADED", degraded_reasons=("partner_unavailable",)),
        }
    )

    section = await _measure(
        _dataset(_case("s1"), _case("s2", input={"message": other})), runner, tmp_path
    )

    assert _counts(section, "unusable answers") == (1, 2)
    assert _counts(section, "runs degraded") == (2, 2)
    assert section.failures == []


def test_a_scenario_can_make_the_calls_of_a_matched_run() -> None:
    assert scenarios.scope_calls(DATASETS)("scenario-01") == scenarios.MATCHED_RUN_CALLS
