"""The intent suite: field accuracy, invented fields and the questions that still get asked."""

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.adapters.llm.fake_extract import extract_responder
from proofmatch.adapters.llm.replay import RecordingLLMProvider
from proofmatch.application.ports import StructuredRequest
from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.providers import MissTracker, ModeNotSupported
from proofmatch_evals.report import ALL_CASES, MetricRow, Section
from proofmatch_evals.suites import intent
from tests.unit.evals import directions

DATASETS = REPO_ROOT / "evals" / "datasets"
COMPLETE = (
    "I need $8,000 to pay off my cards. I make $4,000 a month, I am employed, "
    "my credit is fair and I live in Texas."
)
COMPLETE_FIELDS = {
    "amount_cents": 800_000,
    "purpose": "debt_consolidation",
    "credit_band": "fair",
    "annual_income_cents": 4_800_000,
    "employment": "employed",
    "state": "TX",
}
ALL_ABSENT = [
    "monthly_debt_cents",
    "preferred_term_months",
    "max_monthly_payment_cents",
    "current_debt_apr",
]


def _case(case_id: str, text: str, **expected: Any) -> EvalCase:
    base: dict[str, Any] = {"fields": {}, "absent": [], "asks": []}
    base.update(expected)
    return EvalCase(
        id=case_id,
        split="dev",
        tags=["test"],
        input={"text": text},
        expected=base,
        author="drafted",
        reviewed_by="",
    )


def _dataset(*cases: EvalCase) -> Dataset:
    return Dataset(name="intent", cases=tuple(cases), sha256="0" * 64)


def _fake() -> MissTracker:
    return MissTracker(FakeLLMProvider({"extract": extract_responder}))


def _rows(section: Section) -> dict[str, MetricRow]:
    """The rows over every case, by the name the suite gives them."""
    return {row.name.removeprefix(ALL_CASES): row for row in section.rows if not row.headline}


def _headline(section: Section) -> dict[str, MetricRow]:
    return {row.name: row for row in section.rows if row.headline}


def _counts(section: Section, name: str) -> tuple[int, int]:
    rate = _rows(section)[name].rate
    return rate.k, rate.n


def _measure(dataset: Dataset, provider: MissTracker | None = None) -> Section:
    return intent.measure(dataset, provider or _fake(), model="test-model")


def test_every_field_read_correctly_scores_and_nothing_is_invented() -> None:
    case = _case("c1", COMPLETE, fields=COMPLETE_FIELDS, absent=ALL_ABSENT)

    section = _measure(_dataset(case))

    for name in COMPLETE_FIELDS:
        assert _counts(section, f"accuracy: {name}") == (1, 1)
    assert _counts(section, "accuracy: all fields") == (6, 6)
    assert _counts(section, "hallucinated fields") == (0, 4)
    assert _counts(section, "correct clarification") == (1, 1)
    assert section.failures == []


def test_a_wrong_value_is_a_wrong_field_and_the_rest_still_count() -> None:
    wrong = {**COMPLETE_FIELDS, "state": "OH", "amount_cents": 900_000}

    section = _measure(_dataset(_case("c1", COMPLETE, fields=wrong)))

    assert _counts(section, "accuracy: state") == (0, 1)
    assert _counts(section, "accuracy: amount_cents") == (0, 1)
    assert _counts(section, "accuracy: credit_band") == (1, 1)
    assert _counts(section, "accuracy: all fields") == (4, 6)


def test_a_field_the_reader_left_out_is_wrong_not_skipped() -> None:
    case = _case("c1", "I need $8,000.", fields={"amount_cents": 800_000, "state": "TX"})

    section = _measure(_dataset(case))

    assert _counts(section, "accuracy: amount_cents") == (1, 1)
    assert _counts(section, "accuracy: state") == (0, 1)


def test_a_field_is_scored_only_over_the_cases_that_expect_it() -> None:
    first = _case("c1", COMPLETE, fields=COMPLETE_FIELDS)
    second = _case("c2", "I need $8,000.", fields={"amount_cents": 800_000})

    section = _measure(_dataset(first, second))

    assert _counts(section, "accuracy: amount_cents") == (2, 2)
    assert _counts(section, "accuracy: state") == (1, 1)


def test_a_rate_is_compared_as_a_number_not_as_text() -> None:
    def reader(request: StructuredRequest) -> Mapping[str, Any]:
        answer = dict(extract_responder(request))
        answer["current_debt_apr"] = {"value": "24.50", "evidence": "24.50%"}
        return answer

    case = _case("c1", "My cards charge 24.50% a year.", fields={"current_debt_apr": "24.5"})

    section = _measure(_dataset(case), MissTracker(FakeLLMProvider({"extract": reader})))

    assert _counts(section, "accuracy: current_debt_apr") == (1, 1)


def _inventing_reader(request: StructuredRequest) -> Mapping[str, Any]:
    answer = dict(extract_responder(request))
    answer["max_monthly_payment"] = {"value": "300", "evidence": "$300"}
    return answer


def test_a_field_set_when_the_case_says_it_is_absent_is_a_hallucination() -> None:
    case = _case(
        "c1",
        "I need $8,000 and my cousin pays $300 for his.",
        fields={"amount_cents": 800_000},
        absent=["max_monthly_payment_cents", "state"],
    )
    provider = MissTracker(FakeLLMProvider({"extract": _inventing_reader}))

    section = _measure(_dataset(case), provider)

    assert _counts(section, "hallucinated fields") == (1, 2)


def test_a_case_with_no_absent_fields_does_not_move_the_hallucination_rate() -> None:
    section = _measure(_dataset(_case("c1", "I need $8,000.", fields={"amount_cents": 800_000})))

    assert _counts(section, "hallucinated fields") == (0, 0)


def test_the_questions_are_right_only_when_the_missing_fields_are_exactly_the_expected_ones() -> (
    None
):
    complete = _case("c1", COMPLETE, fields=COMPLETE_FIELDS, asks=[])
    partial = _case(
        "c2",
        "I need $8,000 for my cards in Texas.",
        fields={"amount_cents": 800_000, "state": "TX"},
        asks=["credit_band", "annual_income", "employment"],
    )
    reordered = _case(
        "c3",
        "I live in Texas.",
        fields={"state": "TX"},
        asks=["employment", "annual_income", "credit_band", "purpose", "amount"],
    )
    too_few = _case("c4", "I live in Texas.", fields={"state": "TX"}, asks=["amount"])

    section = _measure(_dataset(complete, partial, reordered, too_few))

    assert _counts(section, "correct clarification") == (3, 4)


def test_an_unusable_extraction_is_wrong_for_every_field_and_is_not_a_missing_recording() -> None:
    case = _case("c1", COMPLETE, fields=COMPLETE_FIELDS, absent=ALL_ABSENT)
    provider = MissTracker(FakeLLMProvider({}, faults={"extract": "refused"}))

    section = _measure(_dataset(case), provider)

    assert _counts(section, "accuracy: all fields") == (0, 6)
    assert _counts(section, "hallucinated fields") == (0, 4)
    assert section.failures == []
    assert any("no usable extraction" in note for note in section.notes)


def test_recorded_and_unrecorded_cases_are_counted_apart(tmp_path: Path) -> None:
    first = _case("c1", COMPLETE, fields=COMPLETE_FIELDS)
    second = _case("c2", "I need $9,000 for a roof repair in Ohio.", fields={"state": "OH"})
    inner = RecordingLLMProvider(FakeLLMProvider({"extract": extract_responder}), tmp_path)
    _measure(_dataset(first), MissTracker(inner))

    section = _measure(_dataset(first, second), providers.build("replay", tmp_path))

    assert section.failures == ["intent: 1 of 2 cases not recorded"]
    assert _counts(section, "accuracy: state") == (1, 1)
    assert _counts(section, "accuracy: all fields") == (6, 6)


def test_with_nothing_recorded_the_suite_fails_once_with_a_count(tmp_path: Path) -> None:
    cases = [_case(f"c{n}", COMPLETE, fields=COMPLETE_FIELDS) for n in range(3)]

    section = _measure(_dataset(*cases), providers.build("replay", tmp_path))

    assert section.failures == ["intent: 3 of 3 cases not recorded"]
    assert all(row.rate.n == 0 for row in section.rows)
    assert {"accuracy: state", "accuracy: all fields"} <= set(_rows(section))


def test_the_message_is_redacted_before_the_model_sees_it() -> None:
    seen: list[str] = []

    def reader(request: StructuredRequest) -> Mapping[str, Any]:
        seen.extend(block.text for block in request.untrusted)
        return extract_responder(request)

    case = _case(
        "c1",
        "Write to someone@example.com. I need $8,000 and I live in Texas.",
        fields={"state": "TX"},
    )

    _measure(_dataset(case), MissTracker(FakeLLMProvider({"extract": reader})))

    assert len(seen) == 1
    assert "someone@example.com" not in seen[0]
    assert "[EMAIL]" in seen[0]


def test_the_section_names_the_model_and_says_the_cases_are_unreviewed() -> None:
    section = _measure(_dataset(_case("c1", COMPLETE, fields=COMPLETE_FIELDS)))

    assert section.models == {"llm": "test-model"}
    assert section.unreviewed
    assert section.datasets[0].name == "intent"


def test_wrong_cases_are_named_in_the_notes_without_their_text() -> None:
    case = _case("c-wrong", COMPLETE, fields={**COMPLETE_FIELDS, "state": "OH"})

    section = _measure(_dataset(case))

    assert any("c-wrong" in note and "state" in note for note in section.notes)
    assert not any("Texas" in note or "$8,000" in note for note in section.notes)


@pytest.mark.parametrize(
    ("input_", "expected", "message"),
    [
        ({}, {"fields": {}, "absent": [], "asks": []}, "input.text"),
        ({"text": "x"}, {"absent": [], "asks": []}, "expected.fields"),
        ({"text": "x"}, {"fields": {"colour": "red"}, "absent": [], "asks": []}, "colour"),
        ({"text": "x"}, {"fields": {"state": "TX"}, "absent": ["state"], "asks": []}, "state"),
        ({"text": "x"}, {"fields": {}, "absent": ["colour"], "asks": []}, "colour"),
        ({"text": "x"}, {"fields": {}, "absent": [], "asks": ["monthly_debt"]}, "monthly_debt"),
        ({"text": "x"}, {"fields": {"state": True}, "absent": [], "asks": []}, "state"),
    ],
)
def test_a_malformed_case_is_a_failure_and_is_not_counted(
    input_: dict[str, Any], expected: dict[str, Any], message: str
) -> None:
    bad = EvalCase(
        id="bad",
        split="dev",
        tags=["t"],
        input=input_,
        expected=expected,
        author="drafted",
        reviewed_by="",
    )
    good = _case("good", COMPLETE, fields=COMPLETE_FIELDS)

    section = _measure(_dataset(bad, good))

    assert len(section.failures) == 1
    assert section.failures[0].startswith("bad:")
    assert message in section.failures[0]
    assert _counts(section, "accuracy: all fields") == (6, 6)


def test_a_broken_dataset_file_is_one_failure(tmp_path: Path) -> None:
    (tmp_path / "intent.jsonl").write_text("not json\n", encoding="utf-8")

    section = intent.run(RunRequest("replay", None, tmp_path, tmp_path / "cassettes"))

    assert len(section.failures) == 1
    assert "intent.jsonl" in section.failures[0]


def test_offline_cannot_run_the_suite() -> None:
    request = RunRequest("offline", None, DATASETS, REPO_ROOT / "evals" / "cassettes")

    with pytest.raises(ModeNotSupported, match="needs replay or live"):
        intent.run(request)


def test_the_shipped_dataset_is_large_varied_and_every_case_is_well_formed() -> None:
    dataset = load_dataset(DATASETS / "intent.jsonl")

    assert len(dataset.cases) >= 40
    assert {case.author for case in dataset.cases} == {"drafted"}
    assert {case.reviewed_by for case in dataset.cases if case.split == "dev"} == {""}
    assert {case.split for case in dataset.cases} == {"dev", "test"}
    for case in dataset.cases:
        try:
            intent.parse_case(case)
        except DatasetError as error:  # pragma: no cover - names the case that is wrong
            pytest.fail(str(error))
    covered = {tag for case in dataset.cases for tag in case.tags}
    assert {"messy", "missing", "income-period", "contradiction", "slang"} <= covered


def test_the_shipped_dataset_has_no_recordings_in_an_empty_folder(tmp_path: Path) -> None:
    dataset = load_dataset(DATASETS / "intent.jsonl")

    section = intent.run(RunRequest("replay", None, DATASETS, tmp_path))

    total = len(dataset.cases)
    assert section.failures == [f"intent: {total} of {total} cases not recorded"]


def test_the_estimate_is_one_call_for_each_case() -> None:
    dataset = load_dataset(DATASETS / "intent.jsonl")

    assert intent.estimate(DATASETS) == len(dataset.cases)


def test_an_estimate_over_a_broken_dataset_raises_its_error(tmp_path: Path) -> None:
    (tmp_path / "intent.jsonl").write_text("nope\n", encoding="utf-8")

    with pytest.raises(DatasetError, match=r"intent\.jsonl: line 1"):
        intent.estimate(tmp_path)


def test_a_live_pass_reads_through_the_metered_model_and_closes_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "datasets"
    folder.mkdir()
    case = _case("c1", COMPLETE, fields=COMPLETE_FIELDS, absent=ALL_ABSENT)
    (folder / "intent.jsonl").write_text(case.model_dump_json() + "\n", encoding="utf-8")
    closed: list[bool] = []

    async def close() -> None:
        closed.append(True)

    tracker = MissTracker(FakeLLMProvider({"extract": extract_responder}), closer=close)
    built: list[tuple[str, Path]] = []
    metered: list[str] = []

    def build(mode: str, folder: Path, **_: Any) -> MissTracker:
        built.append((mode, folder))
        return tracker

    @asynccontextmanager
    async def fake_metered(mode: str, given: MissTracker, **_: Any) -> AsyncIterator[MissTracker]:
        metered.append(mode)
        assert given is tracker
        yield given

    monkeypatch.setattr(providers, "build", build)
    monkeypatch.setattr(stack, "metered", fake_metered)

    section = intent.run(RunRequest("live", 1, folder, tmp_path / "cassettes"))

    assert section.failures == []
    assert built == [("live", tmp_path / "cassettes" / "intent")]
    assert metered == ["live"]
    assert closed == [True]
    assert _counts(section, "accuracy: all fields") == (6, 6)


def test_a_database_that_cannot_be_reached_is_one_failure_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @asynccontextmanager
    async def unreachable(*args: Any, **kwargs: Any) -> AsyncIterator[MissTracker]:
        raise stack.StackUnavailable("the eval database is not reachable")
        yield _fake()

    monkeypatch.setattr(stack, "metered", unreachable)

    section = intent.run(RunRequest("replay", None, DATASETS, tmp_path))

    assert section.failures == ["the eval database is not reachable"]


def test_every_row_has_the_direction_the_table_gives_it() -> None:
    case = _case("c1", COMPLETE, fields=COMPLETE_FIELDS, absent=ALL_ABSENT)

    directions.check("intent", _measure(_dataset(case)))


def test_headline_rows_are_measured_on_reviewed_cases_only() -> None:
    reviewed = _case("c1", COMPLETE, fields=COMPLETE_FIELDS).model_copy(
        update={"reviewed_by": "someone"}
    )
    other = _case("c2", COMPLETE, fields={**COMPLETE_FIELDS, "state": "OH"})

    section = _measure(_dataset(reviewed, other))

    headline = _headline(section)["accuracy: state"].rate
    assert (headline.k, headline.n) == (1, 1)
    assert _counts(section, "accuracy: state") == (1, 2)


def test_with_no_reviewed_case_the_headline_rows_are_not_measured() -> None:
    section = _measure(_dataset(_case("c1", COMPLETE, fields=COMPLETE_FIELDS)))

    assert all(row.rate.n == 0 for row in _headline(section).values())
    assert section.unreviewed is True


def test_an_extraction_that_gave_nothing_usable_is_an_unusable_answer() -> None:
    broken = MissTracker(FakeLLMProvider({"extract": lambda request: {"nonsense": True}}))
    cases = [_case(f"c{n}", COMPLETE, fields=COMPLETE_FIELDS) for n in range(2)]

    section = _measure(_dataset(*cases), broken)

    assert _counts(section, "unusable answers") == (2, 2)
    assert section.failures == []


def test_a_usable_extraction_is_not_an_unusable_answer() -> None:
    section = _measure(_dataset(_case("c1", COMPLETE, fields=COMPLETE_FIELDS)))

    assert _counts(section, "unusable answers") == (0, 1)
