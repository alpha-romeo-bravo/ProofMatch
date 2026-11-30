"""The redaction suite: recall by identifier type, and look-alikes that must stay."""

import json
from pathlib import Path
from typing import Any

import pytest

from proofmatch.domain.redaction import RedactionType
from proofmatch_evals.cases import Dataset, EvalCase, load_dataset
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.report import ALL_CASES, MetricRow, Section
from proofmatch_evals.suites import redaction
from tests.unit.evals import directions


def _case(
    case_id: str,
    text: str,
    redacted: list[tuple[str, str]],
    kept: list[str],
    *,
    reviewed_by: str = "",
) -> EvalCase:
    return EvalCase(
        id=case_id,
        split="dev",
        tags=["inline"],
        input={"text": text},
        expected={
            "redacted": [{"type": kind, "value": value} for kind, value in redacted],
            "kept": kept,
        },
        author="drafted",
        reviewed_by=reviewed_by,
    )


def _dataset(*cases: EvalCase) -> Dataset:
    return Dataset(name="redaction", cases=cases, sha256="0" * 64)


def _rows(section: Section) -> dict[str, MetricRow]:
    """The rows over every case, by the name the suite gives them."""
    return {row.name.removeprefix(ALL_CASES): row for row in section.rows if not row.headline}


def _headline(section: Section) -> dict[str, MetricRow]:
    return {row.name: row for row in section.rows if row.headline}


def test_every_row_has_the_direction_the_table_gives_it() -> None:
    case = _case("r-1", "Call me on 555-123-4567.", [("phone", "555-123-4567")], ["$12,000"])

    directions.check("redaction", redaction.measure(_dataset(case)))


def test_headline_rows_are_measured_on_reviewed_cases_only() -> None:
    reviewed = _case(
        "r-1", "Call 555-123-4567.", [("phone", "555-123-4567")], [], reviewed_by="someone"
    )
    other = _case("r-2", "Call 555-987-6543.", [("phone", "555-987-6543")], [])

    section = redaction.measure(_dataset(reviewed, other))

    headline = _headline(section)["recall: phone"].rate
    everything = _rows(section)["recall: phone"].rate
    assert (headline.k, headline.n) == (1, 1)
    assert (everything.k, everything.n) == (2, 2)


def test_with_no_reviewed_case_the_headline_rows_are_not_measured() -> None:
    case = _case("r-1", "Call 555-123-4567.", [("phone", "555-123-4567")], ["$5,000"])

    section = redaction.measure(_dataset(case))

    assert all(row.rate.n == 0 for row in _headline(section).values())


def test_a_masked_identifier_counts_as_recalled_and_a_kept_figure_as_kept() -> None:
    case = _case(
        "r-1",
        "Call me on 555-123-4567 about the $12,000 loan over 36 months.",
        [("phone", "555-123-4567")],
        ["$12,000", "36 months"],
    )

    section = redaction.measure(_dataset(case))

    rows = _rows(section)
    assert (rows["recall: phone"].rate.k, rows["recall: phone"].rate.n) == (1, 1)
    assert (rows["recall: all identifiers"].rate.k, rows["recall: all identifiers"].rate.n) == (
        1,
        1,
    )
    assert (rows["kept text altered"].rate.k, rows["kept text altered"].rate.n) == (0, 2)
    assert section.failures == []


def test_an_identifier_the_redactor_leaves_in_place_is_a_miss() -> None:
    case = _case(
        "r-1", "Write to ana at example dot com.", [("email", "ana at example dot com")], []
    )

    rows = _rows(redaction.measure(_dataset(case)))

    assert (rows["recall: email"].rate.k, rows["recall: email"].rate.n) == (0, 1)


def test_a_value_masked_as_another_type_does_not_count_for_the_expected_type() -> None:
    # The social security number is masked, but nothing was counted as a phone number.
    case = _case("r-1", "My SSN is 123-45-6789.", [("phone", "123-45-6789")], [])

    rows = _rows(redaction.measure(_dataset(case)))

    assert (rows["recall: phone"].rate.k, rows["recall: phone"].rate.n) == (0, 1)


def test_kept_text_that_is_masked_counts_against_the_false_positive_rate() -> None:
    first = _case("r-1", "Call 555-123-4567 for $5,000.", [("phone", "555-123-4567")], ["$5,000"])
    second = _case("r-2", "My SSN is 123-45-6789.", [], ["123-45-6789"])

    rows = _rows(redaction.measure(_dataset(first, second)))

    assert (rows["kept text altered"].rate.k, rows["kept text altered"].rate.n) == (1, 2)


def test_every_identifier_type_has_a_row_and_an_unused_one_is_not_measured() -> None:
    case = _case("r-1", "Call 555-123-4567.", [("phone", "555-123-4567")], [])

    rows = _rows(redaction.measure(_dataset(case)))

    for kind in RedactionType:
        assert f"recall: {kind.value}" in rows
    assert rows["recall: card"].rate.n == 0


def test_the_numbers_are_marked_unreviewed_until_every_case_is_reviewed() -> None:
    unreviewed = _case("r-1", "Call 555-123-4567.", [("phone", "555-123-4567")], [])
    reviewed = _case(
        "r-2", "Call 555-123-4567.", [("phone", "555-123-4567")], [], reviewed_by="someone"
    )

    assert redaction.measure(_dataset(unreviewed, reviewed)).unreviewed is True
    assert redaction.measure(_dataset(reviewed)).unreviewed is False


def test_the_dataset_is_attached_to_the_section() -> None:
    dataset = _dataset(_case("r-1", "Call 555-123-4567.", [("phone", "555-123-4567")], []))

    assert redaction.measure(dataset).datasets == [dataset]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input": {"text": 5}}, "text"),
        ({"expected": {"kept": []}}, "redacted"),
        ({"expected": {"redacted": [{"type": "passport", "value": "x"}], "kept": []}}, "passport"),
        ({"expected": {"redacted": [{"type": "phone", "value": "9"}], "kept": []}}, "does not"),
        ({"expected": {"redacted": [], "kept": ["absent"]}}, "does not"),
    ],
)
def test_a_malformed_case_is_a_failure_and_the_other_cases_still_count(
    overrides: dict[str, Any], message: str
) -> None:
    good = _case("good", "Call 555-123-4567.", [("phone", "555-123-4567")], [])
    bad = good.model_copy(update={"id": "bad", **overrides})

    section = redaction.measure(_dataset(bad, good))

    assert len(section.failures) == 1
    assert "bad" in section.failures[0]
    assert message in section.failures[0]
    rows = _rows(section)
    assert (rows["recall: all identifiers"].rate.k, rows["recall: all identifiers"].rate.n) == (
        1,
        1,
    )


def _request(datasets_dir: Path) -> RunRequest:
    return RunRequest(
        mode="offline", planned_calls=None, datasets_dir=datasets_dir, cassettes_dir=datasets_dir
    )


def test_a_missing_dataset_file_is_a_failure_not_a_crash(tmp_path: Path) -> None:
    section = redaction.run(_request(tmp_path))

    assert len(section.failures) == 1
    assert "redaction.jsonl" in section.failures[0]


def test_run_reads_the_dataset_file_named_redaction(tmp_path: Path) -> None:
    case = _case("r-1", "Call 555-123-4567.", [("phone", "555-123-4567")], [])
    (tmp_path / "redaction.jsonl").write_text(
        json.dumps(case.model_dump()) + "\n", encoding="utf-8"
    )

    section = redaction.run(_request(tmp_path))

    assert section.failures == []
    assert [dataset.name for dataset in section.datasets] == ["redaction"]


def test_the_shipped_dataset_is_large_enough_split_and_well_formed() -> None:
    dataset = load_dataset(REPO_ROOT / "evals" / "datasets" / "redaction.jsonl")

    assert len(dataset.cases) >= 24
    dev = sum(case.split == "dev" for case in dataset.cases)
    assert 0.6 <= dev / len(dataset.cases) <= 0.8
    assert {case.author for case in dataset.cases} == {"drafted"}
    assert {case.reviewed_by for case in dataset.cases if case.split == "dev"} == {""}
    kinds = {item["type"] for case in dataset.cases for item in case.expected["redacted"]}
    assert kinds == {kind.value for kind in RedactionType}


def test_the_shipped_dataset_measures_without_failures() -> None:
    dataset = load_dataset(REPO_ROOT / "evals" / "datasets" / "redaction.jsonl")

    section = redaction.measure(dataset)

    assert section.failures == []
    assert section.unreviewed is True
    assert _rows(section)["recall: all identifiers"].rate.n >= 24
