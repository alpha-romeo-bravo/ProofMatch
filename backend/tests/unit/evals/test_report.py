"""The run metadata, the report model and the writer that puts it on disk."""

import dataclasses
import hashlib
import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from proofmatch.domain.ranker import RANKER_VERSION
from proofmatch.domain.verifier import VERIFIER_VERSION
from proofmatch_evals import meta as meta_module
from proofmatch_evals.cases import Dataset, EvalCase
from proofmatch_evals.meta import ReportMeta, collect_meta
from proofmatch_evals.report import (
    ALL_CASES,
    MetricRow,
    Report,
    Section,
    ShownSentence,
    render_markdown,
    rows_for,
    write_report,
)
from proofmatch_evals.stats import Rate

NOW = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)


def _meta(**overrides: Any) -> ReportMeta:
    values: dict[str, Any] = {
        "git_sha": "a" * 40,
        "mode": "replay",
        "datasets": {"intents": "b" * 64},
        "models": {"llm": "model-a", "judge": "model-b"},
        "prompts": {"extract.v1": "c" * 64, "judge.v1": "d" * 64},
        "verifier_version": "verifier.v9",
        "ranker_version": "ranker.v9",
    }
    values.update(overrides)
    return ReportMeta(**values)


def _report(sections: list[Section] | None = None) -> Report:
    return Report(meta=_meta(), sections=sections or [])


def test_a_rate_renders_as_counts_percentage_and_interval() -> None:
    section = Section(title="Extraction", rows=[MetricRow("amount", Rate(3, 40))])

    text = render_markdown(_report([section]))

    assert "3/40 7.5% (2.6–19.9%)" in text  # noqa: RUF001
    assert "## Extraction" in text
    assert "amount" in text


def test_a_rate_over_nothing_renders_as_not_measured() -> None:
    section = Section(title="Extraction", rows=[MetricRow("term", Rate(0, 0))])

    text = render_markdown(_report([section]))

    assert "not measured" in text
    assert "0/0" not in text


def test_the_meta_block_includes_every_field() -> None:
    meta = _meta()

    text = render_markdown(Report(meta=meta, sections=[]))

    assert {field.name for field in dataclasses.fields(meta)} == {
        "git_sha",
        "mode",
        "datasets",
        "models",
        "prompts",
        "verifier_version",
        "ranker_version",
        "run_at",
    }
    for expected in (
        "a" * 40,
        "replay",
        "intents",
        "b" * 64,
        "model-a",
        "model-b",
        "extract.v1",
        "judge.v1",
        "verifier.v9",
        "ranker.v9",
    ):
        assert expected in text


def test_notes_and_failures_are_listed() -> None:
    section = Section(
        title="Judging",
        rows=[],
        notes=["two cases skipped"],
        failures=["case c-4: expected pass"],
    )

    text = render_markdown(_report([section]))

    assert "- two cases skipped" in text
    assert "- case c-4: expected pass" in text


LIMITATION = (
    "The datasets are small and synthetic; every partner, product and person in them is made up."
)
UNREVIEWED = (
    "Some cases have not been reviewed by a person yet; numbers that include them are marked "
    "unreviewed."
)


def _dataset(*reviewers: str) -> Dataset:
    cases = tuple(
        EvalCase(
            id=f"c{index}",
            split="dev",
            tags=[],
            input={},
            expected={},
            author="writer",
            reviewed_by=reviewer,
        )
        for index, reviewer in enumerate(reviewers)
    )
    return Dataset(name="intents", cases=cases, sha256="e" * 64)


def test_limitations_are_always_rendered_last() -> None:
    section = Section(title="Extraction", rows=[], notes=["a note"], failures=["a failure"])

    text = render_markdown(_report([section]))

    assert text.splitlines()[-1] == f"- {LIMITATION}"
    assert text.rindex("## Limitations") > text.rindex("a failure")
    assert UNREVIEWED not in text


def test_limitations_are_rendered_for_a_report_without_sections() -> None:
    text = render_markdown(_report())

    assert "## Limitations" in text
    assert f"- {LIMITATION}" in text


def test_a_dataset_with_unreviewed_cases_adds_the_review_limitation() -> None:
    section = Section(title="Extraction", rows=[], datasets=[_dataset("someone", "")])

    report = _report([section])
    text = render_markdown(report)

    assert report.limitations == [LIMITATION, UNREVIEWED]
    assert text.splitlines()[-2:] == [f"- {LIMITATION}", f"- {UNREVIEWED}"]


def test_fully_reviewed_datasets_add_no_review_limitation() -> None:
    section = Section(title="Extraction", rows=[], datasets=[_dataset("someone")])

    assert _report([section]).limitations == [LIMITATION]


def test_an_unreviewed_section_is_marked_in_its_heading() -> None:
    marked = Section(title="Extraction", rows=[], unreviewed=True)
    plain = Section(title="Judging", rows=[])

    text = render_markdown(_report([marked, plain]))

    assert "\n## Extraction (unreviewed)\n" in text
    assert "\n## Judging\n" in text


def test_limitations_are_in_the_json(tmp_path: Path) -> None:
    section = Section(title="Extraction", rows=[], datasets=[_dataset("")], unreviewed=True)

    folder = write_report(_report([section]), tmp_path, NOW)
    loaded = json.loads((folder / "report.json").read_text(encoding="utf-8"))

    assert loaded["limitations"] == [LIMITATION, UNREVIEWED]
    assert loaded["sections"][0]["unreviewed"] is True


def test_a_report_without_sections_says_so() -> None:
    assert "No suites were run." in render_markdown(_report())


def test_write_report_writes_a_timestamped_folder_and_latest_copies(tmp_path: Path) -> None:
    section = Section(title="Extraction", rows=[MetricRow("amount", Rate(3, 40))])

    folder = write_report(_report([section]), tmp_path, NOW)

    assert folder == tmp_path / "20260304T050607Z"
    assert (folder / "report.json").is_file()
    assert (folder / "report.md").is_file()
    assert (tmp_path / "latest.json").read_bytes() == (folder / "report.json").read_bytes()
    assert (tmp_path / "latest.md").read_bytes() == (folder / "report.md").read_bytes()


def test_the_json_is_sorted_two_space_lf_with_a_trailing_newline(tmp_path: Path) -> None:
    section = Section(title="Extraction", rows=[MetricRow("amount", Rate(3, 40))])

    folder = write_report(_report([section]), tmp_path, NOW)
    raw = (folder / "report.json").read_bytes()
    text = raw.decode("utf-8")

    assert b"\r" not in raw
    assert text.endswith("}\n")
    assert not text.endswith("\n\n")
    assert text.startswith('{\n  "limitations": [')
    loaded = json.loads(text)
    assert text == json.dumps(loaded, indent=2, sort_keys=True) + "\n"
    assert list(loaded) == sorted(loaded)
    row = loaded["sections"][0]["rows"][0]
    assert row["name"] == "amount"
    assert row["k"] == 3
    assert row["n"] == 40
    assert row["value"] == 0.075
    assert 0.025 < row["low"] < 0.027
    assert loaded["meta"]["git_sha"] == "a" * 40


def test_an_unmeasured_row_has_null_value_and_bounds(tmp_path: Path) -> None:
    section = Section(title="Extraction", rows=[MetricRow("term", Rate(0, 0))])

    folder = write_report(_report([section]), tmp_path, NOW)
    row = json.loads((folder / "report.json").read_text(encoding="utf-8"))["sections"][0]["rows"][0]

    assert row == {
        "better": "higher",
        "headline": True,
        "high": None,
        "k": 0,
        "low": None,
        "n": 0,
        "name": "term",
        "value": None,
    }


def test_the_markdown_has_lf_endings_and_one_trailing_newline(tmp_path: Path) -> None:
    folder = write_report(_report(), tmp_path, NOW)
    raw = (folder / "report.md").read_bytes()

    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    assert not raw.endswith(b"\n\n")


def test_the_folder_name_uses_utc(tmp_path: Path) -> None:
    local = datetime(2026, 3, 4, 7, 6, 7, tzinfo=timezone(timedelta(hours=2)))

    assert write_report(_report(), tmp_path, local).name == "20260304T050607Z"


def test_a_time_without_a_zone_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="time zone"):
        write_report(_report(), tmp_path, datetime(2026, 3, 4, 5, 6, 7))


def test_the_root_is_created_when_absent(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "reports"

    write_report(_report(), root, NOW)

    assert (root / "latest.json").is_file()


def test_a_newer_report_replaces_the_latest_copies(tmp_path: Path) -> None:
    write_report(_report(), tmp_path, NOW)
    second = write_report(
        Report(meta=_meta(mode="offline"), sections=[]), tmp_path, NOW + timedelta(seconds=1)
    )

    assert json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))["meta"]["mode"] == (
        "offline"
    )
    assert (tmp_path / "20260304T050607Z").is_dir()
    assert second.is_dir()


# ---- collect_meta ----


def test_meta_records_the_shipped_versions_and_prompts() -> None:
    meta = collect_meta("offline", [])

    assert meta.mode == "offline"
    assert meta.verifier_version == VERIFIER_VERSION
    assert meta.ranker_version == RANKER_VERSION
    assert list(meta.prompts) == sorted(meta.prompts)
    assert {"extract.v1", "explain.v1", "judge.v1", "followup.v1"} <= set(meta.prompts)
    assert all(not prompt.endswith(".md") for prompt in meta.prompts)


def test_meta_records_the_comparison_prompt_and_a_hash_of_every_prompt_text() -> None:
    meta = collect_meta("offline", [])

    assert "naive.v1" in meta.prompts
    shipped = Path(meta_module.__file__).parent.parent / "proofmatch" / "prompts" / "judge.v1.md"
    assert meta.prompts["judge.v1"] == hashlib.sha256(shipped.read_bytes()).hexdigest()
    assert all(len(digest) == 64 for digest in meta.prompts.values())


def test_a_prompt_whose_text_changes_without_a_rename_changes_its_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = tmp_path / "prompts"
    folder.mkdir()
    (folder / "x.v1.md").write_text("first", encoding="utf-8")
    monkeypatch.setattr(meta_module, "_PROMPT_FOLDERS", (folder,))
    before = collect_meta("offline", []).prompts

    (folder / "x.v1.md").write_text("second", encoding="utf-8")
    after = collect_meta("offline", []).prompts

    assert list(before) == list(after) == ["x.v1"]
    assert before != after


def test_meta_records_each_dataset_by_name_and_hash() -> None:
    datasets = [Dataset(name="intents", cases=(), sha256="c" * 64)]

    assert collect_meta("replay", datasets).datasets == {"intents": "c" * 64}


def test_meta_reads_the_model_ids_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "PROOFMATCH_ENV": "test",
        "DATABASE_URL": "postgresql+asyncpg://u:p@localhost/db",
        "REDIS_URL": "redis://localhost:6379/0",
        "PARTNER_SIM_URL": "http://localhost:8100",
        "SESSION_SECRET": "s" * 32,
        "PROOFMATCH_LLM_MODEL": "model-x",
        "PROOFMATCH_JUDGE_MODEL": "model-y",
    }.items():
        monkeypatch.setenv(name, value)

    assert collect_meta("offline", []).models == {"llm": "model-x", "judge": "model-y"}


def test_meta_records_unknown_models_when_settings_do_not_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken() -> object:
        raise ValueError("settings do not load")

    monkeypatch.setattr(meta_module, "Settings", broken)

    assert collect_meta("offline", []).models == {"llm": "unknown", "judge": "unknown"}


def test_given_models_are_recorded_as_given() -> None:
    meta = collect_meta("offline", [], models={"llm": "m1"})

    assert meta.models == {"llm": "m1"}


def test_a_run_that_measured_no_model_records_none() -> None:
    assert collect_meta("offline", [], models={}).models == {}


def test_the_git_sha_comes_from_rev_parse_with_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen["args"] = args
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(args, 0, stdout="f" * 40 + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert collect_meta("offline", []).git_sha == "f" * 40
    assert seen["args"][1:] == ["rev-parse", "HEAD"]
    assert seen["kwargs"]["timeout"] > 0


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.TimeoutExpired(cmd="git", timeout=1),
        FileNotFoundError("git"),
        OSError("blocked"),
    ],
)
def test_the_git_sha_falls_back_to_unknown(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise failure

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert collect_meta("offline", []).git_sha == "unknown"


def test_the_git_sha_is_unknown_when_rev_parse_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 128, stdout="", stderr="fatal")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert collect_meta("offline", []).git_sha == "unknown"


def test_the_git_sha_is_unknown_when_the_output_is_not_a_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 0, stdout="not a sha\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert collect_meta("offline", []).git_sha == "unknown"


def test_the_sentences_a_section_shows_are_in_the_json_with_their_passages(tmp_path: Path) -> None:
    sentence = ShownSentence("s1", "naive", "o1", "A sentence.", ("passage one", "passage two"))
    section = Section(title="Variants", rows=[], sentences=[sentence])

    folder = write_report(_report([section]), tmp_path, NOW)
    loaded = json.loads((folder / "report.json").read_text(encoding="utf-8"))

    assert loaded["sections"][0]["sentences"] == [
        {
            "case_id": "s1",
            "variant": "naive",
            "offer": "o1",
            "sentence": "A sentence.",
            "passages": ["passage one", "passage two"],
        }
    ]
    assert "A sentence." not in render_markdown(_report([section]))


def test_a_section_without_sentences_has_no_sentences_entry_in_the_json(tmp_path: Path) -> None:
    folder = write_report(_report([Section(title="Extraction", rows=[])]), tmp_path, NOW)

    loaded = json.loads((folder / "report.json").read_text(encoding="utf-8"))

    assert "sentences" not in loaded["sections"][0]


# ---- the date, direction and headline of a row ----


def test_a_row_is_higher_is_better_and_a_headline_unless_its_suite_says_otherwise() -> None:
    row = MetricRow("amount", Rate(3, 40))

    assert (row.better, row.headline) == ("higher", True)


def test_the_date_of_a_run_is_written_from_the_time_given(tmp_path: Path) -> None:
    folder = write_report(_report(), tmp_path, NOW)

    loaded = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    markdown = (folder / "report.md").read_text(encoding="utf-8")

    assert loaded["meta"]["run_at"] == "2026-03-04T05:06:07Z"
    assert "- Date: 2026-03-04T05:06:07Z" in markdown
    assert (tmp_path / "latest.md").read_text(encoding="utf-8") == markdown


def test_the_date_is_in_utc_whatever_zone_the_time_came_in(tmp_path: Path) -> None:
    local = datetime(2026, 3, 4, 7, 6, 7, tzinfo=timezone(timedelta(hours=2)))

    folder = write_report(_report(), tmp_path, local)

    loaded = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert loaded["meta"]["run_at"] == "2026-03-04T05:06:07Z"


def test_the_json_row_carries_its_direction_and_whether_it_is_a_headline(tmp_path: Path) -> None:
    section = Section(
        title="Extraction",
        rows=[
            MetricRow("a", Rate(1, 2), better="lower"),
            MetricRow(f"{ALL_CASES}a", Rate(1, 2), better="lower", headline=False),
        ],
    )

    folder = write_report(_report([section]), tmp_path, NOW)
    rows = json.loads((folder / "report.json").read_text(encoding="utf-8"))["sections"][0]["rows"]

    assert [(row["better"], row["headline"]) for row in rows] == [
        ("lower", True),
        ("lower", False),
    ]


def test_headline_rows_and_all_case_rows_are_two_tables() -> None:
    section = Section(
        title="Extraction",
        rows=[
            MetricRow("amount", Rate(0, 0)),
            MetricRow(f"{ALL_CASES}amount", Rate(3, 4), headline=False),
        ],
        unreviewed=True,
    )

    text = render_markdown(_report([section]))

    assert "\n## Extraction (unreviewed)\n" in text
    assert "Reviewed cases:" in text
    assert "All cases, reviewed or not:" in text
    assert text.index("Reviewed cases:") < text.index("| amount |")
    assert text.index("| amount |") < text.index("All cases, reviewed or not:")
    assert text.index("All cases, reviewed or not:") < text.index("| all cases: amount |")


def test_a_section_with_only_headline_rows_has_one_plain_table() -> None:
    section = Section(title="Ranking", rows=[MetricRow("order", Rate(1, 1))])

    text = render_markdown(_report([section]))

    assert "Reviewed cases:" not in text
    assert "All cases, reviewed or not:" not in text
    assert "| order | 1/1 100.0%" in text


def _dataset_of(*reviewers: str) -> Dataset:
    return _dataset(*reviewers)


def test_rows_for_measures_reviewed_cases_first_and_every_case_after() -> None:
    seen: list[list[str]] = []

    def build(keep: Callable[[str], bool]) -> list[MetricRow]:
        ids = [case_id for case_id in ("c0", "c1", "c2") if keep(case_id)]
        seen.append(ids)
        return [MetricRow("found", Rate(len(ids), 3), better="lower")]

    rows = rows_for([_dataset_of("someone", "", "other")], build)

    assert seen == [["c0", "c2"], ["c0", "c1", "c2"]]
    assert [(r.name, r.rate.k, r.better, r.headline) for r in rows] == [
        ("found", 2, "lower", True),
        (f"{ALL_CASES}found", 3, "lower", False),
    ]


def test_with_no_reviewed_case_the_headline_rows_are_measured_on_nothing() -> None:
    rows = rows_for(
        [_dataset_of("", "")],
        lambda keep: [MetricRow("found", Rate(sum(keep(c) for c in ("c0", "c1")), 2))],
    )

    assert rows[0].rate.k == 0


def test_a_prompt_folder_that_is_missing_is_recorded_as_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = tmp_path / "prompts"
    folder.mkdir()
    (folder / "x.v1.md").write_text("text", encoding="utf-8")
    monkeypatch.setattr(meta_module, "_PROMPT_FOLDERS", (folder, tmp_path / "absent"))

    prompts = collect_meta("offline", []).prompts

    assert prompts["x.v1"] == hashlib.sha256(b"text").hexdigest()
    assert prompts["unknown"] == "unknown"


def test_no_prompt_folder_at_all_is_one_unknown_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(meta_module, "_PROMPT_FOLDERS", (tmp_path / "absent",))

    assert collect_meta("offline", []).prompts == {"unknown": "unknown"}
