"""The labelling sheet: a CSV of the sentences a report shows, and the labels read back from it."""

import codecs
import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

from proofmatch_evals import cli, labels
from proofmatch_evals.labels import Label, LabelError


def _report(*sentences: dict[str, Any]) -> dict[str, Any]:
    return {
        "sections": [
            {"title": "Scenarios", "rows": [], "notes": [], "failures": []},
            {"title": "Variants", "rows": [], "notes": [], "failures": [], "sentences": sentences},
        ]
    }


def _sentence(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "case_id": "s1",
        "variant": "naive",
        "offer": "o1",
        "sentence": "No fee applies.",
        "passages": ["First passage.", "Second passage."],
    }
    values.update(overrides)
    return values


def _sheet(*rows: dict[str, str]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(labels.COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({name: row.get(name, "") for name in labels.COLUMNS})
    return out.getvalue()


def _row(**overrides: str) -> dict[str, str]:
    values = {
        "case_id": "s1",
        "variant": "naive",
        "offer": "o1",
        "sentence": "No fee applies.",
        "passages": "First passage.",
        "label": "supported",
        "labelled_by": "reviewer",
    }
    values.update(overrides)
    return values


def test_the_sheet_has_the_agreed_columns_and_an_empty_label_for_every_sentence() -> None:
    text = labels.export(_report(_sentence(), _sentence(variant="verified", offer="o2")))

    rows = list(csv.reader(io.StringIO(text)))

    assert rows[0] == [
        "case_id",
        "variant",
        "offer",
        "sentence",
        "passages",
        "label",
        "labelled_by",
    ]
    assert len(rows) == 3
    assert rows[1][:4] == ["s1", "naive", "o1", "No fee applies."]
    assert rows[1][4] == "First passage.\n\nSecond passage."
    assert rows[1][5] == ""
    assert rows[1][6] == ""
    assert rows[2][1:3] == ["verified", "o2"]


def test_a_sheet_with_commas_quotes_and_line_breaks_reads_back_the_same_text() -> None:
    odd = _sentence(sentence='A "quoted", multi\nline sentence.', passages=['One, "two"\nthree'])

    rows = list(csv.DictReader(io.StringIO(labels.export(_report(odd)))))

    assert rows[0]["sentence"] == 'A "quoted", multi\nline sentence.'
    assert rows[0]["passages"] == 'One, "two"\nthree'


def test_the_sheet_ends_lines_with_lf_only() -> None:
    assert "\r" not in labels.export(_report(_sentence()))


def test_a_report_with_no_sentences_has_nothing_to_label() -> None:
    with pytest.raises(LabelError, match="no sentences"):
        labels.export({"sections": [{"title": "Scenarios", "rows": []}]})


def test_labels_are_read_from_the_filled_sheet() -> None:
    sheet = _sheet(_row(), _row(offer="o2", label="Unsupported "), _row(offer="o3", label=""))

    read = labels.import_(sheet)

    assert read == [
        Label("s1", "naive", "o1", "No fee applies.", "supported", "reviewer"),
        Label("s1", "naive", "o2", "No fee applies.", "unsupported", "reviewer"),
    ]


def test_a_label_needs_the_name_of_whoever_gave_it() -> None:
    with pytest.raises(LabelError, match=r"row 2: .*labelled_by"):
        labels.import_(_sheet(_row(labelled_by=" ")))


def test_a_row_without_a_label_needs_no_name() -> None:
    assert labels.import_(_sheet(_row(label="", labelled_by=""))) == []


def test_the_name_is_kept_with_the_label_in_the_store(tmp_path: Path) -> None:
    path = tmp_path / "claims.jsonl"
    labels.save(path, [Label("s1", "naive", "o1", "A.", "supported", "Dana")])

    assert json.loads(path.read_text(encoding="utf-8"))["labelled_by"] == "Dana"
    assert labels.load(path)[0].labelled_by == "Dana"


def test_a_stored_label_without_a_name_is_not_a_label(tmp_path: Path) -> None:
    path = tmp_path / "claims.jsonl"
    path.write_text(
        '{"case_id": "s1", "variant": "naive", "offer": "o1", "sentence": "A.", '
        '"label": "supported"}\n',
        encoding="utf-8",
    )

    with pytest.raises(LabelError, match=r"line 1"):
        labels.load(path)


def test_the_name_is_not_part_of_what_names_a_sentence() -> None:
    first = Label("s1", "naive", "o1", "A.", "supported", "Dana")
    second = Label("s1", "naive", "o1", "A.", "supported", "Eli")

    assert first.identity == second.identity


@pytest.mark.parametrize("value", ["yes", "ok", "partly"])
def test_a_label_that_is_not_one_of_the_three_is_an_error_naming_the_row(value: str) -> None:
    sheet = _sheet(_row(), _row(offer="o2", label=value))

    with pytest.raises(LabelError, match=r"row 3: .*supported, unsupported, contradicted"):
        labels.import_(sheet)


def test_a_variant_that_is_not_known_is_an_error() -> None:
    with pytest.raises(LabelError, match=r"row 2: .*variant"):
        labels.import_(_sheet(_row(variant="other")))


def test_a_sheet_without_the_agreed_columns_is_an_error() -> None:
    with pytest.raises(LabelError, match="columns"):
        labels.import_("case_id,variant\ns1,naive\n")


def test_a_sheet_that_gives_one_sentence_two_labels_is_an_error() -> None:
    sheet = _sheet(_row(label="supported"), _row(label="unsupported"))

    with pytest.raises(LabelError, match=r"row 3: .*twice"):
        labels.import_(sheet)


def test_the_same_label_twice_for_a_sentence_is_read_once() -> None:
    assert len(labels.import_(_sheet(_row(), _row()))) == 1


def test_a_new_label_replaces_the_old_one_for_the_same_sentence() -> None:
    old = [
        Label("s1", "naive", "o1", "A.", "supported", "Dana"),
        Label("s2", "naive", "o1", "B.", "supported", "Dana"),
    ]
    new = [Label("s1", "naive", "o1", "A.", "unsupported", "Eli")]

    merged = labels.merge(old, new)

    assert merged == [
        Label("s1", "naive", "o1", "A.", "unsupported", "Eli"),
        Label("s2", "naive", "o1", "B.", "supported", "Dana"),
    ]


def test_saved_labels_are_read_back_in_a_stable_order(tmp_path: Path) -> None:
    path = tmp_path / "labels" / "claims.jsonl"
    items = [
        Label("s2", "verified", "o1", "B.", "supported", "Dana"),
        Label("s1", "naive", "o2", 'Ü, "A".', "contradicted", "Eli"),
    ]

    labels.save(path, items)

    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    assert [json.loads(line)["case_id"] for line in raw.decode("utf-8").splitlines()] == [
        "s1",
        "s2",
    ]
    assert labels.load(path) == sorted(items, key=lambda item: item.identity)


def test_no_label_file_means_no_labels(tmp_path: Path) -> None:
    assert labels.load(tmp_path / "missing.jsonl") == []


def test_a_label_file_with_a_broken_line_is_an_error_naming_the_line(tmp_path: Path) -> None:
    path = tmp_path / "claims.jsonl"
    path.write_text('{"case_id": "s1"}\n', encoding="utf-8")

    with pytest.raises(LabelError, match=r"claims\.jsonl: line 1"):
        labels.load(path)


def test_the_command_writes_the_sheet_for_a_report(tmp_path: Path) -> None:
    report = tmp_path / "latest.json"
    report.write_text(json.dumps(_report(_sentence())), encoding="utf-8")
    out = tmp_path / "sheet.csv"

    code = cli.main(["labels", "export", "--report", str(report), "--out", str(out)])

    assert code == 0
    assert out.read_text(encoding="utf-8").startswith("case_id,variant,offer,sentence")


def test_the_command_stores_the_labels_of_a_filled_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "labels" / "claims.jsonl"
    monkeypatch.setattr(cli, "LABELS_PATH", store)
    sheet = tmp_path / "sheet.csv"
    sheet.write_text(_sheet(_row(), _row(offer="o2", label="")), encoding="utf-8")

    code = cli.main(["labels", "import", str(sheet)])

    assert code == 0
    assert [item.label for item in labels.load(store)] == ["supported"]
    assert "1" in capsys.readouterr().out


def test_a_sheet_saved_with_a_byte_order_mark_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "claims.jsonl"
    monkeypatch.setattr(cli, "LABELS_PATH", store)
    sheet = tmp_path / "sheet.csv"
    sheet.write_bytes(codecs.BOM_UTF8 + _sheet(_row()).encode("utf-8"))

    assert cli.main(["labels", "import", str(sheet)]) == 0
    assert len(labels.load(store)) == 1


def test_the_command_refuses_a_sheet_with_a_bad_label_and_stores_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "claims.jsonl"
    monkeypatch.setattr(cli, "LABELS_PATH", store)
    sheet = tmp_path / "sheet.csv"
    sheet.write_text(_sheet(_row(label="maybe")), encoding="utf-8")

    code = cli.main(["labels", "import", str(sheet)])

    assert code == 1
    assert not store.exists()
    assert "row 2" in capsys.readouterr().err


def test_the_command_reports_a_report_it_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(
        [
            "labels",
            "export",
            "--report",
            str(tmp_path / "none.json"),
            "--out",
            str(tmp_path / "o.csv"),
        ]
    )

    assert code == 1
    assert "none.json" in capsys.readouterr().err


def test_relative_paths_are_read_from_the_repository_root(tmp_path: Path) -> None:
    assert cli.resolve_path(Path("evals/reports/latest.json")) == (
        cli.REPO_ROOT / "evals" / "reports" / "latest.json"
    )
    assert cli.resolve_path(tmp_path / "x.csv") == tmp_path / "x.csv"
