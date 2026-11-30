"""The dataset loader: strict lines, named errors and a stable content hash."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset

_MISSING = object()


def _line(**overrides: Any) -> str:
    case: dict[str, Any] = {
        "id": "a-1",
        "split": "dev",
        "tags": ["basic"],
        "input": {"message": "hello"},
        "expected": {"amount_cents": 1000},
        "author": "writer",
        "reviewed_by": "reviewer",
    }
    case.update(overrides)
    return json.dumps({k: v for k, v in case.items() if v is not _MISSING})


def _write(tmp_path: Path, *lines: str, name: str = "cases.jsonl") -> Path:
    path = tmp_path / name
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return path


def test_a_valid_file_loads_in_order(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id="a"), _line(id="b", split="test"))

    dataset = load_dataset(path)

    assert dataset.name == "cases"
    assert [case.id for case in dataset.cases] == ["a", "b"]
    assert [case.split for case in dataset.cases] == ["dev", "test"]
    assert dataset.cases[0].input == {"message": "hello"}


def test_the_hash_is_the_sha256_of_the_file_and_stable(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id="a"), _line(id="b"))

    first = load_dataset(path)
    second = load_dataset(path)

    assert first.sha256 == second.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_change_to_the_file_changes_the_hash(tmp_path: Path) -> None:
    before = load_dataset(_write(tmp_path, _line(id="a")))
    after = load_dataset(_write(tmp_path, _line(id="a", input={"message": "bye"})))

    assert before.sha256 != after.sha256


def test_blank_lines_are_skipped_but_still_counted(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id="a"), "", "{not json")

    with pytest.raises(DatasetError, match=r"line 3"):
        load_dataset(path)


def test_bad_json_names_the_line(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id="a"), "{not json")

    with pytest.raises(DatasetError, match=r"line 2: .*JSON"):
        load_dataset(path)


def test_a_line_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, "[1, 2]")

    with pytest.raises(DatasetError, match=r"line 1: .*object"):
        load_dataset(path)


def test_a_missing_field_names_the_line_and_field(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id="a"), _line(id="b", expected=_MISSING))

    with pytest.raises(DatasetError, match=r"line 2: .*expected"):
        load_dataset(path)


def test_an_extra_field_names_the_line_and_field(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id="a", surprise=1))

    with pytest.raises(DatasetError, match=r"line 1: .*surprise"):
        load_dataset(path)


def test_a_duplicate_id_names_the_second_line(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id="a"), _line(id="b"), _line(id="a"))

    with pytest.raises(DatasetError, match=r"line 3: .*duplicate.*a"):
        load_dataset(path)


@pytest.mark.parametrize("split", ["train", "", "DEV"])
def test_a_split_other_than_dev_or_test_is_refused(tmp_path: Path, split: str) -> None:
    path = _write(tmp_path, _line(id="a", split=split))

    with pytest.raises(DatasetError, match=r"line 1: .*split"):
        load_dataset(path)


@pytest.mark.parametrize("field", ["tags", "author"])
def test_a_missing_tags_or_author_names_the_line_and_field(tmp_path: Path, field: str) -> None:
    path = _write(tmp_path, _line(id="a"), _line(id="b", **{field: _MISSING}))

    with pytest.raises(DatasetError, match=rf"line 2: .*{field}"):
        load_dataset(path)


def test_an_empty_author_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id="a", author=""))

    with pytest.raises(DatasetError, match=r"line 1: .*author"):
        load_dataset(path)


def test_empty_tags_are_allowed(tmp_path: Path) -> None:
    dataset = load_dataset(_write(tmp_path, _line(id="a", tags=[])))

    assert dataset.cases[0].tags == []


@pytest.mark.parametrize("tags", [[""], ["ok", ""], "basic", [1]])
def test_a_malformed_tags_field_is_refused(tmp_path: Path, tags: Any) -> None:
    path = _write(tmp_path, _line(id="a", tags=tags))

    with pytest.raises(DatasetError, match=r"line 1: .*tags"):
        load_dataset(path)


def test_a_wrongly_typed_field_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, _line(id=5))

    with pytest.raises(DatasetError, match=r"line 1: .*id"):
        load_dataset(path)


def test_a_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_bytes(b"\xff\xfe\x00")

    with pytest.raises(DatasetError, match="UTF-8"):
        load_dataset(path)


def test_a_missing_file_is_a_dataset_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="cannot read"):
        load_dataset(tmp_path / "absent.jsonl")


def test_the_error_names_the_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "{", name="intents.jsonl")

    with pytest.raises(DatasetError, match=r"intents\.jsonl"):
        load_dataset(path)


def test_a_case_is_frozen() -> None:
    case = EvalCase(id="a", split="dev", tags=[], input={}, expected={}, author="w", reviewed_by="")

    with pytest.raises(ValueError, match="frozen"):
        case.id = "b"  # type: ignore[misc]


def test_reviewed_drops_cases_without_a_reviewer(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _line(id="a", reviewed_by="someone"),
        _line(id="b", reviewed_by=""),
        _line(id="c", reviewed_by="someone"),
    )
    dataset = load_dataset(path)

    reviewed = dataset.reviewed()

    assert isinstance(reviewed, Dataset)
    assert [case.id for case in reviewed.cases] == ["a", "c"]
    assert reviewed.name == dataset.name
    assert reviewed.sha256 == dataset.sha256
    assert len(dataset.cases) == 3
