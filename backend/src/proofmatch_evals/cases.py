"""Datasets: one JSON object per line, checked strictly and hashed by content."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

__all__ = ["SPLITS", "Dataset", "DatasetError", "EvalCase", "Split", "load_dataset"]


Split = Literal["dev", "test"]
SPLITS: tuple[str, ...] = get_args(Split)
_NonEmpty = Annotated[str, StringConstraints(min_length=1)]


class DatasetError(ValueError):
    """A dataset file that cannot be used. The message names the file and the line."""


class EvalCase(BaseModel):
    """One case. ``input`` and ``expected`` take their shape from the suite that reads them."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    id: str
    split: Split
    tags: list[_NonEmpty]
    input: dict[str, Any]
    expected: dict[str, Any]
    author: _NonEmpty
    #: Who checked the expected answer. Empty means nobody has.
    reviewed_by: str


@dataclass(frozen=True, slots=True)
class Dataset:
    name: str
    cases: tuple[EvalCase, ...]
    #: Hex digest of the file's bytes, so a report names the exact data it measured.
    sha256: str

    def reviewed(self) -> "Dataset":
        """The cases somebody has reviewed. The digest still names the whole file."""
        kept = tuple(case for case in self.cases if case.reviewed_by)
        return Dataset(name=self.name, cases=kept, sha256=self.sha256)

    def in_split(self, split: Split | None) -> "Dataset":
        """The cases of one split; the dataset itself for ``None``. The digest still names
        the whole file."""
        if split is None:
            return self
        kept = tuple(case for case in self.cases if case.split == split)
        return Dataset(name=self.name, cases=kept, sha256=self.sha256)


def load_dataset(path: Path) -> Dataset:
    """Read a ``.jsonl`` file. Blank lines are skipped; any other fault raises ``DatasetError``."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise DatasetError(f"{path.name}: cannot read the file ({type(error).__name__})") from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise DatasetError(f"{path.name}: the file is not valid UTF-8") from None

    cases: list[EvalCase] = []
    first_line_of: dict[str, int] = {}
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        case = _parse_line(path.name, number, line)
        if case.id in first_line_of:
            raise DatasetError(
                f"{path.name}: line {number}: duplicate id {case.id!r}"
                f" (first used on line {first_line_of[case.id]})"
            )
        first_line_of[case.id] = number
        cases.append(case)
    return Dataset(name=path.stem, cases=tuple(cases), sha256=hashlib.sha256(raw).hexdigest())


def _parse_line(file_name: str, number: int, line: str) -> EvalCase:
    prefix = f"{file_name}: line {number}: "
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise DatasetError(f"{prefix}not valid JSON ({error.msg})") from None
    if not isinstance(value, dict):
        raise DatasetError(f"{prefix}expected a JSON object")
    try:
        return EvalCase.model_validate(value)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}"
            for detail in error.errors(include_input=False, include_url=False)
        )
        raise DatasetError(f"{prefix}{problems}") from None
