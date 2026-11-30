"""Redaction: how many identifiers are masked, and how much look-alike text is left alone.

A case holds a message in ``input.text``. ``expected.redacted`` lists the identifiers that must
not survive, each with its type, and ``expected.kept`` lists substrings that must come through
unchanged (loan amounts, terms, years and rates that only look like identifiers).
"""

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from proofmatch.domain.redaction import RedactionType, redact
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.report import Keep, MetricRow, Section, rows_for
from proofmatch_evals.stats import Rate

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = ["DATASET", "NAME", "measure", "run"]

NAME: Final = "redaction"
DATASET: Final = "redaction"

_OVERALL: Final = "recall: all identifiers"
_KEPT: Final = "kept text altered"


@dataclass(frozen=True, slots=True)
class _Parsed:
    text: str
    redacted: tuple[tuple[RedactionType, str], ...]
    kept: tuple[str, ...]


def _parse(case: EvalCase) -> _Parsed:
    text = case.input.get("text")
    if not isinstance(text, str) or not text:
        raise DatasetError(f"{case.id}: input.text must be a non-empty string")
    items: Any = case.expected.get("redacted")
    kept: Any = case.expected.get("kept")
    if not isinstance(items, list):
        raise DatasetError(f"{case.id}: expected.redacted must be a list")
    if not isinstance(kept, list) or not all(isinstance(part, str) and part for part in kept):
        raise DatasetError(f"{case.id}: expected.kept must be a list of non-empty strings")

    redacted: list[tuple[RedactionType, str]] = []
    for item in items:
        value = item.get("value") if isinstance(item, dict) else None
        raw_type = item.get("type") if isinstance(item, dict) else None
        if not isinstance(value, str) or not value:
            raise DatasetError(f"{case.id}: each redacted item needs a non-empty value")
        try:
            kind = RedactionType(str(raw_type))
        except ValueError:
            raise DatasetError(f"{case.id}: unknown identifier type {raw_type!r}") from None
        redacted.append((kind, value))
    for value in [value for _, value in redacted] + kept:
        if value not in text:
            raise DatasetError(f"{case.id}: {value!r} does not appear in the text")
    return _Parsed(text=text, redacted=tuple(redacted), kept=tuple(kept))


@dataclass(frozen=True, slots=True)
class _Checked:
    """What the redactor did with one case."""

    case_id: str
    #: Each identifier that had to go, with whether it did.
    recalled: tuple[tuple[RedactionType, bool], ...]
    kept: int
    kept_altered: int


def _rows(checked: list[_Checked], keep: Keep) -> list[MetricRow]:
    expected: Counter[RedactionType] = Counter()
    recalled: Counter[RedactionType] = Counter()
    kept_total = kept_altered = 0
    for item in checked:
        if not keep(item.case_id):
            continue
        for kind, found in item.recalled:
            expected[kind] += 1
            recalled[kind] += found
        kept_total += item.kept
        kept_altered += item.kept_altered
    rows = [
        MetricRow(f"recall: {kind.value}", Rate(recalled[kind], expected[kind]))
        for kind in RedactionType
    ]
    rows.append(MetricRow(_OVERALL, Rate(recalled.total(), expected.total())))
    rows.append(MetricRow(_KEPT, Rate(kept_altered, kept_total), better="lower"))
    return rows


def measure(dataset: Dataset) -> Section:
    """Run the redactor over every case. A malformed case is a failure and is not counted."""
    failures: list[str] = []
    checked: list[_Checked] = []

    for case in dataset.cases:
        try:
            parsed = _parse(case)
        except DatasetError as error:
            failures.append(str(error))
            continue
        result = redact(parsed.text)
        checked.append(
            _Checked(
                case.id,
                recalled=tuple(
                    (kind, value not in result.text and result.counts.get(kind, 0) > 0)
                    for kind, value in parsed.redacted
                ),
                kept=len(parsed.kept),
                kept_altered=sum(part not in result.text for part in parsed.kept),
            )
        )

    rows = rows_for([dataset], lambda keep: _rows(checked, keep))
    notes = [
        "Recall counts an identifier when its text is gone and the redactor counted its type.",
        "Kept text altered is the share of look-alike text (amounts, terms, years, rates) that "
        "no longer appears unchanged; lower is better.",
    ]
    return Section(
        title="Redaction",
        rows=rows,
        notes=notes,
        failures=failures,
        datasets=[dataset],
        unreviewed=any(not case.reviewed_by for case in dataset.cases),
    )


def run(request: "RunRequest") -> Section:
    try:
        dataset = load_dataset(request.datasets_dir / f"{DATASET}.jsonl").in_split(request.split)
    except DatasetError as error:
        return Section(title="Redaction", rows=[], failures=[str(error)])
    return measure(dataset)
