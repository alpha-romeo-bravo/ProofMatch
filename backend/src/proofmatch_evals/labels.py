"""The labelling sheet: the sentences a report shows, for a person to judge, and the labels back.

``export`` writes the sentences of a report as a CSV with an empty ``label`` column. A person
fills it with ``supported``, ``unsupported`` or ``contradicted`` for the sentences they judge, and
puts their name in ``labelled_by`` so that a number built on human labels can say whose they are;
``import_`` reads it back. Labels are kept in one file, one JSON object per line, and replace the
automatic check for the sentence they name. A sentence is named by its case, variant, offer and
text, so a label for a sentence that a run does not show is not applied.
"""

import csv
import io
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from proofmatch_evals.claims_metric import Identity
from proofmatch_evals.meta import REPO_ROOT
from proofmatch_evals.variants import VARIANTS

__all__ = [
    "COLUMNS",
    "LABELS",
    "LABELS_PATH",
    "Label",
    "LabelError",
    "export",
    "import_",
    "load",
    "merge",
    "save",
]

LABELS: Final = ("supported", "unsupported", "contradicted")
COLUMNS: Final = ("case_id", "variant", "offer", "sentence", "passages", "label", "labelled_by")
LABELS_PATH: Final = REPO_ROOT / "evals" / "labels" / "claims.jsonl"
_PASSAGE_BREAK: Final = "\n\n"
_STORED: Final = ("case_id", "variant", "offer", "sentence", "label", "labelled_by")


class LabelError(ValueError):
    """A report or label file that cannot be used. The message says where and why."""


@dataclass(frozen=True, slots=True)
class Label:
    """A person's verdict on one shown sentence."""

    case_id: str
    variant: str
    offer: str
    sentence: str
    label: str
    #: Who gave the label.
    labelled_by: str = ""

    @property
    def identity(self) -> Identity:
        return (self.case_id, self.variant, self.offer, self.sentence)


def export(report: Mapping[str, Any]) -> str:
    """The CSV of every sentence the report's sections show, with an empty label for each."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    count = 0
    for section in report.get("sections", ()):
        for item in section.get("sentences", ()):
            writer.writerow(
                [
                    item["case_id"],
                    item["variant"],
                    item["offer"],
                    item["sentence"],
                    _PASSAGE_BREAK.join(item["passages"]),
                    "",
                    "",
                ]
            )
            count += 1
    if count == 0:
        raise LabelError("the report has no sentences to label")
    return out.getvalue()


def import_(sheet: str) -> list[Label]:
    """The labels a filled sheet holds. A row with no label is skipped; a bad one is an error."""
    reader = csv.DictReader(io.StringIO(sheet, newline=""))
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise LabelError(f"the sheet needs the columns {', '.join(COLUMNS)}")
    found: dict[Identity, Label] = {}
    for number, row in enumerate(reader, start=2):
        value = (row["label"] or "").strip().lower()
        if not value:
            continue
        where = f"row {number}"
        if value not in LABELS:
            raise LabelError(f"{where}: the label must be one of {', '.join(LABELS)}")
        if row["variant"] not in VARIANTS:
            raise LabelError(f"{where}: the variant must be one of {', '.join(VARIANTS)}")
        by = (row["labelled_by"] or "").strip()
        if not by:
            raise LabelError(f"{where}: a label needs the name of who gave it in labelled_by")
        item = Label(row["case_id"], row["variant"], row["offer"], row["sentence"], value, by)
        previous = found.get(item.identity)
        if previous is not None and previous.label != item.label:
            raise LabelError(f"{where}: the sentence is labelled twice, differently")
        found[item.identity] = item
    return list(found.values())


def merge(existing: Iterable[Label], new: Iterable[Label]) -> list[Label]:
    """``existing`` with each of ``new`` added, or put in place of the label of its sentence."""
    merged = {item.identity: item for item in existing}
    merged.update({item.identity: item for item in new})
    return list(merged.values())


def load(path: Path) -> list[Label]:
    """The stored labels; none when the file does not exist."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError):
        raise LabelError(f"{path.name}: the file cannot be read") from None
    items: list[Label] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            if not isinstance(data, dict) or set(data) != set(_STORED):
                raise ValueError
            item = Label(*(data[name] for name in _STORED))
            if not all(isinstance(value, str) for value in data.values()):
                raise ValueError
            if item.label not in LABELS or item.variant not in VARIANTS:
                raise ValueError
            if not item.labelled_by.strip():
                raise ValueError
        except ValueError:
            raise LabelError(f"{path.name}: line {number}: not a label") from None
        items.append(item)
    return items


def save(path: Path, items: Iterable[Label]) -> None:
    """Write the labels, one per line, in a stable order."""
    ordered = sorted(items, key=lambda item: item.identity)
    lines = [
        json.dumps(
            {
                "case_id": item.case_id,
                "variant": item.variant,
                "offer": item.offer,
                "sentence": item.sentence,
                "label": item.label,
                "labelled_by": item.labelled_by,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        for item in ordered
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(lines) + "\n" if lines else "").encode("utf-8"))
