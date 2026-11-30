"""The report model, its two renderings and the writer that puts them on disk."""

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from proofmatch_evals.cases import Dataset
from proofmatch_evals.meta import ReportMeta
from proofmatch_evals.stats import Rate

__all__ = [
    "MetricRow",
    "Report",
    "Section",
    "ShownSentence",
    "render_json",
    "render_markdown",
    "write_report",
]

NOT_MEASURED = "not measured"
SYNTHETIC_LIMITATION = (
    "The datasets are small and synthetic; every partner, product and person in them is made up."
)
UNREVIEWED_LIMITATION = (
    "Some cases have not been reviewed by a person yet; numbers that include them are marked "
    "unreviewed."
)
_EN_DASH = "–"  # noqa: RUF001


@dataclass(frozen=True, slots=True)
class MetricRow:
    name: str
    rate: Rate


@dataclass(frozen=True, slots=True)
class ShownSentence:
    """A sentence a variant showed for an offer, with the passages a person needs to check it."""

    case_id: str
    variant: str
    offer: str
    text: str
    passages: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Section:
    title: str
    rows: list[MetricRow]
    notes: list[str] = field(default_factory=list)
    #: One line per case or gate that did not hold. Any entry fails the run.
    failures: list[str] = field(default_factory=list)
    #: The datasets this section was measured on; the run metadata records them.
    datasets: list[Dataset] = field(default_factory=list)
    #: Whether the numbers include cases nobody has reviewed.
    unreviewed: bool = False
    #: Role (``llm``, ``judge``) to the model id whose answers the section measured.
    models: dict[str, str] = field(default_factory=dict)
    #: The sentences shown, for a person to label. Only the JSON carries them.
    sentences: list[ShownSentence] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Report:
    meta: ReportMeta
    sections: list[Section]

    @property
    def failed(self) -> bool:
        return any(section.failures for section in self.sections)

    @property
    def limitations(self) -> list[str]:
        """What a reader should keep in mind; always starts with the synthetic-data statement."""
        lines = [SYNTHETIC_LIMITATION]
        if any(
            not case.reviewed_by
            for section in self.sections
            for dataset in section.datasets
            for case in dataset.cases
        ):
            lines.append(UNREVIEWED_LIMITATION)
        return lines


def format_rate(rate: Rate) -> str:
    """``k/n 7.5% (2.6 to 19.9%)``, or ``not measured`` when nothing was tried."""
    interval = rate.interval
    if rate.value is None or interval is None:
        return NOT_MEASURED
    return (
        f"{rate.k}/{rate.n} {rate.value * 100:.1f}% "
        f"({interval.low * 100:.1f}{_EN_DASH}{interval.high * 100:.1f}%)"
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Report) -> str:
    meta = report.meta
    lines = [
        "# Eval report",
        "",
        "## Run",
        "",
        f"- Revision: `{meta.git_sha}`",
        f"- Mode: {meta.mode}",
        f"- Verifier: {meta.verifier_version}",
        f"- Ranker: {meta.ranker_version}",
        "- Models: "
        + (", ".join(f"{role} `{name}`" for role, name in meta.models.items()) or "none"),
        "- Prompts: " + (", ".join(meta.prompts) or "none"),
        "- Datasets:" + ("" if meta.datasets else " none"),
    ]
    lines.extend(f"  - {name} `{digest}`" for name, digest in sorted(meta.datasets.items()))
    if not report.sections:
        lines += ["", "No suites were run."]
    for section in report.sections:
        suffix = " (unreviewed)" if section.unreviewed else ""
        lines += ["", f"## {section.title}{suffix}", ""]
        if section.rows:
            lines += ["| Metric | Result |", "| --- | --- |"]
            lines += [f"| {_cell(row.name)} | {format_rate(row.rate)} |" for row in section.rows]
        for heading, items in (("Notes", section.notes), ("Failures", section.failures)):
            if items:
                lines += ["", f"{heading}:", ""]
                lines += [f"- {item}" for item in items]
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in report.limitations]
    return "\n".join(lines).rstrip("\n") + "\n"


def _row_to_dict(row: MetricRow) -> dict[str, Any]:
    interval = row.rate.interval
    return {
        "name": row.name,
        "k": row.rate.k,
        "n": row.rate.n,
        "value": row.rate.value,
        "low": interval.low if interval else None,
        "high": interval.high if interval else None,
    }


def _section_to_dict(section: Section) -> dict[str, Any]:
    data: dict[str, Any] = {
        "title": section.title,
        "rows": [_row_to_dict(row) for row in section.rows],
        "notes": section.notes,
        "failures": section.failures,
        "unreviewed": section.unreviewed,
    }
    if section.sentences:
        data["sentences"] = [
            {
                "case_id": item.case_id,
                "variant": item.variant,
                "offer": item.offer,
                "sentence": item.text,
                "passages": list(item.passages),
            }
            for item in section.sentences
        ]
    return data


def render_json(report: Report) -> str:
    """Sorted keys, two-space indent, one trailing newline."""
    data = {
        "limitations": report.limitations,
        "meta": asdict(report.meta),
        "sections": [_section_to_dict(section) for section in report.sections],
    }
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_report(report: Report, root: Path, now: datetime) -> Path:
    """Write ``<root>/<UTC timestamp>/report.{json,md}`` and copy both to ``<root>/latest.*``.

    Returns the timestamped folder.
    """
    if now.tzinfo is None:
        raise ValueError("now needs a time zone")
    folder = root / now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True, exist_ok=True)
    rendered = {"json": render_json(report), "md": render_markdown(report)}
    for extension, text in rendered.items():
        data = text.encode("utf-8")
        (folder / f"report.{extension}").write_bytes(data)
        (root / f"latest.{extension}").write_bytes(data)
    return folder
