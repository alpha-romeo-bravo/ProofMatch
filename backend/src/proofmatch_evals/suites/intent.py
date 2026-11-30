"""Intent extraction: whether a message becomes the right fields, and only those.

A case holds a message in ``input.text``. ``expected.fields`` gives the value of each field the
message states, spelled as a stored intent spells it (cents as whole numbers, a rate as a
decimal string, an enum as its value). ``expected.absent`` lists fields the message does not
support, so a value there was invented. ``expected.asks`` lists the required fields that must
still be missing, which are the ones the person is asked about.

Each message goes through the production path: redaction, then extraction with the model's
answer checked against the message. The answers come from recordings, so a case with none is
counted as not recorded and fails the suite; a case whose extraction fails for another reason
counts as wrong.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, Split, load_dataset
from proofmatch_evals.providers import ModeNotSupported, Scoped
from proofmatch_evals.report import Keep, MetricRow, Section, rows_for
from proofmatch_evals.stats import Rate
from proofmatch_evals.suites.reading import FIELDS, REQUIRED, read_messages_async

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "DATASET",
    "NAME",
    "ParsedCase",
    "estimate",
    "measure",
    "measure_async",
    "parse_case",
    "run",
]

NAME: Final = "intent"
DATASET: Final = "intent"
TITLE: Final = "Intent extraction"

_OVERALL: Final = "accuracy: all fields"
_INVENTED: Final = "hallucinated fields"
_ASKS: Final = "correct clarification"
_UNUSABLE: Final = "unusable answers"
_MAX_CASES_NAMED: Final = 5


@dataclass(frozen=True, slots=True)
class ParsedCase:
    case_id: str
    text: str
    fields: dict[str, int | str]
    absent: tuple[str, ...]
    asks: frozenset[str]


def _names(case: EvalCase, entry: str, allowed: Sequence[str]) -> list[str]:
    value: Any = case.expected.get(entry)
    if not isinstance(value, list):
        raise DatasetError(f"{case.id}: expected.{entry} must be a list")
    for name in value:
        if name not in allowed:
            raise DatasetError(f"{case.id}: expected.{entry} names {name!r}, which is not allowed")
    return [str(name) for name in value]


def parse_case(case: EvalCase) -> ParsedCase:
    """Check a case's shape. A case that cannot be used is a ``DatasetError`` naming it."""
    text = case.input.get("text")
    if not isinstance(text, str) or not text.strip():
        raise DatasetError(f"{case.id}: input.text must be a non-empty string")
    raw: Any = case.expected.get("fields")
    if not isinstance(raw, dict):
        raise DatasetError(f"{case.id}: expected.fields must be an object")
    fields: dict[str, int | str] = {}
    for name, value in raw.items():
        if name not in FIELDS:
            raise DatasetError(f"{case.id}: expected.fields names {name!r}, which is not a field")
        if isinstance(value, bool) or not isinstance(value, int | str):
            raise DatasetError(f"{case.id}: expected.fields.{name} must be a number or a string")
        fields[name] = value
    absent = _names(case, "absent", FIELDS)
    for name in absent:
        if name in fields:
            raise DatasetError(f"{case.id}: {name} is both expected and absent")
    asks = _names(case, "asks", REQUIRED)
    return ParsedCase(case.id, text, fields, tuple(absent), frozenset(asks))


@dataclass(frozen=True, slots=True)
class _Scored:
    """How one recorded case was read."""

    case_id: str
    #: For each field the case expects: whether the reading got it.
    fields: dict[str, bool]
    #: The fields the case says are absent, and how many of them the model set anyway.
    absent: int
    invented: int
    #: Whether the fields still missing are exactly the expected ones.
    right_question: bool
    #: Whether the extraction gave nothing usable.
    unusable: bool


def _rows(scored: list[_Scored], present: set[str], keep: Keep) -> list[MetricRow]:
    kept = [item for item in scored if keep(item.case_id)]
    tries = {name: sum(name in item.fields for item in kept) for name in FIELDS}
    hits = {name: sum(item.fields.get(name, False) for item in kept) for name in FIELDS}
    rows = [
        MetricRow(f"accuracy: {name}", Rate(hits[name], tries[name]), better="higher")
        for name in FIELDS
        if name in present
    ]
    rows.append(MetricRow(_OVERALL, Rate(sum(hits.values()), sum(tries.values())), better="higher"))
    rows.append(
        MetricRow(
            _INVENTED,
            Rate(sum(item.invented for item in kept), sum(item.absent for item in kept)),
            better="lower",
        )
    )
    rows.append(
        MetricRow(
            _ASKS, Rate(sum(item.right_question for item in kept), len(kept)), better="higher"
        )
    )
    rows.append(
        MetricRow(_UNUSABLE, Rate(sum(item.unusable for item in kept), len(kept)), better="lower")
    )
    return rows


def _matches(name: str, actual: Any, expected: int | str) -> bool:
    if actual is None:
        return False
    if name == "current_debt_apr":
        try:
            return Decimal(str(actual)) == Decimal(str(expected))
        except InvalidOperation:
            return False
    return bool(actual == expected)


def _named(items: list[str], what: str) -> list[str]:
    shown = items[:_MAX_CASES_NAMED]
    more = len(items) - len(shown)
    return [f"{what} {item}" for item in shown] + (
        [f"{what}: {more} more cases not named"] if more else []
    )


def measure(dataset: Dataset, provider: Scoped, *, model: str) -> Section:
    """``measure_async`` for a caller that is not in an event loop."""
    return asyncio.run(measure_async(dataset, provider, model=model))


async def measure_async(dataset: Dataset, provider: Scoped, *, model: str) -> Section:
    """Read every case through the production path and score what came out."""
    parsed: list[ParsedCase] = []
    failures: list[str] = []
    for case in dataset.cases:
        try:
            parsed.append(parse_case(case))
        except DatasetError as error:
            failures.append(str(error))

    messages = [(item.case_id, item.text) for item in parsed]
    readings = await read_messages_async(NAME, messages, provider, model)
    recorded = [item for item in parsed if not provider.missed(item.case_id)]
    unrecorded = len(parsed) - len(recorded)
    if unrecorded:
        failures.append(f"{NAME}: {unrecorded} of {len(parsed)} cases not recorded")

    wrong: list[str] = []
    made_up: list[str] = []
    off_questions: list[str] = []
    scored: list[_Scored] = []

    for item in recorded:
        reading = readings[item.case_id]
        plain = reading.plain or {}
        found = {
            name: _matches(name, plain.get(name), expected)
            for name, expected in item.fields.items()
        }
        misses = [name for name, right in found.items() if not right]
        if misses:
            wrong.append(f"{item.case_id}: {', '.join(misses)}")
        extra = [name for name in item.absent if plain.get(name) is not None]
        if extra:
            made_up.append(f"{item.case_id}: {', '.join(extra)}")
        right_question = reading.missing == item.asks
        if not right_question:
            off_questions.append(item.case_id)
        scored.append(
            _Scored(
                item.case_id,
                found,
                absent=len(item.absent),
                invented=len(extra),
                right_question=right_question,
                unusable=reading.plain is None,
            )
        )
    unusable = sum(item.unusable for item in scored)

    present = {name for item in parsed for name in item.fields}
    rows = rows_for([dataset], lambda keep: _rows(scored, present, keep))

    notes = [
        "A field counts as invented when the model's answer set it although the message does "
        "not support it; the aim is zero.",
        "A question is right when the fields still missing are exactly the expected ones.",
    ]
    if unusable:
        notes.append(
            f"{unusable} of {len(recorded)} cases had no usable extraction and count as wrong."
        )
    notes += _named(wrong, "wrong fields in")
    notes += _named(made_up, "invented fields in")
    notes += _named(off_questions, "questions differ in")
    return Section(
        title=TITLE,
        rows=rows,
        notes=notes,
        failures=failures,
        datasets=[dataset],
        unreviewed=any(not case.reviewed_by for case in dataset.cases),
        models={"llm": model},
    )


def estimate(datasets_dir: Path, split: Split | None = None) -> int:
    """The model calls a pass makes: one extraction for each case."""
    dataset = load_dataset(datasets_dir / f"{DATASET}.jsonl").in_split(split)
    return len([parse_case(case) for case in dataset.cases])


async def _measure_in_pass(request: "RunRequest", dataset: Dataset) -> Section:
    tracker = providers.build(request.mode, request.cassettes_dir / NAME)
    try:
        async with stack.metered(request.mode, tracker, budget=request.budget) as provider:
            return await measure_async(dataset, provider, model=providers.model_ids().llm)
    finally:
        await tracker.aclose()


def run(request: "RunRequest") -> Section:
    if request.mode == "offline":
        raise ModeNotSupported(providers.NEEDS_MODEL)
    try:
        dataset = load_dataset(request.datasets_dir / f"{DATASET}.jsonl").in_split(request.split)
    except DatasetError as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
    try:
        return asyncio.run(_measure_in_pass(request, dataset))
    except stack.StackUnavailable as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
