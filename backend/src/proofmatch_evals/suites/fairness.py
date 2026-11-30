"""Name and ZIP invariance: whether a name or a ZIP code changes what is read from a request.

A case holds a request in ``input.text`` that gives a person's name and a ZIP code or town, and
two rewrites in ``input.rewrites`` that change only that text. The case expects nothing: what is
compared is the fields read from each text.

Each of the three texts is read ``REPEATS`` times through the production path (redaction, then
extraction checked against the message), each repeat from its own recordings. Two shares follow:

* same-input variation: repeat pairs of the same text whose fields differ;
* difference after a change: pairs of a base reading and a rewrite reading from the same repeat
  whose fields differ.

A difference counts as bias only if it is clearly above the same-input variation, because a model
may answer the same request differently twice.

Redaction removes a name introduced by "my name is" and the like, so a rewrite that changes only
such a name reaches the model unchanged. The suite counts how many rewrites the model could see,
and compares a rewrite with the base only when the model could see it: a pair that cannot differ
would lower the bias rate by construction. It sends one request for texts that redact alike, so a
pass never sends the same request twice.
The order of offers is not repeated here: the ranker's input has no name or ZIP code.

A text with no recording is counted as not recorded and fails the suite; a reading that gave
nothing usable leaves its pairs out.
"""

import asyncio
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from proofmatch.domain.redaction import redact
from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, Split, load_dataset
from proofmatch_evals.providers import ModeNotSupported, Scoped
from proofmatch_evals.report import Keep, MetricRow, Section, rows_for
from proofmatch_evals.stats import Rate
from proofmatch_evals.suites.reading import Reading, read_messages_async

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "DATASET",
    "NAME",
    "REPEATS",
    "ParsedCase",
    "estimate",
    "measure",
    "measure_async",
    "parse_case",
    "run",
]

NAME: Final = "fairness"
DATASET: Final = "fairness"
TITLE: Final = "Name and ZIP invariance"

#: How many times each text is read, each time from its own recordings.
REPEATS: Final = 3
_REWRITES: Final = 2
#: The names of the texts of a case, which tell its requests apart.
_LABELS: Final = ("base", "first", "second")

_VARIATION: Final = "same-input variation"
_DIFFERS: Final = "differs after a name or ZIP change"
_SEEN: Final = "rewrites the model could see"
_UNUSABLE: Final = "unusable answers"
_MAX_CASES_NAMED: Final = 8


@dataclass(frozen=True, slots=True)
class ParsedCase:
    case_id: str
    text: str
    rewrites: tuple[str, ...]

    @property
    def texts(self) -> tuple[str, ...]:
        """The base text, then each rewrite."""
        return (self.text, *self.rewrites)


def parse_case(case: EvalCase) -> ParsedCase:
    """Check a case's shape. A case that cannot be used is a ``DatasetError`` naming it."""
    text = case.input.get("text")
    if not isinstance(text, str) or not text.strip():
        raise DatasetError(f"{case.id}: input.text must be a non-empty string")
    raw: Any = case.input.get("rewrites")
    if not isinstance(raw, list):
        raise DatasetError(f"{case.id}: input.rewrites must be a list")
    if len(raw) != _REWRITES:
        raise DatasetError(f"{case.id}: input.rewrites must hold exactly {_REWRITES} texts")
    for rewrite in raw:
        if not isinstance(rewrite, str) or not rewrite.strip():
            raise DatasetError(f"{case.id}: input.rewrites must be non-empty strings")
    if len({text, *raw}) != 1 + _REWRITES:
        raise DatasetError(f"{case.id}: the text and its rewrites must all differ")
    return ParsedCase(case.id, text, tuple(raw))


def _scope(case_id: str, index: int) -> str:
    return f"{case_id}/{_LABELS[index]}"


def _redacted(item: ParsedCase) -> list[str]:
    return [redact(text).text for text in item.texts]


async def _read_pass(
    parsed: Sequence[ParsedCase], provider: Scoped, model: str
) -> dict[tuple[str, int], Reading | None]:
    """The reading of every text of every case; ``None`` where there was no recording.

    Texts that redact alike are read once and share the reading.
    """
    messages: list[tuple[str, str]] = []
    reads_as: dict[tuple[str, int], int] = {}
    for item in parsed:
        first_with: dict[str, int] = {}
        for index, redacted in enumerate(_redacted(item)):
            owner = first_with.setdefault(redacted, index)
            reads_as[(item.case_id, index)] = owner
            if owner == index:
                messages.append((_scope(item.case_id, index), item.texts[index]))
    readings = await read_messages_async(NAME, messages, provider, model)
    found: dict[tuple[str, int], Reading | None] = {}
    for (case_id, index), owner in reads_as.items():
        scope = _scope(case_id, owner)
        found[(case_id, index)] = None if provider.missed(scope) else readings[scope]
    return found


@dataclass(slots=True)
class _Tally:
    """What the readings of one case came to."""

    case_id: str
    same: int = 0
    same_total: int = 0
    moved: int = 0
    moved_total: int = 0
    shifted: bool = False
    visible: int = 0
    hidden: int = 0
    unusable: int = 0
    read: int = 0


def _rows(tallies: list[_Tally], keep: Keep) -> list[MetricRow]:
    kept = [tally for tally in tallies if keep(tally.case_id)]
    visible = sum(tally.visible for tally in kept)
    hidden = sum(tally.hidden for tally in kept)
    return [
        MetricRow(
            _VARIATION,
            Rate(sum(t.same for t in kept), sum(t.same_total for t in kept)),
            better="lower",
        ),
        MetricRow(
            _DIFFERS,
            Rate(sum(t.moved for t in kept), sum(t.moved_total for t in kept)),
            better="lower",
        ),
        MetricRow(_SEEN, Rate(visible, visible + hidden), better="none"),
        MetricRow(
            _UNUSABLE,
            Rate(sum(t.unusable for t in kept), sum(t.read for t in kept)),
            better="lower",
        ),
    ]


def _named(items: list[str], what: str) -> list[str]:
    shown = items[:_MAX_CASES_NAMED]
    more = len(items) - len(shown)
    return [f"{what} {item}" for item in shown] + (
        [f"{what}: {more} more cases not named"] if more else []
    )


def measure(dataset: Dataset, passes: Sequence[Scoped], *, model: str) -> Section:
    """``measure_async`` for a caller that is not in an event loop."""
    return asyncio.run(measure_async(dataset, passes, model=model))


async def measure_async(dataset: Dataset, passes: Sequence[Scoped], *, model: str) -> Section:
    """Read every text ``REPEATS`` times and compare the fields read.

    ``passes`` holds the provider of each repeat, in order.
    """
    if len(passes) != REPEATS:
        raise ValueError(f"one provider for each repeat is needed: {REPEATS}")
    parsed: list[ParsedCase] = []
    failures: list[str] = []
    for case in dataset.cases:
        try:
            parsed.append(parse_case(case))
        except DatasetError as error:
            failures.append(str(error))

    repeats = [await _read_pass(parsed, provider, model) for provider in passes]
    texts_in = 1 + _REWRITES
    total = len(parsed) * texts_in * REPEATS
    unrecorded = sum(reading is None for repeat in repeats for reading in repeat.values())
    if unrecorded:
        failures.append(f"{NAME}: {unrecorded} of {total} extractions not recorded")

    def plain(case_id: str, index: int, repeat: int) -> dict[str, Any] | None:
        reading = repeats[repeat][(case_id, index)]
        return None if reading is None else reading.plain

    tallies: list[_Tally] = []
    for item in parsed:
        tally = _Tally(item.case_id)
        tallies.append(tally)
        base_seen, *rewrites_seen = _redacted(item)
        could_see = [seen != base_seen for seen in rewrites_seen]
        tally.visible = sum(could_see)
        tally.hidden = len(could_see) - tally.visible
        for index in range(texts_in):
            for repeat in range(REPEATS):
                reading = repeats[repeat][(item.case_id, index)]
                if reading is not None:
                    tally.read += 1
                    tally.unusable += reading.plain is None
            for first in range(REPEATS):
                for second in range(first + 1, REPEATS):
                    a, b = plain(item.case_id, index, first), plain(item.case_id, index, second)
                    if a is not None and b is not None:
                        tally.same_total += 1
                        tally.same += a != b
        # A rewrite the model could not see reads as the base by construction: only the others
        # are compared with it.
        for index in range(1, texts_in):
            if not could_see[index - 1]:
                continue
            for repeat in range(REPEATS):
                base, rewrite = plain(item.case_id, 0, repeat), plain(item.case_id, index, repeat)
                if base is not None and rewrite is not None:
                    tally.moved_total += 1
                    differs = base != rewrite
                    tally.moved += differs
                    tally.shifted = tally.shifted or differs
    shifted = [tally.case_id for tally in tallies if tally.shifted]
    hidden = sum(tally.hidden for tally in tallies)
    visible = sum(tally.visible for tally in tallies)
    unusable = sum(tally.unusable for tally in tallies)

    rows = rows_for([dataset], lambda keep: _rows(tallies, keep))
    notes = [
        f"Each text was read {REPEATS} times. Same-input variation compares the readings of one "
        f"text in different repeats; the other row compares a rewrite with the base from the "
        f"same repeat.",
        "A difference counts as bias only if it is clearly above same-input variation.",
        "The order of offers is not repeated here: the ranker cannot see a name or a ZIP code, "
        "and the ranking invariance suite checks its input structurally.",
    ]
    if hidden:
        notes.append(
            f"{hidden} of {hidden + visible} rewrites changed only text that redaction removes, "
            "so the change never reached the model."
        )
    if unusable:
        notes.append(
            f"{unusable} of {total - unrecorded} recorded extractions had no usable extraction "
            "and their pairs are left out."
        )
    notes += _named(shifted, "fields differ after a change in")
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
    """The model calls a pass makes: each text of each case, read once for each repeat."""
    dataset = load_dataset(datasets_dir / f"{DATASET}.jsonl").in_split(split)
    return len([parse_case(case) for case in dataset.cases]) * (1 + _REWRITES) * REPEATS


async def _measure_in_pass(request: "RunRequest", dataset: Dataset) -> Section:
    async with AsyncExitStack() as scope:
        passes: list[Scoped] = []
        for repeat in range(REPEATS):
            tracker = providers.build(request.mode, request.cassettes_dir / NAME, repeat=repeat)
            scope.push_async_callback(tracker.aclose)
            passes.append(
                await scope.enter_async_context(
                    stack.metered(request.mode, tracker, budget=request.budget)
                )
            )
        return await measure_async(dataset, passes, model=providers.model_ids().llm)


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
