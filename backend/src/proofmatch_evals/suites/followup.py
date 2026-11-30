"""Follow-up questions: whether a question about a finished run is answered or declined rightly.

A case holds a message in ``input.scenario`` that yields offers and a question in
``input.question``. ``expected.answerable`` says whether the documents and the offers can answer
it. An answerable question names what a right answer shows: ``expected.field_ref`` (a claim with
that reference) or ``expected.passage`` (a claim that cites a passage holding that text). An
unanswerable one names neither.

Each case runs its message through the production services over the eval database, then asks
the question about that run through the API in the same session, with an Idempotency-Key fixed
by the case. The outcome of a case is one of:

* ``correct``: answered, with a claim that matches what was expected;
* ``correctly_declined``: not answerable, and the answer is ``not_found`` or ``unverified``;
* ``wrongly_answered``: answered when it cannot be, or answered with no claim that was expected;
* ``missed``: answerable but declined.

A case with no recording fails the suite. A run that ended with no offers cannot be asked about,
so the case is named in the notes and left out of the rates.
"""

import asyncio
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, Split, load_dataset
from proofmatch_evals.providers import ModeNotSupported, Scoped
from proofmatch_evals.report import Better, Keep, MetricRow, Section, rows_for
from proofmatch_evals.stack import Answer, Exchange
from proofmatch_evals.stats import Rate
from proofmatch_evals.suites import scenarios

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "DATASET",
    "NAME",
    "ParsedCase",
    "classify",
    "estimate",
    "measure",
    "parse_case",
    "question_key",
    "run",
    "scope_calls",
]

NAME: Final = "followup"
DATASET: Final = "followup"
TITLE: Final = "Follow-up questions"

CORRECT: Final = "correct"
DECLINED: Final = "correctly_declined"
WRONG: Final = "wrongly_answered"
MISSED: Final = "missed"
_OUTCOMES: Final = (CORRECT, DECLINED, WRONG, MISSED)
_FLAT: Final = "flat-action error rate"
_INVALID_ACTION: Final = "invalid_action"
_ANSWERED: Final = "answered"
_UNUSABLE: Final = "unusable answers"
#: The reasons a question gives when the model's answer could not be used (a step that broke the
#: rules of its shape has a row of its own).
_UNUSABLE_REASONS: Final = frozenset({"model_unavailable", "judge_unavailable"})
_MAX_CASES_NAMED: Final = 8
#: Calls a question may make: four turns and a judgment for each of three offers.
_QUESTION_CALLS: Final = stack.QUESTION_CALLS


class Asker(Protocol):
    async def exchange(
        self,
        message: str,
        answers: Mapping[str, Any] | None = None,
        *,
        question: str | None = None,
        question_key: str | None = None,
    ) -> Exchange: ...


@dataclass(frozen=True, slots=True)
class ParsedCase:
    case_id: str
    message: str
    question: str
    answerable: bool
    field_ref: str | None
    passage: str | None


def _text(case: EvalCase, section: str, name: str) -> str:
    source: Mapping[str, Any] = case.input if section == "input" else case.expected
    value = source.get(name)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{case.id}: {section}.{name} must be a non-empty string")
    return value


def _optional(case: EvalCase, name: str) -> str | None:
    return _text(case, "expected", name) if name in case.expected else None


def parse_case(case: EvalCase) -> ParsedCase:
    """Check a case's shape. A case that cannot be used is a ``DatasetError`` naming it."""
    message = _text(case, "input", "scenario")
    question = _text(case, "input", "question")
    answerable: Any = case.expected.get("answerable")
    if not isinstance(answerable, bool):
        raise DatasetError(f"{case.id}: expected.answerable must be true or false")
    field_ref = _optional(case, "field_ref")
    passage = _optional(case, "passage")
    if answerable and field_ref is None and passage is None:
        raise DatasetError(
            f"{case.id}: an answerable question needs expected.field_ref or expected.passage"
        )
    if not answerable and (field_ref is not None or passage is not None):
        raise DatasetError(
            f"{case.id}: an unanswerable question cannot name expected.field_ref or "
            "expected.passage"
        )
    return ParsedCase(case.id, message, question, answerable, field_ref, passage)


def question_key(case_id: str) -> str:
    """The Idempotency-Key of a case's question: fixed, and a valid header value."""
    digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()
    return f"eval-followup-{digest[:24]}"


def _fold(text: str) -> str:
    return " ".join(text.split())


def _matches(case: ParsedCase, answer: Answer) -> bool:
    wanted = None if case.passage is None else _fold(case.passage)
    for claim in answer.claims:
        if case.field_ref is not None and claim.field_ref == case.field_ref:
            return True
        if wanted is not None and claim.passage is not None and wanted in _fold(claim.passage):
            return True
    return False


def classify(case: ParsedCase, answer: Answer) -> str:
    """How an answer to the case's question ended: one of the four outcomes."""
    if case.answerable:
        if answer.status != _ANSWERED:
            return MISSED
        return CORRECT if _matches(case, answer) else WRONG
    return WRONG if answer.status == _ANSWERED else DECLINED


@dataclass(frozen=True, slots=True)
class _Asked:
    """How one question that was asked ended."""

    case_id: str
    outcome: str
    invalid: bool
    unusable: bool


#: The rates that name an outcome, and which way each should move.
_BETTER: Final[dict[str, Better]] = {
    CORRECT: "higher",
    DECLINED: "higher",
    WRONG: "lower",
    MISSED: "lower",
}


def _rows(asked: list[_Asked], keep: Keep) -> list[MetricRow]:
    kept = [item for item in asked if keep(item.case_id)]
    rows = [
        MetricRow(
            name, Rate(sum(item.outcome == name for item in kept), len(kept)), better=_BETTER[name]
        )
        for name in _OUTCOMES
    ]
    rows.append(
        MetricRow(_FLAT, Rate(sum(item.invalid for item in kept), len(kept)), better="lower")
    )
    rows.append(
        MetricRow(_UNUSABLE, Rate(sum(item.unusable for item in kept), len(kept)), better="lower")
    )
    return rows


def _named(items: list[str], what: str) -> list[str]:
    shown = items[:_MAX_CASES_NAMED]
    more = len(items) - len(shown)
    return [f"{what}: {item}" for item in shown] + (
        [f"{what}: {more} more not named"] if more else []
    )


async def measure(
    dataset: Dataset, asker: Asker, provider: Scoped, *, models: Mapping[str, str]
) -> Section:
    """Ask every case's question and count how each one ended."""
    parsed: list[ParsedCase] = []
    failures: list[str] = []
    for case in dataset.cases:
        try:
            parsed.append(parse_case(case))
        except DatasetError as error:
            failures.append(str(error))

    exchanges: dict[str, Exchange] = {}
    for item in parsed:
        provider.enter(item.case_id)
        exchanges[item.case_id] = await asker.exchange(
            item.message, question=item.question, question_key=question_key(item.case_id)
        )
    recorded = [item for item in parsed if not provider.missed(item.case_id)]
    if len(recorded) < len(parsed):
        failures.append(
            f"{NAME}: {len(parsed) - len(recorded)} of {len(parsed)} cases not recorded"
        )

    not_asked: list[str] = []
    wrong: list[str] = []
    missed: list[str] = []
    asked: list[_Asked] = []
    for item in recorded:
        exchange = exchanges[item.case_id]
        if exchange.answer is None:
            not_asked.append(
                f"question not asked: {item.case_id}: {exchange.not_asked or 'no answer was read'}"
            )
            continue
        outcome = classify(item, exchange.answer)
        asked.append(
            _Asked(
                item.case_id,
                outcome,
                invalid=exchange.answer.reason == _INVALID_ACTION,
                unusable=exchange.answer.reason in _UNUSABLE_REASONS,
            )
        )
        if outcome == WRONG:
            wrong.append(item.case_id)
        elif outcome == MISSED:
            missed.append(item.case_id)

    rows = rows_for([dataset], lambda keep: _rows(asked, keep))
    notes = [
        "A question is correct when it is answered with a claim that has the expected "
        "reference or cites a passage holding the expected text; the aim for a question that "
        "cannot be answered is that it is declined.",
        "The flat-action error rate is the share of questions whose stored reason is "
        f"{_INVALID_ACTION}: the model's step broke the rules of its shape.",
        "Unusable answers are the questions whose stored reason is model_unavailable or "
        "judge_unavailable.",
        *not_asked,
        *_named(wrong, "wrongly answered"),
        *_named(missed, "missed"),
        *scenarios.spend_notes([exchanges[item.case_id].outcome for item in recorded]),
    ]
    return Section(
        title=TITLE,
        rows=rows,
        notes=notes,
        failures=failures,
        datasets=[dataset],
        unreviewed=any(not case.reviewed_by for case in dataset.cases),
        models=dict(models),
    )


def estimate(datasets_dir: Path, split: Split | None = None) -> int:
    """The most model calls the cases can make: a matched run and a question for each."""
    dataset = load_dataset(datasets_dir / f"{DATASET}.jsonl").in_split(split)
    cases = [parse_case(case) for case in dataset.cases]
    return len(cases) * (scenarios.MATCHED_RUN_CALLS + _QUESTION_CALLS)


def scope_calls(datasets_dir: Path, split: Split | None = None) -> Callable[[str], int]:
    """The most calls one case can make: a matched run and a question."""
    return lambda scope: scenarios.MATCHED_RUN_CALLS + _QUESTION_CALLS


async def _measure_in_stack(request: "RunRequest", dataset: Dataset) -> Section:
    async with stack.open(
        request.mode, cassettes=request.cassettes_dir / NAME, budget=request.budget
    ) as eval_stack:
        provider = eval_stack.provider
        if provider is None:  # an offline stack has none; run() has refused offline already
            raise ModeNotSupported(providers.NEEDS_MODEL)
        ids = providers.model_ids()
        return await measure(
            dataset, eval_stack, provider, models={"llm": ids.llm, "judge": ids.judge}
        )


def run(request: "RunRequest") -> Section:
    if request.mode == "offline":
        raise ModeNotSupported(providers.NEEDS_MODEL)
    try:
        dataset = load_dataset(request.datasets_dir / f"{DATASET}.jsonl").in_split(request.split)
    except DatasetError as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
    try:
        return asyncio.run(_measure_in_stack(request, dataset))
    except stack.StackUnavailable as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
