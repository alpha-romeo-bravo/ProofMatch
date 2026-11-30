"""Scenarios: whole requests, from a person's message to the finished run.

A case holds a message in ``input.message`` and, when the message leaves something out,
``input.answers`` (the answers sent when the run asks, spelled as the answers call spells them).
``expected`` says how the run should end: its terminal ``status``, whether it finds no match
(``no_match``), the fewest offers it should rank (``min_offers``) and whether a ranked offer
is for a product whose late fee has a condition (``conditional_fee``).

Each message goes through the production services over a database of its own, with the partner
simulator in the same process. The model's answers come from recordings (replay) or from the
live service. A case with no recording counts as not recorded and fails the suite; every other
disagreement with ``expected`` is a result, not a failure.
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

from proofmatch.application.explaining import JUDGE_UNAVAILABLE, MODEL_UNAVAILABLE
from proofmatch.domain.verifier import BlockReason
from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, Split, load_dataset
from proofmatch_evals.providers import MissTracker, ModeNotSupported
from proofmatch_evals.report import Keep, MetricRow, Section, rows_for
from proofmatch_evals.stack import RunOutcome
from proofmatch_evals.stats import Rate, percentile

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "DATASET",
    "MATCHED_RUN_CALLS",
    "NAME",
    "UNUSABLE_REASONS",
    "ParsedCase",
    "estimate",
    "measure",
    "parse_case",
    "run",
    "scope_calls",
    "spend_notes",
]

NAME: Final = "scenarios"
DATASET: Final = "scenarios"
TITLE: Final = "Scenarios"

_HELD: Final = "scenario expectations held"
_SHOWN: Final = "claims shown"
_DEGRADED: Final = "runs degraded"
_UNUSABLE: Final = "unusable answers"
#: The reasons a run gives when the model's answer could not be used.
UNUSABLE_REASONS: Final = frozenset({MODEL_UNAVAILABLE, JUDGE_UNAVAILABLE})
_PRICE: Final = "price $0 on the free tier; no billing account is linked."
_MAX_CASES_NAMED: Final = 8

_STATUSES: Final = frozenset({"COMPLETED", "COMPLETED_DEGRADED", "FAILED", "CANCELLED"})
#: The names an answer may have, as the answers call spells them.
_ANSWER_FIELDS: Final = frozenset(
    {
        "amount",
        "purpose",
        "credit_band",
        "annual_income",
        "employment",
        "state",
        "monthly_debt",
        "preferred_term",
        "max_monthly_payment",
        "current_debt_apr",
    }
)
#: Calls a run may make: one extraction, one explanation and a judgment for each of three offers.
_EXTRACT_CALLS: Final = 1
_MATCH_CALLS: Final = 1 + 3
#: The calls a run that finds offers may make.
MATCHED_RUN_CALLS: Final = _EXTRACT_CALLS + _MATCH_CALLS


class Runner(Protocol):
    async def run(self, message: str, answers: Mapping[str, Any] | None = None) -> RunOutcome: ...


@dataclass(frozen=True, slots=True)
class ParsedCase:
    case_id: str
    message: str
    answers: dict[str, Any] | None
    status: str
    no_match: bool
    min_offers: int
    conditional_fee: bool


def _flag(case: EvalCase, name: str) -> bool:
    value: Any = case.expected.get(name)
    if not isinstance(value, bool):
        raise DatasetError(f"{case.id}: expected.{name} must be true or false")
    return value


def _answers(case: EvalCase) -> dict[str, Any] | None:
    if "answers" not in case.input:
        return None
    value: Any = case.input["answers"]
    if not isinstance(value, dict) or not value:
        raise DatasetError(f"{case.id}: input.answers must be a non-empty object")
    unknown = sorted(str(name) for name in value if name not in _ANSWER_FIELDS)
    if unknown:
        raise DatasetError(f"{case.id}: input.answers names {unknown[0]!r}, which is not a field")
    return dict(value)


def parse_case(case: EvalCase) -> ParsedCase:
    """Check a case's shape. A case that cannot be used is a ``DatasetError`` naming it."""
    message = case.input.get("message")
    if not isinstance(message, str) or not message.strip():
        raise DatasetError(f"{case.id}: input.message must be a non-empty string")
    answers = _answers(case)
    status: Any = case.expected.get("status")
    if status not in _STATUSES:
        raise DatasetError(f"{case.id}: expected.status must be one of {sorted(_STATUSES)}")
    no_match = _flag(case, "no_match")
    conditional_fee = _flag(case, "conditional_fee")
    min_offers: Any = case.expected.get("min_offers")
    if isinstance(min_offers, bool) or not isinstance(min_offers, int) or min_offers < 0:
        raise DatasetError(f"{case.id}: expected.min_offers must be a whole number, 0 or more")
    if no_match and min_offers:
        raise DatasetError(f"{case.id}: a case with no_match cannot expect offers")
    return ParsedCase(
        case_id=case.id,
        message=message,
        answers=answers,
        status=str(status),
        no_match=no_match,
        min_offers=min_offers,
        conditional_fee=conditional_fee,
    )


def _rows(runs: Mapping[str, RunOutcome], held: Mapping[str, bool], keep: Keep) -> list[MetricRow]:
    """The rows over the recorded runs of the cases ``keep`` accepts."""
    kept = [case_id for case_id in runs if keep(case_id)]
    # The server's fact claims are its own wording and can never be blocked, so the shares of
    # claims shown and blocked are over the drafted claims only.
    shown = sum(runs[case_id].shown - runs[case_id].fact_claims for case_id in kept)
    blocked: dict[str, int] = dict.fromkeys((reason.value for reason in BlockReason), 0)
    for case_id in kept:
        for reason, count in runs[case_id].blocked.items():
            blocked[reason] = blocked.get(reason, 0) + count
    claims = shown + sum(blocked.values())
    return [
        MetricRow(_HELD, Rate(sum(held[case_id] for case_id in kept), len(kept)), better="higher"),
        MetricRow(_SHOWN, Rate(shown, claims), better="none"),
        *(
            MetricRow(f"claims blocked: {reason}", Rate(count, claims), better="lower")
            for reason, count in blocked.items()
        ),
        MetricRow(
            _DEGRADED,
            Rate(sum(runs[case_id].status == "COMPLETED_DEGRADED" for case_id in kept), len(kept)),
            better="lower",
        ),
        MetricRow(
            _UNUSABLE,
            Rate(
                sum(
                    bool(UNUSABLE_REASONS & set(runs[case_id].degraded_reasons)) for case_id in kept
                ),
                len(kept),
            ),
            better="lower",
        ),
    ]


def _disagreements(case: ParsedCase, outcome: RunOutcome) -> list[str]:
    found: list[str] = []
    if outcome.status != case.status:
        found.append(f"status {outcome.status}, expected {case.status}")
    if outcome.no_match != case.no_match:
        found.append(f"no_match {outcome.no_match}, expected {case.no_match}")
    if outcome.offers < case.min_offers:
        found.append(f"{outcome.offers} offers, expected at least {case.min_offers}")
    if outcome.conditional_fee != case.conditional_fee:
        found.append(f"conditional_fee {outcome.conditional_fee}, expected {case.conditional_fee}")
    return found


def spend_notes(outcomes: Sequence[RunOutcome]) -> list[str]:
    """What the runs took: their time, the model calls and tokens and the price."""
    runs = len(outcomes)
    calls = sum(o.model_calls for o in outcomes)
    tokens_in = sum(o.input_tokens for o in outcomes)
    tokens_out = sum(o.output_tokens for o in outcomes)
    latencies = [o.latency_ms for o in outcomes]
    p50, p95 = percentile(latencies, 50), percentile(latencies, 95)
    if p50 is None or p95 is None:
        return [f"model calls: 0 over 0 runs; {_PRICE}"]
    return [
        f"latency per run: p50 {p50} ms, p95 {p95} ms over {runs} runs; a replayed run leaves "
        "out the model's own time.",
        f"model calls: {calls} over {runs} runs, tokens in {tokens_in}, out {tokens_out}; {_PRICE}",
    ]


async def measure(
    dataset: Dataset, runner: Runner, provider: MissTracker, *, models: Mapping[str, str]
) -> Section:
    """Run every case and compare each run with what its case expects."""
    parsed: list[ParsedCase] = []
    failures: list[str] = []
    for case in dataset.cases:
        try:
            parsed.append(parse_case(case))
        except DatasetError as error:
            failures.append(str(error))

    outcomes: dict[str, RunOutcome] = {}
    for item in parsed:
        provider.enter(item.case_id)
        outcomes[item.case_id] = await runner.run(item.message, item.answers)
    recorded = [item for item in parsed if not provider.missed(item.case_id)]
    unrecorded = len(parsed) - len(recorded)
    if unrecorded:
        failures.append(f"{NAME}: {unrecorded} of {len(parsed)} cases not recorded")

    held: dict[str, bool] = {}
    not_held: list[str] = []
    for item in recorded:
        problems = _disagreements(item, outcomes[item.case_id])
        held[item.case_id] = not problems
        if problems:
            not_held.append(f"expectation not held: {item.case_id}: {'; '.join(problems)}")

    runs = {item.case_id: outcomes[item.case_id] for item in recorded}
    rows = rows_for([dataset], lambda keep: _rows(runs, held, keep))
    notes = [
        "A run holds its expectations when it ends in the expected status, finds a match or "
        "not as expected, ranks at least the expected number of offers and shows a "
        "conditional-fee product as expected.",
        "Scenario expectations check the matching outcome; they were set from one run of the "
        "rules and are not model accuracy.",
        "Claims shown and blocked count the drafted claims only: the server's own fact claims "
        "are not counted, since they cannot be blocked.",
        "Unusable answers are the runs that gave model_unavailable or judge_unavailable as a "
        "reason for degrading.",
    ]
    notes += not_held[:_MAX_CASES_NAMED]
    if len(not_held) > _MAX_CASES_NAMED:
        notes.append(f"expectation not held: {len(not_held) - _MAX_CASES_NAMED} more not named")
    notes += spend_notes([outcomes[item.case_id] for item in recorded])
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
    """The most model calls the cases can make: every case counted as a run that finds offers,
    whatever it expects, since a model may read a message differently than a case expects."""
    dataset = load_dataset(datasets_dir / f"{DATASET}.jsonl").in_split(split)
    return len([parse_case(case) for case in dataset.cases]) * MATCHED_RUN_CALLS


def scope_calls(datasets_dir: Path, split: Split | None = None) -> Callable[[str], int]:
    """The most calls one case can make: the run of a case that finds offers."""
    return lambda scope: MATCHED_RUN_CALLS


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
