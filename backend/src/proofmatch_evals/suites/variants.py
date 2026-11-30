"""Variants: the same scenarios explained three ways, and how often each shows an unsupported claim.

Each case of the scenarios dataset is run through the production services once. The explanation
it makes is kept (``CaptureLog``), and three variants are read from it:

* ``naive`` (A): one more model call writes sentences for every offer from the offer's names,
  figures and passages, and every sentence is shown;
* ``grounded`` (B): every statement and rationale the production drafting step wrote, shown as
  if the verifier had let it through;
* ``verified`` (C): what the production pipeline showed.

A scenario passes for a variant when none of the sentences the variant shows for it is
unsupported. The check is automatic (see ``claims_metric``) unless a person has labelled the
sentence, and then the label decides. The variants are compared two at a time over the same
scenarios with the exact McNemar test. A scenario that has no offers, or whose naive answer
cannot be used, is left out of every variant; a case with no recording fails the suite.
"""

import asyncio
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

from proofmatch.application.ports import LLMError, LLMProvider
from proofmatch.seed.generator import Catalog
from proofmatch_evals import claims_metric, providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, Split, load_dataset
from proofmatch_evals.claims_metric import Candidate
from proofmatch_evals.labels import Label, LabelError
from proofmatch_evals.labels import load as load_labels
from proofmatch_evals.providers import ModeNotSupported, Scoped
from proofmatch_evals.report import Keep, MetricRow, Section, ShownSentence, rows_for
from proofmatch_evals.stack import Exchange, RunOutcome
from proofmatch_evals.stats import Rate
from proofmatch_evals.suites import scenarios
from proofmatch_evals.variants import GROUNDED, NAIVE, VARIANTS, VERIFIED, Written, grounded, naive
from proofmatch_evals.variants import verified as verified_variant
from proofmatch_evals.variants.capture import Capture, CaptureLog, capturing

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "DATASET",
    "NAME",
    "SCENARIO_ROW",
    "SENTENCE_ROW",
    "TITLE",
    "Harness",
    "estimate",
    "measure",
    "run",
    "scope_calls",
]

NAME: Final = "variants"
DATASET: Final = scenarios.DATASET
TITLE: Final = "Variants compared"
SCENARIO_ROW: Final = "scenarios with no unsupported claim shown"
SENTENCE_ROW: Final = "shown sentences unsupported"

_AUTOMATIC: Final = "automatic"
_LABELLED: Final = "human labels where given, else automatic"
_UNUSABLE: Final = "unusable answers"
_MAX_NAMED: Final = 8
#: The call that writes the naive sentences, and the judge calls that check them.
_NAIVE_CALLS: Final = 1
_JUDGE_CALLS: Final = naive.MAX_OFFERS
_NAIVE_TIMEOUT_S: Final = 15.0
_JUDGE_TIMEOUT_S: Final = 10.0
_STUCK_GRACE_S: Final = 1.0
_UNKNOWN: Final = "unknown"


class Harness(Protocol):
    """The part of a stack this suite uses."""

    @property
    def provider(self) -> Scoped | None: ...

    @property
    def llm(self) -> LLMProvider | None: ...

    @property
    def catalog(self) -> Catalog: ...

    async def exchange(
        self, message: str, answers: Mapping[str, Any] | None = None
    ) -> Exchange: ...


@dataclass(slots=True)
class _Calls:
    naive: int = 0
    judge: int = 0
    unjudged: int = 0
    without_passages: int = 0


@dataclass(slots=True)
class _Case:
    case_id: str
    outcome: RunOutcome
    #: The candidates of each variant; a variant is missing when it could not be made.
    candidates: dict[str, list[Candidate]] = field(default_factory=dict)
    left_out: str | None = None
    #: Whether the run, the naive call or a judgment of its sentences gave an answer that could
    #: not be used.
    unusable: bool = False


def _names(harness: Harness, exchange: Exchange, capture: Capture) -> tuple[list[str], list[str]]:
    """The partner and the product name of each offer of the run, in rank order."""
    catalog = harness.catalog
    partners = {partner.key: partner.name for partner in catalog.partners}
    products = {product.rules.product_key: product.rules.name for product in catalog.products}
    by_quote = {
        offer.quote_id: (offer.partner_key, product)
        for offer, product in zip(exchange.ranking, exchange.products, strict=False)
    }
    found = [by_quote.get(str(item.quote_id)) for item in capture.offers]
    return (
        [partners.get(pair[0], _UNKNOWN) if pair else _UNKNOWN for pair in found],
        [products.get(pair[1], _UNKNOWN) if pair else _UNKNOWN for pair in found],
    )


def _candidates(
    case_id: str, variant: str, written: Sequence[Written], capture: Capture
) -> list[Candidate]:
    result: list[Candidate] = []
    for item in written:
        position = int(item.offer.removeprefix("o")) - 1
        passages = tuple(passage.content for passage in capture.drafted.passages[position])
        figures = naive.figure_lines(capture.offers[position].facts)
        result.append(
            Candidate(
                case_id=case_id,
                variant=variant,
                offer=item.offer,
                text=item.text,
                passages=passages,
                allowed=claims_metric.allowed_numbers(figures, passages),
                blocked=item.blocked,
                verdict=item.verdict,
            )
        )
    return result


async def _generate(llm: LLMProvider, request: Any, timeout_s: float) -> Mapping[str, Any] | None:
    try:
        async with asyncio.timeout(timeout_s + _STUCK_GRACE_S):
            return (await llm.generate(request)).data
    except (LLMError, TimeoutError):
        return None


async def _write_naive(
    llm: LLMProvider,
    capture: Capture,
    views: Sequence[naive.OfferView],
    models: Mapping[str, str],
    calls: _Calls,
) -> list[Written] | None:
    """The naive sentences of a run, each with the judge's verdict; ``None`` without an answer."""
    calls.naive += 1
    data = await _generate(
        llm,
        naive.request(capture.run_id, views, model=models["llm"], timeout_s=_NAIVE_TIMEOUT_S),
        _NAIVE_TIMEOUT_S,
    )
    answer = None if data is None else naive.parse(data, len(views))
    if answer is None:
        return None
    written: list[Written] = []
    for view in views:
        lines = answer.get(view.ref, [])
        if not lines:
            continue
        passages = [content for _, content in view.passages]
        verdicts: Sequence[str] | None
        if not passages:
            # Nothing was found that could support a sentence.
            calls.without_passages += len(lines)
            verdicts = ["unsupported"] * len(lines)
        else:
            calls.judge += 1
            judged = await _generate(
                llm,
                naive.judge_request(
                    capture.run_id,
                    lines,
                    passages,
                    model=models["judge"],
                    timeout_s=_JUDGE_TIMEOUT_S,
                ),
                _JUDGE_TIMEOUT_S,
            )
            verdicts = (
                None if judged is None else naive.judge_verdicts(judged, len(lines), len(passages))
            )
            if verdicts is None:
                calls.unjudged += len(lines)
        for index, line in enumerate(lines):
            written.append(
                Written(
                    view.ref,
                    line,
                    "sentence",
                    verdict=None if verdicts is None else verdicts[index],
                )
            )
    return written


def _named(items: list[str], what: str) -> list[str]:
    shown = items[:_MAX_NAMED]
    more = len(items) - len(shown)
    return [f"{what}: {item}" for item in shown] + (
        [f"{what}: {more} more not named"] if more else []
    )


async def measure(
    dataset: Dataset,
    harness: Harness,
    log: CaptureLog,
    *,
    models: Mapping[str, str],
    labels: Sequence[Label] = (),
) -> Section:
    """Run every case, read the three variants from it and compare them."""
    parsed: list[scenarios.ParsedCase] = []
    failures: list[str] = []
    for case in dataset.cases:
        try:
            parsed.append(scenarios.parse_case(case))
        except DatasetError as error:
            failures.append(str(error))

    provider, llm = harness.provider, harness.llm
    if provider is None or llm is None:
        raise ModeNotSupported(providers.NEEDS_MODEL)

    calls = _Calls()
    cases: list[_Case] = []
    for item in parsed:
        provider.enter(item.case_id)
        log.clear()
        # The run, then the naive call and its judgments, which wait for the pace on their own.
        await provider.reserve(scenarios.MATCHED_RUN_CALLS + _NAIVE_CALLS + _JUDGE_CALLS)
        exchange = await harness.exchange(item.message, item.answers)
        entry = _Case(
            item.case_id,
            exchange.outcome,
            unusable=bool(scenarios.UNUSABLE_REASONS & set(exchange.outcome.degraded_reasons)),
        )
        cases.append(entry)
        capture = log.last
        if provider.missed(item.case_id):
            continue
        if capture is None or capture.outcome is None:
            entry.left_out = (
                "the run did not settle in time"
                if exchange.outcome.status == stack.TIMED_OUT
                else "the run had no offers"
            )
            continue
        names = _names(harness, exchange, capture)
        views = naive.offer_views(capture, partners=names[0], products=names[1])
        unjudged_before = calls.unjudged
        written = await _write_naive(llm, capture, views, models, calls)
        if provider.missed(item.case_id):
            continue
        if calls.unjudged > unjudged_before:
            entry.unusable = True
        if written is None:
            entry.left_out = "naive variant: no usable answer"
            entry.unusable = True
            continue
        entry.candidates = {
            NAIVE: _candidates(item.case_id, NAIVE, written, capture),
            GROUNDED: _candidates(item.case_id, GROUNDED, grounded.sentences(capture), capture),
            VERIFIED: _candidates(
                item.case_id, VERIFIED, verified_variant.sentences(capture), capture
            ),
        }
    return _section(dataset, cases, parsed, provider, failures, labels, models, calls)


def _section(
    dataset: Dataset,
    cases: Sequence[_Case],
    parsed: Sequence[scenarios.ParsedCase],
    provider: Scoped,
    failures: list[str],
    labels: Sequence[Label],
    models: Mapping[str, str],
    calls: _Calls,
) -> Section:
    unrecorded = [case for case in cases if provider.missed(case.case_id)]
    if unrecorded:
        failures.append(f"{NAME}: {len(unrecorded)} of {len(parsed)} cases not recorded")
    compared = [case for case in cases if case.candidates and not provider.missed(case.case_id)]
    left_out = [
        f"{case.case_id}: {case.left_out}"
        for case in cases
        if case.left_out is not None and not provider.missed(case.case_id)
    ]

    label_of = {item.identity: item.label for item in labels}
    shown_ids = {
        c.identity for case in compared for group in case.candidates.values() for c in group
    }
    human = len(
        {
            c.identity
            for case in compared
            for group in case.candidates.values()
            for c in group
            if c.identity in label_of
        }
    )
    total = len(shown_ids)
    basis = _LABELLED if human else _AUTOMATIC

    passes: dict[str, list[bool]] = {variant: [] for variant in VARIANTS}
    reasons: list[str] = []
    #: For each compared scenario and variant: the sentences it shows and how many are unsupported.
    shown_bad: dict[tuple[str, str], tuple[int, int]] = {}
    for variant in VARIANTS:
        for case in compared:
            flagged = False
            bad = 0
            for candidate in case.candidates[variant]:
                unsupported, by_person = claims_metric.is_unsupported(candidate, label_of)
                if unsupported:
                    bad += 1
                    flagged = True
                    reason = claims_metric.unsupported_reason(candidate)
                    if not by_person and reason is not None:
                        reasons.append(f"{candidate.case_id} {variant} {candidate.offer}: {reason}")
            passes[variant].append(not flagged)
            shown_bad[(case.case_id, variant)] = (len(case.candidates[variant]), bad)

    def rows(keep: Keep) -> list[MetricRow]:
        found: list[MetricRow] = []
        scored = [case for case in compared if keep(case.case_id)]
        for variant in VARIANTS:
            clean = sum(shown_bad[(case.case_id, variant)][1] == 0 for case in scored)
            found.append(
                MetricRow(f"{SCENARIO_ROW}: {variant}", Rate(clean, len(scored)), better="higher")
            )
        for variant in VARIANTS:
            sentences = sum(shown_bad[(case.case_id, variant)][0] for case in scored)
            bad = sum(shown_bad[(case.case_id, variant)][1] for case in scored)
            found.append(
                MetricRow(f"{SENTENCE_ROW}: {variant}", Rate(bad, sentences), better="lower")
            )
        tried = [case for case in cases if not provider.missed(case.case_id) and keep(case.case_id)]
        found.append(
            MetricRow(
                _UNUSABLE,
                Rate(sum(case.unusable for case in tried), len(tried)),
                better="lower",
            )
        )
        return found

    notes = [
        f"Sentences are checked by: {basis}. The rows are named the same whichever it is.",
        "A scenario passes for a variant when none of the sentences it shows for the scenario "
        "is unsupported. A sentence is unsupported when the code checks of the verifier would "
        "have blocked it, when it holds a number that is not among its offer's figures or "
        "retrieved passages, when it holds a banned phrase, or when the judge finds it "
        "unsupported or contradicted by the passages retrieved for its offer. Server facts are "
        "the server's own wording and are not counted.",
        claims_metric.SAME_JUDGE_NOTE,
        f"human labels: {human} of {total} sentences",
        "naive writes its sentences in one extra model call for each scenario (prompt "
        f"{naive.PROMPT_ID}, recorded under the explain purpose) and has the judge check them, "
        "one call for each offer. grounded and verified are read from the production run "
        "of the same scenario and make no further calls; the judge verdicts of grounded are the "
        "ones of that run.",
    ]
    if human:
        by = sorted({item.labelled_by for item in labels if item.identity in shown_ids})
        notes.append(f"human labels given by: {', '.join(by)}")
    reviewed = {case.id for case in dataset.cases if case.reviewed_by}
    notes += _comparisons(passes, [case.case_id for case in compared], reviewed)
    notes += _named(reasons, "unsupported sentence")
    if calls.unjudged:
        notes.append(
            f"{calls.unjudged} naive sentences had no judge verdict and were checked by code only."
        )
    if calls.without_passages:
        notes.append(
            f"{calls.without_passages} naive sentences had no passage to be judged against and "
            "count as unsupported."
        )
    notes += _named(left_out, "left out")
    for item in labels:
        if item.identity not in shown_ids:
            notes.append(
                f"label not applied: {item.case_id} {item.variant} {item.offer}: "
                "the sentence is not among those shown"
            )
    notes += scenarios.spend_notes([case.outcome for case in cases if case not in unrecorded])
    notes.append(
        f"model calls for the variants: {calls.naive} naive, {calls.judge} judge, "
        "on top of the runs above."
    )
    sentences_out = [
        ShownSentence(
            case.case_id,
            variant,
            candidate.offer,
            candidate.text,
            candidate.passages,
        )
        for case in compared
        for variant in VARIANTS
        for candidate in case.candidates[variant]
    ]
    return Section(
        title=TITLE,
        rows=rows_for([dataset], rows),
        notes=notes,
        failures=failures,
        datasets=[dataset],
        unreviewed=any(not case.reviewed_by for case in dataset.cases),
        models=dict(models),
        sentences=sentences_out,
    )


def _comparisons(
    passes: Mapping[str, Sequence[bool]], case_ids: Sequence[str], reviewed: Collection[str]
) -> list[str]:
    """The paired comparisons: first over the reviewed scenarios, then over all of them."""
    if not case_ids:
        return ["no scenario could be compared across the variants"]
    notes: list[str] = []
    for first in (NAIVE, GROUNDED):
        for label, kept in (("reviewed cases: ", reviewed), ("", None)):
            positions = [i for i, case_id in enumerate(case_ids) if kept is None or case_id in kept]
            if not positions:
                notes.append(f"{label}{first} vs {VERIFIED}: not measured, no scenario is reviewed")
                continue
            paired = claims_metric.compare(
                [passes[first][i] for i in positions], [passes[VERIFIED][i] for i in positions]
            )
            gap = ""
            if paired.difference is not None and paired.interval is not None:
                gap = (
                    f"; pass rate difference {paired.difference * 100:+.1f} points "
                    f"(95% interval {paired.interval.low * 100:+.1f} to "
                    f"{paired.interval.high * 100:+.1f})"
                )
            scope = " (all cases, reviewed or not)" if kept is None else ""
            notes.append(
                f"{label}{first} vs {VERIFIED}: McNemar exact p {paired.p_value:.4f} over "
                f"{len(positions)} scenarios{scope}; b = {paired.first_only} pass only for "
                f"{first}, c = {paired.second_only} pass only for {VERIFIED}{gap}"
            )
    return notes


def estimate(datasets_dir: Path, split: Split | None = None) -> int:
    """The most model calls a pass can make: the scenarios' own, and for each scenario the naive
    call and up to three judge calls."""
    dataset = load_dataset(datasets_dir / f"{DATASET}.jsonl").in_split(split)
    cases = [scenarios.parse_case(case) for case in dataset.cases]
    return scenarios.estimate(datasets_dir, split) + len(cases) * (_NAIVE_CALLS + _JUDGE_CALLS)


def scope_calls(datasets_dir: Path, split: Split | None = None) -> Callable[[str], int]:
    """The most calls one scenario can make: its run, the naive call and the judge calls."""
    return lambda scope: scenarios.MATCHED_RUN_CALLS + _NAIVE_CALLS + _JUDGE_CALLS


async def _measure_in_stack(
    request: "RunRequest", dataset: Dataset, labels: Sequence[Label]
) -> Section:
    log = CaptureLog()
    async with stack.open(
        request.mode,
        cassettes=request.cassettes_dir / scenarios.NAME,
        explainer=capturing(log),
        budget=request.budget,
    ) as eval_stack:
        ids = providers.model_ids()
        return await measure(
            dataset,
            eval_stack,
            log,
            models={"llm": ids.llm, "judge": ids.judge},
            labels=labels,
        )


def run(request: "RunRequest") -> Section:
    if request.mode == "offline":
        raise ModeNotSupported(providers.NEEDS_MODEL)
    try:
        dataset = load_dataset(request.datasets_dir / f"{DATASET}.jsonl").in_split(request.split)
    except DatasetError as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
    try:
        labels = load_labels(request.labels_path)
    except LabelError as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
    try:
        return asyncio.run(_measure_in_stack(request, dataset, labels))
    except stack.StackUnavailable as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
