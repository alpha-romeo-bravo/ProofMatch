"""Judge calibration: how often the second model agrees with a person about a claim.

A case is a claim and the seed passages around it. ``input.product`` names the product,
``input.statement`` and ``input.supporting_quote`` are the claim, and ``input.passages`` lists
the passages of that product (their exact text) that are shown to the judge; the quote must be
in one of them. ``expected.label`` is the person's verdict: ``supported``, ``unsupported`` or
``contradicted``. Every claim must pass the code checks first, as it would in a run, since the
judge only ever sees claims that did.

Claims are asked about one product at a time, three to a request, the way a run asks about one
offer, using the production request builder and reading of the answer. Agreement and kappa
treat the three verdicts as separate classes; precision and recall are for finding claims that
should not be shown, which are the ones labelled or judged ``unsupported`` or ``contradicted``.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from uuid import UUID

from proofmatch.application.judging import JudgePassage, Verdict, judge_request, parse_verdicts
from proofmatch.application.ports import LLMError
from proofmatch.domain.verifier import (
    BlockedClaim,
    DraftTermClaim,
    PendingClaim,
    verify_deterministic,
)
from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, Split, load_dataset
from proofmatch_evals.providers import ModeNotSupported, Scoped
from proofmatch_evals.report import Keep, MetricRow, Section, rows_for
from proofmatch_evals.stats import Rate, cohen_kappa
from proofmatch_evals.suites.mutations import Corpus, build_corpus

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "DATASET",
    "NAME",
    "Prepared",
    "batches",
    "estimate",
    "measure",
    "measure_async",
    "prepare",
    "run",
]

NAME: Final = "judge"
DATASET: Final = "judge"
TITLE: Final = "Judge calibration"

LABELS: Final[tuple[Verdict, ...]] = ("supported", "unsupported", "contradicted")
#: Claims in one request, as many as a run drafts for one offer.
MAX_CLAIMS_PER_REQUEST: Final = 3
_TIMEOUT_S: Final = 10.0
_STUCK_GRACE_S: Final = 1.0
_MAX_CASES_NAMED: Final = 5
_REJECTED: Final = ("unsupported", "contradicted")


@dataclass(frozen=True, slots=True)
class Prepared:
    """A case turned into the claim a run would hand the judge, and what a person said of it."""

    case_id: str
    product: str
    claim: PendingClaim
    #: The passages shown for the claim, in the order the case lists them.
    passage_ids: tuple[UUID, ...]
    label: Verdict


def _fold(text: str) -> str:
    return " ".join(text.split())


def _string(case: EvalCase, entry: str) -> str:
    value = case.input.get(entry)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{case.id}: input.{entry} must be a non-empty string")
    return value


def prepare(case: EvalCase, corpus: Corpus) -> Prepared:
    """Build the claim of a case against the seed passages. A case that cannot be is a
    ``DatasetError`` naming it."""
    label: Any = case.expected.get("label")
    if label not in LABELS:
        raise DatasetError(f"{case.id}: expected.label must be one of {', '.join(LABELS)}")
    product = _string(case, "product")
    quote_id = corpus.quote_id_of(product)
    product_chunks = corpus.passages_of(product)
    if quote_id is None or product_chunks is None:
        raise DatasetError(f"{case.id}: unknown product {product!r}")
    statement = _string(case, "statement")
    quote = _string(case, "supporting_quote")

    texts: Any = case.input.get("passages")
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise DatasetError(f"{case.id}: input.passages must list at least one passage")
    by_text = {
        _fold(corpus.context.chunks[chunk_id].content): chunk_id for chunk_id in product_chunks
    }
    passage_ids: list[UUID] = []
    for text in texts:
        chunk_id = by_text.get(_fold(text))
        if chunk_id is None:
            raise DatasetError(
                f"{case.id}: input.passages has a text that is not a passage of {product}"
            )
        if chunk_id not in passage_ids:
            passage_ids.append(chunk_id)

    holding = [
        chunk_id
        for chunk_id in passage_ids
        if _fold(quote) in _fold(corpus.context.chunks[chunk_id].content)
    ]
    if not holding:
        raise DatasetError(f"{case.id}: no listed passage holds the supporting quote")
    checked = verify_deterministic(
        DraftTermClaim(quote_id, statement, holding[0], quote), corpus.context
    )
    if isinstance(checked, BlockedClaim):
        raise DatasetError(
            f"{case.id}: the claim does not pass the code checks ({checked.reason.value})"
        )
    return Prepared(case.id, product, checked, tuple(passage_ids), label)


def batches(prepared: Sequence[Prepared]) -> list[list[Prepared]]:
    """The requests: each product's claims in case order, three at a time; products in the
    order they first appear."""
    by_product: dict[str, list[Prepared]] = {}
    for item in prepared:
        by_product.setdefault(item.product, []).append(item)
    return [
        claims[start : start + MAX_CLAIMS_PER_REQUEST]
        for claims in by_product.values()
        for start in range(0, len(claims), MAX_CLAIMS_PER_REQUEST)
    ]


async def _ask(
    batch: Sequence[Prepared], corpus: Corpus, provider: Scoped, model: str
) -> list[Verdict] | None:
    """One verdict per claim of the batch, or ``None`` when the judge gave none that can be used."""
    passage_ids = list(dict.fromkeys(cid for item in batch for cid in item.passage_ids))
    passages = [JudgePassage(cid, corpus.context.chunks[cid].content) for cid in passage_ids]
    provider.enter(batch[0].case_id)
    await provider.reserve(1)
    request = judge_request(
        providers.run_id(NAME, batch[0].case_id),
        [item.claim for item in batch],
        passages,
        model=model,
        timeout_s=_TIMEOUT_S,
    )
    try:
        async with asyncio.timeout(_TIMEOUT_S + _STUCK_GRACE_S):
            result = await provider.generate(request)
    except (LLMError, TimeoutError):
        return None
    return parse_verdicts(result.data, len(batch), len(passages))


async def _ask_all(
    groups: Sequence[Sequence[Prepared]], corpus: Corpus, provider: Scoped, model: str
) -> list[list[Verdict] | None]:
    return [await _ask(group, corpus, provider, model) for group in groups]


@dataclass(frozen=True, slots=True)
class _Judged:
    """A claim the judge was asked about: what a person said, and what the judge said."""

    case_id: str
    label: str
    #: ``None`` when the judge gave no verdict that can be used.
    verdict: str | None


def _rows(judged: list[_Judged], keep: Keep) -> list[MetricRow]:
    kept = [item for item in judged if keep(item.case_id)]
    pairs = [(item.label, item.verdict) for item in kept if item.verdict is not None]
    agreed = sum(label == verdict for label, verdict in pairs)
    judged_bad = sum(verdict in _REJECTED for _, verdict in pairs)
    labelled_bad = sum(label in _REJECTED for label, _ in pairs)
    both_bad = sum(label in _REJECTED and verdict in _REJECTED for label, verdict in pairs)
    return [
        MetricRow("agreement", Rate(agreed, len(pairs)), better="higher"),
        MetricRow("unsupported: precision", Rate(both_bad, judged_bad), better="higher"),
        MetricRow("unsupported: recall", Rate(both_bad, labelled_bad), better="higher"),
        MetricRow("unusable answers", Rate(len(kept) - len(pairs), len(kept)), better="lower"),
    ]


def _named(items: list[str]) -> list[str]:
    shown = items[:_MAX_CASES_NAMED]
    more = len(items) - len(shown)
    return [f"disagreement in {item}" for item in shown] + (
        [f"disagreement: {more} more not named"] if more else []
    )


def measure(
    dataset: Dataset, provider: Scoped, *, model: str, corpus: Corpus | None = None
) -> Section:
    """``measure_async`` for a caller that is not in an event loop."""
    return asyncio.run(measure_async(dataset, provider, model=model, corpus=corpus))


async def measure_async(
    dataset: Dataset, provider: Scoped, *, model: str, corpus: Corpus | None = None
) -> Section:
    """Ask the judge about every claim and score its verdicts against the labels."""
    corpus = corpus or build_corpus()
    prepared: list[Prepared] = []
    failures: list[str] = []
    for case in dataset.cases:
        try:
            prepared.append(prepare(case, corpus))
        except DatasetError as error:
            failures.append(str(error))

    groups = batches(prepared)
    answers = await _ask_all(groups, corpus, provider, model)

    unrecorded = sum(len(group) for group in groups if provider.missed(group[0].case_id))
    if unrecorded:
        failures.append(f"{NAME}: {unrecorded} of {len(prepared)} cases not recorded")

    judged: list[_Judged] = []
    disagreements: list[str] = []
    for group, verdicts in zip(groups, answers, strict=True):
        if provider.missed(group[0].case_id):
            continue
        if verdicts is None:
            judged.extend(_Judged(item.case_id, item.label, None) for item in group)
            continue
        for item, verdict in zip(group, verdicts, strict=True):
            judged.append(_Judged(item.case_id, item.label, verdict))
            if item.label != verdict:
                disagreements.append(f"{item.case_id}: labelled {item.label}, judged {verdict}")

    pairs = [(item.label, item.verdict) for item in judged if item.verdict is not None]
    unusable = len(judged) - len(pairs)
    rows = rows_for([dataset], lambda keep: _rows(judged, keep))

    kappa = cohen_kappa(pairs)
    shown = "not defined" if kappa is None else f"{kappa:.3f}"
    notes = [
        f"Cohen's kappa: {shown} over {len(pairs)} claims",
        "Precision and recall are for claims that should not be shown: a claim counts when it "
        "is labelled or judged unsupported or contradicted.",
    ]
    if unusable:
        notes.append(f"{unusable} claims had no usable verdict and are left out.")
    notes += _named(disagreements)
    return Section(
        title=TITLE,
        rows=rows,
        notes=notes,
        failures=failures,
        datasets=[dataset],
        unreviewed=any(not case.reviewed_by for case in dataset.cases),
        models={"judge": model},
    )


def estimate(datasets_dir: Path, split: Split | None = None) -> int:
    """The model calls a pass makes: one for each group of claims about a product."""
    dataset = load_dataset(datasets_dir / f"{DATASET}.jsonl").in_split(split)
    corpus = build_corpus()
    return len(batches([prepare(case, corpus) for case in dataset.cases]))


async def _measure_in_pass(request: "RunRequest", dataset: Dataset) -> Section:
    tracker = providers.build(request.mode, request.cassettes_dir / NAME)
    try:
        async with stack.metered(request.mode, tracker, budget=request.budget) as provider:
            return await measure_async(dataset, provider, model=providers.model_ids().judge)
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
