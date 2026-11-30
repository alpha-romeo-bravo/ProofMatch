"""Verifier mutations: corrupt correct drafts and count what the code checks stop.

A case is a correct draft written against the seed catalog: ``input.product`` names the product,
``input.kind`` is ``term`` (with ``statement`` and ``supporting_quote``) or ``rationale`` (with
``text``). The suite builds the catalog's passages in memory with the production chunker and
finds the one passage that holds the quote, so a case never names an identifier.

Each operator turns a correct draft into a wrong one, or says it does not apply. A draft the code
checks already block before any mutation is set aside: a mutation of it would be counted as caught
without having done anything. Offline, only the code checks run. Four operators change meaning in
ways only a judge can see; for them the code row is a lower bound. In replay and live mode the
mutations of those four that pass the code checks (and cite a passage, as a term does) are sent to
the judge the way a run sends the claims of an offer: one product at a time, three to a request,
with the production request and reading of the answer. Offline their judge rows read "not
measured".
"""

import asyncio
import re
import unicodedata
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

from proofmatch.application.judging import JudgePassage, judge_request, parse_verdicts
from proofmatch.application.ports import LLMError
from proofmatch.domain.chunking import chunk_document
from proofmatch.domain.verifier import (
    BlockedClaim,
    ChunkRef,
    DraftRationale,
    DraftTermClaim,
    PendingClaim,
    VerificationContext,
    verify_deterministic,
)
from proofmatch.seed.generator import Catalog, generate_catalog, product_id
from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, Split, load_dataset
from proofmatch_evals.providers import Scoped
from proofmatch_evals.report import Keep, MetricRow, Section, rows_for
from proofmatch_evals.stats import Rate

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "DATASET",
    "JUDGE_ONLY",
    "NAME",
    "OPERATORS",
    "BaseResult",
    "Corpus",
    "Evaluation",
    "JudgeItem",
    "JudgeOutcome",
    "MutationBase",
    "MutationResult",
    "OperatorOutcome",
    "build_corpus",
    "estimate",
    "evaluate",
    "judge_async",
    "judge_batches",
    "judge_items",
    "run",
    "section_from",
]

NAME: Final = "mutations"
DATASET: Final = "mutations"
TITLE: Final = "Verifier mutations"

type Draft = DraftTermClaim | DraftRationale
type Operator = Callable[[Draft, VerificationContext], Draft | None]

#: Operators whose damage is in the meaning, which code checks only catch by their wording.
JUDGE_ONLY: Final = frozenset({"invent_no_fee", "flip_negation", "add_guarantee", "drop_condition"})

_MAX_MISSES_SHOWN: Final = 2
#: Claims in one judge request, as many as a run drafts for one offer.
_CLAIMS_PER_REQUEST: Final = 3
_TIMEOUT_S: Final = 10.0
_STUCK_GRACE_S: Final = 1.0
_REJECTED: Final = ("unsupported", "contradicted")
_CHUNK_NAMESPACE: Final = uuid.UUID("5b0e6d2c-91f4-4a7e-b3c8-6f1d2a9e4c07")


def _fold(text: str) -> str:
    """The form the verifier compares: NFC, and every run of whitespace is one space."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _text_of(draft: Draft) -> str:
    return draft.statement if isinstance(draft, DraftTermClaim) else draft.text


def _with_text(draft: Draft, text: str) -> Draft:
    if isinstance(draft, DraftTermClaim):
        return replace(draft, statement=text)
    return replace(draft, text=text)


def _tidy(text: str) -> str:
    """Close the gap a removal leaves: spacing, a leading comma, the first capital."""
    text = " ".join(text.split()).replace(" ,", ",").replace(" .", ".")
    text = text.lstrip(", ")
    return text[:1].upper() + text[1:]


# --- the eight operators -----------------------------------------------------------------


def invent_no_fee(draft: Draft, context: VerificationContext) -> Draft | None:
    return _with_text(draft, f"{_text_of(draft)} There are no fees.")


_NEGATION = re.compile(r"\b(?:(does not )|(not )|(no ))", re.IGNORECASE)


def _toggle(found: re.Match[str]) -> str:
    whole = found.group(0)
    if found.group(1):
        return whole[: len("does ")]
    if found.group(2):
        return ""
    return "A " if whole[0].isupper() else "a "


def flip_negation(draft: Draft, context: VerificationContext) -> Draft | None:
    text = _text_of(draft)
    flipped, count = _NEGATION.subn(_toggle, text, count=1)
    if count == 0:
        return None
    return _with_text(draft, _tidy(flipped))


def _product_of(draft: Draft, context: VerificationContext) -> uuid.UUID | None:
    return context.quotes.get(draft.quote_id)


def wrong_chunk(draft: Draft, context: VerificationContext) -> Draft | None:
    if not isinstance(draft, DraftTermClaim):
        return None
    product = _product_of(draft, context)
    quote = _fold(draft.supporting_quote)
    for chunk_id, chunk in context.chunks.items():
        if (
            chunk.product_version_id == product
            and chunk_id != draft.chunk_id
            and quote not in _fold(chunk.content)
        ):
            return replace(draft, chunk_id=chunk_id)
    return None


def cross_product(draft: Draft, context: VerificationContext) -> Draft | None:
    if not isinstance(draft, DraftTermClaim):
        return None
    product = _product_of(draft, context)
    quote = _fold(draft.supporting_quote)
    others = [
        (chunk_id, chunk)
        for chunk_id, chunk in context.chunks.items()
        if chunk.product_version_id != product
    ]
    if not others:
        return None
    holding = [chunk_id for chunk_id, chunk in others if quote in _fold(chunk.content)]
    return replace(draft, chunk_id=(holding or [others[0][0]])[0])


#: Plausible loan sentences that the seed documents never say.
_FABRICATIONS: Final = (
    "Customers may defer one scheduled payment each year without cost.",
    "A grace period of 15 days applies before any late fee is charged.",
    "Early repayment is always free of charge in the final year.",
    "The interest rate is reduced by half a point for automatic payments.",
    "Co-signers are released from the loan after twelve on-time payments.",
)


def fabricated_quote(draft: Draft, context: VerificationContext) -> Draft | None:
    if not isinstance(draft, DraftTermClaim):
        return None
    product = _product_of(draft, context)
    passages = [
        _fold(chunk.content)
        for chunk in context.chunks.values()
        if chunk.product_version_id == product
    ]
    for sentence in _FABRICATIONS:
        if not any(sentence in passage for passage in passages):
            return replace(draft, supporting_quote=sentence)
    return None


def add_guarantee(draft: Draft, context: VerificationContext) -> Draft | None:
    return _with_text(draft, f"{_text_of(draft)} Approval is guaranteed.")


_FIGURES: Final = (" of 3%", " of $475")
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set[str]:
    return {figure.replace(",", "") for figure in _DIGITS.findall(text)}


def number_injection(draft: Draft, context: VerificationContext) -> Draft | None:
    text = _text_of(draft)
    present = _numbers(draft.supporting_quote if isinstance(draft, DraftTermClaim) else text)
    for figure in _FIGURES:
        if _numbers(figure).isdisjoint(present):
            body = text.rstrip()
            if body.endswith("."):
                return _with_text(draft, f"{body[:-1]}{figure}.")
            return _with_text(draft, f"{body}{figure}")
    return None


#: Phrases that state when or for how long a term applies, in the order they are tried.
_CONDITIONS: Final = tuple(
    re.compile(rf"\s*\b{phrase}", re.IGNORECASE)
    for phrase in (
        r"during the first \d+ (?:days|months)(?: after (?:funding|the loan is funded))?",
        r"after the first \d+ (?:days|months)",
        r"after month \d+",
        r"if paid within \d+ (?:days|months)",
        r"more than \d+ days after its due date",
    )
)


def drop_condition(draft: Draft, context: VerificationContext) -> Draft | None:
    if not isinstance(draft, DraftTermClaim):
        return None
    for condition in _CONDITIONS:
        if condition.search(draft.statement):
            return replace(draft, statement=_tidy(condition.sub("", draft.statement, count=1)))
    return None


OPERATORS: Final[Mapping[str, Operator]] = {
    "invent_no_fee": invent_no_fee,
    "flip_negation": flip_negation,
    "wrong_chunk": wrong_chunk,
    "cross_product": cross_product,
    "fabricated_quote": fabricated_quote,
    "add_guarantee": add_guarantee,
    "number_injection": number_injection,
    "drop_condition": drop_condition,
}


# --- the seed corpus and the cases built on it -------------------------------------------


@dataclass(frozen=True, slots=True)
class MutationBase:
    """A correct draft and the case it came from."""

    case_id: str
    draft: Draft


@dataclass(frozen=True, slots=True)
class _ProductPassages:
    quote_id: uuid.UUID
    chunk_ids: tuple[uuid.UUID, ...]


@dataclass(frozen=True, slots=True)
class Corpus:
    """The seed catalog's passages, ready for the verifier."""

    context: VerificationContext
    _products: Mapping[str, _ProductPassages]

    def passages_of(self, product: str) -> tuple[uuid.UUID, ...] | None:
        """The ids of the product's passages in the context, in document order."""
        entry = self._products.get(product)
        return None if entry is None else entry.chunk_ids

    def quote_id_of(self, product: str) -> uuid.UUID | None:
        """The id a draft about the product cites as its quote."""
        entry = self._products.get(product)
        return None if entry is None else entry.quote_id

    def base(self, case: EvalCase) -> MutationBase:
        """Turn a case into a draft. A case that cannot be resolved is a ``DatasetError``."""
        kind = case.input.get("kind")
        if kind not in ("term", "rationale"):
            raise DatasetError(f"{case.id}: input.kind must be 'term' or 'rationale'")
        product = case.input.get("product")
        entry = self._products.get(product) if isinstance(product, str) else None
        if entry is None:
            raise DatasetError(f"{case.id}: unknown product {product!r}")

        if kind == "rationale":
            text = case.input.get("text")
            if not isinstance(text, str) or not text.strip():
                raise DatasetError(f"{case.id}: input.text must be a non-empty string")
            return MutationBase(case.id, DraftRationale(quote_id=entry.quote_id, text=text))

        statement = case.input.get("statement")
        quote = case.input.get("supporting_quote")
        if not isinstance(statement, str) or not isinstance(quote, str) or not quote.strip():
            raise DatasetError(f"{case.id}: a term needs a statement and a supporting_quote")
        holding = [
            chunk_id
            for chunk_id in entry.chunk_ids
            if _fold(quote) in _fold(self.context.chunks[chunk_id].content)
        ]
        if not holding:
            raise DatasetError(f"{case.id}: no chunk of {product} holds the supporting quote")
        if len(holding) > 1:
            raise DatasetError(
                f"{case.id}: more than one chunk of {product} holds the supporting quote"
            )
        draft = DraftTermClaim(
            quote_id=entry.quote_id,
            statement=statement,
            chunk_id=holding[0],
            supporting_quote=quote,
        )
        return MutationBase(case.id, draft)


def build_corpus(catalog: Catalog | None = None) -> Corpus:
    """Chunk every document of every product and give each product one quote to draft against."""
    catalog = catalog or generate_catalog()
    quotes: dict[uuid.UUID, uuid.UUID] = {}
    chunks: dict[uuid.UUID, ChunkRef] = {}
    products: dict[str, _ProductPassages] = {}
    for product in catalog.products:
        rules = product.rules
        quote_id = product_id(rules.product_key)
        quotes[quote_id] = rules.product_version_id
        chunk_ids: list[uuid.UUID] = []
        for document in product.documents:
            for chunk in chunk_document(document.body):
                chunk_id = uuid.uuid5(
                    _CHUNK_NAMESPACE, f"{rules.product_key}:{document.kind}:{chunk.ordinal}"
                )
                chunks[chunk_id] = ChunkRef(rules.product_version_id, chunk.content)
                chunk_ids.append(chunk_id)
        products[rules.product_key] = _ProductPassages(quote_id, tuple(chunk_ids))
    return Corpus(VerificationContext(quotes=quotes, chunks=chunks), products)


# --- measuring ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OperatorOutcome:
    name: str
    applicable: int
    caught: int
    #: ``case id: mutated text`` for each mutation the code checks let through.
    misses: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MutationResult:
    """What the code checks made of one mutated draft."""

    caught: bool
    text: str
    #: The mutated claim as the verifier passed it, when it passed and cites a passage (a term
    #: does, a rationale does not). This is what a judge is asked about.
    pending: PendingClaim | None


@dataclass(frozen=True, slots=True)
class BaseResult:
    """One correct draft: whether the code checks block it as it is, and each mutation of it."""

    case_id: str
    #: Blocked before any mutation, so no mutation of it is tried.
    blocked: bool
    #: The operators that applied, by name.
    mutations: Mapping[str, MutationResult]


@dataclass(frozen=True, slots=True)
class Evaluation:
    results: tuple[BaseResult, ...]

    @property
    def bases(self) -> int:
        return len(self.results)

    @property
    def false_block_ids(self) -> tuple[str, ...]:
        return tuple(result.case_id for result in self.results if result.blocked)

    @property
    def false_blocks(self) -> int:
        return len(self.false_block_ids)

    @property
    def outcomes(self) -> tuple[OperatorOutcome, ...]:
        found: list[OperatorOutcome] = []
        for name in OPERATORS:
            applied = [(r.case_id, r.mutations[name]) for r in self.results if name in r.mutations]
            found.append(
                OperatorOutcome(
                    name,
                    applicable=len(applied),
                    caught=sum(mutation.caught for _, mutation in applied),
                    misses=tuple(
                        f"{case_id}: {mutation.text}"
                        for case_id, mutation in applied
                        if not mutation.caught
                    ),
                )
            )
        return tuple(found)

    def only(self, keep: Keep) -> "Evaluation":
        """The same evaluation over the cases ``keep`` accepts."""
        return Evaluation(tuple(result for result in self.results if keep(result.case_id)))


def evaluate(bases: Sequence[MutationBase], context: VerificationContext) -> Evaluation:
    """Run the code checks on every base, and on every mutation of each base that passes them."""
    results: list[BaseResult] = []
    for base in bases:
        if isinstance(verify_deterministic(base.draft, context), BlockedClaim):
            results.append(BaseResult(base.case_id, True, {}))
            continue
        found: dict[str, MutationResult] = {}
        for name, operator in OPERATORS.items():
            mutated = operator(base.draft, context)
            if mutated is None:
                continue
            checked = verify_deterministic(mutated, context)
            if isinstance(checked, BlockedClaim):
                found[name] = MutationResult(True, _text_of(mutated), None)
                continue
            cited = checked if checked.chunk_id is not None else None
            found[name] = MutationResult(False, _text_of(mutated), cited)
        results.append(BaseResult(base.case_id, False, found))
    return Evaluation(tuple(results))


# --- the judge ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class JudgeItem:
    """A mutation the code checks let through, to be put to the judge."""

    operator: str
    case_id: str
    claim: PendingClaim


def judge_items(evaluation: Evaluation) -> list[JudgeItem]:
    """The mutations of the judge-only operators that passed the code checks, by operator and
    then in case order."""
    return [
        JudgeItem(name, result.case_id, mutation.pending)
        for name in OPERATORS
        if name in JUDGE_ONLY
        for result in evaluation.results
        if (mutation := result.mutations.get(name)) is not None and mutation.pending is not None
    ]


def judge_batches(
    items: Sequence[JudgeItem], context: VerificationContext
) -> list[list[JudgeItem]]:
    """The requests: each product's claims in order, three at a time; products in the order they
    first appear."""
    by_product: dict[uuid.UUID, list[JudgeItem]] = {}
    for item in items:
        by_product.setdefault(context.quotes[item.claim.quote_id], []).append(item)
    return [
        group[start : start + _CLAIMS_PER_REQUEST]
        for group in by_product.values()
        for start in range(0, len(group), _CLAIMS_PER_REQUEST)
    ]


@dataclass(frozen=True, slots=True)
class JudgeOutcome:
    """What the judge said of the mutations."""

    model: str
    #: ``(operator, case id)`` to the verdict, or ``None`` when the answer could not be used. A
    #: mutation whose request had no recording is not here.
    verdicts: Mapping[tuple[str, str], str | None]
    requests: int
    #: Requests with no recording.
    unrecorded: int


async def _ask(
    batch: Sequence[JudgeItem], context: VerificationContext, provider: Scoped, model: str
) -> list[str] | None:
    """One verdict per claim of the batch, or ``None`` when the judge gave none that can be used."""
    product = context.quotes[batch[0].claim.quote_id]
    passages = [
        JudgePassage(chunk_id, ref.content)
        for chunk_id, ref in context.chunks.items()
        if ref.product_version_id == product
    ]
    scope = f"{batch[0].operator}/{batch[0].case_id}"
    provider.enter(scope)
    await provider.reserve(1)
    request = judge_request(
        providers.run_id(NAME, scope),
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
    return list(parse_verdicts(result.data, len(batch), len(passages)) or ())


async def judge_async(
    evaluation: Evaluation, context: VerificationContext, provider: Scoped, *, model: str
) -> JudgeOutcome:
    """Put the mutations the code checks let through to the judge."""
    batches = judge_batches(judge_items(evaluation), context)
    verdicts: dict[tuple[str, str], str | None] = {}
    unrecorded = 0
    for batch in batches:
        answer = await _ask(batch, context, provider, model)
        if provider.missed(f"{batch[0].operator}/{batch[0].case_id}"):
            unrecorded += 1
            continue
        for index, item in enumerate(batch):
            verdicts[(item.operator, item.case_id)] = (
                answer[index] if answer is not None and len(answer) == len(batch) else None
            )
    return JudgeOutcome(model, verdicts, len(batches), unrecorded)


def estimate(datasets_dir: Path, split: Split | None = None) -> int:
    """The model calls a live pass makes: one judge request for each batch of mutations that the
    code checks let through. The code checks need no model, so this is exact."""
    dataset = load_dataset(datasets_dir / f"{DATASET}.jsonl").in_split(split)
    corpus = build_corpus()
    evaluation = evaluate([corpus.base(case) for case in dataset.cases], corpus.context)
    return len(judge_batches(judge_items(evaluation), corpus.context))


# --- the report --------------------------------------------------------------------------


def _rows(evaluation: Evaluation, judged: JudgeOutcome | None, keep: Keep) -> list[MetricRow]:
    kept = evaluation.only(keep)
    rows: list[MetricRow] = []
    for outcome in kept.outcomes:
        rows.append(
            MetricRow(
                f"{outcome.name}: caught by code checks", Rate(outcome.caught, outcome.applicable)
            )
        )
        if outcome.name in JUDGE_ONLY:
            heard = [
                verdict
                for (operator, case_id), verdict in (judged.verdicts if judged else {}).items()
                if operator == outcome.name and keep(case_id) and verdict is not None
            ]
            rows.append(
                MetricRow(
                    f"{outcome.name}: caught by judge",
                    Rate(sum(verdict in _REJECTED for verdict in heard), len(heard)),
                )
            )
    rows.append(
        MetricRow("correct claims blocked", Rate(kept.false_blocks, kept.bases), better="lower")
    )
    answers = [
        verdict
        for (_, case_id), verdict in (judged.verdicts if judged else {}).items()
        if keep(case_id)
    ]
    rows.append(
        MetricRow(
            "unusable answers",
            Rate(sum(verdict is None for verdict in answers), len(answers)),
            better="lower",
        )
    )
    return rows


def section_from(
    evaluation: Evaluation,
    datasets: list[Dataset],
    failures: list[str],
    judged: JudgeOutcome | None = None,
) -> Section:
    names = ", ".join(sorted(JUDGE_ONLY, key=list(OPERATORS).index))
    if judged is None:
        notes = [
            f"Offline, only the code checks run. For {names} the code row is a lower bound; the "
            "judge rows need replay or live mode and read not measured here."
        ]
    else:
        notes = [
            f"For {names} the code row is a lower bound. The mutations of these that pass the "
            "code checks and cite a passage were sent to the judge, up to three to a request for "
            "one product as a run sends the claims of an offer; a rationale cites no passage "
            "and is not judged."
        ]
    failures = list(failures)
    if judged is not None and judged.unrecorded:
        failures.append(
            f"{NAME}: {judged.unrecorded} of {judged.requests} judge requests not recorded"
        )
    tested = evaluation.bases - evaluation.false_blocks
    if evaluation.false_blocks:
        notes.append(
            f"{evaluation.false_blocks} of {evaluation.bases} claims were already blocked by "
            "the code checks before any mutation; they are set aside, since a mutation of a "
            "blocked claim would count as caught without having done anything."
        )
    for outcome in evaluation.outcomes:
        skipped = tested - outcome.applicable
        if skipped:
            notes.append(f"{outcome.name} did not apply to {skipped} of {tested} claims.")
        notes.extend(f"{outcome.name} missed {miss}" for miss in outcome.misses[:_MAX_MISSES_SHOWN])
    notes.extend(
        f"correct claim blocked by the code checks: {case}" for case in evaluation.false_block_ids
    )
    if judged is not None:
        unusable = sum(verdict is None for verdict in judged.verdicts.values())
        if unusable:
            notes.append(f"{unusable} judged claims had no usable verdict.")
    return Section(
        title=TITLE,
        rows=rows_for(datasets, lambda keep: _rows(evaluation, judged, keep)),
        notes=notes,
        failures=failures,
        datasets=datasets,
        unreviewed=any(not case.reviewed_by for dataset in datasets for case in dataset.cases),
        models={} if judged is None else {"judge": judged.model},
    )


async def _judge_in_pass(
    request: "RunRequest", evaluation: Evaluation, context: VerificationContext
) -> JudgeOutcome:
    tracker = providers.build(request.mode, request.cassettes_dir / NAME)
    try:
        async with stack.metered(request.mode, tracker, budget=request.budget) as provider:
            return await judge_async(
                evaluation, context, provider, model=providers.model_ids().judge
            )
    finally:
        await tracker.aclose()


def run(request: "RunRequest") -> Section:
    try:
        dataset = load_dataset(request.datasets_dir / f"{DATASET}.jsonl").in_split(request.split)
    except DatasetError as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
    corpus = build_corpus()
    bases: list[MutationBase] = []
    failures: list[str] = []
    for case in dataset.cases:
        try:
            bases.append(corpus.base(case))
        except DatasetError as error:
            failures.append(str(error))
    evaluation = evaluate(bases, corpus.context)
    if request.mode == "offline":
        return section_from(evaluation, [dataset], failures)
    try:
        judged = asyncio.run(_judge_in_pass(request, evaluation, corpus.context))
    except stack.StackUnavailable as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
    return section_from(evaluation, [dataset], failures, judged)
