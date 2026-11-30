"""Verifier mutations: corrupt correct drafts and count what the code checks stop.

A case is a correct draft written against the seed catalog: ``input.product`` names the product,
``input.kind`` is ``term`` (with ``statement`` and ``supporting_quote``) or ``rationale`` (with
``text``). The suite builds the catalog's passages in memory with the production chunker and
finds the one passage that holds the quote, so a case never names an identifier.

Each operator turns a correct draft into a wrong one, or says it does not apply. Offline, only
the code checks run. Four operators change meaning in ways only a judge can see; for them the
code row is a lower bound and the judge row stays "not measured" until a replay or live run.
"""

import re
import unicodedata
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from proofmatch.domain.chunking import chunk_document
from proofmatch.domain.verifier import (
    BlockedClaim,
    ChunkRef,
    DraftRationale,
    DraftTermClaim,
    VerificationContext,
    verify_deterministic,
)
from proofmatch.seed.generator import Catalog, generate_catalog, product_id
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.report import MetricRow, Section
from proofmatch_evals.stats import Rate

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "DATASET",
    "JUDGE_ONLY",
    "NAME",
    "OPERATORS",
    "Corpus",
    "Evaluation",
    "MutationBase",
    "OperatorOutcome",
    "build_corpus",
    "evaluate",
    "run",
    "section_from",
]

NAME: Final = "mutations"
DATASET: Final = "mutations"

type Draft = DraftTermClaim | DraftRationale
type Operator = Callable[[Draft, VerificationContext], Draft | None]

#: Operators whose damage is in the meaning, which code checks only catch by their wording.
JUDGE_ONLY: Final = frozenset({"invent_no_fee", "flip_negation", "add_guarantee", "drop_condition"})

_MAX_MISSES_SHOWN: Final = 2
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
class Evaluation:
    bases: int
    false_blocks: int
    false_block_ids: tuple[str, ...]
    outcomes: tuple[OperatorOutcome, ...]


def evaluate(bases: Sequence[MutationBase], context: VerificationContext) -> Evaluation:
    """Run the code checks on every base and on every mutation of it."""
    false_ids = tuple(
        base.case_id
        for base in bases
        if isinstance(verify_deterministic(base.draft, context), BlockedClaim)
    )
    outcomes: list[OperatorOutcome] = []
    for name, operator in OPERATORS.items():
        applicable = caught = 0
        misses: list[str] = []
        for base in bases:
            mutated = operator(base.draft, context)
            if mutated is None:
                continue
            applicable += 1
            if isinstance(verify_deterministic(mutated, context), BlockedClaim):
                caught += 1
            else:
                misses.append(f"{base.case_id}: {_text_of(mutated)}")
        outcomes.append(OperatorOutcome(name, applicable, caught, tuple(misses)))
    return Evaluation(
        bases=len(bases),
        false_blocks=len(false_ids),
        false_block_ids=false_ids,
        outcomes=tuple(outcomes),
    )


def section_from(evaluation: Evaluation, datasets: list[Dataset], failures: list[str]) -> Section:
    rows: list[MetricRow] = []
    notes = [
        "Offline, only the code checks run. For "
        + ", ".join(sorted(JUDGE_ONLY, key=list(OPERATORS).index))
        + " the code row is a lower bound and the judge row is not measured until a replay or "
        "live run."
    ]
    for outcome in evaluation.outcomes:
        rows.append(
            MetricRow(
                f"{outcome.name}: caught by code checks", Rate(outcome.caught, outcome.applicable)
            )
        )
        rows.append(MetricRow(f"{outcome.name}: caught by judge", Rate(0, 0)))
    rows.append(
        MetricRow("correct claims blocked", Rate(evaluation.false_blocks, evaluation.bases))
    )
    for outcome in evaluation.outcomes:
        skipped = evaluation.bases - outcome.applicable
        if skipped:
            notes.append(f"{outcome.name} did not apply to {skipped} of {evaluation.bases} claims.")
        notes.extend(f"{outcome.name} missed {miss}" for miss in outcome.misses[:_MAX_MISSES_SHOWN])
    notes.extend(
        f"correct claim blocked by the code checks: {case}" for case in evaluation.false_block_ids
    )
    return Section(
        title="Verifier mutations",
        rows=rows,
        notes=notes,
        failures=failures,
        datasets=datasets,
        unreviewed=any(not case.reviewed_by for dataset in datasets for case in dataset.cases),
    )


def run(request: "RunRequest") -> Section:
    try:
        dataset = load_dataset(request.datasets_dir / f"{DATASET}.jsonl")
    except DatasetError as error:
        return Section(title="Verifier mutations", rows=[], failures=[str(error)])
    corpus = build_corpus()
    bases: list[MutationBase] = []
    failures: list[str] = []
    for case in dataset.cases:
        try:
            bases.append(corpus.base(case))
        except DatasetError as error:
            failures.append(str(error))
    return section_from(evaluate(bases, corpus.context), [dataset], failures)
