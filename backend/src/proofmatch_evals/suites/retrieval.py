"""Retrieval: whether the passage that answers a question is among the first hits of the search.

A case names a seed product and a question in ``input`` (``product``, ``query``), and gives in
``expected.passage`` a piece of text that appears in exactly one stored passage of that product.
The question goes through the production search (by meaning and by words, fused) over that
product's documents, as the explainer asks it, and the case counts as found when any of the
first four hits holds the text. No model answers anything, so this runs without recordings.
"""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol
from uuid import UUID

from proofmatch.application.retrieval import RetrievalResult
from proofmatch.domain.chunking import chunk_document
from proofmatch.seed.generator import Catalog, generate_catalog
from proofmatch_evals import stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.report import Keep, MetricRow, Section, rows_for
from proofmatch_evals.stats import Rate

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = ["DATASET", "NAME", "ParsedCase", "measure", "parse_dataset", "run", "seed_chunks"]

NAME: Final = "retrieval"
DATASET: Final = "retrieval"
TITLE: Final = "Retrieval"

#: How many hits a case may use to find its passage.
K: Final = 4
_RECALL: Final = f"recall@{K}"
_MAX_CASES_NAMED: Final = 8


class Search(Protocol):
    async def search(self, product_version_id: UUID, query: str, *, k: int) -> RetrievalResult: ...


@dataclass(frozen=True, slots=True)
class ParsedCase:
    case_id: str
    product_version_id: UUID
    query: str
    passage: str


def seed_chunks(catalog: Catalog) -> dict[str, list[str]]:
    """The text of every stored passage of each product, by product key."""
    return {
        product.rules.product_key: [
            chunk.content
            for document in product.documents
            for chunk in chunk_document(document.body)
        ]
        for product in catalog.products
    }


def _text(case: EvalCase, section: str, name: str) -> str:
    source: Mapping[str, Any] = case.input if section == "input" else case.expected
    value = source.get(name)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{case.id}: {section}.{name} must be a non-empty string")
    return value


def _parse_case(
    case: EvalCase, versions: Mapping[str, UUID], chunks: Mapping[str, Sequence[str]]
) -> ParsedCase:
    product = _text(case, "input", "product")
    query = _text(case, "input", "query")
    passage = _text(case, "expected", "passage")
    if product not in versions:
        raise DatasetError(f"{case.id}: input.product {product!r} is not a seed product")
    holding = sum(passage in chunk for chunk in chunks[product])
    if holding == 0:
        raise DatasetError(f"{case.id}: expected.passage is in no passage of {product}")
    if holding > 1:
        raise DatasetError(f"{case.id}: expected.passage is in more than one passage of {product}")
    return ParsedCase(case.id, versions[product], query, passage)


def parse_dataset(dataset: Dataset, catalog: Catalog) -> tuple[list[ParsedCase], list[str]]:
    """Check every case against the seed. Returns the usable cases and one line per bad one."""
    versions = {p.rules.product_key: p.rules.product_version_id for p in catalog.products}
    chunks = seed_chunks(catalog)
    parsed: list[ParsedCase] = []
    problems: list[str] = []
    for case in dataset.cases:
        try:
            parsed.append(_parse_case(case, versions, chunks))
        except DatasetError as error:
            problems.append(str(error))
    return parsed, problems


async def measure(dataset: Dataset, cases: Sequence[ParsedCase], search: Search) -> Section:
    """Ask each question and count the cases whose passage is among the first ``K`` hits."""
    found: dict[str, bool] = {}
    missed: list[str] = []
    words_alone = 0
    for case in cases:
        result = await search.search(case.product_version_id, case.query, k=K)
        words_alone += result.degraded is not None
        found[case.case_id] = any(case.passage in hit.content for hit in result.hits)
        if not found[case.case_id]:
            missed.append(case.case_id)

    def rows(keep: Keep) -> list[MetricRow]:
        kept = [case_id for case_id in found if keep(case_id)]
        return [
            MetricRow(
                _RECALL, Rate(sum(found[case_id] for case_id in kept), len(kept)), better="higher"
            )
        ]

    notes = [
        "A case is found when its passage is in the text of one of the first four hits; "
        "the search is the one the explainer uses.",
        "Queries are written by hand for each passage; the explainer's own query is internal.",
    ]
    if words_alone:
        notes.append(
            f"{words_alone} of {len(cases)} searches ran on words alone because the embedding "
            "model could not answer."
        )
    shown = missed[:_MAX_CASES_NAMED]
    notes += [f"missed: {case_id}" for case_id in shown]
    if len(missed) > len(shown):
        notes.append(f"missed: {len(missed) - len(shown)} more cases not named")
    return Section(
        title=TITLE,
        rows=rows_for([dataset], rows),
        notes=notes,
        datasets=[dataset],
        unreviewed=any(not case.reviewed_by for case in dataset.cases),
    )


async def _measure_in_stack(dataset: Dataset, cases: Sequence[ParsedCase]) -> Section:
    async with stack.open("offline") as eval_stack:
        return await measure(dataset, cases, eval_stack.retriever)


def run(request: "RunRequest") -> Section:
    try:
        dataset = load_dataset(request.datasets_dir / f"{DATASET}.jsonl").in_split(request.split)
    except DatasetError as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
    cases, problems = parse_dataset(dataset, generate_catalog())
    if problems:
        return Section(title=TITLE, rows=[], failures=problems)
    try:
        return asyncio.run(_measure_in_stack(dataset, cases))
    except stack.StackUnavailable as error:
        return Section(title=TITLE, rows=[], failures=[str(error)])
