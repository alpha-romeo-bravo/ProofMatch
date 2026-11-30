"""The retrieval suite: whether the passage that answers a question is among the first four hits."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from proofmatch.application.ports import ChunkHit
from proofmatch.application.retrieval import RetrievalResult
from proofmatch.seed.generator import Catalog, generate_catalog
from proofmatch_evals import stack
from proofmatch_evals.cases import Dataset, EvalCase, load_dataset
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.report import ALL_CASES, MetricRow, Section
from proofmatch_evals.suites import retrieval
from tests.unit.evals import directions

pytestmark = pytest.mark.anyio

DATASETS = REPO_ROOT / "evals" / "datasets"
PRODUCT = "brindlewick-first-step"
PASSAGE = "There is no prepayment penalty on Brindlewick First Step"


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return generate_catalog()


def _case(case_id: str = "r1", **overrides: Any) -> EvalCase:
    base: dict[str, Any] = {
        "id": case_id,
        "split": "dev",
        "tags": ["test"],
        "input": {"product": PRODUCT, "query": "Is there a penalty for repaying early?"},
        "expected": {"passage": PASSAGE},
        "author": "drafted",
        "reviewed_by": "",
    }
    base.update(overrides)
    return EvalCase(**base)


def _dataset(*cases: EvalCase) -> Dataset:
    return Dataset(name="retrieval", cases=tuple(cases), sha256="0" * 64)


def _hit(content: str) -> ChunkHit:
    from decimal import Decimal

    return ChunkHit(
        chunk_id=uuid4(),
        product_version_id=uuid4(),
        document_title="t",
        heading="",
        content=content,
        score=Decimal("0.1"),
    )


class _Search:
    """Answers each query with the passages given for it, and notes how it was asked."""

    def __init__(self, answers: dict[str, list[str]], *, degraded: str | None = None) -> None:
        self._answers = answers
        self._degraded = degraded
        self.asked: list[tuple[UUID, str, int]] = []

    async def search(self, product_version_id: UUID, query: str, *, k: int) -> RetrievalResult:
        self.asked.append((product_version_id, query, k))
        return RetrievalResult(
            hits=[_hit(text) for text in self._answers.get(query, [])][:k],
            degraded=self._degraded,
        )


def _rows(section: Section) -> dict[str, MetricRow]:
    """The rows over every case, by the name the suite gives them."""
    return {row.name.removeprefix(ALL_CASES): row for row in section.rows if not row.headline}


def _headline(section: Section) -> dict[str, MetricRow]:
    return {row.name: row for row in section.rows if row.headline}


def test_a_case_names_its_product_version_query_and_passage(catalog: Catalog) -> None:
    parsed, problems = retrieval.parse_dataset(_dataset(_case()), catalog)

    assert problems == []
    assert [(p.case_id, p.query, p.passage) for p in parsed] == [
        ("r1", "Is there a penalty for repaying early?", PASSAGE)
    ]
    rules = next(p.rules for p in catalog.products if p.rules.product_key == PRODUCT)
    assert parsed[0].product_version_id == rules.product_version_id


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input": {"product": "nobody-loans", "query": "q"}}, "not a seed product"),
        ({"input": {"product": PRODUCT, "query": " "}}, "input.query"),
        ({"input": {"product": PRODUCT}}, "input.query"),
        ({"input": {"query": "q"}}, "input.product"),
        ({"expected": {}}, "expected.passage"),
        ({"expected": {"passage": ""}}, "expected.passage"),
        ({"expected": {"passage": "text that is in no passage"}}, "no passage"),
        ({"expected": {"passage": "Brindlewick First Step"}}, "more than one passage"),
    ],
)
def test_a_case_that_cannot_be_used_is_a_dataset_error_naming_it(
    catalog: Catalog, overrides: dict[str, Any], message: str
) -> None:
    parsed, problems = retrieval.parse_dataset(_dataset(_case("r9", **overrides)), catalog)

    assert parsed == []
    assert len(problems) == 1
    assert problems[0].startswith("r9: ")
    assert message in problems[0]


def test_the_passage_must_be_in_a_passage_of_that_product_not_another(catalog: Catalog) -> None:
    other = _case("r2", expected={"passage": "There is no prepayment penalty on Saltmarrow"})

    parsed, problems = retrieval.parse_dataset(_dataset(other), catalog)

    assert parsed == []
    assert "no passage" in problems[0]


async def test_recall_counts_the_cases_whose_passage_is_among_the_hits(catalog: Catalog) -> None:
    cases = [
        _case("hit", input={"product": PRODUCT, "query": "early?"}),
        _case(
            "miss",
            input={"product": PRODUCT, "query": "funding?"},
            expected={"passage": "within 4 business days"},
        ),
    ]
    search = _Search(
        {
            "early?": ["unrelated", f"...{PASSAGE}. The loan can be repaid..."],
            "funding?": ["unrelated", "also unrelated"],
        }
    )
    dataset = _dataset(*cases)
    parsed, problems = retrieval.parse_dataset(dataset, catalog)
    assert problems == []

    section = await retrieval.measure(dataset, parsed, search)

    recall = _rows(section)["recall@4"].rate
    assert (recall.k, recall.n) == (1, 2)
    assert any("miss" in note for note in section.notes)
    assert section.failures == []
    assert [k for _, _, k in search.asked] == [4, 4]


async def test_a_search_that_ran_on_words_alone_is_noted(catalog: Catalog) -> None:
    dataset = _dataset(_case())
    parsed, _ = retrieval.parse_dataset(dataset, catalog)
    search = _Search({}, degraded="embedder_unavailable")

    section = await retrieval.measure(dataset, parsed, search)

    assert any("words alone" in note for note in section.notes)


async def test_the_section_names_its_dataset_and_marks_unreviewed_cases(catalog: Catalog) -> None:
    dataset = _dataset(_case())
    parsed, _ = retrieval.parse_dataset(dataset, catalog)

    section = await retrieval.measure(dataset, parsed, _Search({}))

    assert section.datasets == [dataset]
    assert section.unreviewed
    assert section.title == "Retrieval"
    assert section.models == {}


async def test_no_cases_measure_nothing(catalog: Catalog) -> None:
    section = await retrieval.measure(_dataset(), [], _Search({}))

    assert _rows(section)["recall@4"].rate.n == 0


def test_the_shipped_dataset_loads_and_every_case_can_be_used(catalog: Catalog) -> None:
    dataset = load_dataset(DATASETS / "retrieval.jsonl")

    parsed, problems = retrieval.parse_dataset(dataset, catalog)

    assert problems == []
    assert len(parsed) == len(dataset.cases) >= 20
    assert {case.split for case in dataset.cases} == {"dev", "test"}
    assert all(
        case.author == "drafted" and (case.split == "test" or case.reviewed_by == "")
        for case in dataset.cases
    )
    assert len({case.input["query"] for case in dataset.cases}) == len(dataset.cases)


def test_a_broken_dataset_file_is_a_failure_that_needs_no_database(tmp_path: Path) -> None:
    (tmp_path / "retrieval.jsonl").write_text("not json\n", encoding="utf-8")
    request = RunRequest("offline", None, tmp_path, tmp_path)

    section = retrieval.run(request)

    assert len(section.failures) == 1
    assert section.failures[0].startswith("retrieval.jsonl: line 1")


def test_a_case_that_cannot_be_used_fails_the_run_before_any_database_is_opened(
    tmp_path: Path,
) -> None:
    line = (
        '{"id": "r1", "split": "dev", "tags": ["t"], "input": {"product": "nobody", "query": "q"},'
        ' "expected": {"passage": "p"}, "author": "drafted", "reviewed_by": ""}\n'
    )
    (tmp_path / "retrieval.jsonl").write_text(line, encoding="utf-8")

    section = retrieval.run(RunRequest("offline", None, tmp_path, tmp_path))

    assert len(section.failures) == 1
    assert "not a seed product" in section.failures[0]


def test_an_unreachable_database_is_one_failure_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_file = DATASETS / "retrieval.jsonl"
    (tmp_path / "retrieval.jsonl").write_bytes(dataset_file.read_bytes())

    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise stack.StackUnavailable("the eval database is not reachable")

    monkeypatch.setattr(stack, "open", unreachable)

    section = retrieval.run(RunRequest("offline", None, tmp_path, tmp_path))

    assert section.failures == ["the eval database is not reachable"]


def test_seed_chunks_hold_each_passage_of_each_product_once(catalog: Catalog) -> None:
    chunks: Sequence[str] = retrieval.seed_chunks(catalog)[PRODUCT]

    assert len(chunks) == len(set(chunks))
    assert sum(PASSAGE in chunk for chunk in chunks) == 1


async def test_every_row_has_the_direction_the_table_gives_it(catalog: Catalog) -> None:
    dataset = _dataset(_case())
    parsed, _ = retrieval.parse_dataset(dataset, catalog)

    section = await retrieval.measure(dataset, parsed, _Search({}))

    directions.check("retrieval", section)


async def test_the_note_says_the_queries_are_written_by_hand(catalog: Catalog) -> None:
    dataset = _dataset(_case())
    parsed, _ = retrieval.parse_dataset(dataset, catalog)

    section = await retrieval.measure(dataset, parsed, _Search({}))

    assert (
        "Queries are written by hand for each passage; the explainer's own query is internal."
        in section.notes
    )


async def test_headline_rows_are_measured_on_reviewed_cases_only(catalog: Catalog) -> None:
    reviewed = _case("hit", reviewed_by="someone")
    other = _case("miss", input={"product": PRODUCT, "query": "early again?"})
    dataset = _dataset(reviewed, other)
    parsed, _ = retrieval.parse_dataset(dataset, catalog)
    search = _Search({"Is there a penalty for repaying early?": [PASSAGE]})

    section = await retrieval.measure(dataset, parsed, search)

    headline = _headline(section)["recall@4"].rate
    assert (headline.k, headline.n) == (1, 1)
    everything = _rows(section)["recall@4"].rate
    assert (everything.k, everything.n) == (1, 2)


async def test_with_no_reviewed_case_the_headline_row_is_not_measured(catalog: Catalog) -> None:
    dataset = _dataset(_case())
    parsed, _ = retrieval.parse_dataset(dataset, catalog)

    section = await retrieval.measure(dataset, parsed, _Search({}))

    assert _headline(section)["recall@4"].rate.n == 0
