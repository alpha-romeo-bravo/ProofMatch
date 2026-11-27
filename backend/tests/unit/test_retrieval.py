"""Hybrid retrieval over a fake search: fusion, topic vectors and the keyword-only fallback."""

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from uuid import UUID

import pytest

from proofmatch.application.ports import ChunkHit, EmbedderUnavailable
from proofmatch.application.retrieval import TOPICS, RetrievalResult, Retriever
from tests.conftest import LogCapture

pytestmark = pytest.mark.anyio

PRODUCT = UUID(int=900)


def hit(n: int, score: str = "0") -> ChunkHit:
    return ChunkHit(
        chunk_id=UUID(int=n),
        product_version_id=PRODUCT,
        document_title=f"Document {n}",
        heading="",
        content=f"Passage {n}.",
        score=Decimal(score),
    )


def ids(hits: list[ChunkHit]) -> list[int]:
    return [h.chunk_id.int for h in hits]


class FakeSearch:
    """Answers from fixed rankings and records every call."""

    def __init__(
        self,
        vector: dict[str, list[ChunkHit]] | None = None,
        keyword: dict[str, list[ChunkHit]] | None = None,
    ) -> None:
        # Vector answers are keyed by the first component of the embedding, which the test
        # embedder sets to the position of the text it was asked to embed.
        self.vector_by_key = vector or {}
        self.keyword_by_query = keyword or {}
        self.vector_calls: list[tuple[UUID, float, int, str]] = []
        self.keyword_calls: list[tuple[UUID, str, int]] = []

    async def vector(
        self, product_version_id: UUID, embedding: Sequence[float], k: int, *, embedding_model: str
    ) -> list[ChunkHit]:
        self.vector_calls.append((product_version_id, embedding[0], k, embedding_model))
        return self.vector_by_key.get(f"{embedding[0]:g}", [])[:k]

    async def keyword(self, product_version_id: UUID, query: str, k: int) -> list[ChunkHit]:
        self.keyword_calls.append((product_version_id, query, k))
        return self.keyword_by_query.get(query, [])[:k]


class PositionEmbedder:
    """Embeds the text at position ``i`` of a call as a vector starting with ``i``."""

    model_id = "position-test"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(i), 0.0] for i, _ in enumerate(texts)]


class FailingEmbedder:
    model_id = "failing-test"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbedderUnavailable("the model is not loaded")


class HangingEmbedder:
    model_id = "hanging-test"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        await asyncio.Event().wait()
        return []


class FlakyEmbedder(PositionEmbedder):
    """Fails on the first call, then works."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.calls:
            self.calls.append(list(texts))
            raise EmbedderUnavailable("not yet")
        return await super().embed(texts)


def test_the_topics_are_exactly_these() -> None:
    assert TOPICS == (
        "fees",
        "early repayment",
        "late payment",
        "eligibility conditions",
        "funding time",
    )


async def test_search_fuses_vector_and_keyword_rankings() -> None:
    # "late payment" is the third topic, so its vector starts with 2.
    search = FakeSearch(
        vector={"2": [hit(1), hit(2), hit(3)]},
        keyword={"late or payment": [hit(2), hit(4), hit(1)]},
    )
    result = await Retriever(search, PositionEmbedder()).search(PRODUCT, "late payment")
    # 1: 1/61 + 1/63   2: 1/62 + 1/61   3: 1/63   4: 1/62
    assert ids(result.hits) == [2, 1, 4, 3]
    assert result.degraded is None
    assert result.hits[0].score == Decimal("0.032522")  # 1/62 + 1/61 to six places


async def test_search_returns_at_most_k_hits() -> None:
    search = FakeSearch(
        vector={"0": [hit(n) for n in range(1, 9)]},
        keyword={"fees": [hit(n) for n in range(9, 17)]},
    )
    retriever = Retriever(search, PositionEmbedder())
    assert len((await retriever.search(PRODUCT, "fees", k=3)).hits) == 3
    assert len((await retriever.search(PRODUCT, "fees")).hits) == 4


async def test_each_search_asks_for_the_top_eight_of_each_kind() -> None:
    search = FakeSearch()
    await Retriever(search, PositionEmbedder()).search(PRODUCT, "late payment")
    assert search.vector_calls == [(PRODUCT, 2.0, 8, "position-test")]
    assert search.keyword_calls == [(PRODUCT, "late or payment", 8)]


async def test_keyword_text_joins_the_words_with_or() -> None:
    search = FakeSearch()
    await Retriever(search, PositionEmbedder()).search(PRODUCT, "eligibility conditions")
    assert [call[1] for call in search.keyword_calls] == ["eligibility or conditions"]


async def test_a_query_that_is_not_a_topic_is_embedded_by_itself() -> None:
    embedder = PositionEmbedder()
    search = FakeSearch()
    await Retriever(search, embedder).search(PRODUCT, "grace period")
    assert embedder.calls == [["grace period"]]
    assert search.vector_calls[0][1] == 0.0


async def test_for_offer_runs_every_topic_and_fuses_them_again() -> None:
    search = FakeSearch(
        vector={"0": [hit(1), hit(2)], "2": [hit(2), hit(3)]},
        keyword={"fees": [hit(1)], "late or payment": [hit(2)]},
    )
    result = await Retriever(search, PositionEmbedder()).for_offer(PRODUCT)
    assert [call[1] for call in search.keyword_calls] == [
        "fees",
        "early or repayment",
        "late or payment",
        "eligibility or conditions",
        "funding or time",
    ]
    # Fees fuse to [1, 2] and late payment to [2, 3]; fused again:
    # 1: 1/61   2: 1/62 + 1/61   3: 1/62.
    assert ids(result.hits) == [2, 1, 3]
    assert result.degraded is None
    assert result.hits[0].score > result.hits[1].score > result.hits[2].score


async def test_for_offer_returns_at_most_twelve_unique_chunks() -> None:
    # Every topic finds one passage all of them share and five of its own.
    vector = {str(i): [hit(100)] + [hit(i * 10 + n) for n in range(1, 6)] for i in range(5)}
    result = await Retriever(FakeSearch(vector=vector), PositionEmbedder()).for_offer(PRODUCT)
    found = ids(result.hits)
    assert len(found) == len(set(found)) == 12
    assert found[0] == 100


async def test_topic_vectors_are_embedded_once_across_calls() -> None:
    embedder = PositionEmbedder()
    retriever = Retriever(FakeSearch(), embedder)
    await retriever.for_offer(PRODUCT)
    await retriever.for_offer(PRODUCT)
    await retriever.search(PRODUCT, "fees")
    assert embedder.calls == [list(TOPICS)]


async def test_concurrent_calls_embed_the_topics_once() -> None:
    embedder = PositionEmbedder()
    retriever = Retriever(FakeSearch(), embedder)
    await asyncio.gather(retriever.for_offer(PRODUCT), retriever.for_offer(UUID(int=901)))
    assert len(embedder.calls) == 1


async def test_an_embedder_that_fails_gives_keyword_results_and_a_reason(
    log_capture: LogCapture,
) -> None:
    search = FakeSearch(keyword={"late or payment": [hit(7), hit(8)]})
    result = await Retriever(search, FailingEmbedder()).search(PRODUCT, "late payment")
    # Keyword ranking alone: 1/61 and 1/62.
    assert result == RetrievalResult(
        hits=[
            replace(hit(7), score=Decimal("0.016393")),
            replace(hit(8), score=Decimal("0.016129")),
        ],
        degraded="embedder_unavailable",
    )
    assert search.vector_calls == []
    assert "retrieval.embedder_unavailable" in log_capture.text


async def test_for_offer_without_an_embedder_uses_keywords_only() -> None:
    search = FakeSearch(keyword={"fees": [hit(1)], "funding or time": [hit(2)]})
    result = await Retriever(search, FailingEmbedder()).for_offer(PRODUCT)
    assert ids(result.hits) == [1, 2]
    assert result.degraded == "embedder_unavailable"
    assert search.vector_calls == []


async def test_an_embedder_that_hangs_times_out_into_keyword_results() -> None:
    search = FakeSearch(keyword={"fees": [hit(1)]})
    retriever = Retriever(search, HangingEmbedder(), embed_timeout_s=0.05)
    result = await retriever.search(PRODUCT, "fees")
    assert ids(result.hits) == [1]
    assert result.degraded == "embedder_unavailable"


async def test_a_failed_embedding_is_not_remembered() -> None:
    search = FakeSearch(vector={"0": [hit(5)]}, keyword={"fees": [hit(6)]})
    retriever = Retriever(search, FlakyEmbedder())
    first = await retriever.search(PRODUCT, "fees")
    second = await retriever.search(PRODUCT, "fees")
    assert first.degraded == "embedder_unavailable"
    assert second.degraded is None
    assert set(ids(second.hits)) == {5, 6}
