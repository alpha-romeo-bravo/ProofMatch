"""Finding the passages of a product's documents that matter for explaining an offer.

Each question is asked two ways, by meaning (vector search) and by words (full-text search), and
the two rankings are fused by reciprocal rank. When the embedding model cannot be used the
words alone answer, and the result says so. Nothing here logs a passage or a query.
"""

import asyncio
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Final
from uuid import UUID

import structlog

from proofmatch.application.ports import ChunkHit, ChunkSearch, Embedder, EmbedderUnavailable
from proofmatch.domain.retrieval import rrf_scores

__all__ = ["TOPICS", "RetrievalResult", "Retriever"]

#: What an explanation needs to know about an offer, as short search queries.
TOPICS: Final = (
    "fees",
    "early repayment",
    "late payment",
    "eligibility conditions",
    "funding time",
)

EMBEDDER_UNAVAILABLE: Final = "embedder_unavailable"
#: Passages each kind of search proposes before fusion.
_CANDIDATES: Final = 8
#: Passages one search returns unless asked for another number.
_DEFAULT_K: Final = 4
#: Passages ``for_offer`` returns at most.
_OFFER_LIMIT: Final = 12
_SCORE_PLACES: Final = Decimal("0.000001")

_log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Passages, best first. ``degraded`` names why only part of the search could run."""

    hits: list[ChunkHit]
    degraded: str | None


def _decimal(score: Fraction) -> Decimal:
    return (Decimal(score.numerator) / Decimal(score.denominator)).quantize(_SCORE_PLACES)


class Retriever:
    def __init__(
        self, search: ChunkSearch, embedder: Embedder, *, embed_timeout_s: float = 2.0
    ) -> None:
        self._search = search
        self._embedder = embedder
        self._embed_timeout_s = embed_timeout_s
        self._topic_vectors: list[list[float]] | None = None
        self._topic_lock = asyncio.Lock()

    async def _embed(self, texts: list[str]) -> list[list[float]] | None:
        """Vectors for ``texts``, or ``None`` when the model cannot answer in time."""
        try:
            async with asyncio.timeout(self._embed_timeout_s):
                return await self._embedder.embed(texts)
        except (EmbedderUnavailable, TimeoutError):
            _log.warning("retrieval.embedder_unavailable", texts=len(texts))
            return None

    async def _topics(self) -> list[list[float]] | None:
        """The vector of every topic, embedded together once. A failure is not remembered."""
        async with self._topic_lock:
            if self._topic_vectors is None:
                self._topic_vectors = await self._embed(list(TOPICS))
            return self._topic_vectors

    async def _fuse(
        self,
        product_version_id: UUID,
        query: str,
        vector: list[float] | None,
        known: dict[UUID, ChunkHit],
    ) -> list[tuple[UUID, Fraction]]:
        """The fused, scored ranking of one query; every hit seen is added to ``known``."""
        rankings: list[list[UUID]] = []
        if vector is not None:
            by_meaning = await self._search.vector(
                product_version_id, vector, _CANDIDATES, embedding_model=self._embedder.model_id
            )
            rankings.append([hit.chunk_id for hit in by_meaning])
            for hit in by_meaning:
                known.setdefault(hit.chunk_id, hit)
        by_words = await self._search.keyword(
            product_version_id, " or ".join(query.split()), _CANDIDATES
        )
        rankings.append([hit.chunk_id for hit in by_words])
        for hit in by_words:
            known.setdefault(hit.chunk_id, hit)
        return rrf_scores(rankings)

    @staticmethod
    def _result(
        fused: list[tuple[UUID, Fraction]],
        known: dict[UUID, ChunkHit],
        limit: int,
        degraded: bool,
    ) -> RetrievalResult:
        hits = [
            ChunkHit(
                chunk_id=chunk_id,
                product_version_id=known[chunk_id].product_version_id,
                document_title=known[chunk_id].document_title,
                heading=known[chunk_id].heading,
                content=known[chunk_id].content,
                score=_decimal(score),
            )
            for chunk_id, score in fused[:limit]
        ]
        _log.info("retrieval.done", hits=len(hits), degraded=degraded)
        return RetrievalResult(hits=hits, degraded=EMBEDDER_UNAVAILABLE if degraded else None)

    async def search(
        self, product_version_id: UUID, query: str, *, k: int = _DEFAULT_K
    ) -> RetrievalResult:
        """The ``k`` best passages for ``query``, by meaning and by words together."""
        if query in TOPICS:
            topics = await self._topics()
            vector = None if topics is None else topics[TOPICS.index(query)]
        else:
            vectors = await self._embed([query])
            vector = None if vectors is None else vectors[0]
        known: dict[UUID, ChunkHit] = {}
        fused = await self._fuse(product_version_id, query, vector, known)
        return self._result(fused, known, k, degraded=vector is None)

    async def for_offer(self, product_version_id: UUID) -> RetrievalResult:
        """The passages that matter for one offer: the best of each topic, fused again, at most
        twelve."""
        topics = await self._topics()
        known: dict[UUID, ChunkHit] = {}
        rankings: list[list[UUID]] = []
        for index, topic in enumerate(TOPICS):
            vector = None if topics is None else topics[index]
            fused = await self._fuse(product_version_id, topic, vector, known)
            rankings.append([chunk_id for chunk_id, _score in fused[:_DEFAULT_K]])
        return self._result(rrf_scores(rankings), known, _OFFER_LIMIT, degraded=topics is None)
