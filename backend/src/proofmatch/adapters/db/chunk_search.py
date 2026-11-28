"""PostgreSQL search over document chunks: exact cosine distance and full-text rank.

Every query is bound to one product version. The vector search also names the embedding model,
because vectors of different models cannot be compared. Search text is always a bound parameter.
"""

from collections.abc import Sequence
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, Numeric, Row, Select, cast, func, literal_column, select
from sqlalchemy.ext.asyncio import AsyncEngine

from proofmatch.adapters.db.tables import document_chunks, product_documents
from proofmatch.application.ports import ChunkHit

__all__ = ["SqlChunkSearch"]

#: Scores are rounded here, in the database, so no binary float noise reaches callers.
_SCORE_PLACES = 6


def _score(value: ColumnElement[Any]) -> ColumnElement[Decimal]:
    return func.round(cast(value, Numeric), _SCORE_PLACES).label("score")


def _hit(row: Row[Any]) -> ChunkHit:
    return ChunkHit(
        chunk_id=row.id,
        product_version_id=row.product_version_id,
        document_title=row.title,
        heading=row.heading,
        content=row.content,
        score=Decimal(str(row.score)),
    )


def _select(score: ColumnElement[Decimal], product_version_id: UUID) -> Select[Any]:
    return (
        select(
            document_chunks.c.id,
            document_chunks.c.product_version_id,
            product_documents.c.title,
            document_chunks.c.heading,
            document_chunks.c.content,
            score,
        )
        .join(product_documents, product_documents.c.id == document_chunks.c.document_id)
        .where(document_chunks.c.product_version_id == product_version_id)
    )


class SqlChunkSearch:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def vector(
        self, product_version_id: UUID, embedding: Sequence[float], k: int, *, embedding_model: str
    ) -> list[ChunkHit]:
        distance = document_chunks.c.embedding.cosine_distance(list(embedding))
        statement = (
            _select(_score(1 - distance), product_version_id)
            .where(document_chunks.c.embedding_model == embedding_model)
            .order_by(distance, document_chunks.c.id)
            .limit(k)
        )
        async with self._engine.connect() as connection:
            rows = (await connection.execute(statement)).all()
        return [_hit(row) for row in rows]

    async def keyword(self, product_version_id: UUID, query: str, k: int) -> list[ChunkHit]:
        # The configuration name is a constant of ours, not part of the search text.
        tsquery = func.websearch_to_tsquery(literal_column("'english'"), query)
        rank = func.ts_rank_cd(document_chunks.c.tsv, tsquery)
        statement = (
            _select(_score(rank), product_version_id)
            .where(document_chunks.c.tsv.op("@@")(tsquery))
            .order_by(rank.desc(), document_chunks.c.ordinal, document_chunks.c.id)
            .limit(k)
        )
        async with self._engine.connect() as connection:
            rows = (await connection.execute(statement)).all()
        return [_hit(row) for row in rows]
