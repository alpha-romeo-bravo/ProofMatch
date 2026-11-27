"""Split the stored documents into chunks and embed them. Safe to repeat.

A chunk that is already stored for the same document and embedding model is left alone, so a
second run neither embeds nor inserts anything. Chunk text is never logged.
"""

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Final

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from proofmatch.adapters.db.tables import document_chunks
from proofmatch.application.ports import Embedder
from proofmatch.domain.chunking import chunk_document
from proofmatch.seed.generator import Catalog, document_id

__all__ = ["BATCH_SIZE", "ChunkCounts", "ingest_chunks"]

#: Chunks embedded and written per round trip.
BATCH_SIZE: Final = 64


@dataclass(frozen=True, slots=True)
class ChunkCounts:
    """Chunks written now, out of every chunk the documents produce."""

    inserted: int
    total: int


def _batches(rows: Sequence[dict[str, Any]], size: int) -> Iterator[Sequence[dict[str, Any]]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _embedding_input(row: dict[str, Any]) -> str:
    """The text that is embedded: the heading, when there is one, then the passage."""
    return f"{row['heading']}\n{row['content']}" if row["heading"] else str(row["content"])


async def ingest_chunks(
    engine: AsyncEngine, catalog: Catalog, embedder: Embedder, *, batch_size: int = BATCH_SIZE
) -> ChunkCounts:
    """Store an embedded chunk for every passage of every document in ``catalog``.

    The documents must already be loaded. Raises ``EmbedderUnavailable`` when the model cannot
    be used; chunks written by earlier batches stay.
    """
    rows: list[dict[str, Any]] = []
    for product in catalog.products:
        for document in product.documents:
            doc_id = document_id(product.rules.product_key, product.rules.version, document.kind)
            for chunk in chunk_document(document.body):
                rows.append(
                    {
                        "document_id": doc_id,
                        "product_version_id": product.rules.product_version_id,
                        "ordinal": chunk.ordinal,
                        "heading": chunk.heading,
                        "content": chunk.content,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        "content_hash": hashlib.sha256(chunk.content.encode("utf-8")).hexdigest(),
                        "embedding_model": embedder.model_id,
                    }
                )

    async with engine.connect() as connection:
        stored = {
            (row.document_id, row.content_hash)
            for row in await connection.execute(
                select(document_chunks.c.document_id, document_chunks.c.content_hash).where(
                    document_chunks.c.embedding_model == embedder.model_id
                )
            )
        }
    missing = [row for row in rows if (row["document_id"], row["content_hash"]) not in stored]

    inserted = 0
    for batch in _batches(missing, batch_size):
        vectors = await embedder.embed([_embedding_input(row) for row in batch])
        values = [{**row, "embedding": vector} for row, vector in zip(batch, vectors, strict=True)]
        statement = (
            insert(document_chunks)
            .values(values)
            .on_conflict_do_nothing()
            .returning(document_chunks.c.id)
        )
        async with engine.begin() as connection:
            inserted += len((await connection.execute(statement)).all())
    return ChunkCounts(inserted=inserted, total=len(rows))
