"""Chunking and embedding seeded documents into PostgreSQL."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.embeddings.fake_embedder import FakeEmbedder
from proofmatch.domain.chunking import chunk_document
from proofmatch.seed.chunks import ChunkCounts, ingest_chunks
from proofmatch.seed.generator import Catalog, generate_catalog
from proofmatch.seed.loader import load_catalog

pytestmark = [pytest.mark.integration, pytest.mark.anyio]


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return generate_catalog()


@pytest.fixture
async def loaded(
    migrated_engine: AsyncEngine, db_session: AsyncSession, catalog: Catalog
) -> AsyncEngine:
    # ``db_session`` empties every table after the test.
    await load_catalog(migrated_engine, catalog)
    return migrated_engine


async def _scalar(engine: AsyncEngine, sql: str) -> int:
    async with engine.connect() as connection:
        return int((await connection.execute(text(sql))).scalar_one())


def _expected_chunks(catalog: Catalog) -> int:
    return sum(
        len(chunk_document(document.body))
        for product in catalog.products
        for document in product.documents
    )


async def test_every_document_is_chunked_and_embedded(
    loaded: AsyncEngine, catalog: Catalog
) -> None:
    counts = await ingest_chunks(loaded, catalog, FakeEmbedder())
    expected = _expected_chunks(catalog)
    assert counts == ChunkCounts(inserted=expected, total=expected)
    assert await _scalar(loaded, "SELECT count(*) FROM document_chunks") == expected
    assert (
        await _scalar(
            loaded,
            "SELECT count(*) FROM document_chunks WHERE vector_dims(embedding) <> 384 "
            "OR embedding_model <> 'fake-hash-384'",
        )
        == 0
    )
    assert (
        await _scalar(loaded, "SELECT count(*) FROM document_chunks WHERE tsv = ''::tsvector") == 0
    )


async def test_ingesting_twice_inserts_nothing_the_second_time(
    loaded: AsyncEngine, catalog: Catalog
) -> None:
    first = await ingest_chunks(loaded, catalog, FakeEmbedder())
    second = await ingest_chunks(loaded, catalog, FakeEmbedder())
    assert second == ChunkCounts(inserted=0, total=first.total)
    assert await _scalar(loaded, "SELECT count(*) FROM document_chunks") == first.total


async def test_stored_offsets_point_at_the_stored_content(
    loaded: AsyncEngine, catalog: Catalog
) -> None:
    await ingest_chunks(loaded, catalog, FakeEmbedder())
    async with loaded.connect() as connection:
        rows = (
            await connection.execute(
                text(
                    "SELECT d.body, c.content, c.char_start, c.char_end, c.ordinal "
                    "FROM document_chunks c JOIN product_documents d ON d.id = c.document_id"
                )
            )
        ).all()
    assert rows
    assert all(row.body[row.char_start : row.char_end] == row.content for row in rows)
    assert all(row.ordinal >= 0 for row in rows)


async def test_full_text_search_finds_a_chunk(loaded: AsyncEngine, catalog: Catalog) -> None:
    await ingest_chunks(loaded, catalog, FakeEmbedder())
    found = await _scalar(
        loaded,
        "SELECT count(*) FROM document_chunks "
        "WHERE tsv @@ plainto_tsquery('english', 'origination fee')",
    )
    assert found > 0


async def test_a_chunk_cannot_be_stored_twice(loaded: AsyncEngine, catalog: Catalog) -> None:
    await ingest_chunks(loaded, catalog, FakeEmbedder())
    with pytest.raises(IntegrityError):
        async with loaded.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO document_chunks (document_id, product_version_id, ordinal, "
                    "content, char_start, char_end, content_hash, embedding, embedding_model) "
                    "SELECT document_id, product_version_id, ordinal + 1000, content, char_start, "
                    "char_end, content_hash, embedding, embedding_model "
                    "FROM document_chunks LIMIT 1"
                )
            )


async def test_offsets_must_describe_a_nonempty_range(
    loaded: AsyncEngine, catalog: Catalog
) -> None:
    await ingest_chunks(loaded, catalog, FakeEmbedder())
    with pytest.raises(IntegrityError):
        async with loaded.begin() as connection:
            await connection.execute(text("UPDATE document_chunks SET char_end = char_start"))


async def test_deleting_a_document_deletes_its_chunks(
    loaded: AsyncEngine, catalog: Catalog
) -> None:
    await ingest_chunks(loaded, catalog, FakeEmbedder())
    async with loaded.begin() as connection:
        await connection.execute(
            text(
                "DELETE FROM product_documents WHERE id = "
                "(SELECT document_id FROM document_chunks LIMIT 1)"
            )
        )
    assert (
        await _scalar(
            loaded,
            "SELECT count(*) FROM document_chunks c "
            "WHERE NOT EXISTS (SELECT 1 FROM product_documents d WHERE d.id = c.document_id)",
        )
        == 0
    )
    assert await _scalar(loaded, "SELECT count(*) FROM document_chunks") < _expected_chunks(catalog)
