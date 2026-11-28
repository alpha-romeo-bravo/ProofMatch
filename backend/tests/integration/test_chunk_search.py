"""Hybrid retrieval against the real database, over chunks embedded by the fake embedder."""

from collections.abc import Sequence
from decimal import Decimal
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.chunk_search import SqlChunkSearch
from proofmatch.adapters.embeddings.fake_embedder import FAKE_MODEL_ID, FakeEmbedder
from proofmatch.application.ports import EmbedderUnavailable
from proofmatch.application.retrieval import Retriever
from proofmatch.seed.chunks import ingest_chunks
from proofmatch.seed.documents import TAG_CONDITIONAL_FEE
from proofmatch.seed.generator import Catalog, generate_catalog
from proofmatch.seed.loader import load_catalog

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

WAIVER = "No late fee is charged if a payment is missed during the first 30 days"


class UnavailableEmbedder:
    model_id = FAKE_MODEL_ID

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbedderUnavailable("the model is not loaded")


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return generate_catalog()


@pytest.fixture
async def engine(
    migrated_engine: AsyncEngine, db_session: AsyncSession, catalog: Catalog
) -> AsyncEngine:
    # ``db_session`` empties every table after the test.
    await load_catalog(migrated_engine, catalog)
    await ingest_chunks(migrated_engine, catalog, FakeEmbedder())
    return migrated_engine


@pytest.fixture
def conditional_fee_version(catalog: Catalog) -> UUID:
    for product in catalog.products:
        if any(TAG_CONDITIONAL_FEE in document.tags for document in product.documents):
            return product.rules.product_version_id
    raise AssertionError("the catalog has no conditional fee product")


def test_the_catalog_has_a_conditional_fee_product(conditional_fee_version: UUID) -> None:
    assert isinstance(conditional_fee_version, UUID)


async def test_late_payment_finds_the_waiver_in_the_top_four(
    engine: AsyncEngine, conditional_fee_version: UUID
) -> None:
    retriever = Retriever(SqlChunkSearch(engine), FakeEmbedder())
    result = await retriever.search(conditional_fee_version, "late payment")
    assert result.degraded is None
    assert len(result.hits) <= 4
    assert any(WAIVER in hit.content for hit in result.hits)


async def test_keyword_only_still_finds_the_waiver(
    engine: AsyncEngine, conditional_fee_version: UUID
) -> None:
    retriever = Retriever(SqlChunkSearch(engine), UnavailableEmbedder())
    result = await retriever.search(conditional_fee_version, "late payment")
    assert result.degraded == "embedder_unavailable"
    assert any(WAIVER in hit.content for hit in result.hits)


async def test_for_offer_covers_the_waiver_and_stays_within_twelve(
    engine: AsyncEngine, conditional_fee_version: UUID
) -> None:
    result = await Retriever(SqlChunkSearch(engine), FakeEmbedder()).for_offer(
        conditional_fee_version
    )
    assert 0 < len(result.hits) <= 12
    assert len({hit.chunk_id for hit in result.hits}) == len(result.hits)
    assert any(WAIVER in hit.content for hit in result.hits)
    scores = [hit.score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(score, Decimal) for score in scores)


async def test_for_offer_never_returns_a_chunk_of_another_version(
    engine: AsyncEngine, catalog: Catalog
) -> None:
    retriever = Retriever(SqlChunkSearch(engine), FakeEmbedder())
    checked = 0
    for product in catalog.products[:12]:
        version = product.rules.product_version_id
        result = await retriever.for_offer(version)
        assert result.hits
        assert {hit.product_version_id for hit in result.hits} == {version}
        async with engine.connect() as connection:
            owners = (
                (
                    await connection.execute(
                        text(
                            "SELECT DISTINCT product_version_id FROM document_chunks "
                            "WHERE id = ANY(:ids)"
                        ),
                        {"ids": [hit.chunk_id for hit in result.hits]},
                    )
                )
                .scalars()
                .all()
            )
        assert owners == [version]
        checked += 1
    assert checked == 12


async def test_both_searches_stay_inside_the_version(engine: AsyncEngine, catalog: Catalog) -> None:
    search = SqlChunkSearch(engine)
    [vector] = await FakeEmbedder().embed(["late payment fee"])
    for product in catalog.products[:5]:
        version = product.rules.product_version_id
        by_meaning = await search.vector(version, vector, 50, embedding_model=FAKE_MODEL_ID)
        by_words = await search.keyword(version, "fee or payment", 50)
        assert by_meaning
        assert by_words
        assert {hit.product_version_id for hit in by_meaning + by_words} == {version}


async def test_vector_search_ignores_chunks_of_another_embedding_model(
    engine: AsyncEngine, conditional_fee_version: UUID
) -> None:
    search = SqlChunkSearch(engine)
    [vector] = await FakeEmbedder().embed(["late payment"])
    before = await search.vector(conditional_fee_version, vector, 50, embedding_model=FAKE_MODEL_ID)
    assert before
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE document_chunks SET embedding_model = 'other-model' "
                "WHERE product_version_id = :version"
            ),
            {"version": conditional_fee_version},
        )
    assert (
        await search.vector(conditional_fee_version, vector, 50, embedding_model=FAKE_MODEL_ID)
        == []
    )
    other = await search.vector(conditional_fee_version, vector, 50, embedding_model="other-model")
    assert [hit.chunk_id for hit in other] == [hit.chunk_id for hit in before]


async def test_vector_search_is_exact_and_nearest_first(
    engine: AsyncEngine, conditional_fee_version: UUID
) -> None:
    search = SqlChunkSearch(engine)
    async with engine.connect() as connection:
        row = (
            await connection.execute(
                text(
                    "SELECT id, heading, content FROM document_chunks "
                    "WHERE product_version_id = :version ORDER BY ordinal, id LIMIT 1"
                ),
                {"version": conditional_fee_version},
            )
        ).one()
    embedded_text = f"{row.heading}\n{row.content}" if row.heading else row.content
    [vector] = await FakeEmbedder().embed([embedded_text])
    hits = await search.vector(conditional_fee_version, vector, 5, embedding_model=FAKE_MODEL_ID)
    assert hits[0].chunk_id == row.id
    assert hits[0].score == Decimal("1")
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert len(hits) == 5


async def test_keyword_search_is_ranked_limited_and_repeatable(
    engine: AsyncEngine, conditional_fee_version: UUID
) -> None:
    search = SqlChunkSearch(engine)
    first = await search.keyword(conditional_fee_version, "late or payment", 3)
    again = await search.keyword(conditional_fee_version, "late or payment", 3)
    assert len(first) == 3
    assert first == again
    assert [hit.score for hit in first] == sorted((hit.score for hit in first), reverse=True)
    assert first[0].document_title
    assert all(isinstance(hit.score, Decimal) and hit.score > 0 for hit in first)


async def test_keyword_search_treats_the_query_as_data(
    engine: AsyncEngine, conditional_fee_version: UUID
) -> None:
    search = SqlChunkSearch(engine)
    hostile = "'); DROP TABLE document_chunks; --"
    assert await search.keyword(conditional_fee_version, hostile, 5) == []
    assert await search.keyword(conditional_fee_version, "", 5) == []
    async with engine.connect() as connection:
        count = (
            await connection.execute(text("SELECT count(*) FROM document_chunks"))
        ).scalar_one()
    assert count > 0
