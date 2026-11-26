"""Catalog schema, seeding and reading against a real PostgreSQL."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from proofmatch.adapters.db.catalog_repository import SqlCatalogRepository
from proofmatch.seed.generator import Catalog, generate_catalog
from proofmatch.seed.loader import SeedCounts, load_catalog

pytestmark = [pytest.mark.integration, pytest.mark.anyio]


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return generate_catalog()


@pytest.fixture
async def repository(
    migrated_engine: AsyncEngine, db_session: AsyncSession
) -> SqlCatalogRepository:
    # ``db_session`` empties every table after the test.
    return SqlCatalogRepository(migrated_engine)


async def _count(engine: AsyncEngine, table: str) -> int:
    async with engine.connect() as connection:
        result = await connection.execute(text(f"SELECT count(*) FROM {table}"))  # noqa: S608
        return int(result.scalar_one())


async def test_first_load_inserts_everything(
    migrated_engine: AsyncEngine, repository: SqlCatalogRepository, catalog: Catalog
) -> None:
    counts = await load_catalog(migrated_engine, catalog)
    assert counts == SeedCounts(
        partners=6,
        products=len(catalog.products),
        versions=len(catalog.products),
        documents=sum(len(p.documents) for p in catalog.products),
    )
    assert await _count(migrated_engine, "partners") == 6
    assert await _count(migrated_engine, "loan_products") == counts.products
    assert await _count(migrated_engine, "product_versions") == counts.versions
    assert await _count(migrated_engine, "product_documents") == counts.documents


async def test_loading_twice_changes_nothing(
    migrated_engine: AsyncEngine, repository: SqlCatalogRepository, catalog: Catalog
) -> None:
    await load_catalog(migrated_engine, catalog)
    before = await repository.catalog_version()
    again = await load_catalog(migrated_engine, catalog)
    assert again == SeedCounts(partners=0, products=0, versions=0, documents=0)
    assert await repository.catalog_version() == before
    assert await _count(migrated_engine, "product_versions") == len(catalog.products)


async def test_current_products_round_trip(
    migrated_engine: AsyncEngine, repository: SqlCatalogRepository, catalog: Catalog
) -> None:
    await load_catalog(migrated_engine, catalog)
    products = await repository.current_products()
    assert 48 <= len(products) <= 54
    expected = sorted((p.rules for p in catalog.products), key=lambda r: r.product_key)
    assert sorted(products, key=lambda r: r.product_key) == expected


async def test_partners_are_listed_by_key(
    migrated_engine: AsyncEngine, repository: SqlCatalogRepository, catalog: Catalog
) -> None:
    await load_catalog(migrated_engine, catalog)
    partners = await repository.partners()
    assert [p.key for p in partners] == sorted(p.key for p in catalog.partners)
    assert {p.name for p in partners} == {p.name for p in catalog.partners}
    assert len({p.partner_id for p in partners}) == 6


async def test_catalog_version_matches_the_generator(
    migrated_engine: AsyncEngine, repository: SqlCatalogRepository, catalog: Catalog
) -> None:
    await load_catalog(migrated_engine, catalog)
    assert await repository.catalog_version() == catalog.version


async def test_empty_catalog_has_no_products(repository: SqlCatalogRepository) -> None:
    assert await repository.current_products() == []
    assert await repository.partners() == []
    assert len(await repository.catalog_version()) == 12


async def test_stored_documents_keep_their_hash_and_tags(
    migrated_engine: AsyncEngine, repository: SqlCatalogRepository, catalog: Catalog
) -> None:
    await load_catalog(migrated_engine, catalog)
    async with migrated_engine.connect() as connection:
        rows = (
            await connection.execute(
                text("SELECT kind, body, content_hash, tags FROM product_documents")
            )
        ).all()
    assert len(rows) == sum(len(p.documents) for p in catalog.products)
    assert all(len(row.content_hash) == 64 for row in rows)
    assert any("prompt_injection" in row.tags for row in rows)


async def test_a_second_current_version_of_a_product_is_rejected(
    migrated_engine: AsyncEngine, repository: SqlCatalogRepository, catalog: Catalog
) -> None:
    await load_catalog(migrated_engine, catalog)
    with pytest.raises(IntegrityError):
        async with migrated_engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO product_versions (product_id, version, is_current, "
                    "min_amount_cents, max_amount_cents, terms_months, min_credit_band, "
                    "min_annual_income_cents, max_dti, allowed_states, allowed_purposes, "
                    "allowed_employment, rate_min, rate_max, fee_pct_min, fee_pct_max, "
                    "prepayment_penalty, late_fee_cents, sponsored) "
                    "SELECT product_id, 2, true, min_amount_cents, max_amount_cents, "
                    "terms_months, min_credit_band, min_annual_income_cents, max_dti, "
                    "allowed_states, allowed_purposes, allowed_employment, rate_min, rate_max, "
                    "fee_pct_min, fee_pct_max, prepayment_penalty, late_fee_cents, sponsored "
                    "FROM product_versions LIMIT 1"
                )
            )


async def test_only_the_current_version_is_returned(
    migrated_engine: AsyncEngine, repository: SqlCatalogRepository, catalog: Catalog
) -> None:
    await load_catalog(migrated_engine, catalog)
    async with migrated_engine.begin() as connection:
        await connection.execute(
            text("UPDATE product_versions SET is_current = false WHERE version = 1")
        )
    assert await repository.current_products() == []
