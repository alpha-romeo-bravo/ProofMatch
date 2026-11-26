"""Write a generated catalog to the database. Safe to repeat: existing rows are left alone."""

from dataclasses import dataclass
from typing import Any

from sqlalchemy import Table
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from proofmatch.adapters.db.tables import (
    loan_products,
    partners,
    product_documents,
    product_versions,
)
from proofmatch.seed.generator import Catalog, document_id, partner_id, product_id

__all__ = ["SeedCounts", "load_catalog"]


@dataclass(frozen=True, slots=True)
class SeedCounts:
    """How many rows of each kind were inserted (rows that already existed are not counted)."""

    partners: int
    products: int
    versions: int
    documents: int


async def _insert_missing(
    connection: AsyncConnection, table: Table, rows: list[dict[str, Any]]
) -> int:
    if not rows:
        return 0
    statement = insert(table).values(rows).on_conflict_do_nothing().returning(table.c.id)
    return len((await connection.execute(statement)).all())


async def load_catalog(engine: AsyncEngine, catalog: Catalog) -> SeedCounts:
    """Insert every partner, product, version and document that is not already stored.

    A row that conflicts with an existing natural key is skipped, never updated: catalog rows
    are immutable once written.
    """
    partner_rows = [
        {"id": partner_id(partner.key), "key": partner.key, "name": partner.name}
        for partner in catalog.partners
    ]
    product_rows = [
        {
            "id": product_id(product.rules.product_key),
            "partner_id": partner_id(product.rules.partner_key),
            "key": product.rules.product_key,
            "name": product.rules.name,
        }
        for product in catalog.products
    ]
    version_rows = [
        {
            "id": product.rules.product_version_id,
            "product_id": product_id(product.rules.product_key),
            "version": product.rules.version,
            "is_current": True,
            "min_amount_cents": product.rules.min_amount_cents,
            "max_amount_cents": product.rules.max_amount_cents,
            "terms_months": list(product.rules.terms_months),
            "min_credit_band": product.rules.min_credit_band.value,
            "min_annual_income_cents": product.rules.min_annual_income_cents,
            "max_dti": product.rules.max_dti,
            "allowed_states": sorted(product.rules.allowed_states),
            "allowed_purposes": sorted(p.value for p in product.rules.allowed_purposes),
            "allowed_employment": sorted(e.value for e in product.rules.allowed_employment),
            "rate_min": product.rules.rate_min,
            "rate_max": product.rules.rate_max,
            "fee_pct_min": product.rules.fee_pct_min,
            "fee_pct_max": product.rules.fee_pct_max,
            "prepayment_penalty": product.rules.prepayment_penalty,
            "late_fee_cents": product.rules.late_fee_cents,
            "sponsored": product.rules.sponsored,
        }
        for product in catalog.products
    ]
    document_rows = [
        {
            "id": document_id(product.rules.product_key, product.rules.version, document.kind),
            "product_version_id": product.rules.product_version_id,
            "kind": document.kind,
            "title": document.title,
            "body": document.body,
            "content_hash": document.content_hash,
            "tags": list(document.tags),
        }
        for product in catalog.products
        for document in product.documents
    ]
    async with engine.begin() as connection:
        return SeedCounts(
            partners=await _insert_missing(connection, partners, partner_rows),
            products=await _insert_missing(connection, loan_products, product_rows),
            versions=await _insert_missing(connection, product_versions, version_rows),
            documents=await _insert_missing(connection, product_documents, document_rows),
        )
