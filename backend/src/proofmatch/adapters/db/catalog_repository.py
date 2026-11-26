"""PostgreSQL implementation of the catalog repository (SQLAlchemy Core)."""

from typing import Any

from sqlalchemy import Row, Select, select
from sqlalchemy.ext.asyncio import AsyncEngine

from proofmatch.adapters.db.tables import (
    loan_products,
    partners,
    product_documents,
    product_versions,
)
from proofmatch.application.ports import PartnerInfo
from proofmatch.domain.catalog import ProductRules, catalog_version
from proofmatch.domain.intent import CreditBand, Employment, Purpose

__all__ = ["SqlCatalogRepository"]

_CURRENT_PRODUCTS: Select[Any] = (
    select(
        partners.c.key.label("partner_key"),
        loan_products.c.key.label("product_key"),
        loan_products.c.name,
        product_versions.c.id.label("product_version_id"),
        product_versions.c.version,
        product_versions.c.min_amount_cents,
        product_versions.c.max_amount_cents,
        product_versions.c.terms_months,
        product_versions.c.min_credit_band,
        product_versions.c.min_annual_income_cents,
        product_versions.c.max_dti,
        product_versions.c.allowed_states,
        product_versions.c.allowed_purposes,
        product_versions.c.allowed_employment,
        product_versions.c.rate_min,
        product_versions.c.rate_max,
        product_versions.c.fee_pct_min,
        product_versions.c.fee_pct_max,
        product_versions.c.prepayment_penalty,
        product_versions.c.late_fee_cents,
        product_versions.c.sponsored,
    )
    .join(loan_products, loan_products.c.id == product_versions.c.product_id)
    .join(partners, partners.c.id == loan_products.c.partner_id)
    .where(product_versions.c.is_current)
    .order_by(partners.c.key, loan_products.c.key)
)


def _rules(row: Row[Any]) -> ProductRules:
    return ProductRules(
        partner_key=row.partner_key,
        product_key=row.product_key,
        product_version_id=row.product_version_id,
        version=row.version,
        name=row.name,
        min_amount_cents=row.min_amount_cents,
        max_amount_cents=row.max_amount_cents,
        terms_months=tuple(row.terms_months),
        min_credit_band=CreditBand(row.min_credit_band),
        min_annual_income_cents=row.min_annual_income_cents,
        max_dti=row.max_dti,
        allowed_states=frozenset(row.allowed_states),
        allowed_purposes=frozenset(Purpose(value) for value in row.allowed_purposes),
        allowed_employment=frozenset(Employment(value) for value in row.allowed_employment),
        rate_min=row.rate_min,
        rate_max=row.rate_max,
        fee_pct_min=row.fee_pct_min,
        fee_pct_max=row.fee_pct_max,
        prepayment_penalty=row.prepayment_penalty,
        late_fee_cents=row.late_fee_cents,
        sponsored=row.sponsored,
    )


class SqlCatalogRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def current_products(self) -> list[ProductRules]:
        async with self._engine.connect() as connection:
            rows = (await connection.execute(_CURRENT_PRODUCTS)).all()
        return [_rules(row) for row in rows]

    async def partners(self) -> list[PartnerInfo]:
        async with self._engine.connect() as connection:
            rows = (
                await connection.execute(
                    select(partners.c.id, partners.c.key, partners.c.name).order_by(partners.c.key)
                )
            ).all()
        return [PartnerInfo(partner_id=row.id, key=row.key, name=row.name) for row in rows]

    async def catalog_version(self) -> str:
        async with self._engine.connect() as connection:
            partner_rows = (await connection.execute(select(partners.c.key, partners.c.name))).all()
            product_rows = (await connection.execute(_CURRENT_PRODUCTS)).all()
            document_rows = (
                await connection.execute(
                    select(
                        product_documents.c.product_version_id,
                        product_documents.c.kind,
                        product_documents.c.content_hash,
                    )
                    .join(
                        product_versions,
                        product_versions.c.id == product_documents.c.product_version_id,
                    )
                    .where(product_versions.c.is_current)
                )
            ).all()
        return catalog_version(
            [(row.key, row.name) for row in partner_rows],
            [_rules(row) for row in product_rows],
            [(row.product_version_id, row.kind, row.content_hash) for row in document_rows],
        )
