"""Catalog: partners, loan products, product versions and product documents.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-27 00:00:02
"""

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Written out here, not imported: a migration must not change when code does.
_CREDIT_BANDS = ("excellent", "good", "fair", "poor")
_DOCUMENT_KINDS = ("terms", "fees", "prepayment", "eligibility", "funding")


def _in_list(values: Sequence[str]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _id_column() -> sa.Column[Any]:
    return sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("uuidv7()"))


def _created_at_column() -> sa.Column[Any]:
    return sa.Column(
        "created_at",
        sa.DateTime(timezone=True),
        server_default=sa.text("now()"),
        nullable=False,
    )


def upgrade() -> None:
    op.create_table(
        "partners",
        _id_column(),
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        _created_at_column(),
        sa.PrimaryKeyConstraint("id", name="pk_partners"),
        sa.UniqueConstraint("key", name="uq_partners_key"),
    )

    op.create_table(
        "loan_products",
        _id_column(),
        sa.Column("partner_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        _created_at_column(),
        sa.PrimaryKeyConstraint("id", name="pk_loan_products"),
        sa.ForeignKeyConstraint(
            ["partner_id"], ["partners.id"], name="fk_loan_products_partner_id"
        ),
        # Also indexes the partner foreign key: partner_id leads.
        sa.UniqueConstraint("partner_id", "key", name="uq_loan_products_partner_id_key"),
    )

    op.create_table(
        "product_versions",
        _id_column(),
        sa.Column("product_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("is_current", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column(
            "effective_from",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("min_amount_cents", sa.BigInteger(), nullable=False),
        sa.Column("max_amount_cents", sa.BigInteger(), nullable=False),
        sa.Column("terms_months", postgresql.ARRAY(sa.Integer()), nullable=False),
        sa.Column("min_credit_band", sa.Text(), nullable=False),
        sa.Column("min_annual_income_cents", sa.BigInteger(), nullable=False),
        sa.Column("max_dti", sa.Numeric(4, 3), nullable=False),
        sa.Column("allowed_states", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("allowed_purposes", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("allowed_employment", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("rate_min", sa.Numeric(6, 3), nullable=False),
        sa.Column("rate_max", sa.Numeric(6, 3), nullable=False),
        sa.Column("fee_pct_min", sa.Numeric(6, 3), nullable=False),
        sa.Column("fee_pct_max", sa.Numeric(6, 3), nullable=False),
        sa.Column("prepayment_penalty", sa.Boolean(), nullable=False),
        sa.Column("late_fee_cents", sa.BigInteger(), nullable=False),
        sa.Column("sponsored", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_product_versions"),
        sa.ForeignKeyConstraint(
            ["product_id"], ["loan_products.id"], name="fk_product_versions_product_id"
        ),
        # Also indexes the product foreign key: product_id leads.
        sa.UniqueConstraint("product_id", "version", name="uq_product_versions_product_id_version"),
        sa.CheckConstraint("version >= 1", name="ck_product_versions_version_positive"),
        sa.CheckConstraint(
            "min_amount_cents > 0 AND max_amount_cents >= min_amount_cents",
            name="ck_product_versions_amounts",
        ),
        sa.CheckConstraint(
            "cardinality(terms_months) >= 1", name="ck_product_versions_terms_not_empty"
        ),
        sa.CheckConstraint(
            f"min_credit_band IN ({_in_list(_CREDIT_BANDS)})",
            name="ck_product_versions_min_credit_band",
        ),
        sa.CheckConstraint("min_annual_income_cents >= 0", name="ck_product_versions_income"),
        sa.CheckConstraint("max_dti > 0", name="ck_product_versions_max_dti"),
        sa.CheckConstraint(
            "rate_min >= 0 AND rate_max >= rate_min", name="ck_product_versions_rates"
        ),
        sa.CheckConstraint(
            "fee_pct_min >= 0 AND fee_pct_max >= fee_pct_min", name="ck_product_versions_fees"
        ),
        sa.CheckConstraint("late_fee_cents >= 0", name="ck_product_versions_late_fee"),
    )
    op.create_index(
        "uq_product_versions_one_current",
        "product_versions",
        ["product_id"],
        unique=True,
        postgresql_where=sa.text("is_current"),
    )

    op.create_table(
        "product_documents",
        _id_column(),
        sa.Column("product_version_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column(
            "tags",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        _created_at_column(),
        sa.PrimaryKeyConstraint("id", name="pk_product_documents"),
        sa.ForeignKeyConstraint(
            ["product_version_id"],
            ["product_versions.id"],
            name="fk_product_documents_product_version_id",
        ),
        # Also indexes the version foreign key: product_version_id leads.
        sa.UniqueConstraint(
            "product_version_id", "kind", name="uq_product_documents_product_version_id_kind"
        ),
        sa.CheckConstraint(
            f"kind IN ({_in_list(_DOCUMENT_KINDS)})", name="ck_product_documents_kind"
        ),
    )


def downgrade() -> None:
    op.drop_table("product_documents")
    op.drop_index("uq_product_versions_one_current", table_name="product_versions")
    op.drop_table("product_versions")
    op.drop_table("loan_products")
    op.drop_table("partners")
