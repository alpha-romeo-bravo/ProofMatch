"""Partner calls, quotes, rankings and exclusions of a run.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-27 00:00:03
"""

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Written out here, not imported: a migration must not change when code does.
_CALL_OUTCOMES = ("responded", "timeout", "unavailable", "malformed_response", "circuit_open")
_MATCH_STATUSES = ("likely", "possible")
_REASON_CODES = ("amount", "term", "credit_band", "income", "state", "purpose", "employment", "dti")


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


def _uuid(name: str) -> sa.Column[Any]:
    return sa.Column(name, postgresql.UUID(as_uuid=True), nullable=False)


def _foreign_key(table: str, column: str, target: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        [column], [f"{target}.id"], name=f"fk_{table}_{column}", ondelete="CASCADE"
    )


def upgrade() -> None:
    op.create_table(
        "partner_calls",
        _id_column(),
        _uuid("run_id"),
        _uuid("partner_id"),
        sa.Column("outcome", sa.Text(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("cache_hit", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("error_code", sa.Text(), nullable=True),
        _created_at_column(),
        sa.PrimaryKeyConstraint("id", name="pk_partner_calls"),
        _foreign_key("partner_calls", "run_id", "runs"),
        _foreign_key("partner_calls", "partner_id", "partners"),
        sa.CheckConstraint(
            f"outcome IN ({_in_list(_CALL_OUTCOMES)})", name="ck_partner_calls_outcome"
        ),
        sa.CheckConstraint("latency_ms >= 0", name="ck_partner_calls_latency"),
        sa.CheckConstraint("attempts >= 0", name="ck_partner_calls_attempts"),
    )
    op.create_index("ix_partner_calls_run_id", "partner_calls", ["run_id"])
    op.create_index("ix_partner_calls_partner_id", "partner_calls", ["partner_id"])

    op.create_table(
        "quotes",
        _id_column(),
        _uuid("run_id"),
        _uuid("partner_id"),
        _uuid("product_version_id"),
        sa.Column("amount_cents", sa.BigInteger(), nullable=False),
        sa.Column("term_months", sa.Integer(), nullable=False),
        sa.Column("interest_rate", sa.Numeric(6, 3), nullable=False),
        sa.Column("apr", sa.Numeric(6, 3), nullable=False),
        sa.Column("monthly_payment_cents", sa.BigInteger(), nullable=False),
        sa.Column("total_cost_cents", sa.BigInteger(), nullable=False),
        sa.Column("fee_cents", sa.BigInteger(), nullable=False),
        sa.Column("net_received_cents", sa.BigInteger(), nullable=False),
        sa.Column("prepayment_penalty", sa.Boolean(), nullable=False),
        sa.Column("late_fee_cents", sa.BigInteger(), nullable=False),
        sa.Column("match_status", sa.Text(), nullable=False),
        sa.Column("sponsored", sa.Boolean(), nullable=False),
        sa.Column("raw", postgresql.JSONB(), nullable=False),
        _created_at_column(),
        sa.PrimaryKeyConstraint("id", name="pk_quotes"),
        _foreign_key("quotes", "run_id", "runs"),
        _foreign_key("quotes", "partner_id", "partners"),
        _foreign_key("quotes", "product_version_id", "product_versions"),
        sa.CheckConstraint(
            f"match_status IN ({_in_list(_MATCH_STATUSES)})", name="ck_quotes_match_status"
        ),
        sa.CheckConstraint("amount_cents > 0", name="ck_quotes_amount"),
        sa.CheckConstraint("term_months > 0", name="ck_quotes_term"),
        sa.CheckConstraint("interest_rate >= 0 AND apr >= 0", name="ck_quotes_rates"),
        sa.CheckConstraint(
            "monthly_payment_cents >= 0 AND total_cost_cents >= 0 AND fee_cents >= 0 "
            "AND net_received_cents >= 0 AND late_fee_cents >= 0",
            name="ck_quotes_money",
        ),
    )
    op.create_index("ix_quotes_run_id", "quotes", ["run_id"])
    op.create_index("ix_quotes_partner_id", "quotes", ["partner_id"])
    op.create_index("ix_quotes_product_version_id", "quotes", ["product_version_id"])

    op.create_table(
        "rankings",
        _uuid("quote_id"),
        _uuid("run_id"),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("score", sa.Numeric(6, 4), nullable=False),
        sa.Column("components", postgresql.JSONB(), nullable=False),
        sa.Column("ranker_version", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("quote_id", name="pk_rankings"),
        _foreign_key("rankings", "quote_id", "quotes"),
        _foreign_key("rankings", "run_id", "runs"),
        sa.UniqueConstraint("run_id", "rank", name="uq_rankings_run_id_rank"),
        sa.CheckConstraint("rank >= 1", name="ck_rankings_rank"),
        sa.CheckConstraint("score >= 0 AND score <= 1", name="ck_rankings_score"),
    )

    op.create_table(
        "exclusions",
        _uuid("run_id"),
        _uuid("product_version_id"),
        sa.Column("reason_codes", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.PrimaryKeyConstraint("run_id", "product_version_id", name="pk_exclusions"),
        _foreign_key("exclusions", "run_id", "runs"),
        _foreign_key("exclusions", "product_version_id", "product_versions"),
        sa.CheckConstraint(
            f"cardinality(reason_codes) >= 1 AND reason_codes <@ ARRAY[{_in_list(_REASON_CODES)}]",
            name="ck_exclusions_reason_codes",
        ),
    )
    op.create_index("ix_exclusions_product_version_id", "exclusions", ["product_version_id"])


def downgrade() -> None:
    op.drop_table("exclusions")
    op.drop_table("rankings")
    op.drop_table("quotes")
    op.drop_table("partner_calls")
