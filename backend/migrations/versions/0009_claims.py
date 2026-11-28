"""Claims of an explanation: what was shown for each quote, and what was blocked.

A verified claim keeps its text and, for a term claim, the passage and span that back it. A
blocked claim keeps only the reason: its text is never stored.

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-27 00:00:08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0009"
down_revision: str | Sequence[str] | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Written out here, not imported: a migration must not change when code does.
_KINDS = ("fact", "term", "rationale")
_VERDICTS = ("verified", "blocked")
_BLOCK_REASONS = (
    "bad_reference",
    "not_grounded",
    "number_not_in_quote",
    "banned_phrase",
    "rationale_policy",
    "judge_unsupported",
    "judge_contradicted",
    "judge_unavailable",
)


def _in_list(values: Sequence[str]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def upgrade() -> None:
    op.create_table(
        "claims",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("quote_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column("field_ref", sa.Text(), nullable=True),
        sa.Column("chunk_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("evidence_start", sa.Integer(), nullable=True),
        sa.Column("evidence_end", sa.Integer(), nullable=True),
        sa.Column("verdict", sa.Text(), nullable=False),
        sa.Column("block_reason", sa.Text(), nullable=True),
        sa.Column("verifier_version", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_claims"),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name="fk_claims_run_id", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["quote_id"], ["quotes.id"], name="fk_claims_quote_id", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"], ["document_chunks.id"], name="fk_claims_chunk_id", ondelete="SET NULL"
        ),
        sa.CheckConstraint(f"kind IN ({_in_list(_KINDS)})", name="ck_claims_kind"),
        sa.CheckConstraint(f"verdict IN ({_in_list(_VERDICTS)})", name="ck_claims_verdict"),
        sa.CheckConstraint(
            f"block_reason IS NULL OR block_reason IN ({_in_list(_BLOCK_REASONS)})",
            name="ck_claims_block_reason",
        ),
        sa.CheckConstraint(
            "(verdict = 'verified' AND text IS NOT NULL AND block_reason IS NULL)"
            " OR (verdict = 'blocked' AND text IS NULL AND block_reason IS NOT NULL)",
            name="ck_claims_verdict_fields",
        ),
        sa.CheckConstraint("ordinal >= 0", name="ck_claims_ordinal"),
    )
    op.create_index("ix_claims_run_id_quote_id", "claims", ["run_id", "quote_id"])
    op.create_index("ix_claims_quote_id", "claims", ["quote_id"])
    op.create_index("ix_claims_chunk_id", "claims", ["chunk_id"])


def downgrade() -> None:
    op.drop_index("ix_claims_chunk_id", table_name="claims")
    op.drop_index("ix_claims_quote_id", table_name="claims")
    op.drop_index("ix_claims_run_id_quote_id", table_name="claims")
    op.drop_table("claims")
