"""Answers taken for a run: one row per idempotency key, pointing at the run it led to.

The row holds no answer values, only the keyed hash used to tell a replay from a different
request.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-27 00:00:07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0008"
down_revision: str | Sequence[str] | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "run_answers",
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("request_hash", sa.Text(), nullable=False),
        sa.Column("result_run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("run_id", "idempotency_key", name="pk_run_answers"),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name="fk_run_answers_run_id", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["result_run_id"],
            ["runs.id"],
            name="fk_run_answers_result_run_id",
            ondelete="CASCADE",
        ),
    )
    op.create_index("ix_run_answers_result_run_id", "run_answers", ["result_run_id"])


def downgrade() -> None:
    op.drop_index("ix_run_answers_result_run_id", table_name="run_answers")
    op.drop_table("run_answers")
