"""Follow-up questions about a finished run, and the claims that answer them.

A question holds its redacted text and how it ended; a claim that answers it points back to it.
A pending question is the one a person is waiting on: a run has at most one. The model-call log
also learns the purpose of such a call, so that it counts toward the daily allowance.

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-29 00:00:10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0011"
down_revision: str | Sequence[str] | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Written out here, not imported: a migration must not change when code does.
_STATUSES = ("pending", "answered", "not_found", "unverified")
_REASONS = (
    "turn_limit",
    "deadline",
    "token_cap",
    "invalid_action",
    "all_blocked",
    "model_unavailable",
    "judge_unavailable",
    "daily_cap_reached",
)
_PURPOSES_BEFORE = ("extract", "explain", "judge")
_PURPOSES = (*_PURPOSES_BEFORE, "followup")


def _in_list(values: Sequence[str]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def upgrade() -> None:
    op.create_table(
        "follow_ups",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("uuidv7()"),
            nullable=False,
        ),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("request_hash", sa.Text(), nullable=False),
        sa.Column("question_redacted", sa.Text(), nullable=False),
        sa.Column(
            "redaction_summary",
            postgresql.JSONB(),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("answer", postgresql.JSONB(), nullable=True),
        sa.Column("tool_trace", postgresql.JSONB(), nullable=True),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_follow_ups"),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name="fk_follow_ups_run_id", ondelete="CASCADE"
        ),
        sa.UniqueConstraint("run_id", "idempotency_key", name="uq_follow_ups_run_id_idem_key"),
        sa.CheckConstraint(f"status IN ({_in_list(_STATUSES)})", name="ck_follow_ups_status"),
        sa.CheckConstraint(
            f"reason IS NULL OR reason IN ({_in_list(_REASONS)})", name="ck_follow_ups_reason"
        ),
        sa.CheckConstraint(
            "reason IS NULL OR status = 'unverified'", name="ck_follow_ups_reason_status"
        ),
        sa.CheckConstraint(
            "status <> 'answered' OR answer IS NOT NULL", name="ck_follow_ups_answered"
        ),
        sa.CheckConstraint(
            "(status = 'pending') = (completed_at IS NULL)", name="ck_follow_ups_completed"
        ),
    )
    op.create_index(
        "uq_follow_ups_one_pending",
        "follow_ups",
        ["run_id"],
        unique=True,
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.create_index("ix_follow_ups_run_id_created_at", "follow_ups", ["run_id", "created_at"])

    op.add_column("claims", sa.Column("follow_up_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.add_column("claims", sa.Column("simulation", postgresql.JSONB(), nullable=True))
    op.create_foreign_key(
        "fk_claims_follow_up_id",
        "claims",
        "follow_ups",
        ["follow_up_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_check_constraint(
        "ck_claims_simulation", "claims", "simulation IS NULL OR field_ref = 'simulation'"
    )
    op.create_index("ix_claims_follow_up_id", "claims", ["follow_up_id"])

    op.drop_constraint("ck_llm_calls_purpose", "llm_calls", type_="check")
    op.create_check_constraint(
        "ck_llm_calls_purpose", "llm_calls", f"purpose IN ({_in_list(_PURPOSES)})"
    )


def downgrade() -> None:
    op.drop_constraint("ck_llm_calls_purpose", "llm_calls", type_="check")
    # Rows of a purpose the older constraint does not know cannot stay.
    op.execute("DELETE FROM llm_calls WHERE purpose = 'followup'")
    op.create_check_constraint(
        "ck_llm_calls_purpose", "llm_calls", f"purpose IN ({_in_list(_PURPOSES_BEFORE)})"
    )

    # A follow-up claim would otherwise turn into a claim of the run's own explanation.
    op.execute("DELETE FROM claims WHERE follow_up_id IS NOT NULL")
    op.drop_index("ix_claims_follow_up_id", table_name="claims")
    op.drop_constraint("ck_claims_simulation", "claims", type_="check")
    op.drop_constraint("fk_claims_follow_up_id", "claims", type_="foreignkey")
    op.drop_column("claims", "simulation")
    op.drop_column("claims", "follow_up_id")

    op.drop_index("ix_follow_ups_run_id_created_at", table_name="follow_ups")
    op.drop_index("uq_follow_ups_one_pending", table_name="follow_ups")
    op.drop_table("follow_ups")
