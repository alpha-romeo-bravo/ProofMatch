"""Partial intent: what was read from a message while the run waits for answers.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-27 00:00:06
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0007"
down_revision: str | Sequence[str] | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("runs", sa.Column("partial_intent", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("runs", "partial_intent")
