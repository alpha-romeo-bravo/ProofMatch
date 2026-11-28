"""Which provider answered each model call, so the daily cap counts only metered ones.

Rows written before this revision keep a NULL provider: their origin is unknown.

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-29 00:00:09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("llm_calls", sa.Column("provider", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("llm_calls", "provider")
