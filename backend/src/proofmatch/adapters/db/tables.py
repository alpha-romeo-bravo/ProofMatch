"""SQLAlchemy Core definitions of the tables the application reads and writes.

The schema itself is created by migrations; these definitions only describe
it so queries can be built without writing SQL by hand.
"""

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Integer,
    MetaData,
    Numeric,
    Table,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

__all__ = [
    "loan_products",
    "metadata",
    "partners",
    "product_documents",
    "product_versions",
    "run_events",
    "runs",
    "sessions",
]

metadata = MetaData()

sessions = Table(
    "sessions",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("last_seen_at", DateTime(timezone=True), nullable=False),
)

runs = Table(
    "runs",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("session_id", UUID(as_uuid=True), nullable=False),
    Column("parent_run_id", UUID(as_uuid=True)),
    Column("status", Text, nullable=False),
    Column("idempotency_key", Text, nullable=False),
    Column("request_hash", Text, nullable=False),
    Column("redacted_message", Text),
    Column("redaction_summary", JSONB),
    Column("intent", JSONB),
    Column("degraded_reasons", ARRAY(Text), nullable=False),
    Column("error_code", Text),
    Column("catalog_version", Text),
    Column("prompt_version", Text),
    Column("lease_owner", Text),
    Column("lease_expires_at", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("completed_at", DateTime(timezone=True)),
)

run_events = Table(
    "run_events",
    metadata,
    Column("run_id", UUID(as_uuid=True), primary_key=True),
    Column("seq", Integer, primary_key=True),
    Column("type", Text, nullable=False),
    Column("schema_version", Integer, nullable=False),
    Column("payload", JSONB, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

partners = Table(
    "partners",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("key", Text, nullable=False),
    Column("name", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

loan_products = Table(
    "loan_products",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("partner_id", UUID(as_uuid=True), nullable=False),
    Column("key", Text, nullable=False),
    Column("name", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

product_versions = Table(
    "product_versions",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("product_id", UUID(as_uuid=True), nullable=False),
    Column("version", Integer, nullable=False),
    Column("is_current", Boolean, nullable=False),
    Column("effective_from", DateTime(timezone=True), nullable=False),
    Column("min_amount_cents", BigInteger, nullable=False),
    Column("max_amount_cents", BigInteger, nullable=False),
    Column("terms_months", ARRAY(Integer), nullable=False),
    Column("min_credit_band", Text, nullable=False),
    Column("min_annual_income_cents", BigInteger, nullable=False),
    Column("max_dti", Numeric(4, 3), nullable=False),
    Column("allowed_states", ARRAY(Text), nullable=False),
    Column("allowed_purposes", ARRAY(Text), nullable=False),
    Column("allowed_employment", ARRAY(Text), nullable=False),
    Column("rate_min", Numeric(6, 3), nullable=False),
    Column("rate_max", Numeric(6, 3), nullable=False),
    Column("fee_pct_min", Numeric(6, 3), nullable=False),
    Column("fee_pct_max", Numeric(6, 3), nullable=False),
    Column("prepayment_penalty", Boolean, nullable=False),
    Column("late_fee_cents", BigInteger, nullable=False),
    Column("sponsored", Boolean, nullable=False),
)

product_documents = Table(
    "product_documents",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("product_version_id", UUID(as_uuid=True), nullable=False),
    Column("kind", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("body", Text, nullable=False),
    Column("content_hash", Text, nullable=False),
    Column("tags", ARRAY(Text), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)
