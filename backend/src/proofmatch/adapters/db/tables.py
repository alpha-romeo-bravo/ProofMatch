"""SQLAlchemy Core definitions of the tables the application reads and writes.

The schema itself is created by migrations; these definitions only describe
it so queries can be built without writing SQL by hand.
"""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Computed,
    DateTime,
    Integer,
    MetaData,
    Numeric,
    Table,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID

__all__ = [
    "EMBEDDING_DIMENSIONS",
    "claims",
    "document_chunks",
    "exclusions",
    "follow_ups",
    "llm_calls",
    "loan_products",
    "metadata",
    "partner_calls",
    "partners",
    "product_documents",
    "product_versions",
    "quotes",
    "rankings",
    "run_answers",
    "run_events",
    "runs",
    "sessions",
]

#: Length of every stored embedding; the column type and the models must agree on it.
EMBEDDING_DIMENSIONS = 384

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
    Column("partial_intent", JSONB),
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

run_answers = Table(
    "run_answers",
    metadata,
    Column("run_id", UUID(as_uuid=True), primary_key=True),
    Column("idempotency_key", Text, primary_key=True),
    Column("request_hash", Text, nullable=False),
    Column("result_run_id", UUID(as_uuid=True), nullable=False),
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

document_chunks = Table(
    "document_chunks",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("document_id", UUID(as_uuid=True), nullable=False),
    Column("product_version_id", UUID(as_uuid=True), nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("heading", Text, nullable=False, server_default=text("''")),
    Column("content", Text, nullable=False),
    Column("char_start", Integer, nullable=False),
    Column("char_end", Integer, nullable=False),
    Column("content_hash", Text, nullable=False),
    Column("embedding", Vector(EMBEDDING_DIMENSIONS), nullable=False),
    Column("embedding_model", Text, nullable=False),
    Column(
        "tsv",
        TSVECTOR,
        Computed("to_tsvector('english', heading || ' ' || content)", persisted=True),
    ),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
)

partner_calls = Table(
    "partner_calls",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("run_id", UUID(as_uuid=True), nullable=False),
    Column("partner_id", UUID(as_uuid=True), nullable=False),
    Column("outcome", Text, nullable=False),
    Column("latency_ms", Integer, nullable=False),
    Column("attempts", Integer, nullable=False),
    Column("cache_hit", Boolean, nullable=False, server_default=text("false")),
    Column("error_code", Text),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
)

quotes = Table(
    "quotes",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("run_id", UUID(as_uuid=True), nullable=False),
    Column("partner_id", UUID(as_uuid=True), nullable=False),
    Column("product_version_id", UUID(as_uuid=True), nullable=False),
    Column("amount_cents", BigInteger, nullable=False),
    Column("term_months", Integer, nullable=False),
    Column("interest_rate", Numeric(6, 3), nullable=False),
    Column("apr", Numeric(6, 3), nullable=False),
    Column("monthly_payment_cents", BigInteger, nullable=False),
    Column("total_cost_cents", BigInteger, nullable=False),
    Column("fee_cents", BigInteger, nullable=False),
    Column("net_received_cents", BigInteger, nullable=False),
    Column("prepayment_penalty", Boolean, nullable=False),
    Column("late_fee_cents", BigInteger, nullable=False),
    Column("match_status", Text, nullable=False),
    Column("sponsored", Boolean, nullable=False),
    Column("raw", JSONB, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
)

rankings = Table(
    "rankings",
    metadata,
    Column("quote_id", UUID(as_uuid=True), primary_key=True),
    Column("run_id", UUID(as_uuid=True), nullable=False),
    Column("rank", Integer, nullable=False),
    Column("score", Numeric(6, 4), nullable=False),
    Column("components", JSONB, nullable=False),
    Column("ranker_version", Text, nullable=False),
)

exclusions = Table(
    "exclusions",
    metadata,
    Column("run_id", UUID(as_uuid=True), primary_key=True),
    Column("product_version_id", UUID(as_uuid=True), primary_key=True),
    Column("reason_codes", ARRAY(Text), nullable=False),
)

llm_calls = Table(
    "llm_calls",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("run_id", UUID(as_uuid=True)),
    Column("purpose", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("prompt_version", Text, nullable=False),
    Column("input_tokens", Integer, nullable=False, server_default=text("0")),
    Column("output_tokens", Integer, nullable=False, server_default=text("0")),
    Column("cache_read_tokens", Integer, nullable=False, server_default=text("0")),
    Column("cache_write_tokens", Integer, nullable=False, server_default=text("0")),
    Column("latency_ms", Integer, nullable=False),
    Column("stop_reason", Text),
    Column("cost_usd", Numeric(10, 6), nullable=False, server_default=text("0")),
    Column("error_code", Text),
    Column("provider", Text),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
)

claims = Table(
    "claims",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column("run_id", UUID(as_uuid=True), nullable=False),
    Column("quote_id", UUID(as_uuid=True), nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("kind", Text, nullable=False),
    Column("text", Text),
    Column("field_ref", Text),
    Column("chunk_id", UUID(as_uuid=True)),
    Column("evidence_start", Integer),
    Column("evidence_end", Integer),
    Column("verdict", Text, nullable=False),
    Column("block_reason", Text),
    Column("verifier_version", Text, nullable=False),
    Column("follow_up_id", UUID(as_uuid=True)),
    Column("simulation", JSONB(none_as_null=True)),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
)

follow_ups = Table(
    "follow_ups",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuidv7()")),
    Column("run_id", UUID(as_uuid=True), nullable=False),
    Column("idempotency_key", Text, nullable=False),
    Column("request_hash", Text, nullable=False),
    Column("question_redacted", Text, nullable=False),
    Column("redaction_summary", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("status", Text, nullable=False),
    Column("reason", Text),
    Column("answer", JSONB),
    Column("tool_trace", JSONB),
    Column("prompt_version", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
    Column("completed_at", DateTime(timezone=True)),
)
