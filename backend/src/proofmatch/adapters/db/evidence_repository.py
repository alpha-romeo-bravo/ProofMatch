"""PostgreSQL reading of the evidence behind a shown claim.

One query answers for every kind of claim. It joins the run to the caller's session and keeps
only verified claims, so a claim the caller cannot see and a claim that does not exist are the
same empty result.
"""

from decimal import Decimal
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncEngine

from proofmatch.adapters.db.tables import (
    claims,
    document_chunks,
    product_documents,
    product_versions,
    quotes,
    rankings,
    runs,
)
from proofmatch.application.ports import FactSource, PassageSource, RankingSource, SimulationSource
from proofmatch.domain.claims import (
    RANKING_COMPONENT_NAMES,
    OfferFacts,
    field_evidence,
    simulation_evidence,
)
from proofmatch.domain.followup import Simulation
from proofmatch.domain.loan_math import LoanFigures

__all__ = ["SqlEvidenceReader", "figures_of"]

_log = structlog.get_logger(__name__)


class SqlEvidenceReader:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def evidence(
        self, session_id: UUID, run_id: UUID, claim_id: UUID
    ) -> FactSource | PassageSource | RankingSource | SimulationSource | None:
        statement = (
            select(
                claims.c.kind,
                claims.c.field_ref,
                claims.c.evidence_start,
                claims.c.evidence_end,
                claims.c.simulation,
                quotes.c.id.label("quote_id"),
                quotes.c.interest_rate,
                quotes.c.apr,
                quotes.c.term_months,
                quotes.c.amount_cents,
                quotes.c.fee_cents,
                quotes.c.net_received_cents,
                quotes.c.monthly_payment_cents,
                quotes.c.total_cost_cents,
                quotes.c.prepayment_penalty,
                quotes.c.late_fee_cents,
                document_chunks.c.heading,
                document_chunks.c.content,
                product_documents.c.title,
                product_versions.c.version,
                rankings.c.components,
            )
            .select_from(claims)
            .join(runs, runs.c.id == claims.c.run_id)
            .outerjoin(quotes, quotes.c.id == claims.c.quote_id)
            .outerjoin(rankings, rankings.c.quote_id == claims.c.quote_id)
            .outerjoin(document_chunks, document_chunks.c.id == claims.c.chunk_id)
            .outerjoin(product_documents, product_documents.c.id == document_chunks.c.document_id)
            .outerjoin(
                product_versions,
                product_versions.c.id == document_chunks.c.product_version_id,
            )
            .where(
                and_(
                    claims.c.id == claim_id,
                    claims.c.run_id == run_id,
                    claims.c.verdict == "verified",
                    runs.c.session_id == session_id,
                )
            )
        )
        async with self._engine.connect() as connection:
            row = (await connection.execute(statement)).first()
        if row is None:
            return None
        source = _source(row)
        if source is None:
            _log.warning("evidence.inconsistent", kind=row.kind)
        return source


def _source(row: Any) -> FactSource | PassageSource | RankingSource | SimulationSource | None:
    match row.kind:
        case "fact" if row.field_ref == "simulation":
            return _simulation(row)
        case "fact":
            return _fact(row)
        case "term":
            return _passage(row)
        case "rationale":
            return _ranking(row)
    return None


def figures_of(row: Any) -> LoanFigures:
    """The priced figures of a row holding the columns of a quote."""
    # The total paid is not stored; it is the cost of the loan plus what was received.
    return LoanFigures(
        amount_cents=row.amount_cents,
        term_months=row.term_months,
        interest_rate=row.interest_rate,
        fee_cents=row.fee_cents,
        net_received_cents=row.net_received_cents,
        monthly_payment_cents=row.monthly_payment_cents,
        total_paid_cents=row.total_cost_cents + row.net_received_cents,
        total_cost_cents=row.total_cost_cents,
        apr=row.apr,
    )


def _simulation(row: Any) -> SimulationSource | None:
    stored = row.simulation
    if stored is None:
        return None
    try:
        simulation = Simulation(
            term_months=int(stored["term_months"]),
            extra_monthly_cents=int(stored["extra_monthly_cents"]),
            monthly_payment_cents=int(stored["monthly_payment_cents"]),
            months_to_payoff=int(stored["months_to_payoff"]),
            total_interest_cents=int(stored["total_interest_cents"]),
            term_changed=bool(stored["term_changed"]),
        )
    except (KeyError, TypeError, ValueError):
        return None
    return simulation_evidence(simulation)


def _fact(row: Any) -> FactSource | None:
    if row.quote_id is None or row.field_ref is None:
        return None
    facts = OfferFacts(
        quote_id=row.quote_id,
        figures=figures_of(row),
        prepayment_penalty=row.prepayment_penalty,
        late_fee_cents=row.late_fee_cents,
    )
    rendered = field_evidence(row.field_ref, facts)
    if rendered is None:
        return None
    label, value_text = rendered
    return FactSource(field_ref=row.field_ref, label=label, value_text=value_text)


def _passage(row: Any) -> PassageSource | None:
    if row.content is None or row.title is None or row.version is None:
        return None
    start, end = row.evidence_start, row.evidence_end
    if start is None or end is None or not 0 <= start < end <= len(row.content):
        return None
    return PassageSource(
        document_title=row.title,
        product_version=row.version,
        heading=row.heading,
        content=row.content,
        evidence_start=start,
        evidence_end=end,
    )


def _ranking(row: Any) -> RankingSource | None:
    stored: dict[str, str] | None = row.components
    if stored is None or not set(stored) <= set(RANKING_COMPONENT_NAMES):
        return None
    return RankingSource(
        components=tuple(
            (name, Decimal(stored[name])) for name in RANKING_COMPONENT_NAMES if name in stored
        )
    )
