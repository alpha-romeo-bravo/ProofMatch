"""PostgreSQL storage of questions about a finished run (SQLAlchemy Core).

Two short transactions bracket the model's work: ``begin`` records the question as pending and
commits, ``complete`` writes how it ended and its claims. Nothing is locked in between.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import Row, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from proofmatch.adapters.db.evidence_repository import figures_of
from proofmatch.adapters.db.run_repository import claim_rows
from proofmatch.adapters.db.tables import claims as claim_table
from proofmatch.adapters.db.tables import (
    follow_ups,
    loan_products,
    partners,
    product_versions,
    quotes,
    rankings,
    runs,
)
from proofmatch.application.explaining import MAX_OFFERS
from proofmatch.application.ports import (
    ClaimRecord,
    IdempotencyConflict,
    OfferBasis,
    QuestionBusy,
    QuestionLimitReached,
    Replayed,
    RunNotAnswerable,
    RunNotFound,
    Started,
    StoredFollowUp,
)
from proofmatch.domain.followup import FollowUpStatus, UnverifiedReason
from proofmatch.domain.run_state import RunStatus

__all__ = ["SqlFollowUpRepository"]

#: Finished runs that can be asked about.
_ANSWERABLE = (RunStatus.COMPLETED.value, RunStatus.COMPLETED_DEGRADED.value)
_PENDING = "pending"
_GIVEN_UP_ANSWER: Mapping[str, Any] = {"offers": [], "removed": 0}

_STORED_COLUMNS = (
    follow_ups.c.id,
    follow_ups.c.question_redacted,
    follow_ups.c.status,
    follow_ups.c.reason,
    follow_ups.c.answer,
    follow_ups.c.redaction_summary,
)


def _stored(row: Row[*tuple[Any, ...]]) -> StoredFollowUp:
    return StoredFollowUp(
        follow_up_id=row.id,
        question=row.question_redacted,
        status=FollowUpStatus(row.status),
        reason=None if row.reason is None else UnverifiedReason(row.reason),
        answer=row.answer,
        redaction=row.redaction_summary,
    )


async def _offers(connection: AsyncConnection, run_id: UUID) -> tuple[OfferBasis, ...]:
    """The run's best ranked offers, best first."""
    result = await connection.execute(
        select(
            quotes.c.id,
            quotes.c.product_version_id,
            quotes.c.amount_cents,
            quotes.c.term_months,
            quotes.c.interest_rate,
            quotes.c.apr,
            quotes.c.fee_cents,
            quotes.c.net_received_cents,
            quotes.c.monthly_payment_cents,
            quotes.c.total_cost_cents,
            quotes.c.prepayment_penalty,
            quotes.c.late_fee_cents,
            partners.c.name.label("partner_name"),
            loan_products.c.name.label("product_name"),
            product_versions.c.terms_months.label("offered_terms"),
        )
        .select_from(rankings)
        .join(quotes, quotes.c.id == rankings.c.quote_id)
        .join(partners, partners.c.id == quotes.c.partner_id)
        .join(product_versions, product_versions.c.id == quotes.c.product_version_id)
        .join(loan_products, loan_products.c.id == product_versions.c.product_id)
        .where(rankings.c.run_id == run_id)
        .order_by(rankings.c.rank)
        .limit(MAX_OFFERS)
    )
    return tuple(
        OfferBasis(
            quote_id=row.id,
            product_version_id=row.product_version_id,
            partner_name=row.partner_name,
            product_name=row.product_name,
            figures=figures_of(row),
            prepayment_penalty=row.prepayment_penalty,
            late_fee_cents=row.late_fee_cents,
            offered_terms=tuple(row.offered_terms),
        )
        for row in result
    )


class SqlFollowUpRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def begin(
        self,
        *,
        session_id: UUID,
        run_id: UUID,
        idempotency_key: str,
        request_hash: str,
        question_redacted: str,
        redaction_summary: Mapping[str, int],
        prompt_version: str,
        now: datetime,
        stale_after_s: float,
        limit: int,
    ) -> Replayed | Started:
        refusal: Exception | None = None
        replay: StoredFollowUp | None = None
        started: Started | None = None
        async with self._engine.begin() as connection:
            # The run row serialises the questions of one run; it is released at the commit,
            # long before the model is asked.
            locked = (
                await connection.execute(
                    select(runs.c.status, runs.c.session_id)
                    .where(runs.c.id == run_id)
                    .with_for_update()
                )
            ).first()
            if locked is None or locked.session_id != session_id:
                raise RunNotFound
            offers = await _offers(connection, run_id) if locked.status in _ANSWERABLE else ()
            if not offers:
                raise RunNotAnswerable
            # A question nobody is working on any more is given up, so it cannot block forever.
            await connection.execute(
                update(follow_ups)
                .where(
                    follow_ups.c.run_id == run_id,
                    follow_ups.c.status == _PENDING,
                    follow_ups.c.created_at < now - timedelta(seconds=stale_after_s),
                )
                .values(
                    status=FollowUpStatus.UNVERIFIED.value,
                    reason=UnverifiedReason.DEADLINE.value,
                    answer=dict(_GIVEN_UP_ANSWER),
                    tool_trace=[],
                    completed_at=now,
                )
            )
            earlier = (
                await connection.execute(
                    select(follow_ups.c.request_hash, *_STORED_COLUMNS).where(
                        follow_ups.c.run_id == run_id,
                        follow_ups.c.idempotency_key == idempotency_key,
                    )
                )
            ).first()
            if earlier is not None:
                if earlier.request_hash != request_hash:
                    refusal = IdempotencyConflict()
                elif earlier.status == _PENDING:
                    refusal = QuestionBusy()
                else:
                    replay = _stored(earlier)
            else:
                asked, pending = (
                    await connection.execute(
                        select(
                            func.count(),
                            func.count().filter(follow_ups.c.status == _PENDING),
                        ).where(follow_ups.c.run_id == run_id)
                    )
                ).one()
                if pending:
                    refusal = QuestionBusy()
                elif asked >= limit:
                    refusal = QuestionLimitReached()
                else:
                    follow_up_id: UUID = (
                        await connection.execute(
                            insert(follow_ups)
                            .values(
                                run_id=run_id,
                                idempotency_key=idempotency_key,
                                request_hash=request_hash,
                                question_redacted=question_redacted,
                                redaction_summary=dict(redaction_summary),
                                status=_PENDING,
                                prompt_version=prompt_version,
                                created_at=now,
                            )
                            .returning(follow_ups.c.id)
                        )
                    ).scalar_one()
                    started = Started(follow_up_id=follow_up_id, offers=offers)
        # Raised only after the transaction ended, so that giving up a stale question stays.
        if refusal is not None:
            raise refusal
        if replay is not None:
            return Replayed(replay)
        assert started is not None  # noqa: S101
        return started

    async def complete(
        self,
        *,
        follow_up_id: UUID,
        status: FollowUpStatus,
        reason: UnverifiedReason | None,
        answer: Mapping[str, Any],
        trace: Sequence[Mapping[str, Any]],
        claims: Sequence[ClaimRecord],
        completed_at: datetime,
    ) -> StoredFollowUp:
        async with self._engine.begin() as connection:
            # Only a question still pending is written: one given up meanwhile keeps its end.
            finished = (
                await connection.execute(
                    update(follow_ups)
                    .where(follow_ups.c.id == follow_up_id, follow_ups.c.status == _PENDING)
                    .values(
                        status=status.value,
                        reason=None if reason is None else reason.value,
                        answer=dict(answer),
                        tool_trace=[dict(step) for step in trace],
                        completed_at=completed_at,
                    )
                    .returning(follow_ups.c.run_id)
                )
            ).first()
            if finished is not None and claims:
                await connection.execute(
                    insert(claim_table), claim_rows(finished.run_id, claims, follow_up_id)
                )
            row = (
                await connection.execute(
                    select(*_STORED_COLUMNS).where(follow_ups.c.id == follow_up_id)
                )
            ).one()
        return _stored(row)

    async def list(self, session_id: UUID, run_id: UUID) -> Sequence[StoredFollowUp]:
        async with self._engine.connect() as connection:
            owned = (
                await connection.execute(
                    select(runs.c.id).where(runs.c.id == run_id, runs.c.session_id == session_id)
                )
            ).first()
            if owned is None:
                raise RunNotFound
            result = await connection.execute(
                select(*_STORED_COLUMNS)
                .where(follow_ups.c.run_id == run_id, follow_ups.c.status != _PENDING)
                .order_by(follow_ups.c.created_at, follow_ups.c.id)
            )
            return [_stored(row) for row in result]
