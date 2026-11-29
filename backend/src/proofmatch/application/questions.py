"""Questions about a finished run: input rules, redaction, replay and what is kept.

The raw question is used for two things only: the keyed hash that tells a replay from another
request, and the redaction. What is stored, logged and sent to the model is the redacted text.
No transaction is open while the model works: the question is recorded as pending and committed,
the answer is found, and a second transaction writes how it ended.
"""

import hashlib
import hmac
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final, Protocol
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel, ConfigDict

from proofmatch.application.events import VerifiedClaimOut, verified_claim_out
from proofmatch.application.followup import (
    PROMPT_ID,
    FollowUpOffer,
    FollowUpOutcome,
)
from proofmatch.application.judging import JUDGE_PROMPT_ID
from proofmatch.application.ports import (
    ClaimRecord,
    Clock,
    FollowUpRepository,
    OfferBasis,
    Replayed,
    StoredFollowUp,
)
from proofmatch.application.runs import validate_idempotency_key
from proofmatch.domain.claims import OfferFacts
from proofmatch.domain.followup import FollowUpStatus, UnverifiedReason
from proofmatch.domain.redaction import RedactionType, redact
from proofmatch.domain.verifier import VERIFIER_VERSION

__all__ = [
    "MAX_QUESTIONS_PER_RUN",
    "MAX_QUESTION_CODE_POINTS",
    "PENDING_STALE_AFTER_S",
    "PROMPT_VERSION",
    "FollowUpAnswerer",
    "FollowUpOfferClaims",
    "InvalidQuestion",
    "QuestionAnswerResult",
    "QuestionService",
    "compute_question_hash",
    "validate_question",
]

MAX_QUESTION_CODE_POINTS: Final = 500
#: Questions one run may be asked in all.
MAX_QUESTIONS_PER_RUN: Final = 20
#: A question still pending after this long was lost (its process went away) and is given up.
PENDING_STALE_AFTER_S: Final = 60.0
#: Names the prompt texts a question was answered with.
PROMPT_VERSION: Final = f"{PROMPT_ID}+{JUDGE_PROMPT_ID}"

_QUESTION_HASH_DOMAIN: Final = b"proofmatch:question-hash:v1\x00"

_log = structlog.get_logger(__name__)


class InvalidQuestion(Exception):
    """The question is empty, whitespace only, too long or not valid text."""


class FollowUpAnswerer(Protocol):
    async def answer(
        self, run_id: UUID, question_redacted: str, offers: Sequence[FollowUpOffer]
    ) -> FollowUpOutcome:
        """Answer an already redacted question about ``offers``."""
        ...


class FollowUpOfferClaims(BaseModel):
    """The claims shown about one offer."""

    model_config = ConfigDict(extra="forbid")

    quote_id: UUID
    claims: list[VerifiedClaimOut]


class _StoredAnswer(BaseModel):
    """What is kept of an answer: the claims a person was shown, grouped by offer in the order
    the offers were given (only offers with a shown claim), and how many were withheld."""

    model_config = ConfigDict(extra="forbid")

    offers: list[FollowUpOfferClaims]
    removed: int


@dataclass(frozen=True, slots=True)
class QuestionAnswerResult:
    """A finished question as a client is told of it."""

    question_id: UUID
    question: str
    status: FollowUpStatus
    offers: list[FollowUpOfferClaims]
    removed: int
    redaction: list[RedactionType]


def validate_question(question: str) -> str:
    """The question without surrounding whitespace, if it is acceptable.

    Length is counted in Unicode code points, so an emoji counts once.
    """
    trimmed = question.strip()
    if not trimmed or len(trimmed) > MAX_QUESTION_CODE_POINTS:
        raise InvalidQuestion
    try:
        trimmed.encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate cannot be represented in UTF-8.
        raise InvalidQuestion from None
    return trimmed


def compute_question_hash(secret: str, question: str) -> str:
    """Keyed hash of the raw question, so a replay can be told from another question.

    It has a domain of its own, so it can never equal the hash of a run request. The raw text is
    hashed and then discarded.
    """
    canonical = json.dumps(
        {"question": question}, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hmac.new(secret.encode(), _QUESTION_HASH_DOMAIN + canonical, hashlib.sha256).hexdigest()


def _offer(ref: int, basis: OfferBasis) -> FollowUpOffer:
    return FollowUpOffer(
        ref=f"o{ref}",
        quote_id=basis.quote_id,
        product_version_id=basis.product_version_id,
        partner_name=basis.partner_name,
        product_name=basis.product_name,
        facts=OfferFacts(
            quote_id=basis.quote_id,
            figures=basis.figures,
            prepayment_penalty=basis.prepayment_penalty,
            late_fee_cents=basis.late_fee_cents,
        ),
        offered_terms=basis.offered_terms,
    )


def _records(outcome: FollowUpOutcome) -> list[ClaimRecord]:
    """The rows to store: the shown claims in order, then the blocked ones without any text."""
    records: list[ClaimRecord] = []
    for claim in outcome.claims:
        simulation = outcome.simulations.get(claim.claim_id)
        records.append(
            ClaimRecord(
                claim_id=claim.claim_id,
                quote_id=claim.quote_id,
                ordinal=len(records),
                kind=claim.kind,
                verdict="verified",
                text=claim.text,
                field_ref=claim.field_ref,
                chunk_id=claim.chunk_id,
                evidence_start=claim.evidence_start,
                evidence_end=claim.evidence_end,
                block_reason=None,
                verifier_version=VERIFIER_VERSION,
                simulation=None if simulation is None else asdict(simulation),
            )
        )
    for blocked in outcome.blocked:
        records.append(
            ClaimRecord(
                claim_id=uuid4(),
                quote_id=blocked.quote_id,
                ordinal=len(records),
                kind=blocked.kind,
                verdict="blocked",
                text=None,
                field_ref=None,
                chunk_id=None,
                evidence_start=None,
                evidence_end=None,
                block_reason=blocked.reason.value,
                verifier_version=VERIFIER_VERSION,
            )
        )
    return records


def _result(stored: StoredFollowUp) -> QuestionAnswerResult:
    answer = _StoredAnswer.model_validate(stored.answer)
    return QuestionAnswerResult(
        question_id=stored.follow_up_id,
        question=stored.question,
        status=stored.status,
        offers=answer.offers,
        removed=answer.removed,
        redaction=sorted(RedactionType(name) for name, count in stored.redaction.items() if count),
    )


def _plain(outcome: FollowUpOutcome, order: Sequence[UUID]) -> dict[str, Any]:
    """The answer as stored: shown claims by offer, in the order of ``order`` (the offers as they
    were given), and in the order shown within an offer."""
    grouped: dict[UUID, list[VerifiedClaimOut]] = {quote_id: [] for quote_id in order}
    for claim in outcome.claims:
        grouped.setdefault(claim.quote_id, []).append(verified_claim_out(claim))
    return _StoredAnswer(
        offers=[
            FollowUpOfferClaims(quote_id=quote_id, claims=claims)
            for quote_id, claims in grouped.items()
            if claims
        ],
        removed=len(outcome.blocked),
    ).model_dump(mode="json", exclude_none=True)


class QuestionService:
    def __init__(
        self,
        repository: FollowUpRepository,
        agent: FollowUpAnswerer,
        secret: str,
        clock: Clock,
    ) -> None:
        self._repository = repository
        self._agent = agent
        self._secret = secret
        self._clock = clock

    async def ask(
        self, session_id: UUID, run_id: UUID, idempotency_key: str | None, question: str
    ) -> QuestionAnswerResult:
        """Answer a question about a run of this session.

        Raises ``IdempotencyKeyMissing`` and ``IdempotencyKeyInvalid``, ``InvalidQuestion``,
        ``RunNotFound``, ``RunNotAnswerable``, ``QuestionBusy``, ``QuestionLimitReached`` and
        ``IdempotencyConflict`` (the key was used for another question). A fault of the model
        or of a search is never an error: the question is then answered as unverified.
        """
        key = validate_idempotency_key(idempotency_key)
        raw = validate_question(question)
        redaction = redact(raw)
        began = await self._repository.begin(
            session_id=session_id,
            run_id=run_id,
            idempotency_key=key,
            request_hash=compute_question_hash(self._secret, raw),
            question_redacted=redaction.text,
            redaction_summary={kind.value: count for kind, count in redaction.counts.items()},
            prompt_version=PROMPT_VERSION,
            now=self._clock.now(),
            stale_after_s=PENDING_STALE_AFTER_S,
            limit=MAX_QUESTIONS_PER_RUN,
        )
        if isinstance(began, Replayed):
            return _result(began.stored)

        offers = [_offer(rank, basis) for rank, basis in enumerate(began.offers, start=1)]
        try:
            outcome = await self._agent.answer(run_id, redaction.text, offers)
        except Exception as error:
            _log.warning("followup.failed", error=type(error).__name__)
            outcome = FollowUpOutcome(
                status=FollowUpStatus.UNVERIFIED,
                reason=UnverifiedReason.MODEL_UNAVAILABLE,
                claims=[],
                blocked=[],
                simulations={},
                trace=[],
            )
        try:
            stored = await self._repository.complete(
                follow_up_id=began.follow_up_id,
                status=outcome.status,
                reason=outcome.reason,
                answer=_plain(outcome, [offer.quote_id for offer in offers]),
                trace=[
                    {"tool": step.tool.value, "offer": step.offer, "ok": step.ok, "hits": step.hits}
                    for step in outcome.trace
                ],
                claims=_records(outcome),
                completed_at=self._clock.now(),
            )
        except Exception as error:
            # The row stays pending until it goes stale; this line is how that case is found.
            _log.error(
                "followup.complete_failed",
                follow_up_id=str(began.follow_up_id),
                error=type(error).__name__,
            )
            raise
        return _result(stored)

    async def list(self, session_id: UUID, run_id: UUID) -> Sequence[QuestionAnswerResult]:
        """The finished questions of a run of this session, oldest first.

        Raises ``RunNotFound``.
        """
        return [_result(stored) for stored in await self._repository.list(session_id, run_id)]
