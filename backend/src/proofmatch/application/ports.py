"""Ports: what the application needs from the outside world.

Adapters implement these. Nothing here knows about SQL, HTTP or any SDK.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal, Protocol
from uuid import UUID

from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.claims import SimulationEvidenceText as SimulationSource
from proofmatch.domain.eligibility import MatchStatus
from proofmatch.domain.followup import FollowUpStatus, UnverifiedReason
from proofmatch.domain.intent import Intent
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.loan_math import LoanFigures
from proofmatch.domain.redaction import Redaction
from proofmatch.domain.run_state import RunStatus

__all__ = [
    "AnswerBasis",
    "CancelReason",
    "CatalogRepository",
    "ChunkHit",
    "ChunkSearch",
    "ClaimRecord",
    "Clock",
    "CreateResult",
    "DailyCapReached",
    "Decision",
    "Embedder",
    "EmbedderUnavailable",
    "EventBus",
    "EvidenceReader",
    "EvidenceSource",
    "ExclusionRecord",
    "FactSource",
    "FollowUpRepository",
    "IdempotencyConflict",
    "IntentResolution",
    "IntentSource",
    "IntentSourceName",
    "LLMError",
    "LLMProvider",
    "LLMPurpose",
    "LLMRefused",
    "LLMTruncated",
    "LLMUnavailable",
    "LlmCallLog",
    "LlmCallRecord",
    "MatchPipeline",
    "NewEvent",
    "OfferBasis",
    "PartnerCallRecord",
    "PartnerFailed",
    "PartnerFailureReason",
    "PartnerGateway",
    "PartnerInfo",
    "PartnerQuoted",
    "PartnerResult",
    "PartnerTerms",
    "PassageSource",
    "QuestionBusy",
    "QuestionLimitReached",
    "QuoteRecord",
    "RankingRecord",
    "RankingSource",
    "RateLimiter",
    "RateLimiterUnavailable",
    "Replayed",
    "RunContext",
    "RunExecutor",
    "RunNotAnswerable",
    "RunNotFound",
    "RunRecords",
    "RunRepository",
    "RunSnapshot",
    "SimulationSource",
    "StaleStatus",
    "Started",
    "StoredEvent",
    "StoredFollowUp",
    "StructuredRequest",
    "StructuredResult",
    "UntrustedBlock",
]


class IdempotencyConflict(Exception):
    """The same idempotency key was reused with a different request."""


class RunNotFound(Exception):
    """No such run, or it belongs to another session."""


class RunNotAnswerable(Exception):
    """The run has not finished with at least one ranked offer, so it cannot be asked about."""


class QuestionBusy(Exception):
    """A question of this run is still being answered."""


class QuestionLimitReached(Exception):
    """The run has already been asked as many questions as it may be."""


class StaleStatus(Exception):
    """The run is no longer in the status the caller expected."""

    def __init__(self, expected: RunStatus, actual: RunStatus) -> None:
        super().__init__(f"expected {expected.value}, found {actual.value}")
        self.expected = expected
        self.actual = actual


@dataclass(frozen=True, slots=True)
class NewEvent:
    """An event to append. ``data`` is validated against the event contract."""

    type: str
    data: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class StoredEvent:
    seq: int
    run_id: UUID
    type: str
    schema_version: int
    data: Mapping[str, Any]
    at: datetime


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    run_id: UUID
    session_id: UUID
    status: RunStatus
    degraded_reasons: tuple[str, ...]
    error_code: str | None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None
    parent_run_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class AnswerBasis:
    """What a run looked like when it was read to decide what an answer does to it.

    ``last_seq`` is the run's version: every change to a run appends events, so a write that
    names the ``last_seq`` it read can only succeed if nothing touched the run since.
    """

    status: RunStatus
    last_seq: int
    partial_intent: IntentDraft | None
    intent: Intent | None


@dataclass(frozen=True, slots=True)
class CreateResult:
    created: bool
    run: RunSnapshot


@dataclass(frozen=True, slots=True)
class ExclusionRecord:
    """A product version the intent was filtered out of, with every failing rule."""

    product_version_id: UUID
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PartnerCallRecord:
    """How one partner call ended: ``responded`` or a failure reason."""

    partner_id: UUID
    outcome: str
    latency_ms: int
    attempts: int
    error_code: str | None


@dataclass(frozen=True, slots=True)
class QuoteRecord:
    """A priced quote. ``raw`` holds the validated terms, never unvalidated partner text."""

    quote_id: UUID
    partner_id: UUID
    product_version_id: UUID
    figures: LoanFigures
    prepayment_penalty: bool
    late_fee_cents: int
    match_status: MatchStatus
    sponsored: bool
    raw: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RankingRecord:
    quote_id: UUID
    rank: int
    score: Decimal
    components: Mapping[str, Decimal]
    ranker_version: str


@dataclass(frozen=True, slots=True)
class ClaimRecord:
    """One claim of an explanation, shown or blocked. A blocked claim has no text.

    ``claim_id`` is the id the client sees for a verified claim. ``ordinal`` orders the
    claims of one quote.
    """

    claim_id: UUID
    quote_id: UUID
    ordinal: int
    kind: Literal["fact", "term", "rationale"]
    verdict: Literal["verified", "blocked"]
    text: str | None
    field_ref: str | None
    chunk_id: UUID | None
    evidence_start: int | None
    evidence_end: int | None
    block_reason: str | None
    verifier_version: str
    #: The figures of a simulation claim: whole numbers and a flag, never text.
    simulation: Mapping[str, int | bool] | None = None


@dataclass(frozen=True, slots=True)
class RunRecords:
    """Rows written in the same transaction as the events that announce them."""

    catalog_version: str | None = None
    intent: Intent | None = None
    partial_intent: IntentDraft | None = None
    exclusions: Sequence[ExclusionRecord] = ()
    partner_calls: Sequence[PartnerCallRecord] = ()
    quotes: Sequence[QuoteRecord] = ()
    rankings: Sequence[RankingRecord] = ()
    claims: Sequence[ClaimRecord] = ()
    prompt_version: str | None = None


class RunRepository(Protocol):
    async def ensure_session(self, session_id: UUID) -> None:
        """Create the session row if needed and refresh its ``last_seen_at``."""
        ...

    async def create_run(
        self,
        session_id: UUID,
        idempotency_key: str,
        request_hash: str,
        intent: Intent | None = None,
        redaction: Redaction | None = None,
    ) -> CreateResult:
        """Create a run in ``RECEIVED`` with its first event, or return the existing one.

        A structured ``intent`` is stored with the run; a run created from a message has none.
        The ``redaction`` of a message is stored with the run: its text and its counts. When
        any value was masked, a ``redaction.applied`` event follows the first event. The
        raw message is never passed to the repository.

        The same key with the same hash returns the existing run with
        ``created=False``. The same key with a different hash raises
        ``IdempotencyConflict``.
        """
        ...

    async def get_run(self, session_id: UUID, run_id: UUID) -> RunSnapshot | None:
        """The run, or ``None`` when it does not exist or belongs to another session."""
        ...

    async def apply(
        self,
        run_id: UUID,
        expected: RunStatus,
        target: RunStatus,
        events: Sequence[NewEvent],
        *,
        degraded_reasons: Sequence[str] = (),
        error_code: str | None = None,
        records: RunRecords | None = None,
    ) -> list[StoredEvent]:
        """Move a run to ``target``, append ``events`` and write ``records``, atomically.

        Raises ``RunNotFound``, ``StaleStatus`` when the status is not
        ``expected``, or ``IllegalTransition`` when the move is not allowed.
        """
        ...

    async def events_after(self, run_id: UUID, after_seq: int) -> list[StoredEvent]:
        """Events with ``seq`` greater than ``after_seq``, in order."""
        ...

    async def append_events(
        self,
        run_id: UUID,
        expected: RunStatus,
        events: Sequence[NewEvent],
        *,
        records: RunRecords | None = None,
    ) -> list[StoredEvent]:
        """Append ``events`` and write ``records`` without changing the status, atomically.

        Raises ``RunNotFound`` or ``StaleStatus`` when the status is not ``expected``.
        """
        ...

    async def stored_intent(self, run_id: UUID) -> Intent | None:
        """The structured intent stored with the run, or ``None`` for a message run."""
        ...

    async def redacted_message(self, run_id: UUID) -> str | None:
        """The redacted message the run was created from, or ``None`` for a structured run."""
        ...

    async def waiting_state(self, run_id: UUID) -> tuple[IntentDraft | None, tuple[str, ...]]:
        """What the run stored while it waited for answers: the partial intent (``None`` when it
        never waited) and the degraded reasons recorded so far. Raises ``RunNotFound``."""
        ...

    async def answer_basis(self, session_id: UUID, run_id: UUID) -> AnswerBasis | None:
        """The run as one consistent read, or ``None`` when it does not exist or belongs to
        another session."""
        ...

    async def answer_replay(
        self, run_id: UUID, idempotency_key: str, request_hash: str
    ) -> UUID | None:
        """The run an earlier answer with this key led to, or ``None`` when the key is new for
        ``run_id``. The same key with a different hash raises ``IdempotencyConflict``."""
        ...

    async def resume_with_answers(
        self,
        run_id: UUID,
        idempotency_key: str,
        request_hash: str,
        expected_seq: int,
        merged: IntentDraft,
    ) -> tuple[UUID, bool]:
        """Move a run waiting in ``NEEDS_INPUT`` back to ``PARSING`` with ``merged`` as its
        partial intent, atomically. Returns ``(run_id, created)``.

        On the locked row, a stored answer with this key is returned with ``created=False``
        (a different hash raises ``IdempotencyConflict``); otherwise ``StaleStatus`` is raised
        when the status is not ``NEEDS_INPUT`` or the last event is not ``expected_seq``.
        """
        ...

    async def create_child_run(
        self,
        parent_id: UUID,
        session_id: UUID,
        idempotency_key: str,
        request_hash: str,
        intent_hash: str,
        expected_seq: int,
        intent: Intent,
    ) -> tuple[UUID, bool]:
        """Start a run in ``RECEIVED`` from ``intent`` as the child of a finished run,
        atomically. Returns ``(child_id, created)``.

        ``request_hash`` identifies the answers; ``intent_hash`` is what the child's own
        request hash is. Replay and staleness are decided as in ``resume_with_answers``, with
        ``COMPLETED`` and ``COMPLETED_DEGRADED`` as the statuses that may be edited. A key the
        session already used for another run raises ``IdempotencyConflict``.
        """
        ...

    async def acquire_lease(self, run_id: UUID, owner: str, ttl_s: float) -> RunStatus | None:
        """Claim the run for ``owner`` for ``ttl_s`` seconds.

        Returns the run's status, or ``None`` when the run has finished or another
        owner holds an unexpired lease. Raises ``RunNotFound``.
        """
        ...

    async def renew_lease(self, run_id: UUID, owner: str, ttl_s: float) -> bool:
        """Extend ``owner``'s lease. ``False`` when it no longer holds one."""
        ...

    async def release_lease(self, run_id: UUID, owner: str) -> None:
        """Give up ``owner``'s lease. Does nothing if another owner holds it."""
        ...

    async def expired_runs(
        self, now: datetime, *, unleased_grace_s: float, limit: int
    ) -> list[UUID]:
        """Up to ``limit`` runs whose work was probably abandoned, oldest activity first.

        A run qualifies when it is not finished, is not waiting for the user, and either
        its lease ran out before ``now`` or it holds no lease and has been idle for more than
        ``unleased_grace_s`` seconds.
        """
        ...

    async def fail_interrupted(
        self, run_id: UUID, now: datetime, *, unleased_grace_s: float
    ) -> bool:
        """Fail the run as ``interrupted`` if it still qualifies, atomically.

        The condition of ``expired_runs`` is checked again on the locked row, so a run that
        was re-leased, finished or moved on meanwhile is left alone. Writes the ``FAILED``
        status, the ``run.failed`` event and clears the lease. ``True`` when it wrote,
        ``False`` when the run no longer qualifies. Raises ``RunNotFound``.
        """
        ...


@dataclass(frozen=True, slots=True)
class PartnerInfo:
    partner_id: UUID
    key: str
    name: str


class CatalogRepository(Protocol):
    """Read access to the loan product catalog."""

    async def current_products(self) -> list[ProductRules]:
        """The current version of every product, ordered by partner then product key."""
        ...

    async def partners(self) -> list[PartnerInfo]:
        """Every partner, ordered by key."""
        ...

    async def catalog_version(self) -> str:
        """A short fingerprint of the current catalog content, 12 hex characters."""
        ...


PartnerFailureReason = Literal["timeout", "unavailable", "malformed_response", "circuit_open"]


@dataclass(frozen=True, slots=True)
class PartnerTerms:
    """Validated terms a partner quoted for one requested product version.

    A declined product has ``None`` for the rate, the fee and the term. Money amounts are never
    part of a partner answer; they are computed from these terms.
    """

    product_key: str
    version: int
    decision: Literal["quoted", "declined"]
    interest_rate: Decimal | None
    fee_pct: Decimal | None
    term_months: int | None


@dataclass(frozen=True, slots=True)
class PartnerQuoted:
    """The partner answered and every term passed validation."""

    terms: list[PartnerTerms]
    latency_ms: int
    attempts: int


@dataclass(frozen=True, slots=True)
class PartnerFailed:
    """No usable answer. ``attempts`` is 0 when no request was sent."""

    reason: PartnerFailureReason
    latency_ms: int
    attempts: int


PartnerResult = PartnerQuoted | PartnerFailed


class PartnerGateway(Protocol):
    """Asks a partner for terms on specific product versions.

    Partner answers are untrusted: an answer that breaks the contract in any way is rejected
    whole (``malformed_response``) and nothing from it is returned.
    """

    async def request_quotes(
        self,
        partner_key: str,
        products: Sequence[ProductRules],
        intent: Intent,
        *,
        request_id: str,
        deadline: float,
    ) -> PartnerResult:
        """Quote ``products`` (all of one partner) for ``intent``.

        ``deadline`` is the time in seconds the whole call may take, counted from now,
        including time spent waiting for a free slot and any retry. Never raises for partner
        faults; raises ``ValueError`` for a malformed call (no products, products of another
        partner, the same product twice).
        """
        ...


class Clock(Protocol):
    def now(self) -> datetime: ...

    async def sleep(self, seconds: float) -> None: ...


class EventBus(Protocol):
    """In-process wake-up for readers waiting on new events of a run.

    The database is the source of truth: a wake-up only says "look again".
    A reader takes ``cursor`` before it reads, then passes it as ``after`` to
    ``wait``, so a publish that lands between the read and the wait is not lost.
    """

    def publish(self, run_id: UUID) -> None: ...

    def cursor(self, run_id: UUID) -> int: ...

    async def wait(self, run_id: UUID, timeout_s: float, *, after: int | None = None) -> bool:
        """``True`` when woken (or already published since ``after``), ``False`` on timeout."""
        ...


class CancelReason(StrEnum):
    """Why a running task is being cancelled; carried as the cancellation message."""

    USER = "user"
    SHUTDOWN = "shutdown"


class RunExecutor(Protocol):
    def submit(self, run_id: UUID) -> None:
        """Start executing a run in the background."""
        ...

    async def cancel(self, run_id: UUID) -> bool:
        """Cancel the run's task if it runs here. ``False`` when there is none."""
        ...

    async def shutdown(self, grace_s: float) -> None:
        """Stop accepting runs, wait up to ``grace_s`` for tasks, then interrupt the rest."""
        ...


class RunContext(Protocol):
    """What a pipeline may do to the run it is executing."""

    @property
    def run_id(self) -> UUID: ...

    @property
    def status(self) -> RunStatus: ...

    async def advance(
        self,
        target: RunStatus,
        events: Sequence[NewEvent],
        *,
        degraded_reasons: Sequence[str] = (),
        error_code: str | None = None,
        records: RunRecords | None = None,
    ) -> None:
        """Move to ``target``, append ``events`` and write ``records`` in one transaction,
        then wake readers."""
        ...

    async def append(
        self, events: Sequence[NewEvent], *, records: RunRecords | None = None
    ) -> None:
        """Append ``events`` and write ``records`` without changing the status, then wake
        readers."""
        ...


IntentSourceName = Literal["posted", "extracted", "guided", "answered"]


@dataclass(frozen=True, slots=True)
class IntentResolution:
    """What is known of a run's intent and where it came from.

    ``posted`` is the structured intent sent with the run, ``extracted`` is read from the
    message, ``guided`` means nothing could be read and every question must be asked, and
    ``answered`` is what a waiting run held plus the answers it was given. ``dropped`` counts
    fields the reader proposed that failed their checks. ``degraded_reasons`` are the reasons
    already known for the run; they stay on it through to the end.
    """

    source: IntentSourceName
    draft: IntentDraft
    dropped: int = 0
    degraded_reasons: tuple[str, ...] = ()


class IntentSource(Protocol):
    async def resolve(self, run_id: UUID) -> IntentResolution:
        """The intent for the run: the posted one, else what the message says."""
        ...


class MatchPipeline(Protocol):
    async def run(self, ctx: RunContext) -> None: ...


LLMPurpose = Literal["extract", "explain", "judge", "followup"]


@dataclass(frozen=True, slots=True)
class UntrustedBlock:
    """Text the model must treat as data: a user message, a document or a partner payload."""

    label: str
    text: str


@dataclass(frozen=True, slots=True)
class StructuredRequest:
    """One request for a structured answer.

    ``instructions`` and ``system`` are ours; every ``untrusted`` block is data, never
    instructions. ``schema`` describes the answer. ``prompt_id`` names the prompt text the
    request was built from (for example ``extract.v1``). ``run_id`` ties the call to a run for
    accounting only: it does not influence the answer and is not part of a cassette key.
    """

    purpose: LLMPurpose
    prompt_id: str
    model: str
    system: str
    instructions: str
    untrusted: Sequence[UntrustedBlock]
    schema: Mapping[str, Any]
    max_output_tokens: int
    timeout_s: float
    run_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class StructuredResult:
    """A complete answer. ``data`` is unverified: callers validate it before use."""

    data: Mapping[str, Any]
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    stop_reason: Literal["complete"]


class LLMError(Exception):
    """A model call did not produce a usable answer. ``code`` is what the call log records."""

    code = "error"


class LLMUnavailable(LLMError):
    """The model could not be reached or did not answer in time."""

    code = "unavailable"

    def __init__(self, message: str = "", *, retryable: bool) -> None:
        super().__init__(message or "the model is unavailable")
        self.retryable = retryable


class LLMRefused(LLMError):
    """The model declined to answer."""

    code = "refused"


class LLMTruncated(LLMError):
    """The answer was cut off before it was complete."""

    code = "truncated"


class DailyCapReached(LLMError):
    """Today's call or token allowance is used up; no call was made."""

    code = "daily_cap_reached"


class LLMProvider(Protocol):
    async def generate(self, request: StructuredRequest) -> StructuredResult:
        """Answer ``request``. Raises only ``LLMError`` subclasses for model-side failures."""
        ...


@dataclass(frozen=True, slots=True)
class LlmCallRecord:
    """The accounting row of one model call. It holds counts and codes, never any text."""

    purpose: LLMPurpose
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    stop_reason: str | None
    error_code: str | None
    provider: str
    run_id: UUID | None
    created_at: datetime


class LlmCallLog(Protocol):
    async def totals_since(self, start: datetime, provider: str) -> tuple[int, int]:
        """Calls and tokens (input plus output) of ``provider`` recorded at or after ``start``.

        Rows whose provider was never recorded count for every provider, because their origin
        is unknown. Attempts refused for a reached cap were never sent and are not counted.
        """
        ...

    async def record(self, call: LlmCallRecord) -> None:
        """Append one row."""
        ...


class EmbedderUnavailable(Exception):
    """The embedding model could not be loaded or did not produce vectors.

    The message never carries any of the text that was being embedded.
    """


class Embedder(Protocol):
    """Turns text into vectors of a fixed length whose dot product measures similarity."""

    @property
    def model_id(self) -> str:
        """Names the model; vectors from different models must not be compared."""
        ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One unit-length vector per text, in order. Raises ``EmbedderUnavailable``."""
        ...


@dataclass(frozen=True, slots=True)
class ChunkHit:
    """One passage of a product document found by a search.

    ``score`` ranks hits of the same search; it is not money and means nothing across searches.
    """

    chunk_id: UUID
    product_version_id: UUID
    document_title: str
    heading: str
    content: str
    score: Decimal


class ChunkSearch(Protocol):
    """Finds passages of the documents of one product version, best first.

    Passages of any other product version are never returned. Ties are ordered the same way
    every time.
    """

    async def vector(
        self, product_version_id: UUID, embedding: Sequence[float], k: int, *, embedding_model: str
    ) -> list[ChunkHit]:
        """The ``k`` passages nearest to ``embedding`` by exact cosine distance, among passages
        embedded with ``embedding_model`` only."""
        ...

    async def keyword(self, product_version_id: UUID, query: str, k: int) -> list[ChunkHit]:
        """The ``k`` passages that match ``query`` as web-search syntax, best match first."""
        ...


@dataclass(frozen=True, slots=True)
class FactSource:
    """What stands behind a fact claim: the field it states, named and worded by the server."""

    field_ref: str
    label: str
    value_text: str


@dataclass(frozen=True, slots=True)
class PassageSource:
    """What stands behind a term claim: a product document passage and the span that supports it.

    ``evidence_start`` and ``evidence_end`` are offsets into ``content``.
    """

    document_title: str
    product_version: int
    heading: str
    content: str
    evidence_start: int
    evidence_end: int


@dataclass(frozen=True, slots=True)
class RankingSource:
    """What stands behind a rationale claim: the ranker's components, in the ranker's order."""

    components: tuple[tuple[str, Decimal], ...]


type EvidenceSource = FactSource | PassageSource | RankingSource | SimulationSource


class EvidenceReader(Protocol):
    """Finds the evidence behind one verified claim of a run the caller owns.

    Every way a claim can be out of reach (another caller's run, an unknown run or claim, a claim
    of another run, a claim that was blocked, or evidence that is no longer there) is the same
    answer: ``None``.
    """

    async def evidence(
        self, session_id: UUID, run_id: UUID, claim_id: UUID
    ) -> FactSource | PassageSource | RankingSource | SimulationSource | None: ...


@dataclass(frozen=True, slots=True)
class OfferBasis:
    """One ranked offer of a finished run, as a question about it needs it.

    There is no sponsorship flag, no payout and no score here.
    """

    quote_id: UUID
    product_version_id: UUID
    partner_name: str
    product_name: str
    figures: LoanFigures
    prepayment_penalty: bool
    late_fee_cents: int
    offered_terms: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StoredFollowUp:
    """A finished question as stored: its redacted text, how it ended and what was shown.

    ``answer`` holds the shown claims and the number removed, as the client sees them.
    """

    follow_up_id: UUID
    question: str
    status: FollowUpStatus
    reason: UnverifiedReason | None
    answer: Mapping[str, Any]
    redaction: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class Replayed:
    """The question was asked before with the same key and the same words."""

    stored: StoredFollowUp


@dataclass(frozen=True, slots=True)
class Started:
    """The question was recorded as pending; ``offers`` are the run's top ranked offers."""

    follow_up_id: UUID
    offers: tuple[OfferBasis, ...]


class FollowUpRepository(Protocol):
    """Where questions about a finished run are kept.

    No call holds a transaction open between ``begin`` and ``complete``: the model is asked in
    between.
    """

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
        """Record a question as pending, or find the answer to the same request.

        In one transaction: the run must be the session's (``RunNotFound``), finished with at
        least one ranked offer (``RunNotAnswerable``); a pending question older than
        ``stale_after_s`` is given up as unverified for ``deadline``; the same key with the same
        hash is ``Replayed`` (``QuestionBusy`` while it is still pending), with another hash
        ``IdempotencyConflict``; another pending question is ``QuestionBusy`` and ``limit``
        questions already asked is ``QuestionLimitReached``.
        """
        ...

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
        """Write how a pending question ended and its claims, in one transaction.

        A question already given up (it went stale meanwhile) keeps what it was given and
        gets no claims; what is stored is returned either way.
        """
        ...

    async def list(self, session_id: UUID, run_id: UUID) -> Sequence[StoredFollowUp]:
        """The finished questions of the session's run, oldest first. ``RunNotFound`` otherwise."""
        ...


class RateLimiterUnavailable(Exception):
    """The store behind a rate limiter did not answer in time or at all."""


@dataclass(frozen=True, slots=True)
class Decision:
    """Whether one more request may go ahead, and when to try again when it may not."""

    allowed: bool
    #: Whole seconds until the count starts again; ``0`` when ``allowed``.
    retry_after_s: int


class RateLimiter(Protocol):
    async def hit(self, scope: str, subject: str) -> Decision:
        """Count one request of ``subject`` in ``scope`` and say whether it may go ahead.

        A ``scope`` names a kind of request and carries its own limit and window. A
        ``subject`` is who is counted, never stored or logged as given.
        """
        ...
