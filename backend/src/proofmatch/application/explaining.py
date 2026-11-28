"""Explaining ranked offers: a draft by the model, then every claim checked before it is shown.

Two steps, so the run can say it is verifying between them. ``draft`` finds the passages of each
offer's own documents and asks the model once for term claims (a statement, the passage that
states it and the exact words) and a short rationale for every offer. ``verify`` then runs the
code checks of the verifier on every draft and asks a second model, once per offer, whether the
passages of that product really support each remaining term claim. Nothing the model wrote is
shown unless every check said yes.

The model never sees identifiers: offers are ``o1``, ``o2`` and so on in rank order and passages
are ``c1``, ``c2`` and so on. It is never given a name, a price, a sponsorship flag or the
person's message. Every failure closes: when the draft fails an offer keeps its server-written
facts and a template rationale; when a judge call fails the offer's term claims and model
rationale are withheld the same way. Both steps share one deadline.
"""

import asyncio
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from time import monotonic as _monotonic
from typing import Any, Final, Literal, Protocol
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from proofmatch.application.events import (
    ClaimBlockedData,
    ExplanationVerifiedData,
    verified_claim_out,
)
from proofmatch.application.extraction import PROMPT_ID as EXTRACT_PROMPT_ID
from proofmatch.application.ports import (
    ClaimRecord,
    DailyCapReached,
    LLMError,
    LLMProvider,
    LLMUnavailable,
    NewEvent,
    StructuredRequest,
    StructuredResult,
    UntrustedBlock,
)
from proofmatch.application.retrieval import RetrievalResult
from proofmatch.domain.claims import (
    OfferFacts,
    VerifiedClaim,
    fact_claims,
    ranking_factors,
    template_rationale,
)
from proofmatch.domain.verifier import (
    VERIFIER_VERSION,
    BlockedClaim,
    BlockReason,
    ChunkRef,
    DraftRationale,
    DraftTermClaim,
    PendingClaim,
    VerificationContext,
    release_rationale,
    release_term,
    verify_deterministic,
    withhold,
)
from proofmatch.prompts import load_prompt, split_sections

__all__ = [
    "EXPLANATION_SCHEMA",
    "JUDGE_SCHEMA",
    "MAX_OFFERS",
    "PROMPT_VERSION",
    "Drafted",
    "ExplainOffer",
    "Explainer",
    "ExplanationOutcome",
    "ExplanationOutput",
    "JudgeOutput",
    "OfferDraft",
    "PassageSource",
    "TermClaimDraft",
    "claim_records",
    "explanation_events",
]

DRAFT_PROMPT_ID: Final = "explain.v1"
JUDGE_PROMPT_ID: Final = "judge.v1"
#: Names the prompt texts a run's explanation was made with.
PROMPT_VERSION: Final = f"{EXTRACT_PROMPT_ID}+{DRAFT_PROMPT_ID}+{JUDGE_PROMPT_ID}"

#: Offers one request explains at most.
MAX_OFFERS: Final = 3
_MAX_TERM_CLAIMS: Final = 3
_DRAFT_MAX_OUTPUT_TOKENS: Final = 4096
_JUDGE_MAX_OUTPUT_TOKENS: Final = 1024
#: Time beyond a call's own limit before a stuck provider is given up on.
_STUCK_GRACE_S: Final = 1.0

EMBEDDER_UNAVAILABLE: Final = "embedder_unavailable"
MODEL_UNAVAILABLE: Final = "model_unavailable"
DAILY_CAP_REACHED: Final = "daily_cap_reached"
JUDGE_UNAVAILABLE: Final = "judge_unavailable"

type DraftFailure = Literal["model_unavailable", "daily_cap_reached"]

_log = structlog.get_logger(__name__)

# The model sees each block's label ("offer o1 passage c3") and may repeat it with the words
# around the short name. Only that optional prefix is accepted; the rest must be the exact short
# name, so anything else stays unknown.
_OFFER_REF: Final = re.compile(r"(?:offer[ _-]*)?(o\d+)", re.IGNORECASE)
_PASSAGE_REF: Final = re.compile(
    r"(?:(?:offer[ _-]*o\d+[ _-]*)?passage[ _-]*)?(c\d+)", re.IGNORECASE
)
_CLAIM_REF: Final = re.compile(r"(?:claim[ _-]*)?(t\d+)(?:[ _-]*cites[ _-]*c\d+)?", re.IGNORECASE)


def _short_name(pattern: re.Pattern[str], ref: str) -> str:
    """The short name inside ``ref``, or ``ref`` itself when it is not written in a known way."""
    found = pattern.fullmatch(ref)
    return found.group(1).lower() if found else ref


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class TermClaimDraft(_Strict):
    """One statement about a product term, as the model proposed it. Unverified."""

    statement: str = Field(min_length=1, max_length=280)
    passage: str
    supporting_quote: str = Field(min_length=1, max_length=600)


class OfferDraft(_Strict):
    """What the model proposed for one offer. Unverified."""

    offer: str
    term_claims: list[TermClaimDraft] = Field(max_length=_MAX_TERM_CLAIMS)
    rationale: str = Field(min_length=1, max_length=400)


class ExplanationOutput(_Strict):
    """The model's whole drafting answer. Unverified."""

    offers: list[OfferDraft] = Field(max_length=MAX_OFFERS)


class JudgeVerdict(_Strict):
    claim: str
    verdict: Literal["supported", "unsupported", "contradicted"]
    conflicting_passage: str | None


class JudgeOutput(_Strict):
    """The judge's whole answer: one verdict for each claim it was shown. Unverified."""

    verdicts: list[JudgeVerdict]


#: The drafting answer's JSON schema, written out in the plain subset the live model accepts;
#: a test keeps it in step with ``ExplanationOutput``.
EXPLANATION_SCHEMA: Final[Mapping[str, Any]] = {
    "type": "object",
    "properties": {
        "offers": {
            "type": "array",
            "description": "One entry for each offer.",
            "items": {
                "type": "object",
                "properties": {
                    "offer": {"type": "string", "description": "The offer's short name."},
                    "term_claims": {
                        "type": "array",
                        "description": "Up to three statements about the product's terms.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "statement": {"type": "string"},
                                "passage": {
                                    "type": "string",
                                    "description": "The short name of the passage.",
                                },
                                "supporting_quote": {
                                    "type": "string",
                                    "description": "Exact words copied from that passage.",
                                },
                            },
                            "required": ["statement", "passage", "supporting_quote"],
                            "additionalProperties": False,
                        },
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["offer", "term_claims", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["offers"],
    "additionalProperties": False,
}

#: The judge's answer schema, in the same plain subset; a test keeps it in step with
#: ``JudgeOutput``.
JUDGE_SCHEMA: Final[Mapping[str, Any]] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "description": "One verdict for each claim.",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string", "description": "The claim's short name."},
                    "verdict": {
                        "type": "string",
                        "description": "supported, unsupported or contradicted.",
                    },
                    "conflicting_passage": {
                        "type": ["string", "null"],
                        "description": "The passage that contradicts the claim, else null.",
                    },
                },
                "required": ["claim", "verdict", "conflicting_passage"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


class PassageSource(Protocol):
    async def for_offer(self, product_version_id: UUID) -> RetrievalResult:
        """The passages that matter for explaining one offer of this product version."""
        ...


@dataclass(frozen=True, slots=True)
class ExplainOffer:
    """What explaining an offer needs: its figures and ranking components, and nothing else.

    There is no partner name, no sponsorship flag, no intent and no user message here.
    """

    quote_id: UUID
    product_version_id: UUID
    facts: OfferFacts
    components: Mapping[str, Decimal]


@dataclass(frozen=True, slots=True)
class _Passage:
    ref: str
    chunk_id: UUID
    product_version_id: UUID
    content: str


@dataclass(frozen=True, slots=True)
class Drafted:
    """The result of ``draft``: the passages found and the model's draft, or why there is none."""

    offers: tuple[ExplainOffer, ...]
    passages: tuple[tuple[_Passage, ...], ...]
    output: ExplanationOutput | None
    failure: DraftFailure | None
    retrieval_degraded: tuple[str, ...]
    deadline_at: float

    @property
    def failed(self) -> bool:
        """``True`` when there is no usable draft: every offer gets facts and a template."""
        return self.failure is not None


@dataclass(frozen=True, slots=True)
class ExplanationOutcome:
    """Everything shown, in rank order, and every draft that was not shown (with no text)."""

    claims: dict[UUID, list[VerifiedClaim]]
    blocked: list[BlockedClaim]
    degraded: list[str]


@dataclass(slots=True)
class _Plan:
    offer: ExplainOffer
    passages: tuple[_Passage, ...]
    terms: list[PendingClaim | BlockedClaim]
    rationale: PendingClaim | BlockedClaim | None


class Explainer:
    """Drafts and verifies the explanation of up to three offers."""

    def __init__(
        self,
        llm: LLMProvider,
        passages: PassageSource,
        *,
        model: str,
        judge_model: str,
        deadline_s: float = 20.0,
        draft_timeout_s: float = 15.0,
        judge_timeout_s: float = 10.0,
    ) -> None:
        draft_sections = split_sections(load_prompt(DRAFT_PROMPT_ID).text)
        judge_sections = split_sections(load_prompt(JUDGE_PROMPT_ID).text)
        self._draft_system = draft_sections["system"]
        self._draft_instructions = draft_sections["instructions"]
        self._judge_system = judge_sections["system"]
        self._judge_instructions = judge_sections["instructions"]
        self._llm = llm
        self._passages = passages
        self._model = model
        self._judge_model = judge_model
        self._deadline_s = deadline_s
        self._draft_timeout_s = draft_timeout_s
        self._judge_timeout_s = judge_timeout_s

    # -- drafting ---------------------------------------------------------------------------

    async def draft(self, run_id: UUID, offers: Sequence[ExplainOffer]) -> Drafted:
        """Find each offer's passages, then ask the model once for every offer's draft.

        The deadline of both steps starts here. A draft that cannot be had leaves ``failure``
        set; the offers still get their facts from ``verify``.
        """
        if len(offers) > MAX_OFFERS:
            raise ValueError(f"at most {MAX_OFFERS} offers can be explained at once")
        deadline_at = _monotonic() + self._deadline_s
        retrievals = await asyncio.gather(*(self._retrieve(offer) for offer in offers))
        passages = self._number(retrievals)
        degraded = tuple(
            dict.fromkeys(r.degraded for r in retrievals if r is not None and r.degraded)
        )

        def drafted(output: ExplanationOutput | None, failure: DraftFailure | None) -> Drafted:
            return Drafted(tuple(offers), passages, output, failure, degraded, deadline_at)

        if not offers:
            return drafted(ExplanationOutput(offers=[]), None)
        try:
            result = await self._generate(
                deadline_at,
                self._draft_timeout_s,
                lambda timeout_s: self._draft_request(run_id, offers, passages, timeout_s),
            )
        except DailyCapReached:
            return drafted(None, DAILY_CAP_REACHED)
        except (LLMError, TimeoutError):
            return drafted(None, MODEL_UNAVAILABLE)
        output = self._parse_draft(result, len(offers))
        return drafted(output, None if output is not None else MODEL_UNAVAILABLE)

    async def _retrieve(self, offer: ExplainOffer) -> RetrievalResult | None:
        try:
            return await self._passages.for_offer(offer.product_version_id)
        except Exception as error:
            # The offer is explained without passages; only the class of the fault is logged.
            _log.warning("explanation.retrieval_failed", error_type=type(error).__name__)
            return None

    @staticmethod
    def _number(retrievals: Sequence[RetrievalResult | None]) -> tuple[tuple[_Passage, ...], ...]:
        """Passages named ``c1``, ``c2`` and so on across the whole request."""
        numbered: list[tuple[_Passage, ...]] = []
        count = 0
        for result in retrievals:
            found: list[_Passage] = []
            for chunk in () if result is None else result.hits:
                count += 1
                found.append(
                    _Passage(f"c{count}", chunk.chunk_id, chunk.product_version_id, chunk.content)
                )
            numbered.append(tuple(found))
        return tuple(numbered)

    def _draft_request(
        self,
        run_id: UUID,
        offers: Sequence[ExplainOffer],
        passages: Sequence[Sequence[_Passage]],
        timeout_s: float,
    ) -> StructuredRequest:
        blocks: list[UntrustedBlock] = []
        for position, (offer, found) in enumerate(zip(offers, passages, strict=True), start=1):
            factors = ranking_factors(offer.components)
            listed = "; ".join(factors) if factors else "its overall cost and terms"
            name = f"o{position}"
            blocks.append(
                UntrustedBlock(
                    f"offer {name}", f"Ranking factors: {listed}.\nPassages: {len(found)}."
                )
            )
            blocks.extend(UntrustedBlock(f"offer {name} passage {p.ref}", p.content) for p in found)
        return StructuredRequest(
            purpose="explain",
            prompt_id=DRAFT_PROMPT_ID,
            model=self._model,
            system=self._draft_system,
            instructions=self._draft_instructions,
            untrusted=tuple(blocks),
            schema=EXPLANATION_SCHEMA,
            max_output_tokens=_DRAFT_MAX_OUTPUT_TOKENS,
            timeout_s=timeout_s,
            run_id=run_id,
        )

    @staticmethod
    def _parse_draft(result: StructuredResult, offer_count: int) -> ExplanationOutput | None:
        """The checked draft, or ``None`` when its shape or its offer names are wrong."""
        try:
            output = ExplanationOutput.model_validate(dict(result.data))
        except ValidationError:
            # Only the fact is logged: the model's text is never repeated.
            _log.warning("explanation.schema_violation", stage="draft")
            return None
        offers = [
            offer.model_copy(update={"offer": _short_name(_OFFER_REF, offer.offer)})
            for offer in output.offers
        ]
        names = [offer.offer for offer in offers]
        known = {f"o{position}" for position in range(1, offer_count + 1)}
        if len(set(names)) != len(names) or not set(names) <= known:
            _log.warning("explanation.schema_violation", stage="draft")
            return None
        return output.model_copy(update={"offers": offers})

    async def _generate(
        self,
        deadline_at: float,
        own_timeout_s: float,
        build: Callable[[float], StructuredRequest],
    ) -> StructuredResult:
        """One model call, given the shorter of its own limit and the time left."""
        timeout_s = min(own_timeout_s, deadline_at - _monotonic())
        if timeout_s <= 0:
            raise LLMUnavailable("no time is left for the call", retryable=False)
        # The provider has its own limit; this one only stops a stuck provider from holding
        # the run.
        async with asyncio.timeout(timeout_s + _STUCK_GRACE_S):
            return await self._llm.generate(build(timeout_s))

    # -- verifying --------------------------------------------------------------------------

    async def verify(self, run_id: UUID, drafted: Drafted) -> ExplanationOutcome:
        """Check every drafted claim and decide what is shown. Never raises for a model fault."""
        degraded = list(drafted.retrieval_degraded)
        if drafted.failure is not None:
            degraded.append(drafted.failure)
            outcome = ExplanationOutcome(
                {o.quote_id: self._fallback(o) for o in drafted.offers}, [], degraded
            )
            self._log_done(drafted, outcome, judge_calls=0, verified=0)
            return outcome

        plans = self._plan(drafted)
        waiting = [
            index
            for index, plan in enumerate(plans)
            if any(isinstance(t, PendingClaim) for t in plan.terms)
        ]
        answers = await asyncio.gather(
            *(self._judge(run_id, plans[index], drafted.deadline_at) for index in waiting)
        )
        verdicts = dict(zip(waiting, answers, strict=True))
        if any(answer is None for answer in answers):
            degraded.append(JUDGE_UNAVAILABLE)

        claims: dict[UUID, list[VerifiedClaim]] = {}
        blocked: list[BlockedClaim] = []
        model_claims = 0
        for index, plan in enumerate(plans):
            offer = plan.offer
            shown, refused, rationale = self._resolve(plan, verdicts.get(index), index in verdicts)
            model_claims += len(shown) + (rationale is not None)
            claims[offer.quote_id] = [
                *fact_claims(offer.facts),
                *shown,
                rationale
                if rationale is not None
                else template_rationale(offer.quote_id, offer.components),
            ]
            blocked.extend(refused)
        outcome = ExplanationOutcome(claims, blocked, degraded)
        self._log_done(drafted, outcome, judge_calls=len(waiting), verified=model_claims)
        return outcome

    @staticmethod
    def _fallback(offer: ExplainOffer) -> list[VerifiedClaim]:
        return [*fact_claims(offer.facts), template_rationale(offer.quote_id, offer.components)]

    @staticmethod
    def _plan(drafted: Drafted) -> list[_Plan]:
        """Run the code checks on every draft; what passes waits for the judge."""
        assert drafted.output is not None  # noqa: S101
        context = VerificationContext(
            quotes={o.quote_id: o.product_version_id for o in drafted.offers},
            chunks={
                p.chunk_id: ChunkRef(p.product_version_id, p.content)
                for found in drafted.passages
                for p in found
            },
        )
        by_ref = {p.ref: p.chunk_id for found in drafted.passages for p in found}
        drafts = {d.offer: d for d in drafted.output.offers}
        plans: list[_Plan] = []
        for position, (offer, found) in enumerate(
            zip(drafted.offers, drafted.passages, strict=True), start=1
        ):
            plan = _Plan(offer, found, [], None)
            plans.append(plan)
            draft = drafts.get(f"o{position}")
            if draft is None:
                continue
            for claim in draft.term_claims:
                chunk_id = by_ref.get(_short_name(_PASSAGE_REF, claim.passage))
                if chunk_id is None:
                    plan.terms.append(
                        BlockedClaim(offer.quote_id, "term", BlockReason.BAD_REFERENCE)
                    )
                    continue
                plan.terms.append(
                    verify_deterministic(
                        DraftTermClaim(
                            offer.quote_id, claim.statement, chunk_id, claim.supporting_quote
                        ),
                        context,
                    )
                )
            plan.rationale = verify_deterministic(
                DraftRationale(offer.quote_id, draft.rationale), context
            )
        return plans

    def _judge_request(
        self, run_id: UUID, plan: _Plan, pending: Sequence[PendingClaim], timeout_s: float
    ) -> StructuredRequest:
        local = {p.chunk_id: f"c{index}" for index, p in enumerate(plan.passages, start=1)}
        content = {p.chunk_id: p.content for p in plan.passages}
        blocks: list[UntrustedBlock] = []
        for index, claim in enumerate(pending, start=1):
            assert claim.chunk_id is not None  # noqa: S101
            assert claim.evidence_start is not None and claim.evidence_end is not None  # noqa: S101
            quote = " ".join(
                content[claim.chunk_id][claim.evidence_start : claim.evidence_end].split()
            )
            blocks.append(
                UntrustedBlock(
                    f"claim t{index} cites {local[claim.chunk_id]}",
                    f"Statement: {claim.text}\nQuote: {quote}",
                )
            )
        blocks.extend(
            UntrustedBlock(f"passage c{index}", p.content)
            for index, p in enumerate(plan.passages, start=1)
        )
        return StructuredRequest(
            purpose="judge",
            prompt_id=JUDGE_PROMPT_ID,
            model=self._judge_model,
            system=self._judge_system,
            instructions=self._judge_instructions,
            untrusted=tuple(blocks),
            schema=JUDGE_SCHEMA,
            max_output_tokens=_JUDGE_MAX_OUTPUT_TOKENS,
            timeout_s=timeout_s,
            run_id=run_id,
        )

    async def _judge(
        self, run_id: UUID, plan: _Plan, deadline_at: float
    ) -> list[Literal["supported", "unsupported", "contradicted"]] | None:
        """One verdict for each pending term claim of the offer, in order, or ``None`` when the
        judge could not be used (any error, timeout or answer that breaks its rules)."""
        pending = [t for t in plan.terms if isinstance(t, PendingClaim)]
        try:
            result = await self._generate(
                deadline_at,
                self._judge_timeout_s,
                lambda timeout_s: self._judge_request(run_id, plan, pending, timeout_s),
            )
        except (LLMError, TimeoutError):
            return None
        return self._parse_verdicts(result, len(pending), len(plan.passages))

    @staticmethod
    def _parse_verdicts(
        result: StructuredResult, claim_count: int, passage_count: int
    ) -> list[Literal["supported", "unsupported", "contradicted"]] | None:
        try:
            output = JudgeOutput.model_validate(dict(result.data))
        except ValidationError:
            _log.warning("explanation.schema_violation", stage="judge")
            return None
        by_claim = {_short_name(_CLAIM_REF, item.claim): item for item in output.verdicts}
        wanted = {f"t{index}" for index in range(1, claim_count + 1)}
        passages = {f"c{index}" for index in range(1, passage_count + 1)}
        ordered = [f"t{index}" for index in range(1, claim_count + 1)]
        valid = (
            len(output.verdicts) == claim_count
            and set(by_claim) == wanted
            and all(
                (_short_name(_PASSAGE_REF, item.conflicting_passage or "") in passages)
                if item.verdict == "contradicted"
                else item.conflicting_passage is None
                for item in output.verdicts
            )
        )
        if not valid:
            _log.warning("explanation.schema_violation", stage="judge")
            return None
        return [by_claim[ref].verdict for ref in ordered]

    @staticmethod
    def _resolve(
        plan: _Plan,
        verdicts: list[Literal["supported", "unsupported", "contradicted"]] | None,
        judged: bool,
    ) -> tuple[list[VerifiedClaim], list[BlockedClaim], VerifiedClaim | None]:
        """The term claims shown, every claim blocked and the model rationale if it is shown."""
        shown: list[VerifiedClaim] = []
        refused: list[BlockedClaim] = []
        position = 0
        for slot in plan.terms:
            if isinstance(slot, PendingClaim):
                released = (
                    withhold(slot) if verdicts is None else release_term(slot, verdicts[position])
                )
                position += 1
            else:
                released = slot
            if isinstance(released, BlockedClaim):
                refused.append(released)
            else:
                shown.append(released)
        rationale: VerifiedClaim | None = None
        if isinstance(plan.rationale, PendingClaim):
            if judged and verdicts is None:
                refused.append(withhold(plan.rationale))
            else:
                rationale = release_rationale(plan.rationale)
        elif plan.rationale is not None:
            refused.append(plan.rationale)
        return shown, refused, rationale

    @staticmethod
    def _log_done(
        drafted: Drafted, outcome: ExplanationOutcome, *, judge_calls: int, verified: int
    ) -> None:
        """Counts only: never a statement, a quote, a passage or anything the model said."""
        _log.info(
            "explanation.done",
            offers=len(drafted.offers),
            verified=verified,
            blocked=dict(Counter(b.reason.value for b in outcome.blocked)),
            judge_calls=judge_calls,
            degraded=outcome.degraded,
        )


def claim_records(outcome: ExplanationOutcome) -> list[ClaimRecord]:
    """The rows to store: each quote's shown claims in order, then its blocked claims."""
    refused: dict[UUID, list[BlockedClaim]] = {}
    for item in outcome.blocked:
        refused.setdefault(item.quote_id, []).append(item)
    records: list[ClaimRecord] = []
    for quote_id, claims in outcome.claims.items():
        ordinal = 0
        for claim in claims:
            records.append(
                ClaimRecord(
                    claim_id=claim.claim_id,
                    quote_id=quote_id,
                    ordinal=ordinal,
                    kind=claim.kind,
                    verdict="verified",
                    text=claim.text,
                    field_ref=claim.field_ref,
                    chunk_id=claim.chunk_id,
                    evidence_start=claim.evidence_start,
                    evidence_end=claim.evidence_end,
                    block_reason=None,
                    verifier_version=VERIFIER_VERSION,
                )
            )
            ordinal += 1
        for item in refused.get(quote_id, []):
            records.append(
                ClaimRecord(
                    claim_id=uuid4(),
                    quote_id=quote_id,
                    ordinal=ordinal,
                    kind=item.kind,
                    verdict="blocked",
                    text=None,
                    field_ref=None,
                    chunk_id=None,
                    evidence_start=None,
                    evidence_end=None,
                    block_reason=item.reason.value,
                    verifier_version=VERIFIER_VERSION,
                )
            )
            ordinal += 1
    return records


def explanation_events(outcome: ExplanationOutcome) -> list[NewEvent]:
    """One ``explanation.verified`` per offer in rank order, then one ``claim.blocked`` for each
    claim that was not shown. A blocked claim's event says which and why, never what."""
    events = [
        NewEvent(
            "explanation.verified",
            ExplanationVerifiedData(
                quote_id=str(quote_id), claims=[verified_claim_out(c) for c in claims]
            ).model_dump(mode="json", exclude_none=True),
        )
        for quote_id, claims in outcome.claims.items()
    ]
    events.extend(
        NewEvent(
            "claim.blocked",
            ClaimBlockedData(
                quote_id=str(item.quote_id), kind=item.kind, reason=item.reason
            ).model_dump(mode="json"),
        )
        for item in outcome.blocked
    )
    return events
