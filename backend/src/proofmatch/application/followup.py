"""Answering a follow-up question: a few read-only steps, then an answer checked before it is shown.

Each turn the model takes one step: read an offer's fixed facts, search the documents of an
offer's product, work out a payment simulation, or submit its answer. The steps only read. The
answer is a choice of facts (worded by the server), simulations the steps produced (worded by the
server) and up to three statements about a product's terms. A term statement is shown only when
it passes every check of the verifier against a passage a search returned during this question,
and a second model, asked once for each offer, finds the passages support it.

The model never sees an identifier: offers are ``o1``, ``o2`` and so on in rank order, passages
are ``c1``, ``c2`` and so on across the whole question and simulations are ``s1``, ``s2``. It is
never given a sponsorship flag, a score or a price it could copy, and it never writes a number
the person sees: a number is only ever the input of a step, and the question itself must contain
it. Every failure closes: the loop is bounded in turns, time and tokens, and what is not verified
is not shown.
"""

import asyncio
import json
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from time import monotonic as _monotonic
from typing import Annotated, Any, Final, Protocol
from uuid import UUID

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from proofmatch.application.explaining import MAX_OFFERS
from proofmatch.application.judging import (
    JudgePassage,
    Verdict,
    judge_request,
    parse_verdicts,
)
from proofmatch.application.ports import (
    DailyCapReached,
    LLMError,
    LLMProvider,
    StructuredRequest,
    StructuredResult,
    UntrustedBlock,
)
from proofmatch.application.refs import OFFER_REF, PASSAGE_REF, SIMULATION_REF, short_name
from proofmatch.application.retrieval import RetrievalResult
from proofmatch.domain.claims import (
    FactKind,
    OfferFacts,
    VerifiedClaim,
    fact_claims,
    fact_claims_for,
    simulation_claim,
)
from proofmatch.domain.followup import (
    FollowUpStatus,
    Simulation,
    SimulationRefused,
    ToolName,
    UnverifiedReason,
    numbers_in,
    simulate,
)
from proofmatch.domain.verifier import (
    BlockedClaim,
    BlockReason,
    ChunkRef,
    DraftTermClaim,
    PendingClaim,
    VerificationContext,
    release_term,
    verify_deterministic,
    withhold,
)
from proofmatch.prompts import load_prompt, split_sections

__all__ = [
    "FOLLOWUP_SCHEMA",
    "PROMPT_ID",
    "FactPick",
    "FollowUpAction",
    "FollowUpAgent",
    "FollowUpOffer",
    "FollowUpOutcome",
    "PassageSearch",
    "TermClaimPick",
    "ToolTraceEntry",
]

PROMPT_ID: Final = "followup.v1"

_TURN_MAX_OUTPUT_TOKENS: Final = 1024
_SEARCH_PASSAGES: Final = 6
_MAX_FACTS: Final = len(FactKind)
_MAX_TERM_CLAIMS: Final = 3
_MAX_SIMULATIONS: Final = 2
_MAX_EXTRA_DOLLARS: Final = 100_000
_CENTS_PER_DOLLAR: Final = 100
#: Time beyond a call's own limit before a stuck provider is given up on.
_STUCK_GRACE_S: Final = 1.0

_NOT_OFFERED: Final = "That term is not offered. Offered terms: {terms}."
_NOTHING_TO_WORK_OUT: Final = (
    "Nothing to work out: give a different term or an extra monthly amount."
)
_NO_PASSAGES: Final = "No passages found."

_log = structlog.get_logger(__name__)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class FactPick(_Strict):
    """A fact the model chose to show for an offer. The server words it."""

    offer: str
    fact: FactKind = Field(strict=False)


class TermClaimPick(_Strict):
    """One statement about a product's term, as the model proposed it. Unverified."""

    offer: str
    statement: str = Field(min_length=1, max_length=280)
    passage: str
    supporting_quote: str = Field(min_length=1, max_length=600)


class FollowUpAction(_Strict):
    """The model's step for one turn. Unverified.

    Every field is always present; the fields a step does not use are null or empty.
    """

    action: ToolName = Field(strict=False)
    offer: str | None
    query: Annotated[str, Field(min_length=1, max_length=200)] | None
    term_months: int | None
    extra_monthly_dollars: int | None
    facts: list[FactPick] = Field(max_length=_MAX_FACTS)
    term_claims: list[TermClaimPick] = Field(max_length=_MAX_TERM_CLAIMS)
    simulations: list[str] = Field(max_length=_MAX_SIMULATIONS)
    not_found: bool


#: The step's JSON schema, written out in the plain subset the live model accepts; a test keeps
#: it in step with ``FollowUpAction``.
FOLLOWUP_SCHEMA: Final[Mapping[str, Any]] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "description": (
                "The step: get_offer_facts, search_product_terms, simulate_payment "
                "or submit_answer."
            ),
        },
        "offer": {
            "type": ["string", "null"],
            "description": "The offer's short name, for the first three steps; else null.",
        },
        "query": {
            "type": ["string", "null"],
            "description": "A short search phrase, for search_product_terms; else null.",
        },
        "term_months": {
            "type": ["integer", "null"],
            "description": "A term in months written in the question, for simulate_payment.",
        },
        "extra_monthly_dollars": {
            "type": ["integer", "null"],
            "description": "A whole-dollar amount written in the question, for simulate_payment.",
        },
        "facts": {
            "type": "array",
            "description": "For submit_answer: the facts to show, chosen by name.",
            "items": {
                "type": "object",
                "properties": {
                    "offer": {"type": "string", "description": "The offer's short name."},
                    "fact": {
                        "type": "string",
                        "description": (
                            "One of apr, monthly_payment, term, total_cost, fee, net_received, "
                            "prepayment_penalty or late_fee."
                        ),
                    },
                },
                "required": ["offer", "fact"],
                "additionalProperties": False,
            },
        },
        "term_claims": {
            "type": "array",
            "description": "For submit_answer: up to three statements about a product's terms.",
            "items": {
                "type": "object",
                "properties": {
                    "offer": {"type": "string", "description": "The offer's short name."},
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
                "required": ["offer", "statement", "passage", "supporting_quote"],
                "additionalProperties": False,
            },
        },
        "simulations": {
            "type": "array",
            "description": "For submit_answer: the short names of simulations to show.",
            "items": {"type": "string"},
        },
        "not_found": {
            "type": "boolean",
            "description": "For submit_answer: true when the documents do not answer.",
        },
    },
    "required": [
        "action",
        "offer",
        "query",
        "term_months",
        "extra_monthly_dollars",
        "facts",
        "term_claims",
        "simulations",
        "not_found",
    ],
    "additionalProperties": False,
}

# The fields each step may use. Every other field must be null, empty or false.
_USED: Final[Mapping[ToolName, frozenset[str]]] = {
    ToolName.GET_OFFER_FACTS: frozenset({"offer"}),
    ToolName.SEARCH_PRODUCT_TERMS: frozenset({"offer", "query"}),
    ToolName.SIMULATE_PAYMENT: frozenset({"offer", "term_months", "extra_monthly_dollars"}),
    ToolName.SUBMIT_ANSWER: frozenset({"facts", "term_claims", "simulations", "not_found"}),
}
_FIELDS: Final = tuple(FollowUpAction.model_fields)


class PassageSearch(Protocol):
    async def search(self, product_version_id: UUID, query: str, *, k: int) -> RetrievalResult:
        """The ``k`` best passages of this product version's documents for ``query``."""
        ...


@dataclass(frozen=True, slots=True)
class FollowUpOffer:
    """What a question needs of one offer: its figures and the product it is about.

    ``ref`` is the offer's short name (``o1``, ``o2`` and so on, in rank order). There is no
    sponsorship flag, no payout and no score here.
    """

    ref: str
    quote_id: UUID
    product_version_id: UUID
    partner_name: str
    product_name: str
    facts: OfferFacts
    offered_terms: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ToolTraceEntry:
    """That a step ran: which, for which offer, whether it gave its result and how many
    passages it found. It holds no text."""

    tool: ToolName
    offer: str | None
    ok: bool
    hits: int


@dataclass(frozen=True, slots=True)
class FollowUpOutcome:
    """How the question ended, everything shown, and every claim that was not (with no text).

    ``simulations`` holds the figures behind each simulation claim, by the claim's id.
    """

    status: FollowUpStatus
    reason: UnverifiedReason | None
    claims: list[VerifiedClaim]
    blocked: list[BlockedClaim]
    simulations: dict[UUID, Simulation]
    trace: list[ToolTraceEntry]


@dataclass(frozen=True, slots=True)
class _Passage:
    ref: str
    offer: str
    chunk_id: UUID
    product_version_id: UUID
    content: str


@dataclass(frozen=True, slots=True)
class _Made:
    """A simulation a step produced: for which offer, its figures and the claim worded for it."""

    offer: FollowUpOffer
    simulation: Simulation
    claim: VerifiedClaim


@dataclass(frozen=True, slots=True)
class _Turn:
    action: str
    result: str
    passages: tuple[_Passage, ...] = ()


@dataclass(slots=True)
class _Question:
    """Everything one question has seen so far."""

    text: str
    offers: Sequence[FollowUpOffer]
    allowed_numbers: frozenset[int]
    deadline_at: float
    turns: list[_Turn] = field(default_factory=list)
    passages: dict[str, _Passage] = field(default_factory=dict)
    by_chunk: dict[UUID, _Passage] = field(default_factory=dict)
    simulations: dict[str, _Made] = field(default_factory=dict)
    trace: list[ToolTraceEntry] = field(default_factory=list)
    tokens: int = 0
    calls: int = 0


#: The stops that a judge call reports as they are; any other failure is "judge unavailable".
_JUDGE_STOPS: Final = frozenset({UnverifiedReason.DAILY_CAP_REACHED, UnverifiedReason.DEADLINE})


class _Stop(Exception):
    """The loop ends without an answer, for ``reason``."""

    def __init__(self, reason: UnverifiedReason) -> None:
        super().__init__(reason.value)
        self.reason = reason


def _plain(value: object) -> bool:
    return value is None or value is False or value == []


def _terms_in_words(terms: Collection[int]) -> str:
    ordered = [str(term) for term in sorted(set(terms))]
    listed = ordered[0] if len(ordered) == 1 else f"{', '.join(ordered[:-1])} and {ordered[-1]}"
    return f"{listed} months"


def _action_text(action: FollowUpAction) -> str:
    """The step as the model is shown it again: sorted keys, nothing null or empty."""
    data = {
        name: value
        for name, value in action.model_dump(mode="json").items()
        if value is not None and value != []
    }
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class FollowUpAgent:
    """Answers one follow-up question about up to three ranked offers."""

    def __init__(
        self,
        llm: LLMProvider,
        retriever: PassageSearch,
        *,
        model: str,
        judge_model: str,
        deadline_s: float = 20.0,
        turn_timeout_s: float = 8.0,
        judge_timeout_s: float = 8.0,
        max_turns: int = 4,
        token_cap: int = 24_000,
    ) -> None:
        sections = split_sections(load_prompt(PROMPT_ID).text)
        self._system = sections["system"]
        self._instructions = sections["instructions"]
        self._llm = llm
        self._retriever = retriever
        self._model = model
        self._judge_model = judge_model
        self._deadline_s = deadline_s
        self._turn_timeout_s = turn_timeout_s
        self._judge_timeout_s = judge_timeout_s
        self._max_turns = max_turns
        self._token_cap = token_cap

    async def answer(
        self, run_id: UUID, question_redacted: str, offers: Sequence[FollowUpOffer]
    ) -> FollowUpOutcome:
        """Run the loop and decide what is shown. Never raises for a model or search fault.

        ``question_redacted`` must already have its personal details removed.
        """
        if len(offers) > MAX_OFFERS:
            raise ValueError(f"at most {MAX_OFFERS} offers can be asked about at once")
        question = _Question(
            text=question_redacted,
            offers=offers,
            allowed_numbers=numbers_in(question_redacted),
            deadline_at=_monotonic() + self._deadline_s,
        )
        try:
            outcome = await self._loop(run_id, question)
        except _Stop as stop:
            outcome = self._unverified(question, stop.reason)
        self._log_done(question, outcome)
        return outcome

    # -- the loop ---------------------------------------------------------------------------

    async def _loop(self, run_id: UUID, question: _Question) -> FollowUpOutcome:
        known = {offer.ref: offer for offer in question.offers}
        for turn_number in range(1, self._max_turns + 1):
            if turn_number > 1 and question.tokens >= self._token_cap:
                raise _Stop(UnverifiedReason.TOKEN_CAP)
            result = await self._call(
                question,
                self._turn_timeout_s,
                lambda timeout_s: self._turn_request(run_id, question, timeout_s),
                is_turn=True,
            )
            action = self._read_action(result, known)
            if action is None:
                raise _Stop(UnverifiedReason.INVALID_ACTION)
            if action.action is ToolName.SUBMIT_ANSWER:
                return await self._submit(run_id, question, action, known)
            if turn_number == self._max_turns:
                raise _Stop(UnverifiedReason.TURN_LIMIT)
            assert action.offer is not None  # noqa: S101
            question.turns.append(await self._run_tool(question, action, known[action.offer]))
        raise _Stop(UnverifiedReason.TURN_LIMIT)

    async def _call(
        self,
        question: _Question,
        own_timeout_s: float,
        build: Callable[[float], StructuredRequest],
        *,
        is_turn: bool = False,
    ) -> StructuredResult:
        """One model call, given the shorter of its own limit and the time left.

        Raises ``_Stop`` when there is no time or the model cannot answer; the tokens of an
        answer are counted.
        """
        timeout_s = min(own_timeout_s, question.deadline_at - _monotonic())
        if timeout_s <= 0:
            raise _Stop(UnverifiedReason.DEADLINE)
        if is_turn:
            question.calls += 1
        try:
            # The provider has its own limit; this one only stops a stuck provider from holding
            # the question.
            async with asyncio.timeout(timeout_s + _STUCK_GRACE_S):
                result = await self._llm.generate(build(timeout_s))
        except DailyCapReached:
            raise _Stop(UnverifiedReason.DAILY_CAP_REACHED) from None
        except (LLMError, TimeoutError):
            raise _Stop(UnverifiedReason.MODEL_UNAVAILABLE) from None
        question.tokens += result.input_tokens + result.output_tokens
        return result

    def _turn_request(
        self, run_id: UUID, question: _Question, timeout_s: float
    ) -> StructuredRequest:
        blocks = [UntrustedBlock("question", question.text)]
        blocks.extend(
            UntrustedBlock(
                f"offer {offer.ref}",
                f"Partner: {offer.partner_name}\nProduct: {offer.product_name}",
            )
            for offer in question.offers
        )
        for number, turn in enumerate(question.turns, start=1):
            blocks.append(UntrustedBlock(f"turn {number} action", turn.action))
            blocks.append(UntrustedBlock(f"turn {number} result", turn.result))
            blocks.extend(
                UntrustedBlock(f"passage {p.ref} offer {p.offer}", p.content) for p in turn.passages
            )
        return StructuredRequest(
            purpose="followup",
            prompt_id=PROMPT_ID,
            model=self._model,
            system=self._system,
            instructions=self._instructions,
            untrusted=tuple(blocks),
            schema=FOLLOWUP_SCHEMA,
            max_output_tokens=_TURN_MAX_OUTPUT_TOKENS,
            timeout_s=timeout_s,
            run_id=run_id,
        )

    @staticmethod
    def _read_action(
        result: StructuredResult, known: Mapping[str, FollowUpOffer]
    ) -> FollowUpAction | None:
        """The checked step with its names made plain, or ``None`` when it breaks a rule.

        The rules: the shape is exact, a step uses only its own fields, every offer it names is
        one of the question's, and an answer that says the documents do not answer shows nothing
        else.
        """
        try:
            action = FollowUpAction.model_validate(dict(result.data))
        except ValidationError:
            # Only the fact is logged: the model's text is never repeated.
            _log.warning("followup.schema_violation", stage="action")
            return None
        used = _USED[action.action]
        misplaced = any(
            not _plain(getattr(action, name)) for name in _FIELDS if name not in used | {"action"}
        )
        missing = (action.action is not ToolName.SUBMIT_ANSWER and action.offer is None) or (
            action.action is ToolName.SEARCH_PRODUCT_TERMS and action.query is None
        )
        offer = None if action.offer is None else short_name(OFFER_REF, action.offer)
        facts = [
            f.model_copy(update={"offer": short_name(OFFER_REF, f.offer)}) for f in action.facts
        ]
        claims = [
            c.model_copy(
                update={
                    "offer": short_name(OFFER_REF, c.offer),
                    "passage": short_name(PASSAGE_REF, c.passage),
                }
            )
            for c in action.term_claims
        ]
        named = [offer, *(f.offer for f in facts), *(c.offer for c in claims)]
        unknown = any(name is not None and name not in known for name in named)
        contradictory = action.not_found and any(
            (action.facts, action.term_claims, action.simulations)
        )
        if misplaced or missing or unknown or contradictory:
            _log.warning("followup.schema_violation", stage="action")
            return None
        return action.model_copy(
            update={
                "offer": offer,
                "facts": facts,
                "term_claims": claims,
                "simulations": [short_name(SIMULATION_REF, s) for s in action.simulations],
            }
        )

    # -- the steps --------------------------------------------------------------------------

    async def _run_tool(
        self, question: _Question, action: FollowUpAction, offer: FollowUpOffer
    ) -> _Turn:
        match action.action:
            case ToolName.GET_OFFER_FACTS:
                return self._facts(question, action, offer)
            case ToolName.SEARCH_PRODUCT_TERMS:
                return await self._search(question, action, offer)
            case _:
                return self._simulate(question, action, offer)

    @staticmethod
    def _facts(question: _Question, action: FollowUpAction, offer: FollowUpOffer) -> _Turn:
        text = "\n".join(claim.text for claim in fact_claims(offer.facts))
        question.trace.append(ToolTraceEntry(ToolName.GET_OFFER_FACTS, offer.ref, True, 0))
        return _Turn(_action_text(action), text)

    async def _search(
        self, question: _Question, action: FollowUpAction, offer: FollowUpOffer
    ) -> _Turn:
        assert action.query is not None  # noqa: S101
        try:
            async with asyncio.timeout(max(question.deadline_at - _monotonic(), 0.0)):
                found = await self._retriever.search(
                    offer.product_version_id, action.query, k=_SEARCH_PASSAGES
                )
        except Exception as error:
            # The step gives nothing; only the class of the fault is logged.
            _log.warning("followup.search_failed", error_type=type(error).__name__)
            question.trace.append(
                ToolTraceEntry(ToolName.SEARCH_PRODUCT_TERMS, offer.ref, False, 0)
            )
            return _Turn(_action_text(action), "tool error: search_unavailable")
        passages: list[_Passage] = []
        for hit in found.hits:
            seen = question.by_chunk.get(hit.chunk_id)
            if seen is None:
                seen = _Passage(
                    f"c{len(question.passages) + 1}",
                    offer.ref,
                    hit.chunk_id,
                    hit.product_version_id,
                    hit.content,
                )
                question.passages[seen.ref] = seen
                question.by_chunk[hit.chunk_id] = seen
            passages.append(seen)
        question.trace.append(
            ToolTraceEntry(ToolName.SEARCH_PRODUCT_TERMS, offer.ref, True, len(passages))
        )
        text = f"{len(passages)} passages found." if passages else _NO_PASSAGES
        return _Turn(_action_text(action), text, tuple(passages))

    @staticmethod
    def _simulate(question: _Question, action: FollowUpAction, offer: FollowUpOffer) -> _Turn:
        def done(text: str, *, ok: bool) -> _Turn:
            question.trace.append(ToolTraceEntry(ToolName.SIMULATE_PAYMENT, offer.ref, ok, 0))
            return _Turn(_action_text(action), text)

        term, extra = action.term_months, action.extra_monthly_dollars
        # A number the person did not write is never worked from.
        if any(n is not None and n not in question.allowed_numbers for n in (term, extra)):
            return done("tool error: number_not_in_question", ok=False)
        if extra is not None and not 1 <= extra <= _MAX_EXTRA_DOLLARS:
            return done("tool error: amount_out_of_range", ok=False)
        outcome = simulate(
            offer.facts.figures,
            term_months=term,
            extra_monthly_cents=None if extra is None else extra * _CENTS_PER_DOLLAR,
            offered_terms=offer.offered_terms,
        )
        if isinstance(outcome, SimulationRefused):
            if outcome.reason == "term_not_offered":
                words = _terms_in_words(offer.offered_terms)
                return done(_NOT_OFFERED.format(terms=words), ok=False)
            return done(_NOTHING_TO_WORK_OUT, ok=False)
        claim = simulation_claim(offer.quote_id, outcome)
        ref = f"s{len(question.simulations) + 1}"
        question.simulations[ref] = _Made(offer, outcome, claim)
        return done(f"simulation {ref}: {claim.text}", ok=True)

    # -- the answer -------------------------------------------------------------------------

    async def _submit(
        self,
        run_id: UUID,
        question: _Question,
        action: FollowUpAction,
        known: Mapping[str, FollowUpOffer],
    ) -> FollowUpOutcome:
        if any(ref not in question.simulations for ref in action.simulations):
            raise _Stop(UnverifiedReason.INVALID_ACTION)

        claims: list[VerifiedClaim] = []
        kinds: dict[str, list[FactKind]] = {}
        for pick in action.facts:
            kinds.setdefault(pick.offer, []).append(pick.fact)
        for ref, chosen in kinds.items():
            claims.extend(fact_claims_for(known[ref].facts, chosen))

        simulations: dict[UUID, Simulation] = {}
        for ref in dict.fromkeys(action.simulations):
            made = question.simulations[ref]
            claims.append(made.claim)
            simulations[made.claim.claim_id] = made.simulation

        slots = self._check_terms(question, action, known)
        verdicts, withheld_for = await self._judge_all(run_id, question, slots, known)
        shown: list[VerifiedClaim] = []
        blocked: list[BlockedClaim] = []
        position: dict[UUID, int] = {}
        for slot in slots:
            if isinstance(slot, PendingClaim):
                index = position.get(slot.quote_id, 0)
                position[slot.quote_id] = index + 1
                answered = verdicts.get(slot.quote_id)
                released = (
                    withhold(slot) if answered is None else release_term(slot, answered[index])
                )
            else:
                released = slot
            if isinstance(released, BlockedClaim):
                blocked.append(released)
            else:
                shown.append(released)

        claims.extend(shown)
        if claims:
            return FollowUpOutcome(
                FollowUpStatus.ANSWERED, None, claims, blocked, simulations, list(question.trace)
            )
        if action.not_found:
            return FollowUpOutcome(
                FollowUpStatus.NOT_FOUND, None, [], blocked, {}, list(question.trace)
            )
        reason = withheld_for or UnverifiedReason.ALL_BLOCKED
        return FollowUpOutcome(
            FollowUpStatus.UNVERIFIED, reason, [], blocked, {}, list(question.trace)
        )

    @staticmethod
    def _check_terms(
        question: _Question, action: FollowUpAction, known: Mapping[str, FollowUpOffer]
    ) -> list[PendingClaim | BlockedClaim]:
        """Run the code checks on every submitted term claim; what passes waits for the judge."""
        context = VerificationContext(
            quotes={offer.quote_id: offer.product_version_id for offer in question.offers},
            chunks={
                p.chunk_id: ChunkRef(p.product_version_id, p.content)
                for p in question.passages.values()
            },
        )
        slots: list[PendingClaim | BlockedClaim] = []
        for claim in action.term_claims:
            offer = known[claim.offer]
            passage = question.passages.get(claim.passage)
            if passage is None:
                slots.append(BlockedClaim(offer.quote_id, "term", BlockReason.BAD_REFERENCE))
                continue
            slots.append(
                verify_deterministic(
                    DraftTermClaim(
                        offer.quote_id, claim.statement, passage.chunk_id, claim.supporting_quote
                    ),
                    context,
                )
            )
        return slots

    async def _judge_all(
        self,
        run_id: UUID,
        question: _Question,
        slots: Sequence[PendingClaim | BlockedClaim],
        known: Mapping[str, FollowUpOffer],
    ) -> tuple[dict[UUID, list[Verdict] | None], UnverifiedReason | None]:
        """One judge call for each offer with pending claims, all at once.

        Returns each such offer's verdicts, by quote (``None`` when its judge could not be used),
        and why nothing was judged when the token cap forbade a further call.
        """
        waiting = [
            offer
            for offer in known.values()
            if any(isinstance(s, PendingClaim) and s.quote_id == offer.quote_id for s in slots)
        ]
        if not waiting:
            return {}, None
        if question.tokens >= self._token_cap:
            return {offer.quote_id: None for offer in waiting}, UnverifiedReason.TOKEN_CAP
        answers = await asyncio.gather(
            *(
                self._judge(
                    run_id,
                    question,
                    offer,
                    [
                        s
                        for s in slots
                        if isinstance(s, PendingClaim) and s.quote_id == offer.quote_id
                    ],
                )
                for offer in waiting
            )
        )
        verdicts = {
            offer.quote_id: found for offer, (found, _) in zip(waiting, answers, strict=True)
        }
        # A judge that was stopped says why; an answer that could not be used says only that.
        stopped = next((why for _, why in answers if why is not None), None)
        if stopped is not None:
            return verdicts, stopped
        failed = any(found is None for found, _ in answers)
        return verdicts, UnverifiedReason.JUDGE_UNAVAILABLE if failed else None

    async def _judge(
        self,
        run_id: UUID,
        question: _Question,
        offer: FollowUpOffer,
        pending: Sequence[PendingClaim],
    ) -> tuple[list[Verdict] | None, UnverifiedReason | None]:
        """One verdict for each pending claim of the offer, in order, or ``None`` when the judge
        could not be used (any error, timeout or answer that breaks its rules).

        The second part is why the call was stopped when that was the daily cap or the deadline.
        Nothing escapes: a failure of one judge must not leave the others running.
        """
        passages = [
            JudgePassage(p.chunk_id, p.content)
            for p in question.passages.values()
            if p.product_version_id == offer.product_version_id
        ]
        try:
            result = await self._call(
                question,
                self._judge_timeout_s,
                lambda timeout_s: judge_request(
                    run_id, pending, passages, model=self._judge_model, timeout_s=timeout_s
                ),
            )
            verdicts = parse_verdicts(result.data, len(pending), len(passages))
        except _Stop as stop:
            # A broken or unreachable model is "judge unavailable"; the cap and the clock are not.
            return None, stop.reason if stop.reason in _JUDGE_STOPS else None
        except Exception as error:
            _log.warning("followup.judge_failed", error=type(error).__name__)
            return None, None
        if verdicts is None:
            _log.warning("followup.schema_violation", stage="judge")
        return verdicts, None

    # -- the end ----------------------------------------------------------------------------

    @staticmethod
    def _unverified(question: _Question, reason: UnverifiedReason) -> FollowUpOutcome:
        return FollowUpOutcome(FollowUpStatus.UNVERIFIED, reason, [], [], {}, list(question.trace))

    @staticmethod
    def _log_done(question: _Question, outcome: FollowUpOutcome) -> None:
        """Counts only: never the question, a query, a passage or anything the model said."""
        _log.info(
            "followup.done",
            status=outcome.status.value,
            reason=None if outcome.reason is None else outcome.reason.value,
            turns=question.calls,
            tools=dict(Counter(entry.tool.value for entry in outcome.trace)),
            tokens=question.tokens,
            blocked=dict(Counter(b.reason.value for b in outcome.blocked)),
        )
