"""The match pipeline: from an intent to ranked offers, or an honest reason for none.

Stages: parse (read the intent; stop and ask when a required field is missing; otherwise
server-written chips), prefilter the catalog (every exclusion kept with its
reasons), ask each partner that has an eligible product for terms concurrently, price the
validated terms with loan math, rank deterministically, explain the top offers (the model
drafts, the verifier checks, nothing unverified is shown), complete.

Rules this module keeps:

* money comes only from ``price_loan`` and match status only from ``check_eligibility``;
* the order comes only from ``rank_quotes``, which is given ``RankableQuote`` values: no
  sponsorship, no names;
* a partner answer is data: only terms that the gateway validated reach this module, and no
  partner text is ever stored or shown;
* a partner that fails never fails the run, unless every partner failed.
"""

import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Final
from uuid import UUID, uuid4

import structlog

from proofmatch.application.chips import intent_chips
from proofmatch.application.explaining import (
    PROMPT_VERSION,
    Explainer,
    ExplainOffer,
    claim_records,
    explanation_events,
)
from proofmatch.application.orchestrator import status_event
from proofmatch.application.ports import (
    CatalogRepository,
    ExclusionRecord,
    IntentResolution,
    IntentSource,
    NewEvent,
    PartnerCallRecord,
    PartnerFailed,
    PartnerGateway,
    PartnerInfo,
    PartnerQuoted,
    PartnerResult,
    PartnerTerms,
    QuoteRecord,
    RankingRecord,
    RunContext,
    RunRecords,
)
from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.claims import OfferFacts
from proofmatch.domain.eligibility import Eligible, Excluded, check_eligibility
from proofmatch.domain.intent import Intent
from proofmatch.domain.intent_draft import missing_required
from proofmatch.domain.loan_math import LoanFigures, price_loan
from proofmatch.domain.questions import Question, questions_for
from proofmatch.domain.ranker import (
    RANKER_VERSION,
    RankableQuote,
    RankedQuote,
    RankingPreferences,
    rank_quotes,
)
from proofmatch.domain.run_state import RunStatus

__all__ = ["MatchingPipeline"]

_log = structlog.get_logger(__name__)

#: Offers shown to the person; every ranked quote is still stored.
TOP_OFFERS: Final = 3

PARTNERS_UNAVAILABLE: Final = "partners_unavailable"
PARTNER_UNAVAILABLE: Final = "partner_unavailable"


@dataclass(frozen=True, slots=True)
class _Candidate:
    rules: ProductRules
    eligible: Eligible


@dataclass(frozen=True, slots=True)
class _Priced:
    quote_id: UUID
    candidate: _Candidate
    partner: PartnerInfo
    figures: LoanFigures
    terms: PartnerTerms


def question_data(questions: Sequence[Question]) -> list[dict[str, Any]]:
    """The ``input.requested`` payload for ``questions``."""
    return [
        {
            "field": question.field,
            "prompt": question.prompt,
            "kind": question.kind,
            "choices": [{"value": c.value, "label": c.label} for c in question.choices],
        }
        for question in questions
    ]


def _decimal_text(value: Decimal) -> str:
    return format(value, "f")


def _reason_counts(excluded: Sequence[tuple[ProductRules, Excluded]]) -> list[dict[str, Any]]:
    counts = Counter(code for _, outcome in excluded for code in outcome.reason_codes)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [{"reason_code": code, "count": count} for code, count in ordered]


class MatchingPipeline:
    """Implements ``MatchPipeline`` over the catalog and the partner gateway."""

    def __init__(
        self,
        *,
        intents: IntentSource,
        catalog: CatalogRepository,
        gateway: PartnerGateway,
        partner_deadline_s: float,
        explainer: Explainer,
    ) -> None:
        self._intents = intents
        self._catalog = catalog
        self._gateway = gateway
        self._deadline_s = partner_deadline_s
        self._explainer = explainer

    async def run(self, ctx: RunContext) -> None:
        if ctx.status is RunStatus.RECEIVED:
            await ctx.advance(RunStatus.PARSING, [status_event(RunStatus.PARSING)])
        # A run given its answers is already in PARSING and goes on from there.
        resolution = await self._intents.resolve(ctx.run_id)
        # Only where the intent came from and how many fields failed their checks is logged,
        # never the intent, the evidence or the message.
        _log.info(
            "intent.resolved", intent_source=resolution.source, dropped_fields=resolution.dropped
        )
        draft = resolution.draft
        missing = missing_required(draft)
        if missing:
            await self._wait_for_answers(ctx, resolution, missing)
            return

        reasons = list(dict.fromkeys(resolution.degraded_reasons))
        intent = draft.complete()
        products = await self._catalog.current_products()
        partners = {partner.key: partner for partner in await self._catalog.partners()}
        await ctx.append(
            [NewEvent("intent.parsed", {"fields": intent_chips(intent)})],
            records=RunRecords(
                catalog_version=await self._catalog.catalog_version(), intent=intent
            ),
        )

        eligible, excluded = self._prefilter(intent, products)
        contacted = sorted(eligible)
        await ctx.advance(
            RunStatus.QUOTING,
            [
                status_event(RunStatus.QUOTING),
                NewEvent(
                    "partners.contacted",
                    {
                        "partners": [
                            {"partner_key": key, "display_name": partners[key].name}
                            for key in contacted
                        ]
                    },
                ),
            ],
            records=RunRecords(
                exclusions=[
                    ExclusionRecord(rules.product_version_id, tuple(sorted(outcome.reason_codes)))
                    for rules, outcome in excluded
                ]
            ),
        )
        if not contacted:
            await self._complete_without_offers(ctx, excluded, reasons)
            return

        results = await self._fan_out(ctx, intent, eligible, partners)
        failed = [key for key, result in results.items() if isinstance(result, PartnerFailed)]
        if len(failed) == len(results):
            await ctx.advance(
                RunStatus.FAILED,
                [NewEvent("run.failed", {"code": PARTNERS_UNAVAILABLE, "retryable": True})],
                error_code=PARTNERS_UNAVAILABLE,
            )
            return

        if failed and PARTNER_UNAVAILABLE not in reasons:
            reasons.append(PARTNER_UNAVAILABLE)
        priced = self._price(intent, eligible, partners, results)
        if not priced:
            await self._complete_without_offers(ctx, excluded, reasons)
            return

        ranked = rank_quotes(
            [self._rankable(item) for item in priced],
            RankingPreferences(
                max_monthly_payment_cents=intent.max_monthly_payment_cents,
                preferred_term_months=intent.preferred_term_months,
            ),
        )
        by_id = {item.quote_id: item for item in priced}
        await ctx.advance(
            RunStatus.RANKING,
            [
                status_event(RunStatus.RANKING),
                NewEvent(
                    "offers.ranked",
                    {"offers": [self._offer(by_id[r.quote_id], r) for r in ranked[:TOP_OFFERS]]},
                ),
            ],
            records=RunRecords(
                quotes=[self._quote_record(item) for item in priced],
                rankings=[
                    RankingRecord(r.quote_id, r.rank, r.score, r.components, RANKER_VERSION)
                    for r in ranked
                ],
            ),
        )
        top = [self._explain_offer(by_id[r.quote_id], r) for r in ranked[:TOP_OFFERS]]
        await self._explain(ctx, top, reasons)

    @staticmethod
    async def _wait_for_answers(
        ctx: RunContext, resolution: IntentResolution, missing: list[str]
    ) -> None:
        """Stop in ``NEEDS_INPUT`` with the known fields shown and the missing ones asked."""
        draft = resolution.draft
        chips = intent_chips(draft)
        if chips:
            await ctx.append([NewEvent("intent.parsed", {"fields": chips})])
        await ctx.advance(
            RunStatus.NEEDS_INPUT,
            [
                status_event(RunStatus.NEEDS_INPUT),
                NewEvent("input.requested", {"questions": question_data(questions_for(missing))}),
            ],
            degraded_reasons=resolution.degraded_reasons,
            records=RunRecords(partial_intent=draft),
        )

    @staticmethod
    def _prefilter(
        intent: Intent, products: Sequence[ProductRules]
    ) -> tuple[dict[str, list[_Candidate]], list[tuple[ProductRules, Excluded]]]:
        eligible: dict[str, list[_Candidate]] = {}
        excluded: list[tuple[ProductRules, Excluded]] = []
        for rules in products:
            outcome = check_eligibility(intent, rules)
            if isinstance(outcome, Excluded):
                excluded.append((rules, outcome))
            else:
                eligible.setdefault(rules.partner_key, []).append(_Candidate(rules, outcome))
        return eligible, excluded

    async def _fan_out(
        self,
        ctx: RunContext,
        intent: Intent,
        eligible: Mapping[str, Sequence[_Candidate]],
        partners: Mapping[str, PartnerInfo],
    ) -> dict[str, PartnerResult]:
        """Ask every partner at once; record each answer as it arrives."""
        request_id = str(ctx.run_id)
        tasks = [
            asyncio.create_task(self._ask(key, [c.rules for c in candidates], intent, request_id))
            for key, candidates in sorted(eligible.items())
        ]
        results: dict[str, PartnerResult] = {}
        try:
            for finished in asyncio.as_completed(tasks):
                key, result = await finished
                results[key] = result
                partner = partners[key]
                await ctx.append(
                    [self._partner_event(partner, result)],
                    records=RunRecords(partner_calls=[self._call_record(partner, result)]),
                )
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return results

    async def _ask(
        self, partner_key: str, products: Sequence[ProductRules], intent: Intent, request_id: str
    ) -> tuple[str, PartnerResult]:
        try:
            result = await self._gateway.request_quotes(
                partner_key, products, intent, request_id=request_id, deadline=self._deadline_s
            )
        except Exception as error:
            # The gateway reports partner faults as results; this is a defect in the call itself.
            _log.error("partner.call_crashed", partner=partner_key, error_type=type(error).__name__)
            result = PartnerFailed(reason="unavailable", latency_ms=0, attempts=0)
        return partner_key, result

    @staticmethod
    def _partner_event(partner: PartnerInfo, result: PartnerResult) -> NewEvent:
        if isinstance(result, PartnerQuoted):
            return NewEvent(
                "partner.responded",
                {
                    "partner_key": partner.key,
                    "display_name": partner.name,
                    "latency_ms": result.latency_ms,
                },
            )
        return NewEvent(
            "partner.failed",
            {
                "partner_key": partner.key,
                "display_name": partner.name,
                "reason_code": result.reason,
            },
        )

    @staticmethod
    def _call_record(partner: PartnerInfo, result: PartnerResult) -> PartnerCallRecord:
        if isinstance(result, PartnerQuoted):
            return PartnerCallRecord(
                partner.partner_id, "responded", result.latency_ms, result.attempts, None
            )
        return PartnerCallRecord(
            partner.partner_id, result.reason, result.latency_ms, result.attempts, result.reason
        )

    @staticmethod
    def _price(
        intent: Intent,
        eligible: Mapping[str, Sequence[_Candidate]],
        partners: Mapping[str, PartnerInfo],
        results: Mapping[str, PartnerResult],
    ) -> list[_Priced]:
        """Price every quoted term. Declined products and unpriceable terms are dropped."""
        priced: list[_Priced] = []
        for key in sorted(results):
            result = results[key]
            if not isinstance(result, PartnerQuoted):
                continue
            candidates = {(c.rules.product_key, c.rules.version): c for c in eligible[key]}
            for terms in result.terms:
                candidate = candidates.get((terms.product_key, terms.version))
                if (
                    candidate is None
                    or terms.decision != "quoted"
                    or terms.interest_rate is None
                    or terms.fee_pct is None
                    or terms.term_months is None
                ):
                    continue
                try:
                    figures = price_loan(
                        intent.amount_cents, terms.interest_rate, terms.fee_pct, terms.term_months
                    )
                except ValueError:
                    _log.warning("quote.unpriceable", partner=key, product=terms.product_key)
                    continue
                priced.append(_Priced(uuid4(), candidate, partners[key], figures, terms))
        return priced

    @staticmethod
    def _rankable(item: _Priced) -> RankableQuote:
        """The ranker's view of a quote: costs, term and certainty. Nothing else."""
        return RankableQuote(
            quote_id=item.quote_id,
            product_key=item.candidate.rules.product_key,
            total_cost_cents=item.figures.total_cost_cents,
            monthly_payment_cents=item.figures.monthly_payment_cents,
            term_months=item.figures.term_months,
            apr=item.figures.apr,
            match_status=item.candidate.eligible.match_status,
        )

    @staticmethod
    def _offer(item: _Priced, ranked: RankedQuote) -> dict[str, Any]:
        figures = item.figures
        return {
            "quote_id": str(item.quote_id),
            "rank": ranked.rank,
            "partner_key": item.partner.key,
            "partner_display_name": item.partner.name,
            "monthly_payment_cents": figures.monthly_payment_cents,
            "total_cost_cents": figures.total_cost_cents,
            "net_received_cents": figures.net_received_cents,
            "apr": _decimal_text(figures.apr),
            "term_months": figures.term_months,
            "match_status": item.candidate.eligible.match_status,
            "sponsored": item.candidate.rules.sponsored,
            "score_components": {
                name: _decimal_text(value) for name, value in ranked.components.items()
            },
        }

    @staticmethod
    def _explain_offer(item: _Priced, ranked: RankedQuote) -> ExplainOffer:
        """What the explainer is given: the figures and the ranking components, no names."""
        rules = item.candidate.rules
        return ExplainOffer(
            quote_id=item.quote_id,
            product_version_id=rules.product_version_id,
            facts=OfferFacts(
                quote_id=item.quote_id,
                figures=item.figures,
                prepayment_penalty=rules.prepayment_penalty,
                late_fee_cents=rules.late_fee_cents,
            ),
            components=ranked.components,
        )

    async def _explain(
        self, ctx: RunContext, offers: Sequence[ExplainOffer], reasons: Sequence[str]
    ) -> None:
        """Draft, verify and complete. Facts always reach the person, whatever the model does."""
        await ctx.advance(
            RunStatus.EXPLAINING,
            [status_event(RunStatus.EXPLAINING)],
            records=RunRecords(prompt_version=PROMPT_VERSION),
        )
        drafted = await self._explainer.draft(ctx.run_id, offers)
        if not drafted.failed:
            await ctx.advance(RunStatus.VERIFYING, [status_event(RunStatus.VERIFYING)])
        outcome = await self._explainer.verify(ctx.run_id, drafted)
        await self._complete(
            ctx,
            list(dict.fromkeys([*reasons, *outcome.degraded])),
            no_match=None,
            events=explanation_events(outcome),
            records=RunRecords(claims=claim_records(outcome)),
        )

    @staticmethod
    def _quote_record(item: _Priced) -> QuoteRecord:
        rules = item.candidate.rules
        terms = item.terms
        assert terms.interest_rate is not None and terms.fee_pct is not None  # noqa: S101
        return QuoteRecord(
            quote_id=item.quote_id,
            partner_id=item.partner.partner_id,
            product_version_id=rules.product_version_id,
            figures=item.figures,
            prepayment_penalty=rules.prepayment_penalty,
            late_fee_cents=rules.late_fee_cents,
            match_status=item.candidate.eligible.match_status,
            sponsored=rules.sponsored,
            raw={
                "product_key": terms.product_key,
                "version": terms.version,
                "decision": terms.decision,
                "interest_rate": _decimal_text(terms.interest_rate),
                "fee_pct": _decimal_text(terms.fee_pct),
                "term_months": terms.term_months,
            },
        )

    async def _complete_without_offers(
        self,
        ctx: RunContext,
        excluded: Sequence[tuple[ProductRules, Excluded]],
        reasons: Sequence[str],
    ) -> None:
        await self._complete(ctx, reasons, no_match={"reason_counts": _reason_counts(excluded)})

    @staticmethod
    async def _complete(
        ctx: RunContext,
        reasons: Sequence[str],
        *,
        no_match: dict[str, Any] | None,
        events: Sequence[NewEvent] = (),
        records: RunRecords | None = None,
    ) -> None:
        """Complete the run: degraded exactly when there is any reason, all of them reported.

        ``events`` and ``records`` are written in the same step, before the completion event.
        """
        status = RunStatus.COMPLETED_DEGRADED if reasons else RunStatus.COMPLETED
        data: dict[str, Any] = {"status": status.value, "degraded_reasons": list(reasons)}
        if no_match is not None:
            data["no_match"] = no_match
        await ctx.advance(
            status,
            [*events, NewEvent("run.completed", data)],
            degraded_reasons=reasons,
            records=records,
        )
