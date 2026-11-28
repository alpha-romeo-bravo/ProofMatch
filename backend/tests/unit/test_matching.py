"""The match pipeline with a fake catalog, gateway and intent source."""

import asyncio
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from proofmatch.adapters.llm.fake import FakeFault, FakeLLMProvider
from proofmatch.adapters.llm.fake_explain import explain_responder, judge_responder
from proofmatch.application.explaining import PROMPT_VERSION, Explainer
from proofmatch.application.matching import MatchingPipeline
from proofmatch.application.orchestrator import RunOrchestrator
from proofmatch.application.ports import (
    ChunkHit,
    IntentResolution,
    LLMPurpose,
    NewEvent,
    PartnerFailed,
    PartnerInfo,
    PartnerQuoted,
    PartnerResult,
    PartnerTerms,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.application.retrieval import RetrievalResult
from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.eligibility import quote_term
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose, intent_to_plain
from proofmatch.domain.intent_draft import IntentDraft
from proofmatch.domain.loan_math import price_loan
from proofmatch.domain.run_state import RunStatus
from tests.conftest import LogCapture
from tests.fakes import InMemoryRunRepository, ManualClock, RecordingBus, settle

pytestmark = pytest.mark.anyio

SESSION = uuid.uuid4()
DEADLINE_S = 4.0
ALL_STATES = frozenset({"TX", "CA", "AK"})
ALL_PURPOSES = frozenset(Purpose)
ALL_EMPLOYMENT = frozenset(Employment)

INTENT = Intent(
    amount_cents=800_000,
    purpose=Purpose.DEBT_CONSOLIDATION,
    credit_band=CreditBand.FAIR,
    annual_income_cents=4_800_000,
    employment=Employment.EMPLOYED,
    state="TX",
)


def make_rules(
    partner: str,
    product: str,
    *,
    rate: str = "12",
    fee: str = "0",
    states: frozenset[str] = ALL_STATES - {"AK"},
    max_amount_cents: int = 5_000_000,
    sponsored: bool = False,
    terms: tuple[int, ...] = (24, 36, 48),
) -> ProductRules:
    return ProductRules(
        partner_key=partner,
        product_key=product,
        product_version_id=uuid.uuid5(uuid.NAMESPACE_URL, f"version:{product}"),
        version=1,
        name=f"{product} loan",
        min_amount_cents=100_000,
        max_amount_cents=max_amount_cents,
        terms_months=terms,
        min_credit_band=CreditBand.POOR,
        min_annual_income_cents=0,
        max_dti=Decimal("0.5"),
        allowed_states=states,
        allowed_purposes=ALL_PURPOSES,
        allowed_employment=ALL_EMPLOYMENT,
        rate_min=Decimal(rate),
        rate_max=Decimal(rate),
        fee_pct_min=Decimal(fee),
        fee_pct_max=Decimal(fee),
        prepayment_penalty=False,
        late_fee_cents=2500,
        sponsored=sponsored,
    )


def catalog_products(*, sponsored: frozenset[str] = frozenset()) -> list[ProductRules]:
    products = [
        make_rules("alpha", "alpha_basic", rate="10"),
        make_rules("alpha", "alpha_prime", rate="12", fee="5"),
        make_rules("beta", "beta_flex", rate="14"),
        make_rules("beta", "beta_ca", states=frozenset({"CA"})),
        make_rules("gamma", "gamma_small", max_amount_cents=500_000),
        make_rules("gamma", "gamma_std", rate="9", fee="8"),
    ]
    return [replace(p, sponsored=p.product_key in sponsored) for p in products]


PARTNERS = [
    PartnerInfo(uuid.uuid5(uuid.NAMESPACE_URL, f"partner:{key}"), key, f"{key.title()} Lending")
    for key in ("alpha", "beta", "gamma")
]


class FakeCatalog:
    def __init__(self, products: Sequence[ProductRules]) -> None:
        self._products = list(products)

    async def current_products(self) -> list[ProductRules]:
        return list(self._products)

    async def partners(self) -> list[PartnerInfo]:
        return list(PARTNERS)

    async def catalog_version(self) -> str:
        return "0123456789ab"


PASSAGES = (
    "A late fee applies to a payment more than ten days late. Details are in the fees document.",
    "The loan can be repaid early at any time. There is no charge for doing so.",
)


class FakePassages:
    """Two passages for every product version."""

    async def for_offer(self, product_version_id: uuid.UUID) -> RetrievalResult:
        hits = [
            ChunkHit(
                chunk_id=uuid.uuid5(product_version_id, f"chunk:{index}"),
                product_version_id=product_version_id,
                document_title="Document",
                heading="",
                content=text,
                score=Decimal(0),
            )
            for index, text in enumerate(PASSAGES, start=1)
        ]
        return RetrievalResult(hits=hits, degraded=None)


class RecordingModel:
    """The fake responders, with optional faults and replaced answers; keeps every request."""

    def __init__(
        self,
        faults: dict[LLMPurpose, FakeFault] | None = None,
        judge: Callable[[StructuredRequest], Mapping[str, Any]] = judge_responder,
    ) -> None:
        self.requests: list[StructuredRequest] = []
        self._inner = FakeLLMProvider({"explain": explain_responder, "judge": judge}, faults or {})

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.requests.append(request)
        return await self._inner.generate(request)

    def count(self, purpose: str) -> int:
        return sum(1 for r in self.requests if r.purpose == purpose)


def unsupported(request: StructuredRequest) -> Mapping[str, Any]:
    """A judge that finds every claim unsupported."""
    return {
        "verdicts": [
            {"claim": b.label.split()[1], "verdict": "unsupported", "conflicting_passage": None}
            for b in request.untrusted
            if b.label.startswith("claim")
        ]
    }


class FixedIntents:
    def __init__(self, resolution: IntentResolution) -> None:
        self._resolution = resolution

    async def resolve(self, run_id: uuid.UUID) -> IntentResolution:
        return self._resolution


def posted(intent: Intent) -> IntentResolution:
    return IntentResolution("posted", IntentDraft.from_plain(intent_to_plain(intent)))


def quoted_terms(rules: ProductRules, intent: Intent) -> PartnerTerms:
    return PartnerTerms(
        rules.product_key,
        rules.version,
        "quoted",
        rules.rate_min,
        rules.fee_pct_min,
        quote_term(rules, intent.preferred_term_months),
    )


Script = Callable[[str, Sequence[ProductRules], Intent], Any]


class FakeGateway:
    """Quotes every product at its published rate unless a partner is scripted otherwise."""

    def __init__(self, scripted: Mapping[str, Script] | None = None) -> None:
        self._scripted = dict(scripted or {})
        self.calls: list[tuple[str, list[str], float, str]] = []

    async def request_quotes(
        self,
        partner_key: str,
        products: Sequence[ProductRules],
        intent: Intent,
        *,
        request_id: str,
        deadline: float,
    ) -> PartnerResult:
        self.calls.append((partner_key, [p.product_key for p in products], deadline, request_id))
        script = self._scripted.get(partner_key)
        if script is not None:
            outcome = script(partner_key, products, intent)
            if asyncio.iscoroutine(outcome):
                outcome = await outcome
            return outcome  # type: ignore[no-any-return]
        return PartnerQuoted([quoted_terms(p, intent) for p in products], latency_ms=10, attempts=1)


def failing(reason: str = "timeout") -> Script:
    return lambda *_: PartnerFailed(reason, 100, 1)  # type: ignore[arg-type]


class Harness:
    def __init__(
        self,
        *,
        products: Sequence[ProductRules] | None = None,
        intent: Intent = INTENT,
        resolution: IntentResolution | None = None,
        gateway: FakeGateway | None = None,
        model: RecordingModel | None = None,
    ) -> None:
        self.clock = ManualClock()
        self.model = model or RecordingModel()
        self.repository = InMemoryRunRepository(self.clock)
        self.gateway = gateway or FakeGateway()
        pipeline = MatchingPipeline(
            intents=FixedIntents(resolution or posted(intent)),
            catalog=FakeCatalog(products if products is not None else catalog_products()),
            gateway=self.gateway,
            partner_deadline_s=DEADLINE_S,
            explainer=Explainer(
                self.model, FakePassages(), model="draft-model", judge_model="judge-model"
            ),
        )
        self.orchestrator = RunOrchestrator(
            repository=self.repository,
            bus=RecordingBus(),
            clock=self.clock,
            pipeline=pipeline,
            instance_id="api-test",
        )

    async def run(self) -> uuid.UUID:
        created = await self.repository.create_run(SESSION, "key-00001", "h" * 64)
        await self.orchestrator.execute(created.run.run_id)
        return created.run.run_id

    def data_of(self, run_id: uuid.UUID, event_type: str) -> list[dict[str, Any]]:
        return [dict(e.data) for e in self.repository.events_of(run_id) if e.type == event_type]


async def test_happy_path_event_order_and_persisted_records() -> None:
    harness = Harness()
    run_id = await harness.run()
    events = harness.repository.events_of(run_id)
    types = [e.type for e in events]
    assert types[:5] == [
        "run.status",
        "run.status",
        "intent.parsed",
        "run.status",
        "partners.contacted",
    ]
    assert sorted(types[5:8]) == ["partner.responded"] * 3
    assert types[8:] == [
        "run.status",
        "offers.ranked",
        "run.status",
        "run.status",
        "explanation.verified",
        "explanation.verified",
        "explanation.verified",
        "run.completed",
    ]
    statuses = [e.data["status"] for e in events if e.type == "run.status"]
    assert statuses == ["RECEIVED", "PARSING", "QUOTING", "RANKING", "EXPLAINING", "VERIFYING"]
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED
    assert harness.repository.degraded_reasons_of(run_id) == ()
    assert harness.data_of(run_id, "run.completed") == [
        {"status": "COMPLETED", "degraded_reasons": []}
    ]
    contacted = harness.data_of(run_id, "partners.contacted")[0]["partners"]
    assert contacted == [
        {"partner_key": "alpha", "display_name": "Alpha Lending"},
        {"partner_key": "beta", "display_name": "Beta Lending"},
        {"partner_key": "gamma", "display_name": "Gamma Lending"},
    ]

    records = harness.repository.records_of(run_id)
    parsing = records[0]
    assert parsing.catalog_version == "0123456789ab"
    assert parsing.intent == INTENT
    exclusions = {r.product_version_id: r.reason_codes for r in records[1].exclusions}
    assert sorted(exclusions.values()) == [("amount",), ("state",)]
    calls = [call for r in records for call in r.partner_calls]
    assert sorted(c.partner_id for c in calls) == sorted(p.partner_id for p in PARTNERS)
    assert {c.outcome for c in calls} == {"responded"}
    quotes = [q for r in records for q in r.quotes]
    rankings = [r for rec in records for r in rec.rankings]
    assert len(quotes) == 4
    assert sorted(r.rank for r in rankings) == [1, 2, 3, 4]
    assert {r.ranker_version for r in rankings} == {"ranker.v1"}


async def test_intent_parsed_carries_server_written_chips() -> None:
    harness = Harness()
    run_id = await harness.run()
    fields = harness.data_of(run_id, "intent.parsed")[0]["fields"]
    assert {c["field"]: c["value"] for c in fields}["credit_band"] == "Fair credit"
    assert {c["field"]: c["value"] for c in fields}["amount"] == "$8,000"


async def test_every_figure_comes_from_loan_math_on_the_validated_terms() -> None:
    harness = Harness()
    run_id = await harness.run()
    offers = harness.data_of(run_id, "offers.ranked")[0]["offers"]
    assert [o["rank"] for o in offers] == [1, 2, 3]
    by_partner: dict[str, ProductRules] = {p.product_key: p for p in catalog_products()}
    records = [q for r in harness.repository.records_of(run_id) for q in r.quotes]
    quote_by_id = {str(q.quote_id): q for q in records}
    for offer in offers:
        quote = quote_by_id[offer["quote_id"]]
        rules = next(
            p for p in by_partner.values() if p.product_version_id == quote.product_version_id
        )
        expected = price_loan(
            INTENT.amount_cents, rules.rate_min, rules.fee_pct_min, quote_term(rules, None)
        )
        assert quote.figures == expected
        assert offer["monthly_payment_cents"] == expected.monthly_payment_cents
        assert offer["total_cost_cents"] == expected.total_cost_cents
        assert offer["net_received_cents"] == expected.net_received_cents
        assert Decimal(offer["apr"]) == expected.apr
        assert offer["term_months"] == expected.term_months
        assert offer["partner_key"] == rules.partner_key
        assert offer["partner_display_name"] == f"{rules.partner_key.title()} Lending"
        assert set(offer["score_components"]) == {"cost", "certainty"}
    # The cheapest of the four is not shown last: the order is the ranker's.
    totals = [o["total_cost_cents"] for o in offers]
    assert totals == sorted(totals)
    assert quote.raw == {
        "product_key": rules.product_key,
        "version": 1,
        "decision": "quoted",
        "interest_rate": str(rules.rate_min),
        "fee_pct": str(rules.fee_pct_min),
        "term_months": 36,
    }


async def test_ranking_preferences_come_from_the_intent() -> None:
    intent = replace(INTENT, max_monthly_payment_cents=20_000, preferred_term_months=48)
    harness = Harness(intent=intent)
    run_id = await harness.run()
    offers = harness.data_of(run_id, "offers.ranked")[0]["offers"]
    assert set(offers[0]["score_components"]) == {"cost", "affordability", "term_fit", "certainty"}
    assert {o["term_months"] for o in offers} == {48}


async def test_declined_terms_are_dropped_quietly() -> None:
    def decline_prime(_: str, products: Sequence[ProductRules], intent: Intent) -> PartnerResult:
        terms = [
            PartnerTerms(p.product_key, p.version, "declined", None, None, None)
            if p.product_key == "alpha_prime"
            else quoted_terms(p, intent)
            for p in products
        ]
        return PartnerQuoted(terms, 10, 1)

    harness = Harness(gateway=FakeGateway({"alpha": decline_prime}))
    run_id = await harness.run()
    offers = harness.data_of(run_id, "offers.ranked")[0]["offers"]
    assert len(offers) == 3
    quotes = [q for r in harness.repository.records_of(run_id) for q in r.quotes]
    assert len(quotes) == 3
    declined = next(p for p in catalog_products() if p.product_key == "alpha_prime")
    assert declined.product_version_id not in {q.product_version_id for q in quotes}
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED


async def test_only_the_top_three_offers_are_shown() -> None:
    harness = Harness()
    run_id = await harness.run()
    assert len(harness.data_of(run_id, "offers.ranked")[0]["offers"]) == 3
    rankings = [r for rec in harness.repository.records_of(run_id) for r in rec.rankings]
    assert len(rankings) == 4


async def test_one_failed_partner_gives_partial_results_and_a_degraded_run() -> None:
    harness = Harness(gateway=FakeGateway({"beta": failing("timeout")}))
    run_id = await harness.run()
    failed = harness.data_of(run_id, "partner.failed")
    assert failed == [
        {"partner_key": "beta", "display_name": "Beta Lending", "reason_code": "timeout"}
    ]
    assert len(harness.data_of(run_id, "partner.responded")) == 2
    assert len(harness.data_of(run_id, "offers.ranked")[0]["offers"]) == 3
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    assert harness.repository.degraded_reasons_of(run_id) == ("partner_unavailable",)
    assert harness.data_of(run_id, "run.completed") == [
        {"status": "COMPLETED_DEGRADED", "degraded_reasons": ["partner_unavailable"]}
    ]
    calls = [c for r in harness.repository.records_of(run_id) for c in r.partner_calls]
    beta = next(c for c in calls if c.error_code is not None)
    assert (beta.outcome, beta.error_code, beta.latency_ms, beta.attempts) == (
        "timeout",
        "timeout",
        100,
        1,
    )


@pytest.mark.parametrize("reason", ["timeout", "unavailable", "malformed_response", "circuit_open"])
async def test_a_failure_reason_is_reported_as_the_gateway_gave_it(reason: str) -> None:
    harness = Harness(gateway=FakeGateway({"alpha": failing(reason)}))
    run_id = await harness.run()
    assert harness.data_of(run_id, "partner.failed")[0]["reason_code"] == reason


async def test_a_malformed_partner_contributes_no_offer() -> None:
    harness = Harness(gateway=FakeGateway({"gamma": failing("malformed_response")}))
    run_id = await harness.run()
    quotes = [q for r in harness.repository.records_of(run_id) for q in r.quotes]
    assert {q.product_version_id for q in quotes}.isdisjoint(
        {p.product_version_id for p in catalog_products() if p.partner_key == "gamma"}
    )
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED


async def test_all_partners_down_fails_the_run_as_retryable() -> None:
    harness = Harness(
        gateway=FakeGateway(
            {
                "alpha": failing("unavailable"),
                "beta": failing("timeout"),
                "gamma": failing("circuit_open"),
            }
        )
    )
    run_id = await harness.run()
    assert harness.repository.status_of(run_id) is RunStatus.FAILED
    assert harness.repository.error_code_of(run_id) == "partners_unavailable"
    assert harness.data_of(run_id, "run.failed") == [
        {"code": "partners_unavailable", "retryable": True}
    ]
    assert len(harness.data_of(run_id, "partner.failed")) == 3
    assert harness.data_of(run_id, "offers.ranked") == []
    assert harness.data_of(run_id, "run.completed") == []


async def test_no_eligible_product_completes_with_reasons_and_calls_nobody() -> None:
    harness = Harness(intent=replace(INTENT, state="AK"))
    run_id = await harness.run()
    assert harness.gateway.calls == []
    types = [e.type for e in harness.repository.events_of(run_id)]
    assert types == [
        "run.status",
        "run.status",
        "intent.parsed",
        "run.status",
        "partners.contacted",
        "run.completed",
    ]
    assert harness.data_of(run_id, "partners.contacted") == [{"partners": []}]
    completed = harness.data_of(run_id, "run.completed")[0]
    assert completed["status"] == "COMPLETED"
    assert completed["degraded_reasons"] == []
    counts = {c["reason_code"]: c["count"] for c in completed["no_match"]["reason_counts"]}
    assert counts == {"state": 6, "amount": 1}
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED
    exclusions = [e for r in harness.repository.records_of(run_id) for e in r.exclusions]
    assert len(exclusions) == 6


async def test_no_match_reason_counts_are_ordered_by_count_then_code() -> None:
    harness = Harness(intent=replace(INTENT, state="AK"))
    run_id = await harness.run()
    counts = harness.data_of(run_id, "run.completed")[0]["no_match"]["reason_counts"]
    assert counts == [
        {"reason_code": "state", "count": 6},
        {"reason_code": "amount", "count": 1},
    ]


async def test_every_eligible_product_declined_is_a_completed_no_match() -> None:
    def decline_all(_: str, products: Sequence[ProductRules], __: Intent) -> PartnerResult:
        return PartnerQuoted(
            [
                PartnerTerms(p.product_key, p.version, "declined", None, None, None)
                for p in products
            ],
            10,
            1,
        )

    harness = Harness(
        gateway=FakeGateway({"alpha": decline_all, "beta": decline_all, "gamma": decline_all})
    )
    run_id = await harness.run()
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED
    completed = harness.data_of(run_id, "run.completed")[0]
    assert completed["no_match"] is not None
    assert harness.data_of(run_id, "offers.ranked") == []


async def test_no_match_with_a_failed_partner_is_still_degraded() -> None:
    def decline_all(_: str, products: Sequence[ProductRules], __: Intent) -> PartnerResult:
        return PartnerQuoted(
            [
                PartnerTerms(p.product_key, p.version, "declined", None, None, None)
                for p in products
            ],
            10,
            1,
        )

    harness = Harness(
        gateway=FakeGateway(
            {"alpha": decline_all, "beta": failing("timeout"), "gamma": decline_all}
        )
    )
    run_id = await harness.run()
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    completed = harness.data_of(run_id, "run.completed")[0]
    assert completed["degraded_reasons"] == ["partner_unavailable"]
    assert "no_match" in completed


async def test_sponsorship_does_not_change_the_order() -> None:
    plain = Harness(products=catalog_products())
    boosted = Harness(products=catalog_products(sponsored=frozenset({"beta_flex", "alpha_prime"})))
    plain_offers = await _offers(plain)
    boosted_offers = await _offers(boosted)

    def shape(offers: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [(o["rank"], o["partner_key"], o["total_cost_cents"]) for o in offers]

    assert shape(plain_offers) == shape(boosted_offers)
    assert {o["sponsored"] for o in plain_offers} == {False}
    assert any(o["sponsored"] for o in boosted_offers)


async def _offers(harness: Harness) -> list[dict[str, Any]]:
    run_id = await harness.run()
    return harness.data_of(run_id, "offers.ranked")[0]["offers"]  # type: ignore[no-any-return]


async def test_partner_events_follow_completion_order() -> None:
    release: dict[str, asyncio.Event] = {k: asyncio.Event() for k in ("alpha", "beta", "gamma")}

    def gated(key: str) -> Script:
        async def script(_: str, products: Sequence[ProductRules], intent: Intent) -> PartnerResult:
            await release[key].wait()
            return PartnerQuoted([quoted_terms(p, intent) for p in products], 10, 1)

        return script

    harness = Harness(gateway=FakeGateway({k: gated(k) for k in release}))
    task = asyncio.create_task(harness.run())
    await settle()
    for key in ("gamma", "alpha", "beta"):
        release[key].set()
        await settle()
    run_id = await task
    order = [d["partner_key"] for d in harness.data_of(run_id, "partner.responded")]
    assert order == ["gamma", "alpha", "beta"]


async def test_each_partner_is_called_once_with_its_eligible_products_and_the_deadline() -> None:
    harness = Harness()
    await harness.run()
    by_partner = {key: (products, deadline) for key, products, deadline, _ in harness.gateway.calls}
    assert by_partner == {
        "alpha": (["alpha_basic", "alpha_prime"], DEADLINE_S),
        "beta": (["beta_flex"], DEADLINE_S),
        "gamma": (["gamma_std"], DEADLINE_S),
    }
    assert len({request_id for *_, request_id in harness.gateway.calls}) <= 3


async def test_a_gateway_that_raises_counts_as_an_unavailable_partner() -> None:
    def explode(*_: Any) -> PartnerResult:
        raise RuntimeError("private text 123-45-6789")

    harness = Harness(gateway=FakeGateway({"beta": explode}))
    run_id = await harness.run()
    failed = harness.data_of(run_id, "partner.failed")
    assert failed[0]["reason_code"] == "unavailable"
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED


async def test_cancelling_the_run_cancels_the_calls_in_flight() -> None:
    started = asyncio.Event()
    cancelled: list[str] = []

    def hang(key: str) -> Script:
        async def script(*_: Any) -> PartnerResult:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(key)
                raise
            raise AssertionError("unreachable")

        return script

    harness = Harness(gateway=FakeGateway({k: hang(k) for k in ("alpha", "beta", "gamma")}))
    task = asyncio.create_task(harness.run())
    await started.wait()
    await settle()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sorted(cancelled) == ["alpha", "beta", "gamma"]


async def test_the_intent_source_is_logged_without_the_intent(log_capture: LogCapture) -> None:
    resolution = IntentResolution(
        "extracted", IntentDraft.from_plain(intent_to_plain(INTENT)), dropped=2
    )
    harness = Harness(resolution=resolution)
    await harness.run()
    records = [r for r in log_capture.records if r.get("event") == "intent.resolved"]
    assert len(records) == 1
    assert records[0]["intent_source"] == "extracted"
    assert records[0]["dropped_fields"] == 2
    assert "800000" not in log_capture.text


async def test_a_draft_missing_a_field_stops_in_needs_input_with_one_question() -> None:
    draft = replace(IntentDraft.from_plain(intent_to_plain(INTENT)), state=None)
    harness = Harness(resolution=IntentResolution("extracted", draft))
    run_id = await harness.run()

    assert harness.repository.status_of(run_id) is RunStatus.NEEDS_INPUT
    assert harness.repository.types_of(run_id) == [
        "run.status",
        "run.status",
        "intent.parsed",
        "run.status",
        "input.requested",
    ]
    statuses = [
        e.data["status"] for e in harness.repository.events_of(run_id) if e.type == "run.status"
    ]
    assert statuses == ["RECEIVED", "PARSING", "NEEDS_INPUT"]
    chips = harness.data_of(run_id, "intent.parsed")[0]["fields"]
    assert [c["field"] for c in chips] == [
        "amount",
        "purpose",
        "annual_income",
        "credit_band",
        "employment",
    ]
    assert harness.data_of(run_id, "input.requested") == [
        {
            "questions": [
                {
                    "field": "state",
                    "prompt": "Which state do you live in?",
                    "kind": "state",
                    "choices": [],
                }
            ]
        }
    ]
    assert harness.repository.partial_intent_of(run_id) == draft
    assert harness.repository.lease_owner_of(run_id) is None
    assert harness.gateway.calls == []
    assert harness.repository.records_of(run_id)[-1].intent is None


async def test_a_run_with_nothing_read_asks_every_question_and_keeps_the_reason() -> None:
    resolution = IntentResolution("guided", IntentDraft(), degraded_reasons=("model_unavailable",))
    harness = Harness(resolution=resolution)
    run_id = await harness.run()

    assert harness.repository.status_of(run_id) is RunStatus.NEEDS_INPUT
    assert harness.repository.degraded_reasons_of(run_id) == ("model_unavailable",)
    assert "intent.parsed" not in harness.repository.types_of(run_id)
    questions = harness.data_of(run_id, "input.requested")[0]["questions"]
    assert [q["field"] for q in questions] == [
        "amount",
        "purpose",
        "credit_band",
        "annual_income",
        "employment",
        "state",
    ]
    assert [c["value"] for c in questions[1]["choices"]] == [p.value for p in Purpose]
    assert harness.gateway.calls == []


async def test_a_term_that_cannot_be_priced_is_dropped_not_fatal() -> None:
    def all_fee(_: str, products: Sequence[ProductRules], intent: Intent) -> PartnerResult:
        terms = [
            replace(quoted_terms(p, intent), fee_pct=Decimal(100))
            if p.product_key == "alpha_prime"
            else quoted_terms(p, intent)
            for p in products
        ]
        return PartnerQuoted(terms, 10, 1)

    harness = Harness(gateway=FakeGateway({"alpha": all_fee}))
    run_id = await harness.run()
    quotes = [q for r in harness.repository.records_of(run_id) for q in r.quotes]
    assert len(quotes) == 3
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED


async def resume_in_parsing(harness: Harness, draft: IntentDraft) -> uuid.UUID:
    """A run that waited for answers and was given them: in PARSING with nothing running."""
    repository = harness.repository
    run_id = (await repository.create_run(SESSION, "key-00002", "h" * 64)).run.run_id
    for current, target in (
        (RunStatus.RECEIVED, RunStatus.PARSING),
        (RunStatus.PARSING, RunStatus.NEEDS_INPUT),
        (RunStatus.NEEDS_INPUT, RunStatus.PARSING),
    ):
        event = NewEvent("run.status", {"status": target.value})
        await repository.apply(run_id, current, target, [event])
    await harness.orchestrator.execute(run_id)
    return run_id


def answered(draft: IntentDraft, reasons: tuple[str, ...] = ()) -> IntentResolution:
    return IntentResolution("answered", draft, degraded_reasons=reasons)


async def test_a_resumed_run_continues_from_parsing_without_parsing_twice() -> None:
    harness = Harness(resolution=answered(IntentDraft.from_plain(intent_to_plain(INTENT))))
    run_id = await resume_in_parsing(harness, IntentDraft())

    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED
    statuses = [
        e.data["status"] for e in harness.repository.events_of(run_id) if e.type == "run.status"
    ]
    assert statuses == [
        "RECEIVED",
        "PARSING",
        "NEEDS_INPUT",
        "PARSING",
        "QUOTING",
        "RANKING",
        "EXPLAINING",
        "VERIFYING",
    ]
    assert harness.repository.records_of(run_id)[0].intent == INTENT
    assert len(harness.data_of(run_id, "offers.ranked")[0]["offers"]) == 3


async def test_a_resumed_run_that_still_lacks_a_field_asks_for_what_remains() -> None:
    draft = replace(IntentDraft.from_plain(intent_to_plain(INTENT)), state=None, purpose=None)
    harness = Harness(resolution=answered(draft, ("model_unavailable",)))
    run_id = await resume_in_parsing(harness, draft)

    assert harness.repository.status_of(run_id) is RunStatus.NEEDS_INPUT
    questions = harness.data_of(run_id, "input.requested")[0]["questions"]
    assert [q["field"] for q in questions] == ["purpose", "state"]
    assert harness.repository.degraded_reasons_of(run_id) == ("model_unavailable",)
    assert harness.gateway.calls == []


async def test_reasons_known_before_the_run_started_matching_are_kept_to_the_end() -> None:
    draft = IntentDraft.from_plain(intent_to_plain(INTENT))
    harness = Harness(resolution=answered(draft, ("model_unavailable",)))
    run_id = await resume_in_parsing(harness, draft)

    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    assert harness.repository.degraded_reasons_of(run_id) == ("model_unavailable",)
    assert harness.data_of(run_id, "run.completed") == [
        {"status": "COMPLETED_DEGRADED", "degraded_reasons": ["model_unavailable"]}
    ]


async def test_a_failed_partner_adds_its_reason_after_the_earlier_ones() -> None:
    draft = IntentDraft.from_plain(intent_to_plain(INTENT))
    harness = Harness(
        resolution=answered(draft, ("model_unavailable",)),
        gateway=FakeGateway({"gamma": failing()}),
    )
    run_id = await resume_in_parsing(harness, draft)

    expected = ["model_unavailable", "partner_unavailable"]
    assert list(harness.repository.degraded_reasons_of(run_id)) == expected
    assert harness.data_of(run_id, "run.completed")[0]["degraded_reasons"] == expected


async def test_a_reason_is_never_listed_twice() -> None:
    draft = IntentDraft.from_plain(intent_to_plain(INTENT))
    harness = Harness(
        resolution=answered(draft, ("partner_unavailable",)),
        gateway=FakeGateway({"gamma": failing()}),
    )
    run_id = await resume_in_parsing(harness, draft)

    assert harness.repository.degraded_reasons_of(run_id) == ("partner_unavailable",)
    assert harness.data_of(run_id, "run.completed")[0]["degraded_reasons"] == [
        "partner_unavailable"
    ]


async def test_a_run_with_no_match_keeps_the_earlier_reasons_too() -> None:
    draft = replace(IntentDraft.from_plain(intent_to_plain(INTENT)), state="AK")
    harness = Harness(resolution=answered(draft, ("model_unavailable",)))
    run_id = await resume_in_parsing(harness, draft)

    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    completed = harness.data_of(run_id, "run.completed")[0]
    assert completed["degraded_reasons"] == ["model_unavailable"]
    assert "no_match" in completed


# -- explanation ----------------------------------------------------------------------------


async def test_the_top_offers_are_explained_in_rank_order_with_their_claims_stored() -> None:
    harness = Harness()
    run_id = await harness.run()

    offers = harness.data_of(run_id, "offers.ranked")[0]["offers"]
    explained = harness.data_of(run_id, "explanation.verified")
    assert [e["quote_id"] for e in explained] == [o["quote_id"] for o in offers]
    for event in explained:
        kinds = [c["kind"] for c in event["claims"]]
        assert kinds == ["fact"] * 8 + ["term", "term", "rationale"]
    assert harness.data_of(run_id, "claim.blocked") == []
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED

    records = harness.repository.records_of(run_id)
    stored = [c for record in records for c in record.claims]
    shown = [c["claim_id"] for e in explained for c in e["claims"]]
    assert [str(c.claim_id) for c in stored if c.verdict == "verified"] == shown
    assert {c.verifier_version for c in stored} == {"verifier.v1"}
    assert [r.prompt_version for r in records if r.prompt_version] == [PROMPT_VERSION]
    assert PROMPT_VERSION == "extract.v1+explain.v1+judge.v1"


async def test_the_rows_and_events_of_an_explanation_arrive_in_one_step() -> None:
    harness = Harness()
    run_id = await harness.run()

    events = harness.repository.events_of(run_id)
    first_explained = next(i for i, e in enumerate(events) if e.type == "explanation.verified")
    assert [e.type for e in events[first_explained:]] == [
        "explanation.verified",
        "explanation.verified",
        "explanation.verified",
        "run.completed",
    ]
    claim_records = [r for r in harness.repository.records_of(run_id) if r.claims]
    assert len(claim_records) == 1


async def test_only_the_top_offers_are_sent_to_be_explained() -> None:
    harness = Harness()
    await harness.run()

    (request,) = [r for r in harness.model.requests if r.purpose == "explain"]
    offer_labels = [b.label for b in request.untrusted if " passage " not in b.label]
    assert offer_labels == ["offer o1", "offer o2", "offer o3"]
    assert harness.model.count("judge") == 3


async def test_no_request_to_the_model_names_a_partner_or_carries_an_identifier() -> None:
    harness = Harness()
    run_id = await harness.run()

    quotes = [q for r in harness.repository.records_of(run_id) for q in r.quotes]
    secrets = [str(q.quote_id) for q in quotes] + [str(q.product_version_id) for q in quotes]
    for request in harness.model.requests:
        sent = "\n".join(
            [request.system, request.instructions, *(b.label + b.text for b in request.untrusted)]
        ).lower()
        assert all(secret not in sent for secret in secrets)
        for word in ("alpha", "beta", "gamma", "lending", "sponsor"):
            assert word not in sent


async def test_a_failed_draft_skips_verifying_and_completes_degraded_with_templates() -> None:
    harness = Harness(model=RecordingModel({"explain": "unavailable"}))
    run_id = await harness.run()

    statuses = [
        e.data["status"] for e in harness.repository.events_of(run_id) if e.type == "run.status"
    ]
    assert statuses == ["RECEIVED", "PARSING", "QUOTING", "RANKING", "EXPLAINING"]
    explained = harness.data_of(run_id, "explanation.verified")
    assert len(explained) == 3
    for event in explained:
        assert [c["kind"] for c in event["claims"]] == ["fact"] * 8 + ["rationale"]
        assert event["claims"][-1]["field_ref"] == "ranking.components"
    assert harness.model.count("judge") == 0
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    assert harness.repository.degraded_reasons_of(run_id) == ("model_unavailable",)
    assert harness.data_of(run_id, "run.completed") == [
        {"status": "COMPLETED_DEGRADED", "degraded_reasons": ["model_unavailable"]}
    ]


async def test_a_judge_that_fails_leaves_the_facts_and_degrades_the_run() -> None:
    harness = Harness(model=RecordingModel({"judge": "unavailable"}))
    run_id = await harness.run()

    for event in harness.data_of(run_id, "explanation.verified"):
        assert [c["kind"] for c in event["claims"]] == ["fact"] * 8 + ["rationale"]
    blocked = harness.data_of(run_id, "claim.blocked")
    assert len(blocked) == 9
    assert {b["reason"] for b in blocked} == {"judge_unavailable"}
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED_DEGRADED
    assert harness.data_of(run_id, "run.completed")[0]["degraded_reasons"] == ["judge_unavailable"]


async def test_a_blocked_claim_is_announced_without_its_text_and_the_run_completes() -> None:
    harness = Harness(model=RecordingModel(judge=unsupported))
    run_id = await harness.run()

    blocked = harness.data_of(run_id, "claim.blocked")
    assert len(blocked) == 6
    for item in blocked:
        assert set(item) == {"quote_id", "kind", "reason"}
        assert (item["kind"], item["reason"]) == ("term", "judge_unsupported")
    shown_text = " ".join(
        c["text"] for e in harness.data_of(run_id, "explanation.verified") for c in e["claims"]
    )
    for passage in PASSAGES:
        assert passage.split(". ")[0] not in shown_text
    assert harness.repository.status_of(run_id) is RunStatus.COMPLETED
    rows = [c for r in harness.repository.records_of(run_id) for c in r.claims]
    assert [c.verdict for c in rows].count("blocked") == 6
    assert all(c.text is None for c in rows if c.verdict == "blocked")
    types = [e.type for e in harness.repository.events_of(run_id)]
    assert types[-1] == "run.completed"
    assert types[-7:-1] == ["claim.blocked"] * 6


async def test_the_degraded_reasons_of_the_run_come_before_the_explainers() -> None:
    harness = Harness(
        gateway=FakeGateway({"beta": failing("timeout")}),
        model=RecordingModel({"judge": "unavailable"}),
    )
    run_id = await harness.run()

    assert harness.repository.degraded_reasons_of(run_id) == (
        "partner_unavailable",
        "judge_unavailable",
    )
    assert harness.data_of(run_id, "run.completed")[0]["degraded_reasons"] == [
        "partner_unavailable",
        "judge_unavailable",
    ]


async def test_a_run_with_no_offers_is_never_explained() -> None:
    harness = Harness(intent=replace(INTENT, state="AK"))
    run_id = await harness.run()

    assert harness.model.requests == []
    statuses = [
        e.data["status"] for e in harness.repository.events_of(run_id) if e.type == "run.status"
    ]
    assert statuses == ["RECEIVED", "PARSING", "QUOTING"]
    assert not [r for r in harness.repository.records_of(run_id) if r.prompt_version]


async def test_the_explanation_log_has_counts_and_no_text(log_capture: LogCapture) -> None:
    harness = Harness()
    await harness.run()

    (done,) = [r for r in log_capture.records if r.get("event") == "explanation.done"]
    assert done["offers"] == 3
    assert done["judge_calls"] == 3
    assert PASSAGES[0] not in log_capture.text
