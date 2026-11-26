"""A scripted pipeline that produces demo data: six invented lenders and three offers.

Every figure here is synthetic. The offers are internally consistent with the
loan math (payment rounded half up to the cent, fee deducted from proceeds,
total cost = payment x term - net received, APR solved by bisection), and the
constants below were computed once from the stated rate, fee and term.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from proofmatch.application.orchestrator import status_event
from proofmatch.application.ports import Clock, NewEvent, RunContext
from proofmatch.domain.run_state import RunStatus

__all__ = [
    "DEMO_OFFERS",
    "DEMO_PARTNERS",
    "DEMO_PRINCIPAL_CENTS",
    "DemoOffer",
    "DemoPartner",
    "FakeMatchPipeline",
]

DEMO_PRINCIPAL_CENTS = 800_000


@dataclass(frozen=True, slots=True)
class DemoPartner:
    partner_key: str
    display_name: str
    latency_ms: int
    fails: bool = False


DEMO_PARTNERS: tuple[DemoPartner, ...] = (
    DemoPartner("demo-a", "Demo lender A", 150),
    DemoPartner("demo-b", "Demo lender B", 300),
    DemoPartner("demo-c", "Demo lender C", 420),
    DemoPartner("demo-d", "Demo lender D", 600),
    DemoPartner("demo-e", "Demo lender E", 900),
    DemoPartner("demo-f", "Demo lender F", 900, fails=True),
)

_DISPLAY_NAMES = {partner.partner_key: partner.display_name for partner in DEMO_PARTNERS}


@dataclass(frozen=True, slots=True)
class DemoOffer:
    """One demo offer on the demo principal, with its inputs and its results."""

    rank: int
    partner_key: str
    rate_percent: Decimal
    fee_cents: int
    term_months: int
    monthly_payment_cents: int
    net_received_cents: int
    total_cost_cents: int
    apr: Decimal
    match_status: str

    @property
    def quote_id(self) -> str:
        return f"{self.partner_key}-demo-quote"

    def summary(self) -> dict[str, Any]:
        """The offer as the ``offers.ranked`` event carries it."""
        return {
            "quote_id": self.quote_id,
            "rank": self.rank,
            "partner_key": self.partner_key,
            "partner_display_name": _DISPLAY_NAMES[self.partner_key],
            "monthly_payment_cents": self.monthly_payment_cents,
            "total_cost_cents": self.total_cost_cents,
            "net_received_cents": self.net_received_cents,
            "apr": str(self.apr),
            "term_months": self.term_months,
            "match_status": self.match_status,
            "sponsored": False,
        }


#: Ranked by total cost of credit, lowest first.
DEMO_OFFERS: tuple[DemoOffer, ...] = (
    DemoOffer(
        rank=1,
        partner_key="demo-b",
        rate_percent=Decimal("12.0"),
        fee_cents=24_000,
        term_months=36,
        monthly_payment_cents=26_571,
        net_received_cents=776_000,
        total_cost_cents=180_556,
        apr=Decimal("14.130"),
        match_status="likely",
    ),
    DemoOffer(
        rank=2,
        partner_key="demo-a",
        rate_percent=Decimal("14.0"),
        fee_cents=0,
        term_months=36,
        monthly_payment_cents=27_342,
        net_received_cents=800_000,
        total_cost_cents=184_312,
        apr=Decimal("14.000"),
        match_status="likely",
    ),
    DemoOffer(
        rank=3,
        partner_key="demo-d",
        rate_percent=Decimal("10.5"),
        fee_cents=40_000,
        term_months=48,
        monthly_payment_cents=20_483,
        net_received_cents=760_000,
        total_cost_cents=223_184,
        apr=Decimal("13.249"),
        match_status="possible",
    ),
)

_INTENT_CHIPS = [
    {"field": "amount", "label": "Amount", "value": "$8,000"},
    {"field": "purpose", "label": "Purpose", "value": "Debt consolidation"},
    {"field": "annual_income", "label": "Income", "value": "$48,000 per year"},
    {"field": "credit_band", "label": "Credit", "value": "Fair"},
    {"field": "state", "label": "State", "value": "TX"},
]


class FakeMatchPipeline:
    """Walks a run through every stage with fixed demo data.

    ``latency_scale`` multiplies the partner latencies: 1.0 in development,
    0 in tests.
    """

    def __init__(self, *, clock: Clock, latency_scale: float) -> None:
        self._clock = clock
        self._latency_scale = latency_scale

    async def run(self, ctx: RunContext) -> None:
        await ctx.advance(
            RunStatus.PARSING,
            [status_event(RunStatus.PARSING), NewEvent("intent.parsed", {"fields": _INTENT_CHIPS})],
        )
        await ctx.advance(RunStatus.QUOTING, [status_event(RunStatus.QUOTING)])

        elapsed_ms = 0
        for partner in sorted(DEMO_PARTNERS, key=lambda p: p.latency_ms):
            await self._clock.sleep((partner.latency_ms - elapsed_ms) / 1000 * self._latency_scale)
            elapsed_ms = partner.latency_ms
            await ctx.append([self._partner_event(partner)])

        await ctx.advance(
            RunStatus.RANKING,
            [
                status_event(RunStatus.RANKING),
                NewEvent("offers.ranked", {"offers": [offer.summary() for offer in DEMO_OFFERS]}),
            ],
        )
        reasons = ["partner_unavailable"]
        await ctx.advance(
            RunStatus.COMPLETED_DEGRADED,
            [
                NewEvent(
                    "run.completed",
                    {"status": RunStatus.COMPLETED_DEGRADED.value, "degraded_reasons": reasons},
                )
            ],
            degraded_reasons=reasons,
        )

    @staticmethod
    def _partner_event(partner: DemoPartner) -> NewEvent:
        if partner.fails:
            return NewEvent(
                "partner.failed",
                {
                    "partner_key": partner.partner_key,
                    "display_name": partner.display_name,
                    "reason_code": "timeout",
                },
            )
        return NewEvent(
            "partner.responded",
            {
                "partner_key": partner.partner_key,
                "display_name": partner.display_name,
                "latency_ms": partner.latency_ms,
            },
        )
