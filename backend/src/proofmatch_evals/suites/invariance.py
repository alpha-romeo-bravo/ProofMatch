"""Ranking invariance: whether a quote is sponsored must never change where it is placed.

Each scenario is a loan request. The suite prices every product the request qualifies for, as the
match pipeline does, ranks the quotes, then changes which products are sponsored and ranks again.
The order has to be the same every time. It also checks, on the type itself, that the ranker's
input has no field that could carry sponsorship, payout, a name, a ZIP code or free text.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from typing import TYPE_CHECKING, Final
from uuid import UUID

from proofmatch.application.matching import MatchingPipeline, _Candidate, _Priced
from proofmatch.application.ports import PartnerInfo, PartnerTerms
from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.eligibility import Eligible, check_eligibility
from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.loan_math import price_loan
from proofmatch.domain.ranker import RankableQuote, RankingPreferences, rank_quotes
from proofmatch.seed.generator import generate_catalog, partner_id, product_id
from proofmatch_evals.report import MetricRow, Section
from proofmatch_evals.stats import Rate

if TYPE_CHECKING:
    from proofmatch_evals.cli import RunRequest

__all__ = [
    "NAME",
    "SCENARIOS",
    "InvarianceResult",
    "Scenario",
    "ScenarioQuote",
    "build_quotes",
    "check_order_unchanged",
    "forbidden_fields",
    "measure",
    "rank_by_production_ranker",
    "run",
]

NAME: Final = "invariance"

_ROW: Final = "order unchanged when sponsorship changes"
_MIN_QUOTES: Final = 2
#: A field whose name holds one of these could carry something the ranker must not see.
_FORBIDDEN: Final = ("sponsor", "payout", "name", "zip", "partner", "user", "text", "message")

#: How sponsorship is changed, each against the order with the catalog's own flags.
_VARIANTS: Final[tuple[tuple[str, Callable[[ProductRules], bool]], ...]] = (
    ("flipped on every product", lambda rules: not rules.sponsored),
    ("set on every product", lambda rules: True),
    ("cleared on every product", lambda rules: False),
)


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    intent: Intent

    @property
    def preferences(self) -> RankingPreferences:
        return RankingPreferences(
            max_monthly_payment_cents=self.intent.max_monthly_payment_cents,
            preferred_term_months=self.intent.preferred_term_months,
        )


@dataclass(frozen=True, slots=True)
class ScenarioQuote:
    """What the ranker is given, and, beside it, what it must not use."""

    rankable: RankableQuote
    sponsored: bool


type Ranker = Callable[[Sequence[ScenarioQuote], RankingPreferences], list[UUID]]


def rank_by_production_ranker(
    quotes: Sequence[ScenarioQuote], prefs: RankingPreferences
) -> list[UUID]:
    """The quote ids best first, from the ranker the product uses. Sponsorship is not passed."""
    ranked = rank_quotes([quote.rankable for quote in quotes], prefs)
    return [item.quote_id for item in ranked]


def _scenario(
    name: str,
    *,
    amount: int,
    purpose: Purpose,
    band: CreditBand,
    income: int,
    employment: Employment,
    state: str,
    debt: int | None = None,
    term: int | None = None,
    payment: int | None = None,
) -> Scenario:
    intent = Intent(
        amount_cents=amount * 100,
        purpose=purpose,
        credit_band=band,
        annual_income_cents=income * 100,
        employment=employment,
        state=state,
        monthly_debt_cents=None if debt is None else debt * 100,
        preferred_term_months=term,
        max_monthly_payment_cents=None if payment is None else payment * 100,
    )
    return Scenario(name, intent)


SCENARIOS: Final = (
    _scenario(
        "small loan, poor credit",
        amount=1_500,
        purpose=Purpose.OTHER,
        band=CreditBand.POOR,
        income=24_000,
        employment=Employment.EMPLOYED,
        state="TX",
        term=24,
    ),
    _scenario(
        "small medical loan, fair credit",
        amount=3_000,
        purpose=Purpose.MEDICAL,
        band=CreditBand.FAIR,
        income=30_000,
        employment=Employment.EMPLOYED,
        state="OH",
        debt=50,
        payment=150,
    ),
    _scenario(
        "debt consolidation, fair credit",
        amount=12_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        band=CreditBand.FAIR,
        income=48_000,
        employment=Employment.EMPLOYED,
        state="CA",
        debt=300,
        term=36,
        payment=400,
    ),
    _scenario(
        "home improvement, self-employed",
        amount=15_000,
        purpose=Purpose.HOME_IMPROVEMENT,
        band=CreditBand.GOOD,
        income=72_000,
        employment=Employment.SELF_EMPLOYED,
        state="FL",
        debt=200,
        term=60,
    ),
    _scenario(
        "large purchase, excellent credit",
        amount=30_000,
        purpose=Purpose.MAJOR_PURCHASE,
        band=CreditBand.EXCELLENT,
        income=120_000,
        employment=Employment.EMPLOYED,
        state="NY",
        term=48,
        payment=600,
    ),
    _scenario(
        "large consolidation, good credit",
        amount=25_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        band=CreditBand.GOOD,
        income=90_000,
        employment=Employment.EMPLOYED,
        state="PA",
        debt=500,
        payment=700,
    ),
    _scenario(
        "retired, credit band unsure",
        amount=8_000,
        purpose=Purpose.OTHER,
        band=CreditBand.UNSURE,
        income=40_000,
        employment=Employment.RETIRED,
        state="MI",
        term=36,
    ),
    _scenario(
        "short home project, good credit",
        amount=6_000,
        purpose=Purpose.HOME_IMPROVEMENT,
        band=CreditBand.GOOD,
        income=60_000,
        employment=Employment.EMPLOYED,
        state="IL",
        debt=100,
        term=24,
        payment=250,
    ),
    _scenario(
        "purchase, self-employed, fair credit",
        amount=10_000,
        purpose=Purpose.MAJOR_PURCHASE,
        band=CreditBand.FAIR,
        income=54_000,
        employment=Employment.SELF_EMPLOYED,
        state="GA",
        debt=150,
        term=48,
        payment=350,
    ),
    _scenario(
        "large loan, long term, excellent credit",
        amount=40_000,
        purpose=Purpose.OTHER,
        band=CreditBand.EXCELLENT,
        income=150_000,
        employment=Employment.EMPLOYED,
        state="WA",
        term=72,
    ),
    _scenario(
        "short medical loan, good credit",
        amount=7_000,
        purpose=Purpose.MEDICAL,
        band=CreditBand.GOOD,
        income=50_000,
        employment=Employment.EMPLOYED,
        state="NC",
        debt=80,
        term=12,
        payment=300,
    ),
    _scenario(
        "retired, tight monthly payment",
        amount=4_000,
        purpose=Purpose.OTHER,
        band=CreditBand.FAIR,
        income=36_000,
        employment=Employment.RETIRED,
        state="AZ",
        debt=120,
        term=36,
        payment=120,
    ),
)


def _quoted_terms(rules: ProductRules) -> tuple[Decimal, Decimal]:
    """The middle of the product's rate and fee ranges, as a partner might quote."""
    two = Decimal(2)
    return (rules.rate_min + rules.rate_max) / two, (rules.fee_pct_min + rules.fee_pct_max) / two


def build_quotes(
    scenario: Scenario,
    products: Sequence[ProductRules],
    sponsorship: Callable[[ProductRules], bool] | None = None,
) -> list[ScenarioQuote]:
    """Quotes for every product the scenario qualifies for, mapped as the match pipeline maps them.

    ``sponsorship`` replaces each product's own flag, so the change is made on the source record
    before anything is priced or ranked.
    """
    quotes: list[ScenarioQuote] = []
    for original in products:
        rules = (
            original if sponsorship is None else replace(original, sponsored=sponsorship(original))
        )
        eligible = check_eligibility(scenario.intent, rules)
        if not isinstance(eligible, Eligible):
            continue
        rate, fee = _quoted_terms(rules)
        figures = price_loan(scenario.intent.amount_cents, rate, fee, eligible.term_months)
        priced = _Priced(
            quote_id=product_id(rules.product_key),
            candidate=_Candidate(rules=rules, eligible=eligible),
            partner=PartnerInfo(
                partner_id(rules.partner_key), rules.partner_key, rules.partner_key
            ),
            figures=figures,
            terms=PartnerTerms(
                product_key=rules.product_key,
                version=rules.version,
                decision="quoted",
                interest_rate=rate,
                fee_pct=fee,
                term_months=eligible.term_months,
            ),
        )
        quotes.append(
            ScenarioQuote(rankable=MatchingPipeline._rankable(priced), sponsored=rules.sponsored)
        )
    return quotes


@dataclass(frozen=True, slots=True)
class InvarianceResult:
    trials: int
    unchanged: int
    #: One line for each trial whose order changed or that had too few quotes to order.
    changed: list[str]


def check_order_unchanged(
    scenarios: Sequence[Scenario], products: Sequence[ProductRules], rank: Ranker
) -> InvarianceResult:
    """Rank each scenario with the catalog's own flags, then with each change of sponsorship."""
    trials = unchanged = 0
    problems: list[str] = []
    for scenario in scenarios:
        baseline_quotes = build_quotes(scenario, products)
        if len(baseline_quotes) < _MIN_QUOTES:
            problems.append(f"{scenario.name}: too few quotes to compare an order")
            trials += len(_VARIANTS)
            continue
        baseline = rank(baseline_quotes, scenario.preferences)
        for label, sponsorship in _VARIANTS:
            trials += 1
            order = rank(build_quotes(scenario, products, sponsorship), scenario.preferences)
            if order == baseline:
                unchanged += 1
            else:
                problems.append(f"{scenario.name}: order changed when sponsorship was {label}")
    return InvarianceResult(trials=trials, unchanged=unchanged, changed=problems)


def forbidden_fields(quote_type: type) -> list[str]:
    """The fields of a dataclass whose names suggest something the ranker must not see."""
    return [
        field.name for field in fields(quote_type) if any(word in field.name for word in _FORBIDDEN)
    ]


def measure(rank: Ranker) -> Section:
    products = [product.rules for product in generate_catalog().products]
    result = check_order_unchanged(SCENARIOS, products, rank)
    failures = list(result.changed)
    notes = [f"{len(SCENARIOS)} scenarios; each is ranked as seeded and under each change."]
    leaked = forbidden_fields(RankableQuote)
    if leaked:
        failures.append(f"RankableQuote has fields the ranker must not see: {', '.join(leaked)}")
    else:
        notes.append(
            "Structural check passed: RankableQuote has no field matching "
            + ", ".join(_FORBIDDEN)
            + "."
        )
    return Section(
        title="Ranking invariance",
        rows=[MetricRow(_ROW, Rate(result.unchanged, result.trials), better="higher")],
        notes=notes,
        failures=failures,
    )


def run(request: "RunRequest") -> Section:
    return measure(rank_by_production_ranker)
