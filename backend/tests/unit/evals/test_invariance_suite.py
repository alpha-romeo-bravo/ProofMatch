"""The ranking invariance suite: sponsorship must never move a quote."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from uuid import UUID

from proofmatch.domain.catalog import ProductRules
from proofmatch.domain.ranker import RankableQuote, RankingPreferences
from proofmatch.seed.generator import generate_catalog
from proofmatch_evals.cli import RunRequest
from proofmatch_evals.report import MetricRow, Section
from proofmatch_evals.suites import invariance
from proofmatch_evals.suites.invariance import ScenarioQuote


def _rows(section: Section) -> dict[str, MetricRow]:
    return {row.name: row for row in section.rows}


def _rules() -> list[ProductRules]:
    return [product.rules for product in generate_catalog().products]


def _sponsored_first(quotes: Sequence[ScenarioQuote], prefs: RankingPreferences) -> list[UUID]:
    """A ranker that gives sponsored quotes a head start: the thing the suite exists to catch."""
    plain = invariance.rank_by_production_ranker(quotes, prefs)
    by_id = {quote.rankable.quote_id: quote.sponsored for quote in quotes}
    return sorted(plain, key=lambda quote_id: not by_id[quote_id])


def test_there_are_at_least_ten_distinct_scenarios() -> None:
    names = [scenario.name for scenario in invariance.SCENARIOS]

    assert len(names) >= 10
    assert len(set(names)) == len(names)


def test_every_scenario_has_several_quotes_to_order_and_some_that_are_sponsored() -> None:
    products = _rules()

    for scenario in invariance.SCENARIOS:
        quotes = invariance.build_quotes(scenario, products)
        assert len(quotes) >= 3, scenario.name
    sponsored = {
        quote.sponsored
        for scenario in invariance.SCENARIOS
        for quote in invariance.build_quotes(scenario, products)
    }
    assert sponsored == {True, False}


def test_quotes_carry_the_ranker_view_and_the_sponsorship_apart() -> None:
    products = _rules()

    quote = invariance.build_quotes(invariance.SCENARIOS[0], products)[0]

    assert isinstance(quote.rankable, RankableQuote)
    assert isinstance(quote.rankable.apr, Decimal)
    assert isinstance(quote.sponsored, bool)


def test_changing_sponsorship_does_not_change_what_the_production_ranker_produces() -> None:
    result = invariance.check_order_unchanged(
        invariance.SCENARIOS, _rules(), invariance.rank_by_production_ranker
    )

    assert result.unchanged == result.trials
    assert result.trials == 3 * len(invariance.SCENARIOS)
    assert result.changed == []


def test_a_ranker_that_favours_sponsored_quotes_is_caught() -> None:
    result = invariance.check_order_unchanged(invariance.SCENARIOS, _rules(), _sponsored_first)

    assert result.unchanged < result.trials
    assert result.changed
    assert all("order changed" in line for line in result.changed)


def test_the_structural_check_passes_for_the_ranker_input_type() -> None:
    assert invariance.forbidden_fields(RankableQuote) == []


def test_the_structural_check_names_a_forbidden_field() -> None:
    @dataclass(frozen=True)
    class Leaky:
        quote_id: UUID
        sponsored: bool
        partner_name: str
        zip_code: str
        total_cost_cents: int

    assert invariance.forbidden_fields(Leaky) == ["sponsored", "partner_name", "zip_code"]


def test_the_section_reports_a_rate_and_a_structural_note() -> None:
    section = invariance.measure(invariance.rank_by_production_ranker)

    row = _rows(section)["order unchanged when sponsorship changes"].rate
    assert (row.k, row.n) == (row.n, 3 * len(invariance.SCENARIOS))
    assert section.failures == []
    assert any("RankableQuote" in note and "no field" in note for note in section.notes)
    assert section.datasets == []
    assert section.unreviewed is False


def test_a_changed_order_fails_the_run() -> None:
    section = invariance.measure(_sponsored_first)

    assert section.failures
    row = _rows(section)["order unchanged when sponsorship changes"].rate
    assert row.k < row.n


def test_run_uses_the_production_ranker() -> None:
    request = RunRequest(
        mode="offline", planned_calls=None, datasets_dir=Path(), cassettes_dir=Path()
    )

    section = invariance.run(request)

    assert section.failures == []


def test_the_row_has_the_direction_the_table_gives_it() -> None:
    from tests.unit.evals import directions

    directions.check("invariance", invariance.measure(invariance.rank_by_production_ranker))
