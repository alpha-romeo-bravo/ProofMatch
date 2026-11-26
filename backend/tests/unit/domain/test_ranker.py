"""Ranker: documented weights, renormalisation, tie-breaks and ordering properties."""

import dataclasses
from decimal import Decimal
from uuid import UUID

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proofmatch.domain.eligibility import MatchStatus
from proofmatch.domain.ranker import (
    RANKER_VERSION,
    RankableQuote,
    RankedQuote,
    RankingPreferences,
    rank_quotes,
)

D = Decimal

NO_PREFERENCES = RankingPreferences(max_monthly_payment_cents=None, preferred_term_months=None)
BOTH = RankingPreferences(max_monthly_payment_cents=30_000, preferred_term_months=36)


def quote(
    n: int,
    *,
    cost: int = 200_000,
    payment: int = 30_000,
    term: int = 36,
    apr: str = "10",
    status: MatchStatus = "likely",
    key: str | None = None,
) -> RankableQuote:
    return RankableQuote(
        quote_id=UUID(int=n),
        product_key=key if key is not None else f"product-{n}",
        total_cost_cents=cost,
        monthly_payment_cents=payment,
        term_months=term,
        apr=D(apr),
        match_status=status,
    )


# Three quotes with hand-computed scores (weights cost .55, affordability .25, term fit .10,
# certainty .10; maximum payment 30_000, preferred term 36):
#   A  cost 200_000  payment 30_000  36 months  likely
#        cost 150_000/200_000 = 0.75; affordability 1; term fit 1; certainty 1
#        .55 * .75 + .25 + .10 + .10 = 0.8625
#   B  cost 150_000  payment 40_000  24 months  possible
#        cost 1; affordability 30_000/40_000 = 0.75; term fit 1 - 12/60 = 0.8; certainty 0.5
#        .55 + .25 * .75 + .10 * .8 + .10 * .5 = 0.8675
#   C  cost 400_000  payment 25_000  60 months  likely
#        cost 150_000/400_000 = 0.375; affordability 1; term fit 1 - 24/60 = 0.6; certainty 1
#        .55 * .375 + .25 + .10 * .6 + .10 = 0.61625, quantised half up to 0.6163
A = quote(1, cost=200_000, payment=30_000, term=36, apr="10")
B = quote(2, cost=150_000, payment=40_000, term=24, apr="12", status="possible")
C = quote(3, cost=400_000, payment=25_000, term=60, apr="9")


def by_id(ranked: list[RankedQuote]) -> dict[UUID, RankedQuote]:
    return {r.quote_id: r for r in ranked}


def test_the_ranker_version_is_stable() -> None:
    assert RANKER_VERSION == "ranker.v1"


def test_rankable_quote_has_exactly_the_permitted_fields() -> None:
    names = {field.name for field in dataclasses.fields(RankableQuote)}
    assert names == {
        "quote_id",
        "product_key",
        "total_cost_cents",
        "monthly_payment_cents",
        "term_months",
        "apr",
        "match_status",
    }


def test_worked_example_with_every_component() -> None:
    ranked = rank_quotes([A, B, C], BOTH)
    assert [r.quote_id for r in ranked] == [B.quote_id, A.quote_id, C.quote_id]
    assert [r.rank for r in ranked] == [1, 2, 3]
    scores = by_id(ranked)
    assert scores[A.quote_id].score == D("0.8625")
    assert scores[B.quote_id].score == D("0.8675")
    assert scores[C.quote_id].score == D("0.6163")
    assert scores[A.quote_id].components == {
        "cost": D("0.75"),
        "affordability": D("1"),
        "term_fit": D("1"),
        "certainty": D("1"),
    }
    assert scores[B.quote_id].components == {
        "cost": D("1"),
        "affordability": D("0.75"),
        "term_fit": D("0.8"),
        "certainty": D("0.5"),
    }
    assert scores[C.quote_id].components == {
        "cost": D("0.375"),
        "affordability": D("1"),
        "term_fit": D("0.6"),
        "certainty": D("1"),
    }


def test_scores_and_components_are_quantised_to_four_places_half_up() -> None:
    third = quote(4, cost=450_000, payment=25_000, term=36)
    ranked = by_id(rank_quotes([A, B, third], BOTH))
    # 150_000 / 450_000 = 0.3333...
    assert ranked[third.quote_id].components["cost"] == D("0.3333")
    assert ranked[third.quote_id].components["cost"].as_tuple().exponent == -4
    assert ranked[third.quote_id].score.as_tuple().exponent == -4


def test_without_a_payment_limit_the_affordability_component_is_dropped() -> None:
    prefs = RankingPreferences(max_monthly_payment_cents=None, preferred_term_months=36)
    ranked = by_id(rank_quotes([A, B, C], prefs))
    # weights .55 + .10 + .10 = .75
    assert ranked[A.quote_id].score == D("0.8167")  # (.4125 + .1 + .1) / .75
    assert ranked[B.quote_id].score == D("0.9067")  # (.55 + .08 + .05) / .75
    assert ranked[C.quote_id].score == D("0.4883")  # (.20625 + .06 + .1) / .75
    assert set(ranked[A.quote_id].components) == {"cost", "term_fit", "certainty"}


def test_without_a_preferred_term_the_term_fit_component_is_dropped() -> None:
    prefs = RankingPreferences(max_monthly_payment_cents=30_000, preferred_term_months=None)
    ranked = by_id(rank_quotes([A, B, C], prefs))
    # weights .55 + .25 + .10 = .90
    assert ranked[A.quote_id].score == D("0.8472")  # (.4125 + .25 + .1) / .9
    assert ranked[B.quote_id].score == D("0.8750")  # (.55 + .1875 + .05) / .9
    assert ranked[C.quote_id].score == D("0.6181")  # (.20625 + .25 + .1) / .9
    assert set(ranked[A.quote_id].components) == {"cost", "affordability", "certainty"}


def test_without_any_preference_only_cost_and_certainty_count() -> None:
    ranked = by_id(rank_quotes([A, B, C], NO_PREFERENCES))
    # weights .55 + .10 = .65
    assert ranked[A.quote_id].score == D("0.7885")  # (.4125 + .1) / .65
    assert ranked[B.quote_id].score == D("0.9231")  # (.55 + .05) / .65
    assert ranked[C.quote_id].score == D("0.4712")  # (.20625 + .1) / .65
    assert set(ranked[A.quote_id].components) == {"cost", "certainty"}


def test_a_payment_at_the_limit_is_fully_affordable_and_above_it_is_scaled() -> None:
    prefs = RankingPreferences(max_monthly_payment_cents=30_000, preferred_term_months=None)
    at_limit = quote(1, payment=30_000)
    over = quote(2, payment=60_000)
    ranked = by_id(rank_quotes([at_limit, over], prefs))
    assert ranked[at_limit.quote_id].components["affordability"] == D("1")
    assert ranked[over.quote_id].components["affordability"] == D("0.5")


def test_term_fit_is_floored_at_zero() -> None:
    prefs = RankingPreferences(max_monthly_payment_cents=None, preferred_term_months=12)
    far = quote(1, term=84)  # |84 - 12| = 72 > 60
    ranked = by_id(rank_quotes([far], prefs))
    assert ranked[far.quote_id].components["term_fit"] == D("0")


def test_zero_total_cost_scores_one_on_cost() -> None:
    free = quote(1, cost=0)
    paid = quote(2, cost=100_000)
    ranked = by_id(rank_quotes([free, paid], NO_PREFERENCES))
    assert ranked[free.quote_id].components["cost"] == D("1")
    assert ranked[paid.quote_id].components["cost"] == D("0")


def test_every_quote_at_zero_cost_scores_one_without_dividing_by_zero() -> None:
    ranked = rank_quotes([quote(1, cost=0), quote(2, cost=0)], NO_PREFERENCES)
    assert [r.components["cost"] for r in ranked] == [D("1"), D("1")]


def test_a_negative_total_cost_from_rounding_is_treated_as_zero() -> None:
    odd = quote(1, cost=-4)
    paid = quote(2, cost=100_000)
    ranked = by_id(rank_quotes([odd, paid], NO_PREFERENCES))
    assert ranked[odd.quote_id].components["cost"] == D("1")
    assert ranked[paid.quote_id].components["cost"] == D("0")


def test_an_empty_input_ranks_nothing() -> None:
    assert rank_quotes([], BOTH) == []


def test_a_single_quote_ranks_first() -> None:
    [only] = rank_quotes([A], BOTH)
    assert only.rank == 1
    assert only.quote_id == A.quote_id


def test_equal_scores_break_ties_by_lower_apr() -> None:
    low = quote(1, apr="9.5", key="zzz")
    high = quote(2, apr="9.6", key="aaa")
    assert [r.quote_id for r in rank_quotes([high, low], BOTH)] == [low.quote_id, high.quote_id]


def test_equal_score_and_apr_break_ties_by_product_key() -> None:
    first = quote(1, key="alpha")
    second = quote(2, key="beta")
    assert [r.quote_id for r in rank_quotes([second, first], BOTH)] == [
        first.quote_id,
        second.quote_id,
    ]


def test_identical_quotes_are_ordered_by_quote_id_so_output_is_deterministic() -> None:
    first = quote(1, key="same")
    second = quote(2, key="same")
    assert [r.quote_id for r in rank_quotes([second, first], BOTH)] == [
        first.quote_id,
        second.quote_id,
    ]


def test_scores_that_differ_beyond_four_places_tie_on_the_displayed_score() -> None:
    # 1_000_000 / 1_000_001 differs from 1 only in the sixth place: the displayed scores tie,
    # so the lower APR wins even though its exact score is a hair lower.
    cheaper = quote(1, cost=1_000_000, apr="20", key="a")
    dearer = quote(2, cost=1_000_001, apr="5", key="b")
    ranked = rank_quotes([cheaper, dearer], NO_PREFERENCES)
    assert [r.quote_id for r in ranked] == [dearer.quote_id, cheaper.quote_id]
    assert ranked[0].score == ranked[1].score


def test_rank_quotes_does_not_modify_its_input() -> None:
    quotes = [A, B, C]
    rank_quotes(quotes, BOTH)
    assert quotes == [A, B, C]


# --- properties -----------------------------------------------------------------------------

statuses = st.sampled_from(["likely", "possible"])
quote_inputs = st.tuples(
    st.integers(min_value=0, max_value=5_000_000),  # total cost
    st.integers(min_value=1, max_value=500_000),  # monthly payment
    st.integers(min_value=1, max_value=84),  # term
    st.integers(min_value=0, max_value=3_600).map(lambda n: D(n) / D(100)),  # apr
    statuses,
    st.sampled_from(["a", "b", "c", "d"]),  # product key (collisions on purpose)
)
preferences = st.builds(
    RankingPreferences,
    max_monthly_payment_cents=st.none() | st.integers(min_value=1, max_value=500_000),
    preferred_term_months=st.none() | st.integers(min_value=1, max_value=84),
)


def build(rows: list[tuple[int, int, int, Decimal, str, str]]) -> list[RankableQuote]:
    return [
        RankableQuote(
            quote_id=UUID(int=i + 1),
            product_key=key,
            total_cost_cents=cost,
            monthly_payment_cents=payment,
            term_months=term,
            apr=apr,
            match_status=status,  # type: ignore[arg-type]
        )
        for i, (cost, payment, term, apr, status, key) in enumerate(rows)
    ]


@settings(max_examples=150, deadline=None)
@given(rows=st.lists(quote_inputs, min_size=0, max_size=8), prefs=preferences, seed=st.integers())
def test_input_order_does_not_change_the_output(
    rows: list[tuple[int, int, int, Decimal, str, str]], prefs: RankingPreferences, seed: int
) -> None:
    quotes = build(rows)
    shuffled = sorted(quotes, key=lambda q: (hash((q.quote_id.int, seed)), q.quote_id.int))
    assert rank_quotes(quotes, prefs) == rank_quotes(shuffled, prefs)


@settings(max_examples=150, deadline=None)
@given(rows=st.lists(quote_inputs, min_size=1, max_size=8), prefs=preferences)
def test_scores_and_components_stay_in_the_unit_interval_and_ranks_are_contiguous(
    rows: list[tuple[int, int, int, Decimal, str, str]], prefs: RankingPreferences
) -> None:
    ranked = rank_quotes(build(rows), prefs)
    assert [r.rank for r in ranked] == list(range(1, len(rows) + 1))
    assert {r.quote_id for r in ranked} == {UUID(int=i + 1) for i in range(len(rows))}
    for r in ranked:
        assert D(0) <= r.score <= D(1)
        assert r.components
        for value in r.components.values():
            assert D(0) <= value <= D(1)
    # Best score first
    assert [r.score for r in ranked] == sorted((r.score for r in ranked), reverse=True)


@settings(max_examples=150, deadline=None)
@given(
    rows=st.lists(quote_inputs, min_size=1, max_size=8),
    prefs=preferences,
    index=st.integers(min_value=0, max_value=7),
    reduction=st.integers(min_value=1, max_value=5_000_000),
)
def test_lowering_a_total_cost_never_lowers_that_quotes_rank(
    rows: list[tuple[int, int, int, Decimal, str, str]],
    prefs: RankingPreferences,
    index: int,
    reduction: int,
) -> None:
    quotes = build(rows)
    target = quotes[index % len(quotes)]
    cheaper = dataclasses.replace(
        target, total_cost_cents=max(0, target.total_cost_cents - reduction)
    )
    others = [q for q in quotes if q.quote_id != target.quote_id]
    before = by_id(rank_quotes(quotes, prefs))[target.quote_id].rank
    after = by_id(rank_quotes([*others, cheaper], prefs))[target.quote_id].rank
    assert after <= before


@pytest.mark.parametrize("cost", [0, -1])
def test_a_quote_perfect_on_every_component_scores_exactly_one(cost: int) -> None:
    perfect = quote(1, cost=cost, payment=10_000, term=36, status="likely")
    [only] = rank_quotes([perfect], BOTH)
    assert only.score == D("1")
