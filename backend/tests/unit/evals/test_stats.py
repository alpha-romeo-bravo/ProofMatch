"""Confidence intervals and the paired test used to compare two runs."""

import math

import pytest

from proofmatch_evals.stats import (
    Interval,
    Rate,
    cohen_kappa,
    mcnemar_exact,
    paired_difference,
    percentile,
    wilson,
)


def test_no_successes_in_a_hundred_has_a_small_upper_bound() -> None:
    interval = wilson(0, 100)

    assert interval is not None
    assert interval.low == 0.0
    assert 0.036 <= interval.high <= 0.038


def test_half_in_a_hundred_is_symmetric_around_one_half() -> None:
    interval = wilson(50, 100)

    assert interval is not None
    assert math.isclose(interval.low + interval.high, 1.0, abs_tol=1e-12)
    assert 0.40 < interval.low < 0.41
    assert 0.59 < interval.high < 0.60


def test_all_successes_have_an_upper_bound_of_one() -> None:
    interval = wilson(40, 40)

    assert interval is not None
    assert interval.high == 1.0
    assert 0.91 < interval.low < 0.92


def test_nothing_measured_has_no_interval() -> None:
    assert wilson(0, 0) is None


@pytest.mark.parametrize(("k", "n"), [(-1, 5), (6, 5), (0, -1)])
def test_counts_outside_range_are_refused(k: int, n: int) -> None:
    with pytest.raises(ValueError, match="counts"):
        wilson(k, n)


def test_a_rate_carries_its_value_and_interval() -> None:
    rate = Rate(3, 40)

    assert rate.value == 0.075
    assert rate.interval == wilson(3, 40)
    assert isinstance(rate.interval, Interval)


def test_a_rate_over_nothing_has_neither() -> None:
    rate = Rate(0, 0)

    assert rate.value is None
    assert rate.interval is None


def test_a_rate_refuses_more_successes_than_trials() -> None:
    with pytest.raises(ValueError, match="counts"):
        Rate(3, 2)


def test_mcnemar_equal_discordant_pairs_is_certain() -> None:
    assert mcnemar_exact(7, 7) == 1.0


def test_mcnemar_ten_to_nothing() -> None:
    assert math.isclose(mcnemar_exact(10, 0), 2 / 1024, rel_tol=1e-9)
    assert math.isclose(mcnemar_exact(0, 10), 2 / 1024, rel_tol=1e-9)


def test_mcnemar_without_discordant_pairs_is_certain() -> None:
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_is_capped_at_one() -> None:
    assert mcnemar_exact(5, 6) == 1.0


def test_mcnemar_known_value() -> None:
    # 2 * P(X <= 2) for X ~ Binomial(10, 1/2) = 2 * 56 / 1024.
    assert math.isclose(mcnemar_exact(2, 8), 2 * 56 / 1024, rel_tol=1e-9)


def test_mcnemar_refuses_negative_counts() -> None:
    with pytest.raises(ValueError, match="counts"):
        mcnemar_exact(-1, 3)


def _pairs(table: dict[tuple[str, str], int]) -> list[tuple[str, str]]:
    return [pair for pair, count in table.items() for _ in range(count)]


def test_kappa_worked_example() -> None:
    # 50 items. Agreement is (20 + 15) / 50 = 0.7. By chance, "yes" from both is
    # (25 / 50) * (30 / 50) = 0.3 and "no" from both is (25 / 50) * (20 / 50) = 0.2, so 0.5.
    pairs = _pairs(
        {("yes", "yes"): 20, ("yes", "no"): 5, ("no", "yes"): 10, ("no", "no"): 15},
    )

    assert cohen_kappa(pairs) == pytest.approx(0.4)


def test_kappa_of_perfect_agreement_is_one() -> None:
    pairs = _pairs({("a", "a"): 6, ("b", "b"): 4, ("c", "c"): 2})

    assert cohen_kappa(pairs) == pytest.approx(1.0)


def test_kappa_of_agreement_no_better_than_chance_is_zero() -> None:
    pairs = _pairs({("yes", "yes"): 9, ("yes", "no"): 21, ("no", "yes"): 3, ("no", "no"): 7})

    assert cohen_kappa(pairs) == pytest.approx(0.0, abs=1e-9)


def test_kappa_below_chance_is_negative() -> None:
    assert cohen_kappa([("a", "b"), ("b", "a")]) == pytest.approx(-1.0)


def test_kappa_with_three_labels() -> None:
    pairs = _pairs(
        {("a", "a"): 5, ("a", "b"): 1, ("b", "b"): 3, ("b", "c"): 1, ("c", "c"): 2, ("c", "a"): 2}
    )

    # agreement 10/14; chance (6*7 + 4*4 + 4*3) / 14**2 = 70 / 196
    assert cohen_kappa(pairs) == pytest.approx((10 / 14 - 70 / 196) / (1 - 70 / 196))


def test_kappa_is_undefined_without_pairs_or_with_one_label_throughout() -> None:
    assert cohen_kappa([]) is None
    assert cohen_kappa([("yes", "yes"), ("yes", "yes")]) is None


def test_a_percentile_is_the_nearest_rank_of_the_sorted_values() -> None:
    values = [50, 10, 40, 20, 30]

    assert percentile(values, 50) == 30
    assert percentile(values, 95) == 50
    assert percentile(values, 20) == 10
    assert percentile(values, 100) == 50


def test_a_percentile_of_one_value_is_that_value() -> None:
    assert percentile([7], 50) == percentile([7], 95) == 7


def test_a_percentile_of_nothing_is_none() -> None:
    assert percentile([], 50) is None


@pytest.mark.parametrize("q", [0, -1, 101])
def test_a_percentile_outside_one_to_a_hundred_is_refused(q: int) -> None:
    with pytest.raises(ValueError, match="percentile"):
        percentile([1, 2], q)


# ---- the interval of a paired difference ----


def test_a_paired_difference_is_the_gap_between_the_two_pass_rates() -> None:
    found = paired_difference(both=10, first_only=6, second_only=2, neither=2)

    assert found is not None
    difference, interval = found
    # The first passes 16 of 20, the second 12 of 20.
    assert difference == pytest.approx(0.2)
    assert interval.low < difference < interval.high


def test_a_paired_difference_that_is_nothing_has_an_interval_around_nothing() -> None:
    found = paired_difference(both=8, first_only=3, second_only=3, neither=6)

    assert found is not None
    difference, interval = found
    assert difference == 0.0
    assert interval.low < 0 < interval.high
    assert interval.low == pytest.approx(-interval.high, abs=1e-9)


def test_swapping_the_two_variants_negates_the_difference_and_its_interval() -> None:
    forward = paired_difference(both=5, first_only=9, second_only=1, neither=5)
    backward = paired_difference(both=5, first_only=1, second_only=9, neither=5)

    assert forward is not None
    assert backward is not None
    assert backward[0] == pytest.approx(-forward[0])
    assert backward[1].low == pytest.approx(-forward[1].high)
    assert backward[1].high == pytest.approx(-forward[1].low)


def test_a_paired_difference_stays_between_minus_one_and_one() -> None:
    found = paired_difference(both=0, first_only=12, second_only=0, neither=0)

    assert found is not None
    assert -1.0 <= found[1].low <= found[0] <= found[1].high <= 1.0
    assert found[0] == 1.0


def test_more_scenarios_make_the_interval_narrower() -> None:
    small = paired_difference(both=5, first_only=3, second_only=1, neither=1)
    large = paired_difference(both=50, first_only=30, second_only=10, neither=10)

    assert small is not None
    assert large is not None
    assert large[1].high - large[1].low < small[1].high - small[1].low


def test_a_paired_difference_over_nothing_is_not_defined() -> None:
    assert paired_difference(0, 0, 0, 0) is None


def test_a_negative_paired_count_is_refused() -> None:
    with pytest.raises(ValueError, match="counts"):
        paired_difference(both=-1, first_only=0, second_only=0, neither=1)
