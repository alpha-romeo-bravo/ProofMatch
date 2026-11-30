"""Confidence intervals and the paired test used to compare two runs."""

import math

import pytest

from proofmatch_evals.stats import Interval, Rate, mcnemar_exact, wilson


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
