"""Rates with their confidence intervals, and the exact paired test for comparing two runs."""

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

__all__ = [
    "Interval",
    "Rate",
    "cohen_kappa",
    "mcnemar_exact",
    "paired_difference",
    "percentile",
    "wilson",
]

_Z_95 = 1.959964


@dataclass(frozen=True, slots=True)
class Interval:
    low: float
    high: float


def _check_counts(k: int, n: int) -> None:
    if not 0 <= k <= n:
        raise ValueError(f"counts out of range: k={k}, n={n}")


def wilson(k: int, n: int, z: float = _Z_95) -> Interval | None:
    """The Wilson score interval for ``k`` successes in ``n`` trials; ``None`` when ``n`` is 0."""
    _check_counts(k, n)
    if n == 0:
        return None
    p = k / n
    z2 = z * z
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return Interval(low=max(0.0, centre - half), high=min(1.0, centre + half))


@dataclass(frozen=True, slots=True)
class Rate:
    """``k`` successes in ``n`` trials."""

    k: int
    n: int

    def __post_init__(self) -> None:
        _check_counts(self.k, self.n)

    @property
    def value(self) -> float | None:
        return None if self.n == 0 else self.k / self.n

    @property
    def interval(self) -> Interval | None:
        return wilson(self.k, self.n)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value for ``b`` and ``c`` discordant pairs, split evenly under the null."""
    if b < 0 or c < 0:
        raise ValueError(f"counts out of range: b={b}, c={c}")
    total = b + c
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, i) for i in range(min(b, c) + 1))
    return min(1.0, (2 * tail) / (1 << total))


def paired_difference(
    both: int, first_only: int, second_only: int, neither: int
) -> tuple[float, Interval] | None:
    """The first rate less the second over the same cases, with its 95% interval.

    ``both``, ``first_only``, ``second_only`` and ``neither`` count the cases where both
    succeed, only the first does, only the second does and neither does. The interval is
    Newcombe's hybrid score interval for paired proportions with continuity correction of the
    correlation. ``None`` when there are no cases.
    """
    counts = (both, first_only, second_only, neither)
    if min(counts) < 0:
        raise ValueError(f"counts out of range: {counts}")
    total = sum(counts)
    if total == 0:
        return None
    first = wilson(both + first_only, total)
    second = wilson(both + second_only, total)
    assert first is not None and second is not None  # noqa: S101 - total is not 0
    p_first, p_second = (both + first_only) / total, (both + second_only) / total
    difference = p_first - p_second
    # The correlation of the two, which narrows the interval when they tend to agree.
    spread = (
        (both + first_only)
        * (second_only + neither)
        * (both + second_only)
        * (first_only + neither)
    )
    cross: float = both * neither - first_only * second_only
    if cross > total / 2:
        cross -= total / 2
    elif cross >= 0:
        cross = 0
    phi = 0.0 if spread == 0 else cross / math.sqrt(spread)
    lower_gap = (p_first - first.low, second.high - p_second)
    upper_gap = (first.high - p_first, p_second - second.low)
    low = difference - math.sqrt(
        max(0.0, lower_gap[0] ** 2 + lower_gap[1] ** 2 - 2 * phi * lower_gap[0] * lower_gap[1])
    )
    high = difference + math.sqrt(
        max(0.0, upper_gap[0] ** 2 + upper_gap[1] ** 2 - 2 * phi * upper_gap[0] * upper_gap[1])
    )
    return difference, Interval(low=max(-1.0, low), high=min(1.0, high))


def cohen_kappa[L: Hashable](pairs: Sequence[tuple[L, L]]) -> float | None:
    """Cohen's kappa for ``(first rater, second rater)`` labels of the same items.

    It is how far agreement is above what the two raters' own label frequencies would give by
    chance, as a share of the most that could be above it. ``None`` when there are no pairs or
    chance agreement is already total (only one label is ever used), where it is undefined.
    """
    total = len(pairs)
    if total == 0:
        return None
    observed = sum(first == second for first, second in pairs) / total
    first_counts = Counter(first for first, _ in pairs)
    second_counts = Counter(second for _, second in pairs)
    chance = sum(count * second_counts[label] for label, count in first_counts.items()) / total**2
    if math.isclose(chance, 1.0):
        return None
    return (observed - chance) / (1 - chance)


def percentile(values: Sequence[int], q: int) -> int | None:
    """The ``q``-th percentile by nearest rank (1 to 100); ``None`` when there are no values."""
    if not 1 <= q <= 100:
        raise ValueError(f"percentile out of range: {q}")
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(q * len(ordered) / 100) - 1]
