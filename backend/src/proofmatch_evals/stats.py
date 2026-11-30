"""Rates with their confidence intervals, and the exact paired test for comparing two runs."""

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

__all__ = ["Interval", "Rate", "cohen_kappa", "mcnemar_exact", "percentile", "wilson"]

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
