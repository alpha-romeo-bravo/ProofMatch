"""Rates with their confidence intervals, and the exact paired test for comparing two runs."""

import math
from dataclasses import dataclass

__all__ = ["Interval", "Rate", "mcnemar_exact", "wilson"]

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
