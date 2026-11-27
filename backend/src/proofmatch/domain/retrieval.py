"""Reciprocal rank fusion: merge several rankings of the same items into one."""

from collections.abc import Sequence
from fractions import Fraction
from uuid import UUID

__all__ = ["rrf", "rrf_scores"]


def rrf_scores(rankings: Sequence[Sequence[UUID]], k: int = 60) -> list[tuple[UUID, Fraction]]:
    """Fuse ``rankings`` (best first) into ``(id, score)`` pairs, best first.

    An id scores the sum of ``1 / (k + rank)`` over the lists it appears in, with ranks counted
    from 1. An id repeated inside one list counts once, at its first position. Equal scores
    keep the order in which the ids were first seen, scanning the lists and their positions in
    order. Scores are exact fractions, so no rounding can reorder equal scores.
    """
    if k < 0:
        raise ValueError("k must not be negative")
    scores: dict[UUID, Fraction] = {}
    for ranking in rankings:
        seen: set[UUID] = set()
        for position, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, Fraction(0)) + Fraction(1, k + position)
    # ``sorted`` is stable and ``scores`` keeps first-seen order, so ties keep that order.
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def rrf(rankings: Sequence[Sequence[UUID]], k: int = 60) -> list[UUID]:
    """The ids of ``rrf_scores``, best first."""
    return [item for item, _score in rrf_scores(rankings, k)]
