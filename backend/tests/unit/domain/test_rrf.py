"""Reciprocal rank fusion of several rankings."""

from fractions import Fraction
from uuid import UUID

import pytest

from proofmatch.domain.retrieval import rrf, rrf_scores


def _id(n: int) -> UUID:
    return UUID(int=n)


A, B, C, D = _id(1), _id(2), _id(3), _id(4)


def test_worked_example_by_hand() -> None:
    # Three rankings, k = 60. Score of an id is the sum of 1 / (60 + rank) over the lists
    # it appears in, with ranks counted from 1.
    #   first  = [A, B, C]
    #   second = [B, A, D]
    #   third  = [C, B]
    # A: 1/61 + 1/62          (rank 1 first, rank 2 second)
    # B: 1/62 + 1/61 + 1/62   (rank 2 first, rank 1 second, rank 2 third)
    # C: 1/63 + 1/61          (rank 3 first, rank 1 third)
    # D: 1/63                 (rank 3 second)
    # B = 1/61 + 2/62 > A = 1/61 + 1/62 > C = 1/61 + 1/63 > D = 1/63.
    assert rrf([[A, B, C], [B, A, D], [C, B]]) == [B, A, C, D]


def test_one_empty_list_equals_the_other() -> None:
    ranking = [C, A, D, B]
    assert rrf([ranking, []]) == ranking
    assert rrf([[], ranking]) == ranking


def test_no_rankings_give_nothing() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_a_duplicate_inside_one_list_counts_once_at_its_first_position() -> None:
    # k = 0. A is rank 1 of the first list: 1. C is rank 1 of the second: 1. B counts once,
    # at rank 2: 1/2. Counted at every position it would be 1/2 + 1/3 + 1/4 and beat both.
    assert rrf([[A, B, B, B], [C]], k=0) == [A, C, B]


def test_ties_go_to_the_id_seen_first_scanning_lists_in_order() -> None:
    # A and C are both rank 1 in one list only: equal scores, A is seen first.
    assert rrf([[A], [C]]) == [A, C]
    assert rrf([[C], [A]]) == [C, A]
    # Within one list a higher position is seen first, and it also scores more.
    assert rrf([[D, B, A]]) == [D, B, A]


def test_tie_between_ids_at_equal_scores_in_different_lists() -> None:
    # B: rank 2 in the first list. C: rank 2 in the second. Equal scores. B is seen first
    # because the first list is scanned before the second, even though A heads both.
    assert rrf([[A, B], [A, C]]) == [A, B, C]


def test_k_changes_how_much_the_top_rank_is_worth() -> None:
    # D is third in both lists; A and C are each first in one list.
    # k = 60: D = 2/63, A = C = 1/61. D is worth more.
    # k = 0:  D = 2/3,  A = C = 1.    A and C are worth more.
    first = [A, B, D]
    second = [C, _id(5), D]
    assert rrf([first, second], k=60) == [D, A, C, B, _id(5)]
    assert rrf([first, second], k=0) == [A, C, D, B, _id(5)]


def test_a_negative_k_is_refused() -> None:
    with pytest.raises(ValueError, match="k"):
        rrf([[A]], k=-1)


def test_scores_are_exact_fractions_in_the_same_order() -> None:
    # Same worked example as above, now with the sums.
    assert rrf_scores([[A, B, C], [B, A, D], [C, B]]) == [
        (B, Fraction(1, 61) + Fraction(2, 62)),
        (A, Fraction(1, 61) + Fraction(1, 62)),
        (C, Fraction(1, 61) + Fraction(1, 63)),
        (D, Fraction(1, 63)),
    ]
