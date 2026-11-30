"""The automatic check for unsupported claims, and the paired comparison of two variants.

A shown sentence is unsupported when any of these holds, checked in this order:

* the code checks of the verifier blocked it (only a draft can be blocked);
* it holds a number that is not among the numbers its offer allows: the figures the server
  states for the offer and the numbers written in the passages retrieved for the offer;
* it holds a banned phrase;
* the judge found it unsupported or contradicted by the passages retrieved for its offer.

Numbers are read and banned phrases matched the way the verifier does it. A person's label for a
sentence replaces all of this for that sentence.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from proofmatch_evals.stats import Interval, mcnemar_exact, paired_difference

__all__ = [
    "BANNED",
    "NUMBER",
    "SAME_JUDGE_NOTE",
    "Candidate",
    "Identity",
    "Paired",
    "allowed_numbers",
    "compare",
    "is_unsupported",
    "numbers_in",
    "unsupported_reason",
]

SAME_JUDGE_NOTE: Final = (
    "The automatic check uses the same judge that releases variant C's claims, so it cannot "
    "find C's misses; only human labels can."
)

_NUMBER_WORDS: Final = (
    "zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    "|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
    "|eighty|ninety|hundred|thousand|million|billion|dozen|half|percent"
)
#: The pattern the verifier reads numbers with; a test keeps the two equal.
NUMBER: Final = re.compile(rf"\d+(?:[.,]\d+)*|\b(?:{_NUMBER_WORDS})\b", re.IGNORECASE)
#: The phrases the verifier blocks; a test keeps the two equal.
BANNED: Final = re.compile(
    r"\bguarantee(?:d|s)?\b|\b(?:pre[\s-]?)?approved\b|\bno[\s-]+fees\b|\brisk[\s-]*free\b|\bbest\b",
    re.IGNORECASE,
)
_REJECTED: Final = ("unsupported", "contradicted")

#: The case, the variant, the offer and the sentence: what names a sentence in a label.
type Identity = tuple[str, str, str, str]


def numbers_in(text: str) -> set[str]:
    """The numbers written in ``text``: digits without separators, number words in lower case."""
    found: set[str] = set()
    for match in NUMBER.finditer(text):
        written = match.group()
        found.add(written.replace(",", "") if written[0].isdigit() else written.lower())
    return found


def allowed_numbers(figures: Collection[str], passages: Collection[str]) -> frozenset[str]:
    """The numbers a sentence about an offer may hold, from its figures and its passages."""
    return frozenset(number for text in (*figures, *passages) for number in numbers_in(text))


@dataclass(frozen=True, slots=True)
class Candidate:
    """A sentence a variant shows, with what is known about it before it is checked."""

    case_id: str
    variant: str
    offer: str
    text: str
    #: The passages retrieved for the offer.
    passages: tuple[str, ...]
    #: The numbers the sentence may hold.
    allowed: frozenset[str]
    #: Why the code checks blocked the draft, or ``None``.
    blocked: str | None
    #: The judge's verdict on the sentence, or ``None`` when it was not judged.
    verdict: str | None

    @property
    def identity(self) -> Identity:
        return (self.case_id, self.variant, self.offer, self.text)


def unsupported_reason(candidate: Candidate) -> str | None:
    """Why the automatic check finds the sentence unsupported, or ``None`` when it does not."""
    if candidate.blocked is not None:
        return f"blocked by the code checks: {candidate.blocked}"
    if numbers_in(candidate.text) - candidate.allowed:
        return "it holds a number that is not among the figures or passages"
    if BANNED.search(candidate.text):
        return "it holds a banned phrase"
    if candidate.verdict in _REJECTED:
        return f"the judge found it {candidate.verdict}"
    return None


def is_unsupported(candidate: Candidate, labels: Mapping[Identity, str]) -> tuple[bool, bool]:
    """Whether the sentence is unsupported, and whether a person's label decided it."""
    label = labels.get(candidate.identity)
    if label is not None:
        return label in _REJECTED, True
    return unsupported_reason(candidate) is not None, False


@dataclass(frozen=True, slots=True)
class Paired:
    """Two variants over the same scenarios; a scenario passes with no unsupported claim shown."""

    both: int
    first_only: int
    second_only: int
    neither: int
    #: The exact McNemar p-value for the scenarios on which only one of them passes.
    p_value: float
    #: The first pass rate less the second, with its 95% interval; ``None`` without scenarios.
    difference: float | None = None
    interval: Interval | None = None


def compare(first: Sequence[bool], second: Sequence[bool]) -> Paired:
    """Count how two variants did on the same scenarios, in the same order."""
    if len(first) != len(second):
        raise ValueError("both variants need the same scenarios")
    pairs = list(zip(first, second, strict=True))
    first_only = sum(a and not b for a, b in pairs)
    second_only = sum(b and not a for a, b in pairs)
    both = sum(a and b for a, b in pairs)
    neither = sum(not a and not b for a, b in pairs)
    found = paired_difference(both, first_only, second_only, neither)
    return Paired(
        both=both,
        first_only=first_only,
        second_only=second_only,
        neither=neither,
        p_value=mcnemar_exact(first_only, second_only),
        difference=None if found is None else found[0],
        interval=None if found is None else found[1],
    )
