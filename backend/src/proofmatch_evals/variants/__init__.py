"""The ways of showing an explanation that are compared with one another.

``naive`` asks the model to write the sentences about each offer and shows them as they come.
``grounded`` shows what the production drafting step wrote, without the verifier. ``verified``
is the production pipeline.
"""

from dataclasses import dataclass
from typing import Final

__all__ = ["GROUNDED", "NAIVE", "VARIANTS", "VERIFIED", "Written", "offer_ref"]

NAIVE: Final = "naive"
GROUNDED: Final = "grounded"
VERIFIED: Final = "verified"
VARIANTS: Final = (NAIVE, GROUNDED, VERIFIED)


@dataclass(frozen=True, slots=True)
class Written:
    """A sentence the model wrote for an offer and a variant shows, with what is known of it."""

    #: The offer's short name: ``o1`` for the best ranked offer, and so on.
    offer: str
    text: str
    #: ``term``, ``rationale`` or ``sentence`` (a naive sentence has no kind of its own).
    kind: str
    #: Why the code checks of the verifier blocked it; ``None`` when they did not.
    blocked: str | None = None
    #: What the judge said of it; ``None`` when it was not judged.
    verdict: str | None = None


def offer_ref(position: int) -> str:
    """The short name of the offer at ``position``, counting from 1."""
    return f"o{position}"
