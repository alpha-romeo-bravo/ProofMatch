"""The short names a model may use for what it was shown, and how they are read back.

The model sees each block's label ("offer o1 passage c3" or "passage c3 offer o1") and may repeat
it with the words around the short name. Only an optional prefix, or for a passage a trailing offer
label, is accepted; the rest must be the exact short name, so anything else stays unknown.
"""

import re
from typing import Final

__all__ = [
    "CLAIM_REF",
    "OFFER_REF",
    "PASSAGE_REF",
    "SIMULATION_REF",
    "short_name",
]

OFFER_REF: Final = re.compile(r"(?:offer[ _-]*)?(o\d+)", re.IGNORECASE)
#: A trailing offer label is read and ignored: the verifier rejects a passage of another product.
PASSAGE_REF: Final = re.compile(
    r"(?:(?:offer[ _-]*o\d+[ _-]*)?passage[ _-]*)?(c\d+)(?:[ _-]*offer[ _-]*o\d+)?",
    re.IGNORECASE,
)
CLAIM_REF: Final = re.compile(r"(?:claim[ _-]*)?(t\d+)(?:[ _-]*cites[ _-]*c\d+)?", re.IGNORECASE)
SIMULATION_REF: Final = re.compile(r"(?:(?:sim|simulation)[ _-]*)?(s\d+)", re.IGNORECASE)


def short_name(pattern: re.Pattern[str], ref: str) -> str:
    """The short name inside ``ref``, or ``ref`` itself when it is not written in a known way."""
    found = pattern.fullmatch(ref)
    return found.group(1).lower() if found else ref
