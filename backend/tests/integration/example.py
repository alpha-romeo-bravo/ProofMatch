"""What the recorded example run and its replay share: the request, the model and the folder."""

import re
from pathlib import Path
from typing import Final

__all__ = [
    "ANSWERABLE",
    "BANNED",
    "CASSETTE_DIR",
    "EXAMPLE_MODEL",
    "FIRST_ASK",
    "MESSAGE",
    "SECOND_ASK",
    "UNANSWERABLE",
]

#: The model both model steps of the recorded run ask for. A recording made with another model
#: would not match the requests the replay sends.
EXAMPLE_MODEL: Final = "gemini-3.5-flash-lite"
#: Where the recorded answers are kept, next to the test packages.
CASSETTE_DIR: Final = Path(__file__).resolve().parents[1] / "cassettes" / "example"

MESSAGE: Final = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair, I live in Texas."
)
BANNED: Final = re.compile(
    r"guarantee|approved|no[\s-]+fees|risk[\s-]*free|\bbest\b", re.IGNORECASE
)

#: The two questions asked about the finished example run, each with its own idempotency value.
#: The documents answer the first; they say nothing about the second.
ANSWERABLE: Final = "Is there a penalty if I repay early?"
UNANSWERABLE: Final = "Can I pay with crypto?"
FIRST_ASK: Final = "ask-0001"
SECOND_ASK: Final = "ask-0002"
