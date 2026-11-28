"""A deterministic embedder for tests and offline runs: vectors come from hashed words.

Texts that share words get vectors that point the same way, so search over fake vectors still
ranks related passages above unrelated ones. It carries no meaning beyond shared words.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Final

__all__ = ["FAKE_MODEL_ID", "FakeEmbedder"]

FAKE_MODEL_ID: Final = "fake-hash-384"
_DIMENSIONS: Final = 384
_WORD: Final = re.compile(r"\w+")


def _embed_one(text: str) -> list[float]:
    vector = [0.0] * _DIMENSIONS
    for word in _WORD.findall(text.lower()):
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % _DIMENSIONS
        vector[index] += 1.0 if digest[4] % 2 == 0 else -1.0
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        # No words, or words that cancelled out: a fixed direction keeps the length at one.
        vector[0] = 1.0
        return vector
    return [x / norm for x in vector]


class FakeEmbedder:
    @property
    def model_id(self) -> str:
        return FAKE_MODEL_ID

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_embed_one(text) for text in texts]

    async def load(self) -> None:
        return None

    async def check(self) -> bool:
        return True
