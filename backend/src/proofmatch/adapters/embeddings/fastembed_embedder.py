"""Embeddings from a local model: no network call at run time once the model files are present.

Loading the model and embedding both run in a worker thread so the event loop stays free.
"""

import asyncio
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from proofmatch.application.ports import EmbedderUnavailable

__all__ = ["MODEL_ID", "FastEmbedEmbedder"]

MODEL_ID: Final = "BAAI/bge-small-en-v1.5"

#: Takes texts and yields one vector per text.
EmbedFunction = Callable[[Sequence[str]], Iterable[Any]]
Loader = Callable[[], EmbedFunction]


def _load_model(cache_dir: Path | None) -> EmbedFunction:
    from fastembed import TextEmbedding  # imported here: it pulls in the model runtime

    model = TextEmbedding(
        model_name=MODEL_ID, cache_dir=str(cache_dir) if cache_dir is not None else None
    )
    return model.embed


def _normalised(vector: Any) -> list[float]:
    values = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if norm == 0.0:
        raise ValueError("zero vector")
    return [float(x) for x in values / norm]


class FastEmbedEmbedder:
    def __init__(self, cache_dir: Path | None = None, *, loader: Loader | None = None) -> None:
        self._loader: Loader = loader or (lambda: _load_model(cache_dir))
        self._embed: EmbedFunction | None = None
        self._load_lock = asyncio.Lock()

    @property
    def model_id(self) -> str:
        return MODEL_ID

    async def load(self) -> None:
        """Load the model if it is not loaded yet. Raises ``EmbedderUnavailable``."""
        await self._model()

    async def check(self) -> bool:
        """Readiness: the model is loaded."""
        return self._embed is not None

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        embed = await self._model()
        batch = list(texts)

        def run() -> list[list[float]]:
            return [_normalised(vector) for vector in embed(batch)]

        try:
            vectors = await asyncio.to_thread(run)
        except Exception:
            # The cause is dropped on purpose: it may quote the text that was being embedded.
            raise EmbedderUnavailable("the embedding model failed to embed") from None
        if len(vectors) != len(batch):
            raise EmbedderUnavailable("the embedding model returned the wrong number of vectors")
        return vectors

    async def _model(self) -> EmbedFunction:
        if self._embed is not None:
            return self._embed
        async with self._load_lock:
            if self._embed is None:
                try:
                    self._embed = await asyncio.to_thread(self._loader)
                except Exception:
                    raise EmbedderUnavailable("the embedding model could not be loaded") from None
            return self._embed
