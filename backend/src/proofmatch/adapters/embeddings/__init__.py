"""Embedders and the choice between them."""

from typing import Protocol

from proofmatch.adapters.embeddings.fake_embedder import FakeEmbedder
from proofmatch.adapters.embeddings.fastembed_embedder import FastEmbedEmbedder
from proofmatch.application.ports import Embedder
from proofmatch.application.readiness import ReadinessProbe
from proofmatch.config.settings import Settings

__all__ = ["ProbedEmbedder", "build_embedder"]


class ProbedEmbedder(Embedder, ReadinessProbe, Protocol):
    """An embedder that can be loaded ahead of use and says whether it is ready to embed."""

    async def load(self) -> None:
        """Get ready to embed. Raises ``EmbedderUnavailable``."""
        ...


def build_embedder(settings: Settings) -> ProbedEmbedder:
    """The embedder the settings name."""
    if settings.embedder == "fake":
        return FakeEmbedder()
    return FastEmbedEmbedder(settings.embedder_cache_dir)
