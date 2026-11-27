"""The model-backed embedder, run against a stand-in for the model (nothing is downloaded)."""

import math
from collections.abc import Iterable, Sequence

import pytest

from proofmatch.adapters.embeddings.fastembed_embedder import MODEL_ID, FastEmbedEmbedder
from proofmatch.application.ports import EmbedderUnavailable

pytestmark = pytest.mark.anyio

_PRIVATE_TEXT = "text that must never appear in an error message"


class _Loader:
    """Counts loads and hands out a model that returns fixed, unnormalised vectors."""

    def __init__(self, *, fail_first: int = 0, fail_embed: bool = False) -> None:
        self.calls = 0
        self._fail_first = fail_first
        self._fail_embed = fail_embed

    def __call__(self) -> "_Model":
        self.calls += 1
        if self.calls <= self._fail_first:
            raise OSError("no network")
        return _Model(self._fail_embed)


class _Model:
    def __init__(self, fail: bool) -> None:
        self._fail = fail

    def __call__(self, texts: Sequence[str]) -> Iterable[list[float]]:
        if self._fail:
            raise RuntimeError(f"cannot embed {texts[0]}")
        return ([3.0, 4.0] + [0.0] * 382 for _ in texts)


async def test_model_id_is_the_model_name() -> None:
    assert FastEmbedEmbedder(loader=_Loader()).model_id == MODEL_ID == "BAAI/bge-small-en-v1.5"


async def test_vectors_are_normalised() -> None:
    embedder = FastEmbedEmbedder(loader=_Loader())
    [vector] = await embedder.embed(["anything"])
    assert math.isclose(sum(x * x for x in vector), 1.0, abs_tol=1e-9)
    assert vector[:2] == pytest.approx([0.6, 0.8])


async def test_the_model_loads_once_and_readiness_follows() -> None:
    loader = _Loader()
    embedder = FastEmbedEmbedder(loader=loader)
    assert await embedder.check() is False
    await embedder.load()
    await embedder.load()
    await embedder.embed(["a"])
    assert loader.calls == 1
    assert await embedder.check() is True


async def test_no_texts_do_not_load_the_model() -> None:
    loader = _Loader()
    assert await FastEmbedEmbedder(loader=loader).embed([]) == []
    assert loader.calls == 0


async def test_a_failed_load_is_retried_on_first_use() -> None:
    loader = _Loader(fail_first=1)
    embedder = FastEmbedEmbedder(loader=loader)
    with pytest.raises(EmbedderUnavailable):
        await embedder.load()
    assert await embedder.check() is False
    assert len(await embedder.embed(["a", "b"])) == 2
    assert await embedder.check() is True


async def test_a_load_failure_is_reported_as_unavailable() -> None:
    embedder = FastEmbedEmbedder(loader=_Loader(fail_first=5))
    with pytest.raises(EmbedderUnavailable):
        await embedder.embed(["a"])


async def test_an_embedding_failure_does_not_leak_the_text() -> None:
    embedder = FastEmbedEmbedder(loader=_Loader(fail_embed=True))
    with pytest.raises(EmbedderUnavailable) as caught:
        await embedder.embed([_PRIVATE_TEXT])
    assert _PRIVATE_TEXT not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True
