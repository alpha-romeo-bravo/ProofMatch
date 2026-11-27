"""The deterministic embedder used where no model may be downloaded."""

import math
from collections.abc import Sequence

import pytest

from proofmatch.adapters.embeddings.fake_embedder import FakeEmbedder

pytestmark = pytest.mark.anyio


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_vectors_have_384_dimensions_and_unit_length() -> None:
    vectors = await FakeEmbedder().embed(["a late fee applies", "no prepayment penalty", ""])
    assert len(vectors) == 3
    for vector in vectors:
        assert len(vector) == 384
        assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, abs_tol=1e-9)


async def test_same_text_gives_the_same_vector_across_instances() -> None:
    first = await FakeEmbedder().embed(["An origination fee of 3%."])
    second = await FakeEmbedder().embed(["An origination fee of 3%."])
    assert first == second


async def test_batches_and_single_texts_agree() -> None:
    embedder = FakeEmbedder()
    batch = await embedder.embed(["one fee", "two fees"])
    alone = await embedder.embed(["two fees"])
    assert batch[1] == alone[0]


async def test_case_and_punctuation_do_not_change_the_vector() -> None:
    embedder = FakeEmbedder()
    [plain, shouted] = await embedder.embed(["late fee applies", "Late FEE, applies!"])
    assert plain == shouted


async def test_texts_that_share_words_are_closer_than_unrelated_texts() -> None:
    [query, related, unrelated] = await FakeEmbedder().embed(
        [
            "is there a late payment fee",
            "a late payment fee of 25 dollars applies after ten days",
            "funds are sent by bank transfer on a business day",
        ]
    )
    assert _cosine(query, related) > _cosine(query, unrelated) + 0.2


async def test_different_texts_give_different_vectors() -> None:
    [first, second] = await FakeEmbedder().embed(["origination fee", "prepayment penalty"])
    assert first != second


async def test_no_texts_give_no_vectors() -> None:
    assert await FakeEmbedder().embed([]) == []


def test_model_id_names_the_fake() -> None:
    assert FakeEmbedder().model_id == "fake-hash-384"
