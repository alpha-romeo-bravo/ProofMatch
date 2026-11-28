"""The requests of a run are the same every time, so a recorded run can be replayed."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from proofmatch.adapters.embeddings.fake_embedder import FakeEmbedder
from proofmatch.adapters.llm import build_provider
from proofmatch.adapters.llm.replay import RecordingLLMProvider
from proofmatch.seed.chunks import ingest_chunks
from proofmatch.seed.generator import generate_catalog
from tests.integration.example import MESSAGE
from tests.integration.flow import Stack, run_to_end

pytestmark = [pytest.mark.integration, pytest.mark.anyio]


def recorded(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.glob("*.json"))}


async def test_a_second_run_asks_the_model_exactly_what_the_first_did(
    build_stack: Callable[..., Any], make_settings: Callable[..., Any], tmp_path: Path
) -> None:
    provider = RecordingLLMProvider(build_provider(make_settings()), tmp_path)
    stack: Stack = await build_stack(provider=provider)

    first = await run_to_end(stack, {"message": MESSAGE}, "idem-key-0001")
    after_first = recorded(tmp_path)
    asked = len(stack.model.requests)

    # The passages get new identifiers, as they do when the catalog is loaded afresh.
    async with stack.engine.begin() as connection:
        await connection.execute(text("DELETE FROM claims"))
        await connection.execute(text("DELETE FROM document_chunks"))
    await ingest_chunks(stack.engine, generate_catalog(), FakeEmbedder())
    second = await run_to_end(stack, {"message": MESSAGE}, "idem-key-0002")

    assert first["status"] == second["status"] == "COMPLETED"
    assert len(after_first) == asked > 0
    assert len(stack.model.requests) == 2 * asked
    assert recorded(tmp_path) == after_first
