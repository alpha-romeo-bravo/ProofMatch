"""Providers that read or write cassettes instead of calling a model."""

import asyncio
from pathlib import Path

from proofmatch.adapters.llm.cassettes import read_cassette, write_cassette
from proofmatch.application.ports import LLMProvider, StructuredRequest, StructuredResult

__all__ = ["RecordingLLMProvider", "ReplayLLMProvider"]


class ReplayLLMProvider:
    """Answers from recorded cassettes. A request with no cassette raises ``CassetteMiss``."""

    def __init__(self, cassette_dir: Path) -> None:
        self._directory = cassette_dir

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        return await asyncio.to_thread(read_cassette, self._directory, request)


class RecordingLLMProvider:
    """Calls ``inner`` and records each successful answer as a cassette.

    A failed call writes nothing. Recording a different answer for a request that already has
    one raises ``CassetteConflict`` and leaves the file as it was.
    """

    def __init__(self, inner: LLMProvider, cassette_dir: Path) -> None:
        self._inner = inner
        self._directory = cassette_dir

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        result = await self._inner.generate(request)
        await asyncio.to_thread(write_cassette, self._directory, request, result)
        return result
