"""Helpers for tests that run whole runs through the API against the real database."""

import asyncio
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from proofmatch.adapters.executor.inprocess import InProcessRunExecutor
from proofmatch.adapters.partners.gateway import HttpPartnerGateway
from proofmatch.application.ports import LLMProvider, StructuredRequest, StructuredResult

TERMINAL = {"COMPLETED", "COMPLETED_DEGRADED", "FAILED", "CANCELLED"}
SETTLED = {*TERMINAL, "NEEDS_INPUT"}


class SpyProvider:
    """Passes every call to ``inner`` and keeps the requests it saw."""

    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.requests: list[StructuredRequest] = []

    @property
    def inner(self) -> LLMProvider:
        return self._inner

    def of(self, purpose: str) -> list[StructuredRequest]:
        """The requests seen for one purpose."""
        return [r for r in self.requests if r.purpose == purpose]

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.requests.append(request)
        return await self._inner.generate(request)


@dataclass
class Stack:
    app: FastAPI
    executor: InProcessRunExecutor
    engine: AsyncEngine
    gateway: HttpPartnerGateway
    simulator_client: httpx.AsyncClient
    model: SpyProvider = field(repr=False)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )


async def run_to_end(
    stack: Stack,
    body: dict[str, object],
    key: str = "idem-key-0001",
    *,
    stop_at: set[str] = TERMINAL,
    wait_s: float = 15,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Create a run and poll until its status is in ``stop_at``; return its snapshot.

    Pass ``client`` to keep the session that owns the run, for example to ask it questions.
    """
    if client is None:
        async with stack.client() as own:
            return await run_to_end(stack, body, key, stop_at=stop_at, wait_s=wait_s, client=own)
    created = await client.post("/v1/runs", json=body, headers={"Idempotency-Key": key})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    async with asyncio.timeout(wait_s):
        while True:
            snapshot: dict[str, Any] = (await client.get(f"/v1/runs/{run_id}")).json()
            if snapshot["status"] in stop_at:
                return snapshot
            await asyncio.sleep(0.02)


def events_of(snapshot: dict[str, Any], event_type: str) -> list[dict[str, Any]]:
    return [e["data"] for e in snapshot["events"] if e["type"] == event_type]


async def scalar(engine: AsyncEngine, sql: str, **params: Any) -> Any:
    async with engine.connect() as connection:
        return (await connection.execute(text(sql), params)).scalar_one()


async def released(stack: Stack, run_id: str) -> None:
    """Wait for the executor to let go of the run's lease."""
    async with asyncio.timeout(5):
        while True:
            held = await scalar(
                stack.engine, "SELECT lease_owner IS NOT NULL FROM runs WHERE id = :id", id=run_id
            )
            if not held:
                return
            await asyncio.sleep(0.02)


async def waiting_run(stack: Stack, message: str) -> dict[str, Any]:
    """Create a message run and wait until it asks for input and has let go of the run."""
    snapshot = await run_to_end(stack, {"message": message}, stop_at=SETTLED)
    await released(stack, snapshot["run_id"])
    return snapshot
