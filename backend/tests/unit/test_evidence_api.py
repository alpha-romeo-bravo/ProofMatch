"""The evidence endpoint: what each kind of claim shows, who may read it and how it is cached."""

import re
import uuid
from collections.abc import AsyncIterator, Callable
from decimal import Decimal
from typing import Any, get_args

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from proofmatch.api.app import create_app
from proofmatch.api.evidence import (
    ComponentName,
    PassageEvidence,
    etag_matches,
    etag_of,
)
from proofmatch.api.session import COOKIE_NAME, SessionId, session_hash, sign_session
from proofmatch.application.ports import (
    EvidenceSource,
    FactSource,
    PassageSource,
    RankingSource,
    SimulationSource,
)
from proofmatch.config.settings import Settings
from proofmatch.domain.claims import RANKING_COMPONENT_NAMES
from tests.conftest import VALID_SECRET, LogCapture

pytestmark = pytest.mark.anyio

SESSION = uuid.uuid4()
RUN = uuid.uuid4()
CLAIM = uuid.uuid4()
URL = f"/v1/runs/{RUN}/claims/{CLAIM}/evidence"
CONTENT = "Rates are fixed. There is no penalty for paying early. Fees are listed below."
START = CONTENT.index("There is no penalty")
END = START + len("There is no penalty for paying early.")

FACT = FactSource(field_ref="quote.apr", label="APR", value_text="15.61%")
PASSAGE = PassageSource(
    document_title="Personal loan terms",
    product_version=3,
    heading="Early payoff",
    content=CONTENT,
    evidence_start=START,
    evidence_end=END,
)
RANKING = RankingSource(
    components=(
        ("cost", Decimal("0.9123")),
        ("affordability", Decimal("1.0000")),
        ("certainty", Decimal("0.7000")),
    )
)


SIMULATION = SimulationSource(
    term_months=48,
    extra_monthly_text="$50.00",
    monthly_payment_text="$263.32",
    months_to_payoff=41,
    total_interest_text="$2,100.00",
)


class FakeEvidenceReader:
    def __init__(self, source: EvidenceSource | None) -> None:
        self.source = source
        self.calls: list[tuple[uuid.UUID, uuid.UUID, uuid.UUID]] = []

    async def evidence(
        self, session_id: uuid.UUID, run_id: uuid.UUID, claim_id: uuid.UUID
    ) -> EvidenceSource | None:
        self.calls.append((session_id, run_id, claim_id))
        return self.source


class Stack:
    def __init__(self, app: FastAPI, client: httpx.AsyncClient, reader: FakeEvidenceReader) -> None:
        self.app = app
        self.client = client
        self.reader = reader


Build = Callable[[EvidenceSource | None], Stack]


@pytest.fixture
async def build(make_settings: Callable[..., Settings]) -> AsyncIterator[Build]:
    clients: list[httpx.AsyncClient] = []

    def make(source: EvidenceSource | None) -> Stack:
        app = create_app(make_settings(), [])
        reader = FakeEvidenceReader(source)
        app.state.evidence_reader = reader
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            cookies={COOKIE_NAME: sign_session(VALID_SECRET, SessionId(SESSION))},
        )
        clients.append(client)
        return Stack(app, client, reader)

    try:
        yield make
    finally:
        for client in clients:
            await client.aclose()


async def test_a_fact_shows_its_label_and_value(build: Build) -> None:
    stack = build(FACT)

    response = await stack.client.get(URL)

    assert response.status_code == 200
    assert response.json() == {
        "kind": "field",
        "field_ref": "quote.apr",
        "label": "APR",
        "value_text": "15.61%",
    }


async def test_a_term_shows_its_passage_and_the_span_that_supports_it(build: Build) -> None:
    stack = build(PASSAGE)

    response = await stack.client.get(URL)

    body = response.json()
    assert body == {
        "kind": "passage",
        "document_title": "Personal loan terms",
        "product_version": 3,
        "heading": "Early payoff",
        "content": CONTENT,
        "evidence_start": START,
        "evidence_end": END,
    }
    assert body["content"][body["evidence_start"] : body["evidence_end"]] == (
        "There is no penalty for paying early."
    )


async def test_a_rationale_shows_the_ranking_components_in_order(build: Build) -> None:
    stack = build(RANKING)

    response = await stack.client.get(URL)

    assert response.json() == {
        "kind": "ranking",
        "components": [
            {"name": "cost", "value": "0.9123"},
            {"name": "affordability", "value": "1.0000"},
            {"name": "certainty", "value": "0.7000"},
        ],
    }


async def test_a_simulation_shows_the_figures_the_server_worked_out(build: Build) -> None:
    stack = build(SIMULATION)

    response = await stack.client.get(URL)

    assert response.status_code == 200
    assert response.json() == {
        "kind": "simulation",
        "term_months": 48,
        "extra_monthly_text": "$50.00",
        "monthly_payment_text": "$263.32",
        "months_to_payoff": 41,
        "total_interest_text": "$2,100.00",
    }


async def test_the_reader_is_asked_with_the_callers_session_and_both_ids(build: Build) -> None:
    stack = build(FACT)

    await stack.client.get(URL)

    assert stack.reader.calls == [(SESSION, RUN, CLAIM)]


async def test_a_caller_without_a_session_asks_as_a_new_one(build: Build) -> None:
    stack = build(None)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=stack.app), base_url="http://test"
    ) as anonymous:
        response = await anonymous.get(URL)

    assert response.status_code == 404
    assert len(stack.reader.calls) == 1
    assert stack.reader.calls[0][0] != SESSION


@pytest.mark.parametrize("source", [FACT, PASSAGE, RANKING])
async def test_a_hit_is_cacheable_by_the_one_browser_that_asked(
    build: Build, source: EvidenceSource
) -> None:
    stack = build(source)

    response = await stack.client.get(URL)

    assert response.headers["cache-control"] == "private, max-age=3600"
    assert response.headers["vary"] == "Cookie"
    assert re.fullmatch(r'"[0-9a-f]{32}"', response.headers["etag"])
    assert response.headers["content-type"] == "application/json"


async def test_the_etag_follows_the_content_and_nothing_else(build: Build) -> None:
    first = await build(FACT).client.get(URL)
    again = await build(FACT).client.get(f"/v1/runs/{uuid.uuid4()}/claims/{uuid.uuid4()}/evidence")
    other = await build(PASSAGE).client.get(URL)

    assert first.headers["etag"] == again.headers["etag"]
    assert first.headers["etag"] != other.headers["etag"]


async def test_a_matching_etag_is_a_304_without_a_body(build: Build) -> None:
    stack = build(PASSAGE)
    first = await stack.client.get(URL)

    response = await stack.client.get(URL, headers={"If-None-Match": first.headers["etag"]})

    assert response.status_code == 304
    assert response.content == b""
    assert response.headers["etag"] == first.headers["etag"]
    assert response.headers["cache-control"] == "private, max-age=3600"
    assert response.headers["vary"] == "Cookie"


async def test_a_mismatching_etag_is_a_full_answer(build: Build) -> None:
    stack = build(FACT)

    response = await stack.client.get(URL, headers={"If-None-Match": '"0123456789abcdef"'})

    assert response.status_code == 200
    assert response.json()["kind"] == "field"


async def test_every_miss_is_the_same_404(build: Build) -> None:
    stack = build(None)

    response = await stack.client.get(URL, headers={"If-None-Match": "*"})

    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["code"] == "evidence_not_found"
    assert body["title"] == "Evidence not found"
    assert body["status"] == 404
    assert (
        "cache-control" not in response.headers
        or "private" not in response.headers["cache-control"]
    )
    assert "etag" not in response.headers


@pytest.mark.parametrize(
    "url",
    [
        f"/v1/runs/not-a-uuid/claims/{CLAIM}/evidence",
        f"/v1/runs/{RUN}/claims/not-a-uuid/evidence",
    ],
)
async def test_ids_that_are_not_uuids_are_422(build: Build, url: str) -> None:
    stack = build(FACT)

    response = await stack.client.get(url)

    assert response.status_code == 422
    assert stack.reader.calls == []


async def test_only_get_is_allowed(build: Build) -> None:
    stack = build(FACT)

    response = await stack.client.post(URL)

    assert response.status_code == 405


async def test_serving_is_logged_without_any_content(build: Build, log_capture: LogCapture) -> None:
    stack = build(PASSAGE)
    first = await stack.client.get(URL)
    await stack.client.get(URL, headers={"If-None-Match": first.headers["etag"]})

    served = [r for r in log_capture.records if r["event"] == "evidence.served"]

    assert [(r["kind"], r["not_modified"]) for r in served] == [
        ("passage", False),
        ("passage", True),
    ]
    assert all(r["session_hash"] == session_hash(SessionId(SESSION)) for r in served)
    assert "paying early" not in log_capture.text
    assert "Early payoff" not in log_capture.text


# --- the pieces ---------------------------------------------------------------------------


def test_component_names_are_the_ranker_components_in_order() -> None:
    assert get_args(ComponentName) == RANKING_COMPONENT_NAMES


@pytest.mark.parametrize(
    ("header", "matches"),
    [
        ('"abc"', True),
        ('W/"abc"', True),
        ('"x", "abc"', True),
        ('"x","abc" , "y"', True),
        ("*", True),
        ('"abd"', False),
        ('"x", "y"', False),
        ("", False),
        ("abc", False),
    ],
)
def test_if_none_match_matching(header: str, matches: bool) -> None:
    assert etag_matches(header, '"abc"') is matches


def test_etag_ignores_key_order_and_spacing() -> None:
    a: dict[str, Any] = {"kind": "field", "label": "APR"}
    b: dict[str, Any] = {"label": "APR", "kind": "field"}
    assert etag_of(a) == etag_of(b)
    assert etag_of(a) != etag_of({"kind": "field", "label": "Term"})
    assert re.fullmatch(r'"[0-9a-f]{32}"', etag_of(a))


@pytest.mark.parametrize(("start", "end"), [(-1, 5), (5, 5), (6, 5), (0, len(CONTENT) + 1)])
def test_a_passage_span_must_lie_inside_the_content(start: int, end: int) -> None:
    with pytest.raises(ValidationError):
        PassageEvidence(
            kind="passage",
            document_title="t",
            product_version=1,
            heading="h",
            content=CONTENT,
            evidence_start=start,
            evidence_end=end,
        )
