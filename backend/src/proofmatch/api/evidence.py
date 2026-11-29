"""Evidence: what stands behind a claim that was shown.

A fact shows the field it states, a term shows the passage and the span that supports it, a
rationale shows the ranker's components and a simulation shows the figures worked out for it.
Evidence never changes once a claim exists, so a hit is cacheable by the one browser that asked.
"""

import hashlib
import json
from collections.abc import Mapping
from typing import Annotated, Literal, Self
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from proofmatch.api.errors import AppError, ProblemDetails
from proofmatch.api.session import CurrentSession, session_hash
from proofmatch.application.events import DecimalStr
from proofmatch.application.ports import (
    EvidenceReader,
    EvidenceSource,
    FactSource,
    PassageSource,
    RankingSource,
    SimulationSource,
)
from proofmatch.observability.context import bind_run

__all__ = [
    "CACHE_CONTROL",
    "ComponentName",
    "EvidenceResponse",
    "FieldEvidence",
    "PassageEvidence",
    "RankingComponent",
    "RankingEvidence",
    "SimulationEvidence",
    "build_evidence_router",
    "etag_matches",
    "etag_of",
]

_log = structlog.get_logger(__name__)

CACHE_CONTROL = "private, max-age=3600"

#: The ranker's score components, in the ranker's fixed order.
ComponentName = Literal["cost", "affordability", "term_fit", "certainty"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FieldEvidence(_Model):
    """A fact: the field behind it, named and worded by the server."""

    kind: Literal["field"]
    field_ref: str
    label: str
    value_text: str


class PassageEvidence(_Model):
    """A term: a passage of the product's own document and the span of it that supports the claim.

    ``evidence_start`` and ``evidence_end`` are offsets into ``content``.
    """

    kind: Literal["passage"]
    document_title: str
    product_version: int
    heading: str
    content: str
    evidence_start: int
    evidence_end: int

    @model_validator(mode="after")
    def _span_lies_inside_the_content(self) -> Self:
        if not 0 <= self.evidence_start < self.evidence_end <= len(self.content):
            raise ValueError("the supporting span must lie inside the content")
        return self


class RankingComponent(_Model):
    name: ComponentName
    value: DecimalStr


class RankingEvidence(_Model):
    """A rationale: the ranker's components for the offer."""

    kind: Literal["ranking"]
    components: list[RankingComponent]


class SimulationEvidence(_Model):
    """A simulation: the figures the server worked out for it, worded by the server."""

    kind: Literal["simulation"]
    term_months: int
    extra_monthly_text: str
    monthly_payment_text: str
    months_to_payoff: int
    total_interest_text: str


EvidenceResponse = Annotated[
    FieldEvidence | PassageEvidence | RankingEvidence | SimulationEvidence,
    Field(discriminator="kind"),
]

_RESPONSE: TypeAdapter[EvidenceResponse] = TypeAdapter(EvidenceResponse)


def etag_of(body: Mapping[str, object]) -> str:
    """A strong validator over the canonical JSON of ``body``."""
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f'"{hashlib.sha256(canonical.encode()).hexdigest()[:32]}"'


def etag_matches(if_none_match: str, etag: str) -> bool:
    """Whether an ``If-None-Match`` value names ``etag``: ``*``, or any entry of a list.

    A weak entry (``W/"..."``) matches a strong tag of the same value.
    """
    for entry in if_none_match.split(","):
        candidate = entry.strip().removeprefix("W/")
        if candidate == "*" or candidate == etag:
            return True
    return False


def _render(source: EvidenceSource) -> EvidenceResponse:
    match source:
        case FactSource():
            return FieldEvidence(
                kind="field",
                field_ref=source.field_ref,
                label=source.label,
                value_text=source.value_text,
            )
        case PassageSource():
            return PassageEvidence(
                kind="passage",
                document_title=source.document_title,
                product_version=source.product_version,
                heading=source.heading,
                content=source.content,
                evidence_start=source.evidence_start,
                evidence_end=source.evidence_end,
            )
        case RankingSource():
            return RankingEvidence(
                kind="ranking",
                components=[
                    RankingComponent.model_validate({"name": name, "value": value})
                    for name, value in source.components
                ],
            )
        case SimulationSource():
            return SimulationEvidence(
                kind="simulation",
                term_months=source.term_months,
                extra_monthly_text=source.extra_monthly_text,
                monthly_payment_text=source.monthly_payment_text,
                months_to_payoff=source.months_to_payoff,
                total_interest_text=source.total_interest_text,
            )


def get_evidence_reader(request: Request) -> EvidenceReader:
    reader: EvidenceReader = request.app.state.evidence_reader
    return reader


def build_evidence_router() -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["runs"])

    @router.get(
        "/runs/{run_id}/claims/{claim_id}/evidence",
        response_model=EvidenceResponse,
        responses={
            304: {"description": "The evidence has not changed"},
            404: {"model": ProblemDetails, "description": "Evidence not found"},
        },
    )
    async def get_evidence(
        run_id: UUID,
        claim_id: UUID,
        session_id: CurrentSession,
        reader: Annotated[EvidenceReader, Depends(get_evidence_reader)],
        if_none_match: Annotated[str | None, Header()] = None,
    ) -> Response:
        """The evidence behind one shown claim of the caller's own run."""
        source = await reader.evidence(session_id, run_id, claim_id)
        if source is None:
            raise AppError("evidence_not_found", 404, "Evidence not found")

        evidence = _render(source)
        body: dict[str, object] = _RESPONSE.dump_python(evidence, mode="json")
        etag = etag_of(body)
        headers = {"ETag": etag, "Cache-Control": CACHE_CONTROL, "Vary": "Cookie"}
        not_modified = if_none_match is not None and etag_matches(if_none_match, etag)

        bind_run(run_id)
        _log.info(
            "evidence.served",
            kind=evidence.kind,
            not_modified=not_modified,
            session_hash=session_hash(session_id),
        )
        if not_modified:
            return Response(status_code=304, headers=headers)
        return JSONResponse(body, headers=headers)

    return router
