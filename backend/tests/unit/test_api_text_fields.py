"""Every text field a client can receive is classified, so unverified text cannot slip in.

The OpenAPI document is walked for every property that can hold a string, in every schema a
response or event can use. Each such path must be listed below as ``server`` (written by the
server: codes, ids, field references, templates, labels, rendered values), ``catalog`` (product
document text served as it is stored), ``user`` (redacted text the person wrote, echoed back to
them) or ``verified`` (the one field that carries a claim's text). A new text field fails the test
until somebody decides which it is.
"""

import copy
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

import pytest
from fastapi import FastAPI
from pydantic import BaseModel

from proofmatch.api.app import create_app
from proofmatch.config.settings import Settings

type Document = Mapping[str, Any]
type Kind = Literal["server", "catalog", "user", "verified"]

_REF = "#/components/schemas/"
_AUTOMATIC_FORMATS = {"uuid", "date-time"}

ALLOWED: dict[str, Kind] = {
    # Written by the server: ids, codes, field references, labels and rendered values.
    "ClaimBlockedData.quote_id": "server",
    "ExplanationVerifiedData.quote_id": "server",
    "FieldEvidence.field_ref": "server",
    "FieldEvidence.label": "server",
    "FieldEvidence.value_text": "server",
    "FieldProblem.loc[]": "server",
    "FieldProblem.type": "server",
    "InputChoice.label": "server",
    "InputChoice.value": "server",
    "InputQuestion.field": "server",
    "InputQuestion.prompt": "server",
    "IntentChip.field": "server",
    "IntentChip.label": "server",
    "IntentChip.value": "server",
    "OfferSummary.apr": "server",
    "OfferSummary.partner_key": "server",
    "OfferSummary.quote_id": "server",
    "OfferSummary.score_components{}": "server",
    "PartnerContact.partner_key": "server",
    "PartnerFailedData.partner_key": "server",
    "PartnerFailedData.reason_code": "server",
    "PartnerRespondedData.partner_key": "server",
    "ProblemDetails.code": "server",
    "ProblemDetails.request_id": "server",
    "ProblemDetails.title": "server",
    "ProblemDetails.type": "server",
    "QuestionAnswer.message": "server",
    "RankingComponent.value": "server",
    "ReasonCount.reason_code": "server",
    "RunCompletedData.degraded_reasons[]": "server",
    "RunFailedData.code": "server",
    "RunSnapshotResponse.degraded_reasons[]": "server",
    "SimulationEvidence.extra_monthly_text": "server",
    "SimulationEvidence.monthly_payment_text": "server",
    "SimulationEvidence.total_interest_text": "server",
    "ValidationError.loc[]": "server",
    "ValidationError.msg": "server",
    "ValidationError.type": "server",
    "VerifiedClaimOut.chunk_id": "server",
    "VerifiedClaimOut.claim_id": "server",
    "VerifiedClaimOut.field_ref": "server",
    # Catalog names and product document text, served as stored.
    "OfferSummary.partner_display_name": "catalog",
    "PartnerContact.display_name": "catalog",
    "PartnerFailedData.display_name": "catalog",
    "PartnerRespondedData.display_name": "catalog",
    "PassageEvidence.content": "catalog",
    "PassageEvidence.document_title": "catalog",
    "PassageEvidence.heading": "catalog",
    # What the person wrote, with personal details masked, shown back to them.
    "QuestionAnswer.question": "user",
    # The one field that carries model-written text, and only after verification.
    "VerifiedClaimOut.text": "verified",
}


def _components(document: Document) -> Mapping[str, Any]:
    components: Mapping[str, Any] = document.get("components", {}).get("schemas", {})
    return components


def _target(ref: str, document: Document) -> Any:
    return _components(document)[ref.removeprefix(_REF)]


def _is_object(schema: Mapping[str, Any]) -> bool:
    return schema.get("type") == "object" or "properties" in schema


def _is_text(schema: Mapping[str, Any]) -> bool:
    kinds = schema.get("type")
    return kinds == "string" or (isinstance(kinds, list) and "string" in kinds)


def _is_automatic(schema: Mapping[str, Any]) -> bool:
    """A string that can only be one of a fixed set of values, an id or a timestamp."""
    return "enum" in schema or "const" in schema or schema.get("format") in _AUTOMATIC_FORMATS


def _visit(schema: Any, path: str, document: Document, found: set[str]) -> None:
    """Add ``path`` to ``found`` for every branch of ``schema`` that is free text.

    A reference to an object stops the walk: that object is a root of its own.
    """
    if not isinstance(schema, Mapping):
        return
    if "$ref" in schema:
        target = _target(schema["$ref"], document)
        if not _is_object(target):
            _visit(target, path, document, found)
        return
    for key in ("anyOf", "oneOf", "allOf"):
        for branch in schema.get(key, ()):
            _visit(branch, path, document, found)
    if _is_text(schema) and not _is_automatic(schema):
        found.add(path)
    if "items" in schema:
        _visit(schema["items"], f"{path}[]", document, found)
    for name, child in schema.get("properties", {}).items():
        _visit(child, f"{path}.{name}", document, found)
    if isinstance(schema.get("additionalProperties"), Mapping):
        _visit(schema["additionalProperties"], f"{path}{{}}", document, found)


def _refs(node: Any) -> set[str]:
    if isinstance(node, Mapping):
        here = {node["$ref"].removeprefix(_REF)} if "$ref" in node else set()
        return here.union(*(_refs(value) for value in node.values()))
    if isinstance(node, list):
        return set().union(*(_refs(value) for value in node))
    return set()


def _reachable(start: set[str], document: Document) -> set[str]:
    seen: set[str] = set()
    pending = [name for name in start if name in _components(document)]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        pending.extend(_refs(_components(document)[name]) - seen)
    return seen


def _bodies(document: Document, section: str) -> list[tuple[str, Any]]:
    """The inline or referenced schemas of every request body or response, with a label."""
    found: list[tuple[str, Any]] = []
    for route, methods in document.get("paths", {}).items():
        for method, operation in methods.items():
            if section == "requestBody":
                containers = {"request": operation.get("requestBody", {})}
            else:
                containers = {
                    str(status): response
                    for status, response in operation.get("responses", {}).items()
                }
            for status, container in containers.items():
                for media in container.get("content", {}).values():
                    if "schema" in media:
                        found.append((f"{method.upper()} {route} {status}", media["schema"]))
    return found


def text_paths(document: Document) -> set[str]:
    """Every path of a property of a response or event that can hold free text.

    Names are ``Model.field``; ``[]`` follows an array and ``{}`` follows a map of values.
    Strings that are an enum, a constant, a UUID or a timestamp are not free text. Models that
    only requests use are not walked.
    """
    answered = _reachable(
        set().union(*(_refs(schema) for _, schema in _bodies(document, "responses")))
        | {"RunEvent"},
        document,
    )
    asked = _reachable(
        set().union(*(_refs(schema) for _, schema in _bodies(document, "requestBody"))), document
    )
    found: set[str] = set()
    for name, schema in _components(document).items():
        if name in asked and name not in answered:
            continue
        if _is_object(schema) or "oneOf" in schema or "anyOf" in schema:
            _visit(schema, name, document, found)
    for label, schema in _bodies(document, "responses"):
        if "$ref" not in schema:
            _visit(schema, label, document, found)
    return found


def unclassified(document: Document, allowed: Mapping[str, str]) -> set[str]:
    return text_paths(document) - allowed.keys()


def stale(document: Document, allowed: Mapping[str, str]) -> set[str]:
    return allowed.keys() - text_paths(document)


@pytest.fixture(scope="module")
def document() -> Document:
    settings = Settings(
        _env_file=None,
        env="test",
        database_url="postgresql+asyncpg://placeholder:placeholder@localhost:5432/placeholder",
        redis_url="redis://localhost:6379/0",
        partner_sim_url="http://localhost:8100",
        session_secret="x" * 32,
    )
    return create_app(settings, []).openapi()


def test_every_text_field_of_the_api_is_classified(document: Document) -> None:
    assert sorted(unclassified(document, ALLOWED)) == []


def test_no_classification_outlives_its_field(document: Document) -> None:
    assert sorted(stale(document, ALLOWED)) == []


def test_only_the_text_of_a_verified_claim_is_verified() -> None:
    assert [path for path, kind in ALLOWED.items() if kind == "verified"] == [
        "VerifiedClaimOut.text"
    ]
    assert set(ALLOWED.values()) <= {"server", "catalog", "user", "verified"}


def test_only_the_question_a_person_asked_is_their_own_text() -> None:
    assert [path for path, kind in ALLOWED.items() if kind == "user"] == ["QuestionAnswer.question"]


def test_the_wording_of_a_decline_and_of_a_simulation_is_written_by_the_server() -> None:
    assert ALLOWED["QuestionAnswer.message"] == "server"
    simulation = {path: kind for path, kind in ALLOWED.items() if path.startswith("SimulationEv")}
    assert set(simulation.values()) == {"server"}
    assert len(simulation) == 3


# --- the guard itself ---------------------------------------------------------------------


class _Leaky(BaseModel):
    note: str


class _Nested(BaseModel):
    text: str


class _Deep(BaseModel):
    nested: _Nested
    notes: list[str]
    labels: dict[str, str]
    maybe: str | None = None
    ok_id: UUID
    ok_kind: Literal["a", "b"]
    ok_const: Literal["x"]
    amount: Decimal


def _document_of(model: type[BaseModel]) -> Document:
    app = FastAPI()

    @app.get("/probe", response_model=model)
    def probe() -> Any:
        raise NotImplementedError

    return app.openapi()


def test_a_new_string_field_is_reported_until_it_is_classified() -> None:
    document = _document_of(_Leaky)

    assert unclassified(document, {}) == {"_Leaky.note"}
    assert unclassified(document, {"_Leaky.note": "server"}) == set()


def test_strings_in_arrays_maps_nested_models_and_optional_fields_are_reported() -> None:
    document = _document_of(_Deep)

    assert unclassified(document, {}) == {
        "_Nested.text",
        "_Deep.notes[]",
        "_Deep.labels{}",
        "_Deep.maybe",
        "_Deep.amount",
    }


def test_enums_constants_ids_and_timestamps_need_no_classification() -> None:
    paths = text_paths(_document_of(_Deep))

    assert not {path for path in paths if ".ok_" in path}


def test_a_classification_for_a_field_that_is_gone_is_reported() -> None:
    document = _document_of(_Leaky)

    assert stale(document, {"_Leaky.note": "server", "_Leaky.gone": "server"}) == {"_Leaky.gone"}


def test_a_model_only_a_request_uses_is_not_walked() -> None:
    app = FastAPI()

    @app.post("/probe", response_model=_Nested)
    def probe(body: _Leaky) -> Any:
        raise NotImplementedError

    paths = text_paths(app.openapi())

    assert "_Nested.text" in paths
    assert "_Leaky.note" not in paths


def test_a_new_field_on_the_answer_to_a_question_is_reported(document: Document) -> None:
    changed = copy.deepcopy(dict(document))
    changed["components"]["schemas"]["QuestionAnswer"]["properties"]["note"] = {"type": "string"}

    assert unclassified(changed, ALLOWED) == {"QuestionAnswer.note"}


def test_a_new_text_field_on_the_simulation_evidence_is_reported(document: Document) -> None:
    changed = copy.deepcopy(dict(document))
    changed["components"]["schemas"]["SimulationEvidence"]["properties"]["summary"] = {
        "type": "string"
    }

    assert unclassified(changed, ALLOWED) == {"SimulationEvidence.summary"}


def test_a_new_field_on_a_real_response_model_is_reported(document: Document) -> None:
    changed = copy.deepcopy(dict(document))
    changed["components"]["schemas"]["VerifiedClaimOut"]["properties"]["summary"] = {
        "type": "string"
    }

    assert unclassified(changed, ALLOWED) == {"VerifiedClaimOut.summary"}
