from collections.abc import Callable
from typing import Any, get_args

from proofmatch.api.app import create_app
from proofmatch.application.events import RunEvent
from proofmatch.config.settings import Settings


def _schemas(make_settings: Callable[..., Settings]) -> dict[str, Any]:
    components: dict[str, Any] = create_app(make_settings(), []).openapi()["components"]
    return dict(components["schemas"])


def test_openapi_contains_run_event_components(make_settings: Callable[..., Settings]) -> None:
    schemas = _schemas(make_settings)
    variants = get_args(get_args(RunEvent)[0])
    assert variants
    for variant in variants:
        assert variant.__name__ in schemas
    for name in ("RunEvent", "OfferSummary", "IntentChip", "RunStatusData", "RunFailedData"):
        assert name in schemas


def test_run_event_is_a_discriminated_union_of_component_refs(
    make_settings: Callable[..., Settings],
) -> None:
    run_event = _schemas(make_settings)["RunEvent"]
    variants = get_args(get_args(RunEvent)[0])
    refs = {item["$ref"] for item in run_event["oneOf"]}
    assert refs == {f"#/components/schemas/{v.__name__}" for v in variants}
    assert run_event["discriminator"]["propertyName"] == "type"
    assert set(run_event["discriminator"]["mapping"]) == {
        "run.status",
        "redaction.applied",
        "intent.parsed",
        "input.requested",
        "partners.contacted",
        "partner.responded",
        "partner.failed",
        "offers.ranked",
        "run.completed",
        "run.failed",
        "explanation.verified",
        "claim.blocked",
    }


def test_apr_is_a_string_and_money_is_integer_in_the_schema(
    make_settings: Callable[..., Settings],
) -> None:
    props = _schemas(make_settings)["OfferSummary"]["properties"]
    assert props["apr"]["type"] == "string"
    for name in ("monthly_payment_cents", "total_cost_cents", "net_received_cents"):
        assert props[name]["type"] == "integer"
    assert props["match_status"]["enum"] == ["likely", "possible"]


def test_no_dangling_refs(make_settings: Callable[..., Settings]) -> None:
    schemas = _schemas(make_settings)

    def refs(node: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                found.add(ref)
            for value in node.values():
                found |= refs(value)
        elif isinstance(node, list):
            for value in node:
                found |= refs(value)
        return found

    for ref in refs(schemas):
        assert ref.startswith("#/components/schemas/")
        assert ref.removeprefix("#/components/schemas/") in schemas


def test_the_claim_events_are_in_the_schema_and_blocked_claims_have_no_text(
    make_settings: Callable[..., Settings],
) -> None:
    schemas = _schemas(make_settings)
    claim = schemas["VerifiedClaimOut"]
    assert set(claim["properties"]) == {"claim_id", "kind", "text", "field_ref", "chunk_id"}
    assert set(claim["required"]) == {"claim_id", "kind", "text"}
    assert claim["properties"]["kind"]["enum"] == ["fact", "term", "rationale"]
    assert schemas["ExplanationVerifiedData"]["required"] == ["quote_id", "claims"]
    blocked = schemas["ClaimBlockedData"]
    assert set(blocked["properties"]) == {"quote_id", "kind", "reason"}
    assert blocked["additionalProperties"] is False
    assert set(schemas["BlockReason"]["enum"]) == {
        "bad_reference",
        "not_grounded",
        "number_not_in_quote",
        "banned_phrase",
        "rationale_policy",
        "judge_unsupported",
        "judge_contradicted",
        "judge_unavailable",
    }
