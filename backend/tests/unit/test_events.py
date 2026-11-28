import json
import uuid
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from proofmatch.application.events import (
    SCHEMA_VERSION,
    ClaimBlockedData,
    ClaimBlockedEvent,
    ExplanationVerifiedData,
    ExplanationVerifiedEvent,
    InputChoice,
    InputQuestion,
    InputRequestedData,
    InputRequestedEvent,
    IntentChip,
    IntentParsedData,
    IntentParsedEvent,
    NoMatch,
    OffersRankedData,
    OffersRankedEvent,
    OfferSummary,
    PartnerContact,
    PartnerFailedData,
    PartnerFailedEvent,
    PartnerRespondedData,
    PartnerRespondedEvent,
    PartnersContactedData,
    PartnersContactedEvent,
    RedactionAppliedData,
    RedactionAppliedEvent,
    RedactionCount,
    RunCompletedData,
    RunCompletedEvent,
    RunEvent,
    RunFailedData,
    RunFailedEvent,
    RunStatusData,
    RunStatusEvent,
    VerifiedClaimOut,
    verified_claim_out,
)
from proofmatch.application.ports import NewEvent
from proofmatch.application.runs import normalise_event
from proofmatch.domain.claims import OfferFacts, fact_claims
from proofmatch.domain.loan_math import price_loan
from proofmatch.domain.redaction import RedactionType
from proofmatch.domain.run_state import RunStatus
from proofmatch.domain.verifier import BlockReason

RUN_ID = uuid.UUID("0190f3a2-7b1c-7a55-8f3e-2d4c5b6a7e88")
AT = datetime(2026, 11, 27, 9, 30, tzinfo=UTC)
ADAPTER: TypeAdapter[Any] = TypeAdapter(RunEvent)


def _offer(**overrides: Any) -> OfferSummary:
    values: dict[str, Any] = {
        "quote_id": "q_1",
        "rank": 1,
        "partner_key": "demo_a",
        "partner_display_name": "Demo lender A",
        "monthly_payment_cents": 33214,
        "total_cost_cents": 1195704,
        "net_received_cents": 780000,
        "apr": Decimal("15.605"),
        "term_months": 36,
        "match_status": "likely",
        "sponsored": False,
    }
    values.update(overrides)
    return OfferSummary(**values)


def _envelope(seq: int = 1) -> dict[str, Any]:
    return {"seq": seq, "run_id": RUN_ID, "at": AT}


ALL_EVENTS: list[Any] = [
    RunStatusEvent(**_envelope(), type="run.status", data=RunStatusData(status=RunStatus.PARSING)),
    IntentParsedEvent(
        **_envelope(2),
        type="intent.parsed",
        data=IntentParsedData(fields=[IntentChip(field="amount", label="Amount", value="$8,000")]),
    ),
    PartnerRespondedEvent(
        **_envelope(3),
        type="partner.responded",
        data=PartnerRespondedData(
            partner_key="demo_a", display_name="Demo lender A", latency_ms=150
        ),
    ),
    PartnerFailedEvent(
        **_envelope(4),
        type="partner.failed",
        data=PartnerFailedData(
            partner_key="demo_f", display_name="Demo lender F", reason_code="timeout"
        ),
    ),
    OffersRankedEvent(
        **_envelope(5), type="offers.ranked", data=OffersRankedData(offers=[_offer()])
    ),
    RunCompletedEvent(
        **_envelope(6),
        type="run.completed",
        data=RunCompletedData(
            status=RunStatus.COMPLETED_DEGRADED, degraded_reasons=["partner_unavailable"]
        ),
    ),
    RunFailedEvent(
        **_envelope(7),
        type="run.failed",
        data=RunFailedData(code="internal_error", retryable=True),
    ),
    InputRequestedEvent(
        **_envelope(9),
        type="input.requested",
        data=InputRequestedData(
            questions=[
                InputQuestion(
                    field="credit_band",
                    prompt="How would you describe your credit?",
                    kind="choice",
                    choices=[InputChoice(value="fair", label="Fair")],
                ),
                InputQuestion(field="state", prompt="Which state?", kind="state", choices=[]),
            ]
        ),
    ),
    PartnersContactedEvent(
        **_envelope(8),
        type="partners.contacted",
        data=PartnersContactedData(
            partners=[PartnerContact(partner_key="demo_a", display_name="Demo lender A")]
        ),
    ),
    RedactionAppliedEvent(
        **_envelope(2),
        type="redaction.applied",
        data=RedactionAppliedData(
            types=[
                RedactionCount(type=RedactionType.EMAIL, count=1),
                RedactionCount(type=RedactionType.PHONE, count=2),
            ]
        ),
    ),
    ExplanationVerifiedEvent(
        **_envelope(10),
        type="explanation.verified",
        data=ExplanationVerifiedData(
            quote_id="q_1",
            claims=[
                VerifiedClaimOut(
                    claim_id="c_1",
                    kind="fact",
                    text="The APR is 15.61%.",
                    field_ref="quote.apr",
                ),
                VerifiedClaimOut(
                    claim_id="c_2",
                    kind="term",
                    text="A late fee applies after ten days.",
                    chunk_id="k_1",
                ),
            ],
        ),
    ),
    ClaimBlockedEvent(
        **_envelope(11),
        type="claim.blocked",
        data=ClaimBlockedData(quote_id="q_1", kind="term", reason=BlockReason.NOT_GROUNDED),
    ),
]


def test_schema_version_is_one() -> None:
    assert SCHEMA_VERSION == 1


@pytest.mark.parametrize("event", ALL_EVENTS, ids=lambda e: str(e.type))
def test_event_round_trip(event: Any) -> None:
    dumped_json = ADAPTER.dump_json(event)
    assert ADAPTER.validate_json(dumped_json) == event
    dumped_python = ADAPTER.dump_python(event, mode="json")
    assert ADAPTER.validate_python(dumped_python) == event


def test_envelope_has_exactly_the_documented_keys() -> None:
    body = json.loads(ADAPTER.dump_json(ALL_EVENTS[0]))
    assert set(body) == {"seq", "type", "run_id", "at", "data"}
    assert body["at"] == "2026-11-27T09:30:00Z"
    assert body["run_id"] == str(RUN_ID)


def test_every_variant_is_covered() -> None:
    variants = get_args(get_args(RunEvent)[0])
    assert {type(e) for e in ALL_EVENTS} == set(variants)


def test_unknown_type_is_rejected() -> None:
    body = json.loads(ADAPTER.dump_json(ALL_EVENTS[0]))
    body["type"] = "heartbeat"
    with pytest.raises(ValidationError):
        ADAPTER.validate_python(body)


def test_extra_fields_are_rejected() -> None:
    body = json.loads(ADAPTER.dump_json(ALL_EVENTS[0]))
    body["data"]["unexpected"] = "x"
    with pytest.raises(ValidationError):
        ADAPTER.validate_python(body)


def test_apr_serialised_as_string() -> None:
    offer = _offer(apr=Decimal("15.605"))
    assert offer.model_dump(mode="json")["apr"] == "15.605"
    assert json.loads(offer.model_dump_json())["apr"] == "15.605"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Decimal("1E+2"), "100"),
        (Decimal("15.50"), "15.50"),
        (Decimal("0.000001"), "0.000001"),
        (Decimal("-0.5"), "-0.5"),
    ],
)
def test_apr_has_no_exponent(value: Decimal, expected: str) -> None:
    assert _offer(apr=value).model_dump(mode="json")["apr"] == expected


def test_apr_accepts_string_and_decimal() -> None:
    assert _offer(apr="15.605").apr == Decimal("15.605")
    assert _offer(apr=Decimal("15.605")).apr == Decimal("15.605")


@pytest.mark.parametrize("bad", [15.605, 15, True, "abc", "1e3", " 15.6", "NaN", "Infinity", None])
def test_apr_rejects_floats_ints_and_malformed_text(bad: Any) -> None:
    with pytest.raises(ValidationError):
        _offer(apr=bad)


def test_apr_rejects_non_finite_decimal() -> None:
    with pytest.raises(ValidationError):
        _offer(apr=Decimal("NaN"))


@pytest.mark.parametrize(
    "field", ["monthly_payment_cents", "total_cost_cents", "net_received_cents"]
)
@pytest.mark.parametrize("bad", [332.14, 332.0, True, "332", -1])
def test_money_rejects_float_bool_text_and_negative(field: str, bad: Any) -> None:
    with pytest.raises(ValidationError):
        _offer(**{field: bad})


def test_money_rejects_float_in_json_too() -> None:
    body = json.loads(ADAPTER.dump_json(ALL_EVENTS[4]))
    body["data"]["offers"][0]["monthly_payment_cents"] = 332.14
    with pytest.raises(ValidationError):
        ADAPTER.validate_json(json.dumps(body))


def test_match_status_never_approved() -> None:
    with pytest.raises(ValidationError):
        _offer(match_status="approved")
    assert _offer(match_status="possible").match_status == "possible"


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RunStatusEvent(
            seq=1,
            type="run.status",
            run_id=RUN_ID,
            at=datetime(2026, 11, 27, 9, 30),
            data=RunStatusData(status=RunStatus.PARSING),
        )


def test_other_offsets_are_normalised_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    event = RunStatusEvent(
        seq=1,
        type="run.status",
        run_id=RUN_ID,
        at=datetime(2026, 11, 27, 11, 30, tzinfo=plus_two),
        data=RunStatusData(status=RunStatus.PARSING),
    )
    assert event.at.utcoffset() == timedelta(0)
    assert json.loads(event.model_dump_json())["at"] == "2026-11-27T09:30:00Z"


def test_run_id_must_be_a_uuid() -> None:
    with pytest.raises(ValidationError):
        RunStatusEvent(
            seq=1,
            type="run.status",
            run_id="not-a-uuid",
            at=AT,
            data=RunStatusData(status=RunStatus.PARSING),
        )


@pytest.mark.parametrize("seq", [0, -1, 1.5, True])
def test_seq_must_be_a_positive_integer(seq: Any) -> None:
    with pytest.raises(ValidationError):
        RunStatusEvent(
            seq=seq,
            type="run.status",
            run_id=RUN_ID,
            at=AT,
            data=RunStatusData(status=RunStatus.PARSING),
        )


def test_completed_status_must_be_a_completed_state() -> None:
    with pytest.raises(ValidationError):
        RunCompletedData(status=RunStatus.FAILED, degraded_reasons=[])
    assert RunCompletedData(status=RunStatus.COMPLETED, degraded_reasons=[]).degraded_reasons == []


def test_models_are_immutable() -> None:
    with pytest.raises(ValidationError):
        _offer().rank = 2  # type: ignore[misc]


def test_offer_summary_carries_partner_key_and_optional_score_components() -> None:
    plain = _offer()
    assert plain.partner_key == "demo_a"
    assert plain.score_components is None
    scored = _offer(score_components={"cost": "0.9", "certainty": Decimal("1")})
    assert scored.model_dump(mode="json")["score_components"] == {"cost": "0.9", "certainty": "1"}


@pytest.mark.parametrize("bad", [0.5, 1, "abc", "1e3"])
def test_score_components_must_be_decimal_strings(bad: Any) -> None:
    with pytest.raises(ValidationError):
        _offer(score_components={"cost": bad})


def test_no_match_is_optional_on_completed_and_lists_reason_counts() -> None:
    plain = RunCompletedData(status=RunStatus.COMPLETED, degraded_reasons=[])
    assert plain.no_match is None
    empty = RunCompletedData.model_validate(
        {
            "status": "COMPLETED",
            "degraded_reasons": [],
            "no_match": {"reason_counts": [{"reason_code": "state", "count": 40}]},
        }
    )
    assert empty.no_match == NoMatch.model_validate(
        {"reason_counts": [{"reason_code": "state", "count": 40}]}
    )
    with pytest.raises(ValidationError):
        RunCompletedData.model_validate(
            {
                "status": "COMPLETED",
                "degraded_reasons": [],
                "no_match": {"reason_counts": [{"reason_code": "state", "count": -1}]},
            }
        )


def test_stored_payloads_leave_out_absent_optional_fields() -> None:
    stored = normalise_event(
        RUN_ID,
        1,
        AT,
        NewEvent("run.completed", {"status": "COMPLETED", "degraded_reasons": []}),
    )
    assert dict(stored.data) == {"status": "COMPLETED", "degraded_reasons": []}


def test_partners_contacted_may_be_empty() -> None:
    assert PartnersContactedData(partners=[]).partners == []


def test_redaction_applied_carries_types_and_counts_only() -> None:
    stored = normalise_event(
        RUN_ID,
        2,
        AT,
        NewEvent(type="redaction.applied", data={"types": [{"type": "phone", "count": 2}]}),
    )
    assert stored.data == {"types": [{"type": "phone", "count": 2}]}


@pytest.mark.parametrize(
    "data",
    [
        {"types": [{"type": "phone", "count": 0}]},
        {"types": [{"type": "passport", "count": 1}]},
        {"types": [{"type": "phone", "count": 1, "value": "512-555-0100"}]},
        {"types": [{"type": "phone", "count": 1}], "text": "call me"},
    ],
)
def test_redaction_applied_rejects_other_shapes(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        normalise_event(RUN_ID, 2, AT, NewEvent(type="redaction.applied", data=data))


def _quote_facts() -> OfferFacts:
    figures = price_loan(800_000, Decimal("12"), Decimal("0"), 36)
    return OfferFacts(
        quote_id=uuid.UUID(int=5), figures=figures, prepayment_penalty=False, late_fee_cents=2500
    )


def test_a_verified_claim_is_shown_without_its_offsets() -> None:
    fact = fact_claims(_quote_facts())[0]

    out = verified_claim_out(fact)

    assert out == VerifiedClaimOut(
        claim_id=str(fact.claim_id), kind="fact", text=fact.text, field_ref="quote.apr"
    )
    assert set(out.model_dump(mode="json", exclude_none=True)) == {
        "claim_id",
        "kind",
        "text",
        "field_ref",
    }


def test_a_blocked_claim_event_has_no_room_for_text() -> None:
    with pytest.raises(ValidationError):
        ClaimBlockedData.model_validate(
            {"quote_id": "q_1", "kind": "term", "reason": "not_grounded", "text": "leak"}
        )
    with pytest.raises(ValidationError):
        ClaimBlockedData.model_validate({"quote_id": "q_1", "kind": "fact", "reason": "x"})
    assert set(ClaimBlockedData.model_fields) == {"quote_id", "kind", "reason"}


def test_the_new_events_are_checked_when_they_are_appended() -> None:
    claims = [
        verified_claim_out(c).model_dump(mode="json", exclude_none=True)
        for c in fact_claims(_quote_facts())
    ]
    stored = normalise_event(
        RUN_ID,
        3,
        AT,
        NewEvent("explanation.verified", {"quote_id": "q_1", "claims": claims}),
    )
    assert stored.data["claims"][0]["field_ref"] == "quote.apr"
    blocked = normalise_event(
        RUN_ID,
        4,
        AT,
        NewEvent(
            "claim.blocked", {"quote_id": "q_1", "kind": "rationale", "reason": "rationale_policy"}
        ),
    )
    assert blocked.data == {"quote_id": "q_1", "kind": "rationale", "reason": "rationale_policy"}
    with pytest.raises(ValidationError):
        normalise_event(
            RUN_ID,
            5,
            AT,
            NewEvent("claim.blocked", {"quote_id": "q_1", "kind": "term", "reason": "because"}),
        )
