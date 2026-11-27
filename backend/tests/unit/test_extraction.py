"""Reading a message into a draft: the request, the schema check and the evidence check."""

import asyncio
import uuid
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application import extraction
from proofmatch.application.extraction import (
    EXTRACTION_SCHEMA,
    Extraction,
    ExtractionOutput,
    ExtractionUnavailable,
    Extractor,
)
from proofmatch.application.ports import (
    DailyCapReached,
    LLMRefused,
    LLMTruncated,
    LLMUnavailable,
    StructuredRequest,
    StructuredResult,
)
from proofmatch.domain.intent import CreditBand, Employment, Purpose
from proofmatch.domain.intent_draft import IntentDraft
from tests.conftest import LogCapture

pytestmark = pytest.mark.anyio

RUN_ID = uuid.uuid4()
MESSAGE = (
    "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, "
    "credit is fair, I live in Texas."
)


def field(value: str | None = None, evidence: str | None = None) -> dict[str, str | None]:
    return {"value": value, "evidence": evidence}


def answer(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "amount": field("8000", "$8,000"),
        "purpose": field("debt_consolidation", "pay off two cards"),
        "credit": field("fair", "credit is fair"),
        "income": field("4000", "4k a month"),
        "employment": field("employed", "employed full time"),
        "state": field("TX", "Texas"),
        "monthly_debt": field(),
        "preferred_term": field(),
        "max_monthly_payment": field(),
        "current_debt_apr": field(),
        "income_period": "monthly",
    }
    base.update(overrides)
    return base


class Scripted:
    """A provider that records requests and answers from a value (or raises it)."""

    def __init__(self, reply: Callable[[StructuredRequest], Any] | Mapping[str, Any] | Exception):
        self.requests: list[StructuredRequest] = []
        self._reply = reply

    async def generate(self, request: StructuredRequest) -> StructuredResult:
        self.requests.append(request)
        outcome = self._reply(request) if callable(self._reply) else self._reply
        if isinstance(outcome, Exception):
            raise outcome
        return StructuredResult(
            data=outcome,
            model="test-model",
            input_tokens=10,
            output_tokens=10,
            latency_ms=1,
            stop_reason="complete",
        )


def extractor(provider: Any, **kwargs: Any) -> Extractor:
    return Extractor(provider, model="test-model", **kwargs)


async def test_the_worked_example_is_read_into_a_complete_draft() -> None:
    result = await extractor(Scripted(answer())).extract(RUN_ID, MESSAGE)

    assert result == IntentDraft(
        amount_cents=800_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.FAIR,
        annual_income_cents=4_800_000,
        employment=Employment.EMPLOYED,
        state="TX",
    )


async def test_read_also_counts_the_fields_that_were_dropped() -> None:
    reply = answer(amount=field("9000", "$9,000"), state=field("TX", "Austin"))

    result = await extractor(Scripted(reply)).read(RUN_ID, MESSAGE)

    assert isinstance(result, Extraction)
    assert result.dropped == 2
    assert result.draft.amount_cents is None
    assert result.draft.state is None
    assert result.draft.credit_band is CreditBand.FAIR


async def test_a_hallucinated_amount_is_dropped_whatever_the_model_says() -> None:
    result = await extractor(Scripted(answer(amount=field("8000", "$80,000")))).extract(
        RUN_ID, MESSAGE
    )

    assert isinstance(result, IntentDraft)
    assert result.amount_cents is None


async def test_a_score_and_a_state_name_are_read_from_the_evidence() -> None:
    message = "I need $5,000 for a car. My score is 700. I earn $60,000 a year. I live in Texas."
    reply = answer(
        amount=field("5000", "$5,000"),
        purpose=field("major_purchase", "for a car"),
        credit=field("700", "score is 700"),
        income=field("60000", "$60,000 a year"),
        employment=field(),
        income_period="annual",
    )

    result = await extractor(Scripted(reply)).extract(RUN_ID, message)

    assert isinstance(result, IntentDraft)
    assert result.credit_band is CreditBand.GOOD
    assert result.annual_income_cents == 6_000_000
    assert result.state == "TX"
    assert result.employment is None


async def test_the_request_carries_the_message_as_the_only_untrusted_block() -> None:
    provider = Scripted(answer())

    await extractor(provider, timeout_s=3.0).extract(RUN_ID, MESSAGE)

    (request,) = provider.requests
    assert request.purpose == "extract"
    assert request.prompt_id == "extract.v1"
    assert request.model == "test-model"
    assert request.max_output_tokens == 2048
    assert request.timeout_s == 3.0
    assert request.run_id == RUN_ID
    assert request.schema is EXTRACTION_SCHEMA
    assert [(b.label, b.text) for b in request.untrusted] == [("message", MESSAGE)]
    assert MESSAGE not in request.system
    assert MESSAGE not in request.instructions
    assert "evidence" in request.instructions
    assert "data" in request.system


async def test_the_default_timeout_is_eight_seconds() -> None:
    provider = Scripted(answer())

    await extractor(provider).extract(RUN_ID, MESSAGE)

    assert provider.requests[0].timeout_s == 8.0


@pytest.mark.parametrize(
    "bad",
    [
        {**answer(), "surprise": field()},
        {**answer(), "amount": {**field(), "extra": "x"}},
        {k: v for k, v in answer().items() if k != "state"},
        {k: v for k, v in answer().items() if k != "income_period"},
        answer(amount={"value": "1"}),
        answer(amount={"value": 8000, "evidence": "$8,000"}),
        answer(amount="$8,000"),
        answer(income_period="weekly"),
        answer(income_period=12),
        {},
    ],
)
async def test_an_answer_that_breaks_the_schema_is_unavailable(bad: dict[str, Any]) -> None:
    result = await extractor(Scripted(bad)).extract(RUN_ID, MESSAGE)

    assert result == ExtractionUnavailable("model_unavailable")


async def test_a_schema_violation_logs_only_the_fact(log_capture: LogCapture) -> None:
    await extractor(Scripted({**answer(), "surprise": field("SECRET-VALUE", "$8,000")})).extract(
        RUN_ID, MESSAGE
    )

    assert "SECRET-VALUE" not in log_capture.text
    assert "$8,000" not in log_capture.text
    assert any(r.get("event") == "extraction.schema_violation" for r in log_capture.records)


async def test_the_daily_cap_is_its_own_reason() -> None:
    result = await extractor(Scripted(DailyCapReached("cap"))).extract(RUN_ID, MESSAGE)

    assert result == ExtractionUnavailable("daily_cap_reached")


@pytest.mark.parametrize(
    "error",
    [LLMUnavailable("down", retryable=True), LLMRefused("no"), LLMTruncated("cut")],
)
async def test_any_other_model_failure_is_model_unavailable(error: Exception) -> None:
    result = await extractor(Scripted(error)).extract(RUN_ID, MESSAGE)

    assert result == ExtractionUnavailable("model_unavailable")


async def test_a_fake_fault_is_unavailable() -> None:
    provider = FakeLLMProvider({"extract": lambda _: answer()}, {"extract": "unavailable"})

    result = await extractor(provider).extract(RUN_ID, MESSAGE)

    assert result == ExtractionUnavailable("model_unavailable")


async def test_a_provider_that_never_answers_is_given_up_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(extraction, "_STUCK_GRACE_S", 0.01)

    class Stuck:
        async def generate(self, request: StructuredRequest) -> StructuredResult:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    result = await extractor(Stuck(), timeout_s=0.01).extract(RUN_ID, MESSAGE)

    assert result == ExtractionUnavailable("model_unavailable")


def test_the_hand_written_schema_agrees_with_the_answer_model() -> None:
    model = ExtractionOutput.model_json_schema()
    properties = EXTRACTION_SCHEMA["properties"]

    assert set(properties) == set(model["properties"])
    assert set(EXTRACTION_SCHEMA["required"]) == set(model["required"])
    assert EXTRACTION_SCHEMA["additionalProperties"] is False
    assert model["additionalProperties"] is False
    field_model = model["$defs"]["ExtractedField"]
    for name in properties:
        if name == "income_period":
            continue
        assert properties[name]["required"] == field_model["required"]
        assert set(properties[name]["properties"]) == set(field_model["properties"])
        assert properties[name]["additionalProperties"] is False
        for part in ("value", "evidence"):
            assert properties[name]["properties"][part]["type"] == ["string", "null"]


def test_the_schema_uses_only_plain_keywords() -> None:
    allowed = {"type", "properties", "required", "additionalProperties", "description"}

    def keywords(node: Mapping[str, Any]) -> set[str]:
        found = set(node) - {"properties"}
        for child in node.get("properties", {}).values():
            found |= keywords(child)
        return found

    assert keywords(EXTRACTION_SCHEMA) <= allowed


def test_the_prompt_has_a_system_and_an_instructions_section() -> None:
    sections = extraction._sections("preamble\n## System\nA\nB\n## Instructions\nC\n")

    assert sections == {"system": "A\nB", "instructions": "C"}
