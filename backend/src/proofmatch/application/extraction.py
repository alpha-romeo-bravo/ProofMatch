"""Reading a redacted message into an intent draft with one model call.

The model proposes, for each field, a value and the exact words that support it. Nothing it
says reaches a person as it is: ``normalise_extraction`` keeps a field only when its evidence is
in the message and works every number, band and state out from the evidence itself. When the
model cannot be used the result is ``ExtractionUnavailable`` and the run asks every question.
"""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal
from uuid import UUID

import structlog
from pydantic import BaseModel, ConfigDict, ValidationError

from proofmatch.application.ports import (
    DailyCapReached,
    LLMError,
    LLMProvider,
    StructuredRequest,
    UntrustedBlock,
)
from proofmatch.domain.intent_draft import (
    FieldReading,
    IntentDraft,
    dropped_fields,
    normalise_extraction,
)
from proofmatch.prompts import load_prompt

__all__ = [
    "EXTRACTION_SCHEMA",
    "ExtractedField",
    "Extraction",
    "ExtractionOutput",
    "ExtractionUnavailable",
    "Extractor",
]

PROMPT_ID: Final = "extract.v1"
MAX_OUTPUT_TOKENS: Final = 2048
#: Time beyond the call's own limit before a stuck provider is given up on.
_STUCK_GRACE_S: Final = 1.0
#: The extraction fields, in the order of the answer.
FIELD_NAMES: Final = (
    "amount",
    "purpose",
    "credit",
    "income",
    "employment",
    "state",
    "monthly_debt",
    "preferred_term",
    "max_monthly_payment",
    "current_debt_apr",
)

_log = structlog.get_logger(__name__)


class ExtractedField(BaseModel):
    """What the model proposed for one field. Unverified."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    value: str | None
    evidence: str | None


class ExtractionOutput(BaseModel):
    """The model's whole answer: every field present, each possibly empty. Unverified."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    amount: ExtractedField
    purpose: ExtractedField
    credit: ExtractedField
    income: ExtractedField
    employment: ExtractedField
    state: ExtractedField
    monthly_debt: ExtractedField
    preferred_term: ExtractedField
    max_monthly_payment: ExtractedField
    current_debt_apr: ExtractedField
    income_period: Literal["monthly", "annual"] | None


def _field_schema(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "description": description,
        "properties": {
            "value": {"type": ["string", "null"]},
            "evidence": {"type": ["string", "null"]},
        },
        "required": ["value", "evidence"],
        "additionalProperties": False,
    }


#: The answer's JSON schema, written out in the plain subset the live model accepts (no
#: references, no unions); a test keeps it in step with ``ExtractionOutput``.
EXTRACTION_SCHEMA: Final[Mapping[str, Any]] = {
    "type": "object",
    "properties": {
        "amount": _field_schema("How much they want to borrow."),
        "purpose": _field_schema("The purpose of the loan."),
        "credit": _field_schema("A credit band word or a credit score."),
        "income": _field_schema("What they earn before tax."),
        "employment": _field_schema("Their work situation."),
        "state": _field_schema("The US state they live in."),
        "monthly_debt": _field_schema("What they pay each month towards debts."),
        "preferred_term": _field_schema("How long they want to take to repay."),
        "max_monthly_payment": _field_schema("The most they can pay each month."),
        "current_debt_apr": _field_schema("The interest rate on their current debt."),
        "income_period": {
            "type": ["string", "null"],
            "description": "monthly or annual: which period the income is for, else null.",
        },
    },
    "required": [*FIELD_NAMES, "income_period"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class ExtractionUnavailable:
    """The model could not be used. ``reason`` is recorded on the run."""

    reason: Literal["model_unavailable", "daily_cap_reached"]


@dataclass(frozen=True, slots=True)
class Extraction:
    """A draft that passed its checks, and how many proposed fields did not."""

    draft: IntentDraft
    dropped: int


def _sections(text: str) -> dict[str, str]:
    """Split a prompt file into the bodies of its ``## `` sections, by lowercase heading."""
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = sections.setdefault(line[3:].strip().lower(), [])
        elif current is not None:
            current.append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


class Extractor:
    """Reads a redacted message into an ``IntentDraft`` through an ``LLMProvider``."""

    def __init__(self, llm: LLMProvider, *, model: str, timeout_s: float = 8.0) -> None:
        sections = _sections(load_prompt(PROMPT_ID).text)
        self._system = sections["system"]
        self._instructions = sections["instructions"]
        self._llm = llm
        self._model = model
        self._timeout_s = timeout_s

    async def extract(
        self, run_id: UUID, redacted_message: str
    ) -> IntentDraft | ExtractionUnavailable:
        """The draft read from the message, or ``ExtractionUnavailable``.

        Any model-side failure is unavailable; so is an answer that does not match the schema
        exactly.
        """
        outcome = await self.read(run_id, redacted_message)
        return outcome if isinstance(outcome, ExtractionUnavailable) else outcome.draft

    async def read(self, run_id: UUID, redacted_message: str) -> Extraction | ExtractionUnavailable:
        """Like ``extract``, and also says how many proposed fields were dropped."""
        request = StructuredRequest(
            purpose="extract",
            prompt_id=PROMPT_ID,
            model=self._model,
            system=self._system,
            instructions=self._instructions,
            untrusted=(UntrustedBlock(label="message", text=redacted_message),),
            schema=EXTRACTION_SCHEMA,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            timeout_s=self._timeout_s,
            run_id=run_id,
        )
        try:
            # The provider has its own limit; this one only stops a stuck provider from
            # holding the run.
            async with asyncio.timeout(self._timeout_s + _STUCK_GRACE_S):
                result = await self._llm.generate(request)
        except DailyCapReached:
            return ExtractionUnavailable("daily_cap_reached")
        except (LLMError, TimeoutError):
            return ExtractionUnavailable("model_unavailable")
        try:
            output = ExtractionOutput.model_validate(dict(result.data))
        except ValidationError:
            # Only the fact is logged: the model's text is never repeated.
            _log.warning("extraction.schema_violation")
            return ExtractionUnavailable("model_unavailable")
        fields = {
            name: FieldReading(field.value, field.evidence)
            for name in FIELD_NAMES
            for field in (getattr(output, name),)
        }
        draft = normalise_extraction(fields, redacted_message, income_period=output.income_period)
        return Extraction(draft, len(dropped_fields(fields, draft)))
