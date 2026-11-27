"""Run event contract: the payloads streamed to clients.

Every event is an envelope ``{seq, type, run_id, at, data}``. ``type`` selects
the payload model. Money is integer cents and rates are decimal strings; no
floating point value is ever accepted or produced for either.
"""

import re
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    WithJsonSchema,
)

from proofmatch.domain.redaction import RedactionType
from proofmatch.domain.run_state import RunStatus

__all__ = [
    "SCHEMA_VERSION",
    "Cents",
    "DecimalStr",
    "InputChoice",
    "InputQuestion",
    "InputRequestedData",
    "InputRequestedEvent",
    "IntentChip",
    "IntentParsedData",
    "IntentParsedEvent",
    "NoMatch",
    "OfferSummary",
    "OffersRankedData",
    "OffersRankedEvent",
    "PartnerContact",
    "PartnerFailedData",
    "PartnerFailedEvent",
    "PartnerRespondedData",
    "PartnerRespondedEvent",
    "PartnersContactedData",
    "PartnersContactedEvent",
    "ReasonCount",
    "RedactionAppliedData",
    "RedactionAppliedEvent",
    "RedactionCount",
    "RunCompletedData",
    "RunCompletedEvent",
    "RunEvent",
    "RunFailedData",
    "RunFailedEvent",
    "RunStatusData",
    "RunStatusEvent",
]

#: Version of the payload shapes below, stored with every persisted event.
SCHEMA_VERSION = 1

_PLAIN_DECIMAL = re.compile(r"-?\d+(\.\d+)?")


def _parse_decimal(value: Any) -> Decimal:
    """Accept a plain decimal string or a finite ``Decimal``; nothing else."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("must be a finite decimal")
        return value
    if isinstance(value, str):
        if not _PLAIN_DECIMAL.fullmatch(value):
            raise ValueError("must be a plain decimal string such as '15.605'")
        return Decimal(value)
    raise ValueError("must be a decimal string, not a number")


def _format_decimal(value: Decimal) -> str:
    return format(value, "f")


#: A rate or other exact decimal. Travels as a string, e.g. ``"15.605"``.
DecimalStr = Annotated[
    Decimal,
    BeforeValidator(_parse_decimal),
    PlainSerializer(_format_decimal, return_type=str),
    WithJsonSchema({"type": "string", "pattern": r"^-?\d+(\.\d+)?$", "examples": ["15.605"]}),
]

#: Money as a whole number of cents. Strict: no floats, no booleans, no text.
Cents = Annotated[int, Field(strict=True, ge=0)]


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class IntentChip(_Model):
    field: str
    label: str
    value: str


class RunStatusData(_Model):
    status: RunStatus


class IntentParsedData(_Model):
    fields: list[IntentChip]


class InputChoice(_Model):
    value: str
    label: str


class InputQuestion(_Model):
    """One fixed question. ``choices`` is empty unless ``kind`` is ``choice``."""

    field: str
    prompt: str
    kind: Literal["choice", "money", "state"]
    choices: list[InputChoice]


class InputRequestedData(_Model):
    """What the run still needs from the person before it can match."""

    questions: list[InputQuestion]


class PartnerContact(_Model):
    partner_key: str
    display_name: str


class PartnersContactedData(_Model):
    """The partners about to be asked for quotes. Empty when no product is eligible."""

    partners: list[PartnerContact]


class PartnerRespondedData(_Model):
    partner_key: str
    display_name: str
    latency_ms: Annotated[int, Field(strict=True, ge=0)]


class PartnerFailedData(_Model):
    partner_key: str
    display_name: str
    reason_code: str


class OfferSummary(_Model):
    quote_id: str
    rank: Annotated[int, Field(strict=True, ge=1)]
    partner_key: str
    partner_display_name: str
    monthly_payment_cents: Cents
    total_cost_cents: Cents
    net_received_cents: Cents
    apr: DecimalStr
    term_months: Annotated[int, Field(strict=True, ge=1)]
    match_status: Literal["likely", "possible"]
    sponsored: bool
    #: Each ranking component as a decimal string in [0, 1]; the score is built from these.
    score_components: dict[str, DecimalStr] | None = None


class OffersRankedData(_Model):
    offers: list[OfferSummary]


class ReasonCount(_Model):
    reason_code: str
    count: Annotated[int, Field(strict=True, ge=0)]


class NoMatch(_Model):
    """Why no offer was produced: how many products each rule excluded."""

    reason_counts: list[ReasonCount]


class RunCompletedData(_Model):
    status: Literal[RunStatus.COMPLETED, RunStatus.COMPLETED_DEGRADED]
    degraded_reasons: list[str]
    no_match: NoMatch | None = None


class RunFailedData(_Model):
    code: str
    retryable: bool


class RedactionCount(_Model):
    """How many values of one type were masked. The values themselves are never reported."""

    type: RedactionType
    count: Annotated[int, Field(strict=True, ge=1)]


class RedactionAppliedData(_Model):
    types: list[RedactionCount]


class _Envelope(_Model):
    seq: Annotated[int, Field(strict=True, ge=1)]
    run_id: UUID
    at: UtcDatetime


class RunStatusEvent(_Envelope):
    type: Literal["run.status"]
    data: RunStatusData


class RedactionAppliedEvent(_Envelope):
    type: Literal["redaction.applied"]
    data: RedactionAppliedData


class IntentParsedEvent(_Envelope):
    type: Literal["intent.parsed"]
    data: IntentParsedData


class InputRequestedEvent(_Envelope):
    type: Literal["input.requested"]
    data: InputRequestedData


class PartnersContactedEvent(_Envelope):
    type: Literal["partners.contacted"]
    data: PartnersContactedData


class PartnerRespondedEvent(_Envelope):
    type: Literal["partner.responded"]
    data: PartnerRespondedData


class PartnerFailedEvent(_Envelope):
    type: Literal["partner.failed"]
    data: PartnerFailedData


class OffersRankedEvent(_Envelope):
    type: Literal["offers.ranked"]
    data: OffersRankedData


class RunCompletedEvent(_Envelope):
    type: Literal["run.completed"]
    data: RunCompletedData


class RunFailedEvent(_Envelope):
    type: Literal["run.failed"]
    data: RunFailedData


RunEvent = Annotated[
    RunStatusEvent
    | RedactionAppliedEvent
    | IntentParsedEvent
    | InputRequestedEvent
    | PartnersContactedEvent
    | PartnerRespondedEvent
    | PartnerFailedEvent
    | OffersRankedEvent
    | RunCompletedEvent
    | RunFailedEvent,
    Field(discriminator="type"),
]
