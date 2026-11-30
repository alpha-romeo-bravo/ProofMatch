"""Reading a free-text message into an intent, with every value checked against its evidence.

A reader (a model or anything else) proposes, for each field, a value and the exact words of
the message that support it. This module trusts neither: a field is kept only when its
evidence is really in the message, and numbers, bands and states are worked out here from the
evidence itself. The proposed ``value`` of a number is never used. A field that fails any check
is dropped, so a missing field is asked for rather than guessed.

An ``IntentDraft`` holds whatever survived. It becomes an ``Intent`` only when every required
field is present.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Final, Self

from proofmatch.domain.intent import (
    US_STATES,
    CreditBand,
    Employment,
    Intent,
    Purpose,
)
from proofmatch.domain.redaction import RedactionType

__all__ = [
    "MAX_MONEY_CENTS",
    "STATE_NAMES",
    "FieldReading",
    "IntentDraft",
    "band_for_score",
    "dropped_fields",
    "missing_required",
    "normalise_extraction",
    "parse_money_cents",
    "parse_months",
    "parse_percent",
    "parse_score",
]

#: No money value above this ($100,000,000) is believed.
MAX_MONEY_CENTS: Final = 10_000_000_000
_MAX_TERM_MONTHS: Final = 480
_MIN_SCORE: Final = 300
_MAX_SCORE: Final = 850
_MAX_PERCENT: Final = Decimal(100)

#: Required fields, in the order a person is asked about them.
_REQUIRED: Final = (
    ("amount", "amount_cents"),
    ("purpose", "purpose"),
    ("credit_band", "credit_band"),
    ("annual_income", "annual_income_cents"),
    ("employment", "employment"),
    ("state", "state"),
)

#: Extraction field name to the draft attribute it fills.
_FIELD_ATTRIBUTE: Final = {
    "amount": "amount_cents",
    "purpose": "purpose",
    "credit": "credit_band",
    "income": "annual_income_cents",
    "employment": "employment",
    "state": "state",
    "monthly_debt": "monthly_debt_cents",
    "preferred_term": "preferred_term_months",
    "max_monthly_payment": "max_monthly_payment_cents",
    "current_debt_apr": "current_debt_apr",
}


@dataclass(frozen=True, slots=True)
class FieldReading:
    """What a reader proposed for one field: a value and the words that support it."""

    value: str | None
    evidence: str | None


# --- small checks -----------------------------------------------------------------------


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _check_int(name: str, value: Any, *, minimum: int) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < minimum
    ):
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _coerce[E: Enum](name: str, enum_type: type[E], value: Any) -> E | None:
    if value is None:
        return None
    try:
        return enum_type(value)
    except (ValueError, TypeError):
        raise ValueError(f"{name} is not a known value") from None


# --- numbers in evidence ------------------------------------------------------------------

_NUMBER: Final = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")
_THOUSAND: Final = re.compile(r"\s*(?:k|thousand|grand)\b", re.IGNORECASE)
_YEARS: Final = re.compile(r"\s*(?:years?|yrs?)\b", re.IGNORECASE)
_MONTHS: Final = re.compile(r"\s*(?:months?|mos?)\b", re.IGNORECASE)


def _numbers(text: str) -> list[re.Match[str]]:
    return list(_NUMBER.finditer(text))


def _decimal(match: re.Match[str]) -> Decimal:
    whole = match.group(1).replace(",", "")
    fraction = match.group(2)
    return Decimal(f"{whole}.{fraction}" if fraction else whole)


def _whole(value: Decimal) -> int | None:
    return int(value) if value == value.to_integral_value() else None


def parse_money_cents(text: str) -> int | None:
    """The one amount in ``text`` as cents, or ``None``.

    Reads ``$8,000``, ``8000``, ``8k``, ``8.5k``, ``8 thousand``, ``3 grand`` and ``$4,000.50``.
    Text with no number, several numbers, a fraction of a cent or more than ``MAX_MONEY_CENTS``
    gives ``None``.
    """
    found = _numbers(text)
    if len(found) != 1:
        return None
    match = found[0]
    amount = _decimal(match)
    if _THOUSAND.match(text, match.end()):
        amount *= 1000
    cents = _whole(amount * 100)
    if cents is None or cents > MAX_MONEY_CENTS:
        return None
    return cents


def parse_months(text: str) -> int | None:
    """The one term in ``text`` as whole months (``3 years`` is 36), or ``None``.

    A number with no unit counts as months.
    """
    found = _numbers(text)
    if len(found) != 1:
        return None
    match = found[0]
    amount = _decimal(match)
    if _YEARS.match(text, match.end()):
        amount *= 12
    months = _whole(amount)
    if months is None or not 1 <= months <= _MAX_TERM_MONTHS:
        return None
    return months


def parse_percent(text: str) -> Decimal | None:
    """The one percentage in ``text`` from 0 to 100, or ``None``."""
    found = _numbers(text)
    if len(found) != 1:
        return None
    percent = _decimal(found[0])
    return percent if percent <= _MAX_PERCENT else None


def parse_score(text: str) -> int | None:
    """The one credit score (a whole number from 300 to 850) in ``text``, or ``None``."""
    found = _numbers(text)
    if len(found) != 1 or found[0].group(2):
        return None
    score = int(found[0].group(1).replace(",", ""))
    return score if _MIN_SCORE <= score <= _MAX_SCORE else None


def band_for_score(score: int) -> CreditBand:
    """Excellent from 720, good from 690, fair from 630, otherwise poor."""
    if score >= 720:
        return CreditBand.EXCELLENT
    if score >= 690:
        return CreditBand.GOOD
    if score >= 630:
        return CreditBand.FAIR
    return CreditBand.POOR


# --- credit -----------------------------------------------------------------------------

_BAND_WORDS: Final = (
    (CreditBand.EXCELLENT, re.compile(r"\bexcellent\b", re.IGNORECASE)),
    (CreditBand.GOOD, re.compile(r"\bgood\b", re.IGNORECASE)),
    (CreditBand.FAIR, re.compile(r"\bfair\b", re.IGNORECASE)),
    (CreditBand.POOR, re.compile(r"\bpoor\b", re.IGNORECASE)),
    (CreditBand.UNSURE, re.compile(r"\b(?:unsure|not sure|don'?t know)\b", re.IGNORECASE)),
)


def _bands_named(evidence: str) -> set[CreditBand]:
    return {band for band, pattern in _BAND_WORDS if pattern.search(evidence)}


def _credit_band(value: str | None, evidence: str) -> CreditBand | None:
    named = _bands_named(evidence)
    if _NUMBER.search(evidence):
        score = parse_score(evidence)
        if score is None:
            return None
        band = band_for_score(score)
        return band if named <= {band} else None
    wanted = _enum_value(CreditBand, value)
    return wanted if wanted is not None and named == {wanted} else None


# --- income -----------------------------------------------------------------------------

_MONTHLY: Final = re.compile(r"\b(?:month|monthly|per month|a month|mo)\b", re.IGNORECASE)
_YEARLY: Final = re.compile(
    r"\b(?:year|yearly|annual|annually|per year|a year|yr)\b", re.IGNORECASE
)
_OTHER_PERIOD: Final = re.compile(
    r"\b(?:week|weekly|biweekly|hour|hourly|daily|day)\b", re.IGNORECASE
)


def _annual_income(evidence: str, period: str | None) -> int | None:
    cents = parse_money_cents(evidence)
    if cents is None or _OTHER_PERIOD.search(evidence):
        return None
    if _MONTHLY.search(evidence):
        period = "monthly"
    elif _YEARLY.search(evidence):
        period = "annual"
    if period == "monthly":
        cents *= 12
    elif period != "annual":
        return None
    return cents if cents <= MAX_MONEY_CENTS else None


# --- state ------------------------------------------------------------------------------

#: Full state names, in lower case, to their codes.
STATE_NAMES: Final = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
    "district of columbia": "DC",
}
#: Codes that are also everyday words: they count as a state only when written in capitals.
_WORD_CODES: Final = frozenset(
    {"AL", "CO", "DE", "HI", "ID", "IN", "LA", "MA", "ME", "OH", "OK", "OR", "PA"}
)
_NAME_PATTERN: Final = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, STATE_NAMES), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_CODE_PATTERN: Final = re.compile(r"\b[A-Za-z]{2}\b")


def _state_code(value: str | None) -> str | None:
    if value is None:
        return None
    text = _collapse(value)
    code = STATE_NAMES.get(text.casefold())
    if code is not None:
        return code
    return text.upper() if text.upper() in US_STATES else None


def _states_named(evidence: str) -> set[str]:
    """Every state the evidence names, by full name (longest first) or by code."""
    found = {STATE_NAMES[m.group(1).casefold()] for m in _NAME_PATTERN.finditer(evidence)}
    remainder = _NAME_PATTERN.sub(" ", evidence)
    for token in _CODE_PATTERN.finditer(remainder):
        word = token.group()
        code = word.upper()
        if code in US_STATES and (code not in _WORD_CODES or word == code):
            found.add(code)
    return found


def _state(value: str | None, evidence: str) -> str | None:
    code = _state_code(value)
    return code if code is not None and _states_named(evidence) == {code} else None


# --- the draft ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IntentDraft:
    """The fields read so far. Every field is optional and already in its final form."""

    amount_cents: int | None = None
    purpose: Purpose | None = None
    credit_band: CreditBand | None = None
    annual_income_cents: int | None = None
    employment: Employment | None = None
    state: str | None = None
    monthly_debt_cents: int | None = None
    preferred_term_months: int | None = None
    max_monthly_payment_cents: int | None = None
    current_debt_apr: Decimal | None = None

    def __post_init__(self) -> None:
        _check_int("amount_cents", self.amount_cents, minimum=1)
        _check_int("annual_income_cents", self.annual_income_cents, minimum=0)
        _check_int("monthly_debt_cents", self.monthly_debt_cents, minimum=0)
        _check_int("preferred_term_months", self.preferred_term_months, minimum=1)
        _check_int("max_monthly_payment_cents", self.max_monthly_payment_cents, minimum=1)
        apr: Any = self.current_debt_apr
        if apr is not None and (
            not isinstance(apr, Decimal) or not apr.is_finite() or apr < Decimal(0)
        ):
            raise ValueError("current_debt_apr must be a finite non-negative Decimal")
        for name, enum_type in (
            ("purpose", Purpose),
            ("credit_band", CreditBand),
            ("employment", Employment),
        ):
            object.__setattr__(self, name, _coerce(name, enum_type, getattr(self, name)))
        state: Any = self.state
        if state is not None:
            normalised = state.strip().upper() if isinstance(state, str) else None
            if normalised not in US_STATES:
                raise ValueError("state must be a two-letter US state or DC code")
            object.__setattr__(self, "state", normalised)

    def with_answers(self, answers: Self) -> Self:
        """This draft with every field ``answers`` gives replacing the one it holds."""
        given = {
            field.name: value
            for field in fields(answers)
            if (value := getattr(answers, field.name)) is not None
        }
        return replace(self, **given)

    def complete(self) -> Intent:
        """The finished intent. Raises ``ValueError`` naming what is still missing."""
        if (
            self.amount_cents is None
            or self.purpose is None
            or self.credit_band is None
            or self.annual_income_cents is None
            or self.employment is None
            or self.state is None
        ):
            raise ValueError(f"the intent is missing: {', '.join(missing_required(self))}")
        return Intent(
            amount_cents=self.amount_cents,
            purpose=self.purpose,
            credit_band=self.credit_band,
            annual_income_cents=self.annual_income_cents,
            employment=self.employment,
            state=self.state,
            monthly_debt_cents=self.monthly_debt_cents,
            preferred_term_months=self.preferred_term_months,
            max_monthly_payment_cents=self.max_monthly_payment_cents,
            current_debt_apr=self.current_debt_apr,
        )

    def to_plain(self) -> dict[str, Any]:
        """JSON-safe values in the same spelling as a stored intent; missing fields are ``None``."""
        apr = self.current_debt_apr
        return {
            "amount_cents": self.amount_cents,
            "purpose": None if self.purpose is None else self.purpose.value,
            "credit_band": None if self.credit_band is None else self.credit_band.value,
            "annual_income_cents": self.annual_income_cents,
            "employment": None if self.employment is None else self.employment.value,
            "state": self.state,
            "monthly_debt_cents": self.monthly_debt_cents,
            "preferred_term_months": self.preferred_term_months,
            "max_monthly_payment_cents": self.max_monthly_payment_cents,
            "current_debt_apr": None if apr is None else format(apr.normalize(), "f"),
        }

    @classmethod
    def from_plain(cls, plain: Mapping[str, Any]) -> Self:
        """Rebuild a draft from ``to_plain`` output; raises ``ValueError`` if it is invalid."""
        apr = plain.get("current_debt_apr")
        try:
            if apr is not None and not isinstance(apr, str):
                raise TypeError(type(apr))
            parsed = None if apr is None else Decimal(apr)
        except (InvalidOperation, TypeError):
            raise ValueError("current_debt_apr is not a decimal") from None
        return cls(
            amount_cents=plain.get("amount_cents"),
            purpose=plain.get("purpose"),
            credit_band=plain.get("credit_band"),
            annual_income_cents=plain.get("annual_income_cents"),
            employment=plain.get("employment"),
            state=plain.get("state"),
            monthly_debt_cents=plain.get("monthly_debt_cents"),
            preferred_term_months=plain.get("preferred_term_months"),
            max_monthly_payment_cents=plain.get("max_monthly_payment_cents"),
            current_debt_apr=parsed,
        )


def missing_required(draft: IntentDraft) -> list[str]:
    """The required fields still missing, as ``amount``, ``purpose``, ``credit_band``,
    ``annual_income``, ``employment``, ``state``, in that order."""
    return [name for name, attribute in _REQUIRED if getattr(draft, attribute) is None]


# --- normalising a reading -----------------------------------------------------------------

_PLACEHOLDER: Final = re.compile(
    r"\[(?:" + "|".join(kind.name for kind in RedactionType) + r")\]", re.IGNORECASE
)


def _verified_evidence(reading: FieldReading | None, message: str) -> str | None:
    """The evidence with spaces collapsed, if it is really in the message; else ``None``."""
    if reading is None or not isinstance(reading.evidence, str):
        return None
    evidence = _collapse(reading.evidence)
    if not evidence or _PLACEHOLDER.search(evidence):
        return None
    return evidence if evidence.casefold() in message else None


def _in_range(cents: int | None, *, minimum: int) -> int | None:
    return cents if cents is not None and cents >= minimum else None


def _enum_value[E: Enum](enum_type: type[E], value: str | None) -> E | None:
    return enum_type(value) if value in tuple(member.value for member in enum_type) else None


def normalise_extraction(
    fields: Mapping[str, FieldReading],
    redacted_message: str,
    *,
    income_period: str | None = None,
) -> IntentDraft:
    """Keep only the fields whose evidence holds up, with values worked out from the evidence.

    ``fields`` maps ``amount``, ``purpose``, ``credit``, ``income``, ``employment``, ``state``,
    ``monthly_debt``, ``preferred_term``, ``max_monthly_payment`` and ``current_debt_apr`` to a
    reading. ``income_period`` (``monthly`` or ``annual``) says how to read an income whose
    evidence does not say. Anything that fails a check is left out; nothing raises.
    """
    message = _collapse(redacted_message).casefold()
    evidence = {name: _verified_evidence(fields.get(name), message) for name in _FIELD_ATTRIBUTE}

    def value_of(name: str) -> str | None:
        reading = fields.get(name)
        return reading.value if reading is not None and isinstance(reading.value, str) else None

    def text(name: str) -> str:
        return evidence[name] or ""

    def present(name: str) -> bool:
        return evidence[name] is not None

    return IntentDraft(
        amount_cents=_in_range(parse_money_cents(text("amount")), minimum=1),
        purpose=_enum_value(Purpose, value_of("purpose")) if present("purpose") else None,
        credit_band=_credit_band(value_of("credit"), text("credit")) if present("credit") else None,
        annual_income_cents=(
            _annual_income(text("income"), income_period) if present("income") else None
        ),
        employment=(
            _enum_value(Employment, value_of("employment")) if present("employment") else None
        ),
        state=_state(value_of("state"), text("state")) if present("state") else None,
        monthly_debt_cents=parse_money_cents(text("monthly_debt")),
        preferred_term_months=parse_months(text("preferred_term")),
        max_monthly_payment_cents=_in_range(
            parse_money_cents(text("max_monthly_payment")), minimum=1
        ),
        current_debt_apr=parse_percent(text("current_debt_apr")),
    )


def dropped_fields(fields: Mapping[str, FieldReading], draft: IntentDraft) -> list[str]:
    """The extraction fields the reader filled in but that did not survive, in field order."""
    return [
        name
        for name, attribute in _FIELD_ATTRIBUTE.items()
        if (reading := fields.get(name)) is not None
        and (reading.value is not None or reading.evidence is not None)
        and getattr(draft, attribute) is None
    ]
