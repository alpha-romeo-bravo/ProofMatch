"""The fake model's answer to an extraction request: plain keyword rules, no understanding.

It reads the text of the untrusted block labelled ``message`` and fills in the answer's schema
with exact substrings of that text as evidence. It is meant to be predictable, not smart. The
rules, all case-insensitive:

* money is ``$`` plus digits (commas and cents allowed, ``k`` or ``thousand`` allowed), or digits
  followed by ``k`` or ``thousand``. The first money followed by ``a month``, ``monthly``,
  ``per month``, ``a year``, ``annual`` or ``per year`` is the income (evidence includes those
  words, and ``income_period`` follows them); the first other money is the amount. Nothing is
  read for debt payments, a payment limit, a term or a current rate;
* credit is a three-digit number written right after or before ``score`` (the number is the
  value), else the first of ``excellent``, ``good``, ``fair``, ``poor``;
* a state is the first full state name in the text, else a two-capital-letter code that follows
  a comma or ``in`` (so a city is never turned into a state);
* the purpose is the first group that has a keyword in the text: debt (``card``, ``cards``,
  ``debt``, ``consolidate``) then home (``kitchen``, ``roof``, ``repair``, ``home``) then
  purchase (``car``, ``wedding``, ``purchase``) then medical (``medical``, ``hospital``,
  ``dental``);
* employment is the first matching group of: ``self-employed`` or ``freelance``; ``retired``;
  ``unemployed``, ``not working`` or ``out of work``; ``student``; ``employed``, ``job``,
  ``work`` or ``working``.

Anything not found is null.
"""

import re
from collections.abc import Mapping
from typing import Any, Final

from proofmatch.application.ports import StructuredRequest
from proofmatch.domain.intent_draft import STATE_NAMES

__all__ = ["extract_responder"]

_FIELDS: Final = (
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

_MONEY: Final = (
    r"(?:\$(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?(?:k|thousand)\b)?"
    r"|\b\d+(?:\.\d+)?\s?(?:k|thousand)\b)"
)
_PERIOD: Final = r"(?:a month|per month|monthly|a year|per year|annually|annual)\b"
_INCOME: Final = re.compile(rf"{_MONEY}\s+{_PERIOD}", re.IGNORECASE)
_MONEY_ONLY: Final = re.compile(_MONEY, re.IGNORECASE)
_SCORE: Final = re.compile(
    r"\bscore\D{0,12}(\d{3})\b|\b(\d{3})\s+(?:credit\s+)?score\b", re.IGNORECASE
)
_BAND: Final = re.compile(r"\b(excellent|good|fair|poor)\b", re.IGNORECASE)
_STATE_NAME: Final = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, STATE_NAMES), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_STATE_CODE: Final = re.compile(r"(?:,|\bin)\s+([A-Z]{2})\b")
_PURPOSE_RULES: Final = (
    ("debt_consolidation", re.compile(r"\b(cards?|debt|consolidate)\b", re.IGNORECASE)),
    ("home_improvement", re.compile(r"\b(kitchen|roof|repair|home)\b", re.IGNORECASE)),
    ("major_purchase", re.compile(r"\b(car|wedding|purchase)\b", re.IGNORECASE)),
    ("medical", re.compile(r"\b(medical|hospital|dental)\b", re.IGNORECASE)),
)
_EMPLOYMENT_RULES: Final = (
    ("self_employed", re.compile(r"\b(self-employed|freelance)\b", re.IGNORECASE)),
    ("retired", re.compile(r"\b(retired)\b", re.IGNORECASE)),
    ("unemployed", re.compile(r"\b(unemployed|not working|out of work)\b", re.IGNORECASE)),
    ("student", re.compile(r"\b(student)\b", re.IGNORECASE)),
    ("employed", re.compile(r"\b(employed|job|work|working)\b", re.IGNORECASE)),
)
_MONTHLY: Final = re.compile(r"month", re.IGNORECASE)


def _field(value: str | None, evidence: str | None) -> dict[str, str | None]:
    return {"value": value, "evidence": evidence}


def _first_keyword(
    rules: tuple[tuple[str, re.Pattern[str]], ...], text: str
) -> dict[str, str | None]:
    for value, pattern in rules:
        found = pattern.search(text)
        if found:
            return _field(value, found.group(1))
    return _field(None, None)


def _credit(text: str) -> dict[str, str | None]:
    score = _SCORE.search(text)
    if score:
        return _field(score.group(1) or score.group(2), score.group(0))
    band = _BAND.search(text)
    return _field(band.group(1).lower(), band.group(1)) if band else _field(None, None)


def _state(text: str) -> dict[str, str | None]:
    name = _STATE_NAME.search(text)
    if name:
        return _field(name.group(1), name.group(1))
    code = _STATE_CODE.search(text)
    return _field(code.group(1), code.group(1)) if code else _field(None, None)


def extract_responder(request: StructuredRequest) -> Mapping[str, Any]:
    """Answer an extraction request from the ``message`` block by the rules above."""
    text = next((block.text for block in request.untrusted if block.label == "message"), "")
    answer: dict[str, Any] = {name: _field(None, None) for name in _FIELDS}
    answer["income_period"] = None

    income = _INCOME.search(text)
    if income:
        answer["income"] = _field(income.group(0), income.group(0))
        answer["income_period"] = "monthly" if _MONTHLY.search(income.group(0)) else "annual"
    for money in _MONEY_ONLY.finditer(text):
        if income is None or not (income.start() <= money.start() < income.end()):
            answer["amount"] = _field(money.group(0), money.group(0))
            break

    answer["credit"] = _credit(text)
    answer["state"] = _state(text)
    answer["purpose"] = _first_keyword(_PURPOSE_RULES, text)
    answer["employment"] = _first_keyword(_EMPLOYMENT_RULES, text)
    return answer
