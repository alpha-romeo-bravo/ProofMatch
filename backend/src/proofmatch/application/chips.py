"""Intent chips: short read-only labels of what a run is matching on.

Written from the validated intent, so every chip is server-made text; nothing a person or a
model typed is repeated back.
"""

from typing import Final

from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose
from proofmatch.domain.intent_draft import IntentDraft

__all__ = ["format_dollars", "intent_chips"]

_PURPOSE: Final = {
    Purpose.DEBT_CONSOLIDATION: "Debt consolidation",
    Purpose.HOME_IMPROVEMENT: "Home improvement",
    Purpose.MAJOR_PURCHASE: "Major purchase",
    Purpose.MEDICAL: "Medical expenses",
    Purpose.OTHER: "Other",
}
_CREDIT: Final = {
    CreditBand.EXCELLENT: "Excellent credit",
    CreditBand.GOOD: "Good credit",
    CreditBand.FAIR: "Fair credit",
    CreditBand.POOR: "Poor credit",
    CreditBand.UNSURE: "Credit not sure",
}
_EMPLOYMENT: Final = {
    Employment.EMPLOYED: "Employed",
    Employment.SELF_EMPLOYED: "Self-employed",
    Employment.RETIRED: "Retired",
    Employment.UNEMPLOYED: "Unemployed",
    Employment.STUDENT: "Student",
}


def format_dollars(cents: int) -> str:
    """Whole cents as dollars with thousands separators; cents only when not a whole dollar."""
    dollars, remainder = divmod(cents, 100)
    text = f"${dollars:,}"
    return text if remainder == 0 else f"{text}.{remainder:02d}"


def _chip(field: str, label: str, value: str) -> dict[str, str]:
    return {"field": field, "label": label, "value": value}


def intent_chips(intent: Intent | IntentDraft) -> list[dict[str, str]]:
    """Chips for each required field that is known, then for each optional field that is.

    A complete ``Intent`` always has all six required chips.
    """
    chips: list[dict[str, str]] = []
    if intent.amount_cents is not None:
        chips.append(_chip("amount", "Amount", format_dollars(intent.amount_cents)))
    if intent.purpose is not None:
        chips.append(_chip("purpose", "Purpose", _PURPOSE[intent.purpose]))
    if intent.annual_income_cents is not None:
        chips.append(
            _chip(
                "annual_income",
                "Income",
                f"{format_dollars(intent.annual_income_cents)} per year",
            )
        )
    if intent.credit_band is not None:
        chips.append(_chip("credit_band", "Credit", _CREDIT[intent.credit_band]))
    if intent.employment is not None:
        chips.append(_chip("employment", "Employment", _EMPLOYMENT[intent.employment]))
    if intent.state is not None:
        chips.append(_chip("state", "State", intent.state))
    if intent.monthly_debt_cents is not None:
        chips.append(
            _chip(
                "monthly_debt",
                "Debt payments",
                f"{format_dollars(intent.monthly_debt_cents)} per month in debt payments",
            )
        )
    if intent.preferred_term_months is not None:
        chips.append(_chip("preferred_term", "Term", f"{intent.preferred_term_months} months"))
    if intent.max_monthly_payment_cents is not None:
        chips.append(
            _chip(
                "max_monthly_payment",
                "Monthly limit",
                f"Up to {format_dollars(intent.max_monthly_payment_cents)} per month",
            )
        )
    if intent.current_debt_apr is not None:
        rate = format(intent.current_debt_apr.normalize(), "f")
        chips.append(_chip("current_debt_apr", "Current rate", f"{rate}% on current debt"))
    return chips
