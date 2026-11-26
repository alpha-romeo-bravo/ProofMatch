"""Intent chips: short read-only labels of what a run is matching on.

Written from the validated intent, so every chip is server-made text; nothing a person or a
model typed is repeated back.
"""

from typing import Final

from proofmatch.domain.intent import CreditBand, Employment, Intent, Purpose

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


def intent_chips(intent: Intent) -> list[dict[str, str]]:
    """Chips for every required field, then for each optional field that is present."""
    chips = [
        _chip("amount", "Amount", format_dollars(intent.amount_cents)),
        _chip("purpose", "Purpose", _PURPOSE[intent.purpose]),
        _chip(
            "annual_income",
            "Income",
            f"{format_dollars(intent.annual_income_cents)} per year",
        ),
        _chip("credit_band", "Credit", _CREDIT[intent.credit_band]),
        _chip("employment", "Employment", _EMPLOYMENT[intent.employment]),
        _chip("state", "State", intent.state),
    ]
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
