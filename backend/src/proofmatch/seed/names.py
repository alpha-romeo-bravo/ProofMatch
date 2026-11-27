"""Invented names for the synthetic catalog.

Every name is a made-up word or a plain English phrase. None is meant to resemble a real
lender, and none implies a regulated institution.
"""

from typing import Final

__all__ = ["NEAR_DUPLICATE_SUFFIX", "PARTNER_NAMES", "PRODUCT_TITLES"]

#: ``(key, display name)`` for the six partners, in a fixed order.
PARTNER_NAMES: Final[tuple[tuple[str, str], ...]] = (
    ("brindlewick", "Brindlewick"),
    ("saltmarrow", "Saltmarrow"),
    ("fernhollow", "Fernhollow"),
    ("cindergale", "Cindergale"),
    ("mossquill", "Mossquill"),
    ("larkspindle", "Larkspindle"),
)

#: Eight titles per partner, one for each product archetype, in the generator's order:
#: starter, steady, prime, consolidation, home, medical, flexible, self-employed.
PRODUCT_TITLES: Final[dict[str, tuple[str, ...]]] = {
    "brindlewick": (
        "First Step",
        "Steady Lane",
        "Highland",
        "Card Clearer",
        "Hearth Fix",
        "Care Bridge",
        "Open Road",
        "Solo Builder",
    ),
    "saltmarrow": (
        "Small Start",
        "Level Ground",
        "Crestline",
        "Debt Ebb",
        "Home Mooring",
        "Wellspring",
        "Wide Berth",
        "Own Account",
    ),
    "fernhollow": (
        "Seedling",
        "Even Keel",
        "Canopy",
        "One Payment",
        "Repair Loop",
        "Recovery",
        "Everyday",
        "Freelance",
    ),
    "cindergale": (
        "Ember",
        "Hearthline",
        "Flare",
        "Settle Up",
        "Mend Work",
        "Aid Line",
        "Broad Path",
        "Independent",
    ),
    "mossquill": (
        "Sprout",
        "Steady Moss",
        "Evergreen",
        "Combine",
        "Renew",
        "Health Step",
        "Anywhere",
        "Self Made",
    ),
    "larkspindle": (
        "Shallows",
        "Midstream",
        "Deepwater",
        "Clear Slate",
        "Harbor Home",
        "Remedy",
        "Fair Wind",
        "Sole Trader",
    ),
}

#: Added to a product's title for its near-duplicate twin.
NEAR_DUPLICATE_SUFFIX: Final = "Plus"
