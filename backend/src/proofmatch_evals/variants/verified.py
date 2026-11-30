"""Variant C: what the production pipeline showed, as sentences."""

from proofmatch_evals.variants import Written, offer_ref
from proofmatch_evals.variants.capture import Capture

__all__ = ["sentences"]

#: What a template rationale, written by the server, is tied to.
_TEMPLATE_REF = "ranking.components"


def sentences(capture: Capture) -> list[Written]:
    """The term claims and model rationales shown for a run's offers, in rank order.

    Server facts and the template rationale are written by the server and are left out. Each
    term claim was released by the judge, so its verdict is ``supported``.
    """
    outcome = capture.outcome
    if outcome is None:
        return []
    shown: list[Written] = []
    for position, offer in enumerate(capture.offers, start=1):
        ref = offer_ref(position)
        for claim in outcome.claims.get(offer.quote_id, []):
            if claim.kind == "term":
                shown.append(Written(ref, claim.text, "term", verdict="supported"))
            elif claim.kind == "rationale" and claim.field_ref != _TEMPLATE_REF:
                shown.append(Written(ref, claim.text, "rationale"))
    return shown
