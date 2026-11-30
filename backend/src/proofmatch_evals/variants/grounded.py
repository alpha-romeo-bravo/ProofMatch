"""Variant B: what the production drafting step wrote, shown without the verifier.

Every drafted statement and rationale is shown as if the checks had let it through. The checks
did run, in the pipeline of the same run, and what they decided is recorded with each sentence:
the reason the code checks blocked it, or the judge's verdict. Nothing is asked of the model
again.
"""

import unicodedata

from proofmatch.application.explaining import OfferDraft
from proofmatch.domain.verifier import BlockReason
from proofmatch_evals.variants import Written, offer_ref
from proofmatch_evals.variants.capture import Capture

__all__ = ["sentences"]

_TEMPLATE_REF = "ranking.components"
_JUDGE_VERDICTS = {
    BlockReason.JUDGE_UNSUPPORTED: "unsupported",
    BlockReason.JUDGE_CONTRADICTED: "contradicted",
}


def _normalise(text: str) -> str:
    """The text as the verifier keeps it: composed, with every run of whitespace one space."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def sentences(capture: Capture) -> list[Written]:
    """The statements and rationales the model drafted, in rank order.

    A draft that failed leaves nothing to show. The model's answers for an offer are read in
    order against what the pipeline released and blocked for that offer.
    """
    output = capture.drafted.output
    outcome = capture.outcome
    if output is None or outcome is None:
        return []
    drafts = {draft.offer: draft for draft in output.offers}
    written: list[Written] = []
    for position, offer in enumerate(capture.offers, start=1):
        ref = offer_ref(position)
        draft: OfferDraft | None = drafts.get(ref)
        if draft is None:
            continue
        claims = outcome.claims.get(offer.quote_id, [])
        blocked = [item for item in outcome.blocked if item.quote_id == offer.quote_id]
        released = [claim.text for claim in claims if claim.kind == "term"]
        refused = [item.reason for item in blocked if item.kind == "term"]
        for term in draft.term_claims:
            text = _normalise(term.statement)
            if released and released[0] == text:
                released.pop(0)
                written.append(Written(ref, text, "term", verdict="supported"))
            else:
                reason = refused.pop(0) if refused else None
                written.append(_judged(ref, text, "term", reason))
        text = _normalise(draft.rationale)
        model_rationale = any(
            claim.kind == "rationale" and claim.field_ref != _TEMPLATE_REF for claim in claims
        )
        reason = next((item.reason for item in blocked if item.kind == "rationale"), None)
        written.append(_judged(ref, text, "rationale", None if model_rationale else reason))
    return written


def _judged(ref: str, text: str, kind: str, reason: BlockReason | None) -> Written:
    """A sentence the pipeline did not release (``reason`` says why) or did not look at."""
    if reason in _JUDGE_VERDICTS:
        return Written(ref, text, kind, verdict=_JUDGE_VERDICTS[reason])
    if reason is None or reason is BlockReason.JUDGE_UNAVAILABLE:
        return Written(ref, text, kind)
    return Written(ref, text, kind, blocked=reason.value)
