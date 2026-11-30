"""The fake model's answers to explanation and judging requests: plain rules, no understanding.

Explanation. The text blocks labelled ``offer o1``, ``offer o2`` and so on start an offer; the
blocks labelled ``offer o1 passage c3`` are that offer's passages, in order. For each offer the
answer cites its first two passages with non-empty text. The first sentence of a passage (its
whitespace collapsed, cut at a word boundary when longer than 280 characters) is both the
statement and the supporting quote, so every claim is a verbatim excerpt. The rationale comes
from a fixed list of number-free phrases by the offer's position, repeating after the last.

Judging. Each block labelled ``claim t1 cites c2`` holds ``Statement: ...`` and ``Quote: ...``.
The verdict is ``supported`` when the two are equal after collapsing whitespace, otherwise
``unsupported``. There is never a conflicting passage.

Anything else in a request is ignored.
"""

import re
import unicodedata
from collections.abc import Mapping
from typing import Any, Final

from proofmatch.application.ports import StructuredRequest

__all__ = ["explain_responder", "first_sentence", "judge_responder"]

_STATEMENT_MAX_CHARS: Final = 280
_TERM_CLAIMS_PER_OFFER: Final = 2

_OFFER_LABEL: Final = re.compile(r"offer (o\d+)")
_PASSAGE_LABEL: Final = re.compile(r"offer (o\d+) passage (c\d+)")
_CLAIM_LABEL: Final = re.compile(r"claim (t\d+) cites c\d+")
_CLAIM_TEXT: Final = re.compile(r"Statement: (.*)\nQuote: (.*)", re.DOTALL)
_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s")

_RATIONALES: Final = (
    "It matches the way you asked to borrow and keeps its costs clear.",
    "It is a sound alternative that trades off a little on cost for flexibility.",
    "It is worth a look if the first choices do not suit you.",
)


def _collapse(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def first_sentence(content: str) -> str:
    collapsed = _collapse(content)
    sentence = _SENTENCE_END.split(collapsed, maxsplit=1)[0]
    if len(sentence) <= _STATEMENT_MAX_CHARS:
        return sentence
    cut = sentence[:_STATEMENT_MAX_CHARS]
    return cut.rsplit(" ", 1)[0] if " " in cut else cut


def explain_responder(request: StructuredRequest) -> Mapping[str, Any]:
    """Answer an explanation request from its offer and passage blocks by the rules above."""
    offers: dict[str, list[tuple[str, str]]] = {}
    for block in request.untrusted:
        if (passage := _PASSAGE_LABEL.fullmatch(block.label)) is not None:
            offers.setdefault(passage.group(1), []).append((passage.group(2), block.text))
        elif (header := _OFFER_LABEL.fullmatch(block.label)) is not None:
            offers.setdefault(header.group(1), [])
    answer: list[dict[str, Any]] = []
    for position, (offer, passages) in enumerate(offers.items()):
        claims: list[dict[str, str]] = []
        for ref, content in passages:
            sentence = first_sentence(content)
            if sentence and len(claims) < _TERM_CLAIMS_PER_OFFER:
                claims.append({"statement": sentence, "passage": ref, "supporting_quote": sentence})
        answer.append(
            {
                "offer": offer,
                "term_claims": claims,
                "rationale": _RATIONALES[position % len(_RATIONALES)],
            }
        )
    return {"offers": answer}


def judge_responder(request: StructuredRequest) -> Mapping[str, Any]:
    """Answer a judging request from its claim blocks by the rules above."""
    verdicts: list[dict[str, Any]] = []
    for block in request.untrusted:
        label = _CLAIM_LABEL.fullmatch(block.label)
        text = _CLAIM_TEXT.fullmatch(block.text)
        if label is None or text is None:
            continue
        supported = _collapse(text.group(1)) == _collapse(text.group(2))
        verdicts.append(
            {
                "claim": label.group(1),
                "verdict": "supported" if supported else "unsupported",
                "conflicting_passage": None,
            }
        )
    return {"verdicts": verdicts}
