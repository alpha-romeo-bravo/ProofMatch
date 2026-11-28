"""Deterministic verification of drafted claims: references, grounding and language policy.

A draft is untrusted text. ``verify_deterministic`` runs the three code-only layers on it and
returns either a ``PendingClaim`` (passed, but not yet released) or a ``BlockedClaim`` with a
reason and no text. A pending claim becomes a ``VerifiedClaim`` only through a release function,
and a term claim needs the judge's verdict first; if the judge is unavailable the claim is
withheld. Every failure path closes: nothing is shown unless every layer said yes.
"""

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal
from uuid import UUID

from proofmatch.domain.claims import VerifiedClaim, _issue

__all__ = [
    "VERIFIER_VERSION",
    "BlockReason",
    "BlockedClaim",
    "ChunkRef",
    "DraftRationale",
    "DraftTermClaim",
    "PendingClaim",
    "VerificationContext",
    "release_rationale",
    "release_term",
    "verify_deterministic",
    "withhold",
]

VERIFIER_VERSION: Final = "verifier.v1"

type DraftKind = Literal["term", "rationale"]
type Verdict = Literal["supported", "unsupported", "contradicted"]

_PASSED: Final = object()

_RATIONALE_MAX_CHARS = 240

_NUMBER_WORDS = (
    "zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    "|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
    "|eighty|ninety|hundred|thousand|million|billion|dozen|half|percent"
)
# A digit run keeps a "." between digits ("2.5" is not "25"); a trailing "." ends a sentence.
_NUMBER = re.compile(rf"\d+(?:[.,]\d+)*|\b(?:{_NUMBER_WORDS})\b", re.IGNORECASE)

# Whole words only, so "bestow" and "approval" pass. Words from the source passage block too:
# an injected or boastful passage must not be shown even when it is quoted exactly.
_BANNED = re.compile(
    r"\bguarantee(?:d|s)?\b|\b(?:pre[\s-]?)?approved\b|\bno[\s-]+fees\b|\brisk[\s-]*free\b|\bbest\b",
    re.IGNORECASE,
)

_WORD = re.compile(r"\S+")


class BlockReason(StrEnum):
    """Why a draft was not released."""

    BAD_REFERENCE = "bad_reference"
    NOT_GROUNDED = "not_grounded"
    NUMBER_NOT_IN_QUOTE = "number_not_in_quote"
    BANNED_PHRASE = "banned_phrase"
    RATIONALE_POLICY = "rationale_policy"
    JUDGE_UNSUPPORTED = "judge_unsupported"
    JUDGE_CONTRADICTED = "judge_contradicted"
    JUDGE_UNAVAILABLE = "judge_unavailable"


@dataclass(frozen=True, slots=True)
class DraftTermClaim:
    """A model-drafted statement about a product term, with the passage it says supports it."""

    quote_id: UUID
    statement: str
    chunk_id: UUID
    supporting_quote: str


@dataclass(frozen=True, slots=True)
class DraftRationale:
    """A model-drafted short reason for an offer's place in the ranking."""

    quote_id: UUID
    text: str


@dataclass(frozen=True, slots=True)
class ChunkRef:
    """A retrieved passage: the product version it belongs to and its full text."""

    product_version_id: UUID
    content: str


@dataclass(frozen=True, slots=True)
class VerificationContext:
    """What a draft may refer to: each quote's product version and the retrieved passages."""

    quotes: Mapping[UUID, UUID]
    chunks: Mapping[UUID, ChunkRef]


@dataclass(frozen=True, slots=True)
class BlockedClaim:
    """A draft that was not released. It carries no text, so none can leak."""

    quote_id: UUID
    kind: DraftKind
    reason: BlockReason


@dataclass(frozen=True, slots=True, init=False)
class PendingClaim:
    """A draft that passed the code checks. It still needs a release call to be shown."""

    quote_id: UUID
    kind: DraftKind
    text: str
    chunk_id: UUID | None
    evidence_start: int | None
    evidence_end: int | None

    def __init__(
        self,
        *,
        _token: object,
        quote_id: UUID,
        kind: DraftKind,
        text: str,
        chunk_id: UUID | None,
        evidence_start: int | None,
        evidence_end: int | None,
    ) -> None:
        if _token is not _PASSED:
            raise TypeError("PendingClaim can only be made by the verifier")
        values = {
            "quote_id": quote_id,
            "kind": kind,
            "text": text,
            "chunk_id": chunk_id,
            "evidence_start": evidence_start,
            "evidence_end": evidence_end,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)


def _normalise(text: str) -> str:
    """NFC, then every whitespace run becomes one space and the ends are stripped."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _number_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _NUMBER.finditer(text):
        token = match.group()
        tokens.add(token.replace(",", "") if token[0].isdigit() else token.lower())
    return tokens


def _original_offset(word: str, normalised_offset: int) -> int:
    """Index in ``word`` whose composed prefix is ``normalised_offset`` characters long.

    The latest such index is used, so a combining mark stays with the letter it modifies.
    """
    return max(
        (
            index
            for index in range(len(word) + 1)
            if len(unicodedata.normalize("NFC", word[:index])) == normalised_offset
        ),
        default=len(word),
    )


def _locate(content: str, quote: str) -> tuple[int, int] | None:
    """Offsets into ``content`` of the first place the normalised ``quote`` occurs, else None."""
    words = list(_WORD.finditer(content))
    folded = [unicodedata.normalize("NFC", word.group()) for word in words]
    word_starts: list[int] = []
    position = 0
    for text in folded:
        word_starts.append(position)
        position += len(text) + 1
    at = " ".join(folded).find(quote)
    if at < 0:
        return None
    last = at + len(quote) - 1
    first_index = bisect_right(word_starts, at) - 1
    last_index = bisect_right(word_starts, last) - 1
    first, final = words[first_index], words[last_index]
    start = first.start() + _original_offset(first.group(), at - word_starts[first_index])
    end = final.start() + _original_offset(final.group(), last + 1 - word_starts[last_index])
    if _normalise(content[start:end]) != quote:
        return None
    return start, end


def _block(quote_id: UUID, kind: DraftKind, reason: BlockReason) -> BlockedClaim:
    return BlockedClaim(quote_id=quote_id, kind=kind, reason=reason)


def _pending(
    quote_id: UUID,
    kind: DraftKind,
    text: str,
    chunk_id: UUID | None = None,
    span: tuple[int, int] | None = None,
) -> PendingClaim:
    return PendingClaim(
        _token=_PASSED,
        quote_id=quote_id,
        kind=kind,
        text=text,
        chunk_id=chunk_id,
        evidence_start=span[0] if span else None,
        evidence_end=span[1] if span else None,
    )


def _verify_term(
    draft: DraftTermClaim, context: VerificationContext
) -> PendingClaim | BlockedClaim:
    quote_id = draft.quote_id
    product = context.quotes.get(quote_id)
    chunk = context.chunks.get(draft.chunk_id)
    if product is None or chunk is None or chunk.product_version_id != product:
        return _block(quote_id, "term", BlockReason.BAD_REFERENCE)

    statement = _normalise(draft.statement)
    supporting = _normalise(draft.supporting_quote)
    if not statement or not supporting:
        return _block(quote_id, "term", BlockReason.NOT_GROUNDED)
    span = _locate(chunk.content, supporting)
    if span is None:
        return _block(quote_id, "term", BlockReason.NOT_GROUNDED)

    if not _number_tokens(statement) <= _number_tokens(supporting):
        return _block(quote_id, "term", BlockReason.NUMBER_NOT_IN_QUOTE)
    if _BANNED.search(statement):
        return _block(quote_id, "term", BlockReason.BANNED_PHRASE)
    return _pending(quote_id, "term", statement, draft.chunk_id, span)


def _verify_rationale(
    draft: DraftRationale, context: VerificationContext
) -> PendingClaim | BlockedClaim:
    quote_id = draft.quote_id
    if quote_id not in context.quotes:
        return _block(quote_id, "rationale", BlockReason.BAD_REFERENCE)

    text = _normalise(draft.text)
    if _number_tokens(text):
        return _block(quote_id, "rationale", BlockReason.RATIONALE_POLICY)
    if _BANNED.search(text):
        return _block(quote_id, "rationale", BlockReason.BANNED_PHRASE)
    if not 1 <= len(draft.text.strip()) <= _RATIONALE_MAX_CHARS:
        return _block(quote_id, "rationale", BlockReason.RATIONALE_POLICY)
    return _pending(quote_id, "rationale", text)


def verify_deterministic(
    draft: DraftTermClaim | DraftRationale, context: VerificationContext
) -> PendingClaim | BlockedClaim:
    """Run the reference, grounding and language checks, in that order, on one draft."""
    if isinstance(draft, DraftTermClaim):
        return _verify_term(draft, context)
    return _verify_rationale(draft, context)


def release_term(
    pending: PendingClaim, verdict: Verdict, *, claim_id: UUID | None = None
) -> VerifiedClaim | BlockedClaim:
    """Release a term claim only when the judge found it supported by its quote."""
    if pending.kind != "term":
        raise TypeError("release_term needs a pending term claim")
    match verdict:
        case "supported":
            return _issue(
                quote_id=pending.quote_id,
                kind="term",
                text=pending.text,
                chunk_id=pending.chunk_id,
                evidence_start=pending.evidence_start,
                evidence_end=pending.evidence_end,
                claim_id=claim_id,
            )
        case "unsupported":
            return _block(pending.quote_id, "term", BlockReason.JUDGE_UNSUPPORTED)
        case "contradicted":
            return _block(pending.quote_id, "term", BlockReason.JUDGE_CONTRADICTED)
        case _:
            raise ValueError(f"unknown judge verdict: {verdict!r}")


def release_rationale(pending: PendingClaim, *, claim_id: UUID | None = None) -> VerifiedClaim:
    """Release a rationale that passed the code checks; call only after the judge call worked."""
    if pending.kind != "rationale":
        raise TypeError("release_rationale needs a pending rationale")
    return _issue(quote_id=pending.quote_id, kind="rationale", text=pending.text, claim_id=claim_id)


def withhold(pending: PendingClaim) -> BlockedClaim:
    """Fail closed when the judge could not be reached."""
    return _block(pending.quote_id, pending.kind, BlockReason.JUDGE_UNAVAILABLE)
