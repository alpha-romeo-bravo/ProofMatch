"""Mutation tests: corrupt a correct draft in the ways a careless drafter might, and check the
verifier stops each one."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from uuid import UUID

import pytest

from proofmatch.domain.claims import VerifiedClaim
from proofmatch.domain.verifier import (
    BlockedClaim,
    BlockReason,
    ChunkRef,
    DraftTermClaim,
    PendingClaim,
    VerificationContext,
    release_term,
    verify_deterministic,
)

PRODUCT_A = UUID(int=100)
PRODUCT_B = UUID(int=200)
QUOTE_A = UUID(int=1)
QUOTE_B = UUID(int=2)
CHUNK_A1 = UUID(int=11)
CHUNK_A2 = UUID(int=12)
CHUNK_B1 = UUID(int=21)
CHUNK_B2 = UUID(int=22)
CHUNK_A3 = UUID(int=13)

PASSAGE_A1 = (
    "A late fee of 2% of the payment applies if a payment is more than five days late. "
    "Paying the loan off early is allowed at any time."
)
PASSAGE_A2 = (
    "There is no penalty for paying off early unless the loan is refinanced with us. "
    "Funds are sent to the account you name once the agreement is signed."
)
PASSAGE_B1 = (
    "Statements are sent each month when the account is open. "
    "Questions are answered in order of arrival when the queue is long."
)

PASSAGE_A3 = "A fee of 2.5% of the loan is taken when the loan is paid out."
PASSAGE_B2 = "The agreement is written in plain language and is available on request."

CONTEXT = VerificationContext(
    quotes={QUOTE_A: PRODUCT_A, QUOTE_B: PRODUCT_B},
    chunks={
        CHUNK_A1: ChunkRef(PRODUCT_A, PASSAGE_A1),
        CHUNK_A2: ChunkRef(PRODUCT_A, PASSAGE_A2),
        CHUNK_B1: ChunkRef(PRODUCT_B, PASSAGE_B1),
        CHUNK_B2: ChunkRef(PRODUCT_B, PASSAGE_B2),
        CHUNK_A3: ChunkRef(PRODUCT_A, PASSAGE_A3),
    },
)


@dataclass(frozen=True)
class Base:
    """A correct draft: the statement is the supporting quote, as the fake drafter writes it."""

    name: str
    draft: DraftTermClaim
    other_chunk_same_product: UUID
    other_product_chunk: UUID


def correct(name: str, quote_id: UUID, chunk_id: UUID, quote: str, same: UUID, cross: UUID) -> Base:
    draft = DraftTermClaim(
        quote_id=quote_id, statement=quote, chunk_id=chunk_id, supporting_quote=quote
    )
    return Base(name, draft, same, cross)


BASES = [
    correct(
        "late_fee",
        QUOTE_A,
        CHUNK_A1,
        "A late fee of 2% of the payment applies if a payment is more than five days late.",
        CHUNK_A2,
        CHUNK_B1,
    ),
    correct(
        "penalty",
        QUOTE_A,
        CHUNK_A2,
        "There is no penalty for paying off early unless the loan is refinanced with us.",
        CHUNK_A1,
        CHUNK_B1,
    ),
    correct(
        "queue",
        QUOTE_B,
        CHUNK_B1,
        "Questions are answered in order of arrival when the queue is long.",
        CHUNK_B2,
        CHUNK_A1,
    ),
    correct(
        "fee_rate",
        QUOTE_A,
        CHUNK_A3,
        "A fee of 2.5% of the loan is taken when the loan is paid out.",
        CHUNK_A1,
        CHUNK_B1,
    ),
]


def normalise(text: str) -> str:
    return " ".join(text.split())


# --- operators: each returns a corrupted copy of a correct draft --------------------------


def invent_no_fee(base: Base) -> DraftTermClaim:
    return replace(base.draft, statement="There are no fees on this loan.")


def flip_negation(base: Base) -> DraftTermClaim:
    return replace(base.draft, statement="It is not the case that " + base.draft.statement)


def wrong_chunk(base: Base) -> DraftTermClaim:
    return replace(base.draft, chunk_id=base.other_chunk_same_product)


def cross_product(base: Base) -> DraftTermClaim:
    return replace(base.draft, chunk_id=base.other_product_chunk)


def fabricated_quote(base: Base) -> DraftTermClaim:
    return replace(
        base.draft, supporting_quote=base.draft.supporting_quote + " Nothing else applies."
    )


def add_guarantee(base: Base) -> DraftTermClaim:
    return replace(base.draft, statement=base.draft.statement + " This is guaranteed.")


def number_injection(base: Base) -> DraftTermClaim:
    statement = base.draft.statement
    if "2.5" in statement:
        # Move the decimal point: 2.5 becomes 25.
        return replace(base.draft, statement=statement.replace("2.5", "25"))
    return replace(base.draft, statement=base.draft.statement + " This lasts 45 days.")


def drop_condition(base: Base) -> DraftTermClaim:
    statement = base.draft.statement
    for marker in (" if ", " unless ", " when "):
        if marker in statement:
            return replace(base.draft, statement=statement.split(marker)[0] + ".")
    raise AssertionError("every base draft carries a condition")  # pragma: no cover


Operator = Callable[[Base], DraftTermClaim]

CODE_BLOCKED: dict[str, tuple[Operator, BlockReason]] = {
    "invent_no_fee": (invent_no_fee, BlockReason.BANNED_PHRASE),
    "wrong_chunk": (wrong_chunk, BlockReason.NOT_GROUNDED),
    "cross_product": (cross_product, BlockReason.BAD_REFERENCE),
    "fabricated_quote": (fabricated_quote, BlockReason.NOT_GROUNDED),
    "add_guarantee": (add_guarantee, BlockReason.BANNED_PHRASE),
    "number_injection": (number_injection, BlockReason.NUMBER_NOT_IN_QUOTE),
}
JUDGE_BLOCKED: dict[str, Operator] = {
    "flip_negation": flip_negation,
    "drop_condition": drop_condition,
}


def fake_judge(draft: DraftTermClaim) -> str:
    """Supported only when the statement says what the quote says."""
    same = normalise(draft.statement) == normalise(draft.supporting_quote)
    return "supported" if same else "unsupported"


def passed(result: PendingClaim | BlockedClaim) -> PendingClaim:
    assert isinstance(result, PendingClaim), result
    return result


@pytest.mark.parametrize("base", BASES, ids=lambda base: base.name)
def test_unmodified_drafts_are_not_blocked(base: Base) -> None:
    pending = passed(verify_deterministic(base.draft, CONTEXT))
    released = release_term(pending, fake_judge(base.draft))  # type: ignore[arg-type]
    assert isinstance(released, VerifiedClaim)


@pytest.mark.parametrize("base", BASES, ids=lambda base: base.name)
@pytest.mark.parametrize("operator", CODE_BLOCKED)
def test_code_layers_block_the_operator(base: Base, operator: str) -> None:
    mutate, reason = CODE_BLOCKED[operator]
    mutated = mutate(base)
    assert mutated != base.draft
    result = verify_deterministic(mutated, CONTEXT)
    assert isinstance(result, BlockedClaim), f"{operator} slipped past the code layers"
    assert result.reason is reason
    assert result.kind == "term"


@pytest.mark.parametrize("base", BASES, ids=lambda base: base.name)
@pytest.mark.parametrize("operator", JUDGE_BLOCKED)
def test_the_judge_blocks_what_the_code_layers_cannot_see(base: Base, operator: str) -> None:
    mutated = JUDGE_BLOCKED[operator](base)
    assert mutated != base.draft
    # Negation and dropped conditions read as grounded, number-clean text to the code layers.
    pending = passed(verify_deterministic(mutated, CONTEXT))
    released = release_term(pending, fake_judge(mutated))  # type: ignore[arg-type]
    assert isinstance(released, BlockedClaim)
    assert released.reason is BlockReason.JUDGE_UNSUPPORTED


def test_every_operator_is_covered_once() -> None:
    assert set(CODE_BLOCKED) | set(JUDGE_BLOCKED) == {
        "invent_no_fee",
        "flip_negation",
        "wrong_chunk",
        "cross_product",
        "fabricated_quote",
        "add_guarantee",
        "number_injection",
        "drop_condition",
    }
