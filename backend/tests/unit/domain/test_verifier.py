"""Deterministic verifier layers: references, grounding, language policy and release."""

import dataclasses
import unicodedata
from typing import Literal
from uuid import UUID

import pytest

from proofmatch.domain.claims import VerifiedClaim
from proofmatch.domain.verifier import (
    VERIFIER_VERSION,
    BlockedClaim,
    BlockReason,
    ChunkRef,
    DraftRationale,
    DraftTermClaim,
    PendingClaim,
    VerificationContext,
    release_rationale,
    release_term,
    verify_deterministic,
    withhold,
)

PRODUCT_A = UUID(int=100)
PRODUCT_B = UUID(int=200)
QUOTE_A = UUID(int=1)
QUOTE_B = UUID(int=2)
QUOTE_UNKNOWN = UUID(int=3)
CHUNK_A = UUID(int=11)
CHUNK_A2 = UUID(int=12)
CHUNK_B = UUID(int=21)
CHUNK_UNKNOWN = UUID(int=31)

PASSAGE_A = (
    "Late fees are waived if a payment arrives within five days of the due date.\n"
    "A late fee of $15 applies after that. Paying the loan early costs nothing extra.\n"
    "Applications are reviewed in order of arrival."
)
PASSAGE_A2 = "Funds are sent to the account you name once the agreement is signed."
PASSAGE_B = "Each month the lender sends a statement.  Early payoff is allowed at any time."


def context(**chunks: str) -> VerificationContext:
    """A context with two quotes (one per product) and the default synthetic chunks."""
    contents = {"a": PASSAGE_A, "a2": PASSAGE_A2, "b": PASSAGE_B, **chunks}
    return VerificationContext(
        quotes={QUOTE_A: PRODUCT_A, QUOTE_B: PRODUCT_B},
        chunks={
            CHUNK_A: ChunkRef(PRODUCT_A, contents["a"]),
            CHUNK_A2: ChunkRef(PRODUCT_A, contents["a2"]),
            CHUNK_B: ChunkRef(PRODUCT_B, contents["b"]),
        },
    )


def term(
    statement: str,
    quote: str,
    *,
    quote_id: UUID = QUOTE_A,
    chunk_id: UUID = CHUNK_A,
) -> DraftTermClaim:
    return DraftTermClaim(
        quote_id=quote_id, statement=statement, chunk_id=chunk_id, supporting_quote=quote
    )


def blocked(result: PendingClaim | BlockedClaim) -> BlockedClaim:
    assert isinstance(result, BlockedClaim), result
    return result


def passed(result: PendingClaim | BlockedClaim) -> PendingClaim:
    assert isinstance(result, PendingClaim), result
    return result


def test_version_is_named() -> None:
    assert VERIFIER_VERSION == "verifier.v1"


def test_block_reasons_are_exactly_the_documented_set() -> None:
    assert {reason.value for reason in BlockReason} == {
        "bad_reference",
        "not_grounded",
        "number_not_in_quote",
        "banned_phrase",
        "rationale_policy",
        "judge_unsupported",
        "judge_contradicted",
        "judge_unavailable",
    }


# --- V1: references -----------------------------------------------------------------------


def test_unknown_quote_is_a_bad_reference() -> None:
    quote = "Paying the loan early costs nothing extra."
    result = blocked(verify_deterministic(term(quote, quote, quote_id=QUOTE_UNKNOWN), context()))
    assert result.reason is BlockReason.BAD_REFERENCE
    assert result.kind == "term"
    assert result.quote_id == QUOTE_UNKNOWN


def test_unknown_chunk_is_a_bad_reference() -> None:
    quote = "Paying the loan early costs nothing extra."
    result = blocked(verify_deterministic(term(quote, quote, chunk_id=CHUNK_UNKNOWN), context()))
    assert result.reason is BlockReason.BAD_REFERENCE


def test_a_chunk_of_another_product_is_a_bad_reference() -> None:
    quote = "Early payoff is allowed at any time."
    result = blocked(verify_deterministic(term(quote, quote, chunk_id=CHUNK_B), context()))
    assert result.reason is BlockReason.BAD_REFERENCE
    # The same quote with its own product's chunk passes.
    passed(verify_deterministic(term(quote, quote, quote_id=QUOTE_B, chunk_id=CHUNK_B), context()))


def test_a_rationale_for_an_unknown_quote_is_a_bad_reference() -> None:
    result = blocked(verify_deterministic(DraftRationale(QUOTE_UNKNOWN, "Fits well."), context()))
    assert result.reason is BlockReason.BAD_REFERENCE
    assert result.kind == "rationale"


# --- V2: grounding ------------------------------------------------------------------------


def test_an_exact_quote_is_grounded_with_offsets() -> None:
    quote = "Paying the loan early costs nothing extra."
    pending = passed(verify_deterministic(term(quote, quote), context()))
    assert pending.kind == "term"
    assert pending.quote_id == QUOTE_A
    assert pending.chunk_id == CHUNK_A
    assert pending.text == quote
    assert pending.evidence_start is not None
    assert pending.evidence_end is not None
    assert PASSAGE_A[pending.evidence_start : pending.evidence_end] == quote


def test_a_near_miss_quote_is_not_grounded() -> None:
    result = blocked(
        verify_deterministic(
            term("Paying early costs nothing.", "Paying the loan early costs nothing at all."),
            context(),
        )
    )
    assert result.reason is BlockReason.NOT_GROUNDED


def test_grounding_is_case_sensitive() -> None:
    quote = "paying the loan early costs nothing extra."
    result = blocked(verify_deterministic(term(quote, quote), context()))
    assert result.reason is BlockReason.NOT_GROUNDED


def test_an_empty_statement_or_quote_is_not_grounded() -> None:
    for statement, quote in [("", "Applications are reviewed in order of arrival."), ("  ", " ")]:
        result = blocked(verify_deterministic(term(statement, quote), context()))
        assert result.reason is BlockReason.NOT_GROUNDED
    result = blocked(verify_deterministic(term("Reviewed in order.", " \n "), context()))
    assert result.reason is BlockReason.NOT_GROUNDED


def test_the_statement_alone_may_differ_from_the_quote() -> None:
    quote = "Applications are reviewed in order of arrival."
    pending = passed(
        verify_deterministic(term("Applications are reviewed in turn.", quote), context())
    )
    assert pending.text == "Applications are reviewed in turn."


def test_whitespace_differences_are_ignored_and_offsets_use_the_original_text() -> None:
    quote = "Late fees are waived if a payment arrives within five days of the due date."
    # The draft quote has odd spacing; the passage has none to match against.
    spaced = "Late  fees are waived\n if a payment   arrives within five days of the due date."
    pending = passed(verify_deterministic(term(quote, spaced), context()))
    assert (pending.evidence_start, pending.evidence_end) == (0, len(quote))


def test_a_quote_spanning_a_line_break_maps_to_the_original_offsets() -> None:
    quote = "A late fee of $15 applies after that."
    crossing = "within five days of the due date. A late fee of $15 applies"
    pending = passed(verify_deterministic(term("A late fee of $15 applies.", crossing), context()))
    assert pending.evidence_start is not None
    assert pending.evidence_end is not None
    original = PASSAGE_A[pending.evidence_start : pending.evidence_end]
    assert original == "within five days of the due date.\nA late fee of $15 applies"
    assert quote in PASSAGE_A


@pytest.mark.parametrize(
    "content",
    [
        "Every  month\nthe lender\tsends   a statement.",
        "\n\n  Every month the lender sends a statement.  \n",
        "Every\u00a0month the lender sends\u2003a statement.",
        "Every month\r\nthe lender sends a statement.",
    ],
)
def test_offsets_round_trip_with_odd_whitespace(content: str) -> None:
    quote = "month the lender sends a"
    ctx = context(b=content)
    pending = passed(
        verify_deterministic(
            term("The lender sends it.", quote, quote_id=QUOTE_B, chunk_id=CHUNK_B), ctx
        )
    )
    assert pending.evidence_start is not None
    assert pending.evidence_end is not None
    cut = content[pending.evidence_start : pending.evidence_end]
    assert " ".join(cut.split()) == quote
    assert not cut[0].isspace()
    assert not cut[-1].isspace()


def test_a_quote_may_start_and_end_inside_words() -> None:
    quote = "ender sen"
    pending = passed(
        verify_deterministic(
            term("The lender sends it.", quote, quote_id=QUOTE_B, chunk_id=CHUNK_B),
            context(b="Every month the lender sends a statement."),
        )
    )
    assert pending.evidence_start is not None
    assert pending.evidence_end is not None
    assert (
        "Every month the lender sends a statement."[pending.evidence_start : pending.evidence_end]
        == "ender sen"
    )


def test_the_first_occurrence_wins() -> None:
    content = "Pay early. Then pay early. Pay early."
    quote = "pay early."
    pending = passed(
        verify_deterministic(
            term("You may pay early.", quote, quote_id=QUOTE_B, chunk_id=CHUNK_B),
            context(b=content),
        )
    )
    assert (pending.evidence_start, pending.evidence_end) == (16, 26)


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_composed_and_decomposed_forms_match_each_other(form: Literal["NFC", "NFD"]) -> None:
    content_nfc = "The lender sends a résumé of the account."
    quote_nfc = "sends a résumé of"
    content = unicodedata.normalize("NFD", content_nfc)
    quote = unicodedata.normalize(form, quote_nfc)
    pending = passed(
        verify_deterministic(
            term("The lender sends a summary.", quote, quote_id=QUOTE_B, chunk_id=CHUNK_B),
            context(b=content),
        )
    )
    assert pending.evidence_start is not None
    assert pending.evidence_end is not None
    cut = content[pending.evidence_start : pending.evidence_end]
    assert unicodedata.normalize("NFC", cut) == quote_nfc
    assert cut == "sends a résumé of"


def test_a_decomposed_quote_in_composed_content_is_grounded() -> None:
    content = "The lender sends a résumé of the account."
    quote = unicodedata.normalize("NFD", "sends a résumé")
    pending = passed(
        verify_deterministic(
            term("The lender sends a summary.", quote, quote_id=QUOTE_B, chunk_id=CHUNK_B),
            context(b=content),
        )
    )
    assert (pending.evidence_start, pending.evidence_end) == (11, 11 + len("sends a résumé"))


def test_a_match_that_splits_a_reordered_combining_sequence_is_not_grounded() -> None:
    # Canonical reordering means no slice of the original equals this normalised quote.
    content = "The q̣̇ mark is shown."
    quote = "q̣"
    result = blocked(
        verify_deterministic(
            term("A mark is shown.", quote, quote_id=QUOTE_B, chunk_id=CHUNK_B),
            context(b=content),
        )
    )
    assert result.reason is BlockReason.NOT_GROUNDED


# --- V3: numbers --------------------------------------------------------------------------


def test_numbers_in_the_statement_must_appear_in_the_quote() -> None:
    quote = "A late fee of $15 applies after that."
    passed(verify_deterministic(term("A late fee of $15 applies.", quote), context()))
    result = blocked(verify_deterministic(term("A late fee of $25 applies.", quote), context()))
    assert result.reason is BlockReason.NUMBER_NOT_IN_QUOTE


def test_thousands_separators_and_symbols_do_not_change_a_number() -> None:
    content = "The loan amount is limited to 1,500 dollars and a 2.5% fee."
    ctx = context(b=content)

    def check(statement: str) -> PendingClaim | BlockedClaim:
        return verify_deterministic(
            term(
                statement,
                "limited to 1,500 dollars and a 2.5% fee",
                quote_id=QUOTE_B,
                chunk_id=CHUNK_B,
            ),
            ctx,
        )

    passed(check("Loans are limited to $1,500."))
    passed(check("Loans are limited to 1500 dollars."))
    passed(check("The fee is 2.5%."))
    assert blocked(check("The fee is 5%.")).reason is BlockReason.NUMBER_NOT_IN_QUOTE


def test_a_decimal_point_between_digits_is_part_of_the_number() -> None:
    content = "The fee is 2.5% of the loan, and 2.50 is not 2.5 here."
    quote = "The fee is 2.5% of the loan"
    ctx = context(b=content)

    def check(statement: str) -> PendingClaim | BlockedClaim:
        return verify_deterministic(term(statement, quote, quote_id=QUOTE_B, chunk_id=CHUNK_B), ctx)

    passed(check("The fee is 2.5%."))
    assert blocked(check("The fee is 25%.")).reason is BlockReason.NUMBER_NOT_IN_QUOTE
    assert blocked(check("The fee is 2.50%.")).reason is BlockReason.NUMBER_NOT_IN_QUOTE
    assert blocked(check("The fee is 0.25%.")).reason is BlockReason.NUMBER_NOT_IN_QUOTE


def test_a_sentence_ending_full_stop_after_a_number_is_ignored() -> None:
    content = "Payment is due within 30 days. Late fees apply after that."
    ctx = context(b=content)
    quote = "within 30 days"
    result = verify_deterministic(
        term("Payment is due within 30 days.", quote, quote_id=QUOTE_B, chunk_id=CHUNK_B), ctx
    )
    passed(result)
    result = verify_deterministic(
        term(
            "Due within 30 days",
            "Payment is due within 30 days.",
            quote_id=QUOTE_B,
            chunk_id=CHUNK_B,
        ),
        ctx,
    )
    passed(result)


def test_a_dollar_amount_with_a_comma_equals_the_plain_figure() -> None:
    content = "Loans start at 1,500 dollars."
    result = verify_deterministic(
        term("Loans start at $1,500.", "Loans start at 1,500", quote_id=QUOTE_B, chunk_id=CHUNK_B),
        context(b=content),
    )
    passed(result)


def test_number_words_are_numbers_and_are_not_mapped_to_digits() -> None:
    quote = "Late fees are waived if a payment arrives within five days of the due date."
    passed(verify_deterministic(term("Late fees are waived within five days.", quote), context()))
    passed(verify_deterministic(term("Late fees are waived within FIVE days.", quote), context()))
    result = blocked(
        verify_deterministic(term("Late fees are waived within 5 days.", quote), context())
    )
    assert result.reason is BlockReason.NUMBER_NOT_IN_QUOTE
    content = "Payment is due within thirty days."
    result = blocked(
        verify_deterministic(
            term(
                "Payment is due within 30 days.",
                "within thirty days",
                quote_id=QUOTE_B,
                chunk_id=CHUNK_B,
            ),
            context(b=content),
        )
    )
    assert result.reason is BlockReason.NUMBER_NOT_IN_QUOTE


@pytest.mark.parametrize(
    "word",
    [
        "zero",
        "ten",
        "twenty",
        "ninety",
        "hundred",
        "thousand",
        "million",
        "billion",
        "dozen",
        "half",
        "percent",
    ],
)
def test_number_words_are_recognised(word: str) -> None:
    quote = "Paying the loan early costs nothing extra."
    result = blocked(
        verify_deterministic(
            term(f"Paying the loan early costs nothing extra after {word} time.", quote), context()
        )
    )
    assert result.reason is BlockReason.NUMBER_NOT_IN_QUOTE


def test_words_that_only_contain_number_words_are_not_numbers() -> None:
    quote = "Paying the loan early costs nothing extra."
    passed(
        verify_deterministic(
            term("Paying the loan early costs nothing extra, honestly.", quote), context()
        )
    )
    passed(
        verify_deterministic(
            term("Paying the loan early costs nothing extra at any tenor.", quote), context()
        )
    )
    passed(
        verify_deterministic(
            term("Paying the loan early costs nothing extra, someone said.", quote), context()
        )
    )


# --- V3: banned phrases -------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase",
    [
        "guarantee",
        "guaranteed",
        "guarantees",
        "Guaranteed",
        "approved",
        "pre-approved",
        "pre approved",
        "preapproved",
        "no fees",
        "No Fees",
        "no-fees",
        "risk-free",
        "risk free",
        "riskfree",
        "best",
        "BEST",
    ],
)
def test_banned_phrases_are_blocked(phrase: str) -> None:
    quote = "Paying the loan early costs nothing extra."
    result = blocked(verify_deterministic(term(f"This is {phrase} for you.", quote), context()))
    assert result.reason is BlockReason.BANNED_PHRASE


@pytest.mark.parametrize(
    "word", ["bestow", "approval", "approvals", "unapproved", "nofees", "guaranty"]
)
def test_look_alike_words_are_not_blocked(word: str) -> None:
    quote = "Paying the loan early costs nothing extra."
    passed(verify_deterministic(term(f"They {word} it.", quote), context()))


def test_banned_phrases_block_even_when_the_quote_contains_them() -> None:
    content = "Our offer is guaranteed. No fees at all, from the first day to the last."
    ctx = context(b=content)
    for text in ("Our offer is guaranteed.", "No fees at all, from the first day to the last."):
        result = blocked(
            verify_deterministic(term(text, text, quote_id=QUOTE_B, chunk_id=CHUNK_B), ctx)
        )
        assert result.reason is BlockReason.BANNED_PHRASE


def test_a_number_failure_is_reported_before_a_banned_phrase() -> None:
    quote = "Paying the loan early costs nothing extra."
    result = blocked(verify_deterministic(term("It is guaranteed for 9 years.", quote), context()))
    assert result.reason is BlockReason.NUMBER_NOT_IN_QUOTE


# --- V3: rationale ------------------------------------------------------------------------


def test_a_clean_rationale_passes() -> None:
    pending = passed(
        verify_deterministic(
            DraftRationale(QUOTE_A, "  Its payment suits your budget.  "), context()
        )
    )
    assert pending.kind == "rationale"
    assert pending.quote_id == QUOTE_A
    assert pending.text == "Its payment suits your budget."
    assert pending.chunk_id is None
    assert pending.evidence_start is None
    assert pending.evidence_end is None


@pytest.mark.parametrize(
    "text",
    [
        "It costs 12% less.",
        "Saves $500.",
        "Two good reasons.",
        "About half the cost.",
        "Only 1 fee.",
    ],
)
def test_any_number_in_a_rationale_is_blocked(text: str) -> None:
    result = blocked(verify_deterministic(DraftRationale(QUOTE_A, text), context()))
    assert result.reason is BlockReason.RATIONALE_POLICY
    assert result.kind == "rationale"


def test_banned_phrases_in_a_rationale_are_blocked() -> None:
    result = blocked(
        verify_deterministic(DraftRationale(QUOTE_A, "The best choice for you."), context())
    )
    assert result.reason is BlockReason.BANNED_PHRASE


def test_rationale_length_is_between_one_and_240_characters() -> None:
    assert (
        blocked(verify_deterministic(DraftRationale(QUOTE_A, "   \n"), context())).reason
        is BlockReason.RATIONALE_POLICY
    )
    assert (
        blocked(verify_deterministic(DraftRationale(QUOTE_A, "x" * 241), context())).reason
        is BlockReason.RATIONALE_POLICY
    )
    passed(verify_deterministic(DraftRationale(QUOTE_A, "x" * 240), context()))
    passed(verify_deterministic(DraftRationale(QUOTE_A, "x"), context()))
    passed(verify_deterministic(DraftRationale(QUOTE_A, " " + "x" * 240 + " "), context()))


# --- release ------------------------------------------------------------------------------


def pending_term() -> PendingClaim:
    quote = "Paying the loan early costs nothing extra."
    return passed(verify_deterministic(term(quote, quote), context()))


def pending_rationale() -> PendingClaim:
    return passed(
        verify_deterministic(DraftRationale(QUOTE_A, "Its payment suits you."), context())
    )


def test_a_supported_term_is_released_with_its_evidence() -> None:
    pending = pending_term()
    released = release_term(pending, "supported")
    assert isinstance(released, VerifiedClaim)
    assert released.kind == "term"
    assert released.quote_id == QUOTE_A
    assert released.text == pending.text
    assert released.chunk_id == CHUNK_A
    assert (released.evidence_start, released.evidence_end) == (
        pending.evidence_start,
        pending.evidence_end,
    )
    assert released.field_ref is None


def test_release_may_use_a_given_claim_id() -> None:
    fixed = UUID(int=77)
    assert release_term(pending_term(), "supported", claim_id=fixed).claim_id == fixed  # type: ignore[union-attr]
    assert release_rationale(pending_rationale(), claim_id=fixed).claim_id == fixed
    assert release_rationale(pending_rationale()).claim_id != fixed


@pytest.mark.parametrize(
    ("verdict", "reason"),
    [
        ("unsupported", BlockReason.JUDGE_UNSUPPORTED),
        ("contradicted", BlockReason.JUDGE_CONTRADICTED),
    ],
)
def test_an_unsupported_or_contradicted_term_is_blocked(verdict: str, reason: BlockReason) -> None:
    result = blocked(release_term(pending_term(), verdict))  # type: ignore[arg-type]
    assert result == BlockedClaim(quote_id=QUOTE_A, kind="term", reason=reason)


def test_an_unknown_verdict_fails_closed() -> None:
    with pytest.raises(ValueError, match="verdict"):
        release_term(pending_term(), "maybe")  # type: ignore[arg-type]


def test_a_rationale_is_released_without_evidence() -> None:
    released = release_rationale(pending_rationale())
    assert released.kind == "rationale"
    assert released.text == "Its payment suits you."
    assert released.chunk_id is None
    assert released.evidence_start is None
    assert released.field_ref is None


def test_release_functions_refuse_the_wrong_kind() -> None:
    with pytest.raises(TypeError):
        release_term(pending_rationale(), "supported")
    with pytest.raises(TypeError):
        release_rationale(pending_term())


def test_withhold_fails_closed_for_both_kinds() -> None:
    assert withhold(pending_term()) == BlockedClaim(QUOTE_A, "term", BlockReason.JUDGE_UNAVAILABLE)
    assert withhold(pending_rationale()) == BlockedClaim(
        QUOTE_A, "rationale", BlockReason.JUDGE_UNAVAILABLE
    )


def test_blocked_claims_carry_no_text() -> None:
    fields = {field.name for field in dataclasses.fields(BlockedClaim)}
    assert fields == {"quote_id", "kind", "reason"}


def test_a_pending_claim_cannot_be_built_or_edited_by_a_caller() -> None:
    pending = pending_term()
    with pytest.raises(TypeError):
        PendingClaim(  # type: ignore[call-arg]
            quote_id=QUOTE_A,
            kind="term",
            text="Anything.",
            chunk_id=None,
            evidence_start=None,
            evidence_end=None,
        )
    with pytest.raises(TypeError):
        PendingClaim(
            _token=object(),
            quote_id=QUOTE_A,
            kind="term",
            text="Anything.",
            chunk_id=None,
            evidence_start=None,
            evidence_end=None,
        )
    with pytest.raises(TypeError):
        dataclasses.replace(pending, text="Edited after checking.")
    with pytest.raises(dataclasses.FrozenInstanceError):
        pending.text = "Edited after checking."  # type: ignore[misc]
