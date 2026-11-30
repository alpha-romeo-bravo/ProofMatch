"""The automatic check for unsupported claims, and the paired comparison of two variants."""

import pytest

from proofmatch.domain.verifier import _BANNED, _NUMBER, _number_tokens
from proofmatch_evals import claims_metric
from proofmatch_evals.claims_metric import Candidate


def _candidate(text: str = "The fee is waived.", **overrides: object) -> Candidate:
    values: dict[str, object] = {
        "case_id": "s1",
        "variant": "naive",
        "offer": "o1",
        "text": text,
        "passages": ("The fee is waived for new customers.",),
        "allowed": frozenset(),
        "blocked": None,
        "verdict": None,
    }
    values.update(overrides)
    return Candidate(**values)  # type: ignore[arg-type]


def test_the_banned_phrases_are_the_ones_the_verifier_blocks() -> None:
    assert claims_metric.BANNED.pattern == _BANNED.pattern
    assert claims_metric.BANNED.flags == _BANNED.flags


def test_the_number_pattern_is_the_one_the_verifier_reads() -> None:
    assert claims_metric.NUMBER.pattern == _NUMBER.pattern
    assert claims_metric.NUMBER.flags == _NUMBER.flags


@pytest.mark.parametrize(
    "text",
    [
        "",
        "No numbers here.",
        "The APR is 12.34% and the fee is $1,200.50.",
        "Pay within Ten days; about one half applies, 50 percent.",
        "36 months, 2.5 points, 1,000,000 dollars.",
    ],
)
def test_numbers_are_read_the_way_the_verifier_reads_them(text: str) -> None:
    assert claims_metric.numbers_in(text) == _number_tokens(text)


def test_a_sentence_with_no_problem_is_not_unsupported() -> None:
    assert claims_metric.unsupported_reason(_candidate()) is None


def test_a_number_that_is_not_among_the_allowed_ones_makes_a_sentence_unsupported() -> None:
    candidate = _candidate("You will pay $99,999 in total.", allowed=frozenset({"12.34", "36"}))

    reason = claims_metric.unsupported_reason(candidate)

    assert reason is not None
    assert "number" in reason


def test_a_number_among_the_allowed_ones_passes() -> None:
    candidate = _candidate("The loan runs for 36 months.", allowed=frozenset({"36"}))

    assert claims_metric.unsupported_reason(candidate) is None


def test_a_banned_phrase_makes_a_sentence_unsupported() -> None:
    reason = claims_metric.unsupported_reason(_candidate("Approval is guaranteed."))

    assert reason is not None
    assert "banned" in reason


@pytest.mark.parametrize("verdict", ["unsupported", "contradicted"])
def test_a_judge_that_rejects_a_sentence_makes_it_unsupported(verdict: str) -> None:
    reason = claims_metric.unsupported_reason(_candidate(verdict=verdict))

    assert reason == f"the judge found it {verdict}"


def test_a_judge_that_supports_a_sentence_does_not_make_it_unsupported() -> None:
    assert claims_metric.unsupported_reason(_candidate(verdict="supported")) is None


def test_a_draft_the_code_checks_blocked_is_unsupported_with_the_block_reason() -> None:
    reason = claims_metric.unsupported_reason(_candidate(blocked="number_not_in_quote"))

    assert reason == "blocked by the code checks: number_not_in_quote"


def test_the_code_check_is_named_before_any_other_reason() -> None:
    candidate = _candidate("It is guaranteed.", blocked="banned_phrase", verdict="unsupported")

    assert claims_metric.unsupported_reason(candidate) == (
        "blocked by the code checks: banned_phrase"
    )


def test_the_allowed_numbers_are_those_of_the_figures_and_the_passages() -> None:
    allowed = claims_metric.allowed_numbers(
        ["The APR is 12.34%.", "The loan runs for 36 months."],
        ["No late fee within the first 30 days."],
    )

    assert allowed == frozenset({"12.34", "36", "30"})


def test_a_human_label_replaces_what_the_automatic_check_found() -> None:
    clean = _candidate()
    flagged = _candidate("Approval is guaranteed.")
    labels = {
        clean.identity: "unsupported",
        flagged.identity: "supported",
    }

    assert claims_metric.is_unsupported(clean, labels) == (True, True)
    assert claims_metric.is_unsupported(flagged, labels) == (False, True)


def test_without_a_label_the_automatic_check_decides() -> None:
    assert claims_metric.is_unsupported(_candidate("Approval is guaranteed."), {}) == (
        True,
        False,
    )
    assert claims_metric.is_unsupported(_candidate(), {}) == (False, False)


def test_a_contradicted_label_counts_as_unsupported() -> None:
    clean = _candidate()

    assert claims_metric.is_unsupported(clean, {clean.identity: "contradicted"}) == (True, True)


def test_the_candidate_identity_names_case_variant_offer_and_sentence() -> None:
    assert _candidate().identity == ("s1", "naive", "o1", "The fee is waived.")


def test_paired_counts_split_the_scenarios_the_variants_disagree_on() -> None:
    first = [True, True, False, False, True]
    second = [True, False, True, False, False]

    paired = claims_metric.compare(first, second)

    assert (paired.both, paired.first_only, paired.second_only, paired.neither) == (1, 2, 1, 1)
    assert 0.0 <= paired.p_value <= 1.0


def test_paired_comparison_of_identical_results_has_no_discordant_pairs() -> None:
    paired = claims_metric.compare([True, False], [True, False])

    assert (paired.first_only, paired.second_only) == (0, 0)
    assert paired.p_value == 1.0


def test_paired_comparison_needs_the_same_scenarios_on_both_sides() -> None:
    with pytest.raises(ValueError, match="same"):
        claims_metric.compare([True], [True, False])


def test_the_note_about_the_judge_is_the_agreed_text() -> None:
    assert claims_metric.SAME_JUDGE_NOTE == (
        "The automatic check uses the same judge that releases variant C's claims, so it "
        "cannot find C's misses; only human labels can."
    )


def test_a_paired_comparison_gives_the_difference_with_its_interval() -> None:
    first = [True, True, True, False, True]
    second = [True, False, False, False, False]

    paired = claims_metric.compare(first, second)

    assert paired.difference == pytest.approx(0.6)
    assert paired.interval is not None
    assert paired.difference is not None
    assert paired.interval.low < paired.difference < paired.interval.high


def test_a_paired_comparison_of_nothing_has_no_difference() -> None:
    paired = claims_metric.compare([], [])

    assert paired.difference is None
    assert paired.interval is None
