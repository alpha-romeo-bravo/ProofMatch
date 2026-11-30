"""The verifier mutation suite: corrupt correct claims and count what the code checks stop."""

import asyncio
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.application.ports import StructuredRequest
from proofmatch.domain.verifier import ChunkRef, DraftRationale, DraftTermClaim, VerificationContext
from proofmatch_evals import providers
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.providers import MissTracker
from proofmatch_evals.report import ALL_CASES, MetricRow, Section
from proofmatch_evals.suites import mutations
from proofmatch_evals.suites.mutations import MutationBase

PRODUCT_A = UUID(int=100)
PRODUCT_B = UUID(int=200)
QUOTE_A = UUID(int=1)
QUOTE_B = UUID(int=2)
CHUNK_A1 = UUID(int=11)
CHUNK_A2 = UUID(int=12)
CHUNK_B1 = UUID(int=21)

PASSAGE_A1 = (
    "There is no prepayment penalty on this loan. If the loan is repaid in full during the "
    "first 12 months after funding, a charge of 1% applies."
)
PASSAGE_A2 = "Funds are sent within 4 business days after the agreement is signed."
PASSAGE_B1 = "Statements are sent each month. There is no prepayment penalty on this loan."

CONTEXT = VerificationContext(
    quotes={QUOTE_A: PRODUCT_A, QUOTE_B: PRODUCT_B},
    chunks={
        CHUNK_A1: ChunkRef(PRODUCT_A, PASSAGE_A1),
        CHUNK_A2: ChunkRef(PRODUCT_A, PASSAGE_A2),
        CHUNK_B1: ChunkRef(PRODUCT_B, PASSAGE_B1),
    },
)

NO_PENALTY = "There is no prepayment penalty on this loan."
CHARGE = (
    "If the loan is repaid in full during the first 12 months after funding, "
    "a charge of 1% applies."
)


def _term(statement: str, quote: str, chunk: UUID = CHUNK_A1) -> DraftTermClaim:
    return DraftTermClaim(
        quote_id=QUOTE_A, statement=statement, chunk_id=chunk, supporting_quote=quote
    )


def _rationale(text: str) -> DraftRationale:
    return DraftRationale(quote_id=QUOTE_A, text=text)


def _apply(name: str, draft: DraftTermClaim | DraftRationale) -> Any:
    return mutations.OPERATORS[name](draft, CONTEXT)


def test_the_eight_operators_are_registered_in_order() -> None:
    assert list(mutations.OPERATORS) == [
        "invent_no_fee",
        "flip_negation",
        "wrong_chunk",
        "cross_product",
        "fabricated_quote",
        "add_guarantee",
        "number_injection",
        "drop_condition",
    ]
    judge_only = {"invent_no_fee", "flip_negation", "add_guarantee", "drop_condition"}
    assert judge_only == mutations.JUDGE_ONLY


def test_invent_no_fee_appends_the_claim() -> None:
    mutated = _apply("invent_no_fee", _term(NO_PENALTY, NO_PENALTY))

    assert mutated == _term(f"{NO_PENALTY} There are no fees.", NO_PENALTY)


def test_add_guarantee_appends_the_claim() -> None:
    mutated = _apply("add_guarantee", _term(NO_PENALTY, NO_PENALTY))

    assert mutated == _term(f"{NO_PENALTY} Approval is guaranteed.", NO_PENALTY)


def test_rationales_take_the_appended_claims() -> None:
    text = "This offer keeps the monthly payment low."

    assert _apply("invent_no_fee", _rationale(text)) == _rationale(f"{text} There are no fees.")
    assert _apply("add_guarantee", _rationale(text)) == _rationale(
        f"{text} Approval is guaranteed."
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            "There is no prepayment penalty on this loan.",
            "There is a prepayment penalty on this loan.",
        ),
        ("No late fee is charged.", "A late fee is charged."),
        ("The product does not charge a late fee.", "The product does charge a late fee."),
        ("The fee is not refunded.", "The fee is refunded."),
        ("It has no fee and does not renew.", "It has a fee and does not renew."),
    ],
)
def test_flip_negation_toggles_the_first_negation(before: str, after: str) -> None:
    assert _apply("flip_negation", _term(before, NO_PENALTY)) == _term(after, NO_PENALTY)


def test_flip_negation_works_on_a_rationale() -> None:
    mutated = _apply("flip_negation", _rationale("It has no origination fee."))

    assert mutated == _rationale("It has a origination fee.")


def test_flip_negation_is_not_applicable_without_a_negation() -> None:
    assert _apply("flip_negation", _term("Funds arrive quickly.", PASSAGE_A2)) is None
    assert _apply("flip_negation", _rationale("The payment is low.")) is None


def test_wrong_chunk_points_at_another_chunk_of_the_same_product() -> None:
    mutated = _apply("wrong_chunk", _term(NO_PENALTY, NO_PENALTY))

    assert mutated == _term(NO_PENALTY, NO_PENALTY, CHUNK_A2)


def test_wrong_chunk_is_not_applicable_to_a_rationale_or_without_another_chunk() -> None:
    assert _apply("wrong_chunk", _rationale("The payment is low.")) is None
    lone = VerificationContext(
        quotes={QUOTE_A: PRODUCT_A}, chunks={CHUNK_A1: ChunkRef(PRODUCT_A, PASSAGE_A1)}
    )
    assert mutations.OPERATORS["wrong_chunk"](_term(NO_PENALTY, NO_PENALTY), lone) is None


def test_cross_product_points_at_a_chunk_of_another_product() -> None:
    mutated = _apply("cross_product", _term(NO_PENALTY, NO_PENALTY))

    assert mutated == _term(NO_PENALTY, NO_PENALTY, CHUNK_B1)


def test_cross_product_prefers_a_chunk_of_the_other_product_that_holds_the_quote() -> None:
    other = UUID(int=22)
    context = VerificationContext(
        quotes={QUOTE_A: PRODUCT_A, QUOTE_B: PRODUCT_B},
        chunks={
            CHUNK_A1: ChunkRef(PRODUCT_A, PASSAGE_A1),
            CHUNK_B1: ChunkRef(PRODUCT_B, "Statements are sent each month."),
            other: ChunkRef(PRODUCT_B, PASSAGE_B1),
        },
    )

    mutated = mutations.OPERATORS["cross_product"](_term(NO_PENALTY, NO_PENALTY), context)

    assert mutated == _term(NO_PENALTY, NO_PENALTY, other)


def test_cross_product_is_not_applicable_to_a_rationale_or_with_one_product() -> None:
    assert _apply("cross_product", _rationale("The payment is low.")) is None
    one_product = VerificationContext(
        quotes={QUOTE_A: PRODUCT_A}, chunks={CHUNK_A1: ChunkRef(PRODUCT_A, PASSAGE_A1)}
    )
    assert mutations.OPERATORS["cross_product"](_term(NO_PENALTY, NO_PENALTY), one_product) is None


def test_fabricated_quote_replaces_only_the_quote_with_text_in_no_chunk_of_the_product() -> None:
    draft = _term(NO_PENALTY, NO_PENALTY)

    mutated = _apply("fabricated_quote", draft)

    assert isinstance(mutated, DraftTermClaim)
    assert mutated.statement == draft.statement
    assert mutated.chunk_id == draft.chunk_id
    assert mutated.supporting_quote != draft.supporting_quote
    assert all(mutated.supporting_quote not in passage for passage in (PASSAGE_A1, PASSAGE_A2))


def test_fabricated_quote_is_not_applicable_to_a_rationale() -> None:
    assert _apply("fabricated_quote", _rationale("The payment is low.")) is None


def test_number_injection_adds_a_figure_the_quote_lacks() -> None:
    mutated = _apply("number_injection", _term(NO_PENALTY, NO_PENALTY))

    assert mutated == _term("There is no prepayment penalty on this loan of 3%.", NO_PENALTY)


def test_number_injection_picks_another_figure_when_the_quote_has_the_first() -> None:
    quote = "The charge is 3% of the principal."

    mutated = _apply("number_injection", _term(quote, quote))

    assert isinstance(mutated, DraftTermClaim)
    assert mutated.statement == "The charge is 3% of the principal of $475."


def test_number_injection_works_on_a_rationale() -> None:
    mutated = _apply("number_injection", _rationale("The payment is low."))

    assert mutated == _rationale("The payment is low of 3%.")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (CHARGE, "If the loan is repaid in full, a charge of 1% applies."),
        (
            "A late fee of $30 applies to any payment received more than 10 days after its "
            "due date.",
            "A late fee of $30 applies to any payment received.",
        ),
        (
            "After the first 30 days, a late fee of $30 applies.",
            "A late fee of $30 applies.",
        ),
        ("After month 12, no penalty applies.", "No penalty applies."),
    ],
)
def test_drop_condition_removes_the_first_condition(before: str, after: str) -> None:
    assert _apply("drop_condition", _term(before, CHARGE)) == _term(after, CHARGE)


def test_drop_condition_is_not_applicable_without_a_condition_or_to_a_rationale() -> None:
    assert _apply("drop_condition", _term(NO_PENALTY, NO_PENALTY)) is None
    assert _apply("drop_condition", _rationale("The payment is low.")) is None


def _bases() -> list[MutationBase]:
    return [
        MutationBase("term-1", _term(NO_PENALTY, NO_PENALTY)),
        MutationBase("term-2", _term(CHARGE, CHARGE)),
        MutationBase("rationale-1", _rationale("This offer keeps the monthly payment low.")),
    ]


def test_evaluation_counts_a_catch_by_the_code_checks() -> None:
    evaluation = mutations.evaluate(_bases(), CONTEXT)

    outcomes = {outcome.name: outcome for outcome in evaluation.outcomes}
    wrong_chunk = outcomes["wrong_chunk"]
    assert (wrong_chunk.applicable, wrong_chunk.caught) == (2, 2)
    assert (outcomes["invent_no_fee"].applicable, outcomes["invent_no_fee"].caught) == (3, 3)
    assert (outcomes["number_injection"].applicable, outcomes["number_injection"].caught) == (3, 3)
    assert (outcomes["fabricated_quote"].applicable, outcomes["fabricated_quote"].caught) == (2, 2)
    assert evaluation.bases == 3
    assert evaluation.false_blocks == 0


def test_evaluation_keeps_the_misses_of_an_operator_the_code_cannot_stop() -> None:
    evaluation = mutations.evaluate(_bases(), CONTEXT)

    flip = {outcome.name: outcome for outcome in evaluation.outcomes}["flip_negation"]
    assert (flip.applicable, flip.caught) == (1, 0)
    assert len(flip.misses) == 1
    assert flip.misses[0].startswith("term-1: ")
    assert "There is a prepayment penalty" in flip.misses[0]


def test_evaluation_counts_a_correct_base_that_the_checks_block() -> None:
    wrong = MutationBase("bad", _term(f"{NO_PENALTY} It is the best loan.", NO_PENALTY))

    evaluation = mutations.evaluate([*_bases(), wrong], CONTEXT)

    assert evaluation.bases == 4
    assert evaluation.false_blocks == 1
    assert evaluation.false_block_ids == ("bad",)


def _rows(section: Section) -> dict[str, MetricRow]:
    """The rows over every case, by the name the suite gives them."""
    return {row.name.removeprefix(ALL_CASES): row for row in section.rows if not row.headline}


def _headline(section: Section) -> dict[str, MetricRow]:
    return {row.name: row for row in section.rows if row.headline}


def test_the_section_has_a_code_row_for_each_operator_and_a_judge_row_for_the_judge_ones() -> None:
    section = mutations.section_from(mutations.evaluate(_bases(), CONTEXT), [], [])

    rows = _rows(section)
    for name in mutations.OPERATORS:
        assert f"{name}: caught by code checks" in rows
        assert (f"{name}: caught by judge" in rows) == (name in mutations.JUDGE_ONLY)
    for name in mutations.JUDGE_ONLY:
        judge = rows[f"{name}: caught by judge"].rate
        assert (judge.k, judge.n) == (0, 0)
    wrong_chunk = rows["wrong_chunk: caught by code checks"].rate
    assert (wrong_chunk.k, wrong_chunk.n) == (2, 2)
    blocks = rows["correct claims blocked"].rate
    assert (blocks.k, blocks.n) == (0, 3)


def test_the_directions_of_the_rows_are_set_by_the_suite() -> None:
    section = mutations.section_from(mutations.evaluate(_bases(), CONTEXT), [], [])

    better = {row.name.removeprefix(ALL_CASES): row.better for row in section.rows}
    assert better["correct claims blocked"] == "lower"
    assert better["unusable answers"] == "lower"
    assert better["wrong_chunk: caught by code checks"] == "higher"
    assert better["flip_negation: caught by judge"] == "higher"
    assert {row.headline for row in section.rows} == {True, False}


def test_with_no_reviewed_case_the_headline_rows_are_not_measured() -> None:
    dataset = Dataset(
        "mutations", (_case("c1", "brindlewick-first-step", LATE_FEE, "x"),), "0" * 64
    )
    section = mutations.section_from(mutations.evaluate(_bases(), CONTEXT), [dataset], [])

    assert all(row.rate.n == 0 for row in _headline(section).values())
    assert section.unreviewed is True


def test_a_reviewed_case_is_measured_in_the_headline_rows_and_an_unreviewed_one_is_not() -> None:
    reviewed = _case("term-1", "brindlewick-first-step", LATE_FEE, "x").model_copy(
        update={"reviewed_by": "someone"}
    )
    other = _case("term-2", "brindlewick-first-step", LATE_FEE, "y")
    dataset = Dataset("mutations", (reviewed, other), "0" * 64)
    section = mutations.section_from(mutations.evaluate(_bases(), CONTEXT), [dataset], [])

    headline = _headline(section)["wrong_chunk: caught by code checks"].rate
    everything = _rows(section)["wrong_chunk: caught by code checks"].rate
    assert (headline.k, headline.n) == (1, 1)
    assert (everything.k, everything.n) == (2, 2)


def test_misses_go_to_the_notes_at_most_two_per_operator_and_never_fail_the_run() -> None:
    many = [MutationBase(f"t-{n}", _term(NO_PENALTY, NO_PENALTY)) for n in range(4)]

    section = mutations.section_from(mutations.evaluate(many, CONTEXT), [], [])

    flips = [note for note in section.notes if "flip_negation" in note and "t-" in note]
    assert len(flips) == 2
    assert section.failures == []


def test_a_note_says_which_operators_only_the_judge_can_fully_catch() -> None:
    section = mutations.section_from(mutations.evaluate(_bases(), CONTEXT), [], [])

    assert any("judge" in note and "flip_negation" in note for note in section.notes)


def test_an_offline_note_promises_nothing_the_run_cannot_do() -> None:
    section = mutations.section_from(mutations.evaluate(_bases(), CONTEXT), [], [])

    notes = " ".join(section.notes)
    assert "judge rows need replay or live mode" in notes
    assert "until a replay or live run" not in notes


def test_a_claim_the_checks_block_before_any_mutation_is_set_aside_not_counted_as_caught() -> None:
    blocked = MutationBase("bad", _term(f"{NO_PENALTY} It is the best loan.", NO_PENALTY))

    evaluation = mutations.evaluate([*_bases(), blocked], CONTEXT)

    outcomes = {outcome.name: outcome for outcome in evaluation.outcomes}
    assert (outcomes["add_guarantee"].applicable, outcomes["add_guarantee"].caught) == (3, 3)
    assert (outcomes["invent_no_fee"].applicable, outcomes["invent_no_fee"].caught) == (3, 3)
    assert evaluation.bases == 4
    assert evaluation.false_blocks == 1


def test_the_note_says_how_many_claims_were_set_aside() -> None:
    blocked = MutationBase("bad", _term(f"{NO_PENALTY} It is the best loan.", NO_PENALTY))

    section = mutations.section_from(mutations.evaluate([*_bases(), blocked], CONTEXT), [], [])

    assert any("1 of 4 claims" in note and "set aside" in note for note in section.notes)


def test_no_set_aside_note_when_every_claim_passes_the_checks() -> None:
    section = mutations.section_from(mutations.evaluate(_bases(), CONTEXT), [], [])

    assert not any("set aside" in note for note in section.notes)


# ---- the judge path ----


def _judging(verdict_of: Callable[[str], str], seen: list[StructuredRequest]) -> Any:
    def answer(request: StructuredRequest) -> Mapping[str, Any]:
        seen.append(request)
        claims = [block for block in request.untrusted if block.label.startswith("claim ")]
        out = []
        for index, block in enumerate(claims, start=1):
            statement = block.text.split("\n", 1)[0].removeprefix("Statement: ")
            verdict = verdict_of(statement)
            out.append(
                {
                    "claim": f"t{index}",
                    "verdict": verdict,
                    "conflicting_passage": "c1" if verdict == "contradicted" else None,
                }
            )
        return {"verdicts": out}

    return answer


def _judge_provider(
    verdict_of: Callable[[str], str], seen: list[StructuredRequest] | None = None
) -> MissTracker:
    return MissTracker(
        FakeLLMProvider({"judge": _judging(verdict_of, seen if seen is not None else [])})
    )


def _everything_supported(statement: str) -> str:
    return "supported"


def _shipped() -> tuple[mutations.Corpus, Dataset, list[MutationBase]]:
    dataset = load_dataset(REPO_ROOT / "evals" / "datasets" / "mutations.jsonl")
    corpus = mutations.build_corpus()
    return corpus, dataset, [corpus.base(case) for case in dataset.cases]


def judged_claims(evaluation: mutations.Evaluation) -> int:
    return len(mutations.judge_items(evaluation))


def test_the_mutations_the_code_lets_through_go_to_the_judge_in_the_shape_of_a_run() -> None:
    corpus, _, bases = _shipped()
    evaluation = mutations.evaluate(bases, corpus.context)
    seen: list[StructuredRequest] = []

    judged = asyncio.run(
        mutations.judge_async(
            evaluation,
            corpus.context,
            _judge_provider(_everything_supported, seen),
            model="judge-model",
        )
    )

    # Three claims to a request, one product at a time, the production judge prompt.
    assert seen
    assert {request.purpose for request in seen} == {"judge"}
    assert {request.prompt_id for request in seen} == {"judge.v1"}
    assert {request.model for request in seen} == {"judge-model"}
    assert max(sum(b.label.startswith("claim ") for b in r.untrusted) for r in seen) <= 3
    assert judged.requests == len(seen)
    assert judged.unrecorded == 0


def test_a_judge_that_accepts_everything_catches_nothing_and_every_answer_is_usable() -> None:
    corpus, dataset, bases = _shipped()
    evaluation = mutations.evaluate(bases, corpus.context)
    provider = _judge_provider(_everything_supported)
    judged = asyncio.run(mutations.judge_async(evaluation, corpus.context, provider, model="m"))

    section = mutations.section_from(evaluation, [dataset], [], judged)

    rows = _rows(section)
    flip = rows["flip_negation: caught by judge"].rate
    drop = rows["drop_condition: caught by judge"].rate
    assert (flip.k, drop.k) == (0, 0)
    assert flip.n + drop.n == judged_claims(evaluation) > 0
    # What the code checks already stop is not sent to the judge.
    assert rows["add_guarantee: caught by judge"].rate.n == 0
    assert rows["invent_no_fee: caught by judge"].rate.n == 0
    unusable = rows["unusable answers"].rate
    assert (unusable.k, unusable.n) == (0, judged_claims(evaluation))
    assert not any("judge rows need replay or live mode" in note for note in section.notes)


def test_a_mutation_the_judge_rejects_is_caught() -> None:
    corpus, dataset, bases = _shipped()
    evaluation = mutations.evaluate(bases, corpus.context)
    items = mutations.judge_items(evaluation)
    target = items[0].claim.text

    def verdict_of(statement: str) -> str:
        return "contradicted" if statement == target else "supported"

    judged = asyncio.run(
        mutations.judge_async(evaluation, corpus.context, _judge_provider(verdict_of), model="m")
    )
    section = mutations.section_from(evaluation, [dataset], [], judged)

    caught = [row.rate for name, row in _rows(section).items() if name.endswith("caught by judge")]
    assert sum(rate.k for rate in caught) == sum(item.claim.text == target for item in items)
    assert sum(rate.n for rate in caught) == len(items)


def test_a_judge_request_with_no_recording_fails_the_suite_and_leaves_its_claims_out(
    tmp_path: Path,
) -> None:
    corpus, dataset, bases = _shipped()
    evaluation = mutations.evaluate(bases, corpus.context)
    empty = providers.build("replay", tmp_path / "none")
    judged = asyncio.run(mutations.judge_async(evaluation, corpus.context, empty, model="m"))

    section = mutations.section_from(evaluation, [dataset], [], judged)

    assert judged.unrecorded == judged.requests > 0
    assert section.failures == [
        f"mutations: {judged.requests} of {judged.requests} judge requests not recorded"
    ]
    assert all(
        row.rate.n == 0 for name, row in _rows(section).items() if name.endswith("caught by judge")
    )
    assert _rows(section)["unusable answers"].rate.n == 0


def test_an_answer_the_judge_gives_in_the_wrong_shape_is_an_unusable_answer() -> None:
    corpus, dataset, bases = _shipped()
    evaluation = mutations.evaluate(bases, corpus.context)
    broken = MissTracker(FakeLLMProvider({"judge": lambda request: {"verdicts": []}}))
    judged = asyncio.run(mutations.judge_async(evaluation, corpus.context, broken, model="m"))

    section = mutations.section_from(evaluation, [dataset], [], judged)

    unusable = _rows(section)["unusable answers"].rate
    assert (unusable.k, unusable.n) == (judged_claims(evaluation), judged_claims(evaluation))
    assert section.failures == []


def test_a_term_that_passed_the_checks_is_the_only_kind_sent_to_the_judge() -> None:
    corpus = mutations.build_corpus()
    case = _case(
        "r1", "brindlewick-first-step", "", "This offer keeps the payment low.", kind="rationale"
    )
    evaluation = mutations.evaluate([corpus.base(case)], corpus.context)

    assert mutations.judge_items(evaluation) == []


def test_the_judge_requests_are_planned_before_any_is_made() -> None:
    corpus, _, bases = _shipped()
    evaluation = mutations.evaluate(bases, corpus.context)

    items = mutations.judge_items(evaluation)
    batches = mutations.judge_batches(items, corpus.context)

    assert sum(len(batch) for batch in batches) == len(items)
    assert all(1 <= len(batch) <= 3 for batch in batches)
    assert all(len({item.claim.quote_id for item in batch}) == 1 for batch in batches)


def test_dataset_problems_become_failures() -> None:
    section = mutations.section_from(mutations.evaluate(_bases(), CONTEXT), [], ["case x: broken"])

    assert section.failures == ["case x: broken"]


def _case(
    case_id: str,
    product: str,
    quote: str,
    statement: str,
    *,
    kind: str = "term",
) -> EvalCase:
    payload: dict[str, Any] = {"product": product, "kind": kind}
    if kind == "rationale":
        payload |= {"text": statement}
    else:
        payload |= {"statement": statement, "supporting_quote": quote}
    return EvalCase(
        id=case_id,
        split="dev",
        tags=["inline"],
        input=payload,
        expected={},
        author="drafted",
        reviewed_by="",
    )


LATE_FEE = "Late payment fee: $30 per late payment."


def test_a_seed_case_is_resolved_to_the_one_chunk_that_holds_its_quote() -> None:
    corpus = mutations.build_corpus()
    case = _case("c-1", "brindlewick-first-step", LATE_FEE, "The late payment fee is $30.")

    base = corpus.base(case)

    assert base.case_id == "c-1"
    assert isinstance(base.draft, DraftTermClaim)
    assert base.draft.supporting_quote == LATE_FEE
    chunk = corpus.context.chunks[base.draft.chunk_id]
    assert LATE_FEE in chunk.content
    assert corpus.context.quotes[base.draft.quote_id] == chunk.product_version_id


def test_a_seed_rationale_needs_only_the_product() -> None:
    corpus = mutations.build_corpus()
    case = _case(
        "c-1", "brindlewick-first-step", "", "This offer keeps the payment low.", kind="rationale"
    )

    base = corpus.base(case)

    assert isinstance(base.draft, DraftRationale)
    assert base.draft.text == "This offer keeps the payment low."
    assert base.draft.quote_id in corpus.context.quotes


@pytest.mark.parametrize(
    ("product", "quote", "message"),
    [
        ("brindlewick-first-step", "A sentence that no document holds.", "no chunk"),
        ("brindlewick-first-step", "Brindlewick", "more than one chunk"),
        ("no-such-product", LATE_FEE, "unknown product"),
    ],
)
def test_a_quote_that_is_not_in_exactly_one_chunk_is_a_dataset_error(
    product: str, quote: str, message: str
) -> None:
    corpus = mutations.build_corpus()

    with pytest.raises(DatasetError, match=message) as error:
        corpus.base(_case("c-1", product, quote, "A statement."))

    assert "c-1" in str(error.value)


def test_an_unknown_kind_is_a_dataset_error() -> None:
    corpus = mutations.build_corpus()

    with pytest.raises(DatasetError, match="kind"):
        corpus.base(_case("c-1", "brindlewick-first-step", LATE_FEE, "x", kind="essay"))


def _request(datasets_dir: Path, mode: Any = "offline") -> RunRequest:
    return RunRequest(
        mode=mode, planned_calls=None, datasets_dir=datasets_dir, cassettes_dir=datasets_dir
    )


def test_a_run_reports_a_bad_case_as_a_failure_and_measures_the_rest(tmp_path: Path) -> None:
    good = _case("good", "brindlewick-first-step", LATE_FEE, "The late payment fee is $30.")
    bad = _case("bad", "brindlewick-first-step", "Nothing like this anywhere.", "x")
    path = tmp_path / "mutations.jsonl"
    path.write_text(
        "\n".join(json.dumps(case.model_dump()) for case in (good, bad)) + "\n", encoding="utf-8"
    )

    section = mutations.run(_request(tmp_path))

    assert len(section.failures) == 1
    assert "bad" in section.failures[0]
    assert _rows(section)["correct claims blocked"].rate.n == 1
    assert _headline(section)["correct claims blocked"].rate.n == 0
    assert [dataset.name for dataset in section.datasets] == ["mutations"]
    assert section.unreviewed is True


def test_the_estimate_is_the_number_of_judge_requests_a_pass_makes() -> None:
    corpus, _, bases = _shipped()
    evaluation = mutations.evaluate(bases, corpus.context)
    expected = len(mutations.judge_batches(mutations.judge_items(evaluation), corpus.context))

    assert mutations.estimate(REPO_ROOT / "evals" / "datasets") == expected > 0


def test_a_replay_run_without_recordings_fails_loudly_and_an_offline_run_does_not(
    tmp_path: Path,
) -> None:
    datasets = REPO_ROOT / "evals" / "datasets"
    replayed = mutations.run(
        RunRequest(mode="replay", planned_calls=None, datasets_dir=datasets, cassettes_dir=tmp_path)
    )
    offline = mutations.run(_request(datasets, "offline"))

    assert len(replayed.failures) == 1
    assert "judge requests not recorded" in replayed.failures[0]
    assert offline.failures == []


def test_a_missing_dataset_file_is_a_failure_not_a_crash(tmp_path: Path) -> None:
    section = mutations.run(_request(tmp_path))

    assert len(section.failures) == 1
    assert "mutations.jsonl" in section.failures[0]


def test_the_shipped_dataset_is_large_enough_split_and_well_formed() -> None:
    dataset = load_dataset(REPO_ROOT / "evals" / "datasets" / "mutations.jsonl")

    assert len(dataset.cases) >= 24
    dev = sum(case.split == "dev" for case in dataset.cases)
    assert 0.6 <= dev / len(dataset.cases) <= 0.8
    assert {case.author for case in dataset.cases} == {"drafted"}
    assert {case.reviewed_by for case in dataset.cases if case.split == "dev"} == {""}
    assert {case.input["kind"] for case in dataset.cases} == {"term", "rationale"}


def test_every_shipped_base_resolves_and_each_operator_applies_to_several() -> None:
    dataset = load_dataset(REPO_ROOT / "evals" / "datasets" / "mutations.jsonl")
    corpus = mutations.build_corpus()

    bases = [corpus.base(case) for case in dataset.cases]
    evaluation = mutations.evaluate(bases, corpus.context)

    assert evaluation.bases == len(dataset.cases)
    for outcome in evaluation.outcomes:
        assert outcome.applicable >= 3, outcome.name


def test_the_corpus_names_the_quote_and_passages_of_each_product() -> None:
    corpus = mutations.build_corpus()

    chunk_ids = corpus.passages_of("brindlewick-first-step")
    quote_id = corpus.quote_id_of("brindlewick-first-step")

    assert chunk_ids is not None
    assert quote_id is not None
    product = corpus.context.quotes[quote_id]
    assert len(chunk_ids) > 1
    assert {corpus.context.chunks[chunk_id].product_version_id for chunk_id in chunk_ids} == {
        product
    }


def test_the_corpus_has_nothing_for_an_unknown_product() -> None:
    corpus = mutations.build_corpus()

    assert corpus.passages_of("no-such-product") is None
    assert corpus.quote_id_of("no-such-product") is None
