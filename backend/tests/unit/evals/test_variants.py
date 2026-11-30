"""The three variants: what each one shows for the same offers, and the paired comparison."""

import csv
import dataclasses
import io
import json
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.adapters.llm.fake_explain import explain_responder, judge_responder
from proofmatch.application.explaining import Explainer, ExplainOffer
from proofmatch.application.ports import (
    ChunkHit,
    LLMProvider,
    LLMPurpose,
    StructuredRequest,
)
from proofmatch.application.retrieval import RetrievalResult
from proofmatch.domain.claims import OfferFacts
from proofmatch.domain.loan_math import price_loan
from proofmatch.seed.generator import generate_catalog
from proofmatch_evals import claims_metric, providers, stack
from proofmatch_evals import labels as labels_module
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase
from proofmatch_evals.labels import Label
from proofmatch_evals.meta import collect_meta
from proofmatch_evals.providers import MissTracker, ModeNotSupported
from proofmatch_evals.report import ALL_CASES, Report, Section, render_json
from proofmatch_evals.stack import Exchange, RankedOffer, RunOutcome
from proofmatch_evals.suites import scenarios, variants
from proofmatch_evals.variants import grounded, naive, verified
from proofmatch_evals.variants.capture import Capture, CaptureLog, CapturingExplainer
from tests.unit.evals import directions

pytestmark = pytest.mark.anyio

D = Decimal
MESSAGE = "I need $8,000 for a car. I make $4,000 a month, I am employed, my credit is fair, Texas."
RUN_ID = uuid.UUID(int=7)
INVENTED = "The loan will cost you $99,999 in interest."
MODELS = {"llm": "model-a", "judge": "model-b"}


def quote_id(n: int) -> uuid.UUID:
    return uuid.UUID(int=n)


def version_id(n: int) -> uuid.UUID:
    return uuid.UUID(int=100 + n)


def chunk_id(n: int, i: int) -> uuid.UUID:
    return uuid.UUID(int=1000 * n + i)


def passage_text(n: int, i: int) -> str:
    return {
        1: (
            f"Late payment fee for product {n}: a fee of twenty dollars applies after ten days. "
            "Fees are listed in the fees document."
        ),
        2: f"Early repayment of product {n} is allowed at any time. There is no penalty.",
        3: f"Funding for product {n} takes two business days.",
    }[i]


def first_sentence(n: int, i: int) -> str:
    return passage_text(n, i).split(". ")[0].rstrip(".") + "."


def hit(n: int, i: int) -> ChunkHit:
    return ChunkHit(
        chunk_id=chunk_id(n, i),
        product_version_id=version_id(n),
        document_title=f"Product {n}",
        heading="",
        content=passage_text(n, i),
        score=D(0),
    )


def offer(n: int) -> ExplainOffer:
    return ExplainOffer(
        quote_id=quote_id(n),
        product_version_id=version_id(n),
        facts=OfferFacts(
            quote_id=quote_id(n),
            figures=price_loan(800_000, D("12"), D("3"), 36),
            prepayment_penalty=False,
            late_fee_cents=2500,
        ),
        components={"cost": D("0.9"), "certainty": D("1")},
    )


OFFERS = [offer(1), offer(2), offer(3)]


class Passages:
    def __init__(self, *, empty: bool = False) -> None:
        self._empty = empty

    async def for_offer(self, product_version_id: uuid.UUID) -> RetrievalResult:
        n = product_version_id.int - 100
        hits = [] if self._empty else [hit(n, 1), hit(n, 2), hit(n, 3)]
        return RetrievalResult(hits=hits, degraded=None)


def naive_answer(sentences: Mapping[str, list[str]]) -> Callable[[StructuredRequest], Any]:
    def answer(request: StructuredRequest) -> Any:
        return {"offers": [{"ref": ref, "sentences": lines} for ref, lines in sentences.items()]}

    return answer


PLAIN_NAIVE = {
    "o1": ["It keeps the monthly payment low."],
    "o2": ["It lets you repay early."],
    "o3": ["It pays out quickly."],
}


def supported_judge(request: StructuredRequest) -> Any:
    """A judge that finds every statement supported."""
    return {
        "verdicts": [
            {"claim": block.label.split()[1], "verdict": "supported", "conflicting_passage": None}
            for block in request.untrusted
            if block.label.startswith("claim ")
        ]
    }


def llm(
    *,
    naive_sentences: Mapping[str, list[str]] | None = None,
    edit_draft: Callable[[dict[str, Any]], None] | None = None,
    judge: Callable[[StructuredRequest], Any] = judge_responder,
) -> FakeLLMProvider:
    """A fake model: production answers for drafting and judging, a chosen one for naive."""
    sentences = naive_sentences if naive_sentences is not None else PLAIN_NAIVE

    def explain(request: StructuredRequest) -> Any:
        if request.prompt_id == naive.PROMPT_ID:
            return naive_answer(sentences)(request)
        answer = dict(explain_responder(request))
        if edit_draft is not None:
            edit_draft(answer)
        return answer

    def judge_both(request: StructuredRequest) -> Any:
        if request.prompt_id != "judge.v1":
            raise AssertionError(request.prompt_id)
        return judge(request)

    responders: dict[LLMPurpose, Callable[[StructuredRequest], Any]] = {
        "explain": explain,
        "judge": judge_both,
    }
    return FakeLLMProvider(responders)


class Harness:
    """Runs the production explainer over three fixed offers, as a stack would for a message."""

    def __init__(
        self,
        model: LLMProvider | MissTracker,
        *,
        passages: Passages | None = None,
        offers: Sequence[ExplainOffer] | None = None,
    ) -> None:
        self.log = CaptureLog()
        self.catalog = generate_catalog()
        self.provider = model if isinstance(model, MissTracker) else MissTracker(model)
        self.llm = self.provider
        self._offers = list(OFFERS if offers is None else offers)
        self._explainer = CapturingExplainer(
            self.provider,
            passages or Passages(),
            model="model-a",
            judge_model="model-b",
            log=self.log,
        )
        self.asked: list[str] = []

    async def exchange(self, message: str, answers: Mapping[str, Any] | None = None) -> Exchange:
        self.asked.append(message)
        outcome = RunOutcome(
            "COMPLETED", (), len(self._offers), not self._offers, 0, {}, False, 5, 3, 10, 5
        )
        if not self._offers:
            return Exchange(outcome, (), (), (), None, None)
        drafted = await self._explainer.draft(RUN_ID, self._offers)
        await self._explainer.verify(RUN_ID, drafted)
        products = self.catalog.products[: len(self._offers)]
        ranking = tuple(
            RankedOffer(str(o.quote_id), p.rules.partner_key, "12.34", 36, 26_000)
            for o, p in zip(self._offers, products, strict=True)
        )
        return Exchange(
            outcome, ranking, tuple(p.rules.product_key for p in products), (), None, None
        )


def _case(case_id: str = "s1", message: str = MESSAGE, **overrides: Any) -> EvalCase:
    base: dict[str, Any] = {
        "id": case_id,
        "split": "dev",
        "tags": ["test"],
        "input": {"message": message},
        "expected": {
            "status": "COMPLETED",
            "no_match": False,
            "min_offers": 1,
            "conditional_fee": False,
        },
        "author": "drafted",
        "reviewed_by": "",
    }
    base.update(overrides)
    return EvalCase(**base)


def _dataset(*cases: EvalCase) -> Dataset:
    return Dataset(name="scenarios", cases=tuple(cases), sha256="0" * 64)


async def _capture(model: LLMProvider, *, passages: Passages | None = None) -> Capture:
    harness = Harness(model, passages=passages)
    await harness.exchange(MESSAGE)
    capture = harness.log.last
    assert capture is not None
    return capture


def _statement_edit(text: str) -> Callable[[dict[str, Any]], None]:
    """Changes the statement of the first offer's first term claim, leaving its quote."""

    def edit(answer: dict[str, Any]) -> None:
        offers = [dict(item) for item in answer["offers"]]
        claims = [dict(claim) for claim in offers[0]["term_claims"]]
        claims[0]["statement"] = text
        offers[0]["term_claims"] = claims
        answer["offers"] = offers

    return edit


def _rationale_edit(text: str) -> Callable[[dict[str, Any]], None]:
    def edit(answer: dict[str, Any]) -> None:
        offers = [dict(item) for item in answer["offers"]]
        offers[0]["rationale"] = text
        answer["offers"] = offers

    return edit


# -- capturing ---------------------------------------------------------------------------------


async def test_the_capturing_explainer_makes_the_same_requests_and_gives_the_same_answers() -> None:
    seen_plain: list[StructuredRequest] = []
    seen_capturing: list[StructuredRequest] = []

    def recording(
        seen: list[StructuredRequest],
    ) -> FakeLLMProvider:
        def explain(request: StructuredRequest) -> Any:
            seen.append(request)
            return explain_responder(request)

        def judge(request: StructuredRequest) -> Any:
            seen.append(request)
            return judge_responder(request)

        return FakeLLMProvider({"explain": explain, "judge": judge})

    plain = Explainer(recording(seen_plain), Passages(), model="model-a", judge_model="model-b")
    drafted = await plain.draft(RUN_ID, OFFERS)
    expected = await plain.verify(RUN_ID, drafted)
    log = CaptureLog()
    watched = CapturingExplainer(
        recording(seen_capturing), Passages(), model="model-a", judge_model="model-b", log=log
    )

    drafted_too = await watched.draft(RUN_ID, OFFERS)
    outcome = await watched.verify(RUN_ID, drafted_too)

    assert sorted(request.prompt_id for request in seen_capturing) == sorted(
        request.prompt_id for request in seen_plain
    )
    assert [r.untrusted for r in seen_capturing if r.purpose == "explain"] == [
        r.untrusted for r in seen_plain if r.purpose == "explain"
    ]
    assert {k: [c.text for c in v] for k, v in outcome.claims.items()} == {
        k: [c.text for c in v] for k, v in expected.claims.items()
    }
    assert [b.reason for b in outcome.blocked] == [b.reason for b in expected.blocked]


async def test_each_run_is_noted_with_its_offers_its_draft_and_its_outcome() -> None:
    harness = Harness(llm())

    await harness.exchange(MESSAGE)
    capture = harness.log.last

    assert capture is not None
    assert capture.run_id == RUN_ID
    assert [item.quote_id for item in capture.offers] == [o.quote_id for o in OFFERS]
    assert capture.drafted.output is not None
    assert capture.outcome is not None
    assert set(capture.outcome.claims) == {o.quote_id for o in OFFERS}


async def test_a_cleared_log_holds_nothing() -> None:
    harness = Harness(llm())
    await harness.exchange(MESSAGE)

    harness.log.clear()

    assert harness.log.last is None


# -- verified (C) ------------------------------------------------------------------------------


async def test_the_verified_variant_shows_the_model_written_claims_that_were_released() -> None:
    capture = await _capture(llm())

    sentences = verified.sentences(capture)

    assert sentences
    terms = [item for item in sentences if item.kind == "term"]
    assert [item.text for item in terms if item.offer == "o1"] == [
        first_sentence(1, 1),
        first_sentence(1, 2),
    ]
    assert all(item.blocked is None for item in sentences)
    assert all(item.verdict == "supported" for item in terms)
    assert {item.offer for item in sentences} == {"o1", "o2", "o3"}


async def test_the_verified_variant_leaves_out_the_server_facts_and_the_template_rationale() -> (
    None
):
    capture = await _capture(llm(edit_draft=_rationale_edit("It is the best loan.")))

    sentences = verified.sentences(capture)

    assert not [item for item in sentences if item.offer == "o1" and item.kind == "rationale"]
    assert [item.offer for item in sentences if item.kind == "rationale"] == ["o2", "o3"]
    assert not any(item.text.startswith(("The APR", "Ranked here")) for item in sentences)


async def test_a_claim_the_verifier_blocked_is_not_among_the_verified_sentences() -> None:
    capture = await _capture(llm(edit_draft=_statement_edit(INVENTED)))

    texts = [item.text for item in verified.sentences(capture)]

    assert INVENTED not in texts


# -- grounded (B) ------------------------------------------------------------------------------


async def test_the_grounded_variant_shows_every_drafted_statement_and_rationale() -> None:
    capture = await _capture(llm())

    sentences = grounded.sentences(capture)

    assert [item.text for item in sentences if item.offer == "o1" and item.kind == "term"] == [
        first_sentence(1, 1),
        first_sentence(1, 2),
    ]
    rationales = [item for item in sentences if item.kind == "rationale"]
    assert [item.offer for item in rationales] == ["o1", "o2", "o3"]
    assert all(item.blocked is None and item.verdict is None for item in rationales)
    assert all(item.verdict == "supported" for item in sentences if item.kind == "term")


async def test_a_draft_the_code_checks_blocked_is_shown_with_its_block_reason() -> None:
    capture = await _capture(llm(edit_draft=_statement_edit(INVENTED)))

    sentences = grounded.sentences(capture)

    invented = [item for item in sentences if item.text == INVENTED]
    assert len(invented) == 1
    assert (invented[0].offer, invented[0].blocked) == ("o1", "number_not_in_quote")
    following = [item for item in sentences if item.offer == "o1" and item.kind == "term"]
    assert [item.blocked for item in following] == ["number_not_in_quote", None]
    assert following[1].text == first_sentence(1, 2)
    assert following[1].verdict == "supported"


async def test_a_draft_the_judge_rejected_carries_the_judges_verdict() -> None:
    capture = await _capture(llm(edit_draft=_statement_edit("It never charges any fee.")))

    sentence = next(item for item in grounded.sentences(capture) if item.offer == "o1")

    assert sentence.text == "It never charges any fee."
    assert (sentence.blocked, sentence.verdict) == (None, "unsupported")


async def test_a_rationale_the_code_checks_blocked_is_shown_with_its_block_reason() -> None:
    capture = await _capture(llm(edit_draft=_rationale_edit("It is the best loan.")))

    rationale = next(
        item
        for item in grounded.sentences(capture)
        if item.kind == "rationale" and item.offer == "o1"
    )

    assert rationale.text == "It is the best loan."
    assert rationale.blocked == "banned_phrase"


async def test_a_draft_the_judge_could_not_look_at_has_no_verdict() -> None:
    def broken(request: StructuredRequest) -> Any:
        return {"verdicts": []}

    capture = await _capture(llm(judge=broken))

    sentences = grounded.sentences(capture)

    assert sentences
    assert all(item.blocked is None and item.verdict is None for item in sentences)


async def test_a_failed_draft_leaves_the_grounded_variant_with_nothing_to_show() -> None:
    def refuse(request: StructuredRequest) -> Any:
        return {"offers": "no"}

    capture = await _capture(FakeLLMProvider({"explain": refuse, "judge": judge_responder}))

    assert grounded.sentences(capture) == []
    assert verified.sentences(capture) == []


# -- naive (A) ---------------------------------------------------------------------------------


def _views(capture: Capture) -> list[naive.OfferView]:
    catalog = generate_catalog()
    products = catalog.products[:3]
    return naive.offer_views(
        capture,
        partners=[catalog_partner(catalog, p.rules.partner_key) for p in products],
        products=[p.rules.name for p in products],
    )


def catalog_partner(catalog: Any, partner_key: str) -> str:
    return str(next(partner.name for partner in catalog.partners if partner.key == partner_key))


def test_the_naive_prompt_has_a_system_text_and_instructions() -> None:
    system, instructions = naive.prompt()

    assert system
    assert "o1" in instructions


async def test_the_naive_request_is_one_explain_call_with_its_own_prompt() -> None:
    capture = await _capture(llm())

    request = naive.request(RUN_ID, _views(capture), model="model-a", timeout_s=9.0)

    assert (request.purpose, request.prompt_id) == ("explain", "naive.v1")
    assert request.model == "model-a"
    assert request.run_id == RUN_ID
    assert request.schema == naive.NAIVE_SCHEMA


async def test_the_naive_request_shows_the_names_the_figures_and_the_passages_of_each_offer() -> (
    None
):
    capture = await _capture(llm())
    views = _views(capture)

    request = naive.request(RUN_ID, views, model="model-a", timeout_s=9.0)

    labels = [block.label for block in request.untrusted]
    assert labels[0] == "offer o1"
    assert "offer o1 passage c1" in labels
    assert "offer o2 passage c4" in labels
    header = request.untrusted[0].text
    assert views[0].partner in header
    assert views[0].product in header
    assert "$8,000.00" in header
    assert "36 months" in header
    passage_texts = {block.text for block in request.untrusted if "passage" in block.label}
    assert passage_texts == {p.content for found in capture.drafted.passages for p in found}


async def test_the_naive_request_carries_no_instruction_text_in_its_data_blocks() -> None:
    capture = await _capture(llm())
    system, instructions = naive.prompt()

    request = naive.request(RUN_ID, _views(capture), model="model-a", timeout_s=9.0)

    assert (request.system, request.instructions) == (system, instructions)
    assert instructions not in "".join(block.text for block in request.untrusted)


def test_the_naive_answer_is_read_by_offer() -> None:
    answer = {
        "offers": [
            {"ref": "o1", "sentences": ["One."]},
            {"ref": "Offer o2", "sentences": ["A.", "B."]},
        ]
    }

    assert naive.parse(answer, 3) == {"o1": ["One."], "o2": ["A.", "B."]}


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"offers": "x"},
        {"offers": [{"ref": "o1", "sentences": []}]},
        {"offers": [{"ref": "o1", "sentences": ["a", "b", "c", "d", "e"]}]},
        {"offers": [{"ref": "o1", "sentences": [""]}]},
        {"offers": [{"ref": "o9", "sentences": ["a"]}]},
        {"offers": [{"ref": "o1", "sentences": ["a"]}, {"ref": "o1", "sentences": ["b"]}]},
        {"offers": [{"ref": "o1", "sentences": ["a"], "extra": 1}]},
        {"offers": [{"ref": "o1", "sentences": [3]}]},
    ],
)
def test_a_naive_answer_that_breaks_its_shape_is_not_used(answer: dict[str, Any]) -> None:
    assert naive.parse(answer, 3) is None


async def test_the_judge_is_asked_about_naive_sentences_in_the_production_shape() -> None:
    capture = await _capture(llm())
    passages = [p.content for p in capture.drafted.passages[0]]

    request = naive.judge_request(
        RUN_ID, ["First.", "Second."], passages, model="model-b", timeout_s=9.0
    )

    assert (request.purpose, request.prompt_id) == ("judge", "judge.v1")
    labels = [block.label for block in request.untrusted]
    assert labels == [
        "claim t1 cites c1",
        "claim t2 cites c1",
        "passage c1",
        "passage c2",
        "passage c3",
    ]
    assert request.untrusted[0].text.startswith("Statement: First.\nQuote: ")
    assert request.untrusted[2].text == passages[0]
    assert request.run_id == RUN_ID


def test_the_figures_of_an_offer_are_the_server_figures_as_text() -> None:
    lines = naive.figure_lines(offer(1).facts)

    assert lines[0] == "The loan amount is $8,000.00."
    assert any(line.startswith("The APR is") for line in lines)
    assert any(line.startswith("The monthly payment is") for line in lines)
    assert any("36 months" in line for line in lines)


# -- the suite ---------------------------------------------------------------------------------


def _rows(section: Section) -> dict[str, tuple[int, int]]:
    """The rows over every case, by the name the suite gives them."""
    return {
        row.name.removeprefix(ALL_CASES): (row.rate.k, row.rate.n)
        for row in section.rows
        if not row.headline
    }


def _headline(section: Section) -> dict[str, tuple[int, int]]:
    return {row.name: (row.rate.k, row.rate.n) for row in section.rows if row.headline}


def _row(section: Section, start: str) -> tuple[int, int]:
    found = [counts for name, counts in _rows(section).items() if name.startswith(start)]
    assert len(found) == 1, (start, list(_rows(section)))
    return found[0]


async def _measure(harness: Harness, *cases: EvalCase, labels: Sequence[Label] = ()) -> Section:
    return await variants.measure(
        _dataset(*(cases or (_case(),))), harness, harness.log, models=MODELS, labels=labels
    )


async def test_an_invented_number_is_unsupported_when_naive_and_blocked_when_verified() -> None:
    model = llm(
        naive_sentences={**PLAIN_NAIVE, "o1": [INVENTED]},
        edit_draft=_statement_edit(INVENTED),
        judge=supported_judge,
    )
    harness = Harness(model)

    section = await _measure(harness)

    assert section.failures == []
    assert _row(section, f"{variants.SCENARIO_ROW}: naive") == (0, 1)
    assert _row(section, f"{variants.SCENARIO_ROW}: grounded") == (0, 1)
    assert _row(section, f"{variants.SCENARIO_ROW}: verified") == (1, 1)
    assert any("number" in note and "naive" in note for note in section.notes)
    assert not any("verified" in note and "holds a number" in note for note in section.notes)


async def test_clean_sentences_pass_in_every_variant() -> None:
    harness = Harness(llm(judge=supported_judge))

    section = await _measure(harness, _case("s1"), _case("s2", "Another message."))

    for variant in ("naive", "grounded", "verified"):
        assert _row(section, f"{variants.SCENARIO_ROW}: {variant}") == (2, 2)
    assert harness.asked == [MESSAGE, "Another message."]


async def test_the_rows_do_not_name_how_the_check_was_made_but_a_note_does() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    names = [row.name for row in section.rows]

    assert names
    assert not any("automatic" in name or "human labels" in name for name in names)
    assert any("checked by: automatic" in note for note in section.notes)


async def test_the_note_about_the_judge_is_in_the_section() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    assert claims_metric.SAME_JUDGE_NOTE in section.notes


async def test_the_paired_comparison_gives_the_p_value_and_the_discordant_counts() -> None:
    model = llm(naive_sentences={**PLAIN_NAIVE, "o1": [INVENTED]}, judge=supported_judge)

    section = await _measure(Harness(model), _case("s1"), _case("s2", "Another message."))

    note = next(n for n in section.notes if n.startswith("naive vs verified"))
    assert re.search(r"McNemar exact p 0\.\d{4}", note)
    assert "b = 0" in note
    assert "c = 2" in note
    assert any(n.startswith("grounded vs verified") for n in section.notes)


async def test_the_comparison_never_calls_a_difference_an_improvement() -> None:
    model = llm(naive_sentences={**PLAIN_NAIVE, "o1": [INVENTED]}, judge=supported_judge)

    section = await _measure(Harness(model))

    text = " ".join(section.notes).lower()
    assert "improv" not in text
    assert "better" not in text


async def test_the_naive_variant_is_judged_once_for_each_offer() -> None:
    harness = Harness(llm(judge=supported_judge))
    seen: list[StructuredRequest] = []
    inner = harness.provider.generate

    async def spy(request: StructuredRequest) -> Any:
        seen.append(request)
        return await inner(request)

    harness.provider.generate = spy  # type: ignore[method-assign]

    await _measure(harness)

    naive_calls = [r for r in seen if r.prompt_id == "naive.v1"]
    after = seen[seen.index(naive_calls[0]) + 1 :]
    assert len(naive_calls) == 1
    assert [r.purpose for r in after] == ["judge", "judge", "judge"]


async def test_the_sentences_of_every_variant_are_in_the_section_for_labelling() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    sentences = section.sentences

    assert {item.variant for item in sentences} == {"naive", "grounded", "verified"}
    naive_ones = [item for item in sentences if item.variant == "naive"]
    assert [item.text for item in naive_ones] == [
        "It keeps the monthly payment low.",
        "It lets you repay early.",
        "It pays out quickly.",
    ]
    assert naive_ones[0].offer == "o1"
    assert naive_ones[0].case_id == "s1"
    assert naive_ones[0].passages == (passage_text(1, 1), passage_text(1, 2), passage_text(1, 3))
    assert not any("The APR is" in item.text for item in sentences)


async def test_a_human_label_replaces_the_automatic_check_and_the_section_says_so() -> None:
    model = llm(naive_sentences={**PLAIN_NAIVE, "o1": [INVENTED]}, judge=supported_judge)
    labels = [Label("s1", "naive", "o1", INVENTED, "supported")]

    section = await _measure(Harness(model), labels=labels)

    assert _row(section, f"{variants.SCENARIO_ROW}: naive") == (1, 1)
    assert not any("human labels" in row.name for row in section.rows)
    assert any("checked by: human labels where given, else automatic" in n for n in section.notes)
    assert any(re.fullmatch(r"human labels: 1 of \d+ sentences", note) for note in section.notes)


async def test_a_human_label_can_make_a_clean_sentence_unsupported() -> None:
    labels = [Label("s1", "verified", "o1", first_sentence(1, 1), "contradicted")]

    section = await _measure(Harness(llm(judge=supported_judge)), labels=labels)

    assert _row(section, f"{variants.SCENARIO_ROW}: verified") == (0, 1)
    assert _row(section, f"{variants.SCENARIO_ROW}: grounded") == (1, 1)


async def test_without_labels_the_section_states_that_none_were_used() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    assert any(re.fullmatch(r"human labels: 0 of \d+ sentences", note) for note in section.notes)


async def test_a_label_for_a_sentence_that_is_no_longer_shown_is_reported_and_not_applied() -> None:
    labels = [Label("s1", "naive", "o1", "A sentence nobody wrote.", "unsupported")]

    section = await _measure(Harness(llm(judge=supported_judge)), labels=labels)

    assert _row(section, f"{variants.SCENARIO_ROW}: naive") == (1, 1)
    assert any("label not applied" in note and "s1" in note for note in section.notes)
    assert any(re.fullmatch(r"human labels: 0 of \d+ sentences", note) for note in section.notes)
    assert section.failures == []


async def test_a_case_with_no_recordings_is_one_not_recorded_failure(tmp_path: Path) -> None:
    harness = Harness(providers.build("replay", tmp_path))

    section = await _measure(harness, _case("s1"), _case("s2", "Another message."))

    assert section.failures == ["variants: 2 of 2 cases not recorded"]
    assert _row(section, f"{variants.SCENARIO_ROW}: naive") == (0, 0)


async def test_a_run_without_offers_is_left_out_and_named() -> None:
    harness = Harness(llm(), offers=[])

    section = await _measure(harness)

    assert section.failures == []
    assert _row(section, f"{variants.SCENARIO_ROW}: verified") == (0, 0)
    assert any("s1" in note and "no offers" in note for note in section.notes)


async def test_a_run_that_did_not_settle_is_named_as_such() -> None:
    class Slow(Harness):
        async def exchange(
            self, message: str, answers: Mapping[str, Any] | None = None
        ) -> Exchange:
            return Exchange(
                RunOutcome(stack.TIMED_OUT, (), 0, False, 0, {}, False, 5, 0, 0, 0),
                (),
                (),
                (),
                None,
                None,
            )

    section = await _measure(Slow(llm()))

    assert section.failures == []
    assert any("s1" in note and "did not settle" in note for note in section.notes)


async def test_the_same_sentence_labelled_for_two_offers_counts_once_for_each_offer() -> None:
    same = ["It is fine."]
    model = llm(naive_sentences={"o1": same, "o2": same, "o3": same}, judge=supported_judge)
    labels = [Label("s1", "naive", "o1", "It is fine.", "supported")]

    section = await _measure(Harness(model), labels=labels)

    assert any(re.fullmatch(r"human labels: 1 of \d+ sentences", note) for note in section.notes)


async def test_a_naive_answer_that_cannot_be_used_leaves_the_case_out_of_the_comparison() -> None:
    harness = Harness(llm(naive_sentences={"o9": ["x"]}, judge=supported_judge))

    section = await _measure(harness)

    assert section.failures == []
    assert _row(section, f"{variants.SCENARIO_ROW}: verified") == (0, 0)
    assert any(
        "s1" in note and "naive" in note and "no usable answer" in note for note in section.notes
    )


async def test_a_naive_sentence_with_no_passages_to_check_it_against_is_unsupported() -> None:
    harness = Harness(llm(judge=supported_judge), passages=Passages(empty=True))

    section = await _measure(harness)

    assert _row(section, f"{variants.SCENARIO_ROW}: naive") == (0, 1)
    assert _row(section, f"{variants.SCENARIO_ROW}: verified") == (1, 1)


async def test_a_sentence_the_judge_gave_no_verdict_on_is_only_checked_by_code() -> None:
    def broken(request: StructuredRequest) -> Any:
        return {"verdicts": []}

    section = await _measure(Harness(llm(judge=broken)))

    assert _row(section, f"{variants.SCENARIO_ROW}: naive") == (1, 1)
    assert any("no judge verdict" in note for note in section.notes)


async def test_the_notes_tell_how_the_variants_are_made_and_what_they_cost() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    text = "\n".join(section.notes)
    assert "naive.v1" in text
    assert "explain purpose" in text
    assert "model calls" in text


async def test_a_dataset_case_that_cannot_be_used_is_a_failure() -> None:
    bad = _case("s9", input={})

    section = await _measure(Harness(llm(judge=supported_judge)), bad, _case("s1"))

    assert len(section.failures) == 1
    assert section.failures[0].startswith("s9: ")
    assert _row(section, f"{variants.SCENARIO_ROW}: verified") == (1, 1)


async def test_the_section_names_its_dataset_and_models() -> None:
    dataset = _dataset(_case())
    harness = Harness(llm(judge=supported_judge))

    section = await variants.measure(dataset, harness, harness.log, models=MODELS)

    assert section.datasets == [dataset]
    assert section.models == MODELS
    assert section.title == variants.TITLE
    assert section.unreviewed is True


async def test_the_runs_of_a_case_are_told_which_case_they_belong_to() -> None:
    harness = Harness(llm(judge=supported_judge))
    scopes: list[str] = []
    real = harness.provider.enter

    def enter(scope: str) -> None:
        scopes.append(scope)
        real(scope)

    harness.provider.enter = enter  # type: ignore[method-assign]

    await _measure(harness, _case("s1"), _case("s2", "Another message."))

    assert scopes[0] == "s1"
    assert "s2" in scopes


def test_the_estimate_adds_the_naive_call_and_up_to_three_judge_calls_to_each_scenario(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "datasets"
    folder.mkdir()
    lines = [
        _case("s1").model_dump_json(),
        _case("s2", "Two.").model_dump_json(),
    ]
    (folder / "scenarios.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert variants.estimate(folder) == scenarios.estimate(folder) + 2 * (1 + 3)


def test_offline_the_suite_needs_a_model(tmp_path: Path) -> None:
    from proofmatch_evals.cli import RunRequest

    with pytest.raises(ModeNotSupported):
        variants.run(RunRequest("offline", None, tmp_path, tmp_path))


def test_a_dataset_that_cannot_be_read_is_a_failure_of_the_suite(tmp_path: Path) -> None:
    from proofmatch_evals.cli import RunRequest

    section = variants.run(RunRequest("replay", None, tmp_path, tmp_path))

    assert section.rows == []
    assert len(section.failures) == 1


def test_the_estimate_of_a_broken_dataset_is_a_dataset_error(tmp_path: Path) -> None:
    folder = tmp_path / "datasets"
    folder.mkdir()
    (folder / "scenarios.jsonl").write_text("not json\n", encoding="utf-8")

    with pytest.raises(DatasetError):
        variants.estimate(folder)


async def test_labels_filled_into_the_sheet_of_a_report_are_applied_by_the_next_run() -> None:
    model = llm(naive_sentences={**PLAIN_NAIVE, "o1": [INVENTED]}, judge=supported_judge)
    first = await _measure(Harness(model))
    report = Report(meta=collect_meta("replay", first.datasets, first.models), sections=[first])
    rows = list(csv.DictReader(io.StringIO(labels_module.export(json.loads(render_json(report))))))
    for row in rows:
        row["label"] = "supported" if row["sentence"] == INVENTED else ""
        row["labelled_by"] = "Dana" if row["label"] else ""
    filled = io.StringIO()
    writer = csv.DictWriter(filled, fieldnames=list(labels_module.COLUMNS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

    second = await _measure(Harness(model), labels=labels_module.import_(filled.getvalue()))

    assert _row(first, f"{variants.SCENARIO_ROW}: naive") == (0, 1)
    assert _row(second, f"{variants.SCENARIO_ROW}: naive") == (1, 1)
    assert any(re.fullmatch(r"human labels: 1 of \d+ sentences", n) for n in second.notes)


async def test_every_row_has_the_direction_the_table_gives_it() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    directions.check("variants", section)


async def test_headline_rows_are_measured_on_reviewed_scenarios_only() -> None:
    harness = Harness(llm(judge=supported_judge))
    reviewed = _case("s1").model_copy(update={"reviewed_by": "someone"})

    section = await _measure(harness, reviewed, _case("s2", "Another message."))

    assert _headline(section)[f"{variants.SCENARIO_ROW}: naive"] == (1, 1)
    assert _row(section, f"{variants.SCENARIO_ROW}: naive") == (2, 2)


async def test_with_no_reviewed_scenario_the_headline_rows_are_not_measured() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    assert all(n == 0 for _, n in _headline(section).values())


async def test_a_naive_answer_that_cannot_be_used_is_an_unusable_answer() -> None:
    def broken_naive(request: StructuredRequest) -> Any:
        if request.prompt_id == naive.PROMPT_ID:
            return {"nonsense": True}
        return explain_responder(request)

    model = FakeLLMProvider({"explain": broken_naive, "judge": supported_judge})

    section = await _measure(Harness(model))

    assert _row(section, "unusable answers") == (1, 1)
    assert any("no usable answer" in note for note in section.notes)


async def test_a_usable_naive_answer_is_not_an_unusable_answer() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    assert _row(section, "unusable answers") == (0, 1)


async def test_the_paired_comparison_gives_the_difference_with_its_interval() -> None:
    model = llm(naive_sentences={**PLAIN_NAIVE, "o1": [INVENTED]}, judge=supported_judge)

    section = await _measure(Harness(model), _case("s1"), _case("s2", "Another message."))

    note = next(n for n in section.notes if n.startswith("naive vs verified"))
    assert re.search(r"pass rate difference [-+]\d+\.\d points \(95% interval [-+]\d", note)


async def test_the_section_says_who_gave_the_human_labels_it_used() -> None:
    model = llm(naive_sentences={**PLAIN_NAIVE, "o1": [INVENTED]}, judge=supported_judge)
    labels = [
        Label("s1", "naive", "o1", INVENTED, "supported", "Dana"),
        Label("s1", "naive", "o2", "A sentence nobody wrote.", "supported", "Eli"),
    ]

    section = await _measure(Harness(model), labels=labels)

    assert "human labels given by: Dana" in section.notes


async def test_a_run_that_could_not_use_a_model_answer_is_an_unusable_answer() -> None:
    class Degraded(Harness):
        async def exchange(
            self, message: str, answers: Mapping[str, Any] | None = None
        ) -> Exchange:
            found = await super().exchange(message, answers)
            outcome = dataclasses.replace(
                found.outcome, status="COMPLETED_DEGRADED", degraded_reasons=("judge_unavailable",)
            )
            return dataclasses.replace(found, outcome=outcome)

    section = await _measure(Degraded(llm(judge=supported_judge)))

    assert _row(section, "unusable answers") == (1, 1)


async def test_a_naive_sentence_the_judge_could_not_judge_makes_its_scenario_unusable() -> None:
    def broken_judge(request: StructuredRequest) -> Any:
        return {"verdicts": []}

    section = await _measure(Harness(llm(judge=broken_judge)))

    assert _row(section, "unusable answers")[0] == 1


async def test_the_comparison_notes_are_over_reviewed_scenarios_and_over_all_of_them() -> None:
    model = llm(naive_sentences={**PLAIN_NAIVE, "o1": [INVENTED]}, judge=supported_judge)
    reviewed = _case("s1").model_copy(update={"reviewed_by": "someone"})

    section = await _measure(Harness(model), reviewed, _case("s2", "Another message."))

    both = [n for n in section.notes if "naive vs verified" in n]
    assert len(both) == 2
    on_reviewed = next(n for n in both if n.startswith("reviewed cases: "))
    on_all = next(n for n in both if n.startswith("naive vs verified"))
    assert "over 1 scenarios" in on_reviewed
    assert "over 2 scenarios (all cases, reviewed or not)" in on_all


async def test_with_no_reviewed_scenario_the_reviewed_comparison_is_not_measured() -> None:
    section = await _measure(Harness(llm(judge=supported_judge)))

    assert "reviewed cases: naive vs verified: not measured, no scenario is reviewed" in (
        section.notes
    )


def test_a_scenario_of_the_variants_can_make_its_run_the_naive_call_and_three_judge_calls() -> None:
    assert (
        variants.scope_calls(Path("unused"))("scenario-01") == scenarios.MATCHED_RUN_CALLS + 1 + 3
    )
