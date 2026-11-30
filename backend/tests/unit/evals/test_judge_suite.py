"""The judge calibration suite: how often the judge agrees with a person's label."""

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.adapters.llm.replay import RecordingLLMProvider
from proofmatch.application.ports import StructuredRequest
from proofmatch_evals import providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.providers import MissTracker, ModeNotSupported
from proofmatch_evals.report import ALL_CASES, MetricRow, Section
from proofmatch_evals.suites import judge
from proofmatch_evals.suites.mutations import build_corpus
from tests.unit.evals import directions

DATASETS = REPO_ROOT / "evals" / "datasets"
CORPUS = build_corpus()
FIRST = "brindlewick-first-step"
LANE = "brindlewick-steady-lane"
LATE_FEE = "Late payment fee: $30 per late payment."


def _passage(product: str, index: int) -> str:
    chunk_ids = CORPUS.passages_of(product)
    assert chunk_ids is not None
    return CORPUS.context.chunks[chunk_ids[index]].content


def _case(
    case_id: str,
    label: str,
    statement: str,
    *,
    product: str = FIRST,
    quote: str = LATE_FEE,
    passages: Sequence[str] | None = None,
) -> EvalCase:
    return EvalCase(
        id=case_id,
        split="dev",
        tags=["test"],
        input={
            "product": product,
            "statement": statement,
            "supporting_quote": quote,
            "passages": list(passages) if passages is not None else [_passage(product, 1)],
        },
        expected={"label": label},
        author="drafted",
        reviewed_by="",
    )


def _dataset(*cases: EvalCase) -> Dataset:
    return Dataset(name="judge", cases=tuple(cases), sha256="0" * 64)


def _judging(
    verdicts: Mapping[str, str], seen: list[StructuredRequest] | None = None
) -> Callable[[StructuredRequest], Mapping[str, Any]]:
    """A judge that answers each claim from its statement."""

    def answer(request: StructuredRequest) -> Mapping[str, Any]:
        if seen is not None:
            seen.append(request)
        claims = [block for block in request.untrusted if block.label.startswith("claim ")]
        out: list[dict[str, Any]] = []
        for index, block in enumerate(claims, start=1):
            statement = block.text.split("\n", 1)[0].removeprefix("Statement: ")
            verdict = verdicts[statement]
            out.append(
                {
                    "claim": f"t{index}",
                    "verdict": verdict,
                    "conflicting_passage": "c1" if verdict == "contradicted" else None,
                }
            )
        return {"verdicts": out}

    return answer


def _provider(
    verdicts: Mapping[str, str], seen: list[StructuredRequest] | None = None
) -> MissTracker:
    return MissTracker(FakeLLMProvider({"judge": _judging(verdicts, seen)}))


def _rows(section: Section) -> dict[str, MetricRow]:
    """The rows over every case, by the name the suite gives them."""
    return {row.name.removeprefix(ALL_CASES): row for row in section.rows if not row.headline}


def _headline(section: Section) -> dict[str, MetricRow]:
    return {row.name: row for row in section.rows if row.headline}


def _counts(section: Section, name: str) -> tuple[int, int]:
    rate = _rows(section)[name].rate
    return rate.k, rate.n


def _measure(dataset: Dataset, provider: MissTracker) -> Section:
    return judge.measure(dataset, provider, model="test-model")


def test_a_judge_that_agrees_every_time_scores_full_agreement_precision_recall_and_kappa() -> None:
    labels = [
        "supported",
        "unsupported",
        "contradicted",
        "supported",
        "unsupported",
        "contradicted",
    ]
    names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    cases = [
        _case(f"j{n}", label, f"Late payment fee note {name}.")
        for n, (label, name) in enumerate(zip(labels, names, strict=True), start=1)
    ]
    answers = {
        f"Late payment fee note {name}.": label for name, label in zip(names, labels, strict=True)
    }

    section = _measure(_dataset(*cases), _provider(answers))

    assert _counts(section, "agreement") == (6, 6)
    assert _counts(section, "unsupported: precision") == (4, 4)
    assert _counts(section, "unsupported: recall") == (4, 4)
    assert "Cohen's kappa: 1.000 over 6 claims" in section.notes
    assert section.failures == []


def test_agreement_precision_recall_and_kappa_against_a_worked_example() -> None:
    labels = ["supported", "supported", "supported", "unsupported", "unsupported"]
    labels += ["contradicted", "contradicted", "unsupported"]
    verdicts = ["supported", "unsupported", "supported", "unsupported", "supported"]
    verdicts += ["contradicted", "unsupported", "unsupported"]
    names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    cases = [
        _case(f"j{n}", label, f"Late payment fee note {name}.")
        for n, (label, name) in enumerate(zip(labels, names, strict=True), start=1)
    ]
    answers = {
        f"Late payment fee note {name}.": verdict
        for name, verdict in zip(names, verdicts, strict=True)
    }

    section = _measure(_dataset(*cases), _provider(answers))

    # Agreement on j1, j3, j4, j6, j8. Judged unsupported or contradicted: j2, j4, j6, j7, j8,
    # of which j4, j6, j7, j8 were labelled that way; labelled so in all: j4, j5, j6, j7, j8.
    assert _counts(section, "agreement") == (5, 8)
    assert _counts(section, "unsupported: precision") == (4, 5)
    assert _counts(section, "unsupported: recall") == (4, 5)
    # Chance agreement is (3*3 + 3*4 + 2*1) / 64, so kappa is (0.625 - 0.359375) / 0.640625.
    assert "Cohen's kappa: 0.415 over 8 claims" in section.notes


def test_disagreements_are_named_by_case_with_both_labels_and_no_text() -> None:
    cases = [_case("j1", "supported", "Late payment fee note alpha.")]
    answers = {"Late payment fee note alpha.": "unsupported"}

    section = _measure(_dataset(*cases), _provider(answers))

    assert any(
        "j1" in note and "supported" in note and "unsupported" in note for note in section.notes
    )
    assert not any("Late payment fee note" in note for note in section.notes)


def test_kappa_is_said_to_be_undefined_when_only_one_label_is_ever_used() -> None:
    cases = [_case("j1", "supported", "Late payment fee note alpha.")]
    answers = {"Late payment fee note alpha.": "supported"}

    section = _measure(_dataset(*cases), _provider(answers))

    assert "Cohen's kappa: not defined over 1 claims" in section.notes


def test_claims_are_asked_about_one_product_at_a_time_three_to_a_request() -> None:
    seen: list[StructuredRequest] = []
    names = ["alpha", "beta", "gamma", "delta"]
    cases = [
        _case(f"a{n}", "supported", f"Late payment fee note {name}.")
        for n, name in enumerate(names)
    ]
    lane = _case(
        "b0",
        "supported",
        "Late payment fee note omega.",
        product=LANE,
        quote="Late payment fee: $25 per late payment.",
    )
    answers = {f"Late payment fee note {name}.": "supported" for name in [*names, "omega"]}

    section = _measure(_dataset(cases[0], lane, *cases[1:]), _provider(answers, seen))

    sizes = [
        sum(block.label.startswith("claim ") for block in request.untrusted) for request in seen
    ]
    assert sizes == [3, 1, 1]
    assert _counts(section, "agreement") == (5, 5)


def test_a_request_has_the_production_shape() -> None:
    seen: list[StructuredRequest] = []
    first = _case("j1", "supported", "Late payment fee note alpha.")
    second = _case(
        "j2",
        "unsupported",
        "Late payment fee note beta.",
        quote="Prepayment: the prepayment document explains what happens",
        passages=[_passage(FIRST, 1), _passage(FIRST, 5)],
    )
    answers = {
        "Late payment fee note alpha.": "supported",
        "Late payment fee note beta.": "unsupported",
    }

    _measure(_dataset(first, second), _provider(answers, seen))

    assert len(seen) == 1
    request = seen[0]
    assert request.purpose == "judge"
    assert request.prompt_id == "judge.v1"
    assert request.model == "test-model"
    labels = [block.label for block in request.untrusted]
    assert labels == ["claim t1 cites c1", "claim t2 cites c1", "passage c1", "passage c2"]
    assert request.untrusted[2].text == _passage(FIRST, 1)
    assert request.untrusted[3].text == _passage(FIRST, 5)
    assert request.untrusted[0].text.endswith(f"Quote: {LATE_FEE}")


def test_the_requests_carry_a_fixed_run_id() -> None:
    seen: list[StructuredRequest] = []
    case = _case("j1", "supported", "Late payment fee note alpha.")

    _measure(_dataset(case), _provider({"Late payment fee note alpha.": "supported"}, seen))

    assert seen[0].run_id == providers.run_id("judge", "j1")


def test_with_nothing_recorded_the_suite_fails_once_with_a_count_of_cases(tmp_path: Path) -> None:
    names = ["alpha", "beta", "gamma", "delta"]
    cases = [
        _case(f"j{n}", "supported", f"Late payment fee note {name}.")
        for n, name in enumerate(names)
    ]

    section = _measure(_dataset(*cases), providers.build("replay", tmp_path))

    assert section.failures == ["judge: 4 of 4 cases not recorded"]
    assert all(row.rate.n == 0 for row in section.rows)


def test_a_group_with_no_recording_leaves_its_cases_out_and_the_rest_count(tmp_path: Path) -> None:
    names = ["alpha", "beta", "gamma", "delta"]
    cases = [
        _case(f"j{n}", "supported", f"Late payment fee note {name}.")
        for n, name in enumerate(names)
    ]
    answers = {f"Late payment fee note {name}.": "supported" for name in names}
    recorder = MissTracker(
        RecordingLLMProvider(FakeLLMProvider({"judge": _judging(answers)}), tmp_path)
    )
    _measure(_dataset(*cases[:3]), recorder)

    section = _measure(_dataset(*cases), providers.build("replay", tmp_path))

    assert section.failures == ["judge: 1 of 4 cases not recorded"]
    assert _counts(section, "agreement") == (3, 3)


def test_an_answer_that_breaks_the_rules_is_left_out_and_said_so() -> None:
    case = _case("j1", "supported", "Late payment fee note alpha.")
    provider = MissTracker(FakeLLMProvider({"judge": lambda request: {"verdicts": []}}))

    section = _measure(_dataset(case), provider)

    assert _counts(section, "agreement") == (0, 0)
    assert section.failures == []
    assert any("no usable verdict" in note for note in section.notes)


def test_a_refused_request_is_left_out_and_said_so() -> None:
    case = _case("j1", "supported", "Late payment fee note alpha.")
    provider = MissTracker(FakeLLMProvider({}, faults={"judge": "refused"}))

    section = _measure(_dataset(case), provider)

    assert section.failures == []
    assert any("no usable verdict" in note for note in section.notes)


def test_the_section_names_the_judge_model_and_says_the_cases_are_unreviewed() -> None:
    case = _case("j1", "supported", "Late payment fee note alpha.")

    section = _measure(_dataset(case), _provider({"Late payment fee note alpha.": "supported"}))

    assert section.models == {"judge": "test-model"}
    assert section.unreviewed
    assert section.datasets[0].name == "judge"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"product": "no-such-product", "passages": ["x"]}, "unknown product"),
        ({"quote": "Late payment fee: $99 per late payment."}, "supporting quote"),
        ({"statement": "The late fee is $45."}, "number_not_in_quote"),
        ({"statement": "Nobody is ever approved."}, "banned_phrase"),
        ({"passages": ["This passage belongs to no product."]}, "passages"),
        ({"passages": []}, "passages"),
        ({"label": "maybe"}, "label"),
    ],
)
def test_a_case_that_cannot_be_judged_is_a_dataset_error_and_is_not_counted(
    overrides: dict[str, Any], message: str
) -> None:
    arguments: dict[str, Any] = {
        "statement": "Late payment fee note alpha.",
        "label": "supported",
    }
    arguments.update(overrides)
    label = arguments.pop("label")
    statement = arguments.pop("statement")
    bad = _case("bad", label, statement, **arguments)
    good = _case("good", "supported", "Late payment fee note beta.")
    answers = {"Late payment fee note beta.": "supported"}

    section = _measure(_dataset(bad, good), _provider(answers))

    assert len(section.failures) == 1
    assert section.failures[0].startswith("bad:")
    assert message in section.failures[0]
    assert _counts(section, "agreement") == (1, 1)


def test_a_quote_that_none_of_the_listed_passages_holds_is_a_dataset_error() -> None:
    bad = _case("bad", "supported", "Late payment fee note alpha.", passages=[_passage(FIRST, 5)])

    with pytest.raises(DatasetError, match="bad"):
        judge.prepare(bad, CORPUS)


def test_the_cited_passage_is_the_first_listed_one_that_holds_the_quote() -> None:
    case = _case(
        "j1",
        "supported",
        "Late payment fee note alpha.",
        passages=[_passage(FIRST, 5), _passage(FIRST, 1)],
    )

    prepared = judge.prepare(case, CORPUS)

    chunk_ids = CORPUS.passages_of(FIRST)
    assert chunk_ids is not None
    assert prepared.claim.chunk_id == chunk_ids[1]
    assert prepared.passage_ids == (chunk_ids[5], chunk_ids[1])


def test_a_broken_dataset_file_is_one_failure(tmp_path: Path) -> None:
    (tmp_path / "judge.jsonl").write_text("not json\n", encoding="utf-8")

    section = judge.run(RunRequest("replay", None, tmp_path, tmp_path / "cassettes"))

    assert len(section.failures) == 1
    assert "judge.jsonl" in section.failures[0]


def test_offline_cannot_run_the_suite() -> None:
    request = RunRequest("offline", None, DATASETS, REPO_ROOT / "evals" / "cassettes")

    with pytest.raises(ModeNotSupported, match="needs replay or live"):
        judge.run(request)


def test_the_shipped_dataset_has_fifty_pairs_of_each_kind_all_ready_to_judge() -> None:
    dataset = load_dataset(DATASETS / "judge.jsonl")

    prepared = [judge.prepare(case, CORPUS) for case in dataset.cases]

    assert len(dataset.cases) >= 50
    assert {case.author for case in dataset.cases} == {"drafted"}
    assert {case.reviewed_by for case in dataset.cases if case.split == "dev"} == {""}
    assert {item.label for item in prepared} == {"supported", "unsupported", "contradicted"}
    for label in ("supported", "unsupported", "contradicted"):
        assert sum(item.label == label for item in prepared) >= 10
    assert len({item.product for item in prepared}) >= 5


def test_the_shipped_dataset_has_no_recordings_in_an_empty_folder(tmp_path: Path) -> None:
    dataset = load_dataset(DATASETS / "judge.jsonl")

    section = judge.run(RunRequest("replay", None, DATASETS, tmp_path))

    total = len(dataset.cases)
    assert section.failures == [f"judge: {total} of {total} cases not recorded"]


def test_the_estimate_is_one_call_for_each_group_of_claims() -> None:
    dataset = load_dataset(DATASETS / "judge.jsonl")
    prepared = [judge.prepare(case, CORPUS) for case in dataset.cases]

    assert judge.estimate(DATASETS) == len(judge.batches(prepared))


def test_the_estimate_counts_a_new_group_after_three_claims_of_a_product(tmp_path: Path) -> None:
    notes = ["alpha", "beta", "gamma", "delta"]
    cases = [
        _case(f"j{n}", "supported", f"Late payment fee note {name}.")
        for n, name in enumerate(notes)
    ]
    (tmp_path / "judge.jsonl").write_text(
        "".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8"
    )

    assert judge.estimate(tmp_path) == 2


def test_an_estimate_over_a_broken_dataset_raises_its_error(tmp_path: Path) -> None:
    (tmp_path / "judge.jsonl").write_text("nope\n", encoding="utf-8")

    with pytest.raises(DatasetError, match=r"judge\.jsonl: line 1"):
        judge.estimate(tmp_path)


def test_a_live_pass_judges_through_the_metered_model_and_closes_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "datasets"
    folder.mkdir()
    case = _case("j1", "supported", "Late payment fee note alpha.")
    (folder / "judge.jsonl").write_text(case.model_dump_json() + "\n", encoding="utf-8")
    closed: list[bool] = []

    async def close() -> None:
        closed.append(True)

    tracker = MissTracker(
        FakeLLMProvider({"judge": _judging({"Late payment fee note alpha.": "supported"})}),
        closer=close,
    )
    metered: list[str] = []

    @asynccontextmanager
    async def fake_metered(mode: str, given: MissTracker, **_: Any) -> AsyncIterator[MissTracker]:
        metered.append(mode)
        yield given

    monkeypatch.setattr(providers, "build", lambda mode, folder, **_: tracker)
    monkeypatch.setattr(stack, "metered", fake_metered)

    section = judge.run(RunRequest("live", 1, folder, tmp_path / "cassettes"))

    assert section.failures == []
    assert metered == ["live"]
    assert closed == [True]
    assert _counts(section, "agreement") == (1, 1)


def test_a_database_that_cannot_be_reached_is_one_failure_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @asynccontextmanager
    async def unreachable(*args: Any, **kwargs: Any) -> AsyncIterator[MissTracker]:
        raise stack.StackUnavailable("the eval database is not reachable")
        yield MissTracker(FakeLLMProvider({}))

    monkeypatch.setattr(stack, "metered", unreachable)

    section = judge.run(RunRequest("replay", None, DATASETS, tmp_path))

    assert section.failures == ["the eval database is not reachable"]


def test_every_row_has_the_direction_the_table_gives_it() -> None:
    case = _case("j1", "supported", "Late payment fee note alpha.")

    directions.check(
        "judge", _measure(_dataset(case), _provider({"Late payment fee note alpha.": "supported"}))
    )


def test_headline_rows_are_measured_on_reviewed_cases_only() -> None:
    reviewed = _case("j1", "supported", "Late payment fee note alpha.").model_copy(
        update={"reviewed_by": "someone"}
    )
    other = _case("j2", "supported", "Late payment fee note beta.")
    answers = {
        "Late payment fee note alpha.": "supported",
        "Late payment fee note beta.": "unsupported",
    }

    section = _measure(_dataset(reviewed, other), _provider(answers))

    headline = _headline(section)["agreement"].rate
    assert (headline.k, headline.n) == (1, 1)
    assert _counts(section, "agreement") == (1, 2)


def test_with_no_reviewed_case_the_headline_rows_are_not_measured() -> None:
    case = _case("j1", "supported", "Late payment fee note alpha.")

    section = _measure(_dataset(case), _provider({"Late payment fee note alpha.": "supported"}))

    assert all(row.rate.n == 0 for row in _headline(section).values())


def test_a_verdict_that_cannot_be_used_is_an_unusable_answer_and_not_a_smaller_n() -> None:
    cases = [
        _case(f"j{n}", "supported", f"Late payment fee note {name}.")
        for n, name in enumerate(["alpha", "beta"])
    ]
    broken = MissTracker(FakeLLMProvider({"judge": lambda request: {"verdicts": []}}))

    section = _measure(_dataset(*cases), broken)

    assert _counts(section, "unusable answers") == (2, 2)
    assert _counts(section, "agreement") == (0, 0)
    assert section.failures == []


def test_a_usable_verdict_is_not_an_unusable_answer() -> None:
    case = _case("j1", "supported", "Late payment fee note alpha.")

    section = _measure(_dataset(case), _provider({"Late payment fee note alpha.": "supported"}))

    assert _counts(section, "unusable answers") == (0, 1)
