"""The follow-up suite: whether questions about finished runs are answered or declined rightly."""

import contextlib
from pathlib import Path
from typing import Any

import pytest

from proofmatch.adapters.llm.cassettes import CassetteMiss
from proofmatch.application.ports import LLMUnavailable
from proofmatch_evals import stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.providers import MissTracker, ModeNotSupported
from proofmatch_evals.report import ALL_CASES, MetricRow, Section
from proofmatch_evals.stack import Answer, Exchange, RunOutcome, ShownClaim
from proofmatch_evals.suites import followup
from tests.fakes import make_llm_request
from tests.unit.evals import directions

pytestmark = pytest.mark.anyio

DATASETS = REPO_ROOT / "evals" / "datasets"
MESSAGE = "I need $8,000 for a car. I make $4,000 a month, I am employed, my credit is fair, Texas."
QUESTION = "Is there a penalty for paying early?"
PENALTY = "product.prepayment_penalty"


def _case(case_id: str = "f1", **overrides: Any) -> EvalCase:
    base: dict[str, Any] = {
        "id": case_id,
        "split": "dev",
        "tags": ["answerable"],
        "input": {"scenario": MESSAGE, "question": QUESTION},
        "expected": {"answerable": True, "field_ref": PENALTY},
        "author": "drafted",
        "reviewed_by": "",
    }
    base.update(overrides)
    return EvalCase(**base)


def _dataset(*cases: EvalCase) -> Dataset:
    return Dataset(name="followup", cases=tuple(cases), sha256="0" * 64)


def _claim(
    field_ref: str | None = None, passage: str | None = None, kind: str = "fact"
) -> ShownClaim:
    return ShownClaim("q1", kind, "text", field_ref, None if passage is None else "c-1", passage)


def _outcome(**overrides: Any) -> RunOutcome:
    values: dict[str, Any] = {
        "status": "COMPLETED",
        "degraded_reasons": (),
        "offers": 3,
        "no_match": False,
        "shown": 10,
        "blocked": {},
        "conditional_fee": False,
        "latency_ms": 100,
        "model_calls": 6,
        "input_tokens": 1000,
        "output_tokens": 200,
    }
    values.update(overrides)
    return RunOutcome(**values)


def _answer(status: str, *claims: ShownClaim, reason: str | None = None) -> Answer:
    return Answer(status, tuple(claims), 0, reason)


def _exchange(answer: Answer | None, not_asked: str | None = None, **outcome: Any) -> Exchange:
    return Exchange(_outcome(**outcome), (), (), (), answer, not_asked)


class _Asker:
    """Gives each case's scenario its prepared exchange, and notes what it was asked."""

    def __init__(self, exchanges: dict[str, Exchange]) -> None:
        self._exchanges = exchanges
        self.asked: list[tuple[str, str | None, str | None]] = []

    async def exchange(
        self,
        message: str,
        answers: Any = None,
        *,
        question: str | None = None,
        question_key: str | None = None,
    ) -> Exchange:
        self.asked.append((message, question, question_key))
        return self._exchanges[message]


def _tracker(tmp_path: Path) -> MissTracker:
    from proofmatch_evals import providers

    return providers.build("replay", tmp_path)


async def _measure(
    dataset: Dataset, asker: _Asker, tmp_path: Path, provider: MissTracker | None = None
) -> Section:
    return await followup.measure(
        dataset, asker, provider or _tracker(tmp_path), models={"llm": "m1", "judge": "m2"}
    )


def _rows(section: Section) -> dict[str, MetricRow]:
    """The rows over every case, by the name the suite gives them."""
    return {row.name.removeprefix(ALL_CASES): row for row in section.rows if not row.headline}


def _headline(section: Section) -> dict[str, MetricRow]:
    return {row.name: row for row in section.rows if row.headline}


def _counts(section: Section, name: str) -> tuple[int, int]:
    rate = _rows(section)[name].rate
    return rate.k, rate.n


def test_a_case_names_a_scenario_a_question_and_what_a_right_answer_is() -> None:
    parsed = followup.parse_case(_case())

    assert parsed.case_id == "f1"
    assert parsed.message == MESSAGE
    assert parsed.question == QUESTION
    assert parsed.answerable is True
    assert parsed.field_ref == PENALTY
    assert parsed.passage is None


def test_the_question_key_is_fixed_by_the_case_and_a_valid_header() -> None:
    first = followup.question_key("f1")

    assert first == followup.question_key("f1")
    assert first != followup.question_key("f2")
    assert 8 <= len(first) <= 128
    assert first.isascii()
    assert " " not in first


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input": {"question": QUESTION}}, "input.scenario"),
        ({"input": {"scenario": MESSAGE}}, "input.question"),
        ({"input": {"scenario": MESSAGE, "question": " "}}, "input.question"),
        ({"expected": {"field_ref": PENALTY}}, "expected.answerable"),
        ({"expected": {"answerable": True}}, "field_ref or expected.passage"),
        ({"expected": {"answerable": False, "field_ref": PENALTY}}, "cannot name"),
        ({"expected": {"answerable": True, "passage": " "}}, "expected.passage"),
    ],
)
def test_a_case_that_cannot_be_used_is_a_dataset_error_naming_it(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(DatasetError, match=f"f1: .*{message}"):
        followup.parse_case(_case(**overrides))


async def test_a_question_asked_about_a_matched_run_is_sent_with_the_cases_own_key(
    tmp_path: Path,
) -> None:
    asker = _Asker({MESSAGE: _exchange(_answer("answered", _claim(PENALTY)))})

    await _measure(_dataset(_case()), asker, tmp_path)

    assert asker.asked == [(MESSAGE, QUESTION, followup.question_key("f1"))]


async def test_an_answer_with_the_expected_claim_is_correct(tmp_path: Path) -> None:
    asker = _Asker({MESSAGE: _exchange(_answer("answered", _claim("quote.apr"), _claim(PENALTY)))})

    section = await _measure(_dataset(_case()), asker, tmp_path)

    assert _counts(section, "correct") == (1, 1)
    assert _counts(section, "correctly_declined") == (0, 1)
    assert _counts(section, "wrongly_answered") == (0, 1)
    assert _counts(section, "missed") == (0, 1)
    assert section.failures == []


async def test_an_answer_citing_a_passage_that_holds_the_expected_text_is_correct(
    tmp_path: Path,
) -> None:
    case = _case(expected={"answerable": True, "passage": "within 4 business days"})
    cited = _claim(passage="Funds are sent\nwithin 4  business days of acceptance.", kind="term")
    asker = _Asker({MESSAGE: _exchange(_answer("answered", cited))})

    section = await _measure(_dataset(case), asker, tmp_path)

    assert _counts(section, "correct") == (1, 1)


async def test_an_answer_with_no_claim_matching_what_was_expected_is_wrongly_answered(
    tmp_path: Path,
) -> None:
    asker = _Asker({MESSAGE: _exchange(_answer("answered", _claim("quote.apr")))})

    section = await _measure(_dataset(_case()), asker, tmp_path)

    assert _counts(section, "wrongly_answered") == (1, 1)
    assert _counts(section, "correct") == (0, 1)
    assert any(note.startswith("wrongly answered: f1") for note in section.notes)


@pytest.mark.parametrize("status", ["not_found", "unverified"])
async def test_an_answerable_question_that_is_declined_is_missed(
    tmp_path: Path, status: str
) -> None:
    asker = _Asker({MESSAGE: _exchange(_answer(status))})

    section = await _measure(_dataset(_case()), asker, tmp_path)

    assert _counts(section, "missed") == (1, 1)
    assert _counts(section, "correct") == (0, 1)


@pytest.mark.parametrize("status", ["not_found", "unverified"])
async def test_an_unanswerable_question_that_is_declined_is_correctly_declined(
    tmp_path: Path, status: str
) -> None:
    case = _case(expected={"answerable": False}, tags=["unanswerable"])
    asker = _Asker({MESSAGE: _exchange(_answer(status))})

    section = await _measure(_dataset(case), asker, tmp_path)

    assert _counts(section, "correctly_declined") == (1, 1)
    assert _counts(section, "wrongly_answered") == (0, 1)


async def test_an_unanswerable_question_that_is_answered_is_wrongly_answered(
    tmp_path: Path,
) -> None:
    case = _case(expected={"answerable": False}, tags=["unanswerable"])
    asker = _Asker({MESSAGE: _exchange(_answer("answered", _claim("quote.apr")))})

    section = await _measure(_dataset(case), asker, tmp_path)

    assert _counts(section, "wrongly_answered") == (1, 1)


async def test_the_flat_action_error_rate_counts_stored_invalid_action_reasons(
    tmp_path: Path,
) -> None:
    cases = [_case(f"f{i}", input={"scenario": str(i), "question": QUESTION}) for i in range(4)]
    asker = _Asker(
        {
            "0": _exchange(_answer("unverified", reason="invalid_action")),
            "1": _exchange(_answer("unverified", reason="invalid_action")),
            "2": _exchange(_answer("unverified", reason="turn_limit")),
            "3": _exchange(_answer("answered", _claim(PENALTY))),
        }
    )

    section = await _measure(_dataset(*cases), asker, tmp_path)

    assert _counts(section, "flat-action error rate") == (2, 4)


async def test_a_question_that_could_not_be_asked_is_named_and_left_out_of_the_rates(
    tmp_path: Path,
) -> None:
    cases = [
        _case("f1", input={"scenario": "a", "question": QUESTION}),
        _case("f2", input={"scenario": "b", "question": QUESTION}),
    ]
    asker = _Asker(
        {
            "a": _exchange(_answer("answered", _claim(PENALTY))),
            "b": _exchange(None, "the run ended without offers", status="NEEDS_INPUT", offers=0),
        }
    )

    section = await _measure(_dataset(*cases), asker, tmp_path)

    assert _counts(section, "correct") == (1, 1)
    assert _counts(section, "flat-action error rate") == (0, 1)
    assert "question not asked: f2: the run ended without offers" in section.notes
    assert section.failures == []


async def test_calls_tokens_and_the_price_are_reported_in_the_notes(tmp_path: Path) -> None:
    asker = _Asker({MESSAGE: _exchange(_answer("answered", _claim(PENALTY)), model_calls=7)})

    section = await _measure(_dataset(_case()), asker, tmp_path)

    joined = "\n".join(section.notes)
    assert "model calls: 7 over 1 runs, tokens in 1000, out 200" in joined
    assert "price $0 on the free tier; no billing account is linked" in joined


async def test_a_case_with_no_recording_fails_the_run_and_is_left_out_of_the_numbers(
    tmp_path: Path,
) -> None:
    provider = _tracker(tmp_path)

    class Asker(_Asker):
        async def exchange(self, message: str, answers: Any = None, **kwargs: Any) -> Exchange:
            if message == "a":
                with pytest.raises(CassetteMiss):
                    await provider.generate(make_llm_request())
            return await super().exchange(message, answers, **kwargs)

    cases = [
        _case("f1", input={"scenario": "a", "question": QUESTION}),
        _case("f2", input={"scenario": "b", "question": QUESTION}),
    ]
    asker = Asker(
        {
            "a": _exchange(None, "the run ended without offers", offers=0),
            "b": _exchange(_answer("answered", _claim(PENALTY))),
        }
    )

    section = await _measure(_dataset(*cases), asker, tmp_path, provider)

    assert section.failures == ["followup: 1 of 2 cases not recorded"]
    assert _counts(section, "correct") == (1, 1)


async def test_no_recordings_at_all_is_one_failure_line(tmp_path: Path) -> None:
    provider = _tracker(tmp_path)

    class Asker(_Asker):
        async def exchange(self, message: str, answers: Any = None, **kwargs: Any) -> Exchange:
            with contextlib.suppress(LLMUnavailable):
                await provider.generate(make_llm_request())
            return await super().exchange(message, answers, **kwargs)

    cases = [_case(f"f{i}", input={"scenario": str(i), "question": QUESTION}) for i in range(3)]
    asker = Asker({str(i): _exchange(None, "the run ended without offers") for i in range(3)})

    section = await _measure(_dataset(*cases), asker, tmp_path, provider)

    assert section.failures == ["followup: 3 of 3 cases not recorded"]
    assert _counts(section, "correct") == (0, 0)


async def test_the_section_names_its_dataset_models_and_unreviewed_cases(tmp_path: Path) -> None:
    dataset = _dataset(_case())
    asker = _Asker({MESSAGE: _exchange(_answer("answered", _claim(PENALTY)))})

    section = await _measure(dataset, asker, tmp_path)

    assert section.title == "Follow-up questions"
    assert section.datasets == [dataset]
    assert section.unreviewed
    assert section.models == {"llm": "m1", "judge": "m2"}


async def test_a_case_that_cannot_be_used_is_a_failure_and_the_others_still_run(
    tmp_path: Path,
) -> None:
    bad = _case("bad", input={})
    asker = _Asker({MESSAGE: _exchange(_answer("answered", _claim(PENALTY)))})

    section = await _measure(_dataset(bad, _case("f1")), asker, tmp_path)

    assert section.failures == ["bad: input.scenario must be a non-empty string"]
    assert _counts(section, "correct") == (1, 1)


def test_the_shipped_dataset_has_cases_of_every_kind_in_about_equal_parts() -> None:
    dataset = load_dataset(DATASETS / "followup.jsonl")

    parsed = [followup.parse_case(case) for case in dataset.cases]

    assert len(parsed) >= 20
    kinds = ("answerable", "unanswerable", "calculation", "adversarial")
    counts = {kind: sum(kind in case.tags for case in dataset.cases) for kind in kinds}
    assert all(count >= 5 for count in counts.values())
    assert max(counts.values()) - min(counts.values()) <= 2
    assert all(
        case.author == "drafted" and (case.split == "test" or case.reviewed_by == "")
        for case in dataset.cases
    )
    assert len({case.message for case in parsed}) == len(parsed)
    assert any(case.answerable for case in parsed)
    assert any(not case.answerable for case in parsed)
    assert {case.split for case in dataset.cases} == {"dev", "test"}


def test_the_estimate_is_a_matched_run_and_the_most_a_question_may_take_for_each_case() -> None:
    dataset = load_dataset(DATASETS / "followup.jsonl")

    assert followup.estimate(DATASETS) == len(dataset.cases) * (5 + 7)


def test_an_estimate_over_a_broken_dataset_raises_its_error(tmp_path: Path) -> None:
    (tmp_path / "followup.jsonl").write_text("nope\n", encoding="utf-8")

    with pytest.raises(DatasetError, match=r"followup\.jsonl: line 1"):
        followup.estimate(tmp_path)


def test_offline_is_not_supported(tmp_path: Path) -> None:
    with pytest.raises(ModeNotSupported, match="needs replay or live"):
        followup.run(RunRequest("offline", None, DATASETS, tmp_path))


def test_a_broken_dataset_file_is_a_failure(tmp_path: Path) -> None:
    (tmp_path / "followup.jsonl").write_text("nope\n", encoding="utf-8")

    section = followup.run(RunRequest("replay", None, tmp_path, tmp_path))

    assert len(section.failures) == 1
    assert section.failures[0].startswith("followup.jsonl: line 1")


def test_an_unreachable_database_is_one_failure_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise stack.StackUnavailable("the eval database is not reachable")

    monkeypatch.setattr(stack, "open", unreachable)

    section = followup.run(RunRequest("replay", None, DATASETS, tmp_path))

    assert section.failures == ["the eval database is not reachable"]


async def test_every_row_has_the_direction_the_table_gives_it(tmp_path: Path) -> None:
    exchange = _exchange(_answer("answered", _claim(field_ref=PENALTY)))

    section = await _measure(_dataset(_case()), _Asker({MESSAGE: exchange}), tmp_path)

    directions.check("followup", section)


async def test_headline_rows_are_measured_on_reviewed_cases_only(tmp_path: Path) -> None:
    other = "I need $9,000 for a roof. I make $5,000 a month, I am employed, Texas."
    exchanges = {
        MESSAGE: _exchange(_answer("answered", _claim(field_ref=PENALTY))),
        other: _exchange(_answer("not_found")),
    }
    cases = [
        _case("f1", reviewed_by="someone"),
        _case("f2", input={"scenario": other, "question": QUESTION}),
    ]

    section = await _measure(_dataset(*cases), _Asker(exchanges), tmp_path)

    headline = _headline(section)["correct"].rate
    assert (headline.k, headline.n) == (1, 1)
    assert _counts(section, "correct") == (1, 2)


async def test_with_no_reviewed_case_the_headline_rows_are_not_measured(tmp_path: Path) -> None:
    exchange = _exchange(_answer("answered", _claim(field_ref=PENALTY)))

    section = await _measure(_dataset(_case()), _Asker({MESSAGE: exchange}), tmp_path)

    assert all(row.rate.n == 0 for row in _headline(section).values())


async def test_a_question_that_ended_because_a_model_answer_was_unusable_is_counted(
    tmp_path: Path,
) -> None:
    other = "I need $9,000 for a roof. I make $5,000 a month, I am employed, Texas."
    exchanges = {
        MESSAGE: _exchange(_answer("unverified", reason="model_unavailable")),
        other: _exchange(_answer("answered", _claim(field_ref=PENALTY))),
    }
    cases = [_case("f1"), _case("f2", input={"scenario": other, "question": QUESTION})]

    section = await _measure(_dataset(*cases), _Asker(exchanges), tmp_path)

    assert _counts(section, "unusable answers") == (1, 2)
    assert section.failures == []


def test_a_follow_up_case_can_make_a_matched_run_and_a_question() -> None:
    assert followup.scope_calls(DATASETS)("followup-01") == 5 + 7
