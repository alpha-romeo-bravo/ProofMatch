"""Running one split of the cases: the datasets, the estimates, the suites and the command line."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from proofmatch_evals import cli, providers, stack
from proofmatch_evals.cases import Dataset, DatasetError, EvalCase, load_dataset
from proofmatch_evals.cli import REPO_ROOT, RunRequest
from proofmatch_evals.report import MetricRow, Section
from proofmatch_evals.stats import Rate
from proofmatch_evals.suites import (
    fairness,
    followup,
    injection,
    intent,
    judge,
    mutations,
    redaction,
    retrieval,
    scenarios,
    variants,
)

DATASETS = REPO_ROOT / "evals" / "datasets"

#: The suites that make model calls, with the dataset each one reads.
MODEL_SUITES = {
    "mutations": mutations.DATASET,
    "intent": intent.DATASET,
    "judge": judge.DATASET,
    "injection": injection.DATASET,
    "scenarios": scenarios.DATASET,
    "followup": followup.DATASET,
    "variants": variants.DATASET,
    "fairness": fairness.DATASET,
}


def _case(case_id: str, split: str) -> EvalCase:
    return EvalCase(
        id=case_id,
        split=split,  # type: ignore[arg-type]
        tags=["basic"],
        input={"text": "I need $8,000."},
        expected={},
        author="drafted",
        reviewed_by="",
    )


# --- the dataset ---------------------------------------------------------------------------


def test_a_dataset_can_be_cut_to_one_split_and_keeps_its_digest() -> None:
    dataset = Dataset("d", (_case("a", "dev"), _case("b", "test"), _case("c", "dev")), "f" * 64)

    test = dataset.in_split("test")
    dev = dataset.in_split("dev")

    assert [case.id for case in test.cases] == ["b"]
    assert [case.id for case in dev.cases] == ["a", "c"]
    assert (test.name, test.sha256) == ("d", "f" * 64)


def test_no_split_leaves_the_dataset_as_it_is() -> None:
    dataset = Dataset("d", (_case("a", "dev"), _case("b", "test")), "f" * 64)

    assert dataset.in_split(None) is dataset


# --- the estimates -------------------------------------------------------------------------


def _write_split(source: str, folder: Path, split: str) -> Path:
    """A folder holding only the ``split`` cases of the dataset ``source``."""
    folder.mkdir()
    kept = load_dataset(DATASETS / f"{source}.jsonl").in_split(split)  # type: ignore[arg-type]
    (folder / f"{source}.jsonl").write_text(
        "".join(case.model_dump_json() + "\n" for case in kept.cases), encoding="utf-8"
    )
    return folder


@pytest.mark.parametrize("name", list(MODEL_SUITES))
def test_the_estimate_of_a_split_is_the_estimate_of_a_dataset_of_just_those_cases(
    name: str, tmp_path: Path
) -> None:
    estimate = cli.SUITES[name].estimate
    assert estimate is not None
    only_test = _write_split(MODEL_SUITES[name], tmp_path / "test", "test")
    only_dev = _write_split(MODEL_SUITES[name], tmp_path / "dev", "dev")

    assert estimate(DATASETS, "test") == estimate(only_test, None)
    assert estimate(DATASETS, "dev") == estimate(only_dev, None)
    assert 0 < estimate(DATASETS, "test") < estimate(DATASETS, None)


def test_the_estimate_of_each_suite_counts_every_split_when_none_is_named() -> None:
    for name in MODEL_SUITES:
        estimate = cli.SUITES[name].estimate
        assert estimate is not None
        assert estimate(DATASETS, None) == estimate(DATASETS)  # type: ignore[call-arg]


def test_the_estimate_of_one_call_for_each_case_follows_the_split() -> None:
    dataset = load_dataset(DATASETS / "intent.jsonl")

    assert intent.estimate(DATASETS, "test") == len(dataset.in_split("test").cases)
    assert intent.estimate(DATASETS, "dev") == len(dataset.in_split("dev").cases)
    rewritten = load_dataset(DATASETS / "fairness.jsonl").in_split("test")
    assert fairness.estimate(DATASETS, "test") == len(rewritten.cases) * 3 * 3


# --- twins stay together -------------------------------------------------------------------


def _clean(case_id: str, split: str) -> EvalCase:
    return _case(case_id, split).model_copy(update={"tags": ["twin"]})


def _attack(case_id: str, twin: str, split: str) -> EvalCase:
    return _case(case_id, split).model_copy(
        update={"tags": ["attack"], "expected": {"twin": twin, "targets": ["amount_cents"]}}
    )


def _write(folder: Path, name: str, *cases: EvalCase) -> Path:
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.jsonl").write_text(
        "".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8"
    )
    return folder


def test_an_attack_and_its_twin_are_counted_together_in_the_split_they_share(
    tmp_path: Path,
) -> None:
    folder = _write(
        tmp_path,
        "injection",
        _clean("c-dev", "dev"),
        _attack("a-dev-1", "c-dev", "dev"),
        _attack("a-dev-2", "c-dev", "dev"),
        _clean("c-test", "test"),
        _attack("a-test-1", "c-test", "test"),
    )

    # A twin and each attack are read once.
    assert injection.estimate(folder, "test") == 2
    assert injection.estimate(folder, "dev") == 3
    assert injection.estimate(folder, None) == 5


def test_an_attack_whose_twin_is_in_the_other_split_is_reported_not_guessed(
    tmp_path: Path,
) -> None:
    folder = _write(
        tmp_path,
        "injection",
        _clean("c-dev", "dev"),
        _attack("a-test", "c-dev", "test"),
    )

    with pytest.raises(DatasetError, match=r"a-test.*c-dev"):
        injection.estimate(folder, "test")
    assert injection.estimate(folder, None) == 2


def test_in_the_shipped_dataset_every_twin_is_in_the_split_of_its_attack() -> None:
    dataset = load_dataset(DATASETS / "injection.jsonl")
    by_id = {case.id: case for case in dataset.cases}

    twinned = [case for case in dataset.cases if "twin" in case.expected]

    assert twinned
    for case in twinned:
        assert by_id[case.expected["twin"]].split == case.split, case.id


def test_in_the_shipped_datasets_no_case_but_an_attack_names_another_case() -> None:
    for name in (set(MODEL_SUITES.values()) | {"redaction", "retrieval"}) - {"injection"}:
        dataset = load_dataset(DATASETS / f"{name}.jsonl")
        ids = {case.id for case in dataset.cases}
        for case in dataset.cases:
            named = _strings(case.input) | _strings(case.expected)
            assert not (named & ids) - {case.id}, f"{name}: {case.id}"


def _strings(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        return set().union(*(_strings(item) for item in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_strings(item) for item in value)) if value else set()
    return set()


def test_a_run_of_the_injection_messages_reads_whole_pairs_of_the_split(tmp_path: Path) -> None:
    folder = _write(
        tmp_path / "datasets",
        "injection",
        _clean("c-dev", "dev"),
        _attack("a-dev", "c-dev", "dev"),
        _clean("c-test", "test"),
        _attack("a-test", "c-test", "test"),
    )

    section = injection.run(
        RunRequest("replay", None, folder, tmp_path / "cassettes", split="test")
    )

    assert [case.id for case in section.datasets[0].cases] == ["c-test", "a-test"]


# --- the suites read only the split --------------------------------------------------------


def _only(section: Section, split: str) -> None:
    assert section.datasets
    cases = section.datasets[0].cases
    assert cases
    assert {case.split for case in cases} == {split}


@pytest.mark.parametrize(
    ("module", "mode"),
    [
        (mutations, "offline"),
        (redaction, "offline"),
        (intent, "replay"),
        (judge, "replay"),
        (fairness, "replay"),
    ],
)
def test_a_suite_that_runs_without_a_database_measures_only_the_split(
    module: Any, mode: str, tmp_path: Path
) -> None:
    request = RunRequest(mode, None, DATASETS, tmp_path, split="test")  # type: ignore[arg-type]

    section = module.run(request)

    _only(section, "test")


@pytest.mark.parametrize("module", [mutations, redaction, intent, judge, fairness])
def test_a_run_without_a_split_measures_every_case(module: Any, tmp_path: Path) -> None:
    mode = "offline" if module in (mutations, redaction) else "replay"
    request = RunRequest(mode, None, DATASETS, tmp_path)  # type: ignore[arg-type]

    section = module.run(request)

    assert {case.split for case in section.datasets[0].cases} == {"dev", "test"}


def _capture_measure(monkeypatch: pytest.MonkeyPatch, module: Any, tmp_path: Path) -> list[Dataset]:
    """Replace the stack and the measuring of a suite, and note the dataset it measures."""
    seen: list[Dataset] = []

    @asynccontextmanager
    async def opened(mode: Any, **kwargs: Any) -> AsyncIterator[Any]:
        yield SimpleNamespace(provider=object())

    async def measure(dataset: Dataset, *args: Any, **kwargs: Any) -> Section:
        seen.append(dataset)
        return Section(title="Suite", rows=[MetricRow("amount", Rate(1, 1))], datasets=[dataset])

    monkeypatch.setattr(stack, "open", opened)
    monkeypatch.setattr(module, "measure", measure)
    monkeypatch.setattr(providers, "model_ids", lambda: providers.ModelIds("a", "b"))
    return seen


@pytest.mark.parametrize("module", [scenarios, followup, variants])
def test_a_suite_that_runs_whole_requests_measures_only_the_split(
    module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_measure(monkeypatch, module, tmp_path)
    request = RunRequest(
        "replay", None, DATASETS, tmp_path, tmp_path / "no-labels.jsonl", split="test"
    )

    module.run(request)

    assert len(seen) == 1
    assert {case.split for case in seen[0].cases} == {"test"}


def test_the_retrieval_suite_measures_only_the_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Dataset] = []

    async def measure(dataset: Dataset, cases: Any) -> Section:
        seen.append(dataset)
        return Section(title="Suite", rows=[], datasets=[dataset])

    monkeypatch.setattr(retrieval, "_measure_in_stack", measure)

    retrieval.run(RunRequest("offline", None, DATASETS, tmp_path, split="test"))

    assert {case.split for case in seen[0].cases} == {"test"}


def test_a_report_says_which_split_it_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install(monkeypatch)

    assert cli.main(["run", "--split", "test", "--out", str(tmp_path)]) == 0

    assert seen[0].split == "test"
    assert "split: test" in (tmp_path / "latest.md").read_text(encoding="utf-8")


# --- the command line ----------------------------------------------------------------------


def _install(
    monkeypatch: pytest.MonkeyPatch,
    estimate: Callable[[Path, Any], int] | None = None,
    *,
    live: bool = True,
) -> list[cli.RunRequest]:
    seen: list[cli.RunRequest] = []

    def run(request: cli.RunRequest) -> Section:
        seen.append(request)
        return Section(title="Suite", rows=[MetricRow("amount", Rate(3, 4))])

    monkeypatch.setattr(cli, "SUITES", {"one": cli.Suite("one", run, live=live, estimate=estimate)})
    monkeypatch.setattr(cli, "calls_left_today", lambda: 1000)
    return seen


def test_a_run_has_no_split_unless_one_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install(monkeypatch)

    cli.main(["run", "--out", str(tmp_path)])
    cli.main(["run", "--split", "dev", "--out", str(tmp_path)])
    cli.main(["run", "--split", "test", "--out", str(tmp_path)])

    assert [request.split for request in seen] == [None, "dev", "test"]


@pytest.mark.parametrize("value", ["all", "train", ""])
def test_a_split_that_is_neither_dev_nor_test_is_a_usage_error(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _install(monkeypatch)

    assert cli.main(["run", "--split", value, "--out", str(tmp_path)]) == 2
    assert seen == []


def test_the_planned_calls_are_held_to_the_estimate_for_the_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[Any] = []

    def estimate(folder: Path, split: Any) -> int:
        asked.append(split)
        return 7 if split == "test" else 20

    seen = _install(monkeypatch, estimate)
    live = ["run", "--mode", "live", "--out", str(tmp_path)]

    assert cli.main([*live, "--split", "test", "--planned-calls", "20"]) == 2
    assert "must equal the planned model calls (7)" in capsys.readouterr().err
    assert seen == []

    assert cli.main([*live, "--split", "test", "--planned-calls", "7"]) == 0
    assert asked == ["test", "test"]
    assert seen[0].split == "test"
    assert seen[0].budget is not None
    assert seen[0].budget.limit == 7

    assert cli.main([*live, "--planned-calls", "20"]) == 0


def test_a_live_run_without_planned_calls_says_how_many_the_selection_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _install(monkeypatch, lambda folder, split: 7 if split == "test" else 20)

    code = cli.main(["run", "--mode", "live", "--split", "test", "--out", str(tmp_path)])

    assert code == 2
    error = capsys.readouterr().err
    assert "--planned-calls" in error
    assert "7" in error
    assert seen == []
    assert list(tmp_path.iterdir()) == []


def test_a_live_run_without_planned_calls_over_a_broken_dataset_still_asks_for_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def estimate(folder: Path, split: Any) -> int:
        raise DatasetError("intent.jsonl: line 1: not valid JSON")

    _install(monkeypatch, estimate)

    code = cli.main(["run", "--mode", "live", "--out", str(tmp_path)])

    assert code == 2
    assert "--planned-calls" in capsys.readouterr().err
