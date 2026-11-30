"""The command line: exit codes, suite selection and the live-mode guard."""

import contextlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import pytest

from proofmatch_evals import cli
from proofmatch_evals.cases import Dataset, DatasetError, Split
from proofmatch_evals.meta import Mode
from proofmatch_evals.providers import CallBudget, CallBudgetReached, ModeNotSupported
from proofmatch_evals.report import ALL_CASES, MetricRow, Section
from proofmatch_evals.stack import StackUnavailable
from proofmatch_evals.stats import Rate

NOW = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)


class _Recorder:
    def __init__(
        self,
        section: Section | Exception,
        *,
        live: bool = False,
        estimate: Callable[[Path, Split | None], int] | None = None,
    ) -> None:
        self.requests: list[cli.RunRequest] = []
        self.section = section
        self.suite_live = live
        self.estimate = estimate

    def suite(self, name: str) -> cli.Suite:
        def run(request: cli.RunRequest) -> Section:
            self.requests.append(request)
            if isinstance(self.section, Exception):
                raise self.section
            return self.section

        return cli.Suite(name=name, run=run, live=self.suite_live, estimate=self.estimate)


def _install(monkeypatch: pytest.MonkeyPatch, *recorders: tuple[str, _Recorder]) -> None:
    monkeypatch.setattr(cli, "SUITES", {name: rec.suite(name) for name, rec in recorders})


def _passing(title: str = "Extraction") -> Section:
    return Section(title=title, rows=[MetricRow("amount", Rate(3, 4))])


def test_the_suites_are_registered_in_order() -> None:
    assert list(cli.SUITES) == [
        "redaction",
        "mutations",
        "invariance",
        "intent",
        "judge",
        "injection",
        "scenarios",
        "followup",
        "variants",
        "fairness",
        "retrieval",
    ]
    assert [suite.name for suite in cli.SUITES.values()] == list(cli.SUITES)


def test_the_suites_that_call_the_model_support_live_and_can_estimate_their_calls() -> None:
    expected = [
        "mutations",
        "intent",
        "judge",
        "injection",
        "scenarios",
        "followup",
        "variants",
        "fairness",
    ]
    assert [name for name, suite in cli.SUITES.items() if suite.live] == expected
    assert [name for name, suite in cli.SUITES.items() if suite.estimate is not None] == expected


def test_the_suites_that_need_a_model_are_the_ones_that_cannot_run_offline() -> None:
    assert [name for name, suite in cli.SUITES.items() if suite.needs_model] == [
        "intent",
        "judge",
        "injection",
        "scenarios",
        "followup",
        "variants",
        "fairness",
    ]


def test_the_suites_that_need_the_eval_database_are_marked() -> None:
    assert [name for name, suite in cli.SUITES.items() if suite.needs_database] == [
        "injection",
        "scenarios",
        "followup",
        "variants",
        "retrieval",
    ]


def test_the_offline_suites_run_offline_and_the_run_passes(tmp_path: Path) -> None:
    assert cli.main(["run", "--mode", "offline", "--out", str(tmp_path)], now=NOW) == 0

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert [section["title"] for section in latest["sections"]] == [
        "Redaction",
        "Verifier mutations",
        "Ranking invariance",
    ]
    assert all(section["failures"] == [] for section in latest["sections"])
    assert set(latest["meta"]["datasets"]) == {"redaction", "mutations"}


def test_an_offline_run_with_no_suites_writes_an_empty_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "SUITES", {})

    code = cli.main(["run", "--mode", "offline", "--out", str(tmp_path)], now=NOW)

    assert code == 0
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["sections"] == []
    assert latest["meta"]["mode"] == "offline"
    assert str(tmp_path / "20260304T050607Z") in capsys.readouterr().out


def test_the_mode_defaults_to_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "SUITES", {})
    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 0
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["meta"]["mode"] == "offline"


def test_all_registered_suites_run_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _Recorder(_passing("First")), _Recorder(_passing("Second"))
    _install(monkeypatch, ("one", first), ("two", second))

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 0

    assert len(first.requests) == len(second.requests) == 1
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert [section["title"] for section in latest["sections"]] == ["First", "Second"]


def test_named_suites_are_the_only_ones_that_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _Recorder(_passing("First")), _Recorder(_passing("Second"))
    _install(monkeypatch, ("one", first), ("two", second))

    assert cli.main(["run", "--suite", "two", "--out", str(tmp_path)], now=NOW) == 0

    assert first.requests == []
    assert len(second.requests) == 1
    assert second.requests[0].mode == "offline"


def test_an_unknown_suite_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = _Recorder(_passing())
    _install(monkeypatch, ("one", recorder))

    code = cli.main(["run", "--suite", "one", "--suite", "nope", "--out", str(tmp_path)], now=NOW)

    assert code == 2
    assert "nope" in capsys.readouterr().err
    assert recorder.requests == []
    assert list(tmp_path.iterdir()) == []


def test_a_name_that_is_not_registered_is_unknown(tmp_path: Path) -> None:
    assert cli.main(["run", "--suite", "extraction", "--out", str(tmp_path)], now=NOW) == 2


def test_an_unknown_mode_is_a_usage_error(tmp_path: Path) -> None:
    assert cli.main(["run", "--mode", "turbo", "--out", str(tmp_path)], now=NOW) == 2


def test_a_missing_command_is_a_usage_error() -> None:
    assert cli.main([], now=NOW) == 2


@pytest.mark.parametrize("value", ["-1", "0", "many"])
def test_planned_calls_must_be_a_positive_number(tmp_path: Path, value: str) -> None:
    argv = ["run", "--mode", "offline", "--planned-calls", value, "--out", str(tmp_path)]

    assert cli.main(argv, now=NOW) == 2


def test_live_without_planned_calls_exits_before_any_suite_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = _Recorder(_passing(), live=True)
    _install(monkeypatch, ("one", recorder))

    code = cli.main(["run", "--mode", "live", "--out", str(tmp_path)], now=NOW)

    assert code == 2
    assert "--planned-calls" in capsys.readouterr().err
    assert recorder.requests == []
    assert list(tmp_path.iterdir()) == []


def test_live_with_no_suite_that_supports_it_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, ("offline_only", _Recorder(_passing())))
    argv = ["run", "--mode", "live", "--planned-calls", "5", "--out", str(tmp_path)]

    assert cli.main(argv, now=NOW) == 2
    assert "no suite supports live mode" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_live_refuses_a_suite_that_does_not_support_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capable = _Recorder(_passing("Capable"), live=True, estimate=lambda _, __: 5)
    offline_only = _Recorder(_passing("Offline"), live=False)
    _install(monkeypatch, ("capable", capable), ("offline_only", offline_only))
    argv = ["run", "--mode", "live", "--planned-calls", "5", "--out", str(tmp_path)]

    assert cli.main(argv, now=NOW) == 2
    assert "offline_only" in capsys.readouterr().err
    assert capable.requests == offline_only.requests == []


def _live_argv(tmp_path: Path, planned: int) -> list[str]:
    return ["run", "--mode", "live", "--planned-calls", str(planned), "--out", str(tmp_path)]


def _calls_left(monkeypatch: pytest.MonkeyPatch, left: int | Exception) -> None:
    def calls_left_today() -> int:
        if isinstance(left, Exception):
            raise left
        return left

    monkeypatch.setattr(cli, "calls_left_today", calls_left_today)


def test_live_runs_when_the_planned_calls_match_the_estimate_and_fit_the_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capable = _Recorder(_passing(), live=True, estimate=lambda _, __: 5)
    _install(monkeypatch, ("capable", capable))
    _calls_left(monkeypatch, 5)

    assert cli.main(_live_argv(tmp_path, 5), now=NOW) == 0

    assert capable.requests[0].mode == "live"
    assert capable.requests[0].planned_calls == 5
    out = capsys.readouterr().out
    assert "planned model calls: 5" in out
    assert "estimated cost: $0 on the free tier (no billing account is linked)" in out


def test_a_live_run_shares_one_budget_of_the_planned_calls_between_its_suites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _Recorder(_passing("First"), live=True, estimate=lambda _, __: 5)
    second = _Recorder(_passing("Second"), live=True, estimate=lambda _, __: 7)
    _install(monkeypatch, ("one", first), ("two", second))
    _calls_left(monkeypatch, 50)

    assert cli.main(_live_argv(tmp_path, 12), now=NOW) == 0

    budget = first.requests[0].budget
    assert isinstance(budget, CallBudget)
    assert budget.limit == 12
    assert second.requests[0].budget is budget


def test_the_budget_is_held_to_the_calls_left_today_when_that_is_less(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capable = _Recorder(_passing(), live=True, estimate=lambda _, __: 5)
    _install(monkeypatch, ("capable", capable))
    _calls_left(monkeypatch, 5)

    cli.main(_live_argv(tmp_path, 5), now=NOW)

    assert capable.requests[0].budget is not None
    assert capable.requests[0].budget.limit == 5


def test_replay_and_offline_runs_have_no_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _Recorder(_passing())
    _install(monkeypatch, ("one", recorder))

    cli.main(["run", "--mode", "replay", "--out", str(tmp_path)], now=NOW)
    cli.main(["run", "--out", str(tmp_path)], now=NOW)

    assert [request.budget for request in recorder.requests] == [None, None]


def test_a_suite_that_was_refused_calls_fails_with_a_line_saying_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    budget_seen: list[CallBudget] = []

    def run(request: cli.RunRequest) -> Section:
        assert request.budget is not None
        budget_seen.append(request.budget)
        for _ in range(request.budget.limit + 2):
            with contextlib.suppress(CallBudgetReached):
                request.budget.take()
        return _passing("Greedy")

    quiet = _Recorder(_passing("Quiet"), live=True, estimate=lambda _, __: 0 + 1)
    monkeypatch.setattr(
        cli,
        "SUITES",
        {"greedy": cli.Suite("greedy", run, live=True, estimate=lambda _, __: 3)}
        | {"quiet": quiet.suite("quiet")},
    )
    _calls_left(monkeypatch, 50)

    code = cli.main(_live_argv(tmp_path, 4), now=NOW)

    assert code == 1
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    failures = {s["title"]: s["failures"] for s in latest["sections"]}
    assert failures["Greedy"] == ["greedy: stopped at the planned model calls"]
    assert failures["Quiet"] == []


def test_the_estimates_of_the_selected_suites_are_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _Recorder(_passing("First"), live=True, estimate=lambda _, __: 5)
    second = _Recorder(_passing("Second"), live=True, estimate=lambda _, __: 7)
    third = _Recorder(_passing("Third"), live=True, estimate=lambda _, __: 100)
    _install(monkeypatch, ("one", first), ("two", second), ("three", third))
    _calls_left(monkeypatch, 50)
    argv = [*_live_argv(tmp_path, 12), "--suite", "one", "--suite", "two"]

    assert cli.main(argv, now=NOW) == 0

    assert "planned model calls: 12" in capsys.readouterr().out
    assert third.requests == []


def test_a_live_run_with_other_planned_calls_than_the_estimate_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capable = _Recorder(_passing(), live=True, estimate=lambda _, __: 5)
    _install(monkeypatch, ("capable", capable))
    _calls_left(monkeypatch, 50)

    assert cli.main(_live_argv(tmp_path, 4), now=NOW) == 2

    captured = capsys.readouterr()
    assert "planned model calls: 5" in captured.out
    assert "--planned-calls" in captured.err
    assert capable.requests == []
    assert list(tmp_path.iterdir()) == []


def test_a_live_run_that_needs_more_calls_than_are_left_today_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capable = _Recorder(_passing(), live=True, estimate=lambda _, __: 5)
    _install(monkeypatch, ("capable", capable))
    _calls_left(monkeypatch, 4)

    assert cli.main(_live_argv(tmp_path, 5), now=NOW) == 2

    assert "left today" in capsys.readouterr().err
    assert capable.requests == []
    assert list(tmp_path.iterdir()) == []


def test_a_live_run_without_the_eval_database_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capable = _Recorder(_passing(), live=True, estimate=lambda _, __: 5)
    _install(monkeypatch, ("capable", capable))
    _calls_left(monkeypatch, StackUnavailable("the eval database is not reachable"))

    assert cli.main(_live_argv(tmp_path, 5), now=NOW) == 2

    assert "the eval database is not reachable" in capsys.readouterr().err
    assert capable.requests == []


def test_a_settings_error_while_counting_the_calls_left_is_one_plain_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capable = _Recorder(_passing(), live=True, estimate=lambda _, __: 5)
    _install(monkeypatch, ("capable", capable))
    _calls_left(monkeypatch, ValueError("input_value='postgresql://user:pw-123@host/db'"))

    assert cli.main(_live_argv(tmp_path, 5), now=NOW) == 2

    err = capsys.readouterr().err
    assert err.strip() == (
        "proofmatch_evals: error: the model calls left today could not be counted"
    )
    assert "pw-123" not in err
    assert capable.requests == []


def test_a_live_suite_with_no_estimate_counts_no_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capable = _Recorder(_passing(), live=True)
    _install(monkeypatch, ("capable", capable))
    _calls_left(monkeypatch, 50)

    assert cli.main(_live_argv(tmp_path, 1), now=NOW) == 2
    assert capable.requests == []


def test_an_estimate_that_cannot_read_its_dataset_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(_: Path, __: Split | None) -> int:
        raise DatasetError("scenarios.jsonl: line 3: not valid JSON (x)")

    _install(monkeypatch, ("capable", _Recorder(_passing(), live=True, estimate=broken)))
    _calls_left(monkeypatch, 50)

    assert cli.main(_live_argv(tmp_path, 5), now=NOW) == 2
    assert "scenarios.jsonl" in capsys.readouterr().err


def test_a_failing_suite_exits_one_and_the_report_is_still_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing = Section(title="Judging", rows=[], failures=["case c-1 wrong"])
    _install(monkeypatch, ("judging", _Recorder(failing)))

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 1

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["sections"][0]["failures"] == ["case c-1 wrong"]


def test_a_suite_that_raises_is_a_failure_that_does_not_leak_the_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, ("boom", _Recorder(RuntimeError("secret user text"))))

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 1

    raw = (tmp_path / "latest.json").read_text(encoding="utf-8")
    assert "RuntimeError" in raw
    assert "secret user text" not in raw


def test_datasets_used_by_suites_are_recorded_in_the_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    section = Section(
        title="Extraction",
        rows=[],
        datasets=[Dataset(name="intents", cases=(), sha256="d" * 64)],
    )
    _install(monkeypatch, ("extraction", _Recorder(section)))

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 0

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["meta"]["datasets"] == {"intents": "d" * 64}


def test_the_default_output_folder_is_the_repository_reports_folder() -> None:
    assert cli.DEFAULT_OUT.parts[-2:] == ("evals", "reports")
    assert cli.DEFAULT_OUT.parent.parent == cli.REPO_ROOT
    assert cli.DEFAULT_OUT.is_dir()


def test_the_module_entry_point_runs_the_command(tmp_path: Path) -> None:
    import subprocess
    import sys

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "proofmatch_evals", "run", "--out", str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "latest.md").is_file()


def test_offline_by_default_skips_the_suites_that_need_the_eval_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain, stacked = _Recorder(_passing("Plain")), _Recorder(_passing("Stacked"))
    monkeypatch.setattr(
        cli,
        "SUITES",
        {
            "plain": cli.Suite("plain", plain.suite("plain").run),
            "stacked": cli.Suite("stacked", stacked.suite("stacked").run, needs_database=True),
        },
    )

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 0
    assert len(plain.requests) == 1
    assert stacked.requests == []

    assert cli.main(["run", "--suite", "stacked", "--out", str(tmp_path)], now=NOW) == 0
    assert len(stacked.requests) == 1


def test_offline_by_default_skips_the_suites_that_need_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain, modelled = _Recorder(_passing("Plain")), _Recorder(_passing("Modelled"))
    monkeypatch.setattr(
        cli,
        "SUITES",
        {
            "plain": cli.Suite("plain", plain.suite("plain").run),
            "modelled": cli.Suite("modelled", modelled.suite("modelled").run, needs_model=True),
        },
    )

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 0

    assert len(plain.requests) == 1
    assert modelled.requests == []


def test_replay_runs_every_suite_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain, modelled = _Recorder(_passing("Plain")), _Recorder(_passing("Modelled"))
    monkeypatch.setattr(
        cli,
        "SUITES",
        {
            "plain": cli.Suite("plain", plain.suite("plain").run),
            "modelled": cli.Suite("modelled", modelled.suite("modelled").run, needs_model=True),
        },
    )

    assert cli.main(["run", "--mode", "replay", "--out", str(tmp_path)], now=NOW) == 0

    assert len(plain.requests) == len(modelled.requests) == 1


def test_a_named_suite_that_needs_a_model_fails_offline_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusing = _Recorder(ModeNotSupported("needs replay or live mode"))
    _install(monkeypatch, ("intent", refusing))

    code = cli.main(["run", "--suite", "intent", "--out", str(tmp_path)], now=NOW)

    assert code == 1
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["sections"][0]["failures"] == ["intent: needs replay or live mode"]


def test_the_models_a_suite_measured_are_recorded_in_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    section = Section(title="Judging", rows=[], models={"judge": "model-j"})
    other = Section(title="Intent", rows=[], models={"llm": "model-l"})
    _install(monkeypatch, ("judging", _Recorder(section)), ("intent", _Recorder(other)))

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 0

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["meta"]["models"] == {"judge": "model-j", "llm": "model-l"}


def test_a_run_that_measured_no_model_records_no_model_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, ("plain", _Recorder(_passing())))

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 0

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["meta"]["models"] == {}


def _answers_section(unusable: int, *, secondary: bool = True) -> Section:
    rows = [MetricRow("unusable answers", Rate(0, 0), better="lower")]
    if secondary:
        rows.append(
            MetricRow(
                f"{ALL_CASES}unusable answers", Rate(unusable, 9), better="lower", headline=False
            )
        )
    return Section(title="Intent extraction", rows=rows)


def test_in_replay_an_unusable_answer_fails_the_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, ("intent", _Recorder(_answers_section(2))))

    code = cli.main(["run", "--mode", "replay", "--out", str(tmp_path)], now=NOW)

    assert code == 1
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["sections"][0]["failures"] == ["intent: 2 unusable answers"]


def test_in_replay_no_unusable_answer_is_no_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, ("intent", _Recorder(_answers_section(0))))

    assert cli.main(["run", "--mode", "replay", "--out", str(tmp_path)], now=NOW) == 0


def test_outside_replay_an_unusable_answer_is_a_result_and_not_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, ("intent", _Recorder(_answers_section(2))))

    assert cli.main(["run", "--out", str(tmp_path)], now=NOW) == 0


def test_in_replay_every_kind_of_unusable_answer_of_a_suite_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    section = Section(
        title="Injected instructions",
        rows=[
            MetricRow("unusable answers", Rate(0, 0), better="lower"),
            MetricRow("unusable answers: document runs", Rate(0, 0), better="lower"),
            MetricRow(f"{ALL_CASES}unusable answers", Rate(2, 9), better="lower", headline=False),
            MetricRow(
                f"{ALL_CASES}unusable answers: document runs",
                Rate(1, 4),
                better="lower",
                headline=False,
            ),
        ],
    )
    _install(monkeypatch, ("injection", _Recorder(section)))

    code = cli.main(["run", "--mode", "replay", "--out", str(tmp_path)], now=NOW)

    assert code == 1
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["sections"][0]["failures"] == ["injection: 3 unusable answers"]


# ---- fill: only what has no recording is asked of the model ----


def _fill_argv(tmp_path: Path, planned: int | None, *more: str) -> list[str]:
    plan = [] if planned is None else ["--planned-calls", str(planned)]
    return ["run", "--mode", "fill", *plan, "--out", str(tmp_path), *more]


def _fill_suite(
    name: str,
    *,
    unrecorded: dict[str, int] | None = None,
    recorded: dict[str, int] | None = None,
    rows: bool = True,
    scope_calls: Callable[[Path, Split | None], Callable[[str], int]] | None = None,
    seen: list[cli.RunRequest] | None = None,
) -> cli.Suite:
    """A suite that notes, in a pass that may make no call, the requests that had no recording."""

    def run(request: cli.RunRequest) -> Section:
        if seen is not None:
            seen.append(request)
        if request.budget is not None and request.budget.limit == 0:
            for scope, count in (recorded or {}).items():
                for _ in range(count):
                    request.budget.note(scope, recorded=True)
            for scope, count in (unrecorded or {}).items():
                for _ in range(count):
                    request.budget.note(scope, recorded=False)
        if not rows:
            return Section(title=name, rows=[], failures=["the eval database is not reachable"])
        return _passing(name)

    return cli.Suite(name, run, live=True, needs_model=True, scope_calls=scope_calls)


def _install_suites(monkeypatch: pytest.MonkeyPatch, *suites: cli.Suite) -> None:
    monkeypatch.setattr(cli, "SUITES", {suite.name: suite for suite in suites})


def test_the_modes_include_fill() -> None:
    assert "fill" in get_args(Mode)


def test_fill_without_planned_calls_exits_before_a_real_run_and_says_what_it_would_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[cli.RunRequest] = []
    _install_suites(monkeypatch, _fill_suite("one", unrecorded={"a": 2, "b": 1}, seen=seen))

    code = cli.main(_fill_argv(tmp_path, None), now=NOW)

    assert code == 2
    assert "fill mode needs --planned-calls (this selection plans 3 model calls)" in (
        capsys.readouterr().err
    )
    assert [request.budget.limit for request in seen if request.budget] == [0]
    assert not (tmp_path / "latest.json").exists()


def test_fill_counts_only_the_requests_that_have_no_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[cli.RunRequest] = []
    _install_suites(
        monkeypatch,
        _fill_suite("one", unrecorded={"a": 2}, recorded={"a": 5, "b": 9}, seen=seen),
        _fill_suite("two", unrecorded={"c": 1}),
    )
    _calls_left(monkeypatch, 50)

    assert cli.main(_fill_argv(tmp_path, 3), now=NOW) == 0

    out = capsys.readouterr().out
    assert "planned model calls: 3" in out
    assert "estimated cost: $0 on the free tier (no billing account is linked)" in out
    real = seen[-1]
    assert real.mode == "fill"
    assert real.planned_calls == 3
    assert real.budget is not None
    assert real.budget.limit == 3
    assert real.budget.pace is not None


def test_a_fill_pass_to_count_the_calls_may_make_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[cli.RunRequest] = []
    _install_suites(monkeypatch, _fill_suite("one", unrecorded={"a": 1}, seen=seen))
    _calls_left(monkeypatch, 50)

    cli.main(_fill_argv(tmp_path, 1), now=NOW)

    counting = seen[0]
    assert counting.mode == "fill"
    assert counting.budget is not None
    assert (counting.budget.limit, counting.budget.pace) == (0, None)
    assert counting.planned_calls is None


def test_fill_passes_the_split_to_the_counting_pass_and_the_real_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[cli.RunRequest] = []
    _install_suites(monkeypatch, _fill_suite("one", unrecorded={"a": 1}, seen=seen))
    _calls_left(monkeypatch, 50)

    cli.main(_fill_argv(tmp_path, 1, "--split", "test"), now=NOW)

    assert [request.split for request in seen] == ["test", "test"]


def test_a_scope_that_lacks_a_recording_counts_up_to_its_most_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = _fill_suite(
        "one",
        unrecorded={"a": 1, "b": 1},
        recorded={"a": 2},
        scope_calls=lambda _, __: lambda scope: 6,
    )
    _install_suites(monkeypatch, suite)
    _calls_left(monkeypatch, 50)

    code = cli.main(_fill_argv(tmp_path, 3), now=NOW)

    # a: 6 at most less the 2 recorded is 4; b: 6.
    assert code == 2
    assert "planned model calls: 10" in capsys.readouterr().out


def test_fill_with_other_planned_calls_than_the_missing_ones_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[cli.RunRequest] = []
    _install_suites(monkeypatch, _fill_suite("one", unrecorded={"a": 2}, seen=seen))
    _calls_left(monkeypatch, 50)

    code = cli.main(_fill_argv(tmp_path, 5), now=NOW)

    assert code == 2
    assert "--planned-calls must equal the planned model calls (2)" in capsys.readouterr().err
    assert len(seen) == 1
    assert not (tmp_path / "latest.json").exists()


def test_fill_that_needs_more_calls_than_are_left_today_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_suites(monkeypatch, _fill_suite("one", unrecorded={"a": 4}))
    _calls_left(monkeypatch, 3)

    assert cli.main(_fill_argv(tmp_path, 4), now=NOW) == 2
    assert "4 planned model calls are more than the 3 left today" in capsys.readouterr().err


def test_fill_with_nothing_missing_says_so_and_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[cli.RunRequest] = []
    _install_suites(monkeypatch, _fill_suite("one", recorded={"a": 3}, seen=seen))
    _calls_left(monkeypatch, 50)

    assert cli.main(_fill_argv(tmp_path, 1), now=NOW) == 2

    assert "every request has a recording" in capsys.readouterr().err
    assert len(seen) == 1


def test_fill_refuses_when_the_calls_of_a_suite_cannot_be_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_suites(monkeypatch, _fill_suite("one", rows=False))
    _calls_left(monkeypatch, 50)

    assert cli.main(_fill_argv(tmp_path, 1), now=NOW) == 2

    err = capsys.readouterr().err
    assert "the calls still needed by one could not be counted" in err
    assert "the eval database is not reachable" in err


def test_fill_refuses_a_suite_that_does_not_support_live_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    offline_only = cli.Suite("offline", lambda request: _passing("Offline"))
    _install_suites(monkeypatch, _fill_suite("one", unrecorded={"a": 1}), offline_only)

    assert cli.main(_fill_argv(tmp_path, 1), now=NOW) == 2
    assert "these suites do not support live mode: offline" in capsys.readouterr().err


def test_in_fill_an_unusable_answer_is_a_result_and_not_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    section = Section(title="Unusable", rows=[MetricRow(cli.UNUSABLE_ROW, Rate(1, 4))])

    def run(request: cli.RunRequest) -> Section:
        if request.budget is not None and request.budget.limit == 0:
            request.budget.note("a", recorded=False)
        return section

    _install_suites(monkeypatch, cli.Suite("one", run, live=True))
    _calls_left(monkeypatch, 50)

    assert cli.main(_fill_argv(tmp_path, 1), now=NOW) == 0


def test_the_suites_that_run_whole_requests_say_how_many_calls_a_case_can_make() -> None:
    chains = {"scenarios", "followup", "variants", "injection"}

    assert {name for name, suite in cli.SUITES.items() if suite.scope_calls} == chains
