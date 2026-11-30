"""The gate: offline metrics against a recorded baseline."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from proofmatch_evals import cli, gate
from proofmatch_evals.report import MetricRow, Section
from proofmatch_evals.stats import Rate

CAUGHT = "mutations/wrong_chunk: caught by code checks"
BLOCKED = "mutations/correct claims blocked"
KEPT = "redaction/kept text altered"
ORDER = "invariance/order unchanged when sponsorship changes"


def _section(title: str, **rows: tuple[int, int]) -> Section:
    return Section(title=title, rows=[MetricRow(name, Rate(k, n)) for name, (k, n) in rows.items()])


def _baseline(**metrics: tuple[int, int]) -> dict[str, gate.Counts]:
    return {name: gate.Counts(k, n) for name, (k, n) in metrics.items()}


def _write(path: Path, **metrics: tuple[int, int]) -> Path:
    body = {"version": 1, "metrics": {name: {"k": k, "n": n} for name, (k, n) in metrics.items()}}
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


# --- comparing ----------------------------------------------------------------------------


def test_a_metric_that_matches_its_baseline_is_ok() -> None:
    result = gate.compare({CAUGHT: gate.Counts(9, 10)}, _baseline(**{CAUGHT: (9, 10)}))

    assert result.passed
    assert result.lines == [f"{CAUGHT}: measured 9/10 vs baseline 9/10 — ok"]


def test_rates_are_compared_as_fractions_not_counts() -> None:
    result = gate.compare({CAUGHT: gate.Counts(18, 20)}, _baseline(**{CAUGHT: (9, 10)}))
    assert result.passed


def test_a_catch_rate_below_the_baseline_fails() -> None:
    result = gate.compare({CAUGHT: gate.Counts(8, 10)}, _baseline(**{CAUGHT: (9, 10)}))

    assert not result.passed
    assert result.lines == [f"{CAUGHT}: measured 8/10 vs baseline 9/10 — below"]


def test_a_rate_that_improves_is_ok() -> None:
    assert gate.compare({CAUGHT: gate.Counts(10, 10)}, _baseline(**{CAUGHT: (9, 10)})).passed


def test_comparing_uses_whole_numbers() -> None:
    # 1/3 is below 333/1000 only by a float rounding choice; exactly, 1/3 is greater.
    assert gate.compare({CAUGHT: gate.Counts(1, 3)}, _baseline(**{CAUGHT: (333, 1000)})).passed
    assert not gate.compare({CAUGHT: gate.Counts(333, 1000)}, _baseline(**{CAUGHT: (1, 3)})).passed


@pytest.mark.parametrize("name", [BLOCKED, KEPT])
def test_a_lower_is_better_rate_fails_when_it_rises(name: str) -> None:
    worse = gate.compare({name: gate.Counts(2, 10)}, _baseline(**{name: (1, 10)}))
    better = gate.compare({name: gate.Counts(0, 10)}, _baseline(**{name: (1, 10)}))

    assert not worse.passed
    assert worse.lines == [f"{name}: measured 2/10 vs baseline 1/10 — above"]
    assert better.passed


def test_the_rows_where_lower_is_better_are_named_in_a_table() -> None:
    assert frozenset({BLOCKED, KEPT}) == gate.LOWER_IS_BETTER


def test_a_baseline_metric_missing_from_the_run_fails() -> None:
    result = gate.compare({}, _baseline(**{CAUGHT: (9, 10)}))

    assert not result.passed
    assert result.lines == [f"{CAUGHT}: missing from the run, baseline 9/10 — missing"]


def test_a_metric_measured_on_nothing_fails_against_a_baseline_with_cases() -> None:
    result = gate.compare({CAUGHT: gate.Counts(0, 0)}, _baseline(**{CAUGHT: (9, 10)}))
    assert not result.passed


def test_a_new_metric_is_printed_and_not_gated() -> None:
    result = gate.compare({CAUGHT: gate.Counts(9, 10)}, {})

    assert result.passed
    assert result.lines == [f"{CAUGHT}: measured 9/10 — new (not gated)"]


def test_invariance_must_be_complete_whatever_the_baseline_says() -> None:
    result = gate.compare({ORDER: gate.Counts(35, 36)}, _baseline(**{ORDER: (35, 36)}))

    assert not result.passed
    assert result.lines == [f"{ORDER}: measured 35/36 vs baseline 35/36 — below 100%"]


def test_invariance_that_is_complete_passes_even_when_new() -> None:
    assert gate.compare({ORDER: gate.Counts(36, 36)}, {}).passed


def test_an_invariance_row_with_no_trials_fails() -> None:
    assert not gate.compare({ORDER: gate.Counts(0, 0)}, {}).passed


# --- measuring ----------------------------------------------------------------------------


def test_metrics_are_named_by_suite_and_row_and_unmeasured_rows_are_left_out() -> None:
    sections = {
        "mutations": _section(
            "Verifier mutations", **{"wrong_chunk: caught by code checks": (3, 4)}
        ),
        "redaction": _section("Redaction", **{"kept text altered": (0, 5), "empty": (0, 0)}),
    }

    assert gate.metrics_of(sections) == {
        CAUGHT: gate.Counts(3, 4),
        KEPT: gate.Counts(0, 5),
    }


# --- the baseline file ----------------------------------------------------------------------


def test_the_baseline_is_written_sorted_with_lf_endings(tmp_path: Path) -> None:
    path = tmp_path / "baseline.json"
    gate.write_baseline(path, {"b/two": gate.Counts(1, 2), "a/one": gate.Counts(3, 4)})

    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"}\n")
    assert json.loads(raw) == {
        "version": 1,
        "metrics": {"a/one": {"k": 3, "n": 4}, "b/two": {"k": 1, "n": 2}},
    }
    assert raw.decode().index("a/one") < raw.decode().index("b/two")
    assert gate.read_baseline(path) == {"a/one": gate.Counts(3, 4), "b/two": gate.Counts(1, 2)}


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"version": 2, "metrics": {}}',
        '{"version": 1}',
        '{"version": 1, "metrics": {"a": {"k": 2, "n": 1}}}',
        '{"version": 1, "metrics": {"a": {"k": 1}}}',
        '{"version": 1, "metrics": {"a": {"k": 1.5, "n": 2}}}',
        '{"version": 1, "metrics": {"a": {"k": true, "n": 2}}}',
    ],
)
def test_a_baseline_that_is_not_in_the_format_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "baseline.json"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(gate.BaselineError):
        gate.read_baseline(path)


def test_a_missing_baseline_is_refused(tmp_path: Path) -> None:
    with pytest.raises(gate.BaselineError):
        gate.read_baseline(tmp_path / "nothing.json")


# --- running the gate -----------------------------------------------------------------------


def _passing_sections() -> dict[str, Section]:
    return {
        "redaction": _section("Redaction", **{"kept text altered": (0, 5)}),
        "mutations": _section(
            "Verifier mutations", **{"wrong_chunk: caught by code checks": (9, 10)}
        ),
        "invariance": _section(
            "Ranking invariance", **{"order unchanged when sponsorship changes": (36, 36)}
        ),
    }


def test_the_gate_passes_and_prints_each_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "b.json", **{CAUGHT: (9, 10), KEPT: (0, 5), ORDER: (36, 36)})

    code = gate.run(_passing_sections(), path, update=False, notices=["intent: no recordings"])

    out = capsys.readouterr().out
    assert code == 0
    assert f"{CAUGHT}: measured 9/10 vs baseline 9/10 — ok" in out
    assert f"{KEPT}: measured 0/5 vs baseline 0/5 — ok" in out
    assert "intent: no recordings" in out


def test_the_gate_fails_when_a_mutation_catch_rate_drops_below_the_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "b.json", **{CAUGHT: (10, 10), KEPT: (0, 5), ORDER: (36, 36)})

    code = gate.run(_passing_sections(), path, update=False, notices=[])

    assert code == 1
    assert f"{CAUGHT}: measured 9/10 vs baseline 10/10 — below" in capsys.readouterr().out


def test_a_section_failure_fails_the_gate_and_is_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sections = _passing_sections()
    sections["redaction"] = Section(
        title="Redaction",
        rows=sections["redaction"].rows,
        failures=["redaction-3: expected.kept must be a list"],
    )
    path = _write(tmp_path / "b.json", **{CAUGHT: (9, 10), KEPT: (0, 5), ORDER: (36, 36)})

    code = gate.run(sections, path, update=False, notices=[])

    assert code == 1
    assert "redaction-3: expected.kept must be a list" in capsys.readouterr().out


def test_a_missing_baseline_file_fails_the_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = gate.run(_passing_sections(), tmp_path / "none.json", update=False, notices=[])

    assert code == 1
    assert "baseline" in capsys.readouterr().err


def test_update_writes_the_baseline_and_prints_what_changed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "b.json", **{CAUGHT: (8, 10), "old/gone": (1, 1)})

    code = gate.run(_passing_sections(), path, update=True, notices=[])

    out = capsys.readouterr().out
    assert code == 0
    assert gate.read_baseline(path) == {
        CAUGHT: gate.Counts(9, 10),
        KEPT: gate.Counts(0, 5),
        ORDER: gate.Counts(36, 36),
    }
    assert f"{CAUGHT}: 8/10 -> 9/10" in out
    assert f"{KEPT}: added 0/5" in out
    assert "old/gone: removed (was 1/1)" in out


def test_update_creates_a_baseline_that_does_not_exist_yet(tmp_path: Path) -> None:
    path = tmp_path / "new" / "baseline.json"

    assert gate.run(_passing_sections(), path, update=True, notices=[]) == 0
    assert len(gate.read_baseline(path)) == 3


def test_update_refuses_to_record_a_run_with_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sections = _passing_sections()
    sections["mutations"] = Section(title="Verifier mutations", rows=[], failures=["bad case"])
    path = _write(tmp_path / "b.json", **{CAUGHT: (9, 10)})
    before = path.read_bytes()

    code = gate.run(sections, path, update=True, notices=[])

    assert code == 1
    assert path.read_bytes() == before
    assert "bad case" in capsys.readouterr().out


def test_update_refuses_to_record_an_invariance_below_100_percent(tmp_path: Path) -> None:
    sections = _passing_sections()
    sections["invariance"] = _section(
        "Ranking invariance", **{"order unchanged when sponsorship changes": (35, 36)}
    )
    path = tmp_path / "b.json"

    assert gate.run(sections, path, update=True, notices=[]) == 1
    assert not path.exists()


# --- which suites join ----------------------------------------------------------------------


def test_a_suite_with_no_recordings_is_skipped_with_a_notice(tmp_path: Path) -> None:
    (tmp_path / "judge").mkdir()
    (tmp_path / "judge" / ".gitkeep").write_text("", encoding="utf-8")

    joined, notices = gate.plan(["intent", "judge"], tmp_path)

    assert joined == []
    assert notices == ["intent: no recordings, not gated", "judge: no recordings, not gated"]


def test_a_suite_with_a_recording_joins_the_gate(tmp_path: Path) -> None:
    (tmp_path / "intent").mkdir()
    (tmp_path / "intent" / "case-1.json").write_text("{}", encoding="utf-8")

    joined, notices = gate.plan(["intent", "judge"], tmp_path)

    assert joined == ["intent"]
    assert notices == ["judge: no recordings, not gated"]


def test_recordings_in_a_nested_folder_count(tmp_path: Path) -> None:
    nested = tmp_path / "scenarios" / "run-a"
    nested.mkdir(parents=True)
    (nested / "x.json").write_text("{}", encoding="utf-8")

    assert gate.plan(["scenarios"], tmp_path) == (["scenarios"], [])


# --- the command ----------------------------------------------------------------------------


def test_the_offline_suites_are_the_ones_the_gate_runs() -> None:
    assert gate.OFFLINE_SUITES == ("redaction", "mutations", "invariance")


def test_the_gate_command_runs_the_offline_suites_and_writes_no_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ran: list[tuple[str, str]] = []

    def suite(name: str, section: Section) -> cli.Suite:
        def run(request: cli.RunRequest) -> Section:
            ran.append((name, request.mode))
            return section

        return cli.Suite(name=name, run=run)

    sections = _passing_sections()
    suites = {name: suite(name, section) for name, section in sections.items()}
    suites["intent"] = cli.Suite(
        name="intent", run=lambda request: _section("Intent"), live=True, needs_model=True
    )
    monkeypatch.setattr(cli, "SUITES", suites)
    monkeypatch.setattr(cli, "CASSETTES_DIR", tmp_path / "cassettes")
    monkeypatch.setattr(cli, "DEFAULT_OUT", tmp_path / "reports")
    path = _write(tmp_path / "b.json", **{CAUGHT: (9, 10), KEPT: (0, 5), ORDER: (36, 36)})

    code = cli.main(["gate", "--baseline", str(path)])

    assert code == 0
    assert ran == [("redaction", "offline"), ("mutations", "offline"), ("invariance", "offline")]
    assert "intent: no recordings, not gated" in capsys.readouterr().out
    assert not (tmp_path / "reports").exists()


def _always(section: Section) -> Callable[[cli.RunRequest], Section]:
    def run(request: cli.RunRequest) -> Section:
        return section

    return run


def test_a_recorded_model_suite_runs_in_replay_mode_and_its_failure_fails_the_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    modes: list[str] = []

    def replayed(request: cli.RunRequest) -> Section:
        modes.append(request.mode)
        return Section(title="Intent", rows=[], failures=["intent-1: the recording is stale"])

    suites = {
        name: cli.Suite(name=name, run=_always(section))
        for name, section in _passing_sections().items()
    }
    suites["intent"] = cli.Suite(name="intent", run=replayed, live=True, needs_model=True)
    monkeypatch.setattr(cli, "SUITES", suites)
    (tmp_path / "cassettes" / "intent").mkdir(parents=True)
    (tmp_path / "cassettes" / "intent" / "a.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "CASSETTES_DIR", tmp_path / "cassettes")
    path = _write(tmp_path / "b.json", **{CAUGHT: (9, 10), KEPT: (0, 5), ORDER: (36, 36)})

    code = cli.main(["gate", "--baseline", str(path)])

    assert code == 1
    assert modes == ["replay"]
    assert "intent-1: the recording is stale" in capsys.readouterr().out


def test_a_relative_baseline_is_read_from_the_repository_root() -> None:
    assert cli.resolve_path(Path("evals/baseline.json")) == cli.REPO_ROOT / "evals/baseline.json"
    assert gate.DEFAULT_BASELINE == cli.REPO_ROOT / "evals" / "baseline.json"


def test_the_gate_command_rejects_an_unknown_option() -> None:
    assert cli.main(["gate", "--mode", "live"]) == 2


def test_the_recorded_baseline_holds_for_the_current_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["gate"]) == 0
    assert "— below" not in capsys.readouterr().out
