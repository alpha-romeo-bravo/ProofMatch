"""The gate: offline metrics against a recorded baseline."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from proofmatch_evals import cli, gate
from proofmatch_evals.report import ALL_CASES, Better, MetricRow, Section
from proofmatch_evals.stats import Rate
from tests.unit.evals import directions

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
    assert gate._held(gate.Counts(18, 20), gate.Counts(9, 10))


def test_a_catch_rate_below_the_baseline_fails() -> None:
    result = gate.compare({CAUGHT: gate.Counts(8, 10)}, _baseline(**{CAUGHT: (9, 10)}))

    assert not result.passed
    assert result.lines == [f"{CAUGHT}: measured 8/10 vs baseline 9/10 — below"]


def test_a_rate_that_improves_is_ok() -> None:
    assert gate.compare({CAUGHT: gate.Counts(10, 10)}, _baseline(**{CAUGHT: (9, 10)})).passed


def test_comparing_uses_whole_numbers() -> None:
    # 1/3 is below 333/1000 only by a float rounding choice; exactly, 1/3 is greater.
    assert gate._held(gate.Counts(1, 3), gate.Counts(333, 1000))
    assert not gate._held(gate.Counts(333, 1000), gate.Counts(1, 3))


@pytest.mark.parametrize("name", [BLOCKED, KEPT])
def test_a_lower_is_better_rate_fails_when_it_rises(name: str) -> None:
    worse = gate.compare({name: gate.Counts(2, 10, "lower")}, _baseline(**{name: (1, 10)}))
    better = gate.compare({name: gate.Counts(0, 10, "lower")}, _baseline(**{name: (1, 10)}))

    assert not worse.passed
    assert worse.lines == [f"{name}: measured 2/10 vs baseline 1/10 — above"]
    assert better.passed


def test_the_direction_is_the_row_s_own_and_not_a_table_of_names() -> None:
    assert not hasattr(gate, "LOWER_IS_BETTER")
    assert gate.Counts(1, 2, "lower") == gate.Counts(1, 2)


def test_a_dataset_that_changed_size_fails_until_the_baseline_is_updated_by_hand() -> None:
    result = gate.compare({CAUGHT: gate.Counts(9, 9)}, _baseline(**{CAUGHT: (9, 10)}))

    assert not result.passed
    assert result.lines == [
        f"{CAUGHT}: measured 9/9 vs baseline 9/10 — "
        "dataset size changed: run --update-baseline by hand"
    ]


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


def _rows_section(*rows: MetricRow) -> dict[str, Section]:
    return {"suite": Section(title="Suite", rows=list(rows))}


def test_a_metric_carries_the_direction_its_row_was_given() -> None:
    sections = _rows_section(
        MetricRow("up", Rate(1, 2), better="higher"), MetricRow("down", Rate(1, 2), better="lower")
    )

    measured = gate.metrics_of(sections)

    assert measured["suite/up"].better == "higher"
    assert measured["suite/down"].better == "lower"


def test_a_row_that_only_describes_the_data_is_never_gated() -> None:
    sections = _rows_section(
        MetricRow("seen", Rate(1, 2), better="none"), MetricRow("up", Rate(1, 2))
    )

    assert set(gate.metrics_of(sections)) == {"suite/up"}


def test_all_case_rows_are_the_ones_gated_while_a_section_has_them() -> None:
    sections = _rows_section(
        MetricRow("up", Rate(0, 0)),
        MetricRow(f"{ALL_CASES}up", Rate(3, 4), headline=False),
    )

    assert gate.metrics_of(sections) == {f"suite/{ALL_CASES}up": gate.Counts(3, 4)}


def test_the_gate_says_which_kind_of_row_it_holds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sections = {
        "judge": Section(
            title="Judge",
            rows=[
                MetricRow("agreement", Rate(0, 0)),
                MetricRow(f"{ALL_CASES}agreement", Rate(3, 4), headline=False),
            ],
        ),
        "invariance": _section("Ranking invariance", order=(36, 36)),
    }
    path = _write(
        tmp_path / "b.json", **{f"judge/{ALL_CASES}agreement": (3, 4), "invariance/order": (36, 36)}
    )

    assert gate.run(sections, path, update=False, notices=[]) == 0

    out = capsys.readouterr().out
    assert "judge: gating the all-cases rows (unreviewed cases included)" in out
    assert "invariance: gating its rows" in out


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

    joined, notices = gate.plan({"intent": False, "judge": False}, tmp_path)

    assert joined == []
    assert notices == ["intent: no recordings, not gated", "judge: no recordings, not gated"]


def test_a_suite_with_a_recording_joins_the_gate(tmp_path: Path) -> None:
    (tmp_path / "intent").mkdir()
    (tmp_path / "intent" / "case-1.json").write_text("{}", encoding="utf-8")

    joined, notices = gate.plan({"intent": False, "judge": False}, tmp_path)

    assert joined == ["intent"]
    assert notices == ["judge: no recordings, not gated"]


def test_recordings_in_a_nested_folder_count(tmp_path: Path) -> None:
    nested = tmp_path / "scenarios" / "run-a"
    nested.mkdir(parents=True)
    (nested / "x.json").write_text("{}", encoding="utf-8")

    assert gate.plan({"scenarios": False}, tmp_path) == (["scenarios"], [])


def test_a_suite_that_needs_the_eval_database_is_never_added_even_with_recordings(
    tmp_path: Path,
) -> None:
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "intent").mkdir()
    (tmp_path / "intent" / "a.json").write_text("{}", encoding="utf-8")

    joined, notices = gate.plan({"scenarios": True, "intent": False, "variants": True}, tmp_path)

    assert joined == ["intent"]
    assert notices == [
        "scenarios: needs the eval database, not gated",
        "variants: needs the eval database, not gated",
    ]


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
    suites["scenarios"] = cli.Suite(
        name="scenarios",
        run=lambda request: pytest.fail("a database suite must not run in the gate"),
        live=True,
        needs_model=True,
        needs_database=True,
    )
    monkeypatch.setattr(cli, "SUITES", suites)
    (tmp_path / "cassettes" / "scenarios").mkdir(parents=True)
    (tmp_path / "cassettes" / "scenarios" / "a.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "CASSETTES_DIR", tmp_path / "cassettes")
    monkeypatch.setattr(cli, "DEFAULT_OUT", tmp_path / "reports")
    path = _write(tmp_path / "b.json", **{CAUGHT: (9, 10), KEPT: (0, 5), ORDER: (36, 36)})

    code = cli.main(["gate", "--baseline", str(path)])

    assert code == 0
    assert ran == [("redaction", "offline"), ("mutations", "offline"), ("invariance", "offline")]
    out = capsys.readouterr().out
    assert "intent: no recordings, not gated" in out
    assert "scenarios: needs the eval database, not gated" in out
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


def test_the_offline_baseline_holds_for_the_current_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # No recordings are read, so only what needs no model is held to its rows of the baseline.
    monkeypatch.setattr(cli, "CASSETTES_DIR", tmp_path)
    recorded = ("intent/", "judge/", "fairness/")
    shipped = json.loads(gate.DEFAULT_BASELINE.read_text(encoding="utf-8"))
    shipped["metrics"] = {
        name: row for name, row in shipped["metrics"].items() if not name.startswith(recorded)
    }
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(shipped), encoding="utf-8")

    assert cli.main(["gate", "--baseline", str(baseline)]) == 0
    assert "— below" not in capsys.readouterr().out


def test_the_gate_fails_when_recordings_the_baseline_holds_are_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "CASSETTES_DIR", tmp_path)

    assert cli.main(["gate"]) == 1
    assert "missing from the run" in capsys.readouterr().out


def test_no_metric_is_worse_than_the_baseline_over_the_recorded_split(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The recordings may be incomplete or measured on another number of cases than the baseline
    # (the exit code says so); no metric may be worse than its recorded value.
    cli.main(["gate"])

    out = capsys.readouterr().out
    assert "— below" not in out
    assert "— above" not in out


def test_the_model_suites_are_replayed_over_the_recorded_split_and_the_offline_ones_over_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, object] = {}

    def recording(name: str) -> Callable[[cli.RunRequest], Section]:
        def run(request: cli.RunRequest) -> Section:
            seen[name] = request.split
            return _passing_sections().get(name, Section(title=name, rows=[]))

        return run

    suites = {name: cli.Suite(name=name, run=recording(name)) for name in _passing_sections()}
    suites["intent"] = cli.Suite(
        name="intent", run=recording("intent"), live=True, needs_model=True
    )
    monkeypatch.setattr(cli, "SUITES", suites)
    (tmp_path / "cassettes" / "intent").mkdir(parents=True)
    (tmp_path / "cassettes" / "intent" / "a.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "CASSETTES_DIR", tmp_path / "cassettes")
    path = _write(tmp_path / "b.json", **{CAUGHT: (9, 10), KEPT: (0, 5), ORDER: (36, 36)})

    cli.main(["gate", "--baseline", str(path)])

    assert gate.RECORDED_SPLIT == "test"
    assert seen["intent"] == gate.RECORDED_SPLIT
    assert [seen[name] for name in gate.OFFLINE_SUITES] == [None, None, None]
    assert f"replayed over the {gate.RECORDED_SPLIT} split only" in capsys.readouterr().out


# --- the direction of every row of every suite ----------------------------------------------


def test_every_registered_suite_has_the_direction_of_its_rows_written_down() -> None:
    assert set(directions.RULES) == set(cli.SUITES)


def _rule_cases() -> list[tuple[str, str, Better]]:
    # Ranking invariance is held to complete, whatever its baseline says; it has tests of its own.
    return [
        (suite, rule, better)
        for suite, rules in directions.RULES.items()
        if suite != "invariance"
        for rule, better in rules.items()
    ]


def _row_name(rule: str) -> str:
    return rule.replace("*", "x")


def _sections_for(suite: str, rule: str, better: Better, k: int, n: int) -> dict[str, Section]:
    """The suite's section as a gate sees it: a headline row measured on nothing and, beside
    it, the same row over every case, as the suites make them."""
    name = _row_name(rule)
    rows = [
        MetricRow(name, Rate(0, 0), better=better),
        MetricRow(f"{ALL_CASES}{name}", Rate(k, n), better=better, headline=False),
    ]
    return {suite: Section(title=suite, rows=rows)}


@pytest.mark.parametrize(("suite", "rule", "better"), _rule_cases())
def test_the_gate_fails_when_a_row_moves_the_wrong_way_and_not_when_it_moves_the_right_way(
    suite: str, rule: str, better: Better, tmp_path: Path
) -> None:
    key = f"{suite}/{ALL_CASES}{_row_name(rule)}"
    path = _write(tmp_path / "b.json", **{key: (5, 10)})

    def code(k: int) -> int:
        return gate.run(_sections_for(suite, rule, better, k, 10), path, update=False, notices=[])

    if better == "none":
        # A row that only describes the data is not held, whatever it reads.
        assert code(0) == code(10) == 1  # the baseline names a metric that is no longer gated
        assert gate.metrics_of(_sections_for(suite, rule, better, 3, 10)) == {}
        return
    worse, fine = (4, 6) if better == "higher" else (6, 4)
    assert code(worse) == 1
    assert code(5) == 0
    assert code(fine) == 0
