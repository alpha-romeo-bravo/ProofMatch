"""``python -m proofmatch_evals``: run suites and write a report, or work with the labels.

``run`` runs suites. ``gate`` runs the offline suites and holds them to the recorded baseline.
``labels export`` writes the sentences of a report as a sheet for a person
to label and ``labels import`` stores the labels of a filled sheet. Paths that are not absolute
are read from the repository root.

A ``fill`` run is a live run that asks the recordings first: a request that has a recording is
answered from it, and only the others call the model and are recorded. What it plans is what its
suites still miss, counted first in a pass that can make no call.

Exit codes: 0 when everything held, 1 when a suite or gate failed, 2 for a usage error.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from proofmatch_evals import gate, labels
from proofmatch_evals.cases import SPLITS, DatasetError, Split
from proofmatch_evals.labels import LABELS_PATH
from proofmatch_evals.meta import MODES, REPO_ROOT, Mode, collect_meta
from proofmatch_evals.providers import (
    DEFAULT_CALLS_PER_MINUTE,
    MAX_CALLS_PER_MINUTE,
    CallBudget,
    CallPace,
    ModeNotSupported,
)
from proofmatch_evals.report import ALL_CASES, Report, Section, write_report
from proofmatch_evals.stack import StackUnavailable, calls_left_today
from proofmatch_evals.suites import (
    fairness,
    followup,
    injection,
    intent,
    invariance,
    judge,
    mutations,
    redaction,
    retrieval,
    scenarios,
    variants,
)

__all__ = [
    "DEFAULT_OUT",
    "LABELS_PATH",
    "REPO_ROOT",
    "SUITES",
    "RunRequest",
    "Suite",
    "main",
    "resolve_path",
]

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

#: The name of the row that counts the model's answers that could not be used.
UNUSABLE_ROW = "unusable answers"
_COST = "estimated cost: $0 on the free tier (no billing account is linked)"
DATASETS_DIR = REPO_ROOT / "evals" / "datasets"
CASSETTES_DIR = REPO_ROOT / "evals" / "cassettes"
DEFAULT_OUT = REPO_ROOT / "evals" / "reports"


@dataclass(frozen=True, slots=True)
class RunRequest:
    """What a suite is told about the run."""

    mode: Mode
    #: The number of model calls the person running a live pass agreed to; ``None`` otherwise.
    planned_calls: int | None
    datasets_dir: Path
    cassettes_dir: Path
    #: The file of labels a person has given to shown sentences.
    labels_path: Path = LABELS_PATH
    #: The model calls a live run may make, shared by every suite of the run; ``None`` otherwise.
    budget: CallBudget | None = None
    #: The one split of the cases to run; ``None`` runs every case.
    split: Split | None = None


@dataclass(frozen=True, slots=True)
class Suite:
    name: str
    run: Callable[[RunRequest], Section]
    #: Whether the suite can make real model calls.
    live: bool = False
    #: Whether the suite needs a model's answers, so it cannot run offline.
    needs_model: bool = False
    #: Whether the suite needs the eval database, so a run without a name leaves it out offline.
    needs_database: bool = False
    #: The most model calls a live pass of the suite may make over one split of its dataset
    #: (every case for ``None``).
    estimate: Callable[[Path, Split | None], int] | None = None
    #: For a suite whose requests depend on earlier answers: the most calls a scope (a case) can
    #: make, so a fill run can plan for the requests it cannot see before the earlier ones are
    #: answered. ``None`` for a suite whose requests do not depend on each other.
    scope_calls: Callable[[Path, Split | None], Callable[[str], int]] | None = None


#: The suites by name, in the order they run.
SUITES: dict[str, Suite] = {
    suite.name: suite
    for suite in (
        Suite(redaction.NAME, redaction.run),
        Suite(
            mutations.NAME,
            mutations.run,
            live=True,
            estimate=mutations.estimate,
        ),
        Suite(invariance.NAME, invariance.run),
        Suite(intent.NAME, intent.run, live=True, needs_model=True, estimate=intent.estimate),
        Suite(judge.NAME, judge.run, live=True, needs_model=True, estimate=judge.estimate),
        Suite(
            injection.NAME,
            injection.run,
            live=True,
            needs_model=True,
            needs_database=True,
            estimate=injection.estimate,
            scope_calls=injection.scope_calls,
        ),
        Suite(
            scenarios.NAME,
            scenarios.run,
            live=True,
            needs_model=True,
            needs_database=True,
            estimate=scenarios.estimate,
            scope_calls=scenarios.scope_calls,
        ),
        Suite(
            followup.NAME,
            followup.run,
            live=True,
            needs_model=True,
            needs_database=True,
            estimate=followup.estimate,
            scope_calls=followup.scope_calls,
        ),
        Suite(
            variants.NAME,
            variants.run,
            live=True,
            needs_model=True,
            needs_database=True,
            estimate=variants.estimate,
            scope_calls=variants.scope_calls,
        ),
        Suite(
            fairness.NAME,
            fairness.run,
            live=True,
            needs_model=True,
            estimate=fairness.estimate,
        ),
        Suite(retrieval.NAME, retrieval.run, needs_database=True),
    )
}


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _calls_per_minute(text: str) -> int:
    value = _positive_int(text)
    if value > MAX_CALLS_PER_MINUTE:
        raise argparse.ArgumentTypeError(
            f"at most {MAX_CALLS_PER_MINUTE} calls a minute are allowed"
        )
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="proofmatch_evals", description="Run the evals.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run suites and write a report")
    run.add_argument(
        "--suite",
        action="append",
        default=[],
        metavar="NAME",
        help="a suite to run; repeat for several (default: all)",
    )
    run.add_argument(
        "--mode",
        choices=MODES,
        default="offline",
        help=(
            "default: offline; fill is live for the requests that have no recording yet, "
            "the others are answered from theirs"
        ),
    )
    run.add_argument(
        "--planned-calls",
        type=_positive_int,
        default=None,
        metavar="N",
        help="the number of model calls you agree to; required for live and fill",
    )
    run.add_argument(
        "--split",
        choices=SPLITS,
        default=None,
        help="run only the cases of this split (default: every case)",
    )
    run.add_argument(
        "--calls-per-minute",
        type=_calls_per_minute,
        default=DEFAULT_CALLS_PER_MINUTE,
        metavar="N",
        help=(
            f"the most live model calls a minute, at most {MAX_CALLS_PER_MINUTE} "
            f"(default: {DEFAULT_CALLS_PER_MINUTE})"
        ),
    )
    run.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="where reports go (default: evals/reports at the repository root)",
    )
    held = commands.add_parser("gate", help="hold the offline suites to the recorded baseline")
    held.add_argument(
        "--baseline",
        type=Path,
        default=gate.DEFAULT_BASELINE,
        help="the baseline file (default: evals/baseline.json at the repository root)",
    )
    held.add_argument(
        "--update-baseline",
        action="store_true",
        help="record the current numbers as the baseline; by hand only",
    )
    tool = commands.add_parser("labels", help="export sentences to label or import labels")
    actions = tool.add_subparsers(dest="action", required=True)
    export = actions.add_parser("export", help="write the sentences of a report as a sheet")
    export.add_argument("--report", type=Path, required=True, help="a report.json file")
    export.add_argument("--out", type=Path, required=True, help="the sheet to write (a CSV)")
    stored = actions.add_parser("import", help="store the labels of a filled sheet")
    stored.add_argument("sheet", type=Path, help="the filled sheet (a CSV)")
    return parser


def resolve_path(path: Path) -> Path:
    """``path`` as given when it is absolute, else read from the repository root."""
    return path if path.is_absolute() else REPO_ROOT / path


def _failed(message: str) -> int:
    print(f"proofmatch_evals: error: {message}", file=sys.stderr)
    return EXIT_FAILED


def _export_labels(report: Path, out: Path) -> int:
    source, target = resolve_path(report), resolve_path(out)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return _failed(f"{source.name}: the report cannot be read")
    try:
        sheet = labels.export(data)
    except labels.LabelError as error:
        return _failed(str(error))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(sheet.encode("utf-8"))
    print(target)
    return EXIT_OK


def _import_labels(sheet: Path) -> int:
    source = resolve_path(sheet)
    try:
        # A spreadsheet program may put a byte order mark in front of the first column name.
        text = source.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return _failed(f"{source.name}: the sheet cannot be read")
    try:
        found = labels.import_(text)
        stored = labels.merge(labels.load(LABELS_PATH), found)
    except labels.LabelError as error:
        return _failed(str(error))
    labels.save(LABELS_PATH, stored)
    print(f"labels stored: {len(found)} from the sheet, {len(stored)} in all")
    return EXIT_OK


def _attempt(suite: Suite, request: RunRequest) -> Section:
    try:
        return suite.run(request)
    except ModeNotSupported as error:
        return Section(title=suite.name, rows=[], failures=[f"{suite.name}: {error}"])
    except Exception as error:
        # The exception's message may hold case text, so only its type is recorded.
        return Section(
            title=suite.name, rows=[], failures=[f"the suite stopped with {type(error).__name__}"]
        )


def _unusable(section: Section) -> int:
    """How many answers the section could not use: the all-cases rows that count them (a suite
    may count more than one kind), else its own."""
    everything = [r for r in section.rows if r.name.startswith(f"{ALL_CASES}{UNUSABLE_ROW}")]
    own = [r for r in section.rows if r.name.startswith(UNUSABLE_ROW)]
    return sum(row.rate.k for row in everything or own)


def _run_suite(suite: Suite, request: RunRequest) -> Section:
    section = _measured(suite, request)
    if request.split is None:
        return section
    return replace(section, notes=[f"split: {request.split} cases only", *section.notes])


_MAX_LOST_NAMED = 5


def _lost_calls(lost: Sequence[str]) -> list[str]:
    """One failure for each call that got no answer, so a hole in the recordings is not silent.

    The first few are named (case and purpose); the rest are counted.
    """
    named = [f"{item} not recorded (call failed)" for item in lost[:_MAX_LOST_NAMED]]
    if len(lost) > _MAX_LOST_NAMED:
        named.append(f"{len(lost) - _MAX_LOST_NAMED} more calls not recorded (call failed)")
    return named


def _measured(suite: Suite, request: RunRequest) -> Section:
    refused_before = request.budget.refused if request.budget is not None else 0
    lost_before = len(request.budget.lost) if request.budget is not None else 0
    section = _attempt(suite, request)
    failures = list(section.failures)
    if request.budget is not None and request.budget.refused > refused_before:
        failures.append(f"{suite.name}: stopped at the planned model calls")
    if request.budget is not None:
        failures += _lost_calls(request.budget.lost[lost_before:])
    unusable = _unusable(section)
    if request.mode == "replay" and unusable:
        failures.append(f"{suite.name}: {unusable} unusable answers")
    return replace(section, failures=failures) if failures != section.failures else section


def _gate(baseline: Path, update: bool) -> int:
    """Run the offline suites, and the model suites that have recordings, against the baseline."""
    models = {name: suite.needs_database for name, suite in SUITES.items() if suite.needs_model}
    replayed, notices = gate.plan(models, CASSETTES_DIR)
    sections: dict[str, Section] = {}
    if replayed:
        notices.append(
            f"{', '.join(replayed)}: replayed over the {gate.RECORDED_SPLIT} split only, "
            "the split the recordings cover"
        )
    plan: list[tuple[str, Mode]] = [(name, "offline") for name in gate.OFFLINE_SUITES]
    plan.extend((name, "replay") for name in replayed)
    for name, mode in plan:
        request = RunRequest(
            mode=mode,
            planned_calls=None,
            datasets_dir=DATASETS_DIR,
            cassettes_dir=CASSETTES_DIR,
            labels_path=LABELS_PATH,
            split=gate.RECORDED_SPLIT if mode == "replay" else None,
        )
        sections[name] = _run_suite(SUITES[name], request)
    return gate.run(sections, resolve_path(baseline), update=update, notices=notices)


def _estimate(selected: Sequence[Suite], split: Split | None) -> int:
    """The model calls a live pass of ``selected`` may make over ``split``."""
    return sum(suite.estimate(DATASETS_DIR, split) for suite in selected if suite.estimate)


def _counting_request(split: Split | None, budget: CallBudget) -> RunRequest:
    """A fill pass that can make no call: ``budget`` (of nothing) refuses every request that has
    no recording, and notes it."""
    return RunRequest(
        mode="fill",
        planned_calls=None,
        datasets_dir=DATASETS_DIR,
        cassettes_dir=CASSETTES_DIR,
        labels_path=LABELS_PATH,
        budget=budget,
        split=split,
    )


def _fill_estimate(selected: Sequence[Suite], split: Split | None) -> int | str:
    """The model calls a fill pass of ``selected`` still needs, or why they cannot be counted.

    Each suite is run once with a budget of nothing, so no call is made: a request with a
    recording is answered from it, and one without is refused and counted. For a suite whose
    requests are independent that count is exact (a request repeated is counted each time). For
    a suite that runs whole requests, a refusal changes what is asked next, so a case that lacked
    a recording counts every call it can make but the ones found recorded (``scope_calls``): an
    upper bound.
    """
    total = 0
    for suite in selected:
        budget = CallBudget(0)
        section = _attempt(suite, _counting_request(split, budget))
        if not section.rows:
            why = section.failures[0] if section.failures else "it measured nothing"
            return f"the calls still needed by {suite.name} could not be counted: {why}"
        try:
            calls_in = suite.scope_calls(DATASETS_DIR, split) if suite.scope_calls else None
        except DatasetError as error:
            return str(error)
        total += budget.missing(calls_in)
    return total


def _live_budget(
    selected: Sequence[Suite],
    planned: int,
    split: Split | None,
    per_minute: int,
    *,
    fill: bool = False,
) -> CallBudget | str:
    """The budget of a live or fill pass, or why it may not start. It prints the calls it would
    make: the most the suites may call, or for a fill the calls their recordings still lack.

    The budget is the planned calls, or the calls left today when that is fewer; every provider
    of the run draws from it, and from its one pace of ``per_minute`` calls a minute.
    """
    if fill:
        counted = _fill_estimate(selected, split)
        if isinstance(counted, str):
            return counted
        total = counted
    else:
        try:
            total = _estimate(selected, split)
        except DatasetError as error:
            return str(error)
    print(f"planned model calls: {total}")
    print(_COST)
    if fill and total == 0:
        return "nothing is missing: every request has a recording; run replay instead"
    if planned != total:
        return f"--planned-calls must equal the planned model calls ({total})"
    try:
        left = calls_left_today()
    except StackUnavailable as error:
        return str(error)
    except Exception:
        # Settings that cannot be read may name a value; only a plain line is shown.
        return "the model calls left today could not be counted"
    if total > left:
        return f"{total} planned model calls are more than the {left} left today"
    return CallBudget(min(planned, left), CallPace(per_minute))


def _needs_planned_calls(selected: Sequence[Suite], split: Split | None, mode: Mode) -> str:
    """Why a live or fill run without ``--planned-calls`` cannot start, with the calls it would
    plan."""
    message = f"{mode} mode needs --planned-calls"
    if mode == "fill":
        if not all(suite.live for suite in selected):
            return message
        counted = _fill_estimate(selected, split)
        return (
            message
            if isinstance(counted, str)
            else (f"{message} (this selection plans {counted} model calls)")
        )
    if not any(suite.estimate for suite in selected):
        return message
    try:
        return f"{message} (this selection plans {_estimate(selected, split)} model calls)"
    except DatasetError:
        return message


def _usage_error(message: str) -> int:
    print(f"proofmatch_evals: error: {message}", file=sys.stderr)
    return EXIT_USAGE


def main(argv: Sequence[str] | None = None, *, now: datetime | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else EXIT_USAGE

    if args.command == "labels":
        if args.action == "export":
            return _export_labels(args.report, args.out)
        return _import_labels(args.sheet)

    if args.command == "gate":
        return _gate(args.baseline, args.update_baseline)

    unknown = [name for name in args.suite if name not in SUITES]
    if unknown:
        known = ", ".join(SUITES) or "none"
        return _usage_error(f"unknown suite {', '.join(unknown)} (known: {known})")

    mode: Mode = args.mode
    budget: CallBudget | None = None
    if args.suite:
        selected = [SUITES[name] for name in args.suite]
    else:
        # Without a name, offline runs every suite that needs neither a model's answers nor the
        # eval database.
        selected = [
            s
            for s in SUITES.values()
            if mode != "offline" or not (s.needs_model or s.needs_database)
        ]
    if mode in ("live", "fill"):
        if args.planned_calls is None:
            return _usage_error(_needs_planned_calls(selected, args.split, mode))
        if not any(suite.live for suite in selected):
            return _usage_error("no suite supports live mode")
        unsupported = [suite.name for suite in selected if not suite.live]
        if unsupported:
            return _usage_error(f"these suites do not support live mode: {', '.join(unsupported)}")
        planned = _live_budget(
            selected, args.planned_calls, args.split, args.calls_per_minute, fill=mode == "fill"
        )
        if isinstance(planned, str):
            return _usage_error(planned)
        budget = planned

    request = RunRequest(
        mode=mode,
        planned_calls=args.planned_calls,
        datasets_dir=DATASETS_DIR,
        cassettes_dir=CASSETTES_DIR,
        labels_path=LABELS_PATH,
        budget=budget,
        split=args.split,
    )
    sections = [_run_suite(suite, request) for suite in selected]
    datasets = [dataset for section in sections for dataset in section.datasets]
    models = {role: name for section in sections for role, name in section.models.items()}
    report = Report(meta=collect_meta(mode, datasets, models), sections=sections)
    folder = write_report(report, args.out, now or datetime.now(UTC))
    print(folder)
    return EXIT_FAILED if report.failed else EXIT_OK
