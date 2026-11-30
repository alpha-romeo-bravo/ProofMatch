"""``python -m proofmatch_evals run``: run suites and write a report.

Exit codes: 0 when everything held, 1 when a suite or gate failed, 2 for a usage error.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from proofmatch_evals.cases import DatasetError
from proofmatch_evals.meta import MODES, REPO_ROOT, Mode, collect_meta
from proofmatch_evals.providers import ModeNotSupported
from proofmatch_evals.report import Report, Section, write_report
from proofmatch_evals.stack import StackUnavailable, calls_left_today
from proofmatch_evals.suites import (
    followup,
    injection,
    intent,
    invariance,
    judge,
    mutations,
    redaction,
    retrieval,
    scenarios,
)

__all__ = ["DEFAULT_OUT", "REPO_ROOT", "SUITES", "RunRequest", "Suite", "main"]

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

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
    #: The most model calls a live pass of the suite may make, read from its dataset.
    estimate: Callable[[Path], int] | None = None


#: The suites by name, in the order they run.
SUITES: dict[str, Suite] = {
    suite.name: suite
    for suite in (
        Suite(redaction.NAME, redaction.run),
        Suite(mutations.NAME, mutations.run),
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
        ),
        Suite(
            scenarios.NAME,
            scenarios.run,
            live=True,
            needs_model=True,
            needs_database=True,
            estimate=scenarios.estimate,
        ),
        Suite(
            followup.NAME,
            followup.run,
            live=True,
            needs_model=True,
            needs_database=True,
            estimate=followup.estimate,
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
    run.add_argument("--mode", choices=MODES, default="offline", help="default: offline")
    run.add_argument(
        "--planned-calls",
        type=_positive_int,
        default=None,
        metavar="N",
        help="the number of model calls you agree to; required for live",
    )
    run.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="where reports go (default: evals/reports at the repository root)",
    )
    return parser


def _run_suite(suite: Suite, request: RunRequest) -> Section:
    try:
        return suite.run(request)
    except ModeNotSupported as error:
        return Section(title=suite.name, rows=[], failures=[f"{suite.name}: {error}"])
    except Exception as error:
        # The exception's message may hold case text, so only its type is recorded.
        return Section(
            title=suite.name, rows=[], failures=[f"the suite stopped with {type(error).__name__}"]
        )


def _live_refusal(selected: Sequence[Suite], planned: int) -> str | None:
    """Why a live pass may not start, or ``None``. It prints the number of calls it would make."""
    try:
        total = sum(suite.estimate(DATASETS_DIR) for suite in selected if suite.estimate)
    except DatasetError as error:
        return str(error)
    print(f"planned model calls: {total}")
    if planned != total:
        return f"--planned-calls must equal the planned model calls ({total})"
    try:
        left = calls_left_today()
    except StackUnavailable as error:
        return str(error)
    if total > left:
        return f"{total} planned model calls are more than the {left} left today"
    return None


def _usage_error(message: str) -> int:
    print(f"proofmatch_evals: error: {message}", file=sys.stderr)
    return EXIT_USAGE


def main(argv: Sequence[str] | None = None, *, now: datetime | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else EXIT_USAGE

    unknown = [name for name in args.suite if name not in SUITES]
    if unknown:
        known = ", ".join(SUITES) or "none"
        return _usage_error(f"unknown suite {', '.join(unknown)} (known: {known})")

    mode: Mode = args.mode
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
    if mode == "live":
        if args.planned_calls is None:
            return _usage_error("live mode needs --planned-calls")
        if not any(suite.live for suite in selected):
            return _usage_error("no suite supports live mode")
        unsupported = [suite.name for suite in selected if not suite.live]
        if unsupported:
            return _usage_error(f"these suites do not support live mode: {', '.join(unsupported)}")
        refusal = _live_refusal(selected, args.planned_calls)
        if refusal:
            return _usage_error(refusal)

    request = RunRequest(
        mode=mode,
        planned_calls=args.planned_calls,
        datasets_dir=DATASETS_DIR,
        cassettes_dir=CASSETTES_DIR,
    )
    sections = [_run_suite(suite, request) for suite in selected]
    datasets = [dataset for section in sections for dataset in section.datasets]
    models = {role: name for section in sections for role, name in section.models.items()}
    report = Report(meta=collect_meta(mode, datasets, models or None), sections=sections)
    folder = write_report(report, args.out, now or datetime.now(UTC))
    print(folder)
    return EXIT_FAILED if report.failed else EXIT_OK
