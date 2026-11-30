"""The gate: the offline suites measured again and held to the numbers recorded in a baseline.

The baseline is a file of ``k``-in-``n`` counts, one per metric, named ``<suite>/<row name>``.
A metric passes when it is at least as good as its recorded value; rates are compared with whole
numbers, never floats. Ranking invariance has to be complete whatever the file says.
"""

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from proofmatch_evals.meta import REPO_ROOT
from proofmatch_evals.report import Section

__all__ = [
    "DEFAULT_BASELINE",
    "LOWER_IS_BETTER",
    "OFFLINE_SUITES",
    "BaselineError",
    "Comparison",
    "Counts",
    "compare",
    "metrics_of",
    "plan",
    "read_baseline",
    "run",
    "write_baseline",
]

DEFAULT_BASELINE: Final = REPO_ROOT / "evals" / "baseline.json"

#: The suites the gate always runs: they need no database, no network and no model.
OFFLINE_SUITES: Final = ("redaction", "mutations", "invariance")

#: Metrics where a smaller rate is better, so a rise is the failure.
LOWER_IS_BETTER: Final = frozenset(
    {"mutations/correct claims blocked", "redaction/kept text altered"}
)

_VERSION: Final = 1
_COMPLETE_PREFIX: Final = "invariance/"


class BaselineError(Exception):
    """The baseline file is missing or is not in the expected format."""


@dataclass(frozen=True, slots=True)
class Counts:
    """``k`` successes in ``n`` trials."""

    k: int
    n: int

    def __str__(self) -> str:
        return f"{self.k}/{self.n}"


@dataclass(frozen=True, slots=True)
class Comparison:
    #: One line for each metric compared.
    lines: list[str]
    passed: bool


def metrics_of(sections: Mapping[str, Section]) -> dict[str, Counts]:
    """The measured counts by ``<suite>/<row name>``. A row nothing was tried on is left out."""
    return {
        f"{suite}/{row.name}": Counts(row.rate.k, row.rate.n)
        for suite, section in sections.items()
        for row in section.rows
        if row.rate.n > 0
    }


def _held(name: str, measured: Counts, recorded: Counts) -> bool:
    if measured.n == 0:
        return False
    if name in LOWER_IS_BETTER:
        return measured.k * recorded.n <= recorded.k * measured.n
    return measured.k * recorded.n >= recorded.k * measured.n


def compare(measured: Mapping[str, Counts], baseline: Mapping[str, Counts]) -> Comparison:
    """Hold each measured metric to its recorded value; a recorded metric must still be there."""
    lines: list[str] = []
    passed = True
    for name in sorted(measured.keys() | baseline.keys()):
        found, recorded = measured.get(name), baseline.get(name)
        if found is None:
            lines.append(f"{name}: missing from the run, baseline {recorded} — missing")
            passed = False
            continue
        if name.startswith(_COMPLETE_PREFIX) and (found.n == 0 or found.k != found.n):
            versus = "" if recorded is None else f" vs baseline {recorded}"
            lines.append(f"{name}: measured {found}{versus} — below 100%")
            passed = False
        elif recorded is None:
            lines.append(f"{name}: measured {found} — new (not gated)")
        elif _held(name, found, recorded):
            lines.append(f"{name}: measured {found} vs baseline {recorded} — ok")
        else:
            word = "above" if name in LOWER_IS_BETTER else "below"
            lines.append(f"{name}: measured {found} vs baseline {recorded} — {word}")
            passed = False
    return Comparison(lines, passed)


def _count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BaselineError(f"{label} must be a whole number")
    return value


def read_baseline(path: Path) -> dict[str, Counts]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise BaselineError(f"the baseline {path.name} cannot be read") from None
    if not isinstance(data, dict) or data.get("version") != _VERSION:
        raise BaselineError(f"the baseline {path.name} is not in version {_VERSION} format")
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        raise BaselineError(f"the baseline {path.name} has no metrics")
    found: dict[str, Counts] = {}
    for name, value in metrics.items():
        if not isinstance(value, dict) or set(value) != {"k", "n"}:
            raise BaselineError(f"the baseline entry {name!r} needs k and n")
        k, n = _count(value["k"], f"{name}: k"), _count(value["n"], f"{name}: n")
        if not 0 <= k <= n or n == 0:
            raise BaselineError(f"the baseline entry {name!r} has counts out of range")
        found[name] = Counts(k, n)
    return found


def write_baseline(path: Path, metrics: Mapping[str, Counts]) -> None:
    body = {
        "version": _VERSION,
        "metrics": {name: {"k": c.k, "n": c.n} for name, c in sorted(metrics.items())},
    }
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _diff(old: Mapping[str, Counts], new: Mapping[str, Counts]) -> list[str]:
    lines: list[str] = []
    for name in sorted(old.keys() | new.keys()):
        before, after = old.get(name), new.get(name)
        if after is None:
            lines.append(f"{name}: removed (was {before})")
        elif before is None:
            lines.append(f"{name}: added {after}")
        elif before != after:
            lines.append(f"{name}: {before} -> {after}")
    return lines or ["the baseline is unchanged"]


def plan(model_suites: Sequence[str], cassettes_dir: Path) -> tuple[list[str], list[str]]:
    """The model suites with recordings, which join the gate, and a notice for each other one."""
    joined: list[str] = []
    notices: list[str] = []
    for name in model_suites:
        folder = cassettes_dir / name
        if folder.is_dir() and any(folder.rglob("*.json")):
            joined.append(name)
        else:
            notices.append(f"{name}: no recordings, not gated")
    return joined, notices


def run(
    sections: Mapping[str, Section], baseline: Path, *, update: bool, notices: Sequence[str]
) -> int:
    """Compare the measured sections with the baseline, or rewrite it. Returns the exit code."""
    for notice in notices:
        print(notice)
    failures = [failure for section in sections.values() for failure in section.failures]
    for failure in failures:
        print(f"failure: {failure}")
    measured = metrics_of(sections)

    if update:
        if failures or not compare(measured, {}).passed:
            print("the baseline was not changed: the run did not hold", file=sys.stderr)
            return 1
        try:
            old = read_baseline(baseline)
        except BaselineError:
            old = {}
        write_baseline(baseline, measured)
        for line in _diff(old, measured):
            print(line)
        return 0

    try:
        recorded = read_baseline(baseline)
    except BaselineError as error:
        print(f"proofmatch_evals: error: {error}", file=sys.stderr)
        return 1
    result = compare(measured, recorded)
    for line in result.lines:
        print(line)
    return 0 if result.passed and not failures else 1
