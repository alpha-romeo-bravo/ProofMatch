"""What a report was measured with: code revision, data, models, prompts and rule versions."""

import hashlib
import re
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from proofmatch.config.settings import Settings
from proofmatch.domain.ranker import RANKER_VERSION
from proofmatch.domain.verifier import VERIFIER_VERSION
from proofmatch_evals.cases import Dataset

__all__ = ["REPO_ROOT", "UNKNOWN", "Mode", "ReportMeta", "collect_meta"]

Mode = Literal["offline", "replay", "live", "fill"]
MODES: tuple[str, ...] = get_args(Mode)

UNKNOWN = "unknown"
#: ``backend/src/proofmatch_evals/meta.py`` sits three folders below the repository root.
REPO_ROOT = Path(__file__).resolve().parents[3]

#: Where the prompt files are: the ones the product ships, and the one the comparison adds.
_PROMPT_FOLDERS: tuple[Path, ...] = (
    Path(__file__).resolve().parents[1] / "proofmatch" / "prompts",
    Path(__file__).resolve().parent / "prompts",
)
_GIT_TIMEOUT_S = 5.0
_SHA = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True, slots=True)
class ReportMeta:
    git_sha: str
    mode: Mode
    #: Dataset name to the sha256 of its file.
    datasets: dict[str, str]
    #: Role (``llm``, ``judge``) to model id.
    models: dict[str, str]
    #: Id of each prompt file to the sha256 of its text, sorted by id.
    prompts: dict[str, str]
    verifier_version: str
    ranker_version: str
    #: When the report was written (UTC, ISO 8601); set by ``write_report``.
    run_at: str = ""


def collect_meta(
    mode: Mode,
    datasets: Iterable[Dataset],
    models: Mapping[str, str] | None = None,
) -> ReportMeta:
    """Gather the metadata. Anything that cannot be found is recorded as ``unknown``."""
    return ReportMeta(
        git_sha=_git_sha(),
        mode=mode,
        datasets={dataset.name: dataset.sha256 for dataset in datasets},
        models=dict(models) if models is not None else _configured_models(),
        prompts=_prompt_ids(),
        verifier_version=VERIFIER_VERSION,
        ranker_version=RANKER_VERSION,
    )


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=REPO_ROOT,
            capture_output=True,
            encoding="utf-8",
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN
    sha = result.stdout.strip()
    if result.returncode != 0 or _SHA.fullmatch(sha) is None:
        return UNKNOWN
    return sha


def _prompt_ids() -> dict[str, str]:
    """Each prompt's id and the sha256 of its text. A folder that cannot be read adds an
    ``unknown`` entry instead of stopping the report."""
    found: dict[str, str] = {}
    for folder in _PROMPT_FOLDERS:
        try:
            for item in folder.iterdir():
                if item.is_file() and item.name.endswith(".md"):
                    found[item.name.removesuffix(".md")] = hashlib.sha256(
                        item.read_bytes()
                    ).hexdigest()
        except OSError:
            found[UNKNOWN] = UNKNOWN
    return dict(sorted(found.items()))


def _configured_models() -> dict[str, str]:
    """The model ids in settings. Only the id fields are read."""
    try:
        settings = Settings()
    except Exception:
        return {"llm": UNKNOWN, "judge": UNKNOWN}
    return {"llm": settings.llm_model, "judge": settings.judge_model}
