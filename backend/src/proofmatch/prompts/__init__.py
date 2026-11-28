"""Versioned prompt texts, kept as files next to this module.

A prompt id is a name and a version: ``extract.v1``. Changing a prompt's text means adding a
new version, so every recorded call names the exact text it was made with.
"""

import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Prompt", "load_prompt", "split_sections"]

_ID_PATTERN = re.compile(r"[a-z]+\.v[0-9]+")
_DIRECTORY = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class Prompt:
    id: str
    version: int
    text: str


def load_prompt(prompt_id: str) -> Prompt:
    """The prompt with this id. A malformed or unknown id raises ``KeyError``."""
    if _ID_PATTERN.fullmatch(prompt_id) is None:
        raise KeyError(prompt_id)
    path = _DIRECTORY / f"{prompt_id}.md"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise KeyError(prompt_id) from None
    return Prompt(id=prompt_id, version=int(prompt_id.rpartition(".v")[2]), text=text)


def split_sections(text: str) -> dict[str, str]:
    """Split a prompt file into the bodies of its ``## `` sections, by lowercase heading."""
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = sections.setdefault(line[3:].strip().lower(), [])
        elif current is not None:
            current.append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}
