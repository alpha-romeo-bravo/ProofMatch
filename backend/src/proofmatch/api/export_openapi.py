"""Write the API's OpenAPI document to a file.

Usage: ``python -m proofmatch.api.export_openapi <path>``. The app is built
from placeholder settings and nothing is connected, so the output depends only
on the code and is identical on every machine.
"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path

from proofmatch.api.app import create_app
from proofmatch.config.settings import Settings

__all__ = ["export_openapi", "main", "render_openapi"]

_PLACEHOLDER_SECRET = "x" * 32


def render_openapi() -> str:
    """The OpenAPI document as JSON with sorted keys and a trailing newline."""
    settings = Settings(
        _env_file=None,
        env="test",
        database_url="postgresql+asyncpg://placeholder:placeholder@localhost:5432/placeholder",
        redis_url="redis://localhost:6379/0",
        partner_sim_url="http://localhost:8100",
        session_secret=_PLACEHOLDER_SECRET,
    )
    document = create_app(settings, []).openapi()
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def export_openapi(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written with LF endings on every platform so the drift check is stable.
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_openapi())


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m proofmatch.api.export_openapi <path>", file=sys.stderr)
        return 2
    export_openapi(Path(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
