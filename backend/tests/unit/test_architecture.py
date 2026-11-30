import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from proofmatch.api.app import create_app
from proofmatch.config.settings import Settings

BACKEND_DIR = Path(__file__).resolve().parents[2]


def test_import_contracts_hold() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from importlinter.cli import lint_imports_command; lint_imports_command()",
        ],
        cwd=BACKEND_DIR,
        capture_output=True,
        # The checker prints non-ASCII symbols; do not depend on the console code page.
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_no_route_of_the_api_is_served_by_eval_code(make_settings: Callable[..., Settings]) -> None:
    app = create_app(make_settings(), [])

    modules = {
        getattr(route.endpoint, "__module__", "")
        for route in app.routes
        if hasattr(route, "endpoint")
    }

    assert modules
    assert not [name for name in modules if name.startswith("proofmatch_evals")]


def test_building_the_api_loads_no_eval_code() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import proofmatch.api.app; "
            "sys.exit(any(name.startswith('proofmatch_evals') for name in sys.modules))",
        ],
        cwd=BACKEND_DIR,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
