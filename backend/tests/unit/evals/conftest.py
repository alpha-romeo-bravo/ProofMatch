"""No eval unit test may read a developer's settings file or build a real model provider."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _no_settings_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Point the settings at a file that does not exist, so ``Settings()`` reads nothing."""
    missing: Path = tmp_path_factory.getbasetemp() / "no-such-settings.env"
    monkeypatch.setenv("PROOFMATCH_ENV_FILE", str(missing))
