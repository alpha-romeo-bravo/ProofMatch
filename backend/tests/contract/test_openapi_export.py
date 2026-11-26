import json
from pathlib import Path
from typing import get_args

from proofmatch.api.export_openapi import export_openapi, main
from proofmatch.application.events import RunEvent


def test_export_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    export_openapi(first)
    export_openapi(second)
    assert first.read_bytes() == second.read_bytes()

    text = first.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert "\r" not in text
    document = json.loads(text)
    assert "/v1/runs" in document["paths"]
    assert "/v1/runs/{run_id}/events" in document["paths"]
    schemas = document["components"]["schemas"]
    for variant in get_args(get_args(RunEvent)[0]):
        assert variant.__name__ in schemas
    assert list(document) == sorted(document)


def test_main_writes_the_given_path(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "openapi.json"
    assert main([str(target)]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["openapi"]
