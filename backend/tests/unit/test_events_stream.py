"""Resume-point parsing and the documented shape of the event stream route."""

from collections.abc import Callable
from typing import Any

import pytest

from proofmatch.api.app import create_app
from proofmatch.api.events_stream import parse_resume_point
from proofmatch.config.settings import Settings


@pytest.mark.parametrize(
    ("header", "query", "expected"),
    [
        (None, None, 0),
        ("7", None, 7),
        (None, "4", 4),
        ("7", "4", 7),
        ("0", "4", 0),
        (" 12 ", None, 12),
        ("abc", None, 0),
        ("abc", "4", 0),
        ("-5", None, 0),
        (None, "-5", 0),
        ("", None, 0),
        ("1.5", None, 0),
        ("+3", None, 0),
        ("1e3", None, 0),
        ("١٢", None, 0),
        ("2147483647", None, 2147483647),
        ("2147483648", None, 0),
        ("99999999999999999999999999", None, 0),
    ],
)
def test_parse_resume_point(header: str | None, query: str | None, expected: int) -> None:
    assert parse_resume_point(header, query) == expected


def _document(make_settings: Callable[..., Settings]) -> dict[str, Any]:
    document: dict[str, Any] = create_app(make_settings(), []).openapi()
    return document


def test_openapi_documents_events_as_a_stream_of_run_events(
    make_settings: Callable[..., Settings],
) -> None:
    document = _document(make_settings)
    operation = document["paths"]["/v1/runs/{run_id}/events"]["get"]
    content = operation["responses"]["200"]["content"]
    assert set(content) == {"text/event-stream"}
    data = content["text/event-stream"]["itemSchema"]["properties"]["data"]
    assert data["contentMediaType"] == "application/json"
    assert data["contentSchema"] == {"$ref": "#/components/schemas/RunEvent"}
    assert operation["responses"]["404"]["content"]["application/problem+json"]["schema"] == {
        "$ref": "#/components/schemas/ProblemDetails"
    }


def test_openapi_has_one_run_event_schema_and_no_duplicates(
    make_settings: Callable[..., Settings],
) -> None:
    schemas = _document(make_settings)["components"]["schemas"]
    assert "RunEvent" in schemas
    assert [name for name in schemas if name.startswith("RunEvent")] == ["RunEvent"]
