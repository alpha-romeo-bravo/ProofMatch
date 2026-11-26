"""OpenAPI additions that FastAPI cannot derive from route signatures.

Server-sent events carry a union of payload models. Registering the union and
its variants as named components keeps generated clients typed, and lets any
route reference ``#/components/schemas/RunEvent`` without declaring the schema
a second time.
"""

from typing import Any

from fastapi import FastAPI
from pydantic import TypeAdapter

from proofmatch.application.events import RunEvent

COMPONENT_REF_TEMPLATE = "#/components/schemas/{model}"


def run_event_component_schemas() -> dict[str, Any]:
    """JSON schemas for ``RunEvent`` and every model it references, by name."""
    schema: dict[str, Any] = TypeAdapter(RunEvent).json_schema(
        mode="serialization", ref_template=COMPONENT_REF_TEMPLATE
    )
    components: dict[str, Any] = dict(schema.pop("$defs", {}))
    components["RunEvent"] = schema
    return components


def register_run_event_schemas(app: FastAPI) -> None:
    """Add the run event schemas to the generated OpenAPI document.

    Names already produced by FastAPI win, so a route that declares one of
    these models itself does not conflict.
    """
    generate = app.openapi

    def openapi_with_events() -> dict[str, Any]:
        document = generate()
        schemas: dict[str, Any] = document.setdefault("components", {}).setdefault("schemas", {})
        for name, schema in run_event_component_schemas().items():
            schemas.setdefault(name, schema)
        return document

    app.openapi = openapi_with_events  # type: ignore[method-assign]
