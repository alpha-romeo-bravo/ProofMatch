"""Application factory. Wiring of concrete adapters happens in ``main``."""

from collections.abc import Sequence

from fastapi import FastAPI
from starlette.types import Lifespan

from proofmatch.api.health import build_health_router
from proofmatch.application.readiness import NamedProbe
from proofmatch.config.settings import Settings


def create_app(
    settings: Settings,
    probes: Sequence[NamedProbe],
    *,
    lifespan: Lifespan[FastAPI] | None = None,
) -> FastAPI:
    app = FastAPI(
        title="ProofMatch API",
        version="0.1.0",
        lifespan=lifespan,
        # Interactive docs are for local work only.
        docs_url=None if settings.env == "prod" else "/docs",
        redoc_url=None,
    )
    app.state.settings = settings
    app.include_router(build_health_router(probes))
    return app
