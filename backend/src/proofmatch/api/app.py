"""Application factory. Wiring of concrete adapters happens in ``main``."""

from collections.abc import Sequence

from fastapi import FastAPI
from starlette.types import Lifespan

from proofmatch import __version__
from proofmatch.api.answers import build_answers_router
from proofmatch.api.errors import install_error_handlers
from proofmatch.api.events_stream import build_events_router
from proofmatch.api.evidence import build_evidence_router
from proofmatch.api.health import build_health_router
from proofmatch.api.middleware import (
    BodySizeLimitMiddleware,
    RequestIdMiddleware,
    UnhandledErrorMiddleware,
)
from proofmatch.api.openapi import register_run_event_schemas
from proofmatch.api.questions import build_questions_router
from proofmatch.api.rate_limits import rate_rules
from proofmatch.api.runs import build_runs_router
from proofmatch.application.ports import RateLimiter
from proofmatch.application.rate_limits import InProcessRateLimiter
from proofmatch.application.readiness import NamedProbe
from proofmatch.config.settings import Settings


def create_app(
    settings: Settings,
    probes: Sequence[NamedProbe],
    *,
    lifespan: Lifespan[FastAPI] | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    """Build the API. Logging is configured by the caller (see ``main``).

    Without a ``rate_limiter`` the limits are kept in this process.
    """
    app = FastAPI(
        title="ProofMatch API",
        version=__version__,
        lifespan=lifespan,
        # Interactive docs are for local work only.
        docs_url=None if settings.env == "prod" else "/docs",
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.rate_limiter = rate_limiter or InProcessRateLimiter(rate_rules(settings))
    install_error_handlers(app)
    # The last middleware added is the outermost: ids first, then the error
    # boundary, then the body limit closest to the routes.
    app.add_middleware(BodySizeLimitMiddleware)
    app.add_middleware(UnhandledErrorMiddleware)
    app.add_middleware(RequestIdMiddleware)
    app.include_router(build_health_router(probes))
    app.include_router(build_runs_router())
    app.include_router(build_answers_router())
    app.include_router(build_events_router())
    app.include_router(build_evidence_router())
    app.include_router(build_questions_router())
    register_run_event_schemas(app)
    return app
