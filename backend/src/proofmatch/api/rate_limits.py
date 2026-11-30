"""Rate limits on the routes that start work, as dependencies of those routes.

A request is counted against its session and against its client address, each with its own
limit. The address is the one the connection came from: a forwarded-for header is never
believed, because nothing here says which proxy may set it. The subject strings below are
handed to the limiter as they are; adapters hash them before they reach a store or a log.
"""

import structlog
from fastapi import Depends, Request

from proofmatch.api.errors import AppError, ProblemDetails
from proofmatch.api.session import CurrentSession
from proofmatch.application.ports import RateLimiter
from proofmatch.application.rate_limits import RateRule
from proofmatch.config.settings import Settings

__all__ = [
    "RATE_LIMITED",
    "LimitQuestions",
    "LimitRuns",
    "rate_rules",
]

_log = structlog.get_logger(__name__)

RATE_LIMITED: dict[int | str, dict[str, object]] = {
    429: {
        "model": ProblemDetails,
        "description": "Too many requests; wait the number of seconds in Retry-After",
    },
}


def rate_rules(settings: Settings) -> dict[str, RateRule]:
    """The rule of every scope, from the settings."""
    return {
        scope: RateRule(limit=limit, window_s=settings.rate_window_s)
        for scope, limit in settings.rate_limits().items()
    }


async def _enforce(request: Request, session: CurrentSession, kind: str) -> None:
    limiter: RateLimiter = request.app.state.rate_limiter
    # Behind the web app's proxy this is the proxy's address for every visitor, so the
    # per-address limit then acts as one ceiling shared by all of them.
    address = request.client.host if request.client else "unknown"
    for scope, subject in (
        (f"{kind}.session", f"session:{session}"),
        (f"{kind}.ip", f"ip:{address}"),
    ):
        decision = await limiter.hit(scope, subject)
        if not decision.allowed:
            _log.info("rate_limit.refused", scope=scope, retry_after_s=decision.retry_after_s)
            raise AppError(
                "rate_limited",
                429,
                "Too many requests",
                retryable=True,
                headers={"Retry-After": str(decision.retry_after_s)},
            )


async def _limit_runs(request: Request, session: CurrentSession) -> None:
    await _enforce(request, session, "run")


async def _limit_questions(request: Request, session: CurrentSession) -> None:
    await _enforce(request, session, "question")


#: Counts a request that starts a run: a new message, or answers that start one again.
LimitRuns = Depends(_limit_runs)
#: Counts a question about a run.
LimitQuestions = Depends(_limit_questions)
