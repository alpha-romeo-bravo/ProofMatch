"""ASGI middleware: request ids and the last-resort error boundary.

Both are plain ASGI middleware rather than ``BaseHTTPMiddleware`` so that
streaming responses are passed through untouched.
"""

import re

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from proofmatch.api.errors import internal_error_response
from proofmatch.observability.context import bind_request, clear_context, new_request_id

REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{8,64}")

_log = structlog.get_logger(__name__)


class RequestIdMiddleware:
    """Accept a well-formed ``X-Request-ID`` or issue a new one.

    The id is bound to the logging context, stored on ``request.state`` and
    returned on every response. A supplied value that does not match the
    pattern is dropped without being logged.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        supplied = Headers(scope=scope).get(REQUEST_ID_HEADER)
        if supplied is not None and REQUEST_ID_PATTERN.fullmatch(supplied):
            request_id = supplied
        else:
            request_id = new_request_id()
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        bind_request(request_id)
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            clear_context()


class UnhandledErrorMiddleware:
    """Turn any unexpected exception into one log line and a problem response.

    Sits inside ``RequestIdMiddleware`` so the response carries the request id.
    The exception is not re-raised: the server would log it a second time.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except ClientDisconnect:
            return
        except Exception:
            _log.error("http.request.failed", exc_info=True, status=500, response_started=started)
            if not started:
                request_id = str(scope.get("state", {}).get("request_id", new_request_id()))
                response = internal_error_response(request_id)
                await response(scope, receive, tracking_send)
