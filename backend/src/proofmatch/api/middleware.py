"""ASGI middleware: request ids and the last-resort error boundary.

Both are plain ASGI middleware rather than ``BaseHTTPMiddleware`` so that
streaming responses are passed through untouched.
"""

import re

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from proofmatch.api.errors import internal_error_response, problem_response
from proofmatch.observability.context import bind_request, clear_context, new_request_id

MAX_BODY_BYTES = 16 * 1024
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


class _BodyTooLarge(StarletteHTTPException):
    """Raised from ``receive`` once a streamed body passes the limit.

    It is an HTTP 413 so that a framework reading the body (FastAPI turns other
    exceptions raised there into a 400) passes it on to the problem handler.
    """

    def __init__(self) -> None:
        super().__init__(status_code=413)


class BodySizeLimitMiddleware:
    """Reject request bodies over ``max_bytes`` with ``413 payload_too_large``.

    The declared ``Content-Length`` is checked first, so an honest oversize
    request is refused without reading it. Bytes are also counted as they
    stream in, which covers chunked bodies and a lying header.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = Headers(scope=scope).get("content-length")
        if (
            declared is not None
            and declared.isascii()
            and declared.isdigit()
            and int(declared) > self.max_bytes
        ):
            await self._refuse(scope, receive, send)
            return

        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not started:
                await self._refuse(scope, receive, send)

    async def _refuse(self, scope: Scope, receive: Receive, send: Send) -> None:
        request_id = str(scope.get("state", {}).get("request_id", new_request_id()))
        response = problem_response(
            status=413,
            code="payload_too_large",
            title="The request body is too large",
            request_id=request_id,
        )
        await response(scope, receive, send)
