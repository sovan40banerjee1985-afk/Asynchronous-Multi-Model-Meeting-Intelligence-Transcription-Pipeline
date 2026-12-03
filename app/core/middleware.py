
"""Pure-ASGI middleware.

Avoids BaseHTTPMiddleware because it can interfere with streaming,
SSE responses, and client disconnect handling.
"""

# This is our main middleware 
# it's handles HTTP request management, security and monitoring 
# it do six things
# 1. Request ID: Generates a unique ID for EACH request so you can trace its logs and debug errors
# 2. HTTPS enforcement: Redirects HTTP rquests to HTTPS when the request comes through a trusted proxy
# 3. Security headers: Adds browser security protections, such as preventing MIME-type sniffing and clickjacking
# 4. Cache control: Adds Cache-control: no-store to API response to prevent caching
# 5. Request monitoring: Measures how long each API request takes and sends the duration to Prometheus
# 6. Access logging: Records the HTTP method, route,status code and execution time


from __future__ import annotations

import logging
import time
import uuid

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

# Prometheus metrics defined elsewhere in the application.
from app.core import metrics

# Application configuration, including HTTPS and trusted proxy settings.
from app.core.config import Settings

# ContextVar used to attach the current request ID to application logs.
from app.core.logging import request_id_var

# Functions for parsing trusted proxy networks and checking client IPs.
from app.core.proxy import is_trusted, parse_networks


# ASGI scope: request metadata such as method, path, headers and client.
Scope = MutableMapping[str, Any]

# ASGI receive: asynchronous function used to receive request messages.
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]

# ASGI send: asynchronous function used to send response messages.
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]


# Logger dedicated to HTTP access logs.
log = logging.getLogger("app.access")


# Content Security Policy: restricts which sources the browser can load.
_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'self'"
)

# Documentation endpoints are excluded from the CSP below.
# Swagger UI may require inline scripts or external CDN resources.
_DOCS_PATHS = ("/docs", "/openapi.json")


def _header(scope: Scope, name: bytes) -> str | None:
    """Find a request header by its byte-string name."""

    # ASGI represents headers as a list of (name, value) byte pairs.
    for k, v in scope.get("headers", []):
        if k == name:
            # Decode the header value using the HTTP-compatible encoding.
            return v.decode("latin-1")

    # Return None when the requested header does not exist.
    return None


class AppMiddleware:
    """Request ID, access logging, Prometheus timing,
    security headers and HTTPS enforcement.
    """

    def __init__(self, app: Any, settings: Settings) -> None:
        # The wrapped ASGI application (usually FastAPI).
        self.app = app

        # Application configuration.
        self.cfg = settings

        # Parse configured trusted proxy IP ranges once during initialization.
        self.trusted = parse_networks(settings.trusted_proxies)

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send
    ) -> None:

        # This middleware only processes HTTP requests.
        # Other ASGI protocols are passed directly to the application.
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Read an incoming request ID, if provided by the client.
        # Limit its length to 64 characters.
        rid = (_header(scope, b"x-request-id") or "")[:64]

        # Accept only non-empty IDs containing alphanumeric characters
        # and hyphens after removing hyphens.
        # Otherwise, generate a new UUID.
        rid = (
            rid
            if rid.replace("-", "").isalnum() and rid
            else uuid.uuid4().hex
        )

        # Store this request ID in the current asynchronous context.
        # The returned token allows us to restore the previous value later.
        token = request_id_var.set(rid)

        # Start measuring request processing time.
        start = time.perf_counter()

        # Default status is 500 in case the application fails
        # before sending an HTTP response.
        status = 500

        # Extract the direct client's IP address from the ASGI scope.
        peer = (scope.get("client") or (None, 0))[0]

        # Enforce HTTPS when:
        # 1. HTTPS enforcement is enabled.
        # 2. The direct client is a trusted proxy.
        # 3. The proxy says the original request used HTTP.
        # 4. The request is not a health-check endpoint.
        if (
            self.cfg.force_https
            and is_trusted(peer, self.trusted)
            and _header(scope, b"x-forwarded-proto") == "http"
            and scope["path"] not in ("/healthz", "/readyz")
        ):
            # Build a permanent redirect to HTTPS.
            host = _header(scope, b"host") or ""

            await send({
                "type": "http.response.start",
                "status": 308,
                "headers": [
                    (
                        b"location",
                        f"https://{host}{scope['path']}".encode()
                    ),
                    (b"content-length", b"0")
                ]
            })

            # Complete the empty redirect response.
            await send({
                "type": "http.response.body",
                "body": b""
            })

            # Restore the previous request ID context.
            request_id_var.reset(token)
            return

        async def send_wrapper(msg: MutableMapping[str, Any]) -> None:
            """Intercept outgoing ASGI response messages."""

            nonlocal status

            # The response-start message contains the HTTP status
            # and response headers.
            if msg["type"] == "http.response.start":

                # Save the response status for metrics and access logs.
                status = msg["status"]

                # Copy existing headers before adding our own.
                headers = list(msg.get("headers", []))

                # Add a request ID so the client can report it in support
                # requests or use it for troubleshooting.
                headers += [
                    (b"x-request-id", rid.encode()),

                    # Prevent browsers from guessing content types.
                    (b"x-content-type-options", b"nosniff"),

                    # Prevent the browser from sending referrer information.
                    (b"referrer-policy", b"no-referrer"),

                    # Prevent this response from being embedded in frames.
                    (b"x-frame-options", b"DENY"),

                    # Isolate the browsing context from other origins.
                    (b"cross-origin-opener-policy", b"same-origin"),

                    # Disable browser access to selected device capabilities.
                    (
                        b"permissions-policy",
                        b"camera=(), microphone=(), geolocation=()"
                    ),
                ]

                # Apply Content Security Policy except on documentation paths.
                if not scope["path"].startswith(_DOCS_PATHS):
                    headers.append(
                        (b"content-security-policy", _CSP.encode())
                    )

                # Prevent caching of API responses.
                if scope["path"].startswith("/api/"):
                    headers.append((b"cache-control", b"no-store"))

                # Tell browsers to use HTTPS for future requests.
                if self.cfg.force_https:
                    headers.append((
                        b"strict-transport-security",
                        b"max-age=31536000; includeSubDomains"
                    ))

                # Preserve the original response message and replace
                # its headers with the updated header list.
                msg = {**msg, "headers": headers}

            # Forward the response message to the actual ASGI server.
            await send(msg)

        try:
            # Execute the wrapped application.
            # Its response messages pass through send_wrapper.
            await self.app(scope, receive, send_wrapper)

        finally:
            # Measure elapsed time even if the application raises an error
            # or the client disconnects.
            dur = time.perf_counter() - start

            # Try to get the matched FastAPI route.
            route = scope.get("route")

            # Use the route template instead of the raw URL.
            # This prevents IDs in URLs from creating excessive metric labels.
            route_path = getattr(route, "path", None) or "unmatched"

            # Avoid recording routine health and metrics endpoints.
            if route_path not in ("/metrics", "/healthz", "/readyz"):

                # Record the HTTP request duration in Prometheus.
                metrics.HTTP_REQUEST_SECONDS.labels(
                    scope["method"],
                    route_path,
                    str(status)
                ).observe(dur)

                # Write the access log with useful request information.
                log.info(
                    "request",
                    extra={
                        "method": scope["method"],
                        "route": route_path,
                        "status": status,
                        "duration_ms": round(dur * 1000, 1)
                    }
                )

            # Restore the previous request ID context.
            # Important: prevents request context leaking into later work.
            request_id_var.reset(token)
