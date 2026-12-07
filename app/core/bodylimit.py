
"""
Request body size cap, enforced on the bytes actually received.

PROBLEM THIS FILE SOLVES:
Users can send excessively large HTTP request bodies to our MOM application.
Large requests can consume server resources such as memory, bandwidth and
processing capacity. Repeated oversized requests can contribute to
Denial of Service (DoS).

SOLUTION:
This middleware checks the size of incoming HTTP request bodies before
they reach the FastAPI endpoint.

It uses two checks:
1. Content-Length header: rejects requests that declare an excessive size.
2. Actual received bytes: counts the bytes received, so the limit does not
   depend only on the Content-Length header.

It returns HTTP 413 when the configured limit is exceeded.

WHY MIDDLEWARE?
FastAPI parses multipart form data before executing the endpoint.
Therefore, endpoint-level validation is too late to enforce an early
aggregate request-body limit.
"""

# Allows modern Python type annotations and forward references.
from __future__ import annotations

import json

# Awaitable: represents an asynchronous operation that can be awaited.
# Callable: represents a function.
# MutableMapping: represents a dictionary-like object that can be modified.
from collections.abc import Awaitable, Callable, MutableMapping

# Any allows values whose types are not known in advance.
from typing import Any

# Stores the request ID associated with the current request.
# We include it in error responses so errors can be traced in logs.
from app.core.logging import request_id_var

# ASGI _. Interface between server and Python app [ intercept requests and responses ]


# difference between scope and Receive and Send
# Scope   -> Tells us about the request
# Receive -> Gives us the actual incomeing msgs and data
# Send  -> sends messages back

# TYPE DEFINITIONS
# These aliases make ASGI function signatures easier to understand.

# scope contains request information:
# HTTP method, URL path, headers and connection information.

# below those are ASGI types

# this one for storing request information
# [_,Any] -> Going to store different kind of values
# this work is -> tell our middleware what request has arrived and provides its metadata
# this one doesn't receive the actual request body
# but like stores the metadata
Scope = MutableMapping[str, Any]

# receive is an asynchronous function that receives request messages.
# Request body data arrives through this function.

# Receiving request data
# writing here fuck:
# Callable   ->  A function
# []      -> takes no arguments
# Awaitable  -> its rsult can be awaited
# MutableMapping[str,Any]    -> Returns a dict like messages

# simple words -> Receive is an asynchronous function that waits for the next incoming ASGI msg
# this one lets our middleware read incoming request msg
# Receives actual incoming data
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]

# send is an asynchronous function that sends response messages.
# We use it to send HTTP status codes, headers and response bodies.

# Sending the response
# None  -> Doesn't return a meaningful value
# simple words -> is an asynchonous function that sends a message from our application to the ASGI server
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]


# ---------------------------------------------------------
# 1. READ A REQUEST HEADER
# ---------------------------------------------------------

# read the request header
def _header(scope: Scope, name: bytes) -> str | None:

    # ASGI stores HTTP headers as a list of byte pairs.
    # Example:
    # [(b"content-length", b"5000"), (b"content-type", b"application/json")]

    for k, v in scope.get("headers", []):

        # Find the requested header.
        if k == name:

            # Convert the header value from bytes to a string.
            # Latin-1 is used for decoding HTTP header bytes.
            return v.decode("latin-1")

    # Return None if the requested header does not exist.
    return None


# ---------------------------------------------------------
# 2. SEND A JSON ERROR RESPONSE
# ---------------------------------------------------------

# sends JSON error response
async def _send_json(
    send: Send,
    status: int,
    body: dict[str, Any],
    extra: list[tuple[bytes, bytes]] | None = None
) -> None:

    # Convert the Python dictionary into JSON.
    # Then encode the JSON string into bytes because ASGI sends bytes.
    raw = json.dumps(body).encode()

    # Send the HTTP response status and headers.
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            # Tell the client that the response is JSON.
            (b"content-type", b"application/json"),

            # Tell the client how many bytes the response body contains.
            (b"content-length", str(len(raw)).encode()),

            # Add optional headers, such as Connection: close.
            *(extra or [])
        ]
    })

    # Send the actual JSON response body.
    await send({
        "type": "http.response.body",
        "body": raw
    })


# ---------------------------------------------------------
# 3. BODY LIMIT MIDDLEWARE
# ---------------------------------------------------------
# this one is the main shit that work as middleware

# after sending request to endpoint POST/api/jobs
# this middleware runs for ->
# 1. limits request size
class BodyLimitMiddleware:
    """
    Middleware that limits incoming HTTP request body sizes.

    Important:
    FastAPI parses multipart request bodies before executing
    the endpoint. This middleware checks the incoming body earlier.

    It counts actual received bytes instead of trusting only
    the Content-Length header.
    """

    # -----------------------------------------------------
    # 4. INITIALIZE THE MIDDLEWARE
    # -----------------------------------------------------
    # Config the middleware
    # init the middleware and stores its configuration
    def __init__(
        self,
        app: Any,
        *,
        upload_path: str,
        upload_limit: int,
        default_limit: int = 1 << 20,
        upload_limits: dict[str, int] | None = None,
    ) -> None:

        # app is the actual FastAPI application.
        # Middleware receives requests before forwarding them to this app.
        self.app = app

        # Path of the meeting upload endpoint.
        # This endpoint needs a larger request-body limit.
        self.upload_path = upload_path

        # Maximum allowed request-body size for the upload endpoint.
        self.upload_limit = upload_limit

        # Maximum allowed request-body size for other applicable endpoints.
        #
        # 1 << 20 means 2^20 = 1,048,576 bytes (1 MiB).
        self.default_limit = default_limit
        self.upload_limits = dict(upload_limits or {})

    # -----------------------------------------------------
    # 5. PROCESS AN INCOMING REQUEST
    # -----------------------------------------------------
    # Controls the overall request flow
    # this one is the main middleware function controls entrie middleware functions
    # it's receives the request chooses the limit and checks its size , and decides whther to forward or reject it
    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send
    ) -> None:

        # ASGI also supports WebSocket connections.
        # This middleware only handles HTTP requests.
        #
        # GET, HEAD, OPTIONS and DELETE are skipped in this implementation.
        if (
            scope["type"] != "http"
            or scope["method"] in ("GET", "HEAD", "OPTIONS", "DELETE")
        ):

            # Forward the request without applying this body limit.
            await self.app(scope, receive, send)
            return

        # -------------------------------------------------
        # 6. SELECT THE APPROPRIATE BODY SIZE LIMIT
        # -------------------------------------------------

        # Meeting uploads get the larger upload limit.
        # Other applicable endpoints get the smaller default limit.
        limit = self.upload_limits.get(
            scope["path"],
            self.upload_limit if scope["path"] == self.upload_path else self.default_limit,
        )

        # -------------------------------------------------
        # 7. CHECK CONTENT-LENGTH
        # -------------------------------------------------

        # Read the Content-Length header if it exists.
        declared = _header(scope, b"content-length")

        # Prepare the error response that will be sent
        # if the request body exceeds the configured limit.
        too_big = {
            "error": {
                "code": "payload_too_large",
                "message": (
                    f"Request body exceeds "
                    f"{limit // (1 << 20) or 1} MB"
                ),

                # Include the request ID to help locate this request
                # in application logs.
                "request_id": request_id_var.get()
            }
        }

        # If Content-Length exists, contains only digits,
        # and declares more bytes than allowed:
        #
        # Reject immediately without reading the request body.
        if (
            declared is not None
            and declared.isdigit()
            and int(declared) > limit
        ):

            # Send HTTP 413 Payload Too Large.
            # Connection: close asks the connection to be closed.
            await _send_json(
                send,
                413,
                too_big,
                [(b"connection", b"close")]
            )
            return

        # -------------------------------------------------
        # 8. TRACK THE ACTUAL RECEIVED BODY SIZE
        # -------------------------------------------------

        # received: total number of body bytes received so far.
        # exceeded: whether the request crossed the size limit.
        # started: whether the middleware has sent its 413 response.
        received, exceeded, started = 0, False, False

        # -------------------------------------------------
        # 9. WRAP THE RECEIVE FUNCTION
        # -------------------------------------------------

        # This function replaces the original receive function
        # when passing the request to FastAPI.
        #
        # Every time FastAPI requests another body chunk,
        # this function checks how many bytes have arrived.
        # only one purpose of life is counting the body length
        async def limited_receive() -> MutableMapping[str, Any]:

            # These variables belong to the outer __call__ function.
            # nonlocal allows this inner function to modify them.
            nonlocal received, exceeded

            # Receive the next ASGI message from the client.
            msg = await receive()

            # http.request messages can contain request body bytes.
            if msg["type"] == "http.request":

                # Count the actual number of bytes in this chunk.
                #
                # get("body", b"") returns an empty byte string
                # if the body field is missing.
                received += len(msg.get("body", b""))

                # Check whether the total received body size
                # has crossed the configured limit.
                if received > limit:

                    # Remember that the limit has been exceeded.
                    exceeded = True

                    # Signal a disconnect to the downstream application.
                    # This attempts to stop further request-body processing.
                    return {"type": "http.disconnect"}

            # If the limit has not been exceeded,
            # pass the original message to FastAPI.
            return msg

        # -------------------------------------------------
        # 10. WRAP THE SEND FUNCTION
        # -------------------------------------------------

        # This function controls which responses are allowed
        # to reach the client.
        # which request is allowed only purpose
        async def guarded_send(
            msg: MutableMapping[str, Any]
        ) -> None:

            # Modify the started variable from the outer function.
            nonlocal started

            # If the request body exceeded the configured limit:
            if exceeded:

                # Send our custom 413 response only once.
                if not started:

                    # Remember that the error response has been sent.
                    started = True

                    await _send_json(
                        send,
                        413,
                        too_big,
                        [(b"connection", b"close")]
                    )

                # Ignore any further response messages from the application.
                # This prevents a downstream error response from being sent
                # after our 413 response.
                return

            # If the request is within the limit,
            # forward the application's response normally.
            await send(msg)

        # -------------------------------------------------
        # 11. FORWARD THE REQUEST TO FASTAPI
        # -------------------------------------------------

        # Pass our wrapped receive and send functions to the application.
        #
        # limited_receive checks incoming request body bytes.
        # guarded_send controls the response if the limit is exceeded.
        #
        # This is where the middleware hands control to FastAPI.
        await self.app(scope, limited_receive, guarded_send)
