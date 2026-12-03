"""Application errors and one place that turns every error into the same JSON shape."""
from __future__ import annotations

# central error-handling module
# its job is to take errors from diff parts to the application and return them to the client in a consistent JSON format with the corrct HTTP status code

"""Application errors and one place that turns every error into the same JSON shape."""

# This module centralizes error handling for the FastAPI application.
# Its responsibility is to convert errors from different parts of the
# application into consistent JSON responses with appropriate HTTP status codes.


# Postpones evaluation of type annotations.

# Here we have three things
# 1. AppError and its subclasses
# 2. _body() Defines the common JSON structure for error response
# 3. install_error_handlers() <- Registers multiple error handlers with FastAPI



# contextlib provides utilities for handling context managers.
# Here, suppress() allows us to ignore ImportError if Sentry is not installed.
import contextlib

# Used to record unexpected errors and their tracebacks.
import logging

# Any allows a variable to accept different Python data types.
from typing import Any

# FastAPI: the main application class.
# Request: represents the incoming HTTP request.
from fastapi import FastAPI, Request

# Raised automatically by FastAPI when request validation fails.
# For example, when a request field has the wrong data type.
from fastapi.exceptions import RequestValidationError

# JSONResponse creates an HTTP response containing JSON data.
from fastapi.responses import JSONResponse

# Starlette's base HTTP exception.
# We use this to handle standard HTTP errors raised by FastAPI/Starlette.
from starlette.exceptions import HTTPException as StarletteHTTPException

# Context variable containing the ID of the current request.
# This helps connect an API error response with its corresponding server log.
from app.core.logging import request_id_var


# Create a logger for this module.
# __name__ identifies the current Python module.
log = logging.getLogger(__name__)


# ---------------------------------------------------------
# BASE APPLICATION EXCEPTION
# ---------------------------------------------------------

# Parent class for all custom application errors.
#
# Instead of creating a separate exception handler for every error,
# all custom exceptions inherit from AppError.
#
# This allows one global handler to process all custom application errors.
class AppError(Exception):

    # Default HTTP status code.
    # Used when a subclass does not define its own status code.
    status_code = 400

    # Default machine-readable error identifier.
    code = "bad_request"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        headers: dict[str, str] | None = None,
        details: Any = None
    ) -> None:

        # Initialize the parent Exception class.
        # This makes the message available through normal exception behavior.
        super().__init__(message)

        # Store the human-readable error message.
        self.message = message

        # Use a custom error code if supplied.
        # Otherwise, use the code defined by the current exception class.
        self.code = code or self.code

        # Store additional HTTP response headers.
        # If no headers are supplied, use an empty dictionary.
        self.headers = headers or {}

        # Store optional additional information about the error.
        self.details = details


# ---------------------------------------------------------
# AUTHENTICATION AND AUTHORIZATION ERRORS
# ---------------------------------------------------------

# Raised when a user is not authenticated.
# HTTP 401 means valid authentication credentials are missing or invalid.
class Unauthorized(AppError):

    status_code, code = 401, "unauthorized"

    def __init__(self, message: str = "Not authenticated") -> None:

        # Add the WWW-Authenticate header.
        # It tells the client that Bearer authentication is expected.
        super().__init__(
            message,
            headers={"WWW-Authenticate": "Bearer"}
        )


# Raised when a user is authenticated but does not have permission
# to access a particular resource or perform an operation.
# HTTP 403 means access is forbidden.
class Forbidden(AppError):
    status_code, code = 403, "forbidden"


# ---------------------------------------------------------
# RESOURCE ERRORS
# ---------------------------------------------------------

# Raised when the requested resource does not exist.
# Example: requesting a MOM job ID that cannot be found.
class NotFound(AppError):
    status_code, code = 404, "not_found"


# Raised when a request conflicts with the current application state.
# Example: attempting to create a resource that already exists.
class Conflict(AppError):
    status_code, code = 409, "conflict"


# Raised when a resource previously existed but is no longer available.
class Gone(AppError):
    status_code, code = 410, "gone"


# ---------------------------------------------------------
# UPLOAD AND REQUEST ERRORS
# ---------------------------------------------------------

# Raised when the request body or uploaded file exceeds the allowed size.
class PayloadTooLarge(AppError):
    status_code, code = 413, "payload_too_large"


# Raised when the client uploads an unsupported media type.
# Example: uploading an unsupported audio format.
class UnsupportedMedia(AppError):
    status_code, code = 415, "unsupported_media"


# Raised when the supplied data cannot be processed.
# HTTP 422 represents an unprocessable request.
class Unprocessable(AppError):
    status_code, code = 422, "validation_error"


# Raised when a required user consent has not been provided.
class ConsentRequired(AppError):
    status_code, code = 422, "consent_required"


# ---------------------------------------------------------
# RATE LIMITING AND QUOTA ERRORS
# ---------------------------------------------------------

# Raised when a user sends requests faster than the allowed rate.
class RateLimited(AppError):

    status_code, code = 429, "rate_limited"

    def __init__(self, retry_after: int) -> None:

        # Tell the client how long to wait before retrying.
        #
        # max(1, retry_after) ensures that the retry interval
        # is never smaller than one second.
        #
        # HTTP Retry-After header expects a string value.
        super().__init__(
            "Too many requests",
            headers={"Retry-After": str(max(1, retry_after))}
        )


# Raised when an uploaded file fails an integrity check.
# For example, the received file size or checksum does not match
# what the application expects.
class UploadIntegrityError(AppError):
    status_code, code = 422, "upload_integrity"


# Raised when the same upload operation is already being processed.
class RequestInProgress(AppError):

    status_code, code = 409, "request_in_progress"

    def __init__(self) -> None:

        # Tell the client to retry shortly using the same Idempotency-Key.
        #
        # This helps prevent duplicate upload operations when a previous
        # request is still being processed.
        super().__init__(
            "This upload is still being processed. Retry shortly with the same Idempotency-Key.",
            headers={"Retry-After": "5"}
        )


# Raised when an idempotency key is reused incorrectly.
# For example, the same key is submitted with a different request payload.
class IdempotencyKeyReused(AppError):
    status_code, code = 422, "idempotency_key_reused"


# Raised when the user exceeds an allowed quota.
# Example: exceeding the daily upload allowance.
class QuotaExceeded(AppError):
    status_code, code = 429, "quota_exceeded"


# Raised when a user has reached the maximum number of active jobs.
class TooManyActiveJobs(AppError):
    status_code, code = 429, "too_many_active_jobs"


# ---------------------------------------------------------
# DATA AND SERVICE ERRORS
# ---------------------------------------------------------

# Raised when stored data cannot be made available.
# In this implementation, its error code specifically identifies
# a decryption failure.
class DataUnavailable(AppError):
    status_code, code = 500, "decryption_failed"


# Raised when a required external or internal service is unavailable.
# Example: a required database or Redis service cannot be reached.
class ServiceUnavailable(AppError):
    status_code, code = 503, "unavailable"


# ---------------------------------------------------------
# STANDARD ERROR RESPONSE BUILDER
# ---------------------------------------------------------

# This helper creates the common JSON structure used by all handlers.
#
# code: machine-readable error identifier.
# message: human-readable explanation.
# details: optional extra information about the error.
#
# Returning one common structure makes frontend error handling easier.
# JSON response builder -> Maintains a consistent error structure
def _body(
    code: str,
    message: str,
    details: Any = None
) -> dict[str, Any]:

    # Create the main error object.
    #
    # request_id_var.get() retrieves the request ID associated
    # with the current request, assuming the request context was set.
    err: dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": request_id_var.get()
    }

    # Include additional details only when they were supplied.
    if details is not None:
        err["details"] = details

    # Wrap everything inside an "error" object.
    # This is the common response structure returned to the client.
    return {"error": err}


# ---------------------------------------------------------
# GLOBAL FASTAPI EXCEPTION HANDLER REGISTRATION
# ---------------------------------------------------------

# Registers centralized exception handlers on the FastAPI application.
#
# This function must be called when creating/configuring the app.
# Otherwise, these handlers will not be registered.

# handler registration  -> Connects errors to HTTP responses
def install_error_handlers(app: FastAPI) -> None:

    # HANDLER 1: Custom application exceptions.
    #
    # Handles AppError and its subclasses:
    # Unauthorized, Forbidden, NotFound, RateLimited, etc.
    #
    # FastAPI automatically invokes this handler when one of these
    # exceptions is raised during request processing.

    # Custom application errors
    # Handles all exceptions that inherit from our custom AppError class
    @app.exception_handler(AppError)
    async def _app_error(
        _: Request,
        exc: AppError
    ) -> JSONResponse:

        # Build the standard JSON body using the exception information.
        #
        # Preserve the exception's HTTP status code and custom headers.
        return JSONResponse(
            _body(exc.code, exc.message, exc.details),
            status_code=exc.status_code,
            headers=exc.headers
        )

    # HANDLER 2: FastAPI request validation errors.
    #
    # Handles RequestValidationError raised when request data
    # does not satisfy FastAPI/Pydantic validation rules.
    #
    # Example:
    # An endpoint expects an integer but the client sends a string
    # that cannot be converted into an integer.
    @app.exception_handler(RequestValidationError)
    async def _validation(
        _: Request,
        exc: RequestValidationError
    ) -> JSONResponse:

        # Convert Pydantic/FastAPI validation errors into a simpler format.
        #
        # e["loc"] contains the location of the invalid field.
        # [1:] removes the first location element, commonly "body",
        # "query" or "path".
        #
        # ".".join() converts the remaining location into a readable path.
        #
        # e["msg"] contains the validation error message.
        details = [
            {
                "field": ".".join(str(p) for p in e["loc"][1:]),
                "problem": e["msg"]
            }
            for e in exc.errors()
        ]

        # Return HTTP 422 with the common JSON error structure.
        return JSONResponse(
            _body("validation_error", "Invalid request", details),
            status_code=422
        )

    # HANDLER 3: Standard HTTP exceptions.
    #
    # Handles Starlette/FastAPI HTTP exceptions.
    #
    # Example:
    # raise HTTPException(status_code=404, detail="Job not found")
    @app.exception_handler(StarletteHTTPException)
    async def _http(
        _: Request,
        exc: StarletteHTTPException
    ) -> JSONResponse:

        # Convert the standard HTTP exception into the application's
        # common JSON response format.
        #
        # Preserve its original HTTP status code.
        # getattr() retrieves custom headers if present;
        # otherwise it returns None.
        return JSONResponse(
            _body("http_error", str(exc.detail)),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None)
        )

    # HANDLER 4: Unexpected exceptions.
    #
    # Catches ordinary unhandled exceptions that reach this handler
    # and are not handled by more specific exception handlers.
    #
    # Example:
    # ZeroDivisionError, unexpected programming errors, etc.
    @app.exception_handler(Exception)
    async def _unhandled(
        _: Request,
        exc: Exception
    ) -> JSONResponse:

        # Record the exception and traceback in application logs.
        # The logging context is expected to include the request ID.
        log.exception("unhandled error")

        # Sentry is optional.
        #
        # contextlib.suppress(ImportError) means that if sentry_sdk
        # is not installed, the import failure is ignored.
        with contextlib.suppress(ImportError):

            # Import Sentry only when needed.
            import sentry_sdk

            # Report the original exception to Sentry for monitoring.
            sentry_sdk.capture_exception(exc)

        # Return a generic error message.
        #
        # Do not expose internal stack traces, database details,
        # filesystem paths or other implementation information
        # to the API client.
        return JSONResponse(
            _body("internal_error", "Something went wrong on our side"),
            status_code=500
        )
