"""Structured JSON logging with request/job correlation ids."""
from __future__ import annotations

# Structured logging and rquest/job tracking module
# its job is to record application events in a consistent format and attach identifiers so you can trace what happend during a particular API request or background job

# it solves three main problems:
# 1. Structured logs: Stores logs as JSON instead of unstructured text
# 2. Request correlation: Adds request_id to logs so you can trace all activity related to an HTTP request
# 3. Job correlation: Adds job_id so you can trace background processing, such as audio transcription and meeting summarization

"""Structured JSON logging with request/job correlation ids."""

# This module configures application-wide logging.
#
# Its responsibilities:
# 1. Generate structured JSON log records.
# 2. Attach request IDs to logs generated during an HTTP request.
# 3. Attach job IDs to logs generated during background processing.
# 4. Configure the application's logging level and output destination.


# Postpones evaluation of type annotations.

# ContextVar provides context-local variables.
# These variables allow different asynchronous requests to maintain
# their own request IDs and job IDs without mixing them up.
import contextvars

# Converts Python dictionaries into JSON strings.
import json

# Provides Python's built-in logging functionality.
import logging

# Provides access to standard output (terminal/container logs).
import sys

# Used to generate and format timestamps.
import time

# Any allows additional log fields to contain different data types.
from typing import Any


# ---------------------------------------------------------
# REQUEST AND JOB CORRELATION CONTEXT
# ---------------------------------------------------------

# Stores the request ID associated with the current execution context.
#
# Example:
# request_id_var.set("req-123")
#
# Logs created in that context can automatically include req-123.
#
# None means that no request ID has been assigned.
request_id_var: contextvars.ContextVar[str | None] = (
    contextvars.ContextVar("request_id", default=None)
)


# Stores the job ID associated with the current execution context.
#
# Useful when background workers process MOM jobs such as:
# - Audio transcription
# - Speaker diarization
# - Meeting summarization
#
# Logs generated in that context can automatically include the job ID.

# Stores the ID of the current HTTP request in its execution context

# Problem it solves:
# Imagine 100 users send requests to our MOM API simutaneously
# we need to distinguish which log msgs belong to which request
job_id_var: contextvars.ContextVar[str | None] = (
    contextvars.ContextVar("job_id", default=None)
)


# ---------------------------------------------------------
# RESERVED LOG RECORD FIELDS
# ---------------------------------------------------------

# Python's LogRecord already contains standard attributes such as:
# name, levelname, pathname, filename, lineno, created and message.
#
# We collect those standard field names so that custom logging fields
# do not accidentally overwrite important standard log information.
#
# "message" and "asctime" are included explicitly because they are
# commonly generated or used by logging formatters.

# Collects standard logging record field names
# Problem it solves:
# our formatter also supports custom fields through extra
# we don't want custom fields to accidentally overwrite standard logging information
_RESERVED = (
    set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)
    | {"message", "asctime"}
)


# ---------------------------------------------------------
# CUSTOM JSON FORMATTER
# ---------------------------------------------------------

# Inherits from logging.Formatter.
#
# Its responsibility is to convert a Python LogRecord into
# a structured JSON string.
#
# Instead of producing plain text logs, it creates JSON objects
# that log-management tools can parse and search.

# Converts Python logging records into JSON strings
# problem it solves:
# Plain-text log are harder for monitoring systems to parse and filter consistently
class JsonFormatter(logging.Formatter):

    # this for store the service name
    def __init__(self, service: str) -> None:

        # Initialize the parent logging.Formatter class.
        super().__init__()

        # Store the service name.
        # This identifies which application/service generated the log.
        self.service = service

    # convert a LogRecord into a JSON string
    def format(self, record: logging.LogRecord) -> str:
        """
        Convert a LogRecord into a JSON string.

        Args:
            record:
                The logging event containing information such as
                the message, severity level, logger name and timestamp.

        Returns:
            A JSON-formatted string.
        """

        # Build the base JSON document.
        #
        # record.created contains the timestamp when the log was created.
        #
        # time.gmtime() converts it into UTC time.
        #
        # strftime() formats the date and time.
        #
        # record.msecs adds milliseconds.
        #
        # The trailing Z indicates UTC time.
        doc: dict[str, Any] = {
            "ts": (
                time.strftime(
                    "%Y-%m-%dT%H:%M:%S",
                    time.gmtime(record.created)
                )
                + f".{int(record.msecs):03d}Z"
            ),

            # Log severity, such as DEBUG, INFO, WARNING, ERROR or CRITICAL.
            "level": record.levelname,

            # Name of the logger that generated the event.
            "logger": record.name,

            # Actual log message.
            # getMessage() also applies formatting to logging arguments.
            "msg": record.getMessage(),

            # Identifies the service that generated this log.
            "service": self.service,
        }

        # Retrieve the request ID from the current execution context.
        #
        # If a request ID exists, attach it to the JSON document.
        # This allows us to find all logs associated with one API request.
        if (rid := request_id_var.get()) is not None:
            doc["request_id"] = rid

        # Retrieve the job ID from the current execution context.
        #
        # If a job ID exists, attach it to the JSON document.
        # This allows us to trace logs associated with one background job.
        if (jid := job_id_var.get()) is not None:
            doc["job_id"] = jid

        # Include additional custom fields supplied through logging's
        # "extra" argument.
        #
        # Example:
        # log.info("Job completed", extra={"duration": 30})
        #
        # This adds "duration": 30 to the JSON document.
        for k, v in record.__dict__.items():

            # Do not copy standard LogRecord attributes again.
            #
            # Do not include private fields beginning with "_".
            if k not in _RESERVED and not k.startswith("_"):
                doc[k] = v

        # If the log contains exception information, include its traceback.
        #
        # exc_info is normally populated when using:
        # log.exception("Something failed")
        #
        # formatException() converts the exception information
        # into a readable traceback string.
        if record.exc_info:
            doc["exc"] = self.formatException(record.exc_info)

        # Convert the Python dictionary into a JSON string.
        #
        # default=str handles objects that the JSON encoder cannot
        # serialize directly by converting them into strings.
        return json.dumps(doc, default=str)


# ---------------------------------------------------------
# APPLICATION LOGGING CONFIGURATION
# ---------------------------------------------------------

# Configures the root logger for the entire application.
#
# level:
#   Minimum severity level to record.
#   Example: "INFO", "DEBUG", "WARNING".
#
# as_json:
#   True  -> use the custom JSON formatter.
#   False -> use a conventional human-readable text formatter.
#
# service:
#   Name of the application/service included in JSON logs.

# Configures the application's logging system
# problem it solves:
# Without centralized config, different modules may use different logging formats,lvels and output destinations
# this one do 5 operations
def setup_logging(level: str, as_json: bool, service: str) -> None:
    root = logging.getLogger()

    formatter = (
        JsonFormatter(service)
        if as_json
        else logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s"
        )
    )

    for handler in root.handlers:
        handler.setFormatter(formatter)

    root.setLevel(level.upper())