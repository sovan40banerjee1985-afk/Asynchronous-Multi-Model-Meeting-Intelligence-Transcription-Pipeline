"""Groq Chat Completions adapter for the existing minutes writer interface."""
from __future__ import annotations

import math
import logging
import random
import re
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from typing import Any

from app.domain.errors import JobError, PermanentJobError, TransientJobError

log = logging.getLogger(__name__)


_MAX_PROVIDER_ATTEMPTS = 3
_RETRY_BASE_SECONDS = 0.5
_RETRY_MAX_SECONDS = 4.0


class GroqLlm:
    """Hosted Groq adapter; schema validation remains in MinutesWriter."""

    def __init__(
        self,
        cfg: Any,
        device: str = "cpu",
        *,
        client: Any | None = None,
    ) -> None:
        del device
        self.model = cfg.groq_model
        api_key = cfg.groq_api_key.get_secret_value()
        if not api_key and client is None:
            raise PermanentJobError("Groq API key is not configured")
        if client is None:
            from groq import Groq

            client = Groq(
                api_key=api_key,
                # The Groq SDK's resource methods already append /openai/v1.
                base_url="https://api.groq.com",
                timeout=getattr(cfg, "groq_request_timeout_seconds", 120),
                # Application-level retries are bounded and avoid SDK retries
                # multiplying generation attempts.
                max_retries=0,
            )
        self.client = client

    @staticmethod
    def count_tokens(text: str) -> int:
        """Estimate tokens locally for chunking without another API request."""
        return math.ceil(len(text) / 4)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        on_token: Callable[[int], None] | None = None,
    ) -> str:
        output: list[str] = []
        reported_output_tokens: int | None = None
        for attempt in range(_MAX_PROVIDER_ATTEMPTS):
            output = []
            reported_output_tokens = None
            try:
                stream = self.client.chat.completions.create(
                    **self._request_params(
                        messages,
                        max_new_tokens=max_new_tokens,
                        stream=on_token is not None,
                    ),
                )
                if on_token is None:
                    # Useful for direct callers that do not need cooperative
                    # cancellation. The job pipeline always supplies the hook
                    # and therefore always uses streaming.
                    choices = getattr(stream, "choices", None) or []
                    message = getattr(choices[0], "message", None) if choices else None
                    text = getattr(message, "content", None)
                    if isinstance(text, str) and text:
                        output.append(text)
                else:
                    for chunk in stream:
                        usage = getattr(chunk, "usage", None)
                        completion_tokens = getattr(usage, "completion_tokens", None)
                        if isinstance(completion_tokens, int):
                            reported_output_tokens = completion_tokens

                        # This callback is also MOM's cooperative cancellation
                        # checkpoint. Run it for usage-only/empty chunks too.
                        on_token(0)
                        for choice in getattr(chunk, "choices", None) or []:
                            delta = getattr(choice, "delta", None)
                            text = getattr(delta, "content", None)
                            if isinstance(text, str) and text:
                                output.append(text)

                result = "".join(output)
                if on_token is not None:
                    on_token(
                        reported_output_tokens
                        if reported_output_tokens is not None
                        else self.count_tokens(result)
                    )
                return result
            except Exception as exc:
                retry_status, permanent_status, timeout, network = self._classify_error(exc)
                category = self._error_category(
                    retry_status, permanent_status, timeout, network
                )
                log.error(
                    "Groq request failed",
                    extra={
                        "provider": "groq",
                        "model": self.model,
                        "retry_attempt": attempt + 1,
                        "exception_class": type(exc).__name__,
                        "http_status": retry_status or permanent_status,
                        "provider_error_code": self._safe_error_code(exc),
                        "provider_error_message": self._safe_error_message(
                            retry_status or permanent_status, category
                        ),
                        "provider_request_id": self._request_id(exc),
                        "error_category": category,
                    },
                )
                if permanent_status is not None:
                    raise PermanentJobError(
                        f"Groq rejected the request (HTTP {permanent_status})"
                    ) from None
                if isinstance(exc, JobError):
                    raise

                retryable = retry_status is not None or timeout or network
                can_retry = (
                    retryable
                    and not output
                    and attempt + 1 < _MAX_PROVIDER_ATTEMPTS
                )
                if can_retry:
                    if on_token is not None:
                        on_token(0)
                    time.sleep(self._retry_delay(exc, attempt, retry_status))
                    continue
                if timeout:
                    raise TransientJobError("Groq request timed out") from None
                if network:
                    raise TransientJobError("Groq connection failed") from None
                if retry_status is not None:
                    raise TransientJobError(
                        f"Groq is temporarily unavailable (HTTP {retry_status})"
                    ) from None
                raise TransientJobError("Groq request failed") from None

        raise TransientJobError("Groq request failed")

    def _request_params(
            self,
            messages: list[dict[str, str]],
            *,
            max_new_tokens: int,
            stream: bool,
    ) -> dict[str, Any]:
        params = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": max_new_tokens,
            "stream": stream,
            "reasoning_effort": "low",
        }

        return params

    @staticmethod
    def _error_category(
        retry_status: int | None,
        permanent_status: int | None,
        timeout: bool,
        network: bool,
    ) -> str:
        if permanent_status in (401, 403):
            return "authentication"
        if permanent_status is not None:
            return "invalid_request"
        if retry_status == 429:
            return "rate_limit"
        if retry_status is not None:
            return "provider_server_error"
        if timeout:
            return "timeout"
        if network:
            return "connection_failure"
        return "unknown"

    @staticmethod
    def _safe_error_code(exc: Exception) -> str | None:
        body = getattr(exc, "body", None)
        if not isinstance(body, dict):
            response = getattr(exc, "response", None)
            body = getattr(response, "json_data", None)
        if isinstance(body, dict):
            error = body.get("error", body)
            value = error.get("code") if isinstance(error, dict) else None
        else:
            value = getattr(exc, "code", None)
        if isinstance(value, (str, int)) and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", str(value)):
            return str(value)
        return None

    @staticmethod
    def _safe_error_message(status: int | None, category: str) -> str:
        # Do not log provider-supplied prose: it can echo request content.
        if status is not None:
            return f"Groq request failed ({category}, HTTP {status})"
        return f"Groq request failed ({category})"

    @staticmethod
    def _request_id(exc: Exception) -> str | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers is None:
            return None
        value = headers.get("x-request-id") or headers.get("x-groq-request-id")
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value):
            return value
        return None

    @staticmethod
    def _retry_delay(exc: Exception, attempt: int, status: int | None) -> float:
        retry_after = GroqLlm._retry_after_seconds(exc) if status == 429 else None
        if retry_after is not None:
            # Honor provider guidance, with a finite ceiling to bound job stalls.
            return min(retry_after, 60.0)
        ceiling = min(_RETRY_BASE_SECONDS * (2 ** attempt), _RETRY_MAX_SECONDS)
        return random.uniform(ceiling / 2, ceiling)

    @staticmethod
    def _retry_after_seconds(exc: Exception) -> float | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers is None:
            return None
        retry_ms = headers.get("retry-after-ms")
        if retry_ms is not None:
            try:
                return max(0.0, float(retry_ms) / 1000.0)
            except (TypeError, ValueError):
                pass
        value = headers.get("retry-after")
        if value is None:
            return None
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            try:
                from datetime import datetime, timezone

                target = parsedate_to_datetime(str(value))
                if target.tzinfo is None:
                    target = target.replace(tzinfo=timezone.utc)
                return max(0.0, (target - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return None

    @staticmethod
    def _classify_error(
        exc: Exception,
    ) -> tuple[int | None, int | None, bool, bool]:
        status = getattr(exc, "status_code", None)
        if status is None:
            status = getattr(exc, "code", None)
        try:
            status = int(status)
        except (TypeError, ValueError):
            status = None

        if status is not None and 400 <= status < 500 and status not in (408, 429):
            return None, status, False, False
        if status in (408, 429) or (status is not None and status >= 500):
            return status, None, False, False
        timeout = (
            isinstance(exc, TimeoutError)
            or "timeout" in type(exc).__name__.lower()
        )
        network = any(
            marker in type(exc).__name__.lower()
            for marker in ("connection", "network")
        )
        return None, None, timeout, network
