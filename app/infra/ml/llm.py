from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from typing import Any

from app.domain.errors import JobError, PermanentJobError, TransientJobError


_MAX_PROVIDER_ATTEMPTS = 3
_RETRY_BASE_SECONDS = 0.5
_RETRY_MAX_SECONDS = 4.0


class Llm:
    """Hosted Gemini adapter for the existing minutes writer interface."""

    def __init__(
        self,
        cfg: Any,
        device: str = "cpu",
        *,
        client: Any | None = None,
    ) -> None:
        del device  # The hosted model does not use the worker's CPU/GPU.
        self.model = cfg.gemini_model
        api_key = cfg.gemini_api_key.get_secret_value()
        if not api_key and client is None:
            raise PermanentJobError("Gemini API key is not configured")

        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=getattr(cfg, "gemini_request_timeout_ms", 120_000),
                ),
            )
        self.client = client

    @staticmethod
    def count_tokens(text: str) -> int:
        """Estimate tokens locally for chunking without extra API requests."""
        return math.ceil(len(text) / 4)

    @staticmethod
    def _contents(messages: list[dict[str, str]]) -> tuple[str | None, list[dict[str, Any]]]:
        system = [m["content"] for m in messages if m["role"] == "system"]
        contents = [
            {
                "role": "model" if message["role"] == "assistant" else "user",
                "parts": [{"text": message["content"]}],
            }
            for message in messages
            if message["role"] != "system"
        ]
        return "\n\n".join(system) or None, contents

    @staticmethod
    def _chunk_text(chunk: Any) -> str:
        # The SDK's convenience `text` property can raise ValueError when a
        # chunk contains non-text parts. Extract text parts directly instead.
        try:
            text = getattr(chunk, "text", None)
        except ValueError:
            text = None
        if isinstance(text, str):
            return text

        candidates = getattr(chunk, "candidates", None) or []
        pieces = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str):
                    pieces.append(part_text)
        return "".join(pieces)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        on_token: Callable[[int], None] | None = None,
    ) -> str:
        system_instruction, contents = self._contents(messages)
        output: list[str] = []
        reported_output_tokens: int | None = None
        config: dict[str, Any] = {
            "max_output_tokens": max_new_tokens,
            # Gemini 3.8 Flash defaults to medium thinking. Low leaves more of
            # the existing output-token budget for the requested minutes JSON.
            "thinking_config": {"thinking_level": "low"},
        }
        if system_instruction:
            config["system_instruction"] = system_instruction

        for attempt in range(_MAX_PROVIDER_ATTEMPTS):
            # A new request gets a fresh stream/output buffer. Once any text has
            # arrived, never silently issue a duplicate generation request.
            output = []
            reported_output_tokens = None
            try:
                stream = self.client.models.generate_content_stream(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                for chunk in stream:
                    usage = getattr(chunk, "usage_metadata", None)
                    candidate_tokens = getattr(usage, "candidates_token_count", None)
                    if isinstance(candidate_tokens, int):
                        # Stream chunks report cumulative usage; keep the latest.
                        reported_output_tokens = candidate_tokens

                    text = self._chunk_text(chunk)
                    if on_token is not None:
                        on_token(0)
                    if not text:
                        continue
                    output.append(text)
                if on_token is not None:
                    # Report usage once the SDK gives its final metadata (or use a
                    # local estimate if it omits it).
                    on_token(
                        reported_output_tokens
                        if reported_output_tokens is not None
                        else self.count_tokens("".join(output))
                    )
                return "".join(output)
            except Exception as exc:
                retry_status, permanent_status, timeout = self._classify_error(exc)

                # Invalid credentials, inaccessible models, and malformed
                # requests are permanent. Never include SDK error bodies.
                if permanent_status is not None:
                    raise PermanentJobError(
                        f"Gemini rejected the request (HTTP {permanent_status})"
                    ) from None

                if isinstance(exc, JobError):
                    raise

                retryable = retry_status is not None or timeout
                # Do not repeat a paid generation after the provider has already
                # yielded content. The outer job retry can resume from transcript.
                can_retry = (
                    retryable
                    and not output
                    and attempt + 1 < _MAX_PROVIDER_ATTEMPTS
                )
                if can_retry:
                    if on_token is not None:
                        on_token(0)
                    ceiling = min(
                        _RETRY_BASE_SECONDS * (2 ** attempt),
                        _RETRY_MAX_SECONDS,
                    )
                    time.sleep(random.uniform(ceiling / 2, ceiling))
                    continue

                if timeout:
                    raise TransientJobError("Gemini request timed out") from None
                if retry_status is not None:
                    raise TransientJobError(
                        f"Gemini is temporarily unavailable (HTTP {retry_status})"
                    ) from None

                # Keep provider error bodies and request details out of logs.
                raise TransientJobError("Gemini request failed") from None

        # The loop always returns or raises; this guard protects future edits.
        raise TransientJobError("Gemini request failed")

    @staticmethod
    def _classify_error(exc: Exception) -> tuple[int | None, int | None, bool]:
        status = getattr(exc, "code", None)
        if status is None:
            status = getattr(exc, "status_code", None)
        try:
            status = int(status)
        except (TypeError, ValueError):
            status = None

        if status is not None and 400 <= status < 500 and status not in (408, 429):
            return None, status, False
        if status in (408, 429) or (status is not None and status >= 500):
            return status, None, False
        timeout = (
            isinstance(exc, TimeoutError)
            or "timeout" in type(exc).__name__.lower()
        )
        return None, None, timeout
