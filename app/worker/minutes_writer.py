"""
is responsibility is to convert a meeting transcript into structured meeting minutes using an LLM , while handling long transcripts , token limits , invalid JSON , generation failures

The design uses a multi-stage summarization strategy:
1. Short transcript → generate minutes directly.
2. Long transcript → split into chunks.
3. Summarize each chunk while carrying previous context.
4. Merge summaries if they are still too long.
5. Generate final structured JSON.
6. Validate the JSON.
7. If validation fails, give the LLM one repair attempt.
"""
from __future__ import annotations

"""Turns a transcript into validated structured minutes using an LLM.

Long transcripts:
- Split at speaker-turn boundaries with overlapping context.
- Summarize each part while carrying earlier notes.
- Merge hierarchically if notes are still too long.
- Generate final JSON and validate it.
- Allow one repair attempt if validation fails.
"""

import logging

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from app.domain.chunking import chunk_lines

from app.domain.errors import (
    MinutesValidationError,
    PermanentJobError,
)

from app.domain.minutes import (
    Minutes,
    build_chunk_prompt,
    build_final_prompt,
    build_merge_prompt,
    build_repair_prompt,
    parse_minutes_json,
)

log = logging.getLogger(__name__)

# Type alias for a list of chat messages.
# Each message contains string keys and string values.
Messages = list[dict[str, str]]


class LlmPort(Protocol):

    # Count the tokens in a text string.
    def count_tokens(self, text: str) -> int: ...

    # Generate text from chat messages.
    # on_token receives zero for streaming cancellation checkpoints and the
    # final provider-reported token count or a local estimate. It may raise.
    def generate(
        self,
        messages: Messages,
        *,
        max_new_tokens: int,
        on_token: Callable[[int], None] | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class WriterConfig:

    # If transcript exceeds this token count, use chunk summarization.
    long_tokens: int = 6000

    # Maximum target size for each transcript chunk.
    chunk_tokens: int = 3500

    # Context overlap between consecutive transcript chunks.
    overlap_tokens: int = 300

    # Maximum amount of previous summary context to carry forward.
    context_chars: int = 2400

    # Maximum tokens generated for final minutes.
    max_new: int = 1800

    # Maximum tokens generated for each chunk summary or merge.
    chunk_max_new: int = 700

    # Maximum number of hierarchical merge rounds.
    max_merge_rounds: int = 3


@dataclass
class Hooks:

    # Reports progress through the minutes-generation stage.
    # Progress is represented as a fraction between 0 and 1.
    progress: Callable[[float, str], None] = (
        lambda _p, _l: None
    )

    # Called during token generation; zero is a cancellation checkpoint and a
    # positive value reports generated tokens after a completed response.
    # May raise an exception to request cancellation or timeout.
    on_token: Callable[[int], None] | None = None

    # Called when validation is repaired or permanently fails.
    on_invalid: Callable[[str], None] = (
        lambda _outcome: None
    )

    # Records generation type and elapsed time.
    on_generate: Callable[[str, float], None] = (
        lambda _kind, _secs: None
    )


class MinutesWriter:

    def __init__(
        self,
        llm: LlmPort,
        cfg: WriterConfig,
        hooks: Hooks | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:

        # Import time only when this class is initialized.
        import time

        # Store the LLM interface, configuration and callbacks.
        self.llm = llm
        self.cfg = cfg
        self.hooks = hooks or Hooks()

        # Use an injected clock for testing, or monotonic time by default.
        self._clock = clock or time.monotonic

    def _gen(
        self,
        kind: str,
        messages: Messages,
        max_new: int,
    ) -> str:

        # Record the start time.
        t0 = self._clock()

        # Generate LLM output.
        # Token callback allows cancellation/timeout handling.
        out = self.llm.generate(
            messages,
            max_new_tokens=max_new,
            on_token=self.hooks.on_token,
        )

        # Record how long generation took.
        self.hooks.on_generate(
            kind,
            self._clock() - t0,
        )

        return out

    def _tokens(self, lines: Sequence[str]) -> int:

        # Estimate total token count across transcript lines.
        # Add one token per line as a small separator allowance.
        return sum(
            self.llm.count_tokens(x) + 1
            for x in lines
        )

    def write(
        self,
        *,
        meta: Mapping[str, str],
        speakers: Sequence[str],
        lines: Sequence[str],
    ) -> Minutes:

        cfg = self.cfg

        # Decide whether the transcript fits in a direct prompt.
        if self._tokens(lines) <= cfg.long_tokens:

            # Short transcript: use the original transcript directly.
            body = "\n".join(lines)
            from_notes = False

        else:

            # Long transcript: summarize it first.
            body = self._summarise_long(lines)
            from_notes = True

        # Report that final minutes generation is starting.
        self.hooks.progress(
            0.9,
            "Writing the minutes",
        )

        # Build the final prompt using metadata, speakers and transcript.
        messages = build_final_prompt(
            meta,
            speakers,
            body,
            from_notes=from_notes,
        )

        # Generate the final structured output.
        raw = self._gen(
            "final",
            messages,
            cfg.max_new,
        )

        try:

            # Parse and validate the model's JSON output.
            return parse_minutes_json(raw)

        except MinutesValidationError as first:

            # Log the initial validation error.
            log.warning(
                "minutes failed validation; asking the model to repair",
                extra={"error": str(first)},
            )

            # Give the LLM the original output and exact validation error.
            # Ask it to correct the invalid response.
            raw2 = self._gen(
                "repair",
                build_repair_prompt(
                    messages,
                    raw,
                    str(first),
                ),
                cfg.max_new,
            )

            try:

                # Validate the repaired JSON.
                minutes = parse_minutes_json(raw2)

            except MinutesValidationError as second:

                # Notify monitoring that repair failed.
                self.hooks.on_invalid("failed")

                # This is considered a permanent job failure.
                raise PermanentJobError(
                    "The language model did not produce valid minutes. "
                    "The transcript is still available."
                ) from second

            # Notify monitoring that repair succeeded.
            self.hooks.on_invalid("repaired")

            return minutes

    def _summarise_long(
        self,
        lines: Sequence[str],
    ) -> str:

        cfg = self.cfg

        # Split the transcript into chunks.
        # The chunking function uses the LLM tokenizer,
        # the chunk token limit and the overlap token limit.
        chunks = chunk_lines(
            lines,
            self.llm.count_tokens,
            cfg.chunk_tokens,
            cfg.overlap_tokens,
        )

        # Store individual chunk summaries.
        notes: list[str] = []

        # Accumulated summaries used as rolling context.
        running = ""

        # Process every transcript chunk.
        for i, ch in enumerate(chunks):

            # Update progress during summarization.
            self.hooks.progress(
                0.85 * i / len(chunks),
                f"Summarising part {i + 1} of {len(chunks)}",
            )

            # Build the chunk prompt.
            # Include:
            # - Chunk position.
            # - Previous summary context.
            # - Overlapping context.
            # - New transcript content.
            msgs = build_chunk_prompt(
                i,
                len(chunks),
                running[-cfg.context_chars:],
                ch.context,
                ch.new,
            )

            # Summarize the current chunk.
            text = self._gen(
                "chunk",
                msgs,
                cfg.chunk_max_new,
            ).strip()

            # Save the summary with its part number.
            notes.append(
                f"[Part {i + 1}]\n{text}"
            )

            # Add this summary to the rolling context.
            running += "\n" + text

        # Combine all chunk summaries.
        body = "\n\n".join(notes)

        # If summaries are still too large, merge them hierarchically.
        for rnd in range(cfg.max_merge_rounds):

            # Stop merging once the combined notes fit.
            if self.llm.count_tokens(body) <= cfg.long_tokens:
                break

            # Split summary lines into smaller groups.
            parts = chunk_lines(
                body.split("\n"),
                self.llm.count_tokens,
                cfg.chunk_tokens,
                0,
            )

            # Report merge progress.
            self.hooks.progress(
                0.86,
                f"Condensing notes (pass {rnd + 1})",
            )

            # Generate a shorter summary for each group.
            body = "\n\n".join(
                self._gen(
                    "merge",
                    build_merge_prompt("\n".join(p.lines)),
                    cfg.chunk_max_new,
                ).strip()
                for p in parts
            )

        # Return the final summarized transcript.
        return body
