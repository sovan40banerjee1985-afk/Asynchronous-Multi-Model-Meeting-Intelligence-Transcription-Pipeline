"""Turn-aware chunking for long transcripts, with overlapping context between chunks."""
from __future__ import annotations

"""
Turn-aware chunking for long transcripts, with overlapping context
between chunks.
"""

# handles turn-aware chunking of long transcripts 
# its purpose is to divide a long meeting transcript into samller pieces while:
# 1. Keeping speaker labels and transcript context
# 2. Respecting token limit
# 3. Splitting oversized transcript lines
# 4. Preverving sentence boundaries where possible
# 5. Repeating some previous content between chunks to maintain context

# this is useful when sending long meeting transcripts to an LLM, cos models have token limits

# Allows forward references in type annotations.

# Regular expressions for identifying speaker prefixes and sentence boundaries.
import re

# Callable represents a function that can be passed as an argument.
# Sequence represents ordered collections such as lists and tuples.
from collections.abc import Callable, Sequence

# dataclass automatically generates methods such as __init__.
from dataclasses import dataclass


# A function that accepts text and returns its token count.
# Example: count_tokens("Hello world") -> 2
CountTokens = Callable[[str], int]


# Regular expression intended to identify a transcript prefix,
# such as a timestamp or speaker label before the transcript content.
_PREFIX = re.compile(r"^(\[[^\]]*\]\s*[^:]{1,80}:?\s*)")


# Represents one chunk of a transcript.
# why useful ? -> When sending transcript chunks to an LLM, the previous conversation context can help the model understand the current sction
@dataclass(frozen=True)
class Chunk:

    # All transcript lines included in this chunk.
    # This can contain repeated context and newly introduced lines.
    lines: list[str]

    # Number of initial lines that are repeated context
    # from the previous chunk.
    new_from: int

    # Return the repeated context lines.
    @property
    def context(self) -> list[str]:
        return self.lines[:self.new_from]

    # Return the newly introduced transcript lines.
    @property
    def new(self) -> list[str]:
        return self.lines[self.new_from:]


# Splits a transcript line that exceeds the token limit
# Split one transcript line if it exceeds the token limit.
# Prefer sentence boundaries, then split oversized sentences by words.
def split_long_line(
    line: str,
    count: CountTokens,
    max_tokens: int,
) -> list[str]:

    # If the line already fits within the token limit,
    # return it without modification.
    if count(line) <= max_tokens:
        return [line]

    # Try to identify a speaker/timestamp prefix.
    # The prefix will be preserved in each resulting piece.
    m = _PREFIX.match(line)
    prefix = m.group(1) if m else ""

    # Separate the transcript body from its speaker/timestamp prefix.
    body = line[len(prefix):]

    # Split the body after sentence-ending punctuation.
    # This attempts to preserve sentence boundaries.
    units = re.split(r"(?<=[.!?])\s+", body)

    # Stores the final smaller transcript pieces.
    pieces: list[str] = []

    # Accumulates sentence or word groups before creating a piece.
    cur = ""

    # Process each sentence.
    for u in units:

        # If an individual sentence is too large,
        # split it further into smaller word groups.
        # Reserve tokens for the prefix and a separator.
        for word_group in _words_if_huge(
            u,
            count,
            max_tokens - count(prefix) - 1,
        ):

            # Add the next group to the current piece.
            cand = f"{cur} {word_group}".strip()

            # If adding this group exceeds the token limit,
            # save the current piece and start another.
            if cur and count(prefix + cand) > max_tokens:
                pieces.append(prefix + cur)
                cur = word_group

            # Otherwise, keep accumulating content.
            else:
                cur = cand

    # Save any remaining content.
    if cur:
        pieces.append(prefix + cur)

    return pieces


# Splits oversized sentence groups by words
# Split a large text unit into word groups when necessary.
def _words_if_huge(
    text: str,
    count: CountTokens,
    limit: int,
) -> list[str]:

    # If the text fits within the allowed token limit,
    # return it as a single group.
    if count(text) <= max(limit, 1):
        return [text]

    # Split the text into individual words.
    words = text.split()

    # Stores the final word groups.
    out = []

    # Accumulates words for the current group.
    cur = ""

    # Process each word.
    for w in words:

        # Try adding the next word to the current group.
        cand = f"{cur} {w}".strip()

        # If the new group exceeds the token limit,
        # save the previous group and start a new one.
        if cur and count(cand) > limit:
            out.append(cur)
            cur = w

        # Otherwise, continue building the current group.
        else:
            cur = cand

    # Save any remaining words.
    if cur:
        out.append(cur)

    return out


# Creates chunks with overlapping context
# Divide a transcript into chunks while preserving overlapping context.
def chunk_lines(
    lines: Sequence[str],
    count: CountTokens,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[Chunk]:

    # First, split any individual transcript lines
    # that exceed the maximum token limit.
    expanded: list[str] = []

    for ln in lines:
        expanded += split_long_line(ln, count, max_tokens)

    # Calculate the token size of every expanded line.
    # Add 1 token as an approximate separator allowance.
    sizes = [count(x) + 1 for x in expanded]

    # Stores the final transcript chunks.
    chunks: list[Chunk] = []

    # Index of the first NEW line in the next chunk.
    start = 0

    # Total number of expanded transcript lines.
    n = len(expanded)

    # Continue until every new line has been assigned to a chunk.
    while start < n:

        # Initially, there is no repeated context.
        ctx = start

        # Tracks the token budget used by repeated context.
        used = 0

        # Walk backwards to include previous lines as context.
        # Stop when:
        # 1. There are no previous lines.
        # 2. The overlap token budget would be exceeded.
        # 3. Context would exceed half of the maximum chunk size.
        while (
            ctx > 0
            and used + sizes[ctx - 1] <= overlap_tokens
            and used + sizes[ctx - 1] <= max_tokens // 2
        ):

            # Include the previous line as repeated context.
            ctx -= 1

            # Add its token size to the context budget.
            used += sizes[ctx]

        # Start collecting new lines from the current start index.
        end = start

        # Begin with the token count already used by context.
        total = used

        # Add new lines while they fit within the chunk limit.
        # The end == start condition allows at least one line
        # even when that line alone exceeds max_tokens.
        while (
            end < n
            and (total + sizes[end] <= max_tokens or end == start)
        ):

            total += sizes[end]
            end += 1

        # Create a chunk containing both repeated context
        # and newly introduced transcript lines.
        # start - ctx tells us how many lines are context.
        chunks.append(
            Chunk(
                lines=expanded[ctx:end],
                new_from=start - ctx,
            )
        )

        # Continue from the first line not included as new content.
        start = end

    return chunks
