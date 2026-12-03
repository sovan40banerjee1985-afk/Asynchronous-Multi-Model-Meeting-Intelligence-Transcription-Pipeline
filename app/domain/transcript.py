"""Word -> speaker assignment, segment building and transcript rendering (with overlap/confidence flags)."""
from __future__ import annotations

"""Word -> speaker assignment, segment building and transcript rendering
(with overlap/confidence flags).
"""

# assigning speakers to individual words, combining words into transcript segments , calculating transcript quality and rendering the final transcript


import bisect
# Provides binary-search functions for efficiently finding
# relevant speaker turns.

import re
# Used for cleaning unnecessary whitespace.

from collections.abc import Mapping, Sequence
# Mapping: dictionary-like objects.
# Sequence: ordered collections such as lists and tuples.

from dataclasses import dataclass
# Used to create the TranscriptQuality data class.

from app.domain.overlap import contains, overlap_regions
# contains(): checks whether a timestamp belongs to an overlap region.
# overlap_regions(): detects time ranges with simultaneous speakers.

from app.domain.entities import (
    UNKNOWN_SPEAKER,
    Interval,
    Segment,
    Turn,
    Word,
)
# UNKNOWN_SPEAKER: fallback label when a speaker cannot be identified.
# Interval: a time range.
# Segment: a group of transcript words.
# Turn: a speaker's time range.
# Word: an individual transcribed word.


def fmt_time(t: float) -> str:
    """Convert seconds into a readable timestamp."""

    t = max(0, int(t))
    # Convert seconds into an integer.
    # max() prevents negative timestamps.

    h, rem = divmod(t, 3600)
    # h = number of complete hours.
    # rem = remaining seconds after removing complete hours.

    m, s = divmod(rem, 60)
    # m = number of complete minutes.
    # s = remaining seconds.

    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
    # If hours exist, return HH:MM:SS.
    # Otherwise, return MM:SS.
    # :02d ensures minutes and seconds use two digits.


def _clean(text: str) -> str:
    """Normalize whitespace in transcript text."""

    return re.sub(r"\s+", " ", text).strip()
    # \s+ matches one or more whitespace characters.
    # Replace them with a single space.
    # strip() removes spaces at the beginning and end.


@dataclass(frozen=True)
class TranscriptQuality:
    # frozen=True makes instances immutable after creation.

    words: int
    # Total number of words processed.

    mean_word_prob: float | None
    # Average confidence probability across all words.

    low_conf_ratio: float | None
    # Proportion of words whose probability is below 0.5.

    overlap_ratio: float | None
    # Proportion of words whose midpoint falls inside an overlap region.


def _speaker_for_word(
    w: Word,
    turns: list[Turn],
    starts: list[float],
    max_len: float,
    prev: str | None,
    snap: float,
) -> str:
    """Find the most suitable speaker for an individual word."""

    hi = bisect.bisect_left(starts, w.end)
    # Find the first turn start that is >= the word's end.
    # This gives the upper boundary of our search range.

    lo = bisect.bisect_left(starts, w.start - max_len)
    # Find the first turn start that is >= word.start - max_len.
    # This avoids checking every speaker turn in the transcript.

    weight: dict[str, float] = {}
    # Stores the total overlap duration between this word
    # and each speaker's turns.

    for t in turns[lo:hi]:
        # Only examine the potentially relevant speaker turns.

        ov = min(t.end, w.end) - max(t.start, w.start)
        # Calculate the duration of intersection between:
        # the word interval and the speaker turn interval.

        if ov > 0:
            # Only positive overlap means the speaker turn
            # actually intersects the word's time range.

            weight[t.speaker] = weight.get(t.speaker, 0.0) + ov
            # Add this overlap duration to the speaker's total.
            # get() returns 0.0 if this speaker has no previous overlap.

    if weight:
        # If one or more speaker turns overlap the word:

        best = max(weight.values())
        # Find the highest total overlap duration.

        tied = [s for s, v in weight.items() if v >= best - 1e-6]
        # Collect speakers whose overlap duration is effectively tied
        # with the best score.
        # 1e-6 is a small floating-point tolerance.

        return prev if prev in tied else sorted(tied)[0]
        # If the previous word's speaker is among the tied candidates,
        # prefer that speaker to maintain continuity.
        # Otherwise, choose the alphabetically first speaker ID.

    # No speaker turn overlaps the word.
    # Try to associate the word with a nearby speaker turn.

    mid = (w.start + w.end) / 2
    # Calculate the midpoint of the word.

    nearest, dist = None, snap
    # nearest stores the closest speaker ID found.
    # dist stores the maximum acceptable distance.
    # snap is the default maximum distance allowed.

    for t in turns[max(0, lo - 2):hi + 2]:
        # Examine nearby turns around the binary-search range.
        # The extra two positions allow a little additional context.

        d = max(t.start - mid, mid - t.end, 0.0)
        # Calculate the distance from the word midpoint to the turn.
        # If midpoint is inside the turn, distance is zero.

        if d <= dist:
            nearest, dist = t.speaker, d
            # Update the closest speaker and the best distance found.

    return nearest or prev or UNKNOWN_SPEAKER
    # Priority:
    # 1. Closest speaker turn.
    # 2. Previous word's speaker.
    # 3. UNKNOWN_SPEAKER.


def build_segments(
    words: Sequence[Word],
    turns: Sequence[Turn],
    names: Mapping[str, str | None] | None = None,
    *,
    max_gap: float = 2.0,
    overlap_share: float = 0.3,
) -> tuple[list[Segment], TranscriptQuality]:
    """Assign speakers, combine words into segments and calculate quality."""

    names = names or {}
    # Use an empty dictionary if no speaker-name mapping was provided.
    # Example: {"SPEAKER_01": "Alice"}

    ordered = sorted(turns, key=lambda t: (t.start, t.end))
    # Sort speaker turns by start time, then end time.

    starts = [t.start for t in ordered]
    # Create a separate sorted list of turn start timestamps.
    # bisect uses this list for binary searching.

    max_len = max((t.end - t.start for t in ordered), default=0.0)
    # Find the longest speaker turn duration.
    # Used to determine the lower boundary in _speaker_for_word().
    # If no turns exist, use 0.0.

    regions: list[Interval] = overlap_regions(ordered)
    # Detect regions where two or more different speakers overlap.

    segs: list[Segment] = []
    # Stores the transcript segments being built.

    flags: list[list[bool]] = []
    # Stores overlap flags for individual words in each segment.

    probs: list[list[float]] = []
    # Stores confidence probabilities for individual words in each segment.

    prev: str | None = None
    # Remembers the speaker assigned to the previous word.

    last_end = 0.0
    # Remembers the end timestamp of the previous processed word.

    for w in sorted(words, key=lambda x: x.start):
        # Process words in chronological order.

        if not w.text.strip():
            continue
            # Ignore words containing only whitespace.

        spk = (
            _speaker_for_word(w, ordered, starts, max_len, prev, snap=1.0)
            if ordered
            else UNKNOWN_SPEAKER
        )
        # Assign a speaker to this word.
        # If no speaker turns exist, use UNKNOWN_SPEAKER.
        # snap=1.0 allows a nearby speaker turn within one second.

        label = names.get(spk) or spk
        # Replace the speaker ID with a known name if available.
        # Example: SPEAKER_01 becomes Alice.
        # Otherwise, retain the original speaker ID.

        in_overlap = contains((w.start + w.end) / 2, regions)
        # Check whether the word's midpoint falls inside an overlap region.
        # Returns True or False.

        if (
            segs
            and segs[-1].speaker == label
            and (w.start - last_end) <= max_gap
        ):
            # Merge the word into the previous segment when:
            # 1. A previous segment exists.
            # 2. Both segments belong to the same speaker label.
            # 3. The gap between words is no greater than max_gap.

            segs[-1].end = w.end
            # Extend the previous segment's ending timestamp.

            segs[-1].text += (
                w.text if w.text[:1].isspace() else " " + w.text
            )
            # Append the new word to the previous segment.
            # Preserve existing leading whitespace when supplied.
            # Otherwise, insert a space before the word.

        else:
            segs.append(Segment(w.start, w.end, label, w.text))
            # Start a new segment with this word.

            flags.append([])
            # Create an overlap-flag list for the new segment.

            probs.append([])
            # Create a confidence list for the new segment.

        flags[-1].append(in_overlap)
        # Record whether this word overlaps with another speaker.

        probs[-1].append(w.prob)
        # Record this word's transcription confidence.

        prev, last_end = spk, w.end
        # Update the previous speaker and previous word's end time.

    all_probs: list[float] = []
    # Stores confidence scores from every processed word.

    n_low = n_over = n_words = 0
    # n_low: number of low-confidence words.
    # n_over: number of words flagged as overlapping.
    # n_words: total number of processed words.

    for seg, fl, pr in zip(segs, flags, probs, strict=True):
        # Process each segment together with its overlap flags
        # and word confidence scores.
        # strict=True raises an error if the lists have different lengths.

        seg.text = _clean(seg.text)
        # Clean whitespace in the final segment text.

        seg.overlap = sum(fl) / len(fl) >= overlap_share
        # Calculate the proportion of words flagged as overlapping.
        # Mark the whole segment as overlapping when that proportion
        # reaches the overlap_share threshold (default 0.3).

        seg.confidence = sum(pr) / len(pr)
        # Calculate the average word confidence for this segment.

        all_probs += pr
        # Add this segment's word confidence values to the global list.

        n_low += sum(1 for p in pr if p < 0.5)
        # Count words whose confidence is below 0.5.

        n_over += sum(fl)
        # Count words marked as overlapping.
        # In Python, True counts as 1 and False as 0.

        n_words += len(pr)
        # Add the number of words in this segment.

    quality = TranscriptQuality(
        words=n_words,
        mean_word_prob=round(sum(all_probs) / n_words, 4) if n_words else None,
        # Average confidence of all words.
        # Return None if no words were processed.

        low_conf_ratio=round(n_low / n_words, 4) if n_words else None,
        # Proportion of words with confidence below 0.5.

        overlap_ratio=round(n_over / n_words, 4) if n_words else None,
        # Proportion of words that overlap another speaker.
    )

    return segs, quality
    # Return both the final transcript segments and quality statistics.


def render_lines(
    segments: Sequence[Segment],
    *,
    low_conf: float = 0.6,
) -> list[str]:
    """Render transcript segments as readable timestamped lines."""

    lines = []
    # Stores the final formatted transcript lines.

    for s in segments:
        # s represents one transcript segment.

        marks = []
        # Stores warning labels for this segment.

        if s.overlap:
            marks.append("overlapping speech")
            # Add a warning if this segment contains sufficient overlap.

        if s.confidence is not None and s.confidence < low_conf:
            marks.append("low confidence")
            # Add a warning if segment confidence is below 0.6.

        suffix = f" [{', '.join(marks)}]" if marks else ""
        # Convert warning labels into a readable suffix.
        # If no warnings exist, use an empty string.

        lines.append(
            f"[{fmt_time(s.start)}-{fmt_time(s.end)}] "
            f"{s.speaker}: {s.text}{suffix}"
        )
        # Format the segment as:
        # [00:10-00:15] Alice: Hello everyone.
        # Append warning labels when needed.

    return lines
    # Return all formatted transcript lines.


# bisect   ---------> Binary search on sorted timestamps
# overlap_reginone  ----> Finds simultaneous speaker activity
# weight ----> Measures how much each speaker's turn overlaps a word
# prev  ---------> Previous word's assigned speaker
# snap -------> maximum distance for assigning a nearby speaker
# max_gap ---> Maximum proportion of overlapping words to flag a segment
# overlap_share  ----> Minimum proportion of overlapping words to flag a segment
# confidence ----> Avarage word probability in a segment
# low_conf_ratio  ------> Proportion of words below confidence 0.5