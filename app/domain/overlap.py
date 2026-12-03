"""Interval arithmetic and overlapped-speech detection."""
from __future__ import annotations

# this handles time intervals and overlapping speech detection

"""Interval arithmetic and overlapped-speech detection.

This module works with time intervals and detects when
two or more different speakers are speaking simultaneously.
"""

# Counter tracks how many times each speaker appears in active intervals.
from collections import Counter

# Iterable allows functions to accept lists, tuples, or other iterables.
from collections.abc import Iterable

# Interval represents a time range, and Turn represents a speaker's
# transcript segment. Both are defined in the domain entities module.
from app.domain.entities import Interval, Turn


# Combines overlapping or touching time intervals
def merge_intervals(*intervals: Iterable[Interval]) -> list[Interval]:
    """Combine overlapping or touching intervals."""

    out: list[Interval] = []
    # Stores the final merged intervals.

    for s, e in sorted(i for i in intervals if i[1] > i[0]):
        # intervals: all supplied collections of intervals.
        # i: one interval, such as (1, 5).
        # i[1] > i[0]: discard invalid or zero-length intervals.
        # sorted(): arrange intervals by their starting time.
        # s: start time of the current interval.
        # e: end time of the current interval.

        if out and s <= out[-1][1]:
            # out: check whether we already have a previous interval.
            # out[-1]: access the last interval.
            # s <= out[-1][1]: check whether the current interval
            # overlaps or touches the previous interval.

            out[-1] = (out[-1][0], max(out[-1][1], e))
            # Keep the previous start time and extend its end time
            # to whichever is later: the previous end or current end.

        else:
            out.append((s, e))
            # No overlap: add the current interval as a new interval.

    return out
    # Return the merged intervals.


# Removes specified time ranges from a base interval
def subtract_intervals(base: Interval, remove: list[Interval]) -> list[Interval]:
    """Return base minus the union of remove intervals.

    The remove intervals must already be sorted and merged.
    """

    pieces: list[Interval] = []
    # Stores the portions of base that remain after removal.

    cur = base[0]
    # Current position in the base interval.
    # For example, if base = (0, 20), cur starts at 0.

    for rs, re_ in remove:
        # rs: start of the interval being removed.
        # re_: end of the interval being removed.

        if re_ <= cur:
            continue
            # This removed interval is entirely behind our current position.
            # Skip it and examine the next interval.

        if rs >= base[1]:
            break
            # The removal starts at or after the end of base.
            # Nothing further can be removed, so stop.

        if rs > cur:
            pieces.append((cur, rs))
            # There is a gap between cur and the next removal.
            # That gap is part of the remaining interval.

        cur = max(cur, re_)
        # Move the current position forward past the removed interval.
        # max() prevents cur from moving backwards.

        if cur >= base[1]:
            break
            # The entire base interval has been removed.

    if cur < base[1]:
        pieces.append((cur, base[1]))
        # Preserve any remaining portion after the last removal.

    return pieces
    # Return all portions that were not removed.


# Detects time ranges where two or more different speakers are speaking simultaneously
def overlap_regions(turns: Iterable[Turn]) -> list[Interval]:
    """Find time ranges where two or more different speakers are active."""

    events: list[tuple[float, int, str]] = []
    # Each event contains:
    # (timestamp, event_type, speaker)
    #
    # event_type = 1 means speaker starts.
    # event_type = 0 means speaker ends.

    for t in turns:
        # t represents one transcript turn.

        if t.end > t.start:
            # Ignore invalid or zero-length turns.

            events.append((t.start, 1, t.speaker))
            # Record when this speaker starts speaking.

            events.append((t.end, 0, t.speaker))
            # Record when this speaker stops speaking.

    events.sort()
    # Sort events by timestamp.
    # At the same timestamp, end events (0) come before start events (1).
    # Therefore, touching turns are not considered overlapping.

    active: Counter[str] = Counter()
    # Tracks the number of currently active intervals for each speaker.
    # Example: {"speaker_A": 2, "speaker_B": 1}

    regions: list[Interval] = []
    # Stores detected overlap regions.

    open_at: float | None = None
    # Stores the timestamp where an overlap region begins.
    # None means no overlap region is currently open.

    for time, is_start, spk in events:
        # time: timestamp of the current event.
        # is_start: 1 for start, 0 for end.
        # spk: speaker identifier.

        if is_start:
            active[spk] += 1
            # A speaker has started another active interval.
            # Increase their active interval count.

        else:
            active[spk] -= 1
            # A speaker's interval has ended.
            # Decrease their active interval count.

            if active[spk] <= 0:
                del active[spk]
                # Remove this speaker when they have no active intervals.
                # This ensures len(active) counts distinct speakers.

        if len(active) >= 2 and open_at is None:
            open_at = time
            # At least two different speakers are active.
            # Start a new overlap region at this timestamp.

        elif len(active) < 2 and open_at is not None:
            # Fewer than two different speakers remain active.
            # The existing overlap region has ended.

            if time > open_at:
                regions.append((open_at, time))
                # Save the completed overlap interval.

            open_at = None
            # Reset because the overlap region is now closed.

    return merge_intervals(regions)
    # Merge any overlapping or touching detected regions
    # and return the final result.


# Calculate the combined duration of the supplied intervals
def total_length(intervals: Iterable[Interval]) -> float:
    """Calculate the sum of all interval durations."""

    return sum(e - s for s, e in intervals)
    # For every interval:
    # e = end time, s = start time.
    # Calculate duration (e - s), then add all durations together.


# Checks whether a particular timestamps falls insdie any interval using binary search
def contains(point: float, regions: list[Interval]) -> bool:
    """Check whether a timestamp belongs to any merged, sorted region."""

    lo, hi = 0, len(regions)
    # lo: beginning of the binary search range.
    # hi: end of the search range (exclusive).

    while lo < hi:
        # Continue while there are still intervals to search.

        mid = (lo + hi) // 2
        # Find the middle index using integer division.

        s, e = regions[mid]
        # Get the start and end of the middle interval.

        if point < s:
            hi = mid
            # The point is before this interval.
            # Search the left half.

        elif point >= e:
            lo = mid + 1
            # The point is at or after the end.
            # Search the right half.

        else:
            return True
            # The point is inside this interval.

    return False
    # No interval contains the point.
