"""The ONLY legal job status transitions. Every status change in the system is a guarded database UPDATE
whose WHERE clause is derived from this table, so two racing writers cannot both win: the second one
matches zero rows."""
from __future__ import annotations

# this control which job status changes are allowed 
# that is a concept we are using -> state machine
# this module defines the legal transitions and helps prevent invalid status changes , including problems caused by concurrent database requests

"""The ONLY legal job status transitions.

Every status change in the system is a guarded database UPDATE
whose WHERE clause is derived from this table, so two racing writers
cannot both win: the second one matches zero rows.
"""

from collections.abc import Iterable

# Import JobStatus and rename it to S for shorter references.
from app.domain.entities import JobStatus as S


# Dictionary defining every legal status transition.
#
# Key   = current/source status.
# Value = set of statuses that can legally follow it.
#
# frozenset makes the allowed destination statuses immutable.

TRANSITIONS: dict[S, frozenset[S]] = {
    S.UPLOADING: frozenset({S.QUEUED}),

    S.QUEUED: frozenset({
        S.RUNNING,
        S.CANCELLED,
    }),

    S.RUNNING: frozenset({
        S.DONE,
        S.ERROR,
        S.CANCELLED,
        S.QUEUED,  # Returning to QUEUED allows retry/crash recovery.
    }),

    S.DONE: frozenset(),
    # No transitions are allowed after successful completion.

    S.ERROR: frozenset({S.QUEUED}),
    # No transitions are allowed after an error.

    S.CANCELLED: frozenset(),
    # No transitions are allowed after cancellation.
}

# Checks whether a status change is allowed
def can_transition(src: S, dst: S) -> bool:
    """Check whether a transition from src to dst is legal."""

    return dst in TRANSITIONS[src]
    # Look up the allowed destinations for the source status.
    # Return True if dst is among them; otherwise return False.


# for checking the state
def sources_for(dst: S) -> list[S]:
    """Find every status from which dst may legally be entered."""

    return [
        s
        for s, targets in TRANSITIONS.items()
        if dst in targets
    ]
    # TRANSITIONS.items() provides:
    # s       = source status.
    # targets = allowed destination statuses.
    #
    # Find all source statuses whose targets contain dst.
    #
    # Example:
    # sources_for(S.RUNNING) returns [S.QUEUED].


# this function adds an optional restriction to sources_for()
# which existing statuses are allowed to transition into the destination status ?
def legal_sources(
    dst: S,
    restrict_to: Iterable[S] | None = None,
) -> list[S]:
    """Find legal source statuses, optionally restricted to a subset."""

    allowed = sources_for(dst)
    # First, find every source status that can legally transition to dst.

    if restrict_to is not None:
        allowed = [
            s for s in allowed
            if s in set(restrict_to)
        ]
        # If restrict_to is provided, keep only source statuses
        # that also appear in the supplied collection.
        #
        # Example:
        # restrict_to = [S.QUEUED, S.DONE]
        # Only those sources are considered.

    if not allowed:
        raise ValueError(
            f"no legal transition into {dst.value} "
            f"from {sorted(x.value for x in (restrict_to or []))}"
        )
        # If no valid source remains, raise an exception.
        # This indicates that the requested transition is impossible
        # under the current rules or restrictions.

    return allowed
    # Return the valid source statuses.
