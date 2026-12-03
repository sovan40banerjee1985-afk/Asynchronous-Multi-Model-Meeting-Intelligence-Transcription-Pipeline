"""Threshold calibration for speaker matching, from labelled data. Pure functions.

`genuine`  = cosine scores of (clip, enrolled sample of the SAME person)
`impostor` = cosine scores of (clip, enrolled sample of a DIFFERENT person)
"""
from __future__ import annotations

"""
Threshold calibration for speaker matching, from labelled data.

These are pure functions: they calculate metrics from supplied scores
without accessing the database, files, or external services.

genuine:
    Cosine similarity scores between a clip and an enrolled sample
    belonging to the SAME person.

impostor:
    Cosine similarity scores between a clip and an enrolled sample
    belonging to a DIFFERENT person.
"""

# This module calibrates the speaker-matching threshold 

# its purpose is to determine how similar two voice samples must be before our system considers them to belong to the same speaker

# things it calculate:
# 1. FAR -> False Accept Rate
# --> How often the system incorrectly accepts a different person's voice as the enrolled speaker.
# FAR = Imposter scores >= threshold / Total impostor scores
# A high FAR means the system incorrectly identifies people too oftn

# 2. FRR -> False Reject Rate
# --> How often the system rejects a genue speaker
# FRR = Genuine scores < threshold / Total genuine scores
# A high FRR means the system rejects genuine speaker too often

# 3. EER -> Equal Error Rate
# The operatng point where FAR and FRR are closest
# A lower EER generally indicates better separation between genuine and impostor scores

# 4. Threshold for a target FAR
# The minimum similarity required to accept a match

# 5. Suggested margin between the best and second-best speaker matches

# Allows forward references in type annotations.

# Provides mathematical values such as infinity.
import math

# Sequence represents ordered collections such as lists and tuples.
from collections.abc import Sequence

# dataclass automatically generates methods such as __init__.
from dataclasses import dataclass


# Stores the speaker-matching performance at a particular threshold.
@dataclass(frozen=True)
class OperatingPoint:

    # Minimum similarity score required to accept a speaker match.
    threshold: float

    # False Accept Rate:
    # Percentage of impostor samples incorrectly accepted as matches.
    far: float

    # False Reject Rate:
    # Percentage of genuine samples incorrectly rejected as non-matches.
    frr: float


# Calculates false accepts
# Calculate the False Accept Rate at a given threshold.
def far_at(impostor: Sequence[float], t: float) -> float:

    # Count impostor scores greater than or equal to the threshold.
    # Divide by the total number of impostor scores.
    # Return 0.0 when no impostor samples are provided.
    return (
        sum(1 for x in impostor if x >= t) / len(impostor)
        if impostor
        else 0.0
    )


# Calculates false rejects
# Calculate the False Reject Rate at a given threshold.
def frr_at(genuine: Sequence[float], t: float) -> float:

    # Count genuine scores below the threshold.
    # Divide by the total number of genuine scores.
    # Return 0.0 when no genuine samples are provided.
    return (
        sum(1 for x in genuine if x < t) / len(genuine)
        if genuine
        else 0.0
    )


# Calculates FAR and FRR together

# Calculate both FAR and FRR at the same threshold.
def operating_point(
    genuine: Sequence[float],
    impostor: Sequence[float],
    t: float,
) -> OperatingPoint:

    # Round the threshold to four decimal places.
    # Calculate FAR using impostor scores.
    # Calculate FRR using genuine scores.
    return OperatingPoint(
        round(t, 4),
        far_at(impostor, t),
        frr_at(genuine, t),
    )


# Finds a threshold for a target FAR

# Find the smallest threshold that achieves the requested FAR.
def threshold_for_far(
    impostor: Sequence[float],
    target_far: float,
) -> float:

    # Impostor scores are required to calculate a meaningful threshold.
    if not impostor:
        raise ValueError("need impostor scores")

    # Examine unique impostor scores in ascending order.
    # math.inf is added to represent a threshold above every score.
    for t in sorted(set(impostor)) + [math.inf]:

        # Check whether the current threshold achieves the target FAR.
        if far_at(impostor, t) <= target_far:

            # Place the threshold slightly above the score.
            # This ensures that the score at t is also rejected,
            # because FAR counts scores greater than or equal to t.
            return (
                float(t) + 1e-6
                if t != math.inf
                else max(impostor) + 1e-6
            )

    # Fallback: place the threshold above the maximum impostor score.
    # This should not normally be reached for a valid target FAR.
    return max(impostor) + 1e-6  # pragma: no cover


# Finds the closet FAR/FRR operating point
# Calculate the Equal Error Rate operating point.
def equal_error_rate(
    genuine: Sequence[float],
    impostor: Sequence[float],
) -> OperatingPoint:

    # Both genuine and impostor samples are required.
    if not genuine or not impostor:
        raise ValueError("need both genuine and impostor scores")

    # Stores the threshold where FAR and FRR are closest.
    best: OperatingPoint | None = None

    # Test each unique score from both datasets as a threshold.
    for t in sorted(set(genuine) | set(impostor)):

        # Calculate FAR and FRR for this threshold.
        op = operating_point(genuine, impostor, t)

        # Keep the threshold with the smallest difference
        # between False Accept Rate and False Reject Rate.
        if best is None or abs(op.far - op.frr) < abs(best.far - best.frr):
            best = op

    # Both input collections were checked above,
    # so at least one operating point must have been calculated.
    assert best is not None  # noqa: S101

    return best


# Suggests a minimum gap between two sepaker candidates
# Suggest a minimum similarity margin between the best and second-best
# speaker matches.
def suggest_margin(
    correct_margins: Sequence[float],
    wrong_margins: Sequence[float],
    target_wrong_accept: float = 0.01,
) -> float:

    """
    Find the smallest margin that keeps wrongly-won trials
    below the requested wrong-accept rate.

    Trials with a margin below the selected threshold
    can be rejected as ambiguous.

    correct_margins:
        Margins from correctly identified speaker trials.

    wrong_margins:
        Margins from incorrectly identified speaker trials.
    """

    # Without wrong-match samples, there is no data to calibrate against.
    if not wrong_margins:
        return 0.0

    # Test unique wrong margins in ascending order.
    # The extra value above the maximum allows a zero wrong-accept rate.
    for m in sorted(set(wrong_margins)) + [
        max(wrong_margins) + 1e-6
    ]:

        # Calculate the proportion of wrong trials whose margin
        # is greater than or equal to the candidate threshold.
        wrong_accept_rate = (
            sum(1 for x in wrong_margins if x >= m)
            / len(wrong_margins)
        )

        # Return the first threshold that meets the target.
        if wrong_accept_rate <= target_wrong_accept:
            return float(m)

    # Fallback: choose a margin above every wrong margin.
    return max(wrong_margins) + 1e-6  # pragma: no cover


# Produces the overall calibration report
# Generate a summary of speaker-matching calibration results.
def summarize(
    genuine: Sequence[float],
    impostor: Sequence[float],
    far_targets: Sequence[float] = (0.01, 0.001),
) -> dict[str, object]:

    # Find the operating point where FAR and FRR are closest.
    eer = equal_error_rate(genuine, impostor)

    # Return dataset statistics and calibration results.
    return {
        # Number of genuine and impostor test samples.
        "n_genuine": len(genuine),
        "n_impostor": len(impostor),

        # Average similarity score for genuine samples.
        "genuine_mean": round(
            sum(genuine) / len(genuine), 4
        ),

        # Average similarity score for impostor samples.
        "impostor_mean": round(
            sum(impostor) / len(impostor), 4
        ),

        # Approximate EER: average of FAR and FRR
        # at the selected closest operating point.
        "eer": round((eer.far + eer.frr) / 2, 4),

        # Threshold selected for the EER operating point.
        "eer_threshold": eer.threshold,

        # Calculate operating-point metrics for each requested FAR target.
        "at_far": {
            str(f): vars(
                operating_point(
                    genuine,
                    impostor,
                    threshold_for_far(impostor, f),
                )
            )
            for f in far_targets
        },
    }
