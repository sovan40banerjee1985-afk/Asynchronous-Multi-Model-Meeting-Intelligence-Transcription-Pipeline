
"""Speaker naming: choose clean embedding windows, build centroids, match with a rejection margin."""

# This responsible for speaking naming (speaker identification)
# it takes speaker embeddings generatd from audio , builds representative speaker vectors
# called centroids and compares them against known voice samples to decide whether a speaker can safley be assigned a name


from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.domain.overlap import merge_intervals, subtract_intervals
from app.domain.entities import Interval, SpeakerMatch, Turn


def l2_normalize(v: np.ndarray) -> np.ndarray:
    # np.linalg.norm calculates the vector's magnitude (length).
    n = float(np.linalg.norm(v))

    # Divide every vector value by its magnitude.
    # This produces a unit vector with length 1.
    # If magnitude is zero, return the original vector to avoid division by zero.
    return v / n if n > 0 else v


# Data selection and processing
def pick_embedding_windows(
    turns: Sequence[Turn],
    overlaps: list[Interval],
    *,
    min_len: float = 1.0,
    max_window: float = 15.0,
    budget: float = 45.0,
) -> dict[str, list[Interval]]:
    """Per speaker: choose longest non-overlapped stretches within a time budget."""

    by_spk: dict[str, list[Interval]] = {}
    # Groups all speaking intervals by speaker ID.
    # Example: {"SPEAKER_01": [(0, 5), (10, 20)]}

    for t in turns:
        # t is one transcript turn.
        # Collect its start and end timestamps under its speaker ID.
        by_spk.setdefault(t.speaker, []).append((t.start, t.end))

    out: dict[str, list[Interval]] = {}
    # Stores the final selected embedding windows for each speaker.

    overlaps = merge_intervals(overlaps)
    # Merge overlapping speech regions before removing them.

    for spk, ivs in by_spk.items():
        # spk = speaker ID.
        # ivs = all time intervals belonging to that speaker.

        clean: list[Interval] = []
        # Stores portions of this speaker's speech without overlap.

        for iv in merge_intervals(ivs):
            # Merge this speaker's own touching or overlapping turns.

            clean += [
                p
                for p in subtract_intervals(iv, overlaps)
                if p[1] - p[0] >= min_len
            ]
            # Remove overlapping speech from the current interval.
            # p is one remaining clean interval.
            # Keep only intervals at least min_len seconds long.

        clean.sort(key=lambda p: p[1] - p[0], reverse=True)
        # Sort clean intervals by duration.
        # Longest interval comes first.

        chosen: list[Interval] = []
        # Stores selected windows for embedding generation.

        used = 0.0
        # Total number of seconds already selected for this speaker.

        for s, e in clean:
            # s = start timestamp.
            # e = end timestamp.

            e = min(e, s + max_window)
            # Limit each selected window to max_window seconds.
            # Default maximum is 15 seconds.

            if used + (e - s) > budget:
                e = s + (budget - used)
                # If adding the entire interval exceeds the total budget,
                # shorten this interval to fit the remaining budget.

            if e - s >= min_len:
                chosen.append((s, e))
                # Save this interval if it still meets the minimum length.

                used += e - s
                # Update the total selected duration.

            if used >= budget - 1e-9:
                break
                # Stop once the time budget is effectively exhausted.
                # 1e-9 is a tiny floating-point tolerance.

        out[spk] = sorted(chosen)
        # Save selected intervals in chronological order for this speaker.

    return out
    # Example:
    # {"SPEAKER_01": [(0, 12), (20, 35)]}


# Numpy vector operations
def centroid(
    vectors: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Create one representative vector from multiple embedding vectors."""

    arr = np.stack([
        l2_normalize(np.asarray(v, dtype=np.float64))
        for v in vectors
    ])
    # Convert each embedding into a NumPy array.
    # dtype=np.float64 uses double-precision floating-point numbers.
    # Normalize each embedding.
    # np.stack combines all vectors into one 2D array.
    #
    # Example shape: (3, 512)
    # 3 embeddings, each containing 512 numbers.

    w = np.asarray(
        weights if weights is not None else np.ones(len(arr)),
        dtype=np.float64,
    )
    # Use supplied weights if available.
    # Otherwise, give every embedding equal weight (1).
    # np.ones(len(arr)) creates an array of ones.

    return l2_normalize((arr * w[:, None]).sum(axis=0) / w.sum())
    # w[:, None] reshapes weights into a column.
    # Multiply each embedding by its weight.
    # sum(axis=0) adds corresponding vector dimensions.
    # Divide by the total weight to calculate the weighted average.
    # Normalize the final average to create the centroid.


# Vector similarity and matrix multipication
def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calculate cosine similarity between every row of a and every row of b."""

    an = a / np.clip(
        np.linalg.norm(a, axis=1, keepdims=True),
        1e-12,
        None,
    )
    # Normalize every row of a.
    # axis=1 calculates the norm across each vector's dimensions.
    # keepdims=True preserves the column shape.
    # np.clip prevents division by zero by enforcing a minimum norm.

    bn = b / np.clip(
        np.linalg.norm(b, axis=1, keepdims=True),
        1e-12,
        None,
    )
    # Perform the same normalization for b.

    return an @ bn.T
    # @ performs matrix multiplication.
    # bn.T transposes b.
    # Each output cell represents cosine similarity
    # between one row from a and one row from b.


# Hungarian assignment and rejection logic
def match_speakers(
    centroids: Mapping[str, np.ndarray],
    samples: Mapping[str, np.ndarray],
    *,
    threshold: float,
    margin: float,
) -> dict[str, SpeakerMatch]:
    """Match anonymous speakers with known names using safe one-to-one assignment."""

    spk_ids = list(centroids)
    # Extract anonymous speaker IDs.
    # Example: ["SPEAKER_01", "SPEAKER_02"]

    names = list(samples)
    # Extract known sample names.
    # Example: ["Alice", "Bob"]

    if not spk_ids:
        return {}
        # No anonymous speakers to identify.

    if not names:
        return {
            s: SpeakerMatch(s, None, None, reason="no_samples")
            for s in spk_ids
        }
        # No known voice samples are available.
        # Keep every speaker unnamed and record the reason.

    sim = cosine_matrix(
        np.stack([centroids[s] for s in spk_ids]),
        np.stack([samples[n] for n in names]),
    )
    # Build a similarity matrix.
    #
    # Rows = anonymous speakers.
    # Columns = known sample names.
    #
    # Each value indicates how similar two voice embeddings are.

    rows, cols = linear_sum_assignment(-sim)
    # Hungarian algorithm:
    # Finds the globally optimal one-to-one assignment.
    #
    # We use -sim because the algorithm minimizes cost,
    # but we want to maximize similarity.

    assigned = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    # Convert the assigned row/column indices into a dictionary.
    # Example: {0: 1, 1: 0}
    # Speaker at row 0 is assigned to sample at column 1.

    result: dict[str, SpeakerMatch] = {}
    # Stores the final match decision for every anonymous speaker.

    for i, spk in enumerate(spk_ids):
        # i = row index in the similarity matrix.
        # spk = corresponding anonymous speaker ID.

        if i not in assigned:
            result[spk] = SpeakerMatch(
                spk,
                None,
                float(sim[i].max()),
                reason="no_sample_left",
            )
            # No known sample was available for this speaker
            # under the one-to-one assignment.
            continue

        j = assigned[i]
        # j = column index of the assigned known name.

        score = float(sim[i, j])
        # Similarity score of this assigned speaker/name pair.

        other_names = np.delete(sim[i], j)
        # All other name similarities for this speaker,
        # excluding the assigned name.

        other_spks = np.delete(sim[:, j], i)
        # All other speaker similarities for this assigned name,
        # excluding the current speaker.

        runner = max(
            float(other_names.max()) if other_names.size else -1.0,
            float(other_spks.max()) if other_spks.size else -1.0,
        )
        # Find the strongest competing match.
        # Check competition from both directions:
        # 1. Could this speaker match another person's name?
        # 2. Could this name match another anonymous speaker better?

        runner_up = runner if runner > -1.0 else None
        # If no competitor exists, runner_up is None.

        gap = (score - runner) if runner_up is not None else None
        # Calculate how far the assigned score is ahead of its strongest competitor.
        # A small gap means the assignment is ambiguous.

        if score < threshold:
            reason, name = "below_threshold", None
            # Similarity is too low.
            # Reject the match.

        elif gap is not None and gap < margin:
            reason, name = "ambiguous", None
            # The assigned match is too close to a competitor.
            # Reject the match rather than risk naming the wrong person.

        else:
            reason, name = "matched", names[j]
            # Similarity is strong enough and the margin is sufficient.
            # Accept the known name.

        result[spk] = SpeakerMatch(
            spk,
            name,
            round(score, 3),
            runner_up=None if runner_up is None else round(runner_up, 3),
            margin=None if gap is None else round(gap, 3),
            reason=reason,
        )
        # Store the final match information:
        # speaker ID, accepted name (or None), score,
        # runner-up score, score gap, and decision reason.

    return result
    # Return all speaker identification decisions.

# L2 normalization   ----- > Makes a vector's magnitude equal to 1
# Centroid --------> Representative average vecotr for a speaker
# Hungarian algo   ------> Finds the best one-to-one assigment
# Margin    ------> Minimum separation from competing matches