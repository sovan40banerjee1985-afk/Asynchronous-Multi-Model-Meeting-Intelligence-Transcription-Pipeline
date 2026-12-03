"""Evaluation metrics for the three AI components. Pure functions: no models, no I/O.

  1. Diarization           -> diarization_error_rate()          (who spoke when)
  2. Speaker identification -> evaluate_identification()/sweep()  (which NAME does a voice get)
  3. Minutes                -> score_case()/aggregate()           (decisions, action items, hallucinations)

They exist so that thresholds and prompts are chosen from measurements on human-verified data, not guessed.
"""

# Ai Evalution Module

# its main purpose is to measure whether the three AI components of our Application are producing reliable results

# it answers an important question:

# How do we know our AI is working correctly instead of just assuming its output is good ?

"""
Evaluation metrics for the three AI components of MOM.

This module contains pure evaluation functions:
- No AI models are loaded here.
- No database operations happen here.
- No files are read or written here.

It evaluates three components:

1. Diarization:
   Who spoke, and when?

2. Speaker identification:
   Which enrolled person's name belongs to a voice?

3. Meeting minutes:
   Are decisions, action items, owners and deadlines correct?

The purpose is to select thresholds and prompts using measurements
from human-verified data instead of guessing.
"""

from __future__ import annotations

import math
import re

# Counter counts how many times a particular value occurs.
from collections import Counter

# Type hints for collections used by the functions.
from collections.abc import Iterable, Mapping, Sequence

# dataclass automatically creates constructors and other methods.
# field provides default values for dataclass attributes.
from dataclasses import dataclass, field

# NumPy handles numerical arrays and mathematical calculations.
import numpy as np

# Finds the optimal one-to-one matching between two groups.
from scipy.optimize import linear_sum_assignment

# Turn represents a speaker and their start/end timestamps.
from app.domain.entities import Turn

# Reuse text tokenization and content filtering.
from app.domain.faithfulness import _content, tokens

# Minutes represents generated meeting minutes.
# NOT_STATED represents an owner or deadline that was not specified.
from app.domain.minutes import NOT_STATED, Minutes


# ================================================================
# 1. DIARIZATION ERROR RATE
# ================================================================

# Converts diarization reference data into Python objects
# Convert RTTM-formatted speaker information into Turn objects.
def parse_rttm(text: str) -> list[Turn]:
    """Parse standard RTTM speaker records."""

    # Store the converted speaker turns.
    turns = []

    # Process each line of the RTTM text.
    for line in text.splitlines():

        # Separate the columns using whitespace.
        parts = line.split()

        # Check that this is a valid speaker record.
        if len(parts) >= 8 and parts[0] == "SPEAKER":

            # Read the speaker's start time and duration.
            start, dur = float(parts[3]), float(parts[4])

            # Calculate the ending timestamp and create a Turn.
            turns.append(Turn(start, start + dur, parts[7]))

    # Return all parsed speaker turns.
    return turns

# Purpose: Stores the results of diarization evaution
# things its stores:

# 1. der: Overall diarizartion error rate.
# 2. missed: Speech the AI missed
# 3. false_alarm: Speech incorrectly detected
# 4. confusion: Speech assigned to the wrong speaker
# 5. reference_speech: Total reference speech duration
# 6. mapping: Reference speaker IDs mapped to AI speaker IDs.

# Store the complete diarization evaluation result.
@dataclass(frozen=True)
class DerReport:

    # Overall diarization error rate.
    # DER = (missed + false alarm + confusion) / reference speech.
    der: float

    # Seconds of reference speech that the model missed.
    missed: float

    # Seconds where the model detected speech incorrectly.
    false_alarm: float

    # Seconds attributed to the wrong speaker.
    confusion: float

    # Total reference speaker-seconds.
    reference_speech: float

    # Maps reference speaker IDs to predicted speaker IDs.
    mapping: dict[str, str]


# Convert speaker time intervals into a Boolean activity matrix.
def _matrix(
    turns: Sequence[Turn],
    n_frames: int,
    step: float
) -> tuple[np.ndarray, list[str]]:

    # Collect unique speaker names and sort them.
    names = sorted({t.speaker for t in turns})

    # Assign each speaker a numerical row index.
    index = {n: i for i, n in enumerate(names)}

    # Create a matrix:
    # Rows = speakers.
    # Columns = time frames.
    # True = speaker is active in that frame.
    m = np.zeros((len(names), n_frames), dtype=bool)

    # Process every speaker turn.
    for t in turns:

        # Convert timestamps into frame positions.
        lo = int(round(t.start / step))
        hi = int(round(t.end / step))

        # Mark the frames where this speaker is active.
        m[index[t.speaker], max(lo, 0):min(hi, n_frames)] = True

    # Return the activity matrix and speaker names.
    return m, names

# Measures speaker timing and attribution errors
# Compare human-verified diarization against AI-predicted diarization.
def diarization_error_rate(
    reference: Sequence[Turn],
    hypothesis: Sequence[Turn],
    *,
    step: float = 0.01,
    collar: float = 0.0
) -> DerReport:

    # Reference data must contain at least one speech turn.
    if not reference:
        raise ValueError("reference must contain speech")

    # Find the latest end time across reference and prediction.
    end = max(t.end for t in [*reference, *hypothesis])

    # Calculate how many time frames are required.
    n = int(math.ceil(end / step)) + 1

    # Convert reference speaker turns into a matrix.
    ref, ref_names = _matrix(reference, n, step)

    # Convert predicted speaker turns into a matrix.
    # If there are no predictions, create an empty matrix.
    hyp, hyp_names = (
        _matrix(hypothesis, n, step)
        if hypothesis
        else (np.zeros((0, n), dtype=bool), [])
    )

    # Initially, include every frame in the evaluation.
    keep = np.ones(n, dtype=bool)

    # Optionally ignore a small window around reference boundaries.
    if collar > 0:

        # Convert the collar duration into frame units.
        c = int(round(collar / step))

        # Process every reference speaker turn.
        for t in reference:

            # Check both the start and end boundaries.
            for b in (
                int(round(t.start / step)),
                int(round(t.end / step))
            ):

                # Exclude frames around the boundary.
                keep[max(b - c, 0):min(b + c + 1, n)] = False

    # Remove excluded frames from both matrices.
    ref, hyp = ref[:, keep], hyp[:, keep]

    # Store the mapping between reference and predicted speakers.
    mapping: dict[str, str] = {}

    # Track correctly attributed active speakers per frame.
    correct = np.zeros(ref.shape[1], dtype=np.int64)

    # Perform speaker mapping if predictions exist.
    if hyp.shape[0]:

        # Calculate overlap between every reference and predicted speaker.
        co = ref.astype(np.int64) @ hyp.T.astype(np.int64)

        # Find the assignment with maximum total overlap.
        rows, cols = linear_sum_assignment(-co)

        # Process the optimal speaker assignments.
        for i, j in zip(rows, cols, strict=True):

            # Only keep mappings with actual overlap.
            if co[i, j] > 0:

                # Save reference speaker -> predicted speaker.
                mapping[ref_names[i]] = hyp_names[j]

                # Count correctly attributed frames.
                correct += (ref[i] & hyp[j]).astype(np.int64)

    # Count active reference speakers in each frame.
    n_ref = ref.sum(axis=0).astype(np.int64)

    # Count active predicted speakers in each frame.
    n_hyp = (
        hyp.sum(axis=0).astype(np.int64)
        if hyp.shape[0]
        else np.zeros_like(n_ref)
    )

    # Calculate reference speech that was missed.
    missed = np.maximum(n_ref - n_hyp, 0).sum() * step

    # Calculate speech detected where reference has none.
    false_alarm = np.maximum(n_hyp - n_ref, 0).sum() * step

    # Calculate speech attributed to the wrong speaker.
    confusion = (
        np.minimum(n_ref, n_hyp) - correct
    ).sum() * step

    # Calculate total reference speech duration.
    total = n_ref.sum() * step

    # Calculate the final diarization error rate.
    der = (
        float((missed + false_alarm + confusion) / total)
        if total > 0
        else 0.0
    )

    # Return all calculated diarization metrics.
    return DerReport(
        round(der, 4),
        round(float(missed), 3),
        round(float(false_alarm), 3),
        round(float(confusion), 3),
        round(float(total), 3),
        mapping
    )


# ================================================================
# 2. SPEAKER IDENTIFICATION
# ================================================================


# Purpose: Stores one speaker-identification test case
# things it stores:
# 1. true_name: The actual speaker's identity
# 2. scores: Similarity scores against enrolled speakers
# Store one speaker-identification test sample.
@dataclass(frozen=True)
class IdTrial:

    # Actual identity of the speaker.
    # None means the speaker is not enrolled.
    true_name: str | None

    # Similarity scores against every enrolled speaker.
    scores: Mapping[str, float]


# Decides whether a voice matches an entolled person
# Apply the speaker-identification decision rules.
def decide(
    scores: Mapping[str, float],
    threshold: float,
    margin: float
) -> tuple[str | None, str]:

    # No speaker samples are available.
    if not scores:
        return None, "no_samples"

    # Sort candidate speakers by similarity, highest first.
    ranked = sorted(
        scores.items(),
        key=lambda kv: kv[1],
        reverse=True
    )

    # Extract the highest-scoring candidate.
    best_name, best = ranked[0]

    # Reject if the highest score is below the threshold.
    if best < threshold:
        return None, "below_threshold"

    # Reject if the top two candidates are too close.
    if len(ranked) > 1 and best - ranked[1][1] < margin:
        return None, "ambiguous"

    # The candidate passed both checks.
    return best_name, "matched"


# Purpose: Stores the evalution results for speaker identification
# it stores:
# 1. Correct identifications
# 2. Wrong identifications
# 3. Unmatched speakers
# 4. False acceptances
# 5. Correct rejections
# 6. Error rates and precision
# Store speaker-identification evaluation results.
@dataclass(frozen=True)
class IdentificationReport:

    threshold: float
    margin: float

    # Total number of evaluation samples.
    n: int

    # Enrolled speakers identified with the correct name.
    correct: int

    # Enrolled speakers given the wrong name.
    wrong: int

    # Enrolled speakers that were left unidentified.
    unmatched: int

    # Unenrolled speakers incorrectly given a name.
    false_accepts: int

    # Unenrolled speakers correctly left unnamed.
    correct_rejects: int

    # Count incorrect identity assignments.
    confusion: dict[str, int] = field(default_factory=dict)

    # Number of samples belonging to enrolled speakers.
    @property
    def enrolled_trials(self) -> int:
        return self.correct + self.wrong + self.unmatched

    # Number of samples belonging to unenrolled guests.
    @property
    def guest_trials(self) -> int:
        return self.false_accepts + self.correct_rejects

    # Percentage of all trials resulting in harmful identity errors.
    @property
    def harmful_rate(self) -> float:
        return (
            (self.wrong + self.false_accepts) / self.n
            if self.n else 0.0
        )

    # Percentage of enrolled speakers correctly identified.
    @property
    def correct_rate(self) -> float:
        return (
            self.correct / self.enrolled_trials
            if self.enrolled_trials else 0.0
        )

    # Percentage of enrolled speakers given the wrong name.
    @property
    def wrong_rate(self) -> float:
        return (
            self.wrong / self.enrolled_trials
            if self.enrolled_trials else 0.0
        )

    # Percentage of enrolled speakers left unidentified.
    @property
    def unmatched_rate(self) -> float:
        return (
            self.unmatched / self.enrolled_trials
            if self.enrolled_trials else 0.0
        )

    # Percentage of unenrolled guests incorrectly given a name.
    @property
    def false_accept_rate(self) -> float:
        return (
            self.false_accepts / self.guest_trials
            if self.guest_trials else 0.0
        )

    # Percentage of all trials where the system assigned a name.
    @property
    def coverage(self) -> float:
        named = self.correct + self.wrong + self.false_accepts
        return named / self.n if self.n else 0.0

    # Of all assigned names, calculate how many were correct.
    @property
    def precision(self) -> float:
        named = self.correct + self.wrong + self.false_accepts
        return self.correct / named if named else 1.0

    # Convert the report into a dictionary for reporting.
    def as_dict(self) -> dict[str, object]:
        return {
            "threshold": self.threshold,
            "margin": self.margin,
            "n": self.n,
            "correct": self.correct,
            "wrong": self.wrong,
            "unmatched": self.unmatched,
            "false_accepts": self.false_accepts,
            "correct_rejects": self.correct_rejects,
            "harmful_rate": round(self.harmful_rate, 4),
            "correct_rate": round(self.correct_rate, 4),
            "wrong_rate": round(self.wrong_rate, 4),
            "unmatched_rate": round(self.unmatched_rate, 4),
            "false_accept_rate": round(self.false_accept_rate, 4),
            "precision": round(self.precision, 4),
            "confusion": self.confusion
        }


# Measures correct and incorrect speaker identities
# Evaluate identification results against actual speaker identities.
def evaluate_identification(
    trials: Iterable[IdTrial],
    threshold: float,
    margin: float
) -> IdentificationReport:

    # Initialize the evaluation counters.
    correct = wrong = unmatched = fa = cr = n = 0

    # Store the number of each incorrect identity assignment.
    confusion: Counter[str] = Counter()

    # Evaluate every test sample.
    for t in trials:

        n += 1

        # Apply the identification decision rule.
        pred, _ = decide(t.scores, threshold, margin)

        # Case 1: The actual speaker is not enrolled.
        if t.true_name is None:

            # Correctly rejected an unenrolled speaker.
            if pred is None:
                cr += 1

            # Incorrectly assigned an enrolled person's name.
            else:
                fa += 1
                confusion[f"(not enrolled)->{pred}"] += 1

        # Case 2: An enrolled speaker was left unidentified.
        elif pred is None:
            unmatched += 1

        # Case 3: The correct speaker was identified.
        elif pred == t.true_name:
            correct += 1

        # Case 4: The wrong speaker was identified.
        else:
            wrong += 1
            confusion[f"{t.true_name}->{pred}"] += 1

    # Return the complete identification report.
    return IdentificationReport(
        round(threshold, 4),
        round(margin, 4),
        n,
        correct,
        wrong,
        unmatched,
        fa,
        cr,
        dict(confusion)
    )


# Tests different identification thresholds and margins
# Test multiple threshold and margin combinations.
def sweep(
    trials: Sequence[IdTrial],
    thresholds: Iterable[float],
    margins: Iterable[float]
) -> list[IdentificationReport]:

    # Convert margins into a reusable list.
    ms = list(margins)

    # Evaluate every possible threshold/margin combination.
    return [
        evaluate_identification(trials, t, m)
        for t in thresholds
        for m in ms
    ]


# Selects a safe identification config
# Select the safest identification configuration.
def pick_operating_point(
    reports: Sequence[IdentificationReport],
    max_harmful_rate: float = 0.01
) -> IdentificationReport | None:

    # Keep configurations whose harmful error rate is within the limit.
    ok = [
        r for r in reports
        if r.harmful_rate <= max_harmful_rate
    ]

    # Among safe configurations, select the one with the best correct
    # identification rate. Use threshold and margin as tie-breakers.
    return max(
        ok,
        key=lambda r: (r.correct_rate, r.threshold, r.margin)
    ) if ok else None


# ================================================================
# 3. MEETING MINUTES EVALUATION
# ================================================================


# Purpose: Stores one human-verified action item
# it stores:
# 1. action: What task needs to be completed
# 2. owner: Who is responsible
# 3. deadline: When it must be completed

# Store one human-verified action item.
@dataclass(frozen=True)
class GoldActionItem:

    # Correct action or task.
    action: str

    # Correct task owner, if known.
    owner: str = NOT_STATED

    # Correct task deadline, if known.
    deadline: str = NOT_STATED


# Purpose: Stores the complete human-verified reference data for one meeting
# it stores:
# 1. Meeting ID
# 2. Attendees
# 3. Decisions
# 4. Action items
# 5. Discussion points
# 6. Traps ( things discussed but not actually decided )
# Store the human-verified reference data for one meeting.
@dataclass(frozen=True)
class GoldCase:

    # Unique evaluation meeting ID.
    id: str

    # Verified meeting attendees.
    attendees: list[str]

    # Verified meeting decisions.
    decisions: list[str]

    # Verified meeting action items.
    action_items: list[GoldActionItem]

    # Other points discussed in the meeting.
    discussion_points: list[str] = field(default_factory=list)

    # Incorrect or reversed decisions that must not be reported as final.
    traps: list[str] = field(default_factory=list)

    # Convert a dictionary into a GoldCase object.
    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> GoldCase:
        return cls(
            id=str(d["id"]),
            attendees=list(d.get("attendees", [])),
            decisions=list(d.get("decisions", [])),

            # Convert each action-item dictionary into a GoldActionItem.
            action_items=[
                GoldActionItem(**a)
                for a in d.get("action_items", [])
            ],

            discussion_points=list(d.get("discussion_points", [])),
            traps=list(d.get("traps", []))
        )


# Measures similarity between statements
# Calculate token-based F1 similarity between two statements.
def token_f1(a: str, b: str) -> float:

    # Tokenize both statements and remove unwanted content.
    ca = Counter(_content(tokens(a)))
    cb = Counter(_content(tokens(b)))

    # No usable content means no match.
    if not ca or not cb:
        return 0.0

    # Count shared words, including repeated occurrences.
    overlap = sum((ca & cb).values())

    if overlap == 0:
        return 0.0

    # Calculate precision and recall.
    p = overlap / sum(ca.values())
    r = overlap / sum(cb.values())

    # Calculate the F1 score.
    return 2 * p * r / (p + r)

# Matches AI output with reference statements
# Match AI predictions against verified reference statements.
def match_items(
    pred: Sequence[str],
    gold: Sequence[str],
    threshold: float = 0.5,
    rivals: Sequence[str] = ()
) -> list[tuple[int, int]]:

    # If predictions or reference items are empty, no matches exist.
    if not pred or not gold:
        return []

    # Include known incorrect statements as competing candidates.
    columns = [*gold, *rivals]

    # Calculate the similarity between each prediction and candidate.
    sim = np.array([
        [token_f1(p, c) for c in columns]
        for p in pred
    ])

    # Find the optimal one-to-one assignment.
    rows, cols = linear_sum_assignment(-sim)

    # Return only valid gold matches above the similarity threshold.
    # Rival candidates can influence matching but cannot be returned.
    return [
        (int(i), int(j))
        for i, j in zip(rows, cols, strict=True)
        if j < len(gold) and sim[i, j] >= threshold
    ]


# Purpose: Stores three evaluation metrics
# 1. precision
# 2. recall
# 3. f1
# Store precision, recall and F1 scores.
@dataclass(frozen=True)
class PRF:

    precision: float
    recall: float
    f1: float

    # Calculate precision, recall and F1 from item counts.
    @classmethod
    def of(
        cls,
        n_pred: int,
        n_gold: int,
        n_match: int
    ) -> PRF:

        # If there are no predictions:
        # It is perfect precision only when nothing was expected.
        p = (
            n_match / n_pred
            if n_pred
            else (1.0 if n_gold == 0 else 0.0)
        )

        # If there are no reference items:
        # It is perfect recall only when nothing was predicted.
        r = (
            n_match / n_gold
            if n_gold
            else (1.0 if n_pred == 0 else 0.0)
        )

        # Calculate the harmonic mean of precision and recall.
        f = 2 * p * r / (p + r) if p + r else 0.0

        # Return rounded scores.
        return cls(round(p, 4), round(r, 4), round(f, 4))


# Purpose: Stores the complete evalution result for one meeting 
# it stores:
# 1. Decision scores
# 2. Action-item scores
# 3. Attendee scores
# 4. Owner and deadline accuracy
# 5. Hallucianted information
# 6. Missing decisions and tasks
# 7. Raw counts for aggregation
# Store the evaluation results for one meeting.
@dataclass
class CaseScore:

    # ID of the evaluated meeting.
    case_id: str

    # Precision, recall and F1 for each category.
    decisions: PRF
    action_items: PRF
    attendees: PRF

    # Accuracy of assigned owners and deadlines.
    owner_accuracy: float | None
    deadline_accuracy: float | None

    # Incorrect information generated by the AI.
    hallucinated_decisions: list[str]
    trap_hits: list[str]
    hallucinated_action_items: list[str]
    invented_deadlines: list[str]
    wrong_deadlines: list[str]
    wrong_owners: list[str]

    # Correct information from the reference that AI missed.
    missing_action_items: list[str]
    missing_decisions: list[str]

    # Store raw counts for later aggregation.
    counts: dict[str, int] = field(default_factory=dict)

    # Check whether this meeting has none of the specified major
    # hallucination categories.
    @property
    def clean(self) -> bool:
        return not (
            self.hallucinated_decisions
            or self.hallucinated_action_items
            or self.invented_deadlines
        )


# Compare two strings without considering case or surrounding spaces.
def _same(a: str, b: str) -> bool:
    return a.strip().lower() == b.strip().lower()


# Check whether an AI-generated deadline matches the verified deadline.
def _deadline_ok(pred: str, gold: str) -> bool:

    # If either deadline is NOT_STATED, both must be NOT_STATED.
    if _same(pred, NOT_STATED) or _same(gold, NOT_STATED):
        return _same(pred, gold)

    # Otherwise, compare their token similarity.
    return token_f1(pred, gold) >= 0.5 or _same(pred, gold)


# Evaluates one meeting's generated minutes
# Evaluate the generated minutes for one meetings.
def score_case(
    pred: Minutes,
    pred_attendees: Sequence[str],
    gold: GoldCase,
    threshold: float = 0.5
) -> CaseScore:

    # Match predicted decisions against verified decisions.
    # Incorrect or reversed decisions compete as rivals.
    dec = match_items(
        pred.decisions,
        gold.decisions,
        threshold,
        rivals=gold.traps
    )

    # Store indexes of matched predicted and reference decisions.
    dec_pred_matched = {i for i, _ in dec}
    dec_gold_matched = {j for _, j in dec}

    # Any unmatched predicted decision is considered hallucinated.
    hall_dec = [
        d for i, d in enumerate(pred.decisions)
        if i not in dec_pred_matched
    ]

    # Identify hallucinated decisions that resemble known traps.
    traps = [
        d for d in hall_dec
        if any(token_f1(d, t) >= threshold for t in gold.traps)
    ]

    # Match generated action items against verified action items.
    act = match_items(
        [a.action for a in pred.action_items],
        [a.action for a in gold.action_items],
        threshold,
        rivals=gold.traps
    )

    # Store matched action-item indexes.
    act_pred_matched = {i for i, _ in act}
    act_gold_matched = {j for _, j in act}

    # Initialize owner and deadline correctness counters.
    owner_ok = deadline_ok = 0

    # Store errors involving invented or incorrect information.
    invented, wrong_dl, wrong_own = [], [], []

    # Check the owner and deadline of every matched action item.
    for i, j in act:

        # Get the predicted action and its verified counterpart.
        p, g = pred.action_items[i], gold.action_items[j]

        # Check whether the task owner is correct.
        if _same(p.owner, g.owner):
            owner_ok += 1
        else:
            wrong_own.append(
                f"{g.action}: said '{p.owner}', expected '{g.owner}'"
            )

        # Check whether the deadline is correct.
        if _deadline_ok(p.deadline, g.deadline):
            deadline_ok += 1

        # The AI invented a deadline when none was specified.
        elif _same(g.deadline, NOT_STATED):
            invented.append(
                f"{g.action}: invented '{p.deadline}'"
            )

        # The AI provided a deadline, but it was incorrect.
        else:
            wrong_dl.append(
                f"{g.action}: said '{p.deadline}', expected '{g.deadline}'"
            )

    # Count matching attendees without considering letter case.
    att_matched = len(
        {a.lower() for a in pred_attendees}
        & {a.lower() for a in gold.attendees}
    )

    # Construct the complete evaluation result for this meeting.
    return CaseScore(
        case_id=gold.id,

        # Evaluate generated decisions.
        decisions=PRF.of(
            len(pred.decisions),
            len(gold.decisions),
            len(dec)
        ),

        # Evaluate generated action items.
        action_items=PRF.of(
            len(pred.action_items),
            len(gold.action_items),
            len(act)
        ),

        # Evaluate meeting attendees.
        attendees=PRF.of(
            len(set(map(str.lower, pred_attendees))),
            len(gold.attendees),
            att_matched
        ),

        # Calculate owner accuracy over matched action items.
        owner_accuracy=round(owner_ok / len(act), 4) if act else None,

        # Calculate deadline accuracy over matched action items.
        deadline_accuracy=round(deadline_ok / len(act), 4) if act else None,

        # Store hallucinated decisions and known trap matches.
        hallucinated_decisions=hall_dec,
        trap_hits=traps,

        # Store action items that could not be matched.
        hallucinated_action_items=[
            a.action
            for i, a in enumerate(pred.action_items)
            if i not in act_pred_matched
        ],

        # Store deadline and owner errors.
        invented_deadlines=invented,
        wrong_deadlines=wrong_dl,
        wrong_owners=wrong_own,

        # Store verified action items and decisions that were missed.
        missing_action_items=[
            a.action
            for j, a in enumerate(gold.action_items)
            if j not in act_gold_matched
        ],

        missing_decisions=[
            d
            for j, d in enumerate(gold.decisions)
            if j not in dec_gold_matched
        ],

        # Keep raw counts for aggregate evaluation.
        counts={
            "pred_decisions": len(pred.decisions),
            "gold_decisions": len(gold.decisions),
            "pred_actions": len(pred.action_items),
            "gold_actions": len(gold.action_items),
            "matched_decisions": len(dec),
            "matched_actions": len(act),
            "owner_ok": owner_ok,
            "deadline_ok": deadline_ok
        }
    )


# Combines evalution results across meetings
# Combine evaluation results from multiple meetings.
def aggregate(scores: Sequence[CaseScore]) -> dict[str, object]:
    """Pool metrics across all evaluated meetings."""

    # Calculate pooled precision, recall and F1 using stored counts.
    def pooled(
        pred_key: str,
        gold_key: str,
        match_key: str
    ) -> PRF:

        return PRF.of(
            sum(s.counts[pred_key] for s in scores),
            sum(s.counts[gold_key] for s in scores),
            sum(s.counts[match_key] for s in scores)
        )

    # Count all matched action items across the meetings.
    matched_actions = sum(
        s.counts["matched_actions"] for s in scores
    )

    # Return the combined evaluation report.
    return {
        "cases": len(scores),

        # Combined decision scores.
        "decisions": vars(
            pooled(
                "pred_decisions",
                "gold_decisions",
                "matched_decisions"
            )
        ),

        # Combined action-item scores.
        "action_items": vars(
            pooled(
                "pred_actions",
                "gold_actions",
                "matched_actions"
            )
        ),

        # Overall owner accuracy.
        "owner_accuracy": (
            round(
                sum(s.counts["owner_ok"] for s in scores)
                / matched_actions,
                4
            )
            if matched_actions else None
        ),

        # Overall deadline accuracy.
        "deadline_accuracy": (
            round(
                sum(s.counts["deadline_ok"] for s in scores)
                / matched_actions,
                4
            )
            if matched_actions else None
        ),

        # Total number of generated hallucinations and omissions.
        "hallucinated_decisions": sum(
            len(s.hallucinated_decisions) for s in scores
        ),

        "trap_hits": sum(
            len(s.trap_hits) for s in scores
        ),

        "hallucinated_action_items": sum(
            len(s.hallucinated_action_items) for s in scores
        ),

        "invented_deadlines": sum(
            len(s.invented_deadlines) for s in scores
        ),

        "missing_action_items": sum(
            len(s.missing_action_items) for s in scores
        ),

        "missing_decisions": sum(
            len(s.missing_decisions) for s in scores
        ),

        # Count meetings without the specified major hallucinations.
        "clean_cases": sum(
            1 for s in scores if s.clean
        )
    }


# Allow only safe characters in evaluation case IDs.
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")

# Validates evalution case IDs
# Validate a case ID before using it elsewhere.
def safe_case_id(value: str) -> str:

    # Reject IDs containing characters outside the allowed pattern.
    if not _SAFE_ID.fullmatch(value):
        raise ValueError(f"unsafe case id: {value!r}")

    # Return the validated ID.
    return value
