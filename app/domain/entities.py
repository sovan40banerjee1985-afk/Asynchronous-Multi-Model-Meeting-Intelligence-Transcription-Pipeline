"""Plain data types shared across layers. No framework imports."""
from __future__ import annotations

"""
Plain data types shared across layers.

No framework imports.

This module defines common enums, constants, and data structures
used by different parts of the MOM application.
"""

# Allows forward references in type annotations.

# defines the plain data types shared across different layers 

# its purpose is to provide a common structure for representing:
# 1. Job statuses
# 2. Processing stages
# 3. Speaker turns
# 4. Recognized words
# 5. Transcript segments
# 6. Speaker identification results

# this file -> telling us job status and progressing and stage of the job

# dataclass automatically generates methods such as __init__.
from dataclasses import dataclass

# StrEnum creates enum values that also behave like strings.
from enum import StrEnum


# Default speaker label used when the actual speaker is unknown.
UNKNOWN_SPEAKER = "UNKNOWN"


# Represents the lifecycle status of a meeting-processing job.
class JobStatus(StrEnum):

    # The user is currently uploading the meeting file.
    UPLOADING = "uploading"

    # The job has been accepted and is waiting for a worker.
    QUEUED = "queued"

    # A worker is currently processing the meeting.
    RUNNING = "running"

    # The meeting-processing job completed successfully.
    DONE = "done"

    # The meeting-processing job failed.
    ERROR = "error"

    # The job was cancelled.
    CANCELLED = "cancelled"

    # Indicates whether this job status represents a finished job.
    @property
    def terminal(self) -> bool:

        # A terminal status means the job has reached its final state.
        return self in TERMINAL_STATUSES


# These statuses represent jobs that have finished their lifecycle.
TERMINAL_STATUSES = frozenset({
    JobStatus.DONE,
    JobStatus.ERROR,
    JobStatus.CANCELLED,
})


# These statuses represent jobs that are still active.
ACTIVE_STATUSES = (
    JobStatus.QUEUED,
    JobStatus.RUNNING,
)


# Represents the major processing stages of a meeting.
class Stage(StrEnum):

    # Extract audio from the uploaded media file.
    EXTRACT = "extract"

    # Detect and separate different speakers.
    DIARIZE = "diarize"

    # Convert speech into text.
    TRANSCRIBE = "transcribe"

    # Match detected speakers with known speaker identities.
    IDENTIFY = "identify"

    # Generate meeting minutes or summaries.
    MINUTES = "minutes"


# Represents a time interval using start and end timestamps.
# Example: (2.5, 5.8) means an interval from 2.5 to 5.8 seconds.
Interval = tuple[float, float]


# Represents a detected speaker turn.
# A turn describes when a particular speaker is talking.
@dataclass(frozen=True)
class Turn:

    # Starting time of the speaker turn, in seconds.
    start: float

    # Ending time of the speaker turn, in seconds.
    end: float

    # Identifier of the detected speaker.
    speaker: str


# Represents an individual recognized word with timing information.
@dataclass(frozen=True)
class Word:

    # Starting timestamp of the word, in seconds.
    start: float

    # Ending timestamp of the word, in seconds.
    end: float

    # Recognized word text.
    text: str

    # Confidence or probability score for the recognized word.
    # Defaults to 1.0 when no different value is supplied.
    prob: float = 1.0


# Represents a transcript segment.
# A segment may contain one word or multiple words.
@dataclass
class Segment:

    # Starting timestamp of the transcript segment.
    start: float

    # Ending timestamp of the transcript segment.
    end: float

    # Speaker identifier associated with this segment.
    speaker: str

    # Recognized speech text.
    text: str

    # Indicates whether this segment overlaps another speaker's speech.
    overlap: bool = False

    # Optional confidence score for the segment.
    confidence: float | None = None


# Represents the result of matching a detected speaker
# with an enrolled or known speaker identity.
@dataclass(frozen=True)
class SpeakerMatch:

    # ID of the detected speaker.
    speaker: str

    # Matched person's name, if identification was successful.
    name: str | None

    # Similarity score for the best speaker match.
    score: float | None

    # Similarity score of the second-best speaker candidate.
    runner_up: float | None = None

    # Difference between the best score and the second-best score.
    margin: float | None = None

    # Explains why the speaker was matched or not matched.
    # Possible documented reasons include:
    # matched, below_threshold, ambiguous, no_sample_left,
    # no_samples, no_audio.
    reason: str = "matched"
