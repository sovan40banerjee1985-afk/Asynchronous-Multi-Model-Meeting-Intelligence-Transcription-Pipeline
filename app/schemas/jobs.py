
# defines the Pydantic schemas for jobs, meeting minutes , transcripts and speaker information 

# its handles two things:
# 1. Validates incoming job form data before a meeting-processing job is created
# 2. Defines the structure of job information and result retured bu our API


from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import ORMModel


# 
class JobForm(BaseModel):
    """Validated multipart form fields for creating a job."""

    title: str = Field(default="", max_length=200)
    # Meeting title. Defaults to an empty string; maximum 200 characters.

    date: str = Field(default="", max_length=40)
    # Meeting date received as a string, maximum 40 characters.

    location: str = Field(default="", max_length=200)
    # Meeting location, maximum 200 characters.

    num_speakers: int | None = Field(default=None, ge=1, le=20)
    # Optional expected speaker count.
    # If provided, it must be between 1 and 20.

    recording_consent: bool = False
    # Whether the user confirms that recording consent was obtained.

    voice_sample_consent: bool = False
    # Whether the user confirms consent for using voice samples.

    sample_names: list[str] = Field(default_factory=list, max_length=12)
    # List of speaker names associated with voice samples.
    # Maximum 12 names. default_factory creates a new list for each instance.

    @field_validator("sample_names")
    @classmethod
    def _names(cls, v: list[str]) -> list[str]:
        cleaned = [n.strip() for n in v]
        # Remove leading and trailing whitespace from every name.

        if any(not n or len(n) > 60 for n in cleaned):
            raise ValueError("each speaker name must be 1-60 characters")
        # Reject empty names and names longer than 60 characters.

        if len({n.lower() for n in cleaned}) != len(cleaned):
            raise ValueError("speaker names must be unique")
        # Reject duplicate names, ignoring differences in letter case.

        return cleaned
        # Return the cleaned list to Pydantic.


class JobCreated(BaseModel):
    job_id: str
    # ID assigned to the newly created job.

    status: str
    # Initial status of the job, such as queued.


class JobOut(ORMModel):
    id: str
    # Unique job ID.

    status: str
    # Current job status.

    stage: str | None
    # Current processing stage, if available.

    stage_label: str | None
    # Human-readable name of the current stage.

    progress: float
    # Processing progress, represented as a number.

    error_message: str | None
    # Error details if processing failed.

    attempts: int
    # Number of processing attempts.

    title: str
    # Meeting title.

    meeting_date: str
    # Meeting date.

    location: str
    # Meeting location.

    created_at: datetime
    # Timestamp when the job was created.

    finished_at: datetime | None
    # Timestamp when processing finished, if it has finished.

    expires_at: datetime | None
    # Timestamp when the job or its data is due to expire.

    purged: bool = False
    # Whether the job's data has been purged.

    media_seconds: float | None = None
    # Duration of the uploaded media in seconds, if known.

    has_transcript: bool = False
    # Whether a transcript is available.

    has_minutes: bool = False
    # Whether meeting minutes are available.

    cancel_requested: bool = False
    # Whether cancellation has been requested.

    quality: dict[str, Any] | None = None
    # Optional quality information, stored as a dictionary.
    # Any allows values of different Python types.


class ActionItemOut(BaseModel):
    action: str
    # Task or work that needs to be completed.

    owner: str
    # Person responsible for completing the task.

    deadline: str
    # Deadline for completing the task.


class MinutesOut(BaseModel):
    summary: str
    # Overall meeting summary.

    attendees: list[str]
    # List of meeting attendees.

    discussion_points: list[str]
    # Important topics discussed.

    decisions: list[str]
    # Decisions made during the meeting.

    action_items: list[ActionItemOut]
    # List of tasks, each containing action, owner and deadline.

    verification_notes: list[str]
    # Notes that may need verification or human review.


class SpeakerOut(BaseModel):
    name: str | None
    # Matched speaker's name, if available.

    score: float | None = None
    # Optional speaker-matching score.

    margin: float | None = None
    # Optional difference between the best and competing match scores.

    reason: str = "matched"
    # Explanation or category for the matching result.
    # Defaults to "matched".


class JobResult(BaseModel):
    job: JobOut
    # Complete job information.

    minutes: MinutesOut | None
    # Generated meeting minutes, if available.

    transcript: str | None
    # Meeting transcript, if available.

    speakers: dict[str, SpeakerOut]
    # Mapping of speaker IDs to their speaker information.
