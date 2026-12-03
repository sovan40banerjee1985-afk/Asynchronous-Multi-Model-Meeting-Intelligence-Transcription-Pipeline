"""Job-level exceptions. The worker's retry policy is driven entirely by these types."""
from __future__ import annotations


class JobError(Exception):
    """Base class for everything the pipeline raises on purpose."""


class PermanentJobError(JobError):
    """Retrying cannot help (bad media, invalid LLM output twice, over limits)."""


class TransientJobError(JobError):
    """Might succeed on retry (CUDA OOM, flaky I/O, worker shutdown)."""


class WorkerShuttingDown(TransientJobError):
    """Raised cooperatively so a job is requeued instead of killed mid-stage."""


class JobCancelled(JobError):
    """The owner asked for cancellation."""


class JobTimeout(PermanentJobError):
    """The job exceeded JOB_MAX_SECONDS."""


class MediaError(PermanentJobError):
    """Rejected or unreadable media."""


class MinutesValidationError(JobError):
    """LLM output did not match the minutes schema."""


class JobSuperseded(JobError):
    """Another worker or the recovery sweeper took this job over; stop without touching its state."""
