
"""How a job gets onto the queue. The service layer depends on this Protocol, not on Celery."""
from __future__ import annotations

from typing import Any, Protocol

# Name of the Celery task that will process a meeting job.
PROCESS_JOB_TASK = "mom.process_job"

# Name of the queue where the task should be sent.
JOB_QUEUE = "mom"

# this one disppatches a job to a background taks queue
# this is interesting architectual decision is that our service layer depends on a JObDispatcher Protocal instead of depeneding directly Celery

class JobDispatcher(Protocol):
    # Protocol defines the interface that a job dispatcher must follow.
    # Any compatible dispatcher must implement dispatch(job_id).

    def dispatch(self, job_id: str) -> None:
        # Accept a job ID and send the job for background processing.
        # None means this method does not return a meaningful value.
        ...


class CeleryDispatcher:
    # Concrete implementation of JobDispatcher using Celery.

    def __init__(self, celery_app: Any) -> None:
        # Receive an initialized Celery application instance.
        self.app = celery_app

    def dispatch(self, job_id: str) -> None:
        # Send a task to Celery's message broker.

        self.app.send_task(
            PROCESS_JOB_TASK,
            # Identify which registered Celery task should execute.

            args=[job_id],
            # Pass the job ID as the task argument.

            queue=JOB_QUEUE
            # Send the task to the "mom" queue.
        )
