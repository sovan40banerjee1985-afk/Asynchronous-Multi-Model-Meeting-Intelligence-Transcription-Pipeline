
"""Dispatch background tasks without coupling services to Celery."""
from __future__ import annotations

from typing import Any, Protocol

PROCESS_JOB_TASK = "mom.process_job"
REGISTER_SPEAKER_TASK = "mom.register_speaker_profile"

JOB_QUEUE = "mom"


class JobDispatcher(Protocol):
    def dispatch(self, job_id: str) -> None:
        ...


class CeleryDispatcher:
    def __init__(self, celery_app: Any) -> None:
        self.app = celery_app

    def dispatch(self, job_id: str) -> None:
        self.app.send_task(
            PROCESS_JOB_TASK,
            args=[job_id],
            queue=JOB_QUEUE,
        )

    def dispatch_speaker_profile(
        self,
        *,
        sample_path: str,
        user_id: str,
        tenant_id: str,
        name: str,
    ) -> None:
        self.app.send_task(
            REGISTER_SPEAKER_TASK,
            kwargs={
                "sample_path": sample_path,
                "user_id": user_id,
                "tenant_id": tenant_id,
                "name": name,
            },
            queue=JOB_QUEUE,
        )
