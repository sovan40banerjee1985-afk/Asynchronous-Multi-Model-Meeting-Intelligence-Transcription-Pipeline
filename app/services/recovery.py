
# is the crash recovery service
# its job is to periodically inspect the database and recover jobs that were interrupted cos of a worker crash , lost broker message or incomplete upload
# the important idea is that it uses guarded database updates so multiple recovery processes can run without blindly overwrite each other's changes
"""Crash recovery.

Runs periodically (for example, through Celery Beat).

It can run from multiple places at once because:
- State transitions use guarded database updates.
- Workers claim jobs atomically.
- Duplicate recovery attempts should not perform duplicate transitions.
"""

# sessionmaker -> is a factory that creates SQLAlchemy database sessions
from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session, sessionmaker

from app.core import metrics
from app.core.config import Settings
from app.db.base import session_scope
from app.db.repositories import JobRepository
from app.domain.entities import JobStatus
from app.services.dispatch import JobDispatcher
from app.services.events import EventPublisher
from app.services.retention import expiry_for
from app.services.storage import JobStorage

log = logging.getLogger(__name__)

# An upload older than one hour is considered abandoned.
STALE_UPLOAD = timedelta(hours=1)


def recover_jobs(
    factory: sessionmaker[Session],
    settings: Settings,
    dispatcher: JobDispatcher,
    storage: JobStorage,
    publisher: EventPublisher,
    now: datetime | None = None,
) -> dict[str, int]:

    # Use the supplied time for testing, otherwise use current UTC time.
    now = now or datetime.now(UTC)

    # Counters describing what this recovery run did.
    stats = {
        "requeued": 0,
        "failed": 0,
        "redispatched": 0,
        "abandoned_uploads": 0,
    }

    # Jobs that need to be sent to Celery after the DB transaction.
    to_dispatch: list[str] = []

    # Terminal events that should be published after the DB transaction.
    failed: list[tuple[str, str]] = []

    # this opens a session and manages its transaction lifecycle. The exact commit and rollback behavior depends on our session_scope implementation
    with session_scope(factory) as s:
        repo = JobRepository(s)

        # ---------------------------------------------------------
        # 1. Recover RUNNING jobs whose workers stopped heartbeating
        # ---------------------------------------------------------

        # the repository determines which jobs are considered stale
        for job in repo.stale_running(
            now - timedelta(seconds=settings.stale_job_seconds)
        ):

            # If cancellation was requested, finish cancellation.
            if job.cancel_requested:

                # this is a guarded state transition
                if repo.transition(
                    job.id,
                    JobStatus.CANCELLED,
                    from_=[JobStatus.RUNNING],
                    finished_at=now,
                    expires_at=expiry_for(
                        s, job.tenant_id, now, settings
                    ),
                ):
                    # Remove the job's stored files.
                    storage.remove(job.id)

                    # Publish cancellation after leaving the transaction.
                    failed.append((job.id, "cancelled"))

            # Otherwise retry if attempts remain.
            elif job.attempts < job.max_attempts:

                if repo.transition(
                    job.id,
                    JobStatus.QUEUED,
                    from_=[JobStatus.RUNNING],
                    stage=None,
                    error_message="Worker stopped responding; retrying",
                    dispatched_at=now,
                ):
                    to_dispatch.append(job.id)
                    stats["requeued"] += 1

                    metrics.JOBS_RECOVERED.labels(
                        "worker_lost_requeued"
                    ).inc()

            # No attempts remain: mark the job as failed.
            elif repo.transition(
                job.id,
                JobStatus.ERROR,
                from_=[JobStatus.RUNNING],
                finished_at=now,
                expires_at=expiry_for(
                    s, job.tenant_id, now, settings
                ),
                error_message=(
                    "Processing failed: the worker stopped "
                    "responding repeatedly"
                ),
            ):
                # Keep the job directory until retention expiry. The ERROR
                # record remains visible to the owner, and preserving artifacts
                # avoids destroying evidence/input needed for support or an
                # explicitly authorized retry policy.
                failed.append((job.id, "error"))
                stats["failed"] += 1

                metrics.JOBS_RECOVERED.labels(
                    "worker_lost_failed"
                ).inc()

                metrics.JOBS_FINISHED.labels("error").inc()

        # ---------------------------------------------------------
        # 2. Recover QUEUED jobs whose Celery message may be missing
        # ---------------------------------------------------------

        for job in repo.stale_queued(
            now - timedelta(seconds=settings.redispatch_after_seconds),
            now - timedelta(seconds=settings.undispatched_grace_seconds),
        ):

            # Only update jobs that are still QUEUED.
            # This also records when we are attempting redispatch.
            if repo.update(
                job.id,
                where_status=[JobStatus.QUEUED.value],
                dispatched_at=now,
            ):
                to_dispatch.append(job.id)
                stats["redispatched"] += 1

                metrics.JOBS_RECOVERED.labels("redispatched").inc()

        # ---------------------------------------------------------
        # 3. Remove abandoned uploads
        # ---------------------------------------------------------

        for job in repo.stale_uploading(now - STALE_UPLOAD):

            # Delete files left behind by an interrupted upload.
            storage.remove(job.id)

            # Delete the database record.
            s.delete(job)

            stats["abandoned_uploads"] += 1

            metrics.JOBS_RECOVERED.labels(
                "abandoned_upload"
            ).inc()

    # The database transaction has completed here.

    # Publish terminal events outside the database transaction.
    for job_id, kind in failed:

        publisher.publish(
            job_id,
            "cancelled" if kind == "cancelled" else "error",
            **(
                {}
                if kind == "cancelled"
                else {
                    "message": (
                        "Processing failed: the worker stopped "
                        "responding"
                    )
                }
            ),
        )

    # Send recovered jobs to Celery.
    for job_id in to_dispatch:

        try:
            dispatcher.dispatch(job_id)

        except Exception:
            log.exception(
                "re-dispatch failed; will retry on the next sweep",
                extra={"job_id": job_id},
            )

            metrics.DISPATCH_FAILURES.inc()

            stats["dispatch_failed"] = (
                stats.get("dispatch_failed", 0) + 1
            )

            # Clear dispatched_at so the next recovery sweep
            # can retry sooner instead of waiting for the full
            # redispatch interval.
            with session_scope(factory) as s:
                JobRepository(s).update(
                    job_id,
                    where_status=[JobStatus.QUEUED.value],
                    dispatched_at=None,
                )

    # Log only if this sweep actually did something.
    if any(stats.values()):
        log.warning("recovery sweep acted", extra=stats)

    return stats
