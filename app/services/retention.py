

# this handles data retention and secure deletion

# its main responsibility is to decide when a job's data expires , securely remove stored meeting content , preserve a metadata record for auditing and clean up storage directories
# that no longer have corresponding database records
"""Retention policy and secure purge.

Used by user-initiated deletion, the cancel path and the sweeper.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.base import session_scope
from app.db.models import Job, Tenant, User
from app.db.repositories import JobRepository
from app.services.audit import AuditService
from app.services.storage import JobStorage

log = logging.getLogger(__name__)


# this calculates when a job expires
def expiry_for(
    session: Session,
    tenant_id: str,
    finished_at: datetime,
    settings: Settings,
) -> datetime:

    # Find the tenant associated with this job.
    tenant = session.get(Tenant, tenant_id)

    # Use the tenant's retention period when available.
    # Otherwise, use the application's default retention period.
    hours = (
        tenant.retention_hours
        if tenant
        else settings.default_retention_hours
    )

    # Calculate the expiration timestamp.
    return finished_at + timedelta(hours=hours)


# deletes a job's stored content while keeping its database record
def purge_job(
    session: Session,
    storage: JobStorage,
    job: Job,
    *,
    now: datetime,
    audit: AuditService,
    reason: str,
    user: User | None = None,
) -> None:

    """Securely remove files and stored content.

    The database row remains as a metadata tombstone so audit history
    remains meaningful.
    """

    # Delete the job's files from storage.
    storage.remove(job.id)

    # Remove encrypted meeting content from the database.
    job.transcript_enc = None
    job.minutes_enc = None
    job.speaker_map_enc = None

    # Remove speaker samples and original identifying metadata.
    job.samples = []
    job.source_name = ""
    job.title = ""
    job.location = ""

    # Record when the job was purged.
    job.purged_at = now

    # Record the deletion in the audit log.
    audit.log(
        "job.purge",
        user=user,
        tenant_id=job.tenant_id,
        resource=("job", job.id),
        detail={"reason": reason},
    )

# below those function used for periodically clean expired jobs and abandoned storage directories
def purge_expired(
    factory: sessionmaker[Session],
    storage: JobStorage,
    now: datetime | None = None,
) -> int:

    # Use supplied time for testing, otherwise current UTC time.
    now = now or datetime.now(UTC)

    # Count successfully processed jobs.
    purged = 0

    # First, find IDs of expired jobs.
    with session_scope(factory) as s:
        ids = [
            j.id
            for j in JobRepository(s).expired(now)
        ]

    # Process each job in its own database transaction.
    # A failure for one job should not stop the others.
    for job_id in ids:

        try:
            with session_scope(factory) as s:

                # Reload the job using a fresh database session.
                job = JobRepository(s).get(job_id)

                # Purge only if it exists and hasn't already been purged.
                if job and job.purged_at is None:

                    purge_job(
                        s,
                        storage,
                        job,
                        now=now,
                        audit=AuditService(s),
                        reason="retention_expired",
                    )

                    purged += 1

        except Exception:
            # Log the error and continue with the next job.
            log.exception(
                "purge failed",
                extra={"job_id": job_id},
            )

    return purged


def cleanup_orphans(
    factory: sessionmaker[Session],
    storage: JobStorage,
    *,
    min_age_seconds: int = 3600,
) -> int:

    """Remove job directories that have no database row."""

    # Retrieve all job IDs currently present in the database.
    with session_scope(factory) as s:
        known = JobRepository(s).all_ids()

    # Count successfully removed directories.
    removed = 0

    # Only remove directories older than the configured cutoff.
    cutoff = (
        datetime.now(UTC).timestamp() - min_age_seconds
    )

    # Find storage directories without matching database records.
    for d in storage.orphan_dirs(known):

        try:
            # Check when the directory was last modified.
            if d.stat().st_mtime < cutoff:

                # Delete the orphaned directory.
                storage.remove(d.name)

                removed += 1

        except OSError:
            # Log filesystem errors without stopping other cleanup.
            log.exception(
                "orphan cleanup failed",
                extra={"path": str(d)},
            )

    return removed
