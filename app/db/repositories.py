"""Data access. All queries that return jobs to a *user* go through `get_scoped` / `list_scoped`, which
always filter by tenant (and by owner for non-admins): isolation lives here, not in each route."""
from __future__ import annotations

# this is Data Access Layer
# things it can do
# 1. Find a user by email
# 2. Create a meeting-processing job
# 3. Find jobs belonging to a particular user
# 4. Update a job's status
# 5. Check how many jobs are running
# 6. Record audit logs

"""Data Access Layer (DAL).

This module contains repositories responsible for communicating
with the database.

All user-facing job queries should use get_scoped() or list_scoped()
to enforce tenant isolation and, for non-admin users, owner isolation.
"""

# Allows forward references in type annotations.

# Iterable: accepts iterable collections such as lists and tuples.
# Sequence: represents ordered collections such as lists and tuples.
from collections.abc import Iterable, Sequence

# Used for timestamps and time-based database queries.
from datetime import datetime

# Any allows flexible values in generic update operations.
from typing import Any

# SQLAlchemy functions for building database queries.
from sqlalchemy import func, select, update

# Session represents an active SQLAlchemy database session.
from sqlalchemy.orm import Session

# Import ORM models representing database tables.
from app.db.models import AdmissionGate, AuditLog, Job, Tenant, User

# Import job status definitions.
from app.domain.entities import ACTIVE_STATUSES, TERMINAL_STATUSES, JobStatus

# Import the function that determines legal job status transitions.
from app.domain.state_machine import legal_sources


# Convert active status enums into strings for database queries.
_ACTIVE = [s.value for s in ACTIVE_STATUSES]

# Convert terminal status enums into strings for database queries.
_TERMINAL = [s.value for s in TERMINAL_STATUSES]


# ============================================================
# TENANT REPOSITORY
# Handles database operations related to tenants.
# ============================================================

class TenantRepository:

    # Receive and store the database session.
    def __init__(self, s: Session) -> None:
        self.s = s

    # Add a new tenant to the current database session.
    def add(self, t: Tenant) -> Tenant:
        self.s.add(t)

        # Send pending SQL statements to the database.
        # This does not commit the transaction.
        self.s.flush()

        # Return the tenant object.
        return t

    # Find a tenant using its primary key.
    def get(self, tenant_id: str) -> Tenant | None:
        return self.s.get(Tenant, tenant_id)


# ============================================================
# USER REPOSITORY
# Handles database operations related to users.
# ============================================================

class UserRepository:

    # Receive and store the database session.
    def __init__(self, s: Session) -> None:
        self.s = s

    # Insert a new user into the current database session.
    def add(self, u: User) -> User:
        self.s.add(u)
        self.s.flush()
        return u

    # Find a user using their primary key.
    def get(self, user_id: str) -> User | None:
        return self.s.get(User, user_id)

    # Find a user by email address.
    def get_by_email(self, email: str) -> User | None:

        # Convert the email to lowercase before searching.
        return self.s.scalar(
            select(User).where(User.email == email.lower())
        )

    # Retrieve all users belonging to a particular tenant.
    def list_for_tenant(self, tenant_id: str) -> Sequence[User]:
        return self.s.scalars(
            select(User)
            .where(User.tenant_id == tenant_id)
            .order_by(User.created_at)
        ).all()


# ============================================================
# AUDIT REPOSITORY
# Handles database operations related to audit logs.
# ============================================================

class AuditRepository:

    # Receive and store the database session.
    def __init__(self, s: Session) -> None:
        self.s = s

    # Add an audit log entry to the current session.
    def add(self, entry: AuditLog) -> None:
        self.s.add(entry)

    # Retrieve audit logs belonging to a particular tenant.
    def list_for_tenant(
        self,
        tenant_id: str,
        limit: int,
        before_id: int | None,
    ) -> Sequence[AuditLog]:

        # Filter logs by tenant, sort newest first,
        # and limit the number of returned records.
        q = (
            select(AuditLog)
            .where(AuditLog.tenant_id == tenant_id)
            .order_by(AuditLog.id.desc())
            .limit(limit)
        )

        # If before_id is provided, return only older records.
        # This supports cursor-based pagination.
        if before_id:
            q = q.where(AuditLog.id < before_id)

        # Execute the query and return matching audit logs.
        return self.s.scalars(q).all()


# ============================================================
# JOB REPOSITORY
# Handles database operations related to meeting-processing jobs.
# ============================================================

class JobRepository:

    # Receive and store the database session.
    def __init__(self, s: Session) -> None:
        self.s = s

    # --------------------------------------------------------
    # CREATION AND LOOKUP
    # --------------------------------------------------------

    # Insert a new meeting-processing job into the session.
    def add(self, job: Job) -> Job:
        self.s.add(job)
        self.s.flush()
        return job

    # Find a job by ID without checking tenant or owner.
    # Use only for trusted internal operations such as workers.
    # Never use directly for user-facing access.
    def get(self, job_id: str) -> Job | None:
        return self.s.get(Job, job_id)

    # Find a job while enforcing tenant isolation.
    def get_scoped(
        self,
        job_id: str,
        *,
        tenant_id: str,
        owner_id: str | None,
    ) -> Job | None:

        # The job must belong to the requested tenant.
        q = select(Job).where(
            Job.id == job_id,
            Job.tenant_id == tenant_id,
        )

        # If owner_id is provided, also restrict the result
        # to jobs belonging to that particular user.
        if owner_id is not None:
            q = q.where(Job.owner_id == owner_id)

        return self.s.scalar(q)

    # Retrieve multiple jobs while enforcing tenant and owner filters.
    def list_scoped(
        self,
        *,
        tenant_id: str,
        owner_id: str | None,
        limit: int,
        offset: int,
    ) -> Sequence[Job]:

        # Retrieve jobs belonging to the specified tenant.
        # Do not expose jobs that are still uploading.
        q = select(Job).where(
            Job.tenant_id == tenant_id,
            Job.status != JobStatus.UPLOADING.value,
        )

        # If owner_id is provided, restrict results to that user.
        if owner_id is not None:
            q = q.where(Job.owner_id == owner_id)

        # Return newest jobs first with pagination.
        return self.s.scalars(
            q.order_by(Job.created_at.desc())
            .limit(limit)
            .offset(offset)
        ).all()

    # --------------------------------------------------------
    # CAPACITY AND QUOTAS
    # --------------------------------------------------------

    # Count jobs currently occupying global queue capacity.
    def count_active(self) -> int:

        # Include all active statuses plus uploading jobs.
        slots = [*_ACTIVE, JobStatus.UPLOADING.value]

        # COUNT(*) counts matching database rows.
        return self.s.scalar(
            select(func.count())
            .select_from(Job)
            .where(Job.status.in_(slots))
        ) or 0

    # Count active jobs belonging to a particular user.
    def count_active_for_owner(self, owner_id: str) -> int:
        q = (
            select(func.count())
            .select_from(Job)
            .where(
                Job.owner_id == owner_id,
                Job.status.in_(
                    [*_ACTIVE, JobStatus.UPLOADING.value]
                ),
            )
        )

        return self.s.scalar(q) or 0

    # Calculate the total upload bytes for a user since a timestamp.
    # This also includes bytes reserved by uploads still in progress.
    def uploaded_bytes_since(
        self,
        owner_id: str,
        since: datetime,
        *,
        exclude_job_id: str | None = None,
    ) -> int:

        # SUM adds upload_bytes for matching jobs.
        # COALESCE returns 0 if the result would otherwise be NULL.
        # this is SQLAlchemy code
        q = select(
            func.coalesce(func.sum(Job.upload_bytes), 0)
        ).where(
            Job.owner_id == owner_id,
            Job.created_at >= since,
        )

        # Optionally exclude one job from the calculation.
        # like exclude the current job size
        if exclude_job_id:
            q = q.where(Job.id != exclude_job_id)

        return int(self.s.scalar(q) or 0)

    # Acquire a database lock before checking capacity and quotas.
    def acquire_admission_lock(self) -> None:

        # Update the special AdmissionGate row.
        # This acquires a database write/row lock.
        # The lock remains held until the transaction commits
        # or rolls back.
        n = self.s.execute(
            update(AdmissionGate)
            .where(AdmissionGate.id == 1)
            .values(counter=AdmissionGate.counter + 1)
        ).rowcount  # type: ignore[attr-defined]

        # Exactly one AdmissionGate row must exist.
        # Otherwise, the database migration/seed is missing.
        if n != 1:
            raise RuntimeError(
                "admission_gate row is missing: run alembic upgrade head"
            )

    # Find an existing job using the user's idempotency key.
    def get_by_idempotency_key(
        self,
        owner_id: str,
        key: str,
    ) -> Job | None:
        return self.s.scalar(
            select(Job).where(
                Job.owner_id == owner_id,
                Job.idempotency_key == key,
            )
        )

    # Count how many jobs exist in each status.
    def counts_by_status(self) -> dict[str, int]:

        # GROUP BY groups jobs with the same status.
        # COUNT calculates the number of jobs in each group.
        rows = self.s.execute(
            select(Job.status, func.count())
            .group_by(Job.status)
        ).all()

        # Convert query results into a dictionary.
        return {status: n for status, n in rows}

    # --------------------------------------------------------
    # JOB STATE TRANSITIONS
    # These methods use conditional UPDATE statements to
    # protect against invalid concurrent state changes.
    # --------------------------------------------------------

    # Update a job, optionally requiring its current status
    # to match one of the permitted statuses.
    def update(
        self,
        job_id: str,
        *,
        where_status: Sequence[str] | None = None,
        **values: Any,
    ) -> bool:

        # Build an UPDATE query for the specified job.
        q = update(Job).where(Job.id == job_id)

        # Add a status condition when provided.
        if where_status is not None:
            q = q.where(Job.status.in_(list(where_status)))

        # Apply the requested column changes.
        # Return True only if exactly one row was updated.
        return self.s.execute(
            q.values(**values)
        ).rowcount == 1  # type: ignore[attr-defined,no-any-return]

    # Change a job's status only when the transition is legal.
    # control status changes
    def transition(
        self,
        job_id: str,
        to: JobStatus,
        *,
        from_: Iterable[JobStatus] | None = None,
        **values: Any, # Additional database fields to update
    ) -> bool:

        # Ask the state machine which source statuses
        # are allowed to transition to the target status.
        sources = [s.value for s in legal_sources(to, from_)]

        # Execute one guarded UPDATE.
        # Change the status and any additional requested fields.
        return self.update(
            job_id,
            where_status=sources,
            status=to.value,
            **values,
        )

    # Atomically claim a queued job for a worker.
    def claim(
        self,
        job_id: str,
        worker_id: str,
        now: datetime,
    ) -> bool:

        # The database records which worker claimed the job
        q = (
            update(Job)

            # The job must still be queued and not cancelled.
            .where(
                Job.id == job_id,
                Job.status == JobStatus.QUEUED.value,
                Job.cancel_requested.is_(False),
            )

            # Change the job to RUNNING and record worker details.
            .values(

                # this is guarded state transition check
                status=JobStatus.RUNNING.value,

                # Increase the number of processing attempts.
                attempts=Job.attempts + 1,

                # Record the worker that claimed the job.
                worker_id=worker_id,

                # Preserve the original start time on retries.
                started_at=func.coalesce(Job.started_at, now),

                # Record the worker's latest heartbeat.
                heartbeat_at=now,

                # Set the initial processing stage.
                stage="starting",

                # Clear any previous error.
                error_message=None,
            )
        )

        # True means this worker successfully claimed the job.
        return self.s.execute(
            q
        ).rowcount == 1  # type: ignore[attr-defined,no-any-return]

    # Cancel a queued job that has not started processing.
    def cancel_if_not_started(
        self,
        job_id: str,
        now: datetime,
    ) -> bool:

        return self.transition(
            job_id,
            JobStatus.CANCELLED,
            from_=[JobStatus.QUEUED],
            finished_at=now,
            cancel_requested=True,
        )

    # Request cancellation of a currently running job.
    def request_cancel(self, job_id: str) -> bool:
        return self.update(
            job_id,
            where_status=[JobStatus.RUNNING.value],
            cancel_requested=True,
        )

    # Check whether a cancellation request exists for a job.
    def is_cancel_requested(self, job_id: str) -> bool:
        return bool(
            self.s.scalar(
                select(Job.cancel_requested)
                .where(Job.id == job_id)
            )
        )

    # --------------------------------------------------------
    # BACKGROUND SWEEPER QUERIES
    # Find jobs that are stuck, lost, or ready for cleanup.
    # --------------------------------------------------------

    # Find running jobs whose workers stopped sending heartbeats.
    def stale_running(
        self,
        heartbeat_before: datetime,
    ) -> Sequence[Job]:

        q = select(Job).where(
            Job.status == JobStatus.RUNNING.value,
            Job.heartbeat_at < heartbeat_before,
        )

        return self.s.scalars(q).all()

    # Find queued jobs that may have been lost during
    # message-broker publishing or dispatch.
    def stale_queued(
        self,
        dispatched_before: datetime,
        undispatched_before: datetime,
    ) -> Sequence[Job]:

        q = select(Job).where(
            Job.status == JobStatus.QUEUED.value,

            # Match either:
            # 1. Jobs never confirmed as dispatched and older
            #    than the undispatched grace period.
            # 2. Jobs dispatched long ago and older than
            #    the dispatch timeout.
            (
                (Job.dispatched_at.is_(None))
                & (Job.created_at < undispatched_before)
            )
            | (Job.dispatched_at < dispatched_before),
        )

        return self.s.scalars(q).all()

    # Find uploads that have remained in UPLOADING too long.
    def stale_uploading(
        self,
        created_before: datetime,
    ) -> Sequence[Job]:

        return self.s.scalars(
            select(Job).where(
                Job.status == JobStatus.UPLOADING.value,
                Job.created_at < created_before,
            )
        ).all()

    # Find terminal jobs whose retention period has expired
    # and which have not already been purged.
    def expired(
        self,
        now: datetime,
        limit: int = 200,
    ) -> Sequence[Job]:

        q = (
            select(Job)
            .where(
                Job.expires_at.is_not(None),
                Job.expires_at < now,
                Job.purged_at.is_(None),
                Job.status.in_(_TERMINAL),
            )
            .limit(limit)
        )

        return self.s.scalars(q).all()

    # Retrieve every job ID and return them as a Python set.
    def all_ids(self) -> set[str]:

        return set(
            self.s.scalars(
                select(Job.id)
            ).all()
        )
