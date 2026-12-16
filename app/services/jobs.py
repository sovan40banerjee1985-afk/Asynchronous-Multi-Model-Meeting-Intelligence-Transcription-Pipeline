"""Job lifecycle as seen by users: reserve -> finalize (enqueue) -> read -> cancel -> delete."""
from __future__ import annotations

# it is one of the central services cos it manages the complete lifecycle of a meeting-processing job

# Reserve upload -> Finalize upload -> Enqueue job -> Read results -> Cancel -> Delete data

# it connects our database , admission-control logic , file storage , Celery dispatcher , Redis event publisher , encryption , audit logging and retention service

"""Job lifecycle as seen by users: reserve -> finalize (enqueue) -> read -> cancel -> delete."""

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core import metrics
from app.core.config import Settings
from app.core.crypto import DecryptionError, FieldCipher
from app.core.errors import (
    ConsentRequired, Conflict, DataUnavailable, Gone, IdempotencyKeyReused, NotFound, QuotaExceeded,
    ServiceUnavailable, TooManyActiveJobs,
)
from app.db.models import AuditLog, Job, User
from app.db.repositories import JobRepository
from app.domain.admission import AdmissionInputs, Denial, decide, decide_actual_upload
from app.domain.entities import TERMINAL_STATUSES, JobStatus
from app.domain.minutes import Minutes, render_markdown
from app.schemas.jobs import ActionItemOut, JobForm, JobOut, JobResult, MinutesOut, SpeakerOut
from app.services.audit import AuditService
from app.services.dispatch import JobDispatcher
from app.services.events import EventPublisher
from app.services.retention import purge_job
from app.services.storage import JobStorage

# Logger for recording unexpected job-service problems.
log = logging.getLogger(__name__)

# Convert terminal status enum values into strings for easy status comparisons.
_TERMINAL = {s.value for s in TERMINAL_STATUSES}


# Stores the reserved job and whether it was an idempotent replay
@dataclass(frozen=True)
class Reservation:
    # Represents the result of reserving a job upload.
    job: Job

    # True means this request reused a job created by an earlier request
    # with the same Idempotency-Key.
    replayed: bool


class JobService:

    # init dependencies and the job repo
    def __init__(
        self,
        *,
        session: Session,
        settings: Settings,
        storage: JobStorage,
        cipher: FieldCipher,
        dispatcher: JobDispatcher,
        publisher: EventPublisher,
        audit: AuditService
    ) -> None:

        # Store the database session, settings, storage and encryption service.
        self.s, self.cfg, self.storage, self.cipher = session, settings, storage, cipher

        # Store the queue dispatcher, Redis event publisher and audit service.
        self.dispatcher, self.publisher, self.audit = dispatcher, publisher, audit

        # Repository handles database operations for jobs.
        self.repo = JobRepository(session)

    # ------------------------------------------------------------------
    # CREATION
    # ------------------------------------------------------------------

    # Converts admission denials into application errors
    def _deny(self, denial: Denial) -> None:
        # Increment the metric for whichever admission rule rejected the upload.
        metrics.UPLOAD_REJECTED.labels(denial.value).inc()

        if denial is Denial.QUEUE_FULL:
            # Queue capacity has been reached.
            # Retry-After tells the client to wait 120 seconds before retrying.
            raise ServiceUnavailable(
                "The processing queue is full. Please try again in a few minutes.",
                headers={"Retry-After": "120"}
            )

        if denial is Denial.TOO_MANY_ACTIVE:
            # The user already has too many jobs in progress.
            raise TooManyActiveJobs(
                f"You already have {self.cfg.max_active_jobs_per_user} jobs in progress. Wait for one to finish."
            )

        # Any remaining denial is treated as a daily upload quota failure.
        raise QuotaExceeded("Daily upload quota reached. Try again later.")

    # Checks consent , quota , capacity and creates an uploading job
    # this is the first of job creation
    # imagine a user uploads a 500MB recording

    # Before accepting the upload , our application going to check
    # 1. Has the user given recording consent ?
    # 2. Are voice samples included , and is their consent available ?
    # 3. is the processing queue full ?
    # 4. Does the user already have too many active jobs ?
    # 5. Has the user exceeded their daily uplOADED QUOTA ?
    # 6. Has this request already been submitted ?


    # after BodyLimitMiddleware we hit this function
    # things it's checks ?
    # existing request , consent , queue capacity , active jobs and upload quota and it creates a job with UPLOADING status
    def reserve(
        self,
        user: User,
        form: JobForm,
        *,
        has_samples: bool,
        reserve_bytes: int,
        ip: str | None,
        idempotency_key: str | None = None,
        fingerprint: str | None = None
    ) -> Reservation:
        """
        Reserve a job before the file upload is finalized.

        Checks consent, idempotency, queue capacity, per-user active-job
        limits and daily upload quota.

        The job is initially created in UPLOADING state, so workers
        should not process it yet.

        reserve_bytes is the Content-Length or the maximum allowed upload
        size if Content-Length was not supplied.
        """

        # Recording consent is mandatory.
        if not form.recording_consent:
            raise ConsentRequired(
                "Confirm that you are entitled to process this recording and that participants were informed."
            )

        # If voice samples are included, their use requires consent too.
        if has_samples and not form.voice_sample_consent:
            raise ConsentRequired(
                "Voice samples are biometric data. Confirm that each person gave consent for their sample to be used."
            )

        try:
            # Acquire the admission lock.
            # This protects the following capacity/quota checks and insertion
            # from competing admission operations.
            self.repo.acquire_admission_lock()

            # Check whether this user has already submitted the same idempotency key.
            if idempotency_key and (
                existing := self.repo.get_by_idempotency_key(user.id, idempotency_key)
            ):
                # Release the current transaction/lock.
                self.s.rollback()

                # The same key must not be reused for a different request.
                if existing.request_fingerprint != fingerprint:
                    raise IdempotencyKeyReused(
                        "This Idempotency-Key was already used for a different request."
                    )

                # Record that an idempotent replay happened.
                metrics.IDEMPOTENT_REPLAYS.inc()

                # Return the previously created job rather than creating another.
                return Reservation(existing, replayed=True)

            # Capture the current UTC time.
            now = datetime.now(UTC)

            # Build the input for the admission decision.
            # These counts are read while holding the admission lock.
            denial = decide(AdmissionInputs(
                active_total=self.repo.count_active(),
                active_for_owner=self.repo.count_active_for_owner(user.id),
                used_bytes_24h=self.repo.uploaded_bytes_since(
                    user.id, now - timedelta(hours=24)
                ),
                requested_bytes=reserve_bytes,
                max_queue_depth=self.cfg.max_queue_depth,
                max_active_per_user=self.cfg.max_active_jobs_per_user,
                quota_bytes=self.cfg.daily_upload_quota_mb * (1 << 20)
            ))

            # If admission rules reject the upload, roll back and raise the
            # appropriate application error.
            if denial is not None:
                self.s.rollback()
                self._deny(denial)

            # Create the job database object.
            job = Job(
                id=uuid.uuid4().hex,  # Generate a unique job ID.
                tenant_id=user.tenant_id,  # Associate the job with the user's tenant.
                owner_id=user.id,  # Record who owns the job.
                status=JobStatus.UPLOADING.value,  # Job is not ready for workers yet.
                created_at=now,  # Record creation time.
                title=form.title.strip(),  # Store cleaned meeting title.
                meeting_date=form.date.strip(),  # Store cleaned meeting date.
                location=form.location.strip(),  # Store cleaned meeting location.
                num_speakers=form.num_speakers,  # Expected number of speakers, if supplied.
                max_attempts=self.cfg.job_max_attempts,  # Maximum processing attempts.
                consent_recording=True,  # Recording consent was checked above.
                consent_voice_samples=form.voice_sample_consent,
                # Record explicit consent for using voice samples and saved speaker profiles.
                consent_at=now,  # Time at which consent was recorded.
                consent_ip=ip,  # IP address associated with the consent.
                upload_bytes=reserve_bytes,  # Reserve the expected upload size.
                idempotency_key=idempotency_key,  # Store the request's idempotency key.
                request_fingerprint=fingerprint,  # Store the request fingerprint.
            )

            # Add the job to the database session.
            self.repo.add(job)

            # Create the storage location for this job.
            self.storage.create(job.id)

            # Record the reservation in the audit log.
            self.audit.log(
                "job.reserve",
                user=user,
                resource=("job", job.id),
                ip=ip,
                detail={
                    "voice_samples": has_samples,
                    "reserved_bytes": reserve_bytes
                }
            )

            # Commit the job and audit record.
            # This also releases the admission lock.
            self.s.commit()

            # Return the newly reserved job.
            return Reservation(job, replayed=False)

        except IntegrityError:
            # A database uniqueness constraint may have fired because
            # another concurrent request used the same (owner, key).

            self.s.rollback()

            # If this was an idempotent request, look for the job created
            # by the competing request.
            if idempotency_key and (
                existing := self.repo.get_by_idempotency_key(user.id, idempotency_key)
            ):
                metrics.IDEMPOTENT_REPLAYS.inc()
                return Reservation(existing, replayed=True)

            # It wasn't a matching idempotent replay, so propagate the error.
            raise

        except BaseException:
            # Roll back on any other exception.
            # This prevents the admission lock/transaction being left open.
            self.s.rollback()
            raise

    # move the job into the queue
    # Validates the actual upload and moves the job to queued
    # After the upload finishes, the service
    # 1. Acquires the admission lock.
    # 2. Checks quota against actual uploaded bytes.
    # 3. Changes the status from UPLOADING to QUEUED
    # 4. Records the upload completion in the audit log.
    # 5. Commits the database transaction
    # 6. Dispatches the job to Celery

    # this one complete the job
    def finalize(
        self,
        job_id: str,
        *,
        user: User,
        source_name: str,
        samples: list[dict[str, str]],
        upload_bytes: int,
        media_seconds: float | None,
        ip: str | None
    ) -> Job:
        """
        Finalize an upload after the file has been received.

        Re-check actual uploaded bytes against the quota.
        Transition UPLOADING -> QUEUED.
        Commit the job before attempting broker dispatch.

        Once committed as QUEUED, the job is not deleted here if dispatch
        fails. A recovery process can attempt to dispatch it again.
        """

        # Current UTC timestamp.
        now = datetime.now(UTC)

        try:
            # Acquire the admission lock before checking actual quota usage.
            self.repo.acquire_admission_lock()

            # Calculate the user's previous 24-hour upload usage,
            # excluding this job's earlier reserved-byte entry.

            # this for validating if user still have the uploading limits
            others = self.repo.uploaded_bytes_since(
                user.id,
                now - timedelta(hours=24),
                exclude_job_id=job_id
            )

            # Check quota using the actual received upload size.
            if decide_actual_upload(
                others,
                upload_bytes,
                self.cfg.daily_upload_quota_mb * (1 << 20)
            ):
                metrics.UPLOAD_REJECTED.labels(Denial.QUOTA_EXCEEDED.value).inc()
                raise QuotaExceeded("Daily upload quota reached. Try again later.")

            # Move the job from UPLOADING to QUEUED.
            # This is a guarded state transition.

            # this is guarded state transition

            # it means the job should only move to QUEUED if it's current state is UPLOADING.

            # this is here we are using Database transaction
            moved = self.repo.transition(
                job_id,
                JobStatus.QUEUED,
                from_=[JobStatus.UPLOADING],
                source_name=source_name,
                samples=samples,
                upload_bytes=upload_bytes,
                media_seconds=media_seconds,
                dispatched_at=None
            )

            # If the state transition did not happen, the upload is no
            # longer in a valid state for finalization.
            if not moved:
                raise Conflict("This upload is no longer in progress.")

            # Record successful upload completion.
            self.audit.log(
                "job.upload_complete",
                user=user,
                resource=("job", job_id),
                ip=ip,
                detail={
                    "bytes": upload_bytes,
                    "seconds": media_seconds,
                    "samples": len(samples)
                }
            )
            # we are saving all the changes into the DB
            # Commit the queued job before contacting the broker.
            self.s.commit()

        except BaseException:
            # If finalization fails, attempt to remove the unqueued job
            # and its stored files.

            # this is our custom function that's handles rollback
            # this one also removing the job from job storage [ for that we are using extra function instead of rollback directly ]
            self.abort_creation(job_id)
            raise

        # Dispatch only after the database commit.
        self._dispatch(job_id)

        # Track successful job creation and actual uploaded bytes.
        metrics.JOBS_CREATED.inc()
        metrics.UPLOAD_BYTES.inc(upload_bytes)

        # Fetch the committed job.
        job = self.repo.get(job_id)

        # The job should exist because it was committed above.
        assert job is not None  # noqa: S101 - committed above

        return job

    # send the job to Celery
    # if dispatch succeeds, it updates dispatched_at and publishes a Redis stage event
    # if dispatch fails , it doesn't delete the job.

    # why ?
    # cos the broker might have received the message even through our application didn't receive confirmation. Deleting the job could leave an already-dispatched task without its database record.

    # Sends the job to the background worker through the dispatcher
    # sending a successfully committed MOM job to the background worker and updating its dispatch status
    def _dispatch(self, job_id: str) -> None:
        # Send the job to the background-task dispatcher.
        try:
            self.dispatcher.dispatch(job_id)

        except Exception:
            # Dispatch may have failed, or the broker may have accepted
            # the message but the acknowledgement may have been lost.
            #
            # Do not delete the job. A recovery sweep can retry dispatch.
            log.exception(
                "dispatch not confirmed; job stays queued for the recovery sweep",
                extra={"job_id": job_id}
            )

            metrics.DISPATCH_FAILURES.inc()
            return

        # Dispatch succeeded from the application's perspective.
        # Update dispatched_at only if the job is still QUEUED.
        self.repo.update(
            job_id,
            where_status=[JobStatus.QUEUED.value],
            dispatched_at=datetime.now(UTC)
        )

        # Commit the dispatch timestamp.
        self.s.commit()

        # Publish a queued-stage event to Redis for frontend progress updates.
        self.publisher.publish(
            job_id,
            "stage",
            stage="queued",
            label="Queued",
            progress=0.0
        )

    # Removes an upload that field before being queued
    def abort_creation(self, job_id: str) -> None:
        """
        Clean up a job whose upload/validation failed before it was queued.

        A job that is already QUEUED or RUNNING must not be deleted here.
        """

        # Clear any unfinished database transaction first.
        self.s.rollback()

        # Reload the job from the database.
        job = self.repo.get(job_id)

        # Only UPLOADING jobs can be removed by this cleanup method.
        # A queued/running job owns its row and files.
        if job is not None and job.status != JobStatus.UPLOADING.value:
            return

        try:
            # Remove files belonging to this job.
            self.storage.remove(job_id)

        finally:
            # If a job row exists, delete it and commit the deletion.
            if job is not None:
                self.s.delete(job)
                self.s.commit()

    # ------------------------------------------------------------------
    # READS
    # ------------------------------------------------------------------

    # below those two function for tenant isolation
    # cos our project supports multiple tenants
    # the repository performs the scoped lookup
    # this is important cos tenant isolation must apply to reading jobs not just creating them
    # Retrieves one authorized job
    def get(self, user: User, job_id: str) -> Job:
        # Admins can read jobs belonging to their tenant.
        # Non-admin users can read only their own jobs.
        owner = None if user.role == "admin" else user.id

        # Fetch the job while enforcing tenant and owner scope.
        job = self.repo.get_scoped(
            job_id,
            tenant_id=user.tenant_id,
            owner_id=owner
        )

        # Do not reveal jobs that don't exist or belong to another user/tenant.
        # UPLOADING jobs are also hidden from normal reads.
        if job is None or job.status == JobStatus.UPLOADING.value:
            raise NotFound("Job not found")

        return job

    def list(self, user: User, *, limit: int, offset: int) -> list[Job]:
        # Admins see jobs in their tenant.
        # Members see only their own jobs.
        owner = None if user.role == "admin" else user.id

        # Fetch a paginated, tenant-scoped list of jobs.
        return list(
            self.repo.list_scoped(
                tenant_id=user.tenant_id,
                owner_id=owner,
                limit=limit,
                offset=offset
            )
        )

    @staticmethod
    def to_out(job: Job) -> JobOut:
        # Convert a database Job model into the API response schema JobOut.
        return JobOut(
            id=job.id,
            status=job.status,
            stage=job.stage,
            stage_label=job.stage_label,
            progress=job.progress,
            error_message=job.error_message,
            attempts=job.attempts,
            title=job.title,
            meeting_date=job.meeting_date,
            location=job.location,
            created_at=job.created_at,
            finished_at=job.finished_at,
            expires_at=job.expires_at,

            # A job is considered purged if purged_at has a timestamp.
            purged=job.purged_at is not None,

            media_seconds=job.media_seconds,

            # The encrypted content field being present indicates availability.
            has_transcript=bool(job.transcript_enc),
            has_minutes=bool(job.minutes_enc),

            cancel_requested=job.cancel_requested,
            quality=job.quality,
        )

    @staticmethod
    def snapshot(job: Job) -> dict[str, Any]:
        # Return a lightweight representation of the current job state.
        # This is useful for Redis/SSE snapshot recovery.
        return {
            "status": job.status,
            "stage": job.stage,
            "label": job.stage_label,
            "progress": job.progress,
            "error": job.error_message,
            "has_transcript": bool(job.transcript_enc)
        }

    def _decrypt(self, token: str | None) -> str | None:
        # If there is no encrypted content, return None.
        if not token:
            return None

        try:
            # Decrypt the stored content using the configured FieldCipher.
            return self.cipher.decrypt(token)

        except DecryptionError as e:
            # Log a server-side error without exposing encryption details.
            log.error("stored content cannot be decrypted; encryption keys changed?")

            # Return an application-level error to the caller.
            raise DataUnavailable(
                "Stored content could not be decrypted. Contact your administrator."
            ) from e

    # retrieve meeting results
    # this method combines the output of our AI processing pipeline
    def result(self, user: User, job_id: str, ip: str | None) -> JobResult:
        # Fetch the job with tenant/owner authorization checks.
        job = self.get(user, job_id)

        # Do not return content that has already been purged.
        if job.purged_at is not None:
            raise Gone(
                "This meeting's data was deleted (retention policy or deletion request)."
            )

        # Decrypt the transcript, if one exists.
        transcript = self._decrypt(job.transcript_enc)

        # Minutes are optional until generated.
        minutes_out: MinutesOut | None = None

        # Decrypt the minutes JSON if present.
        if raw := self._decrypt(job.minutes_enc):
            # Parse the decrypted JSON string into a Python dictionary.
            stored = json.loads(raw)

            # Extract the nested minutes object.
            m = stored["minutes"]

            # Convert the stored dictionary into the API's MinutesOut schema.
            minutes_out = MinutesOut(
                summary=m["summary"],
                attendees=stored.get("attendees", []),
                discussion_points=m["discussion_points"],
                decisions=m["decisions"],

                # Convert each action-item dictionary into an ActionItemOut object.
                action_items=[
                    ActionItemOut(**a) for a in m["action_items"]
                ],

                verification_notes=m.get("verification_notes", [])
            )

        # Prepare a dictionary for speaker information.
        speakers: dict[str, SpeakerOut] = {}

        # Decrypt the speaker mapping if it exists.
        if raw := self._decrypt(job.speaker_map_enc):
            # Convert each speaker dictionary into a SpeakerOut object.
            speakers = {
                k: SpeakerOut(**v)
                for k, v in json.loads(raw).items()
            }

        # Record that the user viewed the job result.
        self.audit.log(
            "job.view_result",
            user=user,
            resource=("job", job.id),
            ip=ip
        )

        # Commit the audit record.
        self.s.commit()

        # Return job details, minutes, transcript and speaker information.
        return JobResult(
            job=self.to_out(job),
            minutes=minutes_out,
            transcript=transcript,
            speakers=speakers
        )

    def minutes_markdown(
        self,
        user: User,
        job_id: str,
        ip: str | None
    ) -> tuple[str, str]:

        # Fetch the authorized job.
        job = self.get(user, job_id)

        # Reject access if the content has been purged.
        if job.purged_at is not None:
            raise Gone("This meeting's data was deleted.")

        # Decrypt the stored minutes.
        raw = self._decrypt(job.minutes_enc)

        # If no minutes exist, return a not-found error.
        if raw is None:
            raise NotFound("Minutes are not available for this job")

        # Parse the stored JSON.
        stored = json.loads(raw)

        # Convert the stored minutes dictionary into a Minutes domain object,
        # then render it as Markdown.
        md = render_markdown(
            Minutes.from_dict(stored["minutes"]),
            {
                "title": job.title,
                "date": job.meeting_date,
                "location": job.location
            },
            stored.get("attendees", [])
        )

        # Record that the user downloaded the minutes.
        self.audit.log(
            "job.download_minutes",
            user=user,
            resource=("job", job.id),
            ip=ip
        )

        # Commit the audit record.
        self.s.commit()

        # Return the job ID and rendered Markdown.
        return job.id, md

    def transcript_text(
        self,
        user: User,
        job_id: str,
        ip: str | None
    ) -> tuple[str, str]:

        # Fetch the authorized job.
        job = self.get(user, job_id)

        # Reject access if the data has been purged.
        if job.purged_at is not None:
            raise Gone("This meeting's data was deleted.")

        # Decrypt the transcript.
        text = self._decrypt(job.transcript_enc)

        # Reject the request if there is no transcript.
        if text is None:
            raise NotFound("Transcript is not available for this job")

        # Record the transcript download in the audit log.
        self.audit.log(
            "job.download_transcript",
            user=user,
            resource=("job", job.id),
            ip=ip
        )

        # Commit the audit record.
        self.s.commit()

        # Return the job ID and transcript text.
        return job.id, text

    # ------------------------------------------------------------------
    # ACTIONS
    # ------------------------------------------------------------------
    def retry(self, user: User, job_id: str, ip: str | None) -> Job:
        """Requeue a failed job only when its required media artifacts remain available."""

        # Reuse the normal tenant/owner-scoped lookup.
        job = self.get(user, job_id)

        if job.status != JobStatus.ERROR.value:
            raise Conflict("Only failed jobs can be retried.")

        if job.purged_at is not None:
            raise Gone("This meeting's data was deleted.")

        now = datetime.now(UTC)
        if job.expires_at is not None and job.expires_at <= now:
            raise Gone("This failed job has expired. Upload the recording again.")

        checkpoint_recovery = False
        if job.attempts >= job.max_attempts:
            recovery_already_used = self.s.scalar(
                select(AuditLog.id)
                .where(
                    AuditLog.action == "job.checkpoint_recovery_requested",
                    AuditLog.resource_type == "job",
                    AuditLog.resource_id == job.id,
                )
                .limit(1)
            )
            if (
                not job.transcript_enc
                or not job.speaker_map_enc
                or recovery_already_used is not None
            ):
                raise Conflict("The maximum processing attempts have been used.")
            checkpoint_recovery = True

        # The pipeline retains normalized audio after a failure so it can resume
        # without requiring the already securely-deleted original recording.
        job_dir = self.storage.path(job.id)
        wav_path = job_dir / "meeting.wav"
        source_path = job_dir / job.source_name

        if not wav_path.is_file() and not source_path.is_file():
            raise Conflict(
                "The recording needed for retry is unavailable. Please upload it again."
            )

        # Each sample can be resumed from its normalized WAV or rebuilt from
        # the retained original sample. Partial conversion must not make a
        # recoverable job permanently unretryable.
        for index, sample in enumerate(job.samples or []):
            sample_wav = job_dir / f"sample_{index}.wav"
            sample_source = job_dir / sample["file"]
            if not sample_wav.is_file() and not sample_source.is_file():
                raise Conflict(
                    "A required voice sample is unavailable. Please upload the recording and samples again."
                )

        # This is a guarded ERROR -> QUEUED transition. The database WHERE
        # condition prevents two concurrent retry requests from both winning.
        moved = self.repo.transition(
            job.id,
            JobStatus.QUEUED,
            from_=[JobStatus.ERROR],
            **({"max_attempts": job.attempts + 1} if checkpoint_recovery else {}),
            stage=None,
            stage_label="Queued",
            progress=0.0,
            error_message=None,
            finished_at=None,
            expires_at=None,
            dispatched_at=None,
            heartbeat_at=None,
            worker_id=None,
            cancel_requested=False,
        )
        if not moved:
            self.s.rollback()
            raise Conflict("This job changed state. Refresh it and try again.")

        self.audit.log(
            "job.checkpoint_recovery_requested" if checkpoint_recovery else "job.retry_requested",
            user=user,
            resource=("job", job.id),
            ip=ip,
            detail={
                "previous_attempts": job.attempts,
                **({"one_time_checkpoint_recovery": True} if checkpoint_recovery else {}),
            },
        )
        self.s.commit()

        # As with initial upload, a dispatch failure leaves the job QUEUED;
        # the existing recovery sweep can dispatch it later.
        self._dispatch(job.id)
        self.s.refresh(job)
        return job

    # this one for cancellation
    def cancel(self, user: User, job_id: str, ip: str | None) -> Job:
        """
        Queued job:
            Cancel immediately if it has not started.

        Running job:
            Set a cancellation request for the worker to observe
            at its next checkpoint.

        Finished job:
            No status change.

        Guarded database updates protect against completion/cancellation
        races.
        """

        # Fetch the authorized job.
        job = self.get(user, job_id)

        # Capture the cancellation timestamp.
        now = datetime.now(UTC)

        # Retry up to three times if the job changes state concurrently.
        for _ in range(3):

            # If the job is already terminal, no cancellation transition is needed.
            if job.status in _TERMINAL:
                break

            # Try to cancel a job that has not started processing.
            if self.repo.cancel_if_not_started(job.id, now):

                # Refresh the SQLAlchemy object to see the latest database values.
                self.s.refresh(job)

                # Purge the job's data and record the cancellation.
                purge_job(
                    self.s,
                    self.storage,
                    job,
                    now=now,
                    audit=self.audit,
                    reason="cancelled_before_start",
                    user=user
                )

                # Publish the terminal cancellation event.
                self.publisher.publish(job.id, "cancelled")

                # Increment the cancelled-job metric.
                metrics.JOBS_FINISHED.labels("cancelled").inc()

                break

            # If immediate cancellation did not apply, request cancellation.
            # The worker should stop at its next cancellation checkpoint.
            if self.repo.request_cancel(job.id):
                self.publisher.publish(
                    job.id,
                    "stage",
                    stage=job.stage,
                    label="Cancelling…",
                    progress=job.progress
                )

                break

            # Neither operation succeeded.
            # The job may have changed state concurrently.
            # Refresh and retry with its latest state.
            self.s.refresh(job)

        # Record the cancellation request/action.
        self.audit.log(
            "job.cancel",
            user=user,
            resource=("job", job.id),
            ip=ip
        )

        # Commit the state changes and audit record.
        self.s.commit()

        # Refresh the job object after committing.
        self.s.refresh(job)

        return job

    # remove completed job data
    # canceling and deleting are two different things
    def delete(self, user: User, job_id: str, ip: str | None) -> None:
        # Fetch the authorized job.
        job = self.get(user, job_id)

        # Only terminal jobs can be deleted.
        # A running job must be cancelled first.
        if job.status not in _TERMINAL:
            raise Conflict("The job is still in progress. Cancel it first.")

        # Avoid repeating a purge if the job is already purged.
        if job.purged_at is None:

            # Delete/purge the job's stored data and record the action.
            purge_job(
                self.s,
                self.storage,
                job,
                now=datetime.now(UTC),
                audit=self.audit,
                reason="user_request",
                user=user
            )

            # Commit the purge and its database changes.
            self.s.commit()
