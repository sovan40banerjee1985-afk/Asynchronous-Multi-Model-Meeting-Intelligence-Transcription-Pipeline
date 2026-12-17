"""ORM models. Sensitive content (transcript, minutes, speaker names) is stored encrypted (`*_enc`)."""
from __future__ import annotations

# this our all the models files

# now includes six application tables
# 1. Tenant   ---> stores organizations or customers
# 2. User  ----> stores user accounts
# 3. Job  ---> Stores meeting-processing jobs and their results
# 4. AuditLog ----> records important application activities
# 5. AdmissionGate --> controls concurrent job admission

"""ORM models.

Sensitive content such as transcripts, meeting minutes and speaker names
is stored in encrypted columns ending with _enc.
"""

import uuid
from datetime import datetime
from typing import Any

# SQLAlchemy database column types and database constraints.
from sqlalchemy import (
    JSON, BigInteger, Boolean, Float, ForeignKey,
    Index, Integer, String, Text
)

# ORM tools for defining model attributes and relationships.
from sqlalchemy.orm import Mapped, mapped_column, relationship

# Shared SQLAlchemy model foundation and custom UTC datetime type.
from app.db.base import Base, UtcDateTime


# Generate a unique random ID whenever a new record needs an ID.
def _id() -> str:
    return uuid.uuid4().hex


# ============================================================
# TENANT MODEL
# Database table: tenants
# ============================================================

class Tenant(Base):
    __tablename__ = "tenants"

    # Unique identifier for each organization.
    # String(32) allows a 32-character UUID hex value.
    # primary_key=True makes this the table's primary key.
    # default=_id automatically generates an ID when needed.
    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=_id
    )

    # Organization or company name.
    name: Mapped[str] = mapped_column(String(200))

    # How long the tenant's data should be retained, in hours.
    # Default retention period is 24 hours.
    retention_hours: Mapped[int] = mapped_column(
        Integer,
        default=24
    )

    # Date and time when the tenant was created.
    # UtcDateTime ensures timezone-aware UTC handling.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)

    # ORM relationship: one tenant can have multiple users.
    # back_populates connects this relationship to User.tenant.
    users: Mapped[list[User]] = relationship(
        back_populates="tenant"
    )


# ============================================================
# USER MODEL
# Database table: users
# ============================================================

class User(Base):
    __tablename__ = "users"

    # Unique user identifier.
    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=_id
    )

    # Foreign key connecting this user to an organization.
    # CASCADE means deleting the referenced tenant also deletes
    # referencing users at the database level.
    # index=True helps queries that filter by tenant_id.
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"),
        index=True
    )

    # User's email address.
    # unique=True prevents duplicate email values.
    email: Mapped[str] = mapped_column(
        String(320),
        unique=True
    )

    # Stores the bcrypt password hash, never the plain password.
    password_hash: Mapped[str] = mapped_column(String(100))

    # User's role in the application.
    # Default role is member; admin users have elevated permissions.
    role: Mapped[str] = mapped_column(
        String(16),
        default="member"
    )

    # Indicates whether the account is active.
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True
    )

    # Account creation timestamp.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)

    # Last successful login timestamp.
    # nullable=True means this field can be NULL.
    last_login_at: Mapped[datetime | None] = mapped_column(
        UtcDateTime,
        nullable=True
    )

    # ORM relationship: access the tenant associated with this user.
    # This is the reverse side of Tenant.users.
    tenant: Mapped[Tenant] = relationship(
        back_populates="users"
    )


class RefreshToken(Base):
    """Hashed, single-use refresh credentials grouped by login family."""
    __tablename__ = "refresh_tokens"
    __table_args__ = (Index("ix_refresh_tokens_family", "family_id"),)

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    family_id: Mapped[str] = mapped_column(String(32), nullable=False)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime, index=True)
    consumed_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    replaced_by_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    password_hash_at_issue: Mapped[str] = mapped_column(String(100))


# ============================================================
# JOB MODEL
# Database table: jobs
# Stores meeting uploads, processing state and results.
# ============================================================

class Job(Base):
    __tablename__ = "jobs"

    # Define database indexes and constraints for this table.
    __table_args__ = (

        # Helps retrieve a tenant's jobs ordered by creation time.
        Index("ix_jobs_tenant_created", "tenant_id", "created_at"),

        # Helps retrieve a user's jobs ordered by creation time.
        Index("ix_jobs_owner_created", "owner_id", "created_at"),

        # Helps find jobs by status and worker heartbeat.
        Index("ix_jobs_status_heartbeat", "status", "heartbeat_at"),

        # Helps find jobs by expiration time.
        Index("ix_jobs_expires", "expires_at"),

        # Prevents the same non-NULL idempotency key from being
        # reused by the same owner.
        Index(
            "uq_jobs_owner_idempotency",
            "owner_id",
            "idempotency_key",
            unique=True
        ),
    )

    # Unique identifier for each meeting-processing job.
    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=_id
    )

    # Organization that owns this job.
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE")
    )

    # User who submitted the meeting-processing job.
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE")
    )

    # ---------------- JOB LIFECYCLE ----------------

    # Current job state.
    # Example: uploading, queued, processing, completed or failed.
    status: Mapped[str] = mapped_column(
        String(16),
        default="uploading"
    )

    # Current internal processing stage.
    # NULL means no specific stage is currently recorded.
    stage: Mapped[str | None] = mapped_column(
        String(16),
        nullable=True
    )

    # Human-readable description of the current stage.
    stage_label: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True
    )

    # Processing progress, represented as a floating-point value.
    # Example: 0.5 means 50% if the application uses that convention.
    progress: Mapped[float] = mapped_column(
        Float,
        default=0.0
    )

    # Error information if job processing fails.
    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    # Number of processing attempts made so far.
    attempts: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    # Maximum permitted processing attempts.
    max_attempts: Mapped[int] = mapped_column(
        Integer,
        default=3
    )

    # Indicates whether the user requested cancellation.
    cancel_requested: Mapped[bool] = mapped_column(
        Boolean,
        default=False
    )

    # Identifies the worker currently processing the job.
    worker_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    # ---------------- TIMESTAMPS ----------------

    # When the job was created.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)

    # When the job was dispatched to the queue.
    dispatched_at: Mapped[datetime | None] = mapped_column(
        UtcDateTime,
        nullable=True
    )

    # When a worker started processing.
    started_at: Mapped[datetime | None] = mapped_column(
        UtcDateTime,
        nullable=True
    )

    # Last worker heartbeat, used to detect stale workers.
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        UtcDateTime,
        nullable=True
    )

    # When processing finished.
    finished_at: Mapped[datetime | None] = mapped_column(
        UtcDateTime,
        nullable=True
    )

    # When the job is scheduled to expire.
    expires_at: Mapped[datetime | None] = mapped_column(
        UtcDateTime,
        nullable=True
    )

    # When the job's data was purged.
    purged_at: Mapped[datetime | None] = mapped_column(
        UtcDateTime,
        nullable=True
    )

    # ---------------- REQUEST PARAMETERS ----------------

    # Meeting title.
    title: Mapped[str] = mapped_column(
        String(200),
        default=""
    )

    # Meeting date supplied with the request.
    meeting_date: Mapped[str] = mapped_column(
        String(40),
        default=""
    )

    # Meeting location.
    location: Mapped[str] = mapped_column(
        String(200),
        default=""
    )

    # Number of speakers, if known.
    num_speakers: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    # Server-generated stored filename.
    source_name: Mapped[str] = mapped_column(
        String(80),
        default=""
    )

    # JSON data containing sample information.
    # Example: [{"name": "...", "file": "..."}].
    # The comment says this is scrubbed during data purging.
    samples: Mapped[list[Any]] = mapped_column(
        JSON,
        default=list
    )

    # Number of uploaded bytes.
    # During upload, this can reserve the expected upload size
    # against the tenant's quota.
    # At finalization, it is replaced with the actual received size.
    upload_bytes: Mapped[int] = mapped_column(
        BigInteger,
        default=0
    )

    # Client-supplied idempotency key, if present.
    idempotency_key: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True
    )

    # Fingerprint of the original request, used to detect
    # whether a repeated idempotency key represents the same request.
    request_fingerprint: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True
    )

    # Duration of the uploaded media in seconds.
    media_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    # ---------------- CONSENT ----------------

    # Whether the user consented to recording processing.
    consent_recording: Mapped[bool] = mapped_column(
        Boolean,
        default=False
    )

    # Whether the user consented to voice samples.
    consent_voice_samples: Mapped[bool] = mapped_column(
        Boolean,
        default=False
    )

    # When consent was recorded.
    consent_at: Mapped[datetime | None] = mapped_column(
        UtcDateTime,
        nullable=True
    )

    # IP address from which consent was recorded.
    consent_ip: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True
    )

    # ---------------- ENCRYPTED RESULTS ----------------

    # Encrypted transcript text.
    transcript_enc: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    # Encrypted JSON containing structured meeting minutes.
    minutes_enc: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    # Encrypted JSON mapping speaker identities or matches.
    speaker_map_enc: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    # ---------------- NON-SENSITIVE METADATA ----------------

    # JSON containing quality measurements or evaluation results.
    quality: Mapped[dict[str, Any] | None] = mapped_column(
        JSON,
        nullable=True
    )

    # JSON containing versions of the models used during processing.
    model_versions: Mapped[dict[str, Any] | None] = mapped_column(
        JSON,
        nullable=True
    )




# ============================================================
# PERSISTENT SPEAKER PROFILE MODEL
# Database table: speaker_profiles
# Stores encrypted names and encrypted speaker embeddings.
# ============================================================

class SpeakerProfile(Base):
    __tablename__ = "speaker_profiles"

    __table_args__ = (
        Index("ix_speaker_profiles_owner", "tenant_id", "owner_id"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    tenant_id: Mapped[str] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )

    # Both the display name and numerical voice embedding are sensitive.
    name_enc: Mapped[str] = mapped_column(Text)
    embedding_enc: Mapped[str] = mapped_column(Text)

    # Embeddings are only comparable when generated by the same model version.
    model_fingerprint: Mapped[str] = mapped_column(String(300))
    sample_seconds: Mapped[float] = mapped_column(Float)
    consent_at: Mapped[datetime] = mapped_column(UtcDateTime)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime)


# ============================================================
# AUDIT LOG MODEL
# Database table: audit_log
# Records important application activities.
# ============================================================

class AuditLog(Base):
    __tablename__ = "audit_log"

    # Helps retrieve audit events for a tenant in time order.
    __table_args__ = (
        Index("ix_audit_tenant_at", "tenant_id", "at"),
    )

    # Auto-incrementing numeric primary key.
    # SQLite uses Integer for its autoincrement primary-key behavior,
    # while other supported databases use BigInteger.
    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True
    )

    # Time when the activity occurred.
    at: Mapped[datetime] = mapped_column(UtcDateTime)

    # Tenant associated with the activity, if known.
    tenant_id: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True
    )

    # User associated with the activity, if known.
    user_id: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True
    )

    # Name of the action performed.
    # Example: login, job_created or job_deleted.
    action: Mapped[str] = mapped_column(String(64))

    # Type of resource affected, such as user or job.
    resource_type: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True
    )

    # Identifier of the affected resource.
    resource_id: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True
    )

    # IP address associated with the activity.
    ip: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True
    )

    # Additional structured information stored as JSON.
    detail: Mapped[dict[str, Any] | None] = mapped_column(
        JSON,
        nullable=True
    )


# ============================================================
# ADMISSION GATE MODEL
# Database table: admission_gate
# Coordinates concurrent job-admission decisions.
# ============================================================

class AdmissionGate(Base):
    """
    A single row (id=1) whose row lock serializes admission decisions.

    The application can lock this row before checking queue capacity,
    per-user limits and upload quotas.
    """

    __tablename__ = "admission_gate"

    # The application expects a single shared gate row with ID 1.
    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    # Counter associated with the admission gate.
    counter: Mapped[int] = mapped_column(
        BigInteger,
        default=0
    )
