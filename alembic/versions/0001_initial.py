"""initial schema: tenants, users, jobs, audit_log

Revision ID: 0001
Revises:
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

DT = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "tenants",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("retention_hours", sa.Integer, nullable=False),
        sa.Column("created_at", DT, nullable=False),
    )
    op.create_table(
        "users",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("tenant_id", sa.String(32), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("email", sa.String(320), nullable=False, unique=True),
        sa.Column("password_hash", sa.String(100), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False),
        sa.Column("created_at", DT, nullable=False),
        sa.Column("last_login_at", DT, nullable=True),
    )
    op.create_index("ix_users_tenant_id", "users", ["tenant_id"])

    op.create_table(
        "jobs",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("tenant_id", sa.String(32), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("owner_id", sa.String(32), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("stage", sa.String(16), nullable=True),
        sa.Column("stage_label", sa.String(120), nullable=True),
        sa.Column("progress", sa.Float, nullable=False),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("attempts", sa.Integer, nullable=False),
        sa.Column("max_attempts", sa.Integer, nullable=False),
        sa.Column("cancel_requested", sa.Boolean, nullable=False),
        sa.Column("worker_id", sa.String(100), nullable=True),
        sa.Column("created_at", DT, nullable=False),
        sa.Column("dispatched_at", DT, nullable=True),
        sa.Column("started_at", DT, nullable=True),
        sa.Column("heartbeat_at", DT, nullable=True),
        sa.Column("finished_at", DT, nullable=True),
        sa.Column("expires_at", DT, nullable=True),
        sa.Column("purged_at", DT, nullable=True),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("meeting_date", sa.String(40), nullable=False),
        sa.Column("location", sa.String(200), nullable=False),
        sa.Column("num_speakers", sa.Integer, nullable=True),
        sa.Column("source_name", sa.String(80), nullable=False),
        sa.Column("samples", sa.JSON, nullable=False),
        sa.Column("upload_bytes", sa.BigInteger, nullable=False),
        sa.Column("media_seconds", sa.Float, nullable=True),
        sa.Column("consent_recording", sa.Boolean, nullable=False),
        sa.Column("consent_voice_samples", sa.Boolean, nullable=False),
        sa.Column("consent_at", DT, nullable=True),
        sa.Column("consent_ip", sa.String(64), nullable=True),
        sa.Column("transcript_enc", sa.Text, nullable=True),
        sa.Column("minutes_enc", sa.Text, nullable=True),
        sa.Column("speaker_map_enc", sa.Text, nullable=True),
        sa.Column("quality", sa.JSON, nullable=True),
        sa.Column("model_versions", sa.JSON, nullable=True),
    )
    op.create_index("ix_jobs_tenant_created", "jobs", ["tenant_id", "created_at"])
    op.create_index("ix_jobs_owner_created", "jobs", ["owner_id", "created_at"])
    op.create_index("ix_jobs_status_heartbeat", "jobs", ["status", "heartbeat_at"])
    op.create_index("ix_jobs_expires", "jobs", ["expires_at"])

    op.create_table(
        "audit_log",
        sa.Column("id", sa.BigInteger().with_variant(sa.Integer, "sqlite"), primary_key=True, autoincrement=True),
        sa.Column("at", DT, nullable=False),
        sa.Column("tenant_id", sa.String(32), nullable=True),
        sa.Column("user_id", sa.String(32), nullable=True),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("resource_type", sa.String(32), nullable=True),
        sa.Column("resource_id", sa.String(64), nullable=True),
        sa.Column("ip", sa.String(64), nullable=True),
        sa.Column("detail", sa.JSON, nullable=True),
    )
    op.create_index("ix_audit_tenant_at", "audit_log", ["tenant_id", "at"])


def downgrade() -> None:
    op.drop_table("audit_log")
    op.drop_table("jobs")
    op.drop_table("users")
    op.drop_table("tenants")
