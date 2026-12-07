"""persistent, encrypted speaker profiles

Revision ID: 0003
Revises: 0002
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "speaker_profiles",
        sa.Column("id", sa.String(length=32), primary_key=True),
        sa.Column("tenant_id", sa.String(length=32), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("owner_id", sa.String(length=32), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name_enc", sa.Text(), nullable=False),
        sa.Column("embedding_enc", sa.Text(), nullable=False),
        sa.Column("model_fingerprint", sa.String(length=300), nullable=False),
        sa.Column("sample_seconds", sa.Float(), nullable=False),
        sa.Column("consent_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_speaker_profiles_tenant_id", "speaker_profiles", ["tenant_id"])
    op.create_index("ix_speaker_profiles_owner_id", "speaker_profiles", ["owner_id"])
    op.create_index("ix_speaker_profiles_owner", "speaker_profiles", ["tenant_id", "owner_id"])


def downgrade() -> None:
    op.drop_index("ix_speaker_profiles_owner", table_name="speaker_profiles")
    op.drop_index("ix_speaker_profiles_owner_id", table_name="speaker_profiles")
    op.drop_index("ix_speaker_profiles_tenant_id", table_name="speaker_profiles")
    op.drop_table("speaker_profiles")
