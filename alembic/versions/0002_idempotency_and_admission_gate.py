"""idempotency keys on jobs + admission gate row

Revision ID: 0002
Revises: 0001
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("idempotency_key", sa.String(64), nullable=True))
    op.add_column("jobs", sa.Column("request_fingerprint", sa.String(64), nullable=True))
    op.create_index("uq_jobs_owner_idempotency", "jobs", ["owner_id", "idempotency_key"], unique=True)

    gate = op.create_table(
        "admission_gate",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("counter", sa.BigInteger, nullable=False, server_default="0"),
    )
    op.bulk_insert(gate, [{"id": 1, "counter": 0}])


def downgrade() -> None:
    op.drop_table("admission_gate")
    op.drop_index("uq_jobs_owner_idempotency", table_name="jobs")
    op.drop_column("jobs", "request_fingerprint")
    op.drop_column("jobs", "idempotency_key")
