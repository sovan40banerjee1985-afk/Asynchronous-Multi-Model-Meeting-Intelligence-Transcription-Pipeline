
# its responsibility is to record security-sensitive actions and acess to important resources, such as user activity and tennat activity or acess to meeting data

# important design decision here is that audit records are written using the same database transaction as the operation being audited

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import AuditLog, User
from app.db.repositories import AuditRepository


class AuditService:
    """Append-only record of access to sensitive data and security-relevant actions.
    Written in the caller's transaction, so a rolled-back action leaves no false record."""

    # Receives an exisitng SQLAlchemy Session
    # Passess that session to AuditRepository
    # Stores the repository in self.repo
    def __init__(self, session: Session) -> None:
        # Receive the SQLAlchemy database session from the caller.
        # Create the repository using that same session.
        self.repo = AuditRepository(session)

    # it accepts information about an event and creates an AuditLog record

    # at --> Current UTC timestamp
    # tenant_id  ---> Current user's tenant ID
    # user_id ---> Current user's ID
    # action ---> job.created
    # resource_type ---> job
    # resource_id ---> Created job'd ID
    # ip ---> 192.168.1.10
    # detail ---> Additional event information
    def log(self, action: str, *, user: User | None = None, tenant_id: str | None = None,
            user_id: str | None = None, resource: tuple[str, str] | None = None, ip: str | None = None,
            detail: dict[str, Any] | None = None) -> None:

        # Record one audit event in the database.
        # action: what happened, e.g. "job.created" or "user.login".
        #
        # user: optional User object associated with the event.
        # tenant_id/user_id: alternative way to provide IDs when no User object is available.
        #
        # resource: optional tuple containing (resource_type, resource_id).
        # ip: optional IP address associated with the request.
        # detail: optional dictionary containing additional event information.

        self.repo.add(AuditLog(
            # Create a new AuditLog database model instance.

            at=datetime.now(UTC),
            # Record the current UTC timestamp.

            tenant_id=user.tenant_id if user else tenant_id,
            # If a User object is supplied, take its tenant ID.
            # Otherwise, use the explicitly supplied tenant_id.

            user_id=user.id if user else user_id,
            # If a User object is supplied, take its user ID.
            # Otherwise, use the explicitly supplied user_id.

            action=action,
            # Store the action being recorded.

            resource_type=resource[0] if resource else None,
            # First element of the resource tuple, if provided.

            resource_id=resource[1] if resource else None,
            # Second element of the resource tuple, if provided.

            ip=ip,
            # Store the request's IP address, if available.

            detail=detail,
            # Store additional structured information about the event.
        ))
