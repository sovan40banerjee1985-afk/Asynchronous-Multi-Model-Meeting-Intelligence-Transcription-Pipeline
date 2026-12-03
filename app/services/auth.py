
"""Registration, login and user administration. Everything is tenant-scoped."""
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy.orm import Session

from app.core import metrics
from app.core.config import Settings
from app.core.errors import Conflict, Forbidden, NotFound, Unauthorized
from app.core.security import create_access_token, hash_password, verify_password
from app.db.models import Tenant, User
from app.db.repositories import TenantRepository, UserRepository
from app.services.audit import AuditService

# Handles user registration, login, token refresh,
# user administration and tenant retention settings.
#
# Dependencies:
# 1. UserRepository and TenantRepository -> database access
# 2. AuditService -> security-related audit records
# 3. security.py -> password hashing and JWT creation
# 4. Settings -> application configuration
# 5. metrics -> authentication event tracking


class AuthService:

    # init database repositories , settings and audit service
    def __init__(self, session: Session, settings: Settings, audit: AuditService) -> None:
        # Receive the database session, application settings and audit service.
        self.s, self.cfg, self.audit = session, settings, audit

        # Initialize repositories using the same database session.
        self.users, self.tenants = UserRepository(session), TenantRepository(session)

    # Create a tenant and its first adminstrator
    def register_tenant(self, *, tenant_name: str, email: str, password: str, ip: str | None) -> User:
        # Register a new tenant and create its first user (admin).

        if not self.cfg.allow_public_registration:
            # Stop registration if public registration is disabled.
            raise Forbidden("Public registration is disabled. Ask an administrator to create your account.")

        email = email.lower()
        # Normalize the email address to lowercase.

        if self.users.get_by_email(email):
            # Prevent registration with an email that already exists.
            raise Conflict("An account with this email already exists")

        now = datetime.now(UTC)
        # Generate one UTC timestamp for the tenant and user creation times.

        tenant = self.tenants.add(Tenant(
            name=tenant_name.strip(),
            # Remove leading/trailing whitespace from the tenant name.

            retention_hours=self.cfg.default_retention_hours,
            # Use the configured default data-retention period.

            created_at=now
            # Record when the tenant was created.
        ))

        user = self.users.add(User(
            tenant_id=tenant.id,
            # Associate the new user with the newly created tenant.

            email=email,
            # Store the normalized email.

            role="admin",
            # The first user of the tenant becomes its administrator.

            created_at=now,
            # Record user creation time.

            password_hash=hash_password(password, self.cfg.bcrypt_rounds)
            # Hash the password before storing it.
            # Never store the original plaintext password.
        ))

        self.audit.log("auth.register", user=user, ip=ip, detail={"tenant": tenant.id})
        # Add an audit event for tenant registration.

        self.s.commit()
        # Commit the tenant, user and audit record together.

        metrics.AUTH_EVENTS.labels("register").inc()
        # Increment the registration counter metric.

        return user
        # Return the newly created user.

    # checks credentials, records loginf activity and generates an access token
    def login(self, *, email: str, password: str, ip: str | None) -> tuple[User, str, int]:
        # Authenticate a user and return the user, access token and expiry.

        user = self.users.get_by_email(email.lower())
        # Find the user using a normalized email address.
        # This returns a User object or None.

        ok = verify_password(password, user.password_hash if user else None)
        # Verify the supplied password against the stored password hash.
        # If the user does not exist, pass None to the verification function.
        # The comment describes the intended constant-ish-time behavior.

        if not (ok and user and user.is_active):
            # Reject invalid credentials or an inactive account.

            self.audit.log(
                "auth.login_failed",
                user_id=user.id if user else None,
                tenant_id=user.tenant_id if user else None,
                ip=ip
            )
            # Record the failed login attempt.
            # If no account exists, the user and tenant IDs are None.

            self.s.commit()
            # Save the failed-login audit record.

            metrics.AUTH_EVENTS.labels("login_failed").inc()
            # Increment the failed-login metric.

            raise Unauthorized("Incorrect email or password")
            # Return an authentication error.
            # The same message is used for missing users and incorrect passwords.

        user.last_login_at = datetime.now(UTC)
        # Update the user's last successful login timestamp.

        self.audit.log("auth.login", user=user, ip=ip)
        # Record the successful login.

        self.s.commit()
        # Save the last-login update and audit record.

        metrics.AUTH_EVENTS.labels("login").inc()
        # Increment the successful-login metric.

        token, exp = create_access_token(
            self.cfg,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role=user.role
        )
        # Generate an access token containing user, tenant and role information.
        # exp represents the token expiration value returned by this function.

        return user, token, exp
        # Return the authenticated user, access token and expiration.

    # generates another access token for a supplied user
    def refresh(self, user: User) -> tuple[str, int]:
        # Generate a new access token for the supplied user.

        return create_access_token(
            self.cfg,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role=user.role
        )
        # Return the new token and its expiration.
        # This method does not commit or write an audit record.

    # ---- admin operations (caller must already be an admin of `admin.tenant_id`)

    # Allows an administrator to create a user in their tenant
    def create_user(self, admin: User, *, email: str, password: str, role: str, ip: str | None) -> User:
        # Allow an administrator to create another user in their tenant.

        email = email.lower()
        # Normalize the new user's email.

        if self.users.get_by_email(email):
            # Reject an email address that already exists.
            raise Conflict("An account with this email already exists")

        user = self.users.add(User(
            tenant_id=admin.tenant_id,
            # New user belongs to the administrator's tenant.

            email=email,
            # Store normalized email.

            role=role,
            # Assign the requested role.

            created_at=datetime.now(UTC),
            # Record account creation time.

            password_hash=hash_password(password, self.cfg.bcrypt_rounds)
            # Hash the password before storing it.
        ))

        self.audit.log(
            "admin.user_create",
            user=admin,
            resource=("user", user.id),
            ip=ip,
            detail={"role": role}
        )
        # Record that this administrator created a user.
        # Notice that the audit actor is the admin, not the newly created user.

        self.s.commit()
        # Commit the new user and audit record.

        return user

    # allows an administrator to update a user's role or active status
    def update_user(self, admin: User, user_id: str, *, is_active: bool | None, role: str | None,
                    ip: str | None) -> User:
        # Allow an administrator to change another user's status or role.

        target = self.users.get(user_id)
        # Find the user being updated.

        if target is None or target.tenant_id != admin.tenant_id:
            # Reject missing users and users belonging to another tenant.
            # Both cases return the same response to avoid revealing cross-tenant accounts.
            raise NotFound("User not found")

        if target.id == admin.id and (is_active is False or (role is not None and role != "admin")):
            # Prevent an administrator from deactivating or demoting their own account.
            raise Conflict("You cannot deactivate or demote your own account")

        if is_active is not None:
            # Update account activation status only if a value was supplied.
            target.is_active = is_active

        if role is not None:
            # Update the user's role only if a value was supplied.
            target.role = role

        self.audit.log(
            "admin.user_update",
            user=admin,
            resource=("user", target.id),
            ip=ip,
            detail={"is_active": is_active, "role": role}
        )
        # Record which user was updated and the supplied changes.

        self.s.commit()
        # Save the user changes and audit event.

        return target
        # Return the updated user.

    # Changes the tenant's data-reteention period
    def set_retention(self, admin: User, hours: int, ip: str | None) -> Tenant:
        # Allow an administrator to change their tenant's retention period.

        tenant = self.tenants.get(admin.tenant_id)
        # Find the tenant to which the administrator belongs.

        if tenant is None:  # pragma: no cover - FK guarantees this
            # Defensive check: the code expects the foreign key relationship
            # to guarantee that this tenant exists.
            raise NotFound("Tenant not found")

        tenant.retention_hours = hours
        # Update how long the tenant's data should be retained.

        self.audit.log(
            "admin.retention_update",
            user=admin,
            resource=("tenant", tenant.id),
            ip=ip,
            detail={"retention_hours": hours}
        )
        # Record the retention setting change.

        self.s.commit()
        # Save the tenant update and audit event.

        return tenant
        # Return the updated tenant.
