

# define our Pydantic schemas for authentication , users , tenants and audit logs

# These schemas control what data our API accepts from cleint and what data it retunrs in API reponse

# example:
# 1. When someone registers, RegisterRequest -> validates their input
# 2. When someone logs in, LoginRequest validates their credentials
# 3. When login succeed, TokenResponse define the response format
# 4. When an API returns user information, UserOut defines its structure

from __future__ import annotations

from datetime import datetime
from typing import Literal

# Pydantic provides data validation and serialization.
from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    field_validator,
)

# Shared base schema for ORM-compatible output.
from app.schemas.common import ORMModel

# Custom password-strength validation function.
from app.core.security import validate_password_strength


# Shared password validation
class _PasswordMixin(BaseModel):
    # Password must contain between 1 and 200 characters.
    password: str = Field(
        min_length=1,
        max_length=200
    )

    @field_validator("password")
    @classmethod
    def _strong(cls, v: str) -> str:
        # Run custom password-strength validation.
        # The walrus operator stores the result in problem.
        if (problem := validate_password_strength(v)) is not None:

            # Reject the password if validation returns an error.
            raise ValueError(problem)

        # Return the validated password.
        return v


# Validates registation input
class RegisterRequest(_PasswordMixin):
    # Tenant or organization name.
    # Must contain between 2 and 200 characters.
    tenant_name: str = Field(
        min_length=2,
        max_length=200
    )

    # EmailStr validates email address format.
    email: EmailStr


class LoginRequest(BaseModel):
    # Email address supplied during login.
    email: EmailStr

    # Password must not be empty and cannot exceed 200 characters.
    # This schema does not run the custom password-strength validator.
    password: str = Field(
        min_length=1,
        max_length=200
    )


class TokenResponse(BaseModel):
    # JWT or other access token returned after successful login.
    access_token: str

    # Token type is restricted to the literal value "bearer".
    token_type: Literal["bearer"] = "bearer"

    # Token expiration timestamp, represented as an integer.
    expires_at: int


# Define user response
class UserOut(ORMModel):
    # Public user information returned by the API.
    id: str
    email: str
    role: str
    tenant_id: str
    is_active: bool
    created_at: datetime


# Defines current-user response with trnant details
class MeOut(UserOut):
    # Inherits all fields from UserOut.
    # Adds information about the current user's tenant.
    tenant_name: str
    retention_hours: int


# Validates new user creation
class CreateUserRequest(_PasswordMixin):
    # Email address for the new user.
    email: EmailStr

    # Only admin or member roles are accepted.
    # Default role is member.
    role: Literal["admin", "member"] = "member"


# Validates user updates
class UpdateUserRequest(BaseModel):
    # Optional account activation status.
    # None means no value was supplied or no update is requested.
    is_active: bool | None = None

    # Optional role update.
    # Only admin or member are accepted when provided.
    role: Literal["admin", "member"] | None = None


# Defines tenant response
class TenantOut(ORMModel):
    # Public tenant information.
    id: str
    name: str
    retention_hours: int


# Validates tenant retention updates
class UpdateTenantRequest(BaseModel):
    # Retention period must be between 1 hour and 365 days.
    retention_hours: int = Field(
        ge=1,
        le=24 * 365
    )


# Defines audit log response
class AuditOut(ORMModel):
    # Unique audit record ID.
    id: int

    # Date and time when the action occurred.
    at: datetime

    # User who performed the action.
    # None is allowed for system-generated actions.
    user_id: str | None

    # Name of the action performed.
    action: str

    # Type of resource affected.
    resource_type: str | None

    # ID of the affected resource.
    resource_id: str | None

    # IP address associated with the action.
    ip: str | None

    # Additional structured information about the action.
    detail: dict[str, object] | None
