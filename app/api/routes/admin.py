"""
    This Admin Router for managing users,tenats and audit logs in a multi-tenant application
"""


from __future__ import annotations

from fastapi import (APIRouter, # Groups related API endpoint
                      Depends, # Dependency injection
                        Query,# Query paramter validation 
                        HTTPException) 
from sqlalchemy.orm import Session # SQLAlchemy database session

from app.api.deps import get_auth_service, get_client_ip, get_db, rate_limit_user, require_admin
from app.db.models import Tenant, User
from app.db.repositories import (AuditRepository, # Retrieves audit records
                                  UserRepository) # Retrieves users
from app.schemas.auth import (
    AuditOut, CreateUserRequest, TenantOut, UpdateTenantRequest, UpdateUserRequest,
      UserOut, # Validates and serializes user response
)
from app.services.auth import AuthService # Handles business logic

# /api/admin/*** <- every endpoint supports after admin
# tags -> used for grouping those under admin in Swagger documentation
router = APIRouter(prefix="/api/admin", tags=["admin"],
                   dependencies=[Depends(require_admin), Depends(rate_limit_user("api", limit_attr="rl_api_per_min", window_s=60))])


# List users
# Things that's happnds:
# 1. Client sends request
# 2. FastAPI validates the administrator
# 3. get_db provides a database session
# 4. Repo retrieves users belonging to the administrator's tenant
# 5. Each database model is converted into Pydantic response model
# 6. FastAPI serializes the response into JSON
@router.get("/users", response_model=list[UserOut])
def list_users(admin: User = Depends(require_admin), db: Session = Depends(get_db)) -> list[UserOut]:
    # why list_of_tenant(admin.tenant_id) 
    # this is called tenant isolation
    # the tenant ID comes from the authenticated administrator not from a user-controlled query parameter
    # this is important security boundary
    return [UserOut.model_validate(u) for u in UserRepository(db).list_for_tenant(admin.tenant_id)]


# This is Create user
# this service should handle password hashing , tenant assignment , role validation database persistence and audit logging
# and never store password in plaintext
@router.post("/users", response_model=UserOut, status_code=201)
                    # validates incoming JSON
def create_user(body: CreateUserRequest,
                 admin: User = Depends(require_admin),
                 # Handles user creation logic
                svc: AuthService = Depends(get_auth_service),
                # captures the client's IP address
                  ip: str | None = Depends(get_client_ip)) -> UserOut:
    return UserOut.model_validate(svc.create_user(admin, email=body.email, password=body.password, role=body.role, ip=ip))


# this one for update user
# the service must verify that the target user belongs to the admin's tenant
# it should also prevent privilege escalation such as unauthorized role changes
@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(user_id: str, body: UpdateUserRequest, admin: User = Depends(require_admin),
                svc: AuthService = Depends(get_auth_service), ip: str | None = Depends(get_client_ip)) -> UserOut:
    return UserOut.model_validate(svc.update_user(admin, user_id, is_active=body.is_active, role=body.role, ip=ip))

# this one for getting tenant information
@router.get("/tenant", response_model=TenantOut)
def get_tenant(admin: User = Depends(require_admin), db: Session = Depends(get_db)) -> TenantOut:
    # This one Retrieves a tenant using it's primary key
    tenant = db.get(Tenant, admin.tenant_id)
    # this one for checking if tenant exists
    # assert tenant is not None  # noqa: S101
    # Assertions can be disabled when Python runs with optimization (-O) they should not be used for runtime business validation
    if tenant is None:
        raise HTTPException(
            status_code=404,
            detail="Tenant not found")
    return TenantOut.model_validate(tenant)

# Update tenant retention
# this changes how long completed meetings are retained before deleteion
# this is data-retention policy
# The service should enforce valid retention limits and ensure deletion happens reliably. if secure deletion is promised, the implementation must account for backups and replicas aso other retained copies too
@router.patch("/tenant", response_model=TenantOut)
def update_tenant(body: UpdateTenantRequest, admin: User = Depends(require_admin),
                  svc: AuthService = Depends(get_auth_service), ip: str | None = Depends(get_client_ip)) -> TenantOut:
    """Set how long finished meetings are kept before they are securely deleted."""
    return TenantOut.model_validate(svc.set_retention(admin, body.retention_hours, ip))


# Audit log
# this endpoint retrieves audit records
# limit -> number of records to retrieve
# before_id -> Retrieves records before a given ID
# ge -> greater than or equal
# le -> less than or equal
# this is a form of pagination , specifically cursor-syle pagination if the repo uses before_id as a cursor
# why not retrieve all audit records ?
# cos large querues can consume memory and increase DB load and slow down API response
@router.get("/audit", response_model=list[AuditOut])
def audit_log(admin: User = Depends(require_admin), db: Session = Depends(get_db),
              limit: int = Query(100, ge=1, le=500), before_id: int | None = Query(None)) -> list[AuditOut]:
    return [AuditOut.model_validate(a) for a in AuditRepository(db).list_for_tenant(admin.tenant_id, limit, before_id)]
