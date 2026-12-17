# this Authentication Router
# handles authentication LifeCycles
# 1. Public application configuration
# 2. Organisation (tenant) registration
# 3. User login
# 4. Access-token refresh
# 5. Retrieving the currently authenticated user's profile

# this one focus on identiry, authentication , token management and protection against brute-force attacks

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from app.api.deps import (
    current_user, # Retrieves authenticated user
      get_auth_service, # Provides authentication service
        get_client_ip, # Gets client IP
          get_db, # Provides database session
            get_limiter, # Provides rate limiter
              get_settings, # Provides application settings
                rate_limit_ip, # Limit request by IP
)
from app.core import metrics # app monitoring
from app.core.config import Settings # Config management
from app.core.security import create_access_token
from app.core.errors import RateLimited # Custom rate-limit exception
from app.db.models import Tenant, User # DB models
from app.schemas.auth import (LoginRequest, # Login request schema
                               MeOut, # Current user response schema
                                 RegisterRequest, # Registration request schema
                                   TokenResponse) # authentication response schema
from app.services.auth import AuthService # Authentication business logic
from app.services.ratelimit import RateLimiter # rate-limiting implementation

# Note that this router uses both rate_limit_ip and RateLimiter why ?
# They protect different dimensions of the authentication system

# /api/auth <- prefix
# this one not have require_admin dependency unlike Admin Router
# cos Registration and login must be accessible to unauthenticated users
# different endpoint have different authentication requirements
router = APIRouter(prefix="/api/auth", tags=["auth"])

# This endpoint exposes selected public application settings
# The frontend can use this to decide whether to display the registration form
# why use get_settings ?
# Instead of hardcoding config inside the endpoint , the application obtains it from a centralized configuration object

# This follows the principle of configuration-driven development
# important security consideration: only expose settings intended to be public. Never return database credentials , JWT secrets , internal service URLs or private configuration
@router.get("/config")
def public_config(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {"registration_open": settings.allow_public_registration}

# Register organisation
# this one creates organisation rather than simply creating a user
# when a organisation register we create tenant_id and Administrator created and assigned to tenant 101 and Auth token returned
# the registration becomes the organisation administrator
# why rate-limit registration in dependency ?
# this protects the registration endpoint against automated account creation
@router.post("/register", response_model=TokenResponse, status_code=201,
             dependencies=[Depends(rate_limit_ip("register", limit_attr="rl_register_per_hour", window_s=3600))])
def register(body: RegisterRequest, response: Response, svc: AuthService = Depends(get_auth_service),
             ip: str | None = Depends(get_client_ip),
             settings: Settings = Depends(get_settings)) -> TokenResponse:
    # register -> rate-limit namespace
    # rl-register-per-hour: configuration key
    # the actual request count depends on how your dependency reads the configguration
    """Create a new organisation (tenant); the registrant becomes its administrator."""
    user = svc.register_tenant(tenant_name=body.tenant_name, email=body.email, password=body.password, ip=ip)
    # using cos this appears to generate a token after registration so that the new user can immediately access authnticated endpoints without logging in again
    # the exact token type and lifecycle depend on the implementation of refresh()
    token, exp = create_access_token(settings, user_id=user.id, tenant_id=user.tenant_id, role=user.role)
    refresh_token = svc.issue_refresh(user)
    response.set_cookie("mom_refresh", refresh_token, httponly=True, secure=settings.env == "prod",
                        samesite="strict", path="/api/auth", max_age=settings.refresh_token_days * 86400)
    return TokenResponse(access_token=token, expires_at=exp)

# this is the most security-sensitive endpoint in this router
# this endpoint implements two-dimensional rate limiting
# why ?
# suppose our application only limits requests by IP address
# An attacker has a botnet containing 100 diff ip address
# each IP sends login attempts against the same account
# An IP-based limiter might not stop the attack cos every IP has its own request counter
# our code adds another limiter based on the account email
# so we are implementing Two-layer login protection
@router.post("/login", response_model=TokenResponse,
             dependencies=[Depends(rate_limit_ip("login", limit_attr="rl_login_per_min", window_s=60))])
def login(body: LoginRequest, response: Response, svc: AuthService = Depends(get_auth_service), ip: str | None = Depends(get_client_ip),
          limiter: RateLimiter = Depends(get_limiter), settings: Settings = Depends(get_settings)) -> TokenResponse:
    # second limiter keyed by account, so a botnet spreading guesses over many IPs is still throttled
    # f"login:email:{...}" -> Creates a unique identifer for the account's login rate limit
    # settings.rl_login_per_min -> The maximum number of permitted attempts, assuming the limiter interprets this setting as a request limit
    # ok -> whether the request is allowed
    # retry -> how long the client should wait before retrying
    ok, retry = limiter.hit(f"login:email:{body.email.lower()}", settings.rl_login_per_min, 60)
    # if limit is exceeded
    # two things going to happend
    # 1. A prometheus-style metric is incremented
    # 2. A custom exception is raised
    if not ok:
        # this one helps us to monitor how often rate limiting occurs
        # like we can build grafana dashboard showing rejected login attempts over time
        # things we can improve:
        # account-based limiting can also be abused to lock out legitimate users. Consider progressive delays, monitoring and additional abuse detection
        metrics.RATE_LIMITED.labels("login_email").inc()
        raise RateLimited(retry)
    _, token, exp, refresh_token = svc.login(email=body.email, password=body.password, ip=ip)
    response.set_cookie("mom_refresh", refresh_token, httponly=True, secure=settings.env == "prod",
                        samesite="strict", path="/api/auth", max_age=settings.refresh_token_days * 86400)
    return TokenResponse(access_token=token, expires_at=exp)


# Refresh token endpoint
# this one genrates a new access token for an authenticated user
@router.post("/refresh", response_model=TokenResponse)
# Depends(current_user) -> means the endpoint requires a valid authenticated user according to current_user
# if current_user only accepts an unexpired access token ,an expired token cannot reach this endpoint
# A conventional refresh-token architecture instead uses a separate refresh credential, typically with rotation and server-side revocation tracking
def refresh(request: Request, response: Response, svc: AuthService = Depends(get_auth_service),
            settings: Settings = Depends(get_settings)) -> TokenResponse:
    # when the token expires ,the user needs a way to obtain a new one without entering their password every timr
    # our below implementation needs to be inspected to establish whether tis is a genuine refresh token or simply issuing another access token to currently auth user
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    expected = str(request.base_url).rstrip("/")
    if (origin and origin.rstrip("/") != expected) or (not origin and referer and not referer.startswith(expected + "/")):
        raise HTTPException(status_code=403, detail="Cross-origin refresh rejected")
    raw = request.cookies.get("mom_refresh")
    if not raw:
        raise HTTPException(status_code=401, detail="Refresh credential required")
    token, exp, rotated = svc.refresh(raw)
    response.set_cookie("mom_refresh", rotated, httponly=True, secure=settings.env == "prod",
                        samesite="strict", path="/api/auth", max_age=settings.refresh_token_days * 86400)
    return TokenResponse(access_token=token, expires_at=exp)


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, svc: AuthService = Depends(get_auth_service),
           settings: Settings = Depends(get_settings)) -> Response:
    svc.revoke_refresh(request.cookies.get("mom_refresh"))
    response.delete_cookie("mom_refresh", path="/api/auth", httponly=True,
                           secure=settings.env == "prod", samesite="strict")
    response.status_code = 204
    return response
# for production:
# 1. Refesh token rotation
# 2. Token-family reuse detection
# 3. Logout and revocation
# 4. Secure storage of refresh credentials
# 5. Revalidation of user status and permissions


# Current user profile
# this one for retrieving current auth user info
# lets understand current_user
# this is a dependency that presumably
# 1. Extracts the authentication credential from the request
# 2. Validates the token
# 3. Extract the user identity
# 4. Retrieves the user from the DB
# 5. Returns User obj
# Behavior depends on implementation
@router.get("/me", response_model=MeOut)
def me(user: User = Depends(current_user), db: Session = Depends(get_db)) -> MeOut:
    # why retrieve the tenant ?
    # cos the frontend needs both user info and organisation info
    # rather than requiring another API request to retrieve the organisation name and retention policy , this endpoint returns them together
    # like useful for building a dashboard
    tenant = db.get(Tenant, user.tenant_id)
    # assert tenant is not None  # noqa: S101 - FK guarantees it
    if tenant is None:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=404,
            detail="Tenant not found"
        )
    return MeOut(id=user.id, email=user.email, role=user.role, tenant_id=user.tenant_id, is_active=user.is_active,
                 created_at=user.created_at, tenant_name=tenant.name, retention_hours=tenant.retention_hours)


# don't add -> 1. Public registration enforcement
# 2. Refresh token architecture
# 3. Rate-limiter atomicity
# 4. Account enumeration
# 5. Registration transactions
# 6. IP spoofing
# 7. Account Lifecycle
