
"""FastAPI dependencies: the composition root.

A composition root is the place where application components are
connected together.

For example:
- A JobService needs a database session.
- It also needs storage, a dispatcher, a publisher and an audit service.
- This file provides those dependencies.

Services receive their collaborators explicitly instead of
creating them internally. This makes the code easier to test and maintain.
"""

from __future__ import annotations

# Callable: represents a function or callable object.
# Iterator: used for generator-based dependencies such as get_db().
from collections.abc import Callable, Iterator

# Depends: tells FastAPI to resolve a dependency before calling an endpoint.
# Request: provides access to the current HTTP request and app.state.
from fastapi import Depends, Request

# HTTPBearer extracts a Bearer token from the Authorization header.
# HTTPAuthorizationCredentials contains the extracted token.
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

# SQLAlchemy database session.
from sqlalchemy.orm import Session

from app.core import metrics, proxy
from app.core.config import Settings
from app.core.errors import Forbidden, RateLimited, Unauthorized
from app.core.security import decode_access_token
from app.db.base import session_scope
from app.db.models import User
from app.infra.media import MediaLimits
from app.services.audit import AuditService
from app.services.auth import AuthService
from app.services.jobs import JobService
from app.services.ratelimit import RateLimiter


# this file works as middle man of providing things [ dependency needed ] for running a code [ instead of creating things every times ]


# Extracts a Bearer token from the Authorization header.
# auto_error=False means FastAPI won't automatically return an error
# when the header is missing. We handle that ourselves in current_user().
_bearer = HTTPBearer(auto_error=False)

# This endpoint need application config
def get_settings(request: Request) -> Settings:
    # Settings are initialized during application startup and stored
    # in app.state. This dependency makes them available to endpoints
    # and other dependencies.
    return request.app.state.settings


# Endpoints need DB sessions and sessions must be closed safely
def get_db(request: Request) -> Iterator[Session]:
    # Create a new SQLAlchemy session for this request/dependency scope.
    s: Session = request.app.state.session_factory()

    try:
        # Yield gives the session to the endpoint or service.
        yield s
    finally:
        # Always close the session, even if an exception occurs.
        # This releases the database connection back to the connection pool.
        s.close()


# Endpoints need  trustworthy client IP for rate-limiting
def get_client_ip(request: Request) -> str | None:
    # Get the IP address of the direct connection to our application.
    peer = request.client.host if request.client else None

    # If the direct peer is a trusted proxy, proxy.client_ip()
    # can use X-Forwarded-For to identify the original client.
    # Untrusted clients must not be allowed to spoof their IP
    # by supplying their own forwarding header.
    ip = proxy.client_ip(
        peer,
        request.headers.get("x-forwarded-for"),
        request.app.state.trusted_networks
    )

    # Limit the length of the returned value.
    return ip[:64] if ip else None


# Endpoints need to know who is making the request
def current_user(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings)
) -> User:
    """
    Authenticate the request and return a detached User object.

    A separate short-lived database session is used here.
    This is particularly useful for SSE endpoints because authentication
    doesn't require keeping a database session open for the stream's lifetime.

    The database is checked for the user's current active status and role.
    """

    # No Authorization: Bearer token was supplied.
    if creds is None:
        raise Unauthorized()

    # Verify the JWT and extract its claims.
    # Invalid, expired or incorrectly signed tokens return None.
    claims = decode_access_token(settings, creds.credentials)

    if claims is None:
        raise Unauthorized("Invalid or expired token")

    # Open a short-lived session to retrieve the latest user information.
    with session_scope(request.app.state.session_factory) as s:

        # Load the user using the ID stored in the token.
        user = s.get(User, claims.user_id)

        # Reject users who:
        # 1. Do not exist.
        # 2. Have been deactivated.
        # 3. Belong to a different tenant than the token claims.
        if (
            user is None
            or not user.is_active
            or user.tenant_id != claims.tenant_id
        ):
            raise Unauthorized("Invalid or expired token")

        # Detach the user from the SQLAlchemy session.
        # The returned object can be used after this session closes.
        s.expunge(user)

    return user


# Admin endpoints must reject orinary users
def require_admin(user: User = Depends(current_user)) -> User:
    # First authenticate the user.
    # Then check whether their database role is admin.
    if user.role != "admin":
        raise Forbidden("Administrator access required")

    return user

# Endpoints need access to the shared rate limiter
def get_limiter(request: Request) -> RateLimiter:
    # Return the shared rate limiter initialized during application startup.
    return request.app.state.limiter


# Prevent excessive requests from one IP
def rate_limit_ip(
    *scope: str,
    limit_attr: str,
    window_s: int
) -> Callable[..., None]:

    # this one for validate the attribute when creating the dependency
    if limit_attr not in Settings.model_fields:
        raise ValueError(f"Unknown rate-limit setting: {limit_attr}")


    if window_s <= 0:
        raise ValueError("window_s must be positive")

    # This creates a reusable FastAPI dependency.
    # Example: rate_limit_ip("login", limit_attr="login_limit", window_s=60)
    def dep(
        ip: str | None = Depends(get_client_ip),
        limiter: RateLimiter = Depends(get_limiter),
        settings: Settings = Depends(get_settings)
    ) -> None:

        # add a check for missing client IP

        # Create a rate-limit key using the scope and client IP.
        # getattr reads the configured limit from Settings.
        scope_key = ":".join(scope)
        ok, retry = limiter.hit(
            f"{scope_key}:ip:{proxy.limiter_key(ip)}",
            getattr(settings, limit_attr),
            window_s
        )

        # If the request exceeds the configured limit:
        if not ok:
            # Increment the Prometheus metric for rate-limited requests.
            metrics.RATE_LIMITED.labels(scope).inc()

            # Return an HTTP 429 through the application's error handling.
            raise RateLimited(retry)

    return dep


# Prevents excessive requests from one authenticated user
def rate_limit_user(
    *scope: str,
    limit_attr: str,
    window_s: int
) -> Callable[..., None]:

    # This dependency limits requests per authenticated user,
    # rather than per IP address.
    def dep(
        user: User = Depends(current_user),
        limiter: RateLimiter = Depends(get_limiter),
        settings: Settings = Depends(get_settings)
    ) -> None:

        # Use the user's database ID to build a unique rate-limit key.
        # this one using for readable redis keys make debugging and monitoring easier
        scope_key = ":".join(scope)
        ok, retry = limiter.hit(
            f"{scope_key}:user:{user.id}",
            getattr(settings, limit_attr),
            window_s
        )

        if not ok:
            metrics.RATE_LIMITED.labels(scope).inc()
            raise RateLimited(retry)

    return dep


# Creates an audit service using the DB sessions
def get_audit(db: Session = Depends(get_db)) -> AuditService:
    # Construct an AuditService using the current database session.
    # It can then write audit records through this session.
    return AuditService(db)


# Creates an authentication service with its required dependencies
def get_auth_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    audit: AuditService = Depends(get_audit)
) -> AuthService:

    # Build AuthService with all its required collaborators.
    # The service doesn't need to know how FastAPI dependencies work.
    return AuthService(db, settings, audit)


# Create a job service with its required dependencies
def get_job_service(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    audit: AuditService = Depends(get_audit)
) -> JobService:

    # Add type clarity to infrastructure dependency
    
    # Infrastructure objects were initialized during application startup
    # and stored in app.state.
    st = request.app.state

    # Inject the database session and other collaborators into JobService.
    # This keeps the service independent of FastAPI's Request object.
    return JobService(
        session=db,
        settings=settings,
        storage=st.storage,
        cipher=st.cipher,
        dispatcher=st.dispatcher,
        publisher=st.publisher,
        audit=audit
    )


# Provides configured media-processing limits
def get_media_limits(
    settings: Settings = Depends(get_settings)
) -> MediaLimits:

    # Construct media-processing limits from application configuration.
    # For example, maximum file size, duration or other media constraints,
    # depending on what MediaLimits.from_settings() defines.
    return MediaLimits.from_settings(settings)
