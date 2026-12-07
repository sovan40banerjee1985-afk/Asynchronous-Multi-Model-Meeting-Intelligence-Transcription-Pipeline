"""
this module initializes the FastAPI application

this main work is to create and connect all shared resources:

1. Database connection and session factory
2. Redis client
3. Rate Limiter
4. File storage
5. Encryption service
6. Celery dispatcher
7. Event publisher
8. Middleware
9. API routes
10. Static frontend files
11. Application startup and shutdown

The architectural pattern used here is called a Composition Root: one central place where application dependencies are created and connected.
"""
from __future__ import annotations

"""Application factory.

Run with:
uvicorn app.main:create_app --factory

All shared resources are created here and stored on app.state,
so tests and other entry points can build an app with different settings.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Import API routers. Each router groups related endpoints.
from app.api.routes import admin, auth, health, jobs, speakers

from app.core.config import Settings, get_settings
from app.core.crypto import FieldCipher
from app.core.errors import install_error_handlers
from app.core.logging import setup_logging
from app.core.bodylimit import BodyLimitMiddleware
from app.core.middleware import AppMiddleware
from app.core.proxy import parse_networks
from app.core.telemetry import init_otel, init_sentry

# Database setup.
from app.db.base import make_engine, make_session_factory

# Sync and async Redis clients.
from app.infra.redis import make_async_redis, make_redis

# Application services.
from app.services.dispatch import CeleryDispatcher
from app.services.events import EventPublisher
from app.services.ratelimit import RateLimiter
from app.services.storage import JobStorage


# Locate the static frontend directory relative to this Python file.
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    # Use explicitly supplied settings (useful in tests),
    # or load the normal application settings.
    settings = settings or get_settings()

    # Configure application logging.
    setup_logging(
        settings.log_level,
        settings.log_json,
        "mom-api",
    )

    # Initialize error monitoring for the API.
    init_sentry(settings)

    # Ensure application data directories exist.
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    # Create the jobs directory with restricted permissions where supported.
    settings.jobs_dir.mkdir(
        parents=True,
        exist_ok=True,
        mode=0o700,
    )

    # Create the SQLAlchemy database engine.
    engine = make_engine(settings.database_url)

    # Create a synchronous Redis client.
    redis_sync = make_redis(settings.redis_url)

    # FastAPI lifespan manages startup and shutdown resource handling.
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        log.info(
            "api starting",
            extra={"env": settings.env},
        )

        # Application serves requests while execution is between yield.
        yield

        # Close resources when the application shuts down.
        await app.state.async_redis.aclose()
        redis_sync.close()
        engine.dispose()

    # Construct the FastAPI application.
    app = FastAPI(
        title="Meeting Minutes",
        version="2.0.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )

    # ---------------------------------------------------------
    # Shared resources: the composition root
    # ---------------------------------------------------------

    # Import Celery without directly importing the ML pipeline here.
    from app.worker.celery_app import celery_app

    # Store configuration and dependencies on app.state.
    app.state.settings = settings
    # Lazy registry: the speaker embedding model is loaded only when a profile is registered.

    # Parse configured trusted proxy networks.
    app.state.trusted_networks = parse_networks(
        settings.trusted_proxies
    )

    # Create a reusable SQLAlchemy session factory.
    app.state.session_factory = make_session_factory(engine)

    # Store synchronous Redis client.
    app.state.redis = redis_sync

    # Create asynchronous Redis client for async API operations.
    app.state.async_redis = make_async_redis(settings.redis_url)

    # Rate limiter uses the synchronous Redis client.
    app.state.limiter = RateLimiter(redis_sync)

    # Storage manager for meeting recordings and temporary files.
    app.state.storage = JobStorage(
        settings.jobs_dir,
        settings.secure_delete_passes,
    )

    # Encryption service for sensitive database fields.
    app.state.cipher = FieldCipher(
        settings.encryption_key_list
    )

    # Dispatcher sends jobs to Celery.
    app.state.dispatcher = CeleryDispatcher(celery_app)

    # Publisher writes job events to Redis Streams.
    app.state.publisher = EventPublisher(
        redis_sync,
        settings.event_stream_maxlen,
        ttl_seconds=(
            settings.default_retention_hours + 24
        ) * 3600,
    )

    # ---------------------------------------------------------
    # Middleware
    # ---------------------------------------------------------

    # Reject oversized upload requests.
    app.add_middleware(
        BodyLimitMiddleware,
        upload_path="/api/jobs",
        upload_limit=settings.max_request_mb * (1 << 20) + (1 << 20),
        upload_limits={
            "/api/speakers": settings.max_sample_mb * (1 << 20) + (1 << 20),
        },
    )

    # Application-level middleware:
    # request IDs, security headers and other shared behavior.
    app.add_middleware(
        AppMiddleware,
        settings=settings,
    )

    # Add CORS only when origins have been configured.
    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_credentials=False,
            allow_methods=[
                "GET",
                "POST",
                "PATCH",
                "DELETE",
            ],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "Last-Event-ID",
            ],
        )

    # Register centralized exception handlers.
    install_error_handlers(app)

    # Register the API routers.
    for r in (
        health.router,
        auth.router,
        admin.router,
        jobs.router,
        speakers.router,
    ):
        app.include_router(r)

    # ---------------------------------------------------------
    # Static frontend
    # ---------------------------------------------------------

    # Mount frontend assets if the static directory exists.
    if STATIC_DIR.exists():
        app.mount(
            "/static",
            StaticFiles(directory=STATIC_DIR),
            name="static",
        )

        # Serve index.html at the root URL.
        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(
                STATIC_DIR / "index.html",
                headers={"Cache-Control": "no-cache"},
            )

    # Initialize OpenTelemetry instrumentation for FastAPI and SQLAlchemy.
    init_otel(
        settings,
        app=app,
        engine=engine,
    )

    # Return the fully configured FastAPI application.
    return app
