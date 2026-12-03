from __future__ import annotations

import json
import secrets
import time

from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import (CONTENT_TYPE_LATEST, # Prometheus response content type
                                generate_latest) # Generate Promethus metrics output
from sqlalchemy import text # Executes SQL statements

from app.api.deps import (get_settings, # Loads application settings
                           require_admin) # Admin authentication
from app.core import metrics # application metrics
from app.core.config import Settings # config model
from app.core.errors import (Forbidden, # Custom 403 exception
                              ServiceUnavailable) # Custom 503 exception
from app.db.base import session_scope # Manages DB session lifecycle
from app.db.models import User # User DB model
from app.db.repositories import JobRepository # Retrieves job statics
from app.domain.entities import JobStatus # Job status enumeration

# Router config
# unlike our Admin Router the router doesn't hav global authentication dependencies
# this's important cos infrastructure health checks often need to be accessed by orchestrators without user authentication
# however, sensitive monitoring endpoints should still be protected
router = APIRouter(tags=["health"])

# this is for Health, Readiness , Worker Monitoring and Prometheus Metrics Router
# this one focus on infrastructure health , application availability and background worker monitoring and observability 

# Liveness endpoint
# this is one of the simplest but most important production endpoints
# Liveness answers -> is the application process alive and responding ?
# this endpoint doesn't check PostgreSQL , redis or external services
# why ?
# here we are using a concept called Liveness and Readiness
@router.get("/healthz")
def liveness() -> dict[str, str]:
    """Process is up. Never touches dependencies, so a DB outage does not restart-loop the API."""
    return {"status": "ok"}


# Readiness endpoint
# this checks whether the applicatuion is ready to receive traffic
# it's checks two dependencies
# PosgreSQL and Redis
@router.get("/readyz")
async def readiness(request: Request) -> dict[str, str]:
    """Ready to serve: database and Redis are reachable."""
    from starlette.concurrency import run_in_threadpool

    def check_db() -> None:
        # This is a context manager that manager that manages the lifecycle of a database session
        # this context manager should handle:
        # 1. Creating or obtaining a session
        # 2. Committing or rolling back as appropriate
        # 3. Closing the session
        # for a read-only health check , no explicit write transaction is needed
        with session_scope(request.app.state.session_factory) as s:
            # this is a lightweight DB health check
            # what it's do?
            # 1. A DB connection can be obtained
            # 2. The database can execute a simple query

            # 3. The connection is usable
            # it's doesn't check whether every table exists or whether our application-specific queries work
            s.execute(text("SELECT 1"))

    try:
        # our endpoint is asynchronous
        # but SQLAlchemy's regualr Session is synchronous
        # if u execute synchronous DB operations directly inside an async endpoint , the operation blocks the event loop while waiting for the DB
        # this can prevent other asynchronous tasks from making progress
        # to handle those kind of problem we used this kind of thing
        # offloads the synchronous DB work to a worker thread
        await run_in_threadpool(check_db)
        # Unlike the synchronous SQLAlchemy session, this is an asynchronous Redis operation
        # it can be awaited without blocking the event loop while waiting for Redis
        await request.app.state.async_redis.ping()
    # this one handle Exception handling
    except Exception as e:
        # if either dependency check fails, the endpoint retunrs a service-unavailable error through our custom exception handler
        raise ServiceUnavailable("Not ready") from e
        # from e -> preserves the original eception as the cause, which is useful fo debugging ans logging
        # Production improvement:
        # Add timeouts to both dependency checks. Otherwise a slow DB or redis server could make readiness check hang. Also consider avoiding excessive simultaneous checks during an outage 
    return {"status": "ready"}


# Worker health endpoint
# this endpoint retrieves the health status of background workers
# our code suggests that workers periodically publish their health information into Redis.
# we store the health report into redis
# Each key stores a JSON value

# why redis using ?
# Redis is commonly used for fast shared state between istributed services
# Our API and background workers can communicate indirectly through Redis
# like:
# 1. Worker publishes its health status
# 2. API retrieves the status
# 3. Admin views worker health through a dashboard

# Depends(require_admin) 
# Worker health information can reveal:
# 1. Model versions
# 2. GPU memory usage
# 3. Internal worker names
# 4. Infrastructure information
# So the endpoint is restricted to administrators
# important production issue: stale worker health

# imagine a worker crashes but its Redis key remains

# Solution: Heartbeats and TTL
# A worker should periodically update its heartbeat and refresh the Redis key's expiration
@router.get("/api/health/workers")
async def workers(request: Request, _: User = Depends(require_admin)) -> dict[str, object]:
    """Last self-reported health of each worker (models loaded, GPU memory, model versions)."""
    r = request.app.state.async_redis
    found: dict[str, object] = {}
    # Redis provides two common ways to find keys
    # KEYS and SCAN <- see about this
    # SCAN <- this one recommed one in production
    async for key in r.scan_iter(match="mom:worker:*", count=100):
        raw = await r.get(key)
        if raw:
            # That becomes the worker identifies inour response
            # json.loads() <- redis retunrs the stored value, generally as bytes or a string depending on client configuration
            # converts JSON into Python objects
            found[key.split(":", 2)[2]] = json.loads(raw)
    return {"workers": found, "count": len(found), "checked_at": int(time.time())}


# Prometheus metrics endpoint
# this endpoint exposes application metrics in Prometheus format
# Prometheus periodically scrapes this endpoint and stores the collected measurements
# things it's might collects:
# 1. HTTP rquest count
# 2. Request latency
# 3. Failed login attempts
# 4. Rate-limited requests
# 5. Job counts
# 6. Background worker metrics

# incude_in_schema=False
# htis prevents the endpoint from appearing in the generated OpenAPI/Sqagger doc
# this does not secure the endpoint, Access protection must be implemented separately
@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics(request: Request, settings: Settings = Depends(get_settings)) -> Response:
    # our metrics_token is presumably a Pydantic secret type, such as SecretStr
    # this retrieve the actual secret value
    token = settings.metrics_token.get_secret_value()
    if token:
        # Removes the Bearer prefix
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ")
        # Performs a constant-time comparison designed to avoid timing-based information leakage when comparing secrets
        if not secrets.compare_digest(supplied, token):
            # things to consider-> 
            # 1. when metrics_token is empty, authentication is skipped entriely
            # therefore, our deployment config must ensure that the endpoint is not unintentionally exposed without protection
            # 2. Also consider protecting metrics at the network layer
            raise Forbidden("Invalid metrics token")
    from starlette.concurrency import run_in_threadpool

    # this is where the application updates its job metrics    
    def refresh_gauges() -> None:
        # this one for counting pending , Running , Completed , Failed jobs
        with session_scope(request.app.state.session_factory) as s:
            counts = JobRepository(s).counts_by_status()
        # iterates through every possible job status
        for st in JobStatus:
            # Updates the corresponding Prometheus gauge
            # this gauge is metrics type -> Can increase or decrease [ Active jobs ]
            # mores are -> Counter , Gauge , Hisstogram , Summary
            # our code uses a Guage cos jb counts increase or decrease
            # helpfull for representing the current number of pending jobs

            # .labels() ? 
            # Prometheus metrics can have labels that divide a metric into different dimensions
            # this one allow Prometheus to query and visualize individual job categories
            # count.get() ? -> if a particular status isn't present in the DB results, it defaults to zero
            # if there are no failed jobs, the metric will still be set to zero rather than retaining an old value
            metrics.JOBS_BY_STATUS.labels(st.value).set(counts.get(st.value, 0))

    # cos synchronous SQLAlchemy operations
    # DB work is moved to a thread pool so that the asynchronous endpoint doesn't block it's event loop
    await run_in_threadpool(refresh_gauges)
    # generate_latest() ? 
    # this generates the metrics currently registered in the Prometheus Python client
    # Prometheus expects a specific exposition format
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

# build grafana dashboard that's show those
# API request rate.
# P95 and P99 latency.
# HTTP 5xx error rate.
# PostgreSQL availability.
# Redis availability.
# Active jobs.
# Failed jobs.
# Worker heartbeat status.
# GPU memory usage.