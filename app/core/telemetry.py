"""Optional Sentry + OpenTelemetry. Both are no-ops unless configured, and never crash startup."""
from __future__ import annotations

"""Optional Sentry + OpenTelemetry.
Both are no-ops unless configured, and never crash startup.
"""

import logging
from typing import Any

from app.core.config import Settings

# Logger for reporting monitoring initialization failures.
log = logging.getLogger(__name__)


def init_sentry(settings: Settings, *, worker: bool = False) -> None:
    """Initialize Sentry error monitoring."""

    # Sentry is optional. If there is no DSN, do nothing.
    if not settings.sentry_dsn:
        return

    try:
        # Import Sentry SDK only when monitoring is enabled.
        import sentry_sdk

        # Capture SQLAlchemy-related errors and context.
        from sentry_sdk.integrations.sqlalchemy import SqlalchemyIntegration

        # Celery integration is needed in the background worker.
        from sentry_sdk.integrations.celery import CeleryIntegration

        # Configure integrations.
        integrations: list[Any] = [SqlalchemyIntegration()]

        # Add Celery monitoring only when running as a worker.
        if worker:
            integrations.append(CeleryIntegration())

        # Initialize Sentry.
        sentry_sdk.init(
            dsn=settings.sentry_dsn,
            environment=settings.env,

            # Percentage of transactions sampled for performance monitoring.
            traces_sample_rate=settings.sentry_traces_sample_rate,

            # Do not automatically send personally identifiable information.
            send_default_pii=False,

            integrations=integrations,

            # Remove sensitive information before sending error events.
            before_send=_scrub,
        )

    except Exception:
        # Monitoring failure must not prevent the application from starting.
        log.exception("sentry init failed; continuing without it")

def _scrub(event: dict[str, Any], hint: dict[str, Any]) -> dict[str, Any] | None:
    """Remove sensitive request information from Sentry events."""

    # Get request information from the Sentry event.
    req = event.get("request") or {}

    # Remove request body, which might contain meeting content or credentials.
    req.pop("data", None)

    # Remove cookies.
    req.pop("cookies", None)

    # Remove sensitive HTTP headers.
    if "headers" in req:
        req["headers"] = {
            k: v
            for k, v in req["headers"].items()
            if k.lower() not in {"authorization", "cookie"}
        }

    # Return the sanitized event so Sentry can process it.
    return event


def init_otel(
    settings: Settings,
    *,
    app: Any = None,
    engine: Any = None,
    service_name: str | None = None
) -> None:
    """Initialize OpenTelemetry distributed tracing."""

    # OpenTelemetry is optional. Without an exporter endpoint, do nothing.
    if not settings.otel_exporter_otlp_endpoint:
        return

    try:
        # API for accessing and configuring tracing.
        from opentelemetry import trace

        # Sends trace data to an OTLP-compatible backend.
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        # Identifies the service producing telemetry.
        from opentelemetry.sdk.resources import Resource

        # Creates and manages tracing spans.
        from opentelemetry.sdk.trace import TracerProvider

        # Sends completed spans in batches.
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # Create a tracing provider with the application's service name.
        provider = TracerProvider(
            resource=Resource.create({
                "service.name": service_name or settings.service_name
            })
        )

        # Configure the exporter to send traces to the OTLP endpoint.
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(
                    endpoint=(
                        settings.otel_exporter_otlp_endpoint.rstrip("/")
                        + "/v1/traces"
                    )
                )
            )
        )

        # Register the provider globally for this process.
        trace.set_tracer_provider(provider)

        # Instrument FastAPI to automatically create request traces.
        if app is not None:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(
                app,
                excluded_urls="healthz,readyz,metrics"
            )

        # Instrument SQLAlchemy to trace database operations.
        if engine is not None:
            from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

            SQLAlchemyInstrumentor().instrument(engine=engine)

        # Instrument Redis to trace Redis operations.
        from opentelemetry.instrumentation.redis import RedisInstrumentor

        RedisInstrumentor().instrument()

        # Try to instrument Celery background jobs.
        try:
            from opentelemetry.instrumentation.celery import CeleryInstrumentor

            CeleryInstrumentor().instrument()

        except Exception:  # pragma: no cover
            # Celery tracing is optional.
            log.debug("celery instrumentation unavailable")

    except Exception:
        # Tracing initialization failure must not crash the application.
        log.exception("opentelemetry init failed; continuing without tracing")
