
"""
it configures how background jobs are queued , routes to different workers , acknowledged , retried after worker failures and scheduled automatically

The most important design decision here is that the API can import Celery without loading machine-learning models . this keeps our API lighweight while GPU-heavy processing happens in separate workers

this benefits is that a long audio-processing job doesn't block our maintenance tasks from being picked up by their own workers
"""
from __future__ import annotations

"""
Celery configuration.

Importable by the API (to enqueue jobs) without importing any ML code.
"""

from celery import Celery

from app.core.config import get_settings

# Load application configuration.
settings = get_settings()

# Create the Celery application.
# "mom" is the Celery application name.
# broker specifies Redis as the message broker.
# include tells Celery where task definitions are located.
celery_app = Celery(
    "mom",
    broker=settings.redis_url, # config redis as message broker
    include=["app.worker.tasks"], # Tells Celery where our task definitions are located
)

# Configure Celery behavior.
celery_app.conf.update(

    # Serialize task arguments as JSON.
    task_serializer="json",

    # Accept only JSON messages.
    accept_content=["json"],

    # Use UTC for scheduling and task timestamps.
    timezone="UTC",
    enable_utc=True,

    # Do not store Celery task results.
    # PostgreSQL is the source of truth for job status and results.
    task_ignore_result=True,

    # Default queue for tasks without an explicit route.
    task_default_queue="mom",

    # Route different tasks to different queues.
    task_routes={
        # Audio processing goes to the GPU worker queue.
        "mom.process_job": {"queue": "mom"},

        # Maintenance tasks go to a separate queue.
        # separate queue to handle different types of jobs
        "mom.recover_jobs": {"queue": "maintenance"},
        "mom.purge_expired": {"queue": "maintenance"},
        "mom.cleanup_orphans": {"queue": "maintenance"},
    },

    # Acknowledge a task only after it finishes.
    # If the worker crashes, the message can be redelivered.
    task_acks_late=True,

    # Reject and requeue a task if its worker process is lost.
    task_reject_on_worker_lost=True,

    # Each worker process reserves only one task at a time.
    worker_prefetch_multiplier=1,

    # Redis visibility timeout.
    # A reserved task should not become visible again before
    # its expected maximum execution time plus a safety margin.
    broker_transport_options={
        "visibility_timeout": settings.job_max_seconds + 1800
    },

    # Retry broker connection when a worker starts.
    broker_connection_retry_on_startup=True,

    # Disable Celery task event publishing.
    worker_send_task_events=False,

    # Schedule periodic maintenance tasks using Celery Beat.
    beat_schedule={

        # Run crash recovery every 60 seconds.
        "recover-stuck-jobs": {
            "task": "mom.recover_jobs",
            "schedule": 60.0,
        },

        # Run expired-job cleanup at the configured interval.
        "purge-expired-jobs": {
            "task": "mom.purge_expired",
            "schedule": settings.retention_sweep_minutes * 60.0,
        },

        # Remove orphan storage directories every hour.
        "cleanup-orphan-dirs": {
            "task": "mom.cleanup_orphans",
            "schedule": 3600.0,
        },
    },
)


"""
Things for production:

1. Redis visibility timeout must be configured consistently
2. Duplicate task execution must be harmless
3. Celery Beat should have a single active scheduler
4. Task registration and imports
5. Maintenance tasks need their own worker
6. Startup connection retry is not runtime recovery
"""
