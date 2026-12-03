"""
Its job is to initialize and connect all the infrastructure dependencies required by your background workers: PostgreSQL, Redis, encryption, storage, event publishing, and Celery dispatching.

In simple terms, it acts as the worker's central dependency container.

The API has its own composition root through create_app(). This module performs a similar job for the worker environment, without directly importing machine-learning models.
"""
from __future__ import annotations

"""Worker-side composition root.

Mirrors what create_app does for the API;
contains no ML imports.
"""

from dataclasses import dataclass
from functools import lru_cache

import redis
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.crypto import FieldCipher
from app.db.base import make_engine, make_session_factory
from app.infra.redis import make_redis
from app.services.dispatch import CeleryDispatcher
from app.services.events import EventPublisher
from app.services.storage import JobStorage


@dataclass
class Resources:

    # Application configuration.
    settings: Settings

    # SQLAlchemy database engine.
    engine: Engine

    # Factory used to create database sessions.
    session_factory: sessionmaker[Session]

    # Redis client.
    redis: redis.Redis

    # Publishes job events to Redis Streams.
    publisher: EventPublisher

    # Manages job directories and uploaded files.
    storage: JobStorage

    # Encrypts and decrypts sensitive job data.
    cipher: FieldCipher

    # Dispatches background jobs through Celery.
    dispatcher: CeleryDispatcher


@lru_cache
def get_resources() -> Resources:

    # Import the Celery application only when resources are requested.
    from app.worker.celery_app import celery_app

    # Load application settings.
    s = get_settings()

    # Create the root job-storage directory if it doesn't exist.
    # Restrict directory permissions on POSIX systems.
    s.jobs_dir.mkdir(
        parents=True,
        exist_ok=True,
        mode=0o700,
    )

    # Create the SQLAlchemy engine.
    engine = make_engine(s.database_url)

    # Create a Redis client.
    r = make_redis(s.redis_url)

    # Construct and return all shared worker dependencies.
    return Resources(

        settings=s,

        engine=engine,

        # Create a reusable session factory from the engine.
        session_factory=make_session_factory(engine),

        redis=r,

        # Configure the event publisher.
        # The third argument is the event-stream retention period in seconds.
        publisher=EventPublisher(
            r,
            s.event_stream_maxlen,
            (s.default_retention_hours + 24) * 3600,
        ),

        # Configure file storage and secure deletion.
        storage=JobStorage(
            s.jobs_dir,
            s.secure_delete_passes,
        ),

        # Configure encryption using the configured encryption keys.
        cipher=FieldCipher(s.encryption_key_list),

        # Configure Celery-based task dispatching.
        dispatcher=CeleryDispatcher(celery_app),
    )

"""
production:
1. No explicit resource shutdown
2. lru_cache does not make initialization exactly-once under concurrency
3. Process lifecycle matters
4. Redis connection health
5. Encryption key rotation

"""