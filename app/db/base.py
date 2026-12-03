"""Engine/session factories (sync SQLAlchemy 2.0). API endpoints run in the threadpool; the worker is sync."""
from __future__ import annotations

# This files manages database connections and SQLAlchemy sessions 

# Main responsibility is to create database engines, configure database connections , create session factories and safely manage database transactions

# it's uses synchronous SQLAlchemy 2.0 which matches our synchronous worker and our API endpoints running in a threadpool

"""Engine/session factories (sync SQLAlchemy 2.0).
API endpoints run in the threadpool; the worker is sync.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import DateTime, create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.types import TypeDecorator


# Problem it solves: Prevent timezone inconsistencies when stroing and retrieving dates from different database
# Why this is important ? 
# Our API worker and database might run in different environments with different local timezones. Using UTC consistently prevents confusion when comparing timestamps
class UtcDateTime(TypeDecorator[datetime]):
    """Always store UTC, always return timezone-aware UTC."""

    # Use SQLAlchemy's timezone-aware DateTime type underneath.
    # SQLite may discard timezone information, so we normalize it ourselves.
    impl = DateTime(timezone=True)

    # Allows SQLAlchemy to cache statements using this custom type.
    cache_ok = True

    # Before saving something into the database
    def process_bind_param(
        self,
        value: datetime | None,
        dialect: object
    ) -> datetime | None:

        # Preserve database NULL values.
        if value is None:
            return None

        # Reject naive datetimes because their timezone is unknown.
        if value.tzinfo is None:
            raise ValueError(
                "naive datetime passed to UtcDateTime; use datetime.now(UTC)"
            )

        # Convert timezone-aware values into UTC before database storage.
        return value.astimezone(UTC)

    # After retrieving something from the database
    def process_result_value(
        self,
        value: datetime | None,
        dialect: object
    ) -> datetime | None:

        # Preserve database NULL values.
        if value is None:
            return None

        # SQLite may return a datetime without timezone information.
        # Interpret such values as UTC.
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)

        # Convert existing timezone-aware values into UTC.
        return value.astimezone(UTC)

# DeclarativeBase -> SQLAlchemy's foundation for declarative ORM models
# Base -> Our Application's shared model foundation

# we are inhert that doing some engineering when a class inherit Base our this project that will create ORM in DB
class Base(DeclarativeBase):
    """Base class inherited by all SQLAlchemy ORM models."""

    pass


# This Database connection management
# Problem it solves:
# Creates the connection infrastructure that SQLAlchemy uses to communicate with our Database

# And our this function handleing multiple DB types if using

# it configires:
# 1. check_same_thread=False: Permits connection use across threads
# 2. busy_timeout=5000: waits up to five seconds when SQLite is locked
# 3. journal_mode=WAL: improves reader/writer concurrency
# 4. foreign_keys=ON: enables foreign-key enforcement

# also configure conncection pooling
def make_engine(url: str) -> Engine:
    """Create and configure a SQLAlchemy database engine."""

    # SQLite requires different connection configuration from PostgreSQL.
    if url.startswith("sqlite"):

        # Extract the actual database file path from the connection URL.
        db_path = make_url(url).database

        # Create the parent directory when using a file-based SQLite DB.
        # This helps when the application starts from a fresh checkout.
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(
                parents=True,
                exist_ok=True
            )

        # Create the SQLite engine.
        # check_same_thread=False allows connections to be used across threads.
        engine = create_engine(
            url,
            connect_args={"check_same_thread": False},
            future=True
        )

        # Run these SQLite configuration statements whenever
        # SQLAlchemy creates a new DBAPI connection.
        @event.listens_for(engine, "connect")
        def _pragmas(dbapi_conn, _):
            cur = dbapi_conn.cursor()

            # Wait up to five seconds when the database is locked.
            cur.execute("PRAGMA busy_timeout=5000")

            # Enable Write-Ahead Logging for better reader/writer concurrency.
            cur.execute("PRAGMA journal_mode=WAL").fetchall()

            # Enforce foreign-key constraints.
            cur.execute("PRAGMA foreign_keys=ON")

            # Close the cursor after configuration.
            cur.close()

        return engine

    # Use the psycopg3 PostgreSQL driver when a standard PostgreSQL URL
    # is provided without an explicit driver.
    if url.startswith("postgresql://"):
        url = url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1
        )

    # Create the PostgreSQL or other supported SQLAlchemy engine.
    return create_engine(
        url,

        # Check connections before reusing them from the pool.
        pool_pre_ping=True,

        # Maintain up to 10 persistent connections in the pool.
        pool_size=10,

        # Allow up to 10 additional temporary connections.
        max_overflow=10,

        # Recycle pooled connections after 30 minutes.
        pool_recycle=1800,

        future=True
    )


# Session creation
# Problem it solves: Provides a reusable way to create database sessions
def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a reusable factory for database sessions."""

    return sessionmaker(
        engine,

        # Keep ORM objects usable after commit without automatic expiration.
        expire_on_commit=False,

        # Disable automatic flushing before queries.
        autoflush=False
    )


# Transaction management
# Problem it solves: Ensures database operations are committed or rolled back correctly, and sessions are closed
@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Commit on success, roll back on error, and always close the session."""

    # Create a new database session.
    s = factory()

    try:
        # Give the caller access to the session.
        yield s

        # If execution reaches here without an exception, commit changes.
        s.commit()

    except BaseException:
        # If an exception occurs, undo uncommitted database changes.
        s.rollback()

        # Propagate the original exception to the caller.
        raise

    finally:
        # Always release the session's connection/resources.
        s.close()
