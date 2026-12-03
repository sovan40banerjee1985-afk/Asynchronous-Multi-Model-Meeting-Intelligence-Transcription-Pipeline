
# this is Redis connection factory
# responsibitly -> create Redis cleints for application that use synchronous or asynchromous Python code

from __future__ import annotations

# Import the synchronous Redis client.
import redis

# Import the asynchronous Redis client.
import redis.asyncio as aredis


def make_redis(url: str) -> redis.Redis:
    """Create and return a synchronous Redis client."""

    return redis.Redis.from_url(
        url,

        # Convert Redis responses into Python strings instead of bytes.
        decode_responses=True,

        # Maximum time to wait for a socket operation.
        socket_timeout=10,

        # Maximum time to establish a Redis connection.
        socket_connect_timeout=5,

        # Check connection health periodically.
        health_check_interval=30,
    )


def make_async_redis(url: str) -> aredis.Redis:
    """Create and return an asynchronous Redis client."""

    return aredis.Redis.from_url(
        url,

        # Convert Redis responses into Python strings instead of bytes.
        decode_responses=True,

        # Maximum time to establish a Redis connection.
        socket_connect_timeout=5,

        # Check connection health periodically.
        health_check_interval=30,
    )


# production idea -> THese functions crete Redis client objects; they don't explicitly verify that Redis is reachable. you should manage their lifecycle, reuse the cleints rathen than creating one per request and cloe them during application shutdown ( aclose() for async cleint and close() for sync client )