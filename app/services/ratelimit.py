
# Fixed-Window Rate Limiter using Redis

# it purpose is to control jow many request a user or client can make within a specified time window



"""Fixed-window rate limiting on Redis. Fails open (and logs) if Redis is unavailable."""

from __future__ import annotations

import logging
import time

import redis


# Create a logger for recording rate-limiter errors.
log = logging.getLogger(__name__)


# this class manages request counters in Redis
# it received a Redis client through dependency injection
# it doesn't create a Redis connection itself
class RateLimiter:
    def __init__(self, r: redis.Redis) -> None:
        # Receive an initialized synchronous Redis client.
        self.r = r

    # this accepts
    # key -> Identifier for client
    # limit -> Maximum requests
    # window_s - > Time window in seconds
    def hit(self, key: str, limit: int, window_s: int) -> tuple[bool, int]:
        """
        Check whether a request is allowed.

        Arguments:
            key: Identifier used to track requests.
            limit: Maximum number of requests allowed per window.
            window_s: Window duration in seconds.

        Returns:
            (allowed, retry_after_seconds)

            allowed:
                True if the request is within the limit.
                False if the request exceeds the limit.

            retry_after_seconds:
                Seconds remaining until the next fixed window.
        """

        # Get the current Unix timestamp in seconds.
        now = time.time()

        # Calculate which fixed time window the request belongs to.
        #
        # Example:
        # window_s = 60
        # Unix time = 120 seconds
        # bucket = 120 // 60 = 2
        #
        # This means the request belongs to the third 60-second bucket
        # when counting from bucket zero.
        bucket = int(now // window_s)

        # Construct a unique Redis key for this rate-limit bucket.
        #
        # Example:
        # key = "user_123"
        # bucket = 2
        # Redis key = "rl:user_123:2"
        k = f"rl:{key}:{bucket}"

        # Calculate the number of seconds until the next window begins.
        #
        # max(1, ...) ensures that retry_after is at least one second.
        retry_after = max(
            1,
            window_s - int(now % window_s)
        )

        try:
            # Atomically increment the request counter in Redis.
            #
            # The first request creates the key with value 1.
            # Subsequent requests increment the existing value.
            n = int(self.r.incr(k))

            # Set expiration only when the counter is first created.
            if n == 1:
                self.r.expire(k, window_s + 1)

        except redis.RedisError:
            # If Redis is unavailable, log the error.
            #
            # Fail open means the request is allowed instead of rejected.
            log.warning(
                "rate limiter unavailable; allowing request",
                extra={"key": key}
            )

            return True, 0

        # Allow the request if the counter has not exceeded the limit.
        # Otherwise reject it.
        return n <= limit, retry_after
