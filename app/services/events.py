"""Job progress events on Redis Streams: bounded, ordered, resumable.

* Bounded: XADD ... MAXLEN ~ N, plus a TTL on the stream key.
* Ordered: the Redis stream ID is monotonic and doubles as the SSE `id:`, so it is the sequence number.
* Reconnection: the browser sends `Last-Event-ID`; we XREAD from there. If those entries were trimmed or the
  stream expired, we first send a `snapshot` event built from the database so the client can resync.
* Liveness: heartbeat comments every N seconds, an idle timeout and a hard cap on connection lifetime. Every
  heartbeat also re-checks the database, so a lost terminal event can never leave a client hanging.
"""
from __future__ import annotations

# it implements real-time job progress updates using Redis Streams and Server-Sent Events (SSE)

# it solves four problems:
# 1. Bounded storage -> Redis doesn't keep progress events forever
# 2. Ordered events: Events have IDs that estabilsh their order
# 3. Reconnection: A browser can reconnect and continue from its last received event
# 5. Liveness: Hearthbeats and database snapshots help prevent clients from waiting forever when events are lost

"""
Job progress events on Redis Streams: bounded, ordered, resumable.

Bounded:
    XADD ... MAXLEN ~ N limits the number of stored events.
    TTL automatically expires the Redis Stream.

Ordered:
    Redis generates a monotonically increasing Stream ID.
    This ID is also used as the SSE event ID.

Reconnection:
    Browser sends Last-Event-ID.
    Server resumes reading from that ID using XREAD.
    If events have been trimmed or the stream expired,
    the server sends a snapshot from the database.

Liveness:
    Heartbeats keep the SSE connection alive.
    Idle timeout and maximum connection lifetime prevent
    connections from staying open indefinitely.
    Database snapshots help detect missed terminal events.
"""

import asyncio
import json
import logging
import time

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import redis
import redis.asyncio as aredis


# Create a logger for recording event-stream errors.
log = logging.getLogger(__name__)


# These events indicate that a job has finished.
# No more progress updates should be needed after these events.
TERMINAL_TYPES = frozenset({"done", "error", "cancelled"})

# this one generates the Redis key for a particular job
def stream_key(job_id: str) -> str:
    # Create a separate Redis Stream key for every job.
    # Example: mom:job:123:events
    return f"mom:job:{job_id}:events"


# Publishes job events into redis Streams
class EventPublisher:
    """
    Publishes job progress events into Redis Streams.

    This class uses synchronous Redis operations.
    """

    # init Redis client , stream limit and TTL
    def __init__(self, r: redis.Redis, maxlen: int, ttl_seconds: int) -> None:
        # r: Redis client.
        # maxlen: maximum approximate number of events to retain.
        # ttl_seconds: how long the stream should remain in Redis.

        self.r, self.maxlen, self.ttl = r, maxlen, ttl_seconds

    # Adds progress or teminal events to redis
    def publish(self, job_id: str, type_: str, **data: Any) -> str | None:
        """
        Publish an event for a particular job.

        Progress events are best-effort: Redis errors should not
        cause the actual meeting-processing job to fail.

        Terminal events use a Redis SET NX guard to prevent
        duplicate terminal-event publication during the TTL.
        """

        try:
            # Get the Redis Stream key for this job.
            key = stream_key(job_id)

            # Check whether this is a terminal event.
            if type_ in TERMINAL_TYPES:

                # SET NX means:
                # Create the key only if it does not already exist.
                #
                # EX sets the expiration time in seconds.
                #
                # If the key already exists, another component
                # has already claimed terminal-event publication.
                if not self.r.set(
                    f"{key}:terminal",
                    type_,
                    nx=True,
                    ex=self.ttl
                ):
                    return None

            # Add a new event to the Redis Stream.
            eid = self.r.xadd(
                key,

                # Store the event as JSON in the Redis field "d".
                {"d": json.dumps({"type": type_, **data})},

                # Limit the approximate number of stored events.
                maxlen=self.maxlen,

                # Approximate trimming is more efficient than
                # enforcing an exact stream length every time.
                approximate=True
            )

            # Set the expiration time on the stream key.
            self.r.expire(key, self.ttl)

            # Return the Redis Stream ID.
            # Example: "1790000000000-0"
            return str(eid)

        except redis.RedisError:
            # If Redis is unavailable, log the problem.
            # Do not crash the meeting-processing job.
            log.warning(
                "event publish failed",
                extra={
                    "job_id": job_id,
                    "event_type": type_
                }
            )

            return None


# Converts Redis Stream IDs into comparable integer tuples
def _id_tuple(eid: str) -> tuple[int, int]:
    """
    Convert a Redis Stream ID into two integers.

    Redis Stream ID format:
        milliseconds-sequence

    Example:
        "1790000000000-5"

    Returns:
        (1790000000000, 5)

    This allows numeric comparison of Stream IDs.
    """

    ms, _, seq = eid.partition("-")

    return int(ms or 0), int(seq or 0)


# Formats data into SSE message format
def sse(data: str, event_id: str | None = None) -> str:
    """
    Format a message according to Server-Sent Events (SSE).

    Example output:

        id: 1790000000000-0
        data: {"type":"progress","progress":40}

    """

    # Include an event ID only if one was supplied.
    head = f"id: {event_id}\n" if event_id else ""

    # SSE messages end with two newline characters.
    return f"{head}data: {data}\n\n"


# Checks whether the database sys a job has finished
def terminal_from_snapshot(
    snap: dict[str, Any]
) -> dict[str, Any] | None:
    """
    Check the database snapshot to determine whether
    the job has reached a terminal state.

    Returns a terminal event or None.
    """

    status = snap.get("status")

    if status == "done":
        return {"type": "done"}

    if status == "error":
        return {
            "type": "error",
            "message": snap.get("error") or "Job failed"
        }

    if status == "cancelled":
        return {"type": "cancelled"}

    # The job is not finished.
    return None


# Reads Redis events and streams them to the browser
async def stream_events(
    r: aredis.Redis,
    job_id: str,
    *,
    last_event_id: str | None,
    snapshot: Callable[[], Awaitable[dict[str, Any] | None]],
    is_disconnected: Callable[[], Awaitable[bool]],
    heartbeat_s: int,
    idle_timeout_s: int,
    max_s: int,
) -> AsyncIterator[str]:
    """
    Asynchronously stream job events to the browser.

    Parameters:

        r:
            Asynchronous Redis client.

        job_id:
            ID of the meeting-processing job.

        last_event_id:
            Last event ID received by the browser.
            Used to resume the stream after reconnection.

        snapshot:
            Async function that fetches the current job state
            from the database.

        is_disconnected:
            Async function that checks whether the browser
            has disconnected.

        heartbeat_s:
            Number of seconds between Redis blocking reads.

        idle_timeout_s:
            Maximum time without receiving a Redis event.

        max_s:
            Maximum lifetime of the SSE connection.

    """

    # Get the Redis Stream key for this job.
    key = stream_key(job_id)

    # Record when the connection starts.
    # monotonic() is used for measuring elapsed time.
    started = last_activity = time.monotonic()

    # Resume from Last-Event-ID if it looks like a Redis ID.
    # Otherwise, start from "0-0".
    cursor = (
        last_event_id
        if last_event_id and "-" in last_event_id
        else "0-0"
    )

    # Inner function that creates snapshot and terminal SSE messages
    async def snap_events() -> tuple[list[str], bool]:
        """
        Fetch the current job state from the database.

        Convert it into an SSE snapshot event.
        If the job is finished, also create a terminal event.

        Returns:
            (events, finished)
        """

        snap = await snapshot()

        # No job snapshot was found.
        if snap is None:
            return [], True

        # Create a snapshot event containing the current job state.
        out = [
            sse(json.dumps({"type": "snapshot", **snap}))
        ]

        # Check whether the database says the job is finished.
        term = terminal_from_snapshot(snap)

        if term:
            # Add the terminal event after the snapshot.
            out.append(sse(json.dumps(term)))

        return out, term is not None

    # Track whether Redis was unavailable when connecting.
    redis_down = False

    try:
        # Fetch the oldest available event from the Redis Stream.
        oldest = await r.xrange(key, count=1)

    except redis.RedisError:
        # Redis is unavailable.
        # Continue using database snapshots as a fallback.
        log.warning(
            "event stream unavailable at connect; "
            "serving progress from the database"
        )

        redis_down, oldest = True, None

    if redis_down:
        # Go directly to the main loop.
        # It will try Redis again and use snapshots if Redis fails.

        pass

    elif not oldest:
        # The Redis Stream is empty or has expired.

        events, finished = await snap_events()

        # Send the snapshot events to the browser.
        for e in events:
            yield e

        if finished:
            return

        # Start reading from the beginning.
        #
        # Do not use "$" here.
        # "$" can be resolved again on each XREAD call,
        # potentially skipping an event published between reads.
        cursor = "0-0"

    elif (
        cursor != "0-0"
        and _id_tuple(oldest[0][0]) > _id_tuple(cursor)
    ):
        # The oldest retained event is newer than the browser's cursor.
        # This means earlier events may have been trimmed.

        # Fetch a database snapshot so the browser can resynchronize.
        events, finished = await snap_events()

        for e in events:
            yield e

        if finished:
            return

    # Main event-streaming loop.
    while True:

        now = time.monotonic()

        # Check the maximum connection lifetime.
        if now - started > max_s:
            yield sse(
                json.dumps({
                    "type": "timeout",
                    "reason": "max_duration"
                })
            )
            return

        # Stop if the browser has disconnected.
        if await is_disconnected():
            return

        try:
            # Read new events from Redis.
            #
            # cursor tells Redis which event we last processed.
            # block waits for new events up to heartbeat_s seconds.
            # count limits the returned entries to 100 per stream.
            res = await r.xread(
                {key: cursor},
                block=heartbeat_s * 1000,
                count=100
            )

        except redis.RedisError:
            # Redis is unavailable or experiencing connection issues.
            # Use the database snapshot as a fallback.
            log.warning(
                "event stream read failed; "
                "degrading to database snapshots"
            )

            snap = await snapshot()

            if snap is None:
                return

            # Send the latest database state to the browser.
            yield sse(
                json.dumps({"type": "snapshot", **snap})
            )

            # Check whether the job has already finished.
            if term := terminal_from_snapshot(snap):
                yield sse(json.dumps(term))
                return

            # Wait briefly before trying Redis again.
            # This avoids continuously polling the database.
            await asyncio.sleep(min(heartbeat_s, 2))

            continue

        if res:
            # Redis returned one or more new events.

            last_activity = time.monotonic()

            # XREAD returns a list of streams and their entries.
            for _, entries in res:

                for eid, fields in entries:

                    # Move the cursor forward to the current event ID.
                    cursor = eid

                    # Extract the JSON payload stored in field "d".
                    payload = fields["d"]

                    # Send the event to the browser.
                    # The Redis ID becomes the SSE event ID.
                    yield sse(payload, eid)

                    try:
                        # Check whether this event is terminal.
                        if (
                            json.loads(payload).get("type")
                            in TERMINAL_TYPES
                        ):
                            # Stop streaming after a terminal event.
                            return

                    except json.JSONDecodeError:
                        # Malformed JSON cannot be inspected for a
                        # terminal event, so continue processing.
                        continue

            # Return to the beginning of the loop to read more events.
            continue

        # No Redis events arrived during the blocking read.
        # This is a quiet period.

        if time.monotonic() - last_activity > idle_timeout_s:
            # Too much time has passed without a Redis event.
            yield sse(
                json.dumps({
                    "type": "timeout",
                    "reason": "idle"
                })
            )
            return

        # Check the latest job state in the database.
        #
        # This protects against a terminal event that was lost
        # or never successfully published to Redis.
        snap = await snapshot()

        if snap is None:
            return

        # Check whether the database says the job is finished.
        term = terminal_from_snapshot(snap)

        if term:
            # Send the terminal event and close the connection.
            yield sse(json.dumps(term))
            return

        # Send an SSE heartbeat comment.
        # It keeps the connection alive but is not a normal data event.
        yield ": keepalive\n\n"


# EventPublisher ---> Producer [ its job is to put events into Redis ]
# stream_events ---> consumer [ it's job is to read events from Redis and send them to the browser ]
# Redis Stream --> stores messages
# SSE --> delivers messages to the browser

# Redis Stream --> An ordered event log stored in Redis
# XADD --> Adds an event to a stream
# XREAD  ---> Reads new events after a particular ID
# TTL ---> Automatically expires a Redis key
# MAXLEN ---> Limits the number of stream entries
# SSE --> Server-to-browser event streaming over HTTP
# Last-Event-ID --> Allows a browser to resume from its last received event
# snapshot --> Current job state fetchd from the database
# heartbeat --> A small message / comment to keep a connection alive
# idempotency --> Repeating an operation should not cause an unintended duplicate effect