"""Rate limiter and SSE event stream against fakeredis (skipped when fakeredis is not installed)."""
import asyncio
import json

import pytest

fakeredis = pytest.importorskip("fakeredis")
pytest.importorskip("redis")
import fakeredis.aioredis  # noqa: E402

from app.services.events import EventPublisher, stream_events, stream_key  # noqa: E402
from app.services.ratelimit import RateLimiter  # noqa: E402

JID = "a" * 32


def make():
    server = fakeredis.FakeServer()
    return (fakeredis.FakeRedis(server=server, decode_responses=True),
            fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))


async def never():
    return False


def collect(r_async, snapshot, **kw):
    kw.setdefault("last_event_id", None)

    async def run():
        gen = stream_events(r_async, JID, snapshot=snapshot, is_disconnected=never, heartbeat_s=1,
                            idle_timeout_s=kw.pop("idle", 5), max_s=kw.pop("max_s", 15), **kw)
        return [chunk async for chunk in gen]
    return asyncio.run(run())


def events_of(chunks):
    return [json.loads(c.split("data: ", 1)[1].strip()) for c in chunks if "data: " in c]


def test_rate_limiter_blocks_after_limit_and_is_per_key():
    sync, _ = make()
    rl = RateLimiter(sync)
    assert [rl.hit("k", 3, 60)[0] for _ in range(4)] == [True, True, True, False]
    ok, retry = rl.hit("k", 3, 60)
    assert not ok and 1 <= retry <= 60
    assert rl.hit("other", 3, 60)[0] is True


def test_publisher_is_bounded_and_expires():
    sync, _ = make()
    pub = EventPublisher(sync, maxlen=10, ttl_seconds=100)
    for i in range(500):
        pub.publish(JID, "progress", n=i)
    assert sync.xlen(stream_key(JID)) <= 200          # approximate trimming: maxlen + one macro-node
    assert 0 < sync.ttl(stream_key(JID)) <= 100


def test_replay_in_order_and_close_on_terminal_event():
    sync, a = make()
    pub = EventPublisher(sync, 100, 100)
    for t in ("stage", "progress", "done"):
        pub.publish(JID, t)
    out = collect(a, snapshot=lambda: _ret({"status": "running"}))
    assert [e["type"] for e in events_of(out)] == ["stage", "progress", "done"]
    assert all(c.startswith("id: ") for c in out)     # every event carries a resumable id


def test_resume_with_last_event_id_skips_already_seen():
    sync, a = make()
    pub = EventPublisher(sync, 100, 100)
    ids = [pub.publish(JID, t) for t in ("stage", "progress", "progress", "done")]
    out = collect(a, snapshot=lambda: _ret({"status": "running"}), last_event_id=ids[1])
    assert [e["type"] for e in events_of(out)] == ["progress", "done"]


def test_expired_stream_of_finished_job_returns_snapshot_then_terminal():
    _, a = make()
    out = collect(a, snapshot=lambda: _ret({"status": "done", "progress": 1.0}))
    assert [e["type"] for e in events_of(out)] == ["snapshot", "done"]


def test_missing_job_ends_stream_quietly():
    _, a = make()
    assert collect(a, snapshot=lambda: _ret(None)) == []


def test_trimmed_history_triggers_snapshot_before_remaining_events():
    sync, a = make()
    pub = EventPublisher(sync, 100, 100)
    pub.publish(JID, "stage")
    pub.publish(JID, "done")
    out = collect(a, snapshot=lambda: _ret({"status": "running"}), last_event_id="1-0")  # older than the oldest kept
    types = [e["type"] for e in events_of(out)]
    assert types[0] == "snapshot" and types[-1] == "done"


def test_lost_terminal_event_is_found_via_database_during_quiet_period():
    sync, a = make()
    EventPublisher(sync, 100, 100).publish(JID, "stage")     # the 'done' event never reaches Redis
    states = iter([{"status": "running"}, {"status": "done"}])
    out = collect(a, snapshot=lambda: _ret(next(states)))
    assert [e["type"] for e in events_of(out)][-1] == "done"


def test_idle_timeout_closes_stream():
    sync, a = make()
    EventPublisher(sync, 100, 100).publish(JID, "stage")
    out = collect(a, snapshot=lambda: _ret({"status": "running"}), idle=1)
    assert events_of(out)[-1] == {"type": "timeout", "reason": "idle"}


async def _ret(v):
    return v


# ------------------------------------------------------------------ review items: reconnection, outages, duplicates
import redis  # noqa: E402


def ev(chunk):
    return json.loads(chunk.split("data: ", 1)[1].strip())


def test_browser_disconnect_and_reconnect_loses_nothing_and_repeats_nothing():
    """Events 1,2,3 seen; connection drops; 4,5,6 happen meanwhile; reconnect with Last-Event-ID = id of 3."""
    sync, a = make()
    pub = EventPublisher(sync, 1000, 100)
    ids = [pub.publish(JID, "progress", n=n) for n in (1, 2, 3)]

    async def scenario():
        first = []
        gen = stream_events(a, JID, last_event_id=None, snapshot=lambda: _ret({"status": "running"}),
                            is_disconnected=never, heartbeat_s=1, idle_timeout_s=30, max_s=60)
        async for chunk in gen:
            first.append(chunk)
            if len(first) == 3:
                break                                   # the browser goes away mid-stream
        await gen.aclose()
        for n in (4, 5, 6):
            pub.publish(JID, "progress", n=n)           # progress continues while nobody is listening
        pub.publish(JID, "done")
        last_seen = first[-1].split("\n", 1)[0].removeprefix("id: ")
        second = [c async for c in stream_events(a, JID, last_event_id=last_seen, snapshot=lambda: _ret({"status": "done"}),
                                                 is_disconnected=never, heartbeat_s=1, idle_timeout_s=30, max_s=60)]
        return first, second

    first, second = asyncio.run(scenario())
    assert [ev(c)["n"] for c in first] == [1, 2, 3] and first[-1].startswith(f"id: {ids[-1]}")
    assert [ev(c).get("n", ev(c)["type"]) for c in second] == [4, 5, 6, "done"]     # exactly the missed events, in order


def test_publishing_never_raises_when_redis_is_down():
    class Dead:
        def xadd(self, *a, **k):
            raise redis.ConnectionError("down")

        def set(self, *a, **k):
            raise redis.ConnectionError("down")

        def expire(self, *a, **k):
            raise redis.ConnectionError("down")

    pub = EventPublisher(Dead(), 10, 10)
    assert pub.publish(JID, "progress", n=1) is None and pub.publish(JID, "done") is None   # the job must never fail on this


def test_terminal_event_is_published_at_most_once_even_if_several_actors_try():
    sync, _ = make()
    pub = EventPublisher(sync, 100, 100)
    assert pub.publish(JID, "done") is not None
    assert pub.publish(JID, "done") is None and pub.publish(JID, "error", message="late zombie") is None
    types = [json.loads(f["d"])["type"] for _, f in sync.xrange(stream_key(JID))]
    assert types == ["done"]
    pub.publish(JID, "progress", n=1)
    pub.publish(JID, "progress", n=1)                                           # non-terminal events may repeat (idempotent for UI)
    assert len(sync.xrange(stream_key(JID))) == 3


class FlakyAsyncRedis:
    """Delegates to a real (fake) Redis but fails the first `fail_reads` XREADs, like a connection that drops and returns."""

    def __init__(self, real, fail_reads=0, down_at_connect=False):
        self.real, self.fail_reads, self.down = real, fail_reads, down_at_connect

    async def xrange(self, *a, **k):
        if self.down:
            raise redis.ConnectionError("down at connect")
        return await self.real.xrange(*a, **k)

    async def xread(self, *a, **k):
        if self.fail_reads > 0:
            self.fail_reads -= 1
            raise redis.ConnectionError("connection dropped")
        return await self.real.xread(*a, **k)


def test_redis_outage_degrades_to_database_progress_and_still_finishes():
    _, a = make()
    states = iter([{"status": "running", "progress": 0.4}, {"status": "running", "progress": 0.7},
                   {"status": "done", "progress": 1.0}])
    out = collect(FlakyAsyncRedis(a, fail_reads=99, down_at_connect=True), snapshot=lambda: _ret(next(states)), max_s=30)
    types = [e["type"] for e in events_of(out)]
    assert types[:2] == ["snapshot", "snapshot"] and types[-2:] == ["snapshot", "done"]     # progress came from the DB
    assert [e.get("progress") for e in events_of(out) if e["type"] == "snapshot"][:2] == [0.4, 0.7]


def test_redis_returning_mid_stream_resumes_live_events():
    sync, a = make()
    pub = EventPublisher(sync, 100, 100)
    pub.publish(JID, "stage")
    pub.publish(JID, "done")
    flaky = FlakyAsyncRedis(a, fail_reads=1)                                     # first read fails, then Redis is back
    out = collect(flaky, snapshot=lambda: _ret({"status": "running", "progress": 0.5}), max_s=30)
    types = [e["type"] for e in events_of(out)]
    assert "snapshot" in types and types[-2:] == ["stage", "done"]               # degraded once, then the real stream resumed


def test_outage_at_connect_for_an_already_finished_job_still_closes_cleanly():
    _, a = make()
    out = collect(FlakyAsyncRedis(a, fail_reads=99, down_at_connect=True), snapshot=lambda: _ret({"status": "error", "error": "boom"}))
    assert [e["type"] for e in events_of(out)] == ["snapshot", "error"]


def test_event_published_between_two_blocking_reads_is_not_lost():
    """Regression: with an empty stream we must read from 0-0, not "$" (which Redis re-resolves on every XREAD call, so
    anything published in the gap between two reads would be skipped and the client would wait for an event that already
    happened)."""
    sync, a = make()
    pub = EventPublisher(sync, 100, 100)
    calls = {"n": 0}

    async def snapshot():
        calls["n"] += 1
        if calls["n"] == 2:                      # call 1 = at connect; call 2 = the quiet period AFTER the first read timed out
            pub.publish(JID, "done")             # the job finishes exactly in the gap before the next XREAD
        return {"status": "running", "progress": 0.5}

    out = collect(a, snapshot=snapshot, idle=4, max_s=10)
    assert "done" in [e["type"] for e in events_of(out)], [e["type"] for e in events_of(out)]
