"""Crash recovery, driven through the real sweeper with an injected clock (no sleeping, no Celery, no GPU)."""
import pytest

for mod in ("sqlalchemy", "alembic", "pydantic_settings", "fastapi", "bcrypt"):
    pytest.importorskip(mod)

from datetime import UTC, datetime, timedelta  # noqa: E402

from app.db.base import session_scope  # noqa: E402
from app.db.repositories import JobRepository  # noqa: E402
from app.services.recovery import recover_jobs  # noqa: E402
from app.services.storage import JobStorage  # noqa: E402
from tests.orm_helpers import (  # noqa: E402
    FailingDispatcher, NullPublisher, RecordingDispatcher, add_job, add_user, get_job, make_settings, migrate,
    session_factory,
)

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


class World:
    def __init__(self, tmp_path, monkeypatch, **cfg):
        url = migrate(tmp_path, monkeypatch)
        self.sf = session_factory(url)
        self.cfg = make_settings(tmp_path, url, stale_job_seconds=300, redispatch_after_seconds=1800,
                                 undispatched_grace_seconds=60, **cfg)
        self.storage = JobStorage(tmp_path / "jobs")
        self.user = add_user(self.sf, "solo")
        self.dispatcher = RecordingDispatcher()
        self.published: list[tuple] = []

        class Pub(NullPublisher):
            def publish(inner, job_id, type_, **data):
                self.published.append((job_id, type_))

        self.publisher = Pub()

    def job(self, status, **kw):
        jid = add_job(self.sf, self.user, status, **kw)
        d = self.storage.create(jid)
        (d / "meeting.wav").write_bytes(b"x" * 100)
        return jid

    def sweep(self, now, dispatcher=None):
        return recover_jobs(self.sf, self.cfg, dispatcher or self.dispatcher, self.storage, self.publisher, now=now)

    def claim(self, jid, worker, now):
        with session_scope(self.sf) as s:
            return JobRepository(s).claim(jid, worker, now)


def test_stale_running_job_is_requeued_and_redispatched(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    jid = w.job("running", attempts=1, heartbeat_at=T0 - timedelta(minutes=10), worker_id="dead-worker")
    stats = w.sweep(T0)
    row = get_job(w.sf, jid)
    assert row.status == "queued" and row.attempts == 1                       # attempts are counted when a worker CLAIMS
    assert w.dispatcher.ids == [jid] and stats["requeued"] == 1
    assert (tmp_path / "jobs" / jid / "meeting.wav").exists()                 # inputs are kept for the retry


def test_a_live_worker_is_left_alone(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    jid = w.job("running", attempts=1, heartbeat_at=T0 - timedelta(seconds=60))
    w.sweep(T0)
    assert get_job(w.sf, jid).status == "running" and w.dispatcher.ids == []


def test_another_worker_can_take_over_and_a_third_cannot(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    jid = w.job("running", attempts=1, heartbeat_at=T0 - timedelta(minutes=10), worker_id="dead-worker")
    w.sweep(T0)
    assert w.claim(jid, "worker-B", T0)                                         # picks the redelivered message up
    assert not w.claim(jid, "worker-C", T0)                                     # a duplicate delivery is a no-op
    row = get_job(w.sf, jid)
    assert row.status == "running" and row.worker_id == "worker-B" and row.attempts == 2


def test_repeated_crashes_stop_at_max_attempts_and_never_exceed_it(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)                                            # job_max_attempts = 3
    jid = w.job("queued", dispatched_at=T0)
    now = T0
    for cycle in range(1, 10):
        if get_job(w.sf, jid).status != "queued":
            break
        assert w.claim(jid, f"worker-{cycle}", now)                             # a worker starts it... and then dies
        now += timedelta(minutes=10)                                            # no heartbeats for 10 minutes
        w.sweep(now)
        assert get_job(w.sf, jid).attempts <= 3
    row = get_job(w.sf, jid)
    assert row.status == "error" and row.attempts == 3                          # exhausted: failed, not stuck, not looping
    assert "stopped responding" in row.error_message
    assert len(w.dispatcher.ids) == 2                                           # re-sent after crashes 1 and 2 only
    assert (tmp_path / "jobs" / jid / "meeting.wav").exists() and row.expires_at is not None
    assert (jid, "error") in w.published


def test_stale_job_with_a_pending_cancel_is_cancelled_not_retried(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    jid = w.job("running", attempts=1, cancel_requested=True, heartbeat_at=T0 - timedelta(minutes=10))
    w.sweep(T0)
    assert get_job(w.sf, jid).status == "cancelled" and w.dispatcher.ids == []


def test_queued_job_whose_message_was_never_confirmed_is_sent_after_the_grace_period(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    fresh = w.job("queued", created_at=T0 - timedelta(seconds=20), dispatched_at=None)    # publish may still be in flight
    lost = w.job("queued", created_at=T0 - timedelta(seconds=120), dispatched_at=None)    # publish failed / API crashed
    w.sweep(T0)
    assert w.dispatcher.ids == [lost] and get_job(w.sf, fresh).dispatched_at is None
    assert get_job(w.sf, lost).dispatched_at is not None                        # now confirmed: not re-sent on every sweep
    w.dispatcher.ids.clear()
    w.sweep(T0 + timedelta(seconds=45))                                          # fresh job is now 65 s old > 60 s grace
    assert w.dispatcher.ids == [fresh]                                          # ...and only it is re-sent


def test_queued_job_is_redispatched_only_after_the_long_interval(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    jid = w.job("queued", dispatched_at=T0 - timedelta(minutes=5))
    w.sweep(T0)
    assert w.dispatcher.ids == []                                                # waiting in the queue is normal
    w.sweep(T0 + timedelta(minutes=40))
    assert w.dispatcher.ids == [jid]


def test_failed_redispatch_is_retried_on_the_next_sweep_not_half_an_hour_later(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    jid = w.job("queued", created_at=T0 - timedelta(minutes=5), dispatched_at=None)
    broken = FailingDispatcher()
    stats = w.sweep(T0, broken)
    assert broken.attempts == 1 and stats["dispatch_failed"] == 1
    assert get_job(w.sf, jid).status == "queued" and get_job(w.sf, jid).dispatched_at is None   # still queued, still pending
    w.sweep(T0 + timedelta(seconds=90))                                          # Redis is back
    assert w.dispatcher.ids == [jid] and get_job(w.sf, jid).dispatched_at is not None


def test_abandoned_uploads_are_removed_but_active_uploads_and_queued_jobs_are_not(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    old = w.job("uploading", created_at=T0 - timedelta(hours=2))
    young = w.job("uploading", created_at=T0 - timedelta(minutes=5))
    queued = w.job("queued", created_at=T0 - timedelta(hours=2), dispatched_at=T0)
    stats = w.sweep(T0)
    assert get_job(w.sf, old) is None and not (tmp_path / "jobs" / old).exists() and stats["abandoned_uploads"] == 1
    assert get_job(w.sf, young) is not None and get_job(w.sf, queued).status == "queued"


def test_sweeping_twice_is_harmless(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    jid = w.job("running", attempts=1, heartbeat_at=T0 - timedelta(minutes=10))
    w.sweep(T0)
    w.sweep(T0)                                                                  # e.g. two maintenance workers at once
    assert w.dispatcher.ids == [jid] and get_job(w.sf, jid).status == "queued"
