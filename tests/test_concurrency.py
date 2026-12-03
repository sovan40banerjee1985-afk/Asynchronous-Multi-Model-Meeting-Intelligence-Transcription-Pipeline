"""Admission control, quota, idempotency and status races through the REAL services and repositories.
(The same designs are proven with raw SQL in test_db_concurrency_raw.py, which runs without any dependencies.)"""
import pytest

for mod in ("sqlalchemy", "alembic", "pydantic_settings", "fastapi", "bcrypt"):
    pytest.importorskip(mod)

from datetime import UTC, datetime  # noqa: E402

from app.core.errors import (  # noqa: E402
    Conflict, IdempotencyKeyReused, QuotaExceeded, ServiceUnavailable, TooManyActiveJobs,
)
from app.db.base import session_scope  # noqa: E402
from app.db.repositories import JobRepository  # noqa: E402
from app.domain.entities import JobStatus as S  # noqa: E402
from app.schemas.jobs import JobForm  # noqa: E402
from tests.orm_helpers import (  # noqa: E402
    FailingDispatcher, RecordingDispatcher, add_job, add_user, build_service, get_job, make_settings, migrate,
    run_threads, session_factory,
)

MB = 1 << 20
FORM = JobForm(recording_consent=True, title="T")


def setup(tmp_path, monkeypatch, **cfg):
    url = migrate(tmp_path, monkeypatch)
    return session_factory(url), make_settings(tmp_path, url, **cfg)


def reserve(sf, cfg, tmp_path, user, **kw):
    svc, s = build_service(sf, cfg, tmp_path)
    try:
        return svc.reserve(user, FORM, has_samples=False, reserve_bytes=kw.pop("reserve_bytes", MB), ip=None, **kw)
    finally:
        s.close()


# ------------------------------------------------------------------ admission is atomic
def test_queue_depth_is_exact_under_concurrency(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch, max_queue_depth=3)
    users = [add_user(sf, f"u{i}") for i in range(10)]
    out = run_threads(10, lambda i: reserve(sf, cfg, tmp_path, users[i]))
    assert sum(1 for o in out if not isinstance(o, BaseException)) == 3
    assert all(isinstance(o, ServiceUnavailable) for o in out if isinstance(o, BaseException))
    with session_scope(sf) as s:
        assert JobRepository(s).count_active() == 3


def test_per_user_active_limit_is_exact_under_concurrency(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch, max_active_jobs_per_user=2)
    u = add_user(sf, "solo")
    out = run_threads(8, lambda i: reserve(sf, cfg, tmp_path, u))
    assert sum(1 for o in out if not isinstance(o, BaseException)) == 2
    assert all(isinstance(o, TooManyActiveJobs) for o in out if isinstance(o, BaseException))


def test_quota_counts_uploads_still_in_flight(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch, daily_upload_quota_mb=10)
    u = add_user(sf, "solo")
    out = run_threads(6, lambda i: reserve(sf, cfg, tmp_path, u, reserve_bytes=4 * MB))
    assert sum(1 for o in out if not isinstance(o, BaseException)) == 2          # 4 + 4 = 8 <= 10 < 12
    assert all(isinstance(o, QuotaExceeded) for o in out if isinstance(o, BaseException))


def test_review_scenario_missing_content_length_reserves_the_worst_case(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch, daily_upload_quota_mb=500, max_request_mb=300)
    u = add_user(sf, "heavy")
    add_job(sf, u, "done", upload_bytes=490 * MB)
    worst_case = cfg.max_request_mb * MB                                          # what the route reserves with no header
    with pytest.raises(QuotaExceeded):
        reserve(sf, cfg, tmp_path, u, reserve_bytes=worst_case)
    reserve(sf, cfg, tmp_path, u, reserve_bytes=5 * MB)                           # an honest small upload still fits


def test_finalize_rechecks_the_actual_size_and_removes_the_job(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch, daily_upload_quota_mb=10)
    u = add_user(sf, "solo")
    add_job(sf, u, "done", upload_bytes=8 * MB)
    res = reserve(sf, cfg, tmp_path, u, reserve_bytes=1 * MB)                     # declared 1 MB: fits
    svc, s = build_service(sf, cfg, tmp_path)
    with pytest.raises(QuotaExceeded):                                            # but 5 MB actually arrived: 8 + 5 > 10
        svc.finalize(res.job.id, user=u, source_name="video.wav", samples=[], upload_bytes=5 * MB, media_seconds=4.0, ip=None)
    s.close()
    assert get_job(sf, res.job.id) is None and not (tmp_path / "jobs" / res.job.id).exists()


# ------------------------------------------------------------------ dispatch failure never loses a committed job
def test_ambiguous_dispatch_failure_keeps_the_job_queued_and_its_files(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch)
    u = add_user(sf, "solo")
    res = reserve(sf, cfg, tmp_path, u)
    (tmp_path / "jobs" / res.job.id / "video.wav").write_bytes(b"audio")
    dispatcher = FailingDispatcher()
    svc, s = build_service(sf, cfg, tmp_path, dispatcher)
    job = svc.finalize(res.job.id, user=u, source_name="video.wav", samples=[], upload_bytes=5, media_seconds=4.0, ip=None)
    s.close()
    assert dispatcher.attempts == 1
    row = get_job(sf, res.job.id)
    assert row.status == "queued" and row.dispatched_at is None                    # NOT deleted, flagged for the sweeper
    assert (tmp_path / "jobs" / res.job.id / "video.wav").exists()
    assert job.id == res.job.id


def test_abort_creation_never_deletes_a_queued_job(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch)
    u = add_user(sf, "solo")
    jid = add_job(sf, u, "queued")
    (tmp_path / "jobs" / jid).mkdir(parents=True)
    (tmp_path / "jobs" / jid / "video.wav").write_bytes(b"precious recording")
    svc, s = build_service(sf, cfg, tmp_path)
    svc.abort_creation(jid)
    s.close()
    assert get_job(sf, jid).status == "queued"
    assert (tmp_path / "jobs" / jid / "video.wav").read_bytes() == b"precious recording"   # files untouched too
    jid2 = add_job(sf, u, "uploading")
    svc, s = build_service(sf, cfg, tmp_path)
    svc.abort_creation(jid2)
    s.close()
    assert get_job(sf, jid2) is None                                               # only never-queued uploads are removed


# ------------------------------------------------------------------ idempotency
def test_same_key_concurrently_creates_exactly_one_job(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch)
    u = add_user(sf, "alice")
    out = run_threads(8, lambda i: reserve(sf, cfg, tmp_path, u, idempotency_key="7c9e1f2a-aaaa-bbbb", fingerprint="fp"))
    results = [o for o in out if not isinstance(o, BaseException)]
    assert len(results) == 8, out
    assert sum(1 for r in results if not r.replayed) == 1 and len({r.job.id for r in results}) == 1
    assert all(r.job.status == "uploading" for r in results if r.replayed)         # the route turns this into HTTP 409


def test_key_reuse_with_a_different_request_is_rejected_and_keys_are_per_user(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch)
    alice, bob = add_user(sf, "alice"), add_user(sf, "bob")
    first = reserve(sf, cfg, tmp_path, alice, idempotency_key="shared-key-123", fingerprint="A")
    with pytest.raises(IdempotencyKeyReused):
        reserve(sf, cfg, tmp_path, alice, idempotency_key="shared-key-123", fingerprint="DIFFERENT")
    other = reserve(sf, cfg, tmp_path, bob, idempotency_key="shared-key-123", fingerprint="A")
    assert not other.replayed and other.job.id != first.job.id


def test_a_replay_is_not_blocked_by_a_full_queue(tmp_path, monkeypatch):
    sf, cfg = setup(tmp_path, monkeypatch, max_queue_depth=1)
    u = add_user(sf, "alice")
    first = reserve(sf, cfg, tmp_path, u, idempotency_key="retry-me-12345", fingerprint="A")
    again = reserve(sf, cfg, tmp_path, u, idempotency_key="retry-me-12345", fingerprint="A")   # queue is full (1/1)
    assert again.replayed and again.job.id == first.job.id
    with pytest.raises(ServiceUnavailable):
        reserve(sf, cfg, tmp_path, add_user(sf, "bob"))


# ------------------------------------------------------------------ status races
def test_completion_cancellation_and_error_race_has_one_winner(tmp_path, monkeypatch):
    sf, _ = setup(tmp_path, monkeypatch)
    u = add_user(sf, "solo")
    targets = [S.DONE, S.CANCELLED, S.ERROR]
    for _ in range(15):
        jid = add_job(sf, u, "running")

        def attempt(i):
            with session_scope(sf) as s:
                return targets[i], JobRepository(s).transition(jid, targets[i], from_=[S.RUNNING])

        results = run_threads(3, attempt)
        winners = [t for t, ok in results if ok]
        assert len(winners) == 1, results
        assert get_job(sf, jid).status == winners[0].value


def test_claim_versus_cancel_of_a_queued_job_has_one_winner(tmp_path, monkeypatch):
    sf, _ = setup(tmp_path, monkeypatch)
    u = add_user(sf, "solo")
    now = datetime.now(UTC)
    for _ in range(15):
        jid = add_job(sf, u, "queued")

        def attempt(i):
            with session_scope(sf) as s:
                repo = JobRepository(s)
                return ("claim", repo.claim(jid, "w1", now)) if i == 0 else ("cancel", repo.cancel_if_not_started(jid, now))

        out = run_threads(2, attempt)
        assert sum(ok for _, ok in out) == 1, out
        assert get_job(sf, jid).status == ("running" if dict(out)["claim"] else "cancelled")


def test_duplicate_delivery_is_claimed_once(tmp_path, monkeypatch):
    sf, _ = setup(tmp_path, monkeypatch)
    jid = add_job(sf, add_user(sf, "solo"), "queued")

    def claim(i):
        with session_scope(sf) as s:
            return JobRepository(s).claim(jid, f"worker-{i}", datetime.now(UTC))

    assert sum(run_threads(6, claim)) == 1 and get_job(sf, jid).attempts == 1


def test_finished_jobs_are_immutable(tmp_path, monkeypatch):
    sf, _ = setup(tmp_path, monkeypatch)
    u = add_user(sf, "solo")
    for status in ("done", "error", "cancelled"):
        jid = add_job(sf, u, status)
        with session_scope(sf) as s:
            repo = JobRepository(s)
            assert not repo.transition(jid, S.CANCELLED) and not repo.transition(jid, S.DONE) and not repo.transition(jid, S.ERROR)
            assert not repo.claim(jid, "w", datetime.now(UTC)) and not repo.request_cancel(jid)
        assert get_job(sf, jid).status == status


def test_cancel_rules_by_state_and_completion_wins_over_a_late_cancel_request(tmp_path, monkeypatch):
    sf, _ = setup(tmp_path, monkeypatch)
    u = add_user(sf, "solo")
    now = datetime.now(UTC)
    # queued: cancelled immediately; running: only flagged (the worker stops at its next checkpoint); done: untouched
    for status, expect_status, flagged_or_cancelled in (("queued", "cancelled", True), ("running", "running", True),
                                                         ("done", "done", False)):
        jid = add_job(sf, u, status)
        with session_scope(sf) as s:
            repo = JobRepository(s)
            acted = repo.cancel_if_not_started(jid, now) or repo.request_cancel(jid)
        assert acted == flagged_or_cancelled and get_job(sf, jid).status == expect_status
    # a cancel REQUEST on a running job does not stop it from completing first: completion wins, state stays coherent
    jid = add_job(sf, u, "running")
    with session_scope(sf) as s:
        repo = JobRepository(s)
        assert repo.request_cancel(jid)
        assert repo.transition(jid, S.DONE, from_=[S.RUNNING])
    row = get_job(sf, jid)
    assert row.status == "done" and row.cancel_requested is True
