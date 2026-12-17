"""End-to-end API behaviour on SQLite + fakeredis with a recording dispatcher (no Celery, no GPU).
Skipped unless the API requirements are installed. Needs ffmpeg for the upload tests."""
import json
import hashlib
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest

for mod in ("fastapi", "sqlalchemy", "alembic", "fakeredis", "httpx", "celery", "bcrypt", "pydantic_settings"):
    pytest.importorskip(mod)
import fakeredis  # noqa: E402
import fakeredis.aioredis  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import Settings, get_settings  # noqa: E402
from app.core.metrics import HTTP_REQUEST_SECONDS  # noqa: E402
from app.db.models import AuditLog, Job  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.events import EventPublisher  # noqa: E402
from app.services.ratelimit import RateLimiter  # noqa: E402

PW = "Correct-Horse-9"
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


class RecordingDispatcher:
    def __init__(self):
        self.ids = []

    def dispatch(self, job_id):
        self.ids.append(job_id)


@contextmanager
def make_client(tmp_path, monkeypatch, peer=None, **overrides):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    # Alembic loads settings in a separate module. Prevent the repository's
    # deployment .env from overriding this isolated test database/config.
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("FORCE_HTTPS", "false")
    command.upgrade(Config("alembic.ini"), "head")
    cfg = dict(database_url=url, data_dir=tmp_path / "data", bcrypt_rounds=4, log_json=False, env="dev",
               rl_login_per_min=5, max_media_seconds=60)
    cfg.update(overrides)
    app = create_app(Settings(**cfg))
    server = fakeredis.FakeServer()
    sync = fakeredis.FakeRedis(server=server, decode_responses=True)
    app.state.redis, app.state.limiter = sync, RateLimiter(sync)
    app.state.publisher = EventPublisher(sync, 1000, 3600)
    app.state.async_redis = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
    app.state.dispatcher = RecordingDispatcher()
    with TestClient(app, client=(peer, 50000)) if peer else TestClient(app) as c:
        c.app_state = app.state
        yield c


@pytest.fixture
def client(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch) as c:
        yield c


@pytest.fixture(scope="session")
def wav_bytes(tmp_path_factory):
    p = tmp_path_factory.mktemp("media") / "a.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=duration=4",
                    "-ar", "16000", str(p)], check=True)
    return p.read_bytes()


@pytest.fixture(scope="session")
def wav_bytes_other(tmp_path_factory):
    """A DIFFERENT recording with exactly the same length (and, in the tests, the same file name) as `wav_bytes`."""
    p = tmp_path_factory.mktemp("media2") / "b.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=880:duration=4",
                    "-ar", "16000", str(p)], check=True)
    return p.read_bytes()


def register(client, email, tenant="Acme"):
    r = client.post("/api/auth/register", json={"tenant_name": tenant, "email": email, "password": PW})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def upload(client, headers, wav, **data):
    form = {"recording_consent": "true", "title": "Weekly"} | data
    return client.post("/api/jobs", headers=headers, data=form, files={"video": ("m.wav", wav, "audio/wav")})


def jobs_dir_entries(client):
    d = client.app_state.storage.root
    return [p for p in d.iterdir()] if d.exists() else []


# ------------------------------------------------------------------ auth
def test_register_login_me_and_error_shape(client):
    h = register(client, "a@acme.com")
    me = client.get("/api/auth/me", headers=h).json()
    assert me["email"] == "a@acme.com" and me["role"] == "admin" and me["tenant_name"] == "Acme"
    r = client.post("/api/auth/login", json={"email": "a@acme.com", "password": PW})
    assert r.status_code == 200 and r.json()["token_type"] == "bearer"
    bad = client.post("/api/auth/login", json={"email": "a@acme.com", "password": "wrong-Password-1"})
    assert bad.status_code == 401 and bad.json()["error"]["code"] == "unauthorized"
    assert bad.json()["error"]["request_id"] and "x-request-id" in bad.headers


def test_refresh_rotation_reuse_revokes_family_and_logout(client):
    register(client, "refresh@example.com")
    login = client.post("/api/auth/login", json={"email": "refresh@example.com", "password": PW})
    assert login.status_code == 200
    first = client.cookies.get("mom_refresh")
    assert first
    assert client.post("/api/auth/refresh", json={}).status_code == 200
    second = client.cookies.get("mom_refresh")
    assert second and second != first
    assert client.post("/api/auth/refresh", json={}, cookies={"mom_refresh": first}).status_code == 401
    assert client.post("/api/auth/refresh", json={}, cookies={"mom_refresh": second}).status_code == 401
    client.post("/api/auth/login", json={"email": "refresh@example.com", "password": PW})
    current = client.cookies.get("mom_refresh")
    assert client.post("/api/auth/logout").status_code == 204
    assert client.post("/api/auth/refresh", json={}, cookies={"mom_refresh": current}).status_code == 401


def test_concurrent_refresh_attempts_revoke_family(client):
    from app.db.models import RefreshToken

    register(client, "race-refresh@example.com")
    client.post("/api/auth/login", json={"email": "race-refresh@example.com", "password": PW})
    raw = client.cookies.get("mom_refresh")
    digest = hashlib.sha256(raw.encode()).hexdigest()
    barrier = Barrier(2)

    def attempt():
        barrier.wait()
        return client.post("/api/auth/refresh", json={}, cookies={"mom_refresh": raw}).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(lambda _: attempt(), range(2)))
    assert statuses.count(200) == 1
    assert 401 in statuses
    with client.app_state.session_factory() as session:
        old = session.get(RefreshToken, digest)
        assert old and old.consumed_at is not None
        assert session.query(RefreshToken).filter_by(family_id=old.family_id, revoked_at=None).count() == 0


def test_refresh_rejects_expired_malformed_inactive_and_password_changed(client):
    import hashlib
    from datetime import UTC, datetime, timedelta

    from app.db.models import RefreshToken, User
    from app.core.security import hash_password

    register(client, "expiry-refresh@example.com")
    client.post("/api/auth/login", json={"email": "expiry-refresh@example.com", "password": PW})
    raw = client.cookies.get("mom_refresh")
    digest = hashlib.sha256(raw.encode()).hexdigest()
    with client.app_state.session_factory() as session:
        token_row = session.get(RefreshToken, digest)
        token_row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        session.commit()
    assert client.post("/api/auth/refresh", json={}).status_code == 401
    assert client.post("/api/auth/refresh", json={}, cookies={"mom_refresh": "malformed"}).status_code == 401

    # Fresh credentials bind to the current password hash and active account.
    client.post("/api/auth/login", json={"email": "expiry-refresh@example.com", "password": PW})
    raw = client.cookies.get("mom_refresh")
    with client.app_state.session_factory() as session:
        user = session.query(User).filter_by(email="expiry-refresh@example.com").one()
        user.password_hash = hash_password("Changed-Password-8", rounds=4)
        session.commit()
    assert client.post("/api/auth/refresh", json={}, cookies={"mom_refresh": raw}).status_code == 401

    client.post("/api/auth/login", json={"email": "expiry-refresh@example.com", "password": "Changed-Password-8"})
    raw = client.cookies.get("mom_refresh")
    with client.app_state.session_factory() as session:
        user = session.query(User).filter_by(email="expiry-refresh@example.com").one()
        user.is_active = False
        session.commit()
    assert client.post("/api/auth/refresh", json={}, cookies={"mom_refresh": raw}).status_code == 401


def test_weak_password_rejected_with_details(client):
    r = client.post("/api/auth/register", json={"tenant_name": "X Co", "email": "x@x.com", "password": "short"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_login_is_rate_limited(client):
    register(client, "a@acme.com")
    codes = [client.post("/api/auth/login", json={"email": "a@acme.com", "password": "nope-Nope-1"}).status_code
             for _ in range(8)]
    assert 429 in codes and codes[0] == 401
    r = client.post("/api/auth/login", json={"email": "a@acme.com", "password": PW})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_unauthenticated_requests_are_rejected(client):
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_security_headers_and_health(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff" and "frame-ancestors 'none'" in r.headers["content-security-policy"]


def test_request_histogram_records_normal_requests_and_excludes_metrics(client):
    def samples():
        return [sample for family in HTTP_REQUEST_SECONDS.collect() for sample in family.samples]

    def count_total():
        return sum(sample.value for sample in samples() if sample.name == "mom_http_request_duration_seconds_count")

    before = count_total()
    response = client.get("/api/auth/me")
    assert response.status_code == 401

    observed = samples()
    count = next(
        sample for sample in observed
        if sample.name == "mom_http_request_duration_seconds_count"
        and sample.labels == {"method": "GET", "route": "/api/auth/me", "status": "401"}
    )
    inf_bucket = next(
        sample for sample in observed
        if sample.name == "mom_http_request_duration_seconds_bucket"
        and sample.labels == {"method": "GET", "route": "/api/auth/me", "status": "401", "le": "+Inf"}
    )
    assert count.value >= 1
    assert inf_bucket.value == count.value
    assert count_total() == before + 1

    # Monitoring and health endpoints stay out of the request histogram.
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert count_total() == before + 1


# ------------------------------------------------------------------ jobs
@needs_ffmpeg
def test_create_job_dispatches_and_requires_consent(client, wav_bytes):
    h = register(client, "a@acme.com")
    r = upload(client, h, wav_bytes, recording_consent="false")
    assert r.status_code == 422 and r.json()["error"]["code"] == "consent_required"
    assert client.app_state.dispatcher.ids == [] and jobs_dir_entries(client) == []

    r = upload(client, h, wav_bytes)
    assert r.status_code == 202, r.text
    jid = r.json()["job_id"]
    assert client.app_state.dispatcher.ids == [jid]
    job = client.get(f"/api/jobs/{jid}", headers=h).json()
    assert job["status"] == "queued" and job["title"] == "Weekly" and 3 < job["media_seconds"] < 5


@needs_ffmpeg
def test_voice_samples_need_their_own_consent(client, wav_bytes):
    h = register(client, "a@acme.com")
    r = client.post("/api/jobs", headers=h, data={"recording_consent": "true", "sample_names": "Asha"},
                    files=[("video", ("m.wav", wav_bytes, "audio/wav")), ("sample_files", ("s.wav", wav_bytes, "audio/wav"))])
    assert r.status_code == 422 and "biometric" in r.json()["error"]["message"]


@needs_ffmpeg
def test_hostile_uploads_are_rejected_and_leave_nothing_behind(client, wav_bytes):
    h = register(client, "a@acme.com")
    r = client.post("/api/jobs", headers=h, data={"recording_consent": "true"},
                    files={"video": ("evil.exe", b"MZ" + b"\0" * 100, "application/octet-stream")})
    assert r.status_code == 415
    r = client.post("/api/jobs", headers=h, data={"recording_consent": "true"},
                    files={"video": ("fake.wav", b"this is not audio" * 100, "audio/wav")})
    assert r.status_code == 415
    assert jobs_dir_entries(client) == [] and client.get("/api/jobs", headers=h).json() == []
    assert client.app_state.dispatcher.ids == []




@needs_ffmpeg
def test_failed_job_can_be_retried_when_input_is_retained(client, wav_bytes):
    h = register(client, "retry@acme.com")
    jid = upload(client, h, wav_bytes).json()["job_id"]
    st = client.app_state

    # Simulate a worker failure while retaining the uploaded input.
    with st.session_factory() as s:
        job = s.get(Job, jid)
        job.status = "error"
        job.attempts = 1
        job.max_attempts = 3
        job.finished_at = datetime.now(UTC)
        job.expires_at = datetime.now(UTC) + timedelta(hours=1)
        job.error_message = "temporary model/cache failure"
        s.commit()

    response = client.post(f"/api/jobs/{jid}/retry", headers=h)
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "queued"
    assert st.dispatcher.ids == [jid, jid]

    # A second retry cannot win because the job is no longer in ERROR.
    again = client.post(f"/api/jobs/{jid}/retry", headers=h)
    assert again.status_code == 409
    assert st.dispatcher.ids == [jid, jid]


@needs_ffmpeg
def test_exhausted_job_with_checkpoint_gets_one_audited_recovery_attempt(client, wav_bytes):
    h = register(client, "checkpoint-recovery@acme.com")
    jid = upload(client, h, wav_bytes).json()["job_id"]
    st = client.app_state

    with st.session_factory() as s:
        job = s.get(Job, jid)
        job.status = "error"
        job.attempts = 3
        job.max_attempts = 3
        job.finished_at = datetime.now(UTC)
        job.expires_at = datetime.now(UTC) + timedelta(hours=1)
        job.transcript_enc = st.cipher.encrypt("[00:00-00:04] Speaker 1: hello")
        job.speaker_map_enc = st.cipher.encrypt(
            json.dumps({"Speaker 1": {"name": None, "score": None, "margin": None, "reason": "no_samples"}})
        )
        s.commit()

    response = client.post(f"/api/jobs/{jid}/retry", headers=h)
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "queued"
    assert response.json()["attempts"] == 3
    assert st.dispatcher.ids == [jid, jid]

    with st.session_factory() as s:
        job = s.get(Job, jid)
        assert job.attempts == 3  # the existing count is preserved until claim
        assert job.max_attempts == 4  # exactly one bounded recovery claim
        events = s.query(AuditLog).filter_by(
            action="job.checkpoint_recovery_requested",
            resource_id=jid,
        ).all()
        assert len(events) == 1

        # Model the recovery attempt failing; the same job cannot extend its
        # attempt budget for a second time.
        job.status = "error"
        job.attempts = 4
        job.finished_at = datetime.now(UTC)
        s.commit()

    second = client.post(f"/api/jobs/{jid}/retry", headers=h)
    assert second.status_code == 409
    assert st.dispatcher.ids == [jid, jid]


@needs_ffmpeg
def test_exhausted_job_without_checkpoint_cannot_extend_attempt_budget(client, wav_bytes):
    h = register(client, "checkpoint-missing@acme.com")
    jid = upload(client, h, wav_bytes).json()["job_id"]
    st = client.app_state
    with st.session_factory() as s:
        job = s.get(Job, jid)
        job.status = "error"
        job.attempts = 3
        job.max_attempts = 3
        job.finished_at = datetime.now(UTC)
        job.expires_at = datetime.now(UTC) + timedelta(hours=1)
        s.commit()

    response = client.post(f"/api/jobs/{jid}/retry", headers=h)
    assert response.status_code == 409
    with st.session_factory() as s:
        job = s.get(Job, jid)
        assert job.attempts == 3 and job.max_attempts == 3
    assert st.dispatcher.ids == [jid]


@needs_ffmpeg
def test_failed_job_retry_rejects_missing_media(client, wav_bytes):
    h = register(client, "retry-missing@acme.com")
    jid = upload(client, h, wav_bytes).json()["job_id"]
    st = client.app_state

    with st.session_factory() as s:
        job = s.get(Job, jid)
        job.status = "error"
        job.attempts = 1
        job.finished_at = datetime.now(UTC)
        job.expires_at = datetime.now(UTC) + timedelta(hours=1)
        s.commit()

    st.storage.remove(jid)
    response = client.post(f"/api/jobs/{jid}/retry", headers=h)
    assert response.status_code == 409
    assert st.dispatcher.ids == [jid]


@needs_ffmpeg
def test_tenant_isolation_returns_404(client, wav_bytes):
    a = register(client, "a@acme.com", "Acme")
    b = register(client, "b@other.com", "Other")
    jid = upload(client, a, wav_bytes).json()["job_id"]
    for path in ("", "/result", "/minutes.md", "/transcript.txt", "/events"):
        assert client.get(f"/api/jobs/{jid}{path}", headers=b).status_code == 404, path
    assert client.post(f"/api/jobs/{jid}/cancel", headers=b).status_code == 404
    assert client.delete(f"/api/jobs/{jid}", headers=b).status_code == 404
    assert client.get("/api/jobs", headers=b).json() == []
    assert client.get(f"/api/jobs/{jid}", headers=a).status_code == 200


@needs_ffmpeg
def test_member_sees_only_own_jobs_admin_sees_all(client, wav_bytes):
    admin = register(client, "admin@acme.com")
    r = client.post("/api/admin/users", headers=admin, json={"email": "m@acme.com", "password": PW, "role": "member"})
    assert r.status_code == 201
    member = {"Authorization": "Bearer " + client.post("/api/auth/login", json={"email": "m@acme.com", "password": PW}).json()["access_token"]}
    jid = upload(client, admin, wav_bytes).json()["job_id"]
    assert client.get(f"/api/jobs/{jid}", headers=member).status_code == 404
    assert client.get("/api/jobs", headers=member).json() == []
    assert client.get(f"/api/jobs/{jid}", headers=admin).status_code == 200
    assert client.get("/api/admin/users", headers=member).status_code == 403
    assert client.get("/api/admin/audit", headers=member).status_code == 403


@needs_ffmpeg
def test_cancel_queued_job_cleans_up(client, wav_bytes):
    h = register(client, "a@acme.com")
    jid = upload(client, h, wav_bytes).json()["job_id"]
    r = client.post(f"/api/jobs/{jid}/cancel", headers=h)
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert jobs_dir_entries(client) == []
    assert client.post(f"/api/jobs/{jid}/cancel", headers=h).json()["status"] == "cancelled"  # idempotent


@needs_ffmpeg
def test_result_decrypts_is_audited_and_delete_purges(client, wav_bytes):
    h = register(client, "a@acme.com")
    jid = upload(client, h, wav_bytes).json()["job_id"]
    st = client.app_state
    minutes = {"summary": "We shipped.", "discussion_points": ["Release"], "decisions": ["Ship Friday"],
               "action_items": [{"action": "Write notes", "owner": "Ben", "deadline": "Thursday"}], "verification_notes": []}
    with st.session_factory() as s:
        job = s.get(Job, jid)
        job.status, job.finished_at = "done", datetime.now(UTC)
        job.expires_at = datetime.now(UTC) + timedelta(hours=1)
        job.transcript_enc = st.cipher.encrypt("[00:00-00:04] Ben: hello")
        job.minutes_enc = st.cipher.encrypt(json.dumps({"minutes": minutes, "attendees": ["Ben"]}))
        job.speaker_map_enc = st.cipher.encrypt(json.dumps({"SPEAKER_00": {"name": "Ben", "score": 0.8, "margin": 0.3, "reason": "matched"}}))
        s.commit()
        assert "hello" not in (job.transcript_enc or "")                      # ciphertext, not plaintext

    res = client.get(f"/api/jobs/{jid}/result", headers=h).json()
    assert res["minutes"]["decisions"] == ["Ship Friday"] and res["transcript"].endswith("hello")
    assert res["speakers"]["SPEAKER_00"]["name"] == "Ben"
    md = client.get(f"/api/jobs/{jid}/minutes.md", headers=h)
    assert md.status_code == 200 and "| Write notes | Ben | Thursday |" in md.text
    assert client.get(f"/api/jobs/{jid}/transcript.txt", headers=h).text.endswith("hello")

    actions = [a["action"] for a in client.get("/api/admin/audit", headers=h).json()]
    assert {"job.view_result", "job.download_minutes", "job.download_transcript", "auth.register"} <= set(actions)

    assert client.delete(f"/api/jobs/{jid}", headers=h).status_code == 204
    assert client.get(f"/api/jobs/{jid}/result", headers=h).status_code == 410
    with st.session_factory() as s:
        job = s.get(Job, jid)
        assert job.purged_at and job.transcript_enc is None and job.minutes_enc is None
        assert s.query(AuditLog).filter(AuditLog.action == "job.purge").count() == 1


@needs_ffmpeg
def test_delete_refuses_running_job(client, wav_bytes):
    h = register(client, "a@acme.com")
    jid = upload(client, h, wav_bytes).json()["job_id"]
    assert client.delete(f"/api/jobs/{jid}", headers=h).status_code == 409


@needs_ffmpeg
def test_queue_is_bounded(tmp_path, monkeypatch, wav_bytes):
    with make_client(tmp_path, monkeypatch, max_queue_depth=1, max_active_jobs_per_user=5) as c:
        a, b = register(c, "a@a.com", "Alpha"), register(c, "b@b.com", "Bravo")
        assert upload(c, a, wav_bytes).status_code == 202
        r = upload(c, b, wav_bytes)
        assert r.status_code == 503 and r.headers["retry-after"] == "120"


@needs_ffmpeg
def test_per_user_active_job_limit(tmp_path, monkeypatch, wav_bytes):
    with make_client(tmp_path, monkeypatch, max_active_jobs_per_user=1) as c:
        h = register(c, "a@a.com")
        assert upload(c, h, wav_bytes).status_code == 202
        r = upload(c, h, wav_bytes)
        assert r.status_code == 429 and r.json()["error"]["code"] == "too_many_active_jobs"


@needs_ffmpeg
def test_oversized_request_gets_413_with_request_id(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch, max_request_mb=1) as c:
        h = register(c, "a@a.com")
        r = c.post("/api/jobs", headers=h, data={"recording_consent": "true"},
                   files={"video": ("m.wav", b"\0" * (3 * 1024 * 1024), "audio/wav")})
        assert r.status_code == 413 and "x-request-id" in r.headers
        assert jobs_dir_entries(c) == []


def test_admin_cannot_demote_self_and_retention_is_validated(client):
    h = register(client, "a@acme.com")
    me = client.get("/api/auth/me", headers=h).json()
    assert client.patch(f"/api/admin/users/{me['id']}", headers=h, json={"is_active": False}).status_code == 409
    assert client.patch("/api/admin/tenant", headers=h, json={"retention_hours": 0}).status_code == 422
    assert client.patch("/api/admin/tenant", headers=h, json={"retention_hours": 72}).json()["retention_hours"] == 72
    assert client.get("/api/auth/me", headers=h).json()["retention_hours"] == 72


def test_deactivated_user_loses_access_immediately(client):
    admin = register(client, "admin@acme.com")
    uid = client.post("/api/admin/users", headers=admin, json={"email": "m@acme.com", "password": PW}).json()["id"]
    member = {"Authorization": "Bearer " + client.post("/api/auth/login", json={"email": "m@acme.com", "password": PW}).json()["access_token"]}
    assert client.get("/api/jobs", headers=member).status_code == 200
    assert client.patch(f"/api/admin/users/{uid}", headers=admin, json={"is_active": False}).status_code == 200
    assert client.get("/api/jobs", headers=member).status_code == 401


# ------------------------------------------------------------------ idempotency, dispatch failure, quota, proxy trust
@needs_ffmpeg
def test_retry_with_the_same_idempotency_key_returns_the_original_job(client, wav_bytes):
    h = register(client, "a@acme.com") | {"Idempotency-Key": "7c9e1f2a-1111-2222-3333-444455556666"}
    first = client.post("/api/jobs", headers=h, data={"recording_consent": "true", "title": "Weekly"},
                        files={"video": ("m.wav", wav_bytes, "audio/wav")})
    assert first.status_code == 202 and "idempotent-replay" not in first.headers
    again = client.post("/api/jobs", headers=h, data={"recording_consent": "true", "title": "Weekly"},
                        files={"video": ("m.wav", wav_bytes, "audio/wav")})              # the first response was "lost"
    assert again.status_code == 200 and again.headers["idempotent-replay"] == "true"
    assert again.json()["job_id"] == first.json()["job_id"]
    assert client.app_state.dispatcher.ids == [first.json()["job_id"]]                  # queued exactly once
    assert len(client.get("/api/jobs", headers=h).json()) == 1


@needs_ffmpeg
def test_idempotency_key_reused_for_a_different_request_is_rejected(client, wav_bytes):
    h = register(client, "a@acme.com") | {"Idempotency-Key": "reuse-key-0000-1111"}
    assert client.post("/api/jobs", headers=h, data={"recording_consent": "true", "title": "One"},
                       files={"video": ("m.wav", wav_bytes, "audio/wav")}).status_code == 202
    r = client.post("/api/jobs", headers=h, data={"recording_consent": "true", "title": "Another meeting"},
                    files={"video": ("m.wav", wav_bytes, "audio/wav")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "idempotency_key_reused"


@needs_ffmpeg
def test_malformed_idempotency_key_is_rejected_before_any_work(client, wav_bytes):
    h = register(client, "a@acme.com") | {"Idempotency-Key": "bad key!"}
    r = client.post("/api/jobs", headers=h, data={"recording_consent": "true"}, files={"video": ("m.wav", wav_bytes, "audio/wav")})
    assert r.status_code == 422 and jobs_dir_entries(client) == []


@needs_ffmpeg
def test_idempotency_keys_do_not_collide_between_users(client, wav_bytes):
    key = {"Idempotency-Key": "shared-key-0000-1111"}
    a, b = register(client, "a@a.com", "Alpha") | key, register(client, "b@b.com", "Bravo") | key
    ja = client.post("/api/jobs", headers=a, data={"recording_consent": "true"}, files={"video": ("m.wav", wav_bytes, "audio/wav")})
    jb = client.post("/api/jobs", headers=b, data={"recording_consent": "true"}, files={"video": ("m.wav", wav_bytes, "audio/wav")})
    assert ja.status_code == jb.status_code == 202 and ja.json()["job_id"] != jb.json()["job_id"]


@needs_ffmpeg
def test_broker_failure_after_commit_keeps_the_job_and_the_sweeper_sends_it(tmp_path, monkeypatch, wav_bytes):
    from datetime import timedelta

    from app.services.recovery import recover_jobs
    from tests.orm_helpers import FailingDispatcher, RecordingDispatcher

    with make_client(tmp_path, monkeypatch) as c:
        h = register(c, "a@acme.com")
        c.app_state.dispatcher = FailingDispatcher()
        r = upload(c, h, wav_bytes)
        assert r.status_code == 202                                                    # accepted: the job is durable
        jid = r.json()["job_id"]
        assert (c.app_state.storage.root / jid / "video.wav").exists()                 # files NOT deleted
        assert c.get(f"/api/jobs/{jid}", headers=h).json()["status"] == "queued"
        good = RecordingDispatcher()
        recover_jobs(c.app_state.session_factory, c.app_state.settings, good, c.app_state.storage,
                     c.app_state.publisher, now=datetime.now(UTC) + timedelta(minutes=5))
        assert good.ids == [jid]                                                       # the sweep re-sent it


def multipart_chunked(wav: bytes, boundary="xBOUNDARYx"):
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"recording_consent\"\r\n\r\ntrue\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"m.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode()
    return boundary, iter([head, wav, f"\r\n--{boundary}--\r\n".encode()])          # an iterator => chunked, NO Content-Length


@needs_ffmpeg
def test_upload_without_content_length_cannot_slip_under_the_quota(tmp_path, monkeypatch, wav_bytes):
    from app.db.models import Job

    with make_client(tmp_path, monkeypatch, max_request_mb=1, daily_upload_quota_mb=1) as c:
        h = register(c, "a@acme.com")
        me = c.get("/api/auth/me", headers=h).json()
        with c.app_state.session_factory() as s:       # the user already used 600 KB of today's 1 MB quota
            s.add(Job(id="a" * 32, tenant_id=me["tenant_id"], owner_id=me["id"], status="done", created_at=datetime.now(UTC),
                      upload_bytes=600 * 1024))
            s.commit()
        boundary, body = multipart_chunked(wav_bytes)
        r = c.post("/api/jobs", headers=h | {"Content-Type": f"multipart/form-data; boundary={boundary}"}, content=body)
        assert "content-length" not in r.request.headers
        assert r.status_code == 429 and r.json()["error"]["code"] == "quota_exceeded"   # worst case (1 MB) reserved: refused
        ok = upload(c, h, wav_bytes)                                                    # honest client: small declared size
        assert ok.status_code == 202, ok.text


def test_spoofed_forwarded_for_from_an_untrusted_peer_is_ignored(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch, peer="203.0.113.9") as c:                  # no TRUSTED_PROXIES configured
        h = register(c, "a@acme.com")
        c.post("/api/auth/login", json={"email": "a@acme.com", "password": PW}, headers={"X-Forwarded-For": "1.2.3.4"})
        ips = {a["ip"] for a in c.get("/api/admin/audit", headers=h).json() if a["action"] == "auth.login"}
        assert ips == {"203.0.113.9"}


def test_rate_limit_cannot_be_dodged_by_rotating_forwarded_for(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch, peer="203.0.113.9") as c:
        register(c, "a@acme.com")
        codes = [c.post("/api/auth/login", json={"email": f"nobody{i}@acme.com", "password": "nope-Nope-1"},
                        headers={"X-Forwarded-For": f"10.9.8.{i}"}).status_code for i in range(8)]
        assert 429 in codes                                                              # one real client, one bucket


def test_trusted_proxy_reports_the_real_client_and_attacker_prefix_is_ignored(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch, peer="172.30.0.2", trusted_proxies="172.30.0.2") as c:
        h = register(c, "a@acme.com")
        c.post("/api/auth/login", json={"email": "a@acme.com", "password": PW}, headers={"X-Forwarded-For": "198.51.100.7"})
        c.post("/api/auth/login", json={"email": "a@acme.com", "password": PW},
               headers={"X-Forwarded-For": "1.2.3.4, 198.51.100.8"})                      # client prepended a lie; proxy appended the truth
        ips = {a["ip"] for a in c.get("/api/admin/audit", headers=h).json() if a["action"] == "auth.login"}
        assert ips == {"198.51.100.7", "198.51.100.8"}


@needs_ffmpeg
def test_same_key_same_filename_same_size_but_different_recording_is_not_a_replay(client, wav_bytes, wav_bytes_other):
    """The fingerprint covers file CONTENT: a different recording must not be answered with the previous job."""
    assert len(wav_bytes) == len(wav_bytes_other) and wav_bytes != wav_bytes_other
    h = register(client, "a@acme.com") | {"Idempotency-Key": "content-bound-key-123"}
    send = lambda data: client.post("/api/jobs", headers=h, data={"recording_consent": "true", "title": "Weekly"},   # noqa: E731
                                    files={"video": ("meeting.wav", data, "audio/wav")})
    first = send(wav_bytes)
    assert first.status_code == 202
    other = send(wav_bytes_other)                                      # same key, same name, same size, different audio
    assert other.status_code == 422 and other.json()["error"]["code"] == "idempotency_key_reused"
    assert len(client.get("/api/jobs", headers=h).json()) == 1         # and nothing new was created
    assert client.app_state.dispatcher.ids == [first.json()["job_id"]]
    again = send(wav_bytes)                                            # the genuine retry (identical bytes) is still a replay
    assert again.status_code == 200 and again.json()["job_id"] == first.json()["job_id"]


@needs_ffmpeg
def test_replay_check_does_not_leave_files_or_jobs_behind(client, wav_bytes, wav_bytes_other):
    h = register(client, "a@acme.com") | {"Idempotency-Key": "content-bound-key-456"}
    post = lambda data: client.post("/api/jobs", headers=h, data={"recording_consent": "true"},                     # noqa: E731
                                    files={"video": ("m.wav", data, "audio/wav")})
    post(wav_bytes)
    before = {p.name for p in jobs_dir_entries(client)}
    post(wav_bytes)                                                    # replay
    post(wav_bytes_other)                                              # rejected
    assert {p.name for p in jobs_dir_entries(client)} == before        # no stray directories from either request
