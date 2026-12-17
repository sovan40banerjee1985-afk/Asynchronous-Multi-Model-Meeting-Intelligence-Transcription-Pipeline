"""Shared helpers for tests that need SQLAlchemy + Alembic (imported lazily; those tests skip when absent)."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any


class RecordingDispatcher:
    def __init__(self) -> None:
        self.ids: list[str] = []

    def dispatch(self, job_id: str) -> None:
        self.ids.append(job_id)


class FailingDispatcher:
    """Models an ambiguous broker failure: the message may or may not have been accepted."""

    def __init__(self) -> None:
        self.attempts = 0

    def dispatch(self, job_id: str) -> None:
        self.attempts += 1
        raise ConnectionError("redis timed out waiting for the publish confirmation")


class NullPublisher:
    def publish(self, *a: Any, **k: Any) -> None:
        return None


def migrate(tmp_path: Any, monkeypatch: Any) -> str:
    from alembic import command
    from alembic.config import Config

    from app.core.config import get_settings

    url = f"sqlite:///{tmp_path / 'orm.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("FORCE_HTTPS", "false")
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")
    return url


def make_settings(tmp_path: Any, url: str, **overrides: Any) -> Any:
    from app.core.config import Settings

    base: dict[str, Any] = dict(database_url=url, data_dir=tmp_path / "data", env="dev", bcrypt_rounds=4, log_json=False,
                                max_queue_depth=100, max_active_jobs_per_user=100, daily_upload_quota_mb=100_000,
                                job_max_attempts=3)
    base.update(overrides)
    return Settings(**base)


def session_factory(url: str) -> Any:
    from app.db.base import make_engine, make_session_factory

    return make_session_factory(make_engine(url))


def add_user(sf: Any, name: str, tenant: str | None = None) -> SimpleNamespace:
    from app.db.models import Tenant, User

    now = datetime.now(UTC)
    with sf() as s:
        t = Tenant(name=tenant or f"T-{name}", retention_hours=24, created_at=now)
        s.add(t)
        s.flush()
        u = User(tenant_id=t.id, email=f"{name}@example.com", password_hash="x", role="member", created_at=now)
        s.add(u)
        s.commit()
        return SimpleNamespace(id=u.id, tenant_id=t.id, role="member", email=u.email)


def add_job(sf: Any, user: Any, status: str, **fields: Any) -> str:
    from app.db.models import Job

    with sf() as s:
        job = Job(id=uuid.uuid4().hex, tenant_id=user.tenant_id, owner_id=user.id, status=status,
                  created_at=fields.pop("created_at", datetime.now(UTC)), max_attempts=fields.pop("max_attempts", 3), **fields)
        s.add(job)
        s.commit()
        return job.id


def get_job(sf: Any, job_id: str) -> Any:
    from app.db.models import Job

    with sf() as s:
        job = s.get(Job, job_id)
        if job is not None:
            s.expunge(job)
        return job


def build_service(sf: Any, cfg: Any, root: Any, dispatcher: Any = None) -> tuple[Any, Any]:
    """A JobService with its OWN session (one per thread), as the API builds one per request."""
    from cryptography.fernet import Fernet

    from app.core.crypto import FieldCipher
    from app.services.audit import AuditService
    from app.services.jobs import JobService
    from app.services.storage import JobStorage

    s = sf()
    svc = JobService(session=s, settings=cfg, storage=JobStorage(root / "jobs"),
                     cipher=FieldCipher([Fernet.generate_key().decode()]), dispatcher=dispatcher or RecordingDispatcher(),
                     publisher=NullPublisher(), audit=AuditService(s))
    return svc, s


def run_threads(n: int, fn: Any) -> list[Any]:
    """Start `n` threads together; return each result, or the exception it raised."""
    import threading

    barrier, out = threading.Barrier(n), [None] * n

    def go(i: int) -> None:
        barrier.wait()
        try:
            out[i] = fn(i)
        except BaseException as e:  # noqa: BLE001 - we want to inspect every failure
            out[i] = e

    ts = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    return out
