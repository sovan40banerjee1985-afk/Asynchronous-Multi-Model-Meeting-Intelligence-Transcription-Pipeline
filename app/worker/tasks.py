"""Celery tasks and worker lifecycle hooks."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path

from app.core.crypto import secure_delete
from app.db.models import User
from app.infra import media
from app.services.audit import AuditService
from app.services.speakers import save_profile, model_fingerprint
from celery.signals import worker_ready, worker_shutting_down

from app.core import metrics
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.telemetry import init_otel, init_sentry
from app.services.recovery import recover_jobs
from app.services.retention import cleanup_orphans, purge_expired
from app.worker.celery_app import celery_app
from app.worker.lifecycle import shutdown_event
from app.worker.resources import get_resources

log = logging.getLogger(__name__)
ROLE = os.environ.get("WORKER_ROLE", "gpu")  # "gpu" (queue mom) or "maintenance"
WORKER_ID = f"{socket.gethostname()}:{os.getpid()}"
_runner = None
_ml = None


def _get_runner():  # type: ignore[no-untyped-def]
    global _runner, _ml
    if _runner is None:
        from app.infra.ml.registry import ModelRegistry
        from app.worker.runner import JobRunner

        res = get_resources()
        _ml = ModelRegistry(res.settings)
        _runner = JobRunner(res, _ml)
    return _runner


@celery_app.task(name="mom.process_job", bind=True, acks_late=True, ignore_result=True)
def process_job(self, job_id: str) -> None:  # type: ignore[no-untyped-def]
    outcome = _get_runner().run(job_id)
    if outcome.status == "retry":
        raise self.retry(countdown=outcome.countdown, max_retries=None)


@celery_app.task(name="mom.register_speaker_profile", acks_late=True, ignore_result=True)
def register_speaker_profile(
    *,
    sample_path: str,
    user_id: str,
    tenant_id: str,
    name: str,
) -> None:
    r = get_resources()

    workdir = (r.settings.data_dir / "speaker-profile-tmp").resolve()
    raw = Path(sample_path).resolve()
    wav = workdir / f"{raw.stem}-processed.wav"

    # Only accept files inside the dedicated temporary directory.
    if raw.parent != workdir or not raw.is_file():
        raise ValueError("Invalid speaker sample path")

    try:
        limits = media.MediaLimits.from_settings(r.settings)

        info = media.probe(
            raw,
            limits,
            max_seconds=r.settings.max_sample_seconds,
            min_seconds=r.settings.min_sample_seconds,
        )

        if not info.audio_streams or not info.duration:
            raise ValueError("Voice sample must contain audio")

        seconds = media.extract_audio(
            raw,
            wav,
            limits,
            max_seconds=r.settings.max_sample_seconds,
        )

        # Reuse the worker's existing model registry.
        vector = _get_runner().ml.embedder().embed_crop(
            wav,
            0.0,
            min(seconds, 45.0),
        )

        with r.session_factory() as db:
            user = db.get(User, user_id)

            if user is None or user.tenant_id != tenant_id:
                raise ValueError("Speaker profile owner not found")

            result = save_profile(
                db,
                user,
                r.cipher,
                name=name,
                embedding=vector,
                sample_seconds=seconds,
                fingerprint=model_fingerprint(r.settings),
            )

            AuditService(db).log(
                "speaker_profile.create",
                user=user,
                resource=("speaker_profile", result["id"]),
                detail={"sample_seconds": round(seconds, 2)},
            )

            db.commit()

    finally:
        secure_delete(raw, r.settings.secure_delete_passes)
        secure_delete(wav, r.settings.secure_delete_passes)

@celery_app.task(name="mom.recover_jobs", ignore_result=True)
def recover_jobs_task() -> dict[str, int]:
    r = get_resources()
    return recover_jobs(r.session_factory, r.settings, r.dispatcher, r.storage, r.publisher)


@celery_app.task(name="mom.purge_expired", ignore_result=True)
def purge_expired_task() -> int:
    r = get_resources()
    n = purge_expired(r.session_factory, r.storage)
    if n:
        log.info("retention purge", extra={"purged": n})
    return n


@celery_app.task(name="mom.cleanup_orphans", ignore_result=True)
def cleanup_orphans_task() -> int:
    r = get_resources()
    return cleanup_orphans(r.session_factory, r.storage)


# ---------------------------------------------------------------------- lifecycle
def _health_loop(stop: threading.Event) -> None:
    res = get_resources()
    key = f"mom:worker:{WORKER_ID}"
    while not stop.is_set():
        try:
            doc: dict[str, object] = {"role": ROLE, "ts": int(time.time()), "pid": os.getpid()}
            if _ml is not None:
                doc |= {"health": _ml.health(), "versions": _ml.versions()}
            res.redis.set(key, json.dumps(doc), ex=res.settings.worker_health_ttl_seconds)
            metrics.WORKER_HEARTBEAT.set(time.time())
        except Exception:
            log.warning("worker health publish failed", exc_info=True)
        stop.wait(30)
    with contextlib.suppress(Exception):  # shutting down: the key expires on its own anyway
        res.redis.delete(key)


@worker_ready.connect
def _on_ready(**_: object) -> None:
    def checkpoint(step: str) -> None:
        print(
            f"[WORKER-LIFECYCLE] {step}",
            flush=True,
        )

    checkpoint("S0: worker_ready signal entered")

    try:
        checkpoint("S1: get_settings starting")
        cfg = get_settings()
        checkpoint("S2: get_settings completed")

        print("[WORKER-LIFECYCLE] S3: setup_logging starting", flush=True)

        try:
            setup_logging(cfg.log_level, cfg.log_json, f"mom-worker-{ROLE}")
            print("[WORKER-LIFECYCLE] S4: setup_logging completed", flush=True)
            checkpoint("S4: setup_logging completed")
        except BaseException:

            print("[WORKER-LIFECYCLE] ERROR inside setup_logging", flush=True)
            import traceback
            traceback.print_exc()
            raise

        print("[WORKER-LIFECYCLE] S5: init_sentry starting", flush=True)
        checkpoint("S5: init_sentry starting")
        init_sentry(cfg, worker=True)
        checkpoint("S6: init_sentry completed")

        checkpoint("S7: init_otel starting")
        init_otel(cfg, service_name=f"mom-worker-{ROLE}")
        checkpoint("S8: init_otel completed")
        if ROLE == "gpu":
            checkpoint("S9: metrics server starting")
            from prometheus_client import start_http_server
            start_http_server(cfg.worker_metrics_port)
            checkpoint("S10: metrics server started")

            if cfg.preload_models:

                checkpoint("S11: model runner initialization starting")
                runner = _get_runner()
                checkpoint("S12: model runner initialized")

                checkpoint("S13: model preload starting")
                runner.ml.preload()  # fail fast on bad model config; the self-test runs inside
                checkpoint("S14: model preload completed")
            else:
                checkpoint(f"S9: GPU initialization skipped; ROLE={ROLE}")

        checkpoint("S15: health thread starting")
        stop = threading.Event()
        threading.Thread(target=_health_loop, args=(stop,), daemon=True, name="worker-health").start()
        checkpoint("S16: health thread started")

        log.info("worker ready", extra={"role": ROLE})
        checkpoint("S17: worker_ready handler completed")

    except Exception:
        checkpoint("ERROR: worker_ready initialization failed")
        import traceback
        traceback.print_exc()
        raise

@worker_shutting_down.connect
def _on_shutdown(**_: object) -> None:
    """Warm shutdown: stop the running job at its next checkpoint and put it back on the queue (without
    consuming a retry attempt), instead of making the orchestrator wait for or kill a long job."""
    shutdown_event.set()
    log.warning("worker shutting down")
