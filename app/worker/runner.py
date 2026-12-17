"""
this is main orchestration module

it takes a job that has been queued and coordinates the entire processing pipeline

1. Claim the job so another worker cannot process it simultaneously
2. Extract audio from the uploaded meeting recording and voice samples
3. Detect who spoke and when ( diarization )
4. Convert speech into words (transcription)
5. Optionally match detected speakers with supplied names.
6. Build and save the transcript.
7. Generate meeting minutes using the LLM.
8. Check the minutes against the transcript.
9. Save the final result, or handle cancellation, errors and retries.
"""
from __future__ import annotations

"""Executes one job end to end.
Orchestration only: the logic lives in domain/, the I/O in infra/.
"""

"""
connection between Celery and our JobRunner

the previous JobRunner module handled the actual meeting-processing pipeline.
this module handles:
1. Registering Celery tasks
2. Calling JobRunner to process a job
3. Scheduling retries when the runner request them
4. Running periodic maintenance tasks
5. Initializing logging , monitoring and model loading when a worker starts
6. Publishing worker health information to Redis
7. Signaling a graceful shutdown
"""

"""
The key distinction:
Celery task: receives and executes a queued task
JobRunner: performs the actual MOM processing
LifeCycle hooks: prepare the worker when it starts and notify it when it shutss down

"""

import json
import logging
import os
import socket
import threading
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from cryptography.fernet import InvalidToken

from sqlalchemy import update

from app.core import metrics
from app.core.logging import job_id_var
from app.db.base import session_scope
from app.db.models import Job
from app.db.repositories import JobRepository
from app.domain import faithfulness
from app.domain.claim_judge import GuardedJudge
from app.domain.entities import JobStatus, Segment, SpeakerMatch, Stage, Turn, Word
from app.domain.errors import (
    JobCancelled, JobSuperseded, JobTimeout, MediaError, PermanentJobError, WorkerShuttingDown,
)
from app.domain.minutes import Minutes
from app.domain.overlap import overlap_regions
from app.domain.speakers import centroid, match_speakers, pick_embedding_windows
from app.domain.transcript import build_segments, render_lines
from app.infra import media
from app.infra.ml.registry import ModelRegistry
from app.services.audit import AuditService
from app.services.retention import expiry_for, purge_job
from app.worker.lifecycle import shutdown_event
from app.worker.minutes_writer import Hooks, MinutesWriter, WriterConfig
from app.worker.resources import Resources

log = logging.getLogger(__name__)

# A separate heartbeat thread refreshes the job's heartbeat every 20 seconds.
HEARTBEAT_EVERY = 20.0

# Avoid checking cancellation and writing heartbeat data too frequently.
TICK_EVERY = 1.5


@dataclass
class RunOutcome:
    # Describes what happened when the worker attempted to process a job.
    status: Literal["done", "error", "cancelled", "retry", "skipped"]

    # The delay before retrying, if the task runner uses this value.
    countdown: int = 0


@dataclass(frozen=True)
class JobSpec:
    # A snapshot of the job data needed by the processing pipeline.
    # frozen=True prevents reassignment of these dataclass attributes.
    id: str
    tenant_id: str
    owner_id: str
    consent_voice_samples: bool
    title: str
    date: str
    location: str
    num_speakers: int | None
    source_name: str
    samples: list[dict[str, str]]
    attempts: int
    max_attempts: int

    @classmethod
    def of(cls, j: Job) -> JobSpec:
        # Convert the database Job model into a smaller worker-facing object.
        # list(...) makes a copy of the samples list.
        return cls(
            j.id,
            j.tenant_id,
            j.owner_id,
            j.consent_voice_samples,
            j.title,
            j.meeting_date,
            j.location,
            j.num_speakers,
            j.source_name,
            list(j.samples or []),
            j.attempts,
            j.max_attempts,
        )


@dataclass(frozen=True)
class TranscriptCheckpoint:
    transcript: str
    lines: list[str]
    labels: list[str]
    speaker_map: dict[str, dict[str, Any]]


def _now() -> datetime:
    # Use timezone-aware UTC timestamps for database records.
    return datetime.now(UTC)


def _is_oom(e: BaseException) -> bool:
    # Heuristic detection of GPU / CUDA out-of-memory errors.
    return (
        type(e).__name__ in {"OutOfMemoryError", "CudaError"}
        or "CUDA out of memory" in str(e)
    )


class _Heartbeat(threading.Thread):
    """Refresh heartbeat_at while a long-running stage is executing.

    This helps the recovery sweeper distinguish a busy worker from a dead one.
    If the job is no longer owned by this worker, mark it as superseded.
    """

    def __init__(self, res: Resources, job_id: str, worker_id: str) -> None:
        # daemon=True means this thread will not keep the process alive at shutdown.
        super().__init__(daemon=True, name=f"heartbeat-{job_id[:8]}")

        self.res, self.job_id, self.worker_id = res, job_id, worker_id

        # stop_flag tells the thread to stop.
        # superseded tells the main processing thread it lost ownership.
        self.stop_flag = threading.Event()
        self.superseded = threading.Event()

    def run(self) -> None:
        # Wait for the interval, then refresh the heartbeat.
        while not self.stop_flag.wait(HEARTBEAT_EVERY):
            try:
                with session_scope(self.res.session_factory) as s:

                    # here we are checking if job belong to this worker
                    ok = s.execute(
                        update(Job)
                        .where(
                            Job.id == self.job_id,
                            Job.status == JobStatus.RUNNING.value,
                            # here by checking worker id
                            Job.worker_id == self.worker_id,
                        )
                        .values(heartbeat_at=_now())
                    ).rowcount  # Number of database rows updated.

                # If no row was updated, this worker no longer owns the job.
                if not ok:
                    # we are suspending the worker we can say
                    self.superseded.set()
                    return

            except Exception:
                # A temporary database failure should not immediately kill
                # the worker's main processing thread.
                log.warning("heartbeat write failed", exc_info=True)


class JobContext:
    """Helpers used by the pipeline to report progress and check stop conditions."""

    def __init__(
        self,
        res: Resources,
        spec: JobSpec,
        hb: _Heartbeat,
        deadline: float,
    ) -> None:
        self.res, self.spec, self.hb, self.deadline = res, spec, hb, deadline

        self._last_tick = 0.0

        # Store the last progress value and the monotonic time it was updated.
        self._last_progress = (0.0, 0.0)

    def tick(self, *, force: bool = False) -> None:
        # Stop if another worker has taken ownership of this job.

        # this one stoping the worker if it's doesn't have any job to do
        if self.hb.superseded.is_set():
            raise JobSuperseded()

        # Optionally requeue when the worker process is shutting down.
        if shutdown_event.is_set() and self.res.settings.requeue_on_shutdown:
            raise WorkerShuttingDown("worker is shutting down")

        now = time.monotonic()

        # Throttle database checks unless the caller explicitly forces a check.
        if not force and now - self._last_tick < TICK_EVERY:
            return

        self._last_tick = now

        # Check the processing deadline using a monotonic clock.
        if now > self.deadline:
            raise JobTimeout(
                f"Processing exceeded the "
                f"{self.res.settings.job_max_seconds // 60} minute limit"
            )

        # Check whether the user requested cancellation.
        with session_scope(self.res.session_factory) as s:
            repo = JobRepository(s)
            cancelled = repo.is_cancel_requested(self.spec.id)

            # Refresh the heartbeat from the main processing thread too.
            repo.update(self.spec.id, heartbeat_at=_now())

        if cancelled:
            raise JobCancelled()

    def stage(self, stage: Stage, progress: float, label: str) -> None:
        # Force a cancellation / timeout / ownership check at stage boundaries.
        self.tick(force=True)

        # Save the current processing stage and progress in the database.
        with session_scope(self.res.session_factory) as s:
            JobRepository(s).update(
                self.spec.id,
                stage=stage.value,
                stage_label=label,
                progress=progress,
            )

        self._last_progress = (progress, time.monotonic())

        # Publish an event so the API / SSE stream can notify the client.
        self.res.publisher.publish(
            self.spec.id,
            "stage",
            stage=stage.value,
            label=label,
            progress=round(progress, 3),
        )

    def progress(self, value: float, label: str, stage: Stage) -> None:
        # Check for cancellation and other stop conditions.
        self.tick()

        last_v, last_t = self._last_progress

        # Skip tiny progress changes if the last update was recent.
        # An update is allowed if progress rises by >= 1%, or 3 seconds pass.
        if value - last_v < 0.01 and time.monotonic() - last_t < 3.0:
            return

        self._last_progress = (value, time.monotonic())

        # Persist progress in the database.
        with session_scope(self.res.session_factory) as s:
            JobRepository(s).update(
                self.spec.id,
                progress=value,
                stage_label=label,
            )

        # Notify clients about the progress update.
        self.res.publisher.publish(
            self.spec.id,
            "progress",
            stage=stage.value,
            label=label,
            progress=round(value, 3),
        )


@contextmanager
def timed(stage: Stage) -> Iterator[None]:
    # Measure how long a processing stage takes.
    t0 = time.monotonic()

    try:
        yield
    finally:
        # The metric is recorded even if the stage raises an exception.
        metrics.STAGE_SECONDS.labels(stage.value).observe(
            time.monotonic() - t0
        )

# after changing the job from QUEUED we hit this one like after dispatches it to Celery
# from here rest of the works happens
# extract audio , runs diarization and transcription , generates meeting minutes and checks faithfulness
class JobRunner:
    def __init__(self, res: Resources, ml: ModelRegistry) -> None:
        self.res, self.ml = res, ml
        self.cfg = res.settings

        # Identify this worker process.
        # this uses our hostname and process ID
        # These IDS identify different worker processes
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}"

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def run(self, job_id: str) -> RunOutcome:
        # Attach the job ID to logging context.
        job_id_var.set(job_id)

        # Atomically claim the job so two workers do not process it together.
        # beneath that we are trying to claim the jobs
        with session_scope(self.res.session_factory) as s:
            repo = JobRepository(s)

            if not repo.claim(job_id, self.worker_id, _now()):
                log.info(
                    "job not claimable "
                    "(running elsewhere, finished or cancelled); skipping"
                )
                return RunOutcome("skipped")

            job = repo.get(job_id)
            assert job is not None

            # Keep a snapshot of the job information for the pipeline.
            spec = JobSpec.of(job)

        # Use monotonic time for duration and deadline calculations.
        started = time.monotonic()

        # Start the independent heartbeat thread.
        hb = _Heartbeat(self.res, job_id, self.worker_id)
        hb.start()

        ctx = JobContext(
            self.res,
            spec,
            hb,
            deadline=started + self.cfg.job_max_seconds,
        )

        log.info(
            "job started",
            extra={
                "attempt": spec.attempts,
                "max_attempts": spec.max_attempts,
            },
        )

        try:
            # Run the complete MOM processing pipeline.
            result = self._pipeline(spec, ctx)

            hb.stop_flag.set()

            # Save the final successful result.
            return self._finish_ok(
                spec,
                result,
                time.monotonic() - started,
            )

        except JobSuperseded:
            # Another worker now owns the job. Do not update its result.
            log.warning(
                "job was taken over by another worker; abandoning without changes"
            )
            return RunOutcome("skipped")

        except JobCancelled:
            # User requested cancellation.
            return self._finish_cancelled(spec)

        except WorkerShuttingDown:
            # Requeue without counting this as a failed attempt.
            return self._requeue(
                spec,
                "Worker restarted; resuming shortly",
                count_attempt=False,
            )

        except PermanentJobError as e:
            # This error is considered non-retryable.
            return self._finish_error(spec, str(e))

        except Exception as e:
            # Release cached GPU memory if the error looks like OOM.
            if _is_oom(e):
                self.ml.free_cuda_cache()

            log.exception("job failed unexpectedly")

            # Retry temporary failures if attempts remain.
            # PermissionError is excluded from this retry branch.
            if (
                spec.attempts < spec.max_attempts
                and not isinstance(e, PermissionError)
            ):
                return self._requeue(
                    spec,
                    "A temporary error occurred; retrying",
                    count_attempt=True,
                )

            # Attempts exhausted or non-retryable error.
            return self._finish_error(
                spec,
                "Processing failed unexpectedly. Please try again or contact support.",
            )

        finally:
            # Always ask the heartbeat thread to stop.
            hb.stop_flag.set()

            # Clear the job ID from the logging context.
            job_id_var.set(None)

    # ------------------------------------------------------------------
    # The pipeline
    # ------------------------------------------------------------------
    def _pipeline(
        self,
        spec: JobSpec,
        ctx: JobContext,
    ) -> dict[str, Any]:
        checkpoint = self._load_transcript_checkpoint(spec)
        if checkpoint is not None:
            log.info("resuming from transcript checkpoint", extra={"job_id": spec.id})
            return self._pipeline_from_checkpoint(spec, ctx, checkpoint)
        return self._pipeline_from_audio(spec, ctx)

    def _load_transcript_checkpoint(
        self,
        spec: JobSpec,
    ) -> TranscriptCheckpoint | None:
        """Load a validated checkpoint from this exact job row, if available."""
        with session_scope(self.res.session_factory) as s:
            job = JobRepository(s).get(spec.id)
            if (
                job is None
                or job.id != spec.id
                or job.purged_at is not None
                or not job.transcript_enc
                or not job.speaker_map_enc
            ):
                return None

            try:
                transcript = self.res.cipher.decrypt(job.transcript_enc)
                raw_speakers = self.res.cipher.decrypt(job.speaker_map_enc)
                speaker_map = json.loads(raw_speakers)
            except (InvalidToken, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                log.warning(
                    "transcript checkpoint is invalid; restarting full pipeline",
                    extra={"job_id": spec.id},
                )
                return None

        if (
            not isinstance(transcript, str)
            or not transcript.strip()
            or len(transcript) > 5_000_000
            or "\x00" in transcript
            or not isinstance(speaker_map, dict)
            or not speaker_map
        ):
            return None

        # Validate the stored speaker mapping before using it to form prompts.
        speaker_labels: dict[str, str] = {}
        for speaker_id, details in speaker_map.items():
            if (
                not isinstance(speaker_id, str)
                or not speaker_id.strip()
                or not isinstance(details, dict)
            ):
                return None
            name = details.get("name")
            if name is not None and not isinstance(name, str):
                return None
            label = (name or speaker_id).strip()
            if label:
                speaker_labels[speaker_id] = label

        lines = transcript.splitlines()
        if not lines or not speaker_labels:
            return None

        labels = {
            label
            for label in speaker_labels.values()
            if any(f"] {label}: " in line for line in lines)
        }
        if not labels:
            return None

        # Each rendered transcript line must carry a speaker label represented
        # by this job's authenticated, encrypted speaker map.
        if any(
            not line.strip()
            or not any(f"] {label}: " in line for label in labels)
            for line in lines
        ):
            return None

        return TranscriptCheckpoint(
            transcript=transcript,
            lines=lines,
            labels=sorted(labels),
            speaker_map=speaker_map,
        )

    def _pipeline_from_checkpoint(
        self,
        spec: JobSpec,
        ctx: JobContext,
        checkpoint: TranscriptCheckpoint,
    ) -> dict[str, Any]:
        # Check cancellation and ownership before transitioning directly to LLM.
        ctx.tick(force=True)
        ctx.stage(Stage.MINUTES, 0.70, "Writing the minutes")
        minutes = self._write_minutes(
            spec,
            [],
            checkpoint.labels,
            checkpoint.lines,
            ctx,
        )
        minutes, report = self._check_faithfulness(minutes, checkpoint.transcript, checkpoint.labels)
        metrics.FAITHFULNESS.observe(report.score)

        matched = sum(
            1 for details in checkpoint.speaker_map.values()
            if details.get("name") in checkpoint.labels
        )
        quality = {
            "speakers_detected": len(checkpoint.labels),
            "speakers_matched": matched,
            "faithfulness_score": report.score,
            "faithfulness_flags": report.flagged,
        }
        return {
            "minutes": minutes,
            "attendees": checkpoint.labels,
            "matches": checkpoint.speaker_map,
            "quality": quality,
        }

    def _pipeline_from_audio(
        self,
        spec: JobSpec,
        ctx: JobContext,
    ) -> dict[str, Any]:
        cfg = self.cfg
        d = self.res.storage.path(spec.id)

        # Build media limits from application settings.
        limits = media.MediaLimits.from_settings(cfg)

        # Normalized audio file created from the uploaded recording.
        wav = d / "meeting.wav"

        # 1. Prepare audio. Prefer normalized WAV files, but retain the original
        # source as a fallback for interrupted or partially completed attempts.
        ctx.stage(Stage.EXTRACT, 0.02, "Preparing audio")

        sample_wavs: dict[str, Path] = {}
        with timed(Stage.EXTRACT):
            source = d / spec.source_name
            if wav.is_file():
                try:
                    duration = media.wav_duration(wav)
                except (OSError, ValueError, wave.Error, MediaError):
                    # A previous interrupted attempt may have left an unusable
                    # normalized file. Rebuild it from the retained original.
                    if not source.is_file():
                        raise PermanentJobError(
                            "The normalized audio is damaged and the original recording is unavailable; upload it again"
                        )
                    wav.unlink(missing_ok=True)
                    duration = media.extract_audio(
                        source, wav, limits, max_seconds=cfg.max_media_seconds
                    )
            else:
                if not source.is_file():
                    raise PermanentJobError(
                        "The original recording is missing and no normalized audio is available; upload it again"
                    )
                duration = media.extract_audio(
                    source,
                    wav,
                    limits,
                    max_seconds=cfg.max_media_seconds,
                )

            # Build/rebuild every supplied speaker sample independently. This
            # also handles a retry after only some sample conversions finished.
            for i, smp in enumerate(spec.samples):
                sample_wav = d / f"sample_{i}.wav"
                sample_source = d / smp["file"]
                if not sample_wav.is_file():
                    if not sample_source.is_file():
                        raise PermanentJobError(
                            f"Voice sample '{smp['name']}' is missing; upload it again"
                        )
                    media.extract_audio(
                        sample_source,
                        sample_wav,
                        limits,
                        max_seconds=cfg.max_sample_seconds,
                    )
                sample_wavs[smp["name"]] = sample_wav

            # Keep the original recording and speaker samples until the
            # entire pipeline succeeds. _finish_ok removes the job directory;
            # failures retain inputs for a safe retry until retention expiry.

        # 2. Diarization: detect who spoke and when.
        ctx.stage(Stage.DIARIZE, 0.08, "Detecting speakers")

        with timed(Stage.DIARIZE):
            turns: list[Turn] = self.ml.diarizer().diarize(
                wav,
                spec.num_speakers,
            )

        # Check for cancellation / timeout after this long-running operation.
        ctx.tick(force=True)

        # 3. ASR: convert speech into timestamped words.
        ctx.stage(Stage.TRANSCRIBE, 0.30, "Transcribing")

        words: list[Word] = []
        t0 = time.monotonic()

        with timed(Stage.TRANSCRIBE):
            for w in self.ml.asr().transcribe(
                wav,
                language=cfg.whisper_language or None,
            ):
                words.append(w)

                # Estimate progress based on the timestamp of the current word.
                ctx.progress(
                    0.30 + 0.30 * min(
                        w.end / max(duration, 1.0),
                        1.0,
                    ),
                    "Transcribing",
                    Stage.TRANSCRIBE,
                )

        asr_s = time.monotonic() - t0

        # Record ASR duration and real-time factor.
        metrics.TRANSCRIPTION_SECONDS.observe(asr_s)
        metrics.TRANSCRIPTION_RTF.observe(asr_s / max(duration, 1.0))

        if not words:
            raise PermanentJobError("No speech was detected in the recording")

        # 4. Match detected speakers with optional supplied voice samples.
        speaker_ids = sorted({t.speaker for t in turns})

        # Default every speaker to unmatched because samples may not exist.
        matches: dict[str, SpeakerMatch] = {
            s: SpeakerMatch(s, None, None, reason="no_samples")
            for s in speaker_ids
        }

        profile_embeddings: dict[str, Any] = {}
        if spec.consent_voice_samples:
            from app.services.speakers import load_profile_embeddings, model_fingerprint
            with session_scope(self.res.session_factory) as s:
                profile_embeddings = load_profile_embeddings(
                    s,
                    tenant_id=spec.tenant_id,
                    owner_id=spec.owner_id,
                    cipher=self.res.cipher,
                    fingerprint=model_fingerprint(cfg),
                )

        if (sample_wavs or profile_embeddings) and turns:
            ctx.stage(
                Stage.IDENTIFY,
                0.62,
                "Matching voices to names",
            )

            with timed(Stage.IDENTIFY):
                matches = self._identify(
                    wav,
                    sample_wavs,
                    turns,
                    ctx,
                    profile_embeddings=profile_embeddings,
                )

            self.res.publisher.publish(
                spec.id,
                "speakers",
                speakers=self._speaker_payload(matches),
            )

        # Map speaker IDs to their matched names, where available.
        names = {s: m.name for s, m in matches.items()}

        # Assign speakers to words and group words into readable segments.
        segments, tq = build_segments(words, turns, names)

        # Render segments into transcript lines.
        lines = render_lines(segments)
        transcript = "\n".join(lines)

        # Persist transcript early: if minutes generation later fails,
        # the transcript can still be available.
        with session_scope(self.res.session_factory) as s:
            JobRepository(s).update(
                spec.id,
                transcript_enc=self.res.cipher.encrypt(transcript),
                speaker_map_enc=self.res.cipher.encrypt(
                    json.dumps(self._speaker_payload(matches))
                ),
            )

        self.res.publisher.publish(spec.id, "transcript_ready")

        # 5. Generate meeting minutes from the transcript.
        ctx.stage(Stage.MINUTES, 0.70, "Writing the minutes")

        labels = sorted({s.speaker for s in segments})

        minutes = self._write_minutes(
            spec,
            segments,
            labels,
            lines,
            ctx,
        )

        # Check that generated minutes are supported by the transcript.
        minutes, report = self._check_faithfulness(minutes, transcript, labels)

        metrics.FAITHFULNESS.observe(report.score)

        matched = sum(1 for m in matches.values() if m.name)

        # Quality metadata stored with the final job result.
        quality = {
            "audio_seconds": round(duration, 1),
            "words": tq.words,
            "asr_mean_word_prob": tq.mean_word_prob,
            "asr_low_conf_ratio": tq.low_conf_ratio,
            "overlap_ratio": tq.overlap_ratio,
            "speakers_detected": len(speaker_ids),
            "speakers_matched": matched,
            "faithfulness_score": report.score,
            "faithfulness_flags": report.flagged,
        }

        # Attendees are speaker labels: matched names or raw speaker IDs.
        return {
            "minutes": minutes,
            "attendees": labels,
            "matches": matches,
            "quality": quality,
        }

    def _identify(
        self,
        wav: Path,
        sample_wavs: dict[str, Path],
        turns: list[Turn],
        ctx: JobContext,
        *,
        profile_embeddings: dict[str, Any] | None = None,
    ) -> dict[str, SpeakerMatch]:
        # Imported only when speaker identification is needed.
        import numpy as np

        emb = self.ml.embedder()

        # Select clean speech windows, excluding overlapping speech.
        windows = pick_embedding_windows(
            turns,
            overlap_regions(turns),
        )

        centroids: dict[str, np.ndarray] = {}
        result: dict[str, SpeakerMatch] = {}

        for spk, wins in windows.items():
            ctx.tick()

            if not wins:
                result[spk] = SpeakerMatch(
                    spk,
                    None,
                    None,
                    reason="no_audio",
                )
                continue

            # Create an embedding for each clean window, then combine them
            # into a weighted speaker centroid.
            centroids[spk] = centroid(
                [emb.embed_crop(wav, s, e) for s, e in wins],
                [e - s for s, e in wins],
            )

        samples = {}

        for name, path in sample_wavs.items():
            ctx.tick()

            # Embed up to the first 45 seconds of each supplied voice sample.
            samples[name] = emb.embed_crop(
                path,
                0.0,
                min(media.wav_duration(path), 45.0),
            )

        # Persistent profiles are already embeddings generated by the same
        # configured model. Uploaded per-meeting samples take precedence.
        samples = {**(profile_embeddings or {}), **samples}

        # Compare speaker centroids with sample embeddings.
        result.update(
            match_speakers(
                centroids,
                samples,
                threshold=self.cfg.match_threshold,
                margin=self.cfg.match_margin,
            )
        )

        # Track why each speaker was or was not matched.
        for m in result.values():
            metrics.SPEAKER_MATCHES.labels(m.reason).inc()

        return result

    @staticmethod
    def _speaker_payload(
        matches: dict[str, SpeakerMatch],
    ) -> dict[str, Any]:
        # Convert SpeakerMatch objects into JSON-serializable dictionaries.
        return {
            k: {
                "name": m.name,
                "score": m.score,
                "margin": m.margin,
                "reason": m.reason,
            }
            for k, m in matches.items()
        }

    def _claim_judge(self) -> GuardedJudge | None:
        """The optional independent claim judge for this job, or None (off, unavailable, or failed to load)."""
        cfg = self.cfg
        if getattr(cfg, "faithfulness_judge", "off") != "nli":
            return None
        try:
            inner = self.ml.judge()
        except Exception:
            log.warning("claim judge unavailable; using rule-based validation only", exc_info=True)
            return None
        if inner is None:
            return None
        return GuardedJudge(
            inner,
            timeout_seconds=cfg.faithfulness_judge_timeout_seconds,
            budget_seconds=cfg.faithfulness_judge_budget_seconds,
        )

    def _check_faithfulness(
        self,
        minutes: Minutes,
        transcript: str,
        labels: list[str],
    ) -> tuple[Minutes, faithfulness.FaithfulnessReport]:
        # Single place both pipeline paths (fresh run and transcript checkpoint) validate minutes.
        judge = self._claim_judge()
        try:
            return faithfulness.check(minutes, transcript, labels, judge=judge)
        finally:
            if judge is not None:
                log.info(
                    "claim judge used",
                    extra={
                        "calls": judge.stats.calls,
                        "timeouts": judge.stats.timeouts,
                        "errors": judge.stats.errors,
                        "skipped": judge.stats.skipped,
                    },
                )
                judge.close()

    def _write_minutes(
        self,
        spec: JobSpec,
        segments: list[Segment],
        labels: list[str],
        lines: list[str],
        ctx: JobContext,
    ) -> Minutes:
        cfg = self.cfg

        # Get the LLM lazily from the model registry.
        llm = self.ml.llm()

        def on_token(token_count: int) -> None:
            # Called during generation. tick() can raise to abort generation.
            ctx.tick()
            if token_count > 0:
                metrics.LLM_TOKENS.inc(token_count)

        # Connect MinutesWriter callbacks to job progress and metrics.
        hooks = Hooks(
            progress=lambda f, label: ctx.progress(
                0.70 + 0.28 * f,
                label,
                Stage.MINUTES,
            ),
            on_token=on_token,
            on_invalid=lambda outcome: metrics.LLM_INVALID_OUTPUT.labels(
                outcome
            ).inc(),
            on_generate=lambda kind, secs: metrics.LLM_SECONDS.labels(
                kind
            ).observe(secs),
        )

        # Translate application settings into the MinutesWriter configuration.
        writer = MinutesWriter(
            llm,
            WriterConfig(
                long_tokens=cfg.long_transcript_tokens,
                chunk_tokens=cfg.chunk_tokens,
                overlap_tokens=cfg.chunk_overlap_tokens,
                context_chars=cfg.context_notes_chars,
                max_new=cfg.llm_max_new_tokens,
                chunk_max_new=cfg.llm_chunk_max_new_tokens,
            ),
            hooks,
        )

        with timed(Stage.MINUTES):
            return writer.write(
                meta={
                    "title": spec.title,
                    "date": spec.date,
                    "location": spec.location,
                },
                speakers=labels,
                lines=lines,
            )

    # ------------------------------------------------------------------
    # Outcomes: success, error, cancellation, retry
    # ------------------------------------------------------------------
    def _finish_ok(
        self,
        spec: JobSpec,
        r: dict[str, Any],
        seconds: float,
    ) -> RunOutcome:
        now = _now()

        # Store minutes and attendees as JSON before encrypting them.
        stored = json.dumps({
            "minutes": r["minutes"].to_dict(),
            "attendees": r["attendees"],
        })

        # Only transition a job that is still RUNNING to DONE.
        with session_scope(self.res.session_factory) as s:
            ok = JobRepository(s).transition(
                spec.id,
                JobStatus.DONE,
                from_=[JobStatus.RUNNING],
                progress=1.0,
                stage=None,
                stage_label="Done",
                finished_at=now,
                error_message=None,
                expires_at=expiry_for(
                    s,
                    spec.tenant_id,
                    now,
                    self.cfg,
                ),
                minutes_enc=self.res.cipher.encrypt(stored),
                quality=r["quality"],
                model_versions=self.ml.versions(),
                samples=[],
            )

        if not ok:
            log.warning(
                "could not mark job done (state changed underneath us)"
            )
            return RunOutcome("skipped")

        # Remove temporary audio and working files after successful persistence.
        self.res.storage.remove(spec.id)

        self.res.publisher.publish(spec.id, "done")
        metrics.JOBS_FINISHED.labels("done").inc()
        metrics.JOB_SECONDS.observe(seconds)

        log.info(
            "job finished",
            extra={"seconds": round(seconds, 1)},
        )

        return RunOutcome("done")

    def _finish_error(
        self,
        spec: JobSpec,
        message: str,
    ) -> RunOutcome:
        now = _now()

        # Mark the job as ERROR only if it is still RUNNING.
        with session_scope(self.res.session_factory) as s:
            ok = JobRepository(s).transition(
                spec.id,
                JobStatus.ERROR,
                from_=[JobStatus.RUNNING],
                error_message=message[:500],
                finished_at=now,
                stage=None,
                expires_at=expiry_for(
                    s,
                    spec.tenant_id,
                    now,
                    self.cfg,
                ),
            )

        # Keep normalized audio and sample WAVs until retention expiry so an
        # authorized manual retry can resume without the original uploads.
        if ok:
            self.res.publisher.publish(
                spec.id,
                "error",
                message=message[:500],
            )
            metrics.JOBS_FINISHED.labels("error").inc()
            log.error(
                "job failed permanently",
                extra={"reason": message[:200]},
            )

        return RunOutcome("error")

    def _finish_cancelled(self, spec: JobSpec) -> RunOutcome:
        now = _now()

        with session_scope(self.res.session_factory) as s:
            repo = JobRepository(s)

            # Only cancel if the job is still RUNNING.
            if repo.transition(
                spec.id,
                JobStatus.CANCELLED,
                from_=[JobStatus.RUNNING],
                finished_at=now,
                stage=None,
            ):
                job = repo.get(spec.id)
                assert job is not None

                # Purge sensitive job data and write an audit entry.
                purge_job(
                    s,
                    self.res.storage,
                    job,
                    now=now,
                    audit=AuditService(s),
                    reason="cancelled_while_running",
                )

        self.res.publisher.publish(spec.id, "cancelled")
        metrics.JOBS_FINISHED.labels("cancelled").inc()

        return RunOutcome("cancelled")

    def _requeue(
        self,
        spec: JobSpec,
        message: str,
        *,
        count_attempt: bool,
    ) -> RunOutcome:
        # Reset stage information and record when the job was dispatched.
        values: dict[str, Any] = {
            "stage": None,
            "error_message": message,
            "dispatched_at": _now(),
        }

        # A shutdown requeue should not consume an attempt.
        # claim() presumably incremented attempts, so decrement it here.
        if not count_attempt:
            values["attempts"] = Job.attempts - 1

        # Only requeue if the job is still RUNNING.
        with session_scope(self.res.session_factory) as s:
            ok = JobRepository(s).transition(
                spec.id,
                JobStatus.QUEUED,
                from_=[JobStatus.RUNNING],
                **values,
            )

        if not ok:
            return RunOutcome("skipped")

        # Tell clients the job is queued again.
        self.res.publisher.publish(
            spec.id,
            "stage",
            stage="queued",
            label="Retrying…",
            progress=0.0,
        )

        metrics.JOB_RETRIES.inc()

        # Exponential backoff for counted failures.
        countdown = (
            0
            if not count_attempt
            else self.cfg.retry_backoff_seconds
            * (2 ** max(spec.attempts - 1, 0))
        )

        log.warning(
            "job requeued",
            extra={
                "countdown": countdown,
                "counted": count_attempt,
            },
        )

        return RunOutcome("retry", countdown=countdown)

"""
production:

1. Potential model loading before process fork
2. Health thread is never explicitly stopped
"""
