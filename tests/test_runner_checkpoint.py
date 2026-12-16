from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet

from app.core.crypto import FieldCipher
from app.domain.errors import JobCancelled
from app.domain.minutes import Minutes
from app.worker import runner as runner_module
from app.worker.runner import JobRunner, JobSpec, TranscriptCheckpoint


def make_spec(job_id="a" * 32):
    return JobSpec(
        id=job_id,
        tenant_id="tenant",
        owner_id="owner",
        consent_voice_samples=False,
        title="Planning meeting",
        date="2026-12-15",
        location="",
        num_speakers=None,
        source_name="meeting.mp4",
        samples=[],
        attempts=2,
        max_attempts=3,
    )


def install_checkpoint_row(monkeypatch, cipher, job_id, transcript, speaker_map):
    row = SimpleNamespace(
        id=job_id,
        purged_at=None,
        transcript_enc=cipher.encrypt(transcript),
        speaker_map_enc=cipher.encrypt(json.dumps(speaker_map)),
    )

    @contextmanager
    def session_scope(_factory):
        yield object()

    class Repository:
        def __init__(self, _session):
            pass

        def get(self, requested_id):
            return row if requested_id == job_id else None

    monkeypatch.setattr(runner_module, "session_scope", session_scope)
    monkeypatch.setattr(runner_module, "JobRepository", Repository)
    runner = JobRunner.__new__(JobRunner)
    runner.res = SimpleNamespace(session_factory=object(), cipher=cipher)
    return runner, row


def test_valid_checkpoint_is_authenticated_and_skips_audio_pipeline(monkeypatch):
    cipher = FieldCipher([Fernet.generate_key().decode()])
    spec = make_spec()
    transcript = "[00:00-00:04] Speaker 1: hello there"
    speaker_map = {"Speaker 1": {"name": None, "score": None, "margin": None, "reason": "no_samples"}}
    runner, _ = install_checkpoint_row(monkeypatch, cipher, spec.id, transcript, speaker_map)

    checkpoint = runner._load_transcript_checkpoint(spec)
    assert checkpoint == TranscriptCheckpoint(
        transcript=transcript,
        lines=[transcript],
        labels=["Speaker 1"],
        speaker_map=speaker_map,
    )

    called = []
    runner.cfg = SimpleNamespace()
    runner.ml = SimpleNamespace(
        diarizer=lambda: pytest.fail("diarization must be skipped"),
        asr=lambda: pytest.fail("transcription must be skipped"),
    )
    runner._load_transcript_checkpoint = lambda _spec: checkpoint
    runner._pipeline_from_checkpoint = lambda _spec, _ctx, cp: called.append(cp) or {"resumed": True}
    runner._pipeline_from_audio = lambda *_: pytest.fail("audio pipeline must be skipped")

    result = runner._pipeline(spec, SimpleNamespace())
    assert result == {"resumed": True}
    assert called == [checkpoint]


@pytest.mark.parametrize(
    ("transcript", "speaker_map"),
    [
        ("", {"Speaker 1": {"name": None}}),
        ("[00:00-00:04] Unknown: hello", {"Speaker 1": {"name": None}}),
        ("[00:00-00:04] Speaker 1: hello", []),
        ("[00:00-00:04] Speaker 1: hello", {"Speaker 1": {"name": 42}}),
    ],
)
def test_invalid_checkpoint_falls_back_to_full_pipeline(monkeypatch, transcript, speaker_map):
    cipher = FieldCipher([Fernet.generate_key().decode()])
    spec = make_spec()
    runner, _ = install_checkpoint_row(monkeypatch, cipher, spec.id, transcript, speaker_map)
    assert runner._load_transcript_checkpoint(spec) is None

    runner._load_transcript_checkpoint = lambda _spec: None
    runner._pipeline_from_audio = lambda requested, _ctx: {"full_pipeline": requested.id}
    runner._pipeline_from_checkpoint = lambda *_: pytest.fail("invalid checkpoint must not resume")
    assert runner._pipeline(spec, SimpleNamespace()) == {"full_pipeline": spec.id}


def test_checkpoint_from_another_job_row_is_not_loaded(monkeypatch):
    cipher = FieldCipher([Fernet.generate_key().decode()])
    spec = make_spec()
    runner, _ = install_checkpoint_row(
        monkeypatch,
        cipher,
        "b" * 32,
        "[00:00-00:04] Speaker 1: hello",
        {"Speaker 1": {"name": None}},
    )
    assert runner._load_transcript_checkpoint(spec) is None


def test_cancellation_is_checked_during_resumed_minutes_generation():
    class CancellingLlm:
        def count_tokens(self, text):
            return len(text.split())

        def generate(self, _messages, *, max_new_tokens, on_token=None):
            assert on_token is not None
            on_token(0)
            pytest.fail("cancellation should stop generation before output")

    class Context:
        def __init__(self):
            self.ticks = 0

        def tick(self, **_kwargs):
            self.ticks += 1
            if self.ticks > 1:
                raise JobCancelled()

        def stage(self, *_args):
            return None

        def progress(self, *_args):
            return None

    runner = JobRunner.__new__(JobRunner)
    runner.cfg = SimpleNamespace(
        long_transcript_tokens=6000,
        chunk_tokens=3500,
        chunk_overlap_tokens=300,
        context_notes_chars=2400,
        llm_max_new_tokens=1800,
        llm_chunk_max_new_tokens=700,
    )
    runner.ml = SimpleNamespace(llm=lambda: CancellingLlm())
    context = Context()
    checkpoint = TranscriptCheckpoint(
        transcript="[00:00-00:04] Speaker 1: hello",
        lines=["[00:00-00:04] Speaker 1: hello"],
        labels=["Speaker 1"],
        speaker_map={"Speaker 1": {"name": None}},
    )

    with pytest.raises(JobCancelled):
        runner._pipeline_from_checkpoint(make_spec(), context, checkpoint)


def test_repeated_finish_does_not_persist_minutes_twice(monkeypatch):
    state = {"status": "running", "minutes_enc": None, "transitions": 0}

    @contextmanager
    def session_scope(_factory):
        yield object()

    class Repository:
        def __init__(self, _session):
            pass

        def transition(self, _job_id, _target, *, from_, **values):
            state["transitions"] += 1
            if state["status"] not in {value.value for value in from_}:
                return False
            state.update(status="done", minutes_enc=values["minutes_enc"])
            return True

    class Storage:
        def __init__(self):
            self.removals = 0

        def remove(self, _job_id):
            self.removals += 1

    class Publisher:
        def __init__(self):
            self.events = []

        def publish(self, *args, **kwargs):
            self.events.append((args, kwargs))

    class Metric:
        def labels(self, *_args):
            return self

        def inc(self, *_args):
            return None

        def observe(self, *_args):
            return None

    monkeypatch.setattr(runner_module, "session_scope", session_scope)
    monkeypatch.setattr(runner_module, "JobRepository", Repository)
    monkeypatch.setattr(runner_module, "expiry_for", lambda *_args: datetime.now(UTC))
    monkeypatch.setattr(runner_module.metrics.JOBS_FINISHED, "labels", lambda *_: Metric())
    monkeypatch.setattr(runner_module.metrics.JOB_SECONDS, "observe", lambda *_: None)

    cipher = FieldCipher([Fernet.generate_key().decode()])
    storage, publisher = Storage(), Publisher()
    runner = JobRunner.__new__(JobRunner)
    runner.cfg = SimpleNamespace()
    runner.res = SimpleNamespace(
        session_factory=object(),
        cipher=cipher,
        storage=storage,
        publisher=publisher,
    )
    runner.ml = SimpleNamespace(versions=lambda: {})
    spec = make_spec()
    result = {"minutes": Minutes(summary="One persisted result"), "attendees": [], "quality": {}}

    assert runner._finish_ok(spec, result, 12.0).status == "done"
    persisted = state["minutes_enc"]
    assert runner._finish_ok(spec, result, 12.0).status == "skipped"
    assert state["minutes_enc"] == persisted
    assert state["transitions"] == 2
    assert storage.removals == 1
    assert len(publisher.events) == 1
