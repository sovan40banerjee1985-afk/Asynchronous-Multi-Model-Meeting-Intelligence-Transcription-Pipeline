import pytest

from app.domain.admission import AdmissionInputs, Denial, decide, decide_actual_upload
from app.domain.idempotency import fingerprint, validate_key

MB = 1 << 20


def inp(**kw):
    base = dict(active_total=0, active_for_owner=0, used_bytes_24h=0, requested_bytes=10 * MB,
                max_queue_depth=100, max_active_per_user=2, quota_bytes=500 * MB)
    return AdmissionInputs(**{**base, **kw})


def test_admits_when_everything_is_within_limits():
    assert decide(inp()) is None


def test_queue_boundary_is_exclusive():
    assert decide(inp(active_total=99)) is None
    assert decide(inp(active_total=100)) is Denial.QUEUE_FULL


def test_per_user_limit():
    assert decide(inp(active_for_owner=1)) is None
    assert decide(inp(active_for_owner=2)) is Denial.TOO_MANY_ACTIVE


def test_review_scenario_490_of_500_used_plus_200_is_denied():
    assert decide(inp(used_bytes_24h=490 * MB, requested_bytes=200 * MB)) is Denial.QUOTA_EXCEEDED
    assert decide(inp(used_bytes_24h=490 * MB, requested_bytes=10 * MB)) is None   # exactly at the quota is allowed
    assert decide(inp(used_bytes_24h=490 * MB, requested_bytes=10 * MB + 1)) is Denial.QUOTA_EXCEEDED


def test_actual_size_recheck_after_upload():
    assert decide_actual_upload(490 * MB, 200 * MB, 500 * MB) is Denial.QUOTA_EXCEEDED
    assert decide_actual_upload(490 * MB, 10 * MB, 500 * MB) is None


def test_queue_denial_takes_priority_over_quota():
    assert decide(inp(active_total=100, used_bytes_24h=10_000 * MB)) is Denial.QUEUE_FULL


def test_validate_key():
    assert validate_key(None) is None
    assert validate_key("  7c9e1f2a-aaaa-bbbb-cccc-1234567890ab ") == "7c9e1f2a-aaaa-bbbb-cccc-1234567890ab"
    for bad in ["", "short", "x" * 65, "has space in it", "semi;colon;key", "new\nline-key-12345"]:
        with pytest.raises(ValueError):
            validate_key(bad)


import hashlib

H1, H2 = hashlib.sha256(b"recording one").hexdigest(), hashlib.sha256(b"recording two").hexdigest()
S1, S2 = hashlib.sha256(b"asha sample").hexdigest(), hashlib.sha256(b"ben sample").hexdigest()
BASE = dict(title="T", date="d", location="l", num_speakers=3, sample_names=["asha", "ben"], video_name="m.mp4",
            video_sha256=H1, sample_file_names=["a.wav", "b.wav"], sample_sha256s=[S1, S2])


def test_fingerprint_is_stable_and_sensitive_to_every_field():
    assert fingerprint(**BASE) == fingerprint(**BASE)
    for change in [dict(title="U"), dict(num_speakers=None), dict(sample_names=["ben", "asha"]), dict(video_name="n.mp4"),
                   dict(sample_file_names=["a.wav", "c.wav"]), dict(video_sha256=H2), dict(sample_sha256s=[S2, S1]),
                   dict(sample_sha256s=[S1, H1])]:
        assert fingerprint(**{**BASE, **change}) != fingerprint(**BASE), change


def test_different_recording_with_the_same_name_and_size_is_a_different_request():
    """The review scenario: same Idempotency-Key, same file name, same size, different bytes."""
    one, two = b"A" * 1000, b"B" * 1000
    assert len(one) == len(two)
    fp1 = fingerprint(**{**BASE, "video_sha256": hashlib.sha256(one).hexdigest()})
    fp2 = fingerprint(**{**BASE, "video_sha256": hashlib.sha256(two).hexdigest()})
    assert fp1 != fp2


def test_a_voice_sample_is_bound_to_its_own_speaker_name():
    swapped = {**BASE, "sample_sha256s": [S2, S1]}                  # same two files, attached to the other person
    assert fingerprint(**swapped) != fingerprint(**BASE)


def test_fingerprint_rejects_missing_or_malformed_digests():
    for bad in [dict(video_sha256="abc"), dict(video_sha256=H1.upper()), dict(video_sha256=""), dict(sample_sha256s=[S1]),
                dict(sample_sha256s=[S1, "x" * 64]), dict(sample_file_names=["a.wav"])]:
        with pytest.raises(ValueError):
            fingerprint(**{**BASE, **bad})
    no_samples = dict(BASE, sample_names=[], sample_file_names=[], sample_sha256s=[])
    assert len(fingerprint(**no_samples)) == 64
