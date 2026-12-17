import os
import shutil
import subprocess
import sys
import time

import pytest

if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
    pytest.skip("ffmpeg/ffprobe not installed")

from app.domain.errors import MediaError
from app.infra.media import MediaLimits, extract_audio, probe, run_sandboxed, wav_duration

LIM = MediaLimits(timeout_s=60, cpu_s=60, memory_mb=4096, max_output_mb=512)


def ff(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], check=True)


def make_wav(path, secs=3, freq=440):
    ff("-f", "lavfi", "-i", f"sine=frequency={freq}:duration={secs}", str(path))
    return path


def make_mp4(path, secs=3, audio=True):
    args = ["-f", "lavfi", "-i", f"color=c=black:s=64x64:d={secs}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=300:duration={secs}", "-c:a", "aac"]
    ff(*args, "-c:v", "mpeg4", "-shortest", str(path))
    return path


def test_probe_valid_audio_and_video(tmp_path):
    info = probe(make_wav(tmp_path / "a.wav"), LIM)
    assert 2.9 < info.duration < 3.2 and info.audio_streams == 1 and info.video_streams == 0
    v = probe(make_mp4(tmp_path / "v.mp4"), LIM)
    assert v.video_streams == 1 and v.audio_streams == 1


def test_rejects_unknown_extension(tmp_path):
    f = tmp_path / "evil.exe"
    f.write_bytes(b"MZ")
    with pytest.raises(MediaError) as e:
        probe(f, LIM)
    assert "Unsupported file type" in str(e.value)


def test_rejects_garbage_renamed_to_media(tmp_path):
    f = tmp_path / "x.mp4"
    f.write_bytes(os.urandom(4096))
    with pytest.raises(MediaError):
        probe(f, LIM)
    t = tmp_path / "x.mp3"
    t.write_text("this is just text, not audio" * 50)
    with pytest.raises(MediaError):
        probe(t, LIM)


def test_wav_renamed_mp4_is_rejected_because_demuxer_is_forced(tmp_path):
    wav = make_wav(tmp_path / "real.wav")
    fake = tmp_path / "fake.mp4"
    shutil.copy(wav, fake)
    with pytest.raises(MediaError):
        probe(fake, LIM)


def test_hls_playlist_disguised_as_media_cannot_pull_files(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    playlist = tmp_path / "evil.mp4"
    playlist.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\n{secret}\n#EXT-X-ENDLIST\n")
    with pytest.raises(MediaError):
        probe(playlist, LIM)
    out = tmp_path / "out.wav"
    with pytest.raises(MediaError):
        extract_audio(playlist, out, LIM, max_seconds=60)
    assert not out.exists() and not list(tmp_path.glob("*.part"))


def test_concat_script_cannot_pull_files(tmp_path):
    wav = make_wav(tmp_path / "ok.wav")
    scr = tmp_path / "list.mkv"
    scr.write_text(f"ffconcat version 1.0\nfile '{wav}'\n")
    with pytest.raises(MediaError):
        probe(scr, LIM)


def test_no_audio_track_rejected(tmp_path):
    with pytest.raises(MediaError) as e:
        probe(make_mp4(tmp_path / "silent.mp4", audio=False), LIM)
    assert "no audio" in str(e.value).lower()


def test_duration_limits(tmp_path):
    w = make_wav(tmp_path / "a.wav", secs=4)
    with pytest.raises(MediaError) as e:
        probe(w, LIM, max_seconds=2)
    assert "limit" in str(e.value)
    with pytest.raises(MediaError):
        probe(w, LIM, min_seconds=10)
    probe(w, LIM, max_seconds=10, min_seconds=1)


def test_extract_audio_produces_16k_mono_and_no_leftovers(tmp_path):
    src = make_mp4(tmp_path / "m.mp4", secs=3)
    dst = tmp_path / "out.wav"
    dur = extract_audio(src, dst, LIM, max_seconds=60)
    assert dst.exists() and 2.5 < dur < 3.5 and abs(wav_duration(dst) - dur) < 0.01
    import wave
    with wave.open(str(dst)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    assert not list(tmp_path.glob("*.part"))


def test_extract_audio_duration_cap_truncates_then_rejects_long_media(tmp_path):
    src = make_wav(tmp_path / "long.wav", secs=8)
    with pytest.raises(MediaError):
        extract_audio(src, tmp_path / "o.wav", LIM, max_seconds=3)
    assert not (tmp_path / "o.wav").exists() and not list(tmp_path.glob("*.part"))


def test_subprocess_timeout_kills_whole_process_group(tmp_path):
    marker = tmp_path / "survived"
    lim = MediaLimits(timeout_s=1, cpu_s=60, memory_mb=4096)
    t0 = time.time()
    code = ("import subprocess,sys,time; "
            "subprocess.Popen([sys.executable,'-c',\"import time,pathlib; time.sleep(4); pathlib.Path(sys.argv[1]).touch()\",sys.argv[1]]); "
            "time.sleep(30)")
    with pytest.raises(MediaError) as e:
        run_sandboxed([sys.executable, "-c", code, str(marker)], lim)
    assert "time limit" in str(e.value) and time.time() - t0 < 5
    time.sleep(4.5)
    assert not marker.exists()  # the grandchild was killed too


def test_child_environment_is_scrubbed(tmp_path):
    os.environ["JWT_SECRET"] = "super-secret-value"
    try:
        r = run_sandboxed([sys.executable, "-c", "import os; print('PATH=' + os.environ['PATH'])"], LIM)
    finally:
        del os.environ["JWT_SECRET"]
    assert "super-secret-value" not in r.stdout and "JWT_SECRET" not in r.stdout
    assert "PATH=" in r.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX CPU rlimits are not available on Windows")
def test_cpu_rlimit_is_enforced(tmp_path):
    lim = MediaLimits(timeout_s=20, cpu_s=1, memory_mb=4096)
    t0 = time.time()
    r = run_sandboxed([sys.executable, "-c", "while True: pass"], lim)
    assert r.returncode != 0 and time.time() - t0 < 10  # killed by SIGXCPU long before the wall timeout
