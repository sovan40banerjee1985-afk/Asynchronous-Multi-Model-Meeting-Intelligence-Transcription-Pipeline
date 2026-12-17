"""Validated, resource-limited ffprobe/ffmpeg execution.

Threat model: users upload arbitrary files that we feed to a large C codebase (ffmpeg) with a history of
parser bugs and "playlist" tricks (HLS/concat files that make ffmpeg read local files or fetch URLs).

Defences, in layers:
  1. Extension allow-list, and the demuxer is FORCED from the extension (`-f`), so ffmpeg never
     auto-detects its way into hls/concat/sdp/etc. A file that is not what its extension says fails.
  2. `-protocol_whitelist file`: no network protocols, ever.
  3. ffprobe is run first; we require an audio stream, a sane duration and a sane stream count.
  4. Every ffmpeg/ffprobe run is: no stdin, minimal environment (no secrets), own process group,
     wall-clock timeout (whole group killed), CPU/memory/output-size rlimits via `prlimit`,
     `-t` duration cap, `-max_alloc`, and an optional sandbox wrapper (bubblewrap/nsjail/firejail).
  5. Output is written to a temp name and renamed only on success; partial files are always removed.
"""
from __future__ import annotations

# it handles media file validation, metadata inspection and audio extraction using FFprobe and FFmpeg

# its main responsibilty is to ensure that uploaded media files are processed within controlled resource limits instead of allowing arbitrary files to be passed directly to FFmpeg

"""Validated, resource-limited ffprobe/ffmpeg execution.

Security goals:
1. Allow only supported media extensions.
2. Force the demuxer based on the extension.
3. Disable network protocols.
4. Validate streams and duration before extraction.
5. Apply process time and resource limits.
6. Use an optional OS sandbox wrapper.
7. Write output to a temporary file and rename only after success.
"""

import contextlib
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess

from dataclasses import dataclass, field
from pathlib import Path

from app.domain.errors import MediaError


# Logger used to record media-processing events and errors.
log = logging.getLogger(__name__)


# Maps supported file extensions to their FFmpeg demuxer.
# A demuxer reads and interprets a particular media container format.
# For example, MP4 uses the MOV demuxer.
DEMUXERS: dict[str, str] = {
    ".mp4": "mov",
    ".m4v": "mov",
    ".mov": "mov",
    ".m4a": "mov",
    ".mkv": "matroska",
    ".webm": "matroska",
    ".avi": "avi",
    ".mp3": "mp3",
    ".wav": "wav",
    ".flac": "flac",
    ".ogg": "ogg",
    ".oga": "ogg",
    ".aac": "aac",
}

# Maximum number of audio/video streams accepted from FFprobe.
MAX_STREAMS = 16


@dataclass(frozen=True)
class MediaLimits:
    """Configuration for limiting FFmpeg and FFprobe resources."""

    # Maximum wall-clock execution time in seconds.
    timeout_s: int = 1800

    # Maximum CPU time in seconds.
    cpu_s: int = 1500

    # Maximum virtual address space in MB.
    memory_mb: int = 6144

    # Maximum output file size in MB.
    max_output_mb: int = 2048

    # Optional sandbox command, such as bubblewrap or nsjail.
    wrapper: tuple[str, ...] = ()

    @classmethod
    def from_settings(cls, s: object) -> MediaLimits:
        """Build MediaLimits using application settings."""

        return cls(
            timeout_s=s.ffmpeg_timeout_seconds,
            cpu_s=s.ffmpeg_cpu_seconds,
            memory_mb=s.ffmpeg_memory_mb,

            # Split wrapper configuration into individual arguments.
            wrapper=tuple(shlex.split(s.ffmpeg_wrapper)),
        )


@dataclass(frozen=True)
class MediaInfo:
    """Stores metadata returned by FFprobe."""

    # Media duration in seconds. None means duration is unavailable.
    duration: float | None

    # Container format reported by FFprobe.
    format_name: str

    # Number of audio and video streams.
    audio_streams: int
    video_streams: int

    # Codec used by the first audio stream.
    audio_codec: str | None = None

    # Additional metadata dictionary.
    extra: dict[str, str] = field(default_factory=dict)


def allowed_extensions() -> frozenset[str]:
    """Return the supported media file extensions."""

    # DEMUXERS keys contain all allowed extensions.
    # frozenset makes the returned collection immutable.
    return frozenset(DEMUXERS)


def _demuxer_for(path: Path) -> str:
    """Validate extension and return its corresponding demuxer."""

    # Extract extension and normalize it to lowercase.
    ext = path.suffix.lower()

    # Reject extensions that are not in the allow-list.
    if ext not in DEMUXERS:
        raise MediaError(
            f"Unsupported file type '{ext or '(none)'}'. "
            f"Allowed: {', '.join(sorted(DEMUXERS))}"
        )

    # Return the forced demuxer for this extension.
    return DEMUXERS[ext]


def _clean_env() -> dict[str, str]:
    """Create a minimal environment for media subprocesses."""

    # Do not pass the application's entire environment.
    # This prevents unrelated secrets and configuration from
    # being inherited by FFmpeg and FFprobe.
    return {
        "PATH": os.environ.get(
            "PATH",
            "/usr/local/bin:/usr/bin:/bin"
        ),
        "LANG": "C",
        "LC_ALL": "C",
        "HOME": "/nonexistent",
    }


def _limit_prefix(limits: MediaLimits) -> list[str]:
    """Build the prlimit and optional sandbox command prefix."""

    # Find the prlimit executable on the system.
    prlimit = shutil.which("prlimit")

    # If unavailable, continue with the wrapper only.
    # CPU, address-space and file-size rlimits will not apply.
    if not prlimit:
        log.warning(
            "prlimit not found: ffmpeg runs WITHOUT cpu/memory "
            "rlimits (still has a wall-clock timeout)"
        )
        return list(limits.wrapper)

    # Return a command prefix that applies resource restrictions.
    return [
        prlimit,

        # Restrict CPU time.
        f"--cpu={limits.cpu_s}",

        # Restrict virtual address space.
        # Convert MB into bytes.
        f"--as={limits.memory_mb * 1024 * 1024}",

        # Restrict maximum output file size.
        f"--fsize={limits.max_output_mb * 1024 * 1024}",

        # Disable core dumps.
        "--core=0",

        # End prlimit arguments.
        "--",

        # Optional sandbox wrapper.
        *limits.wrapper,
    ]


def run_sandboxed(
    cmd: list[str],
    limits: MediaLimits,
    *,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a command with resource limits and a timeout."""

    # Combine resource-limit prefix, optional sandbox wrapper
    # and actual FFmpeg/FFprobe command.
    full = [
        *_limit_prefix(limits),
        *cmd,
    ]

    try:
        # Start the external process.
        proc = subprocess.Popen(
            full,

            # Do not allow interactive input.
            stdin=subprocess.DEVNULL,

            # Capture standard output and error output.
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,

            # Use the minimal environment.
            env=_clean_env(),

            # Set the working directory.
            cwd=str(cwd) if cwd else None,

            # POSIX sessions permit group termination. On Windows create a
            # process group; timeout cleanup uses taskkill /T for its tree.
            start_new_session=(os.name == "posix"),
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),

            # Return text rather than bytes.
            text=True,

            # Replace invalid text characters.
            errors="replace",
        )

    except FileNotFoundError as e:
        # Convert missing executable errors into application errors.
        raise MediaError(
            f"Required tool is not installed: {cmd[0]}"
        ) from e

    try:
        # Wait for the process to finish.
        # If it exceeds timeout_s, raise TimeoutExpired.
        out, err = proc.communicate(
            timeout=limits.timeout_s
        )

    except subprocess.TimeoutExpired:
        # Kill the complete process tree where the platform supports it.
        if os.name == "posix":
            with _suppress():
                os.killpg(proc.pid, signal.SIGKILL)
        else:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)
            with _suppress():
                proc.kill()

        # Reap the process and collect remaining output.
        proc.communicate()

        # Raise a clear application-level error.
        raise MediaError(
            f"Media processing exceeded the "
            f"{limits.timeout_s}s time limit"
        ) from None

    # Return command result, exit code, stdout and stderr.
    return subprocess.CompletedProcess(
        full,
        proc.returncode,
        out,
        err,
    )


class _suppress:
    """Small context manager for suppressing selected cleanup errors."""

    def __enter__(self) -> None:
        # Nothing needs to be initialized.
        ...

    def __exit__(
        self,
        et: object,
        *_: object,
    ) -> bool:
        # Suppress ProcessLookupError and PermissionError.
        # Other exceptions continue normally.
        return (
            et is not None
            and issubclass(
                et,
                (ProcessLookupError, PermissionError)
            )
        )

# for security and validation checkpoint
# most the work happening like checking and extracting and validating
def probe(
    path: Path,
    limits: MediaLimits, # CPU , memory , timeout and other execution limits
    *,
    max_seconds: float | None = None,
    min_seconds: float | None = None,
) -> MediaInfo:
    """Inspect and validate a media file using FFprobe."""

    # Validate extension and get the forced demuxer.
    demux = _demuxer_for(path)

    # Build FFprobe command.
    cmd = [
        "ffprobe",

        # Show errors only.
        "-v", "error",

        # Allow only the file protocol.
        "-protocol_whitelist", "file",

        # Force the demuxer based on the extension.
        "-f", demux,

        # Return metadata as JSON.
        "-print_format", "json",

        # Request container and stream information.
        "-show_format",
        "-show_streams",

        # Input media path.
        "-i", str(path),
    ]

    # Run FFprobe with resource limits.
    r = run_sandboxed(
        cmd,
        limits,
        cwd=path.parent, # sets the working directory to the media files's parent directory
    )

    # Reject media files FFprobe cannot parse.
    if r.returncode != 0:
        raise MediaError(
            "The file is not a valid media file "
            "of the type its extension claims"
        )

    try:
        # Convert FFprobe JSON output into a Python dictionary.
        doc = json.loads(r.stdout or "{}")

    except json.JSONDecodeError as e:
        # Handle invalid JSON output.
        raise MediaError(
            "Could not read media metadata"
        ) from e

    # Retrieve stream information.
    streams = doc.get("streams") or []

    # Reject files with no streams or too many streams.
    if not streams or len(streams) > MAX_STREAMS:
        raise MediaError(
            "Media has no streams or an unreasonable "
            "number of streams"
        )

    # Extract audio streams.
    audio = [
        s for s in streams
        if s.get("codec_type") == "audio"
    ]

    # Extract video streams.
    video = [
        s for s in streams
        if s.get("codec_type") == "video"
    ]

    # MOM processing requires an audio stream.
    if not audio:
        raise MediaError(
            "The file has no audio track"
        )

    # Retrieve container metadata.
    fmt = doc.get("format") or {}

    try:
        # Convert reported duration into seconds.
        duration: float | None = float(fmt["duration"])

    except (KeyError, TypeError, ValueError):
        # Duration may not be available.
        duration = None

    if duration is not None:

        # Reject NaN and non-positive durations.
        # NaN is detected because NaN != NaN.
        if duration != duration or duration <= 0:
            raise MediaError(
                "The file reports an invalid duration"
            )

        # Enforce maximum recording duration.
        if max_seconds is not None and duration > max_seconds:
            raise MediaError(
                f"Recording is {duration / 60:.0f} min; "
                f"the limit is {max_seconds / 60:.0f} min"
            )

        # Enforce minimum recording duration.
        if min_seconds is not None and duration < min_seconds:
            raise MediaError(
                f"Clip is {duration:.1f}s; "
                f"at least {min_seconds:.0f}s is needed"
            )

    # Return validated media information.
    return MediaInfo(
        duration,
        str(fmt.get("format_name", "")),
        len(audio),
        len(video),
        audio[0].get("codec_name"),
    )


def extract_audio(
    src: Path,
    dst: Path,
    limits: MediaLimits,
    *,
    max_seconds: float,
) -> float:
    """Extract first audio stream as 16 kHz mono PCM WAV.

    Returns the resulting WAV duration in seconds.
    """

    # Validate extension and determine forced demuxer.
    demux = _demuxer_for(src)

    # Create a temporary output path.
    # Final output is not exposed until extraction succeeds.
    tmp = dst.with_name(dst.name + ".part")

    # Build FFmpeg command.
    cmd = [
        "ffmpeg",

        # Disable interactive input.
        "-nostdin",

        # Hide banner and show errors only.
        "-hide_banner",
        "-loglevel", "error",

        # Overwrite the temporary file if it already exists.
        "-y",

        # Allow only file protocol.
        "-protocol_whitelist", "file",

        # Force the input demuxer.
        "-f", demux,

        # Limit FFmpeg's maximum allocation size.
        "-max_alloc", str(1 << 30),

        # Input file.
        "-i", str(src),

        # Select the first audio stream.
        "-map", "0:a:0",

        # Disable video, subtitle and data output.
        "-vn",
        "-sn",
        "-dn",

        # Decode no more than max_seconds plus one second.
        "-t", str(int(max_seconds) + 1),

        # Convert to mono.
        "-ac", "1",

        # Set sample rate to 16 kHz.
        "-ar", "16000",

        # Use signed 16-bit PCM audio.
        "-c:a", "pcm_s16le",

        # Restrict output file size.
        "-fs", str(
            limits.max_output_mb * 1024 * 1024
        ),

        # Force WAV output format.
        "-f", "wav",

        # Write to temporary path.
        str(tmp),
    ]

    try:
        # Run FFmpeg under configured restrictions.
        r = run_sandboxed(
            cmd,
            limits,
            cwd=dst.parent,
        )

        # Check exit code, file existence and minimum size.
        if (
            r.returncode != 0
            or not tmp.exists()
            or tmp.stat().st_size < 1024
        ):
            # Extract the last error line from FFmpeg output.
            error_line = (
                r.stderr.strip().splitlines()
                or ["unknown error"]
            )[-1][:200]

            raise MediaError(
                "Audio extraction failed: " + error_line
            )

        # Read duration from the extracted WAV header.
        duration = wav_duration(tmp)

        # Reject recordings that exceed the configured limit.
        if duration > max_seconds + 0.5:
            raise MediaError(
                f"Recording is longer than "
                f"the {max_seconds / 60:.0f} minute limit"
            )

        # Atomically rename the completed temporary file.
        tmp.replace(dst)

        # Return the actual extracted audio duration.
        return duration

    finally:
        # Always remove temporary output if it still exists.
        # After successful rename, tmp no longer exists.
        tmp.unlink(missing_ok=True)


def wav_duration(path: Path) -> float:
    """Calculate duration of a canonical PCM WAV from its header."""

    # Import WAV support only when this function is called.
    import wave

    # Open WAV file in read mode.
    with wave.open(str(path), "rb") as w:

        # Duration = number of frames / sample rate.
        return (
            w.getnframes()
            / float(w.getframerate())
        )

# see those first --> probe() , run_sandboxed() and extract_audio()
