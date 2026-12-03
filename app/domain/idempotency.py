"""Idempotency-Key validation and request fingerprinting (pure)."""
from __future__ import annotations

# idempotency-Key validation and request fingerprinting

# it purpose is to prevent duplicate meeting-processing requests and detect when a client reuses the same idempotency key for different data

"""Idempotency-Key validation and request fingerprinting (pure)."""

# both are different used for specific work
# idempotency key: 
# -> Identifies a particular request or job so the backend can recognise retries

# Fingerprint: Checks whether the content of that request is the same

# and we are creating a idempotency key for every new logical request


import hashlib # Generates cryptographic hashes such as SHA-256
import json
import re # Checks whethr strings match a pattern
from collections.abc import Sequence # Type hint for ordered collections such as lists and tuples


# this one validating the idempotency key and generating fingerprint

# Allows letters, numbers and specific special characters.
# Key length must be between 8 and 64 characters.
_KEY = re.compile(r"^[A-Za-z0-9._:\-]{8,64}$")


# this one for checking idempotency key
def validate_key(raw: str | None) -> str | None:
    """None when the header is absent. Raises ValueError for a malformed key."""

    # If the client did not send an idempotency key,
    # return None.
    if raw is None:
        return None

    # Remove whitespace from the beginning and end.
    key = raw.strip()

    # Check whether the key follows our allowed pattern.
    if not _KEY.fullmatch(key):
        raise ValueError(
            "Idempotency-Key must be 8-64 characters: letters, digits and . _ : -"
        )

    # Return the validated key.
    return key


# A valid SHA-256 hexadecimal digest contains exactly
# 64 lowercase hexadecimal characters.
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


# it receives the meeting from details and uploaded-file information
# video_sha256 -> Video file's SHA-256 hash
# sample_sha256s -> Voice sample file hashes
def fingerprint(
    *,
    title: str,
    date: str,
    location: str,
    num_speakers: int | None,
    sample_names: Sequence[str],
    video_name: str,
    video_sha256: str,
    sample_file_names: Sequence[str],
    sample_sha256s: Sequence[str],
) -> str:
    """Create a fingerprint representing the complete request."""

    # Make sure every voice sample has a name,
    # filename and SHA-256 digest.
    # checking the number of voice samples
    if (
        len(sample_sha256s) != len(sample_names)
        or len(sample_file_names) != len(sample_names)
    ):
        raise ValueError(
            "every voice sample needs a name, a file name and a digest"
        )

    # this one validate file hashes
    # Validate the video digest and every voice sample digest.

    # purpose is to validate the SHA-256 format of the video and every voice sample file
    # here we are validating the hash both video and samples
    for digest in (video_sha256, *sample_sha256s):
        if not _SHA256.fullmatch(digest):
            raise ValueError("file digests must be lowercase hex SHA-256")

    # Combine meeting details and uploaded file information
    # into one structured document.
    doc = json.dumps(
        [
            title,
            date,
            location,
            num_speakers,
            video_name,
            video_sha256,
            [
                list(t)
                for t in zip(
                    sample_names,
                    sample_file_names,
                    sample_sha256s,
                    strict=True,
                )
            ],
        ],
        sort_keys=True,
        ensure_ascii=False, # prevents Unicode characters rather than escaping them unnecessarily
    )

    # Convert the document to bytes, calculate SHA-256,
    # and return the hexadecimal fingerprint.
    # this one is man here we are generating main fingerrprint
    return hashlib.sha256(doc.encode()).hexdigest()
