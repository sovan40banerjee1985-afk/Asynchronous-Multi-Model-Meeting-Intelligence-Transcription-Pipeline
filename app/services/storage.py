
# this is the JObStorage module
# it manages the physical files associated with each meeting job

# it handles four important responsibilities:
# 1. Create isolated directories for individual jobs
# 2. Streams uploaded files to disk while enforcing size limits
# 3. Calculates SHA-256 hashes of uploaded content
# 4. Deletes job files and identifies orphaned directories
# this module is particularly important security cos uploaded audio files are untrusted input
"""Per-job working directories, streaming uploads with size budgets,
and secure cleanup.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple, Protocol

from starlette.concurrency import run_in_threadpool

from app.core.crypto import secure_delete, secure_rmtree
from app.core.errors import PayloadTooLarge


# Job IDs must be exactly 32 lowercase hexadecimal characters.
# This prevents arbitrary path values from being used as job IDs.
_JOB_ID = re.compile(r"^[0-9a-f]{32}$")

# Read and write files in chunks of 1 MB.
CHUNK = 1 << 20


class _Readable(Protocol):
    # Describes an object that supports asynchronous reading and seeking.
    async def read(self, size: int = -1) -> bytes: ...

    async def seek(self, offset: int) -> int: ...


class SavedFile(NamedTuple):
    # Number of bytes saved to disk.
    size: int

    # SHA-256 hash of exactly the bytes written to disk.
    sha256: str


async def hash_upload(upload: _Readable) -> str:
    """Calculate the SHA-256 hash of an uploaded file.

    Rewinds the upload before and after hashing so it can be
    read again later.
    """

    # Create a SHA-256 hashing object.
    h = hashlib.sha256()

    # Start reading from the beginning.
    await upload.seek(0)

    # Read the upload in 1 MB chunks.
    while chunk := await upload.read(CHUNK):

        # Run CPU work outside the async event loop.
        await run_in_threadpool(h.update, chunk)

    # Rewind so another operation can read the upload.
    await upload.seek(0)

    # Return the hexadecimal hash string.
    return h.hexdigest()


class UploadBudget:
    """Aggregate byte budget across every file of one request."""

    def __init__(self, limit_bytes: int) -> None:

        # Maximum total bytes allowed in the request.
        self.limit = limit_bytes

        # Number of bytes consumed so far.
        self.used = 0

    def consume(self, n: int) -> None:

        # Add the newly received bytes to the total.
        self.used += n

        # Reject the request if the aggregate limit is exceeded.
        if self.used > self.limit:
            raise PayloadTooLarge(
                f"Total upload exceeds {self.limit // (1 << 20)} MB"
            )


class JobStorage:

    def __init__(self, root: Path, passes: int = 1) -> None:

        # Root directory where all job directories are stored.
        self.root = root

        # Number of overwrite passes used by secure deletion.
        self.passes = passes

    def path(self, job_id: str) -> Path:

        # Validate the job ID before using it in a filesystem path.
        if not _JOB_ID.fullmatch(job_id):
            raise ValueError("invalid job id")

        # Return the directory belonging to this job.
        return self.root / job_id

    def create(self, job_id: str) -> Path:

        # Get the validated job directory path.
        d = self.path(job_id)

        # Create the directory.
        # parents=True creates missing parent directories.
        # exist_ok=False prevents silently reusing an existing directory.
        # mode=0o700 restricts access to the directory owner on POSIX.
        d.mkdir(
            parents=True,
            exist_ok=False,
            mode=0o700,
        )

        return d


    # this one we hits after JobService.reserve() changing status to UPLOADING
    # this one checks actual upload size and changes the job from UPLOADING to QUEUED
    # and commits it and dispatches it to Celery
    async def save_upload(
        self,
        upload: _Readable,
        dest: Path,
        *,
        max_bytes: int,
        budget: UploadBudget,
        label: str,
    ) -> SavedFile:
        """Stream an upload to disk while enforcing size limits.

        Deletes the partial destination file if any operation fails.
        """

        # Track the number of bytes written.
        size = 0

        # Create a SHA-256 hasher for the saved content.
        h = hashlib.sha256()

        def write(fh, chunk: bytes) -> None:
            # Write the chunk to the file.
            fh.write(chunk)

            # Update the hash using the same bytes.
            h.update(chunk)

        try:
            # Open with xb:
            # x = create exclusively; fail if the destination exists.
            # b = binary mode.
            with dest.open("xb") as fh:

                # Read the uploaded file in chunks.
                while chunk := await upload.read(CHUNK):

                    # Increase the per-file byte count.
                    size += len(chunk)

                    # Enforce the maximum size for this individual file.
                    if size > max_bytes:
                        raise PayloadTooLarge(
                            f"{label} is larger than "
                            f"{max_bytes // (1 << 20)} MB"
                        )

                    # Enforce the combined limit across request files.
                    budget.consume(len(chunk))

                    # Write and hash the chunk in a worker thread.
                    await run_in_threadpool(write, fh, chunk)

            # Reject empty uploads.
            if size == 0:
                raise PayloadTooLarge(f"{label} is empty")

            # Restrict file permissions to the owner on POSIX.
            dest.chmod(0o600)

            # Return the saved file's size and hash.
            return SavedFile(size, h.hexdigest())

        except BaseException:
            # Remove incomplete files, including on cancellation.
            dest.unlink(missing_ok=True)

            # Preserve the original exception.
            raise

    def purge_files(
        self,
        job_id: str,
        keep: Iterable[str] = (),
    ) -> None:

        # Get the validated job directory.
        d = self.path(job_id)

        # Nothing to purge if the directory doesn't exist.
        if not d.exists():
            return

        # Convert the keep list into a set for efficient lookup.
        keep_set = set(keep)

        # Examine the immediate contents of the job directory.
        for p in d.iterdir():

            # Delete files and symlinks unless explicitly preserved.
            if (
                p.name not in keep_set
                and (p.is_file() or p.is_symlink())
            ):
                secure_delete(p, self.passes)

    def remove(self, job_id: str) -> None:

        # Securely remove the entire job directory.
        secure_rmtree(
            self.path(job_id),
            self.passes,
        )

    def orphan_dirs(self, known_ids: set[str]) -> list[Path]:

        # If the storage root doesn't exist, there are no orphan directories.
        if not self.root.exists():
            return []

        # Return directories whose names are valid job IDs
        # but which do not exist in the database ID set.
        return [
            p
            for p in self.root.iterdir()
            if (
                p.is_dir()
                and _JOB_ID.fullmatch(p.name)
                and p.name not in known_ids
            )
        ]

"""
production improvement:

1. dest is not validated
2. Cancellation cleanup can fail
3. UploadBudget.consume() is not thread-safe
4. Partial file durability
5. Directory permissions need platform awareness
6. Secure deletion requires careful filesystem assumption


concepts:

Streaming upload   ---> Reads and writes a file in chunks
SHA-256    ----> Generates a content fingerprint
Protocol  ---> Defines the methods an object must provide
NamedTuple  ---> Returns structured data
Aggregate budget  ---> Limits total bytes across multiple files
Path validation  ---> Prevents unsafe job directory names
Thread pool  ---> Moves blocking file operations away from the async event loop
Exclusive file creation  --> Prevent accidental overwrite
Orphan cleanup  --> Deletes directories without database records
Secure deletion  ---> Attempts to remove stored data securely 
"""