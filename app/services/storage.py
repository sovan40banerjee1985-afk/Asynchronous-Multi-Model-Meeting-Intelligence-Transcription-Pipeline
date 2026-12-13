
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

# those two for deleting
from app.core.crypto import (secure_delete, # this for individual file securely deleting
                             secure_rmtree) # for deleting directory and contents
from app.core.errors import PayloadTooLarge


# Job IDs must be exactly 32 lowercase hexadecimal characters.
# This prevents arbitrary path values from being used as job IDs.

_JOB_ID = re.compile(r"^[0-9a-f]{32}$")

# Read and write files in chunks of 1 MB.
CHUNK = 1 << 20


# Duck typing [ work like interface but u don't have to inherit it our python auto checker do the checking works ]
class _Readable(Protocol):
    # Describes an object that supports asynchronous reading and seeking.
    async def read(self, size: int = -1) -> bytes: ...

    async def seek(self, offset: int) -> int: ...

# this one for creating structured return type
# NamedTuple <- fir returning two field  also immutable
class SavedFile(NamedTuple):
    # Number of bytes saved to disk.
    size: int

    # SHA-256 hash of exactly the bytes written to disk.
    sha256: str


# take the object of required _Readable [ our interface type class obj ]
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
    # good system design idea
    # if reading and hashing raises the exception , the seek(0) is not executed
    # better use the try and catch blocks [ production ]
    try:
        while chunk := await upload.read(CHUNK):

            # Run CPU work outside the async event loop.
            await run_in_threadpool(h.update, chunk)
    finally:
        # Rewind so another operation can read the upload.
        await upload.seek(0)

    # Return the hexadecimal hash string.
    return h.hexdigest()

# this manages the total upload size allowed for a request
class UploadBudget:
    """Aggregate byte budget across every file of one request."""

    def __init__(self, limit_bytes: int) -> None:

        # Maximum total bytes allowed in the request.
        self.limit = limit_bytes

        # Number of bytes consumed so far.
        self.used = 0

    def consume(self, n: int) -> None:

        # Add the newly received bytes to the total.
        # in production [ we can increment and check if used > limit both for earlier abandoned
        self.used += n

        # Reject the request if the aggregate limit is exceeded.
        if self.used > self.limit:
            # Converts the byte limit into whole MiB using integer division.
            raise PayloadTooLarge(
                f"Total upload exceeds {self.limit // (1 << 20)} MB"
            )

# like application storage manager
# main class for -> it groups together all filesystem operations associated with a meeting job
class JobStorage:

    def __init__(self, root: Path, passes: int = 1) -> None:

        # Root directory where all job directories are stored.
        self.root = root

        # Number of overwrite passes used by secure deletion.
        self.passes = passes

    # this for returning path the filesystem path that's belongs to a job
    def path(self, job_id: str) -> Path:

        # Validate the job ID before using it in a filesystem path.
        if not _JOB_ID.fullmatch(job_id):
            raise ValueError("invalid job id")

        # Return the directory belonging to this job.
        # path = "storage/jobs/" + job_id <- real one below we are doing backchodi
        return self.root / job_id

    # this one creates the directory for a job
    def create(self, job_id: str) -> Path:

        # Get the validated job directory path.
        d = self.path(job_id)

        # Create the directory.
        # parents=True creates missing parent directories.
        # exist_ok=False prevents silently reusing an existing directory.
        # mode=0o700 restricts access to the directory owner on POSIX.
        d.mkdir(
            parents=True, # if parent directories don't exist , create them
            exist_ok=False, # if directories already exists raise error
            mode=0o700, # Unix-style permission setting [ like read and write and Execute ]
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

    # this method deletes files inside a job directory while preserving file explicitly listed in keep.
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

            # production -> this is not a guarantee secure erasure on SSDs
            # copy-on0write filesystems , journaled filesystems , snapshots , backups or cloud-backed storage. Don't promise permanent destruction based solely on overwrite passes
            # this is not recursively delete nested directories
            if (
                p.name not in keep_set
                and (p.is_file() or p.is_symlink())
            ):
                secure_delete(p, self.passes)

    # this removes an entire job directory
    def remove(self, job_id: str) -> None:

        # Securely remove the entire job directory.
        secure_rmtree(
            self.path(job_id),
            self.passes,
        )

    # this one for returning the orphan dirs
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
            # this one Checks whether the directory name is absent from the database's known job IDs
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