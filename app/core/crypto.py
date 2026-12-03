"""Application-level encryption of stored content, and best-effort secure file deletion."""
from __future__ import annotations

# this file responsible for encrypting sensitive data stored by our MOM application securely deleting files when they are no longer needed

"""Application-level encryption of stored content, and best-effort secure file deletion.

This module provides two main capabilities:

1. FieldCipher:
   Encrypts and decrypts sensitive text stored by the application.
   Supports multiple encryption keys so keys can be rotated safely.

2. secure_delete / secure_rmtree:
   Attempts to overwrite files with random bytes before deleting them.
   This is best-effort deletion, NOT a guarantee of permanent physical erasure.
"""

# Postpones evaluation of type annotations.
# Useful for forward references and type-hint compatibility.

# Used to record errors and diagnostic information.
import logging

# Provides operating-system functions.
# We use os.fsync() to request synchronization of file changes to storage.
import os

# Generates cryptographically secure random bytes.
# Used when overwriting the contents of a file before deleting it.
import secrets

# Provides an object-oriented interface for filesystem paths.
# Instead of manually concatenating path strings, we can use Path methods.
from pathlib import Path

# Fernet:
# Provides symmetric authenticated encryption.
# The same secret key is used for encryption and decryption.
#
# InvalidToken:
# Raised when a Fernet token cannot be authenticated or decrypted.
#
# MultiFernet:
# Allows multiple Fernet keys to be configured.
# The first key encrypts new data, while all configured keys can decrypt data.
from cryptography.fernet import Fernet, InvalidToken, MultiFernet


# Create a logger for this module.
# __name__ identifies the current Python module.
# This allows application logging configuration to control its messages.
log = logging.getLogger(__name__)


# fernet -> Provides authenticated symmetric encryption
# Multifernet -> supports multiple keys and gradual key rotation
# encrypt() -> converts plaintext into an encrypted token
# rotate() -> re-encrypts an existing token with the newest key

# this one defines an application-specific exception for decryption failures
# our custom exception for DecryptionError
class DecryptionError(Exception):
    """
    Custom application-level exception for decryption failures.

    Instead of exposing cryptography-specific exceptions throughout
    the application, services can catch this common exception.

    Example:
        try:
            plaintext = cipher.decrypt(encrypted_value)
        except DecryptionError:
            # Handle unavailable or invalid encrypted data.
            ...
    """

    # No additional implementation is needed.
    # This class exists to give the application its own exception type.
    pass


# Encrypts and decrypts sensitive text using fernet encryption
# what problem it's solves -> for storing our transcripts in PostgreSQL using encryption
# if our DB hacked we still safe
class FieldCipher:
    """
    Encrypts and decrypts sensitive text fields using Fernet.

    Fernet provides authenticated symmetric encryption.

    Key rotation behaviour:
        - The first configured key encrypts new values.
        - Any configured key can decrypt existing values.
        - rotate() re-encrypts an old token using the first key.

    This is useful when encryption keys need to be replaced
    without immediately losing access to previously encrypted data.
    """

    def __init__(self, keys: list[str]) -> None:
        """
        Initialize the encryption utility.

        Args:
            keys:
                A list of Fernet keys represented as strings.

                The first key is the primary encryption key.
                Remaining keys are retained for decrypting older data.

        Returns:
            None
        """

        # Encryption cannot work without at least one key.
        # Fail immediately instead of allowing an unusable cipher object.
        if not keys:
            raise ValueError("at least one encryption key is required")

        # Convert every string key into bytes using encode().
        #
        # Fernet() creates an encryption object for each key.
        #
        # MultiFernet() combines these objects:
        #   - encrypt() uses the first key.
        #   - decrypt() tries the configured keys.
        #   - rotate() re-encrypts using the first key.
        #
        # The underscore indicates that _f is intended for internal use.
        self._f = MultiFernet([
            Fernet(k.encode())
            for k in keys
        ])

    def encrypt(self, text: str) -> str:
        """
        Encrypt plaintext and return a string token.

        Args:
            text:
                Original readable text that needs protection.

        Returns:
            An encrypted Fernet token represented as a string.

        Workflow:
            1. Convert the input string into bytes.
            2. Encrypt the bytes using MultiFernet.
            3. Convert the encrypted bytes into a string.

        Example:
            encrypted = cipher.encrypt("Confidential meeting notes")
        """

        # Strings must be converted to bytes before Fernet can encrypt them.
        #
        # self._f.encrypt():
        # Encrypts the input and returns an authenticated Fernet token.
        #
        # decode():
        # Converts the token bytes into a string so it can be stored
        # in a database text column or serialized in JSON.
        return self._f.encrypt(text.encode()).decode()

    def decrypt(self, token: str) -> str:
        """
        Decrypt an encrypted Fernet token and return the original text.

        Args:
            token:
                Previously encrypted Fernet token.

        Returns:
            Original plaintext string.

        Raises:
            DecryptionError:
                If the token is invalid, corrupted, or cannot be decrypted
                using any of the configured keys.

        Workflow:
            1. Convert the token string into bytes.
            2. Ask MultiFernet to decrypt it.
            3. Convert decrypted bytes back into a string.
        """

        try:
            # Convert the encrypted token into bytes.
            #
            # MultiFernet attempts decryption using the configured keys.
            #
            # If successful, the original plaintext bytes are returned.
            # decode() converts those bytes into a Python string.
            return self._f.decrypt(token.encode()).decode()

        except InvalidToken as e:
            # Fernet raises InvalidToken when authentication or decryption
            # fails, for example when:
            #   - The token has been modified.
            #   - The wrong keys are configured.
            #   - The token is malformed.
            #
            # Convert the library-specific exception into our own
            # application-level exception.
            #
            # "from e" preserves the original exception as the cause,
            # which helps with debugging.
            raise DecryptionError(
                "stored value cannot be decrypted with the configured keys"
            ) from e

    # Re-encrypts old tokens uing the newest key
    # problem it's solves -> Allows encryption keys to be changed without losing access to exisitng data
    def rotate(self, token: str) -> str:
        """
        Re-encrypt an existing token using the newest configured key.

        This is useful when replacing an old encryption key.

        Example:
            Existing data was encrypted using OLD_KEY.

            Configuration is updated:
                [NEW_KEY, OLD_KEY]

            rotate(old_token) produces a token encrypted using NEW_KEY.

        Important:
            This method returns a NEW encrypted token.
            It does not return plaintext.
        """

        # MultiFernet.rotate():
        #   1. Decrypts the existing token using an available key.
        #   2. Re-encrypts its contents using the first configured key.
        #   3. Returns the new Fernet token.
        #
        # encode() converts the token string into bytes.
        # decode() converts the newly encrypted token back into a string.
        return self._f.rotate(token.encode()).decode()


# Attempts to overwrite files but cannot guaruantee permanent erasure
# Attempts to overwrite a file with random bytes before deleting it
# problem solves: Normal file deletion does not necessarily erase the old file contents immdediately
def secure_delete(path: Path, passes: int = 1) -> None:
    """
    Attempt to overwrite a file before deleting it.

    Args:
        path:
            Filesystem path of the file to delete.

        passes:
            Number of times to overwrite the file with random bytes.
            Default is one pass.

    Workflow:
        1. Handle symbolic links and missing paths.
        2. Determine the file size.
        3. Open the file in binary read/write mode.
        4. Overwrite its contents with cryptographically secure random data.
        5. Flush changes and request synchronization using fsync().
        6. Unlink the file.

    Security limitation:
        Overwriting cannot guarantee permanent erasure on SSDs,
        copy-on-write filesystems, snapshots, or storage systems
        that retain previous copies.

        Volume-level encryption and appropriate key destruction
        provide stronger protection against recovery.
    """

    try:

        # Check whether the path is a symbolic link.
        #
        # A symbolic link points to another filesystem location.
        # We want to unlink the link itself rather than overwrite
        # the file that the link points to.
        #
        # exists() also checks whether the target currently exists.
        # If the path is missing, there is nothing to overwrite.
        if path.is_symlink() or not path.exists():

            # Remove the symbolic link or handle an already-missing path.
            #
            # missing_ok=True means no exception is raised if the path
            # does not exist.
            path.unlink(missing_ok=True)

            # Stop because there is no file content to overwrite.
            return

        # Get the current file size in bytes.
        #
        # Example:
        # A file containing approximately 5 MiB of data
        # will have a size of approximately 5 * 1024 * 1024 bytes.
        size = path.stat().st_size

        # Only overwrite when:
        #   - The file contains data (size is greater than zero).
        #   - At least one overwrite pass was requested.
        if size and passes > 0:

            # Open the existing file:
            #
            # r = read
            # + = write
            # b = binary mode
            #
            # buffering=0 disables Python's normal file buffering.
            #
            # The "with" statement ensures that the file is closed
            # automatically when this block finishes.
            with path.open("r+b", buffering=0) as fh:

                # Repeat the overwrite operation the requested number
                # of times.
                for _ in range(passes):

                    # Move the file pointer to the beginning.
                    # Each pass must overwrite the entire file again.
                    fh.seek(0)

                    # Track how many original file bytes remain
                    # to be overwritten during this pass.
                    remaining = size

                    # Continue until the entire original file size
                    # has been overwritten.
                    while remaining > 0:

                        # Calculate the next chunk size.
                        #
                        # 1 << 20 means 2^20 = 1,048,576 bytes (1 MiB).
                        #
                        # min() ensures the final chunk does not exceed
                        # the number of bytes still remaining.
                        #
                        # Chunking avoids loading the entire file
                        # into memory at once.
                        n = min(remaining, 1 << 20)

                        # Generate n cryptographically secure random bytes
                        # and write them over the original file contents.
                        #
                        # The random bytes replace the file's existing data
                        # at the current file pointer.
                        fh.write(secrets.token_bytes(n))

                        # Reduce the remaining byte count by the
                        # number of bytes just written.
                        remaining -= n

                    # Flush Python-level buffers.
                    #
                    # Although buffering is disabled above, flush()
                    # explicitly requests that pending data be passed
                    # to the underlying file object.
                    fh.flush()

                    # Request synchronization of the file's data
                    # and metadata with the underlying storage.
                    #
                    # This does not guarantee physical erasure,
                    # particularly on SSDs and copy-on-write filesystems.
                    os.fsync(fh.fileno())

        # After the overwrite attempt, remove the filesystem entry.
        #
        # unlink() removes the file name from its containing directory.
        path.unlink()

    except FileNotFoundError:

        # The file may have disappeared between the existence check
        # and the attempted operation.
        #
        # In that case, there is nothing left to delete.
        pass

    except OSError:

        # An operating-system error occurred during the deletion process.
        #
        # log.exception() records the error and its traceback.
        # extra adds the path to the log record for troubleshooting.
        log.exception(
            "secure delete failed; falling back to unlink",
            extra={"path": str(path)}
        )

        # If overwriting fails, attempt ordinary file deletion.
        #
        # This is a fallback, not secure deletion.
        #
        # If this unlink also fails, its exception can propagate
        # to the caller.
        path.unlink(missing_ok=True)


# Recusively deletes a directory and its contents, attempting to securely delete each file first
def secure_rmtree(root: Path, passes: int = 1) -> None:
    """
    Recursively delete a directory and its contents.

    Similar to shutil.rmtree(), but attempts to overwrite individual
    regular files before removing them.

    Args:
        root:
            Directory that should be deleted.

        passes:
            Number of overwrite passes for each file.

    Workflow:
        1. Check whether the root directory exists.
        2. Find all nested files and directories.
        3. Process deepest paths first.
        4. Secure-delete files and symbolic links.
        5. Remove empty directories.
        6. Remove the root directory.
    """

    # If the root directory does not exist, there is nothing to remove.
    if not root.exists():
        return

    # rglob("*") recursively discovers all files and directories
    # inside the root directory.
    #
    # sorted() orders those paths according to their depth.
    #
    # key=lambda x: len(x.parts):
    # Calculates the number of path components.
    #
    # reverse=True:
    # Places deeper paths before their parent directories.
    #
    # Why?
    # A directory cannot normally be removed while it still contains
    # files or subdirectories.
    for p in sorted(
        root.rglob("*"),
        key=lambda x: len(x.parts),
        reverse=True
    ):

        # If the discovered path is a file or symbolic link,
        # pass it to secure_delete().
        #
        # Each file receives the same configured number of passes.
        if p.is_file() or p.is_symlink():

            secure_delete(p, passes)

        # If it is a directory, remove it after its children
        # have already been processed.
        elif p.is_dir():

            # rmdir() removes an empty directory.
            # It raises an error if the directory is not empty.
            p.rmdir()

    # All discovered children should now have been removed.
    # Finally, remove the root directory itself.
    root.rmdir()
