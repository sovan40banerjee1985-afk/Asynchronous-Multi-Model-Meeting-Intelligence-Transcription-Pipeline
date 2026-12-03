"""Content hashing of uploads: what the idempotency fingerprint is built from."""
import asyncio
import hashlib
import io

import pytest

pytest.importorskip("starlette")
pytest.importorskip("fastapi")

from app.core.errors import PayloadTooLarge  # noqa: E402
from app.services.storage import CHUNK, JobStorage, UploadBudget, hash_upload  # noqa: E402

MB = 1 << 20


class FakeUpload:
    """The async surface of starlette's UploadFile that our code uses."""

    def __init__(self, data: bytes) -> None:
        self.f = io.BytesIO(data)

    async def read(self, n: int = -1) -> bytes:
        return self.f.read(n)

    async def seek(self, offset: int) -> int:
        return self.f.seek(offset)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(coro):
    return asyncio.run(coro)


def test_hash_matches_hashlib_for_small_empty_and_multi_chunk_files():
    for data in (b"hello", b"", b"x" * (CHUNK + 1), bytes(range(256)) * (3 * MB // 256)):
        assert run(hash_upload(FakeUpload(data))) == sha(data)


def test_same_name_and_size_but_different_content_gives_a_different_hash():
    a, b = b"A" * 5000, b"B" * 5000
    assert len(a) == len(b) and run(hash_upload(FakeUpload(a))) != run(hash_upload(FakeUpload(b)))


def test_hashing_rewinds_so_the_upload_can_still_be_saved_in_full(tmp_path):
    data = b"recording-bytes-" * 200_000                                # ~3 MB: several chunks
    up = FakeUpload(data)

    async def go():
        digest = await hash_upload(up)
        saved = await JobStorage(tmp_path).save_upload(up, tmp_path / "video.wav", max_bytes=10 * MB,
                                                       budget=UploadBudget(10 * MB), label="Recording")
        return digest, saved

    digest, saved = run(go())
    assert (tmp_path / "video.wav").read_bytes() == data                # nothing lost because of the earlier read
    assert saved.size == len(data)
    assert saved.sha256 == digest == sha(data)                          # digest of what was WRITTEN equals the one the key was bound to


def test_saved_digest_reflects_what_is_on_disk_even_if_the_upload_changes_in_between(tmp_path):
    original, swapped = b"1" * 4096, b"2" * 4096
    up = FakeUpload(original)

    async def go():
        before = await hash_upload(up)
        up.f = io.BytesIO(swapped)                                      # the received content changes after hashing
        return before, await JobStorage(tmp_path).save_upload(up, tmp_path / "v.wav", max_bytes=MB, budget=UploadBudget(MB), label="R")

    before, saved = run(go())
    assert saved.sha256 == sha(swapped) != before                       # the route compares these two and rejects the request


def test_hashing_does_not_consume_the_upload_budget_and_limits_still_apply(tmp_path):
    budget = UploadBudget(1000)
    run(hash_upload(FakeUpload(b"x" * 5000)))
    assert budget.used == 0
    with pytest.raises(PayloadTooLarge):
        run(JobStorage(tmp_path).save_upload(FakeUpload(b"x" * 5000), tmp_path / "big.wav", max_bytes=100, budget=budget, label="R"))
    assert not (tmp_path / "big.wav").exists()                          # partial file removed
    with pytest.raises(PayloadTooLarge):
        run(JobStorage(tmp_path).save_upload(FakeUpload(b""), tmp_path / "empty.wav", max_bytes=100, budget=budget, label="R"))
    assert not (tmp_path / "empty.wav").exists()
