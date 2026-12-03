import pytest
from cryptography.fernet import Fernet

from app.core.crypto import DecryptionError, FieldCipher, secure_delete, secure_rmtree

DEV_KEY = "ZGV2LW9ubHktZmVybmV0LWtleS1jaGFuZ2UtbWUhISE="


def test_dev_key_is_a_valid_fernet_key():
    Fernet(DEV_KEY.encode())


def test_roundtrip_and_ciphertext_differs():
    c = FieldCipher([Fernet.generate_key().decode()])
    tok = c.encrypt("secret minutes")
    assert tok != "secret minutes" and "secret" not in tok
    assert c.decrypt(tok) == "secret minutes"


def test_key_rotation_old_data_still_readable():
    old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
    tok = FieldCipher([old]).encrypt("hello")
    both = FieldCipher([new, old])
    assert both.decrypt(tok) == "hello"
    rotated = both.rotate(tok)
    assert FieldCipher([new]).decrypt(rotated) == "hello"      # readable with the new key alone


def test_wrong_key_raises_decryption_error():
    tok = FieldCipher([Fernet.generate_key().decode()]).encrypt("x")
    with pytest.raises(DecryptionError):
        FieldCipher([Fernet.generate_key().decode()]).decrypt(tok)


def test_secure_delete_overwrites_before_unlink(tmp_path, monkeypatch=None):
    f = tmp_path / "a.bin"
    f.write_bytes(b"A" * 5000)
    seen = {}
    real_unlink = type(f).unlink

    def spy(self, *a, **k):
        seen["content_at_unlink"] = self.read_bytes()
        return real_unlink(self, *a, **k)

    type(f).unlink = spy
    try:
        secure_delete(f)
    finally:
        type(f).unlink = real_unlink
    assert not f.exists()
    assert len(seen["content_at_unlink"]) == 5000 and seen["content_at_unlink"] != b"A" * 5000


def test_secure_rmtree(tmp_path):
    d = tmp_path / "job"
    (d / "sub").mkdir(parents=True)
    (d / "x.wav").write_bytes(b"1" * 100)
    (d / "sub" / "y.txt").write_text("hi")
    secure_rmtree(d)
    assert not d.exists()
    secure_rmtree(d)  # idempotent


def test_secure_delete_missing_file_is_fine(tmp_path):
    secure_delete(tmp_path / "nope")
