import sys
import types

import pytest

jwt = pytest.importorskip("jwt")

# bcrypt/pydantic may be absent in a minimal environment; stub only what's needed to import the module.
if "bcrypt" not in sys.modules:
    try:
        import bcrypt  # noqa: F401
    except ImportError:
        stub = types.ModuleType("bcrypt")
        stub.hashpw = lambda pw, salt: b"$stub$" + pw
        stub.gensalt = lambda rounds=12: b""
        stub.checkpw = lambda pw, h: h == b"$stub$" + pw
        sys.modules["bcrypt"] = stub

from app.core import security  # noqa: E402


class FakeSecret:
    def __init__(self, v): self.v = v
    def get_secret_value(self): return self.v


class FakeSettings:
    jwt_secret = FakeSecret("x" * 40)
    jwt_algorithm = "HS256"
    access_token_minutes = 5


def test_token_roundtrip():
    tok, exp = security.create_access_token(FakeSettings, user_id="u1", tenant_id="t1", role="admin")
    c = security.decode_access_token(FakeSettings, tok)
    assert (c.user_id, c.tenant_id, c.role, c.expires_at) == ("u1", "t1", "admin", exp)


def test_tampered_and_wrong_secret_rejected():
    tok, _ = security.create_access_token(FakeSettings, user_id="u1", tenant_id="t1", role="member")
    assert security.decode_access_token(FakeSettings, tok[:-3] + "AAA") is None

    class Other(FakeSettings):
        jwt_secret = FakeSecret("y" * 40)
    assert security.decode_access_token(Other, tok) is None


def test_expired_token_rejected():
    class Expired(FakeSettings):
        access_token_minutes = -1
    tok, _ = security.create_access_token(Expired, user_id="u", tenant_id="t", role="member")
    assert security.decode_access_token(FakeSettings, tok) is None


def test_alg_none_rejected():
    forged = jwt.encode({"sub": "u", "tid": "t", "exp": 9999999999}, "", algorithm="none")
    assert security.decode_access_token(FakeSettings, forged) is None


def test_password_policy():
    assert security.validate_password_strength("short1A") is not None
    assert security.validate_password_strength("alllowercase123") is not None
    assert security.validate_password_strength("Correct-Horse-9") is None
    assert security.validate_password_strength("Aa1" + "x" * 80) is not None  # > 72 bytes
