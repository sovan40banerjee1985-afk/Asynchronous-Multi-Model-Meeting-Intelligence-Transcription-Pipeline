"""Password hashing and JWT access tokens."""

# this files handles password security and JWT authentication 

# responsibility -> is to securely store user passwords, verify login credentials , create access tokens and validate those tokens on future requests
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

import bcrypt
import jwt

if TYPE_CHECKING:
    from app.core.config import Settings

MAX_PASSWORD_BYTES = 72  # bcrypt's hard limit; longer inputs are rejected, not silently truncated
MIN_PASSWORD_CHARS = 10

# Compared against when the email is unknown so login timing does not reveal which emails exist.
_DUMMY_HASH = bcrypt.hashpw(b"dummy-password", bcrypt.gensalt(rounds=4))


# this one prevents users from creating weak passeords
# things that is looks:
# 1. Minimum 10 characters
# 2. Miximum 72 UTF-8 bytes
# 3. Uppercase and lowercase latters
# 4. Al least one digit
def validate_password_strength(pw: str) -> str | None:
    if len(pw) < MIN_PASSWORD_CHARS:
        return f"Password must be at least {MIN_PASSWORD_CHARS} characters"
    if len(pw.encode()) > MAX_PASSWORD_BYTES:
        return f"Password must be at most {MAX_PASSWORD_BYTES} bytes"
    if pw.lower() == pw or pw.upper() == pw or not any(c.isdigit() for c in pw):
        return "Password must mix upper and lower case letters and include a digit"
    return None


# Prevents storing plain-text passwords in our DB
# bcrypt uses a salt, so hashing the same password twice normally produces different hashes
def hash_password(pw: str, rounds: int = 12) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt(rounds=rounds)).decode()


# Checks whether the password entered during login matches the stored password
def verify_password(pw: str, hashed: str | None) -> bool:
    target = hashed.encode() if hashed else _DUMMY_HASH
    ok = bcrypt.checkpw(pw.encode()[:MAX_PASSWORD_BYTES], target)
    return ok and hashed is not None


# it represents the verified information inside a JWT
@dataclass(frozen=True)
class TokenClaims:
    user_id: str
    tenant_id: str
    role: str
    expires_at: int


# Create an access token after successful authentication
# don't put sensitive info and password in payload
def create_access_token(settings: Settings, *, user_id: str, tenant_id: str, role: str) -> tuple[str, int]:
    now = int(time.time())
    exp = now + settings.access_token_minutes * 60
    payload = {"sub": user_id, "tid": tenant_id, "role": role, "iat": now, "exp": exp, "jti": uuid.uuid4().hex}
    token = jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm)
    return token, exp


# Verifies whether an incoming access token is valid
# things it checks:
# 1. Token signature
# 2. Exxpiration
# 3. Required claims
# 4. Configured digning algo
# if failed return None | else return TokenClaims
def decode_access_token(settings: Settings, token: str) -> TokenClaims | None:
    try:
        p = jwt.decode(
            token, settings.jwt_secret.get_secret_value(), algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "sub", "tid"]},
        )
    except jwt.PyJWTError:
        return None
    return TokenClaims(p["sub"], p["tid"], p.get("role", "member"), int(p["exp"]))
