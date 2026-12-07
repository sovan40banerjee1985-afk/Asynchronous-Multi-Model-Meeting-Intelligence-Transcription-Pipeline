"""Tenant- and owner-scoped persistent speaker profile operations."""
from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.crypto import FieldCipher
from app.db.models import SpeakerProfile, User


def model_fingerprint(settings: object) -> str:
    return f"{settings.embedding_id}@{settings.embedding_revision or 'latest'}"


def list_profiles(session: Session, user: User, cipher: FieldCipher) -> list[dict]:
    rows = session.scalars(
        select(SpeakerProfile)
        .where(
            SpeakerProfile.tenant_id == user.tenant_id,
            SpeakerProfile.owner_id == user.id,
        )
        .order_by(SpeakerProfile.created_at.asc())
    ).all()
    return [
        {
            "id": row.id,
            "name": cipher.decrypt(row.name_enc),
            "sample_seconds": row.sample_seconds,
            "model_fingerprint": row.model_fingerprint,
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }
        for row in rows
    ]


def save_profile(
    session: Session,
    user: User,
    cipher: FieldCipher,
    *,
    name: str,
    embedding: np.ndarray,
    sample_seconds: float,
    fingerprint: str,
) -> dict:
    cleaned = " ".join(name.split())
    if not cleaned or len(cleaned) > 60:
        raise ValueError("Speaker name must contain 1-60 characters")

    rows = session.scalars(
        select(SpeakerProfile).where(
            SpeakerProfile.tenant_id == user.tenant_id,
            SpeakerProfile.owner_id == user.id,
        )
    ).all()
    now = datetime.now(UTC)
    existing = next(
        (row for row in rows if cipher.decrypt(row.name_enc).casefold() == cleaned.casefold()),
        None,
    )
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("The voice sample did not produce a valid speaker embedding")

    payload = json.dumps(vector.tolist(), separators=(",", ":"))
    if existing:
        existing.name_enc = cipher.encrypt(cleaned)
        existing.embedding_enc = cipher.encrypt(payload)
        existing.model_fingerprint = fingerprint
        existing.sample_seconds = float(sample_seconds)
        existing.consent_at = now
        existing.updated_at = now
        row = existing
    else:
        row = SpeakerProfile(
            id=uuid.uuid4().hex,
            tenant_id=user.tenant_id,
            owner_id=user.id,
            name_enc=cipher.encrypt(cleaned),
            embedding_enc=cipher.encrypt(payload),
            model_fingerprint=fingerprint,
            sample_seconds=float(sample_seconds),
            consent_at=now,
            created_at=now,
            updated_at=now,
        )
        session.add(row)

    session.flush()
    return {
        "id": row.id,
        "name": cleaned,
        "sample_seconds": row.sample_seconds,
        "model_fingerprint": row.model_fingerprint,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def delete_profile(session: Session, user: User, profile_id: str) -> bool:
    row = session.scalar(
        select(SpeakerProfile).where(
            SpeakerProfile.id == profile_id,
            SpeakerProfile.tenant_id == user.tenant_id,
            SpeakerProfile.owner_id == user.id,
        )
    )
    if row is None:
        return False
    session.delete(row)
    return True


def load_profile_embeddings(
    session: Session,
    *,
    tenant_id: str,
    owner_id: str,
    cipher: FieldCipher,
    fingerprint: str,
) -> dict[str, np.ndarray]:
    rows = session.scalars(
        select(SpeakerProfile).where(
            SpeakerProfile.tenant_id == tenant_id,
            SpeakerProfile.owner_id == owner_id,
            SpeakerProfile.model_fingerprint == fingerprint,
        )
    ).all()
    profiles: dict[str, np.ndarray] = {}
    for row in rows:
        name = cipher.decrypt(row.name_enc)
        values = np.asarray(json.loads(cipher.decrypt(row.embedding_enc)), dtype=np.float32).reshape(-1)
        if values.size and np.isfinite(values).all():
            profiles[name] = values
    return profiles
