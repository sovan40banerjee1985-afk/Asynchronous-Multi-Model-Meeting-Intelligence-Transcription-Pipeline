from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("alembic")


def test_profile_round_trip_is_encrypted_and_owner_scoped(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet

    from app.core.crypto import FieldCipher
    from app.db.models import SpeakerProfile
    from app.services.speakers import (
        delete_profile,
        list_profiles,
        load_profile_embeddings,
        model_fingerprint,
        save_profile,
    )
    from tests.orm_helpers import add_user, migrate, session_factory

    url = migrate(tmp_path, monkeypatch)
    sf = session_factory(url)
    owner = add_user(sf, "speaker-owner")
    other = add_user(sf, "speaker-other", tenant="other-tenant")
    cipher = FieldCipher([Fernet.generate_key().decode()])
    vector = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
    fingerprint = "speaker-model@revision-1"

    with sf() as session:
        saved = save_profile(
            session, owner, cipher, name="Tanmoy", embedding=vector,
            sample_seconds=12.0, fingerprint=fingerprint,
        )
        session.commit()
        row = session.get(SpeakerProfile, saved["id"])
        assert row is not None
        assert "Tanmoy" not in row.name_enc
        assert "0.1" not in row.embedding_enc

    with sf() as session:
        profiles = list_profiles(session, owner, cipher)
        assert [p["name"] for p in profiles] == ["Tanmoy"]
        assert list_profiles(session, other, cipher) == []
        embeddings = load_profile_embeddings(
            session, tenant_id=owner.tenant_id, owner_id=owner.id,
            cipher=cipher, fingerprint=fingerprint,
        )
        np.testing.assert_allclose(embeddings["Tanmoy"], vector)
        assert load_profile_embeddings(
            session, tenant_id=owner.tenant_id, owner_id=owner.id,
            cipher=cipher, fingerprint="different-model",
        ) == {}

    with sf() as session:
        assert delete_profile(session, other, saved["id"]) is False
        assert delete_profile(session, owner, saved["id"]) is True
        session.commit()

    with sf() as session:
        assert list_profiles(session, owner, cipher) == []


def test_profile_registration_replaces_case_insensitive_name(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet

    from app.core.crypto import FieldCipher
    from app.services.speakers import list_profiles, save_profile
    from tests.orm_helpers import add_user, migrate, session_factory

    url = migrate(tmp_path, monkeypatch)
    sf = session_factory(url)
    owner = add_user(sf, "speaker-upsert")
    cipher = FieldCipher([Fernet.generate_key().decode()])

    with sf() as session:
        first = save_profile(
            session, owner, cipher, name="Tanmoy",
            embedding=np.asarray([1.0, 0.0]), sample_seconds=8.0,
            fingerprint="model@1",
        )
        session.commit()
    with sf() as session:
        second = save_profile(
            session, owner, cipher, name="tanmoy",
            embedding=np.asarray([0.0, 1.0]), sample_seconds=10.0,
            fingerprint="model@1",
        )
        session.commit()
        profiles = list_profiles(session, owner, cipher)
        assert len(profiles) == 1
        assert first["id"] == second["id"]
        assert profiles[0]["name"] == "tanmoy"
        assert profiles[0]["sample_seconds"] == 10.0
