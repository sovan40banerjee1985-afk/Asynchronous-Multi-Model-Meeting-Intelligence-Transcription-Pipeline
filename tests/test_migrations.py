"""The migration must produce exactly the schema the ORM models describe (catches model/migration drift)."""
import os

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("alembic")


def test_migration_matches_models(tmp_path):
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from sqlalchemy import create_engine

    from app.db import models  # noqa: F401
    from app.db.base import Base

    url = f"sqlite:///{tmp_path / 'm.db'}"
    os.environ["DATABASE_URL"] = url
    os.environ["ENV"] = "dev"
    os.environ["FORCE_HTTPS"] = "false"
    from app.core.config import get_settings
    get_settings.cache_clear()

    cfg = Config("alembic.ini")
    command.upgrade(cfg, "head")
    engine = create_engine(url)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}), Base.metadata)
    assert diff == [], f"models and migration disagree: {diff}"
    command.downgrade(cfg, "base")
