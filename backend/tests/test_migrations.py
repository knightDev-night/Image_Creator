"""Migrations: fresh databases, databases from the pre-migration create_all era, and model/migration drift."""

from pathlib import Path

from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from image_creator import orm  # noqa: F401
from image_creator.db import Base, head_revision, init_db


def _engine(tmp_path: Path, name: str):
    return create_engine(f"sqlite:///{(tmp_path / name).as_posix()}")


def _revision(engine) -> str | None:
    with engine.connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def test_fresh_database_is_migrated_to_head_and_matches_models(tmp_path):
    engine = _engine(tmp_path, "fresh.db")
    init_db(engine)
    assert _revision(engine) == head_revision()
    with engine.connect() as conn:
        diffs = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}), Base.metadata)
    assert diffs == [], f"Models changed without a migration. Run alembic revision --autogenerate. {diffs}"


def test_legacy_create_all_database_is_adopted_without_data_loss(tmp_path):
    engine = _engine(tmp_path, "legacy.db")
    Base.metadata.create_all(engine)  # how databases were created before migrations
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO api_keys (id, name, prefix, key_hash, created_at) "
                          "VALUES ('key_x', 'old', 'ic_abc', 'h', '2026-01-01 00:00:00')"))
    init_db(engine)
    assert _revision(engine) == head_revision()
    with engine.connect() as conn:
        assert conn.execute(text("SELECT name FROM api_keys")).scalar_one() == "old"


def test_init_db_is_idempotent(tmp_path):
    engine = _engine(tmp_path, "twice.db")
    init_db(engine)
    init_db(engine)
    assert "jobs" in inspect(engine).get_table_names()
    assert _revision(engine) == head_revision()
