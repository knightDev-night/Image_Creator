"""Alembic environment. Uses the app's settings for the database URL, or a connection passed in by init_db()."""

from __future__ import annotations

from alembic import context
from sqlalchemy import Connection

from image_creator import orm  # noqa: F401  (register tables)
from image_creator.db import Base, get_engine

target_metadata = Base.metadata


def _render_item(type_: str, obj: object, autogen_context: object) -> str | bool:
    # Migrations must not import app code: write the UTC datetime column as a plain SQLAlchemy type.
    if type_ == "type" and isinstance(obj, orm.UTCDateTime):
        return "sa.DateTime(timezone=True)"
    return False


def _configure(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=connection.dialect.name == "sqlite",  # SQLite cannot ALTER most things in place
        compare_type=True,
        render_item=_render_item,
    )
    with context.begin_transaction():
        context.run_migrations()


def run() -> None:
    if context.is_offline_mode():
        context.configure(url=get_engine().url.render_as_string(hide_password=False),
                          target_metadata=target_metadata, literal_binds=True, render_as_batch=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    connection = context.config.attributes.get("connection")
    if connection is not None:
        _configure(connection)
        return
    with get_engine().connect() as conn:
        _configure(conn)


run()
