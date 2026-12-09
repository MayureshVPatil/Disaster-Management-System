"""Database engine, session management, and PostGIS/SQLite initialization."""

from __future__ import annotations

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def _build_engine(database_url: str | None = None):
    settings = get_settings()
    url = database_url or settings.DATABASE_URL
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def reconfigure_engine(database_url: str | None = None) -> None:
    """Rebind the global SQLAlchemy engine and SessionLocal (useful for tests/CLI)."""
    global engine
    engine.dispose()
    engine = _build_engine(database_url)
    SessionLocal.configure(bind=engine)


def is_postgres() -> bool:
    return not get_settings().DATABASE_URL.startswith("sqlite")


def init_db() -> None:
    """Create tables and enable PostGIS extension + spatial indexes when using PostgreSQL."""
    # Import entities so SQLAlchemy metadata is populated
    import backend.app.models.entities  # noqa: F401

    if is_postgres():
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))

    Base.metadata.create_all(bind=engine)

    if is_postgres():
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS building_features_geom_gist_idx "
                    "ON building_features USING GIST (geom);"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS building_features_event_class_idx "
                    "ON building_features (event_id, damage_class);"
                )
            )


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
