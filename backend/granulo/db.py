"""Database tables (SQLModel on SQLite in WAL mode) and the engine; Alembic keeps the schema current."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import JSON, Column, event
from sqlalchemy.engine import Engine
from sqlmodel import Field, Session, SQLModel, create_engine

from .settings import DATA_DIR


def utcnow() -> datetime:
    return datetime.now(UTC)


class Site(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    notes: str = ""
    settings: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(default_factory=utcnow)


class Project(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    site_id: int | None = Field(default=None, foreign_key="site.id", index=True, ondelete="SET NULL")
    name: str = Field(index=True)
    dated_at: datetime | None = None
    location: str = ""
    notes: str = ""
    settings: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))  # overrides
    summary: dict = Field(
        default_factory=dict, sa_column=Column(JSON, nullable=False)
    )  # last results, for lists
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class Image(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="project.id", index=True, ondelete="CASCADE")
    filename: str
    sha256: str = Field(index=True)
    mime: str
    width: int
    height: int
    exif: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    taken_at: datetime | None = None
    uploaded_at: datetime = Field(default_factory=utcnow)
    roi: dict = Field(
        default_factory=dict, sa_column=Column(JSON, nullable=False)
    )  # include/exclude polygons
    include_in_project: bool = True
    weight: float | None = None  # e.g. tonnage, for weighted merging
    notes: str = ""
    current_analysis_id: int | None = None


class ScaleRefRow(SQLModel, table=True):
    __tablename__ = "scale_ref"
    id: int | None = Field(default=None, primary_key=True)
    image_id: int = Field(foreign_key="image.id", index=True, ondelete="CASCADE")
    kind: str  # sphere | line | aruco | manual
    x: float
    y: float
    k: float
    sigma_rel: float = 0.0
    weight: float = 1.0
    meta: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    source: str = "manual"  # auto | manual
    created_at: datetime = Field(default_factory=utcnow)


class Analysis(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    image_id: int = Field(foreign_key="image.id", index=True, ondelete="CASCADE")
    revision: int = 1
    parent_id: int | None = None
    status: str = Field(default="queued", index=True)  # queued | running | done | failed | cancelled
    engine: str
    kind: str = "segment"  # segment | measure (re-measure parent labels) | edit
    inputs: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))  # refs + area snapshot
    settings: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))  # effective settings
    settings_hash: str = ""
    seg_key: str = Field(default="", index=True)  # cache key: image + scale + area + segmentation settings
    code_version: str = ""
    model_sha: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    n_fragments: int = 0
    timings: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    meta: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    warnings: list = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    quality: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    scale: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    psd: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    areas: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    edit: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))  # edit that made it
    error: str = ""


class Job(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    kind: str = "segment"
    analysis_id: int = Field(foreign_key="analysis.id", index=True, ondelete="CASCADE")
    image_id: int = Field(index=True)
    status: str = Field(default="queued", index=True)  # queued | running | done | failed | cancelled
    progress: float = 0.0
    message: str = ""
    error: str = ""
    cancel_requested: bool = False
    attempts: int = 0
    worker_pid: int | None = None
    created_at: datetime = Field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    heartbeat_at: datetime | None = None
    updated_at: datetime = Field(default_factory=utcnow, index=True)


class SensorRecord(SQLModel, table=True):
    __tablename__ = "sensor_record"
    id: int | None = Field(default=None, primary_key=True)
    project_id: int | None = Field(default=None, foreign_key="project.id", index=True, ondelete="CASCADE")
    image_id: int | None = Field(default=None, foreign_key="image.id", index=True, ondelete="CASCADE")
    source: str  # adapter name, e.g. exif, project_csv, json
    kind: str  # e.g. photo, payload, sieve
    recorded_at: datetime | None = None
    payload: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(default_factory=utcnow)


MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_ENGINES: dict[str, Engine] = {}


def database_url() -> str:
    return os.environ.get("GRANULO_DB_URL", f"sqlite:///{(DATA_DIR / 'granulo.db').as_posix()}")


def get_engine(url: str | None = None) -> Engine:
    url = url or database_url()
    if url not in _ENGINES:
        if url.startswith("sqlite:///"):
            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        eng = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(eng, "connect")
        def _pragmas(dbapi_conn, _record):  # noqa: ANN001
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

        _ENGINES[url] = eng
    return _ENGINES[url]


def dispose_engine(url: str | None = None) -> None:
    """Close pooled connections (lets Windows delete the database file)."""
    eng = _ENGINES.pop(url or database_url(), None)
    if eng is not None:
        eng.dispose()


def init_db(url: str | None = None) -> Engine:
    """Create or upgrade the schema with Alembic, then return the engine."""
    from alembic import command
    from alembic.config import Config

    url = url or database_url()
    eng = get_engine(url)
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    cfg.set_main_option("sqlalchemy.url", url)
    with eng.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")
    return eng


def session_scope(url: str | None = None) -> Iterator[Session]:
    with Session(get_engine(url)) as s:
        yield s
