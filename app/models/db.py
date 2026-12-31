"""SQLAlchemy 2.0 persistence models and SQLite session management."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from app.config import get_settings
from app.models.enums import ReviewStatus


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


class ReviewRun(Base):
    """Persistent state for a single architectural design review run."""

    __tablename__ = "review_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    brief: Mapped[str] = mapped_column(Text, nullable=False)
    constraints_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    structured_plan_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    plan_file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=ReviewStatus.PENDING.value
    )

    structured_brief_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    missing_information_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    contradictions_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    specialist_findings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    agent_disagreements_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    synthesis_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    approval_items_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    plan_ingestion_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    errors_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    events: Mapped[list["AgentEvent"]] = relationship(
        back_populates="review_run", cascade="all, delete-orphan"
    )
    decisions: Mapped[list["ApprovalDecision"]] = relationship(
        back_populates="review_run", cascade="all, delete-orphan"
    )


class AgentEvent(Base):
    """Execution trace event for agent steps and tool calls."""

    __tablename__ = "agent_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("review_runs.run_id", ondelete="CASCADE"), index=True
    )
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    review_run: Mapped[ReviewRun] = relationship(back_populates="events")


class ApprovalDecision(Base):
    """Audit record of a human architect's approval or rejection."""

    __tablename__ = "approval_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("review_runs.run_id", ondelete="CASCADE"), index=True
    )
    finding_id: Mapped[str] = mapped_column(String(64), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    reviewer_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    review_run: Mapped[ReviewRun] = relationship(back_populates="decisions")


def _normalize_database_url(url: str) -> str:
    """Normalize cloud PostgreSQL URLs to SQLAlchemy 2 psycopg dialect."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    raw_url = database_url or get_settings().database_url
    url = _normalize_database_url(raw_url)
    is_sqlite = url.startswith("sqlite")

    if is_sqlite and url != "sqlite:///:memory:":
        sqlite_path = url.replace("sqlite:///", "", 1)
        if sqlite_path and not sqlite_path.startswith(":"):
            Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)

    connect_args = {"check_same_thread": False} if is_sqlite else {}
    target = create_engine(url, connect_args=connect_args, pool_pre_ping=True, future=True)

    if is_sqlite:

        @event.listens_for(target, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return target


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine: Engine | None = None) -> None:
    """Create database tables and apply safe, concurrency-safe additive migrations."""
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)
    existing_cols = {col["name"] for col in inspect(eng).get_columns("review_runs")}
    if "plan_ingestion_summary_json" not in existing_cols:
        try:
            with eng.begin() as conn:
                conn.execute(
                    text("ALTER TABLE review_runs ADD COLUMN plan_ingestion_summary_json TEXT")
                )
        except (OperationalError, ProgrammingError):
            refreshed_cols = {col["name"] for col in inspect(eng).get_columns("review_runs")}
            if "plan_ingestion_summary_json" not in refreshed_cols:
                raise


def check_db_connection(db: Session) -> bool:
    """Verify live database connectivity with a lightweight query."""
    try:
        db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency providing a scoped database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
