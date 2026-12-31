"""Pytest fixtures providing isolated SQLite database and FastAPI TestClient."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.agents.brief_extractor import BriefExtractor, GeminiBriefClient
from app.api.reviews import get_brief_extractor
from app.config import Settings
from app.main import create_app
from app.models.db import Base, get_db


@pytest.fixture()
def db_session(tmp_path: Path) -> Generator[Session, None, None]:
    """Create a fresh file-backed SQLite database per test."""
    db_path = tmp_path / "test_rkitect.db"
    test_engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()


@pytest.fixture()
def offline_extractor() -> BriefExtractor:
    """BriefExtractor configured with no API key so default tests never hit network."""
    settings = Settings(gemini_api_key=None, _env_file=None)
    return BriefExtractor(gemini_client=GeminiBriefClient(settings=settings))


@pytest.fixture()
def client(
    db_session: Session, offline_extractor: BriefExtractor
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the isolated test database."""
    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_brief_extractor] = lambda: offline_extractor
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
