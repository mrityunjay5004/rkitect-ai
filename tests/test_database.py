"""Tests for SQLite persistence and database connectivity."""

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.models.db import Base, ReviewRun, check_db_connection
from app.models.enums import ReviewStatus


def test_database_connectivity(db_session: Session) -> None:
    assert check_db_connection(db_session) is True


def test_review_persists_across_sessions(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionFactory = sessionmaker(bind=engine, expire_on_commit=False)

    with SessionFactory() as session_1:
        session_1.add(
            ReviewRun(
                run_id="rev_persist01",
                brief="Compact two-bedroom apartment for a couple working from home.",
                constraints_json='["92 sq m", "No north direction supplied"]',
                status=ReviewStatus.PENDING.value,
            )
        )
        session_1.commit()

    with SessionFactory() as session_2:
        loaded = session_2.get(ReviewRun, "rev_persist01")
        assert loaded is not None
        assert loaded.status == ReviewStatus.PENDING.value
        assert "Compact two-bedroom" in loaded.brief

    engine.dispose()


def test_create_and_retrieve_review_via_api(client: TestClient) -> None:
    create_resp = client.post(
        "/v1/reviews",
        json={
            "brief": "Design a compact two-bedroom apartment for a couple who work from home.",
            "constraints": ["Apartment area: approximately 92 sq m"],
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    run_id = created["run_id"]
    assert created["status"] == "pending"

    get_resp = client.get(f"/v1/reviews/{run_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["run_id"] == run_id
