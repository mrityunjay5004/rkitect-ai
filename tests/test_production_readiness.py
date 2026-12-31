"""Milestone 4 tests: production readiness, observability, approval lifecycle, and failure recovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

import app.api.reviews as reviews_api
from app.agents.brief_extractor import SYSTEM_PROMPT, BriefExtractor, GeminiBriefClient
from app.api.reviews import get_brief_extractor
from app.config import Settings
from app.main import create_app
from app.models.db import Base, _normalize_database_url, get_db
from tests.test_brief_extractor import CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS

FIXTURE_PATH = Path("sample_data/compact_two_bed_apartment.json")


def _offline_extractor() -> BriefExtractor:
    return BriefExtractor(
        gemini_client=GeminiBriefClient(settings=Settings(gemini_api_key=None, _env_file=None))
    )


def test_openapi_and_swagger_docs_available(client: TestClient) -> None:
    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200

    schema_resp = client.get("/openapi.json")
    assert schema_resp.status_code == 200
    paths = schema_resp.json()["paths"]
    for expected in (
        "/health",
        "/v1/reviews",
        "/v1/reviews/upload",
        "/v1/reviews/{run_id}",
        "/v1/reviews/{run_id}/brief",
        "/v1/reviews/{run_id}/run",
        "/v1/reviews/{run_id}/decisions",
    ):
        assert expected in paths


def test_postgres_url_normalization() -> None:
    assert _normalize_database_url("postgres://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    assert (
        _normalize_database_url("postgresql://u:p@h:5432/db")
        == "postgresql+psycopg://u:p@h:5432/db"
    )
    assert _normalize_database_url("sqlite:///./rkitect_ai.db") == "sqlite:///./rkitect_ai.db"


def test_human_approval_lifecycle_duplicate_invalid_and_restart_persistence(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "restart_persist.db"
    db_url = f"sqlite:///{db_path}"
    geo_dict = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    # Boot App Instance #1
    engine_1 = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine_1)
    Session1 = sessionmaker(bind=engine_1, expire_on_commit=False)

    app_1 = create_app()
    app_1.dependency_overrides[get_db] = lambda: Session1()
    app_1.dependency_overrides[get_brief_extractor] = _offline_extractor

    with TestClient(app_1) as client_1:
        create_resp = client_1.post(
            "/v1/reviews",
            json={
                "brief": CHALLENGE_BRIEF,
                "constraints": CHALLENGE_CONSTRAINTS,
                "apartment_geometry": geo_dict,
                "run_full_review": True,
            },
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        run_id = created["run_id"]
        approvals = created["approval_items"]
        assert len(approvals) >= 2
        assert all(item["decision_status"] == "pending" for item in approvals)

        first_id = approvals[0]["finding_id"]
        second_id = approvals[1]["finding_id"]

        # Accept first recommendation
        accept_resp = client_1.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": first_id, "decision": "accepted", "reviewer_note": "Approved"},
        )
        assert accept_resp.status_code == 200
        assert accept_resp.json()["decision_status"] == "accepted"

        # Reject second recommendation
        reject_resp = client_1.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": second_id, "decision": "rejected", "reviewer_note": "Deferred"},
        )
        assert reject_resp.status_code == 200
        assert reject_resp.json()["decision_status"] == "rejected"

        # Duplicate decision -> 409 Conflict
        dup_resp = client_1.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": first_id, "decision": "rejected"},
        )
        assert dup_resp.status_code == 409

        # Invalid decision value -> 422
        invalid_resp = client_1.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": first_id, "decision": "auto_accept"},
        )
        assert invalid_resp.status_code == 422

        # Unknown finding_id -> 404
        missing_resp = client_1.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "nonexistent_finding", "decision": "accepted"},
        )
        assert missing_resp.status_code == 404

    engine_1.dispose()

    # Boot App Instance #2 (simulates full server restart)
    engine_2 = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    Session2 = sessionmaker(bind=engine_2, expire_on_commit=False)
    app_2 = create_app()
    app_2.dependency_overrides[get_db] = lambda: Session2()
    app_2.dependency_overrides[get_brief_extractor] = _offline_extractor

    with TestClient(app_2) as client_2:
        fetched = client_2.get(f"/v1/reviews/{run_id}")
        assert fetched.status_code == 200
        body = fetched.json()
        by_id = {item["finding_id"]: item["decision_status"] for item in body["approval_items"]}
        assert by_id[first_id] == "accepted"
        assert by_id[second_id] == "rejected"
        # Execution events hydrated for observability
        assert len(body["execution_events"]) >= 6
        assert "planner" in body["agent_execution_statuses"]

    engine_2.dispose()


def test_unreadable_plan_and_gemini_failure_preserve_state_and_api_health(
    db_session: Session,
) -> None:
    class _FailingModels:
        def generate_content(self, **_: Any) -> Any:
            raise genai_errors.APIError(503, {"error": {"message": "Service unavailable"}}, None)

    class _FailingClient:
        models = _FailingModels()

    failing_extractor = BriefExtractor(
        gemini_client=GeminiBriefClient(
            settings=Settings(
                gemini_api_key="super-secret-prod-key",
                gemini_max_retries=0,
                _env_file=None,
            ),
            client=_FailingClient(),
            sleep_fn=lambda _: None,
        )
    )

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_brief_extractor] = lambda: failing_extractor

    with TestClient(app) as api_client:
        resp = api_client.post(
            "/v1/reviews/upload",
            data={
                "brief": CHALLENGE_BRIEF,
                "constraints_json": json.dumps(CHALLENGE_CONSTRAINTS),
            },
            files={"plan_file": ("corrupt.pdf", b"%PDF-1.4\nGARBAGE_BYTES", "application/pdf")},
        )
        assert resp.status_code == 201
        body = resp.json()
        error_codes = {e["code"] for e in body["errors"]}
        assert "gemini_api_error" in error_codes
        assert "unreadable_pdf" in error_codes

        # Secrets & prompts must never leak
        serialized = json.dumps(body)
        assert "super-secret-prod-key" not in serialized
        assert SYSTEM_PROMPT not in serialized

        # Persisted state & health remain operational
        get_resp = api_client.get(f"/v1/reviews/{body['run_id']}")
        assert get_resp.status_code == 200
        health_resp = api_client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

    app.dependency_overrides.clear()


def test_oversized_upload_returns_413(
    db_session: Session, monkeypatch: Any
) -> None:
    monkeypatch.setattr(reviews_api, "MAX_PLAN_FILE_BYTES", 64)
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_brief_extractor] = _offline_extractor

    with TestClient(app) as api_client:
        resp = api_client.post(
            "/v1/reviews/upload",
            data={"brief": CHALLENGE_BRIEF, "constraints_json": "[]"},
            files={"plan_file": ("huge.json", b"{" + b" " * 200 + b"}", "application/json")},
        )
        assert resp.status_code == 413

    app.dependency_overrides.clear()
