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


def test_escalated_conflict_creates_pending_approval_item_and_persists_decision(
    db_session: Session,
) -> None:
    """Even if specialist findings have requires_approval=False and MEDIUM severity,
    an escalated ConflictResolver disagreement must create a pending approval item."""
    from app.models.enums import FindingCategory, Severity
    from app.models.schemas import Finding, SpecialistAgentOutput
    from app.tools.evidence import make_evidence

    class MediumCircAgent:
        name = "circulation_agent"

        def analyze(self, *_: Any) -> SpecialistAgentOutput:
            return SpecialistAgentOutput(
                agent_name=self.name,
                status="completed",
                findings=[
                    Finding(
                        finding_id="circ_med",
                        category=FindingCategory.CIRCULATION,
                        title="Storage joinery tightens corridor",
                        description="Storage wall reduces hallway clearance.",
                        severity=Severity.MEDIUM,
                        confidence=0.8,
                        evidence=[make_evidence("brief", "Max storage vs circulation", True)],
                        assumptions=[],
                        recommendation="Recess storage into room niches.",
                        requires_approval=False,
                    )
                ],
                latency_ms=2,
            )

    class MediumAdjAgent:
        name = "adjacency_agent"

        def analyze(self, *_: Any) -> SpecialistAgentOutput:
            return SpecialistAgentOutput(
                agent_name=self.name,
                status="completed",
                findings=[
                    Finding(
                        finding_id="adj_med",
                        category=FindingCategory.ADJACENCY,
                        title="Kitchen screening partition needed",
                        description="Partial screen narrows adjacent social circulation.",
                        severity=Severity.MEDIUM,
                        confidence=0.8,
                        evidence=[make_evidence("brief", "Kitchen visual connection", True)],
                        assumptions=[],
                        recommendation="Use sliding glazed screen.",
                        requires_approval=False,
                    )
                ],
                latency_ms=2,
            )

    from app.graph.workflow import build_review_workflow

    workflow = build_review_workflow(
        brief_extractor=_offline_extractor(),
        specialists={
            "circulation": MediumCircAgent(),
            "adjacency": MediumAdjAgent(),
        },
    )
    final_state = workflow.invoke(
        {
            "run_id": "rev_conflict_approval",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert len(final_state["agent_disagreements"]) == 1
    assert len(final_state["approval_items"]) == 1
    assert final_state["approval_items"][0].finding_id == "conflict_001"
    assert final_state["approval_items"][0].decision_status.value == "pending"
    assert final_state["status"].value == "awaiting_approval"

    # Also verify full SQLite persistence + accept + duplicate 409 via service layer
    from app.models.schemas import DecisionRequest, ReviewRequest
    from app.models.enums import DecisionStatus
    from app.services.review_service import (
        DuplicateDecisionError,
        create_review_run,
        get_review_run,
        record_approval_decision,
        run_full_review_workflow,
    )
    import pytest

    created = create_review_run(
        db_session,
        ReviewRequest(brief=CHALLENGE_BRIEF, constraints=CHALLENGE_CONSTRAINTS),
        extractor=_offline_extractor(),
    )
    full = run_full_review_workflow(
        db_session,
        created.run_id,
        extractor=_offline_extractor(),
        specialists={"circulation": MediumCircAgent(), "adjacency": MediumAdjAgent()},
    )
    assert any(a.finding_id == "conflict_001" for a in full.approval_items)
    # Brief contradictions (from brief) are distinct from inter-agent disagreements
    assert len(full.contradictions) >= 3
    assert len(full.agent_disagreements) == 1

    dec = record_approval_decision(
        db_session,
        created.run_id,
        DecisionRequest(
            finding_id="conflict_001",
            decision=DecisionStatus.ACCEPTED,
            reviewer_note="Resolve via niche joinery.",
        ),
    )
    assert dec.decision_status == DecisionStatus.ACCEPTED

    fetched = get_review_run(db_session, created.run_id)
    conflict_item = [a for a in fetched.approval_items if a.finding_id == "conflict_001"][0]
    assert conflict_item.decision_status == DecisionStatus.ACCEPTED

    with pytest.raises(DuplicateDecisionError):
        record_approval_decision(
            db_session,
            created.run_id,
            DecisionRequest(finding_id="conflict_001", decision=DecisionStatus.REJECTED),
        )


def test_latency_measurement_captures_actual_duration_with_controlled_delay() -> None:
    import time
    from app.graph.workflow import build_review_workflow
    from app.models.enums import FindingCategory, Severity
    from app.models.schemas import Finding, SpecialistAgentOutput
    from app.tools.evidence import make_evidence

    class DelayedPrivacyAgent:
        name = "privacy_agent"

        def analyze(self, *_: Any) -> SpecialistAgentOutput:
            t0 = time.perf_counter()
            time.sleep(0.025)
            return SpecialistAgentOutput(
                agent_name=self.name,
                status="completed",
                findings=[
                    Finding(
                        finding_id="priv_delay_test",
                        category=FindingCategory.PRIVACY,
                        title="Delayed privacy check",
                        description="Simulated 25ms privacy analysis.",
                        severity=Severity.LOW,
                        confidence=0.8,
                        evidence=[make_evidence("test", "Controlled delay", True)],
                        assumptions=[],
                        recommendation="No action required.",
                        requires_approval=False,
                    )
                ],
                latency_ms=max(1, int((time.perf_counter() - t0) * 1000)),
            )

    workflow = build_review_workflow(
        brief_extractor=_offline_extractor(),
        specialists={"privacy": DelayedPrivacyAgent()},
    )
    state = workflow.invoke(
        {
            "run_id": "rev_latency_test",
            "brief": "Evaluate residential apartment privacy.",
            "constraints": [],
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    priv_events = [e for e in state["events"] if e["agent_name"] == "privacy_agent"]
    assert len(priv_events) == 1
    assert priv_events[0]["latency_ms"] >= 20


def test_deduplication_removes_overlapping_uncertainties_and_questions_while_preserving_distinct() -> None:
    from types import SimpleNamespace
    from tests.test_brief_extractor import _make_extractor_with_handler, _challenge_gemini_json

    payload = json.loads(_challenge_gemini_json())
    payload["missing_information"] = [
        {
            "topic": "North Direction and Site Context",
            "category": "site_context",
            "status": "UNKNOWN",
            "description": "True north orientation and surrounding site context are not provided.",
            "impact": "Cannot verify daylight.",
            "source": "Known constraints",
            "confidence": 0.9,
        },
        {
            "topic": "Kitchen Window Acoustic Glazing",
            "category": "acoustics",
            "status": "UNKNOWN",
            "description": "Acoustic glazing specification for the kitchen window is not specified.",
            "impact": "Affects street noise attenuation.",
            "source": "Client brief",
            "confidence": 0.85,
        },
        {
            "topic": "Bathroom Count and Details",
            "category": "program",
            "status": "UNKNOWN",
            "description": "Number of bathrooms and ensuite requirements are not specified.",
            "impact": "Affects plumbing stack and bedroom privacy.",
            "source": "Client brief",
            "confidence": 0.9,
        },
    ]
    payload["clarification_questions"] = [
        {
            "priority": "high",
            "question": "Is the 8-seat dining requirement expected to be a permanent large table or an extendable table?",
            "rationale": "Impacts living room openness.",
            "related_to": "Furniture",
            "blocks_high_confidence_analysis": True,
        },
        {
            "priority": "high",
            "question": "Can the true north orientation of the building be confirmed?",
            "rationale": "Required for solar analysis.",
            "related_to": "Orientation",
            "blocks_high_confidence_analysis": True,
        },
        {
            "priority": "medium",
            "question": "How many bathrooms are required, and should any be ensuite to the primary bedroom?",
            "rationale": "Required for plumbing and privacy zoning.",
            "related_to": "Bathrooms",
            "blocks_high_confidence_analysis": False,
        },
        {
            "priority": "medium",
            "question": "What acoustic glazing specification is required for the kitchen window?",
            "rationale": "Determines external noise control.",
            "related_to": "Windows",
            "blocks_high_confidence_analysis": False,
        },
        {
            "priority": "medium",
            "question": "Are bicycle, pram and luggage storage facilities required?",
            "rationale": "Determines utility storage allocation.",
            "related_to": "Storage",
            "blocks_high_confidence_analysis": False,
        },
        {
            "priority": "medium",
            "question": "Do both work-from-home partners need separate acoustic study desks?",
            "rationale": "Determines dual-workstation acoustic zoning.",
            "related_to": "Workspace",
            "blocks_high_confidence_analysis": False,
        },
        {
            "priority": "low",
            "question": "Should the dining table be positioned near the kitchen pass-through for serving space?",
            "rationale": "Clarifies serving ergonomics and table placement between kitchen and dining.",
            "related_to": "Dining adjacency",
            "blocks_high_confidence_analysis": False,
        },
        {
            "priority": "low",
            "question": "What pedestrian circulation clearance is desired around the dining table?",
            "rationale": "Clarifies movement space around dining furniture.",
            "related_to": "Dining circulation",
            "blocks_high_confidence_analysis": False,
        },
    ]

    extractor = _make_extractor_with_handler(
        lambda **_: SimpleNamespace(text=json.dumps(payload))
    )
    result = extractor.extract(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    sb = result.structured_brief

    unc_topics = [u.topic for u in sb.missing_information]
    assert "North Direction and Site Context" not in unc_topics
    assert "Kitchen Window Acoustic Glazing" in unc_topics
    assert "Bathroom Count and Details" in unc_topics

    q_texts = [q.question for q in sb.clarification_questions]
    assert len(sb.clarification_questions) == 12
    dining_qs = [q for q in q_texts if "8-seat" in q.lower() or "eight-seat" in q.lower()]
    assert len(dining_qs) == 1
    north_qs = [q for q in q_texts if "true north" in q.lower()]
    assert len(north_qs) == 1
    assert any("bathrooms" in q.lower() for q in q_texts)
    assert any("acoustic glazing specification" in q.lower() for q in q_texts)
    assert any("bicycle, pram and luggage storage" in q.lower() for q in q_texts)
    assert any("separate acoustic study desks" in q.lower() for q in q_texts)
    assert any("serving space" in q.lower() for q in q_texts)
    assert any("circulation clearance" in q.lower() for q in q_texts)


def test_unverifiable_brief_only_run_does_not_create_false_conflicts_or_approvals(
    db_session: Session,
) -> None:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_brief_extractor] = _offline_extractor

    with TestClient(app) as api_client:
        resp = api_client.post(
            "/v1/reviews",
            json={
                "brief": CHALLENGE_BRIEF,
                "constraints": CHALLENGE_CONSTRAINTS,
                "run_full_review": True,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        # Without geometry, only unverifiable/missing-data findings exist -> no false conflicts or approvals
        assert body["agent_disagreements"] == []
        assert body["approval_items"] == []
        assert body["status"] == "completed"
        # All executed events must have non-negative measured latency (completed stages >= 1ms)
        for ev in body["execution_events"]:
            if ev["event_type"] not in ("specialist_skipped", "extraction_degraded"):
                assert ev["latency_ms"] is not None and ev["latency_ms"] >= 1

    app.dependency_overrides.clear()


def test_unknown_vs_assumed_epistemic_normalization() -> None:
    from types import SimpleNamespace
    from app.models.enums import EpistemicStatus
    from tests.test_brief_extractor import _make_extractor_with_handler, _challenge_gemini_json

    payload = json.loads(_challenge_gemini_json())
    # Simulate Gemini marking explicit 92 sq m as ASSUMED and missing north as ASSUMED
    payload["area_sqm"]["status"] = "ASSUMED"
    payload["missing_information"] = [
        {
            "topic": "Missing site setback",
            "category": "site_context",
            "status": "ASSUMED",
            "description": "Site setback distance is missing and not supplied.",
            "impact": "Cannot verify boundary clearance.",
            "source": "Not supplied",
            "confidence": 0.9,
        }
    ]
    extractor = _make_extractor_with_handler(
        lambda **_: SimpleNamespace(text=json.dumps(payload))
    )
    result = extractor.extract(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)
    sb = result.structured_brief
    assert sb.area_sqm is not None
    assert sb.area_sqm.status == EpistemicStatus.VERIFIED
    assert sb.area_sqm.is_approximate is True
    missing_setback = [u for u in sb.missing_information if "setback" in u.topic.lower()][0]
    assert missing_setback.status == EpistemicStatus.UNKNOWN


def test_plan_ingestion_summary_persists_from_post_upload_to_get_with_rejected_warnings(
    db_session: Session, monkeypatch: Any
) -> None:
    from types import SimpleNamespace
    import cv2
    import numpy as np
    import app.tools.plan_parser as plan_parser_mod

    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    vision_payload = {
        "rooms": [
            {"label": "Bathroom 1", "bbox_1000": [50, 50, 400, 400], "has_window_visible": True, "is_private": True},
            {"label": "Dining Area", "bbox_1000": [50, 500, 400, 900], "has_window_visible": False, "is_private": False},
        ],
        "connections": [
            {
                "room_a_label": "Bathroom 1",
                "room_b_label": "Dining Area",
                "kind": "door",
                "door_arc_visible": False,
                "evidence_description": "No visible door arc.",
                "confidence": 0.9,
                "is_ambiguous": True,
                "opening_bbox_1000": [150, 400, 250, 500],
            }
        ],
        "north_arrow_detected": True,
        "north_direction_text": "N",
        "scale_bar_detected": True,
        "scale_text": "1:100",
    }

    class _FakeModels:
        def generate_content(self, **_: Any) -> Any:
            return SimpleNamespace(text=json.dumps(vision_payload))

    fake_inspector = plan_parser_mod.GeminiRasterInspector(
        settings=Settings(gemini_api_key="test-key", _env_file=None),
        client=SimpleNamespace(models=_FakeModels()),
    )
    monkeypatch.setattr(
        plan_parser_mod,
        "GeminiRasterInspector",
        lambda *args, **kwargs: fake_inspector,
    )

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_brief_extractor] = _offline_extractor

    with TestClient(app) as api_client:
        post_resp = api_client.post(
            "/v1/reviews/upload",
            data={
                "brief": CHALLENGE_BRIEF,
                "constraints_json": json.dumps(CHALLENGE_CONSTRAINTS),
            },
            files={"plan_file": ("plan.png", buf.tobytes(), "image/png")},
        )
        assert post_resp.status_code == 201
        post_body = post_resp.json()
        run_id = post_body["run_id"]
        post_summary = post_body["plan_ingestion_summary"]
        assert post_summary is not None
        assert any("Bathroom 1 <-> Dining Area" in w for w in post_summary["warnings"])

        get_resp = api_client.get(f"/v1/reviews/{run_id}")
        assert get_resp.status_code == 200
        get_body = get_resp.json()
        assert get_body["plan_ingestion_summary"] == post_summary

    app.dependency_overrides.clear()


def test_legacy_review_run_without_plan_ingestion_summary_returns_null_and_migrates(
    tmp_path: Path,
) -> None:
    from sqlalchemy import text
    from app.models.db import init_db

    db_path = tmp_path / "legacy.db"
    legacy_engine = create_engine(
        f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, future=True
    )
    # Create legacy schema lacking plan_ingestion_summary_json
    with legacy_engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE review_runs (
                    run_id VARCHAR(64) PRIMARY KEY,
                    brief TEXT NOT NULL,
                    constraints_json TEXT NOT NULL DEFAULT '[]',
                    structured_plan_json TEXT,
                    plan_file_path VARCHAR(512),
                    status VARCHAR(32) NOT NULL DEFAULT 'pending',
                    structured_brief_json TEXT,
                    missing_information_json TEXT NOT NULL DEFAULT '[]',
                    contradictions_json TEXT NOT NULL DEFAULT '[]',
                    specialist_findings_json TEXT NOT NULL DEFAULT '[]',
                    agent_disagreements_json TEXT NOT NULL DEFAULT '[]',
                    synthesis_json TEXT,
                    approval_items_json TEXT NOT NULL DEFAULT '[]',
                    errors_json TEXT NOT NULL DEFAULT '[]',
                    created_at DATETIME,
                    updated_at DATETIME
                )
                """
            )
        )
        conn.execute(
            text(
                "INSERT INTO review_runs (run_id, brief, status) VALUES ('rev_legacy_001', 'Legacy residential brief for testing.', 'completed')"
            )
        )

    # init_db must safely add plan_ingestion_summary_json without failing or losing data
    init_db(legacy_engine)
    SessionLegacy = sessionmaker(bind=legacy_engine, expire_on_commit=False)

    app = create_app()
    app.dependency_overrides[get_db] = lambda: SessionLegacy()
    with TestClient(app) as api_client:
        resp = api_client.get("/v1/reviews/rev_legacy_001")
        assert resp.status_code == 200
        body = resp.json()
        assert body["run_id"] == "rev_legacy_001"
        assert body["plan_ingestion_summary"] is None

    app.dependency_overrides.clear()
    legacy_engine.dispose()


def test_init_db_handles_concurrent_duplicate_column_race(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import app.models.db as db_mod
    from sqlalchemy import inspect as sa_inspect

    db_path = tmp_path / "race.db"
    race_engine = create_engine(
        f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, future=True
    )
    Base.metadata.create_all(bind=race_engine)

    # First inspect call omits plan_ingestion_summary_json to simulate stale pre-ALTER read,
    # while the real table already has the column (added by a concurrent worker).
    calls = {"n": 0}

    class _StaleInspector:
        def __init__(self, real_inspector: Any) -> None:
            self._real = real_inspector

        def get_columns(self, table_name: str) -> list[dict[str, Any]]:
            calls["n"] += 1
            cols = self._real.get_columns(table_name)
            if calls["n"] == 1:
                return [c for c in cols if c["name"] != "plan_ingestion_summary_json"]
            return cols

    monkeypatch.setattr(db_mod, "inspect", lambda eng: _StaleInspector(sa_inspect(eng)))
    # Must succeed without raising duplicate column error
    db_mod.init_db(race_engine)
    assert calls["n"] == 2
    race_engine.dispose()


def test_init_db_reraises_genuine_migration_failure_when_column_still_absent(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import pytest
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError
    import app.models.db as db_mod

    db_path = tmp_path / "fail_mig.db"
    fail_engine = create_engine(
        f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, future=True
    )
    with fail_engine.begin() as conn:
        conn.execute(text("CREATE TABLE review_runs (run_id VARCHAR(64) PRIMARY KEY, brief TEXT NOT NULL)"))

    real_begin = fail_engine.begin

    class _WrappedConn:
        def __init__(self, real_ctx: Any) -> None:
            self._real_ctx = real_ctx
            self._conn: Any = None

        def __enter__(self) -> "_WrappedConn":
            self._conn = self._real_ctx.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._real_ctx.__exit__(*args)

        def execute(self, stmt: Any, *args: Any, **kwargs: Any) -> Any:
            if "ALTER TABLE" in str(stmt):
                raise OperationalError("ALTER TABLE", {}, Exception("permission denied"))
            return self._conn.execute(stmt, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._conn, name)

    monkeypatch.setattr(fail_engine, "begin", lambda: _WrappedConn(real_begin()))
    with pytest.raises(OperationalError, match="permission denied"):
        db_mod.init_db(fail_engine)

    fail_engine.dispose()
