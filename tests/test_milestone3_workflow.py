"""Automated tests for Milestone 3: Plan Ingestion, Geometry, Specialists, and LangGraph."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import pymupdf as fitz
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.adjacency_agent import AdjacencyAgent
from app.agents.brief_extractor import BriefExtractor, GeminiBriefClient
from app.agents.circulation_agent import CirculationAgent
from app.agents.clearance_agent import ClearanceAgent
from app.agents.conflict_resolver import ConflictResolver
from app.agents.daylight_agent import DaylightAgent
from app.agents.privacy_agent import PrivacyAgent
from app.api.reviews import get_brief_extractor
from app.config import Settings
from app.graph.workflow import build_review_workflow
from app.main import create_app
from app.models.db import AgentEvent, get_db
from app.models.enums import DecisionStatus, MeasurementSource, ReviewStatus, Severity
from app.models.schemas import (
    ApartmentGeometry,
    FurnitureFootprint,
    OpeningGeometry,
    RoomGeometry,
    ScaleInfo,
    SourcedDimension,
)
from app.tools.geometry import analyze_geometry
from app.tools.plan_parser import parse_plan_file
from tests.test_brief_extractor import CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS

FIXTURE_PATH = Path("sample_data/compact_two_bed_apartment.json")


def _load_sample_geometry() -> ApartmentGeometry:
    raw = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return ApartmentGeometry.model_validate(raw)


def _offline_extractor() -> BriefExtractor:
    return BriefExtractor(
        gemini_client=GeminiBriefClient(settings=Settings(gemini_api_key=None, _env_file=None))
    )


def test_valid_geometry_and_file_ingestion() -> None:
    # 1. Valid JSON geometry fixture
    json_bytes = FIXTURE_PATH.read_bytes()
    res_json = parse_plan_file("compact_two_bed_apartment.json", json_bytes)
    assert res_json.is_readable is True
    assert res_json.file_type == "json"
    assert res_json.geometry is not None
    assert len(res_json.geometry.rooms) == 7

    # 2. Valid PNG image via OpenCV (never invents verified scale)
    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (280, 180), (0, 0, 0), 2)
    ok, png_buf = cv2.imencode(".png", img)
    assert ok
    res_png = parse_plan_file("plan.png", png_buf.tobytes())
    assert res_png.is_readable is True
    assert res_png.image_dimensions == (300, 200)
    assert res_png.scale_verified is False

    # 3. Valid PDF via PyMuPDF
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((50, 50), "Living Room 92 sq m")
    pdf_bytes = doc.tobytes()
    doc.close()
    res_pdf = parse_plan_file("plan.pdf", pdf_bytes)
    assert res_pdf.is_readable is True
    assert res_pdf.page_count == 1
    assert "Living Room" in res_pdf.extracted_text
    assert res_pdf.scale_verified is False


def test_invalid_geometry_rejected() -> None:
    # Self-intersecting bowtie polygon in JSON
    bad_geo = {
        "rooms": [
            {
                "room_id": "bad_room",
                "label": "Broken",
                "polygon": [[0, 0], [4, 4], [4, 0], [0, 4]],
            }
        ]
    }
    res = parse_plan_file("bad.json", json.dumps(bad_geo).encode("utf-8"))
    assert res.is_readable is False
    assert res.error is not None
    assert res.error.code == "invalid_room_polygon"


def test_unreadable_plan_handling() -> None:
    # Corrupt PNG bytes
    corrupt_png = b"\x89PNG\r\n\x1a\nCORRUPT_BYTES"
    res = parse_plan_file("corrupt.png", corrupt_png)
    assert res.is_readable is False
    assert res.error is not None
    assert res.error.code == "unreadable_image"

    # Unsupported extension
    res_ext = parse_plan_file("plan.dwg", b"AC1027")
    assert res_ext.is_readable is False
    assert res_ext.error is not None
    assert res_ext.error.code == "unsupported_file_type"


def test_geometry_intersection_and_furniture_overlap_detection() -> None:
    geo = ApartmentGeometry(
        scale=ScaleInfo(
            scale_ratio="1:50",
            verified=True,
            source_type=MeasurementSource.USER_PROVIDED,
            source="Test verified scale",
            confidence=1.0,
        ),
        rooms=[
            RoomGeometry(
                room_id="living",
                label="Living Room",
                polygon=[(0, 0), (5, 0), (5, 4), (0, 4)],
            ),
            RoomGeometry(
                room_id="dining",
                label="Dining Area",
                polygon=[(5, 0), (8, 0), (8, 4), (5, 4)],
            ),
        ],
        doors_and_openings=[
            OpeningGeometry(
                opening_id="door_1",
                kind="door",
                connects_rooms=["living", "dining"],
                position=(5.0, 2.0),
                swing_polygon=[(4.2, 1.5), (5.0, 1.5), (5.0, 2.3), (4.2, 2.3)],
            )
        ],
        furniture=[
            FurnitureFootprint(
                furniture_id="f1",
                name="Table A",
                room_id="living",
                polygon=[(3.5, 1.0), (4.8, 1.0), (4.8, 2.0), (3.5, 2.0)],
            ),
            FurnitureFootprint(
                furniture_id="f2",
                name="Chair B",
                room_id="living",
                polygon=[(4.0, 1.2), (4.6, 1.2), (4.6, 1.8), (4.0, 1.8)],
            ),
        ],
    )
    analysis = analyze_geometry(geo)
    assert analysis.scale_verified is True
    assert len(analysis.derived_adjacencies) == 1
    assert len(analysis.furniture_overlaps) == 1
    assert abs(analysis.furniture_overlaps[0].overlap_area - 0.36) < 0.01
    assert any(c.overlaps_door_swing for c in analysis.furniture_clearances)


def test_circulation_daylight_privacy_clearance_adjacency_specialists() -> None:
    geo = _load_sample_geometry()
    analysis = analyze_geometry(geo)
    brief = _offline_extractor().build_fallback_brief(CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS)

    circ_out = CirculationAgent().analyze(brief, geo, analysis)
    day_out = DaylightAgent().analyze(brief, geo, analysis)
    priv_out = PrivacyAgent().analyze(brief, geo, analysis)
    clear_out = ClearanceAgent().analyze(brief, geo, analysis)
    adj_out = AdjacencyAgent().analyze(brief, geo, analysis)

    # Circulation detects tight clearances / storage tension; downgraded confidence when scale unverified
    assert circ_out.status == "completed"
    assert len(circ_out.findings) >= 1
    for f in circ_out.findings:
        assert f.evidence or f.assumptions

    # Daylight flags missing north, sills, neighbours, and windowless rooms (bathroom/dining/corridor)
    assert any(f.finding_id == "daylight_unverifiable" for f in day_out.findings)
    assert any(f.finding_id == "daylight_windowless_rooms" for f in day_out.findings)

    # Privacy flags direct door from living_room to primary_bedroom
    assert any("primary bedroom" in f.title.lower() for f in priv_out.findings)

    # Clearance detects tight perimeter clearance around furniture
    assert len(clear_out.findings) >= 1

    # Adjacency flags kitchen visual exposure & primary-kitchen shared wall
    assert any("kitchen" in f.title.lower() for f in adj_out.findings)


def test_specialist_agent_failure_recovery() -> None:
    class BrokenPrivacyAgent:
        name = "privacy_agent"

        def analyze(self, *_: Any) -> Any:
            raise RuntimeError("Simulated specialist crash")

    geo = _load_sample_geometry()
    workflow = build_review_workflow(
        brief_extractor=_offline_extractor(),
        specialists={
            "circulation": CirculationAgent(),
            "daylight": DaylightAgent(),
            "privacy": BrokenPrivacyAgent(),
            "clearance": ClearanceAgent(),
            "adjacency": AdjacencyAgent(),
        },
    )
    final_state = workflow.invoke(
        {
            "run_id": "rev_recovery_test",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "apartment_geometry": geo,
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert final_state["agent_statuses"]["privacy_agent"] == "failed"
    assert final_state["agent_statuses"]["circulation_agent"] == "completed"
    assert any(e.code == "specialist_agent_failed" for e in final_state["errors"])
    assert len(final_state["specialist_findings"]) >= 3


def test_langgraph_workflow_and_conflict_resolution() -> None:
    geo = _load_sample_geometry()
    workflow = build_review_workflow(brief_extractor=_offline_extractor())
    final_state = workflow.invoke(
        {
            "run_id": "rev_graph_test",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "apartment_geometry": geo,
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert final_state["status"] == ReviewStatus.AWAITING_APPROVAL
    assert len(final_state["agent_disagreements"]) >= 1
    assert final_state["synthesis"] is not None
    assert len(final_state["approval_items"]) >= 1
    # No major recommendation auto-accepted
    assert all(
        item.decision_status == DecisionStatus.PENDING for item in final_state["approval_items"]
    )

    # Direct ConflictResolver check
    disagreements, escalations = ConflictResolver().resolve(final_state["specialist_findings"])
    assert len(disagreements) >= 1
    assert len(escalations) >= 1


def test_evidence_grounding_on_all_findings() -> None:
    geo = _load_sample_geometry()
    workflow = build_review_workflow(brief_extractor=_offline_extractor())
    final_state = workflow.invoke(
        {
            "run_id": "rev_grounding_test",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "apartment_geometry": geo,
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    for finding in final_state["specialist_findings"]:
        assert finding.evidence or finding.assumptions
        assert 0.0 <= finding.confidence <= 1.0


def test_end_to_end_api_with_geometry_upload_and_human_approval(db_session: Session) -> None:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_brief_extractor] = _offline_extractor

    with TestClient(app) as api_client:
        # 1. Submit challenge brief + original sample geometry fixture
        geo_dict = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        resp = api_client.post(
            "/v1/reviews",
            json={
                "brief": CHALLENGE_BRIEF,
                "constraints": CHALLENGE_CONSTRAINTS,
                "apartment_geometry": geo_dict,
                "run_full_review": True,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        run_id = body["run_id"]
        assert body["status"] == "awaiting_approval"
        assert len(body["specialist_findings"]) >= 4
        assert len(body["agent_disagreements"]) >= 1
        assert len(body["approval_items"]) >= 1
        assert body["synthesis"] is not None

        # 2. Accept first pending approval item via POST /v1/reviews/{run_id}/decisions
        target_finding_id = body["approval_items"][0]["finding_id"]
        dec_resp = api_client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={
                "finding_id": target_finding_id,
                "decision": "accepted",
                "reviewer_note": "Confirmed by lead architect.",
            },
        )
        assert dec_resp.status_code == 200
        assert dec_resp.json()["decision_status"] == "accepted"

        # 3. Verify persisted state on GET /v1/reviews/{run_id}
        get_resp = api_client.get(f"/v1/reviews/{run_id}")
        assert get_resp.status_code == 200
        persisted = get_resp.json()
        assert persisted["approval_items"][0]["decision_status"] == "accepted"

        # 4. Verify multipart upload with unreadable plan degrades cleanly
        upload_resp = api_client.post(
            "/v1/reviews/upload",
            data={
                "brief": CHALLENGE_BRIEF,
                "constraints_json": json.dumps(CHALLENGE_CONSTRAINTS),
            },
            files={"plan_file": ("broken.png", b"\x89PNG\r\n\x1a\nBAD", "image/png")},
        )
        assert upload_resp.status_code == 201
        upload_body = upload_resp.json()
        assert any(e["code"] == "unreadable_image" for e in upload_body["errors"])

    events = db_session.scalars(select(AgentEvent).where(AgentEvent.run_id == run_id)).all()
    assert len(events) >= 6
    app.dependency_overrides.clear()


def test_planner_selectively_skips_irrelevant_stages_and_synthesis_prioritizes_severity() -> None:
    workflow = build_review_workflow(brief_extractor=_offline_extractor())

    # Brief without geometry and without circulation/furniture/kitchen cues
    minimal_state = workflow.invoke(
        {
            "run_id": "rev_planner_selective",
            "brief": "Evaluate residential apartment daylight and acoustic privacy for two occupants.",
            "constraints": ["North direction is not supplied."],
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert minimal_state["run_plan_validation"] is False
    assert minimal_state["run_geometry_processing"] is False
    assert minimal_state["agent_statuses"]["circulation_agent"] == "skipped"
    assert minimal_state["agent_statuses"]["clearance_agent"] == "skipped"
    assert minimal_state["agent_statuses"]["adjacency_agent"] == "skipped"
    assert minimal_state["agent_statuses"]["daylight_agent"] == "completed"

    # Full fixture run verifies synthesis next_actions are ordered highest severity first
    geo = _load_sample_geometry()
    full_state = workflow.invoke(
        {
            "run_id": "rev_synthesis_priority",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "apartment_geometry": geo,
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    next_actions = full_state["synthesis"].next_actions
    assert len(next_actions) >= 1
    assert next_actions[0].startswith("[HIGH]")

    # Verify complete agentic execution trace events
    event_types = {ev["event_type"] for ev in minimal_state["events"]}
    assert "plan_selected" in event_types
    assert "specialist_skipped" in event_types
    assert "synthesis_completed" in event_types
    assert "approval_queue_completed" in event_types

    # Constraints-driven cue selects clearance even when brief text omits furniture
    constraint_state = workflow.invoke(
        {
            "run_id": "rev_constraint_cue",
            "brief": "Evaluate residential apartment daylight and acoustic privacy for two occupants.",
            "constraints": ["Client requests an eight-seat dining table."],
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert "clearance" in constraint_state["selected_specialists"]
    assert constraint_state["agent_statuses"]["clearance_agent"] in ("completed", "degraded")


def test_specialist_timeout_isolated_and_logged_in_trace() -> None:
    class TimeoutClearanceAgent:
        name = "clearance_agent"

        def analyze(self, *_: Any) -> Any:
            raise TimeoutError("Simulated specialist timeout")

    geo = _load_sample_geometry()
    workflow = build_review_workflow(
        brief_extractor=_offline_extractor(),
        specialists={
            "circulation": CirculationAgent(),
            "daylight": DaylightAgent(),
            "privacy": PrivacyAgent(),
            "clearance": TimeoutClearanceAgent(),
            "adjacency": AdjacencyAgent(),
        },
    )
    final_state = workflow.invoke(
        {
            "run_id": "rev_timeout_isolation",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "apartment_geometry": geo,
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert final_state["agent_statuses"]["clearance_agent"] == "failed"
    assert final_state["agent_statuses"]["circulation_agent"] == "completed"
    assert any(ev["event_type"] == "specialist_failed" for ev in final_state["events"])
    assert any("TimeoutError" in e.message for e in final_state["errors"])
    assert final_state["synthesis"] is not None

