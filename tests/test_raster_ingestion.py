"""Regression tests for raster (PNG/JPG) floor-plan ingestion and grounding."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from app.agents.brief_extractor import BriefExtractor, GeminiBriefClient
from app.config import Settings
from app.graph.workflow import build_review_workflow
from app.models.enums import MeasurementSource, Severity
from app.models.schemas import ApartmentGeometry, RoomGeometry, ScaleInfo
from app.tools.geometry import analyze_geometry
from app.tools.plan_parser import (
    GeminiRasterInspector,
    _deduplicate_regions,
    parse_plan_file,
)
from app.tools.validators import validate_apartment_geometry
from tests.test_brief_extractor import CHALLENGE_BRIEF, CHALLENGE_CONSTRAINTS

UPLOADED_SAMPLE_IMAGE = Path(
    r"C:\Users\mrity\.gemini\antigravity\brain\1c6a8970-c0a0-472a-bb7a-70088993b895\.user_uploaded\media_1798718748755_501f2b53.jpg"
)


def _offline_extractor() -> BriefExtractor:
    return BriefExtractor(
        gemini_client=GeminiBriefClient(settings=Settings(gemini_api_key=None, _env_file=None))
    )


def _disabled_raster_inspector() -> GeminiRasterInspector:
    return GeminiRasterInspector(settings=Settings(gemini_api_key=None, _env_file=None))


def _make_mock_raster_inspector(payload: dict[str, Any]) -> GeminiRasterInspector:
    class _FakeModels:
        def generate_content(self, **_: Any) -> Any:
            return SimpleNamespace(text=json.dumps(payload))

    class _FakeClient:
        models = _FakeModels()

    return GeminiRasterInspector(
        settings=Settings(gemini_api_key="test-key", _env_file=None),
        client=_FakeClient(),
    )


def test_uploaded_sample_floor_plan_image_extracts_candidate_rooms_without_verifying_scale() -> None:
    if not UPLOADED_SAMPLE_IMAGE.exists():
        pytest.skip("Uploaded sample floor-plan image not present on disk.")

    image_bytes = UPLOADED_SAMPLE_IMAGE.read_bytes()
    mock_vision_payload = {
        "rooms": [
            {"label": "Primary Bedroom", "bbox_1000": [80, 20, 520, 270], "has_window_visible": True, "is_private": True},
            {"label": "Living Area", "bbox_1000": [80, 270, 540, 560], "has_window_visible": True, "is_private": False},
            {"label": "Kitchen", "bbox_1000": [80, 560, 460, 790], "has_window_visible": True, "is_private": False},
            {"label": "Dining Area", "bbox_1000": [540, 270, 820, 560], "has_window_visible": False, "is_private": False},
            {"label": "Bedroom 2 / Study", "bbox_1000": [460, 560, 820, 790], "has_window_visible": True, "is_private": True},
            {"label": "Bathroom 1", "bbox_1000": [520, 20, 820, 220], "has_window_visible": True, "is_private": True},
            {"label": "Bathroom 2", "bbox_1000": [680, 520, 820, 650], "has_window_visible": True, "is_private": True},
            {"label": "Balcony", "bbox_1000": [10, 270, 80, 560], "has_window_visible": True, "is_private": False},
        ],
        "connections": [
            {
                "room_a_label": "Primary Bedroom",
                "room_b_label": "Living Area",
                "kind": "door",
                "door_arc_visible": True,
                "evidence_description": "Quarter-circle door swing arc drawn on right wall of Primary Bedroom.",
                "confidence": 0.9,
                "is_ambiguous": False,
                "opening_bbox_1000": [380, 220, 490, 290],
            },
            {
                "room_a_label": "Living Area",
                "room_b_label": "Dining Area",
                "kind": "opening",
                "door_arc_visible": False,
                "evidence_description": "Open gap between living and dining floor zones.",
                "confidence": 0.85,
                "is_ambiguous": False,
                "opening_bbox_1000": [520, 270, 560, 560],
            },
            {
                "room_a_label": "Kitchen",
                "room_b_label": "Dining Area",
                "kind": "opening",
                "door_arc_visible": False,
                "evidence_description": "Unwalled pass-through opening below kitchen counter.",
                "confidence": 0.8,
                "is_ambiguous": False,
                "opening_bbox_1000": [440, 560, 500, 680],
            },
        ],
        "north_arrow_detected": True,
        "north_direction_text": "N (up)",
        "scale_bar_detected": True,
        "scale_text": "Scale: 1:100",
    }
    inspector = _make_mock_raster_inspector(mock_vision_payload)

    res = parse_plan_file("sample_plan.jpg", image_bytes, raster_inspector=inspector)
    assert res.is_readable is True
    assert res.is_degraded is False
    assert res.vision_status == "ok"
    assert res.image_dimensions is not None
    assert res.candidate_regions_count >= 1
    assert res.north_arrow_detected is True
    assert res.scale_bar_detected is True
    assert res.detected_scale_text == "Scale: 1:100"
    assert res.scale_verified is False
    assert res.geometry is not None
    assert res.geometry.units == "px"
    assert res.geometry.scale.verified is False
    assert res.geometry.scale.source_type == MeasurementSource.VISUALLY_INFERRED
    assert res.geometry.north_source_type == MeasurementSource.VISUALLY_INFERRED
    assert len(res.geometry.rooms) == 8
    assert all(r.area_sqm is None for r in res.geometry.rooms)
    # Never fabricate placeholder (0, 0) or centroid coordinates for openings/windows
    assert all(w.position is None for w in res.geometry.windows)
    assert all(o.position is None for o in res.geometry.doors_and_openings)

    # Run full workflow with this raster plan
    workflow = build_review_workflow(
        brief_extractor=_offline_extractor(),
        raster_inspector=inspector,
    )
    final_state = workflow.invoke(
        {
            "run_id": "rev_raster_sample",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "plan_file_name": "sample_plan.jpg",
            "plan_file_bytes": image_bytes,
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert final_state["run_geometry_processing"] is True
    assert final_state["agent_statuses"]["plan_validation"] == "completed"
    assert final_state["agent_statuses"]["geometry_processing"] == "completed"

    # Raster-inferred findings must never claim verified=True, HIGH severity, or requires_approval=True
    raster_checked_ids = (
        "priv_direct_",
        "adj_kitchen_",
        "adj_primary_",
        "circ_disconnected",
        "daylight_windowless_rooms",
    )
    for finding in final_state["specialist_findings"]:
        if finding.finding_id.startswith(raster_checked_ids):
            assert finding.severity not in (Severity.HIGH, Severity.CRITICAL)
            assert finding.requires_approval is False
            assert finding.confidence <= 0.45
            assert all(ev.verified is False for ev in finding.evidence)

    # Privacy must NOT emit priv_direct_* from unverified raster openings; emits one INFO observation
    finding_ids = [f.finding_id for f in final_state["specialist_findings"]]
    assert not any(fid.startswith("priv_direct_") for fid in finding_ids)
    assert "priv_raster_candidates" in finding_ids
    priv_info = [f for f in final_state["specialist_findings"] if f.finding_id == "priv_raster_candidates"][0]
    assert priv_info.severity == Severity.INFO
    assert priv_info.requires_approval is False
    assert all(ev.verified is False for ev in priv_info.evidence)

    # Adjacency must emit only unverified informational observation on raster input
    assert "adj_raster_unverified" in finding_ids
    assert not any(fid.startswith("adj_kitchen_") for fid in finding_ids)
    # Daylight still flags unverified orientation/sill/neighbour data
    assert any(f.finding_id == "daylight_unverifiable" for f in final_state["specialist_findings"])


def test_ambiguous_or_ungrounded_connections_rejected_even_with_high_confidence() -> None:
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    inspector = _make_mock_raster_inspector(
        {
            "rooms": [
                {"label": "Primary Bedroom", "bbox_1000": [80, 20, 520, 270]},
                {"label": "Bathroom 1", "bbox_1000": [520, 20, 820, 220]},
                {"label": "Living Area", "bbox_1000": [80, 270, 540, 560]},
                {"label": "Bathroom 2", "bbox_1000": [680, 520, 820, 650]},
            ],
            "connections": [
                {
                    # Ambiguous even with high self-reported confidence
                    "room_a_label": "Primary Bedroom",
                    "room_b_label": "Bathroom 1",
                    "kind": "door",
                    "door_arc_visible": True,
                    "evidence_description": "Wall near Bathroom 1 top edge.",
                    "confidence": 0.99,
                    "is_ambiguous": True,
                    "opening_bbox_1000": [500, 100, 540, 180],
                },
                {
                    # No visible door arc even with confidence=0.99
                    "room_a_label": "Living Area",
                    "room_b_label": "Bathroom 2",
                    "kind": "door",
                    "door_arc_visible": False,
                    "evidence_description": "Adjacent zone near Bathroom 2.",
                    "confidence": 0.99,
                    "is_ambiguous": False,
                    "opening_bbox_1000": [540, 500, 680, 540],
                },
                {
                    # Missing opening_bbox_1000
                    "room_a_label": "Primary Bedroom",
                    "room_b_label": "Living Area",
                    "kind": "door",
                    "door_arc_visible": True,
                    "evidence_description": "Door arc seen on right wall.",
                    "confidence": 0.95,
                    "is_ambiguous": False,
                    "opening_bbox_1000": None,
                },
                {
                    # Missing evidence description
                    "room_a_label": "Living Area",
                    "room_b_label": "Bathroom 1",
                    "kind": "opening",
                    "door_arc_visible": False,
                    "evidence_description": "",
                    "confidence": 0.95,
                    "is_ambiguous": False,
                    "opening_bbox_1000": [520, 220, 580, 270],
                },
            ],
        }
    )
    res = parse_plan_file("ambig_doors.png", buf.tobytes(), raster_inspector=inspector)
    assert res.is_readable is True
    assert res.geometry is not None
    assert res.geometry.doors_and_openings == []
    assert res.geometry.adjacencies == []
    assert any("not promoted to geometry" in w for w in res.warnings)
    assert any("Primary Bedroom <-> Bathroom 1" in w for w in res.warnings)
    assert any("Living Area <-> Bathroom 2" in w for w in res.warnings)

    workflow = build_review_workflow(
        brief_extractor=_offline_extractor(),
        raster_inspector=inspector,
    )
    state = workflow.invoke(
        {
            "run_id": "rev_ambig_doors",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "plan_file_name": "ambig_doors.png",
            "plan_file_bytes": buf.tobytes(),
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert not any(f.finding_id.startswith("priv_direct_") for f in state["specialist_findings"])


def test_opening_spatial_consistency_gate_pixel_space() -> None:
    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    inspector = _make_mock_raster_inspector(
        {
            "rooms": [
                {"label": "Room A", "bbox_1000": [50, 50, 400, 400]},
                {"label": "Room B", "bbox_1000": [50, 400, 400, 750]},
                {"label": "Room C", "bbox_1000": [600, 600, 950, 950]},
            ],
            "connections": [
                {
                    # Consistent: straddles shared wall between Room A (x=400) and Room B (x=400)
                    "room_a_label": "Room A",
                    "room_b_label": "Room B",
                    "kind": "door",
                    "door_arc_visible": True,
                    "evidence_description": "Door arc at shared wall x=400.",
                    "confidence": 0.9,
                    "is_ambiguous": False,
                    "opening_bbox_1000": [180, 380, 260, 420],
                },
                {
                    # Far from both Room A and Room C (top-right corner)
                    "room_a_label": "Room A",
                    "room_b_label": "Room C",
                    "kind": "door",
                    "door_arc_visible": True,
                    "evidence_description": "Hallucinated door far from both rooms.",
                    "confidence": 0.99,
                    "is_ambiguous": False,
                    "opening_bbox_1000": [20, 850, 80, 920],
                },
                {
                    # Near only Room B, far from Room C
                    "room_a_label": "Room B",
                    "room_b_label": "Room C",
                    "kind": "opening",
                    "door_arc_visible": False,
                    "evidence_description": "Opening touching Room B only.",
                    "confidence": 0.99,
                    "is_ambiguous": False,
                    "opening_bbox_1000": [200, 720, 260, 760],
                },
                {
                    # Out-of-bounds bbox (> 1000)
                    "room_a_label": "Room A",
                    "room_b_label": "Room B",
                    "kind": "opening",
                    "door_arc_visible": False,
                    "evidence_description": "Out of bounds opening.",
                    "confidence": 0.95,
                    "is_ambiguous": False,
                    "opening_bbox_1000": [100, 100, 1200, 500],
                },
            ],
        }
    )
    res = parse_plan_file("spatial_gate.png", buf.tobytes(), raster_inspector=inspector)
    assert res.is_readable is True
    assert res.geometry is not None
    # Only the spatially consistent Room A <-> Room B candidate is promoted (still VISUALLY_INFERRED)
    assert len(res.geometry.doors_and_openings) == 1
    assert res.geometry.doors_and_openings[0].connects_rooms == ["room_a", "room_b"]
    assert res.geometry.doors_and_openings[0].position is None
    assert len(res.geometry.adjacencies) == 1
    assert res.geometry.adjacencies[0].source_type == MeasurementSource.VISUALLY_INFERRED
    assert any("not spatially consistent with both rooms" in w for w in res.warnings)
    assert any("missing or invalid opening_bbox_1000" in w for w in res.warnings)


def test_three_room_junction_opening_does_not_connect_unrelated_room_c() -> None:
    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    # Room A (top-left) and Room B (top-right) meet Room C (bottom) at y=500 (200px).
    # The A/B opening at y=[440..490] (176..196px) is within the 12px buffer of Room C (200px).
    inspector = _make_mock_raster_inspector(
        {
            "rooms": [
                {"label": "Room A", "bbox_1000": [100, 100, 500, 500]},
                {"label": "Room B", "bbox_1000": [100, 500, 500, 900]},
                {"label": "Room C", "bbox_1000": [500, 100, 900, 900]},
            ],
            "connections": [
                {
                    "room_a_label": "Room A",
                    "room_b_label": "Room B",
                    "kind": "door",
                    "door_arc_visible": True,
                    "evidence_description": "Door swing arc on A/B wall near junction.",
                    "confidence": 0.9,
                    "is_ambiguous": False,
                    "opening_bbox_1000": [440, 480, 490, 520],
                }
            ],
        }
    )
    res = parse_plan_file("junction.png", buf.tobytes(), raster_inspector=inspector)
    assert res.is_readable is True
    assert res.scale_verified is False
    assert res.geometry is not None
    assert len(res.geometry.doors_and_openings) == 1
    assert res.geometry.doors_and_openings[0].connects_rooms == ["room_a", "room_b"]
    assert res.geometry.doors_and_openings[0].position is None
    assert all("room_c" not in o.connects_rooms for o in res.geometry.doors_and_openings)
    assert len(res.geometry.adjacencies) == 1
    assert res.geometry.adjacencies[0].source_type == MeasurementSource.VISUALLY_INFERRED
    assert all(
        "room_c" not in (e.room_a, e.room_b) for e in res.geometry.adjacencies
    )


def test_verified_user_provided_json_door_still_generates_high_privacy_finding() -> None:
    from app.agents.privacy_agent import PrivacyAgent
    from app.models.schemas import OpeningGeometry

    verified_geo = ApartmentGeometry(
        units="m",
        scale=ScaleInfo(
            scale_ratio="1:50",
            verified=True,
            source_type=MeasurementSource.USER_PROVIDED,
            source="Verified architectural CAD JSON",
            confidence=1.0,
        ),
        rooms=[
            RoomGeometry(room_id="living", label="Living Room", polygon=[(0, 0), (5, 0), (5, 4), (0, 4)]),
            RoomGeometry(room_id="primary", label="Primary Bedroom", polygon=[(0, 4), (4, 4), (4, 7), (0, 7)]),
        ],
        doors_and_openings=[
            OpeningGeometry(
                opening_id="door_primary",
                kind="door",
                connects_rooms=["living", "primary"],
                position=(2.0, 4.0),
            )
        ],
    )
    out = PrivacyAgent().analyze(None, verified_geo, analyze_geometry(verified_geo))
    direct = [f for f in out.findings if f.finding_id == "priv_direct_door_primary"]
    assert len(direct) == 1
    assert direct[0].severity == Severity.HIGH
    assert direct[0].requires_approval is True
    assert all(ev.verified is True for ev in direct[0].evidence)


def test_missing_or_invalid_bbox_never_receives_unrelated_opencv_polygon() -> None:
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (190, 270), (0, 0, 0), 6)
    cv2.rectangle(img, (190, 30), (370, 270), (0, 0, 0), 6)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    inspector = _make_mock_raster_inspector(
        {
            "rooms": [
                {"label": "Ghost Room", "bbox_1000": None},
                {"label": "Bad BBox", "bbox_1000": [500, 500, 100, 100]},
            ]
        }
    )
    res = parse_plan_file("two_rooms.png", buf.tobytes(), raster_inspector=inspector)
    assert res.is_readable is True
    assert res.is_degraded is True
    assert res.candidate_regions_count == 2
    assert res.geometry is not None
    # Neither label received an arbitrary OpenCV polygon
    assert len(res.geometry.rooms) == 0
    assert "Ghost Room" in res.extracted_text
    assert "Bad BBox" in res.extracted_text
    assert any("lacked valid bounding boxes" in w for w in res.warnings)


def test_duplicate_room_labels_deduplicate_ids_without_crashing() -> None:
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    inspector = _make_mock_raster_inspector(
        {
            "rooms": [
                {"label": "Bedroom", "bbox_1000": [50, 50, 450, 450]},
                {"label": "Bedroom", "bbox_1000": [50, 500, 450, 900]},
                {"label": "Bath 1", "bbox_1000": [500, 50, 900, 450]},
                {"label": "Bath-1", "bbox_1000": [500, 500, 900, 900]},
            ],
            "connections": [
                # Ambiguous duplicate label should be skipped safely
                {"room_a_label": "Bedroom", "room_b_label": "Bath 1", "kind": "door"}
            ],
        }
    )
    res = parse_plan_file("dup_labels.png", buf.tobytes(), raster_inspector=inspector)
    assert res.is_readable is True
    assert res.is_degraded is False
    assert res.geometry is not None
    room_ids = [r.room_id for r in res.geometry.rooms]
    assert len(room_ids) == 4
    assert len(set(room_ids)) == 4
    assert validate_apartment_geometry(res.geometry) is not None
    assert len(res.geometry.doors_and_openings) == 0


def test_overlapping_candidate_regions_deduplicated_and_px_adjacency_isolated() -> None:
    outer = [(10.0, 10.0), (200.0, 10.0), (200.0, 200.0), (10.0, 200.0)]
    nested = [(15.0, 15.0), (195.0, 15.0), (195.0, 195.0), (15.0, 195.0)]
    separate = [(250.0, 10.0), (400.0, 10.0), (400.0, 200.0), (250.0, 200.0)]
    kept = _deduplicate_regions([nested, outer, separate])
    assert len(kept) == 2

    # In pixel space, polygons touching within 0.05px must NOT trigger metric shared_wall derivation
    px_geo = ApartmentGeometry(
        units="px",
        scale=ScaleInfo(verified=False, source_type=MeasurementSource.VISUALLY_INFERRED, source="test"),
        rooms=[
            RoomGeometry(room_id="r1", label="Room A", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)]),
            RoomGeometry(room_id="r2", label="Room B", polygon=[(100, 0), (200, 0), (200, 100), (100, 100)]),
        ],
    )
    px_analysis = analyze_geometry(px_geo)
    assert px_analysis.derived_adjacencies == []


def test_opencv_detects_enclosed_rooms_without_inventing_labels() -> None:
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (190, 270), (0, 0, 0), 6)
    cv2.rectangle(img, (190, 30), (370, 270), (0, 0, 0), 6)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = parse_plan_file("two_rooms.png", buf.tobytes(), raster_inspector=_disabled_raster_inspector())
    assert res.is_readable is True
    assert res.is_degraded is False
    assert res.vision_status == "unconfigured"
    assert res.candidate_regions_count == 2
    assert res.geometry is not None
    assert len(res.geometry.rooms) == 2
    assert all(r.label is None for r in res.geometry.rooms)
    assert res.scale_verified is False


def test_blank_unlabeled_image_sets_explicit_degraded_status() -> None:
    img = np.full((250, 300, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = parse_plan_file("blank.png", buf.tobytes(), raster_inspector=_disabled_raster_inspector())
    assert res.is_readable is True
    assert res.is_degraded is True
    assert res.vision_status == "unconfigured"
    assert res.geometry is not None
    assert len(res.geometry.rooms) == 0

    workflow = build_review_workflow(
        brief_extractor=_offline_extractor(),
        raster_inspector=_disabled_raster_inspector(),
    )
    state = workflow.invoke(
        {
            "run_id": "rev_blank_png",
            "brief": CHALLENGE_BRIEF,
            "constraints": CHALLENGE_CONSTRAINTS,
            "plan_file_name": "blank.png",
            "plan_file_bytes": buf.tobytes(),
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )
    assert state["agent_statuses"]["plan_validation"] == "degraded"
    assert state["run_geometry_processing"] is False
    pv_event = [ev for ev in state["events"] if ev["event_type"] == "plan_degraded"][0]
    assert pv_event["payload"]["vision_status"] == "unconfigured"


def test_corrupt_image_and_vision_error_statuses_fail_safely() -> None:
    res_corrupt = parse_plan_file("broken.jpg", b"\xff\xd8\xffCORRUPT", raster_inspector=_disabled_raster_inspector())
    assert res_corrupt.is_readable is False
    assert res_corrupt.error is not None
    assert res_corrupt.error.code == "unreadable_image"

    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    class _BadVisionModels:
        def generate_content(self, **_: Any) -> Any:
            return SimpleNamespace(text="NOT_JSON")

    bad_inspector = GeminiRasterInspector(
        settings=Settings(gemini_api_key="test-key", _env_file=None),
        client=SimpleNamespace(models=_BadVisionModels()),
    )
    res_bad_vision = parse_plan_file("blank.png", buf.tobytes(), raster_inspector=bad_inspector)
    assert res_bad_vision.is_readable is True
    assert res_bad_vision.is_degraded is True
    assert res_bad_vision.vision_status == "malformed_response"

    class _TimeoutVisionModels:
        def generate_content(self, **_: Any) -> Any:
            raise TimeoutError("secret-token-must-not-leak")

    timeout_inspector = GeminiRasterInspector(
        settings=Settings(gemini_api_key="secret-token-must-not-leak", _env_file=None),
        client=SimpleNamespace(models=_TimeoutVisionModels()),
    )
    res_timeout = parse_plan_file("blank.png", buf.tobytes(), raster_inspector=timeout_inspector)
    assert res_timeout.vision_status == "api_error"
    assert "secret-token-must-not-leak" not in " ".join(res_timeout.warnings)
