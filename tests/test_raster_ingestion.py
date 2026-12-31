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
            {"room_a_label": "Primary Bedroom", "room_b_label": "Living Area", "kind": "door"},
            {"room_a_label": "Living Area", "room_b_label": "Dining Area", "kind": "opening"},
            {"room_a_label": "Kitchen", "room_b_label": "Dining Area", "kind": "opening"},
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

    # Privacy still surfaces the inferred direct-door risk with downgraded confidence
    assert any(
        "primary bedroom" in f.title.lower() and "living area" in f.title.lower()
        for f in final_state["specialist_findings"]
    )
    # Daylight still flags unverified orientation/sill/neighbour data
    assert any(f.finding_id == "daylight_unverifiable" for f in final_state["specialist_findings"])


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
