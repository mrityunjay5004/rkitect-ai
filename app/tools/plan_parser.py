"""Deterministic plan ingestion using PyMuPDF (PDF), OpenCV (images), and JSON geometry."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import cv2
import httpx
import numpy as np
import pymupdf as fitz
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError
from shapely.geometry import Polygon

from app.config import Settings, get_settings
from app.models.enums import MeasurementSource
from app.models.schemas import (
    ApartmentGeometry,
    ErrorDetail,
    OpeningGeometry,
    RoomAdjacencyEdge,
    RoomGeometry,
    ScaleInfo,
    SourcedDimension,
    WindowGeometry,
)
from app.tools.validators import (
    PlanValidationError,
    validate_apartment_geometry,
    validate_plan_file_bytes,
)

RASTER_VISION_PROMPT = """You are an architectural floor-plan inspection tool.
Inspect the supplied floor-plan image and report ONLY what is visibly present.

Strict rules:
1. Extract room labels only if visibly printed in the image.
2. Provide approximate normalized bounding boxes [ymin, xmin, ymax, xmax] on a 0..1000 scale only for clearly bounded rooms.
3. Report whether a north arrow and/or scale bar text is visibly drawn; never invent orientation or scale if not visible.
4. Never infer a door or opening connection merely because two room bounding boxes are adjacent or overlap.
5. Report a connection only when a wall opening or door swing arc is visibly drawn, include its opening_bbox_1000 [ymin, xmin, ymax, xmax], describe the visible evidence, and set door_arc_visible=true only if a door swing arc is visibly drawn.
6. Set is_ambiguous=true whenever the receiving room of a door or opening is uncertain. Do not fabricate opening locations or evidence descriptions.
7. Never invent metric dimensions or furniture coordinates not visible in the image.
"""


class _VisionRoomWire(BaseModel):
    label: str
    bbox_1000: list[int] | None = None
    has_window_visible: bool | None = None
    is_private: bool | None = None


class _VisionConnectionWire(BaseModel):
    room_a_label: str
    room_b_label: str
    kind: str = "opening"
    door_arc_visible: bool = False
    evidence_description: str = ""
    confidence: float = 0.0
    is_ambiguous: bool = False
    opening_bbox_1000: list[int] | None = None


class _GeminiRasterWireOutput(BaseModel):
    rooms: list[_VisionRoomWire] = Field(default_factory=list)
    connections: list[_VisionConnectionWire] = Field(default_factory=list)
    north_arrow_detected: bool = False
    north_direction_text: str | None = None
    scale_bar_detected: bool = False
    scale_text: str | None = None


class _VisionRoom(BaseModel):
    label: str = Field(..., min_length=1)
    bbox_1000: list[int] | None = None
    has_window_visible: bool | None = None
    is_private: bool | None = None


class _VisionConnection(BaseModel):
    room_a_label: str = Field(..., min_length=1)
    room_b_label: str = Field(..., min_length=1)
    kind: str = "opening"
    door_arc_visible: bool = False
    evidence_description: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_ambiguous: bool = False
    opening_bbox_1000: list[int] | None = None


class RasterVisionExtraction(BaseModel):
    """Schema-validated visual annotations extracted from a floor-plan image."""

    rooms: list[_VisionRoom] = Field(default_factory=list)
    connections: list[_VisionConnection] = Field(default_factory=list)
    north_arrow_detected: bool = False
    north_direction_text: str | None = None
    scale_bar_detected: bool = False
    scale_text: str | None = None


VisionStatus = Literal["ok", "unconfigured", "malformed_response", "api_error", "not_applicable"]


class GeminiRasterInspector:
    """Optional, testable Gemini Vision inspector for raster floor-plan annotations."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = client

    def inspect_image_with_status(
        self, content: bytes, mime_type: str
    ) -> tuple[RasterVisionExtraction | None, VisionStatus, str | None]:
        """Inspect raster bytes and return (extraction, status, safe_warning)."""
        client = self._client
        if client is None:
            api_key = (self._settings.gemini_api_key or "").strip()
            if not api_key or api_key == "your_gemini_api_key_here":
                return (
                    None,
                    "unconfigured",
                    "Gemini Vision is not configured; raster label extraction was skipped.",
                )
            timeout_ms = self._settings.gemini_timeout_seconds * 1000
            client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(timeout=timeout_ms),
            )

        try:
            config = genai_types.GenerateContentConfig(
                system_instruction=RASTER_VISION_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=_GeminiRasterWireOutput,
            )
            response = client.models.generate_content(
                model=self._settings.gemini_model,
                contents=[
                    genai_types.Part.from_bytes(data=content, mime_type=mime_type),
                    "Extract visible room labels, bounding boxes, north arrow, scale bar, and visible door/window connections.",
                ],
                config=config,
            )
            raw_text = getattr(response, "text", None)
            if not raw_text or not isinstance(raw_text, str):
                return (
                    None,
                    "malformed_response",
                    "Gemini Vision returned an empty or unreadable response.",
                )
            data = json.loads(_strip_json_fences(raw_text))
            return RasterVisionExtraction.model_validate(data), "ok", None
        except (json.JSONDecodeError, ValidationError):
            return (
                None,
                "malformed_response",
                "Gemini Vision response failed JSON or schema validation.",
            )
        except (TimeoutError, httpx.TimeoutException):
            return (
                None,
                "api_error",
                "Gemini Vision request timed out; fell back to OpenCV inspection.",
            )
        except genai_errors.APIError:
            return (
                None,
                "api_error",
                "Gemini Vision API request failed; fell back to OpenCV inspection.",
            )
        except Exception:
            return (
                None,
                "api_error",
                "Unexpected error during Gemini Vision inspection; fell back to OpenCV inspection.",
            )

    def inspect_image(self, content: bytes, mime_type: str) -> RasterVisionExtraction | None:
        """Inspect raster floor-plan bytes; return None safely if unconfigured or failing."""
        extraction, _, _ = self.inspect_image_with_status(content, mime_type)
        return extraction


class PlanParseResult(BaseModel):
    """Structured outcome of plan file parsing and preprocessing."""

    file_name: str
    file_type: str
    is_readable: bool = False
    is_degraded: bool = False
    page_count: int | None = None
    image_dimensions: tuple[int, int] | None = None
    extracted_text: str = ""
    detected_contours_count: int | None = None
    candidate_regions_count: int = 0
    vision_status: VisionStatus = "not_applicable"
    north_arrow_detected: bool = False
    scale_bar_detected: bool = False
    detected_scale_text: str | None = None
    scale_verified: bool = False
    geometry: ApartmentGeometry | None = None
    warnings: list[str] = Field(default_factory=list)
    error: ErrorDetail | None = None


def parse_plan_file(
    file_name: str,
    content: bytes,
    raster_inspector: GeminiRasterInspector | None = None,
) -> PlanParseResult:
    """Parse an uploaded PNG, JPG/JPEG, PDF, or JSON plan safely without inventing scale."""
    try:
        ext = validate_plan_file_bytes(file_name, content)
    except PlanValidationError as exc:
        return PlanParseResult(
            file_name=file_name or "unknown",
            file_type="unknown",
            is_readable=False,
            error=ErrorDetail(code=exc.code, message=exc.message, stage="plan_validation"),
        )

    if ext == ".json":
        return _parse_json_geometry(file_name, content)
    if ext == ".pdf":
        return _parse_pdf_plan(file_name, content)
    return _parse_image_plan(file_name, ext.lstrip("."), content, raster_inspector=raster_inspector)


def _parse_json_geometry(file_name: str, content: bytes) -> PlanParseResult:
    try:
        raw: Any = json.loads(content.decode("utf-8"))
        geometry = ApartmentGeometry.model_validate(raw)
        warnings = validate_apartment_geometry(geometry)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return PlanParseResult(
            file_name=file_name,
            file_type="json",
            is_readable=False,
            error=ErrorDetail(
                code="invalid_json_plan",
                message=f"Plan JSON could not be decoded: {exc}",
                stage="plan_validation",
            ),
        )
    except (ValidationError, PlanValidationError) as exc:
        msg = (
            exc.message
            if isinstance(exc, PlanValidationError)
            else "Plan JSON failed geometry schema validation."
        )
        code = exc.code if isinstance(exc, PlanValidationError) else "invalid_geometry_schema"
        return PlanParseResult(
            file_name=file_name,
            file_type="json",
            is_readable=False,
            error=ErrorDetail(code=code, message=msg, stage="plan_validation"),
        )

    return PlanParseResult(
        file_name=file_name,
        file_type="json",
        is_readable=True,
        scale_verified=geometry.scale.verified,
        geometry=geometry,
        warnings=warnings,
    )


def _parse_pdf_plan(file_name: str, content: bytes) -> PlanParseResult:
    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception:
        return PlanParseResult(
            file_name=file_name,
            file_type="pdf",
            is_readable=False,
            error=ErrorDetail(
                code="unreadable_pdf",
                message="PDF plan file is corrupted or unreadable.",
                stage="plan_validation",
            ),
        )

    try:
        page_count = doc.page_count
        if page_count == 0:
            return PlanParseResult(
                file_name=file_name,
                file_type="pdf",
                is_readable=False,
                page_count=0,
                error=ErrorDetail(
                    code="empty_pdf",
                    message="PDF plan contains zero pages.",
                    stage="plan_validation",
                ),
            )

        texts: list[str] = []
        for idx in range(min(page_count, 5)):
            texts.append(doc.load_page(idx).get_text("text").strip())
        extracted_text = "\n".join(t for t in texts if t)

        pix = doc.load_page(0).get_pixmap(dpi=150)
        img_result = _analyze_image_bytes(pix.tobytes("png"))
    finally:
        doc.close()

    warnings = [
        "PDF raster/text inspected; exact metric dimensions cannot be inferred without a verified scale."
    ]
    if not extracted_text:
        warnings.append("PDF contains no embedded text labels; room labels cannot be verified from text.")

    return PlanParseResult(
        file_name=file_name,
        file_type="pdf",
        is_readable=True,
        page_count=page_count,
        image_dimensions=img_result.get("dimensions"),
        extracted_text=extracted_text[:4000],
        detected_contours_count=img_result.get("contours"),
        candidate_regions_count=len(img_result.get("candidate_regions", [])),
        scale_verified=False,
        geometry=ApartmentGeometry(
            scale=ScaleInfo(
                verified=False,
                source_type=MeasurementSource.VISUALLY_INFERRED,
                source=f"PDF render ({file_name})",
                confidence=0.2,
            ),
            notes=warnings,
        ),
        warnings=warnings,
    )


def _parse_image_plan(
    file_name: str,
    file_type: str,
    content: bytes,
    raster_inspector: GeminiRasterInspector | None = None,
) -> PlanParseResult:
    img_result = _analyze_image_bytes(content)
    if img_result.get("error"):
        return PlanParseResult(
            file_name=file_name,
            file_type=file_type,
            is_readable=False,
            error=ErrorDetail(
                code="unreadable_image",
                message="Image plan could not be decoded by OpenCV.",
                stage="plan_validation",
            ),
        )

    width, height = img_result["dimensions"]
    candidate_regions: list[list[tuple[float, float]]] = img_result["candidate_regions"]
    mime_type = "image/png" if file_type == "png" else "image/jpeg"

    inspector = raster_inspector if raster_inspector is not None else GeminiRasterInspector()
    vision, vision_status, vision_warning = inspector.inspect_image_with_status(content, mime_type)

    rooms: list[RoomGeometry] = []
    doors_and_openings: list[OpeningGeometry] = []
    windows: list[WindowGeometry] = []
    adjacencies: list[RoomAdjacencyEdge] = []
    warnings: list[str] = []
    if vision_warning:
        warnings.append(vision_warning)

    north_detected = False
    north_text: str | None = None
    scale_detected = False
    scale_text: str | None = None
    extracted_labels: list[str] = []
    used_room_ids: set[str] = set()

    if vision is not None:
        north_detected = vision.north_arrow_detected
        north_text = vision.north_direction_text
        scale_detected = vision.scale_bar_detected
        scale_text = vision.scale_text

        label_to_ids: dict[str, list[str]] = {}
        room_polygons: dict[str, Polygon] = {}
        unpositioned_labels: list[str] = []
        for idx, v_room in enumerate(vision.rooms, start=1):
            label_clean = v_room.label.strip()
            extracted_labels.append(label_clean)

            poly = _bbox_1000_to_pixel_polygon(v_room.bbox_1000, width, height)
            if poly is None:
                # Never assign an unrelated OpenCV polygon by list index.
                unpositioned_labels.append(label_clean)
                continue

            room_id = _slugify_room_id(label_clean, idx, used_room_ids)
            label_to_ids.setdefault(label_clean.lower(), []).append(room_id)
            room_polygons[room_id] = Polygon(poly)

            rooms.append(
                RoomGeometry(
                    room_id=room_id,
                    label=label_clean,
                    polygon=poly,
                    area_sqm=None,  # Never invent metric area from raster without verified scale
                    has_window=v_room.has_window_visible,
                    is_private=v_room.is_private,
                )
            )
            if v_room.has_window_visible:
                windows.append(
                    WindowGeometry(
                        window_id=f"win_{room_id}",
                        room_id=room_id,
                        wall_orientation=None,  # Never mark raster orientation verified
                        position=None,  # Never invent wall window coordinates
                        sill_height=None,
                    )
                )

        if unpositioned_labels:
            warnings.append(
                "Visible room label(s) lacked valid bounding boxes and were retained as text only "
                f"(no geometry invented): {', '.join(unpositioned_labels)}."
            )

        rejected_connections: list[str] = []
        for idx, conn in enumerate(vision.connections, start=1):
            ids_a = label_to_ids.get(conn.room_a_label.strip().lower(), [])
            ids_b = label_to_ids.get(conn.room_b_label.strip().lower(), [])
            label_pair = f"{conn.room_a_label.strip()} <-> {conn.room_b_label.strip()}"
            # Skip ambiguous duplicate-label connections instead of guessing which room instance
            if len(ids_a) != 1 or len(ids_b) != 1:
                rejected_connections.append(f"{label_pair} (unresolved or duplicate room label)")
                continue
            r_a, r_b = ids_a[0], ids_b[0]
            if r_a == r_b:
                continue

            kind = conn.kind if conn.kind in ("door", "opening", "archway") else "opening"
            evidence_desc = conn.evidence_description.strip()
            opening_poly = _bbox_1000_to_pixel_polygon(conn.opening_bbox_1000, width, height)

            # Gate promotion on concrete visible evidence; self-reported confidence alone cannot bypass checks.
            rejection_reason: str | None = None
            if conn.is_ambiguous:
                rejection_reason = "marked ambiguous"
            elif len(evidence_desc) < 5:
                rejection_reason = "missing concrete visible evidence description"
            elif opening_poly is None:
                rejection_reason = "missing or invalid opening_bbox_1000"
            elif kind == "door" and not conn.door_arc_visible:
                rejection_reason = "no visible door swing arc reported"
            elif not _opening_consistent_with_rooms(
                opening_poly,
                room_polygons.get(r_a),
                room_polygons.get(r_b),
                width,
                height,
            ):
                rejection_reason = "opening_bbox_1000 is not spatially consistent with both rooms"

            if rejection_reason is not None:
                rejected_connections.append(f"{label_pair} ({rejection_reason})")
                continue

            doors_and_openings.append(
                OpeningGeometry(
                    opening_id=f"vis_open_{idx:03d}",
                    kind=kind,  # type: ignore[arg-type]
                    connects_rooms=[r_a, r_b],
                    position=None,  # Never fabricate wall-point coordinates
                )
            )
            adjacencies.append(
                RoomAdjacencyEdge(
                    room_a=r_a,
                    room_b=r_b,
                    connection_type="door" if kind == "door" else "opening",
                    source_type=MeasurementSource.VISUALLY_INFERRED,
                )
            )

        if rejected_connections:
            warnings.append(
                "Unverified or ambiguous Vision connection(s) retained as metadata only "
                f"(not promoted to geometry): {'; '.join(rejected_connections)}."
            )
    elif candidate_regions:
        # OpenCV-only fallback when enclosed regions are detected without Vision labels
        for idx, poly in enumerate(candidate_regions, start=1):
            room_id = _slugify_room_id(f"region_{idx:02d}", idx, used_room_ids)
            rooms.append(
                RoomGeometry(
                    room_id=room_id,
                    label=None,  # Never invent room labels not supplied/read
                    polygon=poly,
                    area_sqm=None,
                    has_window=None,
                )
            )

    is_degraded = len(rooms) == 0
    if is_degraded:
        warnings.append(
            "Raster image was readable, but no verified room regions or labels could be extracted; "
            "geometry-based specialist checks are degraded. Supply structured JSON geometry or a higher-clarity plan."
        )
    else:
        warnings.append(
            "Raster room regions and annotations are VISUALLY_INFERRED in pixel space; "
            "exact metric dimensions, scale, and north orientation are NOT verified."
        )

    if scale_detected and scale_text:
        warnings.append(
            f"Candidate scale annotation detected ('{scale_text}'), but scale remains unverified until confirmed."
        )
    if north_detected:
        warnings.append(
            f"Candidate north annotation detected ('{north_text or 'N'}'), but orientation remains VISUALLY_INFERRED."
        )

    geometry = ApartmentGeometry(
        units="px",
        north_direction=north_text if north_detected else None,
        north_source_type=(
            MeasurementSource.VISUALLY_INFERRED
            if north_detected
            else MeasurementSource.UNKNOWN
        ),
        scale=ScaleInfo(
            scale_ratio=scale_text if scale_detected else None,
            verified=False,
            source_type=MeasurementSource.VISUALLY_INFERRED,
            source=f"Image upload ({file_name})",
            confidence=0.35 if scale_detected else 0.2,
        ),
        rooms=rooms,
        doors_and_openings=doors_and_openings,
        windows=windows,
        adjacencies=adjacencies,
        source_asset=f"Uploaded raster plan ({file_name})",
        notes=warnings,
    )

    return PlanParseResult(
        file_name=file_name,
        file_type=file_type,
        is_readable=True,
        is_degraded=is_degraded,
        image_dimensions=(width, height),
        extracted_text=", ".join(extracted_labels),
        detected_contours_count=img_result["contours"],
        candidate_regions_count=len(candidate_regions),
        vision_status=vision_status,
        north_arrow_detected=north_detected,
        scale_bar_detected=scale_detected,
        detected_scale_text=scale_text,
        scale_verified=False,
        geometry=geometry,
        warnings=warnings,
    )


def _analyze_image_bytes(content: bytes) -> dict[str, Any]:
    """Decode image with OpenCV, count contours, and detect enclosed candidate room regions."""
    arr = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return {"error": True}

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidate_regions = _extract_enclosed_regions(gray, width, height)

    return {
        "error": False,
        "dimensions": (int(width), int(height)),
        "contours": len(contours),
        "candidate_regions": candidate_regions,
    }


def _extract_enclosed_regions(
    gray: np.ndarray, width: int, height: int
) -> list[list[tuple[float, float]]]:
    """Detect well-bounded interior regions in pixel space using morphological wall masks."""
    img_area = float(width * height)
    if img_area <= 0:
        return []

    # Dark walls -> binary wall mask, then close small doorway gaps to test interior enclosure
    _, wall_mask = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed_walls = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    interior = cv2.bitwise_not(closed_walls)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
    regions: list[list[tuple[float, float]]] = []
    for label_idx in range(1, num_labels):
        x, y, w, h, area = stats[label_idx]
        # Skip exterior background touching image edges or tiny noise fragments
        if x <= 1 or y <= 1 or (x + w) >= (width - 1) or (y + h) >= (height - 1):
            continue
        area_ratio = float(area) / img_area
        if area_ratio < 0.015 or area_ratio > 0.65:
            continue
        bbox_area = float(w * h)
        if bbox_area <= 0 or (float(area) / bbox_area) < 0.45:
            continue
        regions.append(
            [
                (float(x), float(y)),
                (float(x + w), float(y)),
                (float(x + w), float(y + h)),
                (float(x), float(y + h)),
            ]
        )
    return _deduplicate_regions(regions)[:20]


def _deduplicate_regions(
    regions: list[list[tuple[float, float]]],
) -> list[list[tuple[float, float]]]:
    """Deterministically drop nested or heavily overlapping bounding boxes."""

    def _area(poly: list[tuple[float, float]]) -> float:
        return (poly[2][0] - poly[0][0]) * (poly[2][1] - poly[0][1])

    def _overlap_metrics(
        a: list[tuple[float, float]], b: list[tuple[float, float]]
    ) -> tuple[float, float]:
        ix1 = max(a[0][0], b[0][0])
        iy1 = max(a[0][1], b[0][1])
        ix2 = min(a[2][0], b[2][0])
        iy2 = min(a[2][1], b[2][1])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0, 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = _area(a)
        area_b = _area(b)
        union = area_a + area_b - inter
        min_area = min(area_a, area_b)
        iou = inter / union if union > 0 else 0.0
        containment = inter / min_area if min_area > 0 else 0.0
        return iou, containment

    ordered = sorted(regions, key=lambda p: (-_area(p), p[0][1], p[0][0]))
    kept: list[list[tuple[float, float]]] = []
    for candidate in ordered:
        is_dup = False
        for existing in kept:
            iou, containment = _overlap_metrics(candidate, existing)
            if iou >= 0.70 or containment >= 0.85:
                is_dup = True
                break
        if not is_dup:
            kept.append(candidate)
    return kept


def _bbox_1000_to_pixel_polygon(
    bbox: list[int] | None, width: int, height: int
) -> list[tuple[float, float]] | None:
    if not bbox or len(bbox) != 4:
        return None
    ymin, xmin, ymax, xmax = bbox
    if not (0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000):
        return None
    x1 = round((xmin / 1000.0) * width, 1)
    y1 = round((ymin / 1000.0) * height, 1)
    x2 = round((xmax / 1000.0) * width, 1)
    y2 = round((ymax / 1000.0) * height, 1)
    if x2 <= x1 or y2 <= y1:
        return None
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def _opening_consistent_with_rooms(
    opening_pts: list[tuple[float, float]],
    room_a_poly: Polygon | None,
    room_b_poly: Polygon | None,
    width: int,
    height: int,
) -> bool:
    """Verify in pixel space that an opening bbox is near both referenced room polygons.

    Uses a conservative pixel margin (max(12 px, 3% of max image dimension)) to allow for
    wall thickness and Vision bounding-box jitter without bridging across unrelated rooms.
    """
    if room_a_poly is None or room_b_poly is None:
        return False
    if not room_a_poly.is_valid or not room_b_poly.is_valid:
        return False
    opening_poly = Polygon(opening_pts)
    if not opening_poly.is_valid or opening_poly.area <= 0:
        return False

    margin_px = max(12.0, 0.03 * float(max(width, height)))
    expanded = opening_poly.buffer(margin_px)
    return bool(expanded.intersects(room_a_poly) and expanded.intersects(room_b_poly))


def _slugify_room_id(label: str, idx: int, used_ids: set[str] | None = None) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_") or f"room_{idx:02d}"
    if used_ids is None:
        return base
    candidate = base
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped
