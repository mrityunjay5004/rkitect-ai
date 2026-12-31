"""Deterministic validators for uploaded plan files and structured geometry."""

from pathlib import Path

from shapely.geometry import Polygon

from app.models.enums import MeasurementSource
from app.models.schemas import (
    ApartmentGeometry,
    RoomGeometry,
    ScaleInfo,
    SourcedDimension,
    StructuredPlanData,
)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf", ".json"}
MAX_PLAN_FILE_BYTES = 15 * 1024 * 1024  # 15 MB


class PlanValidationError(Exception):
    """Raised when an uploaded plan file or geometry payload fails validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def validate_plan_file_bytes(file_name: str, content: bytes) -> str:
    """Validate file extension, size, and basic magic-byte signature; return normalized extension."""
    if not file_name or not file_name.strip():
        raise PlanValidationError("invalid_file_name", "Plan file name must not be empty.")

    ext = Path(file_name.strip()).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise PlanValidationError(
            "unsupported_file_type",
            f"Unsupported plan file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}.",
        )

    if not content:
        raise PlanValidationError("empty_plan_file", "Uploaded plan file is empty.")

    if len(content) > MAX_PLAN_FILE_BYTES:
        raise PlanValidationError(
            "file_too_large",
            f"Plan file exceeds maximum allowed size of {MAX_PLAN_FILE_BYTES // (1024 * 1024)} MB.",
        )

    if ext == ".pdf" and not content.lstrip().startswith(b"%PDF"):
        raise PlanValidationError("invalid_pdf_header", "File does not have a valid %PDF header.")

    if ext == ".png" and not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise PlanValidationError("invalid_png_header", "File does not have a valid PNG signature.")

    if ext in {".jpg", ".jpeg"} and not content.startswith(b"\xff\xd8\xff"):
        raise PlanValidationError("invalid_jpeg_header", "File does not have a valid JPEG signature.")

    return ext


def validate_apartment_geometry(geometry: ApartmentGeometry) -> list[str]:
    """Validate polygons and scale invariants; return non-fatal warnings."""
    warnings: list[str] = []

    if geometry.boundary:
        poly = Polygon(geometry.boundary)
        if not poly.is_valid or poly.area <= 0:
            raise PlanValidationError(
                "invalid_boundary_polygon",
                "Apartment boundary polygon is self-intersecting or has zero area.",
            )

    seen_rooms: set[str] = set()
    for room in geometry.rooms:
        if room.room_id in seen_rooms:
            raise PlanValidationError(
                "duplicate_room_id", f"Duplicate room_id '{room.room_id}' in geometry."
            )
        seen_rooms.add(room.room_id)

        poly = Polygon(room.polygon)
        if not poly.is_valid or poly.area <= 0:
            raise PlanValidationError(
                "invalid_room_polygon",
                f"Room '{room.room_id}' has an invalid or zero-area polygon.",
            )

    for item in geometry.furniture:
        poly = Polygon(item.polygon)
        if not poly.is_valid or poly.area <= 0:
            raise PlanValidationError(
                "invalid_furniture_polygon",
                f"Furniture '{item.furniture_id}' has an invalid or zero-area polygon.",
            )

    if not geometry.scale.verified:
        warnings.append("Drawing scale is unverified; metric clearances cannot be treated as verified.")

    if not geometry.north_direction or geometry.north_source_type == MeasurementSource.UNKNOWN:
        warnings.append("North direction is not supplied; solar orientation cannot be verified.")

    return warnings


def structured_plan_to_geometry(plan: StructuredPlanData) -> ApartmentGeometry:
    """Convert Milestone 1/2 StructuredPlanData into ApartmentGeometry without inventing polygons."""
    rooms: list[RoomGeometry] = []
    for room in plan.rooms:
        if room.polygon and len(room.polygon) >= 3:
            pts = [(float(p[0]), float(p[1])) for p in room.polygon if len(p) >= 2]
            if len(pts) >= 3:
                rooms.append(
                    RoomGeometry(
                        room_id=room.room_id,
                        label=room.label,
                        polygon=pts,
                        area_sqm=(
                            SourcedDimension(
                                value=room.area_sqm,
                                unit="sq m",
                                source_type=MeasurementSource.USER_PROVIDED,
                                source="StructuredPlanData",
                                verified=plan.scale_verified,
                                confidence=0.9 if plan.scale_verified else 0.5,
                            )
                            if room.area_sqm is not None
                            else None
                        ),
                        has_window=room.has_window,
                    )
                )

    return ApartmentGeometry(
        north_direction=plan.north_direction,
        north_source_type=(
            MeasurementSource.USER_PROVIDED if plan.north_direction else MeasurementSource.UNKNOWN
        ),
        scale=ScaleInfo(
            verified=plan.scale_verified,
            source_type=(
                MeasurementSource.USER_PROVIDED if plan.scale_verified else MeasurementSource.UNKNOWN
            ),
            source="StructuredPlanData" if plan.scale_verified else "Unverified scale",
            confidence=0.9 if plan.scale_verified else 0.2,
        ),
        rooms=rooms,
        notes=list(plan.notes),
    )
