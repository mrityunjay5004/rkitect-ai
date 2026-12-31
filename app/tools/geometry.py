"""Deterministic Shapely geometry engine for floor-plan analysis."""

from __future__ import annotations

from pydantic import BaseModel, Field
from shapely.geometry import Polygon

from app.models.enums import MeasurementSource
from app.models.schemas import ApartmentGeometry, RoomAdjacencyEdge, SourcedDimension


class RoomMetrics(BaseModel):
    """Derived geometric metrics for a single room."""

    room_id: str
    label: str | None = None
    computed_area: SourcedDimension
    has_window: bool | None = None
    window_ids: list[str] = Field(default_factory=list)


class FurnitureOverlap(BaseModel):
    """Detected geometric intersection between two furniture footprints."""

    furniture_a: str
    furniture_b: str
    overlap_area: float
    verified: bool


class FurnitureClearanceMetric(BaseModel):
    """Minimum distance from a furniture footprint to its enclosing room boundary."""

    furniture_id: str
    furniture_name: str
    room_id: str
    min_perimeter_clearance: SourcedDimension
    overlaps_door_swing: bool = False


class GeometryAnalysisResult(BaseModel):
    """Full deterministic Shapely analysis output."""

    scale_verified: bool = False
    units: str = "m"
    total_computed_area: SourcedDimension
    room_metrics: list[RoomMetrics] = Field(default_factory=list)
    derived_adjacencies: list[RoomAdjacencyEdge] = Field(default_factory=list)
    furniture_overlaps: list[FurnitureOverlap] = Field(default_factory=list)
    furniture_clearances: list[FurnitureClearanceMetric] = Field(default_factory=list)
    disconnected_rooms: list[str] = Field(default_factory=list)
    windowless_rooms: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def analyze_geometry(geometry: ApartmentGeometry) -> GeometryAnalysisResult:
    """Run deterministic Shapely calculations on supplied ApartmentGeometry."""
    scale_verified = geometry.scale.verified
    meas_source = (
        MeasurementSource.DERIVED if scale_verified else MeasurementSource.VISUALLY_INFERRED
    )
    # When scale is unverified, derived coordinate values are not verified metric measurements.
    source_label = (
        "Shapely calculation (verified scale)"
        if scale_verified
        else "Shapely calculation (unverified scale)"
    )

    room_polys: dict[str, Polygon] = {
        r.room_id: Polygon(r.polygon) for r in geometry.rooms if len(r.polygon) >= 3
    }

    windows_by_room: dict[str, list[str]] = {}
    for w in geometry.windows:
        windows_by_room.setdefault(w.room_id, []).append(w.window_id)

    room_metrics: list[RoomMetrics] = []
    windowless_rooms: list[str] = []
    total_area_val = 0.0

    for room in geometry.rooms:
        poly = room_polys.get(room.room_id)
        if poly is None or not poly.is_valid:
            continue
        area_val = round(float(poly.area), 3)
        total_area_val += area_val
        w_ids = windows_by_room.get(room.room_id, [])
        has_win = room.has_window if room.has_window is not None else (True if w_ids else None)
        if geometry.windows and not w_ids and room.has_window is not True:
            windowless_rooms.append(room.room_id)
        elif room.has_window is False:
            windowless_rooms.append(room.room_id)

        room_metrics.append(
            RoomMetrics(
                room_id=room.room_id,
                label=room.label,
                computed_area=SourcedDimension(
                    value=area_val,
                    unit=f"sq {geometry.units}",
                    source_type=meas_source,
                    source=source_label,
                    verified=scale_verified,
                    confidence=0.95 if scale_verified else 0.35,
                ),
                has_window=has_win,
                window_ids=w_ids,
            )
        )

    if geometry.boundary:
        boundary_poly = Polygon(geometry.boundary)
        if boundary_poly.is_valid:
            total_area_val = round(float(boundary_poly.area), 3)

    # Derived room-to-room adjacency (never apply meter tolerances directly to pixel-space geometry)
    derived_adjacencies: list[RoomAdjacencyEdge] = list(geometry.adjacencies)
    existing_pairs = {tuple(sorted((e.room_a, e.room_b))) for e in derived_adjacencies}
    room_ids = list(room_polys.keys())
    if geometry.units != "px":
        derived_source = (
            MeasurementSource.DERIVED
            if (scale_verified and geometry.scale.source_type != MeasurementSource.VISUALLY_INFERRED)
            else MeasurementSource.VISUALLY_INFERRED
        )
        for i in range(len(room_ids)):
            for j in range(i + 1, len(room_ids)):
                r_a, r_b = room_ids[i], room_ids[j]
                pair = tuple(sorted((r_a, r_b)))
                if pair in existing_pairs:
                    continue
                if room_polys[r_a].distance(room_polys[r_b]) <= 0.05:
                    derived_adjacencies.append(
                        RoomAdjacencyEdge(
                            room_a=r_a,
                            room_b=r_b,
                            connection_type="shared_wall",
                            source_type=derived_source,
                        )
                    )
                    existing_pairs.add(pair)

    # Check disconnected rooms when doors/openings are supplied
    disconnected_rooms: list[str] = []
    if geometry.doors_and_openings and len(room_ids) > 1:
        connected_rooms: set[str] = set()
        for opening in geometry.doors_and_openings:
            connected_rooms.update(opening.connects_rooms)
        for rid in room_ids:
            if rid not in connected_rooms:
                disconnected_rooms.append(rid)

    # Furniture-to-furniture overlaps
    furniture_polys: list[tuple[str, Polygon]] = [
        (f.furniture_id, Polygon(f.polygon))
        for f in geometry.furniture
        if len(f.polygon) >= 3
    ]
    furniture_overlaps: list[FurnitureOverlap] = []
    for i in range(len(furniture_polys)):
        for j in range(i + 1, len(furniture_polys)):
            id_a, poly_a = furniture_polys[i]
            id_b, poly_b = furniture_polys[j]
            if poly_a.is_valid and poly_b.is_valid and poly_a.intersects(poly_b):
                inter_area = round(float(poly_a.intersection(poly_b).area), 4)
                if inter_area > 1e-4:
                    furniture_overlaps.append(
                        FurnitureOverlap(
                            furniture_a=id_a,
                            furniture_b=id_b,
                            overlap_area=inter_area,
                            verified=scale_verified,
                        )
                    )

    # Furniture perimeter clearances & door-swing intersections
    door_swing_polys = [
        Polygon(o.swing_polygon)
        for o in geometry.doors_and_openings
        if o.swing_polygon and len(o.swing_polygon) >= 3
    ]
    furniture_clearances: list[FurnitureClearanceMetric] = []
    for furn in geometry.furniture:
        f_poly = Polygon(furn.polygon)
        if not f_poly.is_valid:
            continue
        overlaps_door = any(
            dp.is_valid and f_poly.intersects(dp) and f_poly.intersection(dp).area > 1e-4
            for dp in door_swing_polys
        )
        target_room_id = furn.room_id
        if target_room_id and target_room_id in room_polys:
            r_poly = room_polys[target_room_id]
            # Distance from furniture to room exterior boundary (wall clearance)
            min_dist = round(float(r_poly.boundary.distance(f_poly)), 3)
            furniture_clearances.append(
                FurnitureClearanceMetric(
                    furniture_id=furn.furniture_id,
                    furniture_name=furn.name,
                    room_id=target_room_id,
                    min_perimeter_clearance=SourcedDimension(
                        value=min_dist,
                        unit=geometry.units,
                        source_type=meas_source,
                        source=source_label,
                        verified=scale_verified,
                        confidence=0.9 if scale_verified else 0.35,
                    ),
                    overlaps_door_swing=overlaps_door,
                )
            )

    warnings: list[str] = []
    if not scale_verified:
        warnings.append(
            "Scale is unverified; Shapely areas and clearances are marked unverified."
        )

    return GeometryAnalysisResult(
        scale_verified=scale_verified,
        units=geometry.units,
        total_computed_area=SourcedDimension(
            value=round(total_area_val, 3) if total_area_val > 0 else None,
            unit=f"sq {geometry.units}",
            source_type=meas_source if total_area_val > 0 else MeasurementSource.UNKNOWN,
            source=source_label if total_area_val > 0 else "No boundary or room polygons",
            verified=scale_verified and total_area_val > 0,
            confidence=0.95 if (scale_verified and total_area_val > 0) else 0.3,
        ),
        room_metrics=room_metrics,
        derived_adjacencies=derived_adjacencies,
        furniture_overlaps=furniture_overlaps,
        furniture_clearances=furniture_clearances,
        disconnected_rooms=disconnected_rooms,
        windowless_rooms=list(dict.fromkeys(windowless_rooms)),
        warnings=warnings,
    )
