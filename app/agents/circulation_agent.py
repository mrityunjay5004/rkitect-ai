"""Circulation specialist agent."""

import time

from app.models.enums import DecisionStatus, FindingCategory, MeasurementSource, Severity
from app.models.schemas import (
    ApartmentGeometry,
    Finding,
    SpecialistAgentOutput,
    StructuredBrief,
)
from app.tools.evidence import make_evidence
from app.tools.geometry import GeometryAnalysisResult


class CirculationAgent:
    """Evaluates pathways, room connectivity, door swings, and corridor pinch points."""

    name = "circulation_agent"

    def analyze(
        self,
        structured_brief: StructuredBrief | None,
        geometry: ApartmentGeometry | None,
        geometry_analysis: GeometryAnalysisResult | None,
    ) -> SpecialistAgentOutput:
        start = time.perf_counter()
        findings: list[Finding] = []
        missing: list[str] = []

        if geometry is None or geometry_analysis is None:
            missing.append("No floor-plan geometry supplied for deterministic circulation analysis.")
            findings.append(
                Finding(
                    finding_id="circ_001",
                    category=FindingCategory.CIRCULATION,
                    title="Circulation pathways cannot be verified without floor-plan geometry",
                    description=(
                        "Corridor widths, door swings, and room-to-room movement paths cannot be checked "
                        "because no scaled floor-plan geometry was provided."
                    ),
                    severity=Severity.MEDIUM,
                    confidence=0.85,
                    evidence=[
                        make_evidence("input_check", "No ApartmentGeometry supplied.", verified=True)
                    ],
                    assumptions=["Circulation risk remains unverified until a scaled plan is provided."],
                    recommendation="Supply scaled floor-plan geometry to verify minimum 0.9m-1.0m clear paths.",
                    requires_approval=False,
                    decision_status=DecisionStatus.PENDING,
                )
            )
            return SpecialistAgentOutput(
                agent_name=self.name,
                status="degraded",
                findings=findings,
                missing_information=missing,
                latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            )

        scale_verified = geometry_analysis.scale_verified
        if not scale_verified:
            missing.append("Drawing scale is unverified; pathway widths cannot be confirmed.")

        is_raster_inferred = (
            geometry.units == "px"
            or geometry.scale.source_type == MeasurementSource.VISUALLY_INFERRED
        )
        if geometry_analysis.disconnected_rooms:
            rooms_str = ", ".join(geometry_analysis.disconnected_rooms)
            findings.append(
                Finding(
                    finding_id="circ_disconnected",
                    category=FindingCategory.CIRCULATION,
                    title="Rooms without documented door or opening connections",
                    description=(
                        f"Rooms ({rooms_str}) have no recorded door or opening in doors_and_openings."
                    ),
                    severity=Severity.MEDIUM if is_raster_inferred else Severity.HIGH,
                    confidence=0.4 if is_raster_inferred else 0.85,
                    evidence=[
                        make_evidence(
                            "geometry.doors_and_openings",
                            f"Rooms missing opening links: {rooms_str}",
                            verified=not is_raster_inferred,
                        )
                    ],
                    assumptions=(
                        ["Openings were visually inferred from an unverified raster image; some doors may be undetected."]
                        if is_raster_inferred
                        else []
                    ),
                    recommendation="Confirm door locations and swing directions for all enclosed rooms.",
                    requires_approval=not is_raster_inferred,
                    decision_status=DecisionStatus.PENDING,
                )
            )

        door_obstructed = [c for c in geometry_analysis.furniture_clearances if c.overlaps_door_swing]
        if door_obstructed:
            names = ", ".join(c.furniture_name for c in door_obstructed)
            findings.append(
                Finding(
                    finding_id="circ_door_swing",
                    category=FindingCategory.CIRCULATION,
                    title="Door swing intersects furniture footprint",
                    description=f"Door swing polygon intersects furniture footprint(s): {names}.",
                    severity=Severity.HIGH,
                    confidence=0.9 if scale_verified else 0.45,
                    evidence=[
                        make_evidence(
                            "shapely.door_swing_intersection",
                            f"Intersecting furniture: {names}",
                            verified=scale_verified,
                        )
                    ],
                    assumptions=(
                        []
                        if scale_verified
                        else ["Scale is unverified; overlap is based on unscaled coordinates."]
                    ),
                    recommendation="Relocate obstructing furniture or reverse door swing direction.",
                    requires_approval=True,
                    decision_status=DecisionStatus.PENDING,
                )
            )

        tight_paths = (
            [
                c
                for c in geometry_analysis.furniture_clearances
                if c.min_perimeter_clearance.value is not None
                and c.min_perimeter_clearance.value < 0.85
            ]
            if geometry.units != "px"
            else []
        )
        if tight_paths:
            details = "; ".join(
                f"{c.furniture_name} in {c.room_id} ({c.min_perimeter_clearance.value} {c.min_perimeter_clearance.unit})"
                for c in tight_paths
            )
            findings.append(
                Finding(
                    finding_id="circ_narrow_clearance",
                    category=FindingCategory.CIRCULATION,
                    title="Potential narrow circulation clearance around furniture",
                    description=(
                        f"Computed perimeter clearance is below 0.85m for: {details}."
                        if scale_verified
                        else f"Unscaled coordinate clearance appears tight (<0.85 units) for: {details}."
                    ),
                    severity=Severity.HIGH if scale_verified else Severity.MEDIUM,
                    confidence=0.88 if scale_verified else 0.35,
                    evidence=[
                        make_evidence(
                            "shapely.perimeter_clearance",
                            details,
                            verified=scale_verified,
                        )
                    ],
                    assumptions=(
                        []
                        if scale_verified
                        else ["Drawing scale is unverified; cannot claim verified metric pinch points."]
                    ),
                    recommendation="Increase clear circulation width or resize/reposition furniture.",
                    requires_approval=True,
                    decision_status=DecisionStatus.PENDING,
                )
            )

        if structured_brief and any(
            "storage" in r.text.lower() for r in structured_brief.storage_requirements
        ):
            findings.append(
                Finding(
                    finding_id="circ_storage_tension",
                    category=FindingCategory.CIRCULATION,
                    title="Storage maximisation may narrow corridor width",
                    description=(
                        "Client brief requests maximum storage without narrow circulation; adding deep "
                        "corridor joinery risks reducing clear passage below comfortable thresholds."
                    ),
                    severity=Severity.MEDIUM,
                    confidence=0.8,
                    evidence=[
                        make_evidence(
                            "structured_brief.storage_requirements",
                            "Brief requests maximum storage without narrow circulation.",
                            verified=True,
                        )
                    ],
                    assumptions=["Full-height corridor cabinetry typically consumes 0.45m-0.60m depth."],
                    recommendation="Recess storage into room niches rather than narrowing main hallways.",
                    requires_approval=False,
                    decision_status=DecisionStatus.PENDING,
                )
            )

        return SpecialistAgentOutput(
            agent_name=self.name,
            status="completed",
            findings=findings,
            missing_information=missing,
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
        )
