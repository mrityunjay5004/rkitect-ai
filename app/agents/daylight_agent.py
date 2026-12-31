"""Daylight specialist agent."""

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


class DaylightAgent:
    """Evaluates window coverage and orientation while enforcing daylight uncertainty rules."""

    name = "daylight_agent"

    def analyze(
        self,
        structured_brief: StructuredBrief | None,
        geometry: ApartmentGeometry | None,
        geometry_analysis: GeometryAnalysisResult | None,
    ) -> SpecialistAgentOutput:
        start = time.perf_counter()
        findings: list[Finding] = []
        missing: list[str] = []

        north_missing = (
            geometry is None
            or not geometry.north_direction
            or geometry.north_source_type
            in (MeasurementSource.UNKNOWN, MeasurementSource.VISUALLY_INFERRED)
        )
        if north_missing:
            missing.append("North direction is not supplied.")

        sills_missing = geometry is None or not any(
            w.sill_height is not None and w.sill_height.value is not None
            for w in geometry.windows
        )
        if sills_missing:
            missing.append("Window sill heights are not supplied.")

        neighbour_missing = True
        if structured_brief:
            neighbour_missing = any(
                "neighbour" in u.topic.lower() or "neighbor" in u.topic.lower()
                for u in structured_brief.missing_information
            )
            if not neighbour_missing:
                # Check constraints text if not explicitly flagged
                neighbour_missing = not any(
                    "neighbour" in c.text.lower() and "height" in c.text.lower()
                    for c in structured_brief.constraints
                )
        if neighbour_missing:
            missing.append("Neighbouring-building heights and setbacks are not supplied.")

        if north_missing or sills_missing or neighbour_missing:
            findings.append(
                Finding(
                    finding_id="daylight_unverifiable",
                    category=FindingCategory.DAYLIGHT,
                    title="Daylight and solar conditions cannot be verified",
                    description=(
                        "Verified daylight quality, solar gain, and overshadowing cannot be claimed "
                        f"because critical inputs are missing: {'; '.join(missing)}"
                    ),
                    severity=Severity.MEDIUM,
                    confidence=0.95,
                    evidence=[
                        make_evidence(
                            "daylight_prerequisites",
                            f"Missing daylight prerequisites: {', '.join(missing)}",
                            verified=True,
                        )
                    ],
                    assumptions=["No solar orientation or daylight lux values assumed."],
                    recommendation=(
                        "Confirm true north arrow, window sill heights, and neighbouring-building "
                        "heights/setbacks before relying on daylight assessments."
                    ),
                    requires_approval=False,
                    decision_status=DecisionStatus.PENDING,
                )
            )

        if geometry_analysis and geometry_analysis.windowless_rooms:
            is_raster_inferred = (
                geometry is not None
                and (
                    geometry.units == "px"
                    or geometry.scale.source_type == MeasurementSource.VISUALLY_INFERRED
                )
            )
            rooms_str = ", ".join(geometry_analysis.windowless_rooms)
            findings.append(
                Finding(
                    finding_id="daylight_windowless_rooms",
                    category=FindingCategory.DAYLIGHT,
                    title="Rooms without direct exterior windows in supplied geometry",
                    description=(
                        f"Supplied geometry indicates no windows assigned to: {rooms_str}. "
                        "Habitable rooms without direct windows rely on borrowed light or mechanical ventilation."
                    ),
                    severity=Severity.MEDIUM if is_raster_inferred else Severity.HIGH,
                    confidence=0.4 if is_raster_inferred else 0.85,
                    evidence=[
                        make_evidence(
                            "geometry.windows",
                            f"Rooms with zero window entries: {rooms_str}",
                            verified=not is_raster_inferred,
                        )
                    ],
                    assumptions=(
                        ["Window presence was visually inferred from an unverified raster image."]
                        if is_raster_inferred
                        else ["Assumes window list in supplied geometry is complete."]
                    ),
                    recommendation="Verify whether internal rooms are non-habitable or require borrowed daylight.",
                    requires_approval=not is_raster_inferred,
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
