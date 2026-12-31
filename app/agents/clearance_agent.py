"""Furniture clearance specialist agent."""

import time

from app.models.enums import DecisionStatus, FindingCategory, Severity
from app.models.schemas import (
    ApartmentGeometry,
    Finding,
    SpecialistAgentOutput,
    StructuredBrief,
)
from app.tools.evidence import make_evidence
from app.tools.geometry import GeometryAnalysisResult


class ClearanceAgent:
    """Analyses furniture footprints, overlaps, and spatial clearances without inventing dimensions."""

    name = "clearance_agent"

    def analyze(
        self,
        structured_brief: StructuredBrief | None,
        geometry: ApartmentGeometry | None,
        geometry_analysis: GeometryAnalysisResult | None,
    ) -> SpecialistAgentOutput:
        start = time.perf_counter()
        findings: list[Finding] = []
        missing: list[str] = []

        if geometry is None or not geometry.furniture:
            missing.append("Furniture footprint polygons are not supplied.")
            findings.append(
                Finding(
                    finding_id="clear_no_footprints",
                    category=FindingCategory.CLEARANCE,
                    title="Furniture clearances cannot be verified without footprint dimensions",
                    description=(
                        "Requested furniture (such as an eight-seat dining table) cannot be checked "
                        "for spatial fit without supplied furniture footprints and verified room dimensions."
                    ),
                    severity=Severity.MEDIUM,
                    confidence=0.85,
                    evidence=[
                        make_evidence(
                            "geometry.furniture",
                            "No furniture footprints supplied.",
                            verified=True,
                        )
                    ],
                    assumptions=["No furniture dimensions invented."],
                    recommendation="Supply scaled furniture footprints or target dimensions before sign-off.",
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

        scale_verified = bool(geometry_analysis and geometry_analysis.scale_verified)
        if not scale_verified:
            missing.append("Scale is unverified; clearance measurements cannot be confirmed.")

        if geometry_analysis and geometry_analysis.furniture_overlaps:
            for idx, ov in enumerate(geometry_analysis.furniture_overlaps, start=1):
                findings.append(
                    Finding(
                        finding_id=f"clear_overlap_{idx:03d}",
                        category=FindingCategory.CLEARANCE,
                        title=f"Overlapping furniture footprints: {ov.furniture_a} and {ov.furniture_b}",
                        description=(
                            f"Shapely intersection detected between '{ov.furniture_a}' and '{ov.furniture_b}' "
                            f"(overlap area: {ov.overlap_area} sq {geometry.units})."
                        ),
                        severity=Severity.CRITICAL if scale_verified else Severity.HIGH,
                        confidence=0.95 if scale_verified else 0.5,
                        evidence=[
                            make_evidence(
                                "shapely.furniture_overlap",
                                f"{ov.furniture_a} intersects {ov.furniture_b} (area={ov.overlap_area})",
                                verified=scale_verified,
                            )
                        ],
                        assumptions=(
                            []
                            if scale_verified
                            else ["Scale is unverified; overlap detected in unscaled coordinate space."]
                        ),
                        recommendation="Resize, relocate, or replace overlapping furniture items.",
                        requires_approval=True,
                        decision_status=DecisionStatus.PENDING,
                    )
                )

        if geometry_analysis and geometry.units != "px":
            tight_items = [
                c
                for c in geometry_analysis.furniture_clearances
                if c.min_perimeter_clearance.value is not None
                and c.min_perimeter_clearance.value < 0.75
            ]
            if tight_items:
                summary = "; ".join(
                    f"{c.furniture_name} ({c.min_perimeter_clearance.value} {c.min_perimeter_clearance.unit})"
                    for c in tight_items
                )
                findings.append(
                    Finding(
                        finding_id="clear_tight_pullout",
                        category=FindingCategory.CLEARANCE,
                        title="Insufficient chair/access clearance around furniture",
                        description=(
                            f"Perimeter clearance below 0.75m detected for: {summary}."
                            if scale_verified
                            else f"Unscaled clearance below 0.75 units detected for: {summary}."
                        ),
                        severity=Severity.HIGH if scale_verified else Severity.MEDIUM,
                        confidence=0.9 if scale_verified else 0.4,
                        evidence=[
                            make_evidence(
                                "shapely.furniture_clearance",
                                summary,
                                verified=scale_verified,
                            )
                        ],
                        assumptions=(
                            []
                            if scale_verified
                            else ["Scale is unverified; exact meter pull-out clearance cannot be confirmed."]
                        ),
                        recommendation="Use an extendable dining table or adjust room proportions to restore >=0.9m pull-out clearance.",
                        requires_approval=True,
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
