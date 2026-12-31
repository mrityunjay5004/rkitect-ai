"""Adjacency specialist agent."""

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


class AdjacencyAgent:
    """Evaluates functional room relationships and brief-driven spatial adjacencies."""

    name = "adjacency_agent"

    def analyze(
        self,
        structured_brief: StructuredBrief | None,
        geometry: ApartmentGeometry | None,
        geometry_analysis: GeometryAnalysisResult | None,
    ) -> SpecialistAgentOutput:
        start = time.perf_counter()
        findings: list[Finding] = []
        missing: list[str] = []

        if geometry is None or geometry_analysis is None or not geometry.rooms:
            missing.append("Room polygons and adjacency edges are required for topological analysis.")
            findings.append(
                Finding(
                    finding_id="adj_no_rooms",
                    category=FindingCategory.ADJACENCY,
                    title="Room adjacency cannot be verified without room geometry",
                    description="No room polygons were provided to verify kitchen, dining, living, and bedroom relationships.",
                    severity=Severity.MEDIUM,
                    confidence=0.8,
                    evidence=[
                        make_evidence("geometry.rooms", "No room geometry supplied.", verified=True)
                    ],
                    assumptions=["Adjacency relationships remain unverified."],
                    recommendation="Supply room polygons and door connections to verify spatial zoning.",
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

        room_labels = {r.room_id: (r.label or r.room_id).lower() for r in geometry.rooms}
        edges = geometry_analysis.derived_adjacencies
        adj_map: dict[str, set[str]] = {rid: set() for rid in room_labels}
        edge_verified_map: dict[tuple[str, str], bool] = {}
        is_raster_inferred = (
            geometry.units == "px"
            or geometry.scale.source_type == MeasurementSource.VISUALLY_INFERRED
        )
        for edge in edges:
            adj_map.setdefault(edge.room_a, set()).add(edge.room_b)
            adj_map.setdefault(edge.room_b, set()).add(edge.room_a)
            pair = tuple(sorted((edge.room_a, edge.room_b)))
            edge_is_verified = (
                not is_raster_inferred
                and edge.source_type
                not in (MeasurementSource.VISUALLY_INFERRED, MeasurementSource.UNKNOWN)
            )
            edge_verified_map[pair] = edge_verified_map.get(pair, False) or edge_is_verified

        kitchens = [rid for rid, lbl in room_labels.items() if "kitchen" in lbl]
        livings = [rid for rid, lbl in room_labels.items() if "living" in lbl]
        dinings = [rid for rid, lbl in room_labels.items() if "dining" in lbl]
        primaries = [rid for rid, lbl in room_labels.items() if "primary" in lbl]

        # Check kitchen <-> living/dining adjacency
        if is_raster_inferred:
            findings.append(
                Finding(
                    finding_id="adj_raster_unverified",
                    category=FindingCategory.ADJACENCY,
                    title="Raster-derived room adjacencies require architect confirmation",
                    description=(
                        f"{len(edges)} candidate adjacency edge(s) were visually inferred from an unverified "
                        "raster image. No confirmed exposure, isolation, or shared-wall claims are made."
                    ),
                    severity=Severity.INFO,
                    confidence=0.35,
                    evidence=[
                        make_evidence(
                            "shapely.derived_adjacencies",
                            f"{len(edges)} VISUALLY_INFERRED raster edge(s).",
                            verified=False,
                        )
                    ],
                    assumptions=[
                        "Raster room connections are unverified and may omit or misassign openings."
                    ],
                    recommendation="Confirm kitchen, social, and bedroom adjacencies on a verified scaled plan.",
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

        if kitchens and (livings or dinings):
            k_id = kitchens[0]
            social_ids = set(livings + dinings)
            connected_social = adj_map.get(k_id, set()) & social_ids
            if not connected_social:
                findings.append(
                    Finding(
                        finding_id="adj_kitchen_isolated",
                        category=FindingCategory.ADJACENCY,
                        title="Kitchen lacks direct adjacency to living/dining zone",
                        description=(
                            "Supplied geometry shows no shared wall or opening between the kitchen and "
                            "living/dining spaces, conflicting with the brief's visual connection goal."
                            + (
                                " Note: raster adjacency is VISUALLY_INFERRED and incomplete without verified geometry."
                                if is_raster_inferred
                                else ""
                            )
                        ),
                        severity=Severity.MEDIUM if is_raster_inferred else Severity.HIGH,
                        confidence=0.4 if is_raster_inferred else 0.85,
                        evidence=[
                            make_evidence(
                                "shapely.derived_adjacencies",
                                f"Kitchen ({k_id}) adjacent to {sorted(adj_map.get(k_id, set()))}",
                                verified=not is_raster_inferred,
                            )
                        ],
                        assumptions=(
                            ["Raster-inferred openings may omit unlabelled or faint connections."]
                            if is_raster_inferred
                            else []
                        ),
                        recommendation="Relocate kitchen or introduce a partially screened opening toward dining/living.",
                        requires_approval=not is_raster_inferred,
                        decision_status=DecisionStatus.PENDING,
                    )
                )
            elif structured_brief and (
                any("not fully exposed" in r.text.lower() for r in structured_brief.requirements)
                or any("kitchen" in c.title.lower() for c in structured_brief.contradictions)
            ):
                any_verified_social = any(
                    edge_verified_map.get(tuple(sorted((k_id, sid))), False)
                    for sid in connected_social
                )
                findings.append(
                    Finding(
                        finding_id="adj_kitchen_exposure",
                        category=FindingCategory.ADJACENCY,
                        title="Kitchen–living connection requires partial visual screening",
                        description=(
                            "Kitchen is directly adjacent to the social zone; without a partial nib wall, "
                            "peninsula, or glazed screen, prep areas may feel fully exposed."
                        ),
                        severity=Severity.MEDIUM,
                        confidence=0.85 if any_verified_social else 0.45,
                        evidence=[
                            make_evidence(
                                "shapely.derived_adjacencies",
                                f"Kitchen ({k_id}) shares boundary/opening with social zone.",
                                verified=any_verified_social,
                            )
                        ],
                        assumptions=(
                            ["Assumes open-plan boundary without full-height partition."]
                            if any_verified_social
                            else [
                                "Adjacency was visually inferred from unverified raster geometry.",
                                "Assumes open-plan boundary without full-height partition.",
                            ]
                        ),
                        recommendation="Add partial-height joinery or sliding glazed screen to balance connection and concealment.",
                        requires_approval=any_verified_social,
                        decision_status=DecisionStatus.PENDING,
                    )
                )

        # Check primary bedroom sharing wall with kitchen (acoustic/service noise)
        if primaries and kitchens:
            p_id, k_id = primaries[0], kitchens[0]
            if k_id in adj_map.get(p_id, set()):
                pk_verified = edge_verified_map.get(tuple(sorted((p_id, k_id))), False)
                findings.append(
                    Finding(
                        finding_id="adj_primary_kitchen_wall",
                        category=FindingCategory.ADJACENCY,
                        title="Primary bedroom shares boundary with kitchen",
                        description=(
                            "Primary bedroom is directly adjacent to the kitchen, creating potential "
                            "appliance and plumbing noise transfer into a private sleeping zone."
                        ),
                        severity=Severity.MEDIUM,
                        confidence=0.85 if pk_verified else 0.45,
                        evidence=[
                            make_evidence(
                                "shapely.derived_adjacencies",
                                f"Shared boundary between {p_id} and {k_id}.",
                                verified=pk_verified,
                            )
                        ],
                        assumptions=(
                            ["Acoustic wall rating is not supplied."]
                            if pk_verified
                            else [
                                "Adjacency was visually inferred from unverified raster geometry.",
                                "Acoustic wall rating is not supplied.",
                            ]
                        ),
                        recommendation="Buffer the shared wall with wardrobe joinery or acoustic insulation.",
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
