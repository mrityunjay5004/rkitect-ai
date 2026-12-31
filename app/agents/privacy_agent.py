"""Privacy specialist agent."""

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


class PrivacyAgent:
    """Evaluates bedroom/bathroom visual and acoustic exposure from supplied geometry."""

    name = "privacy_agent"

    def analyze(
        self,
        structured_brief: StructuredBrief | None,
        geometry: ApartmentGeometry | None,
        geometry_analysis: GeometryAnalysisResult | None,
    ) -> SpecialistAgentOutput:
        start = time.perf_counter()
        findings: list[Finding] = []
        missing: list[str] = []

        if geometry is None or not geometry.doors_and_openings:
            missing.append("Door locations and room connections are required to verify bedroom privacy.")
            findings.append(
                Finding(
                    finding_id="priv_unverified",
                    category=FindingCategory.PRIVACY,
                    title="Bedroom privacy cannot be verified without door-connection geometry",
                    description=(
                        "Primary bedroom and secondary workspace privacy cannot be confirmed without "
                        "supplied door and corridor connection geometry."
                    ),
                    severity=Severity.MEDIUM,
                    confidence=0.8,
                    evidence=[
                        make_evidence(
                            "geometry.doors_and_openings",
                            "No door connection data supplied.",
                            verified=True,
                        )
                    ],
                    assumptions=["Privacy buffering is assumed unverified pending plan door layout."],
                    recommendation="Provide door locations to confirm bedroom separation from living areas.",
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
        public_ids = {
            rid
            for rid, lbl in room_labels.items()
            if any(k in lbl for k in ("living", "dining", "kitchen", "entry"))
        }
        private_ids = {
            rid
            for rid, lbl in room_labels.items()
            if any(k in lbl for k in ("bedroom", "primary", "bath", "study"))
        }

        is_raster_inferred = (
            geometry.units == "px"
            or geometry.scale.source_type == MeasurementSource.VISUALLY_INFERRED
        )
        if is_raster_inferred:
            findings.append(
                Finding(
                    finding_id="priv_raster_candidates",
                    category=FindingCategory.PRIVACY,
                    title="Candidate door openings from raster image require architect confirmation",
                    description=(
                        f"{len(geometry.doors_and_openings)} candidate opening(s) were visually inferred "
                        "from an unverified raster image. No direct-visibility or privacy-exposure conclusion "
                        "is drawn until door locations and receiving rooms are confirmed on a scaled plan."
                    ),
                    severity=Severity.INFO,
                    confidence=0.35,
                    evidence=[
                        make_evidence(
                            "geometry.doors_and_openings",
                            f"{len(geometry.doors_and_openings)} VISUALLY_INFERRED candidate opening(s).",
                            verified=False,
                        )
                    ],
                    assumptions=[
                        "Raster door associations are unverified and may misassign adjacent rooms."
                    ],
                    recommendation="Confirm exact door swing directions and room connections on a verified plan.",
                    requires_approval=False,
                    decision_status=DecisionStatus.PENDING,
                )
            )
        else:
            for opening in geometry.doors_and_openings:
                connected = set(opening.connects_rooms)
                pub_hit = connected & public_ids
                priv_hit = connected & private_ids
                if pub_hit and priv_hit:
                    pub_names = ", ".join(room_labels[r] for r in pub_hit)
                    priv_names = ", ".join(room_labels[r] for r in priv_hit)
                    findings.append(
                        Finding(
                            finding_id=f"priv_direct_{opening.opening_id}",
                            category=FindingCategory.PRIVACY,
                            title=f"Direct door exposure between {priv_names} and {pub_names}",
                            description=(
                                f"Opening '{opening.opening_id}' connects '{priv_names}' directly to '{pub_names}' "
                                "without an intermediate hallway or privacy vestibule."
                            ),
                            severity=Severity.HIGH,
                            confidence=0.9,
                            evidence=[
                                make_evidence(
                                    f"geometry.doors_and_openings.{opening.opening_id}",
                                    f"Connects {opening.connects_rooms}",
                                    verified=True,
                                )
                            ],
                            assumptions=[
                                "Acoustic and visual exposure depends on door solid-core rating and swing direction."
                            ],
                            recommendation=(
                                "Introduce a short privacy lobby/corridor buffer or reorient the door swing "
                                "away from main living sightlines."
                            ),
                            requires_approval=True,
                            decision_status=DecisionStatus.PENDING,
                        )
                    )

        if structured_brief and any(
            "bedroom 2" in a.term.lower() or "study" in a.term.lower()
            for a in structured_brief.ambiguities
        ):
            findings.append(
                Finding(
                    finding_id="priv_wfh_guest_conflict",
                    category=FindingCategory.PRIVACY,
                    title="Dual-use Bedroom 2 / Study acoustic and visual privacy risk",
                    description=(
                        "Using one secondary room for both daily work-from-home calls and occasional "
                        "overnight parent visits creates competing privacy expectations."
                    ),
                    severity=Severity.MEDIUM,
                    confidence=0.85,
                    evidence=[
                        make_evidence(
                            "structured_brief.ambiguities",
                            "Room labelled 'Bedroom 2 / Study' with WFH + parent hosting brief.",
                            verified=True,
                        )
                    ],
                    assumptions=["Assumes work-from-home calls require acoustic separation."],
                    recommendation="Clarify primary room role and consider acoustic door seals or zoning.",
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
