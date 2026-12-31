"""Strict Pydantic v2 data contracts for requests, brief extraction, findings, and responses."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.models.enums import (
    DecisionStatus,
    EpistemicStatus,
    FindingCategory,
    MeasurementSource,
    QuestionPriority,
    ReviewStatus,
    Severity,
)

SPECULATIVE_SOURCE_KEYWORDS = (
    "assumed",
    "assumption",
    "inferred",
    "guess",
    "speculated",
    "estimated without",
    "typical default",
    "not provided",
)


def _validate_verified_grounding(
    status: EpistemicStatus, source: str, confidence: float, label: str
) -> None:
    """Prevent assumptions or low-confidence guesses from being marked VERIFIED."""
    if status != EpistemicStatus.VERIFIED:
        return
    lowered_source = source.strip().lower()
    if any(keyword in lowered_source for keyword in SPECULATIVE_SOURCE_KEYWORDS):
        raise ValueError(
            f"{label} cannot be marked VERIFIED when its source is speculative ('{source}')."
        )
    if confidence < 0.5:
        raise ValueError(
            f"{label} cannot be marked VERIFIED with confidence below 0.5 ({confidence})."
        )


class SourcedDimension(BaseModel):
    """Numeric geometric measurement with provenance and verification status."""

    value: float | None = Field(default=None, ge=0)
    unit: str = "m"
    source_type: MeasurementSource = MeasurementSource.UNKNOWN
    source: str = Field(default="Not supplied", min_length=1)
    verified: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_measurement_grounding(self) -> "SourcedDimension":
        if self.source_type == MeasurementSource.UNKNOWN and self.value is not None:
            raise ValueError("Measurement value must be None when source_type is UNKNOWN.")
        if self.source_type == MeasurementSource.VISUALLY_INFERRED and self.verified:
            raise ValueError("Visually inferred measurements cannot be marked verified.")
        if self.source_type == MeasurementSource.UNKNOWN and self.verified:
            raise ValueError("Unknown measurements cannot be marked verified.")
        return self


class ScaleInfo(BaseModel):
    """Drawing scale metadata and verification state."""

    scale_ratio: str | None = None
    pixels_per_meter: float | None = Field(default=None, gt=0)
    verified: bool = False
    source_type: MeasurementSource = MeasurementSource.UNKNOWN
    source: str = "Not supplied"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class RoomGeometry(BaseModel):
    """Structured geometric representation of a room."""

    room_id: str = Field(..., min_length=1)
    label: str | None = None
    polygon: list[tuple[float, float]] = Field(..., min_length=3)
    area_sqm: SourcedDimension | None = None
    has_window: bool | None = None
    is_private: bool | None = None


class OpeningGeometry(BaseModel):
    """Door or archway connecting rooms or exterior."""

    opening_id: str = Field(..., min_length=1)
    kind: Literal["door", "opening", "archway"] = "door"
    connects_rooms: list[str] = Field(default_factory=list)
    position: tuple[float, float] | None = None
    width: SourcedDimension | None = None
    swing_polygon: list[tuple[float, float]] | None = None


class WindowGeometry(BaseModel):
    """Window opening with optional orientation and sill height."""

    window_id: str = Field(..., min_length=1)
    room_id: str = Field(..., min_length=1)
    wall_orientation: str | None = None
    position: tuple[float, float] | None = None
    width: SourcedDimension | None = None
    sill_height: SourcedDimension | None = None


class FurnitureFootprint(BaseModel):
    """Furniture footprint polygon with provenance."""

    furniture_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    room_id: str | None = None
    polygon: list[tuple[float, float]] = Field(..., min_length=3)
    source_type: MeasurementSource = MeasurementSource.USER_PROVIDED
    source: str = "Structured geometry"
    verified: bool = False


class RoomAdjacencyEdge(BaseModel):
    """Topological or visual connection between two rooms."""

    room_a: str = Field(..., min_length=1)
    room_b: str = Field(..., min_length=1)
    connection_type: Literal["door", "opening", "shared_wall", "visual"] = "shared_wall"
    source_type: MeasurementSource = MeasurementSource.DERIVED


class ApartmentGeometry(BaseModel):
    """Complete structured floor-plan geometry contract."""

    boundary: list[tuple[float, float]] = Field(default_factory=list)
    units: str = "m"
    north_direction: str | None = None
    north_source_type: MeasurementSource = MeasurementSource.UNKNOWN
    scale: ScaleInfo = Field(default_factory=ScaleInfo)
    rooms: list[RoomGeometry] = Field(default_factory=list)
    doors_and_openings: list[OpeningGeometry] = Field(default_factory=list)
    windows: list[WindowGeometry] = Field(default_factory=list)
    furniture: list[FurnitureFootprint] = Field(default_factory=list)
    adjacencies: list[RoomAdjacencyEdge] = Field(default_factory=list)
    source_asset: str | None = None
    notes: list[str] = Field(default_factory=list)


class StructuredPlanRoom(BaseModel):
    """Optional structured representation of a single room on a floor plan."""

    room_id: str = Field(..., min_length=1)
    label: str | None = None
    area_sqm: float | None = Field(default=None, gt=0)
    polygon: list[list[float]] | None = None
    has_window: bool | None = None


class StructuredPlanData(BaseModel):
    """Optional structured floor-plan geometry supplied by the caller."""

    total_area_sqm: float | None = Field(default=None, gt=0)
    scale_verified: bool = False
    north_direction: str | None = None
    rooms: list[StructuredPlanRoom] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ReviewRequest(BaseModel):
    """Input payload to initiate an architectural design review."""

    brief: str = Field(..., min_length=10, max_length=10000)
    constraints: list[str] = Field(default_factory=list)
    plan_file_name: str | None = None
    structured_plan_data: StructuredPlanData | None = None
    apartment_geometry: ApartmentGeometry | None = None
    run_full_review: bool = False

    @field_validator("brief")
    @classmethod
    def brief_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("Brief must contain at least 10 non-whitespace characters.")
        return cleaned

    @field_validator("constraints")
    @classmethod
    def clean_constraints(cls, values: list[str]) -> list[str]:
        return [item.strip() for item in values if item and item.strip()]


class EvidenceItem(BaseModel):
    """Traceable evidence backing a finding."""

    source: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)
    verified: bool = False


class Finding(BaseModel):
    """Individual specialist architectural finding with grounding."""

    finding_id: str = Field(..., min_length=1)
    category: FindingCategory
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    severity: Severity
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    recommendation: str = Field(..., min_length=1)
    requires_approval: bool = False
    decision_status: DecisionStatus = DecisionStatus.PENDING

    @model_validator(mode="after")
    def require_evidence_or_assumptions(self) -> "Finding":
        if not self.evidence and not self.assumptions:
            raise ValueError(
                "Every finding must include at least one evidence item or named assumption."
            )
        return self


class SourcedAreaMeasurement(BaseModel):
    """Apartment area value with epistemic classification and provenance."""

    value: float | None = Field(default=None, gt=0)
    unit: str = "sq m"
    is_approximate: bool = False
    status: EpistemicStatus = EpistemicStatus.UNKNOWN
    source: str = Field(..., min_length=1)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_grounding(self) -> "SourcedAreaMeasurement":
        if self.status == EpistemicStatus.UNKNOWN and self.value is not None:
            raise ValueError("Area value must be None when status is UNKNOWN.")
        _validate_verified_grounding(self.status, self.source, self.confidence, "area_sqm")
        return self


class SourcedCount(BaseModel):
    """Extracted integer count (e.g., bedrooms, bathrooms) with provenance."""

    value: int | None = Field(default=None, ge=0)
    status: EpistemicStatus = EpistemicStatus.UNKNOWN
    source: str = Field(..., min_length=1)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_grounding(self) -> "SourcedCount":
        if self.status == EpistemicStatus.UNKNOWN and self.value is not None:
            raise ValueError("Count value must be None when status is UNKNOWN.")
        _validate_verified_grounding(self.status, self.source, self.confidence, "count")
        return self


class ExtractedItem(BaseModel):
    """Single sourced requirement, preference, or constraint from the brief."""

    text: str = Field(..., min_length=1)
    status: EpistemicStatus = EpistemicStatus.VERIFIED
    source: str = Field(..., min_length=1)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_grounding(self) -> "ExtractedItem":
        _validate_verified_grounding(self.status, self.source, self.confidence, "extracted_item")
        return self


class ExtractedSpace(BaseModel):
    """Room or functional zone mentioned in the brief or constraints."""

    name: str = Field(..., min_length=1)
    intended_uses: list[str] = Field(default_factory=list)
    status: EpistemicStatus = EpistemicStatus.VERIFIED
    source: str = Field(..., min_length=1)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    is_ambiguous: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def validate_grounding(self) -> "ExtractedSpace":
        _validate_verified_grounding(self.status, self.source, self.confidence, "extracted_space")
        return self


class UncertaintyItem(BaseModel):
    """Explicitly surfaced missing or assumed architectural information."""

    uncertainty_id: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    status: Literal[EpistemicStatus.ASSUMED, EpistemicStatus.UNKNOWN] = EpistemicStatus.UNKNOWN
    description: str = Field(..., min_length=1)
    impact: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class AmbiguityItem(BaseModel):
    """Ambiguous label or underspecified client statement."""

    ambiguity_id: str = Field(..., min_length=1)
    term: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    status: EpistemicStatus = EpistemicStatus.UNKNOWN
    source: str = Field(..., min_length=1)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class BriefContradiction(BaseModel):
    """Detected spatial or functional trade-off in the brief or constraints."""

    contradiction_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    conflicting_requirements: list[str] = Field(default_factory=list)
    why_competing: str = Field(..., min_length=1)
    additional_info_needed: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    severity: Severity = Severity.MEDIUM
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class ClarificationQuestion(BaseModel):
    """Prioritised question needed before high-confidence architectural analysis."""

    question_id: str = Field(..., min_length=1)
    priority: QuestionPriority = QuestionPriority.HIGH
    priority_rank: int = Field(default=1, ge=1)
    question: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    related_to: str = Field(..., min_length=1)
    blocks_high_confidence_analysis: bool = True


def _coerce_extracted_items(raw: Any) -> list[Any]:
    """Allow plain string lists for backward compatibility with Milestone 1 payloads."""
    if not isinstance(raw, list):
        return raw
    coerced: list[Any] = []
    for item in raw:
        if isinstance(item, str):
            coerced.append(
                {
                    "text": item,
                    "status": EpistemicStatus.UNKNOWN.value,
                    "source": "Unstructured input",
                    "confidence": 0.5,
                }
            )
        else:
            coerced.append(item)
    return coerced


class StructuredBrief(BaseModel):
    """Structured extraction from the client's unstructured brief and constraints."""

    project_type: str = "Unspecified residential project"
    project_type_source: str = "Client brief"
    project_type_status: EpistemicStatus = EpistemicStatus.UNKNOWN
    project_type_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    area_sqm: SourcedAreaMeasurement | None = None
    bedrooms: SourcedCount | None = None
    bathrooms: SourcedCount | None = None

    spaces: list[ExtractedSpace] = Field(default_factory=list)
    occupants_and_lifestyle: list[ExtractedItem] = Field(default_factory=list)
    furniture_requirements: list[ExtractedItem] = Field(default_factory=list)
    privacy_requirements: list[ExtractedItem] = Field(default_factory=list)
    circulation_requirements: list[ExtractedItem] = Field(default_factory=list)
    daylight_requirements: list[ExtractedItem] = Field(default_factory=list)
    storage_requirements: list[ExtractedItem] = Field(default_factory=list)

    requirements: list[ExtractedItem] = Field(default_factory=list)
    preferences: list[ExtractedItem] = Field(default_factory=list)
    constraints: list[ExtractedItem] = Field(default_factory=list)

    missing_information: list[UncertaintyItem] = Field(default_factory=list)
    ambiguities: list[AmbiguityItem] = Field(default_factory=list)
    contradictions: list[BriefContradiction] = Field(default_factory=list)
    clarification_questions: list[ClarificationQuestion] = Field(default_factory=list)

    extraction_mode: str = "gemini"

    # Milestone 1 backward-compatible summary fields
    spaces_requested: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)

    @field_validator("requirements", "preferences", "constraints", mode="before")
    @classmethod
    def normalize_item_lists(cls, value: Any) -> list[Any]:
        return _coerce_extracted_items(value)


class ContradictionItem(BaseModel):
    """Detected contradiction or trade-off in brief or constraints."""

    contradiction_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    sources: list[str] = Field(default_factory=list)
    severity: Severity


class AgentDisagreement(BaseModel):
    """Recorded disagreement between specialist agents and its resolution."""

    topic: str = Field(..., min_length=1)
    agents_involved: list[str] = Field(default_factory=list)
    positions: dict[str, str] = Field(default_factory=dict)
    resolution_strategy: str = Field(..., min_length=1)


class ApprovalItem(BaseModel):
    """High-impact recommendation awaiting human architect decision."""

    finding_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    recommendation: str = Field(..., min_length=1)
    severity: Severity
    decision_status: DecisionStatus = DecisionStatus.PENDING
    reviewer_note: str | None = None


class SynthesisResult(BaseModel):
    """Final combined assessment across specialist agents."""

    summary: str = Field(..., min_length=1)
    overall_risk_level: Severity
    next_actions: list[str] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    """Structured, safe error entry returned in review responses."""

    code: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    stage: str | None = None


class SpecialistAgentOutput(BaseModel):
    """Structured output returned by an individual specialist agent."""

    agent_name: str = Field(..., min_length=1)
    status: Literal["completed", "degraded", "skipped", "failed"] = "completed"
    findings: list[Finding] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    latency_ms: int = Field(default=0, ge=0)
    error: ErrorDetail | None = None


class AgentEventSchema(BaseModel):
    """Publicly safe execution trace event for observability."""

    agent_name: str
    event_type: str
    latency_ms: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ReviewResponse(BaseModel):
    """Full response contract for a review run."""

    run_id: str
    status: ReviewStatus
    structured_brief: StructuredBrief | None = None
    missing_information: list[str] = Field(default_factory=list)
    uncertainties: list[UncertaintyItem] = Field(default_factory=list)
    contradictions: list[ContradictionItem] = Field(default_factory=list)
    clarification_questions: list[ClarificationQuestion] = Field(default_factory=list)
    specialist_findings: list[Finding] = Field(default_factory=list)
    agent_disagreements: list[AgentDisagreement] = Field(default_factory=list)
    synthesis: SynthesisResult | None = None
    approval_items: list[ApprovalItem] = Field(default_factory=list)
    agent_execution_statuses: dict[str, str] = Field(default_factory=dict)
    execution_events: list[AgentEventSchema] = Field(default_factory=list)
    plan_ingestion_summary: dict[str, Any] | None = None
    errors: list[ErrorDetail] = Field(default_factory=list)


class DecisionRequest(BaseModel):
    """Payload to accept or reject a recommendation requiring human approval."""

    finding_id: str = Field(..., min_length=1)
    decision: Literal[DecisionStatus.ACCEPTED, DecisionStatus.REJECTED]
    reviewer_note: str | None = Field(default=None, max_length=2000)


class DecisionResponse(BaseModel):
    """Confirmation of a recorded approval decision."""

    run_id: str
    finding_id: str
    decision_status: DecisionStatus
    reviewer_note: str | None = None
    updated_at: datetime


class HealthResponse(BaseModel):
    """Health check response reporting application and database status."""

    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    database: Literal["connected", "disconnected"]
    timestamp: datetime
