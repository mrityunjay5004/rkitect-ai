"""Shared LangGraph workflow state definition."""

from typing import Any, TypedDict

from app.models.enums import ReviewStatus
from app.models.schemas import (
    AgentDisagreement,
    ApartmentGeometry,
    ApprovalItem,
    ErrorDetail,
    Finding,
    SpecialistAgentOutput,
    StructuredBrief,
    StructuredPlanData,
    SynthesisResult,
)
from app.tools.geometry import GeometryAnalysisResult
from app.tools.plan_parser import PlanParseResult


class ReviewGraphState(TypedDict, total=False):
    """Mutable shared state passed across LangGraph review nodes."""

    run_id: str
    brief: str
    constraints: list[str]
    plan_file_name: str | None
    plan_file_bytes: bytes | None
    structured_plan_data: StructuredPlanData | None
    apartment_geometry: ApartmentGeometry | None

    # Planner decisions
    run_plan_validation: bool
    run_geometry_processing: bool
    selected_specialists: list[str]
    planner_rationale: str

    # Stage outputs
    structured_brief: StructuredBrief | None
    plan_parse_result: PlanParseResult | None
    geometry_analysis: GeometryAnalysisResult | None
    specialist_outputs: list[SpecialistAgentOutput]
    specialist_findings: list[Finding]
    agent_disagreements: list[AgentDisagreement]
    escalations: list[str]
    synthesis: SynthesisResult | None
    approval_items: list[ApprovalItem]

    # Observability & lifecycle
    status: ReviewStatus
    agent_statuses: dict[str, str]
    events: list[dict[str, Any]]
    errors: list[ErrorDetail]
