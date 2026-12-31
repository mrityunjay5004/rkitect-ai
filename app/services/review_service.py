"""Service layer for managing review runs, brief extraction, LangGraph workflow, and approvals."""

import json
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.agents.brief_extractor import BriefExtractionError, BriefExtractor
from app.graph.workflow import build_review_workflow
from app.logging_config import get_logger
from app.models.db import AgentEvent, ApprovalDecision, ReviewRun, utc_now
from app.models.enums import DecisionStatus, ReviewStatus
from app.models.schemas import (
    AgentDisagreement,
    AgentEventSchema,
    ApartmentGeometry,
    ApprovalItem,
    ContradictionItem,
    DecisionRequest,
    DecisionResponse,
    ErrorDetail,
    Finding,
    ReviewRequest,
    ReviewResponse,
    StructuredBrief,
    StructuredPlanData,
    SynthesisResult,
)

logger = get_logger("rkitect.service")


class ReviewNotFoundError(Exception):
    """Raised when a review run ID does not exist."""


class FindingNotFoundError(Exception):
    """Raised when a finding ID is not found in a review run."""


class DuplicateDecisionError(Exception):
    """Raised when a finding has already received a final approval decision."""


def create_review_run(
    db: Session,
    payload: ReviewRequest,
    extractor: BriefExtractor | None = None,
    plan_file_bytes: bytes | None = None,
) -> ReviewResponse:
    """Persist a new review run and execute brief extraction or full workflow."""
    run_id = f"rev_{uuid.uuid4().hex[:12]}"
    plan_json = (
        payload.apartment_geometry.model_dump_json()
        if payload.apartment_geometry is not None
        else (
            payload.structured_plan_data.model_dump_json()
            if payload.structured_plan_data is not None
            else None
        )
    )

    record = ReviewRun(
        run_id=run_id,
        brief=payload.brief,
        constraints_json=json.dumps(payload.constraints),
        structured_plan_json=plan_json,
        plan_file_path=payload.plan_file_name,
        status=ReviewStatus.PENDING.value,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    should_run_workflow = (
        payload.run_full_review
        or payload.apartment_geometry is not None
        or payload.structured_plan_data is not None
        or plan_file_bytes is not None
    )
    if should_run_workflow:
        return run_full_review_workflow(
            db,
            run_id,
            extractor=extractor,
            plan_file_bytes=plan_file_bytes,
            plan_file_name=payload.plan_file_name,
        )

    return extract_brief_for_review(db, run_id, extractor=extractor)


def extract_brief_for_review(
    db: Session,
    run_id: str,
    extractor: BriefExtractor | None = None,
) -> ReviewResponse:
    """Run brief extraction for an existing review run and persist results safely."""
    record = db.get(ReviewRun, run_id)
    if record is None:
        raise ReviewNotFoundError(f"Review run '{run_id}' was not found.")

    brief_extractor = extractor or BriefExtractor()
    constraints: list[str] = json.loads(record.constraints_json)
    plan_data = _load_structured_plan_data(record.structured_plan_json)
    existing_errors = [
        ErrorDetail.model_validate(item) for item in json.loads(record.errors_json)
    ]

    try:
        result = brief_extractor.extract(record.brief, constraints, plan_data)
        structured_brief = result.structured_brief
        event_type = "extraction_completed"
        latency_ms: int | None = result.latency_ms
        event_payload: dict[str, Any] = {
            "used_gemini": result.used_gemini,
            "extraction_mode": structured_brief.extraction_mode,
            "warnings": result.warnings,
            "uncertainty_count": len(structured_brief.missing_information),
            "contradiction_count": len(structured_brief.contradictions),
            "question_count": len(structured_brief.clarification_questions),
        }
    except BriefExtractionError as exc:
        structured_brief = brief_extractor.build_fallback_brief(
            record.brief, constraints, plan_data
        )
        existing_errors.append(
            ErrorDetail(
                code=exc.code,
                message=exc.safe_message,
                stage="brief_extraction",
            )
        )
        event_type = "extraction_degraded"
        latency_ms = None
        event_payload = {
            "used_gemini": False,
            "extraction_mode": structured_brief.extraction_mode,
            "error_code": exc.code,
        }

    _persist_brief_fields(record, structured_brief, existing_errors)
    db.add(
        AgentEvent(
            run_id=run_id,
            agent_name="brief_extractor",
            event_type=event_type,
            payload_json=json.dumps(event_payload),
            latency_ms=latency_ms,
        )
    )
    db.commit()
    db.refresh(record)
    return _to_review_response(record)


def run_full_review_workflow(
    db: Session,
    run_id: str,
    extractor: BriefExtractor | None = None,
    plan_file_bytes: bytes | None = None,
    plan_file_name: str | None = None,
    specialists: dict[str, Any] | None = None,
) -> ReviewResponse:
    """Execute the full LangGraph multi-agent review workflow and persist all state."""
    record = db.get(ReviewRun, run_id)
    if record is None:
        raise ReviewNotFoundError(f"Review run '{run_id}' was not found.")

    constraints: list[str] = json.loads(record.constraints_json)
    apartment_geometry = _load_apartment_geometry(record.structured_plan_json)
    structured_plan_data = (
        None if apartment_geometry is not None else _load_structured_plan_data(record.structured_plan_json)
    )
    existing_brief = (
        StructuredBrief.model_validate_json(record.structured_brief_json)
        if record.structured_brief_json
        else None
    )

    workflow = build_review_workflow(brief_extractor=extractor, specialists=specialists)
    final_state = workflow.invoke(
        {
            "run_id": run_id,
            "brief": record.brief,
            "constraints": constraints,
            "plan_file_name": plan_file_name or record.plan_file_path,
            "plan_file_bytes": plan_file_bytes,
            "structured_plan_data": structured_plan_data,
            "apartment_geometry": apartment_geometry,
            "structured_brief": existing_brief,
            "agent_statuses": {},
            "events": [],
            "errors": [],
        }
    )

    structured_brief: StructuredBrief | None = final_state.get("structured_brief")
    errors: list[ErrorDetail] = final_state.get("errors", [])
    if structured_brief is not None:
        _persist_brief_fields(record, structured_brief, errors)
    else:
        record.errors_json = json.dumps([e.model_dump(mode="json") for e in errors])

    findings: list[Finding] = final_state.get("specialist_findings", [])
    disagreements: list[AgentDisagreement] = final_state.get("agent_disagreements", [])
    synthesis: SynthesisResult | None = final_state.get("synthesis")
    approval_items: list[ApprovalItem] = final_state.get("approval_items", [])
    final_status: ReviewStatus = final_state.get("status", ReviewStatus.COMPLETED)

    record.status = final_status.value
    record.specialist_findings_json = json.dumps([f.model_dump(mode="json") for f in findings])
    record.agent_disagreements_json = json.dumps(
        [d.model_dump(mode="json") for d in disagreements]
    )
    record.synthesis_json = synthesis.model_dump_json() if synthesis is not None else None
    record.approval_items_json = json.dumps(
        [a.model_dump(mode="json") for a in approval_items]
    )

    parse_res = final_state.get("plan_parse_result")
    plan_summary = (
        {
            "file_name": parse_res.file_name,
            "file_type": parse_res.file_type,
            "is_readable": parse_res.is_readable,
            "scale_verified": parse_res.scale_verified,
            "warnings": parse_res.warnings,
        }
        if parse_res is not None
        else None
    )
    record.plan_ingestion_summary_json = (
        json.dumps(plan_summary) if plan_summary is not None else None
    )
    record.updated_at = utc_now()

    for ev in final_state.get("events", []):
        db.add(
            AgentEvent(
                run_id=run_id,
                agent_name=ev["agent_name"],
                event_type=ev["event_type"],
                payload_json=json.dumps(ev.get("payload", {})),
                latency_ms=ev.get("latency_ms"),
            )
        )
        logger.info(
            "Agent stage event",
            extra={
                "run_id": run_id,
                "agent_name": ev["agent_name"],
                "status": ev["event_type"],
                "latency_ms": ev.get("latency_ms"),
            },
        )

    logger.info(
        "Workflow run finished",
        extra={
            "run_id": run_id,
            "status": final_status.value,
            "agent_name": "workflow",
        },
    )

    db.commit()
    db.refresh(record)

    return _to_review_response(
        record,
        agent_execution_statuses=final_state.get("agent_statuses", {}),
        plan_ingestion_summary=plan_summary,
    )


def get_review_run(db: Session, run_id: str) -> ReviewResponse:
    """Retrieve a persisted review run by ID."""
    record = db.get(ReviewRun, run_id)
    if record is None:
        raise ReviewNotFoundError(f"Review run '{run_id}' was not found.")
    return _to_review_response(record)


def record_approval_decision(
    db: Session, run_id: str, payload: DecisionRequest
) -> DecisionResponse:
    """Record a human architect's accept/reject decision for a finding."""
    record = db.get(ReviewRun, run_id)
    if record is None:
        raise ReviewNotFoundError(f"Review run '{run_id}' was not found.")

    findings = [Finding.model_validate(item) for item in json.loads(record.specialist_findings_json)]
    approvals = [ApprovalItem.model_validate(item) for item in json.loads(record.approval_items_json)]

    matched = False
    for finding in findings:
        if finding.finding_id == payload.finding_id:
            if finding.decision_status != DecisionStatus.PENDING:
                raise DuplicateDecisionError(
                    f"Finding '{payload.finding_id}' already has decision '{finding.decision_status.value}'."
                )
            finding.decision_status = payload.decision
            matched = True

    for item in approvals:
        if item.finding_id == payload.finding_id:
            if item.decision_status != DecisionStatus.PENDING:
                raise DuplicateDecisionError(
                    f"Approval item '{payload.finding_id}' already has decision '{item.decision_status.value}'."
                )
            item.decision_status = payload.decision
            item.reviewer_note = payload.reviewer_note
            matched = True

    if not matched:
        raise FindingNotFoundError(
            f"Finding '{payload.finding_id}' was not found in review '{run_id}'."
        )

    decision_row = ApprovalDecision(
        run_id=run_id,
        finding_id=payload.finding_id,
        decision=payload.decision.value,
        reviewer_note=payload.reviewer_note,
    )
    db.add(decision_row)

    record.specialist_findings_json = json.dumps([f.model_dump(mode="json") for f in findings])
    record.approval_items_json = json.dumps([a.model_dump(mode="json") for a in approvals])
    record.updated_at = utc_now()

    db.commit()
    db.refresh(record)

    return DecisionResponse(
        run_id=run_id,
        finding_id=payload.finding_id,
        decision_status=DecisionStatus(payload.decision),
        reviewer_note=payload.reviewer_note,
        updated_at=record.updated_at,
    )


def _persist_brief_fields(
    record: ReviewRun,
    structured_brief: StructuredBrief,
    errors: list[ErrorDetail],
) -> None:
    missing_summary = [
        f"[{u.status.value}] {u.topic}: {u.description}"
        for u in structured_brief.missing_information
    ]
    top_contradictions = [
        ContradictionItem(
            contradiction_id=c.contradiction_id,
            description=f"{c.title}: {c.description}",
            sources=c.sources,
            severity=c.severity,
        )
        for c in structured_brief.contradictions
    ]
    record.structured_brief_json = structured_brief.model_dump_json()
    record.missing_information_json = json.dumps(missing_summary)
    record.contradictions_json = json.dumps(
        [c.model_dump(mode="json") for c in top_contradictions]
    )
    record.errors_json = json.dumps([e.model_dump(mode="json") for e in errors])
    record.updated_at = utc_now()


def _load_apartment_geometry(raw_json: str | None) -> ApartmentGeometry | None:
    if not raw_json:
        return None
    try:
        data = json.loads(raw_json)
        if isinstance(data, dict) and ("doors_and_openings" in data or "furniture" in data or "boundary" in data):
            return ApartmentGeometry.model_validate(data)
    except Exception:
        return None
    return None


def _load_structured_plan_data(raw_json: str | None) -> StructuredPlanData | None:
    if not raw_json:
        return None
    try:
        return StructuredPlanData.model_validate_json(raw_json)
    except Exception:
        return None


def _to_review_response(
    record: ReviewRun,
    agent_execution_statuses: dict[str, str] | None = None,
    plan_ingestion_summary: dict[str, Any] | None = None,
) -> ReviewResponse:
    """Map a ReviewRun ORM record to the public ReviewResponse schema."""
    structured_brief = (
        StructuredBrief.model_validate_json(record.structured_brief_json)
        if record.structured_brief_json
        else None
    )
    hydrated_events = [
        AgentEventSchema(
            agent_name=ev.agent_name,
            event_type=ev.event_type,
            latency_ms=ev.latency_ms,
            payload=json.loads(ev.payload_json) if ev.payload_json else {},
            created_at=ev.created_at,
        )
        for ev in sorted(record.events, key=lambda e: e.id)
    ]
    statuses = dict(agent_execution_statuses or {})
    if not statuses and hydrated_events:
        for ev in hydrated_events:
            statuses[ev.agent_name] = ev.event_type

    hydrated_summary = plan_ingestion_summary
    if hydrated_summary is None and record.plan_ingestion_summary_json:
        hydrated_summary = json.loads(record.plan_ingestion_summary_json)

    return ReviewResponse(
        run_id=record.run_id,
        status=ReviewStatus(record.status),
        structured_brief=structured_brief,
        missing_information=json.loads(record.missing_information_json),
        uncertainties=structured_brief.missing_information if structured_brief else [],
        contradictions=[
            ContradictionItem.model_validate(item)
            for item in json.loads(record.contradictions_json)
        ],
        clarification_questions=(
            structured_brief.clarification_questions if structured_brief else []
        ),
        specialist_findings=[
            Finding.model_validate(item)
            for item in json.loads(record.specialist_findings_json)
        ],
        agent_disagreements=[
            AgentDisagreement.model_validate(item)
            for item in json.loads(record.agent_disagreements_json)
        ],
        synthesis=(
            SynthesisResult.model_validate_json(record.synthesis_json)
            if record.synthesis_json
            else None
        ),
        approval_items=[
            ApprovalItem.model_validate(item)
            for item in json.loads(record.approval_items_json)
        ],
        agent_execution_statuses=statuses,
        execution_events=hydrated_events,
        plan_ingestion_summary=hydrated_summary,
        errors=[
            ErrorDetail.model_validate(item) for item in json.loads(record.errors_json)
        ],
    )
