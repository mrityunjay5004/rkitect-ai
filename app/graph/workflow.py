"""LangGraph stateful orchestration for architectural design review."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langgraph.graph import END, StateGraph

from app.agents.adjacency_agent import AdjacencyAgent
from app.agents.brief_extractor import BriefExtractionError, BriefExtractor
from app.agents.circulation_agent import CirculationAgent
from app.agents.clearance_agent import ClearanceAgent
from app.agents.conflict_resolver import ConflictResolver
from app.agents.daylight_agent import DaylightAgent
from app.agents.privacy_agent import PrivacyAgent
from app.graph.state import ReviewGraphState
from app.models.enums import DecisionStatus, ReviewStatus, Severity
from app.models.schemas import ApprovalItem, ErrorDetail, Finding, SpecialistAgentOutput, SynthesisResult
from app.tools.geometry import analyze_geometry
from app.tools.plan_parser import GeminiRasterInspector, parse_plan_file
from app.tools.validators import (
    PlanValidationError,
    structured_plan_to_geometry,
    validate_apartment_geometry,
)


def build_review_workflow(
    brief_extractor: BriefExtractor | None = None,
    specialists: dict[str, Any] | None = None,
    raster_inspector: GeminiRasterInspector | None = None,
) -> Any:
    """Compile and return the LangGraph architectural review workflow."""
    extractor = brief_extractor or BriefExtractor()
    agent_registry: dict[str, Any] = specialists or {
        "circulation": CirculationAgent(),
        "daylight": DaylightAgent(),
        "privacy": PrivacyAgent(),
        "clearance": ClearanceAgent(),
        "adjacency": AdjacencyAgent(),
    }
    resolver = ConflictResolver()

    def planner_node(state: ReviewGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        has_plan_file = bool(state.get("plan_file_bytes"))
        has_geometry = bool(state.get("apartment_geometry") or state.get("structured_plan_data"))
        combined_text = " ".join(
            [state.get("brief", ""), *state.get("constraints", [])]
        ).lower()

        selected: list[str] = []
        skip_reasons: dict[str, str] = {}

        if has_geometry or any(
            k in combined_text for k in ("circulation", "corridor", "hallway", "narrow", "storage")
        ):
            selected.append("circulation")
        else:
            skip_reasons["circulation_agent"] = "No geometry or circulation/storage cues in brief or constraints."

        selected.append("daylight")
        selected.append("privacy")

        if has_geometry or any(
            k in combined_text for k in ("dining", "table", "furniture", "bed", "desk", "seat")
        ):
            selected.append("clearance")
        else:
            skip_reasons["clearance_agent"] = "No geometry or furniture/clearance cues in brief or constraints."

        if has_geometry or any(
            k in combined_text
            for k in ("kitchen", "living", "dining", "bedroom", "adjacent", "connected")
        ):
            selected.append("adjacency")
        else:
            skip_reasons["adjacency_agent"] = "No geometry or room-adjacency cues in brief or constraints."

        statuses = dict(state.get("agent_statuses", {}))
        events = list(state.get("events", []))

        rationale = (
            f"Selected {len(selected)} specialist(s) with plan/geometry validation."
            if (has_plan_file or has_geometry)
            else f"No plan/geometry supplied; selected {len(selected)} brief-relevant specialist(s) and skipped geometry engine."
        )
        statuses["planner"] = "completed"
        events.append(
            {
                "agent_name": "planner",
                "event_type": "plan_selected",
                "latency_ms": max(1, int((time.perf_counter() - start) * 1000)),
                "payload": {
                    "run_plan_validation": has_plan_file or has_geometry,
                    "selected_specialists": selected,
                    "skipped_specialists": list(skip_reasons.keys()),
                    "skip_reasons": skip_reasons,
                    "rationale": rationale,
                },
            }
        )

        for key, agent in agent_registry.items():
            if key not in selected:
                agent_name = getattr(agent, "name", f"{key}_agent")
                statuses[agent_name] = "skipped"
                events.append(
                    {
                        "agent_name": agent_name,
                        "event_type": "specialist_skipped",
                        "latency_ms": 0,
                        "payload": {"reason": skip_reasons.get(agent_name, "Not selected by planner.")},
                    }
                )

        return {
            "run_plan_validation": has_plan_file or has_geometry,
            "run_geometry_processing": has_geometry,
            "selected_specialists": selected,
            "planner_rationale": rationale,
            "agent_statuses": statuses,
            "events": events,
            "status": ReviewStatus.PROCESSING,
        }

    def brief_extraction_node(state: ReviewGraphState) -> dict[str, Any]:
        statuses = dict(state.get("agent_statuses", {}))
        events = list(state.get("events", []))
        errors = list(state.get("errors", []))
        brief_text = state["brief"]
        constraints = state.get("constraints", [])
        plan_data = state.get("structured_plan_data")

        if state.get("structured_brief") is not None:
            statuses["brief_extractor"] = "completed"
            return {"agent_statuses": statuses}

        try:
            res = extractor.extract(brief_text, constraints, plan_data)
            structured_brief = res.structured_brief
            statuses["brief_extractor"] = "completed"
            events.append(
                {
                    "agent_name": "brief_extractor",
                    "event_type": "extraction_completed",
                    "latency_ms": res.latency_ms,
                    "payload": {"used_gemini": res.used_gemini, "warnings": res.warnings},
                }
            )
        except BriefExtractionError as exc:
            structured_brief = extractor.build_fallback_brief(brief_text, constraints, plan_data)
            statuses["brief_extractor"] = "degraded"
            errors.append(
                ErrorDetail(code=exc.code, message=exc.safe_message, stage="brief_extraction")
            )
            events.append(
                {
                    "agent_name": "brief_extractor",
                    "event_type": "extraction_degraded",
                    "latency_ms": None,
                    "payload": {"error_code": exc.code},
                }
            )

        return {
            "structured_brief": structured_brief,
            "agent_statuses": statuses,
            "events": events,
            "errors": errors,
        }

    def plan_validation_node(state: ReviewGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        statuses = dict(state.get("agent_statuses", {}))
        events = list(state.get("events", []))
        errors = list(state.get("errors", []))

        geometry = state.get("apartment_geometry")
        parse_result = None

        if state.get("plan_file_bytes") is not None:
            parse_result = parse_plan_file(
                state.get("plan_file_name") or "plan",
                state["plan_file_bytes"] or b"",
                raster_inspector=raster_inspector,
            )
            if not parse_result.is_readable:
                statuses["plan_validation"] = "failed"
                if parse_result.error:
                    errors.append(parse_result.error)
                events.append(
                    {
                        "agent_name": "plan_validation",
                        "event_type": "plan_unreadable",
                        "latency_ms": max(1, int((time.perf_counter() - start) * 1000)),
                        "payload": {"file_name": parse_result.file_name},
                    }
                )
                return {
                    "plan_parse_result": parse_result,
                    "run_geometry_processing": False,
                    "agent_statuses": statuses,
                    "events": events,
                    "errors": errors,
                }
            if geometry is None and parse_result.geometry is not None:
                geometry = parse_result.geometry

        if geometry is None and state.get("structured_plan_data") is not None:
            geometry = structured_plan_to_geometry(state["structured_plan_data"])  # type: ignore[arg-type]

        if geometry is not None:
            try:
                warnings = validate_apartment_geometry(geometry)
                if parse_result is not None and parse_result.is_degraded:
                    statuses["plan_validation"] = "degraded"
                    event_type = "plan_degraded"
                else:
                    statuses["plan_validation"] = "completed"
                    event_type = "plan_validated"
                events.append(
                    {
                        "agent_name": "plan_validation",
                        "event_type": event_type,
                        "latency_ms": max(1, int((time.perf_counter() - start) * 1000)),
                        "payload": {
                            "warnings": warnings,
                            "rooms": len(geometry.rooms),
                            "scale_verified": geometry.scale.verified,
                            "vision_status": parse_result.vision_status if parse_result else "not_applicable",
                        },
                    }
                )
                return {
                    "apartment_geometry": geometry,
                    "plan_parse_result": parse_result,
                    "run_geometry_processing": bool(geometry.rooms or geometry.furniture or geometry.boundary),
                    "agent_statuses": statuses,
                    "events": events,
                    "errors": errors,
                }
            except PlanValidationError as exc:
                statuses["plan_validation"] = "failed"
                errors.append(ErrorDetail(code=exc.code, message=exc.message, stage="plan_validation"))
                return {
                    "apartment_geometry": None,
                    "plan_parse_result": parse_result,
                    "run_geometry_processing": False,
                    "agent_statuses": statuses,
                    "events": events,
                    "errors": errors,
                }

        statuses["plan_validation"] = "skipped"
        return {
            "run_geometry_processing": False,
            "agent_statuses": statuses,
            "events": events,
            "errors": errors,
        }

    def geometry_processing_node(state: ReviewGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        statuses = dict(state.get("agent_statuses", {}))
        events = list(state.get("events", []))
        geometry = state.get("apartment_geometry")
        if geometry is None:
            statuses["geometry_processing"] = "skipped"
            return {"agent_statuses": statuses}

        analysis = analyze_geometry(geometry)
        statuses["geometry_processing"] = "completed"
        events.append(
            {
                "agent_name": "geometry_processing",
                "event_type": "geometry_analyzed",
                "latency_ms": max(1, int((time.perf_counter() - start) * 1000)),
                "payload": {
                    "scale_verified": analysis.scale_verified,
                    "rooms": len(analysis.room_metrics),
                    "overlaps": len(analysis.furniture_overlaps),
                },
            }
        )
        return {
            "geometry_analysis": analysis,
            "agent_statuses": statuses,
            "events": events,
        }

    def specialist_analysis_node(state: ReviewGraphState) -> dict[str, Any]:
        statuses = dict(state.get("agent_statuses", {}))
        events = list(state.get("events", []))
        errors = list(state.get("errors", []))

        selected = state.get("selected_specialists", list(agent_registry.keys()))
        structured_brief = state.get("structured_brief")
        geometry = state.get("apartment_geometry")
        geometry_analysis = state.get("geometry_analysis")

        outputs: list[SpecialistAgentOutput] = []
        findings: list[Finding] = []

        def _run_one(key: str) -> SpecialistAgentOutput:
            agent = agent_registry[key]
            t0 = time.perf_counter()
            try:
                return agent.analyze(structured_brief, geometry, geometry_analysis)
            except Exception as exc:
                return SpecialistAgentOutput(
                    agent_name=getattr(agent, "name", f"{key}_agent"),
                    status="failed",
                    findings=[],
                    missing_information=[],
                    latency_ms=max(1, int((time.perf_counter() - t0) * 1000)),
                    error=ErrorDetail(
                        code="specialist_agent_failed",
                        message=f"Specialist '{key}' failed safely: {type(exc).__name__}",
                        stage="specialist_analysis",
                    ),
                )

        active_keys = [k for k in selected if k in agent_registry]
        with ThreadPoolExecutor(max_workers=max(1, len(active_keys))) as pool:
            results = list(pool.map(_run_one, active_keys))

        for out in results:
            outputs.append(out)
            statuses[out.agent_name] = out.status
            findings.extend(out.findings)
            if out.error is not None:
                errors.append(out.error)
            events.append(
                {
                    "agent_name": out.agent_name,
                    "event_type": f"specialist_{out.status}",
                    "latency_ms": out.latency_ms,
                    "payload": {"finding_count": len(out.findings)},
                }
            )

        return {
            "specialist_outputs": outputs,
            "specialist_findings": findings,
            "agent_statuses": statuses,
            "events": events,
            "errors": errors,
        }

    def conflict_resolution_node(state: ReviewGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        statuses = dict(state.get("agent_statuses", {}))
        events = list(state.get("events", []))
        findings = state.get("specialist_findings", [])

        disagreements, escalations = resolver.resolve(findings)
        statuses["conflict_resolver"] = "completed"
        events.append(
            {
                "agent_name": "conflict_resolver",
                "event_type": "conflicts_evaluated",
                "latency_ms": max(1, int((time.perf_counter() - start) * 1000)),
                "payload": {"disagreement_count": len(disagreements)},
            }
        )
        return {
            "agent_disagreements": disagreements,
            "escalations": escalations,
            "agent_statuses": statuses,
            "events": events,
        }

    def synthesis_node(state: ReviewGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        findings = state.get("specialist_findings", [])
        disagreements = state.get("agent_disagreements", [])
        statuses = dict(state.get("agent_statuses", {}))
        events = list(state.get("events", []))

        severity_rank = {
            Severity.CRITICAL: 4,
            Severity.HIGH: 3,
            Severity.MEDIUM: 2,
            Severity.LOW: 1,
            Severity.INFO: 0,
        }
        overall = Severity.INFO
        for f in findings:
            if severity_rank[f.severity] > severity_rank[overall]:
                overall = f.severity

        prioritized = sorted(
            findings,
            key=lambda f: (-severity_rank[f.severity], -f.confidence, f.finding_id),
        )
        next_actions = [
            f"[{f.severity.value.upper()}] ({f.finding_id}) {f.recommendation}"
            for f in prioritized[:5]
        ]
        summary = (
            f"Completed review with {len(findings)} specialist finding(s), "
            f"{len(disagreements)} inter-agent disagreement(s), and overall risk '{overall.value}'."
        )
        statuses["synthesis"] = "completed"
        events.append(
            {
                "agent_name": "synthesis",
                "event_type": "synthesis_completed",
                "latency_ms": max(1, int((time.perf_counter() - start) * 1000)),
                "payload": {
                    "overall_risk_level": overall.value,
                    "finding_count": len(findings),
                    "disagreement_count": len(disagreements),
                },
            }
        )
        return {
            "synthesis": SynthesisResult(
                summary=summary,
                overall_risk_level=overall,
                next_actions=next_actions,
            ),
            "agent_statuses": statuses,
            "events": events,
        }

    def approval_queue_node(state: ReviewGraphState) -> dict[str, Any]:
        start = time.perf_counter()
        findings = state.get("specialist_findings", [])
        disagreements = state.get("agent_disagreements", [])
        statuses = dict(state.get("agent_statuses", {}))
        events = list(state.get("events", []))
        approval_items: list[ApprovalItem] = []

        for f in findings:
            if f.requires_approval or f.severity in (Severity.CRITICAL, Severity.HIGH):
                approval_items.append(
                    ApprovalItem(
                        finding_id=f.finding_id,
                        title=f.title,
                        recommendation=f.recommendation,
                        severity=f.severity,
                        decision_status=DecisionStatus.PENDING,
                    )
                )

        # Ensure escalated inter-agent conflicts always enter the human approval queue
        for idx, disagreement in enumerate(disagreements, start=1):
            if "escalated" in disagreement.resolution_strategy.lower():
                approval_items.append(
                    ApprovalItem(
                        finding_id=f"conflict_{idx:03d}",
                        title=f"Escalated Conflict: {disagreement.topic}",
                        recommendation=disagreement.resolution_strategy,
                        severity=Severity.HIGH,
                        decision_status=DecisionStatus.PENDING,
                    )
                )

        final_status = (
            ReviewStatus.AWAITING_APPROVAL if approval_items else ReviewStatus.COMPLETED
        )
        statuses["approval_queue"] = "completed"
        events.append(
            {
                "agent_name": "approval_queue",
                "event_type": "approval_queue_completed",
                "latency_ms": max(1, int((time.perf_counter() - start) * 1000)),
                "payload": {
                    "final_status": final_status.value,
                    "pending_approval_count": len(approval_items),
                    "finding_ids": [item.finding_id for item in approval_items],
                },
            }
        )
        return {
            "approval_items": approval_items,
            "status": final_status,
            "agent_statuses": statuses,
            "events": events,
        }

    def route_after_brief(state: ReviewGraphState) -> str:
        return "plan_validation" if state.get("run_plan_validation") else "specialist_analysis"

    def route_after_plan_validation(state: ReviewGraphState) -> str:
        return "geometry_processing" if state.get("run_geometry_processing") else "specialist_analysis"

    graph = StateGraph(ReviewGraphState)
    graph.add_node("planner", planner_node)
    graph.add_node("brief_extraction", brief_extraction_node)
    graph.add_node("plan_validation", plan_validation_node)
    graph.add_node("geometry_processing", geometry_processing_node)
    graph.add_node("specialist_analysis", specialist_analysis_node)
    graph.add_node("conflict_resolution", conflict_resolution_node)
    graph.add_node("synthesis", synthesis_node)
    graph.add_node("approval_queue", approval_queue_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "brief_extraction")
    graph.add_conditional_edges(
        "brief_extraction",
        route_after_brief,
        {
            "plan_validation": "plan_validation",
            "specialist_analysis": "specialist_analysis",
        },
    )
    graph.add_conditional_edges(
        "plan_validation",
        route_after_plan_validation,
        {
            "geometry_processing": "geometry_processing",
            "specialist_analysis": "specialist_analysis",
        },
    )
    graph.add_edge("geometry_processing", "specialist_analysis")
    graph.add_edge("specialist_analysis", "conflict_resolution")
    graph.add_edge("conflict_resolution", "synthesis")
    graph.add_edge("synthesis", "approval_queue")
    graph.add_edge("approval_queue", END)

    return graph.compile()
