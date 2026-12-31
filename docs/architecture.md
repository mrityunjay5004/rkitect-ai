# RKitect AI — System Architecture

## Overview

RKitect AI separates HTTP routing, service persistence, deterministic geometry/parsing tools, single-purpose specialist agents, and LangGraph orchestration into distinct layers.

## LangGraph Workflow

```mermaid
flowchart TD
    IN["INPUT (Brief, Constraints, Optional Plan/Geometry)"] --> PL["PLANNER (Selects stages from available inputs)"]
    PL --> BE["BRIEF EXTRACTION (Gemini + Grounding + Fallback)"]
    BE -->|"Plan file or geometry supplied"| PV["PLAN VALIDATION (PyMuPDF / OpenCV / JSON Validator)"]
    BE -->|"No plan supplied"| SA["SPECIALIST ANALYSIS (Concurrent ThreadPool)"]
    PV -->|"Valid geometry"| GP["GEOMETRY PROCESSING (Shapely Engine)"]
    PV -->|"Unreadable / Invalid"| SA
    GP --> SA
    SA --> CR["CONFLICT RESOLUTION (Surface disagreements, escalate)"]
    CR --> SY["SYNTHESIS (Overall risk & next actions)"]
    SY --> HQ["HUMAN APPROVAL QUEUE (Pending architect sign-off)"]
```

## Layer Responsibilities

1. **`app/api/`**: `health.py`, `reviews.py` — HTTP routing, multipart upload parsing, status codes, dependency injection.
2. **`app/services/`**: `review_service.py` — SQLite transaction orchestration, workflow invocation, approval audit persistence.
3. **`app/models/`**: `enums.py`, `schemas.py`, `db.py` — Pydantic v2 contracts, `MeasurementSource` & `EpistemicStatus` validators, SQLAlchemy 2.0 ORM (`review_runs`, `agent_events`, `approval_decisions`).
4. **`app/tools/`**:
   - `validators.py` — File extension/size/magic-byte validation and Shapely polygon checks.
   - `plan_parser.py` — PyMuPDF PDF inspection, OpenCV contour preprocessing, JSON geometry loading.
   - `geometry.py` — Deterministic Shapely area, adjacency, furniture overlap, door-swing, and clearance calculations.
   - `evidence.py` — Traceable `EvidenceItem` builders and confidence-downgrade helpers.
5. **`app/agents/`**:
   - `brief_extractor.py` — Structured brief extraction, uncertainty & contradiction detection, clarification questions.
   - `circulation_agent.py`, `daylight_agent.py`, `privacy_agent.py`, `clearance_agent.py`, `adjacency_agent.py` — Focused specialist analyzers.
   - `conflict_resolver.py` — Identifies inter-agent disagreements without forcing fake consensus.
6. **`app/graph/`**: `state.py` (`ReviewGraphState`), `workflow.py` (`build_review_workflow`).
