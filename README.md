# RKitect AI

### Evidence-Grounded, Human-in-the-Loop Agentic Architectural Design Review System

<p align="center">
  <strong>Python 3.12 · FastAPI · LangGraph · Google Gemini · Shapely · Pydantic v2</strong>
</p>

<p align="center">
  An intelligent architectural review system that analyzes residential design briefs and floor plans, coordinates specialist agents, identifies spatial risks and conflicting requirements, and keeps critical design decisions under human control.
</p>

<p align="center">
  <a href="https://rkitect-ai-api.onrender.com">Live API</a> ·
  <a href="https://rkitect-ai-api.onrender.com/docs">Swagger Documentation</a> ·
  <a href="https://rkitect-ai-api.onrender.com/health">Health Check</a> ·
  <a href="https://github.com/mrityunjay5004/rkitect-ai">GitHub Repository</a>
</p>

---

## 1. Overview

RKitect AI is an agentic architectural design review system built to evaluate residential apartment briefs and floor plans through a structured, evidence-grounded workflow.

It converts unstructured client requirements into structured design constraints, processes uploaded floor plans, coordinates five specialist architectural agents, identifies spatial risks and competing design priorities, and escalates important decisions to a human architect.

Unlike a conventional single-prompt chatbot, RKitect AI combines:

- Gemini-powered requirement extraction.
- Deterministic geometry and spatial analysis.
- Five specialized architectural review agents.
- Evidence and confidence-based validation.
- Inter-agent conflict resolution.
- Persistent review execution and human approval.

**Core engineering principle:** Never invent architectural dimensions, orientations, or verified design conclusions when supporting evidence is unavailable. Major design trade-offs must remain subject to human approval.

## 2. Live Deployment

| Resource | URL |
|---|---|
| Live API | https://rkitect-ai-api.onrender.com |
| Swagger / OpenAPI Docs | https://rkitect-ai-api.onrender.com/docs |
| Health Check | https://rkitect-ai-api.onrender.com/health |
| GitHub Repository | https://github.com/mrityunjay5004/rkitect-ai |

*Deployment note: The service runs on Render's free tier. An inactive instance may require approximately 30–50 seconds to wake on its first request.*

## 3. Problem Statement

Residential architectural design involves multiple interconnected requirements: room functionality, circulation, daylight, privacy, furniture clearances, storage, and spatial relationships.

Traditional LLM-based approaches can produce plausible-looking recommendations without sufficient architectural evidence.

Common failure scenarios include:

- Inventing room dimensions, drawing scale, or north orientation.
- Treating uncertain visual interpretations as verified geometry.
- Missing contradictions in client requirements.
- Ignoring trade-offs between furniture capacity and circulation.
- Producing recommendations without traceable evidence.
- Automatically accepting major design decisions without architect review.
- Losing execution history and approval state between requests.

RKitect AI addresses these problems through a modular agentic workflow that separates language-model extraction, geometry processing, specialist analysis, conflict resolution, and human decision-making.

## 4. Key Features

### Intelligent Brief Understanding
- Gemini-powered structured extraction from natural-language briefs.
- Identification of missing requirements, ambiguities, and contradictions.
- Source provenance and confidence-aware validation.
- Deterministic fallback when Gemini is unavailable or returns invalid output.

### Multi-Format Floor-Plan Processing
- Structured ApartmentGeometry JSON.
- PDF inspection using PyMuPDF.
- PNG and JPG/JPEG preprocessing using OpenCV.
- Optional Gemini Vision-based annotation extraction.
- Spatial consistency validation for candidate room connections.

### Multi-Agent Architectural Review
- Five specialized agents working concurrently.
- Independent failure isolation.
- Evidence-grounded findings and recommendations.
- Conflict detection across specialist results.

### Human-in-the-Loop Decisions
- Persistent approval queue.
- Explicit pending, accepted, and rejected states.
- Architect decisions through REST endpoints.
- Duplicate decision protection.

### Reliability and Observability
- Persistent review runs and execution events.
- Measured agent latency.
- Structured logging and safe error responses.
- SQLite and PostgreSQL support.
- Safe degradation when information or specialist execution is unavailable.

## 5. System Architecture

RKitect AI follows a layered architecture with LangGraph coordinating the review lifecycle.

```mermaid
flowchart TD
    A["Client Brief + Floor Plan"] --> B["FastAPI Review API"]
    B --> C["Review Run Creation"]
    C --> D["LangGraph Planner"]

    D --> E["Gemini Brief Extraction"]
    D --> F["Plan Validation"]
    F --> G["OpenCV / Gemini Vision"]
    G --> H["Shapely Geometry Processing"]

    E --> I["Specialist Orchestration"]
    H --> I

    I --> J["Circulation"]
    I --> K["Daylight"]
    I --> L["Privacy"]
    I --> M["Clearance"]
    I --> N["Adjacency"]

    J --> O["Conflict Resolver"]
    K --> O
    L --> O
    M --> O
    N --> O

    O --> P["Evidence-Based Synthesis"]
    P --> Q["Human Approval Queue"]
    Q --> R["Architect Decision"]
    R --> S[("Persistent Database")]
```

For detailed component boundaries and data flow, see [`docs/architecture.md`](docs/architecture.md).

## 6. Agentic Workflow

The complete workflow is implemented using **LangGraph StateGraph** in `app/graph/workflow.py`, with shared execution state maintained in `ReviewGraphState`.

| Stage | Responsibility |
|---|---|
| Planner | Determines relevant workflow stages based on available inputs |
| Brief Extraction | Extracts structured requirements using Gemini and validates grounding |
| Plan Validation | Checks file size, extension, file signature, and readability |
| Geometry Processing | Performs spatial analysis using Shapely |
| Specialist Analysis | Executes relevant specialists concurrently |
| Conflict Resolution | Identifies actionable disagreements and competing design priorities |
| Synthesis | Prioritizes findings by severity and confidence |
| Approval Queue | Enqueues important findings for human review |

### Intelligent Planning and Failure Handling

The planner avoids unnecessary processing when inputs are missing or irrelevant.

For example:

- Brief-only requests skip plan validation and geometry processing.
- Missing geometry does not trigger fabricated spatial findings.
- Pixel-space geometry bypasses metric clearance thresholds.
- Specialist failures are isolated and recorded without automatically terminating sibling agents.
- Skipped workflow stages include explicit execution events and reasons.

This ensures that the workflow adapts to the available evidence instead of forcing every request through an identical sequence.

## 7. Five Specialist Architectural Agents

The five specialist agents are implemented as deterministic Python modules in `app/agents/`. They use architectural rules and geometric evidence rather than independent LLM calls.

| Agent | Responsibilities |
|---|---|
| **Circulation** | Room connectivity, door-swing intersections, narrow clearances, storage-versus-circulation tension |
| **Daylight** | North orientation, window sill information, neighbouring buildings, windowless-room observations |
| **Privacy** | Public/private exposure, room relationships, and WFH/guest privacy conflicts |
| **Clearance** | Furniture overlaps and perimeter pull-out clearances |
| **Adjacency** | Kitchen-to-social relationships, partial screening, and primary-bedroom adjacency |

### Specialist Safety Behaviour

Each agent respects the reliability and completeness of its inputs.

- Circulation skips metric clearance thresholds on pixel-space geometry.
- Daylight treats unknown or visually inferred orientation as unverified.
- Privacy avoids presenting unverified raster connections as confirmed exposure.
- Clearance degrades safely when furniture footprints are unavailable.
- Adjacency reports unverified raster relationships as observations rather than confirmed design defects.

Every finding contains structured fields such as severity, confidence, evidence, assumptions, recommendation, and approval requirements.

## 8. Floor-Plan Ingestion and Vision Pipeline

Implemented in `app/tools/plan_parser.py`.

### Input Processing

| Format | Processing |
|---|---|
| JSON | Structured geometry parsing |
| PDF | Document inspection using PyMuPDF |
| PNG / JPG | Image decoding and OpenCV preprocessing |

### OpenCV Preprocessing

The raster pipeline performs:

- Contour and region detection.
- Morphological wall closing.
- Enclosed-region extraction.
- Connected-component filtering.
- Overlap and containment-based deduplication.

### Gemini Vision Annotation Extraction

The optional `GeminiRasterInspector` extracts visually available information, including:

- Room labels.
- Normalized room bounding boxes.
- Candidate north-arrow annotations.
- Candidate scale-bar text.
- Candidate door and opening connections.

### Spatial Validation and Safety Gates

Visual interpretations are not automatically promoted to verified geometry.

The implementation applies strict validation:

1. Room labels without valid bounding boxes remain extracted text.
2. Repeated labels receive deterministic unique identifiers.
3. Missing opening and window coordinates remain `None`.
4. Candidate connections must resolve to unique room IDs.
5. Door candidates require visible door-arc evidence.
6. Opening bounding boxes must pass spatial consistency checks against both room polygons.
7. Rejected connections remain ingestion warnings instead of becoming confirmed adjacencies.

**Important:** Raster-derived polygons, openings, room labels, scale annotations, and north arrows remain `VISUALLY_INFERRED` and unverified. Their geometry is in pixel space (`units="px"`), not confirmed metric space.

## 9. Evidence Grounding and Epistemic Safety

A central design feature of RKitect AI is its explicit classification of architectural information.

| Classification | Meaning |
|---|---|
| `VERIFIED` | Explicitly supplied by the client or supported by verified structured geometry |
| `ASSUMED` | Inferred information backed by an explicit assumption |
| `UNKNOWN` | Missing or unverified architectural information |
| `VISUALLY_INFERRED` | Information extracted from raster images or unscaled visual representations |

### Grounding Rules

- Speculative model claims cannot be promoted to verified facts.
- Unsupported dimensions and orientations are downgraded.
- Missing architectural inputs remain unknown.
- Raster-derived measurements cannot be marked as verified.
- Confidence and severity are constrained by evidence quality.
- Findings distinguish confirmed observations from assumptions and missing prerequisites.

For example, detecting a north-arrow annotation does not establish verified north orientation. Similarly, missing furniture footprints mean clearance cannot be verified, not that the layout has passed clearance analysis.

## 10. Conflict Resolution and Human Approval

Architectural design frequently involves competing priorities.

Consider a compact apartment where the client requests an eight-seat dining table, an open living area, and unrestricted circulation. These requirements may create a genuine spatial trade-off.

RKitect AI uses `ConflictResolver` to identify actionable disagreements while filtering missing-information notices that should not be treated as genuine design conflicts.

### Approval Lifecycle

```mermaid
flowchart TD
    A["Specialist Findings"] --> B["Conflict Resolution"]
    B --> C["Evidence-Based Synthesis"]
    C --> D{"Approval Required?"}
    D -->|No| E["Complete Review"]
    D -->|Yes| F["Pending Approval"]
    F --> G["Architect Review"]
    G --> H{"Decision"}
    H -->|Accept| I["Accepted"]
    H -->|Reject| J["Rejected"]
    I --> K["Persist Decision"]
    J --> K
```

Approval items are created for:

- Findings explicitly requiring approval.
- HIGH or CRITICAL severity findings.
- Escalated inter-agent disagreements.

Every approval item begins with `decision_status="pending"`.

Architects submit decisions using:

`POST /v1/reviews/{run_id}/decisions`

Duplicate decision submissions return `409 Conflict`, preserving decision integrity.

**The system never automatically accepts major design trade-offs.**

## 11. Persistence and Observability

RKitect AI persists the complete review lifecycle using SQLAlchemy 2.0.

| Persistent Entity | Purpose |
|---|---|
| `review_runs` | Review state, brief, findings, and synthesis |
| `agent_events` | Agent execution status, events, and latency |
| `approval_decisions` | Architect decisions and reviewer notes |
| `plan_ingestion_summary` | File metadata, extraction status, and warnings |

The application supports SQLite for local development and PostgreSQL for deployment.

Additional reliability mechanisms include:

- SQLite WAL mode and foreign-key enforcement.
- PostgreSQL connection URL normalization.
- Connection pool pre-ping.
- Additive database schema migration.
- Persistent plan-ingestion warnings.
- Structured execution events and safe error handling.

Each review is retrievable using its `run_id`, including after subsequent API requests and application restarts.

## 12. API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service and database health |
| `POST` | `/v1/reviews` | Create a review using JSON |
| `POST` | `/v1/reviews/upload` | Create a review with multipart upload |
| `POST` | `/v1/reviews/{run_id}/brief` | Run or re-run brief extraction |
| `POST` | `/v1/reviews/{run_id}/run` | Execute the full workflow |
| `GET` | `/v1/reviews/{run_id}` | Retrieve persisted review results |
| `POST` | `/v1/reviews/{run_id}/decisions` | Accept or reject an approval item |

### Example: Upload a Floor Plan

```bash
curl -X POST "https://rkitect-ai-api.onrender.com/v1/reviews/upload" \
  -F "brief=Design a compact two-bedroom apartment for a couple working from home. The living area should feel open, the kitchen should be visually connected but not fully exposed, and the primary bedroom should remain private." \
  -F 'constraints_json=["Approximately 92 sq m","North orientation is not supplied","Bedroom 2 may also serve as a study","Client prefers an eight-seat dining table","Window sill heights and neighbouring buildings are unknown"]' \
  -F "plan_file=@sample_data/compact_two_bed_apartment.json"
```

### Example: Retrieve a Review

```bash
curl -X GET \
  "https://rkitect-ai-api.onrender.com/v1/reviews/<run_id>"
```

### Example: Submit an Architect Decision

```bash
curl -X POST \
  "https://rkitect-ai-api.onrender.com/v1/reviews/<run_id>/decisions" \
  -H "Content-Type: application/json" \
  -d '{
    "finding_id": "conflict_001",
    "decision": "accepted",
    "reviewer_note": "Use an extendable dining table and recessed hallway joinery."
  }'
```

Complete API examples are available in [`docs/api_examples.md`](docs/api_examples.md), along with the [Postman collection](docs/postman_collection.json).

## 13. Live Deployment Verification

A complete review lifecycle was verified against the deployed Render API.

**Verified review run:** `rev_e9e8bdb4c86f`

| Verification | Result |
|---|---|
| Floor-plan upload | `201 Created` |
| Persisted review retrieval | `200 OK` |
| Extracted candidate rooms | 8 |
| Execution events persisted | 12 |
| Review errors | 0 |
| Raster scale verification | Unverified |
| Escalated disagreements | 1 |
| Approval state | Pending |
| Final run status | `awaiting_approval` |

The live review demonstrated that:

- Gemini successfully extracted the supplied client requirements.
- Approximate apartment area was grounded in the brief.
- Missing orientation, scale, and environmental information remained unverified.
- Unsupported raster connections were rejected and recorded as warnings.
- Privacy and adjacency observations were safely downgraded.
- Clearance analysis degraded because verified furniture footprints were unavailable.
- A genuine design conflict was escalated into a pending human approval item.
- A subsequent GET request confirmed persistence of findings, events, approval state, and plan-ingestion warnings.

This demonstrates the intended behaviour: produce actionable architectural observations without overstating what the available evidence can establish.

## 14. Technology Stack

| Layer | Technologies |
|---|---|
| API & Serving | FastAPI, Uvicorn |
| Agent Orchestration | LangGraph, StateGraph |
| LLM & Vision | Google Gemini, `google-genai` |
| Validation | Pydantic v2, pydantic-settings |
| Geometry | Shapely |
| Image Processing | OpenCV |
| PDF Processing | PyMuPDF |
| Persistence | SQLAlchemy 2.0 |
| Database | SQLite, PostgreSQL |
| Testing | Pytest, HTTPX |
| Deployment | Docker, Docker Compose, Render |

## 15. Local Setup

### Prerequisites

- Python 3.11 or later.
- Google Gemini API key.
- Git.

### Installation

```bash
git clone https://github.com/mrityunjay5004/rkitect-ai.git
cd rkitect-ai

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create `.env` using `.env.example` and configure:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
DATABASE_URL=sqlite:///./rkitect_ai.db
```

Start the application:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Swagger UI:

`http://127.0.0.1:8000/docs`

Never commit `.env` or API credentials.

## 16. Docker and Render Deployment

### Docker

```bash
docker compose up --build
```

The Docker Compose configuration exposes port `8000`, mounts persistent local data, and includes a `/health` check.

### Render

The repository includes `render.yaml` for deployment configuration.

It provisions:

- `rkitect-ai-api`: Docker-based web service.
- `rkitect-db`: Managed PostgreSQL database.
- `DATABASE_URL`: Database connection configuration.
- `GEMINI_API_KEY`: Dashboard-managed secret.

Database URL normalization and additive schema migration are implemented to support reliable deployment.

## 17. Testing and Evaluation

**Latest documented test result: 56 passed · 0 failed · 0 skipped**

Automated coverage includes:

- API health and review lifecycle.
- Database persistence and PostgreSQL URL normalization.
- Brief extraction, grounding, and deterministic fallback.
- Contradiction and uncertainty deduplication.
- Gemini failure and malformed-response recovery.
- JSON, PDF, PNG, and JPG ingestion.
- Geometry overlap, clearance, and door-swing validation.
- Raster spatial consistency and three-room junction safety.
- Specialist failure isolation.
- Approval lifecycle and duplicate-decision protection.
- Plan-ingestion summary persistence.
- Concurrent database migration safety.

External Gemini API calls are mocked during automated tests.

## 18. Known Limitations and Future Improvements

| Current Limitation | Potential Improvement |
|---|---|
| Raster geometry is pixel-based and unverified | Scale calibration and architect-confirmed measurements |
| Furniture footprints may be unavailable | Structured furniture libraries and footprint extraction |
| Verified daylight analysis requires confirmed inputs | Detailed solar and daylight simulation |
| Specialist agents use deterministic architectural rules | Optional LLM-assisted commentary with strict grounding |
| No dedicated frontend UI | Architect-facing review dashboard |
| Render free-tier spin-down | Production hosting with guaranteed availability |

The system deliberately reports these limitations instead of producing unsupported architectural conclusions.

## 19. Documentation

| Document | Description |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Architecture and component design |
| [`docs/evaluation.md`](docs/evaluation.md) | Challenge evaluation and technical evidence |
| [`docs/demo_script.md`](docs/demo_script.md) | Five-minute demo walkthrough |
| [`docs/api_examples.md`](docs/api_examples.md) | API request and response examples |
| [`docs/postman_collection.json`](docs/postman_collection.json) | Importable Postman collection |
| [`docs/development_log.md`](docs/development_log.md) | Engineering decisions and development history |
| [`AGENTS.md`](AGENTS.md) | Repository-specific engineering instructions |

## 20. AI-Assisted Engineering Practices

RKitect AI was developed incrementally across four milestones using repository-scoped engineering instructions and an auditable development log.

The development process records:

- Human-directed coding-agent tasks and decisions.
- Incorrect or unsafe coding-agent suggestions.
- Engineering corrections and regression safeguards.
- Architectural trade-offs and rejected approaches.
- Implementation responsibilities and component attribution.

Examples include correcting response-schema compatibility, preventing blind OpenCV polygon-index fallback, and resolving a concurrent database migration race.

The objective was not simply to generate code with an AI coding assistant, but to build, inspect, validate, and refine a reliable agentic system with engineering accountability.

---

## Author

**Mrityunjay Tiwari**  
B.Tech, IIIT Bhopal

[GitHub](https://github.com/mrityunjay5004) · [LinkedIn](https://www.linkedin.com/in/mrityunjay5004)

<p align="center">
  <strong>RKitect AI — Evidence Before Assumptions. Human Approval Before Critical Decisions.</strong>
</p>
