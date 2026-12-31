# RKitect AI

**Evidence-Grounded, Human-in-the-Loop Agentic Architectural Design Review**

<p align="center">
  <strong>Python 3.12 · FastAPI · LangGraph · Google Gemini · Pydantic v2 · Shapely</strong>
</p>
<p align="center">
  An agentic system that reviews residential architectural briefs and floor plans, identifies spatial risks and conflicting requirements, coordinates specialist agents, and keeps critical design decisions under human control.
</p>
<p align="center">
  <a href="https://rkitect-ai-api.onrender.com/docs">Live API</a> ·
  <a href="https://rkitect-ai-api.onrender.com/health">Health Check</a> ·
  <a href="https://github.com/mrityunjay5004/rkitect-ai">GitHub Repository</a>
</p>

---

## 1. Overview

RKitect AI is an evidence-grounded agentic architectural review system designed to evaluate residential apartment design briefs and floor plans.

It transforms unstructured client requirements into structured architectural constraints, processes uploaded floor plans, coordinates five specialist review agents, identifies spatial risks and conflicting design objectives, and escalates important decisions to a human architect.

The system supports structured JSON geometry and floor-plan files in `PDF`, `PNG`, `JPG`, and `JPEG` formats.

Its central engineering principle is simple:

> **Never present an assumption as an architectural fact, never invent missing measurements, and never automatically approve a major design trade-off.**

Rather than relying on a single LLM response, RKitect AI combines LLM-assisted extraction, deterministic geometry processing, specialist analysis, explicit evidence classification, persistent execution state, and human approval controls.

---

## 2. Live Deployment

| Resource | Link |
|---|---|
| **Live API** | https://rkitect-ai-api.onrender.com |
| **Swagger / OpenAPI Documentation** | https://rkitect-ai-api.onrender.com/docs |
| **Health Check** | https://rkitect-ai-api.onrender.com/health |
| **GitHub Repository** | https://github.com/mrityunjay5004/rkitect-ai |

> **Deployment note**: The API is hosted on Render's free tier. An idle instance may take approximately 30–50 seconds to wake on its first request.

---

## 3. The Problem

Architectural design review involves more than identifying rooms or checking dimensions. Real residential briefs contain incomplete information, competing priorities, ambiguous requirements, and spatial constraints that must be evaluated together.

A conventional single-prompt chatbot can fail in several ways:
- **Fabricated measurements**: Inventing room dimensions, drawing scale, or north orientation when they are unavailable.
- **False certainty**: Treating visual guesses from floor-plan images as verified architectural facts.
- **Missed contradictions**: Failing to identify competing requirements, such as fitting an eight-seat dining table while maintaining an open living area in a compact apartment.
- **Opaque reasoning**: Producing recommendations without traceable evidence, assumptions, or specialist-level findings.
- **No decision control**: Automatically presenting major design changes as accepted without architect review.
- **No execution history**: Losing review state, agent failures, or approval decisions between requests.

---

## 4. The Solution

RKitect AI addresses these challenges through a layered agentic architecture:
1. **Understand**: Extract structured requirements and constraints from natural-language briefs using Gemini.
2. **Validate**: Identify missing information, ambiguities, contradictions, and unsupported assumptions.
3. **Interpret**: Ingest floor plans and extract available geometric and visual information.
4. **Analyze**: Execute five specialist agents using deterministic architectural rules and geometry.
5. **Resolve**: Identify disagreements and competing design priorities.
6. **Synthesize**: Produce prioritized findings, recommendations, confidence scores, and evidence.
7. **Escalate**: Place important findings and unresolved design conflicts into a persistent human approval queue.

The result is a review workflow that is structured, observable, recoverable, and explicitly designed to avoid unsupported architectural claims.

---

## 5. Key Capabilities

| Capability | Implementation |
|---|---|
| **Structured brief extraction** | Gemini-powered extraction with deterministic fallback |
| **Requirement validation** | Missing information, ambiguity, and contradiction detection |
| **Multi-format ingestion** | JSON, PDF, PNG, JPG, JPEG |
| **Geometry processing** | Shapely-based spatial analysis |
| **Raster interpretation** | OpenCV preprocessing and optional Gemini Vision |
| **Specialist orchestration** | Five concurrent architectural review agents |
| **Conflict resolution** | Evidence-aware inter-agent disagreement detection |
| **Human approval** | Persistent pending, accepted, and rejected decisions |
| **Execution observability** | Persisted agent events and measured latency |
| **Data persistence** | SQLAlchemy with SQLite and PostgreSQL support |
| **Failure handling** | Per-agent exception isolation and safe degradation |

---

## 6. System Architecture

```mermaid
flowchart TD
    A["Client Brief + Floor Plan"] --> B["FastAPI Review API"]
    B --> C["Review Run Creation"]
    C --> D["LangGraph Planner"]
    D --> E["Gemini Brief Extraction"]
    D --> F["Plan Validation"]
    F --> G["OpenCV / Gemini Vision"]
    G --> H["Geometry Processing - Shapely"]
    E --> I["Specialist Orchestration"]
    H --> I
    I --> J["Circulation Agent"]
    I --> K["Daylight Agent"]
    I --> L["Privacy Agent"]
    I --> M["Clearance Agent"]
    I --> N["Adjacency Agent"]
    J --> O["Conflict Resolver"]
    K --> O
    L --> O
    M --> O
    N --> O
    O --> P["Evidence-Based Synthesis"]
    P --> Q["Human Approval Queue"]
    Q --> R["Architect Decision"]
    R --> S["Persisted Review Result"]
    C -.-> T[("SQLAlchemy Database")]
    S -.-> T
    I -.-> U["Execution Events"]
    U -.-> T
```

For detailed component boundaries and data flow, see [docs/architecture.md](docs/architecture.md).

---

## 7. Agentic Workflow

The workflow is implemented using LangGraph `StateGraph` in [`app/graph/workflow.py`](app/graph/workflow.py), with shared execution state defined in [`app/graph/state.py`](app/graph/state.py).

| Stage | Responsibility |
|---|---|
| **Planner** | Determines relevant workflow stages and skips unnecessary processing |
| **Brief Extraction** | Converts natural-language requirements into a structured brief |
| **Plan Validation** | Validates file size, extensions, file signatures, and readability |
| **Geometry Processing** | Performs geometric analysis on valid structured or extracted polygons |
| **Specialist Analysis** | Executes selected specialists concurrently |
| **Conflict Resolution** | Detects actionable disagreements and competing design priorities |
| **Synthesis** | Prioritizes findings and generates next actions |
| **Approval Queue** | Persists important findings and escalated conflicts for human decisions |

### Intelligent Planning
The planner evaluates the available brief, constraints, uploaded plan, and structured geometry before selecting workflow stages:
- A brief-only review skips plan validation and geometry processing.
- Missing plan information does not trigger fabricated spatial analysis.
- Irrelevant specialists are skipped with explicit execution events.
- Pixel-space geometry does not trigger metric clearance or shared-wall thresholds.

### Failure Isolation
Specialist execution uses `ThreadPoolExecutor` with per-agent exception handling. A failed specialist does not automatically terminate the entire review; its failure status, measured latency, and safe error details are recorded while other specialists continue.

---

## 8. Five Architectural Specialist Agents

All five specialists are deterministic Python modules based on architectural rules and geometric evidence. Gemini is used for brief extraction and optional raster annotation inspection, not as a replacement for the specialist rules.

| Specialist | Primary Responsibilities |
|---|---|
| **Circulation** | Disconnected rooms, door-swing intersections, narrow clearances, storage-versus-circulation tension |
| **Daylight** | North orientation, window sill information, neighbouring buildings, and windowless-room observations |
| **Privacy** | Public-to-private exposure, room connectivity, and WFH/guest privacy conflicts |
| **Clearance** | Furniture overlap and perimeter pull-out clearance |
| **Adjacency** | Kitchen-to-social adjacency, partial screening goals, and primary-bedroom relationships |

### Evidence-Aware Degradation
Each specialist respects the reliability of its inputs:
- Metric clearance thresholds are skipped for pixel-space geometry.
- Unverified raster openings are not treated as confirmed room connections.
- Missing north orientation does not produce invented daylight or solar-gain values.
- Missing furniture footprints do not produce fabricated clearance measurements.
- Unverified raster adjacency is reported as an observation rather than a confirmed spatial condition.

Every finding includes structured fields: `finding_id`, `category`, `title`, `description`, `severity`, `confidence`, `evidence`, `recommendation`, `requires_approval`, and `decision_status`.

---

## 9. Floor-Plan Ingestion and Vision Pipeline

Implemented in [`app/tools/plan_parser.py`](app/tools/plan_parser.py).

### Supported Inputs
- Structured `ApartmentGeometry` JSON.
- PDF documents inspected using PyMuPDF.
- PNG and JPG/JPEG floor-plan images processed using OpenCV.
- Optional Gemini Vision annotation extraction for raster images.

### OpenCV Preprocessing
- Image decoding and contour analysis.
- Morphological wall closing.
- Enclosed-region extraction.
- Connected-component filtering.
- Overlap and containment-based region deduplication.

### Gemini Vision-Assisted Interpretation
The optional `GeminiRasterInspector` extracts visually printed information, including:
- Room labels.
- Normalized bounding boxes.
- Candidate north-arrow annotations.
- Candidate scale-bar text.
- Candidate door and opening connections.

### Strict Spatial Validation
Visual interpretation is not automatically treated as verified geometry. The pipeline applies several safeguards:
- A room without a valid bounding box is retained as extracted text rather than assigned an arbitrary polygon.
- Repeated room labels receive deterministic unique identifiers.
- Missing window and opening coordinates remain `None`; the system does not fabricate coordinates.
- Candidate connections must resolve to unique room IDs and contain valid visual evidence.
- Door candidates require visible door-arc evidence.
- Opening bounding boxes must intersect both associated room polygons under spatial consistency validation.
- Rejected connections are retained as warnings, not promoted into confirmed adjacency data.

> **Important**: Raster-derived geometry remains pixel-based (`units="px"`) and visually inferred. Detected annotations such as `Scale: 1:100` or `N` do not automatically establish verified metric scale or orientation.

---

## 10. Evidence Grounding and Epistemic Safety

A central feature of RKitect AI is its explicit classification of architectural information:

| Classification | Meaning |
|---|---|
| `VERIFIED` | Explicitly supplied by the client or supported by verified structured geometry |
| `ASSUMED` | An inferred claim backed by an explicit assumption |
| `UNKNOWN` | Missing or unverified information |
| `VISUALLY_INFERRED` | Extracted from a raster image or unscaled visual representation |

### Grounding Rules
- Speculative claims cannot be promoted to verified facts.
- Unsupported model-generated dimensions or orientations are downgraded.
- Missing architectural information remains unknown.
- Raster-derived measurements cannot be marked as verified.
- Confidence and severity are constrained by evidence quality.
- Findings distinguish verified observations from assumptions and missing prerequisites.

For example, a detected north-arrow annotation is a visual candidate, not proof of confirmed orientation. Similarly, the absence of furniture footprints means clearance cannot be verified; it does not mean the layout has passed clearance analysis.

---

## 11. Conflict Resolution and Human Approval

Architectural decisions frequently involve competing priorities—for example, an eight-seat dining requirement, an open living area, and unrestricted circulation may create a genuine spatial trade-off.

RKitect AI uses `ConflictResolver` to identify actionable disagreements while filtering missing-information notices that should not be treated as design conflicts.

### Approval Lifecycle

```mermaid
flowchart TD
    A["Specialist Findings"] --> B["Conflict Resolution"]
    B --> C["Synthesis"]
    C --> D{"Approval Required?"}
    D -->|No| E["Complete Review"]
    D -->|Yes| F["Pending Approval Item"]
    F --> G["Architect Reviews Finding"]
    G --> H{"Decision"}
    H -->|Accept| I["Accepted"]
    H -->|Reject| J["Rejected"]
    I --> K["Persist Decision"]
    J --> K
```

The approval queue includes:
- Findings explicitly marked `requires_approval=True`.
- Findings with `HIGH` or `CRITICAL` severity.
- Escalated inter-agent disagreements.

Each approval item begins with `decision_status="pending"`. Architects can accept or reject decisions through `POST /v1/reviews/{run_id}/decisions`. Duplicate decision submissions return `409 Conflict`, protecting approval history from accidental repeated actions. Major design trade-offs are never automatically accepted.

---

## 12. Persistence and Observability

RKitect AI maintains a persistent record of each review:

| Persistent Entity | Purpose |
|---|---|
| `review_runs` | Review state, structured brief, findings, and synthesis |
| `agent_events` | Workflow execution events, agent statuses, and latency |
| `approval_decisions` | Architect decisions and reviewer notes |
| `plan_ingestion_summary` | File metadata, extraction status, and ingestion warnings |

The system uses SQLAlchemy 2.0 with SQLite for local development and PostgreSQL for deployment, including:
- SQLite WAL mode and foreign-key enforcement.
- PostgreSQL connection URL normalization.
- Connection pool pre-ping.
- Additive startup schema migration.
- Persistent plan-ingestion warnings.
- Structured execution events.
- Safe API error handling.

---

## 13. API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service and database health |
| `POST` | `/v1/reviews` | Create a review from JSON |
| `POST` | `/v1/reviews/upload` | Create a review using multipart form data |
| `POST` | `/v1/reviews/{run_id}/brief` | Run or re-run brief extraction |
| `POST` | `/v1/reviews/{run_id}/run` | Execute the full review workflow |
| `GET` | `/v1/reviews/{run_id}` | Retrieve persisted review results |
| `POST` | `/v1/reviews/{run_id}/decisions` | Accept or reject an approval item |

### Create a Review with a Floor Plan
```bash
curl -X POST "https://rkitect-ai-api.onrender.com/v1/reviews/upload" \
  -F "brief=Design a compact two-bedroom apartment for a couple working from home. The living room should feel open, the kitchen should be visually connected but not fully exposed, and the primary bedroom should remain private." \
  -F 'constraints_json=["Approximately 92 sq m","North direction is not supplied","Bedroom 2 may also serve as a study","Client prefers an eight-seat dining table","Window sill heights and neighbouring building information are unavailable"]' \
  -F "plan_file=@sample_data/compact_two_bed_apartment.json"
```
The upload endpoint also accepts `PNG`, `JPG`, and `PDF` floor plans.

### Retrieve a Persisted Review
```bash
curl -X GET "https://rkitect-ai-api.onrender.com/v1/reviews/<run_id>"
```

### Submit an Architect Decision
```bash
curl -X POST "https://rkitect-ai-api.onrender.com/v1/reviews/<run_id>/decisions" \
  -H "Content-Type: application/json" \
  -d '{
    "finding_id": "conflict_001",
    "decision": "accepted",
    "reviewer_note": "Use an extendable dining table and recessed hallway joinery."
  }'
```

For complete request and response examples, see [docs/api_examples.md](docs/api_examples.md) and [docs/postman_collection.json](docs/postman_collection.json).

---

## 14. Live Deployment Verification

A complete review lifecycle was exercised against the deployed Render API (`rev_e9e8bdb4c86f`):

| Operation | Result |
|---|---|
| Floor-plan upload | `201 Created` |
| Persisted review retrieval | `200 OK` |
| Workflow execution | Completed with safe degradation |
| Execution events | `12` persisted events |
| Review errors | `0` |
| Candidate raster rooms | `8` |
| Scale verification | Not verified |
| Escalated conflicts | `1` |
| Approval state | Pending |
| Run status | `awaiting_approval` |

### Observed Behaviour
- Gemini brief extraction successfully processed the client requirements.
- The approximate 92 sq m area was grounded in the supplied brief.
- Missing north orientation, scale, window sill heights, neighbouring-building information, and other inputs remained explicitly unverified.
- Raster-derived geometry remained in pixel space.
- Unsupported room connections were rejected and recorded as ingestion warnings.
- Privacy and adjacency raster observations were downgraded instead of being presented as verified design defects.
- The clearance specialist degraded safely because verified furniture footprints were unavailable.
- A genuine design trade-off was escalated into `conflict_001` with a pending approval state.
- A subsequent `GET` request confirmed that the review state and `plan_ingestion_summary` were persisted.

---

## 15. Technology Stack

| Layer | Technologies |
|---|---|
| **API** | FastAPI, Uvicorn |
| **Agent Orchestration** | LangGraph, `StateGraph` |
| **LLM & Vision** | Google Gemini, `google-genai` |
| **Validation** | Pydantic v2, `pydantic-settings` |
| **Geometry** | Shapely |
| **Image Processing** | OpenCV |
| **PDF Processing** | PyMuPDF |
| **Persistence** | SQLAlchemy 2.0 |
| **Databases** | SQLite, PostgreSQL |
| **Testing** | Pytest, HTTPX |
| **Deployment** | Docker, Docker Compose, Render |

---

## 16. Local Setup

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
- **Windows PowerShell**: `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS**: `source .venv/bin/activate`

Install dependencies and configure environment variables:
```bash
pip install -r requirements.txt
cp .env.example .env   # Windows PowerShell: Copy-Item .env.example .env
```

Configure `.env` (never commit `.env` or API credentials):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
DATABASE_URL=sqlite:///./rkitect_ai.db
```

Start the API and open http://127.0.0.1:8000/docs:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## 17. Docker and Deployment

### Docker
```bash
docker compose up --build
```
The Docker Compose configuration exposes port `8000`, mounts persistent local data (`./data:/data`), and configures a health check against `/health`.

### Render
The repository includes [`render.yaml`](render.yaml) for deployment configuration, provisioning:
- `rkitect-ai-api`: Docker-based web service.
- `rkitect-db`: Managed PostgreSQL database.
- `DATABASE_URL`: Connected through the Render environment.
- `GEMINI_API_KEY`: Configured as a dashboard-managed secret.

Database URL normalization and additive schema migration are implemented in the application to support deployment reliability.

---

## 18. Testing and Evaluation

Latest documented automated test result:
**`56 passed · 0 failed · 0 skipped`**

The automated test suite covers:
- API health and review lifecycle.
- SQLite persistence across restarts.
- PostgreSQL URL normalization.
- Brief extraction and deterministic fallback.
- Evidence grounding and epistemic downgrading.
- Contradiction and uncertainty deduplication.
- Gemini error and malformed-JSON recovery.
- JSON, PDF, PNG, and JPG ingestion.
- Shapely overlap, clearance, and door-swing analysis.
- Raster connection consistency and three-room junction safety.
- Approval lifecycle and duplicate-decision protection.
- Persistent plan-ingestion summaries.
- Concurrent database migration safety.

External Gemini API calls are mocked in automated tests.

---

## 19. Project Structure

```text
rkitect-ai/
├── app/
│   ├── agents/
│   │   ├── brief_extractor.py
│   │   ├── circulation_agent.py
│   │   ├── daylight_agent.py
│   │   ├── privacy_agent.py
│   │   ├── clearance_agent.py
│   │   ├── adjacency_agent.py
│   │   └── conflict_resolver.py
│   ├── api/
│   │   ├── health.py
│   │   └── reviews.py
│   ├── graph/
│   │   ├── workflow.py
│   │   └── state.py
│   ├── models/
│   ├── services/
│   ├── tools/
│   │   ├── plan_parser.py
│   │   ├── geometry.py
│   │   ├── validators.py
│   │   └── evidence.py
│   ├── config.py
│   ├── logging_config.py
│   └── main.py
├── docs/
│   ├── api_examples.md
│   ├── architecture.md
│   ├── demo_script.md
│   ├── development_log.md
│   ├── evaluation.md
│   └── postman_collection.json
├── sample_data/
├── tests/
├── AGENTS.md
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
└── .env.example
```

---

## 20. Known Limitations and Future Improvements

| Current Limitation | Future Direction |
|---|---|
| Raster geometry remains pixel-based and unverified | Scale-bar calibration and architect-confirmed measurements |
| Furniture footprints may be unavailable | Structured furniture libraries and footprint extraction |
| Verified daylight analysis requires confirmed orientation and environmental inputs | More detailed solar and daylight simulation |
| Five specialists use deterministic architectural rules | Optional LLM-assisted spatial commentary with grounding validation |
| No dedicated frontend UI | Architect-facing review dashboard |
| Render free-tier instances may spin down | Production hosting with guaranteed availability |

These are explicit boundaries, not silently hidden assumptions. The system prefers a transparent limitation over a fabricated architectural conclusion.

---

## 21. Documentation and Demo Resources

| Resource | Description |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System architecture and component boundaries |
| [docs/evaluation.md](docs/evaluation.md) | Challenge evaluation and technical evidence |
| [docs/demo_script.md](docs/demo_script.md) | Five-minute demonstration walkthrough |
| [docs/api_examples.md](docs/api_examples.md) | API request and response examples |
| [docs/postman_collection.json](docs/postman_collection.json) | Importable Postman collection |
| [docs/development_log.md](docs/development_log.md) | Engineering decisions and development history |
| [AGENTS.md](AGENTS.md) | Repository-scoped engineering instructions |

---

## 22. AI-Assisted Engineering Practices

RKitect AI was developed incrementally across four milestones using repository-scoped engineering rules and an auditable development log. The project documents:
- Human-directed coding-agent tasks and implementation decisions.
- Incorrect or unsafe coding-agent suggestions.
- Engineering corrections and regression safeguards.
- Architectural decisions and rejected approaches.
- Component attribution and implementation boundaries.

Examples include correcting a `response_schema` compatibility issue, preventing blind OpenCV polygon-index fallback, and resolving a concurrent database migration race.

---

### Author

**Mrityunjay Tiwari**  
B.Tech, IIIT Bhopal  
[GitHub](https://github.com/mrityunjay5004) · [LinkedIn](https://www.linkedin.com/in/mrityunjaytiwari5004)

<p align="center">
  <strong>RKitect AI — Evidence before assumptions. Human approval before critical design decisions.</strong>
</p>
